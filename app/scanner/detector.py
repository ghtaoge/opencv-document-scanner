"""Document boundary detection built from complementary OpenCV strategies.

No single classical-vision detector is reliable for every document photo. This
module combines edge contours, light/color regions, and Hough lines, then lets a
shared geometry scorer choose the most plausible quadrilateral. Detection always
runs on a bounded preview copy; returned coordinates are normalized so the final
homography can still use the full-resolution source image.
"""

from dataclasses import dataclass

import cv2
import numpy as np

from app.errors import AppError
from app.scanner.detection_geometry import (
    DetectionCandidate,
    deduplicate_candidates,
    is_valid_quad,
    refine_corners,
    score_candidate,
)
from app.scanner.transform import order_corners


@dataclass(frozen=True, slots=True)
class DetectionResult:
    detected: bool
    confidence: float
    message: str
    corners: np.ndarray


FALLBACK = np.array(
    [[0.05, 0.05], [0.95, 0.05], [0.95, 0.95], [0.05, 0.95]],
    dtype=np.float32,
)
DETECTION_THRESHOLD = 0.60
USABLE_CANDIDATE_THRESHOLD = 0.42


def _contour_candidates(
    mask: np.ndarray, source: str
) -> list[DetectionCandidate]:
    """Approximate the largest mask components as convex page quadrilaterals."""
    height, width = mask.shape
    frame_area = float(width * height)
    contours, _ = cv2.findContours(
        mask, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE
    )
    candidates: list[DetectionCandidate] = []

    for contour in sorted(contours, key=cv2.contourArea, reverse=True)[:24]:
        if cv2.contourArea(contour) < frame_area * 0.05:
            continue
        # A page border can contain large gaps or inward shadow notches. Its convex
        # hull restores the outer paper envelope before polygon approximation.
        hull = cv2.convexHull(contour)
        perimeter = cv2.arcLength(hull, True)
        for epsilon in (0.012, 0.02, 0.035, 0.055):
            polygon = cv2.approxPolyDP(hull, epsilon * perimeter, True)
            if len(polygon) != 4:
                continue
            try:
                corners = order_corners(polygon.reshape(4, 2))
            except AppError:
                break
            if is_valid_quad(corners, width, height):
                candidates.append(
                    DetectionCandidate(corners, frozenset({source}))
                )
            break
    return candidates


def _edge_candidates(
    gray: np.ndarray,
) -> tuple[np.ndarray, list[DetectionCandidate]]:
    """Find page candidates from long intensity edges at two sensitivities."""
    height, width = gray.shape
    enhanced = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(gray)
    smooth = cv2.bilateralFilter(enhanced, 7, 42, 42)
    median = float(np.median(smooth))
    kernel_size = max(3, int(round(min(width, height) * 0.008)) | 1)
    kernel = cv2.getStructuringElement(
        cv2.MORPH_RECT, (kernel_size, kernel_size)
    )
    masks: list[np.ndarray] = []
    candidates: list[DetectionCandidate] = []

    # Dual thresholds cover both faint paper/background transitions and crisp
    # high-contrast edges. The merged map is also reused for scoring/refinement.
    for lower_scale, upper_scale in ((0.50, 1.15), (0.66, 1.33)):
        lower = int(max(0, lower_scale * median))
        upper = int(min(255, max(lower + 20, upper_scale * median)))
        raw = cv2.Canny(smooth, lower, upper)
        closed = cv2.morphologyEx(raw, cv2.MORPH_CLOSE, kernel)
        masks.append(closed)
        candidates.extend(_contour_candidates(closed, "edge"))

    return cv2.bitwise_or(masks[0], masks[1]), candidates


def _region_candidates(
    image: np.ndarray, gray: np.ndarray
) -> list[DetectionCandidate]:
    """Find page-shaped regions when the outer edge is incomplete or shadowed."""
    height, width = gray.shape
    block_size = max(31, (min(width, height) // 12) | 1)
    _, otsu = cv2.threshold(
        gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU
    )
    adaptive = cv2.adaptiveThreshold(
        gray,
        255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY,
        block_size,
        7,
    )
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    low_saturation = cv2.inRange(hsv, (0, 0, 105), (179, 115, 255))
    kernel_size = max(5, int(round(min(width, height) * 0.015)) | 1)
    kernel = cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE, (kernel_size, kernel_size)
    )
    candidates: list[DetectionCandidate] = []

    # These masks intentionally overlap: global luminance handles clean captures,
    # adaptive luminance handles uneven lighting, and HSV handles pale paper on a
    # colored surface. Cross-source agreement is rewarded after deduplication.
    for mask in (otsu, adaptive, low_saturation):
        cleaned = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
        cleaned = cv2.morphologyEx(cleaned, cv2.MORPH_OPEN, kernel)
        candidates.extend(_contour_candidates(cleaned, "region"))
    return candidates


def _angle_distance(first: float, second: float) -> float:
    """Return the unsigned distance between line directions modulo 180 degrees."""
    difference = abs(first - second) % np.pi
    return float(min(difference, np.pi - difference))


def _line_intersection(
    first: tuple[np.ndarray, float], second: tuple[np.ndarray, float]
) -> np.ndarray | None:
    """Solve two polar-form lines, rejecting parallel or non-finite results."""
    first_normal, first_rho = first
    second_normal, second_rho = second
    matrix = np.vstack((first_normal, second_normal))
    if abs(float(np.linalg.det(matrix))) < 1e-5:
        return None
    point = np.linalg.solve(matrix, np.array([first_rho, second_rho]))
    return point.astype(np.float32) if np.isfinite(point).all() else None


def _line_candidates(edges: np.ndarray) -> list[DetectionCandidate]:
    """Recover one quadrilateral from two dominant families of Hough lines."""
    height, width = edges.shape
    threshold = max(60, min(width, height) // 5)
    detected = cv2.HoughLines(edges, 1, np.pi / 180, threshold)
    if detected is None or len(detected) < 4:
        return []
    polar = detected[:80, 0, :].astype(np.float32)
    # A line at theta is equivalent to theta + pi. Mapping to 2*theta embeds both
    # representations at the same point on the unit circle before k-means.
    features = np.column_stack(
        (np.cos(2 * polar[:, 1]), np.sin(2 * polar[:, 1]))
    ).astype(np.float32)
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.01)
    cv2.setRNGSeed(20260723)
    _, labels, centers = cv2.kmeans(
        features, 2, None, criteria, 3, cv2.KMEANS_PP_CENTERS
    )
    mean_angles = [
        (0.5 * np.arctan2(float(center[1]), float(center[0]))) % np.pi
        for center in centers
    ]
    if _angle_distance(mean_angles[0], mean_angles[1]) < np.deg2rad(45):
        return []

    image_center = np.array([width / 2, height / 2], np.float32)
    boundary_groups: list[
        tuple[tuple[np.ndarray, float], tuple[np.ndarray, float]]
    ] = []
    flat_labels = labels.reshape(-1)
    for group_index, mean_angle in enumerate(mean_angles):
        reference = np.array(
            [np.cos(mean_angle), np.sin(mean_angle)], np.float32
        )
        lines: list[tuple[float, np.ndarray, float]] = []
        for (rho, theta), label in zip(polar, flat_labels, strict=True):
            if int(label) != group_index:
                continue
            normal = np.array([np.cos(theta), np.sin(theta)], np.float32)
            signed_rho = float(rho)
            if float(np.dot(normal, reference)) < 0:
                normal = -normal
                signed_rho = -signed_rho
            offset = signed_rho - float(np.dot(image_center, normal))
            lines.append((offset, normal, signed_rho))
        if len(lines) < 2:
            return []
        # Center-relative rho makes the two extreme lines in a direction family
        # correspond to opposing page sides, independent of image coordinates.
        lines.sort(key=lambda item: item[0])
        low, high = lines[0], lines[-1]
        if high[0] - low[0] < min(width, height) * 0.12:
            return []
        boundary_groups.append(((low[1], low[2]), (high[1], high[2])))

    intersections: list[np.ndarray] = []
    for first in boundary_groups[0]:
        for second in boundary_groups[1]:
            point = _line_intersection(first, second)
            if point is None:
                return []
            intersections.append(point)
    try:
        corners = order_corners(np.asarray(intersections, np.float32))
    except AppError:
        return []
    if not is_valid_quad(corners, width, height):
        return []
    return [DetectionCandidate(corners, frozenset({"line"}))]


def detect_document(image: np.ndarray, preview_max_side: int) -> DetectionResult:
    """Return the best normalized page corners and a calibrated confidence score."""
    height, width = image.shape[:2]
    scale = min(1.0, preview_max_side / max(width, height))
    working = (
        cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
        if scale < 1
        else image
    )
    work_height, work_width = working.shape[:2]
    gray = cv2.cvtColor(working, cv2.COLOR_BGR2GRAY)
    edges, edge_candidates = _edge_candidates(gray)
    candidates = edge_candidates
    candidates.extend(_region_candidates(working, gray))
    candidates.extend(_line_candidates(edges))
    candidates = [
        candidate
        for candidate in candidates
        if is_valid_quad(candidate.corners, work_width, work_height)
    ]
    # Deduplication merges source labels. A candidate independently supported by
    # edges and regions is more trustworthy than repeated variants from one mask.
    candidates = deduplicate_candidates(
        candidates, diagonal=float(np.hypot(work_width, work_height))
    )

    if not candidates:
        return DetectionResult(
            False, 0.0, "未可靠检测到文档，请手动调整四角", FALLBACK.copy()
        )

    ranked = sorted(
        (
            (score_candidate(candidate, gray, edges), candidate)
            for candidate in candidates
        ),
        key=lambda item: item[0],
        reverse=True,
    )
    # Robust line fitting is more expensive and can be distracted by interior text,
    # so only the three strongest raw candidates are eligible for refinement.
    refined_ranked = ranked.copy()
    for score, candidate in ranked[:3]:
        refined = refine_corners(candidate.corners, edges)
        refined_candidate = DetectionCandidate(refined, candidate.sources)
        refined_score = score_candidate(refined_candidate, gray, edges)
        if refined_score >= score:
            refined_ranked.append((refined_score, refined_candidate))

    confidence, best = max(refined_ranked, key=lambda item: item[0])
    # Preserve a medium-confidence candidate for the manual editor. The generic
    # inset is used only when even the best geometry is too weak to be useful.
    if confidence < USABLE_CANDIDATE_THRESHOLD:
        return DetectionResult(
            False,
            confidence,
            "未可靠检测到文档，请手动调整四角",
            FALLBACK.copy(),
        )
    normalized = order_corners(best.corners) / np.array(
        [work_width - 1, work_height - 1], dtype=np.float32
    )
    normalized = np.clip(normalized, 0.0, 1.0).astype(np.float32)
    detected = confidence >= DETECTION_THRESHOLD
    message = (
        "已检测到文档边缘"
        if detected
        else "检测到可能的文档边缘，请手动确认四角"
    )
    return DetectionResult(detected, confidence, message, normalized)
