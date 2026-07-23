"""Geometry, confidence scoring, and corner refinement for document detection."""

from dataclasses import dataclass

import cv2
import numpy as np

from app.errors import AppError
from app.scanner.transform import order_corners


@dataclass(frozen=True, slots=True)
class DetectionCandidate:
    """A page quadrilateral plus the independent detector paths supporting it."""

    corners: np.ndarray
    sources: frozenset[str]


def is_valid_quad(corners: np.ndarray, width: int, height: int) -> bool:
    """Reject non-convex, tiny, degenerate, or materially out-of-frame quads."""
    if width <= 0 or height <= 0:
        return False
    try:
        ordered = order_corners(corners)
    except AppError:
        return False
    contour = ordered.reshape((-1, 1, 2))
    area = float(cv2.contourArea(contour))
    sides = np.linalg.norm(np.roll(ordered, -1, axis=0) - ordered, axis=1)
    margin_x = width * 0.02
    margin_y = height * 0.02
    return bool(
        cv2.isContourConvex(contour)
        and area >= width * height * 0.06
        and float(sides.min()) >= min(width, height) * 0.08
        and float(ordered[:, 0].min()) >= -margin_x
        and float(ordered[:, 0].max()) <= width - 1 + margin_x
        and float(ordered[:, 1].min()) >= -margin_y
        and float(ordered[:, 1].max()) <= height - 1 + margin_y
    )


def deduplicate_candidates(
    candidates: list[DetectionCandidate], diagonal: float
) -> list[DetectionCandidate]:
    """Merge near-identical quads while retaining cross-detector provenance."""
    threshold = max(1.0, diagonal * 0.025)
    merged: list[DetectionCandidate] = []
    counts: list[int] = []
    for candidate in candidates:
        try:
            ordered = order_corners(candidate.corners)
        except AppError:
            continue
        for index, existing in enumerate(merged):
            distance = float(
                np.linalg.norm(ordered - existing.corners, axis=1).mean()
            )
            if distance > threshold:
                continue
            count = counts[index]
            averaged = (existing.corners * count + ordered) / (count + 1)
            merged[index] = DetectionCandidate(
                averaged.astype(np.float32), existing.sources | candidate.sources
            )
            counts[index] += 1
            break
        else:
            merged.append(
                DetectionCandidate(ordered.astype(np.float32), candidate.sources)
            )
            counts.append(1)
    return merged


def _angle_score(corners: np.ndarray) -> float:
    """Score how close adjacent edges are to plausible projected page corners."""
    sides = np.roll(corners, -1, axis=0) - corners
    cosines: list[float] = []
    for index in range(4):
        first = sides[index - 1]
        second = sides[index]
        denominator = max(
            1.0, float(np.linalg.norm(first) * np.linalg.norm(second))
        )
        cosines.append(abs(float(np.dot(first, second))) / denominator)
    return max(0.0, 1.0 - float(np.mean(cosines)) / 0.75)


def _boundary_scores(
    corners: np.ndarray, gray: np.ndarray, edges: np.ndarray
) -> tuple[float, float]:
    """Measure edge alignment and paper/background contrast along all four sides."""
    height, width = gray.shape
    binary_edges = np.where(edges > 0, 255, 0).astype(np.uint8)
    # Sampling a distance transform is tolerant of antialiasing and one-pixel
    # detection shifts; exact pixel overlap would make confidence too brittle.
    distance = cv2.distanceTransform(
        cv2.bitwise_not(binary_edges), cv2.DIST_L2, 3
    )
    band = max(3.0, min(width, height) * 0.008)
    edge_samples: list[float] = []
    contrast_samples: list[float] = []

    for start, end in zip(corners, np.roll(corners, -1, axis=0), strict=True):
        direction = end - start
        length = max(1.0, float(np.linalg.norm(direction)))
        # order_corners returns clockwise image coordinates, so the left normal
        # points inside the polygon. Paired samples compare paper to background.
        inward = np.array([-direction[1], direction[0]], np.float32) / length
        for fraction in np.linspace(0.08, 0.92, 48):
            point = start + direction * fraction
            x = int(np.clip(round(float(point[0])), 0, width - 1))
            y = int(np.clip(round(float(point[1])), 0, height - 1))
            edge_samples.append(float(np.exp(-distance[y, x] / 3.0)))

            inside = point + inward * band
            outside = point - inward * band
            ix = int(np.clip(round(float(inside[0])), 0, width - 1))
            iy = int(np.clip(round(float(inside[1])), 0, height - 1))
            ox = int(np.clip(round(float(outside[0])), 0, width - 1))
            oy = int(np.clip(round(float(outside[1])), 0, height - 1))
            contrast_samples.append(
                abs(float(gray[iy, ix]) - float(gray[oy, ox]))
            )

    return (
        float(np.mean(edge_samples)),
        min(1.0, float(np.mean(contrast_samples)) / 48.0),
    )


def score_candidate(
    candidate: DetectionCandidate, gray: np.ndarray, edges: np.ndarray
) -> float:
    """Combine geometry and image evidence into a bounded confidence value."""
    height, width = gray.shape
    corners = order_corners(candidate.corners)
    area = float(cv2.contourArea(corners.reshape((-1, 1, 2))))
    area_score = min(1.0, area / (width * height * 0.55))
    rect_width, rect_height = cv2.minAreaRect(corners)[1]
    rectangularity = min(1.0, area / max(1.0, rect_width * rect_height))
    edge_score, contrast_score = _boundary_scores(corners, gray, edges)
    agreement_score = min(len(candidate.sources), 3) / 3
    # Threshold masks often produce the exact image rectangle. Without this guard,
    # a texture-only image can look like a perfect, large quadrilateral despite not
    # containing a document. Near-frame candidates remain available for review but
    # cannot earn automatic-processing confidence from geometry alone.
    border_distances = (
        float(corners[:, 0].min()) / width,
        float(width - 1 - corners[:, 0].max()) / width,
        float(corners[:, 1].min()) / height,
        float(height - 1 - corners[:, 1].max()) / height,
    )
    border_sides = sum(distance <= 0.012 for distance in border_distances)
    border_factor = 0.55 if border_sides >= 3 else 0.82 if border_sides == 2 else 1.0
    # Edge support receives the largest weight because it is direct evidence of the
    # proposed boundary. Area/shape prevent small rectangular objects from winning;
    # contrast and independent-source agreement stabilize difficult photographs.
    total = (
        0.20 * area_score
        + 0.15 * rectangularity
        + 0.15 * _angle_score(corners)
        + 0.25 * edge_score
        + 0.15 * contrast_score
        + 0.10 * agreement_score
    )
    return float(np.clip(total * border_factor, 0.0, 1.0))


def _intersect_lines(
    first: tuple[np.ndarray, np.ndarray], second: tuple[np.ndarray, np.ndarray]
) -> np.ndarray | None:
    """Intersect two point-direction lines or return None when nearly parallel."""
    first_point, first_direction = first
    second_point, second_direction = second
    matrix = np.column_stack((first_direction, -second_direction))
    if abs(float(np.linalg.det(matrix))) < 1e-5:
        return None
    factors = np.linalg.solve(matrix, second_point - first_point)
    point = first_point + first_direction * factors[0]
    return point.astype(np.float32) if np.isfinite(point).all() else None


def refine_corners(corners: np.ndarray, edges: np.ndarray) -> np.ndarray:
    """Refit each candidate side to nearby edge pixels and intersect fitted sides."""
    ordered = order_corners(corners)
    height, width = edges.shape
    ys, xs = np.nonzero(edges)
    if len(xs) < 48:
        return ordered
    edge_points = np.column_stack((xs, ys)).astype(np.float32)
    band = max(4.0, min(width, height) * 0.012)
    lines: list[tuple[np.ndarray, np.ndarray]] = []

    for start, end in zip(ordered, np.roll(ordered, -1, axis=0), strict=True):
        vector = end - start
        length = max(1.0, float(np.linalg.norm(vector)))
        unit = vector / length
        relative = edge_points - start
        along = relative @ unit
        distance = np.abs(
            relative[:, 0] * unit[1] - relative[:, 1] * unit[0]
        )
        supported = edge_points[
            (along >= -0.03 * length)
            & (along <= 1.03 * length)
            & (distance <= band)
        ]
        # Retaining the original side is safer than fitting a line to sparse noise.
        if len(supported) < 12:
            lines.append((start, unit))
            continue
        fitted = cv2.fitLine(supported, cv2.DIST_HUBER, 0, 0.01, 0.01).reshape(-1)
        direction = np.array([fitted[0], fitted[1]], np.float32)
        point = np.array([fitted[2], fitted[3]], np.float32)
        lines.append((point, direction))

    refined: list[np.ndarray] = []
    for index in range(4):
        point = _intersect_lines(lines[index - 1], lines[index])
        if point is None:
            return ordered
        refined.append(point)
    # Refinement is optional: any invalid geometry falls back atomically to the
    # original candidate instead of mixing refined and unreliable corners.
    result = np.asarray(refined, np.float32)
    return result if is_valid_quad(result, width, height) else ordered
