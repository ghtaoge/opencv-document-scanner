from dataclasses import dataclass

import cv2
import numpy as np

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


def detect_document(image: np.ndarray, preview_max_side: int) -> DetectionResult:
    height, width = image.shape[:2]
    scale = min(1.0, preview_max_side / max(width, height))
    working = (
        cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
        if scale < 1
        else image
    )
    work_height, work_width = working.shape[:2]
    gray = cv2.cvtColor(working, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    median = float(np.median(blurred))
    lower = int(max(0, 0.66 * median))
    upper = int(min(255, max(lower + 20, 1.33 * median)))
    edges = cv2.Canny(blurred, lower, upper)
    kernel = np.ones((5, 5), dtype=np.uint8)
    closed = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, kernel)
    contours, _ = cv2.findContours(closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    frame_area = float(work_width * work_height)
    frame_center = np.array([work_width / 2, work_height / 2])
    half_diagonal = float(np.linalg.norm(frame_center))
    best_score = 0.0
    best_corners: np.ndarray | None = None

    for contour in sorted(contours, key=cv2.contourArea, reverse=True):
        area = float(cv2.contourArea(contour))
        area_ratio = area / frame_area
        if area_ratio < 0.10:
            continue
        perimeter = cv2.arcLength(contour, True)
        candidate = cv2.approxPolyDP(contour, 0.02 * perimeter, True)
        if len(candidate) != 4 or not cv2.isContourConvex(candidate):
            continue
        rect_width, rect_height = cv2.minAreaRect(candidate)[1]
        rect_area = max(1.0, float(rect_width * rect_height))
        rectangularity = min(1.0, area / rect_area)
        center = candidate.reshape(4, 2).mean(axis=0)
        center_score = max(
            0.0, 1.0 - float(np.linalg.norm(center - frame_center)) / half_diagonal
        )
        score = min(
            1.0, 0.55 * area_ratio + 0.25 * rectangularity + 0.20 * center_score
        )
        if score > best_score:
            ordered = order_corners(candidate.reshape(4, 2))
            best_corners = ordered / np.array(
                [work_width - 1, work_height - 1], dtype=np.float32
            )
            best_score = score

    if best_corners is None or best_score < 0.55:
        return DetectionResult(
            False, best_score, "未可靠检测到文档，请手动调整四角", FALLBACK.copy()
        )
    return DetectionResult(True, best_score, "已检测到文档边缘", best_corners)
