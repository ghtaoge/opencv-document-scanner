import cv2
import numpy as np

from app.errors import AppError


def _invalid() -> AppError:
    return AppError("INVALID_CORNERS", "四角范围无效，请重新调整", 422)


def order_corners(points: np.ndarray) -> np.ndarray:
    value = np.asarray(points, dtype=np.float32)
    if value.shape != (4, 2) or not np.isfinite(value).all():
        raise _invalid()
    center = value.mean(axis=0)
    angles = np.arctan2(value[:, 1] - center[1], value[:, 0] - center[0])
    ordered = value[np.argsort(angles)]
    ordered = np.roll(ordered, -int(np.argmin(ordered.sum(axis=1))), axis=0)
    signed_area = float(
        np.dot(ordered[:, 0], np.roll(ordered[:, 1], -1))
        - np.dot(ordered[:, 1], np.roll(ordered[:, 0], -1))
    )
    if signed_area < 0:
        ordered = ordered[[0, 3, 2, 1]]
    return ordered


def validate_corners(
    points: np.ndarray, image_width: int, image_height: int
) -> np.ndarray:
    normalized = np.asarray(points, dtype=np.float32)
    if normalized.shape != (4, 2) or not np.isfinite(normalized).all():
        raise _invalid()
    if (normalized < 0).any() or (normalized > 1).any():
        raise _invalid()
    pixels = normalized * np.array(
        [image_width - 1, image_height - 1], dtype=np.float32
    )
    contour = pixels.reshape((-1, 1, 2))
    if not cv2.isContourConvex(contour):
        raise _invalid()
    if cv2.contourArea(contour) < image_width * image_height * 0.02:
        raise _invalid()
    width = max(
        np.linalg.norm(pixels[1] - pixels[0]), np.linalg.norm(pixels[2] - pixels[3])
    )
    height = max(
        np.linalg.norm(pixels[3] - pixels[0]), np.linalg.norm(pixels[2] - pixels[1])
    )
    if width < 64 or height < 64:
        raise _invalid()
    return pixels


def warp_document(image: np.ndarray, corners: np.ndarray, max_side: int) -> np.ndarray:
    source = order_corners(corners)
    width = max(
        np.linalg.norm(source[1] - source[0]), np.linalg.norm(source[2] - source[3])
    )
    height = max(
        np.linalg.norm(source[3] - source[0]), np.linalg.norm(source[2] - source[1])
    )
    if width < 64 or height < 64:
        raise _invalid()
    scale = min(1.0, max_side / max(width, height))
    target_width = max(64, int(round(width * scale)))
    target_height = max(64, int(round(height * scale)))
    destination = np.array(
        [
            [0, 0],
            [target_width - 1, 0],
            [target_width - 1, target_height - 1],
            [0, target_height - 1],
        ],
        dtype=np.float32,
    )
    matrix = cv2.getPerspectiveTransform(source, destination)
    return cv2.warpPerspective(
        image,
        matrix,
        (target_width, target_height),
        flags=cv2.INTER_CUBIC,
        borderMode=cv2.BORDER_REPLICATE,
    )
