import cv2
import numpy as np


def make_document_image(
    width: int = 1000, height: int = 800
) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(20260723)
    background = np.full((height, width, 3), (44, 49, 52), dtype=np.uint8)
    noise = rng.normal(0, 5, background.shape).astype(np.int16)
    background = np.clip(background.astype(np.int16) + noise, 0, 255).astype(np.uint8)
    corners_px = np.array(
        [
            [width * 0.14, height * 0.12],
            [width * 0.88, height * 0.16],
            [width * 0.84, height * 0.90],
            [width * 0.10, height * 0.84],
        ],
        dtype=np.float32,
    )
    cv2.fillConvexPoly(background, corners_px.astype(np.int32), (238, 240, 235))
    for index in range(9):
        start_y = int(height * (0.28 + index * 0.05))
        left = int(width * (0.22 - index * 0.004))
        right = int(width * (0.76 + index * 0.003))
        cv2.line(background, (left, start_y), (right, start_y + 4), (55, 58, 57), 4)
    cv2.putText(
        background,
        "DOCUMENT",
        (int(width * 0.24), int(height * 0.23)),
        cv2.FONT_HERSHEY_SIMPLEX,
        max(0.8, width / 900),
        (28, 31, 30),
        3,
        cv2.LINE_AA,
    )
    normalized = corners_px / np.array([width - 1, height - 1], dtype=np.float32)
    return background, normalized


def make_no_document_image(width: int = 800, height: int = 600) -> np.ndarray:
    rng = np.random.default_rng(20260723)
    image = rng.integers(35, 75, size=(height, width, 3), dtype=np.uint8)
    for x in range(0, width, 80):
        cv2.circle(image, (x + 20, (x * 3) % height), 18, (80, 86, 89), -1)
    return image


def make_shadowed_document_image() -> tuple[np.ndarray, np.ndarray]:
    image, corners = make_document_image(1000, 800)
    shadow = np.linspace(0.48, 1.0, image.shape[1], dtype=np.float32)[None, :, None]
    shaded = np.clip(image.astype(np.float32) * shadow, 0, 255).astype(np.uint8)
    return shaded, corners


def make_low_contrast_document_image() -> tuple[np.ndarray, np.ndarray]:
    image, corners = make_document_image(1000, 800)
    return cv2.convertScaleAbs(image, alpha=0.42, beta=92), corners


def make_broken_edge_document_image() -> tuple[np.ndarray, np.ndarray]:
    image, corners = make_document_image(1000, 800)
    points = (corners * np.array([999, 799], np.float32)).astype(np.int32)
    background_color = (48, 53, 56)
    for start, end in zip(points, np.roll(points, -1, axis=0), strict=True):
        midpoint = ((start + end) / 2).astype(np.int32)
        cv2.circle(image, tuple(midpoint), 105, background_color, -1, cv2.LINE_AA)
    return image, corners


def encode_jpeg(image: np.ndarray) -> bytes:
    ok, encoded = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, 95])
    if not ok:
        raise RuntimeError("JPEG encoding failed")
    return encoded.tobytes()


def encode_png(image: np.ndarray) -> bytes:
    ok, encoded = cv2.imencode(".png", image, [cv2.IMWRITE_PNG_COMPRESSION, 3])
    if not ok:
        raise RuntimeError("PNG encoding failed")
    return encoded.tobytes()
