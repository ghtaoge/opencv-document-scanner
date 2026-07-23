import cv2
import numpy as np

from app.errors import AppError


def enhance_all(image: np.ndarray) -> dict[str, np.ndarray]:
    if (
        image.dtype != np.uint8
        or image.ndim != 3
        or image.shape[2] != 3
        or image.size == 0
    ):
        raise AppError("INVALID_IMAGE", "图片内容无效", 422)
    lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
    l_channel, a_channel, b_channel = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    enhanced_l = clahe.apply(l_channel)
    color = cv2.cvtColor(
        cv2.merge((enhanced_l, a_channel, b_channel)), cv2.COLOR_LAB2BGR
    )
    blurred = cv2.GaussianBlur(color, (0, 0), 1.0)
    color = cv2.addWeighted(color, 1.15, blurred, -0.15, 0)
    gray = cv2.cvtColor(color, cv2.COLOR_BGR2GRAY)
    bw = cv2.adaptiveThreshold(
        gray,
        255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY,
        31,
        15,
    )
    return {"color": color, "gray": gray, "bw": bw}
