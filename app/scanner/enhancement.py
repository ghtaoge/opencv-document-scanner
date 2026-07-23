import cv2
import numpy as np

from app.errors import AppError


def enhance_all(image: np.ndarray) -> dict[str, np.ndarray]:
    """Generate every fixed preset from one perspective-corrected color image."""
    if (
        image.dtype != np.uint8
        or image.ndim != 3
        or image.shape[2] != 3
        or image.size == 0
    ):
        raise AppError("INVALID_IMAGE", "图片内容无效", 422)
    # Original means no tonal processing after perspective correction. Copying it
    # also guarantees that later OpenCV operations cannot mutate the source view.
    original = image.copy()
    lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
    l_channel, a_channel, b_channel = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    enhanced_l = clahe.apply(l_channel)
    enhanced = cv2.cvtColor(
        cv2.merge((enhanced_l, a_channel, b_channel)), cv2.COLOR_LAB2BGR
    )
    blurred = cv2.GaussianBlur(enhanced, (0, 0), 1.0)
    enhanced = cv2.addWeighted(enhanced, 1.15, blurred, -0.15, 0)
    # Denoise before unsharp masking so JPEG blocks are not amplified with text
    # edges. The fixed blend is deliberately restrained to avoid visible halos.
    denoised = cv2.bilateralFilter(enhanced, 5, 24, 24)
    soft = cv2.GaussianBlur(denoised, (0, 0), 0.9)
    sharpen = cv2.addWeighted(denoised, 1.35, soft, -0.35, 0)
    gray = cv2.cvtColor(enhanced, cv2.COLOR_BGR2GRAY)
    bw = cv2.adaptiveThreshold(
        gray,
        255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY,
        31,
        15,
    )
    return {
        "original": original,
        "enhanced": enhanced,
        "sharpen": sharpen,
        "gray": gray,
        "bw": bw,
    }
