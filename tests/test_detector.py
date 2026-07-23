import numpy as np

from app.scanner.detector import detect_document
from tests.image_factory import make_document_image, make_no_document_image


def test_detect_document_finds_perspective_page() -> None:
    image, expected = make_document_image(width=1000, height=800)
    result = detect_document(image, preview_max_side=1600)
    assert result.detected is True
    assert result.confidence >= 0.55
    np.testing.assert_allclose(result.corners, expected, atol=0.04)


def test_detect_document_returns_manual_fallback_for_background() -> None:
    result = detect_document(make_no_document_image(800, 600), preview_max_side=1600)
    assert result.detected is False
    assert result.confidence < 0.55
    np.testing.assert_allclose(
        result.corners,
        np.array([[0.05, 0.05], [0.95, 0.05], [0.95, 0.95], [0.05, 0.95]]),
    )
