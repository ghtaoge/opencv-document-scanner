import cv2
import numpy as np
import pytest

from app.errors import AppError
from app.scanner.transform import order_corners, validate_corners, warp_document


def test_order_corners_returns_tl_tr_br_bl() -> None:
    points = np.array([[90, 90], [10, 10], [10, 90], [90, 10]], dtype=np.float32)
    ordered = order_corners(points)
    np.testing.assert_allclose(
        ordered,
        np.array([[10, 10], [90, 10], [90, 90], [10, 90]], dtype=np.float32),
    )


def test_validate_corners_rejects_self_intersection() -> None:
    bow_tie = np.array([[0.1, 0.1], [0.9, 0.9], [0.9, 0.1], [0.1, 0.9]])
    with pytest.raises(AppError, match="四角") as exc:
        validate_corners(bow_tie, image_width=1000, image_height=1000)
    assert exc.value.code == "INVALID_CORNERS"


def test_warp_document_preserves_expected_orientation() -> None:
    source = np.zeros((120, 160, 3), dtype=np.uint8)
    cv2.rectangle(source, (20, 10), (140, 45), (255, 255, 255), -1)
    corners = np.array([[20, 10], [140, 15], [145, 105], [15, 110]], dtype=np.float32)
    result = warp_document(source, corners, max_side=6000)
    assert result.shape[1] > result.shape[0]
    assert result[: result.shape[0] // 2].mean() > result[result.shape[0] // 2 :].mean()
