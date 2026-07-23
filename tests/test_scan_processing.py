import cv2
import numpy as np
import pytest

from app.errors import AppError
from app.models import Point
from tests.image_factory import encode_jpeg, make_document_image
from tests.test_scan_service import make_upload


@pytest.mark.anyio
async def test_process_scan_writes_five_outputs(scan_service) -> None:
    image, expected = make_document_image(1000, 800)
    created = await scan_service.create_scan(make_upload(encode_jpeg(image)))
    corners = [Point(x=float(x), y=float(y)) for x, y in expected]
    result = scan_service.process_scan(created.task_id, corners)
    assert set(result.results) == {"original", "enhanced", "sharpen", "gray", "bw"}
    original, original_type, original_name = scan_service.read_result(
        created.task_id, "original"
    )
    sharpen, sharpen_type, sharpen_name = scan_service.read_result(
        created.task_id, "sharpen"
    )
    bw, bw_type, bw_name = scan_service.read_result(created.task_id, "bw")
    assert original_type == "image/jpeg" and original_name == "scan-original.jpg"
    assert sharpen_type == "image/jpeg" and sharpen_name == "scan-sharpen.jpg"
    assert bw_type == "image/png" and bw_name == "scan-bw.png"
    assert cv2.imdecode(np.frombuffer(original, np.uint8), cv2.IMREAD_COLOR).size > 0
    assert cv2.imdecode(np.frombuffer(sharpen, np.uint8), cv2.IMREAD_COLOR).size > 0
    assert cv2.imdecode(np.frombuffer(bw, np.uint8), cv2.IMREAD_GRAYSCALE).size > 0


@pytest.mark.anyio
async def test_process_scan_rejects_invalid_geometry(scan_service) -> None:
    image, _ = make_document_image(1000, 800)
    created = await scan_service.create_scan(make_upload(encode_jpeg(image)))
    invalid = [
        Point(x=0.1, y=0.1),
        Point(x=0.9, y=0.9),
        Point(x=0.9, y=0.1),
        Point(x=0.1, y=0.9),
    ]
    with pytest.raises(AppError) as exc:
        scan_service.process_scan(created.task_id, invalid)
    assert exc.value.code == "INVALID_CORNERS"
