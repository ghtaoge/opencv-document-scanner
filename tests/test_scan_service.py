from io import BytesIO

import pytest
from starlette.datastructures import Headers, UploadFile

from app.config import Settings
from app.errors import AppError
from app.services.scan_service import ScanService
from app.services.task_store import TaskStore
from tests.image_factory import (
    encode_jpeg,
    make_document_image,
    make_no_document_image,
)


def make_upload(content: bytes, content_type: str = "image/jpeg") -> UploadFile:
    return UploadFile(
        filename="document.jpg",
        file=BytesIO(content),
        headers=Headers({"content-type": content_type}),
    )


@pytest.mark.anyio
async def test_create_scan_returns_detection_and_preview(tmp_path) -> None:
    settings = Settings(task_root=tmp_path / "tasks")
    store = TaskStore(settings.task_root, settings.task_ttl_seconds)
    service = ScanService(settings, store)
    image, _ = make_document_image(1000, 800)
    result = await service.create_scan(make_upload(encode_jpeg(image)))
    assert result.image.width == 1000
    assert result.image.height == 800
    assert len(result.corners) == 4
    assert result.preview_url.endswith("/preview")
    assert store.read_bytes(result.task_id, "preview.jpg").startswith(b"\xff\xd8")


@pytest.mark.anyio
async def test_create_scan_rejects_unsupported_gif_and_rolls_back(tmp_path) -> None:
    settings = Settings(task_root=tmp_path / "tasks")
    store = TaskStore(settings.task_root, settings.task_ttl_seconds)
    service = ScanService(settings, store)
    gif = b"GIF89a\x01\x00\x01\x00\x80\x00\x00\x00\x00\x00\xff\xff\xff!\xf9\x04\x01\x00\x00\x00\x00,\x00\x00\x00\x00\x01\x00\x01\x00\x00\x02\x02D\x01\x00;"
    with pytest.raises(AppError) as exc:
        await service.create_scan(make_upload(gif, "image/gif"))
    assert exc.value.code == "UNSUPPORTED_IMAGE_FORMAT"
    assert exc.value.status_code == 415
    assert list(settings.task_root.glob("*")) == []


@pytest.mark.anyio
async def test_create_scan_enforces_byte_limit(tmp_path) -> None:
    settings = Settings(task_root=tmp_path / "tasks", max_upload_bytes=32)
    service = ScanService(
        settings, TaskStore(settings.task_root, settings.task_ttl_seconds)
    )
    with pytest.raises(AppError) as exc:
        await service.create_scan(make_upload(b"x" * 33))
    assert exc.value.code == "UPLOAD_TOO_LARGE"


@pytest.mark.anyio
async def test_create_scan_exposes_backend_review_decision(tmp_path) -> None:
    settings = Settings(
        task_root=tmp_path / "tasks", auto_process_confidence=0.70
    )
    service = ScanService(
        settings, TaskStore(settings.task_root, settings.task_ttl_seconds)
    )
    image, _ = make_document_image()

    created = await service.create_scan(make_upload(encode_jpeg(image)))

    assert created.detection.detected is True
    assert created.detection.review_required is (
        created.detection.confidence < settings.auto_process_confidence
    )


@pytest.mark.anyio
async def test_no_document_always_requires_review(tmp_path) -> None:
    settings = Settings(task_root=tmp_path / "tasks")
    service = ScanService(
        settings, TaskStore(settings.task_root, settings.task_ttl_seconds)
    )

    created = await service.create_scan(
        make_upload(encode_jpeg(make_no_document_image()))
    )

    assert created.detection.review_required is True
