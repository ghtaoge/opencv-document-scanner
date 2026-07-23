from collections.abc import Iterator
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from app.config import Settings
from app.main import create_app
from app.services.scan_service import ScanService
from app.services.task_store import TaskStore
from tests.image_factory import encode_jpeg, make_document_image


@pytest.fixture
def anyio_backend() -> str:
    return "asyncio"


@pytest.fixture
def settings(tmp_path: Path) -> Settings:
    return Settings(task_root=tmp_path / "tasks")


@pytest.fixture
def scan_service(settings: Settings) -> ScanService:
    return ScanService(
        settings, TaskStore(settings.task_root, settings.task_ttl_seconds)
    )


@pytest.fixture
def document_jpeg() -> bytes:
    image, _ = make_document_image()
    return encode_jpeg(image)


@pytest.fixture
def client(settings: Settings) -> Iterator[TestClient]:
    with TestClient(create_app(settings)) as test_client:
        yield test_client
