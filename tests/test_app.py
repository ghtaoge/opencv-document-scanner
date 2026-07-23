from pathlib import Path

from fastapi.testclient import TestClient

from app.config import Settings
from app.main import create_app


def test_health_reports_opencv_without_exposing_paths(tmp_path: Path) -> None:
    settings = Settings(task_root=tmp_path / "tasks")
    with TestClient(create_app(settings)) as client:
        response = client.get("/api/health")
    assert response.status_code == 200
    assert response.json()["status"] == "ok"
    assert response.json()["opencv_version"]
    assert str(tmp_path) not in response.text


def test_homepage_serves_scanner_workbench(tmp_path: Path) -> None:
    settings = Settings(task_root=tmp_path / "tasks")
    with TestClient(create_app(settings)) as client:
        response = client.get("/")
    assert response.status_code == 200
    assert "OpenCV 文档扫描器" in response.text
    assert 'id="file-input"' in response.text
