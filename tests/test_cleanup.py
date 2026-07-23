from datetime import datetime, timedelta, timezone

from fastapi.testclient import TestClient

from app.config import Settings
from app.main import create_app


def test_expired_task_is_removed_and_returns_not_found(tmp_path, document_jpeg) -> None:
    current = [datetime(2026, 7, 23, tzinfo=timezone.utc)]
    settings = Settings(task_root=tmp_path / "tasks", task_ttl_seconds=1)
    with TestClient(create_app(settings, clock=lambda: current[0])) as client:
        created = client.post(
            "/api/scans",
            files={"file": ("page.jpg", document_jpeg, "image/jpeg")},
        ).json()
        current[0] += timedelta(seconds=2)
        assert client.app.state.task_store.cleanup_expired() == [created["task_id"]]
        response = client.get(created["preview_url"])
    assert response.status_code == 404
    assert response.json()["error"]["code"] == "TASK_NOT_FOUND"
