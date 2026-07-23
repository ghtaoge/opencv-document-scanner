from datetime import datetime, timedelta, timezone

import pytest

from app.services.task_store import TaskStore


def test_store_creates_random_isolated_task_and_deletes_idempotently(tmp_path) -> None:
    now = datetime(2026, 7, 23, tzinfo=timezone.utc)
    store = TaskStore(tmp_path, ttl_seconds=1800, clock=lambda: now)
    task = store.create()
    assert task.path.parent == tmp_path.resolve()
    assert task.path.is_dir()
    store.delete(task.task_id)
    store.delete(task.task_id)
    assert not task.path.exists()


def test_cleanup_skips_locked_task_then_removes_it(tmp_path) -> None:
    current = [datetime(2026, 7, 23, tzinfo=timezone.utc)]
    store = TaskStore(tmp_path, ttl_seconds=1800, clock=lambda: current[0])
    task = store.create()
    with store.locked(task.task_id):
        current[0] += timedelta(seconds=1801)
        assert store.cleanup_expired() == []
        assert task.path.exists()
    assert store.cleanup_expired() == [task.task_id]
    assert not task.path.exists()


def test_store_rejects_path_like_task_id(tmp_path) -> None:
    store = TaskStore(tmp_path, ttl_seconds=1800)
    assert store.delete("../outside") is False
    assert not (tmp_path.parent / "outside").exists()


def test_store_allows_only_named_scan_presets(tmp_path) -> None:
    store = TaskStore(tmp_path, ttl_seconds=1800)
    task = store.create()

    for filename in (
        "scan-original.jpg",
        "scan-enhanced.jpg",
        "scan-sharpen.jpg",
        "scan-gray.jpg",
        "scan-bw.png",
    ):
        store.write_bytes_atomic(task.task_id, filename, b"result")
        assert store.read_bytes(task.task_id, filename) == b"result"

    with pytest.raises(ValueError, match="Unsupported"):
        store.write_bytes_atomic(task.task_id, "other.jpg", b"result")
