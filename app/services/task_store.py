from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import shutil
import threading
import uuid

from app.errors import AppError


@dataclass(frozen=True, slots=True)
class TaskWorkspace:
    task_id: str
    path: Path
    created_at: datetime


class TaskStore:
    ALLOWED_FILES = {
        "source.bin",
        "preview.jpg",
        "scan-original.jpg",
        "scan-enhanced.jpg",
        "scan-sharpen.jpg",
        "scan-gray.jpg",
        "scan-bw.png",
        "metadata.json",
    }

    def __init__(
        self,
        root: Path,
        ttl_seconds: int,
        clock: Callable[[], datetime] | None = None,
    ) -> None:
        self.root = root.resolve()
        self.root.mkdir(parents=True, exist_ok=True)
        self.ttl_seconds = ttl_seconds
        self.clock = clock or (lambda: datetime.now(timezone.utc))
        self._locks: dict[str, threading.RLock] = {}
        self._active: dict[str, int] = {}
        self._guard = threading.Lock()

    @staticmethod
    def _validated_id(task_id: str) -> str | None:
        try:
            parsed = uuid.UUID(task_id)
        except (ValueError, AttributeError, TypeError):
            return None
        canonical = str(parsed)
        return canonical if canonical == task_id else None

    def _lock_for(self, task_id: str) -> threading.RLock:
        with self._guard:
            return self._locks.setdefault(task_id, threading.RLock())

    @staticmethod
    def _created_at(metadata: dict) -> datetime:
        created = datetime.fromisoformat(str(metadata["created_at"]))
        if created.tzinfo is None:
            created = created.replace(tzinfo=timezone.utc)
        return created.astimezone(timezone.utc)

    def _path_for(self, task_id: str) -> Path:
        return self.root / task_id

    @staticmethod
    def _write_json(path: Path, data: dict) -> None:
        temporary = path.with_name(f"{path.name}.tmp")
        temporary.write_text(
            json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        os.replace(temporary, path)

    def create(self) -> TaskWorkspace:
        task_id = str(uuid.uuid4())
        created_at = self.clock().astimezone(timezone.utc)
        path = self._path_for(task_id)
        path.mkdir(parents=True, exist_ok=False)
        self._lock_for(task_id)
        self._write_json(path / "metadata.json", {"created_at": created_at.isoformat()})
        return TaskWorkspace(task_id, path, created_at)

    @contextmanager
    def locked(self, task_id: str) -> Iterator[TaskWorkspace]:
        canonical = self._validated_id(task_id)
        if canonical is None:
            raise self.not_found()
        lock = self._lock_for(canonical)
        with lock:
            try:
                with self._guard:
                    self._active[canonical] = self._active.get(canonical, 0) + 1
                path = self._path_for(canonical)
                metadata_path = path / "metadata.json"
                if not path.is_dir() or not metadata_path.is_file():
                    raise self.not_found()
                try:
                    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
                    created_at = self._created_at(metadata)
                except (OSError, ValueError, KeyError, TypeError, json.JSONDecodeError):
                    raise self.not_found() from None
                age = (
                    self.clock().astimezone(timezone.utc) - created_at
                ).total_seconds()
                if age >= self.ttl_seconds:
                    raise self.not_found()
                yield TaskWorkspace(canonical, path, created_at)
            finally:
                with self._guard:
                    remaining = self._active.get(canonical, 1) - 1
                    if remaining > 0:
                        self._active[canonical] = remaining
                    else:
                        self._active.pop(canonical, None)

    @staticmethod
    def not_found() -> AppError:
        return AppError("TASK_NOT_FOUND", "扫描任务不存在或已过期，请重新上传", 404)

    def read_metadata(self, task_id: str) -> dict:
        with self.locked(task_id) as workspace:
            try:
                return json.loads(
                    (workspace.path / "metadata.json").read_text(encoding="utf-8")
                )
            except (OSError, json.JSONDecodeError):
                raise self.not_found() from None

    def write_metadata(self, task_id: str, data: dict) -> None:
        with self.locked(task_id) as workspace:
            self._write_json(workspace.path / "metadata.json", data)

    def write_bytes_atomic(self, task_id: str, filename: str, content: bytes) -> None:
        if filename not in self.ALLOWED_FILES or filename == "metadata.json":
            raise ValueError("Unsupported task filename")
        with self.locked(task_id) as workspace:
            destination = workspace.path / filename
            temporary = destination.with_name(f"{destination.name}.tmp")
            temporary.write_bytes(content)
            os.replace(temporary, destination)

    def read_bytes(self, task_id: str, filename: str) -> bytes:
        if filename not in self.ALLOWED_FILES or filename == "metadata.json":
            raise ValueError("Unsupported task filename")
        with self.locked(task_id) as workspace:
            try:
                return (workspace.path / filename).read_bytes()
            except FileNotFoundError:
                raise AppError("TASK_FILE_NOT_FOUND", "任务文件不存在", 404) from None

    def delete(self, task_id: str) -> bool:
        canonical = self._validated_id(task_id)
        if canonical is None:
            return False
        lock = self._lock_for(canonical)
        with lock:
            path = self._path_for(canonical)
            existed = path.is_dir()
            if existed:
                shutil.rmtree(path, ignore_errors=True)
        with self._guard:
            self._locks.pop(canonical, None)
            self._active.pop(canonical, None)
        return existed

    def cleanup_expired(self) -> list[str]:
        removed: list[str] = []
        now = self.clock().astimezone(timezone.utc)
        for path in tuple(self.root.iterdir()):
            if not path.is_dir():
                continue
            task_id = self._validated_id(path.name)
            if task_id is None:
                continue
            lock = self._lock_for(task_id)
            with self._guard:
                if self._active.get(task_id, 0) > 0:
                    continue
            if not lock.acquire(blocking=False):
                continue
            try:
                try:
                    metadata = json.loads(
                        (path / "metadata.json").read_text(encoding="utf-8")
                    )
                    created_at = self._created_at(metadata)
                    expired = (now - created_at).total_seconds() >= self.ttl_seconds
                except (OSError, ValueError, KeyError, TypeError, json.JSONDecodeError):
                    expired = True
                if expired:
                    shutil.rmtree(path, ignore_errors=True)
                    removed.append(task_id)
            finally:
                lock.release()
            if task_id in removed:
                with self._guard:
                    self._locks.pop(task_id, None)
                    self._active.pop(task_id, None)
        return removed
