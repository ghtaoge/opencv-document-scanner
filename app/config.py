from dataclasses import dataclass
from pathlib import Path
import os
import tempfile


@dataclass(frozen=True, slots=True)
class Settings:
    task_root: Path = Path(tempfile.gettempdir()) / "opencv-document-scanner"
    max_upload_bytes: int = 15 * 1024 * 1024
    max_pixels: int = 30_000_000
    min_side: int = 160
    preview_max_side: int = 1600
    output_max_side: int = 6000
    auto_process_confidence: float = 0.78
    task_ttl_seconds: int = 30 * 60
    cleanup_interval_seconds: int = 5 * 60

    @classmethod
    def from_env(cls) -> "Settings":
        task_root = os.getenv("SCANNER_TASK_ROOT")
        return cls(task_root=Path(task_root)) if task_root else cls()
