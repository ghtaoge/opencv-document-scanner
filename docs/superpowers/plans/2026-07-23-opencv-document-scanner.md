# OpenCV Document Scanner Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build a responsive FastAPI/OpenCV web application that detects a photographed document, lets the user correct its four corners, and downloads color, grayscale, and black-and-white scans without retaining history.

**Architecture:** A single FastAPI process serves a native ES-module frontend and a short-lived scan API. Pure OpenCV modules perform detection, geometry, and enhancement; a task store owns isolated on-disk workspaces and fixed 30-minute expiry; the browser keeps only the active task ID and normalized corner coordinates.

**Tech Stack:** Python 3.11+, FastAPI, Uvicorn, OpenCV headless, NumPy, Pillow, pytest/httpx, native HTML/CSS/JavaScript, Node's built-in test runner, Playwright.

---

## File Map

Create the following focused units before adding behavior outside their stated responsibility:

- `app/main.py`: application factory, lifespan cleanup loop, static mounting, and exception handlers.
- `app/config.py`: immutable runtime limits and task-root configuration.
- `app/errors.py`: structured application exceptions and public error codes.
- `app/models.py`: Pydantic request/response contracts shared by API routes.
- `app/api.py`: scan, preview, result, delete, and health HTTP routes.
- `app/scanner/transform.py`: corner ordering, geometry validation, output sizing, and perspective warp.
- `app/scanner/detector.py`: preview-scale contour detection and fallback corners.
- `app/scanner/enhancement.py`: color, grayscale, and black-and-white rendering.
- `app/services/task_store.py`: random task directories, metadata, per-task locks, atomic files, and expiry cleanup.
- `app/services/scan_service.py`: upload validation/orientation and orchestration of scanner modules.
- `app/static/index.html`: semantic workbench states and accessible controls.
- `app/static/styles.css`: responsive workbench layout and visual states.
- `app/static/js/api.js`: fetch wrapper and structured API errors.
- `app/static/js/geometry.js`: pure Canvas/image coordinate conversions.
- `app/static/js/corner-editor.js`: pointer interaction, polygon overlay, and magnifier.
- `app/static/js/camera.js`: secure-context camera acquisition and single-frame capture.
- `app/static/js/app.js`: explicit UI state machine and end-to-end workflow.
- `tests/`: Python unit/API tests and deterministic generated image fixtures.
- `tests/js/geometry.test.js`: pure JavaScript coordinate tests.
- `tests/e2e/scanner.spec.js`: desktop/mobile workflow and camera fallback checks.
- `scripts/generate_test_fixtures.py`: deterministic local image generation for E2E tests.
- `playwright.config.js`: local-server browser test configuration.
- `README.md`: setup, privacy boundary, run, API, and verification instructions.

### Task 1: Bootstrap the Application and Contracts

**Files:**
- Create: `.gitignore`
- Create: `requirements.txt`
- Create: `requirements-dev.txt`
- Create: `pyproject.toml`
- Create: `package.json`
- Create: `app/__init__.py`
- Create: `app/config.py`
- Create: `app/errors.py`
- Create: `app/models.py`
- Create: `app/main.py`
- Create: `app/static/index.html`
- Test: `tests/__init__.py`
- Test: `tests/conftest.py`
- Test: `tests/test_app.py`

- [ ] **Step 1: Add reproducible dependency and test configuration**

Use the versions already proven in neighboring workspace projects, adding Pillow for EXIF handling and Playwright for browser verification:

```text
# requirements.txt
fastapi==0.115.6
uvicorn[standard]==0.34.0
python-multipart==0.0.20
opencv-python-headless==5.0.0.93
numpy==2.2.1
Pillow==11.1.0
```

```text
# requirements-dev.txt
-r requirements.txt
pytest==8.3.4
httpx==0.28.1
```

```toml
# pyproject.toml
[tool.pytest.ini_options]
testpaths = ["tests"]
addopts = "-q -p no:cacheprovider"
```

```json
{
  "name": "opencv-document-scanner",
  "version": "0.1.0",
  "private": true,
  "type": "module",
  "scripts": {
    "test:js": "node --test tests/js/*.test.js",
    "pretest:e2e": "python scripts/generate_test_fixtures.py",
    "test:e2e": "playwright test"
  },
  "devDependencies": {
    "@playwright/test": "1.61.1",
    "lucide-static": "0.468.0"
  }
}
```

Ignore only generated state:

```gitignore
.venv/
__pycache__/
*.py[cod]
.pytest_cache/
node_modules/
playwright-report/
test-results/
data/tasks/
tests/fixtures/generated-*
```

- [ ] **Step 2: Install development dependencies**

Run:

```powershell
python -m pip install -r requirements-dev.txt
npm install
npx playwright install chromium
```

Expected: all commands exit `0`; `python -c "import cv2, fastapi, PIL"` and `npx playwright --version` succeed.

- [ ] **Step 3: Write failing app and contract tests**

Create `tests/conftest.py` with a settings factory and `tests/test_app.py` with these assertions:

```python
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
```

- [ ] **Step 4: Run the focused tests and confirm the expected failure**

Run: `python -m pytest tests/test_app.py -q`

Expected: collection fails with `ModuleNotFoundError: No module named 'app.config'`.

- [ ] **Step 5: Implement configuration, errors, contracts, and the minimal app factory**

Use these exact public contracts:

```python
# app/config.py
from dataclasses import dataclass
from pathlib import Path
import tempfile


@dataclass(frozen=True, slots=True)
class Settings:
    task_root: Path = Path(tempfile.gettempdir()) / "opencv-document-scanner"
    max_upload_bytes: int = 15 * 1024 * 1024
    max_pixels: int = 30_000_000
    min_side: int = 160
    preview_max_side: int = 1600
    output_max_side: int = 6000
    task_ttl_seconds: int = 30 * 60
    cleanup_interval_seconds: int = 5 * 60
```

```python
# app/errors.py
from typing import Any


class AppError(Exception):
    def __init__(
        self,
        code: str,
        message: str,
        status_code: int,
        details: dict[str, Any] | None = None,
    ) -> None:
        super().__init__(message)
        self.code = code
        self.message = message
        self.status_code = status_code
        self.details = details
```

```python
# app/models.py
from pydantic import BaseModel, Field, field_validator


class Point(BaseModel):
    x: float = Field(ge=0.0, le=1.0)
    y: float = Field(ge=0.0, le=1.0)


class ProcessRequest(BaseModel):
    corners: list[Point]

    @field_validator("corners")
    @classmethod
    def require_four_corners(cls, value: list[Point]) -> list[Point]:
        if len(value) != 4:
            raise ValueError("必须提供四个角点")
        return value
```

Implement `create_app(settings: Settings | None = None, clock=None) -> FastAPI` in `app/main.py`. Reserve `clock` for the Task 5 store injection; it is unused by the Task 1 shell. The factory must create `settings.task_root`, expose `GET /api/health` with only `status` and `opencv_version`, mount `/static`, return `app/static/index.html` from `/`, and translate `AppError` to `{"error": {"code", "message", optional "details"}}`. Add a generic `HTTPException` handler with the same envelope. Keep `app = create_app()` at module scope for Uvicorn.

Create a minimal UTF-8 `app/static/index.html` containing the app title and a hidden `<input id="file-input" type="file" accept="image/jpeg,image/png,image/webp">`; Task 9 replaces the body with the complete workbench.

- [ ] **Step 6: Run the focused tests**

Run: `python -m pytest tests/test_app.py -q`

Expected: `2 passed`.

- [ ] **Step 7: Commit the bootstrap**

```powershell
git add .gitignore requirements.txt requirements-dev.txt pyproject.toml package.json package-lock.json app tests
git commit -m "chore: bootstrap document scanner app"
```

### Task 2: Implement Perspective Geometry

**Files:**
- Create: `app/scanner/__init__.py`
- Create: `app/scanner/transform.py`
- Test: `tests/test_transform.py`

- [ ] **Step 1: Write failing geometry tests**

```python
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
    cv2.putText(source, "TOP", (45, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
    corners = np.array([[20, 10], [140, 15], [145, 105], [15, 110]], dtype=np.float32)
    result = warp_document(source, corners, max_side=6000)
    assert result.shape[1] > result.shape[0]
    assert result[: result.shape[0] // 2].mean() > result[result.shape[0] // 2 :].mean()
```

- [ ] **Step 2: Verify the tests fail**

Run: `python -m pytest tests/test_transform.py -q`

Expected: import failure for `app.scanner.transform`.

- [ ] **Step 3: Implement ordering, validation, and warp**

Implement `app/scanner/transform.py` with these exact semantics:

```python
import cv2
import numpy as np

from app.errors import AppError


def _invalid() -> AppError:
    return AppError("INVALID_CORNERS", "四角范围无效，请重新调整", 422)


def order_corners(points: np.ndarray) -> np.ndarray:
    value = np.asarray(points, dtype=np.float32)
    if value.shape != (4, 2) or not np.isfinite(value).all():
        raise _invalid()
    center = value.mean(axis=0)
    angles = np.arctan2(value[:, 1] - center[1], value[:, 0] - center[0])
    ordered = value[np.argsort(angles)]
    ordered = np.roll(ordered, -int(np.argmin(ordered.sum(axis=1))), axis=0)
    signed_area = float(
        np.dot(ordered[:, 0], np.roll(ordered[:, 1], -1))
        - np.dot(ordered[:, 1], np.roll(ordered[:, 0], -1))
    )
    if signed_area < 0:
        ordered = ordered[[0, 3, 2, 1]]
    return ordered


def validate_corners(points: np.ndarray, image_width: int, image_height: int) -> np.ndarray:
    normalized = np.asarray(points, dtype=np.float32)
    if normalized.shape != (4, 2) or not np.isfinite(normalized).all():
        raise _invalid()
    if (normalized < 0).any() or (normalized > 1).any():
        raise _invalid()
    pixels = normalized * np.array([image_width - 1, image_height - 1], dtype=np.float32)
    contour = pixels.reshape((-1, 1, 2))
    if not cv2.isContourConvex(contour):
        raise _invalid()
    if cv2.contourArea(contour) < image_width * image_height * 0.02:
        raise _invalid()
    width = max(np.linalg.norm(pixels[1] - pixels[0]), np.linalg.norm(pixels[2] - pixels[3]))
    height = max(np.linalg.norm(pixels[3] - pixels[0]), np.linalg.norm(pixels[2] - pixels[1]))
    if width < 64 or height < 64:
        raise _invalid()
    return pixels


def warp_document(image: np.ndarray, corners: np.ndarray, max_side: int) -> np.ndarray:
    source = order_corners(corners)
    width = max(np.linalg.norm(source[1] - source[0]), np.linalg.norm(source[2] - source[3]))
    height = max(np.linalg.norm(source[3] - source[0]), np.linalg.norm(source[2] - source[1]))
    if width < 64 or height < 64:
        raise _invalid()
    scale = min(1.0, max_side / max(width, height))
    target_width = max(64, int(round(width * scale)))
    target_height = max(64, int(round(height * scale)))
    destination = np.array(
        [[0, 0], [target_width - 1, 0], [target_width - 1, target_height - 1], [0, target_height - 1]],
        dtype=np.float32,
    )
    matrix = cv2.getPerspectiveTransform(source, destination)
    return cv2.warpPerspective(
        image,
        matrix,
        (target_width, target_height),
        flags=cv2.INTER_CUBIC,
        borderMode=cv2.BORDER_REPLICATE,
    )
```

Do not replace centroid/angle ordering with the sum/difference-only shortcut; it is ambiguous for strongly rotated quadrilaterals.

- [ ] **Step 4: Run geometry tests**

Run: `python -m pytest tests/test_transform.py -q`

Expected: `3 passed`.

- [ ] **Step 5: Commit geometry**

```powershell
git add app/scanner tests/test_transform.py
git commit -m "feat: add perspective transform geometry"
```

### Task 3: Implement Scan Enhancement Modes

**Files:**
- Create: `app/scanner/enhancement.py`
- Test: `tests/test_enhancement.py`

- [ ] **Step 1: Write failing enhancement tests**

```python
import numpy as np

from app.scanner.enhancement import enhance_all


def test_enhance_all_returns_stable_modes_and_shapes() -> None:
    gradient = np.tile(np.arange(64, dtype=np.uint8), (48, 1)) * 4
    image = np.dstack([gradient, gradient, gradient])

    results = enhance_all(image)

    assert set(results) == {"color", "gray", "bw"}
    assert results["color"].shape == (48, 64, 3)
    assert results["gray"].shape == (48, 64)
    assert results["bw"].shape == (48, 64)
    assert set(np.unique(results["bw"])).issubset({0, 255})


def test_enhancement_does_not_mutate_input() -> None:
    image = np.full((80, 60, 3), 127, dtype=np.uint8)
    original = image.copy()
    enhance_all(image)
    np.testing.assert_array_equal(image, original)
```

- [ ] **Step 2: Verify the tests fail**

Run: `python -m pytest tests/test_enhancement.py -q`

Expected: import failure for `app.scanner.enhancement`.

- [ ] **Step 3: Implement deterministic enhancement**

Implement `enhance_all(image: np.ndarray) -> dict[str, np.ndarray]` with these fixed operations:

```python
lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
l_channel, a_channel, b_channel = cv2.split(lab)
clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
enhanced_l = clahe.apply(l_channel)
color = cv2.cvtColor(cv2.merge((enhanced_l, a_channel, b_channel)), cv2.COLOR_LAB2BGR)
blurred = cv2.GaussianBlur(color, (0, 0), 1.0)
color = cv2.addWeighted(color, 1.15, blurred, -0.15, 0)
gray = cv2.cvtColor(color, cv2.COLOR_BGR2GRAY)
bw = cv2.adaptiveThreshold(
    gray,
    255,
    cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
    cv2.THRESH_BINARY,
    31,
    15,
)
return {"color": color, "gray": gray, "bw": bw}
```

Validate that input is non-empty BGR `uint8`; invalid arrays raise `AppError("INVALID_IMAGE", "图片内容无效", 422)`.

- [ ] **Step 4: Run enhancement tests**

Run: `python -m pytest tests/test_enhancement.py -q`

Expected: `2 passed`.

- [ ] **Step 5: Commit enhancement modes**

```powershell
git add app/scanner/enhancement.py tests/test_enhancement.py
git commit -m "feat: add document enhancement modes"
```

### Task 4: Implement Document Detection and Fallback

**Files:**
- Create: `app/scanner/detector.py`
- Create: `tests/image_factory.py`
- Test: `tests/test_detector.py`

- [ ] **Step 1: Create deterministic image helpers and failing detector tests**

`tests/image_factory.py` must generate a pale document polygon on a textured dark background with optional perspective and shadow. Use a fixed NumPy random seed and return BGR arrays, not files.

```python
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
```

- [ ] **Step 2: Verify detector tests fail**

Run: `python -m pytest tests/test_detector.py -q`

Expected: import failure for `app.scanner.detector`.

- [ ] **Step 3: Implement scored contour detection**

Implement `app/scanner/detector.py` as follows:

```python
from dataclasses import dataclass

import cv2
import numpy as np

from app.scanner.transform import order_corners


@dataclass(frozen=True, slots=True)
class DetectionResult:
    detected: bool
    confidence: float
    message: str
    corners: np.ndarray


FALLBACK = np.array([[0.05, 0.05], [0.95, 0.05], [0.95, 0.95], [0.05, 0.95]])


def detect_document(image: np.ndarray, preview_max_side: int) -> DetectionResult:
    height, width = image.shape[:2]
    scale = min(1.0, preview_max_side / max(width, height))
    working = cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA) if scale < 1 else image
    work_height, work_width = working.shape[:2]
    gray = cv2.cvtColor(working, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    median = float(np.median(blurred))
    edges = cv2.Canny(blurred, int(max(0, 0.66 * median)), int(min(255, 1.33 * median)))
    kernel = np.ones((5, 5), dtype=np.uint8)
    closed = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, kernel)
    contours, _ = cv2.findContours(closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    frame_area = float(work_width * work_height)
    frame_center = np.array([work_width / 2, work_height / 2])
    half_diagonal = float(np.linalg.norm(frame_center))
    best_score = 0.0
    best_corners = None

    for contour in sorted(contours, key=cv2.contourArea, reverse=True):
        area = float(cv2.contourArea(contour))
        area_ratio = area / frame_area
        if area_ratio < 0.10:
            continue
        perimeter = cv2.arcLength(contour, True)
        candidate = cv2.approxPolyDP(contour, 0.02 * perimeter, True)
        if len(candidate) != 4 or not cv2.isContourConvex(candidate):
            continue
        rect_width, rect_height = cv2.minAreaRect(candidate)[1]
        rect_area = max(1.0, float(rect_width * rect_height))
        rectangularity = min(1.0, area / rect_area)
        center = candidate.reshape(4, 2).mean(axis=0)
        center_score = max(0.0, 1.0 - float(np.linalg.norm(center - frame_center)) / half_diagonal)
        score = min(1.0, 0.55 * area_ratio + 0.25 * rectangularity + 0.20 * center_score)
        if score > best_score:
            ordered = order_corners(candidate.reshape(4, 2))
            best_corners = ordered / np.array([work_width - 1, work_height - 1], dtype=np.float32)
            best_score = score

    if best_corners is None or best_score < 0.55:
        return DetectionResult(False, best_score, "未可靠检测到文档，请手动调整四角", FALLBACK.copy())
    return DetectionResult(True, best_score, "已检测到文档边缘", best_corners)
```

- [ ] **Step 4: Run detector tests**

Run: `python -m pytest tests/test_detector.py -q`

Expected: `2 passed`.

- [ ] **Step 5: Commit detection**

```powershell
git add app/scanner/detector.py tests/image_factory.py tests/test_detector.py
git commit -m "feat: detect document contours"
```

### Task 5: Build the Expiring Task Store

**Files:**
- Create: `app/services/__init__.py`
- Create: `app/services/task_store.py`
- Test: `tests/test_task_store.py`

- [ ] **Step 1: Write failing lifecycle and lock tests**

```python
from datetime import datetime, timedelta, timezone

from app.services.task_store import TaskStore


def test_store_creates_random_isolated_task_and_deletes_idempotently(tmp_path) -> None:
    now = datetime(2026, 7, 23, tzinfo=timezone.utc)
    store = TaskStore(tmp_path, ttl_seconds=1800, clock=lambda: now)

    task = store.create()

    assert task.path.parent == tmp_path.resolve()
    assert task.path.is_dir()
    assert task.task_id not in {"", ".", ".."}
    store.delete(task.task_id)
    store.delete(task.task_id)
    assert not task.path.exists()


def test_cleanup_skips_locked_task_then_removes_it(tmp_path) -> None:
    current = [datetime(2026, 7, 23, tzinfo=timezone.utc)]
    store = TaskStore(tmp_path, ttl_seconds=1800, clock=lambda: current[0])
    task = store.create()
    current[0] += timedelta(seconds=1801)

    with store.locked(task.task_id):
        assert store.cleanup_expired() == []
        assert task.path.exists()

    assert store.cleanup_expired() == [task.task_id]
    assert not task.path.exists()


def test_store_rejects_path_like_task_id(tmp_path) -> None:
    store = TaskStore(tmp_path, ttl_seconds=1800)
    assert store.delete("../outside") is False
    assert (tmp_path.parent / "outside").exists() is False
```

- [ ] **Step 2: Verify task-store tests fail**

Run: `python -m pytest tests/test_task_store.py -q`

Expected: import failure for `app.services.task_store`.

- [ ] **Step 3: Implement isolated workspaces, metadata, and nonblocking cleanup**

Define these public types and methods in `task_store.py`:

```python
@dataclass(frozen=True, slots=True)
class TaskWorkspace:
    task_id: str
    path: Path
    created_at: datetime


class TaskStore:
    ALLOWED_FILES = {
        "source.bin",
        "preview.jpg",
        "scan-color.jpg",
        "scan-gray.jpg",
        "scan-bw.png",
        "metadata.json",
    }

    def __init__(self, root: Path, ttl_seconds: int, clock=None) -> None:
        self.root = root.resolve()
        self.root.mkdir(parents=True, exist_ok=True)
        self.ttl_seconds = ttl_seconds
        self.clock = clock or (lambda: datetime.now(timezone.utc))
        self._locks: dict[str, threading.RLock] = {}
        self._guard = threading.Lock()

    def create(self) -> TaskWorkspace:
        task_id = str(uuid.uuid4())
        created_at = self.clock()
        path = self.root / task_id
        path.mkdir(parents=True, exist_ok=False)
        with self._guard:
            self._locks[task_id] = threading.RLock()
        self.write_metadata(task_id, {"created_at": created_at.isoformat()})
        return TaskWorkspace(task_id, path, created_at)
```

Complete the class with:

- `_validated_id(task_id)` using `uuid.UUID`, requiring canonical string equality.
- `_lock_for(task_id)` that creates a lock under `_guard` when a valid on-disk task is first seen after process restart.
- `locked(task_id)` as a context manager that resolves the workspace, rejects expired/missing tasks with `AppError("TASK_NOT_FOUND", "扫描任务不存在或已过期，请重新上传", 404)`, and holds that task's `RLock` for the context.
- `write_metadata` and `read_metadata` using UTF-8 JSON and atomic `metadata.json.tmp` replacement.
- `write_bytes_atomic` and `read_bytes` accepting only names in `ALLOWED_FILES`; use a sibling `.tmp` file and `os.replace`.
- `delete(task_id) -> bool` that is safe for malformed/missing IDs and removes only a validated child directory.
- `cleanup_expired() -> list[str]` that parses each metadata creation time, attempts each lock with `blocking=False`, skips held locks, removes expired/corrupt task directories, and continues after individual failures.

Ensure lock-map mutations occur under `_guard`; remove a lock entry after successful deletion.

- [ ] **Step 4: Run task-store tests**

Run: `python -m pytest tests/test_task_store.py -q`

Expected: `3 passed`.

- [ ] **Step 5: Commit task storage**

```powershell
git add app/services tests/test_task_store.py
git commit -m "feat: add expiring scan task store"
```

### Task 6: Validate Uploads, Orient Images, and Create Scan Tasks

**Files:**
- Create: `app/services/scan_service.py`
- Modify: `app/models.py`
- Modify: `tests/image_factory.py`
- Test: `tests/test_scan_service.py`

- [ ] **Step 1: Add encoded fixtures and failing upload tests**

Add `encode_jpeg(image: np.ndarray) -> bytes` and `encode_png(image: np.ndarray) -> bytes` to `tests/image_factory.py`. Write service tests with `starlette.datastructures.UploadFile` backed by `io.BytesIO`:

```python
from io import BytesIO

import pytest

from starlette.datastructures import Headers, UploadFile

from app.config import Settings
from app.errors import AppError
from app.services.scan_service import ScanService
from app.services.task_store import TaskStore
from tests.image_factory import encode_jpeg, make_document_image


def make_upload(content: bytes, content_type: str = "image/jpeg") -> UploadFile:
    return UploadFile(
        filename="document.jpg",
        file=BytesIO(content),
        headers=Headers({"content-type": content_type}),
    )


async def test_create_scan_returns_normalized_detection_and_preview(tmp_path) -> None:
    settings = Settings(task_root=tmp_path / "tasks")
    store = TaskStore(settings.task_root, settings.task_ttl_seconds)
    service = ScanService(settings, store)
    image, expected = make_document_image(1000, 800)

    result = await service.create_scan(make_upload(encode_jpeg(image)))

    assert result.image.width == 1000
    assert result.image.height == 800
    assert len(result.corners) == 4
    assert result.preview_url.endswith("/preview")
    assert store.read_bytes(result.task_id, "preview.jpg").startswith(b"\xff\xd8")


async def test_create_scan_rejects_valid_but_unsupported_gif(tmp_path) -> None:
    settings = Settings(task_root=tmp_path / "tasks")
    store = TaskStore(settings.task_root, settings.task_ttl_seconds)
    service = ScanService(settings, store)
    gif = b"GIF89a\x01\x00\x01\x00\x80\x00\x00\x00\x00\x00\xff\xff\xff!\xf9\x04\x01\x00\x00\x00\x00,\x00\x00\x00\x00\x01\x00\x01\x00\x00\x02\x02D\x01\x00;"

    with pytest.raises(AppError) as exc:
        await service.create_scan(make_upload(gif, "image/gif"))

    assert exc.value.code == "UNSUPPORTED_IMAGE_FORMAT"
    assert exc.value.status_code == 415
    assert list(settings.task_root.glob("*")) == []
```

Add separate cases for corrupt bytes (`INVALID_IMAGE`, `400`), byte limit (`UPLOAD_TOO_LARGE`, `413`), pixel limit, and minimum side (`INVALID_IMAGE_SIZE`, `422`). Mark async tests with `@pytest.mark.anyio` and set the AnyIO backend fixture to `asyncio` in `tests/conftest.py`.

- [ ] **Step 2: Verify upload tests fail**

Run: `python -m pytest tests/test_scan_service.py -q`

Expected: import failure for `app.services.scan_service`.

- [ ] **Step 3: Add response models**

Add these exact Pydantic models to `app/models.py`:

```python
from datetime import datetime


class ImageSize(BaseModel):
    width: int
    height: int


class DetectionInfo(BaseModel):
    detected: bool
    confidence: float
    message: str


class ScanCreated(BaseModel):
    task_id: str
    preview_url: str
    image: ImageSize
    detection: DetectionInfo
    corners: list[Point]
    expires_at: datetime


class ProcessResult(BaseModel):
    task_id: str
    image: ImageSize
    results: dict[str, str]
```

- [ ] **Step 4: Implement bounded upload and oriented decoding**

`ScanService.create_scan(upload: UploadFile) -> ScanCreated` must:

1. Create a workspace, then read `UploadFile` in 64 KiB chunks directly to `source.bin`, stopping before a write would exceed `max_upload_bytes`.
2. Use Pillow `Image.open`, check `image.format` against `JPEG`, `PNG`, `WEBP`, check dimensions before `load()`, and call `ImageOps.exif_transpose(image).convert("RGB")`.
3. Convert RGB to BGR NumPy, run the CPU-bound decode/detection/preview work through `run_in_threadpool`, and generate a JPEG preview whose longest side is at most `preview_max_side`.
4. Atomically write preview and metadata containing width, height, source format, detected corners, and detection info.
5. Return normalized points and a UTC `expires_at = created_at + ttl`.
6. On any `AppError`, Pillow error, OpenCV encoding failure, cancellation, or unexpected exception, delete the newly created workspace before re-raising/mapping the error.

Expose one shared decoder for Task 7:

```python
def load_oriented_bgr(source: bytes) -> tuple[np.ndarray, str]:
    with Image.open(BytesIO(source)) as opened:
        source_format = (opened.format or "").upper()
        oriented = ImageOps.exif_transpose(opened).convert("RGB")
        rgb = np.asarray(oriented)
    return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), source_format
```

Keep Pillow's decompression-bomb protection enabled in addition to the stricter service limit. Check `width * height` against `max_pixels` before calling `load()` so a 30 MP rejection is deterministic.

- [ ] **Step 5: Run upload-service tests**

Run: `python -m pytest tests/test_scan_service.py -q`

Expected: all upload, orientation, limit, and rollback cases pass.

- [ ] **Step 6: Commit upload orchestration**

```powershell
git add app/models.py app/services/scan_service.py tests/conftest.py tests/image_factory.py tests/test_scan_service.py
git commit -m "feat: create validated scan tasks"
```

### Task 7: Generate and Read Scan Results

**Files:**
- Modify: `app/services/scan_service.py`
- Test: `tests/test_scan_processing.py`

- [ ] **Step 1: Write failing process and result tests**

```python
import cv2
import numpy as np
import pytest

from app.errors import AppError
from app.models import Point
from tests.test_scan_service import make_upload
from tests.image_factory import encode_jpeg, make_document_image


@pytest.mark.anyio
async def test_process_scan_writes_three_outputs(scan_service) -> None:
    image, expected = make_document_image(1000, 800)
    created = await scan_service.create_scan(make_upload(encode_jpeg(image)))
    corners = [Point(x=float(x), y=float(y)) for x, y in expected]

    result = scan_service.process_scan(created.task_id, corners)

    assert set(result.results) == {"color", "gray", "bw"}
    color, color_type, color_name = scan_service.read_result(created.task_id, "color")
    bw, bw_type, bw_name = scan_service.read_result(created.task_id, "bw")
    assert color_type == "image/jpeg" and color_name == "scan-color.jpg"
    assert bw_type == "image/png" and bw_name == "scan-bw.png"
    assert cv2.imdecode(np.frombuffer(color, np.uint8), cv2.IMREAD_COLOR).size > 0
    assert cv2.imdecode(np.frombuffer(bw, np.uint8), cv2.IMREAD_GRAYSCALE).size > 0


@pytest.mark.anyio
async def test_process_scan_rejects_invalid_geometry_without_overwriting(scan_service) -> None:
    image, _ = make_document_image(1000, 800)
    created_scan = await scan_service.create_scan(make_upload(encode_jpeg(image)))
    invalid = [
        Point(x=0.1, y=0.1),
        Point(x=0.9, y=0.9),
        Point(x=0.9, y=0.1),
        Point(x=0.1, y=0.9),
    ]
    with pytest.raises(AppError) as exc:
        scan_service.process_scan(created_scan.task_id, invalid)
    assert exc.value.code == "INVALID_CORNERS"


@pytest.mark.anyio
async def test_read_result_rejects_unknown_mode(scan_service) -> None:
    image, _ = make_document_image(1000, 800)
    created_scan = await scan_service.create_scan(make_upload(encode_jpeg(image)))
    with pytest.raises(AppError) as exc:
        scan_service.read_result(created_scan.task_id, "sepia")
    assert exc.value.code == "RESULT_NOT_FOUND"
```

Provide a `scan_service` fixture in `tests/conftest.py`; it must use a unique `tmp_path` store. Each async test creates its own generated scan so no task state is shared.

- [ ] **Step 2: Verify process tests fail**

Run: `python -m pytest tests/test_scan_processing.py -q`

Expected: `AttributeError` because `process_scan` is not implemented.

- [ ] **Step 3: Implement processing, atomic encoding, and result reads**

Add to `ScanService`:

```python
RESULTS = {
    "color": ("scan-color.jpg", ".jpg", "image/jpeg"),
    "gray": ("scan-gray.jpg", ".jpg", "image/jpeg"),
    "bw": ("scan-bw.png", ".png", "image/png"),
}
```

`process_scan(task_id, corners)` must lock the task, read/decode `source.bin`, convert Pydantic points to a `(4, 2)` normalized array, call `validate_corners`, `warp_document`, and `enhance_all`, then `cv2.imencode` each mode. Use JPEG quality `95` and PNG compression `3`; write all modes atomically and update metadata only after every encode succeeds. Return URLs `/api/scans/{id}/results/{mode}` and the warped dimensions.

`read_preview(task_id)` and `read_result(task_id, mode)` must hold the task lock while reading bytes. `read_result` returns `(bytes, media_type, filename)` and rejects missing/unknown modes with `AppError("RESULT_NOT_FOUND", "扫描结果不存在，请重新生成", 404)`.

`delete_scan(task_id)` delegates to the store's idempotent delete. Reprocessing with different valid points overwrites the three named outputs atomically and leaves no alternate versions.

- [ ] **Step 4: Run processing tests**

Run: `python -m pytest tests/test_scan_processing.py -q`

Expected: all cases pass.

- [ ] **Step 5: Commit scan generation**

```powershell
git add app/services/scan_service.py tests/conftest.py tests/test_scan_processing.py
git commit -m "feat: generate downloadable scan modes"
```

### Task 8: Expose the Scan API and Cleanup Lifespan

**Files:**
- Create: `app/api.py`
- Modify: `app/main.py`
- Modify: `tests/conftest.py`
- Test: `tests/test_api.py`
- Test: `tests/test_cleanup.py`

- [ ] **Step 1: Write failing full-flow API tests**

```python
def test_api_runs_scan_flow_and_deletes_task(client, document_jpeg) -> None:
    created_response = client.post(
        "/api/scans",
        files={"file": ("page.jpg", document_jpeg, "image/jpeg")},
    )
    assert created_response.status_code == 201
    created = created_response.json()
    assert created["preview_url"].endswith("/preview")

    preview = client.get(created["preview_url"])
    assert preview.status_code == 200
    assert preview.headers["cache-control"] == "no-store"

    processed = client.post(
        f"/api/scans/{created['task_id']}/process",
        json={"corners": created["corners"]},
    )
    assert processed.status_code == 200
    assert set(processed.json()["results"]) == {"color", "gray", "bw"}

    download = client.get(
        processed.json()["results"]["bw"],
        params={"download": 1},
    )
    assert download.status_code == 200
    assert download.headers["content-type"] == "image/png"
    assert 'filename="scan-bw.png"' in download.headers["content-disposition"]
    assert download.headers["cache-control"] == "no-store"

    assert client.delete(f"/api/scans/{created['task_id']}").status_code == 204
    assert client.delete(f"/api/scans/{created['task_id']}").status_code == 204
    assert client.get(created["preview_url"]).status_code == 404


def test_api_wraps_validation_errors(client) -> None:
    response = client.post("/api/scans/missing/process", json={"corners": []})
    assert response.status_code == 422
    body = response.json()
    assert body["error"]["code"] == "VALIDATION_ERROR"
    assert "details" in body["error"]
```

Add cases for corrupt data (`400`), unsupported GIF (`415`), configured byte/pixel limits (`413`/`422`), missing/expired task (`404`), invalid mode (`404`), and no path or traceback in any `500` response.

- [ ] **Step 2: Write a failing cleanup-loop test**

Change the application factory contract to `create_app(settings: Settings | None = None, clock=None)`, passing `clock` unchanged into `TaskStore`. In the test, use a mutable UTC clock, create a task through the API, advance it beyond the one-second TTL, call `client.app.state.task_store.cleanup_expired()`, and assert the next preview request is `404`. In a second test, pre-seed a canonical UUID directory with an expired `metadata.json`, enter `TestClient(create_app(settings, clock))`, and assert startup lifespan removes the directory.

- [ ] **Step 3: Run the API tests and verify failure**

Run: `python -m pytest tests/test_api.py tests/test_cleanup.py -q`

Expected: route tests return `404` because `app/api.py` is not wired.

- [ ] **Step 4: Implement routes and response semantics**

Create an `APIRouter` in `app/api.py` with:

```python
@router.post("/scans", response_model=ScanCreated, status_code=201)
async def create_scan(request: Request, file: UploadFile = File(...)) -> ScanCreated:
    return await request.app.state.scan_service.create_scan(file)


@router.get("/scans/{task_id}/preview")
def preview(request: Request, task_id: str) -> Response:
    content = request.app.state.scan_service.read_preview(task_id)
    return Response(content, media_type="image/jpeg", headers={"Cache-Control": "no-store"})


@router.post("/scans/{task_id}/process", response_model=ProcessResult)
async def process(request: Request, task_id: str, body: ProcessRequest) -> ProcessResult:
    return await run_in_threadpool(
        request.app.state.scan_service.process_scan,
        task_id,
        body.corners,
    )


@router.delete("/scans/{task_id}", status_code=204)
def delete(request: Request, task_id: str) -> Response:
    request.app.state.scan_service.delete_scan(task_id)
    return Response(status_code=204)
```

Add preview/result reads and `download: bool = False`; use `Content-Disposition: attachment; filename="<fixed name>"` only for downloads. All image responses carry `Cache-Control: no-store`.

- [ ] **Step 5: Wire service state, lifespan cleanup, and validation handlers**

In `create_app`, construct one `TaskStore` and `ScanService`, assign both to `app.state`, and include the router under `/api`. Define an async lifespan that calls `cleanup_expired()` on startup, then runs it every `cleanup_interval_seconds` via an `asyncio.Task`; cancel and await the loop during shutdown without deleting unexpired tasks.

Add a `RequestValidationError` handler returning status `422` and:

```json
{
  "error": {
    "code": "VALIDATION_ERROR",
    "message": "请求参数无效",
    "details": {"fields": ["corners"]}
  }
}
```

Map unexpected exceptions to `INTERNAL_ERROR` / `处理失败，请稍后重试` while logging a generated request ID server-side. Never include `repr(exception)`, task paths, or stack text in the response.

- [ ] **Step 6: Run API and cleanup tests**

Run: `python -m pytest tests/test_api.py tests/test_cleanup.py -q`

Expected: all route, envelope, cache, delete, and expiry cases pass.

- [ ] **Step 7: Run all backend tests**

Run: `python -m pytest -q`

Expected: all Tasks 1-8 tests pass.

- [ ] **Step 8: Commit the API**

```powershell
git add app/api.py app/main.py tests/conftest.py tests/test_api.py tests/test_cleanup.py
git commit -m "feat: expose temporary scan API"
```

### Task 9: Build the Responsive Workbench Shell

**Files:**
- Replace: `app/static/index.html`
- Create: `app/static/styles.css`
- Create: `app/static/icons/upload.svg`
- Create: `app/static/icons/camera.svg`
- Create: `app/static/icons/x.svg`
- Create: `app/static/icons/scan-line.svg`
- Create: `app/static/icons/download.svg`
- Test: `tests/test_frontend.py`

- [ ] **Step 1: Write failing structural frontend tests**

```python
from pathlib import Path


HTML = Path("app/static/index.html").read_text(encoding="utf-8")
CSS = Path("app/static/styles.css").read_text(encoding="utf-8")


def test_workbench_exposes_every_application_state() -> None:
    for element_id in (
        "screen-idle",
        "screen-camera",
        "screen-editor",
        "screen-result",
        "editor-canvas",
        "result-image",
        "status-message",
    ):
        assert f'id="{element_id}"' in HTML


def test_controls_are_semantic_and_accessible() -> None:
    assert 'id="file-input"' in HTML
    assert 'accept="image/jpeg,image/png,image/webp"' in HTML
    assert 'aria-label="关闭摄像头"' in HTML
    assert 'aria-label="恢复自动检测边缘"' in HTML
    assert '/static/icons/scan-line.svg' in HTML
    assert 'id="camera-upload-button"' in HTML
    assert 'data-mode="color"' in HTML
    assert 'data-mode="gray"' in HTML
    assert 'data-mode="bw"' in HTML


def test_layout_has_stable_canvas_and_mobile_breakpoint() -> None:
    assert "aspect-ratio:" in CSS
    assert "touch-action: none" in CSS
    assert "@media (max-width: 760px)" in CSS
    assert "letter-spacing: 0" in CSS
```

- [ ] **Step 2: Run structural tests and verify failure**

Run: `python -m pytest tests/test_frontend.py -q`

Expected: tests fail because the complete screens and stylesheet do not exist.

- [ ] **Step 3: Replace the HTML with one stateful workbench**

Create a complete HTML5 document with `lang="zh-CN"`, viewport metadata, `/static/styles.css`, and `/static/js/app.js` loaded with `type="module"`. The `<body>` must contain this exact state hierarchy:

```html
<header class="app-header">
  <div class="brand"><span class="brand-mark" aria-hidden="true"></span><strong>OpenCV 文档扫描器</strong></div>
  <span class="privacy-status">临时处理，不保留历史</span>
</header>
<main class="workspace">
  <section id="screen-idle" class="screen is-active" aria-labelledby="idle-title">
    <h1 id="idle-title">扫描一份文档</h1>
    <div id="drop-zone" class="drop-zone">
      <input id="file-input" type="file" accept="image/jpeg,image/png,image/webp" hidden>
      <p class="source-label">待扫描图片</p>
      <button id="choose-file-button" class="primary-command" type="button"><img src="/static/icons/upload.svg" alt="">选择图片</button>
      <button id="open-camera-button" class="secondary-command" type="button"><img src="/static/icons/camera.svg" alt="">打开摄像头</button>
    </div>
  </section>
  <section id="screen-camera" class="screen" hidden aria-label="摄像头拍照">
    <div class="camera-stage"><video id="camera-video" autoplay playsinline muted></video></div>
    <div class="camera-actions">
      <button id="close-camera-button" class="icon-button" type="button" aria-label="关闭摄像头" title="关闭摄像头"><img src="/static/icons/x.svg" alt=""></button>
      <button id="capture-button" class="capture-button" type="button" aria-label="拍照"></button>
    </div>
    <p id="camera-message" role="status"></p>
    <button id="camera-upload-button" class="secondary-command" type="button"><img src="/static/icons/upload.svg" alt="">选择图片</button>
  </section>
  <section id="screen-editor" class="screen editor-layout" hidden aria-labelledby="editor-title">
    <div class="preview-stage"><canvas id="editor-canvas"></canvas></div>
    <aside class="tool-panel">
      <p class="step-label">校正文档</p><h2 id="editor-title">对齐纸张四角</h2>
      <p id="detection-message" role="status"></p>
      <button id="reset-corners-button" class="icon-button" type="button" aria-label="恢复自动检测边缘" title="恢复自动检测边缘"><img src="/static/icons/scan-line.svg" alt=""></button>
      <button id="process-button" class="primary-command" type="button">生成扫描件</button>
      <button id="cancel-edit-button" class="text-command" type="button">取消</button>
    </aside>
  </section>
  <section id="screen-result" class="screen result-layout" hidden aria-labelledby="result-title">
    <div class="preview-stage result-stage"><img id="result-image" alt="扫描结果预览"></div>
    <aside class="tool-panel">
      <p class="step-label">导出结果</p><h2 id="result-title">扫描已完成</h2>
      <div id="mode-control" class="segmented-control" role="group" aria-label="扫描模式">
        <button type="button" data-mode="color" aria-pressed="true">原色</button>
        <button type="button" data-mode="gray" aria-pressed="false">灰度</button>
        <button type="button" data-mode="bw" aria-pressed="false">黑白</button>
      </div>
      <a id="download-button" class="primary-command" download><img src="/static/icons/download.svg" alt="">下载扫描件</a>
      <button id="reedit-button" class="secondary-command" type="button">重新校正</button>
      <button id="finish-button" class="text-command" type="button">完成</button>
    </aside>
  </section>
  <div id="busy-overlay" class="busy-overlay" hidden aria-live="polite"></div>
  <p id="status-message" class="status-message" role="alert" hidden></p>
</main>
```

Copy the exact Lucide SVGs `upload.svg`, `camera.svg`, `x.svg`, `scan-line.svg`, and `download.svg` from `node_modules/lucide-static/icons/` into `app/static/icons/`. Preserve their ISC license metadata in `README.md`; do not redraw or inline SVG paths in HTML.

- [ ] **Step 4: Implement the visual system and responsive constraints**

Define CSS custom properties for neutral gray surfaces, near-black text, green primary, and amber warning. Use `border-radius: 6px` for framed controls, `letter-spacing: 0`, visible `:focus-visible` outlines, 44px minimum touch targets, and no gradients.

Required layout rules:

```css
.workspace { min-height: calc(100dvh - 58px); }
.screen { width: 100%; max-width: 1180px; margin: 0 auto; }
.editor-layout, .result-layout { grid-template-columns: minmax(0, 1fr) 280px; gap: 24px; }
.preview-stage { aspect-ratio: 4 / 3; min-height: 360px; overflow: hidden; }
#editor-canvas { width: 100%; height: 100%; display: block; touch-action: none; }
.segmented-control { display: grid; grid-template-columns: repeat(3, minmax(0, 1fr)); }
.icon-button { inline-size: 44px; block-size: 44px; }
@media (max-width: 760px) {
  .app-header { min-height: 54px; }
  .privacy-status { display: none; }
  .editor-layout, .result-layout { grid-template-columns: minmax(0, 1fr); gap: 12px; }
  .preview-stage { min-height: 0; aspect-ratio: 3 / 4; }
  .tool-panel { padding-block: 12px 20px; }
}
```

Style hidden screens only through the native `[hidden] { display: none !important; }` contract. Do not put a card inside `.tool-panel` or wrap full page sections in floating cards.

- [ ] **Step 5: Run structural tests**

Run: `python -m pytest tests/test_frontend.py -q`

Expected: `3 passed`.

- [ ] **Step 6: Commit the workbench shell**

```powershell
git add app/static tests/test_frontend.py
git commit -m "feat: add responsive scanner workbench"
```

### Task 10: Implement Canvas Geometry and Corner Editing

**Files:**
- Create: `app/static/js/geometry.js`
- Create: `app/static/js/corner-editor.js`
- Create: `tests/js/geometry.test.js`
- Modify: `package.json`

- [ ] **Step 1: Write failing pure JavaScript geometry tests**

```javascript
import test from "node:test";
import assert from "node:assert/strict";
import { canvasToNormalized, fitContain, normalizedToCanvas } from "../../app/static/js/geometry.js";

test("fitContain letterboxes a portrait image in a landscape canvas", () => {
  assert.deepEqual(fitContain(1200, 800, 600, 800), { x: 300, y: 0, width: 600, height: 800 });
});

test("normalized coordinates round-trip through the fitted image", () => {
  const rect = fitContain(1200, 800, 600, 800);
  const canvasPoint = normalizedToCanvas({ x: 0.25, y: 0.75 }, rect);
  assert.deepEqual(canvasPoint, { x: 450, y: 600 });
  assert.deepEqual(canvasToNormalized(canvasPoint, rect), { x: 0.25, y: 0.75 });
});

test("canvas points outside the image clamp to normalized bounds", () => {
  const rect = { x: 100, y: 50, width: 400, height: 300 };
  assert.deepEqual(canvasToNormalized({ x: 0, y: 999 }, rect), { x: 0, y: 1 });
});
```

- [ ] **Step 2: Verify JavaScript tests fail**

Run: `npm run test:js`

Expected: module-not-found failure for `geometry.js`.

- [ ] **Step 3: Implement pure coordinate helpers**

```javascript
// app/static/js/geometry.js
export function fitContain(containerWidth, containerHeight, imageWidth, imageHeight) {
  const scale = Math.min(containerWidth / imageWidth, containerHeight / imageHeight);
  const width = imageWidth * scale;
  const height = imageHeight * scale;
  return { x: (containerWidth - width) / 2, y: (containerHeight - height) / 2, width, height };
}

export function normalizedToCanvas(point, rect) {
  return { x: rect.x + point.x * rect.width, y: rect.y + point.y * rect.height };
}

export function canvasToNormalized(point, rect) {
  const clamp = (value) => Math.max(0, Math.min(1, value));
  return { x: clamp((point.x - rect.x) / rect.width), y: clamp((point.y - rect.y) / rect.height) };
}

export function pointerInCanvas(event, canvas) {
  const bounds = canvas.getBoundingClientRect();
  return {
    x: (event.clientX - bounds.left) * (canvas.width / bounds.width),
    y: (event.clientY - bounds.top) * (canvas.height / bounds.height),
  };
}
```

- [ ] **Step 4: Implement the focused corner editor**

Export `CornerEditor` from `corner-editor.js`. Its constructor accepts `{canvas, onChange}` and installs pointer listeners plus a `ResizeObserver`. Its public methods are `load(imageUrl, corners)`, `setCorners(corners)`, `getCorners()`, `reset()`, and `destroy()`.

On each render: scale the backing canvas by `devicePixelRatio`; draw the image using `fitContain`; convert all normalized points; shade the area outside the polygon with an even-odd path; draw a 3px green polygon and four white-filled green control points. Hit testing uses a 28 CSS-pixel radius. Pointer capture keeps dragging active outside the canvas; coordinates are clamped through `canvasToNormalized`.

While dragging, draw a 112px square magnifier offset away from the active point. Clip it to a circle, sample a 64x64 source-image region around the normalized point, scale it with image smoothing disabled, and draw centered crosshairs. `reset()` restores an immutable copy of the server-provided points.

Reject `load` input unless it contains exactly four finite normalized points. `destroy()` releases pointer listeners, disconnects `ResizeObserver`, and clears the loaded `Image` reference.

- [ ] **Step 5: Run JavaScript tests**

Run: `npm run test:js`

Expected: `3` tests pass.

- [ ] **Step 6: Commit Canvas editing**

```powershell
git add app/static/js package.json tests/js
git commit -m "feat: add interactive document corner editor"
```

### Task 11: Connect Upload, Camera, Processing, and Results

**Files:**
- Create: `app/static/js/api.js`
- Create: `app/static/js/camera.js`
- Create: `app/static/js/app.js`
- Modify: `app/static/styles.css`
- Test: `tests/js/api.test.js`

- [ ] **Step 1: Write failing API-wrapper tests**

Mock `globalThis.fetch` with Node's built-in facilities and assert:

```javascript
import test from "node:test";
import assert from "node:assert/strict";
import { ApiError, deleteScan, processScan } from "../../app/static/js/api.js";

test("processScan posts normalized corners", async (t) => {
  t.mock.method(globalThis, "fetch", async (url, options) => {
    assert.equal(url, "/api/scans/task-1/process");
    assert.equal(options.method, "POST");
    assert.deepEqual(JSON.parse(options.body), { corners: [{ x: 0.1, y: 0.2 }] });
    return new Response(JSON.stringify({ task_id: "task-1", results: {} }), {
      status: 200,
      headers: { "content-type": "application/json" },
    });
  });
  assert.equal((await processScan("task-1", [{ x: 0.1, y: 0.2 }])).task_id, "task-1");
});

test("structured server errors become ApiError", async (t) => {
  t.mock.method(globalThis, "fetch", async () => new Response(
    JSON.stringify({ error: { code: "TASK_NOT_FOUND", message: "任务已过期" } }),
    { status: 404, headers: { "content-type": "application/json" } },
  ));
  await assert.rejects(deleteScan("missing"), (error) => {
    assert.equal(error instanceof ApiError, true);
    assert.equal(error.code, "TASK_NOT_FOUND");
    return true;
  });
});
```

- [ ] **Step 2: Verify wrapper tests fail**

Run: `npm run test:js`

Expected: module-not-found failure for `api.js`.

- [ ] **Step 3: Implement the fetch wrapper**

Export `ApiError`, `createScan(file)`, `processScan(taskId, corners)`, and `deleteScan(taskId)`. All calls use same-origin relative URLs and `Accept: application/json`. `createScan` sends `FormData`; `processScan` sends JSON; `deleteScan` treats both `204` and `404` as successful cleanup. A private `requestJson` reads the structured error envelope and falls back to `NETWORK_ERROR / 网络连接失败，请重试` when fetch throws. Do not set `Content-Type` manually for `FormData`.

- [ ] **Step 4: Implement secure-context camera capture**

Export a `CameraController` whose constructor receives the video element. Implement:

```javascript
async open() {
  if (!window.isSecureContext || !navigator.mediaDevices?.getUserMedia) {
    throw new Error("当前环境无法使用摄像头，请改为上传图片");
  }
  this.stream = await navigator.mediaDevices.getUserMedia({
    video: { facingMode: { ideal: "environment" } },
    audio: false,
  });
  this.video.srcObject = this.stream;
  if (this.video.readyState < HTMLMediaElement.HAVE_METADATA) {
    await new Promise((resolve) => this.video.addEventListener("loadedmetadata", resolve, { once: true }));
  }
  await this.video.play();
}

async capture() {
  const canvas = document.createElement("canvas");
  canvas.width = this.video.videoWidth;
  canvas.height = this.video.videoHeight;
  canvas.getContext("2d").drawImage(this.video, 0, 0);
  const blob = await new Promise((resolve, reject) => {
    canvas.toBlob((value) => value ? resolve(value) : reject(new Error("拍照失败，请重试")), "image/jpeg", 0.95);
  });
  return new File([blob], "camera-capture.jpg", { type: "image/jpeg" });
}

close() {
  this.stream?.getTracks().forEach((track) => track.stop());
  this.video.srcObject = null;
  this.stream = null;
}
```

- [ ] **Step 5: Implement the explicit application state machine**

In `app.js`, keep one state object with `screen`, `busy`, `task`, `mode`, and `error`. Permit only these transitions:

```javascript
const transitions = {
  idle: new Set(["camera", "detecting"]),
  camera: new Set(["idle", "detecting"]),
  detecting: new Set(["editor", "idle"]),
  editor: new Set(["processing", "idle"]),
  processing: new Set(["result", "editor", "idle"]),
  result: new Set(["editor", "idle"]),
};
```

Wire upload selection, the camera screen's `camera-upload-button`, and drag/drop to `createScan`; load `preview_url` and `corners` into `CornerEditor`; reset the file input after reading so the same file can be selected again. Wire camera open/capture/close through `CameraController`, always stopping tracks after capture or leaving the screen.

On process, submit `editor.getCorners()`, store the three result URLs, and default to `color`. Mode buttons update `aria-pressed`, `result-image.src`, and the download link (`?download=1`) without another processing call. “重新校正” returns to the retained editor; “完成”, “取消”, and a new scan await best-effort `deleteScan` before resetting. Use `pagehide` with `fetch(..., {method: "DELETE", keepalive: true})` as an optimization only.

For `TASK_NOT_FOUND`, show `扫描任务已过期，请重新上传` and reset to idle. For camera errors, stay on the camera screen with a visible upload fallback. For processing geometry errors, keep the editor and its current points. Disable the active command and show the in-place busy overlay while requests run.

- [ ] **Step 6: Add interaction state styles**

Add styles for drag-active, busy, camera error, pressed segmented mode, invalid polygon, and in-place status messages. Busy and error content must not change fixed canvas/tool dimensions. Respect `prefers-reduced-motion`; use only opacity/color transitions under 160ms and no decorative animation.

- [ ] **Step 7: Run frontend unit tests**

Run: `npm run test:js`

Expected: geometry and API-wrapper tests all pass.

- [ ] **Step 8: Run backend regression tests**

Run: `python -m pytest -q`

Expected: all backend and structural frontend tests pass.

- [ ] **Step 9: Commit the completed browser workflow**

```powershell
git add app/static/js app/static/styles.css tests/js
git commit -m "feat: connect scanner browser workflow"
```

### Task 12: Add End-to-End QA, Documentation, and Final Verification

**Files:**
- Create: `scripts/generate_test_fixtures.py`
- Create: `playwright.config.js`
- Create: `tests/e2e/scanner.spec.js`
- Create: `README.md`

- [ ] **Step 1: Generate deterministic browser fixtures**

Implement `scripts/generate_test_fixtures.py` with Pillow for drawing and OpenCV for projection: create a 1200x900 charcoal background, draw a 760x560 white document containing black heading/body lines, map it with `cv2.getPerspectiveTransform`/`warpPerspective` to corners `(170,120)`, `(1040,170)`, `(980,780)`, `(120,730)`, add a soft diagonal shadow, and save `tests/fixtures/generated-document.jpg` at quality 95. Create a second `generated-background.jpg` containing texture but no quadrilateral.

The script must seed randomness with `20260723`, create the output directory, overwrite deterministically, and print both generated paths. Running it twice must produce identical SHA-256 hashes.

- [ ] **Step 2: Configure Playwright with the real server**

```javascript
// playwright.config.js
import { defineConfig, devices } from "@playwright/test";

export default defineConfig({
  testDir: "tests/e2e",
  fullyParallel: false,
  reporter: "list",
  use: {
    baseURL: "http://127.0.0.1:8094",
    trace: "retain-on-failure",
    screenshot: "only-on-failure",
  },
  projects: [
    { name: "desktop", use: { ...devices["Desktop Chrome"] } },
    { name: "mobile", use: { ...devices["Pixel 7"] } },
  ],
  webServer: {
    command: "python -m uvicorn app.main:app --host 127.0.0.1 --port 8094",
    url: "http://127.0.0.1:8094/api/health",
    reuseExistingServer: true,
    timeout: 120000,
  },
});
```

- [ ] **Step 3: Write failing real-workflow browser tests**

```javascript
import { expect, test } from "@playwright/test";
import path from "node:path";

const fixture = path.resolve("tests/fixtures/generated-document.jpg");

test("upload, adjust, process, switch modes, download, and finish", async ({ page }) => {
  await page.goto("/");
  await page.locator("#file-input").setInputFiles(fixture);
  await expect(page.locator("#screen-editor")).toBeVisible();
  await expect(page.locator("#editor-canvas")).toBeVisible();

  const box = await page.locator("#editor-canvas").boundingBox();
  if (!box) throw new Error("editor canvas has no bounding box");
  await page.mouse.move(box.x + box.width * 0.15, box.y + box.height * 0.15);
  await page.mouse.down();
  await page.mouse.move(box.x + box.width * 0.17, box.y + box.height * 0.17);
  await page.mouse.up();

  await page.locator("#process-button").click();
  await expect(page.locator("#screen-result")).toBeVisible();
  await expect(page.locator("#result-image")).toHaveAttribute("src", /results\/color/);
  await page.locator('[data-mode="bw"]').click();
  await expect(page.locator("#result-image")).toHaveAttribute("src", /results\/bw/);
  const downloadPromise = page.waitForEvent("download");
  await page.locator("#download-button").click();
  expect((await downloadPromise).suggestedFilename()).toBe("scan-bw.png");
  await page.locator("#finish-button").click();
  await expect(page.locator("#screen-idle")).toBeVisible();
});

test("camera denial leaves image upload available", async ({ page }) => {
  await page.addInitScript(() => {
    Object.defineProperty(navigator, "mediaDevices", {
      configurable: true,
      value: { getUserMedia: async () => { throw new DOMException("denied", "NotAllowedError"); } },
    });
  });
  await page.goto("/");
  await page.locator("#open-camera-button").click();
  await expect(page.locator("#camera-message")).toContainText("摄像头");
  await expect(page.locator("#camera-upload-button")).toBeVisible();
});
```

Add assertions in both projects that document/body width does not exceed viewport width, no visible control overlaps another control, the canvas has nonzero dimensions, and the result image has `naturalWidth > 0`.

- [ ] **Step 4: Run E2E tests and fix only observed failures**

Run: `npm run test:e2e`

Expected: both workflow tests pass in `desktop` and `mobile` projects.

- [ ] **Step 5: Write operational documentation**

`README.md` must include:

- product boundary and three output modes;
- Python 3.11+ and Node 24+ prerequisites;
- exact venv, pip, npm, Playwright install, and Uvicorn commands;
- `http://127.0.0.1:8000` launch URL;
- HTTPS/localhost camera restriction;
- 15 MB, 30 MP, 160px minimum, 6000px output, and 30-minute expiry limits;
- all API routes and error envelope;
- privacy statement explaining temporary server-side files, explicit delete, and timeout cleanup;
- `python -m pytest -q`, `npm run test:js`, and `npm run test:e2e` verification commands;
- single-process Uvicorn deployment constraint because task locks are process-local.
- Lucide icon attribution and ISC license link.

Do not claim OCR, PDF, multipage, history, or cloud capabilities.

- [ ] **Step 6: Run the complete automated suite**

Run:

```powershell
python -m pytest -q
npm run test:js
npm run test:e2e
```

Expected: every command exits `0`; no skipped core workflow tests.

- [ ] **Step 7: Run static and privacy checks**

Run:

```powershell
git diff --check
rg -n "TODO|TBD|mock|base64|console\.log|traceback|source\.bin" app README.md
```

Expected: `git diff --check` is clean. Search results contain only intentional server-side `source.bin` constants; there are no placeholders, mock production paths, embedded image payloads, debug logs, or traceback exposure.

- [ ] **Step 8: Perform desktop and mobile visual verification**

Start `python -m uvicorn app.main:app --host 127.0.0.1 --port 8000`, open the actual app, and capture idle, editor, and result screenshots at `1440x900` and `390x844`. Verify the Canvas is nonblank, document framing is complete, control points are reachable, text does not overflow, controls do not overlap, the next action remains visible, all three result images decode, and camera denial recovers to upload.

Store QA screenshots under ignored `test-results/manual/`; do not commit them unless a future review explicitly requests visual baselines.

- [ ] **Step 9: Confirm task cleanup on disk**

Create one scan, finish it, and assert its task directory disappears. Create a second scan with a test-only 1-second TTL, run cleanup, and assert the entire directory disappears. Confirm no files exist outside the configured task root.

- [ ] **Step 10: Commit documentation and QA coverage**

```powershell
git add scripts playwright.config.js tests/e2e README.md
git commit -m "test: verify document scanner workflow"
```

- [ ] **Step 11: Review the final branch**

Run:

```powershell
git status --short
git log --oneline --decorate -12
git diff HEAD~12..HEAD --stat
```

Expected: the worktree is clean, each task has a focused commit, and the diff contains only the scanner application, tests, docs, and generated dependency lockfile.
