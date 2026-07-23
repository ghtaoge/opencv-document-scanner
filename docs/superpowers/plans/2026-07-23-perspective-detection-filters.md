# Perspective Detection and Filter Presets Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Improve OpenCV document-corner detection, automatically process only high-confidence scans, and expose five precomputed filter presets.

**Architecture:** Keep `detector.py` as the three-path detection orchestrator and add a focused `detection_geometry.py` module for quadrilateral validation, scoring, deduplication, and side refinement. The backend owns the automatic-review threshold and returns `review_required`; the frontend routes high-confidence scans directly to the existing processing endpoint and otherwise opens the corner editor. All five presets are derived from one perspective-corrected base and stored in the existing temporary task workspace.

**Tech Stack:** Python 3.12, FastAPI, Pydantic, OpenCV, NumPy, Pillow, vanilla JavaScript, CSS, pytest, Node test runner, Playwright

---

## File Map

- Create `app/scanner/detection_geometry.py`: candidate type, validation, deduplication, scoring, line intersection, and corner refinement.
- Modify `app/scanner/detector.py`: preprocessing and edge, region, and line candidate generation; orchestration and calibrated confidence.
- Modify `app/config.py`: backend-owned automatic-processing confidence threshold.
- Modify `app/models.py`: add `review_required` to detection responses.
- Modify `app/services/scan_service.py`: apply review policy and persist five preset files.
- Modify `app/scanner/enhancement.py`: generate Original, Enhanced, Sharpen, Grayscale, and Black & white.
- Modify `app/static/js/app.js`: high-confidence automatic processing and failure fallback.
- Modify `app/static/index.html`: five preset controls and Updated result labels.
- Modify `app/static/styles.css`: stable five-item filter selector with narrow-screen scrolling.
- Modify `tests/image_factory.py`: deterministic difficult document fixtures.
- Create `tests/test_detection_geometry.py`: focused scoring/refinement tests.
- Modify `tests/test_detector.py`: multi-path detection and confidence routing coverage.
- Modify `tests/test_enhancement.py`: five-preset behavior and quality assertions.
- Modify `tests/test_scan_service.py`, `tests/test_scan_processing.py`, and `tests/test_api.py`: API policy and output-contract coverage.
- Modify `tests/test_frontend.py`: static five-mode accessibility assertions.
- Modify `tests/e2e/scanner.spec.js`: automatic and manual browser workflows.
- Modify `README.md`: document automatic perspective correction and the five presets.

### Task 1: Detection Geometry Primitives

**Files:**
- Create: `app/scanner/detection_geometry.py`
- Create: `tests/test_detection_geometry.py`

- [ ] **Step 1: Write failing geometry tests**

```python
import cv2
import numpy as np

from app.scanner.detection_geometry import (
    DetectionCandidate,
    deduplicate_candidates,
    is_valid_quad,
    refine_corners,
    score_candidate,
)


def test_validation_rejects_degenerate_and_accepts_page_quad() -> None:
    valid = np.array([[80, 50], [540, 80], [510, 420], [60, 390]], np.float32)
    flat = np.array([[10, 10], [200, 11], [220, 12], [20, 11]], np.float32)
    assert is_valid_quad(valid, 600, 480)
    assert not is_valid_quad(flat, 600, 480)


def test_deduplication_merges_source_agreement() -> None:
    base = np.array([[80, 50], [540, 80], [510, 420], [60, 390]], np.float32)
    merged = deduplicate_candidates([
        DetectionCandidate(base, frozenset({"edge"})),
        DetectionCandidate(base + 2, frozenset({"region"})),
    ], diagonal=768)
    assert len(merged) == 1
    assert merged[0].sources == frozenset({"edge", "region"})


def test_score_rewards_edge_support_and_source_agreement() -> None:
    quad = np.array([[80, 50], [540, 80], [510, 420], [60, 390]], np.float32)
    gray = np.full((480, 600), 35, np.uint8)
    cv2.fillConvexPoly(gray, quad.astype(np.int32), 235)
    edges = cv2.Canny(gray, 40, 120)
    single = score_candidate(DetectionCandidate(quad, frozenset({"edge"})), gray, edges)
    agreed = score_candidate(
        DetectionCandidate(quad, frozenset({"edge", "region"})), gray, edges
    )
    assert agreed > single >= 0.5


def test_refinement_moves_corners_toward_supported_edges() -> None:
    expected = np.array([[80, 50], [540, 80], [510, 420], [60, 390]], np.float32)
    edges = np.zeros((480, 600), np.uint8)
    cv2.polylines(edges, [expected.astype(np.int32)], True, 255, 2)
    rough = expected + np.array([[5, 4], [-5, 3], [-4, -5], [4, -3]], np.float32)
    refined = refine_corners(rough, edges)
    assert np.linalg.norm(refined - expected, axis=1).mean() < np.linalg.norm(
        rough - expected, axis=1
    ).mean()
```

- [ ] **Step 2: Run the focused tests and verify import failure**

Run: `python -m pytest tests/test_detection_geometry.py -q`

Expected: FAIL with `ModuleNotFoundError: No module named 'app.scanner.detection_geometry'`.

- [ ] **Step 3: Implement candidate geometry, scoring, deduplication, and refinement**

Create `app/scanner/detection_geometry.py` with these public contracts and bounded scores:

```python
from dataclasses import dataclass

import cv2
import numpy as np

from app.scanner.transform import order_corners


@dataclass(frozen=True, slots=True)
class DetectionCandidate:
    corners: np.ndarray
    sources: frozenset[str]


def is_valid_quad(corners: np.ndarray, width: int, height: int) -> bool:
    try:
        ordered = order_corners(corners)
    except Exception:
        return False
    contour = ordered.reshape((-1, 1, 2))
    area = float(cv2.contourArea(contour))
    return (
        cv2.isContourConvex(contour)
        and area >= width * height * 0.06
        and ordered[:, 0].min() >= -0.02 * width
        and ordered[:, 0].max() <= 1.02 * width
        and ordered[:, 1].min() >= -0.02 * height
        and ordered[:, 1].max() <= 1.02 * height
    )


def deduplicate_candidates(
    candidates: list[DetectionCandidate], diagonal: float
) -> list[DetectionCandidate]:
    merged: list[DetectionCandidate] = []
    for candidate in candidates:
        ordered = order_corners(candidate.corners)
        for index, existing in enumerate(merged):
            distance = float(np.linalg.norm(ordered - existing.corners, axis=1).mean())
            if distance <= diagonal * 0.025:
                merged[index] = DetectionCandidate(
                    (ordered + existing.corners) / 2,
                    existing.sources | candidate.sources,
                )
                break
        else:
            merged.append(DetectionCandidate(ordered, candidate.sources))
    return merged
```

Use the following formulas for scoring so confidence remains reproducible:

```python
def score_candidate(
    candidate: DetectionCandidate, gray: np.ndarray, edges: np.ndarray
) -> float:
    corners = order_corners(candidate.corners)
    height, width = gray.shape
    area = float(cv2.contourArea(corners.reshape((-1, 1, 2))))
    area_score = min(1.0, area / (width * height * 0.55))
    rect_width, rect_height = cv2.minAreaRect(corners)[1]
    rectangularity = min(1.0, area / max(1.0, rect_width * rect_height))

    sides = np.roll(corners, -1, axis=0) - corners
    cosines = []
    for index in range(4):
        first = sides[index - 1]
        second = sides[index]
        denominator = max(1.0, float(np.linalg.norm(first) * np.linalg.norm(second)))
        cosines.append(abs(float(np.dot(first, second))) / denominator)
    angle_score = max(0.0, 1.0 - float(np.mean(cosines)) / 0.75)

    inverse = cv2.bitwise_not(cv2.threshold(edges, 0, 255, cv2.THRESH_BINARY)[1])
    distance = cv2.distanceTransform(inverse, cv2.DIST_L2, 3)
    edge_samples: list[float] = []
    contrast_samples: list[float] = []
    band = max(3.0, min(width, height) * 0.008)
    for start, end in zip(corners, np.roll(corners, -1, axis=0), strict=True):
        direction = end - start
        length = max(1.0, float(np.linalg.norm(direction)))
        inward = np.array([-direction[1], direction[0]], np.float32) / length
        for fraction in np.linspace(0.08, 0.92, 48):
            point = start + direction * fraction
            x = int(np.clip(round(point[0]), 0, width - 1))
            y = int(np.clip(round(point[1]), 0, height - 1))
            edge_samples.append(float(np.exp(-distance[y, x] / 3.0)))
            inside = point + inward * band
            outside = point - inward * band
            ix = int(np.clip(round(inside[0]), 0, width - 1))
            iy = int(np.clip(round(inside[1]), 0, height - 1))
            ox = int(np.clip(round(outside[0]), 0, width - 1))
            oy = int(np.clip(round(outside[1]), 0, height - 1))
            contrast_samples.append(abs(float(gray[iy, ix]) - float(gray[oy, ox])))

    edge_score = float(np.mean(edge_samples))
    contrast_score = min(1.0, float(np.mean(contrast_samples)) / 48.0)
    agreement_score = min(len(candidate.sources), 3) / 3
    total = (
        0.20 * area_score
        + 0.15 * rectangularity
        + 0.15 * angle_score
        + 0.25 * edge_score
        + 0.15 * contrast_score
        + 0.10 * agreement_score
    )
    return float(np.clip(total, 0.0, 1.0))
```

Implement `refine_corners` by selecting edge pixels near each candidate side,
fitting supported sides, and intersecting adjacent lines. Preserve original sides
with fewer than 12 supporting pixels and return the original candidate if any
intersection is parallel/non-finite or if the refined quadrilateral is invalid:

```python
def refine_corners(corners: np.ndarray, edges: np.ndarray) -> np.ndarray:
    ordered = order_corners(corners)
    height, width = edges.shape
    ys, xs = np.nonzero(edges)
    edge_points = np.column_stack((xs, ys)).astype(np.float32)
    band = max(4.0, min(width, height) * 0.012)
    lines: list[tuple[np.ndarray, np.ndarray]] = []
    for start, end in zip(ordered, np.roll(ordered, -1, axis=0), strict=True):
        vector = end - start
        length = max(1.0, float(np.linalg.norm(vector)))
        unit = vector / length
        relative = edge_points - start
        along = relative @ unit
        distance = np.abs(relative[:, 0] * unit[1] - relative[:, 1] * unit[0])
        supported = edge_points[
            (along >= -0.03 * length)
            & (along <= 1.03 * length)
            & (distance <= band)
        ]
        if len(supported) < 12:
            lines.append((start, vector / length))
            continue
        vx, vy, x0, y0 = cv2.fitLine(supported, cv2.DIST_HUBER, 0, 0.01, 0.01)
        lines.append((np.array([float(x0), float(y0)]), np.array([float(vx), float(vy)])))

    refined = []
    for index in range(4):
        first_point, first_direction = lines[index - 1]
        second_point, second_direction = lines[index]
        matrix = np.column_stack((first_direction, -second_direction))
        determinant = float(np.linalg.det(matrix))
        if abs(determinant) < 1e-5:
            return ordered
        factors = np.linalg.solve(matrix, second_point - first_point)
        refined.append(first_point + first_direction * factors[0])
    result = np.asarray(refined, np.float32)
    return result if is_valid_quad(result, width, height) else ordered
```

- [ ] **Step 4: Run geometry tests**

Run: `python -m pytest tests/test_detection_geometry.py -q`

Expected: `4 passed`.

- [ ] **Step 5: Commit the geometry unit**

```powershell
git add app/scanner/detection_geometry.py tests/test_detection_geometry.py
git commit -m "feat: add document candidate geometry scoring"
```

### Task 2: Multi-strategy Document Detection

**Files:**
- Modify: `app/scanner/detector.py`
- Modify: `tests/image_factory.py`
- Modify: `tests/test_detector.py`

- [ ] **Step 1: Add difficult deterministic fixtures**

Add helpers to `tests/image_factory.py` that derive from `make_document_image`:

```python
def make_shadowed_document_image() -> tuple[np.ndarray, np.ndarray]:
    image, corners = make_document_image(1000, 800)
    shadow = np.linspace(0.48, 1.0, image.shape[1], dtype=np.float32)[None, :, None]
    return np.clip(image.astype(np.float32) * shadow, 0, 255).astype(np.uint8), corners


def make_low_contrast_document_image() -> tuple[np.ndarray, np.ndarray]:
    image, corners = make_document_image(1000, 800)
    return cv2.convertScaleAbs(image, alpha=0.42, beta=92), corners


def make_broken_edge_document_image() -> tuple[np.ndarray, np.ndarray]:
    image, corners = make_document_image(1000, 800)
    points = (corners * np.array([999, 799], np.float32)).astype(np.int32)
    for start, end in zip(points, np.roll(points, -1, axis=0), strict=True):
        midpoint = ((start + end) / 2).astype(np.int32)
        cv2.line(image, tuple(midpoint - 24), tuple(midpoint + 24), (52, 56, 58), 14)
    return image, corners
```

- [ ] **Step 2: Add failing detector behavior tests**

```python
@pytest.mark.parametrize(
    "factory",
    [make_shadowed_document_image, make_low_contrast_document_image,
     make_broken_edge_document_image],
)
def test_detect_document_handles_difficult_boundaries(factory) -> None:
    image, expected = factory()
    result = detect_document(image, preview_max_side=1600)
    assert result.detected is True
    np.testing.assert_allclose(result.corners, expected, atol=0.055)


def test_detect_document_keeps_no_document_confidence_below_review_level() -> None:
    result = detect_document(make_no_document_image(), preview_max_side=1600)
    assert result.detected is False
    assert result.confidence < 0.60
```

- [ ] **Step 3: Run detector tests and verify difficult cases fail**

Run: `python -m pytest tests/test_detector.py -q`

Expected: at least one parametrized difficult-boundary case FAILS with the current
single Canny-contour implementation.

- [ ] **Step 4: Implement three candidate paths in `detector.py`**

Replace the single contour loop with focused private helpers:

```python
def _contour_candidates(mask: np.ndarray, source: str) -> list[DetectionCandidate]:
    height, width = mask.shape
    frame_area = float(width * height)
    contours, _ = cv2.findContours(mask, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    results: list[DetectionCandidate] = []
    for contour in sorted(contours, key=cv2.contourArea, reverse=True)[:20]:
        if cv2.contourArea(contour) < frame_area * 0.06:
            continue
        hull = cv2.convexHull(contour)
        perimeter = cv2.arcLength(hull, True)
        for epsilon in (0.012, 0.02, 0.035):
            polygon = cv2.approxPolyDP(hull, epsilon * perimeter, True)
            if len(polygon) == 4:
                results.append(
                    DetectionCandidate(order_corners(polygon.reshape(4, 2)), frozenset({source}))
                )
                break
    return results
```

Build the edge and region paths with explicit reusable masks:

```python
def _edge_candidates(gray: np.ndarray) -> tuple[np.ndarray, list[DetectionCandidate]]:
    height, width = gray.shape
    enhanced = cv2.createCLAHE(2.0, (8, 8)).apply(gray)
    smooth = cv2.bilateralFilter(enhanced, 7, 42, 42)
    median = float(np.median(smooth))
    pairs = ((0.50, 1.15), (0.66, 1.33))
    masks = []
    candidates = []
    size = max(3, int(round(min(width, height) * 0.008)) | 1)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (size, size))
    for lower_scale, upper_scale in pairs:
        lower = int(max(0, lower_scale * median))
        upper = int(min(255, max(lower + 20, upper_scale * median)))
        raw = cv2.Canny(smooth, lower, upper)
        closed = cv2.morphologyEx(raw, cv2.MORPH_CLOSE, kernel)
        masks.append(closed)
        candidates.extend(_contour_candidates(closed, "edge"))
    return cv2.bitwise_or(masks[0], masks[1]), candidates


def _region_candidates(image: np.ndarray, gray: np.ndarray) -> list[DetectionCandidate]:
    height, width = gray.shape
    block = max(31, (min(width, height) // 12) | 1)
    _, otsu = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    adaptive = cv2.adaptiveThreshold(
        gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, block, 7
    )
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    low_saturation = cv2.inRange(hsv, (0, 0, 105), (179, 115, 255))
    size = max(5, int(round(min(width, height) * 0.015)) | 1)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (size, size))
    candidates = []
    for mask in (otsu, adaptive, low_saturation):
        cleaned = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
        cleaned = cv2.morphologyEx(cleaned, cv2.MORPH_OPEN, kernel)
        candidates.extend(_contour_candidates(cleaned, "region"))
    return candidates
```

Implement `_line_candidates(edges)` using `cv2.HoughLines(edges, 1, np.pi / 180,
max(60, min(width, height) // 5))`. Convert each line normal to
`[cos(2*theta), sin(2*theta)]`, cluster the top 80 lines with deterministic
`cv2.kmeans(..., K=2)`, reject clusters whose mean directions differ by less than
45 degrees, choose the minimum and maximum center-relative rho in each cluster,
and solve the four intersections. Emit the ordered quad with source `line` only if
`is_valid_quad` accepts it. This path emits at most one candidate and must return
an empty list when clustering or an intersection is degenerate.

In `detect_document`, merge and deduplicate all sources, score candidates, refine
only the top three, rescore, and normalize the winner. If at least one valid
candidate exists, always return its corners even when confidence is below `0.60`,
so the manual editor starts from the best available geometry. Use the safe inset
fallback only when no valid candidate exists. Return `detected=True` only at
confidence `>= 0.60`; the service layer separately applies the stricter automatic
processing threshold.

- [ ] **Step 5: Run detector and transform tests**

Run: `python -m pytest tests/test_detector.py tests/test_transform.py -q`

Expected: all tests PASS, including difficult fixtures within `0.055` normalized
corner tolerance and the no-document confidence below `0.60`.

- [ ] **Step 6: Commit the detector pipeline**

```powershell
git add app/scanner/detector.py tests/image_factory.py tests/test_detector.py
git commit -m "feat: fuse document boundary detection strategies"
```

### Task 3: Backend Review Policy

**Files:**
- Modify: `app/config.py`
- Modify: `app/models.py`
- Modify: `app/services/scan_service.py`
- Modify: `tests/test_scan_service.py`
- Modify: `tests/test_api.py`

- [ ] **Step 1: Write failing review-policy tests**

Add to `tests/test_scan_service.py`:

```python
@pytest.mark.anyio
async def test_create_scan_exposes_backend_review_decision(tmp_path) -> None:
    settings = Settings(task_root=tmp_path / "tasks", auto_process_confidence=0.70)
    service = ScanService(settings, TaskStore(settings.task_root, settings.task_ttl_seconds))
    image, _ = make_document_image()
    created = await service.create_scan(make_upload(encode_jpeg(image)))
    assert created.detection.detected is True
    assert created.detection.review_required is (
        created.detection.confidence < settings.auto_process_confidence
    )


@pytest.mark.anyio
async def test_no_document_always_requires_review(tmp_path) -> None:
    settings = Settings(task_root=tmp_path / "tasks")
    service = ScanService(settings, TaskStore(settings.task_root, settings.task_ttl_seconds))
    created = await service.create_scan(make_upload(encode_jpeg(make_no_document_image())))
    assert created.detection.review_required is True
```

Extend `tests/test_api.py` to assert `review_required` is a JSON boolean in the
creation response.

- [ ] **Step 2: Run policy tests and verify model/config failures**

Run: `python -m pytest tests/test_scan_service.py tests/test_api.py -q`

Expected: FAIL because `Settings` and `DetectionInfo` do not yet expose the new
fields.

- [ ] **Step 3: Implement the backend-owned decision**

Add to `Settings`:

```python
auto_process_confidence: float = 0.78
```

Add to `DetectionInfo`:

```python
review_required: bool
```

In `ScanService._analyze_source`, compute and persist:

```python
review_required = (
    not detection.detected
    or detection.confidence < self.settings.auto_process_confidence
)
```

Include the boolean in metadata and the returned `DetectionInfo`. Set the message
to `"已可靠检测到文档边缘"` for the automatic branch,
`"检测到可能的文档边缘，请确认四角"` for a usable but uncertain candidate, and
the existing manual message when no candidate exists.

- [ ] **Step 4: Run service and API tests**

Run: `python -m pytest tests/test_scan_service.py tests/test_api.py -q`

Expected: all tests PASS.

- [ ] **Step 5: Commit the review policy**

```powershell
git add app/config.py app/models.py app/services/scan_service.py tests/test_scan_service.py tests/test_api.py
git commit -m "feat: expose automatic scan review policy"
```

### Task 4: Five Filter Presets

**Files:**
- Modify: `app/scanner/enhancement.py`
- Modify: `app/services/scan_service.py`
- Modify: `tests/test_enhancement.py`
- Modify: `tests/test_scan_processing.py`
- Modify: `tests/test_api.py`

- [ ] **Step 1: Replace three-mode assertions with five-preset quality tests**

```python
def test_enhance_all_returns_five_presets_with_stable_shapes() -> None:
    gradient = np.tile(np.arange(64, dtype=np.uint8), (48, 1)) * 4
    image = np.dstack([gradient, gradient, gradient])
    results = enhance_all(image)
    assert set(results) == {"original", "enhanced", "sharpen", "gray", "bw"}
    assert results["original"].shape == results["enhanced"].shape == (48, 64, 3)
    assert results["sharpen"].shape == (48, 64, 3)
    assert results["gray"].shape == results["bw"].shape == (48, 64)
    assert set(np.unique(results["bw"])).issubset({0, 255})


def test_sharpen_increases_text_edge_contrast_without_mutation() -> None:
    image = np.full((160, 220, 3), 220, np.uint8)
    cv2.putText(image, "SCAN", (20, 105), cv2.FONT_HERSHEY_SIMPLEX, 2.2, (55, 55, 55), 5)
    original = image.copy()
    results = enhance_all(image)
    base_edges = cv2.Laplacian(cv2.cvtColor(results["enhanced"], cv2.COLOR_BGR2GRAY), cv2.CV_32F).var()
    sharp_edges = cv2.Laplacian(cv2.cvtColor(results["sharpen"], cv2.COLOR_BGR2GRAY), cv2.CV_32F).var()
    assert sharp_edges > base_edges
    np.testing.assert_array_equal(image, original)
```

Update processing/API expectations to the five keys and documented filenames.

- [ ] **Step 2: Run focused tests and verify contract failures**

Run: `python -m pytest tests/test_enhancement.py tests/test_scan_processing.py tests/test_api.py -q`

Expected: FAIL because the implementation still returns `color`, `gray`, and
`bw` only.

- [ ] **Step 3: Implement five conservative presets**

Refactor `enhance_all` so it starts with `original = image.copy()`, computes the
existing CLAHE-based `enhanced`, and adds:

```python
denoised = cv2.bilateralFilter(enhanced, 5, 24, 24)
soft = cv2.GaussianBlur(denoised, (0, 0), 0.9)
sharpen = cv2.addWeighted(denoised, 1.35, soft, -0.35, 0)
gray = cv2.cvtColor(enhanced, cv2.COLOR_BGR2GRAY)
bw = cv2.adaptiveThreshold(
    gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 31, 15
)
return {
    "original": original,
    "enhanced": enhanced,
    "sharpen": sharpen,
    "gray": gray,
    "bw": bw,
}
```

Update `ScanService.RESULTS` to:

```python
RESULTS = {
    "original": ("scan-original.jpg", ".jpg", "image/jpeg"),
    "enhanced": ("scan-enhanced.jpg", ".jpg", "image/jpeg"),
    "sharpen": ("scan-sharpen.jpg", ".jpg", "image/jpeg"),
    "gray": ("scan-gray.jpg", ".jpg", "image/jpeg"),
    "bw": ("scan-bw.png", ".png", "image/png"),
}
```

Encode modes using the extension and quality already stored in `RESULTS`, preserving
JPEG quality 95 and PNG compression 3. Set output dimensions from the warped base.

- [ ] **Step 4: Run filter, processing, and API tests**

Run: `python -m pytest tests/test_enhancement.py tests/test_scan_processing.py tests/test_api.py -q`

Expected: all tests PASS with five decodable outputs.

- [ ] **Step 5: Commit the presets**

```powershell
git add app/scanner/enhancement.py app/services/scan_service.py tests/test_enhancement.py tests/test_scan_processing.py tests/test_api.py
git commit -m "feat: add five document filter presets"
```

### Task 5: Automatic Frontend Routing

**Files:**
- Modify: `app/static/js/app.js`
- Modify: `tests/e2e/scanner.spec.js`

- [ ] **Step 1: Add browser tests for both routing branches and fallback**

Update the primary fixture test to expect a high-confidence upload to reach
`#screen-result` without seeing `#screen-editor`, then click Re-edit and verify the
canvas. Add a low-confidence test using `tests/fixtures/generated-background.jpg`
that expects `#screen-editor`. Add a mocked failure test:

```javascript
test("automatic processing failure falls back to corner review", async ({ page }) => {
  await page.route("**/api/scans/*/process", async (route) => {
    await route.fulfill({
      status: 500,
      contentType: "application/json",
      body: JSON.stringify({ error: { code: "PROCESSING_FAILED", message: "处理失败" } }),
    });
  });
  await page.goto("/");
  await page.locator("#file-input").setInputFiles(fixture);
  await expect(page.locator("#screen-editor")).toBeVisible();
  await expect(page.locator("#detection-message")).toContainText("确认四角");
});
```

- [ ] **Step 2: Run the high-confidence browser case and verify it fails**

Run: `npx playwright test tests/e2e/scanner.spec.js --grep "upload" --project=desktop`

Expected: FAIL because every upload currently opens the editor.

- [ ] **Step 3: Refactor `app.js` into reusable result and editor transitions**

Add helpers with these contracts:

```javascript
async function showEditor(created, message = created.detection.message) {
  await editor.load(created.preview_url, created.corners);
  elements.detectionMessage.textContent = message;
  setScreen("editor");
}

function showResult(processed) {
  state.processed = processed;
  elements.resultSize.textContent = `${processed.image.width} × ${processed.image.height} px`;
  switchMode("enhanced");
  setScreen("result");
}
```

In `handleFile`, after storing `created`, branch on
`created.detection.review_required`. The manual branch calls `showEditor(created)`.
The automatic branch changes the busy message, calls `processScan` with returned
corners, and calls `showResult`. On a non-expiration processing error, call
`showEditor(created, "自动校正未完成，请确认四角")` and show the API error. Preserve
the existing expired-task behavior.

Refactor `processDocument` to call `showResult` and ensure both automatic processing
and regeneration default to Enhanced.

- [ ] **Step 4: Run browser workflow tests**

Run: `npx playwright test tests/e2e/scanner.spec.js --project=desktop`

Expected: automatic, manual, fallback, camera-denial, and camera-capture cases PASS.

- [ ] **Step 5: Commit automatic routing**

```powershell
git add app/static/js/app.js tests/e2e/scanner.spec.js
git commit -m "feat: auto-process reliable document detections"
```

### Task 6: Five-preset Result Controls

**Files:**
- Modify: `app/static/index.html`
- Modify: `app/static/styles.css`
- Modify: `tests/test_frontend.py`
- Modify: `tests/e2e/scanner.spec.js`

- [ ] **Step 1: Write failing static and browser assertions**

Change `tests/test_frontend.py` to require:

```python
for mode in ("original", "enhanced", "sharpen", "gray", "bw"):
    assert f'data-mode="{mode}"' in HTML
assert "overflow-x: auto" in CSS
```

In the result workflow, assert the initial image URL contains `/results/enhanced`,
click every mode, and verify Sharpen downloads as `scan-sharpen.jpg`.

- [ ] **Step 2: Run frontend tests and verify missing controls**

Run: `python -m pytest tests/test_frontend.py -q`

Expected: FAIL for Original, Enhanced, and Sharpen controls.

- [ ] **Step 3: Implement the five-item selector**

Replace the existing mode buttons in `index.html` with:

```html
<button type="button" data-mode="original" aria-pressed="false">原图</button>
<button type="button" data-mode="enhanced" aria-pressed="true">增强</button>
<button type="button" data-mode="sharpen" aria-pressed="false">锐化</button>
<button type="button" data-mode="gray" aria-pressed="false">灰度</button>
<button type="button" data-mode="bw" aria-pressed="false">黑白</button>
```

Change `.segmented-control` to a horizontally scrollable fixed-track selector:

```css
.segmented-control {
  display: grid;
  grid-template-columns: repeat(5, minmax(58px, 1fr));
  overflow-x: auto;
  scrollbar-width: thin;
  border: 1px solid var(--line);
  border-radius: 6px;
  padding: 3px;
  background: var(--surface-muted);
  gap: 3px;
}
.segmented-control button {
  min-width: 58px;
  min-height: 38px;
}
```

Split the shared desktop grid rule so the result panel has enough stable width for
all five labels while the editor retains its current proportions:

```css
.editor-layout {
  grid-template-columns: minmax(0, 1fr) 280px;
}
.result-layout {
  grid-template-columns: minmax(0, 1fr) 340px;
}
@media (max-width: 760px) {
  .editor-layout,
  .result-layout {
    grid-template-columns: minmax(0, 1fr);
  }
}
```

Do not change stage, panel, or button dimensions based on the selected mode.

- [ ] **Step 4: Run static, JavaScript, and desktop browser tests**

Run: `python -m pytest tests/test_frontend.py -q`

Run: `npm run test:js`

Run: `npx playwright test tests/e2e/scanner.spec.js --project=desktop`

Expected: all commands PASS and preset switching updates both preview and download.

- [ ] **Step 5: Commit result controls**

```powershell
git add app/static/index.html app/static/styles.css tests/test_frontend.py tests/e2e/scanner.spec.js
git commit -m "feat: expose five scan preset controls"
```

### Task 7: Documentation and Full Verification

**Files:**
- Modify: `README.md`
- Modify: `tests/e2e/scanner.spec.js` only if verification exposes a real assertion gap

- [ ] **Step 1: Update user-facing feature documentation**

Update README features and workflow to state that reliable detections skip manual
review, uncertain detections retain the four-corner editor, and results include
Original, Enhanced, Sharpen, Grayscale, and Black & white. Explicitly keep
automatic orientation and OCR out of the feature list.

- [ ] **Step 2: Run Python quality and test suites**

Run: `python -m ruff check app tests scripts`

Expected: `All checks passed!`

Run: `python -m pytest`

Expected: all Python tests PASS.

- [ ] **Step 3: Run JavaScript and full browser suites**

Run: `npm run test:js`

Expected: all Node tests PASS.

Run: `npm run test:e2e`

Expected: all Playwright tests PASS for configured desktop and mobile projects.

- [ ] **Step 4: Inspect desktop and mobile screenshots**

Open the latest `test-results/manual/*-result.png` screenshots and verify that the
image is nonblank, all five labels fit, the filter strip does not overlap result
actions, and there is no document-level horizontal overflow. Check a corrected
fixture visually for retained paper edges and absent background strips.

- [ ] **Step 5: Verify repository state and commit documentation**

Run: `git diff --check`

Expected: no whitespace errors.

```powershell
git add README.md
git commit -m "docs: describe automatic perspective correction"
git status --short --branch
```

Expected: clean `main` worktree after the documentation commit.
