# Perspective Detection and Filter Presets Design

## Summary

Improve the existing OpenCV document scanner so that a high-confidence document
boundary is perspective-corrected immediately after upload, while uncertain
detections continue through the existing four-corner editor. Extend the result
view from three output modes to five fixed filter presets.

In this design, "automatic straightening" means document boundary detection,
cropping, and perspective correction only. It does not include semantic page
orientation, 90/180-degree rotation, OCR, or text-baseline deskew.

## Goals

- Detect document corners more reliably in clutter, shadows, low contrast, and
  partially broken borders.
- Automatically process only detections whose confidence is high enough to avoid
  surprising crops.
- Preserve manual correction as both a fallback and an explicit action from the
  result screen.
- Generate original, enhanced, sharpened, grayscale, and black-and-white results
  in one processing request.
- Keep processing offline and preserve the existing temporary-task lifecycle.

## Non-goals

- OCR or text extraction.
- Automatic 90, 180, or 270-degree page orientation.
- Text-line or baseline deskew after perspective correction.
- Curved-page dewarping.
- Adjustable filter sliders or user-authored filter parameters.
- A document history or persistent user storage.

## User Flow

1. The user uploads an image or captures one with the camera.
2. The server analyzes a resized detection copy and returns the best normalized
   corners, confidence, and a `review_required` decision.
3. For a high-confidence detection, the client immediately submits those corners
   for processing and opens the result view.
4. For any lower-confidence detection, the client opens the existing corner
   editor with the best candidate prefilled. If there is no usable candidate, a
   safe inset rectangle is used.
5. The result view defaults to Enhanced and lets the user switch immediately
   among all five generated presets.
6. The user can return to the corner editor from any result, adjust the corners,
   and regenerate all outputs.

If automatic processing fails after a high-confidence detection, the client keeps
the active task and falls back to the corner editor instead of returning to the
upload screen.

## Detection Pipeline

Detection runs on a copy whose longest side is limited by the existing
`preview_max_side` setting. Perspective transformation and result generation
continue to use the original-resolution decoded image.

### Preprocessing

Create reusable grayscale, LAB, and edge representations. Normalize local
contrast with CLAHE and use light denoising that preserves long page edges. All
morphological kernel sizes are derived from the working image dimensions so the
pipeline behaves consistently across supported resolutions.

### Candidate Sources

Generate quadrilateral candidates from three complementary OpenCV paths:

1. **Edge contours:** run multiple Canny threshold pairs, close short gaps, and
   approximate large convex contours with multiple polygon tolerances.
2. **Region segmentation:** construct masks from adaptive luminance and color
   separation, clean them morphologically, and approximate large region contours.
3. **Line intersections:** detect long line segments, cluster them into two
   dominant direction families, select plausible opposing boundary pairs, and
   intersect the four fitted lines.

Every source emits ordered, normalized `TL, TR, BR, BL` corners. Candidates that
are non-convex, too small, degenerate, or materially outside the image are
discarded before scoring. Geometrically similar candidates are deduplicated so a
single strategy cannot dominate through repeated variants.

### Candidate Scoring

Score each remaining candidate using bounded components:

- page-to-frame area ratio;
- convexity and reasonable corner angles;
- contour rectangularity;
- support from actual edge pixels along all four sides;
- luminance or color contrast between narrow strips inside and outside the page;
- agreement with geometrically similar candidates from other detection sources.

Center proximity may be a small tie-breaker but must not reject legitimately
off-center documents. The final confidence is a calibrated weighted score in
`[0, 1]`, not the raw score from any single detector.

The automatic-processing threshold is owned by backend configuration. The API
returns the resulting `review_required` boolean so the browser does not duplicate
or reinterpret confidence policy.

### Corner Refinement

For the best candidate, collect nearby edge pixels for each side, fit a robust
line, and recompute each corner from adjacent line intersections. Retain the
unrefined side or candidate if line support is insufficient or refinement makes
the geometry invalid. This reduces residual background strips and accidental
paper-edge cropping.

## Perspective Transformation

The existing homography-based transform remains the basis of output generation.
The refined normalized corners are mapped back to original-image coordinates,
validated, and ordered before transformation. Target width and height use the
maximum length of each pair of opposing edges, are bounded by `output_max_side`,
and use high-quality interpolation with replicated borders.

No aspect-ratio correction based on an assumed paper standard is applied because
receipts, cards, notebooks, and custom documents may have valid nonstandard
dimensions.

## Filter Presets

The processing request generates all outputs from the same perspective-corrected
base image:

| API key | Label | Processing | Format |
| --- | --- | --- | --- |
| `original` | Original | Perspective-corrected color image only | JPEG |
| `enhanced` | Enhanced | Local illumination and contrast correction | JPEG |
| `sharpen` | Sharpen | Enhanced image, light edge-preserving denoise, restrained unsharp mask | JPEG |
| `gray` | Grayscale | Grayscale conversion of the enhanced image | JPEG |
| `bw` | Black & white | Adaptive thresholding of the enhanced grayscale image | PNG |

Sharpening strength is fixed and conservative to avoid halos around text and
amplified JPEG artifacts. Presets are generated once and stored in the current
temporary task workspace; switching filters causes no reprocessing.

## API Changes

Extend `DetectionInfo` with:

```json
{
  "detected": true,
  "confidence": 0.87,
  "review_required": false,
  "message": "已可靠检测到文档边缘"
}
```

`corners` remains part of `ScanCreated` and stays normalized to the source image.
The processing endpoint and request shape remain unchanged. `ProcessResult.results`
uses the five new preset keys. Existing result URLs retain no-store caching and
download behavior.

## Frontend Changes

- After `createScan`, immediately call `processScan` when
  `review_required === false`; otherwise load the editor as today.
- Use distinct busy messages for boundary detection and result generation.
- If automatic processing fails without task expiration, load the returned corners
  in the editor and show a concise fallback message.
- Default the result view to `enhanced`.
- Replace the three-mode control with a five-item horizontal mode selector. It
  remains fully visible on desktop and horizontally scrollable on narrow screens,
  with stable item sizing and no compressed labels.
- Keep Re-edit available after automatic processing and ensure it regenerates all
  five results from the adjusted corners.
- Keep the preview and download target synchronized with the selected preset.

## Failure Handling

- No valid candidate: return the safe inset fallback and require review.
- Candidate below the automatic threshold: return the best candidate and require
  review rather than discarding useful detection work.
- Invalid refined geometry: retain the last valid unrefined candidate.
- Processing failure after automatic routing: preserve the task and route to the
  editor.
- Expired task: retain the existing explicit expiration message and return to
  upload.
- Invalid source, unsupported format, excessive upload size, and pixel limits keep
  their existing behavior.

## Performance and Privacy

- All analysis remains local to the server process; no image or metadata is sent
  to a third party.
- No model runtime or OCR dependency is added.
- Detection is capped at the configured preview size, candidate lists are bounded,
  and only the best candidates proceed to expensive line refinement.
- Original source and generated results retain the current task TTL and cleanup
  behavior.

## Testing Strategy

### Detector tests

Add deterministic fixtures for strong perspective, cluttered/dark backgrounds,
page shadows, low-contrast borders, partial edge gaps, off-center documents, and
images without a document. Assert corner tolerance, confidence bounds, and the
correct review decision. A no-document image must never enter the automatic path.

Test candidate validation, deduplication, line intersection, side refinement, and
score monotonicity as focused units where practical.

### Processing and API tests

- Verify all five outputs exist, decode successfully, use the documented media
  types and filenames, and have consistent corrected dimensions.
- Verify Original differs from Enhanced on an unevenly lit fixture and Sharpen
  increases measured edge contrast without changing dimensions.
- Verify scan creation returns `review_required` for both confidence branches.
- Verify existing upload validation, cleanup, result lookup, and invalid-corner
  behavior remain intact.

### Frontend and end-to-end tests

- High-confidence upload skips the editor and opens Enhanced results.
- Low-confidence upload opens the editor with returned corners.
- Automatic-processing failure falls back to the editor without losing the task.
- Switching each preset updates preview and download URLs.
- Re-editing and regenerating returns to Enhanced and refreshes all result URLs.
- Desktop and mobile layouts keep controls legible and non-overlapping; the mobile
  filter selector scrolls without resizing the result panel.

## Acceptance Criteria

- High-confidence document photos proceed directly from upload to corrected result.
- Uncertain photos never bypass manual corner review.
- Perspective output is generated from refined corners at original image quality.
- The result view exposes Original, Enhanced, Sharpen, Grayscale, and Black & white
  without additional server requests for processing.
- The user can always re-edit corners after automatic correction.
- Representative difficult fixtures improve without regressing current successful
  detection and transform tests.
- The full Python, JavaScript, and browser test suites pass on desktop and mobile
  viewport coverage.
