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

    merged = deduplicate_candidates(
        [
            DetectionCandidate(base, frozenset({"edge"})),
            DetectionCandidate(base + 2, frozenset({"region"})),
        ],
        diagonal=768,
    )

    assert len(merged) == 1
    assert merged[0].sources == frozenset({"edge", "region"})


def test_score_rewards_edge_support_and_source_agreement() -> None:
    quad = np.array([[80, 50], [540, 80], [510, 420], [60, 390]], np.float32)
    gray = np.full((480, 600), 35, np.uint8)
    cv2.fillConvexPoly(gray, quad.astype(np.int32), 235)
    edges = cv2.Canny(gray, 40, 120)

    single = score_candidate(
        DetectionCandidate(quad, frozenset({"edge"})), gray, edges
    )
    agreed = score_candidate(
        DetectionCandidate(quad, frozenset({"edge", "region"})), gray, edges
    )

    assert agreed > single >= 0.5


def test_refinement_moves_corners_toward_supported_edges() -> None:
    expected = np.array(
        [[80, 50], [540, 80], [510, 420], [60, 390]], np.float32
    )
    edges = np.zeros((480, 600), np.uint8)
    cv2.polylines(edges, [expected.astype(np.int32)], True, 255, 2)
    rough = expected + np.array(
        [[5, 4], [-5, 3], [-4, -5], [4, -3]], np.float32
    )

    refined = refine_corners(rough, edges)

    assert np.linalg.norm(refined - expected, axis=1).mean() < np.linalg.norm(
        rough - expected, axis=1
    ).mean()
