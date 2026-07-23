import cv2
import numpy as np

from app.scanner.enhancement import enhance_all


def test_enhance_all_returns_five_presets_with_stable_shapes() -> None:
    gradient = np.tile(np.arange(64, dtype=np.uint8), (48, 1)) * 4
    image = np.dstack([gradient, gradient, gradient])
    results = enhance_all(image)
    assert set(results) == {"original", "enhanced", "sharpen", "gray", "bw"}
    assert results["original"].shape == (48, 64, 3)
    assert results["enhanced"].shape == (48, 64, 3)
    assert results["sharpen"].shape == (48, 64, 3)
    assert results["gray"].shape == (48, 64)
    assert results["bw"].shape == (48, 64)
    assert set(np.unique(results["bw"])).issubset({0, 255})


def test_enhancement_does_not_mutate_input() -> None:
    image = np.full((80, 60, 3), 127, dtype=np.uint8)
    original = image.copy()
    enhance_all(image)
    np.testing.assert_array_equal(image, original)


def test_original_is_unchanged_and_sharpen_increases_edge_contrast() -> None:
    image = np.full((160, 220, 3), 220, np.uint8)
    cv2.putText(
        image,
        "SCAN",
        (20, 105),
        cv2.FONT_HERSHEY_SIMPLEX,
        2.2,
        (55, 55, 55),
        5,
        cv2.LINE_AA,
    )

    results = enhance_all(image)
    base_edges = cv2.Laplacian(
        cv2.cvtColor(results["enhanced"], cv2.COLOR_BGR2GRAY), cv2.CV_32F
    ).var()
    sharp_edges = cv2.Laplacian(
        cv2.cvtColor(results["sharpen"], cv2.COLOR_BGR2GRAY), cv2.CV_32F
    ).var()

    np.testing.assert_array_equal(results["original"], image)
    assert sharp_edges > base_edges
