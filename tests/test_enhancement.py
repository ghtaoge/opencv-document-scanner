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
