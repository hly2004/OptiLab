from pathlib import Path

import numpy as np
from PIL import Image

from visualize import draw_2d, experiment, gradient, grid, quadratic
import matplotlib.pyplot as plt


def test_grid_and_gradient():
    X, Y, Z = grid(3)
    np.testing.assert_array_equal(X[0], [-6, 0, 6])
    np.testing.assert_array_equal(Y[:, 0], [-4, 0, 4])
    np.testing.assert_array_equal(Z, [[100, 64, 100], [36, 0, 36], [100, 64, 100]])
    np.testing.assert_array_equal(gradient([5, 3]), [10, 24])


def test_path_and_surface_heights():
    result = experiment()
    assert result.converged and result.iterations == 34
    k = np.arange(35)
    expected = np.column_stack([5 * 0.6**k, 3 * (-0.6)**k])
    np.testing.assert_allclose(result.history, expected, atol=0)
    np.testing.assert_allclose(result.values, quadratic(result.history.T), atol=0)
    np.testing.assert_allclose(result.values, 61 * 0.36**k, atol=0)


def test_animation_stays_in_sync():
    result = experiment()
    fig, update = draw_2d(result)
    try:
        for k in range(result.iterations + 1):
            path, current, curve, dot, _ = update(k)
            np.testing.assert_allclose(np.array(path.get_data()).T, result.history[:k + 1])
            np.testing.assert_allclose(np.array(current.get_data())[:, 0], result.history[k])
            np.testing.assert_allclose(curve.get_ydata(), result.values[:k + 1])
            np.testing.assert_allclose(dot.get_ydata(), [result.values[k]])
    finally:
        plt.close(fig)


def test_published_gif():
    with Image.open(Path(__file__).resolve().parents[1] / "assets" / "descent.gif") as gif:
        assert gif.info["loop"] == 0
        assert gif.n_frames >= experiment().iterations + 1
        gif.seek(gif.n_frames - 1)
        gif.load()
