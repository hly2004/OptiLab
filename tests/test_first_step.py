import numpy as np
import pytest

from first_step import sphere, step


def test_first_step():
    x = np.array([5.0, 3.0])
    y = step(x, 0.1)
    np.testing.assert_allclose(y, [4.0, 2.4])
    assert sphere(y) == pytest.approx(21.76)
    np.testing.assert_array_equal(x, [5.0, 3.0])


def test_half_step_reaches_minimum():
    x = np.array([-3.0, 2.0, 7.0])
    np.testing.assert_allclose(step(x, 0.5), np.zeros_like(x))


def test_unit_step_preserves_objective():
    x = np.array([2.0, -1.0])
    np.testing.assert_array_equal(step(x, 1.0), -x)
    assert sphere(step(x, 1.0)) == sphere(x)
