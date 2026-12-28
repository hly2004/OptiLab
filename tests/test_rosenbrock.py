import numpy as np
import pytest

from experiment_04 import START, TOL, run
from rosenbrock import gradient, hessian, rosenbrock


def central_difference(func, point, h=1e-5):
    """Differentiate each input coordinate and stack the resulting columns."""
    return np.stack([(func(point + d) - func(point - d)) / (2 * h)
                     for d in h * np.eye(2)], axis=-1)


@pytest.mark.parametrize("point", [START, (0, 1), (1, 1), (.3, -.4)])
def test_analytic_derivatives(point):
    p = np.array(point, dtype=float)
    np.testing.assert_allclose(gradient(p), central_difference(rosenbrock, p),
                               atol=1e-7, rtol=1e-8)
    np.testing.assert_allclose(hessian(p), central_difference(gradient, p),
                               atol=1e-6, rtol=1e-8)


def test_curvature_and_solution():
    assert rosenbrock((1, 1)) == 0
    np.testing.assert_array_equal(gradient((1, 1)), [0, 0])
    assert np.linalg.det(hessian((0, 1))) < 0
    low, high = np.linalg.eigvalsh(hessian((1, 1)))
    assert low > 0 and .00199 < 2 / high < .002


def test_first_step_and_convergence():
    result = run(.001)
    np.testing.assert_allclose(result.history[1], [-.9844, 1.088])
    assert result.converged and result.grad_norms[-1] <= TOL < result.grad_norms[-2]
    np.testing.assert_allclose(result.x, [1, 1], atol=3e-6)


def test_overshooting_is_not_convergence():
    result = run(.002)
    assert not result.converged
    assert result.values.min() < 1e-9 < result.fun
    assert np.linalg.norm(result.history[-1] - result.history[-2]) > .001
    assert np.linalg.norm(result.history[-1] - result.history[-3]) < 1e-8
