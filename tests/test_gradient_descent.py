import numpy as np
import pytest

from first_step import sphere, sphere_grad
from gradient_descent import gradient_descent


@pytest.mark.parametrize("alpha, steps", [(0.1, 73), (0.5, 1), (0.9, 73), (1, 100), (1.1, 100)])
def test_sphere_trajectory(alpha, steps):
    x0 = np.array([5.0, 3.0])
    result = gradient_descent(sphere, sphere_grad, x0, alpha=alpha, max_iter=100)
    np.testing.assert_array_equal(x0, [5, 3])
    assert result.iterations == steps
    assert result.converged == (alpha < 1)
    k = np.arange(steps + 1)
    q = 1 - 2 * alpha
    np.testing.assert_allclose(result.history, (q ** k)[:, None] * x0)
    np.testing.assert_allclose(result.values, 34 * q ** (2 * k))
    np.testing.assert_allclose(result.grad_norms, 2 * np.sqrt(34) * abs(q) ** k)


def test_start_at_minimum():
    result = gradient_descent(sphere, sphere_grad, [0, 0], tol=0)
    assert result.converged and result.iterations == 0


def test_no_updates_allowed():
    result = gradient_descent(sphere, sphere_grad, [1], max_iter=0)
    assert not result.converged and result.iterations == 0
    assert result.fun == 1


def test_last_update_meets_tolerance_exactly():
    result = gradient_descent(sphere, sphere_grad, [1], alpha=0.25, tol=1, max_iter=1)
    assert result.converged and result.iterations == 1


def test_shifted_quadratic_with_distinct_curvatures():
    center = np.array([1.0, -2.0])
    matrix = np.diag([1.0, 4.0])

    def objective(x):
        return 0.5 * (x - center) @ matrix @ (x - center)

    def gradient(x):
        return matrix @ (x - center)

    result = gradient_descent(objective, gradient, [0, 0], alpha=0.25)
    assert result.converged
    np.testing.assert_allclose(result.x, center, atol=1e-6)
    assert result.fun < 1e-12


@pytest.mark.parametrize("kwargs", [
    {"alpha": 0}, {"alpha": np.inf}, {"tol": -1}, {"tol": np.nan},
    {"max_iter": -1}, {"max_iter": 1.5},
])
def test_invalid_parameters(kwargs):
    with pytest.raises(ValueError):
        gradient_descent(sphere, sphere_grad, [1], **kwargs)


def test_wrong_gradient_shape():
    with pytest.raises(ValueError, match="shape"):
        gradient_descent(sphere, lambda x: np.ones(1), [1, 2])


def test_nonfinite_gradient():
    with pytest.raises(FloatingPointError):
        gradient_descent(sphere, lambda x: x * np.nan, [1])
