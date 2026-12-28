import numpy as np
import pytest

from optilab import METHODS, PROBLEMS, minimize
from optilab.lab import classify, comparison, page, solve


@pytest.mark.parametrize("problem", PROBLEMS.values())
def test_derivatives(problem):
    x = np.array([0.37, -0.92])
    for func, derivative in [(problem.fun, problem.grad), (problem.grad, problem.hess)]:
        approx = np.stack(
            [(func(x + d) - func(x - d)) / 2e-5 for d in np.eye(2) * 1e-5], axis=-1
        )
        np.testing.assert_allclose(derivative(x), approx, atol=1e-6)


@pytest.mark.parametrize("method", METHODS)
def test_rosenbrock(method):
    p = PROBLEMS["Rosenbrock"]
    r = solve(p, method, p.start, p.alpha, 50000, 1e-6)
    assert classify(p, r) == "minimum"
    np.testing.assert_allclose(r.x, [1, 1], atol=3e-6)
    assert r.nfev >= r.njev == r.iterations + 1 == len(r.values)
    assert r.nhev == (r.iterations if "Newton" in method else 0)
    if method not in ("Newton", "GD"):
        for k, t in enumerate(r.steps):
            x = r.history[k]
            change = p.grad(x) @ (r.history[k + 1] - x)
            assert 0 < t <= 1 and change < 0
            assert r.values[k + 1] <= r.values[k] + 1e-4 * change + 1e-13


@pytest.mark.parametrize("method", ["BFGS", "L-BFGS", "Damped Newton"])
def test_scipy_reference(method):
    from scipy.optimize import minimize as reference

    a = np.diag(np.arange(1, 13))

    def f(x):
        return 0.5 * x @ a @ x

    def g(x):
        return a @ x

    x = np.ones(12)
    ref = reference(f, x, method="BFGS", jac=g, tol=1e-9)
    r = minimize(
        f, g, x, method=method, hess=lambda x: a, memory=3, tol=1e-8, max_iter=200
    )
    assert r.converged and ref.fun < 1e-12
    np.testing.assert_allclose(r.x, ref.x, atol=1e-7)


def test_curvature():
    p = PROBLEMS["Himmelblau"]
    r = solve(p, "Newton", p.start, p.alpha, 100, 1e-6)
    assert classify(p, r) == "maximum"
    r = solve(p, "Damped Newton", p.start, p.alpha, 100, 1e-6)
    assert r.fallbacks and classify(p, r) == "minimum"


def test_boundary():
    p = PROBLEMS["Sphere"]
    assert solve(p, "GD", (0, 0), 0.1, 0, 0).converged
    assert solve(p, "GD", p.start, 0.5, 1, 0).converged
    assert solve(p, "GD", p.start, 0.1, 0, 0).status == "iteration_limit"
    r = minimize(
        p.fun, p.grad, p.start, method="Newton", hess=lambda x: np.zeros((2, 2))
    )
    assert r.status == "singular"
    p = PROBLEMS["Rosenbrock"]
    assert solve(p, "GD", p.start, 0.01, 100, 1e-6).status == "numeric_error"


@pytest.mark.parametrize(
    "kw",
    [
        {"alpha": 0},
        {"tol": -1},
        {"method": "unknown"},
        {"memory": 0},
        {"method": "Newton"},
    ],
)
def test_validation(kw):
    p = PROBLEMS["Sphere"]
    with pytest.raises(ValueError):
        minimize(p.fun, p.grad, p.start, **kw)


def test_dashboard():
    data = comparison("Sphere", [0, 0])
    assert all(len(r["trace"]) == 1 for r in data["results"])
    assert "__DATA__" not in page({"Sphere": data})
    with pytest.raises(ValueError):
        comparison("Sphere", limit=100001)
