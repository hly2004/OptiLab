"""Fixed steps and descent directions with optional Armijo backtracking."""

from collections import deque
from dataclasses import dataclass
from math import hypot

import numpy as np

METHODS = ("GD", "Armijo", "Newton", "Damped Newton", "BFGS", "L-BFGS")


@dataclass
class Result:
    history: np.ndarray
    values: np.ndarray
    grad_norms: np.ndarray
    steps: np.ndarray
    status: str
    nfev: int
    njev: int
    nhev: int
    fallbacks: int

    @property
    def x(self):
        return self.history[-1]

    @property
    def fun(self):
        return float(self.values[-1])

    @property
    def iterations(self):
        return len(self.steps)

    @property
    def converged(self):
        return self.status == "converged"


def two_loop(g, pairs):
    """Apply the L-BFGS inverse approximation without forming a dense matrix."""
    q = g.copy()
    coeff = []
    for s, y, rho in reversed(pairs):
        a = rho * (s @ q)
        coeff.append(a)
        q -= a * y
    if pairs:
        s, y, _ = pairs[-1]
        q *= (s @ y) / (y @ y)
    for (s, y, rho), a in zip(pairs, reversed(coeff)):
        q += s * (a - rho * (y @ q))
    return q


def minimize(
    fun,
    grad,
    x0,
    *,
    method="BFGS",
    hess=None,
    alpha=0.001,
    tol=1e-6,
    max_iter=50000,
    memory=8,
):
    """Minimize a scalar function. Only GD uses alpha. Newton uses full steps.
    The other four methods start backtracking at one. Convergence means
    stationarity, not a certificate of minimality. Counts include rejected trials.
    """
    if method not in METHODS:
        raise ValueError("Unknown method")
    if "Newton" in method and hess is None:
        raise ValueError("Newton requires hess")
    if type(memory) != int or memory < 1 or type(max_iter) != int or max_iter < 0:
        raise ValueError("Invalid memory or iteration budget")
    if not np.isfinite([alpha, tol]).all() or alpha <= 0 or tol < 0:
        raise ValueError("Invalid step size or tolerance")
    x = np.array(x0, dtype=float, copy=True)
    if x.ndim != 1 or not x.size or not np.isfinite(x).all():
        raise ValueError("Invalid x0")
    nfev = njev = nhev = fallbacks = 0

    def value(z):
        nonlocal nfev
        nfev += 1
        try:
            with np.errstate(all="ignore"):
                return float(fun(z))
        except (OverflowError, FloatingPointError):
            return np.inf

    def gradient(z):
        nonlocal njev
        njev += 1
        with np.errstate(all="ignore"):
            a = np.asarray(grad(z), dtype=float)
        if a.shape != x.shape:
            raise ValueError("Invalid gradient shape")
        return a

    f, g = value(x), gradient(x)
    if not np.isfinite([f, hypot(*g)]).all():
        raise ValueError("Invalid initial evaluation")
    points, values, norms, steps = [x], [f], [hypot(*g)], []
    pairs = deque(maxlen=memory)
    if method == "BFGS":
        B = np.eye(x.size)
    status = "iteration_limit"
    while norms[-1] > tol and len(steps) < max_iter:
        d = -g
        if "Newton" in method:
            nhev += 1
            H = np.asarray(hess(x), dtype=float)
            if H.shape != (x.size, x.size):
                raise ValueError("Invalid Hessian shape")
            if not np.isfinite(H).all():
                status = "numeric_error"
                break
            try:
                if method == "Damped Newton":
                    np.linalg.cholesky(H)
                d = np.linalg.solve(H, -g)
            except np.linalg.LinAlgError:
                if method == "Newton":
                    status = "singular"
                    break
                fallbacks += 1
        elif method == "BFGS":
            d = -(B @ g)
        elif method == "L-BFGS":
            d = -two_loop(g, pairs)
        search = method not in ("GD", "Newton")
        if search and g @ d >= 0:
            d = -g
            fallbacks += 1
        t = alpha if method == "GD" else 1.0
        for _ in range(50):
            with np.errstate(over="ignore", invalid="ignore"):
                z = x + t * d
            trial = value(z) if np.isfinite(z).all() else np.inf
            if not search or (np.isfinite(trial) and trial <= f + 1e-4 * t * (g @ d)):
                break
            t *= 0.5
        else:
            status = "line_search_failed"
            break
        if not np.isfinite(trial):
            status = "numeric_error"
            break
        if np.array_equal(z, x):
            status = "stalled"
            break
        new_g = gradient(z)
        norm = hypot(*new_g)
        if not np.isfinite(norm):
            status = "numeric_error"
            break
        if method in ("BFGS", "L-BFGS"):
            s, y = z - x, new_g - g
            sy = s @ y
            if sy > 1e-12 * hypot(*s) * hypot(*y):
                if method == "BFGS":
                    # Expanded inverse BFGS update, O(n²).
                    By = B @ y
                    B += ((sy + y @ By) / sy**2) * np.outer(s, s) - (
                        np.outer(By, s) + np.outer(s, By)
                    ) / sy
                else:
                    pairs.append((s, y, 1 / sy))
        x, f, g = z, trial, new_g
        points.append(x)
        values.append(f)
        norms.append(norm)
        steps.append(t)
    if norms[-1] <= tol:
        status = "converged"
    return Result(
        np.array(points),
        np.array(values),
        np.array(norms),
        np.array(steps),
        status,
        nfev,
        njev,
        nhev,
        fallbacks,
    )
