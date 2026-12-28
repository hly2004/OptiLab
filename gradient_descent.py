"""Fixed-step gradient descent for differentiable scalar objectives."""

from dataclasses import dataclass
from math import hypot

import numpy as np


@dataclass
class Result:
    history: np.ndarray  # Row k is x_k, including the initial point.
    values: np.ndarray
    grad_norms: np.ndarray
    converged: bool

    @property
    def iterations(self):
        return len(self.history) - 1

    @property
    def x(self):
        return self.history[-1]

    @property
    def fun(self):
        return self.values[-1]


def gradient_descent(func, grad, x0, *, alpha=0.1, tol=1e-6, max_iter=1000):
    """Stop when ||grad(x)||₂ <= tol or after max_iter updates.

    func returns a scalar and grad returns a vector of the same shape as x.
    Non-finite evaluations raise FloatingPointError. A small gradient alone
    does not guarantee a minimum for a nonconvex objective.
    """
    x = np.array(x0, dtype=float, copy=True)
    if x.ndim != 1 or x.size == 0 or not np.isfinite(x).all():
        raise ValueError("x0 must be a nonempty finite vector")
    if not np.isfinite(alpha) or alpha <= 0:
        raise ValueError("alpha must be finite and positive")
    if not np.isfinite(tol) or tol < 0:
        raise ValueError("tol must be finite and nonnegative")
    if type(max_iter) is not int or max_iter < 0:
        raise ValueError("max_iter must be a nonnegative integer")

    history, values, grad_norms = [], [], []
    with np.errstate(over="raise", invalid="raise", divide="raise"):
        for k in range(max_iter + 1):
            # 1. Evaluate the current point before taking another step.
            value = float(func(x))
            g = np.asarray(grad(x), dtype=float)
            if g.shape != x.shape:
                raise ValueError("gradient shape must match x")
            norm = hypot(*g)
            if not np.isfinite(value) or not np.isfinite(norm):
                raise FloatingPointError(f"Non-finite evaluation at iteration {k}")

            # 2. Keep the trajectory for verification and plotting.
            history.append(x.copy())
            values.append(value)
            grad_norms.append(norm)

            # 3. Check both x0 and the last permitted iterate.
            converged = norm <= tol
            if converged or k == max_iter:
                break

            # 4. Move against the gradient.
            x = x - alpha * g

    return Result(np.array(history), np.array(values), np.array(grad_norms), converged)
