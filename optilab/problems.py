"""Analytic 2-D objectives and plotting domains."""

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Problem:
    fun: Callable
    grad: Callable
    hess: Callable
    start: tuple
    bounds: tuple
    alpha: float
    formula: str


def rose(p):
    x, y = p
    return (1 - x) ** 2 + 100 * (y - x * x) ** 2


def rg(p):
    x, y = p
    r = y - x * x
    return np.array([2 * (x - 1) - 400 * x * r, 200 * r])


def rh(p):
    x, y = p
    return np.array([[2 + 1200 * x * x - 400 * y, -400 * x], [-400 * x, 200]])


def him(p):
    x, y = p
    return (x * x + y - 11) ** 2 + (x + y * y - 7) ** 2


def hg(p):
    x, y = p
    a, b = x * x + y - 11, x + y * y - 7
    return np.array([4 * x * a + 2 * b, 2 * a + 4 * y * b])


def hh(p):
    x, y = p
    return np.array(
        [[12 * x * x + 4 * y - 42, 4 * (x + y)], [4 * (x + y), 12 * y * y + 4 * x - 26]]
    )


def quadratic(c):
    return Problem(
        lambda p: p[0] ** 2 + c * p[1] ** 2,
        lambda p: np.array([2 * p[0], 2 * c * p[1]]),
        lambda p: np.diag([2.0, 2.0 * c]),
        (5.0, 3.0),
        (-6, 6, -4, 4),
        0.1 if c == 1 else 0.2,
        "x² + y²" if c == 1 else "x² + 4y²",
    )


PROBLEMS = {
    "Rosenbrock": Problem(
        rose,
        rg,
        rh,
        (-1.2, 1.0),
        (-1.8, 1.8, -0.6, 2.1),
        0.001,
        "(1 − x)² + 100(y − x²)²",
    ),
    "Himmelblau": Problem(
        him, hg, hh, (0.0, 0.0), (-5, 5, -5, 5), 0.01, "(x² + y − 11)² + (x + y² − 7)²"
    ),
    "Quadratic": quadratic(4),
    "Sphere": quadratic(1),
}
