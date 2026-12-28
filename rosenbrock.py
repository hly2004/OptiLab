"""Two-dimensional Rosenbrock function, gradient and Hessian."""

import numpy as np


def rosenbrock(point):
    """Also accepts a pair of meshgrid arrays for visualization."""
    x, y = point
    return (1 - x)**2 + 100 * (y - x**2)**2


def gradient(point):
    x, y = point
    residual = y - x**2
    return np.array([2 * (x - 1) - 400 * x * residual, 200 * residual])


def hessian(point):
    x, y = point
    return np.array([[2 + 1200 * x**2 - 400 * y, -400 * x],
                     [-400 * x, 200]])
