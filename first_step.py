"""Experiment 01: take one gradient step on f(x) = xᵀx."""

import numpy as np


def sphere(x):
    return float(x @ x)


def sphere_grad(x):
    return 2 * x


def step(x, alpha):
    return x - alpha * sphere_grad(x)


if __name__ == "__main__":
    x0 = np.array([5.0, 3.0])
    alpha = 0.1
    x1 = step(x0, alpha)
    print(f"alpha = {alpha}")
    print(f"x0 = {x0}, f(x0) = {sphere(x0):.6g}")
    print(f"x1 = {x1}, f(x1) = {sphere(x1):.6g}")
