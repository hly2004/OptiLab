"""Compare step sizes on the sphere function."""

from argparse import ArgumentParser

from first_step import sphere, sphere_grad
from gradient_descent import gradient_descent


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--alpha", nargs="+", type=float, default=[0.1, 0.5, 0.9, 1.0, 1.1])
    parser.add_argument("--max-iter", type=int, default=100)
    parser.add_argument("--tol", type=float, default=1e-6)
    args = parser.parse_args()
    for alpha in args.alpha:
        result = gradient_descent(
            sphere, sphere_grad, [5, 3], alpha=alpha, tol=args.tol, max_iter=args.max_iter
        )
        print(f"\nalpha={alpha:g}  updates={result.iterations}  converged={result.converged}")
        print("  k          x[0]          x[1]          f(x)      ||grad||")
        for k in sorted({0, 1, 2, result.iterations}):
            if k <= result.iterations:
                a, b = result.history[k]
                print(f"{k:3} {a:13.6g} {b:13.6g} {result.values[k]:13.6g} {result.grad_norms[k]:13.6g}")
