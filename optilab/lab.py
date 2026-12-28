"""Run reproducible comparisons and create self-contained reports."""

import json
from importlib.resources import files
from pathlib import Path
from statistics import median
from time import perf_counter

import numpy as np

from . import METHODS, PROBLEMS, minimize


def solve(p, method, start, alpha, limit, tol):
    return minimize(
        p.fun,
        p.grad,
        start,
        method=method,
        hess=p.hess,
        alpha=alpha,
        max_iter=limit,
        tol=tol,
    )


def classify(p, r):
    if not r.converged:
        return r.status
    lo, hi = np.linalg.eigvalsh(p.hess(r.x))
    if lo > 1e-9:
        return "minimum"
    if hi < -1e-9:
        return "maximum"
    if lo < -1e-9 and hi > 1e-9:
        return "saddle"
    return "stationary"


def comparison(name, start=None, alpha=None, limit=50000, tol=1e-6, repeats=1):
    p = PROBLEMS[name]
    if start is None:
        start = p.start
    if alpha is None:
        alpha = p.alpha
    if (
        len(start) != 2
        or not np.isfinite([*start, alpha, tol]).all()
        or max(map(abs, start)) > 10
    ):
        raise ValueError("Invalid starting point")
    if not (
        0 < alpha <= 1
        and 1e-12 <= tol <= 1
        and type(limit) == int
        and 1 <= limit <= 100000
    ):
        raise ValueError("Invalid experiment settings")
    results = []
    for method in METHODS:
        times = []
        for _ in range(repeats):
            before = perf_counter()
            r = solve(p, method, start, alpha, limit, tol)
            times.append(1000 * (perf_counter() - before))
        n = r.iterations
        # Preserve the first 100 steps and logarithmically sample longer runs.
        ids = np.unique(
            np.r_[
                np.arange(min(101, n + 1)),
                np.geomspace(1, max(n, 1), 420).round().astype(int),
                n,
            ]
        )
        ids = ids[ids <= n]
        trace = np.column_stack((ids, r.history[ids], r.values[ids], r.grad_norms[ids]))
        results.append(
            {
                "method": method,
                "status": classify(p, r),
                "updates": n,
                "f": r.fun,
                "norm": float(r.grad_norms[-1]),
                "x": float(r.x[0]),
                "y": float(r.x[1]),
                "nfev": r.nfev,
                "njev": r.njev,
                "nhev": r.nhev,
                "fallbacks": r.fallbacks,
                "ms": round(median(times), 4),
                "trace": trace.tolist(),
            }
        )
    return {
        "name": name,
        "start": start,
        "alpha": alpha,
        "limit": limit,
        "tol": tol,
        "bounds": p.bounds,
        "formula": p.formula,
        "results": results,
    }


def page(data, live=False):
    template = files("optilab").joinpath("dashboard.html").read_text(encoding="utf8")
    return template.replace("__DATA__", json.dumps(data, allow_nan=False)).replace(
        "__LIVE__", json.dumps(live)
    )


def export(path):
    Path(path).write_text(page({n: comparison(n) for n in PROBLEMS}), encoding="utf8")
