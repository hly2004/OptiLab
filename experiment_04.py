"""Run the fixed-step comparison, export CSV and draw lesson 04 figures."""

import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm, LinearSegmentedColormap
import numpy as np

from gradient_descent import gradient_descent
from rosenbrock import gradient, hessian, rosenbrock

OUT = Path(__file__).parent / "assets"
START = (-1.2, 1.0)
TOL = 1e-6
LIMIT = 50_000
RATES = (0.0005, 0.001, 0.0015, 0.0019, 0.00199, 0.002, 0.01)
INK = "#142f47"
TEAL = "#007f78"
RED = "#d7492c"
COLORS = ["#7e879c", "#336ac0", "#9258a4", "#c0840a", TEAL, RED]
SEA = LinearSegmentedColormap.from_list("valley", ["#122947", "#165b89", "#19a29f", "#9bdfbd", "#fff7cf"])


def run(alpha):
    return gradient_descent(rosenbrock, gradient, START, alpha=alpha, tol=TOL, max_iter=LIMIT)


def compare():
    runs = {}
    with (OUT / "rosenbrock.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file, lineterminator="\n")
        writer.writerow(["alpha", "status", "updates", "first_f", "best_f", "final_f",
                         "final_grad_norm", "final_x", "final_y"])
        for alpha in RATES:
            try:
                result = run(alpha)
            except FloatingPointError as error:
                print(alpha, error)
                writer.writerow([alpha, "numeric_error"] + [""] * 7)
                continue
            runs[alpha] = result
            status = "converged" if result.converged else "iteration_limit"
            writer.writerow([alpha, status, result.iterations, result.values[1],
                             result.values.min(), result.fun, result.grad_norms[-1], *result.x])
            print(alpha, status, result.iterations, result.fun, result.grad_norms[-1])
    return runs


def canvas(title, note):
    fig = plt.figure(figsize=(12, 6))
    fig.text(.065, .915, "OPTILAB    /    04     •     ROSENBROCK", fontsize=11,
             color=TEAL, weight="bold")
    fig.text(.065, .823, title, fontsize=22, color=INK, weight="bold")
    fig.text(.065, .757, note, fontsize=12, color=INK)
    return fig


def landscape(result):
    fig = canvas("Following a curved valley",
                 r"$f(x,y)=(1-x)^2+100(y-x^2)^2$      /      Start (−1.2, 1)      /      Step size 0.001")
    X, Y = np.meshgrid(np.linspace(-1.65, 1.65, 301), np.linspace(-.55, 2.05, 251))
    Z = rosenbrock((X, Y))
    x, y = result.history.T
    ax = fig.add_axes([.065, .105, .45, .59])
    levels = np.geomspace(.01, 1500, 36)
    ax.contourf(X, Y, Z, levels=levels, cmap=SEA, norm=LogNorm(.01, 1500), extend="min")
    lines = ax.contour(X, Y, Z, levels=[.1, 1, 4, 10, 30, 100, 300, 600],
                       colors="white", linewidths=.7, alpha=.8)
    ax.clabel(lines, levels=[1, 10, 100, 300], fmt="%g", fontsize=9)
    ax.plot(x, y, color="#ff6848", lw=2.3)
    ax.scatter(*START, c="white", s=65, edgecolors=INK, zorder=4)
    ax.scatter(1, 1, marker="*", s=220, color="#ffdf72", edgecolors=INK, zorder=4)
    ax.set(xlabel="x", ylabel="y", aspect="equal")
    ax.set_title("Contours and iterates", color=INK, loc="left", fontsize=12)

    surface = fig.add_axes([.51, .02, .46, .72], projection="3d", computed_zorder=False)
    surface.plot_surface(X, Y, np.log10(1 + Z), cmap=SEA, alpha=.72,
                         rcount=90, ccount=100, linewidth=.15, edgecolor="#ffffff55")
    surface.plot(x, y, np.log10(1 + result.values), color=RED, lw=2, zorder=4)
    surface.set(xlabel="x", ylabel="y", zlabel="log10(1 + f)")
    surface.set_box_aspect((3.3, 2.6, 1.8))
    surface.view_init(34, -62)
    fig.text(.596, .69, "Surface with compressed heights", fontsize=12, color=INK)
    fig.savefig(OUT / "rosenbrock_valley.png", dpi=145)
    plt.close(fig)


def convergence(runs):
    fig = canvas("A small change in step size changes the outcome",
                 "Gradient norm tolerance  1e−6     /     Budget  50,000 updates     /     Logarithmic vertical scales")
    left, right = fig.subplots(1, 2)
    fig.subplots_adjust(left=.08, right=.963, bottom=.19, top=.65, wspace=.22)
    for ax, title in [(left, "Objective value"), (right, "Gradient norm")]:
        ax.set_yscale("log")
        ax.set_title(title, loc="left", color=INK)
        ax.grid(color="#dee7ec")
        ax.spines[:].set_visible(False)
        ax.set(xlabel="Updates", xlim=(0, LIMIT))
        ax.tick_params(colors=INK, length=0, pad=6)
    for alpha, color in zip(RATES, COLORS):
        if alpha not in runs:
            continue
        result = runs[alpha]
        for ax, series in [(left, result.values), (right, result.grad_norms)]:
            ax.plot(series, color=color, lw=1.7, label=str(alpha))
            ax.scatter(result.iterations, series[-1], color=color, s=25, clip_on=False)
    right.axhline(TOL, ls="--", color=INK, lw=1)
    fig.legend(*left.get_legend_handles_labels(), loc="lower center", ncol=6, frameon=False)
    fig.savefig(OUT / "rosenbrock_rates.png", dpi=145)
    plt.close(fig)


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    eigenvalues = np.linalg.eigvalsh(hessian((1, 1)))
    print("Eigenvalues:", eigenvalues, "Local stability threshold:", 2 / eigenvalues[-1])
    runs = compare()
    landscape(runs[.001])
    convergence(runs)
    # Separate follow-up checks, excluded from the equal-budget comparison.
    slow = gradient_descent(rosenbrock, gradient, START, alpha=.0005, tol=TOL, max_iter=100_000)
    print("Extended 0.0005 run:", slow.iterations, slow.converged)
    unstable = runs[.002]
    k = unstable.values.argmin()
    print("Best 0.002 iterate:", k, unstable.values[k], unstable.grad_norms[k])
    tail = unstable.history
    for lag in (1, 2):
        print(f"Final distance at lag {lag}:", np.linalg.norm(tail[-1] - tail[-1-lag]))
