"""Lesson 03: visualize the same gradient descent run in 2D, 3D and time."""

from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # Also works without a desktop display.
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter
from matplotlib.colors import LinearSegmentedColormap
import numpy as np

from gradient_descent import gradient_descent

ASSETS = Path(__file__).parent / "assets"
INK, MUTED, CORAL = "#102b46", "#486480", "#f45231"
SEA = LinearSegmentedColormap.from_list(
    "sea", ["#103356", "#126991", "#1ba49e", "#84d8bd", "#e4f6d7"]
)


def quadratic(point):
    x, y = point
    return x**2 + 4 * y**2


def gradient(point):
    x, y = point
    return np.array([2 * x, 8 * y])


def experiment():
    return gradient_descent(quadratic, gradient, [5, 3], alpha=0.2)


def grid(n=241):
    x = np.linspace(-6, 6, n)
    y = np.linspace(-4, 4, n)
    X, Y = np.meshgrid(x, y)
    return X, Y, quadratic((X, Y))


def heading(fig, title):
    fig.text(.065, .91, "OPTILAB    /    03     •     GRADIENT DESCENT", color="#12786f",
             weight="bold", fontsize=11)
    fig.text(.065, .815, title, color=INK, fontsize=22, weight="bold")
    fig.text(.94, .91, r"$f(x,y)=x^2+4y^2$     /     $\alpha=0.2$",
             ha="right", color=INK, fontsize=12)


def draw_2d(result):
    fig = plt.figure(figsize=(11, 5.5), dpi=100)
    heading(fig, "A zigzag path with a steady drop in loss")
    ax = fig.add_axes([.065, .13, .48, .64])
    X, Y, Z = grid()
    ax.contourf(X, Y, Z, levels=np.linspace(0, 100, 51), cmap=SEA)
    lines = ax.contour(X, Y, Z, levels=[1, 4, 9, 16, 25, 36, 49, 64, 81],
                       colors="white", linewidths=.85, alpha=.68)
    ax.clabel(lines, levels=[4, 16, 36], fontsize=9, fmt="%d")
    ax.set(aspect="equal", xlabel="x", ylabel="y")
    ax.plot(0, 0, "*", ms=14, color="#ffe68c", mec=INK, mew=.5, label="Minimum", zorder=4)
    path, = ax.plot([], [], "o-", color=CORAL, lw=2.5, ms=5, mec="white")
    current, = ax.plot([], [], "o", mfc="none", mec="white", mew=1.6, ms=16)
    ax.legend(loc="lower left", framealpha=.95, fontsize=9)

    loss = fig.add_axes([.635, .21, .30, .45])
    loss.set_yscale("log")
    loss.set(xlim=(-1, result.iterations + 1), ylim=(result.values[-1] / 3, 200),
             xlabel="Iteration k", ylabel="Objective f  (log scale)")
    loss.grid(color="#dce7ed")
    loss.set_axisbelow(True)
    curve, = loss.plot([], [], color="#107e80", lw=2.5)
    dot, = loss.plot([], [], "o", color=CORAL, ms=9)
    status = fig.text(.635, .715, "", color=INK, fontsize=13, weight="bold")
    for panel in (ax, loss):
        panel.spines[:].set_visible(False)
        panel.tick_params(colors=MUTED, length=0, pad=6)

    def update(k):
        # Include row k. Row zero is the initial point.
        points = result.history[:k + 1]
        path.set_data(points[:, 0], points[:, 1])
        current.set_data([points[-1, 0]], [points[-1, 1]])
        curve.set_data(range(k + 1), result.values[:k + 1])
        dot.set_data([k], [result.values[k]])
        status.set_text(f"Step {k:02d} / {result.iterations}      f = {result.values[k]:.4g}")
        return path, current, curve, dot, status

    return fig, update


def draw_3d(result):
    fig = plt.figure(figsize=(10, 7))
    heading(fig, "The same steps on the quadratic surface")
    ax = fig.add_axes([.02, -.025, .96, .87], projection="3d", computed_zorder=False)
    X, Y, Z = grid(61)
    ax.plot_surface(X, Y, Z, cmap=SEA, rstride=1, cstride=1,
                    alpha=.68, edgecolor="#ffffff55", linewidth=.32, zorder=1)
    ax.contour(X, Y, Z, levels=10, zdir="z", offset=-25, cmap=SEA, zorder=0)
    x, y = result.history.T
    ax.plot(x, y, result.values, "o-", color=CORAL, lw=2.6, ms=5,
            markeredgecolor="white", zorder=4)
    ax.scatter([0], [0], [0], marker="*", s=180, color="#ffe68c", edgecolors=INK, zorder=5)
    ax.set(xlabel="x", ylabel="y", zlabel="f(x, y)", zlim=(-25, 100))
    ax.set_box_aspect((12, 8, 7))
    ax.view_init(elev=34, azim=-63)
    return fig


def main():
    ASSETS.mkdir(exist_ok=True)
    result = experiment()
    fig, update = draw_2d(result)
    update(result.iterations)
    fig.savefig(ASSETS / "contours.png", dpi=160)
    # Slow down the first few large moves and pause at the end.
    frames = []
    for k in range(result.iterations + 1):
        frames.extend([k] * (5 if k < 6 else 1))
    frames.extend([result.iterations] * 14)
    animation = FuncAnimation(fig, update, frames=frames, repeat=True)
    animation.save(ASSETS / "descent.gif", writer=PillowWriter(fps=8))
    plt.close(fig)
    surface = draw_3d(result)
    surface.savefig(ASSETS / "surface.png", dpi=150)
    plt.close(surface)
    print(f"Saved {result.iterations + 1} iterates in {ASSETS}")


if __name__ == "__main__":
    main()
