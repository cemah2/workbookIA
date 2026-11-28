#!/usr/bin/env python
"""Draw the figures of the course sheet of chapter 5 (used by Claude).

    python tools/chapters/figures_ch05.py

Writes small PNG files (and one animated GIF with its PNG twin) into chapitres/ch05_courbes/figures/.
Every figure is computed from the examples of the sheet (never copied from the book): the chapter map,
curves that break the regularity rules, local and global extrema with their zones of influence, symmetric
secants of exp, steps along a curve (fixed steps versus gradient descent), the four kinds of critical
points, a map with gradient arrows, gradient descent in the Rosenbrock valley, the computation graph of
Rosenbrock (the sum over paths, A1-47), the saddle animation ``anim_point_selle.gif`` (A1-46) and the two
flashcard images ``anki_*.png``. None of them uses the functions or the numbers of an exercise, and the
animation does not reveal the outcome of 🔮 5.20 (another surface, another start, another learning rate).
Session 80 (wave V2): helpers from ``wb.figures`` (A0-47), deterministic (no seeds needed, no timestamps).
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import LogNorm  # noqa: E402
from matplotlib.ticker import FuncFormatter, ScalarFormatter  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from wb import anim  # noqa: E402
from wb import figures as wbf  # noqa: E402
from wb import plot as wbplot  # noqa: E402
from wb import synth  # noqa: E402

OUT = ROOT / "chapitres" / "ch05_courbes" / "figures"
C = wbplot.CATEGORICAL
INK, MUTED = wbplot.TEXT, wbplot.TEXT_MUTED
DPI = wbf.DPI
french_number = wbf.french_number
fr = wbf.fr


def save(fig, name: str) -> None:
    """``wb.figures.save`` with one difference: the 3-D axes of ``points_critiques.png`` keep their formatters."""
    OUT.mkdir(parents=True, exist_ok=True)
    for ax in fig.axes:  # decimal commas on every numeric linear axis (not on 3-D axes or named ticks)
        if getattr(ax, "name", "") == "3d":
            continue
        for axis in (ax.xaxis, ax.yaxis):
            if (axis.get_scale() == "linear" and axis.get_visible()
                    and isinstance(axis.get_major_formatter(), ScalarFormatter)):
                axis.set_major_formatter(FuncFormatter(french_number))
    fig.savefig(OUT / name, dpi=DPI, bbox_inches="tight")
    plt.close(fig)
    path = OUT / name
    if path.stat().st_size > wbf.QUANTIZE_ABOVE:   # many shades (contour maps, 3-D surfaces): 256 colours suffice
        from PIL import Image

        with Image.open(path) as image:
            image.convert("RGB").quantize(colors=256, method=Image.Quantize.MEDIANCUT).save(path, optimize=True)
    print(f"  {name} ({path.stat().st_size // 1000} ko)")


# ---------------------------------------------------------------------------
def fig_rules() -> None:
    """Four curves that break the book's rules: a jump, a corner, two values, a vertical tangent."""
    fig, axes = plt.subplots(1, 4, figsize=(14, 3.4))
    # (a) a jump
    ax = axes[0]
    x1, x2 = np.linspace(-2, 0.5, 100), np.linspace(0.5, 2, 100)
    ax.plot(x1, 0.4 * x1 + 1, color=C[0], lw=2)
    ax.plot(x2, 0.4 * x2 - 0.3, color=C[0], lw=2)
    ax.plot([0.5], [0.4 * 0.5 + 1], "o", color=C[0], ms=6)
    ax.plot([0.5], [0.4 * 0.5 - 0.3], "o", mfc="white", mec=C[0], ms=6)
    ax.annotate("", xy=(0.5, -0.05), xytext=(0.5, 1.15),
                arrowprops=dict(arrowstyle="->", ls="--", color=wbplot.TEXT_MUTED))
    ax.set_title("(a) un saut : pas continue", fontsize=10, weight="normal")
    # (b) a corner
    ax = axes[1]
    x = np.linspace(-2, 2, 401)
    y = 0.3 * np.sin(2 * x) + np.abs(x - 0.3)
    ax.plot(x, y, color=C[0], lw=2)
    ax.plot([0.3], [0.3 * np.sin(0.6)], "o", mfc="none", mec=C[1], ms=16, mew=1.8)
    ax.set_title("(b) un point anguleux : pas lisse", fontsize=10, weight="normal")
    # (c) two values for one x
    ax = axes[2]
    t = np.linspace(-1.6, 1.6, 300)
    ax.plot(t ** 3 - 2 * t, t, color=C[0], lw=2)
    ax.axvline(0.4, color=C[1], lw=1.2, ls="--")
    xs = 0.4
    roots = [r.real for r in np.roots([1, 0, -2, -xs]) if abs(r.imag) < 1e-9 and -1.6 <= r.real <= 1.6]
    ax.plot([xs] * len(roots), roots, "o", color=C[1], ms=5)
    ax.set_title(f"(c) {len(roots)} valeurs pour un même x : pas univoque", fontsize=10, weight="normal")
    # (d) a vertical tangent inside the curve (not the cube root of quiz Q3)
    ax = axes[3]
    x = np.linspace(-2, 2, 801)
    ax.plot(x, 0.7 * np.cbrt(x - 0.4) + 0.25 * x, color=C[0], lw=2)
    ax.plot([0.4, 0.4], [-0.8, 1.0], color=C[1], lw=1.4, ls="--")
    ax.plot([0.4], [0.1], "o", color=C[1], ms=5)
    ax.set_title("(d) une tangente verticale :\npente infinie", fontsize=10, weight="normal")
    for ax in axes:
        ax.set_xticks([])
        ax.set_yticks([])
        ax.grid(False)
        ax.set_aspect("equal", adjustable="datalim")
    fig.suptitle("Les quatre défauts que le livre interdit : chacun empêche d'avoir, en chaque point, une pente "
                 "bien définie et finie", fontsize=10.5, y=1.03)
    save(fig, "courbes_interdites.png")


def _curve(x):
    return np.sin(x) + 0.55 * np.sin(2.3 * x + 0.4) + 0.06 * x


def fig_extrema() -> None:
    """Local and global extrema of a wavy curve, with the zone of influence of each local minimum."""
    x = np.linspace(0, 12, 4001)
    y = _curve(x)
    inner = np.arange(1, len(x) - 1)
    is_min = inner[(y[inner] < y[inner - 1]) & (y[inner] < y[inner + 1])]
    is_max = inner[(y[inner] > y[inner - 1]) & (y[inner] > y[inner + 1])]
    fig, ax = plt.subplots(figsize=(12, 3.9))
    borders = np.r_[0, is_max, len(x) - 1]        # between two maxima: the points that slide to one minimum
    shades = [C[0], C[2]]
    for k, m in enumerate(is_min):
        left = borders[borders < m].max()
        right = borders[borders > m].min()
        ax.axvspan(x[left], x[right], color=shades[k % 2], alpha=0.10, lw=0)
    ax.plot(x, y, color=wbplot.TEXT, lw=1.8)
    g_max, g_min = int(np.argmax(y)), int(np.argmin(y))
    ax.plot(x[is_max], y[is_max], "o", color=C[1], ms=7, label="maxima locaux")
    ax.plot(x[is_min], y[is_min], "s", color=C[0], ms=7, label="minima locaux")
    ax.plot(x[g_max], y[g_max], "o", mfc="none", mec=C[1], ms=17, mew=2, label="maximum global")
    ax.plot(x[g_min], y[g_min], "s", mfc="none", mec=C[0], ms=17, mew=2, label="minimum global")
    ax.set_xlabel("x")
    ax.set_ylabel("f(x)")
    ax.legend(fontsize=8.5, loc="upper left", bbox_to_anchor=(1.005, 1.0), frameon=False)
    ax.set_title("Extrema locaux et globaux ; chaque bande colorée réunit les départs qui descendent vers le même "
                 "minimum local", fontsize=10.2, weight="normal")
    ax.set_xlim(0, 12)
    save(fig, "extrema.png")


def fig_secants() -> None:
    """Symmetric secants of exp around 0 close in on the tangent; the forward secant lags behind."""
    x = np.linspace(-1.3, 1.3, 300)
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.0))
    ax = axes[0]
    ax.plot(x, np.exp(x), color=wbplot.TEXT, lw=2, label="f(x) = eˣ")
    for colour, h in zip([C[3], C[2], C[0]], [1.0, 0.5, 0.25]):
        slope = (np.exp(h) - np.exp(-h)) / (2 * h)
        ax.plot(x, 1 + slope * x + (np.exp(h) + np.exp(-h)) / 2 - 1, color=colour, lw=1.2,
                label=f"sécante symétrique, h = {fr(h, 2)} : pente {fr(slope, 3)}")
        ax.plot([-h, h], [np.exp(-h), np.exp(h)], "o", color=colour, ms=5)
    ax.plot(x, 1 + x, color=C[1], lw=1.6, ls="--", label="tangente en 0 : pente 1")
    ax.set_ylim(0, 3.8)
    ax.set_xlabel("x")
    ax.legend(fontsize=8, loc="upper left")
    ax.set_title("Deux points glissent vers 0, à égale distance :\nla sécante devient la tangente",
                 fontsize=10, weight="normal")
    ax = axes[1]
    hs = np.array([1.0, 0.5, 0.25, 0.1, 0.05])
    central = (np.exp(hs) - np.exp(-hs)) / (2 * hs)
    forward = (np.exp(hs) - 1) / hs
    ax.plot(hs, forward, "o-", color=C[3], label="pente avant (f(h) − f(0)) / h")
    ax.plot(hs, central, "s-", color=C[0], label="pente centrée (f(h) − f(−h)) / 2h")
    ax.axhline(1, color=C[1], ls="--", lw=1.2, label="dérivée exacte : 1")
    ax.invert_xaxis()
    ax.set_xlabel("h (de plus en plus petit vers la droite)")
    ax.set_ylabel("pente estimée en 0")
    ax.legend(fontsize=8.5)
    ax.set_title("Pour un même h, la pente centrée est\nbien plus proche de la dérivée", fontsize=10,
                 weight="normal")
    save(fig, "secantes.png")


def fig_steps() -> None:
    """Left: fixed steps in the direction of the sign of f' never settle. Right: gradient descent does."""
    def f(x):
        return (x - 2) ** 2 + 1

    def df(x):
        return 2 * (x - 2)

    xs = np.linspace(-0.3, 3.3, 300)
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 3.9), sharey=True)
    fixed = [0.0]
    for _ in range(7):
        fixed.append(fixed[-1] - 0.6 * np.sign(df(fixed[-1])))
    gd = [0.0]
    for _ in range(7):
        gd.append(gd[-1] - 0.2 * df(gd[-1]))
    for ax, pts, title in [(axes[0], fixed, "pas fixe de 0,6 dans le sens qui descend :\nça oscille autour du minimum"),
                           (axes[1], gd, "descente de gradient, η = 0,2 : pas proportionnel\nà la pente, qui "
                                         "rétrécit près du minimum")]:
        ax.plot(xs, f(xs), color=wbplot.TEXT, lw=1.8)
        pts = np.array(pts)
        ax.plot(pts, f(pts), "o", color=C[0], ms=6, zorder=3)
        for a, b in zip(pts[:-1], pts[1:]):
            ax.annotate("", xy=(b, f(b)), xytext=(a, f(a)),
                        arrowprops=dict(arrowstyle="->", color=C[1], lw=1.2, connectionstyle="arc3,rad=0.25"))
        ax.plot([pts[0]], [f(pts[0])], "o", mfc="white", mec=C[0], ms=10, mew=2, zorder=4)
        ax.set_xlabel("x")
        ax.set_title(title, fontsize=10, weight="normal")
    axes[0].set_ylabel("f(x) = (x − 2)² + 1")
    fig.suptitle("Chercher le minimum en suivant la dérivée, depuis x = 0", fontsize=10.5, y=1.03)
    save(fig, "pas_descente.png")


def fig_critical() -> None:
    """The four kinds of points where the gradient vanishes."""
    r, th = np.meshgrid(np.linspace(0, 1.5, 30), np.linspace(0, 2 * np.pi, 61))   # a round grid: no corners
    X, Y = r * np.cos(th), r * np.sin(th)
    surfaces = [
        ("creux : minimum", X ** 2 + Y ** 2, (0, 0, 0)),
        ("sommet : maximum", -(X ** 2 + Y ** 2), (0, 0, 0)),
        ("plateau : plat tout autour,\non ne peut pas conclure", np.sign(X) * np.clip(np.abs(X) - 0.6, 0, None) ** 2,
         (0, 0, 0)),
        ("col : point selle", X ** 2 - Y ** 2, (0, 0, 0)),
    ]
    fig = plt.figure(figsize=(13, 3.5))
    for k, (title, Z, point) in enumerate(surfaces):
        ax = fig.add_subplot(1, 4, k + 1, projection="3d", computed_zorder=False)   # the point stays on top
        ax.plot_surface(X, Y, Z, cmap=wbplot.sequential_cmap().reversed(), linewidth=0, antialiased=True,
                        alpha=0.55, rcount=28, ccount=28)
        ax.scatter([point[0]], [point[1]], [point[2]], color=C[1], s=70, depthshade=False, edgecolor="white",
                   zorder=10)
        ax.set_title(title, fontsize=10, weight="normal")
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_zticks([])
        ax.view_init(elev=28, azim=-55)
    fig.suptitle("Quatre points où le gradient s'annule (point orange) : seule la forme autour du point dit "
                 "lequel", fontsize=10.5, y=1.0)
    save(fig, "points_critiques.png")


def _bump(x, y):
    return x * y * np.exp(-(x ** 2 + y ** 2) / 2)


def _bump_grad(x, y):
    e = np.exp(-(x ** 2 + y ** 2) / 2)
    return y * (1 - x ** 2) * e, x * (1 - y ** 2) * e


def fig_map() -> None:
    """Level lines, gradient arrows and a path of steepest descent on f(x, y) = x y exp(-(x² + y²) / 2)."""
    g = np.linspace(-3, 3, 220)
    X, Y = np.meshgrid(g, g)
    Z = _bump(X, Y)
    fig, ax = plt.subplots(figsize=(7.4, 6.2))
    cs = ax.contourf(X, Y, Z, levels=20, cmap=wbplot.diverging_cmap())
    ax.contour(X, Y, Z, levels=cs.levels, colors="white", linewidths=0.4)
    fig.colorbar(cs, ax=ax, shrink=0.85, label="f(x, y)", format=FuncFormatter(french_number))
    c = np.linspace(-2.6, 2.6, 14)
    Xc, Yc = np.meshgrid(c, c)
    Gx, Gy = _bump_grad(Xc, Yc)
    ax.quiver(Xc, Yc, Gx, Gy, color=wbplot.TEXT, width=0.004, scale=6)
    point = np.array([-0.4, 1.9])
    path = [point]
    for _ in range(400):
        point = point - 0.1 * np.array(_bump_grad(*point))
        path.append(point)
    path = np.array(path)
    ax.plot(path[:, 0], path[:, 1], color=C[1], lw=2.2, label="descente depuis (−0,4 ; 1,9)")
    ax.plot(path[0, 0], path[0, 1], "o", color=C[1], ms=7)
    for (px, py), label in [((1, 1), "max"), ((-1, -1), "max"), ((1, -1), "min"), ((-1, 1), "min"),
                            ((0, 0), "col")]:
        ax.plot(px, py, "k+", ms=10, mew=1.6)
        ax.annotate(label, (px, py), xytext=(6, 6), textcoords="offset points", fontsize=9)
    ax.set_aspect("equal")
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    ax.legend(loc="lower left", fontsize=8.5)
    ax.set_title("f(x, y) = x y e^(−(x² + y²)/2) : les flèches du gradient montent,\nperpendiculaires aux lignes de "
                 "niveau ; la descente va contre elles", fontsize=10, weight="normal")
    save(fig, "carte_gradient.png")


def fig_rosenbrock() -> None:
    """Gradient descent in the narrow, curved valley of Rosenbrock (a = 1, b = 100)."""
    def grad(v):
        return np.array(synth.rosenbrock_grad(v[0], v[1]))

    point = np.array([-0.6, 2.4])
    path = [point]
    for _ in range(3000):
        point = point - 0.001 * grad(point)
        path.append(point)
    path = np.array(path)
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.6))
    ax = axes[0]
    g1, g2 = np.linspace(-2, 2, 260), np.linspace(-1, 3, 260)
    X, Y = np.meshgrid(g1, g2)
    Z = synth.rosenbrock(X, Y) + 1e-3
    ax.contourf(X, Y, Z, levels=np.logspace(-3, 3.6, 22), norm=LogNorm(), cmap=wbplot.sequential_cmap().reversed())
    ax.contour(X, Y, Z, levels=np.logspace(-3, 3.6, 22), colors="white", linewidths=0.35)
    ax.plot(path[:, 0], path[:, 1], color=C[1], lw=1.6)
    ax.plot(path[::200, 0], path[::200, 1], "o", color=C[1], ms=4)
    ax.plot(path[0, 0], path[0, 1], "o", color=C[1], ms=8, mec="white")
    ax.plot(1, 1, "*", color=wbplot.TEXT, ms=14, mec="white")
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    ax.set_title("La vallée de Rosenbrock (lignes de niveau espacées en log) :\nchute rapide vers le fond, "
                 "puis lente marche vers (1, 1) ; un point tous les 200 pas", fontsize=10, weight="normal")
    ax = axes[1]
    values = synth.rosenbrock(path[:, 0], path[:, 1])
    ax.plot(np.arange(len(values)), values, color=C[0])
    ax.set_yscale("log")
    ax.set_xlabel("nombre de pas (η = 0,001)")
    ax.set_ylabel("f (échelle log)")
    ax.set_title("La valeur de f : une chute en quelques pas,\npuis une longue pente douce", fontsize=10,
                 weight="normal")
    save(fig, "rosenbrock.png")


# ---------------------------------------------------------------------------
# Session 80 (wave V2): the chapter map, the computation graph, the saddle animation, the flashcard images
# ---------------------------------------------------------------------------
def fig_chapter_map() -> None:
    """The map of the chapter, before any formula: a slope on a curve (derivative), a gradient on a map,
    a descent step by step (learning rate). Three panels, one idea each, no numbers of an exercise."""
    fig, axes = plt.subplots(1, 3, figsize=(wbf.WIDTHS[2], 3.9), layout="constrained")
    # (1) the derivative: a tangent, its sign says where the curve goes up
    ax = axes[0]
    xs = np.linspace(-2.2, 2.4, 300)
    g = lambda x: 0.25 * x ** 3 - x + 1.6      # noqa: E731
    dg = lambda x: 0.75 * x ** 2 - 1            # noqa: E731
    ax.plot(xs, g(xs), color=INK, lw=2)
    for x0, colour, label, offset, align in [(-1.7, C[1], "f′ > 0 : ça monte", (34, -4), "left"),
                                             (0.3, C[0], "f′ < 0 : ça descend", (-14, -30), "right")]:
        t = np.linspace(x0 - 0.45, x0 + 0.45, 2)
        ax.plot(t, g(x0) + dg(x0) * (t - x0), color=colour, lw=2.4)
        ax.plot([x0], [g(x0)], "o", color=colour, ms=8)
        ax.annotate(label, (x0, g(x0)), xytext=offset, textcoords="offset points", ha=align, fontsize=9,
                    color=colour)
    x_min = 2 / np.sqrt(3)
    ax.plot([x_min - 0.45, x_min + 0.45], [g(x_min)] * 2, color=C[2], lw=2.4)
    ax.plot([x_min], [g(x_min)], "s", color=C[2], ms=8)
    ax.annotate("f′ = 0 : un creux", (x_min, g(x_min)), xytext=(0, -18), textcoords="offset points",
                ha="center", fontsize=9, color=C[2])
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_ylim(-0.6, 3.6)
    ax.set_title("1. une courbe :\nla pente, c'est la dérivée", fontsize=10.5)
    # (2) the gradient: arrows on level lines, perpendicular, longer where lines are close
    ax = axes[1]
    gx, gy = np.meshgrid(np.linspace(-2, 2, 160), np.linspace(-2, 2, 160))
    z = gx ** 2 + 3 * gy ** 2
    ax.contour(gx, gy, z, levels=[0.5, 1.5, 3, 5, 8, 12], colors=[MUTED], linewidths=1)
    px, py = np.meshgrid(np.linspace(-1.5, 1.5, 5), np.linspace(-1.5, 1.5, 5))
    ax.quiver(px, py, 2 * px, 6 * py, color=C[0], angles="xy", scale=95, width=0.006)
    ax.plot([0], [0], "+", color=INK, ms=10, mew=1.6)
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_title("2. une surface : le gradient\npointe vers la plus grande montée", fontsize=10.5)
    # (3) the descent: steps against the gradient on the same bowl, shrinking as the slope flattens
    ax = axes[2]
    ax.contour(gx, gy, z, levels=[0.5, 1.5, 3, 5, 8, 12], colors=[MUTED], linewidths=1)
    point = np.array([-1.7, 1.3])
    path = [point]
    for _ in range(12):
        point = point - 0.12 * np.array([2 * point[0], 6 * point[1]])
        path.append(point)
    path = np.array(path)
    ax.plot(path[:, 0], path[:, 1], "-", color=C[1], lw=1.4, alpha=0.6)
    ax.plot(path[:, 0], path[:, 1], "o", color=C[1], ms=5)
    ax.plot([path[0, 0]], [path[0, 1]], "o", mfc="white", mec=C[1], ms=10, mew=2)
    ax.plot([0], [0], "+", color=INK, ms=10, mew=1.6)
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_title("3. descendre : un pas contre\nle gradient, de longueur η × pente", fontsize=10.5)
    fig.suptitle("La carte du chapitre : de la pente d'une courbe à la descente d'une surface", fontsize=11.5)
    save(fig, "carte_chapitre.png")


def fig_rosenbrock_graph() -> None:
    """The computation graph of Rosenbrock, drawn like the « sum over paths » of 0B: the local derivatives on the
    edges, the backward pass in orange and green, the two paths from x to f added at the end (A1-47). Point (2, 3)."""
    fig, ax = plt.subplots(figsize=(wbf.WIDTHS[2], 6.2))
    ax.axis("off")
    ax.set_aspect("equal")
    nodes = {"x": (0.8, 1.2), "y": (0.8, 3.6), "u": (3.3, 0.3), "v": (3.3, 2.1), "p": (5.8, 0.3), "w": (5.8, 3.0),
             "q": (8.3, 3.0), "f": (10.8, 1.6)}
    labels = {"x": "x = 2", "y": "y = 3", "u": "u = a − x\n= −1", "v": "v = x²\n= 4", "w": "w = y − v\n= −1",
              "p": "p = u²\n= 1", "q": "q = w²\n= 1", "f": "f = p + b·q\n= 101"}
    for name, (nx, ny) in nodes.items():
        ax.add_patch(plt.Circle((nx, ny), 0.55, facecolor=wbplot.SURFACE, edgecolor=C[0], lw=2))
        ax.text(nx, ny, labels[name], ha="center", va="center", fontsize=9.5)
    bbox = dict(boxstyle="round,pad=0.15", facecolor="white", edgecolor="none", alpha=0.9)
    edges = [("x", "u", "∂u/∂x = −1", (0.0, -0.3)), ("x", "v", "∂v/∂x = 2x = 4", (-0.1, 0.32)),
             ("y", "w", "∂w/∂y = 1", (0.0, 0.3)), ("v", "w", "∂w/∂v = −1", (0.1, -0.32)),
             ("u", "p", "∂p/∂u = 2u = −2", (0.0, -0.4)), ("w", "q", "∂q/∂w = 2w = −2", (0.0, 0.4)),
             ("p", "f", "∂f/∂p = 1", (0.0, -0.4)), ("q", "f", "∂f/∂q = b = 100", (0.1, 0.4))]
    for src, dst, label, (dx, dy) in edges:
        (x0, y0), (x1, y1) = nodes[src], nodes[dst]
        d = np.array([x1 - x0, y1 - y0])
        d = d / np.linalg.norm(d) * 0.6
        ax.annotate("", xy=(x1 - d[0], y1 - d[1]), xytext=(x0 + d[0], y0 + d[1]),
                    arrowprops=dict(arrowstyle="->", color=MUTED, lw=1.6))
        ax.text((x0 + x1) / 2 + dx, (y0 + y1) / 2 + dy, label, color=INK, ha="center", va="center", fontsize=9,
                bbox=bbox)
    # the backward pass: the two paths from f back to x, in orange (ROLE["backward"]) and green
    for path, colour, shift in [(["f", "p", "u", "x"], C[1], 0.13), (["f", "q", "w", "v", "x"], C[2], 0.13)]:
        for src, dst in zip(path[:-1], path[1:]):
            (x0, y0), (x1, y1) = nodes[src], nodes[dst]
            d = np.array([x1 - x0, y1 - y0])
            n = np.array([-d[1], d[0]]) / np.linalg.norm(d) * shift
            d = d / np.linalg.norm(d) * 0.65
            ax.annotate("", xy=(x1 - d[0] + n[0], y1 - d[1] + n[1]), xytext=(x0 + d[0] + n[0], y0 + d[1] + n[1]),
                        arrowprops=dict(arrowstyle="-|>", color=colour, lw=2.2, alpha=0.9))
    ax.text(5.8, -1.0, "chemin orange : 1 × (−2) × (−1) = 2        chemin vert : 100 × (−2) × (−1) × 4 = 800",
            ha="center", fontsize=10.5)
    ax.text(5.8, -1.65, "∂f/∂x = 2 + 800 = 802 : un terme par chemin, le produit des dérivées le long du chemin ;"
                        "   ∂f/∂y = 100 × (−2) × 1 = −200", ha="center", fontsize=10.5, color=INK)
    ax.set_xlim(-0.1, 11.7)
    ax.set_ylim(-2.0, 4.4)
    ax.set_title("f(x, y) = (a − x)² + b (y − x²)² en (2, 3), a = 1, b = 100 :\nla passe avant (gris) calcule f, "
                 "la passe arrière (couleur) remonte les dérivées de f vers x et y", fontsize=10.5)
    save(fig, "graphe_rosenbrock.png")


def anim_saddle() -> anim.GifInfo:
    """A ball dropped a little off the ridge of the saddle x² − y² (lr = 0.1, start (1.5 ; 0.02)): x shrinks by
    0.8 per step (the saddle attracts), y grows by 1.2 per step (it repels), the ball seems to settle then
    slides away. Right panel: |x| and |y| step by step in log scale (A1-46). Not the surface, start or η of 🔮 5.20."""
    lr, start, n_steps = 0.1, np.array([1.5, 0.02]), 24
    path = [start]
    for _ in range(n_steps):
        p = path[-1]
        path.append(p - lr * np.array([2 * p[0], -2 * p[1]]))
    path = np.array(path)
    gx, gy = np.meshgrid(np.linspace(-2, 2, 161), np.linspace(-2, 2, 161))
    z = gx ** 2 - gy ** 2
    shown = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 16, 18, 20, 22, 24]

    def setup(fig):
        axes = fig.subplots(1, 2, width_ratios=[1.15, 1])
        fig.suptitle("Point selle de x² − y² : la descente est attirée le long de x, puis repoussée le long de y",
                     fontsize=10.5)
        return axes

    def draw(axes, t):
        a_map, a_log = axes
        k = shown[t]
        pts = path[:k + 1]
        a_map.contour(gx, gy, z, levels=[-3, -2, -1, -0.5, -0.2, 0, 0.2, 0.5, 1, 2, 3], colors=[MUTED],
                      linewidths=0.8, alpha=0.8)
        a_map.plot([-2, 2], [0, 0], color=MUTED, lw=0.6, ls=":")
        a_map.plot([0], [0], "+", color=INK, ms=11, mew=1.8)
        a_map.text(-1.9, -0.55, "+ : le point selle\n(gradient nul)", fontsize=8.5, color=INK)
        a_map.plot(pts[:, 0], pts[:, 1], "-", color=C[1], lw=1.3, alpha=0.5)
        a_map.plot(pts[:, 0], pts[:, 1], "o", color=C[1], ms=4, alpha=0.75)
        a_map.plot([pts[-1, 0]], [pts[-1, 1]], "o", color=C[1], ms=10)
        a_map.plot([pts[0, 0]], [pts[0, 1]], "o", mfc="white", mec=C[1], ms=9, mew=1.8)
        a_map.set_xlim(-2, 2)
        a_map.set_ylim(-2, 2)
        a_map.set_aspect("equal")
        a_map.set_xlabel("x (la surface monte : x² attire vers 0)")
        a_map.set_ylabel("y (la surface descend : −y² repousse)")
        a_map.set_title(f"pas {k:2d} : x = {fr(pts[-1, 0], 3):>7}   y = {fr(pts[-1, 1], 3):>7}", fontsize=9.5,
                        family="monospace")
        steps = np.arange(k + 1)
        a_log.semilogy(steps, np.abs(pts[:, 0]), "o-", color=C[0], ms=3.5, lw=1.3, label="|x| : × 0,8 par pas")
        a_log.semilogy(steps, np.abs(pts[:, 1]), "s-", color=C[1], ms=3.5, lw=1.3, label="|y| : × 1,2 par pas")
        a_log.set_xlim(0, n_steps)
        a_log.set_ylim(1e-3, 10)
        a_log.set_xlabel("pas (η = 0,1)")
        a_log.set_ylabel("distance à la crête (échelle log)")
        a_log.legend(loc="lower left", fontsize=8.5)
        if k >= 18:
            a_log.set_title("x ≈ 0 mais y dévale : pas un minimum", fontsize=9.5, color=C[1])
        elif k >= 8:
            a_log.set_title("x s'écrase : on croit converger", fontsize=9.5, color=C[0])
        else:
            a_log.set_title("les deux coordonnées, pas à pas", fontsize=9.5)

    return anim.gif(OUT / "anim_point_selle.gif", draw, frames=len(shown), fps=4, hold_last=2.0, size=(720, 340),
                    setup=setup)


def fig_anki() -> None:
    """The two flashcard images: a curve with three marked points (sign of the derivative at each?), and a
    contour map with a point and four candidate arrows (which one is the gradient?)."""
    xs = np.linspace(-2.2, 2.4, 300)
    g = lambda x: 0.25 * x ** 3 - x + 1.6      # noqa: E731
    fig, ax = plt.subplots(figsize=(5, 2.6))
    ax.plot(xs, g(xs), color=INK, lw=2)
    for x0, letter in [(-1.6, "A"), (0.2, "B"), (2 / np.sqrt(3), "C")]:
        ax.plot([x0], [g(x0)], "o", color=C[1], ms=8)
        ax.annotate(letter, (x0, g(x0)), xytext=(0, 10), textcoords="offset points", ha="center", fontsize=12,
                    fontweight="bold", color=C[1])
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_ylim(-0.4, 3.4)
    save(fig, "anki_signe_derivee.png")
    gx, gy = np.meshgrid(np.linspace(-2, 2, 160), np.linspace(-2, 2, 160))
    fig, ax = plt.subplots(figsize=(4.2, 4.0))
    cs = ax.contour(gx, gy, gx ** 2 + 3 * gy ** 2, levels=[0.5, 1.5, 3, 5, 8, 12], colors=[MUTED], linewidths=1)
    ax.clabel(cs, fontsize=7.5, fmt=lambda v: fr(v, 1))
    p = np.array([1.2, 0.8])
    ax.plot([p[0]], [p[1]], "o", color=INK, ms=7)
    grad = np.array([2 * p[0], 6 * p[1]])
    unit = grad / np.linalg.norm(grad)
    perp = np.array([-unit[1], unit[0]])
    for vec, letter in [(unit, "A"), (-unit, "B"), (perp, "C"), (-perp, "D")]:
        tip = p + 0.75 * vec
        ax.annotate("", xy=tip, xytext=p, arrowprops=dict(arrowstyle="->", color=C[1], lw=2))
        ax.text(*(p + 0.95 * vec), letter, ha="center", va="center", fontsize=12, fontweight="bold", color=C[1])
    ax.set_aspect("equal")
    ax.set_xlim(-2, 2)
    ax.set_ylim(-2, 2)
    ax.set_xticks([])
    ax.set_yticks([])
    save(fig, "anki_fleche_gradient.png")


def main() -> int:
    wbplot.set_style()
    print(f"Figures -> {OUT.relative_to(ROOT)}")
    fig_chapter_map()
    fig_rules()
    fig_extrema()
    fig_secants()
    fig_steps()
    fig_critical()
    fig_map()
    fig_rosenbrock()
    fig_rosenbrock_graph()
    anim_saddle()
    fig_anki()
    return 0


if __name__ == "__main__":
    sys.exit(main())
