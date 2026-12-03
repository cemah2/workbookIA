#!/usr/bin/env python
"""Draw the figures of the course sheet of chapter 0B (used by Claude).

    python tools/chapters/figures_ch00b.py

Writes small PNG files into chapitres/ch00b_maths/figures/. Every figure is
computed (never copied from the book) and uses the workbook style.

Session 80 (V2, A1-16/18/21): three animations written with ``wb.anim`` (deterministic, with their PNG twins):
``anim_produit_matriciel.gif`` (a row of A × a column of B → one cell of AB, four cells, then the formula),
``anim_somme_chemins.gif`` (a « dx » ball that splits, is multiplied along each edge and whose two copies
add up in z : 8 + 3 = 11) and ``anim_secante_tangente.gif`` (the secant of x² at a = 1 turns into the tangent
as h → 0). Two Anki images (``anki_gradient.png``, ``anki_chemins.png``) for the « image » flashcards.
None of them uses the numbers of an exercise of the chapter.
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from wb import anim  # noqa: E402
from wb import figures as wbf  # noqa: E402
from wb import plot as wbplot  # noqa: E402

OUT = ROOT / "chapitres" / "ch00b_maths" / "figures"
C = wbplot.CATEGORICAL
INK, MUTED = wbplot.TEXT, wbplot.TEXT_MUTED
save = wbf.saver(OUT)
fr = wbf.fr


def axes_through_origin(ax) -> None:
    ax.axhline(0, color=wbplot.TEXT_MUTED, lw=0.8)
    ax.axvline(0, color=wbplot.TEXT_MUTED, lw=0.8)


def fig_functions() -> None:
    x = np.linspace(-4, 4, 400)
    xp = np.linspace(0.02, 4, 300)
    panels = [
        ("affine : 2x − 1", x, 2 * x - 1),
        ("parabole : x² − 2x − 3", x, x ** 2 - 2 * x - 3),
        ("exponentielle : eˣ", x, np.exp(x)),
        ("logarithme : ln x", xp, np.log(xp)),
        ("sigmoïde : σ(x)", x, 1 / (1 + np.exp(-x))),
        ("tanh(x)", x, np.tanh(x)),
        ("cos(x)", np.linspace(-2 * np.pi, 2 * np.pi, 400), np.cos(np.linspace(-2 * np.pi, 2 * np.pi, 400))),
        ("valeur absolue : |x|", x, np.abs(x)),
    ]
    fig, axes = plt.subplots(2, 4, figsize=(12, 5.2))
    for ax, (title, xs, ys) in zip(axes.ravel(), panels):
        ax.plot(xs, ys, color=C[0], lw=2)
        axes_through_origin(ax)
        ax.set_title(title, fontsize=10.5)
        if "exponentielle" in title:
            ax.set_ylim(-1, 20)
        if "sigmoïde" in title:
            ax.axhline(1, color=C[1], lw=0.8, ls="--")
        if "tanh" in title:
            ax.axhline(1, color=C[1], lw=0.8, ls="--")
            ax.axhline(-1, color=C[1], lw=0.8, ls="--")
    fig.suptitle("Les fonctions usuelles du machine learning", fontsize=12)
    fig.tight_layout()
    save(fig, "fonctions_usuelles.png")


def fig_geometric() -> None:
    k = np.arange(0, 61)
    fig, ax = plt.subplots(figsize=(6.4, 3.6))
    for q, color in zip([0.5, 0.9, 0.99, 1.05], C):
        ax.plot(k, q ** k, marker="o", ms=2.5, lw=1.4, color=color, label=f"q = {q}".replace(".", ","))
    ax.set_yscale("log")
    ax.set_xlabel("k")
    ax.set_ylabel("qᵏ (échelle log)")
    ax.set_title("Suites géométriques : qᵏ fond si |q| < 1, explose si |q| > 1")
    ax.legend()
    fig.tight_layout()
    save(fig, "suites_geometriques.png")


def fig_exp_log() -> None:
    x = np.linspace(-3, 3.5, 300)
    xp = np.linspace(0.05, 10, 400)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    ax = axes[0]
    ax.plot(x, np.exp(x), color=C[0], lw=2, label="eˣ")
    ax.plot(xp, np.log(xp), color=C[1], lw=2, label="ln x")
    ax.plot(x, x, color=wbplot.TEXT_MUTED, lw=1, ls="--", label="y = x")
    axes_through_origin(ax)
    ax.set_xlim(-3, 6)
    ax.set_ylim(-3, 6)
    ax.set_aspect("equal")
    ax.set_title("eˣ et ln x : symétriques par rapport à y = x")
    ax.legend(loc="upper left")
    ax = axes[1]
    for base, fn, color in [("log₂ x", np.log2, C[0]), ("ln x", np.log, C[1]), ("log₁₀ x", np.log10, C[2])]:
        ax.plot(xp, fn(xp), lw=2, color=color, label=base)
    axes_through_origin(ax)
    ax.scatter([1, 2, np.e, 10], [0, 1, 1, 1], color=wbplot.TEXT, zorder=3, s=14)
    ax.set_title("Trois bases : même allure, toutes nulles en x = 1")
    ax.set_xlabel("x")
    ax.legend()
    fig.tight_layout()
    save(fig, "exp_log.png")


def fig_moving_average() -> None:
    rng = np.random.default_rng(7)
    t = np.arange(60)
    signal = 10 + 3 * np.sin(t / 8)
    x = signal + rng.normal(0, 1.2, size=t.size)
    fig, ax = plt.subplots(figsize=(7, 3.4))
    ax.plot(t, x, color=wbplot.TEXT_MUTED, lw=1, marker="o", ms=2.5, label="série bruitée")
    for k, color in [(3, C[0]), (9, C[1])]:
        m = np.convolve(x, np.ones(k) / k, mode="valid")
        ax.plot(t[k - 1:], m, color=color, lw=2, label=f"moyenne mobile d'ordre {k}")
    ax.set_xlabel("t")
    ax.set_title("Une moyenne mobile lisse la série, d'autant plus que k est grand")
    ax.legend()
    fig.tight_layout()
    save(fig, "moyenne_mobile.png")


def fig_cosine() -> None:
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    ax = axes[0]
    theta = np.linspace(0, 2 * np.pi, 300)
    ax.plot(np.cos(theta), np.sin(theta), color=wbplot.TEXT_MUTED, lw=1)
    a = np.pi / 3
    ax.plot([0, np.cos(a)], [0, np.sin(a)], color=C[0], lw=2, label="θ = π/3")
    ax.plot([np.cos(a), np.cos(a)], [0, np.sin(a)], color=C[0], lw=1, ls="--")
    ax.plot([0, np.cos(a)], [0, 0], color=C[1], lw=3, label="cos θ = 0,5")
    arc = np.linspace(0, a, 40)
    ax.plot(0.22 * np.cos(arc), 0.22 * np.sin(arc), color=wbplot.TEXT, lw=1)
    ax.text(0.27, 0.1, "θ", fontsize=12)
    axes_through_origin(ax)
    ax.set_aspect("equal")
    ax.set_xlim(-1.2, 1.2)
    ax.set_ylim(-1.2, 1.2)
    ax.set_title("Le cosinus : abscisse du point du cercle")
    ax.legend(loc="lower left")
    ax = axes[1]
    T = 100
    t = np.linspace(0, T, 200)
    lr = 0.5 * (1 + np.cos(np.pi * t / T))
    ax.plot(t, lr, color=C[0], lw=2)
    ax.scatter([0, T / 2, T], [1, 0.5, 0], color=C[1], zorder=3)
    ax.set_xlabel("étape t (sur T = 100)")
    ax.set_ylabel("facteur")
    ax.set_title("Planning en cosinus : ½ (1 + cos(πt / T))")
    fig.tight_layout()
    save(fig, "cosinus.png")


def label_beside(ax, start, vec, text, color, side=1.0, gap=0.3) -> None:
    """Write a vector's name beside the middle of its arrow (side = +1 left of it, -1 right of it)."""
    normal = np.array([-vec[1], vec[0]]) / np.linalg.norm(vec) * gap * side
    mid = np.asarray(start, dtype=float) + 0.5 * np.asarray(vec, dtype=float)
    ax.text(mid[0] + normal[0], mid[1] + normal[1], text, color=color, fontsize=13, ha="center", va="center")


def fig_vectors() -> None:
    fig, ax = plt.subplots(figsize=(5.6, 4.4))
    a, b = np.array([3.0, 1.0]), np.array([1.0, 2.0])
    for vec, color, start, dashed in [(a, C[0], (0, 0), False), (b, C[1], (0, 0), False),
                                      (b, C[1], tuple(a), True), (a + b, C[2], (0, 0), False)]:
        ax.annotate("", xy=(start[0] + vec[0], start[1] + vec[1]), xytext=start,
                    arrowprops=dict(arrowstyle="->", color=color, lw=2, ls="--" if dashed else "-"))
    label_beside(ax, (0, 0), a, r"$\mathbf{a}$", C[0], side=-1)
    label_beside(ax, (0, 0), b, r"$\mathbf{b}$", C[1], side=1)
    label_beside(ax, a, b, r"$\mathbf{b}$", C[1], side=-1)
    label_beside(ax, (0, 0), a + b, r"$\mathbf{a} + \mathbf{b}$", C[2], side=1, gap=0.45)
    ax.set_xlim(-0.5, 4.8)
    ax.set_ylim(-0.5, 3.8)
    ax.set_aspect("equal")
    ax.grid(True)
    ax.set_title("Somme de deux vecteurs : les flèches bout à bout")
    fig.tight_layout()
    save(fig, "vecteurs.png")


def fig_dot_product() -> None:
    fig, ax = plt.subplots(figsize=(5.6, 4.4))
    a, b = np.array([3.0, 1.0]), np.array([1.0, 2.0])
    for vec, color, text, side in [(a, C[0], r"$\mathbf{a}$", -1), (b, C[1], r"$\mathbf{b}$", 1)]:
        ax.annotate("", xy=vec, xytext=(0, 0), arrowprops=dict(arrowstyle="->", color=color, lw=2))
        label_beside(ax, (0, 0), vec, text, color, side=side)
    ang_a, ang_b = np.arctan2(a[1], a[0]), np.arctan2(b[1], b[0])
    arc = np.linspace(ang_a, ang_b, 50)
    ax.plot(0.9 * np.cos(arc), 0.9 * np.sin(arc), color=wbplot.TEXT_MUTED)
    mid = (ang_a + ang_b) / 2
    ax.text(1.15 * np.cos(mid), 1.15 * np.sin(mid), "θ", fontsize=13, ha="center", va="center")
    ax.set_title(r"$\mathbf{a} \cdot \mathbf{b} = 5 = \|\mathbf{a}\|\,\|\mathbf{b}\| \cos\theta$, soit θ = 45°")
    ax.set_xlim(-0.5, 3.8)
    ax.set_ylim(-0.5, 2.8)
    ax.set_aspect("equal")
    ax.grid(True)
    fig.tight_layout()
    save(fig, "produit_scalaire.png")


def fig_matmul() -> None:
    fig, ax = plt.subplots(figsize=(8.5, 3.4))
    ax.axis("off")

    def block(x, y, w, h, label, color, sub=""):
        ax.add_patch(plt.Rectangle((x, y), w, h, facecolor=color, alpha=0.25, edgecolor=color, lw=2))
        ax.text(x + w / 2, y + h / 2, label, ha="center", va="center", fontsize=14)
        if sub:
            ax.text(x + w / 2, y - 0.35, sub, ha="center", va="top", fontsize=11, color=wbplot.TEXT_MUTED)

    block(0, 0.5, 1.6, 2.4, "A", C[0], "(m, n) = (4, 3)")
    ax.text(1.95, 1.7, "×", fontsize=20, ha="center", va="center")
    block(2.7, 1.1, 2.4, 1.8, "B", C[1], "(n, p) = (3, 5)")
    ax.text(5.55, 1.7, "=", fontsize=20, ha="center", va="center")
    block(6.0, 0.5, 2.4, 2.4, "AB", C[2], "(m, p) = (4, 5)")
    ax.text(0.8, 3.0, "n = 3 colonnes", ha="center", fontsize=10, color=wbplot.BAD)
    ax.text(2.5, 2.0, "n = 3 lignes", rotation=90, ha="center", va="center", fontsize=10, color=wbplot.BAD)
    ax.text(4.3, 3.55, "colonnes de A = lignes de B", ha="center", fontsize=10.5, color=wbplot.BAD)
    ax.set_xlim(-0.3, 8.7)
    ax.set_ylim(-0.6, 3.9)
    ax.set_title("Produit matriciel : (m, n) × (n, p) → (m, p)")
    save(fig, "produit_matriciel.png")


def fig_tangent() -> None:
    f = lambda x: x ** 2  # noqa: E731
    a = 1.0
    x = np.linspace(-0.5, 3.2, 300)
    fig, ax = plt.subplots(figsize=(6.4, 4))
    ax.plot(x, f(x), color=wbplot.TEXT, lw=2, label="f(x) = x²")
    for h, color in [(2.0, C[1]), (1.0, C[3]), (0.3, C[4])]:
        slope = (f(a + h) - f(a)) / h
        label = f"sécante, h = {h:g} : pente {slope:.1f}".replace(".", ",")
        ax.plot(x, f(a) + slope * (x - a), color=color, lw=1.2, ls="--", label=label)
        ax.scatter([a + h], [f(a + h)], color=color, zorder=3, s=18)
    ax.plot(x, f(a) + 2 * (x - a), color=C[0], lw=2, label="tangente en a = 1 : pente f′(1) = 2")
    ax.scatter([a], [f(a)], color=C[0], zorder=4)
    ax.set_ylim(-1, 9)
    ax.set_title("Quand h → 0, la sécante devient la tangente")
    ax.legend(fontsize=8.5, loc="upper left")
    fig.tight_layout()
    save(fig, "tangente.png")


def fig_extremum() -> None:
    x = np.linspace(-2.2, 3.2, 400)
    f = x ** 3 / 3 - x ** 2 / 2 - 2 * x + 1
    df = x ** 2 - x - 2
    fig, axes = plt.subplots(2, 1, figsize=(6.4, 5.2), sharex=True)
    axes[0].plot(x, f, color=C[0], lw=2)
    axes[0].set_title("f(x) = x³/3 − x²/2 − 2x + 1")
    axes[1].plot(x, df, color=C[1], lw=2)
    axes[1].set_title("f′(x) = x² − x − 2 = (x + 1)(x − 2)")
    for ax in axes:
        ax.axhline(0, color=wbplot.TEXT_MUTED, lw=0.8)
        for x0 in (-1, 2):
            ax.axvline(x0, color=wbplot.TEXT_MUTED, lw=0.8, ls="--")
    axes[0].scatter([-1, 2], [(-1) ** 3 / 3 - 0.5 + 2 + 1, 8 / 3 - 2 - 4 + 1], color=C[3], zorder=3)
    axes[0].annotate("maximum local", xy=(-1, 2.17), xytext=(-0.55, 1.2), fontsize=9,
                     arrowprops=dict(arrowstyle="->", color=wbplot.TEXT_MUTED))
    axes[0].annotate("minimum local", xy=(2, -2.33), xytext=(0.6, -1.9), fontsize=9,
                     arrowprops=dict(arrowstyle="->", color=wbplot.TEXT_MUTED))
    axes[1].text(-2.15, -1.5, "f′ > 0 : f monte", fontsize=9)
    axes[1].text(-0.35, 1.2, "f′ < 0 : f descend", fontsize=9)
    axes[1].text(2.05, -1.5, "f′ > 0 : f monte", fontsize=9)
    axes[1].set_xlabel("x")
    fig.tight_layout()
    save(fig, "variations.png")


def fig_contour() -> None:
    from matplotlib.lines import Line2D

    f = lambda x, y: x ** 2 + 4 * y ** 2  # noqa: E731
    xs, ys = np.meshgrid(np.linspace(-3, 3, 200), np.linspace(-2, 2, 200))
    fig, ax = plt.subplots(figsize=(7, 5.2))
    cs = ax.contour(xs, ys, f(xs, ys), levels=[4, 8, 12, 16], colors=wbplot.SEQUENTIAL[3:7])
    ax.clabel(cs, fontsize=8.5)
    gx, gy = np.meshgrid(np.linspace(-2.5, 2.5, 9), np.linspace(-1.6, 1.6, 7))
    ax.quiver(gx, gy, 2 * gx, 8 * gy, color=wbplot.TEXT_MUTED, alpha=0.6, angles="xy", scale=80, width=0.003)
    p = np.array([2.0, 1.0])
    grad = np.array([4.0, 8.0])
    q = p - 0.1 * grad
    ax.scatter(*p, color=C[1], zorder=3)
    ax.annotate("", xy=p + 0.12 * grad, xytext=p, arrowprops=dict(arrowstyle="->", color=C[1], lw=2.2))
    ax.annotate("", xy=q, xytext=p, arrowprops=dict(arrowstyle="->", color=C[2], lw=2.2))
    handles = [Line2D([], [], color=C[1], lw=2.2, label="∇f(2, 1) = (4, 8), flèche réduite"),
               Line2D([], [], color=C[2], lw=2.2, label="un pas de descente (η = 0,1) : de (2, 1) à (1,6 ; 0,2)"),
               Line2D([], [], color=wbplot.TEXT_MUTED, lw=1, label="le gradient en chaque point (réduit)")]
    ax.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, -0.13), ncol=1, fontsize=9, frameon=False)
    ax.set_aspect("equal")
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    ax.set_ylim(-2, 2.3)
    ax.set_title("f(x, y) = x² + 4y² : lignes de niveau 4, 8, 12, 16 et gradient")
    fig.tight_layout()
    save(fig, "lignes_de_niveau.png")


def fig_chain_graph() -> None:
    fig, ax = plt.subplots(figsize=(7.6, 3.6))
    ax.axis("off")
    nodes = {"x": (0.5, 1.5), "u": (3, 2.6), "v": (3, 0.4), "z": (5.5, 1.5)}
    for name, (x, y) in nodes.items():
        ax.add_patch(plt.Circle((x, y), 0.38, facecolor=wbplot.SURFACE, edgecolor=C[0], lw=2))
        ax.text(x, y, name, ha="center", va="center", fontsize=15)
    edges = [("x", "u", "du/dx", C[1]), ("x", "v", "dv/dx", C[2]), ("u", "z", "∂z/∂u", C[1]), ("v", "z", "∂z/∂v", C[2])]
    for a, b, label, color in edges:
        (x0, y0), (x1, y1) = nodes[a], nodes[b]
        d = np.array([x1 - x0, y1 - y0])
        d = d / np.linalg.norm(d) * 0.42
        ax.annotate("", xy=(x1 - d[0], y1 - d[1]), xytext=(x0 + d[0], y0 + d[1]),
                    arrowprops=dict(arrowstyle="->", color=color, lw=2))
        above = (y0 + y1) / 2 > 1.5  # upper edges: label above; lower edges: label below
        ax.text((x0 + x1) / 2, (y0 + y1) / 2 + (0.28 if above else -0.38), label, color=color, ha="center", fontsize=11)
    ax.text(3, -0.55, "dz/dx = ∂z/∂u · du/dx  +  ∂z/∂v · dv/dx   (un terme par chemin)", ha="center", fontsize=11)
    ax.set_xlim(-0.2, 6.2)
    ax.set_ylim(-0.9, 3.2)
    ax.set_title("Règle de la chaîne à plusieurs variables : la somme sur les chemins")
    save(fig, "somme_sur_les_chemins.png")


def fig_law_of_large_numbers() -> None:
    rng = np.random.default_rng(3)
    n = 5000
    fig, ax = plt.subplots(figsize=(7, 3.6))
    for run, color in zip(range(3), C):
        rolls = rng.integers(1, 7, size=n)
        freq = np.cumsum(rolls == 6) / np.arange(1, n + 1)
        ax.plot(np.arange(1, n + 1), freq, color=color, lw=1.4, label=f"série {run + 1}")
    ax.axhline(1 / 6, color=wbplot.TEXT, ls="--", lw=1, label="1/6")
    ax.set_xscale("log")
    ax.set_xlabel("nombre de lancers (échelle log)")
    ax.set_ylabel("fréquence des 6")
    ax.set_title("Loi des grands nombres : la fréquence tend vers 1/6")
    ax.legend()
    fig.tight_layout()
    save(fig, "grands_nombres.png")


# =====================================================================================================
# Animations (wb.anim) — session 80, V2
# =====================================================================================================
MM_A = np.array([[1, 2, 0], [3, 1, 2]])            # (2, 3)
MM_B = np.array([[2, 1], [0, 3], [1, 2]])          # (3, 2)
MM_AB = MM_A @ MM_B                                # [[2, 7], [8, 10]]


def _cell_text(ax, x, y, text, *, color=INK, bold=False, size=13):
    ax.text(x, y, text, ha="center", va="center", fontsize=size, color=color,
            fontweight="bold" if bold else "normal")


def anim_matmul() -> anim.GifInfo:
    """Row i of A (blue) × column j of B (orange) → cell (i, j) of AB (green), one product after the other."""
    cw, ch = 1.0, 0.72                              # cell width and height (data units)
    ax_x, ax_y = 1.2, 1.25                          # bottom-left corner of A
    b_x, b_y = 5.2, 3.35                            # bottom-left corner of B
    ab_x, ab_y = 5.2, 1.25                          # bottom-left corner of AB
    cells = [(0, 0), (0, 1), (1, 0), (1, 1)]
    # one frame per product (k = 0, 1, 2) and one for the sum, for each cell, then a final frame
    frames = [(c, k) for c in cells for k in range(4)] + [(None, None)]

    def grid(ax, x0, y0, rows, cols, values, label, *, face, done=None, bold_row=None, bold_col=None,
             active_k=None, orient="row"):
        for r in range(rows):
            for c in range(cols):
                x, y = x0 + c * cw, y0 + (rows - 1 - r) * ch
                lit = (orient == "row" and bold_row == r) or (orient == "col" and bold_col == c)
                strong = lit and active_k is not None and ((orient == "row" and c == active_k)
                                                            or (orient == "col" and r == active_k))
                shown = done is None or done[r, c]
                fc = face if lit else "white"
                ax.add_patch(plt.Rectangle((x, y), cw, ch, facecolor=fc, alpha=0.9 if strong else (0.35 if lit else 1),
                                           edgecolor=MUTED, lw=1))
                if shown:
                    _cell_text(ax, x + cw / 2, y + ch / 2, str(int(values[r, c])),
                               color=INK if (strong or not lit) else INK, bold=strong, size=14 if strong else 13)
        ax.text(x0 + cols * cw / 2, y0 - 0.22, label, ha="center", va="top", fontsize=10.5, color=MUTED)

    def draw(ax, t):
        cell, k = frames[t]
        final = cell is None
        if final:                                   # the last frame keeps the last cell lit: it is the still PNG
            cell, k = cells[-1], 3
        ax.set_xlim(0, 10)
        ax.set_ylim(-0.3, 6.5)
        ax.axis("off")
        ax.set_title("Produit matriciel : une case de AB = une ligne de A · une colonne de B", fontsize=11)
        done = np.zeros((2, 2), dtype=bool)
        for c in cells:
            if cells.index(c) < cells.index(cell) or (c == cell and k == 3):
                done[c] = True
        i, j = cell
        active = k if k < 3 else None
        grid(ax, ax_x, ax_y, 2, 3, MM_A, "A, forme (2, 3)", face=C[0], bold_row=i, active_k=active, orient="row")
        grid(ax, b_x, b_y, 3, 2, MM_B, "", face=C[1], bold_col=j, active_k=active, orient="col")
        ax.text(b_x + 2 * cw + 0.2, b_y + 1.5 * ch, "B, forme (3, 2)", ha="left", va="center", fontsize=10.5, color=MUTED)
        grid(ax, ab_x, ab_y, 2, 2, MM_AB, "AB, forme (2, 2)", face=C[2], done=done, bold_row=None, orient="row")
        # the target cell: green frame, the number drops in at k == 3
        x, y = ab_x + j * cw, ab_y + (1 - i) * ch
        ax.add_patch(plt.Rectangle((x, y), cw, ch, facecolor=C[2] if k == 3 else "none",
                                   alpha=0.35 if k == 3 else 1, edgecolor=C[2], lw=2.5))
        parts = [f"{MM_A[i, kk]}×{MM_B[kk, j]}" for kk in range(min(k, 2) + 1)]
        line = f"case ({i + 1}, {j + 1}) : " + " + ".join(parts) + (f" = {MM_AB[i, j]}" if k == 3 else "")
        ax.text(0.5, 0.5, line, fontsize=12.5, family="monospace", color=INK, va="center")
        if not final:
            ax.text(0.5, 6.15, f"ligne {i + 1} de A", color=C[0], fontsize=11, fontweight="bold", va="center")
            ax.text(2.6, 6.15, f"× colonne {j + 1} de B", color=C[1], fontsize=11, fontweight="bold", va="center")
            ax.text(5.4, 6.15, f"→ case ({i + 1}, {j + 1}) de AB", color=C[2], fontsize=11, fontweight="bold",
                    va="center")
        else:
            ax.text(0.5, 6.15, "(2, 3) × (3, 2) → (2, 2) : les dimensions intérieures (3) s'annulent",
                    fontsize=11, fontweight="bold", va="center", color=INK)
            ax.text(0.5, -0.15, r"$(\mathbf{A}\mathbf{B})_{ij} = \sum_{k} A_{ik} \cdot B_{kj}$   :  ligne i de A · colonne j de B",
                    fontsize=12, color=INK, va="center")
        ax.text(9.8, 0.5, f"{int(done.sum())}/4", fontsize=10, family="monospace", color=MUTED, va="center",
                ha="right")

    return anim.gif(OUT / "anim_produit_matriciel.gif", draw, frames=len(frames), fps=3, hold_last=2.0,
                    size=(700, 440))


# ----------------------------------------------------------------------------------------------- chemins
CH_NODES = {"x": (1.0, 2.0), "u": (4.0, 3.3), "v": (4.0, 0.7), "z": (7.0, 2.0)}
# z = u·v with u = x², v = 3x + 1, at x = 1: u = 1, v = 4 ; du/dx = 2, dv/dx = 3, ∂z/∂u = v = 4, ∂z/∂v = u = 1
CH_EDGES = [("x", "u", "du/dx = 2", 2, C[0]), ("x", "v", "dv/dx = 3", 3, C[1]),
            ("u", "z", "∂z/∂u = v = 4", 4, C[0]), ("v", "z", "∂z/∂v = u = 1", 1, C[1])]


def _lerp(p, q, s):
    return (p[0] + (q[0] - p[0]) * s, p[1] + (q[1] - p[1]) * s)


def anim_chain_paths() -> anim.GifInfo:
    """A « dx » ball leaves x, splits, is multiplied by the derivative written on each edge, and the two
    copies add up in z: 8 + 3 = 11 (one term per path, a product along each path)."""
    n_move = 5
    # phases: 0-1 ball at x ; 2-6 x→u and x→v ; 7-8 hold ; 9-13 u→z, v→z ; 14-15 hold ; 16-19 sum
    total = 20

    def ball(ax, pos, text, color, size=0.34):
        ax.add_patch(plt.Circle(pos, size, facecolor=color, edgecolor="white", lw=1.5, zorder=5))
        ax.text(pos[0], pos[1], text, ha="center", va="center", fontsize=10, color="white",
                fontweight="bold", zorder=6)

    def draw(ax, t):
        ax.set_xlim(-0.2, 9.6)
        ax.set_ylim(-0.9, 4.3)
        ax.axis("off")
        ax.set_title("Somme sur les chemins : z = u·v, u = x², v = 3x + 1, en x = 1", fontsize=11)
        for name, (x, y) in CH_NODES.items():
            ax.add_patch(plt.Circle((x, y), 0.4, facecolor=wbplot.SURFACE, edgecolor=MUTED, lw=1.8, zorder=3))
            ax.text(x, y, name, ha="center", va="center", fontsize=15, zorder=4)
        for a, b, label, _, color in CH_EDGES:
            (x0, y0), (x1, y1) = CH_NODES[a], CH_NODES[b]
            d = np.array([x1 - x0, y1 - y0])
            d = d / np.linalg.norm(d) * 0.45
            ax.annotate("", xy=(x1 - d[0], y1 - d[1]), xytext=(x0 + d[0], y0 + d[1]),
                        arrowprops=dict(arrowstyle="->", color=color, lw=2), zorder=2)
            above = (y0 + y1) / 2 > 2.0
            ax.text((x0 + x1) / 2, (y0 + y1) / 2 + (0.6 if above else -0.7), label, color=color,
                    ha="center", fontsize=10.5)
        stop = 0.78                                  # the balls stop just before a node, which stays readable
        near_u, near_v = _lerp(CH_NODES["x"], CH_NODES["u"], stop), _lerp(CH_NODES["x"], CH_NODES["v"], stop)
        near_z_top, near_z_bot = (6.25, 2.55), (6.25, 1.45)
        line = ""
        if t <= 1:
            ball(ax, CH_NODES["x"], "dx", MUTED)
            line = "une petite variation dx part de x"
        elif t <= 6:
            s = (t - 1) / n_move * stop
            ball(ax, _lerp(CH_NODES["x"], CH_NODES["u"], s), "dx·2", C[0])
            ball(ax, _lerp(CH_NODES["x"], CH_NODES["v"], s), "dx·3", C[1])
            line = "elle se dédouble : un chemin par u, un chemin par v"
        elif t <= 8:
            ball(ax, near_u, "2", C[0])
            ball(ax, near_v, "3", C[1])
            line = "arrivée en u : dx × 2 = 2  ·  en v : dx × 3 = 3"
        elif t <= 13:
            s = (t - 8) / n_move
            ball(ax, _lerp(near_u, near_z_top, s), "2·4", C[0])
            ball(ax, _lerp(near_v, near_z_bot, s), "3·1", C[1])
            line = "chaque copie est multipliée par la dérivée de son arête"
        elif t <= 15:
            ball(ax, near_z_top, "8", C[0])
            ball(ax, near_z_bot, "3", C[1])
            line = "arrivée en z : 2 × 4 = 8 par le haut, 3 × 1 = 3 par le bas"
        else:
            ball(ax, (6.25, 2.0), "11", C[2], size=0.42)
            line = "elles s'additionnent : dz/dx = 8 + 3 = 11"
            ax.text(7.55, 2.0, "dz/dx = 4×2 + 1×3\n      = 8 + 3 = 11", fontsize=11, fontweight="bold",
                    color=C[2], va="center", family="monospace")
        ax.text(4.0, -0.65, line, ha="center", fontsize=11, color=INK, family="monospace")
        ax.text(0.0, 4.1, "un terme par chemin, un produit le long de chaque chemin", fontsize=10, color=MUTED,
                va="top")

    return anim.gif(OUT / "anim_somme_chemins.gif", draw, frames=total, fps=4, hold_last=2.5, size=(700, 400))


# ------------------------------------------------------------------------------------------------- sécante
SEC_H = [2.0, 1.5, 1.0, 0.7, 0.5, 0.3, 0.2, 0.1, 0.05, 0.02, 0.01]


def anim_secant() -> anim.GifInfo:
    """The secant of x² between a = 1 and a + h turns into the tangent as h shrinks: slope 3 → 2,5 → … → 2."""
    f = lambda x: x ** 2  # noqa: E731
    a = 1.0
    xs = np.linspace(-0.6, 3.4, 300)
    frames = len(SEC_H) + 1

    def draw(ax, t):
        ax.set_xlim(-0.6, 3.4)
        ax.set_ylim(-1, 9.5)
        ax.set_xlabel("x")
        ax.plot(xs, f(xs), color=MUTED, lw=1.8)
        ax.plot([a], [f(a)], "o", color=C[0], ms=9, zorder=5)
        ax.text(a - 0.08, f(a) + 0.45, "a = 1", color=C[0], fontsize=10, ha="right")
        if t < len(SEC_H):
            h = SEC_H[t]
            slope = (f(a + h) - f(a)) / h
            ax.plot(xs, f(a) + slope * (xs - a), "--", color=C[1], lw=1.8)
            ax.plot([a + h], [f(a + h)], "o", color=C[1], ms=8, zorder=5)
            ax.plot([a, a + h], [f(a), f(a)], color=C[1], lw=1, alpha=0.7)
            ax.plot([a + h, a + h], [f(a), f(a + h)], color=C[1], lw=1, alpha=0.7)
            ax.text(a + h / 2, f(a) - 0.5, "h", color=C[1], fontsize=10, ha="center")
            ax.set_title(f"La sécante entre a et a + h, h = {fr(h, 2)}", fontsize=11)
            ax.text(0.03, 0.96, f"h     = {fr(h, 2)}\npente = (f(a+h) − f(a)) / h = {fr(slope, 2)}",
                    transform=ax.transAxes, va="top", family="monospace", fontsize=10.5, color=INK)
        else:
            ax.plot(xs, f(a) + 2 * (xs - a), color=C[0], lw=2.2)
            ax.set_title("h → 0 : la sécante devient la tangente", fontsize=11)
            ax.text(0.03, 0.96, "h     → 0\npente → 2 = f′(1)", transform=ax.transAxes, va="top",
                    family="monospace", fontsize=10.5, color=C[0], fontweight="bold")
            ax.text(0.03, 0.80, "h = 1 : pente 3  ·  h = 0,5 : 2,5  ·  h = 0,1 : 2,1  ·  h = 0,01 : 2,01",
                    transform=ax.transAxes, va="top", fontsize=9.5, color=MUTED)

    return anim.gif(OUT / "anim_secante_tangente.gif", draw, frames=frames, fps=3, hold_last=2.0, size=(640, 400))


# =====================================================================================================
# Anki images (flashcards « image »)
# =====================================================================================================
def fig_map() -> None:
    """The map of the chapter: seven sections, each with the ML gesture it prepares (first image of the sheet)."""
    rows = [("101.1 · Nombres, Σ et Π, suites qᵏ", "la loss est une moyenne ; qᵏ : un gradient qui fond ou explose"),
            ("101.2 · exp, log, sigmoïde", "les log-probabilités ; un score devient une probabilité"),
            ("101.3 · Vecteurs, produit scalaire", "un neurone calcule w · x + b ; la similarité cosinus"),
            ("101.4 · Matrices et formes", "une couche calcule Z = XW + b ; (m, n)(n, p) → (m, p)"),
            ("101.5 · Dérivées, règle de la chaîne", "dL/dw : de combien corriger un poids"),
            ("101.6 · Gradient, chemins", "la descente de gradient ; la rétropropagation (ch. 18)"),
            ("101.7 · Probabilités, espérance", "une accuracy est une fréquence ; la loss, une espérance")]
    fig, ax = plt.subplots(figsize=(9.6, 4.4))
    ax.axis("off")
    n = len(rows)
    for k, (title, use) in enumerate(rows):
        y = n - 1 - k
        ax.add_patch(plt.Rectangle((0, y + 0.12), 4.6, 0.76, facecolor=wbplot.SEQUENTIAL[0], edgecolor=C[0], lw=1.4))
        ax.text(0.15, y + 0.5, title, ha="left", va="center", fontsize=10.5, color=INK)
        ax.annotate("", xy=(5.15, y + 0.5), xytext=(4.65, y + 0.5), arrowprops=dict(arrowstyle="->", color=MUTED, lw=1.4))
        ax.text(5.25, y + 0.5, use, ha="left", va="center", fontsize=10, color=C[1])
        if k < n - 1:
                ax.text(0.15, n + 0.55, "Au lycée", fontsize=11, fontweight="bold", color=C[0], va="center")
    ax.text(5.25, n + 0.55, "Dans le workbook", fontsize=11, fontweight="bold", color=C[1], va="center")
    ax.set_xlim(-0.1, 11.4)
    ax.set_ylim(0, n + 0.9)
    save(fig, "carte_chapitre.png")


def fig_anki_gradient() -> None:
    """Level lines of a bowl, a point and three arrows A, B, C: which one is −∇f ? (B, perpendicular, inward)."""
    f = lambda x, y: x ** 2 + 3 * y ** 2  # noqa: E731
    xs, ys = np.meshgrid(np.linspace(-3, 3, 200), np.linspace(-2, 2, 200))
    fig, ax = plt.subplots(figsize=(4.6, 3.4))
    ax.contour(xs, ys, f(xs, ys), levels=[1, 3, 6, 10], colors=[MUTED], linewidths=1)
    p = np.array([2.0, 1.0])
    g = np.array([2 * p[0], 6 * p[1]])
    g = g / np.linalg.norm(g)
    arrows = {"A": g, "B": -g, "C": np.array([-g[1], g[0]])}
    for name, d in arrows.items():
        ax.annotate("", xy=p + 0.9 * d, xytext=p, arrowprops=dict(arrowstyle="->", color=C[1], lw=2))
        ax.text(*(p + 1.12 * d), name, color=C[1], fontsize=12, fontweight="bold", ha="center", va="center")
    ax.plot(*p, "o", color=INK, ms=6)
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])
    fig.tight_layout()
    save(fig, "anki_gradient.png")


def fig_anki_chain() -> None:
    """The graph x → u, v → z with the derivatives on the edges: what is dz/dx ? (3·2 + 5·4 = 26)."""
    fig, ax = plt.subplots(figsize=(4.8, 2.6))
    ax.axis("off")
    nodes = {"x": (0.5, 1.0), "u": (2.5, 1.8), "v": (2.5, 0.2), "z": (4.5, 1.0)}
    for name, (x, y) in nodes.items():
        ax.add_patch(plt.Circle((x, y), 0.26, facecolor=wbplot.SURFACE, edgecolor=MUTED, lw=1.6))
        ax.text(x, y, name, ha="center", va="center", fontsize=13)
    edges = [("x", "u", "2", C[0]), ("x", "v", "4", C[1]), ("u", "z", "3", C[0]), ("v", "z", "5", C[1])]
    for a, b, label, color in edges:
        (x0, y0), (x1, y1) = nodes[a], nodes[b]
        d = np.array([x1 - x0, y1 - y0])
        d = d / np.linalg.norm(d) * 0.3
        ax.annotate("", xy=(x1 - d[0], y1 - d[1]), xytext=(x0 + d[0], y0 + d[1]),
                    arrowprops=dict(arrowstyle="->", color=color, lw=1.8))
        above = (y0 + y1) / 2 > 1.0
        ax.text((x0 + x1) / 2, (y0 + y1) / 2 + (0.22 if above else -0.3), label, color=color, ha="center",
                fontsize=12, fontweight="bold")
    ax.text(2.5, -0.55, "dérivée locale écrite sur chaque flèche", ha="center", fontsize=9.5, color=MUTED)
    ax.set_xlim(0, 5.1)
    ax.set_ylim(-0.7, 2.3)
    save(fig, "anki_chemins.png")


def main() -> int:
    wbplot.set_style()
    print(f"Figures of chapter 0B -> {OUT.relative_to(ROOT)}")
    for draw in [fig_functions, fig_geometric, fig_exp_log, fig_moving_average, fig_cosine, fig_vectors,
                 fig_dot_product, fig_matmul, fig_tangent, fig_extremum, fig_contour, fig_chain_graph,
                 fig_law_of_large_numbers, fig_map, fig_anki_gradient, fig_anki_chain]:
        draw()
    print("Animations (wb.anim) :")
    for make in [anim_matmul, anim_chain_paths, anim_secant]:
        make()
    return 0


if __name__ == "__main__":
    sys.exit(main())
