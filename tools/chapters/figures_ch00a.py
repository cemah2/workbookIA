#!/usr/bin/env python
"""Draw the figures and the animation of the course sheet of chapter 0A (used by Claude).

    python tools/chapters/figures_ch00a.py

Writes into chapitres/ch00a_python/figures/ (session 80, wave V2, audit A1-02 to A1-09, A1-61):

- ``carte_chapitre.png``: the map of the chapter (five blocks, from the notebook to git);
- ``noyau_memoire.png``: the page of cells on the left, the memory of the kernel on the right, three timelines;
- ``tranches_frontieres.png``: a list drawn as cells, indices above, negative indices below, and the numbered
  boundaries between the cells where a slice cuts;
- ``etiquettes_boites.png``: names are labels on boxes (``b = a`` shares, ``a.copy()`` is a new box); the
  default list of ``def add(x, seen=[])`` lives next to the definition;
- ``vue_copie.png``: a slice is a window on the same cells, a mask makes new cells;
- ``broadcasting.png``: three broadcasts drawn as ghost copies, and the forbidden case;
- ``anim_broadcasting.gif`` (+ PNG twin): ``(n,) − (n, 1)``: the row is copied downwards, the column to the
  right, the ``(n, n)`` result fills up cell by cell, without any error;
- ``axis_disparait.png``: ``axis`` is the axis that disappears;
- ``reshape_stack.png``: ``reshape`` folds the same ribbon, ``stack`` creates an axis, ``concatenate`` lengthens;
- ``loc_iloc.png``: ``loc`` by labels, ``iloc`` by positions, a boolean mask as a column of ✓/✗;
- ``anki_axis.png``, ``anki_tranche.png``, ``anki_broadcast.png``: the picture cards of flashcards.csv.

Deterministic: no random numbers, no timestamps (docs/VISUELS.md §2). None of the figures uses the numbers
of an exercise of the chapter (0A.13 uses x = 2, ×3, +1; 0A.29 uses arange(6); 0A.8 its own shapes).
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from wb import anim  # noqa: E402
from wb import figures as wbf  # noqa: E402
from wb import plot as wbplot  # noqa: E402

OUT = ROOT / "chapitres" / "ch00a_python" / "figures"
C = wbplot.CATEGORICAL
BLUE, ORANGE, TEAL, YELLOW = C[0], C[1], C[2], C[3]
INK, MUTED, BAD, GOOD = wbplot.TEXT, wbplot.TEXT_MUTED, wbplot.BAD, wbplot.GOOD
LIGHT_BLUE, LIGHT_ORANGE, LIGHT_TEAL = "#d6e6f8", "#fbe0d4", "#d2f1e5"
PAPER = "#f4f3ef"
MONO = "DejaVu Sans Mono"
save = wbf.saver(OUT)


# ---------------------------------------------------------------------------------------------- helpers
def blank(ax, xlim, ylim) -> None:
    """A schematic axis: no ticks, equal aspect, fixed limits (y grows upwards)."""
    ax.set_xlim(*xlim)
    ax.set_ylim(*ylim)
    ax.set_aspect("equal")
    ax.axis("off")


def cell(ax, x, y, text="", *, w=1.0, h=1.0, face="white", edge=INK, lw=1.2, ls="-", color=INK, fontsize=10,
         alpha=1.0, mono=True, bold=False):
    """One cell (a rectangle with a value) whose lower-left corner is (x, y)."""
    ax.add_patch(Rectangle((x, y), w, h, facecolor=face, edgecolor=edge, lw=lw, ls=ls, alpha=alpha, zorder=2))
    if text != "":
        ax.text(x + w / 2, y + h / 2, str(text), ha="center", va="center", fontsize=fontsize, color=color,
                family=MONO if mono else None, fontweight="bold" if bold else "normal", zorder=3)


def row(ax, x, y, values, **options) -> None:
    for k, v in enumerate(values):
        cell(ax, x + k * options.get("w", 1.0), y, v, **options)


def column(ax, x, y, values, **options) -> None:
    h = options.get("h", 1.0)
    for k, v in enumerate(values):
        cell(ax, x, y - (k + 1) * h, v, **options)


def arrow(ax, p, q, *, color=INK, lw=1.6, style="-|>", shrink=2, connection="arc3,rad=0.0", ls="-"):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle=style, mutation_scale=14, color=color, lw=lw, ls=ls,
                                 shrinkA=shrink, shrinkB=shrink, connectionstyle=connection, zorder=4))


def label(ax, x, y, text, *, size=10, color=INK, ha="center", va="center", mono=False, bold=False, style="normal"):
    ax.text(x, y, text, ha=ha, va=va, fontsize=size, color=color, family=MONO if mono else None,
            fontweight="bold" if bold else "normal", style=style, zorder=5)


def box(ax, x, y, w, h, *, face=PAPER, edge=MUTED, lw=1.0, radius=0.15, ls="-"):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={radius}", facecolor=face,
                                edgecolor=edge, lw=lw, ls=ls, zorder=1))


# ---------------------------------------------------------------------------------------------- 1. map
def fig_carte() -> None:
    blocks = [
        ("100.1", "Notebook et\nterminal", "cellules, noyau,\nwb.check, pwd / cd"),
        ("100.2 à 100.7", "Python", "types, listes, dict,\nboucles, fonctions,\nerreurs, classes"),
        ("100.8", "NumPy", "shape, masques,\nbroadcasting, axis,\nrng"),
        ("100.9 et 100.10", "pandas et\nmatplotlib", "read_csv, loc / iloc,\ngroupby, X et y,\nscatter, hist"),
        ("100.11", "Outils du\nmétier", "git, pytest,\ndocstrings, mylearn"),
    ]
    fig, ax = plt.subplots(figsize=(wbf.WIDTHS[1], 3.0))
    blank(ax, (0, 19.4), (0, 6.2))
    colors = [BLUE, BLUE, ORANGE, TEAL, MUTED]
    for k, ((ref, title, keys), color) in enumerate(zip(blocks, colors)):
        x = 0.2 + k * 3.9
        box(ax, x, 0.9, 3.4, 4.5, face="white", edge=color, lw=1.8)
        label(ax, x + 1.7, 4.65, title, size=10, bold=True, color=color)
        label(ax, x + 1.7, 3.85, f"§{ref}", size=8.5, color=MUTED)
        label(ax, x + 1.7, 2.35, keys, size=8.6)
        if k < len(blocks) - 1:
            arrow(ax, (x + 3.45, 3.2), (x + 3.95, 3.2), color=MUTED, lw=1.4)
    label(ax, 9.7, 5.85, "Le chapitre 0A en cinq blocs : chaque bloc sert au suivant", size=11, bold=True)
    label(ax, 9.7, 0.4, "Fil rouge : les manchots de Palmer et les chiffres MNIST, du premier print au premier X, y",
          size=8.8, color=MUTED, style="italic")
    save(fig, "carte_chapitre.png")


# ---------------------------------------------------------------------------------------------- 2. kernel
CELLS = [("①", "total = 10"), ("②", "total = total + 5"), ("③", "total = total * 2")]


def _memory_values(sequence):
    total = None
    out = []
    for k in sequence:
        if k == 1:
            total = 10
        elif k == 2:
            total += 5
        else:
            total *= 2
        out.append(total)
    return out


def _page(ax, x, y, highlight=None):
    """The notebook page: three cells, one under the other."""
    box(ax, x, y, 5.2, 3.9, face="white", edge=MUTED)
    label(ax, x + 2.6, y + 3.55, "la page (3 cellules)", size=9, color=MUTED)
    for k, (num, text) in enumerate(CELLS):
        yy = y + 2.45 - k * 1.0
        face = LIGHT_BLUE if highlight == k + 1 else PAPER
        ax.add_patch(Rectangle((x + 0.25, yy), 4.7, 0.8, facecolor=face, edgecolor=MUTED, lw=0.8, zorder=2))
        label(ax, x + 0.6, yy + 0.4, num, size=10, bold=True, color=BLUE)
        label(ax, x + 1.1, yy + 0.4, text, size=9, mono=True, ha="left")


def _memory_strip(ax, x, y, sequence, title, restart=False):
    """The kernel memory after each executed cell: a strip of boxes « total = … »."""
    label(ax, x, y + 3.55, title, size=9.5, bold=True, ha="left")
    values = _memory_values(sequence)
    steps = list(zip(sequence, values))
    x0 = x
    if restart:
        box(ax, x0, y + 1.2, 1.7, 1.5, face="white", edge=MUTED, ls="--")
        label(ax, x0 + 0.85, y + 2.2, "mémoire", size=8, color=MUTED)
        label(ax, x0 + 0.85, y + 1.65, "(vide)", size=9, color=MUTED, mono=True)
        label(ax, x0 + 0.85, y + 0.75, "redémarrer", size=8, color=ORANGE, bold=True)
        x0 += 2.1
    for k, (num, value) in enumerate(steps):
        xx = x0 + k * 2.1
        box(ax, xx, y + 1.2, 1.7, 1.5, face=LIGHT_BLUE if k == len(steps) - 1 else "white", edge=BLUE)
        label(ax, xx + 0.85, y + 2.2, "mémoire", size=8, color=MUTED)
        label(ax, xx + 0.85, y + 1.65, f"total={value}", size=9, mono=True)
        label(ax, xx + 0.85, y + 0.75, f"après {CELLS[num - 1][0]}", size=8.5, color=BLUE)
        if k < len(steps) - 1 or restart and k == 0:
            pass
    for k in range(len(steps) - 1):
        xx = x0 + k * 2.1
        arrow(ax, (xx + 1.75, y + 1.95), (xx + 2.05, y + 1.95), color=MUTED, lw=1.2)
    if restart:
        arrow(ax, (x + 1.75, y + 1.95), (x + 2.05, y + 1.95), color=ORANGE, lw=1.2)


def fig_noyau() -> None:
    fig, axes = plt.subplots(3, 1, figsize=(wbf.WIDTHS[1], 7.2))
    rows = [
        ("Exécuter ① ② ③ dans l'ordre", [1, 2, 3], False),
        ("Exécuter ① ② ③, puis encore ② et ③ : la mémoire continue", [1, 2, 3, 2, 3], False),
        ("Redémarrer, puis « Tout exécuter » : la mémoire repart de zéro", [1, 2, 3], True),
    ]
    for ax, (title, sequence, restart) in zip(axes, rows):
        blank(ax, (0, 19.4), (0, 4.2))
        _page(ax, 0.1, 0.1, highlight=sequence[-1])
        arrow(ax, (5.4, 2.0), (6.3, 2.0), color=INK, lw=1.4)
        label(ax, 5.85, 2.35, "exécute", size=8, color=MUTED)
        _memory_strip(ax, 6.5, 0.1, sequence, title, restart=restart)
    fig.suptitle("Le noyau est une mémoire séparée de la page : ce qui compte, c'est l'ordre d'exécution",
                 fontsize=11.5, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    save(fig, "noyau_memoire.png")


# ---------------------------------------------------------------------------------------------- 3. slices
FLIPPERS = [181, 186, 195, 193, 190]


def _list_cells(ax, y, selected=(), reverse=False, boundaries=True, w=1.6):
    for k, v in enumerate(FLIPPERS):
        face = LIGHT_ORANGE if k in selected else "white"
        cell(ax, k * w, y, v, w=w, h=1.0, face=face, edge=INK, fontsize=10.5)
        label(ax, k * w + w / 2, y + 1.35, str(k), size=10, color=BLUE, bold=True)
        label(ax, k * w + w / 2, y - 0.38, str(k - 5), size=9.5, color=MUTED)
    if boundaries:
        for k in range(6):
            ax.plot([k * w, k * w], [y - 0.1, y + 1.1], color=TEAL, lw=2.2, zorder=6)
            label(ax, k * w, y + 1.85, str(k), size=9.5, color=TEAL, bold=True)
    if reverse:
        arrow(ax, (4.5 * w, y - 0.85), (0.5 * w, y - 0.85), color=ORANGE, lw=2.0, shrink=4)


def fig_tranches() -> None:
    fig, ax = plt.subplots(figsize=(wbf.WIDTHS[1], 5.6))
    blank(ax, (-0.3, 17.0), (-1.3, 11.4))
    label(ax, 0.0, 10.95, "indices (bleu), indices négatifs (gris) et frontières (vert) de la liste "
          "[181, 186, 195, 193, 190]", size=9.5, color=INK, ha="left")
    ys = [8.3, 4.9, 1.5]
    specs = [
        ("liste[1:3]", (1, 2), False, "on coupe aux frontières 1 et 3 : 2 éléments (3 − 1), le 3 n'y est pas"),
        ("liste[:2]", (0, 1), False, "début absent = frontière 0 ; fin 2 exclue : les 2 premiers"),
        ("liste[::-1]", (0, 1, 2, 3, 4), True, "pas −1 : tout, parcouru à l'envers"),
    ]
    for y, (code_text, selected, reverse, why) in zip(ys, specs):
        _list_cells(ax, y, selected=selected, reverse=reverse)
        label(ax, 8.6, y + 0.5, code_text, size=11, mono=True, bold=True, ha="left", color=ORANGE)
        label(ax, 8.6, y - 0.05, why, size=8.6, ha="left", color=INK)
        if not reverse:
            for k in (selected[0], selected[-1] + 1):
                ax.plot([k * 1.6, k * 1.6], [y - 0.15, y + 1.15], color=TEAL, lw=4.5, zorder=7)
    label(ax, 0.0, -1.0, "Un indice désigne une case ; une tranche désigne deux frontières (en gras) : "
          "« début inclus, fin exclue », b − a éléments.", size=9.5, color=MUTED, ha="left", style="italic")
    save(fig, "tranches_frontieres.png")


# ---------------------------------------------------------------------------------------------- 4. labels
def _tag(ax, x, y, name, color):
    box(ax, x - 0.45, y - 0.32, 0.9, 0.64, face=color, edge=color, radius=0.1)
    label(ax, x, y, name, size=10.5, mono=True, bold=True, color="white")


def fig_etiquettes() -> None:
    fig, (left, right) = plt.subplots(1, 2, figsize=(wbf.WIDTHS[1], 4.0))
    fig.subplots_adjust(left=0.01, right=0.99, top=0.88, bottom=0.02, wspace=0.05)
    blank(left, (0, 10.5), (0, 8.4))
    label(left, 0.2, 7.9, "a = [1, 2, 3] · b = a · c = a.copy() · b.append(4)", size=8.8, mono=True, ha="left")
    row(left, 2.6, 4.6, [1, 2, 3, 4], w=0.9, h=0.9, face=LIGHT_BLUE, edge=BLUE)
    _tag(left, 0.9, 6.1, "a", BLUE)
    _tag(left, 0.9, 3.6, "b", BLUE)
    arrow(left, (1.35, 6.0), (2.55, 5.3), color=BLUE)
    arrow(left, (1.35, 3.7), (2.55, 4.8), color=BLUE)
    label(left, 2.6, 6.3, "une seule boîte, deux étiquettes", size=9, color=BLUE, ha="left")
    label(left, 2.6, 3.8, "b.append(4) a écrit dans la boîte :", size=8.6, color=INK, ha="left")
    label(left, 2.6, 3.3, "a la voit aussi", size=8.6, color=INK, ha="left")
    row(left, 2.6, 0.9, [1, 2, 3], w=0.9, h=0.9, face=LIGHT_TEAL, edge=TEAL)
    _tag(left, 0.9, 1.35, "c", TEAL)
    arrow(left, (1.35, 1.35), (2.55, 1.35), color=TEAL)
    label(left, 5.6, 1.35, "a.copy() : une boîte neuve", size=9, color=TEAL, ha="left")
    left.set_title("Un nom est une étiquette, pas une boîte", fontsize=10.5, fontweight="bold")

    blank(right, (0, 10.5), (0, 8.4))
    label(right, 0.2, 7.9, "def add(x, seen=[]):", size=9, mono=True, ha="left")
    label(right, 0.2, 7.3, "    seen.append(x)", size=9, mono=True, ha="left")
    label(right, 0.2, 6.7, "    return seen", size=9, mono=True, ha="left")
    box(right, 6.6, 6.2, 3.7, 2.0, face=LIGHT_ORANGE, edge=ORANGE)
    label(right, 8.45, 7.75, "la liste par défaut :", size=8.3, color=ORANGE)
    label(right, 8.45, 7.25, "créée UNE fois,", size=8.3, color=ORANGE)
    label(right, 8.45, 6.75, "à la définition", size=8.3, color=ORANGE)
    arrow(right, (5.3, 7.9), (6.55, 7.5), color=ORANGE, ls="--")
    calls = [("add(1)", [1]), ("add(2)", [1, 2]), ("add(3)", [1, 2, 3])]
    for k, (call, content) in enumerate(calls):
        y = 4.6 - k * 1.3
        label(right, 0.2, y + 0.42, call, size=9, mono=True, ha="left")
        label(right, 2.5, y + 0.42, "→", size=11, color=MUTED)
        row(right, 3.2, y, content, w=0.85, h=0.85, face=LIGHT_ORANGE, edge=ORANGE, fontsize=9.5)
    label(right, 6.6, 4.4, "la même liste grossit", size=8.6, color=ORANGE, ha="left")
    label(right, 6.6, 3.9, "d'un appel à l'autre", size=8.6, color=ORANGE, ha="left")
    label(right, 0.2, 0.9, "la bonne écriture : seen=None,", size=8.6, ha="left")
    label(right, 0.2, 0.4, "puis if seen is None: seen = []", size=8.6, ha="left", mono=True)
    right.set_title("Valeur par défaut : une boîte partagée", fontsize=10.5, fontweight="bold")
    save(fig, "etiquettes_boites.png")


# ---------------------------------------------------------------------------------------------- 5. view/copy
def fig_vue_copie() -> None:
    fig, ax = plt.subplots(figsize=(wbf.WIDTHS[1], 4.0))
    blank(ax, (0, 19.4), (0, 8.0))
    label(ax, 0.3, 7.5, "b = np.arange(5)", size=10, mono=True, ha="left")
    _tag(ax, 0.75, 5.5, "b", BLUE)
    values = [0, 99, 2, 3, 4]
    for k, v in enumerate(values):
        cell(ax, 1.6 + k * 1.3, 5.0, v, w=1.3, h=1.0, face=LIGHT_BLUE, edge=BLUE, fontsize=11,
             color=ORANGE if k == 1 else INK, bold=(k == 1))
        label(ax, 1.6 + k * 1.3 + 0.65, 6.35, str(k), size=9, color=MUTED)
    # the window
    ax.add_patch(Rectangle((2.9, 4.8), 2.6, 1.4, fill=False, edgecolor=ORANGE, lw=3.0, zorder=6))
    label(ax, 4.2, 4.35, "view = b[1:3]", size=10, mono=True, color=ORANGE, bold=True)
    label(ax, 4.2, 3.75, "une fenêtre posée sur les mêmes cases", size=8.8, color=ORANGE)
    label(ax, 4.2, 3.2, "view[0] = 99  →  b[1] vaut 99", size=9, mono=True, color=INK)
    # the copy
    label(ax, 11.4, 7.5, "c = b[b > 2]", size=10, mono=True, ha="left", color=TEAL, bold=True)
    _tag(ax, 11.85, 5.5, "c", TEAL)
    for k, v in enumerate([3, 4]):
        cell(ax, 12.7 + k * 1.3, 5.0, v, w=1.3, h=1.0, face=LIGHT_TEAL, edge=TEAL, fontsize=11)
    arrow(ax, (8.2, 5.5), (11.3, 5.5), color=TEAL, ls="--", lw=1.4)
    label(ax, 10.4, 5.9, "copie", size=9, color=TEAL)
    label(ax, 13.7, 4.35, "des cases NEUVES", size=9, color=TEAL, bold=True)
    label(ax, 13.7, 3.75, "c[0] = -1 ne touche pas b", size=9, mono=True, color=INK)
    label(ax, 9.7, 1.6, "tranche b[1:3]  →  vue (mémoire partagée)        masque b[b > 2], liste d'indices "
          "b[[0, 3]]  →  copie", size=9.5, color=INK)
    label(ax, 9.7, 0.8, "Dans le doute : .copy()", size=10, color=MUTED, style="italic")
    save(fig, "vue_copie.png")


# ---------------------------------------------------------------------------------------------- 6. broadcasting
def _grid(ax, x, y, values, *, face, edge, ghost=None, w=0.8, fontsize=9):
    """A 2-D grid of cells, lower-left at (x, y), rows top to bottom; ``ghost[i, j]`` draws a dotted copy."""
    n, m = values.shape
    for i in range(n):
        for j in range(m):
            is_ghost = ghost is not None and ghost[i, j]
            cell(ax, x + j * w, y + (n - 1 - i) * w, values[i, j], w=w, h=w,
                 face="white" if is_ghost else face, edge=edge, ls=":" if is_ghost else "-",
                 lw=1.2, fontsize=fontsize, color=MUTED if is_ghost else INK, alpha=1.0)


def _panel_broadcast(ax, A, B, title, *, ok=True, note=True):
    blank(ax, (0, 10.6), (0, 5.2))
    ax.set_title(title, fontsize=10, fontweight="bold", family=MONO, color=INK if ok else BAD)
    a_rows, a_cols = A.shape
    bb = np.atleast_2d(B) if B.ndim == 1 else B
    if ok:
        R = np.broadcast_to(A, np.broadcast_shapes(A.shape, bb.shape)) + 0 * np.zeros(1)
        out = np.broadcast_shapes(A.shape, bb.shape)
        A_full = np.broadcast_to(A, out)
        B_full = np.broadcast_to(bb, out)
        ghost_a = np.ones(out, dtype=bool)
        ghost_a[:A.shape[0], :A.shape[1]] = False
        ghost_b = np.ones(out, dtype=bool)
        ghost_b[:bb.shape[0], :bb.shape[1]] = False
        result = A_full + B_full
        w = 0.72
        top = 4.3
        _grid(ax, 0.2, top - out[0] * w, A_full, face=LIGHT_BLUE, edge=BLUE, ghost=ghost_a, w=w)
        label(ax, 0.2 + out[1] * w / 2, top + 0.3, f"A {A.shape}", size=8.5, color=BLUE, mono=True)
        label(ax, 0.2 + out[1] * w + 0.35, top - out[0] * w / 2, "+", size=14)
        xb = 0.2 + out[1] * w + 0.75
        _grid(ax, xb, top - out[0] * w, B_full, face=LIGHT_ORANGE, edge=ORANGE, ghost=ghost_b, w=w)
        label(ax, xb + out[1] * w / 2, top + 0.3, f"B {B.shape}", size=8.5, color=ORANGE, mono=True)
        label(ax, xb + out[1] * w + 0.35, top - out[0] * w / 2, "=", size=14)
        xr = xb + out[1] * w + 0.75
        _grid(ax, xr, top - out[0] * w, result, face=PAPER, edge=INK, w=w)
        label(ax, xr + out[1] * w / 2, top + 0.3, f"{out}", size=8.5, color=INK, mono=True)
        if note:
            label(ax, 5.3, 0.45, "pointillés : les copies virtuelles (rien n'est recopié en mémoire)", size=7.8,
                  color=MUTED, style="italic")
    else:
        w = 0.72
        _grid(ax, 0.2, 4.3 - a_rows * w, A, face=LIGHT_BLUE, edge=BLUE, w=w)
        label(ax, 0.2 + a_cols * w / 2, 4.6, f"A {A.shape}", size=8.5, color=BLUE, mono=True)
        label(ax, 2.2, 2.85, "+", size=14)
        _grid(ax, 2.7, 4.3 - w, np.atleast_2d(B), face=LIGHT_ORANGE, edge=ORANGE, w=w)
        label(ax, 2.7 + len(B) * w / 2, 4.6, f"B {B.shape}", size=8.5, color=ORANGE, mono=True)
        label(ax, 6.0, 2.85, "✗", size=22, color=BAD, bold=True)
        box(ax, 6.7, 1.7, 2.7, 2.4, face="white", edge=BAD)
        label(ax, 8.05, 3.6, "formes alignées", size=8, color=MUTED)
        label(ax, 8.05, 3.2, "à droite :", size=8, color=MUTED)
        label(ax, 8.05, 2.6, "(4, 2)", size=10, mono=True)
        label(ax, 8.05, 2.1, "   (4,)", size=10, mono=True)
        label(ax, 5.3, 0.9, "2 ≠ 4 et aucun ne vaut 1 → ValueError : operands could not be broadcast",
              size=8, color=BAD)
        label(ax, 5.3, 0.4, "(pour ajouter B à chaque colonne : B[:, None], forme (4, 1))", size=7.8,
              color=MUTED, style="italic")


def fig_broadcasting() -> None:
    A42 = np.arange(1, 9).reshape(4, 2)
    fig, axes = plt.subplots(2, 2, figsize=(wbf.WIDTHS[1], 5.7))
    _panel_broadcast(axes[0, 0], A42, np.array([10, 20]), "(4, 2) + (2,) : B recopié vers le bas")
    _panel_broadcast(axes[0, 1], A42, np.array([[10], [20], [30], [40]]), "(4, 2) + (4, 1) : B recopié vers la droite",
                     note=False)
    _panel_broadcast(axes[1, 0], np.array([[1], [2], [3]]), np.array([[10, 20, 30, 40]]),
                     "(3, 1) + (1, 4) → (3, 4) : double recopie", note=False)
    _panel_broadcast(axes[1, 1], A42, np.array([10, 20, 30, 40]), "(4, 2) + (4,) : interdit", ok=False)
    fig.suptitle("Broadcasting : on aligne les formes à droite ; une taille 1 (ou absente) est étirée",
                 fontsize=11, fontweight="bold")
    fig.subplots_adjust(left=0.01, right=0.99, top=0.9, bottom=0.01, hspace=0.1, wspace=0.05)
    save(fig, "broadcasting.png")


# ---------------------------------------------------------------------------------------------- 7. animation
A_VALUES = np.array([2, 5, 7, 8])
N = len(A_VALUES)
W = 0.9


def _anim_setup(fig):
    axes = fig.subplots(1, 3, width_ratios=[4, 4, 4.6])
    fig.suptitle("a − a[:, None] : (4,) moins (4, 1) donne (4, 4), sans erreur", fontsize=10.5,
                 fontweight="bold")
    return axes


def _anim_draw(axes, t):
    ax_row, ax_col, ax_out = axes
    for ax in axes:
        blank(ax, (-0.3, N * W + 0.3), (-1.4, N * W + 1.2))
    diff = A_VALUES[None, :] - A_VALUES[:, None]            # result[i, j] = a[j] - a[i]
    # phases: 0-1 operands, 2-4 the row copied down, 5-7 the column copied right, 8-23 the cells fill
    rows_copied = int(np.clip(t - 1, 0, N - 1))             # ghost rows under the row a
    cols_copied = int(np.clip(t - 4, 0, N - 1))             # ghost columns right of the column
    filled = int(np.clip(t - 7, 0, N * N))
    top = N * W
    # left panel: a as a row, then its copies downwards
    for i in range(N):
        for j in range(N):
            if i == 0:
                cell(ax_row, j * W, top - W, A_VALUES[j], w=W, h=W, face=LIGHT_BLUE, edge=BLUE, fontsize=10)
            elif i <= rows_copied:
                cell(ax_row, j * W, top - (i + 1) * W, A_VALUES[j], w=W, h=W, face="white", edge=BLUE, ls=":",
                     color=MUTED, fontsize=10)
    label(ax_row, N * W / 2, top + 0.55, "a  (4,)", size=10, mono=True, color=BLUE, bold=True)
    if t >= 2:
        label(ax_row, N * W / 2, -0.55, "la ligne se recopie vers le bas", size=8.5, color=BLUE)
    label(ax_row, N * W + 0.15, top - N * W / 2, "−", size=16, ha="left")
    # middle panel: a[:, None] as a column, then its copies to the right
    for j in range(N):
        for i in range(N):
            if j == 0:
                cell(ax_col, 0, top - (i + 1) * W, A_VALUES[i], w=W, h=W, face=LIGHT_ORANGE, edge=ORANGE,
                     fontsize=10)
            elif j <= cols_copied:
                cell(ax_col, j * W, top - (i + 1) * W, A_VALUES[i], w=W, h=W, face="white", edge=ORANGE,
                     ls=":", color=MUTED, fontsize=10)
    label(ax_col, N * W / 2, top + 0.55, "a[:, None]  (4, 1)", size=10, mono=True, color=ORANGE, bold=True)
    if t >= 5:
        label(ax_col, N * W / 2, -0.55, "la colonne se recopie vers la droite", size=8.5, color=ORANGE)
    label(ax_col, N * W + 0.15, top - N * W / 2, "=", size=16, ha="left")
    # right panel: the result fills up
    for k in range(N * N):
        i, j = divmod(k, N)
        if k < filled:
            cell(ax_out, j * W, top - (i + 1) * W, diff[i, j], w=W, h=W, face=PAPER, edge=INK, fontsize=10,
                 color=INK, bold=(k == filled - 1 and filled < N * N))
        else:
            cell(ax_out, j * W, top - (i + 1) * W, "", w=W, h=W, face="white", edge=MUTED, ls=":")
    label(ax_out, N * W / 2, top + 0.55, "résultat  (4, 4)", size=10, mono=True, color=INK, bold=True)
    if 0 < filled < N * N:
        i, j = divmod(filled - 1, N)
        label(ax_out, N * W / 2, -0.55, f"case ({i}, {j}) : a[{j}] − a[{i}] = {A_VALUES[j]} − {A_VALUES[i]} = "
              f"{diff[i, j]}".replace("-", "−"), size=8.5, mono=True)
    elif filled == N * N:
        label(ax_out, N * W / 2, -0.55, "16 différences : NumPy n'a rien signalé", size=8.5, color=BAD, bold=True)


def anim_broadcasting() -> anim.GifInfo:
    return anim.gif(OUT / "anim_broadcasting.gif", _anim_draw, frames=24, fps=4, hold_last=1.8, size=(720, 300),
                    setup=_anim_setup)


# ---------------------------------------------------------------------------------------------- 8. axis
M = np.array([[1, 5, 2], [4, 0, 6]])


def _matrix_m(ax, x, y, w=1.0):
    _grid(ax, x, y, M, face=LIGHT_BLUE, edge=BLUE, w=w, fontsize=11)
    label(ax, x + 1.5 * w, y + 2 * w + 0.4, "M  (2, 3)", size=10, mono=True, color=BLUE, bold=True)


def fig_axis() -> None:
    fig, ax = plt.subplots(figsize=(wbf.WIDTHS[1], 4.4))
    blank(ax, (0, 15.5), (0, 7.0))
    _matrix_m(ax, 4.0, 3.2)
    # axis=0: squash the rows downwards -> one value per column
    for j in range(3):
        arrow(ax, (4.5 + j, 3.05), (4.5 + j, 1.95), color=ORANGE, lw=2.2)
    row(ax, 4.0, 0.8, M.sum(axis=0), w=1.0, h=1.0, face=LIGHT_ORANGE, edge=ORANGE, fontsize=11)
    label(ax, 5.5, 0.35, "M.sum(axis=0)  →  (3,)", size=9.5, mono=True, color=ORANGE, bold=True)
    label(ax, 1.9, 2.5, "axis=0", size=11, mono=True, color=ORANGE, bold=True)
    label(ax, 1.9, 2.0, "les lignes s'écrasent :", size=8.5, color=ORANGE)
    label(ax, 1.9, 1.6, "l'axe 0 disparaît,", size=8.5, color=ORANGE)
    label(ax, 1.9, 1.2, "une valeur par colonne", size=8.5, color=ORANGE)
    # axis=1: squash the columns to the right -> one value per row
    for i in range(2):
        arrow(ax, (7.15, 4.7 - i), (8.25, 4.7 - i), color=TEAL, lw=2.2)
    column(ax, 8.5, 5.2, M.sum(axis=1), w=1.0, h=1.0, face=LIGHT_TEAL, edge=TEAL, fontsize=11)
    label(ax, 10.0, 5.6, "axis=1", size=11, mono=True, color=TEAL, bold=True, ha="left")
    label(ax, 10.0, 5.1, "les colonnes s'écrasent :", size=8.5, color=TEAL, ha="left")
    label(ax, 10.0, 4.7, "l'axe 1 disparaît,", size=8.5, color=TEAL, ha="left")
    label(ax, 10.0, 4.3, "une valeur par ligne", size=8.5, color=TEAL, ha="left")
    label(ax, 10.0, 3.55, "M.sum(axis=1)  →  (2,)", size=9.5, mono=True, color=TEAL, bold=True, ha="left")
    box(ax, 10.0, 0.6, 5.2, 2.0, face=PAPER, edge=MUTED)
    label(ax, 12.6, 2.1, "sans axis : tout s'écrase", size=9, color=MUTED)
    label(ax, 12.6, 1.5, "M.sum()  →  18", size=9.5, mono=True)
    label(ax, 12.6, 0.95, "keepdims=True garde l'axe, taille 1", size=8, color=MUTED)
    ax.set_title("axis = l'axe qui disparaît", fontsize=11.5, fontweight="bold")
    save(fig, "axis_disparait.png")


# ---------------------------------------------------------------------------------------------- 9. reshape
def _ribbon_grid(ax, x, y, values, w):
    """A grid whose cells 0-2 are blue and 3-5 teal: the eye follows the fold of the ribbon."""
    n, m = values.shape
    for i in range(n):
        for j in range(m):
            v = int(values[i, j])
            cell(ax, x + j * w, y + (n - 1 - i) * w, v, w=w, h=w, face=LIGHT_BLUE if v < 3 else LIGHT_TEAL,
                 edge=BLUE if v < 3 else TEAL, fontsize=10 if w > 0.7 else 9)


def fig_reshape_stack() -> None:
    fig, (left, right) = plt.subplots(1, 2, figsize=(wbf.WIDTHS[1], 4.2), width_ratios=[1.25, 1])
    blank(left, (0, 12.2), (0, 7.4))
    v = np.arange(6)
    _ribbon_grid(left, 0.3, 5.8, v.reshape(1, 6), 0.85)
    label(left, 2.85, 7.0, "v = np.arange(6)  (6,)", size=9.5, mono=True, color=BLUE, bold=True)
    arrow(left, (2.85, 5.6), (2.85, 4.55), color=MUTED, lw=1.4)
    label(left, 4.1, 5.1, "reshape(2, 3)", size=9, mono=True, ha="left", color=INK)
    _ribbon_grid(left, 1.55, 2.6, v.reshape(2, 3), 0.85)
    label(left, 6.2, 3.45, "le même ruban, replié : les couleurs", size=8.8, ha="left")
    label(left, 6.2, 3.0, "suivent, l'ordre de lecture ne change pas", size=8.8, ha="left")
    arrow(left, (2.85, 2.4), (2.85, 1.95), color=MUTED, lw=1.4)
    label(left, 3.4, 2.15, "reshape(3, 2)", size=9, mono=True, ha="left")
    _ribbon_grid(left, 1.55, 0.0, v.reshape(3, 2), 0.6)
    label(left, 7.2, 1.0, "reshape ne déplace rien :", size=8.8, ha="left", color=INK)
    label(left, 7.2, 0.55, "6 éléments restent 6 éléments", size=8.8, ha="left", color=INK)
    left.set_title("reshape replie le ruban", fontsize=10.5, fontweight="bold")

    blank(right, (0, 9.8), (0, 7.4))
    a, b = np.array([1, 2]), np.array([3, 4])
    label(right, 4.9, 7.0, "a = [1, 2]   b = [3, 4]", size=9.5, mono=True)
    label(right, 0.3, 5.9, "np.stack([a, b])", size=9, mono=True, ha="left", color=TEAL, bold=True)
    _grid(right, 0.4, 3.6, np.stack([a, b]), face=LIGHT_TEAL, edge=TEAL, w=0.85, fontsize=10)
    label(right, 2.4, 4.45, "(2, 2) : un axe NOUVEAU,", size=8.8, ha="left", color=TEAL)
    label(right, 2.4, 4.0, "deux feuilles empilées", size=8.8, ha="left", color=TEAL)
    label(right, 0.3, 2.6, "np.concatenate([a, b])", size=9, mono=True, ha="left", color=ORANGE, bold=True)
    row(right, 0.4, 1.2, np.concatenate([a, b]), w=0.85, h=0.85, face=LIGHT_ORANGE, edge=ORANGE)
    label(right, 4.1, 1.62, "(4,) : le MÊME axe, allongé", size=8.8, ha="left", color=ORANGE)
    label(right, 0.3, 0.3, "vstack = stack de lignes ; hstack = concatenate", size=8.3, ha="left", color=MUTED,
          style="italic")
    right.set_title("stack crée un axe, concatenate allonge", fontsize=10.5, fontweight="bold")
    fig.subplots_adjust(left=0.01, right=0.99, top=0.9, bottom=0.02, wspace=0.05)
    save(fig, "reshape_stack.png")


# ---------------------------------------------------------------------------------------------- 10. loc/iloc
DF_INDEX = [10, 11, 12, 13]
DF_COLS = ["species", "island", "mass"]
DF_ROWS = [["Adelie", "Dream", 3600], ["Gentoo", "Biscoe", 5200], ["Adelie", "Torgersen", 3450],
           ["Chinstrap", "Dream", 3700]]


def _dataframe(ax, x, y, *, hl_cells=(), hl_rows=(), hl_cols=(), index_color=MUTED, col_color=MUTED,
               pos_labels=False, mask=None):
    w, h = 1.9, 0.75
    for j, name in enumerate(DF_COLS):
        label(ax, x + 1.2 + j * w + w / 2, y + len(DF_ROWS) * h + 0.45, name, size=9, mono=True, color=col_color,
              bold=(j in hl_cols))
        if pos_labels:
            label(ax, x + 1.2 + j * w + w / 2, y + len(DF_ROWS) * h + 1.0, str(j), size=9, color=ORANGE, bold=True)
    for i, values in enumerate(DF_ROWS):
        yy = y + (len(DF_ROWS) - 1 - i) * h
        label(ax, x + 0.6, yy + h / 2, str(DF_INDEX[i]), size=9, mono=True, color=index_color, bold=(i in hl_rows))
        if pos_labels:
            label(ax, x - 0.2, yy + h / 2, str(i), size=9, color=ORANGE, bold=True)
        if mask is not None:
            keep = mask[i]
            label(ax, x - 0.35, yy + h / 2, "✓" if keep else "✗", size=12, color=GOOD if keep else BAD, bold=True)
        for j, v in enumerate(values):
            hl = (i, j) in hl_cells
            face = LIGHT_ORANGE if hl else ("white" if mask is None or mask[i] else "#eeeeee")
            cell(ax, x + 1.2 + j * w, yy, v, w=w, h=h, face=face, edge=MUTED, lw=0.8, fontsize=9,
                 color=INK if (mask is None or mask[i]) else MUTED, mono=False, bold=hl)


def fig_loc_iloc() -> None:
    fig, axes = plt.subplots(1, 3, figsize=(wbf.WIDTHS[2], 3.9))
    for ax in axes:
        blank(ax, (-0.8, 7.6), (-1.5, 5.4))
    _dataframe(axes[0], 0, 0, hl_cells=[(1, 1)], hl_rows=[1], hl_cols=[1], index_color=BLUE, col_color=BLUE)
    label(axes[0], 3.4, -0.5, 'df.loc[11, "island"]', size=10, mono=True, color=BLUE, bold=True)
    label(axes[0], 3.4, -1.05, "par les ÉTIQUETTES : la valeur de l'index et le nom de la colonne", size=8.3)
    axes[0].set_title("loc = noms", fontsize=10.5, fontweight="bold", color=BLUE)
    _dataframe(axes[1], 0, 0, hl_cells=[(1, 1)], pos_labels=True)
    label(axes[1], 3.4, -0.5, "df.iloc[1, 1]", size=10, mono=True, color=ORANGE, bold=True)
    label(axes[1], 3.4, -1.05, "par les POSITIONS, comme NumPy : 2ᵉ ligne, 2ᵉ colonne", size=8.3)
    axes[1].set_title("iloc = numéros", fontsize=10.5, fontweight="bold", color=ORANGE)
    mask = [r[2] > 3500 for r in DF_ROWS]
    _dataframe(axes[2], 0, 0, mask=mask)
    label(axes[2], 3.4, -0.5, 'df[df["mass"] > 3500]', size=10, mono=True, color=INK, bold=True)
    label(axes[2], 3.4, -1.05, "le masque : une colonne de ✓ / ✗ posée à gauche des lignes", size=8.3)
    axes[2].set_title("masque = garder les ✓", fontsize=10.5, fontweight="bold")
    label(axes[0], 3.4, 4.75, "(l'index vaut 10 à 13 : loc[1] n'existe pas)", size=8, color=MUTED, style="italic")
    fig.subplots_adjust(left=0.01, right=0.99, top=0.9, bottom=0.02, wspace=0.05)
    save(fig, "loc_iloc.png")


# ---------------------------------------------------------------------------------------------- 11. anki
def fig_anki() -> None:
    fig, ax = plt.subplots(figsize=(4.2, 3.0))
    blank(ax, (0, 8), (0, 6))
    _matrix_m(ax, 2.5, 2.4)
    for j in range(3):
        arrow(ax, (3.0 + j, 2.25), (3.0 + j, 1.25), color=ORANGE, lw=2.2)
    row(ax, 2.5, 0.1, ["?", "?", "?"], w=1.0, h=1.0, face=LIGHT_ORANGE, edge=ORANGE, fontsize=11)
    save(fig, "anki_axis.png")

    fig, ax = plt.subplots(figsize=(5.6, 2.2))
    blank(ax, (-0.3, 8.3), (-0.8, 2.6))
    _list_cells(ax, 0.2, selected=(2, 3), boundaries=True)
    save(fig, "anki_tranche.png")

    fig, ax = plt.subplots(figsize=(4.4, 2.6))
    _panel_broadcast(ax, np.arange(1, 9).reshape(4, 2), np.array([10, 20, 30, 40]), "", ok=False)
    for text in list(ax.texts):
        if "ValueError" in text.get_text() or "B[:, None]" in text.get_text():
            text.remove()
    for patch in list(ax.patches):
        if isinstance(patch, FancyBboxPatch):
            patch.remove()
    for text in list(ax.texts):
        if text.get_text() in ("✗", "formes alignées", "à droite :", "(4, 2)", "   (4,)"):
            text.remove()
    label(ax, 6.0, 2.85, "?", size=22, color=INK, bold=True)
    save(fig, "anki_broadcast.png")


def main() -> int:
    wbplot.set_style()
    OUT.mkdir(parents=True, exist_ok=True)
    print(f"Figures of chapter 0A -> {OUT.relative_to(ROOT)}")
    fig_carte()
    fig_noyau()
    fig_tranches()
    fig_etiquettes()
    fig_vue_copie()
    fig_broadcasting()
    fig_axis()
    fig_reshape_stack()
    fig_loc_iloc()
    fig_anki()
    anim_broadcasting()
    return 0


if __name__ == "__main__":
    sys.exit(main())
