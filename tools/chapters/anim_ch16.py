"""The visuals of chapter 16 added by the pedagogical pass (session 80, V5, audit A4), called by figures_ch16.py.

- ``anim_passe_avant.gif`` (A4-12): one dense layer on a mini-batch, Z = X @ W + b. A row of X (an example, blue)
  meets a column of W (a neuron, orange) and fills one cell of XW; then the vector b (yellow) is copied onto every
  row (broadcasting) and Z appears. Shapes all different on purpose, (4, 2) @ (2, 3) + (3,) -> (4, 3): a square
  batch would hide a bias added along the wrong axis (the ⚠️ of §16.4).
- ``variance_fan_in.png`` (A4-27): the experiment of §16.4.1 before its proof: the weighted sum z of n_in inputs
  of variance 1, for a FIXED scale U(-0.1, 0.1) (its spread grows with n_in) and for Var(w) = 1/n_in (it does not).
- three Anki images (AMÉLIORATIONS §2.8), drawn with ``wb.widgets.layer_statistics`` (the brick of the notebook's
  manipulation): ``anki_tanh_sature.png``, ``anki_relu_eteint.png``, ``anki_relu_explose.png``.

None of them uses the numbers of an exercise: the exercises use other batches (32, 64, 128 MNIST images), other
weights (✏️ 16.2: (0,2 ; 0,6 ; 0,4), the docstring of dense_forward: [[1, 0, -1], [0,5, 1, 2]]), other widths
(16.22: 784-256x6-10 on MNIST; 16.23: 20 layers of 256 on MNIST) and other gains.
"""

from __future__ import annotations

import numpy as np
from matplotlib import pyplot as plt

from wb import anim
from wb import plot as wbplot
from wb import widgets as wbw

C = wbplot.CATEGORICAL
INK, MUTED = wbplot.TEXT, wbplot.TEXT_MUTED
BLUE, ORANGE, TEAL, YELLOW = C[0], C[1], C[2], C[3]

# ---------------------------------------------------------------------------------------------- the animation
X_A = np.array([[1, 2], [0, 1], [-1, 3], [2, 0]])         # 4 examples (rows), 2 features
W_A = np.array([[2, -1, 0], [1, 1, -2]])                  # 2 inputs, 3 neurons (columns)
B_A = np.array([1, -2, 3])                                # one bias per neuron
XW_A = X_A @ W_A
Z_A = XW_A + B_A

CW, CH = 0.78, 0.62                                       # cell width and height (data units)
X0, Y0 = 0.3, 0.55                                        # bottom-left corner of X
XW0 = 2.75                                                # left of XW (and of W, above it)
B0 = XW0 + 3 * CW + 0.75                                  # left of the copies of b
Z0 = B0 + 3 * CW + 0.75                                   # left of Z
W_Y0 = Y0 + 4 * CH + 0.55                                 # bottom of W


def _num(v) -> str:
    return f"{int(v)}".replace("-", "−")


def _cell(ax, x, y, text, *, face="white", alpha=1.0, edge=MUTED, lw=1.0, bold=False, size=12.5, color=INK):
    ax.add_patch(plt.Rectangle((x, y), CW, CH, facecolor=face, alpha=alpha, edgecolor=edge, lw=lw))
    if text != "":
        ax.text(x + CW / 2, y + CH / 2, text, ha="center", va="center", fontsize=size, color=color,
                fontweight="bold" if bold else "normal", family="monospace")


def _y(row: int) -> float:
    """Bottom of the cell of row `row` (0 at the top) in the grids of 4 rows."""
    return Y0 + (3 - row) * CH


# frames: ("start",), ("cell", i, k), ("all",), ("bias", rows), ("final",)
FRAMES = [("start",), ("cell", 0, 0), ("cell", 0, 1), ("cell", 0, 2), ("all",), ("bias", 1), ("bias", 4),
          ("final",)]


def _draw_passe_avant(ax, t: int) -> None:
    kind = FRAMES[t]
    ax.set_xlim(0, 12.35)
    ax.set_ylim(-0.75, 6.0)
    ax.axis("off")
    ax.set_title("Une couche dense sur un mini-batch : Z = X @ W + b", fontsize=12)
    done = np.zeros((4, 3), dtype=bool)                   # cells of XW already computed
    row = col = None
    if kind[0] == "cell":
        _, row, col = kind
        done[0, :col + 1] = True
    elif kind[0] in ("all", "bias", "final"):
        done[:] = True
    bias_rows = {"bias": kind[1] if kind[0] == "bias" else 0, "final": 4}.get(kind[0], 0)

    # X: one example per row (blue); the current row is lit
    for i in range(4):
        for j in range(2):
            lit = row == i
            _cell(ax, X0 + j * CW, _y(i), _num(X_A[i, j]), face=BLUE if lit else "white", alpha=0.35 if lit else 1,
                  bold=lit)
    ax.text(X0 + CW, Y0 - 0.12, "X : (4, 2)\nun exemple par ligne", ha="center", va="top", fontsize=9.5, color=BLUE)
    # W: one neuron per column (orange), above XW
    for j in range(2):
        for k in range(3):
            lit = col == k
            _cell(ax, XW0 + k * CW, W_Y0 + (1 - j) * CH, _num(W_A[j, k]), face=ORANGE if lit else "white",
                  alpha=0.35 if lit else 1, bold=lit)
    ax.text(XW0 - 0.15, W_Y0 + CH, "W : (2, 3)\nun neurone\npar colonne", ha="right", va="center",
            fontsize=9.5, color=ORANGE)
    # XW (grey frame), filled cell by cell
    for i in range(4):
        for k in range(3):
            current = (i, k) == (row, col)
            _cell(ax, XW0 + k * CW, _y(i), _num(XW_A[i, k]) if done[i, k] else "",
                  face=TEAL if current else "white", alpha=0.35 if current else 1,
                  edge=TEAL if current else MUTED, lw=2.2 if current else 1.0, bold=current)
    ax.text(XW0 + 1.5 * CW, Y0 - 0.12, "X @ W : (4, 3)", ha="center", va="top", fontsize=9.5, color=INK)
    ax.text(XW0 + 3 * CW + 0.37, Y0 + 2 * CH, "+", ha="center", va="center", fontsize=17, color=INK)
    # b (yellow): the vector itself above, its copies row by row below (broadcasting)
    for k in range(3):
        _cell(ax, B0 + k * CW, W_Y0 + 0.5 * CH, _num(B_A[k]), face=YELLOW, alpha=0.45, edge=YELLOW, lw=1.5)
    ax.text(B0 + 1.5 * CW, W_Y0 + 1.5 * CH + 0.12, "b : (3,)", ha="center", va="bottom", fontsize=9.5,
            color=INK)
    for i in range(4):
        for k in range(3):
            copied = i < bias_rows
            _cell(ax, B0 + k * CW, _y(i), _num(B_A[k]) if copied else "", face=YELLOW if copied else "white",
                  alpha=0.3 if copied else 1, edge=YELLOW if copied else "#d9d8d4", lw=1.0,
                  color=INK if copied else MUTED)
    if bias_rows:
        # along the left edge of the copies, so that the arrow never crosses a number
        ax.annotate("", xy=(B0 - 0.12, _y(bias_rows - 1) + 0.05), xytext=(B0 - 0.12, W_Y0 + CH),
                    arrowprops=dict(arrowstyle="->", color="#b07800", lw=1.4))
    ax.text(B0 + 1.5 * CW, Y0 - 0.12, "b recopié\nsur chaque ligne", ha="center", va="top", fontsize=9.5,
            color="#8a6000")
    ax.text(Z0 - 0.37, Y0 + 2 * CH, "=", ha="center", va="center", fontsize=17, color=INK)
    # Z, row by row as b arrives
    for i in range(4):
        for k in range(3):
            shown = i < bias_rows
            _cell(ax, Z0 + k * CW, _y(i), _num(Z_A[i, k]) if shown else "", face=TEAL if shown else "white",
                  alpha=0.25 if shown else 1, bold=shown and kind[0] == "bias" and i == bias_rows - 1)
    ax.text(Z0 + 1.5 * CW, Y0 - 0.12, "Z : (4, 3)\nune ligne par exemple", ha="center", va="top", fontsize=9.5,
            color=INK)

    # the line of the current frame, in monospace
    if kind[0] == "start":
        line = "ligne i de X  ×  colonne k de W  →  case (i, k)"
    elif kind[0] == "cell":
        terms = " + ".join(f"{_num(X_A[row, j])}×{_num(W_A[j, col])}".replace("×−", "×(−") + (")" if W_A[j, col] < 0 else "")
                           for j in range(2))
        line = f"exemple {row + 1} · neurone {col + 1} :  {terms} = {_num(XW_A[row, col])}"
    elif kind[0] == "all":
        line = "4 lignes × 3 colonnes : les 12 sommes pondérées, d'un seul produit"
    elif kind[0] == "bias":
        line = ("le biais du neurone k s'ajoute à la colonne k…" if bias_rows == 1
                else "… de chaque ligne : NumPy recopie b (broadcasting)")
    else:
        line = "(4, 2) @ (2, 3) + (3,)  →  (4, 3)"
    # out of the constrained layout: a longer line must not shrink the grids (the frame of reference stays fixed)
    ax.text(0.3, -0.5, line, fontsize=11.5, family="monospace", color=INK, va="center").set_in_layout(False)
    if kind[0] == "final":
        ax.text(12.3, -0.5, "Z[i, k] = Σⱼ X[i, j]·W[j, k] + b[k]", fontsize=11, color=INK, va="center",
                ha="right").set_in_layout(False)


def anim_passe_avant(out) -> anim.GifInfo:
    return anim.gif(out / "anim_passe_avant.gif", _draw_passe_avant, frames=len(FRAMES), fps=1.25, hold_last=1.6,
                    size=(720, 400))


# ---------------------------------------------------------------------------------------- variance and fan-in
def fig_variance_fan_in(save) -> None:
    """z = Σ w_j x_j for n_in inputs of variance 1: fixed U(-0.1, 0.1) weights vs Var(w) = 1/n_in."""
    rng = np.random.default_rng(1604)
    widths = (10, 100, 1000)
    styles = ((C[2], "-"), (C[0], "--"), (C[1], "-."))
    grid = np.linspace(-6, 6, 121)
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 3.7), sharey=True)
    for ax, fixed in zip(axes, (True, False)):
        for n_in, (colour, ls) in zip(widths, styles):
            x = rng.standard_normal((4000, n_in))
            if fixed:
                w = rng.uniform(-0.1, 0.1, size=(n_in, 1))
            else:
                w = rng.uniform(-1, 1, size=(n_in, 1)) * np.sqrt(3 / n_in)   # U(±√(3/n_in)): variance 1/n_in
            z = (x @ w).ravel()
            density, edges = np.histogram(z, bins=grid, density=True)
            centres = (edges[:-1] + edges[1:]) / 2
            std = float(z.std())
            ax.plot(centres, density, color=colour, ls=ls, lw=2,
                    label=f"$n_{{in}}$ = {n_in} : écart-type {std:.2f}".replace(".", ","))
        ax.set_xlim(-6, 6)
        ax.set_xlabel("somme pondérée z")
        ax.legend(fontsize=8.5, loc="upper right")
    axes[0].set_title("poids de U(−0,1 ; 0,1), quelle que soit la largeur :\nl'écart-type de z grandit comme $\\sqrt{n_{in}}$",
                      fontsize=10)
    axes[1].set_title("poids de variance $1/n_{in}$ (LeCun) :\nla même échelle pour toutes les largeurs", fontsize=10)
    axes[0].set_ylabel("densité")
    fig.tight_layout()
    save(fig, "variance_fan_in.png")


# ---------------------------------------------------------------------------------------------- Anki images
def _strip(fig, spec, stats, lo, hi, colour, label):
    axes = spec.subgridspec(1, len(stats["activations"]), wspace=0.06).subplots()
    bins = np.linspace(lo, hi, 25)
    for layer, (ax, h) in enumerate(zip(axes, stats["activations"])):
        ax.hist(np.clip(h, lo, hi), bins=bins, color=colour)
        ax.set_xlim(lo, hi)
        ax.set_xticks([])
        ax.set_yticks([])
        ax.grid(False)
        ax.set_title(f"{layer + 1}", fontsize=8, pad=2)
        for side in ("top", "right", "left"):
            ax.spines[side].set_visible(False)
    axes[0].set_ylabel(label, rotation=0, ha="right", va="center", fontsize=9)


def anki_images(save) -> None:
    """Three pictures to diagnose (no caption, no answer in the image): saturated tanh, ReLU that fades out,
    ReLU that blows up. Ten layers of width 128 on standard-normal inputs (not MNIST)."""
    cases = [("anki_tanh_sature.png", "tanh", 6.0, (-1.0, 1.0)),
             ("anki_relu_eteint.png", "relu", 1.0, (0.0, 3.0)),
             ("anki_relu_explose.png", "relu", 4.0, (0.0, 3.0))]
    for name, act, gain, (lo, hi) in cases:
        stats = wbw.layer_statistics(gain, act, n_layers=10, width=128, n_samples=400, seed=16)
        fig = plt.figure(figsize=(8.0, 3.6), layout="constrained")
        outer = fig.add_gridspec(2, 1, height_ratios=[1.0, 2.0])
        _strip(fig, outer[0], stats, lo, hi, C[0], "")
        ax = fig.add_subplot(outer[1])
        layers = np.arange(1, 11)
        ax.plot(layers, np.maximum(stats["std"], 1e-12), "o-", color=C[1], ms=5)
        ax.set_yscale("log")
        ax.set_ylim(1e-3, 1e3)
        ax.set_xticks(layers)
        ax.set_xlabel("couche")
        ax.set_ylabel("écart-type des activations")
        fig.suptitle(f"Un réseau de 10 couches, activation {act} : histogrammes par couche, puis écart-type",
                     fontsize=10)
        save(fig, name)
