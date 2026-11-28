"""The animations and the new figures of chapter 24 (V6, session 80), called by figures_ch24.py (used by Claude).

- ``anim_residuel.gif`` (A5-36): two networks of 20 blocks in a line; the gradient (a bar above each block) goes
  back from the output (right) to the input (left), one block per frame. Without shortcuts each block multiplies it
  by a factor between 0.6 and 0.85 and it melts (≈ 1e-3 at the input); with shortcuts each block multiplies it by
  1 + F'(x), a number close to 1 (between 0.9 and 1.08), because the derivative of y = F(x) + x is 1 on the bridge:
  it is still visible at the input;
- ``anim_sorties_lstm.gif`` (A5-37): a two-layer LSTM unrolled over T = 5 steps; at each step the h_t of the top
  layer drops into ``output``; at the last step h_n and c_n come out (one row per layer); then the same with
  ``bidirectional=True``: a second direction reads from right to left, each cell of ``output`` doubles its width
  (2H) and h_n gets 2L = 4 rows;
- ``carte.png``: the map of the chapter (the five parts of the notebook and what each one builds);
- ``anki_*.png``: the images of the « image » flashcards, without the answer written on them.

None of them uses the numbers of an exercise of the chapter (✏️ 24.4: an LSTM with D = 3, H = 5, L = 2, T = 7,
N = 4; 📄 24.10: the depths of He et al.).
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
from wb import plot as wbplot  # noqa: E402

OUT = ROOT / "chapitres" / "ch24_pytorch_2" / "figures"
C = wbplot.CATEGORICAL
INK, MUTED = wbplot.TEXT, wbplot.TEXT_MUTED
DPI = 110


def fr(x: float, digits: int = 2) -> str:
    return f"{x:.{digits}f}".replace(".", ",").replace("-", "−")


def sci(x: float) -> str:
    """2.3e-04 -> « 2,3 × 10⁻⁴ »."""
    mantissa, exponent = f"{x:.1e}".split("e")
    sup = str.maketrans("-0123456789", "⁻⁰¹²³⁴⁵⁶⁷⁸⁹")
    return f"{mantissa.replace('.', ',')} × 10{str(int(exponent)).translate(sup)}"


# --- anim_residuel.gif ---------------------------------------------------------------------------------------------
N_BLOCKS = 20
_RNG = np.random.default_rng(2416)
PLAIN = _RNG.uniform(0.6, 0.85, N_BLOCKS)            # |dF/dx| of a plain block: below 1
RESID = 1.0 + _RNG.uniform(-0.1, 0.08, N_BLOCKS)     # 1 + dF/dx: the bridge adds 1


def _grads(factors: np.ndarray) -> np.ndarray:
    """g[k] = gradient reaching the input of block k (k = 0 … 19), starting from 1 at the output."""
    g = np.ones(N_BLOCKS + 1)
    for k in range(N_BLOCKS - 1, -1, -1):
        g[k] = g[k + 1] * factors[k]
    return g


G_PLAIN, G_RESID = _grads(PLAIN), _grads(RESID)


def _setup_residual(fig):
    fig.set_layout_engine("none")
    grid = fig.add_gridspec(2, 1, left=0.02, right=0.98, top=0.88, bottom=0.03, hspace=0.3)
    return fig.add_subplot(grid[0]), fig.add_subplot(grid[1])


def _draw_residual(axes, t):
    """t = 0: the gradient is 1 at the output; t = k: it has crossed the k last blocks."""
    reached = N_BLOCKS - min(t, N_BLOCKS)               # the gradient is known for blocks reached … 20
    fig = axes[0].figure
    for txt in list(fig.texts):
        txt.remove()
    fig.text(0.5, 0.95, f"le gradient remonte de la sortie vers l'entrée · {min(t, N_BLOCKS)} blocs traversés",
             ha="center", fontsize=11, color=INK, family="DejaVu Sans Mono")
    for ax, grads, title, bridge in ((axes[0], G_PLAIN, "sans raccourcis : y = F(x)", False),
                                     (axes[1], G_RESID, "avec raccourcis : y = F(x) + x", True)):
        ax.set_xlim(-0.8, N_BLOCKS + 0.6)
        ax.set_ylim(-1.0, 1.75)
        ax.axis("off")
        ax.text(-0.7, 1.55, title, fontsize=10.5, color=INK, ha="left", weight="bold")
        for k in range(N_BLOCKS):
            ax.add_patch(Rectangle((k + 0.1, -0.55), 0.8, 0.4, fc=C[0], ec="white", lw=1))
            if bridge:                                   # the shortcut: under the block, from its input to its output
                ax.add_patch(FancyArrowPatch((k + 0.12, -0.58), (k + 0.88, -0.58), arrowstyle="-|>",
                                             mutation_scale=7, connectionstyle="arc3,rad=0.8", color=C[1], lw=1.1))
        ax.text(N_BLOCKS + 0.15, -0.35, "sortie", fontsize=8, color=MUTED, va="center", rotation=90)
        ax.text(-0.45, -0.35, "entrée", fontsize=8, color=MUTED, va="center", rotation=90)
        ax.plot([0, N_BLOCKS], [0, 0], color=MUTED, lw=0.6)
        ax.plot([0, N_BLOCKS], [1, 1], color=MUTED, lw=0.6, ls=":")
        ax.text(N_BLOCKS + 0.15, 1.0, "1", fontsize=8, color=MUTED, va="center")
        for k in range(reached, N_BLOCKS):             # the gradient at the input of block k
            ax.add_patch(Rectangle((k + 0.2, 0.0), 0.6, grads[k], fc=C[1] if k == reached else C[1] + "88",
                                   ec="none"))
        value = grads[reached]
        shown = fr(value) if value >= 0.01 else sci(value)
        ax.text(min(reached, N_BLOCKS - 1) + 0.5, min(value, 1.25) + 0.12,
                shown, ha="center", fontsize=9, color=INK, family="DejaVu Sans Mono")
    if t >= N_BLOCKS:
        axes[0].text(N_BLOCKS / 2, 1.2, f"à l'entrée : {sci(G_PLAIN[0])} : il a fondu", ha="center", fontsize=10,
                     color=wbplot.BAD)
        axes[1].text(N_BLOCKS / 2, 1.3, f"à l'entrée : {fr(G_RESID[0])} : le pont l'a gardé", ha="center",
                     fontsize=10, color=wbplot.GOOD)


def anim_residual() -> None:
    anim.gif(OUT / "anim_residuel.gif", _draw_residual, frames=N_BLOCKS + 1, fps=4, hold_last=2.5,
             size=(720, 360), setup=_setup_residual, colors=64)


# --- anim_sorties_lstm.gif -----------------------------------------------------------------------------------------
T = 5
CELL_W, LAYER_Y = 1.25, (1.2, 2.4)


def _draw_lstm(ax, t):
    """t = 0 … 4: forward step t + 1; t = 5: h_n, c_n; t = 6 … 10: backward step; t = 11: bidirectional h_n."""
    bidir = t >= 6
    ax.set_xlim(-0.4, T * CELL_W + 4.2)
    ax.set_ylim(-0.5, 4.55)
    ax.axis("off")
    title = "nn.LSTM(…, num_layers=2, batch_first=True)" + (", bidirectional=True" if bidir else "")
    ax.text(-0.3, 4.35, title, fontsize=10, color=INK, family="DejaVu Sans Mono")
    fwd_done = min(t + 1, T) if t <= 5 else T
    bwd_done = min(t - 5, T) if bidir else 0           # number of backward steps done (from the right)
    for s in range(T):
        x = s * CELL_W
        ax.add_patch(FancyBboxPatch((x + 0.2, -0.05), 0.75, 0.45, boxstyle="round,pad=0.02", fc="white", ec=MUTED))
        ax.text(x + 0.575, 0.17, f"x{s + 1}", ha="center", va="center", fontsize=9, color=INK)
        for li, y in enumerate(LAYER_Y):
            active = (s == t and t < T) or (bidir and s == T - bwd_done and t <= 10)
            fc = C[0] if s < fwd_done else "white"
            ax.add_patch(FancyBboxPatch((x + 0.15, y), 0.85, 0.6, boxstyle="round,pad=0.02", fc=fc,
                                        ec=C[1] if active else C[0], lw=2.2 if active else 1))
            ax.text(x + 0.575, y + 0.3, f"couche {li + 1}", ha="center", va="center", fontsize=7.5,
                    color="white" if s < fwd_done else MUTED)
            if s and s < fwd_done:                       # the state h, c goes to the next step
                ax.add_patch(FancyArrowPatch((x - CELL_W + 1.0, y + 0.42), (x + 0.15, y + 0.42), arrowstyle="-|>",
                                             mutation_scale=8, color=C[0], lw=1))
            if bidir and s >= T - bwd_done:
                ax.add_patch(Rectangle((x + 0.15, y - 0.16), 0.85, 0.12, fc=C[2], ec="none"))
                if s < T - 1:                            # the backward state goes to the previous step
                    ax.add_patch(FancyArrowPatch((x + CELL_W + 0.15, y - 0.1), (x + 1.0, y - 0.1), arrowstyle="-|>",
                                                 mutation_scale=8, color=C[2], lw=1))
        # output strip (top): one cell per step, H wide, 2H with bidirectional
        width = 0.85
        if s < fwd_done:
            ax.add_patch(Rectangle((x + 0.15, 3.55), width / (2 if bidir else 1), 0.42, fc=C[0], ec="white"))
        if bidir and s >= T - bwd_done:
            ax.add_patch(Rectangle((x + 0.15 + width / 2, 3.55), width / 2, 0.42, fc=C[2], ec="white"))
        ax.add_patch(Rectangle((x + 0.15, 3.55), width, 0.42, fc="none", ec=MUTED, lw=0.8))
    ax.text(T * CELL_W / 2, 3.2, "output : (N, T, " + ("2H" if bidir else "H") + ") — la couche du haut, à chaque pas",
            ha="center", fontsize=9, color=INK)
    # h_n, c_n panel
    show_final = (t >= 5 and not bidir) or t >= 11
    x0 = T * CELL_W + 0.5
    ax.text(x0 + 1.6, 3.85, "h_n et c_n : (" + ("2L" if bidir else "L") + ", N, H)", ha="center", fontsize=9,
            color=INK)
    rows = ["couche 1", "couche 2"] if not bidir else ["c. 1 →", "c. 1 ←", "c. 2 →", "c. 2 ←"]
    for r, name in enumerate(rows):
        y = 3.35 - r * (0.55 if not bidir else 0.42) - 0.3
        filled = show_final
        color = C[2] if "←" in name else C[0]
        ax.add_patch(Rectangle((x0 + 0.6, y), 1.8, 0.32, fc=color if filled else "white", ec=MUTED, lw=0.8))
        ax.text(x0 + 0.5, y + 0.16, name, ha="right", va="center", fontsize=8, color=INK)
    if show_final:
        ax.text(x0 + 1.5, 0.75 if not bidir else 0.35,
                "le dernier pas\nde CHAQUE couche" if not bidir else "chaque couche,\ndans les deux sens",
                ha="center", fontsize=8.5, color=MUTED)
    step = (f"pas {t + 1} → : h_{t + 1} de la couche 2 entre dans output" if t < T else
            "dernier pas : h_n et c_n sortent, une ligne par couche" if t == 5 else
            f"sens ← : pas {T - bwd_done + 1}, l'autre moitié de chaque case" if t <= 10 else
            "output double de largeur, h_n a 2L lignes")
    ax.text(-0.3, -0.42, step, fontsize=9, color=C[1], family="DejaVu Sans Mono")


def anim_lstm_outputs() -> None:
    anim.gif(OUT / "anim_sorties_lstm.gif", _draw_lstm, frames=12, fps=2, hold_last=1.5, size=(720, 380),
             colors=64)


# --- carte.png: the map of the chapter -----------------------------------------------------------------------------
def figure_map() -> None:
    parts = [("A", "améliorer\nun MLP", "taille de batch,\ncapacité, dropout,\njournal"),
             ("B", "scikit-learn", "estimateur maison,\nvalidation croisée,\nrecherche"),
             ("C", "CNN\nCIFAR-10", "stride, batchnorm,\naugmentation"),
             ("D", "séries\net LSTM", "fenêtres, RMSE,\noutput et h_n"),
             ("E", "au-delà de\nSequential", "branches, bloc\nrésiduel, défi")]
    fig, ax = plt.subplots(figsize=(10.5, 2.7))
    for i, (key, name, what) in enumerate(parts):
        x = 2.1 * i
        ax.add_patch(FancyBboxPatch((x, 1.0), 1.7, 1.15, boxstyle="round,pad=0.05", fc=C[0] if i < 2 else
                                    (C[1] if i < 4 else C[2]), ec="none"))
        ax.text(x + 0.85, 1.58, f"{key} · {name}", ha="center", va="center", fontsize=9.5, color="white",
                weight="bold")
        ax.text(x + 0.85, 0.45, what, ha="center", va="center", fontsize=8.3, color=INK)
        if i:
            ax.add_patch(FancyArrowPatch((x - 0.37, 1.58), (x - 0.05, 1.58), arrowstyle="-|>", mutation_scale=12,
                                         color=MUTED))
    ax.text(1.9, 2.5, "régler un réseau", ha="center", fontsize=9, color=C[0])
    ax.text(6.1, 2.5, "les deux familles d'architectures", ha="center", fontsize=9, color=C[1])
    ax.text(9.25, 2.5, "les graphes", ha="center", fontsize=9, color=C[2])
    ax.set_xlim(-0.2, 10.4)
    ax.set_ylim(-0.15, 2.75)
    ax.axis("off")
    fig.savefig(OUT / "carte.png", dpi=DPI, bbox_inches="tight")
    plt.close(fig)


# --- anki images ---------------------------------------------------------------------------------------------------
def anki_augmentation() -> None:
    """Four versions of one CIFAR-10 photo, lettered, without saying which one is implausible."""
    import torch
    from torchvision.transforms import v2

    import wb.datasets as wbd

    X, y = wbd.load_cifar10("train", seed=None)
    index = int(np.flatnonzero(y == wbd.CIFAR10_CLASSES.index("automobile"))[3])
    image = torch.from_numpy(X[index]).permute(2, 0, 1)
    torch.manual_seed(7)
    steps = [("A", v2.RandomHorizontalFlip(p=1.0)), ("B", v2.RandomCrop(32, padding=4)),
             ("C", v2.RandomVerticalFlip(p=1.0)), ("D", v2.ColorJitter(brightness=(1.3, 1.3)))]
    fig, axes = plt.subplots(1, 4, figsize=(6.4, 1.9))
    for ax, (letter, tf) in zip(axes, steps):
        ax.imshow(tf(image).permute(1, 2, 0).numpy(), interpolation="nearest")
        ax.set_title(letter, fontsize=11, color=INK)
        ax.set_xticks([])
        ax.set_yticks([])
    fig.savefig(OUT / "anki_augmentation.png", dpi=DPI, bbox_inches="tight")
    plt.close(fig)


def anki_block() -> None:
    """A block with a bridge, without its equation."""
    fig, ax = plt.subplots(figsize=(3.2, 3.4))
    for k, text in enumerate(["conv 3 × 3, BN, ReLU", "conv 3 × 3, BN"]):
        ax.add_patch(FancyBboxPatch((0.6, 1.2 + k), 2.8, 0.6, boxstyle="round,pad=0.02", fc=C[0], ec="none"))
        ax.text(2.0, 1.5 + k, text, ha="center", va="center", fontsize=9, color="white")
    ax.add_patch(FancyBboxPatch((1.0, 0.2), 2.0, 0.5, boxstyle="round,pad=0.02", fc="white", ec=MUTED))
    ax.text(2.0, 0.45, "x", ha="center", va="center", fontsize=10)
    ax.add_patch(plt.Circle((2.0, 3.55), 0.22, fc="white", ec=INK, lw=1.4))
    ax.text(2.0, 3.55, "+", ha="center", va="center", fontsize=13)
    for a, b in [((2.0, 0.7), (2.0, 1.2)), ((2.0, 1.8), (2.0, 2.2)), ((2.0, 2.8), (2.0, 3.33)),
                 ((2.0, 3.77), (2.0, 4.3))]:
        ax.add_patch(FancyArrowPatch(a, b, arrowstyle="-|>", mutation_scale=12, color=INK))
    ax.add_patch(FancyArrowPatch((3.0, 0.45), (2.22, 3.55), arrowstyle="-|>", mutation_scale=12, color=C[1],
                                 connectionstyle="arc3,rad=0.55", lw=1.8))
    ax.text(2.0, 4.45, "y = ?", ha="center", fontsize=10)
    ax.set_xlim(0.3, 4.4)
    ax.set_ylim(0, 4.8)
    ax.set_aspect("equal")
    ax.axis("off")
    fig.savefig(OUT / "anki_bloc.png", dpi=DPI, bbox_inches="tight")
    plt.close(fig)


def anki_lstm_outputs() -> None:
    """The last frame of anim_sorties_lstm without the shapes: the flashcard asks for them."""
    fig, ax = plt.subplots(figsize=(7.2, 3.8))          # the size of the GIF (720 x 380 px at 100 dpi)
    _draw_lstm(ax, 11)
    x_panel = T * CELL_W + 0.3
    for text in list(ax.texts):
        if any(key in text.get_text() for key in ("(N, T", "h_n et c_n", "output double", "chaque couche", "c. ")):
            text.remove()
    for patch in list(ax.patches):
        if patch.get_x() > x_panel if hasattr(patch, "get_x") else False:
            patch.remove()
    ax.text(T * CELL_W / 2, 3.2, "output : ?", ha="center", fontsize=10, color=INK)
    ax.text(x_panel + 1.9, 2.2, "h_n : ?", ha="center", fontsize=10, color=INK)
    fig.savefig(OUT / "anki_sorties_lstm.png", dpi=100, bbox_inches="tight")
    plt.close(fig)


def anki_search() -> None:
    """A 3 x 3 grid (A) and 9 random draws (B) on two hyperparameters, without saying which one matters."""
    rng = np.random.default_rng(2631)                 # a draw whose nine values of hyperparameter 1 stay apart
    grid = np.array([(a, b) for a in (0.2, 0.5, 0.8) for b in (0.2, 0.5, 0.8)])
    draws = rng.uniform(0.05, 0.95, size=(9, 2))
    fig, axes = plt.subplots(1, 2, figsize=(5.6, 2.8), sharey=True)
    for ax, points, letter in ((axes[0], grid, "A"), (axes[1], draws, "B")):
        ax.scatter(points[:, 0], points[:, 1], s=36, color=C[0], zorder=3)
        for x in points[:, 0]:
            ax.plot([x, x], [-0.02, 0.04], color=C[1], lw=2)
        ax.set_title(letter, fontsize=12, color=INK)
        ax.set_xlim(0, 1)
        ax.set_ylim(-0.02, 1)
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_xlabel("hyperparamètre 1")
    axes[0].set_ylabel("hyperparamètre 2")
    fig.savefig(OUT / "anki_recherche.png", dpi=DPI, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    wbplot.set_style()
    anim_residual()
    anim_lstm_outputs()
    wbplot.set_style()
    figure_map()
    anki_augmentation()
    anki_block()
    anki_lstm_outputs()
    anki_search()


if __name__ == "__main__":
    main()
