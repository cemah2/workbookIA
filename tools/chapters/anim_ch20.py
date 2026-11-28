"""The animations and the new figures of chapter 20 (V5, session 80), called by figures_ch20.py (used by Claude).

- ``anim_dropout.gif`` (A4-08): one mini-batch of three examples, three copies of the same 3-6-6-2 network side by
  side; at each frame (one forward pass in training mode, p = 0.5) other neurons are cut, independently for each
  example, and the surviving activations of the first hidden layer are doubled (× 1/(1 − p)); under each copy, the
  bars of these six activations (outline: without dropout; filled: this pass) and their sum, with the mean of the
  sums over the passes so far, which settles near the sum without dropout; the last frame is ``model.eval()``:
  nothing is cut, no factor.
- ``anim_voie_directe.gif`` (A4-50): a gradient (a bar of height 1) goes back through 30 blocks; without residual
  connections each block multiplies it by a random factor between 0.6 and 0.95 and the bar melts; with them, each
  block multiplies it by 1 + F' (F' between -0.1 and 0.1): the copy that takes the direct path keeps it near 1.
- ``anki_norm_colonne.png``, ``anki_norm_ligne.png``, ``anki_voie_directe.png``: the images of the « image »
  flashcards (which normalization shares its statistics along a column, along a row; which curve has a residual
  connection), without the answer written on them.
None of them uses the numbers of an exercise of the chapter (✏️ 20.3: p = 0.4 on five given activations; ✏️ 20.7:
a constant derivative 0.5 or 0.9, a branch derivative 0.01).
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from wb import anim  # noqa: E402
from wb import plot as wbplot  # noqa: E402

OUT = ROOT / "chapitres" / "ch20_deep_learning" / "figures"
C = wbplot.CATEGORICAL
INK, MUTED = wbplot.TEXT, wbplot.TEXT_MUTED
GREY = "#c4c3bf"
DPI = 110


def num(value: float, digits: int = 2) -> str:
    """A number the French way: 0,25 ; −1,1 ; 2."""
    text = f"{value:.{digits}f}"
    if "." in text:
        text = text.rstrip("0").rstrip(".")
    if text in ("-0", ""):
        text = "0"
    return text.replace(".", ",").replace("-", "−")


# ===================================================================================== dropout
SIZES = [3, 6, 6, 2]
P_DROP = 0.5
N_PASSES = 8


def dropout_data():
    """The fixed activations of the first hidden layer for three examples, and the masks of each pass."""
    rng = np.random.default_rng(2020)
    acts = np.round(rng.uniform(0.2, 1.6, size=(3, 6)), 1)              # three examples, six activations ≥ 0
    masks = rng.random((N_PASSES, 3, 2, 6)) >= P_DROP                   # pass, example, hidden layer, neuron
    return acts, masks


def anim_dropout() -> anim.GifInfo:
    acts, masks = dropout_data()
    scale = 1 / (1 - P_DROP)
    sums = np.array([[float((acts[e] * masks[k, e, 0]).sum() * scale) for e in range(3)] for k in range(N_PASSES)])
    many = np.random.default_rng(2021).random((1000, 3, 6)) >= P_DROP                 # 1 000 more passes
    long_run = (acts[None] * many * scale).sum(axis=2).mean(axis=0)

    def setup(fig):
        fig.set_layout_engine("none")
        axes = []
        for e in range(3):
            left = 0.015 + e * 0.333
            axes.append((fig.add_axes([left, 0.40, 0.30, 0.47]), fig.add_axes([left + 0.035, 0.13, 0.25, 0.22])))
        return axes

    def draw(axes, t):
        fig = axes[0][0].figure
        for txt in list(fig.texts):
            txt.remove()
        evaluating = t == N_PASSES
        if evaluating:
            fig.text(0.5, 0.955, "model.eval() : aucun neurone coupé, aucun facteur", ha="center", va="center",
                     fontsize=12.5, fontweight="bold", color=C[0])
        else:
            fig.text(0.5, 0.955, f"Entraînement, dropout p = 0,5 : passe avant n° {t + 1}", ha="center",
                     va="center", fontsize=12.5, fontweight="bold", color=INK)
        for e, (ax, bx) in enumerate(axes):
            mask = [np.ones(3, bool)] + ([np.ones(6, bool)] * 2 if evaluating else list(masks[t, e])) + [np.ones(2, bool)]
            ax.clear()
            ax.set_xlim(-0.45, 3.45)
            ax.set_ylim(-3.1, 3.2)
            ax.axis("off")
            pos = [[(x, (y - (n - 1) / 2) * 0.95) for y in range(n)] for x, n in enumerate(SIZES)]
            for layer in range(len(SIZES) - 1):
                for i, (x0, y0) in enumerate(pos[layer]):
                    for j, (x1, y1) in enumerate(pos[layer + 1]):
                        alive = mask[layer][i] and mask[layer + 1][j]
                        ax.plot([x0, x1], [y0, y1], color=INK if alive else GREY, lw=0.6 if alive else 0.35,
                                alpha=0.55 if alive else 0.4, zorder=1)
            for layer, column in enumerate(pos):
                for i, (x, y) in enumerate(column):
                    alive = mask[layer][i]
                    hidden = layer in (1, 2)
                    face = (C[1] if not evaluating else C[0]) if hidden else MUTED
                    ax.scatter(x, y, s=150, color=face if alive else "white", edgecolors=INK if alive else GREY,
                               linewidths=1.0, zorder=2)
                    if not alive:
                        ax.plot(x, y, marker="x", color=GREY, ms=6, mew=1.4, zorder=3)
            ax.text(1.5, 3.05, f"exemple {e + 1}", ha="center", va="center", fontsize=10.5, fontweight="bold")
            # the six activations of the first hidden layer: outline = without dropout, filled = this pass
            bx.clear()
            shown = acts[e] if evaluating else acts[e] * masks[t, e, 0] * scale
            xs = np.arange(6)
            bx.bar(xs, shown, width=0.62, color=C[0] if evaluating else C[1], zorder=2)
            bx.bar(xs, acts[e], width=0.62, facecolor="none", edgecolor=INK, lw=1.0, zorder=3)
            bx.set_ylim(0, 3.3)
            bx.set_xlim(-0.6, 5.6)
            bx.set_xticks([])
            bx.set_yticks([0, 1, 2, 3])
            bx.set_yticklabels(["0", "1", "2", "3"], fontsize=7.5)
            bx.tick_params(length=2)
            for side in ("top", "right"):
                bx.spines[side].set_visible(False)
            if evaluating:
                line = f"Σ = {num(acts[e].sum(), 1)} (sans dropout)"
                line2 = f"moyenne sur 1 000 passes : {num(long_run[e], 1)}"
            else:
                line = f"Σ = {num(sums[t, e], 1)} cette passe · sans : {num(acts[e].sum(), 1)}"
                line2 = f"moyenne des {t + 1} passe{'s' if t else ''} : {num(sums[:t + 1, e].mean(), 1)}"
            bx.text(2.5, -0.55, line, ha="center", va="top", fontsize=8.3, family="monospace",
                    transform=bx.transData, clip_on=False)
            bx.text(2.5, -1.25, line2, ha="center", va="top", fontsize=8.3, family="monospace", color=MUTED,
                    transform=bx.transData, clip_on=False)
        fig.text(0.5, 0.375, "1ʳᵉ couche cachée : contour = activation sans dropout ; barre pleine = ce que reçoit la "
                 "couche suivante (0, ou × 2)", ha="center", va="center", fontsize=8.6, color=MUTED)

    return anim.gif(OUT / "anim_dropout.gif", draw, frames=N_PASSES + 1, fps=1.1, hold_last=3.0, size=(720, 400),
                    setup=setup)


# ===================================================================================== the direct path
DEPTH = 30


def residual_factors():
    rng = np.random.default_rng(3142)
    plain = rng.uniform(0.6, 0.95, DEPTH)            # derivative of each ordinary block
    branch = rng.uniform(-0.1, 0.1, DEPTH)           # derivative of each residual branch F
    return plain, 1 + branch


def anim_direct_path() -> anim.GifInfo:
    plain, resid = residual_factors()
    rows = [("sans connexion résiduelle : chaque bloc multiplie par f′ (entre 0,6 et 0,95)", plain, C[1]),
            ("avec : chaque bloc multiplie par 1 + F′ (F′ entre −0,1 et 0,1) ; trait bleu = la voie directe", resid, C[0])]
    frames = list(range(0, DEPTH + 1, 2))

    def setup(fig):
        fig.set_layout_engine("none")
        return [fig.add_axes([0.06, 0.56, 0.9, 0.30]), fig.add_axes([0.06, 0.11, 0.9, 0.30])]

    def draw(axes, t):
        fig = axes[0].figure
        for txt in list(fig.texts):
            txt.remove()
        fig.text(0.5, 0.955, f"Le gradient remonte 30 blocs, de droite à gauche : {t} traversés",
                 ha="center", va="center", fontsize=11.5, fontweight="bold")
        for ax, (label, factors, color) in zip(axes, rows):
            ax.clear()
            ax.set_xlim(0.2, DEPTH + 1.8)
            ax.set_ylim(0, 1.45)
            values = np.concatenate([[1.0], np.cumprod(factors[::-1])])   # after 0, 1, …, 30 blocks
            for k in range(DEPTH):                                         # the blocks, numbered from the input
                ax.add_patch(Rectangle((k + 0.62, 1.30), 0.76, 0.1, facecolor="#f1f0ec", edgecolor=GREY, lw=0.6))
            if factors is resid:
                ax.plot([0.6, DEPTH + 0.4], [1.27, 1.27], color=C[0], lw=1.2)
            ax.bar([DEPTH + 1], [1.0], width=0.7, color=MUTED, zorder=2)              # the gradient that arrives
            for k in range(1, t + 1):                                               # after k blocks: at block 31 − k
                ax.bar([DEPTH + 1 - k], [min(values[k], 1.25)], width=0.7, color=color, zorder=2,
                       alpha=1.0 if k == t else 0.55)
            if t:
                v = values[t]
                ax.text(DEPTH + 1 - t, min(v, 1.25) + 0.05, num(v, 4 if v < 0.01 else 2), ha="center", va="bottom",
                        fontsize=9.5, family="monospace", fontweight="bold", color=INK)
            ax.axhline(1.0, color=MUTED, lw=0.7, ls=(0, (3, 3)), zorder=1)
            ax.set_yticks([0, 0.5, 1.0])
            ax.set_yticklabels(["0", "0,5", "1"], fontsize=8)
            ax.set_xticks([1, 10, 20, 30])
            ax.set_xticklabels(["bloc 1", "10", "20", "30"], fontsize=8)
            for side in ("top", "right"):
                ax.spines[side].set_visible(False)
            ax.set_title(label, fontsize=9.8, loc="left", color=color, pad=4)

    return anim.gif(OUT / "anim_voie_directe.gif", draw, frames=frames, fps=2.6, hold_last=3.0, size=(720, 380),
                    setup=setup)


# ===================================================================================== flashcard images
def _save(fig, name: str) -> None:
    fig.savefig(OUT / name, dpi=DPI, bbox_inches="tight", metadata={"Software": None})
    plt.close(fig)


def anki_images() -> None:
    wbplot.set_style()
    for name, kind in (("anki_norm_colonne.png", "column"), ("anki_norm_ligne.png", "row")):
        n, d = 6, 8
        fig, ax = plt.subplots(figsize=(3.6, 2.9))
        for i in range(n):
            for j in range(d):
                ax.add_patch(Rectangle((j, n - 1 - i), 1, 1, facecolor="white", edgecolor=GREY, lw=0.8))
        if kind == "column":
            ax.add_patch(Rectangle((5, 0), 1, n, facecolor=C[3], alpha=0.45, edgecolor=INK, lw=1.6))
        else:
            ax.add_patch(Rectangle((0, 3), d, 1, facecolor=C[3], alpha=0.45, edgecolor=INK, lw=1.6))
        ax.set_xlim(-0.2, d + 0.2)
        ax.set_ylim(-0.2, n + 0.2)
        ax.set_aspect("equal")
        ax.set_xticks(np.arange(d) + 0.5, [f"f{j + 1}" for j in range(d)], fontsize=7)
        ax.set_yticks(np.arange(n) + 0.5, [f"ex. {n - k}" for k in range(n)], fontsize=7)
        ax.tick_params(length=0)
        for side in ("top", "right", "bottom", "left"):
            ax.spines[side].set_visible(False)
        ax.set_title("Un mini-batch : 6 exemples × 8 features.\nLes cases jaunes partagent une moyenne et une variance.",
                     fontsize=8.5)
        _save(fig, name)
    plain, resid = residual_factors()
    fig, ax = plt.subplots(figsize=(4.4, 2.8))
    layers = np.arange(0, DEPTH + 1)
    ax.plot(layers, np.concatenate([[1], np.cumprod(plain[::-1])]), color=C[1], lw=2, marker="s", ms=3, label="A")
    ax.plot(layers, np.concatenate([[1], np.cumprod(resid[::-1])]), color=C[0], lw=2, marker="o", ms=3, label="B")
    ax.set_yscale("log")
    ax.set_xlabel("blocs traversés en remontant", fontsize=8.5)
    ax.set_ylabel("taille du gradient (log)", fontsize=8.5)
    ax.legend(fontsize=8.5, loc="lower left")
    ax.tick_params(labelsize=7.5)
    ax.set_title("Deux réseaux de 30 blocs : lequel a des connexions résiduelles ?", fontsize=8.8)
    _save(fig, "anki_voie_directe.png")


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    print(anim_dropout())
    print(anim_direct_path())
    anki_images()


if __name__ == "__main__":
    main()
