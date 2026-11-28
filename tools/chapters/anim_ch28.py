"""The animation and the flashcard images of chapter 28 (V7, session 80), called by figures_ch28.py (used by Claude).

- ``anim_transfert_style.gif`` (A6-40): a style transfer started from a noise, images at steps 0, 25, 50, 100, 150, 200, 300, 400, 500: the
  generated image in the middle, the photo and the painting it imitates on the left (they never move), and on the
  right the three weighted terms (content, style, smoothness), each divided by its value at step 0, on a log scale
  without numbers, with the current step marked. The images come from data/precomputed/ch28/transfer.npz
  (tools/chapters/precompute_ch28.py): the photo « china » (CC BY 2.0) and *La Grande Vague* (public domain), a case
  that is none of the notebook's;
- ``anki_pixels.png``: the first and the last image of the same transfer, side by side, without the answer (what
  changed between them, what stayed frozen);
- ``anki_temperatures.png``: one next-word distribution at three temperatures, in shuffled order and without their
  value (rank them).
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
from wb import plot as wbplot  # noqa: E402

OUT = ROOT / "chapitres" / "ch28_creatif" / "figures"
PRE = ROOT / "data" / "precomputed" / "ch28" / "transfer.npz"
C = wbplot.CATEGORICAL
INK, MUTED = wbplot.TEXT, wbplot.TEXT_MUTED
DPI = 110
TERMS = [("contenu", C[0], "-"), ("style", C[1], "--"), ("lissage (TV)", C[2], ":")]


def anim_transfer() -> None:
    data = np.load(PRE)
    frames, terms, every = data["frames"], data["terms"].astype(float), int(data["every"])
    rel = terms / terms[0]
    steps = np.arange(len(terms))
    low = rel.min() / 2

    def setup(fig):
        grid = fig.add_gridspec(2, 3, width_ratios=[0.9, 2.2, 1.6], height_ratios=[1, 1])
        return (fig.add_subplot(grid[0, 0]), fig.add_subplot(grid[1, 0]), fig.add_subplot(grid[:, 1]),
                fig.add_subplot(grid[:, 2]))

    def draw(axes, t):
        ax_c, ax_s, ax_x, ax_l = axes
        for ax, img, title in ((ax_c, data["content"], "contenu (photo)"), (ax_s, data["style"], "style (tableau)")):
            ax.imshow(img)
            ax.set_title(title, fontsize=8.5, color=MUTED)
            ax.axis("off")
        step = t * every
        ax_x.imshow(frames[t])
        ax_x.axis("off")
        ax_x.set_title(f"image générée, pas {step:3d}" if step else "image générée : un bruit, pas 0",
                       fontsize=10, color=INK, family="monospace")
        for k, (name, color, ls) in enumerate(TERMS):
            ax_l.plot(steps, rel[:, k], color=color, ls=ls, lw=1.6, alpha=0.25)
            ax_l.plot(steps[:step + 1], rel[:step + 1, k], color=color, ls=ls, lw=2)
            ax_l.plot([step], [rel[step, k]], "o", color=color, ms=5)
        ax_l.set_yscale("log")
        ax_l.set_ylim(low, 1.6)
        ax_l.set_xlim(0, steps[-1])
        ax_l.set_yticks([])
        ax_l.minorticks_off()
        ax_l.set_xlabel("pas d'optimisation des pixels", fontsize=8.5)
        ax_l.set_title("les trois termes\n(÷ leur valeur au départ)", fontsize=9, color=INK)
        for k, (name, color, _) in enumerate(TERMS):            # labels on the curves, not a legend over them
            ax_l.text(steps[-1] * 0.55, rel[int(len(steps) * 0.55), k] * 1.9, name, color=color, fontsize=8,
                      ha="center", va="bottom")
        ax_l.tick_params(labelsize=8)

    shown = [0, 1, 2, 4, 6, 8, 12, 16, 20]      # the noise images weigh: steps 0, 25, 50, then every 50, then 100
    info = anim.gif(OUT / "anim_transfert_style.gif", draw, frames=[k for k in shown if k < len(frames)], fps=2,
                    hold_last=2.0, size=(720, 330), setup=setup, colors=96)
    print(f"  ({info.n_frames} images)")


def anki_pixels() -> None:
    data = np.load(PRE)
    fig, axes = plt.subplots(1, 2, figsize=(6.4, 2.4))
    for ax, img, title in zip(axes, (data["frames"][0], data["frames"][-1]), ("A", "B")):
        ax.imshow(img)
        ax.axis("off")
        ax.set_title(title, fontsize=11, color=INK)
    fig.savefig(OUT / "anki_pixels.png", dpi=90, bbox_inches="tight")
    plt.close(fig)


def anki_temperatures() -> None:
    logits = np.array([2.4, 2.0, 1.3, 1.1, 0.6, 0.2, -0.1, -0.6])
    order = {"A": 1.0, "B": 3.0, "C": 0.3}         # shuffled: the card asks to rank them
    fig, axes = plt.subplots(1, 3, figsize=(8.0, 2.4), sharey=True)
    for ax, (label, T) in zip(axes, order.items()):
        p = np.exp(logits / T - (logits / T).max())
        p /= p.sum()
        ax.bar(range(len(p)), p, color=C[0])
        ax.set_xticks([])
        ax.set_title(label, fontsize=11, color=INK)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("probabilité", fontsize=9)
    axes[0].yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(
        lambda v, _: f"{v:.1f}".replace(".", ",")))
    fig.savefig(OUT / "anki_temperatures.png", dpi=DPI, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    wbplot.set_style()
    anim_transfer()
    anki_pixels()
    anki_temperatures()


if __name__ == "__main__":
    main()
