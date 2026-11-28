"""The animations and the flashcard images of chapter 27 (V7), called by figures_ch27.py (used by Claude).

- ``anim_gan_1d.gif``: a toy GAN learns N(-2 ; 0.7²). Left, the histogram of the real numbers (blue, fixed), the
  histogram of 2 000 generated numbers (orange) and the discriminator D(x) (dashed, right axis); right, the loss of D
  (mean of the last 25 steps) against the epochs, with the level 2 ln 2. The fakes slide towards the reals, overshoot,
  stretch, come back; D(x) flattens to ½; the loss settles on 1,386 and no longer moves while the histogram still does;
- ``anim_effondrement.gif``: a ring of 8 narrow gaussians; left, a plain discriminator: the generated cloud sits on
  ONE mode and jumps from mode to mode every few hundred steps (it goes round the ring); right, the same GAN whose
  discriminator also sees the standard deviation of the mini-batch: after a while it covers the eight modes;
- ``anki_dstar.png``, ``anki_anneau.png``: the images of the two « image » flashcards, without their answers.

They read data/precomputed/ch27/ (precompute_ch27.py) and never train anything. None of them uses the numbers of an
exercise of the chapter (27.12-27.17: N(4 ; 1.25²); 27.24: a ring of radius 2, std 0.05).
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

OUT = ROOT / "chapitres" / "ch27_gan" / "figures"
PRE = ROOT / "data" / "precomputed" / "ch27"
C = wbplot.CATEGORICAL
INK, MUTED = wbplot.TEXT, wbplot.TEXT_MUTED
DPI = 110
LN4 = 2 * np.log(2)
MONO = {"family": "monospace", "fontsize": 9.5}


def fr(x: float, digits: int = 2) -> str:
    return f"{x:.{digits}f}".replace(".", ",").replace("-", "−")


# --- anim_gan_1d.gif -------------------------------------------------------------------------------------------------
def _setup_1d(fig):
    grid = fig.add_gridspec(1, 2, width_ratios=[2.1, 1.0])
    left = fig.add_subplot(grid[0, 0])
    return left, left.twinx(), fig.add_subplot(grid[0, 1])


def anim_gan_1d() -> None:
    d = np.load(PRE / "gan1d.npz")
    grid, data, fakes, d_grid = d["grid"], d["data"], d["fakes"], d["d_grid"]
    loss_d, epochs = d["loss_d"], d["epochs"]
    bins = np.linspace(-5.0, 2.0, 57)

    def draw(axes, t):
        ax, ax_d, ax_l = axes
        ax.hist(data, bins=bins, density=True, color=C[0], alpha=0.45, label="vrais : N(−2 ; 0,7²)")
        ax.hist(fakes[t], bins=bins, density=True, color=C[1], alpha=0.6, label="faux : G(z)")
        ax.set_xlim(-5, 2)
        ax.set_ylim(0, 1.5)
        ax.set_xticks([-5, -4, -3, -2, -1, 0, 1, 2], ["−5", "−4", "−3", "−2", "−1", "0", "1", "2"])
        ax.set_yticks([0, 0.5, 1, 1.5], ["0", "0,5", "1", "1,5"])
        ax.set_ylabel("densité")
        ax.set_xlabel("x")
        ax.legend(loc="upper left", fontsize=8.5, frameon=False)
        ax_d.plot(grid, d_grid[t], color=C[2], lw=2, ls="--")
        ax_d.axhline(0.5, color=MUTED, lw=1, ls=":")
        ax_d.set_ylim(0, 1.05)
        ax_d.set_yticks([0, 0.5, 1], ["0", "½", "1"])
        ax_d.set_ylabel("D(x)  (tirets)", color=C[2])
        ax_d.grid(False)
        ax.set_title(f"epoch {fr(float(epochs[t]), 1)} · moyenne {fr(float(fakes[t].mean()))} · "
                     f"écart-type {fr(float(fakes[t].std()))}", fontsize=10, **{"family": "monospace"})
        ax_l.plot(epochs[:t + 1], loss_d[:t + 1], color=C[0], lw=1.6)
        ax_l.plot(epochs[t], loss_d[t], "o", color=C[1], ms=7)
        ax_l.axhline(LN4, color=MUTED, lw=1, ls=":")
        ax_l.text(12, LN4 + 0.012, "2 ln 2 ≈ 1,386", ha="right", va="bottom", fontsize=8.5, color=MUTED)
        ax_l.set_xlim(0, 12.3)
        ax_l.set_ylim(1.2, 1.5)
        ax_l.set_xticks([0, 4, 8, 12], ["0", "4", "8", "12"])
        ax_l.set_yticks([1.2, 1.3, 1.4, 1.5], ["1,2", "1,3", "1,4", "1,5"])
        ax_l.set_xlabel("epoch")
        ax_l.set_title(f"loss de D : {fr(float(loss_d[t]), 3)}", fontsize=10, **{"family": "monospace"})

    anim.gif(OUT / "anim_gan_1d.gif", draw, frames=len(epochs), fps=3, hold_last=2.0, size=(720, 330),
             setup=_setup_1d, colors=96)


# --- anim_effondrement.gif -------------------------------------------------------------------------------------------
def _centers(k: int, radius: float) -> np.ndarray:
    a = 2 * np.pi * np.arange(k) / k
    return radius * np.stack([np.cos(a), np.sin(a)], axis=1)


def modes_covered(points: np.ndarray, centers: np.ndarray, radius: float = 0.25, share: float = 0.02) -> int:
    dist = np.linalg.norm(points[:, None, :] - centers[None, :, :], axis=2)
    near, good = dist.argmin(axis=1), dist.min(axis=1) < radius
    counts = np.bincount(near[good], minlength=len(centers)) / len(points)
    return int((counts > share).sum())


def _setup_ring(fig):
    axes = fig.subplots(1, 2)
    return axes


def anim_ring() -> None:
    r = np.load(PRE / "ring.npz")
    centers = _centers(int(r["k"]), float(r["radius"]))
    data, steps = r["data"], r["steps"]
    runs = (("D seul", r["plain"].astype(np.float32)),
            ("D + écart-type du mini-batch", r["mbstd"].astype(np.float32)))

    def draw(axes, t):
        for ax, (name, shots) in zip(axes, runs):
            ax.scatter(*data.T, s=8, color=C[0], alpha=0.5, linewidths=0)
            ax.scatter(*shots[t].T, s=5, color=C[1], alpha=0.55, linewidths=0)
            ax.set_xlim(-2.2, 2.2)
            ax.set_ylim(-2.1, 2.1)
            ax.set_xticks([])
            ax.set_yticks([])
            n = modes_covered(shots[t], centers)
            ax.set_title(f"{name}\nmodes couverts : {n} / 8", fontsize=10)
        plt.gcf().suptitle(f"pas {int(steps[t]):5d}".replace(",", " "), fontsize=11, fontweight="bold",
                           family="monospace")

    anim.gif(OUT / "anim_effondrement.gif", draw, frames=len(steps), fps=3.5, hold_last=2.0, size=(640, 360),
             setup=_setup_ring, colors=64)


# --- flashcard images ------------------------------------------------------------------------------------------------
def _gauss(x, mu, sigma):
    return np.exp(-0.5 * ((x - mu) / sigma) ** 2) / (sigma * np.sqrt(2 * np.pi))


def anki_dstar() -> None:
    """Two densities and three marked points A, B, C (the back says where D* is above or below ½)."""
    x = np.linspace(-4, 6, 500)
    p_data, p_g = _gauss(x, 0.0, 1.0), _gauss(x, 2.0, 1.0)
    fig, ax = plt.subplots(figsize=(5.6, 2.8))
    ax.plot(x, p_data, color=C[0], lw=2, label="$p_{\\mathrm{data}}$")
    ax.plot(x, p_g, color=C[1], lw=2, ls="--", label="$p_g$")
    for name, xv in (("A", -1.0), ("B", 1.0), ("C", 3.0)):
        ax.axvline(xv, color=MUTED, lw=1, ls=":")
        ax.text(xv, 0.43, name, ha="center", fontsize=12, fontweight="bold", color=INK)
    ax.set_ylim(0, 0.47)
    ax.set_yticks([])
    ax.set_xticks([-4, -2, 0, 2, 4, 6], ["−4", "−2", "0", "2", "4", "6"])
    ax.legend(fontsize=9, frameon=False, loc="upper right")
    fig.tight_layout()
    fig.savefig(OUT / "anki_dstar.png", dpi=DPI)
    plt.close(fig)


def anki_anneau() -> None:
    """The data (8 groups) and the samples of a generator stuck on one group (a frame of the plain run)."""
    r = np.load(PRE / "ring.npz")
    shots = r["plain"].astype(np.float32)
    t = int(np.flatnonzero(r["steps"] == 2000)[0])
    fig, axes = plt.subplots(1, 2, figsize=(5.6, 2.9))
    axes[0].scatter(*r["data"].T, s=3, color=C[0], alpha=0.4, linewidths=0)
    axes[0].set_title("données", fontsize=10)
    axes[1].scatter(*r["data"].T, s=3, color=MUTED, alpha=0.25, linewidths=0)
    axes[1].scatter(*shots[t].T, s=4, color=C[1], alpha=0.5, linewidths=0)
    axes[1].set_title("600 échantillons du générateur\n(en gris : les données)", fontsize=9.5)
    for ax in axes:
        ax.set_xlim(-2.2, 2.2)
        ax.set_ylim(-2.1, 2.1)
        ax.set_xticks([])
        ax.set_yticks([])
    fig.tight_layout()
    fig.savefig(OUT / "anki_anneau.png", dpi=DPI)
    plt.close(fig)


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    wbplot.set_style()
    anim_gan_1d()
    anim_ring()
    anki_dstar()
    anki_anneau()
    return 0


if __name__ == "__main__":
    sys.exit(main())
