"""The animations and the new figures of chapter B5 (V7), called by figures_chB5.py (used by Claude).

- ``anim_bruiter_debruiter.gif`` (§205.1): two rows. Top, *détruire*: a training digit of MNIST and the 2-D spiral of
  ``chaine.png`` drown in the noise of the closed form, x = sqrt(ᾱ) x₀ + sqrt(1 − ᾱ) ε, while a bar on the right shows ᾱ
  going down; the levels are values of ᾱ, never step numbers of a schedule, and no SNR is written (B5.3 sets a
  readability convention on the SNR, which the 🔮 B5.13 puts to the test). Bottom,
  *reconstruire*: from pure noise, the reference U-Net of the notebook (``wb.diffusion.reference_model``, fast mode,
  T = 400) samples by DDPM; for four of its sixteen draws (``data/precomputed/chB5/reverse.npz``), x_t on the left and
  its estimate x̂₀ on the right, side by side: x̂₀ blurred, then sharp, while x_t is still noisy. A pause at both ends;
- ``anim_trajectoires.gif`` (§205.5): the reverse trajectories of ``ddpm_ddim.png`` drawn point by point, DDPM (1 000
  stochastic steps, two draws from the same starts) next to DDIM (50 deterministic steps), with the *exact* noise
  predictor of the Gaussian mixture of the sheet (no network); both advance by the same fraction of the chain;
- ``pas_ddpm.png`` (§205.5, « Un pas à la main »): one DDPM step on an axis: x_t = 0,3253, the estimate x̂₀ = 0,5521, the
  mean of the posterior as a barycentre 0,40 x̂₀ + 0,60 x_t = 0,4165 (the numbers of the sheet), the small Gaussian of
  σ = 0,2228 around it and the draw z = 1,2 → 0,6838;
- ``anki_xt_x0.png``, ``anki_trajectoires.png``: the images of the « image » flashcards, without their answer.

None of them uses the numbers of an exercise of 02_exercices.md (✏️ B5.4 and B5.5 work on the schedule T = 4,
β from 0,05 to 0,35; the fiche's step uses T = 5, β from 0,02 to 0,10).
"""

from __future__ import annotations

import math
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

OUT = ROOT / "chapitres" / "b5_diffusion" / "figures"
PRE = ROOT / "data" / "precomputed" / "chB5"
C = wbplot.CATEGORICAL
BLUE, ORANGE, TEAL, YELLOW = C[0], C[1], C[2], C[3]
INK, MUTED = wbplot.TEXT, wbplot.TEXT_MUTED
PALE = "#f0efec"
DPI = 110


def fr(x: float, digits: int = 2) -> str:
    return f"{x:.{digits}f}".replace(".", ",").replace("-", "−")


def save(fig, name: str) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / name, dpi=DPI, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def mosaic(images: np.ndarray, ncol: int, pad: int = 2) -> np.ndarray:
    """A grid of 28 × 28 uint8 images with a white border, as a float array in [0, 1]."""
    n = len(images)
    nrow = math.ceil(n / ncol)
    out = np.ones((nrow * (28 + pad) + pad, ncol * (28 + pad) + pad))
    for i, img in enumerate(images):
        r, c = divmod(i, ncol)
        out[pad + r * (28 + pad):pad + r * (28 + pad) + 28, pad + c * (28 + pad):pad + c * (28 + pad) + 28] = img / 255
    return out


# --- 1. bruiter, débruiter ----------------------------------------------------------------------------------------
FWD_LEVELS = [1.0, 0.9, 0.7, 0.5, 0.3, 0.15, 0.04, 0.0]
REV_FRAMES = [0, 2, 4, 5, 6, 7, 8, 9, 10, 12]   # ten of the thirteen recorded states
PICK = [2, 1, 5, 0]                         # four of the sixteen draws of reverse.npz


def _bruiter_data():
    from figures_chB5 import spiral                     # the spiral of chaine.png
    from wb import diffusion as wbd

    digit = wbd.image_subset("mnist", 500).images[37, 0].double().numpy()      # one training digit, in [-1, 1]
    rng = np.random.default_rng(3)
    cloud = spiral(900, rng)
    eps_cloud = rng.standard_normal(cloud.shape)
    eps_digit = np.random.default_rng(5530).standard_normal(digit.shape)
    rev = np.load(PRE / "reverse.npz")
    return {"digit": digit, "eps_digit": eps_digit, "cloud": cloud, "eps_cloud": eps_cloud,
            "xt": rev["xt"][PICK], "x0hat": rev["x0hat"][PICK], "ab_rev": rev["alpha_bars"],
            "steps": rev["steps"]}


def _bruiter_frames(data) -> list:
    """("fwd", k) for the forward levels, ("rev", k) for the recorded reverse states; pauses at both ends."""
    fwd = [("fwd", k) for k in range(len(FWD_LEVELS))]
    rev = [("rev", k) for k in REV_FRAMES]
    return [fwd[0]] + fwd + [fwd[-1]] + rev


def _bruiter_setup(fig):
    ax = {
        "digit": fig.add_axes([0.05, 0.53, 0.19, 0.34]),
        "cloud": fig.add_axes([0.29, 0.53, 0.19, 0.34]),
        "xt": fig.add_axes([0.05, 0.06, 0.19, 0.34]),
        "x0": fig.add_axes([0.29, 0.06, 0.19, 0.34]),
        "bar": fig.add_axes([0.645, 0.10, 0.045, 0.74]),
        "text": fig.add_axes([0.72, 0.06, 0.28, 0.82]),
    }
    return ax


def _draw_bruiter(ax, frame, data):
    phase, k = frame
    if phase == "fwd":
        ab = FWD_LEVELS[k]
    else:
        ab = float(data["ab_rev"][k])
    fig = ax["digit"].figure
    # top row: the forward process (frozen at pure noise during the reverse phase)
    ab_top = ab if phase == "fwd" else 0.0
    alpha_top = 1.0 if phase == "fwd" else 0.35
    img = math.sqrt(ab_top) * data["digit"] + math.sqrt(1 - ab_top) * data["eps_digit"]
    ax["digit"].imshow(np.clip((img + 1) / 2, 0, 1), cmap="gray", vmin=0, vmax=1, alpha=alpha_top, interpolation="nearest")
    pts = math.sqrt(ab_top) * data["cloud"] + math.sqrt(1 - ab_top) * data["eps_cloud"]
    ax["cloud"].scatter(pts[:, 0], pts[:, 1], s=1.6, color=BLUE, alpha=0.55 * alpha_top, lw=0)
    ax["cloud"].set_xlim(-3.6, 3.6)
    ax["cloud"].set_ylim(-3.6, 3.6)
    ax["cloud"].set_aspect("equal")
    for a in (ax["digit"], ax["cloud"]):
        a.set_xticks([])
        a.set_yticks([])
    fig.text(0.05, 0.955, "1 · détruire (fixé, gratuit) : on ajoute du bruit", fontsize=10.5, fontweight="bold",
             color=ORANGE if phase == "fwd" else MUTED)
    fig.text(0.05, 0.895, "un chiffre et un nuage en spirale", fontsize=8.5, color=MUTED)
    # bottom row: the reverse process of the trained U-Net
    fig.text(0.05, 0.475, "2 · reconstruire (appris) : un U-Net entraîné", fontsize=10.5, fontweight="bold",
             color=TEAL if phase == "rev" else MUTED)
    fig.text(0.05, 0.42, "part du bruit pur ; à gauche $\\mathbf{x}_t$, à droite son estimation $\\hat{\\mathbf{x}}_0$", fontsize=8.5,
             color=MUTED)
    for name, key in (("xt", "xt"), ("x0", "x0hat")):
        a = ax[name]
        if phase == "rev":
            a.imshow(mosaic(data[key][:, k], 2), cmap="gray", vmin=0, vmax=1, interpolation="nearest")
        else:
            a.add_patch(plt.Rectangle((0, 0), 1, 1, transform=a.transAxes, color=PALE))
            a.text(0.5, 0.5, "phase 2", ha="center", va="center", transform=a.transAxes, color=MUTED, fontsize=9)
        a.set_xticks([])
        a.set_yticks([])
        for s in a.spines.values():
            s.set_visible(False)
    ax["xt"].set_xlabel("$\\mathbf{x}_t$ (encore bruité)", fontsize=8.5, labelpad=2)
    ax["x0"].set_xlabel("$\\hat{\\mathbf{x}}_0$ (ce que le réseau devine)", fontsize=8.5, labelpad=2)
    # the bar of alpha_bar
    b = ax["bar"]
    b.add_patch(plt.Rectangle((0, 0), 1, 1, color=PALE))
    b.add_patch(plt.Rectangle((0, 0), 1, ab, color=BLUE))
    b.set_xlim(0, 1)
    b.set_ylim(0, 1)
    b.set_xticks([])
    b.set_yticks([0, 0.5, 1])
    b.set_yticklabels(["0", "0,5", "1"], fontsize=8)
    b.set_title("$\\bar\\alpha$", fontsize=11)
    # the text panel
    t = ax["text"]
    t.axis("off")
    t.set_xlim(0, 1)
    t.set_ylim(0, 1)
    t.text(0.0, 0.92, f"ᾱ = {fr(ab, 4 if 0.99 < ab < 1 else 3)}", fontsize=11, family="monospace", color=INK)
    t.text(0.0, 0.83, f"part de l'image √ᾱ = {fr(math.sqrt(ab), 2)}", fontsize=9, color=MUTED)
    t.text(0.0, 0.76, f"part du bruit √(1 − ᾱ) = {fr(math.sqrt(1 - ab), 2)}", fontsize=9, color=MUTED)
    if phase == "fwd":
        lines = ["Un seul calcul par niveau :", "la forme fermée, sans réseau.", "",
                 "À ᾱ = 0, il ne reste que", "du bruit : le même, quelle", "que soit l'image de départ."]
        col = ORANGE
    else:
        passes = int(400 - data["steps"][k])
        lines = [f"passes du réseau : {passes} / 400", "", "x̂₀ se précise bien avant", "que x_t soit net : chaque pas",
                 "estime l'image propre, puis", "revient un peu vers elle."]
        col = TEAL
    for i, line in enumerate(lines):
        t.text(0.0, 0.58 - 0.085 * i, line, fontsize=9.3, color=col if i == 0 else INK)


def anim_bruiter_debruiter() -> None:
    data = _bruiter_data()
    frames = _bruiter_frames(data)
    anim.gif(OUT / "anim_bruiter_debruiter.gif", lambda ax, f: _draw_bruiter(ax, f, data), frames=frames, fps=2.4,
             hold_last=2.5, size=(720, 420), setup=_bruiter_setup, colors=48)


# --- 2. DDPM against DDIM, point by point -------------------------------------------------------------------------
N_TRAJ = 14


def _traj_data():
    from figures_chB5 import alpha_bars, cosine_betas, ddim_path, ddpm_path, mixture_eps

    betas = cosine_betas(1000)
    abs_ = alpha_bars(betas)
    starts = np.array([[-0.3, 0.2], [0.9, -0.4], [-0.9, -1.4]])
    ddpm = [ddpm_path(starts, abs_, betas, np.random.default_rng(seed), mixture_eps) for seed in (1, 2)]
    steps = np.linspace(999, 0, 50).round().astype(int)
    ddim = ddim_path(starts, abs_, steps, mixture_eps)
    return {"starts": starts, "ddpm": ddpm, "ddim": ddim}


def _traj_setup(fig):
    return fig.subplots(1, 2)


def _draw_traj(axes, k, data, titles=True, legend=True):
    from figures_chB5 import MIX_MEANS, MIX_STD

    frac = k / (N_TRAJ - 1)
    th = np.linspace(0, 2 * np.pi, 100)
    for ax in axes:
        for m in MIX_MEANS:
            for r in (1, 2):
                ax.plot(m[0] + r * MIX_STD * np.cos(th), m[1] + r * MIX_STD * np.sin(th), color=MUTED, lw=0.6, alpha=0.7)
        ax.plot(data["starts"][:, 0], data["starts"][:, 1], "kx", ms=6, mew=1.2)
        ax.set_xlim(-3.0, 3.0)
        ax.set_ylim(-2.6, 2.6)
        ax.set_aspect("equal")
        ax.set_xticks([])
        ax.set_yticks([])
    n_ddpm = int(round(frac * 1000))
    for path, ls in zip(data["ddpm"], ("-", "--")):
        for j in range(3):
            seg = path[:n_ddpm + 1:4, j]
            axes[0].plot(seg[:, 0], seg[:, 1], color=C[j], lw=0.7, ls=ls, alpha=0.85)
            axes[0].plot(*path[n_ddpm, j], marker="o", ms=5 if k < N_TRAJ - 1 else 7, color=C[j], mec=INK, mew=0.8,
                         zorder=5)
    n_ddim = int(round(frac * 50))
    for j in range(3):
        seg = data["ddim"][:n_ddim + 1, j]
        axes[1].plot(seg[:, 0], seg[:, 1], color=C[j], lw=1.3, marker=".", ms=3)
        axes[1].plot(*data["ddim"][n_ddim, j], marker="o", ms=5 if k < N_TRAJ - 1 else 7, color=C[j], mec=INK,
                     mew=0.8, zorder=5)
    if titles:
        done = f"{n_ddpm:_}".replace("_", " ")
        axes[0].set_title(f"DDPM : {done} / 1 000 pas\nun tirage par pas (deux essais : plein, tirets)",
                          fontsize=9)
        axes[1].set_title(f"DDIM (η = 0) : {n_ddim} / 50 pas\naucun tirage : même départ, même arrivée",
                          fontsize=9)
    if legend:
        axes[0].figure.text(0.5, 0.02, "croix : départs ; cercles gris : les trois gaussiennes des données ; "
                            "prédicteur de bruit exact, sans réseau", ha="center", fontsize=8.2, color=MUTED)


def anim_trajectoires() -> None:
    data = _traj_data()
    anim.gif(OUT / "anim_trajectoires.gif", lambda axes, k: _draw_traj(axes, k, data), frames=N_TRAJ, fps=2.5,
             hold_last=2.0, size=(720, 380), setup=_traj_setup, colors=96)
    # the image flashcard: the two final panels, swapped and without their titles
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.5))
    _draw_traj(axes[::-1], N_TRAJ - 1, data, titles=False, legend=False)
    axes[0].set_title("A", fontsize=12, fontweight="bold")
    axes[1].set_title("B", fontsize=12, fontweight="bold")
    save(fig, "anki_trajectoires.png")


# --- 3. one DDPM step on an axis ---------------------------------------------------------------------------------
def figure_pas_ddpm() -> None:
    xt, x0hat, c1, c2 = 0.32533, 0.55214, 0.40361, 0.59511
    mu = c1 * x0hat + c2 * xt
    sigma, z = 0.22279, 1.2
    draw = mu + sigma * z
    fig, ax = plt.subplots(figsize=(9.6, 3.6))
    grid = np.linspace(-0.25, 1.15, 600)
    dens = np.exp(-(grid - mu) ** 2 / (2 * sigma ** 2))
    ax.fill_between(grid, 0, 0.75 * dens, color=TEAL, alpha=0.18, lw=0)
    ax.plot(grid, 0.75 * dens, color=TEAL, lw=1.6)
    ax.axhline(0, color=INK, lw=1.0)
    ax.annotate("", xy=(x0hat, -0.24), xytext=(xt, -0.24),
                arrowprops=dict(arrowstyle="-", color=MUTED, lw=1.0))
    for frac in np.linspace(0, 1, 11):
        x = xt + frac * (x0hat - xt)
        ax.plot([x, x], [-0.265, -0.215], color=MUTED, lw=0.8)
    ax.plot(mu, -0.24, "v", ms=7, color=INK, zorder=5)
    ax.text((xt + x0hat) / 2, -0.33, "le segment gradué de x_t à x̂₀ : μ est à 40 % du chemin (le poids de x̂₀)",
            ha="center", fontsize=8.8, color=MUTED)
    box = dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.85)
    ax.plot(xt, 0, "o", ms=9, color=BLUE, mec=INK, mew=0.8, zorder=5)
    ax.text(xt - 0.012, -0.05, f"x_t = {fr(xt, 4)}\n(ce qu'on a)", ha="right", va="top", fontsize=9.2, color=BLUE)
    ax.plot(x0hat, 0, "o", ms=9, color=ORANGE, mec=INK, mew=0.8, zorder=5)
    ax.text(x0hat + 0.012, 0.07, f"x̂₀ = {fr(x0hat, 4)}\n(deviné par le réseau)", ha="left", va="bottom",
            fontsize=9.2, color=ORANGE, bbox=box)
    ax.plot(mu, 0, "o", ms=9, color=INK, mec=INK, mew=0.8, zorder=5)
    ax.text(mu - 0.012, 0.07, f"μ = {fr(mu, 4)}\n= 0,40 x̂₀ + 0,60 x_t", ha="right", va="bottom", fontsize=9.2,
            color=INK, bbox=box)
    ax.annotate("", xy=(draw, 0.0), xytext=(mu, 0.0), arrowprops=dict(arrowstyle="-|>", color=TEAL, lw=1.6))
    ax.plot(draw, 0, "D", ms=8, color=TEAL, mec=INK, mew=0.8, zorder=6)
    ax.text(draw + 0.012, -0.05, f"tirage : μ + σ z = {fr(draw, 4)}\n(z = 1,2 ; σ = {fr(sigma, 4)})", ha="left",
            va="top", fontsize=9.0, color=TEAL)
    ax.text(mu, 0.80, "la petite gaussienne du pas : N(μ, σ²)", ha="center", fontsize=9.2, color=TEAL)
    ax.plot(0.6, 0, "|", ms=14, color=MUTED, mew=1.4)
    ax.text(0.6, -0.05, "vrai x₀\n= 0,6\n(inconnu)", ha="center", va="top", fontsize=8.0, color=MUTED)
    ax.set_xlim(-0.05, 1.12)
    ax.set_ylim(-0.40, 0.95)
    ax.set_yticks([])
    ax.set_xticks([0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax.set_xticklabels(["0", "0,2", "0,4", "0,6", "0,8", "1"])
    for side in ("left", "top", "right"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_visible(False)
    ax.set_title("Un pas DDPM : estimer x₀, revenir un peu vers lui, puis tirer autour", fontsize=11)
    save(fig, "pas_ddpm.png")


# --- 4. the image flashcard x_t / x̂₀ -------------------------------------------------------------------------------
def anki_xt_x0() -> None:
    rev = np.load(PRE / "reverse.npz")
    k = int(np.flatnonzero(rev["steps"] == 159)[0])
    fig, axes = plt.subplots(1, 2, figsize=(5.0, 2.8))
    for ax, key, title in zip(axes, ("x0hat", "xt"), ("A", "B")):
        ax.imshow(mosaic(rev[key][PICK, k], 2), cmap="gray", vmin=0, vmax=1)
        ax.set_title(title, fontsize=12, fontweight="bold")
        ax.axis("off")
    save(fig, "anki_xt_x0.png")


def main() -> None:
    anim_bruiter_debruiter()
    anim_trajectoires()
    figure_pas_ddpm()
    anki_xt_x0()


if __name__ == "__main__":
    main()
