"""The animation and the new figures of chapter 25 (V7, session 80), called by figures_ch25.py (used by Claude).

- ``anim_reparametrisation.gif`` (A6-30): 200 draws ε ~ N(0, I) made ONCE (left, they never move); μ and σ change
  from frame to frame, and the cloud z = μ + σ ⊙ ε (middle) moves and stretches with them; one draw is followed in
  orange in both panels. Right: the graph, where the gradient goes back from z to μ and σ, never to ε;
- ``carte_latente_ae_vae.png`` (A6-28): the 2-latent codes of 2 000 test digits for an autoencoder and for a VAE,
  each next to the images that its decoder draws on a 9 × 9 grid of codes; 12 codes drawn from N(0, I) are red
  crosses on both maps, and their decoded images run under each one (for the AE they all land in one small corner);
- ``vignette_debruiteur_diffusion.png`` (A6-32): three lines, the denoiser of the chapter (one noise level, one
  pass), diffusion (every level, the same denoiser applied T times) and latent diffusion (the same, in the latent
  space of an autoencoder, then the decoder). Stable name: bonus B5 shows it too;
- ``annexes/figures/trois_facons_de_generer.png`` (A6-39): VAE, GAN and diffusion, how each one generates, and the
  three criteria (fidelity, diversity, speed); cited by annexes/quel_modele_quand.md, ch. 27, B5 and CP6;
- ``anki_cartes.png`` and ``anki_latents.png``: the images of the « image » flashcards, without the answer.

The models come from data/precomputed/ch25/ (tools/chapters/precompute_ch25.py). None of these figures uses the
numbers of an exercise (25.36 sweeps β ∈ {0.5, 1, 4, 16} with 16 latents on Fashion-MNIST).
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.patches import Ellipse, FancyArrowPatch, FancyBboxPatch, Rectangle  # noqa: E402
from matplotlib.ticker import FuncFormatter  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from wb import anim  # noqa: E402
from wb import plot as wbplot  # noqa: E402

OUT = ROOT / "chapitres" / "ch25_autoencodeurs" / "figures"
SHARED = ROOT / "annexes" / "figures"
PRE = ROOT / "data" / "precomputed" / "ch25"
C = wbplot.CATEGORICAL
INK, MUTED, BAD = wbplot.TEXT, wbplot.TEXT_MUTED, wbplot.BAD
DPI = 110


def fr(x: float, digits: int = 1) -> str:
    return f"{x:.{digits}f}".replace(".", ",").replace("-", "−")


def arrow(ax, start, end, color=INK, lw=1.4, style="-|>", ls="-", rad=0.0):
    ax.add_patch(FancyArrowPatch(start, end, arrowstyle=style, mutation_scale=12, color=color, lw=lw, ls=ls,
                                 connectionstyle=f"arc3,rad={rad}", shrinkA=2, shrinkB=2))


def box(ax, x, y, w, h, text, color, text_color="white", fontsize=9):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.08", fc=color, ec=INK, lw=1))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", color=text_color, fontsize=fontsize)


def mosaic(images: np.ndarray, n: int, frame: int = 1) -> np.ndarray:
    """n × n images of 28 × 28 (uint8, row by row) -> one array with white separators of `frame` pixels."""
    size = 28 + frame
    out = np.ones((n * size + frame, n * size + frame))
    for k, img in enumerate(images.reshape(-1, 28, 28)):
        i, j = divmod(k, n)
        out[frame + i * size:frame + i * size + 28, frame + j * size:frame + j * size + 28] = img / 255
    return out


# --- anim_reparametrisation.gif ----------------------------------------------------------------------------------
EPS = np.random.default_rng(2530).standard_normal((200, 2))       # drawn once, never redrawn
FOLLOW = int(np.argmin(np.hypot(EPS[:, 0] - 1.3, EPS[:, 1] - 0.9)))   # the draw followed in orange
KEYS = [((0.0, 0.0), (1.0, 1.0)), ((1.6, 0.8), (1.0, 1.0)), ((1.6, 0.8), (0.35, 1.4)), ((-1.2, 1.0), (0.35, 1.4)),
        ((-1.2, 1.0), (1.3, 0.3)), ((0.9, -1.3), (0.5, 0.8))]
STEPS = 3                                                          # frames between two keys


def _mu_sigma(t: int):
    k, r = divmod(t, STEPS)
    if k >= len(KEYS) - 1:
        return np.array(KEYS[-1][0]), np.array(KEYS[-1][1])
    (m0, s0), (m1, s1) = KEYS[k], KEYS[k + 1]
    w = r / STEPS
    return (1 - w) * np.array(m0) + w * np.array(m1), (1 - w) * np.array(s0) + w * np.array(s1)


def _setup_reparam(fig):
    fig.set_layout_engine("none")
    a = fig.add_axes([0.03, 0.14, 0.24, 0.62])
    b = fig.add_axes([0.32, 0.14, 0.30, 0.68])
    c = fig.add_axes([0.66, 0.05, 0.33, 0.80])
    return a, b, c


def _draw_reparam(axes, t):
    a, b, c = axes
    mu, sigma = _mu_sigma(t)
    z = mu + sigma * EPS
    fig = a.figure
    for txt in list(fig.texts):
        txt.remove()
    fig.text(0.5, 0.95, f"pas {t:2d}   μ = ({fr(mu[0])} ; {fr(mu[1])})   σ = ({fr(sigma[0])} ; {fr(sigma[1])})",
             ha="center", va="center", fontsize=11, family="monospace", color=INK)
    a.scatter(EPS[:, 0], EPS[:, 1], s=6, color=MUTED, alpha=0.7)
    a.scatter(*EPS[FOLLOW], s=40, color=C[1], edgecolor=INK, zorder=3)
    a.set_xlim(-3.2, 3.2), a.set_ylim(-3.2, 3.2), a.set_aspect("equal")
    a.set_xticks([]), a.set_yticks([])
    a.set_title("ε ~ N(0, I)\ntiré une fois, fixe", fontsize=9.5)
    b.add_patch(Ellipse((0, 0), 4, 4, fill=False, ec=MUTED, ls=":", lw=1))
    b.scatter(z[:, 0], z[:, 1], s=6, color=C[0], alpha=0.7)
    b.add_patch(Ellipse(mu, 4 * sigma[0], 4 * sigma[1], fill=False, ec=C[0], lw=1.5, ls="--"))
    b.scatter(*z[FOLLOW], s=40, color=C[1], edgecolor=INK, zorder=3)
    b.plot(*mu, marker="+", color=INK, ms=14, mew=2, zorder=4)
    b.set_xlim(-4.2, 4.2), b.set_ylim(-4.2, 4.2), b.set_aspect("equal")
    b.set_xticks([]), b.set_yticks([])
    b.set_title("z = μ + σ ⊙ ε  (même ε)", fontsize=9.5)
    b.text(-4.0, -4.0, "pointillé gris : N(0, I)", fontsize=7.5, color=MUTED, va="bottom")
    c.set_xlim(0, 10), c.set_ylim(0, 10), c.axis("off")
    box(c, 0.3, 7.2, 2.2, 1.3, "μ", C[0], fontsize=11)
    box(c, 0.3, 4.6, 2.2, 1.3, "σ", C[0], fontsize=11)
    box(c, 0.3, 1.2, 2.2, 1.3, "ε", MUTED, fontsize=11)
    box(c, 4.4, 4.6, 2.2, 1.3, "z", C[2], fontsize=11)
    box(c, 7.6, 4.6, 2.3, 1.3, "perte", INK, fontsize=9)
    for y0 in (7.85, 5.25, 1.85):
        arrow(c, (2.5, y0), (4.4, 5.25), color=INK, lw=1.1)
    arrow(c, (6.6, 5.25), (7.6, 5.25), color=INK, lw=1.1)
    arrow(c, (7.6, 4.75), (6.6, 4.75), color=C[1], lw=2, ls="--")
    arrow(c, (4.5, 5.9), (2.5, 8.2), color=C[1], lw=2, ls="--", rad=0.25)
    arrow(c, (4.4, 4.9), (2.5, 4.9), color=C[1], lw=2, ls="--")
    c.text(3.9, 2.4, "pas de gradient\nvers ε", fontsize=8, color=MUTED, ha="center")
    c.text(5.5, 9.2, "gradient (tirets orange)", fontsize=8.5, color=C[1], ha="center")
    c.text(1.4, 0.3, "le hasard", fontsize=8, color=MUTED, ha="center")


def anim_reparam() -> None:
    frames = (len(KEYS) - 1) * STEPS + 1
    anim.gif(OUT / "anim_reparametrisation.gif", _draw_reparam, frames=frames, fps=4, hold_last=2.0,
             size=(720, 330), setup=_setup_reparam, colors=64)


# --- carte_latente_ae_vae.png -------------------------------------------------------------------------------------
def _latent_row(fig, spec, codes, labels, grid_imgs, prior, draws, lo, hi, n, title, name):
    """One model: its map with the grid points and the N(0, I) draws (red crosses), its decoded grid, and the
    images that its decoder draws from those N(0, I) codes."""
    sub = spec.subgridspec(2, 2, width_ratios=[1.15, 1], height_ratios=[1, 0.13], hspace=0.38, wspace=0.12)
    ax_map, ax_grid, ax_strip = fig.add_subplot(sub[0, 0]), fig.add_subplot(sub[0, 1]), fig.add_subplot(sub[1, :])
    gx, gy = np.linspace(lo[0], hi[0], n), np.linspace(lo[1], hi[1], n)
    grid_codes = np.array([[a, b] for b in gy[::-1] for a in gx])
    cmap = plt.get_cmap("tab10")
    for digit in range(10):
        pts = codes[labels == digit]
        ax_map.scatter(pts[:, 0], pts[:, 1], s=4, color=cmap(digit), alpha=0.75, label=str(digit), rasterized=True)
    ax_map.scatter(grid_codes[:, 0], grid_codes[:, 1], s=5, color=MUTED, marker=".")
    ax_map.scatter(draws[:, 0], draws[:, 1], s=55, color=BAD, marker="x", lw=2, zorder=4)
    ax_map.set_xlim(lo[0], hi[0]), ax_map.set_ylim(lo[1], hi[1])
    ax_map.set_title(title, fontsize=10)
    ax_map.set_xlabel("latent 1", fontsize=9), ax_map.set_ylabel("latent 2", fontsize=9)
    ax_map.tick_params(labelsize=8)
    for axis in (ax_map.xaxis, ax_map.yaxis):
        axis.set_major_formatter(FuncFormatter(lambda v, _pos: f"{v:g}".replace(".", ",").replace("-", "−")))
    ax_grid.imshow(mosaic(grid_imgs, n), cmap="gray", vmin=0, vmax=1)
    ax_grid.set_xticks([]), ax_grid.set_yticks([])
    ax_grid.set_title(f"{name} : la grille grise de la carte, décodée", fontsize=9.5)
    ax_strip.imshow(np.hstack([img.reshape(28, 28) for img in prior]) / 255, cmap="gray", vmin=0, vmax=1)
    ax_strip.set_xticks([]), ax_strip.set_yticks([])
    ax_strip.set_title(f"les 12 croix rouges (12 tirages de N(0, I)), décodées par le {name}", fontsize=9, color=BAD)


def figure_latent_maps(name: str = "carte_latente_ae_vae.png", titles: bool = True) -> None:
    d = np.load(PRE / "latent_maps.npz")
    n = int(d["grid_n"])
    fig = plt.figure(figsize=(9.6, 12.0))
    outer = fig.add_gridspec(2, 1, hspace=0.22, left=0.07, right=0.98, top=0.96, bottom=0.08)
    lo, hi = d["ae_box"]
    _latent_row(fig, outer[0], d["ae_codes"], d["labels"], d["ae_grid"], d["ae_prior"], d["prior_draws"], lo, hi, n,
                "Autoencodeur (2 latents) : traînées, coin mêlé, échelle arbitraire" if titles else "A",
                "AE" if titles else "décodeur A")
    _latent_row(fig, outer[1], d["vae_codes"], d["labels"], d["vae_grid"], d["vae_prior"], d["prior_draws"],
                (-3, -3), (3, 3), n, "VAE (2 latents) : un disque autour de 0, de −3 à 3" if titles else "B",
                "VAE" if titles else "décodeur B")
    handles, labs = fig.axes[0].get_legend_handles_labels()
    fig.legend(handles, labs, ncol=10, loc="lower center", fontsize=8.5, markerscale=3, frameon=False,
               title="chiffre (couleur des points)", title_fontsize=8.5)
    fig.savefig(OUT / name, dpi=DPI)
    plt.close(fig)


# --- vignette_debruiteur_diffusion.png ----------------------------------------------------------------------------
def _digit() -> np.ndarray:
    import wb.datasets as wbd
    x, y = wbd.load_mnist("test", n=200, normalize=True, seed=0)
    return x[np.flatnonzero(y == 3)[0]].astype(float)


def _noisy(x0, a_bar, rng):
    """x_t = sqrt(a_bar) x0 + sqrt(1 - a_bar) ε (the forward process of diffusion), shown in [0, 1]."""
    eps = rng.standard_normal(x0.shape)
    xt = np.sqrt(a_bar) * (2 * x0 - 1) + np.sqrt(1 - a_bar) * eps
    return np.clip((xt + 1) / 2, 0, 1)


def _thumb(ax, img, x, y, size=1.1, cmap="gray", vmin=0, vmax=1):
    ax.imshow(img, cmap=cmap, vmin=vmin, vmax=vmax, extent=(x, x + size, y, y + size), interpolation="nearest")
    ax.add_patch(Rectangle((x, y), size, size, fill=False, ec=MUTED, lw=0.8))


def figure_denoiser_to_diffusion() -> None:
    x0 = _digit()
    rng = np.random.default_rng(2532)
    fig, ax = plt.subplots(figsize=(10.4, 5.6))
    ax.set_xlim(0, 13.2), ax.set_ylim(0, 7.3), ax.set_aspect("equal"), ax.axis("off")
    S = 1.1
    # line 1: the denoiser of the chapter
    y1 = 5.6
    ax.text(0.0, y1 + 1.35, "1. Le débruiteur du chapitre (§25.8) : un seul niveau de bruit, une passe",
            fontsize=10.5, fontweight="bold", color=INK)
    noisy = np.clip(x0 + 0.5 * rng.standard_normal(x0.shape), 0, 1)
    _thumb(ax, noisy, 0.3, y1, S)
    arrow(ax, (1.5, y1 + S / 2), (2.6, y1 + S / 2))
    box(ax, 2.6, y1 + 0.15, 2.0, 0.8, "débruiteur", C[0])
    arrow(ax, (4.6, y1 + S / 2), (5.7, y1 + S / 2))
    _thumb(ax, x0, 5.7, y1, S)
    ax.text(7.2, y1 + S / 2, "appris sur des paires (bruitée, propre)", fontsize=9, color=MUTED, va="center")
    # line 2: diffusion
    y2 = 3.2
    ax.text(0.0, y2 + 1.35, "2. La diffusion (bonus B5) : tous les niveaux, le même débruiteur appliqué T fois",
            fontsize=10.5, fontweight="bold", color=INK)
    levels = [0.0, 0.08, 0.3, 0.65, 1.0]
    for k, a_bar in enumerate(levels):
        x = 0.3 + 2.25 * k
        img = rng.uniform(0, 1, x0.shape) if a_bar == 0 else (x0 if a_bar == 1 else _noisy(x0, a_bar, rng))
        _thumb(ax, img, x, y2, S)
        if k < len(levels) - 1:
            arrow(ax, (x + S, y2 + S / 2), (x + 2.25, y2 + S / 2), color=C[0])
            ax.text(x + S + 0.57, y2 + S / 2 + 0.18, "débruiter", fontsize=7, color=C[0], ha="center")
    ax.text(0.3 + S / 2, y2 - 0.3, "bruit pur", fontsize=8, ha="center", color=MUTED)
    ax.text(0.3 + 2.25 * 4 + S / 2, y2 - 0.3, "image", fontsize=8, ha="center", color=MUTED)
    ax.text(11.5, y2 + S / 2, "T ≈ 20 à 1 000\npasses", fontsize=9, color=MUTED, va="center")
    # line 3: latent diffusion
    y3 = 0.6
    ax.text(0.0, y3 + 1.35, "3. La diffusion latente (B5) : la même chose dans l'espace d'un autoencodeur, puis le décodeur",
            fontsize=10.5, fontweight="bold", color=INK)
    small = x0.reshape(7, 4, 7, 4).mean(axis=(1, 3))
    small = (small - small.mean()) / small.std()
    cm = wbplot.diverging_cmap()
    for k, a_bar in enumerate([0.0, 0.3, 1.0]):
        x = 0.3 + 1.9 * k
        lat = rng.standard_normal((7, 7)) if a_bar == 0 else np.sqrt(a_bar) * small + np.sqrt(1 - a_bar) * rng.standard_normal((7, 7))
        _thumb(ax, lat, x, y3, 0.8, cmap=cm, vmin=-2.5, vmax=2.5)
        if k < 2:
            arrow(ax, (x + 0.8, y3 + 0.4), (x + 1.9, y3 + 0.4), color=C[0])
            ax.text(x + 1.35, y3 + 0.58, "débruiter", fontsize=7, color=C[0], ha="center")
    ax.text(0.7, y3 - 0.3, "latent 7 × 7 (schéma)", fontsize=8, color=MUTED)
    arrow(ax, (4.6, y3 + 0.4), (5.6, y3 + 0.4))
    box(ax, 5.6, y3 + 0.0, 2.6, 0.8, "décodeur du VAE", C[1])
    arrow(ax, (8.2, y3 + 0.4), (9.1, y3 + 0.4))
    _thumb(ax, x0, 9.1, y3 - 0.15, S)
    ax.text(10.5, y3 + 0.4, "moins de valeurs à débruiter :\nbien plus rapide", fontsize=9, color=MUTED, va="center")
    fig.savefig(OUT / "vignette_debruiteur_diffusion.png", dpi=DPI, bbox_inches="tight")
    plt.close(fig)


# --- annexes/figures/trois_facons_de_generer.png ------------------------------------------------------------------
def _dots(ax, x, y, k, color):
    for i in range(3):
        ax.add_patch(plt.Circle((x + 0.42 * i, y), 0.14, fc=color if i < k else "white", ec=color, lw=1.4))


def figure_three_ways() -> None:
    fig, ax = plt.subplots(figsize=(10.6, 5.0))
    ax.set_xlim(0, 15.2), ax.set_ylim(-0.9, 7.4), ax.set_aspect("equal"), ax.axis("off")
    ax.text(0.1, 7.0, "Trois façons de générer", fontsize=13, fontweight="bold", color=INK)
    for k, head in enumerate(["fidélité", "diversité", "vitesse"]):
        ax.text(10.9 + 1.45 * k, 6.25, head, fontsize=9.5, ha="center", color=INK, fontweight="bold")
    rows = [
        ("VAE (ch. 25)", [("z ~ N(0, I)", MUTED), ("décodeur", C[0])], "une passe",
         "appris avec un encodeur :\nreconstruction + KL", (1, 3, 3), "images floues"),
        ("GAN (ch. 27)", [("z ~ N(0, I)", MUTED), ("générateur G", C[1])], "une passe",
         "appris contre un discriminateur D", (3, 1, 3), "risque d'effondrement des modes"),
        ("Diffusion (B5)", [("bruit pur", MUTED), ("débruiteur", C[2])], "T passes  ↻",
         "appris à débruiter tous les niveaux", (3, 3, 1), "lente sans astuce (moins de pas)"),
    ]
    for r, (name, boxes, passes, how, scores, weak) in enumerate(rows):
        y = 4.9 - 2.1 * r
        ax.text(0.1, y + 0.9, name, fontsize=11, fontweight="bold", color=INK)
        box(ax, 0.1, y - 0.1, 2.0, 0.75, boxes[0][0], boxes[0][1], fontsize=8.5)
        arrow(ax, (2.1, y + 0.27), (2.9, y + 0.27))
        box(ax, 2.9, y - 0.1, 2.3, 0.75, boxes[1][0], boxes[1][1], fontsize=9)
        if "T passes" in passes:
            ax.add_patch(FancyArrowPatch((4.6, y + 0.65), (3.5, y + 0.65), connectionstyle="arc3,rad=1.2",
                                         arrowstyle="-|>", mutation_scale=10, color=C[2], lw=1.3))
        arrow(ax, (5.2, y + 0.27), (6.0, y + 0.27))
        ax.add_patch(Rectangle((6.0, y - 0.15), 0.85, 0.85, fc="#f0efec", ec=MUTED))
        ax.text(6.42, y + 0.27, "image", fontsize=7, ha="center", va="center", color=MUTED)
        ax.text(7.15, y + 0.5, passes, fontsize=9, color=INK)
        ax.text(7.15, y - 0.05, how, fontsize=7.8, color=MUTED, va="top")
        for k, s in enumerate(scores):
            _dots(ax, 10.48 + 1.45 * k, y + 0.27, s, C[0])
        ax.text(12.35, y - 0.45, weak, fontsize=7.8, color=BAD, ha="center")
    ax.text(0.1, -0.7, "● ● ● = point fort · ● ○ ○ = point faible. Aucune des trois n'a les trois points forts sans "
            "compromis (le « trilemme » génératif).", fontsize=8.5, color=MUTED)
    SHARED.mkdir(parents=True, exist_ok=True)
    fig.savefig(SHARED / "trois_facons_de_generer.png", dpi=DPI, bbox_inches="tight")
    plt.close(fig)


# --- flashcard images ---------------------------------------------------------------------------------------------
def anki_latents() -> None:
    """The mean KL of each of the 20 latents of a VAE trained with a large β (no title: the card asks)."""
    d = np.load(PRE / "beta.npz")
    k = int(np.flatnonzero(d["betas"] == 10.0)[0])
    kl = d["kl_per_latent"][k]
    fig, ax = plt.subplots(figsize=(5.6, 3.0))
    ax.bar(np.arange(1, 21), kl, color=C[0])
    ax.axhline(0.05, color=MUTED, ls="--", lw=1)
    ax.text(20.5, 0.06, "0,05 nat", fontsize=8, color=MUTED, ha="right", va="bottom")
    ax.set_xticks(range(1, 21, 2))
    ax.set_xlabel("latent", fontsize=9), ax.set_ylabel("KL moyenne (nats)", fontsize=9)
    fig.tight_layout()
    fig.savefig(OUT / "anki_latents.png", dpi=DPI)
    plt.close(fig)


def main() -> int:
    wbplot.set_style()
    OUT.mkdir(parents=True, exist_ok=True)
    anim_reparam()
    figure_latent_maps()
    figure_latent_maps("anki_cartes.png", titles=False)
    figure_denoiser_to_diffusion()
    figure_three_ways()
    anki_latents()
    return 0


if __name__ == "__main__":
    sys.exit(main())
