#!/usr/bin/env python
"""Draw the figures of the appendix « L'algèbre linéaire comme outil » (used by Claude).

    python tools/chapters/figures_annexe_algebre.py      # offline, a few seconds, deterministic

Writes into annexes/figures/:

- ``alg_transformation.png``: a 2 × 2 matrix moves the whole grid; its columns are the images of the two basis
  vectors, the unit square becomes a parallelogram whose area is |det|;
- ``alg_valeurs_propres.png``: twelve unit vectors and their images by a symmetric matrix: most turn, the two
  eigen directions only stretch (by λ₁ and λ₂); on the right, the same matrix applied ten times to one vector
  (power iteration): the direction locks onto the dominant eigenvector and the length grows like λ₁ᵏ;
- ``alg_svd.png``: the circle, Vᵀ (a rotation), Σ (a stretch along the axes), U (a rotation): the ellipse of A;
  the semi-axes are the singular values;
- ``alg_rang_conditionnement.png``: a rank-1 matrix flattens the circle on a line; an ill-conditioned matrix makes a
  needle (κ = σ_max / σ_min large); the effect of a small noise on the solution of A x = b;
- ``alg_produit_couches.png``: the norm of a vector through 30 random linear layers, for three scales of the
  weights (largest singular value below 1, near 1, above 1): vanishing, stable, exploding;
- ``anim_cercle_deforme.gif`` (+ its PNG twin and its step sheet, by ``wb.anim.gif``): the matrix that deforms the
  circle, M(t) = (1 − t) I + t A, with the image of e₁, e₂ and the two singular directions.

No randomness except the layers of ``alg_produit_couches.png`` (seeded generator). The numbers of the appendix's
✋ boxes are not drawn here.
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

OUT = ROOT / "annexes" / "figures"
save = wbf.saver(OUT)
C = wbplot.CATEGORICAL
BLUE, ORANGE, TEAL = C[0], C[1], C[2]
INK, MUTED, GRID = wbplot.TEXT, wbplot.TEXT_MUTED, wbplot.GRID
fr = wbf.fr

A_MAIN = np.array([[1.5, 0.8], [0.3, 1.1]])          # the matrix of the transformation figure and of the GIF
A_SYM = np.array([[1.4, 0.6], [0.6, 0.9]])            # symmetric: orthogonal eigen directions
THETA = np.linspace(0, 2 * np.pi, 241)
CIRCLE = np.stack([np.cos(THETA), np.sin(THETA)])


def _frame(ax, lim=2.6, ticks=True):
    ax.set_xlim(-lim, lim)
    ax.set_ylim(-lim, lim)
    ax.set_aspect("equal")
    ax.axhline(0, color=GRID, lw=1, zorder=0)
    ax.axvline(0, color=GRID, lw=1, zorder=0)
    if not ticks:
        ax.set_xticks([])
        ax.set_yticks([])
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)


def _arrow(ax, v, color, label=None, lw=2.2, offset=(0.08, 0.08)):
    ax.annotate("", xy=v, xytext=(0, 0), arrowprops=dict(arrowstyle="-|>", color=color, lw=lw), zorder=4)
    if label:
        ax.text(v[0] + offset[0], v[1] + offset[1], label, color=color, fontsize=11, fontweight="bold")


def _grid_lines(ax, M, color, lw=0.7, alpha=0.55, n=4):
    for k in range(-n, n + 1):
        for line in (np.array([[k, k], [-n, n]]), np.array([[-n, n], [k, k]])):
            pts = M @ line
            ax.plot(pts[0], pts[1], color=color, lw=lw, alpha=alpha, zorder=1)


def fig_transformation():
    fig, axes = plt.subplots(1, 2, figsize=(wbf.WIDTHS[1], 4.3))
    det = np.linalg.det(A_MAIN)
    for ax, M, title in ((axes[0], np.eye(2), "avant : la grille, e₁, e₂ et le carré unité"),
                         (axes[1], A_MAIN, f"après A : la grille suit, l'aire est multipliée par det A = {fr(det, 2)}")):
        _frame(ax, 2.8)
        _grid_lines(ax, M, MUTED)
        square = M @ np.array([[0, 1, 1, 0, 0], [0, 0, 1, 1, 0]])
        ax.fill(square[0], square[1], color=TEAL, alpha=0.25, zorder=2)
        _arrow(ax, M[:, 0], BLUE, "A e₁" if M is A_MAIN else "e₁")
        _arrow(ax, M[:, 1], ORANGE, "A e₂" if M is A_MAIN else "e₂")
        ax.set_title(title, fontsize=10)
    axes[1].text(-2.6, -2.55, "A = [[1,5 ; 0,8], [0,3 ; 1,1]] : ses colonnes sont A e₁ et A e₂", fontsize=9,
                 color=INK)
    fig.tight_layout()
    save(fig, "alg_transformation.png")


def fig_eigen():
    vals, vecs = np.linalg.eigh(A_SYM)
    vals, vecs = vals[::-1], vecs[:, ::-1]
    fig, axes = plt.subplots(1, 2, figsize=(wbf.WIDTHS[1], 4.3))
    ax = axes[0]
    _frame(ax, 1.9)
    ax.plot(CIRCLE[0], CIRCLE[1], color=GRID, lw=1)
    ell = A_SYM @ CIRCLE
    ax.plot(ell[0], ell[1], color=MUTED, lw=1, ls="--")
    eig_angles = {round(float(np.arctan2(v[1], v[0])) % np.pi, 6) for v in vecs.T}
    for a in np.linspace(0, np.pi, 12, endpoint=False):
        v = np.array([np.cos(a), np.sin(a)])
        if round(a % np.pi, 6) in eig_angles:
            continue
        w = A_SYM @ v
        ax.annotate("", xy=w, xytext=v, arrowprops=dict(arrowstyle="->", color=MUTED, lw=0.9))
        ax.plot(*v, "o", color=MUTED, ms=3)
    for k, (lam, v, col) in enumerate(zip(vals, vecs.T, (BLUE, ORANGE))):
        v = v if v[0] > 0 else -v
        ax.plot([-1.8 * v[0], 1.8 * v[0]], [-1.8 * v[1], 1.8 * v[1]], color=col, lw=0.8, alpha=0.5)
        _arrow(ax, lam * v, col, f"λ{'₁₂'[k]} = {fr(lam, 2)}", offset=(0.05, -0.18 if k else 0.08))
        ax.plot(*v, "o", color=col, ms=5)
    ax.set_title("les points gris tournent ; sur les deux droites,\nA ne fait qu'étirer (ou rétrécir)", fontsize=10)
    ax = axes[1]
    _frame(ax, 1.15, ticks=False)
    x = np.array([-0.2, 1.0])
    x = x / np.linalg.norm(x)
    norms = []
    for k in range(11):
        d = x / np.linalg.norm(x)
        ax.annotate("", xy=d, xytext=(0, 0), arrowprops=dict(arrowstyle="-|>", color=plt.cm.Blues(0.3 + 0.07 * k),
                                                               lw=1.6))
        if k in (0, 1, 2, 10):
            ax.text(d[0] * 1.06, d[1] * 1.06, f"k = {k}", fontsize=8, color=INK)
        norms.append(np.linalg.norm(x))
        x = A_SYM @ x
    v1 = vecs[:, 0] if vecs[0, 0] > 0 else -vecs[:, 0]
    ax.plot([0, 1.1 * v1[0]], [0, 1.1 * v1[1]], color=BLUE, lw=0.8, ls="--")
    ax.set_ylim(-0.25, 1.15)
    ax.set_title(f"A appliquée 10 fois à un vecteur : sa direction se cale\nsur celle de λ₁, sa longueur gagne × "
                 f"{fr(norms[-1] / norms[-2], 2)} par pas", fontsize=10)
    fig.tight_layout()
    save(fig, "alg_valeurs_propres.png")


def _svd(A):
    U, s, Vt = np.linalg.svd(A)
    if np.linalg.det(U) < 0:                  # rotations, not reflections, for the drawing
        U[:, 1] *= -1
        Vt[1] *= -1
    return U, s, Vt


def fig_svd():
    U, s, Vt = _svd(A_MAIN)
    stages = [(np.eye(2), "le cercle unité, v₁ et v₂"), (Vt, "Vᵀ : une rotation"),
              (np.diag(s) @ Vt, f"Σ : étirer par σ₁ = {fr(s[0], 2)}, σ₂ = {fr(s[1], 2)}"),
              (U @ np.diag(s) @ Vt, "U : une rotation ; c'est A")]
    fig, axes = plt.subplots(1, 4, figsize=(wbf.WIDTHS[2], 3.6))
    for ax, (M, title) in zip(axes, stages):
        _frame(ax, 2.1, ticks=False)
        pts = M @ CIRCLE
        ax.fill(pts[0], pts[1], color=TEAL, alpha=0.18)
        ax.plot(pts[0], pts[1], color=TEAL, lw=1.6)
        _arrow(ax, M @ Vt[0], BLUE, None)
        _arrow(ax, M @ Vt[1], ORANGE, None)
        ax.set_title(title, fontsize=10)
    axes[0].text(-2.0, -2.0, "v₁ (bleu) va sur σ₁ u₁, v₂ (orange) sur σ₂ u₂", fontsize=8, color=INK)
    fig.suptitle("A = U Σ Vᵀ : toute matrice est une rotation, un étirement le long des axes, une rotation",
                 fontsize=11)
    fig.tight_layout()
    save(fig, "alg_svd.png")


def fig_rank_cond():
    low = np.outer([1.0, 0.5], [1.0, 0.8])                     # rank 1
    ill = np.array([[1.0, 0.98], [0.98, 1.0]])                 # σ = 1,98 and 0,02
    s = np.linalg.svd(ill, compute_uv=False)
    fig, axes = plt.subplots(1, 3, figsize=(wbf.WIDTHS[2], 3.9))
    ax = axes[0]
    _frame(ax, 2.0, ticks=False)
    ax.plot(CIRCLE[0], CIRCLE[1], color=GRID, lw=1)
    pts = low @ CIRCLE
    ax.plot(pts[0], pts[1], color=ORANGE, lw=3)
    ax.set_title("rang 1 : tout le plan tombe sur une droite\n(σ₂ = 0, l'information perdue ne revient pas)",
                 fontsize=9)
    ax = axes[1]
    _frame(ax, 2.0, ticks=False)
    ax.plot(CIRCLE[0], CIRCLE[1], color=GRID, lw=1)
    pts = ill @ CIRCLE
    ax.fill(pts[0], pts[1], color=TEAL, alpha=0.25)
    ax.plot(pts[0], pts[1], color=TEAL, lw=1.5)
    ax.set_title(f"mal conditionnée : une aiguille\nκ = σ₁ / σ₂ = {fr(s[0], 2)} / {fr(s[1], 2)} = {fr(s[0] / s[1], 0)}",
                 fontsize=9)
    ax = axes[2]
    b = np.array([1.0, 1.0])
    x0 = np.linalg.solve(ill, b)
    rng = np.random.default_rng(0)
    sols = np.array([np.linalg.solve(ill, b + 0.01 * rng.standard_normal(2)) for _ in range(200)])
    ax.scatter(sols[:, 0], sols[:, 1], s=8, color=ORANGE, alpha=0.6, label="b bruité de 1 %")
    ax.plot(*x0, "o", color=BLUE, ms=7, label="solution exacte")
    ax.set_aspect("equal")
    ax.set_title("résoudre A x = b : 1 % de bruit sur b\ndéplace x de bien plus de 1 %", fontsize=9)
    ax.legend(fontsize=8, loc="lower left", frameon=False)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    fig.tight_layout()
    save(fig, "alg_rang_conditionnement.png")


def fig_layers():
    rng = np.random.default_rng(0)
    d, depth = 64, 30
    x0 = rng.standard_normal(d)
    x0 /= np.linalg.norm(x0)
    fig, ax = plt.subplots(figsize=(wbf.WIDTHS[0], 3.6))
    for gain, col, name in ((0.8, BLUE, "poids × 0,8"), (1.0, TEAL, "poids × 1 (init. de Xavier, linéaire)"),
                            (1.25, ORANGE, "poids × 1,25")):
        g = np.random.default_rng(1)
        x, norms = x0.copy(), [1.0]
        for _ in range(depth):
            W = gain * g.standard_normal((d, d)) / np.sqrt(d)
            x = W @ x
            norms.append(np.linalg.norm(x))
        ax.semilogy(range(depth + 1), norms, color=col, lw=2, label=name)
    ax.set_xlabel("couche")
    ax.set_ylabel("‖x‖ (échelle log)")
    ax.set_title("30 couches linéaires de 64 neurones : un facteur par couche, puissance 30", fontsize=10)
    ax.legend(fontsize=8, frameon=False)
    ax.grid(True, color=GRID, lw=0.6)
    fig.tight_layout()
    save(fig, "alg_produit_couches.png")


# --- the GIF: the matrix that deforms the circle -----------------------------------------------------------------
N_GIF = 15
U_G, S_G, VT_G = _svd(A_MAIN)


def _gif_setup(fig):
    return fig.add_subplot(1, 1, 1)


def _draw_gif(ax, k):
    t = min(1.0, k / (N_GIF - 4))                     # the last frames hold the final ellipse
    M = (1 - t) * np.eye(2) + t * A_MAIN
    _frame(ax, 2.3, ticks=False)
    _grid_lines(ax, M, GRID, lw=0.6, alpha=0.9, n=3)
    ax.plot(CIRCLE[0], CIRCLE[1], color=MUTED, lw=0.8, ls=":")
    pts = M @ CIRCLE
    ax.fill(pts[0], pts[1], color=TEAL, alpha=0.2)
    ax.plot(pts[0], pts[1], color=TEAL, lw=2)
    _arrow(ax, M[:, 0], BLUE, "A e₁" if t == 1 else "e₁")
    _arrow(ax, M[:, 1], ORANGE, "A e₂" if t == 1 else "e₂")
    if t == 1:
        for sv, u, ls in ((S_G[0], U_G[:, 0], "-"), (S_G[1], U_G[:, 1], "--")):
            ax.plot([-sv * u[0], sv * u[0]], [-sv * u[1], sv * u[1]], color=INK, lw=1.2, ls=ls)
        ax.text(-2.2, -2.15, f"demi-axes : σ₁ = {fr(S_G[0], 2)}, σ₂ = {fr(S_G[1], 2)} ; "
                f"aire × {fr(S_G[0] * S_G[1], 2)} = det A", fontsize=10, color=INK)
    ax.set_title(f"(1 − t) I + t A, t = {fr(t, 2)} : le cercle devient une ellipse", fontsize=11)


def anim_cercle():
    anim.gif(OUT / "anim_cercle_deforme.gif", _draw_gif, frames=N_GIF, fps=3, hold_last=2.0, size=(560, 520),
             setup=_gif_setup, colors=96)


def main() -> int:
    wbplot.set_style()
    OUT.mkdir(parents=True, exist_ok=True)
    fig_transformation()
    fig_eigen()
    fig_svd()
    fig_rank_cond()
    fig_layers()
    anim_cercle()
    return 0


if __name__ == "__main__":
    sys.exit(main())
