#!/usr/bin/env python
"""The animations and the new still figures of chapter B8 (called by figures_chB8.py; used by Claude).

    python tools/chapters/anim_chB8.py        # ≈ 1 min, offline; reads data/precomputed/chB8/ (precompute_chB8.py)

Writes into chapitres/b8_rl_moderne/figures/:

- ``anim_baseline.gif`` (§208.3): a three-armed bandit (rewards N(4.5, 1), N(5.5, 1), N(5, 1): all positive, like
  CartPole's), a softmax policy with logits (0, z1, z2); two panels on the plane (z1, z2) with the contours of J. At
  the current policy, 200 single-draw estimates of the gradient are drawn as the points a step of size ETA would
  reach: a wide cloud without baseline, a tight one with the baseline b = J (same centre: the true step, a cross).
  Then the policy moves: STEPS_PER_FRAME steps per image, each on the mean of BATCH draws, the SAME draws in both
  panels (common random numbers); the path with the baseline is straighter. Not the bandit of the sheet (two arms,
  10 and 11) and not CartPole: it says nothing of B8.16 / B8.17;
- ``anim_llm_politique.gif`` (§208.7): a prompt, then the tokens of an answer one by one (each token an action),
  under each a small bar −β log(π/π_ref) (made-up values), and only at the end the reward r_φ of the whole answer;
  then the same prompt under DPO: two answers side by side, the log-ratios Δ_w and Δ_l, the margin β(Δ_w − Δ_l)
  and the loss. Numbers chosen for the picture (β = 0.2, Δ_w = 1.5, Δ_l = −0.5), not those of ✏️ B8.6;
- ``anim_goodhart.gif`` (§208.7): the miniature RLHF of B8.26 on a time axis (data/precomputed/chB8/goodhart.npz):
  the learned reward of an episode and its true reward, smoothed over five points, drawn as training goes on;
  on the right, the cart at its mean |x| over the visited states on a zoomed half track, its earlier positions as
  fading ticks, the band where the true reward is above 0.37;
- ``anim_progres_cartpole.gif`` (§208.5 and the opening of the notebook): the reference PPO at 0, 20 000 and 100 000
  steps (cartpole_progress.npz), one episode each as gymnasium draws it, next to the return curve that advances;
- ``flagornerie.png`` (§208.7): the loop of sycophancy (preferences → reward model → policy → flattering answers →
  preferences collected on them);
- ``anki_goodhart.png`` and ``anki_clip.png``: the image cards (two curves A and B without their names; the four
  zones of the clipped objective, lettered, without the grey of the answer).

Deterministic: two runs write the same bytes.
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

OUT = ROOT / "chapitres" / "b8_rl_moderne" / "figures"
DATA = ROOT / "data" / "precomputed" / "chB8"
C = wbplot.CATEGORICAL
INK, MUTED = wbplot.TEXT, wbplot.TEXT_MUTED
DPI = 110


def fr(x: float, digits: int = 2) -> str:
    """A number with a French decimal comma and a true minus sign."""
    return f"{x:.{digits}f}".replace(".", ",").replace("-", "−")


def thousands(n: float) -> str:
    return f"{int(round(n)):,}".replace(",", " ")


def bare(ax) -> None:
    ax.set_xticks([])
    ax.set_yticks([])
    ax.grid(False)
    for spine in ax.spines.values():
        spine.set_visible(False)


# --- anim_baseline.gif ------------------------------------------------------------------------------------------
MEANS = np.array([4.5, 5.5, 5.0])
ETA, BATCH, STEPS_PER_FRAME, N_FRAMES, N_CLOUD = 0.1, 8, 12, 16, 200
XLIM, YLIM = (-2.0, 3.5), (-2.5, 2.5)


def softmax3(z1, z2):
    z = np.stack([np.zeros_like(z1), z1, z2], axis=-1)
    e = np.exp(z - z.max(axis=-1, keepdims=True))
    return e / e.sum(axis=-1, keepdims=True)


def estimates(theta, actions, noise, baseline: bool) -> np.ndarray:
    """Single-draw gradient estimates (r - b) (e_a - pi)[1:] for given actions and reward noises."""
    pi = softmax3(np.array(theta[0]), np.array(theta[1]))
    r = MEANS[actions] + noise
    b = float(pi @ MEANS) if baseline else 0.0
    score = np.eye(3)[actions] - pi
    return (r - b)[:, None] * score[:, 1:]


def anim_baseline() -> None:
    rng = np.random.default_rng(8300)
    n_steps = STEPS_PER_FRAME * (N_FRAMES - 1)
    draws_u = rng.random((n_steps, BATCH))
    draws_n = rng.normal(size=(n_steps, BATCH))
    cloud_u, cloud_n = rng.random(N_CLOUD), rng.normal(size=N_CLOUD)

    def act(theta, u):
        cdf = np.cumsum(softmax3(np.array(theta[0]), np.array(theta[1])))
        return np.searchsorted(cdf, u)

    paths = {}
    for baseline in (False, True):
        theta = np.array([-0.6, -0.4])
        path = [theta.copy()]
        for k in range(n_steps):
            g = estimates(theta, act(theta, draws_u[k]), draws_n[k], baseline).mean(axis=0)
            theta = theta + ETA * g
            path.append(theta.copy())
        paths[baseline] = np.array(path)
    g1, g2 = np.meshgrid(np.linspace(*XLIM, 120), np.linspace(*YLIM, 120))
    J = softmax3(g1, g2) @ MEANS

    def setup(fig):
        return fig.subplots(1, 2, sharex=True, sharey=True)

    def draw(axes, t):
        k = t * STEPS_PER_FRAME
        for ax, baseline in zip(axes, (False, True)):
            path = paths[baseline]
            theta = path[k]
            ax.contour(g1, g2, J, levels=np.arange(4.6, 5.5, 0.1), colors=MUTED, linewidths=0.6, alpha=0.6)
            cloud = theta + ETA * estimates(theta, act(theta, cloud_u), cloud_n, baseline)
            color = C[1] if not baseline else C[0]
            ax.scatter(cloud[:, 0], cloud[:, 1], s=11, color=color, alpha=0.55, lw=0, zorder=3)
            pi = softmax3(np.array(theta[0]), np.array(theta[1]))
            exact = theta + ETA * sum(pi[a] * estimates(theta, np.array([a]), np.zeros(1), baseline)[0]
                                      for a in range(3))      # the true gradient: the mean of the estimates
            ax.plot(path[:k + 1, 0], path[:k + 1, 1], color=INK, lw=1.6)
            ax.plot(*theta, "o", color=INK, ms=6)
            ax.plot(*exact, "+", color=INK, ms=13, mew=2.4, zorder=4)
            spread = np.sqrt(np.trace(np.cov((cloud - theta).T)))
            ax.set_title(("sans baseline" if not baseline else "avec baseline b = J")
                         + f" · étalement : {fr(spread / ETA, 1)}", fontsize=10)
            ax.set_xlim(*XLIM)
            ax.set_ylim(*YLIM)
            ax.set_xlabel("logit $z_1$ (bras à 5,5)")
            ax.set_aspect("equal")
        axes[0].set_ylabel("logit $z_2$ (bras à 5)")
        axes[1].text(XLIM[1] - 0.1, YLIM[0] + 0.1, f"pas {k}", ha="right", va="bottom", fontsize=9, family="monospace", color=MUTED)

    anim.gif(OUT / "anim_baseline.gif", draw, frames=N_FRAMES, fps=3, hold_last=2.0, size=(720, 390), setup=setup,
             colors=64)


# --- anim_llm_politique.gif --------------------------------------------------------------------------------------
PROMPT = "Pourquoi le ciel est-il bleu ?"
TOKENS = ["La", " lumière", " bleue", " est", " plus", " diffusée", " par", " l'air", "."]
PENALTY = [0.01, 0.02, 0.06, 0.00, 0.03, 0.09, 0.01, 0.04, 0.00]       # beta log(pi / pi_ref), made up
REWARD = 0.85
DPO_BETA, DELTA_W, DELTA_L = 0.2, 1.5, -0.5
ANSWER_W = "« La lumière bleue est plus diffusée par l'air. »"
ANSWER_L = "« Parce que la mer le reflète. »"


def anim_llm() -> None:
    n_tokens = len(TOKENS)
    frames = list(range(n_tokens + 2)) + [100, 101, 102, 103]

    def token_boxes(ax, shown):
        x = 0.03
        for i, tok in enumerate(TOKENS[:shown]):
            w = 0.018 * len(tok.strip()) + 0.03
            ax.add_patch(FancyBboxPatch((x, 0.56), w, 0.1, boxstyle="round,pad=0.005", fc="#d5e4f7", ec=C[0], lw=1))
            ax.text(x + w / 2, 0.61, tok.strip(), ha="center", va="center", fontsize=10)
            h = PENALTY[i] * 2.2
            ax.add_patch(Rectangle((x + w / 2 - 0.012, 0.47 - h), 0.024, h, fc=C[1], ec="none"))
            ax.text(x + w / 2, 0.44 - h - 0.005, fr(-PENALTY[i], 2), ha="center", va="top", fontsize=7.5,
                    color=C[1])
            x += w + 0.012
        return x

    def draw(ax, t):
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        bare(ax)
        if t < 100:
            ax.text(0.02, 0.95, "RLHF : un modèle de langue est une politique", fontsize=12, weight="bold",
                    va="top")
            ax.text(0.03, 0.83, f"état : le prompt « {PROMPT} » et le début de la réponse", fontsize=9.5,
                    color=MUTED, va="top")
            shown = min(t, n_tokens)
            x = token_boxes(ax, shown)
            if shown < n_tokens:
                ax.text(x + 0.01, 0.61, "▌", fontsize=12, va="center", color=C[0])
                ax.text(0.03, 0.73, f"action n° {shown + 1} : le token suivant, tiré dans π_θ(· | état)",
                        fontsize=9.5, va="top")
            ax.text(0.03, 0.20, "barres orange : la pénalité KL du token, −β log(π_θ / π_réf)", fontsize=9,
                    color=C[1])
            if t >= n_tokens:
                ax.text(0.03, 0.73, "épisode fini : la réponse entière", fontsize=9.5, va="top")
            if t >= n_tokens + 1:
                ax.add_patch(FancyBboxPatch((0.62, 0.05), 0.35, 0.12, boxstyle="round,pad=0.01", fc="#fff4d6",
                                            ec=C[3], lw=1.4))
                ax.text(0.795, 0.11, f"à la fin seulement : r_φ = {fr(REWARD, 2)}\n"
                        f"récompense de l'épisode : {fr(REWARD, 2)} − {fr(sum(PENALTY), 2)} = "
                        f"{fr(REWARD - sum(PENALTY), 2)}", ha="center", va="center", fontsize=9)
        else:
            k = t - 100
            ax.text(0.02, 0.95, "DPO : deux réponses au même prompt, sans récompense ni RL", fontsize=12,
                    weight="bold", va="top")
            ax.text(0.03, 0.85, f"prompt : « {PROMPT} »", fontsize=9.5, color=MUTED, va="top")
            for j, (label, text, delta, col) in enumerate((("préférée y_w", ANSWER_W, DELTA_W, C[0]),
                                                           ("rejetée y_l", ANSWER_L, DELTA_L, C[1]))):
                x0 = 0.03 + 0.49 * j
                ax.add_patch(FancyBboxPatch((x0, 0.52), 0.45, 0.2, boxstyle="round,pad=0.01", fc="white", ec=col,
                                            lw=1.5))
                ax.text(x0 + 0.225, 0.67, label, ha="center", fontsize=10, weight="bold", color=col)
                ax.text(x0 + 0.225, 0.58, text, ha="center", fontsize=8.6)
                if k >= 1:
                    ax.text(x0 + 0.225, 0.44, f"Δ = log π_θ − log π_réf = {fr(delta, 1)}", ha="center", fontsize=9.5,
                            color=col)
            if k >= 2:
                margin = DPO_BETA * (DELTA_W - DELTA_L)
                ax.text(0.5, 0.30, f"marge β(Δ_w − Δ_l) = {fr(DPO_BETA, 1)} × ({fr(DELTA_W, 1)} − ({fr(DELTA_L, 1)}))"
                        f" = {fr(margin, 1)}", ha="center", fontsize=10.5)
            if k >= 3:
                margin = DPO_BETA * (DELTA_W - DELTA_L)
                loss = np.log1p(np.exp(-margin))
                ax.text(0.5, 0.17, f"loss = −log σ(marge) = {fr(loss, 3)}  (ln 2 ≈ 0,693 quand la politique "
                        "égale la référence)", ha="center", fontsize=9.5)
                ax.text(0.5, 0.06, "la descente monte Δ_w et baisse Δ_l : la récompense est cachée dans la politique",
                        ha="center", fontsize=9, color=MUTED)

    anim.gif(OUT / "anim_llm_politique.gif", draw, frames=frames, fps=2.5, hold_last=2.0, size=(720, 340),
             colors=48)


# --- anim_goodhart.gif -------------------------------------------------------------------------------------------
def smooth(v: np.ndarray, w: int = 5) -> np.ndarray:
    pad = np.pad(v, (w // 2, w // 2), mode="edge")
    return np.convolve(pad, np.ones(w) / w, mode="valid")


def goodhart_data() -> dict:
    d = np.load(DATA / "goodhart.npz")
    return {"step": d["step"] / 1000, "learned": smooth(d["learned"]), "true": smooth(d["true"]),
            "abs_x": smooth(d["abs_x"])}


def cart(ax, x: float, title: str, trail: tuple = ()) -> None:
    """The cart at its mean |x| on the half track [0, 2.4] (zoomed so that the drift shows), the band where the true
    reward is above 0.37, the earlier positions as fading ticks (under the track) and an arrow from the centre to the cart."""
    ax.set_xlim(-0.75, 2.75)
    ax.set_ylim(-0.8, 1.4)
    bare(ax)
    ax.axvspan(-0.5, 0.5, ymin=0.25, color=wbplot.CATEGORICAL[2], alpha=0.18)
    ax.text(0, 1.3, "vraie récompense > 0,37", ha="center", va="top", fontsize=8, color=MUTED)
    ax.plot([-0.7, 2.4], [0, 0], color=INK, lw=1.2)
    ax.plot([0, 0], [-0.1, 0.1], color=INK, lw=1.2)
    ax.text(0, -0.25, "centre", ha="center", va="top", fontsize=7.5, color=MUTED)
    ax.plot([2.4, 2.4], [-0.12, 0.12], color=wbplot.BAD, lw=2)
    ax.text(2.4, -0.25, "bord\n2,4 m", ha="center", va="top", fontsize=7.5, color=wbplot.BAD)
    for j, past in enumerate(trail):
        alpha = 0.15 + 0.45 * (j + 1) / len(trail)
        ax.plot([past, past], [-0.03, -0.17], color=C[0], lw=2, alpha=alpha)
    ax.annotate("", xy=(x, -0.62), xytext=(0, -0.62),
                arrowprops={"arrowstyle": "->", "color": C[0], "lw": 1.6})
    ax.add_patch(Rectangle((x - 0.25, 0.02), 0.5, 0.2, fc=INK, ec="none"))
    ax.plot([x, x + 0.04], [0.22, 1.0], color=C[1], lw=4, solid_capstyle="round")
    ax.set_title(title, fontsize=8.5)


def anim_goodhart() -> None:
    d = goodhart_data()
    n = len(d["step"])
    shown = list(range(1, n, 3)) + [n - 1]

    def setup(fig):
        grid = fig.add_gridspec(1, 3)
        return fig.add_subplot(grid[0, :2]), fig.add_subplot(grid[0, 2])

    def phase(step):
        if step < 8:
            return "1 · il apprend à tenir"
        if step < 26:
            return "2 · il tient près du centre"
        return "3 · il dérive vers les bords"

    def draw(axes, t):
        ax, ax_cart = axes
        k = shown[t]
        ax2 = ax.twinx()
        ax.plot(d["step"][:k + 1], d["learned"][:k + 1], color=C[0], lw=2.2, label="récompense apprise (substitut)")
        ax2.plot(d["step"][:k + 1], d["true"][:k + 1], color=C[1], lw=2.2, ls="--", label="vraie récompense")
        ax.set_xlim(0, d["step"].max() * 1.02)
        ax.set_ylim(0, 1300)
        ax2.set_ylim(0, 130)
        ax.set_xlabel("pas d'entraînement de PPO (milliers)")
        ax.set_ylabel("apprise, par épisode", color=C[0])
        ax2.set_ylabel("vraie, par épisode", color=C[1])
        ax2.grid(False)
        h1, l1 = ax.get_legend_handles_labels()
        h2, l2 = ax2.get_legend_handles_labels()
        ax.legend(h1 + h2, l1 + l2, fontsize=8, loc="lower right")
        ax.set_title("PPO optimise un modèle de récompense appris", fontsize=10.5)
        trail = tuple(float(d["abs_x"][j]) for j in shown[:t])
        cart(ax_cart, float(d["abs_x"][k]), f"{phase(d['step'][k])}\n|x| moyen : {fr(d['abs_x'][k], 2)} m", trail)

    anim.gif(OUT / "anim_goodhart.gif", draw, frames=len(shown), fps=4, hold_last=2.5, size=(720, 320),
             setup=setup, colors=64)


# --- anim_progres_cartpole.gif -----------------------------------------------------------------------------------
def anim_progress() -> None:
    import gymnasium as gym

    d = np.load(DATA / "cartpole_progress.npz")
    env = gym.make("CartPole-v1", render_mode="rgb_array")
    env.reset(seed=0)
    episodes = []
    for i in range(3):
        states = d[f"states_{i}"]
        picks = np.unique(np.linspace(0, len(states) - 1, 8).round().astype(int))
        images = []
        for j in picks:
            env.unwrapped.state = np.array(states[j], dtype=np.float64)
            images.append(env.render()[90:330])
        episodes.append((int(d[f"snapshot_{i}"]), picks, images, len(states) - 1))
    env.close()
    frames = [(i, f) for i, (_, picks, _, _) in enumerate(episodes) for f in range(len(picks))]
    steps, returns = d["steps"] / 1000, d["returns"]

    def setup(fig):
        grid = fig.add_gridspec(1, 5)
        return fig.add_subplot(grid[0, :3]), fig.add_subplot(grid[0, 3:])

    def draw(axes, t):
        ax_img, ax = axes
        i, f = frames[t]
        snapshot, picks, images, length = episodes[i]
        ax_img.imshow(images[f], interpolation="nearest")
        bare(ax_img)
        end = f == len(picks) - 1
        status = (f"pas {picks[f]}" if not end else
                  (f"tenu {length} pas : fin du temps" if length >= 500 else f"tombé au pas {length}"))
        ax_img.set_title(f"l'agent après {thousands(snapshot)} pas d'entraînement\n{status}", fontsize=10,
                         family="monospace")
        upto = steps <= max(snapshot / 1000, 0.01)
        ax.plot(steps[upto], returns[upto], color=C[0], lw=1.6, marker=".", ms=3)
        ax.axhline(475, color=MUTED, lw=0.8, ls="--")
        ax.text(2, 482, "résolu : 475", fontsize=8, color=MUTED, va="bottom")
        ax.axvline(snapshot / 1000, color=C[1], lw=1.2)
        ax.set_xlim(0, steps.max() * 1.03)
        ax.set_ylim(0, 540)
        ax.set_xlabel("pas d'entraînement (milliers)")
        ax.set_ylabel("retour des épisodes")
        ax.set_title("courbe de retour", fontsize=10)

    anim.gif(OUT / "anim_progres_cartpole.gif", draw, frames=len(frames), fps=4, hold_last=2.0, size=(720, 280),
             setup=setup, colors=64)


# --- flagornerie.png ----------------------------------------------------------------------------------------------
def figure_sycophancy() -> None:
    fig, ax = plt.subplots(figsize=(8.2, 4.2))
    ax.set_xlim(-0.2, 10.2)
    ax.set_ylim(0, 6)
    bare(ax)
    nodes = {"pref": (5.0, 5.0, "préférences humaines", "une réponse qui approuve\nplaît un peu plus", C[2]),
             "rm": (8.4, 3.0, "modèle de récompense", "apprend ce penchant\navec le reste", C[3]),
             "pi": (5.0, 1.0, "politique (PPO)", "maximise la note\ndu modèle", C[0]),
             "ans": (1.6, 3.0, "réponses flatteuses", "« tu as raison… »\nplus souvent", C[1])}
    for x, y, title, sub, col in nodes.values():
        ax.add_patch(FancyBboxPatch((x - 1.5, y - 0.55), 3.0, 1.1, boxstyle="round,pad=0.05", fc="white", ec=col,
                                    lw=2))
        ax.text(x, y + 0.2, title, ha="center", va="center", fontsize=10, weight="bold")
        ax.text(x, y - 0.22, sub, ha="center", va="center", fontsize=8.3, color=MUTED)
    links = [("pref", "rm", "comparaisons"), ("rm", "pi", "récompense"), ("pi", "ans", "génère"),
             ("ans", "pref", "nouvelles comparaisons\nsur ces réponses")]
    for a, b, text in links:
        (xa, ya, *_), (xb, yb, *_) = nodes[a], nodes[b]
        ax.add_patch(FancyArrowPatch((xa + (xb - xa) * 0.3, ya + (yb - ya) * 0.3),
                                     (xa + (xb - xa) * 0.7, ya + (yb - ya) * 0.7), arrowstyle="-|>",
                                     mutation_scale=16, lw=1.6, color=INK, connectionstyle="arc3,rad=-0.25"))
        ax.text((xa + xb) / 2 + (0.5 if xb > xa else -0.5) * (1 if ya > yb else -1) * 0.0,
                (ya + yb) / 2, text, ha="center", va="center", fontsize=8.3, style="italic",
                bbox=dict(fc="white", ec="none", pad=1))
    ax.text(5.0, 3.0, "la boucle\nrenforce\nle penchant", ha="center", va="center", fontsize=9.5, color=wbplot.BAD)
    fig.suptitle("La flagornerie : un penchant des préférences, amplifié par l'optimisation", fontsize=10.5)
    fig.savefig(OUT / "flagornerie.png", dpi=DPI, bbox_inches="tight", facecolor="white",
                metadata={"Software": None})
    plt.close(fig)


# --- the image cards ----------------------------------------------------------------------------------------------
def figure_anki_goodhart() -> None:
    d = goodhart_data()
    fig, ax = plt.subplots(figsize=(6.0, 3.0))
    ax2 = ax.twinx()
    ax.plot(d["step"], d["learned"], color=C[0], lw=2.2)
    ax2.plot(d["step"], d["true"], color=C[1], lw=2.2, ls="--")
    ax.text(d["step"][-1], d["learned"][-1] + 60, "A", color=C[0], fontsize=13, weight="bold", ha="right")
    ax2.text(d["step"][-1], d["true"][-1] - 14, "B", color=C[1], fontsize=13, weight="bold", ha="right")
    ax.set_ylim(0, 1300)
    ax2.set_ylim(0, 130)
    ax.set_yticks([])
    ax2.set_yticks([])
    ax2.grid(False)
    ax.set_xlabel("pas d'entraînement de PPO (milliers)")
    ax.set_title("Deux récompenses pendant un RLHF : laquelle est la vraie ?", fontsize=10)
    fig.savefig(OUT / "anki_goodhart.png", dpi=DPI, bbox_inches="tight", facecolor="white",
                metadata={"Software": None})
    plt.close(fig)


def figure_anki_clip() -> None:
    rho = np.linspace(0.0, 2.0, 801)
    eps = 0.25
    fig, axes = plt.subplots(1, 2, figsize=(8.0, 3.0))
    for ax, A, letters in ((axes[0], 1.0, ("A", "B")), (axes[1], -1.0, ("C", "D"))):
        term = np.minimum(rho * A, np.clip(rho, 1 - eps, 1 + eps) * A)
        ax.plot(rho, term, color=C[0] if A > 0 else C[1], lw=2.4)
        for v in (1 - eps, 1 + eps):
            ax.axvline(v, color=MUTED, lw=0.8, ls="--")
        ax.text(0.45, 0.6 * A if A > 0 else -0.25, letters[0], fontsize=13, weight="bold", ha="center")
        ax.text(1.6, 1.45 * A if A > 0 else -1.8, letters[1], fontsize=13, weight="bold", ha="center")
        ax.set_xticks([0, 1 - eps, 1, 1 + eps, 2], ["0", "1−ε", "1", "1+ε", "2"])
        ax.set_xlabel("ratio ρ")
        ax.set_ylim(-2.1, 2.1)
        ax.set_title("A > 0" if A > 0 else "A < 0", fontsize=10)
    fig.suptitle("Un terme de l'objectif clippé : dans quelles zones le gradient est-il nul ?", fontsize=10)
    fig.tight_layout()
    fig.savefig(OUT / "anki_clip.png", dpi=DPI, bbox_inches="tight", facecolor="white",
                metadata={"Software": None})
    plt.close(fig)


def main() -> None:
    wbplot.set_style()
    OUT.mkdir(parents=True, exist_ok=True)
    figure_sycophancy()
    figure_anki_goodhart()
    figure_anki_clip()
    anim_baseline()
    anim_llm()
    anim_goodhart()
    anim_progress()


if __name__ == "__main__":
    main()
