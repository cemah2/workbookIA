#!/usr/bin/env python
"""Draw the figures of bonus chapter B9 (used by Claude).

    python tools/chapters/figures_chB9.py        # offline, about 20 seconds

Writes into chapitres/b9_mesurer/figures/:

- ``carte.png``: the map of the chapter, « de la mesure à la phrase qu'on écrit dans le rapport » (sections 209.1 to
  209.7 as a chain, the traps of 209.6 on the side, an invented report sentence at the end);
- ``anim_intervalle.gif`` (+ PNG twin and step-by-step sheet): a classifier of true accuracy 0.75, test sets of 40 to
  10 240 examples: the cloud of 1 000 bootstrap accuracies and its 95 % interval contract around the truth, while the
  widths are reported against n on a log scale next to 2 × 1.96 × sqrt(p (1 - p) / n);
- ``anim_vingt_modeles.gif``: twenty logistic regressions that see 3 of 20 features of equal weight (the same true
  accuracy, by symmetry) are scored on one validation of 250 examples, one bar per frame, the leader in orange; the
  winner is then scored on 20 000 new examples and falls back to the common truth;
- ``puissance.png``: the power of the two-sided z-test (alpha = 0.05) against the examples per group, for an
  accuracy of 0.70 and gaps of 1, 2 and 4 points (the 80 % line and the three sizes);
- ``folds.png``: the training sets of a 5-fold cross-validation overlap on 3/4 of their examples;
- ``peeking.png``: thirty A/A tests followed day by day: the z statistic of each walks, the ones that cross ±1.96
  at least once are orange, against the share at the end only;
- ``anki_intervalles.png`` (card image): two overlapping intervals and the paired difference that excludes 0;
- ``anki_puissance.png`` (card image): a power curve with an unlabelled point to read.

Nothing is downloaded. No figure uses California, Penguins or the numbers of the paper exercises (B9.1: 2 000
examples and 0.5 point; B9.3: its table; B9.4: ten folds; B9.5: 2 points at 85 %), nor the outcome of a 🔮
(B9.12 measures ratios on California, B9.17 a gap of one point on 2 000 examples, B9.22 twenty days of 500 visitors).
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.patches import FancyBboxPatch  # noqa: E402
from scipy import stats  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from wb import anim  # noqa: E402
from wb import eval_data  # noqa: E402
from wb import plot as wbplot  # noqa: E402

OUT = ROOT / "chapitres" / "b9_mesurer" / "figures"
C = wbplot.CATEGORICAL
INK, MUTED = wbplot.TEXT, wbplot.TEXT_MUTED
DPI = 110


def fr(x: float, digits: int = 2, sign: bool = False) -> str:
    s = f"{x:+.{digits}f}" if sign else f"{x:.{digits}f}"
    return s.replace(".", ",").replace("-", "−")


def pct(x: float, digits: int = 1) -> str:
    return fr(100 * x, digits) + " %"


def _clean(ax) -> None:
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)


# --- carte.png -------------------------------------------------------------------------------------------------------
def figure_map() -> None:
    steps = [
        ("la mesure", "209.1", "un score sur\nn exemples : une\nvariable aléatoire"),
        ("l'incertitude", "209.1 · 209.2", "erreur standard,\nintervalle\npar bootstrap"),
        ("la comparaison", "209.2 · 209.3", "bootstrap apparié,\nMcNemar, permutation,\nt corrigé"),
        ("la décision", "209.4 · 209.5", "puissance, taille\ndu test, A/B test\nsans regarder trop tôt"),
        ("le rapport", "209.7", "estimation, intervalle,\ntest, graines,\nprotocole"),
    ]
    fig, ax = plt.subplots(figsize=(10.6, 4.2))
    ax.set_xlim(0, 5)
    ax.set_ylim(0, 1)
    ax.axis("off")
    ax.text(2.5, 0.98, "De la mesure à la phrase qu'on écrit dans le rapport", ha="center", va="top", fontsize=12.5,
            fontweight="bold", color=INK)
    for k, (tag, where, text) in enumerate(steps):
        x0, y0 = k + 0.06, 0.5
        color = C[0] if k < 4 else C[1]
        ax.add_patch(FancyBboxPatch((x0, y0), 0.88, 0.3, boxstyle="round,pad=0.01,rounding_size=0.03", fc=color,
                                    ec=color, lw=1.4, alpha=0.14))
        ax.add_patch(FancyBboxPatch((x0, y0), 0.88, 0.3, boxstyle="round,pad=0.01,rounding_size=0.03", fc="none",
                                    ec=color, lw=1.4))
        ax.text(k + 0.5, y0 + 0.255, tag, ha="center", va="center", fontsize=10, fontweight="bold", color=color)
        ax.text(k + 0.5, y0 + 0.205, where, ha="center", va="center", fontsize=7.5, color=MUTED)
        ax.text(k + 0.5, y0 + 0.085, text, ha="center", va="center", fontsize=8, color=INK, linespacing=1.15)
        if k < len(steps) - 1:
            ax.annotate("", xy=(k + 1.06, y0 + 0.15), xytext=(k + 0.94, y0 + 0.15),
                        arrowprops=dict(arrowstyle="-|>", color=MUTED, lw=1.1))
    # the traps, under the chain, pointing up to every step
    ax.add_patch(FancyBboxPatch((0.4, 0.2), 3.2, 0.17, boxstyle="round,pad=0.01,rounding_size=0.03", fc="white",
                                ec=C[3], lw=1.6))
    ax.text(2.0, 0.32, "les pièges · 209.6", ha="center", va="center", fontsize=10, fontweight="bold", color=C[3])
    ax.text(2.0, 0.25, "choisir sur le test · garder le meilleur de vingt · fuite · arrêter trop tôt · p-hacking",
            ha="center", va="center", fontsize=8.4, color=INK)
    for k in range(4):
        ax.annotate("", xy=(k + 0.5, 0.49), xytext=(min(max(k + 0.5, 0.6), 3.4), 0.375),
                    arrowprops=dict(arrowstyle="-|>", color=C[3], lw=0.9, ls="--"))
    ax.text(4.5, 0.36, "« B bat A de 1,2 point\nd'accuracy, IC 95 %\n[0,3 ; 2,1], McNemar\np = 0,01 ; 3 graines ;\ntest "
                       "ouvert une fois »", ha="center", va="top", fontsize=8.2, color=INK, style="italic")
    fig.savefig(OUT / "carte.png", dpi=DPI, bbox_inches="tight", facecolor="white")
    plt.close(fig)


# --- anim_intervalle.gif ---------------------------------------------------------------------------------------------
P_TRUE = 0.75
SIZES = [40, 80, 160, 320, 640, 1280, 2560, 5120, 10240]
N_BOOT = 1000


def _bootstrap_cloud(n: int, seed: int) -> tuple[float, np.ndarray]:
    rng = np.random.default_rng(seed)
    right = (rng.random(n) < P_TRUE).astype(float)          # one test set of n examples
    draws = rng.integers(0, n, size=(N_BOOT, n))            # 1 000 resamples, all at once
    return float(right.mean()), right[draws].mean(axis=1)


CLOUDS = [_bootstrap_cloud(n, 100 + k) for k, n in enumerate(SIZES)]


def _setup_interval(fig):
    grid = fig.add_gridspec(1, 2, width_ratios=[1.35, 1], wspace=0.32)
    return [fig.add_subplot(grid[0, 0]), fig.add_subplot(grid[0, 1])]


def _draw_interval(axes, t: int) -> None:
    ax, bx = axes
    n = SIZES[t]
    estimate, cloud = CLOUDS[t]
    low, high = np.percentile(cloud, [2.5, 97.5])
    rng = np.random.default_rng(7)
    jitter = rng.uniform(-0.32, 0.32, size=N_BOOT)
    ax.set_xlim(0.5, 1.0)
    ax.set_xticks([0.5, 0.6, 0.7, 0.8, 0.9, 1.0], ["0,5", "0,6", "0,7", "0,8", "0,9", "1"])
    ax.set_ylim(-1, 1)
    ax.axvline(P_TRUE, color=MUTED, lw=1.2, ls="--")
    ax.text(P_TRUE, 0.9, "vraie accuracy 0,75", ha="center", fontsize=8.5, color=MUTED)
    ax.scatter(cloud, jitter, s=5, color=C[0], alpha=0.25, lw=0)
    ax.plot([low, high], [-0.55, -0.55], color=C[1], lw=4, solid_capstyle="butt")
    ax.plot([estimate], [-0.55], "o", color=INK, ms=6)
    ax.text((low + high) / 2, -0.8, f"IC 95 % [{fr(low, 3)} ; {fr(high, 3)}]", ha="center", fontsize=9,
            color=C[1], family="monospace")
    ax.set_yticks([])
    ax.set_xlabel("accuracy d'un rééchantillon (1 000 tirages)")
    ax.set_title(f"un test de n = {n:,} exemples".replace(",", " "), fontsize=11)
    _clean(ax)
    ax.spines["left"].set_visible(False)

    ns = np.array(SIZES, dtype=float)
    bx.set_xscale("log")
    bx.set_xlim(30, 14000)
    bx.set_ylim(0, 0.32)
    grid = np.geomspace(30, 14000, 100)
    bx.plot(grid, 2 * 1.96 * np.sqrt(P_TRUE * (1 - P_TRUE) / grid), color=MUTED, lw=1.2, ls="--",
            label="2 × 1,96 × √(p(1 − p)/n)")
    widths = [np.diff(np.percentile(CLOUDS[k][1], [2.5, 97.5]))[0] for k in range(t + 1)]
    bx.plot(ns[:t + 1], widths, "o-", color=C[1], ms=5, lw=1.6, label="largeur mesurée")
    bx.set_xticks([100, 1000, 10000], ["100", "1 000", "10 000"])
    bx.set_yticks([0, 0.1, 0.2, 0.3], ["0", "0,10", "0,20", "0,30"])
    bx.set_xlabel("n (échelle logarithmique)")
    bx.set_title("largeur de l'intervalle", fontsize=11)
    bx.legend(fontsize=7.8, loc="upper right", frameon=False)
    bx.text(40, 0.015, "n × 4 → largeur ÷ 2", fontsize=8.5, color=INK)
    _clean(bx)


def anim_interval() -> None:
    anim.gif(OUT / "anim_intervalle.gif", _draw_interval, frames=len(SIZES), fps=2, hold_last=2.5,
             size=(720, 330), setup=_setup_interval)


# --- anim_vingt_modeles.gif ------------------------------------------------------------------------------------------
N_MODELS, N_VAL_ANIM = 20, 250


def _twenty() -> tuple[np.ndarray, np.ndarray, float]:
    from sklearn.linear_model import LogisticRegression

    X_train, y_train = eval_data.symmetric_data(1500, seed=301)
    X_val, y_val = eval_data.symmetric_data(N_VAL_ANIM, seed=302)
    X_new, y_new = eval_data.symmetric_data(20_000, seed=303)
    val, new = [], []
    for k in range(N_MODELS):
        cols = eval_data.window(k)
        model = LogisticRegression().fit(X_train[:, cols], y_train)
        val.append(model.score(X_val[:, cols], y_val))
        new.append(model.score(X_new[:, cols], y_new))
    return np.array(val), np.array(new), float(np.mean(new))


VAL20, NEW20, TRUTH20 = _twenty()
WINNER = int(np.argmax(VAL20))


def _draw_twenty(ax, t: int) -> None:
    shown = min(t + 1, N_MODELS)
    reveal = t >= N_MODELS
    ax.set_xlim(-0.8, N_MODELS - 0.2)
    ax.set_ylim(0.5, 0.72)
    ax.axhline(TRUTH20, color=MUTED, lw=1.2, ls="--")
    ax.text(N_MODELS - 0.3, 0.712, f"- - - valeur vraie commune ≈ {fr(TRUTH20, 3)}", ha="right", va="top",
            fontsize=8.5, color=MUTED)
    leader = int(np.argmax(VAL20[:shown]))
    for k in range(shown):
        color = C[1] if k == leader else C[0]
        alpha = 1.0 if k == leader else 0.55
        ax.bar(k, VAL20[k] - 0.5, bottom=0.5, color=color, alpha=alpha, width=0.75)
    if reveal:
        ax.bar(WINNER + 0.0, NEW20[WINNER] - 0.5, bottom=0.5, color="none", ec=INK, lw=1.8, width=0.75, hatch="//")
        ax.annotate(f"revu sur 20 000 exemples neufs (hachures) : {fr(NEW20[WINNER], 3)}",
                    xy=(WINNER, NEW20[WINNER] - 0.01), xytext=(-0.5, 0.672),
                    fontsize=9, color=INK, arrowprops=dict(arrowstyle="-|>", color=INK, lw=0.9))
    ax.text(-0.5, 0.712, f"meilleur en validation : modèle {leader + 1}, {fr(VAL20[leader], 3)}", fontsize=9.5,
            color=C[1], family="monospace", va="top")
    ax.set_xticks(range(N_MODELS), [str(k + 1) for k in range(N_MODELS)], fontsize=7.5)
    ax.set_yticks([0.5, 0.55, 0.6, 0.65, 0.7], ["0,50", "0,55", "0,60", "0,65", "0,70"])
    ax.set_xlabel("modèle (même valeur vraie, par symétrie)")
    ax.set_ylabel(f"accuracy sur {N_VAL_ANIM} exemples")
    ax.set_title("Vingt modèles identiques : le meilleur a l'air bon", fontsize=11.5)
    _clean(ax)


def anim_twenty() -> None:
    anim.gif(OUT / "anim_vingt_modeles.gif", _draw_twenty, frames=N_MODELS + 2, fps=4, hold_last=3.0,
             size=(720, 340))


# --- puissance.png ---------------------------------------------------------------------------------------------------
def power(n, p1: float, gap: float, alpha: float = 0.05):
    p2 = p1 + gap
    p_bar = (p1 + p2) / 2
    z_a = stats.norm.ppf(1 - alpha / 2)
    n = np.asarray(n, dtype=float)
    return stats.norm.cdf((abs(gap) * np.sqrt(n) - z_a * np.sqrt(2 * p_bar * (1 - p_bar)))
                          / np.sqrt(p1 * (1 - p1) + p2 * (1 - p2)))


def size_for(p1: float, gap: float, target: float = 0.8, alpha: float = 0.05) -> int:
    p2 = p1 + gap
    p_bar = (p1 + p2) / 2
    num = (stats.norm.ppf(1 - alpha / 2) * np.sqrt(2 * p_bar * (1 - p_bar))
           + stats.norm.ppf(target) * np.sqrt(p1 * (1 - p1) + p2 * (1 - p2)))
    return int(np.ceil(num ** 2 / gap ** 2))


def figure_power() -> None:
    fig, ax = plt.subplots(figsize=(7.2, 3.6))
    n = np.geomspace(50, 100_000, 300)
    for gap, color, style in ((0.04, C[0], "-"), (0.02, C[1], "--"), (0.01, C[2], "-.")):
        ax.plot(n, power(n, 0.70, gap), color=color, lw=2, ls=style, label=f"écart vrai {fr(100 * gap, 0)} points")
        need = size_for(0.70, gap)
        ax.plot([need], [0.8], "o", color=color, ms=6)
        ax.text(need * 1.08, 0.74, f"{need:,}".replace(",", " "), fontsize=8.5, color=color)
    ax.axhline(0.8, color=MUTED, lw=0.9, ls=":")
    ax.text(60, 0.82, "puissance 80 %", fontsize=8.5, color=MUTED)
    ax.set_xscale("log")
    ax.set_ylim(0, 1.02)
    ax.set_xticks([100, 1000, 10_000, 100_000], ["100", "1 000", "10 000", "100 000"])
    ax.set_yticks([0, 0.2, 0.4, 0.6, 0.8, 1.0], ["0", "20 %", "40 %", "60 %", "80 %", "100 %"])
    ax.set_xlabel("exemples par groupe (échelle logarithmique)")
    ax.set_ylabel("chance de voir l'écart")
    ax.set_title("Accuracy de 0,70, test bilatéral à 5 %", fontsize=11)
    ax.legend(fontsize=8.5, frameon=False, loc="lower right")
    _clean(ax)
    fig.savefig(OUT / "puissance.png", dpi=DPI, bbox_inches="tight", facecolor="white")
    plt.close(fig)


# --- folds.png -------------------------------------------------------------------------------------------------------
def figure_folds() -> None:
    k = 5
    fig, ax = plt.subplots(figsize=(7.2, 2.6))
    for i in range(k):
        for j in range(k):
            test = i == j
            ax.add_patch(plt.Rectangle((j, k - 1 - i), 0.96, 0.8, fc=C[1] if test else C[0],
                                       alpha=0.85 if test else 0.25, ec="white"))
        ax.text(-0.15, k - 1 - i + 0.4, f"tour {i + 1}", ha="right", va="center", fontsize=9)
    ax.text(k + 0.15, k - 0.6, "entraînement (bleu) :\ndeux tours quelconques\nen partagent 3/4", fontsize=8.8,
            va="top", color=INK)
    ax.text(k + 0.15, 1.3, "test (orange) :\ndisjoints d'un tour\nà l'autre", fontsize=8.8, va="top", color=C[1])
    ax.set_xlim(-1.2, k + 2.4)
    ax.set_ylim(-0.2, k)
    ax.axis("off")
    ax.set_title("Validation croisée à 5 folds : les scores des tours ne sont pas indépendants", fontsize=10.5)
    fig.savefig(OUT / "folds.png", dpi=DPI, bbox_inches="tight", facecolor="white")
    plt.close(fig)


# --- peeking.png -----------------------------------------------------------------------------------------------------
def figure_peeking() -> None:
    rng = np.random.default_rng(41)
    days, per_day, rate, runs = 30, 300, 0.10, 30
    a = rng.binomial(per_day, rate, size=(runs, days)).cumsum(axis=1)
    b = rng.binomial(per_day, rate, size=(runs, days)).cumsum(axis=1)
    n = per_day * np.arange(1, days + 1)
    pooled = (a + b) / (2 * n)
    z = (b / n - a / n) / np.sqrt(2 * pooled * (1 - pooled) / n)
    crossed = (np.abs(z) > 1.96).any(axis=1)
    fig, ax = plt.subplots(figsize=(7.2, 3.4))
    for r in range(runs):
        ax.plot(np.arange(1, days + 1), z[r], color=C[1] if crossed[r] else C[0], lw=1.4 if crossed[r] else 0.8,
                alpha=0.95 if crossed[r] else 0.4)
    ax.axhspan(1.96, 3.5, color=C[1], alpha=0.07)
    ax.axhspan(-3.5, -1.96, color=C[1], alpha=0.07)
    ax.axhline(1.96, color=MUTED, lw=0.9, ls="--")
    ax.axhline(-1.96, color=MUTED, lw=0.9, ls="--")
    ax.set_ylim(-3.5, 3.5)
    ax.set_xlim(1, days)
    end = int((np.abs(z[:, -1]) > 1.96).sum())
    ax.set_title(f"30 A/A tests (aucun écart vrai) : {int(crossed.sum())} franchissent ±1,96 au moins un jour, "
                 f"{end} le dernier jour", fontsize=10)
    ax.set_xlabel("jour (la statistique z recalculée chaque soir)")
    ax.set_ylabel("z")
    _clean(ax)
    fig.savefig(OUT / "peeking.png", dpi=DPI, bbox_inches="tight", facecolor="white")
    plt.close(fig)


# --- anki_*.png ------------------------------------------------------------------------------------------------------
def anki_intervals() -> None:
    """Two overlapping intervals (an invented F1) and the paired difference, without its verdict."""
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(7.0, 2.3), gridspec_kw={"width_ratios": [1.3, 1], "wspace": 0.35})
    for k, (name, est, low, high) in enumerate((("modèle A", 0.812, 0.793, 0.830), ("modèle B", 0.798, 0.779, 0.817))):
        ax.plot([low, high], [1 - k, 1 - k], color=C[0], lw=3)
        ax.plot([est], [1 - k], "o", color=INK, ms=5)
        ax.text(0.772, 1 - k, name, ha="right", va="center", fontsize=9)
    ax.set_xlim(0.745, 0.84)
    ax.set_ylim(-0.6, 1.6)
    ax.set_xticks([0.78, 0.80, 0.82, 0.84], ["0,78", "0,80", "0,82", "0,84"])
    ax.set_yticks([])
    ax.set_title("F1 de chaque modèle (IC 95 %)", fontsize=9.5)
    bx.plot([0.004, 0.024], [0, 0], color=C[1], lw=3)
    bx.plot([0.014], [0], "o", color=INK, ms=5)
    bx.axvline(0, color=MUTED, lw=1, ls=":")
    bx.set_xlim(-0.02, 0.03)
    bx.set_ylim(-0.6, 0.6)
    bx.set_xticks([-0.02, 0, 0.02], ["−0,02", "0", "+0,02"])
    bx.set_yticks([])
    bx.set_title("A − B, bootstrap apparié", fontsize=9.5)
    for a in (ax, bx):
        _clean(a)
        a.spines["left"].set_visible(False)
    fig.savefig(OUT / "anki_intervalles.png", dpi=DPI, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def anki_power() -> None:
    """A power curve (accuracy 0.60, gap 3 points) and an unlabelled point to read."""
    fig, ax = plt.subplots(figsize=(5.6, 3.0))
    n = np.geomspace(100, 50_000, 200)
    ax.plot(n, power(n, 0.60, 0.03), color=C[0], lw=2)
    ax.plot([1000], [power(1000, 0.60, 0.03)], "o", color=C[1], ms=8)
    ax.axhline(0.8, color=MUTED, lw=0.9, ls=":")
    ax.set_xscale("log")
    ax.set_ylim(0, 1.02)
    ax.set_xticks([100, 1000, 10_000], ["100", "1 000", "10 000"])
    ax.set_yticks([0, 0.2, 0.4, 0.6, 0.8, 1.0], ["0", "20 %", "40 %", "60 %", "80 %", "100 %"])
    ax.set_xlabel("exemples par groupe")
    ax.set_ylabel("puissance")
    ax.set_title("accuracy 0,60, écart vrai 3 points", fontsize=10)
    _clean(ax)
    fig.savefig(OUT / "anki_puissance.png", dpi=DPI, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    wbplot.set_style()
    figure_map()
    figure_power()
    figure_folds()
    figure_peeking()
    anki_intervals()
    anki_power()
    anim_interval()
    anim_twenty()
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import schemas                        # session 81: the box-and-arrow diagram(s) of 209.5
    schemas.draw("b9")


if __name__ == "__main__":
    main()
