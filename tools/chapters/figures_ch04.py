#!/usr/bin/env python
"""Draw the figures of the course sheet of chapter 4 (used by Claude).

    python tools/chapters/figures_ch04.py

Writes small PNG files (and one animated GIF with its PNG twin) into chapitres/ch04_bayes/figures/. Every
figure is computed from the running examples of the sheet (never copied from the book): the fair coin and the
coin of bias 0.9, the posterior-prior loop, a run of 40 flips, five then 500 hypotheses on the bias of a coin,
the Beta posterior with its credible interval. Session 80 (V2, A1-40 to A1-43) adds the animation of the wall
(``anim_mur_bayes.gif``: exclude, renormalise, again), the screening in natural frequencies
(``depistage_10000.png``), the log scale of the underflow (``underflow_log.png``) and two pictures for the
flashcards (``anki_mur.png``, ``anki_concentration.png``). None of them uses the numbers of an exercise.
Deterministic: running the script twice gives the same bytes (docs/VISUELS.md §2).
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle  # noqa: E402
from scipy import stats  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from wb import anim  # noqa: E402
from wb import figures as wbf  # noqa: E402
from wb import plot as wbplot  # noqa: E402

OUT = ROOT / "chapitres" / "ch04_bayes" / "figures"
C = wbplot.CATEGORICAL
FAIR, RIGGED = C[0], C[1]          # blue for the fair coin, orange for the rigged one
FADED = "#efeeea"                  # an excluded zone of the wall
fr = wbf.fr
save = wbf.saver(OUT)


def _bare(ax) -> None:
    ax.set_xticks([])
    ax.set_yticks([])
    ax.grid(False)
    for side in ("left", "bottom", "top", "right"):
        ax.spines[side].set_visible(False)


# ---------------------------------------------------------------------------
def fig_wall() -> None:
    """The painted wall of the sheet's example: fair coin or coin of bias 0.9, then heads is observed."""
    p_fair, bias = 0.5, 0.9
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 3.9))
    titles = ["(a) le choix de la pièce : le prior",
              "(b) chaque zone découpée en face / pile :\nles vraisemblances",
              "(c) on a vu face : seules les zones « face »\nrestent possibles"]
    for k, (ax, title) in enumerate(zip(axes, titles)):
        zones = [  # (x, y, width, height, colour, label, is_heads)
            (0, 0, p_fair, 1, FAIR, "équilibrée", None),
            (p_fair, 0, 1 - p_fair, 1, RIGGED, "truquée (biais 0,9)", None),
        ] if k == 0 else [
            (0, 0.5, p_fair, 0.5, FAIR, "équilibrée, face\naire 0,25", True),
            (0, 0, p_fair, 0.5, FAIR, "équilibrée, pile\naire 0,25", False),
            (p_fair, 1 - bias, 1 - p_fair, bias, RIGGED, "truquée, face\naire 0,45", True),
            (p_fair, 0, 1 - p_fair, 1 - bias, RIGGED, "truquée, pile : 0,05", False),
        ]
        for x, y, w, h, colour, label, heads in zones:
            faded = k == 2 and heads is False
            ax.add_patch(Rectangle((x, y), w, h, facecolor=FADED if faded else colour,
                                   alpha=1 if faded else (0.30 if heads is not False else 0.16),
                                   edgecolor="white", lw=3))
            ax.text(x + w / 2, y + h / 2, label, ha="center", va="center", fontsize=9.5,
                    color=wbplot.TEXT_MUTED if faded else wbplot.TEXT)
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.set_aspect("equal")
        _bare(ax)
        ax.set_title(title, fontsize=10, weight="normal")
    axes[2].text(0.5, -0.14, "P(équilibrée | face) = 0,25 / (0,25 + 0,45) ≈ 0,357", ha="center", va="top",
                 fontsize=10, transform=axes[2].transAxes)
    axes[0].text(0.5, -0.14, "P(équilibrée) = P(truquée) = 0,5", ha="center", va="top", fontsize=10,
                 transform=axes[0].transAxes)
    axes[1].text(0.5, -0.14, "P(face | équilibrée) = 0,5 ; P(face | truquée) = 0,9", ha="center", va="top",
                 fontsize=10, transform=axes[1].transAxes)
    fig.suptitle("Le mur peint : la probabilité d'une zone est son aire ; observer « face », c'est ne garder "
                 "que les zones « face » et renormaliser", fontsize=10.5, y=1.02)
    save(fig, "mur_bayes.png")


# ---------------------------------------------------------------------------
# The animation of the wall (A1-40): exclude the « pile » zones, renormalise, flip again.
WALL_LIKELIHOODS = (0.5, 0.9)              # P(heads | fair), P(heads | rigged): the sheet's example
WALL_FLIPS = ("face", "face", "face")      # three heads: the rigged zone takes over the wall
STRETCH_STEPS = 3                          # intermediate frames of the renormalisation


def _wall_frames() -> list[dict]:
    """The state of every frame of the animation: widths of the two columns, phase, round, caption."""
    frames = []
    widths = np.array([0.5, 0.5])
    frames.append(dict(phase="prior", widths=widths, heights=np.ones(2), round=0, stretch=1.0))
    for k, flip in enumerate(WALL_FLIPS, start=1):
        lik = np.array(WALL_LIKELIHOODS) if flip == "face" else 1 - np.array(WALL_LIKELIHOODS)
        frames.append(dict(phase="split", widths=widths, heights=lik, round=k, stretch=0.0))
        frames.append(dict(phase="exclude", widths=widths, heights=lik, round=k, stretch=0.0))
        new_widths = widths * lik / np.sum(widths * lik)
        for s in np.linspace(0, 1, STRETCH_STEPS + 1)[1:]:
            frames.append(dict(phase="stretch", widths=widths, new_widths=new_widths, heights=lik, round=k,
                               stretch=float(s)))
        widths = new_widths
    return frames


def _wall_axes(fig):
    """A fixed square for the wall (no automatic layout: the landmark must not move between frames)."""
    fig.set_layout_engine("none")
    return fig.add_axes([0.22, 0.17, 0.56, 0.66])


def _draw_wall_state(ax, state: dict, *, caption: bool = True) -> None:
    """Draw one frame of the wall: the fixed square, the two coins, the heads / tails split, the exclusion."""
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_aspect("equal")
    _bare(ax)
    phase, widths, heights = state["phase"], state["widths"], state["heights"]
    s = state["stretch"]
    if phase == "stretch":
        widths = (1 - s) * widths + s * state["new_widths"]
        heights = (1 - s) * heights + s * np.ones(2)
    x0 = 0.0
    names = ("équilibrée", "truquée")
    for w, h, colour, name, lik in zip(widths, heights, (FAIR, RIGGED), names, WALL_LIKELIHOODS):
        if phase in ("split", "exclude"):
            ax.add_patch(Rectangle((x0, 0), w, 1 - h, facecolor=FADED if phase == "exclude" else colour,
                                   alpha=1 if phase == "exclude" else 0.16, edgecolor="white", lw=3))
            if w > 0.14 and 1 - h > 0.09:
                ax.text(x0 + w / 2, (1 - h) / 2, f"pile {fr(1 - lik, 1)}", ha="center", va="center", fontsize=9,
                        color=wbplot.TEXT_MUTED if phase == "exclude" else wbplot.TEXT)
        ax.add_patch(Rectangle((x0, 1 - h), w, h, facecolor=colour, alpha=0.30, edgecolor="white", lw=3))
        if w > 0.2:
            label = name if phase == "prior" or (phase == "stretch" and s == 1.0) else f"{name}\nface {fr(lik, 1)}"
            ax.text(x0 + w / 2, 1 - h / 2, label, ha="center", va="center", fontsize=9.5)
        elif w > 0.1:
            ax.text(x0 + w / 2, 1 - h / 2, name[:3] + ".", ha="center", va="center", fontsize=9)
        x0 += w
    ax.add_patch(Rectangle((0, 0), 1, 1, fill=False, edgecolor=wbplot.TEXT_MUTED, lw=1.2))
    k = state["round"]
    if phase == "prior":
        title = "Avant tout lancer : le mur est partagé selon le prior"
    elif phase == "split":
        title = f"Lancer {k} : chaque zone est découpée en face / pile\n(les vraisemblances)"
    elif phase == "exclude":
        title = f"Lancer {k} : face ! Les zones « pile » sont exclues"
    elif s < 1.0:
        title = f"Lancer {k} : les zones restantes s'étirent pour remplir\nle mur (renormalisation)"
    else:
        title = f"Après {k} lancer{'s' if k > 1 else ''} : le nouveau mur est le prior\ndu lancer suivant"
    fig = ax.figure
    fig.text(0.5, 0.975, title, ha="center", va="top", fontsize=10.5)
    if caption:
        shown = widths if phase != "stretch" or s == 1.0 else state["widths"]
        if phase == "exclude":
            areas = shown * heights
            text = (f"aires restantes : {fr(areas[0], 2)} + {fr(areas[1], 2)} = {fr(areas.sum(), 2)}"
                    " (l'évidence)")
        else:
            text = f"P(équilibrée) = {fr(shown[0], 2)}    P(truquée) = {fr(shown[1], 2)}"
        fig.text(0.5, 0.115, text, ha="center", va="top", fontsize=10, family="monospace")
        fig.text(0.5, 0.045, "une pièce équilibrée ou une pièce de biais 0,9, prior 0,5 chacune · lancers : "
                 f"{', '.join(WALL_FLIPS)}", ha="center", va="top", fontsize=8.5, color=wbplot.TEXT_MUTED)


def anim_wall() -> anim.GifInfo:
    frames = _wall_frames()

    def draw(ax, t):
        _draw_wall_state(ax, frames[t])

    return anim.gif(OUT / "anim_mur_bayes.gif", draw, frames=len(frames), fps=2.5, hold_last=1.5,
                    size=(640, 460), colors=64, setup=_wall_axes)


def fig_anki_wall() -> None:
    """Flashcard picture: the wall after « face », tails zones excluded, no numbers of the posterior."""
    state = _wall_frames()[2]                                   # round 1, phase « exclude »
    fig = plt.figure(figsize=(4.6, 3.9))
    ax = fig.add_axes([0.12, 0.05, 0.76, 0.76])
    _draw_wall_state(ax, state, caption=False)
    for text in list(fig.texts):
        text.remove()
    fig.text(0.5, 0.95, "une pièce équilibrée ou une pièce de biais 0,9\n(prior 0,5 chacune) : on a vu face",
             ha="center", va="top", fontsize=9.5)
    save(fig, "anki_mur.png")


# ---------------------------------------------------------------------------
def fig_loop() -> None:
    """The posterior-prior loop as a diagram (the map of the chapter)."""
    fig, ax = plt.subplots(figsize=(10.5, 4.0))
    _bare(ax)
    ax.set_xlim(0, 10.5)
    ax.set_ylim(-0.75, 3.6)
    boxes = {
        "prior": (0.3, 1.45, "prior\nP(H)", C[0]),
        "joint": (3.75, 1.45, "produit\nP(o | H) · P(H)", C[3]),
        "post": (7.2, 1.45, "posterior\nP(H | o)", C[2]),
    }
    for x, y, text, colour in boxes.values():
        ax.add_patch(FancyBboxPatch((x, y), 2.7, 1.0, boxstyle="round,pad=0.08", facecolor=colour, alpha=0.18,
                                    edgecolor=colour, lw=1.6))
        ax.text(x + 1.35, y + 0.5, text, ha="center", va="center", fontsize=11)
    arrow = dict(arrowstyle="-|>", mutation_scale=16, color=wbplot.TEXT_MUTED, lw=1.5)
    ax.add_patch(FancyArrowPatch((3.05, 1.95), (3.7, 1.95), **arrow))
    ax.add_patch(FancyArrowPatch((6.5, 1.95), (7.15, 1.95), **arrow))
    ax.text(3.37, 2.55, "× vraisemblance\nde l'observation o", ha="center", va="bottom", fontsize=9.3,
            color=wbplot.TEXT_MUTED)
    ax.text(6.83, 2.55, "÷ évidence P(o)\n(la somme des produits)", ha="center", va="bottom", fontsize=9.3,
            color=wbplot.TEXT_MUTED)
    ax.add_patch(FancyArrowPatch((8.55, 1.4), (1.65, 1.4), connectionstyle="arc3,rad=-0.35", **arrow))
    ax.text(5.1, -0.55, "observation suivante : le posterior devient le nouveau prior", ha="center", va="bottom",
            fontsize=10)
    fig.suptitle("La boucle posterior → prior (une observation à chaque tour)", fontsize=10.5, y=0.98)
    save(fig, "boucle.png")


# ---------------------------------------------------------------------------
def fig_screening() -> None:
    """The screening test in natural frequencies (A1-42): 10 000 people, the precision is a posterior."""
    n, prevalence, sensitivity, specificity = 10_000, 0.02, 0.90, 0.95
    sick = round(n * prevalence)
    healthy = n - sick
    tp, fn = round(sick * sensitivity), sick - round(sick * sensitivity)
    tn = round(healthy * specificity)
    fp = healthy - tn
    fig, ax = plt.subplots(figsize=(10.5, 4.6))
    _bare(ax)
    ax.set_xlim(0, 10.5)
    ax.set_ylim(0, 5.2)

    def box(x, y, text, colour, w=2.3, h=0.78, fontsize=10.5, bold=False):
        ax.add_patch(FancyBboxPatch((x - w / 2, y - h / 2), w, h, boxstyle="round,pad=0.06", facecolor=colour,
                                    alpha=0.18, edgecolor=colour, lw=1.6))
        ax.text(x, y, text, ha="center", va="center", fontsize=fontsize, weight="bold" if bold else "normal")

    def link(x1, y1, x2, y2, label):
        ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>", mutation_scale=14,
                                     color=wbplot.TEXT_MUTED, lw=1.3, shrinkA=14, shrinkB=14))
        ax.text((x1 + x2) / 2 + (0.28 if x2 > x1 else -0.28), (y1 + y2) / 2, label, ha="left" if x2 > x1 else "right",
                va="center", fontsize=8.8, color=wbplot.TEXT_MUTED)

    muted = wbplot.TEXT_MUTED
    box(5.25, 4.6, f"{fr(n, 0)} personnes", muted, w=2.6)
    box(2.4, 3.1, f"{sick} malades", RIGGED)
    box(8.1, 3.1, f"{fr(healthy, 0)} saines", FAIR)
    link(5.25, 4.6, 2.4, 3.1, "2 % (le prior :\nla prévalence)")
    link(5.25, 4.6, 8.1, 3.1, "98 %")
    box(1.1, 1.5, f"{fn} négatifs", RIGGED, w=2.0)
    box(3.7, 1.5, f"{tp} positifs", RIGGED, w=2.0)
    box(6.8, 1.5, f"{fp} positifs", FAIR, w=2.0)
    box(9.4, 1.5, f"{fr(tn, 0)} négatifs", FAIR, w=2.0)
    link(2.4, 3.1, 1.1, 1.5, "10 % manqués")
    link(2.4, 3.1, 3.7, 1.5, "90 % détectés\n(sensibilité)")
    link(8.1, 3.1, 6.8, 1.5, "5 % de\nfausses alertes")
    link(8.1, 3.1, 9.4, 1.5, "95 %\n(spécificité)")
    ax.add_patch(Rectangle((2.55, 1.02), 5.4, 0.96, fill=False, edgecolor=C[3], lw=2.2, ls="--"))
    ax.text(5.25, 0.45, f"les {tp + fp} positifs : {tp} malades seulement, soit {tp} / {tp + fp} ≈ "
            f"{fr(100 * tp / (tp + fp), 0)} % · P(malade | positif) est un posterior, son prior est la prévalence",
            ha="center", va="center", fontsize=10, color=wbplot.TEXT,
            bbox=dict(boxstyle="round,pad=0.35", facecolor="white", edgecolor=C[3], lw=1.4))
    fig.suptitle("Un dépistage lu en effectifs : sur 10 000 personnes, un test qui détecte 90 % des malades "
                 "et se trompe sur 5 % des sains", fontsize=10.5, y=0.99)
    save(fig, "depistage_10000.png")


# ---------------------------------------------------------------------------
def fig_underflow() -> None:
    """The log scale of the underflow (A1-43): probabilities vanish, log-probabilities stay quiet."""
    fig, axes = plt.subplots(2, 1, figsize=(10.5, 5.0), layout="constrained",
                             gridspec_kw={"height_ratios": [1.2, 1], "hspace": 0.12})
    marks = [(100, "100 lancers"), (1000, "1 000 lancers"), (1100, "1 100 lancers")]
    normal_edge, zero_edge = 307.65, 323.3                      # 2,2e-308 and 4,9e-324
    ax = axes[0]
    ax.set_xlim(0, 345)
    ax.set_ylim(-1.35, 1.7)
    ax.set_yticks([])
    ax.grid(False)
    for side in ("left", "top", "right"):
        ax.spines[side].set_visible(False)
    ticks = [0, 50, 100, 150, 200, 250, 300]
    ax.set_xticks(ticks)
    ax.set_xticklabels([f"$10^{{-{t}}}$" if t else "$10^{0}$ = 1" for t in ticks], fontsize=9)
    ax.axvspan(0, normal_edge, color=C[0], alpha=0.10)
    ax.axvspan(normal_edge, zero_edge, color=C[3], alpha=0.22)
    ax.axvspan(zero_edge, 345, color=wbplot.BAD, alpha=0.14)
    ax.text(150, 1.3, "nombres « normaux » du float64 (jusqu'à 2,2 × 10⁻³⁰⁸)", ha="center", fontsize=9,
            color=wbplot.TEXT_MUTED)
    ax.annotate("dénormalisés : des chiffres\nse perdent (jusqu'à 5 × 10⁻³²⁴)", xy=(315, 0.75), xytext=(268, 1.05),
                ha="right", va="center", fontsize=8.3, color=wbplot.TEXT_MUTED,
                arrowprops=dict(arrowstyle="->", lw=0.8, color=wbplot.TEXT_MUTED))
    ax.text(334, 1.3, "puis 0", ha="center", fontsize=9, color=wbplot.BAD, weight="bold")
    ax.plot([0, 345], [0, 0], color=wbplot.TEXT_MUTED, lw=1.2)
    positions = {100: ("left", -0.3), 1000: ("right", -0.3)}
    for n, label in marks:
        exponent = -n * np.log10(0.5)                         # 0.5^n = 10^-exponent
        if exponent < zero_edge:
            ha, dy = positions[n]
            ax.plot([exponent], [0], "o", color=C[1], ms=9)
            ax.text(exponent + (3 if ha == "left" else -3), dy, f"{label} à 0,5 :\n0,5$^{{{n}}}$ ≈ 10$^{{−{exponent:.0f}}}$",
                    ha=ha, va="top", fontsize=9)
        else:
            ax.plot([334], [0], "x", color=wbplot.BAD, ms=11, mew=2.5)
            ax.text(337, -0.3, f"{label} :\n0,5$^{{{n}}}$ → 0.0\n(sans erreur)", ha="left", va="top", fontsize=9,
                    color=wbplot.BAD)
    ax.set_title("en probabilités (échelle logarithmique) : le produit glisse vers la droite… et tombe à 0 "
                 "sans un mot", fontsize=10, weight="normal", loc="left")
    ax = axes[1]
    ax.set_xlim(0, -820)
    ax.set_ylim(-1.35, 1.3)
    ax.set_yticks([])
    ax.grid(False)
    for side in ("left", "top", "right"):
        ax.spines[side].set_visible(False)
    ax.set_xticks([0, -100, -200, -300, -400, -500, -600, -700, -800])
    ax.axvspan(0, -820, color=C[2], alpha=0.10)
    ax.plot([0, -820], [0, 0], color=wbplot.TEXT_MUTED, lw=1.2)
    for n, label in marks:
        value = n * np.log(0.5)
        ax.plot([value], [0], "o", color=C[1], ms=9)
        above = n == 1100
        ax.text(value, 0.3 if above else -0.3, f"{label} :\n{n} × ln 0,5 = {fr(value, 0)}", ha="center",
                va="bottom" if above else "top", fontsize=9)
    ax.text(-300, 0.75, "tranquille : −762 se représente aussi bien que −69, et il reste de la place jusqu'à −10³⁰⁸",
            ha="center", fontsize=9, color=wbplot.TEXT_MUTED)
    ax.set_title("en log-probabilités (échelle linéaire) : la même chose, additionnée au lieu d'être multipliée",
                 fontsize=10, weight="normal", loc="left")
    fig.suptitle("Pourquoi on vit en log-probabilités : le produit de n vraisemblances de 0,5, en float64",
                 fontsize=10.5)
    save(fig, "underflow_log.png")


# ---------------------------------------------------------------------------
def _sequential(prior, table, observations):
    posterior = np.asarray(prior, dtype=float)
    rows = [posterior]
    for o in observations:
        joint = posterior * table[:, o]
        posterior = joint / joint.sum()
        rows.append(posterior)
    return np.array(rows)


def fig_bars() -> None:
    """40 flips of a coin of bias 0.65: P(fair) and P(rigged) after each flip, as stacked bars."""
    flips = (np.random.default_rng(2).random(40) < 0.65).astype(int)        # a typical run: 26 heads
    table = np.array([[0.5, 0.5], [0.35, 0.65]])          # rows: fair, rigged ; columns: tails, heads
    history = _sequential([0.5, 0.5], table, flips)
    fig, ax = plt.subplots(figsize=(12, 3.6))
    x = np.arange(len(history))
    ax.bar(x, history[:, 0], color=FAIR, width=0.85, label="P(équilibrée | lancers)")
    ax.bar(x, history[:, 1], bottom=history[:, 0], color=RIGGED, width=0.85, label="P(truquée | lancers)")
    ax.axhline(0.5, color="white", lw=0.8, ls=":")
    ax.set_xticks(x)
    ax.set_xticklabels(["avant"] + ["F" if f else "P" for f in flips], fontsize=8)
    ax.set_xlim(-0.6, len(history) - 0.4)
    ax.set_ylim(0, 1)
    ax.set_ylabel("probabilité")
    ax.set_xlabel("résultat de chaque lancer (F = face, P = pile)")
    ax.legend(fontsize=9, loc="upper left", bbox_to_anchor=(1.005, 1.0), frameon=False)
    ax.grid(False)
    ax.set_title(f"Équilibrée ou truquée (biais 0,65) ? {len(flips)} lancers d'une pièce qui est en fait la truquée "
                 f"({flips.sum()} faces)", fontsize=10.5, weight="normal")
    save(fig, "barres_lancers.png")


def fig_five() -> None:
    """Five hypotheses on the bias, uniform prior: the probability of each one after every flip (0 to 50)."""
    grid = np.array([0, 0.25, 0.5, 0.75, 1])
    flips = (np.random.default_rng(26).random(50) < 0.7).astype(int)    # starts with 3 heads, then a tail
    table = np.column_stack([1 - grid, grid])
    history = _sequential(np.full(5, 0.2), table, flips)
    fig, ax = plt.subplots(figsize=(12, 3.8))
    n = np.arange(len(history))
    labels = ["θ = 0", "θ = 0,25", "θ = 0,5", "θ = 0,75", "θ = 1"]
    for k, (colour, label) in enumerate(zip([C[3], C[4], C[2], C[0], C[1]], labels)):
        ax.plot(n, history[:, k], color=colour, lw=1.8, marker="o", ms=2.8, label=label)
    first_tail = int(np.argmin(flips)) + 1
    ax.annotate("1ʳᵉ face : θ = 0 éliminée", xy=(1, history[1, 0]), xytext=(11, 0.56), fontsize=8.5,
                arrowprops=dict(arrowstyle="->", lw=0.8, color=wbplot.TEXT_MUTED))
    ax.annotate(f"1ʳᵉ pile (lancer n° {first_tail}) : θ = 1 éliminée", xy=(first_tail, history[first_tail, 4]),
                xytext=(11, 0.45), fontsize=8.5,
                arrowprops=dict(arrowstyle="->", lw=0.8, color=wbplot.TEXT_MUTED))
    ax.set_xlim(-0.5, len(history) - 0.5)
    ax.set_ylim(-0.02, 1.02)
    ax.set_xlabel("nombre de lancers")
    ax.set_ylabel("probabilité de l'hypothèse")
    ax.legend(fontsize=8.5, loc="upper left", bbox_to_anchor=(1.005, 1.0), frameon=False)
    ax.set_title(f"Cinq hypothèses sur le biais, prior uniforme : la probabilité de chacune au fil des lancers "
                 f"d'une pièce de biais 0,7 ({flips.sum()} faces sur {len(flips)})", fontsize=10.5, weight="normal")
    save(fig, "cinq_hypotheses.png")


def _grid_posterior(grid, h, n):
    with np.errstate(divide="ignore"):
        log_post = h * np.log(grid) + (n - h) * np.log1p(-grid) if n else np.zeros(len(grid))
    post = np.exp(log_post - log_post.max())
    return post / post.sum()


def fig_concentration() -> None:
    """500 hypotheses, uniform prior, coin of bias 0.6: the posterior narrows like 1/sqrt(n)."""
    grid = np.linspace(0, 1, 500)
    flips = (np.random.default_rng(600).random(2000) < 0.6).astype(int)
    fig, axes = plt.subplots(1, 2, figsize=(12, 3.8))
    ax = axes[0]
    shades = [C[3], C[1], C[4], C[6], C[0]]
    for colour, n in zip(shades, [0, 10, 50, 300, 2000]):
        ax.plot(grid, _grid_posterior(grid, flips[:n].sum(), n), color=colour, lw=1.6,
                label=f"{n} lancers" if n else "prior uniforme")
    ax.set_xlabel("biais θ (500 hypothèses)")
    ax.set_ylabel("probabilité de chaque hypothèse")
    ax.legend(fontsize=8.5)
    ax.set_title("le posterior se resserre autour du vrai biais\net prend une forme en cloche", fontsize=10,
                 weight="normal")
    ax = axes[1]
    ns = np.arange(1, 2001)
    heads = np.cumsum(flips)
    sd = np.sqrt((heads + 1) * (ns - heads + 1) / ((ns + 2) ** 2 * (ns + 3)))   # sd of Beta(h + 1, t + 1)
    ax.loglog(ns, sd, color=C[0], lw=1.6, label="écart-type du posterior")
    ax.loglog(ns, 0.5 / np.sqrt(ns), color=wbplot.TEXT_MUTED, ls="--", lw=1.2, label="référence en 1/√n")
    ax.set_xlabel("nombre de lancers n (échelle log)")
    ax.set_ylabel("écart-type (échelle log)")
    ax.legend(fontsize=8.5)
    ax.set_title("sa largeur diminue comme 1/√n (ch. 2)", fontsize=10, weight="normal")
    fig.suptitle("500 hypothèses sur le biais, prior uniforme, une pièce de biais 0,6", fontsize=10.5, y=1.03)
    save(fig, "concentration.png")


def fig_anki_concentration() -> None:
    """Flashcard picture: two posteriors of the same coin, A after 20 flips and B after 2 000 (unlabelled)."""
    grid = np.linspace(0, 1, 500)
    flips = (np.random.default_rng(600).random(2000) < 0.6).astype(int)
    fig, ax = plt.subplots(figsize=(4.8, 3.0))
    for colour, n, name in ((C[1], 20, "A"), (C[0], 2000, "B")):
        post = _grid_posterior(grid, flips[:n].sum(), n)
        post = post / post.max()                             # same height: only the widths are compared
        ax.plot(grid, post, color=colour, lw=1.8)
        ax.text(grid[np.argmax(post)], 1.04, name, ha="center", va="bottom", fontsize=12, color=colour,
                weight="bold")
    ax.set_ylim(0, 1.25)
    ax.set_yticks([])
    ax.set_xlabel("biais θ (500 hypothèses, prior uniforme)")
    ax.set_title("deux posteriors de la même pièce (hauteurs ramenées à 1)", fontsize=10, weight="normal")
    save(fig, "anki_concentration.png")


def fig_beta() -> None:
    """Beta(h + 1, t + 1) posteriors, and a credible interval on a grid."""
    theta = np.linspace(0, 1, 401)
    fig, axes = plt.subplots(1, 2, figsize=(12, 3.8))
    ax = axes[0]
    for colour, (h, t) in zip([wbplot.TEXT_MUTED, C[1], C[4], C[0]], [(0, 0), (1, 0), (3, 1), (12, 4)]):
        heads = f"{h} face" + ("s" if h > 1 else "")
        tails = f"{t} pile" + ("s" if t > 1 else "")
        ax.plot(theta, stats.beta(h + 1, t + 1).pdf(theta), color=colour, lw=1.7,
                label=f"{heads}, {tails} : Beta({h + 1}, {t + 1})")
    ax.set_xlabel("biais θ")
    ax.set_ylabel("densité")
    ax.legend(fontsize=8.3, loc="upper left")
    ax.set_title("prior uniforme : le posterior est une loi Beta(h + 1, t + 1)", fontsize=10, weight="normal")
    ax = axes[1]
    h, t = 6, 4
    grid = np.linspace(0, 1, 101)
    pdf = stats.beta(h + 1, t + 1).pdf(grid)
    post = pdf / pdf.sum()
    low, high = stats.beta(h + 1, t + 1).ppf([0.025, 0.975])
    inside = (grid >= low) & (grid <= high)
    ax.bar(grid[inside], post[inside], width=0.0085, color=C[0], alpha=0.85, label="dans l'intervalle à 95 %")
    ax.bar(grid[~inside], post[~inside], width=0.0085, color=wbplot.TEXT_MUTED, alpha=0.5,
           label="2,5 % de la probabilité de chaque côté")
    ax.axvline(h / (h + t), color=C[1], lw=1.4, ls="--", label=f"MAP = h / n = {fr(h / (h + t), 1)}")
    ax.set_xlabel("biais θ (grille de 101 valeurs)")
    ax.set_ylabel("probabilité")
    ax.legend(fontsize=8.3, loc="upper left")
    ax.set_title(f"{h} faces et {t} piles : intervalle de crédibilité à 95 %, à queues égales", fontsize=10,
                 weight="normal")
    save(fig, "beta_credible.png")


def main() -> int:
    wbplot.set_style()
    print(f"Figures -> {OUT.relative_to(ROOT)}")
    fig_wall()
    anim_wall()
    fig_anki_wall()
    fig_loop()
    fig_screening()
    fig_underflow()
    fig_bars()
    fig_five()
    fig_concentration()
    fig_anki_concentration()
    fig_beta()
    return 0


if __name__ == "__main__":
    sys.exit(main())
