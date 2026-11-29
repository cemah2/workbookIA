"""The animations and the new figures of chapter B6 (V7, session 80), called by figures_chB6.py (used by Claude).

- ``anim_shapley.gif`` (A6-49): a game of three players (« revenu », « ancienneté », « dettes ») whose value v(S) is
  the approval score of a client when only the features of S take his values (numbers chosen for the drawing). The
  six arrival orders pass one by one: the staircase of v(S) from v(∅) to v(F), the step of « revenu » in orange
  with its marginal contribution; underneath, the contributions of « revenu » pile up on a line and their running
  mean moves; the last frame gives the mean (the Shapley value) of the three players and the efficiency check;
- ``anim_gradcam_couches.gif`` (A6-60): the same photo (Grace Hopper, matplotlib sample, public domain), the
  Grad-CAM of the top-1 ImageNet class of a pre-trained ResNet-18 on ``layer1`` → ``layer4`` (maps precomputed by
  precompute_chB6.py): from edges and textures to the object;
- ``carte.png``: the map of the chapter (three questions, the tools that answer them, and the check of each);
- ``anki_*.png``: the images of the « image » flashcards, without the answer written on them.

None of them uses the numbers of an exercise of the chapter (✏️ B6.1: f = 2 x1 + x1 x3 + x2, x = (2, 1, 3); ✏️ B6.4:
two 3 x 3 maps; ✏️ B6.5: two groups of 500 and 640) nor California, Penguins, CIFAR-10 or Adult.
"""

from __future__ import annotations

import json
import sys
from itertools import permutations
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.patches import FancyBboxPatch  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from wb import anim  # noqa: E402
from wb import plot as wbplot  # noqa: E402

OUT = ROOT / "chapitres" / "b6_explicabilite" / "figures"
PRE = ROOT / "data" / "precomputed" / "chB6"
C = wbplot.CATEGORICAL
INK, MUTED = wbplot.TEXT, wbplot.TEXT_MUTED
DPI = 110


def fr(x: float, digits: int = 2, sign: bool = False) -> str:
    s = f"{x:+.{digits}f}" if sign else f"{x:.{digits}f}"
    return s.replace(".", ",").replace("-", "−")


# --- anim_shapley.gif ----------------------------------------------------------------------------------------------
PLAYERS = ("revenu", "ancienneté", "dettes")
SHORT = {"revenu": "R", "ancienneté": "A", "dettes": "D"}
# v(S): the approval score of the client when only the players of S take his values (chosen for the drawing)
V = {frozenset(): 0.40, frozenset("R"): 0.55, frozenset("A"): 0.45, frozenset("D"): 0.30,
     frozenset("RA"): 0.65, frozenset("RD"): 0.50, frozenset("AD"): 0.35, frozenset("RAD"): 0.62}
ORDERS = [tuple(p) for p in permutations(PLAYERS)]          # six orders, revenu first in the first two


def _value(names) -> float:
    return V[frozenset(SHORT[n] for n in names)]


def _contribution(order, player) -> float:
    k = order.index(player)
    return round(_value(order[:k + 1]) - _value(order[:k]), 10)


CONTRIB = {p: [_contribution(o, p) for o in ORDERS] for p in PLAYERS}
PHI = {p: float(np.mean(CONTRIB[p])) for p in PLAYERS}
PLAYER_COLOR = {"revenu": C[1], "ancienneté": C[0], "dettes": C[2]}


def _setup_shapley(fig):
    gs = fig.add_gridspec(2, 1, height_ratios=[1.75, 1], hspace=0.55, left=0.08, right=0.97, top=0.88, bottom=0.1)
    return fig.add_subplot(gs[0]), fig.add_subplot(gs[1])


def _draw_shapley(axes, frame):
    """Two frames per order (the staircase, then its dot below), then the summary."""
    top, bottom = axes
    t, dropped = divmod(frame, 2)
    final = t == len(ORDERS)
    order = ORDERS[min(t, len(ORDERS) - 1)]
    # --- top: the staircase of v(S) for the current order
    top.set_xlim(-0.5, 3.6)
    top.set_ylim(0.22, 0.74)
    top.set_xticks(range(4), ["∅", "1er arrivé", "2e", "3e"])
    top.set_ylabel("v(S)", fontsize=9)
    top.tick_params(labelsize=8)
    for s in ("top", "right"):
        top.spines[s].set_visible(False)
    if not final:
        top.axhline(V[frozenset()], color=MUTED, lw=0.8, ls=":")
        top.text(3.55, V[frozenset()] - 0.005, "v(∅) = 0,40", fontsize=7.5, color=MUTED, ha="right", va="top")
        top.axhline(V[frozenset("RAD")], color=MUTED, lw=0.8, ls=":")
        top.text(3.55, V[frozenset("RAD")] + 0.008, "v(F) = 0,62", fontsize=7.5, color=MUTED, ha="right",
                 va="bottom")
    if final:
        top.axis("off")
        top.set_title("Les six ordres vus : chaque joueur reçoit la moyenne de ses six apports", fontsize=10,
                      fontweight="bold")
        rows = [("joueur", "ses six apports", "φ = moyenne")]
        for p in PLAYERS:
            rows.append((p, "  ".join(fr(c, 2, sign=True) for c in CONTRIB[p]), fr(PHI[p], 3, sign=True)))
        for k, (a, b, c) in enumerate(rows):
            y = 0.665 - k * 0.085
            weight = "bold" if k == 0 else "normal"
            color = PLAYER_COLOR.get(a, INK)
            top.text(-0.35, y, a, fontsize=8.5, color=color, fontweight=weight, family="DejaVu Sans")
            top.text(0.55, y, b, fontsize=8.5, color=INK, fontweight=weight, family="monospace")
            top.text(3.1, y, c, fontsize=8.5, color=color, fontweight="bold", ha="center", family="monospace")
        total = sum(PHI.values())
        top.text(-0.35, 0.29, f"efficacité : {fr(PHI['revenu'], 3)} + {fr(PHI['ancienneté'], 3)} − "
                             f"{fr(-PHI['dettes'], 3)} = {fr(total, 2)} = v(F) − v(∅) = 0,62 − 0,40",
                 fontsize=8.5, color=INK, family="monospace")
    else:
        top.set_title(f"Ordre {t + 1} sur 6 : " + " → ".join(order), fontsize=10, fontweight="bold")
        values = [V[frozenset()]] + [_value(order[:k + 1]) for k in range(3)]
        for k in range(3):
            player = order[k]
            color = PLAYER_COLOR[player]
            lw = 3.2 if player == "revenu" else 1.8
            top.plot([k, k + 1], [values[k], values[k]], color=MUTED, lw=1, ls="--")
            top.annotate("", xy=(k + 1, values[k + 1]), xytext=(k + 1, values[k]),
                         arrowprops=dict(arrowstyle="-|>", color=color, lw=lw, mutation_scale=12))
            delta = values[k + 1] - values[k]
            top.text(k + 1.08, (values[k] + values[k + 1]) / 2, f"{player}\n{fr(delta, 2, sign=True)}",
                     fontsize=8.5, color=color, va="center", fontweight="bold" if player == "revenu" else "normal")
        top.plot(range(4), values, "o", color=INK, ms=4, zorder=3)
    # --- bottom: the contributions of revenu, and their running mean
    seen = CONTRIB["revenu"][:len(ORDERS) if final else t + dropped]
    bottom.set_xlim(0.10, 0.32)
    bottom.set_ylim(-0.6, 1.25)
    bottom.set_yticks([])
    for s in ("top", "right", "left"):
        bottom.spines[s].set_visible(False)
    ticks = [0.10, 0.15, 0.20, 0.25, 0.30]
    bottom.set_xticks(ticks, [fr(v, 2) for v in ticks])
    bottom.tick_params(labelsize=8)
    bottom.set_xlabel("apport de « revenu » quand il arrive", fontsize=8.5)
    counts: dict[float, int] = {}
    for k, c in enumerate(seen):
        level = counts.get(c, 0)
        counts[c] = level + 1
        current = (k == t) and not final
        bottom.plot([c], [0.05 + 0.42 * level], "o", ms=9 if current else 7,
                    color=C[1] if current else "#f3b08f", mec=INK if current else "none", zorder=3)
        bottom.text(c, 0.05 + 0.42 * level, str(k + 1), fontsize=6.5, ha="center", va="center", color=INK, zorder=4)
    if not seen:
        bottom.text(0.21, 0.6, "les apports de « revenu » s'empilent ici", fontsize=8.5, color=MUTED, ha="center")
        return
    mean = float(np.mean(seen))
    bottom.axvline(mean, color=INK, lw=1.6)
    label = (f"φ(revenu) = moyenne des 6 = {fr(mean, 3)}" if final
             else f"moyenne des {len(seen)} premier{'s' if len(seen) > 1 else ''} : {fr(mean, 3)}")
    bottom.text(mean + 0.003, 1.1, label, fontsize=8.5, color=INK, va="top", fontweight="bold" if final else "normal",
                family="monospace")


def anim_shapley() -> None:
    assert abs(sum(PHI.values()) - (V[frozenset("RAD")] - V[frozenset()])) < 1e-9
    anim.gif(OUT / "anim_shapley.gif", _draw_shapley, frames=2 * len(ORDERS) + 1, fps=2, hold_last=3.0,
             size=(720, 400), setup=_setup_shapley, colors=64)


# --- anim_gradcam_couches.gif --------------------------------------------------------------------------------------
def anim_gradcam_layers() -> None:
    data = np.load(PRE / "gradcam_couches.npz")
    meta = json.loads((PRE / "gradcam_couches.json").read_text(encoding="utf-8"))
    image, maps = data["image"], data["maps"].astype(float)
    layers, sizes = meta["layers"], meta["map_sizes"]

    def setup(fig):
        gs = fig.add_gridspec(1, 2, width_ratios=[1, 1.5], wspace=0.08, left=0.02, right=0.98, top=0.9, bottom=0.03)
        left = fig.add_subplot(gs[0])
        right = fig.add_subplot(gs[1])
        return left, right

    def draw(axes, t):
        left, right = axes
        k = min(t // 2, len(layers) - 1)
        left.imshow(image)
        left.imshow(maps[k], cmap="inferno", alpha=0.55, vmin=0, vmax=1)
        left.set_xticks([])
        left.set_yticks([])
        left.set_title(f"{layers[k]} : carte {sizes[k]} × {sizes[k]}, agrandie", fontsize=9.5, fontweight="bold")
        right.set_xlim(0, 4)
        right.set_ylim(0, 1)
        right.axis("off")
        for j in range(len(layers)):
            x0 = j + 0.06
            box = right.inset_axes([x0 / 4, 0.32, 0.88 / 4, 0.88 / 4 * 1.5], transform=right.transAxes)
            if j <= k:
                box.imshow(maps[j], cmap="inferno", vmin=0, vmax=1)
            else:
                box.imshow(np.zeros_like(maps[j]), cmap="Greys", vmin=0, vmax=1)
            box.set_xticks([])
            box.set_yticks([])
            for s in box.spines.values():
                s.set_edgecolor(C[1] if j == k else MUTED)
                s.set_linewidth(2.2 if j == k else 0.8)
            right.text(j + 0.5, 0.25, f"{layers[j]}\n{sizes[j]} × {sizes[j]}", ha="center", va="top", fontsize=8.5,
                       color=INK if j <= k else MUTED)
        right.annotate("", xy=(3.9, 0.08), xytext=(0.1, 0.08),
                       arrowprops=dict(arrowstyle="-|>", color=MUTED, lw=1))
        right.text(2, 0.0, "de l'entrée vers la sortie : plus de sens, moins de position", ha="center", va="bottom",
                   fontsize=8, color=MUTED)
        right.text(2, 1.0, f"Grad-CAM de la classe « {meta['class']} »\n(ResNet-18 ImageNet), couche après couche",
                   ha="center", va="top", fontsize=10.5, fontweight="bold", color=INK)

    anim.gif(OUT / "anim_gradcam_couches.gif", draw, frames=2 * len(layers), fps=1.6, hold_last=2.5, size=(720, 330),
             setup=setup, colors=128)


# --- carte.png -----------------------------------------------------------------------------------------------------
def figure_map() -> None:
    columns = [
        ("Pourquoi cette prédiction ?", "modèles tabulaires · 206.2 à 206.4", C[0], [
            ("globale", "permutation, dépendance\npartielle et ICE"),
            ("locale", "valeurs de Shapley,\nSHAP (waterfall)"),
            ("vérifier", "efficacité : Σ φᵢ = f(x) − v(∅)\nTreeSHAP = calcul exact")]),
        ("Où le réseau regarde-t-il ?", "réseaux · 206.5 à 206.7", C[1], [
            ("pixel à pixel", "saillance, gradients\nintégrés"),
            ("par couche", "Grad-CAM\n(deux hooks)"),
            ("vérifier", "complétude ; test de santé :\nla carte change-t-elle ?")]),
        ("Traite-t-il les groupes pareil ?", "équité · 206.8 à 206.11", C[2], [
            ("mesurer", "taux par groupe,\navec intervalles"),
            ("choisir", "un critère : on ne peut\npas les avoir tous"),
            ("corriger", "avant, pendant, après ;\nchiffrer, documenter")]),
    ]
    fig, ax = plt.subplots(figsize=(10.4, 4.3))
    ax.set_xlim(0, 3)
    ax.set_ylim(0, 1)
    ax.axis("off")
    for j, (question, where, color, boxes) in enumerate(columns):
        cx = j + 0.5
        ax.text(cx, 0.96, question, ha="center", va="top", fontsize=11.5, fontweight="bold", color=INK)
        ax.text(cx, 0.885, where, ha="center", va="top", fontsize=8.5, color=MUTED)
        for k, (tag, text) in enumerate(boxes):
            y = 0.66 - k * 0.255
            last = k == len(boxes) - 1
            patch = FancyBboxPatch((j + 0.07, y - 0.09), 0.86, 0.18, boxstyle="round,pad=0.008,rounding_size=0.02",
                                   fc="white" if last else color, ec=color, lw=1.6, alpha=1 if last else 0.16)
            ax.add_patch(patch)
            if not last:
                ax.add_patch(FancyBboxPatch((j + 0.07, y - 0.09), 0.86, 0.18,
                                            boxstyle="round,pad=0.008,rounding_size=0.02", fc="none", ec=color, lw=1.6))
            ax.text(j + 0.1, y + 0.062, tag, ha="left", va="center", fontsize=7.5, color=color, fontweight="bold")
            ax.text(cx, y - 0.018, text, ha="center", va="center", fontsize=9, color=INK)
            if k < len(boxes) - 1:
                ax.annotate("", xy=(cx, y - 0.165), xytext=(cx, y - 0.095),
                            arrowprops=dict(arrowstyle="-|>", color=MUTED, lw=0.9))
    fig.savefig(OUT / "carte.png", dpi=DPI, bbox_inches="tight", facecolor="white")
    plt.close(fig)


# --- anki_*.png ----------------------------------------------------------------------------------------------------
def anki_waterfall() -> None:
    """A waterfall of an invented loan score (base 0.35, prediction 0.18): which feature lowers it the most?"""
    items = [("taux d'endettement = 41 %", -0.14), ("revenu = 2 100 €", +0.06), ("ancienneté = 8 mois", -0.07),
             ("incidents de paiement = 0", +0.03), ("âge = 29 ans", -0.02), ("crédits en cours = 2", -0.03)]
    base = 0.35
    items.sort(key=lambda kv: abs(kv[1]))                   # the largest at the top, as shap draws it
    fig, ax = plt.subplots(figsize=(6.4, 3.4))
    level = base
    for k, (name, value) in enumerate(items):
        color = "#e34948" if value > 0 else "#2a78d6"
        ax.barh(k, value, left=level, color=color, height=0.62)
        ax.text(level + value + (0.004 if value > 0 else -0.004), k, fr(value, 2, sign=True), va="center",
                ha="left" if value > 0 else "right", fontsize=8.5, color=color)
        level += value
    ax.set_yticks(range(len(items)), [n for n, _ in items], fontsize=8.5)
    ax.axvline(base, color=MUTED, lw=0.8, ls=":")
    ax.axvline(level, color=INK, lw=0.8, ls=":")
    ax.set_xlim(0.12, 0.45)
    ticks = [0.15, 0.2, 0.25, 0.3, 0.35, 0.4, 0.45]
    ax.set_xticks(ticks, [fr(v, 2) for v in ticks], fontsize=8.5)
    ax.set_xlabel("score d'accord (probabilité)", fontsize=9)
    ax.text(base, -0.95, "valeur de base 0,35", fontsize=8, color=MUTED, ha="center")
    ax.text(level, len(items) - 0.35, f"f(x) = {fr(level, 2)}", fontsize=8, color=INK, ha="center")
    ax.set_ylim(-1.2, len(items) + 0.05)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    fig.savefig(OUT / "anki_waterfall.png", dpi=DPI, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def anki_ice() -> None:
    """ICE curves that cross and a flat mean (another model than the figure of 206.2): what to conclude?"""
    rng = np.random.default_rng(31)
    v = np.linspace(0, 10, 40)
    fig, ax = plt.subplots(figsize=(5.6, 3.3))
    curves = []
    for _ in range(40):
        slope = rng.choice([-1, 1]) * rng.uniform(0.25, 0.4)
        start = rng.normal(5, 0.6)
        curve = start + slope * (v - 5)
        curves.append(curve)
        ax.plot(v, curve, color=C[0], lw=0.7, alpha=0.45)
    ax.plot(v, np.mean(curves, axis=0), color=INK, lw=2.6)
    ax.set_xticks([0, 2, 4, 6, 8, 10])
    ax.set_xlabel("valeur imposée à la feature")
    ax.set_ylabel("prédiction")
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    fig.savefig(OUT / "anki_ice.png", dpi=DPI, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    anim_shapley()
    anim_gradcam_layers()
    figure_map()
    anki_waterfall()
    anki_ice()


if __name__ == "__main__":
    main()
