#!/usr/bin/env python
"""Draw the figures of chapter 8 (used by Claude).

    python tools/chapters/figures_ch08.py

Writes small PNG files into chapitres/ch08_train_test/figures/. Every figure is computed (never
copied from the book): the training flow against the test flow, three ways to split the data
(hold-out, train-validation-test, 4-fold cross-validation), the optimism of the best of K
equivalent settings, three splitters on 24 dependent samples (shuffled k-fold, groups, time
order), and the box plots of the 📈 exercise 8.8 of 02_exercices.md. None of them uses the data
or the settings of a notebook exercise (no penguins, no California, no sunspots, no noise
features: those are 8.11 to 8.27), and the optimism figure uses other numbers than ∂ 8.6.
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Patch  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from wb import anim  # noqa: E402
from wb import figures as wbf  # noqa: E402
from wb import plot as wbplot  # noqa: E402

OUT = ROOT / "chapitres" / "ch08_train_test" / "figures"
C = wbplot.CATEGORICAL
TRAIN, VAL, TEST, UNUSED = C[0], C[1], "#9e9e9e", "#ececec"


fr = wbf.fr
save = wbf.saver(OUT)


# ---------------------------------------------------------------------------- the two flows
def _box(ax, xy, text, color, width=2.3, height=0.9):
    x, y = xy
    ax.add_patch(FancyBboxPatch((x - width / 2, y - height / 2), width, height, boxstyle="round,pad=0.08",
                                facecolor=color, edgecolor="#424242", lw=1.0))
    ax.text(x, y, text, ha="center", va="center", fontsize=9.5)


def _arrow(ax, start, end, color="#424242", style="-|>", rad=0.0, lw=1.4, ls="-"):
    ax.add_patch(FancyArrowPatch(start, end, arrowstyle=style, mutation_scale=14, color=color, lw=lw, ls=ls,
                                 connectionstyle=f"arc3,rad={rad}"))


def fig_flows() -> None:
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    light_train, light_test = "#dbe9f6", "#eeeeee"
    for ax, title in zip(axes, ["(a) Entraînement : l'erreur sert à corriger le modèle",
                                "(b) Test : l'erreur sert seulement à compter"]):
        ax.set_xlim(0, 10)
        ax.set_ylim(0, 6.2)
        ax.axis("off")
        ax.set_title(title, fontsize=11)
    ax = axes[0]
    _box(ax, (1.6, 5.0), "exemple\nd'entraînement", light_train)
    _box(ax, (5.0, 5.0), "modèle\n(paramètres)", light_train)
    _box(ax, (8.4, 5.0), "prédiction", light_train)
    _box(ax, (8.4, 2.6), "comparaison\navec le label", light_train)
    _box(ax, (5.0, 1.0), "optimiseur\n(mise à jour)", "#fde3c8")
    _box(ax, (1.6, 2.6), "label", light_train, width=1.6)
    _arrow(ax, (2.8, 5.0), (3.8, 5.0))
    _arrow(ax, (6.2, 5.0), (7.2, 5.0))
    _arrow(ax, (8.4, 4.5), (8.4, 3.1))
    _arrow(ax, (2.45, 2.6), (7.2, 2.6))
    _arrow(ax, (8.4, 2.1), (6.2, 1.15), rad=-0.15)
    _arrow(ax, (5.0, 1.5), (5.0, 4.5), color=VAL, lw=2.2)
    ax.text(5.25, 3.25, "les paramètres\nchangent", color=VAL, fontsize=9, va="center")
    ax = axes[1]
    _box(ax, (1.6, 5.0), "exemple\nde test", light_test)
    _box(ax, (5.0, 5.0), "modèle\n(figé)", light_test)
    _box(ax, (8.4, 5.0), "prédiction", light_test)
    _box(ax, (8.4, 2.6), "comparaison\navec le label", light_test)
    _box(ax, (5.0, 1.0), "compteur\n(accuracy)", "#e6f4e6")
    _box(ax, (1.6, 2.6), "label", light_test, width=1.6)
    _arrow(ax, (2.8, 5.0), (3.8, 5.0))
    _arrow(ax, (6.2, 5.0), (7.2, 5.0))
    _arrow(ax, (8.4, 4.5), (8.4, 3.1))
    _arrow(ax, (2.45, 2.6), (7.2, 2.6))
    _arrow(ax, (8.4, 2.1), (6.2, 1.15), rad=-0.15)
    ax.text(5.0, 3.25, "aucune flèche ne remonte\nvers le modèle", color="#616161", fontsize=9, ha="center",
            va="center", style="italic")
    save(fig, "boucle.png")


# ---------------------------------------------------------------------------- three ways to split
def _segment(ax, y, start, stop, color, text="", height=0.62, text_color="black"):
    ax.barh(y, stop - start, left=start, height=height, color=color, edgecolor="white", lw=1.5)
    if text:
        ax.text((start + stop) / 2, y, text, ha="center", va="center", fontsize=8.5, color=text_color)


def fig_splits() -> None:
    fig, ax = plt.subplots(figsize=(9.5, 4.6))
    rows = []
    y = 7.0
    _segment(ax, y, 0, 75, TRAIN, "entraînement (75 %)", text_color="white")
    _segment(ax, y, 75, 100, TEST, "test (25 %)", text_color="white")
    rows.append((y, "hold-out"))
    y = 6.0
    _segment(ax, y, 0, 60, TRAIN, "entraînement (60 %)", text_color="white")
    _segment(ax, y, 60, 80, VAL, "validation (20 %)")
    _segment(ax, y, 80, 100, TEST, "test (20 %)", text_color="white")
    rows.append((y, "entraînement,\nvalidation, test"))
    for j in range(4):
        y = 4.6 - j
        for fold in range(4):
            start, stop = 20 * fold, 20 * (fold + 1)
            if fold == j:
                _segment(ax, y, start, stop, VAL, f"fold {fold + 1}")
            else:
                _segment(ax, y, start, stop, TRAIN, f"fold {fold + 1}", text_color="white")
        _segment(ax, y, 80, 100, TEST, "test (mis de côté)", text_color="white")
        rows.append((y, f"validation croisée\ntour {j + 1}"))
    ax.set_yticks([r[0] for r in rows], [r[1] for r in rows], fontsize=9)
    ax.set_xlim(0, 100)
    ax.set_xlabel("part des données (%)")
    ax.axhline(5.25, color="#bdbdbd", lw=0.8, ls="--")
    ax.set_title("Trois façons de découper les mêmes données", fontsize=11)
    ax.legend(handles=[Patch(color=TRAIN, label="entraînement"), Patch(color=VAL, label="validation"),
                       Patch(color=TEST, label="test")], loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=3,
              frameon=False)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.tick_params(axis="y", length=0)
    save(fig, "decoupages.png")


# ---------------------------------------------------------------------------- optimism of the best of K
def fig_optimism() -> None:
    p_true, n_val, n_sim = 0.75, 150, 20_000
    rng = np.random.default_rng(81)
    fig, ax = plt.subplots(figsize=(8, 4.2))
    bins = np.arange(0.62, 0.90, 1 / n_val) - 0.5 / n_val
    for K, color in zip([1, 5, 25], [C[0], C[1], C[3]]):
        scores = rng.binomial(n_val, p_true, size=(n_sim, K)) / n_val
        best = scores.max(axis=1)
        ax.hist(best, bins=bins, density=True, histtype="step", lw=2, color=color,
                label=f"meilleur de K = {K} (moyenne {fr(best.mean(), 3)})")
    ax.axvline(p_true, color="black", lw=1.5, ls="--", label=f"vraie accuracy de chaque réglage : {fr(p_true, 2)}")
    ax.set_xlabel(f"score de validation retenu ({n_val} exemples de validation)")
    ax.set_ylabel("densité")
    ax.set_title("K réglages aussi bons les uns que les autres : on garde le meilleur score de validation", fontsize=10.5)
    ax.legend(fontsize=9, loc="upper left")
    save(fig, "optimisme.png")


# ---------------------------------------------------------------------------- dependent samples
def _index_rows(ax, splits, n, title, groups=None):
    for j, (train, val) in enumerate(splits):
        colors = np.array([UNUSED] * n, dtype=object)
        colors[train] = TRAIN
        colors[val] = VAL
        ax.scatter(np.arange(n), np.full(n, j), c=list(colors), marker="s", s=70, edgecolor="white")
    if groups is not None:
        palette = ["#7e57c2", "#26a69a", "#ef5350", "#ffa726"]
        ax.scatter(np.arange(n), np.full(n, len(splits)), c=[palette[g] for g in groups], marker="s", s=70,
                   edgecolor="white")
    ax.set_yticks(list(range(len(splits))) + ([len(splits)] if groups is not None else []),
                  [f"tour {j + 1}" for j in range(len(splits))] + (["groupe"] if groups is not None else []))
    ax.set_ylim(len(splits) + 0.7, -0.7)
    ax.set_xlabel("indice de l'exemple (ordre chronologique)")
    ax.set_title(title, fontsize=10)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.tick_params(axis="y", length=0)


def fig_dependent() -> None:
    from sklearn.model_selection import GroupKFold, KFold, TimeSeriesSplit

    n = 24
    groups = np.repeat(np.arange(4), 6)
    X = np.zeros((n, 1))
    fig, axes = plt.subplots(3, 1, figsize=(8.5, 7.6))
    _index_rows(axes[0], list(KFold(4, shuffle=True, random_state=3).split(X)), n,
                "(a) k-fold mélangée : des voisins (et des membres d'un même groupe) des deux côtés", groups)
    _index_rows(axes[1], list(GroupKFold(4).split(X, groups=groups)), n,
                "(b) GroupKFold : chaque groupe entier dans un seul fold de validation", groups)
    _index_rows(axes[2], list(TimeSeriesSplit(4).split(X)), n,
                "(c) TimeSeriesSplit : l'entraînement est toujours avant la validation")
    fig.legend(handles=[Patch(color=TRAIN, label="entraînement"), Patch(color=VAL, label="validation"),
                        Patch(color=UNUSED, label="non utilisé à ce tour")], loc="lower center", ncol=3,
               frameon=False, bbox_to_anchor=(0.5, -0.02))
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    save(fig, "donnees_dependantes.png")


# ---------------------------------------------------------------------------- 📈 8.8 (02_exercices.md)
def scores_88():
    """30 validation scores (10 folds repeated 3 times, the same folds for the three models)."""
    rng = np.random.default_rng(806)
    fold = rng.normal(0.0, 0.018, 30)
    fold[11] = -0.08                                        # a hard fold: A and B both drop
    a = 0.842 + fold + rng.normal(0.0, 0.005, 30)
    gain = np.concatenate([rng.uniform(0.005, 0.03, 25), rng.uniform(-0.02, -0.005, 5)])
    b = a + rng.permutation(gain)                           # B beats A on 25 folds, by at least 0.005
    c = 0.90 + rng.normal(0.0, 0.04, 30)                   # C: the best median and the most spread out...
    bad = rng.choice(30, size=5, replace=False)
    c[bad] -= rng.uniform(0.14, 0.20, 5)                   # ...with a few very bad folds, below A and B
    return a, b, c


def fig_boxes_88() -> None:
    a, b, c = scores_88()
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4), gridspec_kw={"width_ratios": [1, 1.25]})
    ax = axes[0]
    ax.boxplot([a, b, c], tick_labels=["A", "B", "C"], widths=0.5, medianprops={"color": "black", "lw": 1.8},
               flierprops={"marker": "o", "markerfacecolor": C[3], "markeredgecolor": C[3], "markersize": 6})
    ax.set_ylabel("accuracy de validation")
    ax.set_title("(a) 30 scores par modèle (10 folds, 3 répétitions)", fontsize=10)
    ax.grid(axis="y", alpha=0.3)
    ax = axes[1]
    diff = b - a
    ax.axhline(0, color="black", lw=1)
    ax.scatter(np.arange(1, 31), diff, color=C[0], s=28, zorder=3)
    ax.set_xlabel("fold (même découpage pour A et B)")
    ax.set_ylabel("score de B − score de A")
    ax.set_title("(b) B − A, fold par fold", fontsize=10)
    ax.set_xticks([1, 5, 10, 15, 20, 25, 30])
    ax.grid(axis="y", alpha=0.3)
    save(fig, "boites_8_8.png")


# ---------------------------------------------------------------------------- the six leaks of a pipeline (A2-16)
BAD = wbplot.BAD
MUTED = wbplot.TEXT_MUTED


def _leak(ax, start, end, number, text_xy, rad=0.0):
    """A red dashed arrow (a leak), with its number in a red circle at ``text_xy``."""
    _arrow(ax, start, end, color=BAD, lw=2.0, ls=(0, (4, 2)), rad=rad)
    ax.text(*text_xy, str(number), ha="center", va="center", fontsize=10, color="white", fontweight="bold",
            bbox={"boxstyle": "circle,pad=0.25", "facecolor": BAD, "edgecolor": BAD})


def draw_pipeline(ax, leaks=(1, 2, 3, 4, 5, 6), labels=True):
    """The honest pipeline (grey arrows) and the leaks of ``leaks`` (red dashed arrows, numbered)."""
    light_train, light_test, light_future = "#dbe9f6", "#eeeeee", "#fdf1d6"
    ax.set_xlim(0, 16)
    ax.set_ylim(0, 7.4)
    ax.axis("off")
    _box(ax, (1.5, 3.7), "données\nbrutes", "white", width=2.1, height=1.2)
    _box(ax, (4.5, 3.7), "découpage", "white", width=2.0, height=1.0)
    _box(ax, (1.5, 6.6), "ce qu'on ne saura\nqu'après coup", light_future, width=2.6, height=1.0)
    lanes = [(5.6, light_train, ["entraînement", "prétraitement\n(fit)", "sélection des\nfeatures (fit)",
                                 "modèle (fit)\net réglages"]),
             (1.6, light_test, ["test\n(sous clé)", "prétraitement\n(transform)", "mêmes\nfeatures",
                                "score\n(une fois)"])]
    xs = [7.2, 9.6, 12.0, 14.4]
    for y, colour, names in lanes:
        for x, name in zip(xs, names):
            _box(ax, (x, y), name, colour, width=2.05, height=1.05)
        for x0, x1 in zip(xs[:-1], xs[1:]):
            _arrow(ax, (x0 + 1.05, y), (x1 - 1.05, y))
    _arrow(ax, (2.55, 3.7), (3.5, 3.7))
    _arrow(ax, (5.5, 4.0), (6.15, 5.3))
    _arrow(ax, (5.5, 3.4), (6.15, 1.9))
    for x in xs[1:]:                      # what fit learnt goes down to the test lane: the honest direction
        _arrow(ax, (x, 5.05), (x, 2.15), color=MUTED, lw=1.0, ls=(0, (1, 2)))
    if labels:
        ax.text(10.8, 3.75, "ce que fit a appris descend vers le test (pointillés gris) : c'est le bon sens",
                ha="center", va="center", fontsize=8.5, color=MUTED, style="italic")
    if 1 in leaks:
        _leak(ax, (7.7, 2.15), (9.2, 5.05), 1, (8.15, 3.0), rad=-0.1)
    if 2 in leaks:
        _leak(ax, (8.0, 2.15), (11.6, 5.05), 2, (11.25, 4.45), rad=0.1)
    if 3 in leaks:
        _leak(ax, (15.0, 2.15), (15.0, 5.05), 3, (15.45, 3.6), rad=0.25)
    if 4 in leaks:
        _leak(ax, (4.0, 3.15), (6.5, 1.15), 4, (4.25, 2.15), rad=0.25)
    if 5 in leaks:
        _leak(ax, (5.0, 3.15), (6.6, 1.1), 5, (5.7, 2.6), rad=-0.35)
    if 6 in leaks:
        _leak(ax, (1.5, 6.1), (1.5, 4.3), 6, (1.95, 5.2))


LEAK_NAMES = ["prétraitement ajusté sur tout (médiane, moyenne, écart-type)", "features choisies en regardant tout",
              "modèle ou réglage choisi sur le score de test", "doublons des deux côtés du découpage",
              "un même groupe (patient, client) coupé en deux", "feature connue seulement après coup"]


def fig_leaks() -> None:
    fig, ax = plt.subplots(figsize=(11, 5.6))
    draw_pipeline(ax)
    ax.set_title("Radiographie d'un pipeline : chaque flèche rouge remonte du test (ou du futur) vers ce qui "
                 "construit le modèle", fontsize=10.5)
    text = "\n".join(f"{k}  {name}" for k, name in enumerate(LEAK_NAMES, start=1))
    ax.text(0.15, 0.25, text, ha="left", va="bottom", fontsize=8.6, color=BAD, linespacing=1.35,
            transform=ax.transData)
    save(fig, "radiographie_fuites.png")


def fig_anki_leak() -> None:
    """Flashcard image: the pipeline with a single leak, no legend (« which leak is it? »)."""
    fig, ax = plt.subplots(figsize=(9, 4.6))
    draw_pipeline(ax, leaks=(2,), labels=False)
    save(fig, "anki_fuite.png")


def fig_anki_dependent() -> None:
    """Flashcard image: a shuffled k-fold on chronological samples of four groups, no title (« what is wrong? »)."""
    from sklearn.model_selection import KFold

    n = 24
    groups = np.repeat(np.arange(4), 6)
    fig, ax = plt.subplots(figsize=(8.5, 2.9))
    _index_rows(ax, list(KFold(4, shuffle=True, random_state=8).split(np.zeros((n, 1)))), n, "", groups)
    ax.set_xlabel("indice de l'exemple (ordre chronologique) ; dernière ligne : le patient")
    save(fig, "anki_dependantes.png")


# ---------------------------------------------------------------------------- GIF: the rotation of the folds (A2-15)
N_FOLD_DEMO, K_FOLD_DEMO = 20, 5
CLASS_DEMO = np.random.default_rng(16).permutation(np.array([0] * 15 + [1] * 5))   # 15 « ● », 5 « ▲ », shuffled


def folds_demo():
    """The validation folds of the two panels: a shuffled k-fold (blocks of the shuffled order) and a stratified
    k-fold (the members of each class dealt one per fold, as the cards of stratified_kfold_indices)."""
    order = np.random.default_rng(140).permutation(N_FOLD_DEMO)
    plain = [np.sort(order[4 * j: 4 * j + 4]) for j in range(K_FOLD_DEMO)]
    by_class = np.argsort(CLASS_DEMO, kind="stable")
    stratified = [np.sort(by_class[j::K_FOLD_DEMO]) for j in range(K_FOLD_DEMO)]
    return plain, stratified


def anim_folds() -> anim.GifInfo:
    plain, stratified = folds_demo()
    rounds = K_FOLD_DEMO

    def setup(fig):
        fig.set_layout_engine("none")
        grid = fig.add_gridspec(1, 2, left=0.075, right=0.985, top=0.78, bottom=0.12, wspace=0.2)
        return [fig.add_subplot(grid[0]), fig.add_subplot(grid[1])]

    def panel(ax, folds, t, title, summary):
        ax.set_xlim(-0.8, N_FOLD_DEMO + 3.2)
        ax.set_ylim(rounds + 0.2, -1.5)
        ax.axis("off")
        ax.set_title(title, fontsize=10.5)
        for i in range(N_FOLD_DEMO):                         # the data, fixed: one square per example
            marker = "o" if CLASS_DEMO[i] == 0 else "^"
            ax.scatter(i, -0.75, marker="s", s=110, color="white", edgecolor=MUTED, lw=0.8)
            ax.scatter(i, -0.75, marker=marker, s=18, color=wbplot.TEXT)
        ax.text(-0.9, -0.75, "données", ha="right", va="center", fontsize=8, color=MUTED)
        for j in range(min(t, rounds)):
            val = set(folds[j].tolist())
            for i in range(N_FOLD_DEMO):
                face = VAL if i in val else TRAIN
                ax.scatter(i, j, marker="s", s=110, color=face, edgecolor="white", lw=0.8)
                ax.scatter(i, j, marker="o" if CLASS_DEMO[i] == 0 else "^", s=16,
                           color="white" if i not in val else wbplot.TEXT)
            share = int(np.sum(CLASS_DEMO[folds[j]] == 1))
            ax.text(-0.9, j, f"tour {j + 1}", ha="right", va="center", fontsize=8)
            ax.text(N_FOLD_DEMO + 0.1, j, f"▲×{share}", ha="left", va="center", fontsize=9, family="monospace",
                    color=VAL if share != 1 else wbplot.TEXT)
        if t > rounds:
            ax.text(N_FOLD_DEMO / 2 - 0.5, rounds + 0.05, summary, ha="center", va="top", fontsize=9,
                    style="italic")

    def draw(axes, t):
        fig = axes[0].figure
        for text in list(fig.texts):
            text.remove()
        fig.suptitle("Validation croisée à 5 folds : un modèle neuf par tour", fontsize=11)
        counter = f"tour {min(t, rounds)} / {rounds}" if t else "les 20 exemples (le test est déjà de côté)"
        fig.text(0.5, 0.875, counter + " · bleu : entraînement (16) · orange : validation (4) · à droite : ▲ validés",
                 ha="center", fontsize=8.5, color=MUTED)
        fig.text(0.5, 0.04, "k tours → k scores → leur moyenne et leur écart-type" if t > rounds else
                 "chaque exemple passe une fois, et une seule, en validation", ha="center", fontsize=9.5)
        panel(axes[0], plain, t, "k-fold mélangée", "▲ par fold : de 0 à 2 selon le hasard")
        panel(axes[1], stratified, t, "k-fold stratifiée", "un ▲ par fold : le mélange des données partout")

    frames = [t for t in range(rounds + 1) for _ in range(2)] + [rounds + 1]   # each round held one second
    return anim.gif(OUT / "anim_folds.gif", draw, frames=frames, fps=2, hold_last=1.5, size=(720, 360),
                    colors=64, setup=setup)


# ---------------------------------------------------------------------------- GIF: the permutation test (A2-29)
D_PERM = np.array([1] * 15 + [-1] * 5)            # 20 disagreements: B right on 15, A right on 5 -> D = 10
SHOWN_PERM = [1, 2, 3, 4, 5, 6, 8, 12, 20, 40, 80, 150, 300, 600, 1200, 2500, 5000, 10000]


def permutation_draws(n_perm: int = 10_000, seed: int = 829):
    """The sign flips of the permutation test and the statistic D* of each draw (deterministic)."""
    flips = np.random.default_rng(seed).random((n_perm, D_PERM.size)) < 0.5
    return flips, np.where(flips, -D_PERM, D_PERM).sum(axis=1)


def anim_permutation() -> anim.GifInfo:
    flips, stats = permutation_draws()
    observed = int(D_PERM.sum())
    edges = np.arange(-21, 22, 2)

    def setup(fig):
        fig.set_layout_engine("none")
        grid = fig.add_gridspec(2, 1, height_ratios=[1, 2.6], hspace=0.65, left=0.1, right=0.98, top=0.86,
                                bottom=0.13)
        return [fig.add_subplot(grid[0]), fig.add_subplot(grid[1])]

    def draw(axes, t):
        fig = axes[0].figure
        for text in list(fig.texts):
            text.remove()
        n = SHOWN_PERM[t]
        top, ax = axes
        last = flips[n - 1]
        signs = np.where(last, -D_PERM, D_PERM)
        top.set_xlim(-0.7, D_PERM.size - 0.3)
        top.set_ylim(-0.7, 0.7)
        top.axis("off")
        for i, sign in enumerate(signs):
            top.scatter(i, 0, marker="s", s=330, color=VAL if sign > 0 else TRAIN,
                        edgecolor=wbplot.TEXT if last[i] else "white", lw=1.6 if last[i] else 0.5)
            top.text(i, 0, "B" if sign > 0 else "A", ha="center", va="center", fontsize=8.5, color="white",
                     fontweight="bold")
        top.set_title(f"permutation n° {n} · cadre noir : réponses de A et B échangées · "
                      f"D* = {int(stats[n - 1]):+d}".replace("-", "−"), fontsize=9.5, family="monospace")
        counts, _ = np.histogram(stats[:n], bins=edges)
        centres = (edges[:-1] + edges[1:]) / 2
        tail = np.abs(centres) >= observed
        ax.bar(centres[~tail], counts[~tail] / n, width=1.7, color=MUTED, alpha=0.55)
        ax.bar(centres[tail], counts[tail] / n, width=1.7, color=VAL)
        for x in (observed, -observed):
            ax.axvline(x, color=BAD, lw=2, ls="--")
        ax.text(observed + 0.4, 0.27, f"écart observé\nD = +{observed}", color=BAD, fontsize=9, va="top")
        ax.set_xlim(-21, 21)
        ax.set_ylim(0, 0.3)
        ax.set_xlabel("D* = (désaccords gagnés par B) − (gagnés par A), après les échanges")
        ax.set_ylabel("part des permutations")
        p = (1 + int(np.sum(np.abs(stats[:n]) >= observed))) / (n + 1)
        fig.suptitle("Test par permutation : 20 désaccords, B en gagne 15 et A 5, soit D = +10", fontsize=11)
        ax.text(-20.5, 0.285, f"p-valeur = (barres orange + 1) / (n + 1) = {fr(p, 3)}", ha="left", va="top",
                fontsize=9.5, family="monospace", color=wbplot.TEXT, zorder=5,
                bbox={"facecolor": "white", "edgecolor": MUTED, "boxstyle": "round,pad=0.3"})

    return anim.gif(OUT / "anim_permutation.gif", draw, frames=len(SHOWN_PERM), fps=3, hold_last=2.0,
                    size=(720, 400), colors=64, setup=setup)


def main() -> int:
    print(f"Figures of chapter 8 -> {OUT.relative_to(ROOT)}")
    fig_flows()
    fig_splits()
    fig_optimism()
    fig_dependent()
    fig_boxes_88()
    fig_leaks()
    fig_anki_leak()
    fig_anki_dependent()
    anim_folds()
    anim_permutation()
    return 0


if __name__ == "__main__":
    sys.exit(main())
