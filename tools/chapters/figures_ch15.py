#!/usr/bin/env python
"""Draw the figures of chapter 15 (used by Claude).

    python tools/chapters/figures_ch15.py

Writes small PNG files into chapitres/ch15_sklearn/figures/. Every figure is computed or drawn here
(never copied from the book): the three outputs of a binary logistic regression (predict,
decision_function, predict_proba), a MinMaxScaler learned on training points and applied to test points,
three clusterings of two concentric circles, a grid search against a random search when only one
hyperparameter matters (with the probability that at least one random trial lands in the top q), the
folds of a cross-validation with and without a Pipeline (the box « μ, σ » fed by the validation fold: a still
figure and the GIF anim_pipeline_cv over the five rounds), the anatomy of a Pipeline (fit / predict, step__param),
a ColumnTransformer, the decision tree « quel modèle supervisé ? » (also shown by annexes/quel_modele_quand.md),
two flashcard fronts (anki_fuite, anki_anatomie) and the boundaries of a polynomial ridge classifier. None of them uses the data or the numbers of an exercise: no penguins, no sine, no moons,
no seven blobs, no spirals (the notebook uses them), and the paper exercises 15.1 to 15.5 use other
grids, scores, ranges, degrees and quantiles (q = 5 %; the figure draws 2, 10 and 20 %).
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import ListedColormap  # noqa: E402
from matplotlib.patches import FancyBboxPatch, Rectangle  # noqa: E402
from matplotlib.ticker import FuncFormatter, ScalarFormatter  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from wb import plot as wbplot  # noqa: E402

OUT = ROOT / "chapitres" / "ch15_sklearn" / "figures"
C = wbplot.CATEGORICAL
DPI = 110
GREY = "#9e9e9e"
INK = wbplot.TEXT


def french_number(value: float, _pos=None) -> str:
    """Tick label with a French decimal comma, a thin space for thousands and a true minus sign."""
    return f"{value:,.10g}".replace(",", " ").replace(".", ",").replace("-", "−")


def fr(value: float, decimals: int) -> str:
    """A number written the French way, for titles and legends."""
    return f"{value:,.{decimals}f}".replace(",", " ").replace(".", ",").replace("-", "−")


def save(fig, name: str) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    for ax in fig.axes:  # decimal commas on every numeric linear axis (not on named ticks)
        for axis in (ax.xaxis, ax.yaxis):
            if (axis.get_scale() == "linear" and axis.get_visible()
                    and isinstance(axis.get_major_formatter(), ScalarFormatter)):
                axis.set_major_formatter(FuncFormatter(french_number))
    fig.savefig(OUT / name, dpi=DPI, bbox_inches="tight")
    plt.close(fig)
    path = OUT / name
    if path.stat().st_size > 115_000:   # many shades: a 256-colour palette is enough
        from PIL import Image

        with Image.open(path) as image:
            image.convert("RGB").quantize(colors=256, method=Image.Quantize.MEDIANCUT).save(path, optimize=True)
    print(f"  {name} ({path.stat().st_size // 1000} ko)")


def light(colors):
    """Pale versions of the class colours, for the background regions."""
    from matplotlib.colors import to_rgb

    return ListedColormap([tuple(0.72 + 0.28 * c for c in to_rgb(col)) for col in colors])


# ---------------------------------------------------------------------------- predict, scores, probabilities
def fig_outputs() -> None:
    from sklearn.linear_model import LogisticRegression

    rng = np.random.default_rng(1501)
    x = np.r_[rng.normal(-1.0, 1.0, 80), rng.normal(1.5, 1.0, 80)]
    y = np.r_[np.zeros(80, int), np.ones(80, int)]
    model = LogisticRegression().fit(x[:, None], y)
    grid = np.linspace(-4.5, 5, 400)[:, None]
    score = model.decision_function(grid)
    proba = model.predict_proba(grid)[:, 1]
    cut = float(-model.intercept_[0] / model.coef_[0, 0])           # where the score is 0
    fig, (a, b) = plt.subplots(1, 2, figsize=(12, 4.1))
    for ax in (a, b):
        ax.axvspan(-4.5, cut, color=C[0], alpha=0.08)
        ax.axvspan(cut, 5, color=C[3], alpha=0.08)
        ax.axvline(cut, color=GREY, lw=0.9, ls="--")
        ax.set_xlim(-4.5, 5)
        ax.set_xlabel("feature x")
    a.plot(grid[:, 0], score, color=INK, lw=1.8, label="decision_function(x)")
    a.axhline(0, color=GREY, lw=0.8)
    a.text(cut - 0.2, 4.2, "predict → 0", ha="right", color=C[0], fontsize=9.5)
    a.text(cut + 0.2, 4.2, "predict → 1", ha="left", color=C[3], fontsize=9.5)
    a.set_ylabel("score (log-odds)")
    a.set_title("(a) un score sans borne : signe → classe", fontsize=10.5)
    a.legend(fontsize=8.5, loc="lower right")
    jitter = rng.uniform(-0.03, 0.03, len(x))
    b.scatter(x[y == 0], 0 + jitter[y == 0], s=9, color=C[0], label="exemples de la classe 0")
    b.scatter(x[y == 1], 1 + jitter[y == 1], s=9, color=C[3], label="exemples de la classe 1")
    b.plot(grid[:, 0], proba, color=INK, lw=1.8, label="predict_proba(x)[:, 1]")
    b.axhline(0.5, color=GREY, lw=0.8)
    b.set_ylim(-0.08, 1.08)
    b.set_ylabel("probabilité de la classe 1")
    b.set_title("(b) la sigmoïde du score : une probabilité", fontsize=10.5)
    b.legend(fontsize=8.5, loc="center right")
    fig.tight_layout()
    save(fig, "sorties_classifieur.png")


# ---------------------------------------------------------------------------- a scaler learned on the training set
def fig_scaler() -> None:
    from sklearn.preprocessing import MinMaxScaler

    rng = np.random.default_rng(1502)
    train = np.c_[rng.uniform(1.0, 4.0, 60), rng.uniform(-1.0, 3.0, 60)]
    test = np.c_[rng.uniform(0.0, 5.5, 25), rng.uniform(0.0, 1.6, 25)]
    scaler = MinMaxScaler().fit(train)
    fig, (a, b) = plt.subplots(1, 2, figsize=(12, 4.3))
    a.scatter(*train.T, s=14, color=C[0], label="entraînement (sert au fit)")
    a.scatter(*test.T, s=18, color=C[1], marker="^", label="test (seulement transform)")
    a.add_patch(Rectangle(train.min(0), *(train.max(0) - train.min(0)), fill=False, ec=INK, lw=1, ls="--"))
    a.set_title("(a) données d'origine ; le cadre : étendue de l'entraînement", fontsize=10.5)
    a.set_xlabel("feature 1")
    a.set_ylabel("feature 2")
    a.legend(fontsize=8.5, loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=2)
    t_train, t_test = scaler.transform(train), scaler.transform(test)
    b.scatter(*t_train.T, s=14, color=C[0])
    b.scatter(*t_test.T, s=18, color=C[1], marker="^")
    b.add_patch(Rectangle((0, 0), 1, 1, fill=False, ec=INK, lw=1, ls="--"))
    b.set_title("(b) après le MinMaxScaler appris sur l'entraînement", fontsize=10.5)
    b.set_xlabel("feature 1 transformée")
    b.set_ylabel("feature 2 transformée")
    for ax in (a, b):
        ax.set_aspect("equal", adjustable="datalim")
    fig.tight_layout()
    save(fig, "scaler_test.png")


# ---------------------------------------------------------------------------- three clusterings
def fig_clustering() -> None:
    from sklearn.cluster import DBSCAN, AgglomerativeClustering, KMeans
    from sklearn.datasets import make_circles

    X, _ = make_circles(n_samples=400, factor=0.45, noise=0.05, random_state=1503)
    models = [("KMeans(n_clusters=2)", KMeans(n_clusters=2, random_state=0)),
              ("DBSCAN(eps=0.2)", DBSCAN(eps=0.2, min_samples=5)),
              ("AgglomerativeClustering\n(n_clusters=2, linkage=\"single\")",
               AgglomerativeClustering(n_clusters=2, linkage="single"))]
    fig, axes = plt.subplots(1, 3, figsize=(12.5, 4.3))
    for ax, (title, model) in zip(axes, models):
        labels = model.fit_predict(X)
        for k in np.unique(labels):
            color = GREY if k == -1 else C[[0, 3, 2, 4][k % 4]]
            ax.scatter(*X[labels == k].T, s=9, color=color, label="bruit (−1)" if k == -1 else None)
        if hasattr(model, "cluster_centers_"):
            ax.scatter(*model.cluster_centers_.T, s=120, marker="X", color=INK, label="centres")
            ax.legend(fontsize=8, loc="upper right")
        ax.set_title(title, fontsize=10.5)
        ax.set_aspect("equal")
        ax.set_xticks([])
        ax.set_yticks([])
    fig.tight_layout()
    save(fig, "clustering.png")


# ---------------------------------------------------------------------------- grid against random search
def fig_grid_random() -> None:
    rng = np.random.default_rng(1504)

    def score(h1, h2):                       # only h1 matters (a narrow peak), h2 barely
        return np.exp(-((h1 - 0.62) / 0.08) ** 2) + 0.03 * h2

    g = np.linspace(0, 1, 300)
    G1, G2 = np.meshgrid(g, g)
    grid = np.array([(a, b) for a in (1 / 6, 1 / 2, 5 / 6) for b in (1 / 6, 1 / 2, 5 / 6)])
    rand = rng.uniform(0, 1, (9, 2))
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.2), gridspec_kw={"width_ratios": [1, 1, 1.25]})
    for ax, pts, title in ((axes[0], grid, "(a) grille 3 × 3 : 3 valeurs de h₁"),
                           (axes[1], rand, "(b) 9 essais au hasard : 9 valeurs de h₁")):
        ax.contourf(G1, G2, score(G1, G2), levels=12, cmap=wbplot.sequential_cmap(), alpha=0.75)
        ax.scatter(*pts.T, s=55, color=C[3], edgecolor="white", zorder=3)
        for h1 in pts[:, 0]:
            ax.plot([h1, h1], [-0.06, -0.01], color=C[3], lw=2, clip_on=False)
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.set_xlabel("h₁ (important)")
        ax.set_ylabel("h₂ (sans effet ou presque)")
        ax.set_title(title, fontsize=10.5)
    n = np.arange(1, 101)
    for q, color in zip((0.02, 0.10, 0.20), (C[0], C[1], C[3])):
        axes[2].plot(n, 1 - (1 - q) ** n, lw=1.7, color=color, label=f"q = {fr(100 * q, 0)} %")
    axes[2].set_xlabel("nombre d'essais au hasard n")
    axes[2].set_ylabel("P(au moins un essai dans le meilleur q)")
    axes[2].set_ylim(0, 1.02)
    axes[2].set_title("(c) 1 − (1 − q)ⁿ", fontsize=10.5)
    axes[2].legend(fontsize=8.5, loc="lower right")
    fig.tight_layout()
    save(fig, "grille_hasard.png")


# ---------------------------------------------------------------------------- folds with and without a Pipeline
# One feature, five folds of 40 values whose means differ: the « μ, σ » learned from four folds changes from one
# round to the next, while the one learned once on all the rows never changes (and has seen the validation fold).
_FOLD_VALUES = [np.random.default_rng(1507 + f).normal(m, 2.0, 40) for f, m in enumerate((4.0, 5.5, 3.5, 6.0, 5.0))]
LEAK = wbplot.BAD


def _mu_sigma(folds) -> tuple[float, float]:
    values = np.concatenate([_FOLD_VALUES[f] for f in folds])
    return float(values.mean()), float(values.std())


def _arrow(ax, a, b, color, lw=1.4, style="-|>", ls="-"):
    ax.annotate("", xy=b, xytext=a, arrowprops=dict(arrowstyle=style, color=color, lw=lw, ls=ls,
                                                    shrinkA=0, shrinkB=0), zorder=2)


def draw_cv_panel(ax, leak: bool, tour: int, phase: int = 2, small: bool = False, show_leak_label: bool = True,
                  title: bool = True) -> None:
    """One panel of the figure: the five folds of round ``tour`` (0 to 4) and the box « μ, σ » with its arrows.

    phase 0: the arrows that feed the box (fit) ; phase 1: plus the arrow « transform » towards the validation
    fold and the line « score » ; phase 2: everything (the still figure)."""
    fs = 7.6 if small else 9.2
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 10)
    ax.axis("off")
    xs = [0.35 + 1.9 * f for f in range(5)]           # left edges of the five folds
    w, y0, h = 1.6, 2.6, 1.3
    for f, x in enumerate(xs):
        val = f == tour
        ax.add_patch(Rectangle((x, y0), w, h, fc=C[1] if val else C[0], ec="white", lw=1.5, zorder=3))
        ax.text(x + w / 2, y0 + h / 2, f"fold {f + 1}", ha="center", va="center", color="white",
                fontsize=fs, weight="bold", zorder=4)
    box_x, box_w, box_y, box_h = 2.4, 5.2, 7.0, 1.7
    if leak:
        mu, sd = _mu_sigma(range(5))
        head = "μ, σ : une fois, sur les 5 folds"
    else:
        mu, sd = _mu_sigma([f for f in range(5) if f != tour])
        head = f"μ, σ du tour {tour + 1} : 4 folds"
    ax.add_patch(FancyBboxPatch((box_x, box_y), box_w, box_h, boxstyle="round,pad=0.08", fc="#f4f3ef",
                                ec=LEAK if leak and show_leak_label else C[0], lw=1.8, zorder=3))
    ax.text(5, box_y + box_h * 0.68, head, ha="center", va="center", fontsize=fs, zorder=4)
    ax.text(5, box_y + box_h * 0.28, f"μ = {fr(mu, 2)} · σ = {fr(sd, 2)}", ha="center", va="center",
            fontsize=fs + 0.6, family="monospace", weight="bold", zorder=4)
    for f, x in enumerate(xs):                         # the arrows that feed the box
        if not leak and f == tour:
            continue
        start, end = (x + w / 2, y0 + h + 0.05), (box_x + 0.6 + f * (box_w - 1.2) / 4, box_y - 0.12)
        is_leak = leak and f == tour and show_leak_label     # the flashcard front does not give the answer away
        _arrow(ax, start, end, LEAK if is_leak else wbplot.TEXT_MUTED, lw=2.6 if is_leak else 1.2)
        if is_leak and show_leak_label:
            mx, my = (start[0] + end[0]) / 2, (start[1] + end[1]) / 2
            ax.text(mx + 0.25, my, "⚡ fuite", color=LEAK, fontsize=fs + 0.6, weight="bold", ha="left",
                    va="center", zorder=5)
    if phase >= 1:
        vx = xs[tour] + w / 2
        if leak:
            txt = "le fold noté a servi à apprendre μ, σ : score trop beau"
        else:
            sx = min(max(vx, box_x + 0.4), box_x + box_w - 0.4)
            _arrow(ax, (sx, box_y - 0.12), (vx, y0 + h + 0.1), C[1], lw=2.4, ls="--")
            right = vx < 7
            ax.text((sx + vx) / 2 + (0.25 if right else -0.25), (box_y + y0 + h) / 2, "transform", color=C[1],
                    fontsize=fs + 0.6, ha="left" if right else "right", va="center", style="italic", weight="bold",
                    zorder=5)
            txt = "le fold noté n'est que transformé : score honnête"
        ax.text(5, 1.6, f"tour {tour + 1} / 5 · modèle appris sur les bleus, noté sur l'orange", ha="center",
                fontsize=fs - 0.4, color=INK)
        ax.text(5, 0.75, txt, ha="center", fontsize=fs - 0.2, color=LEAK if leak else wbplot.GOOD, weight="bold")
    if title:
        ax.set_title("(a) scaler.fit(X), puis cross_val_score : fuite" if leak
                     else "(b) cross_val_score(make_pipeline(scaler, modèle))", fontsize=fs + 1.2)


def fig_pipeline_cv() -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6))
    for ax, leak in zip(axes, (True, False)):
        draw_cv_panel(ax, leak, tour=2)
    fig.tight_layout()
    save(fig, "pipeline_cv.png")


def anim_pipeline_cv() -> None:
    from wb import anim

    def setup(fig):
        return fig.subplots(1, 2)

    def draw(axes, t):
        tour, phase = divmod(t, 2)
        for ax, leak in zip(axes, (True, False)):
            draw_cv_panel(ax, leak, tour, phase, small=True)

    anim.gif(OUT / "anim_pipeline_cv.gif", draw, frames=10, fps=1.5, hold_last=1.2, size=(720, 330),
                    setup=setup)


# ---------------------------------------------------------------------------- anatomy of a Pipeline
STEPS = [("PolynomialFeatures", "poly", "poly__degree", "(n, 2) → (n, 10)"),
         ("StandardScaler", "scale", "scale__with_mean", "(n, 10) → (n, 10)"),
         ("RidgeClassifier", "ridge", "ridge__alpha", "(n, 10) → classes")]


def draw_anatomy(ax, hide_fit: bool = False) -> None:
    ax.set_xlim(0, 12)
    ax.set_ylim(0, 7)
    ax.axis("off")
    xs = [1.9, 5.6, 9.3]
    for (cls, name, key, shape), x in zip(STEPS, xs):
        ax.add_patch(FancyBboxPatch((x - 1.45, 2.9), 2.9, 1.2, boxstyle="round,pad=0.08", fc="#eef4fc", ec=C[0],
                                    lw=1.5, zorder=3))
        ax.text(x, 3.68, cls, ha="center", va="center", fontsize=10, weight="bold", zorder=4)
        ax.text(x, 3.2, f"étape « {name} »", ha="center", va="center", fontsize=8.8, color=wbplot.TEXT_MUTED,
                zorder=4)
        ax.text(x, 2.35, key, ha="center", va="center", fontsize=9, family="monospace", color=C[2])
        ax.text(x, 1.9, shape, ha="center", va="center", fontsize=8.3, color=wbplot.TEXT_MUTED)
    fit_labels = ["?", "?", "?"] if hide_fit else ["fit_transform", "fit_transform", "fit"]
    rows = [(5.6, "pipe.fit(X_train, y_train)", fit_labels, C[0]),
            (0.7, "pipe.predict(X_new)", ["transform", "transform", "predict → ŷ"], C[1])]
    for y, head, labels, color in rows:
        ax.text(0.05, y + 0.62, head, fontsize=9.6, family="monospace", color=color, weight="bold")
        _arrow(ax, (0.2, y), (11.8, y), color, lw=1.6)
        for x, label in zip(xs, labels):
            ax.text(x, y + 0.08, label, ha="center", va="bottom", fontsize=9.6, color=color,
                    bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="none"), zorder=4)
            ax.plot([x, x], [y - 0.05 if y > 3 else y + 0.05, 4.2 if y > 3 else 1.65], color=color, lw=0.8,
                    ls=":", zorder=1)


def fig_pipeline_anatomy() -> None:
    fig, ax = plt.subplots(figsize=(10.5, 4.4))
    draw_anatomy(ax)
    ax.set_title("Un Pipeline : fit enchaîne les fit_transform, predict les transform ; "
                 "une clé de grille = étape__paramètre", fontsize=10.5)
    save(fig, "pipeline_anatomie.png")


# ---------------------------------------------------------------------------- a ColumnTransformer
def fig_column_transformer() -> None:
    fig, ax = plt.subplots(figsize=(11.5, 4.9))
    ax.set_xlim(0, 13)
    ax.set_ylim(0, 7.4)
    ax.axis("off")
    cols = [("age", "num"), ("revenu", "num"), ("achats", "num"), ("ville", "cat"), ("abonnement", "cat"),
            ("id_client", "drop")]
    color_of = {"num": C[0], "cat": C[1], "drop": GREY}
    ax.text(1.55, 7.0, "le DataFrame d'entrée", ha="center", fontsize=9.8, weight="bold")
    for i, (name, kind) in enumerate(cols):
        y = 6.2 - 0.85 * i
        ax.add_patch(Rectangle((0.3, y - 0.3), 2.5, 0.6, fc=color_of[kind], ec="white", alpha=0.9))
        ax.text(1.55, y, name + (" (NaN)" if name in ("revenu", "ville") else ""), ha="center", va="center",
                color="white", fontsize=9.2, weight="bold")
    y_drop = 6.2 - 0.85 * 5
    ax.plot([0.3, 2.8], [y_drop - 0.3, y_drop + 0.3], color=INK, lw=1.5)
    ax.plot([0.3, 2.8], [y_drop + 0.3, y_drop - 0.3], color=INK, lw=1.5)
    branches = [(5.5, "« num » : make_column_selector(dtype_include=\"number\")",
                 "SimpleImputer(strategy=\"median\")  →  StandardScaler()", C[0], [0, 1, 2]),
                (3.0, "« cat » : make_column_selector(dtype_include=object)",
                 "SimpleImputer(strategy=\"most_frequent\")  →  OneHotEncoder()", C[1], [3, 4])]
    for y, head, steps, color, members in branches:
        ax.add_patch(FancyBboxPatch((3.35, y - 0.75), 5.8, 1.5, boxstyle="round,pad=0.08", fc="white", ec=color,
                                    lw=1.6))
        ax.text(6.25, y + 0.35, head, ha="center", va="center", fontsize=7.9, color=color, weight="bold")
        ax.text(6.25, y - 0.3, steps, ha="center", va="center", fontsize=8.2, family="monospace")
        for i in members:
            _arrow(ax, (2.85, 6.2 - 0.85 * i), (3.3, y), color, lw=1.0)
    ax.text(6.25, 1.25, "remainder=\"drop\" : id_client, non cité, est retiré", ha="center", fontsize=8.8,
            color=wbplot.TEXT_MUTED, style="italic")
    outs = [("num__age", 0), ("num__revenu", 0), ("num__achats", 0), ("cat__ville_Lyon", 1), ("cat__ville_Nantes", 1),
            ("cat__ville_Paris", 1), ("cat__abonnement_annuel", 1), ("cat__abonnement_mensuel", 1)]
    ax.text(11.2, 7.0, "la sortie, côte à côte", ha="center", fontsize=9.8, weight="bold")
    for i, (name, b) in enumerate(outs):
        y = 6.35 - 0.68 * i
        ax.add_patch(Rectangle((9.55, y - 0.27), 3.3, 0.54, fc=(C[0], C[1])[b], ec="white", alpha=0.85))
        ax.text(11.2, y, name, ha="center", va="center", color="white", fontsize=8.6, family="monospace")
    for y, color, (lo, hi) in ((5.5, C[0], (0, 2)), (3.0, C[1], (3, 7))):
        _arrow(ax, (9.2, y), (9.5, 6.35 - 0.68 * (lo + hi) / 2), color, lw=1.4)
    ax.set_title("Un ColumnTransformer : chaque groupe de colonnes sa préparation, un seul objet, des noms "
                 "« branche__colonne »", fontsize=10.5)
    save(fig, "column_transformer.png")


# ---------------------------------------------------------------------------- which supervised model?
def fig_model_tree() -> None:
    """Decision tree « quel modèle supervisé ? » (also shown by annexes/quel_modele_quand.md)."""
    fig, ax = plt.subplots(figsize=(11, 5.9))
    ax.axis("off")
    question = dict(boxstyle="round,pad=0.45", fc="#eef4fc", ec=C[0], lw=1.4)
    answer = dict(boxstyle="round,pad=0.45", fc="#fdf0e9", ec=C[1], lw=1.4)

    def box(x, y, text, style, size=9.4):
        ax.text(x, y, text, ha="center", va="center", fontsize=size, bbox=style, zorder=3)

    def arrow(a, b, label, side="left"):
        ax.annotate("", xy=b, xytext=a, arrowprops=dict(arrowstyle="->", color=wbplot.TEXT_MUTED, lw=1.3), zorder=2)
        mx, my = (a[0] + b[0]) / 2, (a[1] + b[1]) / 2
        ax.text(mx + (-0.12 if side == "left" else 0.12), my, label, fontsize=9, style="italic",
                ha="right" if side == "left" else "left", va="center", color=wbplot.TEXT_MUTED)

    box(5.3, 5.35, "Des données tabulaires ?\n(des colonnes de nombres et de catégories)", question)
    box(2.0, 3.85, "Du texte ?", question)
    box(0.45, 2.2, "Naïve Bayes ou régression\nlogistique sur TF-IDF\n(ch. 13)", answer, 8.7)
    box(3.25, 2.2, "Images, son, séquences :\nun réseau de neurones\n(parties IV et V)", answer, 8.7)
    box(8.0, 3.85, "Chaque décision doit-elle\nêtre expliquée ?", question)
    box(6.35, 2.2, "Petit arbre ou régression\nlogistique : des règles et\ndes coefficients lisibles", answer, 8.7)
    box(9.75, 2.2, "Peu d'exemples (quelques milliers),\npeu de features, frontière courbe ?", question)
    box(7.85, 0.55, "SVM à noyau RBF ou kNN,\naprès standardisation (ch. 13)", answer, 8.7)
    box(11.25, 0.55, "Gradient boosting (HistGB),\nforêt aléatoire (ch. 14)", answer, 8.7)
    arrow((4.6, 4.95), (2.6, 4.2), "non")
    arrow((6.0, 4.95), (7.6, 4.3), "oui", "right")
    arrow((1.6, 3.55), (0.8, 2.85), "oui")
    arrow((2.4, 3.55), (3.1, 2.85), "non", "right")
    arrow((7.5, 3.4), (6.8, 2.85), "oui")
    arrow((8.5, 3.4), (9.4, 2.7), "non", "right")
    arrow((9.0, 1.75), (8.2, 1.15), "oui")
    arrow((10.0, 1.75), (10.9, 1.15), "non", "right")
    ax.text(5.6, -0.55, "Toujours : une baseline (DummyClassifier, régression logistique) et la validation croisée sur "
            "les mêmes folds tranchent (ch. 8, 15.27).", ha="center", fontsize=9, color=wbplot.TEXT_MUTED,
            style="italic")
    ax.set_xlim(-0.9, 12.9)
    ax.set_ylim(-0.9, 5.95)
    ax.set_title("Quel modèle supervisé ? Trois questions avant de comparer en validation croisée", fontsize=11.5)
    save(fig, "arbre_modele.png")


# ---------------------------------------------------------------------------- flashcard fronts (no caption)
def anki_images() -> None:
    fig, ax = plt.subplots(figsize=(5.6, 4.2))
    draw_cv_panel(ax, True, tour=2, phase=0, show_leak_label=False, title=False)
    save(fig, "anki_fuite.png")
    fig, ax = plt.subplots(figsize=(9.5, 4.0))
    draw_anatomy(ax, hide_fit=True)
    save(fig, "anki_anatomie.png")


# ---------------------------------------------------------------------------- polynomial ridge boundaries
def fig_polynomial() -> None:
    from sklearn.datasets import make_circles
    from sklearn.linear_model import RidgeClassifier
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import PolynomialFeatures, StandardScaler

    X, y = make_circles(n_samples=300, factor=0.55, noise=0.12, random_state=1506)
    xx, yy = np.meshgrid(np.linspace(-1.6, 1.6, 300), np.linspace(-1.6, 1.6, 300))
    grid = np.c_[xx.ravel(), yy.ravel()]
    fig, axes = plt.subplots(1, 3, figsize=(12.5, 4.3))
    for ax, degree in zip(axes, (1, 2, 8)):
        model = make_pipeline(PolynomialFeatures(degree), StandardScaler(), RidgeClassifier(alpha=1e-3)).fit(X, y)
        z = model.predict(grid).reshape(xx.shape)
        ax.contourf(xx, yy, z, levels=[-0.5, 0.5, 1.5], cmap=light([C[0], C[3]]))
        ax.contour(xx, yy, model.decision_function(grid).reshape(xx.shape), levels=[0], colors=INK, linewidths=1)
        for c in (0, 1):
            ax.scatter(*X[y == c].T, s=16, color=(C[0], C[3])[c], edgecolor="white", linewidth=0.4)
        ax.set_title(f"PolynomialFeatures(degree={degree})", fontsize=10.5)
        ax.set_aspect("equal")
        ax.set_xticks([])
        ax.set_yticks([])
    fig.tight_layout()
    save(fig, "features_polynomiales.png")


def main() -> int:
    wbplot.set_style()
    print(f"Figures of chapter 15 → {OUT.relative_to(ROOT)}")
    fig_outputs()
    fig_scaler()
    fig_clustering()
    fig_grid_random()
    fig_pipeline_cv()
    anim_pipeline_cv()
    fig_pipeline_anatomy()
    fig_column_transformer()
    fig_model_tree()
    anki_images()
    fig_polynomial()
    return 0


if __name__ == "__main__":
    sys.exit(main())
