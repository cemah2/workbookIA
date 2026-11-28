#!/usr/bin/env python
"""Draw the figures of chapter 14 (used by Claude).

    python tools/chapters/figures_ch14.py

Writes small PNG files into chapitres/ch14_ensembles/figures/. Every figure is computed or drawn
here (never copied from the book): the probability that a majority of independent voters is right
and the variance of a mean of correlated models, the probability of never being drawn by a
bootstrap and the number of copies of a sample in a bootstrap, the boundaries of one tree, a bagging,
a random forest and ExtraTrees (the reference mylearn.ensemble), the sample weights of AdaBoost after
a few rounds, a gradient boosting on a noisy sine and its residuals, and the impurity and permutation
importances of a forest with an identifier column. None of them uses the data or the numbers of an
exercise (no penguins, no California, no moons): the paper exercises 14.1 to 14.7 use voters right with
the probabilities 0.7, 0.4, 0.6, 0.51 and 0.45 (the figure draws 0.42, 0.55 and 0.65), n = 8, 10 and 1000, and
other points.
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import ListedColormap  # noqa: E402
from matplotlib.ticker import FuncFormatter, ScalarFormatter  # noqa: E402
from scipy import stats  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "solutions"))

from mylearn_ref import ensemble as me  # noqa: E402
from wb import plot as wbplot  # noqa: E402

OUT = ROOT / "chapitres" / "ch14_ensembles" / "figures"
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


# ---------------------------------------------------------------------------- votes and variance
def fig_votes() -> None:
    fig, (a, b) = plt.subplots(1, 2, figsize=(12, 4.2))
    M = np.arange(1, 102, 2)
    for p, color in zip((0.65, 0.55, 0.42), (C[0], C[1], C[3])):
        a.plot(M, stats.binom.sf(M // 2, M, p), "o-", ms=2.5, lw=1.4, color=color,
               label=f"chaque votant juste à {fr(100 * p, 0)} %")
    a.axhline(0.5, color=GREY, lw=0.8, ls="--")
    a.set_xlabel("nombre de votants M (impair)")
    a.set_ylabel("P(la majorité a raison)")
    a.set_ylim(0, 1.02)
    a.set_title("(a) votants indépendants, deux classes", fontsize=10.5)
    a.legend(fontsize=8.5, loc="center right")
    M = np.arange(1, 101)
    for rho, color in zip((0.0, 0.2, 0.6), (C[0], C[1], C[3])):
        b.plot(M, rho + (1 - rho) / M, lw=1.6, color=color, label=f"ρ = {fr(rho, 1)}")
        if rho > 0:
            b.axhline(rho, color=color, lw=0.8, ls=":")
    b.set_xscale("log")
    b.set_xlabel("nombre de modèles M (échelle log)")
    b.set_ylabel("variance de la moyenne (σ² = 1)")
    b.set_title("(b) moyenne de M modèles de corrélation ρ", fontsize=10.5)
    b.legend(fontsize=8.5)
    fig.tight_layout()
    save(fig, "vote_majorite.png")


# ---------------------------------------------------------------------------- bootstrap
def fig_bootstrap() -> None:
    fig, (a, b) = plt.subplots(1, 2, figsize=(12, 4.2))
    n = np.unique(np.round(np.logspace(0, 3.3, 60)).astype(int))
    n = n[n >= 2]
    a.plot(n, (1 - 1 / n) ** n, "o-", ms=2.5, lw=1.4, color=C[0], label="(1 − 1/n)ⁿ")
    a.axhline(np.exp(-1), color=C[3], lw=1.0, ls="--", label=f"e⁻¹ ≈ {fr(np.exp(-1), 3)}")
    a.set_xscale("log")
    a.set_xlabel("taille n du jeu d'entraînement (échelle log)")
    a.set_ylabel("P(un exemple n'est jamais tiré)")
    a.set_ylim(0.2, 0.42)
    a.set_title("(a) un bootstrap de n tirages parmi n", fontsize=10.5)
    a.legend(fontsize=8.5)
    rng = np.random.default_rng(1402)
    counts = np.bincount(me.bootstrap_indices(1000, rng=rng), minlength=1000)
    k = np.arange(0, 7)
    share = np.array([np.mean(counts == j) for j in k])
    b.bar(k, share, color=C[0], width=0.7, label="un bootstrap de 1 000 tirages parmi 1 000")
    b.plot(k, stats.poisson.pmf(k, 1), "o", color=C[3], ms=5, label="loi de Poisson de moyenne 1")
    b.set_xlabel("nombre de copies d'un exemple dans le bootstrap")
    b.set_ylabel("part des exemples")
    b.set_title("(b) combien de fois chaque exemple est tiré", fontsize=10.5)
    b.legend(fontsize=8.5)
    fig.tight_layout()
    save(fig, "bootstrap.png")


# ---------------------------------------------------------------------------- boundaries
def noisy_two_classes(seed=1403, n=400):
    rng = np.random.default_rng(seed)
    X = rng.uniform(-2.0, 2.0, size=(n, 2))
    score = X[:, 1] - 0.8 * np.sin(1.6 * X[:, 0])
    y = (score + 0.35 * rng.normal(size=n) > 0).astype(int)
    return X, y


def fig_boundaries() -> None:
    X, y = noisy_two_classes()
    xx, yy = np.meshgrid(np.linspace(-2.1, 2.1, 160), np.linspace(-2.1, 2.1, 160))
    G = np.column_stack([xx.ravel(), yy.ravel()])
    models = [("un arbre sans limite", me.DecisionTreeClassifier(random_state=0)),
              ("bagging de 100 arbres", me.BaggingClassifier(n_estimators=100, random_state=0)),
              ("forêt aléatoire de 100 arbres", me.RandomForestClassifier(n_estimators=100, random_state=0)),
              ("ExtraTrees de 100 arbres", me.ExtraTreesClassifier(n_estimators=100, random_state=0))]
    fig, axes = plt.subplots(1, 4, figsize=(15, 4.0))
    for ax, (title, model) in zip(axes, models):
        model.fit(X, y)
        proba = model.predict_proba(G)[:, 1].reshape(xx.shape)
        ax.contourf(xx, yy, proba, levels=np.linspace(0, 1, 11), cmap="RdBu_r", alpha=0.35)
        ax.contour(xx, yy, proba, levels=[0.5], colors=[INK], linewidths=0.9)
        for c in range(2):
            ax.scatter(*X[y == c].T, s=9, color=(C[0], C[3])[c], edgecolor="white", linewidth=0.3)
        ax.set_title(title, fontsize=10.5)
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_aspect("equal")
    fig.tight_layout()
    save(fig, "bagging_frontieres.png")


# ---------------------------------------------------------------------------- AdaBoost weights
def fig_adaboost_weights() -> None:
    rng = np.random.default_rng(1404)
    X = rng.uniform(0, 4, size=(40, 2))
    y = ((X[:, 0] > 1.6) ^ (X[:, 1] > 2.6)).astype(int)
    flip = rng.choice(40, size=3, replace=False)
    y[flip] = 1 - y[flip]
    ada = me.AdaBoostClassifier(n_estimators=3).fit(X, y)
    w = np.full(len(y), 1 / len(y))
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.4))
    for m, ax in enumerate(axes):
        for c in range(2):
            ax.scatter(*X[y == c].T, s=2200 * w[y == c], color=(C[0], C[3])[c], edgecolor=INK, linewidth=0.4,
                       alpha=0.85, label=f"classe {c}")
        stump = ada.estimators_[m]
        f, t = stump.root_.feature, stump.root_.threshold
        if f == 0:
            ax.axvline(t, color=INK, lw=1.4, ls="--")
        else:
            ax.axhline(t, color=INK, lw=1.4, ls="--")
        wrong = stump.predict(X) != y
        ax.set_title(f"tour {m + 1} : poids avant la souche {m + 1} ; erreur pondérée "
                     f"{fr(ada.estimator_errors_[m], 3)}", fontsize=9.5)
        ax.set_xlim(-0.2, 4.2)
        ax.set_ylim(-0.2, 4.2)
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_aspect("equal")
        w = np.where(wrong, w * np.exp(ada.estimator_weights_[m]), w)
        w = w / w.sum()
    axes[0].legend(loc="lower left", fontsize=8, markerscale=0.4)
    fig.tight_layout()
    save(fig, "adaboost_poids.png")


# ---------------------------------------------------------------------------- gradient boosting
def fig_gradient_boosting() -> None:
    rng = np.random.default_rng(1405)
    x = np.sort(rng.uniform(0, 6, 120))
    y = np.sin(x) + 0.3 * x + 0.25 * rng.normal(size=120)
    X = x.reshape(-1, 1)
    grid = np.linspace(0, 6, 400).reshape(-1, 1)
    gb = me.GradientBoostingRegressor(n_estimators=50, learning_rate=0.3, max_depth=2).fit(X, y)
    stages = list(gb.staged_predict(grid))
    fig, (a, b) = plt.subplots(1, 2, figsize=(12, 4.2))
    a.scatter(x, y, s=10, color=GREY, label="données")
    for m, color in zip((1, 5, 50), (C[1], C[0], C[3])):
        a.plot(grid[:, 0], stages[m - 1], lw=1.6, color=color, label=f"après {m} arbre{'s' if m > 1 else ''}")
    a.set_xlabel("x")
    a.set_ylabel("y")
    a.set_title("(a) la prédiction se construit arbre après arbre", fontsize=10.5)
    a.legend(fontsize=8.5)
    F5 = list(gb.staged_predict(X))[4]
    b.axhline(0, color=GREY, lw=0.8)
    b.scatter(x, y - F5, s=10, color=C[0])
    b.set_xlabel("x")
    b.set_ylabel("résidu y − F₅(x)")
    b.set_title("(b) les résidus après 5 arbres : la cible du sixième", fontsize=10.5)
    fig.tight_layout()
    save(fig, "gradient_boosting.png")


# ---------------------------------------------------------------------------- importances
def fig_importances() -> None:
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.inspection import permutation_importance
    from sklearn.model_selection import train_test_split

    rng = np.random.default_rng(1406)
    n = 800
    X = rng.normal(size=(n, 5))
    y = (1.5 * X[:, 0] + X[:, 1] - 0.7 * X[:, 2] + 0.8 * rng.normal(size=n) > 0).astype(int)
    X[:, 3] = rng.integers(0, 3, size=n)                          # noise with 3 values (low cardinality)
    X[:, 4] = rng.permutation(n)                                  # an identifier: one value per row
    names = ["x₀", "x₁", "x₂", "bruit à 3 valeurs", "identifiant"]
    X_tr, X_va, y_tr, y_va = train_test_split(X, y, test_size=0.4, random_state=0)
    forest = RandomForestClassifier(n_estimators=200, random_state=0, n_jobs=1).fit(X_tr, y_tr)
    perm = permutation_importance(forest, X_va, y_va, n_repeats=20, random_state=0)
    fig, (a, b) = plt.subplots(1, 2, figsize=(12, 3.8), sharey=True)
    pos = np.arange(5)[::-1]
    a.barh(pos, forest.feature_importances_, color=C[0])
    a.set_title("(a) importance MDI (entraînement)", fontsize=10.5)
    a.set_yticks(pos)
    a.set_yticklabels(names)
    b.barh(pos, perm.importances_mean, xerr=perm.importances_std, color=C[3])
    b.axvline(0, color=GREY, lw=0.8)
    b.set_title("(b) importance par permutation (validation)", fontsize=10.5)
    a.set_xlabel("baisse d'impureté (normalisée)")
    b.set_xlabel("baisse de l'accuracy")
    fig.tight_layout()
    save(fig, "importances.png")


# ---------------------------------------------------------------------------- V4 (session 80): animations, map, cards
def xor_points():
    """The 40 points of the « exclusive or » of the AdaBoost figures, 3 labels flipped (no exercise uses them)."""
    rng = np.random.default_rng(1404)
    X = rng.uniform(0, 4, size=(40, 2))
    y = ((X[:, 0] > 1.6) ^ (X[:, 1] > 2.6)).astype(int)
    flip = rng.choice(40, size=3, replace=False)
    y[flip] = 1 - y[flip]
    return X, y


def adaboost_rounds(X, y, n_rounds):
    """The reference AdaBoost and, for each round m, the sample weights BEFORE its stump (normalised)."""
    ada = me.AdaBoostClassifier(n_estimators=n_rounds).fit(X, y)
    w = np.full(len(y), 1 / len(y))
    weights = []
    for m in range(len(ada.estimators_)):
        weights.append(w.copy())
        wrong = ada.estimators_[m].predict(X) != y
        w = np.where(wrong, w * np.exp(ada.estimator_weights_[m]), w)
        w = w / w.sum()
    return ada, weights


def anim_adaboost() -> None:
    """GIF of 10 rounds of AdaBoost (A3-07): left, the weights (size) before the stump of the round, the stump
    dashed, ε and α; right, the boundary of the ensemble after m stumps and its training accuracy."""
    from wb import anim

    X, y = xor_points()
    ada, weights = adaboost_rounds(X, y, 10)
    n = len(ada.estimators_)
    xx, yy = np.meshgrid(np.linspace(-0.2, 4.2, 150), np.linspace(-0.2, 4.2, 150))
    G = np.column_stack([xx.ravel(), yy.ravel()])
    on_grid = list(ada.staged_predict(G))
    on_train = list(ada.staged_predict(X))
    pale = light(C[:2])

    def setup(fig):
        return fig.subplots(1, 2)

    def stump_line(ax, stump, color=INK, lw=2.0, ls="--"):
        f, t = stump.root_.feature, stump.root_.threshold
        if f == 0:
            ax.plot([t, t], [-0.2, 4.2], color=color, lw=lw, ls=ls)
        else:
            ax.plot([-0.2, 4.2], [t, t], color=color, lw=lw, ls=ls)

    def frame(ax):
        ax.set_xlim(-0.2, 4.2)
        ax.set_ylim(-0.2, 4.2)
        ax.set_xticks([])                             # no set_aspect("equal"): constrained layout would clip the titles
        ax.set_yticks([])

    def draw(axes, t):
        a, b = axes
        m = t                                         # round m + 1
        w = weights[m]
        for c, marker in zip(range(2), "os"):
            a.scatter(*X[y == c].T, s=1600 * w[y == c], color=C[c], marker=marker, edgecolor=INK, linewidth=0.4,
                      alpha=0.85, zorder=3)
        stump_line(a, ada.estimators_[m])
        frame(a)
        a.set_title(f"tour {m + 1} · ε = {fr(ada.estimator_errors_[m], 3)} · α = {fr(ada.estimator_weights_[m], 2)}",
                    fontsize=9.5, family="monospace")
        a.set_xlabel("taille = poids avant la souche (tiretée)", fontsize=8.5)
        b.contourf(xx, yy, on_grid[m].reshape(xx.shape), levels=[-0.5, 0.5, 1.5], cmap=pale)
        for k in range(m + 1):
            stump_line(b, ada.estimators_[k], color=wbplot.TEXT_MUTED, lw=0.6, ls=":")
        for c, marker in zip(range(2), "os"):
            b.scatter(*X[y == c].T, s=16, color=C[c], marker=marker, edgecolor="white", linewidth=0.3, zorder=3)
        wrong = on_train[m] != y
        b.scatter(*X[wrong].T, s=110, facecolors="none", edgecolors=wbplot.BAD, linewidth=1.2, zorder=4)
        frame(b)
        acc = float(np.mean(~wrong))
        b.set_title(f"ensemble de {m + 1} souche{'s' if m else ''} · accuracy {fr(acc, 3)}", fontsize=9.5,
                    family="monospace")
        b.set_xlabel("mal classés entourés", fontsize=8.5)

    anim.gif(OUT / "anim_adaboost.gif", draw, frames=n, fps=1.7, hold_last=2.0, size=(720, 380), setup=setup)
    accs = [float(np.mean(p == y)) for p in on_train]
    print(f"    AdaBoost: {n} rounds, errors {np.round(ada.estimator_errors_, 3).tolist()}, accuracies "
          f"{np.round(accs, 3).tolist()}")


def sine_data():
    """The noisy sine of the gradient boosting figures (no exercise uses it)."""
    rng = np.random.default_rng(1405)
    x = np.sort(rng.uniform(0, 6, 120))
    y = np.sin(x) + 0.3 * x + 0.25 * rng.normal(size=120)
    return x, y


def anim_gradient_boosting() -> None:
    """GIF of a gradient boosting, m = 0 to 30 trees, two learning rates side by side (A3-08): top, the data and
    F_m; bottom, the residuals y − F_m and the next tree, in steps, that will fit them."""
    from wb import anim

    x, y = sine_data()
    X = x.reshape(-1, 1)
    grid = np.linspace(0, 6, 400).reshape(-1, 1)
    etas = (0.1, 1.0)
    models = {eta: me.GradientBoostingRegressor(n_estimators=31, learning_rate=eta, max_depth=2).fit(X, y)
              for eta in etas}
    stages = {eta: [np.full(len(grid), models[eta].init_)] + list(models[eta].staged_predict(grid)) for eta in etas}
    fitted_x = {eta: [np.full(len(x), models[eta].init_)] + list(models[eta].staged_predict(X)) for eta in etas}
    steps = [0, 1, 2, 3, 4, 5, 6, 8, 10, 12, 15, 20, 25, 30]

    def setup(fig):
        return fig.subplots(2, 2, sharex=True, height_ratios=[1.25, 1.0])

    def draw(axes, t):
        m = steps[t]
        for col, eta in enumerate(etas):
            a, b = axes[0, col], axes[1, col]
            a.scatter(x, y, s=7, color=GREY, zorder=2)
            if m > 0:
                a.plot(grid[:, 0], stages[eta][m - 1], color=wbplot.TEXT_MUTED, lw=0.8, ls=":")
            a.plot(grid[:, 0], stages[eta][m], color=C[1], lw=2.0)
            a.set_ylim(-0.9, 3.4)
            a.set_xlim(0, 6)
            r = y - fitted_x[eta][m]
            rmse = float(np.sqrt(np.mean(r ** 2)))
            a.set_title(f"η = {fr(eta, 1)} · {m} arbre{'s' if m > 1 else ''} · RMSE {fr(rmse, 3)}", fontsize=9.5,
                        family="monospace")
            b.axhline(0, color=GREY, lw=0.8)
            b.scatter(x, r, s=7, color=C[0], zorder=2)
            if m < 30:
                b.plot(grid[:, 0], models[eta].estimators_[m].predict(grid), color=C[1], lw=1.8,
                       drawstyle="steps-mid")
            b.set_ylim(-1.6, 1.6)
            b.set_xlim(0, 6)
            b.set_xticks([])
            a.set_xticks([])
        axes[0, 0].set_ylabel("y et F_m(x)", fontsize=9)
        axes[1, 0].set_ylabel("résidus y − F_m", fontsize=9)
        axes[1, 0].set_xlabel("en orange : l'arbre suivant, ajusté aux résidus", fontsize=8.5)
        axes[1, 1].set_xlabel("ajouté × η à la prédiction", fontsize=8.5)

    anim.gif(OUT / "anim_gradient_boosting.gif", draw, frames=len(steps), fps=2.6, hold_last=2.0, size=(720, 420),
             setup=setup)
    for eta in etas:
        r = [float(np.sqrt(np.mean((y - f) ** 2))) for f in fitted_x[eta]]
        print(f"    gradient boosting η = {eta}: RMSE train after 0, 5, 10, 30 trees: "
              f"{[round(r[k], 3) for k in (0, 5, 10, 30)]}")


def _box(ax, xy, w, h, text, color, fontsize=9, bold=False):
    from matplotlib.patches import FancyBboxPatch

    x0, y0 = xy
    ax.add_patch(FancyBboxPatch((x0, y0), w, h, boxstyle="round,pad=0.02,rounding_size=0.08", facecolor=color,
                                edgecolor=INK, linewidth=0.8))
    ax.text(x0 + w / 2, y0 + h / 2, text, ha="center", va="center", fontsize=fontsize,
            fontweight="bold" if bold else "normal", color=INK)


def _arrow(ax, start, end, color=INK):
    ax.annotate("", xy=end, xytext=start, arrowprops=dict(arrowstyle="-|>", color=color, lw=1.0,
                                                           shrinkA=0, shrinkB=0))


def fig_map() -> None:
    """The map of the chapter (A3-23): bagging in parallel (variance), boosting in series (bias)."""
    from matplotlib.colors import to_rgb

    pale = [tuple(0.80 + 0.20 * c for c in to_rgb(col)) for col in C[:4]]
    fig, (a, b) = plt.subplots(1, 2, figsize=(11.5, 4.3), width_ratios=[1.0, 1.25])
    for ax in (a, b):
        ax.set_xlim(0, 10)
        ax.set_ylim(0, 10)
        ax.axis("off")
    # left: bagging
    a.set_title("bagging, forêt aléatoire : en parallèle", fontsize=11, fontweight="bold")
    _box(a, (0.2, 4.2), 1.9, 1.6, "données\n(n exemples)", pale[0])
    ys = [7.6, 4.4, 1.2]
    labels = ["1", "2", "M"]
    for yb, lab in zip(ys, labels):
        _arrow(a, (2.1, 5.0), (3.0, yb + 0.6))
        _box(a, (3.0, yb), 1.9, 1.2, f"bootstrap {lab}", pale[2], fontsize=8.5)
        _arrow(a, (4.9, yb + 0.6), (5.5, yb + 0.6))
        _box(a, (5.5, yb), 1.9, 1.2, f"arbre\nprofond {lab}", pale[1], fontsize=8.5)
        _arrow(a, (7.4, yb + 0.6), (8.1, 5.0))
    a.text(4.0, 3.2, "⋮", fontsize=14, ha="center", va="center", color=INK)
    a.text(6.45, 3.2, "⋮", fontsize=14, ha="center", va="center", color=INK)
    _box(a, (8.1, 4.3), 1.8, 1.4, "moyenne\nou vote", pale[3], bold=True)
    a.text(5.0, 0.15, "membres indépendants et forts → réduit la variance", ha="center", fontsize=9.5,
           style="italic", color=INK)
    # right: boosting
    b.set_title("boosting (AdaBoost, gradient boosting) : en série", fontsize=11, fontweight="bold")
    xs = [0.1, 2.75, 5.4]
    for k, x0 in enumerate(xs):
        _box(b, (x0, 6.4), 1.9, 1.3, f"souche {k + 1}" if k < 2 else "souche M", pale[1], fontsize=8.5)
        if k < 2:
            _arrow(b, (x0 + 1.9, 7.05), (x0 + 2.75, 7.05))
            b.text(x0 + 2.3, 7.55, "⋯" if k == 1 else "", fontsize=12, ha="center")
        # the repondered samples under each stump
        rng = np.random.default_rng(140 + k)
        px = x0 + 0.25 + 1.4 * rng.random(7)
        py = 3.9 + 1.2 * rng.random(7)
        sizes = np.array([18, 18, 18, 18, 18, 18, 18], dtype=float)
        if k >= 1:
            sizes[[1, 4]] = 90
        if k >= 2:
            sizes[[1, 4]] = 50
            sizes[[2, 6]] = 110
        b.scatter(px, py, s=sizes, color=C[0], edgecolor=INK, linewidth=0.4)
        _arrow(b, (x0 + 0.95, 5.35), (x0 + 0.95, 6.4))
    b.text(2.3, 1.7, "taille = poids des exemples : les mal classés\ngrossissent d'une souche à l'autre", ha="left",
           va="center", fontsize=8.5, color=INK)
    _box(b, (7.95, 6.25), 2.0, 1.6, "somme\npondérée\nΣ αₘ hₘ", pale[3], bold=True)
    _arrow(b, (7.3, 7.05), (7.95, 7.05))
    _box(b, (0.1, 1.1), 1.9, 1.2, "données", pale[0], fontsize=8.5)
    _arrow(b, (1.05, 2.3), (1.05, 3.8))
    b.text(5.0, 0.15, "membres faibles, chacun corrige les précédents → réduit le biais", ha="center", fontsize=9.5,
           style="italic", color=INK)
    fig.tight_layout()
    save(fig, "carte_ensembles.png")


def fig_anki_cards() -> None:
    """The images of two « image » flashcards (no title: the question is on the card)."""
    # 1. AdaBoost: the weights after three rounds
    X, y = xor_points()
    ada, weights = adaboost_rounds(X, y, 4)
    fig, ax = plt.subplots(figsize=(4.4, 4.2))
    w = weights[3]
    for c, marker in zip(range(2), "os"):
        ax.scatter(*X[y == c].T, s=1600 * w[y == c], color=C[c], marker=marker, edgecolor=INK, linewidth=0.4,
                   alpha=0.85)
    ax.set_xlim(-0.2, 4.2)
    ax.set_ylim(-0.2, 4.2)
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])
    fig.tight_layout()
    save(fig, "anki_adaboost.png")
    # 2. three boosting curves on the sine: depth 1 (underfits), 3 (stops), 8 (learns by heart)
    x, yv = sine_data()
    rng = np.random.default_rng(1499)
    xv = np.sort(rng.uniform(0, 6, 300))
    yvv = np.sin(xv) + 0.3 * xv + 0.25 * rng.normal(size=300)
    fig, axes = plt.subplots(1, 3, figsize=(10.5, 3.0), sharey=True)
    from sklearn.ensemble import GradientBoostingRegressor

    for ax, depth, panel in zip(axes, (6, 1, 2), "ABC"):
        gb = GradientBoostingRegressor(n_estimators=300, learning_rate=0.3, max_depth=depth, random_state=0)
        gb.fit(x.reshape(-1, 1), yv)
        train = np.sqrt(gb.train_score_)
        val = [float(np.sqrt(np.mean((yvv - p) ** 2))) for p in gb.staged_predict(xv.reshape(-1, 1))]
        ax.plot(np.arange(1, 301), train, color=C[0], lw=1.6, label="entraînement")
        ax.plot(np.arange(1, 301), val, color=C[2], lw=1.6, ls="--", label="validation")
        ax.set_xscale("log")
        ax.set_ylim(0, 0.6)
        ax.set_title(panel, fontsize=11, fontweight="bold")
        ax.set_xlabel("nombre d'arbres")
    axes[0].set_ylabel("RMSE")
    axes[0].legend(fontsize=8)
    fig.tight_layout()
    save(fig, "anki_courbes.png")


def main() -> int:
    wbplot.set_style()
    print(f"Figures of chapter 14 -> {OUT.relative_to(ROOT)}")
    fig_votes()
    fig_bootstrap()
    fig_boundaries()
    fig_adaboost_weights()
    fig_gradient_boosting()
    fig_importances()
    fig_map()
    fig_anki_cards()
    anim_adaboost()
    anim_gradient_boosting()
    return 0


if __name__ == "__main__":
    sys.exit(main())
