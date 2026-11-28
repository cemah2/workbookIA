#!/usr/bin/env python
"""Draw the figures of chapter 13 (used by Claude).

    python tools/chapters/figures_ch13.py

Writes small PNG files into chapitres/ch13_classifieurs/figures/. Every figure is computed or drawn
here (never copied from the book): k-nearest-neighbour boundaries for three values of k on three
overlapping blobs, the margin and the support vectors of a linear SVM (separable, then overlapping
classes), a one-dimensional problem lifted onto a parabola, the RBF kernel for three values of gamma,
the rectangles of a decision tree that approximates a diagonal boundary, a depth-2 tree drawn with
plot_tree, the impurity measures of a two-class node, the posterior of a one-dimensional Gaussian
naive Bayes with unequal variances, and the sigmoid with the log-loss. None of them uses the data of
an exercise (no penguins, no MNIST, no moons, no circles, no texts): the paper exercises 13.1 to
13.9 and the notebook exercises 13.12 to 13.36 use other data and other numbers.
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

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "solutions"))

from mylearn_ref import naive_bayes as nb  # noqa: E402
from mylearn_ref import neighbors as nn  # noqa: E402
from mylearn_ref import tree as mt  # noqa: E402
from wb import plot as wbplot  # noqa: E402

OUT = ROOT / "chapitres" / "ch13_classifieurs" / "figures"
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


def grid_of(X, pad=0.6, n=300):
    x0, x1 = X[:, 0].min() - pad, X[:, 0].max() + pad
    y0, y1 = X[:, 1].min() - pad, X[:, 1].max() + pad
    xx, yy = np.meshgrid(np.linspace(x0, x1, n), np.linspace(y0, y1, n))
    return xx, yy, np.column_stack([xx.ravel(), yy.ravel()])


# ---------------------------------------------------------------------------- kNN and k
def three_blobs(seed=1301, n=70):
    rng = np.random.default_rng(seed)
    centres = np.array([[0.0, 0.0], [2.2, 0.6], [1.0, 2.2]])
    X = np.vstack([rng.normal(c, 0.85, (n, 2)) for c in centres])
    y = np.repeat(np.arange(3), n)
    return X, y


def fig_knn() -> None:
    X, y = three_blobs()
    xx, yy, G = grid_of(X, n=220)
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.4))
    for ax, k in zip(axes, (1, 15, 50)):
        pred = nn.KNeighborsClassifier(n_neighbors=k).fit(X, y).predict(G).reshape(xx.shape)
        ax.contourf(xx, yy, pred, levels=[-0.5, 0.5, 1.5, 2.5], cmap=light(C[:3]))
        ax.contour(xx, yy, pred, levels=[0.5, 1.5], colors=[INK], linewidths=0.7)
        for c in range(3):
            ax.scatter(*X[y == c].T, s=13, color=C[c], edgecolor="white", linewidth=0.3, label=f"classe {c}")
        acc = nn.KNeighborsClassifier(n_neighbors=k).fit(X, y).score(X, y)
        ax.set_title(f"k = {k} : accuracy d'entraînement {fr(acc, 2)}", fontsize=10.5)
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_aspect("equal")
    axes[0].legend(loc="lower right", fontsize=8, frameon=True)
    fig.tight_layout()
    save(fig, "knn_k.png")


# ---------------------------------------------------------------------------- SVM margin
def fig_svm() -> None:
    from sklearn.svm import SVC

    rng = np.random.default_rng(1302)
    sep_X = np.vstack([rng.normal([0, 0], 0.55, (25, 2)), rng.normal([3.2, 2.4], 0.55, (25, 2))])
    over_X = np.vstack([rng.normal([0, 0], 1.0, (40, 2)), rng.normal([2.4, 1.8], 1.0, (40, 2))])
    y25, y40 = np.repeat([0, 1], 25), np.repeat([0, 1], 40)
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.8))
    cases = [(axes[0], sep_X, y25, 1e6, "(a) Classes séparables, marge dure"),
             (axes[1], over_X, y40, 0.1, "(b) Classes qui se chevauchent, marge souple (C = 0,1)")]
    for ax, X, y, Cval, title in cases:
        svm = SVC(kernel="linear", C=Cval).fit(X, y)
        xx, yy, G = grid_of(X, pad=0.8, n=200)
        f = svm.decision_function(G).reshape(xx.shape)
        ax.contourf(xx, yy, (f > 0).astype(int), levels=[-0.5, 0.5, 1.5], cmap=light(C[:2]))
        ax.contour(xx, yy, f, levels=[-1, 0, 1], colors=[INK], linestyles=["--", "-", "--"], linewidths=[1, 1.6, 1])
        for c in range(2):
            ax.scatter(*X[y == c].T, s=18, color=C[c], edgecolor="white", linewidth=0.3)
        sv = svm.support_vectors_
        ax.scatter(*sv.T, s=110, facecolor="none", edgecolor=INK, linewidth=1.1, label=f"{len(sv)} vecteurs de support")
        w = svm.coef_[0]
        ax.set_title(f"{title}\nlargeur de la bande 2/‖w‖ = {fr(2 / np.linalg.norm(w), 2)}", fontsize=10)
        ax.legend(loc="upper left", fontsize=8.5)
        ax.set_aspect("equal")
        ax.set_xlabel("$x_1$")
        ax.set_ylabel("$x_2$")
    fig.tight_layout()
    save(fig, "svm_marge.png")


# ---------------------------------------------------------------------------- lifting 1D -> 2D
def fig_lift() -> None:
    rng = np.random.default_rng(1303)
    x_in = rng.uniform(-1.3, 1.3, 14)
    x_out = np.concatenate([rng.uniform(-3, -1.9, 7), rng.uniform(1.9, 3, 7)])
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.0), gridspec_kw={"width_ratios": [1, 1.1]})
    ax = axes[0]
    ax.scatter(x_in, np.zeros_like(x_in), s=40, color=C[0], label="classe 0")
    ax.scatter(x_out, np.zeros_like(x_out), s=40, color=C[1], marker="s", label="classe 1")
    ax.set_yticks([])
    ax.spines[["left", "top", "right"]].set_visible(False)
    ax.set_xlabel("$x$")
    ax.set_title("(a) Sur une droite : aucun seuil unique ne sépare les classes", fontsize=10)
    ax.legend(loc="upper center", fontsize=8.5, ncol=2, frameon=False, bbox_to_anchor=(0.5, 0.95))
    ax.set_ylim(-0.5, 1)
    ax = axes[1]
    xs = np.linspace(-3.2, 3.2, 200)
    ax.plot(xs, xs**2, color=GREY, lw=1, label="$z = x^2$")
    ax.scatter(x_in, x_in**2, s=40, color=C[0])
    ax.scatter(x_out, x_out**2, s=40, color=C[1], marker="s")
    ax.axhline(2.7, color=INK, lw=1.6, label="droite séparatrice $z = 2{,}7$")
    for s in (-1, 1):
        ax.axvline(s * np.sqrt(2.7), color=INK, lw=0.8, ls=":")
    ax.set_xlabel("$x$")
    ax.set_ylabel("$z = x^2$")
    ax.set_title("(b) Relevés sur $(x, x^2)$ : une droite suffit ;\nrevenue sur l'axe, elle donne deux seuils $\\pm 1{,}64$",
                 fontsize=10)
    ax.legend(loc="upper center", fontsize=8.5)
    fig.tight_layout()
    save(fig, "relevement.png")


def fig_rbf() -> None:
    d = np.linspace(0, 4, 300)
    fig, ax = plt.subplots(figsize=(6.4, 3.6))
    for i, g in enumerate((0.1, 1.0, 10.0)):
        ax.plot(d, np.exp(-g * d**2), color=C[i], lw=2, label=f"γ = {fr(g, 1)}")
    ax.set_xlabel("distance $\\Vert \\mathbf{x} - \\mathbf{z} \\Vert$")
    ax.set_ylabel("$K(\\mathbf{x}, \\mathbf{z}) = e^{-\\gamma \\Vert \\mathbf{x} - \\mathbf{z} \\Vert^2}$")
    ax.set_title("Noyau RBF : la ressemblance de deux points selon leur distance", fontsize=10)
    ax.legend(fontsize=9)
    fig.tight_layout()
    save(fig, "noyau_rbf.png")


# ---------------------------------------------------------------------------- decision trees
def diagonal_data(seed=1304, n=240):
    rng = np.random.default_rng(seed)
    X = rng.uniform(0, 10, (n, 2))
    y = (X[:, 1] > 0.8 * X[:, 0] + 1.0).astype(int)
    flip = rng.random(n) < 0.06               # a little label noise
    y[flip] = 1 - y[flip]
    return X, y


def fig_tree_regions() -> None:
    X, y = diagonal_data()
    xx, yy, G = grid_of(X, pad=0.2, n=250)
    fig, axes = plt.subplots(1, 4, figsize=(15.5, 4.2))
    for ax, depth in zip(axes, (1, 2, 4, None)):
        tree = mt.DecisionTreeClassifier(max_depth=depth).fit(X, y)
        pred = tree.predict(G).reshape(xx.shape)
        ax.contourf(xx, yy, pred, levels=[-0.5, 0.5, 1.5], cmap=light(C[:2]))
        ax.contour(xx, yy, pred, levels=[0.5], colors=[INK], linewidths=0.8)
        for c in range(2):
            ax.scatter(*X[y == c].T, s=10, color=C[c], edgecolor="white", linewidth=0.3)
        xs = np.linspace(0, 10, 2)
        ax.plot(xs, 0.8 * xs + 1.0, color=GREY, lw=1, ls="--")
        name = "sans limite" if depth is None else f"profondeur max {depth}"
        ax.set_title(f"{name} : {tree.get_n_leaves()} feuilles,\naccuracy d'entraînement {fr(tree.score(X, y), 2)}",
                     fontsize=9.5)
        ax.set_xlim(0, 10)
        ax.set_ylim(0, 10)
        ax.set_aspect("equal")
        ax.set_xticks([])
        ax.set_yticks([])
    fig.tight_layout()
    save(fig, "arbre_rectangles.png")


def fig_tree_plot() -> None:
    from sklearn.tree import DecisionTreeClassifier, plot_tree

    X, y = diagonal_data()
    tree = DecisionTreeClassifier(max_depth=2, random_state=0).fit(X, y)
    fig, ax = plt.subplots(figsize=(10.5, 4.6))
    plot_tree(tree, feature_names=["x1", "x2"], class_names=["classe 0", "classe 1"], filled=True,
              impurity=True, rounded=True, fontsize=9, ax=ax)
    save(fig, "arbre_schema.png")


def fig_impurities() -> None:
    p = np.linspace(0, 1, 401)
    q = 1 - p
    with np.errstate(divide="ignore", invalid="ignore"):
        h = -np.nan_to_num(p * np.log2(p)) - np.nan_to_num(q * np.log2(q))
    fig, ax = plt.subplots(figsize=(6.6, 3.8))
    ax.plot(p, h, color=C[0], lw=2, label="entropie (bits)")
    ax.plot(p, h / 2, color=C[0], lw=1.2, ls="--", label="entropie / 2")
    ax.plot(p, 1 - p**2 - q**2, color=C[1], lw=2, label="Gini $1 - p_1^2 - (1 - p_1)^2$")
    ax.plot(p, np.minimum(p, q), color=C[2], lw=2, label="taux d'erreur $\\min(p_1, 1 - p_1)$")
    ax.set_xlabel("$p_1$ : proportion de la classe 1 dans le nœud")
    ax.set_ylabel("impureté")
    ax.set_title("Trois mesures d'impureté d'un nœud à deux classes", fontsize=10)
    ax.legend(fontsize=8.5)
    fig.tight_layout()
    save(fig, "impuretes.png")


# ---------------------------------------------------------------------------- naive Bayes in 1D
def fig_nb_1d() -> None:
    rng = np.random.default_rng(1305)
    x0 = rng.normal(0.0, 1.0, 150)
    x1 = rng.normal(1.5, 2.6, 100)
    X = np.concatenate([x0, x1]).reshape(-1, 1)
    y = np.repeat([0, 1], [150, 100])
    model = nb.GaussianNB().fit(X, y)
    xs = np.linspace(-8, 9, 600)
    post = model.predict_proba(xs.reshape(-1, 1))[:, 1]
    dens = np.exp(nb.log_gaussian_pdf(xs[:, None], model.theta_[:, 0], model.var_[:, 0]))
    fig, axes = plt.subplots(2, 1, figsize=(8, 5.2), sharex=True, gridspec_kw={"height_ratios": [1.2, 1]})
    ax = axes[0]
    for c in range(2):
        ax.plot(xs, model.class_prior_[c] * dens[:, c], color=C[c], lw=2,
                label=f"classe {c} : $P({c})\\,\\mathcal{{N}}(x;\\ \\mu_{c}, \\sigma_{c}^2)$, "
                      f"μ = {fr(model.theta_[c, 0], 2)}, σ = {fr(np.sqrt(model.var_[c, 0]), 2)}")
        ax.plot(X[y == c, 0], np.full((y == c).sum(), -0.008 - 0.012 * c), "|", color=C[c], ms=7, alpha=0.6)
    ax.set_ylabel("densité × prior")
    ax.legend(fontsize=8.5, loc="upper right")
    ax.set_title("Naïve Bayes gaussien à une feature : deux gaussiennes de variances différentes", fontsize=10)
    ax = axes[1]
    ax.plot(xs, post, color=C[1], lw=2)
    ax.axhline(0.5, color=GREY, lw=0.8, ls=":")
    cut = xs[np.flatnonzero(np.diff(np.sign(post - 0.5)))]
    for c in cut:
        ax.axvline(c, color=INK, lw=0.9, ls="--")
    ax.set_ylabel("$P(\\text{classe } 1 \\mid x)$")
    ax.set_xlabel("$x$")
    ax.set_title(f"Posterior : la classe 1 l'emporte des deux côtés, avant {fr(cut[0], 2)} et après {fr(cut[1], 2)}",
                 fontsize=10)
    fig.tight_layout()
    save(fig, "nb_posterieur.png")


# ---------------------------------------------------------------------------- logistic regression
def fig_sigmoid() -> None:
    z = np.linspace(-7, 7, 400)
    s = 1 / (1 + np.exp(-z))
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 3.8))
    ax = axes[0]
    ax.plot(z, s, color=C[0], lw=2, label="$\\sigma(z) = 1 / (1 + e^{-z})$")
    ax.plot(z, s * (1 - s), color=C[1], lw=1.6, ls="--", label="$\\sigma'(z) = \\sigma(z)\\,(1 - \\sigma(z))$")
    ax.axhline(0.5, color=GREY, lw=0.8, ls=":")
    ax.axvline(0, color=GREY, lw=0.8, ls=":")
    ax.set_xlabel("score $z = \\mathbf{w} \\cdot \\mathbf{x} + b$")
    ax.set_title("(a) La sigmoïde transforme un score en probabilité", fontsize=10)
    ax.legend(fontsize=8.5, loc="upper left")
    ax = axes[1]
    p = np.linspace(0.005, 0.995, 400)
    ax.plot(p, -np.log(p), color=C[0], lw=2, label="label 1 : $-\\ln \\hat p$")
    ax.plot(p, -np.log(1 - p), color=C[1], lw=2, label="label 0 : $-\\ln(1 - \\hat p)$")
    ax.set_xlabel("probabilité prédite $\\hat p$ de la classe 1")
    ax.set_ylabel("log-loss d'un exemple (nats)")
    ax.set_ylim(0, 5.5)
    ax.set_title("(b) La log-loss punit fort une erreur sûre d'elle", fontsize=10)
    ax.legend(fontsize=8.5, loc="upper center")
    fig.tight_layout()
    save(fig, "sigmoide_logloss.png")


# ---------------------------------------------------------------------------- V4: the map of the chapter
def map_blobs(seed=1309, n=70):
    """Three classes of unequal spreads (so that naive Bayes draws visibly curved boundaries)."""
    rng = np.random.default_rng(seed)
    centres = np.array([[0.0, 0.0], [2.4, 0.4], [1.0, 2.4]])
    spreads = [0.55, 1.15, 0.8]
    X = np.vstack([rng.normal(c, s, (n, 2)) for c, s in zip(centres, spreads)])
    y = np.repeat(np.arange(3), n)
    return X, y


def map_models():
    """Five classifiers of the chapter, in the order of the sheet (fitted on the three blobs of knn_k.png)."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.naive_bayes import GaussianNB
    from sklearn.neighbors import KNeighborsClassifier
    from sklearn.svm import SVC
    from sklearn.tree import DecisionTreeClassifier

    return [("régression logistique", LogisticRegression()),
            ("kNN, k = 15", KNeighborsClassifier(n_neighbors=15)),
            ("SVM, noyau RBF", SVC(gamma=1.0)),
            ("arbre, profondeur 4", DecisionTreeClassifier(max_depth=4, random_state=0)),
            ("Naïve Bayes gaussien", GaussianNB())]


def _regions(ax, model, X, y, xx, yy, G, title=None):
    pred = model.fit(X, y).predict(G).reshape(xx.shape)
    ax.contourf(xx, yy, pred, levels=[-0.5, 0.5, 1.5, 2.5], cmap=light(C[:3]))
    ax.contour(xx, yy, pred, levels=[0.5, 1.5], colors=[INK], linewidths=0.7)
    for c, marker in zip(range(3), "os^"):
        ax.scatter(*X[y == c].T, s=10, color=C[c], marker=marker, edgecolor="white", linewidth=0.3)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_aspect("equal")
    if title:
        ax.set_title(title, fontsize=10)


def fig_map() -> None:
    """The « carte du chapitre »: the same data, five classifiers, five kinds of boundaries."""
    X, y = map_blobs()
    xx, yy, G = grid_of(X, n=200)
    fig, axes = plt.subplots(2, 3, figsize=(10.5, 7.0))
    ax = axes[0, 0]
    for c, marker in zip(range(3), "os^"):
        ax.scatter(*X[y == c].T, s=12, color=C[c], marker=marker, edgecolor="white", linewidth=0.3,
                   label=f"classe {c}")
    ax.set_xlim(xx.min(), xx.max())
    ax.set_ylim(yy.min(), yy.max())
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_aspect("equal")
    ax.set_title("les données : trois classes d'étalements différents", fontsize=10)
    ax.legend(loc="lower right", fontsize=8)
    for ax, (name, model) in zip(axes.ravel()[1:], map_models()):
        _regions(ax, model, X, y, xx, yy, G)
        ax.set_title(f"{name}\naccuracy d'entraînement {fr(model.score(X, y), 2)}", fontsize=10)
    fig.tight_layout()
    save(fig, "carte_classifieurs.png")


def fig_anki_boundaries() -> None:
    """Flashcard image: the five boundaries of the map, numbered in a shuffled order, without names."""
    X, y = map_blobs()
    xx, yy, G = grid_of(X, n=160)
    models = map_models()
    order = [3, 0, 4, 1, 2]          # panel 1 = tree, 2 = logistic, 3 = naive Bayes, 4 = kNN, 5 = SVM
    fig, axes = plt.subplots(1, 5, figsize=(10.5, 2.6))
    for k, (ax, i) in enumerate(zip(axes, order), start=1):
        _regions(ax, models[i][1], X, y, xx, yy, G, title=f"panneau {k}")
    fig.tight_layout()
    save(fig, "anki_frontieres.png")


def fig_anki_margin() -> None:
    """Flashcard image: a soft-margin SVM, circled points and dashed band, no legend and no title."""
    from sklearn.svm import SVC

    rng = np.random.default_rng(1306)
    X = np.vstack([rng.normal([0, 0], 0.9, (30, 2)), rng.normal([2.6, 2.0], 0.9, (30, 2))])
    y = np.repeat([0, 1], 30)
    svm = SVC(kernel="linear", C=0.5).fit(X, y)
    xx, yy, G = grid_of(X, pad=0.8, n=200)
    f = svm.decision_function(G).reshape(xx.shape)
    fig, ax = plt.subplots(figsize=(4.6, 4.0))
    ax.contourf(xx, yy, (f > 0).astype(int), levels=[-0.5, 0.5, 1.5], cmap=light(C[:2]))
    ax.contour(xx, yy, f, levels=[-1, 0, 1], colors=[INK], linestyles=["--", "-", "--"], linewidths=[1, 1.6, 1])
    for c, marker in zip(range(2), "os"):
        ax.scatter(*X[y == c].T, s=18, color=C[c], marker=marker, edgecolor="white", linewidth=0.3)
    ax.scatter(*svm.support_vectors_.T, s=110, facecolor="none", edgecolor=INK, linewidth=1.1)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_aspect("equal")
    fig.tight_layout()
    save(fig, "anki_marge.png")


# ---------------------------------------------------------------------------- V4: animations
def _segments(node, box, depth, max_depth, out):
    """The split segments of a mylearn tree inside box = (x0, x1, y0, y1), down to max_depth."""
    if node.left is None or depth >= max_depth:
        return
    x0, x1, y0, y1 = box
    s = node.threshold
    if node.feature == 0:
        out.append(((s, s), (y0, y1), depth))
        _segments(node.left, (x0, s, y0, y1), depth + 1, max_depth, out)
        _segments(node.right, (s, x1, y0, y1), depth + 1, max_depth, out)
    else:
        out.append(((x0, x1), (s, s), depth))
        _segments(node.left, (x0, x1, y0, s), depth + 1, max_depth, out)
        _segments(node.right, (x0, x1, s, y1), depth + 1, max_depth, out)


def _leaf_boxes(node, box, depth, max_depth, out):
    """The rectangles (box, class proportions) of the tree cut at max_depth."""
    if node.left is None or depth >= max_depth:
        out.append((box, np.asarray(node.value, dtype=float)))
        return
    x0, x1, y0, y1 = box
    s = node.threshold
    if node.feature == 0:
        _leaf_boxes(node.left, (x0, s, y0, y1), depth + 1, max_depth, out)
        _leaf_boxes(node.right, (s, x1, y0, y1), depth + 1, max_depth, out)
    else:
        _leaf_boxes(node.left, (x0, x1, y0, s), depth + 1, max_depth, out)
        _leaf_boxes(node.right, (x0, x1, s, y1), depth + 1, max_depth, out)


def anim_tree_grows() -> None:
    """GIF « l'arbre pousse » (A3-06): candidate cuts at the root, the best one, one level per frame, then the
    unlimited tree that isolates the noisy points while the validation accuracy drops."""
    from matplotlib.colors import to_rgb

    from wb import anim

    X, y = diagonal_data()
    rng = np.random.default_rng(1307)                      # validation points: the same process, other draws
    Xv = rng.uniform(0, 10, (1000, 2))
    yv = (Xv[:, 1] > 0.8 * Xv[:, 0] + 1.0).astype(int)
    flip = rng.random(1000) < 0.06
    yv[flip] = 1 - yv[flip]
    full = mt.DecisionTreeClassifier().fit(X, y)
    depth_max = full.get_depth()
    depths = [1, 2, 3, 4, 5, 6, 8, depth_max]
    curve = {}
    for d in range(1, depth_max + 1):
        tree = mt.DecisionTreeClassifier(max_depth=d).fit(X, y)
        curve[d] = (tree.score(X, y), tree.score(Xv, yv), tree.get_n_leaves())

    def best_cut(idx):
        """(feature, threshold, gain) of the best Gini split of the samples idx (mylearn reference)."""
        return mt.best_split(X[idx], y[idx], criterion="gini")

    root_cut = best_cut(np.arange(len(y)))
    xs1 = np.unique(X[:, 0])
    xs2 = np.unique(X[:, 1])
    cand1 = ((xs1[:-1] + xs1[1:]) / 2)[::6]
    cand2 = ((xs2[:-1] + xs2[1:]) / 2)[::6]
    left_idx = np.flatnonzero(X[:, root_cut[0]] <= root_cut[1])
    right_idx = np.flatnonzero(X[:, root_cut[0]] > root_cut[1])
    child_cuts = [best_cut(left_idx), best_cut(right_idx)]
    # frames: 0 root candidates, 1 depth 1, 2 the best cuts of the two children, 3.. depths 2, 3, 4, 5, 6, 8, max
    frames = [("candidates", 0), ("depth", 1), ("children", 1)] + [("depth", d) for d in depths[1:]]
    pale = [tuple(0.75 + 0.25 * c for c in to_rgb(col)) for col in C[:2]]

    def setup(fig):
        gs = fig.add_gridspec(1, 2, width_ratios=[1.0, 1.05])
        return fig.add_subplot(gs[0]), fig.add_subplot(gs[1])

    def draw(axes, t):
        ax, bx = axes
        kind, d = frames[t]
        boxes = []
        _leaf_boxes(full.root_, (0, 10, 0, 10), 0, d, boxes)
        for (x0, x1, y0, y1), value in boxes:
            c = int(np.argmax(value))
            purity = float(value.max())
            colour = tuple(1 - (1 - p) * (0.35 + 0.65 * (purity - 0.5) / 0.5) for p in pale[c])
            ax.add_patch(plt.Rectangle((x0, y0), x1 - x0, y1 - y0, facecolor=colour, edgecolor="none"))
        segs = []
        _segments(full.root_, (0, 10, 0, 10), 0, d, segs)
        for sx, sy, _ in segs:
            ax.plot(sx, sy, color=INK, lw=0.9)
        if kind == "candidates":
            for s in cand1:
                ax.plot([s, s], [0, 10], color=GREY, lw=0.5, alpha=0.6)
            for s in cand2:
                ax.plot([0, 10], [s, s], color=GREY, lw=0.5, alpha=0.6)
        if kind in ("candidates", "children"):
            cuts = [(root_cut, (0, 10, 0, 10))] if kind == "candidates" else list(zip(child_cuts, [
                (0, root_cut[1], 0, 10) if root_cut[0] == 0 else (0, 10, 0, root_cut[1]),
                (root_cut[1], 10, 0, 10) if root_cut[0] == 0 else (0, 10, root_cut[1], 10)]))
            for (feature, s, gain), (x0, x1, y0, y1) in cuts:
                if feature == 0:
                    ax.plot([s, s], [y0, y1], color=INK, lw=2.8, ls="--")
                    ax.text(s + 0.15, y0 + 0.4, f"gain {fr(gain, 3)}", color=INK, fontsize=8.5,
                            fontweight="bold", family="monospace",
                            bbox=dict(facecolor="white", edgecolor="none", pad=1), zorder=4)
                else:
                    ax.plot([x0, x1], [s, s], color=INK, lw=2.8, ls="--")
                    ax.text(x0 + 0.2, s + 0.25, f"gain {fr(gain, 3)}", color=INK, fontsize=8.5,
                            fontweight="bold", family="monospace",
                            bbox=dict(facecolor="white", edgecolor="none", pad=1), zorder=4)
        for c, marker in zip(range(2), "os"):
            ax.scatter(*X[y == c].T, s=9, color=C[c], marker=marker, edgecolor="white", linewidth=0.3, zorder=3)
        ax.plot([0, 10], [1, 9], color=wbplot.TEXT_MUTED, lw=0.8, ls="--")
        ax.set_xlim(0, 10)
        ax.set_ylim(0, 10)
        ax.set_aspect("equal")
        ax.set_xticks([])
        ax.set_yticks([])
        if kind == "candidates":
            caption = "racine : les coupes candidates (gris) ; la meilleure (tiretée) a le plus grand gain de Gini"
        elif kind == "children":
            caption = "chaque enfant cherche à son tour sa meilleure coupe, sur ses seuls points"
        elif d == depth_max:
            caption = f"sans limite (profondeur {d}, {curve[d][2]} feuilles) : des rectangles fins autour des points bruités"
        else:
            caption = f"profondeur {d} : {curve[d][2]} feuilles, l'escalier s'affine"
        ax.figure.suptitle(caption, fontsize=10, x=0.01, ha="left", fontweight="bold")
        # right: the training and validation accuracies, revealed level by level
        shown = [k for k in range(1, depth_max + 1) if k <= d] if kind != "candidates" else []
        all_d = list(range(1, depth_max + 1))
        bx.plot(all_d, [curve[k][0] for k in all_d], color=C[0], lw=0.6, alpha=0.0)   # fixed limits only
        if shown:
            bx.plot(shown, [curve[k][0] for k in shown], "o-", color=C[0], ms=4, label="entraînement")
            bx.plot(shown, [curve[k][1] for k in shown], "s-", color=C[2], ms=4, label="validation")
            bx.legend(loc="lower right", fontsize=8.5)
        bx.set_xlim(0.5, depth_max + 0.5)
        bx.set_ylim(0.72, 1.01)
        bx.set_xlabel("profondeur maximale")
        bx.set_ylabel("accuracy")
        bx.yaxis.set_major_formatter(FuncFormatter(lambda v, _p: fr(v, 2)))
        if shown:
            tr, va, _ = curve[d]
            colour = wbplot.BAD if d == depth_max else INK
            bx.set_title(f"train {fr(tr, 2)} · validation {fr(va, 2)}", fontsize=9.5, color=colour,
                         family="monospace")
        else:
            bx.set_title("accuracy selon la profondeur", fontsize=9.5)

    anim.gif(OUT / "anim_arbre_pousse.gif", draw, frames=len(frames), fps=1.6, hold_last=1.5, size=(720, 350),
             setup=setup)
    best = max(curve, key=lambda k: curve[k][1])
    print(f"    root cut {root_cut}, depth max {depth_max}, best validation depth {best} {curve[best]}, "
          f"unlimited {curve[depth_max]}")


def anim_lifting() -> None:
    """GIF of the lifting (A3-47): a disc inside a ring, seen from above; the points rise on z = x² + y² while the
    camera tilts, a horizontal plane separates them, then the camera comes back above: the plane cuts a circle."""
    from wb import anim

    rng = np.random.default_rng(1308)
    inner = rng.normal(0, 0.45, (60, 2))
    angle = rng.uniform(0, 2 * np.pi, 70)
    radius = rng.normal(1.7, 0.18, 70)
    ring = np.column_stack([radius * np.cos(angle), radius * np.sin(angle)])
    level = 1.1                      # the plane z = 1.1 cuts the paraboloid along a circle of radius 1.05
    n_lift, n_plane, n_back = 9, 3, 5
    frames = 2 + n_lift + n_plane + n_back

    def setup(fig):
        return fig.add_subplot(111, projection="3d")

    def draw(ax, t):
        if t < 2:
            s, elev, plane, circle = 0.0, 89.0, False, False
        elif t < 2 + n_lift:
            u = (t - 1) / n_lift
            s, elev, plane, circle = u, 89.0 - 64.0 * u, False, False
        elif t < 2 + n_lift + n_plane:
            s, elev, plane, circle = 1.0, 25.0, True, False
        else:
            u = (t - (2 + n_lift + n_plane) + 1) / n_back
            s, elev, plane, circle = 1.0, 25.0 + 64.0 * u, True, True
        ax.view_init(elev=elev, azim=-60)
        for pts, colour, marker, label in [(inner, C[0], "o", "classe 0 (le disque)"),
                                           (ring, C[1], "s", "classe 1 (l'anneau)")]:
            z = s * (pts ** 2).sum(axis=1)
            ax.scatter(pts[:, 0], pts[:, 1], z, color=colour, marker=marker, s=14, depthshade=False, label=label)
        if plane:
            g = np.linspace(-2.3, 2.3, 2)
            gx, gy = np.meshgrid(g, g)
            ax.plot_surface(gx, gy, np.full_like(gx, level), color=C[3], alpha=0.25, linewidth=0)
        if circle:
            a = np.linspace(0, 2 * np.pi, 120)
            r = np.sqrt(level)
            ax.plot(r * np.cos(a), r * np.sin(a), np.full_like(a, level), color=INK, lw=2)
        ax.set_xlim(-2.3, 2.3)
        ax.set_ylim(-2.3, 2.3)
        ax.set_zlim(0, 4.2)
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_zticks([])
        ax.set_xlabel("$x_1$", labelpad=-12)
        ax.set_ylabel("$x_2$", labelpad=-12)
        ax.set_zlabel("$z = x_1^2 + x_2^2$", labelpad=-10)
        if t < 2:
            caption = "vu d'en haut : aucune droite ne sépare le disque de l'anneau"
        elif not plane:
            caption = "on ajoute z = x₁² + x₂² : l'anneau monte, le disque reste en bas"
        elif not circle:
            caption = "en 3D, un plan horizontal les sépare"
        else:
            caption = "revenu au-dessus : le plan coupe le bol selon un cercle, la frontière courbe"
        ax.set_title(caption, fontsize=10)
        ax.legend(loc="upper left", fontsize=8)

    anim.gif(OUT / "anim_relevement.gif", draw, frames=frames, fps=3.5, hold_last=2.0, size=(640, 420),
             setup=setup)


def main() -> int:
    wbplot.set_style()
    print(f"Figures of chapter 13 -> {OUT.relative_to(ROOT)}")
    fig_map()
    fig_anki_boundaries()
    fig_anki_margin()
    anim_tree_grows()
    anim_lifting()
    fig_knn()
    fig_svm()
    fig_lift()
    fig_rbf()
    fig_tree_regions()
    fig_tree_plot()
    fig_impurities()
    fig_nb_1d()
    fig_sigmoid()
    return 0


if __name__ == "__main__":
    sys.exit(main())
