#!/usr/bin/env python
"""Draw the figures and the animation of the course sheet of chapter 1 (used by Claude).

    python tools/chapters/figures_ch01.py

Writes into chapitres/ch01_introduction/figures/: the fixed PNG figures, the animation
``anim_predire_corriger.gif`` (+ its PNG twin, written by ``wb.anim``) and the two Anki pictures
``anki_*.png`` of the flashcards (AMÉLIORATIONS §2.8). Every figure is computed from the workbook's data or
from synthetic data (never copied from the book), in the workbook style, and deterministic: running the
script twice writes the same bytes (docs/VISUELS.md §2). None of them uses the numbers or the cases of an
exercise of the chapter (the training line of 1.16 is y ≈ 2x + 1 on 50 points; the animation uses another line).
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from wb import anim, datasets, synth  # noqa: E402
from wb import figures as wbf  # noqa: E402
from wb import plot as wbplot  # noqa: E402

OUT = ROOT / "chapitres" / "ch01_introduction" / "figures"
C = wbplot.CATEGORICAL
ROLE = wbplot.ROLE
INK, MUTED, BAD, GOOD = wbplot.TEXT, wbplot.TEXT_MUTED, wbplot.BAD, wbplot.GOOD
fr = wbf.fr
save = wbf.saver(OUT)


# ----------------------------------------------------------------------------------------------- fixed figures
def fig_penguins() -> None:
    """Classification: two features of the training penguins of the notebook, coloured by species (the label)."""
    complete = datasets.load_penguins(dropna=True)
    order = np.random.default_rng(42).permutation(len(complete))   # the same split as the notebook (part B)
    df = complete.iloc[order[100:]]                                 # training set only: the test set stays unseen
    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    for color, species in zip(C, ["Adelie", "Chinstrap", "Gentoo"]):
        part = df[df["species"] == species]
        ax.scatter(part["flipper_length_mm"], part["bill_length_mm"], s=16, color=color, alpha=0.85,
                   label=species)
    ax.set_xlabel("longueur de la nageoire (mm) : une feature")
    ax.set_ylabel("longueur du bec (mm) : une autre feature")
    ax.set_title("un point = un échantillon (un manchot) ; la couleur = le label (l'espèce)", fontsize=10.5)
    ax.legend(title="espèce", fontsize=9)
    save(fig, "manchots_features_label.png")


def fig_line_or_curve() -> None:
    """Regression: a straight line and a more flexible curve through the same noisy points."""
    x, y, _ = synth.make_polynomial(n=25, coefs=(1.0, 0.8, 0.0, -1.2), noise=0.12, x_range=(-1.2, 1.2), seed=3)
    grid = np.linspace(-1.25, 1.25, 200)
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6), sharey=True)
    for ax, degree, title in [(axes[0], 1, "une droite : 2 paramètres"),
                              (axes[1], 3, "une courbe : 4 paramètres")]:
        coefs = np.polyfit(x, y, degree)
        ax.scatter(x, y, s=18, color=C[0], zorder=3, label="mesures")
        ax.plot(grid, np.polyval(coefs, grid), color=C[1], lw=2.2, label="modèle")
        ax.set_title(title, fontsize=10.5)
        ax.set_xlabel("x (entrée)")
        ax.legend(fontsize=9, loc="lower right")
    axes[0].set_ylabel("y (valeur à prédire)")
    fig.suptitle("Régression : prédire une quantité à partir d'une entrée", fontsize=11.5)
    fig.tight_layout()
    save(fig, "regression_droite_courbe.png")


def fig_clustering() -> None:
    """Clustering: points without labels, then the groups found by an algorithm."""
    from sklearn.cluster import KMeans

    X, _ = synth.make_blobs(n=240, centers=3, std=0.9, seed=4)
    groups = KMeans(n_clusters=3, n_init=10, random_state=0).fit_predict(X)
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8), sharex=True, sharey=True)
    axes[0].scatter(X[:, 0], X[:, 1], s=14, color="0.45")
    axes[0].set_title("ce que reçoit l'algorithme : des points, sans labels", fontsize=10.5)
    for k in range(3):
        axes[1].scatter(X[groups == k, 0], X[groups == k, 1], s=14, color=C[k], label=f"groupe {k}")
    axes[1].set_title("ce qu'il renvoie : 3 groupes (sans noms)", fontsize=10.5)
    axes[1].legend(fontsize=9)
    for ax in axes:
        ax.set_xlabel("feature 1")
    axes[0].set_ylabel("feature 2")
    fig.tight_layout()
    save(fig, "clustering.png")


def fig_mnist() -> None:
    """Two handwritten examples of each digit."""
    X, y = datasets.load_mnist("train")
    picks = np.concatenate([np.flatnonzero(y == d)[:2] for d in range(10)])
    order = np.concatenate([picks[0::2], picks[1::2]])
    fig, axes = plt.subplots(2, 10, figsize=(10, 2.4))
    for ax, i in zip(axes.ravel(), order):
        ax.imshow(X[i], cmap="gray_r", vmin=0, vmax=255)
        ax.set_title(str(y[i]), fontsize=9)
        ax.axis("off")
    fig.suptitle("MNIST : des chiffres écrits à la main, 28 × 28 pixels, et leur label", fontsize=11)
    fig.tight_layout()
    save(fig, "mnist_exemples.png")


def fig_road() -> None:
    """Dimensionality reduction: cars on a winding one-lane road, 2 numbers -> 1 number."""
    t = np.linspace(0, 1, 400)
    road_x, road_y = 10 * t, 1.6 * np.sin(2.2 * np.pi * t) + 2 * t
    arc = np.concatenate([[0], np.cumsum(np.hypot(np.diff(road_x), np.diff(road_y)))])
    cars = [40, 120, 210, 300, 370]
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.4), gridspec_kw={"width_ratios": [1.3, 1]})
    axes[0].plot(road_x, road_y, color="0.7", lw=7, solid_capstyle="round")
    for k, i in enumerate(cars):
        axes[0].plot(road_x[i], road_y[i], "o", ms=9, color=C[k % len(C)])
        axes[0].annotate(f"({road_x[i]:.1f} ; {road_y[i]:.1f})".replace(".", ","), (road_x[i], road_y[i]),
                         textcoords="offset points", xytext=(0, 11), ha="center", fontsize=8)
    axes[0].set_title("sur la carte : 2 nombres par voiture (x, y)", fontsize=10.5)
    axes[0].set_xlabel("x (km)")
    axes[0].set_ylabel("y (km)")
    axes[0].set_ylim(-2.2, 4.6)
    axes[1].hlines(0, 0, arc[-1], color="0.7", lw=7)
    for k, i in enumerate(cars):
        axes[1].plot(arc[i], 0, "o", ms=9, color=C[k % len(C)])
        axes[1].annotate(f"{arc[i]:.1f}".replace(".", ","), (arc[i], 0), textcoords="offset points",
                         xytext=(0, 11), ha="center", fontsize=8)
    axes[1].set_title("le long de la route : 1 seul nombre (km parcourus)", fontsize=10.5)
    axes[1].set_xlabel("distance depuis le début de la route (km)")
    axes[1].set_ylim(-1, 1)
    axes[1].yaxis.set_visible(False)
    for side in ("left", "right", "top"):
        axes[1].spines[side].set_visible(False)
    fig.tight_layout()
    save(fig, "reduction_dimension.png")


# ---------------------------------------------------------------------------------- the three sets (A1-29)
def _box(ax, xy, w, h, text, color, *, fontsize=10.5, bold=True):
    x, y = xy
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.06", linewidth=1.8,
                                edgecolor=color, facecolor="white"))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fontsize, color=INK,
            fontweight="bold" if bold else "normal", linespacing=1.4)


def _arrow(ax, start, end, text, color, *, style="-|>", lw=1.8, dy=0.05, ha="center", ls="-"):
    ax.add_patch(FancyArrowPatch(start, end, arrowstyle=style, mutation_scale=16, lw=lw, color=color,
                                 linestyle=ls, shrinkA=2, shrinkB=2))
    mx, my = (start[0] + end[0]) / 2, (start[1] + end[1]) / 2
    ax.text(mx, my + dy, text, ha=ha, va="bottom", fontsize=9.5, color=color, fontweight="bold")


def fig_train_val_test() -> None:
    """The three sets and what each one may do: learn, tune, judge once; a red cross on « test → réglage »."""
    fig, ax = plt.subplots(figsize=(9.2, 4.4))
    ax.set_xlim(0, 10)
    ax.set_ylim(-0.45, 5.3)
    ax.axis("off")
    train, val, test = ROLE["data"], ROLE["target"], ROLE["highlight"]
    _box(ax, (0.2, 2.2), 1.8, 1.1, "données\nétiquetées", INK)
    _box(ax, (3.2, 3.9), 2.0, 0.95, "entraînement\n(≈ 60 à 80 %)", train)
    _box(ax, (3.2, 2.25), 2.0, 0.95, "validation\n(≈ 10 à 20 %)", val)
    _box(ax, (3.2, 0.6), 2.0, 0.95, "test\n(≈ 10 à 20 %)", test)
    _box(ax, (7.5, 2.9), 2.4, 1.0, "le modèle\n(paramètres\net réglages)", C[1], fontsize=10)
    _box(ax, (7.5, 0.6), 2.4, 0.95, "le score\nqu'on annonce", INK, bold=False)
    for y in (4.37, 2.72, 1.07):
        ax.add_patch(FancyArrowPatch((2.0, 2.75), (3.2, y), arrowstyle="-|>", mutation_scale=14, lw=1.4,
                                     color=MUTED, shrinkA=2, shrinkB=2))
    ax.text(2.55, 4.05, "découpés\nau hasard,\nune fois", ha="center", va="bottom", fontsize=8.5, color=MUTED)
    ax.add_patch(FancyArrowPatch((5.2, 4.37), (7.5, 3.65), arrowstyle="-|>", mutation_scale=16, lw=1.8,
                                 color=train, shrinkA=2, shrinkB=2))
    ax.text(6.4, 4.2, "apprend\n(les paramètres)", ha="center", va="bottom", fontsize=9.5, color=train,
            fontweight="bold")
    ax.add_patch(FancyArrowPatch((5.2, 2.72), (7.5, 3.15), arrowstyle="-|>", mutation_scale=16, lw=1.8,
                                 color=val, shrinkA=2, shrinkB=2))
    ax.text(5.95, 3.1, "règle\n(les hyperparamètres)", ha="center", va="bottom", fontsize=9.5, color=val,
            fontweight="bold")
    ax.add_patch(FancyArrowPatch((5.2, 1.07), (7.5, 1.07), arrowstyle="-|>", mutation_scale=16, lw=1.8,
                                 color=test, shrinkA=2, shrinkB=2))
    ax.text(6.4, 1.17, "juge, une seule fois", ha="center", va="bottom", fontsize=9.5, color=test,
            fontweight="bold")
    ax.add_patch(FancyArrowPatch((5.5, 1.55), (7.5, 2.95), arrowstyle="-|>", mutation_scale=14, lw=1.4,
                                 color=BAD, linestyle="--", shrinkA=2, shrinkB=2))
    ax.text(6.55, 2.2, "✗", ha="center", va="center", fontsize=24, color=BAD, fontweight="bold")
    ax.text(5.0, -0.05, "✗ le test ne sert jamais à régler le modèle : sinon son score ne mesure plus la "
            "généralisation", ha="center", va="top", fontsize=9, color=BAD)
    ax.set_title("Trois jeux, trois rôles : apprendre, régler, juger une fois", fontsize=11.5, fontweight="bold")
    save(fig, "train_val_test.png")


# ------------------------------------------------------------------------------------- the 2026 timeline (A1-28)
MILESTONES = [
    (2012, "AlexNet", "un réseau convolutif\ngagne ImageNet :\nle deep learning décolle"),
    (2014, "GAN", "deux réseaux\nqui s'affrontent\n(ch. 27)"),
    (2017, "Transformer", "l'attention remplace\nles réseaux récurrents\n(B3)"),
    (2018, "le livre", "convolutifs, récurrents,\nKeras : le point\nde départ du workbook"),
    (2020, "GPT-3", "175 milliards de\nparamètres ; apprendre\npar la consigne"),
    (2022, "diffusion, ChatGPT", "images par diffusion ;\nle LLM aligné arrive\nau grand public"),
    (2025, "modèles de fondation", "raisonnement par\nrenforcement, agents,\nmodèles multimodaux"),
]


def fig_frise_2026() -> None:
    """A timeline from AlexNet to the foundation models: one line per step (the text went to annexes/panorama.md)."""
    fig, ax = plt.subplots(figsize=(10.5, 3.9))
    ax.set_xlim(2010.6, 2027.2)
    ax.set_ylim(-2.3, 2.3)
    ax.axis("off")
    ax.hlines(0, 2011, 2026.8, color=MUTED, lw=2.2)
    ax.add_patch(FancyArrowPatch((2026.4, 0), (2027.1, 0), arrowstyle="-|>", mutation_scale=16, lw=2.2,
                                 color=MUTED))
    for k, (year, name, detail) in enumerate(MILESTONES):
        up = k % 2 == 0
        color = C[1] if name == "le livre" else C[0]
        ax.plot([year], [0], "o", ms=11, color=color, markeredgecolor="white", mew=1.5, zorder=3)
        ax.vlines(year, 0, 0.55 if up else -0.55, color=color, lw=1.2)
        ax.text(year, 0.62 if up else -0.62, f"{year} · {name}", ha="center", va="bottom" if up else "top",
                fontsize=10, fontweight="bold", color=color)
        ax.text(year, 1.02 if up else -1.02, detail, ha="center", va="bottom" if up else "top", fontsize=8.5,
                color=INK, linespacing=1.35)
    ax.set_title("De 2012 à 2026 : le deep learning change d'échelle, pas de principe", fontsize=11.5,
                 fontweight="bold", pad=6)
    ax.text(2027.1, -0.3, "2026", ha="right", va="top", fontsize=9, color=MUTED)
    save(fig, "frise_2012_2026.png")


# ---------------------------------------------------------------- the animation « prédire, comparer, corriger »
N_POINTS, ETA, EPOCHS = 24, 0.06, 20


def _toy_line():
    """A small cloud around y = 0,8 x + 0,5 (NOT the line of 1.16): x in [0, 4], seed fixed."""
    rng = np.random.default_rng(11)
    x = rng.uniform(0.2, 3.8, N_POINTS)                 # shown in this (shuffled) order: the line pivots visibly
    y = 0.8 * x + 0.5 + rng.normal(0, 0.35, N_POINTS)
    return x, y


def _trajectory(x, y):
    """Every (w, b) after each correction of the sample-by-sample rule, starting from the flat line w = b = 0."""
    w, b, states = 0.0, 0.0, [(0.0, 0.0)]
    for _ in range(EPOCHS):
        for xi, yi in zip(x, y):
            error = yi - (w * xi + b)
            w, b = w + ETA * error * xi, b + ETA * error
            states.append((w, b))
    return states


def anim_predire_corriger() -> anim.GifInfo:
    x, y = _toy_line()
    states = _trajectory(x, y)
    mse = lambda w, b: float(np.mean((w * x + b - y) ** 2))     # noqa: E731
    # frames: the first 8 corrections one by one (epoch 1), then the end of epochs 1, 2, 5 and 20
    frames = [("step", i) for i in range(8)] + [("epoch", e) for e in (1, 2, 5, 20)]
    grid = np.array([0.0, 4.0])

    def draw(ax, t):
        kind, i = frames[t]
        ax.set_xlim(0, 4)
        ax.set_ylim(-0.5, 4.5)
        ax.set_xlabel("x (la feature)")
        ax.set_ylabel("y (le label)")
        ax.scatter(x, y, s=22, color=ROLE["data"], zorder=3, label="échantillons")
        if kind == "step":
            w0, b0 = states[i]
            w1, b1 = states[i + 1]
            xi, yi, pred = x[i], y[i], w0 * x[i] + b0
            for j in range(max(0, i - 3), i):                        # the trail of the previous lines
                wj, bj = states[j]
                ax.plot(grid, wj * grid + bj, color=ROLE["fixed"], lw=1, alpha=0.25)
            ax.plot(grid, w0 * grid + b0, "--", color=ROLE["fixed"], lw=1.4, label="droite avant")
            ax.plot([xi, xi], [pred, yi], color=BAD, lw=2.6, zorder=4, label="erreur y − ŷ")
            ax.plot([xi], [pred], "s", color=BAD, ms=6, zorder=5)
            ax.plot([xi], [yi], "o", color=ROLE["data"], ms=11, markeredgecolor=INK, zorder=6)
            ax.plot(grid, w1 * grid + b1, color=ROLE["model"], lw=2.4, label="droite après la correction")
            status = (f"epoch 1 · échantillon {i + 1:2d}/{N_POINTS}\n"
                      f"prédit ŷ = {fr(pred, 2):>5}   vrai y = {fr(yi, 2):>5}\n"
                      f"erreur = {fr(yi - pred, 2):>5}  →  w = {fr(w1, 2)}, b = {fr(b1, 2)}")
            title = "① prédire   ② comparer   ③ corriger un peu"
        else:
            w, b = states[i * N_POINTS]
            for e in (1, 2, 5):
                if e < i:
                    we, be = states[e * N_POINTS]
                    ax.plot(grid, we * grid + be, color=ROLE["fixed"], lw=1, alpha=0.3)
            ax.plot(grid, w * grid + b, color=ROLE["model"], lw=2.6, label=f"droite après {i} epoch(s)")
            status = (f"epoch {i:2d} · {N_POINTS} corrections par epoch\n"
                      f"w = {fr(w, 2)}, b = {fr(b, 2)}\n"
                      f"loss (erreur quadratique moyenne) = {fr(mse(w, b), 3)}")
            title = "… répété sur tous les échantillons, epoch après epoch"
        ax.set_title(title, fontsize=11, fontweight="bold")
        ax.text(0.02, 0.97, status, transform=ax.transAxes, va="top", ha="left", fontsize=8.8,
                family="monospace", color=INK, bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="0.85"))
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=2, fontsize=8.5, frameon=False)

    return anim.gif(OUT / "anim_predire_corriger.gif", draw, frames=len(frames), fps=2, hold_last=2.0,
                    size=(640, 440))


# ------------------------------------------------------------------------------------------- Anki pictures
def _small_descent(x, y, eta, epochs=12):
    w, b = 0.0, 0.0
    losses = [float(np.mean((w * x + b - y) ** 2))]
    for _ in range(epochs):
        for xi, yi in zip(x, y):
            error = yi - (w * xi + b)
            w, b = w + eta * error * xi, b + eta * error
        losses.append(float(np.mean((w * x + b - y) ** 2)))
    return losses


def fig_anki_learning_rate() -> None:
    """Three loss curves A, B, C for three learning rates (the question of the card: which is which?)."""
    x, y = _toy_line()
    fig, ax = plt.subplots(figsize=(5.2, 3.3))
    for label, eta, color in (("A", 0.001, C[2]), ("B", 0.03, C[0]), ("C", 0.4, C[1])):
        losses = np.array(_small_descent(x, y, eta))
        ax.plot(range(len(losses)), losses, marker="o", ms=3.5, color=color, label=f"courbe {label}",
                clip_on=True)
    ax.set_yscale("log")
    ax.set_ylim(0.05, 3e3)
    ax.text(1.6, 1.5e3, "↑ la courbe C sort du cadre", fontsize=8.5, color=C[1], va="center")
    ax.set_xlabel("epoch")
    ax.set_ylabel("loss (échelle log)")
    ax.set_title("Trois entraînements, trois learning rates", fontsize=10.5)
    ax.legend(fontsize=9)
    save(fig, "anki_learning_rate.png")


def fig_anki_train_test() -> None:
    """Two bars: a perfect training score, a poor test score (the question: what happened?)."""
    fig, ax = plt.subplots(figsize=(4.6, 3.2))
    bars = ax.bar(["jeu d'entraînement", "jeu de test"], [100, 55], color=[ROLE["data"], ROLE["target"]],
                  width=0.55)
    for bar, value in zip(bars, (100, 55)):
        ax.text(bar.get_x() + bar.get_width() / 2, value + 2, f"{value} %", ha="center", va="bottom",
                fontsize=11, fontweight="bold")
    ax.set_ylim(0, 115)
    ax.set_ylabel("accuracy (%)")
    ax.set_title("Un modèle, deux scores", fontsize=10.5)
    save(fig, "anki_train_test.png")


def main() -> int:
    wbplot.set_style()
    print(f"Figures -> {OUT.relative_to(ROOT)}")
    fig_penguins()
    fig_line_or_curve()
    fig_clustering()
    fig_mnist()
    fig_road()
    fig_train_val_test()
    fig_frise_2026()
    fig_anki_learning_rate()
    fig_anki_train_test()
    print(" ", anim_predire_corriger())
    return 0


if __name__ == "__main__":
    sys.exit(main())
