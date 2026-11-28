#!/usr/bin/env python
"""Draw the figures of the course sheet of chapter 2 (used by Claude).

    python tools/chapters/figures_ch02.py

Writes small PNG files (and one animated GIF with its PNG twin) into chapitres/ch02_stats/figures/.
Every figure is computed from the workbook's data or from synthetic data (never copied from the book),
uses the workbook style, and is deterministic (fixed seeds, no timestamps). Session 80 (wave V2):
the chapter map ``carte_chapitre.png``, the dispersion question ``dispersion.png`` (A1-31), the bootstrap
animation ``anim_bootstrap.gif`` (A1-32), the high-dimension sketch ``grande_dimension.png`` (A1-35) and the
two flashcard images ``anki_*.png``; the helpers come from ``wb.figures`` (A0-47).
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
from wb import datasets  # noqa: E402
from wb import figures as wbf  # noqa: E402
from wb import plot as wbplot  # noqa: E402

OUT = ROOT / "chapitres" / "ch02_stats" / "figures"
C = wbplot.CATEGORICAL
INK, MUTED = wbplot.TEXT, wbplot.TEXT_MUTED
MEASURES = ["bill_length_mm", "bill_depth_mm", "flipper_length_mm", "body_mass_g"]
fr = wbf.fr
save = wbf.saver(OUT)


def fig_mean_median() -> None:
    """Central tendencies on two real distributions: a skewed one and a bimodal one."""
    df = datasets.load_penguins().dropna(subset=MEASURES)
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))
    for ax, column, unit, title in [
        (axes[0], "body_mass_g", "g", "masse : une bosse penchée à droite"),
        (axes[1], "flipper_length_mm", "mm", "nageoire : deux bosses"),
    ]:
        x = df[column].to_numpy()
        ax.hist(x, bins=24, color=C[0], alpha=0.55, edgecolor="white")
        mean, median = x.mean(), np.median(x)
        ax.axvline(mean, color=C[1], lw=2.2, label="moyenne")          # no values: exercise 2.13 computes them
        ax.axvline(median, color=C[2], lw=2.2, ls="--", label="médiane")
        ax.set_xlabel(f"{column} ({unit})")
        ax.set_ylabel("nombre de manchots")
        ax.set_title(title, fontsize=10.5)
        ax.legend(fontsize=9)
    fig.suptitle(f"{len(df)} manchots : la moyenne et la médiane ne racontent pas la même chose", fontsize=11)
    save(fig, "moyenne_mediane.png")


def fig_discrete_distribution() -> None:
    """From counts to a probability distribution, then to a wheel (islands of the penguins)."""
    counts = datasets.load_penguins()["island"].value_counts()
    names, values = counts.index.tolist(), counts.to_numpy()
    probs = values / values.sum()
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.6), gridspec_kw={"width_ratios": [1, 1, 0.85]})
    axes[0].bar(names, values, color=C[:3])
    for i, v in enumerate(values):
        axes[0].text(i, v + 3, str(v), ha="center", fontsize=9)
    axes[0].set_title(f"comptages : {values.sum()} manchots", fontsize=10.5)
    axes[0].set_ylabel("nombre de manchots")
    axes[1].bar(names, probs, color=C[:3])
    for i, v in enumerate(probs):
        axes[1].text(i, v + 0.01, fr(v, 3), ha="center", fontsize=9)
    axes[1].set_title("divisés par le total : la somme vaut 1", fontsize=10.5)
    axes[1].set_ylabel("probabilité")
    axes[2].pie(probs, labels=[f"{n}\n{fr(100 * p, 1)} %" for n, p in zip(names, probs)], colors=C[:3],
                startangle=90, counterclock=False, wedgeprops={"edgecolor": "white"}, textprops={"fontsize": 9})
    axes[2].set_title("la roue : chaque part suit sa probabilité", fontsize=10.5)
    fig.suptitle("« Je tire un manchot au hasard : de quelle île vient-il ? »", fontsize=11)
    save(fig, "distribution_discrete.png")


def normal_pdf(x, mu=0.0, sigma=1.0):
    return np.exp(-((x - mu) ** 2) / (2 * sigma ** 2)) / (sigma * np.sqrt(2 * np.pi))


def fig_normal() -> None:
    """The 68-95-99.7 rule, and a density whose values exceed 1 (area 1 all the same)."""
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 3.9), gridspec_kw={"width_ratios": [1.5, 1]})
    ax = axes[0]
    grid = np.linspace(-4, 4, 800)
    ax.plot(grid, normal_pdf(grid), color=wbplot.TEXT, lw=1.8)
    for k, alpha, share in [(3, 0.18, "99,7 %"), (2, 0.3, "95 %"), (1, 0.45, "68 %")]:
        band = (grid >= -k) & (grid <= k)
        ax.fill_between(grid[band], normal_pdf(grid[band]), color=C[0], alpha=alpha, lw=0)
    for k, y, share in [(1, 0.2, "68 %"), (2, 0.07, "95 %"), (3, 0.015, "99,7 %")]:
        ax.annotate("", xy=(-k, y), xytext=(k, y), arrowprops={"arrowstyle": "<->", "color": wbplot.TEXT_MUTED})
        ax.text(0, y + 0.012, share, ha="center", fontsize=9.5, color=wbplot.TEXT)
    ax.set_xticks(range(-3, 4))
    ax.set_xticklabels(["μ − 3σ", "μ − 2σ", "μ − σ", "μ", "μ + σ", "μ + 2σ", "μ + 3σ"])
    ax.set_ylabel("densité")
    ax.set_title("loi normale : part des tirages à moins de 1, 2 ou 3 écarts-types de la moyenne", fontsize=10)
    ax = axes[1]
    grid = np.linspace(-1, 1, 600)
    ax.plot(grid, normal_pdf(grid, 0, 0.2), color=C[1], lw=2, label="σ = 0,2 : densité jusqu'à ≈ 2")
    ax.plot(grid, normal_pdf(grid, 0, 0.5), color=C[0], lw=2, label="σ = 0,5 : densité ≤ 0,8")
    ax.fill_between(grid, normal_pdf(grid, 0, 0.2), color=C[1], alpha=0.15, lw=0)
    ax.axhline(1, color=wbplot.TEXT_MUTED, lw=1, ls=":")
    ax.set_title("une densité peut dépasser 1 ; c'est l'aire\nsous la courbe qui vaut 1", fontsize=10)
    ax.set_ylabel("densité")
    ax.legend(fontsize=8.5, loc="upper right")
    save(fig, "densite_normale.png")


def fig_bootstrap() -> None:
    """Bootstrap distribution of a mean and its 95 % percentile interval (synthetic commute times)."""
    rng = np.random.default_rng(7)
    population_mean = 25.0
    sample = rng.gamma(shape=4.0, scale=population_mean / 4.0, size=40)     # 40 skewed commute times (min)
    boot = np.array([sample[rng.integers(0, len(sample), len(sample))].mean() for _ in range(5000)])
    low, high = np.percentile(boot, [2.5, 97.5])
    fig, ax = plt.subplots(figsize=(8, 3.9))
    ax.hist(boot, bins=40, color=C[0], alpha=0.55, edgecolor="white")
    ax.axvspan(low, high, color=C[2], alpha=0.12, label=f"intervalle à 95 % : [{fr(low, 1)} ; {fr(high, 1)}]")
    ax.axvline(sample.mean(), color=C[1], lw=2.2, label=f"moyenne de l'échantillon : {fr(sample.mean(), 1)}")
    ax.axvline(population_mean, color=wbplot.TEXT, lw=1.6, ls=":", label=f"vraie moyenne (inconnue en vrai) : {fr(population_mean, 0)}")
    ax.set_xlabel("moyenne d'un rééchantillon (minutes)")
    ax.set_ylabel("nombre de rééchantillons")
    ax.set_title("40 temps de trajet, 5 000 rééchantillons de 40 tirés avec remise", fontsize=10.5)
    ax.legend(fontsize=8.5, loc="upper right")
    save(fig, "bootstrap.png")


def fig_correlations() -> None:
    """Clouds of points and their correlation; the last one depends on x but has r close to 0."""
    rng = np.random.default_rng(3)
    n = 200
    x = rng.normal(0, 1, n)
    clouds = []
    for target in (0.95, 0.6, 0.0, -0.6, -0.95):
        y = target * x + np.sqrt(1 - target ** 2) * rng.normal(0, 1, n)
        clouds.append((x, y))
    t = rng.uniform(-1.6, 1.6, n)
    clouds.append((t, t ** 2 + rng.normal(0, 0.12, n)))
    fig, axes = plt.subplots(1, 6, figsize=(14, 2.7))
    for i, (ax, (a, b)) in enumerate(zip(axes, clouds)):
        r = np.corrcoef(a, b)[0, 1]
        ax.scatter(a, b, s=6, color=C[1] if i == 5 else C[0], alpha=0.7)
        ax.set_title(f"r = {fr(r, 2)}", fontsize=10)
        ax.set_xticks([])
        ax.set_yticks([])
    axes[5].set_title(f"r = {fr(np.corrcoef(*clouds[5])[0, 1], 2)}, et pourtant\ny dépend de x", fontsize=9.5)
    save(fig, "correlations.png")


ANSCOMBE_X = [10, 8, 13, 9, 11, 14, 6, 4, 12, 7, 5]
ANSCOMBE = {
    "I": (ANSCOMBE_X, [8.04, 6.95, 7.58, 8.81, 8.33, 9.96, 7.24, 4.26, 10.84, 4.82, 5.68]),
    "II": (ANSCOMBE_X, [9.14, 8.14, 8.74, 8.77, 9.26, 8.10, 6.13, 3.10, 9.13, 7.26, 4.74]),
    "III": (ANSCOMBE_X, [7.46, 6.77, 12.74, 7.11, 7.81, 8.84, 6.08, 5.39, 8.15, 6.42, 5.73]),
    "IV": ([8, 8, 8, 8, 8, 8, 8, 19, 8, 8, 8], [6.58, 5.76, 7.71, 8.84, 8.47, 7.04, 5.25, 12.50, 5.56, 7.91, 6.89]),
}


def fig_anscombe() -> None:
    """Anscombe's quartet (1973): four datasets with the same summary statistics."""
    fig, axes = plt.subplots(1, 4, figsize=(13, 3.2), sharex=True, sharey=True)
    grid = np.array([2, 20])
    for ax, (name, (x, y)) in zip(axes, ANSCOMBE.items()):
        x, y = np.array(x, float), np.array(y, float)
        slope, intercept = np.polyfit(x, y, 1)
        ax.scatter(x, y, s=22, color=C[0], zorder=3)
        ax.plot(grid, intercept + slope * grid, color=C[1], lw=1.6)
        ax.set_title(f"{name} : r = {fr(np.corrcoef(x, y)[0, 1], 2)}", fontsize=10)
        ax.set_xlabel("x")
    axes[0].set_ylabel("y")
    fig.suptitle("Quartet d'Anscombe : mêmes moyennes, mêmes écarts-types, même corrélation, même droite", fontsize=11, y=1.06)
    save(fig, "anscombe.png")


def fig_image_point() -> None:
    """An MNIST image is a list of 784 numbers: one point in a space with 784 dimensions."""
    X, y = datasets.load_mnist("train", n=None)
    image = X[0].astype(float)
    fig, axes = plt.subplots(1, 2, figsize=(12, 2.9), gridspec_kw={"width_ratios": [1, 4.2]})
    axes[0].imshow(image, cmap="gray_r")
    axes[0].set_title(f"une image 28 × 28 (un {y[0]})", fontsize=10)
    axes[0].set_xticks([])
    axes[0].set_yticks([])
    for side in axes[0].spines.values():
        side.set_visible(False)
    axes[1].bar(np.arange(784), image.ravel(), width=1.0, color=C[0])
    axes[1].set_xlim(0, 784)
    axes[1].set_xlabel("numéro du pixel (ligne après ligne) : 784 coordonnées")
    axes[1].set_ylabel("intensité (0 à 255)")
    axes[1].set_title("la même image, vue comme un vecteur : un point de l'espace à 784 dimensions", fontsize=10)
    save(fig, "image_point.png")


# ----------------------------------------------------------------------------------------------- wave V2
def fig_carte() -> None:
    """The chapter map: four small panels, one per big idea (centre and spread, draw, uncertainty, link)."""
    df = datasets.load_penguins().dropna(subset=MEASURES)
    mass = df["body_mass_g"].to_numpy()
    rng = np.random.default_rng(5)
    fig, axes = plt.subplots(1, 4, figsize=(wbf.WIDTHS[2], 3.3), gridspec_kw={"width_ratios": [1.2, 0.9, 1.1, 1]})
    ax = axes[0]
    ax.hist(mass, bins=20, color=C[0], alpha=0.55, edgecolor="white")
    ax.axvline(mass.mean(), color=C[1], lw=2, label="moyenne")
    ax.axvline(np.median(mass), color=C[2], lw=2, ls="--", label="médiane")
    ax.set_title("1. résumer : un centre,\nune dispersion", fontsize=10)
    ax.set_xlabel("masse (g)")
    ax.set_yticks([])
    ax.legend(fontsize=8)
    ax = axes[1]
    probs = np.array([0.5, 0.35, 0.15])
    ax.pie(probs, labels=["A", "B", "C"], colors=C[:3], startangle=90, counterclock=False,
           wedgeprops={"edgecolor": "white"}, textprops={"fontsize": 9})
    ax.annotate("", xy=(0, 0.55), xytext=(0, 1.25), arrowprops={"arrowstyle": "-|>", "color": INK, "lw": 1.5})
    ax.set_title("2. tirer au hasard\n(une loi, une graine)", fontsize=10)
    ax = axes[2]
    sample = rng.gamma(4.0, 6.0, 40)
    boot = np.array([sample[rng.integers(0, 40, 40)].mean() for _ in range(2000)])
    low, high = np.percentile(boot, [2.5, 97.5])
    ax.hist(boot, bins=30, color=C[0], alpha=0.55, edgecolor="white")
    ax.axvspan(low, high, color=C[2], alpha=0.18)
    ax.axvline(sample.mean(), color=C[1], lw=2)
    ax.set_title("3. bootstrap : de combien\nune moyenne varie", fontsize=10)
    ax.set_xlabel("moyenne d'un rééchantillon")
    ax.set_yticks([])
    ax = axes[3]
    ax.scatter(df["flipper_length_mm"], mass, s=5, color=C[0], alpha=0.6)
    r = np.corrcoef(df["flipper_length_mm"], mass)[0, 1]
    ax.set_title(f"4. deux variables liées ?\nr = {fr(r, 2)}", fontsize=10)
    ax.set_xlabel("nageoire (mm)")
    ax.set_ylabel("masse (g)")
    fig.suptitle("Le chapitre en quatre images : résumer, tirer, mesurer l'incertitude, relier", fontsize=11,
                 y=1.08)
    fig.subplots_adjust(wspace=0.35)
    save(fig, "carte_chapitre.png")


DISPERSION_A = np.array([3900, 3950, 3975, 4000, 4000, 4025, 4050, 4100])    # eight masses, same mean 4 000 g
DISPERSION_B = np.array([3400, 3700, 3850, 3950, 4050, 4150, 4300, 4600])


def fig_dispersion() -> None:
    """Two lists of eight masses with the same mean, drawn as dots on one axis: which one is more spread out?"""
    fig, ax = plt.subplots(figsize=(wbf.WIDTHS[1], 2.4))
    for y, values, color, name in [(1, DISPERSION_A, C[0], "liste A"), (0, DISPERSION_B, C[1], "liste B")]:
        ax.scatter(values, np.full(8, y), s=70, color=color, zorder=3, edgecolor="white")
        ax.text(3330, y, name, ha="right", va="center", fontsize=10.5, color=color, fontweight="bold")
    ax.axvline(4000, color=MUTED, lw=1.5, ls="--")
    ax.text(4000, 1.45, "moyenne : 4 000 g pour les deux", ha="center", fontsize=9.5, color=MUTED)
    ax.set_xlim(3300, 4700)
    ax.set_ylim(-0.5, 1.7)
    ax.set_yticks([])
    ax.set_xlabel("masse (g)")
    ax.set_title("Huit manchots par liste : laquelle est la plus étalée, et de combien ?", fontsize=10.5)
    for side in ("left",):
        ax.spines[side].set_visible(False)
    save(fig, "dispersion.png")


def anim_bootstrap() -> anim.GifInfo:
    """20 commute times; a resample with replacement lights up (counts written), its mean falls into the
    histogram on the right; 200 resamples speed up; the 2.5-97.5 % interval appears at the end (A1-32)."""
    rng = np.random.default_rng(11)
    sample = np.round(rng.gamma(4.0, 25 / 4, 20), 1)                   # 20 commute times (minutes), skewed
    n = len(sample)
    draws = rng.integers(0, n, size=(200, n))                            # all the resamples, fixed once
    means = sample[draws].mean(axis=1)
    shown = [1, 2, 3, 4, 5, 6, 8, 10, 13, 17, 22, 30, 40, 55, 75, 100, 140, 200, 200]   # resamples done per frame
    low, high = np.percentile(means, [2.5, 97.5])
    bins = np.linspace(np.floor(means.min()) - 1, np.ceil(means.max()) + 1, 23)
    top = np.histogram(means, bins=bins)[0].max() + 7

    def setup(fig):
        axes = fig.subplots(1, 2, width_ratios=[1.25, 1])
        fig.suptitle("Bootstrap : rejouer l'échantillonnage à partir de l'échantillon", fontsize=11)
        return axes

    def draw(axes, t):
        a_left, a_right = axes
        k = shown[t]
        final = t == len(shown) - 1
        counts = np.bincount(draws[k - 1], minlength=n)
        a_left.set_xlim(0, 60)
        a_left.set_ylim(-0.9, 1.9)
        a_left.set_yticks([1, 0])
        a_left.set_yticklabels(["échantillon\n(20 valeurs)", f"rééchantillon\nn° {k}"], fontsize=9)
        a_left.set_xlabel("temps de trajet (minutes)")
        a_left.scatter(sample, np.ones(n), s=46, color=MUTED, zorder=3, edgecolor="white")
        taken = counts > 0
        a_left.scatter(sample[taken], np.zeros(taken.sum()), s=46 + 110 * (counts[taken] - 1), color=C[1],
                       zorder=4, edgecolor="white")
        for value, c in zip(sample[taken], counts[taken]):
            if c > 1:                                                    # the count, written inside the dot
                a_left.text(value, 0, str(c), ha="center", va="center", fontsize=7.5, color="white",
                            fontweight="bold", zorder=5)
        for value in sample[taken]:
            a_left.plot([value, value], [0.92, 0.1], color=C[1], lw=0.6, alpha=0.35)
        a_left.axvline(means[k - 1], color=C[1], lw=2, ymin=0.02, ymax=0.3)
        a_left.text(means[k - 1], -0.8, f"moyenne = {fr(means[k - 1], 1)}", ha="center", fontsize=9.5,
                    color=C[1], family="monospace")
        a_left.text(0.01, 0.99, f"{n - taken.sum()} valeurs jamais tirées", transform=a_left.transAxes,
                    va="top", fontsize=9, color=MUTED)
        a_left.set_title("tirer 20 fois AVEC remise parmi les 20", fontsize=10)
        a_right.set_xlim(bins[0], bins[-1])
        a_right.set_ylim(0, top)
        a_right.hist(means[:k], bins=bins, color=C[0], alpha=0.6, edgecolor="white")
        a_right.plot([means[k - 1]], [0.6], marker="v", color=C[1], ms=9, clip_on=False)
        a_right.set_xlabel("moyenne du rééchantillon (minutes)")
        a_right.set_ylabel("nombre de rééchantillons")
        a_right.set_title(f"{k} moyenne{'s' if k > 1 else ''} sur 200", fontsize=10)
        if final:
            a_right.axvspan(low, high, color=C[2], alpha=0.2)
            a_right.text((low + high) / 2, top * 0.95, f"95 % des moyennes :\nde {fr(low, 1)} à {fr(high, 1)} min",
                         ha="center", va="top", fontsize=9.5, color=C[2], fontweight="bold")
            a_right.set_title("200 moyennes : intervalle à 95 %", fontsize=9.5, color=C[2])

    return anim.gif(OUT / "anim_bootstrap.gif", draw, frames=len(shown), fps=3, hold_last=1.5,
                    size=(720, 330), setup=setup)


def fig_high_dimension() -> None:
    """One pixel = one axis, two = a plane, three = a cube; 784 = no drawing, but distances still make sense:
    two « 1 » are closer to each other than to an « 8 » (A1-35)."""
    X, y = datasets.load_mnist("train", n=None)
    X = X.astype(float) / 255
    i1, i2, i8 = 3, 23, 17                                  # two « 1 » and one « 8 » of the training set
    d11, d18 = np.linalg.norm(X[i1] - X[i2]), np.linalg.norm(X[i1] - X[i8])
    fig = plt.figure(figsize=(wbf.WIDTHS[2], 3.2))
    grid = fig.add_gridspec(1, 4, width_ratios=[1, 1, 1.1, 1.9])
    ax = fig.add_subplot(grid[0, 0])
    ax.axhline(0, color=INK, lw=1.2)
    ax.plot([0.7], [0], "o", color=C[1], ms=10)
    ax.set_xlim(-0.05, 1.05)
    ax.set_ylim(-0.6, 0.6)
    ax.set_yticks([])
    ax.set_xticks([0, 0.7, 1])
    ax.set_xticklabels(["0", "0,7", "1"])
    ax.set_xlabel("pixel 1")
    ax.set_title("1 pixel : un point\nsur une droite", fontsize=10)
    ax.grid(False)
    for side in ("left", "top", "right"):
        ax.spines[side].set_visible(False)
    ax = fig.add_subplot(grid[0, 1])
    ax.plot([0.7], [0.2], "o", color=C[1], ms=10)
    ax.plot([0.7, 0.7], [0, 0.2], ":", color=MUTED)
    ax.plot([0, 0.7], [0.2, 0.2], ":", color=MUTED)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_xlabel("pixel 1")
    ax.set_ylabel("pixel 2")
    ax.set_title("2 pixels : un point\ndans un plan", fontsize=10)
    ax = fig.add_subplot(grid[0, 2], projection="3d")
    ax.plot([0.7], [0.2], [0.9], "o", color=C[1], ms=10)
    ax.plot([0.7, 0.7], [0.2, 0.2], [0, 0.9], ":", color=MUTED)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_zlim(0, 1)
    ax.set_xlabel("pixel 1", labelpad=-6)
    ax.set_ylabel("pixel 2", labelpad=-6)
    ax.set_zlabel("pixel 3", labelpad=-6)
    ax.set_xticks([0, 1])
    ax.set_yticks([0, 1])
    ax.set_zticks([0, 1])
    ax.set_title("3 pixels : un point\ndans un cube", fontsize=10)
    sub = grid[0, 3].subgridspec(1, 3, wspace=0.15)
    for col, (index, label) in enumerate([(i1, "un « 1 »"), (i2, "un autre « 1 »"), (i8, "un « 8 »")]):
        ax = fig.add_subplot(sub[0, col])
        ax.imshow(X[index], cmap="gray_r")
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_title(label, fontsize=9.5)
        for side in ax.spines.values():
            side.set_visible(True)
            side.set_color(MUTED)
    fig.text(0.805, 0.16, f"784 pixels : on ne dessine plus, on calcule des distances\n"
             f"d(1, 1′) = {fr(d11, 1)}     d(1, 8) = {fr(d18, 1)}", ha="center", fontsize=9.5, color=INK)
    fig.subplots_adjust(bottom=0.3, wspace=0.45)
    save(fig, "grande_dimension.png")


def fig_anki() -> None:
    """The two flashcard images: a bell with one shaded band (which share?), a cloud (r positive, zero, negative?)."""
    fig, ax = plt.subplots(figsize=(5, 2.4))
    grid = np.linspace(-4, 4, 600)
    ax.plot(grid, normal_pdf(grid), color=INK, lw=1.8)
    band = (grid >= -2) & (grid <= 2)
    ax.fill_between(grid[band], normal_pdf(grid[band]), color=C[0], alpha=0.4, lw=0)
    ax.set_xticks(range(-3, 4))
    ax.set_xticklabels(["μ − 3σ", "μ − 2σ", "μ − σ", "μ", "μ + σ", "μ + 2σ", "μ + 3σ"], fontsize=8)
    ax.set_yticks([])
    ax.set_ylim(0, 0.45)
    save(fig, "anki_normale.png")
    rng = np.random.default_rng(21)
    t = rng.uniform(-1.6, 1.6, 150)
    fig, ax = plt.subplots(figsize=(4, 3))
    ax.scatter(t, t ** 2 + rng.normal(0, 0.12, 150), s=10, color=C[0], alpha=0.75)
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    ax.set_xticks([])
    ax.set_yticks([])
    save(fig, "anki_correlation.png")


def main() -> int:
    wbplot.set_style()
    print(f"Figures -> {OUT.relative_to(ROOT)}")
    fig_mean_median()
    fig_discrete_distribution()
    fig_normal()
    fig_bootstrap()
    fig_correlations()
    fig_anscombe()
    fig_image_point()
    fig_carte()
    fig_dispersion()
    fig_high_dimension()
    fig_anki()
    anim_bootstrap()
    return 0


if __name__ == "__main__":
    sys.exit(main())
