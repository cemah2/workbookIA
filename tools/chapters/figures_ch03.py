#!/usr/bin/env python
"""Draw the figures of the course sheet of chapter 3 (used by Claude).

    python tools/chapters/figures_ch03.py

Writes small PNG files (and one GIF) into chapitres/ch03_probabilites/figures/. Every figure is
computed from synthetic data or from the running examples of the sheet (never copied from the book,
never the numbers of an exercise) and uses the workbook style. Session 80 (V2): the chapter map
``carte_chapitre.png``, the natural-frequency tree ``arbre_10000.png`` (A1-37), ``f1_vs_moyenne.png``
(A1-39), the animation ``anim_seuil.gif`` (the threshold slides, the point glides on the ROC and PR
curves) and the two flashcard images ``anki_*.png``; helpers from ``wb.figures`` and ``wb.anim``.
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.patches import Ellipse, Rectangle  # noqa: E402
from matplotlib.ticker import FuncFormatter  # noqa: E402
from scipy.stats import norm  # noqa: E402
from sklearn import metrics as skm  # noqa: E402
from sklearn.calibration import calibration_curve  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from wb import anim  # noqa: E402
from wb import figures as wbf  # noqa: E402
from wb import plot as wbplot  # noqa: E402

OUT = ROOT / "chapitres" / "ch03_probabilites" / "figures"
C = wbplot.CATEGORICAL
INK, MUTED = wbplot.TEXT, wbplot.TEXT_MUTED
fr = wbf.fr
save = wbf.saver(OUT)


# ---------------------------------------------------------------------------
def fig_darts() -> None:
    """Uniform darts on a wall with two overlapping blobs: counts estimate P(A|B) and P(B|A)."""
    rng = np.random.default_rng(30)
    width, height, n = 5.0, 3.0, 500
    pts = rng.random((n, 2)) * [width, height]
    a_center, a_radius = np.array([2.1, 1.5]), 0.8                  # A: a small disc
    b_center, b_axes = np.array([3.1, 1.45]), np.array([1.45, 1.0])   # B: a larger ellipse (semi-axes)
    in_a = np.sum((pts - a_center) ** 2, axis=1) <= a_radius**2
    in_b = np.sum(((pts - b_center) / b_axes) ** 2, axis=1) <= 1
    both = in_a & in_b
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 3.5))
    panels = [
        (axes[0], np.ones(n, bool), f"(a) {n} fléchettes sur le mur"),
        (axes[1], in_b, f"(b) dans B : {in_b.sum()}, dont {both.sum()} aussi dans A"),
        (axes[2], in_a, f"(c) dans A : {in_a.sum()}, dont {both.sum()} aussi dans B"),
    ]
    for ax, keep, title in panels:
        ax.add_patch(Rectangle((0, 0), width, height, facecolor="#f6f5f2", edgecolor=wbplot.TEXT_MUTED, lw=1.2))
        ax.add_patch(Ellipse(a_center, 2 * a_radius, 2 * a_radius, facecolor=C[0], alpha=0.22, edgecolor=C[0], lw=1.5))
        ax.add_patch(Ellipse(b_center, 2 * b_axes[0], 2 * b_axes[1], facecolor=C[1], alpha=0.22, edgecolor=C[1], lw=1.5))
        ax.text(a_center[0] - 0.85, a_center[1] + 0.55, "A", fontsize=13, color=C[0], weight="bold")
        ax.text(b_center[0] + 1.1, b_center[1] + 0.8, "B", fontsize=13, color=C[1], weight="bold")
        other = keep & ~both
        ax.scatter(pts[other, 0], pts[other, 1], s=7, color=wbplot.TEXT_MUTED, alpha=0.8, lw=0)
        ax.scatter(pts[keep & both, 0], pts[keep & both, 1], s=11, color=C[6], lw=0)
        ax.set_xlim(-0.1, width + 0.1)
        ax.set_ylim(-0.1, height + 0.1)
        ax.set_aspect("equal")
        ax.set_xticks([])
        ax.set_yticks([])
        ax.grid(False)
        for side in ("left", "bottom"):
            ax.spines[side].set_visible(False)
        ax.set_title(title, fontsize=10, weight="normal")
    fig.suptitle("Chaque point du mur a la même chance d'être touché : les comptages estiment des rapports d'aires "
                 "(en violet : les fléchettes dans A et B)", fontsize=10.5)
    save(fig, "flechettes.png")


def _draw_matrix(ax, cells, row_labels, col_labels, title):
    """A 2 x 2 table: green diagonal (right answers), orange elsewhere (errors)."""
    for i in range(2):
        for j in range(2):
            good = i == j
            ax.add_patch(Rectangle((j, 1 - i), 1, 1, facecolor=C[2] if good else C[1], alpha=0.28 if good else 0.22,
                                   edgecolor="white", lw=3))
            name, value = cells[i][j]
            ax.text(j + 0.5, 1.5 - i + 0.12, name, ha="center", va="center", fontsize=13, weight="bold",
                    color=wbplot.TEXT)
            ax.text(j + 0.5, 1.5 - i - 0.2, value, ha="center", va="center", fontsize=11, color=wbplot.TEXT_MUTED)
    for k, label in enumerate(row_labels):
        ax.text(-0.08, 1.5 - k, label, ha="right", va="center", fontsize=10)
    for k, label in enumerate(col_labels):
        ax.text(k + 0.5, 2.08, label, ha="center", va="bottom", fontsize=10)
    ax.text(-0.95, 1.0, "vérité", rotation=90, ha="center", va="center", fontsize=10.5, color=wbplot.TEXT_MUTED)
    ax.text(1.0, 2.42, "prédiction", ha="center", va="bottom", fontsize=10.5, color=wbplot.TEXT_MUTED)
    ax.set_xlim(-1.15, 2.05)
    ax.set_ylim(-0.1, 2.75)
    ax.set_aspect("equal")
    ax.axis("off")
    ax.set_title(title, fontsize=10.5, weight="normal", y=-0.12)


def fig_confusion_layouts() -> None:
    """The same spam results in the book's layout and in scikit-learn's layout."""
    tp, fn, fp, tn = 8, 4, 2, 36
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6))
    _draw_matrix(axes[0], [[("TP", tp), ("FN", fn)], [("FP", fp), ("TN", tn)]],
                 ["spam", "normal"], ["spam", "normal"],
                 "disposition du livre (fig. 3.19) :\npositifs d'abord, TP en haut à gauche")
    _draw_matrix(axes[1], [[("TN", tn), ("FP", fp)], [("FN", fn), ("TP", tp)]],
                 ["0 (normal)", "1 (spam)"], ["0 (normal)", "1 (spam)"],
                 "scikit-learn : labels triés (0 puis 1),\nconfusion_matrix renvoie [[TN, FP], [FN, TP]]")
    fig.suptitle("50 e-mails, 12 spams : les bonnes réponses sont toujours sur la diagonale, "
                 "mais TP et TN changent de coin", fontsize=10.5)
    save(fig, "matrice_confusion.png")


def fig_threshold() -> None:
    """Scores of two classes, one threshold: the four counts, then precision and recall for every threshold."""
    share_pos, mu_pos = 0.1, 2.2              # 10 % of positives; negative scores ~ N(0, 1), positive ~ N(2.2, 1)
    grid = np.linspace(-3.5, 5.5, 900)
    neg = (1 - share_pos) * norm.pdf(grid)
    pos = share_pos * norm.pdf(grid, loc=mu_pos)
    t = 1.5
    fig, axes = plt.subplots(1, 2, figsize=(12, 3.9), gridspec_kw={"width_ratios": [1.3, 1]})
    ax = axes[0]
    ax.plot(grid, neg, color=wbplot.TEXT_MUTED, lw=1.6, label="négatifs (90 %)")
    ax.plot(grid, pos, color=C[0], lw=1.8, label="positifs (10 %)")
    right, left = grid >= t, grid <= t
    ax.fill_between(grid[left], neg[left], color=wbplot.TEXT_MUTED, alpha=0.14, lw=0, label="TN : négatifs < t")
    ax.fill_between(grid[right], neg[right], color=C[7], alpha=0.35, lw=0, label="FP : négatifs ≥ t")
    ax.fill_between(grid[right], pos[right], color=C[2], alpha=0.45, lw=0, label="TP : positifs ≥ t")
    ax.fill_between(grid[left], pos[left], color=C[6], alpha=0.40, lw=0, label="FN : positifs < t")
    ax.axvline(t, color=wbplot.TEXT, lw=1.6, ls="--")
    ax.text(t + 0.08, 0.345, "seuil t", fontsize=9.5)
    ax.set_xlabel("score donné par le classifieur")
    ax.set_ylabel("densité (pondérée par la part de chaque classe)")
    ax.set_title("prédire « positif » quand score ≥ t", fontsize=10.5, weight="normal")
    ax.legend(fontsize=8.3, loc="upper right")
    ax = axes[1]
    ts = np.linspace(-1.5, 4.5, 400)
    tpr = norm.sf(ts, loc=mu_pos)
    fpr = norm.sf(ts)
    precision = share_pos * tpr / (share_pos * tpr + (1 - share_pos) * fpr)
    ax.plot(ts, tpr, color=C[0], label="recall")
    ax.plot(ts, precision, color=C[1], label="precision")
    ax.axvline(t, color=wbplot.TEXT, lw=1.4, ls="--")
    ax.set_xlabel("seuil t")
    ax.set_ylim(0, 1.03)
    ax.set_title("monter le seuil : moins de positifs annoncés,\nrecall en baisse, precision en hausse (en général)",
                 fontsize=10, weight="normal")
    ax.legend(fontsize=9, loc="center right")
    save(fig, "seuil.png")


def fig_f1() -> None:
    """F1 = harmonic mean of precision and recall, compared with the arithmetic mean."""
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.3))
    ax = axes[0]
    grid = np.linspace(0.001, 1, 300)
    P, R = np.meshgrid(grid, grid)
    F1 = 2 * P * R / (P + R)
    levels = np.arange(0.1, 1.0, 0.1)
    cs = ax.contour(P, R, F1, levels=levels, colors=[C[0]], linewidths=1.3)
    ax.clabel(cs, fmt=lambda v: fr(v, 1), fontsize=8.5)
    ax.set_xlabel("precision")
    ax.set_ylabel("recall")
    ax.set_aspect("equal")
    ax.set_title("lignes de même F1 : il faut être bon\nsur les deux mesures pour un F1 élevé", fontsize=10, weight="normal")
    ax = axes[1]
    r = np.linspace(0, 1, 300)
    p = 0.9
    ax.plot(r, (p + r) / 2, color=wbplot.TEXT_MUTED, ls="--", label="moyenne arithmétique (P + R) / 2")
    ax.plot(r, 2 * p * r / (p + r), color=C[0], label="F1 (moyenne harmonique)")
    ax.plot(r, np.minimum(p, r), color=C[1], ls=":", label="min(P, R), le maillon faible")
    ax.set_xlabel("recall (precision fixée à 0,9)")
    ax.set_ylabel("score")
    ax.set_ylim(0, 1)
    ax.set_title("F1 colle au maillon faible", fontsize=10, weight="normal")
    ax.legend(fontsize=8.5, loc="lower right")
    save(fig, "f1.png")


def fig_prevalence() -> None:
    """Precision and NPV of one screening test as the prevalence changes (sensitivity 0.90, specificity 0.95)."""
    sens, spec = 0.90, 0.95
    prev = np.logspace(-3, np.log10(0.5), 300)
    ppv = sens * prev / (sens * prev + (1 - spec) * (1 - prev))
    npv = spec * (1 - prev) / (spec * (1 - prev) + (1 - sens) * prev)
    fig, ax = plt.subplots(figsize=(8.5, 3.9))
    ax.plot(prev * 100, ppv, color=C[1], label="precision = P(malade | test positif)")
    ax.plot(prev * 100, npv, color=C[0], label="NPV = P(sain | test négatif)")
    p0 = 0.02
    ppv0 = sens * p0 / (sens * p0 + (1 - spec) * (1 - p0))
    ax.scatter([p0 * 100], [ppv0], color=C[1], zorder=3)
    ax.annotate(f"prévalence 2 % : precision {fr(ppv0, 2)}", (p0 * 100, ppv0), xytext=(4, 0.12),
                arrowprops={"arrowstyle": "->", "color": wbplot.TEXT_MUTED}, fontsize=9)
    ax.set_xscale("log")
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _pos: fr(v, 1 if v < 1 else 0) + " %"))
    ax.set_xlabel("prévalence (part de malades dans la population, échelle logarithmique)")
    ax.set_ylim(0, 1.03)
    ax.set_title("le même test (sensibilité 0,90, spécificité 0,95) dans des populations différentes",
                 fontsize=10.5, weight="normal")
    ax.legend(fontsize=9, loc="center right")
    save(fig, "prevalence.png")


def fig_roc_pr() -> None:
    """Same score laws, two prevalences: nearly the same ROC curve, very different precision-recall curves."""
    rng = np.random.default_rng(12)
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.5))
    for (n_pos, n_neg), color, name in [((2500, 2500), C[0], "50 % de positifs"), ((100, 4900), C[1], "2 % de positifs")]:
        y = np.r_[np.ones(n_pos, int), np.zeros(n_neg, int)]
        s = np.r_[rng.normal(1.5, 1, n_pos), rng.normal(0, 1, n_neg)]
        fpr, tpr, _ = skm.roc_curve(y, s)
        prec, rec, _ = skm.precision_recall_curve(y, s)
        auc, ap = skm.roc_auc_score(y, s), skm.average_precision_score(y, s)
        axes[0].plot(fpr, tpr, color=color, label=f"{name} : AUC = {fr(auc, 2)}")
        axes[1].step(rec, prec, where="post", color=color, label=f"{name} : AP = {fr(ap, 2)}")
        axes[1].axhline(n_pos / (n_pos + n_neg), color=color, lw=1, ls=":")
    axes[0].plot([0, 1], [0, 1], color=wbplot.TEXT_MUTED, ls="--", lw=1, label="hasard (AUC = 0,5)")
    axes[0].set_xlabel("taux de faux positifs FPR = FP / (FP + TN)")
    axes[0].set_ylabel("recall = TPR = TP / (TP + FN)")
    axes[0].set_title("courbes ROC : presque identiques", fontsize=10.5, weight="normal")
    axes[1].set_xlabel("recall")
    axes[1].set_ylabel("precision")
    axes[1].set_ylim(0, 1.03)
    axes[1].set_title("courbes precision-recall : très différentes\n(pointillés : precision d'un classifieur au hasard)",
                      fontsize=10.5, weight="normal")
    for ax in axes:
        ax.legend(fontsize=8.8, loc="lower right" if ax is axes[0] else "upper right")
        ax.set_xlim(0, 1)
    fig.suptitle("Mêmes lois de scores pour les positifs et pour les négatifs, seule la part de positifs change",
                 fontsize=10.5, y=1.04)
    save(fig, "roc_pr.png")


def fig_calibration() -> None:
    """Reliability diagram: a calibrated forecaster and an overconfident one (synthetic).

    The overconfident model is an increasing transform of the calibrated one: same ranking,
    hence the same AUC, but different probabilities. Seed 9 keeps every point of the calibrated
    model within about one standard error of the diagonal (seed 5 left one at 3.5).
    """
    rng = np.random.default_rng(9)
    n = 4000
    q = rng.beta(2, 2, n)                              # the true probability of each case
    y = (rng.random(n) < q).astype(int)
    logit = np.log(q / (1 - q))
    over = 1 / (1 + np.exp(-2.5 * logit))              # pushes every probability towards 0 or 1
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.3), gridspec_kw={"width_ratios": [1.1, 1]})
    ax = axes[0]
    ax.plot([0, 1], [0, 1], color=wbplot.TEXT_MUTED, ls="--", lw=1, label="calibration parfaite")
    for p, color, name in [(q, C[0], "modèle calibré"), (over, C[1], "modèle trop sûr de lui")]:
        prob_true, prob_pred = calibration_curve(y, p, n_bins=10)
        brier = skm.brier_score_loss(y, p)
        ax.plot(prob_pred, prob_true, "o-", color=color, label=f"{name} (Brier {fr(brier, 3)})")
    ax.set_xlabel("probabilité annoncée (moyenne de chaque intervalle)")
    ax.set_ylabel("fréquence observée des positifs")
    ax.set_aspect("equal")
    ax.set_title("diagramme de fiabilité, 10 intervalles", fontsize=10.5, weight="normal")
    ax.legend(fontsize=8.6, loc="upper left")
    ax = axes[1]
    bins = np.linspace(0, 1, 21)
    ax.hist(q, bins=bins, color=C[0], alpha=0.5, label="modèle calibré")
    ax.hist(over, bins=bins, color=C[1], alpha=0.5, label="modèle trop sûr de lui")
    ax.set_xlabel("probabilité annoncée")
    ax.set_ylabel("nombre de cas")
    ax.set_title("le modèle trop sûr de lui annonce souvent\ndes probabilités proches de 0 ou de 1",
                 fontsize=10, weight="normal")
    ax.legend(fontsize=8.6)
    fig.suptitle(f"{fr(n, 0)} prévisions : parmi les cas annoncés à 0,8, environ 80 % devraient être positifs",
                 fontsize=10.5, y=1.04)
    save(fig, "calibration.png")


# ---------------------------------------------------------------------------
# Session 80 (V2): the chapter map, the tree of the 10 000, F1 vs mean, the animation, the flashcard images
# ---------------------------------------------------------------------------
SHARE_POS, MU_POS = 0.1, 2.2          # the score model of the sheet: negatives N(0, 1), 10 % of positives N(2.2, 1)


def _score_model(t):
    """TPR, FPR, precision of the sheet's score model at threshold t (predict positive when score >= t)."""
    tpr, fpr = norm.sf(t, loc=MU_POS), norm.sf(t)
    precision = SHARE_POS * tpr / (SHARE_POS * tpr + (1 - SHARE_POS) * fpr)
    return tpr, fpr, precision


def _draw_densities(ax, t, labels=True, fontsize=9):
    """The two weighted score densities, the threshold and the four areas (same colours as wb.widgets)."""
    grid = np.linspace(-3.5, 5.5, 700)
    neg = (1 - SHARE_POS) * norm.pdf(grid)
    pos = SHARE_POS * norm.pdf(grid, loc=MU_POS)
    right = grid >= t
    grey, orange, yellow, blue = "#b8b7b3", C[1], C[3], C[0]
    ax.fill_between(grid, 0, neg, where=~right, color=grey, alpha=0.6, lw=0)
    ax.fill_between(grid, 0, neg, where=right, color=orange, alpha=0.75, lw=0)
    ax.fill_between(grid, 0, pos, where=~right, color=yellow, alpha=0.75, lw=0)
    ax.fill_between(grid, 0, pos, where=right, color=blue, alpha=0.75, lw=0)
    ax.plot(grid, neg, color=MUTED, lw=1)
    ax.plot(grid, pos, color=blue, lw=1)
    ax.axvline(t, color=INK, lw=1.8)
    ax.set_xlim(-3.5, 5.5)
    ax.set_ylim(0, 0.4)
    ax.set_yticks([])
    ax.set_xlabel("score donné par le classifieur", fontsize=fontsize)
    if labels:
        for name, colour, x_frac in (("TN", MUTED, 0.03), ("FP", orange, 0.15), ("FN", yellow, 0.27), ("TP", blue, 0.39)):
            ax.text(x_frac, 0.92, name, transform=ax.transAxes, color=colour, fontsize=fontsize, fontweight="bold")


def fig_carte() -> None:
    """The chapter map: a probability is an area (1), a classifier is judged in a 2 x 2 table (2), and all the
    thresholds at once make a curve (3)."""
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.9), gridspec_kw={"width_ratios": [1.15, 1, 1.05]},
                             layout="constrained")
    ax = axes[0]
    ax.add_patch(Rectangle((0, 0), 5, 3, facecolor="#f6f5f2", edgecolor=MUTED, lw=1.2))
    ax.add_patch(Ellipse((2.0, 1.5), 1.6, 1.6, facecolor=C[0], alpha=0.25, edgecolor=C[0], lw=1.5))
    ax.add_patch(Ellipse((3.1, 1.45), 2.9, 2.0, facecolor=C[1], alpha=0.22, edgecolor=C[1], lw=1.5))
    ax.text(1.0, 2.35, "A", fontsize=13, color=C[0], weight="bold")
    ax.text(4.15, 2.3, "B", fontsize=13, color=C[1], weight="bold")
    ax.text(2.5, -0.55, "P(A | B) = aire(A ∩ B) / aire(B)\n« sachant B » : B devient le mur", ha="center", va="top",
            fontsize=9, color=INK)
    ax.set_xlim(-0.1, 5.1)
    ax.set_ylim(-1.5, 3.2)
    ax.set_aspect("equal")
    ax.axis("off")
    ax.set_title("1 · une probabilité est un rapport d'aires", fontsize=10, weight="normal")
    ax = axes[1]
    cells = [[("TP", C[0]), ("FN", C[3])], [("FP", C[1]), ("TN", "#b8b7b3")]]
    for i in range(2):
        for j in range(2):
            name, colour = cells[i][j]
            ax.add_patch(Rectangle((j, 1 - i), 1, 1, facecolor=colour, alpha=0.55 if name != "TN" else 0.7,
                                   edgecolor="white", lw=3))
            ax.text(j + 0.5, 1.5 - i, name, ha="center", va="center", fontsize=14, weight="bold", color=INK)
    for k, label in enumerate(["positif", "négatif"]):
        ax.text(-0.08, 1.5 - k, label, ha="right", va="center", fontsize=9)
        ax.text(k + 0.5, 2.06, label, ha="center", va="bottom", fontsize=9)
    ax.text(-0.85, 1.0, "vérité", rotation=90, ha="center", va="center", fontsize=9.5, color=MUTED)
    ax.text(1.0, 2.38, "prédiction", ha="center", va="bottom", fontsize=9.5, color=MUTED)
    ax.text(1.0, -0.3, "precision = TP / (TP + FP)\nrecall = TP / (TP + FN)", ha="center", va="top", fontsize=9)
    ax.set_xlim(-1.1, 2.1)
    ax.set_ylim(-1.3, 2.7)
    ax.set_aspect("equal")
    ax.axis("off")
    ax.set_title("2 · un classifieur se juge dans quatre cases", fontsize=10, weight="normal")
    ax = axes[2]
    ts = np.linspace(-3.5, 5.5, 400)
    tpr, fpr, _ = _score_model(ts)
    ax.plot(fpr, tpr, color=C[0], lw=2)
    ax.plot([0, 1], [0, 1], ":", color=MUTED, lw=1)
    for t in (2.5, 1.5, 0.5):
        y, x, _ = _score_model(t)
        ax.plot([x], [y], "o", color=C[1], ms=7)
        ax.annotate(f"t = {fr(t, 1)}", (x, y), xytext=(8, -12), textcoords="offset points", fontsize=8.5, color=C[1])
    ax.set_xlim(-0.02, 1.02)
    ax.set_ylim(-0.02, 1.02)
    ax.set_xlabel("taux de faux positifs", fontsize=9)
    ax.set_ylabel("recall", fontsize=9)
    ax.set_title("3 · tous les seuils à la fois : une courbe", fontsize=10, weight="normal")
    fig.suptitle("Le chapitre en trois images : des aires, quatre cases, une courbe", fontsize=11.5)
    save(fig, "carte_chapitre.png")


def fig_tree_10000() -> None:
    """The natural-frequency tree of the sheet's test (sensitivity 0.90, specificity 0.95, prevalence 2 %):
    10 000 people -> 200 sick / 9 800 healthy -> 180 + 20 / 490 + 9 310; the 670 positives boxed (A1-37)."""
    n, prev, sens, spec = 10_000, 0.02, 0.90, 0.95
    sick, healthy = round(n * prev), n - round(n * prev)
    tp, fn = round(sens * sick), sick - round(sens * sick)
    fp, tn = round((1 - spec) * healthy), healthy - round((1 - spec) * healthy)
    fig, ax = plt.subplots(figsize=(9.5, 4.6))
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 6.2)
    ax.axis("off")

    def box(x, y, text, colour, w=2.3, h=0.95, fontsize=10, bold=False):
        ax.add_patch(Rectangle((x - w / 2, y - h / 2), w, h, facecolor=colour, alpha=0.22, edgecolor=colour, lw=1.6))
        ax.text(x, y, text, ha="center", va="center", fontsize=fontsize, color=INK, weight="bold" if bold else "normal")

    def arrow(x0, y0, x1, y1, label, colour):
        ax.annotate("", (x1, y1), (x0, y0), arrowprops={"arrowstyle": "->", "color": colour, "lw": 1.4})
        ax.text((x0 + x1) / 2, (y0 + y1) / 2 + 0.12, label, ha="center", va="bottom", fontsize=8.5, color=colour,
                bbox={"facecolor": "white", "edgecolor": "none", "pad": 1})

    box(5, 5.6, f"{fr(n, 0)} personnes", MUTED, w=3.0, bold=True)
    box(2.5, 3.7, f"{sick} malades\n(prévalence 2 %)", C[0], w=2.6, h=1.05)
    box(7.5, 3.7, f"{fr(healthy, 0)} saines", MUTED, w=2.6)
    arrow(4.3, 5.12, 2.9, 4.25, "2 %", C[0])
    arrow(5.7, 5.12, 7.1, 4.25, "98 %", MUTED)
    box(1.2, 1.6, f"{tp} test +\n(TP)", C[0], w=1.9, h=1.0)
    box(3.8, 1.6, f"{fn} test −\n(FN)", C[3], w=1.9, h=1.0)
    box(6.2, 1.6, f"{fp} test +\n(FP)", C[1], w=1.9, h=1.0)
    box(8.8, 1.6, f"{fr(tn, 0)} test −\n(TN)", MUTED, w=2.1, h=1.0)
    arrow(2.1, 3.15, 1.4, 2.15, "90 %", C[0])
    arrow(2.9, 3.15, 3.6, 2.15, "10 %", C[3])
    arrow(7.1, 3.15, 6.4, 2.15, "5 %", C[1])
    arrow(7.9, 3.15, 8.6, 2.15, "95 %", MUTED)
    for x, w in ((1.2, 1.9), (6.2, 1.9)):                       # the two « test + » boxes: the positives
        ax.add_patch(Rectangle((x - w / 2 - 0.12, 0.98), w + 0.24, 1.24, fill=False, edgecolor=C[1], lw=2, ls="--"))
    ax.text(5, 0.4, f"les {tp + fp} résultats positifs (cadres orange) : {tp} malades et {fp} sains, "
                    f"precision = {tp}/{tp + fp} ≈ {fr(tp / (tp + fp), 2)}",
            ha="center", va="center", fontsize=10, color=C[1], weight="bold")
    ax.set_title("Un bon test (sensibilité 0,90, spécificité 0,95) dans une population où 2 % sont malades",
                 fontsize=10.5, weight="normal")
    save(fig, "arbre_10000.png")


def fig_f1_vs_mean() -> None:
    """Precision 0.9 and recall 0.1 as two bars; the ordinary mean (0.5) against the F1 (0.18) (A1-39)."""
    p, r = 0.9, 0.1
    mean, f1 = (p + r) / 2, 2 * p * r / (p + r)
    fig, ax = plt.subplots(figsize=(6.5, 3.6))
    ax.bar([0, 1], [p, r], width=0.55, color=[C[0], C[3]], edgecolor="white")
    ax.text(0, p + 0.03, f"precision {fr(p, 1)}", ha="center", fontsize=10)
    ax.text(1, r + 0.03, f"recall {fr(r, 1)}", ha="center", fontsize=10)
    ax.axhline(mean, color=MUTED, ls="--", lw=1.4)
    ax.text(1.42, mean + 0.025, f"moyenne ordinaire = {fr(mean, 2)}", fontsize=9.5, color=MUTED)
    ax.axhline(f1, color=C[1], lw=2.2)
    ax.text(1.42, f1 + 0.025, f"F1 = {fr(f1, 2)}", fontsize=10.5, color=C[1], weight="bold")
    ax.text(1.42, f1 - 0.07, "le F1 est tiré par le plus faible", fontsize=9, color=C[1])
    ax.set_xlim(-0.5, 2.9)
    ax.set_ylim(0, 1.05)
    ax.set_xticks([])
    ax.set_ylabel("score")
    ax.set_title("Deux mesures, deux façons d'en faire la moyenne", fontsize=10.5, weight="normal")
    save(fig, "f1_vs_moyenne.png")


def anim_threshold() -> anim.GifInfo:
    """The threshold slides from right to left on the two score densities; the four areas recolour, the counters
    change, and ONE orange point glides along the ROC curve and the precision-recall curve (A1-36, sheet side)."""
    thresholds = [4.0, 3.5, 3.1, 2.8, 2.5, 2.2, 1.9, 1.6, 1.3, 1.0, 0.7, 0.4, 0.0, -0.5, -1.0, -1.5, -2.5]
    frames = thresholds + [1.3]                     # the last image: back to a sensible threshold, whole trail kept
    ts = np.linspace(-3.5, 5.5, 400)
    tpr_all, fpr_all, prec_all = _score_model(ts)

    def setup(fig):
        axes = fig.subplots(1, 3, width_ratios=[1.45, 1, 1])
        fig.suptitle("Un seuil, quatre aires, un point sur chaque courbe", fontsize=11)
        return axes

    def draw(axes, k):
        t = frames[k]
        tpr, fpr, prec = _score_model(t)
        ax_d, ax_roc, ax_pr = axes
        _draw_densities(ax_d, t, fontsize=8.5)
        ax_d.text(t + 0.1, 0.02, f"t = {fr(t, 1)}", fontsize=9, family="monospace", va="bottom",
                  bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.8, "pad": 1})
        ax_d.set_title(f"precision {fr(prec, 2)} · recall {fr(tpr, 2)}", fontsize=9, family="monospace")
        for ax, xs, ys, x, y, xl, yl, title in (
                (ax_roc, fpr_all, tpr_all, fpr, tpr, "taux de faux positifs", "recall (TPR)", "ROC : le point glisse"),
                (ax_pr, tpr_all, prec_all, tpr, prec, "recall", "precision", "PR : le même seuil")):
            ax.plot(xs, ys, color=MUTED, lw=1.4)
            done = thresholds[:k + 1]                         # the thresholds already visited (all at the end)
            tr_tpr, tr_fpr, tr_prec = _score_model(np.array(done))
            ax.plot(tr_fpr if ax is ax_roc else tr_tpr, tr_tpr if ax is ax_roc else tr_prec, "o", color=C[1],
                    ms=4, alpha=0.35)
            ax.plot([x], [y], "o", color=C[1], ms=9)
            ax.set_xlim(-0.03, 1.03)
            ax.set_ylim(-0.03, 1.03)
            ax.set_xlabel(xl, fontsize=8.5)
            ax.set_ylabel(yl, fontsize=8.5)
            ax.set_title(title, fontsize=9.5)
            ax.tick_params(labelsize=8)
        ax_roc.plot([0, 1], [0, 1], ":", color=MUTED, lw=1)
        ax_pr.axhline(SHARE_POS, ls=":", color=MUTED, lw=1)
        ax_pr.text(0.02, SHARE_POS + 0.03, "prévalence 10 %", fontsize=7.5, color=MUTED)

    return anim.gif(OUT / "anim_seuil.gif", draw, frames=len(frames), fps=3, hold_last=2.0,
                    size=(720, 300), setup=setup)


def fig_anki() -> None:
    """The two flashcard images: a filled 2 x 2 matrix (precision? recall?), and the densities with a threshold
    whose four areas are numbered (which one is FP?). Numbers of their own, not those of an exercise."""
    tp, fn, fp, tn = 30, 10, 20, 140
    fig, ax = plt.subplots(figsize=(4.2, 3.2))
    _draw_matrix(ax, [[("TP", tp), ("FN", fn)], [("FP", fp), ("TN", tn)]], ["positif", "négatif"],
                 ["positif", "négatif"], "")
    save(fig, "anki_matrice.png")
    fig, ax = plt.subplots(figsize=(5.2, 2.9))
    _draw_densities(ax, 1.5, labels=False)
    ax.text(-1.0, 0.12, "①", fontsize=13, ha="center", va="center", color=INK)
    for num, xy, xytext in (("②", (1.75, 0.03), (3.4, 0.2)), ("③", (1.1, 0.012), (0.3, 0.17)), ("④", (2.6, 0.04), (4.3, 0.13))):
        ax.annotate(num, xy, xytext, fontsize=13, ha="center", va="center", color=INK,
                    arrowprops={"arrowstyle": "->", "color": INK, "lw": 1})
    ax.text(1.6, 0.37, "seuil t", fontsize=9)
    ax.text(5.4, 0.38, "grande bosse : négatifs\npetite bosse : positifs", fontsize=8, color=MUTED, va="top", ha="right")
    ax.set_xlabel("")
    save(fig, "anki_seuil.png")


def main() -> int:
    wbplot.set_style()
    print(f"Figures -> {OUT.relative_to(ROOT)}")
    fig_darts()
    fig_confusion_layouts()
    fig_threshold()
    fig_f1()
    fig_prevalence()
    fig_roc_pr()
    fig_calibration()
    fig_carte()
    fig_tree_10000()
    fig_f1_vs_mean()
    fig_anki()
    anim_threshold()
    return 0


if __name__ == "__main__":
    sys.exit(main())
