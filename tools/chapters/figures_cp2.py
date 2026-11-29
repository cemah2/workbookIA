#!/usr/bin/env python
"""Draw the figures of checkpoint II (the mock exam's CP2.7 and the synthesis' picture map), used by Claude.

carte_a_trous.png (``python tools/chapters/figures_cp2.py trous`` draws only it): the mind map of the synthesis,
rendered from its own Mermaid source with twelve words replaced by numbered gaps (as in CP1, figures_cp1.gapped_mermaid);
the answers are the Mermaid source itself, folded under the map with gaps.

    python tools/chapters/figures_cp2.py              # both figures
    python tools/chapters/figures_cp2.py --only carte # only the picture map of the synthesis

carte_generaliser.png: the picture map of part II, « généraliser » in the centre and five branches, one per
chapter (7 to 11), each with three things to know and the sentence that ties it to the centre.

Writes checkpoints/partie_2/figures/cp2_7_courbes_apprentissage.png: the learning curves
(training and validation RMSE against the number of training examples) of three models
on the same synthetic regression task, y = 1.5 sin(2 pi x) + 0.5 x + noise, with x uniform
in [0, 1] and a Gaussian noise of standard deviation 0.5 (the floor of the RMSE). Each point
is the median over 200 training sets; the validation RMSE is measured on 20 000 fresh points.
The three models are least squares on Gaussian bumps (with a column of ones):
- panel 1: 8 bumps of width 0.12, alpha = 1e-3 (about the right capacity);
- panel 2: a straight line (too rigid);
- panel 3: 150 bumps of width 0.006, alpha = 0.1 (very flexible, lightly regularized).
Nothing comes from the book.
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.ticker import FixedLocator, FuncFormatter, NullLocator, ScalarFormatter  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from wb import plot as wbplot  # noqa: E402

OUT = ROOT / "checkpoints" / "partie_2" / "figures"
C = wbplot.CATEGORICAL
DPI = 110
SIGMA = 0.5
SIZES = (30, 50, 100, 200, 300, 500, 1000, 2000)
N_REPEATS = 200
SEED = 2607
MODELS = {   # panel -> (number of bumps (0: a straight line), width, alpha)
    1: (8, 0.12, 1e-3),
    2: (0, None, 0.0),
    3: (150, 0.006, 0.1),
}


def french_number(value: float, _pos=None) -> str:
    """Tick label with a French decimal comma and a true minus sign."""
    return f"{value:,.10g}".replace(",", " ").replace(".", ",").replace("-", "−")


def save(fig, name: str) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    for ax in fig.axes:
        for axis in (ax.xaxis, ax.yaxis):
            if (axis.get_scale() == "linear" and axis.get_visible()
                    and isinstance(axis.get_major_formatter(), ScalarFormatter)):
                axis.set_major_formatter(FuncFormatter(french_number))
    fig.savefig(OUT / name, dpi=DPI, bbox_inches="tight")
    plt.close(fig)
    print(f"  {name}")


def f_true(x):
    return 1.5 * np.sin(2 * np.pi * x) + 0.5 * x


def design(x, n_bumps, width):
    """A column of ones, then the inputs (a line) or Gaussian bumps evenly spaced on [0, 1]."""
    if n_bumps == 0:
        return np.column_stack([np.ones_like(x), x])
    centres = np.linspace(0, 1, n_bumps)
    return np.column_stack([np.ones_like(x), np.exp(-((x[:, None] - centres) ** 2) / (2 * width ** 2))])


def fit(A, y, alpha):
    """Least squares with a ridge penalty that leaves the column of ones alone."""
    penalty = alpha * np.eye(A.shape[1])
    penalty[0, 0] = 0.0
    return np.linalg.solve(A.T @ A + penalty, A.T @ y)


def learning_curves():
    """Median training and validation RMSE of the three models, for every size of SIZES."""
    rng = np.random.default_rng(SEED)
    x_val = rng.random(20_000)
    y_val = f_true(x_val) + rng.normal(0, SIGMA, x_val.size)
    curves = {}
    for panel, (n_bumps, width, alpha) in MODELS.items():
        A_val = design(x_val, n_bumps, width)
        train, valid = [], []
        for n in SIZES:
            tr, va = [], []
            for rep in range(N_REPEATS):
                r = np.random.default_rng(1000 * n + rep)
                x = r.random(n)
                y = f_true(x) + r.normal(0, SIGMA, n)
                A = design(x, n_bumps, width)
                w = fit(A, y, alpha)
                tr.append(np.sqrt(np.mean((A @ w - y) ** 2)))
                va.append(np.sqrt(np.mean((A_val @ w - y_val) ** 2)))
            train.append(np.median(tr))
            valid.append(np.median(va))
        curves[panel] = (np.array(train), np.array(valid))
    return curves


def fig_learning_curves() -> dict:
    curves = learning_curves()
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.4), sharey=True)
    for ax, (panel, (train, valid)) in zip(axes, curves.items()):
        ax.plot(SIZES, train, marker="o", color=C[0], lw=2, label="entraînement")
        ax.plot(SIZES, valid, marker="s", color=C[1], lw=2, label="validation")
        ax.axhline(SIGMA, color="0.35", ls="--", lw=1.5, label="bruit (plancher)")
        ax.set_xscale("log")
        ax.xaxis.set_major_locator(FixedLocator(SIZES))
        ax.xaxis.set_minor_locator(NullLocator())
        ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _p: f"{v:,.0f}".replace(",", " ")))
        ax.set(title=f"Panneau {panel}", xlabel="nombre d'exemples d'entraînement", ylim=(0, 1.0),
               yticks=np.arange(0, 1.01, 0.1))
        ax.grid(True, alpha=0.45)
    axes[0].set_ylabel("RMSE")
    axes[0].legend(loc="lower right")
    fig.suptitle("Question CP2.7 : trois modèles, une même tâche, leurs courbes d'apprentissage", y=1.02)
    save(fig, "cp2_7_courbes_apprentissage.png")
    return curves


BRANCHES = [  # (x, y, title, three lines, the link to the centre)
    (0.17, 0.80, "Classer et regrouper (ch. 7)",
     ["des régions et une frontière, un seuil", "un-contre-tous, un-contre-un", "k-means sans labels ; la dimension"],
     "une frontière doit valoir\npour les points à venir"),
    (0.83, 0.80, "Évaluer honnêtement (ch. 8)",
     ["entraînement, validation, test", "validation croisée, stratifier, grouper", "aucune fuite"],
     "on ne mesure la généralisation\nque sur des données jamais vues"),
    (0.86, 0.24, "Régler la capacité (ch. 9)",
     ["underfitting, overfitting", "Ridge, Lasso, early stopping", "biais² + variance + bruit"],
     "assez souple pour apprendre,\npas au point d'apprendre le bruit"),
    (0.50, 0.08, "Le neurone (ch. 10)",
     ["somme pondérée + biais, puis seuil", "la règle du perceptron", "une frontière linéaire : pas XOR"],
     "des poids appris :\nles mêmes risques"),
    (0.14, 0.24, "Raisonner, apprendre par essais (ch. 11)",
     ["représenter, évaluer, optimiser", "l'induction, jamais certaine", "bandits : explorer ou exploiter"],
     "généraliser est une induction :\nun échantillon représentatif"),
]


def fig_carte_generaliser() -> None:
    """The picture map of part II: « généraliser » in the centre, one branch per chapter."""
    fig, ax = plt.subplots(figsize=(13, 8.4))
    ax.set(xlim=(-0.08, 1.08), ylim=(-0.06, 1.0))
    ax.axis("off")
    cx, cy = 0.5, 0.52
    for k, (x, y, title, lines, link) in enumerate(BRANCHES):
        color = C[k % 5]
        ax.plot([cx, x], [cy, y], color=color, lw=4, alpha=0.55, solid_capstyle="round", zorder=1)
        ax.text((cx + x) / 2, (cy + y) / 2, link, ha="center", va="center", fontsize=9, style="italic", color="0.2",
                bbox={"boxstyle": "round,pad=0.25", "facecolor": "white", "edgecolor": "none", "alpha": 0.95}, zorder=2)
        body = f"{title}\n" + "\n".join(f"• {line}" for line in lines)
        ax.text(x, y, body, ha="center", va="center", fontsize=10.5, linespacing=1.45, zorder=3,
                bbox={"boxstyle": "round,pad=0.6", "facecolor": "white", "edgecolor": color, "lw": 2.2})
    ax.text(cx, cy, "Généraliser\nbien prédire sur des données\nque le modèle n'a jamais vues", ha="center",
            va="center", fontsize=13, fontweight="bold", linespacing=1.4, zorder=4,
            bbox={"boxstyle": "round,pad=0.8", "facecolor": wbplot.SEQUENTIAL[0], "edgecolor": wbplot.SEQUENTIAL[5],
                  "lw": 2.5})
    ax.set_title("La partie II en une image : cinq chapitres autour d'une seule question", fontsize=13)
    save(fig, "carte_generaliser.png")


PART = 2
# the map with gaps of the synthesis (as in CP1): twelve texts of the Mermaid source, in reading order, each replaced by
# a numbered gap; none of them can be read elsewhere on the map (the picture map, which shows several, comes after)
GAP = "____"
TROUS = {"un-contre-tous": "(1) " + GAP, "centroïde le plus proche": "(2) " + GAP + " le plus proche",
         "Lloyd": "(3) " + GAP, "silhouette": "(4) " + GAP, "stratification": "(5) " + GAP,
         "fuites": "(6) " + GAP, "early stopping": "(7) " + GAP, "+ variance +": "+ (8) " + GAP + " +",
         "XOR": "(9) " + GAP, "conditionnement opérant": "(10) " + GAP, "Thompson": "(11) " + GAP,
         "regret": "(12) " + GAP}


def fig_carte_a_trous() -> None:
    """The mind map of the synthesis with numbered gaps (``--only trous`` draws only it), rendered like CP1's."""
    from figures_cp1 import gapped_mermaid, render_gapped
    render_gapped(gapped_mermaid(PART, TROUS), OUT)


def main() -> int:
    wbplot.set_style()
    print(f"Figures -> {OUT.relative_to(ROOT)}")
    fig_carte_a_trous()
    if "trous" in sys.argv:
        return 0
    fig_carte_generaliser()
    if "--only" in sys.argv:
        return 0
    curves = fig_learning_curves()
    for panel, (train, valid) in curves.items():
        print(f"  panel {panel}: train {np.round(train, 3).tolist()}")
        print(f"           valid {np.round(valid, 3).tolist()}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
