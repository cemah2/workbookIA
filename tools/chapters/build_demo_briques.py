#!/usr/bin/env python
"""The demonstration notebook of the five shared bricks of ``wb.widgets`` (used by Claude).

    python tools/chapters/build_demo_briques.py
    python tools/run_all_notebooks.py docs/visuels_demo/demo_briques.ipynb --inplace   # static grids saved

``docs/visuels_demo/demo_briques.ipynb`` calls ``lr_explorer``, ``decoding_explorer``, ``threshold_explorer``,
``fit_explorer`` and ``histogram_by_layer`` once each, the way a chapter notebook does (AMÉLIORATIONS §2.7,
VISUELS §5): a Markdown line that says what to look at, one call, ``plt.show()``.
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT / "tools") not in sys.path:
    sys.path.insert(0, str(ROOT / "tools"))

from nbbuild import badge, code, md, setup_cell, write_notebook  # noqa: E402

REL = "docs/visuels_demo/demo_briques.ipynb"


def build() -> Path:
    cells = [
        md("# Démonstration : les cinq briques partagées de `wb.widgets`\n" + badge(REL) + """

Cinq manipulations prêtes à l'emploi, réutilisées par plusieurs chapitres : le learning rate (`lr_explorer`),
le décodage d'un modèle de langue (`decoding_explorer`), le seuil de décision (`threshold_explorer`), la capacité
d'un modèle scikit-learn (`fit_explorer`) et l'initialisation d'un réseau profond (`histogram_by_layer`). Dans un
notebook ouvert, chacune affiche des curseurs ; exécutée sans interface (`tools/run_all_notebooks.py`, GitHub),
elle affiche sa **grille statique**, où un seul paramètre varie. Charte : [`docs/VISUELS.md`](../VISUELS.md)."""),
        setup_cell("demo"),
        code("""
import numpy as np
import matplotlib.pyplot as plt
from wb import widgets as wbw

print("Mode interactif :", wbw.is_interactive())
"""),
        md("""## 1. `lr_explorer` : le learning rate sur une parabole, puis dans une vallée

Regarde le **facteur 1 − ηa** : entre 0 et 1 la bille glisse vers le fond, entre −1 et 0 elle saute d'un côté
à l'autre en se rapprochant, au-delà de −1 elle s'envole. En mode interactif : curseurs η et x₀, bouton
« ▶ un pas » (réutilisé en 0B.50, 1.17, 5.19, 18.12, 19.14)."""),
        code("""
wbw.lr_explorer("1d", a=2.0)
plt.show()
"""),
        md("""Dans la vallée x² + 10 y², la **pente la plus raide** (y) fixe le η maximal : dès que 1 − 20η passe sous 0,
la trajectoire zigzague en y, alors qu'en x elle avance à peine."""),
        code("""
wbw.lr_explorer("2d")
plt.show()
"""),
        md("""## 2. `decoding_explorer` : température, top-k, top-p

Les logits du mot suivant sont fixes. Compare l'**entropie en bits** et **p(max)** d'une ligne à l'autre : la
température aplatit ou concentre sans changer l'ordre ; top-k et top-p **coupent la queue** (mots grisés). À
droite, les tirages du mot suivant avec ces réglages ; un chapitre passe ses continuations précalculées
(`samples={(T, top_k, top_p): [...]}`) ou une fonction `samples(T, top_k, top_p)`."""),
        code("""
LOGITS = np.array([3.0, 2.2, 1.5, 1.0, 0.4, 0.0, -0.5, -1.0, -1.5, -2.0])
VOCAB = ["chat", "chien", "oiseau", "poisson", "cheval", "vache", "souris", "lion", "ours", "loup"]

wbw.decoding_explorer(LOGITS, VOCAB)                 # la température varie
plt.show()
"""),
        code("""
wbw.decoding_explorer(LOGITS, VOCAB, vary="top_k")   # le nombre de mots retenus varie
plt.show()
"""),
        md("""## 3. `threshold_explorer` : le seuil vu sous cinq angles

Monte le seuil : la précision monte, le rappel baisse, et le point **glisse sur la courbe ROC** sans la quitter
(la courbe est l'ensemble des seuils). La ligne pointillée marque t*, le seuil de moindre coût pour les coûts
C_FP et C_FN donnés. Avec des scores de modèle : `threshold_explorer(scores=..., labels=...)`."""),
        code("""
wbw.threshold_explorer()                             # le seuil varie (prévalence 10 %)
plt.show()
"""),
        md("""Baisser la **prévalence** ne change pas la courbe ROC (elle ne dépend que des deux densités), mais écrase la
courbe PR et la précision : c'est la même paire TPR / FPR, avec de moins en moins de vrais positifs derrière."""),
        code("""
wbw.threshold_explorer(vary="prevalence", t=1.0)
plt.show()
"""),
        md("""## 4. `fit_explorer` : la capacité d'un modèle scikit-learn

Un pipeline polynôme + Ridge sur 30 points bruités : le degré règle la capacité. Regarde le **U de la
validation** (MSE validation en vert d'eau) : il descend puis remonte quand le MSE d'entraînement continue de
baisser. La seconde ligne : trois nouveaux tirages des points au réglage de départ, la courbe bouge (variance)."""),
        code("""
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler


def tempo(seed, n=30):
    rng = np.random.default_rng(seed)
    x = np.sort(rng.uniform(0, 1, n))
    return x, np.sin(2 * np.pi * x) + 0.3 * rng.normal(size=n)


x, y = tempo(0)
MODEL = make_pipeline(PolynomialFeatures(degree=3), StandardScaler(), Ridge(alpha=1e-3))
wbw.fit_explorer(MODEL, x, y, resample=tempo, polynomialfeatures__degree=(1, 15), ridge__alpha=(1e-6, 100.0))
plt.show()
"""),
        md("""Un classifieur : les k plus proches voisins sur deux lunes bruitées. k = 1 découpe des îlots autour de chaque
point (variance), k = 101 lisse jusqu'à perdre la forme des lunes (biais)."""),
        code("""
from sklearn.datasets import make_moons
from sklearn.neighbors import KNeighborsClassifier

X_moons, y_moons = make_moons(200, noise=0.3, random_state=0)
wbw.fit_explorer(KNeighborsClassifier(n_neighbors=15), X_moons, y_moons, n_neighbors=(1, 101, 2))
plt.show()
"""),
        md("""## 5. `histogram_by_layer` : vingt couches, un seul nombre change

Même réseau, même activation : seul le gain g = n_in · Var(w) change d'une ligne à l'autre. Suis l'**écart-type
par couche** (échelle log) : il est multiplié par le même facteur à chaque couche, le réseau s'éteint ou sature.
Avec ReLU, g = 2 (He) tient, g = 1 (LeCun) s'éteint."""),
        code("""
wbw.histogram_by_layer(activation="tanh")
plt.show()
"""),
        code("""
wbw.histogram_by_layer(activation="relu", grid=[1.0, 2.0, 3.0])
plt.show()
"""),
        md("""## Ce qu'il faut retenir

- une brique s'appelle **en une ligne**, avec des valeurs de départ parlantes ; un chapitre ne change que ce qui
  le concerne (`a=`, `logits`, `scores`, l'estimateur, `activation=`) ;
- la grille statique fait varier **un seul** paramètre (`vary=`, `grid=`) : c'est elle que montrent le notebook
  de solutions exécuté et GitHub ;
- la cellule finit par `plt.show()` et son Markdown dit **quoi regarder**, comme la légende d'un GIF."""),
    ]
    return write_notebook(REL, cells)


if __name__ == "__main__":
    path = build()
    print(f"{path.relative_to(ROOT)} (exécute-le : python tools/run_all_notebooks.py {REL} --inplace)")
