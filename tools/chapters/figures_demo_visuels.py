#!/usr/bin/env python
"""The model animations of docs/VISUELS.md (used by Claude).

    python tools/chapters/figures_demo_visuels.py

Writes into docs/visuels_demo/ two GIFs and their still PNG twins, with ``wb.anim``, and the demo notebook
``demo_widgets.ipynb`` (``wb.widgets``: explore, compare, stepper), built with ``tools/nbbuild.py``; run it
afterwards with ``python tools/run_all_notebooks.py docs/visuels_demo --inplace`` to store the static grids:

- ``anim_descente_lr.gif``: gradient descent on L = w², started at w = 1,6, for three learning rates side by
  side (0,1 goes down slowly, 0,4 goes down fast, 0,95 oscillates); one frame per step, the trail stays;
- ``anim_convolution.gif``: a 3×3 kernel that slides over a 6×6 image and fills the 4×4 output map, one
  frame per position, the product written under the panels.

Everything is computed here, deterministic (no random numbers, no timestamps): running the script twice
writes the same bytes, which ``tests/infra/test_wb_anim.py`` checks. The figures of a chapter follow the same
pattern in ``tools/chapters/figures_chXX.py`` and write into ``chapitres/<dossier>/figures/anim_<sujet>.gif``.
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import numpy as np  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "tools"))

from wb import anim  # noqa: E402
from wb import plot as wbplot  # noqa: E402

OUT = ROOT / "docs" / "visuels_demo"
C = wbplot.CATEGORICAL
INK, MUTED = wbplot.TEXT, wbplot.TEXT_MUTED


def fr(value: float, decimals: int = 2) -> str:
    """A number written the French way (decimal comma, true minus sign)."""
    return f"{value:.{decimals}f}".replace(".", ",").replace("-", "−")


# ------------------------------------------------------------------------------- (a) gradient descent, 3 lr
LRS = (0.1, 0.4, 0.95)
W0, STEPS = 1.6, 15


def descent_path(lr: float, steps: int = STEPS) -> np.ndarray:
    w = [W0]
    for _ in range(steps):
        w.append(w[-1] - lr * 2 * w[-1])          # dL/dw = 2w
    return np.array(w)


def anim_descente() -> anim.GifInfo:
    xs = np.linspace(-2, 2, 201)
    paths = [descent_path(lr) for lr in LRS]
    verdicts = ("descend lentement", "descend vite", "oscille")

    def setup(fig):
        axes = fig.subplots(1, 3, sharey=True)
        fig.suptitle("Descente de gradient sur L = w² : le learning rate règle la taille du pas", fontsize=11)
        return axes

    def draw(axes, t):
        for ax, lr, path, color, verdict in zip(axes, LRS, paths, (C[2], C[0], C[1]), verdicts):
            ax.set_xlim(-2, 2)
            ax.set_ylim(-0.2, 4.2)                              # fixed landmark: the parabola never moves
            ax.plot(xs, xs ** 2, color=MUTED, lw=1.5)
            seen = path[: t + 1]
            ax.plot(seen, seen ** 2, "-", color=color, lw=1.2, alpha=0.6)
            ax.plot(seen[:-1], seen[:-1] ** 2, "o", color=color, ms=4, alpha=0.45)
            ax.plot([seen[-1]], [seen[-1] ** 2], "o", color=color, ms=10, markeredgecolor="white")
            ax.set_title(f"lr = {fr(lr, 2)} : {verdict}", color=color, fontsize=10.5)
            ax.set_xlabel("w")
            ax.text(0.03, 0.95, f"pas {t:2d}\nw = {fr(seen[-1], 3)}", transform=ax.transAxes, va="top",
                    fontsize=9.5, color=INK, family="monospace")
        axes[0].set_ylabel("L(w)")

    return anim.gif(OUT / "anim_descente_lr.gif", draw, frames=STEPS + 1, fps=4, hold_last=2.0,
                    size=(720, 320), setup=setup)


# ------------------------------------------------------------------------------- (b) a kernel slides
IMAGE = np.array([
    [0, 0, 1, 1, 0, 0],
    [0, 1, 2, 2, 1, 0],
    [1, 2, 3, 3, 2, 1],
    [1, 2, 3, 3, 2, 1],
    [0, 1, 2, 2, 1, 0],
    [0, 0, 1, 1, 0, 0],
])
KERNEL = np.array([[1, 0, -1], [1, 0, -1], [1, 0, -1]])     # vertical edge detector


def valid_convolution(image: np.ndarray, kernel: np.ndarray) -> np.ndarray:
    h, w = image.shape[0] - kernel.shape[0] + 1, image.shape[1] - kernel.shape[1] + 1
    out = np.zeros((h, w), dtype=int)
    for i in range(h):
        for j in range(w):
            out[i, j] = int((image[i:i + 3, j:j + 3] * kernel).sum())   # cross-correlation, as in PyTorch
    return out


def _cells(ax, values, *, cmap, vmin, vmax, mask=None, fontsize=10):
    """Draw a small integer grid with its numbers (``mask`` hides the cells not computed yet)."""
    shown = np.ma.array(values, mask=~mask) if mask is not None else values
    ax.imshow(shown, cmap=cmap, vmin=vmin, vmax=vmax)
    n, m = values.shape
    for i in range(n):
        for j in range(m):
            if mask is None or mask[i, j]:
                ax.text(j, i, str(int(values[i, j])), ha="center", va="center", fontsize=fontsize, color=INK)
    ax.set_xticks(np.arange(-0.5, m, 1), minor=True)
    ax.set_yticks(np.arange(-0.5, n, 1), minor=True)
    ax.grid(which="minor", color="white", lw=1.5)
    ax.grid(which="major", visible=False)
    ax.tick_params(which="both", length=0, labelbottom=False, labelleft=False)
    for spine in ax.spines.values():
        spine.set_visible(True)
        spine.set_color(MUTED)


def anim_convolution() -> anim.GifInfo:
    output = valid_convolution(IMAGE, KERNEL)
    positions = [(i, j) for i in range(4) for j in range(4)]
    blues = wbplot.sequential_cmap()
    reds = wbplot.diverging_cmap()

    def setup(fig):
        axes = fig.subplots(1, 3, width_ratios=[6, 3, 4])
        fig.suptitle("Convolution : le noyau 3×3 glisse sur l'image 6×6 et remplit la carte 4×4", fontsize=11)
        fig.get_layout_engine().set(rect=(0, 0.09, 1, 0.91))      # room for the product line at the bottom
        return axes

    def draw(axes, t):
        a_img, a_ker, a_out = axes
        i, j = positions[t]
        done = np.zeros((4, 4), dtype=bool)
        done.ravel()[: t + 1] = True
        _cells(a_img, IMAGE, cmap=blues, vmin=-1, vmax=4)
        a_img.add_patch(Rectangle((j - 0.5, i - 0.5), 3, 3, fill=False, lw=3, color=C[1]))
        a_img.set_title("image (6×6)", fontsize=10.5)
        _cells(a_ker, KERNEL, cmap=reds, vmin=-2, vmax=2, fontsize=11)
        a_ker.set_title("noyau (3×3)", fontsize=10.5, color=C[1])
        _cells(a_out, output, cmap=reds, vmin=-9, vmax=9, mask=done)
        a_out.add_patch(Rectangle((j - 0.5, i - 0.5), 1, 1, fill=False, lw=3, color=C[1]))
        a_out.set_title("carte de sortie (4×4)", fontsize=10.5)
        window = IMAGE[i:i + 3, j:j + 3]
        terms = " + ".join(f"{int(w)}×{int(k)}" for w, k in zip(window.ravel(), KERNEL.ravel()) if k != 0)
        a_out.figure.text(0.5, 0.025, f"position ({i}, {j}) : {terms} = {int(output[i, j])}".replace("-", "−"),
                          ha="center", va="bottom", fontsize=9.5, color=INK)

    return anim.gif(OUT / "anim_convolution.gif", draw, frames=len(positions), fps=4, hold_last=2.0,
                    size=(720, 300), setup=setup)


# ------------------------------------------------------------------------------- (c) the widgets notebook
def build_demo_widgets() -> Path:
    from nbbuild import badge, code, md, setup_cell, write_notebook

    rel = "docs/visuels_demo/demo_widgets.ipynb"
    cells = [
        md("# Démonstration : les manipulations interactives (`wb.widgets`)\n" + badge(rel) + """

Trois briques pour **manipuler** un paramètre dans un notebook : `explore` (des curseurs), `compare` (deux
réglages côte à côte) et `stepper` (dérouler un algorithme pas à pas). Dans un notebook ouvert (Jupyter, Colab),
elles affichent des curseurs et des boutons ; exécutées sans interface (`tools/run_all_notebooks.py`, un notebook
de solutions dont on garde les sorties, GitHub) ou sans `ipywidgets`, elles affichent **une grille statique** de
quelques valeurs du paramètre. Le code de la cellule est le même dans les deux cas. Charte et règles :
[`docs/VISUELS.md`](../VISUELS.md)."""),
        setup_cell("demo"),
        code("""
import numpy as np
import matplotlib.pyplot as plt
from wb import widgets as wbw

print("Mode interactif :", wbw.is_interactive())   # False sans ipywidgets, hors d'un noyau Jupyter ou avec WB_STATIC_WIDGETS=1
"""),
        md("""## 1. `explore` : la température d'une softmax

Les logits sont fixes ; seule la température $T$ varie. Regarde comment la distribution s'**aplatit** quand $T$
grandit et se **concentre** sur le plus grand logit quand $T$ tend vers 0. La valeur de départ est celle du
paramètre par défaut de la fonction (`T=1.0`) ; dans la grille statique, `T` prend quatre valeurs réparties
géométriquement entre les bornes (le curseur est logarithmique, car `10 / 0.1 >= 100`)."""),
        code("""
LOGITS = np.array([2.0, 1.0, 0.5, -1.0])
CLASSES = ["chat", "chien", "oiseau", "poisson"]


def softmax(z):
    e = np.exp(z - z.max())
    return e / e.sum()


def draw_softmax(ax, T=1.0):
    p = softmax(LOGITS / T)
    ax.bar(CLASSES, p, color=wb.plot.CATEGORICAL[:4])
    ax.set_ylim(0, 1)                                   # repère fixe : l'axe ne bouge pas d'un réglage à l'autre
    ax.set_ylabel("probabilité")
    for k, v in enumerate(p):
        ax.text(k, v + 0.02, f"{v:.2f}", ha="center", fontsize=9)


wbw.explore(draw_softmax, T=(0.1, 10.0), title="softmax(logits / T)")
plt.show()
"""),
        md("""## 2. `compare` : deux réglages côte à côte

Le réglage de gauche sert de **repère** ; celui de droite montre l'effet du paramètre. En mode interactif, chaque
côté a ses propres curseurs quand on passe une spécification (`T=(0.1, 10.0)`) ; sans spécification, les deux
panneaux sont fixes."""),
        code("""
wbw.compare(draw_softmax, {"T": 0.5}, {"T": 3.0}, labels=("froide", "chaude"), T=(0.1, 10.0))
plt.show()
"""),
        md("""## 3. `stepper` : dérouler une descente de gradient

`draw_step(ax, i)` dessine l'état **après `i` pas** et ne dépend que de `i` : on peut avancer, reculer et
recommencer sans état caché. Repli statique : les pas 0, 1, 2 et le dernier (ou `static_steps=[...]`)."""),
        code("""
XS = np.linspace(-2, 2, 201)
LR, W0 = 0.3, 1.8


def path_after(i):
    w = [W0]
    for _ in range(i):
        w.append(w[-1] - LR * 2 * w[-1])                # L = w², dL/dw = 2w
    return np.array(w)


def draw_step(ax, i):
    w = path_after(i)
    ax.plot(XS, XS ** 2, color=wb.plot.TEXT_MUTED)
    ax.plot(w, w ** 2, "o-", color=wb.plot.CATEGORICAL[1], alpha=0.6, ms=4)
    ax.plot([w[-1]], [w[-1] ** 2], "o", color=wb.plot.CATEGORICAL[1], ms=10)
    ax.set_xlim(-2, 2)
    ax.set_ylim(-0.2, 4.2)
    ax.set_xlabel("w")
    ax.text(0.03, 0.95, f"w = {w[-1]:.3f}", transform=ax.transAxes, va="top", family="monospace")


wbw.stepper(draw_step, n_steps=12, title=f"Descente de gradient sur L = w² (lr = {LR})")
plt.show()
"""),
        md("""## Ce qu'il faut retenir pour écrire un widget

- une fonction `draw(ax, **params)` qui dessine sur l'axe reçu, **sans créer de figure** ; les valeurs de
  départ sont ses paramètres par défaut ;
- **un seul paramètre varie** dans la grille statique (`vary=` pour le choisir, `grid={...}` pour ses valeurs) ;
- des **limites d'axes fixes**, pour que l'œil compare les réglages et non les échelles ;
- `plt.show()` à la fin de la cellule, comme pour toute cellule graphique ;
- le notebook de solutions exécuté par `run_all_notebooks.py` garde les grilles statiques : c'est ce que montre
  GitHub."""),
    ]
    return write_notebook(rel, cells)


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    print(f"→ {OUT.relative_to(ROOT)}")
    anim_descente()
    anim_convolution()
    path = build_demo_widgets()
    print(f"  {path.name} (notebook ; exécute-le : python tools/run_all_notebooks.py docs/visuels_demo --inplace)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
