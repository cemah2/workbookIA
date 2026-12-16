#!/usr/bin/env python
"""Draw the box-and-arrow diagrams of the sheets added in session 81 (used by Claude).

    python tools/chapters/schemas.py              # the thirteen diagrams (offline, a few seconds)
    python tools/chapters/schemas.py ch23 b10     # only those of the chapters named
    python tools/chapters/schemas.py --list       # chapter, file and what the diagram shows

Thirteen sections of the sheets had a long text and no picture; each one gets a diagram here, written into
``chapitres/<dossier>/figures/`` as a PNG, with the style of ``wb.plot`` and the saver of ``wb.figures``
(docs/VISUELS.md). ``figures_chXX.py`` calls ``schemas.draw("<chapter>")`` from its ``main()``, so the script of
a chapter still draws all its figures.

Rules kept by every diagram (BIBLE §3, §12, docs/VISUELS.md):

- original: nothing is copied from the book or from a paper; boxes, arrows and a few numbers;
- its numbers come from the sheet (the 300 examples and mini-batches of 32 of §19.4, the reference MLP of §23.6,
  the checkpoint of §23.9, the three answers of 211.1) or are computed here; invented data are announced in
  the sheet (the 27 orders of the index, the 25 simulated experiments of §4.2, the 32 × 32 DCGAN);
- it never gives the answer of an exercise: the DCGAN is not the 7 → 14 → 28 one of ✏️ 27.1, the MLP diagram
  counts no parameter (✏️ 23.3) and names no entry of a ``state_dict`` (23.R1), the index has 27 keys and
  3 keys per page (🧮 B10.5 has 50 million rows), the token F1 uses the answers of the sheet (✏️ B11.1 has others);
- at most four colours, the first four of ``wb.plot.CATEGORICAL``, and never a colour alone: every coloured
  element carries a label;
- deterministic: seeded generators only, no date; running the script twice gives the same bytes.
"""

from __future__ import annotations

import re
import string
import sys
from collections import Counter
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import to_rgb  # noqa: E402
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch, Rectangle  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from wb import figures as wbf  # noqa: E402
from wb import plot as wbplot  # noqa: E402

C = wbplot.CATEGORICAL
BLUE, ORANGE, TEAL, YELLOW = C[0], C[1], C[2], C[3]
INK, MUTED, BAD, GOOD = wbplot.TEXT, wbplot.TEXT_MUTED, wbplot.BAD, wbplot.GOOD
GRID = "#c9c8c3"
MONO = "DejaVu Sans Mono"

FOLDERS = {
    "ch04": "ch04_bayes", "ch19": "ch19_optimiseurs", "ch20": "ch20_deep_learning", "ch23": "ch23_pytorch_1",
    "ch27": "ch27_gan", "b3": "b3_transformers", "b4": "b4_llm", "b9": "b9_mesurer", "b10": "b10_sql",
    "b11": "b11_llm_eval",
}
REGISTRY: list[tuple[str, str, object]] = []          # (chapter, file name, function)


def figure(chapter: str, name: str):
    """Register a diagram: ``@figure("ch23", "checkpoint.png")`` on a function that returns its figure."""
    def register(function):
        REGISTRY.append((chapter, name, function))
        return function
    return register


# --- the kit ----------------------------------------------------------------------------------------------------------
def tint(color, amount: float = 0.84):
    """The colour mixed with white (``amount`` of white): the fill of a box whose edge has the colour."""
    return tuple(c + (1 - c) * amount for c in to_rgb(color))


def canvas(w: float, h: float, width: float):
    """A blank drawing of ``w`` × ``h`` units, ``width`` inches wide, with the same scale on both axes."""
    wbplot.set_style()
    fig = plt.figure(figsize=(width, width * h / w))
    ax = fig.add_axes((0, 0, 1, 1))
    ax.set_xlim(0, w)
    ax.set_ylim(0, h)
    ax.set_aspect("equal")
    ax.axis("off")
    return fig, ax


def text(ax, x, y, s, *, size=9.0, color=INK, ha="center", va="center", weight="normal", mono=False,
         style="normal", spacing=1.3, **kw):
    return ax.text(x, y, s, fontsize=size, color=color, ha=ha, va=va, fontweight=weight, fontstyle=style,
                   family=MONO if mono else None, linespacing=spacing, **kw)


def box(ax, x, y, w, h, title="", lines=(), *, color=BLUE, fill=True, size=9.5, small=8.4, mono=False,
        lw=1.6, weight="bold", ls="-", rounding=0.08):
    """A rounded box; ``title`` alone is centred, with ``lines`` it sits at the top and the lines follow."""
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={rounding}",
                                fc=tint(color) if fill else "white", ec=color, lw=lw, ls=ls, clip_on=False))
    if lines:
        text(ax, x + w / 2, y + h - 0.14, title, size=size, weight=weight, va="top", mono=mono)
        text(ax, x + w / 2, y + h - 0.14 - 0.036 * size, "\n".join(lines), size=small, va="top", color=INK,
             spacing=1.35)
    elif title:
        text(ax, x + w / 2, y + h / 2, title, size=size, weight=weight, mono=mono)


def arrow(ax, p, q, *, color=INK, rad=0.0, lw=1.4, ls="-", scale=12, style="-|>", shrink=0.0):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle=style, mutation_scale=scale, lw=lw, color=color, ls=ls,
                                 connectionstyle=f"arc3,rad={rad}", shrinkA=shrink, shrinkB=shrink,
                                 joinstyle="miter", capstyle="butt", clip_on=False))


def pill(ax, x, y, s, *, color=MUTED, size=8.8, mono=True):
    """A value on an arrow (a tensor shape, a count): text in a small white rounded frame."""
    return text(ax, x, y, s, size=size, mono=mono, color=INK,
                bbox={"boxstyle": "round,pad=0.28", "fc": "white", "ec": color, "lw": 1.1})


def fr(value: float, decimals: int = 2) -> str:
    return wbf.fr(value, decimals)


# --- chapter 4 --------------------------------------------------------------------------------------------------------
@figure("ch04", "frequentiste_bayesien.png")
def frequentist_and_bayesian():
    """§4.2: the same coin, two readings. Left, 25 SIMULATED experiments of 50 flips of a coin of bias 0.6
    (seed 1) and their 95 % confidence intervals (Wilson score): the bias is fixed, the interval moves, and
    two of the 25 miss it (in the long run, about one in twenty). Right, the first of these experiments alone: the posterior of the bias (uniform
    prior, so a Beta law) and its central 95 % credible interval. No number of an exercise."""
    from scipy import stats

    wbplot.set_style()
    p_true, n, repeats, z = 0.6, 50, 25, 1.959964
    heads = np.random.default_rng(1).binomial(n, p_true, size=repeats)
    centre = (heads + z**2 / 2) / (n + z**2)
    half = z * np.sqrt(heads * (n - heads) / n + z**2 / 4) / (n + z**2)
    low, high = centre - half, centre + half
    covers = (low <= p_true) & (p_true <= high)
    assert int(covers.sum()) == 23 and int(heads[0]) == 30          # the numbers written in the sheet

    fig, (ax, bx) = plt.subplots(1, 2, figsize=(10.5, 4.3), gridspec_kw={"width_ratios": [1.08, 1]})
    for i in range(repeats):
        colour = BLUE if covers[i] else ORANGE
        ax.plot([low[i], high[i]], [i + 1, i + 1], color=colour, lw=2.0, solid_capstyle="butt")
        ax.plot(heads[i] / n, i + 1, marker="o" if covers[i] else "X", ms=4.5 if covers[i] else 7, color=colour)
    ax.axvline(p_true, color=INK, lw=1.3, ls="--")
    ax.text(p_true + 0.015, repeats + 1.9, f"le vrai biais, fixe : {fr(p_true, 1)}", ha="left", va="center", fontsize=9)
    ax.set_ylim(-5.2, repeats + 3.4)
    ax.set_xlim(0.25, 0.95)
    ax.set_yticks([1, 5, 10, 15, 20, 25])
    ax.set_xlabel("biais de la pièce")
    ax.set_ylabel("expérience répétée (50 lancers chacune)")
    ax.set_title("Fréquentiste : le biais est fixe, l'intervalle change")
    ax.text(0.6, -2.6, f"{int(covers.sum())} intervalles sur {repeats} contiennent le vrai biais ;\n"
                       f"les {repeats - int(covers.sum())} marqués ✕ (orange) le manquent", ha="center", va="center",
            fontsize=8.8, color=INK, bbox={"boxstyle": "round,pad=0.35", "fc": "white", "ec": GRID})
    ax.text(low[0] - 0.012, 1, "celle de droite", ha="right", va="center", fontsize=8.2, color=MUTED)

    k = int(heads[0])
    posterior = stats.beta(1 + k, 1 + n - k)
    lo, hi = posterior.ppf([0.025, 0.975])
    grid = np.linspace(0.25, 0.95, 400)
    inside = (grid >= lo) & (grid <= hi)
    bx.plot(grid, posterior.pdf(grid), color=BLUE, lw=2)
    bx.fill_between(grid[inside], posterior.pdf(grid[inside]), color=tint(BLUE, 0.6), lw=0)
    bx.set_ylim(0, posterior.pdf(grid).max() * 1.34)
    bx.set_xlim(0.25, 0.95)
    top = posterior.pdf(grid).max()
    bx.annotate("", xy=(lo, top * 1.1), xytext=(hi, top * 1.1),
                arrowprops={"arrowstyle": "<->", "color": INK, "lw": 1.2})
    bx.text((lo + hi) / 2, top * 1.13, f"95 % de certitude : de {fr(lo)} à {fr(hi)}", ha="center", va="bottom",
            fontsize=9)
    bx.set_xlabel("biais de la pièce")
    bx.set_ylabel("densité du posterior")
    bx.set_title(f"Bayésien : les données sont fixes ({k} faces sur {n})")
    bx.text(0.93, top * 0.62, "la courbe ne dit pas\nque le biais bouge :\nelle dit ce qu'on en sait", ha="right",
            va="center", fontsize=8.8, color=MUTED)
    fig.tight_layout(w_pad=2.2)
    return fig


# --- chapter 19 -------------------------------------------------------------------------------------------------------
@figure("ch19", "strategies_mise_a_jour.png")
def update_strategies():
    """§19.4: one epoch over the 300 examples of the sheet, cut three ways: one batch (1 update), one example
    at a time (300 updates), mini-batches of 32 (10 updates, the last one on 12 examples). Every block is one
    update. No error curve is drawn: 🔬 19.25 measures them."""
    n, size = 300, 32
    fig, ax = canvas(12.6, 5.0, 10.2)
    x0, x1 = 3.3, 12.2
    scale = (x1 - x0) / n
    text(ax, (x0 + x1) / 2, 4.72, "une epoch : les 300 exemples, dans un ordre mélangé", size=9.5)
    ax.plot([x0, x1], [4.42, 4.42], color=INK, lw=1.0)
    for value in (0, 100, 200, 300):
        ax.plot([x0 + value * scale] * 2, [4.36, 4.48], color=INK, lw=1.0)
        text(ax, x0 + value * scale, 4.2, str(value), size=8.4, color=MUTED)

    rows = [
        (3.35, "par batch", "tous les exemples,\npuis une mise à jour", [n], BLUE,
         "1 mise à jour par epoch : un gradient exact, mais une seule correction"),
        (2.05, "stochastique (SGD)", "une mise à jour\naprès chaque exemple", [1] * n, ORANGE,
         "300 mises à jour par epoch : chacune sur un gradient bruité"),
        (0.75, "par mini-batches", "une mise à jour\ntous les 32 exemples", [size] * (n // size) + [n % size], TEAL,
         "10 mises à jour par epoch : 9 mini-batches de 32, le dernier de 12"),
    ]
    for y, name, how, blocks, colour, caption in rows:
        text(ax, 0.2, y + 0.38, name, size=10, weight="bold", ha="left")
        text(ax, 0.2, y + 0.02, how, size=8.4, color=MUTED, ha="left", va="top")
        start = 0
        for block in blocks:
            left, width = x0 + start * scale, block * scale
            if len(blocks) > 50:
                ax.add_patch(Rectangle((left, y), width, 0.5, fc=tint(colour, 0.55), ec="white", lw=0.35))
            else:
                ax.add_patch(Rectangle((left + 0.025, y), width - 0.05, 0.5, fc=tint(colour, 0.7), ec=colour, lw=1.4))
                text(ax, left + width / 2, y + 0.25, str(block), size=8.6)
                ax.plot(left + width - 0.03, y - 0.13, marker="^", ms=5, color=INK)
            start += block
        if len(blocks) > 50:
            ax.add_patch(Rectangle((x0, y), x1 - x0, 0.5, fc="none", ec=colour, lw=1.4))
        text(ax, x0, y - 0.36, caption, size=8.6, ha="left", color=INK)
    text(ax, x1, 0.05, "▲ une mise à jour des poids (un triangle par exemple en SGD : non dessinés)", size=8.2,
         color=MUTED, ha="right")
    return fig


# --- chapter 20 -------------------------------------------------------------------------------------------------------
@figure("ch20", "pile_couches.png")
def stack_of_layers():
    """§20.2: a deep network drawn as the sheet says, inputs at the bottom and outputs at the top, with what
    each level of the stack works on for an image (pixels, groups of pixels, parts of objects, whole objects).
    The sizes of the layers are arbitrary."""
    fig, ax = canvas(11.6, 6.6, 9.0)
    sizes = [8, 6, 6, 5, 3]
    ys = [0.75, 2.0, 3.25, 4.5, 5.75]
    centre, span = 5.3, 3.6
    positions = []
    for count, y in zip(sizes, ys):
        xs = np.linspace(centre - span / 2 * count / 8, centre + span / 2 * count / 8, count)
        positions.append([(x, y) for x in xs])
    for lower, upper in zip(positions, positions[1:]):
        for (xa, ya) in lower:
            for (xb, yb) in upper:
                ax.plot([xa, xb], [ya, yb], color=GRID, lw=0.6, zorder=1)
    for level, nodes in enumerate(positions):
        for (x, y) in nodes:
            if level == 0:
                ax.add_patch(Rectangle((x - 0.15, y - 0.15), 0.3, 0.3, fc=tint(MUTED, 0.7), ec=MUTED, lw=1.3, zorder=3))
            else:
                colour = ORANGE if level == len(positions) - 1 else BLUE
                ax.add_patch(Circle((x, y), 0.17, fc=tint(colour, 0.7), ec=colour, lw=1.5, zorder=3))
    left = 3.05
    text(ax, left, ys[0], "entrée", size=10, weight="bold", ha="right")
    text(ax, left, ys[4], "sortie", size=10, weight="bold", ha="right")
    ax.plot([left + 0.05, left - 0.1, left - 0.1, left + 0.05], [ys[1] - 0.3, ys[1] - 0.3, ys[3] + 0.3, ys[3] + 0.3],
            color=INK, lw=1.2)
    text(ax, left - 0.25, ys[2], "couches\ncachées", size=10, weight="bold", ha="right")
    arrow(ax, (0.55, ys[0] - 0.2), (0.55, ys[4] + 0.2), color=MUTED)
    text(ax, 0.75, ys[2] + 1.5, "plus haut :\nplus près\nde la sortie", size=8.4, color=MUTED, ha="left")
    right = 7.65
    notes = [
        ("les données brutes", "ici, les pixels d'une image"),
        ("la première couche", "voit des pixels"),
        ("une couche moyenne", "voit des groupes de pixels"),
        ("une couche haute", "voit des parties d'objets, puis des objets entiers"),
        ("la prédiction", "par exemple une valeur par classe"),
    ]
    for y, (head, detail) in zip(ys, notes):
        text(ax, right, y + 0.15, head, size=9.4, ha="left", weight="bold")
        text(ax, right, y - 0.17, detail, size=8.6, ha="left", color=MUTED)
    return fig


# --- chapter 23 -------------------------------------------------------------------------------------------------------
@figure("ch23", "mlp_reference.png")
def reference_mlp():
    """§23.6: the reference MLP read from top to bottom, with the shape of the tensor between two layers, what
    each layer learns (weights and biases, or nothing), and where the softmax is: in the loss, not in the
    model. Shapes only: the count of parameters is ✏️ 23.3."""
    fig, ax = canvas(11.4, 10.0, 8.8)
    cx, w, h = 4.3, 3.5, 0.62
    layers = [
        ("nn.Flatten()", "aplatit tout sauf l'axe des exemples", "une vue : rien à apprendre", MUTED),
        ("nn.Linear(784, 784)", "la couche cachée", "apprend des poids et des biais", BLUE),
        ("nn.ReLU()", "l'activation, une couche à part", "rien à apprendre", MUTED),
        ("nn.Linear(784, 10)", "un neurone par classe", "apprend des poids et des biais", BLUE),
    ]
    shapes = ["(N, 1, 28, 28)", "(N, 784)", "(N, 784)", "(N, 784)", "(N, 10)"]
    y = 9.6
    pill(ax, cx, y, shapes[0])
    text(ax, cx + 1.25, y, "un mini-batch de N images", size=8.8, ha="left", color=MUTED)
    tops = []
    for (name, role, learns, colour), shape in zip(layers, shapes[1:]):
        top = y - 0.55
        arrow(ax, (cx, y - 0.2), (cx, top), shrink=1)
        box(ax, cx - w / 2, top - h, w, h, name, color=colour, mono=True, size=9.6, weight="normal")
        text(ax, cx + w / 2 + 0.3, top - h / 2 + 0.14, role, size=9.0, ha="left")
        text(ax, cx + w / 2 + 0.3, top - h / 2 - 0.16, learns, size=8.4, ha="left", color=MUTED)
        tops.append(top)
        y = top - h - 0.55
        arrow(ax, (cx, top - h), (cx, y + 0.2), shrink=1)
        pill(ax, cx, y, shape)
    text(ax, cx + 0.85, y, "les logits : pas de softmax ici", size=8.8, ha="left", color=MUTED)
    bx = cx - w / 2 - 0.3
    ax.plot([bx + 0.12, bx, bx, bx + 0.12], [tops[0] + 0.05, tops[0] + 0.05, tops[-1] - h - 0.05, tops[-1] - h - 0.05],
            color=INK, lw=1.2)
    text(ax, bx - 0.2, (tops[0] + tops[-1] - h) / 2, "le modèle :\nnn.Sequential", size=9.4, ha="right", weight="bold")
    top = y - 0.55
    arrow(ax, (cx, y - 0.2), (cx, top), shrink=1)
    box(ax, cx - w / 2, top - h, w, h, "nn.CrossEntropyLoss()", color=ORANGE, mono=True, size=9.6, weight="normal")
    text(ax, cx + w / 2 + 0.3, top - h / 2 + 0.14, "fait elle-même la softmax", size=9.0, ha="left")
    text(ax, cx + w / 2 + 0.3, top - h / 2 - 0.16, "puis la moyenne sur le mini-batch", size=8.4, ha="left", color=MUTED)
    pill(ax, 0.95, top - h / 2, "(N,)")
    text(ax, 0.95, top - h / 2 + 0.42, "les labels :\ndes indices de classe", size=8.4, color=MUTED, va="bottom")
    arrow(ax, (1.4, top - h / 2), (cx - w / 2, top - h / 2), shrink=1)
    arrow(ax, (cx, top - h), (cx, top - h - 0.45), shrink=1)
    text(ax, cx, top - h - 0.62, "la loss : un seul nombre", size=9.2, weight="bold")
    return fig


@figure("ch23", "checkpoint.png")
def checkpoint():
    """§23.9: two files for two uses. To resume a training, a checkpoint with the five entries of the sheet;
    to use the model, the weights alone, with the code of the architecture and the preprocessing kept
    beside them. The entries of a ``state_dict`` are not listed (23.R1 counts them)."""
    fig, ax = canvas(13.2, 6.0, 10.5)
    # left: the checkpoint
    text(ax, 3.15, 5.72, "Pour reprendre un entraînement", size=11, weight="bold")
    box(ax, 0.25, 1.15, 5.8, 4.25, color=BLUE, fill=False, lw=1.8)
    text(ax, 0.45, 5.15, "checkpoint.pt", size=9.6, mono=True, ha="left", weight="bold")
    entries = [
        ('"model"', "les poids et les buffers, par nom", BLUE),
        ('"optimizer"', "les moments d'Adam, le learning rate", ORANGE),
        ('"epoch"', "où reprendre", MUTED),
        ('"torch_rng"', "le générateur aléatoire de PyTorch", MUTED),
        ('"loader_rng"', "celui qui mélange les mini-batches", MUTED),
    ]
    for i, (key, what, colour) in enumerate(entries):
        y = 4.25 - 0.72 * i
        box(ax, 0.45, y, 5.4, 0.58, color=colour, lw=1.2)
        text(ax, 0.62, y + 0.29, key, size=9.0, mono=True, ha="left")
        text(ax, 2.55, y + 0.29, what, size=8.8, ha="left")
    text(ax, 3.15, 0.72, "sans l'optimiseur, Adam repart de moments nuls ;", size=8.6, color=MUTED)
    text(ax, 3.15, 0.4, "sans les générateurs, l'ordre des mini-batches change", size=8.6, color=MUTED)
    ax.plot([6.6, 6.6], [0.3, 5.8], color=GRID, lw=1.0)
    # right: the weights alone, and what must travel with them
    text(ax, 9.95, 5.72, "Pour utiliser le modèle entraîné", size=11, weight="bold")
    steps = [
        ("model = make_mlp()", TEAL, "l'architecture : du code,", "make_mlp() et ses arguments", False),
        ("model.load_state_dict(…)", BLUE, "mlp_fashion.pt", "les poids et les buffers, par nom", True),
        ("model.eval()", None, "le mode prédiction", "", False),
        ("model(x)", YELLOW, "le prétraitement : μ, σ,", "les classes dans l'ordre", False),
    ]
    for i, (code, colour, head, detail, is_file) in enumerate(steps):
        y = 4.55 - 1.12 * i
        box(ax, 7.0, y, 2.95, 0.62, code, color=MUTED, mono=True, size=8.8, weight="normal", lw=1.2)
        if i:
            arrow(ax, (8.475, y + 1.12), (8.475, y + 0.62), shrink=1)
        if colour is None:
            text(ax, 10.25, y + 0.31, head, size=8.6, ha="left", color=MUTED)
            continue
        box(ax, 10.55, y - 0.1, 2.5, 0.82, color=colour, fill=not is_file, lw=1.8 if is_file else 1.2)
        text(ax, 11.8, y + 0.47, head, size=8.6 if not is_file else 9.0, mono=is_file, weight="bold" if is_file else "normal")
        text(ax, 11.8, y + 0.14, detail, size=8.0 if is_file else 8.6)
        arrow(ax, (10.55, y + 0.31), (9.95, y + 0.31), shrink=1, color=MUTED)
    text(ax, 9.95, 0.4, "trois choses à garder ensemble : le fichier de poids, le code, le prétraitement", size=8.6,
         color=MUTED)
    return fig


# --- chapter 27 -------------------------------------------------------------------------------------------------------
def _maps(ax, cx, cy, side, layers, colour):
    """A stack of ``layers`` offset squares of side ``side`` centred near (cx, cy): a block of feature maps."""
    step = 0.09
    for i in range(layers):
        shift = (i - (layers - 1) / 2) * step
        ax.add_patch(Rectangle((cx - side / 2 + shift, cy - side / 2 - shift), side, side, fc=tint(colour, 0.75),
                               ec=colour, lw=1.3, zorder=3 + i))


@figure("ch27", "dcgan.png")
def dcgan():
    """§27.6: a DCGAN for 32 × 32 colour images (an example made for this figure: not the MNIST network of
    ✏️ 27.1, and channel counts chosen here). The generator doubles the size three times with transposed
    convolutions (k = 4, s = 2, p = 1); the discriminator, drawn right to left under it, halves it three times
    with convolutions of the same settings. The labels are the rules of §27.6.1."""
    fig, ax = canvas(13.6, 7.4, 10.5)
    xs = [3.3, 5.9, 8.6, 11.6]
    sides = {4: 0.55, 8: 0.85, 16: 1.25, 32: 1.75}
    stages = [(256, 4, 4), (128, 8, 3), (64, 16, 2), (3, 32, 1)]
    yg, yd = 5.4, 1.75
    text(ax, 0.25, 7.12, "Le générateur G agrandit", size=11, weight="bold", ha="left", color=INK)
    text(ax, 0.25, 3.42, "Le discriminateur D réduit", size=11, weight="bold", ha="left", color=INK)
    # generator
    ax.add_patch(Rectangle((0.55, yg - 0.75), 0.22, 1.5, fc=tint(MUTED, 0.7), ec=MUTED, lw=1.3))
    text(ax, 0.66, yg - 1.0, "z : 100 nombres\ntirés au hasard", size=8.4, color=MUTED, va="top")
    for (channels, size, layers), x in zip(stages, xs):
        _maps(ax, x, yg, sides[size], layers, ORANGE)
        text(ax, x, yg - sides[size] / 2 - 0.32, f"{channels} × {size} × {size}", size=8.8, mono=True)
    arrow(ax, (0.85, yg), (xs[0] - 0.5, yg), shrink=1)
    text(ax, 1.85, yg + 0.42, "couche dense,\nremise en forme", size=8.4, va="bottom")
    text(ax, 1.85, yg - 0.2, "batchnorm, ReLU", size=8.0, color=MUTED, va="top")
    for i in range(3):
        a = xs[i] + sides[stages[i][1]] / 2 + 0.22
        b = xs[i + 1] - sides[stages[i + 1][1]] / 2 - 0.22
        arrow(ax, (a, yg), (b, yg), shrink=1)
        text(ax, (a + b) / 2, yg + 0.2, "convolution\ntransposée", size=8.4, va="bottom")
        text(ax, (a + b) / 2, yg - 0.2, "batchnorm, ReLU" if i < 2 else "tanh,\nsans batchnorm", size=8.0, color=MUTED,
             va="top")
    text(ax, xs[3], yg + sides[32] / 2 + 0.3, "une fausse image,\npixels dans [−1, 1]", size=8.6, va="bottom")
    # discriminator, right to left
    for (channels, size, layers), x in zip(stages, xs):
        _maps(ax, x, yd, sides[size], layers, BLUE)
        text(ax, x, yd - sides[size] / 2 - 0.32, f"{channels} × {size} × {size}", size=8.8, mono=True)
    for i in range(3, 0, -1):
        a = xs[i] - sides[stages[i][1]] / 2 - 0.22
        b = xs[i - 1] + sides[stages[i - 1][1]] / 2 + 0.22
        arrow(ax, (a, yd), (b, yd), shrink=1)
        text(ax, (a + b) / 2, yd + 0.2, "convolution", size=8.4, va="bottom")
        text(ax, (a + b) / 2, yd - 0.2, "Leaky ReLU,\nsans batchnorm" if i == 3 else "batchnorm,\nLeaky ReLU", size=8.0,
             color=MUTED, va="top")
    arrow(ax, (xs[0] - 0.5, yd), (0.95, yd), shrink=1)
    text(ax, 1.85, yd + 0.2, "aplatir,\ncouche dense", size=8.4, va="bottom")
    ax.add_patch(Circle((0.66, yd), 0.2, fc=tint(BLUE, 0.7), ec=BLUE, lw=1.4))
    text(ax, 0.66, yd - 0.42, "1 logit :\nvraie ou fausse ?", size=8.4, color=MUTED, va="top")
    # the image goes from G to D
    arrow(ax, (xs[3] + 1.25, yg - 0.3), (xs[3] + 1.25, yd + 0.3), rad=-0.0, color=MUTED, shrink=0)
    ax.plot([xs[3] + 0.98, xs[3] + 1.25], [yg - 0.3, yg - 0.3], color=MUTED, lw=1.4)
    ax.plot([xs[3] + 0.98, xs[3] + 1.25], [yd + 0.3, yd + 0.3], color=MUTED, lw=1.4)
    text(ax, xs[3] + 1.4, (yg + yd) / 2, "ou une\nvraie\nimage", size=8.4, color=MUTED, ha="left")
    text(ax, 6.9, 0.12, "partout : noyau 4, stride 2, padding 1 · ni pooling, ni couche dense cachée · "
                        "exemple en 32 × 32, nombres de canaux choisis pour le dessin", size=8.2, color=MUTED)
    return fig


# --- bonus B3 ---------------------------------------------------------------------------------------------------------
def _tokens(ax, xs, y, words, *, colour=MUTED, width=0.78, highlight=None, size=8.4):
    for i, (x, word) in enumerate(zip(xs, words)):
        edge = ORANGE if highlight is not None and i in highlight else colour
        ax.add_patch(FancyBboxPatch((x - width / 2, y - 0.2), width, 0.4, boxstyle="round,pad=0,rounding_size=0.06",
                                    fc=tint(edge, 0.8) if edge != MUTED else "white", ec=edge, lw=1.2))
        text(ax, x, y, word, size=size, mono=True)


def _links(ax, lower, upper, y0, y1, allowed, colour):
    for i, xu in enumerate(upper):
        for j, xl in enumerate(lower):
            if allowed(i, j):
                ax.plot([xl, xu], [y0, y1], color=colour, lw=1.0, alpha=0.75, solid_capstyle="round")
    for x in lower:
        ax.add_patch(Circle((x, y0), 0.06, fc=colour, ec="none", zorder=3))
    for x in upper:
        ax.add_patch(Circle((x, y1), 0.06, fc=colour, ec="none", zorder=3))


@figure("b3", "familles.png")
def transformer_families():
    """203.7: the three families as « who sees whom ». Encoder: every position reads both sides and a masked
    token is found again; decoder: every position reads its left only and predicts the next token;
    encoder-decoder: a causal decoder that also reads the output of the encoder (cross-attention). The
    sentences are toy examples made for the figure."""
    fig, ax = canvas(14.6, 6.1, 10.5)
    y_in, y0, y1, y_out = 1.55, 1.95, 3.55, 3.95
    # encoder
    xs = [0.75 + 0.95 * i for i in range(4)]
    text(ax, 2.18, 5.8, "Encodeur seul (BERT)", size=11, weight="bold")
    _tokens(ax, xs, y_in, ["le", "chat", "[MASK]", "ici"], highlight={2})
    _links(ax, xs, xs, y0, y1, lambda i, j: True, BLUE)
    _tokens(ax, xs, y_out, ["vec.", "vec.", "dort", "vec."], highlight={2})
    text(ax, 2.18, 5.15, "sans masque causal :\nchaque position lit les deux côtés", size=8.8)
    text(ax, 2.18, 0.72, "objectif : retrouver les tokens masqués\nusage : comprendre (classer, chercher)", size=8.6,
         color=MUTED)
    # decoder
    xs = [5.55 + 0.95 * i for i in range(4)]
    text(ax, 6.98, 5.8, "Décodeur seul (GPT)", size=11, weight="bold")
    _tokens(ax, xs, y_in, ["le", "chat", "dort", "ici"])
    _links(ax, xs, xs, y0, y1, lambda i, j: j <= i, ORANGE)
    _tokens(ax, xs, y_out, ["chat", "dort", "ici", "."], colour=ORANGE)
    text(ax, 6.98, 5.15, "masque causal :\nchaque position ne lit que sa gauche", size=8.8)
    text(ax, 6.98, 0.72, "objectif : le token suivant, à chaque position\nusage : générer (chat, code, tout par le prompt)",
         size=8.6, color=MUTED)
    # encoder-decoder
    text(ax, 11.95, 5.8, "Encodeur-décodeur (T5)", size=11, weight="bold")
    xe = [9.95 + 0.78 * i for i in range(3)]
    xd = [12.45 + 0.78 * i for i in range(3)]
    _tokens(ax, xe, y_in, ["the", "cat", "sleeps"], width=0.7, size=7.8)
    _links(ax, xe, xe, y0, y1, lambda i, j: True, BLUE)
    _tokens(ax, xd, y_in, ["<s>", "le", "chat"], width=0.7, size=7.8)
    _links(ax, xd, xd, y0, y1, lambda i, j: j <= i, ORANGE)
    _tokens(ax, xd, y_out, ["le", "chat", "dort"], colour=ORANGE, width=0.7, size=7.8)
    arrow(ax, (xe[1], y1 + 0.12), (xd[0] - 0.25, (y0 + y1) / 2 + 0.25), color=TEAL, rad=-0.35, lw=2.2, scale=14)
    text(ax, xe[1], y1 + 0.6, "attention croisée : le décodeur\nlit la sortie de l'encodeur", size=8.4, color=INK)
    text(ax, 10.73, y_in - 0.42, "l'entrée", size=8.2, color=MUTED)
    text(ax, 13.23, y_in - 0.42, "la sortie, en cours", size=8.2, color=MUTED)
    text(ax, 11.95, 5.15, "un encodeur sans masque,\nun décodeur causal", size=8.8)
    text(ax, 11.95, 0.72, "objectif : réécrire un texte en un autre\nusage : traduire, résumer, transcrire", size=8.6,
         color=MUTED)
    for x in (4.6, 9.2):
        ax.plot([x, x], [0.4, 5.95], color=GRID, lw=1.0)
    text(ax, 0.2, y_in, "entrée", size=8.2, color=MUTED, ha="left", rotation=90)
    text(ax, 0.2, y_out, "sortie", size=8.2, color=MUTED, ha="left", rotation=90)
    text(ax, 7.3, 0.12, "un trait : la position du haut lit la position du bas, à travers les blocs  ·  vec. : le vecteur d'un token", size=8.2,
         color=MUTED)
    return fig


# --- bonus B4 ---------------------------------------------------------------------------------------------------------
@figure("b4", "trois_etapes.png")
def three_stages():
    """204.1: the three stages that make a chat assistant, as a sawtooth: what each stage is fed (top) and the
    model that comes out of it (bottom). Names and orders of magnitude are those of the sheet."""
    fig, ax = canvas(14.2, 5.3, 10.5)
    models = [
        (0.2, "des poids\ntirés au hasard", "", MUTED),
        (3.75, "modèle de base", "continue un texte\nex. SmolLM2-135M", BLUE),
        (7.3, "modèle instruct", "suit une consigne\nex. SmolLM2-135M-Instruct", ORANGE),
        (10.85, "le même, aligné", "préfère les réponses que\ndes humains jugent meilleures", TEAL),
    ]
    stages = [
        (1.925, "1 · pré-entraînement", "des milliers de milliards de tokens\nune seule tâche : le token suivant"),
        (5.475, "2 · fine-tuning supervisé (SFT)", "des milliers de paires\n« consigne, bonne réponse »"),
        (9.025, "3 · alignement (RLHF ou DPO)", "des réponses comparées\npar des annotateurs"),
    ]
    mw, mh, sw, sh = 3.1, 1.25, 3.2, 1.2
    ym, ys = 0.95, 3.55
    for x, name, detail, colour in models:
        if detail:
            box(ax, x, ym, mw, mh, name, detail.split("\n"), color=colour, size=10)
        else:
            box(ax, x, ym, mw, mh, color=colour, fill=False, ls="--", lw=1.2)
            text(ax, x + mw / 2, ym + mh / 2, name, size=9.2, color=MUTED)
    for x, name, detail in stages:
        box(ax, x, ys, sw, sh, name, detail.split("\n"), color=MUTED, fill=False, size=9.6, lw=1.2)
    for (xm, *_), (xs, *_) in zip(models, stages):
        arrow(ax, (xm + mw / 2 + 0.2, ym + mh), (xs + sw / 2 - 0.55, ys), shrink=3)
        arrow(ax, (xs + sw / 2 + 0.55, ys), (xm + 3.55 + mw / 2 - 0.2, ym + mh), shrink=3)
    text(ax, 7.1, 5.05, "ce que l'étape reçoit", size=8.6, color=MUTED)
    text(ax, 7.1, 0.52, "un modèle de chat : un modèle instruct entraîné sur des conversations à rôles "
                        "(système, utilisateur, assistant), marqués par des tokens spéciaux", size=8.8)
    text(ax, 7.1, 0.16, "le modèle qui en sort", size=8.6, color=MUTED)
    return fig


# --- bonus B9 ---------------------------------------------------------------------------------------------------------
@figure("b9", "ab_test.png")
def ab_test():
    """209.5: the protocol of an online A/B test read left to right: what is written before the start, the
    random split by user (40 dots, 20 and 20, shuffled with seed 9), two whole weeks during which nobody decides,
    one analysis at the date fixed in advance, and the two questions of the decision."""
    fig, ax = canvas(14.2, 5.9, 10.5)
    box(ax, 0.2, 0.75, 3.3, 4.2, color=MUTED, fill=False, lw=1.3)
    text(ax, 1.85, 4.62, "Écrit avant de lancer", size=10, weight="bold")
    plan = ["1 · l'hypothèse", "2 · la métrique principale\n     et le plus petit écart qui compte",
            "3 · les métriques de garde\n     et leur limite", "4 · la taille et la durée", "5 · l'analyse : quel test, quand"]
    y = 4.1
    for line in plan:
        text(ax, 0.4, y, line, size=8.6, ha="left", va="top")
        y -= 0.42 + 0.3 * line.count("\n")
    # users
    rng = np.random.default_rng(9)
    group = rng.permutation(np.array([0] * 20 + [1] * 20))
    k = 0
    for row in range(8):
        for col in range(5):
            colour = BLUE if group[k] == 0 else ORANGE
            ax.plot(4.15 + 0.3 * col, 1.75 + 0.3 * row, marker="o" if group[k] == 0 else "s", ms=6.2, color=colour)
            k += 1
    text(ax, 4.75, 4.45, "les utilisateurs,\nrépartis au hasard", size=8.8)
    text(ax, 4.75, 1.2, "par utilisateur,\npas par visite", size=8.4, color=MUTED)
    # the two arms over two weeks
    x0, x1 = 6.35, 10.55
    for yb, colour, name, marker in ((3.45, BLUE, "A : le modèle actuel", "o"), (2.15, ORANGE, "B : le nouveau modèle", "s")):
        ax.add_patch(Rectangle((x0, yb), x1 - x0, 0.62, fc=tint(colour, 0.78), ec=colour, lw=1.4))
        ax.plot(x0 + 0.28, yb + 0.31, marker=marker, ms=6.2, color=colour)
        text(ax, x0 + 0.5, yb + 0.31, name, size=9.2, ha="left")
        arrow(ax, (5.6, 2.95), (x0, yb + 0.31), shrink=2, color=MUTED)
    text(ax, x0, 4.45, "50 % et 50 % : un groupe à 52 %\nsignale un bug de répartition", size=8.4, color=MUTED, ha="left")
    day = (x1 - x0) / 14
    ax.plot([x0, x1], [1.6, 1.6], color=INK, lw=1.0)
    for d in range(15):
        ax.plot([x0 + d * day] * 2, [1.53 if d % 7 else 1.42, 1.6], color=INK, lw=1.0)
    text(ax, x0 + 3.5 * day, 1.28, "semaine 1", size=8.2, color=MUTED)
    text(ax, x0 + 10.5 * day, 1.28, "semaine 2", size=8.2, color=MUTED)
    text(ax, (x0 + x1) / 2, 0.82, "un nombre entier de semaines ;\nregarder chaque soir et s'arrêter à p < 0,05 fausse le test",
         size=8.4, color=MUTED)
    ax.plot([x1, x1], [1.6, 4.85], color=INK, lw=1.4, ls=(0, (4, 2)))
    text(ax, x1, 4.98, "une seule analyse, à la date fixée", size=8.8, weight="bold", va="bottom")
    # decision
    box(ax, 11.15, 3.3, 2.85, 1.05, "la métrique principale", ["l'écart, avec son intervalle"], color=TEAL, size=9.2)
    box(ax, 11.15, 1.95, 2.85, 1.05, "les métriques de garde", ["dans leur limite ?"], color=YELLOW, size=9.2)
    arrow(ax, (x1, 3.76), (11.15, 3.83), shrink=2, color=MUTED)
    arrow(ax, (x1, 2.46), (11.15, 2.47), shrink=2, color=MUTED)
    text(ax, 12.575, 1.3, "on déploie B seulement\nsi les deux le permettent", size=8.8, weight="bold")
    text(ax, 12.575, 4.62, "La décision", size=10, weight="bold")
    return fig


# --- bonus B10 --------------------------------------------------------------------------------------------------------
@figure("b10", "ordre_logique.png")
def logical_order():
    """210.2: the grouped query of the sheet (with a LIMIT added) as it is written, on the left, and the order
    in which its clauses run, on the right. The lines that join them cross: SELECT is written first and runs
    fifth. No data: ✏️ B10.1 runs such queries by hand."""
    fig, ax = canvas(13.6, 5.7, 10.2)
    written = [
        ("SELECT", "rayon, COUNT(*) AS n, AVG(prix) AS prix_moyen", 5),
        ("FROM", "catalogue", 1),
        ("WHERE", "stock > 0", 2),
        ("GROUP BY", "rayon", 3),
        ("HAVING", "COUNT(*) >= 3", 4),
        ("ORDER BY", "prix_moyen DESC", 6),
        ("LIMIT", "5", 7),
    ]
    steps = {
        1: ("FROM", "la table, et les jointures"),
        2: ("WHERE", "les lignes gardées : pas encore d'agrégat"),
        3: ("GROUP BY", "les groupes"),
        4: ("HAVING", "les groupes gardés"),
        5: ("SELECT", "les colonnes calculées et leurs alias"),
        6: ("ORDER BY", "le tri, qui connaît les alias"),
        7: ("LIMIT", "les premières lignes"),
    }
    text(ax, 0.3, 5.4, "L'ordre où on l'écrit", size=11, weight="bold", ha="left")
    text(ax, 8.1, 5.4, "L'ordre où la base l'exécute", size=11, weight="bold", ha="left")
    gap = 0.66
    left_end, right_start = 6.55, 8.1
    for i, (keyword, rest, rank) in enumerate(written):
        y = 4.75 - gap * i
        colour = ORANGE if keyword == "SELECT" else MUTED
        text(ax, 0.3, y, keyword, size=9.4, mono=True, ha="left", weight="bold", color=INK)
        text(ax, 1.55, y, rest, size=9.0, mono=True, ha="left", color=INK)
        yr = 4.75 - gap * (rank - 1)
        arrow(ax, (left_end, y), (right_start - 0.42, yr), color=colour, lw=2.0 if keyword == "SELECT" else 1.1,
              scale=11, shrink=0)
    for rank, (keyword, what) in steps.items():
        y = 4.75 - gap * (rank - 1)
        colour = ORANGE if keyword == "SELECT" else MUTED
        ax.add_patch(Circle((right_start - 0.18, y), 0.19, fc=tint(colour, 0.7), ec=colour, lw=1.3))
        text(ax, right_start - 0.18, y, str(rank), size=8.8, weight="bold")
        text(ax, right_start + 0.2, y, keyword, size=9.4, mono=True, ha="left", weight="bold")
        text(ax, right_start + 1.5, y, what, size=8.8, ha="left", color=INK)
    text(ax, 6.8, 0.2, "SELECT s'écrit en premier et s'exécute cinquième ; WHERE passe avant les groupes : il ne voit pas les agrégats",
         size=8.6, color=MUTED)
    return fig


@figure("b10", "index_scan_search.png")
def index_scan_search():
    """210.7: the same search, « customer_id = 42 », in an INVENTED table of 27 orders (27 distinct customers
    drawn with seed 3, in insertion order). Without an index the base reads the 27 rows (SCAN); with an
    index, a sorted copy of the column kept as a tree with 3 keys per page, it reads 3 pages, then one row
    (SEARCH). Not the numbers of the ✋ (200 keys per page) nor of 🧮 B10.5 (50 million rows)."""
    rng = np.random.default_rng(3)
    others = rng.choice([v for v in range(1, 100) if v != 42], size=26, replace=False)
    keys = np.sort(np.append(others, 42))
    table = rng.permutation(keys)
    target = 42
    cw, x0 = 0.44, 0.95
    fig, ax = canvas(13.6, 7.6, 10.5)

    def strip(y, read_all):
        for i, value in enumerate(table):
            hit = value == target
            colour = ORANGE if (hit or read_all) else MUTED
            ax.add_patch(Rectangle((x0 + i * cw, y), cw, 0.46, fc=tint(ORANGE, 0.25) if hit else
                                   (tint(ORANGE, 0.82) if read_all else "white"), ec=colour, lw=1.6 if hit else 0.9,
                                   zorder=4 if hit else 2))
            text(ax, x0 + (i + 0.5) * cw, y + 0.23, str(value), size=7.8, mono=True, zorder=5,
                 weight="bold" if hit else "normal")

    text(ax, 0.3, 7.3, "Sans index : SCAN", size=11, weight="bold", ha="left")
    strip(6.3, True)
    text(ax, x0, 5.98, "la table orders, colonne customer_id, dans l'ordre d'insertion", size=8.4, color=MUTED, ha="left")
    text(ax, x0 + 27 * cw, 7.02, "27 lignes lues pour en trouver une", size=9.2, ha="right", weight="bold")

    text(ax, 0.3, 5.25, "Avec un index sur customer_id : SEARCH", size=11, weight="bold", ha="left")
    leaf_w, leaf_gap = 3 * cw, 0.0
    leaves = [keys[3 * i:3 * i + 3] for i in range(9)]
    leaf_x = [x0 + i * (leaf_w + leaf_gap) for i in range(9)]
    hit_leaf = next(i for i, leaf in enumerate(leaves) if target in leaf)
    hit_mid = hit_leaf // 3
    y_root, y_mid, y_leaf, y_table = 4.3, 3.25, 2.2, 0.75

    def page(x, y, values, hot, w=None):
        w = w or cw * len(values)
        cell = w / len(values)
        for i, value in enumerate(values):
            ax.add_patch(Rectangle((x + i * cell, y), cell, 0.46, fc=tint(ORANGE, 0.78) if hot else tint(BLUE, 0.86),
                                   ec=ORANGE if hot else BLUE, lw=1.5 if hot else 1.0, zorder=3 if hot else 2))
            text(ax, x + (i + 0.5) * cell, y + 0.23, str(value), size=7.8, mono=True, zorder=5,
                 weight="bold" if value == target and y == y_leaf else "normal")

    mid_x = []
    for m in range(3):
        centre = (leaf_x[3 * m] + leaf_x[3 * m + 2] + leaf_w) / 2
        seps = [f"< {leaves[3 * m + 1][0]}", f"< {leaves[3 * m + 2][0]}", "≥"]
        seps[2] = f"≥ {leaves[3 * m + 2][0]}"
        page(centre - 1.35, y_mid, seps, m == hit_mid, w=2.7)
        mid_x.append(centre)
        for leaf in range(3):
            i = 3 * m + leaf
            hot = i == hit_leaf
            ax.plot([centre - 0.9 + 0.9 * leaf, leaf_x[i] + leaf_w / 2], [y_mid, y_leaf + 0.46],
                    color=ORANGE if hot else GRID, lw=2.0 if hot else 1.0, zorder=1)
    for i, leaf in enumerate(leaves):
        page(leaf_x[i] + 0.03, y_leaf, list(leaf), i == hit_leaf, w=leaf_w - 0.06)
    root_c = mid_x[1]
    page(root_c - 1.35, y_root, [f"< {leaves[3][0]}", f"< {leaves[6][0]}", f"≥ {leaves[6][0]}"], True, w=2.7)
    for m in range(3):
        hot = m == hit_mid
        ax.plot([root_c - 0.9 + 0.9 * m, mid_x[m]], [y_root, y_mid + 0.46], color=ORANGE if hot else GRID,
                lw=2.0 if hot else 1.0, zorder=1)
    text(ax, x0 + 27 * cw, y_root + 0.23, "l'index : les mêmes clés, triées,\nrangées en arbre (3 clés par page)",
         size=8.4, color=MUTED, ha="right")
    text(ax, x0 - 0.12, y_root + 0.23, "page 1", size=8.2, color=MUTED, ha="right")
    text(ax, x0 - 0.12, y_mid + 0.23, "page 2", size=8.2, color=MUTED, ha="right")
    text(ax, x0 - 0.12, y_leaf + 0.23, "page 3", size=8.2, color=MUTED, ha="right")
    strip(y_table, False)
    key_i = hit_leaf * 3 + int(np.where(leaves[hit_leaf] == target)[0][0])
    row_i = int(np.where(table == target)[0][0])
    arrow(ax, (x0 + (key_i + 0.5) * cw, y_leaf), (x0 + (row_i + 0.5) * cw, y_table + 0.5), color=ORANGE, lw=2.0,
          shrink=1)
    text(ax, x0, y_table - 0.32, "la table, inchangée : chaque clé de l'index dit où est sa ligne", size=8.4, color=MUTED,
         ha="left")
    text(ax, x0 + 27 * cw, 5.25, "3 pages de l'index, puis 1 ligne", size=9.2, ha="right", weight="bold")
    return fig


# --- bonus B11 --------------------------------------------------------------------------------------------------------
def _normalize(answer: str) -> list[str]:
    """The SQuAD convention of 211.1: lower case, no punctuation, no English article, single spaces."""
    lowered = answer.lower()
    cleaned = "".join(ch for ch in lowered if ch not in set(string.punctuation))
    cleaned = re.sub(r"\b(a|an|the)\b", " ", cleaned)
    return cleaned.split()


def _token_f1(answer: list[str], reference: list[str]) -> float:
    common = sum((Counter(answer) & Counter(reference)).values())
    if common == 0:
        return 0.0
    precision, recall = common / len(answer), common / len(reference)
    return 2 * precision * recall / (precision + recall)


@figure("b11", "mots_pas_sens.png")
def words_not_meaning():
    """211.1: the three answers of the sheet to « Qui a écrit la lettre ? » (reference « the governess »),
    normalized and cut into tokens; the tokens shared with the reference are filled. Exact match, token F1
    and « contains the answer » are computed here, next to what a reader would say. Not the answers of
    ✏️ B11.1 (the Red Lion inn)."""
    reference = _normalize("the governess")
    rows = [
        ("the woman who taught the children", True, "une paraphrase"),
        ("the mother of the governess", False, "avec les mots de la référence"),
        ("As Watson notes, the letter was written by the governess herself.", True, "noyée dans une phrase"),
    ]
    scored = []
    for answer, right, kind in rows:
        tokens = _normalize(answer)
        scored.append((answer, tokens, right, kind, int(tokens == reference), _token_f1(tokens, reference),
                       " ".join(reference) in " ".join(tokens)))
    assert scored[0][5] == 0 and abs(scored[1][5] - 0.5) < 1e-12 and scored[2][4] == 0      # the values of 211.1
    assert abs(scored[2][5] - 0.2) < 1e-12 and [row[4] for row in scored] == [0, 0, 0]

    fig, ax = canvas(14.4, 5.4, 10.5)
    text(ax, 0.3, 5.1, "Question : « Qui a écrit la lettre ? »      référence : « the governess », normalisée en",
         size=9.4, ha="left")
    ax.add_patch(FancyBboxPatch((8.42, 4.92), 1.38, 0.36, boxstyle="round,pad=0,rounding_size=0.06",
                                fc=tint(TEAL, 0.6), ec=TEAL, lw=1.3))
    text(ax, 9.11, 5.1, "governess", size=8.6, mono=True)
    cols = {"EM": 9.4, "F1": 10.3, "contient": 11.35, "pour un lecteur": 13.05}
    for name, x in cols.items():
        text(ax, x, 4.35, name, size=9.0, weight="bold")
    text(ax, 0.3, 4.35, "la réponse, puis ses tokens après normalisation", size=9.0, weight="bold", ha="left")
    ax.plot([0.3, 14.1], [4.12, 4.12], color=GRID, lw=1.0)
    for i, (answer, tokens, right, kind, em, f1, contains) in enumerate(scored):
        y = 3.25 - 1.3 * i
        text(ax, 0.3, y + 0.42, f"« {answer} »", size=8.8, ha="left", style="italic", color=MUTED)
        x = 0.3
        for token in tokens:
            width = 0.108 * len(token) + 0.22
            shared = token in reference
            ax.add_patch(FancyBboxPatch((x, y - 0.3), width, 0.36, boxstyle="round,pad=0,rounding_size=0.06",
                                        fc=tint(TEAL, 0.6) if shared else "white", ec=TEAL if shared else MUTED,
                                        lw=1.3 if shared else 0.9))
            text(ax, x + width / 2, y - 0.12, token, size=8.4, mono=True)
            x += width + 0.08
        text(ax, cols["EM"], y - 0.12, str(em), size=10)
        text(ax, cols["F1"], y - 0.12, fr(f1, 2), size=10, weight="bold")
        text(ax, cols["contient"], y - 0.12, "oui" if contains else "non", size=10)
        text(ax, cols["pour un lecteur"], y + 0.02, "juste" if right else "fausse", size=10, weight="bold",
             color=GOOD if right else BAD)
        text(ax, cols["pour un lecteur"], y - 0.3, kind, size=8.0, color=MUTED)
        if i < 2:
            ax.plot([0.3, 14.1], [y - 0.62, y - 0.62], color=GRID, lw=0.7)
    text(ax, 7.2, -0.22, "case pleine : un token partagé avec la référence  ·  EM : exact match  ·  "
                        "contient : la référence apparaît en mots entiers", size=8.2, color=MUTED)
    return fig


@figure("b11", "juste_fidele.png")
def right_and_faithful():
    """211.4: right and faithful are two different questions; the four cases of the sheet in a two by two
    grid (right or wrong against the reference, justified or not by the passages given to the generator)."""
    fig, ax = canvas(11.0, 5.5, 8.6)
    x0, y0, w, h = 2.9, 0.45, 3.9, 1.95
    text(ax, x0 + w / 2, 4.95, "la réponse est juste", size=10, weight="bold")
    text(ax, x0 + 1.5 * w + 0.15, 4.95, "la réponse est fausse", size=10, weight="bold")
    text(ax, x0 - 0.2, y0 + 1.5 * h + 0.15, "fidèle :\nles passages\nla justifient", size=9.6, weight="bold", ha="right")
    text(ax, x0 - 0.2, y0 + 0.5 * h, "pas fidèle :\nrien dans\nles passages", size=9.6, weight="bold", ha="right")
    cells = [
        (0, 1, TEAL, "ce qu'on veut", "chaque affirmation se retrouve\ndans un passage :\nl'utilisateur peut vérifier"),
        (1, 1, YELLOW, "fidèle sans être juste", "le passage fourni était faux,\net le modèle l'a suivi"),
        (0, 0, YELLOW, "juste sans être fidèle", "le modèle la savait par cœur,\nou il a deviné : l'utilisateur\nne peut pas vérifier"),
        (1, 0, ORANGE, "ni l'un ni l'autre", "une réponse inventée,\nprésentée comme un fait :\nune hallucination"),
    ]
    for col, row, colour, head, detail in cells:
        x, y = x0 + col * (w + 0.15), y0 + row * (h + 0.15)
        box(ax, x, y, w, h, color=colour, lw=1.5)
        text(ax, x + w / 2, y + h - 0.38, head, size=10, weight="bold")
        text(ax, x + w / 2, y + h / 2 - 0.28, detail, size=8.8)
    return fig


# --- the command line ---------------------------------------------------------------------------------------------------
def draw(*chapters: str, quiet: bool = False) -> list[Path]:
    """Draw the diagrams of the chapters named (all of them without a name); returns the files written."""
    unknown = [c for c in chapters if c not in FOLDERS]
    if unknown:
        raise SystemExit(f"unknown chapter {unknown}; chapters with diagrams: {', '.join(FOLDERS)}")
    written = []
    for chapter, name, function in REGISTRY:
        if chapters and chapter not in chapters:
            continue
        path = ROOT / "chapitres" / FOLDERS[chapter] / "figures" / name
        written.append(wbf.save(function(), path, quiet=quiet))
    return written


def main(argv: list[str] | None = None) -> int:
    args = sys.argv[1:] if argv is None else argv
    if "--list" in args:
        for chapter, name, function in REGISTRY:
            print(f"{chapter:<5} {name:<30} {function.__doc__.split(':')[0].strip()}")
        return 0
    draw(*[a.lower() for a in args])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
