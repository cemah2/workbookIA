"""The animations and the new figures of chapter 21 (V6, session 80), called by figures_ch21.py (used by Claude).

- ``anim_noyau_glisse.gif`` (A5-01): a 3 × 3 kernel (+1 on its middle row, −1 on the two others: a short horizontal
  white line on black) slides over a 7 × 7 binary image; at each position its nine products are written in the
  window (+1 in blue, −1 in orange, 0 in grey) and their sum fills the next cell of the 5 × 5 output map;
- ``anim_champ_recepteur.gif`` (A5-03): the 1-D stack of the former static figure (input 16, conv 5, pool 2/2,
  conv 3); one cell of the last layer, then the cells it depends on light up one layer at a time (1 → 3 → 6 → 10),
  then its right-hand neighbour: the same 10 cells, shifted by the jump (1 × 2 = 2 input cells);
- ``anim_tampon.gif`` (A5-14): a transposed convolution of stride 2 seen as stamps: each pixel of a 3 × 3 input,
  in turn, adds its copy of the kernel to the output with its corner at (2i, 2j); the cells count the stamps that
  cover them; with a 3 × 3 kernel the counts alternate 1, 2, 4 (a checkerboard), with a 4 × 4 kernel the inside is
  uniform;
- ``anim_filtres_apprennent.gif`` (A5-15): twelve 5 × 5 filters of a small CNN trained here on Fashion-MNIST
  (deterministic, CPU, one thread), from their random start to edge and stripe detectors, with the loss so far;
- ``neurone_couche.png`` (A5-21): from the neuron to the layer in three vignettes (a neuron on the three channels
  of one pixel; the same neuron copied on every pixel, its weights shared; the neuron widened to 3 × 3 × 3 = 27
  inputs on a core of the image);
- ``fgsm_trois.png`` (A5-26): one image, three versions (x, the perturbation ε·sign(∇ₓL) magnified, x + perturbation)
  with the ten probabilities of the small CNN under each; no panel of random noise (it would give away the 🔮 of
  21.29);
- ``stride_pooling.png`` (A5-48): the former figure of chapter 24 (stride 1 then pooling against stride 2), drawn here so
  that the question is answered where it is asked;
- ``anki_*.png``: the images of the « image » flashcards, without the answer written on them.

None of them uses the numbers of an exercise of the chapter (✏️ 21.2: a 5 × 5 image and a Sobel kernel; ✏️ 21.5:
3 × 3 stacks; ✏️ 21.6: a 2 × 2 input; 🔬 21.25: 8 filters 3 × 3; 📦 21.29: ε in 0, 0.02, 0.05, 0.1, 0.2).
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from wb import anim  # noqa: E402
from wb import plot as wbplot  # noqa: E402

OUT = ROOT / "chapitres" / "ch21_cnn" / "figures"
C = wbplot.CATEGORICAL
BLUE, ORANGE, TEAL, YELLOW = C[0], C[1], C[2], C[3]
INK, MUTED = wbplot.TEXT, wbplot.TEXT_MUTED
GREY = "#c4c3bf"
LIGHT = "#f2f2f0"
DPI = 110


def num(value: float, digits: int = 2) -> str:
    """A number the French way: 0,25 ; −1 ; 2."""
    text = f"{value:.{digits}f}"
    if "." in text:
        text = text.rstrip("0").rstrip(".")
    if text in ("-0", ""):
        text = "0"
    return text.replace(".", ",").replace("-", "−")


def save(fig, name: str) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / name, dpi=DPI, bbox_inches="tight", metadata={"Software": None})
    plt.close(fig)


def _cell_axes(ax, n_rows: int, n_cols: int) -> None:
    ax.set_xlim(-0.5, n_cols - 0.5)
    ax.set_ylim(n_rows - 0.5, -0.5)
    ax.set_aspect("equal")
    ax.axis("off")


# ------------------------------------------------------------------ 1. the kernel that slides (A5-01)
IMAGE_7 = np.array([
    [0, 0, 0, 0, 0, 0, 0],
    [0, 1, 1, 1, 0, 0, 0],
    [0, 0, 0, 0, 0, 1, 0],
    [0, 0, 0, 0, 0, 1, 0],
    [1, 1, 1, 1, 0, 1, 0],
    [0, 0, 0, 0, 0, 0, 0],
    [0, 0, 1, 1, 1, 1, 1],
])
KERNEL_LINE = np.array([[-1, -1, -1], [1, 1, 1], [-1, -1, -1]])       # a short horizontal white line on black


def correlate(image: np.ndarray, kernel: np.ndarray) -> np.ndarray:
    kh, kw = kernel.shape
    out = np.zeros((image.shape[0] - kh + 1, image.shape[1] - kw + 1), dtype=int)
    for i in range(out.shape[0]):
        for j in range(out.shape[1]):
            out[i, j] = int((image[i:i + kh, j:j + kw] * kernel).sum())
    return out


def anim_noyau_glisse() -> anim.GifInfo:
    output = correlate(IMAGE_7, KERNEL_LINE)
    positions = [(i, j) for i in range(5) for j in range(5)]
    cmap = wbplot.sequential_cmap()          # the higher the score, the darker the blue of the +1 weights

    def setup(fig):
        axes = fig.subplots(1, 3, width_ratios=[7, 3.2, 5])
        fig.suptitle("Le noyau 3 × 3 glisse sur l'image 7 × 7 : chaque position donne une case de la carte 5 × 5",
                     fontsize=10.5)
        fig.get_layout_engine().set(rect=(0, 0.1, 1, 0.9))
        return axes

    def draw(axes, t):
        a_img, a_ker, a_out = axes
        i, j = positions[t]
        # the image: black (0) and white (1) pixels, written 0 / 1
        _cell_axes(a_img, 7, 7)
        for r in range(7):
            for c in range(7):
                inside = i <= r < i + 3 and j <= c < j + 3
                face = "white" if IMAGE_7[r, c] else "#3b3a37"
                a_img.add_patch(Rectangle((c - 0.5, r - 0.5), 1, 1, fc=face, ec=GREY, lw=0.8))
                if inside:
                    prod = int(IMAGE_7[r, c] * KERNEL_LINE[r - i, c - j])
                    color = BLUE if prod > 0 else ORANGE if prod < 0 else MUTED
                    a_img.text(c, r, num(prod, 0) if prod else "0", ha="center", va="center", fontsize=10,
                               fontweight="bold", color=color,
                               bbox=dict(boxstyle="round,pad=0.12", fc="white", ec="none", alpha=0.92))
        a_img.add_patch(Rectangle((j - 0.5, i - 0.5), 3, 3, fill=False, ec=ORANGE, lw=3))
        a_img.set_title("image (noir 0, blanc 1)\net les 9 produits", fontsize=9.5)
        # the kernel
        _cell_axes(a_ker, 3, 3)
        for r in range(3):
            for c in range(3):
                w = KERNEL_LINE[r, c]
                a_ker.add_patch(Rectangle((c - 0.5, r - 0.5), 1, 1, fc="#dfeaf8" if w > 0 else "#fbe1d6", ec=INK,
                                          lw=0.8))
                a_ker.text(c, r, ("+1" if w > 0 else "−1"), ha="center", va="center", fontsize=11,
                           color=BLUE if w > 0 else ORANGE, fontweight="bold")
        a_ker.set_title("noyau 3 × 3\n(trait horizontal)", fontsize=9.5, color=INK)
        # the output map, filled up to t
        _cell_axes(a_out, 5, 5)
        for k, (r, c) in enumerate(positions):
            if k <= t:
                v = output[r, c]
                a_out.add_patch(Rectangle((c - 0.5, r - 0.5), 1, 1, fc=cmap(0.05 + 0.85 * (v + 6) / 9), ec=GREY,
                                          lw=0.8))
                a_out.text(c, r, num(v, 0), ha="center", va="center", fontsize=10.5,
                           color="white" if v >= 2 else INK, fontweight="bold" if v == 3 else "normal")
            else:
                a_out.add_patch(Rectangle((c - 0.5, r - 0.5), 1, 1, fc="white", ec=GREY, lw=0.8))
        a_out.add_patch(Rectangle((j - 0.5, i - 0.5), 1, 1, fill=False, ec=ORANGE, lw=3))
        a_out.set_title("carte de sortie 5 × 5\n(foncé : score haut)", fontsize=9.5)
        window = IMAGE_7[i:i + 3, j:j + 3] * KERNEL_LINE
        plus, minus = int((window > 0).sum()), int((window < 0).sum())
        text = (f"position ({i}, {j}) : {plus} produit(s) +1, {minus} produit(s) −1 → somme {num(output[i, j], 0)}"
                + ("   ← le motif exact : 3" if output[i, j] == 3 else ""))
        a_out.figure.text(0.5, 0.03, text, ha="center", va="bottom", fontsize=9.5, color=INK, family="monospace")

    return anim.gif(OUT / "anim_noyau_glisse.gif", draw, frames=len(positions), fps=5, hold_last=2.5,
                    size=(720, 330), setup=setup, colors=64)


# ------------------------------------------------------------------ 2. the receptive field grows (A5-03)
STACK = [("entrée", None, None), ("conv 5, stride 1", 5, 1), ("pool 2, stride 2", 2, 2), ("conv 3, stride 1", 3, 1)]
WIDTH = 16


def _stack_sizes() -> list[int]:
    sizes = [WIDTH]
    for _, k, s in STACK[1:]:
        sizes.append((sizes[-1] - k) // s + 1)
    return sizes


def _seen(top: int) -> dict[int, tuple[int, int]]:
    """The cells of each level that the cell ``top`` of the last level depends on: {level: (first, last)}."""
    lo = hi = top
    seen = {len(STACK) - 1: (lo, hi)}
    for level in range(len(STACK) - 1, 0, -1):
        _, k, s = STACK[level]
        lo, hi = lo * s, hi * s + k - 1
        seen[level - 1] = (lo, hi)
    return seen


def _draw_stack(ax, lit: dict, ghost: dict, counts: dict) -> None:
    sizes = _stack_sizes()
    for level, (name, k, s) in enumerate(STACK):
        n = sizes[level]
        y = level * 1.25                             # the input at the bottom, the last layer on top
        offset = (WIDTH - n) / 2
        for c in range(n):
            on = level in lit and lit[level][0] <= c <= lit[level][1]
            was = level in ghost and ghost[level][0] <= c <= ghost[level][1]
            face = ORANGE if on else ("#fbe1d6" if was else "white")
            ax.add_patch(Rectangle((offset + c, y), 0.9, 0.9, fc=face, ec=INK if on else MUTED, lw=0.7))
        ax.text(-0.5, y + 0.45, name, ha="right", va="center", fontsize=9.5, color=INK)
        if level in counts:
            ax.text(WIDTH + 0.4, y + 0.45, counts[level], ha="left", va="center", fontsize=9.5, color=INK,
                    family="monospace")
    ax.set_xlim(-6.4, WIDTH + 5.6)
    ax.set_ylim(-0.6, len(STACK) * 1.25 + 0.2)
    ax.set_aspect("equal")
    ax.axis("off")


def anim_champ_recepteur() -> anim.GifInfo:
    order = [3, 2, 1, 0]                               # from the last layer down to the input
    frames = [(0, d) for d in range(4)] + [(1, d) for d in range(4)]

    def draw(ax, t):
        top, depth = frames[t]
        seen = _seen(top)
        lit = {level: seen[level] for level in order[:depth + 1]}
        ghost = _seen(0) if top == 1 else {}
        counts = {level: f"{seen[level][1] - seen[level][0] + 1} case(s)" for level in lit}
        _draw_stack(ax, lit, ghost, counts)
        if top == 0:
            title = "Ce que voit UNE case de la dernière couche, une couche à la fois"
        else:
            title = "Sa voisine voit autant de cases, décalées de 2 = 1 × 2 (le produit des strides du dessous)"
        ax.set_title(title, fontsize=10, color=INK)
        if depth == 3:
            lo, hi = seen[0]
            text = "1 → 3 → 6 → 10 : chaque couche ajoute (k − 1) × le saut" if top == 0 else \
                f"cases {lo} à {hi} de l'entrée (en clair : celles de la première case)"
            ax.text(WIDTH / 2, -0.45, text, ha="center", va="top", fontsize=9.5, color=INK)

    return anim.gif(OUT / "anim_champ_recepteur.gif", draw, frames=len(frames), fps=1.5, hold_last=2.5,
                    size=(720, 300), colors=32)


# ------------------------------------------------------------------ 3. the transposed convolution as stamps (A5-14)
def anim_tampon() -> anim.GifInfo:
    n_in, s = 3, 2
    sizes = {3: (n_in - 1) * s + 3, 4: (n_in - 1) * s + 4}
    pixels = [(i, j) for i in range(n_in) for j in range(n_in)]
    blues = wbplot.sequential_cmap()

    def setup(fig):
        axes = fig.subplots(1, 3, width_ratios=[3, 7, 8])
        fig.suptitle("Convolution transposée de stride 2 : chaque pixel pose un tampon ; on compte les tampons",
                     fontsize=10.5)
        fig.get_layout_engine().set(rect=(0, 0.08, 1, 0.92))
        return axes

    def draw(axes, t):
        a_in, a3, a4 = axes
        done = pixels[:t]                              # frame 0: nothing stamped yet; frame 9: all
        current = pixels[t - 1] if t else None
        _cell_axes(a_in, n_in, n_in)
        for r in range(n_in):
            for c in range(n_in):
                face = ORANGE if (r, c) == current else ("#fbe1d6" if (r, c) in done else "white")
                a_in.add_patch(Rectangle((c - 0.5, r - 0.5), 1, 1, fc=face, ec=INK, lw=0.8))
                a_in.text(c, r, f"({r},{c})", ha="center", va="center", fontsize=7.5, color=INK)
        a_in.set_title("entrée 3 × 3", fontsize=9.5)
        for ax, k in ((a3, 3), (a4, 4)):
            size = sizes[k]
            count = np.zeros((size, size), int)
            for (r, c) in done:
                count[r * s:r * s + k, c * s:c * s + k] += 1
            _cell_axes(ax, size, size)
            for r in range(size):
                for c in range(size):
                    v = count[r, c]
                    ax.add_patch(Rectangle((c - 0.5, r - 0.5), 1, 1, fc=blues(0.12 + 0.22 * v) if v else "white",
                                           ec=GREY, lw=0.6))
                    if v:
                        ax.text(c, r, str(v), ha="center", va="center", fontsize=9,
                                color="white" if v >= 3 else INK)
            if current is not None:
                r, c = current
                ax.add_patch(Rectangle((c * s - 0.5, r * s - 0.5), k, k, fill=False, ec=ORANGE, lw=2.6))
            verdict = ""
            if t == len(pixels):
                verdict = "\n1, 2, 4 : un damier" if k == 3 else "\nintérieur uniforme : 4 partout"
            ax.set_title(f"noyau {k} × {k} → sortie {size} × {size}{verdict}", fontsize=9.5,
                         color=INK if not verdict else (ORANGE if k == 3 else BLUE))
        text = (f"le pixel ({current[0]}, {current[1]}) pose son tampon, coin en ({s * current[0]}, {s * current[1]})"
                if current is not None else "aucun tampon posé")
        a4.figure.text(0.5, 0.02, text, ha="center", va="bottom", fontsize=9.5, color=INK, family="monospace")

    return anim.gif(OUT / "anim_tampon.gif", draw, frames=len(pixels) + 1, fps=2, hold_last=2.5,
                    size=(720, 330), setup=setup, colors=64)


# ------------------------------------------------------------------ 4. the filters learn (A5-15) and FGSM (A5-26)
def _train_small_cnn():
    """Train a small CNN (12 filters 7 × 7, started from small random weights: 0.05 × the default of PyTorch, so
    that what is learned soon dominates the starting noise) on 12 000 Fashion-MNIST images, one thread, fixed seeds.

    Returns the model, the snapshots of the first convolution's weight (list of arrays), the steps at which they
    were taken, the running losses, and a validation set."""
    import torch
    import torch.nn as nn

    import wb.datasets as wbd

    torch.set_num_threads(1)
    torch.manual_seed(2115)
    X, y = wbd.load_fashion_mnist("train", normalize=True, seed=None)
    order = np.random.default_rng(2115).permutation(len(X))
    X = torch.from_numpy(X[order[:13000]].astype(np.float32)).unsqueeze(1)
    y = torch.from_numpy(y[order[:13000]].astype(np.int64))
    X_tr, y_tr, X_va, y_va = X[:12000], y[:12000], X[12000:], y[12000:]
    model = nn.Sequential(nn.Conv2d(1, 12, 7), nn.ReLU(), nn.MaxPool2d(2), nn.Flatten(), nn.Linear(12 * 11 * 11, 10))
    with torch.no_grad():
        model[0].weight.mul_(0.05)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    loss_fn = nn.CrossEntropyLoss()
    keep = [0, 10, 25, 50, 100, 175, 275, 400]
    snaps, losses, steps, step = [], [], [], 0
    gen = torch.Generator().manual_seed(2115)
    for _epoch in range(3):
        perm = torch.randperm(len(X_tr), generator=gen)
        for start in range(0, len(X_tr), 64):
            if step in keep:
                snaps.append(model[0].weight.detach().clone().numpy()[:, 0])
                steps.append(step)
            idx = perm[start:start + 64]
            loss = loss_fn(model(X_tr[idx]), y_tr[idx])
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            losses.append(float(loss.detach()))
            step += 1
    snaps.append(model[0].weight.detach().clone().numpy()[:, 0])
    steps.append(step)
    model.eval()
    return model, snaps, steps, losses, (X_va, y_va)


def anim_filtres_apprennent(trained) -> anim.GifInfo:
    _, snaps, steps, losses, _ = trained
    cmap = wbplot.diverging_cmap()
    smooth = np.convolve(losses, np.ones(15) / 15, mode="valid")

    def setup(fig):
        grid = fig.add_gridspec(3, 7, width_ratios=[1, 1, 1, 1, 0.25, 2.6, 0.1])
        axes = [fig.add_subplot(grid[r, c]) for r in range(3) for c in range(4)]
        curve = fig.add_subplot(grid[:, 5])
        fig.suptitle("Douze filtres 7 × 7 d'un petit CNN pendant l'entraînement (rouge : poids positifs, "
                     "bleu : négatifs)", fontsize=10)
        return axes, curve

    def draw(parts, t):
        axes, curve = parts
        for f, ax in enumerate(axes):
            lim = np.abs(snaps[t][f]).max()                          # each filter at its own scale: its SHAPE
            ax.imshow(snaps[t][f], cmap=cmap, vmin=-lim, vmax=lim)
            ax.set_xticks([])
            ax.set_yticks([])
        upto = min(steps[t], len(smooth))
        if upto > 0:
            curve.plot(np.arange(upto) + 7, smooth[:upto], color=BLUE, lw=2)
        curve.axvline(steps[t], color=ORANGE, lw=1.5)
        curve.set_xlim(0, len(losses))
        curve.set_ylim(0.2, 2.4)
        curve.set_yticks([0.5, 1, 1.5, 2])
        curve.set_xlabel("mises à jour", fontsize=9)
        curve.set_title(f"loss (moyenne glissante)\nmise à jour {steps[t]}", fontsize=9.5, family="monospace")
        curve.tick_params(labelsize=8)
        curve.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _p: num(v, 1)))

    return anim.gif(OUT / "anim_filtres_apprennent.gif", draw, frames=len(snaps), fps=2, hold_last=2.5,
                    size=(720, 330), setup=setup, colors=96)


def fig_fgsm_trois(trained) -> None:
    import torch
    import torch.nn.functional as F

    import wb.datasets as wbd

    model, _, _, _, (X_va, y_va) = trained
    eps = 0.07
    classes = wbd.FASHION_CLASSES
    with torch.no_grad():
        clean = model(X_va).softmax(1)
    chosen = None
    for k in range(len(X_va)):                                      # the first trouser, right, then fooled
        if int(y_va[k]) != 1 or int(clean[k].argmax()) != 1:
            continue
        x = X_va[k:k + 1].clone().requires_grad_(True)
        (g,) = torch.autograd.grad(F.cross_entropy(model(x), y_va[k:k + 1]), x)
        adv = (x + eps * g.sign()).clamp(0, 1).detach()
        with torch.no_grad():
            p_adv = model(adv).softmax(1)[0]
        if int(p_adv.argmax()) != 1:
            chosen = (X_va[k, 0].numpy(), (adv - X_va[k:k + 1])[0, 0].numpy(), adv[0, 0].numpy(), clean[k].numpy(),
                      p_adv.numpy())
            break
    x, pert, adv, p_x, p_adv = chosen
    fig = plt.figure(figsize=(10.5, 4.9))
    grid = fig.add_gridspec(2, 5, height_ratios=[1.25, 1], width_ratios=[1, 0.18, 1, 0.18, 1])
    panels = [(0, x, "x : l'image", "gray", (0, 1), p_x),
              (2, pert * 20 / eps * eps, f"ε · sign(∇ₓ L), agrandie × 20\n(ε = {num(eps)} : ±{num(eps)} par pixel)",
               wbplot.diverging_cmap(), (-20 * eps, 20 * eps), None),
              (4, adv, "x + ε · sign(∇ₓ L)", "gray", (0, 1), p_adv)]
    for col, img, title, cmap, (lo, hi), probs in panels:
        ax = fig.add_subplot(grid[0, col])
        ax.imshow(img, cmap=cmap, vmin=lo, vmax=hi)
        ax.set_title(title, fontsize=9.5)
        ax.set_xticks([])
        ax.set_yticks([])
        if probs is not None:
            bar = fig.add_subplot(grid[1, col])
            top = int(np.argmax(probs))
            bar.barh(range(10), probs, color=[ORANGE if i == top else BLUE for i in range(10)])
            bar.set_yticks(range(10), classes, fontsize=7.5)
            bar.invert_yaxis()
            bar.set_xlim(0, 1)
            bar.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _p: num(v, 1)))
            bar.tick_params(axis="x", labelsize=8)
            bar.set_title(f"prédit : {classes[top]} ({num(probs[top])})", fontsize=9)
    for col in (1, 3):
        ax = fig.add_subplot(grid[0, col])
        ax.axis("off")
        ax.text(0.5, 0.5, "+" if col == 1 else "=", ha="center", va="center", fontsize=22, color=INK)
    fig.suptitle("Une image, trois versions : la perturbation est invisible à l'œil, la prédiction change",
                 fontsize=10.5)
    save(fig, "fgsm_trois.png")


# ------------------------------------------------------------------ 5. from the neuron to the layer (A5-21)
def fig_neurone_couche() -> None:
    fig, axes = plt.subplots(1, 3, figsize=(12.5, 4.2))
    # (a) one neuron reads the three channels of one pixel
    ax = axes[0]
    for k, (name, color) in enumerate([("R", "#e9a19a"), ("G", "#9fd0b5"), ("B", "#9fbfe8")]):
        ax.add_patch(Rectangle((0.2, 2.6 - k * 1.0), 0.8, 0.8, fc=color, ec=INK, lw=0.8))
        ax.text(0.6, 3.0 - k * 1.0, name, ha="center", va="center", fontsize=11, color=INK)
        ax.add_patch(FancyArrowPatch((1.05, 3.0 - k * 1.0), (2.75, 2.0), arrowstyle="-|>", mutation_scale=10,
                                     color=MUTED, lw=1.2))
        ax.text(1.85, 3.0 - k * 0.95 - 0.35 * (k - 1), f"$w_{name}$", fontsize=10, color=BLUE)
    ax.add_patch(plt.Circle((3.2, 2.0), 0.45, fc="#dfeaf8", ec=BLUE, lw=1.6))
    ax.text(3.2, 2.0, "Σ", ha="center", va="center", fontsize=14, color=INK)
    ax.add_patch(FancyArrowPatch((3.7, 2.0), (4.5, 2.0), arrowstyle="-|>", mutation_scale=10, color=INK))
    ax.text(4.6, 2.0, "un score", va="center", fontsize=9.5, color=INK)
    ax.set_title("(a) un neurone lit les 3 canaux\nd'UN pixel", fontsize=10)
    ax.set_xlim(0, 5.8)
    ax.set_ylim(0, 4.1)
    ax.set_aspect("equal")
    ax.axis("off")
    # (b) the same neuron copied on every pixel, its weights in one shared memory
    ax = axes[1]
    for r in range(4):
        for c in range(4):
            ax.add_patch(Rectangle((c * 0.9, 3.1 - r * 0.9), 0.8, 0.8, fc="white", ec=MUTED, lw=0.7))
            ax.add_patch(plt.Circle((c * 0.9 + 0.4, 3.5 - r * 0.9), 0.2, fc="#dfeaf8", ec=BLUE, lw=1.0))
    box = FancyBboxPatch((4.0, 1.7), 1.6, 1.0, boxstyle="round,pad=0.08", fc="#fff3d6", ec=YELLOW, lw=1.6)
    ax.add_patch(box)
    ax.text(4.8, 2.2, "poids\npartagés\n$(w_R, w_G, w_B)$", ha="center", va="center", fontsize=9, color=INK)
    for r in range(4):
        for c in range(4):
            ax.add_patch(FancyArrowPatch((4.0, 2.2), (c * 0.9 + 0.62, 3.5 - r * 0.9), arrowstyle="-", color=YELLOW,
                                         lw=0.7, alpha=0.55))
    ax.set_title("(b) le même neurone, recopié sur\nchaque pixel : les mêmes poids partout", fontsize=10)
    ax.set_xlim(-0.2, 5.9)
    ax.set_ylim(-0.2, 4.1)
    ax.set_aspect("equal")
    ax.axis("off")
    # (c) the neuron widened to a 3 x 3 x 3 core
    ax = axes[2]
    for depth, color in enumerate(["#9fbfe8", "#9fd0b5", "#e9a19a"]):
        dx, dy = depth * 0.32, depth * 0.24
        for r in range(5):
            for c in range(5):
                inside = 1 <= r <= 3 and 1 <= c <= 3
                ax.add_patch(Rectangle((c * 0.62 + dx, 2.9 - r * 0.62 + dy), 0.6, 0.6,
                                       fc=color if inside else "white", ec=MUTED, lw=0.6, alpha=0.95))
    ax.add_patch(FancyArrowPatch((3.9, 2.0), (4.75, 2.0), arrowstyle="-|>", mutation_scale=10, color=INK))
    ax.add_patch(plt.Circle((5.2, 2.0), 0.42, fc="#dfeaf8", ec=BLUE, lw=1.6))
    ax.text(5.2, 2.0, "Σ", ha="center", va="center", fontsize=14, color=INK)
    ax.text(2.2, -0.75, "3 × 3 pixels × 3 canaux = 27 entrées,\n27 poids + 1 biais : un noyau", ha="center",
            fontsize=9, color=INK)
    ax.set_title("(c) on l'élargit à un carré de pixels :\nil lit une « carotte » 3 × 3 × 3", fontsize=10)
    ax.set_xlim(-0.2, 6.0)
    ax.set_ylim(-1.3, 4.3)
    ax.set_aspect("equal")
    ax.axis("off")
    fig.suptitle("Du neurone à la couche de convolution : un seul petit neurone, promené partout avec les mêmes poids",
                 fontsize=10.5)
    save(fig, "neurone_couche.png")


# ------------------------------------------------------------------ 6. stride 1 + pooling or stride 2 (A5-48)
def fig_stride_pooling() -> None:
    """Positions computed by a stride-1 convolution then a 2 x 2 max pooling, and by a stride-2 convolution."""
    n = 8
    fig, axes = plt.subplots(1, 3, figsize=(10.0, 3.6), gridspec_kw={"width_ratios": [1, 0.55, 1]})
    ax = axes[0]
    for i in range(n):
        for j in range(n):
            kept = i % 2 == 0 and j % 2 == 0
            ax.add_patch(Rectangle((j, n - 1 - i), 1, 1, fc=BLUE, ec="white", lw=1.2, alpha=0.9 if kept else 0.45))
    for i in range(0, n, 2):
        for j in range(0, n, 2):
            ax.add_patch(Rectangle((j, n - 2 - i), 2, 2, fill=False, ec=INK, lw=1.4))
    ax.set_title("stride 1 : 64 positions calculées,\npuis un max pooling 2 × 2 en garde 16", fontsize=9.5)
    axes[1].axis("off")
    axes[1].text(0.5, 0.5, "même sortie\n4 × 4,\nquatre fois moins\nde positions\ncalculées à droite",
                 ha="center", va="center", fontsize=9.5, color=INK)
    ax2 = axes[2]
    for i in range(n):
        for j in range(n):
            computed = i % 2 == 0 and j % 2 == 0
            ax2.add_patch(Rectangle((j, n - 1 - i), 1, 1, fc=ORANGE if computed else LIGHT, ec="white", lw=1.2))
    ax2.set_title("stride 2 : seules 16 positions\nsont calculées", fontsize=9.5)
    for a in (ax, ax2):
        a.set_xlim(0, n)
        a.set_ylim(0, n)
        a.set_aspect("equal")
        a.axis("off")
    save(fig, "stride_pooling.png")


# ------------------------------------------------------------------ 7. the images of the flashcards
def anki_images() -> None:
    # a stack without the counts: how many input cells does the orange cell see?
    fig, ax = plt.subplots(figsize=(7.5, 2.9))
    stack_lit = {3: (1, 1)}
    _draw_stack(ax, stack_lit, {}, {})
    ax.set_title("Combien de cases de l'entrée la case orange « voit »-elle ?", fontsize=10)
    save(fig, "anki_champ_recepteur.png")
    # a kernel: what does it detect?
    fig, ax = plt.subplots(figsize=(2.6, 2.6))
    kernel = np.array([[-1, 2, -1], [-1, 2, -1], [-1, 2, -1]])
    _cell_axes(ax, 3, 3)
    for r in range(3):
        for c in range(3):
            w = kernel[r, c]
            ax.add_patch(Rectangle((c - 0.5, r - 0.5), 1, 1, fc="#dfeaf8" if w > 0 else "#fbe1d6", ec=INK, lw=0.8))
            ax.text(c, r, num(w, 0) if w < 0 else f"+{w}", ha="center", va="center", fontsize=13,
                    color=BLUE if w > 0 else ORANGE, fontweight="bold")
    ax.set_title("Ce noyau répond fort à quoi ?", fontsize=10)
    save(fig, "anki_noyau.png")
    # a checkerboard of counts: where does it come from?
    count = np.zeros((9, 9), int)
    for i in range(4):
        for j in range(4):
            count[i * 2:i * 2 + 3, j * 2:j * 2 + 3] += 1
    fig, ax = plt.subplots(figsize=(3.4, 3.4))
    ax.imshow(count, cmap=wbplot.sequential_cmap(), vmin=0, vmax=4)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_title("Une couche qui agrandit l'image\nlaisse ce motif : pourquoi ?", fontsize=10)
    save(fig, "anki_damier.png")
    # padding and stride: what is the output size?
    fig, ax = plt.subplots(figsize=(3.6, 3.6))
    n, p, k = 6, 1, 3
    size = n + 2 * p
    for i in range(size):
        for j in range(size):
            inside = p <= i < p + n and p <= j < p + n
            ax.add_patch(Rectangle((j, -i - 1), 1, 1, fc="white" if inside else "#eeeeee",
                                   ec=INK if inside else GREY, lw=0.6))
    ax.add_patch(Rectangle((0, -k), k, k, fill=False, ec=BLUE, lw=2.2))
    ax.add_patch(Rectangle((2, -k), k, k, fill=False, ec=BLUE, lw=1.4, ls="--"))
    ax.set_xlim(-0.3, size + 0.3)
    ax.set_ylim(-size - 0.3, 0.3)
    ax.set_aspect("equal")
    ax.axis("off")
    ax.set_title("Image 6 × 6, padding 1 (gris), noyau 3,\nstride 2 : taille de sortie ?", fontsize=10)
    save(fig, "anki_tailles.png")


def main() -> int:
    wbplot.set_style()
    anim_noyau_glisse()
    anim_champ_recepteur()
    anim_tampon()
    trained = _train_small_cnn()
    anim_filtres_apprennent(trained)
    fig_fgsm_trois(trained)
    fig_neurone_couche()
    fig_stride_pooling()
    anki_images()
    return 0


if __name__ == "__main__":
    sys.exit(main())
