#!/usr/bin/env python
"""Draw the figures of the mock exam of part V (questions CP5.7 and CP5.15), used by Claude.

carte_a_trous.png (``python tools/chapters/figures_cp5.py trous`` draws only it): the mind map of the synthesis,
rendered from its own Mermaid source with twelve words replaced by numbered gaps (as in CP1, figures_cp1.gapped_mermaid);
the answers are the Mermaid source itself, folded under the map with gaps.

    python tools/chapters/figures_cp5.py            # all the figures (CP5.7 trains two MLP on Fashion-MNIST)
    python tools/chapters/figures_cp5.py --only 15  # only the figure of CP5.15 (a few seconds, no download)

CP5.15 (« lire une image »), checkpoints/partie_5/figures/cp5_15_images.png, four images computed here:
- image 1: the nine weights of a 3 x 3 kernel, a horizontal-edge detector (Sobel), drawn with their values;
- image 2: the eight activation maps (after ReLU) of a real convolution layer on an sklearn digit, five of whose
  filters have a bias so negative that their map is empty everywhere;
- image 3: the output of nn.ConvTranspose2d(1, 1, kernel_size=3, stride=2) with all weights 1 on an input of ones:
  the overlaps of the kernel draw a checkerboard;
- image 4: a real FGSM attack on a softmax regression trained on sklearn digits (pixels in [0, 1], epsilon 0.1):
  the image, the sign of the gradient, the attacked image, with the predicted class and probability.

Writes checkpoints/partie_5/figures/cp5_7_courbes.png: four real trainings, the training loss (measured
during the epoch, as Keras and the workbook's train_classifier print it) and the validation loss (measured
after the epoch, in eval mode):
- panel 1: the MLP 784-32-32-10 with dropout 0.2 and max-norm 3 of chapter 24 (📈 24.14), Adam(1e-3),
  30 epochs on 54 000 Fashion-MNIST images (tools/chapters/history_ch24.json, entry mlp14);
- panel 2: the MLP 784-32-32-10 without dropout, Adam with a learning rate far too large (0.2), 30 epochs on
  6 000 Fashion-MNIST images (trained here, torch.manual_seed(57));
- panel 3: the deep CNN of 📦 24.20 with batchnorm, Adam(1e-3), 20 epochs on 20 000 CIFAR-10 images
  (history_ch24.json, entry cnn21, variant "batchnorm");
- panel 4: the same MLP as panel 2 with a learning rate far too small (Adam, 3e-6), 30 epochs (trained here).
The panel numbers are what the question asks to diagnose; nothing comes from the book.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.ticker import FuncFormatter, MaxNLocator, ScalarFormatter  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

import wb  # noqa: E402
from wb import plot as wbplot  # noqa: E402

OUT = ROOT / "checkpoints" / "partie_5" / "figures"
HISTORY = json.loads((ROOT / "tools" / "chapters" / "history_ch24.json").read_text(encoding="utf-8"))
C = wbplot.CATEGORICAL
DPI = 110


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


def train_mlp(lr: float, epochs: int = 30):
    """(train losses during the epoch, validation losses) of the MLP 784-32-32-10, Adam(lr), on Fashion-MNIST."""
    import torch
    import torch.nn as nn
    from sklearn.model_selection import train_test_split
    torch.set_num_threads(2)
    X, y = wb.datasets.load_fashion_mnist("train", seed=None)
    X_tr, X_va, y_tr, y_va = train_test_split(X, y, test_size=0.1, stratify=y, random_state=0)
    X_tr, y_tr = X_tr[:6000], y_tr[:6000]
    mean, std = float((X_tr / 255.0).mean()), float((X_tr / 255.0).std())

    def prep(images):
        return torch.from_numpy(((images.astype(np.float32) / 255.0 - mean) / std).astype(np.float32)).flatten(1)

    x_tr, t_tr, x_va, t_va = prep(X_tr), torch.from_numpy(y_tr), prep(X_va), torch.from_numpy(y_va)
    torch.manual_seed(57)
    model = nn.Sequential(nn.Linear(784, 32), nn.ReLU(), nn.Linear(32, 32), nn.ReLU(), nn.Linear(32, 10))
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    generator = torch.Generator().manual_seed(57)
    loss_fn = nn.CrossEntropyLoss()
    train_losses, val_losses = [], []
    for _ in range(epochs):
        model.train()
        total = 0.0
        for idx in torch.randperm(len(x_tr), generator=generator).split(256):
            loss = loss_fn(model(x_tr[idx]), t_tr[idx])
            opt.zero_grad()
            loss.backward()
            opt.step()
            total += loss.item() * len(idx)
        model.eval()
        with torch.no_grad():
            val_losses.append(loss_fn(model(x_va), t_va).item())
        train_losses.append(total / len(x_tr))
    return np.array(train_losses), np.array(val_losses)


def fig_curves():
    mlp14, cnn = HISTORY["mlp14"], HISTORY["cnn21"]["batchnorm"]
    curves = [(np.array(mlp14["running_loss"]), np.array(mlp14["val_loss"])),
              train_mlp(0.2),
              (np.array(cnn["train_loss"]), np.array(cnn["val_loss"])),
              train_mlp(3e-6)]
    fig, axes = plt.subplots(2, 2, figsize=(12, 7.4))
    for k, (ax, (tr, va)) in enumerate(zip(axes.ravel(), curves), start=1):
        epochs = np.arange(1, len(tr) + 1)
        ax.plot(epochs, tr, color=C[1], lw=2, ls="--", marker="s", ms=3, label="entraînement")
        ax.plot(epochs, va, color=C[0], lw=2, marker="o", ms=3, label="validation")
        ax.set(title=f"Courbes {'①②③④'[k - 1]}", xlabel="epoch", ylabel="loss (cross-entropy)", xlim=(0, len(tr) + 1))
        ax.set_ylim(0, max(1.0, float(np.nanmax(np.r_[tr, va])) * 1.08))
        ax.grid(True, alpha=0.45)
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))
        ax.legend(loc="lower left" if k == 4 else "upper right")
    fig.suptitle("Question CP5.7 : quatre entraînements réels (MLP sur Fashion-MNIST, CNN sur CIFAR-10)", y=1.0)
    fig.tight_layout()
    save(fig, "cp5_7_courbes.png")
    return curves


def fgsm_example(eps: float = 0.1):
    """(image, sign of the gradient, attacked image, (class, prob) before, (class, prob) after) on sklearn digits."""
    from sklearn.datasets import load_digits
    from sklearn.linear_model import LogisticRegression
    digits = load_digits()
    X, y = digits.data / 16.0, digits.target
    model = LogisticRegression(max_iter=2000, C=10.0).fit(X[:1500], y[:1500])
    W, b = model.coef_, model.intercept_
    for i in range(1500, len(X)):
        x, label = X[i], y[i]
        p = model.predict_proba(x[None])[0]
        if p.argmax() != label or p.max() < 0.9:
            continue
        grad = W.T @ (p - np.eye(10)[label])            # d(cross-entropy)/dx for a softmax regression
        x_adv = np.clip(x + eps * np.sign(grad), 0, 1)
        q = model.predict_proba(x_adv[None])[0]
        if q.argmax() != label and q.max() > 0.6:
            return x, np.sign(grad), x_adv, (int(label), float(p.max())), (int(q.argmax()), float(q.max()))
    raise RuntimeError("no FGSM example found")


def fig_images():
    """CP5.15: four images to read (a kernel, empty activation maps, a checkerboard, an FGSM attack)."""
    import torch
    import torch.nn as nn
    from scipy.signal import correlate2d
    from sklearn.datasets import load_digits
    fig = plt.figure(figsize=(16, 4.4))
    sub = fig.subfigures(1, 4, width_ratios=[1, 1.5, 1, 1.6], wspace=0.04)
    # 1. a horizontal-edge kernel
    kernel = np.array([[1, 2, 1], [0, 0, 0], [-1, -2, -1]], dtype=float)
    ax = sub[0].subplots()
    ax.imshow(kernel, cmap="RdBu_r", vmin=-2, vmax=2)
    for (r, c), v in np.ndenumerate(kernel):
        ax.text(c, r, french_number(v), ha="center", va="center", fontsize=14, color="black")
    ax.set(xticks=[], yticks=[])
    sub[0].suptitle("Image ①\nles poids d'un noyau 3 × 3")
    # 2. eight activation maps, five of them empty
    digit = np.kron(load_digits().images[3] / 16.0, np.ones((3, 3)))
    rng = np.random.default_rng(515)
    maps = []
    for k in range(8):
        w = rng.normal(0, 1, (3, 3))
        bias = -8.0 if k in (1, 2, 4, 5, 7) else 0.0
        maps.append(np.maximum(correlate2d(digit, w, mode="valid") + bias, 0))
    axes = sub[1].subplots(2, 4)
    for k, (ax, m) in enumerate(zip(axes.ravel(), maps), start=1):
        ax.imshow(m, cmap="magma", vmin=0, vmax=max(float(m.max()), 1e-9))   # each map on its own scale
        ax.set(xticks=[], yticks=[], title=f"filtre {k}")
    sub[1].suptitle("Image ②\nhuit cartes d'activation, après la ReLU")
    # 3. checkerboard of a transposed convolution
    up = nn.ConvTranspose2d(1, 1, kernel_size=3, stride=2, bias=False)
    with torch.no_grad():
        up.weight.fill_(1.0)
        out = up(torch.ones(1, 1, 8, 8))[0, 0].numpy()
    ax = sub[2].subplots()
    ax.imshow(out[1:-1, 1:-1], cmap="gray", vmin=0, vmax=out.max())
    ax.set(xticks=[], yticks=[])
    sub[2].suptitle("Image ③\nun générateur, sur une entrée uniforme")
    # 4. FGSM
    x, sign, x_adv, before, after = fgsm_example()
    axes = sub[3].subplots(1, 3)
    for ax, img, title, cmap in zip(axes, [x, sign, x_adv],
                                    [f"« {before[0]} » à {french_number(round(100 * before[1], 1))} %",
                                     "perturbation\n(signe, × 0,1)",
                                     f"« {after[0]} » à {french_number(round(100 * after[1], 1))} %"], ["gray_r", "RdBu_r", "gray_r"]):
        ax.imshow(img.reshape(8, 8), cmap=cmap, vmin=-1 if cmap == "RdBu_r" else 0, vmax=1)
        ax.set_title(title, fontsize=10)
        ax.axis("off")
    sub[3].suptitle("Image ④\nune image, une perturbation, la prédiction")
    fig.suptitle("Question CP5.15 : quatre images à lire", y=1.07, fontweight="bold")
    save(fig, "cp5_15_images.png")
    print(f"  FGSM: {before} -> {after}; checkerboard values {sorted(set(out[1:-1, 1:-1].ravel().tolist()))}")


PART = 5
# the map with gaps of the synthesis (as in CP1): twelve texts of the Mermaid source, in reading order, each replaced by
# a numbered gap; none of them can be read elsewhere on the map
GAP = "____"
TROUS = {"noyau partagé": "(1) " + GAP + " partagé", "dilatation": "(2) " + GAP,
         "champ récepteur": "(3) " + GAP, "blocs résiduels": "blocs (4) " + GAP, "ViT": "(5) " + GAP,
         "BPTT": "(6) " + GAP, "chemin additif": "chemin (7) " + GAP,
         "fenêtres sans fuite": "fenêtres sans (8) " + GAP, "température": "(9) " + GAP,
         "loss sur logits": "loss sur (10) " + GAP, "un hyperparamètre à la fois": "(11) " + GAP + " à la fois",
         "augmentation": "(12) " + GAP}


def fig_carte_a_trous() -> None:
    """The mind map of the synthesis with numbered gaps (``trous`` draws only it), rendered like CP1's."""
    from figures_cp1 import gapped_mermaid, render_gapped
    render_gapped(gapped_mermaid(PART, TROUS), OUT)


def main() -> int:
    wbplot.set_style()
    print(f"Figures -> {OUT.relative_to(ROOT)}")
    fig_carte_a_trous()
    if "trous" in sys.argv:
        return 0
    fig_images()
    if "--only" in sys.argv:
        return 0
    for k, (tr, va) in enumerate(fig_curves(), start=1):
        pick = [0, 4, 9, len(tr) - 1]
        print(f"  panel {k}: train {np.round(tr[pick], 3).tolist()} · val {np.round(va[pick], 3).tolist()}"
              f" · best val epoch {int(np.argmin(va)) + 1} ({va.min():.3f})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
