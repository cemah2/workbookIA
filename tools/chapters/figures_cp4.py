#!/usr/bin/env python
"""Draw the figures of the mock exam of part IV (questions CP4.8 and CP4.15), used by Claude.

carte_a_trous.png (``python tools/chapters/figures_cp4.py trous`` draws only it): the mind map of the synthesis,
rendered from its own Mermaid source with twelve words replaced by numbered gaps (as in CP1, figures_cp1.gapped_mermaid);
the answers are the Mermaid source itself, folded under the map with gaps.

    python tools/chapters/figures_cp4.py            # all the figures (CP4.8 trains four MLP on MNIST)
    python tools/chapters/figures_cp4.py --only 15  # only the two figures of CP4.15 (a few seconds, no download)

CP4.15 (« dessine la courbe de loss », then a histogram of gradients by layer):
- cp4_15_allures.png: five schematic training-loss curves P to T, drawn from formulas (a step decay of the learning
  rate at epoch 20, a network that never leaves ln 10, a learning rate above the stability limit that diverges, a long
  plateau then a fall, a healthy decrease); the question matches three scenarios to three of them;
- cp4_15_gradients.png: the weight gradients of each layer of a real MLP 64-(6 x 64 sigmoid)-10 (PyTorch's default
  initialization, torch.manual_seed(415)), one histogram per layer on the same axis, for one mini-batch of 256
  sklearn digits: the gradient vanishes towards the input.

Writes checkpoints/partie_4/figures/cp4_8_courbes.png: four real trainings of a MLP 784-256-10
(ReLU, PyTorch, CPU, torch.manual_seed(48)) on MNIST, 30 epochs, mini-batches of 64, training loss
measured during the epoch and validation loss after it:
- panel 1: SGD with a learning rate far too large (1.5), 3 000 training images;
- panel 2: Adam (3e-3) on 300 training images, no regularization;
- panel 3: SGD with a tiny learning rate (2e-4), 3 000 images;
- panel 4: Adam (3e-4) with a dropout of 0.5, 6 000 images.
The validation set is the same 2 000 other images for the four panels. The panel numbers are what the
question asks to diagnose; nothing comes from the book.
"""

from __future__ import annotations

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

OUT = ROOT / "checkpoints" / "partie_4" / "figures"
C = wbplot.CATEGORICAL
DPI = 110
EPOCHS = 30
PANELS = [  # (optimizer, learning rate, training images, dropout)
    ("sgd", 1.5, 3000, 0.0),
    ("adam", 3e-3, 300, 0.0),
    ("sgd", 2e-4, 3000, 0.0),
    ("adam", 3e-4, 6000, 0.5),
]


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


def train(optimizer: str, lr: float, n_train: int, dropout: float):
    """(train losses, validation losses) per epoch of one training."""
    import torch
    import torch.nn as nn
    torch.set_num_threads(2)
    X, y = wb.datasets.load_mnist("train", n=8000, flatten=True, normalize=True)
    X, y = torch.from_numpy(X), torch.from_numpy(y)
    X_tr, y_tr, X_va, y_va = X[:n_train], y[:n_train], X[6000:8000], y[6000:8000]
    torch.manual_seed(48)
    layers = [nn.Linear(784, 256), nn.ReLU()] + ([nn.Dropout(dropout)] if dropout else []) + [nn.Linear(256, 10)]
    model = nn.Sequential(*layers)
    opt = (torch.optim.SGD(model.parameters(), lr=lr) if optimizer == "sgd"
           else torch.optim.Adam(model.parameters(), lr=lr))
    generator = torch.Generator().manual_seed(48)
    loss_fn = nn.CrossEntropyLoss()
    train_losses, val_losses = [], []
    for _ in range(EPOCHS):
        model.train()
        total = 0.0
        for idx in torch.randperm(n_train, generator=generator).split(64):
            loss = loss_fn(model(X_tr[idx]), y_tr[idx])
            opt.zero_grad()
            loss.backward()
            opt.step()
            total += loss.item() * len(idx)
        model.eval()
        with torch.no_grad():
            val = loss_fn(model(X_va), y_va).item()
        train_losses.append(min(total / n_train, 50.0))         # a diverging loss is drawn at the top of the panel
        val_losses.append(min(val, 50.0) if np.isfinite(val) else 50.0)
    return np.array(train_losses), np.array(val_losses)


def fig_curves():
    curves = [train(*panel) for panel in PANELS]
    fig, axes = plt.subplots(2, 2, figsize=(12, 7.4))
    epochs = np.arange(1, EPOCHS + 1)
    for k, (ax, (tr, va)) in enumerate(zip(axes.ravel(), curves), start=1):
        ax.plot(epochs, tr, color=C[1], lw=2, ls="--", marker="s", ms=3, label="entraînement")
        ax.plot(epochs, va, color=C[0], lw=2, marker="o", ms=3, label="validation")
        ax.set(title=f"Courbes {'①②③④'[k - 1]}", xlabel="epoch", ylabel="loss (cross-entropy)", xlim=(0, EPOCHS + 1))
        top = max(3.0, float(np.nanmax(np.r_[tr, va])) * 1.05) if k == 1 else 2.6
        ax.set_ylim(0, top)
        ax.grid(True, alpha=0.45)
        ax.legend(loc="center right" if k == 3 else "upper right")
    fig.suptitle("Question CP4.8 : quatre entraînements d'un MLP sur MNIST", y=1.0)
    fig.tight_layout()
    save(fig, "cp4_8_courbes.png")
    return curves


def fig_allures():
    """CP4.15 a-c: five schematic training-loss curves, P to T."""
    rng = np.random.default_rng(415)
    t = np.arange(0, 41)
    noise = lambda s: rng.normal(0, s, t.size)  # noqa: E731
    p = np.where(t < 20, 0.62 + 1.68 * np.exp(-t / 3.5), 0.18 + 0.44 * np.exp(-(t - 20) / 1.2)) + noise(0.025)
    q = np.full(t.size, np.log(10)) + noise(0.006)
    r = 2.0 + 0.25 * np.exp(t / 3.0) * np.sin(2.6 * t) ** 2 + 0.02 * t ** 2
    r[t > 14] = np.nan
    s = 2.30 - 2.0 / (1 + np.exp(-(t - 19) / 1.6)) + noise(0.015)
    u = 0.25 + 2.05 * np.exp(-t / 7.0) + noise(0.02)
    curves = {"P": p, "Q": q, "R": r, "S": s, "T": u}
    fig, axes = plt.subplots(1, 5, figsize=(15, 3.3), sharey=True)
    for ax, (name, y) in zip(axes, curves.items()):
        ax.plot(t, np.clip(y, 0, 3.4), color=C[1], lw=2)
        if name == "R":
            ax.annotate("nan", xy=(14, 3.35), xytext=(19, 3.0), color=C[3], arrowprops={"arrowstyle": "->", "color": C[3]})
        ax.set(title=f"Allure {name}", xlabel="epoch", xlim=(0, 40), ylim=(0, 3.5))
        ax.axhline(np.log(10), color="0.6", lw=0.8, ls=":")
        ax.grid(True, alpha=0.45)
    axes[0].set_ylabel("loss d'entraînement")
    axes[0].text(1, np.log(10) + 0.08, "ln 10", color="0.45", fontsize=9)
    fig.suptitle("Question CP4.15 : cinq allures de la loss d'entraînement (10 classes équilibrées)", y=1.03)
    fig.tight_layout()
    save(fig, "cp4_15_allures.png")


def fig_gradients():
    """CP4.15 d-e: histograms of the weight gradients of each layer of a deep sigmoid MLP, at initialization."""
    import torch
    import torch.nn as nn
    from sklearn.datasets import load_digits
    torch.set_num_threads(2)
    digits = load_digits()
    X = torch.tensor(digits.data[:256] / 16.0, dtype=torch.float32)
    y = torch.tensor(digits.target[:256])
    torch.manual_seed(415)
    layers, width = [], 64
    for k in range(6):
        layers += [nn.Linear(64 if k == 0 else width, width), nn.Sigmoid()]
    model = nn.Sequential(*layers, nn.Linear(width, 10))
    nn.CrossEntropyLoss()(model(X), y).backward()
    grads = [m.weight.grad.flatten().numpy() for m in model if isinstance(m, nn.Linear)][:6]
    lim = 1.05 * float(np.abs(grads[-1]).max())      # the whole range: no value piled up on the edge (VL V8)
    fig, axes = plt.subplots(1, 6, figsize=(15, 2.9), sharex=True)
    bins = np.linspace(-lim, lim, 41)
    for k, (ax, g) in enumerate(zip(axes, grads), start=1):
        ax.hist(g, bins=bins, color=C[0], alpha=0.85)
        ax.set(title=f"couche {k}", yticks=[])
        ax.xaxis.set_major_locator(MaxNLocator(3, symmetric=True))
        ax.grid(True, axis="x", alpha=0.4)
    axes[0].set_xlabel("gradient d'un poids")
    fig.suptitle("Question CP4.15 : les gradients des poids des six couches cachées, au premier mini-batch "
                 "(couche 1 = la plus proche de l'entrée)", y=1.04)
    fig.tight_layout()
    save(fig, "cp4_15_gradients.png")
    return [float(np.std(g)) for g in grads]


PART = 4
# the map with gaps of the synthesis (as in CP1): twelve texts of the Mermaid source, in reading order, each replaced by
# a numbered gap; none of them can be read elsewhere on the map
GAP = "____"
TROUS = {"briser la symétrie": "briser la (1) " + GAP, "Glorot, He": "Glorot, (2) " + GAP,   # drawn on top
         "ordre topologique": "ordre (3) " + GAP, "z = xW + b": "z = (4) " + GAP,
         "tanh : saturation": "tanh : (5) " + GAP, "log-sum-exp": "(6) " + GAP,
         "règle de la chaîne": "(7) " + GAP, "XᵀΔ": "(8) " + GAP, "Nesterov": "(9) " + GAP,
         "warmup + cosinus": "warmup + (10) " + GAP, "<br/>clipping": "<br/>(11) " + GAP,
         "connexions résiduelles": "connexions (12) " + GAP}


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
    fig_allures()
    stds = fig_gradients()
    print("  CP4.15 gradient std per layer:", ", ".join(f"{s:.2e}" for s in stds))
    if "--only" in sys.argv:
        return 0
    for k, (tr, va) in enumerate(fig_curves(), start=1):
        print(f"  panel {k}: train {np.round(tr[[0, 4, 9, 19, 29]], 3).tolist()} · val {np.round(va[[0, 4, 9, 19, 29]], 3).tolist()}"
              f" · best val epoch {int(np.argmin(va)) + 1} ({va.min():.3f})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
