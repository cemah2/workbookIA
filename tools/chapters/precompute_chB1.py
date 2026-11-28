#!/usr/bin/env python
"""Precompute the catastrophic-forgetting animation of chapter B1 (used by Claude).

    python tools/chapters/precompute_chB1.py      # ≈ 2 min on a 2-core CPU, writes data/precomputed/chB1/oubli.json

A ResNet-18 pre-trained on ImageNet is fine-tuned on CIFAR-10 (all its layers, one learning rate, 1 000 training
images at 96 pixels: a recipe that is NOT the one of the exercises B1.17 and B1.19). Every CHECKPOINT steps, the
ImageNet head of the original network is put back on the fine-tuned backbone and gives its 5 most probable ImageNet
classes for two free photos (the portrait of Grace Hopper shipped with matplotlib, a Chinese temple shipped with
scikit-learn: classes that CIFAR-10 does not have), while the CIFAR-10 head is measured on 500 test images. tools/chapters/figures_chB1.py draws the GIF from
these numbers only (the drawing stays deterministic; the training is done once, here).
"""

from __future__ import annotations

import copy
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path[:0] = [str(ROOT / "src")]
OUT = ROOT / "data" / "precomputed" / "chB1"

PER_CLASS, SIZE, BATCH, LR, STEPS, CHECKPOINT, SEED = 100, 96, 32, 2e-5, 100, 5, 7
PHOTOS = ("grace_hopper", "china")       # matplotlib sample (U.S. Navy photo, public domain); scikit-learn (CC BY 2.0)


def load_photo(name):
    """A PIL image: the portrait of Grace Hopper shipped with matplotlib, or a photo shipped with scikit-learn."""
    from PIL import Image

    if name == "grace_hopper":
        import matplotlib.cbook as cbook

        return Image.open(cbook.get_sample_data("grace_hopper.jpg", asfileobj=False)).convert("RGB")
    from sklearn.datasets import load_sample_image

    return Image.fromarray(load_sample_image(f"{name}.jpg"))


def main() -> int:
    import torch
    from torch import nn
    from torchvision.models import ResNet18_Weights, resnet18

    from wb import datasets
    from wb.transfer import to_input

    torch.manual_seed(SEED)
    torch.set_num_threads(2)
    weights = ResNet18_Weights.IMAGENET1K_V1
    reference = resnet18(weights=weights).eval()
    categories = weights.meta["categories"]
    imagenet_head = copy.deepcopy(reference.fc)

    preprocess = weights.transforms()                       # resize 256, center crop 224, ImageNet statistics
    photo_input = torch.stack([preprocess(load_photo(name)) for name in PHOTOS])                     # (2, 3, 224, 224)

    X, y = datasets.load_cifar10_subset(PER_CLASS, "train", 2011)
    Xt, yt = datasets.load_cifar10_subset(50, "test", 2011)
    Xt_in = to_input(Xt, SIZE)

    model = resnet18(weights=weights)
    model.fc = nn.Linear(512, 10)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=0.01)
    rng = np.random.default_rng(SEED)

    with torch.inference_mode():
        p0 = reference(photo_input).softmax(1).numpy()
    initial_top1 = [int(np.argmax(p)) for p in p0]

    def snapshot(step):
        model.eval()
        with torch.inference_mode():
            cifar = float((model(Xt_in).argmax(1).numpy() == yt).mean())
            fine_tuned_head = model.fc
            model.fc = imagenet_head
            probs = model(photo_input).softmax(1).numpy()
            model.fc = fine_tuned_head
        top = np.argsort(-probs, axis=1)[:, :5]
        ranks = [int((probs[i] > probs[i, c]).sum()) + 1 for i, c in enumerate(initial_top1)]
        model.train()
        return {"step": step, "cifar": round(cifar, 4), "rank_initial": ranks,
                "p_initial": [round(float(probs[i, c]), 4) for i, c in enumerate(initial_top1)],
                "top5": [[int(c) for c in row] for row in top],
                "p": [[round(float(probs[i, c]), 4) for c in row] for i, row in enumerate(top)]}

    rows = [snapshot(0)]
    model.train()
    order = rng.permutation(len(X))
    pos = 0
    for step in range(1, STEPS + 1):
        if pos + BATCH > len(order):
            order, pos = rng.permutation(len(X)), 0
        idx = order[pos:pos + BATCH]
        pos += BATCH
        xb, yb = to_input(X[idx], SIZE), torch.from_numpy(y[idx])
        loss = nn.functional.cross_entropy(model(xb), yb)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        if step % CHECKPOINT == 0:
            rows.append(snapshot(step))
            print(step, rows[-1]["cifar"], [categories[c] for c in rows[-1]["top5"][0][:3]], flush=True)

    OUT.mkdir(parents=True, exist_ok=True)
    meta = {"photos": list(PHOTOS), "per_class": PER_CLASS, "size": SIZE, "batch": BATCH, "lr": LR,
            "steps_per_epoch": len(X) // BATCH, "initial_top1": initial_top1,
            "categories": {str(c): categories[c] for r in rows for row in r["top5"] for c in row}
            | {str(c): categories[c] for c in initial_top1},
            "p_initial_top1": [[round(float(p0[i, initial_top1[i]]), 4)] for i in range(len(PHOTOS))],
            "rows": rows}
    (OUT / "oubli.json").write_text(json.dumps(meta, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print("written", OUT / "oubli.json")
    return 0


if __name__ == "__main__":
    sys.exit(main())
