#!/usr/bin/env python
"""Precompute the layer-by-layer Grad-CAM animation of chapter B6 (used by Claude).

    python tools/chapters/precompute_chB6.py      # a few seconds on a 2-core CPU, writes data/precomputed/chB6/

A ResNet-18 pre-trained on ImageNet (torchvision weights, the same as in B1) looks at a free photo shipped with
matplotlib or scikit-learn; the Grad-CAM of its top-1 ImageNet class is computed on the output of ``layer1``,
``layer2``, ``layer3`` and ``layer4`` (two hooks, ReLU, division by the maximum, bilinear upsampling to the image).
tools/chapters/anim_chB6.py draws the GIF from these maps only (the drawing stays deterministic; the network runs once,
here). Neither CIFAR-10 nor the ResNet of B1 is used: the exercises B6.20 to B6.22 keep their own images.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path[:0] = [str(ROOT / "src")]
OUT = ROOT / "data" / "precomputed" / "chB6"

PHOTO = "grace_hopper"                 # matplotlib sample (U.S. Navy photo, public domain)
LAYERS = ("layer1", "layer2", "layer3", "layer4")
SIZE = 224
STORE = 112                            # the maps are stored at 112 x 112 (enough for a 720-pixel GIF of 4 panels)


def load_photo(name):
    from PIL import Image

    if name == "grace_hopper":
        import matplotlib.cbook as cbook

        return Image.open(cbook.get_sample_data("grace_hopper.jpg", asfileobj=False)).convert("RGB")
    from sklearn.datasets import load_sample_image

    return Image.fromarray(load_sample_image(f"{name}.jpg"))


def main() -> int:
    import torch
    import torch.nn.functional as F
    from torchvision.models import ResNet18_Weights, resnet18

    torch.set_num_threads(2)
    weights = ResNet18_Weights.IMAGENET1K_V1
    model = resnet18(weights=weights).eval()
    categories = weights.meta["categories"]
    preprocess = weights.transforms()                       # resize 256, center crop 224, ImageNet statistics
    photo = load_photo(PHOTO)
    x = preprocess(photo)[None]
    mean = torch.tensor(preprocess.mean)[:, None, None]
    std = torch.tensor(preprocess.std)[:, None, None]
    shown = (x[0] * std + mean).clamp(0, 1)                 # the cropped image the network sees, in [0, 1]

    store = {}

    def hook(name):
        def save(module, inputs, output):                   # returns None: the output is left unchanged
            store[name] = output
            output.register_hook(lambda grad: store.__setitem__(name + "_grad", grad))
        return save

    handles = [getattr(model, name).register_forward_hook(hook(name)) for name in LAYERS]
    scores = model(x)
    top = int(scores.argmax(1))
    model.zero_grad()
    scores[0, top].backward()
    for h in handles:
        h.remove()

    maps, sizes = [], []
    for name in LAYERS:
        A, G = store[name].detach(), store[name + "_grad"]
        cam = F.relu((G.mean(dim=(2, 3), keepdim=True) * A).sum(1, keepdim=True))
        cam = cam / cam.amax().clamp_min(1e-12)
        sizes.append(int(A.shape[-1]))
        up = F.interpolate(cam, size=(STORE, STORE), mode="bilinear", align_corners=False)[0, 0]
        maps.append(up.numpy())
    image = F.interpolate(shown[None], size=(STORE, STORE), mode="bilinear", align_corners=False)[0]
    OUT.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(OUT / "gradcam_couches.npz", image=(image.permute(1, 2, 0).numpy() * 255).round().astype(np.uint8),
                        maps=np.stack(maps).astype(np.float16))
    meta = {"photo": PHOTO, "class": categories[top], "class_index": top,
            "probability": round(float(scores.detach().softmax(1)[0, top]), 4), "layers": list(LAYERS),
            "map_sizes": sizes, "input": SIZE}
    (OUT / "gradcam_couches.json").write_text(json.dumps(meta, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(meta)
    return 0


if __name__ == "__main__":
    sys.exit(main())
