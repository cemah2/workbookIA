#!/usr/bin/env python
"""Precompute the style transfer behind the animation of chapter 28 (V7, session 80; used by Claude).

    python tools/chapters/precompute_ch28.py        # ≈ 15 s on a CPU, writes data/precomputed/ch28/transfer.npz

Nothing here runs in a notebook cell or in figures_ch28.py: the animation ``anim_transfert_style.gif`` of the sheet
(and the mise en bouche of the notebook, which shows it) reads this file (FAST_MODE budget, AMÉLIORATIONS §2.7).

One style transfer in the conventions of the notebook's part C (SqueezeNet 1.1 frozen, content loss = mean of the
squared differences, style loss = sum of the squared differences of the normalised Gram matrices of ``conv1``,
``fire2``, ``fire3``, ``fire5``, total variation as in 28.18, Adam on the pixels clamped to [0, 1]), **started from a
noise**. From a noise, the weights of part C (α = 1, β = 10, λ = 0.05, content at ``fire6``) leave the scene
unreadable after 500 steps: the content goes to ``fire3`` and ``fire5`` with α = 10, β = 0.3, λ = 0.2 (tried by hand,
session 80). the photo « china » (CC BY 2.0) painted in the style of *La Grande Vague* (Hokusai, public
domain), 160 pixels wide, ``STEPS`` steps. Stored: the image every ``EVERY`` steps (uint8), the three weighted terms
at every step, the content photo and the painting (uint8). This is none of the notebook's cases: 28.20 reads three
transfers of *La Nuit étoilée* (150 steps), 28.23 starts from the photo, 28.29 paints the flower; the seed (2801) is
none of the notebook's.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

import wb.datasets as wbd  # noqa: E402

OUT = ROOT / "data" / "precomputed" / "ch28"
LAYERS = {"conv1": 1, "fire2": 3, "fire3": 4, "fire5": 7}
CONTENT_LAYERS = ["fire3", "fire5"]
STYLE_LAYERS = ["conv1", "fire2", "fire3", "fire5"]
ALPHA, BETA, TV = 10.0, 0.3, 0.2       # from a noise (see above)
SIZE, STEPS, EVERY, LR, SEED = 160, 500, 25, 0.05, 2801


def extract(net, x, layers):
    acts, handles = {}, []
    for name, index in layers.items():
        handles.append(net[index].register_forward_hook(lambda m, i, o, name=name: acts.__setitem__(name, o)))
    try:
        net(x)
    finally:
        for h in handles:
            h.remove()
    return acts


def gram(a):
    c, h, w = a.shape[-3:]
    flat = a.reshape(*a.shape[:-2], h * w)
    return flat @ flat.transpose(-1, -2) / (c * h * w)


def tv_loss(x):
    return ((x[..., 1:, :] - x[..., :-1, :]) ** 2).sum() + ((x[..., :, 1:] - x[..., :, :-1]) ** 2).sum()


def main() -> int:
    torch.set_num_threads(1)                       # fewer threads, closer runs (not bit-for-bit guaranteed)
    torch.manual_seed(SEED)
    net, mean, std = wbd.load_pretrained("squeezenet1_1")
    norm = lambda x: (x - mean) / std             # noqa: E731
    content = wbd.load_sample_image("china", SIZE)
    style = wbd.load_style_image("great_wave", SIZE, allow_download=False)
    c, s = torch.tensor(content)[None], torch.tensor(style)[None]
    with torch.no_grad():
        tc = {n: extract(net, norm(c), {n: LAYERS[n]})[n] for n in CONTENT_LAYERS}
        acts_s = extract(net, norm(s), {n: LAYERS[n] for n in STYLE_LAYERS})
        ts = {n: gram(acts_s[n]) for n in STYLE_LAYERS}
    x = torch.rand(c.shape, generator=torch.Generator().manual_seed(SEED)).requires_grad_(True)
    opt = torch.optim.Adam([x], lr=LR)
    frames, terms = [], []
    for step in range(STEPS + 1):
        acts = extract(net, norm(x), LAYERS)
        t_c = ALPHA * sum(F.mse_loss(acts[n], tc[n]) for n in CONTENT_LAYERS)
        t_s = BETA * sum(((gram(acts[n]) - ts[n]) ** 2).sum() for n in STYLE_LAYERS)
        t_tv = TV * tv_loss(x)
        terms.append([float(t_c.detach()), float(t_s.detach()), float(t_tv.detach())])
        if step % EVERY == 0:
            frames.append(np.round(x.detach()[0].numpy().transpose(1, 2, 0) * 255).astype(np.uint8))
        if step == STEPS:
            break
        opt.zero_grad()
        (t_c + t_s + t_tv).backward()
        opt.step()
        with torch.no_grad():
            x.clamp_(0, 1)
    OUT.mkdir(parents=True, exist_ok=True)
    to8 = lambda a: np.round(a.transpose(1, 2, 0) * 255).astype(np.uint8)   # noqa: E731
    np.savez_compressed(OUT / "transfer.npz", frames=np.stack(frames), terms=np.array(terms, dtype=np.float32),
                        content=to8(content), style=to8(style), every=EVERY, steps=STEPS)
    t = np.array(terms)
    print(f"✅ {OUT.relative_to(ROOT)}/transfer.npz: {len(frames)} images, terms at step 0 {t[0].round(2)}, "
          f"at the end {t[-1].round(2)} ({(OUT / 'transfer.npz').stat().st_size / 1000:.0f} ko)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
