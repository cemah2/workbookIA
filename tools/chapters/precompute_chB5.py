#!/usr/bin/env python
"""Precompute what the visuals of chapter B5 show of trained diffusion models (V7, session 80; used by Claude).

    python tools/chapters/precompute_chB5.py      # ≈ 6 min on two CPU cores, writes data/precomputed/chB5/*.npz

Nothing here is trained in a notebook cell: the animation of the sheet (figures_chB5.py), the warm-up of the notebook
and its manipulations read these files (FAST_MODE budget, AMÉLIORATIONS §2.7). Two models of the fast mode:

- the **reference U-Net** of ``wb.diffusion`` (``reference_model(fast=True)``: channels 16-32-64, the recipe of
  Ex B5.23, T = 400, linear schedule with bounds × 1000 / T), trained once and cached in ``checkpoints_dir()`` (the
  notebook of solutions reloads the same file);
- a **conditional U-Net on Fashion-MNIST** trained here with the recipe of Ex B5.27 in fast mode (2 epochs on the
  10 000 images of the frozen subset, EMA 0.99, label dropout 0.1), but with its own seed (5520), so that its images
  are not those of the notebook.

Files (images stored as uint8, 0-255; every random draw has its own seed, 5501 to 5530, none of the notebook's):

- ``reverse.npz``: DDPM (posterior variance, x̂₀ clipped to [−1, 1]) of the reference U-Net from 16 pure noises:
  ``xt`` and ``x0hat`` (16, K, 28, 28) at the K indices ``steps`` (from T − 1 down to 0), ``alpha_bars`` at those
  indices, and ``final`` (16, 28, 28), the generated digits;
- ``ddim_grid.npz``: 64 digits of the reference U-Net from the same 64 noises for each setting: DDIM with
  ``steps`` ∈ {5, 10, 20, 50, 100} and η ∈ {0, 1}, and DDPM with all the T steps (``images`` (11, 64, 28, 28), the
  labels in ``names``); for each setting, ``fd``, the Fréchet distance of 256 samples to 2 000 test digits (features of
  the MNIST classifier of ``wb.diffusion``) and ``seconds``, the measured time of the 64 images on two CPU cores;
  ``floor``, the distance of 256 real digits;
- ``guidance.npz``: the conditional U-Net, DDIM 20 steps, the same 16 noises per class for every w ∈ {0, 1, 3, 7}:
  ``images`` (4, 10, 16, 28, 28); per w, ``acc`` (share recognised as the requested class by the Fashion-MNIST
  classifier of ``wb.diffusion``) and ``div`` (mean over the classes of the mean standard deviation of the features),
  measured on the 160 images; ``real_div``, the same diversity for 160 real test images.

The settings are none of an exercise's answers: B5.24 compares DDPM and DDIM 50 steps on the learner's model by the
classifier's confidence; B5.25 measures its own model on ``STEPS_25`` and reads its answers in the full protocol;
B5.26 reads the table of ``wbd.precomputed("guidance_26")`` (another model, other seeds, 200 images per w).
"""

from __future__ import annotations

import math
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "solutions"))

import torch  # noqa: E402

from wb import diffusion as wbd  # noqa: E402

OUT = ROOT / "data" / "precomputed" / "chB5"
torch.set_num_threads(2)


def to_uint8(x) -> np.ndarray:
    arr = x.detach().cpu().numpy() if torch.is_tensor(x) else np.asarray(x)
    return np.round(np.clip((arr + 1) / 2, 0, 1) * 255).astype(np.uint8).reshape(len(arr), 28, 28)


def frechet(feats_a: np.ndarray, feats_b: np.ndarray) -> float:
    from scipy import linalg

    mu_a, mu_b = feats_a.mean(0), feats_b.mean(0)
    ca, cb = np.cov(feats_a, rowvar=False), np.cov(feats_b, rowvar=False)
    root = linalg.sqrtm(ca @ cb).real
    return float(((mu_a - mu_b) ** 2).sum() + np.trace(ca + cb - 2 * root))


# --- 1. the reverse chain of the reference U-Net ------------------------------------------------------------------
def reverse_chain(model, ab: np.ndarray, n: int, keep: list[int], seed: int) -> dict:
    """DDPM like wbd.sample_ddpm (posterior variance, x̂₀ clipped), keeping x_t and x̂₀ at the indices ``keep``."""
    ab_prev = np.concatenate([[1.0], ab[:-1]])
    betas = 1.0 - ab / ab_prev
    x = torch.randn((n, 1, 28, 28), generator=torch.Generator().manual_seed(seed)).double().numpy()
    rng = np.random.default_rng(seed + 1)
    xt, x0s = [], []
    for t in range(len(ab) - 1, -1, -1):
        eps = wbd.predict_eps(model, torch.as_tensor(x, dtype=torch.float32), t).double().numpy()
        x0 = np.clip((x - math.sqrt(1 - ab[t]) * eps) / math.sqrt(ab[t]), -1, 1)
        if t in keep:
            xt.append(x.copy())
            x0s.append(x0.copy())
        mean = (betas[t] * math.sqrt(ab_prev[t]) * x0 + (1 - ab_prev[t]) * math.sqrt(1 - betas[t]) * x) / (1 - ab[t])
        x = mean + (math.sqrt(betas[t] * (1 - ab_prev[t]) / (1 - ab[t])) * rng.standard_normal(x.shape) if t > 0 else 0)
    return {"xt": np.stack([to_uint8(v) for v in xt], axis=1), "x0hat": np.stack([to_uint8(v) for v in x0s], axis=1),
            "final": to_uint8(x)}


# --- 2. DDIM with eta ----------------------------------------------------------------------------------------------
def sample_ddim_eta(model, x_T, ab: np.ndarray, steps: int, eta: float, seed: int):
    """wbd.sample_ddim (x̂₀ clipped, noise recomputed) with the stochastic term of eta (Song et al., eq. 16)."""
    rng = np.random.default_rng(seed)
    seq = [int(t) for t in wbd.ddim_timesteps(len(ab), steps)] + [-1]
    x = x_T.detach().double().numpy()
    for t, t_prev in zip(seq[:-1], seq[1:]):
        eps = wbd.predict_eps(model, torch.as_tensor(x, dtype=torch.float32), t).double().numpy()
        x0 = np.clip((x - math.sqrt(1 - ab[t]) * eps) / math.sqrt(ab[t]), -1, 1)
        eps = (x - math.sqrt(ab[t]) * x0) / math.sqrt(1 - ab[t])
        a, a_prev = ab[t], (ab[t_prev] if t_prev >= 0 else 1.0)
        sigma = eta * math.sqrt((1 - a_prev) / (1 - a)) * math.sqrt(1 - a / a_prev)
        x = math.sqrt(a_prev) * x0 + math.sqrt(max(1 - a_prev - sigma ** 2, 0.0)) * eps
        if sigma > 0:
            x = x + sigma * rng.standard_normal(x.shape)
    return torch.as_tensor(x, dtype=torch.float32)


def ddim_grid(model, ab: np.ndarray, clf) -> dict:
    real = wbd.image_subset("mnist", 2000, split="test")
    real_feats = wbd.features(clf, real.images)
    other = wbd.image_subset("mnist", 2256, split="test").images[2000:]          # 256 other real digits
    floor = frechet(real_feats, wbd.features(clf, other))
    x_T = torch.randn((256, 1, 28, 28), generator=torch.Generator().manual_seed(5510))
    names, images, fds, secs = [], [], [], []
    settings = [(n, eta) for eta in (0.0, 1.0) for n in (5, 10, 20, 50, 100)] + [(len(ab), None)]
    for n, eta in settings:
        if eta is None:
            start = time.perf_counter()
            wbd.sample_ddpm(model, x_T[:64], ab, rng=5511)
            seconds = time.perf_counter() - start
            out = torch.cat([wbd.sample_ddpm(model, x_T[i:i + 64], ab, rng=5511 + i) for i in range(0, 256, 64)])
            names.append(f"DDPM {n}")
        else:
            start = time.perf_counter()
            sample_ddim_eta(model, x_T[:64], ab, n, eta, seed=5512)
            seconds = time.perf_counter() - start
            out = sample_ddim_eta(model, x_T, ab, n, eta, seed=5512)
            names.append(f"DDIM {n} eta {int(eta)}")
        images.append(to_uint8(out[:64]))
        fds.append(frechet(real_feats, wbd.features(clf, out.clamp(-1, 1))))
        secs.append(seconds)
        print(f"  {names[-1]:>16}: FD {fds[-1]:6.1f}, {seconds:5.1f} s for 64 images", flush=True)
    return {"images": np.stack(images), "names": np.array(names), "fd": np.array(fds), "seconds": np.array(secs),
            "floor": np.array(floor)}


# --- 3. the conditional U-Net on Fashion-MNIST ------------------------------------------------------------------
def guidance_grid() -> dict:
    s = wbd.unet_settings(True) | {"epochs": 2, "ema": 0.99, "p_uncond": 0.1, "seed": 5520}
    data = wbd.image_subset("fashion", s["n_train"])
    torch.manual_seed(s["seed"])
    model = wbd.TinyUNet(s["T"], channels=s["channels"], t_dim=s["t_dim"], n_classes=10)
    ema = wbd.TinyUNet(s["T"], channels=s["channels"], t_dim=s["t_dim"], n_classes=10)
    ema.load_state_dict(model.state_dict())
    ab = wbd.alpha_bars(wbd.schedule_betas("linear", s["T"]))
    start = time.perf_counter()
    wbd.train_unet(model, ema, data.images, s, torch.Generator().manual_seed(s["seed"] + 1), ab, labels=data.labels)
    print(f"  conditional U-Net trained in {time.perf_counter() - start:.0f} s", flush=True)
    clf = wbd.classifier("fashion")
    y = torch.arange(10).repeat_interleave(16)
    x_T = torch.randn((160, 1, 28, 28), generator=torch.Generator().manual_seed(5521))
    images, acc, div = [], [], []
    for w in (0, 1, 3, 7):
        out = wbd.sample_ddim(ema, x_T, ab, 20, y=y, w=float(w)).clamp(-1, 1)
        feats = wbd.features(clf, out)
        acc.append(float(np.mean(wbd.predict(clf, out) == y.numpy())))
        div.append(float(np.mean([feats[y.numpy() == c].std(axis=0).mean() for c in range(10)])))
        images.append(to_uint8(out).reshape(10, 16, 28, 28))
        print(f"  w = {w}: classe reconnue {acc[-1]:.2f}, diversité {div[-1]:.3f}", flush=True)
    real = wbd.image_subset("fashion", 2000, split="test")
    pick = np.concatenate([np.flatnonzero(real.labels.numpy() == c)[:16] for c in range(10)])
    rf = wbd.features(clf, real.images[pick])
    real_div = float(np.mean([rf[16 * c:16 * (c + 1)].std(axis=0).mean() for c in range(10)]))
    return {"images": np.stack(images), "w": np.array([0, 1, 3, 7]), "acc": np.array(acc), "div": np.array(div),
            "real_div": np.array(real_div)}


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    model, _ = wbd.reference_model(fast=True)
    T = wbd.n_steps(True)
    ab = wbd.alpha_bars(wbd.schedule_betas("linear", T))
    keep = [399, 359, 319, 279, 239, 199, 159, 119, 89, 59, 34, 14, 0]
    start = time.perf_counter()
    rev = reverse_chain(model, ab, 16, keep, seed=5501)
    np.savez_compressed(OUT / "reverse.npz", steps=np.array(keep), alpha_bars=ab[keep], **rev)
    print(f"reverse.npz written ({time.perf_counter() - start:.0f} s)", flush=True)
    grid = ddim_grid(model, ab, wbd.classifier("mnist"))
    np.savez_compressed(OUT / "ddim_grid.npz", T=np.array(T), **grid)
    print("ddim_grid.npz written", flush=True)
    np.savez_compressed(OUT / "guidance.npz", **guidance_grid())
    print("guidance.npz written", flush=True)
    for f in sorted(OUT.glob("*.npz")):
        print(f"  {f.name}: {f.stat().st_size / 1024:.0f} ko")
    return 0


if __name__ == "__main__":
    sys.exit(main())
