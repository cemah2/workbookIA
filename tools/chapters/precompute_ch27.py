#!/usr/bin/env python
"""Precompute the small trainings behind the two animations of chapter 27 (used by Claude).

    python tools/chapters/precompute_ch27.py        # ≈ 1 min on a CPU, writes data/precomputed/ch27/*.npz

Nothing here is trained by figures_ch27.py, which only reads these files (its output is then the same bytes from one
run to the next; this script is not bit-for-bit reproducible across machines, so it is only run again to change the
trainings). Both use the standard loop of the chapter (one step of D on reals + detached fakes, one step of G through
D with the label 1, Adam with betas (0.5, 0.999)):

- ``gan1d.npz``: a toy GAN (G: 4 -> 16 -> 16 -> 1, D: 1 -> 16 -> 16 -> 1, LeakyReLU 0.2, D returns a logit) on 8 000
  numbers drawn from N(-2 ; 0.7²), mini-batches of 64, lr 3e-4 for both, 12 epochs; at 18 moments (steps 0, 40, …,
  480, then the ends of epochs 5, 6, 8, 10 and 12): 2 000 numbers made from a fixed noise, D(x) on a grid of x, and
  the mean of loss_d over the last 25 steps;
- ``ring.npz``: a ring of 8 narrow gaussians (radius 1.5, standard deviation 0.02), G: 256 -> 128 -> 128 -> 2 (ReLU),
  D: 2 -> 128 -> 128 -> 1 (LeakyReLU 0.2), lr 2e-4 for both, fresh mini-batches of 256 points, 5 000 steps, twice:
  the plain discriminator, then the same one behind a minibatch standard deviation layer (ProGAN); every 250 steps,
  600 points made from a fixed noise;
- ``dcgan.npz`` (the opening of the notebook): a small DCGAN on the first 10 000 MNIST images of a fixed order (the
  architecture of the contract of 27.20, width 32, noise 64; Adam 2e-4, beta1 = 0.5, mini-batches of 64, 10 epochs):
  16 digits made from a fixed noise after epoch 1 and after epoch 10, as uint8 (0-255).

None of these settings is an exercise's: 27.12-27.17 use N(4 ; 1.25²) and mini-batches of 64 with lr 1e-3; 27.24 a
ring of radius 2 and standard deviation 0.05, a noise of size 2, and a discriminator thirty times faster.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]

import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402
from torch import nn  # noqa: E402

OUT = ROOT / "data" / "precomputed" / "ch27"
GRID_1D = np.linspace(-5.0, 2.0, 141)
STEPS_1D = [0, 40, 80, 120, 160, 200, 240, 280, 320, 360, 400, 440, 480]
EPOCHS_1D = [5, 6, 8, 10, 12]
RING = {"k": 8, "radius": 1.5, "std": 0.02}


def mlp(sizes, slope=0.2):
    layers = []
    for i, (a, b) in enumerate(zip(sizes, sizes[1:])):
        layers.append(nn.Linear(a, b))
        if i < len(sizes) - 2:
            layers.append(nn.LeakyReLU(slope))
    return nn.Sequential(*layers)


def gan_step(G, D, opt_g, opt_d, real, z):
    fake = G(z)
    lr_, lf = D(real), D(fake.detach())
    loss_d = (F.binary_cross_entropy_with_logits(lr_, torch.ones_like(lr_))
              + F.binary_cross_entropy_with_logits(lf, torch.zeros_like(lf)))
    opt_d.zero_grad()
    loss_d.backward()
    opt_d.step()
    lg = D(fake)
    loss_g = F.binary_cross_entropy_with_logits(lg, torch.ones_like(lg))
    opt_g.zero_grad()
    loss_g.backward()
    opt_g.step()
    return loss_d.item()


def gan1d() -> dict:
    torch.manual_seed(5)
    G, D = mlp([4, 16, 16, 1]), mlp([1, 16, 16, 1])
    data = torch.tensor(np.random.default_rng(105).normal(-2.0, 0.7, size=(8000, 1)), dtype=torch.float32)
    opt_g = torch.optim.Adam(G.parameters(), lr=3e-4, betas=(0.5, 0.999))
    opt_d = torch.optim.Adam(D.parameters(), lr=3e-4, betas=(0.5, 0.999))
    gen = torch.Generator().manual_seed(5)
    z_fixed = torch.randn(2000, 4, generator=torch.Generator().manual_seed(7))
    grid = torch.tensor(GRID_1D, dtype=torch.float32).reshape(-1, 1)
    fakes, d_grid, loss_d, steps, epochs = [], [], [], [], []
    history: list[float] = []

    def snapshot(step, epoch):
        with torch.no_grad():
            fakes.append(G(z_fixed)[:, 0].numpy().astype(np.float32))
            d_grid.append(torch.sigmoid(D(grid))[:, 0].numpy().astype(np.float32))
            if history:
                loss_d.append(float(np.mean(history[-25:])))
            else:                                  # before any step: the loss of D on one mini-batch
                real, z = data[:64], torch.randn(64, 4, generator=torch.Generator().manual_seed(8))
                lr_, lf = D(real), D(G(z))
                loss_d.append(float((F.binary_cross_entropy_with_logits(lr_, torch.ones_like(lr_))
                                     + F.binary_cross_entropy_with_logits(lf, torch.zeros_like(lf))).item()))
        steps.append(step)
        epochs.append(epoch)

    snapshot(0, 0.0)
    step, per_epoch = 0, int(np.ceil(len(data) / 64))
    for epoch in range(1, 13):
        perm = torch.randperm(len(data), generator=gen)
        for i in range(0, len(data), 64):
            real = data[perm[i:i + 64]]
            history.append(gan_step(G, D, opt_g, opt_d, real, torch.randn(len(real), 4, generator=gen)))
            step += 1
            if step in STEPS_1D:
                snapshot(step, step / per_epoch)
        if epoch in EPOCHS_1D:
            snapshot(step, float(epoch))
    return {"grid": GRID_1D.astype(np.float32), "data": data[:2000, 0].numpy(), "fakes": np.stack(fakes),
            "d_grid": np.stack(d_grid), "loss_d": np.array(loss_d, dtype=np.float32), "steps": np.array(steps),
            "epochs": np.array(epochs, dtype=np.float32), "mu": np.float32(-2.0), "sigma": np.float32(0.7)}


class MinibatchStd(nn.Module):
    def forward(self, x):
        return torch.cat([x, x.std(dim=0, keepdim=True).mean().expand(len(x), 1)], dim=1)


def ring_points(n, rng):
    j = rng.integers(RING["k"], size=n)
    a = 2 * np.pi * j / RING["k"]
    centers = RING["radius"] * np.stack([np.cos(a), np.sin(a)], axis=1)
    return (centers + rng.normal(0.0, RING["std"], size=(n, 2))).astype(np.float32)


def ring_run(minibatch_std: bool, steps: int = 5000, every: int = 250):
    torch.manual_seed(0)
    G = nn.Sequential(nn.Linear(256, 128), nn.ReLU(), nn.Linear(128, 128), nn.ReLU(), nn.Linear(128, 2))
    D = mlp([3 if minibatch_std else 2, 128, 128, 1])
    D = nn.Sequential(MinibatchStd(), D) if minibatch_std else D
    opt_g = torch.optim.Adam(G.parameters(), lr=2e-4, betas=(0.5, 0.999))
    opt_d = torch.optim.Adam(D.parameters(), lr=2e-4, betas=(0.5, 0.999))
    rng, gen = np.random.default_rng(0), torch.Generator().manual_seed(0)
    z_fixed = torch.randn(600, 256, generator=torch.Generator().manual_seed(9))
    shots = []
    for t in range(1, steps + 1):
        gan_step(G, D, opt_g, opt_d, torch.as_tensor(ring_points(256, rng)), torch.randn(256, 256, generator=gen))
        if t % every == 0:
            with torch.no_grad():
                shots.append(G(z_fixed).numpy().astype(np.float32))
    return np.stack(shots)


def dcgan(n_epochs: int = 10) -> dict:
    sys.path.insert(0, str(ROOT / "src"))
    import wb.datasets as wbd

    x, _ = wbd.load_mnist("train", flatten=False, normalize=True, seed=None)
    order = np.random.default_rng(2790).permutation(len(x))[:10_000]
    data = torch.tensor(x[order], dtype=torch.float32).reshape(-1, 1, 28, 28) * 2 - 1
    torch.manual_seed(2790)
    w, nz = 32, 64
    G = nn.Sequential(nn.Linear(nz, 2 * w * 49, bias=False), nn.BatchNorm1d(2 * w * 49), nn.ReLU(),
                      nn.Unflatten(1, (2 * w, 7, 7)),
                      nn.ConvTranspose2d(2 * w, w, 4, 2, 1, bias=False), nn.BatchNorm2d(w), nn.ReLU(),
                      nn.ConvTranspose2d(w, 1, 4, 2, 1), nn.Tanh())
    D = nn.Sequential(nn.Conv2d(1, w, 4, 2, 1), nn.LeakyReLU(0.2),
                      nn.Conv2d(w, 2 * w, 4, 2, 1, bias=False), nn.BatchNorm2d(2 * w), nn.LeakyReLU(0.2),
                      nn.Flatten(), nn.Linear(2 * w * 49, 1))
    for m in list(G.modules()) + list(D.modules()):
        if isinstance(m, (nn.Linear, nn.Conv2d, nn.ConvTranspose2d)):
            nn.init.normal_(m.weight, 0.0, 0.02)
            if m.bias is not None:
                nn.init.zeros_(m.bias)
        elif isinstance(m, (nn.BatchNorm1d, nn.BatchNorm2d)):
            nn.init.normal_(m.weight, 1.0, 0.02)
            nn.init.zeros_(m.bias)
    opt_g = torch.optim.Adam(G.parameters(), lr=2e-4, betas=(0.5, 0.999))
    opt_d = torch.optim.Adam(D.parameters(), lr=2e-4, betas=(0.5, 0.999))
    gen = torch.Generator().manual_seed(2790)
    z_fixed = torch.randn(16, nz, generator=torch.Generator().manual_seed(2791))
    shots = {}
    for epoch in range(1, n_epochs + 1):
        perm = torch.randperm(len(data), generator=gen)
        for i in range(0, len(data), 64):
            real = data[perm[i:i + 64]]
            gan_step(G, D, opt_g, opt_d, real, torch.randn(len(real), nz, generator=gen))
        if epoch in (1, n_epochs):
            G.eval()
            with torch.no_grad():
                shots[epoch] = ((G(z_fixed)[:, 0].numpy() + 1) * 127.5).round().clip(0, 255).astype(np.uint8)
            G.train()
    return {"epoch1": shots[1], "last": shots[n_epochs], "n_epochs": np.int64(n_epochs)}


def main() -> int:
    torch.set_num_threads(1)
    OUT.mkdir(parents=True, exist_ok=True)
    if "--dcgan-only" not in sys.argv:
        np.savez_compressed(OUT / "gan1d.npz", **gan1d())
        plain, mbstd = ring_run(False), ring_run(True)
        np.savez_compressed(OUT / "ring.npz", plain=plain.astype(np.float16), mbstd=mbstd.astype(np.float16),
                            steps=np.arange(250, 5001, 250), data=ring_points(1500, np.random.default_rng(1)),
                            **{k: np.float32(v) for k, v in RING.items()})
    torch.set_num_threads(2)
    np.savez_compressed(OUT / "dcgan.npz", **dcgan())
    for p in sorted(OUT.glob("*.npz")):
        print(f"  {p.relative_to(ROOT)} : {p.stat().st_size / 1000:.0f} ko")
    return 0


if __name__ == "__main__":
    sys.exit(main())
