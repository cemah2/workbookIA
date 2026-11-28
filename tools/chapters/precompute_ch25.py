#!/usr/bin/env python
"""Precompute the small models behind the visuals of chapter 25 (V7, session 80; used by Claude).

    python tools/chapters/precompute_ch25.py        # ≈ 1 min on a CPU, writes data/precomputed/ch25/*.npz

Nothing here is trained in a notebook cell: the figures of the sheet (figures_ch25.py) and the two manipulations of
the notebook read these files (FAST_MODE budget, AMÉLIORATIONS §2.7). Every model is a dense MNIST model of the
notebook's family (``make_deep_ae``, ``VAE``), trained on the first 10 000 training images of a fixed order:

- ``latent_maps.npz``: an autoencoder and a VAE with 2 latents (12 epochs each): the codes of 2 000 test images and
  their digits, and the images that each decoder draws on a 9 × 9 grid of codes (the box of the AE codes; −3 … 3 for
  the VAE); also 12 codes drawn from N(0, I), decoded by each decoder;
- ``slerp.npz``: a VAE with 20 latents (12 epochs) and two codes drawn from N(0, I) (of 64 draws, the pair with the
  widest angle): the decoded images of the linear
  and spherical interpolations at t = 0, 0.1, …, 1, and the norm of the interpolated code at 101 values of t;
- ``beta.npz``: six VAEs with 20 latents (5 epochs each), β ∈ {0.1, 0.5, 1, 4, 10, 20}: 8 reconstructions of fixed
  test digits, 8 images decoded from fixed N(0, I) codes, the mean KL of each latent, the reconstruction and the KL.

Images are stored as uint8 (0-255). None of these numbers is an exercise's: 25.36 sweeps β ∈ {0.5, 1, 4, 16} with
16 latents on Fashion-MNIST; 25.18 and 25.33 train their own 2-latent models in the notebook, and the seeds
here (2591 to 2597) are none of the notebook's.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402
from torch import nn  # noqa: E402

import wb.datasets as wbd  # noqa: E402

OUT = ROOT / "data" / "precomputed" / "ch25"
BETAS = (0.1, 0.5, 1.0, 4.0, 10.0, 20.0)
T_IMAGES = np.round(np.linspace(0, 1, 11), 2)
T_NORMS = np.linspace(0, 1, 101)


def make_deep_ae(n_latent, hidden=(512, 256, 128)):
    sizes = [784, *hidden, n_latent]
    enc, dec = [], []
    for a, b in zip(sizes[:-1], sizes[1:]):
        enc += [nn.Linear(a, b), nn.ReLU()]
    for a, b in zip(sizes[::-1][:-1], sizes[::-1][1:]):
        dec += [nn.Linear(a, b), nn.ReLU()]
    return nn.Sequential(*enc[:-1]), nn.Sequential(*dec[:-1], nn.Sigmoid())


class VAE(nn.Module):
    def __init__(self, n_latent=20, hidden=(512, 256)):
        super().__init__()
        layers, n_in = [], 784
        for n_out in hidden:
            layers += [nn.Linear(n_in, n_out), nn.ReLU()]
            n_in = n_out
        self.encoder = nn.Sequential(*layers)
        self.to_mu, self.to_log_var = nn.Linear(n_in, n_latent), nn.Linear(n_in, n_latent)
        dec, n_in = [], n_latent
        for n_out in reversed(hidden):
            dec += [nn.Linear(n_in, n_out), nn.ReLU()]
            n_in = n_out
        self.decoder = nn.Sequential(*dec, nn.Linear(n_in, 784))

    def encode(self, x):
        h = self.encoder(x)
        return self.to_mu(h), self.to_log_var(h)

    def forward(self, x):
        mu, log_var = self.encode(x)
        return self.decoder(mu + torch.exp(0.5 * log_var) * torch.randn_like(mu)), mu, log_var


def train_ae(enc, dec, x, epochs, seed):
    torch.manual_seed(seed)
    params = list(enc.parameters()) + list(dec.parameters())
    opt = torch.optim.Adam(params, lr=1e-3)
    g = torch.Generator().manual_seed(seed)
    for _ in range(epochs):
        order = torch.randperm(len(x), generator=g)
        for i in range(0, len(x), 128):
            xb = x[order[i:i + 128]]
            loss = F.binary_cross_entropy(dec(enc(xb)), xb)
            opt.zero_grad()
            loss.backward()
            opt.step()


def train_vae(model, x, epochs, beta, seed):
    torch.manual_seed(seed)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    g = torch.Generator().manual_seed(seed)
    for _ in range(epochs):
        order = torch.randperm(len(x), generator=g)
        for i in range(0, len(x), 128):
            xb = x[order[i:i + 128]]
            logits, mu, log_var = model(xb)
            rec = F.binary_cross_entropy_with_logits(logits, xb, reduction="none").sum(1).mean()
            kl = 0.5 * (mu ** 2 + log_var.exp() - 1 - log_var).sum(1).mean()
            loss = rec + beta * kl
            opt.zero_grad()
            loss.backward()
            opt.step()


def to_u8(images) -> np.ndarray:
    return np.round(np.clip(np.asarray(images, dtype=np.float64), 0, 1) * 255).astype(np.uint8)


def vae_decode(model, z) -> np.ndarray:
    with torch.no_grad():
        return torch.sigmoid(model.decoder(torch.as_tensor(np.asarray(z, dtype=np.float32)))).numpy()


def vae_stats(model, x):
    with torch.no_grad():
        mu, log_var = model.encode(x)
        rec = F.binary_cross_entropy_with_logits(model.decoder(mu), x, reduction="sum").item() / len(x)
        per_latent = (0.5 * (mu ** 2 + log_var.exp() - 1 - log_var)).mean(0).numpy()
        images = torch.sigmoid(model.decoder(mu)).numpy()
    return rec, per_latent, images


def slerp(z0, z1, t):
    omega = np.arccos(np.clip(z0 @ z1 / (np.linalg.norm(z0) * np.linalg.norm(z1)), -1, 1))
    return (np.sin((1 - t) * omega) * z0 + np.sin(t * omega) * z1) / np.sin(omega)


def main() -> int:
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    OUT.mkdir(parents=True, exist_ok=True)
    xm, _ = wbd.load_mnist("train", flatten=True, normalize=True, seed=None)
    order = np.random.default_rng(2500).permutation(60_000)
    x = torch.as_tensor(xm[order[:10_000]])
    xt_np, yt = wbd.load_mnist("test", n=2000, flatten=True, normalize=True, seed=0)
    xt = torch.as_tensor(xt_np)

    # --- the latent maps: AE and VAE with 2 latents ----------------------------------------------------------------
    enc, dec = make_deep_ae(2)
    train_ae(enc, dec, x, 12, seed=2591)
    with torch.no_grad():
        ae_codes = enc(xt).numpy()
    lo, hi = np.percentile(ae_codes, 1, axis=0), np.percentile(ae_codes, 99, axis=0)
    pad = 0.05 * (hi - lo)
    ae_box = np.array([lo - pad, hi + pad])                  # [[x_min, y_min], [x_max, y_max]]
    n = 9
    gx, gy = np.linspace(ae_box[0, 0], ae_box[1, 0], n), np.linspace(ae_box[0, 1], ae_box[1, 1], n)
    ae_grid_codes = np.array([[a, b] for b in gy[::-1] for a in gx], dtype=np.float32)   # row 0 = top
    prior_draws = np.random.default_rng(2591).standard_normal((12, 2)).astype(np.float32)
    with torch.no_grad():
        ae_grid = dec(torch.as_tensor(ae_grid_codes)).numpy()
        ae_prior = dec(torch.as_tensor(prior_draws)).numpy()

    vae2 = VAE(2)
    train_vae(vae2, x, 12, 1.0, seed=2593)
    with torch.no_grad():
        vae_codes = vae2.encode(xt)[0].numpy()
    v = np.linspace(-3, 3, n)
    vae_grid_codes = np.array([[a, b] for b in v[::-1] for a in v], dtype=np.float32)
    vae_grid = vae_decode(vae2, vae_grid_codes)
    np.savez_compressed(OUT / "latent_maps.npz", labels=yt.astype(np.uint8),
                        ae_codes=ae_codes.astype(np.float32), vae_codes=vae_codes.astype(np.float32),
                        ae_box=ae_box.astype(np.float32), ae_grid=to_u8(ae_grid), vae_grid=to_u8(vae_grid),
                        prior_draws=prior_draws, ae_prior=to_u8(ae_prior),
                        vae_prior=to_u8(vae_decode(vae2, prior_draws)), grid_n=np.array(n))

    # --- slerp: a VAE with 20 latents, two codes of the prior ---------------------------------------------------------
    vae20 = VAE(20)
    train_vae(vae20, x, 12, 1.0, seed=2594)
    draws = np.random.default_rng(2529).standard_normal((64, 20))      # 64 codes of the prior; the pair kept is
    unit = draws / np.linalg.norm(draws, axis=1, keepdims=True)        # the one with the widest angle, so that
    cos = unit @ unit.T                                                # the straight line cuts well inside
    i, j = np.unravel_index(np.argmin(cos), cos.shape)
    z0, z1 = draws[i], draws[j]
    lin = np.array([(1 - t) * z0 + t * z1 for t in T_IMAGES])
    sph = np.array([slerp(z0, z1, t) for t in T_IMAGES])
    np.savez_compressed(OUT / "slerp.npz", t=T_IMAGES, linear=to_u8(vae_decode(vae20, lin)),
                        slerp=to_u8(vae_decode(vae20, sph)), t_norms=T_NORMS,
                        norm_linear=np.array([np.linalg.norm((1 - t) * z0 + t * z1) for t in T_NORMS]),
                        norm_slerp=np.array([np.linalg.norm(slerp(z0, z1, t)) for t in T_NORMS]),
                        d=np.array(20))

    # --- beta: six VAEs with 20 latents --------------------------------------------------------------------------------
    shown = xt[:8]
    z_fixed = np.random.default_rng(2597).standard_normal((8, 20)).astype(np.float32)
    recons, samples, kls, recs = [], [], [], []
    for beta in BETAS:
        model = VAE(20)
        train_vae(model, x, 5, beta, seed=2596)
        rec, per_latent, _ = vae_stats(model, xt)
        _, _, rec_images = vae_stats(model, shown)
        recons.append(to_u8(rec_images))
        samples.append(to_u8(vae_decode(model, z_fixed)))
        kls.append(per_latent)
        recs.append(rec)
        print(f"β = {beta:4}: rec {rec:6.1f} · KL {per_latent.sum():5.1f} · actifs {(per_latent > 0.05).sum()}")
    np.savez_compressed(OUT / "beta.npz", betas=np.array(BETAS), originals=to_u8(shown.numpy()),
                        recons=np.array(recons), samples=np.array(samples), kl_per_latent=np.array(kls),
                        rec=np.array(recs))
    for path in sorted(OUT.glob("*.npz")):
        print(f"{path.relative_to(ROOT)}: {path.stat().st_size / 1024:.0f} ko")
    return 0


if __name__ == "__main__":
    sys.exit(main())
