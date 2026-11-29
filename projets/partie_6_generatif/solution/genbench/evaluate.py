"""The evaluation of genbench: the features of the reference classifier, the Fréchet distance between real and
generated images, the classes of the samples (mode collapse), their nearest neighbours in the training set
(memorization), the samples themselves and the interpolations of the gallery, still and animated (chapters 25 and 27).

    real = classifier_features(clf, val_images)
    fake = classifier_features(clf, sample_images(G, 2000, seed=1))
    frechet_distance(real, fake), class_report(clf, sample_images(G, 2000, seed=1))
    distances, indices = nearest_neighbors(samples, train_images)

Every image is a float tensor (N, 1, 28, 28) in [0, 1].
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from .models import ConvVAE


# ---------------------------------------------------------------------------------------------- the reference classifier
def classifier_features(model: nn.Module, images: torch.Tensor, batch_size: int = 500) -> np.ndarray:
    """The features ``model.features(x)`` of the images, computed in evaluation mode and without a graph, by
    mini-batches of batch_size: a float64 NumPy array (N, n_features). The model goes back to its previous mode."""
    was_training = model.training
    model.eval()
    try:
        with torch.no_grad():
            out = [model.features(images[i:i + batch_size]) for i in range(0, len(images), batch_size)]
    finally:
        model.train(was_training)
    return torch.cat(out).double().cpu().numpy()


def predict_proba(model: nn.Module, images: torch.Tensor, batch_size: int = 500) -> np.ndarray:
    """The probabilities (N, 10) of the classes (softmax of the logits), in evaluation mode, without a graph, by
    mini-batches; a float64 NumPy array. The model goes back to its previous mode."""
    was_training = model.training
    model.eval()
    try:
        with torch.no_grad():
            out = [torch.softmax(model(images[i:i + batch_size]), dim=1) for i in range(0, len(images), batch_size)]
    finally:
        model.train(was_training)
    return torch.cat(out).double().cpu().numpy()


def accuracy(model: nn.Module, images: torch.Tensor, labels: torch.Tensor) -> float:
    """The share of images whose most probable class (predict_proba) is the label."""
    return float(np.mean(predict_proba(model, images).argmax(axis=1) == np.asarray(torch.as_tensor(labels).cpu())))


def frechet_distance(real_features: np.ndarray, fake_features: np.ndarray) -> float:
    """Provided: the squared Fréchet distance between two Gaussians fitted to two sets of features (n, d), the
    formula of the FID (chapter 27). It calls mylearn.gen_metrics.frechet_distance_from_features, the function of
    exercise 27.22, when your library has it; otherwise (the fast track does not write 27.22, or the delivered
    project runs without mylearn) the same formula computed here with scipy.linalg.sqrtm, as pytorch-fid does."""
    try:
        from mylearn.gen_metrics import frechet_distance_from_features
    except Exception:                      # no mylearn (a delivered project) or no gen_metrics module
        frechet_distance_from_features = None
    if frechet_distance_from_features is not None:
        try:
            return float(frechet_distance_from_features(real_features, fake_features))
        except NotImplementedError:        # gen_metrics.py copied, 27.22 not written (fast track)
            pass
    from scipy import linalg
    a, b = np.asarray(real_features, dtype=np.float64), np.asarray(fake_features, dtype=np.float64)
    mu1, mu2 = a.mean(axis=0), b.mean(axis=0)
    s1, s2 = np.atleast_2d(np.cov(a, rowvar=False)), np.atleast_2d(np.cov(b, rowvar=False))
    root = linalg.sqrtm(s1 @ s2).real
    return float(max(np.sum((mu1 - mu2) ** 2) + np.trace(s1) + np.trace(s2) - 2.0 * np.trace(root), 0.0))


# ---------------------------------------------------------------------------------------------- the generators
def decode_codes(model: nn.Module, codes: torch.Tensor, labels: torch.Tensor | None = None,
                 batch_size: int = 500) -> torch.Tensor:
    """The images in [0, 1], float tensor (N, 1, 28, 28) on the CPU, made from the codes (N, latent_dim) by a
    generator, in evaluation mode, without a graph, by mini-batches: ``sigmoid(model.decode(z))`` for a VAE (a model
    with a decode method), ``(model(z, labels) + 1) / 2`` for a GAN generator (labels only for a conditional one).
    Codes and labels are moved to the device of the model's parameters. The model goes back to its previous mode."""
    device = next(model.parameters()).device
    was_training = model.training
    model.eval()
    try:
        out = []
        with torch.no_grad():
            for i in range(0, len(codes), batch_size):
                z = codes[i:i + batch_size].to(device)
                if hasattr(model, "decode"):
                    out.append(torch.sigmoid(model.decode(z)).cpu())
                else:
                    y = None if labels is None else labels[i:i + batch_size].to(device)
                    out.append(((model(z, y) + 1) / 2).cpu())
    finally:
        model.train(was_training)
    return torch.cat(out)


def sample_images(model: nn.Module, n: int, seed: int, labels: torch.Tensor | None = None) -> torch.Tensor:
    """n new images in [0, 1] (n, 1, 28, 28) from a generator (a ConvVAE or a Generator): the codes
    ``torch.randn(n, model.latent_dim, generator=torch.Generator().manual_seed(seed))`` (the prior N(0, I)), given to
    decode_codes. Same seed, same images; PyTorch's global random state is not touched."""
    codes = torch.randn(n, model.latent_dim, generator=torch.Generator().manual_seed(seed))
    return decode_codes(model, codes, labels)


def kl_per_latent(model: ConvVAE, images: torch.Tensor, batch_size: int = 500) -> np.ndarray:
    """The KL divergence of each latent, 0.5 * (mu^2 + exp(log_var) - 1 - log_var), averaged over the images, from
    ``model.encode`` in evaluation mode and without a graph: a float64 NumPy array (latent_dim,). A latent whose
    mean KL is below 0.01 nat is inactive (its q(z|x) is the prior whatever x: posterior collapse). The model goes
    back to its previous mode."""
    was_training = model.training
    model.eval()
    total = torch.zeros(model.latent_dim, dtype=torch.float64)
    try:
        with torch.no_grad():
            for i in range(0, len(images), batch_size):
                mu, log_var = model.encode(images[i:i + batch_size])
                total += (0.5 * (mu.pow(2) + log_var.exp() - 1.0 - log_var)).double().sum(dim=0).cpu()
    finally:
        model.train(was_training)
    return (total / len(images)).numpy()


def interpolate(model: nn.Module, z0: torch.Tensor, z1: torch.Tensor, n_steps: int, method: str = "slerp",
                label: int | None = None) -> torch.Tensor:
    """The images (n_steps, 1, 28, 28) in [0, 1] decoded along a path from the code z0 to the code z1 (latent_dim,):
    the codes of ``mylearn.vae.interpolate_latents(z0, z1, n_steps, method)`` (your function of exercise 25.20,
    imported INSIDE this function, with NumPy arrays), as float32, given to decode_codes; for a conditional
    generator, the same label for every step."""
    from mylearn.vae import interpolate_latents
    codes = interpolate_latents(z0.detach().double().numpy(), z1.detach().double().numpy(), n_steps, method)
    codes = torch.as_tensor(np.asarray(codes), dtype=torch.float32)
    labels = None if label is None else torch.full((n_steps,), int(label), dtype=torch.int64)
    return decode_codes(model, codes, labels)


def interpolation_gif(path: str | Path, paths: list[torch.Tensor], titles: list[str], fps: float = 7.0):
    """Provided: the animated gallery. Writes a looping GIF at path (a name ending in .gif) and, next to it, the PNG of
    its last frame (same name, .png) for a reader whose viewer does not play GIFs. paths: 2 to 6 image paths
    (n_steps, 1, 28, 28) in [0, 1], the outputs of interpolate, all with the same n_steps (8 to 16; an odd number puts
    the middle at t = 0.5); titles: one per path (a "\\n" splits a title in two lines). One panel per path, side by
    side, and under them the position t on the path. The animation goes back and forth along the paths (about 3 s)
    and stops on their middle, which the PNG shows. Uses wb.anim (the GIFs of the workbook: one palette,
    deterministic, < 1 MB); returns its GifInfo (path, png, n_frames, size, seconds, bytes)."""
    from wb import anim

    n_steps = len(paths[0])
    if (len(paths) != len(titles) or not 2 <= len(paths) <= 6 or any(len(p) != n_steps for p in paths)
            or not 8 <= n_steps <= 16):
        raise ValueError(f"expected 2 to 6 paths of 8 to 16 images and one title each, got {len(titles)} titles and "
                         f"paths of {[len(p) for p in paths]} images")
    pictures = [p.detach().cpu().numpy()[:, 0] for p in paths]
    there_and_back = list(range(n_steps)) + list(range(n_steps - 2, 0, -1))
    middle = there_and_back.index(n_steps // 2)
    order = there_and_back[middle + 1:] + there_and_back[:middle + 1]          # ends on the middle (the PNG)

    def setup(fig):                       # fixed margins: the panels must not move from one frame to the next
        fig.set_layout_engine("none")
        grid = fig.add_gridspec(2, len(paths), height_ratios=[6, 1], left=0.01, right=0.99, top=0.86, bottom=0.03,
                                wspace=0.12, hspace=0.25)
        return [fig.add_subplot(grid[0, k]) for k in range(len(paths))], fig.add_subplot(grid[1, :])

    def draw(axes, t):
        panels, ax_t = axes
        for ax, picture, title in zip(panels, pictures, titles):
            ax.imshow(picture[t], cmap="gray", vmin=0, vmax=1, interpolation="nearest")
            ax.set_title(title, fontsize=8.5)
            ax.set_axis_off()
        u = t / (n_steps - 1)
        ax_t.plot([0, 1], [0, 0], color="0.75", lw=3, solid_capstyle="round")
        ax_t.plot([0, u], [0, 0], color="#e8590c", lw=3, solid_capstyle="round")
        ax_t.plot([u], [0], "o", color="#e8590c", ms=8)
        ax_t.text(0.5, 0.9, f"position sur le chemin : t = {u:.2f}", ha="center", va="bottom", fontsize=9)
        ax_t.text(0, -0.9, "départ", ha="left", va="top", fontsize=8, color="0.4")
        ax_t.text(1, -0.9, "arrivée", ha="right", va="top", fontsize=8, color="0.4")
        ax_t.set(xlim=(-0.03, 1.03), ylim=(-2, 2.2))
        ax_t.set_axis_off()

    return anim.gif(Path(path), draw, order, fps=fps, hold_last=0.8, size=(720, 250), colors=64, setup=setup)


# ---------------------------------------------------------------------------------------------- the protocol
def class_report(classifier: nn.Module, images: torch.Tensor, n_classes: int = 10) -> dict:
    """What the reference classifier sees in a set of images (mode collapse): {"counts": the number of images
    predicted in each class (a list of n_classes ints), "entropy": the entropy of the shares of these counts, in
    nats, divided by ln(n_classes) (1 when every class has the same share, 0 when all are in one class),
    "max_share": the largest share, "confidence": the mean, over the images, of the probability of their predicted
    class}. Probabilities from predict_proba."""
    proba = predict_proba(classifier, images)
    counts = np.bincount(proba.argmax(axis=1), minlength=n_classes)
    shares = counts / counts.sum()
    nonzero = shares[shares > 0]
    entropy = float(-(nonzero * np.log(nonzero)).sum() / np.log(n_classes))
    return {"counts": [int(c) for c in counts], "entropy": entropy, "max_share": float(shares.max()),
            "confidence": float(proba.max(axis=1).mean())}


def nearest_neighbors(queries: torch.Tensor, references: torch.Tensor,
                      batch_size: int = 1000) -> tuple[np.ndarray, np.ndarray]:
    """For each query image, its nearest reference image in pixel space (memorization): (distances, indices), two
    NumPy arrays (N,), the Euclidean distance between the flattened images (float64, NOT squared) and the index of
    the nearest reference (int64; the first one in case of a tie). Computed by blocks of batch_size queries
    (torch.cdist), so that the memory stays bounded; each block goes to the device of the references."""
    refs = references.reshape(len(references), -1).double()
    distances, indices = [], []
    for i in range(0, len(queries), batch_size):
        block = queries[i:i + batch_size].reshape(-1, refs.shape[1]).double().to(refs.device)
        d, j = torch.cdist(block, refs).min(dim=1)
        distances.append(d.cpu())
        indices.append(j.cpu())
    return torch.cat(distances).numpy(), torch.cat(indices).numpy().astype(np.int64)


def image_grid(images: torch.Tensor, nrow: int, pad: int = 2) -> np.ndarray:
    """Provided: a 2-D NumPy array that puts images (N, 1, H, W) in [0, 1] on a grid of nrow images per row,
    separated by pad pixels of value 1 (white), for plt.imshow(grid, cmap="gray_r" or "gray")."""
    images = images.detach().cpu().numpy()[:, 0]
    n, h, w = images.shape
    rows = (n + nrow - 1) // nrow
    grid = np.ones((rows * (h + pad) + pad, nrow * (w + pad) + pad))
    for k, image in enumerate(images):
        r, c = divmod(k, nrow)
        grid[pad + r * (h + pad): pad + r * (h + pad) + h, pad + c * (w + pad): pad + c * (w + pad) + w] = image
    return grid
