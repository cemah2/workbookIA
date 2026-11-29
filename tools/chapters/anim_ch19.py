"""The animations and the new figures of chapter 19 (V5, session 80), called by figures_ch19.py (used by Claude).

- ``anim_course_optimiseurs.gif`` (A4-03): the race of SGD, momentum, Nesterov and Adam on a narrow valley
  (curvatures 0.2 and 20), one step per frame, 60 frames: trails, losses, and the buffers of momentum and Adam as
  gauges. The code of the race is ``race_ch19.py``, shared with the manipulation of the notebook.
- ``anim_tampons.gif`` (A4-04): what each optimizer sees on one weight whose gradient alternates in sign for twelve
  steps, then keeps the same sign: SGD's steps alternate, momentum's velocity b stays small then fills up, Adam's
  m̂ stays small then reaches 1 while √v̂ stays at 1 (their ratio is the size of the step, in units of η).
- ``anim_plannings.gif`` (A4-34): three schedules over 120 steps (constant, step decay, warmup + cosine), and a
  weight that descends a parabola with noisy gradients under each of them: only a schedule that ends small lets it
  settle.
- ``filiation_optimiseurs.png`` (A4-49): one family tree, SGD → momentum → Nesterov and SGD → Adagrad → RMSprop →
  Adam → AdamW, each arrow carrying the ingredient it adds, each node its PyTorch update and defaults.
- ``anki_*.png``: the images of the « image » flashcards (three paths on the narrow valley, without legend).
None of them uses the numbers of an exercise of the chapter (VISUELS §4.7).
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import race_ch19 as race  # noqa: E402
from wb import anim  # noqa: E402
from wb import figures as wbf  # noqa: E402
from wb import plot as wbplot  # noqa: E402

OUT = ROOT / "chapitres" / "ch19_optimiseurs" / "figures"
C = wbplot.CATEGORICAL
INK, MUTED = wbplot.TEXT, wbplot.TEXT_MUTED
save = wbf.saver(OUT)


def num(value: float, digits: int = 3) -> str:
    """A number the French way, without useless zeros: 0,25 ; −1,125 ; 2."""
    text = f"{value:.{digits}f}".rstrip("0").rstrip(".")
    if text in ("-0", ""):
        text = "0"
    return text.replace(".", ",").replace("-", "−")


def gif(path: Path, draw, frames, *, fps: float, hold_last: float, size, setup, colors: int = 63,
        fast: bool = False) -> dict:
    """``wb.anim.gif`` with one more saving: from the second frame on, the pixels that did not change are written
    as a transparent index (« do not dispose »), the classic optimisation of an animated GIF (the race weighs about
    200 ko instead of 850). Same frames, same palette for all, same rhythm rules (``anim.durations``: ``fast=True``
    keeps more than 4 frames per second), same PNG twin (the last frame) and step-by-step sheet; deterministic. (A candidate for ``wb.anim``: kept here to leave the shared module untouched during the wave.)"""
    from PIL import Image

    images = anim.render_frames(draw, frames, size=size, setup=setup)
    quantised = anim._shared_palette(images, colors)
    arrays = [np.array(frame) for frame in quantised]
    palette = quantised[0].getpalette()[: 3 * colors] + [255, 0, 255]       # index `colors`: transparent
    palette += [0] * (768 - len(palette))
    out = []
    for k, array in enumerate(arrays):
        diff = array.copy()
        if k:
            diff[array == arrays[k - 1]] = colors
        frame = Image.fromarray(diff.astype(np.uint8), "P")
        frame.putpalette(palette)
        out.append(frame)
    durations = anim.durations(len(out), fps, hold_last, fast=fast)
    out[0].save(path, format="GIF", save_all=True, append_images=out[1:], duration=durations, loop=0,
                optimize=False, disposal=1, transparency=colors)
    if path.stat().st_size > anim.MAX_BYTES:
        raise ValueError(f"{path.name}: {path.stat().st_size} bytes, over the cap of wb.anim")
    images[-1].save(path.with_suffix(".png"), format="PNG", optimize=True)
    anim.contact_sheet(path)
    info = anim.inspect(path)
    print(f"  {path.name}: {info['n_frames']} images, {info['size'][0]}×{info['size'][1]} px, "
          f"{info['seconds']:.1f} s, {info['bytes'] // 1000} ko (+ {path.with_suffix('.png').name})")
    return info


# ============================================================================== 1. the race (A4-03)
def anim_race() -> dict:
    name = "vallée étroite"
    settings = race.LANDSCAPES[name]["settings"]
    runs = race.race(name, **settings)
    steps = list(range(0, race.RACE_STEPS - 1)) + [race.RACE_STEPS]        # 60 frames, the last one complete

    def setup(fig):
        fig.set_layout_engine("none")
        return race.race_axes(fig)

    def draw(axes, step):
        race.draw_race(axes, runs, name, step, settings)

    return gif(OUT / "anim_course_optimiseurs.gif", draw, frames=steps, fps=8, hold_last=2.5, size=(720, 400),
               setup=setup, fast=True)                    # 60 frames: the notebook player gives the slow motion


# ============================================================================== 2. what each optimizer sees (A4-04)
BUF_STEPS = 24
BUF_FLIP = 12                     # the sign alternates for 12 steps, then stays at +1
BUF_LR, BUF_MU, BUF_B1, BUF_B2 = 0.1, 0.9, 0.9, 0.999


def buffers() -> dict:
    g = np.array([(1.0 if t % 2 == 1 else -1.0) if t <= BUF_FLIP else 1.0 for t in range(1, BUF_STEPS + 1)])
    b, m, v = None, 0.0, 0.0
    out = {k: [] for k in ("g", "sgd", "b", "m_hat", "v_hat_sqrt", "adam")}
    for t, gt in enumerate(g, start=1):
        b = gt if b is None else BUF_MU * b + gt
        m = BUF_B1 * m + (1 - BUF_B1) * gt
        v = BUF_B2 * v + (1 - BUF_B2) * gt * gt
        m_hat, v_hat = m / (1 - BUF_B1 ** t), v / (1 - BUF_B2 ** t)
        out["g"].append(gt)
        out["sgd"].append(-BUF_LR * gt)
        out["b"].append(b)
        out["m_hat"].append(m_hat)
        out["v_hat_sqrt"].append(np.sqrt(v_hat))
        out["adam"].append(-BUF_LR * m_hat / (np.sqrt(v_hat) + 1e-8))
    return {k: np.array(v) for k, v in out.items()}


def anim_buffers() -> dict:
    d = buffers()
    steps = np.arange(1, BUF_STEPS + 1)

    def setup(fig):
        fig.set_layout_engine("none")
        grid = fig.add_gridspec(4, 2, width_ratios=[3.3, 1], left=0.2, right=0.985, bottom=0.08, top=0.88,
                                hspace=0.55, wspace=0.12)
        rows = [fig.add_subplot(grid[k, 0]) for k in range(4)]
        gauge = fig.add_subplot(grid[:, 1])
        return rows + [gauge]

    def draw(axes, t):
        rows, gauge = axes[:4], axes[4]
        fig = rows[0].figure
        phase = "les signes alternent" if t <= BUF_FLIP else "les signes sont d'accord"
        fig.suptitle(f"Un poids, 24 pas · pas {t} : {phase}" if t else "Un poids, 24 pas : ce que voit chaque optimiseur",
                     fontsize=11.5, fontweight="bold", x=0.02, ha="left")
        specs = [("gradient reçu g", "g", INK, (-1.3, 1.3)),
                 ("SGD : pas −ηg", "sgd", C[0], (-0.13, 0.13)),
                 ("momentum : vitesse b", "b", C[1], (-1.5, 10.5)),
                 ("Adam : pas −η m̂/√v̂", "adam", C[3], (-0.13, 0.13))]
        for ax, (label, key, color, ylim) in zip(rows, specs):
            ax.axhline(0, color=MUTED, lw=0.7)
            ax.axvspan(BUF_FLIP + 0.5, BUF_STEPS + 0.5, color="#f3f2ee", zorder=0)
            if t:
                if key == "b":
                    ax.plot(steps[:t], d[key][:t], "-s", color=color, ms=3.5, lw=1.5)
                else:
                    ax.bar(steps[:t], d[key][:t], color=color, width=0.7)
            ax.set_xlim(0.4, BUF_STEPS + 0.6)
            ax.set_ylim(*ylim)
            ax.set_xticks([1, 6, 12, 18, 24] if ax is rows[-1] else [])
            ax.tick_params(labelsize=7.5)
            ax.set_yticks([])
            ax.text(-0.02, 0.5, label, transform=ax.transAxes, ha="right", va="center", fontsize=8.5)
            for side in ("top", "right", "left"):
                ax.spines[side].set_visible(False)
        rows[-1].set_xlabel("pas", fontsize=8)
        rows[2].text(BUF_STEPS + 0.4, 10, "μ = 0,9", ha="right", va="top", fontsize=7.5, color=MUTED)
        rows[1].text(BUF_STEPS + 0.4, 0.12, "η = 0,1", ha="right", va="top", fontsize=7.5, color=MUTED)
        # the gauges: |b| (out of 10), m̂ and √v̂ (out of 1)
        k = max(t, 1) - 1
        values = [(abs(d["b"][k]) / 10 if t else 0, "|b|", num(abs(d["b"][k]), 2) if t else "0", C[1], None),
                  (abs(d["m_hat"][k]) if t else 0, "|m̂|", num(abs(d["m_hat"][k]), 2) if t else "0", C[3], None),
                  (d["v_hat_sqrt"][k] if t else 0, "√v̂", num(d["v_hat_sqrt"][k], 2) if t else "0", C[3], "//")]
        for j, (fill, label, text, color, hatch) in enumerate(values):
            gauge.bar(j, 1.0, color="#f0efeb", width=0.62)
            gauge.bar(j, min(fill, 1.0), color=color, width=0.62, hatch=hatch, edgecolor="white")
            gauge.text(j, 1.04, text, ha="center", fontsize=8, family="monospace")
        gauge.set_xticks(range(3), ["|b|\n(sur 10)", "|m̂|\n(sur 1)", "√v̂\n(sur 1)"], fontsize=7.5)
        gauge.set_ylim(0, 1.16)
        gauge.set_yticks([])
        gauge.set_title("tampons", fontsize=9)
        for side in ("top", "right", "left"):
            gauge.spines[side].set_visible(False)

    return gif(OUT / "anim_tampons.gif", draw, frames=BUF_STEPS + 1, fps=3, hold_last=3.0, size=(720, 400),
               setup=setup)


# ============================================================================== 3. three schedules (A4-34)
SCH_T, SCH_ETA, SCH_WARM, SCH_STEP = 120, 0.8, 12, 40


def schedules() -> dict:
    t = np.arange(SCH_T)
    const = np.full(SCH_T, SCH_ETA)
    steps = SCH_ETA * 0.25 ** (t // SCH_STEP)
    cosine = np.where(t < SCH_WARM, SCH_ETA * t / SCH_WARM,
                      0.5 * SCH_ETA * (1 + np.cos(np.pi * (t - SCH_WARM) / (SCH_T - SCH_WARM))))
    noise = np.random.default_rng(1934).normal(size=SCH_T)
    out = {}
    for name, lrs in (("constant", const), ("par paliers", steps), ("warmup + cosinus", cosine)):
        w, path = 3.0, [3.0]
        for k in range(SCH_T):
            w = w - lrs[k] * (w + 1.0 * noise[k])          # L = w²/2, a gradient blurred by noise of std 1
            path.append(w)
        out[name] = (lrs, np.array(path))
    return out


def anim_schedules() -> dict:
    runs = schedules()
    styles = {"constant": (MUTED, "--"), "par paliers": (C[2], "-."), "warmup + cosinus": (C[0], "-")}
    frames = list(range(0, SCH_T + 1, 5))

    def setup(fig):
        fig.set_layout_engine("none")
        grid = fig.add_gridspec(2, 1, height_ratios=[1, 1.35], left=0.09, right=0.98, bottom=0.11, top=0.89,
                                hspace=0.38)
        return fig.add_subplot(grid[0]), fig.add_subplot(grid[1])

    def draw(axes, t):
        ax_lr, ax_w = axes
        ax_lr.figure.suptitle(f"Trois plannings, une descente bruitée · pas {t} / {SCH_T}", fontsize=11.5,
                              fontweight="bold", x=0.02, ha="left")
        for name, (lrs, path) in runs.items():
            color, ls = styles[name]
            ax_lr.plot(np.arange(min(t, SCH_T)), lrs[:t], ls, color=color, lw=1.8, label=name)
            ax_w.plot(np.arange(t + 1), path[: t + 1], ls, color=color, lw=1.4 if name != "constant" else 1.0)
            if t:
                ax_w.plot(t, path[t], "o", color=color, ms=5)
        ax_lr.set_xlim(0, SCH_T)
        ax_lr.set_ylim(0, 1.2)
        ax_lr.set_ylabel("η", fontsize=9)
        ax_lr.set_yticks([0, 0.4, 0.8], ["0", "0,4", "0,8"])
        ax_lr.legend(fontsize=7.5, loc="upper right", ncols=3, framealpha=0.95, borderpad=0.25)
        ax_lr.tick_params(labelsize=7.5)
        ax_w.axhline(0, color=INK, lw=0.7)
        ax_w.set_xlim(0, SCH_T)
        ax_w.set_ylim(-2.2, 3.2)
        ax_w.set_ylabel("w (minimum en 0)", fontsize=9)
        ax_w.set_xlabel("pas", fontsize=8.5)
        ax_w.set_yticks([-2, 0, 2], ["−2", "0", "2"])
        ax_w.tick_params(labelsize=7.5)
        ax_w.text(0.99, 0.04, "L = w²/2, gradient bruité (écart-type 1)", transform=ax_w.transAxes, ha="right",
                  fontsize=7.5, color=MUTED)

    return gif(OUT / "anim_plannings.gif", draw, frames=frames, fps=4, hold_last=2.5, size=(720, 380),
               setup=setup)


# ============================================================================== 4. the family tree (A4-49)
def fig_lineage() -> None:
    fig, ax = plt.subplots(figsize=(11.5, 5.2))
    ax.set_xlim(0, 12.2)
    ax.set_ylim(-0.05, 5.3)
    ax.axis("off")
    nodes = {   # name: (x, y, update rule, call of torch.optim, colour, text on the right?)
        "SGD": (1.0, 2.65, "w −= η g", "SGD(lr)", C[0], False),
        "momentum": (3.7, 4.55, "b = μb + g ; w −= η b", "SGD(momentum=0.9)", C[1], False),
        "Nesterov": (7.0, 4.55, "w −= η (g + μb)", "SGD(..., nesterov=True)", C[1], False),
        "Adagrad": (3.7, 1.35, "s += g²\nw −= η g/(√s + ε)", "Adagrad(lr=1e-2, eps=1e-10)", C[2], False),
        "RMSprop": (6.6, 1.35, "v = αv + (1−α)g²\nw −= η g/(√v + ε)", "RMSprop(lr=1e-2, alpha=0.99)", C[2], False),
        "Adam": (8.6, 2.65, "m̂ = m/(1−β₁ᵗ), v̂ = v/(1−β₂ᵗ)\nw −= η m̂/(√v̂ + ε)", "Adam(lr=1e-3, betas=(0.9, 0.999))", C[3], True),
        "AdamW": (11.0, 4.55, "w ← w(1 − ηλ)\npuis le pas d'Adam", "AdamW(weight_decay=1e-2)", C[3], False),
    }
    half = 0.6
    for name, (x, y, rule, defaults, color, right) in nodes.items():
        ax.add_patch(FancyBboxPatch((x - half, y - 0.21), 2 * half, 0.42, boxstyle="round,pad=0.04,rounding_size=0.12",
                                    fc=color, ec="none", zorder=3))
        ax.text(x, y, name, ha="center", va="center", fontsize=11.5, fontweight="bold",
                color="white" if color in (C[0], C[2]) else INK, zorder=4)
        lines = rule.count("\n") + 1
        if right:
            ax.text(x + half + 0.12, y + 0.18, rule, ha="left", va="top", fontsize=8.6, color=INK, zorder=4,
                    linespacing=1.3)
            ax.text(x + half + 0.12, y + 0.12 - 0.27 * lines, defaults, ha="left", va="top", fontsize=7.6,
                    color=MUTED, style="italic", family="monospace", zorder=4)
        else:
            ax.text(x, y - 0.31, rule, ha="center", va="top", fontsize=8.6, color=INK, zorder=4, linespacing=1.3)
            ax.text(x, y - 0.36 - 0.25 * lines, defaults, ha="center", va="top", fontsize=7.6, color=MUTED,
                    style="italic", family="monospace", zorder=4)

    def arrow(start, end, label, at, dashed=False, ha="center"):
        ax.add_patch(FancyArrowPatch(start, end, arrowstyle="-|>", mutation_scale=14, lw=1.6, color=INK,
                                     linestyle=(0, (4, 3)) if dashed else "-", zorder=2))
        ax.text(*at, label, ha=ha, va="center", fontsize=8.8, color=INK, zorder=5,
                bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="none", alpha=0.95))

    arrow((1.25, 2.9), (3.0, 4.6), "+ une vitesse b\n(la mémoire\ndes gradients)", (1.5, 3.95))
    arrow((4.35, 4.55), (6.35, 4.55), "+ un coup d'œil\nen avant", (5.35, 5.0))
    arrow((1.25, 2.4), (3.05, 1.5), "÷ √(somme des g²) :\nun pas par poids", (1.55, 1.45))
    arrow((4.35, 1.35), (5.95, 1.35), "somme →\nmoyenne mobile", (5.15, 1.85))
    arrow((7.25, 1.5), (8.25, 2.42), "+ une moyenne des g (m)\n+ correction de biais", (7.95, 1.3), ha="left")
    arrow((4.35, 4.36), (8.0, 2.85), "la vitesse\ndevient m", (6.2, 3.3), dashed=True)
    arrow((8.95, 2.9), (10.36, 4.62), "weight decay\ndécouplé", (9.15, 3.95))
    ax.text(0.1, 0.05, "Sous chaque nom : sa mise à jour, puis l'appel de torch.optim.   Adadelta = RMSprop + une "
            "moyenne des pas qui remplace η (annexe de la fiche).", fontsize=7.8, color=MUTED, style="italic")
    ax.set_title("Huit optimiseurs, deux idées empilées : une mémoire de la direction, une échelle par poids",
                 fontsize=11.5, fontweight="bold", loc="left")
    save(fig, "filiation_optimiseurs.png")


# ============================================================================== 5. images of the flashcards
def anki_images() -> None:
    spec = race.LANDSCAPES["vallée étroite"]
    x0, x1, y0, y1 = spec["box"]
    gx, gy = np.meshgrid(np.linspace(x0, x1, 160), np.linspace(y0, y1, 120))
    cases = {
        "anki_zigzag.png": dict(lr=0.097, lr_momentum=0.02, mu=0.9, lr_adam=0.3, beta1=0.9, beta2=0.999, who="SGD"),
        "anki_spirale.png": dict(lr=0.05, lr_momentum=0.035, mu=0.95, lr_adam=0.3, beta1=0.9, beta2=0.999, who="momentum"),
        "anki_diagonale.png": dict(lr=0.05, lr_momentum=0.02, mu=0.9, lr_adam=0.15, beta1=0.9, beta2=0.999, who="Adam"),
    }
    for filename, settings in cases.items():
        who = settings.pop("who")
        run = race.race("vallée étroite", **settings)[who]
        fig, ax = plt.subplots(figsize=(5.2, 2.9))
        ax.contour(gx, gy, spec["loss"](gx, gy), levels=spec["levels"], colors="#9e9e9e", linewidths=0.6)
        p = run["path"][:41]
        ax.plot(p[:, 0], p[:, 1], "-o", color=C[1], ms=2.5, lw=1.2)
        ax.plot(*spec["start"], "x", color=MUTED, ms=7, mew=1.5)
        ax.plot(0, 0, "*", color=INK, ms=10)
        ax.set_xlim(x0, x1)
        ax.set_ylim(y0, y1)
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_title("40 pas sur une vallée étroite (× : départ, ★ : minimum)", fontsize=9.5)
        save(fig, filename)


def main() -> None:
    for info in (anim_race(), anim_buffers(), anim_schedules()):
        del info
    fig_lineage()
    anki_images()


if __name__ == "__main__":
    main()
