"""Animated GIF figures for the sheets (``01_fiche.md``), deterministic and light.

    from wb import anim

    def draw(ax, t):                       # t = 0, 1, ..., frames - 1 (or the values of ``frames``)
        ax.set_xlim(-2, 2); ax.set_ylim(0, 4)      # fixed limits: the landmark must not move
        ax.plot(xs, xs ** 2)
        ax.plot([w[t]], [w[t] ** 2], "o")

    info = anim.gif("chapitres/ch18_backprop/figures/anim_pas.gif", draw, frames=12)
    info.path, info.png, info.n_frames, info.size, info.bytes

``gif`` renders every frame with matplotlib (Agg, the ``wb.plot`` style, a fixed pixel size), quantises
all the frames to ONE shared palette, writes the GIF (loop, last frame held longer) and, next to it, a PNG of
the last frame (``anim_pas.png``) for print and for readers whose viewer does not play GIFs. Two runs give the
same bytes: no timestamp, no metadata, no random state (fix your own seeds in ``draw``).

Budget (docs/VISUELS.md): 8 to 24 frames, 3 to 8 s, at most 720 px wide, target < 400 KB, hard cap 1 MB
(``max_bytes``). Outside the soft limits ``gif`` prints a warning; above the cap it raises.

A ready list of matplotlib figures can be written too: ``anim.gif_from_figures(path, figures)``.
An animated WebP (smaller, also displayed by GitHub) is written next to the GIF with ``webp=True`` when Pillow
supports it; the GIF stays the reference.
"""

from __future__ import annotations

import io
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Iterable, Sequence

import numpy as np

MAX_WIDTH = 720
TARGET_BYTES = 400_000
MAX_BYTES = 1_000_000
MIN_FRAMES, MAX_FRAMES = 2, 60        # hard limits
SOFT_FRAMES = (8, 24)                  # docs/VISUELS.md
SOFT_SECONDS = (3.0, 8.0)


@dataclass(frozen=True)
class GifInfo:
    """What ``gif`` wrote: the GIF, its still PNG twin, the frame count, the pixel size and the weight."""

    path: Path
    png: Path
    n_frames: int
    size: tuple[int, int]
    bytes: int
    seconds: float
    webp: Path | None = None

    def __str__(self) -> str:
        w, h = self.size
        return (f"{self.path.name}: {self.n_frames} images, {w}×{h} px, {self.seconds:.1f} s, "
                f"{self.bytes / 1000:.0f} ko (+ {self.png.name})")


# ---------------------------------------------------------------------------------------------- rendering
def new_figure(size: tuple[int, int] = (640, 400), dpi: int = 100):
    """A figure of exactly ``size`` pixels in the workbook style (constrained layout, fixed canvas)."""
    import matplotlib.pyplot as plt

    from wb import plot

    plot.set_style()
    w, h = size
    fig = plt.figure(figsize=(w / dpi, h / dpi), dpi=dpi, layout="constrained")
    return fig


def figure_to_image(fig, dpi: int | None = None):
    """Rasterise a figure to a PIL RGB image, without cropping (every frame keeps the same size)."""
    from PIL import Image

    import matplotlib

    buffer = io.BytesIO()
    with matplotlib.rc_context({"savefig.bbox": None}):      # never "tight": the pixel size must not move
        fig.savefig(buffer, format="png", dpi=dpi or fig.dpi, facecolor=fig.get_facecolor(),
                    metadata={"Software": None})
    buffer.seek(0)
    with Image.open(buffer) as image:
        return image.convert("RGB")


def render_frames(draw: Callable, frames: int | Iterable, *, size: tuple[int, int] = (640, 400),
                  dpi: int = 100, setup: Callable | None = None) -> list:
    """Call ``draw(ax, t)`` once per frame on a fresh figure and return the PIL images.

    ``frames``: a number (t = 0 … n − 1) or the values of ``t``. ``setup(fig)`` (optional) may create the
    axes itself (several panels): it returns the ``ax`` (or a tuple of axes) handed to ``draw``.
    """
    import matplotlib

    import matplotlib.pyplot as plt

    values = list(range(frames)) if isinstance(frames, (int, np.integer)) else list(frames)
    if not MIN_FRAMES <= len(values) <= MAX_FRAMES:
        raise ValueError(f"expected between {MIN_FRAMES} and {MAX_FRAMES} frames, got {len(values)}")
    if size[0] > MAX_WIDTH:
        raise ValueError(f"expected a width of at most {MAX_WIDTH} px (GitHub and the sheets), got {size[0]}")
    images = []
    with matplotlib.rc_context():
        for t in values:
            fig = new_figure(size, dpi)
            try:
                ax = setup(fig) if setup is not None else fig.add_subplot(111)
                draw(ax, t)
                images.append(figure_to_image(fig, dpi))
            finally:
                plt.close(fig)
    return images


# ---------------------------------------------------------------------------------------------- encoding
def _shared_palette(images: Sequence, colors: int):
    """Quantise all the frames with one palette (no flicker between frames, deterministic)."""
    from PIL import Image

    # a strip of every frame, downsampled when long, gives the palette of the whole animation
    w, h = images[0].size
    step = max(1, int(np.ceil(len(images) / 12)))
    sample = images[::step]
    strip = Image.new("RGB", (w, h * len(sample)))
    for k, image in enumerate(sample):
        strip.paste(image, (0, k * h))
    palette_image = strip.quantize(colors=colors, method=Image.Quantize.MEDIANCUT, dither=Image.Dither.NONE)
    return [image.quantize(palette=palette_image, dither=Image.Dither.NONE) for image in images]


def _durations(n: int, fps: float, hold_last: float) -> list[int]:
    base = int(round(1000.0 / fps / 10.0)) * 10      # GIF counts in hundredths of a second
    base = max(base, 20)                             # browsers clamp anything under 20 ms
    durations = [base] * n
    durations[-1] = base + int(round(hold_last * 100)) * 10
    return durations


def write_gif(path: str | Path, images: Sequence, *, fps: float = 6, hold_last: float = 1.5,
              colors: int = 128, max_bytes: int = MAX_BYTES, webp: bool = False, quiet: bool = False) -> GifInfo:
    """Write ``images`` (PIL, same size) as a looping GIF + the PNG of the last frame. Deterministic."""
    path = Path(path)
    if path.suffix.lower() != ".gif":
        raise ValueError(f"expected a .gif path, got {path.name}")
    path.parent.mkdir(parents=True, exist_ok=True)
    frames = _shared_palette(images, colors)
    durations = _durations(len(frames), fps, hold_last)
    seconds = sum(durations) / 1000.0
    frames[0].save(path, format="GIF", save_all=True, append_images=frames[1:], duration=durations,
                   loop=0, optimize=False, disposal=1)
    size = path.stat().st_size
    if size > max_bytes:
        path.unlink()
        raise ValueError(f"expected a GIF under {max_bytes / 1e6:.1f} MB, got {size / 1e6:.2f} MB: "
                         "fewer frames, a smaller size or fewer colours (docs/VISUELS.md)")
    png = path.with_suffix(".png")
    images[-1].save(png, format="PNG", optimize=True)
    if png.stat().st_size > 115_000:                  # many shades: a 256-colour palette is enough
        from PIL import Image

        images[-1].quantize(colors=256, method=Image.Quantize.MEDIANCUT).save(png, format="PNG", optimize=True)
    webp_path = None
    if webp:
        from PIL import features

        if features.check("webp"):
            webp_path = path.with_suffix(".webp")
            images[0].save(webp_path, format="WEBP", save_all=True, append_images=list(images[1:]),
                           duration=durations, loop=0, lossless=False, quality=85, method=4)
        elif not quiet:
            print("ℹ️ Pillow sans WebP ici : GIF seul.")
    info = GifInfo(path, png, len(frames), images[0].size, size, seconds, webp_path)
    if not quiet:
        notes = []
        if size > TARGET_BYTES:
            notes.append(f"plus lourd que la cible de {TARGET_BYTES // 1000} ko")
        if not SOFT_FRAMES[0] <= len(frames) <= SOFT_FRAMES[1]:
            notes.append(f"{len(frames)} images (visé : {SOFT_FRAMES[0]} à {SOFT_FRAMES[1]})")
        if not SOFT_SECONDS[0] <= seconds <= SOFT_SECONDS[1]:
            notes.append(f"{seconds:.1f} s (visé : {SOFT_SECONDS[0]:.0f} à {SOFT_SECONDS[1]:.0f} s)")
        print(f"  {info}" + (f"  ⚠️ {' ; '.join(notes)}" if notes else ""))
    return info


def gif(path: str | Path, draw: Callable, frames: int | Iterable = 12, *, fps: float = 6,
        hold_last: float = 1.5, size: tuple[int, int] = (640, 400), dpi: int = 100, colors: int = 128,
        setup: Callable | None = None, max_bytes: int = MAX_BYTES, webp: bool = False,
        quiet: bool = False) -> GifInfo:
    """Render ``draw(ax, t)`` for each frame and write a looping GIF (+ its last frame as PNG).

    - ``frames``: a count (t = 0 … n − 1) or the sequence of ``t`` values given to ``draw``;
    - ``fps`` and ``hold_last`` (seconds): the rhythm; the last frame is held before the loop restarts;
    - ``size``: pixels, width ≤ 720; ``colors``: palette shared by all the frames (64 to 256);
    - ``setup(fig) -> ax``: optional, to lay out several panels yourself;
    - ``webp=True``: also write an animated WebP next to the GIF when Pillow can.

    Returns a :class:`GifInfo`. Deterministic: two runs write the same bytes.
    """
    images = render_frames(draw, frames, size=size, dpi=dpi, setup=setup)
    return write_gif(path, images, fps=fps, hold_last=hold_last, colors=colors, max_bytes=max_bytes,
                     webp=webp, quiet=quiet)


def gif_from_figures(path: str | Path, figures: Sequence, *, fps: float = 6, hold_last: float = 1.5,
                     dpi: int = 100, colors: int = 128, max_bytes: int = MAX_BYTES, webp: bool = False,
                     quiet: bool = False) -> GifInfo:
    """Write ready matplotlib figures (all of the same size in inches) as a GIF (+ PNG of the last)."""
    images = [figure_to_image(fig, dpi) for fig in figures]
    sizes = {image.size for image in images}
    if len(sizes) != 1:
        raise ValueError(f"expected figures of one pixel size, got {sorted(sizes)}")
    if images[0].size[0] > MAX_WIDTH:
        raise ValueError(f"expected a width of at most {MAX_WIDTH} px, got {images[0].size[0]}")
    if not MIN_FRAMES <= len(images) <= MAX_FRAMES:
        raise ValueError(f"expected between {MIN_FRAMES} and {MAX_FRAMES} figures, got {len(images)}")
    return write_gif(path, images, fps=fps, hold_last=hold_last, colors=colors, max_bytes=max_bytes,
                     webp=webp, quiet=quiet)


def inspect(path: str | Path) -> dict:
    """Frame count, pixel size, total duration and weight of a GIF (what the tests and the reports read)."""
    from PIL import Image

    path = Path(path)
    with Image.open(path) as image:
        n = getattr(image, "n_frames", 1)
        durations = []
        for k in range(n):
            image.seek(k)
            durations.append(image.info.get("duration", 0))
        return {"n_frames": n, "size": image.size, "seconds": sum(durations) / 1000.0,
                "bytes": path.stat().st_size, "loop": image.info.get("loop")}

