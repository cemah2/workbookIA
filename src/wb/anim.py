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

Rhythm (docs/VISUELS.md): at most ``FPS_CAP`` = 4 frames per second unless ``fast=True`` (a long, smooth run such
as the race of the optimisers), the first frame held ``HOLD_FIRST`` = 0.8 s more (a readable start), the last one
at least ``HOLD_LAST_MIN`` = 2 s.

Step by step: ``write_gif`` also writes ``anim_<sujet>_pas.png`` (``contact_sheet``): 8 key frames spread over the
animation (the first and the last included), each with its number and the time it appears (« t = 1,2 s »).

In a notebook, ``player(path)`` plays a GIF under controls (play / pause, previous / next frame, a frame slider, the
speed ×0,25 to ×2, loop); without ipywidgets, or in the saved notebooks, it shows the contact sheet instead.
``players("21")`` shows one player per animation of a chapter, with the caption of the sheet.
"""

from __future__ import annotations

import io
import re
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
FPS_CAP = 4.0                          # frames per second, unless fast=True (docs/VISUELS.md, rhythm)
HOLD_FIRST = 0.8                       # extra seconds on the first frame: the start can be read
HOLD_LAST_MIN = 2.0                    # the last frame is held at least this long before the loop
SHEET_FRAMES = 8                       # key frames of the step-by-step contact sheet
SHEET_WIDTH = 1100                     # pixels of the contact sheet written next to the GIF
SHEET_MAX_BYTES = 400_000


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


def durations(n: int, fps: float, hold_last: float, *, fast: bool = False) -> list[int]:
    """The frame durations in milliseconds under the rhythm rules: ``fps`` capped to ``FPS_CAP`` unless ``fast``,
    ``HOLD_FIRST`` more on the first frame, the last frame held at least ``HOLD_LAST_MIN`` seconds."""
    fps = float(fps) if fast else min(float(fps), FPS_CAP)
    hold_last = max(float(hold_last), HOLD_LAST_MIN)
    base = int(round(1000.0 / fps / 10.0)) * 10      # GIF counts in hundredths of a second
    base = max(base, 20)                             # browsers clamp anything under 20 ms
    out = [base] * n
    out[0] += int(round(HOLD_FIRST * 100)) * 10
    out[-1] += int(round(hold_last * 100)) * 10
    return out


_durations = durations                               # the former private name (scripts that encode by themselves)


def write_gif(path: str | Path, images: Sequence, *, fps: float = 4, hold_last: float = 2.0,
              colors: int = 128, max_bytes: int = MAX_BYTES, webp: bool = False, quiet: bool = False,
              fast: bool = False, sheet: bool = True) -> GifInfo:
    """Write ``images`` (PIL, same size) as a looping GIF + the PNG of the last frame + the step-by-step contact
    sheet ``<name>_pas.png`` (``sheet=False``: no sheet). Rhythm: :func:`durations`. Deterministic."""
    path = Path(path)
    if path.suffix.lower() != ".gif":
        raise ValueError(f"expected a .gif path, got {path.name}")
    path.parent.mkdir(parents=True, exist_ok=True)
    frames = _shared_palette(images, colors)
    timing = durations(len(frames), fps, hold_last, fast=fast)
    seconds = sum(timing) / 1000.0
    frames[0].save(path, format="GIF", save_all=True, append_images=frames[1:], duration=timing,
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
                           duration=timing, loop=0, lossless=False, quality=85, method=4)
        elif not quiet:
            print("ℹ️ Pillow sans WebP ici : GIF seul.")
    if sheet:
        contact_sheet(path)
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


def gif(path: str | Path, draw: Callable, frames: int | Iterable = 12, *, fps: float = 4,
        hold_last: float = 2.0, size: tuple[int, int] = (640, 400), dpi: int = 100, colors: int = 128,
        setup: Callable | None = None, max_bytes: int = MAX_BYTES, webp: bool = False,
        quiet: bool = False, fast: bool = False) -> GifInfo:
    """Render ``draw(ax, t)`` for each frame and write a looping GIF (+ its last frame as PNG).

    - ``frames``: a count (t = 0 … n − 1) or the sequence of ``t`` values given to ``draw``;
    - ``fps`` and ``hold_last`` (seconds): the rhythm; the last frame is held before the loop restarts; ``fps`` is
      capped to 4 unless ``fast=True``, the first frame is held 0.8 s more, the last one at least 2 s;
    - ``size``: pixels, width ≤ 720; ``colors``: palette shared by all the frames (64 to 256);
    - ``setup(fig) -> ax``: optional, to lay out several panels yourself;
    - ``webp=True``: also write an animated WebP next to the GIF when Pillow can.

    Also writes the step-by-step contact sheet ``<name>_pas.png``. Returns a :class:`GifInfo`. Deterministic: two
    runs write the same bytes.
    """
    images = render_frames(draw, frames, size=size, dpi=dpi, setup=setup)
    return write_gif(path, images, fps=fps, hold_last=hold_last, colors=colors, max_bytes=max_bytes,
                     webp=webp, quiet=quiet, fast=fast)


def gif_from_figures(path: str | Path, figures: Sequence, *, fps: float = 4, hold_last: float = 2.0,
                     dpi: int = 100, colors: int = 128, max_bytes: int = MAX_BYTES, webp: bool = False,
                     quiet: bool = False, fast: bool = False) -> GifInfo:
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
                     webp=webp, quiet=quiet, fast=fast)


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



# ---------------------------------------------------------------------------------------------- reading back
def read_frames(path: str | Path) -> tuple[list, list[int]]:
    """The frames of a GIF as PIL RGB images (as a viewer composes them) and their durations in milliseconds."""
    from PIL import Image

    images, timing = [], []
    with Image.open(Path(path)) as gif_image:
        for k in range(getattr(gif_image, "n_frames", 1)):
            gif_image.seek(k)
            timing.append(int(gif_image.info.get("duration", 0) or 0))
            images.append(gif_image.convert("RGB"))
    return images, timing


def key_frames(n_total: int, n: int = SHEET_FRAMES) -> list[int]:
    """``n`` frame indices spread evenly over ``n_total`` frames, the first and the last included (all of them when
    there are at most ``n``)."""
    if n_total <= n:
        return list(range(n_total))
    return sorted({int(round(k * (n_total - 1) / (n - 1))) for k in range(n)})


def _seconds_fr(ms: float) -> str:
    return f"{ms / 1000.0:.1f}".replace(".", ",")


def _sheet_columns(n: int, size: tuple[int, int]) -> int:
    """2 or 4 columns (fewer for a short GIF): the grid whose overall shape is closest to 4:3."""
    if n <= 2:
        return n
    w, h = size
    best, best_gap = 2, None
    for cols in (2, min(4, n)):
        rows = -(-n // cols)
        gap = abs((cols * w) / (rows * h) - 4 / 3)
        if best_gap is None or gap < best_gap - 1e-9:
            best, best_gap = cols, gap
    return best


def contact_sheet_image(gif_path: str | Path, n: int = SHEET_FRAMES, *, width: int = SHEET_WIDTH):
    """The step-by-step contact sheet of a GIF as a PIL RGB image: ``n`` key frames (``key_frames``) in a grid of
    2 or 4 columns, each titled « image k / N · t = 1,2 s » (the time it appears), in the ``wb.plot`` style."""
    import matplotlib

    import matplotlib.pyplot as plt

    from wb import plot

    gif_path = Path(gif_path)
    images, timing = read_frames(gif_path)
    total = len(images)
    chosen = key_frames(total, n)
    cols = _sheet_columns(len(chosen), images[0].size)
    rows = -(-len(chosen) // cols)
    w, h = images[0].size
    margin, gap, label, top = 14, 14, 26, 40
    thumb_w = (width - 2 * margin - (cols - 1) * gap) / cols
    thumb_h = thumb_w * h / w
    height = int(round(top + rows * (label + thumb_h + gap) + margin - gap))
    starts = np.concatenate([[0], np.cumsum(timing)])
    dpi = 100
    with matplotlib.rc_context():
        plot.set_style()
        fig = plt.figure(figsize=(width / dpi, height / dpi), dpi=dpi)
        try:
            name = gif_path.stem.removeprefix("anim_").replace("_", " ").capitalize()
            fig.text(margin / width, 1 - 12 / height,
                     f"{name}, pas à pas : {len(chosen)} images sur {total} ({_seconds_fr(starts[-1])} s)",
                     ha="left", va="top", fontsize=12, fontweight="bold", color=plot.TEXT)
            for slot, k in enumerate(chosen):
                r, c = divmod(slot, cols)
                x0 = margin + c * (thumb_w + gap)
                y_top = top + r * (label + thumb_h + gap)
                ax = fig.add_axes([x0 / width, 1 - (y_top + label + thumb_h) / height, thumb_w / width,
                                   thumb_h / height])
                ax.imshow(np.asarray(images[k]), interpolation="antialiased")
                ax.set_xticks([])
                ax.set_yticks([])
                ax.grid(False)
                for spine in ax.spines.values():
                    spine.set_visible(True)
                    spine.set_color(plot.GRID)
                fig.text(x0 / width, 1 - (y_top + label - 6) / height,
                         f"image {k + 1} / {total} · t = {_seconds_fr(starts[k])} s",
                         ha="left", va="bottom", fontsize=10, family="monospace",
                         color=plot.ROLE["current"] if k == total - 1 else plot.TEXT_MUTED)
            return figure_to_image(fig, dpi)
        finally:
            plt.close(fig)


def _png_bytes(image, max_bytes: int | None = None, colors: int | None = None) -> bytes:
    """PNG bytes of a PIL image (deterministic); ``colors``: a palette of that many colours; above ``max_bytes`` a
    256-colour palette is used."""
    from PIL import Image

    buffer = io.BytesIO()
    if colors:
        image = image.quantize(colors=colors, method=Image.Quantize.MEDIANCUT)
    image.save(buffer, format="PNG", optimize=True)
    if max_bytes is not None and buffer.tell() > max_bytes:
        buffer = io.BytesIO()
        image.quantize(colors=256, method=Image.Quantize.MEDIANCUT).save(buffer, format="PNG", optimize=True)
    return buffer.getvalue()


def contact_sheet(gif_path: str | Path, out_png: str | Path | None = None, n: int = SHEET_FRAMES, *,
                  width: int = SHEET_WIDTH) -> Path:
    """Write the step-by-step contact sheet of a GIF (default ``<name>_pas.png`` next to it). Deterministic, under
    400 ko (fewer colours when needed). Returns the path."""
    gif_path = Path(gif_path)
    out = Path(out_png) if out_png is not None else gif_path.with_name(gif_path.stem + "_pas.png")
    data = _png_bytes(contact_sheet_image(gif_path, n, width=width), SHEET_MAX_BYTES)
    if len(data) > SHEET_MAX_BYTES:
        raise ValueError(f"expected a contact sheet under {SHEET_MAX_BYTES // 1000} ko, got {len(data) // 1000} ko: "
                         "pass a smaller width")
    out.write_bytes(data)
    return out


# ---------------------------------------------------------------------------------------------- the player
NOTEBOOK_SHEET_WIDTH = 760             # pixels of the contact sheet shown in a notebook (the saved outputs stay light:
NOTEBOOK_SHEET_BYTES = 150_000         # 128 colours, about 40 to 100 ko each)
SPEEDS = (("×0,25", 0.25), ("×0,5", 0.5), ("×1", 1.0), ("×2", 2.0))


def _resolve(path: str | Path) -> Path:
    path = Path(path)
    if path.exists() or path.is_absolute():
        return path
    from wb.core import repo_root

    try:
        candidate = repo_root() / path
    except FileNotFoundError:
        return path
    return candidate if candidate.exists() else path


def _show(obj) -> None:
    from IPython.display import display

    display(obj)


def _header(path: Path, n: int, seconds: float, title: str | None, caption: str | None, static: bool) -> str:
    name = title or path.stem.removeprefix("anim_").replace("_", " ").capitalize()
    lines = [f"**🎞️ {name}** · {n} images, {_seconds_fr(seconds * 1000)} s"]
    if caption:
        lines.append(f"*{caption}*")
    if static:
        lines.append("Planche des images clés : dans Jupyter ou Colab, un lecteur s'affiche ici (pause, image par "
                     "image, vitesse).")
    return "\n\n".join(lines)


def player(path: str | Path, *, fps: float | None = None, title: str | None = None, caption: str | None = None,
           loop: bool = True, static: bool | None = None):
    """Play a GIF at your own pace in a notebook: play / pause, ⏮ ⏭ one frame back or forward, a frame slider
    (« image 7 / 24 »), the speed (×0,25, ×0,5, ×1, ×2) and the loop (the ↻ button of the player).

    ``fps``: the base speed (default: the usual frame duration of the GIF). Without ipywidgets, outside a Jupyter
    kernel or in the saved notebooks (``wb.widgets.is_interactive()`` false, or ``static=True``) it shows the
    contact sheet of :func:`contact_sheet_image` instead. Returns the widget box, or the PIL image of the sheet.
    """
    from wb import widgets

    path = _resolve(path)
    if not path.exists():
        raise FileNotFoundError(f"expected a GIF at {path}")
    images, timing = read_frames(path)
    n = len(images)
    seconds = sum(timing) / 1000.0
    is_static = bool(static) or (static is None and not widgets.is_interactive())
    from IPython.display import Image as IPImage, Markdown

    _show(Markdown(_header(path, n, seconds, title, caption, is_static)))
    if is_static:
        sheet = contact_sheet_image(path, width=NOTEBOOK_SHEET_WIDTH)
        _show(IPImage(data=_png_bytes(sheet, NOTEBOOK_SHEET_BYTES, colors=128)))
        return sheet

    W = widgets._ipywidgets()
    pngs = [_png_bytes(image) for image in images]
    starts = np.concatenate([[0], np.cumsum(timing)])
    inner = timing[1:-1] if n > 2 else timing
    base = 1000.0 / fps if fps else float(np.median(inner) or 250)
    view = W.Image(value=pngs[0], format="png", width=images[0].size[0])
    play = W.Play(value=0, min=0, max=n - 1, step=1, interval=int(round(base)), description="lecture",
                  show_repeat=True)
    for trait in ("repeat", "_repeat"):            # ipywidgets 8 / 7 (Colab)
        if play.has_trait(trait):
            setattr(play, trait, loop)
    slider = W.IntSlider(value=0, min=0, max=n - 1, step=1, readout=False, description="image")
    W.jslink((play, "value"), (slider, "value"))
    label = W.HTML(value=f"image 1 / {n} · t = 0,0 s")
    back = W.Button(description="⏮", tooltip="image précédente", layout=W.Layout(width="48px"))
    forward = W.Button(description="⏭", tooltip="image suivante", layout=W.Layout(width="48px"))
    speed = W.ToggleButtons(options=list(SPEEDS), value=1.0, description="vitesse",
                            style={"button_width": "56px"})

    def show_frame(change):
        k = int(change["new"])
        view.value = pngs[k]
        label.value = f"image {k + 1} / {n} · t = {_seconds_fr(starts[k])} s"

    slider.observe(show_frame, names="value")
    back.on_click(lambda _b: setattr(slider, "value", max(0, slider.value - 1)))
    forward.on_click(lambda _b: setattr(slider, "value", min(n - 1, slider.value + 1)))
    speed.observe(lambda change: setattr(play, "interval", max(20, int(round(base / change["new"])))),
                  names="value")
    box = W.VBox([W.HBox([play, back, forward, slider, label]), speed, view])
    _show(box)
    return box


def sheet_caption(markdown: str, gif_name: str) -> str | None:
    """The caption « Regarde… » that a sheet writes under the image ``gif_name``, without its links; None if absent."""
    import re

    lines = markdown.splitlines()
    for k, line in enumerate(lines):
        if not re.search(r"!\[[^\]]*\]\([^)]*" + re.escape(gif_name) + r"\)", line):
            continue
        j = k + 1
        while j < len(lines) and not lines[j].strip():
            j += 1
        paragraph = []
        while j < len(lines) and lines[j].strip():
            paragraph.append(lines[j].strip())
            j += 1
        text = " ".join(paragraph)
        if not text.startswith("*") or text.startswith("**"):
            return None
        text = re.split(r"\s*[—–-]\s*\[version fixe[^\]]*\]", text.strip("*").strip())[0]
        text = re.sub(r"\[([^\]]+)\]\([^)]*\)", r"\1", text).strip().rstrip("—").strip()
        return text or None
    return None


def _folder_of(chapter: str | Path | None) -> Path:
    from wb import progress
    from wb.core import repo_root

    root = repo_root()
    if chapter is None:
        chapter = progress.chapter_of_path(Path.cwd())
        if chapter is None:
            raise ValueError("expected a chapter, e.g. players(\"21\")")
    text = str(chapter)
    if "/" in text or "\\" in text:
        folder = Path(text)
    else:
        folder = progress.chapter_dir(text)
        if folder is None:
            raise ValueError(f"expected a chapter of the syllabus (\"21\", \"0A\", \"B3\"), got {text!r}")
    return folder if folder.is_absolute() else root / folder


def _sheet_text(folder: Path) -> str:
    for name in ("01_fiche.md", "README.md"):
        if (folder / name).exists():
            return (folder / name).read_text(encoding="utf-8")
    return ""


_DEFERRED = re.compile(r"<summary>\s*À ouvrir après")


def _deferred(text: str, at: int) -> bool:
    """True when position ``at`` of a sheet lies in a ``<details>`` block whose summary says « À ouvrir après … »
    (the animation answers an exercise: B2.34): its player waits for that exercise in the notebook."""
    start = text.rfind("<details>", 0, at)
    return start >= 0 and text.rfind("</details>", 0, at) < start and bool(_DEFERRED.search(text, start, at))


def chapter_gifs(chapter: str | Path | None = None, *, deferred: bool = False) -> list[Path]:
    """The animations ``figures/anim_*.gif`` that the sheet of a chapter (``01_fiche.md``, or the ``README.md`` of a
    folder) shows, in its order. A GIF the sheet does not show (the one of a solution, a notebook's own) is left out,
    and so is a GIF folded under « À ouvrir après … » unless ``deferred`` (its notebook shows it after the exercise
    it answers, with ``players(chapter, only=name)``)."""
    folder = _folder_of(chapter)
    text = _sheet_text(folder)
    shown = [(text.find(f"figures/{path.name})"), path) for path in (folder / "figures").glob("anim_*.gif")]
    return [path for at, path in sorted(shown, key=lambda pair: (pair[0], pair[1].name))
            if at >= 0 and (deferred or not _deferred(text, at))]


def players(chapter: str | Path | None = None, *, static: bool | None = None, only: str | None = None) -> None:
    """One :func:`player` per animation that the sheet of a chapter shows (``"21"``, ``"0A"``, ``"B3"`` or a folder of
    the repository, see :func:`chapter_gifs`), titled after its file name, with the caption « Regarde… » of the
    sheet. ``only="anim_fine_tuning"``: that animation alone, even folded under « À ouvrir après … » (the cell placed
    after the exercise it answers). Returns nothing (the last line of a cell prints no list); :func:`player` returns
    each widget box."""
    gifs = chapter_gifs(chapter, deferred=only is not None)
    if only is not None:
        gifs = [path for path in gifs if path.stem == Path(only).stem]
    if not gifs:
        print("Pas d'animation dans ce chapitre.")
        return None
    text = _sheet_text(_folder_of(chapter))
    for path in gifs:
        player(path, caption=sheet_caption(text, path.name), static=static)
    return None
