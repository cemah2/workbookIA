"""Shared helpers of the figure scripts (``tools/chapters/figures_chXX.py``), session 80 (A0-47).

Every chapter script used to carry its own copy of ``french_number``, ``fr``, ``save`` and ``DPI``; they live here
now. A script that a wave touches imports them (``from wb.figures import DPI, WIDTHS, fr, french_number, saver``)
instead of redefining them; the scripts not touched keep their copies (same code, same bytes).

    from wb import figures as wbf
    save = wbf.saver(OUT)                       # OUT = the chapter's figures/ folder
    fig, ax = plt.subplots(figsize=(wbf.WIDTHS[1], 4))
    ...
    save(fig, "ma_figure.png")                  # French ticks, 110 dpi, tight, quantized if heavy, one line printed

Deterministic: matplotlib writes no date in a PNG, so running a script twice gives the same bytes
(docs/VISUELS.md §2); ``tests/infra/test_wb_figures.py`` checks it.
"""

from __future__ import annotations

from pathlib import Path

DPI = 110                      # a sheet figure (docs/VISUELS.md §1)
WIDTHS = (6.0, 9.0, 12.0)      # the three figure widths in inches: 660, 990 and 1 320 px at 110 dpi (A0 §5.3)
QUANTIZE_ABOVE = 115_000       # bytes: beyond this, a 256-colour palette is enough and halves the file


def french_number(value: float, _pos=None) -> str:
    """Tick label with a French decimal comma, a thin space for thousands and a true minus sign."""
    return f"{value:,.10g}".replace(",", " ").replace(".", ",").replace("-", "−")


def fr(value: float, decimals: int = 2) -> str:
    """A number written the French way, for titles and legends: ``fr(1234.5, 1)`` → « 1 234,5 »."""
    return f"{value:,.{decimals}f}".replace(",", " ").replace(".", ",").replace("-", "−")


def french_ticks(fig) -> None:
    """Decimal commas on every numeric linear axis of the figure (named ticks and log axes are left alone)."""
    from matplotlib.ticker import FuncFormatter, ScalarFormatter

    for ax in fig.axes:
        for axis in (ax.xaxis, ax.yaxis):
            if (axis.get_scale() == "linear" and axis.get_visible()
                    and isinstance(axis.get_major_formatter(), ScalarFormatter)):
                axis.set_major_formatter(FuncFormatter(french_number))


def save(fig, path: str | Path, *, dpi: int = DPI, quiet: bool = False) -> Path:
    """Write a sheet figure: French ticks, ``dpi``, tight bounding box, white background, 256-colour palette when
    the file is heavy; closes the figure and prints « name (N ko) » unless ``quiet``. Returns the path."""
    import matplotlib.pyplot as plt

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    french_ticks(fig)
    fig.savefig(path, dpi=dpi, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    if path.suffix.lower() == ".png" and path.stat().st_size > QUANTIZE_ABOVE:
        from PIL import Image

        with Image.open(path) as image:
            image.convert("RGB").quantize(colors=256, method=Image.Quantize.MEDIANCUT).save(path, optimize=True)
    if not quiet:
        print(f"  {path.name} ({path.stat().st_size // 1000} ko)")
    return path


def saver(out_dir: str | Path, **options):
    """``save(fig, name)`` bound to a folder, as the chapter scripts define it: ``save = wbf.saver(OUT)``."""
    out_dir = Path(out_dir)

    def _save(fig, name: str) -> Path:
        return save(fig, out_dir / name, **options)

    return _save
