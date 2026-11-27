"""wb.anim: deterministic, light GIF animations with a still PNG twin (docs/VISUELS.md)."""

import hashlib
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pytest  # noqa: E402

from wb import anim  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
DEMO = ROOT / "docs" / "visuels_demo"
XS = np.linspace(-2, 2, 101)


def draw_parabola(ax, t):
    ax.set_xlim(-2, 2)
    ax.set_ylim(0, 4)
    ax.plot(XS, XS ** 2)
    w = 1.6 * 0.6 ** t
    ax.plot([w], [w ** 2], "o", ms=9)
    ax.set_title(f"pas {t}")


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


@pytest.fixture(autouse=True)
def _close():
    yield
    plt.close("all")


def test_gif_is_deterministic_and_writes_its_png_twin(tmp_path):
    a = anim.gif(tmp_path / "a" / "anim_x.gif", draw_parabola, frames=8, size=(320, 200), quiet=True)
    b = anim.gif(tmp_path / "b" / "anim_x.gif", draw_parabola, frames=8, size=(320, 200), quiet=True)
    assert digest(a.path) == digest(b.path), "expected two runs to write the same GIF bytes"
    assert digest(a.png) == digest(b.png), "expected two runs to write the same PNG bytes"
    assert a.png == a.path.with_suffix(".png") and a.png.exists()
    assert a.n_frames == 8 and a.size == (320, 200)
    info = anim.inspect(a.path)
    assert info["n_frames"] == 8 and info["size"] == (320, 200) and info["loop"] == 0
    # 8 frames at 6 fps (170 ms each, GIF rounds to 10 ms) + the last one held 1.5 s
    assert info["seconds"] == pytest.approx(8 * 0.17 + 1.5, abs=0.05)
    assert a.seconds == pytest.approx(info["seconds"])
    assert 0 < a.bytes < anim.TARGET_BYTES
    from PIL import Image

    with Image.open(a.png) as still:
        assert still.size == (320, 200)
    assert "8 images" in str(a) and "320×200" in str(a)


def test_gif_accepts_the_values_of_t_and_a_setup_with_several_panels(tmp_path):
    seen = []

    def setup(fig):
        return fig.subplots(1, 2)

    def draw(axes, t):
        seen.append(t)
        for ax in axes:
            ax.set_xlim(0, 1)
            ax.set_ylim(0, 1)
            ax.plot([0, t], [0, t])

    info = anim.gif(tmp_path / "two.gif", draw, frames=[0.1, 0.5, 0.9], size=(400, 160), setup=setup, quiet=True)
    assert seen == [0.1, 0.5, 0.9]
    assert info.n_frames == 3 and info.size == (400, 160)


def test_gif_from_figures(tmp_path):
    figures = []
    for k in range(4):
        fig, ax = plt.subplots(figsize=(3.2, 2.0), dpi=100)
        ax.plot([0, 1], [0, k])
        figures.append(fig)
    info = anim.gif_from_figures(tmp_path / "figs.gif", figures, quiet=True)
    assert info.n_frames == 4 and info.size == (320, 200)
    fig, _ = plt.subplots(figsize=(4.0, 2.0), dpi=100)
    with pytest.raises(ValueError, match="one pixel size"):
        anim.gif_from_figures(tmp_path / "mixed.gif", figures + [fig], quiet=True)


def test_gif_refuses_what_the_charter_forbids(tmp_path):
    with pytest.raises(ValueError, match="720"):
        anim.gif(tmp_path / "wide.gif", draw_parabola, frames=4, size=(800, 300), quiet=True)
    with pytest.raises(ValueError, match="between 2 and 60"):
        anim.gif(tmp_path / "one.gif", draw_parabola, frames=1, quiet=True)
    with pytest.raises(ValueError, match=r"\.gif"):
        anim.gif(tmp_path / "anim.png", draw_parabola, frames=4, quiet=True)
    heavy = tmp_path / "heavy.gif"
    with pytest.raises(ValueError, match="under 0.0 MB"):
        anim.gif(heavy, draw_parabola, frames=4, size=(320, 200), max_bytes=1000, quiet=True)
    assert not heavy.exists(), "expected an over-weight GIF to be removed"


def test_gif_warns_outside_the_soft_limits(tmp_path, capsys):
    anim.gif(tmp_path / "short.gif", draw_parabola, frames=3, size=(240, 160), fps=12, hold_last=0.0)
    out = capsys.readouterr().out
    assert "⚠️" in out and "3 images" in out and "visé : 8 à 24" in out and "visé : 3 à 8 s" in out


def test_webp_variant_only_when_pillow_can(tmp_path):
    from PIL import features

    info = anim.gif(tmp_path / "w.gif", draw_parabola, frames=4, size=(240, 160), webp=True, quiet=True)
    if features.check("webp"):
        assert info.webp is not None and info.webp.exists() and info.webp.suffix == ".webp"
    else:
        assert info.webp is None


# ------------------------------------------------------------------------------------ the model animations
@pytest.mark.parametrize("name", ["anim_descente_lr", "anim_convolution"])
def test_demo_animations_respect_the_charter(name):
    gif = DEMO / f"{name}.gif"
    png = DEMO / f"{name}.png"
    assert gif.exists() and png.exists(), f"expected {gif.name} and its PNG twin: run tools/chapters/figures_demo_visuels.py"
    info = anim.inspect(gif)
    assert info["size"][0] <= anim.MAX_WIDTH
    assert anim.SOFT_FRAMES[0] <= info["n_frames"] <= anim.SOFT_FRAMES[1]
    assert anim.SOFT_SECONDS[0] <= info["seconds"] <= anim.SOFT_SECONDS[1]
    assert info["bytes"] < anim.TARGET_BYTES and info["loop"] == 0
    from PIL import Image

    with Image.open(png) as still:
        assert still.size == info["size"], "expected the PNG twin to be the last frame, at the same size"


def test_demo_animations_are_up_to_date_and_reproducible(tmp_path, monkeypatch):
    """Running the model script again gives the committed bytes (deterministic rendering)."""
    sys.path.insert(0, str(ROOT / "tools" / "chapters"))
    import figures_demo_visuels as demo

    monkeypatch.setattr(demo, "OUT", tmp_path)
    for build, name in ((demo.anim_descente, "anim_descente_lr"), (demo.anim_convolution, "anim_convolution")):
        info = build()
        assert digest(info.path) == digest(DEMO / f"{name}.gif"), \
            f"expected docs/visuels_demo/{name}.gif to be what the script writes: run figures_demo_visuels.py"
        assert digest(info.png) == digest(DEMO / f"{name}.png")
    # the convolution shown is the one PyTorch computes (cross-correlation, no flip)
    torch = pytest.importorskip("torch")
    expected = torch.nn.functional.conv2d(torch.tensor(demo.IMAGE, dtype=torch.float32)[None, None],
                                          torch.tensor(demo.KERNEL, dtype=torch.float32)[None, None])[0, 0]
    assert np.array_equal(demo.valid_convolution(demo.IMAGE, demo.KERNEL), expected.numpy().astype(int))
