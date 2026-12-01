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
    # 8 frames at the default 4 fps (250 ms each) + 0.8 s on the first one + the last one held 2 s
    assert info["seconds"] == pytest.approx(8 * 0.25 + 0.8 + 2.0, abs=0.05)
    assert (a.path.parent / "anim_x_pas.png").exists(), "expected the step-by-step sheet next to the GIF"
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
    anim.gif(tmp_path / "short.gif", draw_parabola, frames=3, size=(240, 160), fps=12, hold_last=0.0, fast=True)
    out = capsys.readouterr().out
    assert "⚠️" in out and "3 images" in out and "visé : 8 à 24" in out
    anim.gif(tmp_path / "long.gif", draw_parabola, frames=30, size=(240, 160), fps=1)
    assert "visé : 3 à 8 s" in capsys.readouterr().out


# ------------------------------------------------------------------------------------ rhythm (V10)
def test_rhythm_caps_the_speed_holds_the_first_and_the_last_frame():
    assert anim.durations(4, 8, 0.5) == [250 + 800, 250, 250, 250 + 2000], \
        "expected 4 fps at most, 0.8 s more on the first frame and the last one held at least 2 s"
    assert anim.durations(4, 8, 0.5, fast=True) == [120 + 800, 120, 120, 120 + 2000], \
        "expected fast=True to keep 8 fps (GIF durations in hundredths of a second)"
    assert anim.durations(3, 2, 3.0) == [500 + 800, 500, 500 + 3000], "expected a slow rhythm to stay as asked"
    assert anim._durations is anim.durations


def test_gif_reads_its_rhythm_back(tmp_path):
    info = anim.gif(tmp_path / "anim_r.gif", draw_parabola, frames=6, size=(240, 160), fps=10, hold_last=1.0,
                    quiet=True)
    _, timing = anim.read_frames(info.path)
    assert timing == [1050, 250, 250, 250, 250, 2250], timing


# ------------------------------------------------------------------------------------ step-by-step sheet (V10)
def test_key_frames_spread_with_the_first_and_the_last():
    assert anim.key_frames(24) == [0, 3, 7, 10, 13, 16, 20, 23]
    assert anim.key_frames(5) == [0, 1, 2, 3, 4], "expected every frame of a short GIF"
    assert anim.key_frames(60, 6) == [0, 12, 24, 35, 47, 59]


def test_contact_sheet_is_written_by_gif_deterministic_and_light(tmp_path):
    from PIL import Image

    a = anim.gif(tmp_path / "a" / "anim_x.gif", draw_parabola, frames=12, size=(320, 200), quiet=True)
    b = anim.gif(tmp_path / "b" / "anim_x.gif", draw_parabola, frames=12, size=(320, 200), quiet=True)
    sheet_a, sheet_b = a.path.parent / "anim_x_pas.png", b.path.parent / "anim_x_pas.png"
    assert sheet_a.exists(), "expected write_gif to write anim_x_pas.png next to the GIF"
    assert digest(sheet_a) == digest(sheet_b), "expected two runs to write the same contact sheet"
    assert sheet_a.stat().st_size < anim.SHEET_MAX_BYTES
    with Image.open(sheet_a) as image:
        assert image.size[0] == anim.SHEET_WIDTH
        assert image.size[1] > image.size[0] / 2, "expected 2 columns × 4 rows for wide frames"
    out = anim.contact_sheet(a.path, tmp_path / "other.png", n=6)
    assert out.exists() and digest(out) != digest(sheet_a)
    bare = anim.write_gif(tmp_path / "d" / "anim_z.gif", anim.render_frames(draw_parabola, 3, size=(240, 160)),
                          quiet=True, sheet=False)
    assert bare.path.exists() and not (tmp_path / "d" / "anim_z_pas.png").exists()


def test_contact_sheet_columns_follow_the_frame_shape():
    assert anim._sheet_columns(8, (720, 330)) == 2
    assert anim._sheet_columns(8, (300, 300)) == 4
    assert anim._sheet_columns(2, (720, 330)) == 2


# ------------------------------------------------------------------------------------ player (V10)
@pytest.fixture
def shown(monkeypatch):
    seen = []
    monkeypatch.setattr(anim, "_show", seen.append)
    return seen


def test_player_falls_back_on_the_contact_sheet_without_ipywidgets(tmp_path, monkeypatch, shown):
    from wb import widgets

    info = anim.gif(tmp_path / "anim_x.gif", draw_parabola, frames=12, size=(320, 200), quiet=True)
    monkeypatch.setattr(widgets, "STATIC", None)
    monkeypatch.delenv("WB_STATIC_WIDGETS", raising=False)
    monkeypatch.setattr(widgets, "_in_kernel", lambda: True)
    monkeypatch.setattr(widgets, "_ipywidgets", lambda: None)          # ipywidgets absent
    sheet = anim.player(info.path, caption="Regarde le point.")
    assert len(shown) == 2, "expected the header then the contact sheet"
    assert "12 images" in shown[0].data and "Regarde le point." in shown[0].data
    assert "Planche des images clés" in shown[0].data
    again = anim.player(info.path, static=True)
    assert sheet.tobytes() == again.tobytes(), "expected the same sheet twice (deterministic)"
    assert sheet.size[0] == anim.NOTEBOOK_SHEET_WIDTH
    assert len(shown[1].data) < anim.NOTEBOOK_SHEET_BYTES


def test_player_builds_its_controls_with_ipywidgets(tmp_path, monkeypatch, shown):
    W = pytest.importorskip("ipywidgets")
    from wb import widgets

    info = anim.gif(tmp_path / "anim_x.gif", draw_parabola, frames=6, size=(240, 160), quiet=True)
    monkeypatch.setattr(widgets, "STATIC", False)
    box = anim.player(info.path, title="Le point")
    assert "Le point" in shown[0].data
    row, speed, view = box.children
    play, back, forward, slider, label = row.children
    assert isinstance(play, W.Play) and play.max == 5 and play.interval == 250
    assert [value for _, value in speed.options] == [0.25, 0.5, 1.0, 2.0]
    first = view.value
    forward.click()
    assert slider.value == 1 and label.value.startswith("image 2 / 6") and view.value != first
    back.click()
    back.click()
    assert slider.value == 0 and view.value == first, "expected ⏮ to stop at the first frame"
    speed.value = 0.25
    assert play.interval == 1000, "expected ×0,25 to make each frame last four times longer"


def test_sheet_caption_reads_the_line_under_the_gif():
    text = ("![Un noyau glisse](figures/anim_noyau.gif)\n\n*Suis le cadre orange : chaque position donne une case. —\n"
            "[version fixe](figures/anim_noyau.png) · [pas à pas](figures/anim_noyau_pas.png)*\n")
    assert anim.sheet_caption(text, "anim_noyau.gif") == "Suis le cadre orange : chaque position donne une case."
    assert anim.sheet_caption(text, "anim_autre.gif") is None
    variant = text.replace("[version fixe]", "[version fixe : la dernière image]")
    assert anim.sheet_caption(variant, "anim_noyau.gif") == "Suis le cadre orange : chaque position donne une case."


def test_players_on_a_chapter(monkeypatch, shown):
    from wb import widgets

    monkeypatch.setattr(widgets, "STATIC", True)
    gifs = anim.chapter_gifs("21")
    assert [g.name for g in gifs][:1] and all(g.name.startswith("anim_") for g in gifs)
    sheet = (ROOT / "chapitres" / "ch21_cnn" / "01_fiche.md").read_text(encoding="utf-8")
    positions = [sheet.find(g.name) for g in gifs]
    assert -1 not in positions and positions == sorted(positions), "expected the GIFs of the sheet, in its order"
    names18 = [g.name for g in anim.chapter_gifs("18")]
    assert names18 and "anim_retropropagation_184.gif" not in names18, "expected the GIF of a solution left out"
    assert anim.players("21") is None, "expected nothing printed after the players (the last line of a cell)"
    assert len(shown) == 2 * len(gifs)
    assert any("Regarde" in s.data or "Suis" in s.data for s in shown[::2]), "expected the captions of the sheet"
    assert anim.chapter_gifs("projets/partie_4_mini_framework/solution") and anim.chapter_gifs("B7") == []
    with pytest.raises(ValueError, match="chapter of the syllabus"):
        anim.players("99")


def test_players_defer_an_animation_that_answers_an_exercise(monkeypatch, shown):
    """B2: the GIF of the fine-tuning is folded under « À ouvrir après le 🔮 B2.34 » : the players of the head of the
    notebook leave it out, ``only=`` shows it after the exercise (V11, VR)."""
    from wb import widgets

    monkeypatch.setattr(widgets, "STATIC", True)
    names = [g.name for g in anim.chapter_gifs("B2")]
    assert "anim_fine_tuning.gif" not in names and "anim_fusions_bpe.gif" in names, names
    assert "anim_fine_tuning.gif" in [g.name for g in anim.chapter_gifs("B2", deferred=True)]
    assert anim.players("B2", only="anim_fine_tuning") is None and len(shown) == 2
    text = "<details>\n<summary>À ouvrir après le 🔮 X</summary>\n\n![a](figures/anim_a.gif)\n</details>\n"
    assert anim._deferred(text, text.find("anim_a")) and not anim._deferred(text + "x", len(text))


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
        assert digest(tmp_path / f"{name}_pas.png") == digest(DEMO / f"{name}_pas.png"), \
            f"expected docs/visuels_demo/{name}_pas.png to be what the script writes"
    # the convolution shown is the one PyTorch computes (cross-correlation, no flip)
    torch = pytest.importorskip("torch")
    expected = torch.nn.functional.conv2d(torch.tensor(demo.IMAGE, dtype=torch.float32)[None, None],
                                          torch.tensor(demo.KERNEL, dtype=torch.float32)[None, None])[0, 0]
    assert np.array_equal(demo.valid_convolution(demo.IMAGE, demo.KERNEL), expected.numpy().astype(int))
