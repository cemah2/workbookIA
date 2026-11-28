"""wb.figures: the helpers shared by the figure scripts (session 80, A0-47)."""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from wb import figures as wbf  # noqa: E402


def test_french_numbers_match_the_copies_of_the_chapter_scripts():
    assert wbf.french_number(1234.5) == "1 234,5"
    assert wbf.french_number(-0.25) == "−0,25"
    assert wbf.french_number(3.0) == "3"
    assert wbf.fr(1234.5678, 1) == "1 234,6" and wbf.fr(-2, 0) == "−2" and wbf.fr(0.5) == "0,50"
    assert wbf.DPI == 110 and wbf.WIDTHS == (6.0, 9.0, 12.0)


def _figure(heavy=False):
    fig, ax = plt.subplots(figsize=(wbf.WIDTHS[0], 3))
    x = np.linspace(-2, 2, 200)
    ax.plot(x, x ** 2)
    if heavy:
        rng = np.random.default_rng(0)
        ax.imshow(rng.random((300, 300, 3)), extent=(-2, 2, 0, 4), aspect="auto")
    return fig


def test_save_is_deterministic_puts_french_ticks_and_quantizes_heavy_files(tmp_path, capsys):
    plt.close("all")
    a = wbf.save(_figure(), tmp_path / "a.png")
    b = wbf.save(_figure(), tmp_path / "sub" / "b.png", quiet=True)
    assert a.read_bytes() == b.read_bytes()
    assert "a.png (" in capsys.readouterr().out and "b.png" not in capsys.readouterr().out
    fig = _figure()
    wbf.french_ticks(fig)
    assert fig.axes[0].xaxis.get_major_formatter()(-1.5) == "−1,5"
    plt.close(fig)
    assert not plt.get_fignums(), "save must close the figure"
    heavy = wbf.save(_figure(heavy=True), tmp_path / "heavy.png", quiet=True)
    from PIL import Image

    with Image.open(heavy) as image:
        assert image.mode == "P", "a heavy figure is quantized to a 256-colour palette"


def test_saver_binds_the_output_folder(tmp_path):
    save = wbf.saver(tmp_path / "figures", quiet=True)
    path = save(_figure(), "courbe.png")
    assert path == tmp_path / "figures" / "courbe.png" and path.exists()
