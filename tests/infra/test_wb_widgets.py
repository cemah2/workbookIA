"""wb.widgets: sliders in a live notebook, static grids everywhere else (docs/VISUELS.md)."""

import builtins
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pytest  # noqa: E402

from wb import widgets as wbw  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools"))
DEMO_NB = ROOT / "docs" / "visuels_demo" / "demo_widgets.ipynb"


def draw(ax, T=1.0, k=3):
    z = np.array([2.0, 1.0, 0.5, 0.1])[:k]
    p = np.exp(z / T) / np.exp(z / T).sum()
    ax.bar(range(k), p)
    ax.set_ylim(0, 1)


def step(ax, i):
    ax.plot(range(i + 1), [0.6 ** j for j in range(i + 1)], "o-")


@pytest.fixture(autouse=True)
def _reset(monkeypatch):
    monkeypatch.setattr(wbw, "STATIC", None)
    monkeypatch.delenv("WB_STATIC_WIDGETS", raising=False)
    monkeypatch.setitem(wbw._notified, "missing", False)
    yield
    plt.close("all")


def titles(fig):
    return [ax.get_title() for ax in fig.axes]


# ------------------------------------------------------------------------------------------- detection
def test_not_interactive_outside_a_kernel():
    assert wbw.is_interactive() is False       # pytest: no Jupyter kernel


def test_static_when_ipywidgets_is_missing_even_in_a_kernel(monkeypatch, capsys):
    monkeypatch.setattr(wbw, "_in_kernel", lambda: True)
    real_import = builtins.__import__

    def no_ipywidgets(name, *args, **kwargs):
        if name == "ipywidgets" or name.startswith("ipywidgets."):
            raise ImportError("simulated absence")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", no_ipywidgets)
    assert wbw.is_interactive() is False
    assert wbw.is_interactive() is False
    out = capsys.readouterr().out
    assert out.count("ipywidgets n'est pas installé") == 1, "expected the hint once per session"
    fig = wbw.explore(draw, T=(0.1, 10.0))
    assert titles(fig) == ["T = 0.1", "T = 0.464", "T = 2.15", "T = 10"]


def test_static_when_run_all_notebooks_sets_the_environment(monkeypatch):
    pytest.importorskip("ipywidgets")
    monkeypatch.setattr(wbw, "_in_kernel", lambda: True)
    assert wbw.is_interactive() is True
    monkeypatch.setenv("WB_STATIC_WIDGETS", "1")
    assert wbw.is_interactive() is False
    monkeypatch.setenv("WB_STATIC_WIDGETS", "0")
    assert wbw.is_interactive() is True
    monkeypatch.setattr(wbw, "STATIC", True)
    assert wbw.is_interactive() is False


# ------------------------------------------------------------------------------------------- parameters
def test_param_specs_and_grids():
    p = wbw._Param("lr", (0.001, 1.0))
    assert p.kind == "float" and p.log is True
    assert p.grid() == [0.001, 0.01, 0.1, 1.0] and p.default == pytest.approx(0.0316)
    p = wbw._Param("n", (2, 10))
    assert p.kind == "int" and p.step == 1 and p.default == 6 and p.grid() == [2, 5, 7, 10]
    p = wbw._Param("a", (0.0, 1.0, 0.25), default=0.5)
    assert p.kind == "float" and p.log is False and p.step == 0.25 and p.default == 0.5
    assert p.grid() == [0.0, 0.333, 0.667, 1.0]
    p = wbw._Param("act", ["relu", "tanh", "gelu", "silu", "elu", "sigmoid"])
    assert p.kind == "choice" and p.default == "relu" and p.grid() == ["relu", "gelu", "silu", "sigmoid"]
    assert wbw._Param("b", True).grid() == [False, True]
    with pytest.raises(ValueError, match="lo < hi"):
        wbw._Param("x", (1.0, 0.0))
    with pytest.raises(TypeError, match="expected"):
        wbw._Param("x", "relu")
    with pytest.raises(ValueError, match="at least one parameter"):
        wbw.explore(draw)


def test_defaults_come_from_the_function_signature():
    params = wbw._params(draw, {"T": (0.1, 10.0), "k": (1, 4)})
    assert params["T"].default == 1.0 and params["k"].default == 3


# ------------------------------------------------------------------------------------------- static grids
def test_explore_grid_varies_one_parameter_and_fixes_the_others():
    fig = wbw.explore(draw, T=(0.1, 10.0), k=(2, 4))
    assert titles(fig) == ["T = 0.1", "T = 0.464", "T = 2.15", "T = 10"]
    assert fig._suptitle.get_text() == "k = 3"
    fig = wbw.explore(draw, vary="k", grid={"k": [2, 4]}, T=(0.1, 10.0), k=(2, 4))
    assert titles(fig) == ["k = 2", "k = 4"] and fig._suptitle.get_text() == "T = 1"
    with pytest.raises(KeyError, match="vary"):
        wbw.explore(draw, vary="zz", T=(0.1, 10.0))


def test_a_function_without_ax_draws_on_the_current_axes():
    def plain(lr=0.1):
        plt.plot([0, 1], [0, lr])

    fig = wbw.explore(plain, lr=[0.01, 0.1, 1.0])
    assert titles(fig) == ["lr = 0.01", "lr = 0.1", "lr = 1"]
    assert all(len(ax.lines) == 1 for ax in fig.axes)


def test_slider_plot_uses_the_given_values_and_takes_one_parameter():
    fig = wbw.slider_plot(draw, T=[0.2, 1.0, 5.0])
    assert titles(fig) == ["T = 0.2", "T = 1", "T = 5"]
    with pytest.raises(ValueError, match="exactly one"):
        wbw.slider_plot(draw, T=(0.1, 1.0), k=(1, 4))


def test_compare_draws_the_two_settings():
    fig = wbw.compare(draw, {"T": 0.3}, {"T": 3.0}, labels=("froide", "chaude"), title="softmax")
    assert titles(fig) == ["froide : T = 0.3", "chaude : T = 3"]
    assert fig._suptitle.get_text() == "softmax"


def test_stepper_strip_shows_the_first_steps_and_the_last():
    assert titles(wbw.stepper(step, 20)) == ["pas 0", "pas 1", "pas 2", "pas 20"]
    assert titles(wbw.stepper(step, 2)) == ["pas 0", "pas 1", "pas 2"]
    assert titles(wbw.stepper(step, 9, static_steps=[0, 3, 9], label="itération")) == \
        ["itération 0", "itération 3", "itération 9"]
    with pytest.raises(ValueError, match="0 … 9"):
        wbw.stepper(step, 9, static_steps=[0, 12])
    with pytest.raises(ValueError, match="n_steps"):
        wbw.stepper(step, 0)


def test_static_argument_forces_the_grid(monkeypatch):
    pytest.importorskip("ipywidgets")
    monkeypatch.setattr(wbw, "STATIC", False)
    fig = wbw.explore(draw, T=(0.1, 10.0), static=True)
    assert len(titles(fig)) == 4


# ------------------------------------------------------------------------------------------- live widgets
def test_live_widgets_redraw_on_every_change(monkeypatch, capsys):
    W = pytest.importorskip("ipywidgets")
    monkeypatch.setattr(wbw, "STATIC", False)
    calls = []

    def spy(ax, T=1.0, k=3):
        calls.append((T, k))
        draw(ax, T, k)

    box = wbw.explore(spy, T=(0.1, 10.0), k=(2, 4), title="softmax")
    slider_T, slider_k = box.children[0].children
    assert isinstance(slider_T, W.FloatLogSlider) and isinstance(slider_k, W.IntSlider)
    assert calls == [(1.0, 3)]
    slider_T.value = 2.0
    slider_k.value = 4
    assert calls == [(1.0, 3), (2.0, 3), (2.0, 4)]

    calls.clear()
    box = wbw.compare(spy, {"T": 0.3}, {"T": 3.0}, labels=("froide", "chaude"), T=(0.1, 10.0))
    left, right = box.children[1].children
    assert calls == [(0.3, 3), (3.0, 3)]
    right.children[1].value = 5.0                      # the slider of the right side
    assert calls[-1] == (5.0, 3)

    seen = []

    def spy_step(ax, i):
        seen.append(i)
        step(ax, i)

    box = wbw.stepper(spy_step, 5)
    prev, nxt, reset, slider = box.children[0].children
    nxt.click()
    nxt.click()
    prev.click()
    reset.click()
    prev.click()                                       # stays at 0
    assert seen == [0, 1, 2, 1, 0]
    for _ in range(7):
        nxt.click()                                    # stops at n_steps
    assert slider.value == 5
    box = wbw.slider_plot(spy, T=[0.2, 1.0, 5.0])
    assert isinstance(box.children[0].children[0], W.SelectionSlider)
    assert isinstance(wbw._Param("act", ["relu", "tanh"]).control(), W.Dropdown)
    assert isinstance(wbw._Param("b", False).control(), W.Checkbox)
    capsys.readouterr()


# ------------------------------------------------------------------------------------------- the demo notebook
def test_demo_notebook_stores_static_grids_without_errors_or_warnings():
    nb = json.loads(DEMO_NB.read_text(encoding="utf-8"))
    images, stderr = 0, []
    for cell in nb["cells"]:
        for output in cell.get("outputs", []):
            assert output["output_type"] != "error", "expected no saved error in demo_widgets.ipynb"
            assert "application/vnd.jupyter.widget-view+json" not in output.get("data", {}), \
                "expected static grids, not widget views: run it with tools/run_all_notebooks.py --inplace"
            if output["output_type"] == "stream" and output["name"] == "stderr":
                stderr.append("".join(output["text"]))
            images += "image/png" in output.get("data", {})
    assert images == 3, "expected one static grid per brick (explore, compare, stepper)"
    assert stderr == [], f"expected no red output, got {stderr}"
    assert any("Mode interactif : False" in "".join(o.get("text", "")) for c in nb["cells"]
               for o in c.get("outputs", []))


def test_run_all_notebooks_runs_the_demo_in_static_mode(monkeypatch, tmp_path):
    """The in-process engine (no kernel, no ipywidgets needed) produces the grids, no stderr."""
    import run_all_notebooks

    monkeypatch.delenv("WB_STATIC_WIDGETS", raising=False)
    monkeypatch.setenv("WB_ROOT", str(ROOT))
    copy = tmp_path / "demo_widgets.ipynb"
    copy.write_text(DEMO_NB.read_text(encoding="utf-8"), encoding="utf-8")
    code = run_all_notebooks.main([str(copy), "--engine", "inprocess", "--inplace"])
    assert code == 0
    nb = json.loads(copy.read_text(encoding="utf-8"))
    outputs = [o for c in nb["cells"] for o in c.get("outputs", [])]
    assert sum("image/png" in o.get("data", {}) for o in outputs) == 3
    assert not [o for o in outputs if o["output_type"] == "stream" and o["name"] == "stderr"]
