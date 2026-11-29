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
    assert titles(fig) == ["T = 0,1", "T = 0,464", "T = 2,15", "T = 10"]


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
    assert titles(fig) == ["T = 0,1", "T = 0,464", "T = 2,15", "T = 10"]
    assert fig._suptitle.get_text() == "k = 3"
    fig = wbw.explore(draw, vary="k", grid={"k": [2, 4]}, T=(0.1, 10.0), k=(2, 4))
    assert titles(fig) == ["k = 2", "k = 4"] and fig._suptitle.get_text() == "T = 1"
    with pytest.raises(KeyError, match="vary"):
        wbw.explore(draw, vary="zz", T=(0.1, 10.0))


def test_a_function_without_ax_draws_on_the_current_axes():
    def plain(lr=0.1):
        plt.plot([0, 1], [0, lr])

    fig = wbw.explore(plain, lr=[0.01, 0.1, 1.0])
    assert titles(fig) == ["lr = 0,01", "lr = 0,1", "lr = 1"]
    assert all(len(ax.lines) == 1 for ax in fig.axes)


def test_slider_plot_uses_the_given_values_and_takes_one_parameter():
    fig = wbw.slider_plot(draw, T=[0.2, 1.0, 5.0])
    assert titles(fig) == ["T = 0,2", "T = 1", "T = 5"]
    with pytest.raises(ValueError, match="exactly one"):
        wbw.slider_plot(draw, T=(0.1, 1.0), k=(1, 4))


def test_compare_draws_the_two_settings():
    fig = wbw.compare(draw, {"T": 0.3}, {"T": 3.0}, labels=("froide", "chaude"), title="softmax")
    assert titles(fig) == ["froide : T = 0,3", "chaude : T = 3"]
    assert fig._suptitle.get_text() == "softmax"


def test_static_grids_keep_the_title_the_drawing_writes_and_compare_does_not_repeat_the_label():
    def titled(ax, h=0.1, kind="exp"):
        ax.plot([0, 1], [0, h])
        ax.set_title(f"mesurée {h}")

    fig = wbw.explore(titled, h=[0.1, 1.0], kind=["exp"])
    assert titles(fig) == ["h = 0,1\nmesurée 0.1", "h = 1\nmesurée 1.0"]
    fig = wbw.compare(titled, {"h": 0.5, "kind": "exp"}, {"h": 0.25, "kind": "log"}, labels=("exp", "h = 0,25 : log"))
    assert titles(fig) == ["exp : h = 0,5\nmesurée 0.5", "h = 0,25 : log\nmesurée 0.25"]

    def same_title(ax, h=0.1):
        ax.plot([0, 1], [0, h])
        ax.set_title("une explication fixe")

    fig = wbw.explore(same_title, h=[0.1, 1.0])
    assert titles(fig) == ["h = 0,1", "h = 1"] and fig._suptitle.get_text() == "une explication fixe"

    def says_its_setting(ax, k=1):
        ax.plot([0, 1], [0, k])
        ax.set_title(f"k = {k}\ntrain 1,000")

    assert wbw._fmt(1000.0) == "1000" and wbw._fmt(0.25) == "0,25" and wbw._fmt(-0.5) == "−0,5" and wbw._fmt(1.0) == "1"
    fig = wbw.explore(says_its_setting, k=[1, 15])
    assert titles(fig) == ["k = 1\ntrain 1,000", "k = 15\ntrain 1,000"]      # the setting is not written twice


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


# ============================================================================ the five shared bricks (V1c)
# docs/AMELIORATIONS.md §2.7: lr_explorer, decoding_explorer, threshold_explorer, fit_explorer,
# histogram_by_layer. Each one: a static grid without error (one figure, no leak), deterministic bytes, one
# setting drawn in less than two seconds, and live controls that redraw and close their figures.
import io  # noqa: E402
import time  # noqa: E402

LOGITS = np.array([3.0, 2.2, 1.5, 1.0, 0.4, 0.0, -0.5, -1.0, -1.5, -2.0])
VOCAB = ["chat", "chien", "oiseau", "poisson", "cheval", "vache", "souris", "lion", "ours", "loup"]
BRIQUES_NB = ROOT / "docs" / "visuels_demo" / "demo_briques.ipynb"


def _moons():
    from sklearn.datasets import make_moons

    return make_moons(200, noise=0.3, random_state=0)


def _tempo(seed, n=30):
    rng = np.random.default_rng(seed)
    x = np.sort(rng.uniform(0, 1, n))
    return x, np.sin(2 * np.pi * x) + 0.3 * rng.normal(size=n)


def _knn():
    from sklearn.neighbors import KNeighborsClassifier

    return KNeighborsClassifier(n_neighbors=15)


def _ridge():
    from sklearn.linear_model import Ridge
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import PolynomialFeatures, StandardScaler

    return make_pipeline(PolynomialFeatures(degree=3), StandardScaler(), Ridge(alpha=1e-3))


def _png(fig) -> bytes:
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=60, metadata={"Software": None})
    return buf.getvalue()


BRICKS = {
    "lr_1d": lambda: wbw.lr_explorer("1d"),
    "lr_2d": lambda: wbw.lr_explorer("2d"),
    "decoding": lambda: wbw.decoding_explorer(LOGITS, VOCAB),
    "threshold": lambda: wbw.threshold_explorer(),
    "fit": lambda: wbw.fit_explorer(_knn(), *_moons(), n_neighbors=(1, 101, 2)),
    "histogram": lambda: wbw.histogram_by_layer(grid=[0.5, 2.0]),
}

ONE_SETTING = {
    "lr_1d": lambda: wbw.lr_explorer("1d", grid=[0.3]),
    "lr_2d": lambda: wbw.lr_explorer("2d", grid=[0.03]),
    "decoding": lambda: wbw.decoding_explorer(LOGITS, VOCAB, grid={"T": [1.0]}),
    "threshold": lambda: wbw.threshold_explorer(grid={"t": [1.0]}),
    "fit": lambda: wbw.fit_explorer(_knn(), *_moons(), grid={"n_neighbors": [15]}, n_neighbors=(1, 101, 2)),
    "histogram": lambda: wbw.histogram_by_layer(grid=[1.0]),
}


@pytest.mark.parametrize("name", sorted(BRICKS))
def test_brick_static_grid_draws_one_figure_without_error(name):
    plt.close("all")
    fig = BRICKS[name]()
    assert fig is not None and fig.axes, f"{name}: expected a figure with panels"
    assert plt.get_fignums() == [fig.number], f"{name}: expected exactly one open figure (no leak)"
    assert fig._suptitle is not None and fig._suptitle.get_text(), f"{name}: expected a title that says what to look at"


@pytest.mark.parametrize("name", sorted(BRICKS))
def test_brick_static_grid_is_deterministic(name):
    first, second = _png(BRICKS[name]()), _png(BRICKS[name]())
    plt.close("all")
    assert first == second, f"{name}: two static renders must give the same bytes (seeded draws, no clock)"


@pytest.mark.parametrize("name", sorted(ONE_SETTING))
def test_brick_draws_one_setting_in_less_than_two_seconds(name):
    ONE_SETTING[name]()                     # warm-up: imports (scipy, scikit-learn) and the font cache
    plt.close("all")
    t0 = time.perf_counter()
    ONE_SETTING[name]()
    elapsed = time.perf_counter() - t0
    plt.close("all")
    assert elapsed < 2.0, f"{name}: one update took {elapsed:.2f} s, expected < 1 s on a quiet CPU (2 s here)"


# ------------------------------------------------------------------------------------- the maths behind them
def test_descent_path_and_lr_verdicts():
    path = wbw.descent_path(lambda x: 2 * x, 1.0, 0.25, 3)       # factor 1 − 0.5 = 0.5
    assert np.allclose(path, [1.0, 0.5, 0.25, 0.125])
    assert wbw._verdict_factor(0.5)[0] == "converge en glissant"
    assert wbw._verdict_factor(-0.5)[0] == "converge en oscillant"
    assert wbw._verdict_factor(-1.0)[0] == "oscille sans fin"
    assert wbw._verdict_factor(-1.2)[0] == "diverge"
    titles_1d = titles(wbw.lr_explorer("1d", a=2.0))
    assert titles_1d == ["η = 0,2", "η = 0,75", "η = 0,95", "η = 1,05"]       # glides, oscillates, slowly, diverges
    with pytest.raises(ValueError, match="mode"):
        wbw.lr_explorer("3d")


def test_decode_distribution_filters_like_the_apis():
    d = wbw.decode_distribution([2.0, 1.0, 0.0], T=1.0)
    p = np.exp([2.0, 1.0, 0.0]) / np.exp([2.0, 1.0, 0.0]).sum()
    assert np.allclose(d["p"], p) and d["kept"].all() and d["p_max"] == pytest.approx(p[0])
    assert d["entropy_bits"] == pytest.approx(float(-(p * np.log2(p)).sum()))
    cold = wbw.decode_distribution([2.0, 1.0, 0.0], T=0.01)
    assert cold["p_max"] > 0.999 and cold["entropy_bits"] < 0.01                 # T → 0: argmax
    hot = wbw.decode_distribution([2.0, 1.0, 0.0], T=100.0)
    assert hot["entropy_bits"] == pytest.approx(np.log2(3), abs=1e-3)           # T → ∞: uniform
    top2 = wbw.decode_distribution([2.0, 1.0, 0.0], top_k=2)
    assert top2["kept"].tolist() == [True, True, False] and top2["p"].sum() == pytest.approx(1.0)
    assert np.allclose(top2["p"][:2], p[:2] / p[:2].sum())
    nucleus = wbw.decode_distribution([2.0, 1.0, 0.0], top_p=0.5)              # p[0] ≈ 0.665 already ≥ 0.5
    assert nucleus["kept"].tolist() == [True, False, False]
    nucleus = wbw.decode_distribution([2.0, 1.0, 0.0], top_p=0.7)              # needs the second one (0.91)
    assert nucleus["kept"].tolist() == [True, True, False]
    assert wbw.decode_distribution([2.0, 1.0, 0.0], top_p=1.0)["kept"].all()
    for bad in (dict(T=0.0), dict(top_p=0.0), dict(top_p=1.5), dict(top_k=0)):
        with pytest.raises(ValueError):
            wbw.decode_distribution([2.0, 1.0, 0.0], **bad)
    with pytest.raises(ValueError, match="one word per logit"):
        wbw.decoding_explorer([1.0, 2.0], ["a"])


def test_decoding_explorer_grids_and_precomputed_samples():
    fig = wbw.decoding_explorer(LOGITS, VOCAB, vary="top_k")
    labels = [t.get_text() for ax in fig.axes for t in ax.texts if t.get_text().startswith("top-k =")]
    assert labels == ["top-k = 1", "top-k = 2", "top-k = 5", "top-k = 10"]
    samples = {(0.5, None, 1.0): ["le chat dort", "le chat mange"], (2.0, None, 1.0): ["un loup hurle"]}
    fig = wbw.decoding_explorer(LOGITS, VOCAB, samples, vary="T")
    texts = " ".join(t.get_text() for ax in fig.axes for t in ax.texts)
    assert "le chat dort" in texts and "un loup hurle" in texts                 # the precomputed continuations
    assert "T = 0,5" in texts and "T = 2" in texts                               # the grid takes the keys' values
    calls = []

    def samples_fn(T, top_k, top_p):
        calls.append((T, top_k, top_p))
        return [f"T={T}"]

    wbw.decoding_explorer(LOGITS, VOCAB, samples_fn, grid={"T": [0.5, 2.0]})
    assert calls == [(0.5, None, 1.0), (2.0, None, 1.0)]


def test_decoding_explorer_names_its_unit():
    fig = wbw.decoding_explorer(LOGITS, VOCAB, grid={"T": [1.0]}, unit="caractère")
    texts = " ".join(t.get_text() for ax in fig.axes for t in ax.texts)
    labels = " ".join(ax.get_xlabel() for ax in fig.axes)
    assert "caractère(s) retenu(s)" in texts and "tirages du caractère suivant" in texts
    assert "caractères triés" in labels and "mot" not in texts + labels
    default = wbw.decoding_explorer(LOGITS, VOCAB, grid={"T": [1.0]})
    assert "mot(s) retenu(s)" in " ".join(t.get_text() for ax in default.axes for t in ax.texts)

def test_confusion_rates_and_the_threshold_of_least_cost():
    r = wbw.confusion_rates(tpr=0.8, fpr=0.1, prevalence=0.5)
    assert r["tp"] == pytest.approx(0.4) and r["fp"] == pytest.approx(0.05) and r["fn"] == pytest.approx(0.1)
    assert r["precision"] == pytest.approx(0.4 / 0.45) and r["recall"] == 0.8
    assert r["f1"] == pytest.approx(2 * 0.4 / (0.8 + 0.05 + 0.1))
    model = wbw._ScoreModel(2.0)
    assert model.best_threshold(0.5, 1.0, 1.0) == pytest.approx(1.0)            # equal costs, balanced: midpoint
    # the closed form is the argmin of the expected cost on a fine grid
    ts = np.linspace(-3, 5, 8001)
    for prevalence, c_fp, c_fn in ((0.1, 1.0, 1.0), (0.5, 1.0, 10.0), (0.01, 5.0, 1.0)):
        cost = c_fp * (1 - prevalence) * model.fpr(ts) + c_fn * prevalence * (1 - model.tpr(ts))
        assert model.best_threshold(prevalence, c_fp, c_fn) == pytest.approx(ts[np.argmin(cost)], abs=2e-3)
    rng = np.random.default_rng(0)
    y = (rng.random(400) < 0.3).astype(int)
    s = rng.normal(1.5 * y, 1.0)
    emp = wbw._ScoreModel(2.0, scores=s, labels=y)
    assert emp.tpr(-10) == 1.0 and emp.fpr(10) == 0.0
    t_star = emp.best_threshold(0.3, 1.0, 1.0)
    assert 0.0 < t_star < 1.5
    fig = wbw.threshold_explorer(scores=s, labels=y, prevalence=0.3)
    assert len(fig.axes) == 12                                                   # 3 thresholds × 4 panels
    for bad in (dict(prevalence=0.0), dict(cost_fp=0.0), dict(vary="zz")):
        with pytest.raises(ValueError):
            wbw.threshold_explorer(**bad)
    with pytest.raises(ValueError, match="separation"):
        wbw.threshold_explorer(scores=s, labels=y, vary="separation")


def test_threshold_explorer_varies_one_parameter_per_grid():
    fig = wbw.threshold_explorer(vary="prevalence")
    labels = [t.get_text() for ax in fig.axes for t in ax.texts if t.get_text().startswith("prévalence")]
    assert labels == ["prévalence = 50 %", "prévalence = 10 %", "prévalence = 1 %"]
    titles_ = [ax.get_title() for ax in fig.axes[::4]]
    assert titles_ == ["négatifs 50 % · positifs 50 %", "négatifs 90 % · positifs 10 %", "négatifs 99 % · positifs 1 %"]


def test_fit_explorer_regression_classification_and_errors():
    x, y = _tempo(0)
    fig = wbw.fit_explorer(_ridge(), x, y, resample=_tempo, polynomialfeatures__degree=(1, 15),
                           ridge__alpha=(1e-6, 100.0))
    heads = [ax.get_title().splitlines()[0] for ax in fig.axes]
    assert heads[:4] == ["degree = 1, alpha = 0,001", "degree = 6, alpha = 0,001", "degree = 10, alpha = 0,001",
                         "degree = 15, alpha = 0,001"]                           # the estimator's alpha is kept
    assert heads[4] == "le U de la validation" and heads[5].startswith("nouveau tirage n° 1")
    assert len(fig.axes) == 8
    assert all("MSE train" in ax.get_title() for ax in fig.axes[:4])
    fig = wbw.fit_explorer(_knn(), *_moons(), n_neighbors=(1, 101, 2))
    heads = [ax.get_title().splitlines()[0] for ax in fig.axes]
    assert heads[:4] == ["n_neighbors = 1", "n_neighbors = 35", "n_neighbors = 67", "n_neighbors = 101"]
    assert len(fig.axes) == 5 and "taux d'erreur" in fig.axes[0].get_title()      # no resample: no new draws
    assert fig.axes[4].get_lines()[2].get_markersize() == 11                     # the current point (k = 15)
    with pytest.raises(KeyError, match="not a parameter"):
        wbw.fit_explorer(_knn(), *_moons(), k=(1, 10))
    with pytest.raises(ValueError, match="one or two"):
        wbw.fit_explorer(_knn(), *_moons())
    X, y = _moons()
    with pytest.raises(ValueError, match="two features"):
        wbw.fit_explorer(_knn(), X[:, :1], y, n_neighbors=(1, 10))
    with pytest.raises(ValueError, match="one feature"):
        wbw.fit_explorer(_ridge(), X, y, ridge__alpha=(0.1, 1.0))


def test_layer_statistics_follow_the_gain():
    none = wbw.layer_statistics(1.0, "none", n_layers=10, width=200, n_samples=400, seed=1)
    assert len(none["activations"]) == 10 and none["std"].shape == (10,)
    assert np.allclose(none["std"], 1.0, atol=0.15)                              # g = 1, linear: the std holds
    assert none["saturated"].max() == 0.0
    shrink = wbw.layer_statistics(0.5, "none", n_layers=10, width=200, n_samples=400, seed=1)
    assert shrink["std"][-1] < 0.1 and np.allclose(shrink["theory"], np.sqrt(0.5) ** np.arange(1, 11))
    relu_he = wbw.layer_statistics(2.0, "relu", n_layers=10, width=200, n_samples=400, seed=1)
    assert 0.5 < relu_he["std"][-1] < 2.0                                        # He: ReLU holds with g = 2
    assert 0.4 < relu_he["saturated"].mean() < 0.6                               # half the units are off
    tanh_big = wbw.layer_statistics(4.0, "tanh", n_layers=10, width=200, n_samples=400, seed=1)
    assert tanh_big["saturated"][-1] > 0.1 and tanh_big["std"][-1] < 1.0
    again = wbw.layer_statistics(1.0, "none", n_layers=10, width=200, n_samples=400, seed=1)
    assert np.array_equal(again["std"], none["std"])                             # seeded
    with pytest.raises(ValueError, match="activation"):
        wbw.layer_statistics(1.0, "swish")
    with pytest.raises(ValueError, match="gain"):
        wbw.layer_statistics(0.0, "tanh")


def test_histogram_by_layer_has_one_strip_per_gain():
    fig = wbw.histogram_by_layer(grid=[0.5, 2.0], n_layers=8)
    assert len(fig.axes) == 2 * 8 + 2
    assert [ax.get_ylabel() for ax in fig.axes[::8]][:2] == ["g = 0,5", "g = 2"]


# ------------------------------------------------------------------------------------------------- live
def test_live_bricks_redraw_and_close_their_figures(monkeypatch, capsys):
    W = pytest.importorskip("ipywidgets")
    monkeypatch.setattr(wbw, "STATIC", False)
    plt.close("all")
    box = wbw.lr_explorer("1d")
    controls = box.children[0].children
    assert isinstance(controls[0], W.FloatSlider) and controls[0].description == "η"
    buttons = [c for c in controls if isinstance(c, W.Button)]
    assert [b.description for b in buttons] == ["▶ un pas", "⏩ tous les pas", "↺"]
    buttons[0].click()
    buttons[1].click()
    controls[0].value = 0.9
    assert plt.get_fignums() == [], "every redraw closes its figure"
    box = wbw.decoding_explorer(LOGITS, VOCAB)
    sliders = box.children[0].children
    assert [s.description for s in sliders] == ["T", "top-k", "top-p"]
    sliders[1].value = 3
    box = wbw.threshold_explorer()
    assert [s.description for s in box.children[0].children] == ["t", "prévalence", "C_FP", "C_FN", "séparation"]
    box = wbw.fit_explorer(_knn(), *_moons(), n_neighbors=(1, 101, 2))
    slider, = box.children[0].children
    assert isinstance(slider, W.IntSlider) and slider.value == 15 and slider.step == 2
    slider.value = 31
    x, y = _tempo(0)
    box = wbw.fit_explorer(_ridge(), x, y, resample=_tempo, polynomialfeatures__degree=(1, 15))
    degree, new_draw = box.children[0].children
    assert isinstance(new_draw, W.Checkbox)
    new_draw.value = True
    box = wbw.histogram_by_layer(n_layers=6)
    gain, activation = box.children[0].children
    assert isinstance(activation, W.Dropdown)
    activation.value = "relu"
    assert plt.get_fignums() == []
    capsys.readouterr()


# --------------------------------------------------------------------------------------- the demo notebook
def test_demo_briques_notebook_stores_static_grids_without_errors():
    nb = json.loads(BRIQUES_NB.read_text(encoding="utf-8"))
    images, stderr, widget_views = 0, [], 0
    for cell in nb["cells"]:
        for output in cell.get("outputs", []):
            assert output["output_type"] != "error", "expected no saved error in demo_briques.ipynb"
            widget_views += "application/vnd.jupyter.widget-view+json" in output.get("data", {})
            if output["output_type"] == "stream" and output["name"] == "stderr":
                stderr.append("".join(output["text"]))
            images += "image/png" in output.get("data", {})
    assert widget_views == 0, "expected static grids, not widget views: run it with tools/run_all_notebooks.py --inplace"
    assert images == 10, "expected ten static grids (two per brick)"
    assert stderr == [], f"expected no red output, got {stderr}"
    source = "\n".join("".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code")
    for brick in ("lr_explorer", "decoding_explorer", "threshold_explorer", "fit_explorer", "histogram_by_layer"):
        assert f"wbw.{brick}(" in source, f"the demo must call {brick}"


def test_static_grid_titles_never_show_a_python_name():
    """VL V7: « part_rare = 0,05 », « images_par_classe = 10 » in the static grids of ch. 29 and B1."""
    def draw(ax, part_rare=0.5, recouvrement=0):
        ax.plot([0, 1], [part_rare, recouvrement])
    fig = wbw.explore(draw, part_rare=[0.5, 0.05], recouvrement=[0, 25], static=True)
    assert titles(fig) == ["part rare : 0,5", "part rare : 0,05"] and fig._suptitle.get_text() == "recouvrement = 0"
    fig = wbw.explore(draw, part_rare=[0.5], recouvrement=[0, 25], vary="recouvrement", static=True,
                      labels={"recouvrement": "recouvrement : {} %", "part_rare": "part de la classe rare"})
    assert titles(fig) == ["recouvrement : 0 %", "recouvrement : 25 %"]
    assert fig._suptitle.get_text() == "part de la classe rare : 0,5"
