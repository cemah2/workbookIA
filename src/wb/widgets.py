"""Interactive manipulations for the notebooks, with an automatic static fallback.

    from wb import widgets as wbw

    def draw(ax, T=1.0):                      # the defaults of the function are the starting values
        p = softmax(logits / T)
        ax.bar(range(len(p)), p); ax.set_ylim(0, 1)

    wbw.explore(draw, T=(0.1, 10.0))          # a slider when ipywidgets runs in a live notebook…
                                              # … else a static grid of 4 values of T (small multiples)
    wbw.slider_plot(draw, T=[0.2, 1.0, 5.0])  # one parameter, these exact values in the grid
    wbw.compare(draw, {"T": 0.3}, {"T": 3.0}, labels=("froide", "chaude"))     # two settings side by side
    wbw.stepper(draw_step, n_steps=20)        # « pas suivant » buttons; static: a strip of a few steps

A drawing function receives an ``Axes`` as its first parameter when that parameter is named ``ax``;
otherwise it draws on the current axes (``plt.plot``…) and ``explore`` sets them before the call. It must not
create its own figure.

Parameter specifications (keyword arguments of ``explore``, ``slider_plot`` and ``compare``):

- ``(lo, hi)`` or ``(lo, hi, step)``: a slider (integers when all three are integers; logarithmic when
  ``lo > 0`` and ``hi / lo >= 100``, e.g. a learning rate);
  a tuple of two or three NUMBERS is always read this way: ``(0.1, 0.5, 0.9)`` is « 0.1 to 0.5 by steps of
  0.9 », not three values (write the list ``[0.1, 0.5, 0.9]`` for a choice among three values);
- a list: a choice among its values (numbers or strings);
- ``bool``: a check box.

The starting value is the default of the function, else the middle of the range (the first value of a list).
The static grid varies ONE parameter (``vary=``, else the first one) over 3 or 4 values (``grid={name: [...]}``
to choose them) and keeps the others at their starting value.

When is the fallback used? When ``ipywidgets`` is missing, when the code does not run in a Jupyter kernel
(a script, ``pytest``, the in-process engine), or when ``WB_STATIC_WIDGETS=1`` is set, which
``tools/run_all_notebooks.py`` does: the executed solutions, and GitHub, then show the grid. ``static=True``
forces it for one call; ``wbw.STATIC = True`` for a whole session (e.g. before printing a notebook).

On Colab the core widgets (sliders, buttons, check boxes, output areas: all that this module uses) work without
``output.enable_custom_widget_manager()``, which is only needed for third-party widgets.
"""

from __future__ import annotations

import inspect
import math
import os
from typing import Callable, Sequence

import numpy as np

STATIC: bool | None = None          # None = automatic; True forces the static grids; False forces the widgets
GRID_VALUES = 4                     # values of the varying parameter in a static grid
PANEL = (3.3, 2.9)                  # inches per panel of a static grid
SINGLE = (6.4, 4.0)                 # inches of the figure under a slider
_notified = {"missing": False}


# ------------------------------------------------------------------------------------------------ detection
def _ipywidgets():
    try:
        import ipywidgets
    except ImportError:
        return None
    return ipywidgets


def _in_kernel() -> bool:
    try:
        from IPython import get_ipython
    except ImportError:
        return False
    shell = get_ipython()
    return shell is not None and hasattr(shell, "kernel")


def is_interactive() -> bool:
    """True when sliders can be shown: ipywidgets installed, a Jupyter kernel, and no static override."""
    if STATIC is not None:
        return not STATIC
    if os.environ.get("WB_STATIC_WIDGETS", "").strip().lower() in {"1", "true", "yes"}:
        return False
    if not _in_kernel():
        return False
    if _ipywidgets() is None:
        if not _notified["missing"]:
            _notified["missing"] = True
            print("ℹ️ ipywidgets n'est pas installé : les manipulations s'affichent en grille statique "
                  "(pip install ipywidgets==8.1.9, puis redémarre le noyau).")
        return False
    return True


# ------------------------------------------------------------------------------------------------ parameters
class _Param:
    """One parameter: its kind, its range or choices, its starting value and the values of the static grid."""

    def __init__(self, name: str, spec, default=inspect.Parameter.empty):
        self.name = name
        self.log = False
        self.step = None
        if isinstance(spec, bool) or spec is bool:
            self.kind = "bool"
            self.choices = [False, True]
            self.default = bool(spec) if isinstance(spec, bool) else False
        elif isinstance(spec, tuple) and 2 <= len(spec) <= 3 and all(isinstance(v, (int, float, np.number))
                                                                       for v in spec):
            lo, hi = float(spec[0]), float(spec[1])
            if not lo < hi:
                raise ValueError(f"{name}: expected lo < hi, got {spec}")
            integers = all(isinstance(v, (int, np.integer)) and not isinstance(v, bool) for v in spec)
            self.kind = "int" if integers else "float"
            self.lo, self.hi = (int(lo), int(hi)) if integers else (lo, hi)
            self.log = (not integers) and lo > 0 and hi / lo >= 100
            if len(spec) == 3:
                self.step = spec[2]
            elif integers:
                self.step = 1
            else:
                self.step = (hi - lo) / 100
            if default is inspect.Parameter.empty:
                mid = math.sqrt(lo * hi) if self.log else (lo + hi) / 2
                self.default = int(round(mid)) if integers else _nice(mid)
            else:
                self.default = default
        elif isinstance(spec, (list, tuple, range)) and len(spec) >= 1:
            self.kind = "choice"
            self.choices = list(spec)
            self.default = self.choices[0] if default is inspect.Parameter.empty else default
        else:
            raise TypeError(f"{name}: expected (lo, hi[, step]), a list of values or a bool, got {spec!r}")

    def grid(self, n: int = GRID_VALUES) -> list:
        if self.kind == "bool":
            return [False, True]
        if self.kind == "choice":
            if len(self.choices) <= n:
                return list(self.choices)
            idx = np.round(np.linspace(0, len(self.choices) - 1, n)).astype(int)
            return [self.choices[i] for i in idx]
        if self.kind == "int":
            if int(self.step) > 1:                      # (1, 101, 2): only the values the slider can take
                allowed = list(range(self.lo, self.hi + 1, int(self.step)))
                idx = sorted({int(round(v)) for v in np.linspace(0, len(allowed) - 1, min(n, len(allowed)))})
                return [allowed[i] for i in idx]
            values = sorted({int(round(v)) for v in np.linspace(self.lo, self.hi, n)})
            return values
        if self.log:
            return [_nice(v) for v in np.geomspace(self.lo, self.hi, n)]
        return [_nice(v) for v in np.linspace(self.lo, self.hi, n)]

    def control(self, value=None):
        """The ipywidgets control (only called when ipywidgets is importable)."""
        W = _ipywidgets()
        value = self.default if value is None else value
        label = self.name
        if self.kind == "bool":
            return W.Checkbox(value=bool(value), description=label, indent=False)
        if self.kind == "choice":
            if all(isinstance(c, (int, float, np.number)) for c in self.choices):
                return W.SelectionSlider(options=[(_fmt(c), c) for c in self.choices], value=value,
                                         description=label, continuous_update=False)
            return W.Dropdown(options=self.choices, value=value, description=label)
        if self.kind == "int":
            return W.IntSlider(value=int(value), min=self.lo, max=self.hi, step=int(self.step),
                               description=label, continuous_update=False)
        if self.log:
            return W.FloatLogSlider(value=float(value), base=10, min=math.log10(self.lo),
                                    max=math.log10(self.hi), step=0.05, description=label,
                                    continuous_update=False, readout_format=".3g")
        return W.FloatSlider(value=float(value), min=self.lo, max=self.hi, step=float(self.step),
                             description=label, continuous_update=False, readout_format=".3g")


def _nice(value: float) -> float:
    """Round to 3 significant digits (grid titles and starting values read well)."""
    if value == 0 or not math.isfinite(value):
        return float(value)
    digits = 3 - int(math.floor(math.log10(abs(value)))) - 1
    return float(round(value, digits))


def _fmt(value) -> str:
    if isinstance(value, bool):
        return "oui" if value else "non"
    if isinstance(value, (float, np.floating)):
        if float(value).is_integer() and abs(value) < 1e6:
            return str(int(value))                    # 1000, not « 1e+03 » (V4, the outlier of ch. 12)
        return f"{value:.3g}".replace(".", ",").replace("-", "−")   # French: 0,5 ; −0,2 (V5, the grids of ch. 17)
    return str(value)


def _params(fn: Callable, spec: dict) -> dict[str, _Param]:
    if not spec:
        raise ValueError("expected at least one parameter specification, e.g. lr=(0.001, 1.0)")
    defaults = {}
    try:
        for p in inspect.signature(fn).parameters.values():
            if p.default is not inspect.Parameter.empty:
                defaults[p.name] = p.default
    except (TypeError, ValueError):
        pass
    return {name: _Param(name, s, defaults.get(name, inspect.Parameter.empty)) for name, s in spec.items()}


def _takes_ax(fn: Callable) -> bool:
    try:
        first = next(iter(inspect.signature(fn).parameters.values()), None)
    except (TypeError, ValueError):
        return False
    return first is not None and first.name == "ax"


def _call(fn: Callable, ax, params: dict, args: tuple = ()) -> None:
    import matplotlib.pyplot as plt

    if _takes_ax(fn):
        fn(ax, *args, **params)
    else:
        plt.sca(ax)
        fn(*args, **params)


def _plt():
    import matplotlib.pyplot as plt

    return plt


def _display(obj) -> None:
    from IPython.display import display

    display(obj)


# ------------------------------------------------------------------------------------------------ static grids
def _grid_figure(fn: Callable, settings: Sequence, titles: Sequence[str], *, title: str | None = None,
                 panel=PANEL, sharey: bool = False):
    """One row of panels; each setting is a dict of keyword arguments or a tuple of positional ones."""
    plt = _plt()
    n = len(settings)
    fig, axes = plt.subplots(1, n, figsize=(panel[0] * n, panel[1] + (0.35 if title else 0.0)),
                             squeeze=False, sharey=sharey, layout="constrained")
    owns = []
    for ax, params, label in zip(axes[0], settings, titles):
        if isinstance(params, dict):
            _call(fn, ax, params)
        else:
            _call(fn, ax, {}, tuple(params))
        owns.append(ax.get_title())
    # The title the drawing writes stays (V2, apprenant simulé: « troncature, arrondi, mesurée » were overwritten):
    # under the setting when it changes from panel to panel (it holds numbers), once above the panels when it is
    # the same everywhere (a fixed explanation).
    common = owns[0] if n > 1 and owns[0] and all(o == owns[0] for o in owns) else ""
    for ax, own, label in zip(axes[0], owns, titles):
        if own and label in own.split("\n") and not common:
            ax.set_title(own, fontsize=9.5)          # the drawing already says the setting (V4: « k = 1 » twice)
        elif own and own != label and not common:
            ax.set_title(f"{label}\n{own}", fontsize=9.5)
        else:
            ax.set_title(label, fontsize=10.5)
    if common:
        title = f"{common} · {title}" if title else common
    if title:
        # The title gets its own band above the panels: with a fixed aspect ratio (a drawing of cells, a
        # square map) the constrained layout leaves the panel titles at the top of the box, under the suptitle.
        height = fig.get_size_inches()[1]
        fig.suptitle(title, fontweight="bold", y=0.995, va="top")
        fig.get_layout_engine().set(rect=(0.0, 0.0, 1.0, 1.0 - 0.45 / height))
    return fig


def setting_label(name: str, value, labels: dict | None = None) -> str:
    """How a setting reads in a panel title of a static grid.

    ``labels`` maps a parameter to its label: a format with ``{}`` (« recouvrement : {} % ») or a name
    (« seuil des femmes »). Without one, a symbol stays as written (« T = 0,1 », « k = 3 ») and a Python name made of
    words loses its underscores (``part_rare`` → « part rare : 0,05 »): no variable name in a figure (VL V7)."""
    shown = _fmt(value)
    label = (labels or {}).get(name)
    if label:
        return label.format(shown) if "{}" in label else f"{label} : {shown}"
    if "_" in name.strip("_"):
        return f"{name.strip('_').replace('_', ' ')} : {shown}"
    return f"{name} = {shown}"


def static_grid(fn: Callable, *, vary: str | None = None, grid: dict | None = None, title: str | None = None,
                sharey: bool = False, labels: dict | None = None, **spec):
    """The static fallback of ``explore``: ``GRID_VALUES`` panels where one parameter varies. Returns the figure.
    ``labels``: how each parameter reads in the titles (:func:`setting_label`)."""
    params = _params(fn, spec)
    vary = vary or next(iter(params))
    if vary not in params:
        raise KeyError(f"vary={vary!r} is not one of {list(params)}")
    values = list((grid or {}).get(vary) or params[vary].grid())
    fixed = {name: p.default for name, p in params.items() if name != vary}
    settings = [{**fixed, vary: v} for v in values]
    titles = [setting_label(vary, v, labels) for v in values]
    if fixed and title is None:
        title = ", ".join(setting_label(k, v, labels) for k, v in fixed.items())
    return _grid_figure(fn, settings, titles, title=title, sharey=sharey)


# ------------------------------------------------------------------------------------------------ explore
def explore(fn: Callable, *, vary: str | None = None, grid: dict | None = None, title: str | None = None,
            static: bool | None = None, sharey: bool = False, size=SINGLE, labels: dict | None = None, **spec):
    """Draw ``fn`` under sliders (one per parameter); static fallback: a grid where ``vary`` varies.

    Each keyword of ``spec`` follows the module docstring: ``(lo, hi)`` or ``(lo, hi, step)`` is a slider (a tuple
    of three numbers is ALWAYS (lo, hi, step), never three values), a list is a choice, ``bool`` a check box.

    Returns the widget box (interactive) or the matplotlib figure (static).
    """
    if static or (static is None and not is_interactive()):
        return static_grid(fn, vary=vary, grid=grid, title=title, sharey=sharey, labels=labels, **spec)
    W = _ipywidgets()
    plt = _plt()
    params = _params(fn, spec)
    controls = {name: p.control() for name, p in params.items()}
    out = W.Output()

    def redraw(_change=None):
        values = {name: c.value for name, c in controls.items()}
        with out:
            out.clear_output(wait=True)
            fig, ax = plt.subplots(figsize=size)
            _call(fn, ax, values)
            if title:
                fig.suptitle(title, fontweight="bold")
            plt.show()
            plt.close(fig)

    for control in controls.values():
        control.observe(redraw, names="value")
    redraw()
    box = W.VBox([W.HBox(list(controls.values())), out])
    _display(box)
    return box


def slider_plot(fn: Callable, *, title: str | None = None, static: bool | None = None, size=SINGLE,
                labels: dict | None = None, **spec):
    """``explore`` with exactly one parameter; a list of values gives these exact values to the grid."""
    if len(spec) != 1:
        raise ValueError(f"slider_plot takes exactly one parameter, got {list(spec)}")
    (name, values), = spec.items()
    grid = {name: list(values)} if isinstance(values, (list, range)) else None
    return explore(fn, grid=grid, title=title, static=static, size=size, labels=labels, **spec)


# ------------------------------------------------------------------------------------------------ compare
def compare(fn: Callable, a: dict, b: dict, *, labels: Sequence[str] = ("A", "B"), title: str | None = None,
            static: bool | None = None, sharey: bool = True, **spec):
    """Two settings of ``fn`` side by side. With ``spec``, each side gets its own controls (interactive).

    Static: the two panels drawn with ``a`` and ``b``. Returns the widget box or the figure.
    """
    def caption(label, params):
        # a value the label already says (« prior uniforme » for prior = uniforme) is not repeated
        shown = [f"{k} = {_fmt(v)}" for k, v in params.items() if f"{k} = {_fmt(v)}" not in label
                 and not (isinstance(v, str) and v in label)]
        return f"{label} : " + ", ".join(shown) if shown else label

    if static or (static is None and not is_interactive()) or not spec:
        return _grid_figure(fn, [a, b], [caption(labels[0], a), caption(labels[1], b)], title=title,
                            panel=(4.2, 3.2), sharey=sharey)
    W = _ipywidgets()
    plt = _plt()
    params = _params(fn, spec)
    columns = []
    sides = []
    for label, start in zip(labels, (a, b)):
        controls = {name: p.control(start.get(name)) for name, p in params.items()}
        out = W.Output()
        sides.append((label, controls, out))
        columns.append(W.VBox([W.HTML(f"<b>{label}</b>"), *controls.values(), out]))

    def redraw_side(label, controls, out):
        values = {name: c.value for name, c in controls.items()}
        with out:
            out.clear_output(wait=True)
            fig, ax = plt.subplots(figsize=(4.6, 3.4))
            _call(fn, ax, values)
            ax.set_title(caption(label, values), fontsize=10.5)
            plt.show()
            plt.close(fig)

    for label, controls, out in sides:
        for control in controls.values():
            control.observe(lambda _c, s=(label, controls, out): redraw_side(*s), names="value")
        redraw_side(label, controls, out)
    box = W.VBox([W.HTML(f"<b>{title}</b>") if title else W.HTML(""), W.HBox(columns)])
    _display(box)
    return box


# ------------------------------------------------------------------------------------------------ stepper
def stepper(draw: Callable, n_steps: int, *, static_steps: Sequence[int] | None = None, label: str = "pas",
            title: str | None = None, static: bool | None = None, size=SINGLE, sharey: bool = False):
    """Unroll an algorithm: ``draw(ax, i)`` shows the state after ``i`` steps (``i`` = 0 … ``n_steps``).

    Interactive: « ◀ », « ▶ pas suivant », « ↺ » buttons and a slider. Static: a strip of the first steps
    (``static_steps``, default 0, 1, 2 and the last one). ``draw`` must depend on ``i`` only (replayable).
    """
    if n_steps < 1:
        raise ValueError(f"expected n_steps >= 1, got {n_steps}")
    if static or (static is None and not is_interactive()):
        steps = list(static_steps) if static_steps is not None else sorted({0, 1, 2, n_steps} & set(range(n_steps + 1)))
        steps = [int(s) for s in steps]
        bad = [s for s in steps if not 0 <= s <= n_steps]
        if bad:
            raise ValueError(f"static_steps must lie in 0 … {n_steps}, got {bad}")
        return _grid_figure(draw, [(s,) for s in steps], [f"{label} {s}" for s in steps], title=title,
                            sharey=sharey)
    W = _ipywidgets()
    plt = _plt()
    slider = W.IntSlider(value=0, min=0, max=n_steps, description=label, continuous_update=False)
    prev_button = W.Button(description="◀", layout=W.Layout(width="48px"))
    next_button = W.Button(description="▶ pas suivant")
    reset_button = W.Button(description="↺", layout=W.Layout(width="48px"))
    out = W.Output()

    def redraw(_change=None):
        with out:
            out.clear_output(wait=True)
            fig, ax = plt.subplots(figsize=size)
            _call(draw, ax, {}, (slider.value,))
            if title:
                fig.suptitle(title, fontweight="bold")
            plt.show()
            plt.close(fig)

    def move(delta):
        slider.value = int(min(max(slider.value + delta, 0), n_steps))

    prev_button.on_click(lambda _b: move(-1))
    next_button.on_click(lambda _b: move(+1))
    reset_button.on_click(lambda _b: setattr(slider, "value", 0))
    slider.observe(redraw, names="value")
    redraw()
    box = W.VBox([W.HBox([prev_button, next_button, reset_button, slider]), out])
    _display(box)
    return box


# ================================================================================================ shared bricks
# Five ready-made manipulations reused by several chapters (docs/AMELIORATIONS.md §2.7, docs/VISUELS.md §5):
# lr_explorer, decoding_explorer, threshold_explorer, fit_explorer, histogram_by_layer. Each one draws its
# panels from a few numbers (no training in a redraw), shows speaking defaults, varies ONE parameter in its
# static grid, closes its figure after display, and reads in French (decimal comma, « − »).

ROW_PANEL = (3.0, 2.7)              # inches per panel of a multi-panel row (static grid of a brick)


def _palette():
    from wb import plot

    return plot


def _frn(value, digits: int = 2) -> str:
    """A number for a title, the French way: « 0,30 », « −1,5 », « 12 » for an integer value."""
    if isinstance(value, bool):
        return "oui" if value else "non"
    if isinstance(value, str):
        return value
    if value is None:
        return "—"
    if isinstance(value, (int, np.integer)):
        return str(int(value)).replace("-", "−")
    if not math.isfinite(value):
        return "∞" if value > 0 else "−∞"
    if abs(value) >= 1000:
        text = f"{value:,.0f}".replace(",", "\u202f")        # 1 234 (narrow no-break space)
    elif 0 < abs(value) < 0.001:
        text = f"{value:.2g}"
    else:
        text = f"{value:.{digits}f}".rstrip("0").rstrip(".") if digits else f"{value:.0f}"
        if text in ("", "-0", "-"):
            text = "0"
    return text.replace(".", ",").replace("-", "−")


def _pct(value: float, digits: int = 0) -> str:
    return _frn(100 * value, digits) + " %"


def _rows_figure(draw_row: Callable, settings: Sequence[dict], row_titles: Sequence[str], ncols: int, *,
                 panel=ROW_PANEL, title: str | None = None, width_ratios=None):
    """One row of ``ncols`` panels per setting (a multi-panel brick); ``draw_row(axes, **setting)``."""
    plt = _plt()
    n = len(settings)
    fig, axes = plt.subplots(n, ncols, figsize=(panel[0] * ncols, panel[1] * n + (0.4 if title else 0.0)),
                             squeeze=False, layout="constrained", gridspec_kw={"width_ratios": width_ratios})
    for row, params, label in zip(axes, settings, row_titles):
        draw_row(row, **params)
        lift = 18 if row[0].get_title() else 9            # above the panel's own title when it has one
        row[0].annotate(label, xy=(0, 1.0), xycoords="axes fraction", xytext=(0, lift), textcoords="offset points",
                        ha="left", va="bottom", fontsize=10.5, fontweight="bold", annotation_clip=False)
    if title:
        fig.suptitle(title, fontweight="bold")
    return fig


def _interactive(make_figure: Callable, controls: dict, *, buttons: Sequence = (), title: str | None = None):
    """Controls over an output area; ``make_figure(values)`` returns the figure of the current values.

    ``buttons``: ``(label, on_click)`` pairs; each click runs ``on_click()`` then redraws. Returns the box.
    """
    W = _ipywidgets()
    plt = _plt()
    out = W.Output()

    def redraw(_change=None):
        values = {name: c.value for name, c in controls.items()}
        with out:
            out.clear_output(wait=True)
            fig = make_figure(values)
            if title:
                fig.suptitle(title, fontweight="bold")
            plt.show()
            plt.close(fig)

    for control in controls.values():
        control.observe(redraw, names="value")
    widgets_row = list(controls.values())
    for label, on_click in buttons:
        button = W.Button(description=label)
        button.on_click(lambda _b, f=on_click: (f(), redraw()))
        widgets_row.append(button)
    redraw()
    box = W.VBox([W.HBox(widgets_row), out])
    _display(box)
    return box


def _static_now(static) -> bool:
    return bool(static) or (static is None and not is_interactive())


def _verdict_factor(r: float) -> tuple[str, str]:
    """The fate of a step of factor ``r = 1 − ηa`` on a parabola: text and colour."""
    P = _palette()
    if r >= 1:
        return "ne bouge pas", P.TEXT_MUTED
    if r >= 0:
        return "converge en glissant", P.GOOD
    if r > -1 + 1e-12:
        return "converge en oscillant", P.CATEGORICAL[1]
    if abs(r + 1) <= 1e-12:
        return "oscille sans fin", P.CATEGORICAL[1]
    return "diverge", P.BAD


# ------------------------------------------------------------------------------------------------ lr_explorer
def descent_path(grad: Callable, x0, lr: float, n: int) -> np.ndarray:
    """The ``n + 1`` points of plain gradient descent from ``x0`` (deterministic, no state)."""
    x = np.array(x0, dtype=float)
    path = [x.copy()]
    for _ in range(n):
        x = x - lr * np.asarray(grad(x), dtype=float)
        path.append(x.copy())
    return np.array(path)


def _draw_lr_1d(ax, lr: float, x0: float, n: int, a: float) -> None:
    P = _palette()
    f = lambda x: 0.5 * a * x ** 2             # noqa: E731
    path = descent_path(lambda x: a * x, x0, lr, n)
    half = max(2.2, abs(x0) * 1.25)
    xs = np.linspace(-half, half, 201)
    ax.plot(xs, f(xs), color=P.TEXT_MUTED, lw=1.5)
    ax.set_xlim(-half, half)
    ax.set_ylim(-0.08 * f(half), 1.05 * f(half))
    ax.set_xlabel("x")
    ax.plot(path, f(path), "-", color=P.CATEGORICAL[1], alpha=0.45, lw=1.2)
    ax.plot(path, f(path), "o", color=P.CATEGORICAL[1], ms=5, alpha=0.8)
    for i, x in enumerate(path):
        if i <= 6 and abs(x) <= half:              # the first steps are numbered; later ones pile up
            ax.annotate(str(i), (x, f(x)), textcoords="offset points", xytext=(0, 6), ha="center", fontsize=8,
                        color=P.TEXT_MUTED)
    x = path[-1]
    if abs(x) <= half:                          # the tangent and the step −η f'(x) at the current point
        slope = a * x
        ax.plot([x - 0.6, x + 0.6], [f(x) - 0.6 * slope, f(x) + 0.6 * slope], "--", color=P.TEXT_MUTED, lw=1)
        if abs(lr * slope) > 1e-9:
            ax.annotate("", xy=(x - lr * slope, f(x)), xytext=(x, f(x)),
                        arrowprops=dict(arrowstyle="->", color=P.CATEGORICAL[1], lw=1.8))
        ax.plot([x], [f(x)], "o", color=P.CATEGORICAL[1], ms=10)
    r = 1 - lr * a
    verdict, colour = _verdict_factor(r)
    ax.text(0.02, 0.97, f"η = {_frn(lr, 3)}  1 − ηa = {_frn(r, 2)}", transform=ax.transAxes, va="top",
            family="monospace", fontsize=9)
    ax.text(0.02, 0.87, verdict, transform=ax.transAxes, va="top", fontsize=10.5, fontweight="bold", color=colour)
    ax.text(0.98, 0.03, f"x({n}) = {_frn(float(x), 3)}", transform=ax.transAxes, va="bottom", ha="right",
            family="monospace", fontsize=8.5)


_VALLEY_A = (2.0, 20.0)                     # curvatures of x² + 10 y²


def _draw_lr_2d(ax, lr: float, x0, n: int) -> None:
    P = _palette()
    ax_, ay_ = _VALLEY_A
    path = descent_path(lambda p: np.array([ax_ * p[0], ay_ * p[1]]), x0, lr, n)
    gx, gy = np.meshgrid(np.linspace(-2.2, 2.2, 121), np.linspace(-1.1, 1.1, 81))
    z = gx ** 2 + 10 * gy ** 2
    ax.contour(gx, gy, z, levels=[0.05, 0.2, 0.5, 1, 2, 4, 8, 12], colors=[P.TEXT_MUTED], linewidths=0.8,
               alpha=0.7)
    ax.plot(path[:, 0], path[:, 1], "-", color=P.CATEGORICAL[1], alpha=0.5, lw=1.2)
    ax.plot(path[:, 0], path[:, 1], "o", color=P.CATEGORICAL[1], ms=4, alpha=0.8)
    ax.plot([path[-1, 0]], [path[-1, 1]], "o", color=P.CATEGORICAL[1], ms=9)
    ax.plot([0], [0], "+", color=P.TEXT, ms=10, mew=1.5)
    ax.set_xlim(-2.2, 2.2)
    ax.set_ylim(-1.4, 1.4)
    ax.set_xlabel("x (pente douce : a = 2)")
    ax.set_ylabel("y (pente raide : a = 20)")
    rx, ry = 1 - lr * ax_, 1 - lr * ay_
    worst = ry if abs(ry) >= abs(rx) else rx
    if abs(worst) >= 1 - 1e-12:
        verdict, colour = _verdict_factor(worst)
    elif ry < 0:
        verdict, colour = "zigzague en y, converge", P.CATEGORICAL[1]
    else:
        verdict, colour = "converge en glissant", P.GOOD
    ax.text(0.02, 0.97, f"η = {_frn(lr, 3)}\n1 − 2η = {_frn(rx, 2)}  1 − 20η = {_frn(ry, 2)}",
            transform=ax.transAxes, va="top", family="monospace", fontsize=8.5)
    ax.text(0.02, 0.80, verdict, transform=ax.transAxes, va="top", fontsize=10.5, fontweight="bold", color=colour)
    ax.text(0.98, 0.03, f"y({n}) = {_frn(float(path[-1, 1]), 3)}", transform=ax.transAxes, va="bottom",
            ha="right", family="monospace", fontsize=8.5)


def lr_explorer(mode: str = "1d", *, lr: float | None = None, x0=None, a: float = 2.0, n_steps: int = 15,
                grid: Sequence[float] | None = None, static: bool | None = None, title: str | None = None):
    """The learning rate on a parabola (``mode="1d"``: L = (a/2) x², factor 1 − ηa) or in the valley
    x² + 10 y² (``mode="2d"``: factors 1 − 2η and 1 − 20η), with the verdict converge / oscille / diverge.

    Interactive: sliders η and x₀, buttons « ▶ un pas », « ⏩ tous les pas », « ↺ ». Static: one panel per
    learning rate of ``grid`` (default: glides, oscillates, oscillates slowly, diverges), ``n_steps`` steps each.
    Reused in 0B.50, 1.17, 5.19, 18.12, 19.14. Returns the figure (static) or the widget box.
    """
    if mode not in ("1d", "2d"):
        raise ValueError(f"mode must be '1d' or '2d', got {mode!r}")
    if a <= 0:
        raise ValueError(f"the curvature a must be positive, got {a}")
    if mode == "1d":
        lr = 0.3 / (a / 2) if lr is None else lr
        x0 = 1.8 if x0 is None else float(x0)
        values = list(grid) if grid is not None else [_nice(c / a) for c in (0.4, 1.5, 1.9, 2.1)]
        lr_hi = _nice(2.4 / a)
        title = title if title is not None else f"Descente sur L = (a/2)·x², a = {_frn(a, 2)} : le facteur 1 − ηa décide"
        draw = lambda ax, lr, x0, n: _draw_lr_1d(ax, lr, x0, n, a)        # noqa: E731
        ncols_panel = PANEL
    else:
        lr = 0.03 if lr is None else lr
        x0 = (-1.8, 0.8) if x0 is None else tuple(float(v) for v in x0)
        values = list(grid) if grid is not None else [0.02, 0.075, 0.095, 0.105]
        lr_hi = 0.12
        title = title if title is not None else "Vallée x² + 10 y² : la pente la plus raide fixe le η maximal"
        draw = _draw_lr_2d
        ncols_panel = (3.6, 3.1)
    if _static_now(static):
        fig = _grid_figure(lambda ax, lr: draw(ax, lr, x0, n_steps), [{"lr": v} for v in values],
                           [f"η = {_frn(v, 3)}" for v in values], title=title, panel=ncols_panel)
        return fig
    W = _ipywidgets()
    plt = _plt()
    state = {"n": 0}
    controls = {"lr": W.FloatSlider(value=float(lr), min=0.0, max=lr_hi, step=lr_hi / 120, description="η",
                                    continuous_update=False, readout_format=".3f")}
    if mode == "1d":
        controls["x0"] = W.FloatSlider(value=x0, min=-2.0, max=2.0, step=0.1, description="x₀",
                                       continuous_update=False)
    else:
        controls["x0"] = W.FloatSlider(value=x0[0], min=-2.0, max=2.0, step=0.1, description="x₀",
                                       continuous_update=False)
        controls["y0"] = W.FloatSlider(value=x0[1], min=-1.0, max=1.0, step=0.1, description="y₀",
                                       continuous_update=False)

    def make_figure(values):
        fig, ax = plt.subplots(figsize=SINGLE if mode == "1d" else (6.4, 3.6))
        start = values["x0"] if mode == "1d" else (values["x0"], values["y0"])
        draw(ax, values["lr"], start, state["n"])
        return fig

    def one_step():
        state["n"] = min(state["n"] + 1, n_steps)

    def all_steps():
        state["n"] = n_steps

    def reset():
        state["n"] = 0

    return _interactive(make_figure, controls, buttons=[("▶ un pas", one_step), ("⏩ tous les pas", all_steps),
                                                        ("↺", reset)], title=title)


# ------------------------------------------------------------------------------------------- decoding_explorer
def decode_distribution(logits, T: float = 1.0, top_k: int | None = None, top_p: float = 1.0) -> dict:
    """The next-token distribution after temperature, top-k and top-p (nucleus) filtering.

    Returns ``{"p": probabilities (renormalised, zeros for the excluded tokens), "p_raw": the probabilities after
    the temperature only, "kept": boolean mask,
    "order": indices sorted by decreasing probability, "entropy_bits": H of the filtered distribution,
    "p_max": probability of the most likely token}``. The most likely token is always kept.
    """
    z = np.asarray(logits, dtype=float).ravel()
    if z.size == 0:
        raise ValueError("expected at least one logit")
    if T <= 0:
        raise ValueError(f"the temperature must be positive, got {T}")
    if not 0 < top_p <= 1:
        raise ValueError(f"top_p must lie in (0, 1], got {top_p}")
    s = z / T
    p = np.exp(s - s.max())
    p /= p.sum()
    order = np.argsort(-p, kind="stable")
    kept = np.zeros(z.size, dtype=bool)
    k = z.size if top_k is None else int(top_k)
    if k < 1:
        raise ValueError(f"top_k must be at least 1, got {top_k}")
    kept[order[:k]] = True
    cum = np.cumsum(p[order])
    nucleus = np.searchsorted(cum, top_p * (1 - 1e-12)) + 1     # smallest set whose mass reaches top_p
    mask_p = np.zeros(z.size, dtype=bool)
    mask_p[order[:max(1, nucleus)]] = True
    kept &= mask_p
    q = np.where(kept, p, 0.0)
    q /= q.sum()
    nz = q[q > 0]
    return {"p": q, "p_raw": p, "kept": kept, "order": order, "entropy_bits": float(-(nz * np.log2(nz)).sum()),
            "p_max": float(q.max())}


def _draw_decoding(axes, logits, vocab, T, top_k, top_p, samples, n_samples, seed, max_bars, unit="mot") -> None:
    P = _palette()
    d = decode_distribution(logits, T, top_k, top_p)
    ax, ax_text = axes
    order = d["order"][:max_bars]
    heights = np.where(d["kept"][order], d["p"][order], d["p_raw"][order])   # excluded: their mass before the cut
    colours = [P.CATEGORICAL[0] if d["kept"][i] else "#c9c8c4" for i in order]
    ax.bar(range(len(order)), heights, color=colours)
    ax.set_xticks(range(len(order)))
    ax.set_xticklabels([str(vocab[i]) for i in order], rotation=45, ha="right", fontsize=8.5)
    ax.set_ylim(0, 1)
    ax.set_ylabel("probabilité")
    for j, h in enumerate(heights):
        if h >= 0.02:
            ax.text(j, h + 0.015, _frn(h, 2), ha="center", fontsize=7.5)
    n_kept = int(d["kept"].sum())
    ax.text(0.98, 0.97, f"H = {_frn(d['entropy_bits'], 2)} bits\np(max) = {_frn(d['p_max'], 2)}\n"
                        f"{n_kept} {unit}(s) retenu(s)", transform=ax.transAxes, va="top", ha="right",
            family="monospace", fontsize=8.5)
    ax.set_xlabel(f"{unit}s triés par probabilité décroissante" + (" (gris : exclus)" if n_kept < len(order) else ""))
    if samples is None:
        rng = np.random.default_rng(seed)
        draws = [str(vocab[i]) for i in rng.choice(len(d["p"]), size=n_samples, p=d["p"])]
        lines = [f"tirages du {unit} suivant :"] + [f"  {j + 1}. {w}" for j, w in enumerate(draws)]
    else:
        got = samples(T, top_k, top_p) if callable(samples) else samples.get((T, top_k, top_p), [])
        lines = ["continuations avec ces réglages :"] + [f"  {j + 1}. {str(w)[:60]}" for j, w in
                                                         enumerate(list(got)[:n_samples])]
        if not got:
            lines.append("  (aucune continuation précalculée pour ce réglage)")
    ax_text.axis("off")
    ax_text.text(0.0, 0.98, "\n".join(lines), transform=ax_text.transAxes, va="top", ha="left",
                 family="monospace", fontsize=9)


def decoding_explorer(logits, vocab, samples=None, *, T: float = 1.0, top_k: int | None = None,
                      top_p: float = 1.0, vary: str = "T", grid: dict | None = None, n_samples: int = 5,
                      seed: int = 0, max_bars: int = 12, static: bool | None = None, title: str | None = None,
                      unit: str = "mot"):
    """Temperature (log slider), top-k and top-p on the next-token ``logits`` of a vocabulary ``vocab``.

    Left: the bars sorted by probability (grey = excluded), the entropy in bits, p(max) and the number of tokens
    kept. Right: continuations drawn with these settings: ``samples`` is a dict ``{(T, top_k, top_p): [...]}`` of
    precomputed texts or a cheap callable ``samples(T, top_k, top_p) -> list[str]``; without it, ``n_samples``
    next tokens are drawn from the filtered distribution (fixed ``seed``). Static: one row per value of ``vary``
    (``"T"``, ``"top_k"`` or ``"top_p"``; values in ``grid``). Reused in 17.19, 22.20, 28.5, B3, B4; the
    « score → sigmoïde » of 0B is ``decoding_explorer([score, 0.0], ["positif", "négatif"])`` (a two-class softmax).
    ``unit`` names one item of the vocabulary in the labels (« mot », or « caractère » for a character model;
    a masculine noun: « 3 caractère(s) retenu(s) »).
    """
    logits = np.asarray(logits, dtype=float).ravel()
    vocab = list(vocab)
    if len(vocab) != logits.size:
        raise ValueError(f"expected one word per logit, got {len(vocab)} words and {logits.size} logits")
    if vary not in ("T", "top_k", "top_p"):
        raise ValueError(f"vary must be 'T', 'top_k' or 'top_p', got {vary!r}")
    V = logits.size
    defaults = {"T": T, "top_k": top_k, "top_p": top_p}
    grids = {"T": [0.2, 0.7, 1.0, 3.0], "top_k": sorted({1, 2, min(5, V), V}), "top_p": [0.3, 0.6, 0.9, 1.0]}
    if isinstance(samples, dict):                       # the sliders only take the precomputed settings
        keys = list(samples)
        for j, name in enumerate(("T", "top_k", "top_p")):
            seen = sorted({k[j] for k in keys}, key=lambda v: (v is None, v if v is not None else 0))
            if seen:
                grids[name] = seen
    values = list((grid or {}).get(vary) or grids[vary])
    if title is None:
        title = "Décodage : la température aplatit, top-k et top-p coupent la queue"

    def row(axes, **setting):
        s = {**defaults, **setting}
        _draw_decoding(axes, logits, vocab, s["T"], s["top_k"], s["top_p"], samples, n_samples, seed, max_bars, unit)

    label = {"T": "T", "top_k": "top-k", "top_p": "top-p"}[vary]
    if _static_now(static):
        fixed = ", ".join(f"{ {'T': 'T', 'top_k': 'top-k', 'top_p': 'top-p'}[k] } = {_frn(v, 2)}"
                          for k, v in defaults.items() if k != vary and not (k == "top_k" and v is None)
                          and not (k == "top_p" and v == 1.0))
        return _rows_figure(row, [{vary: v} for v in values], [f"{label} = {_frn(v, 2)}" for v in values], 2,
                            panel=(3.9, 2.6), title=title + (f"  ({fixed})" if fixed else ""),
                            width_ratios=[1.5, 1])
    W = _ipywidgets()
    plt = _plt()
    if isinstance(samples, dict):
        controls = {name: W.SelectionSlider(options=[(_frn(v, 2), v) for v in grids[name]],
                                            value=grids[name][0] if defaults[name] not in grids[name]
                                            else defaults[name], description=lbl, continuous_update=False)
                    for name, lbl in (("T", "T"), ("top_k", "top-k"), ("top_p", "top-p"))}
    else:
        controls = {"T": W.FloatLogSlider(value=float(T), base=10, min=-1.3, max=1.0, step=0.05, description="T",
                                          continuous_update=False, readout_format=".2f"),
                    "top_k": W.IntSlider(value=V if top_k is None else int(top_k), min=1, max=V,
                                         description="top-k", continuous_update=False),
                    "top_p": W.FloatSlider(value=float(top_p), min=0.05, max=1.0, step=0.05, description="top-p",
                                           continuous_update=False)}

    def make_figure(v):
        fig, axes = plt.subplots(1, 2, figsize=(8.4, 3.4), gridspec_kw={"width_ratios": [1.5, 1]},
                                 layout="constrained")
        _draw_decoding(axes, logits, vocab, v["T"], v["top_k"], v["top_p"], samples, n_samples, seed, max_bars, unit)
        return fig

    return _interactive(make_figure, controls, title=title)


# ------------------------------------------------------------------------------------------ threshold_explorer
def _ndtr(x):
    from scipy.special import ndtr

    return ndtr(x)


class _ScoreModel:
    """TPR(t), FPR(t) and the score densities: two Gaussians (negatives N(0, 1), positives N(d, 1)) or the
    empirical scores of a model (``scores``, ``labels``)."""

    def __init__(self, separation: float, scores=None, labels=None):
        self.d = float(separation)
        self.empirical = scores is not None
        if self.empirical:
            s = np.asarray(scores, dtype=float).ravel()
            y = np.asarray(labels).ravel().astype(int)
            if s.size != y.size or s.size == 0:
                raise ValueError("scores and labels must have the same, non-zero length")
            if set(np.unique(y).tolist()) - {0, 1}:
                raise ValueError("labels must be 0 or 1")
            self.pos, self.neg = np.sort(s[y == 1]), np.sort(s[y == 0])
            lo, hi = s.min(), s.max()
            pad = 0.05 * (hi - lo or 1.0)
            self.t_lo, self.t_hi = lo - pad, hi + pad
        else:
            self.t_lo, self.t_hi = -3.5, self.d + 3.5

    def tpr(self, t):
        t = np.asarray(t, dtype=float)
        if self.empirical:
            return 1 - np.searchsorted(self.pos, t, side="left") / self.pos.size
        return 1 - _ndtr(t - self.d)

    def fpr(self, t):
        t = np.asarray(t, dtype=float)
        if self.empirical:
            return 1 - np.searchsorted(self.neg, t, side="left") / self.neg.size
        return 1 - _ndtr(t)

    def best_threshold(self, prevalence: float, cost_fp: float, cost_fn: float) -> float:
        """t* that minimises the expected cost c_FP·FP + c_FN·FN (closed form for the Gaussians)."""
        if not self.empirical:
            odds = math.log(cost_fp / cost_fn) - math.log(prevalence / (1 - prevalence))
            return (odds + self.d ** 2 / 2) / self.d
        ts = np.unique(np.concatenate([self.pos, self.neg]))
        ts = np.concatenate([[self.t_lo], ts, [self.t_hi]])
        cost = cost_fp * (1 - prevalence) * self.fpr(ts) + cost_fn * prevalence * (1 - self.tpr(ts))
        return float(ts[int(np.argmin(cost))])


def confusion_rates(tpr: float, fpr: float, prevalence: float) -> dict:
    """TP, FP, FN, TN as shares of the population, with precision, recall and F1."""
    tp, fn = prevalence * tpr, prevalence * (1 - tpr)
    fp, tn = (1 - prevalence) * fpr, (1 - prevalence) * (1 - fpr)
    precision = tp / (tp + fp) if tp + fp > 0 else float("nan")
    f1 = 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn > 0 else float("nan")
    return {"tp": tp, "fp": fp, "fn": fn, "tn": tn, "precision": precision, "recall": tpr, "f1": f1}


def _draw_threshold(axes, model: _ScoreModel, t: float, prevalence: float, cost_fp: float, cost_fn: float) -> None:
    P = _palette()
    blue, orange, aqua, yellow = P.CATEGORICAL[:4]
    grey = "#b8b7b3"
    ax_d, ax_m, ax_roc, ax_pr = axes
    tpr, fpr = float(model.tpr(t)), float(model.fpr(t))
    rates = confusion_rates(tpr, fpr, prevalence)
    t_star = model.best_threshold(prevalence, cost_fp, cost_fn)
    xs = np.linspace(model.t_lo, model.t_hi, 300)
    # (1) the two score densities, weighted by the class shares, and the four areas
    if model.empirical:
        bins = np.linspace(model.t_lo, model.t_hi, 31)
        neg_d, _ = np.histogram(model.neg, bins=bins, density=True)
        pos_d, _ = np.histogram(model.pos, bins=bins, density=True)
        centres = 0.5 * (bins[1:] + bins[:-1])
        xs, neg_d, pos_d = centres, neg_d * (1 - prevalence), pos_d * prevalence
    else:
        neg_d = (1 - prevalence) * np.exp(-0.5 * xs ** 2) / math.sqrt(2 * math.pi)
        pos_d = prevalence * np.exp(-0.5 * (xs - model.d) ** 2) / math.sqrt(2 * math.pi)
    right = xs >= t
    ax_d.fill_between(xs, 0, neg_d, where=~right, color=grey, alpha=0.6, step="mid" if model.empirical else None)
    ax_d.fill_between(xs, 0, neg_d, where=right, color=orange, alpha=0.75, step="mid" if model.empirical else None)
    ax_d.fill_between(xs, 0, pos_d, where=~right, color=yellow, alpha=0.75, step="mid" if model.empirical else None)
    ax_d.fill_between(xs, 0, pos_d, where=right, color=blue, alpha=0.75, step="mid" if model.empirical else None)
    ax_d.plot(xs, neg_d, color=P.TEXT_MUTED, lw=1)
    ax_d.plot(xs, pos_d, color=blue, lw=1)
    top = 1.15 * max(float(neg_d.max()), float(pos_d.max()), 1e-9)
    ax_d.axvline(t, color=P.TEXT, lw=1.8)
    ax_d.axvline(t_star, color=P.TEXT_MUTED, lw=1.2, ls=":")
    ax_d.text(t, top * 0.98, f" t = {_frn(t, 2)}", va="top", fontsize=9)
    ax_d.text(t_star, top * 0.02, f"t* = {_frn(t_star, 2)}", va="bottom", ha="center", fontsize=8, color=P.TEXT_MUTED,
              bbox=dict(facecolor="white", edgecolor="none", alpha=0.7, pad=1))
    ax_d.set_ylim(0, top)
    ax_d.set_xlim(model.t_lo, model.t_hi)
    ax_d.set_xlabel("score")
    ax_d.set_yticks([])
    ax_d.set_title(f"négatifs {_pct(1 - prevalence)} · positifs {_pct(prevalence)}", fontsize=9.5,
                   fontweight="normal")
    for name, colour, x_frac in (("TN", P.TEXT_MUTED, 0.03), ("FP", orange, 0.14), ("FN", yellow, 0.25),
                                 ("TP", blue, 0.36)):                         # the key of the four areas
        ax_d.text(x_frac, 0.9, name, transform=ax_d.transAxes, color=colour, fontsize=8.5, fontweight="bold")
    # (2) the confusion matrix (shares of the population) and the scores
    cells = np.array([[rates["tp"], rates["fn"]], [rates["fp"], rates["tn"]]])
    ax_m.imshow(cells, cmap=P.sequential_cmap(), vmin=0, vmax=1)
    for (i, j), name in zip([(0, 0), (0, 1), (1, 0), (1, 1)], ("TP", "FN", "FP", "TN")):
        ax_m.text(j, i, f"{name}\n{_pct(cells[i, j], 1)}", ha="center", va="center", fontsize=9,
                  color="white" if cells[i, j] > 0.5 else P.TEXT)
    ax_m.set_xticks([0, 1], ["prédit +", "prédit −"], fontsize=8.5)
    ax_m.set_yticks([0, 1], ["vrai +", "vrai −"], fontsize=8.5)
    ax_m.grid(False)
    cost = cost_fp * rates["fp"] + cost_fn * rates["fn"]
    ax_m.set_title(f"precision {_pct(rates['precision'])} · recall {_pct(rates['recall'])} · F1 {_pct(rates['f1'])}",
                   fontsize=9, fontweight="normal")
    ax_m.set_xlabel(f"coût moyen = {_frn(cost_fp, 1)}·FP + {_frn(cost_fn, 1)}·FN = {_frn(cost, 3)}", fontsize=8.5)
    # (3) ROC and (4) PR with the current point and t*
    ts = np.linspace(model.t_lo, model.t_hi, 400)
    tprs, fprs = model.tpr(ts), model.fpr(ts)
    ax_roc.plot(fprs, tprs, color=blue)
    ax_roc.plot([0, 1], [0, 1], ":", color=P.TEXT_MUTED, lw=1)
    ax_roc.plot([fpr], [tpr], "o", color=orange, ms=9)
    ax_roc.plot([model.fpr(t_star)], [model.tpr(t_star)], "*", color=P.TEXT_MUTED, ms=9)
    ax_roc.set_xlim(-0.02, 1.02)
    ax_roc.set_ylim(-0.02, 1.02)
    ax_roc.set_xlabel("FPR (faux positifs / négatifs)")
    ax_roc.set_ylabel("TPR = recall")
    ax_roc.set_title("ROC : le point glisse sur la courbe", fontsize=9.5, fontweight="normal")
    with np.errstate(invalid="ignore", divide="ignore"):
        tp_all, fp_all = prevalence * tprs, (1 - prevalence) * fprs
        prec = np.where(tp_all + fp_all > 0, tp_all / (tp_all + fp_all), np.nan)
    ax_pr.plot(tprs, prec, color=blue)
    ax_pr.axhline(prevalence, ls=":", color=P.TEXT_MUTED, lw=1)
    if not math.isnan(rates["precision"]):
        ax_pr.plot([tpr], [rates["precision"]], "o", color=orange, ms=9)
    star = confusion_rates(float(model.tpr(t_star)), float(model.fpr(t_star)), prevalence)
    if not math.isnan(star["precision"]):
        ax_pr.plot([star["recall"]], [star["precision"]], "*", color=P.TEXT_MUTED, ms=9)
    ax_pr.set_xlim(-0.02, 1.02)
    ax_pr.set_ylim(-0.02, 1.02)
    ax_pr.set_xlabel("recall")
    ax_pr.set_ylabel("precision")
    ax_pr.set_title("PR : pointillés = part des positifs", fontsize=9.5, fontweight="normal")


def threshold_explorer(*, t: float = 1.0, prevalence: float = 0.1, separation: float = 2.0, cost_fp: float = 1.0,
                       cost_fn: float = 1.0, scores=None, labels=None, vary: str = "t", grid: dict | None = None,
                       static: bool | None = None, title: str | None = None):
    """A decision threshold on two score densities: TP/FP/FN/TN areas, the 2×2 matrix, precision / recall / F1,
    the current point on the ROC and PR curves, the mean cost and the mark t* (the threshold of least cost).

    Scores: negatives N(0, 1) and positives N(``separation``, 1) by default, or a model's ``scores`` with their
    ``labels`` (0/1). Sliders: t, prevalence, C_FP, C_FN (and the separation for the Gaussians). Static: one row per
    value of ``vary`` (``"t"``, ``"prevalence"``, ``"cost_fn"``, ``"cost_fp"``, ``"separation"``). Reused in
    ch. 3, 7, 15 and B6 (one row per group: call it once per group).
    """
    if not 0 < prevalence < 1:
        raise ValueError(f"prevalence must lie in (0, 1), got {prevalence}")
    if cost_fp <= 0 or cost_fn <= 0:
        raise ValueError("the costs must be positive")
    names = ("t", "prevalence", "cost_fp", "cost_fn", "separation")
    if vary not in names:
        raise ValueError(f"vary must be one of {names}, got {vary!r}")
    empirical = scores is not None
    if empirical and vary == "separation":
        raise ValueError("vary='separation' has no meaning with empirical scores")
    defaults = {"t": t, "prevalence": prevalence, "cost_fp": cost_fp, "cost_fn": cost_fn, "separation": separation}
    models = {}

    def model_for(sep):
        key = round(float(sep), 6)
        if key not in models:
            models[key] = _ScoreModel(sep, scores, labels)
        return models[key]

    base = model_for(separation)
    span = base.t_hi - base.t_lo
    grids = {"t": [_nice(base.t_lo + f * span) for f in (0.35, 0.5, 0.65)] if empirical else [-0.5, 1.0, 2.5],
             "prevalence": [0.5, 0.1, 0.01], "cost_fn": [1.0, 5.0, 20.0], "cost_fp": [1.0, 5.0, 20.0],
             "separation": [1.0, 2.0, 3.5]}
    values = list((grid or {}).get(vary) or grids[vary])
    labels_fr = {"t": "seuil t", "prevalence": "prévalence", "cost_fn": "C_FN", "cost_fp": "C_FP",
                 "separation": "séparation"}
    if title is None:
        title = "Seuil, matrice, precision / recall, ROC et PR : une seule chose vue sous cinq angles"

    def row(axes, **setting):
        s = {**defaults, **setting}
        _draw_threshold(axes, model_for(s["separation"]), s["t"], s["prevalence"], s["cost_fp"], s["cost_fn"])

    def label_of(v):
        return f"{labels_fr[vary]} = {_pct(v) if vary == 'prevalence' else _frn(v, 2)}"

    if _static_now(static):
        return _rows_figure(row, [{vary: v} for v in values], [label_of(v) for v in values], 4,
                            panel=(3.1, 2.9), title=title, width_ratios=[1.3, 1, 1, 1])
    W = _ipywidgets()
    plt = _plt()
    controls = {"t": W.FloatSlider(value=float(t), min=base.t_lo, max=base.t_hi, step=span / 200, description="t",
                                   continuous_update=False, readout_format=".2f"),
                "prevalence": W.FloatLogSlider(value=float(prevalence), base=10, min=-2.3, max=math.log10(0.5),
                                               step=0.05, description="prévalence", continuous_update=False,
                                               readout_format=".3f"),
                "cost_fp": W.FloatLogSlider(value=float(cost_fp), base=10, min=-1, max=2, step=0.1,
                                            description="C_FP", continuous_update=False, readout_format=".2g"),
                "cost_fn": W.FloatLogSlider(value=float(cost_fn), base=10, min=-1, max=2, step=0.1,
                                            description="C_FN", continuous_update=False, readout_format=".2g")}
    if not empirical:
        controls["separation"] = W.FloatSlider(value=float(separation), min=0.5, max=4.0, step=0.25,
                                               description="séparation", continuous_update=False)

    def make_figure(v):
        fig, axes = plt.subplots(1, 4, figsize=(12.4, 3.1), gridspec_kw={"width_ratios": [1.3, 1, 1, 1]},
                                 layout="constrained")
        row(axes, **v)
        return fig

    return _interactive(make_figure, controls, title=title)


# ----------------------------------------------------------------------------------------------- fit_explorer
def _short(name: str) -> str:
    return name.rsplit("__", 1)[-1]


def fit_explorer(estimator, X, y, *, X_val=None, y_val=None, resample: Callable | None = None, vary: str | None = None,
                 grid: dict | None = None, curve_points: int = 12, static: bool | None = None,
                 title: str | None = None, **spec):
    """A scikit-learn ``estimator`` (cloned at each setting) with one or two hyper-parameters: the fitted curve
    (one feature, regression) or the decision regions (two features, classification), the train and validation
    errors (MSE, or error rate) and their curve over the values of ``vary``; a « nouveau tirage » box when
    ``resample(seed) -> (X, y)`` gives a fresh training set (variance seen).

    ``spec``: the parameter ranges as in :func:`explore` (``poly__degree=(1, 15)``, ``alpha=(1e-6, 100.0)``,
    ``n_neighbors=(1, 101, 2)``, ``C=(0.01, 1000.0)``); the starting values are the estimator's. Without
    ``X_val``, a fixed 70 / 30 split of ``X, y``. Static: four fits over ``vary`` on the first row; the error
    curve and three new draws (when ``resample`` is given) on the second. Reused in ch. 9 and 13.
    """
    from sklearn.base import clone, is_classifier
    from sklearn.model_selection import train_test_split

    if not spec or len(spec) > 2:
        raise ValueError(f"fit_explorer takes one or two parameter specifications, got {list(spec)}")
    current = estimator.get_params()
    for name in spec:
        if name not in current:
            raise KeyError(f"{name!r} is not a parameter of {type(estimator).__name__}: {sorted(current)[:12]}…")
    params = {name: _Param(name, s, current[name] if current[name] is not None else inspect.Parameter.empty)
              for name, s in spec.items()}
    vary = vary or next(iter(params))
    if vary not in params:
        raise KeyError(f"vary={vary!r} is not one of {list(params)}")
    X, y = np.asarray(X, dtype=float), np.asarray(y)
    if X.ndim == 1:
        X = X[:, None]
    classification = is_classifier(estimator)
    if classification and X.shape[1] != 2:
        raise ValueError(f"a classifier needs two features to draw its regions, got {X.shape[1]}")
    if not classification and X.shape[1] != 1:
        raise ValueError(f"a regressor needs one feature to draw its curve, got {X.shape[1]}")
    if X_val is None:
        X_tr, X_va, y_tr, y_va = train_test_split(X, y, test_size=0.3, random_state=0)
    else:
        X_tr, y_tr = X, y
        X_va, y_va = np.asarray(X_val, dtype=float), np.asarray(y_val)
        if X_va.ndim == 1:
            X_va = X_va[:, None]
    P = _palette()
    blue, orange, aqua = P.CATEGORICAL[:3]
    err_name = "taux d'erreur" if classification else "MSE"

    def error(model, Xs, ys):
        pred = model.predict(Xs)
        return float(np.mean(pred != ys)) if classification else float(np.mean((pred - ys) ** 2))

    def fit(setting, Xs, ys):
        model = clone(estimator).set_params(**setting)
        model.fit(Xs, ys)
        return model

    x_lo, x_hi = X.min(axis=0), X.max(axis=0)
    pad = 0.08 * (x_hi - x_lo + 1e-12)
    if classification:
        gx, gy = np.meshgrid(np.linspace(x_lo[0] - pad[0], x_hi[0] + pad[0], 70),
                             np.linspace(x_lo[1] - pad[1], x_hi[1] + pad[1], 70))
        grid_pts = np.c_[gx.ravel(), gy.ravel()]
        classes = np.unique(y)
    else:
        xs = np.linspace(x_lo[0] - pad[0], x_hi[0] + pad[0], 200)[:, None]
        y_all = np.concatenate([np.asarray(y_tr, float), np.asarray(y_va, float)])
        y_pad = 0.25 * (y_all.max() - y_all.min() + 1e-12)
        y_lim = (y_all.min() - y_pad, y_all.max() + y_pad)

    curve_values = list((grid or {}).get(vary) or params[vary].grid(curve_points))
    show_values = list((grid or {}).get(vary) or params[vary].grid(GRID_VALUES))
    starting = {name: p.default for name, p in params.items()}
    for v in show_values + [starting[vary]]:
        if v not in curve_values:
            curve_values.append(v)
    curve_values = sorted(curve_values)
    curve_cache: dict = {}

    def error_curve(fixed: dict, Xs, ys, key):
        if key not in curve_cache:
            rows = []
            for v in curve_values:
                model = fit({**fixed, vary: v}, Xs, ys)
                rows.append((error(model, Xs, ys), error(model, X_va, y_va)))
            curve_cache[key] = np.array(rows)
        return curve_cache[key]

    def draw_fit(ax, setting, Xs, ys, caption=None):
        model = fit(setting, Xs, ys)
        e_tr, e_va = error(model, Xs, ys), error(model, X_va, y_va)
        if classification:
            z = model.predict(grid_pts).reshape(gx.shape)
            z = np.searchsorted(classes, z)
            ax.contourf(gx, gy, z, levels=np.arange(len(classes) + 1) - 0.5, colors=P.class_colors(len(classes)),
                        alpha=0.25)
            ax.contour(gx, gy, z, levels=np.arange(len(classes)) + 0.5, colors=[P.TEXT_MUTED], linewidths=1)
            for c, colour, marker in zip(classes, P.class_colors(len(classes)), "osD^v<>"):
                ax.scatter(*Xs[ys == c].T, c=colour, marker=marker, s=16, edgecolor="white", linewidth=0.4)
            ax.set_xlim(gx.min(), gx.max())
            ax.set_ylim(gy.min(), gy.max())
            ax.set_xticks([])
            ax.set_yticks([])
        else:
            ax.scatter(Xs[:, 0], ys, s=16, color=blue, label="train", zorder=3)
            ax.scatter(X_va[:, 0], y_va, s=16, color=aqua, marker="s", label="validation", zorder=3)
            ax.plot(xs[:, 0], model.predict(xs), color=orange)
            ax.set_xlim(xs.min(), xs.max())
            ax.set_ylim(*y_lim)
            ax.set_xticks([])
        head = caption or ", ".join(f"{_short(k)} = {_frn(v, 3)}" for k, v in setting.items())
        ax.set_title(f"{head}\n{err_name} train {_frn(e_tr, 3)} · val {_frn(e_va, 3)}", fontsize=9.5,
                     fontweight="normal")
        return e_tr, e_va

    def draw_curve(ax, setting, Xs, ys, key):
        errs = error_curve({k: v for k, v in setting.items() if k != vary}, Xs, ys, key)
        ax.plot(curve_values, errs[:, 0], "o-", color=blue, ms=4, label=f"{err_name} train")
        ax.plot(curve_values, errs[:, 1], "s-", color=aqua, ms=4, label=f"{err_name} validation")
        i = curve_values.index(setting[vary]) if setting[vary] in curve_values else None
        if i is not None:
            ax.plot([curve_values[i]], [errs[i, 1]], "o", color=orange, ms=11, zorder=4)
            ax.plot([curve_values[i]], [errs[i, 0]], "o", color=orange, ms=11, zorder=4, mfc="none")
        if params[vary].log:
            ax.set_xscale("log")
        ax.set_ylim(0, 1.15 * float(np.nanmax(errs)) or 1.0)
        ax.set_xlabel(_short(vary))
        ax.set_ylabel(err_name)
        ax.legend(loc="best", fontsize=8)
        ax.set_title("le U de la validation", fontsize=9.5, fontweight="normal")

    final = estimator.steps[-1][1] if hasattr(estimator, "steps") else estimator
    if title is None:
        title = (f"{type(final).__name__} : {_short(vary)} règle la capacité ; "
                 f"regarde le {err_name} de validation, pas celui d'entraînement")

    if _static_now(static):
        plt = _plt()
        n = len(show_values)
        fig, axes = plt.subplots(2, n, figsize=(ROW_PANEL[0] * n, 2 * ROW_PANEL[1] + 0.9), squeeze=False,
                                 layout="constrained")
        for ax, v in zip(axes[0], show_values):
            draw_fit(ax, {**starting, vary: v}, X_tr, y_tr)
        draw_curve(axes[1][0], starting, X_tr, y_tr, key="base")
        for j, ax in enumerate(axes[1][1:], start=1):
            if resample is not None and j <= 3:
                Xn, yn = resample(j)
                Xn = np.asarray(Xn, dtype=float)
                Xn = Xn[:, None] if Xn.ndim == 1 else Xn
                draw_fit(ax, starting, Xn, np.asarray(yn),
                         caption=f"nouveau tirage n° {j} ({_short(vary)} = {_frn(starting[vary], 3)})")
            else:
                ax.remove()
        fig.suptitle(title, fontweight="bold")
        return fig

    W = _ipywidgets()
    plt = _plt()
    controls = {name: p.control() for name, p in params.items()}
    for name, c in controls.items():
        c.description = _short(name)
    state = {"draw": 0}
    if resample is not None:
        controls["_new"] = W.Checkbox(value=False, description="nouveau tirage", indent=False)

    def make_figure(v):
        setting = {name: v[name] for name in params}
        if resample is not None and v.get("_new"):
            state["draw"] += 1
            Xs, ys = resample(state["draw"])
            Xs = np.asarray(Xs, dtype=float)
            Xs = Xs[:, None] if Xs.ndim == 1 else Xs
            ys = np.asarray(ys)
            key = ("draw", state["draw"], tuple(sorted((k, v) for k, v in setting.items() if k != vary)))
            caption = f"tirage n° {state['draw']} : " + ", ".join(f"{_short(k)} = {_frn(x, 3)}"
                                                                 for k, x in setting.items())

        else:
            Xs, ys, key, caption = X_tr, y_tr, ("base", tuple(sorted((k, x) for k, x in setting.items()
                                                                     if k != vary))), None
        fig, (ax_fit, ax_curve) = plt.subplots(1, 2, figsize=(8.8, 3.6), layout="constrained")
        draw_fit(ax_fit, setting, Xs, ys, caption=caption)
        draw_curve(ax_curve, setting, Xs, ys, key)
        return fig

    return _interactive(make_figure, controls, title=title)


# ---------------------------------------------------------------------------------------- histogram_by_layer
_ACTIVATIONS = {
    "none": (lambda z: z, lambda z, h: np.ones_like(z), (-3.0, 3.0)),
    "tanh": (np.tanh, lambda z, h: 1 - h ** 2, (-1.0, 1.0)),
    "sigmoid": (lambda z: 1 / (1 + np.exp(-z)), lambda z, h: h * (1 - h), (0.0, 1.0)),
    "relu": (lambda z: np.maximum(z, 0), lambda z, h: (z > 0).astype(float), (0.0, 3.0)),
}


def layer_statistics(gain: float, activation: str = "tanh", *, n_layers: int = 20, width: int = 256,
                     n_samples: int = 512, seed: int = 0, slope_threshold: float = 0.05) -> dict:
    """Forward ``n_samples`` standard-normal inputs through ``n_layers`` dense layers of ``width`` units whose
    weights have variance ``gain / n_in`` (so that n_in·Var(w) = gain), then ``activation``.

    Returns ``{"activations": [h_1, …, h_L] (1-D samples), "std": standard deviation per layer,
    "saturated": share of units whose slope f′(z) < slope_threshold per layer, "theory": the std predicted by
    the product of the factors (√g per layer, √(g/2) for ReLU)}``. Deterministic for a given ``seed``.
    """
    if activation not in _ACTIVATIONS:
        raise ValueError(f"activation must be one of {list(_ACTIVATIONS)}, got {activation!r}")
    if gain <= 0:
        raise ValueError(f"the gain must be positive, got {gain}")
    act, slope, _ = _ACTIVATIONS[activation]
    rng = np.random.default_rng(seed)
    h = rng.standard_normal((n_samples, width))
    acts, stds, saturated = [], [], []
    for _ in range(n_layers):
        w = rng.standard_normal((width, width)) * math.sqrt(gain / width)
        z = h @ w
        h = act(z)
        acts.append(h[:, :8].ravel().copy())              # a sample of units for the histograms
        stds.append(float(h.std()))
        saturated.append(float((slope(z, h) < slope_threshold).mean()))
    factor = math.sqrt(gain / 2) if activation == "relu" else math.sqrt(gain)
    theory = [factor ** (layer + 1) for layer in range(n_layers)]
    return {"activations": acts, "std": np.array(stds), "saturated": np.array(saturated), "theory": np.array(theory)}


def _draw_hist_strip(strip_axes, stats: dict, activation: str, gain: float) -> None:
    P = _palette()
    lo, hi = _ACTIVATIONS[activation][2]
    bins = np.linspace(lo, hi, 25)
    for layer, (ax, h) in enumerate(zip(strip_axes, stats["activations"])):
        kept = h[(h >= lo) & (h <= hi)]                      # fixed range: what leaves it is gone
        if activation == "relu":                             # the exact zeros would flatten every other bar (VL V5)
            kept = kept[kept > 0]
        ax.hist(kept, bins=bins, color=P.CATEGORICAL[0])
        ax.set_xlim(lo, hi)
        ax.set_xticks([])
        ax.set_yticks([])
        ax.grid(False)
        ax.set_title(f"{layer + 1}", fontsize=7.5, fontweight="normal", pad=2)
        for side in ("top", "right", "left"):
            ax.spines[side].set_visible(False)
    label = f"g = {_frn(gain, 2)}" + ("\n(sans les 0)" if activation == "relu" else "")
    strip_axes[0].set_ylabel(label, rotation=0, ha="right", va="center", fontsize=10, fontweight="bold")


def _draw_std_curves(ax, runs: list, activation: str) -> None:
    P = _palette()
    for (gain, stats), colour in zip(runs, P.CATEGORICAL):
        layers = np.arange(1, len(stats["std"]) + 1)
        ax.plot(layers, np.maximum(stats["std"], 1e-12), "o-", color=colour, ms=4, label=f"g = {_frn(gain, 2)}")
        ax.plot(layers, stats["theory"], ":", color=colour, lw=1)
    ax.set_yscale("log")
    ax.set_ylim(1e-4, 1e4)
    ax.set_xticks([1, 5, 10, 15, 20][:1 + len(stats["std"]) // 5] if len(stats["std"]) >= 5 else layers)
    ax.set_xlabel("couche")
    ax.set_ylabel("écart-type (log)")
    ax.legend(loc="upper left", fontsize=8, ncol=2)
    ax.set_title(f"{activation} : × le même facteur à chaque couche (pointillé : √g, ou √(g/2) pour ReLU)",
                 fontsize=9.5, fontweight="normal")


def _draw_saturation(ax, runs: list, activation: str) -> None:
    P = _palette()
    for (gain, stats), colour in zip(runs, P.CATEGORICAL):
        layers = np.arange(1, len(stats["saturated"]) + 1)
        ax.plot(layers, 100 * stats["saturated"], "o-", color=colour, ms=4, label=f"g = {_frn(gain, 2)}")
    ax.set_ylim(0, 100)
    ax.set_xticks([1, 5, 10, 15, 20][:1 + len(stats["saturated"]) // 5] if len(stats["saturated"]) >= 5 else layers)
    ax.set_xlabel("couche")
    ax.set_ylabel("pentes < 0,05 (%)")
    ax.set_title("part des unités dont la pente f′(z) < 0,05", fontsize=9.5, fontweight="normal")


def histogram_by_layer(*, gain: float = 1.0, activation: str = "tanh", n_layers: int = 20, width: int = 256,
                       n_samples: int = 512, grid: Sequence[float] | None = None, seed: int = 0,
                       static: bool | None = None, title: str | None = None):
    """Twenty mini-histograms of the activations, one per layer, for a gain g = n_in·Var(w) and an activation
    (``"none"``, ``"tanh"``, ``"sigmoid"``, ``"relu"``); below, the standard deviation per layer on a log scale
    (dotted: the predicted factor per layer) and the share of units whose slope f′(z) < 0,05.

    Interactive: slider g (0,25 → 4, log) and a menu of activations. Static: one strip per gain of ``grid``
    (default 0,5, 1, 2, 4) and the two summary panels. Reused in ch. 16 and 17.
    """
    if activation not in _ACTIVATIONS:
        raise ValueError(f"activation must be one of {list(_ACTIVATIONS)}, got {activation!r}")
    plt = _plt()
    gains = list(grid) if grid is not None else [0.5, 1.0, 2.0, 4.0]
    if title is None:
        title = "Même initialisation, un seul nombre change : le réseau s'éteint, tient ou sature"

    def figure(gains_shown, act):
        runs = [(g, layer_statistics(g, act, n_layers=n_layers, width=width, n_samples=n_samples, seed=seed))
                for g in gains_shown]
        n = len(runs)
        fig = plt.figure(figsize=(max(10.0, 0.5 * n_layers), 1.1 * n + 3.0), layout="constrained")
        outer = fig.add_gridspec(n + 1, 1, height_ratios=[1.0] * n + [2.6])
        for i, (g, stats) in enumerate(runs):
            strip = outer[i].subgridspec(1, n_layers, wspace=0.05).subplots()
            _draw_hist_strip(strip, stats, act, g)
        bottom = outer[n].subgridspec(1, 2, width_ratios=[1.4, 1]).subplots()
        _draw_std_curves(bottom[0], runs, act)
        _draw_saturation(bottom[1], runs, act)
        fig.suptitle(title, fontweight="bold")
        return fig

    if _static_now(static):
        return figure(gains, activation)
    W = _ipywidgets()
    controls = {"gain": W.FloatLogSlider(value=float(gain), base=2, min=-2, max=2, step=0.25, description="gain g",
                                         continuous_update=False, readout_format=".2f"),
                "activation": W.Dropdown(options=list(_ACTIVATIONS), value=activation, description="activation")}
    return _interactive(lambda v: figure([v["gain"]], v["activation"]), controls)


__all__ = ["STATIC", "is_interactive", "explore", "slider_plot", "compare", "stepper", "static_grid",
           "lr_explorer", "decoding_explorer", "threshold_explorer", "fit_explorer", "histogram_by_layer",
           "descent_path", "decode_distribution", "confusion_rates", "layer_statistics"]
