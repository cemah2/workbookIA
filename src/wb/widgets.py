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
        return f"{value:.3g}"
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
    for ax, params, label in zip(axes[0], settings, titles):
        if isinstance(params, dict):
            _call(fn, ax, params)
        else:
            _call(fn, ax, {}, tuple(params))
        ax.set_title(label, fontsize=10.5)
    if title:
        fig.suptitle(title, fontweight="bold")
    return fig


def static_grid(fn: Callable, *, vary: str | None = None, grid: dict | None = None, title: str | None = None,
                sharey: bool = False, **spec):
    """The static fallback of ``explore``: ``GRID_VALUES`` panels where one parameter varies. Returns the figure."""
    params = _params(fn, spec)
    vary = vary or next(iter(params))
    if vary not in params:
        raise KeyError(f"vary={vary!r} is not one of {list(params)}")
    values = list((grid or {}).get(vary) or params[vary].grid())
    fixed = {name: p.default for name, p in params.items() if name != vary}
    settings = [{**fixed, vary: v} for v in values]
    titles = [f"{vary} = {_fmt(v)}" for v in values]
    if fixed and title is None:
        title = ", ".join(f"{k} = {_fmt(v)}" for k, v in fixed.items())
    return _grid_figure(fn, settings, titles, title=title, sharey=sharey)


# ------------------------------------------------------------------------------------------------ explore
def explore(fn: Callable, *, vary: str | None = None, grid: dict | None = None, title: str | None = None,
            static: bool | None = None, sharey: bool = False, size=SINGLE, **spec):
    """Draw ``fn`` under sliders (one per parameter); static fallback: a grid where ``vary`` varies.

    Returns the widget box (interactive) or the matplotlib figure (static).
    """
    if static or (static is None and not is_interactive()):
        return static_grid(fn, vary=vary, grid=grid, title=title, sharey=sharey, **spec)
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


def slider_plot(fn: Callable, *, title: str | None = None, static: bool | None = None, size=SINGLE, **spec):
    """``explore`` with exactly one parameter; a list of values gives these exact values to the grid."""
    if len(spec) != 1:
        raise ValueError(f"slider_plot takes exactly one parameter, got {list(spec)}")
    (name, values), = spec.items()
    grid = {name: list(values)} if isinstance(values, (list, range)) else None
    return explore(fn, grid=grid, title=title, static=static, size=size, **spec)


# ------------------------------------------------------------------------------------------------ compare
def compare(fn: Callable, a: dict, b: dict, *, labels: Sequence[str] = ("A", "B"), title: str | None = None,
            static: bool | None = None, sharey: bool = True, **spec):
    """Two settings of ``fn`` side by side. With ``spec``, each side gets its own controls (interactive).

    Static: the two panels drawn with ``a`` and ``b``. Returns the widget box or the figure.
    """
    def caption(label, params):
        return f"{label} : " + ", ".join(f"{k} = {_fmt(v)}" for k, v in params.items())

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


__all__ = ["STATIC", "is_interactive", "explore", "slider_plot", "compare", "stepper", "static_grid"]
