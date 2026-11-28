"""The optimizer race of chapter 19 (V5, session 80, audit A4-03): one source for the GIF of the sheet
(``anim_ch19.py``) and the manipulation of the notebook (``build_ch19.py`` copies the code below the marker
« notebook » into a provided cell, so that the GIF and the widget draw the same race).

Four balls start from the same point of a 2-D landscape and take one step per frame: plain gradient descent
(SGD), momentum and Nesterov with the conventions of ``torch.optim.SGD``, and Adam with its bias correction
(``torch.optim.Adam``). Four landscapes: a narrow valley (curvatures 0.2 and 20), a saddle x² − y², the Rosenbrock
function and a plateau between a slope and a bounded valley. None of them uses the numbers of an exercise (the
notebook exercises use the negative Gaussian valley 1 − exp(−8 w²) and Rosenbrock from (−1.2 ; 1) with other
learning rates and 2 000 steps or more; the race takes 60 steps).
"""

# --- notebook ---
import numpy as np

RACE_COLORS = {"SGD": "#2a78d6", "momentum": "#eb6834", "Nesterov": "#1baf7a", "Adam": "#eda100"}
RACE_MARKERS = {"SGD": "o", "momentum": "s", "Nesterov": "^", "Adam": "D"}
RACE_STYLES = {"SGD": "-", "momentum": "--", "Nesterov": "-.", "Adam": ":"}
RACE_STEPS = 60


def _plateau_h(x):
    return 0.6 * (1 - np.tanh(3 * (x + 2))) + 0.5 * (1 - np.exp(-(x - 2) ** 2 / 0.5))


def _plateau_dh(x):
    return -1.8 / np.cosh(3 * (x + 2)) ** 2 + 2 * (x - 2) * np.exp(-(x - 2) ** 2 / 0.5)


# Each landscape: the loss, its gradient, the start, the box drawn, the contour levels and the default settings.
LANDSCAPES = {
    "vallée étroite": dict(
        loss=lambda x, y: 0.5 * (0.2 * x ** 2 + 20 * y ** 2), grad=lambda x, y: np.array([0.2 * x, 20 * y]),
        start=(-4.5, 1.0), box=(-5.0, 1.5, -1.5, 1.5), levels=[0.05, 0.2, 0.5, 1, 2, 4, 7, 11, 16],
        settings=dict(lr=0.095, lr_momentum=0.02, mu=0.9, lr_adam=0.3, beta1=0.9, beta2=0.999),
        note="courbures 0,2 et 20 : conditionnement 100", minimum=(0.0, 0.0)),
    "selle": dict(
        loss=lambda x, y: 0.5 * (x ** 2 - y ** 2), grad=lambda x, y: np.array([x, -y]),
        start=(-2.0, 0.05), box=(-2.5, 2.5, -2.5, 2.5), levels=np.linspace(-3, 3, 13),
        settings=dict(lr=0.1, lr_momentum=0.03, mu=0.9, lr_adam=0.1, beta1=0.9, beta2=0.999),
        note="x² − y² : on part presque sur la crête"),
    "Rosenbrock": dict(
        loss=lambda x, y: (1 - x) ** 2 + 100 * (y - x ** 2) ** 2,
        grad=lambda x, y: np.array([-2 * (1 - x) - 400 * x * (y - x ** 2), 200 * (y - x ** 2)]),
        start=(-1.2, 1.0), box=(-1.6, 1.6, -0.6, 1.8), levels=np.logspace(-1, 3, 13),
        settings=dict(lr=0.001, lr_momentum=0.001, mu=0.9, lr_adam=0.1, beta1=0.9, beta2=0.999),
        note="minimum en (1 ; 1), au fond d'une vallée courbe", minimum=(1.0, 1.0)),
    "plateau": dict(
        loss=lambda x, y: _plateau_h(x) + 0.5 * y ** 2, grad=lambda x, y: np.array([_plateau_dh(x), y]),
        start=(-2.8, 0.6), box=(-3.2, 3.2, -1.0, 1.0), levels=[0.02, 0.1, 0.25, 0.4, 0.5, 0.55, 0.7, 0.9, 1.2],
        settings=dict(lr=0.3, lr_momentum=0.1, mu=0.9, lr_adam=0.1, beta1=0.9, beta2=0.999),
        note="une pente, un plateau, puis une vallée en x = 2", minimum=(2.0, 0.0)),
}


def race(landscape, lr, lr_momentum, mu, lr_adam, beta1, beta2, steps=RACE_STEPS):
    """The four runs: for each optimizer, the positions (steps + 1, 2), the losses (steps + 1,) and its buffers
    (steps + 1, 2): the norm of the velocity b for momentum and Nesterov, the norms of m̂ and √v̂ for Adam."""
    spec = LANDSCAPES[landscape]
    out = {}
    for name in RACE_COLORS:
        w = np.array(spec["start"], dtype=float)
        b, m, v = None, np.zeros(2), np.zeros(2)
        path, gauges = [w.copy()], [(0.0, 0.0)]
        with np.errstate(all="ignore"):
            for t in range(1, steps + 1):
                g = spec["grad"](*w) if np.all(np.isfinite(w)) else np.full(2, np.nan)
                if name == "SGD":
                    w = w - lr * g
                    gauges.append((0.0, 0.0))
                elif name in ("momentum", "Nesterov"):
                    b = g.copy() if b is None else mu * b + g          # b1 = g1, then b = mu b + g (torch.optim)
                    w = w - lr_momentum * (b if name == "momentum" else g + mu * b)
                    gauges.append((float(np.linalg.norm(b)), 0.0))
                else:
                    m = beta1 * m + (1 - beta1) * g
                    v = beta2 * v + (1 - beta2) * g ** 2
                    m_hat, v_hat = m / (1 - beta1 ** t), v / (1 - beta2 ** t)
                    w = w - lr_adam * m_hat / (np.sqrt(v_hat) + 1e-8)
                    gauges.append((float(np.linalg.norm(m_hat)), float(np.linalg.norm(np.sqrt(v_hat)))))
                path.append(w.copy())
            path = np.array(path)
            loss = np.array([spec["loss"](*p) for p in path])
        out[name] = dict(path=path, loss=loss, gauges=np.array(gauges))
    return out


def _fr(value, digits=3):
    """A number the French way: 0,095 ; 1e-3 → 0,001."""
    text = f"{value:.{digits}g}"
    return text.replace(".", ",").replace("-", "−")


def draw_race(axes, runs, landscape, step, settings, title=True):
    """Draw the race after `step` steps on (ax_map, ax_loss, ax_gauges): the trails, the losses, the buffers."""
    ax_map, ax_loss, ax_gauge = axes
    spec = LANDSCAPES[landscape]
    x0, x1, y0, y1 = spec["box"]
    gx, gy = np.meshgrid(np.linspace(x0, x1, 160), np.linspace(y0, y1, 120))
    ax_map.contour(gx, gy, spec["loss"](gx, gy), levels=spec["levels"], colors="#9e9e9e", linewidths=0.6)
    ax_map.plot(*spec["start"], "x", color="#52514e", ms=7, mew=1.5)
    if spec.get("minimum") is not None:
        ax_map.plot(*spec["minimum"], "*", color="#0b0b0b", ms=11, zorder=1)
    for name, run in runs.items():
        p = run["path"][: step + 1]
        inside = np.all(np.isfinite(p), axis=1) & (p[:, 0] >= x0) & (p[:, 0] <= x1) & (p[:, 1] >= y0) & (p[:, 1] <= y1)
        q = np.where(inside[:, None], p, np.nan)
        ax_map.plot(q[:, 0], q[:, 1], RACE_STYLES[name], color=RACE_COLORS[name], lw=1.4)
        if inside[-1]:
            ax_map.plot(*p[-1], RACE_MARKERS[name], color=RACE_COLORS[name], ms=8, mec="#0b0b0b", mew=0.8)
    ax_map.set_xlim(x0, x1)
    ax_map.set_ylim(y0, y1)
    ax_map.set_xticks([])
    ax_map.set_yticks([])
    s = settings
    if title:
        ax_map.set_title(f"{landscape} : pas {step} / {RACE_STEPS}", fontsize=10.5, fontweight="bold", loc="left")
    ax_map.text(0.01, 0.99, f"SGD η = {_fr(s['lr'])} · momentum et Nesterov η = {_fr(s['lr_momentum'])}, "
                f"μ = {_fr(s['mu'])}\nAdam η = {_fr(s['lr_adam'])}, β₁ = {_fr(s['beta1'])}, "
                f"β₂ = {_fr(s['beta2'], 4)}", transform=ax_map.transAxes, va="top", fontsize=7,
                family="monospace", bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="none", alpha=0.85))
    # the losses, on fixed axes
    finite = np.concatenate([r["loss"][np.isfinite(r["loss"])] for r in runs.values()])
    lo, hi = float(np.min(finite)), float(np.max(finite))
    use_log = lo > 0
    for name, run in runs.items():
        loss = run["loss"][: step + 1]
        gone = not (np.isfinite(run["path"][step]).all() and x0 <= run["path"][step][0] <= x1
                    and y0 <= run["path"][step][1] <= y1)
        ax_loss.plot(np.arange(len(loss)), loss, RACE_STYLES[name], color=RACE_COLORS[name], lw=1.4,
                     marker=RACE_MARKERS[name], markevery=[len(loss) - 1], ms=5,
                     label=name + (" (sorti)" if gone else ""))
    ax_loss.set_xlim(0, RACE_STEPS)
    if use_log:
        ax_loss.set_yscale("log")
        ax_loss.set_ylim(max(lo, hi * 1e-8) / 2, hi * 2)
    else:
        top = float(np.max([r["loss"][0] for r in runs.values()]))
        ax_loss.set_ylim(-3.2, max(top, 0.5) * 1.3)
    ax_loss.set_title("loss" + (" (échelle log)" if use_log else ""), fontsize=9)
    ax_loss.legend(fontsize=6.5, loc="upper right", framealpha=0.85, handlelength=2.2, borderpad=0.3,
                   labelspacing=0.25)
    ax_loss.tick_params(labelsize=7)
    ax_loss.set_xlabel("pas", fontsize=8)
    # the buffers: one bar each, scaled by its largest value over the race
    rows = [("momentum ‖b‖", runs["momentum"]["gauges"][:, 0], RACE_COLORS["momentum"]),
            ("Adam ‖m̂‖", runs["Adam"]["gauges"][:, 0], RACE_COLORS["Adam"]),
            ("Adam ‖√v̂‖", runs["Adam"]["gauges"][:, 1], RACE_COLORS["Adam"])]
    for k, (label, series, color) in enumerate(rows):
        full = float(np.nanmax(series)) if np.any(np.isfinite(series)) else 1.0
        value = float(series[step]) if np.isfinite(series[step]) else 0.0
        ax_gauge.barh(k, 1.0, color="#f0efeb", height=0.4)
        ax_gauge.barh(k, min(value / full, 1.0) if full > 0 else 0.0, color=color, height=0.4,
                      hatch="//" if "v̂" in label else None, edgecolor="white")
        ax_gauge.text(1.03, k, _fr(value, 3), va="center", fontsize=7.5, family="monospace")
        ax_gauge.text(0.0, k - 0.36, label, va="bottom", fontsize=7.5)
    ax_gauge.set_yticks([])
    ax_gauge.set_xlim(0, 1.4)
    ax_gauge.set_ylim(len(rows) - 0.5, -0.5)
    ax_gauge.set_xticks([])
    ax_gauge.set_title("tampons (barre pleine : leur maximum)", fontsize=8.5)
    for spine in ("top", "right", "bottom", "left"):
        ax_gauge.spines[spine].set_visible(False)


def race_axes(fig):
    """The three panels of the race: the map (left), the losses (top right), the buffers (bottom right)."""
    grid = fig.add_gridspec(2, 2, width_ratios=[1.7, 1], height_ratios=[1.3, 1], left=0.015, right=0.9,
                            bottom=0.04, top=0.92, wspace=0.13, hspace=0.42)
    return fig.add_subplot(grid[:, 0]), fig.add_subplot(grid[0, 1]), fig.add_subplot(grid[1, 1])
