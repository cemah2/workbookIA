"""The batchnorm / layer norm manipulation of chapter 20 (A4-09, V5, session 80), copied into the notebooks by
build_ch20.py (everything after the marker line « # --- notebook --- »).

A mini-batch of B examples × 8 features (the first row is « ton exemple », always the same), its batchnorm and its
layer norm, side by side, in training or in evaluation mode, with running statistics after a number of training
steps (momentum 0.1, batches of 32), γ and β. The numbers are those of PyTorch's conventions (biased variance to
normalize, unbiased variance for the running statistic, eps = 1e-5). Static fallback: five scenarios (one example, refused, a batch of 2
and of 64 in training mode, one example in evaluation after 200 steps, and after 0 step).

    python tools/chapters/norm_ch20.py      # writes the static fallback to the scratchpad given as argument
"""
# --- notebook ---
N_FEATURES = 8
FEATURE_MEANS = np.array([-3.0, -1.0, 0.0, 1.0, 2.0, 4.0, 6.0, 10.0])      # very different scales,
FEATURE_SCALES = np.array([0.5, 1.0, 2.0, 0.3, 1.5, 3.0, 1.0, 4.0])       # as inside a network
POOL = FEATURE_MEANS + FEATURE_SCALES * np.random.default_rng(2020).normal(size=(64, N_FEATURES))
WATCH = 2                                    # the feature whose column is framed (f3)
SHOWN = 6                                    # rows drawn (the batch can hold up to 64)


def running_stats(steps, momentum=0.1, batch=32):
    """PyTorch's running mean and (unbiased) variance after `steps` training steps on batches drawn from the
    distribution of the features, starting from 0 and 1."""
    rng = np.random.default_rng(7)
    mean, var = np.zeros(N_FEATURES), np.ones(N_FEATURES)
    for _ in range(steps):
        xb = FEATURE_MEANS + FEATURE_SCALES * rng.normal(size=(batch, N_FEATURES))
        mean = (1 - momentum) * mean + momentum * xb.mean(axis=0)
        var = (1 - momentum) * var + momentum * xb.var(axis=0, ddof=1)
    return mean, var


def normalize(batch, mode="train", steps=200, gamma=1.0, beta=0.0, eps=1e-5):
    """(batchnorm output or None if refused, its mean and variance, layer norm output, its mean and variance)."""
    x = POOL[:batch]
    if mode == "train":
        if batch < 2:
            bn, mu, var = None, None, None             # PyTorch: « Expected more than 1 value per channel »
        else:
            mu, var = x.mean(axis=0), x.var(axis=0)
    else:
        mu, var = running_stats(steps)
    bn = None if mu is None else gamma * (x - mu) / np.sqrt(var + eps) + beta
    mu_l, var_l = x.mean(axis=1, keepdims=True), x.var(axis=1, keepdims=True)
    ln = gamma * (x - mu_l) / np.sqrt(var_l + eps) + beta
    return bn, mu, var, ln, mu_l[:, 0], var_l[:, 0]


def _grid(ax, values, title, frame, color, note):
    """A heat map of up to SHOWN rows × 8 features; `frame` = ("col", j) or ("row", i); the first row's values written."""
    ax.set_xlim(-0.5, N_FEATURES - 0.5)
    ax.set_ylim(SHOWN - 0.5, -0.5)
    ax.set_xticks(range(N_FEATURES), [f"f{j + 1}" for j in range(N_FEATURES)], fontsize=7.5)
    ax.set_yticks(range(SHOWN), ["ton ex."] + [f"ex. {i + 1}" for i in range(1, SHOWN)], fontsize=7.5)
    ax.tick_params(length=0)
    for side in ax.spines.values():
        side.set_visible(False)
    ax.set_title(title, fontsize=9.5, fontweight="bold")
    if values is None:
        ax.add_patch(plt.Rectangle((-0.5, -0.5), N_FEATURES, SHOWN, facecolor="#f1f0ec", edgecolor="none"))
        ax.text(N_FEATURES / 2 - 0.5, SHOWN / 2 - 0.5, "refusé (ValueError) :\nun seul exemple,\nvariance nulle",
                ha="center", va="center", fontsize=9, color="#c62828")
    else:
        rows = min(len(values), SHOWN)
        ax.imshow(np.clip(values[:rows], -3, 3), cmap=wbplot.diverging_cmap(), vmin=-3, vmax=3,
                  extent=(-0.5, N_FEATURES - 0.5, rows - 0.5, -0.5), aspect="auto")
        for j in range(N_FEATURES):
            v = values[0, j]
            ax.text(j, 0, f"{v:.1f}".replace(".", ",").replace("-", "−"), ha="center", va="center", fontsize=6.5,
                    color="white" if abs(v) > 2 else "#0b0b0b")
        if rows < SHOWN:
            ax.add_patch(plt.Rectangle((-0.5, rows - 0.5), N_FEATURES, SHOWN - rows, facecolor="white",
                                       edgecolor="#d9d8d4", hatch="//", lw=0))
    if frame is not None and values is not None:
        kind, k = frame
        if kind == "col":
            ax.add_patch(plt.Rectangle((k - 0.5, -0.5), 1, min(len(values), SHOWN), fill=False, edgecolor=color, lw=2.2))
        else:
            ax.add_patch(plt.Rectangle((-0.5, k - 0.5), N_FEATURES, 1, fill=False, edgecolor=color, lw=2.2))
    ax.text(N_FEATURES / 2 - 0.5, SHOWN + 0.15, note, ha="center", va="top", fontsize=7.6, family="monospace",
            transform=ax.transData, clip_on=False)


def fr1(v, d=2):
    return f"{v:.{d}f}".replace(".", ",").replace("-", "−")


def draw_norms(axes, batch=8, mode="train", steps=200, gamma=1.0, beta=0.0):
    """Three panels: the input, its batchnorm, its layer norm (same colour scale, −3 to 3)."""
    bn, mu, var, ln, mu_l, var_l = normalize(batch, mode, steps, gamma, beta)
    x = POOL[:batch]
    _grid(axes[0], x, f"entrée : un mini-batch de {batch}", None, None,
          f"f3 de ton exemple : {fr1(x[0, WATCH])}")
    if bn is None:
        bn_note = "BatchNorm1d en train : ValueError"
    elif mode == "train":
        bn_note = f"f3 : μ = {fr1(mu[WATCH])}, σ² = {fr1(var[WATCH])}\n(sur les {batch} exemples)\nta sortie f3 : {fr1(bn[0, WATCH])}"
    else:
        bn_note = (f"f3 : μ_run = {fr1(mu[WATCH])}, σ²_run = {fr1(var[WATCH])}\n(statistiques glissantes, {steps} pas)\n"
                   f"ta sortie f3 : {fr1(bn[0, WATCH])}")
    _grid(axes[1], bn, f"batchnorm ({mode})", ("col", WATCH), wbplot.CATEGORICAL[0], bn_note)
    _grid(axes[2], ln, f"layer norm ({mode})", ("row", 0), wbplot.CATEGORICAL[1],
          f"ton ex. : μ = {fr1(mu_l[0])}, σ² = {fr1(var_l[0])}\n(sur ses 8 features)\nta sortie f3 : {fr1(ln[0, WATCH])}")


SCENARIOS = [dict(batch=1, mode="train"), dict(batch=2, mode="train"), dict(batch=64, mode="train"),
             dict(batch=1, mode="eval", steps=200), dict(batch=1, mode="eval", steps=0)]
SCENARIO_TITLES = ["entraînement, mini-batch d'un seul exemple : la batchnorm refuse",
                   "entraînement, mini-batch de 2", "entraînement, mini-batch de 64",
                   "évaluation d'un seul exemple, après 200 pas d'entraînement",
                   "évaluation d'un seul exemple, modèle jamais entraîné (0 pas)"]


def norm_widget():
    """Sliders in a live notebook (batch size, mode, steps already trained, γ, β); otherwise five scenarios."""
    if not wbw.is_interactive():
        fig = plt.figure(figsize=(11.5, 3.25 * len(SCENARIOS)), layout="constrained")
        for sub, setting, title in zip(fig.subfigures(len(SCENARIOS), 1), SCENARIOS, SCENARIO_TITLES):
            draw_norms(sub.subplots(1, 3), **setting)
            sub.suptitle(title, fontsize=10.5, fontweight="bold", x=0.02, ha="left")
        return fig
    import ipywidgets as W
    controls = {
        "batch": W.IntSlider(value=8, min=1, max=64, description="mini-batch"),
        "mode": W.ToggleButtons(options=["train", "eval"], value="train", description="mode"),
        "steps": W.IntSlider(value=200, min=0, max=200, step=5, description="pas déjà faits"),
        "gamma": W.FloatSlider(value=1.0, min=0.2, max=2.0, step=0.1, description="γ"),
        "beta": W.FloatSlider(value=0.0, min=-1.5, max=1.5, step=0.1, description="β"),
    }
    out = W.Output()

    def redraw(_=None):
        with out:
            out.clear_output(wait=True)
            fig, axes = plt.subplots(1, 3, figsize=(11.5, 3.3), layout="constrained")
            draw_norms(axes, **{k: c.value for k, c in controls.items()})
            plt.show()

    for c in controls.values():
        c.observe(redraw, names="value")
    display(W.VBox([W.HBox([controls["batch"], controls["mode"]]),
                    W.HBox([controls["steps"], controls["gamma"], controls["beta"]]), out]))
    redraw()


norm_widget()
plt.show()
