"""The visuals of chapter 17 added by the pedagogical pass (session 80, V5, audit A4), called by figures_ch17.py.

- ``anim_coudes.gif`` (A4-14): a 1-n-1 ReLU network gains one hidden neuron at a time (n = 1 to 6). Below, the
  contribution v·ReLU(wx + b) of each neuron (the newest in orange); above, the output, each kink marked with the
  number of the neuron that makes it (its pre-activation changes sign there), and, dashed, the SAME weights without
  activation: a straight line whatever n.
- ``anim_saturation.gif`` (A4-05): the pre-activations z of a sigmoid layer get wider (standard deviation 0,3 to
  7). Left, their histogram under the sigmoid, the saturated zone (σ′ < 0,05) shaded; right, the histogram of the
  slopes σ′(z), the share under 0,05 and the product of the mean slope over ten layers.
- ``jacobienne.png`` (A4-28): nudge one logit of a softmax of three classes: its probability goes up, the two others
  go down by as much; then the 3 × 3 Jacobian, each row summing to 0.
- ``arbre_activations.png`` (A4-48): which activation for which layer, as a decision tree (also shown by
  ``annexes/quel_modele_quand.md``).
- three Anki images (AMÉLIORATIONS §2.8): ``anki_creux.png`` (SiLU and GELU, unlabelled), ``anki_couche_saturee.png``
  (pre-activations of a saturated sigmoid layer), ``anki_temperature.png`` (one softmax at two temperatures).

None of them uses the numbers of an exercise: the networks, weights, logits and spreads differ from those of
✏️ 17.1, 17.5, 17.6, ∂ 17.7 (z = (0 ; ln 2 ; ln 3)), 🔨 17.16 ([0, 0]), 🔮 17.19 (3 ; 1,5 ; 1 ; 0 ; −1) and 📈 17.21
(layers N(0, 1), N(4, 1), N(0, 4²), N(−1, 0,3²)).
"""

from __future__ import annotations

import numpy as np
from matplotlib import pyplot as plt
from scipy import special

from wb import anim
from wb import plot as wbplot

C = wbplot.CATEGORICAL
INK, MUTED = wbplot.TEXT, wbplot.TEXT_MUTED
BLUE, ORANGE, TEAL, YELLOW = C[0], C[1], C[2], C[3]
PINK = "#f4a3a2"


def fr(value: float, decimals: int) -> str:
    return f"{value:,.{decimals}f}".replace(",", " ").replace(".", ",").replace("-", "−")


def sci(value: float) -> str:
    """1.2e-08 -> « 1,2 × 10⁻⁸ » (value > 0)."""
    sup = str.maketrans("-0123456789", "⁻⁰¹²³⁴⁵⁶⁷⁸⁹")
    mantissa, exponent = f"{value:.1e}".split("e")
    exponent = int(exponent)
    if -2 <= exponent <= 0:
        return fr(value, 3 if exponent >= -1 else 4)
    return f"{mantissa.replace('.', ',')} × 10{str(exponent).translate(sup)}"


# ---------------------------------------------------------------------------------------------- how many kinks?
NEURONS = [  # (w, b, v): the hidden neuron v * ReLU(w x + b); its kink is at x = -b / w
    (1.0, 1.0, 1.0),
    (-1.0, 0.5, 1.5),
    (1.0, -1.5, -2.0),
    (-1.0, -2.0, 0.8),
    (1.0, 0.0, 1.2),
    (1.0, -2.3, 1.6),
]
C_OUT = -0.5
X_K = np.linspace(-3.0, 3.0, 601)


def _output(n: int, relu: bool = True) -> np.ndarray:
    y = np.full_like(X_K, C_OUT)
    for w, b, v in NEURONS[:n]:
        z = w * X_K + b
        y = y + v * (np.maximum(z, 0.0) if relu else z)
    return y


def _value_at(n: int, x: float) -> float:
    return float(C_OUT + sum(v * max(w * x + b, 0.0) for w, b, v in NEURONS[:n]))


def _kinks_setup(fig):
    grid = fig.add_gridspec(2, 1, height_ratios=[2.1, 1.0], hspace=0.12)
    return fig.add_subplot(grid[0]), fig.add_subplot(grid[1])


Y_LIM = (min(min(_output(n).min(), _output(n, False).min()) for n in range(1, 7)) - 0.4,
         max(max(_output(n).max(), _output(n, False).max()) for n in range(1, 7)) + 0.6)


def _draw_kinks(axes, t: int) -> None:
    ax, ax_c = axes
    n = t // 2 + 1                         # two images per neuron: its contribution, then the new output
    shown = n if t % 2 else n - 1          # the output still has n - 1 neurons on the first image of a neuron
    for a in (ax, ax_c):
        a.set_xlim(-3, 3)
        a.axhline(0, color="#c9c8c4", lw=0.8, zorder=0)
    ax.set_ylim(*Y_LIM)
    ax_c.set_ylim(-4.2, 4.2)
    ax.set_xticklabels([])
    if shown:
        ax.plot(X_K, _output(shown, relu=False), "--", color=MUTED, lw=1.5,
                label="mêmes poids, sans activation : une droite")
        ax.plot(X_K, _output(shown), color=BLUE, lw=2.6, label="sortie du réseau avec ReLU")
        for k, (w, b, _) in enumerate(NEURONS[:shown]):
            xk = -b / w
            yk = _value_at(shown, xk)
            ax.plot([xk], [yk], "o", ms=13, mfc="white", mec=BLUE, mew=1.6, zorder=4)
            ax.text(xk, yk, str(k + 1), ha="center", va="center", fontsize=9, color=BLUE, fontweight="bold", zorder=5)
        ax.legend(loc="upper left", fontsize=8.5, frameon=True, facecolor="white", edgecolor="none", framealpha=0.92)
    status = (f"{shown} neurone{'s' if shown > 1 else ''} ReLU → {shown} coude{'s' if shown > 1 else ''}"
              if shown else "aucun neurone caché")
    ax.set_title(f"Un réseau 1-n-1 : {status}", fontsize=11.5, fontweight="bold", loc="left")
    for k, (w, b, v) in enumerate(NEURONS[:n]):
        newest = k == n - 1
        ax_c.plot(X_K, v * np.maximum(w * X_K + b, 0.0), color=ORANGE if newest else "#b8b7b3",
                  lw=2.2 if newest else 1.2, zorder=3 if newest else 2)
        if newest:
            sign = "−" if b < 0 else "+"
            inner = f"{'−' if w < 0 else ''}x" + (f" {sign} {fr(abs(b), 1)}" if b != 0 else "")
            # on a white band: the curves of the panel never cross the label
            ax_c.text(-2.92, 3.2, f"neurone {k + 1} : {fr(v, 1)} · ReLU({inner})", fontsize=9.5, color=ORANGE,
                      family="monospace", va="center", zorder=6,
                      bbox=dict(facecolor="white", edgecolor="none", pad=1.5, alpha=0.92))
            ax_c.axvline(-b / w, color=ORANGE, lw=0.9, ls=":")
    ax_c.set_xlabel("entrée x")
    ax_c.set_ylabel("apport", fontsize=9)


def anim_coudes(out) -> None:
    anim.gif(out / "anim_coudes.gif", _draw_kinks, frames=12, fps=2, hold_last=2.0, size=(720, 400),
             setup=_kinks_setup)


# ---------------------------------------------------------------------------------------------- saturation
SPREADS = [0.3, 0.6, 1.0, 1.5, 2.5, 3.5, 5.0, 7.0]
N_Q = 4000
QUANTILES = special.ndtri((np.arange(N_Q) + 0.5) / N_Q)    # deterministic « samples » of N(0, 1)


def _flat_edge() -> float:
    """The |z| beyond which σ′(z) < 0,05 (σ(1 − σ) = 0,05)."""
    s = (1 - np.sqrt(1 - 4 * 0.05)) / 2
    return float(-np.log(s / (1 - s)))


EDGE = _flat_edge()


def _sat_setup(fig):
    return fig.subplots(1, 2, gridspec_kw={"width_ratios": [1.35, 1.0], "wspace": 0.28})


def _draw_saturation(axes, t: int) -> None:
    ax, ax_s = axes
    s = SPREADS[t]
    z = s * QUANTILES
    slope = special.expit(z) * special.expit(-z)
    flat = float(np.mean(slope < 0.05))
    mean_slope = float(slope.mean())
    # left: z under the sigmoid
    ax.set_xlim(-20, 20)
    ax.set_ylim(0, 1.05)
    ax.axvspan(-20, -EDGE, color=PINK, alpha=0.35, lw=0)
    ax.axvspan(EDGE, 20, color=PINK, alpha=0.35, lw=0)
    counts, edges = np.histogram(z, bins=80, range=(-20, 20))       # the 0,4 % beyond ±20 (spread 7) are not drawn
    ax.bar(edges[:-1], counts / counts.max() * 0.95, width=edges[1] - edges[0], align="edge", color=BLUE, alpha=0.85)
    zz = np.linspace(-20, 20, 801)
    ax.plot(zz, special.expit(zz), color=INK, lw=1.8)
    ax.text(19.5, 0.9, "σ(z)", ha="right", va="top", fontsize=9.5)
    ax.set_yticks([0, 0.5, 1])
    ax.set_yticklabels(["0", "0,5", "1"])
    ax.set_xlabel("pré-activation z (rose : σ′(z) < 0,05)")
    ax.set_title(f"écart-type des z : {fr(s, 1)}", fontsize=11.5, fontweight="bold", loc="left")
    # right: the slopes
    ax_s.set_xlim(0, 0.26)
    ax_s.set_ylim(0, 1.05)
    counts, edges = np.histogram(slope, bins=26, range=(0, 0.26))
    colours = [PINK if e < 0.05 - 1e-12 else TEAL for e in edges[:-1]]
    ax_s.bar(edges[:-1], counts / max(counts.max(), 1) * 0.95, width=edges[1] - edges[0], align="edge",
             color=colours, edgecolor="white", lw=0.4)
    ax_s.axvline(0.05, color=MUTED, lw=1, ls=":")
    ax_s.set_yticks([])
    ax_s.set_xticks([0, 0.05, 0.1, 0.15, 0.2, 0.25])
    ax_s.set_xticklabels(["0", "0,05", "0,1", "0,15", "0,2", "0,25"], fontsize=8.5)
    ax_s.set_xlabel("pente σ′(z) de chaque neurone")
    ax_s.set_title("les pentes", fontsize=11, loc="left")
    ax_s.text(0.255, 1.0, f"pentes < 0,05 : {fr(100 * flat, 0)} %\npente moyenne : {fr(mean_slope, 3)}\n"
                          f"sur 10 couches : {sci(mean_slope ** 10)}",
              ha="right", va="top", fontsize=9.5, family="monospace",
              bbox=dict(boxstyle="round,pad=0.35", fc="white", ec=MUTED, lw=0.8))


def anim_saturation(out) -> None:
    anim.gif(out / "anim_saturation.gif", _draw_saturation, frames=len(SPREADS), fps=1.5, hold_last=2.0,
             size=(720, 330), setup=_sat_setup)


# ---------------------------------------------------------------------------------------------- the Jacobian
P_J = np.array([0.2, 0.3, 0.5])


def fig_jacobian(save) -> None:
    z = np.log(P_J)
    nudge = 0.4
    z2 = z + np.array([nudge, 0.0, 0.0])
    p2 = special.softmax(z2)
    J = np.diag(P_J) - np.outer(P_J, P_J)
    fig, (a, b) = plt.subplots(1, 2, figsize=(10.5, 3.6), gridspec_kw={"width_ratios": [1.15, 1.0]})
    names = ["p₁", "p₂", "p₃"]
    x = np.arange(3)
    a.bar(x - 0.19, P_J, width=0.36, color=BLUE, label="avant")
    a.bar(x + 0.19, p2, width=0.36, color=ORANGE, label=f"après z₁ + {fr(nudge, 1)}")
    for k in range(3):
        a.text(k - 0.19, P_J[k] + 0.015, fr(P_J[k], 2), ha="center", fontsize=8.5)
        a.text(k + 0.19, p2[k] + 0.015, fr(p2[k], 3), ha="center", fontsize=8.5, color=ORANGE)
        delta = p2[k] - P_J[k]
        a.text(k, -0.075, ("+" if delta > 0 else "−") + fr(abs(delta), 3), ha="center", fontsize=9,
               color=ORANGE, fontweight="bold")
    a.set_xticks(x)
    a.set_xticklabels(names)
    a.set_ylim(-0.11, 0.62)
    a.axhline(0, color="#c9c8c4", lw=0.8)
    a.set_yticks([0, 0.2, 0.4, 0.6])
    a.set_yticklabels(["0", "0,2", "0,4", "0,6"])
    a.legend(fontsize=8.5, loc="upper left", frameon=False)
    a.set_title("On pousse un seul logit : les trois probabilités bougent,\net leurs écarts somment à 0",
                fontsize=10, loc="left")
    vmax = 0.3
    b.imshow(J, cmap=wbplot.diverging_cmap(), vmin=-vmax, vmax=vmax)
    for i in range(3):
        for j in range(3):
            b.text(j, i, fr(J[i, j], 2), ha="center", va="center", fontsize=11, family="monospace")
        b.text(3.05, i, f"Σ = {fr(abs(J[i].sum()), 0)}", ha="left", va="center", fontsize=10, color=MUTED)
    b.set_xticks(range(3))
    b.set_xticklabels(["∂/∂z₁", "∂/∂z₂", "∂/∂z₃"])
    b.set_yticks(range(3))
    b.set_yticklabels(names)
    b.set_xlim(-0.5, 3.9)
    b.grid(False)
    for side in ("top", "right", "bottom", "left"):
        b.spines[side].set_visible(False)
    b.set_title("La Jacobienne J (p = (0,2 ; 0,3 ; 0,5)) :\ndiagonale p_i(1 − p_i), ailleurs −p_i p_j",
                fontsize=10, loc="left")
    fig.tight_layout()
    save(fig, "jacobienne.png")


# ---------------------------------------------------------------------------------------------- the tree
def fig_tree(save) -> None:
    fig, ax = plt.subplots(figsize=(12, 5.4))
    ax.axis("off")
    question = dict(boxstyle="round,pad=0.45", fc="#eef4fc", ec=BLUE, lw=1.4)
    answer = dict(boxstyle="round,pad=0.45", fc="#fdf0e9", ec=ORANGE, lw=1.4)

    def box(x, y, text, style, size=9.3):
        ax.text(x, y, text, ha="center", va="center", fontsize=size, bbox=style, zorder=3)

    def arrow(p, q, label="", side="left"):
        ax.annotate("", xy=q, xytext=p, arrowprops=dict(arrowstyle="->", color=MUTED, lw=1.3), zorder=2)
        if label:
            mx, my = (p[0] + q[0]) / 2, (p[1] + q[1]) / 2
            ax.text(mx + (-0.12 if side == "left" else 0.12), my, label, fontsize=8.8, style="italic",
                    ha="right" if side == "left" else "left", va="center", color=MUTED)

    box(6.0, 5.0, "Quelle couche ?", question, 10.5)
    box(2.9, 3.55, "La couche de sortie :\nquelle tâche ?", question)
    box(9.3, 3.55, "Une couche cachée :\nquel réseau ?", question)
    leaves_out = [(0.35, "régression :\nidentité"), (2.0, "quantité positive :\nsoftplus"),
                  (3.75, "binaire ou\nmulti-étiquette :\nune sigmoïde\npar classe"),
                  (5.55, "multi-classe :\nsoftmax\n(dans la loss\nen PyTorch)")]
    for x, text in leaves_out:
        box(x, 1.55, text, answer, 8.6)
        arrow((2.9, 3.05), (x, 2.05))
    leaves_hidden = [(7.6, "MLP, CNN :\nReLU + He\n(leaky ou ELU si\ndes neurones meurent)"),
                     (9.75, "Transformer :\nGELU, ou SwiGLU\n(SiLU)"),
                     (11.65, "LSTM, GRU :\nσ dans les portes,\ntanh pour l'état")]
    for x, text in leaves_hidden:
        box(x, 1.55, text, answer, 8.6)
        arrow((9.3, 3.05), (x, 2.05))
    arrow((5.4, 4.75), (3.6, 3.95), "la dernière", "left")
    arrow((6.6, 4.75), (8.6, 3.95), "les autres", "right")
    ax.text(6.0, 0.15, "La sortie se choisit d'après la tâche, les couches cachées d'après le réseau ; ensuite, la "
            "validation tranche (exercice 17.20).", ha="center", fontsize=9, color=MUTED, style="italic")
    ax.set_xlim(-0.7, 12.7)
    ax.set_ylim(-0.1, 5.5)
    ax.set_title("Quelle activation ? Deux questions suffisent pour partir", fontsize=11.5)
    save(fig, "arbre_activations.png")


# ---------------------------------------------------------------------------------------------- Anki images
def anki_images(save) -> None:
    z = np.linspace(-5, 2.5, 751)
    silu = z * special.expit(z)
    gelu = z * 0.5 * (1 + special.erf(z / np.sqrt(2)))
    fig, axes = plt.subplots(1, 2, figsize=(8.0, 3.0), sharey=True)
    for ax, y, name in ((axes[0], gelu, "courbe A"), (axes[1], silu, "courbe B")):
        ax.plot(z, y, color=BLUE, lw=2.4)
        ax.axhline(0, color="#c9c8c4", lw=0.8)
        ax.axvline(0, color="#c9c8c4", lw=0.8)
        ax.set_ylim(-0.6, 2.5)
        ax.set_title(name, fontsize=10.5)
        ax.set_xlabel("z")
    fig.tight_layout()
    save(fig, "anki_creux.png")

    zq = np.concatenate([-7.0 + 1.2 * QUANTILES[::2], 6.5 + 1.2 * QUANTILES[::2]])
    fig, ax = plt.subplots(figsize=(7.0, 3.0))
    ax.hist(zq, bins=60, range=(-12, 12), color=BLUE)
    ax.set_xlim(-12, 12)
    ax.set_yticks([])
    ax.set_xlabel("pré-activation z des neurones d'une couche sigmoïde")
    ax.set_title("Une couche, avant l'entraînement", fontsize=10.5)
    fig.tight_layout()
    save(fig, "anki_couche_saturee.png")

    logits = np.array([2.0, 1.2, 0.4, -0.5, -1.0])
    fig, axes = plt.subplots(1, 2, figsize=(8.0, 2.9), sharey=True)
    for ax, T, name in ((axes[0], 2.5, "réglage 1"), (axes[1], 0.6, "réglage 2")):
        p = special.softmax(logits / T)
        ax.bar(["A", "B", "C", "D", "E"], p, color=TEAL)
        ax.set_ylim(0, 1)
        ax.set_title(name, fontsize=10.5)
    axes[0].set_ylabel("probabilité")
    fig.suptitle("Les mêmes logits, deux températures", fontsize=10.5)
    fig.tight_layout()
    save(fig, "anki_temperature.png")
