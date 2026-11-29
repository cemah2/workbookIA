"""The animations and the new figures of chapter 22 (V6, session 80), called by figures_ch22.py (used by Claude).

- ``anim_cellule_scalaire.gif`` (A5-27): a scalar Elman cell h_t = tanh(0.7 x_t + 0.3 h_{t-1}) unrolled over three
  steps; the inputs 1, 1, −1 enter one at a time and the state is computed under the eyes of the reader, the formula
  filled with its numbers; then the same three values in another order (−1, 1, 1): another final state;
- ``anim_lstm_portes.gif`` (A5-05): the LSTM cell in four planes: the memory c is a tube whose thickness is its
  value; 1) forget: the valve f closes to 0.3; 2) remember: the candidate g = 0.8 arrives through the valve i = 0.9
  and is added; 3) select: the valve o = 0.5 lets half of tanh(c_t) out as h_t; 4) the four settings and the two
  equations with their numbers;
- ``anim_gradient_fond.gif`` (A5-06): a recurrent network unrolled over 20 steps; the gradient goes back from the
  last step, one step per frame, multiplied at each step by a factor: 0.7 (it melts), 1.2 (it explodes), and the
  forget gate 0.95 of an LSTM on its additive path (it passes); one bar per step, on a log scale;
- ``lstm_gru.png`` (A5-31): the LSTM and the GRU side by side, the same colours for the valves; the GRU has two
  valves and no separate memory;
- ``frise_series.png`` (A5-29): a time line train / validation / test and three windows: one inside the training
  period, target included (allowed); one test window whose inputs read the end of the training period (allowed);
  one training window whose target falls in the test period (a leak, crossed out);
- ``permute_reshape.png`` (A5-28): two sequences of three steps in (N, T, D); ``permute(1, 0, 2)`` keeps each
  sequence whole, ``reshape(T, N, D)`` mixes them;
- ``anki_vannes.png`` and ``anki_fuite.png``: the images of the « image » flashcards, without the answer on them.

None of them uses the numbers of an exercise of the chapter (✏️ 22.2: u = 1, w = 0.5, inputs 2, 0, −1; ✏️ 22.4:
c_{t-1} = 2 and its own weights; 🔬 22.19: real networks at their initialisation, not chosen factors; ✏️ 22.1: the
sunspot series). The scalar cell is the mini-example of the sheet (0.7 and 0.3), with other inputs after the
first two.
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from wb import anim  # noqa: E402
from wb import plot as wbplot  # noqa: E402

OUT = ROOT / "chapitres" / "ch22_rnn" / "figures"
C = wbplot.CATEGORICAL
BLUE, ORANGE, TEAL, YELLOW = C[0], C[1], C[2], C[3]
INK, MUTED = wbplot.TEXT, wbplot.TEXT_MUTED
GREY = "#c4c3bf"
LIGHT = "#f2f2f0"
DPI = 110


def num(value: float, digits: int = 2) -> str:
    """A number the French way: 0,25 ; −1 ; 2."""
    text = f"{value:.{digits}f}"
    if "." in text:
        text = text.rstrip("0").rstrip(".")
    if text in ("-0", ""):
        text = "0"
    return text.replace(".", ",").replace("-", "−")


def save(fig, name: str) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / name, dpi=DPI, bbox_inches="tight", metadata={"Software": None})
    plt.close(fig)


def arrow(ax, start, end, color=INK, lw=1.4, ls="-", rad=0.0, scale=12):
    ax.add_patch(FancyArrowPatch(start, end, arrowstyle="-|>", mutation_scale=scale, color=color, lw=lw,
                                 linestyle=ls, connectionstyle=f"arc3,rad={rad}", shrinkA=0, shrinkB=0))


def rounded(ax, xy, w, h, fc, ec=INK, lw=1.0, alpha=1.0):
    ax.add_patch(FancyBboxPatch(xy, w, h, boxstyle="round,pad=0.02,rounding_size=0.08", fc=fc, ec=ec, lw=lw,
                                alpha=alpha))


# ------------------------------------------------------------------ 1. the scalar cell, unrolled (A5-27)
U_CELL, W_CELL = 0.7, 0.3                       # the mini-example of the sheet: h_t = tanh(0.7 x_t + 0.3 h_{t-1})
SEQ_A = [1.0, 1.0, -1.0]
SEQ_B = [-1.0, 1.0, 1.0]                        # the same three values, in another order


def unroll(xs):
    h, states = 0.0, []
    for x in xs:
        h = math.tanh(U_CELL * x + W_CELL * h)
        states.append(h)
    return states


def anim_cellule_scalaire() -> anim.GifInfo:
    states = {"A": unroll(SEQ_A), "B": unroll(SEQ_B)}
    # (sequence shown, number of steps done in A, in B): each state is held two frames
    script = [(0, 0)] + [(k, 0) for k in (1, 1, 2, 2, 3, 3)] + [(3, k) for k in (1, 1, 2, 2, 3)] + [(3, 4)]

    def setup(fig):
        axes = fig.subplots(2, 1)
        fig.suptitle("Une cellule, un état : h_t = tanh(0,7 · x_t + 0,3 · h_(t−1)), h_0 = 0", fontsize=10.5)
        return axes

    def draw_row(ax, name, xs, hs, done, active, final=False):
        ax.set_xlim(-0.2, 10.4)
        ax.set_ylim(-0.75, 2.35)
        ax.axis("off")
        ax.text(-0.1, 2.15, f"ordre {name} : x = ({', '.join(num(x, 0) for x in xs)})", fontsize=9.5,
                color=INK if active or done else MUTED, fontweight="bold")
        h_prev_x = 0.35
        ax.text(h_prev_x, 0.95, "h₀ = 0", ha="center", va="center", fontsize=9, color=TEAL)
        for k in range(3):
            x0 = 1.4 + 2.2 * k
            on = k < done
            rounded(ax, (x0, 0.65), 1.2, 0.6, BLUE if on else LIGHT, ec=INK if on else GREY)
            ax.text(x0 + 0.6, 0.95, "cellule", ha="center", va="center", fontsize=8.5,
                    color="white" if on else MUTED)
            arrow(ax, (x0 - 0.62 if k else h_prev_x + 0.42, 0.95), (x0 - 0.02, 0.95),
                  color=TEAL if on else GREY, lw=2.0 if on else 1.0)
            ax.text(x0 + 0.6, -0.35, f"x{k + 1} = {num(xs[k], 0)}", ha="center", va="center", fontsize=9.5,
                    color=INK if (on or active) else MUTED)
            arrow(ax, (x0 + 0.6, -0.15), (x0 + 0.6, 0.63), color=INK if on else GREY, lw=1.0)
            arrow(ax, (x0 + 0.6, 1.27), (x0 + 0.6, 1.62), color=INK if on else GREY, lw=1.0)
            label = f"h{k + 1} = {num(hs[k], 3)}" if on else f"h{k + 1} = ?"
            ax.text(x0 + 0.6, 1.85, label, ha="center", va="center", fontsize=10,
                    color=TEAL if on else MUTED, fontweight="bold" if on else "normal",
                    bbox=dict(boxstyle="round,pad=0.2", fc="#e3f5ee" if on and k == done - 1 and active else "white",
                              ec="none"))
        if final:
            ax.text(5.1, -0.68, f"mêmes valeurs, autre ordre : h3 = {num(states['A'][2], 2)} (A) contre "
                                f"{num(states['B'][2], 2)} (B)", ha="center", va="center", fontsize=10, color=ORANGE,
                    fontweight="bold")
        elif done and active:                                     # the formula of the last step, with its numbers
            k = done - 1
            h_before = 0.0 if k == 0 else hs[k - 1]
            a = U_CELL * xs[k] + W_CELL * h_before
            text = (f"h{k + 1} = tanh(0,7 × {num(xs[k], 0)} + 0,3 × {num(h_before, 3)}) = tanh({num(a, 3)})"
                    f" = {num(hs[k], 3)}")
            ax.text(5.1, -0.68, text, ha="center", va="center", fontsize=9.5, family="monospace", color=INK)

    def draw(axes, t):
        done_a, done_b = script[t]
        final = done_b == 4
        a_active = done_b == 0
        draw_row(axes[0], "A", SEQ_A, states["A"], done_a, a_active)
        draw_row(axes[1], "B", SEQ_B, states["B"], min(done_b, 3), not a_active, final=final)

    return anim.gif(OUT / "anim_cellule_scalaire.gif", draw, frames=len(script), fps=2, hold_last=1.5,
                    size=(720, 400), setup=setup, colors=96)


# ------------------------------------------------------------------ 2. the LSTM cell in four planes (A5-05)
C_PREV, F_GATE, I_GATE, G_CAND, O_GATE = 2.5, 0.3, 0.9, 0.8, 0.5
C_KEPT = F_GATE * C_PREV                          # 0.75
C_NEW = C_KEPT + I_GATE * G_CAND                  # 1.47
H_NEW = O_GATE * math.tanh(C_NEW)                 # 0.45


def _tube(ax, x0, x1, value, y=3.0, alpha=1.0):
    """The memory as a tube: its thickness is its value."""
    ax.plot([x0, x1], [y, y], color=TEAL, lw=max(1.5, 5.5 * value), solid_capstyle="butt", alpha=alpha,
            zorder=1)


def _valve(ax, x, y, value, name, active, shown=True, color=BLUE, right=False):
    """A valve: a disc and a gauge filled up to its value (0: closed, 1: open), the value written under it."""
    ax.add_patch(plt.Circle((x, y), 0.36, fc="white", ec=YELLOW if active else INK, lw=3.0 if active else 1.2,
                            zorder=3))
    if shown:
        ax.add_patch(Rectangle((x - 0.1, y - 0.27), 0.2, 0.54 * value, fc=color, ec="none", zorder=4))
        ax.add_patch(Rectangle((x - 0.1, y - 0.27), 0.2, 0.54, fill=False, ec=MUTED, lw=0.8, zorder=4))
    where = dict(x=x + 0.5, y=y, ha="left", va="center") if right else dict(x=x, y=y - 0.55, ha="center", va="top")
    ax.text(s=f"{name} = {num(value, 2)}" if shown else name, fontsize=9.5, color=INK if shown else MUTED,
            fontweight="bold" if active else "normal", **where)


def _lstm_frame(ax, plane: int, sub: float, title: str, final: bool = False) -> None:
    """plane 0: start; 1: forget; 2: remember; 3: select; 4: everything. ``sub`` in [0, 1]: progress in the plane."""
    ax.set_xlim(-0.2, 10.2)
    ax.set_ylim(-0.6, 4.3)
    ax.axis("off")
    ax.add_patch(FancyBboxPatch((0.9, 0.35), 8.0, 3.3, boxstyle="round,pad=0.02,rounding_size=0.25", fc="#fafaf8",
                                ec=GREY, lw=1, zorder=0))
    f_now = 1.0 - (1.0 - F_GATE) * (sub if plane == 1 else 1.0 if plane > 1 else 0.0)
    i_now = I_GATE * (sub if plane == 2 else 1.0 if plane > 2 else 0.0)
    o_now = O_GATE * (sub if plane == 3 else 1.0 if plane > 3 else 0.0)
    kept = f_now * C_PREV
    c_now = kept + i_now * G_CAND if plane >= 2 else kept
    # the memory tube: c_{t-1} -> valve f -> adder -> c_t
    _tube(ax, 0.0, 2.6, C_PREV)
    _tube(ax, 2.6, 5.4, kept)
    _tube(ax, 5.4, 10.0, c_now)
    ax.text(0.0, 3.55, f"c_(t−1) = {num(C_PREV, 1)}", fontsize=10, color=TEAL, fontweight="bold")
    ax.text(10.0, 3.55, f"c_t = {num(c_now, 2)}", fontsize=10, color=TEAL, fontweight="bold", ha="right")
    _valve(ax, 2.6, 3.0, f_now, "f", plane == 1)
    ax.add_patch(plt.Circle((5.4, 3.0), 0.3, fc="white", ec=INK, lw=1.2, zorder=3))
    ax.text(5.4, 3.0, "+", ha="center", va="center", fontsize=15, zorder=5)
    # the candidate g and the valve i
    g_on = plane >= 2
    rounded(ax, (3.6, 0.7), 1.0, 0.55, ORANGE if g_on else LIGHT, ec=INK if g_on else GREY)
    ax.text(4.1, 0.975, "tanh", ha="center", va="center", fontsize=9, color="white" if g_on else MUTED)
    ax.text(4.1, 0.5, f"candidat g = {num(G_CAND, 1)}" if g_on else "candidat g", ha="center", va="top",
            fontsize=9, color=ORANGE if g_on else MUTED)
    _valve(ax, 4.75, 1.95, i_now if plane >= 2 else 0.0, "i", plane == 2, shown=plane >= 2, right=True)
    arrow(ax, (4.1, 1.27), (4.45, 1.7), color=ORANGE if g_on else GREY, lw=1.0 + 3.0 * i_now)
    arrow(ax, (5.0, 2.22), (5.3, 2.72), color=ORANGE if g_on else GREY, lw=1.0 + 3.0 * i_now)
    # the output: tanh(c_t), the valve o, h_t
    out_on = plane >= 3
    rounded(ax, (6.55, 2.35), 0.9, 0.42, YELLOW if out_on else LIGHT, ec=INK if out_on else GREY)
    ax.text(7.0, 2.56, "tanh", ha="center", va="center", fontsize=9, color=INK if out_on else MUTED)
    arrow(ax, (7.0, 2.98), (7.0, 2.79), color=INK if out_on else GREY)
    _valve(ax, 7.0, 1.35, o_now if out_on else 0.0, "o", plane == 3, shown=out_on)
    arrow(ax, (7.0, 2.33), (7.0, 1.73), color=INK if out_on else GREY, lw=1.0)
    h_now = o_now * math.tanh(C_NEW) if out_on else 0.0
    arrow(ax, (7.38, 1.35), (8.6, 1.35), color=INK if out_on else GREY, lw=1.0 + 4.0 * h_now)
    ax.text(10.0, 1.35, f"h_t = {num(h_now, 2)}" if out_on else "h_t", fontsize=10, ha="right", va="center",
            color=INK if out_on else MUTED, fontweight="bold")
    if out_on:
        ax.text(7.55, 2.05, f"tanh(c_t) = {num(math.tanh(C_NEW), 2)}", fontsize=8.5, color=MUTED, ha="left")
    # what the plane computes
    lines = {0: "la mémoire arrive : épaisseur du tube = sa valeur",
             1: f"1) oublier : c × f = {num(C_PREV, 1)} × {num(f_now, 2)} = {num(kept, 2)}",
             2: f"2) se souvenir : {num(C_KEPT, 2)} + i × g = {num(C_KEPT, 2)} + {num(i_now, 2)} × {num(G_CAND, 1)} "
                f"= {num(c_now, 2)}",
             3: f"3) sélectionner : h = o × tanh(c_t) = {num(o_now, 2)} × {num(math.tanh(C_NEW), 2)} = {num(h_now, 2)}",
             4: f"c_t = f·c_(t−1) + i·g = {num(C_NEW, 2)}     h_t = o·tanh(c_t) = {num(H_NEW, 2)}"}
    ax.text(5.0, -0.42, lines[plane], ha="center", va="center", fontsize=10, family="monospace", color=INK)
    ax.set_title(title, fontsize=10.5)
    if final:
        ax.text(5.0, 4.05, "le chemin de c : un × f puis un + : ni poids, ni tanh", ha="center", fontsize=9.5,
                color=TEAL, fontweight="bold")


def anim_lstm_portes() -> anim.GifInfo:
    script = [(0, 0.0, "La cellule LSTM : une mémoire c et trois vannes (des portes entre 0 et 1)")]
    # the frame half-way through a plane says « … » (VL V8: it showed the final value of the title above f = 0,65)
    for plane, moving, title in ((1, "1) Oublier : la porte f se ferme…", "1) Oublier : la porte f se ferme à 0,3"),
                                 (2, "2) Se souvenir : la porte i s'ouvre…",
                                  "2) Se souvenir : le candidat g passe la porte i = 0,9 et s'ajoute"),
                                 (3, "3) Sélectionner : la porte o s'ouvre…",
                                  "3) Sélectionner : la porte o laisse sortir la moitié de tanh(c_t)")):
        script += [(plane, 0.5, moving), (plane, 1.0, title), (plane, 1.0, title)]
    script += [(4, 1.0, "4) Les quatre réglages, et les deux équations avec leurs nombres")]

    def draw(ax, t):
        plane, sub, title = script[t]
        _lstm_frame(ax, plane, sub, title, final=plane == 4)

    return anim.gif(OUT / "anim_lstm_portes.gif", draw, frames=len(script), fps=2, hold_last=2.5,
                    size=(720, 380), colors=96)


# ------------------------------------------------------------------ 3. the gradient that melts (A5-06)
SUPERSCRIPT = str.maketrans("-0123456789", "⁻⁰¹²³⁴⁵⁶⁷⁸⁹")


def _size(value: float) -> str:
    """0,34 ; 31,9 ; 1,1 × 10⁻³ : what a product of factors is worth, readable at a glance."""
    if value >= 10:
        return num(value, 1)
    if value >= 0.01:
        return num(value, 2)
    exponent = math.floor(math.log10(value))
    return f"{num(value / 10 ** exponent, 1)} × 10{str(exponent).translate(SUPERSCRIPT)}"


N_STEPS = 20
FACTORS = [(0.7, "RNN, facteurs ≈ 0,7 : le gradient fond", BLUE),
           (1.2, "RNN, facteurs ≈ 1,2 : le gradient explose", ORANGE),
           (0.95, "LSTM, porte d'oubli 0,95 sur le chemin de c : il passe", TEAL)]


def anim_gradient_fond() -> anim.GifInfo:
    def setup(fig):
        axes = fig.subplots(3, 1, sharex=True)
        fig.suptitle("Le gradient remonte le temps depuis le pas 20 : un facteur de plus à chaque pas", fontsize=10.5)
        return axes

    def draw(axes, t):
        reached = N_STEPS - t                  # the steps N_STEPS .. reached have received their gradient
        for ax, (q, label, color) in zip(axes, FACTORS):
            ax.set_yscale("log")
            ax.set_ylim(1e-4, 1e5)
            ax.set_xlim(0.3, N_STEPS + 0.7)
            ax.set_yticks([1e-4, 1e-2, 1, 1e2])
            ax.set_yticklabels(["10⁻⁴", "10⁻²", "1", "10²"], fontsize=8)
            ax.axhline(1.0, color=MUTED, lw=0.8, ls="--", zorder=0)
            for step in range(1, N_STEPS + 1):
                if step >= reached:
                    value = q ** (N_STEPS - step)
                    ax.bar(step, value, width=0.7, bottom=1e-4, color=YELLOW if step == reached else color,
                           ec=INK if step == reached else "none", lw=0.8)
                else:
                    ax.bar(step, 3e2, width=0.7, bottom=1e-4, color=LIGHT, ec="none")
            value = q ** (N_STEPS - reached)
            ax.text(0.45, 5e4, label, fontsize=9, color=color, fontweight="bold", va="top")
            power = N_STEPS - reached
            text = f"pas {reached} : {num(q, 2)} puissance {power} = {_size(value)}"
            ax.text(N_STEPS + 0.6, 5e4, text, fontsize=9, family="monospace", ha="right", va="top", color=INK)
            ax.grid(False)
        axes[-1].set_xlabel("pas de temps (le gradient part du pas 20)", fontsize=9)
        axes[-1].set_xticks([1, 5, 10, 15, 20])

    frames = list(range(N_STEPS))              # t = 0: only the last step; t = 19: back to the first step
    return anim.gif(OUT / "anim_gradient_fond.gif", draw, frames=frames, fps=4, hold_last=2.5, size=(720, 420),
                    setup=setup, colors=96)


# ------------------------------------------------------------------ 4. LSTM and GRU side by side (A5-31)
def figure_lstm_gru() -> None:
    fig, (a_l, a_g) = plt.subplots(1, 2, figsize=(10.5, 3.9))
    for ax in (a_l, a_g):
        ax.set_xlim(-0.2, 7.4)
        ax.set_ylim(-0.4, 4.2)
        ax.set_aspect("equal")
        ax.axis("off")
        ax.add_patch(FancyBboxPatch((0.5, 0.3), 6.2, 3.4, boxstyle="round,pad=0.02,rounding_size=0.25", fc="#fafaf8",
                                    ec=GREY, lw=1, zorder=0))

    def gate(ax, x, y, name, role):
        ax.add_patch(plt.Circle((x, y), 0.3, fc="white", ec=BLUE, lw=2.0, zorder=3))
        ax.text(x, y, name, ha="center", va="center", fontsize=11, color=BLUE, fontweight="bold", zorder=4)
        ax.text(x, y - 0.42, role, ha="center", va="top", fontsize=8, color=INK)

    # LSTM: the memory tube, three valves, the candidate
    a_l.set_title("LSTM : une mémoire c, trois portes (f, i, o)", fontsize=10.5)
    a_l.plot([0.0, 7.2], [3.1, 3.1], color=TEAL, lw=6, solid_capstyle="butt", zorder=1)
    a_l.text(0.0, 3.4, "c_(t−1)", fontsize=10, color=TEAL)
    a_l.text(7.2, 3.4, "c_t", fontsize=10, color=TEAL, ha="right")
    gate(a_l, 1.8, 3.1, "f", "")
    a_l.text(1.8, 3.55, "× f (oubli)", fontsize=8, ha="center", color=INK)
    a_l.add_patch(plt.Circle((3.8, 3.1), 0.26, fc="white", ec=INK, lw=1.2, zorder=3))
    a_l.text(3.8, 3.1, "+", ha="center", va="center", fontsize=14, zorder=4)
    rounded(a_l, (2.4, 0.75), 0.9, 0.5, ORANGE)
    a_l.text(2.85, 1.0, "g", ha="center", va="center", color="white", fontsize=11)
    gate(a_l, 3.5, 1.9, "i", "entrée")
    arrow(a_l, (3.0, 1.27), (3.25, 1.7), color=ORANGE)
    arrow(a_l, (3.65, 2.18), (3.78, 2.82), color=ORANGE)
    gate(a_l, 5.6, 1.6, "o", "sortie")
    arrow(a_l, (5.6, 3.05), (5.6, 1.92))
    arrow(a_l, (5.92, 1.6), (7.2, 1.6), lw=2.0)
    a_l.text(7.2, 1.85, "h_t", fontsize=10, ha="right")
    a_l.text(3.6, -0.25, "c_t = f·c_(t−1) + i·g      h_t = o·tanh(c_t)", ha="center", fontsize=9.5, family="monospace")

    # GRU: no tube, the state itself goes through; z mixes old and new, r acts on the candidate
    a_g.set_title("GRU : pas de mémoire séparée, deux portes (r, z)", fontsize=10.5)
    a_g.plot([0.0, 7.2], [3.1, 3.1], color=INK, lw=2.4, solid_capstyle="butt", zorder=1)
    a_g.text(0.0, 3.4, "h_(t−1)", fontsize=10, color=INK)
    a_g.text(7.2, 3.4, "h_t", fontsize=10, color=INK, ha="right")
    gate(a_g, 2.4, 3.1, "z", "")
    a_g.text(2.4, 3.55, "× z (garder)", fontsize=8, ha="center", color=INK)
    a_g.add_patch(plt.Circle((4.6, 3.1), 0.26, fc="white", ec=INK, lw=1.2, zorder=3))
    a_g.text(4.6, 3.1, "+", ha="center", va="center", fontsize=14, zorder=4)
    gate(a_g, 2.0, 1.4, "r", "réinitialisation")
    rounded(a_g, (3.2, 1.15), 0.9, 0.5, ORANGE)
    a_g.text(3.65, 1.4, "n", ha="center", va="center", color="white", fontsize=11)
    arrow(a_g, (2.32, 1.4), (3.18, 1.4), color=BLUE)
    a_g.add_patch(plt.Circle((4.6, 2.05), 0.3, fc="white", ec=BLUE, lw=2.0, zorder=3))
    a_g.text(4.6, 2.05, "1−z", ha="center", va="center", fontsize=8.5, color=BLUE, zorder=4)
    arrow(a_g, (4.12, 1.6), (4.35, 1.85), color=ORANGE)
    arrow(a_g, (4.6, 2.37), (4.6, 2.82), color=ORANGE)
    a_g.text(3.6, -0.25, "h_t = z·h_(t−1) + (1 − z)·n", ha="center", fontsize=9.5, family="monospace")
    fig.text(0.5, 0.04, "z ≈ 1 laisse passer l'état tel quel, comme f ≈ 1 (et i ≈ 0) laisse passer la mémoire du LSTM",
             ha="center", fontsize=10, color=TEAL, fontweight="bold")
    save(fig, "lstm_gru.png")


# ------------------------------------------------------------------ 5. train / validation / test windows (A5-29)
def _timeline(ax, windows, labelled: bool) -> None:
    periods = [(0, 30, BLUE, "entraînement"), (30, 40, TEAL, "validation"), (40, 50, ORANGE, "test")]
    for a, b, color, name in periods:
        ax.add_patch(Rectangle((a, 0), b - a, 0.6, fc=color, ec="white", lw=1, alpha=0.85))
        ax.text((a + b) / 2, 0.3, name, ha="center", va="center", color="white", fontsize=9.5, fontweight="bold")
    for k in range(0, 51, 10):
        ax.text(k, -0.25, str(k), ha="center", va="top", fontsize=8, color=MUTED)
    for row, (start, width, target, verdict, tag) in enumerate(windows, start=1):
        y = 0.9 + 0.75 * row
        ax.add_patch(Rectangle((start, y), width, 0.45, fc="white", ec=INK, lw=1.2))
        ax.text(start + width / 2, y + 0.225, "fenêtre", ha="center", va="center", fontsize=8.5)
        ax.add_patch(Rectangle((target, y), 1, 0.45, fc=INK, ec=INK))
        ax.plot([start + width, target], [y + 0.225, y + 0.225], color=MUTED, lw=0.8, ls=":")
        ax.text(target + 1.4, y + 0.225, "cible", fontsize=8, va="center", color=INK)
        if labelled:
            ax.text(52.5, y + 0.225, verdict, fontsize=9, va="center", color=INK)
            if "fuite" in verdict:
                ax.plot([start - 0.5, target + 1.5], [y - 0.05, y + 0.5], color=wbplot.BAD, lw=2)
        else:
            ax.text(-1.5, y + 0.225, tag, fontsize=11, va="center", ha="right", fontweight="bold")
    ax.set_xlim(-3, 75 if labelled else 52)
    ax.set_ylim(-0.6, 0.9 + 0.75 * (len(windows) + 1))
    ax.axis("off")


WINDOWS_FRISE = [(8, 10, 20, "✓ entraînement : entrée et cible avant la validation", "1"),   # horizon 3 pas
                 (34, 10, 46, "✓ test : son entrée lit la fin de la validation, du passé connu", "2"),
                 (21, 10, 33, "✗ entraînement, mais sa cible tombe dans la validation : fuite", "3")]


def figure_frise() -> None:
    fig, ax = plt.subplots(figsize=(10.5, 2.9))
    _timeline(ax, WINDOWS_FRISE, labelled=True)
    ax.set_title("Une série coupée dans le temps : où une fenêtre a le droit de se trouver (horizon : 3 pas)",
                 fontsize=10.5, pad=12)
    save(fig, "frise_series.png")


def figure_anki_fuite() -> None:
    order = [WINDOWS_FRISE[2], WINDOWS_FRISE[0], WINDOWS_FRISE[1]]   # the leak is not always the last one
    windows = [(s, w, t, v, str(k)) for k, (s, w, t, v, _tag) in enumerate(order, start=1)]
    fig, ax = plt.subplots(figsize=(7.5, 2.6))
    _timeline(ax, windows, labelled=False)
    save(fig, "anki_fuite.png")


# ------------------------------------------------------------------ 6. permute against reshape (A5-28)
def figure_permute_reshape() -> None:
    n, t = 2, 3
    cells = [(s, k) for s in range(n) for k in range(t)]          # the memory order of a (N, T, D) tensor
    colors = {0: BLUE, 1: ORANGE}
    fig, axes = plt.subplots(1, 3, figsize=(10.5, 3.0), width_ratios=[3.2, 2.4, 2.4])

    def grid(ax, rows, title, subtitle):
        ax.set_xlim(-0.6, max(len(r) for r in rows) + 0.2)
        ax.set_ylim(len(rows) + 0.2, -0.9)
        ax.axis("off")
        ax.set_title(title, fontsize=10, family="monospace")
        ax.text(0.0, -0.55, subtitle, fontsize=8.5, color=MUTED)
        for i, row in enumerate(rows):
            for j, (s, k) in enumerate(row):
                ax.add_patch(Rectangle((j, i), 0.92, 0.82, fc=colors[s], ec="white", lw=1.5))
                ax.text(j + 0.46, i + 0.41, f"s{s} t{k}", ha="center", va="center", color="white", fontsize=9,
                        fontweight="bold")
            ax.text(-0.15, i + 0.41, f"[{i}]", ha="right", va="center", fontsize=8.5, color=MUTED)

    grid(axes[0], [cells[0:3], cells[3:6]], "x : (N, T, D) = (2, 3, D)", "une ligne par séquence")
    grid(axes[1], [[(0, k), (1, k)] for k in range(t)], "x.permute(1, 0, 2)", "une ligne par pas : juste")
    grid(axes[2], [cells[0:2], cells[2:4], cells[4:6]], "x.reshape(3, 2, D)", "les pas se mélangent : faux")
    fig.suptitle("Même forme (T, N, D), deux résultats : permute échange les axes, reshape relit la mémoire",
                 fontsize=10.5, y=1.06)
    save(fig, "permute_reshape.png")


# ------------------------------------------------------------------ 7. the valves of the flashcard
def figure_anki_vannes() -> None:
    fig, ax = plt.subplots(figsize=(7.5, 3.0))
    ax.set_xlim(-0.2, 10.2)
    ax.set_ylim(0.0, 4.0)
    ax.axis("off")
    ax.add_patch(FancyBboxPatch((0.9, 0.35), 8.0, 3.3, boxstyle="round,pad=0.02,rounding_size=0.25", fc="#fafaf8",
                                ec=GREY, lw=1, zorder=0))
    _tube(ax, 0.0, 10.0, 0.6)
    for x, y, tag in ((2.6, 3.0, "A"), (4.75, 1.95, "B"), (7.0, 1.35, "C")):
        ax.add_patch(plt.Circle((x, y), 0.36, fc="white", ec=INK, lw=1.4, zorder=3))
        ax.text(x, y, tag, ha="center", va="center", fontsize=13, fontweight="bold", zorder=4)
    ax.add_patch(plt.Circle((5.4, 3.0), 0.3, fc="white", ec=INK, lw=1.2, zorder=3))
    ax.text(5.4, 3.0, "+", ha="center", va="center", fontsize=15, zorder=5)
    rounded(ax, (3.6, 0.7), 1.0, 0.55, ORANGE)
    ax.text(4.1, 0.975, "tanh", ha="center", va="center", fontsize=9, color="white")
    arrow(ax, (4.1, 1.27), (4.45, 1.7), color=ORANGE)
    arrow(ax, (5.0, 2.22), (5.3, 2.72), color=ORANGE)
    rounded(ax, (6.55, 2.35), 0.9, 0.42, YELLOW)
    ax.text(7.0, 2.56, "tanh", ha="center", va="center", fontsize=9)
    arrow(ax, (7.0, 2.98), (7.0, 2.79))
    arrow(ax, (7.0, 2.33), (7.0, 1.73))
    arrow(ax, (7.38, 1.35), (8.6, 1.35), lw=2.0)
    save(fig, "anki_vannes.png")


# ------------------------------------------------------------------ 8. two more flashcard images (V6 review)
def figure_anki_deroule() -> None:
    """A recurrent cell unrolled over four steps: the same box each time, the state passed along (no answer)."""
    fig, ax = plt.subplots(figsize=(7.2, 2.6))
    ax.set_xlim(-0.6, 9.4)
    ax.set_ylim(-0.3, 3.4)
    ax.axis("off")
    for s in range(4):
        x = 0.6 + 2.2 * s
        rounded(ax, (x, 1.2), 1.3, 0.7, BLUE)
        ax.text(x + 0.65, 1.55, "cellule", ha="center", va="center", fontsize=9, color="white")
        ax.text(x + 0.65, 0.15, f"x{s + 1}", ha="center", va="center", fontsize=10, color=INK)
        arrow(ax, (x + 0.65, 0.4), (x + 0.65, 1.18))
        ax.text(x + 0.65, 3.0, f"h{s + 1}", ha="center", va="center", fontsize=10, color=TEAL, fontweight="bold")
        arrow(ax, (x + 0.65, 1.92), (x + 0.65, 2.75), color=TEAL)
        arrow(ax, (x - 0.9, 1.55), (x - 0.02, 1.55), color=TEAL)
    ax.text(-0.35, 1.55, "h0", ha="center", va="center", fontsize=10, color=TEAL, fontweight="bold")
    save(fig, "anki_deroule.png")


def figure_anki_gradient() -> None:
    """Two gradients going back 30 steps, log scale, lettered: factors 0,7 (A) and 0,95 (B), no labels."""
    steps = np.arange(0, 31)
    fig, ax = plt.subplots(figsize=(6.0, 2.8))
    for factor, letter, colour, style in ((0.7, "A", BLUE, "-"), (0.95, "B", ORANGE, "--")):
        ax.semilogy(steps, factor ** steps, color=colour, lw=2.2, ls=style)
        ax.text(30.6, factor ** 30, letter, va="center", fontsize=12, fontweight="bold", color=colour)
    ax.set_xlim(0, 32)
    ax.set_ylim(1e-6, 2)
    ax.set_xlabel("pas remontés depuis la sortie")
    ax.set_ylabel("taille du gradient")
    save(fig, "anki_gradient.png")


def main() -> int:
    wbplot.set_style()
    for make in (anim_cellule_scalaire, anim_lstm_portes, anim_gradient_fond):
        print(make())
    figure_lstm_gru()
    figure_frise()
    figure_permute_reshape()
    figure_anki_vannes()
    figure_anki_fuite()
    figure_anki_deroule()
    figure_anki_gradient()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
