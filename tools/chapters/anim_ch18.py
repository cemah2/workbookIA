"""The animations and the new figures of chapter 18 (V5, session 80), called by figures_ch18.py (used by Claude).

- ``anim_retropropagation.gif``: a gradient climbs back up the tiny network X, Y -> A, B -> C, D (A4-01): the forward
  pass lights the nodes in blue, the output deltas appear in orange, the two paths into A then into B add up, each
  edge thickens with its gradient a_i * delta_j, then the eight weights move and the loss drops. The sheet's version
  uses its OWN numbers (input (2 ; -1), label (0 ; 1)), not those of exercise 18.4 (docs/VISUELS.md §4.7: an
  animation never solves an exercise); ``anim_retropropagation_184.gif``, the same animation with the numbers of
  18.4, is shown only in 05_solutions.md, after the learner has done 18.4 by hand.
- ``anim_cuvette.gif``: small steps on the bowl of the squared error for the label (1 ; 0) (A4-10): the point
  (P1, P2) goes down towards the label; on the right, the slice at the current P2 and its tangent, whose slope is
  the delta of the first output, are redrawn at every step; a big step (eta = 1.9) jumps over the bottom.
- ``anim_graphe_calcul.gif``: the computation graph f = (a * b + c) * a, a = 3, b = -1, c = 4 (A4-06): the values
  fill in from left to right, then each node, in reverse topological order, sends its gradient to its parents;
  « += » on a: + 1 then - 3, total - 2.
- ``formes_retropropagation.png``: the shapes cheat-sheet of one dense layer (A4-16): X, W, Z, Delta, dW = X^T Delta,
  db = 1^T Delta, dX = Delta W^T drawn to scale, in the colours of ``passe_avant.png`` (ch. 16).
- ``anki_*.png``: the images of the « image » flashcards (a loss curve that diverges, a plateau, a dead ReLU).
None of them uses the numbers of an exercise of the chapter, except ``anim_retropropagation_184.gif`` (solutions).
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.patches import FancyArrowPatch, Rectangle  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from wb import anim  # noqa: E402
from wb import figures as wbf  # noqa: E402
from wb import plot as wbplot  # noqa: E402

OUT = ROOT / "chapitres" / "ch18_backprop" / "figures"
C = wbplot.CATEGORICAL
INK, MUTED = wbplot.TEXT, wbplot.TEXT_MUTED
FWD, BWD = wbplot.role_color("forward"), wbplot.role_color("backward")
SURFACE = getattr(wbplot, "SURFACE", "#fbfaf7")
save = wbf.saver(OUT)


def num(value: float, digits: int = 4) -> str:
    """A number the French way, without useless zeros: 0,25 ; −1,125 ; 2."""
    text = f"{value:.{digits}f}".rstrip("0").rstrip(".")
    if text in ("-0", ""):
        text = "0"
    return text.replace(".", ",").replace("-", "−")


def par(value: float) -> str:
    """A number between parentheses when it is negative (for products written in full)."""
    return f"({num(value)})" if value < 0 else num(value)


# ===================================================================================== the tiny network
SHEET_NET = dict(x=np.array([2.0, -1.0]), y=np.array([0.0, 1.0]),
                 W1=np.array([[1.0, 0.5], [0.5, -1.0]]), W2=np.array([[0.5, -0.5], [-0.5, 0.5]]), eta=0.1)
EX184_NET = dict(x=np.array([1.0, 2.0]), y=np.array([1.0, 0.0]),
                 W1=np.array([[0.5, 1.0], [-0.5, 0.25]]), W2=np.array([[1.0, -1.0], [0.5, 0.5]]), eta=0.1)

NODES = {"X": (0.9, 4.2), "Y": (0.9, 1.8), "A": (4.7, 4.2), "B": (4.7, 1.8), "C": (8.5, 4.2), "D": (8.5, 1.8)}
R = 0.48
EDGES = [("X", "A", 0, 0, 1), ("Y", "A", 1, 0, 1), ("X", "B", 0, 1, 1), ("Y", "B", 1, 1, 1),
         ("A", "C", 0, 0, 2), ("B", "C", 1, 0, 2), ("A", "D", 0, 1, 2), ("B", "D", 1, 1, 2)]
# where the label of each edge sits (fraction of the way from its source) and its offset
LABEL_AT = {("X", "A"): (0.5, (0, 0.18)), ("Y", "B"): (0.5, (0, -0.42)), ("X", "B"): (0.2, (0.15, 0.02)),
            ("Y", "A"): (0.2, (0.15, -0.18)), ("A", "C"): (0.5, (0, 0.18)), ("B", "D"): (0.5, (0, -0.42)),
            ("A", "D"): (0.25, (0.25, 0.02)), ("B", "C"): (0.25, (0.25, -0.18))}


def tiny_pass(net: dict) -> dict:
    """Forward pass, deltas, gradients, one step and the loss after it (no activation, L = ½ Σ (out − y)²)."""
    x, y, W1, W2, eta = net["x"], net["y"], net["W1"], net["W2"], net["eta"]
    h = x @ W1
    out = h @ W2
    d2 = out - y
    d1 = W2 @ d2
    g1, g2 = np.outer(x, d1), np.outer(h, d2)
    W1n, W2n = W1 - eta * g1, W2 - eta * g2
    out_n = (x @ W1n) @ W2n
    return dict(h=h, out=out, loss=0.5 * float(np.sum(d2 ** 2)), d2=d2, d1=d1, g1=g1, g2=g2, W1n=W1n, W2n=W2n,
                loss_n=0.5 * float(np.sum((out_n - y) ** 2)))


def _edge_points(a: str, b: str, shrink: float = R + 0.04):
    (x0, y0), (x1, y1) = NODES[a], NODES[b]
    d = np.array([x1 - x0, y1 - y0])
    d = d / np.linalg.norm(d)
    return (x0 + shrink * d[0], y0 + shrink * d[1]), (x1 - shrink * d[0], y1 - shrink * d[1])


def _node(ax, name: str, value: str = "", fill: str | None = None, ring: str = MUTED) -> None:
    x, y = NODES[name]
    ax.add_patch(plt.Circle((x, y), R, facecolor=fill or SURFACE, edgecolor=ring, lw=2, zorder=4))
    ax.text(x, y + (0.13 if value else 0), name, ha="center", va="center", fontsize=13, zorder=5,
            color="white" if fill else INK, fontweight="bold")
    if value:
        ax.text(x, y - 0.2, value, ha="center", va="center", fontsize=9.5, zorder=5,
                color="white" if fill else INK, family="monospace")


def anim_backprop(net: dict, name: str, title: str) -> anim.GifInfo:
    """Eight cumulative frames: the network, A and B, C and D with the loss, the output deltas, delta_A, delta_B,
    the gradients on the edges, the step and the new loss (A4-01)."""
    p = tiny_pass(net)
    x, y, W = net["x"], net["y"], {1: net["W1"], 2: net["W2"]}
    Wn = {1: p["W1n"], 2: p["W2n"]}
    G = {1: p["g1"], 2: p["g2"]}
    value = {"X": x[0], "Y": x[1], "A": p["h"][0], "B": p["h"][1], "C": p["out"][0], "D": p["out"][1]}
    delta = {"A": p["d1"][0], "B": p["d1"][1], "C": p["d2"][0], "D": p["d2"][1]}
    w = lambda a, b: W[2 if a in "AB" else 1][("XYAB".index(a)) % 2, ("ABCD".index(b)) % 2]   # noqa: E731
    gmax = max(np.abs(p["g1"]).max(), np.abs(p["g2"]).max())
    captions = [
        "un exemple entre en X et Y ; chaque fil porte un poids",
        f"A = {par(x[0])}×{par(w('X', 'A'))} + {par(x[1])}×{par(w('Y', 'A'))} = {num(value['A'])}   "
        f"B = {par(x[0])}×{par(w('X', 'B'))} + {par(x[1])}×{par(w('Y', 'B'))} = {num(value['B'])}",
        f"C = {num(value['C'])}, D = {num(value['D'])} ; cible ({num(y[0])} ; {num(y[1])}) : loss = {num(p['loss'])}",
        f"δ = prédiction − cible :  δC = {num(delta['C'])}   δD = {num(delta['D'])}",
        f"δA = AC·δC + AD·δD = {par(w('A', 'C'))}×{par(delta['C'])} + {par(w('A', 'D'))}×{par(delta['D'])}"
        f" = {num(delta['A'])}",
        f"δB = BC·δC + BD·δD = {par(w('B', 'C'))}×{par(delta['C'])} + {par(w('B', 'D'))}×{par(delta['D'])}"
        f" = {num(delta['B'])}",
        "gradient d'un poids = (sortie de départ) × (delta d'arrivée) ; épaisseur ∝ |gradient|",
        f"w ← w − {num(net['eta'])} × gradient, les huit à la fois : loss {num(p['loss'])} → {num(p['loss_n'])}",
    ]

    def setup(fig):
        fig.set_layout_engine("none")
        return fig.add_axes([0, 0, 1, 1])

    def draw(ax, t):
        ax.set_xlim(0, 10.8)
        ax.set_ylim(0, 6.0)
        ax.axis("off")
        ax.text(0.25, 5.72, title, fontsize=11.5, fontweight="bold", va="top")
        ax.text(0.25, 5.3, "aller en bleu, retour en orange", fontsize=9.5, color=MUTED, va="top")
        # the edges: grey weights, then (t ≥ 6) thickened by the gradient, (t = 7) the new weights
        for a, b, i, j, layer in EDGES:
            start, end = _edge_points(a, b)
            g = G[layer][i, j]
            if t >= 6:
                lw = 1.2 + 6.5 * abs(g) / gmax
                ax.add_patch(FancyArrowPatch(start, end, arrowstyle="-", color=BWD, lw=lw, alpha=0.55, zorder=1))
            else:
                ax.add_patch(FancyArrowPatch(start, end, arrowstyle="-|>", mutation_scale=11,
                                             color=FWD if (t >= 1 and layer == 1) or (t >= 2 and layer == 2) else MUTED,
                                             lw=1.4, zorder=1))
            frac, (dx, dy) = LABEL_AT[(a, b)]
            lx = start[0] + (end[0] - start[0]) * frac + dx
            ly = start[1] + (end[1] - start[1]) * frac + dy
            if t < 6:
                text, color = num(W[layer][i, j]), INK
            elif t == 6:
                text, color = f"g = {num(g)}", BWD
            else:
                text, color = f"{num(W[layer][i, j])}→{num(Wn[layer][i, j], 3)}", BWD
            ax.text(lx, ly, text, ha="center", va="bottom", fontsize=8.5, color=color, family="monospace",
                    zorder=6, bbox=dict(boxstyle="round,pad=0.12", fc="white", ec="none", alpha=0.85))
        # the backward arrows into A (t = 4) and B (t = 5), drawn below the edges
        for target, t_on in (("A", 4), ("B", 5)):
            if t == t_on:
                for src in ("C", "D"):
                    (x0, y0), (x1, y1) = NODES[src], NODES[target]
                    off = 0.28 if src == "C" else -0.28
                    ax.add_patch(FancyArrowPatch((x0 - 0.55, y0 + off * 0.6), (x1 + 0.6, y1 + off * 0.6),
                                                 arrowstyle="-|>", mutation_scale=16, color=BWD, lw=2.6, zorder=3,
                                                 connectionstyle="arc3,rad=0.12"))
        # the nodes
        for nm in "XY":
            _node(ax, nm, num(value[nm]), fill=FWD)
        for nm in "AB":
            _node(ax, nm, num(value[nm]) if t >= 1 else "", fill=FWD if t >= 1 else None)
        for nm in "CD":
            _node(ax, nm, num(value[nm]) if t >= 2 else "", fill=FWD if t >= 2 else None)
        # deltas under the nodes (orange)
        shown = {"C": 3, "D": 3, "A": 4, "B": 5}
        for nm, t_on in shown.items():
            if t >= t_on:
                xn, yn = NODES[nm]
                ax.text(xn, yn - R - 0.16, f"δ{nm} = {num(delta[nm])}", ha="center", va="top", fontsize=10,
                        color=BWD, fontweight="bold", family="monospace", zorder=6)
        # targets and loss on the right
        if t >= 2:
            for nm, target in (("C", y[0]), ("D", y[1])):
                xn, yn = NODES[nm]
                ax.text(xn + 0.62, yn, f"cible\n{num(target)}", va="center", fontsize=9.5,
                        color=wbplot.role_color("target"))
            loss_text = f"loss = {num(p['loss'])}" if t < 7 else f"loss : {num(p['loss'])} → {num(p['loss_n'])}"
            ax.text(10.6, 5.3, loss_text, ha="right", va="top", fontsize=10.5, fontweight="bold",
                    color=wbplot.GOOD if t == 7 else INK, family="monospace")
        ax.text(5.4, 0.3, captions[t], ha="center", va="center", fontsize=9.3, family="monospace", color=INK)
        ax.text(10.6, 5.72, f"étape {t + 1}/8", ha="right", va="top", fontsize=9.5, color=MUTED, family="monospace")

    return anim.gif(OUT / name, draw, frames=8, fps=0.9, hold_last=3.0, size=(720, 400), setup=setup)


# ===================================================================================== the bowl and its slices
def anim_bowl() -> anim.GifInfo:
    """Small steps (eta = 0,3) on L = ½((P1 − 1)² + P2²), from the outputs (−0,3 ; 0,6); on the right, the slice at
    the current P2 and its tangent, whose slope is delta_1, and the minimum of that slice, which is not 0 (A4-10).
    The big steps are left to the lr_explorer manipulation of the notebook (a second path hid the first one)."""
    target = np.array([1.0, 0.0])
    start = np.array([-0.3, 0.6])
    small = 0.3
    n = 9
    path_s = [target + (1 - small) ** k * (start - target) for k in range(n + 1)]
    g1, g2 = np.linspace(-1.2, 2.6, 200), np.linspace(-0.9, 1.5, 160)
    P1, P2 = np.meshgrid(g1, g2)
    L = 0.5 * ((P1 - target[0]) ** 2 + (P2 - target[1]) ** 2)

    def setup(fig):
        fig.set_layout_engine("none")
        return fig.add_axes([0.1, 0.24, 0.4, 0.64]), fig.add_axes([0.61, 0.24, 0.37, 0.64])

    def draw(axes, t):
        a, b = axes
        a.set_xlim(-1.2, 2.6)
        a.set_ylim(-0.9, 1.5)
        a.contour(P1, P2, L, levels=[0.05, 0.15, 0.3, 0.5, 0.8, 1.2, 1.7], colors=[MUTED], linewidths=0.8)
        a.plot([target[0]], [target[1]], marker="*", ms=15, color=wbplot.role_color("target"), zorder=5)
        a.text(target[0] + 0.08, target[1] - 0.2, "cible (1 ; 0)", fontsize=8.5, color=wbplot.role_color("target"))
        ps = np.array(path_s[:t + 1])
        a.plot(ps[:, 0], ps[:, 1], "o-", color=BWD, ms=5, lw=1.4, label=f"petits pas, η = {num(small)}")
        a.axhline(ps[-1, 1], color=BWD, lw=0.8, ls=":")
        a.set_xlabel("sortie P1")
        a.set_ylabel("sortie P2")
        a.set_title("la cuvette, vue de dessus", fontsize=10.5)
        a.legend(fontsize=8, loc="upper right", framealpha=0.95)
        # the slice at the current P2 of the small steps
        p1, p2 = ps[-1]
        xs = np.linspace(-1.2, 2.6, 200)
        curve = 0.5 * ((xs - target[0]) ** 2 + (p2 - target[1]) ** 2)
        here = 0.5 * ((p1 - target[0]) ** 2 + (p2 - target[1]) ** 2)
        slope = p1 - target[0]
        b.set_xlim(-1.2, 2.6)
        b.set_ylim(-0.1, 1.6)
        b.plot(xs, curve, color=FWD, lw=2)
        b.plot(xs, here + slope * (xs - p1), "--", color=MUTED, lw=1.2)
        b.plot([p1], [here], "o", color=BWD, ms=9, zorder=5)
        b.plot([target[0]], [0.5 * p2 ** 2], "v", color=FWD, ms=7, zorder=5)
        b.annotate("min de la tranche", (target[0], 0.5 * p2 ** 2), xytext=(1.35, 0.55), fontsize=8, color=FWD,
                   arrowprops=dict(arrowstyle="-", color=FWD, lw=0.8))
        b.set_xlabel(f"sortie P1 (P2 fixée à {num(p2, 2)})")
        b.set_ylabel("loss L")
        b.set_title("la tranche à P2 actuel et sa tangente", fontsize=10.5)
        b.text(0.03, 0.96, f"pas {t}\npente = δ₁ = {num(slope, 3)}\nδ₂ = {num(p2 - target[1], 3)}",
               transform=b.transAxes, va="top", fontsize=9, family="monospace")
        b.figure.text(0.5, 0.03, "à chaque pas, les deux deltas changent : la tranche et sa pente aussi",
                      ha="center", fontsize=9.5, family="monospace", color=INK)

    return anim.gif(OUT / "anim_cuvette.gif", draw, frames=n + 1, fps=1.6, hold_last=2.5, size=(720, 340),
                    setup=setup)


# ===================================================================================== the computation graph
GRAPH_NODES = {"a": (1.0, 4.0), "b": (1.0, 2.4), "c": (1.0, 0.9), "d": (4.6, 3.1), "e": (7.4, 1.8), "f": (9.9, 3.1)}
GRAPH_EDGES = [("a", "d"), ("b", "d"), ("d", "e"), ("c", "e"), ("e", "f"), ("a", "f")]


def anim_graph() -> anim.GifInfo:
    """f = e × a, e = d + c, d = a × b at a = 3, b = −1, c = 4: values (frames 0-3), f.grad = 1 (4), then f, e, d
    send their gradients in reverse topological order (5-7), a accumulates + 1 then − 3 (A4-06)."""
    vals = {"a": 3.0, "b": -1.0, "c": 4.0}
    vals["d"] = vals["a"] * vals["b"]
    vals["e"] = vals["d"] + vals["c"]
    vals["f"] = vals["e"] * vals["a"]
    formula = {"d": "d = a × b", "e": "e = d + c", "f": "f = e × a"}
    # gradients after each backward step (frame index -> dict)
    grads = [{}] * 5
    g4 = {"f": 1.0}
    g5 = dict(g4, e=vals["a"] * 1.0, a=vals["e"] * 1.0)                 # f = e × a
    g6 = dict(g5, d=g5["e"], c=g5["e"])                                 # e = d + c
    g7 = dict(g6, a=g6["a"] + vals["b"] * g6["d"], b=vals["a"] * g6["d"])   # d = a × b
    grads = [{}, {}, {}, {}, g4, g5, g6, g7]
    sending = {5: ("f", [("e", f"a·1 = {num(g5['e'])}"), ("a", f"e·1 = +{num(g5['a'])}")]),
               6: ("e", [("d", f"+{num(g6['d'])}"), ("c", f"+{num(g6['c'])}")]),
               7: ("d", [("a", f"b·3 = {num(vals['b'] * g6['d'])}"), ("b", f"a·3 = +{num(g7['b'])}")])}
    lines = ["les feuilles : a = 3, b = −1, c = 4",
             "aller : d = a × b = −3", "aller : e = d + c = 1", "aller : f = e × a = 3",
             "f.backward() : f.grad = 1, puis l'ordre topologique inverse f, e, d",
             "f = e × a : e.grad += a·f.grad = 3 ; a.grad += e·f.grad = 1",
             "e = d + c : d.grad += e.grad ; c.grad += e.grad",
             "d = a × b : a.grad += b·d.grad = −3 → a.grad = 1 − 3 = −2"]
    code = ["a, b, c = Value(3), Value(-1), Value(4)", "d = a * b", "e = d + c", "f = e * a", "f.backward()",
            "# f._backward()", "# e._backward()", "# d._backward()"]

    def setup(fig):
        fig.set_layout_engine("none")
        return fig.add_axes([0, 0, 1, 1])

    def draw(ax, t):
        ax.set_xlim(0, 10.8)
        ax.set_ylim(-0.6, 5.6)
        ax.axis("off")
        ax.text(0.2, 5.5, "Le graphe de calcul de f = (a × b + c) × a", fontsize=11.5, fontweight="bold", va="top")
        known = {"a", "b", "c"} | ({"d"} if t >= 1 else set()) | ({"e"} if t >= 2 else set()) | ({"f"} if t >= 3 else set())
        for s, d in GRAPH_EDGES:
            (x0, y0), (x1, y1) = GRAPH_NODES[s], GRAPH_NODES[d]
            v = np.array([x1 - x0, y1 - y0])
            v = v / np.linalg.norm(v)
            ax.add_patch(FancyArrowPatch((x0 + 0.62 * v[0], y0 + 0.42 * v[1]), (x1 - 0.75 * v[0], y1 - 0.42 * v[1]),
                                         arrowstyle="-|>", mutation_scale=11,
                                         color=FWD if d in known else MUTED, lw=1.3, zorder=1,
                                         connectionstyle="arc3,rad=-0.25" if (s, d) == ("a", "f") else "arc3"))
        if t in sending:
            src, targets = sending[t]
            for dst, label in targets:
                (x0, y0), (x1, y1) = GRAPH_NODES[src], GRAPH_NODES[dst]
                if (src, dst) == ("f", "a"):
                    a0, a1, rad = (x0 - 0.3, y0 + 0.42), (x1 + 0.4, y1 + 0.42), 0.16
                    mx, my = 5.4, 4.62
                else:
                    a0, a1, rad = (x0 - 0.5, y0 - 0.42), (x1 + 0.5, y1 - 0.42), 0.25
                    mx, my = x1 + 1.25, y1 + (0.6 if dst == "c" else -0.75)
                ax.add_patch(FancyArrowPatch(a0, a1, arrowstyle="-|>", mutation_scale=15, color=BWD, lw=2.4,
                                             zorder=3, connectionstyle=f"arc3,rad={rad}"))
                ax.text(mx, my, label, ha="center", fontsize=9, color=BWD, fontweight="bold", family="monospace",
                        bbox=dict(boxstyle="round,pad=0.12", fc="white", ec="none", alpha=0.9), zorder=6)
        g = grads[t]
        for nm, (x, y) in GRAPH_NODES.items():
            active = t in sending and nm == sending[t][0]
            ax.add_patch(Rectangle((x - 0.68, y - 0.4), 1.36, 0.8, facecolor=FWD if nm in known else SURFACE,
                                   edgecolor=BWD if active else MUTED, lw=3 if active else 1.5, zorder=4))
            label = f"{formula.get(nm, nm)}" if nm in formula else nm
            ax.text(x, y + 0.14, f"{nm} = {num(vals[nm])}" if nm in known else label, ha="center", va="center",
                    fontsize=10, color="white" if nm in known else INK, zorder=5, family="monospace")
            if nm in g:
                ax.text(x, y - 0.17, f"grad {num(g[nm])}", ha="center", va="center", fontsize=9.5, zorder=5,
                        color="white", fontweight="bold", family="monospace")
            if nm in formula and nm in known:
                ax.text(x, y + 0.58, formula[nm], ha="center", fontsize=8.5, color=MUTED, family="monospace")
        ax.text(0.2, 0.05, lines[t], fontsize=9.5, family="monospace", color=INK, va="center")
        ax.text(0.2, -0.38, ">>> " + code[t], fontsize=9.5, family="monospace", color=MUTED, va="center")
        if t == 7:
            ax.text(10.6, 5.5, "df/da = −2, df/db = 9, df/dc = 3", fontsize=10, ha="right", va="top",
                    color=wbplot.GOOD, fontweight="bold", family="monospace")

    return anim.gif(OUT / "anim_graphe_calcul.gif", draw, frames=8, fps=1.0, hold_last=3.0, size=(720, 380),
                    setup=setup)


# ===================================================================================== the shapes cheat-sheet
def fig_shapes() -> None:
    """One dense layer for a batch of n = 6 examples, n_in = 4, n_out = 3: every block drawn to scale (A4-16)."""
    n, n_in, n_out = 6, 4, 3
    s = 0.5                                     # one cell, in data units
    colors = {"X": C[0], "W": C[1], "Z": C[2], "D": C[1]}
    fig, ax = plt.subplots(figsize=(10.5, 5.6))
    ax.set_xlim(0, 29.6)
    ax.set_ylim(-1.6, 14.2)
    ax.set_aspect("equal")
    ax.axis("off")

    def block(x, y, rows, cols, color, label, sub, hatch=None):
        ax.add_patch(Rectangle((x, y - rows * s), cols * s, rows * s, facecolor=color, alpha=0.3, edgecolor=color,
                               lw=1.5, hatch=hatch))
        for r in range(1, rows):
            ax.plot([x, x + cols * s], [y - r * s] * 2, color=color, lw=0.4, alpha=0.6)
        for c in range(1, cols):
            ax.plot([x + c * s] * 2, [y, y - rows * s], color=color, lw=0.4, alpha=0.6)
        ax.text(x + cols * s / 2, y + 0.25, label, ha="center", va="bottom", fontsize=11, fontweight="bold")
        ax.text(x + cols * s / 2, y - rows * s - 0.2, sub, ha="center", va="top", fontsize=8.5, color=MUTED)
        return x + cols * s

    def sym(x, y, text):
        ax.text(x, y, text, ha="center", va="center", fontsize=15)

    # row 1: the forward pass
    top = 12.6
    ax.text(0.2, top + 1.0, "aller", fontsize=11, color=FWD, fontweight="bold")
    e = block(1.2, top, n, n_in, colors["X"], "X", "(n, n_in)")
    sym(e + 0.7, top - n * s / 2, "@")
    e = block(e + 1.4, top - (n - n_in) * s / 2, n_in, n_out, colors["W"], "W", "(n_in, n_out)")
    sym(e + 0.7, top - n * s / 2, "+")
    e = block(e + 1.4, top - (n - 1) * s / 2, 1, n_out, C[3], "b", "(n_out,)\nrecopié")
    sym(e + 0.7, top - n * s / 2, "=")
    e = block(e + 1.4, top, n, n_out, colors["Z"], "Z", "(n, n_out)")
    ax.text(e + 1.0, top - n * s / 2, "Z = XW + b ; A = f(Z)\nune ligne par exemple,\nune colonne par neurone",
            va="center", fontsize=9.5, color=INK)
    # row 2: the backward pass, three products
    y2 = 5.4
    ax.text(0.2, y2 + 1.9, "retour", fontsize=11, color=BWD, fontweight="bold")
    ax.text(2.6, y2 + 1.9, "Δ = ∂L/∂Z (hachuré), même forme que Z ; chaque gradient a la forme de son tableau",
            fontsize=9.5, color=MUTED)
    # dW = X^T Delta
    x0 = 1.2
    e = block(x0, y2, n_in, n, colors["X"], "Xᵀ", "(n_in, n)")
    sym(e + 0.55, y2 - n_in * s / 2, "@")
    e = block(e + 1.1, y2, n, n_out, colors["D"], "Δ", "(n, n_out)", hatch="//")
    sym(e + 0.55, y2 - n_in * s / 2, "=")
    e = block(e + 1.1, y2, n_in, n_out, colors["W"], "dW", "comme W")
    # db = 1^T Delta
    x1 = e + 1.6
    e = block(x1, y2, 1, n, MUTED, "1ᵀ", "(1, n)")
    sym(e + 0.55, y2 - 0.5 * s, "@")
    e = block(e + 1.1, y2, n, n_out, colors["D"], "Δ", "(n, n_out)", hatch="//")
    sym(e + 0.55, y2 - 0.5 * s, "=")
    e = block(e + 1.1, y2, 1, n_out, C[3], "db", "comme b")
    # dX = Delta W^T
    x2 = e + 1.6
    e = block(x2, y2, n, n_out, colors["D"], "Δ", "(n, n_out)", hatch="//")
    sym(e + 0.55, y2 - n * s / 2, "@")
    e = block(e + 1.1, y2, n_out, n_in, colors["W"], "Wᵀ", "(n_out, n_in)")
    sym(e + 0.55, y2 - n * s / 2, "=")
    block(e + 1.1, y2, n, n_in, colors["X"], "dX", "comme X")
    ax.text(14.8, -1.1, "dW = XᵀΔ  ·  db = somme des lignes de Δ  ·  dX = ΔWᵀ, puis × f′(Z) de la couche d'avant",
            ha="center", fontsize=9.5, family="monospace", color=INK)
    fig.suptitle("Les formes dictent les formules : une couche dense, n = 6 exemples, n_in = 4, n_out = 3",
                 fontweight="bold", fontsize=11.5)
    save(fig, "formes_retropropagation.png")


# ===================================================================================== Anki images
def anki_images() -> None:
    """Three images without caption for the « image » flashcards: a loss that blows up, a plateau, a dead ReLU."""
    rng = np.random.default_rng(18)
    epochs = np.arange(60)
    fig, ax = plt.subplots(figsize=(4.2, 3.0))
    loss = 0.7 * np.exp(0.09 * epochs) * (1 + 0.25 * np.sin(1.9 * epochs)) + 0.02 * rng.normal(size=60)
    ax.plot(epochs, loss, color=C[0], lw=1.8)
    ax.set_yscale("log")
    ax.set_xlabel("epoch")
    ax.set_ylabel("loss d'entraînement")
    save(fig, "anki_courbe_divergence.png")
    fig, ax = plt.subplots(figsize=(4.2, 3.0))
    loss = 0.69 - 0.02 * np.tanh(epochs / 5) - 0.55 / (1 + np.exp(-(epochs - 38) / 2.5)) + 0.004 * rng.normal(size=60)
    ax.plot(epochs, loss, color=C[0], lw=1.8)
    ax.set_ylim(0, 0.8)
    ax.set_xlabel("epoch")
    ax.set_ylabel("loss d'entraînement")
    save(fig, "anki_courbe_plateau.png")
    fig, ax = plt.subplots(figsize=(4.2, 3.0))
    z = rng.normal(-2.6, 0.6, 3000)
    ax.hist(z, bins=np.linspace(-5, 2, 50), color=C[0], alpha=0.7)
    ax.axvline(0, color=INK, lw=1)
    ax.set_xlabel("pré-activation z d'un neurone ReLU (un batch)")
    ax.set_ylabel("exemples")
    save(fig, "anki_relu_morte.png")


def main() -> None:
    anim_backprop(SHEET_NET, "anim_retropropagation.gif", "Un gradient remonte le réseau")
    anim_backprop(EX184_NET, "anim_retropropagation_184.gif", "Ex 18.4 : ton calcul, animé")
    anim_bowl()
    anim_graph()
    fig_shapes()
    anki_images()


if __name__ == "__main__":
    wbplot.set_style()
    main()
