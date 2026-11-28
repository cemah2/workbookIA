#!/usr/bin/env python
"""Draw the figures of the course sheet of chapter 6 (used by Claude).

    python tools/chapters/figures_ch06.py

Writes small PNG files (and one GIF) into chapitres/ch06_information/figures/. Every figure
is computed (never copied from the book): the map of the chapter, the surprise -log2(p) and
the entropy of a coin, the word WATSON in Morse and in a fixed-length code, a Huffman tree
for a toy alphabet and the animation of its construction (anim_huffman.gif, A1-50), the
terms of a cross-entropy and of the two KL divergences for two small distributions, the
scale nats / bits / perplexity (A1-52), the bits per letter that context saves on the
French text of Verne, and two flashcard images (anki_*.png). None of them uses the numbers
of an exercise (the exercises use Holmes, or Verne coded with the letters of Holmes).
The helpers come from ``wb.figures`` (A0-47); deterministic: two runs give the same bytes.
"""

from __future__ import annotations

import heapq
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch, Rectangle  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from wb import anim  # noqa: E402
from wb import datasets  # noqa: E402
from wb import figures as wbf  # noqa: E402
from wb import plot as wbplot  # noqa: E402
from wb.figures import fr  # noqa: E402

OUT = ROOT / "chapitres" / "ch06_information" / "figures"
C = wbplot.CATEGORICAL
MUTED = wbplot.TEXT_MUTED
save = wbf.saver(OUT)
LETTERS = "abcdefghijklmnopqrstuvwxyz"
MORSE = dict(a=".-", b="-...", c="-.-.", d="-..", e=".", f="..-.", g="--.", h="....", i="..", j=".---", k="-.-",
             l=".-..", m="--", n="-.", o="---", p=".--.", q="--.-", r=".-.", s="...", t="-", u="..-", v="...-",
             w=".--", x="-..-", y="-.--", z="--..")


def entropy_bits(p) -> float:
    p = np.asarray(p, dtype=float)
    p = p[p > 0]
    return float(-np.sum(p * np.log2(p)))


# ---------------------------------------------------------------------------
def fig_surprise() -> None:
    """Left: the surprise -log2(p). Right: the entropy of a coin as a function of p."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 3.9))
    p = np.linspace(0.005, 1, 400)
    ax1.plot(p, -np.log2(p), color=C[0], lw=2)
    for prob, label in [(1, "1"), (0.5, "1/2"), (0.25, "1/4"), (1 / 16, "1/16")]:
        bits = abs(float(np.log2(prob)))                # abs: p = 1 gives 0, not -0
        ax1.plot(prob, bits, "o", color=C[1])
        ax1.annotate(f"p = {label} : {fr(bits, 0)} bit{'s' if bits > 1 else ''}", (prob, bits),
                     xytext=(8, 6), textcoords="offset points", fontsize=9)
    ax1.set(xlabel="probabilité p de l'événement", ylabel="surprise −log₂ p (bits)", ylim=(-0.3, 7.9),
            title="Plus c'est rare, plus ça informe")
    q = np.linspace(0.0005, 0.9995, 400)
    ax2.plot(q, -(q * np.log2(q) + (1 - q) * np.log2(1 - q)), color=C[0], lw=2)
    ax2.plot(0.5, 1, "o", color=C[1])
    ax2.annotate("maximum : 1 bit (pièce équilibrée)", (0.5, 1), xytext=(14, 4), textcoords="offset points",
                 fontsize=9)
    h25 = entropy_bits([0.25, 0.75])
    ax2.plot(0.25, h25, "o", color=C[2])
    ax2.annotate(f"« rhubarb » 0,25, « sassafras » 0,75 : {fr(h25, 2)} bit", (0.25, h25),
                 xytext=(-10, -34), textcoords="offset points", fontsize=9)
    ax2.set(xlabel="probabilité p de pile", ylabel="entropie de la pièce (bits)", ylim=(0, 1.12),
            title="L'incertitude moyenne d'une pièce")
    fig.tight_layout()
    save(fig, "surprise.png")


def _cell(ax, x, y, text, face, edge="0.35", color="black", size=12, hatch=None) -> None:
    """One square cell of a tape, with a symbol written in it."""
    ax.add_patch(Rectangle((x, y - 0.4), 0.8, 0.8, facecolor=face, edgecolor=edge, lw=1, hatch=hatch))
    if text:
        ax.text(x + 0.4, y, text, ha="center", va="center", fontsize=size, color=color, weight="bold")


def fig_morse() -> None:
    """The word WATSON on two tapes: a 5-digit fixed-length code, and Morse with the silences it needs."""
    word = "watson"
    fixed = {c: format(i, "05b") for i, c in enumerate(LETTERS)}       # a = 00000, b = 00001, ...
    fig, ax = plt.subplots(figsize=(12, 4.4))
    y_fixed, y_morse = 2.6, 0.6
    x = 0.0
    for c in word:                                                    # fixed code: 5 binary digits per letter
        start = x
        for digit in fixed[c]:
            _cell(ax, x, y_fixed, digit, face="#e8eef7")
            x += 0.85
        ax.text((start + x - 0.05) / 2, y_fixed + 0.65, c.upper(), ha="center", fontsize=11)
        x += 0.45                                                     # a gap for the eye only
    x = 0.0
    for k, c in enumerate(word):                                      # Morse: dots, dashes, then a silence
        start = x
        for symbol in MORSE[c]:
            _cell(ax, x, y_morse, "·" if symbol == "." else "−", face="#fde9df", size=16)
            x += 0.85
        ax.text((start + x - 0.05) / 2, y_morse - 0.75, c.upper(), ha="center", fontsize=11)
        if k < len(word) - 1:
            _cell(ax, x, y_morse, "", face="white", edge="0.55", hatch="///")
            x += 0.85
    n_fixed, n_morse = 5 * len(word), sum(len(MORSE[c]) for c in word)
    ax.text(-0.5, y_fixed, f"code fixe\n{n_fixed} symboles", ha="right", va="center", fontsize=10)
    ax.text(-0.5, y_morse, f"Morse\n{n_morse} points et traits\n+ {len(word) - 1} silences (hachurés)", ha="right",
            va="center", fontsize=10)
    ax.text(0, y_fixed - 0.75, "les écarts entre les groupes du code fixe ne servent qu'à la lecture : on lit les "
            "symboles 5 par 5", fontsize=8.5, color="0.35")
    ax.set_xlim(-0.3, 6 * 5 * 0.85 + 6 * 0.45)
    ax.set_ylim(-0.5, 3.5)
    ax.axis("off")
    ax.set_title("WATSON : un code fixe de 5 symboles par lettre, ou le Morse et ses silences")
    save(fig, "morse_fixe.png")


def _huffman_tree(symbols, probs):
    """Huffman merges, kept as a tree: leaves are symbols, nodes are (left, right, weight)."""
    heap = [(p, i, s) for i, (s, p) in enumerate(zip(symbols, probs))]
    heapq.heapify(heap)
    order = len(heap)
    while len(heap) > 1:
        w0, _, t0 = heapq.heappop(heap)
        w1, _, t1 = heapq.heappop(heap)
        heapq.heappush(heap, (w0 + w1, order, (t0, t1, w0 + w1)))
        order += 1
    return heap[0][2]


def fig_huffman() -> None:
    """A Huffman tree for a toy alphabet of six symbols: weights, bits on the edges, codewords at the leaves."""
    symbols = ["A", "B", "C", "D", "E", "F"]
    probs = [0.32, 0.26, 0.17, 0.12, 0.08, 0.05]
    weight = dict(zip(symbols, probs))
    tree = _huffman_tree(symbols, probs)
    positions, codes = {}, {}
    leaves = []

    spacing = 1.7                                       # room for two lines of text under each leaf

    def walk(node, depth, prefix):
        if isinstance(node, str):
            leaves.append(node)
            positions[id(node), node] = (spacing * (len(leaves) - 1), -depth)
            codes[node] = prefix
            return spacing * (len(leaves) - 1)
        left = walk(node[0], depth + 1, prefix + "0")
        right = walk(node[1], depth + 1, prefix + "1")
        positions[id(node), None] = ((left + right) / 2, -depth)
        node_x = (left + right) / 2
        return node_x

    def x_of(node):
        if isinstance(node, str):
            return positions[id(node), node][0]
        return positions[id(node), None][0]

    walk(tree, 0, "")
    fig, ax = plt.subplots(figsize=(8.5, 5.2))

    def draw(node, depth):
        x, y = x_of(node), -depth
        if isinstance(node, str):
            ax.add_patch(Circle((x, y), 0.3, color=C[0]))
            ax.text(x, y, node, ha="center", va="center", color="white", fontsize=11, weight="bold")
            ax.text(x, y - 0.55, f"p = {fr(weight[node], 2)}\n{codes[node]}", ha="center", va="top", fontsize=9)
            return
        ax.add_patch(Circle((x, y), 0.3, color="0.85"))
        ax.text(x, y, fr(node[2], 2), ha="center", va="center", fontsize=8)
        for child, bit in ((node[0], "0"), (node[1], "1")):
            cx, cy = x_of(child), -(depth + 1)
            ax.plot([x, cx], [y - 0.3, cy + 0.3], color="0.4", lw=1)
            ax.text((x + cx) / 2 + (-0.12 if bit == "0" else 0.12), (y + cy) / 2, bit, color=C[1],
                    ha="center", va="center", fontsize=10, weight="bold")
            draw(child, depth + 1)

    draw(tree, 0)
    mean = sum(weight[s] * len(codes[s]) for s in symbols)
    ax.set_xlim(-0.9, spacing * (len(symbols) - 1) + 0.9)
    ax.set_ylim(-max(len(c) for c in codes.values()) - 1.4, 0.6)
    ax.set_aspect("equal")
    ax.axis("off")
    ax.set_title(f"Code de Huffman de six symboles\nlongueur moyenne {fr(mean, 2)} bits, "
                 f"entropie {fr(entropy_bits(probs), 2)} bits, code fixe 3 bits", fontsize=11)
    save(fig, "huffman_arbre.png")


def fig_cross_entropy() -> None:
    """Two distributions on four outcomes: the terms of KL(p || q) and of KL(q || p)."""
    outcomes = ["sec", "bruine", "averse", "orage"]
    p = np.array([0.8, 0.15, 0.04, 0.01])       # the weather of a dry town (the data)
    q = np.array([0.3, 0.3, 0.25, 0.15])        # the weather of a rainy town (the code)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 3.7))
    x = np.arange(len(outcomes))
    ax1.bar(x - 0.2, p, width=0.4, color=C[0], label="p : la ville sèche (les données)")
    ax1.bar(x + 0.2, q, width=0.4, color=C[1], label="q : la ville pluvieuse (le code)")
    ax1.set_xticks(x)
    ax1.set_xticklabels(outcomes)
    ax1.set(ylabel="probabilité", title="Deux distributions du temps qu'il fait")
    ax1.legend(fontsize=8)
    forward = p * np.log2(p / q)
    backward = q * np.log2(q / p)
    ax2.bar(x - 0.2, forward, width=0.4, color=C[0],
            label=f"KL(p ‖ q) = {fr(forward.sum(), 2)} bit : p envoyé avec le code de q")
    ax2.bar(x + 0.2, backward, width=0.4, color=C[1],
            label=f"KL(q ‖ p) = {fr(backward.sum(), 2)} bit : q envoyé avec le code de p")
    ax2.axhline(0, color="black", lw=0.8)
    ax2.set_xticks(x)
    ax2.set_xticklabels(outcomes)
    ax2.set(ylabel="contribution de chaque issue (bits)", title="Chaque issue pèse selon la PREMIÈRE distribution")
    ax2.legend(fontsize=8, loc="upper right")
    fig.tight_layout()
    save(fig, "cross_entropie.png")


def fig_context() -> None:
    """Bits per letter that 1, 2 or 3 letters of context save on the second half of Verne (models learned on the first)."""
    text = "".join(ch for ch in datasets.load_verne().lower() if "a" <= ch <= "z")
    index = np.frombuffer(text.encode("ascii"), dtype=np.uint8) - ord("a")
    half = len(index) // 2
    train, test = index[:half], index[half:]

    def mean_surprise(n: int) -> float:
        """Laplace-smoothed n-gram model (n = 1: no context), judged on the test half."""
        counts = np.ones((26,) * n)
        np.add.at(counts, tuple(train[k:len(train) - n + 1 + k] for k in range(n)), 1)
        probs = counts / counts.sum(axis=-1, keepdims=True)
        return float(np.mean(-np.log2(probs[tuple(test[k:len(test) - n + 1 + k] for k in range(n))])))

    base = mean_surprise(1)
    gains = {f"{n - 1} lettre{'s' if n > 2 else ''} de contexte": base - mean_surprise(n) for n in (2, 3, 4)}
    fig, ax = plt.subplots(figsize=(7.5, 3.4))
    bars = ax.bar(range(len(gains)), list(gains.values()), color=C[0], width=0.55)
    for bar, value in zip(bars, gains.values()):
        ax.text(bar.get_x() + bar.get_width() / 2, value + 0.03, fr(value, 2), ha="center", fontsize=9)
    ax.set_xticks(range(len(gains)))
    ax.set_xticklabels(list(gains), fontsize=9)
    ax.set(ylabel="bits gagnés par lettre", ylim=(0, 1.35),
           title="Verne : ce que le contexte fait gagner, par rapport à un modèle qui l'ignore")
    save(fig, "contexte.png")


# ---------------------------------------------------------------------------
def _box(ax, x, y, w, h, text, face, size=9.5, color="black", weight="normal"):
    ax.add_patch(FancyBboxPatch((x - w / 2, y - h / 2), w, h, boxstyle="round,pad=0.02,rounding_size=0.12",
                                facecolor=face, edgecolor="0.4", lw=1))
    ax.text(x, y, text, ha="center", va="center", fontsize=size, color=color, weight=weight)


def _arrow(ax, x0, y0, x1, y1, text="", color="0.3"):
    ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle="-|>", mutation_scale=12, color=color, lw=1.2))
    if text:
        ax.text((x0 + x1) / 2, (y0 + y1) / 2 + 0.22, text, ha="center", va="bottom", fontsize=8, color=MUTED)


def fig_map() -> None:
    """The map of the chapter: one event -> its surprise -> the mean surprise of a source (entropy) -> the cost
    of a code made for another distribution (cross-entropy) -> the extra cost (KL); below, what ML does with it."""
    fig, ax = plt.subplots(figsize=(wbf.WIDTHS[2], 4.2))
    ax.set_xlim(0, 12)
    ax.set_ylim(0, 4.2)
    ax.axis("off")
    light = ["#e8eef7", "#fde9df", "#e2f5ee", "#fdf2d7"]
    xs = [1.3, 3.75, 6.2, 8.65, 10.9]
    w, y = 2.15, 3.0
    _box(ax, xs[0], y, w, 1.1, "un événement\nde probabilité p", light[0], size=9.5)
    _box(ax, xs[1], y, w, 1.1, "sa surprise\n−log₂ p  (en bits)", light[0], size=9.5, weight="bold")
    _box(ax, xs[2], y, w, 1.1, "la surprise moyenne\nd'une source :\nentropie H(p)", light[2], size=9.5, weight="bold")
    _box(ax, xs[3], y, w, 1.1, "envoyée avec un code\nfait pour q :\ncross-entropy H(p, q)", light[1], size=9.5,
         weight="bold")
    _box(ax, xs[4], y, 1.7, 1.1, "le surcoût :\nKL(p ‖ q)", light[3], size=9.5, weight="bold")
    labels = ["§6.4", "§6.7 : la moyenne", "§6.8 : le mauvais code", "§6.9"]
    for a, text in zip(range(4), labels):
        x0, x1 = xs[a] + w / 2 + 0.02, xs[a + 1] - (w / 2 if a < 3 else 0.85) - 0.02
        _arrow(ax, x0, y, x1, y)
        ax.text((x0 + x1) / 2, y + 0.62, text, ha="center", va="bottom", fontsize=8, color=MUTED)
    yb = 0.8
    _box(ax, 3.2, yb, 5.6, 1.2, "un code préfixe (Morse, Huffman) coûte\nentre H(p) et H(p) + 1 bit par symbole\n"
         "(§6.6, ton code de Huffman en 6.23)", "white", size=9)
    _box(ax, 8.95, yb, 5.6, 1.2, "en machine learning : la log loss d'un classifieur\nest une cross-entropy ; "
         "la perplexité d'un modèle\nde langage vaut 2^(bits) (« au-delà du livre » (1))", "white", size=9)
    _arrow(ax, xs[2], y - 0.57, 3.6, yb + 0.62)
    _arrow(ax, xs[3], y - 0.57, 8.8, yb + 0.62)
    ax.set_title("La carte du chapitre : de la surprise d'un événement à la loss d'un modèle", fontsize=11)
    save(fig, "carte_chapitre.png")


# ---------------------------------------------------------------------------
HUFF_SYMBOLS = ["A", "B", "C", "D", "E", "F"]
HUFF_PROBS = [0.32, 0.26, 0.17, 0.12, 0.08, 0.05]


def _huffman_steps(symbols, probs):
    """The merges of Huffman's algorithm, one by one: (queue before, (g1, g2), merged, queue after), with the
    groups as strings of symbols and the queue sorted by probability (the heap order, ties by age)."""
    heap = [(p, i, s) for i, (s, p) in enumerate(zip(symbols, probs))]
    heapq.heapify(heap)
    order, steps = len(heap), []
    while len(heap) > 1:
        before = sorted(heap)
        w0, _, g0 = heapq.heappop(heap)
        w1, _, g1 = heapq.heappop(heap)
        merged = (w0 + w1, order, g0 + g1)
        heapq.heappush(heap, merged)
        order += 1
        steps.append((before, (g0, g1), merged, sorted(heap)))
    return steps


def anim_huffman() -> anim.GifInfo:
    """Huffman as a queue of merges (A1-50): the sorted queue at the top; the two least probable groups light up,
    merge into a node (its sum written) that goes back into the queue; at the end the bits settle on the branches
    and the codeword of each symbol is written. Same six symbols as huffman_arbre.png."""
    symbols, probs = HUFF_SYMBOLS, HUFF_PROBS
    weight = dict(zip(symbols, probs))
    tree = _huffman_tree(symbols, probs)
    steps = _huffman_steps(symbols, probs)
    spacing = 1.7
    pos, codes, leaves = {}, {}, []            # pos: group string -> (x, y) of its node

    def key(node):
        return node if isinstance(node, str) else key(node[0]) + key(node[1])

    def walk(node, depth, prefix):
        if isinstance(node, str):
            leaves.append(node)
            pos[node] = (spacing * (len(leaves) - 1), -depth)
            codes[node] = prefix
            return pos[node][0]
        left, right = walk(node[0], depth + 1, prefix + "0"), walk(node[1], depth + 1, prefix + "1")
        pos[key(node)] = ((left + right) / 2, -depth)
        return (left + right) / 2

    walk(tree, 0, "")
    children = {}                               # group -> (left group, right group)

    def collect(node):
        if isinstance(node, str):
            return
        children[key(node)] = (key(node[0]), key(node[1]))
        collect(node[0])
        collect(node[1])

    collect(tree)
    # the states: 0 = start; then for each merge: select, merged; last = the codes
    states = [("start", None)]
    for step in steps:
        states += [("select", step), ("merged", step)]
    states.append(("codes", steps[-1]))
    y_queue = 1.55
    mean = sum(weight[s] * len(codes[s]) for s in symbols)

    def draw_queue(ax, queue, highlight=(), new=None):
        n = len(queue)
        width = min(1.45, 9.0 / n)
        start = 4.25 - (n - 1) * (width + 0.12) / 2
        for k, (w, _, g) in enumerate(queue):
            x = start + k * (width + 0.12)
            face = C[1] if (g in highlight or g == new) else "white"
            color = "white" if face == C[1] else "black"
            ax.add_patch(FancyBboxPatch((x - width / 2, y_queue - 0.36), width, 0.72,
                                        boxstyle="round,pad=0.02,rounding_size=0.1", facecolor=face,
                                        edgecolor=C[1] if face == C[1] else "0.45", lw=1.2))
            label = " ".join(sorted(g)) if len(g) <= 4 else "".join(sorted(g))
            ax.text(x, y_queue, f"{label}\n{fr(w, 2)}", ha="center", va="center", fontsize=8.5 if len(g) <= 4 else 7.5,
                    color=color, weight="bold" if face == C[1] else "normal", family="monospace")
        ax.text(-0.8, y_queue, f"file triée\n({n} groupe{'s' if n > 1 else ''})", ha="right", va="center",
                fontsize=9, color=MUTED)

    def draw_node(ax, g, w, face, text_color="white", edge=None):
        x, y = pos[g]
        ax.add_patch(Circle((x, y), 0.3, facecolor=face, edgecolor=edge or face, lw=1.5))
        ax.text(x, y, g if len(g) == 1 else fr(w, 2), ha="center", va="center", color=text_color,
                fontsize=11 if len(g) == 1 else 8, weight="bold" if len(g) == 1 else "normal")

    def draw(ax, t):
        kind, step = states[t]
        ax.set_xlim(-2.3, 9.5)
        ax.set_ylim(-5.3, 2.1)
        ax.set_aspect("equal")
        ax.axis("off")
        done = [] if kind == "start" else [s for s in steps[:steps.index(step) + (0 if kind == "select" else 1)]]
        merged_groups = [m[2] for _, _, m, _ in done]
        highlight = step[1] if kind == "select" else ()
        new = step[2][2] if kind == "merged" else None
        queue = steps[0][0] if kind == "start" else (step[0] if kind == "select" else step[3])
        draw_queue(ax, queue, highlight, new)
        for s in symbols:                                       # the leaves, always there
            face = C[1] if s in highlight else C[0]
            draw_node(ax, s, weight[s], face)
            ax.text(pos[s][0], pos[s][1] - 0.5, f"p = {fr(weight[s], 2)}", ha="center", va="top", fontsize=8.5)
        for g, (left, right) in children.items():               # the nodes already built, with their edges
            if g not in merged_groups:
                continue
            w = sum(weight[s] for s in g)
            for child, bit in ((left, "0"), (right, "1")):
                (x, y), (cx, cy) = pos[g], pos[child]
                ax.plot([x, cx], [y - 0.3, cy + 0.3], color="0.4", lw=1, zorder=1)
                if kind == "codes":
                    ax.text((x + cx) / 2 + (-0.14 if bit == "0" else 0.14), (y + cy) / 2, bit, color=C[1],
                            ha="center", va="center", fontsize=10, weight="bold")
            is_new = kind == "merged" and g == new
            draw_node(ax, g, w, C[1] if is_new else "0.85", "white" if is_new else "black")
            if g in highlight:
                draw_node(ax, g, w, C[1], "white")
        if kind == "codes":
            for s in symbols:
                ax.text(pos[s][0], pos[s][1] - 0.95, codes[s], ha="center", va="top", fontsize=10, color=C[1],
                        weight="bold", family="monospace")
        if kind == "start":
            title = "Huffman : six symboles, chacun dans son groupe"
        elif kind == "select":
            g0, g1 = step[1]
            title = (f"on retire les deux groupes les MOINS probables : {''.join(sorted(g0))} "
                     f"({fr(sum(weight[s] for s in g0), 2)}) et {''.join(sorted(g1))} ({fr(sum(weight[s] for s in g1), 2)})")
        elif kind == "merged":
            title = f"fusion : un nœud de probabilité {fr(step[2][0], 2)} retourne dans la file"
        else:
            title = f"terminé : 0 à gauche, 1 à droite ; longueur moyenne {fr(mean, 2)} bits (entropie {fr(entropy_bits(probs), 2)})"
        ax.set_title(title, fontsize=9.5, color=C[1] if kind in ("select", "merged") else "black")

    return anim.gif(OUT / "anim_huffman.gif", draw, frames=len(states), fps=2, hold_last=1.5, size=(700, 440))


# ---------------------------------------------------------------------------
def fig_scale() -> None:
    """One scale, three graduations (A1-52): a loss in nats, the same in bits, and the perplexity 2^bits, with
    landmarks that are not exercise values (a coin, a die, 27 uniform symbols, Shannon's estimate for English)."""
    fig, ax = plt.subplots(figsize=(wbf.WIDTHS[1], 5.2))
    fig.subplots_adjust(left=0.2, right=0.84)
    bits_max = 7.0
    ax.set_ylim(0, bits_max)
    ax.set_xlim(0, 10)
    ax.set_xticks([])
    for spine in ("top", "right", "bottom"):
        ax.spines[spine].set_visible(False)
    ax.set_ylabel("bits par symbole (cross-entropy avec log₂)", labelpad=6)
    nats_ax = ax.secondary_yaxis(-0.13, functions=(lambda b: b * np.log(2), lambda n: n / np.log(2)))
    nats_ax.set_ylabel("nats : la même loss avec ln (PyTorch, scikit-learn)", labelpad=6)
    nats_ax.set_yticks([0, 1, 2, 3, 4])
    ppl_ax = ax.secondary_yaxis("right", functions=(lambda b: 2.0 ** b, lambda p: np.log2(np.maximum(p, 1e-9))))
    ppl_ax.set_ylabel("perplexité 2^bits = e^nats (choix équivalents)", labelpad=8)
    ppl_ax.set_yticks([1, 2, 3, 6, 10, 27, 50, 100])
    ppl_ax.set_yticklabels(["1", "2", "3", "6", "10", "27", "50", "100"])
    marks = [(1.0, "pièce équilibrée : 1 bit, 2 choix", C[0], -0.3),
             (np.log2(6), "dé équilibré : log₂ 6 ≈ 2,58 bits, 6 choix", C[0], 0.08),
             (np.log2(27), "27 symboles équiprobables (26 lettres + espace) : 4,75 bits, 27 choix", C[0], 0.08),
             (0.0, "modèle parfait : 0 bit, perplexité 1", C[2], 0.06)]
    for b, text, color, dy in marks:
        ax.axhline(b, color=color, lw=1.2)
        ax.text(0.15, b + dy, text, fontsize=9, color=color)
    ax.axhspan(0.6, 1.3, color=C[1], alpha=0.18, lw=0)
    ax.text(0.15, 1.3 + 0.08, "l'anglais lu avec un long contexte (Shannon, 1951) :\n0,6 à 1,3 bit par lettre, "
            "1,5 à 2,5 choix", fontsize=9, color=C[1])
    ax.annotate("", xy=(9.3, 0.05), xytext=(9.3, 6.8), arrowprops=dict(arrowstyle="-|>", color=MUTED, lw=1.2))
    ax.text(9.05, 4.3, "plus bas = mieux prédit", rotation=90, ha="center", va="center", fontsize=9, color=MUTED)
    ax.set_title("Une seule échelle : nats ↔ bits ↔ perplexité", fontsize=11)
    fig.savefig(OUT / "echelle_perplexite.png", dpi=wbf.DPI, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"  echelle_perplexite.png ({(OUT / 'echelle_perplexite.png').stat().st_size // 1000} ko)")


# ---------------------------------------------------------------------------
def fig_anki() -> None:
    """Two flashcard fronts: the entropy of a coin without annotation (where is the maximum, and how much?), and
    the two town distributions (which sending costs the larger extra?)."""
    fig, ax = plt.subplots(figsize=(4.6, 3.0))
    q = np.linspace(0.0005, 0.9995, 400)
    ax.plot(q, -(q * np.log2(q) + (1 - q) * np.log2(1 - q)), color=C[0], lw=2)
    ax.set(xlabel="probabilité p de pile", ylabel="entropie (bits)", ylim=(0, 1.15), xlim=(0, 1))
    ax.set_yticks([0, 0.5, 1.0])
    ax.set_yticklabels(["0", "?", "?"])
    save(fig, "anki_piece.png")
    outcomes = ["sec", "bruine", "averse", "orage"]
    p = np.array([0.8, 0.15, 0.04, 0.01])
    qq = np.array([0.3, 0.3, 0.25, 0.15])
    fig, ax = plt.subplots(figsize=(4.6, 3.0))
    x = np.arange(4)
    ax.bar(x - 0.2, p, width=0.4, color=C[0], label="p : ville sèche")
    ax.bar(x + 0.2, qq, width=0.4, color=C[1], label="q : ville pluvieuse")
    ax.set_xticks(x)
    ax.set_xticklabels(outcomes)
    ax.set(ylabel="probabilité", ylim=(0, 0.9))
    ax.legend(fontsize=8)
    save(fig, "anki_kl.png")



def main() -> int:
    wbplot.set_style()
    print(f"Figures -> {OUT.relative_to(ROOT)}")
    fig_map()
    fig_surprise()
    fig_morse()
    fig_huffman()
    print(" ", anim_huffman())
    fig_cross_entropy()
    fig_scale()
    fig_context()
    fig_anki()
    return 0


if __name__ == "__main__":
    sys.exit(main())
