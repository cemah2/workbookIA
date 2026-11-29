"""The animations and the new figures of chapter B3 (V7), called by figures_chB3.py (used by Claude).

- ``anim_goulot.gif`` (§203.1): a French sentence of 12 tokens read by a recurrent encoder into ONE vector c of
  fixed size (the first words fade as the others arrive), then Bahdanau's attention: each English word of the
  translation draws arcs to the one or two French words it relies on, word order inverted for « zone économique
  européenne » / « European Economic Area » (the example of Bahdanau et al., read from French to English); the
  weights are drawn by hand to show the mechanism, not learned;
- ``anim_attention.gif`` (§203.2, before Q, K, V): the sentence « le chat que Marie a adopté dort »; each token in
  turn becomes the query (orange), arcs of width proportional to its weights go to the keys it may see (causal
  head), and its row of the 7 × 7 attention map fills in below; at « dort », the arc to « chat » dominates. The
  weights are built by hand (no head of a character model reads French words): the caption says so;
- ``anim_rope.gif`` (§203.5): a query q and a key k in the plane, turned by m θ and n θ; the pair slides along the
  sentence with n − m = 3, the angle between the two arrows and their dot product do not move; then n − m = 5,
  another value;
- ``anim_kv_cache.gif`` (§203.9): six tokens generated one by one; the K and V cache grows by one row per step
  (the new row in orange, the reused rows in grey), the row of the mask computed at this step is the last one, and
  a counter compares the keys and values computed with the cache (n) and without it (n(n + 1)/2);
- ``params_gpt.png`` (§203.8): where the parameters are, GPT-2 small next to the mini-GPT of the notebook, as two
  treemaps (areas only: the exact counts are those of ✏️ B3.5, which the figure does not give);
- ``carte.png``: the map of the chapter, from the text to the next token, each stage with its section;
- ``anki_*.png``: the images of the « image » flashcards, without their answer.

None of them uses the numbers of an exercise of 02_exercices.md (✏️ B3.1: three tokens, d_k = 2; ✏️ B3.4: d = 8;
∂ B3.7 is symbolic; the fiche's RoPE example takes q = (1, 2), k = (3, −1), θ = 0,5; here q = (1,2 ; 0,4),
k = (0,5 ; 1,1), θ = 0,35).
"""

from __future__ import annotations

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

OUT = ROOT / "chapitres" / "b3_transformers" / "figures"
C = wbplot.CATEGORICAL
BLUE, ORANGE, TEAL, YELLOW = C[0], C[1], C[2], C[3]
INK, MUTED = wbplot.TEXT, wbplot.TEXT_MUTED
GREY = "#c9c8c3"
PALE = "#f0efec"
DPI = 110


def fr(x: float, digits: int = 2) -> str:
    return f"{x:.{digits}f}".replace(".", ",").replace("-", "−")


def save(fig, name: str) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / name, dpi=DPI, bbox_inches="tight", facecolor="white", metadata={"Software": None})
    plt.close(fig)


def free_axes(fig, rect):
    """An axes without frame nor ticks, in figure coordinates, with the data box (0, 1) × (0, 1)."""
    fig.set_layout_engine("none")
    ax = fig.add_axes(rect)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    return ax


def token_box(ax, x, y, text, fc="white", ec=INK, color=INK, fontsize=10.5, w=None, h=0.11, lw=1.0, weight="normal"):
    w = w if w is not None else 0.022 + 0.0155 * len(text)
    ax.add_patch(FancyBboxPatch((x - w / 2, y - h / 2), w, h, boxstyle="round,pad=0.008,rounding_size=0.02",
                                fc=fc, ec=ec, lw=lw))
    ax.text(x, y, text, ha="center", va="center", fontsize=fontsize, color=color, fontweight=weight)


def arc(ax, start, end, color, lw, rad=-0.45, alpha=1.0, style="-"):
    ax.add_patch(FancyArrowPatch(start, end, arrowstyle=style, mutation_scale=10, color=color, lw=lw, alpha=alpha,
                                 connectionstyle=f"arc3,rad={rad}", shrinkA=4, shrinkB=4))


# =====================================================================================================================
# anim_attention.gif: a word that goes and looks for another word
# =====================================================================================================================
WORDS = ["le", "chat", "que", "Marie", "a", "adopté", "dort"]
ATT = np.zeros((7, 7))
_ROWS = [[1.0],
         [0.35, 0.65],
         [0.10, 0.62, 0.28],
         [0.05, 0.10, 0.20, 0.65],
         [0.03, 0.07, 0.10, 0.55, 0.25],
         [0.04, 0.30, 0.18, 0.28, 0.12, 0.08],
         [0.04, 0.60, 0.04, 0.06, 0.02, 0.20, 0.04]]
for _i, _row in enumerate(_ROWS):
    ATT[_i, :len(_row)] = _row
assert np.allclose(ATT.sum(axis=1), 1.0)
X_WORD = np.linspace(0.07, 0.93, 7)


def _attention_setup(fig):
    top = free_axes(fig, (0.0, 0.47, 1.0, 0.53))
    grid = fig.add_axes((0.30, 0.11, 0.36, 0.34))
    note = free_axes(fig, (0.70, 0.05, 0.30, 0.40))
    return top, grid, note


def _draw_attention(axes, t):
    top, grid, note = axes
    query = t - 1 if 1 <= t <= 7 else None              # frame 0: the sentence alone; frame 8: the full map
    y = 0.14
    if t == 0:
        top.text(0.5, 0.93, "Chaque mot va chercher ailleurs dans la phrase l'information qu'il lui faut",
                 ha="center", fontsize=11.5, fontweight="bold")
    elif query is not None:
        top.text(0.5, 0.93, f"requête : « {WORDS[query]} »  —  l'épaisseur d'un arc = son poids", ha="center",
                 fontsize=11.5, fontweight="bold", color=INK)
    else:
        top.text(0.5, 0.93, "La carte d'attention complète : une ligne par requête, une colonne par clé",
                 ha="center", fontsize=11.5, fontweight="bold")
    for j, word in enumerate(WORDS):
        is_q = query == j
        token_box(top, X_WORD[j], y, word, fc=ORANGE if is_q else "white", ec=ORANGE if is_q else INK,
                  color="white" if is_q else INK, weight="bold" if is_q else "normal")
    if query is not None:
        s_ = np.linspace(0, 1, 60)
        for j in range(query + 1):
            w = ATT[query, j]
            if j == query:                                   # the token looks at itself: its weight above it
                top.text(X_WORD[j], y - 0.1, f"elle-même : {fr(w)}", ha="center", va="top", fontsize=8.5, color=BLUE)
                continue
            h = 0.12 + 0.085 * (query - j)                   # farther keys, higher arcs
            xs = X_WORD[query] + (X_WORD[j] - X_WORD[query]) * s_
            ys = y + 0.065 + h * np.sin(np.pi * s_)
            top.plot(xs, ys, color=BLUE, lw=0.6 + 9 * w, alpha=0.35 + 0.65 * w, solid_capstyle="round")
            if w >= 0.1:
                top.text((X_WORD[query] + X_WORD[j]) / 2, y + 0.065 + h, fr(w), ha="center", va="center",
                         fontsize=9.5, color=BLUE, bbox=dict(fc="white", ec="none", pad=0.6))
    # the map: rows filled up to the query, the upper triangle hatched (masked by the causal head)
    filled = 7 if query is None and t > 0 else (0 if query is None else query + 1)
    shown = np.full((7, 7), np.nan)
    shown[:filled] = ATT[:filled]
    grid.imshow(np.zeros((7, 7)), cmap=matplotlib.colors.ListedColormap([PALE]), vmin=0, vmax=1, interpolation="nearest")
    grid.imshow(np.ma.masked_invalid(shown), cmap=wbplot.sequential_cmap(), vmin=0, vmax=0.7, interpolation="nearest")
    for i in range(7):
        for j in range(7):
            if j > i:
                grid.add_patch(Rectangle((j - 0.5, i - 0.5), 1, 1, fc="white", ec=GREY, lw=0.4, hatch="////"))
            elif i < filled:
                v = ATT[i, j]
                grid.text(j, i, fr(v, 1) if v >= 0.05 else "", ha="center", va="center", fontsize=6.5,
                          color="white" if v > 0.4 else INK)
    if query is not None:
        grid.add_patch(Rectangle((-0.5, query - 0.5), 7, 1, fill=False, ec=ORANGE, lw=2.2))
    grid.set_xticks(range(7), WORDS, rotation=35, fontsize=7.5, ha="right", rotation_mode="anchor")
    grid.set_yticks(range(7), WORDS, fontsize=7.5)
    grid.tick_params(length=0)
    grid.set_xlim(-0.5, 6.5)
    grid.set_ylim(6.5, -0.5)
    grid.set_xlabel("clé", fontsize=8, labelpad=1)
    grid.set_ylabel("requête", fontsize=8, labelpad=1)
    for s in grid.spines.values():
        s.set_visible(False)
    if query is not None:
        best = int(np.argmax(ATT[query, :query + 1]))
        note.text(0.02, 0.86, f"ligne « {WORDS[query]} »", fontsize=10, fontweight="bold", color=ORANGE)
        note.text(0.02, 0.66, f"plus gros poids :\n« {WORDS[best]} » ({fr(ATT[query, best])})", fontsize=9.5,
                  va="top")
        note.text(0.02, 0.24, "somme de la ligne = 1", fontsize=9, color=MUTED)
    elif t > 0:
        note.text(0.02, 0.86, "« dort » → « chat » : 0,60", fontsize=10, fontweight="bold", color=ORANGE)
        note.text(0.02, 0.66, "le verbe retrouve son sujet,\npar-dessus la relative", fontsize=9.5, va="top")
        note.text(0.02, 0.24, "hachuré : le futur, masqué", fontsize=9, color=MUTED)
    else:
        note.text(0.02, 0.66, "la carte se remplit\nligne par ligne", fontsize=9.5, va="top", color=MUTED)
    note.text(0.02, 0.03, "poids construits à la main\n(une tête causale)", fontsize=7.5, color=MUTED)


def anim_attention() -> None:
    anim.gif(OUT / "anim_attention.gif", _draw_attention, frames=9, fps=1.25, hold_last=2.5, size=(720, 440),
             setup=_attention_setup, colors=96)


# =====================================================================================================================
# anim_goulot.gif: the bottleneck, then Bahdanau's alignment
# =====================================================================================================================
SRC = ["l'accord", "sur", "la", "zone", "économique", "européenne", "a", "été", "signé", "en", "août", "1992"]
TGT = ["The", "agreement", "on", "the", "European", "Economic", "Area", "was", "signed", "in", "August", "1992"]
ALIGN = {0: {0: 0.8, 2: 0.1}, 1: {0: 0.85, 1: 0.1}, 2: {1: 0.9}, 3: {2: 0.85}, 4: {5: 0.8, 3: 0.1},
         5: {4: 0.85}, 6: {3: 0.75, 5: 0.15}, 7: {6: 0.55, 7: 0.35}, 8: {8: 0.9}, 9: {9: 0.9}, 10: {10: 0.9},
         11: {11: 0.95}}
X_SRC = np.linspace(0.06, 0.94, 12)
READ_STEPS = 6                     # frames of the encoder: 2 words per frame
N_GOULOT = READ_STEPS + 12 + 1


def _goulot_setup(fig):
    return free_axes(fig, (0.0, 0.0, 1.0, 1.0))


def _draw_goulot(ax, t):
    y_src, y_tgt = 0.74, 0.16
    if t < READ_STEPS:                                     # phase 1: the encoder squeezes the sentence into c
        read = 2 * (t + 1)
        ax.text(0.5, 0.95, "Encodeur-décodeur récurrent : toute la phrase passe par UN vecteur c",
                ha="center", fontsize=11.5, fontweight="bold")
        for j, word in enumerate(SRC):
            if j < read:
                age = read - 1 - j                         # the oldest words fade in the summary
                alpha = max(0.25, 1.0 - 0.09 * age)
                token_box(ax, X_SRC[j], y_src, word, fontsize=7, h=0.08, w=0.076, ec=BLUE, color=INK, lw=1.0)
                arc(ax, (X_SRC[j], y_src - 0.05), (0.5, 0.5), BLUE, lw=1.2, rad=0.0, alpha=alpha * 0.8, style="-|>")
            else:
                token_box(ax, X_SRC[j], y_src, word, fontsize=7, h=0.08, w=0.076, ec=GREY, color=GREY)
        for k in range(8):                                 # c: 8 cells, always 8
            ax.add_patch(Rectangle((0.44 + 0.015 * k, 0.43), 0.015, 0.08, fc=BLUE, ec="white", lw=0.8,
                                   alpha=0.25 + 0.75 * min(1, read / 12)))
        ax.text(0.585, 0.47, "c", fontsize=13, fontweight="bold", color=BLUE, va="center")
        ax.text(0.63, 0.50, f"mots lus : {read:2d}/12", fontsize=10, family="monospace", color=INK)
        ax.text(0.63, 0.43, "taille de c : 8, toujours", fontsize=10, family="monospace", color=INK)
        ax.text(0.63, 0.34, "les premiers mots s'effacent du résumé\nà mesure que la phrase s'allonge",
                fontsize=9, color=MUTED, va="top")
        for j, word in enumerate(TGT):
            token_box(ax, X_SRC[j], y_tgt, word, fontsize=7, h=0.08, w=0.076, ec=GREY, color=GREY)
        if read == 12:
            arc(ax, (0.45, 0.42), (X_SRC[0], y_tgt + 0.05), ORANGE, lw=1.6, rad=0.0, style="-|>")
            ax.text(0.5, 0.04, "le décodeur ne reçoit que c", ha="center", fontsize=10, color=ORANGE)
        return
    # phase 2: Bahdanau, each target word draws arcs to the source words it uses
    step = t - READ_STEPS                                  # 0 … 11, then 12 = the full alignment
    ax.text(0.5, 0.95, "Avec l'attention (Bahdanau, 2014) : chaque mot traduit relit toute la source",
            ha="center", fontsize=11.5, fontweight="bold")
    for j, word in enumerate(SRC):
        token_box(ax, X_SRC[j], y_src, word, fontsize=7, h=0.08, w=0.076, ec=BLUE)
    for i, word in enumerate(TGT):
        current = i == step
        done = i < step or step == 12
        token_box(ax, X_SRC[i], y_tgt, word, fontsize=7, h=0.08, w=0.076,
                  fc=ORANGE if current else "white", ec=ORANGE if current else (INK if done else GREY),
                  color="white" if current else (INK if done else GREY), weight="bold" if current else "normal")
        if current or done:
            for j, w in ALIGN[i].items():
                arc(ax, (X_SRC[i], y_tgt + 0.045), (X_SRC[j], y_src - 0.045), ORANGE if current else MUTED,
                    lw=0.8 + 5 * w if current else 0.5 + 2 * w, rad=0.0, alpha=1.0 if current else 0.45)
    if step < 12:
        weights = ", ".join(f"« {SRC[j]} » {fr(w, 2)}" for j, w in sorted(ALIGN[step].items(), key=lambda kv: -kv[1]))
        ax.text(0.5, 0.45, f"« {TGT[step]} » regarde : {weights}", ha="center", fontsize=10, color=ORANGE,
                bbox=dict(fc="white", ec="none", alpha=0.9, pad=2))
        ax.text(0.5, 0.05, "un contexte propre à chaque pas : plus de goulot", ha="center", fontsize=9.5, color=MUTED)
    else:
        ax.text(0.5, 0.44, "zone économique européenne ↔ European Economic Area : l'ordre s'inverse,\n"
                "les arcs se croisent, et personne n'a annoté l'alignement", ha="center", va="center", fontsize=10,
                color=INK, bbox=dict(fc="white", ec="none", alpha=0.9, pad=2))
        ax.text(0.5, 0.05, "poids dessinés pour illustrer, non appris", ha="center", fontsize=8.5, color=MUTED)


def anim_goulot() -> None:
    anim.gif(OUT / "anim_goulot.gif", _draw_goulot, frames=N_GOULOT, fps=2.2, hold_last=2.5, size=(720, 360),
             setup=_goulot_setup, colors=96)


# =====================================================================================================================
# anim_rope.gif: the angle only depends on n - m
# =====================================================================================================================
Q_R, K_R, THETA_R = np.array([1.2, 0.4]), np.array([0.5, 1.1]), 0.35
PAIRS_R = [(m, m + 3) for m in range(0, 9)] + [(2, 7), (6, 11)]


def rot(v, a):
    c, s = np.cos(a), np.sin(a)
    return np.array([v[0] * c - v[1] * s, v[0] * s + v[1] * c])


def _rope_setup(fig):
    fig.set_layout_engine("none")
    plane = fig.add_axes((0.04, 0.08, 0.46, 0.80))
    side = free_axes(fig, (0.53, 0.0, 0.47, 1.0))
    return plane, side


def _draw_rope(axes, t):
    plane, side = axes
    m, n = PAIRS_R[t]
    q, k = rot(Q_R, m * THETA_R), rot(K_R, n * THETA_R)
    plane.set_xlim(-1.45, 1.45)
    plane.set_ylim(-1.45, 1.45)
    plane.set_aspect("equal")
    plane.axhline(0, color=GREY, lw=0.7)
    plane.axvline(0, color=GREY, lw=0.7)
    plane.add_patch(plt.Circle((0, 0), np.linalg.norm(Q_R), fill=False, ec=PALE, lw=1))
    plane.add_patch(plt.Circle((0, 0), np.linalg.norm(K_R), fill=False, ec=PALE, lw=1))
    plane.annotate("", q, (0, 0), arrowprops=dict(arrowstyle="-|>", color=ORANGE, lw=2.4))
    plane.annotate("", k, (0, 0), arrowprops=dict(arrowstyle="-|>", color=BLUE, lw=2.4))
    plane.text(*(q * 1.12), "q", color=ORANGE, fontsize=12, fontweight="bold", ha="center", va="center")
    plane.text(*(k * 1.12), "k", color=BLUE, fontsize=12, fontweight="bold", ha="center", va="center")
    a_q, a_k = np.arctan2(q[1], q[0]), np.arctan2(k[1], k[0])
    lo, hi = sorted([a_q, a_k])
    if hi - lo > np.pi:
        lo, hi = hi, lo + 2 * np.pi
    arc_t = np.linspace(lo, hi, 30)
    plane.plot(0.42 * np.cos(arc_t), 0.42 * np.sin(arc_t), color=INK, lw=1.2)
    plane.set_xticks([])
    plane.set_yticks([])
    for s in plane.spines.values():
        s.set_visible(False)
    plane.set_title("q tourné de m·θ, k tourné de n·θ", fontsize=10.5)
    gap = n - m
    dot = float(q @ k)
    angle = np.degrees(np.arccos(np.clip(dot / (np.linalg.norm(q) * np.linalg.norm(k)), -1, 1)))
    side.text(0.02, 0.92, "RoPE : seul l'écart compte", fontsize=11.5, fontweight="bold")
    # the sentence: 12 positions, m in orange, n in blue
    for p in range(12):
        x = 0.04 + p * 0.077
        fc = ORANGE if p == m else (BLUE if p == n else "white")
        side.add_patch(Rectangle((x, 0.70), 0.06, 0.08, fc=fc, ec=GREY, lw=0.8))
        side.text(x + 0.03, 0.66, str(p), ha="center", va="top", fontsize=7.5, color=MUTED)
    side.text(0.02, 0.57, f"requête en position m = {m:2d}", fontsize=10, family="monospace", color=ORANGE)
    side.text(0.02, 0.50, f"clé     en position n = {n:2d}", fontsize=10, family="monospace", color=BLUE)
    side.text(0.02, 0.40, f"écart n − m      = {gap}", fontsize=10.5, family="monospace", fontweight="bold")
    side.text(0.02, 0.33, f"angle entre q, k = {angle:5.1f}°".replace(".", ","), fontsize=10.5, family="monospace")
    side.text(0.02, 0.26, f"produit q · k    = {fr(dot, 3)}", fontsize=10.5, family="monospace", fontweight="bold",
              color=TEAL if gap == 3 else INK)
    if gap == 3:
        side.text(0.02, 0.19, "la paire glisse le long de la phrase :\nles flèches tournent, le nombre\nne bouge pas",
                  fontsize=9.5, color=MUTED, va="top")
    else:
        side.text(0.02, 0.19, "autre écart, autre angle,\nautre score : RoPE encode\nla position relative",
                  fontsize=9.5, color=MUTED, va="top")
    side.text(0.02, 0.03, f"θ = {fr(THETA_R)} rad par position, d = 2", fontsize=8, color=MUTED)


def anim_rope() -> None:
    anim.gif(OUT / "anim_rope.gif", _draw_rope, frames=len(PAIRS_R), fps=2.0, hold_last=2.0, size=(720, 340),
             setup=_rope_setup, colors=96)


# =====================================================================================================================
# anim_kv_cache.gif: the cache grows by one row per generated token
# =====================================================================================================================
GEN = ["le", "chat", "dort", "sur", "le", "lit"]
D_KV = 5


def _kv_setup(fig):
    return free_axes(fig, (0.0, 0.0, 1.0, 1.0))


def _draw_kv(ax, t):
    step, flash = divmod(t, 2)                 # two frames per token: the new row in orange, then reused (grey)
    step = min(step, 5)
    n = step + 1
    final = t >= 12
    ax.text(0.5, 0.95, f"Génération avec KV cache : pas {n} sur 6, token « {GEN[step]} »" if not final else
            "Six tokens générés : le cache garde 6 clés et 6 valeurs, calculées une fois chacune",
            ha="center", fontsize=11.5, fontweight="bold")
    # K and V caches: one row per token
    for col, (name, x0) in enumerate((("K", 0.06), ("V", 0.25))):
        ax.text(x0 + 0.075, 0.85, f"cache {name}", ha="center", fontsize=10, fontweight="bold")
        for r in range(6):
            y = 0.76 - r * 0.095
            if r < n:
                new = r == step and flash == 0 and not final
                fc = ORANGE if new else (BLUE if (r == step and not final) else GREY)
            else:
                fc = None
            for c in range(D_KV):
                ax.add_patch(Rectangle((x0 + c * 0.03, y), 0.03, 0.075, fc=fc if fc else "white",
                                       ec=GREY if fc is None else "white", lw=0.8, ls=":" if fc is None else "-"))
            if col == 0:
                ax.text(x0 - 0.01, y + 0.037, GEN[r], ha="right", va="center", fontsize=8.5,
                        color=INK if r < n else GREY)
    for k, (fc, label) in enumerate(((ORANGE, "calculé à ce pas"), (BLUE, "rangé dans le cache"), (GREY, "relu, jamais recalculé"))):
        ax.add_patch(Rectangle((0.04, 0.165 - k * 0.045), 0.02, 0.032, fc=fc, ec="none"))   # in every frame: the shared
        ax.text(0.07, 0.18 - k * 0.045, label, fontsize=8.5, color=INK, va="center")         # palette keeps the colours
    # the mask: rows = queries, columns = keys; only the last row is computed at this step
    x0, sx, sy = 0.56, 0.05, 0.095                  # square cells: 36 × 36 px
    ax.text(x0 + 3 * sx, 0.85, "masque causal (requêtes × clés)", ha="center", fontsize=10, fontweight="bold")
    for i in range(6):
        for j in range(6):
            x, y = x0 + j * sx, 0.76 - i * sy
            if i >= n or j > i:
                fc, ec = "white", PALE
            elif i == step and not final:
                fc, ec = (ORANGE if flash == 0 else BLUE), "white"
            else:
                fc, ec = GREY, "white"
            ax.add_patch(Rectangle((x, y), sx * 0.95, sy * 0.95, fc=fc, ec=ec, lw=0.8))
        ax.text(x0 - 0.01, 0.76 - i * sy + sy / 2, GEN[i], ha="right", va="center", fontsize=8,
                color=INK if i < n else GREY)
    if not final:
        ax.text(x0 + 3 * sx, 0.14, f"calculée à ce pas : la dernière ligne,\n1 requête face à {n} clé{'s' if n > 1 else ''}",
                ha="center", va="center", fontsize=9, color=ORANGE)
    with_cache, without = n, n * (n + 1) // 2
    ax.text(0.5, 0.03, f"clés et valeurs calculées : avec cache {with_cache:2d} · sans cache 1 + … + {n} = {without:2d}",
            ha="center", fontsize=10, family="monospace", fontweight="bold")


def anim_kv_cache() -> None:
    anim.gif(OUT / "anim_kv_cache.gif", _draw_kv, frames=13, fps=2.2, hold_last=2.5, size=(720, 380),
             setup=_kv_setup, colors=96)


# =====================================================================================================================
# params_gpt.png: where are the parameters? (areas only)
# =====================================================================================================================
def gpt_parts(n_layer, d, vocab, n_pos):
    return {"tables\nd'embedding\n(tokens,\npositions)": vocab * d + n_pos * d,
            "attention\n4d²\npar bloc": n_layer * (4 * d * d + 4 * d),
            "MLP\n8d² par bloc": n_layer * (8 * d * d + 5 * d)}


def figure_params() -> None:
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.3))
    colors = [YELLOW, BLUE, ORANGE]
    for ax, (title, parts) in zip(axes, [("GPT-2 small : ≈ 124 millions de paramètres", gpt_parts(12, 768, 50257, 1024)),
                                         ("le mini-GPT du notebook : ≈ 0,8 million", gpt_parts(4, 128, 88, 128))]):
        total = sum(parts.values())
        x = 0.0
        for (name, value), color in zip(parts.items(), colors):
            w = value / total
            ax.add_patch(Rectangle((x, 0), w, 1, fc=color, ec="white", lw=2))
            if w > 0.08:
                ax.text(x + w / 2, 0.5, name, ha="center", va="center", fontsize=9.5,
                        color="white" if color != YELLOW else INK, fontweight="bold")
            else:
                ax.annotate(name.replace("\n", " "), (x + w / 2, 1.0), (max(x + w / 2, 0.02), 1.12), fontsize=8.5,
                            arrowprops=dict(arrowstyle="-", color=MUTED, lw=0.8), ha="left", va="bottom")
            x += w
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1.25)
        ax.axis("off")
        ax.set_title(title, fontsize=11, fontweight="bold", pad=4)
    fig.text(0.5, -0.02, "Aires proportionnelles aux nombres de paramètres ; les layer norms (moins de 0,1 %) ne se voient "
             "pas. Le compte exact est celui de ✏️ B3.5.", ha="center", fontsize=8.5, color=MUTED)
    save(fig, "params_gpt.png")


# =====================================================================================================================
# carte.png: the map of the chapter
# =====================================================================================================================
def figure_map() -> None:
    fig, ax = plt.subplots(figsize=(11.0, 3.4))
    ax.set_xlim(0, 11)
    ax.set_ylim(0, 3.4)
    ax.axis("off")
    stages = [("texte", "« le chat dort »", "B2"),
              ("tokens\n+ positions", "embeddings\n§203.5", None),
              ("attention\nmulti-têtes", "§203.2 à 203.4\nmasques §203.3", "bloc"),
              ("MLP", "§203.6", "bloc"),
              ("logits", "§203.8\nloss, perplexité", None),
              ("token\nsuivant", "§203.9\nKV cache", None)]
    xs = [0.8, 2.6, 4.6, 6.4, 8.2, 10.0]
    for (name, note, tag), x in zip(stages, xs):
        fc = BLUE if tag == "bloc" else "white"
        ax.add_patch(FancyBboxPatch((x - 0.72, 1.55), 1.44, 0.95, boxstyle="round,pad=0.03,rounding_size=0.1",
                                    fc=fc, ec=BLUE if tag else INK, lw=1.2))
        ax.text(x, 2.02, name, ha="center", va="center", fontsize=10, color="white" if tag == "bloc" else INK,
                fontweight="bold")
        ax.text(x, 1.15, note, ha="center", va="top", fontsize=8.5, color=MUTED)
    for a, b in zip(xs[:-1], xs[1:]):
        ax.add_patch(FancyArrowPatch((a + 0.74, 2.02), (b - 0.74, 2.02), arrowstyle="-|>", mutation_scale=12,
                                     color=INK, lw=1.2))
    ax.add_patch(FancyBboxPatch((3.75, 1.4), 3.5, 1.3, boxstyle="round,pad=0.02,rounding_size=0.12", fill=False,
                                ec=ORANGE, lw=1.6, ls="--"))
    ax.text(5.5, 2.95, "bloc Transformer pré-LN, répété N fois (résiduel + layer norm, §203.6)", ha="center",
            fontsize=9.5, color=ORANGE, fontweight="bold")
    ax.plot([10.0, 10.0], [0.62, 0.45], color=MUTED, lw=0.9, ls=":")
    ax.add_patch(FancyArrowPatch((10.0, 0.45), (0.8, 0.45), arrowstyle="-|>", mutation_scale=10, color=MUTED, lw=0.9,
                                 ls=":"))
    ax.text(5.4, 0.12, "le token tiré s'ajoute au texte, et l'on recommence (génération, §203.9)", ha="center",
            fontsize=8.5, color=MUTED)
    save(fig, "carte.png")


# =====================================================================================================================
# the « image » flashcards (no answer on the image)
# =====================================================================================================================
def anki_map() -> None:
    rng = np.random.default_rng(31)
    T = 8
    raw = rng.normal(size=(T, T)) * 1.4 + 2.0 * np.eye(T, k=-1)
    raw = np.where(np.tril(np.ones((T, T), dtype=bool)), raw, -np.inf)
    w = np.exp(raw - raw.max(axis=1, keepdims=True))
    w /= w.sum(axis=1, keepdims=True)
    fig, ax = plt.subplots(figsize=(4.2, 3.8))
    ax.imshow(w, cmap=wbplot.sequential_cmap(), vmin=0, vmax=1)
    ax.set_xticks(range(T), list("abcdefgh"))
    ax.set_yticks(range(T), list("abcdefgh"))
    ax.set_xlabel("clé")
    ax.set_ylabel("requête")
    ax.set_title("Une carte d'attention", fontsize=11)
    save(fig, "anki_carte_attention.png")


def anki_saturation() -> None:
    rng = np.random.default_rng(512)
    d = 512
    q, K = rng.normal(size=d), rng.normal(size=(12, d))
    fig, axes = plt.subplots(1, 2, figsize=(7.6, 2.8), sharey=True)
    for ax, s, label in zip(axes, [K @ q, K @ q / np.sqrt(d)], ["A", "B"]):
        p = np.exp(s - s.max())
        p /= p.sum()
        ax.bar(range(12), p, color=BLUE)
        ax.set_ylim(0, 1.05)
        ax.set_yticks([0, 0.5, 1], ["0", "0,5", "1"])
        ax.set_xticks(range(12))
        ax.set_title(f"ligne {label}", fontsize=11, fontweight="bold")
        ax.set_xlabel("clé")
    axes[0].set_ylabel("poids")
    fig.suptitle("Deux lignes d'attention de la même requête, d_k = 512", fontsize=11)
    fig.tight_layout()
    save(fig, "anki_saturation.png")


def main() -> None:
    wbplot.set_style()
    anim_goulot()
    anim_attention()
    anim_rope()
    anim_kv_cache()
    figure_params()
    figure_map()
    anki_map()
    anki_saturation()


if __name__ == "__main__":
    main()
