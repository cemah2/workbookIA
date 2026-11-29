"""The animation and the flashcard images of chapter B4 (V7), called by figures_chB4.py (used by Claude).

- ``anim_decoupage.gif`` (§204.6): the 13-word sentence of the fiche cut into chunks of 5 words twice, without
  overlap (the window moves by 5) and with an overlap of 2 (it moves by 3); the excerpt « prend son chapeau »
  (words 3 to 5) is framed; at each step the window of each row is drawn in orange, the chunks already made pile up
  under the sentence, and a verdict says whether the chunk contains the whole excerpt. Without overlap, the excerpt
  is cut between chunks 0 and 1 and no chunk contains it; with an overlap of 2, chunk 1 (words 3 to 7) does. The
  sentence and the chunking of the second row are those of the fiche and of the check of B4.17 (no exercise uses
  this excerpt);
- ``boucle_outils.png`` (§204.4 bis): the tool loop, from the question and the tools (text of the system message) to
  the model, its reply (text or a <tool_call>), the program that validates and runs the tool, the result put back as
  a « tool » message, until a reply without a call; the three limits written below;
- ``anki_saturation.png``: the saturation curves of BM25 for three values of k1, labelled A, B, C, without their k1
  nor their ceiling (the card asks which has the largest k1, and towards what each curve tends);
- ``anki_lora.png``: a LoRA layer with the frozen W, the branch A then B, their shapes, and « B₀ = ? » (the card asks
  what B is at the start and why).
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.patches import FancyBboxPatch, Rectangle  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from wb import anim  # noqa: E402
from wb import plot as wbplot  # noqa: E402

OUT = ROOT / "chapitres" / "b4_llm" / "figures"
C = wbplot.CATEGORICAL
BLUE, ORANGE, TEAL, YELLOW = C[0], C[1], C[2], C[3]
INK, MUTED = wbplot.TEXT, wbplot.TEXT_MUTED
GOOD, BAD = wbplot.GOOD, wbplot.BAD
PALE = "#f0efec"
DPI = 110

SENTENCE = "Le docteur Watson prend son chapeau et suit Holmes dans la rue sombre".split()
CHUNK = 5
EXCERPT = (3, 5)                                   # « prend son chapeau », words 3 to 5 (inclusive)
ROWS = [("sans recouvrement : la fenêtre avance de 5 mots", 0),
        ("recouvrement de 2 : la fenêtre avance de 3 mots", 2)]


def starts(n: int, size: int, overlap: int) -> list[int]:
    out, s = [], 0
    while True:
        out.append(s)
        if s + size >= n:
            return out
        s += size - overlap


def free_axes(fig):
    fig.set_layout_engine("none")
    ax = fig.add_axes((0, 0, 1, 1))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    return ax


# =====================================================================================================================
# anim_decoupage.gif
# =====================================================================================================================
N = len(SENTENCE)
X0, X1 = 0.02, 0.98
CELL = (X1 - X0) / N
FRAMES = ["intro", (1, "w"), (1, "v"), (2, "w"), (2, "v"), (3, "w"), (3, "v"), (4, "w"), (4, "v"), "end"]


def _x(i: float) -> float:
    return X0 + i * CELL


def _contains(s: int) -> bool:
    return s <= EXCERPT[0] and EXCERPT[1] <= min(s + CHUNK, N) - 1


def _cuts(s: int) -> bool:
    e = min(s + CHUNK, N) - 1
    inside = [w for w in range(EXCERPT[0], EXCERPT[1] + 1) if s <= w <= e]
    return 0 < len(inside) < EXCERPT[1] - EXCERPT[0] + 1


def _row(ax, top: float, title: str, overlap: int, step: int | None, verdict: bool, final: bool) -> None:
    ax.text(X0, top, title, fontsize=10.5, fontweight="bold", va="center", color=INK)
    y = top - 0.075                                         # the sentence
    h = 0.06
    for i, word in enumerate(SENTENCE):
        in_ex = EXCERPT[0] <= i <= EXCERPT[1]
        ax.add_patch(Rectangle((_x(i) + 0.002, y - h / 2), CELL - 0.004, h, fc=PALE if in_ex else "white",
                               ec=MUTED, lw=0.6))
        ax.text(_x(i) + CELL / 2, y, word, ha="center", va="center", fontsize=8.3, color=INK)
    ax.add_patch(Rectangle((_x(EXCERPT[0]), y - h / 2 - 0.006), (EXCERPT[1] - EXCERPT[0] + 1) * CELL,
                           h + 0.012, fc="none", ec=INK, lw=1.8))
    windows = starts(N, CHUNK, overlap)
    shown = len(windows) if final else (0 if step is None else min(step, len(windows)))
    for c in range(shown):                                  # the chunks made so far, one bar per chunk
        s = windows[c]
        e = min(s + CHUNK, N)
        current = (not final) and step is not None and c == step - 1 and step <= len(windows)
        yb = y - 0.07 - 0.042 * c
        color = ORANGE if current else BLUE
        ax.add_patch(FancyBboxPatch((_x(s) + 0.004, yb - 0.015), (e - s) * CELL - 0.008, 0.03,
                                    boxstyle="round,pad=0.0,rounding_size=0.008", fc=color, ec="none",
                                    alpha=1.0 if current else 0.55))
        ax.text(_x(s) + 0.008, yb, f"chunk {c}", fontsize=7.6, color="white", va="center", ha="left",
                fontweight="bold")
        if current:                                         # the window on the sentence
            ax.add_patch(Rectangle((_x(s), y - h / 2 - 0.012), (e - s) * CELL, h + 0.024, fc="none", ec=ORANGE,
                                   lw=2.6))
        if (current and verdict) or final:
            if _contains(s):
                text, col = "✓ contient tout l'extrait", GOOD
            elif _cuts(s):
                text, col = "✗ coupe l'extrait", BAD
            else:
                text, col = "", MUTED
            if text:
                ax.text(_x(e) + 0.01, yb, text, fontsize=8.2, color=col, va="center", ha="left",
                        fontweight="bold")
    if final:
        ok = any(_contains(s) for s in windows)
        ax.text(X0, top - 0.33, ("verdict : le chunk 1 garde « prend son chapeau » entier" if ok else
                                 "verdict : aucun chunk ne contient l'extrait entier"),
                fontsize=10, ha="left", va="center", color=GOOD if ok else BAD, fontweight="bold")


def _draw_decoupage(ax, t) -> None:
    frame = FRAMES[t]
    final = frame == "end"
    step = None if frame == "intro" or final else frame[0]
    verdict = frame not in ("intro", "end") and frame[1] == "v"
    head = ("Découper en chunks de 5 mots : l'extrait encadré survit-il au découpage ?" if frame == "intro" else
            "Les mêmes 13 mots, deux découpages" if final else f"pas {step} : la fenêtre orange devient un chunk")
    ax.text(0.5, 0.965, head, ha="center", va="center", fontsize=11.5, fontweight="bold", color=INK)
    _row(ax, 0.88, ROWS[0][0], ROWS[0][1], step, verdict, final)
    _row(ax, 0.44, ROWS[1][0], ROWS[1][1], step, verdict, final)
    ax.text(0.5, 0.025, "extrait cherché : « prend son chapeau » (mots 3 à 5, encadré)", ha="center", fontsize=8.6,
            color=MUTED)


def anim_decoupage() -> None:
    anim.gif(OUT / "anim_decoupage.gif", _draw_decoupage, frames=len(FRAMES), fps=1.7, hold_last=2.0,
             size=(720, 400), setup=free_axes)


# =====================================================================================================================
# flashcard images (no answer in the image)
# =====================================================================================================================
def save(fig, name: str) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / name, dpi=DPI, bbox_inches="tight", facecolor="white", metadata={"Software": None})
    plt.close(fig)


def anki_saturation() -> None:
    fig, ax = plt.subplots(figsize=(5.6, 3.4))
    f = np.arange(0, 21)
    for c, (label, k1) in enumerate([("A", 0.6), ("B", 1.5), ("C", 3.5)]):
        y = f * (k1 + 1) / (f + k1)
        ax.plot(f, y, marker="o", ms=3, color=C[c])
        ax.text(20.4, y[-1], label, color=C[c], fontsize=12, fontweight="bold", va="center")
    ax.plot(f[:6], f[:6], color=MUTED, ls="--", lw=1.0)
    ax.text(4.3, 4.7, "compte brut", color=MUTED, fontsize=9)
    ax.set_xlabel("occurrences du terme dans le document")
    ax.set_ylabel("contribution (sans l'idf)")
    ax.set_title("BM25 avec b = 0 : trois valeurs de k₁", fontsize=11)
    ax.set_xlim(0, 21.5)
    ax.set_xticks(range(0, 21, 5))
    ax.set_ylim(0, 5)
    ax.grid(color=wbplot.GRID, lw=0.6)
    save(fig, "anki_saturation.png")


def anki_lora() -> None:
    fig, ax = plt.subplots(figsize=(5.8, 3.2))
    ax.add_patch(Rectangle((0.3, 0.6), 2.4, 2.4, fc="#e9e8e4", ec=INK, lw=1.0))
    ax.text(1.5, 1.8, "W\nd × k\ngelée", ha="center", va="center", fontsize=11)
    ax.text(3.15, 1.8, "+", fontsize=18, ha="center", va="center")
    ax.add_patch(Rectangle((3.6, 0.6), 0.42, 2.4, fc=ORANGE, ec=INK, lw=1.0))
    ax.text(3.81, 0.45, "B : d × r", ha="center", va="top", fontsize=10)
    ax.add_patch(Rectangle((4.3, 2.58), 2.4, 0.42, fc=BLUE, ec=INK, lw=1.0))
    ax.text(5.5, 3.12, "A : r × k", ha="center", va="bottom", fontsize=10)
    ax.text(5.3, 1.6, "× α / r", fontsize=12, ha="center", va="center")
    ax.text(3.6, -0.15, "au départ : B₀ = ?", fontsize=11, ha="left", va="top", color=BAD, fontweight="bold")
    ax.set_xlim(0.1, 7.0)
    ax.set_ylim(-0.6, 3.5)
    ax.axis("off")
    save(fig, "anki_lora.png")


def figure_tool_loop() -> None:
    """The tool loop of §204.4 bis: the model writes, the program validates, runs and puts the result back."""
    from matplotlib.patches import FancyArrowPatch

    fig, ax = plt.subplots(figsize=(10.5, 4.4))

    def node(x, y, w, h, text, fc, ec=INK, lw=1.0, size=9.4, color=INK):
        ax.add_patch(FancyBboxPatch((x - w / 2, y - h / 2), w, h, boxstyle="round,pad=0.02,rounding_size=0.08",
                                    fc=fc, ec=ec, lw=lw))
        ax.text(x, y, text, ha="center", va="center", fontsize=size, color=color)

    def link(a, b, text="", color=INK, rad=0.0, dx=0.0, dy=0.12, style="-|>"):
        ax.add_patch(FancyArrowPatch(a, b, arrowstyle=style, mutation_scale=11, color=color, lw=1.3,
                                     connectionstyle=f"arc3,rad={rad}", shrinkA=3, shrinkB=3))
        if text:
            ax.text((a[0] + b[0]) / 2 + dx, (a[1] + b[1]) / 2 + dy, text, ha="center", va="bottom", fontsize=8.6,
                    color=color)

    node(1.2, 3.3, 2.1, 0.95, "question\n+ outils décrits en texte\n(message système)", "#ffffff", size=8.8)
    node(4.2, 3.3, 1.6, 0.95, "LLM", "#cde2fb", size=12)
    node(7.5, 3.3, 2.7, 0.95, "réponse du modèle :\ntexte, ou\n<tool_call>{JSON}</tool_call>", "#ffffff", size=8.8)
    node(7.5, 1.35, 2.7, 1.0, "ton programme\nvalide : JSON, outil connu,\narguments attendus", "#fde0cf", size=8.8)
    node(4.2, 1.35, 2.4, 1.0, "ton programme\nexécute l'outil\n(BM25, calculatrice…)", "#fde0cf", size=8.8)
    node(1.2, 1.35, 2.1, 0.95, "résultat → message\nde rôle « tool »", "#ffffff", size=8.8)
    node(10.0, 3.3, 1.6, 0.8, "réponse\nfinale", "#d5efd2", size=9.4)
    link((2.25, 3.3), (3.4, 3.3))
    link((5.0, 3.3), (6.15, 3.3), "génère")
    link((8.85, 3.3), (9.2, 3.3))
    ax.text(9.05, 3.85, "pas d'appel", ha="center", fontsize=8.4, color=wbplot.GOOD)
    link((7.5, 2.82), (7.5, 1.85), "appel", dx=0.32, dy=-0.05)
    link((6.15, 1.35), (5.4, 1.35), "valide", dy=0.1)
    link((3.0, 1.35), (2.25, 1.35))
    link((1.2, 1.83), (3.5, 2.85), "relancé avec tout l'historique", rad=-0.25, dx=-0.6, dy=0.15)
    ax.text(7.5, 0.55, "invalide : une erreur revient au modèle comme résultat", ha="center", fontsize=8.4, color=MUTED)
    ax.text(0.15, 0.2, "Limites : borne le nombre de tours (boucles) · le résultat est un texte que le modèle lit "
            "(injection) · chaque tour relit tout (coût)", ha="left", fontsize=8.8, color=BAD)
    ax.set_xlim(0, 11.0)
    ax.set_ylim(0.0, 4.1)
    ax.axis("off")
    save(fig, "boucle_outils.png")


def main() -> None:
    wbplot.set_style()
    anim_decoupage()
    figure_tool_loop()
    anki_saturation()
    anki_lora()


if __name__ == "__main__":
    main()
