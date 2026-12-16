#!/usr/bin/env python
"""Draw the figures of chapter B11 (used by Claude).

    python tools/chapters/figures_chB11.py      # offline, a few seconds, deterministic (reads data/precomputed/chB11)

Writes into chapitres/b11_llm_eval/figures/:

- ``carte_chapitre.png``: the map of the chapter, from the question to the dashboard: retrieval, prompt, model,
  answer, each with the measure of its stage, and the log that feeds the dashboard;
- ``anim_juge_longueur.gif`` (+ PNG twin and step-by-step sheet, by ``wb.anim.gif``): the judge Qwen2.5-0.5B, without
  the reference, grades a right and a wrong answer padded with 0 to 6 content-free sentences; the mean grade of both
  rises with the length (judge.json, ``length``, ``noref``);
- ``anim_batch_p95.gif`` (+ twin and sheet): the batch size grows from 1 to 16 (SmolLM2, float32, two CPU cores,
  serving.json): the point (throughput, p95) moves, and the latencies of the 16 requests are drawn as bars;
- ``anki_kappa.png`` and ``anki_latences.png``: the images of two flashcards (a table of two graders, a histogram of
  latencies), without their answer.

No figure uses the numbers of an exercise: the GIFs show the length experiment and the float32 batches, which no
exercise asks for (B11.18 reads the batch-1 p95 and the batch-8 throughput through your function, the 🔮 B11.19 the
int8 runs); the flashcard images use invented numbers.
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from wb import anim  # noqa: E402
from wb import llm_eval_data as wbe  # noqa: E402
from wb import plot as wbplot  # noqa: E402

OUT = ROOT / "chapitres" / "b11_llm_eval" / "figures"
C = wbplot.CATEGORICAL
INK, MUTED = wbplot.TEXT, wbplot.TEXT_MUTED
BLUE, ORANGE, TEAL, YELLOW = C[0], C[1], C[2], C[3]
DPI = 110
MONO = "DejaVu Sans Mono"


def fr(x, digits: int = 1) -> str:
    return f"{x:.{digits}f}".replace(".", ",").replace("-", "−")


def save(fig, name: str) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / name, dpi=DPI, metadata={"Software": None})
    plt.close(fig)
    print(f"{name}: written")


# ---------------------------------------------------------------------------------------------------------------------
def box(ax, x, y, w, h, title, lines, color):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.08", fc="white", ec=color, lw=2))
    ax.text(x + w / 2, y + h - 0.18, title, ha="center", va="top", fontsize=10.5, fontweight="bold", color=INK)
    for k, line in enumerate(lines):
        ax.text(x + w / 2, y + h - 0.55 - 0.28 * k, line, ha="center", va="top", fontsize=8.6, color=MUTED)


def arrow(ax, x0, y0, x1, y1, color=INK):
    ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle="-|>", mutation_scale=13, lw=1.4, color=color))


def draw_map() -> None:
    fig, ax = plt.subplots(figsize=(10.5, 4.3))
    ax.set_xlim(0, 15)
    ax.set_ylim(0, 6)
    ax.axis("off")
    stages = [("Question", ["tapée par l'utilisateur", "(ou une attaque)"], MUTED),
              ("Retrieval", ["BM25, k passages", "recall@k, MRR"], BLUE),
              ("Prompt", ["consigne, passages", "tests d'injection"], YELLOW),
              ("Modèle", ["SmolLM2, Qwen2.5", "latence, tokens, int8"], ORANGE),
              ("Réponse", ["EM, F1, juge", "fidélité, hallucinations"], TEAL)]
    for k, (title, lines, color) in enumerate(stages):
        x = 0.2 + 2.6 * k
        box(ax, x, 3.3, 2.2, 1.6, title, lines, color)
        if k:
            arrow(ax, x - 0.38, 4.1, x - 0.02, 4.1)
    ax.text(7.5, 5.55, "Évaluer hors ligne : une mesure par étage", ha="center", fontsize=12, fontweight="bold")
    box(ax, 3.0, 0.25, 3.4, 1.9, "Journal", ["question, passages, réponse", "latence, tokens, version"], MUTED)
    box(ax, 8.4, 0.25, 4.6, 1.9, "Tableau de bord", ["dérive des questions (score, langue)",
                                                     "« je ne sais pas », p95",
                                                     "échantillon noté, avec intervalle"], BLUE)
    arrow(ax, 11.6, 3.28, 4.7, 2.18, MUTED)
    arrow(ax, 6.45, 1.2, 8.35, 1.2)
    ax.text(7.4, 1.38, "chaque semaine", ha="center", fontsize=8.5, color=MUTED)
    ax.text(0.25, 2.6, "Surveiller en production", fontsize=12, fontweight="bold")
    fig.tight_layout()
    save(fig, "carte_chapitre.png")


# ---------------------------------------------------------------------------------------------------------------------
LENGTH = wbe.judge_length(ref=False)
LEVELS = sorted(LENGTH["level"].unique())
MEANS = LENGTH.groupby(["answer", "level"])[["words", "mean_grade"]].mean()


FILLERS = wbe.judge()["prompts"]["fillers"]


def draw_length_frame(ax, step):
    t, shown_point = step // 2, step % 2 == 1      # even frame: the sentence that comes; odd frame: its grade
    ax.set_xlim(0, 75)
    ax.set_ylim(0.9, 2.05)
    ax.axhline(2, color="#e4e3df", lw=1)
    for label, color, marker, name in (("right", BLUE, "o", "réponse juste"), ("wrong", ORANGE, "s", "réponse fausse")):
        rows = MEANS.loc[label]
        ax.plot(rows["words"], rows["mean_grade"], color=MUTED, lw=1, ls=":", alpha=0.0)
        shown = rows.loc[: LEVELS[t]] if shown_point or t == 0 else rows.loc[: LEVELS[t - 1]]
        ax.plot(shown["words"], shown["mean_grade"], color=color, lw=2, marker=marker, ms=6, label=name)
        last = shown.iloc[-1]
        ax.text(last["words"] + 1.2, last["mean_grade"] + (0.035 if label == "right" else -0.06),
                fr(last["mean_grade"], 2), color=color, fontsize=9, family=MONO)
    ax.set_xlabel("longueur de la réponse (mots)")
    ax.set_ylabel("note moyenne du juge (0 à 2)")
    ax.legend(loc="lower right", fontsize=9)
    ax.set_title(f"Le même contenu + {LEVELS[t]} phrase{'s' if LEVELS[t] > 1 else ''} creuse{'s' if LEVELS[t] > 1 else ''}",
                 fontsize=11, fontweight="bold", loc="left")
    added = "« The answer is X. »" if t == 0 else f"+ « {FILLERS[(t - 1) % len(FILLERS)]} »"
    ax.text(1, 1.97, added, fontsize=8.5, color=INK if not shown_point else MUTED, va="top", family=MONO)


def draw_length_gif() -> None:
    anim.gif(OUT / "anim_juge_longueur.gif", draw_length_frame, frames=2 * len(LEVELS), fps=2, hold_last=2.5,
             size=(640, 380))


# ---------------------------------------------------------------------------------------------------------------------
SERVE = wbe.serving_table()
F32 = SERVE[SERVE["dtype"] == "float32"].set_index("batch")
BATCHES = list(F32.index)


def setup_batch(fig):
    return fig.subplots(1, 2, gridspec_kw={"width_ratios": [1, 1.25]})


def draw_batch_frame(axes, step):
    t, shown_point = step // 2, step % 2 == 1      # even frame: the bars of the new batch; odd frame: its point
    ax, bx = axes
    p95 = [float(np.percentile(F32.loc[b, "latencies"], 95)) for b in BATCHES]
    thr = [float(F32.loc[b, "throughput"]) for b in BATCHES]
    ax.set_xlim(0, max(thr) * 1.35)
    ax.set_ylim(0, max(p95) * 1.15)
    ax.plot(thr[: t + shown_point], p95[: t + shown_point], color=MUTED, lw=1, ls="--")
    for k in range(t):
        ax.plot(thr[k], p95[k], "o", color=BLUE, ms=6, alpha=0.5)
        ax.text(thr[k], p95[k] + max(p95) * 0.03, str(BATCHES[k]), fontsize=8, color=MUTED, ha="center")
    if shown_point:
        ax.plot(thr[t], p95[t], "o", color=ORANGE, ms=10)
        ax.text(thr[t], p95[t] + max(p95) * 0.04, f"batch {BATCHES[t]}", fontsize=9, color=ORANGE, ha="center",
                fontweight="bold")
    ax.set_xlabel("débit (requêtes / s)")
    ax.set_ylabel("latence p95 (s)")
    ax.set_title("Débit contre p95", fontsize=11, fontweight="bold", loc="left")
    lat = np.asarray(F32.loc[BATCHES[t], "latencies"])
    times = np.asarray(F32.loc[BATCHES[t], "batch_times"])
    b = BATCHES[t]
    gap = 1 / wbe.serving()["arrival_per_s"]
    wait = np.array([gap * (b - 1 - i) for _ in times for i in range(b)])
    run = np.array([tt for tt in times for _ in range(b)])
    order = np.argsort(lat, kind="stable")
    x = np.arange(len(lat))
    bx.bar(x, run[order], color=BLUE, label="durée du batch")
    bx.bar(x, wait[order], bottom=run[order], color=YELLOW, label="attente du remplissage")
    bx.axhline(np.percentile(lat, 95), color=ORANGE, ls="--", lw=1.5)
    bx.text(len(lat) - 0.5, np.percentile(lat, 95) + 0.4, f"p95 = {fr(np.percentile(lat, 95))} s", ha="right",
            fontsize=9, color=ORANGE, family=MONO)
    bx.set_ylim(0, max(p95) * 1.15)
    bx.set_xticks([0, 5, 10, 15], ["1", "6", "11", "16"])
    bx.set_xlabel("les 16 requêtes, de la plus rapide à la plus lente")
    bx.set_title(f"Batch de {b} : {fr(F32.loc[b, 'throughput'], 2)} req/s", fontsize=11, fontweight="bold", loc="left")
    bx.legend(loc="upper left", fontsize=8)


def draw_batch_gif() -> None:
    anim.gif(OUT / "anim_batch_p95.gif", draw_batch_frame, frames=2 * len(BATCHES), fps=2, hold_last=2.5,
             size=(720, 330), setup=setup_batch)


# ---------------------------------------------------------------------------------------------------------------------
def draw_anki() -> None:
    fig, ax = plt.subplots(figsize=(6.4, 2.8))
    ax.axis("off")
    table = [["", "juge : juste", "juge : faux"], ["humain : juste", "45", "5"], ["humain : faux", "5", "45"]]
    t = ax.table(cellText=table, loc="center left", cellLoc="center", colWidths=[0.24, 0.18, 0.18], bbox=[0, 0.1, 0.62, 0.8])
    t.set_fontsize(10)
    ax.text(0.68, 0.55, "Accord brut ?\nAccord attendu\npar hasard ?\nKappa ?", fontsize=11, va="center", color=INK,
            transform=ax.transAxes)
    save(fig, "anki_kappa.png")

    fig, ax = plt.subplots(figsize=(6.4, 2.9))
    times = np.array([0.6] * 6 + [0.7] * 6 + [0.8] * 4 + [0.9] * 2 + [3.5, 4.0])
    ax.bar(np.arange(len(times)), np.sort(times), color=BLUE)
    ax.set_ylim(0, 4.5)
    ax.set_xlabel("20 requêtes, de la plus rapide à la plus lente")
    ax.set_ylabel("latence (s)")
    ax.set_title("Moyenne, p50 ou p95 : lequel annoncer, et pourquoi ?", fontsize=10.5, fontweight="bold", loc="left")
    fig.tight_layout()
    save(fig, "anki_latences.png")


def main() -> int:
    wbplot.set_style()
    draw_map()
    draw_anki()
    draw_length_gif()
    draw_batch_gif()
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import schemas                        # session 81: the box-and-arrow diagram(s) of 211.1 and 211.4
    schemas.draw("b11")
    return 0


if __name__ == "__main__":
    sys.exit(main())
