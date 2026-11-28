#!/usr/bin/env python
"""Draw the figures of chapter 29 (used by Claude).

    python tools/chapters/figures_ch29.py

Writes into chapitres/ch29_datasets/figures/:
- checklist_dataset.png: the « check-list d'un dataset », eight questions to ask before training, each with the
  command that answers it and the exercise that trains it (the map of the chapter; reused by the CP6 synthesis and
  by PF.3 of the final project: keep its name);
- anim_fuite_temps.gif (+ its PNG twin): a daily series split at random, then by time; the same model predicts a
  test day from the two closest training days; at random, one of them is often the next day (the future), and the
  error looks smaller than it will be;
- anki_manquants.png, anki_decoupage_temps.png, anki_classe_rare.png: the images of three flashcards (no answer
  written in them).

Everything is synthetic and seeded: no number of an exercise (the trap dataset of 29.16, Adult of 29.12, the counts
of 29.2) appears here. Running the script twice writes the same bytes.
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch  # noqa: E402
from matplotlib.ticker import FuncFormatter, ScalarFormatter  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from wb import anim  # noqa: E402
from wb import plot as wbplot  # noqa: E402

OUT = ROOT / "chapitres" / "ch29_datasets" / "figures"
C = wbplot.CATEGORICAL
BLUE, ORANGE, TEAL, YELLOW = C[0], C[1], C[2], C[3]
INK, MUTED = wbplot.TEXT, wbplot.TEXT_MUTED
BAD = wbplot.BAD
DPI = 110


def fr(value: float, digits: int = 1) -> str:
    """A number the French way: decimal comma, true minus sign."""
    return f"{value:.{digits}f}".replace(".", ",").replace("-", "−")


def french_number(value: float, _pos=None) -> str:
    return f"{value:,.10g}".replace(",", " ").replace(".", ",").replace("-", "−")


def save(fig, name: str) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    for ax in fig.axes:
        for axis in (ax.xaxis, ax.yaxis):
            if (axis.get_scale() == "linear" and axis.get_visible()
                    and isinstance(axis.get_major_formatter(), ScalarFormatter)):
                axis.set_major_formatter(FuncFormatter(french_number))
    fig.savefig(OUT / name, dpi=DPI, bbox_inches="tight", metadata={"Software": None})
    plt.close(fig)


# ---------------------------------------------------------------------------------------------------------------------
# 1. The check-list of a dataset (A6-52): eight boxes in three families
# ---------------------------------------------------------------------------------------------------------------------
CHECKLIST = [
    # (family, title, question, how to see it, exercises)
    (0, "Licence", "Commercial ? Attribution ?\n« Recherche seulement » ?",
     "dataset card ; license:…", "29.5 · 29.11"),
    (0, "Source et histoire", "Qui l'a collecté, quand ?\nRetiré ? Révision figée ?",
     "revision= ; SHA-256", "29.10 · 29.15"),
    (1, "Taille vraie", "Exemples, classes : combien ?\nMesure, ne recopie pas.",
     "X.shape ; value_counts()", "29.7"),
    (1, "Manquants déguisés", "−999, « ? », une date en 1900\njouent les valeurs manquantes.",
     "describe() : min, max", "29.12 · 29.16"),
    (1, "Doublons", "Exacts ou presque : la même\nphoto recadrée des deux côtés.",
     "duplicated() ; hachage ; groupes", "29.13 · 29.16"),
    (2, "Fuite", "Une colonne qui recopie la cible ?\nUne info du futur ?",
     "crosstab ; découper par le temps", "29.13 · 29.16"),
    (2, "Classes rares", "Une classe à 2 % ? L'accuracy\nne la verra pas.",
     "value_counts(normalize=True)", "29.2 · 29.16"),
    (2, "Décalage", "Le test vient-il d'ailleurs,\ncomme l'usage réel ?",
     "un test d'une autre source", "29.9 · 29.14"),
]
FAMILIES = [("Le droit et l'histoire", BLUE), ("Ce qu'il contient", ORANGE), ("Ce qu'il permet de mesurer", TEAL)]


def checklist() -> None:
    fig = plt.figure(figsize=(10.5, 6.2))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 100)
    ax.set_ylim(-2.5, 60)
    ax.axis("off")
    ax.text(50, 57.2, "Check-list d'un dataset : huit questions avant d'entraîner", ha="center", va="center",
            fontsize=15, fontweight="bold", color=INK)
    # the legend of the three families, as coloured labels
    x = 13.0
    for name, color in FAMILIES:
        ax.add_patch(FancyBboxPatch((x, 52.4), 2.2, 1.6, boxstyle="round,pad=0.1", fc=color, ec="none"))
        ax.text(x + 3.0, 53.2, name, va="center", fontsize=10.5, color=INK)
        x += 26.5
    w, h, gap = 23.0, 23.0, 1.6
    x0, y_top = (100 - 4 * w - 3 * gap) / 2, 49.5
    for k, (fam, title, question, how, exercises) in enumerate(CHECKLIST):
        row, col = divmod(k, 4)
        x, y = x0 + col * (w + gap), y_top - (row + 1) * h - row * gap
        color = FAMILIES[fam][1]
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.0,rounding_size=1.2", fc="white",
                                    ec=color, lw=2.0))
        ax.add_patch(FancyBboxPatch((x, y + h - 5.2), w, 5.2, boxstyle="round,pad=0.0,rounding_size=1.2", fc=color,
                                    ec=color, lw=2.0))
        ax.add_patch(plt.Rectangle((x + 0.08, y + h - 5.2), w - 0.16, 1.5, fc=color, ec="none"))   # square bottom
        ax.add_patch(plt.Rectangle((x + 1.2, y + h - 4.0), 2.6, 2.6, fc="white", ec="white"))   # the box to tick
        ax.text(x + 2.5, y + h - 2.7, str(k + 1), ha="center", va="center", fontsize=11, fontweight="bold",
                color=color)
        ax.text(x + 4.8, y + h - 2.6, title, ha="left", va="center", fontsize=12 if len(title) < 16 else 11, fontweight="bold", color="white")
        ax.text(x + 1.3, y + h - 7.0, question, ha="left", va="top", fontsize=9.6, color=INK, linespacing=1.35)
        ax.text(x + 1.3, y + 8.3, "Comment le voir", ha="left", va="center", fontsize=8.6, color=MUTED,
                style="italic")
        ax.text(x + 1.3, y + 5.8, how, ha="left", va="center", fontsize=8.6, color=INK, family="DejaVu Sans Mono")
        ax.plot([x + 1.3, x + w - 1.3], [y + 3.6, y + 3.6], color="#e4e3df", lw=1)
        ax.text(x + 1.3, y + 1.8, "S'entraîner : Ex " + exercises, ha="left", va="center", fontsize=8.9, color=INK)
    ax.text(50, -1.0, "Coche les huit cases pour le dataset de ton projet final, puis écris ce que tu as trouvé dans sa "
            "data card (section « Limites et biais »).", ha="center", va="center", fontsize=9.6, color=MUTED)
    save(fig, "checklist_dataset.png")


# ---------------------------------------------------------------------------------------------------------------------
# 2. The leak through time (GIF): a daily series, split at random, then by time
# ---------------------------------------------------------------------------------------------------------------------
N_DAYS = 60
_rng = np.random.default_rng(3)
DAYS = np.arange(1, N_DAYS + 1)
SALES = 30 + 7 * np.sin(2 * np.pi * DAYS / 21) + 0.12 * DAYS + _rng.normal(0, 0.8, N_DAYS)


def _random_split() -> np.ndarray:
    """0 = train, 1 = validation, 2 = test, for each day; 70/15/15 at random (seeded)."""
    rng = np.random.default_rng(7)
    split = np.zeros(N_DAYS, dtype=int)
    order = rng.permutation(N_DAYS)
    split[order[:9]] = 1
    split[order[9:18]] = 2
    return split


def _time_split() -> np.ndarray:
    split = np.zeros(N_DAYS, dtype=int)
    split[42:51] = 1
    split[51:] = 2
    return split


SPLITS = [_random_split(), _time_split()]
TITLES = ["Au hasard", "Par le temps"]


def neighbours(split: np.ndarray, day_index: int) -> list[int]:
    """The two training days closest in time to a day (ties: the earlier first): what the model uses."""
    train = np.flatnonzero(split == 0)
    order = sorted(train, key=lambda j: (abs(j - day_index), j))
    return sorted(order[:2])


def prediction(split: np.ndarray, day_index: int) -> float:
    return float(SALES[neighbours(split, day_index)].mean())


TESTS = [np.flatnonzero(s == 2) for s in SPLITS]
ERRORS = [np.array([abs(prediction(s, i) - SALES[i]) for i in t]) for s, t in zip(SPLITS, TESTS)]
N_TEST = len(TESTS[0])                     # 9 test days in each split
N_STEPS = 5                                # the first five test days, one per frame
LAST = 2 + N_STEPS                         # the final frame: every prediction and the two mean errors
MARKERS = [("o", BLUE, "entraînement"), ("s", TEAL, "validation"), ("^", ORANGE, "test")]


def _setup(fig):
    top = fig.add_axes([0.075, 0.575, 0.91, 0.36])      # fixed positions: the panels never move between frames
    bottom = fig.add_axes([0.075, 0.115, 0.91, 0.36], sharex=top)
    return top, bottom


def _draw_panel(ax, p: int, t: int) -> None:
    split, tests, errors = SPLITS[p], TESTS[p], ERRORS[p]
    ax.set_xlim(0, N_DAYS + 1)
    ax.set_ylim(8, 58)
    ax.set_yticks([20, 30, 40])
    ax.plot(DAYS, SALES, color=MUTED, lw=1.0, alpha=0.6, zorder=1)
    if t == 0:
        ax.scatter(DAYS, SALES, s=16, color=MUTED, zorder=2)
    else:
        for code, (marker, color, _label) in enumerate(MARKERS):
            mask = split == code
            ax.scatter(DAYS[mask], SALES[mask], s=20 if code else 16, marker=marker, color=color, zorder=3)
    shown = 0 if t < 2 else (N_TEST if t >= LAST else t - 1)
    for k in range(shown):
        i = tests[k]
        current = k == shown - 1 and t < LAST
        ax.plot([DAYS[i]], [prediction(split, i)], marker="x", ms=7 if current else 5, mew=2 if current else 1.4,
                color=INK, zorder=4)
        if current:
            nb = neighbours(split, i)
            ax.axvspan(DAYS[min(nb + [i])] - 0.5, DAYS[max(nb + [i])] + 0.5, color=YELLOW, alpha=0.25, lw=0, zorder=0)
            for j in nb:
                future = j > i
                arrow = FancyArrowPatch((DAYS[j], SALES[j]), (DAYS[i], prediction(split, i)), arrowstyle="-|>",
                                        mutation_scale=12, lw=2.0, color=BAD if future else INK,
                                        linestyle="-" if future else "--", shrinkA=3, shrinkB=4, zorder=5)
                ax.add_patch(arrow)
            uses_future = any(j > i for j in neighbours(split, i))
            note = (f"jour {DAYS[i]} prédit avec les jours {' et '.join(str(DAYS[j]) for j in neighbours(split, i))}"
                    + (" : l'un est dans le futur" if uses_future else " : le passé seulement"))
            ax.text(0.99, 0.04, note, transform=ax.transAxes, ha="right", va="bottom", fontsize=8.6,
                    color=BAD if uses_future else INK, family="DejaVu Sans Mono")
    title = TITLES[p]
    if shown:
        title += f" : erreur moyenne {fr(errors[:shown].mean())} sur {shown} jour{'s' if shown > 1 else ''} de test"
    ax.tick_params(labelbottom=p == 1)
    ax.set_title(title, fontsize=10.5, loc="left", pad=4)
    ax.set_ylabel("ventes", fontsize=9)
    ax.tick_params(labelsize=8.5)


def _draw_gif(axes, t: int) -> None:
    for p, ax in enumerate(axes):
        ax.clear()
        _draw_panel(ax, p, t)
    axes[1].set_xlabel("jour", fontsize=9)
    if t >= 1:
        handles = [plt.Line2D([], [], ls="", marker=m, color=c, label=lab) for m, c, lab in MARKERS]
        handles.append(plt.Line2D([], [], ls="", marker="x", color=INK, label="prédiction"))
        axes[0].legend(handles=handles, loc="upper left", fontsize=8, ncol=4, frameon=False,
                       bbox_to_anchor=(0.0, 1.0), handletextpad=0.2, columnspacing=0.8)
    if t >= LAST:
        axes[1].text(0.01, 0.93, "le même modèle, honnête : il ne voit jamais demain", transform=axes[1].transAxes,
                     ha="left", va="top", fontsize=8.6, color=INK)
        axes[0].text(0.99, 0.04, "trop belle : le modèle a souvent vu le lendemain", transform=axes[0].transAxes,
                     ha="right", va="bottom", fontsize=8.6, color=BAD)


def leak_gif() -> None:
    anim.gif(OUT / "anim_fuite_temps.gif", _draw_gif, frames=list(range(LAST + 1)), fps=1.0, hold_last=3.0,
             size=(720, 420), setup=_setup, colors=64)


# ---------------------------------------------------------------------------------------------------------------------
# 3. The images of three flashcards (no answer written in them)
# ---------------------------------------------------------------------------------------------------------------------
def anki_missing() -> None:
    rng = np.random.default_rng(3)
    temps = rng.normal(17, 5, 960)
    values = np.concatenate([temps, np.full(40, -999.0)])
    fig, ax = plt.subplots(figsize=(6, 3))
    ax.hist(values, bins=np.arange(-1010, 51, 10), color=BLUE)
    ax.set_xlabel("température (°C)")
    ax.set_ylabel("nombre de lignes")
    ax.set_title("Une colonne d'un dataset de relevés météo", loc="left")
    save(fig, "anki_manquants.png")


def anki_time_split() -> None:
    split = SPLITS[0]
    fig, ax = plt.subplots(figsize=(7, 2.6))
    ax.plot(DAYS, SALES, color=MUTED, lw=1.0, alpha=0.6)
    for code, (marker, color, label) in enumerate(MARKERS):
        mask = split == code
        ax.scatter(DAYS[mask], SALES[mask], s=20, marker=marker, color=color, label=label, zorder=3)
    ax.set_xlabel("jour")
    ax.set_ylabel("ventes")
    ax.set_xlim(0, N_DAYS + 1)
    ax.legend(loc="upper left", fontsize=8.5, ncol=3, frameon=False)
    ax.set_title("Prévoir les ventes du jour : le découpage proposé", loc="left")
    save(fig, "anki_decoupage_temps.png")


def anki_rare_class() -> None:
    fig, ax = plt.subplots(figsize=(5.5, 3))
    counts = [9_700, 300]
    bars = ax.bar(["transaction normale", "fraude"], counts, color=[BLUE, ORANGE], width=0.55)
    for bar, n in zip(bars, counts):
        ax.text(bar.get_x() + bar.get_width() / 2, n + 150, french_number(n), ha="center", fontsize=10)
    ax.set_ylim(0, 11_000)
    ax.set_ylabel("exemples de test")
    ax.set_title("Le test d'un détecteur de fraude", loc="left")
    save(fig, "anki_classe_rare.png")


def main() -> int:
    wbplot.set_style()
    checklist()
    leak_gif()
    anki_missing()
    anki_time_split()
    anki_rare_class()
    print(f"✅ figures of ch. 29 written to {OUT.relative_to(ROOT)}; mean test errors of the GIF: "
          f"random {ERRORS[0].mean():.2f}, by time {ERRORS[1].mean():.2f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
