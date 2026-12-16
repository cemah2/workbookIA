#!/usr/bin/env python
"""Draw the figures of chapter B10 (used by Claude).

    python tools/chapters/figures_chB10.py      # offline, a few seconds, deterministic

Writes into chapitres/b10_sql/figures/:

- ``schema_boutique.png``: the map of the chapter, the relational schema of the shop (four tables, their primary keys,
  three foreign keys drawn as arrows) and the three tables of the threads (penguins, california, lines);
- ``jointures.png``: one small table of customers and one of orders, and what INNER JOIN, LEFT JOIN and the anti-join
  keep, row by row, with their counts;
- ``fenetre_vs_groupby.png``: the same seven rows summarised by GROUP BY (two rows) and by a window function (seven
  rows, each with its running sum and its LAG);
- ``anim_jointure_avenir.gif`` (+ its PNG twin and step-by-step sheet, written by ``wb.anim.gif``): the timeline of
  three customers, the reference date that slides month by month, the window of the features and that of the label;
  for each customer, what the point-in-time count sees and what the join without a date sees;
- ``anki_jointure.png`` and ``anki_fuite.png``: the images of two flashcards (a result to recognise, a timeline where
  one feature leaks), without their answer.

No figure uses the tables or numbers of an exercise: the customers, orders and dates are invented for the figures
(they are not those of ✏️ B10.2 or B10.4, nor rows of the shop).
"""

from __future__ import annotations

import datetime as dt
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from wb import anim  # noqa: E402
from wb import plot as wbplot  # noqa: E402

OUT = ROOT / "chapitres" / "b10_sql" / "figures"
C = wbplot.CATEGORICAL
INK, MUTED = wbplot.TEXT, wbplot.TEXT_MUTED
BLUE, ORANGE, TEAL, YELLOW = C[0], C[1], C[2], C[3]
DPI = 110
MONO = "DejaVu Sans Mono"


def fr(x, digits: int = 0) -> str:
    text = f"{x:,.{digits}f}".replace(",", " ").replace(".", ",")
    return text.replace("-", "−")


def save(fig, name: str) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / name, dpi=DPI, metadata={"Software": None})
    plt.close(fig)
    print(f"{name}: written")


# ---------------------------------------------------------------------------------------------------------------------
# The schema (map of the chapter)
# ---------------------------------------------------------------------------------------------------------------------
def table_box(ax, x, y, name, columns, color, width=2.9, row=0.34):
    """A table drawn as a box: its name in a band, then one line per column (key columns marked)."""
    height = row * (len(columns) + 1) + 0.1
    ax.add_patch(FancyBboxPatch((x, y - height), width, height, boxstyle="round,pad=0.02,rounding_size=0.08",
                                fc="white", ec=color, lw=2))
    ax.add_patch(Rectangle((x, y - row - 0.05), width, row + 0.05, fc=color, ec=color))
    ax.text(x + 0.12, y - row / 2 - 0.03, name, color="white", fontweight="bold", va="center", fontsize=11,
            family=MONO)
    anchors = {}
    for k, (col, tag) in enumerate(columns):
        yy = y - row * (k + 1.5) - 0.05
        weight = "bold" if tag == "PK" else "normal"
        ax.text(x + 0.12, yy, col, va="center", fontsize=9.5, family=MONO, fontweight=weight, color=INK)
        if tag:
            ax.text(x + width - 0.12, yy, tag, va="center", ha="right", fontsize=8.5,
                    color=color if tag == "PK" else MUTED, fontweight="bold")
        anchors[col] = (x, x + width, yy)
    return anchors


def draw_schema() -> None:
    fig, ax = plt.subplots(figsize=(11, 5.6))
    ax.set_xlim(0, 18.2)
    ax.set_ylim(-0.2, 6.2)
    ax.axis("off")
    w = 3.3
    cu = table_box(ax, 0.2, 5.9, "customers", [("customer_id", "PK"), ("signup_date", ""), ("country", "NULL ?"),
                                                 ("channel", ""), ("birth_year", "NULL ?")], BLUE, width=w)
    orders = table_box(ax, 5.3, 5.9, "orders", [("order_id", "PK"), ("customer_id", "FK"), ("product_id", "FK"),
                                                ("ordered_at", ""), ("quantity", ""), ("unit_price", ""),
                                                ("status", ""), ("coupon", "NULL ?")], ORANGE, width=w)
    pr = table_box(ax, 10.4, 5.9, "products", [("product_id", "PK"), ("name", ""), ("category", "NULL ?"),
                                                ("price", "")], TEAL, width=w)
    ev = table_box(ax, 0.2, 2.95, "events", [("event_id", "PK"), ("customer_id", "FK"), ("event_at", ""),
                                             ("event_type", ""), ("device", "NULL ?")], YELLOW, width=w)

    def arrow(src, dst, color, rad):
        ax.add_patch(FancyArrowPatch(src, dst, arrowstyle="-|>", mutation_scale=14, lw=1.6, color=color,
                                     connectionstyle=f"arc3,rad={rad}"))

    arrow((orders["customer_id"][0], orders["customer_id"][2]), (cu["customer_id"][1], cu["customer_id"][2]), ORANGE, -0.3)
    arrow((orders["product_id"][1], orders["product_id"][2]), (pr["product_id"][0], pr["product_id"][2]), ORANGE, 0.3)
    arrow((ev["customer_id"][1], ev["customer_id"][2]), (cu["customer_id"][1] - 0.6, cu["birth_year"][2] - 0.25),
          YELLOW, 0.35)
    ax.text(4.45, 4.35, "un client,\nplusieurs\ncommandes", fontsize=8.5, color=MUTED, ha="center")
    ax.text(9.55, 4.35, "un produit,\nplusieurs\ncommandes", fontsize=8.5, color=MUTED, ha="center")
    ax.text(5.3, 0.55, "Chaque flèche va d'une clé étrangère (FK) vers la clé primaire (PK) qu'elle désigne ;\n"
                       "une jointure suit une flèche. « NULL ? » : la colonne peut être vide.", fontsize=9.5,
            color=INK, va="center")
    x0 = 14.5
    ax.text(x0, 5.75, "Les fils rouges", fontsize=10.5, fontweight="bold", color=INK)
    for k, (name, desc) in enumerate((("penguins", "344 manchots, des NULL"), ("california", "4 000 districts"),
                                      ("lines", "Verne, ligne à ligne"))):
        y = 5.3 - 0.95 * k
        ax.add_patch(FancyBboxPatch((x0, y - 0.75), 3.5, 0.75, boxstyle="round,pad=0.02,rounding_size=0.08",
                                    fc="white", ec=MUTED, lw=1.4))
        ax.text(x0 + 0.12, y - 0.22, name, family=MONO, fontsize=9.5, va="center", fontweight="bold")
        ax.text(x0 + 0.12, y - 0.55, desc, fontsize=8.5, va="center", color=MUTED)
    ax.set_title("La base du chapitre : la boutique (quatre tables reliées par des clés) et les fils rouges",
                 fontsize=12, fontweight="bold", loc="left")
    save(fig, "schema_boutique.png")


# ---------------------------------------------------------------------------------------------------------------------
# Joins
# ---------------------------------------------------------------------------------------------------------------------
CUSTOMERS_FIG = [10, 11, 12, 13]                       # invented for the figure
ORDERS_FIG = [(101, 10), (102, 10), (103, 11), (104, 15)]  # (order_id, customer_id): 15 is unknown


def grid_table(ax, x, y, header, rows, colors=None, width=1.1, row=0.38, title=""):
    if title:
        ax.text(x, y + 0.25, title, fontsize=10, fontweight="bold", va="bottom", color=INK)
    for j, h in enumerate(header):
        ax.add_patch(Rectangle((x + j * width, y - row), width, row, fc="#e4e3df", ec=MUTED, lw=0.8))
        ax.text(x + (j + 0.5) * width, y - row / 2, h, ha="center", va="center", fontsize=8.5, family=MONO)
    for i, r in enumerate(rows):
        for j, v in enumerate(r):
            fc = (colors[i] if colors else "white")
            ax.add_patch(Rectangle((x + j * width, y - row * (i + 2)), width, row, fc=fc, ec=MUTED, lw=0.8))
            ax.text(x + (j + 0.5) * width, y - row * (i + 1.5), "NULL" if v is None else str(v), ha="center",
                    va="center", fontsize=9, family=MONO, color=MUTED if v is None else INK)


def draw_joins() -> None:
    fig, ax = plt.subplots(figsize=(10.5, 3.3))
    ax.set_xlim(0, 14.6)
    ax.set_ylim(1.2, 4.6)
    ax.axis("off")
    grid_table(ax, 0.1, 3.7, ["customer_id"], [[c] for c in CUSTOMERS_FIG], width=1.9, title="customers (c)")
    grid_table(ax, 2.4, 3.7, ["order_id", "customer_id"], [list(o) for o in ORDERS_FIG], width=1.9,
               title="orders (o)")
    inner = [(c, o) for c in CUSTOMERS_FIG for o, oc in ORDERS_FIG if oc == c]
    left = [(c, o) for c in CUSTOMERS_FIG for o in ([o for o, oc in ORDERS_FIG if oc == c] or [None])]
    anti = [(c,) for c in CUSTOMERS_FIG if not any(oc == c for _, oc in ORDERS_FIG)]
    grid_table(ax, 6.9, 3.7, ["c.id", "o.id"], inner, width=1.2, title=f"JOIN\n{len(inner)} lignes")
    grid_table(ax, 9.75, 3.7, ["c.id", "o.id"], left, width=1.2,
               colors=["white" if o is not None else "#fde7dd" for _, o in left], title=f"LEFT JOIN\n{len(left)} lignes")
    grid_table(ax, 12.6, 3.7, ["c.id"], anti, width=1.4, colors=["#fde7dd"] * len(anti),
               title=f"anti-jointure\n{len(anti)} lignes")
    ax.set_title("Trois jointures sur les mêmes tables (ON o.customer_id = c.customer_id)", fontsize=12,
                 fontweight="bold", loc="left")
    save(fig, "jointures.png")


# ---------------------------------------------------------------------------------------------------------------------
# A window keeps the rows
# ---------------------------------------------------------------------------------------------------------------------
ROWS_FIG = [("X", "03-02", 12), ("X", "03-09", 30), ("X", "03-15", 18), ("Y", "03-01", 25), ("Y", "03-04", 5),
            ("Y", "03-20", 40), ("Y", "03-28", 10)]


def draw_window() -> None:
    fig, ax = plt.subplots(figsize=(10.5, 3.9))
    ax.set_xlim(0, 17.2)
    ax.set_ylim(0.3, 4.75)
    ax.axis("off")
    colors = [("#dbe8f8" if r[0] == "X" else "#fdf0cc") for r in ROWS_FIG]
    grid_table(ax, 0.1, 3.7, ["client", "jour", "montant"], [list(r) for r in ROWS_FIG], colors=colors, width=1.25,
               title="la table\n7 lignes")
    sums = {}
    for c, _, m in ROWS_FIG:
        sums[c] = sums.get(c, 0) + m
    grid_table(ax, 4.4, 3.7, ["client", "SUM"], [[c, s] for c, s in sums.items()],
               colors=["#dbe8f8", "#fdf0cc"], width=1.25, title="GROUP BY client\n2 lignes")
    running, prev, out = {}, {}, []
    for c, d, m in ROWS_FIG:
        running[c] = running.get(c, 0) + m
        out.append([c, d, m, running[c], prev.get(c)])
        prev[c] = d
    grid_table(ax, 7.6, 3.7, ["client", "jour", "montant", "cumul", "LAG(jour)"], out, colors=colors, width=1.9,
               title="fenêtre : PARTITION BY client ORDER BY jour\n7 lignes")
    ax.set_title("Une fenêtre garde les lignes", fontsize=12, fontweight="bold", loc="left")
    save(fig, "fenetre_vs_groupby.png")


# ---------------------------------------------------------------------------------------------------------------------
# The GIF: the join that looks into the future
# ---------------------------------------------------------------------------------------------------------------------
D0 = dt.date(2024, 1, 1)                               # invented timeline (not the shop of the notebook)
TIMELINE = {"client A": [20, 55, 95, 130, 160, 200, 230, 260, 300, 330],
            "client B": [10, 40, 75, 110, 140, 175],
            "client C": [30, 120, 210, 250, 280, 310, 340, 355]}
WINDOW, HORIZON = 90, 60
AS_OF_DAYS = list(range(120, 301, 15))                # the reference date, every 15 days


def draw_gif_frame(ax, t):
    as_of = AS_OF_DAYS[t]
    ax.set_xlim(-5, 450)
    ax.set_ylim(-0.9, len(TIMELINE) + 0.35)
    ax.axvspan(as_of - WINDOW, as_of, color=BLUE, alpha=0.13)
    ax.axvspan(as_of, as_of + HORIZON, color=TEAL, alpha=0.12)
    ax.axvline(as_of, color=INK, lw=1.6)
    ax.text(as_of, len(TIMELINE) - 0.45, f"date de référence : jour {as_of}", ha="center", va="bottom", fontsize=8.5,
            bbox=dict(fc="white", ec="none", pad=1.0))
    ax.text(as_of - WINDOW / 2, -0.75, "fenêtre des features", ha="center", fontsize=8, color=BLUE)
    ax.text(as_of + HORIZON / 2, -0.75, "label", ha="center", fontsize=8, color=TEAL)
    for row, (name, days) in enumerate(TIMELINE.items()):
        y = len(TIMELINE) - 1 - row
        ax.hlines(y, 0, 365, color="#e4e3df", lw=1)
        for d in days:
            future = d >= as_of
            ax.plot(d, y, "o", ms=7, color=ORANGE if future else BLUE, alpha=1.0 if not future else 0.85,
                    mec=INK if future else BLUE, mew=0.6)
        honest = sum(as_of - WINDOW <= d < as_of for d in days)
        leaky = sum(as_of - WINDOW <= d for d in days)
        ax.text(370, y + 0.14, f"à la date : {honest}", family=MONO, fontsize=8.5, color=BLUE, va="center")
        ax.text(370, y - 0.2, f"sans date : {leaky}", family=MONO, fontsize=8.5, color=ORANGE, va="center")
    ax.set_yticks(range(len(TIMELINE)), list(TIMELINE)[::-1])
    ax.set_xticks([0, 90, 181, 273, 365], ["janv.", "avril", "juil.", "oct.", "déc."])
    ax.set_title("Compter les commandes : avec « < date » (bleu) ou sans (orange)", fontsize=11,
                 fontweight="bold", loc="left")


def draw_gif() -> None:
    def setup(fig):
        return fig.subplots(1, 1)

    anim.gif(OUT / "anim_jointure_avenir.gif", draw_gif_frame, frames=len(AS_OF_DAYS), fps=3, hold_last=2.5,
             size=(720, 330), setup=setup)


# ---------------------------------------------------------------------------------------------------------------------
# Flashcard images (no answer drawn)
# ---------------------------------------------------------------------------------------------------------------------
def draw_anki() -> None:
    fig, ax = plt.subplots(figsize=(6.6, 3.0))
    ax.set_xlim(0, 10.5)
    ax.set_ylim(-0.2, 3.3)
    ax.axis("off")
    grid_table(ax, 0.1, 2.8, ["id"], [[1], [2], [3]], width=1.0, title="a")
    grid_table(ax, 1.6, 2.8, ["a_id", "x"], [[1, "p"], [1, "q"], [4, "r"]], width=1.0, title="b")
    grid_table(ax, 4.4, 2.8, ["a.id", "b.x"], [[1, "p"], [1, "q"], [2, None], [3, None]], width=1.1,
               colors=["white", "white", "#fde7dd", "#fde7dd"], title="résultat")
    ax.text(7.0, 2.3, "Quelle jointure de a\net b donne ce résultat,\net pourquoi 4 lignes ?", fontsize=10.5,
            va="top", color=INK)
    save(fig, "anki_jointure.png")

    fig, ax = plt.subplots(figsize=(6.6, 2.6))
    ax.set_xlim(-5, 200)
    ax.set_ylim(-0.8, 1.6)
    ax.axis("off")
    as_of = 120
    ax.add_patch(Rectangle((as_of - 90, 0.0), 90, 0.85, color=BLUE, alpha=0.12, lw=0))
    ax.vlines(as_of, 0.0, 1.05, color=INK, lw=1.5)
    ax.hlines(0.4, 0, 195, color="#e4e3df")
    for d in (40, 70, 100, 135, 170):
        ax.plot(d, 0.4, "o", ms=8, color=MUTED)
    ax.text(as_of + 3, 0.95, "date du label", ha="left", fontsize=9)
    ax.text(0, -0.45, "f₁ = COUNT(*) des commandes du client\nf₂ = COUNT(*) des commandes avec ordered_at < date",
            fontsize=9, family=MONO, va="center")
    ax.text(0, 1.3, "Laquelle des deux features fuit ?", fontsize=10.5, fontweight="bold", va="center")
    save(fig, "anki_fuite.png")


def main() -> int:
    wbplot.set_style()
    draw_schema()
    draw_joins()
    draw_window()
    draw_anki()
    draw_gif()
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import schemas                        # session 81: the box-and-arrow diagram(s) of 210.2 and 210.7
    schemas.draw("b10")
    return 0


if __name__ == "__main__":
    sys.exit(main())
