#!/usr/bin/env python
"""Draw the SVG schemas of the README (session 80, A0-11/A0-12): deterministic, no matplotlib.

    python tools/readme_svg.py          # -> docs/figures/boucle_chapitre.svg, docs/figures/portfolio.svg

- ``boucle_chapitre.svg``: the loop of a chapter, six boxes in a ring (read the fiche, paper, notebook, tests,
  flashcards, journal), with the typical time and the files under each box;
- ``portfolio.svg``: « ton portfolio se construit », one milestone per part (A0-26).

Both are plain SVG with text (GitHub renders them, they stay searchable and zoomable); the colours come from
``wb.plot.CATEGORICAL`` (docs/VISUELS.md).
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from wb.plot import CATEGORICAL, TEXT, TEXT_MUTED  # noqa: E402

OUT = ROOT / "docs" / "figures"
FONT = "font-family='DejaVu Sans, Verdana, Arial, sans-serif'"

LOOP = [  # (title, time, files, colour)
    ("1. Lire la fiche", "bloc par bloc, 1 à 2 h en tout", "01_fiche.md", CATEGORICAL[0]),
    ("2. Papier ✏️", "quiz 🧠, rappels 🔁, calculs", "06_mes_reponses.md", CATEGORICAL[2]),
    ("3. Notebook 🔨", "prédire 🔮, coder, wb.check", "03_notebook.ipynb (ta copie)", CATEGORICAL[1]),
    ("4. Tests", "pytest tests/test_chXX_*.py", "mon_travail/mylearn/", CATEGORICAL[3]),
    ("5. Flashcards", "export_flashcards.py --chapter", "Anki, 10 min par jour", CATEGORICAL[0]),
    ("6. Journal", "3 lignes, un ✅ au moins", "suivi/journal.md", CATEGORICAL[2]),
]

PORTFOLIO = [  # (part, what becomes showable)
    ("0A", "un dépôt propre, des tests qui passent"),
    ("I", "MP1 : un détecteur de langue from scratch"),
    ("II", "MP2 : un protocole d'évaluation honnête"),
    ("III", "MP3 : un pipeline tabulaire, une model card"),
    ("IV", "MP4 : un mini-framework validé contre PyTorch"),
    ("V", "MP5 : un classifieur d'images livré en ligne de commande"),
    ("VI", "MP6 : un banc d'essai génératif"),
    ("B7", "une API et un paquet installable"),
    ("PF", "ton projet de bout en bout, soutenu"),
]


def _esc(text: str) -> str:
    return text.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def loop_svg() -> str:
    width, height = 760, 520
    cx, cy, radius = width / 2, height / 2 + 6, 190
    box_w, box_h = 196, 76
    parts = [f"<svg xmlns='http://www.w3.org/2000/svg' width='{width}' height='{height}' viewBox='0 0 {width} {height}' "
             f"role='img' aria-label='La boucle d un chapitre : lire la fiche, papier, notebook, tests, flashcards, journal'>",
             f"<rect width='{width}' height='{height}' fill='white'/>",
             f"<text x='{cx}' y='{cy - 14}' text-anchor='middle' {FONT} font-size='17' font-weight='bold' fill='{TEXT}'>"
             "La boucle d'un chapitre</text>",
             f"<text x='{cx}' y='{cy + 10}' text-anchor='middle' {FONT} font-size='12' fill='{TEXT_MUTED}'>"
             "10 à 25 h par chapitre, en séances de 2 h</text>",
             f"<text x='{cx}' y='{cy + 30}' text-anchor='middle' {FONT} font-size='12' fill='{TEXT_MUTED}'>"
             "python tools/start_chapter.py N, puis…</text>"]
    centers = []
    for i in range(len(LOOP)):
        angle = -math.pi / 2 + i * 2 * math.pi / len(LOOP)
        centers.append((cx + radius * math.cos(angle), cy + radius * math.sin(angle)))
    for i, (x, y) in enumerate(centers):           # arrows first, under the boxes
        nx, ny = centers[(i + 1) % len(centers)]
        dx, dy = nx - x, ny - y
        length = math.hypot(dx, dy)
        ux, uy = dx / length, dy / length
        # exit the source box and enter the target box where the segment crosses their borders (+ a 6 px margin)
        t = min(box_w / 2 / abs(ux) if ux else math.inf, box_h / 2 / abs(uy) if uy else math.inf) + 6
        x1, y1 = x + ux * t, y + uy * t
        x2, y2 = nx - ux * t, ny - uy * t
        parts.append(f"<line x1='{x1:.1f}' y1='{y1:.1f}' x2='{x2:.1f}' y2='{y2:.1f}' stroke='{TEXT_MUTED}' "
                     "stroke-width='2' marker-end='url(#arrow)'/>")
    parts.insert(2, f"<defs><marker id='arrow' markerWidth='10' markerHeight='10' refX='8' refY='3' orient='auto'>"
                    f"<path d='M0,0 L0,6 L9,3 z' fill='{TEXT_MUTED}'/></marker></defs>")
    for (title, time, files, colour), (x, y) in zip(LOOP, centers):
        left, top = x - box_w / 2, y - box_h / 2
        parts.append(f"<rect x='{left:.1f}' y='{top:.1f}' width='{box_w}' height='{box_h}' rx='10' fill='white' "
                     f"stroke='{colour}' stroke-width='2.5'/>")
        parts.append(f"<rect x='{left:.1f}' y='{top:.1f}' width='8' height='{box_h}' rx='4' fill='{colour}'/>")
        parts.append(f"<text x='{left + 18:.1f}' y='{top + 24:.1f}' {FONT} font-size='14' font-weight='bold' "
                     f"fill='{TEXT}'>{_esc(title)}</text>")
        parts.append(f"<text x='{left + 18:.1f}' y='{top + 44:.1f}' {FONT} font-size='11' fill='{TEXT}'>"
                     f"{_esc(time)}</text>")
        parts.append(f"<text x='{left + 18:.1f}' y='{top + 62:.1f}' {FONT} font-size='11' fill='{TEXT_MUTED}'>"
                     f"{_esc(files)}</text>")
    parts.append("</svg>")
    return "\n".join(parts) + "\n"


def portfolio_svg() -> str:
    width, step = 880, 92
    height = int(72 + (len(PORTFOLIO) - 1) * step * 0.55 + 30)
    parts = [f"<svg xmlns='http://www.w3.org/2000/svg' width='{width}' height='{height}' viewBox='0 0 {width} {height}' "
             "role='img' aria-label='Ton portfolio se construit : un livrable montrable par partie'>",
             f"<rect width='{width}' height='{height}' fill='white'/>",
             f"<text x='24' y='30' {FONT} font-size='16' font-weight='bold' fill='{TEXT}'>Ton portfolio se construit "
             "(ce qui devient montrable à chaque partie)</text>",
             f"<line x1='70' y1='52' x2='70' y2='{height - 14}' stroke='{TEXT_MUTED}' stroke-width='2'/>"]
    for i, (part, what) in enumerate(PORTFOLIO):
        y = 72 + i * step * 0.55
        colour = CATEGORICAL[i % 4]
        parts.append(f"<circle cx='70' cy='{y:.0f}' r='9' fill='{colour}' stroke='white' stroke-width='2'/>")
        parts.append(f"<text x='22' y='{y + 5:.0f}' text-anchor='middle' {FONT} font-size='13' font-weight='bold' "
                     f"fill='{TEXT}'>{_esc(part)}</text>")
        parts.append(f"<text x='92' y='{y + 5:.0f}' {FONT} font-size='13' fill='{TEXT}'>{_esc(what)}</text>")
    parts.append("</svg>")
    return "\n".join(parts) + "\n"


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "boucle_chapitre.svg").write_text(loop_svg(), encoding="utf-8")
    (OUT / "portfolio.svg").write_text(portfolio_svg(), encoding="utf-8")
    print(f"✅ {OUT.relative_to(ROOT)}/boucle_chapitre.svg et portfolio.svg écrits")
    return 0


if __name__ == "__main__":
    sys.exit(main())
