"""The conventions of a converted chapter sheet (BIBLE §12 and §14, AMÉLIORATIONS §2.3 to §2.8, session 80).

Every chapter sheet follows the conventions of the pedagogical pass (``SHEETS``: all the chapters of the syllabus but
the checkpoints and the final project); the sheet of a book chapter is recognised as converted by its annexe « Si
tu lis Glassner » (``syllabus.converted``). Every rule is a function ``check_<rule>(...) -> list[str]`` whose messages name the rule
and the sheet; each rule is tested on every sheet and on a fake sheet (``tmp_path``), so that a rule is known to
catch what it must.

Rules (one test each):
- ✋ at least ``MIN_STOPS`` boxes « ✋ **Arrête-toi — … », each followed by a ``<details>`` within ``STOP_DETAILS_LINES``
  lines (§2.3);
- 🎯 « Où tu vas t'en servir » between the objectives and « L'essentiel en 10 lignes », five labelled lines in order,
  the exercise ids it cites exist, the « 20 minutes » line cites only ★ or ★★ exercises of the chapter (§2.4);
- at most ``MAX_VISIBLE_WORDS`` visible words (outside the ``<details>`` blocks; same counter as syllabus.py) (§2.5);
- the book: no « Le livre, corrigé » outside the annexe « 📖 Si tu lis Glassner », at most one mention of
  « le livre » / « Glassner » / « p. NNN » in the visible text (the header line), the annexe exists, and the chapter
  has its section in ``annexes/errata_livre.md`` (§2.6); the 🕰️ boxes say « **En 2018 :** », never « **Le livre :** »,
  and keep at most ``MAX_UPDATE_WORDS`` visible words (§2.5, §14);
- an image before the first displayed formula (§2.7, rule 2). Approximation, documented here: the rule « a figure
  before every formula that introduces a key concept » cannot be checked without knowing the concepts; the test
  checks that the FIRST image of the sheet (``![…](…)``) comes before its first ``$$`` block outside the
  ``<details>``, which is what the « carte du chapitre » of « L'essentiel en 10 lignes » guarantees. The audits list
  the sections that still open with a formula; the independent reviewer of each chapter reads them;
- flashcards: 15 to 20 cards, at least ``MIN_CALC_CARDS`` tagged ``dlwb::chXX::calcule``, at least ``MIN_IMAGE_CARDS``
  tagged ``dlwb::chXX::image`` with an existing ``<img src="figures/anki_…png">`` (§2.8);
- visuals: at least one ``figures/anim_*.gif`` shown by the sheet, with its PNG twin and the link « version fixe »
  (unless the chapter is in ``ANIM_EXEMPT``), at least one ``wb.widgets`` / ``wbw.`` call in the exercise notebook
  (unless in ``WIDGET_EXEMPT``), and no ``application/vnd.jupyter.widget-view+json`` output in the solutions
  notebook (§2.7).
For every published chapter: an optional exercise of the contract is listed « (facultatif) » in
the table of its exercise notebook (§2.2).
"""

from __future__ import annotations

import csv
import io
import json
import re
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools"))

import syllabus  # noqa: E402

# --- every sheet: the chapters of the contract, checkpoints and final project aside ("0A", "8", "B3") -------------------
SHEETS: list[str] = [cid for cid in syllabus.ORDER if not syllabus.is_cp(cid)]

ANIM_EXEMPT = {"1", "11", "29", "B7"}      # no animation required (AMÉLIORATIONS §2.7, rule 1)
WIDGET_EXEMPT = {"B7"}                     # no widget required

MIN_STOPS = 4
STOP_DETAILS_LINES = 6
MAX_VISIBLE_WORDS = syllabus.FICHE_VISIBLE_WORDS_MAX
MAX_UPDATE_WORDS = 120
MIN_CARDS, MAX_CARDS = 15, 20
MIN_CALC_CARDS, MIN_IMAGE_CARDS = 3, 2
TARGET_LABELS = ["**Mini-projet :**", "**Entretien :**", "**Métier :**", "**Ce que tu sauras montrer :**",
                 "**Si tu n'as que 20 minutes ce soir :**"]
ESSENTIAL_HEADING = "L'essentiel en 10 lignes"
GLASSNER_SUMMARY = "📖 Si tu lis Glassner"
ERRATA = ROOT / "annexes" / "errata_livre.md"

STOP = re.compile(r"^> ✋ \*\*Arrête-toi — ")
TARGET = re.compile(r"^> 🎯 \*\*Où tu vas t'en servir\*\*\s*$")
UPDATE = re.compile(r"^> 🕰️ \*\*Mise à jour")
DETAILS = re.compile(r"<details\b.*?</details>", re.S | re.I)
IMAGE = re.compile(r"!\[[^\]]*\]\(([^)\s]+)")
EXERCISE_ID = re.compile(r"\b((?:\d+|0A|0B|B\d+)\.(?:[QRE]?\d+))\b")
BOOK = re.compile(r"\ble livre\b|\bGlassner\b|\bp\. ?\d{2,4}\b", re.I)


# --- helpers --------------------------------------------------------------------------------------------------------
def _chapters() -> dict[str, dict]:
    return syllabus.load()


def sheet_path(ch: dict) -> Path:
    return ROOT / "chapitres" / ch["dir"] / "01_fiche.md"


def visible_text(text: str) -> str:
    """The sheet without its ``<details>`` blocks (blank lines keep the line numbers)."""
    return DETAILS.sub(lambda m: "\n" * m.group(0).count("\n"), text)


def glassner_annexe(text: str) -> str | None:
    """The folded annexe « 📖 Si tu lis Glassner », or None."""
    for block in DETAILS.findall(text):
        if GLASSNER_SUMMARY in block.split("</summary>")[0]:
            return block
    return None


def _label(path: Path) -> str:
    return str(path.relative_to(ROOT)) if path.is_relative_to(ROOT) else str(path)


# --- the rules ------------------------------------------------------------------------------------------------------
def check_stops(text: str, path: Path) -> list[str]:
    """✋: at least MIN_STOPS boxes, each followed by a <details> within STOP_DETAILS_LINES lines."""
    lines, problems, count = text.splitlines(), [], 0
    for i, line in enumerate(lines):
        if not STOP.match(line):
            continue
        count += 1
        window = lines[i + 1:i + 1 + STOP_DETAILS_LINES]
        if not any("<details" in w for w in window):
            problems.append(f"{_label(path)}:{i + 1}: rule ✋: expected a <details> with the answer within "
                            f"{STOP_DETAILS_LINES} lines of « {line[:60]}… »")
        if "<details" in line:
            problems.append(f"{_label(path)}:{i + 1}: rule ✋: the answer must not be on the line of the question")
    if count < MIN_STOPS:
        problems.append(f"{_label(path)}: rule ✋: expected at least {MIN_STOPS} boxes « > ✋ **Arrête-toi — … », "
                        f"found {count}")
    return problems


def check_target(text: str, path: Path, exercises: dict[str, dict], cid: str) -> list[str]:
    """🎯: after the objectives and before « L'essentiel en 10 lignes »; five labels in order; ids that exist; the
    « 20 minutes » line cites ★ or ★★ exercises of the chapter only."""
    lines = text.splitlines()
    starts = [i for i, line in enumerate(lines) if TARGET.match(line)]
    if len(starts) != 1:
        return [f"{_label(path)}: rule 🎯: expected exactly one box « > 🎯 **Où tu vas t'en servir** », found "
                f"{len(starts)}"]
    start = starts[0]
    problems = []
    essential = next((i for i, line in enumerate(lines) if line.startswith("#") and ESSENTIAL_HEADING in line), None)
    objectives = next((i for i, line in enumerate(lines) if line.startswith("#") and "Objectifs" in line), None)
    if essential is None or start > essential:
        problems.append(f"{_label(path)}:{start + 1}: rule 🎯: the box comes before the heading « {ESSENTIAL_HEADING} »")
    if objectives is None or start < objectives:
        problems.append(f"{_label(path)}:{start + 1}: rule 🎯: the box comes after the objectives of the chapter")
    body = []
    for line in lines[start + 1:]:
        if not line.startswith(">"):
            break
        body.append(line[1:].strip())
    items = [b for b in body if b.startswith("- ")]
    if len(items) != len(TARGET_LABELS) or len(body) != len(items):
        problems.append(f"{_label(path)}:{start + 1}: rule 🎯: expected exactly {len(TARGET_LABELS)} lines « > - **…:** », "
                        f"found {len(items)} (and {len(body) - len(items)} other line(s))")
    for item, label in zip(items, TARGET_LABELS):
        if not item.startswith("- " + label):
            problems.append(f"{_label(path)}:{start + 1}: rule 🎯: expected the label « {label} », got « {item[:50]} »")
    cited = [i for item in items for i in EXERCISE_ID.findall(item) if not re.match(r"MP\d", i)]
    unknown = [i for i in cited if i not in exercises]
    if unknown:
        problems.append(f"{_label(path)}:{start + 1}: rule 🎯: the ids {unknown} are not in the syllabus")
    if len(items) == len(TARGET_LABELS):
        quick = items[-1]
        for i in EXERCISE_ID.findall(quick):
            ex = exercises.get(i)
            if ex is None:
                continue
            if syllabus.exercise_chapter(i) != cid:
                problems.append(f"{_label(path)}:{start + 1}: rule 🎯: the « 20 minutes » line cites {i}, "
                                f"which is not an exercise of ch. {cid}")
            elif ex["stars"] > 2:
                problems.append(f"{_label(path)}:{start + 1}: rule 🎯: the « 20 minutes » line cites {i} "
                                f"({'★' * ex['stars']}); only ★ or ★★ exercises belong there")
    return problems


def check_budget(text: str, path: Path) -> list[str]:
    """At most MAX_VISIBLE_WORDS words outside the <details> blocks (the counter of syllabus.py)."""
    words = syllabus.fiche_words(text)
    if words["visible"] > MAX_VISIBLE_WORDS:
        return [f"{_label(path)}: rule budget: {words['visible']} visible words, at most {MAX_VISIBLE_WORDS} "
                f"(fold the rest in « 📚 Pour aller plus loin » or the annexe « {GLASSNER_SUMMARY} »; "
                f"{words['folded']} words are folded)"]
    return []


def check_book(text: str, path: Path, cid: str, errata: Path = ERRATA, has_book: bool = True) -> list[str]:
    """The book lives in the annexe « 📖 Si tu lis Glassner »: no « Le livre, corrigé » outside it, at most one
    visible mention of the book (the header line), the annexe exists, and the chapter has its errata section.
    A chapter without a book chapter (0A, 0B, bonus) needs neither the annexe nor the errata section."""
    problems = []
    visible = visible_text(text)
    annexe = glassner_annexe(text)
    if annexe is None and has_book:
        problems.append(f"{_label(path)}: rule book: expected a folded annexe « <details><summary>{GLASSNER_SUMMARY} "
                        f"— … » at the end of the sheet")
    for i, line in enumerate(text.splitlines(), 1):
        if "Le livre, corrigé" in line and (annexe is None or line not in annexe):
            problems.append(f"{_label(path)}:{i}: rule book: « Le livre, corrigé » belongs to the annexe "
                            f"« {GLASSNER_SUMMARY} » (a real trap stays as « ⚠️ **Piège classique — … », without "
                            f"« le livre »)")
    mentions = [(i, m.group(0)) for i, line in enumerate(visible.splitlines(), 1) for m in BOOK.finditer(line)]
    if len(mentions) > 1:
        where = ", ".join(f"l. {i} « {m} »" for i, m in mentions[:6])
        problems.append(f"{_label(path)}: rule book: {len(mentions)} visible mentions of the book, at most one "
                        f"(the header line « Livre : vol. … »): {where}")
    anchor = f'id="ch{cid.lower()}"'
    if not has_book:
        return problems
    if not errata.exists() or (anchor not in errata.read_text(encoding="utf-8")
                               and f"## Chapitre {cid} " not in errata.read_text(encoding="utf-8")):
        problems.append(f"{_label(path)}: rule book: expected a section for ch. {cid} in {_label(errata)} "
                        f"(« <a id=\"ch{cid.lower()}\"></a> » or « ## Chapitre {cid} … »)")
    return problems


def check_updates(text: str, path: Path) -> list[str]:
    """🕰️: « **En 2018 :** » (never « **Le livre :** ») and at most MAX_UPDATE_WORDS visible words per box."""
    problems = []
    lines = visible_text(text).splitlines()
    for i, line in enumerate(lines):
        if not UPDATE.match(line):
            continue
        box = [line]
        for nxt in lines[i + 1:]:
            if not nxt.startswith(">") or nxt.strip() == ">":
                break
            box.append(nxt)
        joined = " ".join(box)
        if "**Le livre :**" in joined or "**En 2018 :**" not in joined:
            problems.append(f"{_label(path)}:{i + 1}: rule 🕰️: expected the field « **En 2018 :** » "
                            f"(« **Le livre :** » is the old form)")
        words = len(joined.split())
        if words > MAX_UPDATE_WORDS:
            problems.append(f"{_label(path)}:{i + 1}: rule 🕰️: {words} visible words, at most {MAX_UPDATE_WORDS} "
                            f"(fold the rest in a <details>)")
    return problems


def check_image_before_formula(text: str, path: Path) -> list[str]:
    """The first image of the sheet comes before its first displayed formula ($$ … $$) outside the <details>."""
    visible = visible_text(text)
    image = IMAGE.search(visible)
    formula = re.search(r"^\s*\$\$", visible, re.M)
    if formula is None:
        return []
    if image is None or image.start() > formula.start():
        line = visible[:formula.start()].count("\n") + 1
        return [f"{_label(path)}:{line}: rule image-before-formula: the first displayed formula comes before any "
                f"image; the « carte du chapitre » (a figure) goes with « {ESSENTIAL_HEADING} »"]
    return []


def read_cards(path: Path) -> list[tuple[str, str, str]]:
    rows = list(csv.reader(io.StringIO(path.read_text(encoding="utf-8-sig")), delimiter=";"))
    cards = []
    for number, row in enumerate(rows, 1):
        if not row or all(not c.strip() for c in row) or row[0].startswith("#"):
            continue
        if number == 1 and [c.strip().lower() for c in row[:3]] == ["front", "back", "tags"]:
            continue
        if len(row) == 3:
            cards.append(tuple(c.strip() for c in row))
    return cards


def chapter_tag(cid: str) -> str:
    """The tag prefix of a chapter's cards: ``dlwb::ch08::`` for « 8 », ``dlwb::ch00a::`` for « 0A », ``dlwb::b3::``."""
    if cid.startswith("B"):
        return f"dlwb::{cid.lower()}::"
    if cid.startswith("0"):
        return f"dlwb::ch0{cid.lower()}::"
    return f"dlwb::ch{int(cid):02d}::"


def check_flashcards(path: Path, cid: str) -> list[str]:
    """15 to 20 cards; at least MIN_CALC_CARDS « calcule » and MIN_IMAGE_CARDS « image » cards whose PNG exists."""
    if not path.exists():
        return [f"{_label(path)}: rule flashcards: file missing"]
    cards = read_cards(path)
    tag_ch = chapter_tag(cid)
    problems = []
    if not MIN_CARDS <= len(cards) <= MAX_CARDS:
        problems.append(f"{_label(path)}: rule flashcards: {len(cards)} cards, expected {MIN_CARDS} to {MAX_CARDS}")
    calc = [c for c in cards if tag_ch + "calcule" in c[2].split()]
    if len(calc) < MIN_CALC_CARDS:
        problems.append(f"{_label(path)}: rule flashcards: {len(calc)} card(s) tagged {tag_ch}calcule, at least "
                        f"{MIN_CALC_CARDS} (a numbered mini-case on the front, the result and its line on the back)")
    images = [c for c in cards if tag_ch + "image" in c[2].split()]
    if len(images) < MIN_IMAGE_CARDS:
        problems.append(f"{_label(path)}: rule flashcards: {len(images)} card(s) tagged {tag_ch}image, at least "
                        f"{MIN_IMAGE_CARDS} (front: <img src=\"figures/anki_<sujet>.png\"> and a question)")
    for front, _, _ in images:
        m = re.search(r'<img src="([^"]+)"', front)
        if not m:
            problems.append(f"{_label(path)}: rule flashcards: an « image » card has no <img src=\"…\"> on its front")
        elif not (path.parent / m.group(1)).exists():
            problems.append(f"{_label(path)}: rule flashcards: the image {m.group(1)} of a card does not exist")
    return problems


def check_visuals(folder: Path, cid: str) -> list[str]:
    """A GIF (with PNG twin and link) in the sheet, a widget in the exercise notebook, no widget view in the
    solutions notebook."""
    problems = []
    sheet = folder / "01_fiche.md"
    text = sheet.read_text(encoding="utf-8") if sheet.exists() else ""
    gifs = [t for t in IMAGE.findall(text) if t.lower().endswith(".gif")]
    if cid not in ANIM_EXEMPT and not gifs:
        problems.append(f"{_label(sheet)}: rule visuals: expected at least one animation "
                        f"« ![…](figures/anim_<sujet>.gif) » (docs/VISUELS.md)")
    for gif in gifs:
        name = Path(gif).name
        if not name.startswith("anim_"):
            problems.append(f"{_label(sheet)}: rule visuals: the animation {gif} must be named anim_<sujet>.gif")
        if not (folder / gif).exists():
            problems.append(f"{_label(sheet)}: rule visuals: the animation {gif} does not exist")
        elif not (folder / gif).with_suffix(".png").exists():
            problems.append(f"{_label(sheet)}: rule visuals: the animation {gif} has no PNG twin")
        elif gif[:-4] + ".png" not in text:
            problems.append(f"{_label(sheet)}: rule visuals: the sheet does not link the PNG twin of {gif} "
                            f"(« [version fixe](…png) »)")
    for sheet_png in re.findall(r"\[pas à pas\]\(([^)\s]+)\)", text):     # V10: the step-by-step contact sheet
        if not (folder / sheet_png).exists():
            problems.append(f"{_label(sheet)}: rule visuals: the step-by-step sheet {sheet_png} does not exist "
                            f"(written by wb.anim.gif next to the GIF)")
    notebook = folder / "03_notebook.ipynb"
    if cid not in WIDGET_EXEMPT:
        source = ""
        if notebook.exists():
            cells = json.loads(notebook.read_text(encoding="utf-8"))["cells"]
            source = "\n".join("".join(c["source"]) for c in cells if c["cell_type"] == "code")
        if not re.search(r"\bwb\.widgets\b|\bwbw\.", source):
            problems.append(f"{_label(notebook)}: rule visuals: expected at least one manipulation "
                            f"(« wb.widgets… » or « wbw.… ») in the exercise notebook")
    solutions = folder / "05_solutions.ipynb"
    if solutions.exists() and "application/vnd.jupyter.widget-view+json" in solutions.read_text(encoding="utf-8"):
        problems.append(f"{_label(solutions)}: rule visuals: a widget view is saved in the solutions notebook; "
                        f"re-run it with run_all_notebooks.py --inplace (static fallback)")
    return problems


def check_optional_in_table(folder: Path, ch: dict) -> list[str]:
    """Every optional exercise of the contract is listed « (facultatif) » in the exercise notebook."""
    notebook = folder / "03_notebook.ipynb"
    optional = [e["id"] for e in ch["exercises"] if syllabus.is_optional(e) and e["file"] == "03"]
    if not optional or not notebook.exists():
        return []
    cells = json.loads(notebook.read_text(encoding="utf-8"))["cells"]
    markdown = "\n".join("".join(c["source"]) for c in cells if c["cell_type"] == "markdown")
    problems = []
    for eid in optional:
        row = re.search(rf"^\|[^\n]*\| {re.escape(eid)} \|([^\n]*)$", markdown, re.M)
        if row is None or "(facultatif)" not in row.group(1):
            problems.append(f"{_label(notebook)}: rule optional: expected « (facultatif) » on the table row of {eid}")
        if not re.search(rf"^### Ex {re.escape(eid)} — [^\n]*facultatif :", markdown, re.M):
            problems.append(f"{_label(notebook)}: rule optional: expected « · *facultatif : …* » in the header of {eid}")
    return problems


# --- the converted sheets -------------------------------------------------------------------------------------------
@pytest.fixture(scope="module")
def chapters():
    return _chapters()


@pytest.fixture(scope="module")
def exercises(chapters):
    return {e["id"]: e for ch in chapters.values() for e in ch["exercises"]}


def test_every_sheet_is_published_and_converted(chapters):
    """All 42 sheets are converted and published (39, then the bonus chapters B9 to B11 of 2026-12); those of a book
    chapter (1 to 29) end with their annexe « Si tu lis Glassner », the marker of ``syllabus.converted`` (0A, 0B and
    the bonus chapters have no book chapter)."""
    assert len(SHEETS) == 42, SHEETS
    for cid in SHEETS:
        assert syllabus.published(chapters[cid]), f"expected chapter {cid} to be published"
        has_book = bool((chapters[cid].get("book") or {}).get("chapter"))
        assert syllabus.converted(chapters[cid]) == has_book, (
            f"expected the sheet of {cid} to {'carry' if has_book else 'not carry'} « {syllabus.CONVERTED_MARK} »")


@pytest.mark.parametrize("cid", SHEETS)
def test_converted_sheet_has_its_stop_boxes(chapters, cid):
    path = sheet_path(chapters[cid])
    problems = check_stops(path.read_text(encoding="utf-8"), path)
    assert not problems, "\n".join(problems)


@pytest.mark.parametrize("cid", SHEETS)
def test_converted_sheet_says_where_it_serves(chapters, exercises, cid):
    path = sheet_path(chapters[cid])
    problems = check_target(path.read_text(encoding="utf-8"), path, exercises, cid)
    assert not problems, "\n".join(problems)


@pytest.mark.parametrize("cid", SHEETS)
def test_converted_sheet_keeps_its_budget(chapters, cid):
    path = sheet_path(chapters[cid])
    problems = check_budget(path.read_text(encoding="utf-8"), path)
    assert not problems, "\n".join(problems)


@pytest.mark.parametrize("cid", SHEETS)
def test_converted_sheet_keeps_the_book_in_its_annexe(chapters, cid):
    path = sheet_path(chapters[cid])
    text = path.read_text(encoding="utf-8")
    has_book = bool((chapters[cid].get("book") or {}).get("chapter"))
    problems = check_book(text, path, cid, has_book=has_book) + check_updates(text, path)
    assert not problems, "\n".join(problems)


@pytest.mark.parametrize("cid", SHEETS)
def test_converted_sheet_shows_an_image_before_its_first_formula(chapters, cid):
    path = sheet_path(chapters[cid])
    problems = check_image_before_formula(path.read_text(encoding="utf-8"), path)
    assert not problems, "\n".join(problems)


@pytest.mark.parametrize("cid", SHEETS)
def test_converted_sheet_gives_one_duration(chapters, cid):
    """The « Feuille de route » repeats the « Temps total estimé » of the header (VL V4: 18 h in the header, 22 h
    three lines below, after the book reading left the time)."""
    import re

    path = ROOT / "chapitres" / chapters[cid]["dir"] / "01_fiche.md"
    text = path.read_text(encoding="utf-8")
    header = re.search(r"\*\*Temps total estimé\*\* \| ≈ ([\d,]+) h", text)
    road = re.search(r"\*\*Temps :\*\* ≈ ([\d,]+) h", text)
    if header and road:
        assert header.group(1) == road.group(1), (
            f"{path.relative_to(ROOT)}: expected the « Feuille de route » to say ≈ {header.group(1)} h, as the header "
            f"(« Temps total estimé »), got ≈ {road.group(1)} h")

@pytest.mark.parametrize("cid", SHEETS)
def test_converted_chapter_has_its_flashcards(chapters, cid):
    problems = check_flashcards(ROOT / "chapitres" / chapters[cid]["dir"] / "flashcards.csv", cid)
    assert not problems, "\n".join(problems)


@pytest.mark.parametrize("cid", SHEETS)
def test_converted_chapter_has_its_visuals(chapters, cid):
    problems = check_visuals(ROOT / "chapitres" / chapters[cid]["dir"], cid)
    assert not problems, "\n".join(problems)


def test_optional_exercises_are_marked_in_every_published_notebook(chapters):
    problems = []
    for cid, ch in chapters.items():
        if syllabus.is_cp(cid) or not ch.get("dir") or not syllabus.published(ch):
            continue
        problems += check_optional_in_table(ROOT / "chapitres" / ch["dir"], ch)
    assert not problems, "\n".join(problems)


# --- each rule on a fake sheet --------------------------------------------------------------------------------------
STOP_BOX = ("> ✋ **Arrête-toi — {s}** — Une question ?\n> Écris ta réponse avant de lire la suite.\n>\n"
            "> <details><summary>Réponse</summary>\n>\n> La réponse.\n>\n> </details>\n")
TARGET_BOX = ("> 🎯 **Où tu vas t'en servir**\n"
              "> - **Mini-projet :** MP2.3 : ton `kfold_indices` choisit α.\n"
              "> - **Entretien :** « comment as-tu découpé tes données ? » (💼 8.E1).\n"
              "> - **Métier :** le protocole, avant le score.\n"
              "> - **Ce que tu sauras montrer :** une validation croisée écrite à la main.\n"
              "> - **Si tu n'as que 20 minutes ce soir :** ✏️ {quick}, les dix premières flashcards.\n")


def fake_sheet(quick="8.1", stops=4, book_lines=1, annexe=True, image_first=True, extra=""):
    parts = ["# Ch. 8 — Entraînement et test", "",
             "**Livre :** vol. 1, ch. 8, p. 253-280 · **Temps :** 10 h" if book_lines else "**Temps :** 10 h", "",
             "## Objectifs d'apprentissage", "", "- calculer un score", "",
             TARGET_BOX.format(quick=quick), "## L'essentiel en 10 lignes", "", "Dix lignes."]
    if image_first:
        parts += ["", "![La carte du chapitre](figures/carte.png)", "", "*À regarder : le flux.*"]
    parts += ["", "## 8.1 · Un concept", "", "$$ s = 1 $$", ""]
    parts += [STOP_BOX.format(s=f"concept {k}") for k in range(stops)]
    parts += ["> 🕰️ **Mise à jour (2026) — sujet** — **En 2018 :** ceci · **Aujourd'hui :** cela · "
              "**Faut-il quand même l'apprendre ?** Oui. · *Source :* [x](https://example.org)", ""]
    parts += ["Le livre dit encore ceci." for _ in range(max(book_lines - 1, 0))]
    parts += [extra]
    if annexe:
        parts += ["", "<details>", f"<summary>{GLASSNER_SUMMARY} — chapitre 8 (vol. 1, p. 253-280)</summary>", "",
                  "> ⚠️ **Le livre, corrigé — un détail** — p. 260 : le livre dit… Glassner…", "",
                  "**Coquilles et renvois.** Voir `annexes/errata_livre.md#ch8`.", "", "</details>"]
    return "\n".join(parts) + "\n"


@pytest.fixture
def fake(tmp_path):
    folder = tmp_path / "chapitres" / "ch08_train_test"
    (folder / "figures").mkdir(parents=True)
    (folder / "figures" / "carte.png").write_bytes(b"png")
    return folder


def test_rule_stops_on_a_fake_sheet(fake):
    path = fake / "01_fiche.md"
    assert check_stops(fake_sheet(), path) == []
    few = check_stops(fake_sheet(stops=2), path)
    assert len(few) == 1 and "at least 4" in few[0] and "found 2" in few[0] and "rule ✋" in few[0], few
    orphan = fake_sheet() + "\n> ✋ **Arrête-toi — sans réponse** — Question ?\n\nDu texte.\n" * 1
    found = check_stops(orphan, path)
    assert len(found) == 1 and "<details>" in found[0] and "within 6 lines" in found[0], found
    same_line = fake_sheet().replace("> ✋ **Arrête-toi — concept 0** — Une question ?",
                                     "> ✋ **Arrête-toi — concept 0** — Une question ? <details>")
    assert any("same" not in p and "line of the question" in p for p in check_stops(same_line, path))


def test_rule_target_on_a_fake_sheet(fake, exercises):
    path = fake / "01_fiche.md"
    assert check_target(fake_sheet(), path, exercises, "8") == []
    three_stars = next(e["id"] for e in exercises.values() if syllabus.exercise_chapter(e["id"]) == "8"
                       and e["stars"] >= 3)
    hard = check_target(fake_sheet(quick=three_stars), path, exercises, "8")
    assert len(hard) == 1 and "20 minutes" in hard[0] and three_stars in hard[0], hard
    other = check_target(fake_sheet(quick="9.1"), path, exercises, "8")
    assert len(other) == 1 and "not an exercise of ch. 8" in other[0], other
    unknown = check_target(fake_sheet(quick="8.999"), path, exercises, "8")
    assert len(unknown) == 1 and "8.999" in unknown[0] and "not in the syllabus" in unknown[0], unknown
    missing = check_target(fake_sheet().replace("> 🎯 **Où tu vas t'en servir**\n", ""), path, exercises, "8")
    assert len(missing) == 1 and "exactly one box" in missing[0], missing
    swapped = fake_sheet().replace("> - **Métier :**", "> - **Boulot :**")
    assert any("expected the label « **Métier :** »" in p for p in check_target(swapped, path, exercises, "8"))
    below = fake_sheet().replace(TARGET_BOX.format(quick="8.1") + "\n## L'essentiel en 10 lignes",
                                 "## L'essentiel en 10 lignes\n\n" + TARGET_BOX.format(quick="8.1"))
    assert below != fake_sheet()
    assert any("comes before the heading" in p for p in check_target(below, path, exercises, "8"))


def test_rule_budget_on_a_fake_sheet(fake):
    path = fake / "01_fiche.md"
    assert check_budget(fake_sheet(), path) == []
    long = fake_sheet(extra="mot " * (MAX_VISIBLE_WORDS + 1))
    over = check_budget(long, path)
    assert len(over) == 1 and "rule budget" in over[0] and f"at most {MAX_VISIBLE_WORDS}" in over[0], over
    folded = fake_sheet(extra="<details><summary>📚 Pour aller plus loin — tout (≈ 80 min)</summary>\n\n"
                              + "mot " * (MAX_VISIBLE_WORDS + 1) + "\n\n</details>")
    assert check_budget(folded, path) == []


def test_rule_book_on_a_fake_sheet(fake, tmp_path):
    path = fake / "01_fiche.md"
    errata = tmp_path / "annexes" / "errata_livre.md"
    errata.parent.mkdir()
    errata.write_text('<a id="ch8"></a>\n\n## Chapitre 8 — Entraînement et test\n', encoding="utf-8")
    assert check_book(fake_sheet(), path, "8", errata) == []
    twice = check_book(fake_sheet(book_lines=3), path, "8", errata)
    assert len(twice) == 1 and "3 visible mentions" in twice[0] and "at most one" in twice[0], twice
    no_annexe = check_book(fake_sheet(annexe=False), path, "8", errata)
    assert len(no_annexe) == 1 and GLASSNER_SUMMARY in no_annexe[0], no_annexe
    in_body = fake_sheet(extra="> ⚠️ **Le livre, corrigé — ceci** — p. 12 : non.")
    found = check_book(in_body, path, "8", errata)
    assert any("Le livre, corrigé" in p and "annexe" in p for p in found), found
    assert any("visible mentions" in p for p in found), found              # « p. 12 » is a second mention
    no_errata = check_book(fake_sheet(), path, "9", errata)
    assert len(no_errata) == 1 and "errata_livre.md" in no_errata[0] and "ch. 9" in no_errata[0], no_errata
    assert check_book(fake_sheet(annexe=False), path, "B3", errata, has_book=False) == []   # no book: no annexe
    found = check_book(fake_sheet(annexe=False, book_lines=2), path, "B3", errata, has_book=False)
    assert len(found) == 1 and "visible mentions" in found[0], found


def test_rule_updates_on_a_fake_sheet(fake):
    path = fake / "01_fiche.md"
    assert check_updates(fake_sheet(), path) == []
    old = fake_sheet().replace("**En 2018 :**", "**Le livre :**")
    found = check_updates(old, path)
    assert len(found) == 1 and "rule 🕰️" in found[0] and "**En 2018 :**" in found[0], found
    long = fake_sheet().replace("**Aujourd'hui :** cela", "**Aujourd'hui :** " + "mot " * MAX_UPDATE_WORDS)
    found = check_updates(long, path)
    assert len(found) == 1 and f"at most {MAX_UPDATE_WORDS}" in found[0], found
    folded = fake_sheet().replace("**Aujourd'hui :** cela", "**Aujourd'hui :** cela\n> <details><summary>Détail"
                                  "</summary>\n>\n> " + "mot " * MAX_UPDATE_WORDS + "\n>\n> </details>")
    assert check_updates(folded, path) == []


def test_rule_image_before_formula_on_a_fake_sheet(fake):
    path = fake / "01_fiche.md"
    assert check_image_before_formula(fake_sheet(), path) == []
    found = check_image_before_formula(fake_sheet(image_first=False), path)
    assert len(found) == 1 and "rule image-before-formula" in found[0] and ESSENTIAL_HEADING in found[0], found
    folded = fake_sheet(image_first=False).replace("$$ s = 1 $$", "<details>\n\n$$ s = 1 $$\n\n</details>")
    assert check_image_before_formula(folded, path) == []                   # a folded formula does not count


def _cards(n, calc=3, images=2):
    rows = ["front;back;tags"]
    for k in range(n):
        if k < calc:
            rows.append(f"Calcule {k} ;{k} = …;dlwb::ch08::validation dlwb::ch08::calcule")
        elif k < calc + images:
            rows.append(f'<img src="figures/anki_carte_{k}.png"> Que vois-tu ?;Le flux.;dlwb::ch08::image')
        else:
            rows.append(f"Question {k} ?;Réponse {k};dlwb::ch08::validation")
    return "\n".join(rows) + "\n"


def test_chapter_tag_follows_the_published_decks():
    assert [chapter_tag(c) for c in ("8", "18", "0A", "0B", "B3")] == [
        "dlwb::ch08::", "dlwb::ch18::", "dlwb::ch00a::", "dlwb::ch00b::", "dlwb::b3::"]


def test_rule_flashcards_on_a_fake_sheet(fake):
    path = fake / "flashcards.csv"
    for k in range(3, 5):
        (fake / "figures" / f"anki_carte_{k}.png").write_bytes(b"png")
    path.write_text(_cards(18), encoding="utf-8")
    assert check_flashcards(path, "8") == []
    path.write_text(_cards(24), encoding="utf-8")
    found = check_flashcards(path, "8")
    assert len(found) == 1 and "24 cards" in found[0] and "15 to 20" in found[0], found
    path.write_text(_cards(18, calc=1, images=0), encoding="utf-8")
    found = check_flashcards(path, "8")
    assert any("dlwb::ch08::calcule" in p and "at least 3" in p for p in found), found
    assert any("dlwb::ch08::image" in p and "at least 2" in p for p in found), found
    path.write_text(_cards(18).replace("anki_carte_3", "anki_absente"), encoding="utf-8")
    found = check_flashcards(path, "8")
    assert len(found) == 1 and "anki_absente.png" in found[0] and "does not exist" in found[0], found
    assert check_flashcards(fake / "nope.csv", "8") == [f"{fake / 'nope.csv'}: rule flashcards: file missing"]


def _notebook(path, sources, outputs=()):
    cells = [{"cell_type": "code", "metadata": {}, "source": s, "outputs": list(outputs), "execution_count": None}
             for s in sources]
    path.write_text(json.dumps({"cells": cells}), encoding="utf-8")


def test_rule_visuals_on_a_fake_chapter(fake):
    sheet = fake / "01_fiche.md"
    gif, png = fake / "figures" / "anim_flux.gif", fake / "figures" / "anim_flux.png"
    sheet.write_text(fake_sheet(extra="![Le flux](figures/anim_flux.gif)\n\n*Regarde le flux. — "
                                      "[version fixe](figures/anim_flux.png)*"), encoding="utf-8")
    gif.write_bytes(b"gif")
    png.write_bytes(b"png")
    _notebook(fake / "03_notebook.ipynb", ["from wb import widgets as wbw\nwbw.explore(draw, T=(0.1, 10))"])
    _notebook(fake / "05_solutions.ipynb", ["print(1)"])
    assert check_visuals(fake, "8") == []
    sheet.write_text(fake_sheet(extra="![Le flux](figures/anim_flux.gif)\n\n*Regarde le flux. — "             # V10
                                      "[version fixe](figures/anim_flux.png) · [pas à pas](figures/anim_flux_pas.png)"
                                      " · à ton rythme dans le notebook (cellule 🎞️)*"), encoding="utf-8")
    found = check_visuals(fake, "8")
    assert len(found) == 1 and "anim_flux_pas.png does not exist" in found[0], found
    (fake / "figures" / "anim_flux_pas.png").write_bytes(b"png")
    assert check_visuals(fake, "8") == [], "expected the template with « pas à pas » to be accepted"
    png.unlink()
    found = check_visuals(fake, "8")
    assert len(found) == 1 and "no PNG twin" in found[0], found
    png.write_bytes(b"png")
    sheet.write_text(sheet.read_text(encoding="utf-8").replace("[version fixe](figures/anim_flux.png)", ""),
                     encoding="utf-8")
    found = check_visuals(fake, "8")
    assert len(found) == 1 and "does not link the PNG twin" in found[0], found
    sheet.write_text(fake_sheet(), encoding="utf-8")
    found = check_visuals(fake, "8")
    assert len(found) == 1 and "at least one animation" in found[0], found
    assert check_visuals(fake, "11") == []                                   # exempt from the animation
    _notebook(fake / "03_notebook.ipynb", ["print('sans manipulation')"])
    found = check_visuals(fake, "11")
    assert len(found) == 1 and "wb.widgets" in found[0], found
    assert check_visuals(fake, "B7") == []                                   # exempt from both
    _notebook(fake / "05_solutions.ipynb", ["x"], outputs=[{"output_type": "display_data", "data": {
        "application/vnd.jupyter.widget-view+json": {"model_id": "abc"}}}])
    found = check_visuals(fake, "B7")
    assert len(found) == 1 and "widget view" in found[0] and "--inplace" in found[0], found


def test_rule_optional_in_table_on_a_fake_notebook(fake):
    ch = {"exercises": [{"id": "8.23", "file": "03", "optional": True, "optional_why": "hors du besoin"},
                        {"id": "8.1", "file": "03"}]}
    cells = [{"cell_type": "markdown", "metadata": {}, "source":
              "| Partie | ID | Titre | Type |\n|---|---|---|---|\n| A | 8.1 | Un | 🔨 |\n| B | 8.23 | Deux (facultatif) | 🔬 |"},
             {"cell_type": "markdown", "metadata": {}, "source":
              "### Ex 8.23 — Deux 🔬 ★★ ⏱️ 30 min · *facultatif : hors du besoin*\n**Objectif :** x"}]
    (fake / "03_notebook.ipynb").write_text(json.dumps({"cells": cells}), encoding="utf-8")
    assert check_optional_in_table(fake, ch) == []
    cells[0]["source"] = cells[0]["source"].replace(" (facultatif)", "")
    cells[1]["source"] = cells[1]["source"].replace(" · *facultatif : hors du besoin*", "")
    (fake / "03_notebook.ipynb").write_text(json.dumps({"cells": cells}), encoding="utf-8")
    found = check_optional_in_table(fake, ch)
    assert len(found) == 2 and all("8.23" in p and "rule optional" in p for p in found), found
    assert check_optional_in_table(fake, {"exercises": [{"id": "8.1", "file": "03"}]}) == []


# ---------------------------------------------------------------------------
# V5 (A4-46): the long verification cells of the exercise notebooks of ch. 16 to 20 are folded
# ---------------------------------------------------------------------------
FOLDED_CHAPTERS = ["16", "17", "18", "19", "20"]


def _chapter_kit():
    sys.path.insert(0, str(ROOT / "tools"))
    sys.path.insert(0, str(ROOT / "tools" / "chapters"))
    import chapter_kit
    return chapter_kit


@pytest.mark.parametrize("cid", FOLDED_CHAPTERS)
def test_long_verification_cells_are_folded(cid):
    kit = _chapter_kit()
    notebook = next((ROOT / "chapitres").glob(f"ch{cid}_*/03_notebook.ipynb"))
    for i, cell in enumerate(json.loads(notebook.read_text(encoding="utf-8"))["cells"]):
        if cell["cell_type"] != "code":
            continue
        source = "".join(cell["source"])
        folded = cell["metadata"].get("cellView") == "form"
        assert folded == source.startswith("# @title "), f"{notebook.name}, cellule {i} : titre et repli vont ensemble"
        if folded:
            assert cell["metadata"]["jupyter"]["source_hidden"] is True
            continue
        if kit.is_verification(source):
            assert source.count("\n") + 1 < kit.FOLD_MIN_LINES, \
                f"{notebook.name}, cellule {i} : une vérification de {source.count(chr(10)) + 1} lignes n'est pas repliée"
        assert not re.search(r"^\s*if written\(lambda:[^\n]*\):\n\s+run_pytest_group\(", source, re.M) or \
            " or written(" in source, f"{notebook.name}, cellule {i} : « if written … run_pytest_group » → tests_if_written"


def test_fold_rules_on_fake_cells():
    kit = _chapter_kit()
    import nbformat

    check = 'with checked("18.18"):\n' + "    same('18.18', 'x', 1, 1)\n" * 40
    cells = [nbformat.v4.new_code_cell(check), nbformat.v4.new_code_cell("def f():\n    raise NotImplementedError\n" + check),
             nbformat.v4.new_code_cell("# Tools for the notebook exercises\n" + check),
             nbformat.v4.new_code_cell(check[:60]), nbformat.v4.new_code_cell("guarded(" + check)]
    kit.fold_checks(cells)
    assert cells[0].source.startswith("# @title ✅ Vérification de l'exercice 18.18")
    assert cells[0].metadata["cellView"] == "form" and cells[0].metadata["jupyter"]["source_hidden"] is True
    assert all("cellView" not in c.metadata for c in cells[1:])      # a TODO, the tools, a short check, a 🔮
    text = ('if written(lambda: f([1.0])):\n    run_pytest_group(T, "test_f_")\nelse:\n'
            '    print("⏳ Ex 18.12 : les tests attendent ta fonction.")')
    assert kit.use_tests_if_written(text) == ('tests_if_written(lambda: f([1.0]), T, "test_f_",\n'
                                              '                 waiting="⏳ Ex 18.12 : les tests attendent ta fonction.")')


# ---------------------------------------------------------------------------
# V5 (VL): no workshop jargon in what the learner reads
# ---------------------------------------------------------------------------
WORKSHOP_JARGON = re.compile(r"\bA\d-\d\d\b|[Ss]toryboard|VISUELS ?§|règle des deux curseurs|audit (?:A\d|P\d|s80)"
                             r"|\(V\d, A\d|\bsession \d\d\b")       # « la session 80 (V6) » (VR V6)


def _learner_files():
    """The files a learner reads: every chapter, every checkpoint and every project."""
    files = []
    data = syllabus.load()
    for cid in SHEETS:
        folder = ROOT / "chapitres" / data[cid]["dir"]
        files += [p for p in folder.iterdir() if p.suffix in (".md", ".ipynb", ".csv")]
    for top in ("checkpoints", "projets"):
        files += [p for p in (ROOT / top).rglob("*") if p.suffix in (".md", ".ipynb", ".csv")
                  and "mon_travail" not in p.parts]
    return files


def test_no_workshop_jargon_for_the_learner():
    """« règle des deux curseurs », « storyboard (audit A4-05) », « V5, A4-45 » are words of the generation, not of
    the course (VL V5: chapters 17 to 20 and MP4)."""
    found = []
    for path in _learner_files():
        for n, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
            m = WORKSHOP_JARGON.search(line)
            if m:
                found.append(f"{path.relative_to(ROOT)}:{n} « {m.group(0)} »")
    assert not found, f"expected no workshop jargon in the learner's files, found {len(found)}: {found[:5]}"


def test_workshop_jargon_rule_on_fake_lines():
    for bad in ("au-delà de la règle des deux curseurs", "le storyboard (audit A4-05)", "(fourni ; V5, A4-45)",
                "la session 80 (V6) est passée à 7 epochs"):
        assert WORKSHOP_JARGON.search(bad)
    for ok in ("un audit d'équité", "la ligne A4 du tableau", "le ch. 4-12", "une session de 45 minutes"):
        assert not WORKSHOP_JARGON.search(ok)
