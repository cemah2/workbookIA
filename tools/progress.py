#!/usr/bin/env python
"""Draw the learner's progress from the log of ``wb.check`` (``mon_travail/suivi/checks.jsonl``).

    python tools/progress.py                    # update the dashboard, progression.svg, the badges, the README
    python tools/progress.py --parcours rapide  # hours counted on the fast track (default: complet)
    python tools/progress.py --dry-run          # say what would change, write nothing

What it writes (all in the learner's space, never elsewhere):
  mon_travail/suivi/tableau_de_bord.md   ticks ``- [x]`` the exercises whose checks are all ✅ (a tick made by hand
                                         is never removed) and recomputes the table « Progression globale »
  mon_travail/suivi/tdb/partie_<P>.md    one working copy per part (the whole dashboard is 22 000 words: these are
                                         the ones to open in Colab); a tick made in a part file is kept and copied
                                         back to the dashboard at the next run
  mon_travail/suivi/progression.svg      one bar per part (hours done / hours of the track), a diamond per
                                         checkpoint passed, « 212 h / 553 h · parcours rapide »
  mon_travail/suivi/badges/<slug>.svg    the twelve milestones (earned: coloured, with the date; else grey)
  mon_travail/README.md                  the blocks between <!-- wb:… --> markers: progression, badges,
                                         mini-projects, mylearn (created by ``start_chapter.py --init``)

The log is written by the notebooks run from ``mon_travail/`` (or on Colab); this tool only reads it.
The same balance, in a notebook: ``wb.progress()`` and ``wb.chapter_report("18")``.
"""

from __future__ import annotations

import argparse
import datetime as dt
import html
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def is_module_test(test_file: str, root: Path = ROOT) -> bool:
    """True when ``tests/test_chXX_<name>.py`` tests a ``mylearn`` module (``<name>.py`` is a stub of the MANIFEST):
    the badge « Premier module mylearn testé » ignores the tests of the queries of B10 (``test_chb10_queries.py``)."""
    m = re.match(r"(?:.*/)?test_ch[0-9a-z]+_(\w+)\.py$", test_file.replace("\\", "/"))
    if not m:
        return False
    try:
        manifest = json.loads((root / "templates" / "mylearn_stubs" / "MANIFEST.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return True
    stems = {Path(f).stem for files in manifest.get("chapters", {}).values() for f in files}
    return m.group(1) in stems
for folder in (ROOT / "src", ROOT / "tools"):
    if str(folder) not in sys.path:
        sys.path.insert(0, str(folder))

import syllabus  # noqa: E402

TRACKS = ("complet", "rapide", "maths", "code")
PART_ORDER = list(syllabus.PARTS)          # "0", "I", ..., "VII", "PF"
CHECKPOINT_OF = {"I": "CP1", "II": "CP2", "III": "CP3", "IV": "CP4", "V": "CP5", "VI": "CP6"}
BLUE, ORANGE, GREY, DARK = "#1f77b4", "#ff7f0e", "#c8c8c8", "#333333"
TICK = re.compile(r"^- \[([ xX])\] (.+)$")
SECTION = re.compile(r"<!-- wb:section (\S+) -->\n(.*?)<!-- wb:end \1 -->\n?", re.S)
BLOCK = re.compile(r"(<!-- wb:(\w+) -->\n).*?(<!-- wb:end \2 -->)", re.S)
ID_TEXT = re.compile(r"^((?:[0-9]+[AB]?|B\d+|CP\d|PF|demo)\.[A-Z]?\d+(?:[a-z]*)?(?:–[A-Z]?\d+)?(?:, [^ ]+)*)\s")
RANGE = re.compile(r"^([^.]+)\.([A-Z]?)(\d+)(?:–([A-Z]?)(\d+))?$")
MARKER_START, MARKER_END = "<!-- wb:{name} -->\n", "<!-- wb:end {name} -->"
TDB_NOTE = ("> Copie de travail de la partie {part}, extraite de `tableau_de_bord.md` par `python tools/progress.py` : "
            "coche ici (`- [x]`), tes coches sont reportées dans le tableau complet à la prochaine exécution ; "
            "les exercices vérifiés ✅ par `wb.check` se cochent tout seuls.\n")


# ---------------------------------------------------------------------------
# The log and what is done
# ---------------------------------------------------------------------------
def learner_dir(root: Path) -> Path:
    return root / "mon_travail"


def read_rows(root: Path) -> list[dict]:
    from wb import progress

    path = learner_dir(root) / "suivi" / progress.LOG_NAME
    return progress.read_log(path) if path.exists() else []


def done_ids(root: Path, rows: list[dict], chapters: dict) -> set[str]:
    """The exercise ids (base ids) whose answers are all ✅ in the log, over every chapter and the demo."""
    from wb import progress

    progress.set_root(root)
    done = set()
    for cid in list(chapters) + ["demo"]:
        done |= {base for base, ok in progress.done_exercises(cid, rows).items() if ok}
    return done


def verifiable_ids(root: Path, rows: list[dict] | None = None) -> set[str]:
    """The exercise ids (base ids) that have at least one answer in ``answers.json``, and those that ``verdict``
    has judged in the log (``rows``): a 🔨 checked by its tests only is ticked from its verdicts."""
    from wb import progress

    progress.set_root(root)
    logged = {r["id"] for r in progress.checks(rows)} if rows else set()
    return {progress.base_id(aid) for aid in progress.answer_ids()} | logged


def expand_ids(text: str) -> list[str]:
    """``"18.Q1–Q6, 18.Q8"`` -> ``["18.Q1", ..., "18.Q6", "18.Q8"]`` (the compressed ids of the dashboard)."""
    out = []
    for token in text.split(", "):
        match = RANGE.match(token.strip())
        if not match:
            return []
        chapter, letter, start, letter2, end = match.groups()
        if end is None:
            out.append(f"{chapter}.{letter}{start}")
            continue
        out += [f"{chapter}.{letter}{n}" for n in range(int(start), int(end) + 1)]
    return out


def line_ids(line: str) -> list[str]:
    """The exercise ids at the start of a dashboard line (``- [ ] 18.4 ✏️ …``), [] for another line."""
    match = TICK.match(line.rstrip())
    if not match:
        return []
    ids = ID_TEXT.match(match.group(2) + " ")
    return expand_ids(ids.group(1)) if ids else []


# ---------------------------------------------------------------------------
# The dashboard: ticks and the global table
# ---------------------------------------------------------------------------
def tick_lines(text: str, done: set[str], verifiable: set[str] | None = None) -> tuple[str, int]:
    """Tick the exercise lines whose ids are all done; never untick. Returns (text, n).

    ``verifiable``: the ids that ``wb.check`` can verify (``answers.json``); on a grouped line (« 7.Q1–Q11 »), a
    question without a check (a free answer) does not hold the tick back, but a line without any verifiable id (a
    🛠️, a mini-project, the flashcards) is left to the learner.
    """
    out, n = [], 0
    for line in text.splitlines(keepends=True):
        match = TICK.match(line.rstrip("\n"))
        if match and match.group(1) == " ":
            ids = line_ids(line)
            if verifiable is not None:
                ids = [i for i in ids if i in verifiable]
            if ids and all(i in done for i in ids):
                line = line.replace("- [ ]", "- [x]", 1)
                n += 1
        out.append(line)
    return "".join(out), n


def _line_key(line: str):
    """What identifies a dashboard line across copies: its ids, else its text without the box."""
    ids = line_ids(line)
    return tuple(ids) if ids else re.sub(r"^- \[[ xX]\] ", "", line.rstrip())


def merge_ticks(text: str, part_texts: list[str]) -> tuple[str, int]:
    """Bring into the dashboard the lines ticked in the part files (``tdb/partie_*.md``): the learner's line
    replaces the untouched one (its tick and the note written after it). Never unticks. Returns (text, n)."""
    ticked = {}
    for part in part_texts:
        for line in part.splitlines():
            match = TICK.match(line.rstrip())
            if match and match.group(1) != " ":
                ticked[_line_key(line)] = line.rstrip()
    out, n = [], 0
    for line in text.splitlines(keepends=True):
        match = TICK.match(line.rstrip("\n"))
        if match and match.group(1) == " " and _line_key(line) in ticked:
            line = ticked[_line_key(line)] + ("\n" if line.endswith("\n") else "")
            n += 1
        out.append(line)
    return "".join(out), n


def sections_of(text: str) -> dict[str, str]:
    """``{section id: its text (between the markers)}``."""
    return {m.group(1): m.group(2) for m in SECTION.finditer(text)}


def part_of_section(cid: str) -> str | None:
    try:
        return syllabus.part_of(cid)
    except KeyError:
        return None


def count_boxes(text: str) -> tuple[int, int]:
    """(ticked, total) boxes of a text."""
    boxes = [m.group(1) for m in (TICK.match(line.rstrip()) for line in text.splitlines()) if m]
    return sum(b != " " for b in boxes), len(boxes)


def progression_rows(text: str, rows: list[dict]) -> list[tuple[str, str, str, str]]:
    """The rows of « Progression globale »: (part label, chapters, ticked/total, time from the log)."""
    from wb import progress

    sections = sections_of(text)
    out = []
    labels = {"setup": ("Mise en place", "setup")}
    for part in PART_ORDER:
        labels[part] = (f"{part} · {syllabus.PART_TITLES[part]}", _chapters_label(part))
    for key, (label, chapters) in labels.items():
        if key == "setup":
            members = ["setup"]
        else:
            members = [cid for cid in syllabus.PARTS[key] if cid in sections]
        if not members and key != "setup":
            continue
        ticked = total = 0
        for cid in members:
            t, n = count_boxes(sections.get(cid, ""))
            ticked, total = ticked + t, total + n
        chapter_rows = [r for r in progress.checks(rows) if r.get("chapter") in members]
        spent = progress.fmt_delta(progress.time_spent(chapter_rows)) if chapter_rows else ""
        out.append((label, chapters, f"{ticked} / {total}" if total else "", spent))
    return out


def _chapters_label(part: str) -> str:
    ids = [c for c in syllabus.PARTS[part] if not syllabus.is_cp(c)]
    if part == "PF":
        return "PF"
    if len(ids) > 2 and all(c.isdigit() for c in ids):
        return f"{ids[0]} à {ids[-1]}"
    if len(ids) > 2:
        return f"{ids[0]} à {ids[-1]}"
    return ", ".join(ids)


def write_progression_table(text: str, rows: list[dict]) -> str:
    """Replace the table under « ## Progression globale » (kept if the heading is missing)."""
    head = "## Progression globale"
    if head not in text:
        return text
    before, after = text.split(head, 1)
    lines = after.split("\n")
    i = 0
    while i < len(lines) and not lines[i].startswith("|"):
        i += 1
    j = i
    while j < len(lines) and lines[j].startswith("|"):
        j += 1
    table = ["| Partie | Chapitres | Exercices cochés | Temps passé (horodatages) |", "|---|---|---|---|"]
    table += [f"| {a} | {b} | {c} | {d} |" for a, b, c, d in progression_rows(text, rows)]
    stamp = f"*Mis à jour par `tools/progress.py` le {dt.date.today().isoformat()}.*"
    rest = lines[j:]
    while rest and rest[0] == "":
        rest.pop(0)
    if rest and rest[0].startswith("*Mis à jour par `tools/progress.py`"):
        rest.pop(0)
        while rest and rest[0] == "":
            rest.pop(0)
    return before + head + "\n".join(lines[:i] + table + ["", stamp, ""] + rest)


def update_dashboard(root: Path, done: set[str], rows: list[dict], dry_run: bool = False) -> dict:
    """Tick the learner's dashboard and write its per-part copies. Returns counts."""
    suivi = learner_dir(root) / "suivi"
    path = suivi / "tableau_de_bord.md"
    if not path.exists():
        return {"ticked": 0, "parts": 0, "missing": True}
    text = path.read_text(encoding="utf-8")
    tdb = suivi / "tdb"
    parts = [f.read_text(encoding="utf-8") for f in sorted(tdb.glob("partie_*.md"))] if tdb.is_dir() else []
    text, n_hand = merge_ticks(text, parts)
    text, n = tick_lines(text, done, verifiable_ids(root, rows))
    n += n_hand
    text = write_progression_table(text, rows)
    parts_written = 0
    if not dry_run:
        path.write_text(text, encoding="utf-8")
        tdb.mkdir(exist_ok=True)
        for part in PART_ORDER:
            body = "".join(m.group(0) for m in SECTION.finditer(text) if part_of_section(m.group(1)) == part)
            if not body:
                continue
            title = f"# Tableau de bord — partie {part} · {syllabus.PART_TITLES[part]}\n\n"
            (tdb / f"partie_{part}.md").write_text(title + TDB_NOTE.format(part=part) + "\n" + body,
                                                   encoding="utf-8")
            parts_written += 1
    return {"ticked": n, "parts": parts_written, "missing": False}


# ---------------------------------------------------------------------------
# Hours per part and the SVG
# ---------------------------------------------------------------------------
def part_stats(root: Path, chapters: dict, track: str, dashboard: str, done: set[str]) -> list[dict]:
    """Per part: hours of the track, hours done (chapter hours × share of ticked boxes), checkpoint passed."""
    plan = syllabus.track_plan(chapters, track)
    sections = sections_of(dashboard)
    stats = []
    for part in PART_ORDER:
        total = done_min = 0.0
        for cid in syllabus.PARTS[part]:
            if cid not in plan:
                continue
            minutes = plan[cid]["total"]
            total += minutes
            ticked, n = count_boxes(sections.get(cid, ""))
            if n:
                done_min += minutes * ticked / n
        cp = CHECKPOINT_OF.get(part)
        passed = cp is not None and checkpoint_passed(cp, done)
        stats.append({"part": part, "title": syllabus.PART_TITLES[part], "hours": total / 60,
                      "done_hours": done_min / 60, "checkpoint": cp, "checkpoint_passed": passed})
    return stats


def checkpoint_passed(cp: str, done: set[str]) -> bool:
    from wb import progress

    ids = progress.verifiable(cp)
    return bool(ids) and all(base in done for base in ids)


def draw_progression(stats: list[dict], track: str, path: Path) -> None:
    """A deterministic SVG: grey bars, blue fill, orange diamonds for the checkpoints passed."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    with plt.rc_context({"svg.hashsalt": "workbook", "font.family": "DejaVu Sans", "font.size": 10.5,
                         "svg.fonttype": "none"}):
        fig, ax = plt.subplots(figsize=(9, 0.42 * len(stats) + 1.1))
        ys = list(range(len(stats)))[::-1]
        max_h = max((s["hours"] for s in stats), default=1) or 1
        for y, s in zip(ys, stats):
            ax.barh(y, s["hours"], color=GREY, height=0.6, edgecolor="none")
            ax.barh(y, min(s["done_hours"], s["hours"]), color=BLUE, height=0.6, edgecolor="none")
            label = f"{s['done_hours']:.0f} h / {s['hours']:.0f} h"
            offset = 0.035 if s["checkpoint"] else 0.012          # after the diamond
            ax.text(s["hours"] + max_h * offset, y, label, va="center", ha="left", fontsize=9.5, color=DARK)
            if s["checkpoint"]:
                ax.plot(s["hours"], y, marker="D", ms=8, color=ORANGE if s["checkpoint_passed"] else "white",
                        markeredgecolor=ORANGE, markeredgewidth=1.5, zorder=3)
        ax.set_yticks(ys)
        ax.set_yticklabels([f"{s['part']} · {s['title']}" for s in stats])
        ax.set_xlim(0, max_h * 1.22)
        ax.set_xlabel("heures d'étude")
        total, done = sum(s["hours"] for s in stats), sum(s["done_hours"] for s in stats)
        ax.set_title(f"{done:.0f} h / {total:.0f} h · parcours {track} · ◆ checkpoint réussi · ◇ pas encore",
                     loc="left",
                     fontsize=11, color=DARK)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        ax.grid(axis="x", alpha=0.3)
        ax.set_axisbelow(True)
        fig.tight_layout()
        path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(path, format=path.suffix.lstrip(".") or "svg",
                    metadata={"Date": None, "Creator": None} if path.suffix == ".svg" else None)
        plt.close(fig)


# ---------------------------------------------------------------------------
# Badges
# ---------------------------------------------------------------------------
def _first_correct(rows: list[dict]) -> dict | None:
    for row in rows:
        if row.get("status") == "correct":
            return row
    return None


def _when(rows: list[dict], predicate) -> str | None:
    """The date of the first row that satisfies ``predicate``."""
    for row in rows:
        if predicate(row):
            return (row.get("t") or "")[:10] or None
    return None


def _done_date(rows: list[dict], base: str) -> str | None:
    from wb import progress

    needed = set(progress.verifiable(progress.chapter_of(base)).get(base, []))
    seen = set()
    for row in rows:
        if row.get("status") == "correct" and row.get("id") in needed:
            seen.add(row["id"])
            if seen == needed:
                return (row.get("t") or "")[:10]
    return None


def _cp_date(rows: list[dict], cp: str) -> str | None:
    from wb import progress

    needed = {aid for sub in progress.verifiable(cp).values() for aid in sub}
    seen = set()
    for row in rows:
        if row.get("status") == "correct" and row.get("id") in needed:
            seen.add(row["id"])
            if seen == needed:
                return (row.get("t") or "")[:10]
    return None


def badges(root: Path, rows: list[dict], done: set[str]) -> list[dict]:
    """The twelve milestones: slug, title, proof, earned (bool), date."""
    from wb import progress

    correct = progress.correct_ids(rows)
    first = _first_correct(rows)
    # a 🔮 counts once it has been checked, right or wrong: the badge rewards making the prediction
    prediction = next((r for r in progress.checks(rows) if r.get("status") in ("correct", "wrong")
                       and progress.is_prediction(r["id"])), None)
    tests_ok = [r for r in rows if r.get("event") == "tests" and r.get("total") and r.get("passed") == r.get("total")
                and is_module_test(r.get("file", ""))]
    final = learner_dir(root) / "projet_final"
    pf_proof = next((p for p in (final / "experiments" / "test_access.jsonl", final / "experiments" / "test_results.json")
                     if p.exists()), None)
    out = [
        {"slug": "premier_succes", "title": "Premier ✅", "proof": f"Ex {first['id']}" if first else "un premier wb.check ✅",
         "earned": first is not None, "date": (first or {}).get("t", "")[:10] or None},
        {"slug": "premiere_prediction", "title": "Première prédiction",
         "proof": f"Ex {prediction['id']} (🔮, juste ou non)" if prediction else "un premier 🔮 vérifié, juste ou non",
         "earned": prediction is not None, "date": (prediction or {}).get("t", "")[:10] or None},
        {"slug": "premier_module", "title": "Premier module mylearn testé",
         "proof": f"`{tests_ok[0]['file']}` vert" if tests_ok else "un fichier de tests tout vert (run_pytest_group)",
         "earned": bool(tests_ok) or "0A.26" in done,
         "date": (tests_ok[0].get("t", "")[:10] if tests_ok else _done_date(rows, "0A.26"))},
        {"slug": "cent_checks", "title": "100 ✅", "proof": f"{len(correct)} vérifications ✅",
         "earned": len(correct) >= 100, "date": _hundredth(rows)},
        {"slug": "backprop_main", "title": "Rétropropagation à la main", "proof": "Ex 18.4 (le réseau minuscule, sans activation)",
         "earned": "18.4" in done, "date": _done_date(rows, "18.4")},
    ]
    for n, part in enumerate(("I", "II", "III", "IV", "V", "VI"), start=1):
        cp = f"CP{n}"
        out.append({"slug": cp.lower(), "title": f"Checkpoint {part}", "proof": f"examen blanc {cp} : toutes les vérifications ✅",
                    "earned": checkpoint_passed(cp, done), "date": _cp_date(rows, cp)})
    out.append({"slug": "projet_final", "title": "Projet final",
                "proof": (pf_proof.relative_to(root).as_posix() if pf_proof else
                          "mon_travail/projet_final/experiments/test_access.jsonl (le test scellé ouvert une fois)"),
                "earned": pf_proof is not None,
                "date": dt.date.fromtimestamp(pf_proof.stat().st_mtime).isoformat() if pf_proof else None})
    return out


def _hundredth(rows: list[dict]) -> str | None:
    seen = set()
    for row in rows:
        if row.get("status") == "correct":
            seen.add(row["id"])
            if len(seen) == 100:
                return (row.get("t") or "")[:10]
    return None


def badge_svg(badge: dict) -> str:
    """A small, deterministic SVG (no library): a disc and the title; grey until earned."""
    color = BLUE if badge["earned"] else GREY
    text_color = DARK if badge["earned"] else "#888888"
    sub = badge["date"] or "à venir"
    title = html.escape(badge["title"])
    return (
        '<svg xmlns="http://www.w3.org/2000/svg" width="190" height="56" viewBox="0 0 190 56" role="img" '
        f'aria-label="{title} : {html.escape(sub)}">\n'
        f'  <rect x="0.5" y="0.5" width="189" height="55" rx="8" fill="white" stroke="{color}"/>\n'
        f'  <circle cx="26" cy="28" r="15" fill="{color}"/>\n'
        f'  <text x="26" y="33" text-anchor="middle" font-family="DejaVu Sans, Arial, sans-serif" font-size="14" '
        f'fill="white">{"✓" if badge["earned"] else "·"}</text>\n'
        f'  <text x="50" y="24" font-family="DejaVu Sans, Arial, sans-serif" font-size="11.5" font-weight="bold" '
        f'fill="{text_color}">{title}</text>\n'
        f'  <text x="50" y="41" font-family="DejaVu Sans, Arial, sans-serif" font-size="10" fill="{text_color}">'
        f'{html.escape(sub)}</text>\n'
        "</svg>\n"
    )


def write_badges(root: Path, items: list[dict], dry_run: bool = False) -> Path:
    folder = learner_dir(root) / "suivi" / "badges"
    if not dry_run:
        folder.mkdir(parents=True, exist_ok=True)
        for badge in items:
            (folder / f"{badge['slug']}.svg").write_text(badge_svg(badge), encoding="utf-8")
    return folder


# ---------------------------------------------------------------------------
# The README of the learner
# ---------------------------------------------------------------------------
def _replace_block(text: str, name: str, body: str) -> str:
    start, end = MARKER_START.format(name=name), MARKER_END.format(name=name)
    if start not in text or end not in text:
        return text.rstrip("\n") + f"\n\n{start}{body.rstrip()}\n{end}\n"
    head, rest = text.split(start, 1)
    _, tail = rest.split(end, 1)
    return head + start + body.rstrip() + "\n" + end + tail


def _raises_not_implemented(path: Path) -> bool:
    """True while the module still holds a ``raise NotImplementedError`` statement (the stubs' TODO); the word in a
    docstring or a comment does not count (every stub's module docstring names it). A file that does not parse is
    counted as not written."""
    import ast

    try:
        tree = ast.parse(path.read_text(encoding="utf-8", errors="replace"))
    except SyntaxError:
        return True
    for node in ast.walk(tree):
        if isinstance(node, ast.Raise) and node.exc is not None:
            exc = node.exc.func if isinstance(node.exc, ast.Call) else node.exc
            if isinstance(exc, ast.Name) and exc.id == "NotImplementedError":
                return True
    return False


def mylearn_summary(root: Path, rows: list[dict]) -> str:
    folder = learner_dir(root) / "mylearn"
    if not folder.is_dir():
        return "*Pas encore de librairie : `python tools/start_chapter.py --init`.*"
    files = sorted(p for p in folder.rglob("*.py") if p.name != "__init__.py" and "__pycache__" not in p.parts)
    written = [p for p in files if not _raises_not_implemented(p)]
    green: dict[str, dict] = {}
    for row in rows:
        if row.get("event") == "tests" and row.get("total"):
            green[row["file"]] = row
    passing = sorted(f for f, r in green.items() if r.get("passed") == r.get("total"))
    lines = [f"- **{len(files)} module{'s' if len(files) > 1 else ''}** copié{'s' if len(files) > 1 else ''}, "
             f"dont **{len(written)}** sans `NotImplementedError` : "
             + (", ".join(f"`{p.relative_to(folder).as_posix()}`" for p in written[:12])
                + (" …" if len(written) > 12 else "") if written else "aucun pour l'instant")]
    lines.append(f"- **{len(passing)} fichiers de tests tout verts** (dernière exécution depuis un notebook) : "
                 + (", ".join(f"`{f}`" for f in passing[:12]) + (" …" if len(passing) > 12 else "")
                    if passing else "lance les tests d'un chapitre depuis son notebook"))
    lines.append("- Tout tester : `python -m pytest tests/ -q -m mylearn`")
    return "\n".join(lines)


def projects_summary(root: Path) -> str:
    work = learner_dir(root)
    items = []
    for folder in sorted(p for p in (work / "projets").glob("partie_*") if p.is_dir()) if (work / "projets").is_dir() else []:
        delivered = any((folder / name).exists() for name in ("results.json", "results_rapide.json", "vault.json"))
        items.append(f"- `{folder.relative_to(root).as_posix()}/` : {'résultats écrits' if delivered else 'commencé'}")
    final = work / "projet_final"
    if final.is_dir():
        opened = (final / "experiments" / "test_access.jsonl").exists()
        items.append(f"- `mon_travail/projet_final/` : {'test scellé ouvert, évaluation faite' if opened else 'en cours'}")
    return "\n".join(items) if items else "*Aucun mini-projet commencé : le premier arrive avec `start_chapter.py CP1`.*"


REVISION_ID = re.compile(r"^CP(\d)\.rev(\d+)$")


def revision_summary(rows: list[dict], root: Path = ROOT) -> list[str]:
    """One line per checkpoint whose cumulative review (``06_revision.ipynb``) was started: questions answered out of
    the bank, questions known (last verdict ✅, or « je savais »), and the sections to reread (the last verdict ❌ or
    « je ne savais pas »), read from the bank ``tools/chapters/revision/cpN.json``."""
    last: dict[str, bool] = {}
    for row in rows:
        rid = str(row.get("id", ""))
        if not REVISION_ID.match(rid):
            continue
        if row.get("event") == "revision" and row.get("knew") in (True, False):
            last[rid] = bool(row["knew"])
        elif row.get("status") in ("correct", "wrong"):
            last[rid] = row["status"] == "correct"
    lines = []
    for part in range(1, 7):
        answered = {rid: ok for rid, ok in last.items() if rid.startswith(f"CP{part}.rev")}
        if not answered:
            continue
        bank_path = root / "tools" / "chapters" / "revision" / f"cp{part}.json"
        bank = json.loads(bank_path.read_text(encoding="utf-8")) if bank_path.exists() else {"questions": []}
        where = {q["id"]: (str(q["chapter"]), str(q["section"]).partition(">")[0].strip())
                 for q in bank.get("questions", [])}
        total = len(where) or 20
        known = sum(answered.values())
        reread = [where[rid] for rid in sorted(answered, key=lambda r: int(REVISION_ID.match(r).group(2)))
                  if not answered[rid] and rid in where]
        tail = (" ; à relire : " + ", ".join(f"§{sec} ({ch})" if ch.startswith("0") else f"§{sec} (ch. {ch})"
                                              for ch, sec in dict.fromkeys(reread))
                if reread else " ; rien à relire")
        lines.append(f"Révision CP{part} : {len(answered)}/{total} questions faites, {known} sue{'s' if known > 1 else ''}"
                     f"{tail}")
    return lines


def progression_block(stats: list[dict], track: str, rows: list[dict]) -> str:
    from wb import progress

    total, done = sum(s["hours"] for s in stats), sum(s["done_hours"] for s in stats)
    checks = progress.checks(rows)
    n_ok = len(progress.correct_ids(rows))
    last = checks[-1]["t"][:10] if checks else "—"
    n_sessions = len(progress.sessions(checks))
    lines = [f"![Progression par partie]({'suivi/progression.svg'})", "",
             f"**{done:.0f} h / {total:.0f} h** du parcours {track} (estimation : heures des chapitres × part des cases "
             f"cochées) · **{n_ok} vérifications ✅** · dernière séance : {last} · "
             f"{n_sessions} séance{'s' if n_sessions > 1 else ''} enregistrée{'s' if n_sessions > 1 else ''}."]
    revisions = revision_summary(rows)
    if revisions:
        lines += [""] + [f"- {line}" for line in revisions]
    return "\n".join(lines)


def badges_block(items: list[dict]) -> str:
    cells = []
    for badge in items:
        img = f'<img src="suivi/badges/{badge["slug"]}.svg" alt="{html.escape(badge["title"])}" width="190">'
        cells.append(f"{img}<br><sub>{html.escape(badge['proof'])}</sub>")
    rows = ["<table>"]
    for i in range(0, len(cells), 3):
        rows.append("<tr>" + "".join(f"<td>{c}</td>" for c in cells[i:i + 3]) + "</tr>")
    rows.append("</table>")
    earned = sum(b["earned"] for b in items)
    return f"**{earned}/{len(items)} badges.**\n\n" + "\n".join(rows)


def update_readme(root: Path, stats: list[dict], track: str, rows: list[dict], items: list[dict],
                  dry_run: bool = False) -> Path:
    path = learner_dir(root) / "README.md"
    template = root / "templates" / "README_mon_travail.md"
    text = path.read_text(encoding="utf-8") if path.exists() else template.read_text(encoding="utf-8")
    text = _replace_block(text, "progression", progression_block(stats, track, rows))
    text = _replace_block(text, "badges", badges_block(items))
    text = _replace_block(text, "projets", projects_summary(root))
    text = _replace_block(text, "mylearn", mylearn_summary(root, rows))
    if not dry_run:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
    return path


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def run(root: Path = ROOT, track: str = "complet", dry_run: bool = False, out=print) -> int:
    if track not in TRACKS:
        raise ValueError(f"parcours inconnu : {track!r} (choix : {', '.join(TRACKS)})")
    work = learner_dir(root)
    if not (work / "suivi").is_dir():
        out("❌ mon_travail/suivi/ n'existe pas : python tools/start_chapter.py --init d'abord.")
        return 1
    chapters = syllabus.load(root / "docs" / "syllabus" / "data")
    rows = read_rows(root)
    done = done_ids(root, rows, chapters)
    counts = update_dashboard(root, done, rows, dry_run)
    dashboard_path = work / "suivi" / "tableau_de_bord.md"
    dashboard = dashboard_path.read_text(encoding="utf-8") if dashboard_path.exists() else ""
    if dry_run and dashboard:      # the ticks that would be written
        dashboard, _ = tick_lines(dashboard, done, verifiable=verifiable_ids(root, rows))
    stats = part_stats(root, chapters, track, dashboard, done)
    svg = work / "suivi" / "progression.svg"
    if not dry_run:
        draw_progression(stats, track, svg)
    items = badges(root, rows, done)
    write_badges(root, items, dry_run)
    readme = update_readme(root, stats, track, rows, items, dry_run)
    prefix = "(simulation) " if dry_run else ""
    n_checks = len([r for r in rows if r.get("status")])
    out(f"{prefix}📊 {n_checks} vérifications lues dans mon_travail/suivi/checks.jsonl · {len(done)} exercices ✅")
    if counts["missing"]:
        out("   ⚠️ pas de mon_travail/suivi/tableau_de_bord.md : python tools/start_chapter.py --init")
    else:
        out(f"   ☑ tableau de bord : {counts['ticked']} case(s) cochée(s) en plus · {counts['parts']} copie(s) par "
            "partie dans mon_travail/suivi/tdb/")
    total, done_h = sum(s["hours"] for s in stats), sum(s["done_hours"] for s in stats)
    out(f"   📈 {svg.relative_to(root).as_posix()} : {done_h:.0f} h / {total:.0f} h · parcours {track}")
    earned = [b["title"] for b in items if b["earned"]]
    out(f"   🏅 {len(earned)}/{len(items)} badges" + (f" : {', '.join(earned)}" if earned else ""))
    for line in revision_summary(rows, root):
        out(f"   🔁 {line}")
    out(f"   📄 {readme.relative_to(root).as_posix()} mis à jour")
    return 0


def main(argv=None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(errors="replace")
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--parcours", default="complet", choices=TRACKS, help="the track whose hours are counted")
    parser.add_argument("--dry-run", action="store_true", help="print the balance, write nothing")
    parser.add_argument("--root", type=Path, default=ROOT, help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    return run(args.root, args.parcours, args.dry_run)


if __name__ == "__main__":
    sys.exit(main())
