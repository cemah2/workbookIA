"""The learner's progress: the check log, the resume banner, the session and chapter reports.

The log
-------
``mon_travail/suivi/checks.jsonl`` receives one JSON line per verdict of ``wb.check`` (and of the verdict helpers
of ``wb.nbtools``)::

    {"id": "18.4", "status": "correct", "t": "2026-11-28T10:12:03", "chapter": "18", "attempt": 3}

Never the value, never the hash, never the message (AMELIORATIONS §2.9). Other events share the file with a key
``event``: ``anki`` (``wb.anki_done``), ``tests`` (``run_pytest_group``: the counts of a test group), ``journal``.

The log is written **only in the learner's repository**: when ``mon_travail/suivi/`` exists and the notebook does
not run from the repository outside ``mon_travail/`` (the notebooks of ``chapitres/``, the tests and
``run_all_notebooks.py`` run from there: silence), or on Colab (whose current folder is ``/content``). The variable
``WB_CHECKS_LOG`` forces a file (tests) or disables the log (``0``). Same rule as ``wb.prod.project_dir``.

What is read from it: :func:`resume_banner` (printed by ``wb.setup()``), :func:`progress` (the session and the
chapter), :func:`chapter_report`, :func:`journal` (a recall question), and ``tools/progress.py`` (dashboard,
progression.svg, badges).
"""

from __future__ import annotations

import datetime as dt
import json
import os
import random
import re
import uuid
import sys
from functools import lru_cache
from pathlib import Path

LOG_NAME = "checks.jsonl"
STATUSES = ("correct", "wrong", "pending")
PAPER_TYPES = ("🧠", "🔁", "✏️", "∂", "🧮", "🗣️", "⚖️", "📄", "💼")   # exercises answered on paper (file 02)
SESSION_GAP = dt.timedelta(minutes=25)   # two verdicts further apart than this belong to two work sessions
_ID = re.compile(r"^([^.]+)\.([A-Z]?\d+)([a-z]*)$")

# In-memory state of this kernel: attempts and consecutive ❌ per exercise id, seeded from the log once.
_attempts: dict[str, int] = {}
_streak: dict[str, int] = {}
_seeded: set[str] = set()
_correct_chapters: set[str] = set()   # chapters with a ✅ already (first ✅ greeted once)
_run_of: dict[str, tuple] = {}        # id -> (session, cell run, a ❌ seen in this run): one run is ONE attempt (VL V7)
_log_cache: dict = {"path": None, "mtime": None, "rows": []}


# ---------------------------------------------------------------------------
# Where the log lives
# ---------------------------------------------------------------------------
_ROOT_OVERRIDE: list[Path] = []


def set_root(root: str | Path | None) -> None:
    """Read the contracts, the answers and the log of another repository (``tools/progress.py --root``, tests);
    None goes back to the repository found by ``wb.repo_root()``."""
    _ROOT_OVERRIDE.clear()
    if root is not None:
        _ROOT_OVERRIDE.append(Path(root))
    _log_cache.update(path=None, mtime=None, rows=[])


def _repo_root() -> Path | None:
    if _ROOT_OVERRIDE:
        return _ROOT_OVERRIDE[0]
    from wb.core import repo_root

    try:
        return repo_root()
    except FileNotFoundError:
        return None


def _inside(path: Path, folder: Path) -> bool:
    try:
        path.resolve().relative_to(folder.resolve())
        return True
    except (ValueError, OSError):
        return False


def log_path() -> Path | None:
    """The log file to write, or None when this process must stay silent (generation, tests, solutions).

    ``WB_CHECKS_LOG``: a path forces it, ``0`` (or empty) disables it. Otherwise the log is
    ``<repo>/mon_travail/suivi/checks.jsonl`` when that folder exists (``start_chapter.py --init``) and the
    current folder is in ``mon_travail/``, outside the repository (Colab: ``/content``) or on Colab.
    """
    forced = os.environ.get("WB_CHECKS_LOG")
    if forced is not None:
        forced = forced.strip()
        return None if forced in ("", "0", "off", "no") else Path(forced)
    root = _repo_root()
    if root is None:
        return None
    suivi = root / "mon_travail" / "suivi"
    if not suivi.is_dir():
        return None
    cwd = Path.cwd()
    if _inside(cwd, root) and not _inside(cwd, root / "mon_travail"):
        from wb.core import is_colab

        if not is_colab():
            return None
    return suivi / LOG_NAME


def is_active() -> bool:
    """True when the verdicts of this kernel are logged."""
    return log_path() is not None


# ---------------------------------------------------------------------------
# Ids
# ---------------------------------------------------------------------------
def base_id(ex_id: str) -> str:
    """The exercise of a (sub-)answer: ``"18.4a"`` -> ``"18.4"``, ``"0A.Q3"`` -> ``"0A.Q3"``."""
    match = _ID.match(str(ex_id))
    return f"{match.group(1)}.{match.group(2)}" if match else str(ex_id)


def chapter_of(ex_id: str) -> str:
    """``"18.4a"`` -> ``"18"``, ``"CP1.6"`` -> ``"CP1"``, ``"demo.1"`` -> ``"demo"``."""
    return str(ex_id).split(".", 1)[0]


def _now() -> str:
    return dt.datetime.now().isoformat(timespec="seconds")


# ---------------------------------------------------------------------------
# Writing
# ---------------------------------------------------------------------------
def _append(row: dict, path: Path | None = None) -> dict | None:
    path = path or log_path()
    if path is None:
        return None
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    except OSError:          # a read-only folder: the verdict is still printed
        return None
    return row


def _seed(ex_id: str) -> None:
    """Read the log once per id to continue the counts of earlier kernels."""
    if ex_id in _seeded:
        return
    _seeded.add(ex_id)
    rows = [r for r in read_log() if r.get("id") == ex_id]
    _attempts[ex_id] = sum(r.get("status") != "pending" for r in rows)
    attempts = []                               # one run of a cell is one attempt, whatever its number of ❌ lines
    for i, row in enumerate(rows):
        if row.get("status") == "pending":
            continue
        key = (row.get("session"), row.get("run")) if row.get("run") is not None else ("row", i)
        if attempts and attempts[-1][0] == key:
            attempts[-1][1] = attempts[-1][1] or row.get("status") == "wrong"
        else:
            attempts.append([key, row.get("status") == "wrong"])
    streak = 0
    for _key, wrong in reversed(attempts):
        if not wrong:
            break
        streak += 1
    _streak[ex_id] = streak
    if "*" not in _seeded:
        _seeded.add("*")
        _correct_chapters.update(r["chapter"] for r in read_log() if r.get("status") == "correct" and r.get("chapter"))


SESSION = uuid.uuid4().hex[:8]      # one per kernel: two kernels may give a cell the same execution count (VL V5)


def note(ex_id: str, status: str) -> dict:
    """Count and log a verdict (only when the log is active, in the learner's repository). Returns what the
    message may say::

        {"attempt": 3, "streak": 2, "first_of_chapter": False, "recovered_after": 0, "logged": True}

    ``streak``: consecutive ❌ on this id after this verdict; ``recovered_after``: the number of ❌ that preceded a
    ✅ (0 otherwise); ``first_of_chapter``: this ✅ is the first one of its chapter in the log (only known when the
    log is active).
    """
    ex_id = str(ex_id)
    if status not in STATUSES:
        raise ValueError(f"status must be one of {STATUSES}, got {status!r}")
    active = is_active()
    if not active:      # outside the learner's repository nothing is counted: the messages stay those of BIBLE §13
        return {"attempt": 0, "streak": 0, "first_of_chapter": False, "recovered_after": 0, "logged": False}
    _seed(ex_id)
    attempt = _attempts.get(ex_id, 0) + (status != "pending")   # a ⏳ is not an attempt
    _attempts[ex_id] = attempt
    before = _streak.get(ex_id, 0)
    run = _cell_run()
    # Several verdict lines of one execution of a cell are ONE attempt (VL V7, B5.12: five ❌ lines of a single try
    # said « Quatre ❌ de suite »): the streak grows once per run, and a ✅ line does not clear a run that has a ❌.
    previous = _run_of.get(ex_id)
    same_run = run is not None and previous is not None and previous[:2] == (SESSION, run)
    wrong_in_run = bool(same_run and previous[2])
    if run is not None:
        _run_of[ex_id] = (SESSION, run, wrong_in_run or status == "wrong")
    if status == "wrong" and not wrong_in_run:
        _streak[ex_id] = before + 1
    elif status == "correct" and not wrong_in_run:
        _streak[ex_id] = 0
    chapter = chapter_of(ex_id)
    first = status == "correct" and chapter not in _correct_chapters
    if status == "correct":
        _correct_chapters.add(chapter)
    fields = {"id": ex_id, "status": status, "t": _now(), "chapter": chapter, "attempt": attempt,
              "session": SESSION}
    if run is not None:
        fields["run"] = run     # the execution of the cell: two verdicts of one run share it (verdict_done)
    row = _append(fields)
    streak = _streak.get(ex_id, 0)
    if status == "wrong" and wrong_in_run:
        streak = 0                      # already counted in this run: no second 💡 line for it
    return {"attempt": attempt, "streak": streak, "first_of_chapter": first,
            "recovered_after": before if status == "correct" and not wrong_in_run else 0, "logged": row is not None}


def _cell_run() -> int | None:
    """The execution count of the notebook cell that is running (IPython), or None outside a notebook."""
    try:
        from IPython import get_ipython
    except ImportError:
        return None
    shell = get_ipython()
    count = getattr(shell, "execution_count", None) if shell is not None else None
    return int(count) if isinstance(count, int) else None


def log_event(event: str, **fields) -> dict | None:
    """Append an event line (``anki``, ``tests``, ``journal``…); None when the log is not active."""
    return _append({"event": event, "t": _now(), **fields})


def anki_done(chapter: str | None = None) -> None:
    """Note that you reviewed your Anki cards today (the resume banner then says « Anki : il y a N jours »)."""
    chapter = None if chapter is None else str(chapter)
    row = log_event("anki", chapter=chapter)
    if row is None:
        print("ℹ️ Révision non notée : ce notebook n'est pas ta copie de mon_travail/ "
              "(python tools/start_chapter.py --init crée mon_travail/suivi/, où le journal est tenu).")
    else:
        print(f"🗂️ Révision Anki notée ({row['t'][:10]}" + (f", ch. {chapter}" if chapter else "") + ").")


# ---------------------------------------------------------------------------
# Reading
# ---------------------------------------------------------------------------
def read_log(path: str | Path | None = None) -> list[dict]:
    """The rows of the log (cached on the file's modification time); [] when there is none."""
    path = Path(path) if path else log_path()
    if path is None or not path.exists():
        return []
    mtime = path.stat().st_mtime_ns
    if _log_cache["path"] == path and _log_cache["mtime"] == mtime:
        return _log_cache["rows"]
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(row, dict):
            rows.append(row)
    _log_cache.update(path=path, mtime=mtime, rows=rows)
    return rows


def checks(rows: list[dict] | None = None) -> list[dict]:
    """The check rows (``id`` + ``status``) of the log."""
    rows = read_log() if rows is None else rows
    return [r for r in rows if r.get("id") and r.get("status") in STATUSES]


def last_status(rows: list[dict] | None = None) -> dict[str, str]:
    """``{id: last status}`` over the log."""
    return {r["id"]: r["status"] for r in checks(rows)}


def correct_ids(rows: list[dict] | None = None) -> set[str]:
    """The ids whose last verdict is ✅."""
    return {i for i, s in last_status(rows).items() if s == "correct"}


def _parse_time(text: str) -> dt.datetime | None:
    try:
        return dt.datetime.fromisoformat(text)
    except (TypeError, ValueError):
        return None


def sessions(rows: list[dict]) -> list[tuple[dt.datetime, dt.datetime]]:
    """Work sessions read from the timestamps: verdicts less than SESSION_GAP apart belong to the same one."""
    times = sorted(t for t in (_parse_time(r.get("t", "")) for r in rows) if t is not None)
    out: list[list[dt.datetime]] = []
    for t in times:
        if out and t - out[-1][1] <= SESSION_GAP:
            out[-1][1] = t
        else:
            out.append([t, t])
    return [(a, b) for a, b in out]


def time_spent(rows: list[dict]) -> dt.timedelta:
    """An estimate: the span of each session, plus two minutes for its first verdict."""
    total = dt.timedelta()
    for start, end in sessions(rows):
        total += (end - start) + dt.timedelta(minutes=2)
    return total


def fmt_delta(delta: dt.timedelta) -> str:
    minutes = int(delta.total_seconds() // 60)
    if minutes < 60:
        return f"{minutes} min"
    return f"{minutes // 60} h {minutes % 60:02d}"


# ---------------------------------------------------------------------------
# The contract of a chapter (docs/syllabus/data), read without tools/syllabus.py
# ---------------------------------------------------------------------------
def _data_file(chapter: str) -> str:
    chapter = str(chapter)
    if re.fullmatch(r"CP\d", chapter) or chapter == "PF":
        return chapter.lower() + ".json"
    if re.fullmatch(r"\d+", chapter):
        return f"ch{int(chapter):02d}.json"
    return f"ch{chapter}.json"


@lru_cache(maxsize=None)
def _chapter_data_cached(root: str, chapter: str) -> dict | None:
    path = Path(root) / "docs" / "syllabus" / "data" / _data_file(chapter)
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def chapter_data(chapter: str) -> dict | None:
    """The contract of a chapter (``docs/syllabus/data/chXX.json``), or None (``demo``, unknown id)."""
    root = _repo_root()
    if root is None:
        return None
    return _chapter_data_cached(str(root), str(chapter))


def exercise_info(ex_id: str) -> dict | None:
    """The contract entry of an exercise (``type``, ``title``, ``stars``, ``minutes``…), by its base id."""
    data = chapter_data(chapter_of(ex_id))
    if not data:
        return None
    base = base_id(ex_id)
    for ex in data.get("exercises", []):
        if ex["id"] == base:
            return ex
    return None


def is_paper(ex_id: str) -> bool:
    """True for an exercise answered on paper (a quiz, a ✏️, a ∂…), checked in the « partie 0 » of a notebook."""
    info = exercise_info(ex_id)
    return bool(info) and info.get("type") in PAPER_TYPES


def chapter_dir(chapter: str) -> Path | None:
    """``chapitres/ch18_backprop`` (relative to the repository), ``checkpoints/partie_1``, or None."""
    data = chapter_data(chapter)
    if not data or not data.get("dir"):
        return None
    folder = data["dir"]
    return Path(folder) if "/" in folder else Path("chapitres") / folder


def chapter_of_path(path: str | Path) -> str | None:
    """The chapter whose folder holds ``path`` (``mon_travail/ch19_optimiseurs/…`` -> ``"19"``), or None."""
    root = _repo_root()
    if root is None:
        return None
    names = set(Path(path).resolve().parts)
    for data_file in sorted((root / "docs" / "syllabus" / "data").glob("*.json")):
        try:
            data = json.loads(data_file.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        if isinstance(data, dict) and data.get("dir") in names:
            return str(data.get("id"))
    return None


def hints_file(chapter: str) -> str | None:
    """The hints of a chapter, ``chapitres/ch18_backprop/04_indices.md`` (None for a checkpoint or the demo)."""
    folder = chapter_dir(chapter)
    if folder is None or not str(folder).startswith("chapitres"):
        return None
    return (folder / "04_indices.md").as_posix()


def answers_file(chapter: str) -> str | None:
    """The learner's paper answers, ``mon_travail/ch18_backprop/06_mes_reponses.md``."""
    folder = chapter_dir(chapter)
    if folder is None:
        return None
    if str(folder).startswith("checkpoints"):
        return (Path("mon_travail") / folder / "04_mes_reponses.md").as_posix()
    return (Path("mon_travail") / folder.name / "06_mes_reponses.md").as_posix()


@lru_cache(maxsize=None)
def _answer_ids(root: str) -> frozenset[str]:
    path = Path(root) / "src" / "wb" / "answers.json"
    if not path.exists():
        return frozenset()
    try:
        return frozenset(json.loads(path.read_text(encoding="utf-8")).get("answers", {}))
    except (OSError, ValueError):
        return frozenset()


def answer_ids() -> frozenset[str]:
    """All the ids of ``answers.json`` (the checks the workbook can verify)."""
    root = _repo_root()
    return _answer_ids(str(root)) if root else frozenset()


def verifiable(chapter: str) -> dict[str, list[str]]:
    """``{exercise id: [its answer ids]}`` for the exercises of a chapter that ``wb.check`` verifies, in the order
    of the contract (an exercise without an answer in ``answers.json`` is left to the learner's own tick)."""
    data = chapter_data(chapter) or {}
    ids = answer_ids()
    by_base: dict[str, list[str]] = {}
    for aid in ids:
        if chapter_of(aid) == str(chapter):
            by_base.setdefault(base_id(aid), []).append(aid)
    out = {}
    for ex in data.get("exercises", []):
        if ex["id"] in by_base:
            out[ex["id"]] = sorted(by_base[ex["id"]])
    for base, sub in sorted(by_base.items()):   # answers of a chapter without a contract (demo)
        out.setdefault(base, sorted(sub))
    return out


VERDICT_RUN_SECONDS = 180      # the verdicts of one run of a verification cell (tests included) fall within this


def verdict_done(ex_id: str, rows: list[dict]) -> bool:
    """An exercise checked by ``verdict``/``run_pytest_group`` only (no answer in ``answers.json``): done when its
    last verdict is ✅ and no ❌ of the same id falls within VERDICT_RUN_SECONDS before it (the same run of its
    verification cell, which may print several verdicts and the tests). When both rows carry the ``run`` of their
    cell (the IPython execution count), a different ``run`` is a different execution, whatever the delay (V4: a ❌
    then a ✅ of 13.36 rerun 116 s apart). A run that also logged a ⏳ for this id is not finished (VL V7)."""
    every = [r for r in checks(rows) if r["id"] == ex_id]
    own = [r for r in every if r["status"] != "pending"]
    if not own or own[-1]["status"] != "correct":
        return False
    final = own[-1]
    if "run" in final and any(r["status"] == "pending" and r.get("run") == final["run"]
                              and r.get("session") == final.get("session") for r in every):
        return False                # VL V7: a run that still says ⏳ (B7.9 on an empty « Run all », the full B4.30
                                    # after a reduced race) is not finished, whatever its ✅ lines
    last = _parse_time(own[-1].get("t", ""))
    if last is None:
        return True
    for r in own[:-1]:
        t = _parse_time(r.get("t", ""))
        if "session" in r and "session" in own[-1] and r["session"] != own[-1]["session"]:
            continue                # another kernel: another execution, even with the same run number (VL V5)
        if "run" in r and "run" in own[-1] and r["run"] != own[-1]["run"]:
            continue
        if r["status"] == "wrong" and t is not None and (last - t).total_seconds() <= VERDICT_RUN_SECONDS:
            return False
    return True


def done_exercises(chapter: str, rows: list[dict] | None = None) -> dict[str, bool]:
    """``{exercise id: done}``: an exercise is done when every one of its answers has ✅ as last verdict; a 🔮,
    when every one of its predictions has been checked (✅ or ❌: a prediction is not made again), and so are the
    answers that a contract lists in ``"predictions"`` (the hypotheses written before the experiment of a 🔬).

    An exercise of the contract without an answer in ``answers.json`` is judged by ``verdict_done``: always when
    its contract says it is checked by its tests (``"check": "pytest"``, a 🔨 of ``mylearn``, so that the count of
    the chapter does not grow as the learner goes), and as soon as the log holds a verdict for it otherwise (a 🔬,
    🐛 or 🏆 whose cell calls ``verdict``)."""
    rows = read_log() if rows is None else rows
    correct = correct_ids(rows)
    status = last_status(rows)
    predictions = {aid for ex in (chapter_data(chapter) or {}).get("exercises", []) for aid in ex.get("predictions", [])}
    out = {}
    for base, sub in verifiable(chapter).items():
        if is_prediction(base):     # a 🔮 is done once every prediction is checked, right or wrong: it is made once
            out[base] = all(status.get(aid) in ("correct", "wrong") for aid in sub)
        else:                       # the predictions of a 🔬 (contract field « predictions », VL V6) count the same way
            out[base] = all(status.get(aid) in ("correct", "wrong") if aid in predictions else aid in correct
                            for aid in sub)
    logged = {r["id"] for r in checks(rows)}
    for ex in (chapter_data(chapter) or {}).get("exercises", []):
        if ex["id"] in out or ex.get("optional"):
            continue
        if ex["id"] in logged or ex.get("check") == "pytest":
            out[ex["id"]] = verdict_done(ex["id"], rows)
    return out


# ---------------------------------------------------------------------------
# Messages
# ---------------------------------------------------------------------------
def _ordinal(n: int) -> str:
    return "1ᵉʳ" if n == 1 else f"{n}ᵉ"


def after_check(ex_id: str, status: str) -> list[str]:
    """Count and log a verdict, and return the lines to print after it (BIBLE §13, AMELIORATIONS §2.9):

    - 2ᵉ ❌ de suite : l'indice 1 ; 4ᵉ : l'indice 2 puis le tuteur (P8) ; au-delà, le tuteur tous les deux ❌ ;
    - ✅ après des ❌ : noter dans le journal ce qui a débloqué ;
    - premier ✅ du chapitre (quand le journal est actif) : salué une fois.
    """
    info = note(ex_id, status)
    ex_id = str(ex_id)
    lines = []
    chapter = chapter_of(ex_id)
    if status == "wrong":
        streak = info["streak"]
        hints = hints_file(chapter)
        where = f" ({hints})" if hints else ""
        if streak == 2:
            if hints:
                lines.append(f"💡 Deux ❌ de suite : ouvre l'indice 1 de {base_id(ex_id)}{where}, puis réessaie.")
            else:
                lines.append(f"💡 Deux ❌ de suite : relis l'énoncé de {base_id(ex_id)} et la section de la fiche "
                             "qu'il cite, puis réessaie.")
        elif streak == 4:
            lines.append(f"💡 Quatre ❌ de suite : " + (f"l'indice 2 de {base_id(ex_id)}{where}, " if hints else "")
                         + "puis le tuteur (prompt P8 de docs/METHODE.md) si ça ne suffit pas.")
        elif streak >= 6 and streak % 2 == 0:
            lines.append(f"💡 Toujours bloqué sur {base_id(ex_id)} : le tuteur (prompt P8), et note la question "
                         "dans ton journal.")
    elif status == "correct":
        if info["first_of_chapter"]:
            where = f"du checkpoint {str(chapter)[2:]}" if str(chapter).upper().startswith("CP") else f"du ch. {chapter}"
            lines.append(f"🎉 Premier ✅ {where} !")      # VL V6: « du ch. CP5 » read oddly
        if info["recovered_after"] >= 2:
            lines.append(f"✍️ ✅ au {_ordinal(info['attempt'])} essai : note dans ton journal ce qui t'a débloqué.")
    return lines


def paper_hint(ex_id: str) -> str:
    """For a paper exercise (partie 0), the sentence added to a ⏳: where the answer comes from (A0-38); "" else."""
    if not is_paper(ex_id):
        return ""
    answers = answers_file(chapter_of(ex_id))
    where = f" depuis {answers}" if answers else ""
    return f" Réponse papier : reporte-la ici{where}."


# ---------------------------------------------------------------------------
# Banner and reports
# ---------------------------------------------------------------------------
def _stars(n) -> str:
    return "★" * int(n or 0)


def _days_ago(text: str) -> str:
    when = _parse_time(text)
    if when is None:
        return "?"
    days = (dt.date.today() - when.date()).days
    return "aujourd'hui" if days == 0 else "hier" if days == 1 else f"il y a {days} jours"


def _last_chapter(rows: list[dict]) -> str | None:
    for row in reversed(checks(rows)):
        return row.get("chapter") or chapter_of(row["id"])
    return None


def is_prediction(ex_id: str) -> bool:
    """True for the answers of a 🔮 exercise: a wrong prediction is the point of the exercise, not a task to redo."""
    info = exercise_info(base_id(str(ex_id)))
    return bool(info) and info.get("type") == "🔮"


def next_exercise(chapter: str, rows: list[dict] | None = None) -> dict | None:
    """The first verifiable exercise of the chapter that is not done yet (contract order), or None.

    A 🔮 whose predictions have all been checked (✅ or ❌) is not proposed again: a prediction is made once."""
    rows = read_log() if rows is None else rows
    done = done_exercises(chapter, rows)
    status = last_status(rows)
    answers = verifiable(chapter)
    for base, ok in done.items():
        if ok:
            continue
        if is_prediction(base) and all(status.get(aid) in ("correct", "wrong") for aid in answers.get(base, [])):
            continue
        return exercise_info(base) or {"id": base, "type": "", "stars": 0, "minutes": 0, "title": ""}
    return None


def _last_wrong(chapter: str, rows: list[dict]) -> str | None:
    status = last_status(rows)
    for row in reversed(checks(rows)):
        if row.get("chapter") == chapter and status.get(row["id"]) == "wrong":
            return row["id"]
    return None


def resume_banner(rows: list[dict] | None = None, chapter: str | None = None) -> str | None:
    """Two or three lines to resume: last session, the chapter's count, the next exercise, the last ❌, Anki.

    ``chapter``: the chapter of the notebook being opened (``wb.setup`` reads it from the folder, ``load_mylearn``
    from its ``chapter=``); the count, the next exercise and the last ❌ are then this chapter's, and the last session
    is named with its own chapter when it differs (VL V5: the banner of ch. 19 spoke of ch. 17).
    None when the log does not exist yet (nothing to resume) or is empty.
    """
    rows = read_log() if rows is None else rows
    rows_checks = checks(rows)
    if not rows_checks:
        return None
    last = _last_chapter(rows)
    chapter = str(chapter) if chapter else last
    last_t = rows_checks[-1].get("t", "")
    done = done_exercises(chapter, rows)
    n_done, n_total = sum(done.values()), len(done)
    if chapter == last:
        first = f"📍 Dernière séance : {last_t[:10]} ({_days_ago(last_t)}) · ch. {chapter} : {n_done}/{n_total} ✅"
    else:
        first = (f"📍 Ch. {chapter} : {n_done}/{n_total} ✅ · dernière séance : {last_t[:10]} ({_days_ago(last_t)}), "
                 f"ch. {last}")
    anki = [r for r in rows if r.get("event") == "anki"]
    if anki:
        first += f" · Anki : {_days_ago(anki[-1].get('t', ''))}"
    else:
        first += " · Anki : pas encore noté (wb.anki_done())"
    lines = [first]
    nxt = next_exercise(chapter, rows)
    if nxt is not None:
        detail = " ".join(x for x in (nxt.get("type", ""), _stars(nxt.get("stars")),
                                      f"{nxt.get('minutes')} min" if nxt.get("minutes") else "") if x)
        lines.append(f"   Prochain : {nxt['id']} ({detail}) {nxt.get('title', '')}".rstrip())
    elif n_total:
        lines.append(f"   Chapitre {chapter} : tout ce qui se vérifie est ✅ : flashcards, journal, puis le suivant.")
    wrong = _last_wrong(chapter, rows)
    if wrong and is_prediction(wrong):
        lines.append(f"   Dernier 🔮 raté : {wrong} → note dans la cellule 📝 ce que tu retiens "
                     "(une prédiction ne se refait pas)")
    elif wrong:
        streak = 0
        for row in reversed([r for r in rows_checks if r["id"] == wrong]):
            if row["status"] != "wrong":
                break
            streak += 1
        hints = hints_file(chapter)
        if hints and streak >= 4:
            level = f"indice 2 ({hints}), puis tuteur P8"
        elif hints and streak >= 2:
            level = f"indice 1 ({hints})"
        elif streak >= 4:
            level = "relis l'énoncé et la fiche, puis le tuteur P8"
        else:
            level = "relis l'énoncé"
        lines.append(f"   Dernier ❌ : {wrong} → {level}")
    return "\n".join(lines)


def _count_by_status(rows: list[dict]) -> tuple[int, int, int]:
    status = last_status(rows)
    return (sum(s == "correct" for s in status.values()), sum(s == "wrong" for s in status.values()),
            sum(s == "pending" for s in status.values()))


def progress(chapter: str | None = None, *, out=print) -> dict:
    """Print the balance of this session and of a chapter (the current one by default); returns the counts."""
    rows = read_log()
    rows_checks = checks(rows)
    if not rows_checks:
        out("📊 Aucune vérification dans le journal pour l'instant" + (
            "." if is_active() else " : ce notebook n'est pas ta copie de mon_travail/ (le journal n'est pas tenu)."))
        return {"session": {}, "chapter": {}}
    today = sessions(rows_checks)[-1]
    session_rows = [r for r in rows_checks if (t := _parse_time(r.get("t", ""))) and today[0] <= t <= today[1]]
    c, w, p = _count_by_status(session_rows)
    chapter = str(chapter) if chapter else _last_chapter(rows)
    done = done_exercises(chapter, rows)
    chap_rows = [r for r in rows_checks if r.get("chapter") == chapter]
    cc, cw, cp = _count_by_status(chap_rows)
    out(f"📊 Cette séance (depuis {today[0].strftime('%H:%M')}) : {c} ✅ · {w} ❌ · {p} ⏳ "
        f"sur {len({r['id'] for r in session_rows})} vérifications")
    out(f"   Ch. {chapter} : {sum(done.values())}/{len(done)} exercices vérifiables ✅ ({cc} ✅, {cw} ❌, {cp} ⏳ par vérification) · "
        f"temps estimé {fmt_delta(time_spent(chap_rows))}")
    nxt = next_exercise(chapter, rows)
    if nxt:
        out(f"   Prochain : {nxt['id']} {nxt.get('type', '')} {nxt.get('title', '')}".rstrip())
    return {"session": {"correct": c, "wrong": w, "pending": p},
            "chapter": {"id": chapter, "done": sum(done.values()), "total": len(done),
                        "correct": cc, "wrong": cw, "pending": cp}}


def chapter_report(chapter: str, *, out=print) -> dict:
    """The balance of a chapter: ✅/❌/⏳ by exercise type, time spent, the skills of the self-assessment, and
    « tu peux maintenant : … » (the objectives of the contract)."""
    chapter = str(chapter)
    rows = read_log()
    data = chapter_data(chapter) or {}
    done = done_exercises(chapter, rows)
    status = last_status(rows)
    by_type: dict[str, list[int]] = {}
    for base, sub in verifiable(chapter).items():
        info = exercise_info(base) or {}
        counts = by_type.setdefault(info.get("type", "?"), [0, 0, 0, 0])   # done, wrong, pending, total
        counts[3] += 1
        if done[base]:
            counts[0] += 1
        elif any(status.get(a) == "wrong" for a in sub):
            counts[1] += 1
        elif any(status.get(a) == "pending" for a in sub):
            counts[2] += 1
    title = data.get("title", "")
    out(f"📘 Bilan du ch. {chapter}" + (f" — {title}" if title else ""))
    n_done, n_total = sum(done.values()), len(done)
    chap_rows = [r for r in checks(rows) if r.get("chapter") == chapter]
    out(f"   {n_done}/{n_total} exercices vérifiés ✅ · temps estimé d'après les horodatages : "
        f"{fmt_delta(time_spent(chap_rows))} ({len(sessions(chap_rows))} séance(s))")
    for kind, (d, w, p, t) in by_type.items():
        rest = "".join(x for x in (f" · {w} ❌" if w else "", f" · {p} ⏳" if p else "") if x)
        out(f"   {kind} {d}/{t} ✅{rest}")
    todo = [b for b, ok in done.items() if not ok]
    if todo:
        out(f"   Reste : {', '.join(todo[:8])}" + (f" … (+{len(todo) - 8})" if len(todo) > 8 else ""))
    objectives = data.get("objectives") or []
    if objectives and n_total and n_done == n_total:
        out("   Tu peux maintenant : " + " ; ".join(o[0].lower() + o[1:] for o in objectives[:3]) + ".")
    elif objectives:
        out("   Objectif du chapitre : " + objectives[0][0].lower() + objectives[0][1:] + ".")
    out("   Auto-évaluation : note tes niveaux (0 à 3) dans mon_travail/suivi/auto_evaluation.md, section "
        f"« {chapter} » ; tes exercices ✅ sont la preuve.")
    return {"done": n_done, "total": n_total, "by_type": by_type, "todo": todo}


# ---------------------------------------------------------------------------
# Journal: a recall question from the flashcards
# ---------------------------------------------------------------------------
def _flashcards(chapter: str) -> list[tuple[str, str]]:
    root = _repo_root()
    folder = chapter_dir(chapter)
    if root is None or folder is None:
        return []
    path = root / folder / "flashcards.csv"
    if not path.exists():
        return []
    import csv

    cards = []
    with path.open(encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle, delimiter=";"):
            front, back = (row.get("front") or "").strip(), (row.get("back") or "").strip()
            if front and back:
                cards.append((front, back))
    return cards


def _strip_html(text: str) -> str:
    return re.sub(r"<[^>]+>", "", text).replace("\\(", "").replace("\\)", "")


def recall_question(chapter: str | None = None, seed: int | None = None) -> tuple[str, str, str] | None:
    """A (chapter, question, answer) drawn from the flashcards of ``chapter`` (default: the current chapter of the
    log, else 0A); a different card every day (seed = the day)."""
    chapter = str(chapter) if chapter else (_last_chapter(read_log()) or "0A")
    rng = random.Random(dt.date.today().toordinal() if seed is None else seed)
    cards = _flashcards(chapter)
    if not cards:          # a checkpoint: one of the chapters of its part
        part = [c for c in (chapter_data(chapter) or {}).get("chapters", []) if _flashcards(c)]
        if not part:
            return None
        chapter = rng.choice(part)
        cards = _flashcards(chapter)
    front, back = rng.choice(cards)
    return chapter, _strip_html(front), _strip_html(back)


JOURNAL_TEMPLATE = """### {date} · ch. {chapter} · {minutes} min
**Fait :** {done}
**Compris (une phrase, avec mes mots) :**
**Question à poser (ou à me poser) :**
**Rappel du jour :** {question}
→ ma réponse :
"""


def journal(chapter: str | None = None, *, write: bool = True, out=print) -> str | None:
    """Print a recall question drawn from the flashcards of the current chapter (A0-19), and append today's entry
    (three fields and the question) to ``mon_travail/suivi/journal.md`` when the log is active and the entry of
    the day does not exist yet. Returns the question."""
    drawn = recall_question(chapter)
    if drawn is None:
        out("📝 Journal : pas de flashcards pour ce chapitre ; écris tes trois lignes dans mon_travail/suivi/journal.md.")
        return None
    chapter, question, answer = drawn
    rows = checks(read_log())
    today = dt.date.today().isoformat()
    today_rows = [r for r in rows if r.get("t", "").startswith(today)]
    c, w, _ = _count_by_status(today_rows)
    ids = sorted({base_id(r["id"]) for r in today_rows if r.get("status") == "correct"})
    done = (", ".join(ids[:10]) + (" …" if len(ids) > 10 else "")) if ids else "(à compléter)"
    minutes = int(time_spent(today_rows).total_seconds() // 60) if today_rows else 0
    out(f"📝 Journal du {today} — ch. {chapter} : {c} ✅ et {w} ❌ aujourd'hui.")
    out(f"   Rappel du jour (flashcard du ch. {chapter}) : {question}")
    out("   Écris ta réponse dans le journal avant de vérifier : wb.progress.recall_answer() la montre.")
    _last_recall["answer"] = answer
    path = log_path()
    if write and path is not None:
        journal_path = path.parent / "journal.md"
        if journal_path.exists():
            text = journal_path.read_text(encoding="utf-8")
            if f"### {today}" not in text:
                entry = JOURNAL_TEMPLATE.format(date=today, chapter=chapter, minutes=minutes, done=done,
                                                question=question)
                marker = "<!-- Nouvelle entrée ci-dessous, la plus récente en haut -->"
                if marker in text:
                    text = text.replace(marker, marker + "\n\n" + entry, 1)
                else:
                    text = text.rstrip("\n") + "\n\n" + entry
                journal_path.write_text(text, encoding="utf-8")
                log_event("journal", chapter=chapter)
                out(f"   Entrée du jour ajoutée en tête de {journal_path.relative_to(path.parents[2]).as_posix()}"
                    if _inside(journal_path, path.parents[2]) else f"   Entrée du jour ajoutée à {journal_path}")
    return question


_last_recall: dict = {"answer": None}


def recall_answer(out=print) -> str | None:
    """The answer of the last recall question of :func:`journal` (after you wrote yours)."""
    answer = _last_recall["answer"]
    out("ℹ️ Pose d'abord la question : wb.journal()." if answer is None else f"🗂️ Réponse de la carte : {answer}")
    return answer


# ``wb.progress()`` prints the balance of the session: the module itself is callable.
class _CallableModule(sys.modules[__name__].__class__):
    def __call__(self, chapter: str | None = None, **kwargs):
        return progress(chapter, **kwargs)


sys.modules[__name__].__class__ = _CallableModule
