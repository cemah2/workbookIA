"""Tests of wb.progress: the learner's log (written only in mon_travail/), the hint escalation, the banner."""

import json
import sys
from pathlib import Path

import pytest

import wb
from wb import checker as C

progress = sys.modules["wb.progress"]
ROOT = Path(__file__).resolve().parents[2]


def _reset():
    progress._attempts.clear()
    progress._streak.clear()
    progress._seeded.clear()
    progress._correct_chapters.clear()
    progress._run_of.clear()
    progress._log_cache.update(path=None, mtime=None, rows=[])
    progress.set_root(None)


@pytest.fixture
def forced_log(tmp_path, monkeypatch):
    """The log forced to a file of tmp_path (WB_CHECKS_LOG), counters reset."""
    path = tmp_path / "checks.jsonl"
    monkeypatch.setenv("WB_CHECKS_LOG", str(path))
    _reset()
    yield path
    _reset()


@pytest.fixture
def no_log(monkeypatch):
    monkeypatch.setenv("WB_CHECKS_LOG", "0")
    _reset()
    yield
    _reset()


def _entries():
    """Three answers recorded in this process (RECORDED), so that wb.check finds them."""
    C.RECORDED.clear()
    C.record("18.98a", 0.5, decimals=2, why="calculer un delta de sortie")   # ids absent from answers.json
    C.record("18.99", 3)
    C.record("18.97", True)
    yield
    C.RECORDED.clear()


answers = pytest.fixture(_entries)


# ---------------------------------------------------------------- where the log goes
def test_ids():
    assert progress.base_id("18.4a") == "18.4"
    assert progress.base_id("0A.Q3") == "0A.Q3"
    assert progress.base_id("15.17h") == "15.17"
    assert progress.chapter_of("CP1.6a") == "CP1"
    assert progress.chapter_of("demo.1") == "demo"


def test_env_variable_forces_or_disables_the_log(tmp_path, monkeypatch):
    monkeypatch.setenv("WB_CHECKS_LOG", str(tmp_path / "x.jsonl"))
    assert progress.log_path() == tmp_path / "x.jsonl"
    monkeypatch.setenv("WB_CHECKS_LOG", "0")
    assert progress.log_path() is None and not progress.is_active()


def _fake_repo(tmp_path):
    (tmp_path / "src" / "wb").mkdir(parents=True)
    (tmp_path / "src" / "wb" / "__init__.py").write_text("")
    (tmp_path / "docs").mkdir()
    (tmp_path / "chapitres" / "ch18_backprop").mkdir(parents=True)
    (tmp_path / "mon_travail" / "ch18_backprop").mkdir(parents=True)
    return tmp_path


def test_silent_from_the_repository_outside_mon_travail(tmp_path, monkeypatch):
    repo = _fake_repo(tmp_path)
    monkeypatch.delenv("WB_CHECKS_LOG", raising=False)
    monkeypatch.setenv("WB_ROOT", str(repo))
    monkeypatch.setattr(wb.core, "is_colab", lambda: False)
    _reset()
    monkeypatch.chdir(repo / "mon_travail" / "ch18_backprop")
    assert progress.log_path() is None, "no mon_travail/suivi yet: silent"
    (repo / "mon_travail" / "suivi").mkdir()
    assert progress.log_path() == repo / "mon_travail" / "suivi" / "checks.jsonl"
    monkeypatch.chdir(repo / "chapitres" / "ch18_backprop")
    assert progress.log_path() is None, "the notebook of chapitres/ never writes the log"
    monkeypatch.chdir(repo)
    assert progress.log_path() is None, "the tests and the tools run from the root: silent"
    monkeypatch.chdir(tmp_path.parent)
    assert progress.log_path() == repo / "mon_travail" / "suivi" / "checks.jsonl", "outside the repository (Colab)"
    monkeypatch.chdir(repo / "chapitres" / "ch18_backprop")
    monkeypatch.setattr(wb.core, "is_colab", lambda: True)
    assert progress.log_path() is not None, "on Colab the learner's notebook runs from /content"
    _reset()


def test_check_writes_nothing_when_the_log_is_off(no_log, answers, capsys):
    wb.check("18.99", 3)
    assert "✅" in capsys.readouterr().out
    assert progress.read_log() == []


# ---------------------------------------------------------------- the rows
def test_check_logs_status_and_never_the_value(forced_log, answers, capsys):
    wb.check("18.99", 4)
    wb.check("18.99", 3)
    wb.check("18.97", ...)
    wb.check("18.97", "maybe")          # a wrong type is a failed attempt
    rows = [json.loads(line) for line in forced_log.read_text(encoding="utf-8").splitlines()]
    assert [r["status"] for r in rows] == ["wrong", "correct", "pending", "wrong"]
    assert [r["attempt"] for r in rows] == [1, 2, 0, 1]
    assert all(set(r) == {"id", "status", "t", "chapter", "attempt", "session"} for r in rows)
    assert all(r["chapter"] == "18" for r in rows)
    text = forced_log.read_text(encoding="utf-8")
    assert "hash" not in text and "maybe" not in text and "Bravo" not in text
    assert "Premier ✅ du ch. 18" in capsys.readouterr().out


def test_nbtools_verdicts_are_logged(forced_log, capsys):
    from wb.nbtools import checked, refuses, same, verdict

    verdict("21.6", True, "ok", "ko")
    same("21.7", "f", [1.0, 2.0], [1.0, 2.5])
    with checked("21.8"):
        raise ValueError("operands could not be broadcast together")
    refuses("21.9", "g", lambda: None)
    statuses = [r["status"] for r in progress.read_log()]
    assert statuses == ["correct", "wrong", "wrong", "wrong"]
    out = capsys.readouterr().out
    assert "annexes/erreurs_frequentes.md#python-et-numpy" in out


def test_attempt_logs_pending(forced_log, capsys):
    with wb.attempt("18.12"):
        raise NotImplementedError
    assert [r["status"] for r in progress.read_log()] == ["pending"]


# ---------------------------------------------------------------- escalation
def test_second_and_fourth_wrong_in_a_row_point_to_the_hints(forced_log, answers, capsys):
    outs = []
    for value in (1, 2, 4, 5, 6):
        wb.check("18.99", value)
        outs.append(capsys.readouterr().out)
    assert "indice" not in outs[0]
    assert "indice 1 de 18.99" in outs[1] and "chapitres/ch18_backprop/04_indices.md" in outs[1]
    assert "indice" not in outs[2]
    assert "indice 2 de 18.99" in outs[3] and "P8" in outs[3]
    assert "indice" not in outs[4]
    wb.check("18.99", 3)
    out = capsys.readouterr().out
    assert "✅" in out and "6ᵉ essai" in out and "journal" in out


def test_several_wrong_lines_of_one_cell_run_are_one_attempt(forced_log, answers, capsys, monkeypatch):
    """VL V7 (B5.12): five ❌ lines of a single execution said « Deux ❌ » then « Quatre ❌ de suite »."""
    from wb import nbtools

    run = {"n": 7}
    monkeypatch.setattr(progress, "_cell_run", lambda: run["n"])
    for _ in range(5):                         # one run of the cell, five failed checks
        nbtools.verdict("18.99", False, "", "une ligne fausse")
    nbtools.verdict("18.99", True, "une ligne juste", "")
    first = capsys.readouterr().out
    assert first.count("❌") == 5 and "💡" not in first
    run["n"] = 8                               # the learner runs the cell again: the second attempt
    with nbtools.checked("18.99"):
        nbtools.verdict("18.99", False, "", "encore fausse")
        nbtools.verdict("18.99", False, "", "toujours fausse")
        print("· fin du bilan")
    second = capsys.readouterr().out
    assert second.count("Deux ❌ de suite") == 1 and "Quatre" not in second
    assert second.index("· fin du bilan") < second.index("💡")       # the hint comes after the whole block
    _reset()                                   # a new kernel rebuilds the streak from the log: two runs, not four
    progress._seed("18.99")
    assert progress._streak["18.99"] == 2


def test_streak_survives_a_restart_of_the_kernel(forced_log, answers, capsys):
    wb.check("18.99", 1)
    _reset()                                   # a new kernel reads the log
    wb.check("18.99", 2)
    assert "indice 1" in capsys.readouterr().out


def test_hint_never_names_the_answer_and_cp_has_no_hint_file(forced_log, capsys):
    C.RECORDED.clear()
    C.record("CP1.99", 7)              # an id absent from answers.json
    capsys.readouterr()
    wb.check("CP1.99", 1)
    wb.check("CP1.99", 2)
    out = capsys.readouterr().out
    assert "Deux ❌" in out and "04_indices" not in out and "7" not in out
    C.RECORDED.clear()


def test_why_is_printed_after_a_success_and_stored_in_clear(answers, no_log, capsys):
    wb.check("18.98a", 0.5)
    assert "Ce que tu viens de prouver : tu sais calculer un delta de sortie." in capsys.readouterr().out
    assert C.RECORDED["18.98a"]["why"] == "calculer un delta de sortie"
    with pytest.raises(ValueError):
        C.make_entry("x.1", 3, why="ok")


def test_pending_of_a_paper_exercise_says_where_the_answer_comes_from(no_log, capsys):
    wb.check("0B.3a", ...)
    out = capsys.readouterr().out
    assert "Réponse papier" in out and "mon_travail/ch00b_maths/06_mes_reponses.md" in out
    wb.check("18.12a", ...)
    assert "Réponse papier" not in capsys.readouterr().out


# ---------------------------------------------------------------- banner and reports
def _write_log(path, rows):
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row) + "\n")


def test_resume_banner_and_progress(forced_log, capsys):
    answers = progress.verifiable("18")
    q1 = answers["18.Q1"]
    rows = [{"id": a, "status": "correct", "t": "2026-11-26T10:00:00", "chapter": "18", "attempt": 1} for a in q1]
    rows.append({"id": "18.9", "status": "wrong", "t": "2026-11-26T10:30:00", "chapter": "18", "attempt": 1})
    rows.append({"id": "18.9", "status": "wrong", "t": "2026-11-26T10:31:00", "chapter": "18", "attempt": 2})
    rows.append({"event": "anki", "t": "2026-11-25T09:00:00", "chapter": "18"})
    _write_log(forced_log, rows)
    banner = progress.resume_banner()
    total = len(progress.done_exercises("18", rows))      # the checked answers, and the 🔨 checked by their tests
    assert total > len(answers)
    assert "2026-11-26" in banner and f"ch. 18 : 1/{total} ✅" in banner
    assert "Prochain : 18.Q2" in banner
    assert "Dernier ❌ : 18.9 → indice 1 (chapitres/ch18_backprop/04_indices.md)" in banner
    assert "Anki : il y a" in banner
    assert wb.core.resume_banner() == banner
    counts = progress.progress()
    out = capsys.readouterr().out
    assert counts["chapter"] == {"id": "18", "done": 1, "total": total, "correct": len(q1), "wrong": 1,
                                 "pending": 0}
    assert "📊" in out and "Prochain : 18.Q2" in out
    report = progress.chapter_report("18")
    out = capsys.readouterr().out
    assert report["done"] == 1 and "🧠 1/" in out and "Bilan du ch. 18" in out and "Objectif du chapitre" in out


def test_resume_banner_does_not_propose_a_missed_prediction_again(forced_log):
    """A wrong 🔮 is the point of the exercise (V2, apprenant simulé) : not « relis l'énoncé », not « Prochain »."""
    answers = progress.verifiable("4")
    before = [base for base in answers if base != "4.21"][: list(answers).index("4.21")]
    rows = [{"id": a, "status": "correct", "t": "2026-11-26T10:00:00", "chapter": "4", "attempt": 1}
            for base in before for a in answers[base]]
    rows += [{"id": a, "status": "wrong" if a == "4.21c" else "correct", "t": "2026-11-26T10:30:00", "chapter": "4",
              "attempt": 1} for a in answers["4.21"]]
    _write_log(forced_log, rows)
    banner = progress.resume_banner()
    assert "Prochain : 4.21" not in banner and f"Prochain : {list(answers)[len(before) + 1]}" in banner
    assert "Dernier 🔮 raté : 4.21c → note dans la cellule 📝" in banner and "relis l'énoncé" not in banner


def test_resume_banner_speaks_of_the_chapter_being_opened(forced_log, capsys, tmp_path):
    """VL V5: opening ch. 19 showed « ch. 17 : 15/35 ✅ · Prochain : 17.Q1 ». The chapter of the notebook (its
    folder, or the chapter= of load_mylearn on Colab) decides; the last session keeps its own chapter."""
    q1 = progress.verifiable("17")["17.Q1"]
    _write_log(forced_log, [{"id": a, "status": "correct", "t": "2026-11-26T10:00:00", "chapter": "17", "attempt": 1}
                            for a in q1])
    banner = progress.resume_banner(chapter="19")
    assert banner.startswith("📍 Ch. 19 : 0/") and "ch. 17" in banner and "Prochain : 19." in banner
    assert "17.Q" not in banner
    assert progress.resume_banner(chapter="17") == progress.resume_banner()       # the same chapter: unchanged
    assert progress.chapter_of_path(ROOT / "mon_travail" / "ch19_optimiseurs") == "19"
    assert progress.chapter_of_path(tmp_path) is None
    # Colab: wb.setup could not read the folder and spoke of ch. 17; load_mylearn(chapter="19") completes it, once
    wb.core.resume_banner(None)
    assert wb.core.BANNER_CHAPTER == "17"
    from wb import impl
    impl._chapter_banner("19")
    impl._chapter_banner("19")
    out = capsys.readouterr().out
    assert out.count("📍 Ch. 19") == 1 and wb.core.BANNER_CHAPTER == "19"


def test_two_kernels_with_the_same_run_number_are_two_executions():
    """VL V5: 16.24 ❌ then ✅ 93 s later in a new kernel, both with run = 35: the ✅ of the second kernel counts."""
    def row(status, t, session):
        return {"id": "7.13", "status": status, "t": f"2026-11-28T10:{t}", "chapter": "7", "attempt": 1, "run": 35,
                "session": session}
    assert progress.done_exercises("7", [row("wrong", "00:00", "aaaa1111"), row("correct", "01:33", "bbbb2222")])["7.13"]
    assert not progress.done_exercises("7", [row("wrong", "00:00", "aaaa1111"), row("correct", "00:05", "aaaa1111")])["7.13"]


def test_a_run_that_still_says_pending_is_not_done():
    """VL V7: B7.9 on an empty « Run all » (✅ import, ⏳ for the rest) and B4.30 after a reduced race were ticked."""
    def row(status, t, run):
        return {"id": "7.13", "status": status, "t": f"2026-11-28T10:{t}", "chapter": "7", "attempt": 1, "run": run,
                "session": "aaaa1111"}
    assert not progress.done_exercises("7", [row("correct", "00:00", 3), row("pending", "00:01", 3)])["7.13"]
    assert progress.done_exercises("7", [row("correct", "00:00", 3), row("pending", "00:01", 3),
                                         row("correct", "05:00", 4)])["7.13"]


def test_a_logged_verdict_carries_the_session_of_its_kernel(forced_log):
    progress.note("18.98a", "wrong")
    rows = progress.read_log()
    assert rows[-1]["session"] == progress.SESSION and len(progress.SESSION) == 8


def test_banner_is_none_without_log(no_log):
    assert progress.resume_banner() is None and wb.core.resume_banner() is None


def test_anki_done_and_recall_question(forced_log, capsys):
    wb.anki_done("18")
    rows = progress.read_log()
    assert rows[-1]["event"] == "anki" and rows[-1]["chapter"] == "18"
    chapter, question, answer = progress.recall_question("18", seed=1)
    assert chapter == "18" and question and answer and "<b>" not in answer
    assert progress.recall_question("CP1", seed=1)[0] in ("1", "2", "3", "4", "5", "6")


def test_journal_writes_the_entry_of_the_day_once(forced_log, capsys):
    journal = forced_log.parent / "journal.md"
    journal.write_text("# Journal\n\n## Mes séances\n\n<!-- Nouvelle entrée ci-dessous, la plus récente en haut -->\n",
                       encoding="utf-8")
    _write_log(forced_log, [{"id": "18.4a", "status": "correct", "t": progress._now(), "chapter": "18", "attempt": 1}])
    question = wb.journal()
    assert question
    text = journal.read_text(encoding="utf-8")
    assert text.count("### ") == 1 and "Rappel du jour" in text and "18.4" in text
    wb.journal()
    assert journal.read_text(encoding="utf-8").count("### ") == 1
    out = capsys.readouterr().out
    assert "flashcard du ch. 18" in out
    progress.recall_answer()
    assert "Réponse de la carte" in capsys.readouterr().out


def test_time_spent_counts_sessions():
    import datetime as dt

    rows = [{"t": "2026-11-26T10:00:00"}, {"t": "2026-11-26T10:40:00"}, {"t": "2026-11-26T15:00:00"}]
    assert progress.sessions(rows) == [(dt.datetime(2026, 11, 26, 10), dt.datetime(2026, 11, 26, 10)),
                                       (dt.datetime(2026, 11, 26, 10, 40), dt.datetime(2026, 11, 26, 10, 40)),
                                       (dt.datetime(2026, 11, 26, 15), dt.datetime(2026, 11, 26, 15))]
    rows = [{"t": "2026-11-26T10:00:00"}, {"t": "2026-11-26T10:20:00"}, {"t": "2026-11-26T10:30:00"}]
    assert progress.fmt_delta(progress.time_spent(rows)) == "32 min"


def test_run_pytest_group_prints_the_test_progress(forced_log, capsys, tmp_path):
    from wb.nbtools import run_pytest_group

    test_file = tmp_path / "test_fake_group.py"
    test_file.write_text("def test_a(): pass\ndef test_b(): assert False, 'expected b'\n", encoding="utf-8")
    conftest = tmp_path / "conftest.py"
    conftest.write_text("", encoding="utf-8")
    run_pytest_group(test_file, root=tmp_path, args=["-p", "no:cacheprovider"])
    out = capsys.readouterr().out
    assert "📈 1/2 tests passent." in out
    test_file.write_text("def test_a(): pass\ndef test_b(): pass\n", encoding="utf-8")
    run_pytest_group(test_file, root=tmp_path)
    out = capsys.readouterr().out
    assert "tests passent" not in out                   # all green: pytest's summary says it
    events = [r for r in progress.read_log() if r.get("event") == "tests"]
    assert [e["passed"] for e in events] == [1, 2]


def test_error_anchor():
    from wb.nbtools import error_anchor

    assert error_anchor(ValueError("operands could not be broadcast together")) == "python-et-numpy"
    assert error_anchor(RuntimeError("Expected all tensors to be on the same device")) == "pytorch"
    assert error_anchor(KeyError("species")) == "pandas"
    assert error_anchor(Exception("something else entirely")) is None


def test_an_exercise_checked_by_its_tests_only_is_done_from_its_verdicts():
    """A 🔨 without an answer in answers.json (7.13: « check »: « pytest ») counts in the chapter, and is done when
    its last run of verdicts is all ✅ (VL V3: the dashboard did not tick the exercises checked by verdict)."""
    def row(ex_id, status, t):
        return {"id": ex_id, "status": status, "t": f"2026-11-28T10:{t}", "chapter": "7", "attempt": 1}
    assert progress.done_exercises("7", [])["7.13"] is False                  # listed before any verdict
    assert progress.done_exercises("7", [row("7.13", "correct", "00:00")])["7.13"] is True
    same_run = [row("7.13", "wrong", "00:00"), row("7.13", "correct", "00:30")]
    assert progress.done_exercises("7", same_run)["7.13"] is False           # one ❌ in the same run of the cell
    later = [row("7.13", "wrong", "00:00"), row("7.13", "correct", "20:00")]
    assert progress.done_exercises("7", later)["7.13"] is True               # fixed, then run again
    assert progress.done_exercises("7", [row("7.13", "wrong", "00:00")])["7.13"] is False
    # V4 (13.36 rerun 116 s later): the run of the cell, when logged, decides; without it, the 180 s window
    rerun = [dict(row("7.13", "wrong", "00:00"), run=12), dict(row("7.13", "correct", "01:56"), run=13)]
    assert progress.done_exercises("7", rerun)["7.13"] is True
    one_run = [dict(row("7.13", "wrong", "00:00"), run=12), dict(row("7.13", "correct", "00:05"), run=12)]
    assert progress.done_exercises("7", one_run)["7.13"] is False


def test_a_missed_tier_never_counts_against_its_exercise():
    """V5 (A4-23): the optional 🌟 step of 19.15 (bold driver) logs under « 19.15🌟 »; a ❌ there, even in the same
    run of the cell, leaves 19.15 done, and the tier is never an exercise of its own."""
    def row(ex_id, status, t, run=7):
        return {"id": ex_id, "status": status, "t": f"2026-11-28T10:{t}", "chapter": "19", "attempt": 1, "run": run}
    assert progress.base_id("19.15🌟") != "19.15" and progress.base_id("19.17🌟") != "19.17"
    rows = [row("19.15", "correct", "00:00"), row("19.15🌟", "wrong", "00:01"), row("19.17", "correct", "05:00", 8),
            row("19.17🌟", "wrong", "05:02", 8)]
    done = progress.done_exercises("19", rows)
    assert done["19.15"] is True and done["19.17"] is True
    assert not any("🌟" in ex_id for ex_id in done)


def test_a_missed_prediction_still_counts_as_done():
    """A 🔮 is made once (VL V3: 8.17 stayed unticked forever after a wrong prediction)."""
    subs = progress.verifiable("8")["8.17"]
    rows = [{"id": a, "status": "correct", "t": "2026-11-28T10:00:00", "chapter": "8", "attempt": 1} for a in subs]
    rows[-1]["status"] = "wrong"
    assert progress.done_exercises("8", rows)["8.17"] is True
    assert progress.done_exercises("8", rows[:-1])["8.17"] is False          # one prediction not checked yet


def test_the_predictions_of_an_experiment_count_once_checked():
    """VL V6: 21.13 (🔮, two wrong predictions) was ticked, 21.26 (🔬, one wrong prediction, the code ✅) was not.
    The answers that a contract lists in « predictions » count once checked, right or wrong, as those of a 🔮;
    the other answers of a 🔬 must still be ✅."""
    def row(ex_id, status):
        return {"id": ex_id, "status": status, "t": "2026-11-28T10:00:00", "chapter": "21", "attempt": 1}
    assert progress.chapter_data("21") and any(ex.get("predictions") == ["21.26a", "21.26b"]
                                               for ex in progress.chapter_data("21")["exercises"])
    done = progress.done_exercises("21", [row("21.26a", "correct"), row("21.26b", "wrong")])
    assert done["21.26"] is True
    assert progress.done_exercises("21", [row("21.26a", "correct")])["21.26"] is False      # one not made yet


def test_first_success_of_a_checkpoint_says_checkpoint(forced_log):
    """VL V6: « 🎉 Premier ✅ du ch. CP5 ! » read oddly: a checkpoint is not a chapter."""
    lines = progress.after_check("CP5.1", "correct")
    assert "🎉 Premier ✅ du checkpoint 5 !" in lines
    assert "🎉 Premier ✅ du ch. 21 !" in progress.after_check("21.3a", "correct")
