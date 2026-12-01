"""Tests of tools/progress.py on a throw-away learner repository (tmp_path): ticks, the global table, the SVG,
the badges and the README; the real mon_travail/ is never touched."""

import json
import re
import shutil
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools"))

import progress as tool  # noqa: E402

wb_progress = sys.modules.get("wb.progress") or __import__("wb.progress").progress


@pytest.fixture(scope="module")
def learner_repo(tmp_path_factory):
    """A repository with the real contracts and answers, a learner's dashboard and a log of a few sessions."""
    root = tmp_path_factory.mktemp("repo")
    shutil.copytree(ROOT / "docs" / "syllabus" / "data", root / "docs" / "syllabus" / "data")
    (root / "src" / "wb").mkdir(parents=True)
    shutil.copy(ROOT / "src" / "wb" / "answers.json", root / "src" / "wb" / "answers.json")
    (root / "src" / "wb" / "__init__.py").write_text("")
    (root / "templates").mkdir()
    shutil.copy(ROOT / "templates" / "README_mon_travail.md", root / "templates" / "README_mon_travail.md")
    suivi = root / "mon_travail" / "suivi"
    suivi.mkdir(parents=True)
    model = (ROOT / "suivi" / "tableau_de_bord.md").read_text(encoding="utf-8")
    text = "\n".join(line for line in model.splitlines() if not line.startswith("> **Modèle")) + "\n"
    text = text.replace("- [ ] Installer Anki (⏱️ 10 min)", "- [x] Installer Anki (⏱️ 10 min)")   # by hand
    (suivi / "tableau_de_bord.md").write_text(text, encoding="utf-8")
    (root / "mon_travail" / "mylearn").mkdir()
    (root / "mon_travail" / "mylearn" / "stats.py").write_text(   # the stubs' docstring names the word: still written
        '"""Replace every ``raise NotImplementedError`` with your code."""\n\ndef mean(v):\n    return sum(v) / len(v)\n')
    (root / "mon_travail" / "mylearn" / "nn.py").write_text("def f():\n    raise NotImplementedError\n")
    wb_progress.set_root(root)
    answers = wb_progress.verifiable("7")
    rows = []
    t = "2026-11-2{d}T1{h}:0{m}:00"
    quiz = [aid for base, sub in answers.items() if base.startswith("7.Q") for aid in sub]
    for i, aid in enumerate(quiz):                                                   # the whole quiz ✅
        rows.append({"id": aid, "status": "correct", "t": t.format(d=1, h=0, m=i % 10), "chapter": "7", "attempt": 1})
    first_ex = next(base for base in answers if not base.startswith("7.Q"))
    rows.append({"id": answers[first_ex][0], "status": "wrong", "t": t.format(d=2, h=1, m=0), "chapter": "7",
                 "attempt": 1})                                                      # one answer ❌: not done
    rows.append({"id": "7.13", "status": "correct", "t": t.format(d=2, h=1, m=2), "chapter": "7",
                 "attempt": 1})                                                      # a 🔨 checked by its tests only
    rows.append({"event": "tests", "t": t.format(d=2, h=1, m=1), "file": "tests/test_ch00a_utils.py", "keyword": "",
                 "passed": 12, "total": 12})
    with (suivi / "checks.jsonl").open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row) + "\n")
    wb_progress.set_root(None)
    return root


def test_expand_ids_and_line_ids():
    assert tool.expand_ids("18.Q1–Q3, 18.Q8") == ["18.Q1", "18.Q2", "18.Q3", "18.Q8"]
    assert tool.expand_ids("0A.E1–E5") == ["0A.E1", "0A.E2", "0A.E3", "0A.E4", "0A.E5"]
    assert tool.line_ids("- [ ] 18.4 ✏️ Rétropropagation complète ★★ 30 min") == ["18.4"]
    assert tool.line_ids("- [ ] 0A.Q1–Q12 🧠 Quiz (12 questions, 37 min)") == [f"0A.Q{i}" for i in range(1, 13)]
    assert tool.line_ids("- [ ] Mini-projet MP1 — Détecteur (≈ 8 h)") == []
    assert tool.line_ids("- [x] Flashcards importées dans Anki (30 cartes)") == []


def test_tick_lines_never_unticks():
    text = "- [x] 1.1 ✏️ a\n- [ ] 1.2 ✏️ b\n- [ ] 1.Q1–Q2 🧠 Quiz\n- [ ] 1.3 ✏️ c\n"
    out, n = tool.tick_lines(text, {"1.2", "1.Q1"})
    assert n == 1 and out == "- [x] 1.1 ✏️ a\n- [x] 1.2 ✏️ b\n- [ ] 1.Q1–Q2 🧠 Quiz\n- [ ] 1.3 ✏️ c\n"
    assert tool.tick_lines(out, set())[0] == out
    out, n = tool.tick_lines(text, {"1.Q1"}, verifiable={"1.Q1"})      # 1.Q2 has no check: it does not hold back
    assert n == 1 and "- [x] 1.Q1–Q2" in out


def test_merge_ticks_takes_the_learner_line_with_its_note():
    text = "- [ ] 1.2 ✏️ b ★ 10 min\n- [ ] 1.3 ✏️ c\n- [ ] Flashcards importées dans Anki (20 cartes)\n- [x] 1.4 ✏️ d\n"
    part = "- [x] 1.2 ✏️ b ★ 10 min → 25 min\n- [ ] 1.3 ✏️ c\n- [x] Flashcards importées dans Anki (20 cartes)\n- [ ] 1.4 ✏️ d\n"
    out, n = tool.merge_ticks(text, [part])
    assert n == 2
    assert out == ("- [x] 1.2 ✏️ b ★ 10 min → 25 min\n- [ ] 1.3 ✏️ c\n- [x] Flashcards importées dans Anki (20 cartes)\n"
                   "- [x] 1.4 ✏️ d\n")


def test_run_ticks_the_dashboard_draws_the_svg_and_the_badges(learner_repo):
    lines = []
    assert tool.run(learner_repo, "rapide", out=lines.append) == 0
    wb_progress.set_root(None)
    suivi = learner_repo / "mon_travail" / "suivi"
    text = (suivi / "tableau_de_bord.md").read_text(encoding="utf-8")
    assert "- [x] 7.Q1–Q11 🧠 Quiz" in text, "the whole quiz is ✅: its line is ticked"
    assert "- [x] Installer Anki" in text, "a tick made by hand stays"
    assert re.search(r"^- \[ \] 7\.1 ", text, re.M), "an exercise with a ❌ is not ticked"
    assert "- [x] 7.13 🔨" in text, "a 🔨 without an answer in answers.json is ticked from its verdict ✅"
    assert "| II · Concepts | 7 à 11 | 2 / " in text and "Mis à jour par `tools/progress.py`" in text
    assert text.count("## Progression globale") == 1
    svg = (suivi / "progression.svg").read_text(encoding="utf-8")
    assert "parcours rapide" in svg and "h / " in svg and "<dc:date>" not in svg
    parts = sorted(p.name for p in (suivi / "tdb").glob("*.md"))
    assert "partie_0.md" in parts and "partie_PF.md" in parts
    badges = sorted(p.stem for p in (suivi / "badges").glob("*.svg"))
    assert len(badges) == 12 and {"premier_succes", "cp1", "projet_final", "premier_module"} <= set(badges)
    readme = (learner_repo / "mon_travail" / "README.md").read_text(encoding="utf-8")
    assert "suivi/progression.svg" in readme and "/12 badges" in readme and "tests/test_ch00a_utils.py" in readme
    assert "**1** sans `NotImplementedError`" in readme and "Ce que je retiens" in readme
    earned = [line for line in lines if "badges" in line][0]
    assert "Premier ✅" in earned and "Premier module mylearn testé" in earned
    assert "(mon_travail/suivi)" not in "".join(lines)


def test_run_is_deterministic_and_keeps_ticks_from_a_part_file(learner_repo):
    suivi = learner_repo / "mon_travail" / "suivi"
    svg_before = (suivi / "progression.svg").read_bytes()
    part = suivi / "tdb" / "partie_II.md"
    text = part.read_text(encoding="utf-8")
    assert "Copie de travail de la partie II" in text
    part.write_text(text.replace("- [ ] 7.9 ", "- [x] 7.9 ", 1), encoding="utf-8")   # ticked in the part file
    assert tool.run(learner_repo, "rapide", out=lambda *_: None) == 0
    wb_progress.set_root(None)
    assert (suivi / "progression.svg").read_bytes() != svg_before, "the hours move with the tick"
    dashboard = (suivi / "tableau_de_bord.md").read_text(encoding="utf-8")
    assert re.search(r"^- \[x\] 7\.9 ", dashboard, re.M), "a tick made in the part file reaches the dashboard"
    first = (suivi / "progression.svg").read_bytes()
    tool.run(learner_repo, "rapide", out=lambda *_: None)
    wb_progress.set_root(None)
    assert (suivi / "progression.svg").read_bytes() == first, "the SVG is deterministic"


def test_run_without_suivi_says_what_to_do(tmp_path):
    lines = []
    assert tool.run(tmp_path, "complet", out=lines.append) == 1
    assert "start_chapter.py --init" in lines[0]


def test_badge_svg_is_plain_and_escaped():
    svg = tool.badge_svg({"slug": "x", "title": "A <b>", "proof": "p", "earned": False, "date": None})
    assert svg.startswith("<svg") and "&lt;b&gt;" in svg and "à venir" in svg
    svg = tool.badge_svg({"slug": "x", "title": "Premier ✅", "proof": "p", "earned": True, "date": "2026-11-28"})
    assert "2026-11-28" in svg and tool.BLUE in svg


def test_revision_summary_counts_each_checkpoint_review_and_its_sections_to_reread():
    """The cumulative reviews (ids CPN.revK) get one line per checkpoint started: done / 20, known, and the sections
    of the last ❌ or « je ne savais pas » (VL V8: the notebooks promised it, progress.py ignored the ids)."""
    bank = json.loads((ROOT / "tools" / "chapters" / "revision" / "cp1.json").read_text(encoding="utf-8"))
    by_id = {q["id"]: q for q in bank["questions"]}
    rows = [{"id": "CP1.rev1", "status": "wrong", "t": "2026-11-29T10:00:00"},
            {"id": "CP1.rev1", "status": "correct", "t": "2026-11-29T10:01:00"},     # corrected: known
            {"id": "CP1.rev4", "status": "wrong", "t": "2026-11-29T10:02:00"},
            {"event": "revision", "id": "CP1.rev2", "knew": False, "t": "2026-11-29T10:03:00"},
            {"event": "revision", "id": "CP1.rev3", "knew": None, "t": "2026-11-29T10:04:00"},   # not done
            {"id": "7.Q1", "status": "correct", "t": "2026-11-29T10:05:00"}]
    lines = tool.revision_summary(rows, ROOT)
    assert len(lines) == 1 and lines[0].startswith("Révision CP1 : 3/20 questions faites, 1 sue ; à relire : ")
    for rid in ("CP1.rev2", "CP1.rev4"):
        section = str(by_id[rid]["section"]).partition(">")[0].strip()
        chapter = by_id[rid]["chapter"]
        assert f"§{section} ({chapter if chapter.startswith('0') else 'ch. ' + chapter})" in lines[0]
    assert "(ch. 0" not in lines[0], "0A / 0B are not chapters numbered 0 (VL V8: « ch. 0A, §100.x »)"
    assert tool.revision_summary([], ROOT) == []


def test_the_first_module_badge_ignores_the_tests_of_the_queries_of_b10():
    """V11 (VL): `tests/test_chb10_queries.py` tests the queries of the notebook, not a mylearn module."""
    assert tool.is_module_test("tests/test_chb10_sqltools.py") and tool.is_module_test("tests/test_ch00a_utils.py")
    assert not tool.is_module_test("tests/test_chb10_queries.py")
    assert not tool.is_module_test("tests/infra/test_wb_anim.py")
