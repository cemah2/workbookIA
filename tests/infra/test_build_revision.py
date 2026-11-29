"""The cumulative revision of a checkpoint (AMELIORATIONS §2.9, A0-23): the bank, the generator, the helpers of
``wb.nbtools`` and the copy made by ``start_chapter.py CPn``."""

import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools"))
sys.path.insert(0, str(ROOT / "tools" / "chapters"))

import build_revision  # noqa: E402
import start_chapter  # noqa: E402
from wb.nbtools import revision_check, revision_self  # noqa: E402

CP1 = ROOT / "checkpoints" / "partie_1"
PARTS = [1, 2, 3, 4, 5, 6]
# the chapters of each part (the first half of a bank); the other half revises the parts before it
PART_CHAPTERS = {1: {"1", "2", "3", "4", "5", "6"}, 2: {"7", "8", "9", "10", "11"}, 3: {"12", "13", "14", "15"},
                 4: {"16", "17", "18", "19", "20"}, 5: {"21", "22", "23", "24"}, 6: {"25", "26", "27", "28", "29"}}


def test_real_bank_of_cp1_is_valid():
    bank = build_revision.load_bank(1)
    assert build_revision.validate(bank) == []
    kinds = [q["kind"] for q in bank["questions"]]
    assert kinds.count("value") >= 10 and kinds.count("self") >= 4
    chapters = {q["chapter"] for q in bank["questions"]}
    assert {"1", "2", "3", "4", "5", "6"} <= chapters and {"0A", "0B"} <= chapters, "the part and the parts before"
    own = [q for q in bank["questions"] if q["chapter"] in PART_CHAPTERS[1]]
    assert len(own) == 10, f"CP1: {len(own)} questions on the part, 10 expected (the other 10 revise 0A and 0B)"
    sections = {q["section"].split(".")[0] + "." + q["section"].split(".")[1] for q in bank["questions"]
                if q["chapter"] in ("0A", "0B")}
    # Python, NumPy, pandas, matplotlib (0A) and the probabilities of 0B: what the historical order puts before
    assert {"100.2", "100.8", "100.9", "100.10", "101.7"} <= sections, sections


def test_revision_names_0a_and_0b_without_their_internal_numbering():
    """VL V8: « ch. 0B, §101.2.4 » sent a beginner looking for a chapter 101; the header and the link say « 0B » and
    the title of the section."""
    text = (CP1 / "06_revision.ipynb").read_text(encoding="utf-8")
    assert "ch. 0A" not in text and "ch. 0B" not in text and "§100." not in text and "§101." not in text
    assert "0B, « Logarithmes" in text


@pytest.mark.parametrize("part", PARTS[1:])
def test_real_banks_of_cp2_to_cp6_are_valid_and_cumulative(part):
    """Half the part, half the parts before it (AMELIORATIONS §2.9), mostly checked values, some written answers,
    and a bias towards the 🔁 of the later chapters (sources ``rappel:``)."""
    bank = build_revision.load_bank(part)
    assert bank["part"] == part and build_revision.validate(bank) == []
    kinds = [q["kind"] for q in bank["questions"]]
    assert kinds.count("value") >= 12 and kinds.count("self") >= 3
    own = [q for q in bank["questions"] if q["chapter"] in PART_CHAPTERS[part]]
    assert len(own) == 10, f"CP{part}: {len(own)} questions on the part, 10 expected (the other 10 revise before)"
    assert set(PART_CHAPTERS[part]) - {q["chapter"] for q in own} <= {"28"}, "every chapter of the part is revised"
    assert sum(q["source"].startswith("rappel:") for q in bank["questions"]) >= 6, "a bias towards the 🔁"


def test_validation_names_each_problem(tmp_path):
    bank = build_revision.load_bank(1)
    broken = json.loads(json.dumps(bank))
    broken["questions"] = broken["questions"][:19]
    broken["questions"][0]["section"] = "99.9"
    broken["questions"][1]["source"] = "flashcard:Une carte qui n'existe pas"
    broken["questions"][2]["kind"] = "oral"
    broken["questions"][3]["id"] = "CP1.rev1"
    broken["questions"][4]["chapter"] = "42"
    problems = build_revision.validate(broken)
    text = "\n".join(problems)
    assert "19 questions au lieu de 20" in text
    assert "section 99.9 absente" in text and "source introuvable" in text
    assert "kind vaut value ou self" in text and "id en double" in text and "chapitre inconnu" in text


@pytest.mark.parametrize("part", PARTS)
def test_generated_notebooks_match_the_bank_and_hold_no_answer(part):
    bank = build_revision.load_bank(part)
    folder = ROOT / "checkpoints" / f"partie_{part}"
    revision = json.loads((folder / "06_revision.ipynb").read_text(encoding="utf-8"))
    solutions = json.loads((folder / "06_revision_solutions.ipynb").read_text(encoding="utf-8"))
    rev_text = "\n".join("".join(c["source"]) for c in revision["cells"])
    rev_code = "\n".join("".join(c["source"]) for c in revision["cells"] if c["cell_type"] == "code")
    answers = [c for c in solutions["cells"] if "answer" in c.get("metadata", {}).get("tags", [])]
    values = [q for q in bank["questions"] if q["kind"] == "value"]
    assert len(answers) == len(values)
    for q in bank["questions"]:
        assert q["id"] in rev_text, f"{q['id']} missing from the revision notebook"
        assert q["question"][:40] in rev_text
        if q["kind"] == "self":
            assert q["answer"][:30] not in rev_text, f"{q['id']}: the answer must stay in the solutions notebook"
            assert f'revision_self("{q["id"]}"' in rev_code
        else:
            assert f'revision_check("{q["id"]}"' in rev_code
            assert f"{q['answer']}" not in rev_code, f"{q['id']}: the answer expression must not be in the notebook"
    assert "01_fiche.md#" in rev_text, "each question links the section of its fiche"
    assert rev_code.count("= ...  # TODO") == len(bank["questions"])
    # the solutions notebook was executed: every answer cell printed its WB_ANSWER line
    for cell in answers:
        printed = "".join("".join(o.get("text", "")) for o in cell.get("outputs", []))
        assert "WB_ANSWER" in printed, \
            f"run tools/run_all_notebooks.py checkpoints/partie_{part}/06_revision_solutions.ipynb --inplace"


@pytest.mark.parametrize("part", PARTS)
def test_answers_json_holds_the_revision_values(part):
    answers = json.loads((ROOT / "src" / "wb" / "answers.json").read_text(encoding="utf-8"))["answers"]
    bank = build_revision.load_bank(part)
    missing = [q["id"] for q in bank["questions"] if q["kind"] == "value" and q["id"] not in answers]
    assert not missing, f"run tools/build_answers.py checkpoints/partie_{part}/06_revision_solutions.ipynb: {missing}"


@pytest.mark.parametrize("part", PARTS)
def test_checkpoint_readme_announces_the_revision(part):
    readme = (ROOT / "checkpoints" / f"partie_{part}" / "README.md").read_text(encoding="utf-8")
    assert "06_revision.ipynb" in readme and "06_revision_solutions.ipynb" in readme
    assert "une semaine après" in readme.lower() and "avant la synthèse" in readme


def test_revision_check_points_to_the_fiche_on_a_wrong_answer(capsys, monkeypatch):
    monkeypatch.setenv("WB_CHECKS_LOG", "0")
    fiche = "chapitres/ch05_courbes/01_fiche.md"
    assert revision_check("CP1.rev6", 1.8, fiche=fiche, section="5.4 · Le gradient").passed
    out = capsys.readouterr().out
    assert "✅ Ex CP1.rev6" in out and "À relire" not in out
    assert not revision_check("CP1.rev6", 4.2, fiche=fiche, section="5.4 · Le gradient").passed
    out = capsys.readouterr().out
    assert "❌ Ex CP1.rev6" in out and "📖 À relire avant la synthèse : fiche ch. 5, §5.4 · Le gradient" in out
    revision_check("CP1.rev6", ..., fiche=fiche, section="5.4 · Le gradient")
    out = capsys.readouterr().out
    assert "⏳" in out and "À relire" not in out


def test_revision_self_journals_a_verdict_and_refuses_text(capsys, monkeypatch, tmp_path):
    log = tmp_path / "checks.jsonl"
    monkeypatch.setenv("WB_CHECKS_LOG", str(log))
    fiche = "chapitres/ch00a_python/01_fiche.md"
    assert revision_self("CP1.rev20", ..., fiche=fiche, section="100.9.4") is None
    assert "⏳" in capsys.readouterr().out
    assert revision_self("CP1.rev20", "peut-être", fiche=fiche, section="100.9.4") is None
    assert "True" in capsys.readouterr().out
    assert revision_self("CP1.rev20", False, fiche=fiche, section="100.9.4") is False
    out = capsys.readouterr().out
    assert "📖 Ex CP1.rev20" in out and "fiche 0A, section 100.9.4" in out and "ch. 0A" not in out
    from wb.nbtools import _fiche_pointer
    assert _fiche_pointer(fiche, "100.9.4 · Compter et regrouper").startswith("fiche 0A, « Compter et regrouper »")
    assert revision_self("CP1.rev20", True, fiche=fiche, section="100.9.4") is True
    assert "✅ Ex CP1.rev20" in capsys.readouterr().out
    if log.exists():   # wb.progress.log_event (V1b) writes the events; never a value, never the answer
        rows = [json.loads(line) for line in log.read_text(encoding="utf-8").splitlines()]
        events = [r for r in rows if r.get("event") == "revision"]
        assert [r["knew"] for r in events] == [False, True] and all(r["id"] == "CP1.rev20" for r in events)
        assert all("value" not in r and "answer" not in r for r in events)


def test_start_chapter_copies_the_revision_notebook_of_a_checkpoint(tmp_path):
    root = tmp_path / "repo"
    cp = root / "checkpoints" / "partie_1"
    cp.mkdir(parents=True)
    for name in (*start_chapter.CHECKPOINT_FILES, start_chapter.REVISION_NOTEBOOK):
        (cp / name).write_text(name, encoding="utf-8")
    (root / "templates" / "mylearn_stubs").mkdir(parents=True)
    (root / "templates" / "mylearn_stubs" / "MANIFEST.json").write_text('{"base": [], "chapters": {}}', encoding="utf-8")
    (root / "suivi").mkdir()
    (root / "projets").mkdir()
    lines = []
    assert start_chapter.start_chapter("CP1", root=root, out=lines.append) == 0
    assert (root / "mon_travail" / "checkpoints" / "partie_1" / "06_revision.ipynb").read_text() == "06_revision.ipynb"
    assert any("révision cumulative" in line for line in lines), lines
    # a checkpoint without revision notebook: nothing reported as missing
    cp2 = root / "checkpoints" / "partie_2"
    cp2.mkdir()
    for name in start_chapter.CHECKPOINT_FILES:
        (cp2 / name).write_text(name, encoding="utf-8")
    lines = []
    assert start_chapter.start_chapter("CP2", root=root, out=lines.append) == 0
    assert not any("absent" in line or "révision" in line for line in lines), lines


def test_build_refuses_an_unknown_part(capsys):
    assert build_revision.main(["9", "--check"]) == 2
    assert "pas de banque" in capsys.readouterr().out


@pytest.mark.parametrize("section, expected", [("3.7", "## 3.7 · Mesurer la qualité d'un classifieur"),
                                               ("101.5.3", "### 101.5.3 · Règle de la chaîne"), ("99.1", None),
                                               ("2.3 > Mesurer la dispersion",
                                                "### Mesurer la dispersion de données : variance, écart-type, ddof")])
def test_fiche_heading_lookup(section, expected):
    folder = {"3": "ch03_probabilites", "2": "ch02_stats"}.get(section[0], "ch00b_maths")
    assert build_revision.fiche_heading(ROOT / "chapitres" / folder, section) == expected
