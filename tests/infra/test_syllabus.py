"""The syllabus (docs/syllabus/data) is a contract: valid, and the documents derived from it are
up to date (BIBLE §22, session 2)."""

import importlib
import json
import re
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools"))

import build_index  # noqa: E402
import syllabus  # noqa: E402


@pytest.fixture(scope="module")
def chapters():
    return syllabus.load()


def test_syllabus_is_valid(chapters):
    problems = syllabus.validate(chapters)
    assert problems == [], "\n".join(problems[:20])


def test_check_refuses_a_stale_check_field_and_a_prefixed_recall_title(chapters):
    import copy

    ch = copy.deepcopy(chapters["3"])
    all_ids = {ex["id"]: c for c in chapters.values() for ex in c["exercises"]}
    hammer = next(ex for ex in ch["exercises"] if ex["id"] == "3.16")
    hammer["check"] = "pytest"                       # 3.16 has answers in answers.json
    recall = next(ex for ex in ch["exercises"] if ex["type"] == "🔁")
    recall["title"] = "Ch. 2 : " + recall["title"]
    errors, _ = syllabus.validate_chapter(ch, all_ids)
    assert any(e.startswith("3.16:") and "wb.check" in e for e in errors), errors
    assert any(e.startswith(recall["id"] + ":") and "prefix" in e for e in errors), errors


def test_check_refuses_a_mini_project_function_that_a_track_does_not_write(chapters):
    import copy

    chs = copy.deepcopy(chapters)
    calibration = next(ex for ex in chs["3"]["exercises"] if ex["id"] == "3.28")
    calibration["tracks"] = ["maths", "code"]           # MP1 calls calibration_curve and brier_score (3.28)
    chs["CP1"]["miniproject"]["requires"].append("metrics.not_a_function")
    problems = syllabus.validate(chs, check_stubs=False)
    assert any(p.startswith("MP1 requires metrics.calibration_curve") and "3.28" in p and "rapide" in p
               for p in problems), problems
    assert any(p.startswith("MP1 requires metrics.not_a_function") and "no exercise" in p for p in problems), problems


def test_optional_exercises_count_for_no_time_and_stay_listed(chapters):
    """AMÉLIORATIONS §2.2: an optional exercise leaves the study time of every track, keeps its place in the
    lists with the suffix « (facultatif) » (SYLLABUS, PARCOURS, dashboard), and is never removed."""
    import copy

    chs = copy.deepcopy(chapters)
    ex = next(e for e in chs["9"]["exercises"] if e["type"] == "🔬" and not e.get("gpu"))
    before = {k: syllabus.track_totals(chapters)[k]["total"] for k in ("complet",) + syllabus.TRACKS}
    minutes_before = syllabus.minutes_of(chapters["9"])["total"]
    ex["optional"], ex["optional_why"] = True, "expérience hors du besoin du MP2"
    assert syllabus.validate(chs, check_stubs=False) == []
    assert syllabus.minutes_of(chs["9"])["total"] == minutes_before - ex["minutes"]
    after = syllabus.track_totals(chs)
    for key in ("complet",) + syllabus.TRACKS:
        if key == "complet" or key in ex["tracks"]:
            assert after[key]["total"] == before[key] - ex["minutes"], key
        else:
            assert after[key]["total"] == before[key], key
        assert after[key]["n"] == syllabus.track_totals(chapters)[key]["n"]       # still listed
    plan = syllabus.track_plan(chs, "complet")["9"]
    assert ex["id"] in plan["ids"]
    shown = f"{ex['id']} | 🔬 | {ex['title']} (facultatif) |"
    assert shown in syllabus.build_syllabus(chs), f"expected « {shown} » in the SYLLABUS"
    assert f"{ex['id']} (facultatif)" in syllabus.build_parcours(chs)
    assert f"- [ ] {ex['id']} 🔬 {ex['title']} (facultatif) " in syllabus.build_dashboard(chs)
    assert "**Facultatif**" in syllabus.build_syllabus(chs)                      # the legend of the conventions


def test_check_refuses_an_optional_exercise_that_others_depend_on(chapters):
    """`optional` is a boolean with a one-line `optional_why`; a code prerequisite of a required exercise, a
    function a mini-project calls and a checkpoint item cannot be optional."""
    import copy

    chs = copy.deepcopy(chapters)
    exercises = {e["id"]: e for ch in chs.values() for e in ch["exercises"]}
    all_ids = {e["id"]: cid for cid, ch in chs.items() for e in ch["exercises"]}
    # the field itself
    ex = exercises["9.1"]
    ex["optional"] = "oui"
    errors, _ = syllabus.validate_chapter(chs["9"], all_ids)
    assert any(e.startswith("9.1:") and "boolean" in e for e in errors), errors
    ex["optional"] = True
    errors, _ = syllabus.validate_chapter(chs["9"], all_ids)
    assert any(e.startswith("9.1:") and "optional_why" in e for e in errors), errors
    ex["optional_why"] = "une raison"
    ex["title"] += " (facultatif)"
    errors, _ = syllabus.validate_chapter(chs["9"], all_ids)
    assert any(e.startswith("9.1:") and "(facultatif)" in e for e in errors), errors
    # a code prerequisite of a required exercise: 3.16 (metrics) is reused by notebook exercises of ch. 3
    chs = copy.deepcopy(chapters)
    exercises = {e["id"]: e for ch in chs.values() for e in ch["exercises"]}
    exercises["3.16"].update(optional=True, optional_why="essai")
    dependents = [e["id"] for e in exercises.values() if "3.16" in e["prereq"] and e["file"] == "03"]
    assert dependents, "the test needs an exercise whose code prerequisite is 3.16"
    problems = syllabus.validate(chs, check_stubs=False)
    assert any(p.startswith(f"{dependents[0]}:") and "3.16 is optional" in p for p in problems), problems
    # a function called by a mini-project (MP1 calls 3.28's calibration_curve)
    chs = copy.deepcopy(chapters)
    exercises = {e["id"]: e for ch in chs.values() for e in ch["exercises"]}
    exercises["3.28"].update(optional=True, optional_why="essai")
    problems = syllabus.validate(chs, check_stubs=False)
    assert any(p.startswith("MP1 requires metrics.calibration_curve") and "optional" in p for p in problems), problems
    # a checkpoint item
    chs = copy.deepcopy(chapters)
    chs["CP1"]["exercises"][0].update(optional=True, optional_why="essai")
    errors, _ = syllabus.validate_chapter(chs["CP1"], all_ids)
    assert any("cannot be optional" in e for e in errors), errors


def test_fiche_words_counts_the_visible_words_apart_from_the_folded_ones():
    """The reading time and the budget of 9 000 words count the words outside the <details> blocks."""
    text = ("un deux trois\n\n<details><summary>📚 Pour aller plus loin</summary>\n\nquatre cinq\n\n</details>\n"
            "six\n<details>\nsept huit neuf dix\n</details>")
    assert syllabus.fiche_words(text) == {"visible": 4, "folded": 14, "total": 18}   # tags count, as wc -w
    assert syllabus.fiche_words("rien de replié") == {"visible": 3, "folded": 0, "total": 3}


def test_mylearn_owners_reads_every_format_of_the_field():
    fake = {"X": {"exercises": [
        {"id": "X.1", "mylearn": "metrics.py:accuracy,precision"},
        {"id": "X.2", "mylearn": "nn/activations.py:identity, step (+ _derivative)"},
        {"id": "X.3", "mylearn": "conv.py:conv_output_size, conv.py:pad2d"},
        {"id": "X.4", "mylearn": "assemblage sans nouvelle fonction : vae.py + optim.py (Adam)"},
        {"id": "X.5", "mylearn": "metrics.py:accuracy"},          # the first exercise that writes it wins
    ]}}
    assert syllabus.mylearn_owners(fake) == {
        "metrics.accuracy": "X.1", "metrics.precision": "X.1", "nn.activations.identity": "X.2",
        "nn.activations.step": "X.2", "conv.conv_output_size": "X.3", "conv.pad2d": "X.3"}


def test_reading_time_of_a_published_sheet_follows_its_length(chapters):
    ch3, ch12 = chapters["3"], chapters["12"]
    words = syllabus.fiche_words((ROOT / "chapitres" / ch3["dir"] / "01_fiche.md").read_text(encoding="utf-8"))
    assert syllabus.fiche_minutes(ch3) == 5 * round(words["visible"] / syllabus.FICHE_WORDS_PER_MINUTE / 5)
    if syllabus.converted(ch3):                          # pedagogical pass: the book is optional reading
        assert syllabus.reading_minutes(ch3) == syllabus.fiche_minutes(ch3)
    else:
        assert syllabus.reading_minutes(ch3) == (ch3["reading_minutes"] - syllabus.FICHE_MINUTES
                                                 + syllabus.fiche_minutes(ch3))
    ch16 = chapters["16"]                                # a chapter not converted yet (V5) still counts the book
    if syllabus.published(ch16) and not syllabus.converted(ch16):
        assert syllabus.reading_minutes(ch16) == (ch16["reading_minutes"] - syllabus.FICHE_MINUTES
                                                  + syllabus.fiche_minutes(ch16))
    if not syllabus.published(ch12):                      # a sheet not written yet keeps the estimate
        assert syllabus.fiche_minutes(ch12) == syllabus.FICHE_MINUTES
        assert syllabus.reading_minutes(ch12) == ch12["reading_minutes"]
    assert syllabus.reading_minutes(chapters["0A"]) == chapters["0A"]["reading_minutes"]   # the sheet is the course


def test_published_fiches_mark_the_sections_of_the_fast_track(chapters):
    """A heading of the sheet ends with ⏩ exactly when its book section is read in the fast track (a
    track change must update the sheet). Sections without a heading of their own are not checked."""
    import re

    wrong = []
    for cid, ch in chapters.items():
        if syllabus.is_cp(cid) or not (ch.get("book") or {}).get("chapter") or not syllabus.published(ch):
            continue
        refs, fast = {s["ref"] for s in ch.get("sections", [])}, set(syllabus.rapide_sections(ch))
        fence = False
        for line in (ROOT / "chapitres" / ch["dir"] / "01_fiche.md").read_text(encoding="utf-8").splitlines():
            if line.lstrip().startswith("```"):
                fence = not fence
                continue
            m = None if fence else re.match(r"^#{2,4} (\d+(?:\.\d+)+) · (.*)$", line)
            if not m:
                continue
            numbers = [m.group(1)] + re.findall(r", (\d+(?:\.\d+)+) ", m.group(2))    # « 2.5.1 · …, 2.5.2 … »
            marked = line.rstrip().endswith("⏩")
            wrong += [f"{cid}: §{n} {'marked' if marked else 'not marked'}" for n in numbers
                      if n in refs and marked != (n in fast)]
    assert not wrong, wrong


def test_chapter_order_is_shared_with_wb():
    from wb.impl import CHAPTER_ORDER

    assert tuple(syllabus.ORDER) == CHAPTER_ORDER


@pytest.mark.parametrize("rel", ["suivi/auto_evaluation.md", "suivi/tableau_de_bord.md"])
def test_tracking_templates_follow_the_study_order(rel):
    """The sections of the tracking templates come in the order of the workbook (CP2 before ch. 12...)."""
    import re

    ids = re.findall(r"<!-- wb:section (\S+) -->", (ROOT / rel).read_text(encoding="utf-8"))
    chapters = [cid for cid in ids if cid in syllabus.ORDER]
    assert chapters == sorted(chapters, key=syllabus.ORDER.index), f"{rel}: sections out of order: {chapters}"


@pytest.mark.parametrize("rel, build", [
    ("docs/SYLLABUS.md", syllabus.build_syllabus),
    ("docs/PARCOURS.md", syllabus.build_parcours),
    ("suivi/tableau_de_bord.md", syllabus.build_dashboard),
    ("annexes/index_notions.md", build_index.build_index),
])
def test_generated_documents_are_up_to_date(chapters, rel, build):
    on_disk = (ROOT / rel).read_text(encoding="utf-8")
    assert build(chapters) == on_disk, f"{rel} is outdated: run python tools/syllabus.py build"


def test_readme_tables_are_up_to_date(chapters):
    """The plan and the tracks of README.md come from the contract (durations of docs/PARCOURS.md, statuses)."""
    on_disk = (ROOT / "README.md").read_text(encoding="utf-8")
    for name in syllabus.README_BLOCKS:
        assert f"<!-- wb:readme {name} -->" in on_disk, f"expected the block « {name} » in README.md"
    assert syllabus.update_readme(chapters, on_disk) == on_disk, "README.md is outdated: run python tools/syllabus.py build"


@pytest.mark.parametrize("rel", ["README.md", "annexes/anki.md"])
def test_links_of_the_entrance_pages_resolve(rel):
    """Every relative link of the README and of the Anki guide leads to a file, every #anchor to a heading."""
    path = ROOT / rel
    text = path.read_text(encoding="utf-8")
    anchors = {build_index.slug(h) for h in re.findall(r"^#{1,4} (.+?)\s*$", text, re.M)}
    broken = [a for a in re.findall(r"\]\(#([^)]+)\)", text) if a not in anchors]
    broken += [link for link in re.findall(r"\]\(([^)#:]+)(?:#[^)]*)?\)", text)
               if not (path.parent / link).exists()]
    assert not broken, f"expected every link of {rel} to resolve, broken: {broken}"


def test_readme_figures_match_the_repository(chapters):
    """The « En chiffres » block (tools/repo_stats.py --write): every figure but the tests is recounted here."""
    import repo_stats

    text = (ROOT / "README.md").read_text(encoding="utf-8")
    block = text.split(repo_stats.BEGIN)[1].split(repo_stats.END)[0]
    fresh = repo_stats.render(repo_stats.cheap_stats(chapters), tests=None)
    for line in fresh.splitlines():
        if line.startswith("| **") and not line.startswith("| **Tests**"):
            assert line in block, f"expected « {line[:90]}… » in README.md: run python tools/repo_stats.py --write"


@pytest.mark.parametrize("heading, anchor", [
    ("18.6 · Étape 1 : les deltas des neurones de sortie ⏩", "186--étape-1--les-deltas-des-neurones-de-sortie-"),
    ("Le workbook : `wb.check`, « Tout exécuter »", "le-workbook--wbcheck--tout-exécuter-"),
    ("Au-delà du livre : l'**early stopping**", "au-delà-du-livre--learly-stopping"),
    ("Lire la [doc](https://pytorch.org) de `nn.Module`", "lire-la-doc-de-nnmodule"),
    ("101.2.4 · Logarithmes : ln, log₂, log₁₀, changement de base",       # subscripts are not \p{Word}
     "10124--logarithmes--ln-log-log-changement-de-base"),
])
def test_index_anchors_are_those_of_github(heading, anchor):
    assert build_index.slug(heading) == anchor


def test_index_of_notions_stays_under_what_github_displays():
    """GitHub truncates the display of a file beyond about 500 KB: split the index by letter before that."""
    size = (ROOT / "annexes" / "index_notions.md").stat().st_size
    assert size < 480_000, f"expected annexes/index_notions.md under 480 000 bytes, got {size}: split it by letter"


def test_index_sorts_like_a_french_dictionary():
    words = ["zêta", "École", "eau", "écart", "Œil", "ordre", "`nn.Module`", "à quelques exemples"]
    assert sorted(words, key=build_index.fold) == ["à quelques exemples", "eau", "écart", "École", "`nn.Module`",
                                                   "Œil", "ordre", "zêta"]


def test_index_of_notions_finds_the_key_notions():
    """A few entries checked by hand (session 79): the chapter, the section of the sheet, the cross-references."""
    text = (ROOT / "annexes" / "index_notions.md").read_text(encoding="utf-8")
    targets = dict(re.findall(r"^\[(s\d+)\]: (\S+)$", text, re.M))
    entries = {m.group(1): m.group(0) for m in re.finditer(r"^- \*\*(.+?)\*\*.*$", text, re.M)}

    def links(term):
        return [targets[label] for label in re.findall(r"\]\[(s\d+)\]", entries[term])]

    assert links("rétropropagation")[0].startswith("../chapitres/ch18_backprop/01_fiche.md#18")
    assert "réutilisée : ch. 19" in entries["rétropropagation"]
    assert any(t.startswith("../chapitres/ch17_activations/01_fiche.md#178--la-softmax") for t in links("softmax"))
    assert any(t.startswith("../chapitres/ch20_deep_learning/01_fiche.md#2043--le-dropout") for t in links("dropout"))
    assert links("attention multi-têtes (MHA)")[0].startswith("../chapitres/b3_transformers/01_fiche.md#2034--")
    assert links("objectif clippé, PPO")[0].startswith("../chapitres/b8_rl_moderne/01_fiche.md#2085--ppo")
    assert any("ch29_datasets" in t for t in links("data card"))
    # the main lesson first, a mere mention of the panorama of ch. 1 after it (« évoquée » when only mentioned)
    assert links("LoRA")[0].startswith("../chapitres/b4_llm/01_fiche.md#"), links("LoRA")
    assert links("k-means")[0].startswith("../chapitres/ch07_classification/01_fiche.md#")
    assert "évoquée : [ch. 1," in entries["k-means"]
    assert links("modèle de diffusion")[0] == "../chapitres/b5_diffusion/01_fiche.md"     # its chapter's title
    # exercises named by their statement, never an unrelated exercise of the same book section
    assert "exercices : " in entries["clustering par densité"] and "7.3" not in entries["clustering par densité"]
    assert "20.2" not in entries["trace"] and "0A.36" not in entries["trace"]           # « trace » is also a verb
    # a word that starts several entries leads to them
    assert any(line.startswith("- attention → voir [attention additive](#a)") for line in text.splitlines())
    for line in ("- *backpropagation* → voir [rétropropagation](#r)", "- PPO → voir [objectif clippé, PPO](#o)",
                 "- *multi-head attention* → voir [attention multi-têtes (MHA)](#a)"):
        assert line in text.splitlines(), f"expected the cross-reference « {line} »"
    # every reference link is defined, and points to a heading of an existing page
    used = set(re.findall(r"\]\[(s\d+)\]", text))
    assert used == set(targets), f"undefined or unused reference links: {sorted(used ^ set(targets))[:5]}"
    anchors = {}
    for target in targets.values():
        path, _, anchor = target.partition("#")
        page = (ROOT / "annexes" / path).resolve()
        assert page.exists(), f"expected an existing page for {target}"
        if page not in anchors:
            anchors[page] = {s["anchor"] for s in build_index.sections_of(page)}
        assert not anchor or anchor in anchors[page], f"expected a heading of {path} with the anchor #{anchor}"
    # letters in order, and the entries of each letter in alphabetical order (accents ignored)
    sections = re.split(r"^## ", text, flags=re.M)[1:]
    for section in sections:
        names = [build_index.fold(bold or form) for bold, form in
                 re.findall(r"^- (?:\*\*(.+?)\*\*|\*?([^*\n]+?)\*? →)", section, re.M)]
        assert names == sorted(names), f"entries out of order under « {section.splitlines()[0]} »"


def test_manifest_lists_every_planned_module(chapters):
    manifest = json.loads((syllabus.STUBS / "MANIFEST.json").read_text(encoding="utf-8"))
    listed = set(manifest["base"]) | {f for fs in manifest["chapters"].values() for f in fs}
    for cid, files in syllabus.manifest(chapters).items():
        for rel in files:
            assert rel in listed, f"{cid}: {rel} missing from MANIFEST.json"


def test_every_stub_module_imports(chapters):
    import wb

    wb.load_mylearn("stubs")
    try:
        for files in syllabus.manifest(chapters).values():
            for rel in files:
                name = "mylearn." + rel[:-3].replace("/", ".").removesuffix(".__init__")
                importlib.import_module(name)
    finally:
        wb.load_mylearn("ref")


def test_tracks_are_closed_on_code_prerequisites(chapters):
    exercises = {ex["id"]: ex for ch in chapters.values() for ex in ch["exercises"]}
    for ex in exercises.values():
        for p in ex["prereq"]:
            dep = exercises.get(p)
            if dep is not None and syllabus.is_code_prereq(dep, ex):
                assert set(ex["tracks"]) <= set(dep["tracks"]), f"{ex['id']} needs {p}"


def test_track_plans_add_up(chapters):
    totals = syllabus.track_totals(chapters)
    assert totals["complet"]["n"] == sum(len(ch["exercises"]) for ch in chapters.values())
    for key in syllabus.TRACKS:
        assert totals[key]["total"] < totals["complet"]["total"]
        assert totals[key]["n"] < totals["complet"]["n"]


def test_mylearn_tests_only_use_the_mylearn_module_fixture():
    """In learner mode a missing module comes from the reference: tests must go through
    ``mylearn_module`` (which skips modules the learner does not have), never through the
    ``mylearn`` fixture or a direct import."""
    import ast

    for path in sorted((ROOT / "tests").glob("test_*.py")):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.FunctionDef):
                args = {a.arg for a in node.args.args}
                assert "mylearn" not in args, f"{path.name}:{node.name} uses the mylearn fixture"
            if isinstance(node, ast.Import):
                assert not any(a.name.split(".")[0] == "mylearn" for a in node.names), path.name
            if isinstance(node, ast.ImportFrom) and node.module:
                assert node.module.split(".")[0] != "mylearn", f"{path.name}: import from mylearn"


def test_stats_measures_the_length_of_the_build_statements(tmp_path, capsys):
    """`syllabus.py stats` also shows the mean length of the 🔨/📦 statements per part (an indicator, BIBLE §12):
    a statement runs from its heading over the Markdown cells up to the first code cell or the next heading,
    without its heading, objective, prerequisites, mylearn box and the « Contrat commun » paragraph of its module."""
    folder = tmp_path / "chapitres" / "ch99_essai"
    folder.mkdir(parents=True)

    def md(text):
        return {"cell_type": "markdown", "metadata": {}, "source": text}

    def code(text):
        return {"cell_type": "code", "metadata": {}, "source": text, "outputs": [], "execution_count": None}

    cells = [
        md("### Ex 99.1 — Une fonction 🔨 ★★ ⏱️ 30 min\n**Objectif :** pas compté.  \n**Prérequis :** non plus\n\n"
           "> **Mode d'emploi mylearn** : encadré\n> sur deux lignes\n\n**Contrat commun de `essai.py`** : pas "
           "compté,\nsur deux lignes\n\nun deux trois"),
        md("quatre cinq"),
        code("x = ..."),
        md("six, après la cellule de code : hors de l'énoncé"),
        md("### Ex 99.2 — Une librairie 📦 ★ ⏱️ 20 min\n**Objectif :** rien\n\nun deux"),
        md("### Ex 99.3 — Un quiz 🧠 ★ ⏱️ 5 min\nun deux trois quatre"),
    ]
    (folder / "03_notebook.ipynb").write_text(json.dumps({"cells": cells}), encoding="utf-8")
    ch = {"id": "12", "dir": "ch99_essai", "exercises": [{"id": "99.1", "type": "🔨"}, {"id": "99.2", "type": "📦"},
                                                          {"id": "99.3", "type": "🧠"}]}
    assert syllabus.statement_words(ch, tmp_path) == {"99.1": 5, "99.2": 2}
    lines = syllabus.render_scaffolding({"12": ch}, tmp_path)
    assert "| III · ML classique | 1 | 5 | 1 | 2 | 99.1 (5) |" in lines
    (folder / "EN_COURS.md").write_text("en cours", encoding="utf-8")      # not published yet: not measured
    assert syllabus.statement_words(ch, tmp_path) == {}
    assert syllabus.main(["stats"]) == 0                                   # the real repository: no failure
    text = capsys.readouterr().out
    assert "Longueur moyenne des énoncés 🔨 et 📦" in text and "| III · ML classique |" in text


# Formats of the published Markdown supports (audit P5 of parts V and VI, R9; formats fixed in session 43, BIBLE §22
# 2026-10-04). A support follows the contract: these tests stop the drift seen from one audit to the next.

def _published_chapters(chapters):
    return [ch for cid, ch in chapters.items()
            if not syllabus.is_cp(cid) and ch.get("dir") and syllabus.published(ch)]


def _support_lines(ch, names):
    for name in names:
        path = ROOT / "chapitres" / ch["dir"] / name
        if path.exists():
            for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
                yield name, number, line


def test_exercise_headers_of_hints_and_solutions_end_with_the_icon_of_their_type(chapters):
    """(a) « ### Ex N.k — Titre icône » in 04_indices.md and 05_solutions.md: the icon of the contract type."""
    import re

    wrong = []
    for ch in _published_chapters(chapters):
        types = {e["id"]: e["type"] for e in ch["exercises"]}
        for name, number, line in _support_lines(ch, ("04_indices.md", "05_solutions.md")):
            m = re.match(r"### Ex (\S+) — (.*)$", line)
            if m and not m.group(2).rstrip().endswith(types.get(m.group(1), "\0")):
                wrong.append(f"{ch['dir']}/{name}:{number}: expected the icon {types.get(m.group(1))} at the end "
                             f"of « {line} »")
    assert not wrong, f"{len(wrong)} header(s): " + " | ".join(wrong[:20])


# Chapters 0B to 7 name a recall of part 0 « 0A : … » or « 0B : … », a form older than the rule of session 43 (the
# rule applies from ch. 12 on, which session 43 aligned; ch. 8 to 11 already follow it).
RECALL_PREFIX_FROM = "12"


def test_recall_headers_name_their_source_chapter_then_a_lowercase(chapters):
    """(b) « ### N.R1 — Ch. M : titre » in 02, 04, 05 and 06, M being the source of the recall (its prerequisite,
    `recall_from` of the chapter), followed by a lowercase letter, unless the title starts with a name written with
    several capitals (« VGG16 », « PyTorch »)."""
    import re

    wrong = []
    for ch in _published_chapters(chapters):
        if syllabus.rank(ch["id"]) < syllabus.rank(RECALL_PREFIX_FROM):
            continue
        recalls = {e["id"]: e for e in ch["exercises"] if e["type"] == "🔁"}
        for name, number, line in _support_lines(ch, ("02_exercices.md", "04_indices.md", "05_solutions.md",
                                                      "06_mes_reponses.md")):
            m = re.match(r"#+ (?:Ex )?(\S+\.R\d+) — (.*)$", line)
            if not m or m.group(1) not in recalls:
                continue
            source = recalls[m.group(1)]["prereq"][0]
            rest = re.match(rf"Ch\. {re.escape(source)} : (\S+)", m.group(2))
            first = rest.group(1) if rest else ""
            if not rest or (first[0].isupper() and sum(c.isupper() for c in first) < 2):
                wrong.append(f"{ch['dir']}/{name}:{number}: expected « {m.group(1)} — Ch. {source} : » and a "
                             f"lowercase letter in « {line} »")
    assert not wrong, f"{len(wrong)} header(s): " + " | ".join(wrong[:20])


def test_recall_headers_of_the_exercises_show_their_stars_and_minutes(chapters):
    """(c) every recall of the contract has its header in 02_exercices.md, ending with « 🔁 ★ ⏱️ 5 min » (its stars
    and minutes)."""
    import re

    wrong = []
    for ch in _published_chapters(chapters):
        recalls = {e["id"]: e for e in ch["exercises"] if e["type"] == "🔁"}
        seen = set()
        for name, number, line in _support_lines(ch, ("02_exercices.md",)):
            m = re.match(r"#+ (?:Ex )?(\S+\.R\d+) — ", line)
            if not m or m.group(1) not in recalls:
                continue
            seen.add(m.group(1))
            e = recalls[m.group(1)]
            end = f" 🔁 {syllabus.stars(e['stars'])} ⏱️ {e['minutes']} min"
            if not line.rstrip().endswith(end):
                wrong.append(f"{ch['dir']}/{name}:{number}: expected « …{end} » at the end of « {line} »")
        wrong += [f"{ch['dir']}/02_exercices.md: expected a header for {rid}" for rid in sorted(set(recalls) - seen)]
    assert not wrong, f"{len(wrong)} header(s): " + " | ".join(wrong[:20])


def test_build_index_has_a_command_line_that_writes_only_when_asked(tmp_path, monkeypatch, capsys):
    """``--help`` prints the help and writes nothing; ``--check`` compares; no argument writes (to a copy here)."""
    out = tmp_path / "annexes" / "index_notions.md"
    out.parent.mkdir()
    monkeypatch.setattr(build_index, "ROOT", tmp_path)
    monkeypatch.setattr(build_index, "build_index", lambda chapters: "# Index des notions\n")
    with pytest.raises(SystemExit) as stop:
        build_index.main(["--help"])
    assert stop.value.code == 0 and "--check" in capsys.readouterr().out
    assert not out.exists(), "--help must not write the index"
    assert build_index.main(["--check"]) == 1 and not out.exists()
    assert build_index.main([]) == 0 and out.read_text(encoding="utf-8") == "# Index des notions\n"
    assert build_index.main(["--check"]) == 0


# ---------------------------------------------------------------------------
# Order 2026 (AMÉLIORATIONS §2.10), timelines and readable lists of PARCOURS
# ---------------------------------------------------------------------------
def test_order_2026_is_the_historical_order_up_to_cp5():
    split = syllabus.ORDER.index("CP5") + 1
    assert syllabus.ORDER_2026[:split] == syllabus.ORDER[:split]
    assert sorted(syllabus.ORDER_2026) == sorted(syllabus.ORDER) and len(set(syllabus.ORDER_2026)) == len(syllabus.ORDER)
    after = syllabus.ORDER_2026[split:]
    assert after[:5] == ["29", "B10", "B9", "B1", "B7"] and after[-2:] == ["CP6", "PF"]
    assert after.index("28") < after.index("B6"), "B6 requires the hooks of ch. 28 (part A)"
    assert after.index("B4") < after.index("B11") < after.index("25"), "B11 evaluates the models of B4"


def test_check_refuses_a_requirement_that_comes_later_in_the_order_2026(chapters, monkeypatch):
    """B6 requires the hooks of ch. 28: placing B6 before 28 in the order 2026 is an error of check."""
    order = [c for c in syllabus.ORDER_2026 if c != "28"]
    order.insert(order.index("B6") + 1, "28")
    monkeypatch.setattr(syllabus, "ORDER_2026", order)
    errors, _ = syllabus.order_2026_problems(chapters)
    assert any(e.startswith("B6 requires") and "hooks" in e and "from 28" in e for e in errors), errors
    assert any(e in syllabus.validate(chapters, check_stubs=False) for e in errors)


def test_order_2026_warnings_are_the_known_ones(chapters):
    """Knowledge prerequisites and recalls placed later in the order 2026 are warnings, listed here so that a new
    one is a decision (B4.10, a ⚖️ outside every track, discusses the Verne texts of ch. 28; 27.R1, which recalled the
    self-play of ch. 26, now recalls ch. 25, read before ch. 27 in both orders)."""
    _, warnings = syllabus.order_2026_problems(chapters)
    assert sorted(w.split(":")[0] for w in warnings) == ["B4.10"], warnings


def test_each_step_of_the_order_2026_links_to_its_line_in_parcours(chapters):
    """VL V8: the lists of PARCOURS are sorted by part, so the reader who follows the order 2026 jumps from part VI to
    VII and back; each row of the table links to the chapter's line of the full track (« #complet-29 »), whose anchor
    exists once; the dashboard, which has no such lines, keeps plain names."""
    text = syllabus.build_parcours(chapters)
    split = syllabus.ORDER_2026.index("CP5") + 1
    for cid in syllabus.ORDER_2026[split:]:
        if cid not in chapters:
            continue
        anchor = syllabus.track_anchor(cid)
        assert f"](#{anchor}) " in text or f"](#{anchor})|" in text or f"](#{anchor}) —" in text, cid
        assert text.count(f'<a id="{anchor}"></a>') == 1, cid
    assert "[0A → CP5](#complet)" in text
    dashboard = "\n".join(syllabus.render_order_2026(chapters, dashboard=True))
    assert "](#complet" not in dashboard


ORDER_LINE = re.compile(r"^\*\*Dans l'ordre 2026\*\* : (.+)$", re.M)
CHAPTER_REF = re.compile(r"\bch\. ?(\d+)\b|\b(B\d+|CP\d|PF)\b")


def test_order_2026_lines_of_the_fiches_agree_with_the_order(chapters):
    """Each sheet of the part VI and of the bonus chapters has one line « Dans l'ordre 2026 » : the chapters it
    names before « prépare / avant / ensuite » come earlier in ORDER_2026 (the first one just before it), those
    named after come later."""
    split = syllabus.ORDER_2026.index("CP5") + 1
    wrong = []
    for cid in syllabus.ORDER_2026[split:]:
        if syllabus.is_cp(cid):
            continue
        text = (ROOT / "chapitres" / chapters[cid]["dir"] / "01_fiche.md").read_text(encoding="utf-8")
        lines = ORDER_LINE.findall(text)
        if len(lines) != 1:
            wrong.append(f"{cid}: expected one line « Dans l'ordre 2026 », found {len(lines)}")
            continue
        line = lines[0]
        m = re.search(r"\b(prépare|avant|ensuite)\b", line)
        before, after = (line[:m.start()], line[m.start():]) if m else (line, "")
        refs = lambda s: [a or b for a, b in CHAPTER_REF.findall(s) if (a or b) != cid]
        here = syllabus.rank_2026(cid)
        earlier, later = refs(before), refs(after)
        if not earlier or earlier[0] != syllabus.ORDER_2026[here - 1]:
            wrong.append(f"{cid}: expected the line to start with « vient après {syllabus.ORDER_2026[here - 1]} », "
                         f"names {earlier}")
        wrong += [f"{cid}: names {r} as coming before it" for r in earlier if syllabus.rank_2026(r) > here]
        wrong += [f"{cid}: names {r} as coming after it" for r in later if syllabus.rank_2026(r) < here]
    assert not wrong, wrong


@pytest.mark.parametrize("track", list(syllabus.FRISE_TRACKS))
def test_timelines_are_up_to_date_and_deterministic(chapters, track):
    svg = syllabus.build_frise(chapters, track)
    assert svg == syllabus.build_frise(chapters, track), "the same contract gives the same SVG"
    on_disk = syllabus.frise_path(track).read_text(encoding="utf-8")
    assert svg == on_disk, f"docs/figures/frise_{track}.svg is outdated: run python tools/syllabus.py build"
    order = [c for c in syllabus.track_order(track) if c in chapters]
    titles = re.findall(r"<rect [^>]*><title>([^ ]+) · ", svg)
    seen = list(dict.fromkeys(titles))
    assert seen == order, "one box (or two, across a row) per chapter, in the order of the track"
    assert svg.count("<path ") == sum(1 for c in order if syllabus.is_cp(c)), "a diamond per checkpoint and the PF"
    assert f"frise_{track}.svg" in (ROOT / "docs" / "PARCOURS.md").read_text(encoding="utf-8")


def test_first_day_shows_the_fast_track_timeline():
    text = (ROOT / "00_setup" / "JOUR_1.md").read_text(encoding="utf-8")
    assert "## Ce qui t'attend" in text and "../docs/figures/frise_rapide.svg" in text


def test_parcours_folds_the_ids_under_a_readable_line(chapters):
    text = syllabus.build_parcours(chapters)
    assert "## Ordre conseillé 2026" in text and "Les Transformers (B3) commencent vers la" in text
    m = re.search(r"<details><summary><b>ch\. 18</b> [^<]* \(rapide\) : (\d+) ex\., [\d,]+ h — ([^<]+)</summary>",
                  text)
    assert m, "expected a readable line for ch. 18 in the fast track"
    assert 3 <= len(m.group(2).split(" · ")) <= 5
    assert syllabus.short_title("Défi : un transfert de style en moins de 2 minutes") == "un transfert de style en moins…"
    assert syllabus.short_title("mlp_backward : rétropropager à travers tout le réseau") == "mlp_backward"


def test_fast_track_sections_ignore_optional_exercises(chapters):
    """An optional exercise of the fast track does not put its book section in the fast reading (⏩)."""
    import copy

    ch = copy.deepcopy(chapters["28"])
    fast = set(syllabus.rapide_sections(ch))
    for ex in ch["exercises"]:
        if ex.get("optional") and "rapide" in ex["tracks"]:
            ex["optional"] = False
    assert fast < set(syllabus.rapide_sections(ch)), "28.4.2 is covered in the fast track only by optional 28.23"
