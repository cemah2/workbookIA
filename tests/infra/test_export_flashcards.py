"""export_flashcards.py, session 80 (AMELIORATIONS §2.8): picture cards, long backs, --tag, --due, --checkpoint."""

import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools"))

import export_flashcards  # noqa: E402

quiet = lambda *_args, **_kwargs: None  # noqa: E731
PNG = bytes.fromhex("89504e470d0a1a0a0000000d49484452000000010000000108060000001f15c4890000000d4944415478"
                    "9c6360000002000154a24f5d0000000049454e44ae426082")


def _chapter(root, name, rows, images=()):
    folder = root / "chapitres" / name
    (folder / "figures").mkdir(parents=True, exist_ok=True)
    (folder / "flashcards.csv").write_text("front;back;tags\n" + rows, encoding="utf-8")
    for image in images:
        (folder / image).write_bytes(PNG)
    return folder


def _rows(path):
    import csv

    lines = [line for line in path.read_text(encoding="utf-8").splitlines() if not line.startswith("#")]
    return list(csv.reader(lines, delimiter=";"))


# ----------------------------------------------------------------------------------------------- picture cards
def test_picture_cards_are_copied_to_a_flat_media_folder_and_rewritten(tmp_path):
    _chapter(tmp_path, "ch18_backprop",
             '"Que montre ce graphe ? <img src=""figures/anki_graphe.png"">";"Le gradient remonte";dlwb::ch18::image\n',
             images=["figures/anki_graphe.png"])
    out_file = tmp_path / "exports" / "deck.csv"
    lines = []
    assert export_flashcards.export(out_file, root=tmp_path, out=lines.append) == 0
    (row,) = _rows(out_file)
    assert '<img src="ch18_backprop__anki_graphe.png">' in row[0], row[0]
    copied = tmp_path / "exports" / "media" / "ch18_backprop__anki_graphe.png"
    assert copied.read_bytes() == PNG
    assert any("collection.media" in line for line in lines), lines


def test_check_reports_a_missing_or_remote_image(tmp_path):
    _chapter(tmp_path, "ch18_backprop",
             '"<img src=""figures/absente.png""> ?";"x";dlwb::ch18::image\n'
             '"<img src=""https://exemple.org/a.png""> ?";"y";dlwb::ch18::image\n')
    lines = []
    assert export_flashcards.export(tmp_path / "d.csv", root=tmp_path, check_only=True, out=lines.append) == 1
    assert any("image introuvable figures/absente.png" in line for line in lines), lines
    assert any("image distante" in line for line in lines), lines


def test_check_reports_a_card_cut_by_a_semicolon_meant_inside_the_text(tmp_path):
    """V2, ch. 4 (apprenant simulé) : « (−800 ;" −803) … " » kept three columns, cut in the wrong place."""
    folder = _chapter(tmp_path, "ch04_bayes",
                      'Normaliser (−800 ;" −803) : comment ?;Soustraire le maximum.";dlwb::ch04::logsumexp\n')
    cards, problems = export_flashcards.read_cards(folder / "flashcards.csv", root=tmp_path)
    assert len(cards) == 1 and any("un ; prévu dans le texte" in p for p in problems), problems
    (folder / "flashcards.csv").write_text('front;back;tags\n"Normaliser (−800 ; −803) : comment ?";'
                                           '"Soustraire le maximum.";dlwb::ch04::logsumexp\n', encoding="utf-8")
    assert export_flashcards.read_cards(folder / "flashcards.csv", root=tmp_path)[1] == []


# ---------------------------------------------------------------------------------------------------- lengths
def test_long_backs_are_a_warning_and_a_problem_for_a_converted_chapter(tmp_path):
    long_back = "mot " * 80          # 320 characters
    _chapter(tmp_path, "ch13_classifieurs", f'"Question ?";"{long_back.strip()}";dlwb::ch13::arbre\n')
    lines = []
    assert export_flashcards.export(tmp_path / "d.csv", root=tmp_path, check_only=True, out=lines.append) == 0
    assert any(line.startswith("ℹ️") and "verso(s) de plus de 220" in line for line in lines), lines
    lines = []
    assert export_flashcards.export(tmp_path / "d.csv", root=tmp_path, check_only=True, out=lines.append,
                                    strict_chapters={"13"}) == 1
    assert any(line.startswith("⚠️") and "verso(s) de plus de 220" in line for line in lines), lines


def test_card_count_is_tolerant_now_and_strict_for_a_converted_chapter(tmp_path):
    rows = "".join(f'"Q{i} ?";"R{i}";dlwb::ch02::x\n' for i in range(25))
    _chapter(tmp_path, "ch02_stats", rows)
    lines = []
    assert export_flashcards.export(tmp_path / "d.csv", root=tmp_path, check_only=True, out=lines.append) == 0
    assert not any("cartes" in line and line.startswith("⚠️") for line in lines), lines     # 25 is tolerated
    lines = []
    assert export_flashcards.export(tmp_path / "d.csv", root=tmp_path, check_only=True, out=lines.append,
                                    strict_chapters={"2"}) == 1
    assert any("25 cartes" in line and "entre 15 et 20" in line for line in lines), lines
    _chapter(tmp_path, "ch03_probabilites", '"Q ?";"R";dlwb::ch03::x\n')                    # 1 card: a warning
    lines = []
    assert export_flashcards.export(tmp_path / "d.csv", root=tmp_path, check_only=True, out=lines.append) == 0
    assert any("1 cartes (attendu : 15 à 30)" in line for line in lines), lines


# -------------------------------------------------------------------------------------------------------- --tag
def test_tag_entretien_selects_the_interview_cards_only(tmp_path):
    _chapter(tmp_path, "ch08_train_test",
             '"Comment as-tu découpé tes données ?";"Train, validation, test";dlwb::ch08::split dlwb::entretien\n'
             '"ddof ?";"n − 1";dlwb::ch08::ddof\n')
    out_file = tmp_path / "e.csv"
    assert export_flashcards.export(out_file, root=tmp_path, tag="entretien", out=quiet) == 0
    rows = _rows(out_file)
    assert [row[0] for row in rows] == ["Comment as-tu découpé tes données ?"], rows
    assert export_flashcards.export(out_file, root=tmp_path, tag="dlwb::entretien", out=quiet) == 0
    assert export_flashcards.export(tmp_path / "none.csv", root=tmp_path, tag="inconnu", out=quiet) == 2


# -------------------------------------------------------------------------------------------------------- --due
def _part_i(root):
    for name, cid in [("ch01_introduction", "01"), ("ch02_stats", "02"), ("ch03_probabilites", "03"),
                      ("ch04_bayes", "04"), ("ch05_courbes", "05"), ("ch06_information", "06"),
                      ("ch07_classification", "07"), ("ch08_train_test", "08"), ("ch09_overfitting", "09")]:
        rows = "".join(f'"{name} Q{i} ?";"R{i}";dlwb::ch{cid}::x\n' for i in range(8))
        _chapter(root, name, rows)


def test_recall_chapters_are_n_minus_1_3_and_7_in_study_order():
    assert export_flashcards.recall_chapters("9") == ["8", "6", "2"]       # CP1 is skipped: 9 − 7 = 2
    assert export_flashcards.recall_chapters("1") == ["0B"]
    assert export_flashcards.recall_chapters("0A") == []
    assert export_flashcards.recall_chapters("9", done=["2", "8"]) == ["8", "2"]
    with pytest.raises(ValueError):
        export_flashcards.recall_chapters("CP1")


def test_due_after_a_chapter_exports_the_key_cards_of_the_recalled_chapters(tmp_path):
    _part_i(tmp_path)
    out_file = tmp_path / "rappels.csv"
    assert export_flashcards.export(out_file, root=tmp_path, due="9", out=quiet) == 0
    rows = _rows(out_file)
    assert len(rows) == 15, len(rows)                                     # 5 key cards × (8, 6, 2)
    assert {row[3] for row in rows} == {"Deep Learning Workbook::Rappels::après ch. 9"}
    assert all("dlwb::rappel::ch9" in row[2].split() for row in rows)
    assert [row[0] for row in rows][:5] == [f"ch08_train_test Q{i} ?" for i in range(5)]


def test_due_prefers_the_cards_tagged_cle(tmp_path):
    _chapter(tmp_path, "ch01_introduction", '"a ?";"1";dlwb::ch01::x\n"b ?";"2";dlwb::ch01::x dlwb::cle\n')
    _chapter(tmp_path, "ch02_stats", '"c ?";"3";dlwb::ch02::x\n')
    out_file = tmp_path / "rappels.csv"
    assert export_flashcards.export(out_file, root=tmp_path, due="2", out=quiet) == 0
    assert [row[0] for row in _rows(out_file)] == ["b ?"]


def test_due_reads_the_learner_journal_and_keeps_only_the_chapters_done(tmp_path):
    _part_i(tmp_path)
    journal = tmp_path / "mon_travail" / "suivi" / "checks.jsonl"
    journal.parent.mkdir(parents=True)
    entries = [{"id": "8.3", "status": "correct", "t": "2026-11-28T10:00:00", "chapter": "8", "attempt": 1},
               {"id": "9.1", "status": "correct", "t": "2026-11-28T11:00:00", "chapter": "9", "attempt": 2},
               {"id": "6.2", "status": "wrong", "t": "2026-11-28T11:30:00", "chapter": "6", "attempt": 1},
               {"id": "2.1", "status": "correct", "t": "2026-11-27T11:30:00", "chapter": "2", "attempt": 1}]
    journal.write_text("\n".join(json.dumps(e) for e in entries) + "\n", encoding="utf-8")
    assert export_flashcards.chapters_done(tmp_path) == ["2", "8", "9"]
    out_file = tmp_path / "rappels.csv"
    lines = []
    assert export_flashcards.export(out_file, root=tmp_path, due=True, out=lines.append) == 0
    assert any("plus avancé" in line and "9" in line for line in lines), lines
    rows = _rows(out_file)
    chapters = {row[2].split()[0].split("::")[1] for row in rows}
    assert chapters == {"ch08", "ch02"}, chapters            # ch. 6 is not done (no ✅): left out


def test_due_without_journal_nor_chapter_takes_every_chapter(tmp_path):
    _part_i(tmp_path)
    out_file = tmp_path / "rappels.csv"
    lines = []
    assert export_flashcards.export(out_file, root=tmp_path, due=True, out=lines.append) == 0
    assert len(_rows(out_file)) == 9 * 5 and any("Pas de journal" in line for line in lines)


def test_due_with_an_empty_journal_writes_nothing(tmp_path):
    _part_i(tmp_path)
    journal = tmp_path / "mon_travail" / "suivi" / "checks.jsonl"
    journal.parent.mkdir(parents=True)
    journal.write_text("", encoding="utf-8")
    assert export_flashcards.export(tmp_path / "r.csv", root=tmp_path, due=True, out=quiet) == 2
    assert not (tmp_path / "r.csv").exists()


# ------------------------------------------------------------------------------------------------- --checkpoint
def test_checkpoint_deck_holds_the_synthesis_cards_and_the_key_cards_of_the_part(tmp_path):
    _part_i(tmp_path)
    synthesis = tmp_path / "checkpoints" / "partie_1"
    synthesis.mkdir(parents=True)
    (synthesis / "flashcards_synthese.csv").write_text(
        'front;back;tags\n"Bayes ou fréquence ?";"Les deux comptent";dlwb::cp1::synthese\n', encoding="utf-8")
    out_file = tmp_path / "cp1.csv"
    assert export_flashcards.export(out_file, root=tmp_path, checkpoint=1, out=quiet) == 0
    rows = _rows(out_file)
    assert len(rows) == 1 + 6 * 5, len(rows)
    assert {row[3] for row in rows} == {"Deep Learning Workbook::Partie I::Synthèse"}
    assert all("dlwb::synthese::cp1" in row[2].split() for row in rows)
    assert rows[0][0] == "Bayes ou fréquence ?"
    assert export_flashcards.export(tmp_path / "cp4.csv", root=tmp_path, checkpoint=4, out=quiet) == 2


def test_checkpoint_without_synthesis_file_says_so(tmp_path):
    _part_i(tmp_path)
    lines = []
    assert export_flashcards.export(tmp_path / "cp1.csv", root=tmp_path, checkpoint=1, out=lines.append) == 0
    assert any("flashcards_synthese.csv" in line for line in lines), lines
    assert len(_rows(tmp_path / "cp1.csv")) == 30


def test_selections_exclude_each_other(tmp_path):
    _part_i(tmp_path)
    assert export_flashcards.export(tmp_path / "x.csv", root=tmp_path, chapter="2", due="9", out=quiet) == 2


# ------------------------------------------------------------------------------------------------------- real
def test_real_decks_pass_the_check_and_name_their_long_backs():
    lines = []
    assert export_flashcards.export(ROOT / "exports" / "never_written.csv", check_only=True, out=lines.append) == 0
    assert not (ROOT / "exports" / "never_written.csv").exists()
    assert any("carte(s)" in line for line in lines)


def test_main_names_the_output_after_the_selection(tmp_path, monkeypatch):
    monkeypatch.setattr(export_flashcards, "ROOT", tmp_path)
    _part_i(tmp_path)
    assert export_flashcards.main(["--due", "9"]) == 0
    assert (tmp_path / "exports" / "dlwb_anki_rappels.csv").exists()
    assert export_flashcards.main(["--checkpoint", "1"]) == 0
    assert (tmp_path / "exports" / "dlwb_anki_synthese_partie_1.csv").exists()
