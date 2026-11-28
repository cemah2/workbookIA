"""annexes/errata_livre.md (AMÉLIORATIONS §2.6, session 80) and tools/extract_errata.py, which seeded it."""

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools"))

import extract_errata  # noqa: E402
import syllabus  # noqa: E402

ANNEXE = ROOT / "annexes" / "errata_livre.md"


def test_every_book_chapter_has_its_section_and_the_summary_links_resolve():
    text = ANNEXE.read_text(encoding="utf-8")
    chapters = syllabus.load()
    for ch in extract_errata.book_chapters(chapters):
        cid = ch["id"]
        assert f'<a id="ch{cid.lower()}"></a>' in text, f"expected a section for ch. {cid} in annexes/errata_livre.md"
        assert f"](#ch{cid.lower()})" in text, f"expected the summary to link ch. {cid}"
    assert "| Page | Le livre dit | Il faut lire | Fiche |" in text


def test_split_sentence_ignores_abbreviations_and_initials():
    said, rest = extract_errata.split_sentence("Le livre dit ceci (p. 12). En fait cela. Et encore.")
    assert (said, rest) == ("Le livre dit ceci (p. 12).", "En fait cela. Et encore.")
    said, rest = extract_errata.split_sentence("Le livre cite S. Ravuri et coll. Il se trompe.")
    assert (said, rest) == ("Le livre cite S. Ravuri et coll. Il se trompe.", "")   # no safe split: one sentence
    assert extract_errata.split_sentence("Une seule phrase") == ("Une seule phrase", "")


def test_split_box_and_page():
    said, rest = extract_errata.split_box("sujet", "Le livre écrit X (p. 1478). Il faut lire Y.")
    assert (said, rest) == ("Le livre écrit X (p. 1478).", "Il faut lire Y.")
    said, rest = extract_errata.split_box("un sujet", "Sans « Le livre » en tête, tout est correction.")
    assert said == "*un sujet*" and rest.startswith("Sans")
    assert extract_errata.page_of("voir p. 1478-1480 et §3.2", "s") == "p. 1478–1480"
    assert extract_errata.page_of("la légende de la fig. 27.22", "s") == "fig. 27.22"
    assert extract_errata.page_of("dans le §2.8.1", "s") == "§2.8.1"
    assert extract_errata.page_of("rien", "rien") == "—"


def test_build_reads_the_boxes_of_a_fake_sheet(tmp_path, capsys):
    folder = tmp_path / "chapitres" / "ch99_essai"
    folder.mkdir(parents=True)
    (folder / "01_fiche.md").write_text(
        "# Ch. 99\n\n## 99.1 · Une section ⏩\n\n"
        "> ⚠️ **Le livre, corrigé — une légende** — Le livre inverse la légende de la fig. 99.1. "
        "Le rouge est la classe 1.\n\n```\n> ⚠️ **Le livre, corrigé — dans un bloc de code** — ignoré\n```\n"
        "> ⚠️ **Piège classique — pas un erratum** — rien\n", encoding="utf-8")
    ch = {"id": "99", "dir": "ch99_essai", "title": "Essai", "book": {"volume": 1, "chapter": 99, "pages": "1-2"}}
    rows = extract_errata.boxes_of(ch, tmp_path)
    assert len(rows) == 1 and rows[0]["page"] == "fig. 99.1" and rows[0]["section"] == "99.1 · Une section"
    assert rows[0]["said"] == "Le livre inverse la légende de la fig. 99.1." and rows[0]["correction"] == "Le rouge est la classe 1."
    text = extract_errata.build({"99": ch}, tmp_path)
    assert '<a id="ch99"></a>' in text and "| fig. 99.1 | Le livre inverse" in text and "ch. 99, « 99.1 · Une section »" in text
    assert "1 corrections" in text
    empty = extract_errata.build({"99": {**ch, "dir": "nope"}}, tmp_path)
    assert "Aucune coquille relevée pour l'instant." in empty


def test_write_refuses_to_overwrite_the_annexe(monkeypatch, tmp_path, capsys):
    out = tmp_path / "errata_livre.md"
    out.write_text("tenu à la main", encoding="utf-8")
    monkeypatch.setattr(extract_errata, "OUTPUT", out)
    monkeypatch.setattr(extract_errata, "ROOT", tmp_path)
    monkeypatch.setattr(extract_errata.syllabus, "load", lambda: {})
    assert extract_errata.main(["--write"]) == 1
    assert out.read_text(encoding="utf-8") == "tenu à la main" and "--force" in capsys.readouterr().out
    assert extract_errata.main(["--write", "--force"]) == 0
    assert out.read_text(encoding="utf-8").startswith("# Errata du livre")
