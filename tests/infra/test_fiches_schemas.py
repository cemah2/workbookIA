"""Tests des fiches de schémas (``07_fiche_schemas.md`` des chapitres, ``SCHEMAS.md`` des projets).

Elles sont générées par ``tools/fiches_schemas.py`` à partir des fiches et des schémas déclarés dans
``tools/schemas/`` (BIBLE §22, 2026-12-18). Ces tests vérifient qu'elles sont à jour, qu'elles suivent leur fiche,
et qu'aucun schéma n'apporte un nombre que l'apprenant devrait trouver lui-même.
"""

import json
import re
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "tools"))

import fiches_schemas as fs  # noqa: E402
import schemakit as sk  # noqa: E402

fs.load()

CHAPTERS = fs.chapters()
DETAILS = re.compile(r"<details>.*?</details>", re.S)
NUMBER = re.compile(r"\d{1,3}(?:[ \u202f\u00a0]\d{3})+(?!\d|[.,]\d)|\d+(?:[.,]\d+)?")
# Les identifiants d'exercices (« 🔮 B2.34 ») sont des renvois, pas des nombres à trouver.
EXERCISE_IDS = {re.sub(r"^[A-Z]+", "", ex["id"]) for path in (ROOT / "docs" / "syllabus" / "data").glob("*.json")
                for ex in json.loads(path.read_text(encoding="utf-8")).get("exercises", [])}


def numbers(text: str) -> list[str]:
    """Les nombres d'un texte, écrits d'une seule façon (« 3 500 » → « 3500 », « 0,5 » → « 0.5 »)."""
    return [re.sub(r"[ \u202f\u00a0]", "", n).replace(",", ".") for n in NUMBER.findall(text)]


@pytest.fixture(autouse=True)
def _matplotlib_settings_restored():
    """Les schémas changent le style de matplotlib : on le rend tel quel aux tests suivants (test_wb_anim compare des
    images au pixel près)."""
    import matplotlib

    with matplotlib.rc_context():
        yield


def test_sheets_and_pictures_are_up_to_date():
    problems = fs.check()
    assert not problems, "relance « python tools/fiches_schemas.py » :\n" + "\n".join(problems)


def test_new_diagrams_live_in_schemas_folders():
    """Les schémas vont dans schemas/ : figures/ reste celui des figures de la fiche, que d'autres tests comptent."""
    for where, name in sk.SCHEMAS:
        assert fs.path_of(where, name).parent.name == "schemas"


@pytest.mark.parametrize("folder", CHAPTERS)
def test_sheet_follows_its_fiche(folder):
    """Les sections dans l'ordre de la fiche, chacune avec au moins une image, toutes les figures visibles de la
    fiche, et un lien vers la fiche et depuis le plan du README."""
    base = ROOT / "chapitres" / folder
    sheet = (base / fs.NAME).read_text(encoding="utf-8")
    _, sections = fs.sections_of(base)
    titles = [line[3:] for line in sheet.splitlines() if line.startswith("## ")]
    assert titles == [s["title"] for s in sections], "les sections de la fiche de schémas ne suivent pas la fiche"
    for part in re.split(r"^## .+$", sheet, flags=re.M)[1:]:
        assert "![" in part, "une section sans image"
    for s in sections:
        for src, _, _ in s["figures"]:
            assert f"]({src})" in sheet, f"la figure {src} de la fiche manque"
    assert "](01_fiche.md)" in sheet
    assert f"(chapitres/{folder}/{fs.NAME})" in (ROOT / "README.md").read_text(encoding="utf-8")


@pytest.mark.parametrize("where", fs.projects())
def test_every_project_has_its_sheet(where):
    """Chaque projet a sa fiche, ses cinq rubriques, et son cahier des charges y renvoie."""
    sheet = (ROOT / where / fs.PROJECT_NAME).read_text(encoding="utf-8")
    assert [line[3:] for line in sheet.splitlines() if line.startswith("## ")] == [h for _, h in fs.HEADINGS]
    assert f"]({fs.PROJECT_NAME})" in (ROOT / where / "README.md").read_text(encoding="utf-8")


def _known_numbers(where: str) -> set[str]:
    if where.startswith("projets/"):
        sources = [p for p in (ROOT / where).glob("*.md") if p.name != fs.PROJECT_NAME]
        text = "\n".join(p.read_text(encoding="utf-8") for p in sources)
    else:
        text = DETAILS.sub("", (ROOT / "chapitres" / where / "01_fiche.md").read_text(encoding="utf-8"))
    return set(numbers(text)) | EXERCISE_IDS


@pytest.mark.parametrize("key", sorted(sk.SCHEMAS), ids=lambda k: f"{k[0]}/{k[1]}")
def test_numbers_come_from_the_fiche(key):
    """Un nombre écrit dans un schéma (dessin, titre, texte alternatif, légende) figure dans la fiche qu'il
    illustre, hors des réponses repliées des ✋, ou dans le cahier des charges du projet ; sinon, la légende
    annonce un exemple choisi ou inventé."""
    import matplotlib.pyplot as plt

    where, name = key
    meta = sk.META[key]
    fig = sk.SCHEMAS[key]()
    drawn = [t.get_text() for ax in fig.axes for t in ax.texts]
    plt.close(fig)
    written = numbers(" ".join(drawn + [meta["title"], meta["alt"], meta["caption"]]))
    missing = sorted(set(written) - _known_numbers(where))
    if missing:
        assert "choisi" in meta["caption"] or "inventé" in meta["caption"], (
            f"{where}/{name} : {missing} ne viennent pas de la fiche, et la légende n'annonce pas un exemple choisi")


def test_project_sheet(tmp_path, monkeypatch):
    """La fiche d'un projet : cinq rubriques, dans l'ordre, et rien d'autre que les schémas déclarés."""
    where = "projets/mp0_essai"
    (tmp_path / "README.md").write_text("# MP0 · Un essai\n\nLe cahier des charges.\n", encoding="utf-8")
    meta = {k: [(f"s_{k}", {"alt": "x" * 60 + ".", "caption": "Légende.", "section": k})] for k, _ in fs.HEADINGS}
    monkeypatch.setattr(fs, "declared", lambda w: meta if w == where else {})
    text = fs.project_sheet(where, base=tmp_path)
    assert text.startswith("# MP0 · Un essai — fiche de schémas")
    assert [line[3:] for line in text.splitlines() if line.startswith("## ")] == [h for _, h in fs.HEADINGS]
    assert text.count("![") == len(fs.HEADINGS) and "(GRILLE.md)" not in text
