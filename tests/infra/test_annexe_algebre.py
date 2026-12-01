"""The appendix « L'algèbre linéaire comme outil » (annexes/algebre_lineaire_outil.md).

Its figures exist, its length stays near 3 000 visible words, each of its sections opens with a ✋ box, and the
chapters that use it (0B, 12, 18, B4) and the README point to it.
"""

import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
ANNEX = ROOT / "annexes" / "algebre_lineaire_outil.md"
TEXT = ANNEX.read_text(encoding="utf-8")
LINK = "annexes/algebre_lineaire_outil.md"
CITERS = ["chapitres/ch00b_maths/01_fiche.md", "chapitres/ch12_preparation/01_fiche.md",
          "chapitres/ch18_backprop/01_fiche.md", "chapitres/b4_llm/01_fiche.md", "README.md"]
DETAILS = re.compile(r"<details\b.*?</details>", re.S | re.I)


def test_every_image_exists():
    targets = re.findall(r"\]\((figures/[^)\s]+)\)", TEXT)
    assert len(targets) >= 8, f"expected the 5 figures, the GIF and its two twins, found {targets}"
    missing = [t for t in targets if not (ANNEX.parent / t).is_file()]
    assert not missing, f"expected every image of the appendix in annexes/figures/, missing: {missing}"


def test_the_gif_is_light_and_has_its_twins():
    gif = ANNEX.parent / "figures" / "anim_cercle_deforme.gif"
    assert gif.stat().st_size < 2_000_000, f"expected a GIF under 2 MB, got {gif.stat().st_size} bytes"
    for twin in ("anim_cercle_deforme.png", "anim_cercle_deforme_pas.png"):
        assert (gif.parent / twin).is_file(), f"expected {twin} next to the GIF (wb.anim.gif writes it)"


def test_word_budget():
    visible = len(DETAILS.sub(" ", TEXT).split())
    assert 2_500 <= visible <= 3_600, f"expected 2 500 to 3 600 visible words (≈ 3 000), got {visible}"


def test_one_stop_box_per_section():
    sections = [part for part in re.split(r"^#{2,3} (?=\d)", TEXT, flags=re.M)[1:]
                if not part.startswith("5. ")]          # « 5. À quoi ça sert » only gathers 5.1 to 5.5
    assert len(sections) == 9, f"expected 4 image sections and 5 uses, got {len(sections)}"
    for section in sections:
        title = section.splitlines()[0]
        count = len(re.findall(r"^> ✋ \*\*Arrête-toi — ", section, flags=re.M))
        assert count == 1, f"expected one ✋ box in section « {title} », got {count}"
        assert "> <details><summary>Réponse</summary>" in section, f"expected a folded answer in « {title} »"


@pytest.mark.parametrize("path", CITERS)
def test_cited_by(path):
    text = (ROOT / path).read_text(encoding="utf-8")
    assert LINK in text, f"expected {path} to link to {LINK}"
