"""The syntheses of the checkpoints (``checkpoints/partie_N/05_synthese.md``): the map with gaps of CP1 to CP6 (twelve
blanks at most, the full map folded under it, no answer readable elsewhere on the image) and « le film de la partie »
of CP1 to CP6 (the GIFs of the chapters of the part, each with its one-line caption and its fixed version)."""

import importlib
import re
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools"))
sys.path.insert(0, str(ROOT / "tools" / "chapters"))

FULL_MAP = "![Schéma : Carte mentale (carte Mermaid rendue en image)](figures/mermaid_carte_mentale.png)"
PART_CHAPTERS = {1: ["1", "2", "3", "4", "5", "6"], 2: ["7", "8", "9", "10", "11"], 3: ["12", "13", "14", "15"], 4: ["16", "17", "18", "19", "20"],
                 5: ["21", "22", "23", "24"]}


def synthese(part: int) -> str:
    return (ROOT / "checkpoints" / f"partie_{part}" / "05_synthese.md").read_text(encoding="utf-8")


def gaps_of(part: int) -> dict[str, str]:
    """{text of the Mermaid source: its gapped text} of the map with gaps of a checkpoint."""
    module = importlib.import_module(f"figures_cp{part}")
    if part == 1:
        return {key: module.FILLED[key] for key in module.GAPS}
    return module.TROUS


@pytest.mark.parametrize("part", [1, 2, 3, 4, 5, 6])
def test_the_map_with_gaps_comes_first_and_folds_the_full_map(part):
    text = synthese(part)
    assert (ROOT / "checkpoints" / f"partie_{part}" / "figures" / "carte_a_trous.png").exists()
    gapped = text.index("](figures/carte_a_trous.png)")
    folded = text.index("<details><summary><b>La carte complète</b>")
    assert gapped < folded < text.index(FULL_MAP), "the full map is folded under the map with gaps (VL V8)"


@pytest.mark.parametrize("part", [1, 2, 3, 4, 5, 6])
def test_the_gaps_are_numbered_and_no_answer_is_readable_elsewhere(part):
    """10 to 12 blanks, numbered 1..n in the order of the source; the word of a blank appears nowhere else on the map
    (VR V8: « bootstrap » and « cross-entropy » could be read in another box of CP1)."""
    import figures_cp1

    filled = gaps_of(part)
    source = figures_cp1.gapped_mermaid(part, filled)
    numbers = [int(n) for n in re.findall(r"\((\d+)\) ____", source)]
    assert 10 <= len(numbers) <= 12 and sorted(numbers) == list(range(1, len(numbers) + 1)), numbers
    for key, gapped in filled.items():
        kept = set(gapped.replace("<br/>", " ").split())
        hidden = " ".join(w for w in key.replace("<br/>", " ").split() if w not in kept)
        answers = [piece.strip(" ,.:+") for piece in hidden.split(",") if piece.strip(" ,.:+")]
        assert answers, f"CP{part}: the gap {key!r} hides nothing"
        for word in answers:        # one answer per comma-separated piece (« entropie, cross-entropy » hides two)
            assert not re.search(rf"(?<![\w-]){re.escape(word)}(?![\w-])", source, re.I), \
                f"CP{part}: « {word} », the answer of a blank, can be read elsewhere on the map with gaps"


@pytest.mark.parametrize("part", [1, 2, 3, 4, 5, 6])
def test_the_film_of_the_part_shows_existing_gifs_with_a_caption(part):
    text = synthese(part)
    assert "## 2. Le film de la partie" in text and "le film de la partie" in text.split("\n## 1.")[0]
    film = text.split("## 2. Le film de la partie", 1)[1].split("\n## 3.", 1)[0]
    gifs = re.findall(r"!\[Animation : [^\]]+\]\(\.\./\.\./chapitres/([^/]+)/figures/(anim_[\w]+)\.gif\)", film)
    assert len(gifs) >= 5, f"CP{part}: {len(gifs)} animations"
    for folder, name in gifs:
        gif = ROOT / "chapitres" / folder / "figures" / f"{name}.gif"
        assert gif.exists() and gif.with_suffix(".png").exists(), gif
        caption = re.search(rf"{name}\.gif\)\n\n\*(.+?) — \[version fixe\]\(\.\./\.\./chapitres/{folder}/figures/"
                            rf"{name}\.png\)(?: · \[pas à pas\]\([^)]+_pas\.png\) · [^*\n]+)?\*", film)   # V10: « pas à pas »
        assert caption, f"CP{part}: {name} has no one-line caption ending with its fixed version"
        assert caption.group(1).split()[0] in ("Regarde", "Suis", "Compare"), caption.group(1)
    if part in PART_CHAPTERS:
        shown = {re.match(r"ch0*(\d+)", folder).group(1) for folder, _ in gifs}
        assert set(PART_CHAPTERS[part]) <= shown, f"CP{part}: chapters without animation in the film: " \
                                                  f"{set(PART_CHAPTERS[part]) - shown}"
    assert "le film de la partie (section 2)" in text.split("## Mode d'emploi", 1)[1]
