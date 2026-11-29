"""The A4 posters of the parts (annexes/posters/, tools/build_posters.py): the six exist, regenerate to the same bytes,
embed only pictures that exist (never a flashcard image), and are cited by their syntheses."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools"))

import build_posters  # noqa: E402

POSTERS = ROOT / "annexes" / "posters"


@pytest.mark.parametrize("n", range(1, 7))
def test_the_poster_exists_and_regenerates_identically(n):
    svg, png = build_posters.render(n)
    for suffix, data in (("svg", svg), ("png", png)):
        path = POSTERS / f"partie_{n}.{suffix}"
        assert path.exists(), f"expected {path.relative_to(ROOT)} (python tools/build_posters.py)"
        assert path.read_bytes() == data, (f"expected {path.relative_to(ROOT)} to match what build_posters.py "
                                           f"writes today (rerun python tools/build_posters.py)")


def test_every_picture_of_a_poster_exists_and_is_not_a_flashcard_image():
    pictures = build_posters.figures_used()
    assert len(pictures) == 30, f"expected 5 pictures for each of the 6 posters, got {len(pictures)}"
    missing = [str(p.relative_to(ROOT)) for p in pictures if not p.exists()]
    assert not missing, f"expected every picture of a poster to exist, missing: {missing}"
    flashcards = [p.name for p in pictures if p.name.startswith("anki_")]
    assert not flashcards, f"expected no flashcard image (they hide their answer) on a poster, found: {flashcards}"
    stray = [p.name for p in pictures if p.suffix != ".png" or "figures" not in p.parts]
    assert not stray, f"expected PNG files of chapitres/*/figures/ only, found: {stray}"


def test_formulas_count_and_names_come_from_the_syntheses():
    for n, spec in build_posters.POSTERS.items():
        assert 10 <= len(spec.formulas) <= 15, f"partie_{n}: expected 10 to 15 formulas, got {len(spec.formulas)}"
        table = build_posters.formula_table(n)
        missing = [name for name in spec.formulas if name not in table]
        assert not missing, f"partie_{n}: expected these notions in the synthesis table, missing: {missing}"


def test_syntheses_and_readme_cite_the_posters():
    for n in range(1, 7):
        text = (ROOT / "checkpoints" / f"partie_{n}" / "05_synthese.md").read_text(encoding="utf-8")
        assert f"annexes/posters/partie_{n}.svg" in text, f"expected partie_{n}/05_synthese.md to link its poster"
    readme = (POSTERS / "README.md").read_text(encoding="utf-8")
    for n in range(1, 7):
        assert f"partie_{n}.svg" in readme and f"partie_{n}.png" in readme, f"expected the README to list poster {n}"
    assert "annexes/posters/README.md" in (ROOT / "README.md").read_text(encoding="utf-8")


def test_short_signature_keeps_required_parameters_only():
    assert build_posters.short_signature("def f(x: int, y: float = 1.0) -> int") == "f(x, …)"
    assert build_posters.short_signature("def g(a, b, *, c, d=2)") == "g(a, b, c, …)"
    assert build_posters.short_signature("class K:\n    def __init__(self, est: Any) -> None") == "K(est)"
    assert build_posters.short_signature("class M(alpha: float = 0.0)") == "M(…)"


def test_mathtext_rewrites_what_matplotlib_cannot_parse():
    from matplotlib.mathtext import MathTextParser

    parser = MathTextParser("path")
    for cell in (r"$\lVert \mathbf{w} \rVert \le 1$", r"$\sigma' \le \frac14$", r"$b \mathrel{+}= \eta\,y$",
                 r"$\big(1 - p\big)^K \ge 0$ et $\lvert z \rvert$", r"$n \bmod k$"):
        fixed = build_posters.mathtext(cell)
        for math in fixed.split("$")[1::2]:
            parser.parse(f"${math}$", dpi=72)
    assert build_posters.mathtext(r"$a \leftarrow b \le c$") == r"$a \leftarrow b \leq c$"
