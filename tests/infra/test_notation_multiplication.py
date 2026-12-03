"""The formulas of the learner's texts: explicit multiplication and GitHub-safe forms (BIBLE §6).

``tools/fix_mult_notation.py`` holds the rule and its exceptions; a text it would still change breaks the rule:

- a ``\\,`` between two operands (``w\\,x``): write ``w \\cdot x`` (``3 \\times 4`` between two numbers, and the
  juxtaposition ``\\mathbf{X}\\mathbf{W}`` for a matrix product);
- a backslash followed by a punctuation sign (``\\,``, ``\\|``, ``\\{``, ``\\\\``, ``\\;``, ``\\!``, ``\\#``), that
  GitHub eats before MathJax sees the formula: ``3\\ 800``, ``\\Vert``, ``\\lbrace``, ``\\cr``, ``\\thinspace``…;
- a ``*`` (``\\ast``) or an index ``_`` after a closing brace or parenthesis (``\\mathbf x_i``, ``)_ {jk}``), that
  GitHub reads as emphasis; a space just inside the dollars; a formula inside ``*italics*``; a ``$`` for dollars.
"""

import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools"))

from fix_mult_notation import fix_markdown  # noqa: E402

MARKDOWN = sorted(
    {p for pattern in ("chapitres/*/0[1-6]_*.md", "checkpoints/*/*.md", "annexes/*.md", "annexes/*/*.md",
                       "projets/*/*.md", "projets/*/*/*.md", "00_setup/*.md", "docs/METHODE.md", "data/cards/*.md")
     for p in ROOT.glob(pattern)}
)
NOTEBOOKS = sorted(
    {p for pattern in ("chapitres/*/*.ipynb", "checkpoints/*/*.ipynb", "projets/*/*.ipynb", "projets/*/*/*.ipynb",
                       "00_setup/*.ipynb")
     for p in ROOT.glob(pattern)}
)


def _diff(before: str, after: str) -> str:
    lines = [(a, b) for a, b in zip(before.splitlines(), after.splitlines()) if a != b]
    return "\n".join(f"  - {a.strip()[:150]}\n  + {b.strip()[:150]}" for a, b in lines[:3])


def _group(paths):
    groups = {}
    for p in paths:
        groups.setdefault(p.relative_to(ROOT).parts[0], []).append(p)
    return groups


@pytest.mark.parametrize("folder", sorted(_group(MARKDOWN)))
def test_markdown_formulas(folder):
    bad = []
    for path in _group(MARKDOWN)[folder]:
        text = path.read_text(encoding="utf-8")
        fixed, _ = fix_markdown(text, path.name)
        if fixed != text:
            bad.append(f"{path.relative_to(ROOT)}\n{_diff(text, fixed)}")
    assert not bad, (f"expected explicit products and GitHub-safe formulas (run tools/fix_mult_notation.py): "
                     f"{len(bad)} file(s)\n" + "\n".join(bad[:5]))


@pytest.mark.parametrize("folder", sorted(_group(NOTEBOOKS)))
def test_notebook_markdown_cells(folder):
    bad = []
    for path in _group(NOTEBOOKS)[folder]:
        nb = json.loads(path.read_text(encoding="utf-8"))
        for index, cell in enumerate(nb.get("cells", [])):
            if cell.get("cell_type") != "markdown":
                continue
            text = "".join(cell["source"]) if isinstance(cell["source"], list) else cell["source"]
            fixed, _ = fix_markdown(text, path.name)
            if fixed != text:
                bad.append(f"{path.relative_to(ROOT)} (cell {index})\n{_diff(text, fixed)}")
    assert not bad, (f"expected explicit products and GitHub-safe formulas in the Markdown cells (run "
                     f"tools/fix_mult_notation.py on the builder, then rebuild): {len(bad)} cell(s)\n"
                     + "\n".join(bad[:5]))


def test_no_matrix_in_an_inline_formula():
    """GitHub does not render an inline formula with ``&`` (a matrix): it goes on its own line, in ``$$…$$``.

    In a table cell, where a formula cannot stand on its own line, write the rows: « la matrice de lignes (1, 2) et
    (3, 4) ».
    """
    bad = []
    texts = [(p, p.read_text(encoding="utf-8")) for p in MARKDOWN + sorted(ROOT.glob("*/*/flashcards*.csv"))]
    for path in NOTEBOOKS:
        nb = json.loads(path.read_text(encoding="utf-8"))
        texts += [(path, "".join(c["source"])) for c in nb.get("cells", []) if c.get("cell_type") == "markdown"]
    for path, text in texts:
        _, report = fix_markdown(text, path.name)
        bad += [f"{path.relative_to(ROOT)}: …{context}…" for _, context, reason in report.ambiguous
                if reason.startswith("& in an inline formula")]
    assert not bad, (f"expected no matrix (&) in an inline formula: put it on its own line in $$…$$, "
                     f"{len(bad)} found\n" + "\n".join(bad[:8]))
