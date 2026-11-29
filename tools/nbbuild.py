"""Small helpers to author workbook notebooks from Python (used by Claude).

    from nbbuild import md, code, setup_cell, badge, write_notebook
    cells = [md("# Titre\\n" + badge("chapitres/ch02_stats/03_notebook.ipynb")),
             setup_cell("exercise", chapter="2"),
             md("### Ex 2.1 ..."),
             code("answer = ...  # TODO"),
             code("wb.record('2.1', answer)", tags=["answer"])]
    write_notebook("chapitres/ch02_stats/03_notebook.ipynb", cells)

The setup cell comes from templates/notebook_setup_cell.py, so every notebook
uses exactly the same one. ``write_notebook`` adds, right after it, the provided
cells « 🎞️ Les animations de ce chapitre, à ton rythme » (``wb.anim.players``) to
the two notebooks of a chapter whose sheet shows an animation, and to a
mini-project solution notebook whose README shows one.
"""

from __future__ import annotations

from pathlib import Path

import nbformat
from nbformat.v4 import new_code_cell, new_markdown_cell, new_notebook

ROOT = Path(__file__).resolve().parents[1]
REPO = "cemah2/workbookIA"
BRANCH = "main"
SETUP_TEMPLATE = ROOT / "templates" / "notebook_setup_cell.py"

_MYLEARN_LINES = {
    "exercise": ('mylearn = wb.load_mylearn("learner", missing_ok=True, fallback="ref", '
                 'chapter="{chapter}")  # your own library'),
    "solution": 'mylearn = wb.load_mylearn("ref")  # reference implementation',
    "demo": None,
}


def md(text: str) -> nbformat.NotebookNode:
    return new_markdown_cell(text.strip("\n"))


def code(source: str, tags: list[str] | None = None) -> nbformat.NotebookNode:
    cell = new_code_cell(source.strip("\n"))
    if tags:
        cell.metadata["tags"] = list(tags)
    return cell


def setup_cell(kind: str = "exercise", chapter: str | None = None) -> nbformat.NotebookNode:
    """The standard setup cell; ``kind`` = exercise, solution or demo.

    Exercise notebooks need ``chapter`` (e.g. "18"): modules of earlier chapters
    that the learner does not have are taken from the reference, never those of
    this chapter (see ``wb.load_mylearn``).
    """
    lines = SETUP_TEMPLATE.read_text(encoding="utf-8").rstrip("\n").splitlines()
    lines = [line for line in lines if not line.startswith("# Exercise notebooks add")
             and not line.startswith("# Solutions notebooks add")]
    extra = _MYLEARN_LINES[kind]
    if kind == "exercise":
        if chapter is None:
            raise ValueError('setup_cell("exercise") needs the chapter, e.g. chapter="18"')
        extra = extra.format(chapter=chapter)
    if extra:
        lines.append(extra)
    return code("\n".join(lines), tags=["setup"])


def badge(notebook_path: str) -> str:
    """Markdown 'Open in Colab' badge for a notebook path relative to the repo root."""
    url = f"https://colab.research.google.com/github/{REPO}/blob/{BRANCH}/{notebook_path}"
    return f"[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)]({url})"


PLAYER_TITLE = "### 🎞️ Les animations de ce chapitre, à ton rythme"
PLAYER_MD = PLAYER_TITLE + """

Les animations de la fiche passent parfois vite : ici, chacune a son lecteur, pour la regarder à ton rythme.
▶ lance, ⏸ met en pause ; ⏮ et ⏭ reculent ou avancent d'une image, le curseur va droit à une image et « vitesse » ralentit jusqu'à ×0,25.
Sur GitHub (ou sans ipywidgets), une planche des images clés, numérotées, s'affiche à la place."""


def _player_target(path: Path) -> str | None:
    """What ``wb.anim.players`` receives for the notebook at ``path``: the chapter ID (``"21"``) for the two notebooks
    of a chapter, the folder for a mini-project solution notebook, None for any other notebook."""
    import json
    import re

    folder = path.parent
    if folder.parent.name == "chapitres" and path.name in ("03_notebook.ipynb", "05_solutions.ipynb"):
        for data_file in sorted((ROOT / "docs" / "syllabus" / "data").glob("*.json")):
            data = json.loads(data_file.read_text(encoding="utf-8"))
            if isinstance(data, dict) and data.get("dir") == folder.name:
                return str(data["id"])
        return None
    if folder.name == "solution" and folder.parent.parent.name == "projets" and re.match(r"mp\d+_", path.name):
        return folder.relative_to(ROOT).as_posix()
    return None


def player_cells(path: str | Path) -> list:
    """The provided cells « 🎞️ Les animations de ce chapitre, à ton rythme » (V10) for the notebook at ``path``: a
    Markdown cell and ``wb.anim.players(…)``; none when the sheet of its folder shows no animation."""
    path = Path(path)
    if not path.is_absolute():
        path = ROOT / path
    target = _player_target(path)
    if target is None:
        return []
    folder = path.parent                           # the rule of wb.anim.chapter_gifs: the GIFs the sheet shows
    sheet = next((folder / name for name in ("01_fiche.md", "README.md") if (folder / name).exists()), None)
    text = sheet.read_text(encoding="utf-8") if sheet else ""
    if not any(f"figures/{gif.name})" in text for gif in (folder / "figures").glob("anim_*.gif")):
        return []
    return [md(PLAYER_MD), code(f'# Provided: one player per animation of the sheet\nwb.anim.players("{target}")')]


def with_player_cells(path: str | Path, cells: list) -> list:
    """``cells`` with :func:`player_cells` right after the setup cell (unless they are already there)."""
    if any(cell.get("cell_type") == "markdown" and cell.source.startswith(PLAYER_TITLE) for cell in cells):
        return cells
    extra = player_cells(path)
    if not extra:
        return cells
    at = next((k for k, cell in enumerate(cells) if "setup" in cell.get("metadata", {}).get("tags", [])), None)
    if at is None:
        return cells
    return cells[:at + 1] + extra + cells[at + 1:]


def write_notebook(path: str | Path, cells: list) -> Path:
    path = Path(path)
    if not path.is_absolute():
        path = ROOT / path
    cells = with_player_cells(path, list(cells))
    nb = new_notebook(cells=cells)
    nb.metadata["kernelspec"] = {"display_name": "Python 3", "language": "python", "name": "python3"}
    nb.metadata["language_info"] = {"name": "python"}
    nb.metadata["colab"] = {"provenance": [], "toc_visible": True}
    nbformat.validate(nb)
    path.parent.mkdir(parents=True, exist_ok=True)
    nbformat.write(nb, path)
    return path
