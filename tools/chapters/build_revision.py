#!/usr/bin/env python
"""Write the cumulative revision notebook of a checkpoint (AMELIORATIONS §2.9, A0-23).

    python tools/chapters/build_revision.py 1          # checkpoints/partie_1/06_revision.ipynb + 06_revision_solutions.ipynb
    python tools/chapters/build_revision.py 1 --check  # validate the question bank only

The bank is ``tools/chapters/revision/cpN.json``: 20 short questions drawn from the flashcards and the quizzes of the
part (and of the parts before it, with a bias towards what the 🔁 of the next chapters recall). Each question has:

- ``id`` (``CP1.rev7``), ``chapter`` (``3``, ``0B``), ``section`` (a heading of the fiche: ``3.7``, ``101.5.3``),
  ``source`` (``flashcard:<start of the front>``, ``quiz:2.Q1`` or ``rappel:3.R1``: checked against the files);
- ``kind``: ``value`` (checked by ``wb.check`` through ``wb.nbtools.revision_check``; ``answer`` is a Python
  expression evaluated in the solutions notebook, ``decimals`` the rounding, ``mistakes`` the classic errors as
  {message: expression or value}) or ``self`` (a text answer: the learner compares with the solutions notebook and
  records « je savais / je ne savais pas » with ``wb.nbtools.revision_self``, logged in the journal).

The revision notebook never holds an answer: the values are hashes in ``src/wb/answers.json`` (harvested from the
solutions notebook by ``build_answers.py``) and the texts are in the solutions notebook. A ❌ or a « je ne savais
pas » points to the section of the fiche to reread. After a rebuild::

    python tools/run_all_notebooks.py checkpoints/partie_1/06_revision_solutions.ipynb --inplace
    python tools/build_answers.py checkpoints/partie_1/06_revision_solutions.ipynb
    python tools/run_all_notebooks.py checkpoints/partie_1/06_revision.ipynb        # « Run all » without answers
"""

from __future__ import annotations

import argparse
import csv
import io
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools"))

from build_index import slug  # noqa: E402
from nbbuild import badge, code, md, setup_cell, write_notebook  # noqa: E402
from start_chapter import find_chapter_dir  # noqa: E402

BANKS = Path(__file__).resolve().parent / "revision"


def chapter_rank(cid: str) -> tuple:
    """0A, 0B, then the chapters by number, then the bonus chapters (the list of the notebook's header)."""
    cid = str(cid)
    if cid.isdigit():
        return (1, int(cid), "")
    return (0, 0, cid) if cid.startswith("0") else (2, 0, cid)
N_QUESTIONS = 20
PART_ROMAN = {1: "I", 2: "II", 3: "III", 4: "IV", 5: "V", 6: "VI"}


class BankError(ValueError):
    pass


def load_bank(part: int) -> dict:
    path = BANKS / f"cp{part}.json"
    if not path.exists():
        raise BankError(f"pas de banque de questions pour le checkpoint {part} : {path.relative_to(ROOT)}")
    return json.loads(path.read_text(encoding="utf-8"))


def strip_html(text: str) -> str:
    return re.sub(r"<[^>]+>", "", text)


def fiche_heading(chapter_dir: Path, section: str) -> str | None:
    """The heading line « ## 3.7 · Mesurer la qualité … » (or ###) of a section, without its ⏩ marker.

    ``"2.3 > Mesurer la dispersion"`` names an unnumbered subsection: the first heading after §2.3 that starts with
    these words (« ### Mesurer la dispersion de données : variance, écart-type, ddof »)."""
    text = (chapter_dir / "01_fiche.md").read_text(encoding="utf-8")
    number, _, title = (part.strip() for part in section.partition(">"))
    m = re.search(rf"^#{{2,4}} {re.escape(number)} · (.+?)\s*$", text, re.M)
    if m and title:
        m = re.compile(rf"^#{{2,4}} {re.escape(title)}.*?\s*$", re.M).search(text, m.end())
    if not m:
        return None
    return re.sub(r"\s*⏩\s*$", "", m.group(0)).strip()


def source_exists(chapter_dir: Path, source: str) -> bool:
    kind, _, key = source.partition(":")
    if kind == "flashcard":
        rows = csv.reader(io.StringIO((chapter_dir / "flashcards.csv").read_text(encoding="utf-8-sig")),
                          delimiter=";")
        return any(row and row[0].strip().startswith(key) for row in rows)
    if kind in ("quiz", "rappel"):          # « 3.R1 » lives in chapter 3, whatever chapter the question revises
        owner = find_chapter_dir(key.split(".")[0], chapter_dir.parent)
        if owner is None:
            return False
        text = (owner / "02_exercices.md").read_text(encoding="utf-8")
        return re.search(rf"^### {re.escape(key)} ", text, re.M) is not None
    return False


def validate(bank: dict, root: Path = ROOT) -> list[str]:
    """The problems of a bank (empty when it is fine)."""
    problems = []
    questions = bank.get("questions", [])
    if len(questions) != N_QUESTIONS:
        problems.append(f"{len(questions)} questions au lieu de {N_QUESTIONS}")
    seen = set()
    part = bank.get("part")
    for q in questions:
        qid = q.get("id", "?")
        if not re.fullmatch(rf"CP{part}\.rev\d+", qid):
            problems.append(f"{qid} : l'id attendu est CP{part}.rev<k>")
        if qid in seen:
            problems.append(f"{qid} : id en double")
        seen.add(qid)
        chapter_dir = find_chapter_dir(str(q.get("chapter", "")), root / "chapitres")
        if chapter_dir is None:
            problems.append(f"{qid} : chapitre inconnu {q.get('chapter')!r}")
            continue
        if fiche_heading(chapter_dir, str(q.get("section", ""))) is None:
            problems.append(f"{qid} : section {q.get('section')} absente des titres de {chapter_dir.name}/01_fiche.md")
        if not source_exists(chapter_dir, str(q.get("source", ""))):
            problems.append(f"{qid} : source introuvable {q.get('source')!r} dans {chapter_dir.name}")
        if q.get("kind") == "value":
            if "answer" not in q or "decimals" not in q:
                problems.append(f"{qid} : une question value a answer (expression) et decimals")
            if not isinstance(q.get("mistakes", {}), dict):
                problems.append(f"{qid} : mistakes est un dictionnaire message -> valeur")
        elif q.get("kind") == "self":
            if not q.get("answer"):
                problems.append(f"{qid} : une question self a sa réponse (texte) pour le corrigé")
        else:
            problems.append(f"{qid} : kind vaut value ou self")
        for field in ("question",):
            if not q.get(field):
                problems.append(f"{qid} : champ {field} manquant")
        text = q.get("question", "")
        if q.get("kind") == "self" and len(text) > 400:
            problems.append(f"{qid} : question trop longue ({len(text)} caractères) pour une révision")
    return problems


def _fiche_link(chapter_dir: Path, heading: str) -> tuple[str, str]:
    """(relative path from checkpoints/partie_N/, anchor) of a heading of the fiche."""
    title = re.sub(r"^#{2,4} ", "", heading)
    return f"../../chapitres/{chapter_dir.name}/01_fiche.md", slug(title)


def _fiche_rel(chapter_dir: Path) -> str:
    return f"chapitres/{chapter_dir.name}/01_fiche.md"


def _section_label(heading: str, section: str = "") -> str:
    """« 3.7 · Mesurer la qualité … » ; an unnumbered subsection gets the number of its section in front."""
    label = re.sub(r"^#{2,4} ", "", heading)
    number = section.partition(">")[0].strip()
    return label if not number or label.startswith(number) else f"{number} · {label}"


def is_prelude(chapter: str) -> bool:
    """0A and 0B: their fiches number their sections 100.x and 101.x, a numbering the revision does not show (a
    beginner would look for a « chapter 101 ») ; they are named « 0A » / « 0B » with the title of the section."""
    return str(chapter).startswith("0")


def _prelude_title(label: str) -> str:
    """« 101.2.4 · Logarithmes … » -> « Logarithmes … »."""
    return re.sub(r"^10[01](?:\.\d+)+\s*·\s*", "", label).strip()


def revision_cells(bank: dict, root: Path = ROOT) -> tuple[list, list]:
    """(cells of the revision notebook, cells of its solutions notebook)."""
    part = bank["part"]
    roman = PART_ROMAN[part]
    folder = f"checkpoints/partie_{part}"
    values = [q for q in bank["questions"] if q["kind"] == "value"]
    selfs = [q for q in bank["questions"] if q["kind"] == "self"]
    chapters = sorted({q["chapter"] for q in bank["questions"]}, key=chapter_rank)
    intro = md(f"# {bank['title']}\n\n" + badge(f"{folder}/06_revision.ipynb") + f"""

**Quand** : une semaine après le dernier chapitre de la partie, **avant** la synthèse et l'examen blanc. **Durée** :
≈ {bank.get('minutes', 40)} min. **Règle** : fiches et solutions fermées ; tu réponds d'abord, tu vérifies ensuite.

{N_QUESTIONS} questions courtes tirées des flashcards et des quiz des chapitres {', '.join(chapters)} : ce qu'on oublie
vraiment au bout d'une semaine, et que les rappels 🔁 des chapitres suivants visent déjà.

- **{len(values)} questions chiffrées** : tu écris ta valeur, `revision_check` la vérifie comme `wb.check` (sans jamais
  l'afficher) ; un ❌ te donne la **section de la fiche** à relire.
- **{len(selfs)} questions à réponse rédigée** : réponds à voix haute ou sur papier, compare avec le corrigé
  (`06_revision_solutions.ipynb`, ouvert seulement à ce moment-là), puis note honnêtement `True` (je savais) ou
  `False` (je ne savais pas) : `revision_self` le journalise et t'indique quoi relire.

À la fin : relis les sections signalées, puis la synthèse (`05_synthese.md`). Une question ratée ici vaut mieux
qu'une question ratée à l'examen.""")
    setup = setup_cell("exercise", chapter=f"CP{part}")
    tools = code("import numpy as np\nfrom wb.nbtools import revision_check, revision_self")
    cells = [intro, setup, tools]
    solutions = [md(f"# {bank['title']} : corrigé\n\n" + badge(f"{folder}/06_revision_solutions.ipynb") + """

Les réponses chiffrées sont enregistrées par `wb.record` (cellules taguées `answer`, récoltées dans
`src/wb/answers.json` par `tools/build_answers.py`) ; les réponses rédigées sont ici en clair, à lire **après** avoir
répondu. Chaque question renvoie à la section de la fiche et à la carte ou au quiz dont elle vient."""),
                 setup_cell("solution"), code("import numpy as np")]
    for number, q in enumerate(bank["questions"], start=1):
        chapter_dir = find_chapter_dir(q["chapter"], root / "chapitres")
        heading = fiche_heading(chapter_dir, q["section"])
        link, anchor = _fiche_link(chapter_dir, heading)
        label = _section_label(heading, q["section"])
        if is_prelude(q["chapter"]):
            label = _prelude_title(label)
            pointer = f"[fiche {q['chapter']}, « {label} »]({link}#{anchor})"
            header = f"#### {q['id']} · {q['chapter']}, « {label} »"
        else:
            pointer = f"[fiche ch. {q['chapter']}, §{label}]({link}#{anchor})"
            header = f"#### {q['id']} · ch. {q['chapter']}, §{label if '>' in q['section'] else q['section']}"
        var = f"answer_{number}" if q["kind"] == "value" else f"knew_{number}"
        if q["kind"] == "value":
            decimals = q["decimals"]
            many = str(q["answer"]).lstrip().startswith("[")
            unit = ("liste de nombres entiers" if many else "nombre entier") if not decimals else ""
            rounding = (f" ({'une liste, ' if many else ''}{decimals} décimale{'s' if decimals > 1 else ''})"
                        if decimals else f" ({unit})")
            cells.append(md(f"{header}\n\n{q['question']}\n\n*Réponse chiffrée{rounding}. Si c'est faux : {pointer}.*"))
            cells.append(code(f"{var} = ...  # TODO : ta réponse (un nombre, ou une liste de nombres)"))
            cells.append(code(f'revision_check("{q["id"]}", {var}, fiche="{_fiche_rel(chapter_dir)}", '
                              f'section="{label}")'))
            mistakes = ",\n".join(f"        {json.dumps(message, ensure_ascii=False)}: {value}"
                                  for message, value in q.get("mistakes", {}).items())
            mistakes_arg = f",\n    mistakes={{\n{mistakes},\n    }}" if mistakes else ""
            solutions.append(md(f"{header} — {q['question']}\n\n*Source : {q['source'].replace(':', ' : ', 1)} · "
                                f"{pointer}*"))
            solutions.append(code(f'wb.record(\n    "{q["id"]}",\n    {q["answer"]},\n    decimals={decimals}'
                                  f'{mistakes_arg},\n)', tags=["answer"]))
        else:
            cells.append(md(f"{header}\n\n{q['question']}\n\n*Réponse rédigée : dis-la, compare avec le corrigé, "
                            f"puis note `True` ou `False`. Si tu ne savais pas : {pointer}.*"))
            cells.append(code(f"{var} = ...  # TODO : True (je savais) ou False (je ne savais pas), après le corrigé"))
            cells.append(code(f'revision_self("{q["id"]}", {var}, fiche="{_fiche_rel(chapter_dir)}", '
                              f'section="{label}");'))
            solutions.append(md(f"{header} — {q['question']}\n\n**Réponse.** {q['answer']}\n\n"
                                f"*Source : {q['source'].replace(':', ' : ', 1)} · {pointer}*"))
    cells.append(md(f"""## Bilan

Compte tes ❌ et tes `False`, et relis les sections qu'ils désignent **avant** la synthèse ; une section signalée deux
fois mérite aussi de refaire un exercice ★ du chapitre. Puis : `05_synthese.md`, l'examen blanc
(`01_examen_sujet.md`) un autre jour, en conditions réelles.

Ton journal (`mon_travail/suivi/checks.jsonl`) garde la trace de cette révision : `python tools/progress.py` en fait
le bilan, une ligne « Révision CP{part} » (questions faites, questions sues, sections à relire), dans la console et
dans `mon_travail/README.md`."""))
    return cells, solutions


def build(part: int, root: Path = ROOT, out=print) -> int:
    bank = load_bank(part)
    problems = validate(bank, root)
    if problems:
        for problem in problems:
            out(f"❌ {problem}")
        return 1
    folder = root / "checkpoints" / f"partie_{part}"
    cells, solutions = revision_cells(bank, root)
    write_notebook(folder / "06_revision.ipynb", cells)
    write_notebook(folder / "06_revision_solutions.ipynb", solutions)
    out(f"✅ {folder.relative_to(root)}/06_revision.ipynb et 06_revision_solutions.ipynb écrits "
        f"({len(bank['questions'])} questions)")
    return 0


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("part", type=int, help="checkpoint number (1 to 6)")
    parser.add_argument("--check", action="store_true", help="validate the question bank only")
    args = parser.parse_args(argv)
    try:
        if args.check:
            problems = validate(load_bank(args.part))
            for problem in problems:
                print(f"❌ {problem}")
            print("✅ banque valide" if not problems else f"{len(problems)} problème(s)")
            return 1 if problems else 0
        return build(args.part)
    except BankError as exc:
        print(f"❌ {exc}")
        return 2


if __name__ == "__main__":
    sys.exit(main())
