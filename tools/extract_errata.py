#!/usr/bin/env python
"""Extract the « Le livre, corrigé » boxes of the chapter sheets as rows of ``annexes/errata_livre.md``.

The sheets are never modified: the tool reads them and prints (or writes) the Markdown of the annexe, one table
per chapter (page · le livre dit · il faut lire · fiche). The pedagogical pass of session 80 (AMÉLIORATIONS §2.6)
moves the book out of the sheets: the boxes that correct a page, a caption, a number or a reference stay here as
« coquilles », the boxes that correct an idea become « ⚠️ Piège classique » in the sheet, without « le livre ».

    python tools/extract_errata.py            # the whole annexe on stdout
    python tools/extract_errata.py 9 27       # the rows of chapters 9 and 27 only (to paste while converting them)
    python tools/extract_errata.py --write    # write annexes/errata_livre.md from the sheets (refuses to overwrite:
                                              # once the waves edit the annexe by hand, --force would lose their work)

The split between « le livre dit » and « il faut lire » is a heuristic: when the box starts with « Le livre … »,
its first sentence is what the book says and the rest the correction; otherwise the subject of the box names what
the book says and the whole text is the correction. A wave that converts a chapter rereads its rows.
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))

import syllabus  # noqa: E402

OUTPUT = ROOT / "annexes" / "errata_livre.md"
BOX = re.compile(r"^> ⚠️ \*\*Le livre, corrigé — (?P<subject>.+?)\*\* — (?P<text>.+)$")
HEADING = re.compile(r"^#{2,4} (.+?)\s*⏩?\s*$")
PAGE = re.compile(r"\bp\. ?(\d[\d,\s–\-]*\d|\d)\b")
SECTION = re.compile(r"§\s?(\d+(?:\.\d+)+)")
FIGURE = re.compile(r"\b[Ff]ig(?:ure)?\.? ?(\d+\.\d+)")
ABBREVIATIONS = {"p", "pp", "coll", "fig", "cf", "vol", "ch", "éd", "al", "etc", "n°", "no", "env", "ex", "éq",
                 "chap", "sect", "tab", "op", "resp", "i.e", "e.g", "M", "Mme", "St"}


def split_sentence(text: str) -> tuple[str, str]:
    """(first sentence, rest) of a text, ignoring the full stops of abbreviations and initials."""
    for m in re.finditer(r"\. (?=[A-ZÀ-ÜŒ«(\$])", text):
        before = text[:m.start()]
        word = re.search(r"(\S+)$", before)
        token = word.group(1) if word else ""
        token = token.strip("()[]*«»")
        if token in ABBREVIATIONS or re.fullmatch(r"[A-ZÀ-Ü]", token) or re.fullmatch(r"[A-ZÀ-Ü]\.[A-ZÀ-Ü]?", token):
            continue
        return text[:m.end() - 1].strip(), text[m.end():].strip()
    return text.strip(), ""


def split_box(subject: str, text: str) -> tuple[str, str]:
    """(le livre dit, il faut lire) of a box."""
    if re.match(r"(?:Le livre|Dans le livre|Le texte|La figure|La légende|L'exemple)\b", text):
        said, rest = split_sentence(text)
        if rest:
            return said, rest
    return f"*{subject}*", text


def page_of(text: str, subject: str) -> str:
    """The page(s), section or figure that the box names, or « — »."""
    for source in (text, subject):
        m = PAGE.search(source)
        if m:
            return "p. " + re.sub(r"\s+", " ", m.group(1)).replace("-", "–")
    for source in (text, subject):
        m = FIGURE.search(source)
        if m:
            return f"fig. {m.group(1)}"
        m = SECTION.search(source)
        if m:
            return f"§{m.group(1)}"
    return "—"


def md_cell(text: str) -> str:
    return text.replace("|", "\\|").strip()


def boxes_of(ch: dict, root: Path = ROOT) -> list[dict]:
    """The « Le livre, corrigé » boxes of a chapter sheet, with the section of the sheet that holds each one."""
    path = root / "chapitres" / ch["dir"] / "01_fiche.md"
    if not path.exists():
        return []
    rows, section, fence = [], "", False
    for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if line.lstrip().startswith("```"):
            fence = not fence
            continue
        if fence:
            continue
        h = HEADING.match(line)
        if h:
            section = h.group(1).strip()
            continue
        m = BOX.match(line)
        if m:
            said, correction = split_box(m.group("subject"), m.group("text"))
            rows.append({"line": number, "subject": m.group("subject"), "page": page_of(m.group("text"),
                         m.group("subject")), "said": said, "correction": correction, "section": section})
    return rows


def chapter_rows(ch: dict, root: Path = ROOT) -> list[str]:
    lines = ["| Page | Le livre dit | Il faut lire | Fiche |", "|---|---|---|---|"]
    for row in boxes_of(ch, root):
        where = f"ch. {ch['id']}" + (f", « {md_cell(row['section'])} »" if row["section"] else "")
        lines.append(f"| {row['page']} | {md_cell(row['said'])} | {md_cell(row['correction'])} | {where} |")
    return lines


def book_chapters(chapters: dict) -> list[dict]:
    return [ch for cid, ch in chapters.items() if not syllabus.is_cp(cid) and (ch.get("book") or {}).get("chapter")]


def build(chapters: dict, root: Path = ROOT) -> str:
    chs = book_chapters(chapters)
    total = sum(len(boxes_of(ch, root)) for ch in chs)
    lines = [
        "# Errata du livre",
        "",
        "*Les coquilles et les corrections du livre de référence (A. Glassner, *Deep Learning: From Basics to "
        "Practice*, 2018), chapitre par chapitre : la page (ou la section, la figure), ce que dit le livre, ce "
        "qu'il faut lire, et la section de la fiche du workbook qui en parle. Le workbook s'étudie sans le livre : "
        "cette annexe ne sert qu'à qui le lit en parallèle. Les fiches n'en parlent plus que dans leur annexe "
        "repliée « 📖 Si tu lis Glassner », qui renvoie ici (BIBLE §12, session 80).*",
        "",
        f"**État** : {total} corrections, relevées dans les encadrés « Le livre, corrigé » des fiches par "
        "`python tools/extract_errata.py` (session 80). Une vraie erreur de raisonnement (le signe du delta, "
        "« plus de données soigne l'underfitting », la loss idéale d'un GAN) reste aussi dans le corps de sa fiche, "
        "sous la forme « ⚠️ **Piège classique — …** » et sans citer le livre ; une coquille pure (pagination, "
        "légende, numéro de figure, référence, date) ne vit plus qu'ici. Le partage se fait vague après vague "
        "(`docs/AMELIORATIONS.md` §2.6) ; en attendant, les tables reprennent les encadrés tels quels.",
        "",
        "## Sommaire",
        "",
    ]
    for ch in chs:
        n = len(boxes_of(ch, root))
        lines.append(f"- [Chapitre {ch['id']} — {ch['title']}](#ch{ch['id'].lower()}) ({n})")
    lines.append("")
    for ch in chs:
        book = ch["book"]
        lines += [f'<a id="ch{ch["id"].lower()}"></a>', "",
                  f"## Chapitre {ch['id']} — {ch['title']} (vol. {book['volume']}, ch. {book['chapter']}"
                  + (f", p. {book['pages']}" if book.get("pages") else "") + ")", ""]
        rows = chapter_rows(ch, root)
        if len(rows) == 2:
            lines += ["Aucune coquille relevée pour l'instant.", ""]
        else:
            lines += rows + [""]
    return "\n".join(lines).rstrip() + "\n"


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("chapters", nargs="*", help="chapter ids whose rows to print (default: the whole annexe)")
    parser.add_argument("--write", action="store_true", help=f"write {OUTPUT.relative_to(ROOT)} (if it does not exist)")
    parser.add_argument("--force", action="store_true", help="overwrite the annexe (the rows added by hand are lost)")
    args = parser.parse_args(argv)
    chapters = syllabus.load()
    if args.chapters:
        for cid in args.chapters:
            if cid not in chapters:
                print(f"❌ chapitre inconnu : {cid}")
                return 1
            print(f"### Chapitre {cid}")
            print("\n".join(chapter_rows(chapters[cid])))
            print()
        return 0
    text = build(chapters)
    if args.write:
        if OUTPUT.exists() and not args.force:
            print(f"❌ {OUTPUT.relative_to(ROOT)} existe déjà (tenu à la main depuis la session 80) : "
                  f"--force pour l'écraser, ou donne les chapitres à extraire.")
            return 1
        OUTPUT.write_text(text, encoding="utf-8")
        print(f"✅ {OUTPUT.relative_to(ROOT)} écrit.")
    else:
        sys.stdout.write(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
