#!/usr/bin/env python
"""Merge every chapter's flashcards.csv into one Anki deck, with one sub-deck per part and per chapter.

    python tools/export_flashcards.py                   # -> exports/dlwb_anki.csv (every chapter)
    python tools/export_flashcards.py --chapter 3       # one chapter -> exports/dlwb_anki_ch03_probabilites.csv
    python tools/export_flashcards.py --apkg            # -> exports/dlwb_anki.apkg (needs genanki, see below)
    python tools/export_flashcards.py --tag entretien   # the cards tagged dlwb::entretien (the oral, all chapters)
    python tools/export_flashcards.py --due             # the « Rappels » deck: the key cards of the chapters to
                                                        #    recall now (read from mon_travail/suivi/checks.jsonl)
    python tools/export_flashcards.py --due 9           # the same, « I just finished chapter 9 »
    python tools/export_flashcards.py --checkpoint 1    # the synthesis deck of part I (before its checkpoint)
    python tools/export_flashcards.py -o deck.csv
    python tools/export_flashcards.py --check           # only validate the files

Input format (BIBLE §12): ``;`` separator, columns ``front;back;tags``, HTML allowed, maths in ``\\( ... \\)``,
tags like ``dlwb::ch18::backprop``. Conventions of the session 80 (AMELIORATIONS §2.8):

- a **picture card** references an image of the chapter: ``<img src="figures/anki_graphe.png">`` (path relative
  to the chapter folder); the export copies the file into ``exports/media/`` under a flat, unique name
  (``ch18_backprop__anki_graphe.png``) and rewrites the reference, since Anki keeps all media in one folder:
  copy ``exports/media/*`` into the ``collection.media`` folder of your profile, or import the ``.apkg``, which
  carries the images;
- a back of more than ``BACK_MAX`` characters (tags stripped) is reported by ``--check`` (one line per chapter);
- the tag ``dlwb::entretien`` marks a card that prepares an interview question (``--tag entretien``);
- the tag ``dlwb::cle`` marks the **key cards** of a chapter, used by ``--due`` and ``--checkpoint``; without it,
  the first ``KEY_CARDS`` cards of the file are the key cards;
- ``--check`` accepts ``MIN_CARDS`` to ``MAX_CARDS`` cards per chapter (a warning outside); a chapter passed in
  ``strict_chapters`` (the fiches converted by the improvement waves) must have ``MIN_CARDS`` to
  ``MAX_CARDS_STRICT``.

Output (CSV): the same three columns, then the deck of the card in a fourth column, e.g.
``Deep Learning Workbook::Partie IV::Ch. 18 Rétropropagation``; a chapter export goes to the same sub-deck as the
whole deck, so both can be imported one after the other. Each card also gets the tag of its part and chapter
(``dlwb::partie_IV::ch18``). The file starts with Anki header lines (separator, html, tags column, deck column),
so that Anki (File > Import) sets everything up by itself; choose the note type « Basique » (« Basic » in
English) in the import window. Procedure: ``annexes/anki.md``.

``--due``: Anki spaces the reviews, but it does not choose *what* to recall when a chapter ends. The « Rappels »
deck gathers the key cards of the chapters N−1, N−3 and N−7 (N = the chapter just finished: given, or the most
advanced chapter with a ✅ in ``mon_travail/suivi/checks.jsonl``, the journal written by ``wb.check``; without
journal and without N, every chapter), in the sub-deck ``Deep Learning Workbook::Rappels::après ch. N`` with the
tag ``dlwb::rappel::chN``. A chapter is « done » when the journal holds at least one ✅ for it; chapters that are
not done are left out.

``--checkpoint N``: the synthesis deck of part N: the cards of ``checkpoints/partie_N/flashcards_synthese.csv``
(or ``flashcards.csv``) when the file exists, plus the key cards of every chapter of the part, in the sub-deck
``Deep Learning Workbook::Partie N::Synthèse``.

``--apkg`` writes an Anki package with genanki (``pip install genanki``, or the ``anki`` extra of pyproject.toml);
genanki is not a requirement of the workbook, and the command stops with a message when it is missing.
"""

from __future__ import annotations

import argparse
import csv
import functools
import hashlib
import io
import json
import re
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT = ROOT / "exports" / "dlwb_anki.csv"
MEDIA_DIR = "media"                       # exports/media/: the images of the picture cards, flat names
DECK = "Deep Learning Workbook"
GLOBS = ("chapitres/*/flashcards.csv", "checkpoints/*/flashcards.csv")
SYNTHESIS_FILES = ("flashcards_synthese.csv", "flashcards.csv")      # of a checkpoint folder
HEADER = "#separator:semicolon\n#html:true\n#tags column:3\n#deck column:4\n"
JOURNAL = Path("mon_travail") / "suivi" / "checks.jsonl"              # written by wb.check for the learner
BACK_MAX = 220                            # characters of a back, HTML tags stripped (a card is recalled, not read)
MIN_CARDS, MAX_CARDS, MAX_CARDS_STRICT = 15, 30, 20
KEY_CARDS = 5                             # key cards of a chapter without the tag dlwb::cle
RECALL_OFFSETS = (1, 3, 7)                # --due after chapter N: the key cards of N−1, N−3, N−7
KEY_TAG, INTERVIEW_TAG = "dlwb::cle", "dlwb::entretien"
IMG = re.compile(r"""<img\s+[^>]*?src\s*=\s*["']([^"']+)["']""", re.I)
# genanki: fixed ids, so that importing a new package updates the cards already in the collection
MODEL_ID = 1_790_790_079
MODEL_NAME = "Deep Learning Workbook (recto/verso)"


def strip_html(text: str) -> str:
    return re.sub(r"<[^>]+>", "", text)


def read_cards(path: Path, root: Path = ROOT) -> tuple[list[list[str]], list[str]]:
    """Return (cards, problems) for one flashcards.csv."""
    rel = path.relative_to(root) if path.is_relative_to(root) else path
    text = path.read_text(encoding="utf-8-sig")
    rows = list(csv.reader(io.StringIO(text), delimiter=";"))
    cards, problems = [], []

    for number, row in enumerate(rows, start=1):
        if not row or all(not cell.strip() for cell in row):
            continue
        if number == 1 and [c.strip().lower() for c in row[:3]] == ["front", "back", "tags"]:
            continue  # header line
        if row[0].startswith("#"):
            continue  # Anki directive or comment
        if len(row) != 3:
            problems.append(f"{rel}:{number} : {len(row)} colonne(s) au lieu de 3 (front;back;tags)")
            continue
        if any(cell != cell.strip() for cell in row[:2]):
            # « (−800 ;" −803) … " » : a ; meant inside the front became the separator, the quote opened the back;
            # the card keeps three columns, cut in the wrong place (V2, ch. 4). A field holding a ; is quoted whole.
            problems.append(f"{rel}:{number} : un recto ou un verso commence ou finit par une espace : un ; prévu "
                            "dans le texte a-t-il coupé la carte ? Entoure tout le champ de guillemets")
        front, back, tags = (cell.strip() for cell in row)
        if not front or not back:
            problems.append(f"{rel}:{number} : recto ou verso vide")
            continue
        if not all(tag.startswith("dlwb::") for tag in tags.split()):
            problems.append(f"{rel}:{number} : tags attendus sous la forme dlwb::chXX::concept")
        for src in IMG.findall(front) + IMG.findall(back):
            if src.startswith(("http://", "https://")):
                problems.append(f"{rel}:{number} : image distante {src} ; une carte image référence un PNG du "
                                "chapitre (figures/anki_<sujet>.png)")
            elif not (path.parent / src).exists():
                problems.append(f"{rel}:{number} : image introuvable {src} (chemin relatif au dossier du chapitre)")
        cards.append([front, back, tags])
    return cards, problems


def long_backs(cards: list[list[str]]) -> list[str]:
    """The fronts of the cards whose back exceeds BACK_MAX characters (HTML stripped)."""
    return [front for front, back, _tags in cards if len(strip_html(back)) > BACK_MAX]


def key_cards(cards: list[list[str]]) -> list[list[str]]:
    """The key cards of a chapter: those tagged ``dlwb::cle``, else the first KEY_CARDS."""
    tagged = [card for card in cards if KEY_TAG in card[2].split()]
    return tagged or cards[:KEY_CARDS]


def chapter_folder(chapter: str, root: Path = ROOT) -> Path | None:
    """The folder of a chapter (18, 0A, B3) or of a checkpoint (CP1) that has a flashcards.csv, or None."""
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from start_chapter import canonical_id, checkpoint_number, find_chapter_dir

    chapter_id = canonical_id(chapter)
    part = checkpoint_number(chapter_id)
    folder = (root / "checkpoints" / f"partie_{part}" if part is not None
              else find_chapter_dir(chapter_id, root / "chapitres"))
    return folder if folder is not None and (folder / "flashcards.csv").exists() else None


def chapter_of(folder: Path) -> str | None:
    """Id of the chapter of a folder: ch18_backprop -> 18, ch00a_python -> 0A, b3_transformers -> B3, partie_2 -> CP2."""
    name = folder.name
    m = re.fullmatch(r"ch(\d+)([ab]?)(?:_.*)?", name)
    if m:
        return f"{int(m.group(1))}{m.group(2).upper()}"
    m = re.fullmatch(r"(b\d+)(?:_.*)?", name)
    if m:
        return m.group(1).upper()
    m = re.fullmatch(r"partie_(\d)", name)
    return f"CP{m.group(1)}" if m else None


def _syllabus():
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import syllabus

    return syllabus


@functools.cache
def _chapters() -> dict:
    return _syllabus().load()


def chapter_order() -> list[str]:
    """The chapters in study order, without the checkpoints and the final project."""
    syllabus = _syllabus()
    return [cid for cid in syllabus.ORDER if not syllabus.is_cp(cid) and cid != "PF"]


def _bonus_label(cid: str) -> str:
    """« B3 » stays « B3 » (published decks keep their names); « B10 » becomes « B·10 », which Anki sorts after « B9 »
    (the middle dot comes after the digits), so the bonus decks stay in study order."""
    return f"B·{cid[1:]}" if cid.startswith("B") and len(cid) > 2 else cid


def deck_of(folder: Path) -> str:
    """The sub-deck of a chapter: ``Deep Learning Workbook::Partie IV::Ch. 18 Rétropropagation``.

    Numbers have two digits (« Ch. 07 ») because Anki sorts decks by name; the parts sort by themselves (0, I, II,
    III, IV, V, VI, VII). A folder unknown to the syllabus keeps its own name, under the deck itself.
    """
    syllabus = _syllabus()
    cid = chapter_of(folder)
    chapters = _chapters()
    if cid is None or cid not in chapters:
        return f"{DECK}::{folder.name}"
    title = chapters[cid]["title"].replace("::", ":")
    if syllabus.is_cp(cid):
        label = f"Checkpoint {cid[2:]} {title}"
    else:
        label = f"Ch. {cid.zfill(2) if cid.isdigit() else _bonus_label(cid)} {title}"
    return f"{DECK}::Partie {syllabus.part_of(cid)}::{label}"


def part_tag(folder: Path) -> str | None:
    """The hierarchical tag of a chapter's cards: ``dlwb::partie_IV::ch18`` (``dlwb::partie_I::cp1``)."""
    syllabus = _syllabus()
    cid = chapter_of(folder)
    if cid is None or cid not in syllabus.ORDER:
        return None
    return f"dlwb::partie_{syllabus.part_of(cid)}::{folder.name.split('_')[0] if not syllabus.is_cp(cid) else cid.lower()}"


def media_name(folder: Path, src: str) -> str:
    """The flat name of an image in exports/media/: ``ch18_backprop__anki_graphe.png``."""
    return f"{folder.name}__{Path(src).name}"


def relocate_images(text: str, folder: Path, media: dict[str, Path]) -> str:
    """Rewrite the ``<img src>`` of a field to its flat media name; remember the file to copy."""
    def swap(match):
        src = match.group(1)
        name = media_name(folder, src)
        media[name] = folder / src
        return match.group(0).replace(src, name)
    return IMG.sub(swap, text)


def collect(files: list[Path], root: Path = ROOT, out=print, *, only_key: bool = False, tag: str | None = None,
            deck: str | None = None, extra_tag: str | None = None, strict_chapters: set[str] | None = None,
            media: dict[str, Path] | None = None) -> tuple[list[list[str]], list[str]]:
    """Cards of the files as ``[front, back, tags, deck]``, and the problems found (printed with the duplicates).

    ``only_key``: the key cards of each file; ``tag``: only the cards with this tag (``entretien`` or
    ``dlwb::entretien``); ``deck``: one sub-deck for all the cards instead of the chapter's; ``extra_tag``: added
    to every card; ``media``: filled with {flat name: source path} of the images of the picture cards.
    """
    all_cards, problems, seen, duplicates, warnings = [], [], {}, [], []
    wanted = None if tag is None else (tag if tag.startswith("dlwb::") else f"dlwb::{tag}")
    strict = strict_chapters or set()
    for path in files:
        cards, issues = read_cards(path, root)
        problems += issues
        cid = chapter_of(path.parent)
        rel = path.relative_to(root) if path.is_relative_to(root) else path
        n = len(cards)
        if cid in strict and not MIN_CARDS <= n <= MAX_CARDS_STRICT:
            problems.append(f"{rel} : {n} cartes ; une fiche convertie en a entre {MIN_CARDS} et {MAX_CARDS_STRICT}")
        elif cid is not None and not MIN_CARDS <= n <= MAX_CARDS:
            warnings.append(f"{rel} : {n} cartes (attendu : {MIN_CARDS} à {MAX_CARDS})")
        too_long = long_backs(cards)
        if too_long:
            message = (f"{rel} : {len(too_long)} verso(s) de plus de {BACK_MAX} caractères "
                       f"(une idée par carte ; par exemple « {strip_html(too_long[0])[:50]}… »)")
            (problems if cid in strict else warnings).append(message)
        if only_key:
            cards = key_cards(cards)
        if wanted is not None:
            cards = [card for card in cards if wanted in card[2].split()]
        card_deck, part = deck or deck_of(path.parent), part_tag(path.parent)
        for front, back, tags in cards:
            key = front.lower()
            if key in seen:
                duplicates.append(f"« {strip_html(front)[:60]} » ({seen[key]} et {path.parent.name})")
            else:
                seen[key] = path.parent.name
            for more in (part, extra_tag):
                if more and more not in tags.split():
                    tags = f"{tags} {more}".strip()
            if media is not None:
                front = relocate_images(front, path.parent, media)
                back = relocate_images(back, path.parent, media)
            all_cards.append([front, back, tags, card_deck])
    for problem in problems:
        out("⚠️ " + problem)
    for warning in warnings:
        out("ℹ️ " + warning)
    for dup in duplicates:
        out("ℹ️ recto en double : " + dup)
    return all_cards, problems


def escape_text(field: str) -> str:
    """A field ready for Anki's HTML: a « < » or a « & » of the text (« \\( 0 < x \\) », « a & b ») becomes
    ``&lt;`` or ``&amp;``, as the Anki manual asks; the tags (``<code>``, ``</b>``, ``<br>``) and entities stay."""
    field = re.sub(r"&(?!(?:[A-Za-z]+|#\d+|#x[0-9A-Fa-f]+);)", "&amp;", field)
    return re.sub(r"<(?![A-Za-z/!])", "&lt;", field)


def write_csv(cards: list[list[str]], output: Path) -> None:
    cards = [[escape_text(front), escape_text(back), tags, deck] for front, back, tags, deck in cards]
    buffer = io.StringIO()
    buffer.write(HEADER)
    writer = csv.writer(buffer, delimiter=";", quoting=csv.QUOTE_MINIMAL, lineterminator="\n")
    writer.writerows(cards)
    output.write_text(buffer.getvalue(), encoding="utf-8")


def copy_media(media: dict[str, Path], output: Path) -> Path | None:
    """Copy the images of the picture cards next to the deck, in ``<output dir>/media/``; None without images."""
    if not media:
        return None
    folder = output.parent / MEDIA_DIR
    folder.mkdir(parents=True, exist_ok=True)
    for name, source in sorted(media.items()):
        shutil.copyfile(source, folder / name)
    return folder


def _stable_id(text: str, base: int = 1_600_000_000) -> int:
    """A deck id that does not change from one export to the next (genanki needs an int)."""
    return base + int(hashlib.sha1(text.encode("utf-8")).hexdigest()[:8], 16) % 400_000_000


def write_apkg(cards: list[list[str]], output: Path, genanki, media: dict[str, Path] | None = None) -> None:
    """An Anki package: one deck per chapter, a two-field note type, a GUID per (deck, front) for updates.

    The images of the picture cards travel inside the package (``media_files``), under their flat names.
    """
    model = genanki.Model(
        MODEL_ID, MODEL_NAME,
        fields=[{"name": "Recto"}, {"name": "Verso"}],
        templates=[{"name": "Carte 1", "qfmt": "{{Recto}}",
                    "afmt": "{{FrontSide}}<hr id=answer>{{Verso}}"}],
        css=".card { font-family: arial; font-size: 20px; text-align: center; color: black; background-color: white; }",
    )
    decks: dict[str, object] = {}
    for front, back, tags, deck in cards:
        if deck not in decks:
            decks[deck] = genanki.Deck(_stable_id(deck), deck)
        chapter = tags.split()[0].split("::")[1] if tags.count("::") >= 1 else deck    # « ch18 » of dlwb::ch18::…
        note = genanki.Note(model=model, fields=[escape_text(front), escape_text(back)], tags=tags.split(),
                            guid=genanki.guid_for(chapter, front))      # the GUID of the text as written
        decks[deck].add_note(note)
    package = genanki.Package(list(decks.values()))
    if media:   # genanki names a media file by its basename: stage copies under the flat names
        staging = output.parent / MEDIA_DIR
        copy_media(media, output)
        package.media_files = [str(staging / name) for name in sorted(media)]
    package.write_to_file(str(output))


def load_genanki():
    """genanki, or None when it is not installed."""
    try:
        import genanki
    except ImportError:
        return None
    return genanki


# ------------------------------------------------------------------------------------------ --due / --checkpoint
def chapters_done(root: Path = ROOT) -> list[str] | None:
    """The chapters with at least one ✅ in the learner's journal, in study order; None without a journal."""
    journal = root / JOURNAL
    if not journal.exists():
        return None
    done = set()
    for line in journal.read_text(encoding="utf-8").splitlines():
        try:
            entry = json.loads(line)
        except ValueError:
            continue
        if entry.get("status") == "correct" and entry.get("chapter"):
            done.add(str(entry["chapter"]))
    order = chapter_order()
    return [cid for cid in order if cid in done]


def recall_chapters(current: str, done: list[str] | None = None) -> list[str]:
    """The chapters to recall after ``current``: N−1, N−3, N−7 in study order (only those done, when known)."""
    order = chapter_order()
    if current not in order:
        raise ValueError(f"chapitre inconnu : {current!r} (exemples : 9, 0A, B3)")
    rank = order.index(current)
    picked = [order[rank - k] for k in RECALL_OFFSETS if rank - k >= 0]
    if done is not None:
        picked = [cid for cid in picked if cid in done]
    return picked


def due_files(current: str | None, root: Path = ROOT, out=print) -> tuple[list[Path], str | None]:
    """The flashcards files of the « Rappels » deck and the chapter they follow (None = every chapter)."""
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from start_chapter import canonical_id

    done = chapters_done(root)
    if current is None:
        if done is None:
            out(f"ℹ️ Pas de journal {JOURNAL.as_posix()} : les cartes clés de tous les chapitres.")
            chapters = chapter_order()
        elif not done:
            out(f"ℹ️ Le journal {JOURNAL.as_posix()} n'a encore aucun ✅ : rien à rappeler pour l'instant.")
            return [], None
        else:
            current = done[-1]
            out(f"ℹ️ Chapitre le plus avancé dans ton journal : {current}.")
    if current is not None:
        current = canonical_id(current)
        chapters = recall_chapters(current, done)
    files = []
    for cid in chapters:
        folder = chapter_folder(cid, root)
        if folder is not None:
            files.append(folder / "flashcards.csv")
    return files, current


def checkpoint_files(part: int, root: Path = ROOT) -> tuple[Path | None, list[Path]]:
    """(the synthesis file of the part or None, the flashcards files of its chapters)."""
    syllabus = _syllabus()
    folder = root / "checkpoints" / f"partie_{part}"
    synthesis = next((folder / name for name in SYNTHESIS_FILES if (folder / name).exists()), None)
    part_key = next((key for key, ids in syllabus.PARTS.items() if f"CP{part}" in ids), None)
    files = []
    for cid in syllabus.PARTS.get(part_key, []):
        if syllabus.is_cp(cid):
            continue
        chapter = chapter_folder(cid, root)
        if chapter is not None:
            files.append(chapter / "flashcards.csv")
    return synthesis, files


# --------------------------------------------------------------------------------------------------- export
def export(output: Path, root: Path = ROOT, check_only: bool = False, out=print, chapter: str | None = None,
           apkg: bool = False, tag: str | None = None, due: str | bool | None = None, checkpoint: int | None = None,
           strict_chapters: set[str] | None = None) -> int:
    """Write the deck of every chapter, or of one ``chapter`` (its own sub-deck), to ``output``.

    ``tag``: only the cards with this tag; ``due``: the « Rappels » deck (``True`` = read the journal, or the id of
    the chapter just finished); ``checkpoint``: the synthesis deck of a part; ``strict_chapters``: the chapters whose
    deck must have MIN_CARDS to MAX_CARDS_STRICT cards and no long back (a problem, not a warning).
    Returns 0 (fine), 1 (problems found, the file is still written) or 2 (nothing could be exported).
    """
    files, only_key, deck, extra_tag = [], False, None, None
    if sum(x is not None and x is not False for x in (chapter, due, checkpoint)) > 1:
        out("❌ --chapter, --due et --checkpoint s'excluent : choisis une seule sélection.")
        return 2
    if chapter is not None:
        folder = chapter_folder(chapter, root)
        if folder is None:
            out(f"❌ Pas de flashcards pour le chapitre {chapter} (dossier absent ou sans flashcards.csv).")
            return 2
        files = [folder / "flashcards.csv"]
    elif due is not None and due is not False:
        try:
            files, current = due_files(None if due is True else str(due), root, out)
        except ValueError as exc:
            out(f"❌ {exc}")
            return 2
        if not files:
            out("❌ Aucune carte à rappeler : rien n'est écrit.")
            return 2
        only_key = True
        label = f"après ch. {current}" if current else "tous les chapitres"
        deck = f"{DECK}::Rappels::{label}"
        extra_tag = f"dlwb::rappel::ch{current.lower()}" if current else "dlwb::rappel"
    elif checkpoint is not None:
        synthesis, chapters = checkpoint_files(checkpoint, root)
        if synthesis is None and not chapters:
            out(f"❌ Pas de partie {checkpoint} (ou aucun chapitre de cette partie n'a de flashcards).")
            return 2
        syllabus = _syllabus()
        part_key = next(key for key, ids in syllabus.PARTS.items() if f"CP{checkpoint}" in ids)
        deck = f"{DECK}::Partie {part_key}::Synthèse"
        extra_tag = f"dlwb::synthese::cp{checkpoint}"
        if synthesis is None:
            out(f"ℹ️ Pas de checkpoints/partie_{checkpoint}/{SYNTHESIS_FILES[0]} : le paquet ne contient que les "
                "cartes clés des chapitres de la partie.")
    else:
        for pattern in GLOBS:
            files += root.glob(pattern)
        order = _syllabus().ORDER
        files.sort(key=lambda f: (order.index(chapter_of(f.parent)) if chapter_of(f.parent) in order else len(order),
                                  f.as_posix()))          # study order: 0A, 0B, 1… B8
    genanki = None
    if apkg and not check_only:
        genanki = load_genanki()
        if genanki is None:
            out("❌ L'export .apkg demande genanki, qui n'est pas installé. Installe-le avec "
                "`pip install genanki` (ou `pip install -e \".[anki]\"`), puis relance la commande ; sans lui, "
                "importe le fichier CSV, qui contient les mêmes cartes (annexes/anki.md).")
            return 2
    media: dict[str, Path] = {}
    if checkpoint is not None:
        synthesis, chapters = checkpoint_files(checkpoint, root)
        cards, problems = [], []
        if synthesis is not None:
            cards, problems = collect([synthesis], root, out, tag=tag, deck=deck, extra_tag=extra_tag,
                                      strict_chapters=strict_chapters, media=media)
        more, issues = collect(chapters, root, out, only_key=True, tag=tag, deck=deck, extra_tag=extra_tag,
                               strict_chapters=strict_chapters, media=media)
        cards, problems = cards + more, problems + issues
        files = ([synthesis] if synthesis is not None else []) + chapters
    else:
        cards, problems = collect(files, root, out, only_key=only_key, tag=tag, deck=deck, extra_tag=extra_tag,
                                  strict_chapters=strict_chapters, media=media)
    decks = sorted({card[3] for card in cards})
    out(f"{len(cards)} carte(s) dans {len(files)} fichier(s), {len(decks)} sous-paquet(s)"
        + (f", {len(media)} image(s)" if media else "") + ".")
    if check_only:
        return 1 if problems else 0
    if not cards:
        out("❌ Aucune carte ne correspond : rien n'est écrit.")
        return 2
    output.parent.mkdir(parents=True, exist_ok=True)
    if apkg:
        write_apkg(cards, output, genanki, media)
        how = "Anki : Fichier > Importer, ou double-clic sur le fichier"
    else:
        write_csv(cards, output)
        folder = copy_media(media, output)
        how = "Anki : Fichier > Importer, type de note « Basique »"
        if folder is not None:
            shown_media = folder.relative_to(root) if folder.is_relative_to(root) else folder
            out(f"🖼️ {len(media)} image(s) copiée(s) dans {shown_media}/ : à placer dans le dossier collection.media "
                "de ton profil Anki (annexes/anki.md, § cartes image), ou préfère --apkg, qui les emporte.")
    shown = output.relative_to(root) if output.is_relative_to(root) else output
    out(f"✅ Deck écrit : {shown}  ({how} ; pas à pas : annexes/anki.md)")
    return 1 if problems else 0


def main(argv=None) -> int:
    if hasattr(sys.stdout, "reconfigure"):  # emoji on Windows consoles and pipes
        sys.stdout.reconfigure(errors="replace")
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("-o", "--output", type=Path, default=None,
                        help="output file (default: exports/dlwb_anki.csv, or exports/dlwb_anki_<selection>.csv)")
    parser.add_argument("--chapter", help="only the flashcards of one chapter (3, 0A, B3, CP1), in its own sub-deck")
    parser.add_argument("--tag", help="only the cards with this tag (entretien = dlwb::entretien)")
    parser.add_argument("--due", nargs="?", const=True, default=None, metavar="N",
                        help="the « Rappels » deck after chapter N (default: read from mon_travail/suivi/checks.jsonl)")
    parser.add_argument("--checkpoint", type=int, metavar="N", help="the synthesis deck of part N (1 to 6)")
    parser.add_argument("--apkg", action="store_true", help="write an Anki package (.apkg) with genanki")
    parser.add_argument("--check", action="store_true", help="validate without writing")
    args = parser.parse_args(argv)
    output = args.output
    if output is None:
        if args.chapter:
            folder = chapter_folder(args.chapter)
            name = f"dlwb_anki_{folder.name}" if folder is not None else "dlwb_anki"
        elif args.due is not None:
            name = "dlwb_anki_rappels"
        elif args.checkpoint is not None:
            name = f"dlwb_anki_synthese_partie_{args.checkpoint}"
        elif args.tag:
            name = f"dlwb_anki_{args.tag.replace('dlwb::', '').replace('::', '_')}"
        else:
            name = "dlwb_anki"
        output = ROOT / "exports" / f"{name}.apkg" if args.apkg else ROOT / "exports" / f"{name}.csv"
    return export(output, check_only=args.check, chapter=args.chapter, apkg=args.apkg, tag=args.tag, due=args.due,
                  checkpoint=args.checkpoint)


if __name__ == "__main__":
    sys.exit(main())
