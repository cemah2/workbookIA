#!/usr/bin/env python
"""Copy a chapter's exercise notebook and mylearn stubs into mon_travail/.

    python tools/start_chapter.py 18        # chapter 18
    python tools/start_chapter.py 0A        # prerequisites chapter 0A
    python tools/start_chapter.py B3        # bonus chapter B3
    python tools/start_chapter.py CP1       # checkpoint of part I (mock exam + mini-project)
    python tools/start_chapter.py PF        # the final project (its starter kit: your own repository)
    python tools/start_chapter.py --init    # create mon_travail/mylearn (base files) and mon_travail/suivi
    python tools/start_chapter.py 18 --dry-run

What is copied (NEVER overwriting an existing file):
  chapitres/<chapter>/03_notebook.ipynb   -> mon_travail/<chapter>/03_notebook.ipynb
  chapitres/<chapter>/06_mes_reponses.md  -> mon_travail/<chapter>/06_mes_reponses.md
  mylearn stubs listed in templates/mylearn_stubs/MANIFEST.json
      (the "base" files + the chapter's files) -> mon_travail/mylearn/
  for a checkpoint CPn:
  checkpoints/partie_n/02_examen_notebook.ipynb and 04_mes_reponses.md
                                          -> mon_travail/checkpoints/partie_n/
  projets/partie_n_<name>/depart/*        -> mon_travail/projets/partie_n_<name>/ (mini-project starter kit)
  for the final project PF:
  projets/projet_final/depart/*           -> mon_travail/projet_final/ (the starter kit of your own repository)
  your tracking files (models in suivi/)  -> mon_travail/suivi/
      tableau_de_bord.md, auto_evaluation.md, journal.md: copied once; later,
      sections published by Claude (<!-- wb:section ID --> ... <!-- wb:end ID -->)
      are APPENDED to your copy if missing. Your ticks and notes are never touched;
      a section of the dashboard that changed in the model since your copy is reported.
  templates/README_mon_travail.md         -> mon_travail/README.md (once: « Mon parcours », the page a recruiter
      reads; its blocks are filled by python tools/progress.py from mon_travail/suivi/checks.jsonl)

A chapter still being generated contains a file EN_COURS.md: its notebook is not
copied yet (a half-written copy would never be completed, since your files are
never overwritten); run the same command again when the chapter is finished, or
pass --force.

The mylearn modules of EARLIER chapters are not copied: if you skipped one, the
notebooks and the tests take it from the reference (solutions/mylearn_ref), and
this script lists them. Run start_chapter for that chapter to write it yourself.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))  # wb without `pip install -e .`
CHAPTERS = ROOT / "chapitres"
STUBS = ROOT / "templates" / "mylearn_stubs"
WORK = ROOT / "mon_travail"
CHAPTER_FILES = ("03_notebook.ipynb", "06_mes_reponses.md")
CHECKPOINT_FILES = ("02_examen_notebook.ipynb", "04_mes_reponses.md")   # the learner's copies of a checkpoint
REVISION_NOTEBOOK = "06_revision.ipynb"   # copied too when the checkpoint has one (tools/chapters/build_revision.py)
PROJECT_STARTER = "depart"   # sub-folder of a mini-project copied for the learner (the solution never is)
FINAL_PROJECT = "projet_final"   # projets/projet_final/depart -> mon_travail/projet_final (the learner's repository)
IN_PROGRESS = "EN_COURS.md"   # marker of a chapter that is still being generated
TRACKERS = ("tableau_de_bord.md", "auto_evaluation.md", "journal.md")
LEARNER_README = "README_mon_travail.md"   # templates/ -> mon_travail/README.md (« Mon parcours », filled by progress.py)
SECTION = re.compile(r"<!-- wb:section (\S+) -->.*?<!-- wb:end \1 -->\n?", re.S)


class OtherCommand(ValueError):
    """An id the learner may type that is started by another command (MP4: its checkpoint, CP4)."""


def canonical_id(raw: str) -> str:
    """'18' -> '18', '0a' -> '0A', 'b3' -> 'B3', 'ch18' -> '18', 'pf' -> 'PF'."""
    text = raw.strip().upper()
    text = re.sub(r"^CH", "", text)
    match = re.fullmatch(r"0*(\d+)([A-Z]?)", text)
    if match:
        number, letter = match.groups()
        return f"{int(number)}{letter}"
    if re.fullmatch(r"B\d+|PF|CP\d", text):
        return text
    project = re.fullmatch(r"MP(\d)", text)
    if project:
        part = project.group(1)
        raise OtherCommand(f"Le kit du mini-projet MP{part} est copié avec son checkpoint : "
                           f"python tools/start_chapter.py CP{part}")
    raise ValueError(f"identifiant de chapitre invalide : {raw!r} (exemples : 18, 0A, B3, CP1)")


def checkpoint_number(chapter_id: str) -> int | None:
    """'CP3' -> 3 (a checkpoint), anything else -> None."""
    match = re.fullmatch(r"CP(\d)", chapter_id)
    return int(match.group(1)) if match else None


# What a mini-project notebook writes in its own folder: never part of a starter kit, even if someone ran the
# notebook inside depart/ (the learner's frozen test set, vault, results and figures are created in mon_travail/)
PROJECT_OUTPUTS = {"test_indices.npy", "vault.json", "results.json", "results_rapide.json", "config.json",
                   "config_rapide.json",
                   # the final project: its split, journals and test results are the learner's, never the kit's
                   "splits.json", "runs.jsonl", "test_access.jsonl", "test_results.json",
                   "test_predictions.csv"}
OUTPUT_DIRS = {"__pycache__", ".ipynb_checkpoints", ".pytest_cache", "figures", "runs", ".git",
               "checkpoints", "artifacts", "raw"}     # the last three: data and models of the final project


def starter_files(project: Path) -> list[Path]:
    """The files of a mini-project's starter kit (``depart/``), without caches nor notebook outputs."""
    starter = project / PROJECT_STARTER
    if not starter.is_dir():
        return []
    return sorted(p for p in starter.rglob("*") if p.is_file()
                  and not OUTPUT_DIRS & set(p.relative_to(starter).parts)
                  and not any(part.endswith(".egg-info") for part in p.relative_to(starter).parts)
                  and p.name not in PROJECT_OUTPUTS)


def dir_prefix(chapter_id: str) -> str:
    """Folder prefix of a chapter: '18' -> 'ch18', '0A' -> 'ch00a', 'B3' -> 'b3'."""
    match = re.fullmatch(r"(\d+)([A-Z]?)", chapter_id)
    if match:
        number, letter = match.groups()
        return f"ch{int(number):02d}{letter.lower()}"
    return chapter_id.lower()


def find_chapter_dir(chapter_id: str, chapters: Path = CHAPTERS) -> Path | None:
    prefix = dir_prefix(chapter_id)
    if not chapters.exists():
        return None
    matches = sorted(p for p in chapters.iterdir()
                     if p.is_dir() and (p.name == prefix or p.name.startswith(prefix + "_")))
    return matches[0] if matches else None


def load_manifest(stubs: Path = STUBS) -> dict:
    path = stubs / "MANIFEST.json"
    if not path.exists():
        return {"base": [], "chapters": {}}
    return json.loads(path.read_text(encoding="utf-8"))


def stub_files_for(chapter_id: str | None, manifest: dict, stubs: Path = STUBS) -> list[str]:
    """Base files + the chapter's files + the __init__.py of their sub-packages."""
    files = list(manifest.get("base", []))
    if chapter_id is not None:
        files += manifest.get("chapters", {}).get(chapter_id, [])
    extra = []
    for rel in files:
        parent = Path(rel).parent
        while str(parent) not in ("", "."):
            init = (parent / "__init__.py").as_posix()
            if (stubs / init).exists() and init not in files and init not in extra:
                extra.append(init)
            parent = parent.parent
    ordered = []
    for rel in extra + files:  # parents' __init__.py first
        if rel not in ordered:
            ordered.append(rel)
    return ordered


def missing_earlier_modules(chapter_id: str, manifest: dict, work_mylearn: Path) -> dict[str, list[str]]:
    """Modules of the chapters before ``chapter_id`` that the learner does not have."""
    from wb.impl import CHAPTER_ORDER

    if chapter_id not in CHAPTER_ORDER:
        return {}
    rank = CHAPTER_ORDER.index(chapter_id)
    missing = {}
    for cid, files in manifest.get("chapters", {}).items():
        if cid in CHAPTER_ORDER and CHAPTER_ORDER.index(cid) < rank:
            absent = [f for f in files if not f.endswith("__init__.py")
                      and not (work_mylearn / f).exists()]
            if absent:
                missing[cid] = absent
    return missing


def copy_no_overwrite(src: Path, dst: Path, dry_run: bool) -> str:
    """Copy src to dst unless dst exists. Returns 'copied', 'kept' or 'missing'."""
    if not src.exists():
        return "missing"
    if dst.exists():
        return "kept"
    if dry_run:
        return "copied"
    data = src.read_bytes()  # read first: a read error leaves nothing behind
    dst.parent.mkdir(parents=True, exist_ok=True)
    try:
        with dst.open("xb") as handle:  # "x": fails if the file appeared meanwhile
            handle.write(data)
    except FileExistsError:
        return "kept"
    except BaseException:  # disk full, Ctrl+C...: never leave a truncated file
        dst.unlink(missing_ok=True)
        raise
    return "copied"


def sync_trackers(model_dir: Path, work_dir: Path, dry_run: bool) -> list[tuple[str, str]]:
    """Copy the tracking files once, then append the sections missing from the learner's copy."""
    results = []
    for name in TRACKERS:
        model, mine = model_dir / name, work_dir / name
        if not model.exists():
            continue
        if mine.exists():
            status = "kept"
        elif dry_run:
            status = "copied"
        else:  # first copy, without the "model kept by Claude" banner
            lines = model.read_text(encoding="utf-8").splitlines(keepends=True)
            kept = [line for line in lines if not line.startswith("> **Modèle")]
            mine.parent.mkdir(parents=True, exist_ok=True)
            try:
                with mine.open("x", encoding="utf-8", newline="\n") as handle:
                    handle.write("".join(kept).replace("\n\n\n", "\n\n"))
                status = "copied"
            except FileExistsError:
                status = "kept"
        changed = []
        if status == "kept":
            text = mine.read_text(encoding="utf-8")
            missing = [m.group(0) for m in SECTION.finditer(model.read_text(encoding="utf-8"))
                       if f"<!-- wb:section {m.group(1)} -->" not in text]
            if missing:
                status = "appended"
                if not dry_run:
                    with mine.open("a", encoding="utf-8", newline="\n") as handle:
                        handle.write(("" if text.endswith("\n") else "\n") + "\n" + "\n".join(missing))
            if name == "tableau_de_bord.md":
                changed = changed_sections(model.read_text(encoding="utf-8"), text)
        results.append((f"mon_travail/suivi/{name}", status))
        if changed:
            results.append((f"mon_travail/suivi/{name} : section(s) {', '.join(changed)}", "changed"))
    return results


def changed_sections(model_text: str, mine_text: str) -> list[str]:
    """Sections of the learner's dashboard where a line of the model is missing (a title, ★ or duration changed).

    Ticks are ignored, and so is what the learner wrote after a line; the copy is never modified.
    """
    def untick(line: str) -> str:
        return re.sub(r"^- \[[xX]\]", "- [ ]", line.rstrip())

    mine = {m.group(1): [untick(line) for line in m.group(0).splitlines()] for m in SECTION.finditer(mine_text)}
    changed = []
    for m in SECTION.finditer(model_text):
        lines = mine.get(m.group(1))
        if lines is not None and any(not any(line.startswith(expected) for line in lines)
                                     for expected in map(untick, m.group(0).splitlines()) if expected):
            changed.append(m.group(1))
    return changed


def chapter_test_files(chapter_id: str, root: Path = ROOT) -> list[str]:
    """The test files of the chapter's mylearn modules, e.g. ["tests/test_ch03_metrics.py"] (none for ch. 1)."""
    tag = {"0A": "00a", "0B": "00b"}.get(chapter_id)
    if tag is None:
        tag = f"{int(chapter_id):02d}" if chapter_id.isdigit() else chapter_id.lower()
    files = [f"tests/{path.name}" for path in sorted((root / "tests").glob(f"test_ch{tag}_*.py"))]
    if chapter_id == "0A" and (root / "tests" / "test_example_mylearn.py").exists():
        files.append("tests/test_example_mylearn.py")          # _example.mean, written in 0A.26
    return files


PLAN_STEPS = 3            # steps of the fiche's « Feuille de route » (or « Ordre conseillé ») shown by the plan
PLAN_WIDTH = 110          # characters per line of the plan


def chapter_plan(chapter_dir: Path) -> list[str]:
    """The plan of a chapter in five lines, read from its fiche: title, time, the first steps of the advised order.

    Returns [] when the fiche is missing; a step longer than PLAN_WIDTH characters is cut on a word.
    """
    fiche = chapter_dir / "01_fiche.md"
    if not fiche.exists():
        return []
    text = fiche.read_text(encoding="utf-8")
    lines = text.splitlines()
    title = next((line.lstrip("# ").strip() for line in lines if line.startswith("# ")), chapter_dir.name)
    plan = [f"📋 {title}"]
    time = re.search(r"\*\*Temps total estimé\*\* *\| *([^|]+)\|", text)
    if time:
        hours = time.group(1).strip()
        if len(hours) > PLAN_WIDTH:                        # the header of a converted fiche details every component
            hours = hours[:PLAN_WIDTH].rsplit(" ", 1)[0] + "…"
        plan.append(f"   ⏱️ {hours}")
    steps = []
    start = next((i for i, line in enumerate(lines) if line.startswith("**Ordre conseillé")), None)
    if start is None:                                      # a converted fiche: the six ☐ steps of the road map
        start = next((i for i, line in enumerate(lines) if line.startswith("## Feuille de route")), None)
    if start is not None:
        for line in lines[start + 1:]:
            m = re.match(r"\s*(\d+)\. (?:☐ )?(.*)", line)
            if m and len(steps) < PLAN_STEPS:
                step = re.sub(r"\*\*|`", "", m.group(2)).strip()
                if len(step) > PLAN_WIDTH:
                    step = step[:PLAN_WIDTH].rsplit(" ", 1)[0] + "…"
                steps.append(f"   {m.group(1)}. {step}")
            elif steps and not m and line.strip():
                break
    plan += steps
    plan.append("   📍 Premier geste : « L'essentiel en 10 lignes » de la fiche, puis le premier exercice du notebook.")
    return plan[:6]


def road_map_label(chapter_dir: Path) -> str:
    """« Feuille de route » for a converted fiche (session 80), « Ordre conseillé » for the others."""
    fiche = chapter_dir / "01_fiche.md"
    if fiche.exists() and "\n## Feuille de route" in fiche.read_text(encoding="utf-8"):
        return "« Feuille de route »"
    return "« Ordre conseillé »"


def colab_path(rel: str) -> str:
    """How to open a file of mon_travail/ from Google Drive (the fallback of the Colab link, AMELIORATIONS A0-10)."""
    crumbs = " › ".join(["Mon Drive", "workbookIA", *rel.split("/")])
    return f"{crumbs} → clic droit → Ouvrir avec → Google Colaboratory"


def _on_colab() -> bool:
    try:
        from wb.core import is_colab
    except Exception:
        return False
    return is_colab()


def start_chapter(chapter: str | None, *, root: Path = ROOT, dry_run: bool = False,
                  out=print, force: bool = False) -> int:
    chapters = root / "chapitres"
    stubs = root / "templates" / "mylearn_stubs"
    work = root / "mon_travail"
    manifest = load_manifest(stubs)
    results: list[tuple[str, str]] = []

    chapter_id = None
    checkpoint_dir, projects, final = None, [], None
    if chapter is not None:
        chapter_id = canonical_id(chapter)
        part = checkpoint_number(chapter_id)
    if chapter_id == "PF":                                 # the final project: the starter kit of a repository
        final = root / "projets" / FINAL_PROJECT
        if not starter_files(final):
            out("❌ Le projet final n'existe pas encore dans projets/projet_final/.")
            out("   Astuce : `git pull` pour récupérer la dernière version du workbook.")
            return 1
        for src in starter_files(final):
            dst = f"{FINAL_PROJECT}/{src.relative_to(final / PROJECT_STARTER).as_posix()}"
            results.append((f"mon_travail/{dst}", copy_no_overwrite(src, work / dst, dry_run)))
    elif chapter is not None and part is not None:        # a checkpoint: mock exam + mini-project starter kit
        checkpoint_dir = root / "checkpoints" / f"partie_{part}"
        if not (checkpoint_dir / CHECKPOINT_FILES[0]).exists():
            out(f"❌ Le checkpoint {chapter_id} n'existe pas encore dans checkpoints/.")
            out("   Astuce : `git pull` pour récupérer les derniers checkpoints.")
            return 1
        names = list(CHECKPOINT_FILES)
        if (checkpoint_dir / REVISION_NOTEBOOK).exists():      # the cumulative revision (a week after the last chapter)
            names.insert(0, REVISION_NOTEBOOK)
        for name in names:
            dst = f"checkpoints/{checkpoint_dir.name}/{name}"
            results.append((f"mon_travail/{dst}", copy_no_overwrite(checkpoint_dir / name, work / dst, dry_run)))
        projects = sorted(d for d in (root / "projets").glob(f"partie_{part}_*") if d.is_dir() and starter_files(d))
        for project in projects:
            for src in starter_files(project):
                dst = f"projets/{project.name}/{src.relative_to(project / PROJECT_STARTER).as_posix()}"
                results.append((f"mon_travail/{dst}", copy_no_overwrite(src, work / dst, dry_run)))
    elif chapter is not None:
        chapter_dir = find_chapter_dir(chapter_id, chapters)
        if chapter_dir is None:
            available = sorted(p.name for p in chapters.iterdir() if p.is_dir()) if chapters.exists() else []
            out(f"❌ Le chapitre {chapter_id} n'existe pas encore dans chapitres/.")
            out("   Chapitres disponibles : " + (", ".join(available) or "aucun pour l'instant"))
            out("   Astuce : `git pull` pour récupérer les derniers chapitres.")
            return 1
        in_progress = (chapter_dir / IN_PROGRESS).exists() and not force
        for name in CHAPTER_FILES:
            if in_progress and name.endswith(".ipynb"):
                results.append((f"mon_travail/{chapter_dir.name}/{name}", "later"))
                continue
            status = copy_no_overwrite(chapter_dir / name, work / chapter_dir.name / name, dry_run)
            results.append((f"mon_travail/{chapter_dir.name}/{name}", status))

    for rel in stub_files_for(chapter_id, manifest, stubs) if final is None else []:   # PF does not use mylearn
        status = copy_no_overwrite(stubs / rel, work / "mylearn" / rel, dry_run)
        results.append((f"mon_travail/mylearn/{rel}", status))
    results += sync_trackers(root / "suivi", work / "suivi", dry_run)
    if (root / "templates" / LEARNER_README).exists():   # « Mon parcours »: progression, badges, mini-projects
        results.append(("mon_travail/README.md",
                        copy_no_overwrite(root / "templates" / LEARNER_README, work / "README.md", dry_run)))

    icons = {"copied": "✅ copié  ", "kept": "🔒 conservé", "missing": "⚠️ absent ",
             "appended": "➕ complété", "later": "⏳ plus tard", "changed": "ℹ️ à revoir"}
    title = (f"Checkpoint {chapter_id}" if checkpoint_dir is not None
             else "Projet final PF" if final is not None
             else f"Chapitre {chapter_id}" if chapter_id else "Initialisation de mylearn et du suivi")
    out(f"{title}{' (simulation, rien n’est écrit)' if dry_run else ''} :")
    for path, status in results:
        out(f"  {icons[status]} {path}")
    if any(status == "kept" for _, status in results):
        out("  🔒 = fichier déjà présent : ton travail n'a pas été touché.")
    if any(status == "later" for _, status in results):
        out(f"  ⏳ = le chapitre est encore en cours de génération (voir {IN_PROGRESS} dans son dossier) : "
            "le notebook sera copié quand il sera complet ; relance alors la même commande.")
        out("     En attendant, lis la fiche et fais les exercices papier. Pour copier quand même : --force.")
    if any(status == "appended" for _, status in results):
        out("  ➕ = nouvelles sections ajoutées à la fin de ton fichier (le reste est intact).")
    if any(status == "changed" for _, status in results):
        out("  ℹ️ = ces sections ont changé dans le modèle suivi/tableau_de_bord.md depuis ta copie (titres, ★ ou "
            "durées) : compare et recopie ce qui t'intéresse ; ta copie n'est jamais modifiée.")
    if chapter_id:
        missing = {} if final is not None else missing_earlier_modules(chapter_id, manifest, work / "mylearn")
        if missing:
            listing = " · ".join(f"ch. {cid} : {', '.join(files)}" for cid, files in missing.items())
            out(f"ℹ️ Modules de chapitres précédents absents de ta librairie ({listing}).")
            out("   Les notebooks et les tests prendront la version de référence à leur place ;")
            first = next(iter(missing))
            out(f"   pour les écrire toi-même : python tools/start_chapter.py {first} (et de même pour les autres).")
        if final is not None:
            out(f"👉 Le cahier des charges : projets/{FINAL_PROJECT}/README.md (« Démarrer » : git init, GitHub, "
                f"renommer le paquet) ; la grille : projets/{FINAL_PROJECT}/GRILLE.md (ta copie : docs/grille.md)")
            out(f"👉 Ton dépôt : mon_travail/{FINAL_PROJECT}/ ; ses tests : cd mon_travail/{FINAL_PROJECT} && "
                "python -m pytest -q")
            return 0
        if checkpoint_dir is not None:
            if (checkpoint_dir / REVISION_NOTEBOOK).exists():
                out(f"👉 Une semaine après le dernier chapitre, avant la synthèse : la révision cumulative, "
                    f"mon_travail/checkpoints/{checkpoint_dir.name}/{REVISION_NOTEBOOK} (20 questions, 40 min)")
            out(f"👉 Lis checkpoints/{checkpoint_dir.name}/README.md : la synthèse d'abord, puis l'examen blanc, dans "
                f"mon_travail/checkpoints/{checkpoint_dir.name}/ (le notebook et ta copie)")
            for project in projects:
                out(f"👉 Mini-projet : son cahier des charges est projets/{project.name}/README.md ; "
                    f"travaille dans mon_travail/projets/{project.name}/")
                out(f"👉 Tests du mini-projet : python -m pytest mon_travail/projets/{project.name} -q")
            out("👉 Teste toute ta librairie : python -m pytest tests/ -q -m mylearn")
            return 0
        folder = find_chapter_dir(chapter_id, chapters).name
        for line in chapter_plan(chapters / folder):
            out(line)
        if any(status == "later" for _, status in results):
            out(f"👉 Lis chapitres/{folder}/01_fiche.md et écris tes réponses dans mon_travail/{folder}/06_mes_reponses.md")
        else:
            out(f"👉 Commence par chapitres/{folder}/01_fiche.md ({road_map_label(chapters / folder)}), puis ta copie "
                f"mon_travail/{folder}/03_notebook.ipynb")
            if _on_colab():
                out(f"   Sur Colab, ta copie s'ouvre depuis Google Drive : {colab_path(f'mon_travail/{folder}/03_notebook.ipynb')}")
                out("   (pas par le badge « Open in Colab », qui ouvre la version du dépôt, non enregistrée)")
        tests = chapter_test_files(chapter_id, root)
        if tests:
            out(f"👉 Teste ton code du chapitre : python -m pytest {' '.join(tests)} -q")
            return 0
    out("👉 Teste toute ta librairie : python -m pytest tests/ -q -m mylearn")
    if chapter_id is None:
        out("👉 Ta progression (tableau de bord coché, progression.svg, badges, mon_travail/README.md) : "
            "python tools/progress.py, après quelques exercices vérifiés dans ta copie d'un notebook")
    return 0


def main(argv=None) -> int:
    if hasattr(sys.stdout, "reconfigure"):  # emoji on Windows consoles and pipes
        sys.stdout.reconfigure(errors="replace")
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("chapter", nargs="?", help="chapter id: 18, 0A, B3...")
    parser.add_argument("--init", action="store_true",
                        help="create mon_travail/mylearn (base files) and your tracking files in mon_travail/suivi")
    parser.add_argument("--dry-run", action="store_true", help="show what would be copied")
    parser.add_argument("--force", action="store_true", help="start a chapter even if it is still being generated")
    args = parser.parse_args(argv)
    if not args.chapter and not args.init:
        parser.error("indique un chapitre (ex. 18) ou --init")
    try:
        return start_chapter(None if args.init and not args.chapter else args.chapter, dry_run=args.dry_run,
                             force=args.force)
    except OtherCommand as exc:
        print(f"ℹ️ {exc}")
        return 2
    except ValueError as exc:
        print(f"❌ {exc}")
        return 2


if __name__ == "__main__":
    sys.exit(main())
