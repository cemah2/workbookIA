#!/usr/bin/env python
"""Fiches de schémas (outil de génération) : ``07_fiche_schemas.md`` de chaque chapitre, ``SCHEMAS.md`` de chaque projet.

    python tools/fiches_schemas.py               # dessine les schémas manquants, écrit toutes les fiches de schémas
    python tools/fiches_schemas.py ch23 boucle   # redessine les schémas dont « dossier/nom » contient un des mots
    python tools/fiches_schemas.py --all         # redessine tous les schémas
    python tools/fiches_schemas.py --list        # dossier, section, nom et message de chaque schéma
    python tools/fiches_schemas.py --sections    # les sections des fiches qui n'ont aucune image
    python tools/fiches_schemas.py --check       # fiches à jour, images présentes, mise en page sans défaut

Une fiche de schémas est générée : on ne la modifie jamais à la main (BIBLE §22). Celle d'un chapitre montre, section
par section (``## 23.6 · …``), les figures et animations visibles de ``01_fiche.md`` (celles d'un ``<details>``
restent dans la fiche : elles sont repliées pour une raison) et les schémas déclarés avec ``@schema`` dans
``tools/schemas/*.py`` ; elle se lit après la fiche. Celle d'un mini-projet (``projets/<dossier>/SCHEMAS.md``) ne
montre que des schémas déclarés pour lui, en cinq rubriques (la mission, le protocole, les idées clés, le déroulé,
la grille) ; elle se lit avant de commencer et ne montre jamais un résultat du projet.

Les images sont des PNG dans ``<dossier>/schemas/`` (``figures/`` reste celui des figures de la fiche, de leurs
animations et des cartes Anki). Le plan du README (``tools/syllabus.py build``) mène à chaque fiche de schémas.
"""

from __future__ import annotations

import argparse
import importlib
import io
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))

import schemakit as sk  # noqa: E402
from build_index import slug  # noqa: E402

NAME, PROJECT_NAME, IMAGES = "07_fiche_schemas.md", "SCHEMAS.md", "schemas"
SECTION = re.compile(r"^## (\d+(?:\.\d+)?) · (.+)$")
FIGURE = re.compile(r"^!\[(?P<alt>[^\]]*)\]\((?P<src>(?:\.\./(?:\.\./annexes|[a-z0-9_]+)/)?figures/[^)\s]+)\)\s*$")

# Les rubriques de la fiche de schémas d'un projet.
HEADINGS = [("mission", "La mission"), ("protocole", "Le protocole"), ("idees", "Les idées clés"),
            ("deroule", "Le déroulé"), ("grille", "La grille")]


def load() -> None:
    """Importe les modules de ``tools/schemas`` : leurs fonctions s'inscrivent dans ``schemakit.SCHEMAS``."""
    for path in sorted((ROOT / "tools" / "schemas").glob("*.py")):
        if path.stem != "__init__":
            importlib.import_module(f"schemas.{path.stem}")


def chapters() -> list[str]:
    """Les dossiers des chapitres qui ont une fiche, dans l'ordre du livre (``tools/syllabus.py``, ``ORDER``)."""
    import syllabus

    by_id = {}
    for path in (ROOT / "docs" / "syllabus" / "data").glob("ch*.json"):
        data = json.loads(path.read_text(encoding="utf-8"))
        if (ROOT / "chapitres" / data["dir"] / "01_fiche.md").exists():
            by_id[data["id"]] = data["dir"]
    return [by_id[cid] for cid in syllabus.ORDER if cid in by_id]


def projects() -> list[str]:
    """Les projets écrits (``projets/<dossier>/README.md``), sous la forme « projets/<dossier> »."""
    return sorted(f"projets/{p.parent.name}" for p in ROOT.glob("projets/*/README.md"))


def path_of(where: str, name: str) -> Path:
    folder = ROOT / where if where.startswith("projets/") else ROOT / "chapitres" / where
    return folder / IMAGES / f"{name}.png"


def render(fig) -> bytes:
    """Le fichier PNG d'un schéma, réduit à 256 couleurs (comme ``wb.figures.save`` pour un fichier lourd)."""
    from PIL import Image

    raw = io.BytesIO()
    fig.savefig(raw, dpi=sk.DPI, format="png", facecolor="white", metadata={"Software": None})
    image = Image.open(raw).convert("RGB").quantize(256, method=Image.Quantize.MEDIANCUT, dither=Image.Dither.NONE)
    out = io.BytesIO()
    image.save(out, format="png")
    return out.getvalue()


def draw(words: list[str], everything: bool) -> int:
    """Dessine les schémas manquants, ceux dont « dossier/nom » contient un des ``words``, ou tous.
    Renvoie le nombre de défauts de mise en page."""
    import matplotlib.pyplot as plt

    count = 0
    for (where, name), function in sk.SCHEMAS.items():
        path = path_of(where, name)
        wanted = everything or any(word.lower() in f"{where}/{name}".lower() for word in words)
        if path.exists() and not wanted:
            continue
        fig = function()
        for defect in sk.check_layout(fig):
            count += 1
            print(f"  ⚠️ {where}/{name} : {defect}")
        path.parent.mkdir(exist_ok=True)
        path.write_bytes(render(fig))
        plt.close(fig)
        print(f"schéma {path.relative_to(ROOT)}")
    return count


# ── les fiches de schémas des chapitres ──────────────────────────────────────────────────────────────────────

def sections_of(folder: Path) -> tuple[str, list[dict]]:
    """Le titre d'une fiche et ses sections numérotées (« ## 23.6 · … »), dans l'ordre : clé, titre, ancre, et les
    figures visibles (hors ``<details>`` et hors code) avec la ligne en italique qui les suit dans la fiche."""
    lines = (folder / "01_fiche.md").read_text(encoding="utf-8").split("\n")
    sections, current, in_code, folded = [], None, False, 0
    for i, line in enumerate(lines):
        if line.startswith("```"):
            in_code = not in_code
        if in_code:
            continue
        folded += len(re.findall(r"<details\b", line)) - len(re.findall(r"</details>", line))
        if line.startswith("## "):
            match = SECTION.match(line)
            current = ({"key": match.group(1), "title": line[3:].strip(), "anchor": slug(line[3:].strip()),
                        "figures": []} if match else None)
            if current is not None:
                sections.append(current)
            continue
        match = FIGURE.match(line)
        if current is not None and match and folded == 0:
            after = [text for text in lines[i + 1:i + 3] if text.strip()]
            caption = after[0] if after and after[0].startswith("*") and not after[0].startswith("**") else ""
            current["figures"].append((match["src"], match["alt"], caption))
    title = lines[0].removeprefix("# ").removesuffix(" — fiche de cours").strip()
    return title, sections


def declared(where: str) -> dict[str, list[tuple[str, dict]]]:
    """{section ou rubrique : [(nom, méta), …]} d'un chapitre ou d'un projet, dans l'ordre de déclaration."""
    out: dict[str, list] = {}
    for (place, name), meta in sorted(sk.META.items(), key=lambda item: item[1]["rank"]):
        if place == where:
            out.setdefault(meta["section"], []).append((name, meta))
    return out


def italic(text: str) -> str:
    """Une ligne en italique : les astérisques du texte (« 3 * 7 ») sont protégés."""
    return "*" + text.replace("*", "\\*") + "*"


def block(name: str, meta: dict) -> list[str]:
    caption = meta["caption"]
    if len(caption) > 1 and caption[0].isupper() and (caption[1].islower() or caption[1] in "'’"):
        caption = caption[0].lower() + caption[1:]          # après « À regarder : », une minuscule
    return [f"![{meta['alt']}]({IMAGES}/{name}.png)", "", italic("À regarder : " + caption), ""]


def nav(current: str) -> str:
    pages = [("01_fiche.md", "📘 Fiche"), (NAME, "🖼️ Schémas"), ("02_exercices.md", "📝 Exercices"),
             ("04_indices.md", "💡 Indices"), ("05_solutions.md", "✅ Solutions")]
    return " · ".join(["[🏠 Accueil](../../README.md)"]
                      + [f"**{label}**" if page == current else f"[{label}]({page})" for page, label in pages])


def chapter_sheet(folder_name: str) -> str:
    """Le texte de la fiche de schémas d'un chapitre."""
    folder = ROOT / "chapitres" / folder_name
    title, sections = sections_of(folder)
    added = declared(folder_name)
    unknown = set(added) - {s["key"] for s in sections}
    assert not unknown, f"{folder_name} : des schémas visent des sections que la fiche n'a pas : {sorted(unknown)}"
    body, links = [], []
    figures = sum(len(s["figures"]) for s in sections)
    for s in sections:
        blocks = []
        for src, alt, caption in s["figures"]:
            blocks += [f"![{alt}]({src})", ""]
            if src.endswith(".gif") and src[:-4] + ".png" not in caption:
                caption = italic(f"Version fixe : [{src[:-4].split('/')[-1]}]({src[:-4]}.png)") if not caption else caption
            blocks += [caption or italic(f"Figure de la fiche. {alt}."), ""]
        for name, meta in added.get(s["key"], []):
            blocks += block(name, meta)
        if not blocks:
            continue
        links.append(f"[{s['key']}](#{s['anchor']})")
        body += [f"## {s['title']}", "", f"→ Dans la fiche : [{s['key']}](01_fiche.md#{s['anchor']})", ""] + blocks
    n_added = sum(len(items) for items in added.values())
    head = [f"# {title} — fiche de schémas", "", nav(NAME), "",
            f"> **Le chapitre en images.** {figures + n_added} images, section par section : les {figures} figures et "
            f"animations de la [fiche](01_fiche.md), et {n_added} schémas en plus.",
            ">",
            "> À parcourir **après** la fiche, pour fixer les idées, puis pour réviser : devant chaque image, dis ce "
            "qu'elle montre avant de lire sa légende. Les figures repliées de la fiche (celles qui répondent à un "
            "exercice) restent dans la fiche.",
            ">",
            "> Un schéma ne donne jamais la réponse d'un exercice, d'un ✋ ni l'issue d'un 🔮 : ses nombres, quand il en "
            "a, sont ceux de la fiche, ou un exemple que la légende annonce comme choisi.", "",
            "**Sections** : " + " · ".join(links), ""]
    foot = ["---", "", "**Et maintenant ?** Les [📝 exercices](02_exercices.md), puis ta copie du notebook. "
            "↩ Retour à la [📘 fiche](01_fiche.md)."]
    return "\n".join(head + body + foot).rstrip("\n") + "\n"


# ── les fiches de schémas des projets ────────────────────────────────────────────────────────────────────────

def project_sheet(where: str, base: Path | None = None) -> str:
    """Le texte de la fiche de schémas d'un projet (``where`` = « projets/<dossier> »)."""
    base = base or ROOT / where
    readme = (base / "README.md").read_text(encoding="utf-8")
    title = readme.split("\n")[0].removeprefix("# ").strip()
    by_heading = declared(where)
    keys = [key for key, _ in HEADINGS]
    assert set(by_heading) == set(keys), f"{where} : il faut des schémas dans chaque rubrique {keys}, pas {sorted(by_heading)}"
    total = sum(len(items) for items in by_heading.values())
    grid = " et la [grille](GRILLE.md)" if (base / "GRILLE.md").exists() else ""
    out = [f"# {title} — fiche de schémas", "",
           "[🏠 Accueil](../../README.md) · [📋 Cahier des charges](README.md) · **🖼️ Schémas**", "",
           f"> **Le projet en images.** {total} schémas pour voir, **avant** de commencer, ce qu'on te demande (la "
           "mission), comment travailler (le protocole), les idées à avoir en tête, le chemin (le déroulé) et ce qui "
           "sera évalué (la grille).",
           ">",
           "> **Ce qu'ils ne montrent pas** : aucun résultat du projet, aucun choix de la solution de référence. Ils "
           f"reprennent le [cahier des charges](README.md){grid} ; devant une mesure, ils posent la question (« ? ») "
           "sans y répondre.", ""]
    for key, heading in HEADINGS:
        out += [f"## {heading}", ""]
        for name, meta in by_heading[key]:
            out += block(name, meta)
    out += ["---", "", "↩ Retour au [cahier des charges](README.md)"]
    return "\n".join(out).rstrip("\n") + "\n"


# ── tout ce que l'outil écrit ────────────────────────────────────────────────────────────────────────────────

def outputs() -> dict[Path, str]:
    """{fichier : contenu attendu} pour chaque fiche de schémas."""
    out = {ROOT / "chapitres" / folder / NAME: chapter_sheet(folder) for folder in chapters()}
    out.update({ROOT / where / PROJECT_NAME: project_sheet(where) for where in projects() if declared(where)})
    return out


def without_picture() -> list[str]:
    """Les sections numérotées des fiches qui n'ont ni figure visible ni schéma."""
    missing = []
    for folder in chapters():
        _, sections = sections_of(ROOT / "chapitres" / folder)
        added = declared(folder)
        missing += [f"{folder} {s['title']}" for s in sections if not s["figures"] and s["key"] not in added]
    return missing


def check(pixels: bool = False) -> list[str]:
    """Ce qui n'est pas à jour ou pas conforme : une fiche, une image manquante ou orpheline, la mise en page, une
    section sans image, un projet sans fiche. ``pixels`` : redessine aussi chaque image et compare les fichiers (n'a
    de sens que sur la machine qui les a dessinées : une autre version de matplotlib change les octets)."""
    import matplotlib.pyplot as plt

    problems = [f"{path.relative_to(ROOT)} n'est pas à jour (python tools/fiches_schemas.py)"
                for path, text in outputs().items() if not path.exists() or path.read_text(encoding="utf-8") != text]
    for (where, name), function in sk.SCHEMAS.items():
        fig = function()
        problems += [f"{where}/{name} : {defect}" for defect in sk.check_layout(fig)]
        path = path_of(where, name)
        if not path.exists():
            problems.append(f"{path.relative_to(ROOT)} n'est pas dessiné")
        elif pixels and path.read_bytes() != render(fig):
            problems.append(f"{path.relative_to(ROOT)} n'est pas à jour")
        plt.close(fig)
    expected = {path_of(where, name) for where, name in sk.SCHEMAS}
    on_disk = [*ROOT.glob(f"chapitres/*/{IMAGES}/*"), *ROOT.glob(f"projets/*/{IMAGES}/*")]
    problems += [f"{p.relative_to(ROOT)} n'est déclaré nulle part" for p in sorted(on_disk) if p not in expected]
    problems += [f"section sans image : {s}" for s in without_picture()]
    known = set(chapters()) | set(projects())
    problems += [f"{where}/{name} : dossier inconnu" for where, name in sk.SCHEMAS if where not in known]
    problems += [f"{where} : projet sans fiche de schémas (tools/schemas/projets.py)" for where in projects()
                 if not declared(where)]
    return problems


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("words", nargs="*", help="redessine les schémas dont « dossier/nom » contient un de ces mots")
    parser.add_argument("--all", action="store_true", help="redessine tous les schémas")
    parser.add_argument("--list", action="store_true", help="liste les schémas")
    parser.add_argument("--sections", action="store_true", help="liste les sections sans image")
    parser.add_argument("--check", action="store_true", help="n'écrit rien ; code 1 si quelque chose n'est pas à jour")
    parser.add_argument("--pixels", action="store_true", help="avec --check : compare aussi chaque image, octet par octet")
    args = parser.parse_args()
    load()
    if args.list:
        for (where, name), meta in sk.META.items():
            print(f"{where:<34} {meta['section']:<9} {name:<24} {meta['title']}")
        return 0
    if args.sections:
        missing = without_picture()
        print("\n".join(missing) if missing else "Chaque section a au moins une image.")
        return 1 if missing else 0
    in_chapters = sum(1 for where, _ in sk.SCHEMAS if not where.startswith("projets/"))
    n_projects = sum(1 for where in projects() if declared(where))
    summary = (f"{len(chapters())} fiches de schémas de chapitre et {n_projects} de projet, {len(sk.SCHEMAS)} schémas "
               f"ajoutés ({in_chapters} dans les chapitres, {len(sk.SCHEMAS) - in_chapters} dans les projets)")
    if args.check:
        problems = check(args.pixels)
        for line in problems:
            print("❌", line)
        print(("✅ " if not problems else "") + summary + (" : à jour" if not problems else f" : {len(problems)} problème(s)"))
        return 1 if problems else 0
    count = draw(args.words, args.all)
    for path, text in outputs().items():
        if not path.exists() or path.read_text(encoding="utf-8") != text:
            path.write_text(text, encoding="utf-8")
            print(f"fiche {path.relative_to(ROOT)}")
    print(summary)
    return 1 if count else 0


if __name__ == "__main__":
    sys.exit(main())
