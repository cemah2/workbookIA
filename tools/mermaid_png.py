#!/usr/bin/env python
"""Render every Mermaid block of a Markdown file as a PNG shown next to it (AMÉLIORATIONS V1, A0-33).

GitHub draws a ```mermaid block; Colab, the Drive editor and a local viewer show its source. The tool writes
``figures/mermaid_<slug>.png`` next to the file, puts the image **before** the block and folds the source:

    ![Schéma : <heading> (carte Mermaid rendue en image)](figures/mermaid_<slug>.png)

    <details><summary>Source Mermaid du schéma (GitHub la dessine aussi)</summary>

    ```mermaid
    …
    ```

    </details>

A one-line caption in italics (« *À regarder : …* », VISUELS §2.7) may stand between the image and the details.
The pass is idempotent: a block already wrapped keeps its lines and its PNG is rendered again only when the
source changed (the PNG bytes are deterministic). Rendering uses ``mmdc`` (mermaid-cli) when installed, else a
small matplotlib fallback for ``flowchart`` / ``graph`` (boxes in layers, arrows, edge texts); ``--matplotlib``
forces the fallback, ``--check`` only reports what would change.

    python tools/mermaid_png.py                                  # the 6 syntheses and every sheet that has a block
    python tools/mermaid_png.py checkpoints/partie_1/05_synthese.md --check
"""

from __future__ import annotations

import argparse
import hashlib
import re
import shutil
import subprocess
import sys
import tempfile
import unicodedata
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SOURCES = ["checkpoints/partie_*/05_synthese.md", "chapitres/*/01_fiche.md"]
FIGURES_DIR = "figures"
WIDTH_PX = 1100                       # mmdc viewport; the PNG is at most this wide at scale 1
SUMMARY = "Source Mermaid du schéma (GitHub la dessine aussi)"
FENCE_OPEN = re.compile(r"^```mermaid\s*$")
FENCE_CLOSE = re.compile(r"^```\s*$")
IMAGE_LINE = re.compile(r"^!\[[^\]]*\]\((figures/mermaid_[\w-]+\.png)\)\s*$")
CAPTION_LINE = re.compile(r"^\*(À regarder|Regarde|Compare|Suis)\b.*\*\s*$")


# ---------------------------------------------------------------------------------------------------------------------
# Markdown
# ---------------------------------------------------------------------------------------------------------------------
def slug(text: str) -> str:
    text = unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode()
    text = re.sub(r"[^a-z0-9]+", "_", text.lower()).strip("_")
    return text[:40].rstrip("_") or "schema"


def find_blocks(lines: list[str]) -> list[dict]:
    """The Mermaid blocks of a file: start/end line indexes (fence lines included), source, nearest heading,
    and whether the block is already wrapped (image line + <details> before it, </details> after)."""
    blocks, heading, i = [], "", 0
    while i < len(lines):
        if FENCE_OPEN.match(lines[i]):
            start = i
            j = i + 1
            while j < len(lines) and not FENCE_CLOSE.match(lines[j]):
                j += 1
            source = "\n".join(lines[i + 1:j]).strip("\n")
            wrapped, image = False, None
            k = start - 1
            while k >= 0 and not lines[k].strip():
                k -= 1
            if k >= 0 and lines[k].startswith("<details><summary>" + SUMMARY):
                m = k - 1
                while m >= 0 and not lines[m].strip():
                    m -= 1
                if m >= 0 and CAPTION_LINE.match(lines[m]):       # « *À regarder : …* » under the image (VISUELS)
                    m -= 1
                    while m >= 0 and not lines[m].strip():
                        m -= 1
                img = IMAGE_LINE.match(lines[m]) if m >= 0 else None
                if img:
                    wrapped, image = True, img.group(1)
            blocks.append({"start": start, "end": j, "source": source, "heading": heading, "wrapped": wrapped,
                           "image": image})
            i = j + 1
            continue
        h = re.match(r"^#{1,6} (.+?)\s*$", lines[i])
        if h:
            heading = re.sub(r"^\d+(?:\.\d+)*\.? ?(?:· )?", "", h.group(1)).rstrip(" ⏩").strip()
        i += 1
    return blocks


def image_names(blocks: list[dict]) -> list[str]:
    """One PNG name per block: mermaid_<slug of heading>, numbered when a heading has several blocks."""
    names, seen = [], {}
    for b in blocks:
        if b["wrapped"] and b["image"]:
            names.append(Path(b["image"]).name)
            continue
        base = "mermaid_" + slug(b["heading"])
        seen[base] = seen.get(base, 0) + 1
        names.append(f"{base}_{seen[base]}.png" if seen[base] > 1 else f"{base}.png")
    # a first block that shares its heading with a later one keeps its plain name: number only the duplicates
    return names


def wrap(lines: list[str], block: dict, image: str) -> list[str]:
    alt = f"Schéma : {block['heading'] or 'carte'} (carte Mermaid rendue en image)"
    before = lines[:block["start"]]
    after = lines[block["end"] + 1:]
    fence = lines[block["start"]:block["end"] + 1]
    return before + [f"![{alt}]({FIGURES_DIR}/{image})", "", f"<details><summary>{SUMMARY}</summary>", ""] + fence + [
        "", "</details>"] + after


# ---------------------------------------------------------------------------------------------------------------------
# Rendering
# ---------------------------------------------------------------------------------------------------------------------
def has_mmdc() -> bool:
    return shutil.which("mmdc") is not None


def render_mmdc(source: str, out: Path) -> None:
    with tempfile.TemporaryDirectory() as tmp:
        src = Path(tmp) / "diagram.mmd"
        src.write_text(source + "\n", encoding="utf-8")
        cmd = ["mmdc", "-q", "-i", str(src), "-o", str(out), "-b", "white", "-s", "1", "-w", str(WIDTH_PX)]
        proc = subprocess.run(cmd, capture_output=True, text=True)
        if proc.returncode != 0 or not out.exists():
            raise RuntimeError(f"mmdc failed on {out.name}: {proc.stderr.strip()[-400:]}")


NODE = re.compile(r"([A-Za-z0-9_]+)\s*(?:\[\"(.*?)\"\]|\[(.*?)\]|\{\"(.*?)\"\}|\{(.*?)\}|\(\"(.*?)\"\)|\((.*?)\))?")
EDGE = re.compile(r"(?P<a>[A-Za-z0-9_]+(?:\s*(?:\[\".*?\"\]|\[.*?\]|\{\".*?\"\}|\{.*?\}|\(\".*?\"\)|\(.*?\)))?)"
                  r"\s*(?P<arrow>-\.->|-->|==>|---|--)\s*(?:\|\"?(?P<lab1>[^|\"]*)\"?\|\s*|\"(?P<lab2>[^\"]*)\"\s*-->\s*)?"
                  r"(?P<b>[A-Za-z0-9_]+(?:\s*(?:\[\".*?\"\]|\[.*?\]|\{\".*?\"\}|\{.*?\}|\(\".*?\"\)|\(.*?\)))?)")


def parse_flowchart(source: str) -> dict:
    """Nodes, labels, shapes and edges of a flowchart / graph (subgraphs are flattened)."""
    first = source.strip().splitlines()[0].strip()
    m = re.match(r"(?:flowchart|graph)\s+(TD|TB|LR|RL|BT)", first)
    if not m:
        raise ValueError(f"the matplotlib fallback renders flowcharts only, got « {first} »")
    direction = m.group(1)
    nodes: dict[str, dict] = {}
    edges: list[tuple[str, str, str, bool]] = []

    def add_node(token: str) -> str:
        mm = NODE.match(token.strip())
        name = mm.group(1)
        label = next((g for g in mm.groups()[1:] if g is not None), None)
        shape = "box"
        if mm.group(4) is not None or mm.group(5) is not None:
            shape = "diamond"
        elif mm.group(6) is not None or mm.group(7) is not None:
            shape = "round"
        node = nodes.setdefault(name, {"label": name, "shape": "box"})
        if label is not None:
            node["label"] = re.sub(r"<br\s*/?>", "\n", label)
            node["shape"] = shape
        return name

    for raw in source.strip().splitlines()[1:]:
        line = raw.strip()
        if not line or line.startswith("%%") or line.startswith("subgraph") or line == "end" \
                or line.startswith(("classDef", "class ", "style ", "linkStyle")):
            continue
        matched = False
        for e in EDGE.finditer(line):
            matched = True
            a, b = add_node(e.group("a")), add_node(e.group("b"))
            label = (e.group("lab1") or e.group("lab2") or "").strip()
            edges.append((a, b, label, e.group("arrow") == "-.->"))
        if not matched:
            add_node(line)
    return {"direction": direction, "nodes": nodes, "edges": edges}


def layers_of(graph: dict) -> list[list[str]]:
    """Longest-path layering; back edges of cycles are ignored for the layout (DFS order)."""
    nodes = list(graph["nodes"])
    succ = {n: [] for n in nodes}
    for a, b, _, _ in graph["edges"]:
        if b not in succ[a]:
            succ[a].append(b)
    state, back = {}, set()

    def dfs(n):
        state[n] = 1
        for m in succ[n]:
            if state.get(m) == 1:
                back.add((n, m))
            elif m not in state:
                dfs(m)
        state[n] = 2

    for n in nodes:
        if n not in state:
            dfs(n)
    pred = {n: [a for a, b, _, _ in graph["edges"] if b == n and (a, b) not in back] for n in nodes}
    depth: dict[str, int] = {}

    def level(n):
        if n not in depth:
            depth[n] = 1 + max((level(p) for p in pred[n]), default=-1)
        return depth[n]

    for n in nodes:
        level(n)
    layers: list[list[str]] = [[] for _ in range(max(depth.values(), default=0) + 1)]
    for n in nodes:                       # file order inside a layer: stable, hence deterministic
        layers[depth[n]].append(n)
    return layers


def render_matplotlib(source: str, out: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import FancyArrowPatch

    try:
        from wb import plot as wbplot
        wbplot.set_style()
        blue, orange, text, muted = wbplot.CATEGORICAL[0], wbplot.CATEGORICAL[1], wbplot.TEXT, wbplot.TEXT_MUTED
    except Exception:                                   # noqa: BLE001 - the tool must work without wb installed
        blue, orange, text, muted = "#2a78d6", "#eb6834", "#0b0b0b", "#52514e"
    graph = parse_flowchart(source)
    layers = layers_of(graph)
    horizontal = graph["direction"] in ("LR", "RL")
    pos = {}
    n_layers, widest = len(layers), max(len(layer) for layer in layers)
    for i, layer in enumerate(layers):
        for j, n in enumerate(layer):
            along = i
            across = j - (len(layer) - 1) / 2
            pos[n] = (across * 3.2, -along * 2.0) if not horizontal else (along * 3.6, -across * 1.6)
    xs, ys = [p[0] for p in pos.values()], [p[1] for p in pos.values()]
    span_x, span_y = (max(xs) - min(xs)) or 1, (max(ys) - min(ys)) or 1
    width = min(max(6.0, (widest if not horizontal else n_layers) * 2.6), 12.0)
    height = max(2.6, (n_layers if not horizontal else widest) * 1.5)
    fig, ax = plt.subplots(figsize=(width, height), dpi=110)
    ax.set_axis_off()
    ax.grid(False)
    ax.set_xlim(min(xs) - 1.8, max(xs) + 1.8)
    ax.set_ylim(min(ys) - 0.9, max(ys) + 0.9)
    for a, b, label, dotted in graph["edges"]:
        (x1, y1), (x2, y2) = pos[a], pos[b]
        arrow = FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>", mutation_scale=14, lw=1.4,
                                color=orange if dotted else muted, linestyle=(0, (3, 3)) if dotted else "-",
                                shrinkA=22, shrinkB=22, connectionstyle="arc3,rad=0.12" if a == b else "arc3,rad=0.0",
                                zorder=1)
        ax.add_patch(arrow)
        if label:
            ax.text((x1 + x2) / 2, (y1 + y2) / 2, label, fontsize=7.5, color=muted, ha="center", va="center",
                    bbox={"boxstyle": "round,pad=0.2", "fc": "white", "ec": "none"}, zorder=2, wrap=True)
    for n, (x, y) in pos.items():
        node = graph["nodes"][n]
        style = {"box": "round,pad=0.4", "round": "round4,pad=0.4", "diamond": "sawtooth,pad=0.3"}[node["shape"]]
        ax.text(x, y, node["label"], fontsize=8.5, color=text, ha="center", va="center", zorder=3,
                bbox={"boxstyle": style, "fc": "#eef4fc", "ec": blue, "lw": 1.4})
    fig.savefig(out, dpi=110, bbox_inches="tight", facecolor="white", metadata={"Software": None})
    plt.close(fig)


def render(source: str, out: Path, engine: str = "auto") -> str:
    """Write the PNG; returns the engine used ("mmdc" or "matplotlib")."""
    out.parent.mkdir(parents=True, exist_ok=True)
    if engine == "auto":
        engine = "mmdc" if has_mmdc() else "matplotlib"
    if engine == "mmdc":
        render_mmdc(source, out)
    else:
        render_matplotlib(source, out)
    return engine


# ---------------------------------------------------------------------------------------------------------------------
# One file
# ---------------------------------------------------------------------------------------------------------------------
def source_digest(source: str) -> str:
    return hashlib.sha256(source.encode("utf-8")).hexdigest()[:16]


def process(path: Path, engine: str = "auto", check: bool = False, log=print) -> dict:
    """Wrap the Mermaid blocks of ``path`` and render their PNG. Returns counts: blocks, wrapped, rendered."""
    text = path.read_text(encoding="utf-8")
    lines = text.split("\n")
    blocks = find_blocks(lines)
    counts = {"blocks": len(blocks), "wrapped": 0, "rendered": 0, "engine": None}
    if not blocks:
        return counts
    names = image_names(blocks)
    figures = path.parent / FIGURES_DIR
    stamp_file = figures / ".mermaid_sources.txt"
    stamps = {}
    if stamp_file.exists():
        stamps = dict(line.split(" ", 1) for line in stamp_file.read_text(encoding="utf-8").splitlines() if " " in line)
    new_stamps = dict(stamps)
    for block, name in reversed(list(zip(blocks, names))):      # from the end: the line numbers stay valid
        png = figures / name
        digest = source_digest(block["source"])
        if not png.exists() or stamps.get(name) != digest:
            counts["rendered"] += 1
            if not check:
                counts["engine"] = render(block["source"], png, engine)
                log(f"  {png.relative_to(ROOT) if png.is_relative_to(ROOT) else png} ({counts['engine']})")
            new_stamps[name] = digest
        if not block["wrapped"]:
            counts["wrapped"] += 1
            if not check:
                lines = wrap(lines, block, name)
    if not check:
        kept = {n for n in names}
        figures.mkdir(parents=True, exist_ok=True)
        stamp_file.write_text("".join(f"{n} {d}\n" for n, d in sorted(new_stamps.items()) if n in kept),
                              encoding="utf-8")
        new_text = "\n".join(lines)
        if new_text != text:
            path.write_text(new_text, encoding="utf-8")
    return counts


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("files", nargs="*", help="Markdown files (default: the syntheses and the sheets)")
    parser.add_argument("--matplotlib", action="store_true", help="force the matplotlib fallback")
    parser.add_argument("--check", action="store_true", help="report what would change, write nothing")
    args = parser.parse_args(argv)
    files = [Path(f) if Path(f).is_absolute() else ROOT / f for f in args.files] or sorted(
        p for pattern in DEFAULT_SOURCES for p in ROOT.glob(pattern))
    engine = "matplotlib" if args.matplotlib else "auto"
    if engine == "auto" and not has_mmdc():
        print("ℹ️ mmdc (mermaid-cli) introuvable : rendu matplotlib.")
    pending = 0
    for path in files:
        if not path.exists():
            print(f"❌ {path} n'existe pas")
            return 1
        counts = process(path, engine=engine, check=args.check)
        if counts["blocks"]:
            rel = path.relative_to(ROOT) if path.is_relative_to(ROOT) else path
            print(f"{rel}: {counts['blocks']} bloc(s) Mermaid, {counts['wrapped']} à envelopper, "
                  f"{counts['rendered']} PNG à rendre" if args.check else
                  f"{rel}: {counts['blocks']} bloc(s) Mermaid, {counts['wrapped']} enveloppé(s), "
                  f"{counts['rendered']} PNG rendu(s)")
            pending += counts["wrapped"] + counts["rendered"]
    if args.check and pending:
        print(f"❌ {pending} changement(s) en attente : python tools/mermaid_png.py")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
