"""tools/mermaid_png.py: the Mermaid blocks of the syntheses and the sheets have a PNG next to them (A0-33)."""

import hashlib
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools"))

import mermaid_png as mp  # noqa: E402

FLOW = "flowchart LR\n    A[\"agent\"] -- \"action\" --> E[\"environnement\"]\n    E -- \"récompense\" --> A\n"
TREE = ("flowchart TD\n  ML[\"machine learning\"]\n  ML --> SUP[\"supervisé (labels)\"]\n  ML --> UNS\n"
        "  DL[\"deep learning<br/>en couches\"] -.-> SUP\n  SUP -->|\"une classe\"| CLF{\"classification\"}\n")


def _md(blocks):
    parts = ["# Titre", "", "## 1. Carte mentale", ""]
    for b in blocks:
        parts += ["```mermaid", b.rstrip("\n"), "```", "", "Du texte.", ""]
    return "\n".join(parts)


def test_find_blocks_reads_source_heading_and_wrapping(tmp_path):
    lines = _md([FLOW, TREE]).split("\n")
    blocks = mp.find_blocks(lines)
    assert [b["heading"] for b in blocks] == ["Carte mentale", "Carte mentale"]
    assert blocks[0]["source"] == FLOW.rstrip("\n") and not blocks[0]["wrapped"]
    assert mp.image_names(blocks) == ["mermaid_carte_mentale.png", "mermaid_carte_mentale_2.png"]
    wrapped = mp.wrap(lines, blocks[1], "mermaid_carte_mentale_2.png")
    again = mp.find_blocks(wrapped)
    assert again[1]["wrapped"] and again[1]["image"] == "figures/mermaid_carte_mentale_2.png"
    assert not again[0]["wrapped"]
    # a one-line caption « *À regarder : …* » between the image and the <details> keeps the block wrapped (V2)
    k = next(i for i, line in enumerate(wrapped) if line.startswith("<details><summary>" + mp.SUMMARY))
    captioned = wrapped[:k] + ["*À regarder : la carte du chapitre.*", ""] + wrapped[k:]
    assert mp.find_blocks(captioned)[1]["wrapped"]


def test_parse_flowchart_reads_nodes_edges_shapes_and_layers():
    g = mp.parse_flowchart(TREE)
    assert set(g["nodes"]) == {"ML", "SUP", "UNS", "DL", "CLF"}
    assert g["nodes"]["DL"]["label"] == "deep learning\nen couches" and g["nodes"]["CLF"]["shape"] == "diamond"
    assert ("SUP", "CLF", "une classe", False) in g["edges"] and ("DL", "SUP", "", True) in g["edges"]
    assert mp.layers_of(g) == [["ML", "DL"], ["SUP", "UNS"], ["CLF"]]
    cyc = mp.parse_flowchart(FLOW)
    assert ("A", "E", "action", False) in cyc["edges"] and len(mp.layers_of(cyc)) == 2       # the cycle is cut
    with pytest.raises(ValueError):
        mp.parse_flowchart("sequenceDiagram\n  A->>B: x")


def test_matplotlib_fallback_renders_every_real_block_deterministically(tmp_path):
    files = sorted(ROOT.glob("checkpoints/partie_*/05_synthese.md")) + [ROOT / "chapitres/ch01_introduction/01_fiche.md"]
    sources = [b["source"] for f in files for b in mp.find_blocks(f.read_text(encoding="utf-8").split("\n"))]
    assert len(sources) >= 9
    for k, source in enumerate(sources):
        mp.render_matplotlib(source, tmp_path / f"a{k}.png")
        mp.render_matplotlib(source, tmp_path / f"b{k}.png")
        assert (tmp_path / f"a{k}.png").read_bytes() == (tmp_path / f"b{k}.png").read_bytes(), f"block {k}"
        assert (tmp_path / f"a{k}.png").stat().st_size > 2000


def test_process_wraps_renders_and_is_idempotent(tmp_path, monkeypatch):
    calls = []

    def fake_render(source, out, engine="auto"):
        calls.append(out.name)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_bytes(b"png" + hashlib.sha256(source.encode()).digest()[:4])
        return "fake"

    monkeypatch.setattr(mp, "render", fake_render)
    md = tmp_path / "05_synthese.md"
    md.write_text(_md([FLOW, TREE]), encoding="utf-8")
    counts = mp.process(md, log=lambda *a: None)
    assert (counts["blocks"], counts["wrapped"], counts["rendered"]) == (2, 2, 2)
    text = md.read_text(encoding="utf-8")
    assert text.count("<details><summary>" + mp.SUMMARY) == 2 and text.count("</details>") == 2
    assert "![Schéma : Carte mentale (carte Mermaid rendue en image)](figures/mermaid_carte_mentale.png)" in text
    assert text.index("](figures/mermaid_carte_mentale.png)") < text.index("```mermaid")
    assert (tmp_path / "figures" / "mermaid_carte_mentale_2.png").exists()
    # a second run changes nothing; --check agrees
    before = text
    counts = mp.process(md, log=lambda *a: None)
    assert (counts["wrapped"], counts["rendered"]) == (0, 0) and md.read_text(encoding="utf-8") == before
    assert len(calls) == 2
    # an edited source is rendered again, the wrapping stays
    md.write_text(before.replace('"action"', '"geste"'), encoding="utf-8")
    assert mp.process(md, check=True, log=lambda *a: None)["rendered"] == 1
    counts = mp.process(md, log=lambda *a: None)
    assert (counts["wrapped"], counts["rendered"]) == (0, 1) and calls[-1] == "mermaid_carte_mentale.png"


def test_the_repository_is_up_to_date(capsys):
    """Every Mermaid block of the syntheses and the sheets is wrapped and has its PNG (run tools/mermaid_png.py)."""
    assert mp.main(["--check"]) == 0, capsys.readouterr().out


@pytest.mark.skipif(not mp.has_mmdc(), reason="mmdc (mermaid-cli) not installed")
def test_mmdc_rendering_is_deterministic(tmp_path):
    try:
        mp.render_mmdc(FLOW, tmp_path / "a.png")
    except RuntimeError as error:                 # a memory limit (prlimit --as) stops node's WebAssembly
        if "memory" in str(error).lower():
            pytest.skip(f"mmdc cannot run here: {str(error).splitlines()[-1][:80]}")
        raise
    mp.render_mmdc(FLOW, tmp_path / "b.png")
    assert (tmp_path / "a.png").read_bytes() == (tmp_path / "b.png").read_bytes()
