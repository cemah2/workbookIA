#!/usr/bin/env python
"""Precompute the data of the decoding manipulation of chapter B3 (used by Claude).

    python tools/chapters/precompute_chB3.py      # ≈ 3 min the first time (trains the reference mini-GPT once)

The 🎛️ cell that follows the 🔮 B3.22 shows `wb.widgets.decoding_explorer` on the mini-GPT of B3.20 (the reference
one of `wb.gpt`, trained with the recipe of B3.20 in fast mode, seed `wbgpt.SEED`): the next-character logits after
a prompt of Holmes, and five continuations of 45 characters drawn for each setting of the grid (temperature, top-k,
top-p), with the filtering of `wb.widgets.decode_distribution`. Writes `data/precomputed/chB3/decoding.json` (a few
kB, versioned): the notebook never samples nor trains in the cell (FAST_MODE budget).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from wb import gpt as wbgpt  # noqa: E402
from wb.widgets import decode_distribution  # noqa: E402

OUT = ROOT / "data" / "precomputed" / "chB3" / "decoding.json"
PROMPT = "Sherlock Holmes looked at me and th"
TEMPERATURES = [0.2, 0.7, 1.0, 2.0]
TOP_KS = [1, 5, 20, None]
TOP_PS = [0.5, 0.9, 1.0]
N_SAMPLES, LENGTH = 5, 45


def shown(ch: str) -> str:
    return {" ": "␣", "\n": "↵"}.get(ch, ch)


def main() -> int:
    torch.set_num_threads(2)
    model, _ = wbgpt.reference_model(fast=True)
    data = wbgpt.char_data("holmes")
    stoi, itos = data.stoi, data.itos
    ids = torch.tensor([[stoi[c] for c in PROMPT]])
    with torch.no_grad():
        logits = model(ids)[0, -1].double().numpy()
    samples = {}
    for T in TEMPERATURES:
        for k in TOP_KS:
            for p in TOP_PS:
                rng = np.random.default_rng(2322)              # the same draws for the same settings
                seqs = ids.repeat(N_SAMPLES, 1)
                with torch.no_grad():
                    for _ in range(LENGTH):
                        last = model(seqs[:, -model.block_size:])[:, -1].double().numpy()
                        nxt = [rng.choice(len(row), p=decode_distribution(row, T, k, p)["p"]) for row in last]
                        seqs = torch.cat([seqs, torch.tensor(nxt)[:, None]], dim=1)
                texts = ["…th" + "".join(itos[i] for i in row[len(PROMPT):].tolist()).replace("\n", " ")
                         for row in seqs]
                samples[json.dumps([T, k, p])] = texts
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps({"prompt": PROMPT, "vocab": [shown(c) for c in itos],
                               "logits": [round(float(v), 4) for v in logits], "samples": samples},
                              ensure_ascii=False, indent=0) + "\n", encoding="utf-8")
    print(f"✅ {OUT.relative_to(ROOT)}: {len(samples)} settings, {OUT.stat().st_size / 1000:.0f} kB")
    return 0


if __name__ == "__main__":
    sys.exit(main())
