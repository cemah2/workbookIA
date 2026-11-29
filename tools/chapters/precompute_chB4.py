#!/usr/bin/env python
"""Precompute the data of the two manipulations of chapter B4 (used by Claude).

    python tools/chapters/precompute_chB4.py              # both files (≈ 6 min the first time, 2 cores)
    python tools/chapters/precompute_chB4.py decoding     # only data/precomputed/chB4/decoding.json
    python tools/chapters/precompute_chB4.py chunking     # only data/precomputed/chB4/chunking.json

- ``decoding.json`` (🎛️ after the 🔮 B4.13): the next-token logits of SmolLM2-135M-Instruct (the model of part A, at
  its frozen revision, float32) after a raw text prompt that is not the one of B4.13, restricted to its 12 000 most
  probable tokens (the share of the probability left out is written in the file), and five continuations of 10
  tokens drawn for each setting of the grid (temperature, top-k, top-p) over the **whole** vocabulary with the
  filtering of ``wb.widgets.decode_distribution``.
- ``chunking.json`` (🎛️ after B4.20): recall@5 and MRR of BM25, of the dense search (all-MiniLM-L6-v2) and of the
  hybrid search (RRF of the first 20 of both, k = 60) on the 30 annotated questions of Holmes, for a grid of chunk
  sizes (words) and overlaps, with the reference implementations of ``wb.rag`` (not the learner's library); also the
  number of chunks, the questions whose evidence no chunk contains whole, the share of chunks that MiniLM truncates
  at 256 tokens, and the words shown to the model with k = 5.

Both files are small and versioned: the notebook never generates nor embeds in these cells (FAST_MODE budget). The
embeddings are cached under data/downloads/embeddings (``wb.text.passage_embeddings``).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

OUT = ROOT / "data" / "precomputed" / "chB4"

# --- decoding ---------------------------------------------------------------------------------------------------
PROMPT_D = "After dinner, Sherlock Holmes picked up his violin and"
TEMPERATURES = [0.3, 0.7, 1.0, 1.5]
TOP_KS = [1, 5, 50, None]
TOP_PS = [0.5, 0.9, 1.0]
N_SAMPLES, LENGTH, KEEP = 5, 10, 12000

# --- chunking ---------------------------------------------------------------------------------------------------
SIZES = [50, 100, 200, 400, 800]          # words
OVERLAPS = [0, 25, 50]                    # percent of the chunk size
K, DEPTH = 5, 20


def shown(token: str) -> str:
    text = token.replace("\n", "↵").strip()
    return text if text else repr(token)


def decoding() -> None:
    import torch

    from wb import llm as wbllm
    from wb.widgets import decode_distribution

    torch.set_num_threads(2)
    lm = wbllm.load_llm("smollm2")
    tok, model = lm.tokenizer, lm.model
    ids = torch.tensor([lm.prompt_ids(PROMPT_D, chat=False)])
    with torch.inference_mode():
        logits = model(ids).logits[0, -1].double().numpy()
    order = np.argsort(-logits, kind="stable")[:KEEP]
    full = np.exp(logits / 1.5 - (logits / 1.5).max())
    left_out = 1 - full[order].sum() / full.sum()               # the share of p left out, at the highest T
    samples = {}
    for T in TEMPERATURES:
        for k in TOP_KS:
            for p in TOP_PS:
                rng = np.random.default_rng(2413)               # the same draws for the same settings
                texts = []
                for _ in range(N_SAMPLES):
                    seq = ids.clone()
                    past = None
                    with torch.inference_mode():
                        step = seq
                        for _ in range(LENGTH):
                            out = model(step, past_key_values=past, use_cache=True)
                            past = out.past_key_values
                            row = out.logits[0, -1].double().numpy()
                            nxt = int(rng.choice(len(row), p=decode_distribution(row, T, k, p)["p"]))
                            step = torch.tensor([[nxt]])
                            seq = torch.cat([seq, step], dim=1)
                    texts.append("…" + tok.decode(seq[0, ids.shape[1]:]).replace("\n", " "))
                samples[json.dumps([T, k, p])] = texts
    data = {"model": f"{lm.repo} @ {lm.revision[:7]}", "prompt": PROMPT_D,
            "kept": KEEP, "left_out_at_T_1.5": round(float(left_out), 5),
            "vocab": [shown(tok.decode([int(i)])) for i in order],
            "logits": [round(float(logits[i]), 2) for i in order], "samples": samples}
    path = OUT / "decoding.json"
    path.write_text(json.dumps(data, ensure_ascii=False, indent=0) + "\n", encoding="utf-8")
    print(f"✅ {path.relative_to(ROOT)}: {len(samples)} settings, {path.stat().st_size / 1000:.0f} kB, "
          f"p left out at T = 1.5: {left_out:.2e}")


def chunking() -> None:
    import torch

    from wb import rag as wbrag
    from wb import text as wbtext

    torch.set_num_threads(2)
    sm = wbtext.load_sentence_model("minilm")
    qa = wbrag.load_qa("holmes")
    rows = []
    for size in SIZES:
        for pct in OVERLAPS:
            overlap = size * pct // 100
            chunks, _ = wbrag.reference_chunks("holmes", size, overlap)
            index = wbrag.ReferenceIndex(chunks, sm, subset=f"b4-holmes-{size}-{overlap}", verbose=False)
            n_tokens = [len(sm.tokenizer(c, add_special_tokens=True)["input_ids"]) for c in chunks]
            truncated = float(np.mean([n > sm.max_length for n in n_tokens]))
            result = {"size": size, "overlap_pct": pct, "overlap": overlap, "n_chunks": len(chunks),
                      "truncated": round(truncated, 4), "words_k5": K * size, "lost": 0}
            per = {"bm25": [], "dense": [], "hybrid": []}
            for item in qa:
                relevant = wbrag.relevant_ids(chunks, item)
                result["lost"] += not relevant
                for method in per:
                    ranking = index.search(item["question"], method, DEPTH)
                    rank = next((r for r, i in enumerate(ranking, start=1) if i in relevant), None)
                    per[method].append(rank)
            for method, ranks in per.items():
                result[method] = {"recall@5": round(float(np.mean([r is not None and r <= K for r in ranks])), 4),
                                  "mrr": round(float(np.mean([1 / r if r else 0.0 for r in ranks])), 4)}
            rows.append(result)
            print(f"  {size:4} mots, recouvrement {pct:2} % : {len(chunks):5} chunks, perdues {result['lost']:2}, "
                  f"tronqués {100 * truncated:5.1f} %, recall@5 BM25 {result['bm25']['recall@5']:.3f} · dense "
                  f"{result['dense']['recall@5']:.3f} · hybride {result['hybrid']['recall@5']:.3f}", flush=True)
    data = {"corpus": "Holmes, 12 nouvelles, découpage en mots (wb.rag.reference_chunks)",
            "questions": len(qa), "k": K, "depth": DEPTH, "dense_model": f"{sm.repo} @ {sm.revision[:7]}",
            "max_length": sm.max_length, "sizes": SIZES, "overlaps_pct": OVERLAPS, "rows": rows}
    path = OUT / "chunking.json"
    path.write_text(json.dumps(data, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(f"✅ {path.relative_to(ROOT)}: {len(rows)} réglages, {path.stat().st_size / 1000:.0f} kB")


def main(argv: list[str]) -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    which = argv or ["decoding", "chunking"]
    if "decoding" in which:
        decoding()
    if "chunking" in which:
        chunking()
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
