#!/usr/bin/env python
"""Precompute the « tokenizer sandbox » of chapter B2 (used by Claude; needs the Hugging Face Hub once).

    python tools/chapters/precompute_chB2.py      # a few seconds, writes data/precomputed/chB2/sandbox.json (< 10 KB)

The manipulation of the notebook (after the experiment of 🔮 B2.14) shows how three real tokenizers cut a few
sentences: the tokens as each tokenizer stores them (« Ġ », « ## », « ▁ » included), their count, the fertility
(tokens per word) and a price. The prepared sentences are tokenized here, once, with the frozen revisions of
``wb.text.TOKENIZERS``, so that the static fallback (the executed solutions, GitHub, a learner offline) needs no
download; the learner's own sentence is tokenized live when the tokenizers can be loaded. None of the sentences is
an exercise case: not the excerpts of B2.13 and B2.14, not « Noël à Paris » (✏️ B2.1).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from wb import text as wbtext  # noqa: E402

OUT = ROOT / "data" / "precomputed" / "chB2"
NAMES = {"gpt2": "GPT-2 (BPE octet)", "bert": "BERT uncased (WordPiece)", "e5": "multilingue (Unigram, XLM-R)"}
TEXTS = {
    "Holmes": "To Sherlock Holmes she is always the woman.",
    "Verne": "Phileas Fogg était l'un des membres les plus remarqués du Reform-Club.",
    "nombres": "En 1872, 12345678 + 87654321 = 99999999.",
    "emoji": "Bravo 👍🏽 ! On part demain 🚀🎉",
    "accents": "Été, œuvre, naïveté, anticonstitutionnellement.",
}


def main() -> int:
    toks = {name: wbtext.load_tokenizer(name) for name in NAMES}
    data = {"tokenizers": NAMES, "revisions": {n: wbtext.TOKENIZERS[n]["revision"] for n in NAMES}, "texts": {}}
    for label, text in TEXTS.items():
        row = {"text": text, "words": len(text.split()), "bytes": len(text.encode("utf-8")), "tokens": {}}
        for name, tok in toks.items():
            ids = tok(text, add_special_tokens=False)["input_ids"]
            row["tokens"][name] = tok.convert_ids_to_tokens(ids)
        data["texts"][label] = row
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / "sandbox.json"
    path.write_text(json.dumps(data, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    for label, row in data["texts"].items():
        print(label, {n: len(t) for n, t in row["tokens"].items()})
    print(f"written {path.relative_to(ROOT)} ({path.stat().st_size} bytes)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
