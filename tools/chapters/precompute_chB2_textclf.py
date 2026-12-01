#!/usr/bin/env python
"""Precompute the fine-tuning of part F of chapter B2 (used by Claude; all-MiniLM-L6-v2 in the Hub cache).

    python tools/chapters/precompute_chB2_textclf.py              # ≈ 1 min on 2 cores: data/precomputed/chB2/finetune.json
    python tools/chapters/precompute_chB2_textclf.py --seeds 0 1 2 --no-write   # calibration over seeds

The recipe is the one of the solution of 📦 B2.33 (``finetune``, below, is the same code): a copy of MiniLM, every
weight frozen except the last block, a linear head on the mean pooling, AdamW (3e-4 for the block, 1e-3 for the
head), 8 epochs of 800 sentences by batches of 32. What is written (< 100 KB):

- the test accuracy after each epoch, the training time, the predictions of the final model on the 400 test
  sentences (the 🔮 B2.34 and the 📈 B2.35 judge these predictions, so that everybody reads the same experiment);
- ``frames``: for epoch 0 (the encoder as downloaded) to epoch 8, the 2D coordinates of the test sentences, for the
  animation of the sheet (``figures_chB2.py``): x = the direction of the final head (w₁ − w₀, normalized), y = the
  first principal direction of what remains, both fixed for all the frames.
"""

from __future__ import annotations

import argparse
import copy
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from wb import text as wbtext  # noqa: E402
from wb import textclf  # noqa: E402

OUT = ROOT / textclf.PRECOMPUTED
RECIPE = {"epochs": 8, "lr_block": 3e-4, "lr_head": 1e-3, "batch_size": 32}


def mean_pool(model, tok, texts):
    import torch

    batch = tok(list(texts), padding=True, return_tensors="pt")
    h = model(**batch).last_hidden_state
    m = batch["attention_mask"].unsqueeze(-1).to(h.dtype)
    return (h * m).sum(dim=1) / m.sum(dim=1)


def pooled(model, tok, texts, batch_size=64):
    import torch

    model.eval()
    with torch.inference_mode():
        return torch.cat([mean_pool(model, tok, texts[i:i + batch_size])
                          for i in range(0, len(texts), batch_size)]).numpy()


def finetune(model, tok, texts, labels, epochs=8, lr_block=3e-4, lr_head=1e-3, batch_size=32, seed=0,
             on_epoch=None):
    """The solution of 📦 B2.33: (fine-tuned copy of model, head)."""
    import torch
    from torch import nn

    model = copy.deepcopy(model)
    for p in model.parameters():
        p.requires_grad_(False)
    block = model.encoder.layer[-1]
    for p in block.parameters():
        p.requires_grad_(True)
    torch.manual_seed(seed)
    head = nn.Linear(model.config.hidden_size, 2)
    opt = torch.optim.AdamW([{"params": block.parameters(), "lr": lr_block},
                             {"params": head.parameters(), "lr": lr_head}])
    y = torch.as_tensor(np.asarray(labels), dtype=torch.long)
    texts = list(texts)
    if on_epoch:
        on_epoch(0, model, head)
    for epoch in range(epochs):
        model.train()
        order = np.random.default_rng(seed + epoch).permutation(len(texts))
        for start in range(0, len(order), batch_size):
            idx = order[start:start + batch_size]
            logits = head(mean_pool(model, tok, [texts[i] for i in idx]))
            loss = nn.functional.cross_entropy(logits, y[idx])
            opt.zero_grad()
            loss.backward()
            opt.step()
        if on_epoch:
            on_epoch(epoch + 1, model, head)
    model.eval()
    return model, head


def predict(model, head, tok, texts, batch_size=64):
    import torch

    model.eval()
    with torch.inference_mode():
        return head(torch.as_tensor(pooled(model, tok, list(texts), batch_size))).argmax(dim=1).numpy()


def run(seed: int, keep_frames: bool):
    import torch

    torch.set_num_threads(2)
    sm = wbtext.load_sentence_model("minilm")
    train, test = textclf.reviews("train"), textclf.reviews("test")
    feats, accs = [], []

    def on_epoch(epoch, model, head):
        z = pooled(model, sm.tokenizer, list(test.text))
        with torch.inference_mode():
            pred = head(torch.as_tensor(z)).argmax(dim=1).numpy()
        accs.append(float(np.mean(pred == test.label.to_numpy())))
        if keep_frames:
            feats.append(z)

    start = time.perf_counter()
    model, head = finetune(sm.model, sm.tokenizer, train.text, train.label, seed=seed, on_epoch=on_epoch, **RECIPE)
    seconds = time.perf_counter() - start
    pred = predict(model, head, sm.tokenizer, test.text)
    by_kind = {k: float(np.mean(pred[test.kind == k] == test.label[test.kind == k])) for k in textclf.KINDS}
    return model, head, pred, accs, seconds, by_kind, feats


def frames_2d(feats, head):
    w = (head.weight[1] - head.weight[0]).detach().numpy().astype(float)
    x_axis = w / np.linalg.norm(w)
    stacked = np.concatenate(feats)
    mean = stacked.mean(axis=0)
    rest = (stacked - mean) - np.outer((stacked - mean) @ x_axis, x_axis)
    y_axis = np.linalg.svd(rest, full_matrices=False)[2][0]
    return [np.round(np.stack([(f - mean) @ x_axis, (f - mean) @ y_axis], axis=1), 3).tolist() for f in feats]


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", type=int, nargs="+", default=[0])
    parser.add_argument("--no-write", action="store_true")
    args = parser.parse_args()
    test = textclf.reviews("test")
    for seed in args.seeds:
        keep = seed == args.seeds[0] and not args.no_write
        model, head, pred, accs, seconds, by_kind, feats = run(seed, keep)
        print(f"seed {seed}: accuracy by epoch {[round(a, 4) for a in accs]}, {seconds:.1f} s, by kind "
              f"{ {k: round(v, 3) for k, v in by_kind.items()} }")
        if keep:
            data = {"model": wbtext.SENTENCE_MODELS["minilm"]["repo"],
                    "revision": wbtext.SENTENCE_MODELS["minilm"]["revision"], "seed": seed, "recipe": RECIPE,
                    "accuracy_by_epoch": [round(a, 4) for a in accs], "seconds": round(seconds, 1),
                    "accuracy_by_kind": {k: round(v, 4) for k, v in by_kind.items()},
                    "pred": pred.astype(int).tolist(), "labels": test.label.astype(int).tolist(),
                    "kinds": test.kind.tolist(), "frames": frames_2d(feats, head)}
            OUT.parent.mkdir(parents=True, exist_ok=True)
            OUT.write_text(json.dumps(data, ensure_ascii=False) + "\n", encoding="utf-8")
            print(f"written {OUT.relative_to(ROOT)} ({OUT.stat().st_size // 1000} KB)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
