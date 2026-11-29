#!/usr/bin/env python
"""Precompute the latency grid of the B7 manipulation « taille de batch et threads » (used by Claude).

    python tools/chapters/precompute_chB7.py      # ≈ 1 min on a 2-core CPU, writes data/precomputed/chB7/latence_grille.json

The VGG 16-32-64 delivered by the MP5 solution (``wb.prod.reference_model``) is called directly (no HTTP), under
``torch.inference_mode()``, on random inputs of shape (batch, 3, 32, 32), for every batch size of BATCHES and every
number of threads of THREADS (``torch.set_num_threads``), WARMUP calls not measured, then N_CALLS timed calls
(``time.perf_counter``). The file keeps p50 and p95 (ms) of each cell, the throughput at p50 (images per second), the
number of cores of the machine and the versions. Run it on a quiet machine: another heavy process in parallel
spoils the p95. The notebook (B7.20, manipulation after the experiment) only reads these numbers; nothing is trained.
"""

from __future__ import annotations

import json
import os
import platform
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path[:0] = [str(ROOT / "src")]
OUT = ROOT / "data" / "precomputed" / "chB7"

BATCHES = (1, 2, 4, 8, 16, 32, 64)
THREADS = (1, 2, 4)
WARMUP, N_CALLS, SEED = 10, 100, 0


def main() -> int:
    import torch

    from wb import prod as wbp

    start = time.perf_counter()
    model, info = wbp.reference_model()
    g = torch.Generator().manual_seed(SEED)
    x_all = torch.randn(max(BATCHES), 3, 32, 32, generator=g)
    grid = {}
    kept = torch.get_num_threads()
    try:
        for threads in THREADS:
            torch.set_num_threads(threads)
            for batch in BATCHES:
                x = x_all[:batch]
                with torch.inference_mode():
                    ms = wbp.latencies(lambda: model(x), N_CALLS, WARMUP)
                p50, p95 = (float(v) for v in np.percentile(ms, [50, 95]))
                grid[f"{batch},{threads}"] = {"p50_ms": round(p50, 3), "p95_ms": round(p95, 3),
                                             "images_per_s": round(batch * 1000 / p50, 1)}
                print(f"batch {batch:3d}, threads {threads}: p50 {p50:7.2f} ms, p95 {p95:7.2f} ms, "
                      f"{batch * 1000 / p50:8.0f} images/s")
    finally:
        torch.set_num_threads(kept)
    record = {"batches": list(BATCHES), "threads": list(THREADS), "grid": grid,
              "model": f"VGG {'-'.join(map(str, info['config']['widths']))} (MP5, solution)",
              "calls": N_CALLS, "warmup": WARMUP, "cores": os.cpu_count(),
              "versions": {"python": platform.python_version(), "torch": torch.__version__},
              "seconds_to_compute": round(time.perf_counter() - start, 1)}
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / "latence_grille.json"
    path.write_text(json.dumps(record, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"written {path.relative_to(ROOT)} in {record['seconds_to_compute']} s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
