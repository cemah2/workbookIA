#!/usr/bin/env python
"""Precompute the validation curves of the manipulation « learning rate × nombre d'arbres » of chapter 14 (used by Claude).

    python tools/chapters/precompute_ch14.py      # ≈ 2 min on a 2-core CPU, writes data/precomputed/ch14/

The deliveries of part E (``wb.tabular_data.make_deliveries(30_000, seed=1430)``, the split of the notebook: 10 000
validation deliveries, ``random_state=42``, stratified): one ``HistGradientBoostingClassifier`` per learning rate,
default trees (31 leaves at most), native categorical features, **no** early stopping, ``max_iter=N_TREES``; after
each tree, the validation log-loss (``staged_predict_proba``). The notebook draws the map and the curves from this
file only (a redraw never trains anything, VISUELS §5), and figures_ch14.py draws the figure of the sheet from it.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path[:0] = [str(ROOT / "src")]
OUT = ROOT / "data" / "precomputed" / "ch14"

LEARNING_RATES = [0.01, 0.02, 0.03, 0.05, 0.07, 0.1, 0.15, 0.2, 0.3, 0.5, 0.7, 1.0]
N_TREES = 1500


def split():
    """The deliveries of part E and their split (the same lines as the notebook)."""
    from sklearn.model_selection import train_test_split

    from wb.tabular_data import make_deliveries

    X, y = make_deliveries(30_000, seed=1430)
    return train_test_split(X, y, test_size=10_000, random_state=42, stratify=y)


def main() -> int:
    import sklearn
    from sklearn.ensemble import HistGradientBoostingClassifier

    X_train, X_val, y_train, y_val = split()
    curves = np.zeros((len(LEARNING_RATES), N_TREES), dtype=np.float32)
    eps = 1e-15
    for k, lr in enumerate(LEARNING_RATES):
        model = HistGradientBoostingClassifier(learning_rate=lr, max_iter=N_TREES, early_stopping=False,
                                               random_state=0).fit(X_train, y_train)
        for m, proba in enumerate(model.staged_predict_proba(X_val)):
            p = np.clip(proba[:, 1], eps, 1 - eps)
            curves[k, m] = -np.mean(y_val * np.log(p) + (1 - y_val) * np.log(1 - p))
        best = int(np.argmin(curves[k]))
        print(f"learning rate {lr:<5} best validation log-loss {curves[k, best]:.4f} at {best + 1} trees, "
              f"{curves[k, -1]:.4f} after {N_TREES}", flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(OUT / "lr_arbres.npz", learning_rates=np.array(LEARNING_RATES), curves=curves)
    meta = {"data": "wb.tabular_data.make_deliveries(30_000, seed=1430), validation 10 000 (random_state=42, stratified)",
            "model": "HistGradientBoostingClassifier(learning_rate=lr, max_iter=1500, early_stopping=False, random_state=0)",
            "metric": "validation log-loss after each tree", "scikit-learn": sklearn.__version__}
    (OUT / "lr_arbres.json").write_text(json.dumps(meta, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print("✅", OUT / "lr_arbres.npz", f"{(OUT / 'lr_arbres.npz').stat().st_size / 1024:.0f} ko")
    return 0


if __name__ == "__main__":
    sys.exit(main())
