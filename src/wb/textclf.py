"""Short reviews labelled by rules, for the part « Classer des textes avec un petit encodeur » of bonus B2.

Quick reference
---------------
>>> train, test = reviews("train"), reviews("test")   # DataFrames: text, label (1 = positive), kind
>>> train.kind.value_counts()                         # 200 of each kind: simple, négation, mais, bien que
>>> stats = eval_stats(mylearn)                       # your eval_stats of B9, else the reference (one ℹ️ line)
>>> ref = reference_finetune()                        # the precomputed fine-tuning of the solution (no download)
>>> trainable_parameters(model)                       # parameters that will receive a gradient

The dataset is synthetic and has no external source: four sentence patterns, filled with nouns and adjectives
from fixed lists, and the label given by a rule (the sentiment of the main clause):

- ``simple``: « The food was great. » (the adjective);
- ``négation``: « The food was not great. » (the opposite of the adjective);
- ``mais``: « The food was great, but the service was awful. » (the clause after « but »);
- ``bien que``: « The service was awful, although the food was great. » (the clause before « although »).

In « mais » and « bien que » the two adjectives always disagree, so the order of the clauses alone decides nothing.
The test set uses **other adjectives** than the training set (four positive and four negative ones never seen in
training): a model is measured on what it generalizes, not on the words it memorized. Everything is frozen by
``SEED``: the same sentences on every machine.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from wb.core import repo_root

SEED = 2026
SIZES = {"train": 800, "test": 400}
KINDS = ("simple", "négation", "mais", "bien que")
KIND_LETTERS = dict(zip(KINDS, "ABCD"))
NOUNS = ("food", "service", "staff", "room", "view", "coffee", "bed", "music", "film", "plot", "ending", "acting",
         "battery", "screen", "camera", "delivery", "price", "location", "breakfast", "sound")
POSITIVE = {"train": ("great", "excellent", "wonderful", "delicious", "friendly", "perfect", "lovely", "superb"),
            "test": ("pleasant", "fantastic", "brilliant", "charming")}
NEGATIVE = {"train": ("awful", "terrible", "horrible", "rude", "dirty", "boring", "disappointing", "slow"),
            "test": ("bad", "poor", "dreadful", "noisy")}
PRECOMPUTED = Path("data") / "precomputed" / "chB2" / "finetune.json"


def _sentence(kind: str, label: int, nouns, good: str, bad: str) -> str:
    n1, n2 = nouns
    if kind == "simple":
        return f"The {n1} was {good if label else bad}."
    if kind == "négation":
        return f"The {n1} was not {bad if label else good}."
    first, second = (bad, good) if label else (good, bad)          # the second adjective carries the label
    if kind == "mais":
        return f"The {n1} was {first}, but the {n2} was {second}."
    return f"The {n2} was {second}, although the {n1} was {first}."


def review_rows(split: str) -> list[tuple[str, int, str]]:
    """``[(text, label, kind)]`` of a split (``"train"``: 800 sentences, ``"test"``: 400), the kinds in turn
    (simple, négation, mais, bien que), the labels drawn at random (frozen seed), no sentence twice."""
    if split not in SIZES:
        raise ValueError(f"split must be 'train' or 'test', got {split!r}")
    rng = np.random.default_rng([SEED, list(SIZES).index(split)])
    rows, seen = [], set()
    for i in range(SIZES[split]):
        kind = KINDS[i % len(KINDS)]
        while True:                                                 # every sentence of a split is different
            label = int(rng.integers(2))
            nouns = tuple(rng.choice(NOUNS, size=2, replace=False))
            good, bad = str(rng.choice(POSITIVE[split])), str(rng.choice(NEGATIVE[split]))
            text = _sentence(kind, label, nouns, good, bad)
            if text not in seen:
                break
        seen.add(text)
        rows.append((text, label, kind))
    return rows


def reviews(split: str):
    """The split as a pandas DataFrame with the columns ``text``, ``label`` (1 = positive, 0 = negative) and
    ``kind`` (one of ``KINDS``)."""
    import pandas as pd

    return pd.DataFrame(review_rows(split), columns=["text", "label", "kind"])


def eval_stats(mylearn=None, verbose: bool = True):
    """Your ``mylearn.eval_stats`` (bonus B9) when its ``bootstrap_ci`` and ``paired_bootstrap_diff`` answer, else the
    reference module, loaded under another name (``mylearn`` itself is never replaced). The two give the same numbers:
    the draws are prescribed by the contract of B9."""
    try:
        module = mylearn.eval_stats
        y = np.array([0, 1, 1, 0, 1])
        module.bootstrap_ci(lambda a, b: float(np.mean(a == b)), y, y, n_boot=5, seed=0)
        module.paired_bootstrap_diff(lambda a, b: float(np.mean(a == b)), y, y, 1 - y, n_boot=5, seed=0)
        return module
    except Exception:  # noqa: BLE001 - not written yet, missing, or a learner without B9: the reference
        from wb.impl import load_mylearn

        if verbose:
            print("ℹ️ Les intervalles viennent de la référence d'eval_stats (bonus B9) : ta version n'est pas encore "
                  "écrite ou ne répond pas. Elle donnerait les mêmes nombres.")
        return load_mylearn("ref", alias="mylearn_ref_eval_stats").eval_stats


def trainable_parameters(*modules) -> int:
    """The number of parameters with ``requires_grad`` in the given torch modules."""
    return int(sum(p.numel() for m in modules for p in m.parameters() if p.requires_grad))


def reference_finetune(root: str | Path | None = None) -> dict:
    """The fine-tuning of the solution, precomputed by ``tools/chapters/precompute_chB2_textclf.py`` (the recipe of
    📦 B2.33, seed 0): ``recipe``, ``accuracy_by_epoch`` (test accuracy before training, then after each epoch),
    ``accuracy_by_kind``, ``pred`` (the 400 test predictions of the final model, an int64 array), ``labels``, ``kinds``,
    ``seconds`` (training time on the machine that computed it) and ``frames`` (the 2D coordinates of the test
    sentences before training and after each epoch, for the animation of the sheet)."""
    path = Path(root or repo_root()) / PRECOMPUTED
    data = json.loads(path.read_text(encoding="utf-8"))
    data["pred"] = np.array(data["pred"], dtype=np.int64)
    return data
