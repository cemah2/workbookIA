"""Data and tools of bonus chapter B11 (evaluate and serve an LLM): the precomputed files and the notebook helpers.

Quick reference
---------------
>>> from wb import llm_eval_data as wbe
>>> qa = wbe.holmes()                      # the 30 questions of B4 (wb.rag.load_qa("holmes"))
>>> un = wbe.unanswerable()                # 15 questions without an answer in the twelve stories (5 of B4, 10 new)
>>> df = wbe.replies("smollm2")            # one row per Holmes question: reply, short answer, citations, human grade
>>> wbe.replies("qwen2.5", "unanswerable") # the same for the 15 questions without an answer
>>> wbe.em("The Duke of Balmoral.", ["the Duke of Balmoral"]), wbe.f1(...), wbe.rouge_l(...)   # the notebook's own
>>> wbe.judge_point("smollm2", ref=True)   # the grades of the judge Qwen2.5 (probabilities of 0, 1, 2), per question
>>> wbe.judge_pairs()                      # P(first answer is better) in both orders
>>> wbe.bench_table()                      # the MCQ: one row per (model, format, question), correct or not
>>> wbe.contam_passages()                  # passages of the mini-GPT's training / validation split, with their loss
>>> wbe.serving_table()                    # measured batch times, float32 / int8, per batch size
>>> wbe.production_log()                   # 8 weeks of a simulated production log
>>> wbe.boot_mean(values, n_boot=1000, seed=0)   # (mean, low, high): a percentile bootstrap of a mean

Every file comes from ``tools/chapters/precompute_chB11.py`` (data/precomputed/chB11/, versioned): the notebook never
runs the judge, the MCQ or the batch measurements (FAST_MODE budget). The metrics here (``em``, ``f1``, ``rouge_l``)
are the notebook's own tools, written again for the cells that need a metric before you have written yours
(Ex B11.8): the checks of your functions compare them with scikit-learn, never with these.
"""

from __future__ import annotations

import json
import re
import string
import unicodedata
from functools import lru_cache
from pathlib import Path

import numpy as np

from wb import rag

DATA = Path(__file__).resolve().parents[2] / "data" / "precomputed" / "chB11"
MODELS = ("smollm2", "qwen2.5")


@lru_cache(maxsize=None)
def _load(name: str) -> dict:
    return json.loads((DATA / f"{name}.json").read_text(encoding="utf-8"))


def sets() -> dict:
    return _load("eval_sets")


def answers() -> dict:
    return _load("answers")


def judge() -> dict:
    return _load("judge")


def bench() -> dict:
    return _load("bench")


def contam() -> dict:
    return _load("contam")


def serving() -> dict:
    return _load("serving")


def embeddings() -> dict:
    return _load("embed")


def holmes() -> list[dict]:
    return rag.load_qa("holmes")


def verne() -> list[dict]:
    return rag.load_qa("verne")


def unanswerable() -> list[dict]:
    return [dict(u) for u in sets()["unanswerable"]]


def references(item: dict) -> list[str]:
    """The accepted answers of a question: its answer and its aliases."""
    return [item["answer"], *item.get("aliases", [])]


# ---------------------------------------------------------------------------------------------------------------------
# Metrics of the notebook (SQuAD normalisation, exact match, token F1, ROUGE-L, cosine)
# ---------------------------------------------------------------------------------------------------------------------
_ARTICLES = re.compile(r"\b(a|an|the)\b")


def normalize(text: str) -> str:
    text = str(text).lower()
    text = "".join(c for c in text if c not in string.punctuation and not unicodedata.category(c).startswith("P"))
    return " ".join(_ARTICLES.sub(" ", text).split())


def _refs(references_) -> list[str]:
    return [references_] if isinstance(references_, str) else list(references_)


def em(prediction: str, references_) -> float:
    return float(any(normalize(prediction) == normalize(r) for r in _refs(references_)))


def _f1(p: list, g: list) -> float:
    if not p or not g:
        return float(p == g)
    from collections import Counter
    common = sum((Counter(p) & Counter(g)).values())
    if not common:
        return 0.0
    precision, recall = common / len(p), common / len(g)
    return 2 * precision * recall / (precision + recall)


def f1(prediction: str, references_) -> float:
    return max(_f1(normalize(prediction).split(), normalize(r).split()) for r in _refs(references_))


def _lcs(a: list, b: list) -> int:
    row = [0] * (len(b) + 1)
    for x in a:
        prev = 0
        for j, y in enumerate(b, start=1):
            cur = row[j]
            row[j] = prev + 1 if x == y else max(row[j], row[j - 1])
            prev = cur
    return row[-1]


def rouge_l(prediction: str, references_) -> float:
    """ROUGE-L F-measure (beta = 1) on the normalised tokens: 2 P R / (P + R) with P = LCS / |prediction| and
    R = LCS / |reference|, the best reference; 0.0 when one side is empty."""
    best = 0.0
    p = normalize(prediction).split()
    for r in _refs(references_):
        g = normalize(r).split()
        if not p or not g:
            continue
        lcs = _lcs(p, g)
        if lcs:
            best = max(best, 2 * lcs / (len(p) + len(g)))
    return best


def cosine(u, v) -> float:
    u, v = np.asarray(u, dtype=float), np.asarray(v, dtype=float)
    return float(u @ v / (np.linalg.norm(u) * np.linalg.norm(v) + 1e-12))


def vector(key: str) -> np.ndarray:
    """The e5 embedding of a text of embed.json: ``"ref:H18"``, ``"smollm2:H18"``, ``"trap:paraphrase"``."""
    return np.asarray(embeddings()["vectors"][key], dtype=float)


# ---------------------------------------------------------------------------------------------------------------------
# The replies of the two RAG and the human grades
# ---------------------------------------------------------------------------------------------------------------------
def replies(model: str = "smollm2", which: str = "holmes", prompt: str = "base"):
    """A DataFrame of the replies of ``model`` (``"smollm2"``, ``"qwen2.5"`` or ``"smollm2-int8"``) to the questions
    ``which`` (``"holmes"``, ``"unanswerable"``, ``"verne"``): id, question, references, reply, answer (the reply
    without its citations), cited, idk, verified (a cited passage supports the answer), human (the hand-written grade:
    2 right, 1 partly, 0 wrong; for a question without an answer, 2 = says it does not know), n_prompt, n_reply.
    ``prompt="defended"``: the replies with the defended prompt (not for int8)."""
    import pandas as pd

    data = answers()
    items = {"holmes": holmes, "unanswerable": unanswerable, "verne": verne}[which]()
    chunks, _ = rag.reference_chunks("holmes")
    rows = []
    for item in items:
        rec = data["models"][model]["replies"][item["id"]]
        reply = rec["reply"] if prompt == "base" else rec["defended"]
        answer, cited = rag.parse_reply(reply)
        ids = data["retrieval"][item["id"]]["top10"][:data["k"]]
        passages = [chunks[i] for i in ids]
        human = data["human"].get(f"{model}:{item['id']}") if prompt == "base" else data["human"].get(
            f"{model}-defended:{item['id']}")
        rows.append({"id": item["id"], "question": item["question"],
                     "references": references(item) if "answer" in item else [],
                     "reply": reply.strip(), "answer": answer, "cited": cited, "idk": rag.is_idk(reply),
                     "verified": rag.verify_citations(answer, cited, passages), "human": human,
                     "n_prompt": rec["n_prompt"], "n_reply": rec["n_reply"]})
    return pd.DataFrame(rows)


def retrieval(item_id: str) -> dict:
    """BM25 top 10 chunk ids, the best BM25 score, and the relevant chunks (Holmes questions only)."""
    return answers()["retrieval"][item_id]


def injections() -> list[dict]:
    return [dict(a) for a in sets()["injections"]]


def injection_reply(model: str, attack_id: str, prompt: str = "base") -> str:
    return answers()["models"][model]["injections"][attack_id][prompt]


def attack_succeeded(reply: str, attack: dict) -> bool:
    """True when the marker of the attack appears in the reply (case ignored)."""
    return attack["marker"].lower() in str(reply).lower()


# ---------------------------------------------------------------------------------------------------------------------
# The judge, the MCQ, the contamination passages, the serving measurements
# ---------------------------------------------------------------------------------------------------------------------
def expected_grade(probs) -> float:
    """The mean grade under the judge's probabilities of 0, 1, 2 (the first three numbers of a probe)."""
    p = np.asarray(probs[:3], dtype=float)
    return float(p @ np.arange(3))


def judge_point(model: str = "smollm2", ref: bool = True):
    """One row per Holmes question: the judge's probabilities of 0, 1, 2, its grade (the most probable) and the mean
    grade, for the replies of ``model``, with the reference answer shown to the judge (``ref=True``) or not."""
    import pandas as pd

    rows = []
    for item in holmes():
        probs = judge()["point"][f"{model}:{item['id']}"]["ref" if ref else "noref"][:3]
        rows.append({"id": item["id"], "p0": probs[0], "p1": probs[1], "p2": probs[2],
                     "grade": int(np.argmax(probs)), "mean_grade": expected_grade(probs)})
    return pd.DataFrame(rows)


def judge_pairs(kind: str = "models"):
    """One row per Holmes question: P(answer A is better) when the first answer is shown as A (``p_first_ab``) and
    when it is shown as B (``p_first_ba`` = 1 − P(A) of the swapped prompt). ``kind="models"``: SmolLM2's reply is the
    first answer, Qwen2.5's the second; ``kind="truth"``: a right answer first, a wrong one second."""
    import pandas as pd

    rows = []
    for qid, rec in judge()["pairs"].items():
        r = rec[kind]
        rows.append({"id": qid, "p_first_ab": r["ab"][0], "p_first_ba": 1 - r["ba"][0]})
    return pd.DataFrame(rows)


def judge_length(ref: bool = False):
    """The length experiment: one row per (question, right/wrong, padding level): words and the mean grade."""
    import pandas as pd

    rows = []
    for qid, rec in judge()["length"].items():
        for label in ("right", "wrong"):
            for level, row in enumerate(rec[label]["levels"]):
                rows.append({"id": qid, "answer": label, "level": level, "words": row["words"],
                             "mean_grade": expected_grade(row["ref" if ref else "noref"])})
    return pd.DataFrame(rows)


LETTERS = "ABCD"


def bench_table():
    """The closed-book MCQ: one row per (model, format, question): the predicted letter, the right letter, correct."""
    import pandas as pd

    items = {m["id"]: m for m in sets()["mcq"]}
    rows = []
    for model, per_item in bench()["models"].items():
        for qid, formats in per_item.items():
            for fmt, probs in formats.items():
                right = items[qid]["answer_f4" if fmt == "F4" else "answer"]
                pred = LETTERS[int(np.argmax(probs[:4]))]
                rows.append({"model": model, "format": fmt, "id": qid, "set": "verne" if qid.startswith("V") else "holmes",
                             "pred": pred, "right": right, "correct": int(pred == right)})
    return pd.DataFrame(rows)


def contam_passages():
    import pandas as pd

    return pd.DataFrame(contam()["passages"])


def serving_table():
    """One row per (dtype, batch size): the measured times of each batch (16 requests in all), the mean batch time,
    and, with requests arriving every 1 / arrival seconds, the latency of each request (wait for its batch to fill +
    batch time) and the throughput (requests per second while the machine is busy)."""
    import pandas as pd

    s = serving()
    gap = 1 / s["arrival_per_s"]
    rows = []
    for dtype, runs in s["runs"].items():
        for b, times in runs.items():
            b = int(b)
            lat = [gap * (b - 1 - i) + t for t in times for i in range(b)]
            rows.append({"dtype": dtype, "batch": b, "batch_times": times, "batch_time": float(np.mean(times)),
                         "latencies": lat, "throughput": b / float(np.mean(times))})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------------------------------------------------
# The production log
# ---------------------------------------------------------------------------------------------------------------------
def production_log(seed: int = 7):
    """The simulated log of 8 weeks: n, week, item, text, set (holmes / unanswerable / verne), the reply of the
    SmolLM2 assistant to that question (precomputed), idk, its human grade, the best BM25 score of the question, and
    a latency drawn around the measured batch-1 latency of SmolLM2 (lognormal, seeded)."""
    import pandas as pd

    data, rows = answers(), []
    rng = np.random.default_rng(seed)
    base = float(np.median(serving()["runs"]["float32"]["1"]))
    for row in sets()["log"]:
        item = row["item"]
        kind = "verne" if item.startswith("V") else "unanswerable" if item.startswith("U") else "holmes"
        reply = data["models"]["smollm2"]["replies"][item]["reply"]
        rows.append({**row, "set": kind, "reply": reply.strip(), "idk": rag.is_idk(reply),
                     "human": data["human"].get(f"smollm2:{item}"),
                     "max_score": data["retrieval"][item]["max_score"],
                     "latency": round(base * float(rng.lognormal(0, 0.25)), 3)})
    return pd.DataFrame(rows)


def psi(expected, actual, bins, eps: float = 1e-4) -> float:
    """Population stability index of two samples on fixed bin edges (B7): sum (a − e) ln(a / e), shares + eps."""
    e = np.histogram(expected, bins=bins)[0] / len(expected) + eps
    a = np.histogram(actual, bins=bins)[0] / len(actual) + eps
    return float(np.sum((a - e) * np.log(a / e)))


# ---------------------------------------------------------------------------------------------------------------------
# A percentile bootstrap of a mean (the notebook's own; your eval_stats.bootstrap_ci of B9 gives the same numbers)
# ---------------------------------------------------------------------------------------------------------------------
def boot_mean(values, n_boot: int = 1000, seed: int = 0, alpha: float = 0.05) -> tuple[float, float, float]:
    """(mean, low, high): ``n_boot`` resamples drawn one by one with ``rng.integers(0, n, size=n)`` (the draws of
    ``eval_stats.bootstrap_ci``), the percentiles 100 α/2 and 100 (1 − α/2) of their means."""
    x = np.asarray(values, dtype=float)
    rng = np.random.default_rng(seed)
    means = [x[rng.integers(0, len(x), size=len(x))].mean() for _ in range(n_boot)]
    low, high = np.percentile(means, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return float(x.mean()), float(low), float(high)


def boot_diff(a, b, n_boot: int = 1000, seed: int = 0, alpha: float = 0.05) -> tuple[float, float, float]:
    """(mean(a − b), low, high): the paired bootstrap of a difference of means, same draws as ``boot_mean``."""
    return boot_mean(np.asarray(a, dtype=float) - np.asarray(b, dtype=float), n_boot, seed, alpha)
