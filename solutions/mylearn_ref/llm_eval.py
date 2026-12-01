"""Evaluating a language model — mylearn, chapter B11 (Évaluer et servir un LLM).

Score a short generated answer against its references (exact match, token F1), measure how
well two graders agree (a model used as a judge and a human), find the test texts that a
training corpus already contains (n-gram overlap: contamination), and summarise the latency
of a served model (p50, p95, throughput).

NumPy and the standard library are enough (``collections.Counter``, ``re``, ``string``);
``scipy.stats`` is allowed too.

Reference implementation (solutions/mylearn_ref): the tests compare it with scikit-learn,
SciPy and NumPy (``python -m pytest tests/test_chb11_llm_eval.py --impl=ref``).
"""

from __future__ import annotations

import re
import string
import unicodedata
from collections import Counter
from collections.abc import Sequence

import numpy as np
from numpy.typing import ArrayLike

_ARTICLES = re.compile(r"\b(a|an|the)\b")


def normalize_answer(text: str) -> str:
    """Normalise a short answer before comparing it: the convention of SQuAD.

    Provided: already implemented, no exercise.

    Lower case; every punctuation character removed (ASCII ``string.punctuation`` and every
    Unicode punctuation, such as the curly quote ’); the English articles ``a``, ``an`` and
    ``the`` removed as whole words; runs of spaces collapsed into one, no space at either end.
    This is the normalisation of the official SQuAD v1.1 evaluation script (Rajpurkar et al.,
    2016), extended to Unicode punctuation.

    Examples
    --------
    >>> normalize_answer("The Duke of Balmoral.")
    'duke of balmoral'
    >>> normalize_answer("  the gasfitters’ ball ")
    'gasfitters ball'
    >>> normalize_answer("ten-to-two")
    'tentotwo'
    """
    text = str(text).lower()
    text = "".join(ch for ch in text
                   if ch not in string.punctuation and not unicodedata.category(ch).startswith("P"))
    text = _ARTICLES.sub(" ", text)
    return " ".join(text.split())


def _references(references) -> list[str]:
    """Provided: one reference (a string) or a non-empty sequence of strings, as a list."""
    if isinstance(references, str):
        return [references]
    refs = list(references)
    if not refs or not all(isinstance(r, str) for r in refs):
        raise ValueError("references must be a string or a non-empty sequence of strings")
    return refs


def _grades(values, name: str) -> np.ndarray:
    try:
        x = np.asarray(values, dtype=float)
    except (TypeError, ValueError):
        raise ValueError(f"{name} must hold integer grades") from None
    if x.ndim != 1:
        raise ValueError(f"{name} must be 1-D, got shape {x.shape}")
    if not np.all(np.isfinite(x)) or np.any(x != np.round(x)):
        raise ValueError(f"{name} must hold integer grades (such as 0, 1, 2), got a non-integer value")
    return x.astype(int)


def _ranks(x: np.ndarray) -> np.ndarray:
    """Average ranks (1 to n), ties sharing the mean of their ranks."""
    order = np.argsort(x, kind="stable")
    ranks = np.empty(len(x))
    ranks[order] = np.arange(1, len(x) + 1)
    for value in np.unique(x):
        mask = x == value
        ranks[mask] = ranks[mask].mean()
    return ranks


def _ngrams(text: str, n: int) -> list:
    words = re.findall(r"\w+", str(text).lower())
    return [tuple(words[i:i + n]) for i in range(len(words) - n + 1)]


def exact_match(prediction: str, references: str | Sequence[str]) -> float:
    """1.0 when the normalised prediction equals one of the normalised references, else 0.0.

    Parameters
    ----------
    prediction : str
        The answer of the model.
    references : str or sequence of str
        The accepted answers (the answer and its aliases); at least one.

    Returns
    -------
    float
        ``1.0`` or ``0.0`` (the best over the references), compared after ``normalize_answer``.

    Raises
    ------
    TypeError
        If ``prediction`` is not a string.
    ValueError
        If ``references`` is empty or holds something else than strings (use ``_references``).

    Examples
    --------
    >>> exact_match("The Duke of Balmoral.", ["the Duke of Balmoral", "Balmoral"])
    1.0
    >>> exact_match("Duke of Wellington", "the Duke of Balmoral")
    0.0
    """
    if not isinstance(prediction, str):
        raise TypeError(f"prediction must be a string, got {type(prediction).__name__}")
    pred = normalize_answer(prediction)
    return float(any(pred == normalize_answer(ref) for ref in _references(references)))


def token_f1(prediction: str, references: str | Sequence[str]) -> float:
    """F1-score between the tokens of the prediction and those of a reference (best reference).

    The tokens are the words of ``normalize_answer(text).split()``, counted with their
    repetitions (a bag of words): the common tokens are ``sum(min(count_pred[t], count_ref[t]))``;
    precision = common / number of prediction tokens, recall = common / number of reference
    tokens, F1 = 2 · precision · recall / (precision + recall), and 0.0 when nothing is common.

    Parameters
    ----------
    prediction : str
        The answer of the model.
    references : str or sequence of str
        The accepted answers; at least one. The result is the largest F1 over them.

    Returns
    -------
    float
        Between 0.0 and 1.0. When the prediction or the reference has no token after
        normalisation (``""``, ``"The."``), F1 is 1.0 if both have none, else 0.0 (the
        convention of SQuAD).

    Raises
    ------
    TypeError
        If ``prediction`` is not a string.
    ValueError
        If ``references`` is empty or holds something else than strings.

    Examples
    --------
    >>> token_f1("the Duke of Balmoral", "the Duke of Wellington")   # duke, of common: P = R = 2/3
    0.6666666666666666
    >>> round(token_f1("Lord Robert is the son of the Duke of Balmoral", "Duke of Balmoral"), 4)
    0.5455
    """
    if not isinstance(prediction, str):
        raise TypeError(f"prediction must be a string, got {type(prediction).__name__}")
    pred = normalize_answer(prediction).split()
    best = 0.0
    for ref in _references(references):
        gold = normalize_answer(ref).split()
        if not pred or not gold:
            score = float(pred == gold)
        else:
            common = sum((Counter(pred) & Counter(gold)).values())
            if common == 0:
                score = 0.0
            else:
                precision, recall = common / len(pred), common / len(gold)
                score = 2 * precision * recall / (precision + recall)
        best = max(best, score)
    return best


def judge_agreement(
    scores_a: ArrayLike, scores_b: ArrayLike, labels: Sequence[int] | None = None
) -> dict:
    """How well two graders agree on the same items (a model used as a judge and a human).

    Parameters
    ----------
    scores_a, scores_b : array-like of shape (n,)
        The integer grades given by each grader to the same n items, in the same order
        (``[0, 2, 1, …]``; floats are accepted when they hold integer values, such as 2.0).
    labels : sequence of int, optional
        The categories of the scale, in increasing order (``[0, 1, 2]``). Default: the sorted
        union of the grades seen in both arrays. A grade outside ``labels`` raises ValueError.

    Returns
    -------
    dict
        ``"n"`` (int): the number of items;
        ``"agreement"``: the share of items where both grades are equal;
        ``"kappa"``: Cohen's kappa, (p_o − p_e) / (1 − p_e), where p_o is the agreement and p_e
        the agreement expected by chance from the two marginal distributions over ``labels``;
        ``"kappa_quadratic"``: the weighted kappa with weights (i − j)², i and j being the
        positions of the two grades in ``labels`` (a disagreement of two steps costs four
        times a disagreement of one);
        ``"spearman"``: Spearman's rank correlation of the two arrays (average ranks for ties).
        Each value is a Python or NumPy float; a kappa is ``nan`` when p_e = 1 (both graders
        give one and the same grade to every item), the correlation is ``nan`` when one array is
        constant: no warning is printed.

    Raises
    ------
    ValueError
        If the arrays do not have the same length, have fewer than 2 items, are not 1-D, hold
        a value that is not an integer (2.5, nan) or a grade that is not in ``labels``.

    Notes
    -----
    Tested against ``sklearn.metrics.cohen_kappa_score`` (with ``labels=`` and
    ``weights="quadratic"``) and ``scipy.stats.spearmanr``. The inputs are never modified.

    Examples
    --------
    >>> r = judge_agreement([2, 2, 1, 0, 2, 0], [2, 1, 1, 0, 2, 2])
    >>> r["n"], round(r["agreement"], 4), round(r["kappa"], 4)
    (6, 0.6667, 0.4783)
    """
    a = _grades(scores_a, "scores_a")
    b = _grades(scores_b, "scores_b")
    if a.shape != b.shape:
        raise ValueError(f"scores_a and scores_b must have the same length, got {a.size} and {b.size}")
    if a.size < 2:
        raise ValueError(f"at least 2 items are needed, got {a.size}")
    cats = sorted(set(a.tolist()) | set(b.tolist())) if labels is None else [int(x) for x in labels]
    if labels is not None and (len(set(cats)) != len(cats) or cats != sorted(cats)):
        raise ValueError(f"labels must be distinct integers in increasing order, got {list(labels)}")
    pos = {c: i for i, c in enumerate(cats)}
    unknown = sorted((set(a.tolist()) | set(b.tolist())) - set(cats))
    if unknown:
        raise ValueError(f"grades {unknown} are not in labels {cats}")
    k, n = len(cats), a.size
    table = np.zeros((k, k))
    for x, y in zip(a.tolist(), b.tolist()):
        table[pos[x], pos[y]] += 1
    table /= n
    expected = np.outer(table.sum(axis=1), table.sum(axis=0))
    idx = np.arange(k)
    out = {"n": int(n), "agreement": float(np.trace(table))}
    for key, weights in (("kappa", (idx[:, None] != idx[None, :]).astype(float)),
                         ("kappa_quadratic", (idx[:, None] - idx[None, :]) ** 2.0)):
        denominator = float((weights * expected).sum())
        out[key] = float("nan") if denominator == 0 else 1.0 - float((weights * table).sum()) / denominator
    ra, rb = _ranks(a), _ranks(b)
    if ra.std() == 0 or rb.std() == 0:
        out["spearman"] = float("nan")
    else:
        out["spearman"] = float(np.corrcoef(ra, rb)[0, 1])
    return out


def ngram_overlap(corpus: str | Sequence[str], texts: Sequence[str], n: int = 8) -> np.ndarray:
    """For each test text, the share of its word n-grams that also appear in the corpus.

    The words of a text are ``re.findall(r"\\w+", text.lower())`` (letters, digits and the
    underscore; accents kept). An n-gram is a run of ``n`` consecutive words of one text; the
    n-grams of the corpus are collected document by document (they never cross from one
    document to the next). For a test text, every occurrence of its n-grams counts (an n-gram
    repeated three times counts three times), and the result is the number of occurrences
    found in the corpus divided by the number of occurrences. This is the contamination test
    used by the GPT-3 paper (with n = 13) and by many benchmark audits.

    Parameters
    ----------
    corpus : str or sequence of str
        The training data: one text, or several documents.
    texts : sequence of str
        The test texts (a benchmark question, a passage), at least one; a single string is
        refused (it would be read as a sequence of characters).
    n : int, default=8
        The length of the n-grams, at least 1.

    Returns
    -------
    np.ndarray of float, shape (len(texts),)
        Each value in [0, 1]; 0.0 for a text with fewer than ``n`` words (nothing to find).

    Raises
    ------
    TypeError
        If ``texts`` is a string.
    ValueError
        If ``n`` is not an integer ≥ 1 or ``texts`` is empty.

    Notes
    -----
    Tested against ``sklearn.feature_extraction.text.CountVectorizer(ngram_range=(n, n),
    token_pattern=r"(?u)\\b\\w+\\b")``, which cuts the words and the n-grams the same way.

    Examples
    --------
    >>> corpus = "To Sherlock Holmes she is always the woman."
    >>> ngram_overlap(corpus, ["she is always the woman", "she is never the woman"], n=3)
    array([1., 0.])
    """
    if isinstance(texts, str):
        raise TypeError("texts must be a sequence of strings, not one string (wrap it in a list)")
    if isinstance(n, bool) or not isinstance(n, (int, np.integer)) or n < 1:
        raise ValueError(f"n must be an integer >= 1, got {n!r}")
    texts = list(texts)
    if not texts:
        raise ValueError("texts must hold at least one text")
    docs = [corpus] if isinstance(corpus, str) else list(corpus)
    seen = set()
    for doc in docs:
        seen.update(_ngrams(doc, n))
    out = np.zeros(len(texts))
    for i, text in enumerate(texts):
        grams = _ngrams(text, n)
        if grams:
            out[i] = sum(g in seen for g in grams) / len(grams)
    return out


def latency_summary(times: ArrayLike, wall_time: float | None = None) -> dict:
    """Summarise the latencies of served requests: mean, percentiles and throughput.

    Parameters
    ----------
    times : array-like of shape (n,)
        The latency of each request, in seconds (finite, ≥ 0), at least one.
    wall_time : float, optional
        The total time during which the n requests were served, in seconds (> 0). When
        requests overlap (several served at once, in a batch), it is shorter than the sum of the
        latencies. Default: ``sum(times)`` (requests served one after the other).

    Returns
    -------
    dict
        ``"n"`` (int), ``"mean"``, ``"p50"``, ``"p95"``, ``"p99"``, ``"max"`` (seconds; the
        percentiles by ``np.percentile`` and its default, linear method) and ``"throughput"``,
        the requests served per second, ``n / wall_time``. Floats are Python or NumPy floats.

    Raises
    ------
    ValueError
        If ``times`` is empty or not 1-D, holds a negative or non-finite value, if
        ``wall_time`` is not a positive finite number, or if the default wall time (the sum of
        the latencies) is 0.

    Examples
    --------
    >>> s = latency_summary([0.2, 0.3, 0.25, 1.4, 0.22])
    >>> s["n"], round(s["p50"], 2), round(s["p95"], 2), round(s["throughput"], 3)
    (5, 0.25, 1.18, 2.11)
    """
    t = np.asarray(times, dtype=float)
    if t.ndim != 1 or t.size == 0:
        raise ValueError(f"times must be a non-empty 1-D sequence of latencies, got shape {t.shape}")
    if not np.all(np.isfinite(t)) or np.any(t < 0):
        raise ValueError("every latency must be finite and >= 0")
    if wall_time is None:
        total = float(t.sum())
        if total == 0:
            raise ValueError("the latencies sum to 0: give wall_time to compute a throughput")
    else:
        if isinstance(wall_time, bool) or not np.isfinite(wall_time) or wall_time <= 0:
            raise ValueError(f"wall_time must be a positive finite number, got {wall_time!r}")
        total = float(wall_time)
    p50, p95, p99 = np.percentile(t, [50, 95, 99])
    return {"n": int(t.size), "mean": float(t.mean()), "p50": float(p50), "p95": float(p95), "p99": float(p99),
            "max": float(t.max()), "throughput": t.size / total}
