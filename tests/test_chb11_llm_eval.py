"""Tests of mylearn.llm_eval (bonus chapter B11): oracle tests and properties.

    pytest tests/test_chb11_llm_eval.py              # your code (mon_travail/mylearn/llm_eval.py)
    pytest tests/test_chb11_llm_eval.py --impl=ref   # the reference
    pytest tests/test_chb11_llm_eval.py -m core      # the heart of each exercise only

Oracles: ``exact_match`` and ``token_f1`` against a NumPy transcription of the SQuAD v1.1 rules (the bags of words
counted by ``np.unique``, the common count by ``np.minimum``) on the normalised answers, and by the properties of an
F1 (symmetry, 1 only for the same bag of words, the best reference wins); ``judge_agreement`` against
``sklearn.metrics.cohen_kappa_score`` (``labels=``, ``weights="quadratic"``) and ``scipy.stats.spearmanr``;
``ngram_overlap`` against ``sklearn.feature_extraction.text.CountVectorizer(ngram_range=(n, n),
token_pattern=r"(?u)\\b\\w+\\b")`` (vocabulary of the corpus, analyser of each text); ``latency_summary`` against
``np.percentile`` and ``np.mean``.

Every test name starts with the name of the function it tests, so that each exercise runs its own group:
``-k "test_exact_match_ or test_token_f1_ or test_judge_agreement_"`` (B11.8), ``-k "test_ngram_overlap_"`` (B11.14),
``-k "test_latency_summary_"`` (B11.18). ``@pytest.mark.core`` marks the heart of an exercise (docstring examples,
oracles, defining properties), ``@pytest.mark.robust`` the refusals, the types and the edge cases.

Contract precisions written in the statements and checked here: the inputs are never modified; lists and tuples are
accepted; ``judge_agreement`` accepts floats with integer values and returns ``nan`` without a warning when a kappa or
the correlation is undefined; ``ngram_overlap`` gives 0.0 to a text shorter than ``n`` words and refuses a single
string as ``texts``; ``latency_summary`` uses ``np.percentile`` (linear) and ``n / wall_time``.
The first line of every failure message says what was expected (it is the line that ``pytest -rf`` shows).
"""

from __future__ import annotations

import math
import numbers
import warnings

import numpy as np
import pytest
from scipy import stats
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.metrics import cohen_kappa_score

from wb import rag

pytestmark = pytest.mark.mylearn


@pytest.fixture
def le(mylearn_module):
    return mylearn_module("llm_eval")


def _fail(head: str, data: str = ""):
    raise AssertionError(head + ("\n" + data if data else "")) from None


def number(result, what: str) -> float:
    """One real number (Python or NumPy), not a bool."""
    if result is None:
        _fail(f"expected {what} to be a number, got None (did you forget the return?)")
    if isinstance(result, np.ndarray) and result.ndim == 0:
        result = result[()]
    if isinstance(result, (bool, np.bool_)) or not isinstance(result, numbers.Real):
        _fail(f"expected {what} to be a real number, got {type(result).__name__} {result!r}")
    return float(result)


def close(result, expected, what: str, tol: float = 1e-9, data: str = ""):
    got = number(result, what)
    if math.isnan(expected):
        if not math.isnan(got):
            _fail(f"expected {what} = nan (undefined), got {got!r}", data)
        return
    if not math.isclose(got, expected, rel_tol=tol, abs_tol=tol):
        _fail(f"expected {what} = {expected!r}, got {got!r}", data)


# ------------------------------------------------------------------ oracles
def oracle_norm(text: str) -> str:
    return rag_norm(text)


def rag_norm(text: str) -> str:
    """The SQuAD normalisation, written again (lower, punctuation out, a/an/the out, spaces collapsed)."""
    import re
    import string
    import unicodedata
    text = str(text).lower()
    text = "".join(c for c in text if c not in string.punctuation and not unicodedata.category(c).startswith("P"))
    text = re.sub(r"\b(a|an|the)\b", " ", text)
    return " ".join(text.split())


def oracle_f1(pred: str, ref: str) -> float:
    p, g = rag_norm(pred).split(), rag_norm(ref).split()
    if not p or not g:
        return float(p == g)
    vocab = np.array(sorted(set(p) | set(g)))
    cp = np.array([p.count(w) for w in vocab])
    cg = np.array([g.count(w) for w in vocab])
    common = int(np.minimum(cp, cg).sum())
    if common == 0:
        return 0.0
    precision, recall = common / len(p), common / len(g)
    return 2 * precision * recall / (precision + recall)


def oracle_overlap(corpus, texts, n):
    cv = CountVectorizer(ngram_range=(n, n), token_pattern=r"(?u)\b\w+\b", lowercase=True)
    docs = [corpus] if isinstance(corpus, str) else list(corpus)
    try:
        vocab = set(cv.fit(docs).vocabulary_)
    except ValueError:      # no n-gram at all in the corpus
        vocab = set()
    analyse = CountVectorizer(ngram_range=(n, n), token_pattern=r"(?u)\b\w+\b", lowercase=True).build_analyzer()
    out = []
    for t in texts:
        grams = analyse(t)
        out.append(sum(g in vocab for g in grams) / len(grams) if grams else 0.0)
    return np.array(out)


# The answers of the chapter (B4's questions) and replies written to probe the normalisation
PAIRS = [
    ("The Duke of Balmoral.", "the Duke of Balmoral"),
    ("Duke of Balmoral [2]", "the Duke of Balmoral"),
    ("the gasfitters’ ball", "at the gasfitters’ ball"),
    ("Lord Robert St. Simon is the second son of the Duke of Balmoral", "Duke of Balmoral"),
    ("I don't know.", "John Horner"),
    ("John Horner, a plumber", "John Horner"),
    ("Horner Horner Horner", "John Horner"),
    ("ten to two", "ten to two"),
    ("10 to 2", "ten to two"),
    ("An apple a day", "the apple"),
    ("", "lawyer"),
    ("The.", "a"),
    ("San Francisco", "San-Francisco"),
    ("twopence a sheet", "twopence"),
]


# ------------------------------------------------------------------ exact_match
@pytest.mark.core
def test_exact_match_docstring_examples(le):
    close(le.exact_match("The Duke of Balmoral.", ["the Duke of Balmoral", "Balmoral"]), 1.0,
          'exact_match("The Duke of Balmoral.", ["the Duke of Balmoral", "Balmoral"])')
    close(le.exact_match("Duke of Wellington", "the Duke of Balmoral"), 0.0,
          'exact_match("Duke of Wellington", "the Duke of Balmoral")')


@pytest.mark.core
@pytest.mark.parametrize("pred, ref", PAIRS, ids=[f"{p[:18]}|{r[:14]}" for p, r in PAIRS])
def test_exact_match_against_squad_rules(le, pred, ref):
    expected = float(rag_norm(pred) == rag_norm(ref))
    close(le.exact_match(pred, ref), expected, f"exact_match({pred!r}, {ref!r}) (normalised: {rag_norm(pred)!r} "
                                               f"vs {rag_norm(ref)!r})")


@pytest.mark.core
def test_exact_match_on_the_holmes_questions(le):
    """Every answer of B4's questions matches itself and each of its aliases matches the list of references."""
    for item in rag.load_qa("holmes"):
        refs = [item["answer"], *item["aliases"]]
        for text in refs:
            close(le.exact_match(text.upper() + " ", refs), 1.0, f"exact_match({text.upper()!r}, {refs})")
        close(le.exact_match("Professor Moriarty", refs), 0.0, f"exact_match('Professor Moriarty', {refs})")


@pytest.mark.core
def test_exact_match_best_reference_wins(le):
    close(le.exact_match("Balmoral", ["the Duke of Balmoral", "Balmoral"]), 1.0,
          "exact_match('Balmoral', ['the Duke of Balmoral', 'Balmoral']): the best reference counts")


@pytest.mark.robust
def test_exact_match_refuses_bad_inputs(le):
    for bad, refs, err, why in [(None, "x", TypeError, "a prediction that is not a string"),
                                (3, "x", TypeError, "a prediction that is not a string"),
                                ("x", [], ValueError, "an empty list of references"),
                                ("x", ["a", 3], ValueError, "a reference that is not a string")]:
        try:
            le.exact_match(bad, refs)
        except err:
            continue
        except Exception as exc:  # noqa: BLE001
            _fail(f"expected {err.__name__} for {why}, got {type(exc).__name__}: {exc}")
        _fail(f"expected {err.__name__} for {why}, got no error")


@pytest.mark.robust
def test_exact_match_returns_a_float_and_keeps_the_references(le):
    refs = ["the Duke of Balmoral", "Balmoral"]
    copy = list(refs)
    out = le.exact_match("balmoral", refs)
    if isinstance(out, (bool, np.bool_)):
        _fail("expected exact_match to return a float (1.0 or 0.0), got a bool")
    number(out, "exact_match('balmoral', refs)")
    if refs != copy:
        _fail(f"expected the references to be left unchanged, got {refs}")
    close(le.exact_match("balmoral", tuple(refs)), 1.0, "exact_match with a tuple of references")


# ------------------------------------------------------------------ token_f1
@pytest.mark.core
def test_token_f1_docstring_examples(le):
    close(le.token_f1("the Duke of Balmoral", "the Duke of Wellington"), 2 / 3,
          "token_f1('the Duke of Balmoral', 'the Duke of Wellington')")
    close(le.token_f1("Lord Robert is the son of the Duke of Balmoral", "Duke of Balmoral"), 6 / 11,
          "token_f1('Lord Robert is the son of the Duke of Balmoral', 'Duke of Balmoral')")


@pytest.mark.core
@pytest.mark.parametrize("pred, ref", PAIRS, ids=[f"{p[:18]}|{r[:14]}" for p, r in PAIRS])
def test_token_f1_against_squad_rules(le, pred, ref):
    close(le.token_f1(pred, ref), oracle_f1(pred, ref), f"token_f1({pred!r}, {ref!r})",
          data=f"normalised tokens: {rag_norm(pred).split()} vs {rag_norm(ref).split()}")


@pytest.mark.core
def test_token_f1_counts_repeated_words_once_per_occurrence(le):
    # "horner horner horner" vs "john horner": 1 common token (min(3, 1)), P = 1/3, R = 1/2, F1 = 0.4
    close(le.token_f1("Horner Horner Horner", "John Horner"), 0.4,
          "token_f1('Horner Horner Horner', 'John Horner') (a bag of words: min of the counts)")


@pytest.mark.core
def test_token_f1_properties_on_random_bags(le):
    rng = np.random.default_rng(0)
    words = ["holmes", "watson", "baker", "street", "the", "lodge", "of", "briony", "duke", "a"]
    for _ in range(60):
        p = " ".join(rng.choice(words, size=int(rng.integers(0, 7))))
        g = " ".join(rng.choice(words, size=int(rng.integers(0, 7))))
        got = number(le.token_f1(p, g), f"token_f1({p!r}, {g!r})")
        close(got, oracle_f1(p, g), f"token_f1({p!r}, {g!r})")
        close(le.token_f1(g, p), got, f"token_f1({g!r}, {p!r}) (F1 is symmetric)")


@pytest.mark.core
def test_token_f1_best_reference_wins(le):
    refs = ["the Countess of Morcar", "Morcar"]
    expected = max(oracle_f1("Morcar's jewel", r) for r in refs)
    close(le.token_f1("Morcar's jewel", refs), expected, f"token_f1(\"Morcar's jewel\", {refs}) (the best reference)")


@pytest.mark.robust
def test_token_f1_empty_conventions(le):
    close(le.token_f1("", ""), 1.0, "token_f1('', '') (both empty: 1.0)")
    close(le.token_f1("The.", "a"), 1.0, "token_f1('The.', 'a') (both empty after normalisation: 1.0)")
    close(le.token_f1("", "lawyer"), 0.0, "token_f1('', 'lawyer') (one empty: 0.0)")
    close(le.token_f1("lawyer", "the"), 0.0, "token_f1('lawyer', 'the') (one empty after normalisation: 0.0)")


@pytest.mark.robust
def test_token_f1_refuses_bad_inputs(le):
    for bad, refs, err, why in [(None, "x", TypeError, "a prediction that is not a string"),
                                ("x", [], ValueError, "an empty list of references"),
                                ("x", [None], ValueError, "a reference that is not a string")]:
        try:
            le.token_f1(bad, refs)
        except err:
            continue
        except Exception as exc:  # noqa: BLE001
            _fail(f"expected {err.__name__} for {why}, got {type(exc).__name__}: {exc}")
        _fail(f"expected {err.__name__} for {why}, got no error")


# ------------------------------------------------------------------ judge_agreement
def oracle_agreement(a, b, labels=None):
    a, b = np.asarray(a, dtype=float).astype(int), np.asarray(b, dtype=float).astype(int)
    labs = sorted(set(a) | set(b)) if labels is None else list(labels)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        k = cohen_kappa_score(a, b, labels=labs)
        kq = cohen_kappa_score(a, b, labels=labs, weights="quadratic")
        rho = stats.spearmanr(a, b)[0]
    return {"n": len(a), "agreement": float(np.mean(a == b)), "kappa": float(k), "kappa_quadratic": float(kq),
            "spearman": float(rho)}


def check_agreement(le, a, b, labels=None, what="judge_agreement"):
    got = le.judge_agreement(a, b) if labels is None else le.judge_agreement(a, b, labels=labels)
    if not isinstance(got, dict):
        _fail(f"expected {what} to return a dict, got {type(got).__name__}")
    want = oracle_agreement(a, b, labels)
    missing = sorted(set(want) - set(got))
    if missing:
        _fail(f"expected the keys {sorted(want)}, missing {missing}")
    if got["n"] != want["n"] or isinstance(got["n"], bool):
        _fail(f"expected {what}['n'] = {want['n']}, got {got['n']!r}")
    for key in ("agreement", "kappa", "kappa_quadratic", "spearman"):
        close(got[key], want[key], f"{what}[{key!r}]", data=f"a = {list(a)}\nb = {list(b)}")


@pytest.mark.core
def test_judge_agreement_docstring_example(le):
    check_agreement(le, [2, 2, 1, 0, 2, 0], [2, 1, 1, 0, 2, 2],
                    what="judge_agreement([2, 2, 1, 0, 2, 0], [2, 1, 1, 0, 2, 2])")


@pytest.mark.core
def test_judge_agreement_against_sklearn_and_scipy(le):
    rng = np.random.default_rng(3)
    for trial in range(30):
        n = int(rng.integers(5, 60))
        a = rng.integers(0, 3, size=n)
        b = np.where(rng.random(n) < 0.6, a, rng.integers(0, 3, size=n))
        if len(set(a)) < 2 or len(set(b)) < 2:
            continue
        check_agreement(le, a.tolist(), b.tolist(), what=f"judge_agreement (random grades {trial}, n = {n})")


@pytest.mark.core
def test_judge_agreement_with_labels_of_a_wider_scale(le):
    # grades 1 and 5 only, on a 1-5 scale: the quadratic weights use the positions in labels
    a, b = [1, 5, 5, 1, 5, 1, 5], [1, 5, 1, 1, 5, 5, 5]
    check_agreement(le, a, b, labels=[1, 2, 3, 4, 5], what="judge_agreement(..., labels=[1, 2, 3, 4, 5])")
    check_agreement(le, [0, 2, 2, 0], [0, 2, 0, 2], labels=[0, 1, 2], what="judge_agreement(..., labels=[0, 1, 2])")


@pytest.mark.core
def test_judge_agreement_perfect_and_chance(le):
    got = le.judge_agreement([0, 1, 2, 2, 1, 0], [0, 1, 2, 2, 1, 0])
    close(got["kappa"], 1.0, "kappa of two identical gradings")
    close(got["kappa_quadratic"], 1.0, "kappa_quadratic of two identical gradings")
    close(got["spearman"], 1.0, "spearman of two identical gradings")
    # a judge that always says 2 against a human who varies: agreement > 0 but kappa = 0
    got = le.judge_agreement([2, 2, 2, 2, 2, 2], [2, 0, 2, 1, 2, 0])
    close(got["agreement"], 0.5, "agreement of a constant judge (3 equal grades out of 6)")
    close(got["kappa"], 0.0, "kappa of a judge that always gives the same grade (no better than chance)")


@pytest.mark.robust
def test_judge_agreement_undefined_cases_give_nan_without_warning(le):
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        try:
            got = le.judge_agreement([1, 1, 1], [1, 1, 1])
        except Warning as w:
            _fail(f"expected nan without a warning for two constant identical gradings, got the warning {w}")
    close(got["kappa"], float("nan"), "kappa when both graders always give 1 (p_e = 1)")
    close(got["spearman"], float("nan"), "spearman of constant gradings")
    close(got["agreement"], 1.0, "agreement of two constant identical gradings")


@pytest.mark.robust
def test_judge_agreement_accepts_integer_floats_and_keeps_inputs(le):
    a, b = np.array([2.0, 0.0, 1.0, 2.0]), np.array([2.0, 1.0, 1.0, 0.0])
    ca, cb = a.copy(), b.copy()
    check_agreement(le, a, b, what="judge_agreement of floats with integer values")
    if not (np.array_equal(a, ca) and np.array_equal(b, cb)):
        _fail("expected the input arrays to be left unchanged")


@pytest.mark.robust
@pytest.mark.parametrize("a, b, labels, why", [
    ([0, 1, 2], [0, 1], None, "two lengths"),
    ([1], [1], None, "a single item"),
    ([0, 1.5, 2], [0, 1, 2], None, "a grade that is not an integer"),
    ([0, float("nan"), 2], [0, 1, 2], None, "a nan grade"),
    ([0, 1, 3], [0, 1, 2], [0, 1, 2], "a grade outside labels"),
    ([[0, 1], [1, 0]], [[0, 1], [1, 0]], None, "a 2-D array"),
], ids=["lengths", "one-item", "non-integer", "nan", "outside-labels", "2-D"])
def test_judge_agreement_refusals(le, a, b, labels, why):
    try:
        le.judge_agreement(a, b) if labels is None else le.judge_agreement(a, b, labels=labels)
    except ValueError:
        return
    except Exception as exc:  # noqa: BLE001
        _fail(f"expected ValueError for {why}, got {type(exc).__name__}: {exc}")
    _fail(f"expected ValueError for {why}, got no error")


# ------------------------------------------------------------------ ngram_overlap
def check_overlap(le, corpus, texts, n, what):
    got = le.ngram_overlap(corpus, texts, n=n)
    want = oracle_overlap(corpus, texts, n)
    arr = np.asarray(got, dtype=float) if got is not None else None
    if arr is None or arr.shape != want.shape:
        _fail(f"expected {what} to be an array of shape {want.shape}, got {None if arr is None else arr.shape}")
    if not np.allclose(arr, want, atol=1e-12):
        k = int(np.argmax(np.abs(arr - want)))
        _fail(f"expected {what}[{k}] = {want[k]!r}, got {arr[k]!r}", f"text {k}: {texts[k][:80]!r}")


@pytest.mark.core
def test_ngram_overlap_docstring_example(le):
    check_overlap(le, "To Sherlock Holmes she is always the woman.",
                  ["she is always the woman", "she is never the woman"], 3, "ngram_overlap (docstring)")


@pytest.mark.core
@pytest.mark.parametrize("n", [1, 3, 8, 13])
def test_ngram_overlap_against_countvectorizer_on_holmes(le, n):
    from wb import text as wbtext
    train, val = wbtext.train_val("holmes")
    corpus = [train[i:i + 20000] for i in range(0, 120000, 20000)]
    rng = np.random.default_rng(n)
    texts = []
    for source in (train[:120000], val):
        for start in rng.integers(0, len(source) - 600, size=4):
            texts.append(source[int(start):int(start) + 500])
    texts.append("Holmes   HOLMES holmes, holmes! " * 3)
    check_overlap(le, corpus, texts, n, f"ngram_overlap(corpus of 6 documents, texts, n={n})")


@pytest.mark.core
def test_ngram_overlap_counts_repeated_ngrams_and_documents_apart(le):
    # "a b" is in the corpus, "b c" only across two documents: it must not count
    check_overlap(le, ["x a b", "c y"], ["a b a b c"], 2, "ngram_overlap(['x a b', 'c y'], ['a b a b c'], n=2)")
    check_overlap(le, "x a b c y", ["a b a b c"], 2, "ngram_overlap('x a b c y', ['a b a b c'], n=2)")


@pytest.mark.core
def test_ngram_overlap_is_one_for_a_copy_and_falls_when_words_are_dropped(le):
    text = ("It was the best of times, it was the worst of times, it was the age of wisdom, it was the age of "
            "foolishness")
    edited = " ".join(w for j, w in enumerate(text.split()) if j % 5 != 4)
    out = np.asarray(le.ngram_overlap(text, [text, edited], n=8), dtype=float)
    close(out[0], 1.0, "ngram_overlap of a verbatim copy")
    if not out[1] < out[0]:
        _fail(f"expected an edited copy (one word in five dropped) to overlap less than the copy, got {out[1]}")


@pytest.mark.robust
def test_ngram_overlap_short_texts_accents_and_case(le):
    check_overlap(le, "Phileas Fogg était un homme énigmatique", ["PHILEAS FOGG ÉTAIT", "Fogg", ""], 3,
                  "ngram_overlap with accents, capitals and a short text")
    out = np.asarray(le.ngram_overlap("a b c", ["a b"], n=3), dtype=float)
    close(out[0], 0.0, "ngram_overlap of a text shorter than n words")


@pytest.mark.robust
@pytest.mark.parametrize("texts, n, err, why", [
    ("a b c", 2, TypeError, "texts given as one string"),
    ([], 2, ValueError, "no text"),
    (["a b"], 0, ValueError, "n = 0"),
    (["a b"], 2.5, ValueError, "a non-integer n"),
], ids=["string", "empty", "n0", "n-float"])
def test_ngram_overlap_refusals(le, texts, n, err, why):
    try:
        le.ngram_overlap("a b c d", texts, n=n)
    except err:
        return
    except Exception as exc:  # noqa: BLE001
        _fail(f"expected {err.__name__} for {why}, got {type(exc).__name__}: {exc}")
    _fail(f"expected {err.__name__} for {why}, got no error")


# ------------------------------------------------------------------ latency_summary
KEYS = ("n", "mean", "p50", "p95", "p99", "max", "throughput")


def check_latency(le, times, wall=None, what="latency_summary"):
    got = le.latency_summary(times) if wall is None else le.latency_summary(times, wall_time=wall)
    if not isinstance(got, dict):
        _fail(f"expected {what} to return a dict, got {type(got).__name__}")
    missing = [k for k in KEYS if k not in got]
    if missing:
        _fail(f"expected the keys {list(KEYS)}, missing {missing}")
    t = np.asarray(times, dtype=float)
    want = {"n": len(t), "mean": t.mean(), "max": t.max(),
            "throughput": len(t) / (t.sum() if wall is None else wall)}
    want.update(zip(("p50", "p95", "p99"), np.percentile(t, [50, 95, 99])))
    if got["n"] != want["n"] or isinstance(got["n"], bool):
        _fail(f"expected {what}['n'] = {want['n']}, got {got['n']!r}")
    for key in KEYS[1:]:
        close(got[key], float(want[key]), f"{what}[{key!r}]")


@pytest.mark.core
def test_latency_summary_docstring_example(le):
    check_latency(le, [0.2, 0.3, 0.25, 1.4, 0.22], what="latency_summary([0.2, 0.3, 0.25, 1.4, 0.22])")


@pytest.mark.core
def test_latency_summary_against_numpy(le):
    rng = np.random.default_rng(4)
    for n in (1, 2, 7, 20, 101, 1000):
        times = rng.lognormal(-1.0, 0.6, size=n)
        check_latency(le, times, what=f"latency_summary of {n} lognormal latencies")
        check_latency(le, times.tolist(), wall=float(times.max()) * 1.5,
                      what=f"latency_summary of {n} latencies with wall_time")


@pytest.mark.core
def test_latency_summary_p95_sees_the_tail(le):
    times = [0.1] * 18 + [2.0, 3.0]
    got = le.latency_summary(times)
    close(got["p50"], 0.1, "p50 of eighteen 0.1 s and two slow requests")
    close(got["p95"], float(np.percentile(times, 95)), "p95 of eighteen 0.1 s and two slow requests")


@pytest.mark.robust
@pytest.mark.parametrize("times, wall, why", [
    ([], None, "no latency"),
    ([0.1, -0.2], None, "a negative latency"),
    ([0.1, float("inf")], None, "an infinite latency"),
    ([0.1, float("nan")], None, "a nan latency"),
    ([[0.1, 0.2]], None, "a 2-D array"),
    ([0.0, 0.0], None, "latencies that sum to 0 without wall_time"),
    ([0.1, 0.2], 0.0, "wall_time = 0"),
    ([0.1, 0.2], -1.0, "a negative wall_time"),
], ids=["empty", "negative", "inf", "nan", "2-D", "zero-sum", "wall0", "wall-neg"])
def test_latency_summary_refusals(le, times, wall, why):
    try:
        le.latency_summary(times) if wall is None else le.latency_summary(times, wall_time=wall)
    except ValueError:
        return
    except Exception as exc:  # noqa: BLE001
        _fail(f"expected ValueError for {why}, got {type(exc).__name__}: {exc}")
    _fail(f"expected ValueError for {why}, got no error")


@pytest.mark.robust
def test_latency_summary_keeps_its_input_and_counts_an_int(le):
    times = np.array([0.3, 0.1, 0.2])
    copy = times.copy()
    got = le.latency_summary(times, wall_time=0.25)
    if not np.array_equal(times, copy):
        _fail("expected the latencies to be left unchanged (sorting a copy, not the input)")
    if not isinstance(got["n"], (int, np.integer)) or isinstance(got["n"], bool):
        _fail(f"expected latency_summary(...)['n'] to be an int, got {type(got['n']).__name__}")
    close(got["throughput"], 12.0, "throughput of 3 requests served in a wall time of 0.25 s")
