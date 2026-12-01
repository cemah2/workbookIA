"""Tests of mylearn.eval_stats (bonus chapter B9): oracle tests and properties.

    pytest tests/test_chb9_eval_stats.py              # your code (mon_travail/mylearn/eval_stats.py)
    pytest tests/test_chb9_eval_stats.py --impl=ref   # the reference
    pytest tests/test_chb9_eval_stats.py -m core      # the heart of each exercise only

Oracles: the bootstraps and the permutation test against a transcription of the draws that the docstrings prescribe
(``rng.integers(0, n, size=n)`` per resample, ``rng.random(n) < 0.5`` per permutation) followed by ``np.percentile``,
against ``scipy.stats.bootstrap(..., paired=True, method='percentile')`` and
``scipy.stats.permutation_test(..., permutation_type='samples')`` within Monte Carlo tolerance (SciPy enumerates
every swap when there are few examples), and by the coverage of the interval on simulated data where the truth is
known; McNemar against ``statsmodels.stats.contingency_tables.mcnemar`` when statsmodels is installed (it is on Colab)
and against ``scipy.stats.binomtest`` and ``scipy.stats.chi2.sf``; the sample size against the power of the z-test
written with ``scipy.stats.norm`` (reached at n, not at n - 1), a simulation, and ``statsmodels.stats.power``
when installed (arcsine effect size: a few % apart). The metrics come from ``sklearn.metrics``.

Every test name starts with the name of the function it tests, so that each exercise runs its own group:
``-k "test_bootstrap_ci_ or test_paired_bootstrap_diff_"`` (B9.13), ``-k "test_mcnemar_test_ or
test_permutation_test_"`` (B9.16), ``-k "test_sample_size_for_gap_"`` (B9.20). ``@pytest.mark.core`` marks the
heart of an exercise (docstring examples, oracles, defining properties), ``@pytest.mark.robust`` the refusals,
the copies, the types and the edge cases.

Contract precisions written in the statements and checked here: the inputs are never modified; lists are accepted;
the bootstraps return Python floats (``float`` or ``np.float64``) and the estimate is the metric on all the
examples (not the mean of the resamples); ``mcnemar_test`` returns ``b`` and ``c`` as integers and switches from the
exact test to the corrected chi-square at ``b + c = 25``; ``sample_size_for_gap`` returns an ``int``.
The first line of every failure message says what was expected (it is the line that ``pytest -rf`` shows).
"""

from __future__ import annotations

import math
import numbers

import numpy as np
import pytest
from scipy import stats
from sklearn.metrics import accuracy_score, f1_score, mean_squared_error, roc_auc_score

try:
    from statsmodels.stats.contingency_tables import mcnemar as sm_mcnemar
    from statsmodels.stats.power import NormalIndPower
    from statsmodels.stats.proportion import proportion_effectsize
except ImportError:            # preinstalled on Colab, absent from requirements.txt: the closed forms remain
    sm_mcnemar = None

needs_statsmodels = pytest.mark.skipif(sm_mcnemar is None,
                                       reason="statsmodels absent : cet oracle tourne sur Colab (les autres restent)")


@pytest.fixture
def es(mylearn_module):
    return mylearn_module("eval_stats")


# ------------------------------------------------------------------ helpers
def _fail(head: str, data: str = ""):
    raise AssertionError(head + ("\n" + data if data else "")) from None


def accuracy(y, p):
    return float(np.mean(np.asarray(y) == np.asarray(p)))


def rmse(y, p):
    return float(np.sqrt(mean_squared_error(y, p)))


def top1(y, proba):
    """Accuracy of a (n, k) array of probabilities: the predicted class is the argmax of the row."""
    return float(np.mean(np.argmax(proba, axis=1) == np.asarray(y)))


def number(result, what: str) -> float:
    """One real number (Python or NumPy), not a bool, not an array of several values."""
    if result is None:
        _fail(f"expected {what} to be a number, got None (did you forget the return?)")
    if isinstance(result, np.ndarray) and result.ndim == 0:
        result = result[()]
    if isinstance(result, (bool, np.bool_)) or not isinstance(result, numbers.Real):
        _fail(f"expected {what} to be one number (a float), got {type(result).__name__}")
    return float(result)


def triple(result, function: str) -> tuple[float, float, float]:
    """The (estimate, low, high) of a bootstrap function, each one number."""
    if not isinstance(result, tuple) or len(result) != 3:
        _fail(f"expected {function} to return a tuple of 3 numbers (estimate, low, high), got "
              f"{type(result).__name__}" + (f" of length {len(result)}" if isinstance(result, (tuple, list)) else ""))
    names = ("the estimate", "low", "high")
    return tuple(number(v, f"{name} of {function}") for v, name in zip(result, names))


def assert_close(got, want, what: str, rtol=1e-9, atol=1e-12):
    got, want = np.asarray(got, dtype=float), np.asarray(want, dtype=float)
    if got.shape != want.shape or not np.allclose(got, want, rtol=rtol, atol=atol):
        _fail(f"expected {what} = {np.round(want, 6).tolist()}, got {np.round(got, 6).tolist()}")


def assert_raises(function, *args, why: str, error=ValueError, **kwargs):
    name = getattr(function, "__name__", "the function")
    try:
        function(*args, **kwargs)
    except NotImplementedError:
        raise
    except error:
        return
    except Exception as exc:  # noqa: BLE001
        _fail(f"expected {name} to raise {error.__name__} when {why}, it raised {type(exc).__name__}: {exc}")
    _fail(f"expected {name} to raise {error.__name__} when {why}, it returned normally")


def boot_reference(metric, y, *preds, n_boot, seed, alpha):
    """Transcription of the docstring: one rng.integers(0, n, size=n) per resample, the same index for every model."""
    y = np.asarray(y)
    preds = [np.asarray(p) for p in preds]
    n = len(y)
    rng = np.random.default_rng(seed)
    values = []
    for _ in range(n_boot):
        index = rng.integers(0, n, size=n)
        scores = [float(metric(y[index], p[index])) for p in preds]
        values.append(scores[0] if len(scores) == 1 else scores[0] - scores[1])
    low, high = np.percentile(values, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    estimate = [float(metric(y, p)) for p in preds]
    return (estimate[0] if len(preds) == 1 else estimate[0] - estimate[1]), low, high


def perm_reference(metric, y, a, b, n_perm, seed):
    y, a, b = np.asarray(y), np.asarray(a), np.asarray(b)
    n = len(y)
    observed = float(metric(y, a)) - float(metric(y, b))
    rng = np.random.default_rng(seed)
    count = 0
    for _ in range(n_perm):
        swap = (rng.random(n) < 0.5).reshape((n,) + (1,) * (a.ndim - 1))
        d = float(metric(y, np.where(swap, b, a))) - float(metric(y, np.where(swap, a, b)))
        count += abs(d) >= abs(observed) - 1e-12
    return observed, (count + 1) / (n_perm + 1)


def two_models(n=300, seed=0, acc_a=0.85, acc_b=0.80, overlap=0.7):
    """Truth and the labels of two correlated binary classifiers (they agree on most examples)."""
    rng = np.random.default_rng(seed)
    y = rng.integers(0, 2, size=n)
    shared = rng.random(n) < overlap
    right_a = rng.random(n) < acc_a
    right_b = np.where(shared, right_a, rng.random(n) < acc_b)
    a = np.where(right_a, y, 1 - y)
    b = np.where(right_b, y, 1 - y)
    return y, a, b


def scores_data(n=200, seed=1):
    """Truth and the scores of two models (for an AUC): b is a noisier copy of a."""
    rng = np.random.default_rng(seed)
    y = rng.integers(0, 2, size=n)
    a = y + rng.normal(0, 0.9, size=n)
    b = a + rng.normal(0, 0.6, size=n)
    return y, a, b


Y_DOC = np.array([1, 0, 1, 1, 0, 1, 0, 1, 1, 0])
A_DOC = np.array([1, 0, 1, 0, 0, 1, 0, 1, 1, 1])
B_DOC = np.array([1, 1, 1, 0, 0, 0, 0, 1, 0, 1])


# ================================================================== bootstrap_ci (B9.13)
@pytest.mark.core
def test_bootstrap_ci_docstring_example(es):
    got = triple(es.bootstrap_ci(accuracy, Y_DOC, A_DOC, n_boot=200, seed=0), "bootstrap_ci")
    assert_close(got, (0.8, 0.5975, 1.0), "bootstrap_ci(accuracy, y, a, n_boot=200, seed=0) of the docstring")


@pytest.mark.core
@pytest.mark.parametrize("name, metric, data", [
    ("accuracy", accuracy_score, "labels"),
    ("F1", f1_score, "labels"),
    ("AUC", roc_auc_score, "scores"),
    ("RMSE", rmse, "regression"),
    ("top-1 accuracy of (n, 3) probabilities", top1, "proba"),
], ids=["accuracy", "f1", "auc", "rmse", "proba_2d"])
def test_bootstrap_ci_matches_the_prescribed_draws(es, name, metric, data):
    rng = np.random.default_rng(7)
    if data == "labels":
        y, pred, _ = two_models(n=150, seed=3)
    elif data == "scores":
        y, pred, _ = scores_data(n=150)
    elif data == "regression":
        y = rng.normal(size=120)
        pred = y + rng.normal(0, 0.5, size=120)
    else:
        y = rng.integers(0, 3, size=90)
        pred = rng.dirichlet(np.ones(3), size=90)
        pred[np.arange(90), y] += 0.4
    want = boot_reference(metric, y, pred, n_boot=300, seed=11, alpha=0.1)
    got = triple(es.bootstrap_ci(metric, y, pred, n_boot=300, seed=11, alpha=0.1), "bootstrap_ci")
    if not np.isclose(got[0], want[0], rtol=1e-12, atol=1e-12):
        _fail(f"expected the estimate = {name} on all the examples = {want[0]:.6f}, got {got[0]:.6f} "
              "(the metric of the whole test set, not the mean of the resamples)")
    assert_close(got, want, f"(estimate, low, high) of the {name} with n_boot=300, seed=11, alpha=0.1 "
                            "(one rng.integers(0, n, size=n) per resample, then np.percentile)")


@pytest.mark.core
def test_bootstrap_ci_same_seed_same_interval_other_seed_other_interval(es):
    y, a, _ = two_models(n=200, seed=5)
    first = triple(es.bootstrap_ci(accuracy, y, a, n_boot=200, seed=3), "bootstrap_ci")
    again = triple(es.bootstrap_ci(accuracy, y, a, n_boot=200, seed=3), "bootstrap_ci")
    other = triple(es.bootstrap_ci(accuracy, y, a, n_boot=200, seed=4), "bootstrap_ci")
    if first != again:
        _fail(f"expected the same interval for the same seed, got {first} then {again} "
              "(build the generator with np.random.default_rng(seed) inside the function)")
    if first[1:] == other[1:]:
        _fail("expected another interval for another seed, got the same one (is the seed used?)")


@pytest.mark.core
def test_bootstrap_ci_agrees_with_scipy_bootstrap(es):
    y, a, _ = two_models(n=400, seed=8)
    _, low, high = triple(es.bootstrap_ci(accuracy, y, a, n_boot=4000, seed=0), "bootstrap_ci")
    res = stats.bootstrap((y, a), lambda yy, pp: np.mean(yy == pp), paired=True, vectorized=False,
                          n_resamples=4000, method="percentile", confidence_level=0.95, random_state=1)
    ci = res.confidence_interval
    if abs(low - ci.low) > 0.012 or abs(high - ci.high) > 0.012:
        _fail(f"expected an interval close to scipy.stats.bootstrap(method='percentile'): "
              f"[{ci.low:.4f}, {ci.high:.4f}] within 0.012, got [{low:.4f}, {high:.4f}]")


@pytest.mark.core
def test_bootstrap_ci_covers_the_truth_about_95_percent_of_the_time(es):
    """Simulated test sets of 200 examples from a classifier whose true accuracy is 0.8."""
    rng = np.random.default_rng(2026)
    hits = 0
    runs = 200
    for _ in range(runs):
        right = rng.random(200) < 0.8
        y = np.ones(200, dtype=int)
        pred = right.astype(int)
        _, low, high = triple(es.bootstrap_ci(accuracy, y, pred, n_boot=300, seed=int(rng.integers(1 << 30))),
                              "bootstrap_ci")
        hits += low <= 0.8 <= high
    # 95 % nominal; the percentile bootstrap of a proportion is a little short: [0.89, 0.99] holds by far
    if not 0.89 <= hits / runs <= 0.99:
        _fail(f"expected the 95 % interval to contain the true accuracy 0.8 in about 95 % of {runs} simulated "
              f"test sets (between 89 % and 99 %), got {100 * hits / runs:.1f} %")


@pytest.mark.core
def test_bootstrap_ci_width_shrinks_like_one_over_sqrt_n(es):
    rng = np.random.default_rng(3)
    widths = []
    for n in (400, 1600):
        right = rng.random(n) < 0.8
        _, low, high = triple(es.bootstrap_ci(accuracy, np.ones(n, int), right.astype(int), n_boot=1000, seed=0),
                              "bootstrap_ci")
        widths.append(high - low)
    ratio = widths[0] / widths[1]
    if not 1.6 <= ratio <= 2.5:
        _fail(f"expected the interval to be about twice as narrow with 4 times more examples (ratio 1.6 to 2.5), "
              f"got widths {widths[0]:.4f} and {widths[1]:.4f} (ratio {ratio:.2f})")


@pytest.mark.robust
def test_bootstrap_ci_accepts_lists_and_leaves_inputs_unchanged(es):
    y, a, _ = two_models(n=60, seed=2)
    y_copy, a_copy = y.copy(), a.copy()
    from_arrays = triple(es.bootstrap_ci(accuracy, y, a, n_boot=50, seed=1), "bootstrap_ci")
    from_lists = triple(es.bootstrap_ci(accuracy, y.tolist(), a.tolist(), n_boot=50, seed=1), "bootstrap_ci")
    if not (np.array_equal(y, y_copy) and np.array_equal(a, a_copy)):
        _fail("expected y_true and y_pred to be left as they were, they were modified")
    assert_close(from_lists, from_arrays, "the interval of Python lists (the same as for arrays)")


@pytest.mark.robust
@pytest.mark.parametrize("kwargs, why", [
    ({"y_pred": [1, 0, 1]}, "y_pred has 3 predictions for 4 examples"),
    ({"y_true": [1], "y_pred": [1]}, "there is a single example"),
    ({"n_boot": 0}, "n_boot = 0"),
    ({"alpha": 0.0}, "alpha = 0"),
    ({"alpha": 1.0}, "alpha = 1"),
    ({"alpha": 1.5}, "alpha = 1.5 (a confidence level written as alpha?)"),
], ids=["length_mismatch", "single_example", "n_boot_zero", "alpha_zero", "alpha_one", "alpha_above_one"])
def test_bootstrap_ci_refuses_invalid_inputs(es, kwargs, why):
    args = {"y_true": [1, 0, 1, 1], "y_pred": [1, 0, 0, 1], "n_boot": 10, "seed": 0, "alpha": 0.05}
    args.update(kwargs)
    assert_raises(es.bootstrap_ci, accuracy, args.pop("y_true"), args.pop("y_pred"), why=why, **args)


# ================================================================== paired_bootstrap_diff (B9.13)
@pytest.mark.core
def test_paired_bootstrap_diff_docstring_example(es):
    got = triple(es.paired_bootstrap_diff(accuracy, Y_DOC, A_DOC, B_DOC, n_boot=200, seed=0), "paired_bootstrap_diff")
    assert_close(got, (0.3, 0.0, 0.6), "paired_bootstrap_diff(accuracy, y, a, b, n_boot=200, seed=0) of the docstring")


@pytest.mark.core
def test_paired_bootstrap_diff_of_a_model_with_itself_is_zero(es):
    got = triple(es.paired_bootstrap_diff(accuracy, Y_DOC, A_DOC, A_DOC.copy(), n_boot=50), "paired_bootstrap_diff")
    if got != (0.0, 0.0, 0.0):
        _fail(f"expected (0.0, 0.0, 0.0) for a model compared with itself, got {got} (are both models scored on "
              "the same resampled examples? that is the pairing)")


@pytest.mark.core
@pytest.mark.parametrize("name, metric, data", [
    ("accuracy", accuracy_score, "labels"), ("AUC", roc_auc_score, "scores"), ("RMSE", rmse, "regression"),
], ids=["accuracy", "auc", "rmse"])
def test_paired_bootstrap_diff_matches_the_prescribed_draws(es, name, metric, data):
    if data == "labels":
        y, a, b = two_models(n=180, seed=9)
    elif data == "scores":
        y, a, b = scores_data(n=160, seed=4)
    else:
        rng = np.random.default_rng(12)
        y = rng.normal(size=100)
        a = y + rng.normal(0, 0.4, size=100)
        b = y + rng.normal(0, 0.5, size=100)
    want = boot_reference(metric, y, a, b, n_boot=250, seed=5, alpha=0.05)
    got = triple(es.paired_bootstrap_diff(metric, y, a, b, n_boot=250, seed=5), "paired_bootstrap_diff")
    if not np.isclose(got[0], want[0], rtol=1e-12, atol=1e-12):
        _fail(f"expected diff = {name}(A) − {name}(B) on all the examples = {want[0]:.6f}, got {got[0]:.6f} "
              "(A minus B, in that order)")
    assert_close(got, want, f"(diff, low, high) of the {name} with n_boot=250, seed=5 (the same index for A and B "
                            "in each resample)")


@pytest.mark.core
def test_paired_bootstrap_diff_is_narrower_than_two_separate_intervals(es):
    """Two models that agree on most examples: their accuracies move together from one resample to the next."""
    y, a, b = two_models(n=500, seed=21, overlap=0.85)
    _, low, high = triple(es.paired_bootstrap_diff(accuracy, y, a, b, n_boot=1000, seed=0), "paired_bootstrap_diff")
    rng = np.random.default_rng(0)
    n = len(y)
    unpaired = [accuracy(y[i], a[i]) - accuracy(y[j], b[j])
                for i, j in ((rng.integers(0, n, n), rng.integers(0, n, n)) for _ in range(1000))]
    u_low, u_high = np.percentile(unpaired, [2.5, 97.5])
    if not (high - low) < 0.8 * (u_high - u_low):
        _fail(f"expected the paired interval to be clearly narrower than an unpaired one (width {u_high - u_low:.4f}), "
              f"got width {high - low:.4f}")


@pytest.mark.core
def test_paired_bootstrap_diff_agrees_with_scipy_bootstrap(es):
    y, a, b = two_models(n=400, seed=31)
    _, low, high = triple(es.paired_bootstrap_diff(accuracy, y, a, b, n_boot=4000, seed=0), "paired_bootstrap_diff")
    res = stats.bootstrap((y, a, b), lambda yy, aa, bb: np.mean(aa == yy) - np.mean(bb == yy), paired=True,
                          vectorized=False, n_resamples=4000, method="percentile", random_state=2)
    ci = res.confidence_interval
    if abs(low - ci.low) > 0.012 or abs(high - ci.high) > 0.012:
        _fail(f"expected an interval close to scipy.stats.bootstrap(paired=True, method='percentile'): "
              f"[{ci.low:.4f}, {ci.high:.4f}] within 0.012, got [{low:.4f}, {high:.4f}]")


@pytest.mark.robust
def test_paired_bootstrap_diff_leaves_inputs_unchanged(es):
    y, a, b = two_models(n=50, seed=1)
    copies = (y.copy(), a.copy(), b.copy())
    es.paired_bootstrap_diff(accuracy, y, a, b, n_boot=20)
    if not all(np.array_equal(x, c) for x, c in zip((y, a, b), copies)):
        _fail("expected y_true, pred_a and pred_b to be left as they were, one was modified")


@pytest.mark.robust
@pytest.mark.parametrize("kwargs, why", [
    ({"pred_b": [1, 0, 1]}, "pred_b has 3 predictions for 4 examples"),
    ({"pred_b": [[0.2, 0.8]] * 4}, "pred_a is (4,) and pred_b is (4, 2)"),
    ({"n_boot": 0}, "n_boot = 0"),
    ({"alpha": 2.0}, "alpha = 2"),
], ids=["length_mismatch", "shape_mismatch", "n_boot_zero", "alpha_two"])
def test_paired_bootstrap_diff_refuses_invalid_inputs(es, kwargs, why):
    args = {"pred_a": [1, 0, 0, 1], "pred_b": [1, 1, 0, 1], "n_boot": 10}
    args.update(kwargs)
    assert_raises(es.paired_bootstrap_diff, accuracy, [1, 0, 1, 1], args.pop("pred_a"), args.pop("pred_b"),
                  why=why, **args)


# ================================================================== mcnemar_test (B9.16)
def mc_reference(b, c, exact):
    m = b + c
    if m == 0:
        return 1.0
    if exact:
        return float(min(1.0, stats.binomtest(min(b, c), m, 0.5).pvalue))
    return float(stats.chi2.sf((abs(b - c) - 1) ** 2 / m, df=1))


def labels_with(b, c, agree_right=40, agree_wrong=7):
    """y, A and B with exactly b examples A-right/B-wrong and c examples A-wrong/B-right."""
    rows = [(1, 1, 1)] * agree_right + [(1, 0, 0)] * agree_wrong + [(1, 1, 0)] * b + [(1, 0, 1)] * c
    y, a, bb = (np.array(col) for col in zip(*rows))
    return y, a, bb


def mc_result(result):
    if not isinstance(result, tuple) or len(result) != 3:
        _fail(f"expected mcnemar_test to return a tuple (b, c, p_value), got {type(result).__name__}")
    b, c, p = result
    for value, name in ((b, "b"), (c, "c")):
        if isinstance(value, (bool, np.bool_)) or not isinstance(value, numbers.Integral):
            _fail(f"expected {name} to be a whole number (int), got {type(value).__name__} {value!r}")
    return int(b), int(c), number(p, "the p-value of mcnemar_test")


@pytest.mark.core
def test_mcnemar_test_docstring_examples(es):
    b, c, p = mc_result(es.mcnemar_test(Y_DOC, A_DOC, B_DOC))
    if (b, c) != (3, 0) or not math.isclose(p, 0.25, abs_tol=1e-12):
        _fail(f"expected (3, 0, 0.25) for the docstring example (exact test), got ({b}, {c}, {p:.6g})")
    p_chi = mc_result(es.mcnemar_test(Y_DOC, A_DOC, B_DOC, exact=False))[2]
    if not math.isclose(p_chi, 0.24821307898992362, rel_tol=1e-9):
        _fail(f"expected p = 0.2482 with exact=False ((|3 − 0| − 1)² / 3 = 1.333, chi-square with 1 degree of "
              f"freedom), got {p_chi:.6g}")


@pytest.mark.core
@pytest.mark.parametrize("b, c, exact", [
    (8, 2, True), (2, 8, True), (12, 12, True), (30, 14, False), (14, 30, False), (40, 40, False), (60, 31, False),
], ids=["8_2_exact", "2_8_exact", "12_12_exact", "30_14_chi2", "14_30_chi2", "40_40_chi2", "60_31_chi2"])
def test_mcnemar_test_matches_scipy(es, b, c, exact):
    y, a, bb = labels_with(b, c)
    got_b, got_c, p = mc_result(es.mcnemar_test(y, a, bb, exact=exact))
    if (got_b, got_c) != (b, c):
        _fail(f"expected b = {b} (A right, B wrong) and c = {c} (A wrong, B right), got b = {got_b}, c = {got_c} "
              "(the examples where both are right or both wrong do not count)")
    want = mc_reference(b, c, exact)
    if not math.isclose(p, want, rel_tol=1e-9, abs_tol=1e-15):
        test = "exact binomial test" if exact else "chi-square with continuity correction (|b − c| − 1)² / (b + c)"
        _fail(f"expected p = {want:.6g} ({test}), got {p:.6g}")


@needs_statsmodels
@pytest.mark.core
@pytest.mark.parametrize("b, c, exact", [(9, 3, True), (21, 7, False), (5, 5, False), (0, 6, True)],
                         ids=["9_3_exact", "21_7_chi2", "5_5_chi2", "0_6_exact"])
def test_mcnemar_test_matches_statsmodels(es, b, c, exact):
    y, a, bb = labels_with(b, c)
    want = sm_mcnemar([[40, b], [c, 7]], exact=exact, correction=True).pvalue
    p = mc_result(es.mcnemar_test(y, a, bb, exact=exact))[2]
    if not math.isclose(p, float(want), rel_tol=1e-9, abs_tol=1e-15):
        _fail(f"expected p = {float(want):.6g} (statsmodels mcnemar, exact={exact}, correction=True), got {p:.6g}")


@pytest.mark.core
@pytest.mark.parametrize("b, c, rule", [(16, 8, "exact"), (17, 8, "chi2")], ids=["24_exact", "25_chi2"])
def test_mcnemar_test_switches_to_chi2_at_25_disagreements(es, b, c, rule):
    y, a, bb = labels_with(b, c)
    p = mc_result(es.mcnemar_test(y, a, bb))[2]
    want = mc_reference(b, c, rule == "exact")
    if not math.isclose(p, want, rel_tol=1e-9):
        _fail(f"expected the {'exact test' if rule == 'exact' else 'corrected chi-square'} for b + c = {b + c} with "
              f"exact=None (exact below 25 disagreements): p = {want:.6g}, got {p:.6g}")


@pytest.mark.core
def test_mcnemar_test_without_disagreement_gives_p_one(es):
    y = np.array([1, 0, 1, 1, 0])
    for exact in (None, True, False):
        b, c, p = mc_result(es.mcnemar_test(y, y.copy(), y.copy(), exact=exact))
        if (b, c, p) != (0, 0, 1.0):
            _fail(f"expected (0, 0, 1.0) when A and B never disagree (exact={exact}), got ({b}, {c}, {p})")


@pytest.mark.robust
def test_mcnemar_test_accepts_string_labels_and_lists(es):
    y = ["chat", "chien", "chat", "oiseau", "chien", "chat"]
    a = ["chat", "chien", "chien", "oiseau", "chien", "chat"]
    b = ["chat", "chat", "chat", "chat", "chien", "chat"]
    got = mc_result(es.mcnemar_test(y, a, b))
    if got[:2] != (2, 1):
        _fail(f"expected b = 2 and c = 1 with string labels (a prediction is right when it equals y_true), "
              f"got b = {got[0]}, c = {got[1]}")


@pytest.mark.robust
@pytest.mark.parametrize("args, why", [
    (([1, 0, 1], [1, 0], [1, 1, 1]), "pred_a has 2 labels for 3 examples"),
    (([], [], []), "there is no example"),
    (([[1, 0]], [[1, 0]], [[0, 0]]), "the inputs are 2-D"),
], ids=["length_mismatch", "empty", "two_d"])
def test_mcnemar_test_refuses_invalid_inputs(es, args, why):
    assert_raises(es.mcnemar_test, *args, why=why)


# ================================================================== permutation_test (B9.16)
def pair_result(result):
    if not isinstance(result, tuple) or len(result) != 2:
        _fail(f"expected permutation_test to return a tuple (diff, p_value), got {type(result).__name__}")
    return number(result[0], "the difference"), number(result[1], "the p-value")


@pytest.mark.core
def test_permutation_test_docstring_example(es):
    got = pair_result(es.permutation_test(accuracy, Y_DOC, A_DOC, B_DOC, n_perm=200, seed=0))
    assert_close(got, perm_reference(accuracy, Y_DOC, A_DOC, B_DOC, 200, 0),
                 "permutation_test(accuracy, y, a, b, n_perm=200, seed=0) of the docstring (≈ (0.3, 0.303))")


@pytest.mark.core
@pytest.mark.parametrize("name, metric, data", [
    ("accuracy", accuracy, "labels"), ("AUC", roc_auc_score, "scores"),
    ("top-1 accuracy of (n, 3) probabilities", top1, "proba"),
], ids=["accuracy", "auc", "proba_2d"])
def test_permutation_test_matches_the_prescribed_draws(es, name, metric, data):
    if data == "labels":
        y, a, b = two_models(n=120, seed=13)
    elif data == "scores":
        y, a, b = scores_data(n=100, seed=6)
    else:
        rng = np.random.default_rng(2)
        y = rng.integers(0, 3, size=60)
        a = rng.dirichlet(np.ones(3), size=60)
        a[np.arange(60), y] += 0.5
        b = rng.dirichlet(np.ones(3), size=60)
    want = perm_reference(metric, y, a, b, 300, 17)
    got = pair_result(es.permutation_test(metric, y, a, b, n_perm=300, seed=17))
    assert_close(got, want, f"(diff, p_value) of the {name} with n_perm=300, seed=17 (one rng.random(n) < 0.5 "
                            "per permutation, |d*| ≥ |d| − 1e-12, p = (C + 1) / (n_perm + 1))")


@pytest.mark.core
def test_permutation_test_agrees_with_scipy_exact_enumeration(es):
    y = np.array([1, 0, 1, 1, 0, 1, 0, 1, 1, 0, 1, 1])
    a = np.array([1, 0, 1, 1, 0, 1, 0, 1, 0, 0, 1, 1])
    b = np.array([0, 0, 1, 0, 1, 1, 0, 1, 1, 0, 0, 1])
    res = stats.permutation_test((a, b), lambda x1, x2: np.mean(x1 == y) - np.mean(x2 == y),
                                 permutation_type="samples", vectorized=False, n_resamples=10_000)
    p = pair_result(es.permutation_test(accuracy, y, a, b, n_perm=4000, seed=0))[1]
    if abs(p - res.pvalue) > 0.03:
        _fail(f"expected p ≈ {res.pvalue:.4f} (scipy.stats.permutation_test, every one of the 2^12 swaps "
              f"enumerated) within 0.03, got {p:.4f}")


@pytest.mark.core
def test_permutation_test_of_identical_models_gives_p_one(es):
    y, a, _ = two_models(n=40, seed=3)
    diff, p = pair_result(es.permutation_test(accuracy, y, a, a.copy(), n_perm=99))
    if diff != 0.0 or p != 1.0:
        _fail(f"expected (0.0, 1.0) for a model compared with itself (every permutation is as extreme), got "
              f"({diff}, {p}) (count |d*| ≥ |d| − 1e-12, then (C + 1) / (n_perm + 1))")


@pytest.mark.core
def test_permutation_test_sees_a_clear_gap_and_never_returns_zero(es):
    y, a, b = two_models(n=400, seed=4, acc_a=0.95, acc_b=0.6, overlap=0.0)
    diff, p = pair_result(es.permutation_test(accuracy, y, a, b, n_perm=199))
    if not math.isclose(p, 1 / 200):
        _fail(f"expected p = 1 / (199 + 1) = 0.005 when no permutation reaches a gap of {diff:.2f}, got {p:.4g} "
              "(the + 1 of (C + 1) / (n_perm + 1): a p-value is never 0)")


@pytest.mark.robust
@pytest.mark.parametrize("kwargs, why", [
    ({"pred_b": [1, 0, 1]}, "pred_b has 3 predictions for 4 examples"),
    ({"pred_b": [[0.2, 0.8]] * 4}, "pred_a is (4,) and pred_b is (4, 2)"),
    ({"n_perm": 0}, "n_perm = 0"),
], ids=["length_mismatch", "shape_mismatch", "n_perm_zero"])
def test_permutation_test_refuses_invalid_inputs(es, kwargs, why):
    args = {"pred_a": [1, 0, 0, 1], "pred_b": [1, 1, 0, 1], "n_perm": 10}
    args.update(kwargs)
    assert_raises(es.permutation_test, accuracy, [1, 0, 1, 1], args.pop("pred_a"), args.pop("pred_b"), why=why, **args)


@pytest.mark.robust
def test_permutation_test_leaves_inputs_unchanged(es):
    y, a, b = two_models(n=50, seed=1)
    copies = (y.copy(), a.copy(), b.copy())
    es.permutation_test(accuracy, y, a, b, n_perm=20)
    if not all(np.array_equal(x, c) for x, c in zip((y, a, b), copies)):
        _fail("expected y_true, pred_a and pred_b to be left as they were, one was modified "
              "(build the swapped predictions with np.where, without writing into the inputs)")


# ================================================================== sample_size_for_gap (B9.20)
def power_at(n, p1, gap, alpha):
    """Power of the two-sided pooled z-test with n examples per group (the far tail neglected), with scipy.stats.norm."""
    p2 = p1 + gap
    p_bar = (p1 + p2) / 2
    z_a = stats.norm.ppf(1 - alpha / 2)
    return stats.norm.cdf((abs(gap) * math.sqrt(n) - z_a * math.sqrt(2 * p_bar * (1 - p_bar)))
                          / math.sqrt(p1 * (1 - p1) + p2 * (1 - p2)))


def size_result(result):
    if isinstance(result, (bool, np.bool_)) or not isinstance(result, numbers.Integral):
        _fail(f"expected a whole number of examples (int), got {type(result).__name__} {result!r} "
              "(round up with math.ceil and return an int)")
    return int(result)


@pytest.mark.core
def test_sample_size_for_gap_docstring_examples(es):
    for args, want in (((0.80, 0.02), 6039), ((0.5, 0.05), 1565)):
        got = size_result(es.sample_size_for_gap(*args))
        if got != want:
            _fail(f"expected sample_size_for_gap{args} = {want} (power 0.8, alpha 0.05), got {got}")


@pytest.mark.core
@pytest.mark.parametrize("p, gap, power, alpha", [
    (0.80, 0.02, 0.8, 0.05), (0.80, -0.02, 0.8, 0.05), (0.5, 0.1, 0.9, 0.05), (0.03, 0.006, 0.8, 0.05),
    (0.9, 0.01, 0.8, 0.01), (0.7, 0.05, 0.5, 0.1),
], ids=["p80_gap2", "p80_gap_minus2", "p50_gap10_power90", "p3_gap06", "p90_alpha01", "p70_power50"])
def test_sample_size_for_gap_reaches_the_power_at_n_not_before(es, p, gap, power, alpha):
    n = size_result(es.sample_size_for_gap(p, gap, power=power, alpha=alpha))
    at_n, before = power_at(n, p, gap, alpha), power_at(n - 1, p, gap, alpha)
    if not (at_n >= power - 1e-9 and before < power + 1e-9):
        _fail(f"expected the smallest n whose z-test reaches a power of {power}: power({n}) = {at_n:.5f}, "
              f"power({n - 1}) = {before:.5f} (scipy.stats.norm)")


@pytest.mark.core
def test_sample_size_for_gap_gives_the_power_in_a_simulation(es):
    p, gap = 0.6, 0.05
    n = size_result(es.sample_size_for_gap(p, gap))
    rng = np.random.default_rng(0)
    sims = 6000
    x1, x2 = rng.binomial(n, p, sims), rng.binomial(n, p + gap, sims)
    p1, p2 = x1 / n, x2 / n
    pooled = (x1 + x2) / (2 * n)
    z = (p2 - p1) / np.sqrt(2 * pooled * (1 - pooled) / n)
    seen = float(np.mean(np.abs(z) > stats.norm.ppf(0.975)))
    if not 0.77 <= seen <= 0.83:
        _fail(f"expected about 80 % of {sims} simulated A/B tests with n = {n} per group to see the gap of 5 points "
              f"(between 77 and 83 %), got {100 * seen:.1f} %")


@needs_statsmodels
@pytest.mark.core
def test_sample_size_for_gap_is_close_to_statsmodels(es):
    for p, gap in ((0.8, 0.02), (0.5, 0.05), (0.1, 0.03)):
        n = size_result(es.sample_size_for_gap(p, gap))
        want = NormalIndPower().solve_power(effect_size=proportion_effectsize(p + gap, p), alpha=0.05, power=0.8,
                                            ratio=1.0, alternative="two-sided")
        if abs(n / want - 1) > 0.05:
            _fail(f"expected n close to statsmodels NormalIndPower ({want:.0f}, arcsine effect size) within 5 %, "
                  f"got {n} for p = {p}, gap = {gap}")


@pytest.mark.core
def test_sample_size_for_gap_grows_as_the_gap_shrinks(es):
    n1, n2 = size_result(es.sample_size_for_gap(0.8, 0.04)), size_result(es.sample_size_for_gap(0.8, 0.02))
    if not 3.5 <= n2 / n1 <= 4.5:
        _fail(f"expected about 4 times more examples for a gap twice as small (1/gap²), got {n1} then {n2}")


@pytest.mark.robust
@pytest.mark.parametrize("kwargs, why", [
    ({"p": 0.0}, "p = 0"), ({"p": 1.2}, "p = 1.2"), ({"gap": 0.0}, "gap = 0"),
    ({"p": 0.95, "gap": 0.1}, "p + gap = 1.05"), ({"power": 1.0}, "power = 1"), ({"power": 80}, "power = 80 (a percentage)"),
    ({"alpha": 0.0}, "alpha = 0"),
], ids=["p_zero", "p_above_one", "gap_zero", "p_plus_gap_above_one", "power_one", "power_percent", "alpha_zero"])
def test_sample_size_for_gap_refuses_invalid_inputs(es, kwargs, why):
    args = {"p": 0.8, "gap": 0.02, "power": 0.8, "alpha": 0.05}
    args.update(kwargs)
    assert_raises(es.sample_size_for_gap, why=why, **args)
