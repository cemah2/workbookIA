"""Evaluation statistics — mylearn, chapter B9 (Mesurer sans se mentir).

How sure is a score? A percentile bootstrap interval for any metric, a paired bootstrap
interval for the difference between two models scored on the same examples, McNemar's
test and a paired permutation test to compare two models, and the number of examples
needed to see a given gap between two proportions.

NumPy and the standard library are enough (``math.comb``, ``math.erfc``,
``statistics.NormalDist``); ``scipy.stats`` is allowed too.

Complete every function that raises ``NotImplementedError``.
Check your work with ``python -m pytest tests/test_chb9_eval_stats.py -q`` (the tests
compare your code with scipy.stats, scikit-learn and, when installed, statsmodels).
"""

from __future__ import annotations

from typing import Callable

import numpy as np
from numpy.typing import ArrayLike


def bootstrap_ci(
    metric_fn: Callable[[np.ndarray, np.ndarray], float],
    y_true: ArrayLike,
    y_pred: ArrayLike,
    n_boot: int = 1000,
    seed: int = 0,
    alpha: float = 0.05,
) -> tuple[float, float, float]:
    """Percentile bootstrap confidence interval of a metric computed on test examples.

    The examples are resampled with replacement: for each of the ``n_boot`` resamples, in
    order, draw ``index = rng.integers(0, n, size=n)`` with ``rng = np.random.default_rng(seed)``
    (one call per resample) and compute ``metric_fn(y_true[index], y_pred[index])``. Drawing
    all the indices at once, ``rng.integers(0, n, size=(n_boot, n))``, gives the same indices,
    row by row. The interval keeps the central ``1 - alpha`` of these values.

    Parameters
    ----------
    metric_fn : callable
        ``metric_fn(y_true, y_pred) -> float``, e.g. ``sklearn.metrics.accuracy_score``,
        ``f1_score``, ``roc_auc_score`` (scores in ``y_pred``) or a RMSE.
    y_true : array-like of shape (n,)
        The truth of the n test examples.
    y_pred : array-like of shape (n,) or (n, k)
        The predictions (labels, scores or probabilities), one row per example.
    n_boot : int, default=1000
        Number of resamples, at least 1.
    seed : int, default=0
        Seed of ``np.random.default_rng``: the same seed gives the same interval.
    alpha : float, default=0.05
        ``1 - confidence level``, strictly between 0 and 1 (0.05 for a 95 % interval).

    Returns
    -------
    estimate : float
        ``metric_fn(y_true, y_pred)`` on all the examples (not the mean of the resamples).
    low, high : float
        The percentiles ``100 * alpha / 2`` and ``100 * (1 - alpha / 2)`` of the bootstrap
        values, by ``np.percentile`` (its default, linear method).

    Raises
    ------
    ValueError
        If ``y_pred`` does not have one row per example of ``y_true``, if there are fewer
        than 2 examples, if ``n_boot < 1`` or if ``alpha`` is not in (0, 1).

    Notes
    -----
    The metric must be defined on every resample (an AUC needs both classes: with a few
    dozen examples of each, a resample without one of them practically never happens).
    The inputs are never modified. Tested against a transcription of these draws, against
    ``scipy.stats.bootstrap(..., paired=True, method='percentile')`` within Monte Carlo
    tolerance, and by the coverage of the interval on simulated data.

    Examples
    --------
    >>> accuracy = lambda y, p: float(np.mean(y == p))
    >>> y = np.array([1, 0, 1, 1, 0, 1, 0, 1, 1, 0])
    >>> a = np.array([1, 0, 1, 0, 0, 1, 0, 1, 1, 1])
    >>> bootstrap_ci(accuracy, y, a, n_boot=200, seed=0)
    (0.8, 0.5975, 1.0)
    """
    raise NotImplementedError("bootstrap_ci: Ex B9.13")


def paired_bootstrap_diff(
    metric_fn: Callable[[np.ndarray, np.ndarray], float],
    y_true: ArrayLike,
    pred_a: ArrayLike,
    pred_b: ArrayLike,
    n_boot: int = 1000,
    seed: int = 0,
    alpha: float = 0.05,
) -> tuple[float, float, float]:
    """Paired bootstrap confidence interval of ``metric(A) - metric(B)``.

    Both models are scored on the same examples, so each resample keeps, for every drawn
    example, the predictions of **both** models: the same ``index`` (drawn exactly as in
    ``bootstrap_ci``) serves ``pred_a`` and ``pred_b``, and the resample is worth
    ``metric_fn(y_true[index], pred_a[index]) - metric_fn(y_true[index], pred_b[index])``.

    Parameters
    ----------
    metric_fn : callable
        As in ``bootstrap_ci``.
    y_true : array-like of shape (n,)
        The truth.
    pred_a : array-like of shape (n,) or (n, k)
        The predictions of model A (yours).
    pred_b : array-like, same shape as ``pred_a``
        The predictions of model B (the baseline).
    n_boot, seed, alpha
        As in ``bootstrap_ci``.

    Returns
    -------
    diff : float
        ``metric_fn(y_true, pred_a) - metric_fn(y_true, pred_b)`` on all the examples.
    low, high : float
        The percentiles ``100 * alpha / 2`` and ``100 * (1 - alpha / 2)`` of the resampled
        differences. For a score (higher is better), ``low > 0`` says A beats B at this level.

    Raises
    ------
    ValueError
        As ``bootstrap_ci``, and if ``pred_a`` and ``pred_b`` do not have the same shape.

    Examples
    --------
    >>> accuracy = lambda y, p: float(np.mean(y == p))
    >>> y = np.array([1, 0, 1, 1, 0, 1, 0, 1, 1, 0])
    >>> a = np.array([1, 0, 1, 0, 0, 1, 0, 1, 1, 1])
    >>> b = np.array([1, 1, 1, 0, 0, 0, 0, 1, 0, 1])
    >>> diff, low, high = paired_bootstrap_diff(accuracy, y, a, b, n_boot=200, seed=0)
    >>> round(diff, 3), round(low, 3), round(high, 3)
    (0.3, 0.0, 0.6)
    >>> paired_bootstrap_diff(accuracy, y, a, a, n_boot=50)  # the same model: no gap at all
    (0.0, 0.0, 0.0)
    """
    raise NotImplementedError("paired_bootstrap_diff: Ex B9.13")


def mcnemar_test(
    y_true: ArrayLike,
    pred_a: ArrayLike,
    pred_b: ArrayLike,
    exact: bool | None = None,
) -> tuple[int, int, float]:
    """McNemar's test of two classifiers scored on the same examples.

    Only the disagreements count: ``b`` examples where A is right and B wrong, ``c`` where A
    is wrong and B right (a prediction is right when it equals ``y_true``). Under the null
    hypothesis (A and B are as good as each other), each of the ``m = b + c`` disagreements is
    won by A or B at heads or tails.

    - exact test: ``p = min(1, 2 * P(Bin(m, 1/2) <= min(b, c)))``;
    - chi-square test with the continuity correction: ``chi2 = (|b - c| - 1) ** 2 / m``, and
      ``p = P(chi-square with 1 degree of freedom > chi2) = erfc(sqrt(chi2 / 2))`` (the
      formula is applied as written, even when ``b == c``);
    - ``m == 0``: no disagreement, ``p = 1.0``.

    Parameters
    ----------
    y_true, pred_a, pred_b : array-like of shape (n,)
        The truth and the labels predicted by A and B (any comparable labels: 0/1, strings…).
    exact : bool or None, default=None
        True: the exact binomial test; False: the corrected chi-square test; None: exact
        when ``b + c < 25``, chi-square otherwise.

    Returns
    -------
    b : int
        Number of examples where A is right and B wrong.
    c : int
        Number of examples where A is wrong and B right.
    p_value : float
        Two-sided p-value.

    Raises
    ------
    ValueError
        If the three inputs are not 1-D with the same length, or are empty.

    Notes
    -----
    Tested against ``statsmodels.stats.contingency_tables.mcnemar(table, exact=...,
    correction=True)`` when statsmodels is installed (it is on Colab), and against
    ``scipy.stats.binomtest`` and ``scipy.stats.chi2.sf`` otherwise.

    Examples
    --------
    >>> y = np.array([1, 0, 1, 1, 0, 1, 0, 1, 1, 0])
    >>> a = np.array([1, 0, 1, 0, 0, 1, 0, 1, 1, 1])
    >>> b = np.array([1, 1, 1, 0, 0, 0, 0, 1, 0, 1])
    >>> mcnemar_test(y, a, b)               # 3 disagreements, all won by A: exact test
    (3, 0, 0.25)
    >>> b_, c_, p = mcnemar_test(y, a, b, exact=False)
    >>> round(p, 4)
    0.2482
    """
    raise NotImplementedError("mcnemar_test: Ex B9.16")


def permutation_test(
    metric_fn: Callable[[np.ndarray, np.ndarray], float],
    y_true: ArrayLike,
    pred_a: ArrayLike,
    pred_b: ArrayLike,
    n_perm: int = 1000,
    seed: int = 0,
) -> tuple[float, float]:
    """Paired permutation test of ``d = metric(A) - metric(B)``.

    Under the null hypothesis, the two predictions of an example can be swapped. For each of
    the ``n_perm`` permutations, in order, draw ``swap = rng.random(n) < 0.5`` with
    ``rng = np.random.default_rng(seed)`` (one call per permutation; ``rng.random((n_perm, n))``
    gives the same draws, row by row): where ``swap`` is True,
    the example gives A's prediction to B and B's to A; compute
    ``d* = metric_fn(y_true, a*) - metric_fn(y_true, b*)``. Count the ``C`` permutations with
    ``|d*| >= |d| - 1e-12`` (at least as extreme; the ``1e-12`` absorbs rounding) and return
    ``p = (C + 1) / (n_perm + 1)``.

    Parameters
    ----------
    metric_fn : callable
        As in ``bootstrap_ci``.
    y_true : array-like of shape (n,)
        The truth.
    pred_a, pred_b : array-like of shape (n,) or (n, k), the same shape
        The predictions of A and of B (labels, scores or probabilities: a row is swapped
        as a whole).
    n_perm : int, default=1000
        Number of random permutations, at least 1.
    seed : int, default=0
        Seed of ``np.random.default_rng``.

    Returns
    -------
    diff : float
        The observed difference ``metric_fn(y_true, pred_a) - metric_fn(y_true, pred_b)``.
    p_value : float
        Two-sided p-value ``(C + 1) / (n_perm + 1)``, never 0.

    Raises
    ------
    ValueError
        If the predictions do not have one row per example, or not the same shape, if there
        are fewer than 2 examples, or if ``n_perm < 1``.

    Notes
    -----
    Tested against a transcription of these draws, and against
    ``scipy.stats.permutation_test(..., permutation_type='samples')``, which enumerates every
    swap when there are few examples.

    Examples
    --------
    >>> accuracy = lambda y, p: float(np.mean(y == p))
    >>> y = np.array([1, 0, 1, 1, 0, 1, 0, 1, 1, 0])
    >>> a = np.array([1, 0, 1, 0, 0, 1, 0, 1, 1, 1])
    >>> b = np.array([1, 1, 1, 0, 0, 0, 0, 1, 0, 1])
    >>> diff, p = permutation_test(accuracy, y, a, b, n_perm=200, seed=0)
    >>> round(diff, 3), round(p, 3)
    (0.3, 0.303)
    """
    raise NotImplementedError("permutation_test: Ex B9.16")


def sample_size_for_gap(p: float, gap: float, power: float = 0.8, alpha: float = 0.05) -> int:
    """Examples per group to detect a gap between two proportions (two-sided z-test).

    Group A has the proportion ``p1 = p`` (an accuracy, a conversion rate), group B
    ``p2 = p + gap``. With ``p_bar = (p1 + p2) / 2``, ``z_a = z_{1 - alpha / 2}`` and
    ``z_b = z_{power}`` (quantiles of the standard normal distribution)::

        n = (z_a * sqrt(2 * p_bar * (1 - p_bar)) + z_b * sqrt(p1 * (1 - p1) + p2 * (1 - p2))) ** 2 / gap ** 2

    rounded **up** to a whole number (a value within 1e-9 of a whole number counts as that
    number).

    Parameters
    ----------
    p : float
        Proportion of group A, strictly between 0 and 1.
    gap : float
        The difference to detect, not 0 (it may be negative); ``p + gap`` strictly between
        0 and 1.
    power : float, default=0.8
        Probability of seeing the gap when it is real, strictly between 0 and 1.
    alpha : float, default=0.05
        Level of the two-sided test, strictly between 0 and 1.

    Returns
    -------
    int
        The number of examples **per group** (an A/B test needs twice as many in all).

    Raises
    ------
    ValueError
        If ``p``, ``p + gap``, ``power`` or ``alpha`` is not strictly between 0 and 1, or if
        ``gap == 0``.

    Notes
    -----
    Tested with ``scipy.stats.norm``: the power of the z-test reaches ``power`` at ``n`` and
    not at ``n - 1``; by simulation; and against ``statsmodels.stats.power.NormalIndPower``
    when it is installed (it uses an arcsine effect size: a few % apart).

    Examples
    --------
    >>> sample_size_for_gap(0.80, 0.02)     # see 2 points of accuracy at 80 %
    6039
    >>> sample_size_for_gap(0.5, 0.05)
    1565
    """
    raise NotImplementedError("sample_size_for_gap: Ex B9.20")
