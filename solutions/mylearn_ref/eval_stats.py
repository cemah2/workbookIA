"""Evaluation statistics — mylearn, chapter B9 (Mesurer sans se mentir).

How sure is a score? A percentile bootstrap interval for any metric, a paired bootstrap
interval for the difference between two models scored on the same examples, McNemar's
test and a paired permutation test to compare two models, and the number of examples
needed to see a given gap between two proportions.

Reference implementation.
"""

from __future__ import annotations

import math
import operator
from statistics import NormalDist
from typing import Callable

import numpy as np
from numpy.typing import ArrayLike

_EXACT_BELOW = 25          # mcnemar_test(exact=None): exact binomial test when b + c < 25
_TIE = 1e-12               # permutation_test: |d*| >= |d| - _TIE counts as "at least as extreme" (rounding)


def _count(value, name: str, minimum: int = 1) -> int:
    """A whole number argument (Python or NumPy integer, bool refused) of at least ``minimum``."""
    if isinstance(value, (bool, np.bool_)):
        raise TypeError(f"{name} must be an integer, got a bool")
    try:
        value = operator.index(value)
    except TypeError:
        raise TypeError(f"{name} must be an integer, got {type(value).__name__}") from None
    if value < minimum:
        raise ValueError(f"{name} must be >= {minimum}, got {value}")
    return value


def _open_unit(value, name: str) -> float:
    """A float strictly between 0 and 1."""
    value = float(value)
    if not 0.0 < value < 1.0:
        raise ValueError(f"{name} must be strictly between 0 and 1, got {value}")
    return value


def _paired(y_true, *preds, names=("y_pred",)) -> tuple[np.ndarray, ...]:
    """Copies of y_true and the predictions, all with the same first dimension (at least 2 examples)."""
    y = np.array(y_true)
    if y.ndim == 0:
        raise ValueError("y_true must be an array of examples, got a scalar")
    arrays = [np.array(p) for p in preds]
    n = len(y)
    for name, arr in zip(names, arrays):
        if arr.ndim == 0 or len(arr) != n:
            raise ValueError(f"{name} must have one prediction per example: {n} examples in y_true, "
                             f"got shape {arr.shape}")
    if n < 2:
        raise ValueError(f"at least 2 examples are needed, got {n}")
    return (y, *arrays)


def bootstrap_ci(
    metric_fn: Callable[[np.ndarray, np.ndarray], float],
    y_true: ArrayLike,
    y_pred: ArrayLike,
    n_boot: int = 1000,
    seed: int = 0,
    alpha: float = 0.05,
) -> tuple[float, float, float]:
    """Percentile bootstrap confidence interval of a metric (reference)."""
    n_boot = _count(n_boot, "n_boot")
    alpha = _open_unit(alpha, "alpha")
    y, pred = _paired(y_true, y_pred)
    n = len(y)
    estimate = float(metric_fn(y, pred))
    rng = np.random.default_rng(seed)
    values = np.empty(n_boot)
    for b in range(n_boot):
        index = rng.integers(0, n, size=n)                      # one resample of the examples, with replacement
        values[b] = metric_fn(y[index], pred[index])
    low, high = np.percentile(values, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return estimate, float(low), float(high)


def paired_bootstrap_diff(
    metric_fn: Callable[[np.ndarray, np.ndarray], float],
    y_true: ArrayLike,
    pred_a: ArrayLike,
    pred_b: ArrayLike,
    n_boot: int = 1000,
    seed: int = 0,
    alpha: float = 0.05,
) -> tuple[float, float, float]:
    """Paired bootstrap confidence interval of metric(A) - metric(B) (reference)."""
    n_boot = _count(n_boot, "n_boot")
    alpha = _open_unit(alpha, "alpha")
    y, a, b_pred = _paired(y_true, pred_a, pred_b, names=("pred_a", "pred_b"))
    if a.shape != b_pred.shape:
        raise ValueError(f"pred_a and pred_b must have the same shape, got {a.shape} and {b_pred.shape}")
    n = len(y)
    diff = float(metric_fn(y, a)) - float(metric_fn(y, b_pred))
    rng = np.random.default_rng(seed)
    values = np.empty(n_boot)
    for k in range(n_boot):
        index = rng.integers(0, n, size=n)                      # the same examples for both models: the pairing
        values[k] = float(metric_fn(y[index], a[index])) - float(metric_fn(y[index], b_pred[index]))
    low, high = np.percentile(values, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return diff, float(low), float(high)


def _chi2_1_sf(x: float) -> float:
    """P(chi-square with 1 degree of freedom > x) = P(|Z| > sqrt(x)) = erfc(sqrt(x / 2))."""
    return math.erfc(math.sqrt(x / 2.0))


def mcnemar_test(
    y_true: ArrayLike,
    pred_a: ArrayLike,
    pred_b: ArrayLike,
    exact: bool | None = None,
) -> tuple[int, int, float]:
    """McNemar's test of two classifiers scored on the same examples (reference)."""
    y = np.array(y_true)
    a, b_pred = np.array(pred_a), np.array(pred_b)
    if y.ndim != 1 or a.ndim != 1 or b_pred.ndim != 1:
        raise ValueError(f"y_true, pred_a and pred_b must be 1-D, got shapes {y.shape}, {a.shape} and {b_pred.shape}")
    if not len(y) == len(a) == len(b_pred):
        raise ValueError(f"y_true, pred_a and pred_b must have the same length, got {len(y)}, {len(a)} and "
                         f"{len(b_pred)}")
    if len(y) == 0:
        raise ValueError("no example: y_true is empty")
    right_a, right_b = a == y, b_pred == y
    b = int(np.sum(right_a & ~right_b))
    c = int(np.sum(~right_a & right_b))
    m = b + c
    if m == 0:
        return b, c, 1.0
    if exact is None:
        exact = m < _EXACT_BELOW
    if exact:
        k = min(b, c)
        tail = sum(math.comb(m, i) for i in range(k + 1)) / 2 ** m      # P(Bin(m, 1/2) <= min(b, c))
        return b, c, float(min(1.0, 2 * tail))
    statistic = (abs(b - c) - 1) ** 2 / m                              # continuity correction (Edwards)
    return b, c, float(_chi2_1_sf(statistic))


def permutation_test(
    metric_fn: Callable[[np.ndarray, np.ndarray], float],
    y_true: ArrayLike,
    pred_a: ArrayLike,
    pred_b: ArrayLike,
    n_perm: int = 1000,
    seed: int = 0,
) -> tuple[float, float]:
    """Paired permutation test of metric(A) - metric(B) (reference)."""
    n_perm = _count(n_perm, "n_perm")
    y, a, b_pred = _paired(y_true, pred_a, pred_b, names=("pred_a", "pred_b"))
    if a.shape != b_pred.shape:
        raise ValueError(f"pred_a and pred_b must have the same shape, got {a.shape} and {b_pred.shape}")
    n = len(y)
    observed = float(metric_fn(y, a)) - float(metric_fn(y, b_pred))
    rng = np.random.default_rng(seed)
    extreme = 0
    for _ in range(n_perm):
        swap = (rng.random(n) < 0.5).reshape((n,) + (1,) * (a.ndim - 1))
        a_star, b_star = np.where(swap, b_pred, a), np.where(swap, a, b_pred)
        d_star = float(metric_fn(y, a_star)) - float(metric_fn(y, b_star))
        if abs(d_star) >= abs(observed) - _TIE:
            extreme += 1
    return observed, (extreme + 1) / (n_perm + 1)


def sample_size_for_gap(p: float, gap: float, power: float = 0.8, alpha: float = 0.05) -> int:
    """Examples per group to detect a gap between two proportions (reference)."""
    p1 = _open_unit(p, "p")
    gap = float(gap)
    if gap == 0.0 or not math.isfinite(gap):
        raise ValueError(f"gap must be a non-zero difference of proportions, got {gap}")
    p2 = p1 + gap
    if not 0.0 < p2 < 1.0:
        raise ValueError(f"p + gap must be strictly between 0 and 1, got {p2}")
    power = _open_unit(power, "power")
    alpha = _open_unit(alpha, "alpha")
    z = NormalDist()
    z_alpha, z_beta = z.inv_cdf(1 - alpha / 2), z.inv_cdf(power)
    p_bar = (p1 + p2) / 2
    numerator = z_alpha * math.sqrt(2 * p_bar * (1 - p_bar)) + z_beta * math.sqrt(p1 * (1 - p1) + p2 * (1 - p2))
    return int(math.ceil(numerator ** 2 / gap ** 2 - 1e-9))
