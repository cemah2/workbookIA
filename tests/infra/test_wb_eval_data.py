"""Tests of wb.eval_data (the data and simulations of bonus chapter B9)."""

from __future__ import annotations

import numpy as np
import pytest

from wb import eval_data


def test_california_split_is_frozen_and_labelled():
    a, b = eval_data.california(), eval_data.california()
    assert (len(a.X_train), len(a.X_test), len(a.X_val), len(a.X_pool)) == (15_480, 2_000, 1_000, 5_160)
    assert a.X_test.equals(b.X_test) and np.array_equal(a.y_test, b.y_test)
    assert np.array_equal(a.y_test, (a.r_test > a.threshold).astype(int))      # the class is the price above the median
    assert np.array_equal(a.X_test.to_numpy(), a.X_pool.iloc[:2000].to_numpy())  # the test is the start of the pool
    assert 0.45 < a.y_train.mean() < 0.55


def test_symmetric_data_and_windows():
    X, y = eval_data.symmetric_data(500, seed=3)
    X2, y2 = eval_data.symmetric_data(500, seed=3)
    assert X.shape == (500, 20) and np.array_equal(X, X2) and np.array_equal(y, y2)
    assert eval_data.window(19) == [19, 0, 1] and eval_data.window(0) == [0, 1, 2]


def test_null_cv_diffs_shape_and_determinism():
    d = eval_data.null_cv_diffs(seed=5, repeats=2)
    assert d.shape == (20,) and np.array_equal(d, eval_data.null_cv_diffs(seed=5, repeats=2))
    assert np.all(np.abs(d) <= 1)


def test_null_cv_diffs_are_centred_on_zero_across_datasets():
    """A and B are worth the same: the mean of the first-fold differences over many datasets is about 0."""
    means = [eval_data.null_cv_diffs(seed=s, repeats=1).mean() for s in range(40)]
    assert abs(np.mean(means)) < 0.02


class _Constant:
    def __init__(self, value):
        self.value = value

    def predict(self, X):
        return np.full(len(X), self.value)


def test_challenge_opens_once_and_tracks_the_model():
    ch = eval_data.challenge()
    assert (len(ch.X_train), len(ch.X_val)) == (3000, 1000)
    with pytest.raises(RuntimeError):
        ch.test_set()                                       # sealed before the opening
    model = _Constant(1)
    X_test, y_test = ch.open_test(model)
    assert X_test.shape == (2000, 8) and ch.openings == 1
    assert ch.same_model(model) and not ch.same_model(_Constant(0))
    with pytest.raises(RuntimeError):
        ch.open_test(model)
    assert ch.refused == 1
    X_again, _ = ch.test_set()
    assert np.array_equal(X_again, X_test)


def test_challenge_truth_is_measured_on_new_examples():
    ch = eval_data.challenge()
    ones, zeros = ch.truth(_Constant(1), _Constant(0), n=20_000)
    assert abs(ones + zeros - 1) < 1e-12 and 0.3 < ones < 0.7
