"""Tests of wb.tabular_data: the synthetic deliveries of chapter 14 (part E)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from wb import tabular_data as td


def test_same_seed_same_rows_other_seed_other_rows():
    X1, y1 = td.make_deliveries(500, seed=3)
    X2, y2 = td.make_deliveries(500, seed=3)
    X3, y3 = td.make_deliveries(500, seed=4)
    pd.testing.assert_frame_equal(X1, X2)
    assert np.array_equal(y1, y2)
    assert not X1.equals(X3)


def test_columns_dtypes_and_categories():
    X, y = td.make_deliveries(2000, seed=0)
    assert list(X.columns) == td.COLUMNS
    for column, categories in (("carrier", td.CARRIERS), ("city", td.CITIES), ("weather", td.WEATHERS)):
        assert isinstance(X[column].dtype, pd.CategoricalDtype), column
        assert list(X[column].cat.categories) == categories        # the same categories in every sample
    assert set(td.CATEGORICAL) | set(td.NUMERIC) == set(td.COLUMNS)
    assert y.dtype == np.int64 and set(np.unique(y)) <= {0, 1}
    assert X["order_ref"].is_unique
    assert X["hour"].between(7, 21).all() and X["weekday"].between(0, 6).all()
    assert 0.02 < X["weather"].isna().mean() < 0.08          # 5 % of missing weathers
    assert X[["distance_km", "drive_min", "weight_kg", "order_ref"]].notna().all().all()


def test_labels_follow_the_true_probability():
    X, y = td.make_deliveries(30_000, seed=1)
    p = td.true_proba(X)
    assert 0.18 < y.mean() < 0.30
    assert abs(y.mean() - p.mean()) < 0.01                    # the labels are drawn from p
    late_rate_high = y[p > 0.5].mean()
    assert late_rate_high > 0.55                              # and p sorts them
    assert np.allclose(1 / (1 + np.exp(-td.true_logit(X))), p)


def test_the_effects_are_those_of_the_docstring():
    X, _ = td.make_deliveries(4000, seed=2)
    base = X.iloc[[0]].copy()
    base[["distance_km", "hour", "weekday", "weight_kg"]] = [20.0, 10, 2, 3.0]
    base["carrier"] = pd.Categorical(["Expressa"], categories=td.CARRIERS)
    base["weather"] = pd.Categorical(["sec"], categories=td.WEATHERS)

    def logit(**changes):
        row = base.copy()
        for name, value in changes.items():
            row[name] = pd.Categorical([value], categories=row[name].cat.categories) if name in td.CATEGORICAL else value
        return float(td.true_logit(row)[0])

    assert logit(distance_km=25.1) - logit(distance_km=25.0) == pytest.approx(0.9 + 0.002)   # the jump beyond 25 km
    assert logit(weather="neige") - logit() == pytest.approx(1.2 + 1.8)                      # Expressa in the snow
    assert logit(hour=19, weekday=6) - logit() == pytest.approx(0.3 + 0.7)
    missing = base.copy()
    missing["weather"] = pd.Categorical([None], categories=td.WEATHERS)
    assert float(td.true_logit(missing)[0]) - logit() == pytest.approx(0.35)


def test_city_frequencies_are_unequal_and_every_city_appears():
    X, _ = td.make_deliveries(30_000, seed=0)
    counts = X["city"].value_counts()
    assert (counts > 0).all() and len(counts) == 100
    assert counts.max() > 8 * counts.min()


def test_invalid_size_is_refused():
    with pytest.raises(ValueError, match="at least 1"):
        td.make_deliveries(0)
