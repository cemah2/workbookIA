"""A synthetic tabular dataset with categorical features, for chapter 14 (« Le boosting tel qu'on l'utilise »).

Quick reference
---------------
>>> X, y = make_deliveries(30_000, seed=1430)   # deliveries of a parcel service: is the parcel late (y = 1)?
>>> X.dtypes["city"]                            # category: 100 cities, a few frequent, many rare
>>> true_proba(X)                               # the probability of being late that generated y (the oracle)
>>> CATEGORICAL, NUMERIC                        # the names of the columns

Each row is one delivery: ``distance_km``, ``drive_min`` (the planned driving time, close to a linear function of the
distance), ``weight_kg``, ``hour`` (7 to 21), ``weekday`` (0 = Monday … 6 = Sunday), ``carrier`` (5 carriers),
``city`` (100 cities, frequencies of a Zipf law: a few hundred deliveries for the largest, a few dozen for the
smallest), ``weather`` (``sec``, ``pluie``, ``neige``, ``orage``; 5 % missing) and ``order_ref`` (a reference number,
distinct for each delivery, unrelated to the target). The categorical columns have the pandas ``category`` dtype, with
the same categories in every sample (``HistGradientBoosting*(categorical_features="from_dtype")``, LightGBM and
XGBoost read them as categorical).

The log-odds of a late delivery is a sum of effects, chosen once for all (``WORLD_SEED``): an effect per city, per
carrier and per weather (a missing weather has its own effect), a jump of the risk beyond 25 km, the evening of the
weekend, heavy parcels, and two interactions (one carrier is much worse in snow and storms, another better in rain).
``true_proba`` computes it from the features alone: the log-loss of ``true_proba`` on a sample is the floor no model can
beat, except by chance. Two calls with the same ``seed`` give the same rows; another ``seed`` draws new deliveries in
the same world.
"""

from __future__ import annotations

import numpy as np

__all__ = ["CARRIERS", "WEATHERS", "CITIES", "CATEGORICAL", "NUMERIC", "COLUMNS", "WORLD_SEED", "make_deliveries",
           "true_proba", "true_logit"]

WORLD_SEED = 2014                     # the effects of the cities (one draw, the same for every sample)
N_CITIES = 100
CARRIERS = ["Rapido", "Colivit", "Postaline", "Expressa", "Velocity"]
WEATHERS = ["sec", "pluie", "neige", "orage"]
CITIES = [f"V{k:03d}" for k in range(N_CITIES)]
CATEGORICAL = ["carrier", "city", "weather"]
NUMERIC = ["distance_km", "drive_min", "weight_kg", "hour", "weekday", "order_ref"]
COLUMNS = ["distance_km", "drive_min", "weight_kg", "hour", "weekday", "carrier", "city", "weather", "order_ref"]

_CARRIER_P = [0.30, 0.25, 0.20, 0.15, 0.10]
_WEATHER_P = [0.60, 0.25, 0.08, 0.07]
_CARRIER_EFFECT = np.array([0.0, 0.3, -0.3, 0.4, -0.6])
_WEATHER_EFFECT = np.array([0.0, 0.5, 1.2, 0.9])
_MISSING_WEATHER_EFFECT = 0.35        # the weather is unknown: about its average effect
_MISSING_WEATHER = 0.05


def _world():
    rng = np.random.default_rng(WORLD_SEED)
    city_effect = rng.normal(0.0, 1.0, N_CITIES)
    popularity = 1.0 / np.arange(1, N_CITIES + 1) ** 0.8
    popularity = rng.permutation(popularity / popularity.sum())
    return city_effect, popularity


def true_logit(X) -> np.ndarray:
    """The log-odds of a late delivery, computed from the columns of ``X`` (a DataFrame of ``make_deliveries``)."""
    city_effect, _ = _world()
    city = np.asarray(X["city"].cat.codes, dtype=int)
    carrier = np.asarray(X["carrier"].cat.codes, dtype=int)
    weather = np.asarray(X["weather"].cat.codes, dtype=int)            # -1 when missing
    distance = np.asarray(X["distance_km"], dtype=float)
    hour = np.asarray(X["hour"], dtype=int)
    weekday = np.asarray(X["weekday"], dtype=int)
    weight = np.asarray(X["weight_kg"], dtype=float)
    weather_effect = np.where(weather >= 0, _WEATHER_EFFECT[np.maximum(weather, 0)], _MISSING_WEATHER_EFFECT)
    return (-2.6 + 0.9 * (distance > 25) + 0.02 * distance + city_effect[city] + _CARRIER_EFFECT[carrier]
            + weather_effect
            + 1.8 * ((carrier == 3) & (weather >= 2))                     # Expressa in snow and storms
            - 0.8 * ((carrier == 4) & (weather == 1))                     # Velocity in the rain
            + 0.3 * (hour >= 18) + 0.7 * ((hour >= 18) & (weekday >= 5))  # evenings, worse at the weekend
            + 0.8 * (weight > 15))


def true_proba(X) -> np.ndarray:
    """The probability that each delivery of ``X`` is late: the oracle that generated the labels."""
    return 1.0 / (1.0 + np.exp(-true_logit(X)))


def make_deliveries(n: int = 30_000, seed: int = 0):
    """``n`` deliveries drawn with ``np.random.default_rng(seed)``: a DataFrame ``X`` (columns ``COLUMNS``) and the
    labels ``y`` (int64, 1 = late), drawn from ``true_proba(X)``. About 22 % of the deliveries are late."""
    import pandas as pd

    if int(n) < 1:
        raise ValueError(f"n must be at least 1, got {n}")
    n = int(n)
    _, popularity = _world()
    rng = np.random.default_rng(seed)
    city = rng.choice(N_CITIES, n, p=popularity)
    carrier = rng.choice(len(CARRIERS), n, p=_CARRIER_P)
    weather = rng.choice(len(WEATHERS), n, p=_WEATHER_P)
    distance = np.round(np.exp(rng.normal(np.log(12.0), 0.7, n)), 1)
    drive = np.round(distance * 1.6 + rng.normal(0.0, 3.0, n) + 5.0, 0)
    weight = np.round(np.exp(rng.normal(np.log(3.0), 0.9, n)), 2)
    hour = rng.integers(7, 22, n)
    weekday = rng.integers(0, 7, n)
    missing = rng.random(n) < _MISSING_WEATHER
    weather_shown = [None if m else WEATHERS[k] for k, m in zip(weather, missing)]
    X = pd.DataFrame({
        "distance_km": distance, "drive_min": drive, "weight_kg": weight,
        "hour": hour.astype(np.int64), "weekday": weekday.astype(np.int64),
        "carrier": pd.Categorical([CARRIERS[k] for k in carrier], categories=CARRIERS),
        "city": pd.Categorical([CITIES[k] for k in city], categories=CITIES),
        "weather": pd.Categorical(weather_shown, categories=WEATHERS),
        "order_ref": (rng.permutation(n) + 100_000).astype(float),
    }, columns=COLUMNS)
    y = (rng.random(n) < true_proba(X)).astype(np.int64)
    return X, y
