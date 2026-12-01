"""Tests of the SQL queries that the learner writes in the notebook of chapter B10 (one variable per query).

    The notebook runs them for you (``wb.sqldata.query_tests``): it writes your queries to a JSON file and passes
    its path in the environment variable ``WB_B10_QUERIES``. Without it, ``pytest`` skips them (learner mode) or
    reports them not written yet (``--impl=stubs``).
    pytest tests/test_chb10_queries.py --impl=ref   # the reference queries (solutions/b10_sql/queries.py)

Each query runs on a fresh in-memory copy of the database of the chapter (``wb.sqldata.connect()``) and its whole
result is compared with an oracle written in **pandas** on the same tables (never with another query): the same
column names, in the same order, the same number of rows, the same values (floats with rtol=1e-9; ``gap_days``
with atol=1e-6 day, julianday being a float), in the order asked by the statement (every statement asks for an
ORDER BY).

One test function per exercise, so that each exercise runs its own group: ``-k test_b10_8_queries`` (B10.8),
``test_b10_11_queries`` (B10.11), ``test_b10_12_queries`` (B10.12), ``test_b10_13_queries`` (B10.13),
``test_b10_14_queries`` (B10.14), ``test_b10_19_queries`` (B10.19). A query not written yet (``...``) is reported
⏳. The first line of every failure message says what was expected.
"""

from __future__ import annotations

import json
import numbers
import os
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from wb import sqldata

ROOT = Path(__file__).resolve().parents[1]


# ------------------------------------------------------------------ the queries under test
def _reference() -> dict:
    import importlib.util

    spec = importlib.util.spec_from_file_location("b10_queries", ROOT / "solutions" / "b10_sql" / "queries.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.REFERENCE


@pytest.fixture(scope="module")
def queries(pytestconfig) -> dict:
    path = os.environ.get("WB_B10_QUERIES")
    if path:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    impl = pytestconfig.getoption("--impl")
    if impl == "ref":
        return _reference()
    if impl == "learner":                # run by hand without the notebook: nothing to test yet (a skip, not a failure)
        pytest.skip("les requêtes de B10 se testent depuis le notebook (wb.sqldata.query_tests les y passe)")
    return {}                            # --impl=stubs: every query is « not written yet » (⏳)


@pytest.fixture(scope="module")
def t() -> dict:
    """The tables, read once by pandas: the oracles never run SQL beyond SELECT *."""
    conn = sqldata.connect()
    try:
        return {name: pd.read_sql_query(f"SELECT * FROM {name}", conn)
                for name in ("penguins", "california", "customers", "products", "orders", "events")}
    finally:
        conn.close()


def run(queries: dict, name: str) -> pd.DataFrame:
    sql = queries.get(name)
    if not isinstance(sql, str) or not sql.strip():
        raise NotImplementedError(f"{name} : écris ta requête dans le notebook")
    conn = sqldata.connect()
    try:
        return pd.read_sql_query(sql, conn)
    except Exception as exc:  # noqa: BLE001
        raise AssertionError(f"expected the query {name} to run on the database, got {type(exc).__name__}: "
                             f"{str(exc).splitlines()[0] if str(exc) else ''}") from None
    finally:
        conn.close()


def _cell(value):
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return None
    if isinstance(value, np.generic):
        return value.item()
    return value


def compare(got: pd.DataFrame, want: pd.DataFrame, name: str, atol: float = 1e-12):
    columns = [str(c) for c in got.columns]
    if columns != list(want.columns):
        raise AssertionError(f"{name}: expected the columns {list(want.columns)} (names and order, use AS), "
                             f"got {columns}")
    if len(got) != len(want):
        raise AssertionError(f"{name}: expected {len(want)} rows, got {len(got)}")
    for i, (rg, rw) in enumerate(zip(got.itertuples(index=False), want.itertuples(index=False))):
        for col, a, b in zip(want.columns, map(_cell, rg), map(_cell, rw)):
            if a is None and b is None:
                continue
            if isinstance(a, numbers.Number) and isinstance(b, numbers.Number) and a is not None:
                ok = bool(np.isclose(float(a), float(b), rtol=1e-9, atol=atol))
            else:
                ok = a == b
            if not ok:
                raise AssertionError(f"{name}: expected {b!r} in the column {col!r} of row {i}, got {a!r} "
                                     f"(the rows are compared in the order the statement asks)\n"
                                     f"expected row {tuple(map(_cell, rw))}\n     got row {tuple(map(_cell, rg))}")


# ------------------------------------------------------------------ the oracles (pandas)
def paid(t):
    return t["orders"][t["orders"]["status"] == "paid"]


def o8a(t):
    p = t["penguins"]
    d = p[(p["island"] == "Biscoe") & (p["body_mass_g"] >= 5500)]
    d = d.sort_values(["body_mass_g", "penguin_id"], ascending=[False, True])
    return d[["penguin_id", "species", "sex", "body_mass_g"]]


def o8b(t):
    g = t["penguins"].groupby("species")
    return pd.DataFrame({"n": g.size(), "mean_mass": g["body_mass_g"].mean()}).reset_index().sort_values("species")


def o8c(t):
    d = t["penguins"].groupby(["species", "island"]).size().rename("n").reset_index()
    return d[d["n"] >= 52].sort_values(["n", "species"], ascending=[False, True])


def o8d(t):
    c = t["california"].assign(income_band=t["california"]["MedInc"].astype(int))
    g = c.groupby("income_band")
    d = pd.DataFrame({"n": g.size(), "mean_value": g["MedHouseVal"].mean()}).reset_index()
    return d[d["n"] >= 30].sort_values("income_band")


def o11a(t):
    d = paid(t).merge(t["products"], on="product_id")
    d = d.assign(category=d["category"].fillna("sans catégorie"), amount=d["quantity"] * d["unit_price"])
    return d.groupby("category")["amount"].sum().rename("revenue").reset_index().sort_values("revenue",
                                                                                            ascending=False)


def o11b(t):
    c = t["customers"]
    return c[~c["customer_id"].isin(t["orders"]["customer_id"])][["customer_id", "signup_date"]].sort_values(
        "customer_id")


def o11c(t):
    c = t["customers"]
    buyers = set(paid(t)["customer_id"])
    d = c.assign(buyer=c["customer_id"].isin(buyers)).groupby("channel")
    return pd.DataFrame({"n_customers": d.size(), "n_buyers": d["buyer"].sum().astype(int)}).reset_index()


def o11d(t):
    p = paid(t).assign(amount=lambda d: d["quantity"] * d["unit_price"])
    b = p.groupby("customer_id")["amount"].mean().rename("avg_basket").reset_index()
    b = b.merge(t["customers"][["customer_id", "country"]], on="customer_id")
    b["country"] = b["country"].fillna("inconnu")
    k = b.groupby("country")["avg_basket"].mean().rename("country_avg").reset_index()
    d = b.merge(k, on="country")
    d = d[d["avg_basket"] > 2 * d["country_avg"]].sort_values("customer_id")
    return d[["customer_id", "country", "avg_basket", "country_avg"]]


def o12a(t):
    c = t["customers"][["customer_id"]].copy()
    n = paid(t).groupby("customer_id").size()
    c["n_paid"] = c["customer_id"].map(n).fillna(0).astype(int)
    return c.sort_values("customer_id")


def o12b(t):
    o = t["orders"].groupby("customer_id").size().rename("n_orders")
    e = t["events"]
    k = e[e["event_type"] == "ticket"].groupby("customer_id").size().rename("n_tickets")
    return pd.concat([o, k], axis=1, join="inner").reset_index().sort_values("customer_id")


def o12c(t):
    d = t["orders"].merge(t["products"], on="product_id")
    d = d[d["category"].notna()]
    return d.groupby("category")["quantity"].mean().rename("mean_quantity").reset_index().sort_values("category")


def o13a(t):
    e = t["events"].sort_values(["customer_id", "event_at", "event_id"], ascending=[True, False, False])
    return e.groupby("customer_id").head(1)[["customer_id", "event_at", "event_type"]].sort_values("customer_id")


def o13b(t):
    p = paid(t).sort_values(["customer_id", "ordered_at", "order_id"]).copy()
    stamp = pd.to_datetime(p["ordered_at"])
    p["gap_days"] = stamp.groupby(p["customer_id"]).diff().dt.total_seconds() / 86400
    return p[["customer_id", "order_id", "ordered_at", "gap_days"]]


def o13c(t):
    p = paid(t).assign(day=lambda d: d["ordered_at"].str[:10], amount=lambda d: d["quantity"] * d["unit_price"])
    d = p.groupby("day")["amount"].sum().rename("revenue").reset_index().sort_values("day")
    d["revenue_7"] = d["revenue"].rolling(7, min_periods=1).mean()
    return d


def o14(t):
    d = paid(t).merge(t["customers"], on="customer_id")
    d = d.assign(country=d["country"].fillna("inconnu"), year=d["ordered_at"].str[:4],
                 amount=d["quantity"] * d["unit_price"])
    return d.groupby(["country", "year"])["amount"].sum().rename("revenue").reset_index()


def o19a(t):
    d = t["orders"].groupby(["customer_id", "product_id", "ordered_at"]).size().rename("n").reset_index()
    return d[d["n"] > 1].sort_values(["customer_id", "ordered_at", "product_id"])


def o19b(t):
    clean = paid(t).drop(columns="order_id").drop_duplicates()
    d = clean.merge(t["products"], on="product_id")
    d = d[d["category"].notna()].assign(amount=lambda x: x["quantity"] * x["unit_price"])
    r = d.groupby(["category", "name", "product_id"])["amount"].sum().rename("revenue").reset_index()
    r = r.sort_values(["category", "revenue", "product_id"], ascending=[True, False, True])
    r["rank"] = r.groupby("category").cumcount() + 1
    return r[r["rank"] <= 2][["category", "name", "revenue", "rank"]]


def o19c(t):
    c = t["customers"].copy()
    c["cohort"] = c["signup_date"].str[:7]
    c["m0"] = c["signup_date"].str[:4].astype(int) * 12 + c["signup_date"].str[5:7].astype(int)
    sizes = c.groupby("cohort").size()
    p = paid(t)
    a = pd.DataFrame({"customer_id": p["customer_id"],
                      "m": p["ordered_at"].str[:4].astype(int) * 12 + p["ordered_at"].str[5:7].astype(int)})
    a = a.drop_duplicates().merge(c[["customer_id", "cohort", "m0"]], on="customer_id")
    a["month_offset"] = a["m"] - a["m0"]
    a = a[(a["month_offset"].between(0, 5)) & (a["cohort"] <= "2025-12")]
    d = a.groupby(["cohort", "month_offset"])["customer_id"].nunique().rename("active").reset_index()
    d["retention"] = d["active"] / d["cohort"].map(sizes)
    return d.sort_values(["cohort", "month_offset"])[["cohort", "month_offset", "retention"]]


ORACLES = {"Q8A": o8a, "Q8B": o8b, "Q8C": o8c, "Q8D": o8d,
           "Q11A": o11a, "Q11B": o11b, "Q11C": o11c, "Q11D": o11d,
           "Q12A": o12a, "Q12B": o12b, "Q12C": o12c,
           "Q13A": o13a, "Q13B": o13b, "Q13C": o13c,
           "Q14": o14,
           "Q19A": o19a, "Q19B": o19b, "Q19C": o19c}
ATOL = {"Q13B": 1e-6}


def _check(queries, t, name):
    compare(run(queries, name), ORACLES[name](t).reset_index(drop=True), name, ATOL.get(name, 1e-12))


@pytest.mark.parametrize("name", ["Q8A", "Q8B", "Q8C", "Q8D"])
def test_b10_8_queries(queries, t, name):
    _check(queries, t, name)


@pytest.mark.parametrize("name", ["Q11A", "Q11B", "Q11C", "Q11D"])
def test_b10_11_queries(queries, t, name):
    _check(queries, t, name)


@pytest.mark.parametrize("name", ["Q12A", "Q12B", "Q12C"])
def test_b10_12_queries(queries, t, name):
    _check(queries, t, name)


@pytest.mark.parametrize("name", ["Q13A", "Q13B", "Q13C"])
def test_b10_13_queries(queries, t, name):
    _check(queries, t, name)


@pytest.mark.parametrize("name", ["Q14"])
def test_b10_14_queries(queries, t, name):
    _check(queries, t, name)


@pytest.mark.parametrize("name", ["Q19A", "Q19B", "Q19C"])
def test_b10_19_queries(queries, t, name):
    _check(queries, t, name)


def test_b10_buggy_queries_fail_their_tests(t):
    """The three queries of 🐛 B10.12 as given are wrong: each fails its test (else the exercise teaches nothing)."""
    import importlib.util

    spec = importlib.util.spec_from_file_location("b10_queries", ROOT / "solutions" / "b10_sql" / "queries.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    for name, sql in module.BUGGY.items():
        with pytest.raises(AssertionError):
            _check({name: sql}, t, name)
