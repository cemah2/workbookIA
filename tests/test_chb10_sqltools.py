"""Tests of mylearn.sqltools (bonus chapter B10): oracle tests and properties.

    pytest tests/test_chb10_sqltools.py              # your code (mon_travail/mylearn/sqltools.py)
    pytest tests/test_chb10_sqltools.py --impl=ref   # the reference

Oracles: ``pandas.read_sql_query`` for ``query_df``; pandas on the whole table (``isna().sum()``, ``nunique()``,
``duplicated(subset).sum()``) for ``table_profile``; for ``point_in_time_features``, a pandas transcription of the
docstring (the three tables read in full, filtered by string comparison of the ISO dates, ``drop_duplicates`` for
the duplicated rows, ``groupby``), plus the property that rows dated ``as_of`` or later never move a feature (they
are added, removed and shuffled in a copy of the database).

The database is the one of the chapter (``wb.sqldata.connect()``: an in-memory copy of
``data/sql/workbook.sqlite``), and small tables built in each test. Your functions always receive a fresh copy:
nothing they do can change the reference file or another test.

Every test name starts with the name of the function it tests, so that each exercise runs its own group:
``-k "test_query_df_ or test_table_profile_"`` (B10.9), ``-k "test_point_in_time_features_"`` (B10.15).
Two tiers (markers ``core`` and ``robust``, pyproject.toml): ``core`` checks that the function computes the right
thing on the data of the chapter, ``robust`` the refusals, the edge cases and the types.

Contract precisions written in the statements of these exercises and checked here: ``query_df`` accepts leading
blank lines and ``--`` comment lines and any case (``select``, ``With``), keeps the column names of the query, even
when two columns share a name, and gives the default index; ``table_profile`` quotes the table and column names
(a table ``"order lines"`` works), refuses a table name that is not in ``sqlite_master`` (no SQL is ever pasted from
it) and gives Python or NumPy integers; ``point_in_time_features`` returns the integer columns as integers (int64),
excludes a customer who signed up on ``as_of`` itself, and counts an order at ``as_of - window_days`` 00:00:00 but
not one at ``as_of`` 00:00:00.
Values are compared with rtol=1e-9 (sums of prices in another order); counts exactly.
The first line of every failure message says what was expected (it is the line that ``pytest -rf`` shows).
"""

from __future__ import annotations

import datetime as dt
import numbers
import sqlite3

import numpy as np
import pandas as pd
import pytest

from wb import sqldata

pytestmark = pytest.mark.mylearn

COLUMNS = ["tenure_days", "n_orders", "revenue", "days_since_last", "n_tickets"]
INT_COLUMNS = ["tenure_days", "n_orders", "n_tickets"]
RTOL = 1e-9


@pytest.fixture
def sq(mylearn_module):
    return mylearn_module("sqltools")


@pytest.fixture
def shop():
    conn = sqldata.connect()
    yield conn
    conn.close()


@pytest.fixture(scope="module")
def tables():
    """The shop tables, read once by pandas (the oracle never calls the learner's code)."""
    conn = sqldata.connect()
    try:
        return {name: pd.read_sql_query(f"SELECT * FROM {name}", conn)
                for name in ("customers", "orders", "events", "penguins", "products", "california")}
    finally:
        conn.close()


# ------------------------------------------------------------------ helpers
def _fail(head: str, data: str = ""):
    raise AssertionError(head + (f"\n{data}" if data else "")) from None


def _cell(value):
    """A cell for comparisons: NaN and None are the same missing value, NumPy scalars become Python ones."""
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return None
    if isinstance(value, np.generic):
        return value.item()
    return value


def assert_same_frame(got, want: pd.DataFrame, what: str, ordered: bool = True):
    """Same columns (names and order), same number of rows, same values (rtol for floats), row by row."""
    if got is None:
        _fail(f"{what}: expected a DataFrame, got None (did you forget the return?)")
    if not isinstance(got, pd.DataFrame):
        _fail(f"{what}: expected a pandas DataFrame, got an object of type {type(got).__name__}")
    if list(got.columns) != list(want.columns):
        _fail(f"{what}: expected the columns {list(want.columns)}, got {list(got.columns)}")
    if len(got) != len(want):
        _fail(f"{what}: expected {len(want)} rows, got {len(got)}")
    g = [tuple(_cell(v) for v in row) for row in got.itertuples(index=False)]
    w = [tuple(_cell(v) for v in row) for row in want.itertuples(index=False)]
    if not ordered:
        key = lambda r: tuple((x is None, str(type(x)), x if x is not None else 0) for x in r)  # noqa: E731
        g, w = sorted(g, key=key), sorted(w, key=key)
    for i, (rg, rw) in enumerate(zip(g, w)):
        for name, a, b in zip(want.columns, rg, rw):
            same = (a is None and b is None) or (
                a is not None and b is not None and (
                    np.isclose(float(a), float(b), rtol=RTOL, atol=1e-12)
                    if isinstance(a, numbers.Number) and isinstance(b, numbers.Number) else a == b))
            if not same:
                _fail(f"{what}: expected {b!r} in column {name!r} of row {i}, got {a!r}",
                      f"expected row {rw}\n     got row {rg}")


def _call(fn, *args, **kwargs):
    """Call the learner's function; a missing return is said on the first line."""
    out = fn(*args, **kwargs)
    if out is None:
        _fail(f"expected a result from {fn.__name__}, got None (did you forget the return?)")
    return out


def _small_db() -> sqlite3.Connection:
    conn = sqlite3.connect(":memory:")
    conn.executescript("""
        CREATE TABLE t (a INTEGER, b TEXT, c REAL);
        INSERT INTO t VALUES (1, 'x', 0.5), (1, 'x', 0.5), (2, NULL, NULL), (3, 'y', 0.1), (NULL, 'y', 0.1);
    """)
    return conn


# ===================================================================================================== query_df
QUERIES = [
    ("SELECT species, COUNT(*) AS n, AVG(body_mass_g) AS mean_mass FROM penguins GROUP BY species ORDER BY species",
     ()),
    ("SELECT penguin_id, sex, body_mass_g FROM penguins WHERE island = ? ORDER BY penguin_id", ("Dream",)),
    ("SELECT customer_id, country, birth_year FROM customers WHERE channel = :c ORDER BY customer_id",
     {"c": "magasin"}),
    ("WITH m AS (SELECT MAX(MedInc) AS top FROM california) SELECT district_id, MedInc FROM california, m "
     "WHERE MedInc > top - 2 ORDER BY district_id", ()),
    ("SELECT o.order_id, p.name, o.quantity * o.unit_price AS amount FROM orders AS o JOIN products AS p "
     "USING (product_id) WHERE o.ordered_at < '2025-02-01' ORDER BY o.order_id", []),
]


@pytest.mark.core
@pytest.mark.parametrize("sql, params", QUERIES, ids=["group_by", "qmark", "named", "with", "join"])
def test_query_df_values_like_read_sql(sq, shop, sql, params):
    want = pd.read_sql_query(sql, shop, params=params)
    got = _call(sq.query_df, shop, sql, params)
    assert_same_frame(got, want, "query_df")


@pytest.mark.core
def test_query_df_docstring_examples(sq):
    conn = sqlite3.connect(":memory:")
    got = _call(sq.query_df, conn, "SELECT 1 + 1 AS two, 'a' AS letter")
    assert_same_frame(got, pd.DataFrame({"two": [2], "letter": ["a"]}), "query_df on the first example")
    got = _call(sq.query_df, conn, "SELECT ? * 10 AS x", (4,))
    assert_same_frame(got, pd.DataFrame({"x": [40]}), "query_df with one parameter (4,)")


@pytest.mark.core
def test_query_df_empty_result_keeps_its_columns(sq, shop):
    got = _call(sq.query_df, shop, "SELECT penguin_id, species FROM penguins WHERE body_mass_g > 1e9")
    if not isinstance(got, pd.DataFrame):
        _fail(f"expected a DataFrame with 0 rows, got {type(got).__name__}")
    if list(got.columns) != ["penguin_id", "species"] or len(got) != 0:
        _fail(f"expected an empty DataFrame with the columns ['penguin_id', 'species'], got {len(got)} rows and "
              f"the columns {list(got.columns)} (read the names in cursor.description)")


@pytest.mark.core
def test_query_df_default_index(sq, shop):
    got = _call(sq.query_df, shop, "SELECT penguin_id FROM penguins WHERE penguin_id > 340 ORDER BY penguin_id")
    if list(got.index) != [0, 1, 2, 3]:
        _fail(f"expected the default index [0, 1, 2, 3], got {list(got.index)} (do not set an index)")


@pytest.mark.robust
@pytest.mark.parametrize("sql", [
    "DELETE FROM penguins", "UPDATE penguins SET sex = 'male'", "DROP TABLE penguins",
    "INSERT INTO products VALUES (99, 'x', 'y', 1.0)", "PRAGMA table_info(penguins)",
    "CREATE TABLE t (a INTEGER)", "  delete from penguins"],
    ids=["delete", "update", "drop", "insert", "pragma", "create", "lowercase_delete"])
def test_query_df_refuses_statements_that_are_not_read_only(sq, shop, sql):
    before = shop.execute("SELECT COUNT(*) FROM penguins").fetchone()[0]
    try:
        sq.query_df(shop, sql)
    except ValueError:
        pass
    except NotImplementedError:
        raise
    except Exception as exc:  # noqa: BLE001
        _fail(f"expected a ValueError for {sql!r} (not a SELECT or WITH query), got {type(exc).__name__}: {exc}")
    else:
        _fail(f"expected a ValueError for {sql!r}: query_df only runs SELECT or WITH queries")
    tables = {r[0] for r in shop.execute("SELECT name FROM sqlite_master WHERE type = 'table'")}
    after = shop.execute("SELECT COUNT(*) FROM penguins").fetchone()[0] if "penguins" in tables else None
    if after != before or "t" in tables:
        _fail(f"expected the database untouched after refusing {sql!r}: check the first word BEFORE running it")


@pytest.mark.robust
@pytest.mark.parametrize("sql", ["-- the penguins of Dream\nSELECT COUNT(*) AS n FROM penguins",
                                 "\n\n   select COUNT(*) AS n from penguins",
                                 "With x AS (SELECT COUNT(*) AS n FROM penguins) SELECT n FROM x",
                                 "SELECT\nCOUNT(*) AS n\nFROM penguins"],
                         ids=["comment_line", "blank_lines_lowercase", "with_mixed_case", "keyword_alone_on_its_line"])
def test_query_df_accepts_comments_blank_lines_and_any_case(sq, shop, sql):
    try:
        got = sq.query_df(shop, sql)
    except NotImplementedError:
        raise
    except Exception as exc:  # noqa: BLE001
        _fail(f"expected the query {sql!r} to run (a read-only query), got {type(exc).__name__}: {exc}")
    assert_same_frame(got, pd.DataFrame({"n": [344]}), f"query_df on {sql!r}")


@pytest.mark.robust
def test_query_df_refuses_a_string_as_params(sq, shop):
    with pytest.raises(TypeError):
        sq.query_df(shop, "SELECT COUNT(*) AS n FROM customers WHERE country = ?", "FR")


@pytest.mark.robust
@pytest.mark.parametrize("sql", ["", "   ", "-- only a comment"], ids=["empty", "spaces", "comment_only"])
def test_query_df_refuses_an_empty_query(sq, shop, sql):
    try:
        sq.query_df(shop, sql)
    except ValueError:
        return
    except NotImplementedError:
        raise
    except Exception as exc:  # noqa: BLE001
        _fail(f"expected a ValueError for the query {sql!r} (nothing to run), got {type(exc).__name__}: {exc}")
    _fail(f"expected a ValueError for the query {sql!r} (nothing to run)")


@pytest.mark.robust
def test_query_df_never_runs_a_second_statement(sq, shop):
    try:
        sq.query_df(shop, "SELECT 1 AS one; DROP TABLE penguins")
    except NotImplementedError:
        raise
    except Exception:  # noqa: BLE001 - sqlite3 refuses it, or the learner's own check
        pass
    if "penguins" not in {r[0] for r in shop.execute("SELECT name FROM sqlite_master")}:
        _fail("expected the table penguins to survive « SELECT 1; DROP TABLE penguins »: run ONE statement with "
              "conn.execute (never executescript)")


@pytest.mark.robust
def test_query_df_passes_values_as_parameters(sq, shop):
    got = _call(sq.query_df, shop, "SELECT ? AS name", ("O'Brien",))
    assert_same_frame(got, pd.DataFrame({"name": ["O'Brien"]}), "query_df with a value that holds a quote")


@pytest.mark.robust
def test_query_df_keeps_duplicate_column_names(sq, shop):
    got = _call(sq.query_df, shop, "SELECT 1 AS a, 2 AS a")
    if list(got.columns) != ["a", "a"]:
        _fail(f"expected the columns ['a', 'a'] (the names of the query, as they are), got {list(got.columns)}")


# ================================================================================================= table_profile
def oracle_profile(df: pd.DataFrame, subset=None) -> dict:
    n = len(df)
    return {"n_rows": n, "n_columns": df.shape[1],
            "n_duplicates": int(df.duplicated(subset=subset).sum()) if n else 0,
            "n_null": df.isna().sum().astype(int).tolist(),
            "null_share": (df.isna().sum() / n).tolist() if n else [0.0] * df.shape[1],
            "n_distinct": df.nunique(dropna=True).astype(int).tolist()}


def _check_profile(got, want: dict, columns: list, what: str):
    if not isinstance(got, dict):
        _fail(f"{what}: expected a dict, got {type(got).__name__}")
    missing = [k for k in ("table", "n_rows", "n_columns", "n_duplicates", "columns") if k not in got]
    if missing:
        _fail(f"{what}: expected the keys table, n_rows, n_columns, n_duplicates and columns; missing {missing}")
    for key in ("n_rows", "n_columns", "n_duplicates"):
        if got[key] != want[key]:
            _fail(f"{what}: expected {key} = {want[key]}, got {got[key]!r}")
    frame = got["columns"]
    if not isinstance(frame, pd.DataFrame):
        _fail(f"{what}: expected got['columns'] to be a DataFrame, got {type(frame).__name__}")
    if list(frame.index) != columns:
        _fail(f"{what}: expected one row per column, indexed by the names in the order of the table {columns}, "
              f"got the index {list(frame.index)}")
    for key in ("n_null", "null_share", "n_distinct"):
        if key not in frame.columns:
            _fail(f"{what}: expected a column {key!r} in got['columns'], got {list(frame.columns)}")
        values = frame[key].tolist()
        if not np.allclose(np.asarray(values, dtype=float), np.asarray(want[key], dtype=float), rtol=RTOL):
            bad = next(i for i, (a, b) in enumerate(zip(values, want[key])) if not np.isclose(a, b, rtol=RTOL))
            _fail(f"{what}: expected {key} = {want[key][bad]!r} for the column {columns[bad]!r}, got {values[bad]!r}",
                  f"expected {want[key]}\n     got {values}")


@pytest.mark.core
@pytest.mark.parametrize("table", ["penguins", "customers", "orders", "events", "products"])
def test_table_profile_counts_like_pandas(sq, shop, tables, table):
    df = tables[table]
    _check_profile(_call(sq.table_profile, shop, table), oracle_profile(df), list(df.columns),
                   f"table_profile(conn, {table!r})")


@pytest.mark.core
@pytest.mark.parametrize("table, subset", [
    ("orders", ["customer_id", "product_id", "ordered_at"]),
    ("events", ["customer_id", "event_at", "event_type"]),
    ("customers", ["country", "channel"]),
    ("penguins", ["species", "island", "sex"])],
    ids=["orders", "events", "customers", "penguins_with_null"])
def test_table_profile_duplicates_on_a_subset(sq, shop, tables, table, subset):
    df = tables[table]
    got = _call(sq.table_profile, shop, table, subset)
    want = int(df.duplicated(subset=subset).sum())
    if not isinstance(got, dict) or got.get("n_duplicates") != want:
        value = got.get("n_duplicates") if isinstance(got, dict) else got
        _fail(f"expected n_duplicates = {want} on the columns {subset} (rows that repeat an earlier row; two NULL "
              f"count as equal), got {value!r}")


@pytest.mark.core
def test_table_profile_docstring_example(sq):
    conn = sqlite3.connect(":memory:")
    conn.executescript("CREATE TABLE t (a INTEGER, b TEXT); INSERT INTO t VALUES (1, 'x'), (1, 'x'), (2, NULL);")
    got = _call(sq.table_profile, conn, "t")
    _check_profile(got, {"n_rows": 3, "n_columns": 2, "n_duplicates": 1, "n_null": [0, 1],
                         "null_share": [0.0, 1 / 3], "n_distinct": [2, 1]}, ["a", "b"], "table_profile on the example")


@pytest.mark.core
def test_table_profile_declared_types(sq, shop):
    got = _call(sq.table_profile, shop, "orders")
    types = got["columns"]["type"].tolist()
    want = ["INTEGER", "INTEGER", "INTEGER", "TEXT", "INTEGER", "REAL", "TEXT", "TEXT"]
    if types != want:
        _fail(f"expected the declared types {want} (PRAGMA table_info), got {types}")


@pytest.mark.robust
def test_table_profile_counts_null_as_equal_in_duplicates(sq):
    conn = _small_db()
    got = _call(sq.table_profile, conn, "t", ["b", "c"])
    if got["n_duplicates"] != 2:
        _fail(f"expected n_duplicates = 2 on ['b', 'c'] (('x', 0.5) twice, ('y', 0.1) twice; a NULL repeats a NULL "
              f"as in SELECT DISTINCT), got {got['n_duplicates']!r}")
    _check_profile(_call(sq.table_profile, conn, "t"),
                   oracle_profile(pd.read_sql_query("SELECT * FROM t", conn)), ["a", "b", "c"],
                   "table_profile on a table with NULL values")


@pytest.mark.robust
@pytest.mark.parametrize("name", ["penguin", "penguins; DROP TABLE penguins", "sqlite_master'", ""],
                         ids=["typo", "injection", "quote", "empty"])
def test_table_profile_refuses_an_unknown_table(sq, shop, name):
    try:
        sq.table_profile(shop, name)
    except ValueError:
        pass
    except NotImplementedError:
        raise
    except Exception as exc:  # noqa: BLE001
        _fail(f"expected a ValueError for the table {name!r} (not in sqlite_master), got {type(exc).__name__}: {exc}")
    else:
        _fail(f"expected a ValueError for the table {name!r}: check it against the tables of sqlite_master")
    if "penguins" not in {r[0] for r in shop.execute("SELECT name FROM sqlite_master")}:
        _fail("expected the table penguins to survive: never paste an unchecked name into SQL")


@pytest.mark.robust
@pytest.mark.parametrize("subset", [["customer"], [], ["customer_id", "nope"]], ids=["typo", "empty", "one_unknown"])
def test_table_profile_refuses_an_unknown_subset(sq, shop, subset):
    with pytest.raises(ValueError):
        sq.table_profile(shop, "orders", subset)


@pytest.mark.robust
def test_table_profile_empty_table(sq):
    conn = sqlite3.connect(":memory:")
    conn.execute("CREATE TABLE empty (a INTEGER, b)")
    got = _call(sq.table_profile, conn, "empty")
    _check_profile(got, {"n_rows": 0, "n_columns": 2, "n_duplicates": 0, "n_null": [0, 0], "null_share": [0.0, 0.0],
                         "n_distinct": [0, 0]}, ["a", "b"], "table_profile on an empty table (null_share = 0.0)")
    if got["columns"]["type"].tolist() != ["INTEGER", ""]:
        _fail(f"expected the types ['INTEGER', ''] (no declared type gives ''), got {got['columns']['type'].tolist()}")


@pytest.mark.robust
def test_table_profile_quotes_names_with_spaces(sq):
    conn = sqlite3.connect(":memory:")
    conn.executescript('CREATE TABLE "order lines" ("unit price" REAL, "order" INTEGER);'
                       'INSERT INTO "order lines" VALUES (1.5, 1), (1.5, 1), (NULL, 2);')
    got = _call(sq.table_profile, conn, "order lines")
    _check_profile(got, {"n_rows": 3, "n_columns": 2, "n_duplicates": 1, "n_null": [1, 0],
                         "null_share": [1 / 3, 0.0], "n_distinct": [1, 2]}, ["unit price", "order"],
                   'table_profile on the table "order lines" (quote the names: "…")')


@pytest.mark.robust
def test_table_profile_gives_integers_and_index_name(sq, shop):
    got = _call(sq.table_profile, shop, "customers")
    for key in ("n_rows", "n_columns", "n_duplicates"):
        if isinstance(got[key], bool) or not isinstance(got[key], numbers.Integral):
            _fail(f"expected {key} to be an integer, got {type(got[key]).__name__}")
    if got["columns"].index.name != "column":
        _fail(f"expected the index of got['columns'] to be named 'column', got {got['columns'].index.name!r}")
    if got.get("table") != "customers":
        _fail(f"expected got['table'] = 'customers', got {got.get('table')!r}")


# ======================================================================================== point_in_time_features
def oracle_features(tables: dict, as_of: str, window_days: int = 90) -> pd.DataFrame:
    """A pandas transcription of the docstring."""
    start = (dt.date.fromisoformat(as_of) - dt.timedelta(days=window_days)).isoformat()
    customers, orders, events = tables["customers"], tables["orders"], tables["events"]
    paid = orders[(orders["status"] == "paid") & (orders["ordered_at"] < as_of)].drop(columns="order_id")
    paid = paid.drop_duplicates()
    window = paid[paid["ordered_at"] >= start]
    tickets = events[(events["event_type"] == "ticket") & (events["event_at"] >= start)
                     & (events["event_at"] < as_of)].drop(columns="event_id").drop_duplicates()
    c = customers[customers["signup_date"] < as_of].set_index("customer_id").sort_index()
    out = pd.DataFrame(index=c.index)
    out["tenure_days"] = (pd.Timestamp(as_of) - pd.to_datetime(c["signup_date"])).dt.days.astype("int64")
    out["n_orders"] = window.groupby("customer_id").size().reindex(out.index, fill_value=0).astype("int64")
    revenue = (window["quantity"] * window["unit_price"]).groupby(window["customer_id"]).sum()
    out["revenue"] = revenue.reindex(out.index, fill_value=0.0).astype("float64")
    last = pd.to_datetime(paid.groupby("customer_id")["ordered_at"].max().str[:10])
    out["days_since_last"] = (pd.Timestamp(as_of) - last).dt.days.reindex(out.index).astype("float64")
    out["n_tickets"] = tickets.groupby("customer_id").size().reindex(out.index, fill_value=0).astype("int64")
    out.index.name = "customer_id"
    return out


def _check_features(got, want: pd.DataFrame, what: str):
    if got is None:
        _fail(f"{what}: expected a DataFrame, got None (did you forget the return?)")
    if not isinstance(got, pd.DataFrame):
        _fail(f"{what}: expected a pandas DataFrame, got {type(got).__name__}")
    if list(got.columns) != COLUMNS:
        _fail(f"{what}: expected the columns {COLUMNS}, in this order, got {list(got.columns)}")
    if list(got.index) != list(want.index):
        extra = sorted(set(got.index) - set(want.index))[:5]
        missing = sorted(set(want.index) - set(got.index))[:5]
        _fail(f"{what}: expected {len(want)} customers indexed by customer_id in ascending order (signed up strictly "
              f"before as_of), got {len(got)} rows",
              f"customer_id missing: {missing}; extra: {extra}; first of the index: {list(got.index[:5])}")
    for col in COLUMNS:
        a = got[col].to_numpy(dtype=float)
        b = want[col].to_numpy(dtype=float)
        ok = np.isclose(a, b, rtol=RTOL, atol=1e-9) | (np.isnan(a) & np.isnan(b))
        if not ok.all():
            i = int(np.flatnonzero(~ok)[0])
            cid = want.index[i]
            _fail(f"{what}: expected {col} = {b[i]!r} for customer_id {cid}, got {a[i]!r} "
                  f"({int((~ok).sum())} wrong value(s) in this column)")


DATES = ["2025-06-01", "2025-11-15", "2026-03-01"]


@pytest.mark.core
@pytest.mark.parametrize("as_of", DATES)
def test_point_in_time_features_like_pandas(sq, shop, tables, as_of):
    _check_features(_call(sq.point_in_time_features, shop, as_of), oracle_features(tables, as_of),
                    f"point_in_time_features(conn, {as_of!r})")


@pytest.mark.core
@pytest.mark.parametrize("window_days", [30, 7, 365])
def test_point_in_time_features_other_windows(sq, shop, tables, window_days):
    _check_features(_call(sq.point_in_time_features, shop, "2026-01-10", window_days=window_days),
                    oracle_features(tables, "2026-01-10", window_days),
                    f"point_in_time_features(conn, '2026-01-10', window_days={window_days})")


def _future_shuffled(conn: sqlite3.Connection, as_of: str, seed: int = 0) -> None:
    """In this copy: the rows dated as_of or later lose their customers (shuffled), some are removed, new ones come."""
    rng = np.random.default_rng(seed)
    for table, date_col, key in (("orders", "ordered_at", "order_id"), ("events", "event_at", "event_id")):
        ids = [r[0] for r in conn.execute(f"SELECT {key} FROM {table} WHERE {date_col} >= ?", (as_of,))]
        customers = [r[0] for r in conn.execute(f"SELECT customer_id FROM {table} WHERE {date_col} >= ?", (as_of,))]
        shuffled = rng.permutation(customers)
        conn.executemany(f"UPDATE {table} SET customer_id = ? WHERE {key} = ?",
                         [(int(c), int(i)) for c, i in zip(shuffled, ids)])
        conn.executemany(f"DELETE FROM {table} WHERE {key} = ?", [(int(i),) for i in ids[::3]])
    conn.execute("INSERT INTO orders (customer_id, product_id, ordered_at, quantity, unit_price, status) "
                 "SELECT customer_id, 1, ? || ' 00:00:00', 5, 99.0, 'paid' FROM customers", (as_of,))
    conn.execute("INSERT INTO events (customer_id, event_at, event_type) "
                 "SELECT customer_id, ? || ' 00:00:00', 'ticket' FROM customers", (as_of,))
    conn.commit()


@pytest.mark.core
@pytest.mark.parametrize("as_of", ["2025-09-01", "2026-02-01"])
def test_point_in_time_features_ignores_the_future(sq, as_of):
    honest = sqldata.connect()
    changed = sqldata.connect()
    _future_shuffled(changed, as_of)
    want = _call(sq.point_in_time_features, honest, as_of)
    got = _call(sq.point_in_time_features, changed, as_of)
    try:
        _check_features(got, want, "same")
    except AssertionError as err:
        _fail(f"expected the same features once the rows dated {as_of} or later are shuffled, removed or added "
              f"(the future must not count), got a difference: {str(err).splitlines()[0]}")


def _tiny_shop() -> sqlite3.Connection:
    conn = sqlite3.connect(":memory:")
    conn.executescript(sqldata.SHOP_SCHEMA)
    conn.executescript("""
        INSERT INTO customers VALUES (1, '2026-01-01', 'FR', 'web', 1990), (2, '2026-02-01', NULL, 'app', NULL),
                                     (3, '2026-03-01', 'BE', 'web', 1980), (4, '2026-01-15', 'CH', 'magasin', 2000);
        INSERT INTO products VALUES (1, 'Carnet', 'papeterie', 5.0), (2, 'Jeu', NULL, 12.5);
        INSERT INTO orders VALUES
            (1, 1, 1, '2025-12-01 10:00:00', 1, 5.0, 'paid', NULL),       -- before the window (90 days: 2025-12-01)
            (2, 1, 2, '2025-11-30 23:59:59', 1, 12.5, 'paid', NULL),      -- one second before the window
            (3, 1, 1, '2026-02-28 23:59:59', 2, 5.0, 'paid', NULL),       -- last second before as_of
            (4, 1, 1, '2026-03-01 00:00:00', 9, 5.0, 'paid', NULL),       -- as_of itself: the future
            (5, 2, 2, '2026-02-10 12:00:00', 1, 12.5, 'paid', 'BIENVENUE'),
            (6, 2, 2, '2026-02-10 12:00:00', 1, 12.5, 'paid', 'BIENVENUE'), -- a duplicate of order 5
            (7, 2, 1, '2026-02-11 12:00:00', 3, 5.0, 'cancelled', NULL),  -- not paid
            (8, 4, 2, '2026-02-20 08:00:00', 1, 12.5, 'refunded', NULL);  -- not paid
        INSERT INTO events VALUES
            (1, 1, '2026-02-01 09:00:00', 'ticket', 'mobile'), (2, 1, '2026-02-01 09:00:00', 'ticket', 'mobile'),
            (3, 1, '2026-03-01 00:00:00', 'ticket', NULL), (4, 2, '2026-01-05 10:00:00', 'visite', NULL),
            (5, 4, '2025-11-30 10:00:00', 'ticket', NULL), (6, 4, '2026-02-02 10:00:00', 'ticket', NULL);
    """)
    return conn


TINY_WANT = pd.DataFrame({"tenure_days": [59, 28, 45], "n_orders": [2, 1, 0], "revenue": [15.0, 12.5, 0.0],
                          "days_since_last": [1.0, 19.0, np.nan], "n_tickets": [1, 0, 1]},
                         index=pd.Index([1, 2, 4], name="customer_id"))


@pytest.mark.core
def test_point_in_time_features_edges_of_the_window(sq):
    got = _call(sq.point_in_time_features, _tiny_shop(), "2026-03-01", 90)
    _check_features(got, TINY_WANT, "point_in_time_features on a shop of four customers (as_of = 2026-03-01): the "
                                    "order at 2025-12-01 00:00 counts, the one at 2026-03-01 00:00 does not, a "
                                    "duplicate counts once, cancelled and refunded orders do not count")


@pytest.mark.robust
def test_point_in_time_features_excludes_a_signup_on_as_of(sq):
    got = _call(sq.point_in_time_features, _tiny_shop(), "2026-03-01")
    if 3 in list(got.index):
        _fail("expected customer 3, who signed up on as_of itself (2026-03-01), to be left out (signup_date < as_of)")


@pytest.mark.robust
def test_point_in_time_features_integer_columns(sq, shop):
    got = _call(sq.point_in_time_features, shop, "2026-03-01")
    for col in INT_COLUMNS:
        if col in got.columns and not pd.api.types.is_integer_dtype(got[col]):
            _fail(f"expected the column {col!r} as integers (int64), got {got[col].dtype} "
                  f"(julianday gives a float: CAST it, or .astype('int64'))")
    if got.index.name != "customer_id":
        _fail(f"expected the index to be named 'customer_id', got {got.index.name!r}")


@pytest.mark.robust
@pytest.mark.parametrize("as_of", ["2026-3-1", "01/03/2026", "2026-02-30", "2026-03-01 00:00:00", 20260301, None],
                         ids=["no_zeros", "french_order", "no_such_day", "with_time", "integer", "none"])
def test_point_in_time_features_refuses_a_bad_date(sq, shop, as_of):
    try:
        sq.point_in_time_features(shop, as_of)
    except ValueError:
        return
    except NotImplementedError:
        raise
    except Exception as exc:  # noqa: BLE001
        _fail(f"expected a ValueError for as_of = {as_of!r} (a date 'YYYY-MM-DD'), got {type(exc).__name__}: {exc}")
    _fail(f"expected a ValueError for as_of = {as_of!r}: a date written 'YYYY-MM-DD' (dt.date.fromisoformat)")


@pytest.mark.robust
@pytest.mark.parametrize("window", [0, -30, True, 2.5, "90"], ids=["zero", "negative", "bool", "float", "string"])
def test_point_in_time_features_refuses_a_bad_window(sq, shop, window):
    try:
        sq.point_in_time_features(shop, "2026-03-01", window)
    except ValueError:
        return
    except NotImplementedError:
        raise
    except Exception as exc:  # noqa: BLE001
        _fail(f"expected a ValueError for window_days = {window!r} (an integer >= 1), got {type(exc).__name__}: {exc}")
    _fail(f"expected a ValueError for window_days = {window!r}: an integer >= 1, never a bool")


@pytest.mark.robust
def test_point_in_time_features_does_not_modify_the_database(sq, shop):
    def snapshot():
        return [shop.execute(f"SELECT COUNT(*), TOTAL(customer_id) FROM {t}").fetchone()
                for t in ("customers", "orders", "events")]
    before = snapshot()
    sq.point_in_time_features(shop, "2026-03-01")
    tables = {r[0] for r in shop.execute("SELECT name FROM sqlite_master WHERE type = 'table'")}
    if snapshot() != before or not {"customers", "orders", "events"} <= tables:
        _fail("expected the tables customers, orders and events unchanged: read them, never write into them")
