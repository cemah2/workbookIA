"""Tests of wb.sqldata: the SQLite database of chapter B10 and the helpers of its verification cells."""

from __future__ import annotations

import sqlite3

import numpy as np
import pandas as pd
import pytest

from wb import sqldata


@pytest.fixture(scope="module")
def conn():
    c = sqldata.connect()
    yield c
    c.close()


def test_the_versioned_file_is_small_and_rebuilds_to_the_same_content(tmp_path):
    path = sqldata.db_path()
    assert path.exists(), f"expected {path}: run python tools/build_datasets.py sql"
    assert path.stat().st_size < 2_000_000, f"expected a file under 2 Mo, got {path.stat().st_size} bytes"
    rebuilt = sqldata.build(tmp_path / "again.sqlite")
    a, b = sqlite3.connect(path), sqlite3.connect(rebuilt)
    try:
        assert list(a.iterdump()) == list(b.iterdump()), ("expected wb.sqldata.build to give the content of the "
                                                         "versioned file (rebuild it: tools/build_datasets.py sql)")
    finally:
        a.close()
        b.close()


def test_connect_gives_a_copy_that_never_writes_the_file(conn):
    before = sqldata.db_path().read_bytes()
    c = sqldata.connect()
    c.execute("DELETE FROM penguins")
    c.execute("CREATE TABLE scratch (x INTEGER)")
    c.commit()
    c.close()
    assert sqldata.db_path().read_bytes() == before
    assert conn.execute("SELECT COUNT(*) FROM penguins").fetchone()[0] == 344
    ro = sqldata.connect(copy=False)
    with pytest.raises(sqlite3.OperationalError):
        ro.execute("DELETE FROM penguins")
    ro.close()


def test_tables_schema_and_foreign_keys(conn):
    assert sqldata.tables(conn) == ["california", "customers", "events", "lines", "orders", "penguins", "products"]
    assert [r[1] for r in sqldata.schema(conn, "orders")][:3] == ["order_id", "customer_id", "product_id"]
    with pytest.raises(ValueError):
        sqldata.schema(conn, "nope")
    c = sqldata.connect()
    with pytest.raises(sqlite3.IntegrityError):
        c.execute("INSERT INTO orders (customer_id, product_id, ordered_at, quantity, unit_price, status) "
                  "VALUES (1, 999, '2026-01-01 10:00:00', 1, 1.0, 'paid')")
    c.close()


def test_the_shop_has_its_wanted_defects(conn):
    q = lambda s: conn.execute(s).fetchone()[0]   # noqa: E731
    assert q("SELECT COUNT(*) FROM (SELECT 1 FROM orders GROUP BY customer_id, product_id, ordered_at "
             "HAVING COUNT(*) > 1)") > 50
    assert q("SELECT COUNT(*) FROM customers WHERE country IS NULL") > 0
    assert q("SELECT COUNT(*) FROM products WHERE category IS NULL") == 2
    assert q("SELECT MIN(ordered_at) FROM orders") >= sqldata.SHOP_START.isoformat()
    assert q("SELECT MAX(ordered_at) FROM orders") < "2026-07-01"
    assert q("SELECT COUNT(*) FROM orders o LEFT JOIN customers c USING (customer_id) WHERE c.customer_id IS NULL") == 0


def test_churn_labels_match_a_pandas_computation(conn):
    as_of = "2026-03-01"
    orders = pd.read_sql_query("SELECT * FROM orders WHERE status = 'paid'", conn)
    start, end = sqldata.add_days(as_of, -90), sqldata.add_days(as_of, 60)
    active = sorted(set(orders.loc[(orders.ordered_at >= start) & (orders.ordered_at < as_of), "customer_id"]))
    stay = set(orders.loc[(orders.ordered_at >= as_of) & (orders.ordered_at < end), "customer_id"])
    got = sqldata.churn_labels(conn, as_of)
    assert list(got.index) == active
    assert got["churned"].tolist() == [int(c not in stay) for c in active]


def test_add_days():
    assert sqldata.add_days("2026-03-01", -90) == "2025-12-01"
    assert sqldata.add_days("2026-02-27", 2) == "2026-03-01"


def test_shuffle_future_keeps_the_past_and_moves_the_future(conn):
    as_of = "2026-01-01"
    moved = sqldata.shuffle_future(conn, as_of)
    past = "SELECT * FROM orders WHERE ordered_at < '2026-01-01' ORDER BY order_id"
    assert moved.execute(past).fetchall() == conn.execute(past).fetchall()
    future = "SELECT customer_id, ordered_at FROM orders WHERE ordered_at >= '2026-01-01' ORDER BY order_id"
    assert moved.execute(future).fetchall() != conn.execute(future).fetchall()
    assert conn.execute("SELECT COUNT(*) FROM orders").fetchone()[0] == 4968        # the original is untouched


def test_result_of_and_pick(conn, capsys):
    assert sqldata.result_of(conn, "B10.8", "Q8A", ...) is None
    assert "⏳" in capsys.readouterr().out
    assert sqldata.result_of(conn, "B10.8", "Q8A", "SELECT nope FROM penguins") is None
    assert "❌" in capsys.readouterr().out
    frame = sqldata.result_of(conn, "B10.8", "Q8B", "SELECT species, COUNT(*) AS n FROM penguins GROUP BY species")
    assert sqldata.pick("B10.8", frame, "n", {"species": "Gentoo"}) == 124
    assert sqldata.pick("B10.8", frame, "mean", {"species": "Gentoo"}) is None
    assert "colonne 'mean'" in capsys.readouterr().out
    assert sqldata.pick("B10.8", frame, "n", {"species": "Dodo"}) is None
    assert "elle en a 0" in capsys.readouterr().out


def test_plan_reads_scan_and_search(conn):
    c = sqldata.connect()
    assert sqldata.plan(c, "SELECT * FROM events WHERE customer_id = 3")[0].startswith("SCAN")
    c.execute("CREATE INDEX i ON events (customer_id)")
    assert sqldata.plan(c, "SELECT * FROM events WHERE customer_id = 3")[0].startswith("SEARCH")
    c.close()


def test_query_tests_waits_for_queries(capsys):
    assert sqldata.query_tests("B10.8", {"Q8A": ..., "Q8B": None}) is None
    out = capsys.readouterr().out
    assert "⏳" in out and "Q8A, Q8B" in out


def test_lines_hold_verne_and_two_stories_of_holmes(conn):
    rows = dict(conn.execute("SELECT book, MAX(chapter) FROM lines GROUP BY book").fetchall())
    assert rows == {"holmes": sqldata.HOLMES_STORIES, "verne": 37}
    assert not conn.execute("SELECT COUNT(*) FROM lines WHERE TRIM(text) = ''").fetchone()[0]
    assert np.isclose(conn.execute("SELECT COUNT(*) FROM california").fetchone()[0], sqldata.CALIFORNIA_ROWS)
