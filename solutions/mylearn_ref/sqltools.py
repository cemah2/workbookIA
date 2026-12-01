"""SQL tools — mylearn, chapter B10 (SQL and the data before the model).

Three bricks for a SQLite database (the module ``sqlite3`` of the standard library): run a read-only
query into a pandas DataFrame, profile a table (rows, columns, NULL values, duplicates), and compute
the features of each customer of the shop **at a date** (point in time), from the rows dated
strictly before it, so that a training table never looks into the future.

Reference implementation.
"""

from __future__ import annotations

import datetime as dt
import numbers
import re
import sqlite3
from typing import Mapping, Sequence

import pandas as pd

_COMMENT_LINE = re.compile(r"^\s*(--[^\n]*)?$")


def query_df(conn: sqlite3.Connection, sql: str, params: Sequence | Mapping = ()) -> pd.DataFrame:
    """Run one read-only query and return its result as a DataFrame.

    Parameters
    ----------
    conn : sqlite3.Connection
        An open connection.
    sql : str
        ONE statement that reads: its first word (after leading spaces, blank lines and
        ``--`` comment lines) is ``SELECT`` or ``WITH``, in any case.
    params : sequence or mapping, default=()
        The values of the placeholders, passed to SQLite, never pasted into the text:
        a tuple or a list for ``?``, a dict for ``:name``.

    Returns
    -------
    pd.DataFrame
        One column per column of the result, named and ordered as the query names them
        (``cursor.description``), one row per row, in the order SQLite returns them, with the
        default index (0, 1, 2, …). An empty result gives a DataFrame with its columns and no row.

    Raises
    ------
    ValueError
        If the statement does not start with ``SELECT`` or ``WITH`` (``DELETE``, ``UPDATE``,
        ``DROP``, ``PRAGMA``…), or if ``sql`` is empty.
    TypeError
        If ``params`` is a string or bytes (``"FR"`` would be read as two values, ``"F"`` and ``"R"``).

    Notes
    -----
    Tested against ``pandas.read_sql_query(sql, conn, params=params)``, which gives the same
    values. Several statements in one string (``"SELECT 1; DROP TABLE t"``) must never run:
    ``conn.execute`` already refuses them.

    Examples
    --------
    >>> conn = sqlite3.connect(":memory:")
    >>> query_df(conn, "SELECT 1 + 1 AS two, 'a' AS letter")
       two letter
    0    2      a
    >>> query_df(conn, "SELECT ? * 10 AS x", (4,))
        x
    0  40
    """
    if not isinstance(sql, str) or not sql.strip():
        raise ValueError("query_df needs one SELECT or WITH query, got an empty text")
    lines = sql.splitlines()
    while lines and _COMMENT_LINE.match(lines[0]):
        lines.pop(0)
    first = lines[0].split()[0].upper() if lines else ""
    first = re.match(r"[A-Z]*", first).group(0)
    if first not in ("SELECT", "WITH"):
        raise ValueError(f"query_df only runs read-only queries (SELECT or WITH), got one starting with {first or sql[:20]!r}")
    if isinstance(params, (str, bytes)):
        raise TypeError("params must be a tuple, a list or a dict, not a string: write (value,) for one value")
    cursor = conn.execute(sql, params)
    columns = [d[0] for d in cursor.description]
    return pd.DataFrame(cursor.fetchall(), columns=columns)


def table_profile(conn: sqlite3.Connection, table: str, subset: Sequence[str] | None = None) -> dict:
    """Profile a table: its size, the NULL values and distinct values of each column, its duplicates.

    Parameters
    ----------
    conn : sqlite3.Connection
        An open connection.
    table : str
        The name of a table of the database (``sqlite_master``). A table name cannot be a
        placeholder: check it against the list of tables before using it in a query.
    subset : sequence of str, optional
        The columns that define a duplicate; None (the default) means all the columns.

    Returns
    -------
    dict
        ``"table"``: the name; ``"n_rows"`` and ``"n_columns"``: ints; ``"n_duplicates"``: the
        number of rows that repeat an earlier row on the ``subset`` columns, i.e. ``n_rows``
        minus the number of distinct combinations (two NULL values count as equal, as in
        ``SELECT DISTINCT``); ``"columns"``: a DataFrame with one row per column of the table,
        in the order of the table, indexed by the column names (index named ``"column"``),
        with the columns:

        - ``"type"``: the declared type (``PRAGMA table_info``), ``""`` when none is declared;
        - ``"n_null"``: the number of NULL values (an int);
        - ``"null_share"``: ``n_null / n_rows`` (a float; ``0.0`` for an empty table);
        - ``"n_distinct"``: the number of distinct non-NULL values (``COUNT(DISTINCT col)``).

    Raises
    ------
    ValueError
        If ``table`` is not a table of the database, or ``subset`` names a column the table
        does not have (or is empty).

    Notes
    -----
    Tested against pandas on the whole table (``pd.read_sql_query("SELECT * FROM t", conn)``):
    ``isna().sum()``, ``nunique()`` and ``duplicated(subset).sum()``.

    Examples
    --------
    >>> conn = sqlite3.connect(":memory:")
    >>> _ = conn.executescript("CREATE TABLE t (a INTEGER, b TEXT);"
    ...                        "INSERT INTO t VALUES (1, 'x'), (1, 'x'), (2, NULL);")
    >>> p = table_profile(conn, "t")
    >>> p["n_rows"], p["n_columns"], p["n_duplicates"]
    (3, 2, 1)
    >>> p["columns"]["n_null"].tolist(), p["columns"]["n_distinct"].tolist()
    ([0, 1], [2, 1])
    """
    names = [r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type = 'table'")]
    if not isinstance(table, str) or table not in names:
        raise ValueError(f"unknown table {table!r}; the tables are {sorted(names)}")
    quoted = '"' + table.replace('"', '""') + '"'
    info = conn.execute(f"PRAGMA table_info({quoted})").fetchall()
    columns = [r[1] for r in info]
    if subset is None:
        subset = columns
    else:
        subset = list(subset)
        unknown = [c for c in subset if c not in columns]
        if not subset or unknown:
            raise ValueError(f"subset must name columns of {table}: unknown {unknown}, columns {columns}")

    def q(name):
        return '"' + name.replace('"', '""') + '"'

    n_rows = conn.execute(f"SELECT COUNT(*) FROM {quoted}").fetchone()[0]
    keys = ", ".join(q(c) for c in subset)
    n_distinct_rows = conn.execute(f"SELECT COUNT(*) FROM (SELECT DISTINCT {keys} FROM {quoted})").fetchone()[0]
    rows = []
    for _, name, decl, *_ in info:
        n_null, n_distinct = conn.execute(
            f"SELECT SUM({q(name)} IS NULL), COUNT(DISTINCT {q(name)}) FROM {quoted}").fetchone()
        n_null = int(n_null or 0)
        rows.append({"column": name, "type": decl or "", "n_null": n_null,
                     "null_share": n_null / n_rows if n_rows else 0.0, "n_distinct": int(n_distinct)})
    frame = pd.DataFrame(rows, columns=["column", "type", "n_null", "null_share", "n_distinct"]).set_index("column")
    return {"table": table, "n_rows": int(n_rows), "n_columns": len(columns),
            "n_duplicates": int(n_rows - n_distinct_rows), "columns": frame}


def point_in_time_features(conn: sqlite3.Connection, as_of: str, window_days: int = 90) -> pd.DataFrame:
    """The features of each customer of the shop at the date ``as_of``, from the past only.

    The shop has the tables ``customers`` (``customer_id``, ``signup_date``), ``orders``
    (``customer_id``, ``product_id``, ``ordered_at``, ``quantity``, ``unit_price``, ``status``…)
    and ``events`` (``customer_id``, ``event_at``, ``event_type``…). Dates are ISO texts
    (``"2026-03-01"``, ``"2026-02-27 14:05:09"``): compared as strings, they sort as dates, and
    ``ordered_at < '2026-03-01'`` keeps everything before midnight of that day.

    Only the rows dated **strictly before** ``as_of`` are read: adding, removing or changing a
    row dated ``as_of`` or later never changes the result. The window is
    ``[as_of - window_days days, as_of)``.

    Parameters
    ----------
    conn : sqlite3.Connection
        A connection to the shop (``wb.sqldata.connect()``).
    as_of : str
        The date, ``"YYYY-MM-DD"``.
    window_days : int, default=90
        The length of the window, in days (at least 1).

    Returns
    -------
    pd.DataFrame
        One row per customer who signed up strictly before ``as_of``, indexed by
        ``customer_id`` (index named ``"customer_id"``, ascending), with five columns, in this order:

        - ``"tenure_days"`` (int): days from ``signup_date`` to ``as_of``;
        - ``"n_orders"`` (int): paid orders (``status = 'paid'``) in the window; an order
          duplicated in the table (the same values in every column but ``order_id``) counts once;
        - ``"revenue"`` (float): the sum of ``quantity * unit_price`` over those orders, ``0.0``
          when there is none;
        - ``"days_since_last"`` (float): days from the date of the last paid order before
          ``as_of`` (in or before the window) to ``as_of``; NaN when there is none;
        - ``"n_tickets"`` (int): events of type ``'ticket'`` in the window; an event duplicated
          in the table (the same values in every column but ``event_id``) counts once.

    Raises
    ------
    ValueError
        If ``as_of`` is not a date written ``"YYYY-MM-DD"``, or ``window_days`` is not an
        integer >= 1 (a bool is not an integer here).

    Notes
    -----
    Tested against a pandas computation on the whole tables, and by adding rows dated
    ``as_of`` and later to a copy of the database: the features must not move.

    Examples
    --------
    >>> from wb import sqldata
    >>> f = point_in_time_features(sqldata.connect(), "2026-03-01")
    >>> list(f.columns)
    ['tenure_days', 'n_orders', 'revenue', 'days_since_last', 'n_tickets']
    """
    if not isinstance(as_of, str) or not re.fullmatch(r"\d{4}-\d{2}-\d{2}", as_of):
        raise ValueError(f"as_of must be a date written 'YYYY-MM-DD', got {as_of!r}")
    try:
        day = dt.date.fromisoformat(as_of)
    except ValueError as err:
        raise ValueError(f"as_of must be a valid date 'YYYY-MM-DD', got {as_of!r}") from err
    if isinstance(window_days, bool) or not isinstance(window_days, numbers.Integral) or window_days < 1:
        raise ValueError(f"window_days must be an integer >= 1, got {window_days!r}")
    start = (day - dt.timedelta(days=int(window_days))).isoformat()
    sql = """
        WITH paid AS (                      -- one row per order, duplicates removed, before as_of only
            SELECT DISTINCT customer_id, product_id, ordered_at, quantity, unit_price, status, coupon
            FROM orders
            WHERE status = 'paid' AND ordered_at < :as_of
        ), per_customer AS (
            SELECT customer_id,
                   SUM(ordered_at >= :start)                                   AS n_orders,
                   SUM(CASE WHEN ordered_at >= :start THEN quantity * unit_price ELSE 0 END) AS revenue,
                   MAX(ordered_at)                                             AS last_order
            FROM paid
            GROUP BY customer_id
        ), tickets AS (
            SELECT customer_id, COUNT(*) AS n_tickets
            FROM (SELECT DISTINCT customer_id, event_at, event_type, device FROM events
                  WHERE event_type = 'ticket' AND event_at >= :start AND event_at < :as_of)
            GROUP BY customer_id
        )
        SELECT c.customer_id,
               CAST(julianday(:as_of) - julianday(c.signup_date) AS INTEGER)  AS tenure_days,
               COALESCE(p.n_orders, 0)                                     AS n_orders,
               COALESCE(p.revenue, 0.0)                                    AS revenue,
               julianday(:as_of) - julianday(date(p.last_order))           AS days_since_last,
               COALESCE(t.n_tickets, 0)                                    AS n_tickets
        FROM customers AS c
        LEFT JOIN per_customer AS p ON p.customer_id = c.customer_id
        LEFT JOIN tickets AS t ON t.customer_id = c.customer_id
        WHERE c.signup_date < :as_of
        ORDER BY c.customer_id
    """
    cursor = conn.execute(sql, {"as_of": as_of, "start": start})
    frame = pd.DataFrame(cursor.fetchall(), columns=[d[0] for d in cursor.description]).set_index("customer_id")
    frame = frame.astype({"tenure_days": "int64", "n_orders": "int64", "revenue": "float64",
                          "days_since_last": "float64", "n_tickets": "int64"})
    return frame
