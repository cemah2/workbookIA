"""SQL tools — mylearn, chapter B10 (SQL and the data before the model).

Three bricks for a SQLite database (the module ``sqlite3`` of the standard library): run a read-only
query into a pandas DataFrame, profile a table (rows, columns, NULL values, duplicates), and compute
the features of each customer of the shop **at a date** (point in time), from the rows dated
strictly before it, so that a training table never looks into the future.

Complete every function that raises ``NotImplementedError``.
Check your work with ``python -m pytest tests/test_chb10_sqltools.py -q`` (tests compare your code
with pandas computations on the same tables).
"""

from __future__ import annotations

import sqlite3
from typing import Mapping, Sequence

import pandas as pd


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
    raise NotImplementedError("query_df")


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
    raise NotImplementedError("table_profile")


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
    raise NotImplementedError("point_in_time_features")
