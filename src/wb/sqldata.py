"""The SQLite database of chapter B10 (« SQL et la donnée avant le modèle »).

One small versioned file, ``data/sql/workbook.sqlite`` (< 2 Mo), built by :func:`build` (``python
tools/build_datasets.py sql``) from the threads of the workbook and from a synthetic shop:

- ``penguins``: the 344 penguins of ``data/penguins.csv`` (``penguin_id`` added, NULL where a value is missing);
- ``california``: 4 000 districts of California Housing, drawn once (seed 0), ``district_id`` = the row of the CSV;
- ``lines``: the non-empty lines of Verne (*Le Tour du monde en quatre-vingts jours*, its 37 chapters) and of the
  first two stories of Holmes (*A Scandal in Bohemia*, *The Red-Headed League*), with their book and chapter;
- the shop, four tables: ``customers``, ``products``, ``orders`` and ``events``, simulated from January 2025 to
  June 2026 (seed 2026). Some customers stop buying (they churn); in the weeks before, they buy less, visit less
  and open support tickets. The data has wanted defects: duplicated orders and events (same content, another id),
  missing values (country, birth year, category, device, coupon), cancelled and refunded orders.

The learner never writes into this file: :func:`connect` returns a connection to an **in-memory copy**, which the
notebook may change freely (``to_sql``, indexes) without touching the reference.

    from wb import sqldata
    conn = sqldata.connect()
    conn.execute("SELECT COUNT(*) FROM penguins").fetchone()
"""

from __future__ import annotations

import datetime as dt
import sqlite3
from pathlib import Path

import numpy as np

__all__ = ["DB_FILE", "SCHEMA", "SHOP_SCHEMA", "SHOP_START", "SHOP_END", "build", "connect", "db_path", "tables", "schema", "add_days",
           "churn_labels"]

DB_FILE = Path("data") / "sql" / "workbook.sqlite"
SHOP_START = dt.date(2025, 1, 1)          # first day of the simulated shop
SHOP_END = dt.date(2026, 6, 30)           # last day with data (included)
SHOP_SEED = 2026
N_CUSTOMERS = 600
CALIFORNIA_ROWS = 4000
HOLMES_STORIES = 2                        # the first two adventures only: the file stays under 2 Mo

SCHEMA = """
CREATE TABLE penguins (
    penguin_id        INTEGER PRIMARY KEY,
    species           TEXT NOT NULL,
    island            TEXT NOT NULL,
    bill_length_mm    REAL,
    bill_depth_mm     REAL,
    flipper_length_mm INTEGER,
    body_mass_g       INTEGER,
    sex               TEXT,
    year              INTEGER NOT NULL
);
CREATE TABLE california (
    district_id INTEGER PRIMARY KEY,
    MedInc      REAL NOT NULL,
    HouseAge    REAL NOT NULL,
    AveRooms    REAL NOT NULL,
    AveBedrms   REAL NOT NULL,
    Population  REAL NOT NULL,
    AveOccup    REAL NOT NULL,
    Latitude    REAL NOT NULL,
    Longitude   REAL NOT NULL,
    MedHouseVal REAL NOT NULL
);
CREATE TABLE lines (
    line_id INTEGER PRIMARY KEY,
    book    TEXT NOT NULL,
    chapter INTEGER NOT NULL,
    line_no INTEGER NOT NULL,
    text    TEXT NOT NULL
);
"""

SHOP_SCHEMA = """
CREATE TABLE customers (
    customer_id INTEGER PRIMARY KEY,
    signup_date TEXT NOT NULL,
    country     TEXT,
    channel     TEXT NOT NULL,
    birth_year  INTEGER
);
CREATE TABLE products (
    product_id INTEGER PRIMARY KEY,
    name       TEXT NOT NULL,
    category   TEXT,
    price      REAL NOT NULL
);
CREATE TABLE orders (
    order_id    INTEGER PRIMARY KEY,
    customer_id INTEGER NOT NULL REFERENCES customers (customer_id),
    product_id  INTEGER NOT NULL REFERENCES products (product_id),
    ordered_at  TEXT NOT NULL,
    quantity    INTEGER NOT NULL,
    unit_price  REAL NOT NULL,
    status      TEXT NOT NULL,
    coupon      TEXT
);
CREATE TABLE events (
    event_id    INTEGER PRIMARY KEY,
    customer_id INTEGER NOT NULL REFERENCES customers (customer_id),
    event_at    TEXT NOT NULL,
    event_type  TEXT NOT NULL,
    device      TEXT
);
"""

PRODUCTS = [  # (name, category, price): a stationery and games shop; two categories left empty on purpose
    ("Carnet A5 ligné", "papeterie", 6.5), ("Carnet A5 pointillé", "papeterie", 7.0),
    ("Stylo plume", "papeterie", 24.0), ("Cartouches d'encre (x6)", "papeterie", 3.5),
    ("Crayons de couleur (x24)", "papeterie", 12.0), ("Agenda 2026", "papeterie", 15.0),
    ("Feutres fins (x10)", "papeterie", 9.5), ("Classeur A4", "papeterie", 4.0),
    ("Le Tour du monde en 80 jours", "livres", 8.9), ("Les Aventures de Sherlock Holmes", "livres", 9.9),
    ("Vingt mille lieues sous les mers", "livres", 8.9), ("Atlas du monde", "livres", 29.0),
    ("Manuel de calligraphie", "livres", 19.5), ("Carnet de voyage illustré", "livres", 22.0),
    ("Puzzle 1000 pièces", "jeux", 17.0), ("Jeu de cartes", "jeux", 6.0), ("Échecs en bois", "jeux", 35.0),
    ("Jeu de l'oie", "jeux", 14.0), ("Mots croisés (recueil)", "jeux", 7.5), ("Énigmes de détective", "jeux", 12.5),
    ("Globe terrestre", "cadeaux", 45.0), ("Marque-pages (x5)", "cadeaux", 5.0), ("Coffret papeterie", "cadeaux", 39.0),
    ("Carte postale ancienne", "cadeaux", 2.0), ("Loupe de lecture", None, 11.0), ("Tampon encreur", None, 8.0),
]
COUNTRIES = ["FR", "BE", "CH", "CA"]
COUNTRY_P = [0.58, 0.16, 0.10, 0.16]
CHANNELS = ["web", "app", "magasin"]
CHANNEL_P = [0.55, 0.30, 0.15]


def db_path(root: str | Path | None = None) -> Path:
    """The path of the reference database in the repository."""
    if root is None:
        from wb.core import repo_root
        root = repo_root()
    return Path(root) / DB_FILE


def add_days(day: str, days: int) -> str:
    """``"2026-03-01"`` plus ``days`` days, as an ISO date (``"2026-05-30"`` for 90 days)."""
    return (dt.date.fromisoformat(day) + dt.timedelta(days=int(days))).isoformat()


# ---------------------------------------------------------------------------------------------------------------------
# Building the file
# ---------------------------------------------------------------------------------------------------------------------
def _penguin_rows(root: Path) -> list[tuple]:
    import pandas as pd

    df = pd.read_csv(root / "data" / "penguins.csv")
    rows = []
    for i, r in enumerate(df.itertuples(index=False), start=1):
        def val(x, cast=float):
            return None if pd.isna(x) else cast(x)
        rows.append((i, r.species, r.island, val(r.bill_length_mm), val(r.bill_depth_mm),
                     val(r.flipper_length_mm, int), val(r.body_mass_g, int), val(r.sex, str), int(r.year)))
    return rows


def _california_rows(root: Path) -> list[tuple]:
    import pandas as pd

    df = pd.read_csv(root / "data" / "california_housing.csv")
    keep = np.sort(np.random.default_rng(0).choice(len(df), size=CALIFORNIA_ROWS, replace=False))
    rows = []
    for i in keep:
        r = df.iloc[int(i)]
        rows.append((int(i),) + tuple(round(float(r[c]), 4) for c in df.columns))
    return rows


def _text_rows(root: Path) -> list[tuple]:
    import re

    from wb.datasets import strip_gutenberg

    books = {"verne": ("verne_tour_du_monde_pg800.txt", re.compile(r"^[IVXL]+$"), 99),
             "holmes": ("holmes_adventures_pg1661.txt", re.compile(r"^[IVXL]+\. [A-Z]"), HOLMES_STORIES)}
    rows, line_id = [], 0
    for book, (name, heading, max_chapter) in books.items():
        text = strip_gutenberg((root / "data" / "text" / name).read_text(encoding="utf-8"))
        chapter, seen_first = 0, False
        for line_no, line in enumerate(text.splitlines(), start=1):
            stripped = line.strip()
            if heading.match(stripped):
                chapter += 1
                seen_first = True
            if chapter > max_chapter:
                break
            if not stripped or not seen_first:
                continue
            line_id += 1
            rows.append((line_id, book, chapter, line_no, stripped))
    return rows


def _stamp(day: dt.date, seconds: int) -> str:
    return f"{day.isoformat()} {seconds // 3600:02d}:{seconds % 3600 // 60:02d}:{seconds % 60:02d}"


def _poisson_days(rng, start: int, end: int, rate_per_day: float) -> list[int]:
    """Days (offsets from SHOP_START) of the events of a Poisson process of ``rate_per_day`` on [start, end)."""
    if end <= start or rate_per_day <= 0:
        return []
    n = rng.poisson(rate_per_day * (end - start))
    return sorted(int(d) for d in rng.integers(start, end, size=n))


def _shop_rows() -> dict[str, list[tuple]]:
    """The four tables of the shop, deterministic (seed SHOP_SEED)."""
    rng = np.random.default_rng(SHOP_SEED)
    n_days = (SHOP_END - SHOP_START).days + 1
    last_signup = (dt.date(2026, 4, 30) - SHOP_START).days
    prices = np.array([p[2] for p in PRODUCTS])
    pop = np.linspace(2.0, 0.6, len(PRODUCTS))
    pop = pop / pop.sum()

    customers, orders, events = [], [], []
    for cid in range(1, N_CUSTOMERS + 1):
        signup = int(rng.integers(0, last_signup + 1))
        engagement = float(np.exp(rng.normal(np.log(1.1), 0.55)))        # orders per 30 days while active
        lifetime = float(rng.exponential(140.0 + 160.0 * min(engagement, 2.5)))
        churn = signup + max(int(lifetime), 20)                          # the day the customer stops buying
        country = None if rng.random() < 0.04 else str(rng.choice(COUNTRIES, p=COUNTRY_P))
        channel = str(rng.choice(CHANNELS, p=CHANNEL_P))
        birth = None if rng.random() < 0.15 else int(rng.integers(1950, 2006))
        customers.append((cid, (SHOP_START + dt.timedelta(days=signup)).isoformat(), country, channel, birth))

        warn = max(signup, churn - 45)                                   # the weeks before churn: less, and tickets
        end_active = min(churn, n_days)
        order_days = (_poisson_days(rng, signup, min(warn, n_days), engagement / 30)
                      + _poisson_days(rng, min(warn, n_days), end_active, 0.45 * engagement / 30))
        visit_days = (_poisson_days(rng, signup, min(warn, n_days), 1.4 * engagement / 30)
                      + _poisson_days(rng, min(warn, n_days), end_active, 0.6 * engagement / 30)
                      + _poisson_days(rng, end_active, n_days, 0.25 / 30))
        cart_days = _poisson_days(rng, signup, end_active, 0.5 * engagement / 30)
        ticket_days = (_poisson_days(rng, signup, min(warn, n_days), 0.04 / 30)
                       + _poisson_days(rng, min(warn, n_days), end_active, 0.9 / 30))
        favourite = rng.choice(len(PRODUCTS), size=3, replace=False, p=pop)
        for day in order_days:
            pid = int(favourite[rng.integers(0, 3)]) if rng.random() < 0.6 else int(rng.choice(len(PRODUCTS), p=pop))
            status = str(rng.choice(["paid", "cancelled", "refunded"], p=[0.92, 0.05, 0.03]))
            coupon = None
            if rng.random() < 0.12:
                coupon = "BIENVENUE" if day - signup < 30 else "FIDELITE"
            orders.append((cid, pid + 1, _stamp(SHOP_START + dt.timedelta(days=day), int(rng.integers(8 * 3600, 23 * 3600))),
                           int(1 + rng.poisson(0.3)), float(prices[pid]), status, coupon))
        device_of = lambda: None if rng.random() < 0.06 else str(rng.choice(["mobile", "ordinateur"], p=[0.6, 0.4]))
        for kind, days in (("visite", visit_days), ("panier", cart_days), ("ticket", ticket_days)):
            for day in days:
                events.append((cid, _stamp(SHOP_START + dt.timedelta(days=day), int(rng.integers(7 * 3600, 24 * 3600))),
                               kind, device_of()))

    orders = sorted(orders, key=lambda r: (r[2], r[0]))
    out_orders, next_id = [], 1
    for r in orders:
        out_orders.append((next_id,) + r)
        next_id += 1
        if rng.random() < 0.02:                                         # a double (or triple) submission
            for _ in range(2 if rng.random() < 0.25 else 1):
                out_orders.append((next_id,) + r)
                next_id += 1
    events = sorted(events, key=lambda r: (r[1], r[0]))
    out_events, next_id = [], 1
    for r in events:
        out_events.append((next_id,) + r)
        next_id += 1
        if r[2] == "visite" and rng.random() < 0.03:
            out_events.append((next_id,) + r)
            next_id += 1
    products = [(i + 1, name, cat, price) for i, (name, cat, price) in enumerate(PRODUCTS)]
    return {"customers": customers, "products": products, "orders": out_orders, "events": out_events}


def build(path: str | Path | None = None, root: str | Path | None = None) -> Path:
    """Write the database at ``path`` (default: ``data/sql/workbook.sqlite``), from scratch, deterministically: the
    same content (``iterdump``) on every machine; the bytes may differ between two SQLite versions."""
    if root is None:
        from wb.core import repo_root
        root = repo_root()
    root = Path(root)
    path = Path(path) if path is not None else root / DB_FILE
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    if tmp.exists():
        tmp.unlink()
    conn = sqlite3.connect(tmp)
    try:
        conn.execute("PRAGMA page_size = 4096")
        conn.executescript(SCHEMA + SHOP_SCHEMA)
        conn.executemany("INSERT INTO penguins VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)", _penguin_rows(root))
        conn.executemany("INSERT INTO california VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)", _california_rows(root))
        conn.executemany("INSERT INTO lines VALUES (?, ?, ?, ?, ?)", _text_rows(root))
        shop = _shop_rows()
        conn.executemany("INSERT INTO customers VALUES (?, ?, ?, ?, ?)", shop["customers"])
        conn.executemany("INSERT INTO products VALUES (?, ?, ?, ?)", shop["products"])
        conn.executemany("INSERT INTO orders VALUES (?, ?, ?, ?, ?, ?, ?, ?)", shop["orders"])
        conn.executemany("INSERT INTO events VALUES (?, ?, ?, ?, ?)", shop["events"])
        conn.commit()
        conn.execute("VACUUM")
    finally:
        conn.close()
    tmp.replace(path)
    return path


# ---------------------------------------------------------------------------------------------------------------------
# Reading
# ---------------------------------------------------------------------------------------------------------------------
def connect(path: str | Path | None = None, *, copy: bool = True) -> sqlite3.Connection:
    """A connection to the database of chapter B10.

    ``copy=True`` (the default) loads the file into memory (``sqlite3.Connection.backup``): the notebook may create
    tables and indexes, nothing is written to the versioned file. ``copy=False`` opens the file read-only
    (``mode=ro``). Foreign keys are enforced (``PRAGMA foreign_keys = ON``) in both cases.
    """
    path = Path(path) if path is not None else db_path()
    if not path.exists():
        raise FileNotFoundError(f"{path} n'existe pas : lance « python tools/build_datasets.py sql » (ou un git pull)")
    if copy:
        source = sqlite3.connect(f"file:{path.as_posix()}?mode=ro", uri=True)
        conn = sqlite3.connect(":memory:")
        try:
            source.backup(conn)
        finally:
            source.close()
    else:
        conn = sqlite3.connect(f"file:{path.as_posix()}?mode=ro", uri=True)
    conn.execute("PRAGMA foreign_keys = ON")
    return conn


def tables(conn: sqlite3.Connection) -> list[str]:
    """The names of the tables, in alphabetical order (``sqlite_master``; internal tables left out)."""
    rows = conn.execute("SELECT name FROM sqlite_master WHERE type = 'table' AND name NOT LIKE 'sqlite_%' "
                        "ORDER BY name").fetchall()
    return [r[0] for r in rows]


def schema(conn: sqlite3.Connection, table: str) -> list[tuple]:
    """``PRAGMA table_info``: one tuple ``(cid, name, type, notnull, default, pk)`` per column."""
    if table not in tables(conn):
        raise ValueError(f"unknown table {table!r}; tables: {tables(conn)}")
    return conn.execute(f'PRAGMA table_info("{table}")').fetchall()


def churn_labels(conn: sqlite3.Connection, as_of: str, horizon_days: int = 60, active_days: int = 90):
    """The labels of the churn problem of chapter B10 at the date ``as_of`` (a DataFrame indexed by ``customer_id``).

    A customer is **active** at ``as_of`` when he has at least one paid order in the ``active_days`` days before it
    (``[as_of - active_days, as_of)``); an active customer **churns** (``churned = 1``) when he has no paid order in
    the ``horizon_days`` days that follow (``[as_of, as_of + horizon_days)``). Only active customers are returned.
    Dates are compared as ISO strings: ``ordered_at < '2026-03-01'`` keeps everything before midnight of that day.
    """
    import pandas as pd

    sql = """
        WITH active AS (
            SELECT DISTINCT customer_id FROM orders
            WHERE status = 'paid' AND ordered_at >= :start AND ordered_at < :as_of
        ), later AS (
            SELECT DISTINCT customer_id FROM orders
            WHERE status = 'paid' AND ordered_at >= :as_of AND ordered_at < :end
        )
        SELECT a.customer_id, CASE WHEN l.customer_id IS NULL THEN 1 ELSE 0 END AS churned
        FROM active AS a LEFT JOIN later AS l ON l.customer_id = a.customer_id
        ORDER BY a.customer_id
    """
    params = {"as_of": as_of, "start": add_days(as_of, -active_days), "end": add_days(as_of, horizon_days)}
    return pd.read_sql_query(sql, conn, params=params, index_col="customer_id")


# ---------------------------------------------------------------------------------------------------------------------
# Helpers of the verification cells of the notebook (chapter B10)
# ---------------------------------------------------------------------------------------------------------------------
def result_of(conn: sqlite3.Connection, ex_id: str, name: str, query):
    """The result of the learner's query ``name`` (a DataFrame), or None after one line: ⏳ while the variable is
    still ``...`` (or empty), ❌ when SQLite refuses the query (its message, first line)."""
    import pandas as pd

    from wb.nbtools import said

    if not isinstance(query, str) or not query.strip():
        said(ex_id, "pending", f"⏳ Ex {ex_id} : {name} n'est pas encore écrite.")
        return None
    try:
        return pd.read_sql_query(query, conn)
    except Exception as exc:  # noqa: BLE001 - any error of the learner's SQL becomes one line
        message = str(exc).strip().splitlines()[0] if str(exc).strip() else type(exc).__name__
        said(ex_id, "wrong", f"❌ Ex {ex_id} : {name} ne s'exécute pas : {type(exc).__name__} : {message}")
        return None


def pick(ex_id: str, frame, column: str, where: dict | None = None, name: str = "ta requête"):
    """One value of a result: the column ``column`` of the single row whose columns equal ``where`` (or of the only
    row when ``where`` is None). None after a ❌ line that says what is missing (a column, the row, several rows)."""
    from wb.nbtools import said

    if frame is None:
        return None
    needed = [column] + list((where or {}).keys())
    missing = [c for c in needed if c not in frame.columns]
    if missing:
        said(ex_id, "wrong", f"❌ Ex {ex_id} : {name} n'a pas la colonne {missing[0]!r} (colonnes : "
                             f"{list(frame.columns)}) : nomme-la avec AS.")
        return None
    rows = frame
    for key, value in (where or {}).items():
        rows = rows[rows[key] == value]
    if len(rows) != 1:
        what = ", ".join(f"{k} = {v!r}" for k, v in (where or {}).items()) or "une seule ligne"
        said(ex_id, "wrong", f"❌ Ex {ex_id} : {name} devrait avoir une ligne {what} ; elle en a {len(rows)}.")
        return None
    value = rows[column].iloc[0]
    return value.item() if hasattr(value, "item") else value


def query_tests(ex_id: str, queries: dict, impl: str = "learner", **kwargs) -> None:
    """Run the tests of the queries of exercise ``ex_id`` (``tests/test_chb10_queries.py``, group
    ``test_b10_<n>_queries``): the queries are written to a temporary JSON file whose path is passed in the
    environment variable ``WB_B10_QUERIES``. A query still ``...`` is reported ⏳ by its test."""
    import json
    import tempfile

    from wb.nbtools import run_pytest_group

    from wb.nbtools import said

    number = ex_id.split(".", 1)[1]
    data = {name: (q if isinstance(q, str) and q.strip() else None) for name, q in queries.items()}
    if impl == "learner" and not any(data.values()):
        said(ex_id, "pending", f"⏳ Ex {ex_id} : les tests attendent tes requêtes ({', '.join(data)}).")
        return None
    with tempfile.TemporaryDirectory(prefix="wb_b10_") as tmp:
        path = Path(tmp) / "queries.json"
        path.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
        run_pytest_group("tests/test_chb10_queries.py", f"test_b10_{number}_queries", impl,
                         env={"WB_B10_QUERIES": str(path)}, **kwargs)
    return None


def shuffle_future(conn: sqlite3.Connection, as_of: str, seed: int = 0) -> sqlite3.Connection:
    """A copy of ``conn`` in which every order and event dated ``as_of`` or later is given to another customer (the
    customers of those rows are shuffled), one in three of them is removed, and each customer gets a paid order and a
    ticket at ``as_of`` 00:00:00. The past is untouched: a feature that reads only the past does not move; the labels,
    which read the future, do."""
    copy = sqlite3.connect(":memory:")
    conn.backup(copy)
    rng = np.random.default_rng(seed)
    for table, date_col, key in (("orders", "ordered_at", "order_id"), ("events", "event_at", "event_id")):
        rows = copy.execute(f"SELECT {key}, customer_id FROM {table} WHERE {date_col} >= ?", (as_of,)).fetchall()
        if not rows:
            continue
        ids = [r[0] for r in rows]
        shuffled = rng.permutation([r[1] for r in rows])
        copy.executemany(f"UPDATE {table} SET customer_id = ? WHERE {key} = ?",
                         [(int(c), int(i)) for c, i in zip(shuffled, ids)])
        copy.executemany(f"DELETE FROM {table} WHERE {key} = ?", [(int(i),) for i in ids[::3]])
    copy.execute("INSERT INTO orders (customer_id, product_id, ordered_at, quantity, unit_price, status) "
                 "SELECT customer_id, 1, ? || ' 00:00:00', 1, 6.5, 'paid' FROM customers", (as_of,))
    copy.execute("INSERT INTO events (customer_id, event_at, event_type) "
                 "SELECT customer_id, ? || ' 00:00:00', 'ticket' FROM customers", (as_of,))
    copy.commit()
    return copy


def plan(conn: sqlite3.Connection, query: str, params=()) -> list[str]:
    """The lines of ``EXPLAIN QUERY PLAN`` for ``query`` (the ``detail`` column: « SCAN events », « SEARCH events
    USING INDEX … »)."""
    return [row[3] for row in conn.execute("EXPLAIN QUERY PLAN " + query, params).fetchall()]
