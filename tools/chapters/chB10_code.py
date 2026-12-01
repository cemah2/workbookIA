"""The code cells of the chapter B10 notebook (used by chB10_parts.py and build_chB10.py).

Each exercise has its TODO cell (exercise notebook), its check cell (both notebooks: the solutions notebook runs it on
the reference), its solution and its ``wb.record`` cell. The reference queries come from
``solutions/b10_sql/queries.py`` (one source with ``tests/test_chb10_queries.py``).
"""

from __future__ import annotations

import importlib.util
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
_spec = importlib.util.spec_from_file_location("b10_queries", ROOT / "solutions" / "b10_sql" / "queries.py")
_queries = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_queries)
REF, BUGGY = _queries.REFERENCE, _queries.BUGGY


def sql_assign(names: list[str], source: dict = REF) -> str:
    """``Q8A = \"\"\"…\"\"\"`` lines for the solutions notebook (and the buggy queries of 🐛 B10.12)."""
    return "\n".join(f'{name} = """{source[name].strip(chr(10))}\n"""' for name in names)


RELOAD = 'mylearn = wb.load_mylearn("learner", missing_ok=True, fallback="ref", chapter="B10")   # reload your saved file\n'

# =====================================================================================================================
# Part A · reading one table
# =====================================================================================================================
TOOLS_A = r'''# Tools of the chapter: the database (an in-memory copy), pandas, the checks
import sqlite3

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from wb import sqldata
from wb import widgets as wbw
from wb.nbtools import (checked, challenge_report, filled, fr, pair, refuses, run_pytest_group, said, same,
                        tests_if_written, verdict, written)

IMPL = "«KIND»"                     # whose code the tests run: yours ("learner"), or the reference ("ref")
TEST_SQLTOOLS = "tests/test_chb10_sqltools.py"
conn = sqldata.connect()           # a copy of data/sql/workbook.sqlite in memory: write into it freely


def sql(query, params=()):
    """The result of a query as a DataFrame (pandas.read_sql_query on the chapter's database)."""
    return pd.read_sql_query(query, conn, params=params)


print("Tables :", ", ".join(f"{t} ({conn.execute(f'SELECT COUNT(*) FROM {t}').fetchone()[0]} lignes)"
                            for t in sqldata.tables(conn)))'''

TEASER = r'''# Provided: where the chapter leads. One query builds a training table for a churn model at a date: features read in the
# past only, the label read in the 60 days that follow. You will write this yourself (B10.16, B10.21).
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

TEASER_SQL = """
WITH paid AS (SELECT DISTINCT customer_id, ordered_at, quantity * unit_price AS amount
              FROM orders WHERE status = 'paid'),
past AS (SELECT customer_id, COUNT(*) AS n_orders, SUM(amount) AS revenue,
                julianday(:as_of) - julianday(date(MAX(ordered_at))) AS days_since_last
         FROM paid WHERE ordered_at >= date(:as_of, '-90 days') AND ordered_at < :as_of
         GROUP BY customer_id),
future AS (SELECT DISTINCT customer_id FROM paid
           WHERE ordered_at >= :as_of AND ordered_at < date(:as_of, '+60 days'))
SELECT p.*, CASE WHEN f.customer_id IS NULL THEN 1 ELSE 0 END AS churned
FROM past AS p LEFT JOIN future AS f ON f.customer_id = p.customer_id
"""
teaser = {d: sql(TEASER_SQL, {"as_of": d}) for d in ("2025-09-01", "2025-11-01", "2026-03-01")}
train_t = pd.concat([teaser["2025-09-01"], teaser["2025-11-01"]])
cols_t = ["n_orders", "revenue", "days_since_last"]
model_t = LogisticRegression(max_iter=1000).fit(train_t[cols_t], train_t["churned"])
test_t = teaser["2026-03-01"]
print(test_t.head(3).to_string(index=False))
print(f"{len(train_t)} lignes d'entraînement, {len(test_t)} de test ; AUC de test : "
      f"{fr(roc_auc_score(test_t['churned'], model_t.predict_proba(test_t[cols_t])[:, 1]))}")'''

# --------------------------------------------------------------------------------------------------- B10.8
TODO_8 = r'''# Ex B10.8: your four queries, each a text between triple quotes ("""SELECT ...""")
Q8A = ...  # a) Biscoe, at least 5500 g: penguin_id, species, sex, body_mass_g; heaviest first, then by penguin_id
Q8B = ...  # b) per species: species, n, mean_mass; ordered by species
Q8C = ...  # c) the (species, island) pairs with at least 52 penguins: species, island, n; n descending, then species
Q8D = ...  # d) California: income_band, n, mean_value; bands with at least 30 districts; ordered by income_band'''

CHECK_8 = r'''# Ex B10.8: three numbers read in your results, then the tests (each result compared with pandas)
d8a = sqldata.result_of(conn, "B10.8", "Q8A", Q8A)
if d8a is not None:
    wb.check("B10.8a", len(d8a), computed=True)                      # a) the number of rows
d8b = sqldata.result_of(conn, "B10.8", "Q8B", Q8B)
v8b = sqldata.pick("B10.8", d8b, "mean_mass", {"species": "Gentoo"}, "Q8B")
if v8b is not None:
    wb.check("B10.8b", v8b, computed=True)                           # b) the mean mass of the Gentoo
d8c = sqldata.result_of(conn, "B10.8", "Q8C", Q8C)
if d8c is not None:
    wb.check("B10.8c", len(d8c), computed=True)                      # c) the number of pairs
d8d = sqldata.result_of(conn, "B10.8", "Q8D", Q8D)
v8d = sqldata.pick("B10.8", d8d, "mean_value", {"income_band": 3}, "Q8D")
if v8d is not None:
    wb.check("B10.8d", v8d, computed=True)                           # d) the mean value of band 3
sqldata.query_tests("B10.8", {"Q8A": Q8A, "Q8B": Q8B, "Q8C": Q8C, "Q8D": Q8D}, impl=IMPL)'''

RECORD_8 = r'''n_gt_8 = len(sql("SELECT 1 FROM penguins WHERE island = 'Biscoe' AND body_mass_g > 5500"))
zero_mass_8 = sql("SELECT 1.0 * SUM(body_mass_g) / COUNT(*) AS m FROM penguins WHERE species = 'Gentoo'")["m"][0]
n_gt50_8 = len(sql("SELECT 1 FROM penguins GROUP BY species, island HAVING COUNT(*) > 52"))
n_where_8 = len(sql("SELECT 1 FROM penguins GROUP BY species, island"))
round_band_8 = sql("SELECT AVG(MedHouseVal) AS v FROM california WHERE ROUND(MedInc) = 3")["v"][0]
wb.record("B10.8a", len(d8a), mistakes={"relis le seuil : « au moins 5 500 g » garde aussi 5 500 g (>=, pas >)": n_gt_8},
          fractional="un nombre de lignes est un entier")
wb.record("B10.8b", v8b, decimals=4, mistakes={"une moyenne qui compte la masse manquante comme un zéro : AVG ignore les NULL, SUM / COUNT(*) non": zero_mass_8})
wb.record("B10.8c", len(d8c), mistakes={"relis le seuil : « au moins 52 » (>=, pas >)": n_gt50_8,
                                      "le filtre sur les groupes va dans HAVING, après GROUP BY": n_where_8},
          fractional="un nombre de lignes est un entier")
wb.record("B10.8d", v8d, decimals=4, mistakes={"CAST tronque (3,7 donne 3) ; ROUND arrondit à l'entier le plus proche : relis la définition de la tranche": round_band_8})'''

# --------------------------------------------------------------------------------------------------- B10.9 (🔮)
TODO_9 = r'''# Ex B10.9: your predictions, BEFORE running the next cell
notin_9 = ...       # a) an integer: the COUNT(*) of query a)
sum_null_9 = ...    # b) "A", "B" or "C"
groups_9 = ...      # c) an integer: the number of rows of query c)
null_first_9 = ...  # d) True or False: do the penguins without sex come first in query d)?
not_male_9 = ...    # e) an integer: the COUNT(*) of query e)'''

EXPERIMENT_9 = r'''Q9 = {"a": "SELECT COUNT(*) AS n FROM penguins WHERE sex NOT IN ('male', NULL)",
      "b": "SELECT SUM(body_mass_g) AS s FROM penguins WHERE body_mass_g IS NULL",
      "c": "SELECT sex, COUNT(*) AS n FROM penguins GROUP BY sex",
      "d": "SELECT penguin_id, sex FROM penguins ORDER BY sex, penguin_id LIMIT 3",
      "e": "SELECT COUNT(*) AS n FROM penguins WHERE sex != 'male'"}
for key, query in Q9.items():
    print(f"{key}) {query}\n{sql(query).to_string(index=False)}\n")
r9 = {key: sql(query) for key, query in Q9.items()}
measured_9 = {"a": int(r9["a"]["n"][0]), "b": "B" if pd.isna(r9["b"]["s"][0]) else "A", "c": len(r9["c"]),
              "d": bool(pd.isna(r9["d"]["sex"][0])), "e": int(r9["e"]["n"][0])}
wb.check("B10.9a", notin_9)
wb.check("B10.9b", sum_null_9)
wb.check("B10.9c", groups_9)
wb.check("B10.9d", null_first_9)
wb.check("B10.9e", not_male_9)'''

# --------------------------------------------------------------------------------------------------- B10.10 (🔨)
CHECK_10 = r'''with checked("B10.10"):
    S = mylearn.sqltools
    for query, params in (("SELECT species, COUNT(*) AS n FROM penguins GROUP BY species ORDER BY species", ()),
                          ("SELECT penguin_id, sex FROM penguins WHERE island = ? ORDER BY penguin_id", ("Dream",)),
                          ("SELECT customer_id, country FROM customers WHERE channel = :c ORDER BY customer_id",
                           {"c": "magasin"})):
        got_10 = S.query_df(conn, query, params)
        want_10 = pd.read_sql_query(query, conn, params=params)
        ok_10 = isinstance(got_10, pd.DataFrame) and list(got_10.columns) == list(want_10.columns) and \
            got_10.astype(object).where(got_10.notna(), None).values.tolist() == \
            want_10.astype(object).where(want_10.notna(), None).values.tolist()
        verdict("B10.10", ok_10, f"query_df rend le même tableau que read_sql_query ({len(want_10)} lignes).",
                f"query_df ne rend pas le tableau de read_sql_query pour : {query[:60]}…")
    refuses("B10.10", "query_df refuse une requête qui écrit (DELETE)", lambda: S.query_df(conn, "DELETE FROM penguins"))
    profile_10 = S.table_profile(conn, "orders", ["customer_id", "product_id", "ordered_at"])
    print(f"ℹ️ orders : {profile_10['n_rows']} lignes, {profile_10['n_duplicates']} doublons sur (client, produit, "
          f"date)\n{profile_10['columns'].to_string()}")
    wb.check("B10.10a", profile_10["n_duplicates"], computed=True)  # a) duplicated orders
    customers_10 = S.table_profile(conn, "customers")["columns"]
    wb.check("B10.10b", customers_10.loc["birth_year", "null_share"], computed=True)   # b) share without birth year'''

TESTS_10 = r'''tests_if_written(lambda: mylearn.sqltools.query_df(conn, "SELECT 1 AS one"), TEST_SQLTOOLS,
                 "test_query_df_ or test_table_profile_", IMPL, tiers=("core", "robust"), ex_id="B10.10",
                 what="query_df et table_profile", waiting="⏳ Ex B10.10 : les tests attendent query_df.")'''

RECORD_10 = r'''groups_10 = len(sql("SELECT 1 FROM orders GROUP BY customer_id, product_id, ordered_at HAVING COUNT(*) > 1"))
wb.record("B10.10a", profile_10["n_duplicates"], mistakes={"c'est le nombre de groupes répétés ; on compte les lignes en trop : n_rows moins le nombre de combinaisons distinctes": groups_10},
          fractional="un nombre de lignes est un entier")
wb.record("B10.10b", customers_10.loc["birth_year", "null_share"], decimals=4)'''

# --------------------------------------------------------------------------------------------------- B10.11
TODO_11 = r'''# Ex B10.11: your four queries on the shop
Q11A = ...  # a) category (NULL -> 'sans catégorie'), revenue of the paid orders; revenue descending
Q11B = ...  # b) customer_id, signup_date of the customers who never ordered; by customer_id
Q11C = ...  # c) channel, n_customers, n_buyers (customers with at least one paid order); by channel
Q11D = ...  # d) customer_id, country (NULL -> 'inconnu'), avg_basket, country_avg: baskets above twice their country's
            #    average; by customer_id'''

CHECK_11 = r'''# Ex B10.11: four numbers read in your results, then the tests
d11a = sqldata.result_of(conn, "B10.11", "Q11A", Q11A)
v11a = sqldata.pick("B10.11", d11a, "revenue", {"category": "sans catégorie"}, "Q11A")
if v11a is not None:
    wb.check("B10.11a", v11a, computed=True)          # a) the revenue of the products without a category
d11b = sqldata.result_of(conn, "B10.11", "Q11B", Q11B)
if d11b is not None:
    wb.check("B10.11b", len(d11b), computed=True)     # b) customers who never ordered
d11c = sqldata.result_of(conn, "B10.11", "Q11C", Q11C)
v11c = sqldata.pick("B10.11", d11c, "n_buyers", {"channel": "web"}, "Q11C")
if v11c is not None:
    wb.check("B10.11c", v11c, computed=True)          # c) buyers of the web channel
d11d = sqldata.result_of(conn, "B10.11", "Q11D", Q11D)
if d11d is not None:
    wb.check("B10.11d", len(d11d), computed=True)     # d) big baskets
sqldata.query_tests("B10.11", {"Q11A": Q11A, "Q11B": Q11B, "Q11C": Q11C, "Q11D": Q11D}, impl=IMPL)'''

RECORD_11 = r'''all_status_11 = sql("SELECT SUM(o.quantity * o.unit_price) AS r FROM orders o JOIN products p USING (product_id) WHERE p.category IS NULL")["r"][0]
paid_only_11 = len(sql("SELECT c.customer_id FROM customers c LEFT JOIN orders o ON o.customer_id = c.customer_id AND o.status = 'paid' WHERE o.order_id IS NULL"))
any_status_11 = sql("SELECT COUNT(DISTINCT o.customer_id) AS n FROM customers c JOIN orders o ON o.customer_id = c.customer_id WHERE c.channel = 'web'")["n"][0]
rows_11 = sql("SELECT COUNT(o.customer_id) AS n FROM customers c JOIN orders o ON o.customer_id = c.customer_id AND o.status = 'paid' WHERE c.channel = 'web'")["n"][0]
null_country_11 = len(sql(Q11D.replace("COALESCE(c.country, 'inconnu') AS country", "c.country AS country")))
wb.record("B10.11a", v11a, decimals=4, mistakes={"relis la question : les commandes payées seulement (status = 'paid')": all_status_11})
wb.record("B10.11b", len(d11b), mistakes={"relis la question : jamais commandé, quel que soit le statut de la commande": paid_only_11},
          fractional="un nombre de clients est un entier")
wb.record("B10.11c", v11c, mistakes={"relis la question : un acheteur a au moins une commande PAYÉE": any_status_11,
                                    "tu comptes des lignes de commandes : compte des clients distincts (COUNT(DISTINCT …))": rows_11},
          fractional="un nombre de clients est un entier")
wb.record("B10.11d", len(d11d), mistakes={"les clients sans pays ont disparu : une jointure sur une clé NULL ne trouve rien, d'où COALESCE avant la jointure": null_country_11},
          fractional="un nombre de clients est un entier")'''

# --------------------------------------------------------------------------------------------------- B10.12 (🐛)
CHECK_12 = r'''# Ex B10.12: one point per query; a query still as given answers ⏳
for name_12, query_12, ex_12 in (("Q12A", Q12A, "B10.12a"), ("Q12B", Q12B, "B10.12b"), ("Q12C", Q12C, "B10.12c")):
    if isinstance(query_12, str) and query_12.strip() == BUGGY_12[name_12].strip():
        said("B10.12", "pending", f"⏳ Ex B10.12 : {name_12} est encore la version donnée : corrige-la, puis relance.")
        continue
    d12 = sqldata.result_of(conn, "B10.12", name_12, query_12)
    if d12 is None:
        continue
    if name_12 == "Q12A":
        wb.check(ex_12, len(d12), computed=True)                                   # a) one row per customer
    elif name_12 == "Q12B":
        v12 = sqldata.pick("B10.12", d12, "n_orders", {"customer_id": 1}, name_12)
        if v12 is not None:
            wb.check(ex_12, v12, computed=True)                                    # b) the orders of customer 1
    else:
        v12 = sqldata.pick("B10.12", d12, "mean_quantity", {"category": "jeux"}, name_12)
        if v12 is not None:
            wb.check(ex_12, v12, computed=True)                                    # c) the mean quantity of « jeux »
fixed_12 = {name: (q if not (isinstance(q, str) and q.strip() == BUGGY_12[name].strip()) else None)
            for name, q in (("Q12A", Q12A), ("Q12B", Q12B), ("Q12C", Q12C))}       # a query as given waits (⏳)
sqldata.query_tests("B10.12", fixed_12, impl=IMPL)'''

# --------------------------------------------------------------------------------------------------- B10.13
TODO_13 = r'''# Ex B10.13: your three queries with window functions
Q13A = ...  # a) customer_id, event_at, event_type of the LAST event of each customer (ties: the largest event_id)
Q13B = ...  # b) customer_id, order_id, ordered_at, gap_days for the paid orders (LAG, in days)
Q13C = ...  # c) day, revenue, revenue_7 (mean of the revenue over this row and the 6 rows before)'''

CHECK_13 = r'''# Ex B10.13: three numbers read in your results, then the tests
d13a = sqldata.result_of(conn, "B10.13", "Q13A", Q13A)
if d13a is not None and "event_type" in d13a.columns:
    wb.check("B10.13a", int((d13a["event_type"] == "ticket").sum()), computed=True)   # a) last event = a ticket
d13b = sqldata.result_of(conn, "B10.13", "Q13B", Q13B)
if d13b is not None and "gap_days" in d13b.columns:
    wb.check("B10.13b", float(d13b["gap_days"].median()), computed=True)             # b) the median gap
d13c = sqldata.result_of(conn, "B10.13", "Q13C", Q13C)
v13c = sqldata.pick("B10.13", d13c, "revenue_7", {"day": "2025-02-09"}, "Q13C")
if v13c is not None:
    wb.check("B10.13c", v13c, computed=True)                                         # c) the rolling mean on 2025-02-09
sqldata.query_tests("B10.13", {"Q13A": Q13A, "Q13B": Q13B, "Q13C": Q13C}, impl=IMPL)'''

PLOT_13 = r'''# Provided: the daily revenue and its rolling mean (your Q13C), once it runs
if d13c is not None and {"day", "revenue", "revenue_7"} <= set(d13c.columns):
    fig, ax = plt.subplots(figsize=(9, 3.2))
    days_13 = pd.to_datetime(d13c["day"])
    ax.bar(days_13, d13c["revenue"], width=1.0, color="#c9d6ea", label="chiffre d'affaires du jour")
    ax.plot(days_13, d13c["revenue_7"], color="#eb6834", label="moyenne sur 7 lignes")
    ax.set_ylabel("euros"); ax.legend(loc="upper left"); ax.set_title("Ventes payées par jour")
    plt.show()
else:
    print("⏳ le graphique attend ta requête Q13C.")'''

RECORD_13 = r'''asc_13 = sql("""WITH r AS (SELECT event_type, ROW_NUMBER() OVER (PARTITION BY customer_id ORDER BY event_at, event_id) AS rn
             FROM events) SELECT COUNT(*) AS n FROM r WHERE rn = 1 AND event_type = 'ticket'""")["n"][0]
all_13 = sql("""SELECT julianday(ordered_at) - julianday(LAG(ordered_at) OVER (PARTITION BY customer_id ORDER BY ordered_at, order_id)) AS g
             FROM orders""")["g"].median()
nopart_13 = sql("""SELECT julianday(ordered_at) - julianday(LAG(ordered_at) OVER (ORDER BY ordered_at, order_id)) AS g
             FROM orders WHERE status = 'paid'""")["g"].median()
range_13 = sql("""WITH d AS (SELECT date(ordered_at) AS day, SUM(quantity * unit_price) AS revenue FROM orders
             WHERE status = 'paid' GROUP BY 1)
             SELECT AVG(d2.revenue) AS r FROM d AS d1 JOIN d AS d2 ON d2.day > date(d1.day, '-7 days') AND d2.day <= d1.day
             WHERE d1.day = '2025-02-09'""")["r"][0]
wb.record("B10.13a", int((d13a["event_type"] == "ticket").sum()),
          mistakes={"ORDER BY event_at sans DESC : tu gardes le PREMIER événement de chaque client": int(asc_13)})
wb.record("B10.13b", float(d13b["gap_days"].median()), decimals=4,
          mistakes={"relis la question : les commandes payées seulement": float(all_13),
                    "sans PARTITION BY customer_id, LAG prend la commande précédente de n'importe quel client": float(nopart_13)})
wb.record("B10.13c", v13c, decimals=4,
          mistakes={"une moyenne sur 7 JOURS de calendrier, pas sur 7 lignes : relis le cadre ROWS BETWEEN 6 PRECEDING AND CURRENT ROW": float(range_13)})'''

# --------------------------------------------------------------------------------------------------- B10.14
TODO_14 = r'''# Ex B10.14: the same question in SQL and in pandas
Q14 = ...  # a) country (NULL -> 'inconnu'), year ('2025', '2026'), revenue of the paid orders; by country, then year


def pandas_14(orders, customers):
    """b) The table of Q14 computed in pandas from the two DataFrames (same columns, same order of rows)."""
    raise NotImplementedError("pandas_14")


def fogg_14(lines):
    """c) In pandas: how many lines of Verne (book == 'verne') contain « Fogg », as the SQL query of the statement
    counts them. Returns an int."""
    raise NotImplementedError("fogg_14")


def save_14(frame, conn):
    """d) Write ``frame`` into the table ``revenue_by_year`` of ``conn`` (replace it if it exists, no index column)."""
    raise NotImplementedError("save_14")'''

CHECK_14 = r'''# Ex B10.14: SQL and pandas side by side
orders_14, customers_14 = sql("SELECT * FROM orders"), sql("SELECT * FROM customers")
d14 = sqldata.result_of(conn, "B10.14", "Q14", Q14)
v14 = sqldata.pick("B10.14", d14, "revenue", {"country": "FR", "year": "2025"}, "Q14")
if v14 is not None:
    wb.check("B10.14a", v14, computed=True)                     # a) France, 2025
with checked("B10.14"):
    p14 = pandas_14(orders_14.copy(), customers_14.copy())
    if d14 is not None and isinstance(p14, pd.DataFrame):
        p14 = p14.reset_index(drop=True)
        same_14 = list(p14.columns) == list(d14.columns) and len(p14) == len(d14) and all(
            np.allclose(p14[c], d14[c]) if pd.api.types.is_numeric_dtype(d14[c]) else (p14[c].astype(str) == d14[c]).all()
            for c in d14.columns)
        verdict("B10.14", same_14, "pandas_14 rend le même tableau que ta requête Q14 (colonnes, ordre, valeurs).",
                f"pandas_14 ne rend pas le tableau de Q14 : colonnes {list(p14.columns)} contre {list(d14.columns)}, "
                f"{len(p14)} lignes contre {len(d14)} (l'année est un texte comme strftime('%Y', …) ?)")
    elif d14 is not None:
        verdict("B10.14", False, "", f"pandas_14 doit rendre un DataFrame, pas {type(p14).__name__}")
with checked("B10.14"):
    lines_14 = sql("SELECT * FROM lines")
    FOGG_SQL = "SELECT COUNT(*) AS n FROM lines WHERE book = 'verne' AND text LIKE '%fogg%'"
    wb.check("B10.14c", fogg_14(lines_14.copy()), computed=True)   # c) the count of the SQL query, in pandas
with checked("B10.14"):
    if d14 is not None:
        save_14(d14, conn)
        back_14 = sql("SELECT * FROM revenue_by_year")
        verdict("B10.14", list(back_14.columns) == list(d14.columns) and len(back_14) == len(d14),
                f"la table revenue_by_year a {len(back_14)} lignes et les colonnes {list(back_14.columns)}.",
                f"revenue_by_year a les colonnes {list(back_14.columns)} : to_sql(..., index=False) ?")
sqldata.query_tests("B10.14", {"Q14": Q14}, impl=IMPL)'''

SOLUTION_14 = r'''def pandas_14(orders, customers):
    """b) The table of Q14 computed in pandas from the two DataFrames (same columns, same order of rows)."""
    paid = orders[orders["status"] == "paid"].merge(customers[["customer_id", "country"]], on="customer_id")
    paid = paid.assign(country=paid["country"].fillna("inconnu"), year=paid["ordered_at"].str[:4],
                       revenue=paid["quantity"] * paid["unit_price"])
    return paid.groupby(["country", "year"], as_index=False)["revenue"].sum().sort_values(["country", "year"])


def fogg_14(lines):
    """c) In pandas: how many lines of Verne contain « Fogg », as the SQL query counts them. Returns an int."""
    verne = lines[lines["book"] == "verne"]
    return int(verne["text"].str.contains("fogg", case=False, regex=False).sum())


def save_14(frame, conn):
    """d) Write ``frame`` into the table ``revenue_by_year`` of ``conn`` (replace it if it exists, no index column)."""
    frame.to_sql("revenue_by_year", conn, if_exists="replace", index=False)'''

RECORD_14 = r'''sql_fogg_14 = int(sql(FOGG_SQL)["n"][0])
case_14 = int(lines_14[lines_14["book"] == "verne"]["text"].str.contains("Fogg").sum())
all_status_14 = sql("""SELECT SUM(o.quantity * o.unit_price) AS r FROM orders o JOIN customers c USING (customer_id)
                       WHERE c.country = 'FR' AND o.ordered_at < '2026'""")["r"][0]
wb.record("B10.14a", v14, decimals=4, mistakes={"relis la question : les commandes payées seulement": all_status_14})
wb.record("B10.14c", sql_fogg_14, mistakes={"str.contains respecte la casse ; LIKE ne la respecte pas pour les lettres ASCII : « FOGG » compte aussi": case_14},
          fractional="un nombre de lignes est un entier")'''

# --------------------------------------------------------------------------------------------------- B10.15 (🔮)
GIVEN_15 = r'''# Provided: two ways to build the same training table. HONEST_15 reads the past of each date only; LEAKY_15 joins every
# paid order of the customer, without « AND ordered_at < :as_of »: the jointure qui regarde l'avenir.
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

HONEST_15 = """
SELECT c.customer_id,
       COUNT(o.order_id) AS n_orders,
       julianday(:as_of) - julianday(date(MAX(o.ordered_at))) AS days_since_last
FROM customers AS c
JOIN orders AS o ON o.customer_id = c.customer_id AND o.status = 'paid'
                AND o.ordered_at >= :start AND o.ordered_at < :as_of
GROUP BY c.customer_id
"""
LEAKY_15 = """
SELECT c.customer_id,
       COUNT(o.order_id) AS n_orders,
       julianday(:as_of) - julianday(date(MAX(o.ordered_at))) AS days_since_last
FROM customers AS c
JOIN orders AS o ON o.customer_id = c.customer_id AND o.status = 'paid'
                AND o.ordered_at >= :start
GROUP BY c.customer_id
"""
TRAIN_15 = [f"2025-{m:02d}-01" for m in range(6, 13)]
TEST_15 = ["2026-02-01", "2026-03-01", "2026-04-01"]


def table_15(query, dates):
    """The rows of the customers active at each date (sqldata.churn_labels), with the features of `query`."""
    parts = []
    for d in dates:
        x = sql(query, {"as_of": d, "start": sqldata.add_days(d, -90)}).set_index("customer_id")
        parts.append(sqldata.churn_labels(conn, d).join(x, how="left").assign(as_of=d))
    return pd.concat(parts)'''

TODO_15 = r'''# Ex B10.15: your predictions, BEFORE running the next cell
# Ranges for a) and b): "A" below 0.6 · "B" from 0.6 to 0.8 · "C" above 0.8
auc_honest_15 = ...   # a) the test AUC of the model trained on HONEST_15
auc_leak_15 = ...     # b) the test AUC of the model trained on LEAKY_15, tested on LEAKY_15 features
prod_better_15 = ...  # c) True or False: in production (honest features), does the leaky model beat the honest one?'''

EXPERIMENT_15 = r'''cols_15 = ["n_orders", "days_since_last"]
honest_train_15, honest_test_15 = table_15(HONEST_15, TRAIN_15), table_15(HONEST_15, TEST_15)
leaky_train_15, leaky_test_15 = table_15(LEAKY_15, TRAIN_15), table_15(LEAKY_15, TEST_15)


def auc_15(model, table):
    return roc_auc_score(table["churned"], model.predict_proba(table[cols_15])[:, 1])


honest_model_15 = make_pipeline(StandardScaler(), LogisticRegression()).fit(honest_train_15[cols_15], honest_train_15["churned"])
leaky_model_15 = make_pipeline(StandardScaler(), LogisticRegression()).fit(leaky_train_15[cols_15], leaky_train_15["churned"])
a15, b15 = auc_15(honest_model_15, honest_test_15), auc_15(leaky_model_15, leaky_test_15)
prod15 = auc_15(leaky_model_15, honest_test_15)    # in production, the future is unknown: honest features only
print(f"modèle honnête, test honnête        : AUC {fr(a15)}")
print(f"modèle qui fuit, test qui fuit      : AUC {fr(b15)}")
print(f"modèle qui fuit, en production      : AUC {fr(prod15)}")
band_15 = lambda v: "A" if v < 0.6 else "B" if v < 0.8 else "C"   # noqa: E731
wb.check("B10.15a", auc_honest_15)
wb.check("B10.15b", auc_leak_15)
wb.check("B10.15c", prod_better_15)'''

# --------------------------------------------------------------------------------------------------- B10.16 (🔨)
CHECK_16 = r'''with checked("B10.16"):
    S = mylearn.sqltools
    tables_16 = {t: sql(f"SELECT * FROM {t}") for t in ("customers", "orders", "events")}


    def oracle_16(as_of, window=90):                 # the docstring, in pandas
        start = sqldata.add_days(as_of, -window)
        o, e, c = tables_16["orders"], tables_16["events"], tables_16["customers"]
        paid = o[(o["status"] == "paid") & (o["ordered_at"] < as_of)].drop(columns="order_id").drop_duplicates()
        win = paid[paid["ordered_at"] >= start]
        tk = e[(e["event_type"] == "ticket") & (e["event_at"] >= start) & (e["event_at"] < as_of)]
        tk = tk.drop(columns="event_id").drop_duplicates()
        out = c[c["signup_date"] < as_of].set_index("customer_id").sort_index()[[]]
        out["tenure_days"] = (pd.Timestamp(as_of) - pd.to_datetime(c.set_index("customer_id")["signup_date"])).dt.days
        out["n_orders"] = win.groupby("customer_id").size().reindex(out.index, fill_value=0)
        out["revenue"] = (win["quantity"] * win["unit_price"]).groupby(win["customer_id"]).sum().reindex(out.index, fill_value=0.0)
        last = pd.to_datetime(paid.groupby("customer_id")["ordered_at"].max().str[:10])
        out["days_since_last"] = (pd.Timestamp(as_of) - last).dt.days.reindex(out.index).astype(float)
        out["n_tickets"] = tk.groupby("customer_id").size().reindex(out.index, fill_value=0)
        return out


    for as_of_16 in ("2025-10-01", "2026-03-01"):
        got_16 = S.point_in_time_features(conn, as_of_16)
        want_16 = oracle_16(as_of_16)
        if not isinstance(got_16, pd.DataFrame) or list(got_16.columns) != list(want_16.columns):
            verdict("B10.16", False, "", f"les colonnes attendues sont {list(want_16.columns)}, dans cet ordre")
            break
        same("B10.16", f"les features au {as_of_16} (le calcul de la docstring en pandas)",
             got_16.reindex(want_16.index).to_numpy(dtype=float), want_16.to_numpy(dtype=float), rtol=1e-9, atol=1e-9)
    shuffled_16 = sqldata.shuffle_future(conn, "2026-03-01")
    same("B10.16", "les features au 2026-03-01 une fois l'avenir mélangé (elles ne doivent pas bouger)",
         S.point_in_time_features(shuffled_16, "2026-03-01").to_numpy(dtype=float),
         S.point_in_time_features(conn, "2026-03-01").to_numpy(dtype=float), rtol=1e-9, atol=1e-9)
    f16 = S.point_in_time_features(conn, "2026-03-01")
    wb.check("B10.16a", len(f16), computed=True)                                 # a) customers at 2026-03-01
    wb.check("B10.16b", float(f16["days_since_last"].mean()), computed=True)     # b) the mean recency (NaN left out)
    wb.check("B10.16c", int(f16["n_tickets"].sum()), computed=True)              # c) tickets in the window'''

TESTS_16 = r'''tests_if_written(lambda: mylearn.sqltools.point_in_time_features(conn, "2026-03-01"), TEST_SQLTOOLS,
                 "test_point_in_time_features_", IMPL, tiers=("core", "robust"), ex_id="B10.16",
                 what="point_in_time_features", waiting="⏳ Ex B10.16 : les tests attendent point_in_time_features.")'''

RECORD_16 = r'''leaky_16 = sql("""SELECT AVG(julianday('2026-03-01') - julianday(date(last))) AS m FROM
                  (SELECT MAX(ordered_at) AS last FROM orders WHERE status = 'paid' GROUP BY customer_id)""")["m"][0]
le_16 = len(sql("SELECT 1 FROM customers WHERE signup_date <= '2026-03-01'"))
ever_16 = int(sql("""SELECT COUNT(*) AS n FROM events AS e JOIN customers AS c USING (customer_id)
                     WHERE e.event_type = 'ticket' AND e.event_at < '2026-03-01' AND c.signup_date < '2026-03-01'""")["n"][0])
wb.record("B10.16a", len(f16), mistakes={"le client inscrit le jour même n'a pas encore de passé : signup_date < as_of, pas <=": le_16},
          fractional="un nombre de clients est un entier")
wb.record("B10.16b", float(f16["days_since_last"].mean()), decimals=4,
          mistakes={"la dernière commande est cherchée dans TOUTE la table, futur compris : filtre ordered_at < as_of": float(leaky_16)})
wb.record("B10.16c", int(f16["n_tickets"].sum()),
          mistakes={"relis la fenêtre : les tickets des 90 jours avant as_of, pas tous ceux d'avant": ever_16},
          fractional="un nombre de tickets est un entier")'''

# --------------------------------------------------------------------------------------------------- manipulation (date)
WIDGET_17 = r'''# Provided: slide the reference date. Five customers, their paid orders (dots) and tickets (crosses); the shaded band is
# the 90-day window [as_of - 90 days, as_of); orange dots are the future, which the features must not see.
DATES_W = [f"{y}-{m:02d}-01" for y, m in [(2025, 7), (2025, 8), (2025, 9), (2025, 10), (2025, 11), (2025, 12),
                                          (2026, 1), (2026, 2), (2026, 3), (2026, 4), (2026, 5)]]
WHO_W = [4, 7, 12, 21, 33]
orders_w = sql(f"SELECT customer_id, ordered_at FROM orders WHERE status = 'paid' AND customer_id IN {tuple(WHO_W)}")
tickets_w = sql(f"SELECT customer_id, event_at FROM events WHERE event_type = 'ticket' AND customer_id IN {tuple(WHO_W)}")
orders_w["t"], tickets_w["t"] = pd.to_datetime(orders_w["ordered_at"]), pd.to_datetime(tickets_w["event_at"])
FEATURES_W = {d: sql(HONEST_15, {"as_of": d, "start": sqldata.add_days(d, -90)}).set_index("customer_id") for d in DATES_W}
LABELS_W = {d: sqldata.churn_labels(conn, d) for d in DATES_W}


def draw_as_of(ax, as_of="2026-01-01"):
    t0 = pd.Timestamp(as_of)
    ax.axvspan(t0 - pd.Timedelta(days=90), t0, color="#2a78d6", alpha=0.12)
    ax.axvspan(t0, t0 + pd.Timedelta(days=60), color="#1baf7a", alpha=0.10)
    ax.axvline(t0, color="#0b0b0b", lw=1.5)
    for row, cid in enumerate(WHO_W):
        o = orders_w[orders_w["customer_id"] == cid]
        past = o["t"] < t0
        ax.plot(o.loc[past, "t"], [row] * past.sum(), "o", color="#2a78d6", ms=5)
        ax.plot(o.loc[~past, "t"], [row] * (~past).sum(), "o", color="#eb6834", ms=5, alpha=0.6)
        k = tickets_w[tickets_w["customer_id"] == cid]
        ax.plot(k["t"], [row + 0.25] * len(k), "x", color="#52514e", ms=6)
        f = FEATURES_W[as_of]
        n = int(f.loc[cid, "n_orders"]) if cid in f.index else 0
        lab = LABELS_W[as_of]
        status = "inactif" if cid not in lab.index else ("part" if lab.loc[cid, "churned"] else "reste")
        ax.text(pd.Timestamp("2026-07-05"), row, f"{n} cde · {status}", va="center", fontsize=8.5, family="monospace")
    ax.set_yticks(range(len(WHO_W)), [f"client {c}" for c in WHO_W])
    ax.set_xlim(pd.Timestamp("2025-01-01"), pd.Timestamp("2026-10-15"))
    ax.set_ylim(-0.6, len(WHO_W) - 0.3)
    ax.set_title(f"date de référence : {as_of}")


wbw.explore(draw_as_of, as_of=DATES_W, grid={"as_of": ["2025-09-01", "2025-12-01", "2026-03-01", "2026-05-01"]},
            size=(9, 3.4), labels={"as_of": "date de référence : {}"})
plt.show()'''

# --------------------------------------------------------------------------------------------------- B10.17 (🔬)
GIVEN_17 = r'''# Provided: the leaky recency, i.e. the days since the last paid order of the WHOLE table (future included)
def leaky_days_17(as_of):
    """Days from the last paid order of each customer, anywhere in the table, to as_of (negative if it is later)."""
    d = sql("""SELECT customer_id, julianday(:as_of) - julianday(date(MAX(ordered_at))) AS days
               FROM orders WHERE status = 'paid' GROUP BY customer_id""", {"as_of": as_of})
    return d.set_index("customer_id")["days"]


DATES_17 = [f"2025-{m:02d}-01" for m in range(5, 13)] + [f"2026-{m:02d}-01" for m in range(1, 5)]'''

TODO_17 = r'''from sklearn.metrics import roc_auc_score


def leak_curve_17(dates):
    """For each date: the AUC of the honest recency (days_since_last of point_in_time_features) and of the leaky one
    (leaky_days_17) as churn scores, on the customers active at that date (sqldata.churn_labels).

    Returns a DataFrame indexed by the dates (index named "as_of"), columns "auc_honest" and "auc_leak", floats."""
    raise NotImplementedError("leak_curve_17")'''

CHECK_17 = r'''with checked("B10.17"):
    curve_17 = leak_curve_17(DATES_17)
    if not isinstance(curve_17, pd.DataFrame) or not {"auc_honest", "auc_leak"} <= set(curve_17.columns):
        verdict("B10.17", False, "", "leak_curve_17 doit rendre un DataFrame aux colonnes auc_honest et auc_leak")
    else:
        print(curve_17.round(3).to_string())
        wb.check("B10.17a", float(curve_17["auc_honest"].mean()), computed=True)   # a) the mean honest AUC
        wb.check("B10.17b", float(curve_17["auc_leak"].mean()), computed=True)     # b) the mean leaky AUC
        fig, ax = plt.subplots(figsize=(7.5, 3.2))
        x17 = pd.to_datetime(pd.Index(curve_17.index))
        ax.plot(x17, curve_17["auc_honest"], "o-", color="#2a78d6", label="récence honnête")
        ax.plot(x17, curve_17["auc_leak"], "s--", color="#eb6834", label="récence qui regarde l'avenir")
        ax.axhline(0.5, color="#52514e", lw=1, ls=":")
        ax.set_ylim(0.4, 1.02); ax.set_ylabel("AUC (un seul score)"); ax.legend(loc="lower right")
        ax.set_title("La fuite, date après date")
        plt.show()'''

SOLUTION_17 = r'''from sklearn.metrics import roc_auc_score


def leak_curve_17(dates):
    """For each date: the AUC of the honest recency and of the leaky one, on the customers active at that date."""
    rows = []
    for d in dates:
        labels = sqldata.churn_labels(conn, d)
        honest = mylearn.sqltools.point_in_time_features(conn, d)["days_since_last"].reindex(labels.index)
        leak = leaky_days_17(d).reindex(labels.index)
        rows.append({"as_of": d, "auc_honest": roc_auc_score(labels["churned"], honest),
                     "auc_leak": roc_auc_score(labels["churned"], leak)})
    return pd.DataFrame(rows).set_index("as_of")'''

RECORD_17 = r'''inverted_17 = 1 - float(curve_17["auc_honest"].mean())
wb.record("B10.17a", float(curve_17["auc_honest"].mean()), decimals=4,
          mistakes={"un score sous 0,5 : le signe est inversé (plus de jours depuis la dernière commande, c'est plus de risque de partir)": inverted_17})
wb.record("B10.17b", float(curve_17["auc_leak"].mean()), decimals=4)'''

# --------------------------------------------------------------------------------------------------- B10.18 (📈)
GIVEN_18 = r'''# Provided: a big copy of the events (40 times the table, ≈ 430 000 rows), three queries, their plans and their times,
# before and after an index on (customer_id, event_at)
import time

conn.execute("DROP TABLE IF EXISTS events_big")
conn.execute("""CREATE TABLE events_big AS
                WITH RECURSIVE k(i) AS (SELECT 0 UNION ALL SELECT i + 1 FROM k WHERE i < 39)
                SELECT e.customer_id + 600 * k.i AS customer_id, e.event_at, e.event_type FROM events AS e, k""")
QUERIES_18 = {1: "SELECT COUNT(*) FROM events_big WHERE customer_id = 4242",
              2: "SELECT COUNT(*) FROM events_big WHERE customer_id = 4242 AND event_at >= '2026-01-01'",
              3: "SELECT COUNT(*) FROM events_big WHERE date(event_at) = '2026-03-02'"}


def show_plans_18(title):
    print(title)
    for k, q in QUERIES_18.items():
        start = time.perf_counter()
        for _ in range(5):
            conn.execute(q).fetchone()
        ms = (time.perf_counter() - start) / 5 * 1000
        print(f"  requête {k} : {' | '.join(sqldata.plan(conn, q))}   ({ms:.2f} ms)")


show_plans_18(f"AVANT l'index ({conn.execute('SELECT COUNT(*) FROM events_big').fetchone()[0]} lignes)")
conn.execute("CREATE INDEX idx_big_customer_time ON events_big (customer_id, event_at)")
show_plans_18("APRÈS CREATE INDEX idx_big_customer_time ON events_big (customer_id, event_at)")'''

TODO_18 = r'''# Ex B10.18: what you read in the plans above
plan_before_18 = ...   # a) "A" for SCAN, "B" for SEARCH: the plan of query 1 BEFORE the index
plan_after_18 = ...    # b) "A" for SCAN, "B" for SEARCH: the plan of query 1 AFTER the index
still_scan_18 = ...    # c) 1, 2 or 3: the query that still reads the whole table after the index
two_columns_18 = ...   # d) True or False: after the index, query 2 uses both columns of the index'''

CHECK_18 = r'''with checked("B10.18"):
    wb.check("B10.18a", plan_before_18)
    wb.check("B10.18b", plan_after_18)
    wb.check("B10.18c", still_scan_18)
    wb.check("B10.18d", two_columns_18)'''

SOLUTION_18 = r'''plans_18 = {k: " ".join(sqldata.plan(conn, q)) for k, q in QUERIES_18.items()}
plan_before_18 = "A"            # read in the first block: SCAN events_big
plan_after_18 = "B" if plans_18[1].startswith("SEARCH") else "A"
still_scan_18 = next(k for k, p in plans_18.items() if p.startswith("SCAN"))
two_columns_18 = "event_at>?" in plans_18[2]'''

RECORD_18 = r'''wb.record("B10.18a", plan_before_18, mistakes={"sans index sur customer_id, SQLite ne sait pas où sont les lignes du client : relis la première ligne du bloc AVANT": "B"})
wb.record("B10.18b", plan_after_18, mistakes={"relis la ligne de la requête 1 dans le bloc APRÈS : USING INDEX": "A"})
wb.record("B10.18c", still_scan_18, mistakes={"relis les plans du bloc APRÈS : laquelle commence encore par SCAN ?": {1, 2}}, choices=[1, 2, 3],
          fractional="le numéro d'une requête : 1, 2 ou 3")
wb.record("B10.18d", two_columns_18, mistakes={"relis la ligne de la requête 2 : (customer_id=? AND event_at>?)": not two_columns_18})'''

# --------------------------------------------------------------------------------------------------- B10.19
TODO_19 = r'''# Ex B10.19: three interview classics
Q19A = ...  # a) customer_id, product_id, ordered_at, n of the (customer, product, time) groups seen more than once
Q19B = ...  # b) category, name, revenue, rank: the two best-selling products of each category (paid orders,
            #    duplicates removed, products without a category left out; ties: the smallest product_id)
Q19C = ...  # c) cohort ('2025-01'…'2025-12'), month_offset (0 to 5), retention'''

CHECK_19 = r'''# Ex B10.19: three numbers read in your results, then the tests
d19a = sqldata.result_of(conn, "B10.19", "Q19A", Q19A)
if d19a is not None and "n" in d19a.columns:
    wb.check("B10.19a", int((d19a["n"] - 1).sum()), computed=True)           # a) the rows to remove
d19b = sqldata.result_of(conn, "B10.19", "Q19B", Q19B)
v19b = sqldata.pick("B10.19", d19b, "revenue", {"category": "jeux", "rank": 2}, "Q19B")
if v19b is not None:
    wb.check("B10.19b", v19b, computed=True)                                 # b) the second product of « jeux »
d19c = sqldata.result_of(conn, "B10.19", "Q19C", Q19C)
v19c = sqldata.pick("B10.19", d19c, "retention", {"cohort": "2025-03", "month_offset": 2}, "Q19C")
if v19c is not None:
    wb.check("B10.19c", v19c, computed=True)                                 # c) cohort 2025-03, two months later
sqldata.query_tests("B10.19", {"Q19A": Q19A, "Q19B": Q19B, "Q19C": Q19C}, impl=IMPL)'''

PLOT_19 = r'''# Provided: the retention heatmap of your Q19C
if d19c is not None and {"cohort", "month_offset", "retention"} <= set(d19c.columns):
    grid_19 = d19c.pivot(index="cohort", columns="month_offset", values="retention")
    fig, ax = plt.subplots(figsize=(6.5, 4.2))
    im = ax.imshow(grid_19.to_numpy(dtype=float), cmap="Blues", vmin=0, vmax=1, aspect="auto")
    ax.set_xticks(range(grid_19.shape[1]), grid_19.columns); ax.set_yticks(range(grid_19.shape[0]), grid_19.index)
    for (i, j), v in np.ndenumerate(grid_19.to_numpy(dtype=float)):
        if not np.isnan(v):
            ax.text(j, i, f"{v:.0%}", ha="center", va="center", fontsize=7.5, color="white" if v > 0.55 else "black")
    ax.set_xlabel("mois après l'inscription"); ax.set_title("Rétention par cohorte (commandes payées)")
    fig.colorbar(im, ax=ax, shrink=0.8)
    plt.show()
else:
    print("⏳ la heatmap attend ta requête Q19C.")'''

RECORD_19 = r'''groups_19 = len(d19a)
rank_tie_19 = sql("""WITH per AS (SELECT p.category, p.product_id, SUM(o.quantity * o.unit_price) AS revenue
                     FROM orders o JOIN products p USING (product_id) WHERE o.status = 'paid' AND p.category = 'jeux'
                     GROUP BY p.product_id) SELECT revenue FROM per ORDER BY revenue DESC LIMIT 1 OFFSET 1""")["revenue"][0]
wb.record("B10.19a", int((d19a["n"] - 1).sum()), mistakes={"c'est le nombre de groupes ; une ligne de trop par répétition : somme des n − 1": groups_19},
          fractional="un nombre de lignes est un entier")
wb.record("B10.19b", v19b, decimals=4, mistakes={"les commandes en double comptent deux fois : retire-les (DISTINCT) avant de sommer": float(rank_tie_19)})
wb.record("B10.19c", v19c, decimals=4)'''

# --------------------------------------------------------------------------------------------------- B10.20 (🛠️)
GIVEN_20 = r'''# Provided: the project of this exercise, in a temporary folder. queries/active_customers.sql holds YOUR query, and
# tests/conftest.py two fixtures: `tiny_shop`, an empty shop (the four tables, no row), and `active_customers(conn,
# as_of)`, which runs the query of the file with :as_of and :start = as_of - 90 days and returns the list of ids.
import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path

CONFTEST_20 = r"""
import sqlite3
from pathlib import Path

import pytest
from wb import sqldata

QUERY = Path(__file__).resolve().parents[1] / "queries" / "active_customers.sql"


@pytest.fixture
def tiny_shop():
    conn = sqlite3.connect(":memory:")
    conn.executescript(sqldata.SHOP_SCHEMA)
    yield conn
    conn.close()


@pytest.fixture
def active_customers():
    sql = QUERY.read_text(encoding="utf-8")

    def run(conn, as_of):
        rows = conn.execute(sql, {"as_of": as_of, "start": sqldata.add_days(as_of, -90)}).fetchall()
        return [r[0] for r in rows]
    return run
"""
MUTANTS_20 = {
    "sans le filtre status = 'paid'": lambda q: q.replace("status = 'paid' AND ", "").replace("AND status = 'paid'", ""),
    "le jour même compté (date(ordered_at) <= :as_of)": lambda q: q.replace("ordered_at < :as_of", "date(ordered_at) <= :as_of"),
    "sans borne basse (toute l'histoire)": lambda q: q.replace("ordered_at >= :start AND ", "").replace("AND ordered_at >= :start", ""),
    "sans DISTINCT (un client par commande)": lambda q: q.replace("SELECT DISTINCT", "SELECT"),
}
REFERENCE_20 = """SELECT DISTINCT customer_id
FROM orders
WHERE status = 'paid' AND ordered_at >= :start AND ordered_at < :as_of
ORDER BY customer_id
"""


def run_tests_20(query, tests):
    """Write the project (the query, conftest.py, your tests) and run pytest on it: (passed, failed, output)."""
    with tempfile.TemporaryDirectory(prefix="wb_b10_20_") as tmp:
        root = Path(tmp)
        (root / "queries").mkdir()
        (root / "tests").mkdir()
        (root / "queries" / "active_customers.sql").write_text(query, encoding="utf-8")
        (root / "tests" / "conftest.py").write_text(CONFTEST_20, encoding="utf-8")
        (root / "tests" / "test_active_customers.py").write_text(tests, encoding="utf-8")
        env = {**os.environ, "PYTHONPATH": os.pathsep.join([str(Path(sqldata.__file__).resolve().parents[1]),
                                                            os.environ.get("PYTHONPATH", "")])}
        out = subprocess.run([sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", "--tb=line", "-rf",
                              "tests"], cwd=root, capture_output=True, text=True, timeout=120, env=env).stdout
    summary = out.strip().splitlines()[-1] if out.strip() else ""
    count = lambda word: int(next(iter(re.findall(rf"(\d+) {word}", summary)), 0))   # noqa: E731
    return count("passed"), count("failed") + count("error"), out'''

TODO_20 = r'''# Ex B10.20: the query of the file queries/active_customers.sql, and the tests of tests/test_active_customers.py
ACTIVE_SQL_20 = ...   # the ids of the customers with at least one PAID order in [:start, :as_of), once each, ascending

TESTS_20 = ...        # the text of the test file: at least four tests that use the fixtures tiny_shop and active_customers'''

CHECK_20 = r'''# Ex B10.20: your tests on your query, on the reference query, then on four faulty versions of it
if not filled(ACTIVE_SQL_20, TESTS_20) or not isinstance(ACTIVE_SQL_20, str) or not isinstance(TESTS_20, str):
    said("B10.20", "pending", "⏳ Ex B10.20 : écris ACTIVE_SQL_20 et TESTS_20 (deux textes).")
else:
    n_tests_20 = len(re.findall(r"^def test_", TESTS_20, re.M))
    verdict("B10.20", n_tests_20 >= 4, f"{n_tests_20} tests écrits.", f"{n_tests_20} test(s) : il en faut au moins 4.")
    passed_20, failed_20, out_20 = run_tests_20(ACTIVE_SQL_20, TESTS_20)
    verdict("B10.20", failed_20 == 0 and passed_20 > 0, f"tes tests passent sur ta requête ({passed_20}).",
            f"{failed_20} test(s) en échec sur ta requête :\n{out_20[-800:]}")
    passed_r20, failed_r20, out_r20 = run_tests_20(REFERENCE_20, TESTS_20)
    if "IntegrityError" in out_r20:
        why_r20 = ("un INSERT de tes tests est refusé par le schéma (colonnes NOT NULL : customer_id, product_id, "
                   "ordered_at, quantity, unit_price, status pour orders ; signup_date, channel pour customers)")
    else:
        why_r20 = "il exige plus que le contrat"
    verdict("B10.20", failed_r20 == 0 and passed_r20 > 0, "tes tests passent sur la requête de référence.",
            f"un test échoue sur la requête de référence : {why_r20}\n{out_r20[-600:]}")
    if not (failed_r20 == 0 and passed_r20 > 0):
        said("B10.20", "pending", "⏳ Ex B10.20 : les versions fautives attendent des tests qui passent sur la "
                                  "requête de référence.")
    else:
        caught_20 = 0
        for label_20, mutate_20 in MUTANTS_20.items():
            mutant_20 = mutate_20(REFERENCE_20)
            assert mutant_20 != REFERENCE_20, label_20
            _, failed_m20, _ = run_tests_20(mutant_20, TESTS_20)
            caught_20 += failed_m20 > 0
            print(f"   {'✅' if failed_m20 else '❌'} version fautive « {label_20} » : "
                  f"{'attrapée' if failed_m20 else 'aucun test ne la voit'}")
        verdict("B10.20", caught_20 == len(MUTANTS_20), f"tes tests attrapent les {caught_20} versions fautives.",
                f"tes tests attrapent {caught_20} versions fautives sur {len(MUTANTS_20)} : ajoute le cas qui manque.")'''

SOLUTION_20 = r'''ACTIVE_SQL_20 = """SELECT DISTINCT customer_id
FROM orders
WHERE status = 'paid' AND ordered_at >= :start AND ordered_at < :as_of
ORDER BY customer_id
"""

TESTS_20 = r"""
def add_customers(conn, *ids):
    conn.executemany("INSERT INTO customers VALUES (?, '2025-01-01', 'FR', 'web', NULL)", [(i,) for i in ids])
    conn.execute("INSERT INTO products VALUES (1, 'Carnet', 'papeterie', 5.0)")


def order(conn, customer, when, status="paid"):
    conn.execute("INSERT INTO orders (customer_id, product_id, ordered_at, quantity, unit_price, status) "
                 "VALUES (?, 1, ?, 1, 5.0, ?)", (customer, when, status))


def test_only_paid_orders_count(tiny_shop, active_customers):
    add_customers(tiny_shop, 1, 2)
    order(tiny_shop, 1, "2026-02-10 10:00:00")
    order(tiny_shop, 2, "2026-02-10 10:00:00", status="cancelled")
    got = active_customers(tiny_shop, "2026-03-01")
    assert got == [1], f"expected [1] (customer 2 only has a cancelled order), got {got}"


def test_the_day_of_as_of_is_the_future(tiny_shop, active_customers):
    add_customers(tiny_shop, 1)
    order(tiny_shop, 1, "2026-03-01 00:00:00")
    got = active_customers(tiny_shop, "2026-03-01")
    assert got == [], f"expected [] (an order at as_of 00:00 is in the future), got {got}"


def test_the_window_has_a_start(tiny_shop, active_customers):
    add_customers(tiny_shop, 1, 2)
    order(tiny_shop, 1, "2025-11-30 23:59:59")       # one second before the 90 days
    order(tiny_shop, 2, "2025-12-01 00:00:00")       # the first second of the window
    got = active_customers(tiny_shop, "2026-03-01")
    assert got == [2], f"expected [2] (the window starts on 2025-12-01), got {got}"


def test_each_customer_once_and_sorted(tiny_shop, active_customers):
    add_customers(tiny_shop, 3, 1)
    for when in ("2026-01-05 10:00:00", "2026-02-05 10:00:00"):
        order(tiny_shop, 3, when)
        order(tiny_shop, 1, when)
    got = active_customers(tiny_shop, "2026-03-01")
    assert got == [1, 3], f"expected [1, 3] (once each, ascending), got {got}"
"""'''

# --------------------------------------------------------------------------------------------------- B10.21 (🏆)
GIVEN_21 = r'''# Provided: the dates of the challenge (a time split: train on 2025, test on 2026) and its checks
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

TRAIN_DATES_21 = [f"2025-{m:02d}-01" for m in range(6, 13)]
TEST_DATES_21 = ["2026-02-01", "2026-03-01", "2026-04-01"]
TARGET_21 = 0.78
SQLTOOLS_COLUMNS_21 = ["tenure_days", "n_orders", "revenue", "days_since_last", "n_tickets"]'''

TODO_21 = r'''# Ex B10.21: your training table, your features, your model
FEATURES_21 = ...   # the list of the feature columns your model uses


def build_table_21(conn, dates):
    """One row per (as_of, customer active at as_of), for each date of `dates`: the columns "as_of", "customer_id",
    every column of FEATURES_21 (computed from the rows dated strictly before as_of) and "churned"
    (sqldata.churn_labels). Rows in the order of `dates`, then by customer_id."""
    raise NotImplementedError("build_table_21")


def fit_21(table):
    """A scikit-learn model fitted on table[FEATURES_21] and table["churned"] (it has predict_proba)."""
    raise NotImplementedError("fit_21")'''

CHECK_21 = r'''# Ex B10.21: the shape of the table, the labels, the features of sqltools, the future shuffled, then the test AUC
with checked("B10.21"):
    train_21 = build_table_21(conn, TRAIN_DATES_21)
    test_21 = build_table_21(conn, TEST_DATES_21)
    ok_21 = True
    for name_21, table_21, dates_21 in (("d'entraînement", train_21, TRAIN_DATES_21), ("de test", test_21, TEST_DATES_21)):
        need_21 = ["as_of", "customer_id", "churned"] + list(FEATURES_21)
        if not isinstance(table_21, pd.DataFrame) or [c for c in need_21 if c not in table_21.columns]:
            verdict("B10.21", False, "", f"la table {name_21} doit avoir les colonnes {need_21}")
            ok_21 = False
            break
        labels_21 = pd.concat([sqldata.churn_labels(conn, d).reset_index().assign(as_of=d) for d in dates_21])
        mine_21 = table_21[["as_of", "customer_id", "churned"]].reset_index(drop=True)
        want_21 = labels_21[["as_of", "customer_id", "churned"]].reset_index(drop=True)
        ok_21 &= same("B10.21", f"les lignes et les labels de la table {name_21} (sqldata.churn_labels)",
                      mine_21[["customer_id", "churned"]].to_numpy(dtype=float) if len(mine_21) == len(want_21)
                      else np.zeros(1), want_21[["customer_id", "churned"]].to_numpy(dtype=float))
    common_21 = [c for c in SQLTOOLS_COLUMNS_21 if c in FEATURES_21]
    if ok_21 and common_21:
        d21 = TEST_DATES_21[1]
        ref_21 = mylearn.sqltools.point_in_time_features(conn, d21).loc[
            test_21.loc[test_21["as_of"] == d21, "customer_id"], common_21]
        ok_21 &= same("B10.21", f"les features de sqltools au {d21} ({', '.join(common_21)})",
                      test_21.loc[test_21["as_of"] == d21, common_21].to_numpy(dtype=float),
                      ref_21.to_numpy(dtype=float), rtol=1e-9, atol=1e-9)
    if ok_21:
        for d21 in (TRAIN_DATES_21[-1], TEST_DATES_21[0]):
            moved_21 = build_table_21(sqldata.shuffle_future(conn, d21), [d21])
            here_21 = build_table_21(conn, [d21])
            leak_21 = [c for c in FEATURES_21 if not np.allclose(moved_21[c].to_numpy(dtype=float),
                                                                here_21[c].to_numpy(dtype=float), equal_nan=True)]
            verdict("B10.21", not leak_21, f"au {d21}, l'avenir mélangé ne bouge aucune feature.",
                    f"au {d21}, l'avenir mélangé change {leak_21} : ces features lisent après la date")
            ok_21 = ok_21 and not leak_21
    if ok_21:
        model_21 = fit_21(train_21.copy())
        auc_train_21 = roc_auc_score(train_21["churned"], model_21.predict_proba(train_21[FEATURES_21])[:, 1])
        auc_test_21 = roc_auc_score(test_21["churned"], model_21.predict_proba(test_21[FEATURES_21])[:, 1])
        challenge_report("B10.21", "AUC de test (février à avril 2026)", auc_test_21, TARGET_21, digits=3,
                         hints=[(lambda: auc_train_21 - auc_test_21 < 0.05,
                                 f"entraînement / test : {fr(auc_train_21, 3)} / {fr(auc_test_21, 3)} : peu d'écart, le "
                                 "modèle manque d'information, pas de capacité : ajoute des features datées"),
                                (lambda: len(FEATURES_21) <= 5, "cinq features ne suffisent pas : ajoute des features "
                                 "datées (visites et paniers sur 30 jours, commandes sur 30 jours, nombre de commandes "
                                 "depuis toujours avant la date…)"),
                                "chaque feature se calcule avec « < as_of » : le contrôle de l'avenir mélangé le vérifie"],
                         see="B10.16, B10.17")'''

SOLUTION_21 = r'''FEATURES_21 = ["tenure_days", "n_orders", "revenue", "days_since_last", "n_tickets",
               "n_visits_30", "n_visits_prev", "n_carts_30", "n_orders_30", "n_orders_ever"]

EXTRA_SQL_21 = """
SELECT c.customer_id,
  (SELECT COUNT(*) FROM events e WHERE e.customer_id = c.customer_id AND e.event_type = 'visite'
      AND e.event_at >= :s30 AND e.event_at < :as_of) AS n_visits_30,
  (SELECT COUNT(*) FROM events e WHERE e.customer_id = c.customer_id AND e.event_type = 'visite'
      AND e.event_at >= :s90 AND e.event_at < :s30) AS n_visits_prev,
  (SELECT COUNT(*) FROM events e WHERE e.customer_id = c.customer_id AND e.event_type = 'panier'
      AND e.event_at >= :s30 AND e.event_at < :as_of) AS n_carts_30,
  (SELECT COUNT(*) FROM orders o WHERE o.customer_id = c.customer_id AND o.status = 'paid'
      AND o.ordered_at >= :s30 AND o.ordered_at < :as_of) AS n_orders_30,
  (SELECT COUNT(*) FROM orders o WHERE o.customer_id = c.customer_id AND o.status = 'paid'
      AND o.ordered_at < :as_of) AS n_orders_ever
FROM customers AS c
WHERE c.signup_date < :as_of
"""


def build_table_21(conn, dates):
    parts = []
    for d in dates:
        labels = sqldata.churn_labels(conn, d)
        base = mylearn.sqltools.point_in_time_features(conn, d)
        params = {"as_of": d, "s30": sqldata.add_days(d, -30), "s90": sqldata.add_days(d, -90)}
        extra = pd.read_sql_query(EXTRA_SQL_21, conn, params=params, index_col="customer_id")
        table = labels.join(base, how="left").join(extra, how="left")
        parts.append(table.reset_index().assign(as_of=d))
    return pd.concat(parts, ignore_index=True)


def fit_21(table):
    model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000))
    return model.fit(table[FEATURES_21], table["churned"])'''
