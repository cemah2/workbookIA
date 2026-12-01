#!/usr/bin/env python
"""Build the two notebooks of bonus chapter B10 from a single source (used by Claude).

    python tools/chapters/build_chB10.py
    python tools/run_all_notebooks.py chapitres/b10_sql/05_solutions.ipynb --inplace
    python tools/build_answers.py chapitres/b10_sql/05_solutions.ipynb
    python tools/run_all_notebooks.py chapitres/b10_sql/03_notebook.ipynb

Part 0 checks the short answers of the quizzes Q1 to Q5, of the recalls R1 to R3 and of the ✏️ paper exercises B10.1
to B10.4 (02_exercices.md). The answers are written by hand in the context cell of the solutions notebook, then
checked by running the same SQL on the same small tables in sqlite3 (and pandas for the recall on pandas): part 0
needs nothing but the standard library, pandas and scikit-learn. The estimate 🧮 B10.5, the reflection (🗣️ B10.6,
⚖️ B10.7) and the interview are corrected with 05_solutions.md. The notebook itself (B10.8 to B10.21) has four parts:
reading one table (A), combining tables (B), from SQL to a training table without leakage (C), hygiene and interview
classics (D); chB10_parts.py and chB10_code.py hold the cells.
"""

from __future__ import annotations

import dataclasses
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from chapter_kit import (Paper, badge, check_unique_keys, code, fold_checks, md, paper_cells, part_cells,  # noqa: E402
                         setup_cell, write_notebook)

CHAPTER = "B10"
FOLDER = "chapitres/b10_sql"

# ---------------------------------------------------------------------------
# Part 0: short answers of the quizzes, the recalls and the paper exercises (02_exercices.md)
# ---------------------------------------------------------------------------
PAPER_CONTEXT = r'''# The short answers, written from the statements of 02_exercices.md (checked against sqlite3 in the next cell)
import datetime as dt

# quiz Q3: a table t(x) with the values 3, NULL, 5, NULL, 2
T_Q3 = [3, None, 5, None, 2]
Q3A = len(T_Q3)                                         # COUNT(*)
Q3B = sum(v is not None for v in T_Q3)                  # COUNT(x)
Q3C = sum(v for v in T_Q3 if v is not None) / Q3B       # AVG(x)
Q3D = sum(v is not None and v != 3 for v in T_Q3)       # WHERE x <> 3
Q3F = sum(v or 0 for v in T_Q3) / len(T_Q3)             # AVG(COALESCE(x, 0))

# recall R3: merge of 3 rows of key 1 with 2 rows of key 1; count() of [3, NaN, 5]
R3C, R3D = 3 * 2, 2

# ✏️ B10.1: the table ventes (id, magasin, produit, quantite, prix), quantite NULL for id 4
VENTES = [(1, "Lyon", "carnet", 2, 6.0), (2, "Lyon", "stylo", 1, 24.0), (3, "Paris", "carnet", 5, 6.0),
          (4, "Paris", "jeu", None, 17.0), (5, "Lille", "stylo", 2, 24.0), (6, "Paris", "stylo", 1, 24.0),
          (7, "Lyon", "jeu", 3, 17.0), (8, "Lille", "carnet", 1, 6.0), (9, "Paris", "carnet", 2, 6.0),
          (10, "Lille", "jeu", 1, 17.0)]
B101A = sum(prix > 10 for *_, prix in VENTES)
B101B = sum(q * p for _, m, _, q, p in VENTES if m == "Paris" and q is not None)
B101C = sum(q for _, m, _, q, _ in VENTES if m == "Paris" and q is not None)
B101D = sum(sum(q for _, mm, _, q, _ in VENTES if mm == m and q is not None) >= 6 for m in ("Lille", "Lyon", "Paris"))
JEU_Q = [q for _, _, prod, q, _ in VENTES if prod == "jeu" and q is not None]
B101E = sum(JEU_Q) / len(JEU_Q)
B101E_WRONG = sum(JEU_Q) / sum(prod == "jeu" for _, _, prod, _, _ in VENTES)    # NULL counted as a row

# ✏️ B10.2: clients 1 to 6; commandes of clients 1, 1, 1, 2, 4, 4, NULL, 7; tickets of clients 1, 1, 3, 4, 4
CLIENTS = [1, 2, 3, 4, 5, 6]
COMMANDES = [1, 1, 1, 2, 4, 4, None, 7]
TICKETS = [1, 1, 3, 4, 4]
n_cmd = {c: COMMANDES.count(c) for c in CLIENTS}
n_tk = {c: TICKETS.count(c) for c in CLIENTS}
B102A = sum(n_cmd.values())                                      # INNER JOIN clients-commandes
B102B = sum(max(n, 1) for n in n_cmd.values())                   # LEFT JOIN
B102C = sum(n == 0 for n in n_cmd.values())                      # anti-join
B102D = len(COMMANDES)                                           # commandes LEFT JOIN clients
B102E = sum(n_cmd[c] * n_tk[c] for c in CLIENTS)                 # clients JOIN commandes JOIN tickets
B102F = n_cmd[4] * n_tk[4]                                       # the COUNT(*) of client 4 in e)
B102G = sum(n_tk.values())                                       # LEFT JOIN tickets, then WHERE t.client_id IS NOT NULL

# ✏️ B10.3: purchases of A and B
ACHATS = [("A", "2026-01-03", 20), ("A", "2026-01-10", 35), ("A", "2026-01-12", 15), ("A", "2026-02-01", 46),
          ("B", "2026-01-05", 10), ("B", "2026-01-20", 30), ("B", "2026-01-21", 50)]
B103A = 50                                                       # the latest purchase of B
B103B = (dt.date(2026, 1, 12) - dt.date(2026, 1, 10)).days       # LAG on A's 2026-01-12
B103D = (35 + 15 + 46) / 3                                       # 3-row mean on A's 2026-02-01
B103E = (20 + 35) / 2                                            # on A's 2026-01-10 (two rows only)
B103F = (20 + 10) / 2                                            # no PARTITION BY: B's 2026-01-05 follows A's 01-03
B103G = 20 + 35 + 15                                             # running sum of A up to 2026-01-12

# ✏️ B10.4: customer 7, as_of = 2026-03-01, window of 90 days
AS_OF_4 = dt.date(2026, 3, 1)
START_4 = AS_OF_4 - dt.timedelta(days=90)
PAID_4 = [("2025-12-05 14:00:00", 30.0), ("2026-01-15 09:30:00", 12.0), ("2026-02-20 18:45:00", 25.0),
          ("2026-03-01 08:10:00", 40.0), ("2026-04-10 11:00:00", 18.0)]
TICKETS_4 = ["2026-02-27 10:00:00", "2026-03-15 16:20:00"]
in_window_4 = [(t, a) for t, a in PAID_4 if START_4.isoformat() <= t < AS_OF_4.isoformat()]
B104A = (AS_OF_4 - dt.date(2025, 11, 20)).days
B104B = len(in_window_4)
B104C = sum(a for _, a in in_window_4)
B104D = (AS_OF_4 - dt.date.fromisoformat(max(t for t, _ in PAID_4 if t < AS_OF_4.isoformat())[:10])).days
B104E = sum(START_4.isoformat() <= t < AS_OF_4.isoformat() for t in TICKETS_4)
B104F = not any(AS_OF_4.isoformat() <= t < (AS_OF_4 + dt.timedelta(days=60)).isoformat() for t, _ in PAID_4)
B104G = len(PAID_4)                                               # the leaky join: every paid order
B104H = (AS_OF_4 - dt.date.fromisoformat(max(t for t, _ in PAID_4)[:10])).days
'''

LIBRARY_CHECKS = r'''
# The same answers from sqlite3 (the real SQL on the same small tables) and pandas
import sqlite3

import pandas as pd

db = sqlite3.connect(":memory:")
one = lambda q, p=(): db.execute(q, p).fetchone()[0]   # noqa: E731

# quiz Q1: a foreign key is enforced only with PRAGMA foreign_keys = ON
db.executescript("PRAGMA foreign_keys = ON; CREATE TABLE products (product_id INTEGER PRIMARY KEY);"
                 "CREATE TABLE orders (order_id INTEGER PRIMARY KEY, product_id INTEGER REFERENCES products);"
                 "INSERT INTO products VALUES (1);")
try:
    db.execute("INSERT INTO orders VALUES (1, 99)")
except sqlite3.IntegrityError:
    pass
else:
    raise AssertionError("the foreign key let an unknown product in")
try:
    db.execute("INSERT INTO products VALUES (1)")
except sqlite3.IntegrityError:
    pass
else:
    raise AssertionError("two rows got the same primary key")

# quiz Q2: an aggregate in WHERE is refused; an alias is known in ORDER BY
db.executescript("CREATE TABLE p (species TEXT, mass INTEGER); INSERT INTO p VALUES ('A', 3000), ('A', 5000), ('B', 4500);")
try:
    db.execute("SELECT species FROM p WHERE AVG(mass) > 4000 GROUP BY species").fetchall()
except sqlite3.OperationalError as err:
    assert "misuse of aggregate" in str(err)
else:
    raise AssertionError("an aggregate in WHERE was accepted")
assert db.execute("SELECT species, AVG(mass) AS m FROM p GROUP BY species ORDER BY m DESC").fetchall()[0][0] == "B"

# quiz Q3
db.executescript("CREATE TABLE t (x INTEGER); INSERT INTO t VALUES (3), (NULL), (5), (NULL), (2);")
assert (one("SELECT COUNT(*) FROM t"), one("SELECT COUNT(x) FROM t"), one("SELECT COUNT(*) FROM t WHERE x <> 3")) == (Q3A, Q3B, Q3D)
assert abs(one("SELECT AVG(x) FROM t") - Q3C) < 1e-12 and one("SELECT AVG(COALESCE(x, 0)) FROM t") == Q3F
assert one("SELECT NULL = NULL") is None and one("SELECT COUNT(*) FROM t WHERE x = NULL") == 0

# quiz Q5: ISO texts compare as dates; a function on the column prevents the index
assert one("SELECT '2026-03-01 00:00:00' < '2026-03-01'") == 0
db.executescript("CREATE TABLE o (customer_id INTEGER, ordered_at TEXT); CREATE INDEX io ON o (customer_id);"
                 "CREATE INDEX it ON o (ordered_at);")
plan = lambda q: " ".join(r[3] for r in db.execute("EXPLAIN QUERY PLAN " + q))   # noqa: E731
assert plan("SELECT * FROM o WHERE customer_id = 42").startswith("SEARCH")
assert plan("SELECT * FROM o WHERE substr(ordered_at, 1, 7) = '2026-03'").startswith("SCAN")

# recall R3: pandas merge multiplies the rows; count() leaves NaN out; groupby drops the NaN group by default
a = pd.DataFrame({"k": [1, 1, 1], "u": range(3)})
b = pd.DataFrame({"k": [1, 1], "v": range(2)})
assert len(a.merge(b, on="k")) == R3C and pd.Series([3, None, 5]).count() == R3D
assert len(pd.DataFrame({"s": ["m", None, "f"], "x": [1, 2, 3]}).groupby("s")) == 2

# ✏️ B10.1
db.execute("CREATE TABLE ventes (id INTEGER PRIMARY KEY, magasin TEXT, produit TEXT, quantite INTEGER, prix REAL)")
db.executemany("INSERT INTO ventes VALUES (?, ?, ?, ?, ?)", VENTES)
assert one("SELECT COUNT(*) FROM ventes WHERE prix > 10") == B101A
assert one("SELECT SUM(quantite * prix) FROM ventes WHERE magasin = 'Paris'") == B101B
assert db.execute("SELECT SUM(quantite) FROM ventes GROUP BY magasin ORDER BY magasin").fetchall()[2][0] == B101C
assert len(db.execute("SELECT magasin FROM ventes GROUP BY magasin HAVING SUM(quantite) >= 6").fetchall()) == B101D
assert one("SELECT AVG(quantite) FROM ventes WHERE produit = 'jeu'") == B101E
assert db.execute("SELECT magasin FROM ventes WHERE quantite >= 2 GROUP BY magasin HAVING COUNT(*) >= 2 "
                  "ORDER BY magasin").fetchall()[0][0] == "Lyon"

# ✏️ B10.2
db.executescript("CREATE TABLE clients (id INTEGER); CREATE TABLE commandes (client_id INTEGER);"
                 "CREATE TABLE tickets (client_id INTEGER);")
db.executemany("INSERT INTO clients VALUES (?)", [(c,) for c in CLIENTS])
db.executemany("INSERT INTO commandes VALUES (?)", [(c,) for c in COMMANDES])
db.executemany("INSERT INTO tickets VALUES (?)", [(c,) for c in TICKETS])
assert one("SELECT COUNT(*) FROM clients c JOIN commandes o ON o.client_id = c.id") == B102A
assert one("SELECT COUNT(*) FROM clients c LEFT JOIN commandes o ON o.client_id = c.id") == B102B
assert one("SELECT COUNT(*) FROM clients c LEFT JOIN commandes o ON o.client_id = c.id WHERE o.client_id IS NULL") == B102C
assert one("SELECT COUNT(*) FROM commandes o LEFT JOIN clients c ON c.id = o.client_id") == B102D
assert one("SELECT COUNT(*) FROM clients c JOIN commandes o ON o.client_id = c.id JOIN tickets t ON t.client_id = c.id") == B102E
assert dict(db.execute("SELECT c.id, COUNT(*) FROM clients c JOIN commandes o ON o.client_id = c.id "
                       "JOIN tickets t ON t.client_id = c.id GROUP BY c.id").fetchall())[4] == B102F
assert one("SELECT COUNT(*) FROM clients c LEFT JOIN tickets t ON t.client_id = c.id WHERE t.client_id IS NOT NULL") == B102G

# ✏️ B10.3
db.execute("CREATE TABLE achats (client TEXT, jour TEXT, montant REAL)")
db.executemany("INSERT INTO achats VALUES (?, ?, ?)", ACHATS)
w = pd.read_sql_query("""SELECT client, jour, montant,
    ROW_NUMBER() OVER (PARTITION BY client ORDER BY jour DESC) AS rn,
    julianday(jour) - julianday(LAG(jour) OVER (PARTITION BY client ORDER BY jour)) AS gap,
    AVG(montant) OVER (PARTITION BY client ORDER BY jour ROWS BETWEEN 2 PRECEDING AND CURRENT ROW) AS m3,
    AVG(montant) OVER (ORDER BY jour ROWS BETWEEN 2 PRECEDING AND CURRENT ROW) AS m3_all,
    SUM(montant) OVER (PARTITION BY client ORDER BY jour) AS running
    FROM achats""", db).set_index(["client", "jour"])
assert w.loc[("B", "2026-01-21"), "rn"] == 1 and w.loc[("B", "2026-01-21"), "montant"] == B103A
assert w.loc[("A", "2026-01-12"), "gap"] == B103B and pd.isna(w.loc[("B", "2026-01-05"), "gap"])
assert w.loc[("A", "2026-02-01"), "m3"] == B103D and w.loc[("A", "2026-01-10"), "m3"] == B103E
assert w.loc[("B", "2026-01-05"), "m3_all"] == B103F and w.loc[("A", "2026-01-12"), "running"] == B103G

# ✏️ B10.4: the same customer in the shop's schema, and the reference point_in_time_features
from wb import sqldata
ref_sqltools = mylearn.sqltools                     # the solutions notebook loads the reference library

shop = sqlite3.connect(":memory:")
shop.executescript(sqldata.SHOP_SCHEMA)
shop.execute("INSERT INTO customers VALUES (7, '2025-11-20', 'FR', 'web', 1991)")
shop.execute("INSERT INTO products VALUES (1, 'Carnet', 'papeterie', 1.0)")
shop.executemany("INSERT INTO orders (customer_id, product_id, ordered_at, quantity, unit_price, status) "
                 "VALUES (7, 1, ?, 1, ?, 'paid')", PAID_4)
shop.execute("INSERT INTO orders (customer_id, product_id, ordered_at, quantity, unit_price, status) "
             "VALUES (7, 1, '2026-02-25 12:00:00', 1, 50.0, 'cancelled')")
shop.executemany("INSERT INTO events (customer_id, event_at, event_type) VALUES (7, ?, 'ticket')", [(t,) for t in TICKETS_4])
f = ref_sqltools.point_in_time_features(shop, "2026-03-01").loc[7]
assert (f["tenure_days"], f["n_orders"], f["revenue"], f["days_since_last"], f["n_tickets"]) == (B104A, B104B, B104C, B104D, B104E)
assert bool(sqldata.churn_labels(shop, "2026-03-01").loc[7, "churned"]) == B104F
print("✅ the paper answers agree with sqlite3, pandas and the reference sqltools")
'''

exec(PAPER_CONTEXT)  # the builder computes a few mistakes with the same constants

TF = "True or False"
LETTER = 'the letter of your choice, e.g. "E"'
WHOLE = "a whole number"
DEC1 = "a number, 1 decimal"
DEC2 = "a number, 2 decimals"


def letters(answer: str, hints: dict) -> str:
    """Mistakes for a multiple-choice question: one message for each other letter; letters that share a message share
    one entry (a set of wrong values), so that no key of the dict repeats."""
    grouped: dict[str, list] = {}
    for letter, message in hints.items():
        if letter != answer:
            grouped.setdefault(message, []).append(letter)
    value = lambda ls: f'"{ls[0]}"' if len(ls) == 1 else "{" + ", ".join(f'"{x}"' for x in ls) + "}"  # noqa: E731
    return "mistakes={" + ", ".join(f'"{message}": {value(ls)}' for message, ls in grouped.items()) + "}"


PAPER = [
    Paper("B10.Q1", "Tables, clés primaires et clés étrangères : lire un schéma", [
        ("a", WHOLE, "3", r'''mistakes={"une clé étrangère est une colonne qui pointe vers la clé primaire d'une autre table : compte les flèches du schéma (§210.1)": 4,
          "relis le schéma (§210.1) : orders pointe vers deux tables, et events vers une": 2}, fractional="un nombre de clés est un entier"'''),
        ("b", TF, "True", r'''mistakes={"relis « Clés primaires et clés étrangères » (§210.1) : la clé étrangère d'une commande doit-elle être unique ?": False}'''),
        ("c", TF, "False", r'''mistakes={"relis « Clés primaires et clés étrangères » (§210.1) : que garantit une clé primaire ?": True}'''),
        ("d", LETTER, '"A"', letters("A", {"B": "relis la fin de §210.1 : que fait SQLite d'une clé étrangère qui ne pointe sur rien, quand on lui demande de les vérifier ?",
                                           "C": "une base ne crée jamais une ligne d'elle-même : relis la fin de §210.1"})),
        ("e", LETTER, '"B"', letters("B", {"A": "un client peut-il avoir plusieurs commandes ? Relis le schéma (§210.1)",
                                           "C": "une commande appartient-elle à plusieurs clients ? Relis le schéma (§210.1)"})),
        ("f", LETTER, '"B"', letters("B", {"A": "une cellule qui contient une liste ne se joint ni ne se filtre : relis « Une table, des lignes, des colonnes » (§210.1)",
                                           "C": "copier les produits multiplierait les prix à tenir à jour : relis « Clés primaires et clés étrangères » (§210.1)"})),
    ]),
    Paper("B10.Q2", "L'ordre dans lequel une requête s'exécute vraiment", [
        ("a", LETTER, '"B"', letters("B", {"A": "SELECT s'écrit en premier, mais s'évalue tard : relis « L'ordre logique » (§210.2)",
                                           "C": "WHERE filtre des lignes : il lui faut d'abord une table. Relis « L'ordre logique » (§210.2)"})),
        ("b", LETTER, '"B"', letters("B", {"A": "un agrégat se calcule sur un groupe : existe-t-il déjà au moment du WHERE ? Relis « L'ordre logique » (§210.2)",
                                           "C": "relis « L'ordre logique » (§210.2) : WHERE voit-il des manchots, ou des moyennes ?"})),
        ("c", TF, "True", r'''mistakes={"relis « Grouper et filtrer les groupes » (§210.2) : lequel voit des lignes, lequel des groupes ?": False}'''),
        ("d", TF, "False", r'''mistakes={"relis « L'ordre logique » (§210.2) : WHERE a-t-il déjà retiré les mâles quand HAVING compte ?": True}'''),
        ("e", TF, "True", r'''mistakes={"relis « L'ordre logique » (§210.2) : ORDER BY vient-il avant ou après SELECT ?": False}'''),
        ("f", LETTER, '"C"', letters("C", {"A": "relis « Trier et limiter » (§210.2) : une table relationnelle a-t-elle un ordre ?",
                                           "B": "relis « Trier et limiter » (§210.2) : qu'est-ce qui garantit un ordre, en SQL ?"})),
    ]),
    Paper("B10.Q3", "NULL : COUNT, comparaisons et logique à trois valeurs", [
        ("a", WHOLE, "Q3A", r'''mistakes={"COUNT(*) compte les lignes, quelles que soient leurs valeurs : relis « Les NULL » (§210.2)": Q3B}, fractional="un COUNT est un entier"'''),
        ("b", WHOLE, "Q3B", r'''mistakes={"COUNT(x) ne compte que les valeurs présentes : relis « Les NULL » (§210.2)": Q3A}, fractional="un COUNT est un entier"'''),
        ("c", DEC2, "Q3C", r'''decimals=2, mistakes={"AVG ignore les NULL : divise par le nombre de valeurs présentes": Q3F}'''),
        ("d", WHOLE, "Q3D", r'''mistakes={"que vaut NULL <> 3 ? WHERE ne garde que ce qui est vrai : relis « Les NULL » (§210.2)": 4}, fractional="un COUNT est un entier"'''),
        ("e", LETTER, '"C"', letters("C", {"A": "relis « Les NULL » (§210.2) : comparer deux inconnus donne-t-il vrai ?",
                                           "B": "relis « Les NULL » (§210.2) : comparer deux inconnus donne-t-il faux, ou inconnu ?"})),
        ("f", DEC1, "Q3F", r'''decimals=1, mistakes={"COALESCE remplace d'abord les NULL par 0 : AVG voit alors cinq valeurs": Q3C}'''),
        ("g", TF, "True", r'''mistakes={"relis « Les NULL » (§210.2) : que rend x = NULL, et que garde WHERE ?": False}'''),
    ]),
    Paper("B10.Q4", "Jointures, sous-requêtes et fenêtres : laquelle pour quelle question ?", [
        ("a", LETTER, '"B"', letters("B", {"A": "une jointure interne garde-t-elle les clients sans commande ? Relis §210.3",
                                           "C": "on veut tous les clients, pas seulement ceux sans commande : relis §210.3",
                                           "D": "un comptage par client réduit les lignes : une fenêtre n'est pas nécessaire. Relis §210.3",
                                           "E": "un GROUP BY sur la seule table des commandes oublie les clients sans commande"})),
        ("b", LETTER, '"C"', letters("C", {"A": "une jointure interne garde ceux qui ont un ticket : relis « L'anti-jointure » (§210.3)",
                                           "B": "une jointure à gauche garde tout le monde : quelle condition retire ceux qui ont un ticket ?",
                                           "D": "il n'y a ni ordre ni voisin dans cette question : relis §210.3",
                                           "E": "un GROUP BY regroupe des lignes qui existent : relis « L'anti-jointure » (§210.3)"})),
        ("c", LETTER, '"A"', letters("A", {"B": "chaque commande a un produit : la jointure à gauche n'ajoute rien ici. Relis §210.3",
                                           "C": "on veut les commandes AVEC leur produit : relis §210.3",
                                           "D": "le nom du produit vient d'une autre table : relis §210.3",
                                           "E": "le nom du produit vient d'une autre table : relis §210.3"})),
        ("d", LETTER, '"D"', letters("D", {"A": "la commande précédente est une ligne voisine de la même table : relis §210.4",
                                           "B": "la commande précédente est une ligne voisine de la même table : relis §210.4",
                                           "C": "la commande précédente est une ligne voisine de la même table : relis §210.4",
                                           "E": "un GROUP BY garde-t-il chaque commande ? Relis « Une fenêtre garde les lignes » (§210.4)"})),
        ("e", LETTER, '"E"', letters("E", {"A": "tout est dans la table des commandes : relis §210.2",
                                           "B": "tout est dans la table des commandes : relis §210.2",
                                           "C": "on ne cherche pas ce qui manque : relis §210.2",
                                           "D": "on veut une ligne par mois, pas une par commande : relis « Une fenêtre garde les lignes » (§210.4)"})),
        ("f", TF, "True", r'''mistakes={"relis « Une fenêtre garde les lignes » (§210.4)": False}'''),
        ("g", LETTER, '"B"', letters("B", {"A": "relis « Sous-requêtes et CTE » (§210.3) : que reste-t-il d'une CTE après la requête ?",
                                           "C": "relis « Sous-requêtes et CTE » (§210.3) : qu'est-ce qui change, pour la base, entre les deux écritures ?"})),
    ]),
    Paper("B10.Q5", "Point-in-time, index et EXPLAIN : vrai ou faux", [
        ("a", TF, "False", r'''mistakes={"relis « Des paramètres, jamais des f-strings » (§210.5) : qui reçoit la valeur, et sous quelle forme ?": True}'''),
        ("b", LETTER, '"B"', letters("B", {"A": "relis « La jointure qui regarde l'avenir » (§210.6) : les commandes d'après le 1er mars sont-elles connues le 1er mars ?",
                                           "C": "découper par client ne retire pas les commandes futures de chaque client : relis §210.6"})),
        ("c", TF, "True", r'''mistakes={"compare les deux chaînes caractère par caractère : laquelle est la plus longue, à préfixe égal ? Relis « Les dates sont du texte » (§210.6)": False}'''),
        ("d", LETTER, '"B"', letters("B", {"A": "relis « Index et EXPLAIN » (§210.7) : lequel des deux mots veut dire « toute la table » ?",
                                           "C": "relis « Index et EXPLAIN » (§210.7) : à quoi sert un index sur la colonne filtrée ?"})),
        ("e", TF, "False", r'''mistakes={"relis « Index et EXPLAIN » (§210.7) : l'index range ordered_at ; range-t-il substr(ordered_at, 1, 7) ?": True}'''),
        ("f", TF, "True", r'''mistakes={"relis « Index et EXPLAIN » (§210.7) : que doit faire la base à chaque INSERT, pour chaque index ?": False}'''),
    ]),
    Paper("B10.R1", "La fuite par le temps et le découpage chronologique", [
        ("a", LETTER, '"B"', letters("B", {"A": "relis la fuite par le temps du ch. 29 : de quels jours un jour de test est-il entouré ?",
                                           "C": "relis la fuite par le temps du ch. 29 : le modèle s'appuie-t-il sur des voisins proches ou lointains ?"})),
        ("b", TF, "True", r'''mistakes={"relis la règle du ch. 29 pour les données datées": False}'''),
        ("c", LETTER, '"C"', letters("C", {"A": "KFold(shuffle=True) mélange les dates : relis le ch. 29",
                                           "B": "StratifiedKFold garde les proportions des classes, pas l'ordre du temps : relis le ch. 29"})),
        ("d", TF, "True", r'''mistakes={"ce qui fuit, c'est une information postérieure à la date de chaque ligne : relis §210.6": False}'''),
    ]),
    Paper("B10.R2", "La fuite par le prétraitement : ce qui s'apprend sur l'entraînement seul", [
        ("a", LETTER, '"B"', letters("B", {"A": "relis la fuite par le prétraitement du ch. 12 : quelles lignes ont servi à calculer la moyenne ?"})),
        ("b", TF, "True", r'''mistakes={"relis le Pipeline du ch. 12 et du ch. 15 : que fait cross_val_score de chaque étape, à chaque fold ?": False}'''),
        ("c", LETTER, '"A"', letters("A", {"B": "relis le ch. 12 : la médiane du test fait-elle partie de ce qu'on sait en entraînant ?",
                                           "C": "relis le ch. 12 : on apprend sur quelles lignes, on applique sur quelles lignes ?"})),
    ]),
    Paper("B10.R3", "pandas : groupby, merge et valeurs manquantes", [
        ("a", TF, "True", r'''mistakes={"relis les agrégats de pandas (0A) : que fait mean() d'un NaN ?": False}'''),
        ("b", LETTER, '"B"', letters("B", {"A": "how='left' garde toutes les lignes de gauche : relis §210.5",
                                           "C": "merge garde des lignes qui se correspondent ; l'anti-jointure garde celles qui n'en ont pas"})),
        ("c", WHOLE, "R3C", r'''mistakes={"chaque ligne de gauche rencontre chaque ligne de droite de même clé : multiplie": 5,
          "chaque ligne de gauche rencontre chaque ligne de droite de même clé : multiplie, n'en garde pas une seule par clé": 3},
          fractional="un nombre de lignes est un entier"'''),
        ("d", WHOLE, "R3D", r'''mistakes={"count() compte les valeurs présentes, pas les lignes": 3}, fractional="un compte est un entier"'''),
        ("e", TF, "False", r'''mistakes={"essaie-le : df.groupby(\"sex\").size() montre-t-il un groupe NaN ? (dropna=True par défaut)": True}'''),
    ]),
    Paper("B10.1", "Exécuter une requête à la main : WHERE, GROUP BY et HAVING sur dix lignes", [
        ("a", WHOLE, "B101A", r'''mistakes={"relis la condition : strictement plus de 10 €": 4, "compte les lignes à 17 € et à 24 €": 3},
          fractional="un COUNT est un entier"'''),
        ("b", DEC1, "B101B", r'''decimals=1, mistakes={"la ligne 4 a une quantité NULL : NULL × 17 vaut NULL, que SUM ignore": B101B + 17.0,
          "relis la condition : les ventes de Paris seulement": float(sum((q or 0) * p for _, _, _, q, p in VENTES))}'''),
        ("c", WHOLE, "B101C", r'''mistakes={"SUM ignore la quantité NULL : elle ne compte pas pour 1": B101C + 1,
          "relis la question : la SOMME des quantités, pas le nombre de lignes": 4}, fractional="une somme de quantités entières est un entier"'''),
        ("d", WHOLE, "B101D", r'''mistakes={"relis le seuil : au moins 6 (>=)": 1, "HAVING garde les groupes dont la somme atteint 6 : calcule les trois sommes": 3},
          fractional="un nombre de lignes est un entier"'''),
        ("e", DEC1, "B101E", r'''decimals=1, mistakes={"AVG ignore la quantité NULL : divise par le nombre de quantités présentes": B101E_WRONG}'''),
        ("f", LETTER, '"B"', letters("B", {"A": "WHERE garde d'abord les quantités d'au moins 2 : combien en reste-t-il à Lille ?",
                                           "C": "Paris est aussi dans le résultat : lequel des deux vient en premier par ordre alphabétique ?"})),
    ]),
    Paper("B10.2", "Combien de lignes ? INNER, LEFT et anti-jointure avec des clés répétées et des NULL", [
        ("a", WHOLE, "B102A", r'''mistakes={"la commande au client NULL et celle du client 7 ne trouvent aucun client : elles disparaissent": len(COMMANDES),
          "une jointure garde une ligne par COUPLE (client, commande), pas une par client": 3}, fractional="un nombre de lignes est un entier"'''),
        ("b", WHOLE, "B102B", r'''mistakes={"un client sans commande garde UNE ligne, complétée par des NULL": B102A,
          "relis la question : les clients 5 et 6 non plus n'ont pas de commande": B102A + 1}, fractional="un nombre de lignes est un entier"'''),
        ("c", WHOLE, "B102C", r'''mistakes={"relis la liste des clients : 1 à 6": 2}, fractional="un nombre de lignes est un entier"'''),
        ("d", WHOLE, "B102D", r'''mistakes={"une jointure à gauche garde toutes les lignes de gauche, même celles qui ne trouvent rien": 6},
          fractional="un nombre de lignes est un entier"'''),
        ("e", WHOLE, "B102E", r'''mistakes={"chaque commande d'un client rencontre CHACUN de ses tickets : multiplie, client par client": 6 + 5,
          "relis les tickets : le client 4 en a deux": 6 + 2}, fractional="un nombre de lignes est un entier"'''),
        ("f", WHOLE, "B102F", r'''mistakes={"le COUNT(*) compte les couples (commande, ticket) du client 4": 2}, fractional="un nombre de lignes est un entier"'''),
        ("g", WHOLE, "B102G", r'''mistakes={"le WHERE sur la table de droite retire les clients sans ticket : la jointure à gauche devient interne": B102G + 3,
          "relis les tickets : cinq lignes, dont deux pour le client 1 et deux pour le client 4": 3},
          fractional="un nombre de lignes est un entier"'''),
    ]),
    Paper("B10.3", "Fenêtres à la main : ROW_NUMBER, LAG et moyenne glissante sur une frise", [
        ("a", WHOLE, "B103A", r'''mistakes={"ORDER BY jour DESC : le numéro 1 est l'achat le plus RÉCENT de B": 10}, fractional="un montant entier"'''),
        ("b", WHOLE, "B103B", r'''mistakes={"LAG donne la ligne PRÉCÉDENTE du même client, dans l'ordre des jours": 9}, fractional="un écart en jours entiers"'''),
        ("c", LETTER, '"B"', letters("B", {"A": "LAG ne trouve aucune ligne avant la première d'une partition : que rend-il ?",
                                           "C": "PARTITION BY client sépare A et B : relis « Les fonctions de fenêtre » (§210.4)"})),
        ("d", DEC1, "B103D", r'''decimals=1, mistakes={"ROWS BETWEEN 2 PRECEDING AND CURRENT ROW : trois lignes, la courante comprise": (15 + 46) / 2,
          "la moyenne de tous les achats de A : relis le cadre de la fenêtre": (20 + 35 + 15 + 46) / 4}'''),
        ("e", DEC1, "B103E", r'''decimals=1, mistakes={"il n'y a qu'une ligne avant celle-ci : la fenêtre en a deux, pas trois": (20 + 35) / 3}'''),
        ("f", DEC1, "B103F", r'''decimals=1, mistakes={"sans PARTITION BY, la ligne précédente peut être celle de A : range les sept lignes par jour": 10.0}'''),
        ("g", WHOLE, "B103G", r'''mistakes={"avec ORDER BY, la fenêtre par défaut s'arrête à la ligne courante : un cumul, pas le total de A": 116,
          "le cumul compte la ligne courante": 55}, fractional="une somme de montants entiers"'''),
    ]),
    Paper("B10.4", "Features à une date, à la main : la frise d'un client et la jointure qui regarde l'avenir", [
        ("a", WHOLE, "B104A", r'''mistakes={"compte les jours du 20 novembre au 1er mars : novembre a 30 jours, février 28": 100,
          "relis les mois : décembre et janvier ont 31 jours, février 28 en 2026": 102}, fractional="un nombre de jours entier"'''),
        ("b", WHOLE, "B104B", r'''mistakes={"une commande de trop : relis le statut de chaque commande, et la borne as_of (exclue) de la fenêtre": 4,
          "deux commandes de trop : la commande annulée ne compte pas, et celle du 1er mars est déjà dans le futur": 5,
          "relis la fenêtre : elle commence le 1er décembre 2025": 2}, fractional="un nombre de commandes entier"'''),
        ("c", DEC1, "B104C", r'''decimals=1, mistakes={"la commande du 1er mars à 8 h 10 est déjà dans le futur de as_of": B104C + 40.0,
          "la commande annulée ne compte pas": B104C + 50.0}'''),
        ("d", WHOLE, "B104D", r'''mistakes={"la dernière commande AVANT as_of est celle du 20 février": 0, "février 2026 a 28 jours": 10},
          fractional="un nombre de jours entier"'''),
        ("e", WHOLE, "B104E", r'''mistakes={"le ticket du 15 mars est après as_of": 2}, fractional="un nombre de tickets entier"'''),
        ("f", TF, "B104F", r'''mistakes={"relis la frise : une commande payée tombe-t-elle dans les 60 jours qui suivent le 1er mars ?": not B104F}'''),
        ("g", WHOLE, "B104G", r'''mistakes={"sans filtre de date, la jointure garde TOUTES les commandes payées, celles d'après as_of comprises": B104B,
          "la commande annulée reste filtrée par le statut": B104G + 1}, fractional="un nombre de commandes entier"'''),
        ("h", WHOLE, "B104H", r'''mistakes={"la dernière commande de toute la table est celle du 10 avril : as_of moins le 10 avril est négatif": -B104H,
          "c'est la récence honnête : la jointure qui fuit prend le MAX de toute la table": B104D}, fractional="un nombre de jours entier"'''),
        ("i", LETTER, '"C"', letters("C", {"A": "relis g) et h) : la récence qui fuit ne dit-elle rien ?",
                                           "B": "relis g) et h) : un compte qui dépasse le compte honnête ne dit-il rien ?"})),
    ]),
]
for _p in PAPER:
    for _sub in _p.subs:
        check_unique_keys(f"f({_sub[3]})", f"{_p.id}{_sub[0]}")

PAPER_INTRO = ("## Partie 0 · Vérifier tes réponses courtes (quiz, rappels, ✏️ B10.1 à B10.4)\n\n"
               "**{N_SUBS} réponses courtes à reporter**, une cellule par question. Fais d'abord les quiz, les rappels et "
               "les exercices de `02_exercices.md` **sur papier**, dans ta copie de `06_mes_reponses.md`. Reporte ensuite "
               "chaque réponse courte ici : **la valeur** que tu as trouvée, pas l'expression Python, sinon tu ne vérifies "
               "rien. Un nombre : `42` ou `0.3` (en Python, le séparateur décimal est un **point**) ; un vrai ou faux : "
               "`True` ou `False` ; un choix : la lettre seule, entre guillemets (`\"E\"`). Arrondis comme l'énoncé le "
               "demande, et seulement à la fin du calcul. Les réponses pas encore remplies affichent ⏳. L'estimation "
               "🧮 B10.5, la réflexion (🗣️ B10.6, ⚖️ B10.7) et l'entretien se corrigent avec `05_solutions.md`.")

# ---------------------------------------------------------------------------
# Parts A to D (exercises B10.8 to B10.21)
# ---------------------------------------------------------------------------
import chB10_code as C  # noqa: E402
from chB10_parts import PARTS  # noqa: E402

for _part in PARTS:
    for _ex in _part.exercises:
        check_unique_keys(_ex.record or "x = 1", _ex.id)


def kind_part(part, kind: str):
    """The part with its tools for this notebook: «KIND» is "learner" (exercise notebook) or "ref" (solutions)."""
    return dataclasses.replace(part, given=part.given.replace("«KIND»", "learner" if kind == "exercise" else "ref"))


def header_cells(kind: str) -> list:
    rel = f"{FOLDER}/{'03_notebook' if kind == 'exercise' else '05_solutions'}.ipynb"
    rows = ["| Partie | ID | Titre | Type | ★ | ⏱️ |", "|---|---|---|---|---|---|"]
    for part in PARTS:
        for i, ex in enumerate(part.exercises):
            rows.append(ex.table_row(part.key if i == 0 else ""))
    rows.append("| 0 | B10.Q1 à B10.Q5, B10.R1 à B10.R3, B10.1 à B10.4 | vérifier tes réponses courtes | 🧠 🔁 ✏️ | ★ à ★★ | |")
    if kind == "exercise":
        title = "# B10 · SQL et la donnée avant le modèle — notebook d'exercices"
        how = ("Chaque exercice de code : un énoncé, une cellule à compléter (les `...` et les `raise NotImplementedError`), "
               "puis une cellule de vérification (`wb.check`, ou des tests). « Tout exécuter » (*Run all*) va jusqu'au "
               "bout même si rien n'est rempli : ce qui n'est pas fait affiche ⏳. La partie 0, en fin de notebook, "
               "vérifie tes réponses courtes aux quiz, aux rappels et aux exercices papier. Les questions « dans tes "
               "notes » se notent dans la section « Notes sur le notebook » de ta copie de `06_mes_reponses.md`. "
               "Bloqué 15 minutes ? `04_indices.md`.\n\n"
               "> Travaille dans **ta copie** (`mon_travail/b10_sql/03_notebook.ipynb`, créée par "
               "`python tools/start_chapter.py B10`) : ce fichier-ci est mis à jour par Claude. Sur Colab, le badge "
               "ouvre cette version du dépôt, qui n'est pas enregistrée : crée puis ouvre ta copie comme l'explique "
               "`00_setup/COLAB.md` §2.")
    else:
        title = "# B10 · SQL et la donnée avant le modèle — solutions (notebook exécuté)"
        how = ("Les réponses des exercices, exécutées. Les démarches détaillées (le *pourquoi*, les erreurs "
               "fréquentes, les variantes) sont dans `05_solutions.md`. Les cellules marquées `answer` "
               "enregistrent les réponses vérifiées par `wb.check` (`tools/build_answers.py`).")
    return [md(f"{title}\n\n{badge(rel)}\n\n{how}\n\n" + "\n".join(rows))]


def objectives_cell() -> list:
    return [md("## Objectifs et rappel express\n\n"
               "- Lire un schéma et écrire des requêtes de lecture, de filtre, de tri et d'agrégation ; prévoir ce que "
               "les NULL leur font.\n"
               "- Combiner des tables par la bonne jointure, nommer les étapes avec `WITH`, calculer des fenêtres.\n"
               "- Passer de pandas à SQL et retour, sans jamais coller une valeur dans le texte d'une requête.\n"
               "- Construire une table d'entraînement datée **sans fuite**, et mesurer ce que coûte une jointure qui "
               "regarde l'avenir.\n"
               "- Lire un plan d'exécution, tester une requête, écrire les classiques d'entretien.\n\n"
               "**Rappel express.** Ordre logique : `FROM` → `WHERE` → `GROUP BY` → `HAVING` → `SELECT` → "
               "`ORDER BY` → `LIMIT`. Une jointure interne sur la clé $k$ donne $\\sum_k n_A(k)\\,n_B(k)$ lignes, une "
               "jointure à gauche $\\sum_k n_A(k)\\max(n_B(k), 1)$. Une feature à la date $t$ ne lit que $[t - w,\\ t)$ ; "
               "son label lit $[t,\\ t + h)$. Les dates sont des textes ISO : `ordered_at < '2026-03-01'` garde tout "
               "ce qui précède minuit.")]


def teaser_cells() -> list:
    return [md("### Mise en bouche (2 minutes)\n\nUne seule requête, et voilà une table d'entraînement de churn à "
               "trois dates, puis un modèle. **À la fin du chapitre, tu auras écrit ceci toi-même**, en mieux : des "
               "features vérifiées contre la fuite (B10.16) et un modèle qui bat celui-ci (B10.21)."),
            code(C.TEASER)]


def footer_cells(kind: str) -> list:
    return [md("## ✅ Bilan\n\n"
               "**Auto-évaluation** (note-toi de 0 à 3 dans `mon_travail/suivi/auto_evaluation.md`) :\n"
               "1. Sais-tu écrire, sans aide, une requête qui filtre, regroupe, filtre les groupes et trie, et prévoir "
               "ce que les NULL y changent ?\n"
               "2. Sais-tu choisir entre jointure interne, jointure à gauche, anti-jointure et fenêtre, et compter les "
               "lignes qu'une jointure va produire ?\n"
               "3. Sais-tu construire une table d'entraînement datée dont aucune feature ne lit l'avenir, et le "
               "prouver ?\n"
               "4. Sais-tu lire un plan d'exécution et écrire les requêtes du dernier événement, du top-k par groupe, "
               "des doublons et de la rétention par cohorte ?\n\n"
               "**Pour aller plus loin** : les lectures de la fin de la fiche. La suite, dans l'ordre conseillé : le "
               "bonus B9 (mesurer sans se mentir), qui reprend la question « mon score est-il vrai ? » côté "
               "statistiques.")]


def part0_cells(kind: str) -> list:
    """Part 0, at the end of the notebook: the short answers, with level-4 titles (the table of contents of Colab)."""
    intro = PAPER_INTRO.replace("{N_SUBS}", str(sum(len(p.subs) for p in PAPER)))
    cells = paper_cells(kind, PAPER, PAPER_CONTEXT + LIBRARY_CHECKS, intro)
    for cell in cells:
        source = "".join(cell["source"])
        if cell["cell_type"] == "markdown" and source.startswith(("**Ex B10.", "**B10.")) and source.endswith("**"):
            cell["source"] = "#### " + source[2:-2]
    return cells


def build(kind: str) -> list:
    cells = header_cells(kind)
    cells.append(setup_cell(kind, chapter=CHAPTER) if kind == "exercise" else setup_cell(kind))
    cells += objectives_cell()
    parts = [kind_part(part, kind) for part in PARTS]
    first = part_cells(parts[0], kind)
    cells += first[:2] + teaser_cells() + first[2:]     # the teaser needs the tools of part A (conn, sql)
    for part in parts[1:]:
        cells += part_cells(part, kind)
    cells += part0_cells(kind)
    cells += footer_cells(kind)
    return fold_checks(cells) if kind == "exercise" else cells


def main() -> int:
    write_notebook(f"{FOLDER}/03_notebook.ipynb", build("exercise"))
    write_notebook(f"{FOLDER}/05_solutions.ipynb", build("solution"))
    n_checks = sum(len(p.subs) for p in PAPER)
    n_ex = sum(len(part.exercises) for part in PARTS)
    print(f"✅ {FOLDER}/03_notebook.ipynb and 05_solutions.ipynb written ({len(PAPER)} paper exercises, "
          f"{n_checks} paper checks, {n_ex} notebook exercises)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
