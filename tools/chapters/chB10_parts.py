"""Parts A to D of the chapter B10 notebook: statements and cells (used by build_chB10.py)."""

from __future__ import annotations

from chapter_kit import Ex, Part, guarded

import chB10_code as C


def queries_howto() -> str:
    return ("> **Mode d'emploi des requêtes** : chaque requête est un **texte** entre triples guillemets (`Q8A = \"\"\"SELECT "
            "…\"\"\"`), que la cellule de vérification exécute sur une copie de la base. Les noms des colonnes et l'ordre "
            "des lignes font partie de la réponse : nomme chaque colonne calculée avec `AS`, et termine par l'`ORDER BY` "
            "demandé. N'arrondis pas (pas de `ROUND`, sauf si l'énoncé le demande) : les nombres sont comparés à 10⁻⁹ près. Pour essayer une requête avant de la ranger, `sql(\"SELECT …\")` l'affiche.")


def mylearn_howto() -> str:
    return ("> **Mode d'emploi mylearn** : ouvre `mon_travail/mylearn/sqltools.py` (créé par `python tools/start_chapter.py "
            "B10`), lis la docstring, remplace chaque `raise NotImplementedError(...)` de l'exercice par ton code et "
            "**enregistre**. La première cellule de vérification recharge ta librairie et l'essaie sur des cas visibles ; "
            "la seconde lance ses tests, le cœur d'abord, la robustesse ensuite (facultative pour continuer). "
            "`python -m pytest tests/test_chb10_sqltools.py -q` les lance tous dans un terminal.")


def prediction_record(ex_id: str, value, message: str, extra: str = "") -> str:
    """wb.record of a prediction: the right value, one hint (a neutral pointer to the measured output)."""
    return f'wb.record("{ex_id}", {value!r}, mistakes={{"{message}": {extra or "None"}}}, prediction=True)'


# =====================================================================================================================
PART_A = Part("A", "Lire une table : SELECT, WHERE, ORDER BY, GROUP BY, HAVING et les NULL",
              "La cellule suivante ouvre la base du chapitre (une **copie en mémoire** de `data/sql/workbook.sqlite` : tu "
              "peux y écrire, le fichier ne change jamais) et définit `sql(requête)`, qui rend un DataFrame. Tu y "
              "retrouves les fils rouges : `penguins` (les 344 manchots, avec leurs NULL), `california` (4 000 districts) "
              "et `lines` (le texte de Verne, ligne par ligne), et la **boutique** des parties B et C : `customers`, "
              "`products`, `orders`, `events`.",
              given=C.TOOLS_A, exercises=[
    Ex("B10.8", "📦", 2, 15, "Premières requêtes : SELECT, WHERE, ORDER BY, GROUP BY et HAVING sur Penguins et California",
       "écrire ses premières requêtes de lecture, de filtre, de tri et d'agrégation.",
       "0A (pandas) · fiche §210.1, §210.2", tracks="R, C",
       body=queries_howto() + r"""

**Le contrat** : quatre requêtes, chacune avec exactement les colonnes demandées, dans cet ordre.
- `Q8A` : les manchots de l'île **Biscoe** qui pèsent **au moins** 5 500 g : `penguin_id`, `species`, `sex`, `body_mass_g`, du plus lourd au plus léger, puis par `penguin_id` croissant à masse égale.
- `Q8B` : pour chaque espèce, `species`, `n` (le nombre de manchots) et `mean_mass` (leur masse moyenne, `AVG`), par espèce dans l'ordre alphabétique.
- `Q8C` : les couples (espèce, île) qui comptent **au moins 52** manchots : `species`, `island`, `n`, du plus grand `n` au plus petit, puis par espèce.
- `Q8D` : pour California, la tranche de revenu `income_band` = la partie entière de `MedInc` (`CAST(MedInc AS INTEGER)`), avec `n` districts et `mean_value`, la moyenne de `MedHouseVal` ; seulement les tranches d'au moins 30 districts, par tranche croissante.

La cellule de vérification lit quatre nombres dans tes résultats (rien à taper) : a) le nombre de lignes de `Q8A` ; b) la masse moyenne des Gentoo ; c) le nombre de couples de `Q8C` ; d) la valeur moyenne de la tranche 3. Puis elle compare **tout** le résultat de chaque requête à un calcul en pandas sur les mêmes tables.

Dans tes notes : `mean_mass` compte combien de masses pour les Gentoo, et pourquoi pas 124 ? Que changerait `WHERE` à la place de `HAVING` dans `Q8C` (essaie-le) ? Dans `Q8D`, pourquoi la tranche s'écrit-elle de la même façon dans `SELECT` et `GROUP BY` ?""",
       todo=C.TODO_8, check=C.CHECK_8, solution=C.sql_assign(["Q8A", "Q8B", "Q8C", "Q8D"]) + "\n\n" + C.CHECK_8,
       record=C.RECORD_8),

    Ex("B10.9", "🔮", 1, 10, "Prédire : COUNT, AVG, DISTINCT et WHERE devant les NULL",
       "prédire ce que cinq requêtes font des valeurs manquantes, avant de les lancer.",
       "Ex B10.8 · fiche §210.2 (« Les NULL ») · 🧠 Q3", tracks="R, M, C", hypothesis=True,
       body=r"""Dans `penguins`, la colonne `sex` vaut `'male'` pour 168 manchots, `'female'` pour 165, et `NULL` pour 11 ; `body_mass_g` est `NULL` pour 2. **Avant d'exécuter**, prédis le résultat de cinq requêtes :
- a) `notin_9` (un entier) : `SELECT COUNT(*) AS n FROM penguins WHERE sex NOT IN ('male', NULL)` ;
- b) `sum_null_9` : `SELECT SUM(body_mass_g) AS s FROM penguins WHERE body_mass_g IS NULL` rend (A) 0 ; (B) NULL ; (C) une erreur ;
- c) `groups_9` (un entier) : le nombre de lignes de `SELECT sex, COUNT(*) AS n FROM penguins GROUP BY sex` ;
- d) `null_first_9` (`True` ou `False`) : dans `SELECT penguin_id, sex FROM penguins ORDER BY sex, penguin_id`, les manchots sans sexe sortent-ils **en premier** ?
- e) `not_male_9` (un entier) : `SELECT COUNT(*) AS n FROM penguins WHERE sex != 'male'`.

La cellule d'expérience n'affiche rien tant que tes cinq prédictions ne sont pas écrites ; elle lance les requêtes, affiche leurs résultats et vérifie tes prédictions.""",
       todo=C.TODO_9,
       solution="notin_9, sum_null_9, groups_9, null_first_9, not_male_9 = 0, \"B\", 3, True, 165",
       record="\n".join([
           'wb.record("B10.9a", 0, mistakes={"relis le résultat a) : que vaut sex <> NULL pour un manchot femelle ?": {165, 176}}, prediction=True, fractional="un COUNT est un entier")',
           'wb.record("B10.9b", "B", mistakes={"relis le résultat b) : la somme de rien, en SQL": {"A", "C"}}, prediction=True)',
           'wb.record("B10.9c", 3, mistakes={"relis le résultat c) : où vont les manchots sans sexe ?": {2, 4}}, prediction=True, fractional="un nombre de lignes est un entier")',
           'wb.record("B10.9d", True, mistakes={"relis le résultat d) : les trois premières lignes": False}, prediction=True)',
           'wb.record("B10.9e", 165, mistakes={"relis le résultat e) : que vaut NULL != \'male\' pour WHERE ?": {176, 344}}, prediction=True, fractional="un COUNT est un entier")']),
       after=[("code", guarded(C.EXPERIMENT_9, ["notin_9", "sum_null_9", "groups_9", "null_first_9", "not_male_9"],
                               "⏳ Ex B10.9 : écris d'abord tes cinq prédictions dans la cellule précédente.",
                               measured={"notin_9": 'measured_9["a"]', "sum_null_9": ('"NULL" if measured_9["b"] == "B" else 0', 'measured_9["b"]'),
                                         "groups_9": 'measured_9["c"]', "null_first_9": 'measured_9["d"]',
                                         "not_male_9": 'measured_9["e"]'})),
              ("md", "Dans tes notes : pour chaque prédiction ratée, quelle règle des NULL t'a trompé ? Écris la requête a) "
                     "pour qu'elle fasse ce que son auteur voulait (les manchots qui ne sont pas des mâles, sexe "
                     "inconnu compris). Pourquoi pandas (`df.groupby(\"sex\")`) donne-t-il un groupe de moins que c) ?")]),

    Ex("B10.10", "🔨", 2, 25, "query_df et table_profile : une requête en DataFrame, le profil d'une table",
       "écrire deux briques de ta librairie : exécuter une requête de lecture sans jamais coller une valeur dans le SQL, "
       "et faire le profil d'une table.",
       "Ex B10.8 · fiche §210.5 (« Des paramètres, jamais des f-strings »), §210.7 (« Doublons et profil »)", tracks="C",
       mylearn="sqltools.py",
       body=mylearn_howto() + r"""

**Contrat** de `query_df(conn, sql, params=())`, qui rend un DataFrame :
- elle n'exécute **qu'une** requête de lecture : son premier mot (après des espaces, des lignes vides et des lignes de commentaire `--`) est `SELECT` ou `WITH`, en majuscules ou non ; sinon `ValueError` (`DELETE`, `UPDATE`, `DROP`, `PRAGMA`…, une requête vide), **avant** de toucher la base ;
- `params` (un tuple ou une liste pour `?`, un dictionnaire pour `:nom`) passe à SQLite ; une chaîne lève `TypeError` (`"FR"` serait lue comme deux valeurs) ;
- les colonnes portent les noms de la requête (`cursor.description`), dans son ordre, les lignes celui de SQLite, l'index par défaut ; un résultat vide garde ses colonnes.

**Contrat** de `table_profile(conn, table, subset=None)`, qui rend un dictionnaire : `"table"`, `"n_rows"`, `"n_columns"`, `"n_duplicates"` (les lignes qui répètent une ligne précédente sur les colonnes de `subset`, toutes par défaut ; deux NULL comptent pour égaux), et `"columns"`, un DataFrame indexé par les noms des colonnes (index nommé `"column"`), dans l'ordre de la table, aux colonnes `"type"` (le type déclaré, `""` sans type), `"n_null"`, `"null_share"` (0,0 pour une table vide) et `"n_distinct"` (les valeurs distinctes non NULL). Un nom de table ne peut pas être un paramètre : vérifie-le dans `sqlite_master` avant de l'écrire dans une requête (`ValueError` sinon), et mets les noms entre guillemets doubles (`"order lines"`).

La première cellule de vérification compare `query_df` à `pandas.read_sql_query` sur trois requêtes, vérifie un refus, puis affiche le profil de `orders` et lit deux nombres calculés par ta fonction : a) le nombre de commandes en double sur (`customer_id`, `product_id`, `ordered_at`) ; b) la part des clients sans année de naissance. La seconde lance les tests de l'exercice.

Dans tes notes : pourquoi `table_profile(conn, "orders")`, sans `subset`, ne trouve-t-il aucun doublon ? Pourquoi `params` vaut-il mieux qu'une f-string, même pour une valeur que tu as tapée toi-même ? Quelle colonne du profil de `orders` a le plus de NULL, et est-ce un défaut des données ?""",
       check=C.RELOAD + C.CHECK_10, solution=C.CHECK_10, record=C.RECORD_10,
       after=[("check", C.TESTS_10), ("solution", C.TESTS_10)]),
])

# =====================================================================================================================
PART_B = Part("B", "Combiner les tables : jointures, anti-jointure, CTE et fenêtres",
              "La boutique a quatre tables (la carte de §210.1) : `customers` (600 clients, inscrits de janvier 2025 à "
              "avril 2026), `products` (26 produits), `orders` (une ligne par commande, de janvier 2025 à juin 2026 : "
              "`status` vaut `'paid'`, `'cancelled'` ou `'refunded'`) et `events` (visites, paniers et tickets du "
              "support). Les données ont des défauts voulus : des commandes et des visites en double, des pays, des "
              "années de naissance, des catégories et des appareils manquants. Dans cette partie, on ne retire pas "
              "encore les doublons (la partie D s'en charge).",
              exercises=[
    Ex("B10.11", "📦", 2, 20, "Jointures sur la boutique : INNER, LEFT, anti-jointure et CTE",
       "combiner des tables par la bonne jointure, et nommer les étapes d'une requête avec WITH.",
       "Ex B10.8 · fiche §210.3", tracks="R, C",
       body=queries_howto() + r"""

**Le contrat** : quatre requêtes.
- `Q11A` : le chiffre d'affaires des commandes **payées** (`quantity * unit_price`) par catégorie de produit ; une catégorie manquante s'appelle `'sans catégorie'` : colonnes `category`, `revenue`, du plus grand chiffre d'affaires au plus petit.
- `Q11B` : les clients qui n'ont **jamais** passé de commande (quel qu'en soit le statut) : `customer_id`, `signup_date`, par `customer_id`.
- `Q11C` : pour chaque canal d'acquisition (`channel`), `n_customers` (ses clients) et `n_buyers` (ceux qui ont au moins une commande payée), par canal.
- `Q11D` (avec `WITH`) : le panier moyen d'un client est la moyenne de `quantity * unit_price` sur ses commandes payées ; le panier moyen d'un pays, la moyenne des paniers moyens de ses clients (un pays manquant s'appelle `'inconnu'`). Les clients dont le panier moyen dépasse **deux fois** celui de leur pays : `customer_id`, `country`, `avg_basket`, `country_avg`, par `customer_id`.

La cellule de vérification lit quatre nombres dans tes résultats : a) le chiffre d'affaires `'sans catégorie'` ; b) le nombre de clients sans commande ; c) `n_buyers` du canal `'web'` ; d) le nombre de gros paniers. Puis elle compare chaque résultat entier à pandas.

Dans tes notes : dans `Q11C`, où as-tu mis la condition `status = 'paid'`, dans `ON` ou dans `WHERE`, et que deviendrait `n_customers` dans l'autre cas ? Combien de lignes aurait `Q11B` avec `JOIN` au lieu de `LEFT JOIN` ? Dans `Q11D`, que se passe-t-il pour les clients sans pays si tu oublies `COALESCE` ?""",
       todo=C.TODO_11, check=C.CHECK_11,
       solution=C.sql_assign(["Q11A", "Q11B", "Q11C", "Q11D"]) + "\n\n" + C.CHECK_11, record=C.RECORD_11),

    Ex("B10.12", "🐛", 2, 20, "Trois requêtes qui mentent : une jointure annulée, des lignes multipliées, une division entière",
       "retrouver l'erreur de trois requêtes qui s'exécutent sans erreur et rendent des nombres faux.",
       "Ex B10.11 · fiche §210.2, §210.3 · ✏️ B10.2", tracks="C",
       body=r"""Une collègue a écrit trois requêtes ; toutes s'exécutent, aucune ne dit vrai. **Corrige-les sur place** (garde leurs colonnes et leur ordre). Ce qu'elles devaient rendre :
- `Q12A` : **pour chaque client** (les 600), le nombre de ses commandes payées, `n_paid`, 0 pour un client qui n'en a pas ; par `customer_id`.
- `Q12B` : pour chaque client qui a au moins un ticket **et** au moins une commande, son nombre de commandes (tous statuts) `n_orders` et son nombre de tickets `n_tickets` ; par `customer_id`.
- `Q12C` : pour chaque catégorie connue, la quantité moyenne par commande (tous statuts), `mean_quantity` ; par catégorie.

La cellule de vérification traite chaque requête à part (⏳ tant qu'elle est la version donnée) et lit un nombre dans son résultat : a) le nombre de lignes de `Q12A` ; b) `n_orders` du client 1 ; c) `mean_quantity` de `'jeux'`. Puis les tests comparent tes trois résultats à pandas.

Dans tes notes, pour chaque requête : le symptôme (un nombre de lignes, des valeurs égales, des entiers), la cause et la ligne corrigée. Pourquoi aucune ne lève d'erreur ? Laquelle donne un résultat faux **sans** que son nombre de lignes change ?""",
       given="BUGGY_12 = " + repr(C.BUGGY), todo="# Ex B10.12: fix these three queries in place\n" + C.sql_assign(["Q12A", "Q12B", "Q12C"], C.BUGGY),
       check=C.CHECK_12, solution=C.sql_assign(["Q12A", "Q12B", "Q12C"]) + "\n\n" + C.CHECK_12,
       record="\n".join([
           'wb.record("B10.12a", len(sql(Q12A)), mistakes={"le WHERE sur une colonne de la table de droite retire les clients sans commande payée : la condition va dans ON": len(sql(BUGGY_12["Q12A"]))}, fractional="un nombre de lignes est un entier")',
           'wb.record("B10.12b", int(sql(Q12B).set_index("customer_id").loc[1, "n_orders"]), mistakes={"une ligne par couple (commande, ticket) : les comptes sont multipliés ; agrège chaque table avant la jointure": int(sql(BUGGY_12["Q12B"]).set_index("customer_id").loc[1, "n_orders"])}, fractional="un nombre de commandes est un entier")',
           'wb.record("B10.12c", float(sql(Q12C).set_index("category").loc["jeux", "mean_quantity"]), decimals=4, mistakes={"SUM d\'entiers divisé par COUNT, deux entiers : SQLite fait une division entière": 1.0})'])),

    Ex("B10.13", "📦", 3, 20, "Fenêtres : le dernier événement par client, le délai entre deux commandes, la moyenne glissante",
       "calculer, sans perdre une ligne, des valeurs qui dépendent des lignes voisines d'un même client ou d'un même jour.",
       "Ex B10.11 · ✏️ B10.3 · fiche §210.4", tracks="R, C",
       body=queries_howto() + r"""

**Le contrat** : trois requêtes avec des fonctions de fenêtre.
- `Q13A` : le **dernier** événement de chaque client (le plus récent `event_at` ; à égalité, le plus grand `event_id`) : `customer_id`, `event_at`, `event_type`, par `customer_id`.
- `Q13B` : pour chaque commande **payée**, l'écart en jours avec la commande payée précédente du même client (`julianday(ordered_at)` moins celui de la précédente, **heure comprise** : un écart vaut par exemple 19,01 jours, pas 19 ; la précédente prise dans l'ordre `ordered_at`, puis `order_id`) : `customer_id`, `order_id`, `ordered_at`, `gap_days` (NULL pour la première commande d'un client), par `customer_id`, `ordered_at`, `order_id`.
- `Q13C` : le chiffre d'affaires des commandes payées de chaque jour (`date(ordered_at)`), puis sa moyenne glissante sur **la ligne et les 6 lignes précédentes** : `day`, `revenue`, `revenue_7`, par jour.

La cellule de vérification lit trois nombres dans tes résultats : a) le nombre de clients dont le dernier événement est un ticket ; b) la médiane de `gap_days` ; c) `revenue_7` du 9 février 2025. Puis les tests, puis le graphique des ventes.

Dans tes notes : combien de lignes aurait `Q13A` avec `GROUP BY customer_id` et `MAX(event_at)`, et que perdrais-tu (le type de l'événement) ? Pourquoi la médiane de `gap_days` est-elle si petite (regarde les écarts nuls) ? Les jours sans vente manquent dans `Q13C` : sur combien de jours de calendrier porte vraiment une moyenne « sur 7 lignes » en janvier 2025 ?""",
       todo=C.TODO_13, check=C.CHECK_13, solution=C.sql_assign(["Q13A", "Q13B", "Q13C"]) + "\n\n" + C.CHECK_13,
       record=C.RECORD_13, after=[("code", C.PLOT_13)]),
])

# =====================================================================================================================
PART_C = Part("C", "Du SQL au jeu d'entraînement : pandas, features à une date, la fuite mesurée",
              "On passe de la requête au jeu d'entraînement. D'abord le pont entre pandas et SQL (B10.14) ; puis la "
              "question du chapitre : un modèle de **churn** prédit, à une date, quels clients actifs ne commanderont "
              "plus dans les 60 jours. Les features doivent se calculer avec ce qu'on savait **à cette date** "
              "(B10.15 à B10.17). La définition des labels est fixée une fois pour toutes par `sqldata.churn_labels(conn, "
              "as_of)` : un client est **actif** s'il a au moins une commande payée dans les 90 jours avant `as_of`, et il "
              "**part** (`churned = 1`) s'il n'en a aucune dans les 60 jours qui suivent.",
              exercises=[
    Ex("B10.14", "📦", 2, 15, "Le pont pandas ↔ SQL : la même question des deux côtés, puis to_sql",
       "répondre à la même question en SQL et en pandas, retrouver les mêmes nombres, et écrire un DataFrame dans la base.",
       "Ex B10.8 · 0A (pandas) · fiche §210.5", tracks="C",
       body=r"""**Le contrat** :
- a) `Q14` : le chiffre d'affaires des commandes payées par pays (un pays manquant s'appelle `'inconnu'`) et par année (`strftime('%Y', ordered_at)`, un texte) : `country`, `year`, `revenue`, par pays puis par année ;
- b) `pandas_14(orders, customers)` rend **le même tableau** en pandas, à partir des deux DataFrames (`merge`, `groupby`) : mêmes colonnes, même ordre des lignes, l'année en texte ;
- c) `fogg_14(lines)` compte, en pandas, les lignes de Verne qui contiennent « Fogg » **comme les compte** la requête SQL `SELECT COUNT(*) AS n FROM lines WHERE book = 'verne' AND text LIKE '%fogg%'` ; elle rend un entier ;
- d) `save_14(frame, conn)` écrit `frame` dans la table `revenue_by_year` de la connexion (`DataFrame.to_sql`, en remplaçant la table si elle existe, sans colonne d'index).

La cellule de vérification lit a) le chiffre d'affaires de la France en 2025, compare b) à ta requête, vérifie c) par `wb.check` (la valeur que rend ta fonction, comparée à celle de la requête SQL), écrit ton résultat avec `save_14` et le relit, puis lance le test de `Q14`.

Dans tes notes : qu'est-ce qui a fait différer ton premier essai de `fogg_14` et la requête SQL ? Pour cette question, qu'aurais-tu fait en SQL et qu'aurais-tu fait en pandas, si la table avait 50 millions de lignes sur un serveur ? Que fait `to_sql` si la table existe et que tu oublies `if_exists` ?""",
       todo=C.TODO_14, check=C.CHECK_14,
       solution=C.sql_assign(["Q14"]) + "\n\n\n" + C.SOLUTION_14 + "\n\n\n" + C.CHECK_14, record=C.RECORD_14),

    Ex("B10.15", "🔮", 1, 10, "Prédire l'AUC d'un modèle de churn quand la jointure regarde l'avenir, puis en production",
       "prédire ce qu'une jointure sans filtre de date fait au score d'un modèle, hors ligne puis en production.",
       "✏️ B10.4 · ch. 29 (fuite par le temps) · fiche §210.6", tracks="R, M, C", hypothesis=True,
       body=r"""La cellule donnée définit deux requêtes de features presque identiques : `HONEST_15` compte les commandes payées du client dans `[as_of − 90 jours, as_of)` et les jours depuis la dernière ; `LEAKY_15` a **oublié** `AND o.ordered_at < :as_of` dans sa jointure. Une régression logistique (standardisée) apprend le churn sur les instantanés mensuels de juin à décembre 2025 et se teste sur ceux de février à avril 2026 (un découpage par le temps, ch. 29). **Avant d'exécuter**, prédis :
- a) `auc_honest_15` : l'AUC de test du modèle honnête : (A) moins de 0,6 ; (B) de 0,6 à 0,8 ; (C) plus de 0,8 ;
- b) `auc_leak_15` : l'AUC de test du modèle qui fuit, testé sur des features qui fuient (les mêmes tranches) ;
- c) `prod_better_15` (`True` ou `False`) : **en production**, l'avenir est inconnu et les features se calculent forcément comme `HONEST_15` ; le modèle qui fuit y bat-il le modèle honnête ?

La cellule d'expérience n'affiche rien tant que tes trois prédictions ne sont pas écrites.""",
       given=C.GIVEN_15, todo=C.TODO_15,
       solution='auc_honest_15, auc_leak_15, prod_better_15 = "B", "C", False',
       record="\n".join([
           'wb.record("B10.15a", "B", mistakes={"relis la première ligne mesurée et la tranche qui la contient": {"A", "C"}}, prediction=True)',
           'wb.record("B10.15b", "C", mistakes={"relis la deuxième ligne mesurée et la tranche qui la contient": {"A", "B"}}, prediction=True)',
           'wb.record("B10.15c", False, mistakes={"compare la troisième ligne mesurée à la première": True}, prediction=True)']),
       after=[("code", guarded(C.EXPERIMENT_15, ["auc_honest_15", "auc_leak_15", "prod_better_15"],
                               "⏳ Ex B10.15 : écris d'abord tes trois prédictions dans la cellule précédente.",
                               measured={"auc_honest_15": ("a15", "band_15"), "auc_leak_15": ("b15", "band_15"),
                                         "prod_better_15": "bool(prod15 > a15)"})),
              ("md", "Dans tes notes : d'où vient l'écart entre la deuxième et la troisième ligne ? Quelle feature de "
                     "`LEAKY_15` « sait » qu'un client va recommander, et comment ? Pourquoi un découpage par le temps "
                     "(entraînement en 2025, test en 2026) ne protège-t-il pas de cette fuite-là ?")]),

    Ex("B10.16", "🔨", 3, 30, "point_in_time_features : les features de chaque client à une date",
       "écrire la fonction qui calcule les features d'un client à une date, avec le passé seulement.",
       "✏️ B10.4 · Ex B10.15 · fiche §210.6 (« Une feature a une date »)", tracks="R, M, C", mylearn="sqltools.py",
       body=mylearn_howto() + r"""

**Contrat** de `point_in_time_features(conn, as_of, window_days=90)`, qui rend un DataFrame indexé par `customer_id` (index nommé `"customer_id"`, croissant), une ligne par client inscrit **strictement avant** `as_of`, cinq colonnes dans cet ordre :
- `tenure_days` (entier) : les jours de `signup_date` à `as_of` ;
- `n_orders` (entier) : ses commandes payées dans la fenêtre `[as_of − window_days, as_of)` ; une commande en double (les mêmes valeurs dans toutes les colonnes sauf `order_id`) compte une fois ;
- `revenue` (flottant) : la somme de `quantity * unit_price` sur ces commandes, 0,0 sans commande ;
- `days_since_last` (flottant) : les jours entre la **date** de sa dernière commande payée avant `as_of` (dans la fenêtre ou avant) et `as_of`, NaN s'il n'en a pas ;
- `n_tickets` (entier) : ses événements `'ticket'` dans la fenêtre, un événement en double compté une fois.

Seules les lignes datées **avant** `as_of` comptent : ajouter, retirer ou changer une ligne datée `as_of` ou après ne change rien (les tests le font). `ValueError` pour une date qui n'est pas écrite `"YYYY-MM-DD"` ou une fenêtre qui n'est pas un entier ≥ 1 (un booléen non plus). La méthode est dans les indices.

La première cellule de vérification compare ta fonction à un calcul en pandas à deux dates, puis mélange l'avenir d'une copie de la base (`sqldata.shuffle_future`) et vérifie que tes features ne bougent pas ; elle lit trois nombres au 1er mars 2026 : a) le nombre de clients ; b) la moyenne de `days_since_last` (NaN exclus) ; c) le total des tickets. La seconde lance les tests.

Dans tes notes : quelle ligne de ta requête empêche l'avenir d'entrer ? Pourquoi la dernière commande se cherche-t-elle **avant la fenêtre aussi**, alors que `n_orders` reste dans la fenêtre ? Un client inscrit le jour même : pourquoi le laisser de côté ?""",
       check=C.RELOAD + C.CHECK_16, solution=C.CHECK_16, record=C.RECORD_16,
       after=[("check", C.TESTS_16), ("solution", C.TESTS_16),
              ("md", "### Manipulation · la date de référence\n\nFais glisser la date de référence. Pour cinq clients, "
                     "les points sont leurs commandes payées et les croix leurs tickets ; la bande bleue est la fenêtre "
                     "des features (les 90 jours avant la date), la bande verte celle du label (les 60 jours après). "
                     "Regarde à droite le nombre de commandes que voit la feature et le label : les points orange, "
                     "l'avenir, ne comptent jamais dans la feature, mais ils décident du label."),
              ("code", C.WIDGET_17)]),

    Ex("B10.17", "🔬", 2, 15, "La date de référence qui glisse : mesurer la fuite mois après mois",
       "mesurer, à chaque date, ce que vaut une seule feature honnête et sa version qui regarde l'avenir.",
       "Ex B10.16 · fiche §210.6 · ch. 3 (AUC)", tracks="M, C",
       body=r"""La manipulation ci-dessus montre la fenêtre qui glisse ; ici, on la mesure. La cellule donnée fournit `leaky_days_17(as_of)`, la récence « qui fuit » : les jours depuis la dernière commande payée de **toute** la table (négatifs quand elle est postérieure à `as_of`), et `DATES_17`, douze dates mensuelles de mai 2025 à avril 2026.

**Contrat** de `leak_curve_17(dates)`, qui rend un DataFrame indexé par les dates (index nommé `"as_of"`), aux colonnes `"auc_honest"` et `"auc_leak"` (des flottants) : à chaque date, sur les clients actifs (`sqldata.churn_labels`), l'AUC (`roc_auc_score`, ch. 3) de `days_since_last` de ta `point_in_time_features` prise **telle quelle** comme score de churn, puis celle de `leaky_days_17`. Aucun modèle : une seule feature, qui sert de score.

La cellule de vérification affiche le tableau et la courbe, et lit deux nombres que calcule ta fonction : a) la moyenne de `auc_honest` sur les douze dates ; b) celle de `auc_leak`.

Dans tes notes : de combien la fuite gonfle-t-elle l'AUC, et est-ce stable d'une date à l'autre ? Pourquoi une récence **négative** donne-t-elle la réponse ? Si tu avais choisi la meilleure date pour ton rapport, quel score aurais-tu annoncé, et pourquoi faut-il plutôt les donner toutes ?""",
       given=C.GIVEN_17, todo=C.TODO_17, check=C.CHECK_17, solution=C.SOLUTION_17 + "\n\n\n" + C.CHECK_17,
       record=C.RECORD_17),
])

# =====================================================================================================================
PART_D = Part("D", "Hygiène et entretien : index, plans d'exécution, doublons, top-k, cohortes, tests et défi",
              "Les requêtes qu'on te demandera en entretien, la façon de les rendre rapides et de les tester, puis le défi "
              "du chapitre : une table d'entraînement de churn construite sans fuite.",
              exercises=[
    Ex("B10.18", "📈", 1, 15, "Lire EXPLAIN QUERY PLAN : SCAN ou SEARCH, avant et après un index",
       "lire un plan d'exécution et dire ce qu'un index change, et ce qu'il ne change pas.",
       "fiche §210.7 (« Index et EXPLAIN ») · 🧮 B10.5", tracks="C",
       body=r"""La cellule donnée copie 40 fois la table des événements (`events_big`, ≈ 430 000 lignes, dans la base en mémoire), lance trois requêtes et affiche, pour chacune, son plan (`EXPLAIN QUERY PLAN`) et sa durée moyenne sur cinq essais, **avant** puis **après** `CREATE INDEX idx_big_customer_time ON events_big (customer_id, event_at)`. Lis les deux blocs et réponds :
- a) `plan_before_18` : le plan de la requête 1 **avant** l'index : (A) SCAN ; (B) SEARCH ;
- b) `plan_after_18` : le plan de la requête 1 **après** l'index : (A) SCAN ; (B) SEARCH ;
- c) `still_scan_18` (1, 2 ou 3) : la requête qui lit encore toute la table après l'index ;
- d) `two_columns_18` (`True` ou `False`) : après l'index, la requête 2 se sert-elle de ses **deux** colonnes ?

Les durées dépendent de ta machine : aucune n'est vérifiée.

Dans tes notes : de combien l'index a-t-il accéléré la requête 1 sur ta machine ? Réécris la requête 3 pour qu'elle profite de l'index (une condition sur `event_at` lui-même, sans fonction autour). Un index sur `(event_at, customer_id)`, dans cet ordre, servirait-il autant à la requête 1 ?""",
       given=C.GIVEN_18, todo=C.TODO_18, check=C.CHECK_18, solution=C.SOLUTION_18 + "\n\n" + C.CHECK_18,
       record=C.RECORD_18),

    Ex("B10.19", "📦", 3, 20, "Les classiques d'entretien : doublons, top-k par groupe, rétention par cohorte",
       "écrire les trois requêtes que l'on demande le plus souvent en entretien de data analyst.",
       "Ex B10.13 · fiche §210.7 (« Trois requêtes d'entretien »)", tracks="R, C",
       body=queries_howto() + r"""

**Le contrat** : trois requêtes.
- `Q19A` (doublons) : les groupes de commandes qui ont le même client, le même produit et la même date et heure, vus **plus d'une fois** : `customer_id`, `product_id`, `ordered_at`, `n`, par `customer_id`, `ordered_at`, `product_id`.
- `Q19B` (top-k par groupe) : les **deux** produits au plus grand chiffre d'affaires de chaque catégorie connue, sur les commandes payées **sans doublons** (`SELECT DISTINCT` sur toutes les colonnes sauf `order_id`) ; à égalité, le plus petit `product_id` d'abord : `category`, `name`, `revenue`, `rank` (1 ou 2), par catégorie puis par rang.
- `Q19C` (rétention par cohorte) : la cohorte d'un client est le mois de son inscription (`strftime('%Y-%m', signup_date)`) ; il est **actif au mois $k$** s'il a au moins une commande payée dans le $k$-ième mois calendaire après celui de son inscription ($k = 0$ : le mois même). Pour les cohortes de 2025 et $k$ de 0 à 5 : `cohort`, `month_offset`, `retention` (la part des clients de la cohorte actifs ce mois-là), par cohorte puis par $k$ ; un couple sans aucun client actif n'a pas de ligne.

La cellule de vérification lit trois nombres : a) le nombre de lignes à supprimer pour qu'il ne reste aucun doublon ; b) le chiffre d'affaires du deuxième produit de `'jeux'` ; c) la rétention de la cohorte `'2025-03'` à $k = 2$. Puis les tests et la heatmap.

Dans tes notes : pourquoi `ROW_NUMBER` plutôt que `RANK` pour un top 2 strict, et que rendrait `RANK` à égalité ? Lis la heatmap : la rétention baisse-t-elle avec $k$, et quelles cohortes sont les plus fidèles ? Comment calculer le mois d'écart sans `strftime`, et pourquoi `julianday` / 30 serait-il faux ?""",
       todo=C.TODO_19, check=C.CHECK_19, solution=C.sql_assign(["Q19A", "Q19B", "Q19C"]) + "\n\n" + C.CHECK_19,
       record=C.RECORD_19, after=[("code", C.PLOT_19)]),

    Ex("B10.20", "🛠️", 2, 20, "Versionner et tester une requête : un fichier .sql, une base minuscule, pytest",
       "ranger une requête dans un fichier et la protéger par des tests sur une base de quelques lignes.",
       "Ex B10.8 · B7 (tests pytest, si tu l'as fait) · fiche §210.7 (« Tester une requête »)", tracks="C",
       body=r"""En équipe, une requête qui fabrique des données d'entraînement est du **code** : elle vit dans un fichier `.sql` versionné, et des tests la protègent. La cellule donnée prépare un petit projet dans un dossier temporaire : `queries/active_customers.sql` contiendra ta requête, et `tests/conftest.py` fournit deux fixtures pytest : `tiny_shop`, une boutique **vide** (les quatre tables, aucune ligne), et `active_customers(conn, as_of)`, qui exécute la requête du fichier avec `:as_of` et `:start` (90 jours avant) et rend la liste des identifiants. Le schéma est celui de la boutique : un `INSERT` dans `orders` doit remplir `customer_id, product_id, ordered_at, quantity, unit_price, status` (colonnes `NOT NULL`), un `INSERT` dans `customers` au moins `signup_date` et `channel`.

**Le contrat** :
- `ACTIVE_SQL_20` : les clients qui ont au moins une commande **payée** dans `[:start, :as_of)`, une seule fois chacun, par `customer_id` croissant (une colonne, `customer_id`) ;
- `TESTS_20` : le texte d'un fichier de tests, **au moins quatre** fonctions `test_…` qui remplissent `tiny_shop` de quelques lignes (`INSERT`), appellent `active_customers(tiny_shop, "2026-03-01")` et vérifient la liste rendue ; chaque `assert` a un message dont la première ligne dit ce qui était attendu.

La cellule de vérification compte tes tests, les lance sur **ta** requête (ils doivent passer), sur la requête de référence (aussi : sinon un test exige plus que le contrat), puis sur **quatre versions fautives** : sans le filtre sur le statut, avec le jour de `as_of` compté (`date(ordered_at) <= :as_of`), sans borne basse, sans `DISTINCT`. Elle dit lesquelles tes tests attrapent : il faut les quatre.

Dans tes notes : quel test attrape quelle version fautive ? Pourquoi une base de quatre lignes écrite à la main vaut-elle mieux, pour ces tests, que la vraie base de la boutique ? Dans ton dépôt de projet final, où rangerais-tu ce fichier `.sql` et ses tests, et quand l'intégration continue les lancerait-elle ?""",
       given=C.GIVEN_20, todo=C.TODO_20, check=C.CHECK_20, solution=C.SOLUTION_20 + "\n\n\n" + C.CHECK_20),

    Ex("B10.21", "🏆", 3, 40, "Défi : la table d'entraînement d'un modèle de churn, sans fuite, AUC de test ≥ 0,78",
       "construire de bout en bout une table d'entraînement datée, sans fuite, et un modèle qui bat la référence.",
       "Ex B10.16, B10.17 · ch. 15 (Pipeline) · ch. 29 (découpage par le temps) · fiche §210.6", tracks="C",
       body=r"""**L'objectif** : une AUC de test d'au moins **0,78**, sur les clients actifs des 1er février, 1er mars et 1er avril 2026, avec un modèle appris sur les instantanés mensuels du 1er juin au 1er décembre 2025 (`TRAIN_DATES_21`, `TEST_DATES_21`). Les cinq features de `point_in_time_features` et une régression logistique donnent ≈ 0,77 : il te faut d'autres features **datées**.

**Le contrat** :
- `FEATURES_21` : la liste des colonnes de features que ton modèle utilise ;
- `build_table_21(conn, dates)` rend un DataFrame, une ligne par (date, client actif à cette date), dans l'ordre des dates puis des `customer_id` : les colonnes `as_of`, `customer_id`, chaque colonne de `FEATURES_21` (calculée avec les seules lignes datées avant `as_of`) et `churned` (de `sqldata.churn_labels`) ; si tu gardes des colonnes de `point_in_time_features`, garde leurs noms ;
- `fit_21(table)` rend un modèle scikit-learn ajusté sur `table[FEATURES_21]` et `table["churned"]`, qui a `predict_proba`.

La cellule de vérification construit tes deux tables, vérifie leurs lignes et leurs labels, compare au 1er mars 2026 les colonnes que tu as gardées de `point_in_time_features`, puis **mélange l'avenir** d'une copie de la base à deux dates (`sqldata.shuffle_future`) : aucune de tes features ne doit bouger. Enfin elle apprend ton modèle et mesure l'AUC de test ; en cas d'échec, un bilan dit où chercher. Une règle d'honneur : ne choisis pas tes features en regardant l'AUC de test (fais-le sur une date de validation de 2025, par exemple le 1er décembre).

Dans tes notes : quelles features t'ont fait gagner, et pourquoi (pense à ce que fait un client dans les semaines qui précèdent son départ) ? Quelle feature as-tu essayée que le contrôle de l'avenir mélangé a refusée ? Quel écart sépare l'AUC d'entraînement de celle de test, et que dit-il ?""",
       given=C.GIVEN_21, todo=C.TODO_21, check=C.CHECK_21, solution=C.SOLUTION_21 + "\n\n\n" + C.CHECK_21),
])

PARTS = [PART_A, PART_B, PART_C, PART_D]
