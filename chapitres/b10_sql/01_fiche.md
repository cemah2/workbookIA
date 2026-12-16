# B10 · SQL et la donnée avant le modèle — fiche de cours

> **Ce que tu sauras faire.** En entreprise, les données d'un modèle ne sont pas dans un CSV : elles vivent dans des **tables**, et c'est une **requête SQL** qui fabrique le jeu d'entraînement. Tu sauras lire un schéma, écrire les requêtes de lecture, de jointure et de fenêtre qui reviennent tous les jours, passer de pandas à SQL et retour, et surtout construire une table d'entraînement **datée sans fuite** : chaque feature calculée avec ce qu'on savait à la date de la prédiction, jamais avec l'avenir.

| | |
|---|---|
| **Livre** | — (chapitre propre au workbook : cette fiche est le cours ; sections 210.1 à 210.7, 210 = bonus B10) |
| **Temps total estimé** | ≈ 8,4 h : la fiche ≈ 50 min (ses ✋ et ses mini-exemples compris), exercices ≈ 7,2 h, 16 flashcards ≈ 0,5 h ; parcours rapide ≈ 5,3 h |
| **Prérequis** | 0A (pandas : `groupby`, `merge`, valeurs manquantes) · ch. 3 (AUC) · ch. 12 (fuite par le prétraitement) · ch. 15 (`Pipeline`, régression logistique) · ch. 29 (fuite par le temps, audit d'un dataset) |
| **Fichiers du chapitre** | `02_exercices.md` (quiz, rappels, papier, réflexion, entretien) · `03_notebook.ipynb` · `04_indices.md` · `05_solutions.md` et `05_solutions.ipynb` · `06_mes_reponses.md` · `flashcards.csv` |
| **mylearn** | `sqltools.py` : `query_df` (une requête de lecture en DataFrame), `table_profile` (le profil d'une table), `point_in_time_features` (les features d'un client à une date) |

**Dans l'ordre 2026** : ce chapitre vient juste après le ch. 29 (les datasets et la fuite par le temps), dont il prolonge l'audit, et ne demande que la partie III et ce ch. 29 ; ensuite vient le bonus B9 (mesurer sans se mentir). Il prépare la collecte des données de ton projet final et les questions SQL d'un entretien de data analyst ou de data scientist. Tout tourne dans le notebook avec `sqlite3`, de la bibliothèque standard : ni serveur ni installation.

## Feuille de route

**Objectif en une phrase :** écrire les requêtes qui lisent, combinent et résument des tables, puis en tirer une table d'entraînement dont aucune feature ne regarde l'avenir. **Temps :** ≈ 8,4 h, soit 3 séances de 2 h 30 à 3 h ; parcours rapide ≈ 5,3 h.

1. ☐ **Lis** 210.1 et 210.2 (réponds à chaque ✋ avant de déplier) → quiz Q1 à Q3 → ✏️ B10.1 → **notebook** B10.8 à B10.10 (premières requêtes, les NULL, ta librairie).
2. ☐ **Lis** 210.3 et 210.4 → quiz Q4 → ✏️ B10.2 et B10.3 → **notebook** B10.11 à B10.13 (jointures, requêtes fautives, fenêtres).
3. ☐ **Lis** 210.5 et 210.6 (regarde l'animation de la jointure qui regarde l'avenir) → rappels R1 à R3 → ✏️ B10.4, 🗣️ B10.6, ⚖️ B10.7 → **notebook** B10.14 à B10.17.
4. ☐ **Lis** 210.7 → quiz Q5 → 🧮 B10.5 → **notebook** B10.18 à B10.21 (plans d'exécution, classiques d'entretien, tests, défi), puis la **partie 0** en fin de notebook : reporte tes réponses courtes.
5. ☐ **Entretien** B10.E1 à B10.E3 à voix haute, une minute chacune.
6. ☐ **Flashcards** : 10 minutes par jour jusqu'au bonus B9.

Si tu bloques : 15 minutes, puis `04_indices.md`, un niveau à la fois. Les encadrés repliés se sautent sans dommage.

<details>
<summary>Quel exercice pour quelle section, et ce que lit chaque parcours</summary>

| Section | Quiz 🧠 et rappels 🔁 | Papier ✏️ 🧮 et réflexion | Notebook | Entretien 💼 |
|---|---|---|---|---|
| 210.1 Le modèle relationnel | Q1 | | B10.8 | |
| 210.2 Lire une table | Q2, Q3 | B10.1 | B10.8, B10.9, B10.12 | E1 |
| 210.3 Combiner | Q3, Q4 | B10.2 | B10.11, B10.12 | E1 |
| 210.4 Fenêtres | Q4 | B10.3 | B10.13, B10.19 | E1, E2 |
| 210.5 pandas ↔ SQL | Q5, R3 | | B10.10, B10.14 | |
| 210.6 Sans fuite | Q5, R1, R2 | B10.4, B10.6, B10.7 | B10.15, B10.16, B10.17, B10.21 | E3 |
| 210.7 Hygiène et entretien | Q5 | B10.5, B10.7 | B10.10, B10.18, B10.19, B10.20 | E2 |

Tous les parcours lisent la fiche en entier : ses sept sections sont marquées ⏩. **Parcours rapide** : les cinq quiz, les trois rappels, ✏️ B10.1 et B10.4, 🗣️ B10.6, ⚖️ B10.7 ; dans le notebook B10.8, B10.9, B10.11, B10.13, B10.15, B10.16 et B10.19 ; les trois entretiens. **Parcours maths** : les ✏️ B10.1 à B10.4 et 🧮 B10.5, puis B10.9, B10.15 à B10.17. **Parcours code** : tout le notebook (B10.8 à B10.21). La liste exacte est dans `docs/PARCOURS.md`.

**Le notebook** ouvre une **copie en mémoire** de la base du chapitre (`data/sql/workbook.sqlite`, 1,8 Mo, versionnée) : tu peux y écrire, le fichier ne change jamais. Chaque requête que tu écris est un texte rangé dans une variable (`Q8A = """SELECT …"""`) ; la cellule de vérification en lit quelques nombres, puis compare **tout** le résultat à un calcul en pandas. Écris tes réponses papier dans `mon_travail/b10_sql/06_mes_reponses.md`.

</details>

## Objectifs d'apprentissage

À la fin de ce chapitre, tu sais :
1. **Lire** un schéma relationnel (tables, clés primaires et étrangères) et **écrire** des requêtes `SELECT`, `WHERE`, `ORDER BY`, `GROUP BY` et `HAVING`.
2. **Prévoir** ce que les `NULL` font à un filtre, à un comptage et à une moyenne.
3. **Choisir** la bonne jointure (interne, à gauche, anti-jointure), **compter** les lignes qu'elle produit, et **nommer** les étapes d'une requête avec `WITH`.
4. **Calculer** des fenêtres (`ROW_NUMBER`, `LAG`, moyennes glissantes) pour le dernier événement d'un client et les séries.
5. **Passer** de pandas à SQL et retour (`read_sql_query`, `to_sql`, paramètres) et **décider** où faire chaque calcul.
6. **Construire** une table d'entraînement datée sans fuite, et **mesurer** ce que coûte une jointure qui regarde l'avenir.
7. **Diagnostiquer** une requête lente avec `EXPLAIN QUERY PLAN` et un index, et **écrire** les requêtes classiques d'entretien.

> 🎯 **Où tu vas t'en servir**
> - **Mini-projet :** ton projet final : si tes données viennent d'une base (ou d'un export de plusieurs tables), ta table d'entraînement se construit comme au 🏆 B10.21, avec `point_in_time_features` et le contrôle de l'avenir mélangé.
> - **Entretien :** « WHERE ou HAVING ? jointure ou fenêtre ? » (💼 B10.E1), « le dernier achat de chaque client, le top 3 par catégorie » (B10.E2), « comment construis-tu un jeu d'entraînement daté sans fuite ? » (B10.E3).
> - **Métier :** la première tâche d'un data scientist qui arrive dans une équipe : extraire les bonnes lignes des bonnes tables, à la bonne date, avant de penser au modèle.
> - **Ce que tu sauras montrer :** une requête qui fabrique une table d'entraînement de churn, testée, et la preuve chiffrée qu'aucune feature ne lit l'avenir.
> - **Si tu n'as que 20 minutes ce soir :** 🧠 B10.Q2 et B10.Q3, ✏️ B10.1, les dix premières flashcards.

## L'essentiel en 10 lignes

1. Une base **relationnelle** range les données en **tables** ; une **clé primaire** identifie chaque ligne, une **clé étrangère** désigne une ligne d'une autre table.
2. Une requête se lit dans l'ordre où elle s'**exécute** : `FROM` → `WHERE` → `GROUP BY` → `HAVING` → `SELECT` → `ORDER BY` → `LIMIT`.
3. `WHERE` filtre des **lignes**, `HAVING` filtre des **groupes** ; sans `ORDER BY`, aucun ordre n'est garanti.
4. `NULL` veut dire « inconnu » : toute comparaison avec lui donne `NULL`, et `WHERE` ne garde que le **vrai** ; `COUNT(col)` et `AVG` ignorent les `NULL`.
5. Une **jointure interne** garde les couples qui se correspondent, une **jointure à gauche** garde toute la table de gauche ; l'**anti-jointure** garde ce qui n'a pas de correspondant. Une jointure peut **multiplier** les lignes.
6. `WITH` nomme les étapes d'une requête (**CTE**) ; une **fenêtre** calcule sur un groupe **sans** réduire les lignes (`ROW_NUMBER`, `LAG`, moyenne glissante).
7. Entre pandas et SQL, les **paramètres** passent à la base, jamais collés dans le texte ; on filtre et on agrège là où sont les données.
8. Une feature a une **date** : elle ne lit que le passé `[t − w, t)`, et le label lit l'avenir `[t, t + h)` ; une jointure sans `< t` **regarde l'avenir**.
9. Une fuite gonfle le score hors ligne et le dégrade en production ; on la **prouve** absente en mélangeant l'avenir : les features ne doivent pas bouger.
10. Un **index** transforme un `SCAN` en `SEARCH` ; doublons, top-k par groupe et rétention par cohorte sont les classiques d'**entretien**.

![Quatre tables de la boutique : customers, orders, products et events, chacune avec sa clé primaire (PK) ; des flèches partent des clés étrangères (FK) de orders vers customers et products, et de events vers customers ; à droite, trois tables des fils rouges : penguins, california et lines](figures/schema_boutique.png)

*À regarder : la carte du chapitre. Chaque flèche est une clé étrangère qui pointe vers une clé primaire : c'est le chemin que suit une jointure. Les mentions « NULL ? » sont les colonnes qui peuvent être vides, que les requêtes devront traiter.*

<details>
<summary>📐 Conventions de la fiche (les lettres des formules)</summary>

En 210.3, $n_A(k)$ est le nombre de lignes de la table $A$ dont la clé vaut $k$. En 210.6, $t$ est la **date de référence** (`as_of` dans le code), $w$ la longueur de la fenêtre des features (90 jours dans le notebook) et $h$ l'horizon du label (60 jours). En 210.7, $N$ est un nombre de lignes et $f$ le nombre de clés par page d'un index. **Écarts au §6** : $n_A(k)$ compte des lignes d'une table, pas des exemples d'entraînement ; $h$ n'est pas une couche cachée.

</details>

---

## 210.1 · Le modèle relationnel en une page : tables, lignes, types, clés primaires et étrangères, schéma ⏩

### Une table, des lignes, des colonnes

Une **table** ressemble à un DataFrame : des **lignes** (une par client, par commande…) et des **colonnes** typées (`INTEGER`, `REAL`, `TEXT`). Deux différences comptent. D'abord, une table n'a **pas d'ordre** : les lignes sortent dans l'ordre que la base trouve commode, sauf si la requête demande un `ORDER BY`. Ensuite, une cellule contient **une** valeur, jamais une liste : une commande de trois produits devient trois lignes d'une table de lignes de commande, pas une colonne `products = [3, 7, 9]`.

Une **base relationnelle** est un ensemble de tables reliées entre elles. Le modèle date d'un article d'E. F. Codd (1970) ; SQL, le langage pour l'interroger, des années 1970 aussi. Il n'a pas bougé depuis sur l'essentiel : ce que tu écris ici sur SQLite s'écrit presque à l'identique sur PostgreSQL, BigQuery ou Snowflake.

### Clés primaires et clés étrangères

> ✋ **Arrête-toi — une clé** — Dans une table d'élèves, pourquoi le nom n'est-il pas une bonne clé primaire, alors que le numéro d'élève l'est ?
> Écris ta réponse avant de lire la suite.
>
> <details><summary>Réponse</summary>
>
> Deux élèves peuvent porter le même nom, et un nom peut changer. Une clé primaire doit être unique et stable : un numéro attribué une fois pour toutes l'est.
>
> </details>

Une **clé primaire** (*primary key*, PK) identifie chaque ligne : deux lignes ne peuvent pas avoir la même. Une **clé étrangère** (*foreign key*, FK) est une colonne qui contient la clé primaire d'une **autre** table : `orders.customer_id` désigne le client de la commande. Le lien se lit dans les deux sens : un client a **plusieurs** commandes, une commande a **un** client (un lien « un-à-plusieurs »). Un client sans commande existe, une commande sans client est une **orpheline**, une erreur de données. Avec `PRAGMA foreign_keys = ON` (que le workbook active), SQLite refuse d'insérer une commande dont le client n'existe pas.

Le **schéma** est la liste des tables, de leurs colonnes, de leurs types et de leurs clés : c'est la carte ci-dessus. La boutique du notebook a quatre tables : `customers` (600 clients inscrits de janvier 2025 à avril 2026), `products` (26 produits d'une papeterie), `orders` (une ligne par commande, de janvier 2025 à juin 2026, avec un `status` : `'paid'`, `'cancelled'` ou `'refunded'`) et `events` (visites, paniers et tickets du support). Ses défauts sont voulus : des commandes et des visites saisies deux fois, des pays et des années de naissance manquants. On les retrouvera.

En SQLite, une table se lit avec `PRAGMA table_info(nom)` (le schéma) et `sqlite_master` (la liste des tables) ; en Python, `sqlite3.connect(chemin)` ouvre une base, `conn.execute(requête)` l'interroge.

```python
import sqlite3
conn = sqlite3.connect(":memory:")          # une base vide, en mémoire
conn.executescript("""CREATE TABLE villes (ville_id INTEGER PRIMARY KEY, nom TEXT NOT NULL);
                      INSERT INTO villes VALUES (1, 'Nantes'), (2, 'Brest');""")
conn.execute("SELECT nom FROM villes WHERE ville_id = 2").fetchall()     # [('Brest',)]
```

---

## 210.2 · Lire une table : SELECT, WHERE, ORDER BY, LIMIT ; agrégats, GROUP BY, HAVING ; les NULL ⏩

### Lire, filtrer, trier

```sql
SELECT nom, prix * 1.2 AS prix_ttc       -- les colonnes, et des calculs nommés par AS
FROM catalogue                           -- la table
WHERE stock > 0 AND prix < 50            -- les lignes gardées
ORDER BY prix_ttc DESC, nom              -- l'ordre : prix décroissant, puis nom
LIMIT 10                                 -- les dix premières
```

`WHERE` accepte `=`, `<>` (ou `!=`), `<`, `>=`, `AND`, `OR`, `NOT`, `IN ('a', 'b')`, `BETWEEN 2 AND 5`, `LIKE 'Car%'` (`%` : n'importe quelle suite de caractères ; dans SQLite, `LIKE` ne distingue pas les majuscules des minuscules pour les lettres ASCII). `ORDER BY` trie par une ou plusieurs colonnes, `DESC` pour l'ordre décroissant ; deux lignes égales sur toutes les clés de tri sortent dans un ordre quelconque, d'où une seconde clé (souvent l'identifiant) quand l'ordre compte.

### Grouper et filtrer les groupes

Un **agrégat** résume plusieurs lignes en une valeur : `COUNT(*)`, `SUM`, `AVG`, `MIN`, `MAX`. Avec `GROUP BY`, il se calcule **par groupe** :

```sql
SELECT rayon, COUNT(*) AS n, AVG(prix) AS prix_moyen
FROM catalogue
WHERE stock > 0                 -- d'abord les lignes
GROUP BY rayon                  -- puis les groupes
HAVING COUNT(*) >= 3            -- puis le filtre sur les groupes
ORDER BY prix_moyen DESC
```

> ✋ **Arrête-toi — WHERE ou HAVING** — Tu veux les rayons dont le prix moyen dépasse 20 €. Peux-tu écrire `WHERE AVG(prix) > 20` ? Pourquoi ?
> Écris ta réponse avant de lire la suite.
>
> <details><summary>Réponse</summary>
>
> Non : `WHERE` s'exécute avant le regroupement, quand aucune moyenne n'existe encore (SQLite répond « misuse of aggregate »). Le filtre sur un agrégat va dans `HAVING AVG(prix) > 20`.
>
> </details>

### L'ordre logique

Une requête s'écrit `SELECT … FROM … WHERE …`, mais s'**exécute** dans un autre ordre : `FROM` (la table, et les jointures) → `WHERE` (les lignes) → `GROUP BY` (les groupes) → `HAVING` (les groupes gardés) → `SELECT` (les colonnes calculées) → `ORDER BY` → `LIMIT`. Tout découle de là : `WHERE` ne voit pas les agrégats, `HAVING` ne voit que les groupes déjà filtrés par `WHERE`, `ORDER BY` connaît les alias du `SELECT`. Chaque colonne du `SELECT` d'une requête groupée est soit une colonne du `GROUP BY`, soit un agrégat (SQLite tolère les autres, mais rend alors une valeur prise au hasard dans le groupe : ne t'y fie pas).

![À gauche, la requête groupée comme on l'écrit, de SELECT à LIMIT ; à droite, l'ordre où elle s'exécute, de FROM à LIMIT ; les flèches se croisent, SELECT passe de la première ligne à la cinquième étape](figures/ordre_logique.png)

*À regarder : la flèche orange. `SELECT` s'écrit en premier et s'exécute presque en dernier ; chaque clause ne voit que ce que les étapes d'avant ont produit.*

### Les NULL

`NULL` ne veut pas dire zéro ni chaîne vide : il veut dire **inconnu**. SQL suit une logique à **trois valeurs** : vrai, faux et inconnu. Toute comparaison avec `NULL` est inconnue, `NULL = NULL` compris, et `WHERE` ne garde que les lignes où la condition est **vraie**. D'où trois règles :

- pour tester l'absence, `IS NULL` et `IS NOT NULL`, jamais `= NULL` ;
- `COUNT(*)` compte les lignes, `COUNT(col)` les valeurs présentes, `COUNT(DISTINCT col)` les valeurs distinctes présentes ;
- `SUM`, `AVG`, `MIN`, `MAX` ignorent les `NULL` : `AVG` divise par le nombre de valeurs **présentes**.

`COALESCE(col, valeur)` remplace un `NULL` par une valeur ; c'est un choix, qui change les moyennes, à écrire en connaissance de cause.

> ✋ **Arrête-toi — trois notes** — Une colonne `note` vaut 12, `NULL` et 16. Que valent `COUNT(*)`, `COUNT(note)` et `AVG(note)` ?
> Écris ta réponse avant de lire la suite.
>
> <details><summary>Réponse</summary>
>
> 3, 2 et 14 : `AVG` divise la somme 28 par les deux notes présentes, pas par trois lignes.
>
> </details>

> 🔗 **Lien avec le ch. 0A** — pandas fait les mêmes choix sur ses `NaN` : `mean()` et `count()` les ignorent. Mais `groupby` les traite autrement que `GROUP BY` : le 🔮 B10.9 te le fera mesurer.

---

## 210.3 · Combiner : jointures (INNER, LEFT, anti-jointure), sous-requêtes et CTE (WITH) ⏩

### Trois jointures

Une **jointure** met côte à côte les lignes de deux tables qui se correspondent selon une condition, en général une clé étrangère égale à une clé primaire : `ON o.customer_id = c.customer_id`.

![Une table de quatre clients (10 à 13) et une de quatre commandes (clients 10, 10, 11 et 15) ; JOIN rend trois lignes, LEFT JOIN cinq (les clients 12 et 13 complétés par NULL), l'anti-jointure deux (les clients 12 et 13)](figures/jointures.png)

*À regarder : la commande 104, dont le client 15 n'existe pas, disparaît de toutes les jointures qui partent des clients ; le client 10, qui a deux commandes, apparaît deux fois.*

- **`JOIN`** (jointure interne, `INNER JOIN`) : une ligne par **couple** de lignes qui se correspondent. Ce qui n'a pas de correspondant disparaît, des deux côtés.
- **`LEFT JOIN`** (jointure à gauche) : toutes les lignes de la table de gauche ; celles qui n'ont pas de correspondant gardent une ligne, complétée par des `NULL`.
- **L'anti-jointure** : les lignes de gauche **sans** correspondant. SQL n'a pas de mot pour elle ; on l'écrit `LEFT JOIN … WHERE droite.cle IS NULL`, ou `WHERE NOT EXISTS (SELECT 1 FROM … WHERE …)`.

Le nombre de lignes se calcule clé par clé : si la clé $k$ apparaît $n_A(k)$ fois à gauche et $n_B(k)$ fois à droite, la jointure interne donne

$$\text{lignes}(A \bowtie B) = \sum_k n_A(k) \cdot n_B(k), \qquad \text{lignes}(A ⟕ B) = \sum_k n_A(k) \cdot \max\big(n_B(k), 1\big).$$

> ✋ **Arrête-toi — deux jointures d'un coup** — Un client a 4 commandes et 3 tickets. Tu joins `customers`, `orders` et `events` sur `customer_id`, puis tu fais `COUNT(*)` par client. Combien obtiens-tu pour lui ?
> Écris ta réponse avant de lire la suite.
>
> <details><summary>Réponse</summary>
>
> 12 : chaque commande rencontre chaque ticket. Pour compter les deux, on agrège chaque table à part (une CTE par table), puis on joint les deux résumés.
>
> </details>

Deux pièges reviennent sans cesse. **La jointure qui multiplie** : joindre deux tables « plusieurs » sur la même clé fait le produit des lignes, et un `SUM` ou un `COUNT` après la jointure compte des doublons. **La jointure à gauche annulée** : une condition sur la table de droite écrite dans `WHERE` (`WHERE o.status = 'paid'`) retire les lignes complétées par `NULL`, car `NULL = 'paid'` n'est pas vrai ; la jointure à gauche redevient interne sans prévenir. La condition va dans `ON` : `LEFT JOIN orders AS o ON o.customer_id = c.customer_id AND o.status = 'paid'`.

### Sous-requêtes et CTE

Une **sous-requête** est une requête dans une requête : `WHERE prix > (SELECT AVG(prix) FROM catalogue)`. Quand elles s'empilent, on les nomme avec `WITH` : une **CTE** (*common table expression*) est une sous-requête nommée, qui n'existe que le temps de la requête.

```sql
WITH par_rayon AS (                        -- étape 1 : un résumé par rayon
    SELECT rayon, AVG(prix) AS prix_moyen FROM catalogue GROUP BY rayon
)
SELECT c.nom, c.prix, r.prix_moyen         -- étape 2 : chaque article face à son rayon
FROM catalogue AS c
JOIN par_rayon AS r ON r.rayon = c.rayon
WHERE c.prix > 2 * r.prix_moyen
```

Une CTE ne rend pas une requête plus rapide par nature ; elle la rend **lisible**, étape par étape, comme des fonctions bien nommées. C'est la forme qu'on attend en entretien.

---

## 210.4 · Fenêtres : ROW_NUMBER, LAG, moyennes glissantes ; le dernier événement par client ⏩

### Une fenêtre garde les lignes

Un `GROUP BY` résume chaque groupe en **une** ligne. Une **fonction de fenêtre** calcule sur le groupe de chaque ligne, mais **garde toutes les lignes** : on peut afficher, sur chaque commande, le total du client, son rang ou la commande précédente.

![Sept achats de deux clients X et Y : à gauche la table, au milieu GROUP BY client qui la réduit à deux lignes de sommes, à droite une fenêtre qui garde les sept lignes et ajoute le cumul par client et la date de l'achat précédent (LAG), NULL à la première ligne de chaque client](figures/fenetre_vs_groupby.png)

*À regarder : le cumul repart à zéro au premier achat de Y, et `LAG` vaut `NULL` à la première ligne de chaque client : `PARTITION BY` sépare les clients.*

```sql
SELECT customer_id, ordered_at,
       ROW_NUMBER() OVER (PARTITION BY customer_id ORDER BY ordered_at DESC) AS rang,
       LAG(ordered_at) OVER (PARTITION BY customer_id ORDER BY ordered_at) AS precedente,
       SUM(amount) OVER (PARTITION BY customer_id ORDER BY ordered_at) AS cumul
FROM achats
```

La clause `OVER (…)` décrit la fenêtre : `PARTITION BY` coupe les lignes en groupes (sans `PARTITION BY`, toute la table forme un seul groupe), `ORDER BY` les range dans chaque groupe. Les fonctions les plus utiles :

- `ROW_NUMBER()` numérote 1, 2, 3… ; `RANK()` donne le même rang aux ex æquo et saute les suivants (1, 1, 3) ; `DENSE_RANK()` ne saute pas (1, 1, 2) ;
- `LAG(col)` et `LEAD(col)` lisent la ligne précédente et la suivante (`NULL` au bord) ;
- les agrégats (`SUM`, `AVG`, `COUNT`) deviennent des fenêtres avec `OVER`.

> ✋ **Arrête-toi — un cumul sans le dire** — `SUM(x) OVER (PARTITION BY c ORDER BY d)` et `SUM(x) OVER (PARTITION BY c)` rendent-ils la même valeur sur chaque ligne ?
> Écris ta réponse avant de lire la suite.
>
> <details><summary>Réponse</summary>
>
> Non : avec `ORDER BY`, le cadre par défaut va du début du groupe à la ligne courante, ce qui donne un **cumul** ; sans `ORDER BY`, le cadre est tout le groupe, ce qui donne le **total** sur chaque ligne.
>
> </details>

### Le cadre : une moyenne glissante

Le **cadre** dit quelles lignes du groupe entrent dans le calcul : `ROWS BETWEEN 6 PRECEDING AND CURRENT ROW` prend la ligne courante et les six d'avant, ce qui fait une moyenne glissante sur sept **lignes**. Attention : sept lignes ne font sept **jours** que s'il y a une ligne par jour. Un jour sans vente n'a pas de ligne, et la fenêtre remonte alors plus loin dans le passé ; pour une vraie moyenne sur sept jours de calendrier, on complète d'abord les jours manquants (une table de dates) ou on écrit la condition sur les dates. SQLite accepte aussi `RANGE`, sur une valeur et non un nombre de lignes.

### Le dernier événement par client

C'est la requête la plus demandée en entretien : pour chaque client, sa **dernière** ligne (le dernier achat, le dernier événement). `GROUP BY customer_id` avec `MAX(event_at)` donne la date, mais pas le **reste** de la ligne (le type de l'événement, son montant). La fenêtre donne la ligne entière :

```sql
WITH classes AS (
    SELECT *, ROW_NUMBER() OVER (PARTITION BY customer_id ORDER BY event_at DESC, event_id DESC) AS rn
    FROM events
)
SELECT * FROM classes WHERE rn = 1
```

La seconde clé de tri (`event_id DESC`) départage deux événements à la même seconde : sans elle, le résultat change d'une exécution à l'autre. Pour le top 3 par catégorie, c'est la même forme avec `rn <= 3`.

---

## 210.5 · Le pont pandas ↔ SQL : read_sql, to_sql, paramètres ; quand faire quoi ⏩

### Lire et écrire

`pd.read_sql_query(requête, conn, params=…)` exécute une requête et rend un DataFrame ; `df.to_sql("nom", conn, index=False, if_exists="replace")` écrit un DataFrame dans une table (sans `if_exists`, une table qui existe déjà fait lever une erreur ; `"append"` ajoute des lignes). Une connexion `sqlite3` suffit ; pour une autre base (PostgreSQL…), pandas passe par SQLAlchemy.

| Question | SQL | pandas |
|---|---|---|
| filtrer | `WHERE prix > 10` | `df[df["prix"] > 10]` |
| grouper | `GROUP BY rayon` + `AVG(prix)` | `df.groupby("rayon")["prix"].mean()` |
| joindre | `LEFT JOIN … ON …` | `a.merge(b, on="k", how="left")` |
| dernière ligne par groupe | `ROW_NUMBER() … = 1` | `df.sort_values(…).groupby(…).tail(1)` |
| valeurs manquantes | `IS NULL`, `COALESCE` | `isna()`, `fillna` |

Les deux ne donnent pas toujours le même nombre : les valeurs manquantes n'y sont pas traitées de la même façon partout (le 🔮 B10.9 te le fait mesurer) ; `LIKE` de SQLite ignore la casse des lettres ASCII, `str.contains` la respecte ; une division de deux entiers est **entière** en SQLite (`7 / 2` vaut 3) et décimale en Python. Le 📦 B10.14 te fait trouver le deuxième écart.

### Des paramètres, jamais des f-strings

> ✋ **Arrête-toi — une apostrophe** — Tu écris `f"SELECT * FROM clients WHERE nom = '{nom}'"`, et un client s'appelle O'Brien. Que se passe-t-il ?
> Écris ta réponse avant de lire la suite.
>
> <details><summary>Réponse</summary>
>
> L'apostrophe ferme la chaîne SQL trop tôt : erreur de syntaxe au mieux. Au pire, un texte bien choisi ajoute sa propre condition, ou sa propre requête : c'est l'**injection SQL**.
>
> </details>

Une valeur passe **à part** du texte, par un paramètre : `?` avec un tuple, ou `:nom` avec un dictionnaire.

```python
pd.read_sql_query("SELECT * FROM clients WHERE pays = ? AND age >= ?", conn, params=("FR", 18))
pd.read_sql_query("SELECT * FROM clients WHERE pays = :pays", conn, params={"pays": "FR"})
```

La base reçoit la valeur comme une valeur, jamais comme du code. Deux pièges : `params=("FR")` est une chaîne, pas un tuple (il faut la virgule : `("FR",)`) ; et un **nom de table ou de colonne** ne peut pas être un paramètre : on le vérifie dans la liste des tables (`sqlite_master`) avant de l'écrire dans la requête, entre guillemets doubles. C'est ce que fait ton `table_profile` (🔨 B10.10).

### Quand faire quoi

Fais en SQL ce qui **réduit** les données (filtrer, joindre, agréger) : la base le fait là où sont les données, et seules quelques lignes voyagent jusqu'à Python. Fais en pandas ce qui demande Python ou de la souplesse : du nettoyage de texte, un graphique, un modèle. Sur 600 clients, les deux se valent ; sur 50 millions de commandes dans un entrepôt de données, rapatrier toute la table pour un `groupby` prend des minutes et de la mémoire, la même agrégation en SQL des secondes.

> 🕰️ **Mise à jour (2026) — SQL analytique en local** — **En 2018 :** pour du SQL, il fallait un serveur, ou SQLite sans fonctions de fenêtre (elles arrivent en septembre 2018, SQLite 3.25). · **Aujourd'hui :** SQLite 3.45 (celui de Colab et du workbook) a les fenêtres, `RIGHT` et `FULL OUTER JOIN` (depuis 3.39, 2022) ; **DuckDB** et **Polars** exécutent du SQL analytique sur des DataFrames et des fichiers Parquet, sans serveur. · **Faut-il quand même l'apprendre ?** Oui : le SQL standard de ce chapitre tourne tel quel sur DuckDB, PostgreSQL ou BigQuery. · *Source :* [notes de version de SQLite 3.39.0](https://sqlite.org/releaselog/3_39_0.html).

<details>
<summary>Détails et sources : versions de novembre 2026</summary>

- SQLite : fenêtres depuis la [3.25.0 (2018-09-15)](https://sqlite.org/releaselog/3_25_0.html), `RIGHT` et `FULL OUTER JOIN` depuis la [3.39.0 (2022-06-25)](https://sqlite.org/releaselog/3_39_0.html). Le runtime Colab du 2026-11-20 (Ubuntu 24.04) a `libsqlite3` 3.45.1, comme l'environnement local du workbook (`sqlite3.sqlite_version`).
- pandas 2.2 : `read_sql_query` accepte une connexion SQLAlchemy, une chaîne de connexion ou une connexion `sqlite3` ; « If a DBAPI2 object, only sqlite3 is supported » ([documentation](https://pandas.pydata.org/pandas-docs/version/2.2/reference/api/pandas.read_sql_query.html)) ; les pilotes ADBC sont pris en charge depuis la 2.2.
- Colab a SQLAlchemy 2.1.9, DuckDB 1.3.2 et Polars 1.35.2 préinstallés (`pip-freeze.txt` de googlecolab/backend-info, 2026-11-20) ; aucun n'est dans `requirements.txt` : le chapitre n'en dépend pas.

</details>

---

## 210.6 · Un jeu d'entraînement sans fuite : features à une date (point-in-time), la jointure qui regarde l'avenir ⏩

### Une feature a une date

Un modèle de **churn** répond, à une date $t$, à la question : « ce client actif va-t-il partir ? ». Dans le notebook, un client est **actif** à $t$ s'il a acheté dans les 90 jours d'avant, et il **part** (`churned = 1`) s'il n'achète rien dans les 60 jours d'après. Le label lit donc l'**avenir** de $t$ ; les features, elles, ne doivent lire que son **passé** :

$$\text{features : } [\thinspace t - w,\ t\thinspace) \qquad\qquad \text{label : } [\thinspace t,\ t + h\thinspace)$$

avec $w$ = 90 jours et $h$ = 60 jours. Une feature calculée ainsi est **point-in-time** (« au moment donné ») : c'est la valeur qu'aurait vue le modèle s'il avait tourné ce jour-là. Pour avoir assez d'exemples, on prend plusieurs dates (des **instantanés** mensuels) : un même client apparaît une fois par date où il est actif, avec les features de cette date-là.

> ✋ **Arrête-toi — la bonne fenêtre** — La date de référence est le 1er juin. Une commande du 1er juin à 9 h entre-t-elle dans les features ? Et dans le label ?
> Écris ta réponse avant de lire la suite.
>
> <details><summary>Réponse</summary>
>
> Pas dans les features, dans le label : la fenêtre des features s'arrête **avant** minuit du 1er juin (`< '2026-06-01'`), celle du label commence à minuit.
>
> </details>

### Les dates sont du texte

SQLite n'a pas de type date : on range les dates en texte **ISO 8601** (`'2026-02-27 14:05:09'`), dont l'ordre alphabétique est l'ordre chronologique. `ordered_at < '2026-03-01'` garde donc tout ce qui précède minuit du 1er mars (`'2026-03-01 00:00:00'` est plus long, donc plus grand). Les fonctions `date(x)` (le jour), `date(x, '-90 days')`, `julianday(x)` (un nombre de jours, pour des écarts) et `strftime('%Y-%m', x)` (le mois) font le reste.

### La jointure qui regarde l'avenir

La fuite la plus courante d'un jeu d'entraînement tiré d'une base est une jointure à laquelle il manque `< t` :

```sql
-- honnête : le passé de chaque date
JOIN orders AS o ON o.customer_id = c.customer_id AND o.ordered_at >= :start AND o.ordered_at < :as_of
-- qui fuit : « depuis le début de la fenêtre », sans fin
JOIN orders AS o ON o.customer_id = c.customer_id AND o.ordered_at >= :start
```

La seconde compte les commandes **postérieures** à $t$, c'est-à-dire exactement ce que le label regarde : un client qui recommandera a un compte plus grand, et une « dernière commande » dans le futur, donc une récence négative. Le modèle apprend à lire la réponse.

![Trois clients, leurs commandes sur une année ; une date de référence glisse de mois en mois, avec la fenêtre des features (bleue) avant elle et celle du label (verte) après ; à droite, pour chaque client, le compte « à la date » et le compte « sans date », plus grand dès qu'une commande est dans le futur](figures/anim_jointure_avenir.gif)

*Regarde les points orange, l'avenir de la date de référence : le compte « sans date » les ajoute, et l'écart avec le compte honnête dit presque ce que le label va découvrir (il compte aussi les commandes d'après l'horizon). — [version fixe](figures/anim_jointure_avenir.png) · [pas à pas](figures/anim_jointure_avenir_pas.png) · à ton rythme dans le notebook (cellule 🎞️)*

> ✋ **Arrête-toi — le compte qui fuit** — Pour un client qui recommandera dans le mois qui suit la date de référence, le compte « sans date » est-il plus petit, égal ou plus grand que le compte honnête ? Et pour un client qui part ?
> Écris ta réponse avant de lire la suite.
>
> <details><summary>Réponse</summary>
>
> Plus grand pour celui qui recommandera, égal pour celui qui part et ne revient plus (il n'a pas de commande future) : l'écart entre les deux comptes **contient** le label.
>
> </details>

Le score hors ligne est donc trop beau ; ce qu'il devient en production, où l'avenir n'existe pas encore, le 🔮 B10.15 te le fait prédire puis mesurer. Le découpage par le temps du ch. 29 (entraînement en 2025, test en 2026) ne protège **pas** de cette fuite-là : elle est à l'intérieur de chaque ligne, pas entre les découpages.

### Prouver qu'il n'y a pas de fuite

On ne prouve pas une absence de fuite en relisant la requête ; on la **teste** : sur une copie de la base, on mélange tout ce qui est daté de $t$ ou après (on change les clients des commandes futures, on en retire, on en ajoute), puis on recalcule les features à $t$. Si une seule bouge, elle lit l'avenir. C'est le test de ta `point_in_time_features` (🔨 B10.16) et le contrôle du défi (🏆 B10.21). Deux règles complètent la méthode : un client n'entre qu'à partir de son inscription (`signup_date < t`), et les doublons se retirent **avant** de compter.

> 💼 **En entreprise** — Les équipes qui entraînent beaucoup de modèles rangent leurs features dans un **feature store** (Feast, Tecton, les plateformes des clouds) : chaque valeur y est horodatée, et une « jointure point-in-time » rend, pour chaque ligne d'entraînement, la dernière valeur connue **avant** sa date. C'est la requête de ce chapitre, industrialisée ; l'idée, et le test de l'avenir mélangé, restent les tiens. *Source :* [Feast, « Point-in-time joins »](https://docs.feast.dev/getting-started/concepts/point-in-time-joins).

---

## 210.7 · Hygiène et entretien : index, EXPLAIN QUERY PLAN, doublons, top-k par groupe, rétention par cohorte ⏩

### Index et EXPLAIN

Sans aide, une requête `WHERE customer_id = 42` lit **toute** la table : un `SCAN`. Un **index** est une copie triée d'une ou plusieurs colonnes, rangée en arbre (un B-tree), avec pour chaque valeur l'endroit de ses lignes : la base y descend en quelques pages, puis lit seulement les lignes trouvées, un `SEARCH`. `EXPLAIN QUERY PLAN` dit ce que la base va faire, sans exécuter la requête :

```sql
EXPLAIN QUERY PLAN SELECT * FROM orders WHERE customer_id = 42;
-- SCAN orders                                            (sans index)
CREATE INDEX idx_orders_customer ON orders (customer_id);
-- SEARCH orders USING INDEX idx_orders_customer (customer_id=?)
```

> ✋ **Arrête-toi — un arbre de pages** — Un index range 200 clés par page. Combien de pages faut-il lire pour descendre jusqu'à une clé parmi un million ?
> Écris ta réponse avant de lire la suite.
>
> <details><summary>Réponse</summary>
>
> Environ 3 : $200^2 = 40\ 000$ ne suffit pas, $200^3 = 8\ 000\ 000$ suffit. La profondeur grandit comme $\log_f N$, d'où sa vitesse.
>
> </details>

![La même recherche du client 42 dans une table inventée de 27 commandes : sans index, les 27 lignes sont lues ; avec un index, un arbre de clés triées à 3 clés par page, 3 pages sont lues, puis une seule ligne](figures/index_scan_search.png)

*À regarder : les cases orange, ce que la base lit. L'index ne change pas la table : il en garde une copie triée, où l'on descend au lieu de tout parcourir. Table inventée.*

Un index sur `(customer_id, ordered_at)` sert aussi à `WHERE customer_id = 42 AND ordered_at >= '2026-01-01'` (les deux colonnes, dans cet ordre) ; il ne sert **pas** à une condition qui enveloppe la colonne dans une fonction (`WHERE date(ordered_at) = …`, `substr(…)`), ni à un `LIKE '%…'` : la base devrait calculer la fonction sur chaque ligne. Chaque index a un prix : il prend de la place et ralentit chaque `INSERT` ou `UPDATE`, qui doit le tenir à jour. On en crée pour les colonnes souvent filtrées ou jointes, pas partout.

### Doublons et profil

Avant tout modèle, on fait le **profil** d'une table : combien de lignes, de `NULL` par colonne, de valeurs distinctes, de doublons. Un doublon se cherche **sur les colonnes qui le définissent** : deux commandes saisies deux fois ont des `order_id` différents, donc aucune ligne n'est un doublon complet ; sur (client, produit, date et heure), elles le sont.

```sql
SELECT customer_id, product_id, ordered_at, COUNT(*) AS n
FROM orders GROUP BY customer_id, product_id, ordered_at HAVING COUNT(*) > 1
```

On les retire avec `SELECT DISTINCT` sur les colonnes qui comptent, ou en gardant `ROW_NUMBER() … = 1` dans chaque groupe.

### Trois requêtes d'entretien

1. **Les doublons** : `GROUP BY` sur les colonnes qui les définissent, `HAVING COUNT(*) > 1` ; on dit combien de lignes sont **en trop** (la somme des $n - 1$), pas seulement combien de groupes.
2. **Le top-k par groupe** : `ROW_NUMBER() OVER (PARTITION BY groupe ORDER BY mesure DESC, id)` dans une CTE, puis `WHERE rn <= k` ; `RANK` si les ex æquo doivent tous passer.
3. **La rétention par cohorte** : la **cohorte** d'un client est le mois de son inscription ; sa rétention au mois $k$ est la part des clients de la cohorte encore actifs $k$ mois plus tard,

$$\text{rétention}(c, k) = \frac{\sharp\lbrace\text{clients de la cohorte } c \text{ actifs au mois } k\rbrace}{\sharp\lbrace\text{clients de la cohorte } c\rbrace}.$$

Le mois d'écart se calcule sur l'année et le mois (`12 × année + mois`), jamais en divisant des jours par 30. Lue en heatmap (cohortes en lignes, mois en colonnes), elle dit si les clients récents restent mieux que les anciens.

### Tester une requête

Une requête qui fabrique des données d'entraînement est du **code** : elle vit dans un fichier `.sql` versionné, et des tests la protègent, comme une fonction (B7 si tu l'as fait). Un bon test construit une base **minuscule** à la main (trois clients, cinq commandes), où chaque ligne vise un cas : la commande annulée, celle de minuit pile, celle juste avant la fenêtre, le client qui commande deux fois. Une erreur classique n'a nulle part où se cacher dans quatre lignes ; elle a mille endroits dans la vraie base.

---

<details>
<summary>⚠️ Les pièges classiques (récapitulatif en dix lignes)</summary>

| Piège | Exemple | Ce qu'il faut faire |
|---|---|---|
| Comparer à `NULL` avec `=` | `WHERE pays = NULL` ne rend rien | `IS NULL`, `IS NOT NULL` |
| Croire qu'un `NULL` compte | `AVG(note)` « divisé par toutes les lignes » | `COUNT(col)` et `AVG` ignorent les `NULL` ; `COALESCE` si l'on veut 0 |
| Filtrer un agrégat dans `WHERE` | `WHERE COUNT(*) > 3` | `HAVING` |
| La jointure à gauche annulée | `LEFT JOIN … WHERE droite.col = …` | la condition dans `ON` |
| La jointure qui multiplie | `SUM` après la jointure de deux tables « plusieurs » | agréger chaque table dans une CTE, puis joindre |
| La division entière | `SUM(q) / COUNT(*)` sur des entiers | `AVG(q)`, ou `1.0 * SUM(q) / COUNT(*)` |
| Un ordre supposé | les lignes « sortent dans l'ordre d'insertion » | toujours un `ORDER BY`, avec une clé qui départage |
| Coller une valeur dans le SQL | `f"… WHERE nom = '{nom}'"` | des paramètres `?` ou `:nom` |
| La jointure qui regarde l'avenir | des features sans `< as_of` | une fenêtre `[t − w, t)`, et le test de l'avenir mélangé |
| Une fonction autour d'une colonne indexée | `WHERE date(ordered_at) = …` | une condition sur la colonne elle-même (`>=` et `<`) |

</details>

<details>
<summary>🔗 Liens avec les autres chapitres</summary>

- **Ch. 0A** : pandas, dont `groupby` et `merge` sont les cousins de `GROUP BY` et des jointures (avec leurs différences devant les valeurs manquantes).
- **Ch. 3** : l'AUC, qui mesure ici ce que vaut une feature seule et ce que gagne une fuite.
- **Ch. 12** : la fuite par le prétraitement ; ici, la fuite par la requête, qui lui ressemble : de l'information qu'on n'aura pas au moment de prédire.
- **Ch. 15** : le `Pipeline` du défi, et la validation croisée qui, pour des données datées, devient un découpage par le temps.
- **Ch. 29** : l'audit d'un dataset (doublons, manquants) et la fuite par le temps ; ce chapitre le prolonge à l'intérieur de chaque ligne.
- **Plus tard** : le bonus B9 demande si un score est vrai, côté statistiques ; B7 range une requête et ses tests dans un dépôt ; ton projet final peut partir d'une base.

</details>

<details>
<summary>📚 Pour aller plus loin — quatre lectures</summary>

- E. F. Codd, « [A Relational Model of Data for Large Shared Data Banks](https://dl.acm.org/doi/10.1145/362384.362685) », *Communications of the ACM*, 1970 : l'article qui fonde le modèle relationnel, onze pages encore lisibles.
- La documentation de SQLite : « [Window Functions](https://sqlite.org/windowfunctions.html) » et « [The SQLite Query Optimizer Overview](https://sqlite.org/optoverview.html) », pour les cadres et les index.
- La [documentation de pandas sur SQL](https://pandas.pydata.org/docs/user_guide/io.html#sql-queries) : `read_sql_query`, `to_sql`, les types.
- Feast, « [Point-in-time joins](https://docs.feast.dev/getting-started/concepts/point-in-time-joins) » : la jointure de 210.6 telle que la fait un feature store.

</details>
