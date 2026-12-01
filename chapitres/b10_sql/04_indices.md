# B10 · SQL et la donnée avant le modèle — indices

> **Mode d'emploi.** Cherche d'abord seul pendant 15 minutes. Si tu bloques, ouvre **l'indice 1** (la direction), cherche encore 5 minutes, puis l'indice 2 (la méthode), puis l'indice 3 (presque la solution). Ouvrir un indice n'est pas un échec : c'est ne pas chercher avant qui en est un. Note dans ton journal les exercices où tu as eu besoin de l'indice 3 : ce sont eux qu'il faudra refaire dans une semaine.

**Sommaire** : [🧠 Quiz](#quiz) · [🔁 Rappels](#rappels) · [✏️ 🧮 Papier-crayon](#papier) · [🗣️ ⚖️ Réflexion](#reflexion) · [💼 Entretien](#entretien) · [Notebook](#notebook)

<a id="quiz"></a>

## 🧠 Quiz

### B10.Q1 — Tables, clés primaires et clés étrangères : lire un schéma

<details><summary>Indice 1</summary>

Relis « Clés primaires et clés étrangères » (§210.1) et regarde la carte de la fiche.

</details>
<details><summary>Indice 2</summary>

Une clé étrangère est une colonne qui contient la clé primaire d'une autre table : sur la carte, chaque flèche en est une. Une clé primaire est unique ; une clé étrangère ne l'est pas forcément. Une cellule contient une valeur, jamais une liste.

</details>
<details><summary>Indice 3</summary>

a) Compte les flèches : celles qui partent de `orders`, puis celle qui part de `events`. Pour b) et c), laquelle des deux colonnes est une clé primaire ? Pour d), relis la dernière phrase de « Clés primaires et clés étrangères ». Pour e), combien de commandes un client peut-il avoir, combien de clients une commande ? Pour f), où range-t-on « plusieurs produits par commande » sans mettre de liste dans une cellule ?

</details>

### B10.Q2 — L'ordre dans lequel une requête s'exécute vraiment

<details><summary>Indice 1</summary>

Relis « L'ordre logique » (§210.2).

</details>
<details><summary>Indice 2</summary>

`FROM` → `WHERE` → `GROUP BY` → `HAVING` → `SELECT` → `ORDER BY` → `LIMIT`. Une clause ne voit que ce que les précédentes ont produit.

</details>
<details><summary>Indice 3</summary>

a) **B** : il faut d'abord une table pour filtrer ou choisir des colonnes. Pour b), au moment du `WHERE`, les groupes existent-ils ? Pour c), qui voit des lignes, qui voit des groupes ? Pour d), le `WHERE` a-t-il déjà retiré les mâles quand `HAVING` compte ? Pour e), `ORDER BY` vient-il avant ou après `SELECT` ? Pour f), qu'est-ce qui garantit un ordre en SQL ?

</details>

### B10.Q3 — NULL : COUNT, comparaisons et logique à trois valeurs

<details><summary>Indice 1</summary>

Relis « Les NULL » (§210.2).

</details>
<details><summary>Indice 2</summary>

`COUNT(*)` compte les lignes, `COUNT(x)` les valeurs présentes ; `AVG` divise par le nombre de valeurs présentes ; toute comparaison avec `NULL` est inconnue, et `WHERE` ne garde que le vrai ; `COALESCE` remplace d'abord les `NULL`.

</details>
<details><summary>Indice 3</summary>

a) **5** : cinq lignes, quelles que soient leurs valeurs. Pour b), combien de valeurs ne sont pas `NULL` ? Pour c), somme des valeurs présentes divisée par leur nombre. Pour d), que vaut `NULL <> 3` pour `WHERE` ? Pour e), comparer deux inconnus donne-t-il vrai, faux ou inconnu ? Pour f), remplace les `NULL` par 0, puis divise par cinq. Pour g), que rend `x = NULL` ?

</details>

### B10.Q4 — Jointures, sous-requêtes et fenêtres : laquelle pour quelle question ?

<details><summary>Indice 1</summary>

Relis « Trois jointures » (§210.3) et « Une fenêtre garde les lignes » (§210.4).

</details>
<details><summary>Indice 2</summary>

Demande-toi pour chaque question : une autre table est-elle nécessaire ? Faut-il garder ceux qui n'ont pas de correspondant, ou seulement eux ? Veut-on une ligne par groupe, ou garder chaque ligne avec une valeur tirée de ses voisines ?

</details>
<details><summary>Indice 3</summary>

a) **B** : tous les clients, même sans commande, donc une jointure à gauche (puis `COUNT(o.order_id)`). Pour b), on veut ceux qui n'ont **pas** de correspondant. Pour c), chaque commande a son produit dans une autre table. Pour d), la commande précédente est une ligne voisine de la même table. Pour e), tout est dans `orders`, une ligne par mois. Pour f), compare le nombre de lignes rendues. Pour g), que reste-t-il d'une CTE une fois la requête finie ?

</details>

### B10.Q5 — Point-in-time, index et EXPLAIN : vrai ou faux

<details><summary>Indice 1</summary>

Relis « Des paramètres, jamais des f-strings » (§210.5), « La jointure qui regarde l'avenir » (§210.6) et « Index et EXPLAIN » (§210.7).

</details>
<details><summary>Indice 2</summary>

Un paramètre voyage à part du texte. Une feature ne lit que le passé de sa date. Les dates ISO se comparent comme des chaînes. Un index range les valeurs d'une colonne, pas celles d'une fonction de cette colonne, et doit être tenu à jour.

</details>
<details><summary>Indice 3</summary>

a) **Faux** : la valeur est passée à SQLite à part, comme une valeur, jamais collée dans le texte. Pour b), les commandes postérieures au 1er mars sont-elles connues le 1er mars ? Pour c), compare `'2026-03-01 00:00:00'` et `'2026-03-01'` caractère par caractère. Pour d), lequel des deux mots veut dire « toute la table » ? Pour e), l'index range-t-il `substr(ordered_at, 1, 7)` ? Pour f), que doit faire la base à chaque `INSERT`, pour chaque index ?

</details>

<a id="rappels"></a>

## 🔁 Rappels

### B10.R1 — Ch. 29 : la fuite par le temps et le découpage chronologique

<details><summary>Indice 1</summary>

Relis la fuite par le temps du ch. 29 (§29.7) et §210.6.

</details>
<details><summary>Indice 2</summary>

Un jour de test entouré de jours d'entraînement est prédit par ses voisins, futurs compris. Ce qui fuit, c'est une information postérieure à la date de la ligne.

</details>
<details><summary>Indice 3</summary>

a) **B** : le modèle s'appuie sur le lendemain, que la production n'aura pas. Pour b), relis la règle du ch. 29. Pour c), lequel des trois outils garde l'ordre du temps ? Pour d), une feature de mars lit-elle quelque chose d'après mars ?

</details>

### B10.R2 — Ch. 12 : la fuite par le prétraitement : ce qui s'apprend sur l'entraînement seul

<details><summary>Indice 1</summary>

Relis la fuite par le prétraitement du ch. 12.

</details>
<details><summary>Indice 2</summary>

Tout ce qui **apprend** (une moyenne, un écart-type, une médiane) s'apprend sur l'entraînement seul, puis s'applique au reste ; un `Pipeline` le fait à chaque fold.

</details>
<details><summary>Indice 3</summary>

a) **B** : les lignes de test ont servi à calculer la moyenne. Pour b), que fait `cross_val_score` de chaque étape du `Pipeline`, à chaque fold ? Pour c), où apprend-on, où applique-t-on ?

</details>

### B10.R3 — Ch. 0A : pandas : groupby, merge et valeurs manquantes

<details><summary>Indice 1</summary>

Relis les agrégats et `merge` de pandas (0A), et le tableau de §210.5.

</details>
<details><summary>Indice 2</summary>

`mean()` et `count()` ignorent les `NaN` ; `merge` fait une jointure, interne par défaut, et multiplie les lignes de même clé ; `groupby` a un paramètre `dropna`, `True` par défaut.

</details>
<details><summary>Indice 3</summary>

a) **Vrai** : comme `AVG`, `mean()` ignore les valeurs manquantes. Pour b), que veut dire `how="left"` ? Pour c), chaque ligne de gauche rencontre chaque ligne de droite de même clé. Pour d), combien de valeurs sont présentes ? Pour e), essaie-le, ou lis la valeur par défaut de `dropna`.

</details>

<a id="papier"></a>

## ✏️ 🧮 Papier-crayon

### Ex B10.1 — Exécuter une requête à la main : WHERE, GROUP BY et HAVING sur dix lignes ✏️

<details><summary>Indice 1</summary>

Exécute dans l'ordre logique (§210.2) : d'abord `WHERE`, puis les groupes, puis `HAVING`, puis `ORDER BY`.

</details>
<details><summary>Indice 2</summary>

Raye les lignes que `WHERE` retire, regroupe celles qui restent par magasin ou par produit, calcule l'agrégat de chaque groupe, puis garde les groupes du `HAVING`. La quantité `NULL` de la ligne 4 : `NULL × 17` vaut `NULL`, et `SUM` et `AVG` l'ignorent.

</details>
<details><summary>Indice 3</summary>

a) Les prix au-dessus de 10 € sont 24 et 17 : lignes 2, 4, 5, 6, 7 et 10, soit **6**. Pour b), additionne quantité × prix des lignes de Paris, la ligne 4 comptant pour rien. Pour c), additionne les quantités présentes de Paris. Pour d), calcule la somme des quantités des trois magasins et compare-la à 6. Pour e), divise par le nombre de quantités **présentes** des jeux. Pour f), garde d'abord les quantités d'au moins 2, compte par magasin, puis range par ordre alphabétique.

</details>

### Ex B10.2 — Combien de lignes ? INNER, LEFT et anti-jointure avec des clés répétées et des NULL ✏️

<details><summary>Indice 1</summary>

Relis « Trois jointures » (§210.3) et sa formule clé par clé.

</details>
<details><summary>Indice 2</summary>

Fais un tableau : pour chaque client 1 à 6, son nombre de commandes $n_A$ et son nombre de tickets $n_T$. Une jointure interne additionne les produits ; une jointure à gauche remplace un 0 par 1 ; une commande au client `NULL` ou à un client inconnu ne trouve personne.

</details>
<details><summary>Indice 3</summary>

a) Commandes par client : 3 ; 1 ; 0 ; 2 ; 0 ; 0. La jointure interne en garde $3 + 1 + 2 = $ **6**. Pour b), remplace chaque 0 par 1 et additionne. Pour c), compte les clients à 0 commande. Pour d), la table de gauche est maintenant `commandes` : combien a-t-elle de lignes ? Pour e), additionne commandes × tickets, client par client. Pour f), le produit du client 4. Pour g), une jointure à gauche suivie d'un `WHERE` sur la droite : quelles lignes restent ?

</details>

### Ex B10.3 — Fenêtres à la main : ROW_NUMBER, LAG et moyenne glissante sur une frise ✏️

<details><summary>Indice 1</summary>

Relis « Une fenêtre garde les lignes » et « Le cadre » (§210.4).

</details>
<details><summary>Indice 2</summary>

Range d'abord les lignes de chaque client par jour (ou toute la table par jour, sans `PARTITION BY`). `LAG` lit la ligne d'avant dans le même groupe ; `ROWS BETWEEN 2 PRECEDING AND CURRENT ROW` prend au plus trois lignes, la courante comprise ; avec `ORDER BY`, une somme est un cumul.

</details>
<details><summary>Indice 3</summary>

a) Les achats de B par jour décroissant : 01-21 (50), 01-20 (30), 01-05 (10) ; le numéro 1 est le premier, soit **50**. Pour b), quelle est la ligne de A juste avant le 01-12 ? Pour c), y a-t-il une ligne de B avant la première ? Pour d), le 02-01 et les deux lignes de A qui le précèdent. Pour e), combien de lignes de A précèdent le 01-10 ? Pour f), range les sept lignes par jour, et prends la ligne de B du 01-05 et celles d'avant. Pour g), le cumul de A jusqu'au 01-12 compris.

</details>

### Ex B10.4 — Features à une date, à la main : la frise d'un client et la jointure qui regarde l'avenir ✏️

<details><summary>Indice 1</summary>

Relis « Une feature a une date » et « La jointure qui regarde l'avenir » (§210.6).

</details>
<details><summary>Indice 2</summary>

Trace la frise, la fenêtre $[$2025-12-01, 2026-03-01$)$ et l'horizon $[$2026-03-01, 2026-04-30$)$. Une commande du 1er mars à 8 h 10 est **après** minuit du 1er mars ; la commande annulée ne compte nulle part. La jointure qui fuit compte toutes les commandes payées et prend la plus récente de toute la table.

</details>
<details><summary>Indice 3</summary>

a) Du 20 novembre au 1er décembre : 11 jours ; puis décembre, janvier, février : 31 + 31 + 28 = 90 ; soit **101**. Pour b), garde les commandes payées entre le 1er décembre et le 1er mars exclu. Pour c), additionne leurs montants. Pour d), la dernière commande payée **avant** le 1er mars, et les jours jusqu'au 1er mars. Pour e), les tickets entre le 1er décembre et le 1er mars exclu. Pour f), une commande payée tombe-t-elle entre le 1er mars et le 30 avril ? Pour g), compte toutes les commandes payées. Pour h), $t$ moins la date de la commande la plus récente de toute la frise (attention au signe). Pour i), relis g) et h) : chacune dit-elle s'il y a une commande après $t$ ?

</details>

### Ex B10.5 — Fermi : un index sur 50 millions de commandes, combien de pages lues ? 🧮

<details><summary>Indice 1</summary>

Relis « Index et EXPLAIN » (§210.7) et son ✋ sur la profondeur.

</details>
<details><summary>Indice 2</summary>

Lignes par page = taille de la page / taille d'une ligne ; pages de la table = lignes / lignes par page. Profondeur de l'index = le plus petit $d$ tel que $250^d$ dépasse 50 millions. Un `SEARCH` lit la profondeur, puis une page par ligne trouvée (dispersées).

</details>
<details><summary>Indice 3</summary>

1. $4\,096 / 100 \approx 40$ lignes par page, donc $5 \times 10^7 / 40 \approx 1{,}25 \times 10^6$ pages, soit $1{,}25 \times 10^6 \times 4\,096 \approx 5$ Go. Pour 2, compare $250^3$ et $250^4$ à $5 \times 10^7$. Pour 3, additionne la profondeur et une page par commande du client. Pour 4, divise les octets par le débit continu pour le `SCAN`, les pages par le débit dispersé pour le `SEARCH`. Pour 5, combien de pages contiennent au moins une ligne cherchée quand 40 % des lignes le sont ?

</details>

<a id="reflexion"></a>

## 🗣️ ⚖️ Réflexion

### Ex B10.6 — Expliquer la jointure qui regarde l'avenir à un collègue, en cinq lignes 🗣️

<details><summary>Indice 1</summary>

Relis « La jointure qui regarde l'avenir » et « Prouver qu'il n'y a pas de fuite » (§210.6), et regarde l'animation.

</details>
<details><summary>Indice 2</summary>

Une ligne sur ce que compte sa feature, une sur ce qu'elle « sait » du label, une sur ce qu'elle vaudra le jour où le modèle servira, une sur le test qui le prouve, une sur la correction.

</details>
<details><summary>Indice 3</summary>

Commence par : « Ta feature compte aussi les commandes passées **après** la date où tu prédis : … ». Pour le test, pense à une copie de la base où l'on mélange tout ce qui est daté après $t$.

</details>

### Ex B10.7 — Une table de churn tirée de la base clients : finalité, minimisation, durée de conservation ⚖️

<details><summary>Indice 1</summary>

Pense aux principes du RGPD que le bonus B7 cite pour la journalisation : finalité, minimisation, durée de conservation, droits des personnes (si tu n'as pas fait B7, ces quatre mots suffisent).

</details>
<details><summary>Indice 2</summary>

Pour chaque colonne, demande-toi : le modèle en a-t-il besoin pour prédire le churn, et une remise décidée sur elle serait-elle juste ? Pour l'effacement, une ligne d'un instantané figé reste une donnée de la personne.

</details>
<details><summary>Indice 3</summary>

1. Le modèle n'a besoin que des dates et des montants des commandes, des comptes d'événements et de l'ancienneté ; un identifiant **pseudonymisé** remplace le nom et l'e-mail. Pour 2, pense à une variable de substitution et à une discrimination par l'âge. Pour 3, une durée écrite à l'avance et une procédure qui retire les lignes d'un client de tous les instantanés. Pour 4, la base légale, l'information des personnes, et la nécessité.

</details>

<a id="entretien"></a>

## 💼 Entretien

### B10.E1 — Quelle est la différence entre WHERE et HAVING, et entre une jointure et une fenêtre ?

<details><summary>Indice 1</summary>

Relis « L'ordre logique » (§210.2), « Trois jointures » (§210.3) et « Une fenêtre garde les lignes » (§210.4).

</details>
<details><summary>Indice 2</summary>

Lignes contre groupes ; ajouter des colonnes d'une autre table contre calculer sur les voisines d'une ligne en gardant toutes les lignes.

</details>
<details><summary>Indice 3</summary>

Structure : l'ordre logique en une phrase, `WHERE` et `HAVING` avec un exemple, puis la jointure (une autre table), le `GROUP BY` (une ligne par groupe) et la fenêtre (toutes les lignes, une valeur par groupe ou par voisinage), avec le dernier achat comme exemple.

</details>

### B10.E2 — Écris la requête du dernier achat de chaque client, puis celle du top 3 par catégorie

<details><summary>Indice 1</summary>

Relis « Le dernier événement par client » (§210.4) et « Trois requêtes d'entretien » (§210.7).

</details>
<details><summary>Indice 2</summary>

Une CTE qui numérote les lignes de chaque groupe, puis un filtre sur le numéro ; une seconde clé de tri pour départager.

</details>
<details><summary>Indice 3</summary>

```sql
WITH ranked AS (
    SELECT *, ROW_NUMBER() OVER (PARTITION BY customer_id ORDER BY ordered_at DESC, order_id DESC) AS rn
    FROM orders WHERE status = 'paid'
)
SELECT … FROM ranked WHERE rn = 1
```
Pour le top 3, la même forme sur un résumé par produit, `PARTITION BY category` et `rn <= 3` ; dis ce que changent `RANK` et `DENSE_RANK`.

</details>

### B10.E3 — Comment construis-tu un jeu d'entraînement daté sans fuite ?

<details><summary>Indice 1</summary>

Relis toute la section 210.6.

</details>
<details><summary>Indice 2</summary>

Les dates de référence, la population active à chaque date, la fenêtre des features, l'horizon du label, le découpage par le temps, et la preuve.

</details>
<details><summary>Indice 3</summary>

Commence par définir le label avec sa date (« un client actif au 1er du mois part s'il n'achète rien dans les 60 jours »), puis les features `< t`, puis les instantanés et le découpage par le temps, et termine par le test de l'avenir mélangé.

</details>

<a id="notebook"></a>

## Exercices du notebook

### Ex B10.8 — Premières requêtes : SELECT, WHERE, ORDER BY, GROUP BY et HAVING sur Penguins et California 📦

<details><summary>Indice 1</summary>

Relis §210.2 : une requête par question, dans l'ordre `SELECT` … `FROM` … `WHERE` … `GROUP BY` … `HAVING` … `ORDER BY`. Essaie chaque requête avec `sql("…")` avant de la ranger dans sa variable.

</details>
<details><summary>Indice 2</summary>

a) un `WHERE` à deux conditions et un `ORDER BY` à deux clés ; b) `GROUP BY species` avec `COUNT(*)` et `AVG(…)` ; c) `GROUP BY` sur deux colonnes et `HAVING COUNT(*) >= …` ; d) la même expression `CAST(MedInc AS INTEGER)` dans `SELECT` (avec `AS income_band`) et dans `GROUP BY` (ou `GROUP BY income_band`).

</details>
<details><summary>Indice 3</summary>

```sql
SELECT penguin_id, species, sex, body_mass_g
FROM penguins
WHERE island = 'Biscoe' AND body_mass_g >= 5500
ORDER BY body_mass_g DESC, penguin_id
```
Les trois autres suivent le même squelette ; nomme chaque colonne calculée par `AS` (`n`, `mean_mass`, `mean_value`).

</details>

### Ex B10.9 — Prédire : COUNT, AVG, DISTINCT et WHERE devant les NULL 🔮

<details><summary>Indice 1</summary>

Relis « Les NULL » (§210.2) : la logique à trois valeurs, et ce que `WHERE` garde.

</details>
<details><summary>Indice 2</summary>

Pour a) et e), évalue la condition pour un mâle, une femelle et un manchot sans sexe : vraie, fausse ou inconnue ? `x NOT IN (a, b)` veut dire `x <> a AND x <> b`. Pour b), quelles valeurs reste-t-il à additionner ? Pour c), où vont les lignes sans sexe ? Pour d), cherche dans la documentation de SQLite où il range les `NULL` dans un tri.

</details>
<details><summary>Indice 3</summary>

Écris la table de vérité de `AND` avec une valeur inconnue (vrai ET inconnu, faux ET inconnu), puis applique-la à a). Ne lance pas les requêtes avant d'avoir écrit tes cinq prédictions.

</details>

### Ex B10.10 — query_df et table_profile : une requête en DataFrame, le profil d'une table 🔨

<details><summary>Indice 1</summary>

`query_df` : retire les lignes vides et les lignes de commentaire du début, lis le premier mot, refuse ce qui n'est pas `SELECT` ou `WITH`, puis exécute avec `conn.execute(sql, params)`. `table_profile` : vérifie le nom dans `sqlite_master`, lis `PRAGMA table_info`, puis une requête par colonne.

</details>
<details><summary>Indice 2</summary>

`cursor.description` donne les noms des colonnes (`d[0]` pour chaque `d`) ; `cursor.fetchall()` les lignes ; `pd.DataFrame(lignes, columns=noms)` le tableau. Pour les doublons : `n_rows` moins `SELECT COUNT(*) FROM (SELECT DISTINCT cols FROM t)`. Par colonne : `SUM(col IS NULL)` et `COUNT(DISTINCT col)`. Les noms se mettent entre guillemets doubles : `'"' + nom.replace('"', '""') + '"'`.

</details>
<details><summary>Indice 3</summary>

```python
def query_df(conn, sql, params=()):
    # 1. sql vide → ValueError ; 2. sauter les lignes vides et « -- » ; 3. premier mot SELECT ou WITH, sinon ValueError
    # 4. params str ou bytes → TypeError ; 5. exécuter ; 6. DataFrame
    cursor = conn.execute(sql, params)
    return pd.DataFrame(cursor.fetchall(), columns=[d[0] for d in cursor.description])
```
Pour `table_profile`, construis une liste de dictionnaires (un par colonne), puis `pd.DataFrame(rows).set_index("column")`.

</details>

### Ex B10.11 — Jointures sur la boutique : INNER, LEFT, anti-jointure et CTE 📦

<details><summary>Indice 1</summary>

Relis §210.3 : quelle jointure garde quoi, où va une condition sur la table de droite, et comment s'écrit une CTE.

</details>
<details><summary>Indice 2</summary>

a) `orders JOIN products`, `WHERE status = 'paid'`, `GROUP BY` la catégorie remplacée par `COALESCE` ; b) `customers LEFT JOIN orders`, puis `WHERE o.order_id IS NULL` ; c) `LEFT JOIN orders ON … AND o.status = 'paid'`, puis `COUNT(DISTINCT …)` des deux côtés ; d) une CTE pour le panier de chaque client (avec son pays), une pour la moyenne par pays, puis leur jointure.

</details>
<details><summary>Indice 3</summary>

```sql
WITH basket AS (
    SELECT o.customer_id, COALESCE(c.country, 'inconnu') AS country, AVG(o.quantity * o.unit_price) AS avg_basket
    FROM orders AS o JOIN customers AS c ON c.customer_id = o.customer_id
    WHERE o.status = 'paid'
    GROUP BY o.customer_id
), by_country AS ( … )
SELECT … FROM basket AS b JOIN by_country AS k ON k.country = b.country WHERE …
```
Pour c), `COUNT(DISTINCT c.customer_id)` et `COUNT(DISTINCT o.customer_id)` : le second ignore les `NULL` de la jointure à gauche.

</details>

### Ex B10.12 — Trois requêtes qui mentent : une jointure annulée, des lignes multipliées, une division entière 🐛

<details><summary>Indice 1</summary>

Exécute chaque requête et compare son résultat à ce qu'elle devait rendre : le nombre de lignes, des colonnes qui ont la même valeur, des entiers là où l'on attend des moyennes.

</details>
<details><summary>Indice 2</summary>

`Q12A` : relis où est la condition sur `status` (le piège de la jointure à gauche, §210.3). `Q12B` : combien de lignes la jointure de `orders` et `events` produit-elle pour un client ? `Q12C` : quel est le type de `SUM(quantity)` et de `COUNT(*)` ?

</details>
<details><summary>Indice 3</summary>

`Q12A` : déplace la condition du `WHERE` dans le `ON` de la jointure à gauche. Pour `Q12B`, agrège chaque table dans sa CTE (`GROUP BY customer_id`), puis joins les deux résumés. Pour `Q12C`, une moyenne qui ne tronque pas.

</details>

### Ex B10.13 — Fenêtres : le dernier événement par client, le délai entre deux commandes, la moyenne glissante 📦

<details><summary>Indice 1</summary>

Relis §210.4 : `ROW_NUMBER` dans une CTE pour le dernier événement, `LAG` pour la ligne précédente, un cadre `ROWS` pour la moyenne glissante.

</details>
<details><summary>Indice 2</summary>

a) `ROW_NUMBER() OVER (PARTITION BY customer_id ORDER BY event_at DESC, event_id DESC)`, puis `WHERE rn = 1` ; b) `julianday(ordered_at) - julianday(LAG(ordered_at) OVER (PARTITION BY customer_id ORDER BY ordered_at, order_id))` ; c) une CTE du chiffre d'affaires par jour, puis `AVG(revenue) OVER (ORDER BY day ROWS BETWEEN 6 PRECEDING AND CURRENT ROW)`.

</details>
<details><summary>Indice 3</summary>

```sql
WITH daily AS (
    SELECT date(ordered_at) AS day, SUM(quantity * unit_price) AS revenue
    FROM orders WHERE status = 'paid' GROUP BY date(ordered_at)
)
SELECT day, revenue, AVG(revenue) OVER (…) AS revenue_7 FROM daily ORDER BY day
```
N'oublie pas le filtre `status = 'paid'` dans b) aussi.

</details>

### Ex B10.14 — Le pont pandas ↔ SQL : la même question des deux côtés, puis to_sql 📦

<details><summary>Indice 1</summary>

Relis §210.5 : le tableau SQL ↔ pandas, et ses trois écarts.

</details>
<details><summary>Indice 2</summary>

`Q14` : `orders JOIN customers`, `COALESCE` sur le pays, `strftime('%Y', ordered_at)` pour l'année, `GROUP BY` les deux. `pandas_14` : filtre le statut, `merge` sur `customer_id`, `fillna`, `str[:4]` pour l'année, `groupby([...], as_index=False)["revenue"].sum()`. `fogg_14` : `str.contains` a un paramètre `case`. `save_14` : `to_sql` a `if_exists` et `index`.

</details>
<details><summary>Indice 3</summary>

```python
def pandas_14(orders, customers):
    paid = orders[orders["status"] == "paid"].merge(customers[["customer_id", "country"]], on="customer_id")
    # pays manquant → 'inconnu' ; année = les 4 premiers caractères ; revenue = quantity * unit_price
    # groupby(["country", "year"], as_index=False)["revenue"].sum(), trié par pays puis année
```
Pour `fogg_14`, filtre d'abord `book == 'verne'`.

</details>

### Ex B10.15 — Prédire l'AUC d'un modèle de churn quand la jointure regarde l'avenir, puis en production 🔮

<details><summary>Indice 1</summary>

Relis §210.6 et l'animation : que « sait » la feature de `LEAKY_15` sur le label ?

</details>
<details><summary>Indice 2</summary>

Pour a), un modèle honnête de churn à deux features : quel score te semble réaliste ? Pour b), une feature qui contient presque la réponse. Pour c), en production, la feature qui fuit est calculée comme l'honnête : le modèle qui fuit a-t-il appris à se servir de ces valeurs-là ?

</details>
<details><summary>Indice 3</summary>

Écris tes trois prédictions et une phrase de justification chacune dans ta cellule 📝, puis lance l'expérience. Compare ensuite la troisième ligne mesurée à la première.

</details>

### Ex B10.16 — point_in_time_features : les features de chaque client à une date 🔨

<details><summary>Indice 1</summary>

Une seule requête avec des CTE : les commandes payées **avant** `as_of`, sans doublons ; un résumé par client (commandes et montant dans la fenêtre, dernière commande) ; les tickets de la fenêtre ; puis les clients inscrits avant `as_of`, joints à gauche aux deux résumés.

</details>
<details><summary>Indice 2</summary>

Vérifie d'abord `as_of` (une expression régulière `\d{4}-\d{2}-\d{2}`, puis `dt.date.fromisoformat`) et `window_days` (un entier, pas un booléen, au moins 1). Calcule `start` en Python. Dans la CTE des commandes, `SELECT DISTINCT` sur toutes les colonnes sauf `order_id`, `WHERE status = 'paid' AND ordered_at < :as_of`. Le compte de la fenêtre : `SUM(ordered_at >= :start)` (une comparaison vaut 0 ou 1). La récence : `julianday(:as_of) - julianday(date(MAX(ordered_at)))`. Les `NULL` des clients sans commande : `COALESCE(…, 0)`.

</details>
<details><summary>Indice 3</summary>

```sql
WITH paid AS (
    SELECT DISTINCT customer_id, product_id, ordered_at, quantity, unit_price, status, coupon
    FROM orders WHERE status = 'paid' AND ordered_at < :as_of
), per_customer AS (
    SELECT customer_id, SUM(ordered_at >= :start) AS n_orders, … , MAX(ordered_at) AS last_order
    FROM paid GROUP BY customer_id
), tickets AS ( … )
SELECT c.customer_id, … FROM customers AS c LEFT JOIN per_customer AS p … WHERE c.signup_date < :as_of
```
Puis `set_index("customer_id")` et `astype` pour les colonnes entières.

</details>

### Ex B10.17 — La date de référence qui glisse : mesurer la fuite mois après mois 🔬

<details><summary>Indice 1</summary>

Une boucle sur les dates : à chaque date, les labels, les deux récences alignées sur les mêmes clients, deux AUC.

</details>
<details><summary>Indice 2</summary>

`labels = sqldata.churn_labels(conn, d)` ; `honest = mylearn.sqltools.point_in_time_features(conn, d)["days_since_last"].reindex(labels.index)` ; `leak = leaky_days_17(d).reindex(labels.index)` ; `roc_auc_score(labels["churned"], honest)`. Une récence plus grande annonce un départ : elle sert de score telle quelle.

</details>
<details><summary>Indice 3</summary>

```python
rows = []
for d in dates:
    # labels, honest, leak comme dans l'indice 2
    rows.append({"as_of": d, "auc_honest": ..., "auc_leak": ...})
return pd.DataFrame(rows).set_index("as_of")
```

</details>

### Ex B10.18 — Lire EXPLAIN QUERY PLAN : SCAN ou SEARCH, avant et après un index 📈

<details><summary>Indice 1</summary>

Relis « Index et EXPLAIN » (§210.7) : ce que veulent dire `SCAN` et `SEARCH`.

</details>
<details><summary>Indice 2</summary>

Lis le premier mot de chaque plan, avant puis après l'index ; pour d), regarde ce qu'il y a entre parenthèses après le nom de l'index.

</details>
<details><summary>Indice 3</summary>

a) Le premier mot du plan de la requête 1 dans le bloc AVANT est `SCAN` : **A**. Pour b), le même dans le bloc APRÈS. Pour c), quel plan du bloc APRÈS commence encore par `SCAN` ? Pour d), les parenthèses de la requête 2 nomment-elles une colonne ou deux ?

</details>

### Ex B10.19 — Les classiques d'entretien : doublons, top-k par groupe, rétention par cohorte 📦

<details><summary>Indice 1</summary>

Relis « Trois requêtes d'entretien » (§210.7).

</details>
<details><summary>Indice 2</summary>

a) `GROUP BY` les trois colonnes, `HAVING COUNT(*) > 1`. b) Une CTE sans doublons (`SELECT DISTINCT`), une CTE du chiffre d'affaires par produit, une CTE qui numérote dans chaque catégorie, puis `WHERE rank <= 2`. c) Une CTE des cohortes (mois d'inscription et son numéro `12 × année + mois`), une des mois actifs de chaque client (`SELECT DISTINCT`), une des tailles des cohortes, puis leur jointure et `COUNT(DISTINCT …) / taille`.

</details>
<details><summary>Indice 3</summary>

```sql
WITH cohort AS (
    SELECT customer_id, strftime('%Y-%m', signup_date) AS cohort,
           CAST(strftime('%Y', signup_date) AS INTEGER) * 12 + CAST(strftime('%m', signup_date) AS INTEGER) AS m0
    FROM customers
), activity AS ( … ), sizes AS ( … )
SELECT c.cohort, a.m - c.m0 AS month_offset, 1.0 * COUNT(DISTINCT a.customer_id) / s.n_customers AS retention
FROM … WHERE a.m - c.m0 BETWEEN 0 AND 5 AND c.cohort <= '2025-12' GROUP BY … ORDER BY …
```
Le `1.0 *` évite la division entière.

</details>

### Ex B10.20 — Versionner et tester une requête : un fichier .sql, une base minuscule, pytest 🛠️

<details><summary>Indice 1</summary>

Un test par piège : une commande annulée, une commande à minuit pile le jour de `as_of`, une commande juste avant le début de la fenêtre, un client qui commande deux fois.

</details>
<details><summary>Indice 2</summary>

Dans chaque test, remplis `tiny_shop` de deux ou trois lignes (`INSERT INTO customers …`, `INSERT INTO products …`, `INSERT INTO orders (customer_id, product_id, ordered_at, quantity, unit_price, status) VALUES …`), appelle `active_customers(tiny_shop, "2026-03-01")` et compare à la liste attendue. Une petite fonction d'aide qui insère une commande raccourcit les tests.

</details>
<details><summary>Indice 3</summary>

```python
def test_only_paid_orders_count(tiny_shop, active_customers):
    # deux clients, une commande payée et une annulée dans la fenêtre
    ...
    got = active_customers(tiny_shop, "2026-03-01")
    assert got == [1], f"expected [1] (customer 2 only has a cancelled order), got {got}"
```
La requête elle-même : `SELECT DISTINCT customer_id FROM orders WHERE … ORDER BY customer_id`.

</details>

### Ex B10.21 — Défi : la table d'entraînement d'un modèle de churn, sans fuite, AUC de test ≥ 0,78 🏆

<details><summary>Indice 1</summary>

Pars de `point_in_time_features` et de `sqldata.churn_labels` : la table de base, honnête, fait déjà ≈ 0,77. Cherche ce qui change dans le comportement d'un client dans les semaines qui précèdent son départ (le notebook te l'a montré : visites, paniers, tickets, commandes récentes).

</details>
<details><summary>Indice 2</summary>

Ajoute des features **datées** par une seconde requête jointe sur `customer_id` : des comptes sur 30 jours (visites, paniers, commandes) et sur la période d'avant (pour voir une baisse), le nombre de commandes depuis toujours avant la date. Chaque condition de date a sa borne `< :as_of`. Une régression logistique standardisée (`make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000))`) suffit.

</details>
<details><summary>Indice 3</summary>

```python
def build_table_21(conn, dates):
    parts = []
    for d in dates:
        labels = sqldata.churn_labels(conn, d)
        base = mylearn.sqltools.point_in_time_features(conn, d)
        extra = pd.read_sql_query(EXTRA_SQL, conn, params={"as_of": d, "s30": …, "s90": …}, index_col="customer_id")
        parts.append(labels.join(base).join(extra).reset_index().assign(as_of=d))
    return pd.concat(parts, ignore_index=True)
```
Où `EXTRA_SQL` calcule tes features en plus, chaque `COUNT` borné par `< :as_of`.

</details>
