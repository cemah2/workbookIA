# B10 · SQL et la donnée avant le modèle — quiz, rappels, exercices papier, réflexion et entretien

> Écris tes réponses dans **ta copie** `mon_travail/b10_sql/06_mes_reponses.md` (créée par `python tools/start_chapter.py B10`), jamais dans ce fichier : il est mis à jour par Claude.
> Les réponses courtes des **quiz**, des **rappels** et des exercices ✏️ B10.1 à B10.4 se vérifient dans la **partie 0** du notebook (`wb.check`). L'estimation 🧮 B10.5, la réflexion (🗣️ ⚖️) et l'entretien se corrigent avec `05_solutions.md`. Indices : `04_indices.md`.
> Formats de réponse : un nombre (`0.3` ou `"0,3"`), `True` ou `False` pour un vrai ou faux, une lettre seule entre guillemets pour un choix (`"E"`).
> Conventions du chapitre (fiche, encadré 📐) : les dates sont des textes ISO 8601 (`'2026-03-01'`, `'2026-03-01 08:10:00'`), comparés comme des chaînes ; une fenêtre `[t − w, t)` contient son début et exclut sa fin ; un mois a son nombre de jours du calendrier (février 2026 en a 28).

**Sommaire** : [🧠 Quiz](#quiz) · [🔁 Rappels](#rappels) · [✏️ 🧮 Papier-crayon](#papier) · [🗣️ ⚖️ Réflexion](#reflexion) · [💼 Entretien](#entretien) · [Exercices du notebook](#notebook)

Légende : ★ application directe · ★★ standard · ★★★ approfondi · ★★★★ défi · ⏱️ durée indicative · parcours R = rapide, M = maths, C = code.

<a id="quiz"></a>

## 🧠 Quiz

Sans la fiche, en 3 minutes chacun. Réponds vite, vérifie les réponses courtes dans la partie 0 du notebook, puis lis les explications de `05_solutions.md`.

### B10.Q1 — Tables, clés primaires et clés étrangères : lire un schéma 🧠 ⏱️ 3 min
*Fiche §210.1 · parcours R*

Regarde la carte de la fiche (le schéma de la boutique : `customers`, `orders`, `products`, `events`).

a) Combien de clés étrangères le schéma de la boutique compte-t-il ?
b) Vrai ou faux : deux lignes de `orders` peuvent avoir le même `customer_id`.
c) Vrai ou faux : deux lignes de `orders` peuvent avoir le même `order_id`.
d) Avec `PRAGMA foreign_keys = ON`, tu insères une commande dont le `product_id` vaut 99, alors qu'aucun produit n'a ce numéro : (A) l'insertion est refusée ; (B) elle passe, et `product_id` devient `NULL` ; (C) elle passe, et SQLite crée un produit 99 vide.
e) Le lien entre `customers` et `orders` est : (A) un-à-un ; (B) un-à-plusieurs ; (C) plusieurs-à-plusieurs.
f) La boutique veut des commandes de plusieurs produits (un panier). Il faut : (A) une colonne `product_ids` qui contient la liste des produits ; (B) une table `order_lines (order_id, product_id, quantity)`, une ligne par produit commandé ; (C) une copie de la table `products` pour chaque commande.

### B10.Q2 — L'ordre dans lequel une requête s'exécute vraiment 🧠 ⏱️ 3 min
*Fiche §210.2 · parcours R*

a) Quelle clause s'exécute **en premier** : (A) `SELECT` ; (B) `FROM` ; (C) `WHERE` ?
b) `SELECT species FROM penguins WHERE AVG(body_mass_g) > 4000 GROUP BY species` : (A) rend les espèces dont la masse moyenne dépasse 4 000 g ; (B) lève une erreur, car un agrégat n'existe pas encore au moment du `WHERE` ; (C) rend les manchots de plus de 4 000 g.
c) Vrai ou faux : `WHERE` filtre des lignes avant le regroupement, `HAVING` filtre des groupes après.
d) `SELECT island, COUNT(*) FROM penguins WHERE sex = 'female' GROUP BY island HAVING COUNT(*) > 30`. Vrai ou faux : le `COUNT(*)` du `HAVING` compte tous les manchots de l'île, mâles compris.
e) Vrai ou faux : `ORDER BY` peut utiliser un alias défini dans le `SELECT` (`ORDER BY mean_mass`).
f) Sans `ORDER BY`, l'ordre des lignes d'un `SELECT` est : (A) l'ordre d'insertion, garanti ; (B) l'ordre de la clé primaire, garanti ; (C) non garanti : il dépend de la façon dont la base exécute la requête.

### B10.Q3 — NULL : COUNT, comparaisons et logique à trois valeurs 🧠 ★★ ⏱️ 3 min
*Fiche §210.2, §210.3 · parcours R*

Une table `t` a une colonne `x` et cinq lignes : 3, `NULL`, 5, `NULL`, 2.

a) `SELECT COUNT(*) FROM t` ?
b) `SELECT COUNT(x) FROM t` ?
c) `SELECT AVG(x) FROM t` (2 décimales) ?
d) `SELECT COUNT(*) FROM t WHERE x <> 3` ?
e) `SELECT NULL = NULL` rend : (A) 1 (vrai) ; (B) 0 (faux) ; (C) `NULL`.
f) `SELECT AVG(COALESCE(x, 0)) FROM t` (1 décimale) ?
g) Vrai ou faux : pour garder les lignes sans valeur, on écrit `WHERE x IS NULL`, pas `WHERE x = NULL`.

### B10.Q4 — Jointures, sous-requêtes et fenêtres : laquelle pour quelle question ? 🧠 ⏱️ 3 min
*Fiche §210.3, §210.4 · parcours R*

Pour a) à e), choisis l'outil : (A) une jointure interne (`JOIN`) ; (B) une jointure à gauche (`LEFT JOIN`) ; (C) une anti-jointure ; (D) une fonction de fenêtre ; (E) un `GROUP BY` sur une seule table.

a) Le nombre de commandes de chaque client, les clients sans commande compris (avec 0).
b) Les clients qui n'ont jamais ouvert de ticket.
c) Chaque commande, avec le nom de son produit.
d) Chaque commande, avec la date de la commande précédente du même client.
e) Le chiffre d'affaires total de chaque mois.
f) Vrai ou faux : une fonction de fenêtre garde le nombre de lignes de la table, un `GROUP BY` le réduit à une ligne par groupe.
g) Une CTE (`WITH x AS (…)`) : (A) crée une table permanente dans la base ; (B) nomme une sous-requête, le temps de la requête ; (C) rend la requête plus rapide qu'une sous-requête écrite en place.

### B10.Q5 — Point-in-time, index et EXPLAIN : vrai ou faux 🧠 ★★ ⏱️ 3 min
*Fiche §210.5, §210.6, §210.7 · parcours R*

a) Vrai ou faux : dans `pd.read_sql_query("SELECT * FROM customers WHERE country = ?", conn, params=("FR",))`, pandas colle `'FR'` dans le texte de la requête avant de l'envoyer.
b) Des labels « le client part-il dans les 60 jours après le 1er mars ? », et une feature « nombre de commandes du client », comptée sur toute la table : (A) honnête ; (B) une fuite : elle compte aussi des commandes postérieures au 1er mars ; (C) honnête si l'on découpe ensuite entraînement et test par client.
c) Vrai ou faux : avec des dates en texte ISO 8601, `ordered_at < '2026-03-01'` exclut une commande du 1er mars à 00:00:00.
d) Après `CREATE INDEX ON orders (customer_id)`, le plan de `SELECT * FROM orders WHERE customer_id = 42` passe : (A) de SEARCH à SCAN ; (B) de SCAN à SEARCH ; (C) il ne change pas.
e) Vrai ou faux : un index sur `ordered_at` accélère `WHERE substr(ordered_at, 1, 7) = '2026-03'`.
f) Vrai ou faux : chaque index ajouté à une table ralentit un peu ses insertions.

<a id="rappels"></a>

## 🔁 Rappels

### B10.R1 — Ch. 29 : la fuite par le temps et le découpage chronologique 🔁 ★ ⏱️ 5 min
*Fiche §210.6 · ch. 29 · parcours R*

a) Des ventes quotidiennes, découpées **au hasard** en entraînement et test, pour un modèle qui prédit les ventes d'un jour. L'erreur de test mesurée est : (A) honnête ; (B) trop optimiste ; (C) trop pessimiste.
b) Vrai ou faux : pour des données datées, l'entraînement vient avant la validation, qui vient avant le test.
c) Quel outil de scikit-learn fait une validation croisée qui respecte le temps : (A) `KFold(shuffle=True)` ; (B) `StratifiedKFold` ; (C) `TimeSeriesSplit` ?
d) Vrai ou faux : un même client peut apparaître dans l'instantané d'entraînement de mars et dans celui de test de novembre sans fuite, si chacune de ses features ne lit que le passé de sa propre date.

### B10.R2 — Ch. 12 : la fuite par le prétraitement : ce qui s'apprend sur l'entraînement seul 🔁 ★ ⏱️ 5 min
*Fiche §210.6 · ch. 12 · parcours R*

a) On standardise toutes les données avec leur moyenne et leur écart-type, **puis** on découpe en entraînement et test : (A) correct ; (B) une fuite : les lignes de test ont servi à calculer la moyenne.
b) Vrai ou faux : dans un `Pipeline` passé à `cross_val_score`, le scaler est réappris sur la partie entraînement de chaque fold.
c) Une imputation par la médiane apprend sa médiane sur : (A) l'entraînement seul ; (B) tout le dataset ; (C) le test seul.

### B10.R3 — Ch. 0A : pandas : groupby, merge et valeurs manquantes 🔁 ★ ⏱️ 5 min
*Fiche §210.5 · 0A · parcours R*

a) Vrai ou faux : `df.groupby("species")["body_mass_g"].mean()` ignore les `NaN`.
b) `a.merge(b, on="k", how="left")` correspond à : (A) une jointure interne ; (B) une jointure à gauche ; (C) une anti-jointure.
c) `a` a 3 lignes de clé 1, `b` en a 2 de clé 1, et aucune autre clé. Combien de lignes rend `a.merge(b, on="k")` ?
d) `pd.Series([3, None, 5]).count()` ?
e) Vrai ou faux : par défaut, `df.groupby("sex")` fait un groupe des lignes dont `sex` vaut `NaN`.

<a id="papier"></a>

## ✏️ 🧮 Papier-crayon

### Ex B10.1 — Exécuter une requête à la main : WHERE, GROUP BY et HAVING sur dix lignes ✏️ ★ ⏱️ 15 min
**Objectif :** exécuter à la main, dans l'ordre logique, des requêtes de filtre et d'agrégation.
**Prérequis :** fiche §210.2 · **Parcours :** R, M

La table `ventes` :

| id | magasin | produit | quantite | prix |
|---|---|---|---|---|
| 1 | Lyon | carnet | 2 | 6,0 |
| 2 | Lyon | stylo | 1 | 24,0 |
| 3 | Paris | carnet | 5 | 6,0 |
| 4 | Paris | jeu | `NULL` | 17,0 |
| 5 | Lille | stylo | 2 | 24,0 |
| 6 | Paris | stylo | 1 | 24,0 |
| 7 | Lyon | jeu | 3 | 17,0 |
| 8 | Lille | carnet | 1 | 6,0 |
| 9 | Paris | carnet | 2 | 6,0 |
| 10 | Lille | jeu | 1 | 17,0 |

a) `SELECT COUNT(*) FROM ventes WHERE prix > 10` ?
b) `SELECT SUM(quantite * prix) FROM ventes WHERE magasin = 'Paris'` (1 décimale) ?
c) `SELECT magasin, SUM(quantite) AS q FROM ventes GROUP BY magasin ORDER BY magasin` : la valeur de `q` pour Paris ?
d) `SELECT magasin FROM ventes GROUP BY magasin HAVING SUM(quantite) >= 6` : combien de lignes ?
e) `SELECT AVG(quantite) FROM ventes WHERE produit = 'jeu'` (1 décimale) ?
f) `SELECT magasin FROM ventes WHERE quantite >= 2 GROUP BY magasin HAVING COUNT(*) >= 2 ORDER BY magasin` : la première ligne est (A) Lille ; (B) Lyon ; (C) Paris.

### Ex B10.2 — Combien de lignes ? INNER, LEFT et anti-jointure avec des clés répétées et des NULL ✏️ ★★ ⏱️ 15 min
**Objectif :** prévoir le nombre de lignes d'une jointure, clé par clé.
**Prérequis :** Ex B10.1 · fiche §210.3 · **Parcours :** M

Trois tables : `clients (id)` contient 1, 2, 3, 4, 5 et 6 ; `commandes (client_id)` contient 1, 1, 1, 2, 4, 4, `NULL` et 7 (huit lignes) ; `tickets (client_id)` contient 1, 1, 3, 4 et 4 (cinq lignes). Les conditions de jointure sont toujours `ON o.client_id = c.id` (commandes) et `ON t.client_id = c.id` (tickets).

a) `SELECT COUNT(*) FROM clients c JOIN commandes o ON …` ?
b) `SELECT COUNT(*) FROM clients c LEFT JOIN commandes o ON …` ?
c) L'anti-jointure `SELECT COUNT(*) FROM clients c LEFT JOIN commandes o ON … WHERE o.client_id IS NULL` ?
d) `SELECT COUNT(*) FROM commandes o LEFT JOIN clients c ON c.id = o.client_id` ?
e) `SELECT COUNT(*) FROM clients c JOIN commandes o ON … JOIN tickets t ON …` ?
f) La requête e), regroupée par client (`GROUP BY c.id`) : que vaut `COUNT(*)` pour le client 4 ?
g) `SELECT COUNT(*) FROM clients c LEFT JOIN tickets t ON … WHERE t.client_id IS NOT NULL` ?

Dans ta copie : pour e), écris une requête qui donne, pour chaque client, son vrai nombre de commandes et son vrai nombre de tickets.

### Ex B10.3 — Fenêtres à la main : ROW_NUMBER, LAG et moyenne glissante sur une frise ✏️ ★★ ⏱️ 15 min
**Objectif :** calculer à la main ce que rendent des fonctions de fenêtre, cadre compris.
**Prérequis :** fiche §210.4 · **Parcours :** M

La table `achats (client, jour, montant)` : A le 2026-01-03 (20), A le 2026-01-10 (35), A le 2026-01-12 (15), A le 2026-02-01 (46), B le 2026-01-05 (10), B le 2026-01-20 (30), B le 2026-01-21 (50).

a) `ROW_NUMBER() OVER (PARTITION BY client ORDER BY jour DESC)` : le montant de la ligne de B qui reçoit le numéro 1 ?
b) `julianday(jour) - julianday(LAG(jour) OVER (PARTITION BY client ORDER BY jour))` pour la ligne de A du 2026-01-12 ?
c) La même expression pour la première ligne de B : (A) 0 ; (B) `NULL` ; (C) l'écart avec la dernière ligne de A.
d) `AVG(montant) OVER (PARTITION BY client ORDER BY jour ROWS BETWEEN 2 PRECEDING AND CURRENT ROW)` pour la ligne de A du 2026-02-01 (1 décimale) ?
e) La même pour la ligne de A du 2026-01-10 (1 décimale) ?
f) `AVG(montant) OVER (ORDER BY jour ROWS BETWEEN 2 PRECEDING AND CURRENT ROW)`, **sans** `PARTITION BY`, pour la ligne de B du 2026-01-05 (1 décimale) ?
g) `SUM(montant) OVER (PARTITION BY client ORDER BY jour)` pour la ligne de A du 2026-01-12 ?

### Ex B10.4 — Features à une date, à la main : la frise d'un client et la jointure qui regarde l'avenir ✏️ ★★ ⏱️ 15 min
**Objectif :** calculer les features point-in-time d'un client, son label, et ce que rend la jointure qui fuit.
**Prérequis :** fiche §210.6 · **Parcours :** R, M

Le client 7 s'est inscrit le 2025-11-20. Ses commandes **payées** : le 2025-12-05 à 14:00 (30 €), le 2026-01-15 à 09:30 (12 €), le 2026-02-20 à 18:45 (25 €), le 2026-03-01 à 08:10 (40 €) et le 2026-04-10 à 11:00 (18 €) ; une commande **annulée** le 2026-02-25 (50 €). Ses tickets : le 2026-02-27 et le 2026-03-15. La date de référence est $t$ = 2026-03-01, la fenêtre des features $w$ = 90 jours (elle commence le 2025-12-01), l'horizon du label $h$ = 60 jours. Les définitions sont celles du notebook (`point_in_time_features`, `sqldata.churn_labels`).

a) `tenure_days` : les jours de l'inscription à $t$ ?
b) `n_orders` : ses commandes payées dans la fenêtre ?
c) `revenue` : leur montant total (1 décimale) ?
d) `days_since_last` : les jours entre la date de sa dernière commande payée avant $t$ et $t$ ?
e) `n_tickets` : ses tickets dans la fenêtre ?
f) Vrai ou faux : son label est `churned = 1` (aucune commande payée dans les 60 jours qui suivent $t$).
g) La jointure qui regarde l'avenir (toutes ses commandes payées, sans `< t`) : combien de commandes compte-t-elle ?
h) La même jointure prend la date de la **dernière** commande de toute la table pour sa récence : combien de jours entre cette date et $t$ (avec son signe : $t$ moins cette date) ?
i) Laquelle des deux features qui fuient donne la réponse du label : (A) le compte de g) ; (B) la récence de h) ; (C) les deux.

### Ex B10.5 — Fermi : un index sur 50 millions de commandes, combien de pages lues ? 🧮 ★★ ⏱️ 10 min
**Objectif :** estimer ce qu'un index fait gagner à une requête qui cherche un client.
**Prérequis :** fiche §210.7 · **Parcours :** M

Une table de 50 millions de commandes ; une ligne pèse environ 100 octets, une page 4 Kio (4 096 octets). Un client a en moyenne 20 commandes, dispersées dans la table. L'index sur `customer_id` range environ 250 clés par page.

1. Combien de pages un `SCAN` lit-il pour `WHERE customer_id = 42` ? Combien de gigaoctets ?
2. Quelle est la profondeur de l'index (le nombre de pages à lire pour descendre jusqu'à une clé) ?
3. Combien de pages lit le `SEARCH`, index et lignes compris ? Quel rapport avec le `SCAN` ?
4. Avec un disque qui lit 1 Go/s en continu et 10 000 pages dispersées par seconde, combien de temps pour chacun ?
5. Si la requête cherchait les commandes de **tous** les clients d'un pays (40 % des clients), l'index aiderait-il encore ? Pourquoi ?

<a id="reflexion"></a>

## 🗣️ ⚖️ Réflexion

### Ex B10.6 — Expliquer la jointure qui regarde l'avenir à un collègue, en cinq lignes 🗣️ ★ ⏱️ 10 min
**Objectif :** expliquer simplement d'où vient la fuite d'une table d'entraînement tirée d'une base.
**Prérequis :** fiche §210.6 · **Parcours :** R

Un collègue te montre son modèle de churn : AUC de 0,95 sur son test, « bien mieux que le tien ». Sa requête compte les commandes de chaque client avec `LEFT JOIN orders ON o.customer_id = c.customer_id`, sans condition de date. Explique-lui en **cinq lignes au plus**, sans jargon, pourquoi son score ne vaut rien et ce qu'il deviendra en production, puis comment le vérifier lui-même en dix minutes.

### Ex B10.7 — Une table de churn tirée de la base clients : finalité, minimisation, durée de conservation ⚖️ ★★ ⏱️ 15 min
**Objectif :** décider, avant de l'écrire, ce qu'une requête d'entraînement a le droit d'extraire.
**Prérequis :** fiche §210.6, §210.7 · **Parcours :** R

La boutique veut un modèle de churn pour envoyer une remise aux clients qui risquent de partir. La base `customers` a, en vrai, un nom, une adresse e-mail, une date de naissance, une adresse postale ; `events` garde chaque visite avec l'adresse IP. Réponds dans ta copie :

1. Quelles colonnes la table d'entraînement a-t-elle **besoin** de lire ? Lesquelles n'y entrent pas, et par quoi remplace-t-on l'identifiant du client dans les fichiers d'expériences ?
2. La date de naissance aide un peu le modèle. Faut-il l'utiliser ? Quel risque pour une remise accordée selon l'âge ?
3. Combien de temps garder les instantanés mensuels d'entraînement, et que faire quand un client demande l'effacement de ses données (RGPD, art. 17) ?
4. Un collègue propose de joindre les données d'un partenaire, achetées, qui disent qui a déménagé. Quelles questions poses-tu avant d'écrire la jointure ?

Les références juridiques sont un repère de culture professionnelle, pas un conseil juridique.

<a id="entretien"></a>

## 💼 Entretien

Réponds à voix haute en une minute, puis compare avec `05_solutions.md` : réponse modèle et relances possibles.

### B10.E1 — Quelle est la différence entre WHERE et HAVING, et entre une jointure et une fenêtre ? 💼 ★★ ⏱️ 10 min
*Fiche §210.2, §210.3, §210.4 · parcours R*

« Expliquez-moi la différence entre `WHERE` et `HAVING`. Et quand utilisez-vous une fonction de fenêtre plutôt qu'un `GROUP BY` ou une jointure ? »

### B10.E2 — Écris la requête du dernier achat de chaque client, puis celle du top 3 par catégorie 💼 ★★ ⏱️ 10 min
*Fiche §210.4, §210.7 · parcours R*

« Au tableau : écrivez la requête qui rend le dernier achat de chaque client, avec son montant. Puis les trois produits qui se vendent le mieux dans chaque catégorie. Que faites-vous des ex æquo ? »

### B10.E3 — Comment construis-tu un jeu d'entraînement daté sans fuite ? 💼 ★★ ⏱️ 10 min
*Fiche §210.6 · parcours R*

« Vous devez prédire le churn de nos clients à partir de notre base de commandes. Comment construisez-vous la table d'entraînement, et comment vous assurez-vous qu'il n'y a pas de fuite ? »

<a id="notebook"></a>

## Exercices du notebook

Ces exercices sont dans `03_notebook.ipynb`, en quatre parties de difficulté croissante : **lire une table** (B10.8 à B10.10 : premières requêtes, les NULL, ta librairie `sqltools.py`), **combiner les tables** (B10.11 à B10.13 : jointures, requêtes fautives, fenêtres), **du SQL au jeu d'entraînement** (B10.14 à B10.17 : pandas et SQL, la fuite prédite, les features à une date, la fuite mesurée), **hygiène et entretien** (B10.18 à B10.21 : plans d'exécution, classiques d'entretien, tests d'une requête, défi). Chaque requête que tu écris est un texte rangé dans une variable ; la cellule de vérification en lit quelques nombres, puis compare tout le résultat à pandas.

| ID | Titre | Type | ★ | ⏱️ | 🚀 |
|---|---|---|---|---|---|
| B10.8 | Premières requêtes : SELECT, WHERE, ORDER BY, GROUP BY et HAVING sur Penguins et California | 📦 | ★★ | 15 | |
| B10.9 | Prédire : COUNT, AVG, DISTINCT et WHERE devant les NULL | 🔮 | ★ | 10 | |
| B10.10 | query_df et table_profile : une requête en DataFrame, le profil d'une table | 🔨 | ★★ | 25 | |
| B10.11 | Jointures sur la boutique : INNER, LEFT, anti-jointure et CTE | 📦 | ★★ | 20 | |
| B10.12 | Trois requêtes qui mentent : une jointure annulée, des lignes multipliées, une division entière | 🐛 | ★★ | 20 | |
| B10.13 | Fenêtres : le dernier événement par client, le délai entre deux commandes, la moyenne glissante | 📦 | ★★★ | 20 | |
| B10.14 | Le pont pandas ↔ SQL : la même question des deux côtés, puis to_sql | 📦 | ★★ | 15 | |
| B10.15 | Prédire l'AUC d'un modèle de churn quand la jointure regarde l'avenir, puis en production | 🔮 | ★ | 10 | |
| B10.16 | point_in_time_features : les features de chaque client à une date | 🔨 | ★★★ | 30 | |
| B10.17 | La date de référence qui glisse : mesurer la fuite mois après mois | 🔬 | ★★ | 15 | |
| B10.18 | Lire EXPLAIN QUERY PLAN : SCAN ou SEARCH, avant et après un index | 📈 | ★ | 15 | |
| B10.19 | Les classiques d'entretien : doublons, top-k par groupe, rétention par cohorte | 📦 | ★★★ | 20 | |
| B10.20 | Versionner et tester une requête : un fichier .sql, une base minuscule, pytest | 🛠️ | ★★ | 20 | |
| B10.21 | Défi : la table d'entraînement d'un modèle de churn, sans fuite, AUC de test ≥ 0,78 | 🏆 | ★★★ | 40 | |

Tout tourne sur CPU, en moins d'une minute pour tout le notebook ; aucun exercice n'est marqué 🚀.
