# B10 · SQL et la donnée avant le modèle — fiche de schémas

[🏠 Accueil](../../README.md) · [📘 Fiche](01_fiche.md) · **🖼️ Schémas** · [📝 Exercices](02_exercices.md) · [💡 Indices](04_indices.md) · [✅ Solutions](05_solutions.md)

> **Le chapitre en images.** 7 images, section par section : les 5 figures et animations de la [fiche](01_fiche.md), et 2 schémas en plus.
>
> À parcourir **après** la fiche, pour fixer les idées, puis pour réviser : devant chaque image, dis ce qu'elle montre avant de lire sa légende. Les figures repliées de la fiche (celles qui répondent à un exercice) restent dans la fiche.
>
> Un schéma ne donne jamais la réponse d'un exercice, d'un ✋ ni l'issue d'un 🔮 : ses nombres, quand il en a, sont ceux de la fiche, ou un exemple que la légende annonce comme choisi.

**Sections** : [210.1](#2101--le-modèle-relationnel-en-une-page--tables-lignes-types-clés-primaires-et-étrangères-schéma-) · [210.2](#2102--lire-une-table--select-where-order-by-limit--agrégats-group-by-having--les-null-) · [210.3](#2103--combiner--jointures-inner-left-anti-jointure-sous-requêtes-et-cte-with-) · [210.4](#2104--fenêtres--row_number-lag-moyennes-glissantes--le-dernier-événement-par-client-) · [210.5](#2105--le-pont-pandas--sql--read_sql-to_sql-paramètres--quand-faire-quoi-) · [210.6](#2106--un-jeu-dentraînement-sans-fuite--features-à-une-date-point-in-time-la-jointure-qui-regarde-lavenir-) · [210.7](#2107--hygiène-et-entretien--index-explain-query-plan-doublons-top-k-par-groupe-rétention-par-cohorte-)

## 210.1 · Le modèle relationnel en une page : tables, lignes, types, clés primaires et étrangères, schéma ⏩

→ Dans la fiche : [210.1](01_fiche.md#2101--le-modèle-relationnel-en-une-page--tables-lignes-types-clés-primaires-et-étrangères-schéma-)

![Deux tables. Clients : id_client, clé primaire, et ville. Commandes : id_commande, clé primaire, id_client, clé étrangère, et montant. Une flèche relie la colonne id_client des commandes à la clé primaire des clients : chaque commande renvoie à un client existant.](schemas/schema_bd.png)

*À regarder : un schéma choisi pour l'image ; celui de la boutique du notebook a quatre tables.*

## 210.2 · Lire une table : SELECT, WHERE, ORDER BY, LIMIT ; agrégats, GROUP BY, HAVING ; les NULL ⏩

→ Dans la fiche : [210.2](01_fiche.md#2102--lire-une-table--select-where-order-by-limit--agrégats-group-by-having--les-null-)

![À gauche, la requête groupée comme on l'écrit, de SELECT à LIMIT ; à droite, l'ordre où elle s'exécute, de FROM à LIMIT ; les flèches se croisent, SELECT passe de la première ligne à la cinquième étape](figures/ordre_logique.png)

*À regarder : la flèche orange. `SELECT` s'écrit en premier et s'exécute presque en dernier ; chaque clause ne voit que ce que les étapes d'avant ont produit.*

## 210.3 · Combiner : jointures (INNER, LEFT, anti-jointure), sous-requêtes et CTE (WITH) ⏩

→ Dans la fiche : [210.3](01_fiche.md#2103--combiner--jointures-inner-left-anti-jointure-sous-requêtes-et-cte-with-)

![Une table de quatre clients (10 à 13) et une de quatre commandes (clients 10, 10, 11 et 15) ; JOIN rend trois lignes, LEFT JOIN cinq (les clients 12 et 13 complétés par NULL), l'anti-jointure deux (les clients 12 et 13)](figures/jointures.png)

*À regarder : la commande 104, dont le client 15 n'existe pas, disparaît de toutes les jointures qui partent des clients ; le client 10, qui a deux commandes, apparaît deux fois.*

## 210.4 · Fenêtres : ROW_NUMBER, LAG, moyennes glissantes ; le dernier événement par client ⏩

→ Dans la fiche : [210.4](01_fiche.md#2104--fenêtres--row_number-lag-moyennes-glissantes--le-dernier-événement-par-client-)

![Sept achats de deux clients X et Y : à gauche la table, au milieu GROUP BY client qui la réduit à deux lignes de sommes, à droite une fenêtre qui garde les sept lignes et ajoute le cumul par client et la date de l'achat précédent (LAG), NULL à la première ligne de chaque client](figures/fenetre_vs_groupby.png)

*À regarder : le cumul repart à zéro au premier achat de Y, et `LAG` vaut `NULL` à la première ligne de chaque client : `PARTITION BY` sépare les clients.*

## 210.5 · Le pont pandas ↔ SQL : read_sql, to_sql, paramètres ; quand faire quoi ⏩

→ Dans la fiche : [210.5](01_fiche.md#2105--le-pont-pandas--sql--read_sql-to_sql-paramètres--quand-faire-quoi-)

![Une chaîne : la base, où SQL filtre, joint et agrège ; quelques lignes seulement voyagent ; un DataFrame, où pandas prépare les features, trace et entraîne. Dessous, la bonne façon de passer une valeur : un paramètre point d'interrogation avec un tuple, jamais une f-string.](schemas/pont.png)

*À regarder : schéma de principe de la §210.5.*

## 210.6 · Un jeu d'entraînement sans fuite : features à une date (point-in-time), la jointure qui regarde l'avenir ⏩

→ Dans la fiche : [210.6](01_fiche.md#2106--un-jeu-dentraînement-sans-fuite--features-à-une-date-point-in-time-la-jointure-qui-regarde-lavenir-)

![Trois clients, leurs commandes sur une année ; une date de référence glisse de mois en mois, avec la fenêtre des features (bleue) avant elle et celle du label (verte) après ; à droite, pour chaque client, le compte « à la date » et le compte « sans date », plus grand dès qu'une commande est dans le futur](figures/anim_jointure_avenir.gif)

*Regarde les points orange, l'avenir de la date de référence : le compte « sans date » les ajoute, et l'écart avec le compte honnête dit presque ce que le label va découvrir (il compte aussi les commandes d'après l'horizon). — [version fixe](figures/anim_jointure_avenir.png) · [pas à pas](figures/anim_jointure_avenir_pas.png) · à ton rythme dans le notebook (cellule 🎞️)*

## 210.7 · Hygiène et entretien : index, EXPLAIN QUERY PLAN, doublons, top-k par groupe, rétention par cohorte ⏩

→ Dans la fiche : [210.7](01_fiche.md#2107--hygiène-et-entretien--index-explain-query-plan-doublons-top-k-par-groupe-rétention-par-cohorte-)

![La même recherche du client 42 dans une table inventée de 27 commandes : sans index, les 27 lignes sont lues ; avec un index, un arbre de clés triées à 3 clés par page, 3 pages sont lues, puis une seule ligne](figures/index_scan_search.png)

*À regarder : les cases orange, ce que la base lit. L'index ne change pas la table : il en garde une copie triée, où l'on descend au lieu de tout parcourir. Table inventée.*

---

**Et maintenant ?** Les [📝 exercices](02_exercices.md), puis ta copie du notebook. ↩ Retour à la [📘 fiche](01_fiche.md).
