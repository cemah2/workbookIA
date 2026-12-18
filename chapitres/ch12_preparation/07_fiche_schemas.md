# 12 · Préparation des données — fiche de schémas

[🏠 Accueil](../../README.md) · [📘 Fiche](01_fiche.md) · **🖼️ Schémas** · [📝 Exercices](02_exercices.md) · [💡 Indices](04_indices.md) · [✅ Solutions](05_solutions.md)

> **Le chapitre en images.** 17 images, section par section : les 8 figures et animations de la [fiche](01_fiche.md), et 9 schémas en plus.
>
> À parcourir **après** la fiche, pour fixer les idées, puis pour réviser : devant chaque image, dis ce qu'elle montre avant de lire sa légende. Les figures repliées de la fiche (celles qui répondent à un exercice) restent dans la fiche.
>
> Un schéma ne donne jamais la réponse d'un exercice, d'un ✋ ni l'issue d'un 🔮 : ses nombres, quand il en a, sont ceux de la fiche, ou un exemple que la légende annonce comme choisi.

**Sections** : [12.1](#121--pourquoi-ce-chapitre-) · [12.2](#122--la-règle-dor--apprendre-la-transformation-sur-lentraînement-) · [12.3](#123--les-types-de-données-) · [12.4](#124--le-nettoyage-de-base-) · [12.5](#125--normaliser-et-standardiser-) · [12.6](#126--la-sélection-de-features-) · [12.7](#127--la-réduction-de-dimension-) · [12.8](#128--transformer-puis-revenir-en-arrière-) · [12.9](#129--par-échantillon-par-feature-par-élément) · [12.10](#1210--transformations-et-validation-croisée-) · [12.11](#1211--voir-des-données-en-grande-dimension) · [12.12](#1212--assembler-les-données-avec-pandas-et-sql-) · [12.13](#1213--fabriquer-des-features)

## 12.1 · Pourquoi ce chapitre ?

→ Dans la fiche : [12.1](01_fiche.md#121--pourquoi-ce-chapitre-)

![À gauche, un fichier brut et ses défauts : des manchots sans sexe, des oiseaux sans mesure, des noms d'espèce à rallonge, des dates en texte, des colonnes constantes. Une chaîne mène ensuite à l'entraînement : vérifier et corriger, encoder les catégories, mettre à l'échelle, réduire le nombre de features.](schemas/chemin.png)

*À regarder : ce sont les défauts du fichier penguins_raw.csv cités par la fiche ; aucun modèle ne s'entraîne dessus tel quel.*

## 12.2 · La règle d'or : apprendre la transformation sur l'entraînement ⏩

→ Dans la fiche : [12.2](01_fiche.md#122--la-règle-dor--apprendre-la-transformation-sur-lentraînement-)

![À gauche, les données d'entraînement entrent dans fit, qui apprend les paramètres de la transformation, comme le minimum et le maximum, ou la moyenne et l'écart type. Ces paramètres sont gardés. À droite, transform les applique, inchangés, à l'entraînement, à la validation, au test et aux cas de production.](schemas/regle_or.png)

*À regarder : toute étape de préparation fait partie du modèle et se rejoue à l'identique, jamais réapprise ailleurs.*

## 12.3 · Les types de données ⏩

→ Dans la fiche : [12.3](01_fiche.md#123--les-types-de-données-)

![(a) Trois catégories codées 0, 1 et 2 sur un axe : « pluie » se retrouve entre les deux autres, et « soleil » deux fois plus loin de « neige » que « pluie » ; (b) leurs vecteurs one-hot, aux trois sommets d'un triangle équilatéral de côté √2](figures/onehot_sommets.png)

*À regarder : à gauche, un ordre et des distances que les données n'ont jamais dits ; à droite, trois catégories toutes à la même distance les unes des autres.*

## 12.4 · Le nettoyage de base ⏩

→ Dans la fiche : [12.4](01_fiche.md#124--le-nettoyage-de-base-)

![Cinq cartes : les formats, comme un nombre lu comme du texte ; les orthographes, Adelie et Adelie avec une espace, deux catégories pour l'ordinateur ; les doublons, une ligne copiée qui pèse deux fois ; les valeurs manquantes, une case vide, un point d'interrogation ou une valeur sentinelle ; les points aberrants, à repérer puis à expliquer. Dessous, une note : repérer n'est pas supprimer.](schemas/cinq_verifs.png)

*À regarder : ce sont les cinq vérifications de la §12.4, dans son ordre.*

## 12.5 · Normaliser et standardiser ⏩

→ Dans la fiche : [12.5](01_fiche.md#125--normaliser-et-standardiser-)

![Un nuage en croissant : (a) brut, à la même échelle sur les deux axes, il paraît plat ; (b) après une normalisation min-max, chaque feature va de 0 à 1 ; (c) après une standardisation, chaque feature a une moyenne 0 et un écart-type 1](figures/mises_echelle.png)

*À regarder : en (a), le croissant paraît plat, faute d'échelle commune ; en (b) et (c), sa forme réapparaît.*

![40 valeurs ordinaires et un point aberrant, mis à l'échelle par min-max, par standardisation et par la version robuste (médiane et écart interquartile), sur un même axe ; le point aberrant de la version robuste sort du cadre, à 43](figures/point_aberrant.png)

*À regarder : sur un même axe, le paquet bleu fait 0,05 de large en min-max, 0,34 en standardisation, 2,24 en version robuste ; seule la robuste lui laisse de la place, le point aberrant partant au loin.*

## 12.6 · La sélection de features ⏩

→ Dans la fiche : [12.6](01_fiche.md#126--la-sélection-de-features-)

![À gauche, beaucoup de features. Une sélection, apprise sur l'entraînement seul, en garde quelques-unes. À droite, trois gains : un entraînement plus rapide, un modèle plus lisible, souvent moins d'overfitting. En bas, en rouge, le piège : une sélection qui regarde la cible, faite sur toutes les données, donne un bon score même sur du pur bruit.](schemas/selection.png)

*À regarder : schéma de principe : la sélection fait partie du modèle et obéit à la règle d'or.*

## 12.7 · La réduction de dimension ⏩

→ Dans la fiche : [12.7](01_fiche.md#127--la-réduction-de-dimension-)

![Un nuage centré et allongé ; une droite tourne de 0° à 180° autour de son centre, chaque point est relié à sa projection, et la courbe de la variance des projections se trace à droite : maximum vers 32°, la composante 1, minimum 90° plus loin, la composante 2](figures/anim_droite_tourne.gif)

*Regarde les pieds orange se resserrer quand la droite traverse la largeur du nuage, et la courbe culminer quand elle suit sa longueur. — [version fixe](figures/anim_droite_tourne.png) · [pas à pas](figures/anim_droite_tourne_pas.png) · à ton rythme dans le notebook (cellule 🎞️)*

![Part de variance expliquée par chacune des 10 composantes d'un dataset synthétique, et sa part cumulée](figures/variance_expliquee.png)

*À regarder : dix features mesurées, mais seulement trois barres hautes ; la courbe cumulée passe 90 % à la troisième.*

![Whitening : (a) un nuage corrélé et ses axes principaux ; (b) ses coordonnées PCA ; (c) après whitening](figures/blanchiment.png)

*À regarder : de (b) à (c), le nuage allongé devient rond.*

![Les « chiffres propres » : l'image moyenne et six composantes, puis un 3 et un 7 que la PCA n'a pas vus, reconstruits avec k = 1 à 40 composantes, et l'original](figures/chiffres_propres.png)

*À regarder : le 3 devient lisible vers k = 10, alors que l'image a 64 pixels.*

## 12.8 · Transformer, puis revenir en arrière ⏩

→ Dans la fiche : [12.8](01_fiche.md#128--transformer-puis-revenir-en-arrière-)

![Une chaîne : la cible y, un transformateur appris sur l'entraînement, la cible transformée z, le modèle qui prédit z chapeau, le chemin inverse du même transformateur, la prédiction y chapeau dans l'unité d'origine. Une note : un transformateur par grandeur, chacun appris sur l'entraînement.](schemas/inverse.png)

*À regarder : schéma de principe : on prédit dans l'unité transformée, puis on revient à l'unité qu'on rapporte.*

## 12.9 · Par échantillon, par feature, par élément

→ Dans la fiche : [12.9](01_fiche.md#129--par-échantillon-par-feature-par-élément)

![Trois copies d'un même tableau de n lignes et p colonnes. Par feature : une colonne surlignée, transformée à partir de ses valeurs sur l'entraînement, comme une standardisation ; elle demande un fit. Par échantillon : une ligne surlignée, transformée à partir d'elle-même, comme Normalizer. Par élément : une case, la même formule partout, comme des grammes en kilogrammes.](schemas/trois_decoupes.png)

*À regarder : les exemples sont ceux de la §12.9 ; seule la découpe par feature apprend des paramètres sur les autres exemples.*

## 12.10 · Transformations et validation croisée ⏩

→ Dans la fiche : [12.10](01_fiche.md#1210--transformations-et-validation-croisée-)

![Trois tours de validation croisée sur trois folds. À chaque tour, le pipeline entier, mise à l'échelle et modèle, est ajusté sur deux folds, puis évalué sur le troisième, qui n'a servi à rien d'autre. En bas, en rouge, la fuite : une mise à l'échelle ajustée sur tout le dataset avant le découpage voit déjà les folds d'évaluation.](schemas/cv_pipeline.png)

*À regarder : exemple choisi pour l'image, avec 3 folds ; la fiche et ses exercices en prennent d'autres.*

## 12.11 · Voir des données en grande dimension

→ Dans la fiche : [12.11](01_fiche.md#1211--voir-des-données-en-grande-dimension)

![Les 1 797 petits chiffres de scikit-learn vus en 2D par une PCA (groupes mêlés), par t-SNE et par UMAP (groupes séparés)](figures/pca_tsne_umap.png)

*À regarder : les dix couleurs mêlées à gauche, séparées au milieu et à droite ; les écarts entre groupes, eux, ne veulent rien dire.*

## 12.12 · Assembler les données avec pandas et SQL ⏩

→ Dans la fiche : [12.12](01_fiche.md#1212--assembler-les-données-avec-pandas-et-sql-)

![Deux petites tables : des ventes, avec une colonne magasin, et des magasins, avec leur ville. Une jointure sur la clé magasin donne une table assemblée où chaque vente porte la ville de son magasin. Dessous, la même opération en pandas, merge, et en SQL, JOIN … ON ; une date écrite en texte se convertit avec pd.to_datetime.](schemas/assembler.png)

*À regarder : les tables sont schématiques : une clé commune relie une ligne de l'une aux lignes de l'autre.*

## 12.13 · Fabriquer des features

→ Dans la fiche : [12.13](01_fiche.md#1213--fabriquer-des-features)

![Deux colonnes. Sans fit, ce qui se calcule à partir d'une seule ligne : le logarithme de 1 plus x d'une variable asymétrique, un rapport entre deux colonnes, le jour de la semaine d'une date. Avec fit, ce qui utilise d'autres lignes, comme une moyenne par groupe : elle s'apprend sur l'entraînement, selon la règle d'or.](schemas/fabriquer.png)

*À regarder : nettoyer ne crée aucune information ; fabriquer des features en crée, à partir de ce qu'on sait du problème.*

---

**Et maintenant ?** Les [📝 exercices](02_exercices.md), puis ta copie du notebook. ↩ Retour à la [📘 fiche](01_fiche.md).
