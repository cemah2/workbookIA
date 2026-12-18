# 3 · Probabilités et mesure de la qualité — fiche de schémas

[🏠 Accueil](../../README.md) · [📘 Fiche](01_fiche.md) · **🖼️ Schémas** · [📝 Exercices](02_exercices.md) · [💡 Indices](04_indices.md) · [✅ Solutions](05_solutions.md)

> **Le chapitre en images.** 15 images, section par section : les 9 figures et animations de la [fiche](01_fiche.md), et 6 schémas en plus.
>
> À parcourir **après** la fiche, pour fixer les idées, puis pour réviser : devant chaque image, dis ce qu'elle montre avant de lire sa légende. Les figures repliées de la fiche (celles qui répondent à un exercice) restent dans la fiche.
>
> Un schéma ne donne jamais la réponse d'un exercice, d'un ✋ ni l'issue d'un 🔮 : ses nombres, quand il en a, sont ceux de la fiche, ou un exemple que la légende annonce comme choisi.

**Sections** : [3.1](#31--pourquoi-ce-chapitre--) · [3.2](#32--lancer-des-fléchettes) · [3.3](#33--probabilité-simple) · [3.4](#34--probabilité-conditionnelle) · [3.5](#35--probabilité-jointe) · [3.6](#36--probabilité-marginale-et-tables-de-contingence) · [3.7](#37--mesurer-la-qualité-dun-classifieur) · [3.8](#38--appliquer-la-matrice-de-confusion--le-piège-de-la-prévalence-) · [3.9](#39--la-courbe-roc-et-lauc) · [3.10](#310--la-courbe-precision-recall-et-laverage-precision) · [3.11](#311--la-calibration-des-probabilités)

## 3.1 · Pourquoi ce chapitre ? ⏩

→ Dans la fiche : [3.1](01_fiche.md#31--pourquoi-ce-chapitre--)

![Une échelle de 0 à 1 : 0, l'impossible ; 1, le certain ; entre les deux, un degré de confiance. Dessous, trois cartes : predict_proba renvoie une probabilité par classe ; stratify garde la part de chaque classe ; beaucoup de méthodes supposent des données i.i.d. Une note : une confiance de 90 % est calibrée si environ 9 paris sur 10 se réalisent.](schemas/partout.png)

*À regarder : les exemples sont ceux de la fiche ; la calibration revient à la §3.11.*

## 3.2 · Lancer des fléchettes

→ Dans la fiche : [3.2](01_fiche.md#32--lancer-des-fléchettes)

![Fléchettes uniformes sur un mur portant deux taches A et B](figures/flechettes.png)

*À regarder : le même mur trois fois ; au centre, on ne garde que les fléchettes de B, à droite celles de A ; les fléchettes violettes, dans les deux taches, sont les mêmes 46 sur les deux panneaux.*

## 3.3 · Probabilité simple

→ Dans la fiche : [3.3](01_fiche.md#33--probabilité-simple)

![Un mur rectangulaire et une tache A dessinée dessus. P de A est l'aire de A divisée par l'aire du mur. À côté, le contraire, non A, est tout le reste du mur : sa probabilité vaut 1 moins P de A.](schemas/aire.png)

*À regarder : schéma de principe, sans dimensions : la fléchette tombe au hasard, uniformément, sur le mur.*

## 3.4 · Probabilité conditionnelle

→ Dans la fiche : [3.4](01_fiche.md#34--probabilité-conditionnelle)

![Deux panneaux avec les mêmes taches A et B qui se recouvrent. À gauche, sachant B : seule la tache B compte ; P de A sachant B est l'aire de la partie commune divisée par l'aire de B. À droite, sachant A : on divise la même partie commune par l'aire de A. Même numérateur, dénominateurs différents.](schemas/conditionnelle.png)

*À regarder : schéma de principe : l'ordre compte, parce que le « mur » change. Les tailles des taches sont arbitraires.*

## 3.5 · Probabilité jointe

→ Dans la fiche : [3.5](01_fiche.md#35--probabilité-jointe)

![Une chaîne de trois boîtes : le mur entier ; tomber dans B, avec la probabilité P de B ; puis, parmi les fléchettes de B, tomber aussi dans A, avec la probabilité P de A sachant B. Au bout, la partie commune : P de A et B égale P de A sachant B fois P de B. Dessous, le même chemin en passant d'abord par A.](schemas/produit.png)

*À regarder : schéma de principe : les deux chemins mènent à la même partie commune, d'où P(A, B) = P(B, A).*

## 3.6 · Probabilité marginale et tables de contingence

→ Dans la fiche : [3.6](01_fiche.md#36--probabilité-marginale-et-tables-de-contingence)

![Un tableau à deux lignes, femelle et mâle, et trois colonnes, Adélie, Chinstrap et Gentoo, avec une ligne et une colonne de totaux. Une case divisée par le total général donne une probabilité jointe ; un total de ligne ou de colonne divisé par le total donne une marginale ; une case divisée par le total de sa ligne donne une probabilité conditionnelle.](schemas/contingence.png)

*À regarder : les comptages sont laissés vides : ce qui compte est la case par laquelle on divise.*

## 3.7 · Mesurer la qualité d'un classifieur

→ Dans la fiche : [3.7](01_fiche.md#37--mesurer-la-qualité-dun-classifieur)

![La matrice de confusion du filtre anti-spam, positifs d'abord puis dans la disposition de scikit-learn](figures/matrice_confusion.png)

*À regarder : les mêmes quatre nombres, deux dispositions ; la diagonale reste celle des bonnes réponses, mais TP change de coin.*

![Le seuil glisse de droite à gauche sur deux densités de scores (négatifs en gris, positifs en bleu) ; les quatre aires TP, FP, FN, TN se recolorent, precision et recall changent, et un point orange parcourt la courbe ROC et la courbe precision-recall](figures/anim_seuil.gif)

*Regarde le point orange : à chaque position du seuil, il se déplace sur la courbe ROC et sur la courbe precision-recall ; une courbe, c'est l'ensemble des seuils, et monter le seuil échange du rappel contre de la precision. — [version fixe](figures/anim_seuil.png) · [pas à pas](figures/anim_seuil_pas.png) · à ton rythme dans le notebook (cellule 🎞️)*

![Deux barres, precision 0,9 et recall 0,1 ; la moyenne ordinaire (0,50) en pointillé gris, le F1 (0,18) en trait orange, bien plus bas](figures/f1_vs_moyenne.png)

*À regarder : la ligne orange du F1 reste collée à la barre la plus basse ; la moyenne ordinaire, elle, se laisse tirer vers le haut par la precision.*

![Lignes de même F1, et F1 comparé à la moyenne ordinaire](figures/f1.png)

*À regarder : à gauche, les lignes de même F1 sont des coudes : avec une precision de 0,2, même un recall de 1 ne donne que 0,33 ; à droite, le F1 (bleu) colle à la plus petite des deux mesures, loin de la moyenne ordinaire quand elles diffèrent.*

## 3.8 · Appliquer la matrice de confusion : le piège de la prévalence ⏩

→ Dans la fiche : [3.8](01_fiche.md#38--appliquer-la-matrice-de-confusion--le-piège-de-la-prévalence-)

![L'arbre des 10 000 : 10 000 personnes, 200 malades et 9 800 saines, puis 180 et 20 chez les malades, 490 et 9 310 chez les saines ; les deux cases « test positif » sont encadrées : 670 positifs, dont 180 malades](figures/arbre_10000.png)

*À regarder : les deux cadres orange ; les faux positifs (490) sont plus nombreux que les vrais (180), parce que 5 % d'une grande population pèse plus que 90 % d'une petite.*

![Precision et NPV d'un même test selon la prévalence](figures/prevalence.png)

*À regarder : le **même** test ; à 2 % de malades, sa precision tombe à 0,27 alors que sa NPV reste au-dessus de 0,99 : la prévalence pèse sur la precision, presque pas sur la NPV.*

## 3.9 · La courbe ROC et l'AUC

→ Dans la fiche : [3.9](01_fiche.md#39--la-courbe-roc-et-lauc)

![À gauche, quatre exemples triés par score décroissant : positif, négatif, positif, négatif. À droite, la courbe ROC part de zéro, zéro ; chaque positif la fait monter d'un cran, chaque négatif la fait avancer d'un cran vers la droite. Un trait pointillé, la diagonale, montre un classifieur au hasard. L'aire sous la courbe, l'AUC, est la part des paires positif, négatif bien rangées.](schemas/roc_pas.png)

*À regarder : exemple choisi pour l'image (quatre scores, pas ceux du mini-exemple de la fiche) : 3 paires sur 4 bien rangées.*

## 3.10 · La courbe precision-recall et l'average precision

→ Dans la fiche : [3.10](01_fiche.md#310--la-courbe-precision-recall-et-laverage-precision)

![Mêmes scores, deux prévalences : courbes ROC et precision-recall](figures/roc_pr.png)

*À regarder : les deux ROC se superposent (AUC 0,86 et 0,85), les deux courbes PR non (AP 0,86 et 0,18) : c'est la PR qui voit que les positifs sont rares.*

## 3.11 · La calibration des probabilités

→ Dans la fiche : [3.11](01_fiche.md#311--la-calibration-des-probabilités)

![Diagramme de fiabilité d'un modèle calibré et d'un modèle trop sûr de lui](figures/calibration.png)

*À regarder : la courbe orange est **au-dessus** de la diagonale à gauche et **en dessous** à droite : le modèle trop sûr de lui exagère dans les deux sens, ce que confirme son histogramme entassé près de 0 et de 1.*

---

**Et maintenant ?** Les [📝 exercices](02_exercices.md), puis ta copie du notebook. ↩ Retour à la [📘 fiche](01_fiche.md).
