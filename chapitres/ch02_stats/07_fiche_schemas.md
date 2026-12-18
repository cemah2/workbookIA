# 2 · Hasard et statistiques de base — fiche de schémas

[🏠 Accueil](../../README.md) · [📘 Fiche](01_fiche.md) · **🖼️ Schémas** · [📝 Exercices](02_exercices.md) · [💡 Indices](04_indices.md) · [✅ Solutions](05_solutions.md)

> **Le chapitre en images.** 13 images, section par section : les 10 figures et animations de la [fiche](01_fiche.md), et 3 schémas en plus.
>
> À parcourir **après** la fiche, pour fixer les idées, puis pour réviser : devant chaque image, dis ce qu'elle montre avant de lire sa légende. Les figures repliées de la fiche (celles qui répondent à un exercice) restent dans la fiche.
>
> Un schéma ne donne jamais la réponse d'un exercice, d'un ✋ ni l'issue d'un 🔮 : ses nombres, quand il en a, sont ceux de la fiche, ou un exemple que la légende annonce comme choisi.

**Sections** : [2.1](#21--pourquoi-des-statistiques-) · [2.2](#22--variables-aléatoires-) · [2.3](#23--quelques-lois-usuelles) · [2.4](#24--dépendance) · [2.5](#25--tirages-avec-et-sans-remise-) · [2.6](#26--le-bootstrap-) · [2.7](#27--espaces-de-grande-dimension) · [2.8](#28--covariance-et-corrélation-) · [2.9](#29--le-quartet-danscombe)

## 2.1 · Pourquoi des statistiques ?

→ Dans la fiche : [2.1](01_fiche.md#21--pourquoi-des-statistiques-)

![À gauche, avant tout modèle, trois regards sur les données : describe, deux histogrammes, un nuage de points. À droite, quatre cartes pour le hasard du machine learning : les poids initialisés au hasard, les exemples mélangés à chaque epoch, le découpage entraînement et test tiré au sort, un modèle de langage qui tire chaque mot. En bas, la graine qui permet de refaire exactement le même tirage.](schemas/hasard_partout.png)

*À regarder : ce sont les quatre sources de hasard que la fiche cite ; la graine les rend reproductibles.*

## 2.2 · Variables aléatoires ⏩

→ Dans la fiche : [2.2](01_fiche.md#22--variables-aléatoires-)

![Masse et longueur de nageoire des manchots : moyenne et médiane](figures/moyenne_mediane.png)

*À regarder : à gauche, la longue queue des manchots lourds tire la moyenne (trait plein) à droite de la médiane (pointillés) ; à droite, aucune des deux ne tombe sur une bosse : deux espèces mêlées, un seul nombre ne suffit pas.*

![Comptages des manchots par île, puis probabilités, puis roue](figures/distribution_discrete.png)

*À regarder : les trois panneaux ont les mêmes proportions ; seul l'axe change, des effectifs (344 en tout) aux probabilités (somme 1), puis aux parts de la roue.*

## 2.3 · Quelques lois usuelles

→ Dans la fiche : [2.3](01_fiche.md#23--quelques-lois-usuelles)

![La règle 68-95-99,7 et une densité qui dépasse 1](figures/densite_normale.png)

*À regarder : à gauche, les trois bandes centrées sur μ et leur part des tirages ; à droite, une cloche étroite dont la hauteur dépasse 1.*

![Deux listes de huit masses de même moyenne, dessinées en points sur un axe : la liste A est serrée autour de 4 000 g, la liste B s'étale de 3 400 à 4 600 g](figures/dispersion.png)

*Figure de la fiche. Deux listes de huit masses de même moyenne, dessinées en points sur un axe : la liste A est serrée autour de 4 000 g, la liste B s'étale de 3 400 à 4 600 g.*

## 2.4 · Dépendance

→ Dans la fiche : [2.4](01_fiche.md#24--dépendance)

![À gauche, une seule loi, une urne, d'où partent des tirages indépendants : les exemples d'entraînement et ceux de test viennent de la même source. À droite, deux façons de casser l'hypothèse : des tirages dépendants, comme le même animal mesuré deux fois ou des mesures qui se suivent dans le temps, et une loi qui change entre l'entraînement et l'usage.](schemas/iid.png)

*À regarder : schéma de principe : c'est l'hypothèse i.i.d. qui permet de croire qu'un score de test vaut pour la suite.*

## 2.5 · Tirages avec et sans remise ⏩

→ Dans la fiche : [2.5](01_fiche.md#25--tirages-avec-et-sans-remise-)

![Deux urnes de quatre objets, A, B, C et D. Avec remise : on tire, on note, on remet ; un même objet peut sortir deux fois et les tirages restent indépendants ; c'est le bootstrap. Sans remise : on tire et on garde ; chaque objet sort au plus une fois ; c'est le découpage entraînement et test et la formation des mini-batches d'une epoch.](schemas/remise.png)

*À regarder : les usages viennent du tableau de la fiche ; le nombre de résultats possibles se calcule en ✏️ 2.6.*

## 2.6 · Le bootstrap ⏩

→ Dans la fiche : [2.6](01_fiche.md#26--le-bootstrap-)

![Vingt temps de trajet ; à chaque image, un rééchantillon tiré avec remise s'allume (certains points pris deux ou trois fois, d'autres jamais) et sa moyenne tombe dans l'histogramme de droite ; après 200 rééchantillons, l'intervalle qui contient 95 % des moyennes se dessine](figures/anim_bootstrap.gif)

*Regarde les points orange : à chaque rééchantillon, certains des 20 temps sont pris plusieurs fois (le chiffre dans le point), d'autres jamais, et la moyenne change un peu ; l'histogramme de droite est la distribution bootstrap, bien plus étroite que les données. — [version fixe](figures/anim_bootstrap.png) · [pas à pas](figures/anim_bootstrap_pas.png) · à ton rythme dans le notebook (cellule 🎞️)*

![Distribution bootstrap d'une moyenne et intervalle à 95 %](figures/bootstrap.png)

*À regarder : la bande verte, l'intervalle à 95 %, est centrée sur la moyenne de l'échantillon (22,0), pas sur la vraie moyenne (25) ; elle la contient, de justesse.*

## 2.7 · Espaces de grande dimension

→ Dans la fiche : [2.7](01_fiche.md#27--espaces-de-grande-dimension)

![Un pixel est un point sur une droite, deux pixels un point dans un plan, trois pixels un point dans un cube ; avec 784 pixels on ne dessine plus, mais la distance entre deux « 1 » (1,6) reste plus petite qu'entre un « 1 » et un « 8 » (7,5)](figures/grande_dimension.png)

*À regarder : chaque pixel ajoute un axe ; à 784 axes, on ne dessine plus, mais la distance garde un sens, et elle range les images.*

![Une image de MNIST et le vecteur de ses 784 pixels](figures/image_point.png)

*À regarder : la même image, ses lignes mises bout à bout : pour le modèle, c'est une liste de 784 nombres, un point d'un espace à 784 dimensions.*

## 2.8 · Covariance et corrélation ⏩

→ Dans la fiche : [2.8](01_fiche.md#28--covariance-et-corrélation-)

![Six nuages de points et leur corrélation](figures/correlations.png)

*À regarder : de gauche à droite, le nuage se desserre puis se renverse ; le dernier est une parabole,* $r \approx 0$ *et pourtant* $y$ *dépend de* $x$*. Dans le notebook, avant 2.27, un curseur te fait déformer un nuage de −1 à 1.*

## 2.9 · Le quartet d'Anscombe

→ Dans la fiche : [2.9](01_fiche.md#29--le-quartet-danscombe)

![Le quartet d'Anscombe](figures/anscombe.png)

*À regarder : la même droite orange et le même r = 0,82 sur les quatre ; seul le I mérite une droite (II est une courbe, III une droite et un point aberrant, IV un seul point qui fait tout).*

---

**Et maintenant ?** Les [📝 exercices](02_exercices.md), puis ta copie du notebook. ↩ Retour à la [📘 fiche](01_fiche.md).
