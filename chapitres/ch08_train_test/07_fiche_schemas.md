# 8 · Entraînement et test — fiche de schémas

[🏠 Accueil](../../README.md) · [📘 Fiche](01_fiche.md) · **🖼️ Schémas** · [📝 Exercices](02_exercices.md) · [💡 Indices](04_indices.md) · [✅ Solutions](05_solutions.md)

> **Le chapitre en images.** 8 images, section par section : les 6 figures et animations de la [fiche](01_fiche.md), et 2 schémas en plus.
>
> À parcourir **après** la fiche, pour fixer les idées, puis pour réviser : devant chaque image, dis ce qu'elle montre avant de lire sa légende. Les figures repliées de la fiche (celles qui répondent à un exercice) restent dans la fiche.
>
> Un schéma ne donne jamais la réponse d'un exercice, d'un ✋ ni l'issue d'un 🔮 : ses nombres, quand il en a, sont ceux de la fiche, ou un exemple que la légende annonce comme choisi.

**Sections** : [8.1](#81--pourquoi-ce-chapitre-) · [8.2](#82--la-boucle-dentraînement-) · [8.3](#83--le-jeu-de-test-) · [8.4](#84--le-jeu-de-validation-) · [8.5](#85--la-validation-croisée-) · [8.6](#86--utiliser-les-résultats-du-test-)

## 8.1 · Pourquoi ce chapitre ?

→ Dans la fiche : [8.1](01_fiche.md#81--pourquoi-ce-chapitre-)

![Deux étapes. L'entraînement ajuste les paramètres du modèle aux exemples dont on dispose ; au départ, ces paramètres n'ont aucune valeur utile. L'évaluation répond à une autre question : que vaut ce modèle sur des cas qu'il ne connaît pas, comme les e-mails de demain ou une maison pas encore en vente.](schemas/deux_gestes.png)

*À regarder : les deux gestes sont indissociables ; à partir de la §8.4, la validation prend un sens précis.*

## 8.2 · La boucle d'entraînement ⏩

→ Dans la fiche : [8.2](01_fiche.md#82--la-boucle-dentraînement-)

![Une boucle de quatre boîtes : un mini-batch d'exemples ; le modèle prédit ; on compare la prédiction au label, ce qui donne l'erreur ; l'optimiseur transforme l'erreur en correction des paramètres, puis on passe au mini-batch suivant. Autour, un cadre : une epoch est un passage complet sur les exemples d'entraînement.](schemas/boucle.png)

*À regarder : schéma de principe : l'optimiseur a besoin de trois ingrédients, la réponse du modèle, la bonne réponse et les paramètres.*

## 8.3 · Le jeu de test ⏩

→ Dans la fiche : [8.3](01_fiche.md#83--le-jeu-de-test-)

![Deux schémas côte à côte : à gauche, le flux d'entraînement, où l'erreur remonte vers l'optimiseur qui change les paramètres ; à droite, le flux de test, où le modèle est figé et l'erreur ne sert qu'à compter](figures/boucle.png)

*À regarder : la flèche orange « les paramètres changent » existe à gauche et pas à droite ; au test, rien ne remonte vers le modèle.*

![Radiographie d'un pipeline : les données brutes passent au découpage, puis une voie d'entraînement (prétraitement, sélection des features, modèle) et une voie de test (mêmes transformations, score une fois) ; six flèches rouges numérotées remontent du test ou du futur vers l'entraînement : prétraitement ajusté sur tout, features choisies sur tout, choix sur le score de test, doublons, groupe coupé en deux, feature connue après coup](figures/radiographie_fuites.png)

*À regarder : les pointillés gris descendent (ce que `fit` a appris s'applique au test) ; les flèches rouges vont toutes vers ce qui construit le modèle : cinq remontent du test, la sixième fait entrer dans les données une information du futur. Chacune est une fuite.*

## 8.4 · Le jeu de validation ⏩

→ Dans la fiche : [8.4](01_fiche.md#84--le-jeu-de-validation-)

![Trois histogrammes du meilleur score de validation de K réglages qui ont tous la même accuracy réelle, 0,75 : avec K = 1 il est centré sur 0,75, avec K = 5 puis 25 il se décale vers la droite](figures/optimisme.png)

*À regarder : le trait pointillé, la vraie accuracy de chaque réglage, reste à 0,75 ; c'est le choix du maximum qui pousse la courbe vers la droite. Dans le notebook, après 🔮 8.17, tu fais varier K et la taille de la validation.*

## 8.5 · La validation croisée ⏩

→ Dans la fiche : [8.5](01_fiche.md#85--la-validation-croisée-)

![Deux panneaux, 20 exemples (15 ronds, 5 triangles) et 5 folds : à chaque tour, une ligne s'ajoute où 4 exemples orange valident un modèle neuf entraîné sur les 16 bleus ; à gauche, une k-fold mélangée donne 0 ou 2 triangles selon le fold ; à droite, une k-fold stratifiée met exactement un triangle dans chaque fold](figures/anim_folds.gif)

*Regarde le fold orange glisser d'un tour à l'autre, puis compare les nombres de ▲ en bout de ligne : de 0 à 2 à gauche, un partout à droite. — [version fixe](figures/anim_folds.png) · [pas à pas](figures/anim_folds_pas.png) · à ton rythme dans le notebook (cellule 🎞️)*

![Trois découpages des mêmes 24 exemples rangés dans l'ordre du temps et répartis en quatre groupes : une k-fold mélangée, GroupKFold et TimeSeriesSplit](figures/donnees_dependantes.png)

*À regarder : en (a), chaque groupe coloré a des membres orange et bleus au même tour ; en (b), un groupe entier valide à la fois ; en (c), l'orange est toujours à droite du bleu.*

## 8.6 · Utiliser les résultats du test ⏩

→ Dans la fiche : [8.6](01_fiche.md#86--utiliser-les-résultats-du-test-)

![Test par permutation sur 20 désaccords (B en gagne 15, A en gagne 5) : à chaque image, une permutation échange au hasard les réponses de A et de B sur certains désaccords ; l'histogramme des écarts obtenus se construit, les permutations aussi extrêmes que l'écart observé de 10 sont en orange, et la p-valeur se stabilise vers 0,04](figures/anim_permutation.gif)

*Regarde l'histogramme se remplir : les barres orange, au-delà des traits rouges de l'écart observé, ne pèsent qu'environ 4 % des permutations ; c'est la p-valeur. — [version fixe](figures/anim_permutation.png) · [pas à pas](figures/anim_permutation_pas.png) · à ton rythme dans le notebook (cellule 🎞️)*

---

**Et maintenant ?** Les [📝 exercices](02_exercices.md), puis ta copie du notebook. ↩ Retour à la [📘 fiche](01_fiche.md).
