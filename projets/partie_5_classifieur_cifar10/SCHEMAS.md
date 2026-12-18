# Mini-projet MP5 — Un classifieur d'images CIFAR-10 de bout en bout — fiche de schémas

[🏠 Accueil](../../README.md) · [📋 Cahier des charges](README.md) · **🖼️ Schémas**

> **Le projet en images.** 5 schémas pour voir, **avant** de commencer, ce qu'on te demande (la mission), comment travailler (le protocole), les idées à avoir en tête, le chemin (le déroulé) et ce qui sera évalué (la grille).
>
> **Ce qu'ils ne montrent pas** : aucun résultat du projet, aucun choix de la solution de référence. Ils reprennent le [cahier des charges](README.md) ; devant une mesure, ils posent la question (« ? ») sans y répondre.

## La mission

![Quatre cartes. Le problème : classer des photos de 32 sur 32 pixels en couleur dans dix classes. Les données : CIFAR-10, 50 000 images d'entraînement, 10 000 de test, une validation de 5 000 coupée dans l'entraînement. La méthode imposée : PyTorch et torchvision dans le package cifarkit, trois fonctions de mylearn. Ce qu'on regarde : la démarche, plus que le score.](schemas/mission.png)

*À regarder : d'après le tableau d'en-tête du cahier des charges.*

## Le protocole

![Six cases : une validation stratifiée de 5 000 images, 500 par classe ; un prétraitement appris sur l'entraînement seul, l'augmentation sur l'entraînement seulement ; les baselines d'abord, une classe constante, un MLP, un petit CNN ; une variable à la fois, à budget égal, chaque run dans runs.csv ; le test ouvert une fois en mode complet ; les graines écrites.](schemas/protocole.png)

*À regarder : c'est le protocole du cahier des charges.*

## Les idées clés

![Quatre modules en ligne : pipeline, découpage, statistiques et DataLoader ; models, des baselines aux blocs résiduels ; train, fit avec le meilleur checkpoint, l'early stopping, le planning et la reprise exacte ; predict, la ligne de commande. Dessous : le modèle livré se recharge et classe une image sans le notebook ni mylearn.](schemas/package.png)

*À regarder : la structure imposée du cahier des charges ; quelle architecture retenir est à décider par toi.*

## Le déroulé

![Une ligne par étape, avec une barre proportionnelle à sa durée : MP5.1 cadrage et baselines, 60 minutes ; MP5.2 pipeline de données, 60 ; MP5.3 boucle d'entraînement, 90 ; MP5.4 architectures, 90 ; MP5.5 recherche et entraînement complet, 90 ; MP5.6 analyse d'erreurs, 60 ; MP5.7 ResNet-18 pré-entraîné, 60 ; MP5.8 livraison, 90.](schemas/etapes.png)

*À regarder : les durées du tableau des étapes.*

## La grille

![Une barre par critère, longue comme ses points : pipeline de données, 3 ; boucle d'entraînement, 4 ; démarche expérimentale, 4 ; performance, au moins 80 % d'accuracy de test exigés en mode complet, 3 ; analyse d'erreurs et robustesse, 3 ; qualité de livraison, 3.](schemas/grille.png)

*À regarder : la grille du cahier des charges ; 80 % est le seuil exigé, pas un résultat.*

---

↩ Retour au [cahier des charges](README.md)
