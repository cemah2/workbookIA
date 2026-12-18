# Mini-projet MP2 — Prix des logements californiens : un protocole d'évaluation honnête — fiche de schémas

[🏠 Accueil](../../README.md) · [📋 Cahier des charges](README.md) · **🖼️ Schémas**

> **Le projet en images.** 5 schémas pour voir, **avant** de commencer, ce qu'on te demande (la mission), comment travailler (le protocole), les idées à avoir en tête, le chemin (le déroulé) et ce qui sera évalué (la grille).
>
> **Ce qu'ils ne montrent pas** : aucun résultat du projet, aucun choix de la solution de référence. Ils reprennent le [cahier des charges](README.md) ; devant une mesure, ils posent la question (« ? ») sans y répondre.

## La mission

![Quatre cartes. Le problème : la valeur médiane des logements d'un district californien, avec une erreur honnête. Les données : California Housing, 20 640 districts, 8 mesures, une cible plafonnée. La méthode imposée : des modèles linéaires de mylearn, des features polynomiales, des zones par k-means. Le cœur du projet : le protocole.](schemas/mission.png)

*À regarder : d'après le tableau d'en-tête du cahier des charges.*

## Le protocole

![Une frise. D'abord, tirer 20 % des districts comme test, graine 2026, et commiter test_indices.npy seul, avant toute exploration. Ensuite, le coffre ne rend que l'entraînement : toutes les décisions se prennent en validation croisée à 5 folds, les mêmes pour tous les modèles, avec la règle d'une erreur type. Enfin, à l'étape MP2.6, le coffre s'ouvre une seule fois, et le score du test vient avec un intervalle bootstrap.](schemas/coffre.png)

*À regarder : c'est le protocole du cahier des charges ; chaque ouverture est inscrite dans vault.json.*

## Les idées clés

![Six boîtes en chaîne : des bornes, les percentiles 1 et 99 de l'entraînement ; des z-scores ; des features polynomiales ; au besoin des zones par k-means sur la latitude et la longitude ; un second z-score ; un modèle linéaire, moindres carrés, Ridge ou Lasso. Une accolade dit que tout s'apprend sur les seules lignes d'entraînement, et se refait dans chaque fold.](schemas/chaine.png)

*À regarder : la chaîne imposée du cahier des charges ; le degré, α et le nombre de zones sont à choisir par toi.*

## Le déroulé

![Une ligne par étape, avec une barre proportionnelle à sa durée : MP2.1 cadrer et geler le test, 60 minutes ; MP2.2 baseline et moindres carrés, 60 ; MP2.3 polynômes, Ridge et Lasso, 120 ; MP2.4 zones, 90 ; MP2.5 diagnostiquer, 90 ; MP2.6 ouvrir le coffre, 45 ; MP2.7 emballer, 75.](schemas/etapes.png)

*À regarder : les durées du tableau des étapes.*

## La grille

![Une barre par critère, longue comme ses points : protocole sans fuite, 4 ; modèles mylearn vérifiés et baseline, 3 ; hyperparamètres par validation croisée, 3 ; zones justifiées, 2 ; diagnostic biais-variance, 3 ; README, figures, limites et équité, 3 ; reproductibilité, 2.](schemas/grille.png)

*À regarder : la grille du cahier des charges, sans le détail des demi-points.*

---

↩ Retour au [cahier des charges](README.md)
