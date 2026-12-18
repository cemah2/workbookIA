# Mini-projet MP1 — Un détecteur de langue anglais / français *from scratch* — fiche de schémas

[🏠 Accueil](../../README.md) · [📋 Cahier des charges](README.md) · **🖼️ Schémas**

> **Le projet en images.** 6 schémas pour voir, **avant** de commencer, ce qu'on te demande (la mission), comment travailler (le protocole), les idées à avoir en tête, le chemin (le déroulé) et ce qui sera évalué (la grille).
>
> **Ce qu'ils ne montrent pas** : aucun résultat du projet, aucun choix de la solution de référence. Ils reprennent le [cahier des charges](README.md) ; devant une mesure, ils posent la question (« ? ») sans y répondre.

## La mission

![Quatre cartes. Le problème : dire si un court extrait est en anglais ou en français, avec une probabilité honnête. Les données : deux romans, Holmes en anglais et Verne en français, découpés en extraits de 5 à 200 caractères. La méthode imposée : un Naïve Bayes sur les lettres, avec mylearn, sans bibliothèque de machine learning. L'évaluation : sur 20, avec la grille.](schemas/mission.png)

*À regarder : d'après le tableau d'en-tête du cahier des charges.*

## Le protocole

![Les chapitres des deux romans sont répartis en trois ensembles disjoints : entraînement, validation et test. Les extraits sont tirés ensuite, dans chaque ensemble, avec des graines imposées. Le test ne sert qu'à la mesure finale. Dessous, les contraintes : pas de bibliothèque de machine learning pour le modèle, un module testé, un notebook qui tourne en moins de 10 minutes.](schemas/decoupage.png)

*À regarder : c'est le découpage et les contraintes du cahier des charges ; pourquoi par chapitres, c'est à toi de l'écrire.*

## Les idées clés

![Une chaîne : les fréquences des lettres de chaque langue, lissées pour qu'aucune lettre n'ait une probabilité nulle ; la log-vraisemblance d'un extrait, la somme des logarithmes des probabilités de ses lettres ; la règle de Bayes avec un prior, en log-sum-exp ; une probabilité par langue, dont la température se règle sur la validation.](schemas/modele.png)

*À regarder : c'est le modèle imposé du cahier des charges.*

![Un repère vide : en abscisse, la longueur de l'extrait, de 5 à 200 caractères ; en ordonnée, l'accuracy et la ROC-AUC. À chaque longueur, un point d'interrogation entouré d'une barre d'intervalle bootstrap : ces scores sont à mesurer. À droite, ce qu'on y ajoute : la matrice de confusion d'une longueur courte, et un diagramme de fiabilité avant et après la température.](schemas/longueur.png)

*À regarder : les « ? » sont à remplir : aucun résultat n'est donné ici.*

## Le déroulé

![Une ligne par étape, avec une barre proportionnelle à sa durée : MP1.1 cadrer et découper, 45 minutes ; MP1.2 explorer, 60 ; MP1.3 modéliser, 90 ; MP1.4 évaluer selon la longueur, 60 ; MP1.5 quantifier l'incertitude, 45 ; MP1.6 calibrer, 75 ; MP1.7 emballer, 75.](schemas/etapes.png)

*À regarder : les durées du tableau des étapes ; chaque étape finit par des garde-fous ✅ ou ❌.*

## La grille

![Une barre par critère, longue comme ses points : découpage sans fuite, 2 ; modèle correct, 4 ; évaluation complète selon la longueur, 4 ; incertitude, 2 ; calibration, 3 ; code professionnel, 3 ; README de portfolio, 2.](schemas/grille.png)

*À regarder : la grille du cahier des charges, sans le détail des demi-points.*

---

↩ Retour au [cahier des charges](README.md)
