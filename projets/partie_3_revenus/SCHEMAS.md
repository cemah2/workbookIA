# Mini-projet MP3 — Prédire un revenu à partir du recensement : pipeline tabulaire complet et audit d'équité — fiche de schémas

[🏠 Accueil](../../README.md) · [📋 Cahier des charges](README.md) · **🖼️ Schémas**

> **Le projet en images.** 6 schémas pour voir, **avant** de commencer, ce qu'on te demande (la mission), comment travailler (le protocole), les idées à avoir en tête, le chemin (le déroulé) et ce qui sera évalué (la grille).
>
> **Ce qu'ils ne montrent pas** : aucun résultat du projet, aucun choix de la solution de référence. Ils reprennent le [cahier des charges](README.md) ; devant une mesure, ils posent la question (« ? ») sans y répondre.

## La mission

![Quatre cartes. Le problème : le revenu annuel d'une personne dépasse-t-il 50 000 dollars, et pour qui le modèle se trompe-t-il. Les données : Adult, recensement de 1994, 48 842 personnes, 14 colonnes mixtes, des valeurs manquantes. La méthode imposée : un Pipeline scikit-learn par modèle. En plus : un audit d'équité et un pitch de trois minutes.](schemas/mission.png)

*À regarder : d'après le tableau d'en-tête du cahier des charges ; un modèle de 1994 ne dit rien des revenus d'aujourd'hui.*

## Le protocole

![Une frise de six points : un test stratifié de 20 %, commité seul avant toute exploration ; des comparaisons en validation croisée stratifiée à 5 folds, les mêmes pour tous ; un score de décision annoncé d'avance, la PR-AUC ; une recherche au hasard pour le gradient boosting, avec une règle annoncée ; un seuil choisi sur les prédictions hors fold ; le coffre ouvert une fois, à l'étape MP3.6.](schemas/protocole.png)

*À regarder : c'est le protocole du cahier des charges.*

## Les idées clés

![Un ColumnTransformer écarte deux colonnes et prépare les autres de deux façons : one-hot, avec médiane, standardisation et une catégorie missing, pour les modèles des chapitres 13 et 14 ; ordinal, avec les catégories natives, pour le gradient boosting. Puis le modèle : DummyClassifier, régression logistique, au moins quatre classifieurs de trois familles, et HistGradientBoosting. C'est le même objet qu'on sauvegarde à la fin.](schemas/pipeline.png)

*À regarder : la structure imposée par le cahier des charges ; quel modèle retenir est à décider par toi.*

![Un tableau à remplir : en lignes, des sous-groupes par sexe et par âge ; en colonnes, l'effectif, la prévalence, le taux de sélection, le TPR et le FPR. Toutes les cases contiennent un point d'interrogation. Dessous, ce qui s'y ajoute : le retrait de sex et de relationship mesuré sur les folds, et l'importance par permutation.](schemas/audit.png)

*À regarder : un gabarit vide : aucune valeur n'est donnée ici.*

## Le déroulé

![Une ligne par étape, avec une barre proportionnelle à sa durée : MP3.1 cadrer et geler le test, 45 minutes ; MP3.2 explorer, 60 ; MP3.3 Pipeline et baselines, 45 ; MP3.4 quatre classifieurs, 60 ; MP3.5 gradient boosting, 60 ; MP3.6 seuil et coffre, 40 ; MP3.7 audit, 60 ; MP3.8 livrer, 60.](schemas/etapes.png)

*À regarder : les durées du tableau des étapes.*

## La grille

![Une barre par critère, longue comme ses points : Pipeline unique sans fuite, 4 ; baseline et comparaison honnête, 3 ; gradient boosting réglé, 3 ; métriques adaptées au déséquilibre et seuil, 3 ; audit par sous-groupe, 3 ; reproductibilité, 2 ; README, model card et data card, 1 ; pitch de trois minutes, 1.](schemas/grille.png)

*À regarder : la grille du cahier des charges, sans le détail des demi-points.*

---

↩ Retour au [cahier des charges](README.md)
