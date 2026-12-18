# Projet final — Un projet de bout en bout sur ton propre dataset — fiche de schémas

[🏠 Accueil](../../README.md) · [📋 Cahier des charges](README.md) · **🖼️ Schémas**

> **Le projet en images.** 7 schémas pour voir, **avant** de commencer, ce qu'on te demande (la mission), comment travailler (le protocole), les idées à avoir en tête, le chemin (le déroulé) et ce qui sera évalué (la grille).
>
> **Ce qu'ils ne montrent pas** : aucun résultat du projet, aucun choix de la solution de référence. Ils reprennent le [cahier des charges](README.md) et la [grille](GRILLE.md) ; devant une mesure, ils posent la question (« ? ») sans y répondre.

## La mission

![Quatre cartes. Le problème : le tien, une décision réelle, des utilisateurs, une cible claire. Les données : un dataset public, à licence compatible avec un dépôt public, documenté par une data card. La méthode imposée : un protocole tagué avant les expériences, une baseline naïve, une baseline classique et un modèle deep learning, un test scellé. Les livrables : un dépôt GitHub et une soutenance de dix minutes.](schemas/mission.png)

*À regarder : d'après le tableau d'en-tête du cahier des charges : environ 41 heures, sur 4 à 6 semaines.*

## Le protocole

![Une frise de quatre étapes : un découpage figé et haché, data/splits.json et son SHA-256 ; le protocole commité puis tagué dans git avant les expériences ; une seule évaluation finale, pour le modèle retenu et les deux baselines ; toute modification après le tag signalée. Dessous, la pénalité : un test consulté trop tôt, ou un protocole modifié sans le dire, coûte 3 points.](schemas/test_scelle.png)

*À regarder : c'est la règle du cahier des charges ; git log et le journal du test la vérifient.*

![Deux colonnes. Le mode rapide, FAST_MODE avec configs/fast.yaml : tout le projet sur un CPU en moins de 10 minutes. Le mode complet, configs/full.yaml : toutes les données, conseillé sur un GPU de Colab. Dessous, le budget de calcul fait partie du protocole : une vingtaine de runs pour la recherche, trois graines pour le modèle retenu et ses ablations.](schemas/budget.png)

*À regarder : d'après la section « Le budget » du cahier des charges.*

## Les idées clés

![Trois colonnes communes à toutes les variantes : une baseline naïve, une baseline classique et un modèle deep learning. Dessous, des exemples tirés du tableau des variantes : pour des images, un linear probe puis un fine-tuning ; pour du texte, TF-IDF puis un encodeur fine-tuné ; pour du tabulaire, le gradient boosting puis un réseau tabulaire ; pour une série temporelle, la persistance puis un réseau séquentiel.](schemas/variantes.png)

*À regarder : d'après le tableau des variantes ; le choix pour ton dataset est le tien.*

## Le déroulé

![Quatre lignes, une par jalon, avec une barre proportionnelle à sa durée : semaine 1, PF.1 à PF.4, cadrage, données, exploration, protocole et le tag, 7 heures ; semaines 2 et 3, PF.5 à PF.7, baselines, modèle et expériences, 17 heures ; semaine 4, PF.8 et PF.9, test scellé, explicabilité et équité, 5 heures 30 ; semaines 5 et 6, PF.10 à PF.13, industrialisation, démonstration, rapport et soutenance, 11 heures.](schemas/jalons.png)

*À regarder : d'après le tableau des jalons du cahier des charges.*

![Une ligne par étape, avec une barre proportionnelle à sa durée : PF.1 cadrage, 90 minutes ; PF.2 données, 90 ; PF.3 exploration et audit, 180 ; PF.4 protocole, 60 ; PF.5 baselines, 180 ; PF.6 modèle deep learning, 480 ; PF.7 expériences, 360 ; PF.8 évaluation sur le test scellé, 180 ; PF.9 explicabilité et équité, 150 ; PF.10 industrialisation, 240 ; PF.11 démonstration, 150 ; PF.12 rapport et portfolio, 180 ; PF.13 soutenance, 120.](schemas/etapes.png)

*À regarder : les durées des titres d'étapes du cahier des charges.*

## La grille

![Une barre par étape, longue comme ses points : PF.1, 1 ; PF.2, 1 ; PF.3, 1,5 ; PF.4, 1,5 ; PF.5, 1 ; PF.6, 3 ; PF.7, 1,5 ; PF.8, 2,5 ; PF.9, 1,5 ; PF.10, 2 ; PF.11, 1 ; PF.12, 1,5 ; PF.13, 1.](schemas/grille.png)

*À regarder : d'après GRILLE.md ; les critères détaillés, case par case, y sont.*

---

↩ Retour au [cahier des charges](README.md)
