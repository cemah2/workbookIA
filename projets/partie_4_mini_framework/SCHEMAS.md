# Mini-projet MP4 — Un mini-framework de deep learning en NumPy, validé contre PyTorch — fiche de schémas

[🏠 Accueil](../../README.md) · [📋 Cahier des charges](README.md) · **🖼️ Schémas**

> **Le projet en images.** 5 schémas pour voir, **avant** de commencer, ce qu'on te demande (la mission), comment travailler (le protocole), les idées à avoir en tête, le chemin (le déroulé) et ce qui sera évalué (la grille).
>
> **Ce qu'ils ne montrent pas** : aucun résultat du projet, aucun choix de la solution de référence. Ils reprennent le [cahier des charges](README.md) ; devant une mesure, ils posent la question (« ? ») sans y répondre.

## La mission

![Quatre cartes. Le problème : construire en NumPy les briques d'un framework, couches, conteneur, losses, boucle, et prouver qu'elles sont justes. Les données : deux demi-lunes pour la mise au point, puis Fashion-MNIST. La méthode imposée : NumPy dans minifw, à partir de mylearn ; PyTorch seulement comme oracle. La preuve : des tests d'équivalence à l'arrondi près.](schemas/mission.png)

*À regarder : d'après le tableau d'en-tête du cahier des charges.*

## Le protocole

![Une frise de cinq points : les tests d'abord, chaque couche, la loss, le réseau et un pas d'AdamW comparés à PyTorch en float64 ; un entraînement de deux epochs identique à son jumeau PyTorch ; Fashion-MNIST, 50 000 images pour apprendre, 10 000 pour la validation, tous les choix sur la validation ; le test ouvert une seule fois ; les graines écrites, par np.random.default_rng.](schemas/protocole.png)

*À regarder : c'est le protocole du cahier des charges ; chaque ouverture du test est inscrite dans test_log.json.*

## Les idées clés

![À gauche, quatre modules : layers, avec Dense, Activation, Dropout et BatchNorm1d ; losses, avec SoftmaxCrossEntropy et MSELoss ; model, avec Sequential ; train, avec la boucle fit. À droite, le contrat d'une couche : forward garde ce que la passe arrière demandera ; backward reçoit le gradient de la sortie, range celui des paramètres dans la couche et rend celui de l'entrée.](schemas/architecture.png)

*À regarder : la structure imposée par le cahier des charges.*

## Le déroulé

![Une ligne par étape, avec une barre proportionnelle à sa durée : MP4.1 lire et structurer, 30 minutes ; MP4.2 les couches, 90 ; MP4.3 losses et Sequential, 60 ; MP4.4 tests et mutants, 90 ; MP4.5 boucle et demi-lunes, 60 ; MP4.6 Fashion-MNIST, 105 ; MP4.7 README et figures, 45.](schemas/etapes.png)

*À regarder : les durées du tableau des étapes.*

## La grille

![Une barre par critère, longue comme ses points : justesse du code, tests d'équivalence avec PyTorch, 5 ; qualité du code, 4 ; rigueur expérimentale, 4 ; résultats, au moins 88 % d'accuracy de test exigés sur Fashion-MNIST, 3 ; communication, 4.](schemas/grille.png)

*À regarder : la grille du cahier des charges ; 88 % est le seuil exigé, pas un résultat.*

---

↩ Retour au [cahier des charges](README.md)
