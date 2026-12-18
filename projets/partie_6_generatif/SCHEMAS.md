# Mini-projet MP6 — Banc d'essai génératif : VAE contre GAN sur Fashion-MNIST — fiche de schémas

[🏠 Accueil](../../README.md) · [📋 Cahier des charges](README.md) · **🖼️ Schémas**

> **Le projet en images.** 5 schémas pour voir, **avant** de commencer, ce qu'on te demande (la mission), comment travailler (le protocole), les idées à avoir en tête, le chemin (le déroulé) et ce qui sera évalué (la grille).
>
> **Ce qu'ils ne montrent pas** : aucun résultat du projet, aucun choix de la solution de référence. Ils reprennent le [cahier des charges](README.md) ; devant une mesure, ils posent la question (« ? ») sans y répondre.

## La mission

![Quatre cartes. Le problème : générer des vêtements de 28 sur 28 pixels, et dire honnêtement lequel de deux générateurs le fait le mieux. Les données : Fashion-MNIST, 50 000 images pour l'entraînement et 10 000 pour la validation. La méthode imposée : un VAE convolutif et un DCGAN dans le package genbench. La règle : le protocole d'évaluation est écrit avant les expériences.](schemas/mission.png)

*À regarder : d'après le tableau d'en-tête du cahier des charges.*

## Le protocole

![Sept cases : l'instrument, un classifieur de référence dont les features servent à mesurer ; la distance de Fréchet aux images de validation ; trois graines par générateur, la moyenne et l'écart ; l'effondrement de mode, la répartition des classes générées ; la mémorisation, la distance au plus proche voisin d'entraînement ; le réglage de β par une règle écrite ; l'inspection visuelle, qui complète les nombres.](schemas/protocole.png)

*À regarder : c'est le protocole du cahier des charges ; il ne change plus une fois écrit.*

## Les idées clés

![À gauche, le VAE : un encodeur, un tirage reparamétré, un décodeur, une loss de reconstruction plus β fois la KL. À droite, le DCGAN : un générateur et un discriminateur selon les règles de Radford, une loss non saturante, un checkpoint complet pour la reprise. Au centre, en dessous, le même instrument : le classifieur de référence et ses features, et des « ? » à la place des scores.](schemas/deux_generateurs.png)

*À regarder : la méthode imposée ; les scores sont à mesurer.*

## Le déroulé

![Une ligne par étape, avec une barre proportionnelle à sa durée : MP6.1 cadrage et protocole, 60 minutes ; MP6.2 classifieur de référence, 60 ; MP6.3 VAE, 120 ; MP6.4 DCGAN, 150 ; MP6.5 évaluation, 90 ; MP6.6 galerie, 45 ; MP6.7 README et tests, 75.](schemas/etapes.png)

*À regarder : les durées du tableau des étapes, sans le temps de machine du mode complet.*

## La grille

![Une barre par critère, longue comme ses points : reproductibilité, 3 ; VAE correct et analysé, 4 ; GAN stable, journalisé et repris, 4 ; évaluation rigoureuse, 4 ; galerie, 2 ; README et fiche modèle, 3. La troisième entrée facultative ne rapporte pas de point.](schemas/grille.png)

*À regarder : la grille du cahier des charges, sans le détail des demi-points.*

---

↩ Retour au [cahier des charges](README.md)
