# 23 · PyTorch en pratique 1 : du dataset au modèle sauvegardé — fiche de schémas

[🏠 Accueil](../../README.md) · [📘 Fiche](01_fiche.md) · **🖼️ Schémas** · [📝 Exercices](02_exercices.md) · [💡 Indices](04_indices.md) · [✅ Solutions](05_solutions.md)

> **Le chapitre en images.** 13 images, section par section : les 8 figures et animations de la [fiche](01_fiche.md), et 5 schémas en plus.
>
> À parcourir **après** la fiche, pour fixer les idées, puis pour réviser : devant chaque image, dis ce qu'elle montre avant de lire sa légende. Les figures repliées de la fiche (celles qui répondent à un exercice) restent dans la fiche.
>
> Un schéma ne donne jamais la réponse d'un exercice, d'un ✋ ni l'issue d'un 🔮 : ses nombres, quand il en a, sont ceux de la fiche, ou un exemple que la légende annonce comme choisi.

**Sections** : [23.1](#231--pourquoi-ce-chapitre-) · [23.2](#232--bibliothèques-et-débogage) · [23.3](#233--vue-densemble) · [23.4](#234--bien-commencer-) · [23.5](#235--préparer-les-données) · [23.6](#236--construire-le-modèle-) · [23.7](#237--entraîner-le-modèle-) · [23.8](#238--entraîner-et-utiliser-un-modèle-) · [23.9](#239--sauvegarder-et-charger-) · [23.10](#2310--callbacks-) · [23.11](#2311--la-reproductibilité)

## 23.1 · Pourquoi ce chapitre ?

→ Dans la fiche : [23.1](01_fiche.md#231--pourquoi-ce-chapitre-)

![En haut, les pièces déjà écrites dans mylearn : couche dense, rétropropagation, Adam, dropout, convolution, LSTM. Une flèche mène à ce qui manque : l'assemblage, des données brutes à un modèle sauvegardé. Dessous, deux cartes : un avertissement, le code tourne encore mais une bibliothèque prévient d'un changement ; une erreur, le code s'arrête.](schemas/assemblage.png)

*À regarder : schéma de principe ; « montre-moi comment tu entraînes un modèle » est la question d'entretien la plus fréquente.*

## 23.2 · Bibliothèques et débogage

→ Dans la fiche : [23.2](01_fiche.md#232--bibliothèques-et-débogage)

![Trois cartes avec un exemple de message. Forme : mat1 and mat2 shapes cannot be multiplied, la couche n'attend pas cette taille. Type : expected scalar type Float but found Double, il faut convertir. Device : expected all tensors to be on the same device, le modèle et les données ne sont pas au même endroit. Dessous, la méthode : une ligne à la fois, et afficher les formes.](schemas/erreurs.png)

*À regarder : les trois familles sont celles de la §23.2.2 ; le message nomme presque toujours la cause.*

## 23.3 · Vue d'ensemble

→ Dans la fiche : [23.3](01_fiche.md#233--vue-densemble)

![Deux rangements des mêmes pixels en mémoire : NCHW, où chaque canal est un bloc continu, et NHWC, où les trois couleurs d'un pixel se suivent](figures/canaux_nchw_nhwc.png)

*À regarder : les deux bandes de 12 cases, la mémoire. En NCHW, tout le rouge vient d'abord ; en NHWC, les trois couleurs d'un même pixel se suivent.*

## 23.4 · Bien commencer ⏩

→ Dans la fiche : [23.4](01_fiche.md#234--bien-commencer-)

![Trois cartes. Iris : 150 fleurs de 3 espèces, 4 mesures par fleur. MNIST : 70 000 chiffres manuscrits de 28 sur 28 pixels, 60 000 pour l'entraînement et 10 000 pour le test. Fashion-MNIST : le même format, avec des vêtements, plus difficile, devenu le nouveau hello world. Dessous : connus, propres, petits, faciles à visualiser, avec des résultats publiés pour se comparer.](schemas/hello_world.png)

*À regarder : les nombres sont ceux de la §23.4.1.*

## 23.5 · Préparer les données

→ Dans la fiche : [23.5](01_fiche.md#235--préparer-les-données)

![Les douze valeurs de torch.arange(12) restent immobiles en mémoire pendant qu'elles se regroupent en (2, 6) puis en (3, 2, 2) ; la transposée se lit en sautant dans la mémoire (0, 6, 1, 7…) ; une image 2 × 2 rangée (H, W, C) donne une image aux pixels mélangés par reshape(3, 2, 2) et la bonne image par permute(2, 0, 1)](figures/anim_reshape_permute.gif)

*Regarde la bande du bas, la mémoire : elle ne bouge jamais. `reshape` regroupe les cases dans le même ordre ; `.T` et `permute` font sauter le curseur de lecture, et seul `permute` rend la bonne image. — [version fixe](figures/anim_reshape_permute.png) · [pas à pas](figures/anim_reshape_permute_pas.png) · à ton rythme dans le notebook (cellule 🎞️)*

![Huit images de chacune des dix classes de Fashion-MNIST, tirées au hasard dans le train](figures/fashion_mnist_classes.png)

*À regarder : les rangées 0 (T-shirt), 2 (pull), 4 (manteau) et 6 (chemise), qui se ressemblent ; les pantalons et les sacs, eux, sont faciles.* Ce sont ces classes proches qui feront la plupart des erreurs du modèle (§23.8.1).

## 23.6 · Construire le modèle ⏩

→ Dans la fiche : [23.6](01_fiche.md#236--construire-le-modèle-)

![Le MLP de référence lu de haut en bas avec la forme du tenseur entre deux couches : (N, 1, 28, 28), Flatten, (N, 784), Linear, ReLU, Linear, (N, 10) ; ces dix valeurs par image entrent avec les labels dans la loss, qui rend un seul nombre](figures/mlp_reference.png)

*À regarder : les formes entre les couches, et la softmax, qui n'est pas dans le modèle mais dans la loss.*

## 23.7 · Entraîner le modèle ⏩

→ Dans la fiche : [23.7](01_fiche.md#237--entraîner-le-modèle-)

![Un mini-batch (la pastille orange xb, yb) part du DataLoader, traverse la passe avant, la loss, la passe arrière et la mise à jour, qui change les poids, puis revient ; à la fin de chaque epoch, un mini-batch gris passe par la validation, sous cadenas, sans changer les poids, et un point s'ajoute à chaque courbe de l'historique](figures/anim_fit_boucle.gif)

*Suis la pastille orange : les poids ne changent qu'à la mise à jour ; à la fin de l'epoch, la pastille grise de la validation ne touche pas aux poids, et l'historique gagne un point. — [version fixe](figures/anim_fit_boucle.png) · [pas à pas](figures/anim_fit_boucle_pas.png) · à ton rythme dans le notebook (cellule 🎞️)*

## 23.8 · Entraîner et utiliser un modèle ⏩

→ Dans la fiche : [23.8](01_fiche.md#238--entraîner-et-utiliser-un-modèle-)

![Une chaîne : une image nouvelle, une photo par exemple ; la même préparation qu'à l'entraînement ; le modèle ; dix logits ; l'argmax donne la classe. Une branche à part : la softmax ne sert qu'à lire des probabilités, elle ne change pas la classe choisie. Au-dessus, la ligne affichée à chaque epoch : durée, loss et accuracy du train, puis de la validation.](schemas/predire.png)

*À regarder : schéma de principe de la §23.8 ; la validation n'est jamais le test.*

## 23.9 · Sauvegarder et charger ⏩

→ Dans la fiche : [23.9](01_fiche.md#239--sauvegarder-et-charger-)

![Deux fichiers pour deux usages : pour reprendre, un checkpoint à cinq entrées (modèle, optimiseur, epoch, deux générateurs aléatoires) ; pour utiliser, les poids seuls, rechargés dans un modèle reconstruit par le code, avec le prétraitement gardé à côté](figures/checkpoint.png)

*À regarder : la carte de la section. À gauche, tout ce qui détermine la suite de l'entraînement ; à droite, les trois choses sans lesquelles un fichier de poids ne sert à rien.*

## 23.10 · Callbacks ⏩

→ Dans la fiche : [23.10](01_fiche.md#2310--callbacks-)

![Quatre plannings de learning rate sur 60 epochs : une décroissance linéaire avec plancher, par paliers, en cosinus, et une réduction sur plateau déclenchée par une loss de validation](figures/plannings.png)

*À regarder : la courbe jaune (sur plateau) ne baisse que lorsque la loss de validation, à droite, cesse de progresser ; les trois autres suivent leur calendrier, quoi qu'il arrive.*

![Early stopping sur une loss de validation inventée : la meilleure epoch, la fenêtre de patience qui suit, l'epoch d'arrêt et les poids rechargés](figures/early_stopping.png)

*À regarder : la bande verte, les huit epochs de patience entraînées pour rien après la meilleure (le point jaune) ; c'est le prix de la prudence, et la raison de recharger le meilleur checkpoint.*

## 23.11 · La reproductibilité

→ Dans la fiche : [23.11](01_fiche.md#2311--la-reproductibilité)

![Trois sources de hasard, l'initialisation des poids, l'ordre des mini-batches et le dropout, sont fixées par des graines. Une flèche mène à un entraînement refait à l'identique sur la même machine. En dessous, une limite : deux machines ou un GPU peuvent différer un peu, parce que l'ordre des additions et les arrondis changent.](schemas/reproductible.png)

*À regarder : schéma de principe ; la fiche donne les appels qui fixent chaque graine.*

---

**Et maintenant ?** Les [📝 exercices](02_exercices.md), puis ta copie du notebook. ↩ Retour à la [📘 fiche](01_fiche.md).
