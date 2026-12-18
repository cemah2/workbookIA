# 21 · Réseaux convolutifs (CNN) — fiche de schémas

[🏠 Accueil](../../README.md) · [📘 Fiche](01_fiche.md) · **🖼️ Schémas** · [📝 Exercices](02_exercices.md) · [💡 Indices](04_indices.md) · [✅ Solutions](05_solutions.md)

> **Le chapitre en images.** 16 images, section par section : les 10 figures et animations de la [fiche](01_fiche.md), et 6 schémas en plus.
>
> À parcourir **après** la fiche, pour fixer les idées, puis pour réviser : devant chaque image, dis ce qu'elle montre avant de lire sa légende. Les figures repliées de la fiche (celles qui répondent à un exercice) restent dans la fiche.
>
> Un schéma ne donne jamais la réponse d'un exercice, d'un ✋ ni l'issue d'un 🔮 : ses nombres, quand il en a, sont ceux de la fiche, ou un exemple que la légende annonce comme choisi.

**Sections** : [21.1](#211--pourquoi-ce-chapitre--) · [21.2](#212--introduction) · [21.3](#213--la-convolution-) · [21.4](#214--la-convolution-en-plusieurs-dimensions) · [21.5](#215--la-convolution-1d) · [21.6](#216--les-convolutions-1--1) · [21.7](#217--une-couche-de-convolution-) · [21.8](#218--la-convolution-transposée-) · [21.9](#219--un-exemple-de-convnet-) · [21.10](#2110--les-adversaires-)

## 21.1 · Pourquoi ce chapitre ? ⏩

→ Dans la fiche : [21.1](01_fiche.md#211--pourquoi-ce-chapitre--)

![Deux panneaux. À gauche, une couche dense : chaque neurone regarde tous les pixels, sans savoir lesquels sont voisins, avec un poids différent pour chacun. À droite, une couche de convolution : un petit carré de poids regarde des pixels voisins, et le même carré glisse sur toute l'image.](schemas/voisins.png)

*À regarder : schéma de principe : la forme que dessinent des pixels voisins compte plus que chaque pixel seul.*

## 21.2 · Introduction

→ Dans la fiche : [21.2](01_fiche.md#212--introduction)

![À gauche, un mini-batch d'images en couleur dessiné comme une pile de trois plans, rouge, vert et bleu : ce sont les canaux, de forme N, C, H, W en PyTorch. À droite, un réseau dessiné comme une suite de couches : sa profondeur est son nombre de couches. Le workbook dit canaux pour le premier sens.](schemas/canaux.png)

*À regarder : schéma de principe : le même mot « profondeur » désigne deux choses à séparer.*

## 21.3 · La convolution ⏩

→ Dans la fiche : [21.3](01_fiche.md#213--la-convolution-)

![Un noyau 3 × 3 (+1 au milieu, −1 autour) glisse sur une image 7 × 7 en noir et blanc ; ses neuf produits s'écrivent dans la fenêtre et leur somme remplit la carte de sortie 5 × 5](figures/anim_noyau_glisse.gif)

*Regarde les produits dans la fenêtre : un +1 bleu par pixel blanc sous la rangée du milieu, un −1 orange par pixel blanc ailleurs ; la case vaut 3, le maximum, seulement sur un trait horizontal de trois pixels. — [version fixe](figures/anim_noyau_glisse.png) · [pas à pas](figures/anim_noyau_glisse_pas.png) · à ton rythme dans le notebook (cellule 🎞️)*

![Une image de formes et la réponse de trois filtres faits main : bords verticaux, bords horizontaux (rouge positif, bleu négatif) et flou](figures/filtres.png)

*À regarder : chaque filtre ne répond qu'à son motif (un bord vertical, un bord horizontal), à n'importe quel endroit de l'image ; le flou, lui, répond partout.*

![Douze filtres 7 × 7 d'un petit CNN pendant l'entraînement sur Fashion-MNIST : du bruit aléatoire, puis des bords, des taches et des rayures ; à droite, la loss qui descend](figures/anim_filtres_apprennent.gif)

*Regarde les douze petits carrés : pendant la première centaine de mises à jour, le bruit du départ s'organise en bords et en rayures pendant que la loss chute ; ensuite, jusqu'à la 564ᵉ, plus rien ne bouge beaucoup (chaque filtre est affiché à sa propre échelle). — [version fixe](figures/anim_filtres_apprennent.png) · [pas à pas](figures/anim_filtres_apprennent_pas.png) · à ton rythme dans le notebook (cellule 🎞️)*

![Une image 4 × 4, ses quatre morceaux 3 × 3 et la matrice 9 × 4 dont chaque colonne est un morceau aplati](figures/im2col.png)

*À regarder : chaque colonne de la matrice est un morceau de l'image, aplati ; une ligne de poids fois la matrice donne toute la carte de sortie d'un coup.*

![Une pile à une dimension (entrée 16, convolution 5, pooling 2, convolution 3) : une case du haut, puis les cases dont elle dépend, couche après couche : 3, 6, 10 ; puis sa voisine](figures/anim_champ_recepteur.gif)

*Suis le compteur à droite, 1 → 3 → 6 → 10, puis regarde la voisine : ses dix cases sont décalées de 2, le produit des strides des couches du dessous. — [version fixe](figures/anim_champ_recepteur.png) · [pas à pas](figures/anim_champ_recepteur_pas.png) · à ton rythme dans le notebook (cellule 🎞️)*

![Un filtre 3 × 3 sur une image 7 × 7 : sans padding, 5 × 5 positions ; padding 1, 7 × 7 ; padding 1 et stride 2, 4 × 4](figures/padding_stride.png)

*À regarder : les carrés orange, un par case de sortie ; la bordure grise de zéros les fait aller jusqu'au bord, le stride de 2 en garde un sur deux dans chaque direction.*

## 21.4 · La convolution en plusieurs dimensions

→ Dans la fiche : [21.4](01_fiche.md#214--la-convolution-en-plusieurs-dimensions)

![Une entrée à 5 canaux, trois filtres de 5 canaux et une sortie à 3 canaux, une carte par filtre](figures/canaux.png)

*À regarder : chaque filtre a la profondeur de l'entrée (5) et ne produit qu'**une** carte ; trois filtres, trois cartes.*

![Stride 1 puis max pooling 2 × 2 : 64 positions calculées, 16 gardées ; stride 2 : 16 positions calculées](figures/stride_pooling.png)

*À regarder : la même sortie 4 × 4 des deux côtés ; à gauche, 64 positions calculées pour en garder 16, à droite seulement les 16.*

## 21.5 · La convolution 1D

→ Dans la fiche : [21.5](01_fiche.md#215--la-convolution-1d)

![Une suite de mots, chacun représenté par une ligne de nombres, son embedding. Un filtre couvre trois mots consécutifs sur toute la largeur de leurs embeddings, et glisse vers le bas, mot après mot. À chaque position, il calcule une seule somme pondérée.](schemas/conv1d.png)

*À regarder : schéma de principe, avec un filtre de trois mots choisi pour l'image ; les formes se calculent en 🔮 21.20.*

## 21.6 · Les convolutions 1 × 1

→ Dans la fiche : [21.6](01_fiche.md#216--les-convolutions-1--1)

![Un pixel pris dans une pile de canaux : la colonne de ses C_in valeurs. Chaque filtre 1 × 1 en fait une somme pondérée ; avec C_out filtres, le pixel reçoit C_out nouvelles valeurs. C'est une couche dense appliquée à chaque pixel, avec les mêmes poids partout.](schemas/un_par_un.png)

*À regarder : schéma de principe, sans tailles : le compte des paramètres et la forme de sortie sont dans le ✋ de la §21.6.*

## 21.7 · Une couche de convolution ⏩

→ Dans la fiche : [21.7](01_fiche.md#217--une-couche-de-convolution-)

![À gauche, les réglages d'une couche de convolution et la ligne PyTorch qui les reçoit : nombre de filtres, taille du noyau, stride, padding, puis nn.Conv2d avec in_channels, out_channels, kernel_size, stride et padding. À droite, deux cartes : des filtres tous identiques au départ resteraient identiques ; on les initialise donc au hasard, et PyTorch le fait par défaut.](schemas/couche_conv.png)

*À regarder : ce sont les réglages de la §21.7 et sa §21.7.1 ; la rétropropagation d'une convolution suit dans la fiche.*

## 21.8 · La convolution transposée ⏩

→ Dans la fiche : [21.8](01_fiche.md#218--la-convolution-transposée-)

![Chaque pixel d'une entrée 3 × 3 pose un tampon dans la sortie (stride 2) et les cases comptent les tampons : damier de 1, 2, 4 avec un noyau 3, intérieur uniforme avec un noyau 4](figures/anim_tampon.gif)

*Compare les deux sorties à la fin : avec le noyau 3, les comptes alternent 1, 2, 4, un damier ; avec le noyau 4, multiple du stride, l'intérieur est uniforme. — [version fixe](figures/anim_tampon.png) · [pas à pas](figures/anim_tampon_pas.png) · à ton rythme dans le notebook (cellule 🎞️)*

## 21.9 · Un exemple de convnet ⏩

→ Dans la fiche : [21.9](01_fiche.md#219--un-exemple-de-convnet-)

![Une chaîne de couches : l'entrée, deux convolutions suivies d'une ReLU, un max pooling, un dropout, l'aplatissement, une couche dense avec ReLU, un dropout, la couche dense de sortie. Deux accolades : les convolutions font l'essentiel du travail ; la fin, aplatissement et couches denses, est celle de presque tous les classifieurs.](schemas/mnist_cnn.png)

*À regarder : ce sont les couches du tableau de la §21.9, sans leurs formes : les exercices les calculent.*

## 21.10 · Les adversaires ⏩

→ Dans la fiche : [21.10](01_fiche.md#2110--les-adversaires-)

![Un pantalon, la perturbation FGSM agrandie vingt fois et l'image perturbée ; un petit CNN dit « Trouser » à 0,9, puis « T-shirt/top » à 0,61](figures/fgsm_trois.png)

*À regarder : l'image de droite ressemble à celle de gauche, et pourtant la barre orange a changé de classe ; la perturbation n'est pas un bruit quelconque, elle suit le gradient.*

---

**Et maintenant ?** Les [📝 exercices](02_exercices.md), puis ta copie du notebook. ↩ Retour à la [📘 fiche](01_fiche.md).
