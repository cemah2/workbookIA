# 27 · Réseaux antagonistes génératifs (GAN) — fiche de schémas

[🏠 Accueil](../../README.md) · [📘 Fiche](01_fiche.md) · **🖼️ Schémas** · [📝 Exercices](02_exercices.md) · [💡 Indices](04_indices.md) · [✅ Solutions](05_solutions.md)

> **Le chapitre en images.** 12 images, section par section : les 9 figures et animations de la [fiche](01_fiche.md), et 3 schémas en plus.
>
> À parcourir **après** la fiche, pour fixer les idées, puis pour réviser : devant chaque image, dis ce qu'elle montre avant de lire sa légende. Les figures repliées de la fiche (celles qui répondent à un exercice) restent dans la fiche.
>
> Un schéma ne donne jamais la réponse d'un exercice, d'un ✋ ni l'issue d'un 🔮 : ses nombres, quand il en a, sont ceux de la fiche, ou un exemple que la légende annonce comme choisi.

**Sections** : [27.1](#271--pourquoi-ce-chapitre--) · [27.2](#272--une-métaphore--le-faussaire-et-linspectrice-) · [27.3](#273--pourquoi--antagonistes---) · [27.4](#274--implémenter-un-gan-) · [27.5](#275--un-gan-en-action-) · [27.6](#276--dcgan-) · [27.7](#277--les-difficultés) · [27.8](#278--mesurer-un-générateur) · [27.9](#279--le-gan-conditionnel) · [27.10](#2710--les-gan-aujourdhui)

## 27.1 · Pourquoi ce chapitre ? ⏩

→ Dans la fiche : [27.1](01_fiche.md#271--pourquoi-ce-chapitre--)

![Plusieurs bruits z tirés au hasard entrent dans le générateur, gardé seul après l'entraînement ; chacun donne un échantillon nouveau. Le discriminateur, en pointillés, est jeté. Dessous, un piège : les échantillons ne contiennent pas plus d'information que les données d'entraînement ; ils complètent un jeu réel, par exemple pour une classe rare.](schemas/generer.png)

*À regarder : schéma de principe ; les deux réseaux s'entraînent ensemble dans la suite du chapitre.*

## 27.2 · Une métaphore : le faussaire et l'inspectrice ⏩

→ Dans la fiche : [27.2](01_fiche.md#272--une-métaphore--le-faussaire-et-linspectrice-)

![Le jeu d'un GAN : les données et les faux G(z) entrent dans le discriminateur ; l'étape de D apprend vrais → 1 et faux → 0 avec les faux détachés ; l'étape de G apprend faux → 1 à travers D gelé](figures/jeu_gan.png)

*À regarder : la carte du chapitre ; les deux étapes partagent les mêmes faux* $G(\mathbf{z})$*, mais seule celle du bas fait bouger* $G$.

## 27.3 · Pourquoi « antagonistes » ? ⏩

→ Dans la fiche : [27.3](01_fiche.md#273--pourquoi--antagonistes---)

![Une fonction de valeur V au centre. Le discriminateur D pousse vers le haut ; le générateur G pousse vers le bas. À gauche, la lecture fausse, des complices qui progressent ensemble, barrée ; à droite, la lecture exacte, des adversaires, celle de la théorie des jeux et de l'article de Goodfellow et coll. en 2014.](schemas/antagonistes.png)

*À regarder : schéma de principe ; le discriminateur optimal se dérive dans ∂ 27.5.*

## 27.4 · Implémenter un GAN ⏩

→ Dans la fiche : [27.4](01_fiche.md#274--implémenter-un-gan-)

![Les deux losses du générateur et le gradient qu'elles donnent au logit du faux](figures/saturation.png)

*À regarder : à droite, la bande verte (le début de l'entraînement) : la courbe minimax y est presque à zéro, la non saturante presque à 1.*

![Deux densités et le discriminateur optimal qui les sépare](figures/discriminateur_optimal.png)

*À regarder : à droite,* $D^\ast$ *croise ½ exactement là où les deux courbes de gauche se croisent ; la manipulation du notebook (après 27.13) te laisse déplacer* $p_g$.

## 27.5 · Un GAN en action ⏩

→ Dans la fiche : [27.5](01_fiche.md#275--un-gan-en-action-)

![Un GAN apprend une gaussienne 1D : l'histogramme orange des faux part de 0, glisse vers celui des vrais centré en −2, le dépasse en s'étalant, puis revient s'y caler ; D(x) en tirets s'aplatit vers ½ ; à droite, la loss de D se pose sur 2 ln 2 ≈ 1,386 et n'en bouge plus](figures/anim_gan_1d.gif)

*Regarde la loss de droite : dès l'epoch 5 elle est collée à 1,386, alors que l'histogramme des faux n'a pas fini de se recaler. — [version fixe](figures/anim_gan_1d.png) · [pas à pas](figures/anim_gan_1d_pas.png) · à ton rythme dans le notebook (cellule 🎞️)*

## 27.6 · DCGAN ⏩

→ Dans la fiche : [27.6](01_fiche.md#276--dcgan-)

![Un DCGAN pour des images de 32 × 32 : le générateur part de 100 nombres, passe par un tenseur 256 × 4 × 4 et double trois fois la taille par des convolutions transposées ; le discriminateur fait le chemin inverse par trois convolutions, jusqu'à un seul logit](figures/dcgan.png)

*À regarder : les deux rangées se répondent, taille pour taille ; la batchnorm est partout sauf à la sortie de G et à l'entrée de D. Exemple dessiné pour la figure, nombres de canaux arbitraires.*

## 27.7 · Les difficultés

→ Dans la fiche : [27.7](01_fiche.md#277--les-difficultés)

![À gauche, un GAN au discriminateur ordinaire : son nuage orange ne couvre qu'un des huit groupes bleus de l'anneau et saute d'un groupe à l'autre tous les quelques centaines de pas ; à droite, le même GAN dont le discriminateur voit aussi l'écart-type du mini-batch finit par couvrir les huit groupes](figures/anim_effondrement.gif)

*Suis le nuage orange de gauche : il ne reste jamais longtemps sur le même groupe, l'entraînement tourne en rond autour de l'anneau. — [version fixe](figures/anim_effondrement.png) · [pas à pas](figures/anim_effondrement_pas.png) · à ton rythme dans le notebook (cellule 🎞️)*

![Un mélange de six gaussiennes, puis deux générateurs effondrés](figures/effondrement.png)

*À regarder : l'effondrement partiel (deux modes sur six) et total (un point) ; c'est ce que mesure le nombre de modes couverts de 🔬 27.24.*

## 27.8 · Mesurer un générateur

→ Dans la fiche : [27.8](01_fiche.md#278--mesurer-un-générateur)

![La distance de Wasserstein 1D, aire entre deux fonctions de répartition](figures/wasserstein.png)

*À regarder : l'aire orange entre les deux escaliers ; chaque marche décalée d'une distance* $d$ *y ajoute* $d/n$.

## 27.9 · Le GAN conditionnel

→ Dans la fiche : [27.9](01_fiche.md#279--le-gan-conditionnel)

![En haut, le générateur reçoit un bruit z et un label y, par exemple 7, et rend une image. En bas, le discriminateur juge des couples image et label : un vrai 7 avec le label 7 est vrai, un vrai 7 présenté avec le label 3 devient un faux. Le label entre par un embedding appris, concaténé au bruit, ou ajouté à l'image comme un canal.](schemas/conditionnel.png)

*À regarder : c'est le principe de Mirza et Osindero (2014), l'ancêtre du conditionnement par le texte.*

## 27.10 · Les GAN aujourd'hui

→ Dans la fiche : [27.10](01_fiche.md#2710--les-gan-aujourdhui)

![Trois façons de générer : le VAE décode un code tiré de N(0, I) en une passe, le GAN fait de même avec un générateur appris contre un discriminateur, la diffusion part du bruit pur et applique T fois un débruiteur ; trois pastilles par critère : le VAE perd la fidélité, le GAN la diversité, la diffusion la vitesse](../../annexes/figures/trois_facons_de_generer.png)

*À regarder : chaque famille perd un des trois critères ; le GAN, net et rapide, paie en diversité (l'effondrement de mode du §27.7.2). L'arbre de décision complet est dans `annexes/quel_modele_quand.md` (section 4).*

---

**Et maintenant ?** Les [📝 exercices](02_exercices.md), puis ta copie du notebook. ↩ Retour à la [📘 fiche](01_fiche.md).
