# 21 · Réseaux convolutifs (CNN) — fiche de cours

> **Ce que tu sauras faire.** Ce chapitre ouvre la partie V, consacrée aux grandes architectures. Son idée centrale tient en une phrase : **un seul petit neurone, promené sur toute l'image avec les mêmes poids, devient un détecteur de motifs**. Tu en tires le vocabulaire (noyau, champ récepteur, padding, stride, canaux, convolutions 1D et 1 × 1, convolution transposée), les trois formules qui reviennent partout (taille de sortie, nombre de paramètres, champ récepteur) et la rétropropagation d'une convolution ; tu les programmes en NumPy, comparées à PyTorch au milliardième près ; puis tu entraînes de vrais CNN, tu regardes ce que « voient » leurs filtres et tu les trompes par une attaque **FGSM**.

| | |
|---|---|
| **Livre** | vol. 2, ch. 21 « Convolutional Neural Networks », p. 927-1022 (§21.1 à §21.10) ; annexe repliée en fin de fiche |
| **Temps total estimé** | ≈ 26,5 h : la fiche ≈ 1 h 10 (ses ✋ et ses animations compris), exercices ≈ 24,5 h, 18 flashcards ≈ 0,6 h ; lecture d'origine facultative (annexe en fin de fiche) ; parcours rapide ≈ 13,6 h |
| **Prérequis** | 0A (tableaux NumPy, indexation, `reshape`, diffusion) · 0B (produit scalaire, partie entière $\lfloor x \rfloor$, fonction signe) · ch. 3 (matrice de confusion) · ch. 12 (PCA) · ch. 16 (couche dense, compter les paramètres, initialisation de He) · ch. 17 (ReLU, softmax) · ch. 18 (rétropropagation, gradient d'un poids utilisé plusieurs fois) · ch. 19 (Adam) · ch. 20 (tenseurs, autograd, `nn.Module`, `DataLoader`, boucle d'entraînement, dropout, pooling) |
| **Fichiers du chapitre** | `02_exercices.md` (quiz, rappels, papier, réflexion, entretien) · `03_notebook.ipynb` · `04_indices.md` · `05_solutions.md` et `05_solutions.ipynb` · `06_mes_reponses.md` · `flashcards.csv` |
| **mylearn** | `conv.py` : `conv_output_size` et `pad2d` (21.12), `im2col` (21.14), `conv2d` (21.15), `max_pool2d` et `avg_pool2d` (21.18), `conv_transpose2d` (21.30), `conv2d_backward` (21.31), au format PyTorch `(N, C, H, W)` ; ton mini-projet MP5 appelle `conv_output_size` |

## Feuille de route

**Objectif en une phrase :** comprendre la convolution au point de l'écrire, de la compter et de la rétropropager, puis s'en servir dans de vrais réseaux. **Temps :** ≈ 26,5 h ; parcours rapide ≈ 13,6 h.

1. ☐ **Notebook d'abord** : la mise en bouche, trois noyaux faits main sur une photo (2 minutes, rien à écrire).
2. ☐ **Lis** §21.1 à §21.2.5 (réponds à chaque ✋ avant de déplier) → quiz Q1, Q2, rappel R2 → papier ✏️ 21.1.
3. ☐ **Lis** §21.3 à §21.3.5 (regarde l'animation du noyau **avant** sa formule) → quiz Q3 à Q5 → papier ✏️ 21.2, 21.3, 21.5 → **notebook** partie A (ta librairie `conv.py`).
4. ☐ **Lis** §21.4 à §21.7.2 → quiz Q6 à Q8, rappels R1 et R3 → papier ✏️ 21.4, preuve ∂ 21.7 → **notebook** parties B et C (filtres faits main, le convnet sur Fashion-MNIST).
5. ☐ **Lis** §21.8 à §21.10.1 → quiz Q9 à Q12 → ✏️ 21.6, 🧮 21.8, 🗣️ 21.9, ⚖️ 21.10, 📄 21.11 → **notebook** partie D, puis la **partie 0** en fin de notebook : reporte tes réponses courtes.
6. ☐ **Entretien** 21.E1 à 21.E5 à voix haute, une minute chacune, puis les **flashcards** (10 min par jour jusqu'au checkpoint).

Si tu bloques : règle des 15 minutes, puis `04_indices.md`, un niveau à la fois. Les encadrés repliés sont facultatifs, comme la robustesse des 🔨 (les tests « robustesse », après ceux du cœur).

<details>
<summary>Quel exercice pour quelle section (tableau de correspondance)</summary>

| Section | Quiz 🧠 et rappels 🔁 | Papier ✏️ ∂ 🧮 et réflexion | Notebook | Entretien 💼 |
|---|---|---|---|---|
| 21.1 et 21.2 Introduction, profondeur | Q1 | 21.10 | | |
| 21.2.2 à 21.2.5 Somme pondérée, partage de poids, noyau | Q2, R2 | 21.1, 21.4, 21.7 | 21.13 | E1 |
| 21.3 et 21.3.2 Convolution, vue « œil de mouche » | Q3 | 21.2, 21.9 | 21.14, 21.15 | |
| 21.3.1 et 21.3.3 Filtres, hiérarchie, champ récepteur | Q4 | 21.2, 21.5 | 21.17, 21.18, 21.19, 21.21, 21.31 | E1 |
| 21.3.4 et 21.3.5 Padding, stride | Q5 | 21.3 | 21.12, 21.16 | E2 |
| 21.4 à 21.4.2 Plusieurs canaux, hiérarchies | Q6 | 21.3, 21.4, 21.5 | 21.15, 21.19, 21.24, 21.26 | |
| 21.5 et 21.6 Convolutions 1D et 1 × 1 | Q7 | | 21.13, 21.20 | E3 |
| 21.7 à 21.7.2 Couche de convolution, initialisation, rétropropagation | Q8, R1, R3 | 21.4, 21.7 | 21.22, 21.24, 21.25, 21.31 | E2 |
| 21.8 Convolution transposée | Q9 | 21.3, 21.6 | 21.30 | |
| 21.9 Le convnet MNIST | Q10, R1 | 21.4, 21.11 | 21.18, 21.22, 21.23, 21.32 | |
| 21.9.1 VGG16 | Q10, Q12 | 21.8 | 21.26, 21.27 | E5 |
| 21.9.2 et 21.9.3 Regarder les filtres | Q10 | | 21.27, 21.28 | |
| 21.10 et 21.10.1 Adversaires, FGSM | Q11 | 21.10 | 21.29 | E4 |

</details>

## Objectifs d'apprentissage

À la fin du chapitre, tu sais :
- **calculer** à la main la taille de sortie, le nombre de paramètres et le champ récepteur d'une pile de convolutions et de poolings ;
- **expliquer** le partage de poids, le rôle des canaux, du padding, du stride, de la dilatation et des convolutions 1D et 1 × 1 ;
- **implémenter** en NumPy la convolution, la vue « œil de mouche » (`im2col`), le pooling, la convolution transposée et la rétropropagation d'une convolution, et les **valider** contre `torch.nn.functional` ;
- **construire** et **entraîner** un CNN PyTorch, puis **diagnostiquer** ses courbes et ses erreurs ;
- **visualiser** les filtres et les cartes d'activation d'un réseau pré-entraîné, et **interpréter** ce qu'ils détectent ;
- **construire** une attaque FGSM et **discuter** la robustesse et l'éthique des systèmes de vision ;
- **situer** VGG16 face aux architectures actuelles (ResNet, ConvNeXt, Vision Transformers) et aux modèles pré-entraînés.

> 🎯 **Où tu vas t'en servir**
> - **Mini-projet :** MP5 : ton `conv_output_size` (21.12) dimensionne la tête de ton classifieur CIFAR-10, et ton convnet de 📦 21.22 en est la première version ; le diagnostic de 🏆 21.32 est celui de ton projet.
> - **Entretien :** « pourquoi un CNN plutôt qu'un MLP ? » (💼 21.E1), « la taille et les paramètres d'une `Conv2d` » (21.E2), « à quoi sert une 1 × 1 ? » (21.E3), « les exemples adversariaux » (21.E4), « CNN ou Vision Transformer ? » (21.E5).
> - **Métier :** contrôle qualité, lecture de documents, imagerie : lire l'architecture d'un CNN, calculer ses formes et entraîner une tête sur ses propres images, c'est le quotidien de la vision industrielle.
> - **Ce que tu sauras montrer :** une librairie NumPy de convolution identique à PyTorch au milliardième près, de `im2col` à la rétropropagation, et une attaque FGSM contre ton propre CNN.
> - **Si tu n'as que 20 minutes ce soir :** ✏️ 21.3, 🧠 21.Q5, les dix premières flashcards.

## L'essentiel en 10 lignes

1. Un **filtre** (ou **noyau**, *kernel*) est une petite grille de poids, de 3 × 3 par exemple. On le pose sur chaque position de l'image ; en chaque position, il fait le produit scalaire de ses poids et des pixels qu'il recouvre. Les mêmes poids servent partout : c'est le **partage de poids**.
2. Ce que calculent les bibliothèques sous le nom de « convolution » est une **corrélation croisée** (*cross-correlation*) : le noyau n'est pas retourné, contrairement à la convolution des mathématiciens.
3. Une sortie ne dépend que des pixels sous le filtre, son **champ récepteur local** ; en empilant les couches, le champ récepteur grandit, et les filtres des couches hautes cherchent des **motifs de motifs**.
4. Un filtre $k \times k$ sur une entrée à $C_{in}$ canaux a $C_{in}k^2$ poids et un biais, **quelle que soit la taille de l'image** ; une couche de $C_{out}$ filtres a $C_{out}(C_{in}k^2 + 1)$ paramètres et produit $C_{out}$ **cartes d'activation** (*feature maps*).
5. Taille de sortie : $\left\lfloor \frac{H + 2p - d(k-1) - 1}{s} \right\rfloor + 1$, avec le **padding** $p$, le **stride** $s$ et la **dilatation** $d$. Un padding de $\frac{k-1}{2}$ (stride 1) garde la taille ; un stride de 2 la divise par 2.
6. Le **pooling** (maximum ou moyenne par bloc) réduit la taille sans rien apprendre ; aujourd'hui, on réduit plutôt par des convolutions à stride 2.
7. Une **convolution 1 × 1** mélange les canaux de chaque pixel, sans regarder ses voisins : elle réduit ou augmente le nombre de canaux à peu de frais. Une **convolution 1D** glisse le long d'une seule dimension (une séquence).
8. La **convolution transposée** agrandit l'image : chaque pixel d'entrée dépose une copie du noyau dans la sortie ; elle peut laisser des **artefacts en damier**.
9. Rétropropagation : le gradient d'un poids partagé est la **somme** des contributions de toutes les positions ; le gradient par rapport à l'entrée est une convolution transposée du gradient de sortie.
10. Un **exemple adversarial** est une image modifiée de façon invisible qui trompe le réseau ; FGSM le construit d'un seul pas, $\mathbf{x} + \varepsilon\,\mathrm{sign}(\nabla_{\mathbf{x}} L)$.

![Trois vignettes : (a) un neurone reçoit les trois canaux R, G, B d'un pixel, chacun avec son poids, et rend un score ; (b) le même neurone est recopié sur chaque pixel d'une grille 4 × 4, toutes les copies reliées à une seule boîte « poids partagés » ; (c) le neurone est élargi à un carré de 3 × 3 pixels sur 3 canaux, soit 27 entrées, 27 poids et un biais : un noyau](figures/neurone_couche.png)

*À regarder : de gauche à droite, tout le chapitre ; un neurone, puis le même partout (le partage de poids), puis le même élargi à un carré de pixels (le noyau).*

## 21.1 · Pourquoi ce chapitre ? ⏩

Les images sont des données à part : des millions de pixels, mais une structure forte, où ce qui compte est la forme que dessinent des pixels **voisins**, à n'importe quel endroit de l'image. Reconnaissance de visages, détection de cancers de la peau, restauration de photos, et même estimation de l'âge et du genre d'une personne à partir d'une photo, une application qui pose des questions éthiques sérieuses (⚖️ 21.10) : les **réseaux convolutifs** (*convolutional neural networks*, CNN, ou *convnets*) ont dominé la vision par ordinateur de 2012 à 2020, et ils restent partout, seuls ou à côté des Transformers. Leur ingrédient, la **couche de convolution**, sert aussi sur des sons, des séquences et du texte.

> 💼 **En entreprise** — L'essentiel de la vision industrielle passe par un réseau convolutif (ou un Transformer de vision), presque toujours **pré-entraîné** sur un grand dataset puis adapté au problème (bonus B1). Savoir lire l'architecture d'un CNN, calculer ses formes et ses paramètres, et entraîner une tête sur ses propres images est une compétence de base d'un ML engineer.

## 21.2 · Introduction

On se limite ici aux images 2D. Une image en niveaux de gris a **un** canal, une image en couleur en a **trois** (rouge, vert, bleu) : chaque pixel porte une valeur par canal, si bien qu'une photo de $224 \times 224$ pixels aplatie ferait $3 \times 224 \times 224 = 150\,528$ features. Le CNN ne l'aplatit justement pas : il garde la structure `(C, H, W)` pour profiter du voisinage des pixels. Ce qui sort d'une couche de convolution a autant de canaux qu'on veut ; on peut l'afficher tranche par tranche comme des images en niveaux de gris, mais ce n'est plus vraiment une image.

### 21.2.1 · Les deux sens de « profondeur »

Le mot **profondeur** (*depth*) a deux sens, qu'il faut séparer :
- pour un **tenseur** (une image, une sortie de couche), c'est le nombre de **canaux** : une image RGB a une profondeur de 3, la sortie d'une couche de 64 filtres une profondeur de 64 ;
- pour un **réseau**, c'est son nombre de **couches** : « deep learning » parle de celle-là.

Le workbook dit **canaux** pour le premier sens. En PyTorch, un mini-batch d'images a la forme `(N, C, H, W)` : exemples, canaux, hauteur, largeur (ch. 20).

### 21.2.2 · Une somme de valeurs pondérées ⏩

Partons d'un seul pixel en couleur, et d'un neurone à trois entrées (R, G, B), sans activation : ses trois poids choisissent la couleur qu'il « aime » (vignette (a) de la figure ci-dessus). Avec des valeurs entre 0 et 1, un neurone de poids $(-1, +1, +1)$ calcule $-R + G + B$ : son score est grand pour un pixel **cyan** (vert et bleu sans rouge), $-0{,}1 + 0{,}8 + 0{,}9 = 1{,}6$ pour le pixel $(0{,}1 ;\ 0{,}8 ;\ 0{,}9)$, et négatif pour un rouge vif. ✏️ 21.1 construit de la même façon un détecteur de jaune.

On applique ensuite ce neurone à **chaque pixel** de l'image, l'un après l'autre, et l'on range chaque score à la place du pixel : on obtient une nouvelle image d'**un seul canal**, la carte du « cyan » de l'image. Garde ce neurone en tête : le §21.6 lui donnera un nom.

### 21.2.3 · Le partage de poids ⏩

Le neurone qu'on promène emporte ses poids avec lui : chaque pixel est évalué **de la même façon**, par les mêmes poids ; seules ses entrées changent (vignette (b)). C'est le **partage de poids** (*weight sharing*), et c'est ce que fait un GPU, qui calcule des milliers de positions en parallèle avec les mêmes poids. Pour détecter une autre couleur, il suffit de changer les poids partagés. Deux conséquences, que le reste du chapitre exploite :
- **peu de paramètres** : le nombre de poids d'un filtre ne dépend pas de la taille de l'image ;
- **un motif est cherché partout** : un filtre qui reconnaît un bord le reconnaît en haut à gauche comme en bas à droite (la convolution est *équivariante par translation* : déplacer le motif dans l'image déplace sa réponse dans la carte).

### 21.2.4 · Le champ récepteur local

On relie maintenant le neurone à un petit carré de pixels, presque toujours de côté impair (1, 3, 5 ou 7), par exemple 3 × 3 : il reçoit 9 valeurs (en niveaux de gris), les multiplie par ses 9 poids et additionne (vignette (c), avec trois canaux). Ce carré est son **champ récepteur local** (*local receptive field*), ou son **empreinte** (*footprint*). Une case du filtre sert d'**ancre** (*anchor*), en général celle du centre ; le pixel sous l'ancre est le **pixel focal** (*focus pixel*), et la sortie va à sa place. Un côté impair donne un centre, d'où la préférence pour 3, 5, 7.

### 21.2.5 · Le noyau

Les poids du neurone qu'on promène s'appellent le **noyau** (*kernel*, mot venu des mathématiques) ou le **filtre** (*filter*, le neurone « filtre » l'image). On emploie aussi « filtre » pour le neurone lui-même, et « filtrer une image » pour lui appliquer un noyau. Le workbook garde l'anglais **kernel** dans le code (`kernel_size`) et dit « noyau » ou « filtre » dans la prose (BIBLE §22), comme pour le noyau d'un SVM au ch. 13.

## 21.3 · La convolution ⏩

Deux listes de même longueur, des entrées et des poids, qu'on multiplie terme à terme avant d'additionner : c'est ce que fait un neurone sans activation. En deux dimensions, ce sont deux grilles de même forme. **Convoluer** un filtre avec une image, c'est le poser en chaque position et ranger chaque somme à sa place. Sans rien ajouter au bord, un filtre 3 × 3 ne peut se poser qu'aux positions où il tient entièrement : la sortie est plus petite que l'entrée, de $k - 1$ pixels dans chaque direction.

![Une image 7 × 7 en noir (0) et blanc (1) et un noyau 3 × 3 qui vaut +1 sur sa rangée du milieu et −1 sur les deux autres ; le noyau glisse position par position, les neuf produits s'écrivent dans la fenêtre orange (+1 en bleu, −1 en orange, 0 en gris), et leur somme remplit une case de la carte de sortie 5 × 5 à droite, jusqu'à ce qu'elle soit pleine](figures/anim_noyau_glisse.gif)

*Regarde les produits dans la fenêtre : un +1 bleu par pixel blanc sous la rangée du milieu, un −1 orange par pixel blanc ailleurs ; la case vaut 3, le maximum, seulement sur un trait horizontal de trois pixels. — [version fixe](figures/anim_noyau_glisse.png)*

**La formule.** Pour une image $x$ d'un canal et un noyau $w$ de $k_h \times k_w$ poids, sans padding, la sortie $y$ en position $(i, j)$ est

$$y_{i,j} = b + \sum_{u=0}^{k_h-1}\sum_{v=0}^{k_w-1} w_{u,v}\; x_{i+u,\ j+v},$$

où $(i, j)$ est la position du **coin en haut à gauche** de la fenêtre (la convention des bibliothèques : l'indice 0 de la sortie correspond à la première fenêtre entière). Avec une ancre au centre, c'est la même chose décalée de $\frac{k-1}{2}$.

> 🧮 **Rappel maths — corrélation croisée et convolution** — La convolution des mathématiciens **retourne** le noyau avant de le faire glisser : en une dimension, $(x * w)_i = \sum_u w_u\,x_{i-u}$, alors que la corrélation croisée calcule $\sum_u w_u\,x_{i+u}$. Sur un exemple : $x = (2, 0, 1, 3)$ et $w = (1, 2)$ donnent, en corrélation, $(2, 2, 7)$, et en convolution, avec le noyau retourné $(2, 1)$, $(4, 1, 5)$. Pour un noyau symétrique, les deux coïncident. Dans un réseau, la différence n'a pas d'importance : le noyau est **appris**, et l'apprentissage trouverait le noyau retourné. Elle en a beaucoup quand on programme l'opération et sa rétropropagation, ou quand on compare à SciPy (`scipy.signal.convolve2d` retourne le noyau, `scipy.signal.correlate2d` non).

> 🕰️ **Mise à jour (2026) — « convolution » ou corrélation croisée** — **En 2018 :** on parlait de convolution en laissant de côté la définition formelle, qui ne changerait rien. · **Aujourd'hui :** la documentation de PyTorch le dit en toutes lettres : `nn.Conv2d` calcule une **corrélation croisée** ; le noyau n'est jamais retourné, et tous les frameworks font de même. · **Faut-il quand même l'apprendre ?** Oui : c'est indispensable pour coder `conv2d`, sa rétropropagation (où le noyau retourné apparaît) et la convolution transposée. · *Source :* [documentation de `torch.nn.Conv2d`](https://docs.pytorch.org/docs/2.11/generated/torch.nn.Conv2d.html)

### 21.3.1 · Les filtres ⏩

Pourquoi faire glisser un filtre ? Parce qu'un filtre est un **détecteur de motif** (*feature detector*) : ses poids dessinent le motif qu'il cherche, et en chaque position le produit scalaire est grand quand les pixels ressemblent au dessin. Attention au mot **feature** : jusqu'ici, c'était une colonne d'un tableau de données (ch. 1) ; dans un CNN, on l'emploie aussi pour la structure qu'un filtre cherche (« un filtre de rayures »). Le noyau de l'animation, $+1$ sur sa rangée du milieu et $-1$ ailleurs, cherche un petit trait horizontal blanc sur fond noir : le score maximal, 3, n'est atteint que lorsque la rangée du milieu de la fenêtre est entièrement blanche et les deux autres entièrement noires (un trait plus long que trois pixels répond à plusieurs positions voisines). 🎨 21.17 te fait chasser de la même façon des rayures verticales.

![Une image de 64 × 64 pixels contenant un carré blanc, un disque gris et une barre diagonale, puis la réponse de trois filtres faits main : un filtre de bord vertical répond (en rouge positif, en bleu négatif) aux bords verticaux du carré et du disque, un filtre de bord horizontal à leurs bords horizontaux, et un filtre de flou rend une image adoucie ; chaque sortie est un peu plus petite que l'image](figures/filtres.png)

*À regarder : chaque filtre ne répond qu'à son motif (un bord vertical, un bord horizontal), à n'importe quel endroit de l'image ; le flou, lui, répond partout.*

Avec des filtres plus grands et des valeurs plus fines que $\pm 1$, on cherche des motifs plus subtils, et des filtres classiques font du traitement d'image : flou, netteté, détection de bords (📦 21.19). Surtout, **on ne dessine pas les filtres à la main** : un CNN les **apprend**. Chaque valeur d'un noyau est un poids comme un autre ; la rétropropagation (ch. 18) calcule son gradient et la descente de gradient le corrige, jusqu'à ce que les filtres trouvent les motifs qui aident à prédire les labels.

![Douze filtres 7 × 7 de la première couche d'un petit CNN entraîné sur Fashion-MNIST, à neuf moments de l'entraînement, de la mise à jour 0 à la 564 : au départ, du bruit aléatoire ; puis, très vite, des bords verticaux et horizontaux, des taches et des rayures ; à droite, la loss qui descend](figures/anim_filtres_apprennent.gif)

*Regarde les douze petits carrés pendant les cent premières mises à jour : le bruit du départ s'organise en bords et en rayures pendant que la loss chute, puis plus rien ne bouge beaucoup (chaque filtre est affiché à sa propre échelle). — [version fixe](figures/anim_filtres_apprennent.png)*

### 21.3.2 · La vue « œil de mouche »

Une autre façon de voir la même opération : au lieu de faire glisser le filtre, on **découpe** l'image en petits morceaux qui se chevauchent, chacun de la taille du filtre (comme les facettes d'un œil de mouche), puis l'on applique le filtre à chaque morceau. Le résultat est identique.

C'est plus qu'une image : c'est une façon classique de calculer une convolution (PyTorch la garde comme voie de repli sur CPU). L'opération **im2col** (*image to columns*) range chaque morceau, aplati, dans une **colonne** d'une matrice ; la convolution devient alors **un seul produit matriciel** entre les filtres aplatis (une ligne par filtre) et cette matrice de colonnes. Pour une image d'un canal de $H \times W$ pixels et un filtre $k \times k$ sans padding, il y a $(H - k + 1)(W - k + 1)$ morceaux de $k^2$ valeurs ; avec $C$ canaux, chaque colonne a $Ck^2$ valeurs. Le prix : chaque pixel est recopié jusqu'à $k^2$ fois. En PyTorch, c'est `torch.nn.functional.unfold` ; ta fonction `im2col` (🔨 21.14) produit le même rangement.

![Une image 4 × 4 dont les valeurs vont de 1 à 16, puis ses quatre morceaux 3 × 3 (positions (0, 0), (0, 1), (1, 0) et (1, 1)), chacun surligné d'une couleur, et la matrice 9 × 4 dont chaque colonne est un morceau aplati ; un filtre aplati en une ligne de 9 poids, multiplié par cette matrice, donne les quatre sorties d'un coup](figures/im2col.png)

*À regarder : chaque colonne de la matrice est un morceau de l'image, aplati ; une ligne de poids fois la matrice donne toute la carte de sortie d'un coup.*

### 21.3.3 · Des hiérarchies de filtres

Les systèmes visuels réels semblent organisés en **couches** successives, chacune à un niveau d'abstraction plus élevé. Un exemple : trouver un visage dans une image binaire de 27 × 27 pixels encombrée d'autres formes, avec trois niveaux de filtres 3 × 3. Au niveau 1, cinq filtres cherchent des briques élémentaires (trait horizontal, trait vertical, bloc plein, extrémités d'un trait), puis un **max pooling** 3 × 3 réduit chaque carte à 9 × 9 ; au niveau 2, trois filtres combinent ces briques en œil, nez et bouche, puis un second pooling réduit à 3 × 3 ; au niveau 3, deux filtres reconnaissent un visage de face ou de profil. Dix filtres en tout, et chacun trouve son motif à **n'importe quelle position** (🎨 21.21 te fait construire ce détecteur).

Deux leçons. Les couches hautes cherchent des **motifs de motifs** : une **hiérarchie d'échelles** (*hierarchy of scales*). Et un petit filtre d'une couche haute « voit » une grande région de l'image d'origine, son **champ récepteur** (*receptive field*), qui se calcule.

> ✋ **Arrête-toi — ce que voit la deuxième couche** — Deux convolutions 3 × 3 de stride 1 sont empilées. Une sortie de la **deuxième** dépend d'un carré de combien de pixels de côté de l'image ?
> Écris ta réponse avant de lire la suite.
>
> <details><summary>Réponse</summary>
>
> 5 × 5. Elle lit 3 × 3 sorties de la première couche, qui se recouvrent ; chacune déborde d'un pixel de chaque côté : $3 + 2 = 5$.
>
> </details>

![Une pile à une dimension : une entrée de 16 cases, une convolution de noyau 5, un pooling de taille 2 et de stride 2, une convolution de noyau 3 ; une case de la dernière couche s'allume en orange, puis, couche après couche en descendant, les cases dont elle dépend : 3 sorties du pooling, 6 de la première convolution, 10 cases de l'entrée ; puis sa voisine, dont les 10 cases sont décalées de 2](figures/anim_champ_recepteur.gif)

*Suis le compteur à droite, 1 → 3 → 6 → 10, puis regarde la voisine : ses dix cases sont décalées de 2, le produit des strides des couches du dessous. — [version fixe](figures/anim_champ_recepteur.png)*

**Le champ récepteur.** Raisonnons sur une dimension. Une sortie de la couche 1 (noyau $k_1$) dépend de $k_1$ pixels. Une sortie de la couche 2 dépend de $k_2$ sorties consécutives de la couche 1 ; si la couche 1 avait un stride $s_1$, ces sorties sont espacées de $s_1$ pixels, et elles couvrent $k_1 + (k_2 - 1)s_1$ pixels. En général, avec $r_0 = 1$ :

$$r_\ell = r_{\ell-1} + (k_\ell - 1)\prod_{i<\ell} s_i ,$$

où le produit des strides des couches précédentes (le « saut » entre deux sorties voisines, mesuré en pixels d'entrée) multiplie le débord de chaque nouveau noyau. Un pooling compte comme une couche (son $k$ et son $s$) ; une dilatation $d$ remplace $k$ par $d(k - 1) + 1$. Exemple : trois convolutions 3 × 3 de strides 2, 2 et 1 donnent $r_1 = 3$, $r_2 = 3 + 2 \times 2 = 7$, puis $r_3 = 7 + 2 \times 4 = 15$.

> ⚠️ **Piège classique — un champ récepteur sous-estimé** — Pour un filtre 3 × 3 posé après un pooling 3 × 3, on est tenté de dire qu'il « voit » 9 × 9 pixels : les 3 × 3 cases du niveau réduit, de 3 pixels chacune. C'est oublier que chaque case du niveau réduit vient elle-même d'un filtre qui déborde de son bloc. Seule la formule donne le bon compte (✏️ 21.5).

> 🔗 **Lien avec les ch. 10 et 20** — Le ch. 10 a rappelé ce que la vision artificielle doit au cortex visuel (D. Hubel et T. Wiesel, puis le Neocognitron de K. Fukushima, 1980) ; le ch. 20 a montré l'apprentissage **hiérarchique**. Une couche dense voit toute l'entrée d'un coup ; une couche de convolution n'en voit qu'un morceau, mais partout.

### 21.3.4 · Le padding ⏩

Que faire quand le filtre déborde de l'image ? Trois choix :
- **interdire** le débord (padding `"valid"`) : la sortie rétrécit de $k - 1$ pixels par dimension ; après plusieurs couches, il ne reste presque rien ;
- **compléter** l'image par une bordure de zéros, le **zero-padding** ; avec $p = \frac{k - 1}{2}$ zéros de chaque côté (noyau impair, stride 1), la sortie garde la taille de l'entrée (padding `"same"`) ;
- plus rarement, recopier les bords ou les refléter (`padding_mode="replicate"` ou `"reflect"` dans PyTorch).

En pratique, la couche de convolution gère elle-même la bordure. En PyTorch, `nn.Conv2d(C_in, C_out, k, padding=1)` met un zéro de chaque côté, et `padding="same"` calcule la bordure qu'il faut (seulement avec un stride de 1). Pour un noyau **pair**, la bordure totale $k - 1$ est impaire : PyTorch met la rangée et la colonne en trop **en bas et à droite**.

### 21.3.5 · Le stride ⏩

Rien n'oblige le filtre à avancer d'un pixel à la fois : on peut sauter des positions, en avançant de $s$ pixels, le **stride** (*pas*). La sortie est plus petite d'un facteur proche de $s$ dans chaque direction. Avec un filtre $k \times k$ et un stride de $k$, les fenêtres ne se chevauchent plus.

> ✋ **Arrête-toi — une taille de sortie** — Une ligne de 20 pixels, un noyau de 3, sans padding, un stride de 2 : combien de positions pour le noyau ?
> Écris ta réponse avant de lire la suite.
>
> <details><summary>Réponse</summary>
>
> 9 : il se pose en 0, 2, 4, …, 16 (la fenêtre partie de 16 finit au pixel 18) ; partir de 18 déborderait. Le dernier pixel, le 19, n'est lu par aucune fenêtre.
>
> </details>

**La formule des tailles.** Avec une entrée de longueur $H$, un noyau $k$, un padding $p$ de chaque côté, un stride $s$ et une dilatation $d$ (les poids du noyau espacés, §21.8 ; $d = 1$ sinon), la longueur de sortie est

$$H_{out} = \left\lfloor \frac{H + 2p - d\,(k-1) - 1}{s} \right\rfloor + 1 .$$

On la lit ainsi : la fenêtre couvre $d(k - 1) + 1$ cases ; dans les $H + 2p$ cases de l'entrée complétée, elle peut se poser à la première case, puis tous les $s$ cases, tant qu'elle tient. La partie entière $\lfloor\cdot\rfloor$ (0B) dit qu'une fenêtre incomplète en fin de ligne est **perdue**. Exemples : une entrée de 32, un noyau de 5 et un padding de 2 donnent $\lfloor (32 + 4 - 5)/1 \rfloor + 1 = 32$ ; avec un stride de 2, $\lfloor 31/2 \rfloor + 1 = 16$. C'est la formule de PyTorch ; elle vaut aussi pour le pooling (avec $d = 1$), et c'est ta fonction `conv_output_size` (🔨 21.12). La manipulation qui précède 21.12 dans le notebook te laisse régler les quatre lettres sur une image de 9 × 9 et voir la rangée perdue.

![Trois grilles d'entrée de 7 × 7 pixels et un filtre 3 × 3 : sans padding et stride 1, le filtre se pose en 5 × 5 positions ; avec un padding de 1 (une bordure de zéros) et un stride de 1, en 7 × 7 positions, la taille est gardée ; avec un padding de 1 et un stride de 2, en 4 × 4 positions, un pixel focal sur deux dans chaque direction](figures/padding_stride.png)

*À regarder : les carrés orange, un par case de sortie ; la bordure grise de zéros les fait aller jusqu'au bord, le stride de 2 en garde un sur deux dans chaque direction.*

## 21.4 · La convolution en plusieurs dimensions

Une image en couleur a trois canaux. Un filtre a **ses propres poids pour chaque canal** : un petit bloc de $3 \times 3 \times 3 = 27$ poids, qu'on pose sur un bloc de même forme de l'image (une « carotte » de 3 × 3 pixels sur 3 canaux, la vignette (c) de la carte du chapitre). On multiplie terme à terme et l'on additionne les 27 produits : une **seule** valeur, donc une sortie d'un seul canal.

On peut aussi appliquer trois filtres 2D séparés, chacun à **son** canal, qui produisent trois sorties : c'est la **convolution par canal** (*depthwise convolution*), le paramètre `groups = C_in` de `nn.Conv2d`. Entre les deux, `groups = g` coupe les canaux en $g$ groupes : chaque groupe de canaux d'entrée n'alimente que son groupe de canaux de sortie, et chaque filtre n'a que $C_{in}/g$ canaux. Les réseaux légers (MobileNet) enchaînent une convolution par canal et une convolution 1 × 1 (§21.6), pour beaucoup moins de paramètres.

**La formule générale.** Pour un mini-batch $x$ de forme $(N, C_{in}, H, W)$, des poids $W$ de forme $(C_{out}, C_{in}, k_h, k_w)$ (l'ordre de PyTorch) et un biais $b$ par canal de sortie, avec un stride $s$ et un padding $p$ (l'entrée complétée est notée $x$ aussi) :

$$y_{n,o,i,j} = b_o + \sum_{c=0}^{C_{in}-1}\ \sum_{u=0}^{k_h-1}\ \sum_{v=0}^{k_w-1} W_{o,c,u,v}\; x_{n,\,c,\ s\,i+u,\ s\,j+v} .$$

Le filtre $o$ produit la carte $o$ de la sortie, en sommant sur **tous** les canaux d'entrée. Avec une dilatation $d$, les indices deviennent $s\,i + d\,u$ et $s\,j + d\,v$.

### 21.4.1 · Des filtres à plusieurs canaux ⏩

On peut appliquer plusieurs filtres à la même entrée : chacun produit sa carte, et les cartes s'empilent en un tenseur de sortie à autant de canaux que de filtres. La règle qui ne souffre pas d'exception : **la profondeur d'un filtre est égale au nombre de canaux de son entrée**, et **le nombre de filtres est le nombre de canaux de sortie**.

> ✋ **Arrête-toi — les poids d'un filtre** — Un filtre 5 × 5 sur une photo RGB de 224 × 224 pixels : combien de poids et de biais ? Et sur une photo de 1 000 × 1 000 pixels ?
> Écris ta réponse avant de lire la suite.
>
> <details><summary>Réponse</summary>
>
> $3 \times 5 \times 5 = 75$ poids et 1 biais, dans les deux cas : la profondeur du filtre est celle de l'entrée (3), et la taille de l'image n'intervient pas (partage de poids).
>
> </details>

Une couche est donc décrite par $(C_{in}, C_{out}, k)$, et elle a

$$\#\text{param} = C_{out}\,(C_{in}\,k_h\,k_w + 1)$$

paramètres (un biais par filtre), quelle que soit la taille de l'image. Exemple : 16 filtres 5 × 5 sur une entrée à 8 canaux, $16 \times (8 \times 25 + 1) = 3\,216$ paramètres. PyTorch te fait écrire $C_{in}$ (`nn.Conv2d(C_in, C_out, k)`) et refuse un tenseur au mauvais nombre de canaux.

![Une entrée à 5 canaux, trois filtres de 5 canaux chacun, et une sortie à 3 canaux : chaque filtre, en sommant sur tous les canaux d'entrée, produit une carte de la sortie ; le nombre de paramètres de la couche est 3 × (5k² + 1)](figures/canaux.png)

*À regarder : chaque filtre a la profondeur de l'entrée (5) et ne produit qu'**une** carte ; trois filtres, trois cartes.*

### 21.4.2 · Le stride pour construire une hiérarchie ⏩

Un stride de 2 divise la taille par 2, un stride de 3 par 3 : c'est un moyen simple de réduire l'image d'une couche à l'autre, pour que les couches suivantes travaillent plus vite et cherchent des motifs plus grands. Par exemple, sur une image de 600 × 600 pixels en niveaux de gris : 8 filtres 5 × 5 avec un padding de 2 et un stride de 2 (300 × 300 × 8), puis 4 filtres 3 × 3 de stride 3 pour viser 100 × 100 × 4 (✏️ 21.3 te fait trouver le padding qui donne vraiment 100).

**Pooling ou stride ?** On peut réduire l'image de deux façons : une convolution de stride 2, ou une convolution de stride 1 suivie d'une couche de **pooling** (ch. 20) qui ne garde, de chaque bloc $k \times k$, que le maximum (*max pooling*) ou la moyenne (*average pooling*). Le pooling n'apprend rien et traite chaque canal à part ; un max pooling 2 × 2 de stride 2 (le réglage habituel) divise la hauteur et la largeur par 2 et garde le nombre de canaux. La réduction par le stride est devenue plus courante, plus rapide et souvent aussi bonne (J. T. Springenberg et coll., 2015, remplacent tous les poolings d'un réseau par des convolutions de stride 2 sans perte d'accuracy) ; 🔬 21.26 te fera comparer les deux sur CIFAR-10.

![À gauche, une convolution de stride 1 sur une grille 8 × 8 calcule ses 64 positions, puis un max pooling 2 × 2 en garde 16 ; à droite, une convolution de stride 2 ne calcule que ces 16 positions](figures/stride_pooling.png)

*À regarder : la même sortie 4 × 4 des deux côtés ; à gauche, 64 positions calculées pour en garder 16, à droite seulement les 16.*

> 🧮 **Rappel outil — le pooling dans PyTorch** — `nn.MaxPool2d(k)` et `nn.AvgPool2d(k)` prennent un stride égal à `k` par défaut ; leur taille de sortie suit la formule des tailles, avec une partie entière (un bloc incomplet est perdu). Un `padding` y est permis, au plus la moitié de `k` ; pour le max pooling, les cases ajoutées ne gagnent jamais (elles comptent comme $-\infty$), pour le pooling moyen elles comptent comme des zéros dans la moyenne (`count_include_pad=True`). Le **pooling moyen global** (`nn.AdaptiveAvgPool2d(1)`) résume chaque canal par sa moyenne sur toute la carte, quelle que soit sa taille.

## 21.5 · La convolution 1D

Dans une **convolution 1D**, le filtre glisse le long d'**une seule** dimension. Exemple : un texte, où chaque mot est un vecteur de nombres (son *embedding*, bonus B2) ; le filtre couvre toute la largeur du vecteur et quelques mots consécutifs, et il descend d'un mot à la fois. Le nom vient de cette direction unique, pas de la forme du filtre. En PyTorch, c'est `nn.Conv1d(C_in, C_out, k)` sur des tenseurs `(N, C, L)` : la longueur $L$ est l'axe de glissement, et la largeur du vecteur devient le nombre de canaux $C_{in}$. Un filtre a donc $C_{in}\,k$ poids. Les convolutions 1D servent aux sons, aux séries temporelles (ch. 22) et ont servi à classer des phrases.

## 21.6 · Les convolutions 1 × 1

Un filtre 1 × 1 ne regarde qu'**un pixel**, mais tous ses canaux : en chaque position, il fait la somme pondérée des $C_{in}$ valeurs du pixel. C'est le détecteur de cyan du §21.2.2, appliqué à un tenseur de profondeur quelconque.

> ✋ **Arrête-toi — une 1 × 1** — Une convolution 1 × 1 fait passer un tenseur de 256 canaux à 64 canaux. Combien de paramètres, et que devient la hauteur de l'image ?
> Écris ta réponse avant de lire la suite.
>
> <details><summary>Réponse</summary>
>
> $64 \times (256 + 1) = 16\,448$ paramètres ; la hauteur et la largeur ne changent pas (un noyau de 1 sans padding garde la taille).
>
> </details>

$C_{out}$ filtres 1 × 1 transforment un tenseur de $C_{in}$ canaux en un tenseur de $C_{out}$ canaux, **sans changer sa taille** ; c'est une couche dense appliquée séparément à chaque pixel, avec les mêmes poids partout, et elle a $C_{out}(C_{in} + 1)$ paramètres. À ne pas confondre avec une convolution 1D : elles n'ont rien à voir. Son usage principal : **réduire le nombre de canaux** avant une opération coûteuse (300 canaux très corrélés ramenés à 175, et la suite va presque deux fois plus vite). La ressemblance avec la PCA du ch. 12 : chaque nouvelle valeur est une combinaison linéaire des anciennes. La différence : la PCA choisit des directions orthogonales qui gardent le plus de variance, sans regarder la cible ; les poids d'une 1 × 1 sont **appris** pour aider la loss, et suivis en général d'une activation. Les modules Inception (GoogLeNet) et les blocs « goulot d'étranglement » (*bottleneck*) de ResNet reposent sur elles.

## 21.7 · Une couche de convolution ⏩

Dans une bibliothèque, on décrit une couche de convolution par le nombre de filtres, leur taille, et éventuellement le stride, le padding et l'activation ; la bibliothèque crée les filtres, les initialise, et les améliore par rétropropagation. Sa sortie, une tranche par filtre, s'appelle une **carte d'activation** : elle dit où, dans l'entrée, chaque motif est présent. Par défaut, le stride vaut 1 et il n'y a pas de padding.

**Ce que tu écris, ce que PyTorch fait.** Tes fonctions `mylearn.conv` et PyTorch calculent les mêmes nombres (la cellule 🪞 de 21.15 les met côte à côte) ; la bibliothèque ajoute le reste :

| Ce que tu as écrit (NumPy) | La ligne PyTorch | Ce que PyTorch ajoute |
|---|---|---|
| `conv2d(x, w, b, stride, padding, dilation, groups)`, une soixantaine de lignes | `F.conv2d(x, w, b, ...)` ou `nn.Conv2d(C_in, C_out, k)` | du code C++ ou cuDNN rapide, le GPU, des poids créés et initialisés pour toi |
| `im2col` | `F.unfold` | rien : c'est le même rangement |
| `max_pool2d`, `avg_pool2d` | `nn.MaxPool2d`, `nn.AvgPool2d` | les indices du maximum, pour la passe arrière |
| `conv2d_backward` (🔨 21.31) | `loss.backward()` | l'autograd : la passe arrière de **toute** la pile, sans l'écrire |

> 🕰️ **Mise à jour (2026) — le format des images** — **En 2018 :** les tenseurs de Keras, canaux en dernier : `(N, H, W, C)`. · **Aujourd'hui :** PyTorch attend les canaux en premier, `(N, C, H, W)`, et ses poids de convolution ont la forme `(C_out, C_in/groups, k_h, k_w)` ; « channels last » n'y est qu'un **format mémoire**, qui accélère certains GPU sans changer la forme logique. · **Faut-il quand même l'apprendre ?** Oui : en traduisant un code, c'est la source d'erreurs de forme la plus fréquente (🐛 21.24) ; `x.permute(0, 3, 1, 2)` passe de NHWC à NCHW, `reshape` ne le fait **pas** (🔁 21.R3). · *Source :* [documentation de `torch.nn.Conv2d`](https://docs.pytorch.org/docs/2.11/generated/torch.nn.Conv2d.html)

### 21.7.1 · Initialiser les poids des filtres

Deux filtres identiques n'apportent rien de plus qu'un seul. Pire, si **tous** les poids (et les biais) d'un réseau partent de la même valeur, les filtres d'une couche reçoivent les mêmes gradients et restent identiques pour toujours : c'est le problème de **symétrie** (ch. 16). Des valeurs aléatoires le **brisent** (*symmetry breaking*) ; les initialisations de **Glorot** (ou Xavier) et de **He** (ch. 16) choisissent leur échelle. Pour une convolution, le **fan-in** d'un neurone est le nombre de valeurs qu'il reçoit : $C_{in}\,k_h\,k_w$ (et le fan-out, $C_{out}\,k_h\,k_w$). He tire les poids avec un écart-type $\sqrt{2/\text{fan-in}}$ ; pour un filtre 3 × 3 sur 32 canaux, $\sqrt{2/288} \approx 0{,}083$. Glorot équilibre l'entrée **et** la sortie, avec une variance $\frac{2}{\text{fan-in} + \text{fan-out}}$.

> 🕰️ **Mise à jour (2026) — l'initialisation par défaut** — **En 2018 :** Keras initialisait ses convolutions avec Glorot. · **Aujourd'hui :** `nn.Conv2d` tire ses poids uniformément entre $\pm 1/\sqrt{\text{fan-in}}$ (`kaiming_uniform_(a=√5)`) : une variance six fois plus petite que celle de He. On écrit souvent `nn.init.kaiming_normal_(conv.weight, nonlinearity="relu")` ; avec une batchnorm après chaque convolution, le choix compte beaucoup moins. · **Faut-il quand même l'apprendre ?** Oui : un réseau profond sans normalisation peut ne pas apprendre du tout avec une mauvaise échelle (🔬 21.25). · *Source :* [documentation de `torch.nn.init`](https://docs.pytorch.org/docs/2.11/nn.init.html)

### 21.7.2 · La rétropropagation d'une convolution

Comment les filtres s'apprennent-ils ? Par la même rétropropagation qu'au ch. 18, avec une seule idée nouvelle : un poids **partagé** sert à toutes les positions. Prenons une dimension, sans padding ni stride : $y_i = b + \sum_u w_u\,x_{i+u}$, et notons $g_i = \partial L/\partial y_i$ le gradient qui arrive de la couche suivante.
- **Le gradient d'un poids.** Le poids $w_u$ intervient dans **chaque** sortie $y_i$, avec le coefficient $x_{i+u}$. Comme au ch. 18 pour un nœud utilisé plusieurs fois, les contributions s'**additionnent** : $\frac{\partial L}{\partial w_u} = \sum_i g_i\,x_{i+u}$, une corrélation de l'entrée par le gradient de sortie. Sur un mini-batch, on additionne aussi sur les exemples. Le biais reçoit $\sum_i g_i$.
- **Le gradient par rapport à l'entrée.** Un pixel $x_j$ intervient dans toutes les fenêtres qui le recouvrent, avec le poids $w_{j-i}$ dans la fenêtre $i$ : $\frac{\partial L}{\partial x_j} = \sum_i g_i\,w_{j-i}$. C'est une convolution « pleine » (*full*, padding de $k - 1$) de $g$ par le noyau **retourné**, et exactement une **convolution transposée** de $g$ par $w$ (§21.8) : la passe arrière d'une convolution est une convolution transposée, et inversement.

Avec un stride, le gradient de sortie s'étale comme dans une convolution transposée (des zéros entre ses valeurs) ; avec un padding, on calcule le gradient de l'entrée complétée, puis on retire la bordure. ∂ 21.7 te fait dériver ces formules en une dimension, et 🔨 21.31 les programmer en deux dimensions, vérifiées contre l'autograd de PyTorch (et par `gradient_check` du ch. 18, le premier réflexe pour toute passe arrière écrite à la main).

## 21.8 · La convolution transposée ⏩

Pour **agrandir** une image (*upsampling*), par exemple dans un réseau qui produit une image (autoencodeurs, ch. 25 ; segmentation), on peut ajouter une couche de suréchantillonnage (ch. 20), ou faire l'agrandissement **pendant** la convolution : c'est la **convolution transposée** (*transposed convolution*), aussi appelée **convolution à stride fractionnaire**. « Transposée » vient de l'écriture matricielle : une convolution est une multiplication par une grande matrice creuse $\mathbf{C}$, la convolution transposée une multiplication par $\mathbf{C}^\top$. On évite le nom de **déconvolution**, déjà pris (l'inverse exact d'une convolution, en traitement du signal).

> ✋ **Arrête-toi — des tampons qui se chevauchent** — En une dimension, une entrée de 3 valeurs ; chaque valeur dépose une copie d'un noyau de longueur 3 dans la sortie, la valeur $i$ à partir de la case $2i$ (stride 2). Combien de cases a la sortie, et lesquelles reçoivent deux copies ?
> Écris ta réponse avant de lire la suite.
>
> <details><summary>Réponse</summary>
>
> 7 cases ($(3 - 1) \times 2 + 3$) ; les copies couvrent 0-2, 2-4 et 4-6 : les cases 2 et 4 en reçoivent deux, les autres une.
>
> </details>

**La vue « tampon ».** Chaque pixel d'entrée $x_{i,j}$ dépose dans la sortie une copie du noyau multipliée par sa valeur, $x_{i,j}\,w$, avec son coin en $(s\,i, s\,j)$ ; là où les tampons se chevauchent, on additionne (puis on retire $p$ cases de chaque bord). Avec un noyau $k$, un stride $s$ et un padding $p$ (au sens de PyTorch : ce qu'on retire de chaque côté de la sortie),

$$H_{out} = (H - 1)\,s - 2p + k .$$

Exemple : une entrée de 4, un noyau de 5, un stride de 2 et un padding de 1 donnent $3 \times 2 - 2 + 5 = 9$. Une recette équivalente, celle de ta fonction `conv_transpose2d` (🔨 21.30) : insérer $s - 1$ zéros entre les pixels (« un stride de $1/s$ », d'où le nom), ajouter $k - 1 - p$ zéros de chaque côté, et corréler avec le noyau **retourné** dans les deux directions (ses deux axes de canaux échangés).

![Une entrée 3 × 3 dont les pixels s'allument un par un ; à chaque pixel, un tampon de la taille du noyau se pose dans deux sorties, avec son coin en (2i, 2j), et chaque case compte les tampons qui la couvrent ; avec un noyau 3 × 3, la sortie 7 × 7 finit en damier de 1, 2 et 4 ; avec un noyau 4 × 4, la sortie 8 × 8 a un intérieur uniforme à 4](figures/anim_tampon.gif)

*Compare les deux sorties à la fin : avec le noyau 3, les comptes alternent 1, 2, 4, un damier ; avec le noyau 4, multiple du stride, l'intérieur est uniforme. — [version fixe](figures/anim_tampon.png)*

**Les artefacts en damier.** Quand $k$ n'est pas un multiple de $s$, certaines cases de sortie reçoivent plus de tampons que leurs voisines, et des motifs en damier apparaissent dans les images produites (A. Odena, V. Dumoulin et C. Olah, 2016). Le remède le plus courant : agrandir d'abord l'image par interpolation (`nn.Upsample`), puis faire une convolution ordinaire, ou choisir $k$ multiple de $s$.

> ⚠️ **Piège classique — la « convolution dilatée »** — On lit parfois « convolution dilatée » pour l'insertion de zéros **entre les pixels de l'entrée**. Dans les bibliothèques et les articles, la **dilatation** (*dilated* ou *atrous convolution*) est autre chose : ce sont les **poids du noyau** qu'on espace, en sautant $d - 1$ pixels entre deux poids (`nn.Conv2d(..., dilation=d)`), pour agrandir le champ récepteur sans ajouter de poids ni réduire l'image ; un noyau 3 × 3 de dilatation 2 couvre 5 × 5 pixels. L'insertion de zéros dans l'entrée, c'est la convolution transposée.

## 21.9 · Un exemple de convnet ⏩

Le petit réseau classique pour les chiffres de **MNIST**, l'exemple `mnist_cnn.py` de Keras (F. Chollet) :

| Couche | Réglages | Forme de sortie (PyTorch) |
|---|---|---|
| entrée | une image en niveaux de gris | `(1, 28, 28)` |
| convolution + ReLU | 32 filtres 3 × 3, sans padding | `(32, 26, 26)` |
| convolution + ReLU | 64 filtres 3 × 3, sans padding | `(64, 24, 24)` |
| max pooling | 2 × 2 | `(64, 12, 12)` |
| dropout | $p = 0{,}25$ | `(64, 12, 12)` |
| aplatissement | | `(9216,)` |
| dense + ReLU | 128 neurones | `(128,)` |
| dropout | $p = 0{,}5$ | `(128,)` |
| dense | 10 neurones, puis softmax | `(10,)` |

Deux couches de convolution font l'essentiel du travail ; la fin du réseau, aplatissement et couches denses, est celle de presque tous les classifieurs de l'époque. Entraîné 12 epochs, il dépasse 99 % d'accuracy sur MNIST. 📦 21.22 te le fera écrire en PyTorch et l'entraîner sur Fashion-MNIST, plus difficile ; ✏️ 21.4 compter ses paramètres, et tu verras où ils se trouvent.

> ⚠️ **Piège classique — le dropout, à chaque passe avant** — Le dropout ne coupe pas des neurones « à chaque epoch » : comme au ch. 20, le masque change à **chaque passe avant**. Et après le pooling, il ne coupe pas des neurones de la convolution : il met à zéro des **valeurs** du tenseur `(64, 12, 12)`, une à une.

> 🕰️ **Mise à jour (2026) — de `mnist_cnn.py` à PyTorch** — **En 2018 :** le script Keras 2 (`Conv2D`, `MaxPooling2D`, `Flatten`, l'optimiseur Adadelta). · **Aujourd'hui :** Keras 3 garde un exemple voisin, et le même réseau s'écrit en PyTorch avec `nn.Conv2d(1, 32, 3)`, `nn.Conv2d(32, 64, 3)`, `nn.MaxPool2d(2)`, `nn.Dropout(0.25)`, `nn.Flatten()`, `nn.Linear(9216, 128)`, `nn.Dropout(0.5)` et `nn.Linear(128, 10)`, la softmax étant dans la loss. · **Faut-il quand même l'apprendre ?** Oui : c'est le « Hello world » des CNN. · *Source :* [exemple PyTorch `examples/mnist`](https://github.com/pytorch/examples/blob/main/mnist/main.py)

### 21.9.1 · VGG16 ⏩

**VGG16** (K. Simonyan et A. Zisserman, 2014), déjà rencontré au ch. 20, a été présenté au concours ILSVRC 2014 (ImageNet : 1,2 million d'images d'entraînement, 1 000 catégories). Son architecture, très régulière, se lit d'un coup d'œil : des blocs de **deux ou trois convolutions 3 × 3** (padding de 1, la taille est gardée), chacun suivi d'un **max pooling 2 × 2** de stride 2 ; 64 filtres par convolution dans le premier bloc, puis 128, 256, 512 et 512. L'entrée fait 224 × 224 × 3 ; après cinq poolings, il reste un tenseur 7 × 7 × 512, aplati puis envoyé dans deux couches denses de 4 096 neurones (chacune suivie d'un dropout de 50 %), et une couche de 1 000 neurones suivie d'une softmax.

Pourquoi des filtres 3 × 3 seulement ? Parce que deux ou trois convolutions 3 × 3 empilées voient une région aussi grande qu'un seul filtre plus large, avec moins de poids et une ReLU de plus entre chaque couche (✏️ 21.5 te fait compter). Avant d'utiliser le réseau, une image doit subir le prétraitement de l'entraînement : redimensionnée à 224 × 224, normalisée par la moyenne et l'écart-type de chaque canal.

> 🕰️ **Mise à jour (2026) — après VGG16** — **En 2018 :** VGG16, avec ses poolings et ses deux couches denses de 4 096 neurones, comme exemple de grand réseau. · **Aujourd'hui :** les **connexions résiduelles** (ResNet, ch. 20), des **convolutions de stride 2** et un **pooling moyen global** suivi d'une seule couche dense (la tête de ResNet-18 a 513 000 paramètres, celle de VGG16 123 millions) ; puis ConvNeXt et les **Vision Transformers** (bonus B3). On les télécharge **pré-entraînés** : `torchvision.models.resnet18(weights="DEFAULT")` (bonus B1). · **Faut-il quand même l'apprendre ?** Oui : ses blocs conv-conv-pool sont la base de tout ce qui a suivi. · *Source :* [documentation de `torchvision.models`](https://docs.pytorch.org/vision/0.26/models.html)

### 21.9.2 · Regarder les filtres (1) : ce qui les excite le plus

Un noyau 3 × 3 d'une couche profonde ne se lit pas à l'œil. On le regarde **indirectement** : on cherche l'image qui fait **le plus réagir** un filtre donné. La méthode part d'une image de bruit et l'améliore pas à pas par **montée de gradient** : on calcule le gradient de la sortie du filtre **par rapport aux pixels de l'image**, et l'on modifie les pixels dans le sens qui l'augmente, sans toucher aux poids du réseau. Sur VGG16, les filtres du premier bloc cherchent des rayures et des bords ; ceux du troisième, des textures ; ceux du quatrième et du cinquième, des motifs de plus en plus organiques, comme on l'attend d'une hiérarchie.

> 🧮 **Rappel maths — le gradient par rapport à l'entrée** — Jusqu'ici, on dérivait la loss par rapport aux **poids**. Rien n'empêche de dériver une quantité du réseau (la sortie d'un filtre, le score d'une classe, la loss) par rapport à l'**entrée** $\mathbf{x}$ : $\nabla_{\mathbf{x}} a$ est une image de même forme que $\mathbf{x}$, qui dit, pixel par pixel, dans quel sens changer l'image pour augmenter $a$. La **montée de gradient** fait $\mathbf{x} \leftarrow \mathbf{x} + \eta\,\nabla_{\mathbf{x}} a$ (ch. 5). En PyTorch : une image avec `requires_grad=True`, un optimiseur qui ne contient qu'elle, les poids gelés (`requires_grad_(False)`) et `model.eval()`.

Sans précaution, l'image obtenue est souvent un bruit de haute fréquence : le gradient trouve des motifs que le réseau aime mais que l'œil ne voit pas (c'est déjà l'idée des exemples adversariaux, §21.10). On **régularise** donc l'image : on la floute un peu, on la décale au hasard à chaque pas (*jitter*), on pénalise ses grandes valeurs. 📦 21.28 te fera appliquer la méthode à ton propre CNN Fashion-MNIST.

### 21.9.3 · Regarder les filtres (2) : les cartes d'activation ⏩

L'autre façon de regarder un filtre : passer **une** image réelle dans le réseau, et afficher la carte que produit ce filtre. Dans le premier bloc, chaque carte ressemble encore à la photo, filtrée selon un bord ou une couleur ; plus loin, les cartes rapetissent à chaque pooling et deviennent des taches abstraites, et certaines restent vides parce que le motif de leur filtre manque dans l'image. En PyTorch, on récupère ces cartes avec un *hook* (ch. 20) ; 📦 21.27 le fera sur un ResNet-18 pré-entraîné.

> 🕰️ **Mise à jour (2026) — voir ce que regarde un CNN** — **En 2018 :** la maximisation d'activation et les cartes de filtres. · **Aujourd'hui :** elles servent toujours à comprendre et déboguer ; pour **expliquer une décision**, on utilise plutôt des cartes d'attribution, comme **Grad-CAM** (R. Selvaraju et coll., 2017), qui pondère les cartes d'une couche profonde par le gradient du score de la classe. Une carte convaincante n'est pas une preuve que le modèle raisonne comme nous. · **Faut-il quand même l'apprendre ?** Oui : regarder les filtres et les cartes est le premier réflexe face à un CNN qui se trompe (Grad-CAM : bonus B6). · *Source :* [Selvaraju et coll., « Grad-CAM »](https://arxiv.org/abs/1610.02391)

## 21.10 · Les adversaires ⏩

On peut fabriquer, à partir d'une photo correctement classée, une image qui paraît **identique** à nos yeux et que le réseau classe complètement de travers. On l'appelle un **exemple adversarial** (*adversarial example*) ; la différence avec l'image d'origine est une **perturbation adversariale**, qui ressemble à du bruit, avec des valeurs minuscules (de l'ordre de ±2 sur des pixels de 0 à 255). Une perturbation qui marche pour la plupart des images données à un classifieur (voire à plusieurs) est dite **universelle**. Un tigre qui n'est plus reconnu comme un animal, une perceuse devenue une seringue : les exemples publiés sont spectaculaires. Les algorithmes qui fabriquent ces images s'appellent des **attaques** : elles cherchent n'importe quelle erreur (attaque **non ciblée**) ou une classe choisie (attaque **ciblée**). Elles touchent une très large classe de modèles appris (réseaux, mais aussi modèles linéaires), et une perturbation calculée pour un réseau en trompe souvent d'autres (**transférabilité**).

### 21.10.1 · L'attaque FGSM

La plus simple des attaques tient en une ligne (I. Goodfellow, J. Shlens et C. Szegedy, 2015). Son ressort se voit sur un modèle linéaire.

> ✋ **Arrête-toi — un pas aligné** — Un score linéaire $\mathbf{w} \cdot \mathbf{x}$ sur 1 000 pixels, avec $\lvert w_j \rvert = 0{,}02$ pour chacun. On déplace chaque pixel de $\varepsilon = 0{,}05$ dans le sens du signe de son poids. De combien change le score ?
> Écris ta réponse avant de lire la suite.
>
> <details><summary>Réponse</summary>
>
> De $0{,}05 \times 1\,000 \times 0{,}02 = 1$ : chaque pixel bouge à peine, mais les 1 000 petits effets s'additionnent tous dans le même sens.
>
> </details>

Pour une image $\mathbf{x}$ de label $y$ et la loss $L(\mathbf{x}, y)$ du réseau, on calcule le gradient de la loss **par rapport à l'image**, et l'on fait un seul pas dans le sens qui l'**augmente**, de la même taille pour chaque pixel :

$$\mathbf{x}_{adv} = \mathbf{x} + \varepsilon\,\operatorname{sign}\!\big(\nabla_{\mathbf{x}} L(\mathbf{x}, y)\big),$$

où $\operatorname{sign}$ vaut $+1$, $0$ ou $-1$ (0B), puis l'on ramène les pixels dans leur plage (`clamp` entre 0 et 1). C'est la **Fast Gradient Sign Method** (FGSM). Chaque pixel bouge d'au plus $\varepsilon$, un ou deux pour cent de la plage : à peine visible. L'explication des auteurs : en grande dimension, même un modèle **linéaire** est vulnérable, la perturbation $\varepsilon\,\operatorname{sign}(\mathbf{w})$ changeant le score de $\varepsilon\sum_j \lvert w_j \rvert$, qui grandit avec le nombre de pixels ; un réseau de ReLU est en grande partie linéaire par morceaux. 📦 21.29 te fera attaquer ton CNN Fashion-MNIST et mesurer son accuracy en fonction de $\varepsilon$.

![Trois images d'un pantalon de Fashion-MNIST : l'image, la perturbation ε · sign(∇ₓL) agrandie vingt fois (des blocs rouges et bleus) et l'image perturbée, presque identique à l'œil ; sous la première, les dix probabilités d'un petit CNN donnent « Trouser » à 0,9 ; sous la troisième, « T-shirt/top » à 0,61](figures/fgsm_trois.png)

*À regarder : l'image de droite ressemble à celle de gauche, et pourtant la barre orange a changé de classe ; la perturbation n'est pas un bruit quelconque, elle suit le gradient.*

> 🕰️ **Mise à jour (2026) — attaques et défenses** — **En 2018 :** les perturbations adversariales, une curiosité de recherche. · **Aujourd'hui :** un sujet de **sécurité** reconnu. L'attaque de référence est **PGD** (A. Madry et coll., 2018), un FGSM répété à petits pas ; la défense la plus solide reste l'**entraînement adversarial**, qui coûte cher et fait un peu baisser l'accuracy sur les images propres. Des attaques marchent dans le monde physique (autocollants sur un panneau stop). · **Faut-il quand même l'apprendre ?** Oui : un modèle de vision déployé doit être évalué face à ces attaques, et la question revient en entretien (💼 21.E4). · *Source :* [Madry et coll.](https://arxiv.org/abs/1706.06083), [RobustBench](https://robustbench.github.io/)

> 💼 **En entreprise** — Un modèle de vision n'est pas évalué seulement sur un jeu de test propre : on mesure aussi sa robustesse aux perturbations naturelles (flou, bruit, compression, luminosité) et, s'il a un adversaire possible, aux attaques. On documente ces limites dans sa fiche (*model card*, ch. 20), et l'on évite de le déployer seul là où une erreur provoquée a des conséquences graves.

## Les pièges classiques ⚠️ (récapitulatif)

<details>
<summary>Le tableau des douze pièges (≈ 3 min)</summary>

| Piège | Exemple | Ce qu'il faut faire |
|---|---|---|
| Comparer à une convolution de traitement du signal | `scipy.signal.convolve2d` ne redonne pas la sortie de `nn.Conv2d` | utiliser `correlate2d`, ou retourner le noyau |
| Oublier la partie entière des tailles | une image de 7 avec un noyau 2 et un stride 2 donne 3, pas 3,5 ni 4 | appliquer $\lfloor (H + 2p - d(k-1) - 1)/s \rfloor + 1$ ; la dernière rangée peut être perdue |
| Croire qu'un padding garde toujours la taille | `nn.Conv2d(3, 16, 5, padding=1)` réduit 32 à 30 | $p = (k - 1)/2$ pour un noyau impair, ou `padding="same"` (stride 1) |
| Un filtre qui n'a pas la profondeur de l'entrée | `nn.Conv2d(3, 16, 3)` appliqué à des images en niveaux de gris : `RuntimeError` | `C_in` = nombre de canaux de l'entrée ; vérifier la forme `(N, C, H, W)` |
| Les canaux au mauvais endroit | des images `(N, H, W, C)` de Keras ou de PIL données à `nn.Conv2d` | `x.permute(0, 3, 1, 2)`, jamais `reshape` |
| La taille de l'aplatissement calculée à la main, fausse | `nn.Linear(64 * 13 * 13, 128)` après une pile qui produit 12 × 12 | calculer les formes couche par couche, ou `nn.LazyLinear` |
| Confondre convolution 1D et 1 × 1 | une convolution 1 × 1 pour « regarder une séquence » | 1D : un axe de glissement ; 1 × 1 : un pixel, tous ses canaux |
| Appeler « dilatée » l'insertion de zéros | lire `dilation=2` comme un agrandissement de l'image | `dilation` espace les poids du noyau ; agrandir, c'est `ConvTranspose2d` |
| Une convolution transposée qui fait un damier | des motifs réguliers dans une image générée | $k$ multiple de $s$, ou `nn.Upsample` puis une convolution |
| Des visualisations de filtres sans régularisation | un bruit de haute fréquence en sortie de la montée de gradient | flou, *jitter*, pénalité sur les pixels ; quelques centaines de pas |
| Une attaque qui sort de la plage des pixels | `x + eps * grad.sign()` avec des valeurs hors de $[0, 1]$ | `clamp(0, 1)` après chaque pas ; travailler sur les pixels avant la normalisation |
| Évaluer un modèle uniquement sur des images propres | 99 % d'accuracy, et une perturbation invisible le fait tomber | mesurer aussi la robustesse (perturbations naturelles, FGSM, PGD) |

</details>

## Liens avec les autres chapitres 🔗

- **0A et 0B** : l'indexation et le `reshape` de NumPy (im2col), le produit scalaire (ce que calcule un filtre), la partie entière (tailles de sortie), la fonction signe (FGSM).
- **Ch. 5** : la montée de gradient, pour visualiser les filtres et fabriquer des adversaires ; **ch. 12** : la PCA, voisine de la convolution 1 × 1.
- **Ch. 16 à 18** : la couche dense (une convolution 1 × 1 en est une, pixel par pixel), le comptage des paramètres, l'initialisation de He, la rétropropagation d'un poids partagé.
- **Ch. 20** : PyTorch, le pooling, VGG16, les connexions résiduelles ; **ch. 22** : les convolutions 1D sur des séries ; **ch. 23 et 24** : les CNN en PyTorch, l'augmentation de données ; **ch. 25** : la convolution transposée dans les autoencodeurs ; **ch. 28** : les filtres d'un CNN au service de l'art.
- **Bonus B1** (modèles pré-entraînés), **B3** (Vision Transformers), **B6** (Grad-CAM, équité des systèmes de vision).

## Guide de lecture et de travail

**Lecture.** Toute la fiche est lue par tous les parcours ; les sections marquées ⏩ sont celles qu'exercent les exercices du **parcours rapide**. Réponds à chaque ✋ avant de déplier sa réponse, regarde chaque animation avant la formule qui suit, et refais les mini-exemples sur papier.

**Travail.** La formule des tailles et celle du nombre de paramètres reviennent dans presque tous les exercices : fais ✏️ 21.3 et 21.4 avant le notebook. Les exercices ✏️ 21.2 et 21.6 sont la meilleure préparation à `conv2d` et `conv_transpose2d` : tes tests compareront tes fonctions à PyTorch, case par case. Dans le notebook, les tests de chaque 🔨 ont deux niveaux : le **cœur** décide si tu passes à la suite, la **robustesse** (refus, copies, cas limites) est facultative. Les questions marquées « dans tes notes » se notent dans ta copie `06_mes_reponses.md`.

## Pour aller plus loin

<details>
<summary>📚 Pour aller plus loin — lectures (≈ 1 min)</summary>

- Les notes du cours [CS231n de Stanford sur les réseaux convolutifs](https://cs231n.github.io/convolutional-networks/) : tailles, paramètres, im2col, architectures, en une page dense et claire (en anglais).
- V. Dumoulin et F. Visin, [« A guide to convolution arithmetic for deep learning »](https://arxiv.org/abs/1603.07285) (2016) : toutes les tailles de sortie, la dilatation et la convolution transposée, en dessins.
- A. Zhang, Z. Lipton, M. Li et A. Smola, [*Dive into Deep Learning*](https://d2l.ai/), chapitres 7 (réseaux convolutifs) et 8 (architectures modernes, de LeNet à ResNet) : du code PyTorch et les maths, gratuit en ligne.
- C. Olah, A. Mordvintsev et L. Schubert, [« Feature Visualization »](https://distill.pub/2017/feature-visualization/) (Distill, 2017) : ce que voient vraiment les filtres d'un CNN, et comment obtenir de belles images.
- I. Goodfellow, J. Shlens et C. Szegedy, [« Explaining and Harnessing Adversarial Examples »](https://arxiv.org/abs/1412.6572) (2015) : l'article de FGSM, court et lisible.

</details>

<details>
<summary>📚 Pour aller plus loin — biologie, détails des mises à jour (≈ 3 min)</summary>

**Le « neurone grand-mère ».** L'idée de faire glisser un filtre s'inspire de la biologie : chez le crapaud, des cellules de la vision réagiraient d'elles-mêmes à des formes qui ressemblent à ses proies ; chez l'humain, une étude (R. Quian Quiroga et coll., 2005) a trouvé des neurones qui réagissent à une personne précise (le neurone « Jennifer Aniston »). Ce sont des cellules de **concept**, enregistrées chez quelques patients, qui répondaient à plusieurs images d'une même personne, et parfois à son nom écrit ; personne ne conclut qu'il existe une cellule par personne connue. Dans un CNN aussi, une information est le plus souvent **répartie** entre beaucoup de filtres ; un filtre qui semble réagir à un seul concept est l'exception.

**La corrélation croisée, en détail.** Les deux définitions coïncident pour un noyau symétrique ; ailleurs, comparer une sortie de `nn.Conv2d` à `scipy.signal.convolve2d` demande de retourner le noyau dans les deux directions. Source : [documentation de `scipy.signal.correlate2d`](https://docs.scipy.org/doc/scipy/reference/generated/scipy.signal.correlate2d.html).

**L'initialisation, en détail.** torchvision initialise ses ResNet par `kaiming_normal_(mode="fan_out")` ([code source de `torchvision.models.resnet`](https://github.com/pytorch/vision/blob/v0.26.0/torchvision/models/resnet.py)) ; le défaut de `nn.Conv2d` est dans le [code source de `torch.nn.modules.conv`](https://github.com/pytorch/pytorch/blob/v2.11.0/torch/nn/modules/conv.py).

**Après VGG16, en détail.** EfficientNet ; ConvNeXt (Z. Liu et coll., 2022), un CNN modernisé qui rivalise avec les Transformers ; les Vision Transformers (A. Dosovitskiy et coll., 2021) découpent l'image en patchs de 16 × 16 pixels traités comme des tokens. Les CNN restent le choix courant sur de petits datasets et sur des appareils modestes, et on ne les entraîne presque jamais de zéro. Sources : [He et coll., « Deep Residual Learning »](https://arxiv.org/abs/1512.03385), [Liu et coll., « A ConvNet for the 2020s »](https://arxiv.org/abs/2201.03545), [Dosovitskiy et coll., « An Image is Worth 16x16 Words »](https://arxiv.org/abs/2010.11929).

**Voir ce que regarde un CNN, en détail.** Les meilleures visualisations de filtres combinent montée de gradient et régularisations soignées (C. Olah et coll., 2017) ; la maximisation d'activation à partir du bruit vient de D. Erhan et coll. (2009), et K. Simonyan, A. Vedaldi et A. Zisserman (2014) l'ont appliquée aux classes d'un CNN, alors que le *deconvnet* de M. Zeiler et R. Fergus (2014) projette l'activation d'un filtre, pour une image **réelle**, vers les pixels qui l'ont causée. Sources : [Olah et coll., Distill](https://distill.pub/2017/feature-visualization/), [Zeiler et Fergus](https://arxiv.org/abs/1311.2901).

**Attaques et défenses, en détail.** Un « patch » imprimé (T. Brown et coll., 2017) ou des autocollants (K. Eykholt et coll., 2018) suffisent dans le monde physique ; Foolbox 3, torchattacks et Adversarial Robustness Toolbox implémentent les attaques ; le classement RobustBench compare les défenses. Sources : [Goodfellow et coll.](https://arxiv.org/abs/1412.6572), [Moosavi-Dezfooli et coll., « Universal adversarial perturbations »](https://arxiv.org/abs/1610.08401).

**Le format mémoire « channels last ».** `x.to(memory_format=torch.channels_last)` accélère les convolutions sur certains GPU sans changer la forme logique du tenseur ; Keras et JAX gardent souvent les canaux en dernier. Source : [tutoriel « Channels Last Memory Format »](https://docs.pytorch.org/tutorials/intermediate/memory_format_tutorial.html).

</details>

<details>
<summary>📖 Si tu lis Glassner — chapitre 21 (vol. 2, p. 927-1022)</summary>

**Correspondance.** Les sections 21.1 à 21.10 de la fiche portent les numéros du livre, qui les présente sans formule et avec beaucoup de figures ; la table des matières et le texte du livre numérotent par erreur « 24.4.2 » à « 24.9.1 » les sections 21.4.2 à 21.9.1, que la fiche renumérote. Les sections 21.7.2 (la rétropropagation d'une convolution) et 21.10.1 (l'attaque FGSM), les formules, le tableau « ce que tu écris, ce que PyTorch fait » et le récapitulatif des pièges n'existent que dans la fiche. Repères : le neurone détecteur de couleur et la « carotte » (p. 933-940, figures 21.2 à 21.6 : un détecteur de jaune), la convolution et les filtres (p. 944-953, figure 21.14 : les rayures verticales que 🎨 21.17 reproduit), l'œil de mouche (p. 953-955, figure 21.17), le détecteur de visage hiérarchique (p. 955-963, figures 21.18 à 21.23, que 🎨 21.21 reconstruit), padding et stride (p. 963-971), les canaux (p. 971-979, figures 21.35 à 21.38), 1D et 1 × 1 (p. 979-982), la couche et l'initialisation (p. 983-985), la convolution transposée (p. 985-991, figures 21.43 à 21.47), le convnet MNIST et VGG16 (p. 991-1001, figures 21.48, 21.49 et 21.56), regarder les filtres (p. 1001-1012), les adversaires (p. 1012-1017, calculés avec Foolbox).

**Le livre, corrigé.** Les encadrés de la fiche d'origine, résumés ; le texte complet est dans `annexes/errata_livre.md#ch21`.

> ⚠️ **Le livre, corrigé — des features par pixel** — p. 931 : « trois features par exemple » ; c'est trois valeurs **par pixel**, $3HW$ features pour une image aplatie (§21.2).

> ⚠️ **Le livre, corrigé — un champ récepteur sous-estimé** — p. 963 : « une région de 9 × 9 » pour un filtre du niveau 2 du détecteur de visage, et « un 3 × 3 sur l'image de 300 vaut un 6 × 6 sur celle de 600 » au §21.4.2 : le débord des filtres du dessous est oublié (piège du §21.3.3, ✏️ 21.5).

> ⚠️ **Le livre, corrigé — 6 ou 7 canaux** — §21.4.1 et figure 21.37 : le texte, la légende et la page suivante ne donnent pas la même profondeur ; seule la règle compte (§21.4.1).

> ⚠️ **Le livre, corrigé — une hiérarchie qui ne tombe pas juste** — figure 21.38 : la profondeur des filtres du second étage ne respecte pas la règle, et un padding de 2 avec un stride de 3 donne 101, pas 100 (✏️ 21.3).

> ⚠️ **Le livre, corrigé — Glorot regarde aussi la sortie** — p. 985 : Glorot équilibre fan-in **et** fan-out (§21.7.1).

> ⚠️ **Le livre, corrigé — la « convolution dilatée »** — p. 988 : le livre donne ce nom à l'insertion de zéros dans l'entrée ; la dilatation espace les poids du noyau (piège du §21.8).

> ⚠️ **Le livre, corrigé — le dropout du convnet MNIST** — p. 993-994 : un masque « à chaque epoch », un second dropout d'un quart (il vaut 0,5 dans `mnist_cnn.py`), des « neurones » coupés après le pooling (piège du §21.9).

> ⚠️ **Le livre, corrigé — le classement de VGG16** — p. 996 : VGG a gagné la **localisation** et fini **deuxième** en classification, derrière GoogLeNet ; les 16 couches sont 13 convolutions et 3 couches denses.

> ⚠️ **Le livre, corrigé — quelle méthode cite-t-il ?** — §21.9.2 : la montée de gradient est attribuée à Zeiler et Fergus, dont le *deconvnet* fait autre chose (annexe « Pour aller plus loin »).

> ⚠️ **Le livre, corrigé — « n'importe quel classifieur »** — p. 1012 : l'attaque touche une très large classe de modèles, sans garantie pour tous ; et l'article sur les perturbations universelles date de 2016, pas de 2014.

**Ce que le livre fait autrement.** Il ne donne aucune formule (tailles, paramètres, champ récepteur), ne montre ni la rétropropagation d'une convolution, ni FGSM, ni ce qui a remplacé VGG16 ; il présente la convolution transposée par l'insertion de zéros seulement, sans la vue « tampon ».

**Coquilles et renvois.** Voir `annexes/errata_livre.md#ch21`.

</details>
