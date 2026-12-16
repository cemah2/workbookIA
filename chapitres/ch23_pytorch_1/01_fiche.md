# 23 · PyTorch en pratique 1 : du dataset au modèle sauvegardé — fiche de cours

> **Ce que tu sauras faire.** Mener un projet de deep learning de bout en bout, en PyTorch, sur Fashion-MNIST : regarder et préparer les données, construire et entraîner un modèle avec **ta propre fonction `fit()`**, lire ses courbes et ses erreurs, prédire, sauvegarder avec le prétraitement, surveiller l'entraînement. Tu connais chaque pièce (ch. 16 à 20) ; ici, tu les assembles.

| | |
|---|---|
| **Livre** | vol. 2, ch. 23 « Keras Part 1 », p. 1090-1208 (§23.1 à §23.10) ; annexe repliée en fin de fiche |
| **Temps total estimé** | ≈ 15,5 h : la fiche ≈ 1 h 10 (ses ✋ et ses animations compris), exercices ≈ 13,8 h, 18 flashcards ≈ 0,6 h ; lecture d'origine facultative (annexe en fin de fiche) ; parcours rapide ≈ 9,2 h |
| **Prérequis** | 0A (`pathlib`, `json`, `pickle`, `lambda`) · ch. 2 (moyenne, écart-type) · ch. 3 (accuracy, matrice de confusion) · ch. 6 (cross-entropy) · ch. 8 (train, validation, test ; stratification ; fuite) · ch. 9 (overfitting) · ch. 12 (normalisation apprise sur le train) · ch. 16 et 17 (couche dense, ReLU, softmax) · ch. 19 (Adam, SGD, plannings) · ch. 20 (tenseurs, autograd, `nn.Module`, `DataLoader`, `EarlyStopping` de `mylearn`) · ch. 21 et 22 (formes `(N, C, H, W)` et `(N, T, D)`) |
| **Fichiers du chapitre** | `02_exercices.md` (quiz, rappels, papier, réflexion, entretien) · `03_notebook.ipynb` · `04_indices.md` · `05_solutions.md` et `05_solutions.ipynb` · `06_mes_reponses.md` · `flashcards.csv` · l'annexe `annexes/keras_vers_pytorch.md` |
| **mylearn** | aucun nouveau module : c'est un chapitre de pratique ; le notebook réutilise ta `mylearn.metrics.confusion_matrix` (ch. 3) et ton `mylearn.nn.regularization.EarlyStopping` (ch. 20) |

## Feuille de route

**Objectif en une phrase :** écrire, une fois pour toutes, le pipeline complet d'un entraînement PyTorch, et le comprendre au point de le déboguer. **Temps :** ≈ 15,5 h ; parcours rapide ≈ 9,2 h.

1. ☐ **Notebook d'abord** : la mise en bouche, un MLP entraîné sous tes yeux en quelques secondes (2 minutes, rien à écrire).
2. ☐ **Lis** §23.1 à §23.4.1 (réponds à chaque ✋ avant de déplier) → quiz Q1 à Q5, Q7, Q8, rappel R1.
3. ☐ **Lis** §23.5 (regarde l'animation `reshape` contre `permute`) → quiz Q6, Q9 → papier ✏️ 23.1, 23.2 → **notebook** partie A.
4. ☐ **Lis** §23.6 à §23.8 (regarde l'animation de la boucle) → quiz Q10, rappels R2 et R3 → papier ✏️ 23.3, 23.4, 23.5, 🧮 23.8 a) et b) → **notebook** partie B.
5. ☐ **Lis** §23.9 à §23.11 → quiz Q11, Q12 → ✏️ 23.6, 23.7, fin de 🧮 23.8, 🗣️ 23.9, ⚖️ 23.10, 📄 23.11 → **notebook** parties C et D, puis la **partie 0** en fin de notebook.
6. ☐ **Entretien** 23.E1 à 23.E5 à voix haute, une minute chacune, puis les **flashcards** (10 min par jour jusqu'au checkpoint).

Si tu bloques : règle des 15 minutes, puis `04_indices.md`, un niveau à la fois. Les encadrés repliés sont facultatifs. Tout ce qui ne concerne que Keras (son ancienne syntaxe, sa configuration, ses fonctions disparues) est dans l'annexe `annexes/keras_vers_pytorch.md`.

<details>
<summary>Quel exercice pour quelle section (tableau de correspondance)</summary>

| Section | Quiz 🧠 et rappels 🔁 | Papier ✏️ 🧮 et réflexion | Notebook | Entretien 💼 |
|---|---|---|---|---|
| 23.1 et 23.2 Pourquoi, bibliothèques, débogage | Q1, Q2, Q3 | | 23.12 | E5 |
| 23.3 Modèle, tenseurs, formes d'images, devices | Q4, Q5, Q6, Q7, Q12, R1 | 23.2, 23.8, 23.11 | 23.12 | E1, E5 |
| 23.4 Lire la documentation, les « hello world » | Q8 | | 23.13, 23.30 | |
| 23.5 Préparer les données | Q5, Q6, Q9 | 23.1, 23.2, 23.4 | 23.12 à 23.15 | |
| 23.6 Construire le modèle | Q9, Q10, R3 | 23.3, 23.4 | 23.16, 23.30 | |
| 23.7 Entraîner | Q10, R2 | 23.5 | 23.18 | E1 |
| 23.8 Utiliser le modèle | Q10 | 23.5, 23.6 | 23.17, 23.19 à 23.22, 23.29 | E2, E4 |
| 23.9 Sauvegarder et charger | Q11 | 23.8, 23.9, 23.10, 23.11 | 23.17, 23.22 à 23.24, 23.28 | E3 |
| 23.10 Callbacks | | 23.6, 23.7, 23.11 | 23.25, 23.26, 23.27 | E3, E4 |
| 23.11 Reproductibilité | | | 23.23, 23.29 | |

</details>

## Objectifs d'apprentissage

À la fin du chapitre, tu sais :
- **préparer** des images pour PyTorch (`float32`, normalisation apprise sur le train, découpage stratifié, `DataLoader`), sans confondre `reshape` et `permute` ;
- **écrire** une fonction `fit()` réutilisable (modes entraînement et évaluation, validation, historique) ;
- **analyser** un entraînement : courbes, overfitting, matrice de confusion, exemples mal classés ;
- **sauvegarder et recharger** un modèle (`state_dict`, checkpoint complet, prétraitement) et **réutiliser** un modèle pré-entraîné ;
- **programmer** un meilleur checkpoint, un planning de learning rate et un early stopping ;
- **lire** la documentation de PyTorch pour trouver un argument, un défaut ou une forme.

> 🎯 **Où tu vas t'en servir**
> - **Mini-projet :** MP5.3 : ta `fit()` (📦 23.18), tes callbacks (23.25) et ta reprise exacte (23.23) deviennent le `train.py` de ton classifieur CIFAR-10 ; MP5.8 : la fiche modèle (🛠️ 23.28).
> - **Entretien :** « montre-moi comment tu entraînes un modèle », « deux fois plus lent que prévu ? » (💼 23.E1), « pourquoi `model.eval()` ? » (23.E2), « sauvegarder pour reprendre » (23.E3), « la loss de validation remonte » (23.E4), « Keras ou PyTorch ? » (23.E5).
> - **Métier :** la boucle d'entraînement est le code qu'un ingénieur ML écrit et débogue chaque semaine ; les bugs de production viennent surtout du prétraitement et du mode du modèle.
> - **Ce que tu sauras montrer :** ta propre `fit()` (historique, meilleur checkpoint, planning, early stopping), réutilisée jusqu'au projet final, et un entraînement repris au bit près.
> - **Si tu n'as que 20 minutes ce soir :** ✏️ 23.1, 🧠 23.Q10, les dix premières flashcards.

## L'essentiel en 10 lignes

1. Une bibliothèque de deep learning t'épargne des années de travail (GPU, stabilité numérique, optimiseurs) ; ce que tu as programmé dans `mylearn` sert à comprendre ce qu'elle fait, et à la déboguer.
2. Un projet passe toujours par les mêmes étapes : charger, **regarder**, préparer, construire, entraîner, évaluer, prédire, sauvegarder.
3. Les images vivent dans des tenseurs `(N, C, H, W)` en PyTorch ; remodeler (`reshape`, `view`) garde l'ordre des valeurs, permuter les axes (`permute`) le change.
4. Le prétraitement se fait **à un seul endroit**, se décide sur le train seul (moyenne, écart-type) et s'applique tel quel à la validation, au test et à toute nouvelle image.
5. La dernière couche d'un classifieur rend des **logits** ; `nn.CrossEntropyLoss` les attend avec des labels entiers : pas de softmax dans le modèle, pas de one-hot.
6. La loss et l'optimiseur sont deux objets ; l'entraînement est une boucle de quelques lignes, que tu écris une fois dans une fonction `fit()`.
7. `model.train()` et `model.eval()` changent le comportement du dropout et de la batchnorm ; `torch.inference_mode()` coupe le calcul des gradients : à l'inférence, on fait les deux.
8. L'historique (loss et accuracy de train et de validation par epoch) se lit comme au ch. 9 : quand la loss de validation remonte, le modèle commence à apprendre le train par cœur.
9. On sauvegarde un `state_dict` (les tenseurs), pas un objet Python ; un checkpoint de reprise contient aussi l'optimiseur, l'epoch et les générateurs aléatoires ; le prétraitement voyage avec le modèle.
10. Meilleur checkpoint, planning de learning rate et early stopping sont quelques lignes à la fin de chaque epoch de ta boucle.

![Le pipeline d'un entraînement en PyTorch : les images, le prétraitement, le Dataset et le DataLoader, puis la boucle (passe avant, loss, passe arrière, mise à jour) et la validation de fin d'epoch, qui alimente l'historique](figures/pipeline.png)

*À regarder : la carte du chapitre. La rangée du haut se fait une fois (§23.5), la boucle du bas tourne pour chaque mini-batch (§23.7), la colonne de droite à la fin de chaque epoch (§23.8 et §23.10).*

> 📐 **Conventions de la fiche** — celles de PyTorch : un mini-batch d'images a la forme $(N, C, H, W)$ ($N$ images, $C$ canaux, $H$ lignes, $W$ colonnes ; $N$ est la lettre de la documentation de PyTorch). Les positions se comptent à partir de 0, les epochs à partir de 1 dans la prose, mais à partir de 0 pour `LambdaLR` (la fiche le précise).

## 23.1 · Pourquoi ce chapitre ?

Tu as écrit une couche dense, la rétropropagation, Adam, le dropout, une convolution et un LSTM. Il manque l'assemblage : des données brutes, un modèle qui s'entraîne des minutes durant, et les questions qui vont avec (apprend-il ? quand s'arrêter ? comment le retrouver demain ?). Ce chapitre construit ce pipeline : **charger → regarder → préparer → construire → entraîner → évaluer → prédire → sauvegarder → surveiller**.

C'est aussi l'exercice technique le plus fréquent en entretien : « montre-moi comment tu entraînes un modèle ». On attend un code court et juste : le bon mode du modèle, une validation honnête, un prétraitement appris sur le train, une sauvegarde qui permet de reprendre. À la fin de 📦 23.18, tu auras **ta propre `fit()`**, celle que le ch. 24 réutilise, que le mini-projet MP5 transforme en module, et que tu retrouveras jusqu'au projet final.

> 💼 **En entreprise** — Un modèle qui « marche dans le notebook » n'est qu'un début : on demande de le réentraîner à l'identique, de reprendre un entraînement coupé par une panne, de livrer les poids avec leur prétraitement, et d'expliquer ses erreurs. Ce sont les §23.9 à §23.11 de cette fiche, et le cœur du travail quotidien d'un ingénieur ML.

### 23.1.3 · Les avertissements de Python ⏩

Une bibliothèque évolue : un argument change de nom, un comportement par défaut change. Avant de casser le code des utilisateurs, elle prévient par un **avertissement** (*warning*) : `DeprecationWarning` ou `FutureWarning` annoncent qu'une API va changer ou disparaître ; `UserWarning` signale un usage douteux. Le programme continue. Une **erreur** (une exception non rattrapée, comme `RuntimeError` ou `ValueError`), elle, arrête la cellule.

Un avertissement qui vient de **ton** appel dit souvent quelque chose d'utile : PyTorch prévient quand on appelle `scheduler.step()` avant `optimizer.step()`, ou quand `nn.MSELoss` reçoit une cible d'une autre forme que la prédiction (le calcul serait diffusé en silence, et faux). Lis-le avant de le faire taire, et ne fais jamais taire tous les avertissements d'un coup (`warnings.filterwarnings("ignore")`).

## 23.2 · Bibliothèques et débogage

Pourquoi une bibliothèque, alors qu'écrire son propre code fait mieux comprendre ? Pour la même raison qu'on programme en Python plutôt qu'en code machine : pour penser à son problème, pas aux registres du processeur. Une bibliothèque de deep learning laisse penser en couches, en losses et en optimiseurs, et règle pour toi la stabilité numérique, les GPU, le parallélisme.

C'est le chemin du workbook : chaque fonction de `mylearn` a été comparée à PyTorch ou à scikit-learn, qui servaient d'oracle. Tu sais donc ce que fait chaque appel de ce chapitre ; la bibliothèque apporte la vitesse et la robustesse, ta librairie t'a donné la compréhension qui permet de lire ses messages d'erreur. Une bibliothèque ne dispense jamais de comprendre ce que fait le modèle.

### 23.2.1 · Versions et style de programmation ⏩

Le workbook fige ses versions sur celles de Colab (BIBLE §21) : Python 3.13, PyTorch 2.11, torchvision 0.26. Un notebook qui doit donner les mêmes résultats dans un an note ses versions (`torch.__version__`), fixe ses graines (§23.11) et garde un `requirements.txt` aux versions exactes. Son code, explicite et construit par petits morceaux, est d'abord fait pour être relu.

### 23.2.2 · Programmer et déboguer en Python

Développe **une ligne à la fois**, en vérifiant chaque résultat, puis rassemble le code dans une fonction. Quand une bibliothèque plante au fond d'une fonction inconnue, procède en trois temps : **réduire** l'appel fautif jusqu'à ce que l'erreur disparaisse, **isoler** la partie qui la provoque, puis **reconstruire** pas à pas à partir d'un exemple qui marche. Une erreur levée au fond d'une bibliothèque vient presque toujours de ce qu'on lui a donné.

En PyTorch, la plupart des erreurs de débutant sont des erreurs de **forme**, de **type** ou de **device**, et le message les nomme :

```text
RuntimeError: mat1 and mat2 shapes cannot be multiplied (64x784 and 512x10)
```

se lit ainsi : la couche reçoit un mini-batch de 64 lignes de 784 valeurs, mais sa matrice de poids attend 512 valeurs par ligne : la couche précédente n'a pas la sortie que tu crois. Premier réflexe : afficher les formes (`print(x.shape)`) juste avant la ligne qui plante. `breakpoint()` arrête l'exécution et ouvre le débogueur `pdb` à l'endroit choisi ; VS Code et Jupyter ont aussi un débogueur graphique.

## 23.3 · Vue d'ensemble

Un réseau s'écrit en empilant des couches. Comme une grammaire laisse écrire des phrases correctes qui ne veulent rien dire, on peut empiler des couches compatibles qui n'apprendront rien d'utile : `nn.Sequential` vérifie que les formes s'enchaînent quand les données passent, jamais que le modèle a du sens.

### 23.3.1 · Qu'est-ce qu'un « modèle » ?

Le mot a trois sens :
- l'**architecture** : le plan des couches, sans poids appris ;
- l'architecture **avec ses poids** appris, prête à prédire ;
- l'**API**, l'ensemble des appels qui servent à construire et à entraîner.

En PyTorch, un `nn.Module` (comme `nn.Sequential`) porte l'architecture **et** ses poids (tirés au hasard à la construction, appris ensuite). Son `state_dict()` ne contient que les **tenseurs** (poids et buffers), rangés par nom, sans l'architecture : pour s'en servir, il faut reconstruire le même module, puis y charger les tenseurs (§23.9). Et `torch.nn`, `torch.optim`, `torch.utils.data` forment l'API.

### 23.3.2 · Tenseurs et tableaux ⏩

Un **tenseur** est un tableau de nombres décrit par son nombre d'axes (`ndim` : 1 pour un vecteur, 2 pour une matrice, 4 pour un mini-batch d'images) et la taille de chaque axe (`shape`). NumPy les appelle des *arrays*, PyTorch des `torch.Tensor`. `torch.from_numpy(a)` **partage** la mémoire du tableau (modifier l'un modifie l'autre), `torch.tensor(a)` la **copie**, et `t.numpy()` fait le chemin inverse (pour un tenseur sur le CPU, sans gradient).

Le type des réels par défaut est `float64` en NumPy et **`float32`** en PyTorch : `torch.tensor([0.5])` est en `float32`, mais `torch.from_numpy(np.array([0.5]))` garde le `float64` de NumPy. Les couches ont des poids en `float32` et attendent des entrées du même type : une conversion explicite (`.float()`, `.astype(np.float32)`) fait partie du prétraitement.

### 23.3.3 · Installer et configurer la bibliothèque ⏩

PyTorch n'a ni « moteur » à choisir ni fichier de configuration : il calcule lui-même, sur le CPU ou un accélérateur (§23.3.5), en `float32` par défaut, et chaque constante numérique (le `eps` d'Adam ou de la batchnorm) est un argument de la fonction qui en a besoin. Ce que réglait autrefois le fichier `keras.json` de Keras 2 est détaillé dans l'annexe `annexes/keras_vers_pytorch.md`.

> 🕰️ **Mise à jour (2026) — Keras aujourd'hui** — **En 2018 :** Keras 2, au-dessus de Theano, TensorFlow 1.x ou CNTK. · **Aujourd'hui :** Theano et CNTK ne sont plus développés ; Keras 3 (2023) est **multi-backend** : le même code tourne sur JAX, TensorFlow ou PyTorch ; le code Keras 2 ne tourne pas tel quel (l'annexe). · **Faut-il quand même l'apprendre ?** La syntaxe de Keras 2, non ; sa démarche, oui. Le workbook utilise PyTorch, majoritaire dans la recherche, dont la boucle écrite à la main montre chaque étape. · *Source :* [migration vers Keras 3](https://keras.io/guides/migrating_to_keras_3/).

### 23.3.4 · La forme des tenseurs d'images

Une image en couleur a trois **canaux** (rouge, vert, bleu), chacun une grille de pixels. On peut ranger les canaux devant, `(C, H, W)` : c'est l'ordre **`channels_first`** ; ou derrière, `(H, W, C)` : c'est **`channels_last`**. Avec l'axe des exemples en tête, on parle de **NCHW** et de **NHWC**.

| Convention | Forme d'un mini-batch | Qui l'utilise |
|---|---|---|
| `channels_first`, NCHW | $(N, C, H, W)$ | PyTorch (`nn.Conv2d`, `nn.BatchNorm2d`) |
| `channels_last`, NHWC | $(N, H, W, C)$ | Keras et TensorFlow par défaut, la plupart des fichiers d'images, `plt.imshow` |

![Deux rangements des mêmes pixels en mémoire : NCHW, où chaque canal est un bloc continu, et NHWC, où les trois couleurs d'un pixel se suivent](figures/canaux_nchw_nhwc.png)

*À regarder : les deux bandes de 12 cases, la mémoire. En NCHW, tout le rouge vient d'abord ; en NHWC, les trois couleurs d'un même pixel se suivent.*

Une image chargée par Pillow ou NumPy arrive en général en $(H, W, C)$ ; pour PyTorch, on **permute** les axes : `x.permute(2, 0, 1)` pour une image, `x.permute(0, 3, 1, 2)` pour un mini-batch. Une image en niveaux de gris comme celles de Fashion-MNIST n'a qu'un canal : `(28, 28)` devient `(1, 28, 28)` par `unsqueeze(0)`.

Le danger est la confusion silencieuse : quand les tailles s'y prêtent, un bloc `(H, W, C)` lu comme `(C, H, W)` ne fait rien planter, et le modèle apprend sur des pixels mélangés. Afficher une image (`plt.imshow`) après chaque conversion est le meilleur contrôle (§23.5.1).

### 23.3.5 · GPU et autres accélérateurs ⏩

Les GPU font un très grand nombre de calculs identiques en parallèle ; or les passes avant et arrière d'un réseau sont surtout des produits de matrices, exactement ce qu'ils savent faire. En PyTorch, l'endroit où vivent un tenseur et ses calculs est son **device** :

```python
import torch

if torch.cuda.is_available():
    device = "cuda"                          # NVIDIA (or AMD with the ROCm build of PyTorch)
elif torch.backends.mps.is_available():
    device = "mps"                           # Apple GPU (M1 and later)
else:
    device = "cpu"
model = model.to(device)                     # moves the parameters
xb = xb.to(device)                           # every mini-batch too
```

Un modèle et ses données doivent être sur le même device, sinon PyTorch lève une erreur qui le dit. Dans ce workbook, `wb.setup()` choisit `cuda` s'il existe, sinon `cpu` (BIBLE §4). Sur Colab, `torch.cuda.is_available()` ne vaut `True` que si l'on a choisi un environnement d'exécution avec GPU.

> 🕰️ **Mise à jour (2026) — les accélérateurs** — **En 2018 :** CUDA pour les GPU NVIDIA, des TPU rares. · **Aujourd'hui :** CUDA reste dominant ; PyTorch sait aussi utiliser les GPU AMD (ROCm) et ceux d'Apple (`mps`, 2022) ; les TPU de Google, accessibles sur Colab, ne lui servent qu'à travers une bibliothèque dédiée, jamais avec `device="cuda"`. · **Faut-il quand même l'apprendre ?** Oui : choisir le device et y envoyer les données, deux lignes de tout code PyTorch. · *Source :* [`torch.backends.mps`](https://docs.pytorch.org/docs/2.11/notes/mps.html).

## 23.4 · Bien commencer ⏩

Une documentation de référence décrit chaque argument, rarement le choix à faire entre eux. Savoir la lire est une compétence de métier : on y cherche une **signature** (l'en-tête, avec les valeurs par défaut : `DataLoader(dataset, batch_size=1, shuffle=None, …)`), le paragraphe **Parameters**, la section **Shape** (les formes d'entrée et de sortie, avec les lettres $N$, $C$, $H$, $W$) et un **exemple** à recopier dans une cellule pour vérifier. Dans un notebook, `help(nn.Linear)` affiche la même page. L'exercice 🛠️ 23.30 te fait trouver trois réponses dans la documentation, sans deviner.

### 23.4.1 · Hello, world ⏩

En machine learning, le « hello world » est un petit dataset que tout le monde connaît :
- **Iris** : 150 fleurs de 3 espèces, 4 mesures par fleur (longueur et largeur du **sépale** et du **pétale**) ;
- **MNIST** : 70 000 chiffres manuscrits en niveaux de gris de 28 × 28 pixels, 60 000 pour l'entraînement et 10 000 pour le test, avec leur label de 0 à 9.

Ils sont connus, propres, petits, faciles à visualiser, avec des résultats publiés pour se comparer ; mais un score sur MNIST ne départage plus guère deux méthodes.

> 🕰️ **Mise à jour (2026) — Fashion-MNIST, le nouveau hello world** — **En 2018 :** MNIST et Iris. · **Aujourd'hui :** Fashion-MNIST (Zalando, 2017) remplace MNIST à l'identique (70 000 vêtements en gris de 28 × 28 pixels, 10 classes, découpage 60 000 / 10 000), parce que MNIST est trop facile, trop utilisé, et loin des tâches modernes de vision. · **Faut-il quand même l'apprendre ?** Oui : un petit dataset reste le meilleur terrain pour mettre au point un pipeline, et les erreurs d'un MLP y sont instructives. · *Source :* [Xiao et coll., 2017](https://arxiv.org/abs/1708.07747).

## 23.5 · Préparer les données

Les données « propres » d'un dataset célèbre ont coûté du travail à leurs auteurs (centrer, recadrer, vérifier les labels). Sur un dataset à toi, c'est à toi de le faire, et c'est souvent la plus grande part d'un projet.

### 23.5.1 · Remodeler ⏩

Un tenseur est rangé en mémoire comme une seule **liste de valeurs**, lue dans un ordre fixé : l'**ordre C**, ligne par ligne, où le **dernier** indice varie le plus vite. Sa **forme** dit seulement comment découper cette liste.

> ✋ **Arrête-toi — une position en mémoire** — `t = torch.arange(12)` contient 0, 1, …, 11. Que vaut `t.reshape(3, 2, 2)[2, 0, 1]` ?
> Écris ta réponse avant de lire la suite.
>
> <details><summary>Réponse</summary>
>
> **9.** Trois blocs de $2 \times 2 = 4$ valeurs : le bloc 2 commence à la position 8 ; dans ce bloc, la ligne 0 commence à 8 et la colonne 1 donne 9. C'est $2 \times 4 + 0 \times 2 + 1$.
>
> </details>

Pour une forme $(D_1, D_2, D_3)$, l'élément $(i, j, k)$ est donc à la position

$$\text{indice plat}(i, j, k) = i \cdot D_2 D_3 + j \cdot D_3 + k.$$

```python
import torch

t = torch.arange(12)          # 0, 1, ..., 11
a = t.reshape(2, 6)           # a[1, 2] is 1 * 6 + 2 = 8
b = t.reshape(3, 2, 2)        # b[2, 0, 1] is 2 * 4 + 0 * 2 + 1 = 9
t.reshape(7, 2)               # RuntimeError: shape '[7, 2]' is invalid for input of size 12
```

La seule règle : le **produit** des tailles ne change pas. Un `-1` laisse PyTorch calculer une taille : `t.reshape(4, -1)` a la forme `(4, 3)`.

![Les douze valeurs de torch.arange(12) restent immobiles en mémoire pendant qu'elles se regroupent en (2, 6) puis en (3, 2, 2) ; la transposée se lit en sautant dans la mémoire (0, 6, 1, 7…) ; une image 2 × 2 rangée (H, W, C) donne une image aux pixels mélangés par reshape(3, 2, 2) et la bonne image par permute(2, 0, 1)](figures/anim_reshape_permute.gif)

*Regarde la bande du bas, la mémoire : elle ne bouge jamais. `reshape` regroupe les cases dans le même ordre ; `.T` et `permute` font sauter le curseur de lecture, et seul `permute` rend la bonne image. — [version fixe](figures/anim_reshape_permute.png) · [pas à pas](figures/anim_reshape_permute_pas.png) · à ton rythme dans le notebook (cellule 🎞️)*

Remodeler ne déplace aucune donnée : c'est une **vue** (*view*), un nouveau tenseur qui partage la mémoire de l'ancien avec une autre forme. Mais ce n'est pas toujours possible :
- `view` rend toujours une vue, et lève une erreur si la forme demandée ne correspond pas au rangement en mémoire ;
- `reshape` rend une vue quand c'est possible, sinon une **copie** ;
- `permute` (et `.T`, `transpose`) change l'**ordre des axes** : c'est une vue, mais l'ordre de lecture n'est plus celui de la mémoire. Le tenseur est alors **non contigu** (`is_contiguous()` rend `False`), `view` refuse de l'aplatir, et `reshape` en fait une copie, dans le nouvel ordre ; `.contiguous()` fait cette copie explicitement.

Retiens la différence de fond : `reshape` regroupe autrement les valeurs **dans le même ordre**, `permute` change **l'ordre** des valeurs. Pour passer de NHWC à NCHW, `reshape` donne la bonne forme mais mélange les pixels ; seul `permute` donne la bonne image (✏️ 23.2).

### 23.5.2 · Charger les données ⏩

torchvision et ce workbook chargent Fashion-MNIST en une ligne :

```python
import wb

X_train, y_train = wb.datasets.load_fashion_mnist("train", seed=None)   # (60000, 28, 28) uint8, (60000,) int64
X_test, y_test = wb.datasets.load_fashion_mnist("test", seed=None)      # (10000, 28, 28), (10000,)
CLASSES = wb.datasets.FASHION_CLASSES                                    # 'T-shirt/top', 'Trouser', ...
```

Avec torchvision seul, `torchvision.datasets.FashionMNIST(root, train=True, download=True)` télécharge les fichiers dans `root` (une seule fois) et rend un `Dataset` d'images Pillow. On nomme `X` les features et `y` les labels (ch. 8) ; la forme `(60000,)` est celle d'un tableau à un seul axe.

### 23.5.3 · Regarder les données ⏩

Avant tout, on **regarde**. Deux familles de problèmes : de **contenu** (des valeurs fausses ou bizarres : une image coupée, bruitée, un label douteux) et de **structure** (des formes, des types ou des alignements inattendus : les labels correspondent-ils aux images ?). Ces contrôles prennent cinq minutes et évitent des heures de débogage :

```python
print(X_train.shape, X_train.dtype, X_train.min(), X_train.max())
print(np.bincount(y_train))                     # how many images per class?
fig, axes = plt.subplots(2, 8, figsize=(10, 3))
for ax, image, label in zip(axes.flat, X_train, y_train):
    ax.imshow(image, cmap="gray_r")
    ax.set_title(CLASSES[label], fontsize=7)
    ax.axis("off")
```

![Huit images de chacune des dix classes de Fashion-MNIST, tirées au hasard dans le train](figures/fashion_mnist_classes.png)

*À regarder : les rangées 0 (T-shirt), 2 (pull), 4 (manteau) et 6 (chemise), qui se ressemblent ; les pantalons et les sacs, eux, sont faciles.* Ce sont ces classes proches qui feront la plupart des erreurs du modèle (§23.8.1).

### 23.5.4 · Découper en train et en test ⏩

Fashion-MNIST arrive déjà découpé en train et en test. Sur un dataset qui ne l'est pas, `train_test_split` de scikit-learn s'en charge. Il faut **aussi** une validation, prise dans le train, pour choisir les réglages et l'epoch d'arrêt sans toucher au test (ch. 8). On la tire **stratifiée**, pour garder les proportions des classes, et avec une graine :

```python
from sklearn.model_selection import train_test_split

X_tr, X_val, y_tr, y_val = train_test_split(X_train, y_train, test_size=0.1, stratify=y_train,
                                            random_state=0)   # 54000 + 6000, the same 10 % of each class
```

### 23.5.5 · Corriger le type des données ⏩

Les pixels arrivent en entiers `uint8` (0 à 255). Les poids sont en `float32`, les entrées doivent l'être aussi : `X.astype(np.float32)` en NumPy, `x.float()` en PyTorch. Les labels, eux, restent des **entiers** : `int64` (`torch.long`), le type qu'attend `nn.CrossEntropyLoss` pour des indices de classe.

### 23.5.6 · Normaliser les données ⏩

La normalisation change les **valeurs**, pas la forme. Le minimum : diviser par 255, pour ramener les pixels dans $[0, 1]$. Une image nouvelle doit subir **exactement** la même transformation, et non une remise à l'échelle par ses propres minimum et maximum. La pratique courante va un pas plus loin : on **centre et réduit** avec la moyenne $\mu$ et l'écart-type $\sigma$ des pixels **du train**,

$$x' = \frac{x / 255 - \mu_{\text{train}}}{\sigma_{\text{train}}},$$

ce qui donne des entrées de moyenne 0 et d'écart-type 1 sur le train. Comme au ch. 12, $\mu$ et $\sigma$ s'apprennent sur le train seul ; la validation, le test et toute image future utilisent ces deux nombres-là, sans les recalculer. Pour des images, on prend une moyenne et un écart-type par canal (ici, un seul canal), pas un par pixel.

> ⚠️ **Piège classique — la normalisation n'est pas une régularisation** — Normaliser met toutes les entrées à la même échelle, ce qui rend la descente de gradient plus facile (des pas adaptés à toutes les directions, ch. 12 et 19), pour toutes les couches, denses ou convolutives. Cela ne retarde pas l'overfitting : contre lui, il faut une validation, de la régularisation ou plus de données.

### 23.5.7 · Corriger les labels ⏩

Le codage **one-hot** remplace un label par un vecteur de 10 valeurs, tout à 0 sauf un 1 à la place de la classe. En PyTorch, il est inutile pour entraîner : `nn.CrossEntropyLoss` prend directement les **indices de classe**, des entiers de 0 à $K - 1$ de forme `(N,)`. Quand tu en as besoin (un affichage, une loss à toi), `torch.nn.functional.one_hot(y, num_classes=10)` le fabrique. Le piège, quelle que soit la bibliothèque : sans `num_classes`, la fonction **devine** le nombre de classes d'après le plus grand label présent ; un jeu sans aucun 9 donnerait des vecteurs de 9 valeurs. Pour revenir d'un one-hot (ou de probabilités) à un indice : `p.argmax(dim=1)`.

### 23.5.8 · Tout le prétraitement au même endroit ⏩

Toutes ces étapes vont dans **une seule** fonction de prétraitement, appelée sur le train, la validation, le test et toute image future, avec une **graine** pour que les tirages soient les mêmes à chaque exécution. Elle produit des tenseurs, qu'un `Dataset` présente exemple par exemple et qu'un `DataLoader` regroupe en mini-batches (ch. 20) :

```python
import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset

def preprocess(images, mean, std):
    """uint8 images (N, 28, 28) -> float32 tensor (N, 1, 28, 28), normalized with the TRAIN statistics."""
    x = (images.astype(np.float32) / 255.0 - mean) / std
    return torch.from_numpy(x.astype(np.float32)).unsqueeze(1)     # float32, like the weights

mean, std = float((X_tr / 255.0).mean()), float((X_tr / 255.0).std())   # learned on the training images only
train_ds = TensorDataset(preprocess(X_tr, mean, std), torch.from_numpy(y_tr))
val_ds = TensorDataset(preprocess(X_val, mean, std), torch.from_numpy(y_val))
generator = torch.Generator().manual_seed(0)                       # the order of the mini-batches
train_loader = DataLoader(train_ds, batch_size=256, shuffle=True, generator=generator)
val_loader = DataLoader(val_ds, batch_size=1024)                   # no shuffling for evaluation
```

Les **transformations** de torchvision (`v2.Compose([...])`), appliquées image par image à chaque lecture, sont indispensables pour l'augmentation de données (ch. 24) ; pour un petit dataset qui tient en mémoire, préparer les tenseurs une fois pour toutes est plus simple et plus rapide.

> 💼 **En entreprise** — Le prétraitement est la première source de bugs en production : un modèle entraîné sur des pixels divisés par 255 qui reçoit des pixels bruts se trompe sans rien signaler. D'où une règle : **une** fonction de prétraitement, testée, versionnée avec le modèle, et ses paramètres ($\mu$, $\sigma$, la liste des classes) enregistrés à côté des poids (§23.9.5).

## 23.6 · Construire le modèle ⏩

Le modèle de référence du chapitre est un perceptron multicouche minimal : une couche dense cachée de 784 neurones (un par pixel : un choix commode, pas une règle), une ReLU, puis une couche dense de 10 neurones, une par classe.

### 23.6.1 · Des grilles aux listes ⏩

Une couche dense reçoit un vecteur par exemple : il faut **aplatir** chaque image de 28 × 28 pixels en 784 valeurs. On met une couche `nn.Flatten()` en tête du modèle : elle aplatit tout sauf l'axe des exemples, `(N, 1, 28, 28)` → `(N, 784)`, et c'est une vue, qui ne coûte presque rien. Le modèle accepte alors des images, ce qui simplifie la prédiction (§23.8.2) et le passage à un CNN (ch. 24), où la taille à aplatir après les convolutions se calcule couche par couche (ch. 21).

### 23.6.2 · Créer le modèle ⏩

`nn.Sequential` applique ses couches dans l'ordre :

```python
import torch.nn as nn

def make_mlp(n_hidden=784, n_classes=10):
    return nn.Sequential(
        nn.Flatten(),                  # (N, 1, 28, 28) -> (N, 784)
        nn.Linear(784, n_hidden),      # the input size is given
        nn.ReLU(),                     # the activation is a layer of its own
        nn.Linear(n_hidden, n_classes) # logits: no softmax here (see 23.6.3)
    )

model = make_mlp()
print(model)                                                   # the layers, in order
print(sum(p.numel() for p in model.parameters()))              # the number of parameters
```

Trois remarques : chaque `nn.Linear` demande sa taille d'**entrée** (`nn.LazyLinear(784)` la découvre au premier passage des données, si tu ne veux pas la calculer) ; l'activation est une **couche à part** ; la dernière couche n'a **pas** de softmax. `print(model)` liste les couches ; la bibliothèque `torchinfo` (non utilisée ici) affiche un tableau des formes et des paramètres.

> ✋ **Arrête-toi — les paramètres d'une couche dense** — Combien de paramètres a `nn.Linear(300, 50)` ? Et `nn.ReLU()` ?
> Écris ta réponse avant de lire la suite.
>
> <details><summary>Réponse</summary>
>
> **15 050** : une matrice de $300 \times 50 = 15\ 000$ poids, plus 50 biais. Une ReLU n'apprend rien : **0**.
>
> </details>

Une couche de $n_{in}$ entrées et $n_{out}$ neurones a $(n_{in} + 1) \cdot n_{out}$ paramètres : un poids par couple (entrée, neurone) et un biais par neurone (ch. 16) ; une ReLU, un `Flatten` ou un dropout n'en ont aucun. Le MLP de référence a ainsi plus de 600 000 paramètres, presque tous dans sa première couche (✏️ 23.3). L'entrée n'est pas une couche : on ne la compte pas.

![Le MLP de référence lu de haut en bas avec la forme du tenseur entre deux couches : (N, 1, 28, 28), Flatten, (N, 784), Linear, ReLU, Linear, (N, 10) ; ces dix valeurs par image entrent avec les labels dans la loss, qui rend un seul nombre](figures/mlp_reference.png)

*À regarder : les formes entre les couches, et la softmax, qui n'est pas dans le modèle mais dans la loss.*

### 23.6.3 · « Compiler » le modèle ⏩

La loss dit ce que l'on cherche ; l'architecture et l'optimiseur ne sont que le « quoi » et le « comment ». En PyTorch, il n'y a rien à compiler : la loss et l'optimiseur sont deux **objets**, créés après le modèle, et l'accuracy se calcule dans la boucle.

```python
loss_fn = nn.CrossEntropyLoss()                               # takes logits and class indices
optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)     # it updates the tensors it receives
```

L'optimiseur reçoit `model.parameters()` : c'est ainsi qu'il sait quels tenseurs mettre à jour. Ses réglages se donnent à la construction.

> ✋ **Arrête-toi — la loss du premier pas** — Un classifieur de 5 classes vient d'être créé : ses logits sont presque égaux, il donne à peu près la même probabilité à chaque classe. Quelle cross-entropy (en nats) attends-tu sur le premier mini-batch ?
> Écris ta réponse avant de lire la suite.
>
> <details><summary>Réponse</summary>
>
> **$\ln 5 \approx 1{,}61$** : chaque classe reçoit $1/5$, et la loss vaut $-\ln(1/5)$. Une première loss très différente signale un problème (entrées non normalisées, labels faux) avant même d'entraîner.
>
> </details>

La cross-entropy d'un exemple de label $y$ et de logits $\mathbf{z} = (z_0, \dots, z_{K-1})$ vaut

$$L = -\ln \operatorname{softmax}(\mathbf{z})_ y = -z_y + \ln \sum_{j} e^{z_j},$$

et `nn.CrossEntropyLoss` rend la **moyenne** de ces valeurs sur le mini-batch. Elle fait elle-même la softmax, de façon stable (le terme $\ln \sum_j e^{z_j}$, calculé sans débordement, ch. 17). Si le modèle se termine déjà par une softmax, la loss en applique une **seconde** à des valeurs entre 0 et 1 : rien ne plante, mais la loss ne peut presque plus descendre et l'entraînement se traîne (✏️ 23.4 en calcule un exemple).

> 🕰️ **Mise à jour (2026) — `compile()` et `fit()`** — **En 2018 :** `model.compile(loss, optimizer, metrics)`, puis `model.fit(...)`, qui faisait tout. · **Aujourd'hui :** en PyTorch, la loss et l'optimiseur sont des objets et la boucle s'écrit à la main (§23.7), ou se confie à Lightning (`Trainer.fit()`). `torch.compile()` (2023) n'a **rien à voir** avec le `compile()` de Keras : il accélère un modèle déjà écrit. · **Faut-il quand même l'apprendre ?** Oui : la boucle écrite une fois montre chaque étape, et tu la retrouves sous toutes les bibliothèques. · *Source :* [`torch.compile`](https://docs.pytorch.org/docs/2.11/generated/torch.compile.html).

### 23.6.4 · Résumé de la création du modèle ⏩

Enferme la construction dans une fonction qui rend un modèle **neuf** (`make_mlp()`, et une autre pour l'optimiseur) : tu repars d'un modèle neuf à chaque expérience, et tu compares des variantes en changeant un argument.

## 23.7 · Entraîner le modèle ⏩

Une epoch voit chaque exemple une fois, par mini-batches de $B$ exemples, et chaque mini-batch donne **une** mise à jour des poids. (« Batch » désigne souvent un mini-batch, dans les bibliothèques comme dans la conversation.)

> ✋ **Arrête-toi — combien de mises à jour ?** — 50 000 images d'entraînement, des mini-batches de 128 : combien de mises à jour des poids par epoch ? Et si l'on laisse de côté le dernier mini-batch incomplet ?
> Écris ta réponse avant de lire la suite.
>
> <details><summary>Réponse</summary>
>
> $50\ 000 / 128 = 390{,}6$ : **391** mini-batches (le dernier n'a que 80 images), donc 391 mises à jour ; **390** sans le dernier.
>
> </details>

Avec $N$ exemples, une epoch compte

$$n_{\text{batches}} = \left\lceil \frac{N}{B} \right\rceil \quad \text{mini-batches, ou} \quad \left\lfloor \frac{N}{B} \right\rfloor \text{ avec } \texttt{drop\_last=True}.$$

Une étape d'entraînement tient en cinq lignes (ch. 20), et une epoch, en une boucle sur le `DataLoader` :

```python
def train_one_epoch(model, loader, loss_fn, optimizer, device="cpu"):
    model.train()                                   # dropout and batchnorm in training mode
    total, count = 0.0, 0
    for xb, yb in loader:
        xb, yb = xb.to(device), yb.to(device)
        logits = model(xb)                          # forward pass
        loss = loss_fn(logits, yb)                  # mean loss of the mini-batch
        optimizer.zero_grad()                       # forget the gradients of the previous step
        loss.backward()                             # backward pass: gradients in p.grad
        optimizer.step()                            # update the weights
        total += loss.item() * len(xb)              # weighted by the size of the mini-batch
        count += len(xb)
    return total / count
```

`loss.item()` sort la valeur de la loss sous forme de nombre Python, détachée du graphe : additionner les tenseurs eux-mêmes garderait tous les graphes en mémoire. La loss d'entraînement d'une epoch est donc la **moyenne des loss des mini-batches pendant l'epoch**, pendant que les poids changent ; c'est pourquoi elle est un peu plus haute que la loss du modèle de fin d'epoch sur le même train.

![Un mini-batch (la pastille orange xb, yb) part du DataLoader, traverse la passe avant, la loss, la passe arrière et la mise à jour, qui change les poids, puis revient ; à la fin de chaque epoch, un mini-batch gris passe par la validation, sous cadenas, sans changer les poids, et un point s'ajoute à chaque courbe de l'historique](figures/anim_fit_boucle.gif)

*Suis la pastille orange : les poids ne changent qu'à la mise à jour ; à la fin de l'epoch, la pastille grise de la validation ne touche pas aux poids, et l'historique gagne un point. — [version fixe](figures/anim_fit_boucle.png) · [pas à pas](figures/anim_fit_boucle_pas.png) · à ton rythme dans le notebook (cellule 🎞️)*

La validation se calcule à la fin de chaque epoch, en mode évaluation et sans gradient :

```python
@torch.inference_mode()
def evaluate(model, loader, loss_fn, device="cpu"):
    model.eval()                                    # dropout off, batchnorm on its running statistics
    total, correct, count = 0.0, 0, 0
    for xb, yb in loader:
        xb, yb = xb.to(device), yb.to(device)
        logits = model(xb)
        total += loss_fn(logits, yb).item() * len(xb)
        correct += (logits.argmax(dim=1) == yb).sum().item()
        count += len(xb)
    return total / count, correct / count
```

Une fonction `fit()` réunit les deux et garde l'historique, un dictionnaire de listes (`{"train_loss": [...], "val_loss": [...], "val_acc": [...]}`) : c'est elle que tu écris dans le notebook (📦 23.18).

> ✋ **Arrête-toi — un mode n'est pas un interrupteur de gradient** — Vrai ou faux : après `model.eval()`, PyTorch ne calcule plus les gradients.
> Écris ta réponse avant de lire la suite.
>
> <details><summary>Réponse</summary>
>
> **Faux.** `model.eval()` change le comportement de certaines couches ; seul `torch.no_grad()` ou `torch.inference_mode()` coupe le calcul des gradients.
>
> </details>

> ⚠️ **Piège classique — `model.eval()` ne coupe pas les gradients** — Oublier `model.eval()` fausse les prédictions d'un modèle qui a du dropout ou de la batchnorm ; oublier `torch.no_grad()` ou `torch.inference_mode()`, seuls à couper les gradients, gaspille de la mémoire et du temps. À l'inférence, on fait les deux ; et l'on revient à `model.train()` avant l'epoch suivante.

## 23.8 · Entraîner et utiliser un modèle ⏩

Le programme complet (charger, préparer, construire, entraîner) tient en une cinquantaine de lignes. Reste à lire ce qu'il produit.

### 23.8.1 · Lire la sortie ⏩

Pendant l'entraînement, on affiche une ligne par epoch : la durée, la loss et l'accuracy du train, puis celles de la validation. Ensuite, on regarde les **erreurs** : un nombre (l'accuracy) dit **combien** le modèle se trompe, la **matrice de confusion** (ch. 3) dit **où**, et les images mal classées disent souvent **pourquoi** (un label douteux, une image ambiguë, deux classes qui se ressemblent). Une carte de chaleur de la matrice, sa diagonale retirée, montre d'un coup d'œil les paires de classes confondues ; sur Fashion-MNIST, attends-toi à voir les chemises confondues avec les T-shirts, les pulls et les manteaux.

> ⚠️ **Piège classique — le test n'est pas une validation** — Donner le **test** comme données de validation, regarder ses scores à chaque epoch, puis choisir l'epoch d'arrêt dessus : c'est la fuite du ch. 8. Un jeu qui a servi à choisir n'est plus une mesure honnête. La validation se prend dans le train (§23.5.4) ; le test ne sert qu'une fois, à la fin.

### 23.8.2 · Prédire ⏩

Une image nouvelle (une photo prise au téléphone, par exemple) doit être préparée **exactement** comme les images d'entraînement, et quelques images ne permettent aucune conclusion statistique : elles montrent seulement les hésitations du modèle.

```python
model.eval()
with torch.inference_mode():
    logits = model(preprocess(new_images, mean, std))    # the SAME preprocessing as for training
    probs = logits.softmax(dim=1)                        # (N, 10) probabilities, each row sums to 1
    classes = probs.argmax(dim=1)                        # (N,) the predicted classes
```

La softmax ne sert qu'à **lire** des probabilités ; l'argmax des logits et celui des probabilités donnent la même classe, puisque la softmax ne change pas l'ordre. `torch.inference_mode()` est une version plus rapide de `torch.no_grad()`, pour le code qui ne fera jamais de passe arrière.

### 23.8.3 · Analyser l'historique ⏩

Sur un long entraînement, l'historique montre ce que le ch. 9 a appris à reconnaître : la loss d'entraînement descend presque à 0, pendant que la loss de validation, après un minimum, **remonte lentement**. Le modèle apprend les particularités du train : c'est l'**overfitting**. L'accuracy de validation, elle, peut encore progresser : elle ne regarde que l'argmax, alors que la loss punit aussi les erreurs commises avec trop d'assurance. C'est pourquoi on surveille la **loss** de validation pour décider d'arrêter (§23.10.3).

Des pics brefs sur les courbes ont plusieurs causes possibles : un ordre malheureux des exemples, ou, quand la loss d'entraînement est presque nulle, un pas d'Adam devenu trop grand pour des gradients minuscules (ch. 19). Seule une expérience permet de trancher.

## 23.9 · Sauvegarder et charger ⏩

On sauvegarde pour deux usages différents : **reprendre** un entraînement interrompu, ou **utiliser** le modèle entraîné.

![Deux fichiers pour deux usages : pour reprendre, un checkpoint à cinq entrées (modèle, optimiseur, epoch, deux générateurs aléatoires) ; pour utiliser, les poids seuls, rechargés dans un modèle reconstruit par le code, avec le prétraitement gardé à côté](figures/checkpoint.png)

*À regarder : la carte de la section. À gauche, tout ce qui détermine la suite de l'entraînement ; à droite, les trois choses sans lesquelles un fichier de poids ne sert à rien.*

### 23.9.1 · Tout dans un fichier ⏩

On pourrait sauvegarder l'objet `model` entier (`torch.save(model, ...)`), qui passe par le `pickle` de Python ; c'est déconseillé, car le fichier dépend du code exact des classes au moment de la sauvegarde. On sauvegarde des **dictionnaires de tenseurs**. Pour **reprendre**, il faut tout ce qui détermine la suite, réuni dans un **checkpoint** :

```python
checkpoint = {
    "model": model.state_dict(),                 # weights and buffers, by name
    "optimizer": optimizer.state_dict(),         # Adam's moments, the learning rate...
    "epoch": epoch,                              # where to restart
    "torch_rng": torch.get_rng_state(),          # the random generators, for an identical restart
    "loader_rng": generator.get_state(),
}
torch.save(checkpoint, "checkpoint.pt")
```

On recharge ensuite chaque morceau dans des objets neufs, construits de la même façon (`model.load_state_dict(...)`, `optimizer.load_state_dict(...)`). Sans l'état de l'optimiseur, Adam repartirait de moments nuls, avec de grands pas ; sans les générateurs, l'ordre des mini-batches changerait.

### 23.9.2 · Les poids seuls ⏩

Pour **utiliser** un modèle entraîné, les poids suffisent :

```python
torch.save(model.state_dict(), "mlp_fashion.pt")

model = make_mlp()                                                     # the same architecture, rebuilt
model.load_state_dict(torch.load("mlp_fashion.pt", weights_only=True))
model.eval()
```

`load_state_dict` vérifie que les noms et les formes des tenseurs correspondent à ceux du modèle, et le dit sinon : l'architecture doit être reconstruite à l'identique.

> 🕰️ **Mise à jour (2026) — charger sans danger** — **En 2018 :** des fichiers HDF5 et `pickle` chargés sans précaution. · **Aujourd'hui :** depuis PyTorch 2.6, `torch.load` n'accepte par défaut que des tenseurs et des types simples (`weights_only=True`), parce qu'un fichier `pickle` peut exécuter du code arbitraire à son chargement ; pour partager des poids, le format **safetensors** ne contient que des tenseurs. · **Faut-il quand même l'apprendre ?** Oui : un fichier de poids téléchargé est un programme potentiel ; on ne le charge qu'avec `weights_only=True` ou en safetensors. · *Sources :* [documentation de `torch.load`](https://docs.pytorch.org/docs/2.11/generated/torch.load.html), [safetensors](https://huggingface.co/docs/safetensors/index).

### 23.9.3 · L'architecture seule ⏩

En PyTorch, l'architecture **est du code** : la fonction `make_mlp(n_hidden=784)` est sa description, et l'on sauvegarde ses arguments (un petit fichier JSON : `{"n_hidden": 784, "n_classes": 10}`) à côté des poids. Pour un déploiement sans Python, on exporte un modèle complet dans un format d'échange comme ONNX (`torch.onnx.export`) ou avec `torch.export` ; ce n'est pas l'objet de ce chapitre.

### 23.9.4 · Utiliser un modèle pré-entraîné

Des modèles entraînés pendant des jours sur des données que nous n'avons pas (ImageNet) sont publiés avec leurs poids. Le **transfer learning** (*apprentissage par transfert*) garde un tel modèle, **gèle** ses couches (leurs poids ne bougent plus) et n'entraîne que de nouvelles couches ajoutées à la fin ; le **fine-tuning** continue d'entraîner aussi les dernières couches, avec un très petit learning rate, pour ajuster leurs poids sans les bouleverser. torchvision fournit les modèles et leurs poids (le code, replié : 📦 23.24 te le fait écrire).

<details><summary>Un ResNet-18 gelé, avec une nouvelle tête</summary>

```python
from torchvision.models import ResNet18_Weights, resnet18

weights = ResNet18_Weights.DEFAULT               # the best available ImageNet weights
backbone = resnet18(weights=weights)             # downloaded once (about 45 MB)
preprocess_rn = weights.transforms()             # resize to 256, crop 224, ImageNet mean and std
for p in backbone.parameters():
    p.requires_grad_(False)                      # freeze every layer
backbone.fc = nn.Linear(backbone.fc.in_features, 10)   # a new head, trainable, for 10 classes
optimizer = torch.optim.Adam(backbone.fc.parameters(), lr=1e-3)
```

</details>

Les poids arrivent avec **leur** prétraitement (`weights.transforms()`) : redimensionnement, recadrage et normalisation par la moyenne et l'écart-type d'ImageNet. L'appliquer est obligatoire. Le notebook s'en sert pour extraire des features d'images de Fashion-MNIST (📦 23.24) ; le fine-tuning complet est au bonus B1. Les poids ont aussi une **licence** et une histoire (les données qui ont servi à les entraîner), qu'on vérifie avant de s'en servir (⚖️ 23.10).

### 23.9.5 · Sauvegarder le prétraitement ⏩

Un modèle ne sert à rien sans le prétraitement de ses données d'entraînement. Trois façons de le faire voyager, qui se combinent :
- **le mettre dans le modèle** : un petit `nn.Module` en tête du réseau, qui garde $\mu$ et $\sigma$ dans des buffers, sauvegardés avec le `state_dict` ;
- **le sauvegarder à côté** : un fichier JSON avec $\mu$, $\sigma$, la taille des images, la liste des classes dans l'ordre, et les versions des bibliothèques ;
- **le décrire** dans une **fiche modèle** (*model card*, Mitchell et coll., 2019, déjà rencontrée au MP3) : à quoi sert le modèle, sur quelles données il a été entraîné et évalué, avec quel prétraitement, quels résultats, quelles limites. Le modèle de fiche de ton mini-projet est dans `projets/partie_5_classifieur_cifar10/depart/MODEL_CARD.md` ; 🛠️ 23.28 te fait rédiger la version complète.

torchvision montre l'exemple : chaque jeu de poids publié porte ses transformations (`weights.transforms()`) et ses métadonnées (`weights.meta`, avec les noms des classes et l'accuracy mesurée).

## 23.10 · Callbacks ⏩

Un **callback** (*rappel*) est une fonction que la boucle d'entraînement appelle à des moments précis, par exemple à la fin de chaque epoch, avec les mesures du moment. Trois servent dans presque tous les entraînements : sauvegarder le meilleur modèle, faire varier le learning rate, arrêter tôt. Dans ta boucle PyTorch, chacun devient quelques lignes à la fin de l'epoch, avec les mesures de la validation sous la main.

### 23.10.1 · Checkpoints ⏩

On sauvegarde un checkpoint à chaque epoch, ou seulement quand la mesure surveillée s'améliore :

```python
best_val = float("inf")
for epoch in range(1, n_epochs + 1):
    train_loss = train_one_epoch(model, train_loader, loss_fn, optimizer)
    val_loss, val_acc = evaluate(model, val_loader, loss_fn)
    if val_loss < best_val:                                         # keep only the best model
        best_val = val_loss
        torch.save(model.state_dict(), f"best_e{epoch:03d}_vl{val_loss:.3f}.pt")
```

Dans le nom formaté, `{epoch:03d}` écrit l'epoch sur trois chiffres et `{val_loss:.3f}` la loss à trois décimales. En pratique, on écrase souvent un seul fichier `best.pt` et l'on garde l'epoch et la mesure à l'intérieur du checkpoint.

### 23.10.2 · Le learning rate ⏩

Les **plannings** de `torch.optim.lr_scheduler` (ch. 19) font varier le learning rate au fil des epochs. Le plus souple est `LambdaLR` : tu écris une fonction de l'epoch, et elle rend un **facteur**, qui multiplie le learning rate de départ de l'optimiseur.

> ✋ **Arrête-toi — un facteur, pas un learning rate** — Un optimiseur créé avec `lr=0.5` reçoit `LambdaLR(optimizer, lambda e: 0.9 ** e)`. Quel learning rate pendant l'epoch 2 (epochs comptées à partir de 0) ?
> Écris ta réponse avant de lire la suite.
>
> <details><summary>Réponse</summary>
>
> **0,405** : le facteur vaut $0{,}9^2 = 0{,}81$, multiplié par le learning rate de départ 0,5. La fonction ne rend jamais le learning rate lui-même.
>
> </details>

Le learning rate de l'epoch $e$ vaut

$$\eta_e = \eta_0 \cdot \lambda(e),$$

où $e$ compte les appels à `scheduler.step()` déjà faits. Un planning linéaire avec plancher, $\lambda(e) = \max(0{,}1 ;\ 1 - 0{,}01 \cdot e)$, part de $\eta_0$ et descend jusqu'à $0{,}1 \cdot \eta_0$ (✏️ 23.7). On appelle `scheduler.step()` **une fois par epoch**, **après** les `optimizer.step()` de l'epoch ; `scheduler.get_last_lr()` rend le learning rate en cours.

```python
optimizer = torch.optim.SGD(model.parameters(), lr=1.0, momentum=0.9)
scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda e: max(0.1, 1 - 0.01 * e))
for epoch in range(n_epochs):
    train_one_epoch(model, train_loader, loss_fn, optimizer)     # many optimizer.step() calls
    scheduler.step()                                             # then one scheduler step per epoch
```

Les autres plannings courants : `StepLR` (multiplier par $\gamma$ toutes les $s$ epochs), `CosineAnnealingLR` (une demi-période de cosinus), `ReduceLROnPlateau` (diviser le learning rate quand une mesure de validation ne progresse plus ; son `step` reçoit cette mesure), et le warmup suivi d'un cosinus du ch. 19.

![Quatre plannings de learning rate sur 60 epochs : une décroissance linéaire avec plancher, par paliers, en cosinus, et une réduction sur plateau déclenchée par une loss de validation](figures/plannings.png)

*À regarder : la courbe jaune (sur plateau) ne baisse que lorsque la loss de validation, à droite, cesse de progresser ; les trois autres suivent leur calendrier, quoi qu'il arrive.*

> ⚠️ **Piège classique — « Adam n'a pas besoin de planning »** — Adam et RMSprop adaptent le pas **relatif** de chaque poids, pas le learning rate global ; ils profitent eux aussi d'un planning : le warmup suivi d'un cosinus avec AdamW est la recette standard des grands modèles (ch. 19).

### 23.10.3 · Early stopping ⏩

L'early stopping surveille une mesure (en général la loss de validation) et arrête l'entraînement quand elle ne s'améliore plus depuis `patience` epochs ; une variation plus petite que `min_delta` ne compte pas comme une amélioration. On peut alors demander un nombre d'epochs démesuré et laisser l'arrêt se faire seul.

La règle est celle du ch. 9 et de ton `EarlyStopping` du ch. 20 : une epoch est une **amélioration** si sa loss est **strictement** sous la meilleure, moins `min_delta` ; seule une amélioration met à jour la meilleure valeur et remet le compteur à 0 ; on s'arrête à la fin de l'epoch où le compteur atteint `patience` ; on **recharge** les poids de la dernière amélioration. Avec la classe de `mylearn` :

```python
from mylearn.nn.regularization import EarlyStopping

stopper = EarlyStopping(patience=10, min_delta=0.0)
for epoch in range(1, 1001):                                   # a huge number of epochs
    train_one_epoch(model, train_loader, loss_fn, optimizer)
    val_loss, val_acc = evaluate(model, val_loader, loss_fn)
    stop = stopper.step(val_loss)
    if stopper.improved_:
        torch.save(model.state_dict(), "best.pt")             # the best checkpoint (23.10.1)
    if stop:
        break
model.load_state_dict(torch.load("best.pt", weights_only=True))    # back to the best epoch
```

![Early stopping sur une loss de validation inventée : la meilleure epoch, la fenêtre de patience qui suit, l'epoch d'arrêt et les poids rechargés](figures/early_stopping.png)

*À regarder : la bande verte, les huit epochs de patience entraînées pour rien après la meilleure (le point jaune) ; c'est le prix de la prudence, et la raison de recharger le meilleur checkpoint.*

> ⚠️ **Piège classique — s'arrêter ne suffit pas** — À l'arrêt, le modèle a les poids de la **dernière** epoch entraînée, `patience` epochs après la meilleure. Sans recharger le meilleur checkpoint (ce que Keras appelle `restore_best_weights`), on livre un modèle déjà en train de surapprendre.

> 🧮 **Rappel maths — combien de calculs par epoch ?** — La passe avant coûte environ 2 opérations (une multiplication, une addition) par poids et par exemple, la passe arrière environ le double : $\text{FLOP}_ {\text{epoch}} \approx 6 \times P \times N$ pour $P$ paramètres et $N$ exemples. Exemple : $10^5$ paramètres sur $10^4$ exemples, $6 \times 10^9$ opérations, une seconde ou deux sur un CPU (🧮 23.8).

## 23.11 · La reproductibilité

Un entraînement tire au hasard à plusieurs endroits : l'initialisation des poids, l'ordre des mini-batches, le dropout. Pour qu'il se refasse à l'identique :
- fixe la graine de PyTorch au début (`torch.manual_seed(0)`) ; côté NumPy, crée un générateur à graine (`rng = np.random.default_rng(0)`) et tire tous tes nombres avec lui ; donne un `random_state` à scikit-learn ; `wb.setup(seed=42)` fixe les graines des notebooks du workbook ;
- donne au `DataLoader` son propre générateur (`generator=torch.Generator().manual_seed(0)`), pour que l'ordre des mini-batches ne dépende pas de ce qui a été tiré avant ;
- construis le modèle juste après avoir fixé la graine, pour qu'il ait toujours les mêmes poids de départ.

Même ainsi, deux machines différentes, ou un GPU, peuvent donner des résultats un peu différents : l'ordre des additions change, et les arrondis aussi (`torch.use_deterministic_algorithms(True)` force les algorithmes déterministes, au prix de la vitesse). La reproductibilité exacte se vérifie donc sur une même machine ; d'une machine à l'autre, on compare des moyennes et des écarts-types sur plusieurs graines. C'est l'objet du défi 🏆 23.29 : un modèle n'est vraiment bon que si sa performance ne dépend pas de la chance d'une graine.

## Les pièges classiques ⚠️ (récapitulatif)

<details>
<summary>Le tableau des seize pièges (≈ 3 min)</summary>

| Piège | Exemple | Ce qu'il faut faire |
|---|---|---|
| Une softmax avant `nn.CrossEntropyLoss` | `nn.Sequential(..., nn.Linear(784, 10), nn.Softmax(dim=1))` | rendre des logits ; la softmax seulement pour lire des probabilités |
| Des labels one-hot ou réels pour `nn.CrossEntropyLoss` | `y` en `float32` de forme `(N, 10)` sans le vouloir | des indices de classe `int64` de forme `(N,)` |
| One-hot sans le nombre de classes | `F.one_hot(y_test)` sur un jeu sans la dernière classe | `num_classes=10` |
| Des pixels en entiers | des tenseurs `uint8` donnés au modèle | `.float()` (ou `astype(np.float32)`), puis la normalisation |
| Statistiques de normalisation recalculées | $\mu$ et $\sigma$ calculés sur le test ou sur une nouvelle image | les nombres du train, pour tout le reste |
| `reshape` au lieu de `permute` | passer de NHWC à NCHW avec `x.reshape(N, C, H, W)` | `x.permute(0, 3, 1, 2)` ; afficher une image pour vérifier |
| `view` sur un tenseur non contigu | `x.permute(...).view(-1)` | `reshape`, ou `.contiguous()` d'abord |
| Modèle et données sur deux devices | `model.to("cuda")` mais `xb` reste sur le CPU | `.to(device)` sur chaque mini-batch |
| `model.eval()` oublié à l'inférence | prédictions qui changent d'un appel à l'autre avec du dropout | `model.eval()` et `torch.inference_mode()` ; `model.train()` avant d'entraîner |
| Additionner les tenseurs de loss | `total += loss` dans la boucle | `total += loss.item() * len(xb)` |
| Le test comme validation | choisir l'epoch d'arrêt sur le test | une validation prise dans le train ; le test une seule fois, à la fin |
| Charger un fichier de poids inconnu sans précaution | `torch.load(path, weights_only=False)` sur un fichier téléchargé | `weights_only=True` (le défaut) ou safetensors |
| Recharger des poids dans une autre architecture | `load_state_dict` sur un modèle de 512 neurones cachés | reconstruire exactement le même modèle (ses arguments sauvés en JSON) |
| `LambdaLR` lu comme un learning rate | la fonction rend 0,05 en croyant fixer le learning rate | elle rend un facteur, multiplié par le learning rate de l'optimiseur |
| `scheduler.step()` à chaque mini-batch pour un planning par epoch | le planning avance d'un cran par mini-batch au lieu d'un par epoch | une fois par epoch, après les `optimizer.step()` |
| Garder les poids de la dernière epoch après un early stopping | arrêt 10 epochs après le meilleur, sans recharger | sauver le meilleur checkpoint et le recharger à la fin |

</details>

## Liens avec les autres chapitres 🔗

- **Ch. 3, 6, 8, 12** : matrice de confusion (ta `mylearn.metrics.confusion_matrix`), cross-entropy, découpage stratifié et fuite, prétraitement appris sur le train.
- **Ch. 9 et 20** : overfitting, early stopping et ta classe `EarlyStopping`, reprise telle quelle au §23.10.3.
- **Ch. 16 à 22** : MLP et paramètres, softmax stable, Adam et plannings, `nn.Module` et `DataLoader`, formes `(N, C, H, W)` et `(N, T, D)`, ResNet-18.
- **Ch. 24** : CNN et RNN en PyTorch, augmentation, recherche d'hyperparamètres, avec ta `fit()`.
- **MP5, B1 et B7** : le `train.py` du mini-projet ; le fine-tuning ; du notebook au projet (scripts, configuration, suivi d'expériences).

## Guide de lecture et de travail

**Lecture.** Toute la fiche est lue par tous les parcours ; les sections marquées ⏩ sont celles qu'exercent les exercices du **parcours rapide**. Réponds à chaque ✋ avant de déplier sa réponse, et recopie les extraits de code dans une cellule pour les essayer.

**Travail.** ✏️ 23.1 et 23.2 avant la partie A du notebook, ✏️ 23.4 avant ta `fit()`. Le notebook est le cœur du chapitre. Les questions « dans tes notes » vont dans ta copie `06_mes_reponses.md`.

## Pour aller plus loin

<details>
<summary>📚 Pour aller plus loin — lectures (≈ 1 min)</summary>

- La documentation de PyTorch, en particulier les tutoriels « Learn the Basics » (données, modèle, boucle d'entraînement, sauvegarde) : [pytorch.org/tutorials/beginner/basics/intro.html](https://pytorch.org/tutorials/beginner/basics/intro.html).
- E. Stevens, L. Antiga et T. Viehmann, *Deep Learning with PyTorch*, Manning, 2020 (le chapitre sur les tenseurs et leurs vues, le chapitre sur les boucles d'entraînement).
- F. Chollet et M. Watson, *Deep Learning with Python*, 3ᵉ édition, Manning, 2025 : le même parcours avec Keras 3, par son créateur.
- H. Xiao, K. Rasul et R. Vollgraf, « Fashion-MNIST: a Novel Image Dataset for Benchmarking Machine Learning Algorithms », 2017, [arXiv:1708.07747](https://arxiv.org/abs/1708.07747).
- M. Mitchell et coll., « Model Cards for Model Reporting », FAT* 2019, [arXiv:1810.03993](https://arxiv.org/abs/1810.03993).

</details>

<details>
<summary>📚 Pour aller plus loin — détails techniques (≈ 3 min)</summary>

**Le format mémoire « channels last ».** PyTorch accepte un rangement **en mémoire** NHWC (`x.to(memory_format=torch.channels_last)`), plus rapide sur certains GPU pour les convolutions ; la **forme** affichée reste `(N, C, H, W)`. C'est une optimisation, pas une convention d'axes. Source : [tutoriel « Channels Last Memory Format »](https://docs.pytorch.org/tutorials/intermediate/memory_format_tutorial.html).

**Des losses à réglages.** `nn.CrossEntropyLoss` a `weight` (une pondération par classe, utile pour des classes déséquilibrées), `ignore_index`, `reduction` et `label_smoothing` ; `nn.HuberLoss` a son `delta` (ch. 9). Choisir la loss, c'est aussi choisir ses réglages. Source : [documentation de `torch.nn.CrossEntropyLoss`](https://docs.pytorch.org/docs/2.11/generated/torch.nn.CrossEntropyLoss.html).

**Les modèles pré-entraînés aujourd'hui.** Dans torchvision, `weights=...` est une énumération dont chaque valeur porte ses poids, son accuracy publiée et ses transformations (l'ancien `pretrained=True` est déprécié depuis la version 0.13) ; le Hub de Hugging Face et la bibliothèque `timm` donnent accès à des milliers de modèles. Source : [documentation des modèles de torchvision](https://docs.pytorch.org/vision/0.26/models.html).

**Les callbacks tout faits.** PyTorch n'a pas de callbacks : on écrit ces quelques lignes dans la boucle. Lightning fournit `ModelCheckpoint`, `EarlyStopping` et `LearningRateMonitor` ; Keras 3 a les siens (`restore_best_weights`, `start_from_epoch`). Sources : [callbacks de Keras](https://keras.io/api/callbacks/), [documentation de `torch.optim.lr_scheduler`](https://docs.pytorch.org/docs/2.11/optim.html#how-to-adjust-learning-rate).

**Les formats de sauvegarde.** Keras 3 enregistre au format `.keras` (le `.h5` est un format ancien qu'il lit encore) ; PyTorch sauvegarde un `state_dict` avec `torch.save` ; pour partager, safetensors. Source : [format `.keras`](https://keras.io/guides/serialization_and_saving/).

</details>

<details>
<summary>📖 Si tu lis Glassner — chapitre 23 (vol. 2, p. 1090-1208)</summary>

**Correspondance.** Les sections 23.1 à 23.10 de la fiche portent les numéros du livre, qui est un tutoriel Keras 2 (2017) sur MNIST ; la fiche traduit chaque étape en PyTorch, sur Fashion-MNIST. Les sections 23.1.1 (la structure du chapitre) et 23.1.2 (les notebooks de l'auteur) n'ont plus de titre dans la fiche ; la section 23.11 (la reproductibilité), les animations, le récapitulatif des pièges et le paragraphe sur la lecture de la documentation (§23.4) n'existent que dans la fiche. Repères : le débogage (p. 1098), les trois sens de « modèle » (p. 1101), `keras.json` (p. 1102-1107), les formes d'images (p. 1104-1106, figure 23.1), les remodelages en lettres (p. 1115-1125), le prétraitement (p. 1126-1150), le MLP de 623 290 paramètres (p. 1150-1169), l'entraînement et la grille des erreurs (p. 1169-1179), les 18 chiffres photographiés dans la rue (p. 1180-1186), l'historique sur 100 epochs (p. 1186-1189), la sauvegarde (p. 1190-1195), les callbacks (p. 1195-1205). Les 68 listings du livre sont du Keras 2 : les fonctions qui ont disparu depuis, et leur équivalent PyTorch, sont dans `annexes/keras_vers_pytorch.md`.

**Le livre, corrigé.** Les encadrés de la fiche d'origine, résumés ; le texte complet est dans `annexes/errata_livre.md#ch23`.

> ⚠️ **Le livre, corrigé — Python 2.7 et Python 3** — p. 1097 : Python 2.7 (2010) est postérieur à Python 3.0 (2008) ; les deux branches ont coexisté jusqu'en 2020.

> ⚠️ **Le livre, corrigé — `channels_last` n'est pas « channels first »** — p. 1106 : `channels_last` range les canaux en dernier, $(H, W, C)$ (§23.3.4).

> ⚠️ **Le livre, corrigé — Iris dans Keras** — p. 1111 : `keras.datasets` n'a jamais contenu Iris ; ses quatre mesures sont celles du sépale et du pétale.

> ⚠️ **Le livre, corrigé — pourquoi normaliser** — p. 1139-1140 : le réseau n'a pas de convolution, et la normalisation n'est pas une régularisation (piège du §23.5.6).

> ⚠️ **Le livre, corrigé — le coût d'un remodelage** — p. 1152 : une vue ne coûte presque rien, d'où `nn.Flatten` dans le modèle (§23.6.1) ; p. 1153 : 60 000 × 784, pas × 748.

> ⚠️ **Le livre, corrigé — le test n'est pas une validation** — p. 1172 : le livre valide et choisit son epoch d'arrêt sur le test de MNIST (piège du §23.8.1).

> ⚠️ **Le livre, corrigé — deux lectures de sortie** — p. 1183-1184 : `predict_classes` rend une classe par image ; 0,74 contre 0,26, c'est un rapport de 2,8, pas de 10.

> ⚠️ **Le livre, corrigé — les noms des checkpoints** — p. 1197-1200 : les noms montrés ne suivent pas le format défini ; `err` et `val_err` n'existent pas ; 0,935, pas 0,953.

> ⚠️ **Le livre, corrigé — plannings et optimiseurs adaptatifs** — p. 1200 : Adam profite aussi d'un planning (piège du §23.10.2) ; la fonction de Keras reçoit l'epoch qui commence.

> ⚠️ **Le livre, corrigé — quels poids garde l'early stopping ?** — p. 1201-1205 : l'`EarlyStopping` de Keras 2.0 gardait la dernière epoch, et `min_delta` ne sert pas à écrire moins de fichiers (piège du §23.10.3).

**Ce que le livre fait autrement.** Il construit tout avec Keras 2 (`Sequential`, `compile`, `fit`, `History`, callbacks tout faits), sur MNIST, valide sur le test, et code les labels en one-hot avec une softmax dans le modèle ; la fiche écrit la boucle à la main, en PyTorch, avec une validation prise dans le train et des logits.

**Coquilles et renvois.** Voir `annexes/errata_livre.md#ch23`.

</details>
