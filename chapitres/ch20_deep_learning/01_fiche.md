# 20 · Deep learning et premiers pas en PyTorch — fiche de cours

> **Ce que tu sauras faire.** Les ch. 16 à 19 t'ont fait construire un réseau pièce par pièce, en NumPy. Ce chapitre rassemble ces pièces sous le nom de **deep learning** (une **pile de couches**) et te fait entrer dans **PyTorch** : tenseurs, autograd, `nn.Module`, `Dataset` et `DataLoader`, la boucle d'entraînement, l'appareil de calcul et la sauvegarde. Tu sauras dimensionner la sortie d'un réseau et choisir sa loss, prévoir la forme d'un tenseur après chaque couche, écrire en NumPy puis utiliser dans PyTorch le **dropout**, la **batchnorm**, la **layer norm**, la pénalité L2 et l'early stopping, comprendre pourquoi une **connexion résiduelle** rend entraînable un réseau de 30 couches, et mener une ablation de régularisation sur Fashion-MNIST.

| | |
|---|---|
| **Livre** | vol. 2, ch. 20 « Deep Learning », p. 872-926 (§20.1 à §20.8) ; annexe repliée en fin de fiche |
| **Temps total estimé** | ≈ 19,5 h : la fiche ≈ 1 h 10 (ses ✋ et ses animations compris), exercices ≈ 18 h, 18 flashcards ≈ 0,6 h ; lecture d'origine facultative (annexe en fin de fiche) ; parcours rapide ≈ 11,4 h |
| **Prérequis** | 0A (classes, héritage, méthodes spéciales `__len__`, `__getitem__`, `__call__` ; `iterate_minibatches`) · ch. 2 (espérance d'une variable de Bernoulli) · ch. 9 (overfitting, early stopping, régularisation L2) · ch. 12 (standardisation) · ch. 16 (couches denses, `init_mlp`, `mlp_forward`) · ch. 17 (softmax, logits) · ch. 18 (rétropropagation, `mlp_backward`, réseau minuscule de ✏️ 18.4) · ch. 19 (optimiseurs, AdamW, moyenne mobile exponentielle) |
| **Fichiers du chapitre** | `02_exercices.md` (quiz, rappels, papier, réflexion, entretien) · `03_notebook.ipynb` · `04_indices.md` · `05_solutions.md` et `05_solutions.ipynb` · `06_mes_reponses.md` · `flashcards.csv` |
| **mylearn** | `nn/regularization.py` : `dropout_forward` et `dropout_backward` (20.16), `layer_norm`, `l2_penalty` et la classe `EarlyStopping` (20.17), `batchnorm_forward` et `batchnorm_backward` (20.22, formes `(N, D)` et `(N, C, H, W)`) ; ton mini-projet MP4 les appelle |

## Feuille de route

**Objectif en une phrase :** passer de ta librairie NumPy à PyTorch sans rien perdre de ce que tu comprends, et savoir régulariser un réseau. **Temps :** ≈ 19,5 h ; parcours rapide ≈ 11,4 h.

1. ☐ **Notebook d'abord** : la mise en bouche, ton réseau des lunes refait en PyTorch (5 minutes, rien à écrire).
2. ☐ **Lis** §20.1 à §20.3 (réponds à chaque ✋ avant de déplier) → quiz Q1 à Q3 → papier ✏️ 20.1 et 20.2.
3. ☐ **Lis** §20.4 à §20.4.4 (regarde l'animation du dropout **avant** sa formule) → quiz Q4 à Q6, rappels R1 et R2 → papier ✏️ 20.3, 20.4, preuve ∂ 20.5.
4. ☐ **Lis** §20.4.5 à §20.9 (le tableau des couches, l'exemple de VGG16, PyTorch en pratique) → quiz Q7 à Q12, rappel R3 → 🗣️ 20.10, ⚖️ 20.11 → **notebook** parties A et B (tenseurs, autograd, ta librairie, modules, données, ta batchnorm).
5. ☐ **Lis** §20.10 et §20.11 (régulariser, les connexions résiduelles) → papier ✏️ 20.7, ∂ 20.8, 🧮 20.9, 📄 20.12 → **notebook** parties C et D (la boucle, ses bugs, les gradients par couche, les expériences sur Fashion-MNIST), puis la **partie 0** en fin de notebook : reporte tes réponses courtes.
6. ☐ **Entretien** 20.E1 à 20.E5 à voix haute, une minute chacune, puis les **flashcards** (10 min par jour jusqu'au checkpoint).

Si tu bloques : règle des 15 minutes, puis `04_indices.md`, un niveau à la fois. Les encadrés repliés sont facultatifs ; ✏️ 20.6 et 🎨 20.21 (VGG16 compté et dessiné) aussi.

<details>
<summary>Quel exercice pour quelle section (tableau de correspondance)</summary>

| Section | Quiz 🧠 et rappels 🔁 | Papier ✏️ ∂ 🧮 et réflexion | Notebook | Entretien 💼 |
|---|---|---|---|---|
| 20.1 et 20.2 Le deep learning | Q1 | 20.10 | 20.15 | |
| 20.2.1 Tenseurs | Q2 | 20.1 | 20.13 | |
| 20.3 Couches d'entrée et de sortie | Q3, R2 | 20.2 | 20.19, 20.23 | |
| 20.4.1 et 20.4.2 Dense et activations | Q4 | | 20.15, 20.18 | |
| 20.4.3 Dropout | Q5, R3 | 20.3, 20.5 | 20.16, 20.24, 20.25, 20.28, 20.29 | E1, E4 |
| 20.4.4 Batchnorm | Q6, R1 | 20.4, 20.8, 20.12 | 20.22, 20.24, 20.28, 20.29 | E2 |
| 20.4.5 à 20.4.8 Le tableau des couches, la layer norm | Q7 à Q9 | 20.1, 20.6, 20.7 | 20.14, 20.17, 20.20, 20.30 | E2 |
| 20.5 et 20.6 Résumé, VGG16 | Q10 | 20.6, 20.9 | 20.18, 20.21, 20.26 | |
| 20.7 Construire un réseau | Q11 | 20.9 | 20.19, 20.23 à 20.25, 20.27 à 20.31 | E3, E4 |
| 20.8 Interpréter les résultats | Q12 | 20.10, 20.11 | 20.26 | |
| 20.9 PyTorch en pratique | R2 | | 20.13, 20.15, 20.18, 20.19, 20.23, 20.27, 20.32 | E3 |
| 20.10 Régulariser un réseau | R1, R3 | | 20.17, 20.28, 20.29, 20.31 | E4 |
| 20.11 Les connexions résiduelles | R2 | 20.7 | 20.30, 20.32 | E5 |

</details>

## Objectifs d'apprentissage

À la fin du chapitre, tu sais :
- **décrire** l'architecture d'un réseau profond et **dimensionner** sa couche de sortie et sa loss selon le problème ;
- **manipuler** des tenseurs PyTorch (forme, dtype, device) et **utiliser** l'autograd ;
- **écrire** un `nn.Module`, un `Dataset` et un `DataLoader`, et une boucle d'entraînement complète (modes train et eval, device) ;
- **implémenter** le dropout, la batchnorm, la layer norm, la pénalité L2 et l'early stopping en NumPy, puis les utiliser dans PyTorch ;
- **prévoir** les formes produites par les couches usuelles (dense, convolution, pooling, récurrente, couches utilitaires) ;
- **mener** une ablation de régularisation, **lire** les gradients par couche et **interpréter** des courbes d'entraînement et de validation ;
- **discuter** l'explicabilité, la dérive des données et les biais des décisions automatisées.

> 🎯 **Où tu vas t'en servir**
> - **Mini-projet :** MP4 : ton mini-framework appelle ton `dropout_forward` (20.16), ton `EarlyStopping` (20.17) et ta batchnorm (20.22), puis entraîne le même réseau en PyTorch pour comparer (📦 20.23 et 20.28 en sont la répétition).
> - **Entretien :** « que change `model.eval()` ? » (💼 20.E1), « batchnorm ou layer norm ? » (20.E2), « décris ta boucle d'entraînement » (20.E3), « ton modèle surapprend : que fais-tu ? » (20.E4), « pourquoi les connexions résiduelles ? » (20.E5).
> - **Métier :** la boucle PyTorch est le geste quotidien du ML engineer ; un `model.eval()` oublié ou un `zero_grad()` manquant sont les bugs qu'on cherche en premier dans le code d'un collègue.
> - **Ce que tu sauras montrer :** une librairie NumPy de régularisation identique à PyTorch au milliardième près, et une ablation sur Fashion-MNIST qui dit ce que chaque technique apporte (🔬 20.29).
> - **Si tu n'as que 20 minutes ce soir :** ✏️ 20.3, 🧠 20.Q5, les dix premières flashcards.

## L'essentiel en 10 lignes

1. Le **deep learning** désigne les réseaux de neurones faits d'une pile de couches ; dans l'usage le plus courant, c'est une partie du machine learning. Chaque couche réutilise les résultats de la précédente : l'analyse est **hiérarchique**.
2. Un **tenseur** est un tableau de nombres à $k$ dimensions, toutes « pleines » ; sa **forme** (*shape*) donne la taille de chaque dimension. En PyTorch, il a aussi un **dtype** et un **device** (CPU ou GPU), et la première dimension est celle des exemples du mini-batch.
3. La **couche d'entrée** n'est que la mémoire des données ; la **couche de sortie** contient des neurones, et leur nombre dépend du problème : 1 pour une régression, 1 ou 2 pour un classifieur binaire, $K$ pour $K$ classes. La loss se calcule sur les **logits**.
4. Une couche **dense** (`nn.Linear`) relie chaque neurone à toutes les sorties de la couche précédente ; une activation peut être une couche à part (`nn.ReLU`).
5. Le **dropout** met à zéro chaque activation avec la probabilité $p$, **à chaque passe avant** (pas une fois par epoch), et multiplie les autres par $1/(1-p)$ ; en évaluation, il ne fait rien.
6. La **batchnorm** standardise chaque feature sur le mini-batch, puis applique une échelle $\gamma$ et un décalage $\beta$ **appris** ; elle garde des statistiques glissantes pour l'évaluation. La **layer norm** standardise chaque exemple sur ses features, la même chose en entraînement et en évaluation.
7. Convolution, pooling et couches récurrentes ont leurs chapitres (21 et 22) ; les couches **utilitaires** (flatten, reshape, crop, zero-padding, upsampling, bruit) changent la forme ou les valeurs d'un tenseur sans rien apprendre.
8. En PyTorch, un modèle est un `nn.Module` ; une epoch est une boucle sur les mini-batches d'un `DataLoader` : passe avant, loss, `zero_grad()`, `backward()`, `step()`. `model.train()` et `model.eval()` changent le comportement du dropout et de la batchnorm.
9. Une **connexion résiduelle** calcule $\mathbf{y} = \mathbf{x} + F(\mathbf{x})$ : le gradient garde une voie directe, et un réseau de dizaines de couches s'entraîne.
10. Une explication complète n'est pas forcément **satisfaisante** ; un modèle entraîné sur le passé ne voit pas que le monde change (**dérive**), et ses données peuvent porter des **biais**.

![Le schéma d'une epoch : model.train(), puis pour chaque mini-batch du DataLoader, l'envoi sur l'appareil, la passe avant, la loss sur les logits, zero_grad, backward et step ; puis, après l'epoch, model.eval() et torch.no_grad() pour la validation](figures/boucle.png)

*À regarder : les cinq gestes de chaque mini-batch, toujours dans cet ordre ; tout le chapitre les construit un par un, et le dropout et la batchnorm sont les deux couches que `model.train()` et `model.eval()` font changer de comportement.*

## 20.1 · Pourquoi ce chapitre ? ⏩

Tu as posé, chapitre après chapitre, les briques d'un réseau de neurones : le neurone (ch. 10), la couche dense et son graphe (ch. 16), les activations (ch. 17), la rétropropagation (ch. 18), les optimiseurs (ch. 19). Ce chapitre les assemble en **couches empilées** et prépare la suite, où chaque grande famille de réseaux a son chapitre : convolutions (21), réseaux récurrents (22), autoencodeurs (25), GAN (27).

C'est aussi le moment de passer à **PyTorch**. Jusqu'ici, ta librairie `mylearn` t'a fait écrire toi-même la passe avant, les gradients et la mise à jour : c'était le moyen de les comprendre. À partir d'ici, PyTorch les fait pour toi, des centaines de fois plus vite et sur GPU si tu en as un ; tu sais ce qu'il calcule, parce que tu l'as déjà calculé (le tableau du §20.9 met chaque pièce de ta librairie en face de la sienne).

> 💼 **En entreprise** — PyTorch est le framework de deep learning le plus utilisé dans la recherche et dans une grande partie de l'industrie ; Hugging Face s'appuie surtout sur lui. Savoir écrire et déboguer une boucle d'entraînement PyTorch, avec ses modes `train` et `eval`, est attendu de tout poste de ML engineer ou de data scientist qui touche au deep learning.

## 20.2 · Le deep learning en bref ⏩

Un **réseau profond** est un réseau fait d'une pile de couches, et le **deep learning** consiste à entraîner de tels réseaux sur des données. Le vocabulaire est ambigu : pour la plupart des auteurs, le **machine learning** englobe le deep learning et les autres méthodes (les classifieurs du ch. 13, par exemple) ; pour d'autres, « machine learning » ne désigne que les méthodes **sans** réseaux de neurones. Avant de comparer deux textes ou deux offres d'emploi, vérifie dans quel sens chacun l'emploie.

Ce que la pile apporte, c'est une analyse **hiérarchique** : les premières couches travaillent sur les données brutes, les suivantes sur les résultats des précédentes, donc sur des motifs de plus en plus grands et abstraits. Sur une image, la première couche voit des pixels, une couche moyenne des groupes de pixels, une couche haute des parties d'objets, puis des objets entiers.

Le vocabulaire du schéma : les entrées en bas, les sorties en haut (même quand on dessine le réseau de gauche à droite) ; une couche « plus haute » est plus proche de la sortie. Entre l'entrée et la sortie, les couches **cachées** (*hidden layers*) : on ne les voit pas « de l'extérieur », par les données ou par les prédictions.

![Un réseau dessiné de bas en haut : l'entrée, des pixels, en bas ; trois couches cachées, qui voient des pixels, puis des groupes de pixels, puis des parties d'objets et des objets entiers ; la sortie, la prédiction, en haut](figures/pile_couches.png)

*À regarder : chaque couche ne lit que la couche du dessous ; c'est ainsi que les motifs grandissent d'étage en étage. Le nombre de neurones par couche est arbitraire.*

### 20.2.1 · Les tenseurs ⏩

Un **tenseur** (*tensor*) est une liste de nombres organisée selon un nombre quelconque de dimensions, avec la même longueur dans toutes les lignes d'une même dimension : un vecteur est un tenseur à une dimension, une matrice à deux, un « bloc » à trois. Un tenseur a un **nombre de dimensions** (*ndim*), une **taille** dans chacune, et l'ensemble des tailles forme sa **forme** (*shape*) ; son **nombre d'éléments** est le produit des tailles. Ne confonds pas avec le tenseur des physiciens : ici, « tenseur » n'est qu'un autre nom du tableau multidimensionnel.

Ce sont les tableaux NumPy du ch. 0A. PyTorch leur ajoute deux choses : chaque tenseur vit sur un **appareil** (*device*, le CPU ou un GPU), et il peut garder la trace des calculs qui l'ont produit, pour en calculer les gradients (l'autograd, §20.9).

> 🧮 **Rappel outil — les tenseurs PyTorch** — `torch.tensor([[1.0, 2.0], [3.0, 4.0]])` crée un tenseur de forme `torch.Size([2, 2])` (`.shape`), de type `torch.float32` (`.dtype`) : c'est le type par défaut des réels dans PyTorch, alors que NumPy crée du `float64`. `torch.from_numpy(a)` convertit un tableau NumPy **sans copie** (les deux partagent la même mémoire, et le dtype `float64` est gardé) ; `.numpy()` fait l'inverse, sur CPU seulement (et après `.detach()` si le tenseur garde la trace de ses calculs). `x.float()`, `x.double()`, `x.long()` changent le dtype (les labels d'une classification sont des entiers `int64`) ; `x.to(device)` envoie le tenseur sur un appareil, avec `device = "cuda" if torch.cuda.is_available() else "cpu"`. Les opérations de NumPy existent presque toutes : `x.reshape(...)`, `x.sum(dim=0)` (le paramètre s'appelle `dim` ; `axis` est accepté, mais la documentation écrit `dim`), `x @ W`, la diffusion (*broadcasting*). `x.view(...)` remodèle sans copier, si la mémoire s'y prête ; `x.reshape(...)` copie si besoin.

**Les conventions de forme.** Dans un réseau, la première dimension d'un tenseur est presque toujours celle des **exemples du mini-batch**. Un mini-batch de 64 vecteurs de 20 features a la forme `(64, 20)` ; un mini-batch de 64 images en couleur de 32 × 32 pixels a, dans PyTorch, la forme `(64, 3, 32, 32)` : exemples, canaux (*channels*), hauteur, largeur, l'ordre **NCHW**. Keras et TensorFlow rangent par défaut les canaux en dernier (NHWC) : en copiant un code d'une bibliothèque à l'autre, c'est une source classique d'erreurs de forme.

## 20.3 · Les couches d'entrée et de sortie

La plupart des réseaux ont une seule couche d'entrée et une seule couche de sortie, au début et à la fin de la pile. Elles ne sont pas de même nature.

### 20.3.1 · La couche d'entrée ⏩

En PyTorch, la **couche d'entrée** (*input layer*) n'est pas un objet : c'est le tenseur que tu passes à `model(x)`. Elle ne calcule rien et n'a pas de neurones. Tu n'y penses que pour préparer les données avant la première couche de calcul : les standardiser, les recadrer. Méfie-toi du mot : certains textes l'emploient pour la première couche cachée.

### 20.3.2 · La couche de sortie ⏩

La **couche de sortie** (*output layer*), elle, contient des neurones, et c'est nous qui fixons leur nombre selon le problème :
- une **régression** à une valeur : un neurone, dont la valeur est la prédiction ;
- un **classifieur binaire** : un neurone (sa sortie, passée dans une sigmoïde, est la probabilité d'une classe) ou deux neurones, un par classe ;
- un **classifieur à $K$ classes** : $K$ neurones, un score par classe, et la classe prédite est celle du plus grand score ; une softmax les transforme en probabilités (ch. 17).

PyTorch impose un choix précis pour la loss, celui du ch. 18 : la dernière couche rend des **logits** (les scores bruts, sans softmax), et la loss fait elle-même la softmax ou la sigmoïde, de façon stable.

| Problème | Sorties | Dernière couche | Loss PyTorch | Labels attendus |
|---|---|---|---|---|
| régression (une valeur) | 1 | linéaire | `nn.MSELoss()` | réels, forme `(N, 1)` |
| binaire, un logit | 1 | linéaire | `nn.BCEWithLogitsLoss()` | 0. ou 1., réels, forme `(N, 1)` |
| $K$ classes exclusives | $K$ | linéaire | `nn.CrossEntropyLoss()` | entiers `int64` de 0 à $K - 1$, forme `(N,)` (ou des probabilités par classe, forme `(N, K)`) |
| plusieurs labels par exemple | $K$ | linéaire | `nn.BCEWithLogitsLoss()` | 0. ou 1. par label, forme `(N, K)` |

> ⚠️ **Piège classique — une softmax avant `CrossEntropyLoss`** — `nn.CrossEntropyLoss` attend des **logits** et applique elle-même `log_softmax` ; lui donner des probabilités (une `nn.Softmax` en dernière couche) fait une softmax de trop : l'entraînement marche encore, mais moins bien, et les gradients s'écrasent. Pour afficher des probabilités, applique `torch.softmax(logits, dim=1)` **après** le modèle, au moment de prédire.

## 20.4 · Un tour d'horizon des couches

La plupart des couches ont des paramètres optionnels, avec des valeurs par défaut raisonnables ; dans PyTorch, chacune est une classe de `torch.nn` qu'on empile. Les sections suivantes détaillent les quatre couches que tu programmes ou que tu règles toi-même (dense, activation, dropout, batchnorm) ; les autres tiennent dans le tableau du §20.4.5.

> 🕰️ **Mise à jour (2026) — de Keras à PyTorch** — **En 2018 :** les tours d'horizon des couches suivaient l'API de Keras de l'époque (`Dense`, `Dropout`, `BatchNormalization`, `Conv2D`…), qui ne tourne plus telle quelle. · **Aujourd'hui :** Keras 3 est un framework **multi-backend** (JAX, TensorFlow ou PyTorch en dessous) ; le workbook utilise PyTorch, où l'on écrit soi-même la boucle d'entraînement. Les couches sont les mêmes sous d'autres noms (`Dense` ↔ `nn.Linear`, `Conv2D` ↔ `nn.Conv2d`, `Flatten` ↔ `nn.Flatten`). · **Faut-il quand même l'apprendre ?** Oui : un code Keras se traduit en PyTorch couche par couche. · *Source :* [Introducing Keras 3.0](https://keras.io/keras_3/), [documentation de `torch.nn`](https://docs.pytorch.org/docs/2.11/nn.html)

### 20.4.1 · La couche dense ⏩

Une **couche dense** (*fully-connected layer*, FC) est un ensemble de neurones qui reçoivent chacun **toutes** les sorties de la couche précédente : c'est la couche du ch. 16, $\mathbf{z} = \mathbf{x}\mathbf{W} + \mathbf{b}$. Entre une couche de $n_{in}$ neurones et une couche dense de $n_{out}$ neurones, il y a $n_{in} \times n_{out}$ connexions, donc autant de poids, plus $n_{out}$ biais. Un réseau fait seulement de couches denses est un **perceptron multicouche** (MLP).

En PyTorch, c'est `nn.Linear(n_in, n_out)`. Deux différences avec `mylearn` : sa matrice `weight` a la forme `(n_out, n_in)` (la transposée de ton `W`), et elle calcule $\mathbf{x}\mathbf{W}^\top + \mathbf{b}$ ; ses poids partent d'une loi uniforme sur $\pm 1/\sqrt{n_{in}}$ (PyTorch l'obtient avec `kaiming_uniform_`, mais sa variance, $1/(3n_{in})$, est six fois plus petite que celle de He, ch. 16).

### 20.4.2 · Les fonctions d'activation ⏩

On peut donner une activation à une couche, ou la placer dans une **couche d'activation** à part, juste après une couche de neurones sans activation : le résultat est le même, mais les deux étapes se voient. En PyTorch, `nn.Linear` n'a pas d'argument d'activation : on ajoute une couche `nn.ReLU()` après elle (`nn.Linear(784, 256), nn.ReLU()`), ou l'on appelle `torch.relu` dans la méthode `forward` (§20.9). Un classifieur se termine par une couche dense à $K$ sorties ; la softmax est dans la loss (§20.3.2), pas dans le modèle.

### 20.4.3 · Le dropout ⏩

Le ch. 9 a appelé **régularisation** les techniques qui repoussent l'overfitting ; le **dropout** (N. Srivastava et coll., 2014) en est une. Une couche de dropout ne contient pas de neurones : pendant l'entraînement, elle **coupe** une partie des neurones de la couche précédente, choisis au hasard, qui ne participent alors ni au calcul ni à la mise à jour. Son paramètre $p$ est la proportion de neurones coupés, souvent 20 % à 50 %. En prédiction, le dropout ne fait rien.

L'idée : empêcher un neurone de se **spécialiser** sur un détail des données d'entraînement. Puisque n'importe quel neurone peut disparaître à tout moment, les autres doivent apprendre à se passer de lui, et l'information se répartit entre plusieurs neurones : le réseau apprend des features plus robustes.

> ✋ **Arrête-toi — une activation sous dropout** — Un neurone sort 3. Le dropout le coupe avec la probabilité $p = 0{,}25$ et, s'il le garde, multiplie sa sortie par $1/(1 - p)$. Quelles valeurs peut recevoir la couche suivante, et que reçoit-elle **en moyenne** ?
> Écris ta réponse avant de lire la suite.
>
> <details><summary>Réponse</summary>
>
> 0 (une fois sur quatre) ou $3/0{,}75 = 4$ (trois fois sur quatre) ; en moyenne $0{,}75 \times 4 = 3$, la sortie sans dropout. C'est tout l'intérêt du facteur : l'espérance ne change pas.
>
> </details>

![Trois copies du même réseau 3-6-6-2, une par exemple d'un mini-batch : à chaque passe avant d'entraînement, d'autres neurones cachés sont coupés (en gris), différents pour chaque exemple ; sous chaque copie, les six activations de la première couche cachée, coupées ou doublées, et leur somme, dont la moyenne sur les passes revient vers la somme sans dropout ; à la dernière image, model.eval() : plus rien n'est coupé](figures/anim_dropout.gif)

*Regarde les croix grises : elles changent à chaque passe et d'un exemple à l'autre, et les barres pleines (0 ou le double du contour) donnent en moyenne la somme sans dropout. — [version fixe](figures/anim_dropout.png) · [pas à pas](figures/anim_dropout_pas.png) · à ton rythme dans le notebook (cellule 🎞️)*

**La version qu'utilisent les bibliothèques** est le **dropout inversé** (*inverted dropout*). Pour chaque activation $a_i$, on tire un masque $m_i$ qui vaut 1 avec la probabilité $1 - p$ et 0 avec la probabilité $p$ (une variable de Bernoulli, ch. 2), puis :

$$\tilde a_i = \frac{a_i \cdot m_i}{1 - p}, \qquad \mathbb{E}[\tilde a_i] = \frac{a_i \cdot (1 - p)}{1 - p} = a_i .$$

La division par $1 - p$ garde l'**espérance** de chaque activation : la couche suivante reçoit en moyenne ce qu'elle recevrait sans dropout, et rien n'est à corriger en évaluation, où le dropout est l'identité. (L'article d'origine ne divisait pas par $1 - p$ pendant l'entraînement, et multipliait les poids par $1 - p$ au test ; ∂ 20.5 compare les deux.) Dans la passe arrière, le gradient passe par le **même** masque : $\partial L/\partial a_i = m_i/(1-p) \cdot \partial L/\partial \tilde a_i$.

> ⚠️ **Piège classique — un tirage par epoch** — On lit parfois que le dropout tire les neurones coupés « au début de chaque epoch » et les rétablit à la fin. Les bibliothèques, et l'article de Srivastava et coll., tirent un **nouveau masque à chaque passe avant**, donc à chaque mini-batch, et indépendamment pour chaque exemple du mini-batch (l'animation) : sur une epoch de 1 000 mini-batches, chaque neurone est coupé environ $1\ 000 \cdot p$ fois. Un masque calculé une fois et réutilisé est un bug.

> 🕰️ **Mise à jour (2026) — le dropout aujourd'hui** — **En 2018 :** une couche qui coupe des neurones, partout. · **Aujourd'hui :** `nn.Dropout(p)` tire ses zéros « indépendamment à chaque passe avant », multiplie les autres valeurs par $1/(1-p)$ en entraînement, et calcule l'identité après `model.eval()`. Il reste courant dans les MLP et les Transformers (0,1 dans BERT et GPT-2), a presque disparu des réseaux de convolution qui ont une batchnorm, et beaucoup de grands modèles de langage n'en utilisent pas pendant leur préentraînement. · **Faut-il quand même l'apprendre ?** Oui : une question d'entretien classique, surtout sur `model.eval()`. · *Source :* [documentation de `torch.nn.Dropout`](https://docs.pytorch.org/docs/2.11/generated/torch.nn.Dropout.html)

<details>
<summary>Le dropout dans les grands modèles, en détail (≈ 1 min)</summary>

PaLM (Chowdhery et coll., 2022, §5) est « entraîné sans dropout » ; l'article de LLaMA n'en mentionne aucun ; Liu et coll. (« Drop Dropout on Single-Epoch Language Model Pretraining », 2025) montrent qu'en une seule passe sur d'immenses données, le dropout n'apporte rien au préentraînement. L'overfitting, que le dropout combat, demande de voir plusieurs fois les mêmes exemples. Sources : [Srivastava et coll., JMLR 2014](https://jmlr.org/papers/v15/srivastava14a.html), [Chowdhery et coll., « PaLM »](https://arxiv.org/abs/2204.02311), [Liu et coll. (2025)](https://arxiv.org/abs/2505.24788).

</details>

### 20.4.4 · La batchnorm ⏩

La **batchnorm** (*batch normalization*, S. Ioffe et C. Szegedy, 2015) modifie les valeurs qui sortent d'une couche de calcul. Son intuition : s'il est bon de **standardiser** les données d'entrée (ch. 12), pourquoi ne pas standardiser aussi les valeurs à l'intérieur du réseau ? Pour chaque feature, la couche calcule la moyenne et la variance sur les exemples du **mini-batch** (d'où le « batch » du nom), puis ramène la feature à une moyenne de 0 et un écart-type de 1. On la place souvent entre une couche dense sans activation et sa ReLU.

> ✋ **Arrête-toi — standardiser une colonne** — Dans un mini-batch de quatre exemples, une feature vaut 2, 4, 4 et 10. Standardise-la (moyenne et variance **sur ces quatre valeurs**, la variance divisée par 4). Que deviennent les quatre valeurs ?
> Écris ta réponse avant de lire la suite.
>
> <details><summary>Réponse</summary>
>
> Moyenne 5, écarts −3, −1, −1, 5, variance $(9 + 1 + 1 + 25)/4 = 9$, écart-type 3 : $-1$, $-\tfrac13$, $-\tfrac13$, $\tfrac53$. C'est la troisième colonne du tableau ci-dessous.
>
> </details>

Le calcul complet de la couche, sur cette colonne, avec $\gamma = 2$ et $\beta = 1$ :

| Valeur $x_i$ | Centrée $x_i - \mu$ ($\mu = 5$) | Réduite $\hat x_i$ ($\sigma = 3$) | Sortie $y_i = \gamma\hat x_i + \beta$ |
|---|---|---|---|
| 2 | −3 | −1 | −1 |
| 4 | −1 | $-\tfrac13$ | $\tfrac13$ |
| 4 | −1 | $-\tfrac13$ | $\tfrac13$ |
| 10 | 5 | $\tfrac53$ | $\tfrac{13}{3}$ |

Les sorties ont pour moyenne $\beta = 1$ et pour écart-type $\gamma = 2$ : la couche standardise, puis **rend** une échelle et un centre, que le réseau apprend.

**Les formules des bibliothèques.** Pour une feature $j$ et un mini-batch de $m$ exemples, avec la moyenne $\mu_j$ et la variance **biaisée** $\sigma_j^2 = \frac1m\sum_i (x_{ij} - \mu_j)^2$ :

$$\hat x_{ij} = \frac{x_{ij} - \mu_j}{\sqrt{\sigma_j^2 + \epsilon}}, \qquad y_{ij} = \gamma_j \cdot \hat x_{ij} + \beta_j .$$

$\epsilon$ (`eps`, $10^{-5}$ par défaut dans PyTorch) évite une division par zéro. $\gamma_j$ et $\beta_j$ sont des **paramètres appris** par la rétropropagation, comme des poids : ils rendent au réseau la liberté de choisir l'échelle et la moyenne de chaque feature (avec $\gamma_j = \sqrt{\sigma_j^2 + \epsilon}$ et $\beta_j = \mu_j$, il peut même annuler la normalisation). Une couche de 64 features a donc 128 paramètres. Pour des images, `nn.BatchNorm2d` normalise **chaque canal** sur les exemples **et** sur tous les pixels : les statistiques portent sur tous les axes sauf celui des canaux.

**Entraînement et évaluation.** En évaluation, on ne veut pas que la prédiction d'une image dépende des autres images du mini-batch (ni qu'il faille un mini-batch). La couche tient donc à jour, pendant l'entraînement, une **moyenne mobile exponentielle** (ch. 19) des statistiques de chaque feature :

$$\mu^{\text{run}} \leftarrow (1 - \rho) \cdot \mu^{\text{run}} + \rho \cdot \mu_j, \qquad \sigma^{2,\text{run}} \leftarrow (1 - \rho) \cdot \sigma^{2,\text{run}} + \rho \cdot \tfrac{n}{n-1} \cdot \sigma_j^2,$$

où $\rho$ est le `momentum` de PyTorch (0,1 par défaut ; rien à voir avec le momentum des optimiseurs) et $n$ le nombre de valeurs par feature ($m$ pour une couche dense, $N \times H \times W$ pour une image) ; la variance glissante utilise la version **non biaisée** (le facteur $\frac{n}{n-1}$ : $n$ pour normaliser, $n - 1$ pour estimer, ch. 2 ; NumPy divise par $n$ par défaut, `torch.var` par $n - 1$). En évaluation, la couche normalise avec ces statistiques glissantes, fixes. C'est pourquoi `model.train()` et `model.eval()` changent le comportement d'un réseau qui contient une batchnorm.

> ✋ **Arrête-toi — un mini-batch d'un seul exemple** — En entraînement, `nn.BatchNorm1d` reçoit un mini-batch d'**un** exemple. Que vaut $\hat x$ pour chaque feature, et que sort la couche, quelle que soit l'entrée ?
> Écris ta réponse avant de lire la suite.
>
> <details><summary>Réponse</summary>
>
> La moyenne est l'exemple lui-même : $x - \mu = 0$, donc $\hat x = 0$ et la sortie vaut $\beta$, quelle que soit l'entrée. La couche efface tout ; PyTorch refuse (`Expected more than 1 value per channel`). En évaluation, les statistiques glissantes rendent un exemple seul possible ; la layer norm (§20.4.8), elle, ne dépend jamais du mini-batch.
>
> </details>

> ⚠️ **Piège classique — une couche « sans paramètres », qui « régularise »** — On présente parfois la batchnorm comme une normalisation sans paramètres ni réglages, et comme une régularisation. Elle a deux vecteurs de **paramètres appris**, $\gamma$ et $\beta$, deux vecteurs de **statistiques glissantes** et deux réglages (`momentum` et `eps`). Son effet régularisant existe (les statistiques d'un mini-batch ajoutent du bruit), mais il est faible ; son intérêt principal est de **faciliter l'optimisation** : des learning rates plus grands, un entraînement plus rapide. Et elle ne divise pas toutes les sorties par un même nombre : elle standardise **chaque feature** avec ses propres statistiques.

> 🕰️ **Mise à jour (2026) — la batchnorm et ses cousines** — **En 2018 :** une normalisation expliquée par le « décalage de covariables interne ». · **Aujourd'hui :** cette explication est contestée : S. Santurkar et coll. (2018) montrent que la batchnorm rend surtout le paysage de la loss plus **lisse** et ses gradients plus prévisibles. Les Transformers lui préfèrent la **layer norm** (§20.4.8), indépendante du mini-batch, ou sa version simplifiée **RMSNorm** (`nn.RMSNorm`), celle de LLaMA. · **Faut-il quand même l'apprendre ?** Oui : elle reste au cœur des réseaux de convolution (ResNet), et la différence avec la layer norm est une question d'entretien fréquente. · *Source :* [Santurkar et coll., NeurIPS 2018](https://arxiv.org/abs/1805.11604), [documentation de `torch.nn.BatchNorm1d`](https://docs.pytorch.org/docs/2.11/generated/torch.nn.BatchNorm1d.html)

> ⚠️ **Piège classique — le momentum de Keras** — Keras a aussi un `momentum` de batchnorm, mais dans l'autre sens : `BatchNormalization(momentum=0.99)` garde 99 % de l'ancienne statistique, comme `nn.BatchNorm1d(momentum=0.01)` de PyTorch. En traduisant un code, convertis $\rho \leftrightarrow 1 - \rho$.

🎛️ Le notebook a une manipulation, juste avant 🔨 20.22 : un mini-batch de 1 à 64 exemples, sa batchnorm et sa layer norm côte à côte, en mode `train` ou `eval`, avec les statistiques glissantes après un nombre de pas que tu choisis. Cherche le réglage où la batchnorm refuse, et celui où ton exemple sort à peine normalisé.

### 20.4.5 à 20.4.7 · Convolution, pooling, couches récurrentes : le tableau des couches

La convolution, le pooling et les couches récurrentes ont leurs chapitres (21 et 22) ; ici, il te suffit de savoir ce qu'ils font à la **forme** d'un tenseur et s'ils ont des paramètres. Une **convolution** fait glisser sur l'image un petit **filtre** (*kernel*) de $k \times k$ poids, qui cherche un motif (un bord, une texture) **partout** ; une couche de $C_{out}$ filtres sur $C_{in}$ canaux a $(k^2 C_{in} + 1) \cdot C_{out}$ paramètres, quelle que soit la taille de l'image (32 filtres 5 × 5 sur une image en couleur : $(25 \times 3 + 1) \times 32 = 2\ 432$). Un **pooling** découpe l'image en blocs $k \times k$ et garde de chacun le maximum ou la moyenne : une image $H \times W$ devient $\lfloor H/k \rfloor \times \lfloor W/k \rfloor$, un bloc incomplet au bord est perdu. Une **cellule récurrente** garde un état qu'elle met à jour à chaque élément d'une séquence : une **mémoire**, que la couche dense n'a pas. Faux ami : la **récurrence** (répéter la même opération à chaque pas de temps) n'est pas la **récursion** (une fonction qui s'appelle elle-même).

| Couche | En PyTorch | Ce qu'elle fait à la forme | Paramètres appris | Chapitre |
|---|---|---|---|---|
| dense | `nn.Linear(n_in, n_out)` | `(N, n_in)` → `(N, n_out)` | oui, $n_{in} n_{out} + n_{out}$ | 16, 20 |
| convolution | `nn.Conv2d(C_in, C_out, k, padding=…)` | `(N, C_in, H, W)` → `(N, C_out, H′, W′)` ; avec `padding=(k − 1)/2` (k impair, stride 1), $H′ = H$ | oui, $(k^2 C_{in} + 1) C_{out}$ | 21 |
| pooling | `nn.MaxPool2d(k)`, `nn.AvgPool2d(k)` | $H \times W$ → $\lfloor H/k \rfloor \times \lfloor W/k \rfloor$, canaux inchangés | non | 21 |
| récurrente | `nn.RNN`, `nn.LSTM`, `nn.GRU` | une séquence `(N, L, D)` → `(N, L, H)` (avec `batch_first=True`) | oui | 22 |
| flatten | `nn.Flatten()` (`start_dim=1`) | tout sauf l'axe 0 mis à plat | non | 20 |
| reshape | `x.reshape(...)`, `nn.Unflatten` | au choix, même nombre d'éléments | non | 20 |
| cropping | une tranche `x[..., a:b, c:d]` | plus petite | non | 20 |
| zero-padding | `nn.ZeroPad2d(k)` | $H \times W$ → $(H + 2k) \times (W + 2k)$ | non | 20, 21 |
| upsampling | `nn.Upsample(scale_factor=s)` (répétition par défaut) | $H \times W$ → $sH \times sW$ | non | 21, 27 |
| bruit | `x + sigma * torch.randn_like(x)` dans `forward`, si `self.training` | inchangée (rien en évaluation) | non | 20 |
| dropout | `nn.Dropout(p)` | inchangée | non | 20 |
| batchnorm, layer norm | `nn.BatchNorm1d`, `nn.BatchNorm2d`, `nn.LayerNorm` | inchangée | oui ($\gamma$, $\beta$) | 20 |

<details>
<summary>Le pooling aujourd'hui, et les couches récurrentes après 2017 (≈ 1 min)</summary>

Le pooling est en perte de vitesse : beaucoup d'architectures réduisent l'image par des **convolutions de stride 2** (ch. 21) et terminent par un **pooling moyen global** (*global average pooling*), qui résume chaque canal par une seule valeur avant la couche dense de sortie (ResNet, ConvNeXt) ; le max pooling survit au tout début de ResNet. Les réseaux récurrents ont dominé le traitement du langage jusqu'en 2017 ; les **Transformers**, fondés sur l'attention, les ont remplacés pour le texte (bonus B3), et les RNN restent utiles sur des séries temporelles légères (ch. 22). Sources : [documentation de `torchvision.models`](https://docs.pytorch.org/vision/0.26/models.html), [He et coll., « Deep Residual Learning »](https://arxiv.org/abs/1512.03385).

</details>

### 20.4.8 · Les couches utilitaires et la layer norm ⏩

Les **couches utilitaires** sont des transformations sans neurones que l'on empile comme des couches par commodité (les lignes « flatten » à « bruit » du tableau) : une couche de **bruit** ajoute des valeurs aléatoires aux données qui la traversent, encore une régularisation, active seulement pendant l'entraînement ; un **aplatissement** (*flatten*) met un tenseur à plat, par exemple à la sortie des convolutions, avant les couches denses ; un **recadrage** (*cropping*) garde une zone rectangulaire de l'image ; un **zero-padding** ajoute $k$ rangées de zéros tout autour ; un **suréchantillonnage** (*upsampling*) répète chaque valeur $s \times s$ fois (en taille seulement, c'est la réciproque d'un pooling).

> ⚠️ **Piège classique — `torch.flatten` et `nn.Flatten`** — La fonction `torch.flatten(x)` met **tout** à plat, la dimension des exemples comprise ; la couche `nn.Flatten()` garde la première dimension (`start_dim=1`). Dans un modèle, c'est presque toujours la seconde qu'il faut : sinon, le mini-batch entier devient un seul vecteur, et la couche dense suivante plante (ou, pire, ne plante pas).

**La layer norm.** Parmi les normalisations, celle qui est devenue la plus utilisée est la **layer norm** (*layer normalization*, J. Ba, J. Kiros et G. Hinton, 2016). Elle applique la même formule que la batchnorm, mais calcule la moyenne et la variance **sur les features de chaque exemple**, et non sur les exemples de chaque feature :

![Deux grilles de 6 exemples par 8 features : pour la batchnorm, une colonne entière est colorée (une feature, sur tous les exemples du mini-batch) ; pour la layer norm, une ligne entière (un exemple, sur toutes ses features)](figures/normalisations.png)

*À regarder : la batchnorm partage ses statistiques le long d'une colonne (tout le mini-batch), la layer norm le long d'une ligne (un exemple seul).*

$$\hat x_{ij} = \frac{x_{ij} - \mu_i}{\sqrt{\sigma_i^2 + \epsilon}}, \qquad \mu_i = \frac1D\sum_j x_{ij},\quad \sigma_i^2 = \frac1D\sum_j (x_{ij} - \mu_i)^2, \qquad y_{ij} = \gamma_j \cdot \hat x_{ij} + \beta_j .$$

Chaque exemple est normalisé seul : la couche ne dépend pas des autres exemples du mini-batch, n'a pas de statistiques glissantes, et fait **le même calcul en entraînement et en évaluation**, même sur un seul exemple. C'est la normalisation des Transformers, souvent utilisée aussi dans les réseaux récurrents. En PyTorch : `nn.LayerNorm(D)`.

## 20.5 · Le résumé des couches ⏩

Une règle à retenir du tableau : seules les couches de **calcul** (dense, convolution, récurrente) et les **normalisations** ont des paramètres appris ; le dropout, le pooling, les activations (sauf la PReLU, dont la pente est apprise, ch. 17) et les couches utilitaires n'en ont pas, et ne changent rien au nombre de paramètres d'un réseau. Un réseau se décrit par la liste de ses couches, comme PyTorch l'affiche (`print(model)`) ; 🔮 20.14 te fera prédire l'effet de quelques couches utilitaires sur la forme d'un tenseur.

## 20.6 · Quelques exemples ⏩

Construire un réseau avec une bibliothèque, c'est souvent nommer ses couches dans l'ordre, avec leurs paramètres : deux petits réseaux denses à ReLU, 2-2-2 et 2-4-3-2, que 📦 20.18 te fera écrire en PyTorch, puis un réseau célèbre, **VGG16** (K. Simonyan et A. Zisserman, 2014) : 13 couches de convolution 3 × 3 regroupées en 5 blocs, chacun suivi d'un max pooling 2 × 2, puis un aplatissement et 3 couches denses, et une softmax sur **1 000 classes** d'ImageNet. Ses 16 couches de calcul lui donnent son nom, et environ **138 millions** de paramètres (✏️ 20.6, facultatif, te les fait compter). Son architecture tient sur une figure, sans astuce cachée : ce sont ses poids, longs à apprendre, qui ont de la valeur.

Un tel réseau ne connaît que ses 1 000 noms : devant un objet hors de ses classes (une truelle, une tache d'encre), il répond quand même par l'un d'eux, parfois avec assurance. 🔮 20.26 te fera prédire ce que fait un modèle moderne dans cette situation, avant de le mesurer.

> ⚠️ **Piège classique — top-5 n'est pas l'accuracy** — Les « 7,3 % d'erreur » de VGG à ILSVRC 2014 sont une erreur **top-5** : la bonne classe figurait parmi les 5 classes les plus probables 92,7 % du temps, et ce chiffre est celui d'un **ensemble** de sept réseaux. Un VGG16 seul (poids de torchvision) fait 90,4 % en top-5, et sa réponse la plus probable, le top-1, n'est juste que 71,6 % du temps. Avant de citer une accuracy, demande laquelle.

> 🕰️ **Mise à jour (2026) — VGG16 et ses successeurs** — **En 2018 :** VGG16 était l'exemple phare d'un réseau profond. · **Aujourd'hui :** il est dépassé, en accuracy comme en coût : 528 Mio de poids pour 71,6 % top-1, quand **ResNet-18** fait 69,8 % avec 45 Mio et des modèles récents (ConvNeXt, Vision Transformers) dépassent 85 %. On télécharge ces modèles **pré-entraînés** (`torchvision.models.resnet18(weights="DEFAULT")`) et on les adapte (bonus B1). · **Faut-il quand même l'apprendre ?** Pour l'architecture, la plus lisible de toutes, oui ; le ch. 21 la reprend. · *Source :* [documentation de `torchvision.models`](https://docs.pytorch.org/vision/0.26/models.html)

## 20.7 · Construire un réseau profond ⏩

La démarche ne surprendra pas un lecteur des ch. 8, 12 et 15 :
1. **regarder les données** : leur nombre, leurs features, leurs plages, leurs valeurs aberrantes, des graphiques et des statistiques ;
2. **les préparer** : one-hot pour les catégories, éventuellement une PCA, et presque toujours une **standardisation** (ch. 12) ;
3. **choisir l'architecture** : la suite des couches, en s'aidant de l'expérience et de petits essais sur un sous-ensemble des données ;
4. **régler les paramètres des couches**, puis les **hyperparamètres** de l'ensemble, dont le plus important est le **learning rate** (ch. 18 et 19) ;
5. **entraîner et évaluer sur la validation** (le test ne sert qu'une fois, à la fin, ch. 8), puis, presque toujours, recommencer : essayer, mesurer, ajuster.

Il n'existe pas de recette garantie : on s'inspire des architectures publiées pour des problèmes voisins, des compétitions et des poids partagés par d'autres. Un **modèle**, c'est l'architecture **et** ses poids appris ; c'est une représentation utile de ce qu'on veut apprendre, pas la chose elle-même.

### 20.7.1 · Par où commencer ? ⏩

Combien de couches, combien de neurones par couche ? Trop petit, le réseau n'apprend pas le problème ; trop grand, il surapprend et coûte du temps de calcul pour rien. Les noms usuels : un réseau fait surtout de couches denses est un **MLP**, surtout de convolutions un **CNN** (*convnet*), surtout de couches récurrentes un **RNN**.

Une démarche pratique : commencer **petit** et faire d'abord overfitter le réseau sur quelques centaines d'exemples (s'il n'y arrive pas, il y a un bug ou un learning rate mal réglé, ch. 18), puis grossir jusqu'à ce que l'erreur d'entraînement soit assez basse, et seulement ensuite régulariser pour faire baisser l'erreur de validation (§20.10).

## 20.8 · Interpréter les résultats ⏩

Peut-on expliquer pourquoi un réseau prend une décision ? Prends une banque qui accorde des prêts. Un score qui ajoute ou retire des points selon chaque élément du dossier, puis accorde le prêt s'il est positif, est un perceptron : on sait dire pourquoi il refuse. Si cinq agents évaluent le dossier chacun à sa manière et qu'un directeur pondère leurs avis, c'est un réseau à deux couches ; si des superviseurs s'intercalent entre les agents et le directeur, trois couches. Les superviseurs ne voient plus le dossier, seulement les avis des agents : chaque couche cherche des régularités dans les décisions de la précédente, c'est l'**apprentissage hiérarchique** du §20.2. Le système peut devenir très précis ; mais plus il a de couches, plus il est difficile de dire **pourquoi** il a refusé un dossier.

### 20.8.1 · Une explication satisfaisante ⏩

Même si la banque montre **tous** ses calculs, neurone par neurone (l'**explicabilité** complète, le contraire d'une **boîte noire**), l'explication peut être inutile : « les gens qui portent des chaussettes bleues et viennent un mercredi remboursent mal » est peut-être vrai statistiquement, et inacceptable comme raison. Une explication **complète** n'est pas forcément **satisfaisante** : pour l'être, elle doit nommer les facteurs décisifs, dire pourquoi chacun est légitime, et montrer ce qui changerait la décision. Deux autres dangers : la **dérive** (*drift*) d'un modèle entraîné dans un monde qui a changé, aggravée par un **biais de sélection** (la banque n'observe jamais si les dossiers refusés auraient remboursé), et les **biais** de données qui reflètent des discriminations passées. ⚖️ 20.11 te fait instruire un tel cas, et le bonus B6 donne les outils (SHAP, Grad-CAM, explications contrefactuelles).

> 🕰️ **Mise à jour (2026) — explicabilité et régulation** — **En 2018 :** l'explicabilité était difficile, les techniques progressaient, il fallait rester vigilant. · **Aujourd'hui :** le droit s'en est saisi. Le RGPD (art. 22) encadre les décisions **fondées exclusivement** sur un traitement automatisé, et l'AI Act (règlement 2024/1689) classe l'évaluation de la **solvabilité** des personnes parmi les systèmes **à haut risque** (annexe III), avec un droit à des « explications claires et pertinentes » (art. 86). · **Faut-il quand même l'apprendre ?** Oui : sur le crédit, l'assurance, l'emploi ou la santé, il faut savoir expliquer, documenter un modèle et mesurer ses biais. · *Source :* [règlement (UE) 2024/1689 (EUR-Lex)](https://eur-lex.europa.eu/eli/reg/2024/1689/oj)

<details>
<summary>Régulation et physiognomonie, en détail (≈ 2 min)</summary>

La Cour de justice de l'Union européenne a jugé, dans l'arrêt SCHUFA (C-634/21, 7 décembre 2023), qu'un score de crédit calculé automatiquement peut être une décision fondée exclusivement sur un traitement automatisé quand le prêteur s'y fie de façon déterminante. L'AI Act impose aux systèmes à haut risque gestion des risques, qualité des données, documentation et contrôle humain ; le règlement « omnibus numérique » (2026/1744) a repoussé l'application de ces obligations au 2 décembre 2027. Sources : [considérant 58 de l'AI Act](https://artificialintelligenceact.eu/recital/58/), [CJUE, C-634/21](https://curia.europa.eu/juris/liste.jsf?num=C-634/21), [Cuatrecasas, « Digital Omnibus on AI has been published »](https://www.cuatrecasas.com/en/spain/intellectual-property/art/digital-omnibus-ai-has-been-published).

Des études ont prétendu déduire la criminalité ou l'orientation sexuelle d'une photo de visage ; elles ont été vivement critiquées, sur leur méthode comme sur leur principe (B. Agüera y Arcas et coll. réfutent la première). Retiens-les comme des exemples de ce qu'il ne faut pas faire, pas comme une capacité des réseaux.

Dans un domaine régulé, on garde une trace de tout : la version des données, le code, les hyperparamètres, les graines, les métriques par sous-groupe, et une fiche du modèle (*model card*, M. Mitchell et coll., 2019) qui dit pour quoi il a été conçu, sur quelles données, et où il ne faut pas l'utiliser ; on surveille la dérive en production en comparant la distribution des entrées et des prédictions à celle de l'entraînement.

</details>

## 20.9 · PyTorch en pratique

Voici les cinq objets PyTorch que le notebook te fait écrire, dans l'ordre où tu en auras besoin ; chacun remplace une pièce de ta librairie.

**1. L'autograd.** Un tenseur créé avec `requires_grad=True` est une **feuille** du graphe de calcul : chaque opération faite avec lui est enregistrée, comme les `Value` de ton micro-autograd (ch. 18). `loss.backward()` remonte le graphe et **ajoute** à `w.grad` le gradient de `loss` par rapport à chaque feuille `w`.

> ✋ **Arrête-toi — deux `backward()` de suite** — `w = torch.tensor(3.0, requires_grad=True)`, puis deux fois de suite : `loss = w ** 2` et `loss.backward()`, sans rien d'autre. Que vaut `w.grad` ?
> Écris ta réponse avant de lire la suite.
>
> <details><summary>Réponse</summary>
>
> 12 : chaque `backward()` **ajoute** $2w = 6$ au gradient déjà présent. D'où le `optimizer.zero_grad()` avant chaque passe arrière d'une boucle.
>
> </details>

`with torch.no_grad():` désactive l'enregistrement (pour mesurer, ou pour modifier des poids à la main), et `t.detach()` donne une version du tenseur sortie du graphe.

**2. `nn.Module`.** Un modèle est une classe qui hérite de `nn.Module` (0A, héritage). Son `__init__` appelle `super().__init__()`, puis crée ses couches comme **attributs** ; sa méthode `forward(x)` décrit la passe avant. On appelle `model(x)`, jamais `model.forward(x)` : `__call__` fait des choses en plus (il exécute les *hooks*, des fonctions qu'on peut accrocher à un module). Toute couche rangée en attribut est enregistrée : `model.parameters()` les parcourt toutes (c'est ce qu'on donne à l'optimiseur), `sum(p.numel() for p in model.parameters())` compte les paramètres. Pour une simple pile, `nn.Sequential(nn.Linear(784, 128), nn.ReLU(), nn.Linear(128, 10))` suffit.

```python
class MLP(nn.Module):
    def __init__(self, n_in, n_hidden, n_out, p=0.2):
        super().__init__()
        self.hidden = nn.Linear(n_in, n_hidden)
        self.drop = nn.Dropout(p)
        self.out = nn.Linear(n_hidden, n_out)

    def forward(self, x):
        return self.out(self.drop(torch.relu(self.hidden(x))))   # the logits
```

**3. `Dataset` et `DataLoader`.** Un `Dataset` est un objet qui sait sa longueur (`__len__`) et rend l'exemple numéro `i` (`__getitem__`), sous la forme d'un couple `(x, y)` ; `TensorDataset(X, y)` en fait un à partir de deux tenseurs. Un `DataLoader(dataset, batch_size=64, shuffle=True)` le découpe en mini-batches, mélangés à chaque epoch : c'est ton `iterate_minibatches` du ch. 0A, en plus général (il empile les exemples, peut charger en parallèle, et prend un générateur pour un mélange reproductible).

**4. La boucle d'entraînement.** Une epoch, c'est une boucle sur les mini-batches ; chaque mini-batch fait cinq gestes, toujours dans le même ordre : la passe avant, la loss, `optimizer.zero_grad()`, `loss.backward()`, `optimizer.step()` (la carte du chapitre). Avant la boucle, `model.train()` ; pour mesurer la validation, `model.eval()` et `torch.no_grad()`, puis `model.train()` de nouveau. Le modèle et les données doivent être sur le **même appareil** : `model.to(device)` une fois, `X.to(device)` à chaque mini-batch. La boucle n'est pas cachée dans une méthode `fit` : on y met ce qu'on veut (un planning, du clipping, des mesures, comme les normes des gradients par couche de 🔬 20.32).

**5. Sauvegarder.** `model.state_dict()` est un dictionnaire de tous les paramètres **et** des buffers (les statistiques glissantes d'une batchnorm) ; on le sauvegarde avec `torch.save(model.state_dict(), "model.pt")` et on le recharge dans un modèle de même architecture avec `model.load_state_dict(torch.load("model.pt"))`. Pour reprendre un entraînement, il faut aussi l'état de l'**optimiseur** (ses moyennes mobiles, ch. 19), l'epoch et l'état des générateurs aléatoires : c'est un **checkpoint**. Depuis PyTorch 2.6, `torch.load` ne lit par défaut que des tenseurs et des types simples (`weights_only=True`), par sécurité : un fichier `.pt` peut contenir du code Python.

**Ta librairie en face de PyTorch.** Tout ce que fait une boucle PyTorch, tu l'as déjà écrit :

| Ce que tu as écrit | Dans PyTorch | Ce qui change |
|---|---|---|
| `init_mlp(sizes, rng=...)` (ch. 16) : une liste de `(W, b)` | `nn.Sequential(nn.Linear(…), nn.ReLU(), …)`, `model.parameters()` | `weight` rangé `(n_out, n_in)` ; init uniforme $\pm 1/\sqrt{n_{in}}$ |
| `mlp_forward(X, params, return_cache=True)` (ch. 16) | `logits = model(X)` | le graphe de l'autograd garde ce que gardait ton cache |
| `mlp_backward(dout, cache, params)` (ch. 18) : `grads` | `loss.backward()` : un `p.grad` par paramètre | `.grad` s'**ajoute** : `optimizer.zero_grad()` |
| ton micro-autograd `Value` (ch. 18) | un tenseur `requires_grad=True` | même ordre topologique inverse, sur des tableaux |
| `opt = AdamW(params, lr)`, `opt.step(grads)` (ch. 19) | `torch.optim.AdamW(model.parameters(), lr)`, `optimizer.step()` | l'optimiseur lit les `p.grad` lui-même |
| `cosine_lr(...)`, `clip_grad_norm(grads, c)` (ch. 19) | `torch.optim.lr_scheduler`, `torch.nn.utils.clip_grad_norm_` | le `_` final : modifie les gradients en place |
| `dropout_forward(x, p, training)`, `batchnorm_forward(..., training)` (ch. 20) | `nn.Dropout(p)`, `nn.BatchNorm1d(D)` | le mode est un état du module : `model.train()`, `model.eval()` |
| `running_mean`, `running_var` passés à la main (ch. 20) | des **buffers** du module | sauvés dans `state_dict()` avec les poids |
| `iterate_minibatches(n, batch_size, rng=rng)` (0A) | `DataLoader(TensorDataset(X, y), batch_size, shuffle=True, generator=g)` | il rend les exemples, pas les indices |
| `np.random.default_rng(seed)` | `torch.manual_seed(seed)`, `torch.Generator().manual_seed(seed)` | un générateur global, consommé par le dropout et le mélange |
| `EarlyStopping.step(val_loss)` (ch. 20) | la même classe | quand `improved_` : `copy.deepcopy(model.state_dict())` |

> 🧮 **Rappel outil — la reproductibilité** — `torch.manual_seed(42)` fixe le générateur de PyTorch (sur CPU et GPU) ; `wb.setup(seed=42)` le fait avec ceux de NumPy et de Python. Un `DataLoader(..., shuffle=True, generator=torch.Generator().manual_seed(0))` mélange toujours dans le même ordre. Sans générateur, même un `DataLoader` sans `shuffle` consomme le générateur global à chaque parcours : une évaluation de plus change les masques de dropout qui suivent. Sur GPU, certaines opérations ne sont pas déterministes, sauf avec `torch.use_deterministic_algorithms(True)`. Note toujours les graines, les versions et l'appareil dans le compte rendu d'une expérience.

> ⚠️ **Piège classique — oublier `model.eval()`** — Sans `model.eval()`, la validation est mesurée avec le dropout **actif** (des prédictions bruitées, une accuracy plus basse) et une batchnorm qui normalise avec les statistiques du mini-batch de validation, et **les met à jour** : la validation modifie le modèle. Sans `model.train()` ensuite, l'entraînement continue sans dropout. 📈 20.25 et 🐛 20.24 te feront reconnaître ces symptômes.

## 20.10 · Régulariser un réseau

Le ch. 9 a présenté trois façons de lutter contre l'overfitting d'un modèle linéaire ; elles se retrouvent toutes dans un réseau, avec le dropout et la batchnorm.

**La pénalité L2 et le weight decay.** Ajouter à la loss la pénalité $\frac{\lambda}{2}\sum \lVert\mathbf{W}\rVert^2$ ajoute $\lambda\mathbf{W}$ au gradient de chaque matrice de poids : avec SGD, c'est exactement le `weight_decay=λ` de `torch.optim.SGD` (ch. 19), qui rétrécit les poids à chaque pas. On ne pénalise d'habitude que les matrices de poids, pas les biais ni les $\gamma$, $\beta$ des normalisations. Avec Adam, la pénalité et le weight decay ne coïncident plus : c'est AdamW (ch. 19).

> ⚠️ **Piège classique — le facteur 1/2 et les conventions** — Ta fonction `l2_penalty` utilise $\frac{\lambda}{2}\sum w^2$, dont le gradient est $\lambda w$, la convention de PyTorch ; le `Ridge` de scikit-learn (ch. 9) pénalise $\alpha\lVert\mathbf{w}\rVert^2$, sans le $\frac12$, et l'`alpha` de `MLPClassifier` est encore divisé par la taille du mini-batch. Avant de comparer deux valeurs de régularisation, vérifie la convention de chaque bibliothèque.

**L'early stopping.** On mesure la loss de validation après chaque epoch, on garde les poids de la meilleure epoch, et l'on s'arrête quand elle ne s'est pas améliorée pendant `patience` epochs (ch. 9) : c'est ta classe `EarlyStopping`. Avec PyTorch, on sauvegarde `model.state_dict()` à chaque amélioration (son attribut `improved_` te le dit), et on le recharge à la fin.

**L'ablation.** Pour savoir ce qu'apporte chaque technique, on mène une **ablation** : on part d'une configuration complète et l'on retire une technique à la fois (ou l'on part de rien et l'on en ajoute une à la fois), toutes choses égales par ailleurs, en comparant les courbes de validation. 🔬 20.29 t'en fera mener une sur Fashion-MNIST.

## 20.11 · Les connexions résiduelles

La **connexion résiduelle** (*residual connection*, K. He et coll., ResNet, 2015) a rendu possibles les réseaux de centaines de couches. Commence par regarder ce qu'elle fait au gradient, sur 30 blocs dont chacun l'abîme un peu :

![Deux rangées de 30 blocs ; une barre de hauteur 1, le gradient, part de la sortie à droite et remonte vers l'entrée : sans connexion résiduelle, chaque bloc la multiplie par un facteur entre 0,6 et 0,95 et elle fond jusqu'à 0,0003 ; avec, chaque bloc la multiplie par 1 plus un petit nombre, et elle reste autour de 1 jusqu'au premier bloc](figures/anim_voie_directe.gif)

*Regarde la rangée du haut fondre bloc après bloc, alors que celle du bas, que la voie directe recopie à chaque bloc, ne s'éloigne jamais beaucoup de 1. — [version fixe](figures/anim_voie_directe.png) · [pas à pas](figures/anim_voie_directe_pas.png) · à ton rythme dans le notebook (cellule 🎞️)*

> ✋ **Arrête-toi — un bloc qui ne fait rien** — Un bloc résiduel calcule $\mathbf{y} = \mathbf{x} + F(\mathbf{x})$, et sa branche $F$ a été initialisée pour rendre 0 (son dernier poids est nul). Que fait le bloc en passe avant ? Par quoi multiplie-t-il le gradient qui le traverse en remontant ?
> Écris ta réponse avant de lire la suite.
>
> <details><summary>Réponse</summary>
>
> Il recopie son entrée ($\mathbf{y} = \mathbf{x}$), et le gradient passe intact (facteur 1). Une pile de tels blocs commence donc comme un réseau peu profond, que l'entraînement enrichit bloc par bloc.
>
> </details>

Au lieu de calculer $\mathbf{y} = F(\mathbf{x})$, un bloc résiduel calcule

$$\mathbf{y} = \mathbf{x} + F(\mathbf{x}),$$

où $F$ est un petit groupe de couches (deux couches denses ou deux convolutions, avec leurs normalisations et leurs activations). Le bloc n'a plus à apprendre la transformation entière, seulement sa **correction** (le « résidu ») ; s'il n'a rien d'utile à faire, il lui suffit d'apprendre $F \approx 0$.

L'effet décisif est sur le gradient. Par la règle de la chaîne (ch. 18), $\frac{\partial \mathbf{y}}{\partial \mathbf{x}} = I + \frac{\partial F}{\partial \mathbf{x}}$ : le gradient qui remonte d'une couche à la précédente garde toujours une **voie directe**, le $I$, même quand la dérivée de $F$ est petite. Sans elle, le gradient qui traverse $L$ couches est un produit de $L$ facteurs, qui peut s'effondrer (ou exploser) très vite avec $L$ ; avec elle, chaque facteur reste proche de 1 tant que $F$ est petite. ✏️ 20.7 te fait chiffrer cet écart, 🔬 20.30 le mesurer sur un réseau de 30 couches et 🔬 20.32 regarder les normes des gradients couche par couche. On combine presque toujours la connexion résiduelle avec une normalisation (batchnorm dans ResNet, layer norm dans les Transformers).

> 🕰️ **Mise à jour (2026) — les connexions résiduelles** — **En 2018 :** une invention de moins de trois ans, encore réservée à la vision. · **Aujourd'hui :** elles sont dans presque toutes les architectures profondes : ResNet et ses successeurs, et chaque bloc d'un Transformer (une pour l'attention, une pour la partie dense), donc chaque grand modèle de langage. · **Faut-il quand même l'apprendre ?** Oui : sans elles, un réseau de plus d'une vingtaine de couches s'entraîne mal ; elles reviennent aux ch. 21, 22 et au bonus B3. · *Source :* [He et coll., « Deep Residual Learning for Image Recognition »](https://arxiv.org/abs/1512.03385), [Vaswani et coll., « Attention Is All You Need »](https://arxiv.org/abs/1706.03762)

## Les pièges classiques ⚠️ (récapitulatif)

<details>
<summary>Le tableau des douze pièges (≈ 3 min)</summary>

| Piège | Exemple | Ce qu'il faut faire |
|---|---|---|
| Une softmax avant la loss | `nn.Softmax()` en dernière couche avec `nn.CrossEntropyLoss` | rendre des logits ; la loss fait la softmax |
| De mauvais labels pour la loss | des labels réels de forme `(N,)` (ou des `int32`) pour `CrossEntropyLoss`, ou des entiers pour `BCEWithLogitsLoss` | des indices `int64` de forme `(N,)` pour l'une (ou des probabilités `float` de forme `(N, K)`), des réels de la forme des logits pour l'autre |
| Oublier `model.eval()` | une validation mesurée avec le dropout actif | `model.eval()` et `torch.no_grad()` pour mesurer, `model.train()` pour reprendre |
| Oublier `zero_grad()` | des gradients qui s'additionnent d'un mini-batch à l'autre | `optimizer.zero_grad()` avant chaque `backward()` |
| Un modèle et des données sur deux appareils | `RuntimeError: Expected all tensors to be on the same device` | `model.to(device)` une fois, `X.to(device)` à chaque mini-batch |
| `torch.flatten` dans `forward` | le mini-batch entier mis à plat | `nn.Flatten()` ou `x.flatten(start_dim=1)` |
| Un dropout tiré par epoch | un masque calculé une fois, réutilisé pour tous les mini-batches | un nouveau masque à chaque passe avant |
| Un dropout sans le $1/(1-p)$ | des activations plus faibles en entraînement qu'en évaluation | le dropout inversé, ou les poids multipliés par $1 - p$ en évaluation |
| Une batchnorm sur une seule valeur par feature | `ValueError: Expected more than 1 value per channel` | des mini-batches plus grands (`drop_last=True`), ou une layer norm |
| Le `momentum` de Keras recopié | `BatchNormalization(momentum=0.99)` traduit en `nn.BatchNorm1d(momentum=0.99)` | $\rho_{\text{PyTorch}} = 1 - \rho_{\text{Keras}}$ |
| Pénaliser les biais et les normalisations | un weight decay sur tous les `model.parameters()` | des groupes de paramètres : decay sur les poids, 0 sur les biais et les $\gamma$, $\beta$ |
| Sauvegarder le modèle entier | `torch.save(model)` puis un chargement qui casse après un changement de code | sauver `model.state_dict()` (et l'optimiseur pour reprendre) |

</details>

## Liens avec les autres chapitres 🔗

- **0A** : les classes, l'héritage et `super()`, les méthodes spéciales `__len__`, `__getitem__` et `__call__`, sur lesquelles reposent `nn.Module` et `Dataset` ; `iterate_minibatches`, que remplace le `DataLoader`.
- **Ch. 2** : la variable de Bernoulli et son espérance, au cœur du dropout ; la variance biaisée et non biaisée de la batchnorm.
- **Ch. 8 et 9** : validation, overfitting, early stopping et régularisation L2 ; **ch. 12** : la standardisation, que la batchnorm et la layer norm étendent à l'intérieur du réseau ; **ch. 13** : l'overfitting d'un arbre et ses remèdes (🔁 R3).
- **Ch. 16 à 19** : la couche dense, les activations et la softmax, la rétropropagation et le micro-autograd (que remplace l'autograd de PyTorch), les optimiseurs, le weight decay et AdamW.
- **Ch. 21 et 22** : la convolution, le pooling et les réseaux récurrents, ici seulement esquissés ; **ch. 23 et 24** : PyTorch en pratique, sur des projets plus grands.
- **Bonus B1** (modèles pré-entraînés), **B3** (Transformers, layer norm et connexions résiduelles), **B6** (explicabilité et équité).

## Guide de lecture et de travail

**Lecture.** Toute la fiche est lue par tous les parcours ; les sections marquées ⏩ sont celles qu'exercent les exercices du **parcours rapide**. Réponds à chaque ✋ avant de déplier sa réponse, regarde chaque animation avant la formule qui suit, et refais les mini-exemples sur papier.

**Travail.** Les exercices ✏️ 20.3 et 20.4 sont le cœur de la partie « régularisation » : fais-les avant d'écrire `regularization.py`, car les tests comparent tes fonctions à PyTorch au milliardième près. Le notebook commence par les tenseurs et l'autograd : même si tu connais NumPy par cœur, fais-les, les différences (le dtype par défaut, `dim` au lieu de `axis`, le partage de mémoire) causent des bugs sournois. Les questions du notebook marquées « dans tes notes » se notent dans ta copie `06_mes_reponses.md`.

## Pour aller plus loin

<details>
<summary>📚 Pour aller plus loin — lectures (≈ 1 min)</summary>

- Le [tutoriel « Learn the Basics » de PyTorch](https://docs.pytorch.org/tutorials/beginner/basics/intro.html) : tenseurs, `Dataset` et `DataLoader`, `nn.Module`, autograd, boucle d'entraînement et sauvegarde, en neuf pages courtes, le meilleur complément de ce chapitre (en anglais).
- A. Zhang, Z. Lipton, M. Li et A. Smola, [*Dive into Deep Learning*](https://d2l.ai/), chapitres 5 (perceptrons multicouches, dropout), 8.5 (batchnorm) et 8.6 (ResNet) : du code PyTorch et les maths, gratuit en ligne.
- N. Srivastava et coll., [« Dropout: A Simple Way to Prevent Neural Networks from Overfitting »](https://jmlr.org/papers/v15/srivastava14a.html), JMLR 2014 : l'article de référence, très lisible, avec l'interprétation par les sous-réseaux (∂ 20.5).
- S. Ioffe et C. Szegedy, [« Batch Normalization »](https://arxiv.org/abs/1502.03167) (2015), puis S. Santurkar et coll., [« How Does Batch Normalization Help Optimization? »](https://arxiv.org/abs/1805.11604) (2018) : la proposition et sa remise en question (📄 20.12).
- B. Zhang et R. Sennrich, [« Root Mean Square Layer Normalization »](https://arxiv.org/abs/1910.07467) (2019) : la RMSNorm, normalisation des grands modèles de langage.
- C. Molnar, [*Interpretable Machine Learning*](https://christophm.github.io/interpretable-ml-book/) : les méthodes d'explication (SHAP, LIME, contrefactuels), avec leurs limites ; une bonne lecture avant le bonus B6.

</details>

<details>
<summary>📖 Si tu lis Glassner — chapitre 20 (vol. 2, p. 872-926)</summary>

**Correspondance.** Les sections 20.1 à 20.8 de la fiche portent les numéros du livre (§20.8, l'interprétation, est lue avant les trois sections ajoutées) ; les sections 20.9 (PyTorch en pratique), 20.10 (régulariser un réseau) et 20.11 (les connexions résiduelles), les encadrés 🧮, le tableau mylearn ↔ PyTorch et le récapitulatif des pièges n'existent que dans la fiche. Le livre ne montre pas de code dans ce chapitre ; il fonde son tour d'horizon sur les couches de Keras (p. 881-882), qu'il utilisera aux ch. 23 et 24, et dessine chaque couche par un symbole de schéma (résumé p. 898, figure 20.13 ; effet des couches utilitaires sur un tenseur 2 × 2 × 4, figure 20.14). Repères : vocabulaire et tenseurs (p. 874-878, figures 20.2 et 20.3), couches d'entrée et de sortie (p. 879-881, figures 20.4 et 20.5 avec les 26 lettres de l'alphabet), dense et activations (p. 882-884, figures 20.6 et 20.7), dropout (p. 884-887, figure 20.8, l'exemple des yeux d'un chat), batchnorm (p. 887-890, figure 20.9, l'exemple de la division par 2), convolution (p. 890-892, figure 20.10), pooling (p. 892-894, figure 20.11), couches récurrentes (p. 894-896, figure 20.12), couches utilitaires (p. 896-897), exemples (p. 899-909 : les réseaux 2-2-2 et 2-4-3-2, figures 20.15 et 20.16 ; VGG16, figure 20.17, « le plan d'un palais, et les joyaux qu'il contient » ; ses prédictions, figures 20.18 à 20.23 : un ours brun, des chiens, un canard, des bananes, puis un dinosaure, une truelle, une pomme de pin, des taches d'encre), construire un réseau (p. 910-913, les compétitions Kaggle et le prix Netflix), l'analogie bancaire (p. 913-920, figures 20.24 à 20.26) et l'explication satisfaisante (p. 920-923, les deux études de « physiognomonie » p. 923).

**Le livre, corrigé.** Les quatre encadrés de la fiche d'origine, résumés ; le texte complet est dans `annexes/errata_livre.md#ch20`.

> ⚠️ **Le livre, corrigé — un tirage par epoch** — p. 885 : le livre tire les neurones coupés au début de chaque epoch ; les bibliothèques tirent un nouveau masque à chaque passe avant, et le livre ne parle pas du facteur $1/(1-p)$ (⚠️ du §20.4.3).

> ⚠️ **Le livre, corrigé — une couche « sans paramètres », qui « régularise »** — p. 887-888 : la batchnorm a $\gamma$, $\beta$, des statistiques glissantes et deux réglages ; elle aide surtout l'optimisation ; l'exemple de la division par 2 ne dit pas ce qu'elle fait (⚠️ du §20.4.4).

> ⚠️ **Le livre, corrigé — les 92,7 % de VGG16** — p. 902 : c'est une accuracy top-5, d'un ensemble de sept réseaux, et VGG a fini 2ᵉ en classification derrière GoogLeNet (6,67 %) (⚠️ du §20.6).

> ⚠️ **Le livre, corrigé — des renvois** — p. 911 : le « chapitre 8 » pour le learning rate est le ch. 18 (§18.11) et le ch. 19 ; l'évaluation des essais se fait sur la validation, pas sur le test (§20.7).

**Ce que le livre fait autrement.** Il ne parle ni de PyTorch, ni de la layer norm, ni des connexions résiduelles (absentes en 2018), ni de l'early stopping dans un réseau. Il développe l'analogie bancaire sur huit pages ; la fiche la résume au §20.8 et renvoie à ⚖️ 20.11 et au bonus B6.

**Coquilles et renvois.** Voir `annexes/errata_livre.md#ch20`.

</details>
