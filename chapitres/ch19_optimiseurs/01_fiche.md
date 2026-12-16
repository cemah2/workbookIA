# 19 · Optimiseurs — fiche de cours

> **Ce que tu sauras faire.** Le ch. 18 t'a donné le gradient de la loss par rapport à chaque poids ; ce chapitre décide **comment s'en servir**. Un **optimiseur** est une règle de mise à jour : il reçoit les gradients et choisit de combien bouger chaque poids. Tu sauras relier la forme de la surface de la loss (selles, plateaux, vallées étroites) à ce que fait la descente, faire varier le learning rate au fil de l'entraînement (les **plannings**), comparer batch, stochastique et mini-batch, ajouter de l'**inertie** (momentum, Nesterov), donner à chaque poids son propre pas (Adagrad, RMSprop, Adam), et utiliser les trois pratiques standard d'aujourd'hui : **AdamW**, **warmup puis cosinus**, **gradient clipping**. Ta librairie suivra à la lettre les formules de `torch.optim`, au dix-milliardième près.

| | |
|---|---|
| **Livre** | vol. 1, ch. 19 « Optimizers », p. 805-871 (§19.1 à §19.6) ; annexe repliée en fin de fiche |
| **Temps total estimé** | ≈ 16 h : la fiche ≈ 1 h (ses ✋ et ses animations compris), exercices ≈ 14,5 h, 19 flashcards ≈ 0,6 h ; lecture d'origine facultative (annexe en fin de fiche) ; parcours rapide ≈ 7,3 h |
| **Prérequis** | 0B (suites géométriques, cosinus, norme d'un vecteur) · ch. 5 (gradient, descente de gradient, points critiques, fonction de Rosenbrock) · ch. 8 (batch, epoch, validation) · ch. 9 (régularisation L2) · ch. 11 (No Free Lunch) · ch. 12 (standardisation) · ch. 15 (recherche d'hyperparamètres) · ch. 16 (`init_mlp`, initialisation de He) · ch. 18 (rétropropagation, `mlp_backward`, boucle d'entraînement, learning rate sur une parabole) |
| **Fichiers du chapitre** | `02_exercices.md` (quiz, rappels, papier, réflexion, entretien) · `03_notebook.ipynb` · `04_indices.md` · `05_solutions.md` et `05_solutions.ipynb` · `06_mes_reponses.md` · `flashcards.csv` |
| **mylearn** | `optim.py` : les plannings (`exponential_decay_lr`, `step_decay_lr`, 19.15 ; `bold_driver_lr` en palier 🌟), une classe de base `Optimizer` et les optimiseurs aux conventions exactes de `torch.optim` (`SGD`, `Momentum`, `Nesterov`, 19.16 ; `Adagrad`, `RMSprop`, 19.17, et `Adadelta` en palier 🌟 ; `Adam`, `AdamW`, 19.18), `cosine_lr` et `clip_grad_norm` (19.19) |

## Feuille de route

**Objectif en une phrase :** savoir ce que fait chaque option d'un optimiseur moderne, la coder et la défendre. **Temps :** ≈ 16 h ; parcours rapide ≈ 7,3 h.

1. ☐ **Notebook d'abord** : la mise en bouche, la course de quatre optimiseurs (5 minutes, rien à écrire).
2. ☐ **Lis** §19.1 à §19.3 (réponds à chaque ✋ avant de déplier) → quiz Q1 à Q7, rappel R3 → papier ✏️ 19.1.
3. ☐ **Lis** §19.4 et §19.5 (regarde chaque animation **avant** la formule qui suit) → quiz Q8 à Q12, rappels R1 et R2 → papier ✏️ 19.2 à 19.5, preuves ∂ 19.7 et 19.8, 🗣️ 19.10.
4. ☐ **Lis** §19.6 à §19.9 → papier ✏️ 19.6, 🧮 19.9, ⚖️ 19.11, 📄 19.12, 🛠️ 19.13 → **notebook** parties A et B (ta librairie, puis ta course).
5. ☐ **Notebook** parties C et D, puis la **partie 0** en fin de notebook : reporte tes réponses courtes.
6. ☐ **Entretien** 19.E1 à 19.E5 à voix haute, une minute chacune, puis les **flashcards** (10 min par jour jusqu'au checkpoint).

Si tu bloques : règle des 15 minutes, puis `04_indices.md`, un niveau à la fois. Les encadrés repliés sont facultatifs.

<details>
<summary>Quel exercice pour quelle section (tableau de correspondance)</summary>

| Section | Quiz 🧠 et rappels 🔁 | Papier ✏️ ∂ 🧮 et réflexion | Notebook | Entretien 💼 |
|---|---|---|---|---|
| 19.1 Pourquoi ce chapitre | Q1, R1, R2 | | | |
| 19.2 L'erreur comme géométrie, 19.2.1 | Q1 à Q3, R3 | 19.7 | 19.26 | |
| 19.2.2 Une courbe d'erreur | Q4 | | 19.14 | |
| 19.3 Ajuster le learning rate, 19.3.1 | Q5 | 19.7 | 19.14, 19.21 | |
| 19.3.2 et 19.3.3 Plannings | Q6, Q7 | 19.1 | 19.15, 19.21, 19.24, 19.27 | E3 |
| 19.4 Stratégies de mise à jour | Q8 | | 19.23, 19.25 | E5 |
| 19.5 Variantes, 19.5.1 Momentum | Q9 | 19.2, 19.10, 19.13 | 19.16, 19.20, 19.21, 19.24 | E1 |
| 19.5.2 Nesterov | Q10 | 19.3, 19.13 | 19.16, 19.21 | |
| 19.5.3 Adagrad, 19.5.4 RMSprop | Q11 | 19.4, 19.8, 19.13 | 19.17, 19.23 | |
| 19.5.5 Adam | Q12 | 19.5, 19.6, 19.8, 19.9, 19.12 | 19.18, 19.22, 19.24 | E1, E2 |
| 19.6 Choisir un optimiseur | Q12 | 19.9, 19.11 | 19.23, 19.26 à 19.28 | E1 |
| 19.7 à 19.9 AdamW, warmup et cosinus, clipping | | 19.6 | 19.18, 19.19, 19.27 | E2 à E4 |

</details>

<details>
<summary>Lire les formules</summary>

Pour un paramètre $w$ (un tableau : toutes les opérations se font case par case), $g_t$ est son gradient au pas $t$, compté à partir de 1, et $\eta$ le **learning rate**. Un optimiseur garde des **tampons** (*buffers*), créés au premier pas : la vitesse $b$ du momentum, l'accumulateur $s$ d'Adagrad, les moyennes mobiles $v$ (RMSprop) et $m$, $v$ (Adam). $\mu$ est le coefficient du momentum, $\alpha$, $\beta_1$, $\beta_2$ ceux des moyennes mobiles, $\epsilon$ (`eps`) un petit nombre qui évite une division par zéro, $\lambda$ le coefficient de weight decay. Un « pas » est une mise à jour ; une epoch en compte autant que de mini-batches. Les formules sont celles de `torch.optim` (PyTorch 2.11), que les tests de ta librairie vérifient.

</details>

## Objectifs d'apprentissage

À la fin du chapitre, tu sais :
- **relier** la géométrie de la surface de la loss (minima, selles, plateaux, vallées étroites) au comportement de la descente de gradient ;
- **comparer** batch, stochastique et mini-batch : bruit, coût d'une epoch, nombre de mises à jour ;
- **calculer à la main** les premiers pas d'un planning, du momentum, de Nesterov, d'Adagrad, de RMSprop et d'Adam ;
- **implémenter** SGD, Momentum, Nesterov, Adagrad, RMSprop, Adam et AdamW avec les conventions exactes de `torch.optim`, et le vérifier contre PyTorch ;
- **implémenter** des plannings de learning rate (exponentiel, par paliers, warmup et cosinus) et le gradient clipping ;
- **choisir** un optimiseur et ses hyperparamètres de façon expérimentale et justifiée, et le défendre en entretien.

> 🎯 **Où tu vas t'en servir**
> - **Mini-projet :** MP4.5 : la boucle `fit` de ton mini-framework entraîne avec ton `AdamW` (19.18), ton `cosine_lr` et ton `clip_grad_norm` (19.19), comparés pas à pas à PyTorch.
> - **Entretien :** « Adam ou SGD avec momentum ? » (💼 19.E1), « Adam avec `weight_decay` ou AdamW ? » (19.E2), « à quoi sert le warmup ? » (19.E3), « le gradient clipping, quand ? » (19.E4).
> - **Métier :** une loss qui explose ou stagne se règle d'abord ici : le learning rate, son planning, le clipping ; puis on note l'optimiseur et ses réglages dans le compte rendu de l'expérience.
> - **Ce que tu sauras montrer :** une librairie NumPy de sept optimiseurs identiques à `torch.optim` au dix-milliardième près, et leur course sur la fonction de Rosenbrock (🔬 19.26).
> - **Si tu n'as que 20 minutes ce soir :** ✏️ 19.1, 🔮 19.14, les dix premières flashcards.

## L'essentiel en 10 lignes

1. Un **optimiseur** ne calcule pas le gradient (c'est la rétropropagation) : il décide comment s'en servir pour changer les poids.
2. La descente ralentit là où le gradient s'annule ou presque : minima, mais aussi **points selles** et **plateaux**, bien plus fréquents en grande dimension que les mauvais minima locaux.
3. Le bon pas dépend de la **courbure** : c'est la direction la plus courbée qui limite $\eta$ (sous $2/\lambda_{\max}$), et une vallée très étroite (mal conditionnée) fait zigzaguer la descente.
4. Un **planning** fait varier $\eta$ : grand au début pour avancer, petit à la fin pour se poser au fond ; aujourd'hui, surtout **warmup puis cosinus**.
5. **Batch** : une mise à jour par epoch, lisse mais rare ; **stochastique** : une par exemple, bruitée ; **mini-batch** : le compromis, ce qu'on appelle « SGD » en pratique. On compare au nombre de mises à jour et au temps, pas aux epochs.
6. Le **momentum** garde une vitesse $b$, la somme amortie des gradients : il accélère dans les directions constantes, amortit les zigzags, traverse les plateaux, et agrandit le pas effectif.
7. **Nesterov** regarde où la vitesse va mener et freine plus tôt ; les bibliothèques le calculent au point courant, par un changement de variable.
8. **Adagrad** divise le pas de chaque poids par la racine de la somme de ses gradients au carré ; **RMSprop** remplace la somme par une **moyenne mobile exponentielle**, qui oublie.
9. **Adam** combine les deux : une moyenne mobile du gradient (la direction) et une de son carré (l'échelle), **corrigées du biais** des premiers pas ; chaque poids bouge d'environ $\eta$ par pas.
10. Aucun optimiseur n'est le meilleur partout (**No Free Lunch**). La recette la plus répandue : **AdamW**, **warmup puis cosinus**, **clipping** ; SGD avec momentum reste excellent, surtout en vision.

![Un arbre de famille : SGD, puis momentum (une vitesse) et Nesterov (un coup d'œil en avant) ; d'un autre côté Adagrad (un pas par poids), RMSprop (une moyenne mobile), Adam (qui reprend aussi la vitesse du momentum et ajoute la correction de biais) et AdamW (weight decay découplé) ; sous chaque nom, sa mise à jour et l'appel de torch.optim](figures/filiation_optimiseurs.png)

*À regarder : chaque flèche ajoute un seul ingrédient ; les huit optimiseurs du chapitre ne sont que deux idées empilées, une mémoire de la direction (en haut) et une échelle propre à chaque poids (en bas), réunies dans Adam.*

## 19.1 · Pourquoi ce chapitre ?

Au ch. 18, tout l'apprentissage tenait dans une ligne, $w \leftarrow w - \eta \cdot g$, et dans le réglage délicat de $\eta$. Ce chapitre remplace cette ligne par des règles plus malignes : l'enjeu pratique est de savoir ce que fait chaque option d'une bibliothèque, et quand la changer.

> 💼 **En entreprise** — Dans PyTorch, l'optimiseur est l'objet qu'on crée en une ligne (`torch.optim.AdamW(model.parameters(), lr=3e-4)`) et dont on appelle `step()` après chaque `loss.backward()`. Les questions d'entretien portent moins sur les formules que sur les choix : pourquoi Adam ici, pourquoi un warmup, que faire d'une loss qui explose. Ce chapitre te donne de quoi y répondre avec des arguments.

## 19.2 · L'erreur comme géométrie

On peut voir la loss comme un **paysage** : pour chaque réglage du réseau, une hauteur. Avec deux paramètres, c'est une surface qu'on dessine ; avec des millions, on ne la dessine plus, mais les calculs du gradient sont les mêmes, et l'intuition construite en deux dimensions reste utile.

> ⚠️ **Piège classique — une surface sur quoi ?** — La surface que l'optimiseur parcourt est la loss en fonction des **poids** (et des biais), $L(\mathbf{w})$ : ce sont eux qu'il fait bouger. Les sorties des neurones et leurs deltas ne sont qu'une étape du calcul de $\partial L / \partial \mathbf{w}$ (ch. 18).

### 19.2.1 · Minima, maxima, plateaux et points selles

Quatre formes reviennent dans tout paysage, celles du ch. 5 : un **minimum** (partout autour, ça monte), un **maximum**, un **plateau** (plat dans toutes les directions) et un **point selle** (ça monte dans certaines directions et ça descend dans d'autres). Leur point commun : le gradient y est nul, ou presque. Un gradient nul donne une mise à jour nulle : la descente s'arrête, et elle se traîne partout où le gradient est minuscule.

![Trois paysages en courbes de niveau, avec les flèches de −gradient : une cuvette dont toutes les flèches convergent vers le minimum, une selle x² − y² où les flèches arrivent dans une direction et repartent dans l'autre, un plateau entre deux pentes où les flèches sont presque nulles](figures/paysages.png)

*À regarder : la longueur des flèches ; au centre de la selle et sur tout le plateau, elles disparaissent, et la descente avec elles.*

Parmi plusieurs creux, le plus profond est le **minimum global**, les autres sont des **minima locaux**. La descente ne voit que la pente sous ses pieds : rien en elle ne sait qu'un creux plus profond existe ailleurs, et l'on vise en pratique un creux assez bas, pas le plus bas. Y. Dauphin et ses coauteurs (2014) ont souligné un fait contre-intuitif : en grande dimension, le vrai piège est moins le mauvais minimum local que le **point selle**.

> ✋ **Arrête-toi — minimum ou selle ?** — En un point où le gradient s'annule, imagine que chaque direction a une chance sur deux de monter, indépendamment des autres. Avec 2 paramètres, quelle est la probabilité que ce point soit un minimum ? Avec 1 000 ?
> Écris ta réponse avant de lire la suite.
>
> <details><summary>Réponse</summary>
>
> $1/4$, puis $2^{-1000} \approx 10^{-301}$ : un minimum exige que **toutes** les directions montent. C'est une caricature (les directions ne sont pas indépendantes), mais elle dit pourquoi les selles dominent en grande dimension.
>
> </details>

Pourquoi une selle ralentit-elle autant ? Les directions raides imposent un petit $\eta$ ; avec ce $\eta$, l'écart le long d'une direction qui descend doucement, de courbure $-|\lambda|$ petite, ne grandit que d'un facteur $1 + \eta|\lambda|$ par pas : on s'éloigne de la selle avec une lenteur désespérante. L'encadré suivant donne la clé de ce calcul.

> 🧮 **Rappel maths — courbure, hessienne et conditionnement** — Près d'un point $\mathbf{w}^\star$ où le gradient s'annule, une loss lisse ressemble à une forme quadratique : $L(\mathbf{w}) \approx L(\mathbf{w}^\star) + \frac12(\mathbf{w} - \mathbf{w}^\star)^\top \mathbf{H}\thinspace(\mathbf{w} - \mathbf{w}^\star)$, où $\mathbf{H}$ est la **hessienne**, la matrice des dérivées secondes $H_{ij} = \partial^2 L / \partial w_i \partial w_j$. Ses **valeurs propres** sont les **courbures** de la surface le long de directions perpendiculaires (ses vecteurs propres) : toutes positives, c'est un minimum ; de signes mélangés, un point selle ; toutes négatives, un maximum ; certaines nulles, une direction plate. Le long d'une direction de courbure $\lambda$, un pas de descente multiplie l'écart par $1 - \eta\lambda$, comme sur la parabole du ch. 18 (§18.11) : la plus grande courbure $\lambda_{\max}$ impose $\eta < 2/\lambda_{\max}$, et la plus petite, $\lambda_{\min}$, décide alors de la lenteur. Le rapport $\kappa = \lambda_{\max} / \lambda_{\min}$, le **conditionnement**, mesure l'étroitesse de la vallée. C'est la raison profonde de la standardisation des features (ch. 12) et l'une des cibles des optimiseurs adaptatifs. Tu le démontreras dans ∂ 19.7.

> ✋ **Arrête-toi — une vallée étroite** — Une vallée a deux courbures, 100 et 1. Quel est le plus grand learning rate constant qui converge encore ? Avec $\eta = 0{,}01$, de quelle fraction l'écart au fond diminue-t-il à chaque pas dans la direction douce ?
> Écris ta réponse avant de lire la suite.
>
> <details><summary>Réponse</summary>
>
> $\eta < 2/100 = 0{,}02$, imposé par la direction raide. Dans la direction douce, le facteur vaut $1 - 0{,}01 \times 1 = 0{,}99$ : 1 % par pas, une centaine de pas pour diviser l'écart par $e$. Plus $\kappa$ est grand, plus la descente zigzague d'un bord à l'autre en avançant à peine le long du fond.
>
> </details>

La course du §19.5 montre ce zigzag, et ce que les variantes en font.

### 19.2.2 · Une courbe d'erreur pour les exemples ⏩

Pour dessiner les optimiseurs, on passe en une dimension. Point de départ : un classifieur réduit à un seuil sur une droite (à gauche d'un nombre, une classe ; à droite, l'autre). Compter les exemples mal classés en fonction du seuil donne une fonction **en escalier**, dont la dérivée vaut 0 presque partout : aucun gradient ne dirait dans quel sens déplacer le seuil. On la **lisse** donc : c'est toute la raison d'être des losses du ch. 18, comme la cross-entropy, versions lisses de « compter les erreurs ».

Le rôle de $\eta$ y est le même qu'au ch. 18 : trop grand, on saute par-dessus une vallée profonde ; trop petit, on descend lentement dans le premier creux venu. Pour illustrer les optimiseurs, on prend une seule vallée en forme de **gaussienne renversée** : le gradient y est négatif à gauche du fond, positif à droite, nul au fond, et presque nul loin du creux. Le notebook la reprend (🔮 19.14, 🎨 19.21).

> ⚠️ **Piège classique — « un learning rate entre 0 et 1 »** — L'échelle de $\eta$ n'est pas fixée par 1, mais par la courbure (le seuil $2/a$ du ch. 18) : sur une loss très plate, un pas de 5 peut être prudent ; sur une loss très courbée, 0,01 peut faire diverger.

## 19.3 · Ajuster le learning rate

Idée commune à beaucoup d'optimiseurs : changer $\eta$ en cours de route, avec de grands pas au début, quand on cherche une bonne vallée, puis des pas de plus en plus petits pour se poser au fond.

### 19.3.1 · Des pas de taille constante ⏩

La mise à jour de base, la descente « vanille », s'écrit pour chaque poids $w_{t+1} = w_t - \eta \cdot g_t$, où $g_t$ est le gradient au point courant. Sur la vallée gaussienne, avec un $\eta$ un peu grand, la bille **rebondit** d'un bord à l'autre du fond ; avec d'autres valeurs, elle rampe ou rebondit plus fort, voire saute dans une autre vallée.

Le rebond lui-même s'explique par la parabole du ch. 18 : au fond d'une vallée lisse, la courbe ressemble à $\frac{a}{2}(w - w^\star)^2$, et un pas multiplie l'écart au fond par $1 - \eta a$. Entre $1/a$ et $2/a$, ce facteur est négatif : la bille change de côté à chaque pas, en se rapprochant quand même du fond. Avec des gradients exacts, un pas constant assez petit **converge** ; c'est avec des gradients bruités (§19.4) qu'il ne se pose jamais tout à fait.

### 19.3.2 · Changer le learning rate au fil du temps ⏩

La façon la plus simple de commencer grand et de finir petit : multiplier $\eta$ par un nombre un peu inférieur à 1 après chaque pas. Après $k$ multiplications par $\gamma$, on a $\eta_k = \eta_0 \cdot \gamma^{k}$ : une **décroissance exponentielle**, et $\gamma$ s'appelle le **paramètre de décroissance** (*decay parameter*). Par exemple, avec $\eta_0 = 0{,}4$ et $\gamma = 0{,}5$, on obtient 0,4, puis 0,2, puis 0,1 : une moitié à chaque pas, bien plus brutal que les valeurs habituelles, très proches de 1.

> ✋ **Arrête-toi — un chemin borné** — Avec ce planning ($\eta_0 = 0{,}4$, $\gamma = 0{,}5$), que vaut la somme de **tous** les learning rates, jusqu'à l'infini ? Que dit-elle du chemin que les poids peuvent encore parcourir si le gradient reste plus petit que 1 ?
> Écris ta réponse avant de lire la suite.
>
> <details><summary>Réponse</summary>
>
> $\eta_0/(1 - \gamma) = 0{,}8$, une série géométrique (0B). Chaque pas déplace un poids d'au plus $\eta_k \times 1$ : le chemin total est borné par 0,8. Un fond plus lointain ne sera jamais atteint.
>
> </details>

C'est le revers de la médaille : une décroissance trop rapide arrête la bille avant le fond.

### 19.3.3 · Les plannings de décroissance ⏩

Le choix de la façon dont $\eta$ change s'appelle un **planning** (*schedule*), compté en epochs ou en pas de mise à jour :
- **exponentiel** : $\eta$ multiplié par $\gamma$ après chaque epoch ;
- **exponentiel retardé** : $\eta$ constant pendant quelques epochs, puis exponentiel ;
- **par paliers** (*step decay*) : $\eta$ multiplié par $\gamma$ toutes les $s$ epochs, soit $\eta_k = \eta_0 \cdot \gamma^{\lfloor k/s \rfloor}$ ;
- **sur l'erreur** : on ne baisse $\eta$ que quand l'erreur de validation cesse de diminuer (`ReduceLROnPlateau` dans PyTorch) ;
- **warmup puis cosinus** : le planning des grands modèles d'aujourd'hui (§19.8).

Le *bold driver*, plus ancien, ajuste $\eta$ après chaque epoch selon que la loss a baissé (un peu plus grand) ou monté (divisé par deux) ; il a presque disparu (palier 🌟 de 🔨 19.15). Tous ont des réglages à fixer avant l'entraînement (ou à chercher, ch. 15).

![Trois plannings sur 120 pas, constant, par paliers et warmup puis cosinus, avec en dessous un poids qui descend une parabole avec des gradients bruités sous chacun : à pas constant il s'agite jusqu'au bout, par paliers il se calme marche après marche, avec le cosinus il démarre doucement et se pose](figures/anim_plannings.gif)

*Regarde la fin : seul un planning qui finit petit laisse le poids se poser malgré le bruit, et le warmup lui évite le grand saut du premier pas. — [version fixe](figures/anim_plannings.png) · [pas à pas](figures/anim_plannings_pas.png) · à ton rythme dans le notebook (cellule 🎞️)*

> 🕰️ **Mise à jour (2026) — les plannings de learning rate** — **En 2018 :** décroissance exponentielle, retardée, par paliers, sur l'erreur, bold driver. · **Aujourd'hui :** un **warmup** linéaire suivi d'une **décroissance en cosinus** (ou linéaire) pour les grands modèles ; aussi le *one-cycle* et le *warmup-stable-decay* (un long palier, puis une décroissance courte), comptés en **pas** plutôt qu'en epochs. · **Faut-il quand même l'apprendre ?** Oui : ce sont les mêmes idées, et le §19.8 te les fait coder. · *Source :* [`torch.optim.lr_scheduler`](https://docs.pytorch.org/docs/2.11/optim.html#how-to-adjust-learning-rate), [plannings de Hugging Face](https://huggingface.co/docs/transformers/main_classes/optimizer_schedules), [Touvron et coll., « LLaMA » (§2.3)](https://arxiv.org/abs/2302.13971)

<details>
<summary>Les plannings de PyTorch et de Hugging Face, en détail (≈ 1 min)</summary>

LLaMA (Touvron et coll., 2023) prend 2 000 pas de warmup et finit à 10 % du learning rate maximal. PyTorch fournit `ExponentialLR`, `StepLR`, `CosineAnnealingLR`, `LinearLR`, `SequentialLR`, `OneCycleLR` et `ReduceLROnPlateau` dans `torch.optim.lr_scheduler` ; Hugging Face, `get_cosine_schedule_with_warmup` et `get_wsd_schedule`. Le bold driver vient des notes de cours de G. Orr : $\eta$ augmenté de 1 à 5 % si la loss baisse, divisé par deux si elle monte de plus qu'une petite tolérance.

</details>

## 19.4 · Les stratégies de mise à jour

Combien d'exemples servent à chaque mise à jour ? Trois réponses, déjà esquissées au ch. 18 (§18.12.5). Un banc d'essai classique pour les comparer : 300 points de **lunes**, un petit réseau à trois couches cachées et un learning rate constant de 0,01 ; on trace l'erreur après chaque epoch (🔬 19.25 le refait).

### 19.4.1 · La descente de gradient par batch

On attend d'avoir évalué **tous** les exemples, puis on fait une seule mise à jour avec leur gradient moyen : c'est la **descente par batch** (le nom vient du *batch processing* des premiers ordinateurs). La courbe d'erreur est lisse : une chute, souvent un long passage presque plat (une selle ou un quasi-plateau), puis une nouvelle chute. Son défaut : une seule mise à jour par passage sur toutes les données, alors que quelques centaines d'exemples suffisent souvent à estimer la direction de la pente. Elle exige aussi de garder **tous** les exemples sous la main : c'est un algorithme **hors ligne** (*offline*), même si rien n'empêche d'accumuler le gradient morceau par morceau.

### 19.4.2 · La descente stochastique (SGD) ⏩

À l'autre extrême, on met à jour les poids après **chaque** exemple : c'est la **descente de gradient stochastique** (SGD, *stochastic gradient descent*). Le gradient d'un seul exemple est une estimation **bruitée** de celui de tout le dataset, et l'ordre des exemples est tiré au hasard, d'où le mot « stochastique ». La courbe d'erreur est irrégulière, avec parfois des pics spectaculaires, mais elle atteint 0 en bien moins d'epochs que le batch.

Attention à la comparaison : une epoch de SGD sur 300 exemples, c'est 300 mises à jour. Le nombre d'epochs ne dit pas le temps passé ; il faut compter les mises à jour, et le temps de chacune. SGD est un algorithme **en ligne** (*online*) : il traite chaque exemple dès qu'il arrive. Ce bruit est une arme à double tranchant, utile pour quitter une selle, gênant pour se poser et pour lire la courbe d'erreur.

### 19.4.3 · La descente par mini-batches

Le compromis : une mise à jour après un **mini-batch** de quelques dizaines à quelques centaines d'exemples. Avec 300 exemples et des mini-batches de 32, une epoch fait 10 mises à jour (la dernière sur 12 exemples) ; la courbe est presque lisse, et les calculs d'un mini-batch se font en parallèle. C'est la méthode de presque tous les entraînements, au point que « SGD » désigne d'habitude la descente **par mini-batches** (`torch.optim.SGD` ne sait même pas combien d'exemples ont servi au gradient qu'il reçoit).

![Une epoch sur 300 exemples découpée de trois façons : par batch, un seul bloc et 1 mise à jour ; en descente stochastique, 300 mises à jour ; par mini-batches de 32, dix blocs dont le dernier de 12 exemples, donc 10 mises à jour](figures/strategies_mise_a_jour.png)

*À regarder : chaque bloc se termine par une mise à jour. Les trois stratégies lisent les mêmes 300 exemples ; seul change le nombre de corrections qu'elles en tirent.*

> 🔗 **Lien avec le ch. 18** — Ta boucle de 18.19 faisait de la descente stochastique (`batch_size=1`) et le corrigé du défi MNIST de 18.29 des mini-batches de 64. Le gradient moyen d'un mini-batch, $\mathbf A_{\text{prev}}^\top\boldsymbol{\Delta}$ ($\boldsymbol{\Delta}$ porte déjà le $\frac1n$), est celui de `mlp_backward` ; l'optimiseur reçoit ces gradients et ne change rien à leur calcul.

## 19.5 · Les variantes de la descente de gradient ⏩

La descente par mini-batches a trois faiblesses (la synthèse de S. Ruder, 2016, les liste) : $\eta$ est difficile à choisir à l'avance, comme son planning ; le même $\eta$ s'applique à tous les poids, alors que chacun aurait peut-être besoin du sien ; et les selles presque plates ou les plateaux font ramper. Les variantes qui suivent attaquent ces trois problèmes. Regarde-les d'abord courir.

![Quatre billes partent du même point d'une vallée étroite (courbures 0,2 et 20) et font 60 pas : SGD zigzague d'un bord à l'autre et avance à peine le long du fond ; le momentum et Nesterov ondulent puis filent vers le minimum ; Adam part en diagonale, à pas réguliers, et dépasse un peu le fond ; à droite, la loss de chacune et les tampons du momentum et d'Adam](figures/anim_course_optimiseurs.gif)

*Regarde la bille bleue : chaque pas la renvoie de l'autre côté de la vallée, alors que la vitesse du momentum, faite de gradients qui s'annulent d'un bord à l'autre, ne garde que la composante le long du fond. — [version fixe](figures/anim_course_optimiseurs.png) · [pas à pas](figures/anim_course_optimiseurs_pas.png) · au ralenti dans le lecteur du notebook (cellule 🎞️)*

Chaque bille a son learning rate (écrit dans l'image), parce qu'un même $\eta$ ne veut pas dire la même chose pour SGD, pour le momentum, dont le pas effectif est plus grand, et pour Adam, qui avance d'environ $\eta$ par pas sur chaque axe. Pour chacune, la fiche donne la **formule de PyTorch**, celle que ta librairie `optim.py` doit suivre exactement. À partir d'ici, « SGD » veut dire « par mini-batches ».

### 19.5.1 · Le momentum ⏩

Le ch. 5 a présenté la descente comme une bille qui roule sur le paysage. Une vraie bille a de l'**inertie** : lancée dans une direction, elle continue tant que rien ne la freine. C'est ce qui lui fait traverser un plateau après une descente, là où une descente « au gradient » s'arrêterait net.

Le **momentum** (B. Polyak, 1964 ; N. Qian, 1999) ajoute à chaque pas une part du pas précédent. On l'écrit souvent avec le changement de poids $\Delta_t$ : $\Delta_t = \gamma \cdot \Delta_{t-1} - \eta \cdot g_t$, puis $w_{t+1} = w_t + \Delta_t$, avec $\gamma$ entre 0 et 1, souvent 0,9. PyTorch range autrement les mêmes ingrédients : il garde une **vitesse** $b$, la somme amortie des gradients, et applique $\eta$ après coup.

> ✋ **Arrête-toi — la vitesse sur une pente constante** — Le gradient vaut 1 à chaque pas, et la vitesse se met à jour par $b \leftarrow 0{,}9 \cdot b + g$ en partant de $b = 1$. Vers quoi tend $b$ ? Combien de fois plus long que celui de la descente vanille le pas $\eta \cdot b$ finit-il par être ?
> Écris ta réponse avant de lire la suite.
>
> <details><summary>Réponse</summary>
>
> $b$ tend vers $1/(1 - 0{,}9) = 10$ (la limite vérifie $b = 0{,}9 \cdot b + 1$) : le pas finit dix fois plus long. D'où le **pas effectif** $\eta/(1 - \mu)$, à surveiller quand on monte $\mu$.
>
> </details>

$$b_t = \mu \cdot b_{t-1} + g_t \quad (b_1 = g_1), \qquad w_{t+1} = w_t - \eta \cdot b_t .$$

Le coefficient s'appelle `momentum` ($\mu$). Avec $\mu = 0$, on retrouve la descente vanille. Les deux écritures donnent les mêmes poids tant que $\eta$ est **constant** ; avec un planning, elles diffèrent (✏️ 19.2 te fait trouver pourquoi).

Sur une vallée, la bille dépasse le fond et **continue de monter** de l'autre côté alors que le gradient la tire vers le bas, puis redescend en dépassant de moins en moins. Bien dosé, le momentum traverse un plateau et se pose quand même au fond ; trop fort, il dépasse le fond de plus en plus loin (jusqu'où ? c'est 🔮 19.20) ; trop faible, il ne traverse pas les plateaux. Sur une vallée étroite, il a un autre effet, celui de la course : les gradients qui changent de signe d'un pas à l'autre (le zigzag d'un bord à l'autre) s'annulent en partie dans $b$, ceux qui gardent leur signe (le long du fond) s'additionnent. Le prix : un hyperparamètre de plus, à régler.

### 19.5.2 · Le momentum de Nesterov ⏩

Le **momentum de Nesterov** (*Nesterov accelerated gradient*, Y. Nesterov, 1983) prend le gradient ailleurs qu'au point courant. Puisque l'élan va de toute façon nous déplacer de $\gamma \cdot \Delta_{t-1}$, on calcule le gradient au point **anticipé** $w_t + \gamma \cdot \Delta_{t-1}$ :

$$\Delta_t = \gamma \cdot \Delta_{t-1} - \eta \cdot \nabla L(w_t + \gamma \cdot \Delta_{t-1}), \qquad w_{t+1} = w_t + \Delta_t .$$

Si l'élan s'apprête à faire dépasser le fond, le gradient du point anticipé pointe déjà en arrière et **freine** plus tôt : on dépasse moins, sans hyperparamètre de plus. Mais calculer un gradient en un point où le réseau n'est pas posé est malcommode : la passe arrière se fait aux poids courants. Les bibliothèques font donc un **changement de variable** qui permet de prendre le gradient au point courant (✏️ 19.3 te fait trouver lequel). PyTorch (`SGD(..., nesterov=True)`) écrit :

$$b_t = \mu \cdot b_{t-1} + g_t \quad (b_1 = g_1), \qquad w_{t+1} = w_t - \eta \cdot (g_t + \mu \cdot b_t).$$

Le pas combine le gradient du moment et la vitesse **déjà mise à jour** : c'est un « coup d'œil » en avant d'un pas.

> 🕰️ **Mise à jour (2026) — la formulation de Nesterov** — **En 2018 :** le gradient au point anticipé $w + \gamma\Delta$. · **Aujourd'hui :** PyTorch, TensorFlow et les autres le prennent **au point courant**, par un changement de variable (Bengio, Boulanger-Lewandowski et Pascanu, 2013), et le momentum de `torch.optim.SGD` applique $\eta$ **après** la vitesse. · **Faut-il quand même l'apprendre ?** Oui : l'intuition (freiner avant de dépasser) est la bonne, et savoir qu'il existe deux conventions évite de mal recopier une formule. · *Source :* [`torch.optim.SGD`](https://docs.pytorch.org/docs/2.11/generated/torch.optim.SGD.html), [Sutskever et coll., ICML 2013](https://proceedings.mlr.press/v28/sutskever13.html), [Bengio et coll.](https://arxiv.org/abs/1212.0901)

### 19.5.3 · Adagrad ⏩

Jusqu'ici, tous les poids partagent le même $\eta$. Les algorithmes dont le nom commence par « Ada » (pour *adaptive*) donnent à chaque poids son **propre** pas effectif. **Adagrad** (J. Duchi, E. Hazan et Y. Singer, 2011) garde, pour chaque poids, la somme de ses gradients au carré, et divise le gradient par la racine de cette somme.

> ✋ **Arrête-toi — deux pas d'Adagrad** — Un poids reçoit les gradients 4, puis 3. L'accumulateur part de 0 et chaque pas vaut $\eta \cdot g/\sqrt{s}$, où $s$ est la somme des carrés reçus jusque-là (pas en cours compris). Que valent les deux pas, en fonction de $\eta$ ?
> Écris ta réponse avant de lire la suite.
>
> <details><summary>Réponse</summary>
>
> $s$ vaut 16 puis 25 : les pas valent $\eta \cdot 4/4 = \eta$, puis $\eta \cdot 3/5 = 0{,}6 \cdot \eta$. Le premier pas vaut $\eta$ quelle que soit la taille du gradient ; ensuite, la somme qui grandit rapetisse les pas.
>
> </details>

En formule :

$$s_t = s_{t-1} + g_t^2 \quad (s_0 = 0), \qquad w_{t+1} = w_t - \eta \cdot \frac{g_t}{\sqrt{s_t} + \epsilon}.$$

Le petit $\epsilon$ (`eps`, $10^{-10}$ par défaut dans PyTorch) évite une division par zéro et s'ajoute **après** la racine ; `initial_accumulator_value` donne la valeur de départ de $s$. Un poids qui reçoit souvent de grands gradients voit ses pas se réduire ; un poids rarement sollicité (une feature rare) garde de grands pas quand son tour vient. Mais la somme ne fait que **grandir** : tous les pas finissent par rétrécir, comme avec une décroissance du learning rate, poids par poids. Adagrad rend $\eta$ moins critique en corrigeant les différences d'échelle entre poids, mais $\eta$ fixe toujours la taille de **tous** les pas : un $\eta$ dix fois trop grand reste dix fois trop grand.

### 19.5.4 · RMSprop (et Adadelta) ⏩

Pour que les pas ne rétrécissent pas indéfiniment, on remplace la somme par une **moyenne mobile exponentielle**, qui oublie peu à peu les vieux gradients. **RMSprop**, proposé par G. Hinton dans un cours en ligne vers 2012 (une diapositive, jamais un article), écrit :

$$v_t = \alpha \cdot v_{t-1} + (1 - \alpha) \cdot g_t^2 \quad (v_0 = 0), \qquad w_{t+1} = w_t - \eta \cdot \frac{g_t}{\sqrt{v_t} + \epsilon}.$$

$\sqrt{v_t}$ est la **moyenne quadratique** récente (*root mean square*, RMS) des gradients : on divise chaque gradient par sa taille habituelle, si bien qu'un poids qui reçoit de grands gradients fait des pas modérés, et un poids aux petits gradients des pas plus grands. Le coefficient $\alpha$ dit la longueur de la mémoire ; dans PyTorch, c'est `alpha`, **0,99** par défaut, avec `lr=0.01` et `eps=1e-8`. Avec $\alpha = 0{,}99$, le gradient du jour ne pèse que pour 1 % dans la nouvelle moyenne. Le « prop » vient de **Rprop** (*resilient backpropagation*, 1993), dont RMSprop est une version par mini-batches.

> 🧮 **Rappel maths — la moyenne mobile exponentielle** — Une **moyenne mobile exponentielle** (EMA, *exponential moving average*) d'une suite $x_1, x_2, \dots$ se met à jour par $m_t = \beta \cdot m_{t-1} + (1 - \beta) \cdot x_t$, avec $0 \le \beta < 1$. En déroulant, $m_t = (1 - \beta) \cdot (x_t + \beta \cdot x_{t-1} + \beta^2 \cdot x_{t-2} + \dots)$, plus $\beta^t m_0$ : chaque valeur passée compte, avec un poids qui décroît **géométriquement** avec son âge, sans jamais s'annuler tout à fait. Ce n'est pas une fenêtre de taille fixe, mais elle s'en approche : sa **mémoire effective** est d'environ $1/(1 - \beta)$ valeurs (une dizaine pour $\beta = 0{,}9$). Partie de $m_0 = 0$, elle **commence trop près de 0** : la somme des poids des $t$ premières valeurs vaut $1 - \beta^t$, et non 1 ; diviser par $1 - \beta^t$ corrige ce biais, c'est ce que fera Adam. Tu le démontreras dans ∂ 19.8.

![À gauche, une suite bruitée de moyenne 1, sa moyenne mobile pour β = 0,8 et 0,95, qui partent de 0 et mettent du temps à rejoindre 1, et les mêmes divisées par 1 − β^t, qui sont au bon niveau dès le départ ; à droite, les poids (1 − β)β^k des valeurs passées selon leur âge, qui décroissent bien plus lentement pour β = 0,95](figures/moyenne_mobile.png)

*À regarder : les courbes pleines partent de 0 et rampent vers 1 ; divisées par* $1 - \beta^t$ *(tiretés), elles sont au bon niveau dès le premier pas.*

**Adadelta** (M. Zeiler, 2012) ajoute à RMSprop une seconde moyenne mobile, celle des **pas** eux-mêmes, qui remplace $\eta$ ; on ne le rencontre plus guère (sa formule est dans l'annexe « Pour aller plus loin », et l'écrire est un palier 🌟 de 🔨 19.17).

> ⚠️ **Piège classique — le `lr` d'Adadelta, et la fenêtre qui n'en est pas une** — Ces moyennes ne sont pas des fenêtres glissantes où l'on « ajoute le nouveau et retire le plus ancien » : toutes les valeurs passées comptent, de moins en moins. Et ce qui définit Adadelta, c'est la moyenne des pas : dans PyTorch, son `lr` multiplie un pas déjà complet et vaut 1,0 par défaut ; le régler à 0,01 « comme Adagrad » rend l'entraînement cent fois plus lent.

### 19.5.5 · Adam ⏩

Adagrad et RMSprop ne gardent, pour leur échelle, que les carrés des gradients, qui perdent leur **signe**. **Adam** (*adaptive moment estimation*, D. Kingma et J. Ba, 2014 ; ICLR 2015) garde en plus une moyenne mobile des gradients eux-mêmes : deux **moments**, une moyenne $m$ (le premier moment) et une moyenne des carrés $v$ (le second moment), toutes deux partant de 0 et corrigées de leur biais de départ.

> ✋ **Arrête-toi — des signes qui alternent** — Un poids reçoit pendant longtemps des gradients $+1, -1, +1, -1\dots$ Sa moyenne mobile $\hat m$ (avec $\beta_1 = 0{,}9$) est-elle proche de 0 ou de 1 ? Et la racine de la moyenne des carrés, $\sqrt{\hat v}$ ? Le pas $\eta \cdot \hat m/\sqrt{\hat v}$ est-il grand ou petit ?
> Écris ta réponse avant de lire la suite.
>
> <details><summary>Réponse</summary>
>
> $\hat m$ reste près de 0 (environ $\pm 0{,}05$ : les signes s'annulent), $\sqrt{\hat v} = 1$ (les carrés valent tous 1), donc le pas est minuscule. Quand les signes s'accordent, $\hat m$ remonte vers 1 et le pas vers $\eta$.
>
> </details>

![Un poids reçoit un gradient qui alterne de signe pendant 12 pas, puis garde le même signe : les pas de SGD alternent ; la vitesse du momentum reste petite puis se remplit ; pour Adam, m̂ reste près de 0 puis monte vers 1 tandis que √v̂ reste à 1, et le pas d'Adam passe de presque rien à presque η](figures/anim_tampons.gif)

*Suis les jauges de droite : quand les signes alternent, la vitesse et* $\hat m$ *se vident ; quand ils s'accordent, elles se remplissent, et* $\sqrt{\hat v}$*, lui, ne voit que la taille. — [version fixe](figures/anim_tampons.png) · [pas à pas](figures/anim_tampons_pas.png) · à ton rythme dans le notebook (cellule 🎞️)*

$$m_t = \beta_1 m_{t-1} + (1 - \beta_1) \cdot g_t, \qquad v_t = \beta_2 v_{t-1} + (1 - \beta_2) \cdot g_t^2,$$
$$\hat m_t = \frac{m_t}{1 - \beta_1^t}, \qquad \hat v_t = \frac{v_t}{1 - \beta_2^t}, \qquad w_{t+1} = w_t - \eta \cdot \frac{\hat m_t}{\sqrt{\hat v_t} + \epsilon}.$$

Ses auteurs proposent $\beta_1 = 0{,}9$, $\beta_2 = 0{,}999$ et $\epsilon = 10^{-8}$, les valeurs par défaut de PyTorch, avec `lr=1e-3`. Lire la formule : $\hat m$ est un **momentum** (la direction, lissée), $\sqrt{\hat v}$ une **échelle** propre à chaque poids, comme dans RMSprop ; leur rapport est sans unité et, tant que les gradients gardent le même signe et la même taille, il vaut à peu près 1 : chaque poids bouge d'environ $\eta$ par pas. La correction de biais remet les deux moyennes au bon niveau dès le premier pas ; sans elle, elles partiraient de valeurs bien trop proches de 0, et pas dans la même proportion. ✏️ 19.5 te fait chiffrer ce que vaut alors le premier pas, ∂ 19.8 le démontrer.

> ⚠️ **Piège classique — ce qu'Adam fait de ses deux moyennes** — La moyenne des gradients **remplace le gradient** dans la mise à jour (c'est un momentum) ; seule la moyenne des carrés sert d'échelle. Et la **correction de biais** fait partie de l'algorithme (§3 de l'article) : l'oublier, c'est fausser tous les premiers pas (🐛 19.22).

En pratique, on change rarement $\beta_1$ et $\beta_2$ ; le learning rate reste l'hyperparamètre qui compte. Une exception fréquente : les grands modèles de langage prennent souvent $\beta_2 = 0{,}95$, pour une mémoire plus courte de l'échelle.

## 19.6 · Choisir un optimiseur ⏩

Sur un petit problème comme les lunes, SGD avec Nesterov peut battre Adam ; sur des problèmes plus compliqués, c'est souvent l'inverse, et RMSprop et Adam se valent souvent, Adam étant un bon point de départ. Pourquoi tant d'optimiseurs ? Parce qu'il ne peut pas y en avoir un meilleur que tous les autres partout : c'est le **théorème No Free Lunch** (D. Wolpert et W. Macready, 1997), que le ch. 11 t'a présenté. Il ne dit pas que tous se valent : sur un problème donné, ils diffèrent, et l'on cherche le meilleur, lui et ses réglages, par une recherche d'hyperparamètres (ch. 15).

> 🔗 **Lien avec le ch. 11 — ce que le No Free Lunch ne dit pas** — Le théorème dit que, **en moyenne sur toutes les fonctions possibles**, tous les algorithmes de recherche ont les mêmes performances. Or les losses des réseaux ne sont pas des fonctions quelconques : elles sont lisses par morceaux, et leurs gradients disent quelque chose. Le théorème interdit un champion universel, pas des préférences fondées sur l'expérience pour une famille de problèmes. Et une comparaison dépend beaucoup de l'effort de réglage de chacun : D. Choi et ses coauteurs (2019) montrent qu'avec assez de réglage, un optimiseur plus général (Adam, qui peut imiter le momentum) ne fait jamais moins bien que ceux qu'il contient ; bien des classements publiés tenaient surtout à un réglage inégal.

> 🕰️ **Mise à jour (2026) — des optimiseurs après Adam** — **En 2018 :** Adam comme aboutissement. · **Aujourd'hui :** **AdamW** (§19.7) est le choix par défaut, des Transformers en particulier ; **SGD avec momentum** reste très compétitif en vision ; des nouveaux venus, **Lion**, **Schedule-Free AdamW**, **Shampoo** et **Muon** (dans PyTorch depuis la version 2.9), reprennent les mêmes briques. · **Faut-il quand même l'apprendre ?** Oui : momentum, moyennes mobiles, normalisation du pas et weight decay découplé se retrouvent dans tous. · *Source :* [Wilson et coll., 2017](https://arxiv.org/abs/1705.08292), [Kasimbeg et coll., ICLR 2025](https://arxiv.org/abs/2502.15015), [`torch.optim.Muon`](https://docs.pytorch.org/docs/2.11/generated/torch.optim.Muon.html)

<details>
<summary>Les optimiseurs après Adam, en détail (≈ 2 min)</summary>

SGD avec momentum (et Nesterov) généralise parfois mieux qu'Adam en vision (A. Wilson et coll., 2017). **Lion** (X. Chen et coll., 2023), trouvé par une recherche automatique de programmes, ne garde qu'un moment et n'utilise que le signe de la mise à jour. **Schedule-Free AdamW** (A. Defazio et coll., 2024) se passe de décroissance programmée (il garde un warmup) et a gagné l'épreuve « auto-réglée » du banc d'essai AlgoPerf de MLCommons, dont l'autre épreuve a été gagnée par **Distributed Shampoo**, qui multiplie le gradient par des matrices calculées à partir des gradients passés (des préconditionneurs), pour corriger les différences de courbure entre directions. **Muon** (K. Jordan, 2024) transforme la mise à jour de chaque matrice de poids en une matrice « orthogonale » (toutes les directions avec la même force) ; il a été repris pour entraîner des grands modèles de langage (J. Liu et coll., Moonshot AI, 2025). Sources : [Chen et coll.](https://arxiv.org/abs/2302.06675), [Defazio et coll.](https://arxiv.org/abs/2405.15682), [Liu et coll.](https://arxiv.org/abs/2502.16982).

</details>

> 🕰️ **Mise à jour (2026) — les valeurs par défaut des bibliothèques** — **En 2018 :** un coefficient de mémoire d'environ 0,9 et un learning rate de départ de 0,01 pour les méthodes adaptatives. · **Aujourd'hui :** dans PyTorch 2.11, `SGD` a `lr=1e-3` ; `Adagrad`, `lr=1e-2`, `eps=1e-10` ; `RMSprop`, `lr=1e-2`, `alpha=0.99`, `eps=1e-8` ; `Adam`, `lr=1e-3`, `betas=(0.9, 0.999)`, `eps=1e-8` ; `AdamW`, les mêmes avec `weight_decay=1e-2`. · **Faut-il quand même l'apprendre ?** Oui, dans la documentation de **sa** bibliothèque : un même nom ne garantit ni les mêmes défauts ni la même formule. · *Source :* [`torch.optim`](https://docs.pytorch.org/docs/2.11/optim.html), [`MLPClassifier`](https://scikit-learn.org/1.6/modules/generated/sklearn.neural_network.MLPClassifier.html)

## 19.7 · AdamW, le weight decay découplé

Le ch. 9 a présenté la pénalité L2 ; écrite $\frac{\lambda}{2}\lVert\mathbf{w}\rVert^2$, elle ajoute $\lambda \cdot \mathbf{w}$ au gradient. Avec la descente vanille, la mise à jour devient $w \leftarrow w - \eta \cdot (g + \lambda w) = (1 - \eta\lambda) \cdot w - \eta \cdot g$ : à chaque pas, le poids est d'abord **rétréci** d'un facteur $1 - \eta\lambda$, puis poussé par le gradient. Rétrécir les poids à chaque pas s'appelle le **weight decay** (*décroissance des poids*).

Avec Adam, les deux ne coïncident plus, comme l'ont montré I. Loshchilov et F. Hutter (2019). Si l'on ajoute $\lambda w$ au gradient (le paramètre `weight_decay` de `torch.optim.Adam`), ce terme passe par les moyennes $m$ et $v$, donc par la division par $\sqrt{\hat v}$ : l'effet de $\lambda$ dépend alors de l'échelle des gradients de chaque poids (✏️ 19.6 te fait voir dans quel sens). **AdamW** **découple** les deux : il rétrécit d'abord le poids, puis fait le pas d'Adam sur le gradient **brut** :

$$w \leftarrow w \cdot (1 - \eta\lambda), \qquad \text{puis le pas d'Adam calculé sur } g_t \text{ seul.}$$

Dans PyTorch, `AdamW` prend `weight_decay=1e-2` par défaut ; depuis la version 2.7, `Adam(..., decoupled_weight_decay=True)` fait la même chose. Attention aux conventions : PyTorch multiplie $\lambda$ par le learning rate courant ($1 - \eta\lambda$), l'article le multiplie par le seul multiplicateur du planning, et le `alpha` de scikit-learn (ch. 9 et 13) est encore une autre échelle. ✏️ 19.6 te fait passer d'une convention à l'autre.

> 🕰️ **Mise à jour (2026) — AdamW** — **En 2018 :** Adam est le dernier optimiseur présenté, et la régularisation passe par un terme de la loss (ch. 9). · **Aujourd'hui :** **AdamW** est l'optimiseur par défaut des Transformers et de la plupart des projets récents (LLaMA : AdamW, $\beta_2 = 0{,}95$, weight decay 0,1) ; on n'applique en général pas le weight decay aux biais ni aux paramètres des normalisations (ch. 20). · **Faut-il quand même l'apprendre ?** Oui : Adam reste la base d'AdamW, et confondre les deux est une erreur classique d'entretien. · *Source :* [Loshchilov et Hutter, ICLR 2019](https://arxiv.org/abs/1711.05101), [`torch.optim.AdamW`](https://docs.pytorch.org/docs/2.11/generated/torch.optim.AdamW.html), [`torch.optim.Adam`](https://docs.pytorch.org/docs/2.11/generated/torch.optim.Adam.html)

## 19.8 · Warmup et décroissance en cosinus

Le planning le plus répandu aujourd'hui a deux temps (l'animation du §19.3.3 le montre). D'abord un **warmup** (*échauffement*) : $\eta$ monte linéairement de 0 à sa valeur maximale pendant $T_w$ pas. Au tout début, les poids sont aléatoires, les gradients grands et désordonnés, et les moyennes d'Adam pas encore fiables ; un grand pas à ce moment peut envoyer le réseau dans une mauvaise région, ou faire exploser la loss. P. Goyal et ses coauteurs (2017) l'ont rendu célèbre pour entraîner avec de très grands mini-batches. Ensuite une **décroissance en cosinus** (d'après le *SGDR* de Loshchilov et Hutter, 2017) : de $T_w$ au dernier pas $T$, $\eta$ suit une demi-arche de cosinus, de $\eta_{\max}$ à $\eta_{\min}$ :

$$\eta_t = \eta_{\max} \cdot \frac{t}{T_w} \ \ (t < T_w), \qquad \eta_t = \eta_{\min} + \tfrac12 \cdot (\eta_{\max} - \eta_{\min})\left(1 + \cos\frac{\pi \cdot (t - T_w)}{T - T_w}\right) \ \ (T_w \le t < T).$$

La demi-arche descend doucement au début, vite au milieu, doucement à la fin : on profite longtemps d'un grand $\eta$, puis on se pose. Exemple : $\eta_{\max} = 0{,}1$, $\eta_{\min} = 0$, $T_w = 10$, $T = 110$ ; au pas 5, $\eta = 0{,}05$ ; au pas 60, à mi-chemin du cosinus, $\cos(\pi/2) = 0$ et $\eta = 0{,}05$ aussi. Ta fonction `cosine_lr` suit la convention de Hugging Face ($\eta = 0$ au pas 0) et reste à $\eta_{\min}$ après $T$, sans redémarrer (le *SGDR* d'origine redémarre, d'où les *warm restarts* de son titre).

## 19.9 · Le gradient clipping

Il arrive qu'un mini-batch produise un gradient énorme : une falaise dans le paysage, un exemple aberrant, et, surtout, les réseaux récurrents du ch. 22, où les gradients se multiplient d'un pas de temps au suivant et peuvent **exploser** (R. Pascanu, T. Mikolov et Y. Bengio, 2013). Un seul pas de cette taille peut ruiner des heures d'entraînement. Le **gradient clipping** par la norme borne la longueur du pas sans en changer la direction.

![Trois gradients et leur version après clipping par la norme : deux, plus longs que le rayon c, sont ramenés sur le cercle en gardant leur direction ; le troisième, plus court, ne change pas](figures/clipping.png)

*À regarder : les flèches longues sont raccourcies jusqu'au cercle sans tourner ; la courte reste telle quelle.*

On calcule la norme **globale** du gradient, celle de tous les gradients de tous les paramètres mis bout à bout, et, si elle dépasse un seuil $c$, on multiplie **tous** les gradients par le même facteur :

$$\mathbf{g} \leftarrow \mathbf{g}\cdot\min\left(1,\ \frac{c}{\lVert\mathbf{g}\rVert_2 + 10^{-6}}\right).$$

Exemple : un gradient $(6 ;\ 8)$, de norme 10, avec $c = 5$, devient environ $(3 ;\ 4)$. Un gradient déjà plus court que $c$ ne change pas. Dans PyTorch, `torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)`, appelé entre `loss.backward()` et `optimizer.step()`, le fait en place et rend la norme d'avant ; ta fonction `clip_grad_norm` fait de même. On voit aussi le clipping **par valeur** (chaque composante bornée à $[-c, c]$), qui change la direction : on lui préfère la norme.

> 🕰️ **Mise à jour (2026) — le gradient clipping** — **En 2018 :** absent. · **Aujourd'hui :** `clip_grad_norm_` est systématique pour les réseaux récurrents et les Transformers ; un seuil de 1,0 est courant pour les grands modèles de langage (LLaMA, par exemple) ; on suit la norme renvoyée comme un signal d'alerte (des pics annoncent souvent une divergence). · **Faut-il quand même l'apprendre ?** Oui : c'est une ligne de code qui évite beaucoup d'entraînements perdus. · *Source :* [`torch.nn.utils.clip_grad_norm_`](https://docs.pytorch.org/docs/2.11/generated/torch.nn.utils.clip_grad_norm_.html), [Pascanu et coll., ICML 2013](https://arxiv.org/abs/1211.5063)

> 💼 **En entreprise** — Une recette de départ très répandue pour un réseau moderne : AdamW (`lr` autour de $10^{-3}$ pour un petit réseau, $3 \times 10^{-4}$ ou moins pour un grand ; weight decay de 0,01 à 0,1, pas sur les biais), un warmup de quelques centaines à quelques milliers de pas, une décroissance en cosinus, et un clipping à 1,0 ; puis on règle d'abord le learning rate (balayage logarithmique, ch. 18). Pour un CNN de vision, SGD avec momentum 0,9 (et Nesterov) et une décroissance par paliers ou en cosinus reste un excellent choix. Note toujours l'optimiseur, ses hyperparamètres et le planning dans le compte rendu d'une expérience : ils changent le résultat autant que l'architecture.

## Les pièges classiques ⚠️ (récapitulatif)

<details>
<summary>Le tableau des douze pièges (≈ 3 min)</summary>

| Piège | Exemple | Ce qu'il faut faire |
|---|---|---|
| Comparer au nombre d'epochs | « SGD converge en 13 epochs, le batch en 3 000 » | compter les **mises à jour** et le **temps** ; une epoch de SGD coûte autant de pas que d'exemples |
| Un $\eta$ trop grand pour la courbure | la loss oscille, puis vaut `nan` | baisser $\eta$ d'un facteur 3 à 10 ; standardiser les features ; un warmup |
| Un planning trop rapide | $\gamma = 0{,}9$ par pas pendant des milliers de pas : $\eta$ tombe à presque rien | compter en epochs, ou prendre $\gamma$ très proche de 1 ; vérifier la courbe de $\eta$ |
| Mélanger les conventions du momentum | $\Delta = \gamma\Delta - \eta g$ codé avec un planning à la place de la formule de PyTorch | une seule convention, celle de sa bibliothèque ; elles ne coïncident qu'à $\eta$ constant |
| Trop de momentum | $\mu = 0{,}99$ avec le $\eta$ qui marchait sans momentum : la loss oscille longtemps (ou ne se pose pas) | le pas effectif vaut environ $\eta/(1 - \mu)$ : baisser $\eta$ quand on monte $\mu$ ; 0,9 est un bon départ |
| Oublier la correction de biais d'Adam | des premiers pas trop grands (ou trop petits) | diviser $m$ et $v$ par $1 - \beta^t$, avec le **nouveau** $t$ (1 au premier pas) |
| `eps` au mauvais endroit | $\sqrt{v + \epsilon}$ pour Adam, ou $\sqrt{v} + \epsilon$ pour Adadelta | lire le pseudo-code : hors de la racine pour Adagrad, RMSprop et Adam, dedans pour Adadelta |
| Adadelta avec `lr=0.01` | un entraînement cent fois trop lent | le `lr` d'Adadelta est un multiplicateur : laisser 1,0 |
| Adam + `weight_decay` pris pour AdamW | une régularisation faible et inégale | `AdamW`, ou `Adam(decoupled_weight_decay=True)` ; convertir $\lambda$ selon la convention |
| Un tampon recréé à chaque pas | `opt = Adam(params)` dans la boucle | créer l'optimiseur **une fois**, avant la boucle ; ses tampons portent la mémoire |
| Mise à jour hors place en NumPy | `p = p - lr * g` : le réseau ne change pas | `p -= lr * g` modifie le tableau que le réseau utilise |
| Clipper chaque tableau à part | une norme par couche au lieu de la norme globale | une seule norme sur tous les gradients, un seul facteur |

</details>

## Liens avec les autres chapitres 🔗

- **0B** : les suites géométriques ($\gamma^k$, $\beta^t$, la somme bornée d'une décroissance exponentielle), le cosinus du planning, la norme L2 du clipping.
- **Ch. 5** : minima, maxima, plateaux et points selles ; la descente de gradient et la fonction de Rosenbrock, sur laquelle tu feras courir tes optimiseurs (🔬 19.26) ; la hessienne promise y prend ici son sens, comme matrice des courbures.
- **Ch. 9** : la régularisation L2 et ses conventions ($\lambda$, `alpha`) : le weight decay en est la version « mise à jour ».
- **Ch. 11** : le théorème No Free Lunch ; **ch. 12** : la standardisation, qui réduit le conditionnement de la loss ; **ch. 15** : la recherche d'hyperparamètres, pour régler $\eta$, $\mu$ et le planning.
- **Ch. 16 et 18** : `init_mlp` et `mlp_backward` donnent les poids et les gradients que tes optimiseurs reçoivent ; le learning rate et la parabole du ch. 18 (§18.11) sont le point de départ de ce chapitre.
- **Ch. 20** : les mêmes optimiseurs dans PyTorch (`torch.optim`), avec `zero_grad()`, `step()`, les plannings de `lr_scheduler` et la batchnorm, qui change aussi la géométrie de la loss ; **ch. 22** : le clipping pour les réseaux récurrents ; **bonus B3 et B4** : AdamW, warmup et cosinus pour les Transformers.

## Guide de lecture et de travail

**Lecture.** Toute la fiche est lue par tous les parcours ; les sections marquées ⏩ sont celles qu'exercent les exercices du **parcours rapide**. Réponds à chaque ✋ avant de déplier sa réponse, regarde chaque animation avant la formule qui suit, et refais les mini-exemples sur papier.

**Travail.** Les exercices ✏️ 19.2 à 19.5 sont le cœur du chapitre : fais-les avant d'écrire la moindre ligne d'`optim.py`, car les tests de ta librairie comparent tes optimiseurs à ceux de PyTorch au dix-milliardième près, et une convention mal comprise ne se rattrape pas en tâtonnant. Dans le notebook, écris les optimiseurs dans l'ordre (SGD, Momentum et Nesterov, puis Adagrad et RMSprop, puis Adam et AdamW), en lançant leurs tests à chaque étape ; quand un pas diffère de PyTorch, la vérification te dit lequel et pourquoi. Les questions du notebook marquées « dans tes notes » se notent dans ta copie `06_mes_reponses.md`.

## Pour aller plus loin

<details>
<summary>📚 Pour aller plus loin — lectures (≈ 1 min)</summary>

- S. Ruder, [« An overview of gradient descent optimization algorithms »](https://arxiv.org/abs/1609.04747) (2016) : la synthèse de référence, avec toutes les formules (en anglais, gratuit).
- G. Goh, [« Why Momentum Really Works »](https://distill.pub/2017/momentum/), *Distill* (2017) : le momentum sur une parabole, avec des figures interactives où tu règles $\eta$ et $\mu$ ; tout ce que ∂ 19.7 démontre, en images.
- A. Karpathy, [notes du cours CS231n sur l'entraînement](https://cs231n.github.io/neural-networks-3/) : réglage du learning rate, plannings, momentum et optimiseurs adaptatifs, avec des conseils pratiques.
- I. Goodfellow, Y. Bengio et A. Courville, *Deep Learning*, [chapitre 8 « Optimization for Training Deep Models »](https://www.deeplearningbook.org/contents/optimization.html) : la version rigoureuse de ce chapitre, avec la hessienne, le conditionnement et les points selles.
- La documentation de [`torch.optim`](https://docs.pytorch.org/docs/2.11/optim.html), dont chaque page donne le pseudo-code exact de l'optimiseur : c'est la référence de ta librairie (🛠️ 19.13).

</details>

<details>
<summary>📚 Pour aller plus loin — Adadelta, sa formule et son histoire (≈ 1 min)</summary>

M. Zeiler (2012) remarque que le pas $\eta \cdot g/\sqrt{v}$ de RMSprop n'a pas l'unité d'un poids (le gradient et $\sqrt{v}$ ont la même, ils s'annulent ; seul $\eta$ porte l'unité). Il remplace donc $\eta$ par la racine d'une **seconde** moyenne mobile, celle des **pas** eux-mêmes :

$$v_t = \rho \cdot v_{t-1} + (1 - \rho) \cdot g_t^2, \qquad \Delta w_t = -\frac{\sqrt{u_{t-1} + \epsilon}}{\sqrt{v_t + \epsilon}}\ g_t, \qquad u_t = \rho \cdot u_{t-1} + (1 - \rho) \cdot \Delta w_t^2,$$

avec $v_0 = u_0 = 0$, puis $w_{t+1} = w_t + \eta \cdot \Delta w_t$. Ici, $\epsilon$ est **sous** les deux racines : au départ, c'est lui qui fixe la taille des premiers pas (la racine de $u_0 + \epsilon$). L'algorithme d'origine n'a **pas de learning rate** ; PyTorch garde un multiplicateur `lr`, 1,0 par défaut, avec `rho=0.9` et `eps=1e-6` ; Keras part de 0,001 et conseille 1,0 pour retrouver l'article. Le palier 🌟 de 🔨 19.17 te le fait écrire.

</details>

<details>
<summary>📖 Si tu lis Glassner — chapitre 19 (vol. 1, p. 805-871)</summary>

**Correspondance.** Les sections 19.1 à 19.6 de la fiche portent les numéros du livre ; les sections 19.7 (AdamW), 19.8 (warmup et cosinus) et 19.9 (clipping), les encadrés 🧮 et le récapitulatif des pièges n'existent que dans la fiche. Le livre décrit chaque optimiseur avec des flèches sur une courbe, presque sans équation : ses 65 pages sont aux deux tiers des figures. Repères : la surface d'erreur et ses formes (p. 807-813, figures 19.1 à 19.4, Dauphin et coll. pour les selles), la courbe d'erreur lissée (p. 814-817, figures 19.5 à 19.8), la vallée en gaussienne renversée (p. 817-819, figures 19.9 et 19.10), le pas constant de $1/8$ qui rebondit (p. 819-821, figures 19.11 à 19.19 ; 🎨 19.21 les refait), la décroissance exponentielle de $\eta_0 = 1/8$ avec $\gamma = 0{,}8$ (p. 829-832, figures 19.20 à 19.24), les plannings (p. 832-836, figure 19.25, d'après les notes de G. Orr pour le bold driver), le banc d'essai des lunes (300 points, réseau à 12, 13 et 13 neurones, $\eta = 0{,}01$, figure 19.26) avec ses chiffres : batch ≈ 20 000 epochs, SGD ≈ 400 (pic vers l'epoch 225), mini-batch de 32 ≈ 5 000 (p. 836-846, figures 19.27 à 19.31), le momentum ($\gamma = 0{,}7$ dans les figures, ≈ 600 epochs sur les lunes, p. 847-856, figures 19.32 à 19.40), Nesterov (≈ 425 epochs d'après le texte, sept pas pour se poser, p. 856-862, figures 19.41 à 19.45), Adagrad (≈ 8 000 epochs), Adadelta (≈ 2 500), Adam (≈ 900) (p. 862-867, figures 19.46 à 19.48), et le bilan (p. 868-869, figure 19.49 : Nesterov l'emporte sur les lunes, Adam second). Le livre suit la synthèse de S. Ruder et cite les notes de cours de CS231n.

**Le livre, corrigé.** Les quatre encadrés de la fiche d'origine, résumés ; le texte complet est dans `annexes/errata_livre.md#ch19`.

> ⚠️ **Le livre, corrigé — une surface sur quoi ?** — p. 808 : la surface d'erreur est définie sur les sorties des neurones ; c'est sur les **poids** que l'optimiseur se déplace (⚠️ du §19.2).

> ⚠️ **Le livre, corrigé — des valeurs « approchant 1 »** — p. 816, 821 : l'échelle de $\eta$ est fixée par la courbure, pas par 1 (⚠️ du §19.2.2) ; les renvois au « chapitre 8 » du §19.2 visent le ch. 18 du livre, et le « chapitre 19 » du début du §19.4 aussi.

> ⚠️ **Le livre, corrigé — Adadelta, RMSprop et leurs paramètres** — p. 864-866 : une fenêtre glissante au lieu d'une moyenne mobile exponentielle ; ce qu'il appelle Adadelta est RMSprop, sans la moyenne des pas qui le définit ; d'où le conseil faux d'un `lr` de 0,01 ; le « prop » vient de Rprop, pas d'un ajustement « propagé » (⚠️ du §19.5.4).

> ⚠️ **Le livre, corrigé — ce qu'Adam fait de ses deux moyennes** — p. 866 : la moyenne des gradients ne sert pas d'échelle, elle remplace le gradient ; la correction de biais n'est pas mentionnée (⚠️ du §19.5.5).

**Ce que le livre fait autrement.** Il écrit le momentum $\Delta_t = \gamma \cdot \Delta_{t-1} - \eta \cdot g_t$ et prend Nesterov au point anticipé ; la fiche suit `torch.optim`. Il regrette qu'Adam ait deux paramètres de plus (p. 867) et conseille de laisser Adagrad à 0,01 (p. 863). Il ne parle ni d'AdamW, ni du warmup, ni du cosinus, ni du clipping.

**Coquilles et renvois.** Voir `annexes/errata_livre.md#ch19` (légende de la figure 19.48 : « Adadelta » deux fois, pour Adadelta et Adagrad ; légende de la figure 19.45 : 600 epochs pour Nesterov, le texte de la p. 861 environ 425).

</details>
