# 17 · Fonctions d'activation — fiche de cours

> **Ce que tu sauras faire.** Montrer qu'un réseau sans **fonction d'activation** s'effondre en une seule couche, et voir chaque neurone ReLU ajouter un coude ; écrire, avec leurs **dérivées** et sans débordement, les activations qui comptent aujourd'hui (ReLU et ses variantes, sigmoïde, tanh, softplus, ELU, SiLU, GELU) ; reconnaître la **saturation** et les **neurones morts** ; transformer des scores en probabilités avec la **softmax**, régler sa **température**, la calculer avec `log_softmax` ; choisir l'activation de chaque couche, sortie comprise ; tester toute une famille de fonctions avec pytest.

| | |
|---|---|
| **Livre** | vol. 1, ch. 17 « Activation Functions », p. 672-702 (§17.1 à §17.8) ; annexe repliée en fin de fiche |
| **Temps total estimé** | ≈ 13 h : la fiche ≈ 1 h 10 (ses ✋ et ses mini-exemples compris), exercices ≈ 11 h, 18 flashcards ≈ 0,6 h ; lecture d'origine facultative (annexe en fin de fiche) ; parcours rapide ≈ 7 h |
| **Prérequis** | 0A (NumPy, broadcasting, `pytest.mark.parametrize`) · 0B (dérivée, règle de la chaîne, règle du quotient, exponentielle, tangente hyperbolique) · ch. 5 (continuité, point anguleux, dérivée numérique) · ch. 6 (distribution de probabilité, entropie, cross-entropy) · ch. 10 (neurone artificiel, perceptron et sa marche) · ch. 13 (sigmoïde stable, `logsumexp`) · ch. 16 (`mlp_forward`, initialisations LeCun, Glorot et He, variance des activations) |
| **Fichiers du chapitre** | `02_exercices.md` (quiz, rappels, papier, réflexion, entretien) · `03_notebook.ipynb` · `04_indices.md` · `05_solutions.md` et `05_solutions.ipynb` · `06_mes_reponses.md` · `flashcards.csv` |
| **mylearn** | `nn/activations.py` : dix activations et leurs dérivées (17.12 à 17.14), le registre `get_activation` (17.14), `softmax` et `log_softmax` (17.15), la Jacobienne `softmax_derivative` (17.16). Les fonctions se passent telles quelles à ton `mlp_forward` du ch. 16, et les couples `(f, f′)` de `get_activation` serviront à la rétropropagation du ch. 18 |

## Feuille de route

**Objectif en une phrase :** savoir pourquoi un réseau a besoin d'activations, écrire les activations et la softmax sans débordement, et choisir celle de chaque couche. **Temps :** ≈ 13 h ; parcours rapide ≈ 7 h.

1. ☐ **Lis** §17.1 à §17.2.1 (réponds à chaque ✋ avant de déplier, regarde l'animation des coudes) → quiz Q1, Q2 → papier ✏️ 17.1, ∂ 17.3, 🗣️ 17.9 → **notebook** : la mise en bouche, 🔮 17.11 et la manipulation des coudes.
2. ☐ **Lis** §17.3.1 à §17.5 → quiz Q3 à Q6, rappels R1 et R3 → papier ✏️ 17.2 → notebook 17.12. (Q7 et ✏️ 17.5, sur le maxout, sont facultatifs : annexe « Pour aller plus loin ».)
3. ☐ **Lis** §17.6, §17.7 et les principes 1 et 2 du §17.9 (l'animation de la saturation **avant** les formules) → quiz Q8 à Q10 → ∂ 17.4, 🧮 17.8, 📄 17.10 → notebook 17.13 et 17.14.
4. ☐ **Lis** §17.8, la fin du §17.9 (la softmax stable, `log_softmax`) et §17.10 → quiz Q11, Q12, rappel R2 → papier ✏️ 17.6, ∂ 17.7 → notebook parties B, C (les manipulations de la température et de la saturation) et D, puis la **partie 0** en fin de notebook : reporte tes réponses courtes.
5. ☐ **Entretien** 17.E1 à 17.E4 à voix haute, une minute chacune.
6. ☐ **Flashcards** : 10 minutes par jour jusqu'au checkpoint.

Si tu bloques : règle des 15 minutes, puis `04_indices.md`, un niveau à la fois. Les encadrés repliés sont facultatifs.

<details>
<summary>Quel exercice pour quelle section (tableau de correspondance)</summary>

| Section | Quiz 🧠 et rappels 🔁 | Papier ✏️ ∂ 🧮 et réflexion | Notebook | Entretien 💼 |
|---|---|---|---|---|
| 17.1 Pourquoi ce chapitre | Q1 | | | |
| 17.2 Ce que fait une activation | Q1 | 17.1, 17.3, 17.9 | 17.11, 17.20 | E1 |
| 17.2.1 La forme d'une activation | Q2 | 17.8 | 17.12 | |
| 17.3.1 Les fonctions linéaires | Q3, Q4 | 17.1, 17.3 | 17.11, 17.12 | |
| 17.4 L'escalier et les marches | Q3, Q4, Q5, R3 | 17.2 | 17.12 | |
| 17.5 Les fonctions linéaires par morceaux | Q6, Q7 (facultatif), R1 | 17.2, 17.5 (facultatif) | 17.12, 17.20, 17.23, 17.24 | E1, E2 |
| 17.6 Les fonctions lisses | Q8, Q9 | 17.2, 17.4, 17.10 | 17.13, 17.14, 17.17, 17.20, 17.21, 17.23 | E1, E4 |
| 17.7 La galerie | Q8, Q9, Q10 | 17.10 | 17.14, 17.18, 17.24 | E4 |
| 17.8 La softmax | Q11, Q12, R2 | 17.6, 17.7 | 17.15, 17.16, 17.17, 17.19 | E3 |
| 17.9 Calculer sans débordement | | 17.4, 17.6 | 17.13, 17.15, 17.17 | |
| 17.10 Choisir et tester | | | 17.20, 17.22, 17.23, 17.24 | E1 à E4 |

</details>

<details>
<summary>Lire les formules</summary>

Un neurone reçoit une ligne d'entrées $\mathbf{x}$ et calcule sa **pré-activation** $z = \mathbf{x}\mathbf{w} + b$ (la somme pondérée plus le biais, convention du ch. 16, un exemple par ligne), puis son **activation** $a = f(z)$ ; $f$ est la **fonction d'activation** et $f'$ sa dérivée, toujours prise par rapport à $z$ et évaluée en $z$. Pour une couche, $\mathbf{Z} = \mathbf{X}\mathbf{W} + \mathbf{b}$ et $\mathbf{A} = f(\mathbf{Z})$, $f$ s'appliquant à chaque case. $\sigma(z) = 1/(1 + e^{-z})$ est la **sigmoïde** (ch. 13), $\tanh$ la tangente hyperbolique (0B), $\Phi$ la fonction de répartition de la loi normale $\mathcal{N}(0, 1)$ et $\varphi$ sa densité, $\mathrm{erf}$ la fonction d'erreur (encadré du §17.6). Pour une sortie à $K$ classes, $\mathbf{z} = (z_1, \dots, z_K)$ est le vecteur des **logits** (les scores bruts), $\mathbf{p} = \mathrm{softmax}(\mathbf{z})$ celui des probabilités, $T$ une **température**, $\delta_{ij}$ vaut 1 si $i = j$ et 0 sinon, et $\mathbf{J}$ est la Jacobienne de la softmax, de case $J_{ij} = \partial p_i / \partial z_j$. $\log$ est le logarithme naturel, comme partout dans le workbook.

</details>

## Objectifs d'apprentissage

À la fin du chapitre, tu sais :
- **démontrer** qu'un réseau sans non-linéarité se réduit à une seule couche affine, et **calculer** cette couche ;
- **définir**, **tracer** et **dériver** les activations usuelles (ReLU et variantes, softplus, ELU, sigmoïde, tanh, SiLU, GELU), avec la convention des bibliothèques aux points anguleux ;
- les **implémenter** en NumPy sans débordement, ainsi que `softmax`, `log_softmax` (astuce log-sum-exp) et la Jacobienne de la softmax ;
- **comparer** les activations (saturation, neurones morts, sorties centrées, coût) et **choisir** celle de chaque couche, sortie comprise ;
- **expliquer** le rôle de la softmax en sortie d'un classifieur et l'effet d'une température ;
- **tester** systématiquement une famille de fonctions avec pytest : tests paramétrés et tests de propriétés.

> 🎯 **Où tu vas t'en servir**
> - **Mini-projet :** MP4.2 : les couches `ReLU` et `Tanh` de ton mini-framework prennent leurs fonctions dans ton `get_activation` (17.14) ; MP4.3 : sa loss de sortie s'appuie sur ton `log_softmax` (17.15).
> - **Entretien :** « pourquoi ReLU plutôt que la sigmoïde ? » (💼 17.E1), « qu'est-ce qu'une ReLU morte ? » (17.E2), « softmax ou sigmoïde en sortie ? » (17.E3), « pourquoi GELU dans les Transformers ? » (17.E4).
> - **Métier :** repérer le bug silencieux le plus courant d'un classifieur (une softmax en trop devant la loss), et diagnostiquer une couche saturée ou des neurones morts sur un histogramme.
> - **Ce que tu sauras montrer :** dix activations et leurs dérivées en NumPy, identiques à PyTorch jusqu'à ±1 000, et une batterie de tests paramétrés qui attrape cinq bugs (🛠️ 17.22).
> - **Si tu n'as que 20 minutes ce soir :** ✏️ 17.2, 🔮 17.11, les dix premières flashcards.

## L'essentiel en 10 lignes

1. Un neurone calcule $z = \mathbf{x}\mathbf{w} + b$ puis $a = f(z)$ ; $f$, la **fonction d'activation**, prend un nombre et rend un nombre, appliqué case par case à toute une couche.
2. Sans $f$ (ou avec une $f$ affine), deux couches $\mathbf{X}\mathbf W_1 + \mathbf b_1$ puis $(\cdot)\mathbf W_2 + \mathbf b_2$ se **réduisent** à une seule, $\mathbf{X}(\mathbf W_1\mathbf W_2) + (\mathbf b_1\mathbf W_2 + \mathbf b_2)$ : un réseau linéaire profond ne vaut pas mieux qu'un neurone.
3. Les **marches** (unité, Heaviside, signe) sont non linéaires mais ont une dérivée nulle partout : aucun gradient ne les traverse.
4. **ReLU** $= \max(0, z)$ est le défaut des couches cachées des MLP et des CNN : simple, rapide, sans saturation à droite ; ses variantes (leaky, paramétrique, ELU) gardent une pente pour $z < 0$.
5. Une ReLU dont la pré-activation est négative pour **tous** les exemples sort toujours 0 et ne reçoit plus de gradient : c'est un **neurone mort**.
6. La **sigmoïde** écrase $\mathbb{R}$ dans $]0, 1[$, **tanh** dans $]-1, 1[$ ; loin de 0, elles **saturent** : leur dérivée tend vers 0, et l'apprentissage ralentit ou s'arrête. $\sigma' = \sigma(1 - \sigma) \le 1/4$, $\tanh' = 1 - \tanh^2 \le 1$.
7. **SiLU** $= z \cdot \sigma(z)$ (swish) et **GELU** $= z \cdot \Phi(z)$ sont des ReLU lissées, avec un petit creux sous 0 ; ce sont les activations des Transformers (GELU dans BERT et GPT-2, SiLU dans les blocs SwiGLU des LLaMA).
8. Aux points anguleux, les bibliothèques prennent une **valeur conventionnelle** de la dérivée : $\mathrm{ReLU}'(0) = 0$ en PyTorch.
9. La **softmax** $p_i = e^{z_i} / \sum_j e^{z_j}$ transforme $K$ scores en probabilités : elle garde leur ordre, ignore un décalage commun, et seuls les **écarts** de scores comptent ($p_i / p_j = e^{z_i - z_j}$) ; une **température** $T$ la rend plus pointue ($T < 1$) ou plus plate ($T > 1$).
10. On calcule $\exp$ seulement de nombres qui ne peuvent pas déborder (soustraire le maximum, prendre $e^{-|z|}$) et l'on prend `log_softmax` $= \mathbf{z} - \mathrm{logsumexp}(\mathbf{z})$, jamais `log(softmax(z))`.

![Les dix activations de mylearn.nn.activations et leurs dérivées : identité, marche, ReLU, leaky ReLU, ELU, softplus, sigmoïde, tanh, SiLU, GELU](figures/galerie.png)

*À regarder : la carte du chapitre. Chaque courbe pleine est une activation, ses tirets sont sa dérivée ; repère celles dont la dérivée tombe à 0 (la marche partout, ReLU à gauche, la sigmoïde et tanh des deux côtés) : c'est là que le gradient se perd.*

## 17.1 · Pourquoi ce chapitre ?

Le neurone du ch. 10 calcule une somme pondérée de ses entrées, puis la transforme par une fonction : c'est elle, la **fonction d'activation**, le sujet du chapitre ; ce qu'elle rend est ce que le neurone envoie à la couche suivante. Au ch. 16, tu l'as passée à `mlp_forward` sans l'ouvrir (`np.tanh`, ou `np.maximum(0, z)`) ; tu vas maintenant écrire toute la famille, dérivées comprises, dans `mylearn/nn/activations.py`, parce que la rétropropagation du ch. 18 aura besoin de les dériver.

> 💼 **En entreprise** — « Pourquoi ReLU plutôt que la sigmoïde ? », « Qu'est-ce qu'une ReLU morte ? », « Softmax ou sigmoïde en sortie ? » : ces questions reviennent dans presque tous les entretiens qui touchent au deep learning. Dans le travail de tous les jours, le choix d'activation est rarement le réglage le plus important ; en revanche, une erreur de sortie (une softmax en trop devant `nn.CrossEntropyLoss`, une sigmoïde sur une tâche multi-classe) fait partie des bugs silencieux les plus courants. Les questions 💼 17.E1 à 17.E4 portent sur ces réflexes.

## 17.2 · Ce que fait une fonction d'activation ⏩

**L'effondrement.** Prends un réseau de trois entrées, deux couches cachées de trois neurones et une sortie, **sans** activation ni biais. Déroule le calcul : chaque sortie de couche est une somme pondérée de la précédente, et la sortie finale n'est qu'une somme pondérée des trois entrées, du genre $47A + 6B + 61C$. Tout le réseau se ramène à un neurone, qui ne trace qu'une frontière droite (ch. 10) : empiler des couches n'a servi à rien. On compare souvent les activations aux attelages articulés d'un train : soudés, les wagons forment un seul wagon rigide qui ne prend pas les virages ; 🗣️ 17.9 te fait exploiter cette image et en chercher les limites.

> ✋ **Arrête-toi — deux couches sans activation** — Une première couche calcule $h = 3x - 1$, la suivante $y = -2h + 4$. Écris $y$ en fonction de $x$. Combien de nombres suffisent à le décrire ?
> Écris ta réponse avant de lire la suite.
>
> <details><summary>Réponse</summary>
>
> $y = -2(3x - 1) + 4 = -6x + 6$ : une seule couche, de poids $-6$ et de biais $6$. Deux nombres au lieu de quatre : la couche cachée a disparu.
>
> </details>

![Un réseau 1-n-1 dont les neurones ReLU s'ajoutent un à un, de 1 à 6 : en bas, l'apport de chaque neurone, une demi-droite qui part de son coude ; en haut, la sortie, une ligne brisée dont chaque coude porte le numéro du neurone qui le crée, et en tirets les mêmes poids sans activation, toujours une droite](figures/anim_coudes.gif)

*Suis les numéros : chaque neurone ReLU ajouté plie la sortie à l'endroit où sa pré-activation change de signe, alors que les mêmes poids sans activation (tirets) ne donnent jamais qu'une droite. — [version fixe](figures/anim_coudes.png) · [pas à pas](figures/anim_coudes_pas.png) · à ton rythme dans le notebook (cellule 🎞️)*

**Pourquoi ça s'effondre.** Une couche sans activation est une **application affine**, $\mathbf{x} \mapsto \mathbf{x}\mathbf{W} + \mathbf{b}$, et la composée de deux applications affines est encore affine (encadré ci-dessous). Quels que soient la profondeur et les largeurs, un réseau qui ne fait que multiplier par des poids et additionner calcule donc $\mathbf{x}\mathbf W_{\text{eq}} + \mathbf b_{\text{eq}}$. Une fonction qui n'est pas de ce type est dite **non linéaire** ; c'est pourquoi on appelle souvent l'activation « la non-linéarité » du neurone. Une non-linéarité après chaque couche cachée suffit à casser l'effondrement. ✏️ 17.1 te fait effondrer un réseau à la main, biais compris, puis voir ce qu'une ReLU y change ; ∂ 17.3 te fait démontrer le cas général.

> 🧮 **Rappel maths — composer des applications affines** — Une couche sans activation calcule $\mathbf{h} = \mathbf{x}\mathbf W_1 + \mathbf b_1$ (ligne $\mathbf{x}$ de taille $n_0$, $\mathbf W_1$ de forme $(n_0, n_1)$, $\mathbf b_1$ de taille $n_1$). La suivante calcule $\mathbf{h}\mathbf W_2 + \mathbf b_2$. En remplaçant $\mathbf{h}$ et en développant (le produit matriciel est distributif et associatif, 0B) :
> $$(\mathbf{x}\mathbf W_1 + \mathbf b_1)\mathbf W_2 + \mathbf b_2 = \mathbf{x}\underbrace{(\mathbf W_1\mathbf W_2)}_ {\mathbf W_{\text{eq}}} + \underbrace{(\mathbf b_1\mathbf W_2 + \mathbf b_2)}_ {\mathbf b_{\text{eq}}}.$$
> $\mathbf W_{\text{eq}}$ a la forme $(n_0, n_2)$ : la couche cachée a disparu. Avec $L$ couches, on recommence $L - 1$ fois : $\mathbf W_{\text{eq}} = \mathbf W_1 \mathbf W_2 \cdots \mathbf W_L$, et le biais équivalent accumule chaque biais multiplié par les matrices qui le suivent. *Mini-exemple :* une entrée $x$, deux neurones cachés $h = (2x + 1,\ -x + 3)$, une sortie $h_1 - 2h_2 + 0{,}5$ : la sortie vaut $2x + 1 + 2x - 6 + 0{,}5 = 4x - 4{,}5$. Dans la convention colonne de PyTorch ($\mathbf{W}\mathbf{x} + \mathbf{b}$), les matrices s'écrivent dans l'ordre inverse : $(\mathbf W_2\mathbf W_1)\mathbf{x} + (\mathbf W_2\mathbf b_1 + \mathbf b_2)$.

**Ce qu'apporte la non-linéarité.** L'animation le montre : avec ReLU, la sortie est une **ligne brisée**, et chaque neurone ReLU ajoute un coude là où sa pré-activation change de signe. En dimension plus grande, les coudes deviennent des plis, et un réseau ReLU découpe l'espace des entrées en régions où il est affine : avec assez de neurones, on approche n'importe quelle fonction continue sur un domaine borné (théorème d'approximation universelle, qu'on ne démontrera pas). 🔮 17.11 te fait prédire ce que devient un `MLPClassifier` sans activation sur deux demi-lunes, comme au ch. 15.

**Pourquoi tant d'activations ?** Elles cassent toutes l'effondrement, mais ne se comportent pas de la même façon pendant l'entraînement : la saturation ou les neurones morts, présentés plus bas, peuvent freiner l'apprentissage, et chaque remède a son prix. D'où le catalogue des sections suivantes, et un arbre de choix à la fin de la fiche (§17.10).

## 17.2.1 · La forme d'une activation

**Un nombre en entrée, un nombre en sortie.** Mathématiquement, une activation (on dit aussi **fonction de transfert**, *transfer function*) est une fonction de $\mathbb{R}$ dans $\mathbb{R}$, et sa **courbe** la décrit entièrement. Sur une couche, elle agit **élément par élément** : `f(Z)` pour un tableau $\mathbf{Z}$ de forme $(n, n_{out})$ rend un tableau de même forme, dont chaque case ne dépend que de la case correspondante de $\mathbf{Z}$. Ton `mlp_forward` le suppose, et toutes les fonctions de `nn/activations.py` le respectent, sauf la softmax, qui a besoin de toute la ligne (§17.8).

**Une par couche.** On pourrait donner une activation différente à chaque neurone ; l'usage est d'en choisir une par couche : une ligne de NumPy (`np.maximum(0, Z)`) ou une couche PyTorch (`nn.ReLU()`). Elle coûte quelques opérations par neurone et par exemple, bien moins que le produit matriciel qui la précède (🧮 17.8 te le fait chiffrer).

## 17.3.1 · Les fonctions linéaires ⏩

**L'identité et les droites.** La plus simple des activations est l'**identité**, $f(z) = z$, qui revient à ne rien faire. On appelle ici **linéaire** toute courbe qui est **une seule droite**, $f(z) = cz + d$. Un mathématicien dirait *affine* quand $d \ne 0$, et réserverait *linéaire* au cas $d = 0$ ; ici la nuance est sans effet, car les deux se fondent dans la couche suivante. Une activation utile doit donc avoir un coude, une courbure ou plusieurs morceaux. Les figures de la fiche montrent les courbes autour de 0, entre $-4$ et $4$ ou $-8$ et $8$ : c'est là qu'elles diffèrent ; loin de 0, presque toutes deviennent une droite ou un plateau.

**Une seule valeur par entrée.** Une activation doit être une **fonction** au sens du ch. 5 : à chaque $z$, une seule valeur $f(z)$, ce qu'on vérifie en traçant des verticales, qui ne doivent couper la courbe qu'une fois au plus. Un cercle échoue à ce test : il proposerait deux sorties pour la même entrée. La continuité, elle, n'est pas exigée : des sauts sont permis.

**Où une activation linéaire est permise.** La couche de **sortie** est l'exception : rien ne vient après elle, et l'effondrement ne concerne que deux couches qui se suivent. Un régresseur, par exemple, sort l'identité, pour rendre n'importe quel réel.

## 17.4 · L'escalier et les marches ⏩

**Non linéaires, mais sans gradient.** Un **escalier**, constant par paliers ($\lfloor 4z \rfloor / 4$, par exemple), est discontinu mais reste une fonction, et il est non linéaire ; une **marche** (*step function*) n'a que deux paliers, une valeur avant un **seuil** et une autre après. Leur défaut est rédhibitoire : leur pente est **nulle** sur chaque palier, et n'existe pas aux sauts. Or la rétropropagation (ch. 18) corrige chaque poids en proportion de la dérivée de l'activation : une petite variation d'un poids ne change la sortie que si elle fait franchir un seuil, et alors d'un coup. C'est pourquoi le perceptron du ch. 10, dont l'activation est une marche, s'entraîne avec une règle à part, fondée sur l'**erreur** et non sur une dérivée, qui ne s'étend pas à plusieurs couches. Pour entraîner un réseau profond par descente de gradient, il faut une activation dont la dérivée est non nulle presque partout : c'est le cas de toutes celles qui suivent (sauf sur une demi-droite pour ReLU). 🔁 17.R3 te fait reprendre cet argument.

<details>
<summary>Les trois marches et leurs conventions au seuil (≈ 1 min ; pour 🧠 17.Q5)</summary>

- la **marche unité** vaut 0 à gauche du seuil et 1 à droite ; au seuil, ta librairie prend la valeur de droite : `step(z, threshold, low, high)` rend `high` dès que $z \ge$ `threshold`, et `low` sinon ;
- la **marche de Heaviside** $H(z)$ est la marche unité de seuil 0 (en NumPy, `np.heaviside(z, h0)` demande la valeur `h0` à prendre en 0) ;
- la **fonction signe** vaut $-1$ pour $z < 0$ et $+1$ pour $z > 0$ ; en 0, les conventions varient : $+1$ (`step(z, low=-1)`), 0 (la convention des mathématiciens et de `np.sign`), ou même $-1$ (le `sign_step` de ton perceptron du ch. 10). Attention au nom : `torch.nn.Threshold(t, v)` n'est pas une marche, il garde $z$ quand $z > t$ et met `v` ailleurs.

</details>

## 17.5 · Les fonctions linéaires par morceaux ⏩

**ReLU.** Une fonction faite de plusieurs morceaux de droites est **linéaire par morceaux** ; elle est non linéaire dès que ses morceaux ne forment pas une seule droite. La plus utilisée de toutes les activations est de cette famille : le **redresseur**, ou **unité linéaire rectifiée**, **ReLU** (*rectified linear unit*) :
$$\mathrm{ReLU}(z) = \max(0, z), \qquad \mathrm{ReLU}'(z) = \begin{cases} 1 & \text{si } z > 0, \cr 0 & \text{si } z < 0. \end{cases}$$
Son nom vient d'un composant électronique, le redresseur (une diode), qui bloque les tensions négatives. Elle est populaire parce qu'elle est simple et très rapide (une comparaison), qu'elle ne sature pas pour $z > 0$ (sa pente y vaut 1, quelle que soit la taille de $z$), et qu'elle produit des activations **creuses** : une bonne partie des neurones sortent exactement 0 pour un exemple donné (Glorot, Bordes et Bengio, 2011). C'est le défaut des couches cachées des MLP et des réseaux convolutifs, et celui du `MLPClassifier` de scikit-learn.

> 🧮 **Rappel maths — la dérivée en un point anguleux** — En $z = 0$, ReLU a une pente 0 à gauche et 1 à droite : sa dérivée n'existe pas (ch. 5). Toute valeur entre les deux pentes est un **sous-gradient** : la pente d'une droite qui passe par le coude sans passer au-dessus de la courbe, pour une fonction convexe comme ReLU. Les bibliothèques **choisissent** une valeur et s'y tiennent : PyTorch prend $\mathrm{ReLU}'(0) = 0$, et, pour les variantes, la pente de **gauche** ($\mathrm{leaky}'(0) =$ la pente des négatifs, $\mathrm{ELU}'(0) = \alpha$). Ta librairie suit PyTorch, et ses tests le vérifient. Le choix n'a presque jamais d'effet : une pré-activation tombe rarement **exactement** sur 0 en virgule flottante. *Mini-exemple :* $|z|$ a les pentes $-1$ et $+1$ de part et d'autre de 0 ; tout nombre de $[-1, 1]$ est un sous-gradient en 0, et `torch.abs` y prend 0.

> 🕰️ **Mise à jour (2026) — la dérivée aux points anguleux** — **En 2018 :** on présente des outils mathématiques qui « arrondissent » les coins des fonctions linéaires par morceaux pour en tirer une dérivée. · **Aujourd'hui :** la différentiation automatique (ch. 18) applique simplement une **valeur conventionnelle** au coude : sur PyTorch 2.11, `torch.autograd.grad` donne 0 pour `torch.relu` en 0, la pente des négatifs pour `leaky_relu`, $\alpha$ pour `elu`. · **Faut-il quand même l'apprendre ?** Oui, la convention : une dérivée de ReLU écrite avec `z >= 0` donne 1 en 0, et tes tests l'attrapent. · *Source :* [Goodfellow, Bengio et Courville, *Deep Learning*, §6.3](https://www.deeplearningbook.org/contents/mlp.html).

**Les neurones morts.** ReLU a un défaut : pour $z < 0$, sa pente est **nulle**, exactement.

> ✋ **Arrête-toi — un neurone qui ne s'allume plus** — Sur les trois exemples d'un batch, un neurone ReLU a les pré-activations $-3$, $-0{,}5$ et $-2$. Que vaut le gradient de son biais ? Et après le pas de descente de gradient suivant ?
> Écris ta réponse avant de lire la suite.
>
> <details><summary>Réponse</summary>
>
> 0 : chaque gradient de ce neurone passe par $\mathrm{ReLU}'(z) = 0$. Ses poids et son biais ne bougent pas, ses pré-activations restent négatives au pas suivant, et ainsi de suite : il ne se rallumera pas tout seul.
>
> </details>

Un neurone dont la pré-activation est négative pour **tous** les exemples sort toujours 0, ne reçoit aucun gradient, et ses poids ne changent plus jamais : c'est un **neurone mort** (*dying ReLU*). Les causes habituelles : un learning rate trop grand, dont un pas pousse les poids d'un neurone loin dans la zone négative ; une mauvaise initialisation (un biais très négatif, une échelle de poids inadaptée) ; des entrées non standardisées. Les remèdes : l'initialisation de He (ch. 16), un learning rate plus raisonnable, des entrées standardisées, ou une variante qui garde une pente pour $z < 0$. Au ch. 16, 🔬 16.23 te les a fait compter ; 💼 17.E2 te les fait expliquer.

**Leaky ReLU, ReLU paramétrique, ReLU décalée.** La **leaky ReLU** remplace le 0 des négatifs par une petite fraction de $z$ :
$$\mathrm{leaky}(z) = \begin{cases} z & \text{si } z > 0, \cr \alpha z & \text{sinon,} \end{cases} \qquad 0 < \alpha < 1,$$
avec la pente $\alpha$ des négatifs : $0{,}01$ par défaut dans PyTorch (`negative_slope`) et dans ta librairie, $0{,}1$ ou $0{,}2$ dans d'autres exemples. Sa pente ne s'annule jamais, et un neurone ne peut plus mourir. Avec $\alpha = 1$, il ne reste qu'une droite, l'identité, et l'on retombe dans l'effondrement ; un $\alpha$ négatif donnerait un V penché, non monotone. La **ReLU paramétrique** (PReLU) laisse $\alpha$ varier (encadré ci-dessous). La **ReLU décalée** (*shifted ReLU*), $\max(z, -c)$ avec $c > 0$, déplace le coude vers le bas et vers la gauche : ses sorties peuvent être négatives, ce qui rapproche de 0 leur moyenne ; c'est l'idée que l'ELU reprendra en version lisse (§17.6).

> ⚠️ **Piège classique — la pente de la PReLU** — Dire que la PReLU est une leaky ReLU dont on **choisit** la pente est faux : dans l'article qui l'a introduite (He, Zhang, Ren et Sun, 2015), la pente est un **paramètre appris**, comme les poids, par rétropropagation (une par canal, ou une seule par couche, initialisée à 0,25). Une pente fixée à la main, c'est une leaky ReLU. En PyTorch, `nn.PReLU()` crée ce paramètre et l'optimiseur le met à jour. · *Source :* [He et coll., « Delving Deep into Rectifiers », ICCV 2015, §2.1](https://arxiv.org/abs/1502.01852).

**Le maxout et la ReLU bruitée** sont deux curiosités : le premier prend le maximum de plusieurs sommes pondérées, la seconde ajoute un bruit aléatoire avant ReLU ; on les rencontre peu aujourd'hui (annexe « Pour aller plus loin », en fin de fiche).

## 17.6 · Les fonctions lisses ⏩

**Pourquoi lisser.** La rétropropagation (ch. 18) calcule la dérivée de chaque activation. Les fonctions de la section précédente ont des coudes, où la dérivée n'existe pas ; la convention de l'encadré ci-dessus suffit en pratique, mais on peut aussi prendre des fonctions **lisses**, dérivables partout. Voici les cinq classiques, chacune avec sa formule et sa dérivée, que ∂ 17.4 te fait démontrer pour trois d'entre elles.

![Les fonctions lisses, à côté des fonctions qu'elles arrondissent : softplus et ReLU, ELU et ReLU décalée, sigmoïde et tanh, SiLU et GELU](figures/lisses.png)

*À regarder : chaque fonction lisse suit de près, loin de 0, la fonction anguleuse qu'elle arrondit ; tout se joue autour de 0.*

**Softplus.** C'est une ReLU arrondie :
$$\mathrm{softplus}(z) = \log(1 + e^{z}), \qquad \mathrm{softplus}'(z) = \sigma(z).$$
Pour $z$ très négatif, elle tend vers 0 sans jamais l'atteindre ; pour $z$ très positif, elle vaut presque $z$ (l'écart est $\log(1 + e^{-z})$). Sa dérivée est la sigmoïde : elle ne s'annule jamais. PyTorch lui ajoute deux paramètres, que ta librairie reprend : une **raideur** $\beta$, $\mathrm{softplus}_ \beta(z) = \log(1 + e^{\beta z})/\beta$ (plus $\beta$ est grand, plus la courbe colle à ReLU), et un **seuil** (`threshold = 20`) au-dessus duquel, quand $\beta z$ le dépasse, la fonction rend $z$ tel quel : la différence est sous $2 \times 10^{-9}$ pour $\beta = 1$, et l'exponentielle ne risque plus de déborder.

**ELU.** L'**unité linéaire exponentielle** (*exponential linear unit*, Clevert, Unterthiner et Hochreiter, 2016) arrondit la ReLU décalée :
$$\mathrm{ELU}(z) = \begin{cases} z & \text{si } z > 0, \cr \alpha \cdot (e^{z} - 1) & \text{sinon,} \end{cases} \qquad \mathrm{ELU}'(z) = \begin{cases} 1 & \text{si } z > 0, \cr \alpha \cdot e^{z} & \text{sinon.} \end{cases}$$
Elle tend vers $-\alpha$ quand $z \to -\infty$ : ses sorties négatives rapprochent de 0 la moyenne des activations. Elle n'est vraiment lisse (dérivée continue) que pour $\alpha = 1$ : sinon, sa pente saute de $\alpha$ à 1 en 0, et ta librairie suit la convention de PyTorch, $\mathrm{ELU}'(0) = \alpha$.

**Sigmoïde.** La **sigmoïde**, ou **fonction logistique** (*logistic function*), est la vieille connaissance du ch. 13 ; son nom vient de sa forme de S :
$$\sigma(z) = \frac{1}{1 + e^{-z}}, \qquad \sigma'(z) = \sigma(z) \cdot \big(1 - \sigma(z)\big) \le \tfrac{1}{4}.$$
Elle écrase toute la droite réelle dans $]0, 1[$ : $\sigma(0) = 1/2$, avec la symétrie $\sigma(-z) = 1 - \sigma(z)$, et sa dérivée atteint son maximum, $1/4$, en 0. C'est la sortie naturelle d'un classifieur binaire : une probabilité (ch. 13).

**Tangente hyperbolique.** La **tangente hyperbolique** a la même forme en S, entre $-1$ et $1$ :
$$\tanh(z) = \frac{e^{z} - e^{-z}}{e^{z} + e^{-z}} = 2 \cdot \sigma(2z) - 1, \qquad \tanh'(z) = 1 - \tanh^2(z) \le 1.$$
C'est une sigmoïde étirée en hauteur et resserrée en largeur. Elle est **impaire** et centrée en 0 : ses sorties sont de moyenne proche de 0 quand ses entrées le sont, contrairement à la sigmoïde, dont les sorties sont toutes positives. Sa pente maximale vaut 1 en 0 : près de 0, $\tanh(z) \approx z$. On dit que ces deux fonctions « écrasent » (*squash*) leurs entrées ; en toute rigueur, les bornes ne sont jamais atteintes, mais en `float64`, $\sigma(40)$ s'arrondit déjà à exactement 1.

> 🧮 **Rappel maths — dériver les activations lisses** — Trois règles du 0B suffisent : la dérivée de $e^{u}$ est $u' e^{u}$, celle de $\log u$ est $u'/u$, et celle d'un quotient ou d'une composée se calcule avec la règle du quotient ou de la chaîne. Les dérivées s'écrivent souvent avec la fonction elle-même : $\sigma' = \sigma(1 - \sigma)$, $\tanh' = 1 - \tanh^2$, $\mathrm{softplus}' = \sigma$. C'est pratique, et c'est un piège : dans une rétropropagation, on dispose à la fois de $z$ (la pré-activation) et de $a = f(z)$ (l'activation) ; la formule $a(1 - a)$ prend la **sortie**, la formule $\sigma(z)(1 - \sigma(z))$ prend l'**entrée**. Ta librairie a choisi une seule convention : toutes ses dérivées prennent $z$, comme l'attendra `mlp_backward` au ch. 18 ; appliquer `sigmoid_derivative` à $a$ au lieu de $z$ est une erreur silencieuse. *Mini-exemple :* en $z = 0$, $\sigma(0) = 0{,}5$ et $\sigma'(0) = 0{,}25$ ; appliquée par erreur à $a = 0{,}5$, la formule en $z$ donne $\sigma(0{,}5)(1 - \sigma(0{,}5)) \approx 0{,}235$.

**La saturation.** Le revers des courbes en S : la sigmoïde et tanh n'ont de pente appréciable que près de 0. Loin de 0, leur sortie est presque constante et leur dérivée presque nulle : on dit qu'elles **saturent**. Or la rétropropagation multiplie les dérivées des couches successives (ch. 18).

> ✋ **Arrête-toi — cinq couches de sigmoïdes** — La dérivée de la sigmoïde ne dépasse jamais $1/4$. Un gradient traverse cinq couches de sigmoïdes : au mieux, par combien leurs pentes l'ont-elles multiplié ?
> Écris ta réponse avant de lire la suite.
>
> <details><summary>Réponse</summary>
>
> $(1/4)^5 = 1/1\ 024 \approx 0{,}001$, **au mieux**, c'est-à-dire si chaque neurone travaille exactement en $z = 0$. Dès que les pré-activations s'éloignent de 0, c'est bien pire : l'animation suivante le montre.
>
> </details>

![Les pré-activations d'une couche sigmoïde s'élargissent, d'un écart-type de 0,3 à 7 : à gauche leur histogramme sous la sigmoïde, la zone où la pente est inférieure à 0,05 en rose ; à droite l'histogramme des pentes, qui glisse vers 0, avec la part des pentes sous 0,05, la pente moyenne et son produit sur dix couches](figures/anim_saturation.gif)

*Regarde l'histogramme des pentes : plus les pré-activations s'étalent, plus la masse tombe sous 0,05, et le produit sur dix couches tombe de 8 × 10⁻⁷ à 3 × 10⁻¹³. — [version fixe](figures/anim_saturation.png) · [pas à pas](figures/anim_saturation_pas.png) · à ton rythme dans le notebook (cellule 🎞️)*

Pour $|z|$ grand, $\sigma'(z) \approx e^{-|z|}$ et $\tanh'(z) \approx 4e^{-2|z|}$ : la pente décroît exponentiellement (en $z = 10$, $\sigma'(10) \approx 4{,}5 \times 10^{-5}$). Des neurones saturés font donc **s'évanouir** les gradients, et l'apprentissage ralentit ou s'arrête. Même sans saturer, la sigmoïde apporte au gradient un facteur d'au plus $4^{-L}$ sur $L$ couches, et seuls des poids de plus en plus grands pourraient le compenser, au risque de saturer davantage. Pour ReLU, le côté négatif est pire encore (une pente exactement nulle), mais le côté positif ne s'aplatit jamais : sa pente y vaut 1, aussi grand que soit $z$, et c'est l'une des raisons de son succès dans les réseaux profonds. 📈 17.21 te fait diagnostiquer la saturation sur des histogrammes, et 🔬 17.23 mesurer ce qu'il reste d'un gradient après 10 couches.

> 🕰️ **Mise à jour (2026) — la sigmoïde et tanh dans les couches cachées** — **En 2018 :** la sigmoïde et tanh passent pour les premiers choix quand on veut une « vraie » dérivée. · **Aujourd'hui :** dans les couches cachées des réseaux profonds, ReLU, SiLU et GELU les ont remplacées : elles saturent trop. Elles restent indispensables en **sortie** (une probabilité binaire ou multi-étiquette), dans les **portes** des LSTM et des GRU (ch. 22) et pour **borner** une valeur. · **Faut-il quand même l'apprendre ?** Oui : la saturation explique presque toutes les difficultés d'entraînement des réseaux profonds. · *Sources :* [Goodfellow et coll., *Deep Learning*, §6.3.2](https://www.deeplearningbook.org/contents/mlp.html) ; [PyTorch, `torch.nn.LSTM`](https://docs.pytorch.org/docs/2.11/generated/torch.nn.LSTM.html).

**Swish et SiLU.** La fonction **swish** (Ramachandran, Zoph et Le, 2017) combine ReLU et sigmoïde : $\mathrm{swish}_ \beta(z) = z \cdot \sigma(\beta z)$. Avec $\beta = 1$, c'est la **SiLU** (*sigmoid linear unit*), le nom qu'avaient donné Hendrycks et Gimpel (2016) à la même fonction, et celui de PyTorch (`nn.SiLU`) et de ta librairie :
$$\mathrm{SiLU}(z) = z \cdot \sigma(z), \qquad \mathrm{SiLU}'(z) = \sigma(z) \cdot \big(1 + z \cdot (1 - \sigma(z))\big).$$
On peut la lire comme une ReLU « douce » : l'entrée $z$ est multipliée par une porte $\sigma(z)$ qui vaut presque 0 pour $z$ très négatif et presque 1 pour $z$ très positif. Contrairement à ReLU, elle n'est pas **monotone** : elle descend un peu sous 0 pour $z$ négatif, avant de remonter vers 0 (le « petit creux » de la figure ; 🎨 17.18 te le fait mesurer).

**GELU.** L'**unité linéaire à erreur gaussienne** (*Gaussian error linear unit*, Hendrycks et Gimpel, 2016) remplace la porte logistique par la fonction de répartition de la loi normale (encadré ci-dessous) :
$$\mathrm{GELU}(z) = z \cdot \Phi(z) = \frac{z}{2}\Big(1 + \mathrm{erf}\big(z/\sqrt{2}\big)\Big), \qquad \mathrm{GELU}'(z) = \Phi(z) + z \cdot \varphi(z).$$
Ses auteurs la motivent par un tirage : multiplier $z$ par un masque aléatoire qui vaut 1 avec la probabilité $\Phi(z)$ et 0 sinon (un dropout qui garde plus volontiers les grandes valeurs), et prendre l'espérance du résultat, $z \cdot \Phi(z)$. Sa courbe ressemble beaucoup à celle de SiLU, avec un creux moins profond et plus proche de 0. Comme `erf` coûtait cher, on utilise aussi une **approximation par tanh**, celle de l'article et de GPT-2 :
$$\mathrm{GELU}(z) \approx \frac{z}{2}\Big(1 + \tanh\Big(\sqrt{2/\pi} \cdot \big(z + 0{,}044715 \cdot z^3\big)\Big)\Big),$$
que PyTorch propose avec `approximate="tanh"`, comme ta librairie ; l'écart avec la formule exacte reste sous $10^{-3}$. 📄 17.10 te fait lire l'article.

> 🧮 **Rappel maths — la fonction de répartition de la loi normale et `erf`** — Pour une variable $X$ de loi $\mathcal{N}(0, 1)$ (ch. 2), la **fonction de répartition** $\Phi(z) = P(X \le z)$ est l'aire sous la cloche $\varphi(t) = e^{-t^2/2}/\sqrt{2\pi}$ à gauche de $z$ : elle croît de 0 à 1, vaut $1/2$ en 0, et $\Phi(-z) = 1 - \Phi(z)$ ; sa dérivée est la densité, $\Phi' = \varphi$. Elle n'a pas de formule avec des fonctions usuelles ; on l'écrit avec la **fonction d'erreur** $\mathrm{erf}(u) = \frac{2}{\sqrt{\pi}}\int_0^u e^{-t^2}\thinspace dt$, que fournissent les bibliothèques : $\Phi(z) = \frac{1}{2}\big(1 + \mathrm{erf}(z/\sqrt{2})\big)$. En Python, `math.erf(u)` calcule un nombre ; NumPy n'a **pas** d'`erf`, mais `np.vectorize(math.erf)` l'applique à un tableau (lentement, en Python), et `scipy.special.erf` le fait en code compilé. *Mini-exemple :* $\Phi(2) = \frac{1}{2}(1 + \mathrm{erf}(1{,}4142)) \approx \frac{1}{2}(1 + 0{,}9545) \approx 0{,}977$, et $\varphi(2) = e^{-2}/\sqrt{2\pi} \approx 0{,}054$.

> 🕰️ **Mise à jour (2026) — GELU et SiLU** — **En 2018 :** swish est une nouveauté de 2017, et ReLU, ou la leaky ReLU, le premier choix pour un nouveau réseau. · **Aujourd'hui :** ReLU reste le défaut des MLP et des CNN, mais les **Transformers** ont adopté les ReLU lissées : GELU dans BERT et GPT-2 (approximation par tanh), et, dans LLaMA et beaucoup de ses successeurs, un bloc **SwiGLU** (Shazeer, 2020), $\big(\mathrm{SiLU}(\mathbf{x}\mathbf{W}) \odot \mathbf{x}\mathbf{V}\big)\mathbf W_2$ (détail replié). · **Faut-il quand même l'apprendre ?** Oui : ReLU, GELU et SiLU sont la même idée, garder les grandes valeurs positives et écraser les négatives. · *Sources :* [Hendrycks et Gimpel, 2016](https://arxiv.org/abs/1606.08415) ; [Shazeer, 2020](https://arxiv.org/abs/2002.05202).

<details>
<summary>📚 Pour aller plus loin — BERT, GPT-2 et le bloc SwiGLU en détail (≈ 1 min)</summary>

BERT écrit utiliser « une activation gelu plutôt que la relu standard, comme OpenAI GPT » ([Devlin et coll., 2019, annexe A.2](https://arxiv.org/abs/1810.04805)) ; la configuration de GPT-2 dans la bibliothèque `transformers` emploie l'approximation par tanh (`gelu_new`). Le bloc **SwiGLU** remplace le bloc feed-forward d'un Transformer : deux projections de l'entrée, l'une passée dans SiLU, multipliées case par case, puis une troisième projection ; sa largeur cachée est ramenée aux 2/3 de $4d$ pour garder le même nombre de paramètres (`hidden_act = "silu"` dans la configuration de LLaMA, [Touvron et coll., 2023, §2.2](https://arxiv.org/abs/2302.13971)). Shazeer conclut qu'il n'a pas d'explication à ce succès, et l'attribue, avec humour, à la « bienveillance divine ».

</details>

**Pas de théorie pour choisir.** Le choix se fait en essayant ; l'expérience accumulée fournit tout de même des choix par défaut raisonnables, résumés au §17.10.

## 17.7 · La galerie des activations ⏩

La carte du chapitre, sous « L'essentiel en 10 lignes », rassemble les dix fonctions de ta librairie avec leurs **dérivées** en tirets ; 🎨 17.18 te la fait refaire avec ton code, et 🧠 17.Q10 te demande de reconnaître six courbes sans leur nom. Le tableau suivant résume ce qui les distingue ; une dérivée « dans $[0, 1]$ » ne dépasse jamais 1, ce qui compte pour le produit des dérivées de la rétropropagation. L'usage de chacune est dans l'arbre du §17.10.

| Activation | Valeurs | Dérivée | Monotone | Sature |
|---|---|---|---|---|
| identité | $\mathbb{R}$ | 1 | oui | non |
| marche, signe | $\lbrace 0, 1\rbrace$ ou $\lbrace-1, 1\rbrace$ | 0 | oui | partout |
| ReLU | $[0, +\infty[$ | 0 ou 1 | oui | à gauche (pente nulle) |
| leaky ReLU | $\mathbb{R}$ | $\alpha$ ou 1 | oui | non |
| ELU | $]-\alpha, +\infty[$ | dans $]0, 1]$ pour $\alpha \le 1$ | oui | à gauche |
| softplus | $]0, +\infty[$ | $\sigma(z)$, dans $]0, 1[$ | oui | à gauche |
| sigmoïde | $]0, 1[$ | dans $]0, 1/4]$ | oui | des deux côtés |
| tanh | $]-1, 1[$ | dans $]0, 1]$ | oui | des deux côtés |
| SiLU (swish) | un minimum négatif, puis jusqu'à $+\infty$ | dépasse un peu 1 | non | à gauche |
| GELU | un minimum négatif, puis jusqu'à $+\infty$ | dépasse un peu 1 | non | à gauche |

« Sature à gauche » veut dire ici que la dérivée tend vers 0 quand $z \to -\infty$ ; pour ReLU, elle y est **exactement** nulle.

## 17.8 · La softmax ⏩

**Une opération sur toute la couche de sortie.** La **softmax** est réservée en général à la sortie d'un classifieur à au moins deux classes. Ce n'est **pas** une activation au sens du chapitre : elle prend toutes les sorties ensemble, et chaque probabilité dépend de tous les scores. Elle transforme les $K$ scores bruts du réseau, les **logits** $\mathbf{z}$, en probabilités :
$$p_i = \mathrm{softmax}(\mathbf{z})_ i = \frac{e^{z_i}}{\sum_{j=1}^{K} e^{z_j}}, \qquad i = 1, \dots, K.$$
Chaque $p_i$ est positive, et leur somme vaut 1 : c'est une distribution de probabilité (ch. 6). Garantir cette somme oblige à regarder toutes les sorties à la fois : c'est pour cela que la softmax ne peut pas agir neurone par neurone. Il n'y a qu'**une** softmax, qu'on peut placer comme dernière « couche » d'un réseau (Keras : `activation="softmax"`).

> ✋ **Arrête-toi — des logits énormes** — Un classifieur à deux classes sort les logits $1\ 000$ et $998$. Quelles probabilités donne la softmax ? (Multiplie numérateur et dénominateur par un même nombre.)
> Écris ta réponse avant de lire la suite.
>
> <details><summary>Réponse</summary>
>
> Les mêmes que pour $2$ et $0$ : $p = (e^{2}/(e^{2} + 1) ;\ 1/(e^{2} + 1)) \approx (0{,}881 ;\ 0{,}119)$. Diviser en haut et en bas par $e^{998}$ ne change rien : seul l'écart des logits compte.
>
> </details>

**Des scores aux probabilités.** Le plus grand score désigne la classe préférée, mais deux scores ne se comparent pas comme deux probabilités. Trois propriétés expliquent ce que fait la softmax :
- l'**ordre est conservé** : si $z_i > z_j$, alors $p_i > p_j$, puisque l'exponentielle est croissante ;
- un **décalage commun ne change rien** : $\mathrm{softmax}(\mathbf{z} + c) = \mathrm{softmax}(\mathbf{z})$ pour toute constante $c$ (multiplie numérateur et dénominateur par $e^{c}$) ; seuls les **écarts** entre scores comptent ;
- un **rapport de probabilités** ne dépend que de l'écart de deux scores : $p_i / p_j = e^{z_i - z_j}$.

> ⚠️ **Piège classique — lire un rapport sur les scores** — « Le score de C vaut le double de celui de B, donc C est deux fois plus probable », ou un rapport estimé à l'œil sur les barres : les deux sont faux. Après la softmax, le rapport vaut exactement $e^{z_C - z_B}$, et ne dépend que de l'**écart** des deux scores, pas de leur rapport. ✏️ 17.6 te le fait calculer.

**Deux classes : la sigmoïde.** Avec $K = 2$, la softmax se ramène à la sigmoïde de l'écart des scores : $p_1 = e^{z_1}/(e^{z_1} + e^{z_2}) = \sigma(z_1 - z_2)$. Un classifieur binaire peut donc sortir un seul logit et une sigmoïde (la régression logistique du ch. 13), ou deux logits et une softmax : c'est le même modèle, le second ayant un vecteur de poids et un biais redondants. Une tâche **multi-étiquette** (plusieurs classes vraies à la fois, comme les sujets d'un article) prend une sigmoïde **par classe**, et des probabilités qui ne somment pas à 1 ; une tâche **multi-classe** (une seule classe vraie) prend une softmax (💼 17.E3).

**La température.** On divise souvent les logits par une **température** $T > 0$ avant la softmax : $\mathbf{p} = \mathrm{softmax}(\mathbf{z}/T)$. Avec $T < 1$, les écarts grandissent et la distribution devient plus **pointue** ; quand $T \to 0$, elle se concentre sur le plus grand score (un « argmax »). Avec $T > 1$, les écarts rétrécissent et la distribution s'**aplatit** ; quand $T \to +\infty$, elle tend vers la distribution uniforme. L'ordre des classes ne change pas tant que $T > 0$. La température sert à **calibrer** les probabilités d'un réseau trop sûr de lui (*temperature scaling*, la calibration des ch. 3 et 15 appliquée aux logits), à régler le hasard d'un modèle de langage qui choisit son prochain token (ch. 24 et bonus B3), et à la distillation, où un petit modèle imite les probabilités « adoucies » d'un grand (Hinton et coll., 2015). 🔮 17.19 te fait prédire l'effet de plusieurs températures, puis une manipulation te laisse tourner le bouton.

![Quatre scores et leur softmax à trois températures : à T = 0,5 la distribution se concentre sur A, à T = 3 elle s'aplatit, et l'ordre des classes reste le même](figures/temperature.png)

*À regarder : les mêmes quatre scores ; seule la température change, et avec elle la hauteur des barres, jamais leur ordre.*

**Log-softmax et cross-entropy.** Pour entraîner un classifieur, on minimise la **cross-entropy** du ch. 6 : pour un exemple de classe $y$, la loss est $-\log p_y$. Avec la softmax, elle se simplifie :
$$-\log p_y = -z_y + \log \sum_{j} e^{z_j} = -z_y + \mathrm{logsumexp}(\mathbf{z}).$$
On calcule donc directement le **logarithme de la softmax**, $\mathrm{log\_softmax}(\mathbf{z}) = \mathbf{z} - \mathrm{logsumexp}(\mathbf{z})$, sans passer par les probabilités : le §17.9 montre pourquoi c'est indispensable numériquement. Le gradient de cette loss par rapport aux logits a une forme remarquablement simple, $\mathbf{p} - \mathbf{y}$ (avec $\mathbf{y}$ le vecteur one-hot de la classe) : ∂ 17.7 te le fait démontrer à partir de la Jacobienne, et le ch. 18 s'en servira.

**La Jacobienne : chaque probabilité dépend de tous les logits.** Pour une activation élément par élément, $a_i$ ne dépend que de $z_i$. Pour la softmax, toucher un seul logit fait bouger **toutes** les probabilités, puisqu'elles doivent toujours sommer à 1.

> ✋ **Arrête-toi — pousser un seul logit** — Deux classes, $\mathbf{p} = (0{,}1 ;\ 0{,}9)$. On augmente $z_1$ de $0{,}01$. De combien bougent $p_1$ et $p_2$, à peu près ? (Avec deux classes, $p_1 = \sigma(z_1 - z_2)$.)
> Écris ta réponse avant de lire la suite.
>
> <details><summary>Réponse</summary>
>
> $p_1$ monte de $\sigma'(z_1 - z_2) \times 0{,}01 = p_1(1 - p_1) \times 0{,}01 = 0{,}09 \times 0{,}01 = 0{,}0009$ ; $p_2 = 1 - p_1$ baisse d'autant. La somme des deux variations est nulle.
>
> </details>

![À gauche, une softmax de trois classes avant et après qu'on augmente le premier logit : p₁ monte, p₂ et p₃ baissent, et les trois écarts somment à 0 ; à droite, la Jacobienne 3 × 3 pour p = (0,2 ; 0,3 ; 0,5), diagonale positive, le reste négatif, chaque ligne de somme nulle](figures/jacobienne.png)

*À regarder : un seul logit poussé fait bouger les trois barres ; dans la matrice, chaque ligne somme à 0 et la matrice est symétrique.*

> 🧮 **Rappel maths — la Jacobienne** — Une fonction $\mathbf{g} : \mathbb{R}^K \to \mathbb{R}^K$ a $K$ sorties qui dépendent chacune de $K$ entrées ; sa **Jacobienne** est la matrice $K \times K$ de toutes ses dérivées partielles, $J_{ij} = \partial g_i / \partial z_j$ : la ligne $i$ dit comment la sortie $i$ réagit à chaque entrée, la colonne $j$ comment toutes les sorties réagissent à l'entrée $j$. Pour une activation élément par élément, la Jacobienne est **diagonale**, de diagonale $f'(z_i)$, et l'on se contente de stocker cette diagonale (c'est ce que rendent les fonctions `..._derivative` de ta librairie). Pour la softmax, le cas $K = 2$ de l'arrêt ci-dessus se généralise :
> $$J_{ij} = \frac{\partial p_i}{\partial z_j} = p_i \cdot (\delta_{ij} - p_j), \qquad \mathbf{J} = \mathrm{diag}(\mathbf{p}) - \mathbf{p}^\top\mathbf{p}$$
> ($\mathbf{p}$ en ligne, $\mathbf{p}^\top\mathbf{p}$ la matrice des produits $p_i p_j$). Elle est **symétrique**, et chacune de ses lignes somme à 0 : augmenter tous les logits de la même quantité ne change rien. Sa diagonale, $p_i(1 - p_i)$, ressemble à la dérivée de la sigmoïde. En pratique, on ne forme presque jamais cette matrice : la rétropropagation n'a besoin que du produit d'un vecteur par $\mathbf{J}$, qui se calcule en $O(K)$ opérations. ∂ 17.7 te fait établir la formule, et 🔨 17.16 l'écrire en NumPy pour un batch, sous la forme d'un tableau $(n, K, K)$.

> 🕰️ **Mise à jour (2026) — la softmax en sortie** — **En 2018 :** la softmax est souvent la dernière couche d'un classifieur, pour lire des probabilités. · **Aujourd'hui :** dans PyTorch, un classifieur renvoie ses **logits** : `nn.CrossEntropyLoss` attend « les logits non normalisés de chaque classe » et calcule elle-même le log-softmax stable. Ajouter une softmax devant elle est un bug classique : l'apprentissage traîne, et rien ne plante. La softmax ne sert plus qu'à **lire** des probabilités (à l'inférence ; `predict_proba` dans scikit-learn). · **Faut-il quand même l'apprendre ?** Oui : elle reste la sortie de tout classifieur multi-classe ; il faut savoir **où** elle se calcule. · *Source :* [PyTorch 2.11, `torch.nn.CrossEntropyLoss`](https://docs.pytorch.org/docs/2.11/generated/torch.nn.CrossEntropyLoss.html).

## 17.9 · Calculer sans débordement

Une formule juste peut donner `inf` ou `nan` sur ordinateur. Les activations sont pleines d'exponentielles, et l'exponentielle grandit très vite : en `float64`, $e^{z}$ **déborde** (devient `inf`, avec un `RuntimeWarning: overflow`) dès $z > 709{,}78$, et s'arrondit à 0 (**sous-dépassement**, sans avertissement) dès $z < -745$ ; en `float32`, le format des GPU, les limites sont $88{,}7$ et environ $-104$. Des logits de quelques centaines ne sont pas rares dans un réseau mal réglé. Quatre principes suffisent pour toutes les fonctions du chapitre ; 🔨 17.13 et 17.15 te les font appliquer, et 🐛 17.17 te fait réparer un code qui les ignore.

**1. Ne prendre l'exponentielle que d'un nombre négatif ou nul.** $1/(1 + e^{-z})$ déborde pour $z$ très négatif (car $e^{-z}$ explose), mais la forme équivalente $e^{z}/(1 + e^{z})$ ne déborde pas, puisque $e^{z} \le 1$ quand $z \le 0$. Une sigmoïde stable choisit la forme selon le signe de $z$ : avec $e = e^{-|z|}$, c'est $1/(1 + e)$ si $z \ge 0$ et $e/(1 + e)$ sinon. C'est l'astuce que ta `logistic.sigmoid` du ch. 13 utilisait déjà. La même idée donne une softplus stable, $\log(1 + e^{z}) = \max(z, 0) + \log(1 + e^{-|z|})$.

**2. Attention à `np.where`.** `np.where(z > 0, z, alpha * (np.exp(z) - 1))` calcule les **deux** branches sur **tout** le tableau, puis choisit : l'exponentielle de $z = 1000$ est calculée (et déborde) même si elle est ensuite écartée. On protège l'argument de la branche dangereuse, par exemple `np.exp(np.minimum(z, 0))` : sur les cases où cette branche sera retenue, rien ne change.

**3. Soustraire le maximum avant la softmax.** Comme $\mathrm{softmax}(\mathbf{z} - m) = \mathrm{softmax}(\mathbf{z})$, on prend $m = \max_j z_j$ : le plus grand terme devient $e^{0} = 1$, rien ne déborde, et la somme vaut au moins 1, si bien qu'on ne divise jamais par 0. Sans cela, des logits de l'ordre de 1 000 donnent `inf / inf = nan`, et des logits de l'ordre de $-1\ 000$ donnent $0/0$ : `nan` aussi. Sur un batch, le maximum se prend **par ligne** (l'axe des classes), avec `keepdims=True` pour que la soustraction se diffuse sur la bonne dimension (0A).

**4. Calculer les logarithmes directement.** `np.log(softmax(z))` vaut `-inf` dès qu'une probabilité s'arrondit à 0, ce qui arrive pour un écart de scores de plus de 745 environ : une loss infinie, puis des `nan` partout. L'astuce **log-sum-exp** du ch. 13 l'évite :
$$\log \sum_j e^{z_j} = m + \log \sum_j e^{z_j - m}, \qquad m = \max_j z_j,$$
et $\mathrm{log\_softmax}(\mathbf{z}) = (\mathbf{z} - m) - \log \sum_j e^{z_j - m}$ ne calcule jamais $\log 0$. NumPy et SciPy offrent des outils précis pour les cas voisins : `np.log1p(u)` pour $\log(1 + u)$ quand $u$ est petit, `np.expm1(u)` pour $e^{u} - 1$ (l'ELU près de 0), `np.logaddexp(a, b)` pour $\log(e^{a} + e^{b})$, `scipy.special.logsumexp`, `expit`, `softmax` et `log_softmax`.

> 🧮 **Rappel outil — voir les avertissements de NumPy** — Un débordement ne lève pas d'erreur en NumPy : il rend `inf` et affiche un `RuntimeWarning` (une seule fois par ligne de code, par défaut). Pour le transformer en erreur pendant un test ou un débogage : `with np.errstate(over="raise", invalid="raise"):` (un `FloatingPointError` signale alors la première opération fautive) ; `np.isfinite(x).all()` vérifie qu'un tableau ne contient ni `inf` ni `nan`. Les tests de ta librairie font de même : aucune de tes fonctions ne doit émettre d'avertissement, ni rendre une valeur infinie, pour des entrées entre $-1\ 000$ et $1\ 000$. *Mini-exemple :* `np.exp(800.0)` rend `inf` avec un avertissement ; `np.exp(np.minimum(800.0, 0.0))` rend 1.0 sans rien dire, et c'est cette branche-là que `np.where` écartera.

**Calculer en `z`, pas en `a`.** Dernier principe, qui n'est pas numérique mais tout aussi silencieux : les dérivées de ta librairie prennent la **pré-activation** $z$ (encadré du §17.6). Une confusion entre $z$ et $a = f(z)$ ne lève aucune erreur, puisque les deux tableaux ont la même forme ; elle donne seulement des gradients faux. Pour la sigmoïde, `sigmoid_derivative(a)` calcule $\sigma(\sigma(z))(1 - \sigma(\sigma(z)))$ au lieu de $\sigma(z)(1 - \sigma(z))$ : environ $0{,}20$ au lieu de $0{,}045$ en $z = 3$.

## 17.10 · Choisir une activation, et tester une famille de fonctions

**Deux questions suffisent pour partir.** La couche de **sortie** se choisit d'après la tâche, les couches **cachées** d'après le réseau :

![Arbre de décision : quelle couche ? La dernière : quelle tâche ? régression, identité ; quantité positive, softplus ; binaire ou multi-étiquette, une sigmoïde par classe ; multi-classe, softmax, calculée dans la loss en PyTorch. Les autres : quel réseau ? MLP ou CNN, ReLU avec He, leaky ou ELU si des neurones meurent ; Transformer, GELU ou SwiGLU ; LSTM ou GRU, sigmoïde dans les portes et tanh pour l'état](figures/arbre_activations.png)

*À regarder : la première question sépare la sortie, où la tâche décide, des couches cachées, où le type de réseau décide ; l'arbre est repris dans `annexes/quel_modele_quand.md`.*

Ces règles ne sont que des points de départ : sur un problème donné, le choix se vérifie par validation (ch. 8), et 📦 17.20 te fait comparer les quatre activations de scikit-learn sur deux problèmes ; 🔬 17.23 te montre ce que chaque choix fait aux gradients d'un réseau profond. La loss va avec la sortie : erreur quadratique pour une régression, cross-entropy binaire pour une sigmoïde (une par classe en multi-étiquette), cross-entropy pour une softmax (ch. 6 et 18).

**Tester toute une famille.** Dix activations et dix dérivées partagent beaucoup de propriétés : même forme en sortie qu'en entrée, `float64`, entrée intacte, valeurs finies sans avertissement, dérivée égale à la pente numérique (ch. 5) loin des coudes. Écrire dix fois chaque test serait long et fragile ; pytest permet d'écrire **un** test et de l'exécuter sur toute la famille, avec `@pytest.mark.parametrize` (0A). Un **test de propriété** vérifie une relation qui doit être vraie pour beaucoup d'entrées, plutôt qu'une valeur précise : $\sigma(-z) = 1 - \sigma(z)$, $\tanh$ impaire, $\mathrm{softmax}(\mathbf{z} + c) = \mathrm{softmax}(\mathbf{z})$, des lignes de Jacobienne de somme nulle. Les tests de ta librairie sont écrits ainsi (leurs identifiants, comme `[relu]` ou `[softplus-beta2]`, désignent le cas), et 🛠️ 17.22 te fait écrire ta propre batterie.

> 🧮 **Rappel outil — `pytest.mark.parametrize` et les tests de propriétés** — Le décorateur `@pytest.mark.parametrize("noms", valeurs, ids=...)` exécute une fonction de test une fois par valeur ; `ids` donne à chaque cas un nom lisible dans le rapport, et `pytest.param(..., id="...")` nomme un cas isolé. Deux décorateurs empilés font le produit cartésien des cas. Un exemple de propriété, sur une fonction `f` à tester :
> ```python
> import numpy as np
> import pytest
>
> @pytest.mark.parametrize("z", [np.linspace(-5, 5, 11), np.array([[0.5, -2.0]])], ids=["line", "matrix"])
> @pytest.mark.parametrize("c", [1.0, -30.0], ids=["plus_one", "minus_thirty"])
> def test_shift_does_not_change_the_result(z, c):
>     assert np.allclose(f(z + c), f(z))
> ```
> pytest en fait quatre tests, nommés par exemple `test_shift_does_not_change_the_result[minus_thirty-line]`, et `pytest -k minus_thirty` ne lance que ceux-là. Une propriété bien choisie attrape des erreurs qu'un exemple isolé laisse passer, mais elle ne remplace pas une comparaison à un **oracle** de confiance (SciPy, PyTorch), qui vérifie les valeurs elles-mêmes. *Mini-exemple :* une GELU écrite avec $\mathrm{erf}(z/2)$ au lieu de $\mathrm{erf}(z/\sqrt{2})$ garde l'allure d'une GELU, passe par 0 et vérifie encore $\mathrm{GELU}(z) - \mathrm{GELU}(-z) = z$ ; seule une comparaison à un oracle (`scipy.special.erf`) l'attrape.

## Les pièges classiques ⚠️ (récapitulatif)

<details>
<summary>Le tableau des quinze pièges (≈ 3 min)</summary>

| Piège | Exemple | Ce qu'il faut faire |
|---|---|---|
| oublier l'activation dans les couches cachées | `mlp_forward(X, params)` sans `activation` : 10 couches qui calculent une seule application affine | une non-linéarité après chaque couche cachée ; l'identité seulement en sortie |
| croire qu'une activation affine suffit | $f(z) = 2z + 1$ « pour donner du relief » | une fonction qui n'est pas une droite unique |
| une leaky ReLU de pente 1 | une PReLU qu'on laisse dériver vers $\alpha = 1$ | une pente $0 < \alpha < 1$ ; surveiller la pente apprise |
| des ReLU mortes | après quelques pas d'un learning rate trop grand, 40 % des neurones sortent 0 sur tout le dataset d'entraînement | He, entrées standardisées, learning rate plus petit, leaky ReLU ; compter les neurones toujours nuls |
| des sigmoïdes empilées dans un réseau profond | 15 couches cachées sigmoïdes : les premières couches n'apprennent rien | ReLU ou GELU dans les couches cachées ; la sigmoïde en sortie seulement |
| une dérivée prise en `a` au lieu de `z` | `sigmoid_derivative(a)` dans une rétropropagation | une convention unique, écrite dans la docstring : ici, `z` |
| une dérivée de ReLU qui vaut 1 en 0 | `(z >= 0).astype(float)` | `z > 0` : la convention de PyTorch |
| une exponentielle qui déborde | `1 / (1 + np.exp(-z))` sur des logits de $-800$ | $e^{-\vert z\vert}$ et deux formes selon le signe ; `scipy.special.expit` |
| `np.where` qui calcule la branche dangereuse | `np.where(z > 0, z, np.exp(z) - 1)` sur $z = 1000$ | protéger l'argument : `np.exp(np.minimum(z, 0))` |
| une softmax sans soustraction du maximum | `np.exp(z) / np.exp(z).sum()` : `nan` pour des logits de 1 000 | `z - z.max(axis=-1, keepdims=True)` d'abord |
| une softmax sur le mauvais axe | `sum(axis=0)` sur un batch `(n, K)` : les colonnes somment à 1 | l'axe des classes, `axis=-1`, avec `keepdims=True` |
| `log(softmax(z))` | une loss `inf` dès qu'une probabilité s'arrondit à 0 | `log_softmax` par log-sum-exp |
| une softmax devant `nn.CrossEntropyLoss` | `loss(torch.softmax(logits, 1), y)` : l'entraînement traîne, sans erreur | passer les logits bruts : la loss applique `log_softmax` elle-même |
| lire des scores comme des probabilités | « le score de A est le double de celui de B, donc A est deux fois plus probable » | la softmax d'abord ; un rapport de probabilités vaut $e^{z_i - z_j}$ |
| une softmax pour une tâche multi-étiquette | des sujets d'articles « politique » et « économie » forcés à se partager une probabilité de 1 | une sigmoïde par classe |

</details>

## Liens avec les autres chapitres 🔗

- **0A et 0B** : NumPy, le broadcasting de `keepdims=True`, `pytest.mark.parametrize` (0A.62) ; la dérivée, les règles de la chaîne et du quotient, l'exponentielle, la tangente hyperbolique (0B.17).
- **Ch. 2, 5 et 6** : la loi normale et sa fonction de répartition, derrière GELU ; le point anguleux et la dérivée numérique qui vérifie tes dérivées ; l'entropie et la cross-entropy, que la softmax et `log_softmax` servent.
- **Ch. 10, 13 et 14** : le perceptron et sa marche sans gradient (🔁 17.R3) ; la sigmoïde stable de `mylearn.logistic` et le `logsumexp` de `mylearn.naive_bayes` ; les probabilités d'une forêt, une moyenne qui somme déjà à 1 (🔁 17.R2).
- **Ch. 15 et 16** : le `MLPClassifier` et ses activations ; `mlp_forward`, qui reçoit tes activations, l'initialisation de He pour ReLU et de Glorot pour tanh (🔁 17.R1), les neurones morts.
- **Ch. 18** : la rétropropagation, qui multiplie les dérivées de ce chapitre couche après couche et prend les couples `(f, f′)` de `get_activation` ; le gradient $\mathbf{p} - \mathbf{y}$ de la cross-entropy.
- **Ch. 19, 20, 22, 24 et bonus B3** : les activations de PyTorch (`nn.ReLU`, `nn.GELU`, `nn.SiLU`, `nn.CrossEntropyLoss`) ; les portes des LSTM ; la température d'un modèle de langage et le bloc SwiGLU.

## Guide de lecture et de travail

**Lecture.** Toute la fiche est lue par tous les parcours ; les sections marquées ⏩ sont celles qu'exercent les exercices du **parcours rapide**. Réponds à chaque ✋ avant de déplier sa réponse, regarde les deux animations (les coudes au §17.2, la saturation au §17.6) avant les formules qui les suivent, et refais les mini-exemples sur papier.

**Travail.** Les exercices papier viennent avant le code : ✏️ 17.2 avant 17.12 à 17.14, ✏️ 17.6 avant 17.15, ∂ 17.7 avant 17.16. Dans le notebook, écris et teste chaque groupe de fonctions de `mylearn.nn.activations` avant de passer au suivant. Parcours rapide : les quiz Q1, Q3, Q6, Q8, Q9, Q11 et Q12, les trois rappels, ✏️ 17.1, 17.2 et 17.6, puis 🔮 17.11, 17.12 à 17.15, 📦 17.20 et 🔬 17.23 dans le notebook, et les quatre questions d'entretien (`docs/PARCOURS.md`).

## Pour aller plus loin

Hendrycks et Gimpel pour GELU, Ramachandran et coll. pour swish, Clevert et coll. pour l'ELU, Glorot et coll. pour ReLU, le chapitre 6 de Goodfellow et coll. : liens dans l'encadré replié, avec le maxout et la ReLU bruitée.

<details>
<summary>📚 Pour aller plus loin — le maxout et la ReLU bruitée (≈ 3 min ; pour 🧠 17.Q7 et ✏️ 17.5, facultatifs)</summary>

![La famille ReLU : ReLU et leaky ReLU, ReLU décalée, maxout de trois droites, ReLU bruitée](figures/famille_relu.png)

*À regarder : le maxout ne garde que le dessus de ses droites, d'où sa forme de cuvette ; la ReLU bruitée change d'une passe à l'autre.*

**Maxout.** Le **maxout** (Goodfellow, Warde-Farley, Mirza, Courville et Bengio, 2013) se présente d'une seule variable comme le maximum d'un ensemble de droites : on trace les droites, et la sortie est, pour chaque $z$, la plus haute d'entre elles (comme une peinture versée d'en haut qui ne recouvre que le dessus) :
$$\mathrm{maxout}(z) = \max_{k = 1, \dots, m} (c_k z + d_k).$$
Deux droites bien choisies redonnent ReLU, une leaky ReLU, ou la valeur absolue ; plus de droites donnent des « cuvettes » de formes variées. Un maximum de droites ne peut pas prendre n'importe quelle forme : ✏️ 17.5 te fait découvrir laquelle lui est interdite, et comment la contourner avec plusieurs neurones. Dans l'article d'origine, une unité maxout ne prend pas le maximum de droites d'une **seule** pré-activation $z$ : elle calcule $m$ sommes pondérées **différentes** de ses entrées, $\mathbf{x}\mathbf w_k + b_k$, et en garde la plus grande. Elle a donc $m$ fois plus de poids qu'un neurone ordinaire, et ce n'est pas une fonction élément par élément de $z$ : c'est pourquoi ta librairie ne l'implémente pas.

**ReLU bruitée.** La **ReLU bruitée** (*noisy ReLU*) ajoute un petit bruit aléatoire à l'entrée avant d'appliquer ReLU : deux passes du même exemple ne donnent pas la même sortie. Nair et Hinton (2010) l'ont introduite pour des machines de Boltzmann restreintes, avec un bruit gaussien dont la variance dépend de $z$. Elle sert peu dans les réseaux ordinaires ; l'idée d'injecter du hasard pendant l'entraînement a survécu sous d'autres formes, comme le dropout (ch. 20).

</details>

<details>
<summary>📚 Pour aller plus loin — lectures (≈ 1 min)</summary>

- D. Hendrycks et K. Gimpel, [« Gaussian Error Linear Units (GELUs) »](https://arxiv.org/abs/1606.08415), 2016 : GELU, sa motivation probabiliste, ses approximations, et l'histoire de la SiLU ; la lecture de 📄 17.10.
- P. Ramachandran, B. Zoph et Q. V. Le, [« Searching for Activation Functions »](https://arxiv.org/abs/1710.05941), 2017 : swish, trouvée par une recherche automatique parmi des milliers de formules.
- D.-A. Clevert, T. Unterthiner et S. Hochreiter, [« Fast and Accurate Deep Network Learning by Exponential Linear Units (ELUs) »](https://arxiv.org/abs/1511.07289), ICLR 2016 : l'ELU et l'argument des activations de moyenne proche de 0.
- X. Glorot, A. Bordes et Y. Bengio, [« Deep Sparse Rectifier Neural Networks »](https://proceedings.mlr.press/v15/glorot11a.html), AISTATS 2011 : pourquoi ReLU a pris le dessus sur la sigmoïde et tanh dans les réseaux profonds.
- I. Goodfellow, Y. Bengio et A. Courville, [*Deep Learning*](https://www.deeplearningbook.org/), MIT Press, 2016 (en ligne, gratuit), section 6.3 (les unités cachées) et section 6.2.2.3 (la softmax et sa stabilité).

</details>

<details>
<summary>📖 Si tu lis Glassner — chapitre 17 (vol. 1, p. 672-702)</summary>

**Correspondance.** Les sections 17.1 à 17.8 de la fiche portent les numéros du livre, qui avance en trois temps : à quoi sert une activation et quelle forme elle a (§17.1 et §17.2, p. 672-679), le catalogue des courbes, des plus simples aux plus lisses (§17.3 à §17.7, p. 679-698), puis la softmax (§17.8, p. 699-702). Ses 31 pages sont pour moitié des figures pleine page, sans aucune formule : la fiche ajoute les définitions, les dérivées, la convention aux points anguleux, la saturation chiffrée, GELU et SiLU, la température, la Jacobienne et le calcul sans débordement. L'introduction du §17.3 (p. 679-680) et le §17.3.2 (l'escalier, p. 681, figure 17.7) sont résumés dans le §17.4 de la fiche ; les §17.9 et §17.10 n'existent que dans la fiche. Repères : les attelages du train (figures 17.1 et 17.2, p. 674-676) ; le réseau 3-3-3-1 qui s'effondre en $47A + 6B + 61C$ (figures 17.3 à 17.5, p. 676-678) ; « fonction de transfert » (p. 679) ; les marches (figures 17.8 à 17.10, p. 682-685, avec la valeur de droite au seuil) ; ReLU et leaky ReLU (figures 17.11 et 17.12, p. 685-687, pente 0,1) ; la PReLU et la mise en garde contre $\alpha = 1$ (figure 17.13, p. 687-688) ; la ReLU décalée (figure 17.14, $c = 1$, p. 688-689) ; le maxout (figure 17.15, p. 689-690) ; la ReLU bruitée (p. 690) ; les fonctions lisses (figures 17.16 à 17.21, p. 690-696, le seuil de saturation « $|z| > 6$ environ » p. 696) ; la galerie de neuf courbes (figure 17.22, p. 698) ; la softmax sur six scores (figures 17.23 et 17.24, p. 699-701).

**Le livre, corrigé.** Les trois encadrés de la fiche d'origine, résumés ; le texte complet est dans `annexes/errata_livre.md#ch17`.

> ⚠️ **Le livre, corrigé — la ReLU paramétrique** — p. 687-688 : la pente de la PReLU n'est pas choisie mais **apprise** (He et coll., 2015) ; une pente fixée à la main est une leaky ReLU (⚠️ du §17.5).

> ⚠️ **Le livre, corrigé — « la softmax vue plus haut »** — p. 699 : aucune fonction d'activation softmax n'a été présentée avant ; il n'y a qu'une softmax, celle du §17.8, qui n'est pas une activation au sens du chapitre.

> ⚠️ **Le livre, corrigé — un rapport de probabilités mal estimé** — p. 701 : sur la figure 17.24, le rapport $p_C / p_B$ vaut exactement $e^{z_C - z_B}$, un peu **plus** de 2, et non « un peu moins de 2 fois » (⚠️ du §17.8, ✏️ 17.6).

Le livre présente aussi la sigmoïde et tanh comme premiers choix quand on veut une « vraie » dérivée (p. 696), et la PReLU, ReLU et la leaky ReLU comme premier choix (p. 686) : voir les 🕰️ des §17.5 et §17.6.

**Coquilles et renvois.** Voir `annexes/errata_livre.md#ch17`.

</details>
