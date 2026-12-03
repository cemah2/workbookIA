# 18 · Rétropropagation — fiche de cours

> **Ce que tu sauras faire.** Calculer à la main, puis en NumPy, le gradient de la loss par rapport à **chaque** poids d'un réseau, en un seul aller-retour : la **rétropropagation**. Tu sauras d'où viennent ses formules (la règle de la chaîne, couche par couche), les écrire pour un mini-batch ($\mathbf{X}^\top\boldsymbol{\Delta}$, $\boldsymbol{\Delta}\mathbf{W}^\top$), calculer les losses sur les logits, **vérifier** un gradient par différences finies, entraîner un réseau et diagnostiquer son learning rate, puis construire un micro-autograd, la version miniature de ce que fait PyTorch.

| | |
|---|---|
| **Livre** | vol. 1, ch. 18 « Backpropagation », p. 703-804 (§18.1 à §18.12.10) ; annexe repliée en fin de fiche |
| **Temps total estimé** | ≈ 19 h : la fiche ≈ 1 h 05 (ses ✋ et ses mini-exemples compris), exercices ≈ 17,5 h, 20 flashcards ≈ 0,7 h ; lecture d'origine facultative (annexe en fin de fiche) ; parcours rapide ≈ 8,8 h |
| **Prérequis** | 0A (classes, surcharge d'opérateurs, fermetures, récursivité, `iterate_minibatches`) · 0B (règle de la chaîne, y compris à plusieurs chemins, produit matriciel, transposée) · ch. 5 (descente de gradient, dérivée numérique) · ch. 6 (cross-entropy) · ch. 12 (one-hot) · ch. 13 (log-loss) · ch. 16 (`mlp_forward` et son cache, initialisations, formes) · ch. 17 (dérivées en $z$, softmax, `log_softmax`) |
| **Fichiers du chapitre** | `02_exercices.md` (quiz, rappels, papier, réflexion, entretien) · `03_notebook.ipynb` · `04_indices.md` · `05_solutions.md` et `05_solutions.ipynb` · `06_mes_reponses.md` · `flashcards.csv` |
| **mylearn** | `nn/backward.py` : les losses avec leur gradient (`mse_loss`, 18.12 ; `binary_cross_entropy_with_logits` et `softmax_cross_entropy`, 18.14), la passe arrière d'une couche (`dense_backward`, 18.15) et d'un MLP entier (`mlp_backward`, 18.18), `gradient_check` (18.16). `autograd_mini.py` : la classe `Value` (18.26) et `MiniMLP` (18.28) |

## Feuille de route

**Objectif en une phrase :** savoir calculer, coder et vérifier le gradient d'un réseau, et lire sur une courbe de loss ce qui ne va pas. **Temps :** ≈ 19 h, en deux moitiés séparées par un bilan (commit, flashcards, auto-évaluation) ; parcours rapide ≈ 8,8 h.

**18a · l'algorithme, à la main puis en NumPy**
1. ☐ **Lis** §18.1 à §18.5 (réponds à chaque ✋ avant de déplier) → quiz Q1 à Q5, rappel R3 → papier ✏️ 18.1 → **notebook** : la mise en bouche.
2. ☐ **Lis** §18.6 à §18.10 (regarde les deux animations **avant** les formules) → quiz Q6, Q7, rappel R1 → papier ✏️ 18.2, **18.30** (le palier), 18.4, 18.5, preuve ∂ 18.6 → notebook partie A, puis 18.18 ; **bilan intermédiaire**.

**18b · entraîner, diagnostiquer, l'autograd**
3. ☐ **Lis** §18.11 et la section sur les losses calculées sur les logits → quiz Q8, rappel R2 → papier ✏️ 18.3, preuve ∂ 18.8 → notebook 18.19 à 18.21.
4. ☐ **Lis** §18.12 à §18.12.10 et la vérification d'un gradient → quiz Q9 à Q12, preuve ∂ 18.7, 🧮 18.9, 🗣️ 18.10, 📄 18.11 → notebook partie C (18.22 à 18.25).
5. ☐ **Lis** la section sur le micro-autograd → notebook partie D (18.26 à 18.29), puis la **partie 0** en fin de notebook : reporte tes réponses courtes.
6. ☐ **Entretien** 18.E1 à 18.E5 à voix haute, une minute chacune, puis les **flashcards** (10 min par jour jusqu'au checkpoint).

Si tu bloques : règle des 15 minutes, puis `04_indices.md`, un niveau à la fois. Les encadrés repliés sont facultatifs.

<details>
<summary>Quel exercice pour quelle section (tableau de correspondance)</summary>

| Section | Quiz 🧠 et rappels 🔁 | Papier ✏️ ∂ 🧮 et réflexion | Notebook | Entretien 💼 |
|---|---|---|---|---|
| 18.1 à 18.3 Pourquoi un gradient | Q1, Q2, Q3 | 18.9 | 18.13 | E2 |
| 18.4 Le delta, 18.4.1 | Q4 | 18.1 | 18.16 | |
| 18.5 Un réseau minuscule | Q5, R3 | 18.30, 18.4 | | |
| 18.6 Les deltas de sortie | Q5 | 18.2, 18.30, 18.4, 18.8 | 18.12, 18.14, 18.17 | E5 |
| 18.7 Changer les poids | Q6 | 18.30, 18.4 | 18.15 | |
| 18.8 Les autres deltas | Q6 | 18.30, 18.4, 18.6 | 18.15, 18.18, 18.26 | |
| 18.9 La rétropropagation en action | Q7 | 18.4 | 18.18, 18.19, 18.28 | |
| 18.10 Avec les activations | Q7, R1 | 18.5, 18.6, 18.8 | 18.14, 18.18 | E5 |
| 18.11 Le learning rate, 18.11.1 | Q8, R2 | 18.3 | 18.19 à 18.23, 18.29 | |
| 18.12.1 à 18.12.3 La discussion | Q9 | 18.10 | 18.19, 18.26 à 18.28 | E1 |
| 18.12.4 Garder les neurones en vie | Q10 | | 18.24 | E3 |
| 18.12.5 à 18.12.7 Mini-batches, coût | Q11 | 18.7, 18.9 | 18.17, 18.19, 18.29 | E2 |
| 18.12.8 à 18.12.10 Garanties, histoire, formes | Q12 | 18.6, 18.7, 18.11 | 18.15 à 18.17, 18.22, 18.23, 18.25 | E4 |
| Les losses sur les logits | | 18.2, 18.8 | 18.12, 18.14 | E5 |
| Vérifier un gradient | | | 18.16, 18.17, 18.25, 18.27 | E4 |
| Un micro-autograd | | | 18.26 à 18.28 | E1 |

</details>

<details>
<summary>Lire les formules</summary>

Comme au ch. 16, un exemple est une **ligne** : une couche reçoit $\mathbf{x}$ (ou $\mathbf a_{\text{prev}}$, les sorties de la couche d'avant), calcule la **pré-activation** $\mathbf{z} = \mathbf{x}\mathbf{W} + \mathbf{b}$ avec $\mathbf{W}$ de forme $(n_{in}, n_{out})$, puis l'**activation** $\mathbf{a} = f(\mathbf{z})$ ; $w_{ij}$ relie le neurone $i$ d'une couche au neurone $j$ de la suivante, comme le nom « $AC$ » relie $A$ à $C$. $L$ (ou $\mathcal{L}$ quand $L$ désigne aussi le nombre de couches) est la **loss**, $\hat{y}$ la prédiction et $y$ la cible, $\eta$ le **learning rate**. Le **delta** d'un neurone $j$ est $\delta_j = \partial L / \partial z_j$ ; pour un batch, les deltas d'une couche forment la matrice $\boldsymbol{\Delta}$ de forme $(n, n_{out})$, une ligne par exemple. $\odot$ est le produit case par case, $\mathbf{1}$ un vecteur de uns. $\log$ est le logarithme naturel : les losses de ce chapitre sont en **nats**, comme dans PyTorch.

</details>

## Objectifs d'apprentissage

À la fin du chapitre, tu sais :
- **calculer à la main** les deltas et les gradients d'un petit réseau, avec et sans activation, puis faire un pas de mise à jour ;
- **dériver** les équations de la rétropropagation avec la règle de la chaîne, pour un neurone, puis en **forme matricielle** pour un mini-batch ;
- **implémenter** en NumPy les losses et leurs gradients, la passe arrière d'un MLP et la **vérification du gradient** par différences finies ;
- **construire** un micro-autograd (une classe `Value`) et t'en servir pour entraîner un petit réseau ;
- **entraîner** un MLP from scratch et **diagnostiquer** l'effet du learning rate (divergence, lenteur, plateaux) ;
- **repérer** des neurones saturés et des ReLU mortes à partir des activations et des gradients ;
- **expliquer** la rétropropagation, son coût et ses limites en entretien.

> 🎯 **Où tu vas t'en servir**
> - **Mini-projet :** MP4.2 bâtit la couche `Dense` de ton mini-framework sur ton `dense_backward` (18.15) ; MP4.3 calcule ses losses avec ton `softmax_cross_entropy` et ton `mse_loss` (18.14, 18.12) et vérifie le gradient du réseau entier avec ton `gradient_check` (18.16).
> - **Entretien :** « explique la rétropropagation en une minute » (💼 18.E1), « pourquoi pas les différences finies ? » (18.E2), « gradient évanescent ? » (18.E3), « comment vérifies-tu un gradient ? » (18.E4), « pourquoi la loss sur les logits ? » (18.E5).
> - **Métier :** personne n'écrit la passe arrière d'un réseau à la main, mais un entraînement qui stagne se débogue en regardant les gradients, et toute opération maison se teste par différences finies.
> - **Ce que tu sauras montrer :** un MLP en NumPy dont chaque gradient est vérifié contre PyTorch et les différences finies, qui atteint 97 % sur MNIST (🏆 18.29), et un micro-autograd de 100 lignes.
> - **Si tu n'as que 20 minutes ce soir :** ✏️ 18.30, 🔮 18.13, les dix premières flashcards.

## L'essentiel en 10 lignes

1. Entraîner un réseau, c'est faire baisser une **loss** en ajustant ses poids ; il faut savoir dans quel sens pousser **chaque** poids : c'est le signe de la dérivée $\partial L / \partial w$.
2. Essayer les poids un par un coûterait au moins une passe avant par poids : des millions de passes pour un seul pas. La rétropropagation donne **tous** les gradients pour le prix d'environ trois passes.
3. Le **delta** d'un neurone, $\delta_j = \partial L / \partial z_j$, dit de combien la loss bouge quand sa pré-activation bouge un peu : $\Delta L \approx \delta_j \cdot \Delta z_j$.
4. Pour un neurone de sortie et la loss $\frac12\sum_k(\hat y_k - y_k)^2$ sans activation, $\delta_k = \hat y_k - y_k$ : la prédiction **moins** la cible.
5. Le gradient d'un poids est le produit de ce qui **entre** par le delta de ce qui **reçoit** : $\partial L / \partial w_{ij} = a_i \cdot \delta_j$ ; celui d'un biais est $\delta_j$.
6. Le delta d'un neurone caché se calcule à partir des deltas de la couche **suivante** : $\delta_j = f'(z_j) \sum_k w_{jk} \cdot \delta_k$, une somme sur tous les chemins. D'où le nom **rétro**propagation.
7. On met ensuite à jour tous les poids d'un coup : $w \leftarrow w - \eta \cdot \partial L / \partial w$. Trop grand, le **learning rate** $\eta$ fait diverger ; trop petit, il fait ramper ; il y a souvent des **plateaux**.
8. Pour un mini-batch, tout s'écrit en matrices : $d\mathbf{W} = \mathbf A_{\text{prev}}^\top\boldsymbol{\Delta}$, $d\mathbf{b} = \mathbf{1}^\top\boldsymbol{\Delta}$, et $\boldsymbol{\Delta}\mathbf{W}^\top$ repart vers la couche d'avant. Les formes dictent les formules.
9. Softmax suivie de la cross-entropy : le gradient par rapport aux logits vaut $\mathbf{p} - \mathbf{y}$ ; on calcule toujours ces losses **sur les logits**.
10. Un gradient se **vérifie** par différences finies centrées ; la rétropropagation est un cas de **différentiation automatique en mode inverse**, ce que font `torch.autograd` et ton micro-autograd `Value`.

![Les deux passes d'un neurone H : à l'aller, la somme pondérée des sorties de la couche d'avant puis l'activation ; au retour, la somme pondérée des deltas de la couche d'après, multipliée par la dérivée de l'activation au même z](figures/deux_passes.png)

*À regarder : la carte du chapitre. Le même neurone, deux fois : à l'aller il pondère des sorties et applique* $f$*, au retour il pondère des deltas et multiplie par* $f'(z)$*, avec le* $z$ *gardé de l'aller.*

## 18.1 à 18.3 · Pourquoi un gradient, et pourquoi pas les différences finies ⏩

Un arbre de décision (ch. 13) arrive avec sa méthode d'apprentissage ; un réseau de neurones n'est qu'un assemblage de petits calculs, et rien en lui ne dit comment changer ses poids quand il se trompe. Il faut une méthode générale : c'est la rétropropagation. Pourquoi l'apprendre, si PyTorch la fait ? Pour quatre raisons : lire la littérature et en parler ; **diagnostiquer** un réseau qui apprend mal (un gradient qui s'éteint, une loss mal posée) ; comprendre les idées qui s'appuient sur elle ; et l'élégance d'un algorithme qui rend facile un problème autrement hors de portée. La deuxième sert tous les jours (A. Karpathy, « *Yes you should understand backprop* », 2016).

On pourrait apprendre **sans dérivée** : choisir un poids au hasard, le changer un peu, refaire la passe avant, garder le changement si la loss baisse. Ça finit par marcher, mais chaque essai ne touche qu'un poids et coûte une passe avant ; le sens est tiré à pile ou face, donc la moitié des essais partent du mauvais côté ; et améliorer un exemple peut en dégrader d'autres. Le biais n'a pas besoin d'un traitement à part : avec l'**astuce du biais** du ch. 10, c'est le poids d'une entrée qui vaut toujours 1.

Le gradient récupère ce que la méthode lente gaspille. Le **sens** d'abord : une dérivée $\partial L / \partial w$ positive dit qu'augmenter le poids fait monter la loss, donc on le diminue. Le **nombre** ensuite : si toutes les dérivées s'obtiennent d'un coup, on bouge tous les poids ensemble, chacun selon la sienne. Le pari tient si les pas restent **petits**, car une dérivée ne renseigne que sur le voisinage du point. Les différences finies du ch. 5 donnent bien ces dérivées, mais au prix de deux passes avant par poids.

> ✋ **Arrête-toi — le coût des différences finies** — Un réseau a 10 millions de poids et une passe avant coûte 2 ms. Combien de temps pour un seul gradient par différences finies centrées ? Et par rétropropagation, à environ trois passes ?
> Écris ta réponse avant de lire la suite.
>
> <details><summary>Réponse</summary>
>
> $2 \times 10^7$ passes $\times$ 2 ms $= 4 \times 10^4$ s, environ **11 heures** pour **un** pas ; la rétropropagation : environ 6 ms. Le rapport, des millions, grandit avec le nombre de poids.
>
> </details>

Pour suivre le raisonnement sans se perdre, on retire d'abord les activations : chaque neurone rend sa somme pondérée, $a = z$ (l'activation identité, de dérivée 1). Tu sais depuis le ch. 17 qu'un tel réseau s'effondre en une couche : c'est un échafaudage, retiré au §18.10.

## 18.4 · Sorties des neurones et erreur du réseau ⏩

L'apprentissage d'un exemple se fait en deux étapes : la rétropropagation proprement dite calcule un nombre, le **delta**, pour chaque neurone ; puis l'**étape de mise à jour** se sert des deltas et des sorties pour changer chaque poids. Au sens strict, la mise à jour ne fait pas partie de la rétropropagation, et c'est elle que les optimiseurs du ch. 19 changeront.

### 18.4.1 · L'erreur change proportionnellement ⏩

Dans un réseau fait de produits et de sommes, l'effet sur la loss d'un petit changement de la sortie d'un neurone est **proportionnel** à ce changement : deux fois plus grand, deux fois plus d'effet. Ce coefficient est le **delta** du neurone. Seul compte l'écart **absolu**, jamais l'écart relatif : une sortie qui passe de 7 à 7,5, ou de 700 à 700,5, fait bouger la loss du même $0{,}5 \cdot \delta$.

> ✋ **Arrête-toi — le signe du delta** — Un neurone de delta $1{,}5$ voit sa sortie monter de $0{,}2$. La loss monte-t-elle ou baisse-t-elle, et d'environ combien ?
> Écris ta réponse avant de lire la suite.
>
> <details><summary>Réponse</summary>
>
> Elle **monte** d'environ $1{,}5 \times 0{,}2 = 0{,}3$ : delta et changement de même signe font monter la loss. Pour la faire baisser, il fallait faire baisser la sortie.
>
> </details>

$$\Delta L \approx \delta \cdot \Delta a .$$

Le signe se lit d'un coup d'œil : si $\delta$ et $\Delta a$ ont le **même** signe, la loss monte ; s'ils ont des signes **opposés**, elle baisse. Le même raisonnement vaut pour un **poids**, qui multiplie une sortie : connaître ce coefficient pour chaque poids, c'est savoir dans quel sens le corriger.

> 🧮 **Rappel maths — la dérivée, meilleure approximation linéaire** — Pour une fonction $L(a)$ dérivable, $L(a + h) = L(a) + L'(a) \cdot h + \text{(un reste négligeable devant } h\text{)}$ quand $h$ tend vers 0 (0B, ch. 5). Le delta est exactement $L'(a)$ : la pente de la tangente. La prévision $\Delta L \approx L'(a) \cdot h$ est d'autant meilleure que $h$ est petit, et peut être très fausse pour un grand pas : c'est pour cela que la descente de gradient avance à petits pas. Avec plusieurs variables, $\Delta L \approx \sum_j \frac{\partial L}{\partial a_j} \cdot \Delta a_j$.

> 📐 **Conventions de la fiche — de quel delta parle-t-on ?** — Le delta est ici la dérivée par rapport à la **pré-activation**, $\delta_j = \partial L / \partial z_j$, comme dans `mylearn`, chez Nielsen et dans la plupart des cours. Dès qu'il y a une activation, c'est un autre nombre que $\partial L / \partial a_j$ : $\partial L / \partial z = f'(z) \cdot \partial L / \partial a$. Sans activation, $a = z$ et les deux coïncident.

## 18.5 · Un réseau minuscule ⏩

Tout l'algorithme se déroule sur un réseau à deux entrées $X$ et $Y$, deux neurones cachés $A$ et $B$ et deux neurones de sortie $C$ et $D$, dont les sorties $P_1$ et $P_2$ disent à quel point le point ressemble à chacune des deux classes. Ce ne sont pas des probabilités : elles ne somment pas forcément à 1, et l'on prédit la plus grande. Chaque poids porte le nom des deux neurones qu'il relie, celui de départ d'abord : $XA$, $YA$, $XB$, $YB$, $AC$, $BC$, $AD$, $BD$, huit poids, sans biais. On note $A_o$ la sortie d'un neurone et $\delta_A$ son delta.

Dans les conventions du ch. 16, ce réseau a deux couches (la couche d'entrée ne calcule rien et ne compte pas) et deux matrices de poids, une ligne par neurone de départ et une colonne par neurone d'arrivée :

$$\mathbf W_1 = \begin{pmatrix} XA & XB \cr YA & YB \end{pmatrix}, \qquad \mathbf W_2 = \begin{pmatrix} AC & AD \cr BC & BD \end{pmatrix}.$$

Tu feras sa rétropropagation à la main dans ✏️ 18.30 (la passe avant donnée), puis en entier dans ✏️ 18.4 ; le notebook (🔮 18.27) comparera tes nombres à ceux de ton `mlp_backward`, de ton micro-autograd et des différences finies.

## 18.6 · Étape 1 : les deltas des neurones de sortie ⏩

On part de la fin. Pour comparer les sorties $(P_1, P_2)$ au label, on code celui-ci en **one-hot** (ch. 12) : $(1 ;\ 0)$ pour la première classe, $(0 ;\ 1)$ pour la seconde ; on parle aussi de **cible** (*target*). La loss prend ces quatre nombres et en rend un seul, nul si les sorties valent le label. Le label étant fixé, la loss est une **cuvette** au-dessus du plan $(P_1, P_2)$, dont le fond est posé sur le label. En la coupant à $P_2$ fixé, on obtient une courbe en $P_1$ ; la pente de sa tangente au point actuel est le delta de $C$.

![La cuvette de la loss quadratique pour le label (1 ; 0), vue de dessus : le point des deux sorties part de (−0,3 ; 0,6) et descend à petits pas vers le label ; à droite, la tranche à P2 actuel et sa tangente, redessinées à chaque pas, avec la pente δ₁ et le minimum de la tranche](figures/anim_cuvette.gif)

*Regarde la tranche de droite : à chaque pas elle change, sa pente (le delta) rapetisse, et son minimum n'est pas 0 tant que* $P_2$ *est faux. D'où les petits pas : chaque mouvement change les deltas. — [version fixe](figures/anim_cuvette.png) · [pas à pas](figures/anim_cuvette_pas.png) · à ton rythme dans le notebook (cellule 🎞️)*

> ✋ **Arrête-toi — le delta de sortie** — Une sortie vaut 2 et sa cible 3, avec la loss $\frac12(\hat{y} - y)^2$ et sans activation. Son delta est-il positif ou négatif ? Faut-il augmenter ou baisser la sortie ?
> Écris ta réponse avant de lire la suite.
>
> <details><summary>Réponse</summary>
>
> $\delta = \hat{y} - y = 2 - 3 = -1$, **négatif** : augmenter la sortie fait baisser la loss, il faut l'**augmenter**. C'est bien la pente de la parabole en $\hat{y} = 2$.
>
> </details>

En pratique, on choisit une loss dont la dérivée s'écrit simplement. Pour l'**erreur quadratique**

$$L = \frac12 \sum_k (\hat y_k - y_k)^2, \qquad \frac{\partial L}{\partial \hat y_k} = \hat y_k - y_k ,$$

le delta d'un neurone de sortie sans activation est donc **la prédiction moins la cible**. Sur l'animation, le label est $(1 ;\ 0)$ et les sorties valent d'abord $(-0{,}3 ;\ 0{,}6)$ : $\delta_C = -0{,}3 - 1 = -1{,}3$ (augmenter $P_1$ fait baisser la loss) et $\delta_D = 0{,}6$ (il faut baisser $P_2$). Le $\frac12$ n'est là que pour simplifier la dérivée ; sans lui, tous les deltas doublent. La **MSE** de scikit-learn et de PyTorch, $\frac{1}{n}\sum (\hat{y} - y)^2$, est une moyenne sans $\frac12$ : son gradient vaut $\frac{2}{n}(\hat{\mathbf{y}} - \mathbf{y})$, et c'est la convention de ton `mse_loss`.

> ⚠️ **Piège classique — le signe du delta de sortie** — On lit parfois que le delta de sortie est « la cible moins la sortie ». C'est l'**opposé** de la pente : pour $L = \frac12(\hat{y} - y)^2$, la dérivée vaut $\hat{y} - y$. Combinée à une mise à jour qui **soustrait** $\eta \cdot a \cdot \delta$, cette convention ferait **monter** la loss à chaque pas. Retiens une seule convention : $\delta = \partial L / \partial z$, ici $\hat{y} - y$, et $w \leftarrow w - \eta \cdot a \cdot \delta$. ✏️ 18.2 te fait vérifier le signe sur un pas.

> 🕰️ **Mise à jour (2026) — la loss d'un classifieur** — **En 2018 :** l'erreur quadratique sur des sorties « ressemblances », sans softmax, pour garder les calculs simples. · **Aujourd'hui :** un classifieur sort des **logits**, et la loss est une cross-entropy calculée directement sur eux : `torch.nn.CrossEntropyLoss` (qui attend « *the unnormalized logits for each class* ») ou `torch.nn.BCEWithLogitsLoss` pour une sortie binaire (qui s'appuie sur « *the log-sum-exp trick for numerical stability* ») ; l'erreur quadratique est réservée à la régression. · **Faut-il quand même l'apprendre ?** Oui : elle rend les calculs à la main faciles, et c'est la loss de toute régression. · *Source :* [documentation de `CrossEntropyLoss`](https://docs.pytorch.org/docs/2.11/generated/torch.nn.CrossEntropyLoss.html), [de `BCEWithLogitsLoss`](https://docs.pytorch.org/docs/2.11/generated/torch.nn.BCEWithLogitsLoss.html)

## 18.7 · Étape 2 : utiliser les deltas pour changer les poids ⏩

Regarde maintenant le poids $AC$. La valeur qui arrive dans $C$ par ce fil est $A_o \times AC$. Si l'on ajoute $\Delta w$ au poids, cette valeur change de $A_o \cdot \Delta w$, la sortie de $C$ aussi (sans activation), et la loss de $A_o \cdot \Delta w \cdot \delta_C$. Autrement dit :

$$\frac{\partial L}{\partial w_{AC}} = A_o \cdot \delta_C \qquad \text{et, en général,} \qquad \frac{\partial L}{\partial w_{ij}} = a_i \cdot \delta_j, \qquad \frac{\partial L}{\partial b_j} = \delta_j .$$

Le gradient d'un poids est la sortie du neurone de **départ** multipliée par le delta du neurone d'**arrivée**. Pour faire baisser la loss, on retire au poids une petite fraction de ce produit : $w_{ij} \leftarrow w_{ij} - \eta \cdot a_i \cdot \delta_j$. Mini-exemple : une sortie $a_i = 0{,}8$ et un delta $\delta_j = -0{,}5$ donnent un gradient de $-0{,}4$ ; avec $\eta = 0{,}2$, le poids **augmente** de $0{,}08$. Combien baisse la loss ? Pas d'une quantité fixe : d'environ $\eta \cdot (a_i \cdot \delta_j)^2$ pour un petit pas, ce que ∂ 18.6 te fera démontrer.

## 18.8 · Étape 3 : les deltas des autres neurones ⏩

Reste à trouver les deltas des neurones cachés, et c'est là le tour de force.

> ✋ **Arrête-toi — un neurone caché** — Le neurone $A$ alimente $C$ et $D$. Si sa sortie monte un peu, par combien de chemins la loss est-elle touchée ? Combien de termes aura donc $\delta_A$, et lesquels ?
> Écris ta réponse avant de lire la suite.
>
> <details><summary>Réponse</summary>
>
> Deux chemins, donc deux termes : par $C$, l'effet $AC \cdot \delta_C$ ; par $D$, l'effet $AD \cdot \delta_D$. Ils s'**additionnent** : $\delta_A = AC \cdot \delta_C + AD \cdot \delta_D$.
>
> </details>

![Le réseau X, Y vers A, B vers C, D : la passe avant allume les neurones en bleu (A = 1,5 ; B = 2 ; C = −0,25 ; D = 0,25), les deltas de sortie apparaissent en orange (−0,25 et −0,75), deux flèches orange remontent de C et D vers A puis vers B où leurs contributions s'additionnent (δA = 0,25 ; δB = −0,25), chaque fil s'épaissit selon son gradient, puis les huit poids bougent et la loss passe de 0,3125 à 0,0351](figures/anim_retropropagation.gif)

*Suis les flèches orange : chaque delta caché est la somme de ce qui revient par chaque chemin, et chaque fil reçoit (sortie de départ) × (delta d'arrivée). — [version fixe](figures/anim_retropropagation.png) · [pas à pas](figures/anim_retropropagation_pas.png) · à ton rythme dans le notebook (cellule 🎞️)*

Si la sortie de $A$ monte de $\Delta a$, la valeur qui arrive dans $C$ monte de $AC \cdot \Delta a$, et la loss de $AC \cdot \delta_C \cdot \Delta a$ par ce chemin. Par le second chemin, elle bouge encore de $AD \cdot \delta_D \cdot \Delta a$. D'où

$$\delta_A = AC \cdot \delta_C + AD \cdot \delta_D \qquad \text{et, en général,} \qquad \delta_j = \sum_k w_{jk} \cdot \delta_k \ \ \text{(sans activation)}.$$

Mini-exemple : un neurone caché relié à deux neurones de sortie par des poids $2$ et $-1$, de deltas $0{,}5$ et $0{,}25$, a pour delta $2 \times 0{,}5 + (-1) \times 0{,}25 = 0{,}75$. Plus besoin de $C$ lui-même : son delta suffit. Il suffit, pour une couche, des deltas de la couche **suivante** et des poids qui y mènent, quelle que soit la profondeur du réseau.

> 🧮 **Rappel maths — la règle de la chaîne à plusieurs chemins** — Si $L$ dépend de $a$ à travers plusieurs quantités intermédiaires $z_1, \dots, z_m$ (ici les pré-activations des neurones qui reçoivent $a$), alors $\dfrac{\partial L}{\partial a} = \sum_{k=1}^{m} \dfrac{\partial L}{\partial z_k} \cdot \dfrac{\partial z_k}{\partial a}$ : on **somme sur tous les chemins** (0B.29, et son animation [`anim_somme_chemins.gif`](../ch00b_maths/figures/anim_somme_chemins.gif)). Avec $z_k = \sum_i a_i w_{ik} + b_k$, $\partial z_k / \partial a_j = w_{jk}$, et l'on retrouve la formule. Tu la démontreras dans ∂ 18.6.

Une belle symétrie, celle de la carte du chapitre : à l'aller, un neurone **pondère les sorties** de la couche d'avant et les somme ; au retour, il **pondère les deltas** de la couche d'après et les somme, avec les mêmes poids sur les mêmes fils. Même nombre de multiplications : calculer les deltas coûte à peu près autant que calculer les sorties.

## 18.9 · La rétropropagation en action ⏩

Sur un réseau plus grand, 2 → 2 → 4 → 3 → 2, on calcule d'abord les deltas de la couche de sortie, puis ceux de la couche de 3, puis de 4, puis de 2, chaque fois à partir de la couche qu'on vient de finir et des poids qui la relient. Les deltas remontent le réseau couche par couche : c'est la **propagation vers l'arrière**. Une fois tous les deltas connus, on met à jour tous les poids, et il faut **recalculer** les deltas avant le pas suivant, puisqu'ils dépendent des poids. Les neurones d'une même couche ne dépendant pas les uns des autres, tous les deltas d'une couche se calculent **en parallèle** : sur un GPU, une couche de 100 neurones prend le temps d'un seul.

En pseudo-code, pour un exemple et un réseau sans activation :

```
passe avant : calculer et garder la sortie de chaque neurone
pour chaque neurone k de sortie : δ_k = ∂L/∂ŷ_k               (ŷ_k − y_k pour la loss quadratique)
pour chaque couche cachée, de la dernière à la première :
    pour chaque neurone j : δ_j = Σ_k w_jk δ_k               (k : les neurones de la couche suivante)
pour chaque poids w_ij : w_ij ← w_ij − η a_i δ_j ;   pour chaque biais : b_j ← b_j − η δ_j
```

## 18.10 · Avec les fonctions d'activation ⏩

Remettons les activations. Un neurone calcule $z$, puis $a = f(z)$. Un petit changement de $z$ change la sortie de $f'(z) \cdot \Delta z$ : il passe d'autant mieux que la courbe est raide, et il est presque effacé sur une partie plate. Il suffit donc de **multiplier** par la dérivée de l'activation, **évaluée au $z$ de la passe avant** :

$$\delta_j = f'(z_j) \sum_k w_{jk} \cdot \delta_k \quad \text{(neurone caché)}, \qquad \delta_k = f'(z_k) \cdot (\hat y_k - y_k) \quad \text{(sortie activée, loss quadratique)}.$$

Tout est **local** : l'aller ne demande que les sorties de la couche d'avant, le retour que les deltas de la couche d'après, les poids et $f'$. Avec l'activation identité, $f' = 1$, et l'on retrouve tout ce qui précède. Mini-exemple : un neurone sigmoïde de pré-activation $z = 2$ multiplie son delta par $\sigma'(2) = \sigma(2) \cdot (1 - \sigma(2)) \approx 0{,}105$ : à peine un dixième passe. C'est pour cela que ton `mlp_forward` du ch. 16 garde dans son cache, pour chaque couche, l'entrée $\mathbf a_{\text{prev}}$ **et** la pré-activation $\mathbf{z}$ : les fonctions `<nom>_derivative` du ch. 17 prennent $z$, jamais $a$.

> ⚠️ **Piège classique — une activation qui « amplifie »** — Le changement est multiplié par $f'(z)$ : il n'est amplifié que si $f'(z) > 1$. La sigmoïde ne dépasse jamais $\frac14$, elle **atténue** toujours ; tanh atteint 1 en 0 sans le dépasser ; ReLU transmet tel quel du côté positif. Cette atténuation, couche après couche, éteint les gradients d'un réseau profond à sigmoïdes (ch. 17).

> ⚠️ **Piège classique — la dérivée de ReLU en 0** — Les bibliothèques ne « lissent » pas le coude : elles prennent une **valeur conventionnelle** ($\mathrm{ReLU}'(0) = 0$ dans PyTorch, ch. 17). C'est sans conséquence, car une pré-activation tombe rarement sur 0 exactement ; mais une vérification du gradient faite **sur** un coude échoue presque toujours, par une fausse alarme.

## 18.11 · Le learning rate ⏩

Le produit $a_i \cdot \delta_j$ donne une pente, pas une distance : la dérivée ne vaut que près du point, et un pas égal au gradient brut peut largement dépasser le creux. On le multiplie donc par un petit nombre, le **learning rate** $\eta$. Un $\eta$ minuscule rend chaque pas sûr mais l'apprentissage interminable ; un $\eta$ trop grand fait rebondir les poids d'un bord à l'autre du creux, ou les envoie vers l'infini. La manipulation 🎛️ du notebook, juste avant 🔮 18.13, te fait tourner ce bouton sur une parabole et dans une vallée : regarde-la avant l'encadré, qui en donne la raison.

> 🧮 **Rappel maths — la descente sur une parabole** — Le cas le plus simple dit tout : $L(w) = \frac{a}{2}(w - w^\star)^2$, de courbure $a > 0$ et de minimum $w^\star$. Sa dérivée vaut $a \cdot (w - w^\star)$, donc un pas de descente donne $w_{t+1} - w^\star = (1 - \eta a) \cdot (w_t - w^\star)$. L'écart au minimum est multiplié à chaque pas par le **même facteur** $1 - \eta a$ : la suite converge si ce facteur est strictement entre $-1$ et $1$, en oscillant autour de $w^\star$ s'il est négatif ; elle diverge si $|1 - \eta a| > 1$. La bonne taille de pas dépend donc de la **courbure**. Pour un réseau, la loss a des courbures très différentes selon les directions, et c'est la plus forte qui limite $\eta$. Tu en tireras les seuils dans ✏️ 18.3.

> ⚠️ **Piège classique — « un nombre entre 0 et 1 »** — Le learning rate n'est pas une fraction de correction bornée par 1 : la limite au-delà de laquelle la descente diverge dépend de la courbure (✏️ 18.3). Avec les réseaux et les losses usuels, les bonnes valeurs sont en général bien plus petites que 1.

> 🕰️ **Mise à jour (2026) — choisir le learning rate** — **En 2018 :** partir de 0,01, entraîner un moment, puis monter ou baisser par essais. · **Aujourd'hui :** un **balayage logarithmique** (0,001, 0,003, 0,01…), ou le *LR range test* de L. N. Smith (2017) : un court entraînement pendant lequel le learning rate grandit (le *LR finder* de fastai, refait en fin de 🔬 18.23) ; plannings et optimiseurs adaptatifs (ch. 19) font varier $\eta$. · **Faut-il quand même l'apprendre ?** Oui : comprendre l'effet de $\eta$ sert à lire n'importe quelle courbe de loss. · *Source :* [L. N. Smith, « Cyclical Learning Rates for Training Neural Networks »](https://arxiv.org/abs/1506.01186), [documentation de `torch.optim`](https://docs.pytorch.org/docs/2.11/optim.html)

### 18.11.1 · Explorer le learning rate ⏩

Une expérience classique : un petit classifieur sur environ 1 500 points de **lunes** standardisés, deux entrées, deux couches cachées de 4 neurones ReLU, une sortie sigmoïde ; $2 \times 4 + 4 \times 4 + 4 = 28$ poids et 9 biais, soit 37 paramètres. Trois learning rates, les mêmes poids de départ : à 0,5, le réseau met tout dans une seule classe (accuracy d'environ 0,5) et un poids de la couche de sortie saute d'un bord à l'autre ; à 0,05, il sépare les lunes en une quinzaine d'epochs ; à 0,01, il plafonne longtemps vers 90 % d'accuracy avant de repartir et de finir lui aussi à 100 %. Ni trop grand, ni trop petit.

Le **plateau** du troisième essai est fréquent : les poids traversent une région presque plate de la surface de la loss, où le gradient est minuscule. D'après Y. Dauphin et ses coauteurs (2014), en grande dimension ces régions sont bien plus souvent des **points selles** (ch. 5) que des minima locaux ; un poids finit par trouver une pente, et les autres suivent. Le notebook refait cette expérience avec ton propre réseau (🔨 18.19, 🎨 18.21, 🔬 18.23) : ses chiffres dépendront de tes données et de ta graine.

## 18.12 · Discussion

Dix remarques, qui sont autant d'idées à retenir.

### 18.12.1 · La rétropropagation en un seul endroit ⏩

Tout tient en quatre temps : (a) la passe avant, (b) les deltas de sortie, (c) les deltas des couches d'avant, l'une après l'autre, (d) la mise à jour de tous les poids. En forme matricielle, pour un mini-batch de $n$ exemples (les lignes de $\mathbf{X}$) et un réseau de $L$ couches :

```
A_0 = X
pour ℓ = 1 … L :   Z_ℓ = A_{ℓ−1} W_ℓ + b_ℓ ;   A_ℓ = f_ℓ(Z_ℓ)          # passe avant, garder (A_{ℓ−1}, Z_ℓ)
G = ∂L/∂A_L                                                         # donné par la loss, forme (n, n_L)
pour ℓ = L … 1 :
    Δ = G ⊙ f_ℓ'(Z_ℓ)                                               # deltas de la couche ℓ
    dW_ℓ = A_{ℓ−1}ᵀ Δ ;   db_ℓ = somme des lignes de Δ ;   G = Δ W_ℓᵀ   # gradients, puis on recule
pour ℓ = 1 … L :   W_ℓ ← W_ℓ − η dW_ℓ ;   b_ℓ ← b_ℓ − η db_ℓ
```

C'est exactement ce que feront ton `dense_backward` (les trois gradients d'une couche) et ton `mlp_backward` (la boucle sur les couches, à partir du cache de `mlp_forward`). Quand la loss se calcule sur les logits, la dernière couche n'a pas d'activation, et $G$ vaut directement le gradient rendu par la loss.

### 18.12.2 · Ce que la rétropropagation ne fait pas ⏩

On entend souvent qu'elle « fait remonter l'erreur » vers l'entrée. C'est trompeur : l'erreur elle-même ne sert qu'une fois, pour les deltas de sortie. Ce qui remonte, ce sont des **deltas**, des taux de variation de la loss.

### 18.12.3 · Ce qu'elle fait ⏩

Chaque delta est une composante d'un **gradient** : celui de la loss par rapport à la pré-activation d'un neurone. La rétropropagation fait remonter ce gradient, couche par couche ; la mise à jour qui suit est une **descente de gradient**. Vu de plus haut, c'est un cas particulier de la **différentiation automatique en mode inverse**, qui calcule le gradient d'un résultat par rapport à toutes les entrées d'un calcul en remontant le graphe des opérations : ce que fait `torch.autograd`, et ce que fera ta classe `Value`.

> 🕰️ **Mise à jour (2026) — la différentiation automatique** — **En 2018 :** le calcul des deltas, présenté comme ce que les bibliothèques font en interne pour les réseaux. · **Aujourd'hui :** PyTorch, JAX et TensorFlow construisent le **graphe de calcul** de tout programme numérique au fil de son exécution, et en tirent le gradient en mode inverse, sans une ligne de dérivation à la main. · **Faut-il quand même l'apprendre ?** Oui : on ne débogue bien que ce qu'on comprend (gradients qui s'éteignent, `requires_grad` oublié), et la règle de la chaîne est la clé de tous les articles. · *Source :* [A. G. Baydin et coll., *JMLR* 18 (2018)](https://arxiv.org/abs/1502.05767), [documentation de `torch.autograd`](https://docs.pytorch.org/docs/2.11/autograd.html)

### 18.12.4 · Garder les neurones en vie

Prends un neurone sigmoïde de pré-activation 6 : il sort environ 0,9975, et le pousser à 9 ne le ferait passer qu'à 0,9999 ; sa dérivée, $\sigma'(6) \approx 2{,}5 \cdot 10^{-3}$, écrase tout ce qui remonte par lui. Les petits pas ne déplacent alors presque plus ses poids d'entrée : le neurone **sature** et sort du jeu. Quand beaucoup de neurones en sont là, l'apprentissage ralentit, parfois jusqu'à s'arrêter. ReLU est plus net encore : si sa pré-activation est négative pour **tous** les exemples, il sort 0 avec une dérivée nulle et ne reçoit **aucun** gradient ; seul un changement des couches d'avant peut le ranimer : il est **mort**. A. Karpathy rapporte que jusqu'à 40 % des neurones d'un réseau peuvent ne jamais s'activer, avec un learning rate trop grand.

Les remèdes sont ceux des ch. 16 et 17 : une **initialisation** qui garde les pré-activations près de 0 (He, Glorot), un **learning rate** qui ne projette pas les poids trop loin, une **régularisation** qui les garde petits (ch. 20, avec la batchnorm), et des activations sans plateau du côté positif, comme ReLU, ou dont la pente ne s'annule nulle part, comme leaky ReLU. Quand un réseau apprend mal, regarde la distribution des pré-activations et la part de neurones saturés ou morts : 🔬 18.24 le fera pendant un entraînement sur MNIST.

![À gauche, le gradient qui arrive au logit d'une sortie sigmoïde dont le label vaut 1, avec la cross-entropy (σ(z) − y) et avec l'erreur quadratique ((σ(z) − y) σ′(z)) ; à droite, les pré-activations de trois neurones ReLU sur un même batch : vivant, presque éteint, mort](figures/sortie_saturee.png)

*À regarder : à gauche, plus la sortie se trompe (z très négatif), plus la cross-entropy pousse, alors que l'erreur quadratique s'éteint ; à droite, un neurone dont tout l'histogramme est à gauche de 0 ne reçoit plus rien.*

### 18.12.5 · Les mini-batches ⏩

Plutôt que de corriger les poids après chaque exemple, on passe un **mini-batch** de 16, 32 ou 64 exemples, en parallèle, on calcule leurs gradients et l'on fait **une seule** mise à jour, avec leur **moyenne**. C'est plus rapide sur du matériel parallèle, et la moyenne lisse l'effet d'un exemple aberrant. Le nombre de mises à jour d'une epoch est le nombre de mini-batches. Si la loss du batch est la moyenne des losses des exemples, son gradient est la moyenne de leurs gradients, et le $\frac{1}{n}$ se retrouve dans $\boldsymbol{\Delta}$.

> ⚠️ **Piège classique — moyenner les deltas** — Le gradient d'un poids est la **moyenne des produits** $\frac{1}{n}\sum_{\text{ex.}} a_i \cdot \delta_j$. Moyenner d'abord les deltas, puis les multiplier par la moyenne des sorties, ne donne pas en général le même nombre. La matrice $\mathbf A_{\text{prev}}^\top\boldsymbol{\Delta}$ fait le bon calcul toute seule ; tu compareras les deux dans ∂ 18.7.

> 🕰️ **Mise à jour (2026) — la moyenne d'un mini-batch** — **En 2018 :** des mini-batches de 16 à 64 exemples, choisis selon le matériel. · **Aujourd'hui :** la moyenne vient de la loss elle-même (`reduction="mean"`, le défaut de PyTorch) ; les batches vont de 32 à plusieurs milliers d'exemples, et quand la mémoire manque, on **accumule** les gradients de plusieurs petits batches avant une mise à jour (ils s'ajoutent tant qu'on n'appelle pas `zero_grad()`). · **Faut-il quand même l'apprendre ?** Oui : confondre somme et moyenne change l'échelle du gradient, donc le bon learning rate. · *Source :* [documentation de `CrossEntropyLoss` (paramètre `reduction`)](https://docs.pytorch.org/docs/2.11/generated/torch.nn.CrossEntropyLoss.html)

### 18.12.6 · Mises à jour en parallèle

Pour corriger un poids, il suffit de deux nombres : la sortie du neurone d'où il part et le delta de celui où il arrive. Aucune correction n'en attend une autre, et un GPU les fait toutes d'un coup. Le prix : tous les gradients ont été calculés avec les **anciens** poids, alors que corriger un poids proche de l'entrée modifie ce que voient les couches suivantes. Avec de petits pas, l'écart reste négligeable.

### 18.12.7 · Pourquoi la rétropropagation séduit ⏩

Son attrait tient en un chiffre : le gradient par rapport à **tous** les poids coûte un petit nombre fixe de passes avant, quel que soit le nombre de poids. Les différences finies centrées en demandent $2P$ pour $P$ poids : deux millions de passes contre environ trois, pour un million de poids. Aucune autre méthode connue ne fait mieux, malgré ses défauts (learning rate délicat, saturation, neurones morts).

> ⚠️ **Piège classique — « la passe arrière coûte une passe avant »** — Vrai pour les **deltas** seuls. Mais il faut aussi les gradients des poids, $\mathbf A_{\text{prev}}^\top\boldsymbol{\Delta}$, un second produit matriciel de la même taille par couche : la passe arrière coûte environ **deux** passes avant, un pas d'entraînement environ trois. Le point essentiel : une constante, indépendante du nombre de poids (A. Griewank, 2012). Tu le compteras dans ∂ 18.7.

### 18.12.8 · Aucune garantie ⏩

Le perceptron du ch. 10 avait un théorème de convergence ; la rétropropagation n'en a aucun. Un réseau qu'on entraîne pour la première fois déçoit souvent : sa loss stagne, ou descend puis repart en flèche. Premier réflexe : **baisser fortement** le learning rate ; si la loss se met à baisser, même lentement, on pourra le remonter par petites touches. Si rien ne change, le problème est ailleurs (architecture, données). Second réflexe : **vérifier le gradient** par différences finies, parce qu'un gradient faux donne exactement les mêmes symptômes. Le 📈 18.22 t'apprend à lire ces symptômes sur des courbes de loss.

### 18.12.9 · Un peu d'histoire

Le mode inverse est écrit sous sa forme moderne par S. Linnainmaa dans son mémoire de master de **1970**, pour la propagation des erreurs d'arrondi ; P. Werbos propose de l'appliquer aux réseaux en 1974 ; D. Rumelhart, G. Hinton et R. Williams le rendent célèbre en **1986** (*Nature*), en montrant que les neurones cachés apprennent des représentations utiles : tu liras leur article dans 📄 18.11.

### 18.12.10 · Les formes, pas à pas ⏩

Pour lire une présentation mathématique : relever la notation, fixer les indices et réécrire l'équation pour **un** poids, dessiner les objets, reconnaître la règle de la chaîne. Le workbook suit cet ordre : ✏️ 18.4 et ∂ 18.6 neurone par neurone, puis ∂ 18.7 en matrices. Pour retrouver une formule matricielle, une astuce sûre : **les formes**.

> ✋ **Arrête-toi — la forme d'un gradient** — Une couche reçoit $\mathbf A_{\text{prev}}$ de forme $(16, 128)$ et ses deltas $\boldsymbol{\Delta}$ ont la forme $(16, 5)$. Quelle forme doit avoir $d\mathbf{W}$, et quel est le seul produit des deux tableaux qui la donne ?
> Écris ta réponse avant de lire la suite.
>
> <details><summary>Réponse</summary>
>
> $d\mathbf{W}$ a la forme de $\mathbf{W}$, $(128, 5)$ ; le seul produit possible est $\mathbf A_{\text{prev}}^\top\boldsymbol{\Delta}$, $(128, 16) \times (16, 5)$. Le batch disparaît dans la somme.
>
> </details>

![Une couche dense pour n = 6 exemples, 4 entrées, 3 neurones, chaque bloc dessiné à l'échelle : à l'aller X (6, 4) @ W (4, 3) + b = Z (6, 3) ; au retour dW = Xᵀ (4, 6) @ Δ (6, 3), db = 1ᵀ @ Δ, dX = Δ @ Wᵀ (3, 4)](figures/formes_retropropagation.png)

*À regarder : chaque gradient a exactement la forme de son tableau (*$d\mathbf{W}$ *comme* $\mathbf{W}$, $d\mathbf{X}$ *comme* $\mathbf{X}$*), et la dimension commune d'un produit est toujours celle qui disparaît. Le produit matriciel lui-même s'anime au ch. 0B ([`anim_produit_matriciel.gif`](../ch00b_maths/figures/anim_produit_matriciel.gif)).*

> 🧮 **Rappel maths — gradients matriciels** — Pour une couche $\mathbf{Z} = \mathbf{X}\mathbf{W} + \mathbf{1}\mathbf{b}^\top$ et une loss scalaire, notons $\boldsymbol{\Delta} = \partial L / \partial \mathbf{Z}$. Comme $Z_{ik} = \sum_j X_{ij} W_{jk} + b_k$, la règle de la chaîne donne $\dfrac{\partial L}{\partial W_{jk}} = \sum_i X_{ij} \cdot \Delta_{ik}$, soit $\dfrac{\partial L}{\partial \mathbf{W}} = \mathbf{X}^\top\boldsymbol{\Delta}$ ; de même $\dfrac{\partial L}{\partial \mathbf{X}} = \boldsymbol{\Delta}\mathbf{W}^\top$ et $\dfrac{\partial L}{\partial \mathbf{b}} = \mathbf{1}^\top\boldsymbol{\Delta}$, la somme des lignes. Pour une activation $\mathbf{A} = f(\mathbf{Z})$ case par case, $\partial L / \partial \mathbf{Z} = (\partial L / \partial \mathbf{A}) \odot f'(\mathbf{Z})$. Tu les démontreras dans ∂ 18.7.

## 18.13 · Les losses calculées sur les logits

Les losses de `mylearn.nn.backward` rendent leur valeur **et** leur gradient, moyennés sur le batch comme le `reduction="mean"` de PyTorch, et en nats.

- **Erreur quadratique moyenne** (régression) : $L = \frac{1}{m}\sum (\hat{y} - y)^2$ sur les $m$ cases du tableau, de gradient $\frac{2}{m}(\hat{\mathbf{y}} - \mathbf{y})$ (`mse_loss`).
- **Cross-entropy binaire sur le logit** : avec $p = \sigma(z)$, $\ell = -[y \log p + (1 - y)\log(1 - p)]$. On ne calcule jamais $p$ puis son logarithme : pour $z = 40$, $1 - \sigma(z)$ s'arrondit à 0 et $\log 0 = -\infty$. On écrit directement $\ell = \max(z, 0) - y \cdot z + \log(1 + e^{-|z|})$, où l'exponentielle ne voit que des nombres négatifs, et le gradient est simplement $\partial \ell / \partial z = \sigma(z) - y$ (`binary_cross_entropy_with_logits`). Mini-exemple : pour $z = 3$ et $y = 1$, $\ell = \log(1 + e^{-3}) \approx 0{,}049$ et le gradient vaut $\sigma(3) - 1 \approx -0{,}047$.
- **Cross-entropy softmax** ($K$ classes) : $\ell = -\sum_k y_k \log p_k$ avec $\mathbf{p} = \mathrm{softmax}(\mathbf{z})$ et $\mathbf{y}$ en one-hot (ou des probabilités cibles). Avec `log_softmax` du ch. 17, $\log p_k = z_k - \mathrm{logsumexp}(\mathbf{z})$ ne déborde jamais, et le gradient vaut $\mathbf{p} - \mathbf{y}$ ; pour un batch, $(\mathbf{P} - \mathbf{Y})/n$ (`softmax_cross_entropy`). Mini-exemple : pour les logits $(2 ;\ 0 ;\ -1)$ et la classe d'indice 0, $\mathbf{p} \approx (0{,}844 ;\ 0{,}114 ;\ 0{,}042)$, $\ell \approx 0{,}170$ et le gradient vaut environ $(-0{,}156 ;\ 0{,}114 ;\ 0{,}042)$ : la bonne classe est poussée vers le haut, les autres vers le bas, d'autant plus qu'elles sont probables.

Pourquoi ce gradient si simple compte-t-il autant ? Comparé à l'erreur quadratique sur une sortie sigmoïde, $(\sigma(z) - y) \cdot \sigma'(z)$, il **ne s'éteint pas** quand la sortie se trompe avec assurance (figure du §18.12.4). Tu le démontreras dans ∂ 18.8. Rappel du ch. 6 : `mylearn.info.cross_entropy` compte en **bits** par défaut ; ici, en nats.

## 18.14 · Vérifier un gradient

Une rétropropagation écrite à la main a toutes les chances de contenir une erreur au premier essai (un signe, une transposée, un $\frac{1}{n}$ oublié), et un gradient faux ne fait pas planter le programme : l'entraînement est juste plus lent, ou n'aboutit pas. On le vérifie donc par **différences finies centrées** (ch. 5), entrée par entrée. Pour chaque poids $w$ :

$$g_{\text{num}} = \frac{L(w + \varepsilon) - L(w - \varepsilon)}{2\varepsilon}, \qquad \text{erreur relative} = \frac{|g_a - g_{\text{num}}|}{\max(|g_a| + |g_{\text{num}}|,\ 10^{-12})} .$$

L'erreur **relative** juge pareil un petit et un grand gradient ; le plancher $10^{-12}$ évite de diviser par 0 quand les deux gradients sont nuls.

> ✋ **Arrête-toi — lire une erreur relative** — Ton gradient analytique vaut $5$ et le numérique $-5$. Que vaut l'erreur relative ? Et si l'analytique valait $10$ pour un numérique de $5$ (un facteur 2 en trop) ?
> Écris ta réponse avant de lire la suite.
>
> <details><summary>Réponse</summary>
>
> $|5 - (-5)| / (5 + 5) = 1$ : le maximum, une erreur de signe. Avec $10$ et $5$ : $|10 - 5| / (10 + 5) = \frac13$, bien loin des $10^{-7}$ d'un gradient juste.
>
> </details>

Ordres de grandeur, en `float64` avec $\varepsilon = 10^{-6}$ : sous $10^{-7}$, le gradient est juste ; au-dessus de $10^{-3}$, il y a presque sûrement un bug. Quatre précautions : calculer en `float64` (en `float32`, l'arrondi domine) ; remettre la valeur **exactement** (garder l'ancienne valeur et la remettre, jamais « $+\varepsilon$ puis $-\varepsilon$ ») ; éviter les **coudes** (une ReLU dont le $z$ est à moins de $\varepsilon$ de 0 donne une fausse alarme) ; sur un grand réseau, ne vérifier que quelques entrées tirées au hasard. Ton `gradient_check` (🔨 18.16) fait tout cela, et 🛠️ 18.25 en fera un test pytest. PyTorch a l'équivalent, `torch.autograd.gradcheck`, dont les tolérances par défaut sont « *designed for input of double precision* ».

## 18.15 · Un micro-autograd

Comment PyTorch obtient-il le gradient de n'importe quel calcul ? En enregistrant chaque opération dans un **graphe de calcul**, puis en le parcourant à l'envers. Le principe tient dans une petite classe, à la manière de *micrograd* d'A. Karpathy (environ 100 lignes, licence MIT) : un objet `Value` contient un nombre (`data`), son gradient (`grad`, à 0 au départ), ses **parents** (les `Value` dont il est issu) et une petite fonction `_backward` qui sait propager son gradient à ses parents.

> ✋ **Arrête-toi — un nœud qui sert deux fois** — Dans $f = a \times a$ avec $a = 3$, combien de contributions $a$ reçoit-il pendant la passe arrière, et que vaut $df/da$ ?
> Écris ta réponse avant de lire la suite.
>
> <details><summary>Réponse</summary>
>
> Deux, une par place dans le produit : $3 + 3 = 6$, c'est bien $2a$. D'où le `+=` : avec `=`, la seconde écraserait la première.
>
> </details>

![Le graphe de calcul de f = (a × b + c) × a pour a = 3, b = −1, c = 4 : les valeurs se remplissent de gauche à droite (d = −3, e = 1, f = 3), puis f, e et d, dans l'ordre topologique inverse, envoient leur gradient à leurs parents ; a reçoit +1 puis −3, soit −2](figures/anim_graphe_calcul.gif)

*Suis le nœud `a` : il reçoit deux contributions, l'une de `f`, l'autre de `d`, et son gradient est leur somme. Chaque image a sa ligne de code en bas. — [version fixe](figures/anim_graphe_calcul.png) · [pas à pas](figures/anim_graphe_calcul_pas.png) · à ton rythme dans le notebook (cellule 🎞️)*

- `c = a * b` crée une nouvelle `Value` de parents `a` et `b`, et lui attache une fonction qui fait `a.grad += b.data * c.grad` et `b.grad += a.data * c.grad` : la règle de la chaîne pour un produit.
- `L.backward()` range le graphe dans un **ordre topologique** (chaque nœud après ceux dont il dépend, comme au ch. 16), met `L.grad` à 1, puis appelle les `_backward` dans l'ordre **inverse**.
- Les gradients **s'accumulent** (`+=`) : un nœud qui sert deux fois reçoit la somme de ses contributions. C'est la règle de la chaîne à plusieurs chemins, et c'est aussi pourquoi il faut remettre les gradients à 0 avant chaque nouvelle passe (le `zero_grad()` de PyTorch).

> 🧮 **Rappel outil — surcharge d'opérateurs et fermetures** — En Python, `a * b` appelle `a.__mul__(b)` ; si `a` est un nombre et ne sait pas multiplier une `Value`, Python essaie `b.__rmul__(a)`. Définir `__add__`, `__radd__`, `__mul__`, `__rmul__`, `__neg__`, `__sub__`, `__truediv__`, `__pow__`… permet d'écrire `2 * x + 1` avec des `Value` (0A.48). Une **fermeture** (*closure*) est une fonction définie dans une autre, qui garde accès à ses variables : la fonction `_backward` créée dans `__mul__` « se souvient » de `self`, `other` et `out` après la fin de l'appel (0A.42). Exemple : `def multiplier(k): return lambda x: k * x`, puis `double = multiplier(2)` ; `double(5)` vaut 10.

Ton `Value` (🔨 18.26) sera lent (une `Value` par nombre, des boucles Python) ; sera-t-il exact ? 🔮 18.27 comparera ses gradients à ceux de ✏️ 18.4, de `mlp_backward` et des différences finies, et 🔨 18.28 assemblera des `Value` en un `MiniMLP` entraînable. PyTorch fait la même chose sur des **tenseurs** entiers, chaque nœud du graphe étant une opération matricielle avec sa propre formule de retour (celles de ∂ 18.7).

## Les pièges classiques ⚠️ (récapitulatif)

<details>
<summary>Le tableau des douze pièges (≈ 3 min)</summary>

| Piège | Exemple | Ce qu'il faut faire |
|---|---|---|
| Se tromper de signe | delta de sortie pris comme « cible − sortie », puis $w \leftarrow w - \eta a \delta$ : la loss monte | une seule convention, $\delta = \partial L / \partial z$ ($\hat{y} - y$ pour la loss quadratique), et l'on **soustrait** $\eta \cdot a \cdot \delta$ |
| Dériver par rapport à la sortie au lieu de $z$ | `sigmoid_derivative(a)` au lieu de `sigmoid_derivative(z)` | les dérivées du ch. 17 prennent $z$ : le cache garde $z$ pour cela |
| Oublier un chemin | delta d'un neurone caché calculé avec un seul des neurones qu'il alimente | sommer sur **tous** les neurones de la couche suivante |
| Une transposée en trop ou en moins | `dW = delta.T @ x`, de forme $(n_{out}, n_{in})$ | vérifier les formes : $d\mathbf{W} = \mathbf{X}^\top\boldsymbol{\Delta}$ a la forme de $\mathbf{W}$ |
| Somme ou moyenne ? | gradient sommé sur le batch, learning rate réglé pour une moyenne | décider une fois ; `mylearn` et PyTorch prennent la **moyenne**, le $\frac{1}{n}$ est dans $\boldsymbol{\Delta}$ |
| Moyenner les deltas | $\frac{1}{n}\sum a_i \cdot \frac{1}{n}\sum \delta_j$ au lieu de $\frac{1}{n}\sum a_i\delta_j$ | laisser $\mathbf A_{\text{prev}}^\top\boldsymbol{\Delta}$ faire la moyenne des produits |
| `log` d'une probabilité arrondie | `np.log(sigmoid(z))` pour $z = -800$ | calculer la loss sur les **logits** : forme stable, `log_softmax` |
| Une softmax en trop | softmax en sortie du réseau, puis `CrossEntropyLoss` | la loss attend les **logits** ; la softmax ne sert qu'à afficher des probabilités |
| Learning rate mal réglé | une loss qui oscille ou explose ; une loss qui baisse à peine | balayage logarithmique ; baisser d'abord fortement si rien ne marche |
| Gradients qui s'accumulent | `backward()` appelé à chaque pas sans remise à zéro | `zero_grad()` (ou `p.grad = 0`) avant chaque passe arrière |
| Vérification ratée | gradient numérique en `float32`, sur un coude de ReLU, ou poids remis à `w + ε − ε` | `float64`, points loin des coudes, remettre l'ancienne valeur exacte |
| Neurones saturés ou morts | apprentissage bloqué, beaucoup de dérivées nulles | regarder les pré-activations ; initialisation, learning rate, activation (ch. 16, 17, 20) |

</details>

## Liens avec les autres chapitres 🔗

- **0B** : la règle de la chaîne à plusieurs chemins (0B.29) et le produit matriciel, avec leurs animations.
- **Ch. 5** : descente de gradient, dérivée numérique et choix du pas $\varepsilon$ : la vérification d'un gradient, c'est `mylearn.calculus` appliqué aux poids d'un réseau ; les points selles des plateaux.
- **Ch. 6 et 13** : la cross-entropy (ici en nats) ; la log-loss de la régression logistique, dont le gradient $\sigma(z) - y$ est celui de la sortie d'un réseau binaire.
- **Ch. 16 et 17** : `mlp_forward` et son cache $(\mathbf a_{\text{prev}}, \mathbf{z})$, que `mlp_backward` consomme ; l'ordre topologique, que `Value.backward` parcourt à l'envers ; les dérivées en $z$ et `log_softmax`.
- **Ch. 19** : les optimiseurs remplacent la mise à jour $w \leftarrow w - \eta \cdot g$ ; la rétropropagation, elle, ne change pas.
- **Ch. 20 à 22** : les mêmes calculs en PyTorch, avec `loss.backward()` ; la rétropropagation à travers une convolution et à travers le temps ; **MP4** : ton mini-framework repose sur `dense_backward`, les losses et `gradient_check`.
- **Annexe [L'algèbre linéaire comme outil](../../annexes/algebre_lineaire_outil.md)** (§5.2) : le gradient traverse un produit de matrices transposées ; la plus grande valeur singulière dit s'il explose ou s'éteint.

## Guide de lecture et de travail

**Lecture.** Toute la fiche est lue par tous les parcours ; les sections marquées ⏩ sont celles qu'exercent les exercices du **parcours rapide**. Réponds à chaque ✋ avant de déplier sa réponse, regarde chaque animation avant la formule qui suit, et refais les mini-exemples sur papier.

**Travail.** Les exercices papier ✏️ 18.1 à 18.5 et 18.30 sont le cœur de 18a : fais-les avant d'écrire la moindre ligne de `backward.py`, et garde tes nombres de ✏️ 18.4, que le notebook réutilisera (🔮 18.27). Dans le notebook, écris et teste chaque fonction de `mylearn` avant de passer à la suivante : `mlp_backward` s'appuie sur `dense_backward`, l'entraînement de 18.19 sur `mlp_backward` et les losses. Parcours maths et code : la liste exacte est dans `docs/PARCOURS.md`.

## Pour aller plus loin

Nielsen pour les quatre équations, CS231n et micrograd pour les graphes de calcul, Baydin et coll. pour la différentiation automatique, Griewank pour son histoire : liens dans l'encadré replié.

<details>
<summary>📚 Pour aller plus loin — lectures (≈ 1 min)</summary>

- M. Nielsen, *Neural Networks and Deep Learning*, [chapitre 2 « How the backpropagation algorithm works »](http://neuralnetworksanddeeplearning.com/chap2.html) : les quatre équations de la rétropropagation, avec la même convention $\delta = \partial L / \partial z$ que la fiche (en anglais, gratuit).
- A. Karpathy, [notes du cours CS231n sur la rétropropagation](https://cs231n.github.io/optimization-2/) : la règle de la chaîne sur des graphes de calcul, avec des « portes » et leurs gradients ; et son dépôt [micrograd](https://github.com/karpathy/micrograd), le modèle de ta classe `Value`.
- A. G. Baydin, B. Pearlmutter, A. Radul, J. Siskind, [« Automatic Differentiation in Machine Learning: a Survey »](https://arxiv.org/abs/1502.05767), *JMLR* 18 (2018) : modes avant et inverse.
- A. Griewank, [« Who Invented the Reverse Mode of Differentiation? »](https://emis.univie.ac.at/journals/DMJDMV/vol-ismp/52_griewank-andreas-b.html), *Documenta Mathematica* (2012) : l'histoire du mode inverse, en dix pages.
- La documentation de [`torch.autograd`](https://docs.pytorch.org/docs/2.11/autograd.html) : ce que fera `loss.backward()` au ch. 20.

</details>

<details>
<summary>📚 Pour aller plus loin — l'histoire de la rétropropagation, en détail (≈ 1 min)</summary>

La rétropropagation a été découverte plusieurs fois, sous plusieurs noms. S. Linnainmaa l'écrit dans son mémoire de master de 1970 à Helsinki, pour estimer la propagation des erreurs d'arrondi d'un calcul : la différentiation automatique en mode inverse, sans lien avec les réseaux. A. Griewank (2012) signale qu'un chercheur en génie chimique, G. Ostrowski, l'a utilisée vers la même date (1971). P. Werbos en propose l'usage pour les réseaux de neurones dans sa thèse de 1974, mais ne le publie dans ce cadre qu'en 1982, quand les réseaux n'intéressaient plus grand monde (ch. 10). Ce sont les travaux de D. Rumelhart, G. Hinton et R. Williams en 1986, dans le recueil *Parallel Distributed Processing* et dans *Nature*, qui la rendent célèbre. N. Trefethen la compte parmi une trentaine de « grands algorithmes numériques ».

</details>

<details>
<summary>📖 Si tu lis Glassner — chapitre 18 (vol. 1, p. 703-804)</summary>

**Correspondance.** Les sections 18.4 à 18.12.10 de la fiche portent les numéros du livre ; la section « 18.1 à 18.3 » de la fiche résume en une page les §18.1, §18.1.1 (subtilité), §18.2 (le vocabulaire de l'erreur, p. 710-711), §18.2.1 (la méthode lente, figure 18.2), §18.2.2 (figure 18.3) et §18.3. Les sections 18.13 (losses sur les logits), 18.14 (vérifier un gradient) et 18.15 (micro-autograd), les encadrés 🧮 et le récapitulatif des pièges n'existent que dans la fiche. Le livre construit l'algorithme sans équations, sur le réseau minuscule (p. 726-731, figures 18.8 à 18.11), avec ses notations $A_o$ et $A_\delta$ ; la tranche de la cuvette est aux figures 18.14 à 18.19, le delta caché aux figures 18.28-18.29, la symétrie des deux passes aux figures 18.31 et 18.43, le réseau 2 → 2 → 4 → 3 → 2 aux figures 18.32 à 18.37, les trois learning rates sur les lunes aux figures 18.49 à 18.57 (p. 777-787, 🎨 18.21), la rétropropagation en un schéma à la figure 18.58. Il cite Karpathy pour « *Yes you should understand backprop* » et pour les 40 % de neurones morts (p. 794), Dauphin et coll. pour les points selles (p. 785), Trefethen (p. 800), et propose 0,01 comme learning rate de départ (p. 776). Ses 100 pages sont pour moitié des figures, et il répète beaucoup, exprès : l'idée est simple mais subtile (p. 708).

**Le livre, corrigé.** Les huit encadrés de la fiche d'origine, résumés ; le texte complet est dans `annexes/errata_livre.md#ch18`.

> ⚠️ **Le livre, corrigé — de quel delta parle-t-on ?** — Le livre définit le delta comme $\partial L / \partial a$ (la sortie), puis au §18.10 le multiplie par $f'(z)$ sans changer de nom : la fiche prend $\delta = \partial L / \partial z$ partout (📐 du §18.4.1).

> ⚠️ **Le livre, corrigé — le signe du delta de sortie** — p. 743 (légende de la figure 18.20), p. 744 et 760 : « le label moins la sortie », l'opposé de la pente ; sa figure 18.16 ne s'accorde pas avec cette règle, et avec sa mise à jour qui soustrait, la loss monterait (⚠️ du §18.6, ✏️ 18.2).

> ⚠️ **Le livre, corrigé — de combien baisse l'erreur ?** — p. 747-749 (figure 18.23) : retirer $A_o \times C_\delta$ ne fait pas baisser l'erreur « de 1 » ; la baisse vaut environ $\eta \cdot (a \cdot \delta)^2$ (§18.7, ∂ 18.6).

> ⚠️ **Le livre, corrigé — une activation qui amplifie ?** — p. 767-768 (figure 18.40) : le changement est multiplié par $f'(z)$, amplifié seulement si $f'(z) > 1$ ; la sigmoïde atténue toujours (⚠️ du §18.10).

> ⚠️ **Le livre, corrigé — la dérivée de ReLU en 0** — p. 773-774 (figure 18.45) : rien n'est lissé, une valeur conventionnelle est prise au coude (⚠️ du §18.10).

> ⚠️ **Le livre, corrigé — « un nombre entre 0 et 1 »** — p. 775 : la limite du learning rate dépend de la courbure (⚠️ du §18.11, ✏️ 18.3 g).

> ⚠️ **Le livre, corrigé — moyenner quels deltas ?** — p. 795 : le livre appelle aussi « delta » la correction d'un poids (p. 725, 744) ; moyenner les corrections est juste, moyenner les deltas des neurones ne l'est pas (⚠️ du §18.12.5, ∂ 18.7).

> ⚠️ **Le livre, corrigé — « à peu près le temps d'une passe avant »** — p. 797 : vrai pour les deltas seuls ; avec les gradients des poids, environ deux passes avant (⚠️ du §18.12.7).

**Ce que le livre fait autrement.** Il écrit la loss quadratique sur des sorties « vraisemblances » (p. 726, 743) et renvoie la régularisation à ses ch. 23 et 24 (le workbook : ch. 9 et 20) ; il ne parle ni des losses sur les logits, ni de la vérification du gradient, ni d'autograd ; il n'écrit pas la forme matricielle et conseille de ne l'adopter qu'une fois l'algorithme compris (p. 800-802), ce que fait le workbook.

**Coquilles et renvois.** Voir `annexes/errata_livre.md#ch18` (p. 753 : « $AC \times D_\delta$ » pour $AD \times D_\delta$ ; légende de la figure 18.46 : $\delta$ pour $\eta$).

</details>
