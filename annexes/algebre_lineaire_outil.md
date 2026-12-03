# L'algèbre linéaire comme outil

*Quatre images à garder en tête, puis ce qu'elles expliquent dans le workbook : la PCA, l'initialisation et l'explosion des gradients, la normalisation spectrale, LoRA et l'attention. Cette annexe ne remplace pas le cours : les calculs sont en 0B (§101.3 et §101.4) et dans les chapitres cités. Elle donne l'intuition qui manque souvent quand on ne voit d'une matrice qu'un tableau de nombres.*

**Mode d'emploi.** Lis-la d'un trait (≈ 25 min) après 0B, ou par morceaux quand un chapitre y renvoie. Chaque section commence par un ✋ : réponds avant de lire, la réponse est repliée. Tout ce qui suit se vérifie en trois lignes de NumPy : `A @ x`, `np.linalg.eig(A)`, `np.linalg.svd(A)`.

| Section | Ce que tu y gagnes | Sert au |
|---|---|---|
| [1. Une matrice est une transformation](#transformation) | lire les colonnes d'une matrice comme les images des axes | 0B, ch. 10, 16 |
| [2. Valeurs propres : les directions qui ne tournent pas](#propres) | prévoir ce que donne une matrice appliquée cent fois | ch. 12, 18, 22 |
| [3. SVD : rotation, étirement, rotation](#svd) | lire l'étirement maximal d'une couche | ch. 12, 27, B4 |
| [4. Rang et conditionnement](#rang) | savoir quand une matrice perd de l'information ou amplifie le bruit | ch. 9, 12, B4 |
| [5. À quoi ça sert dans ce workbook](#usages) | cinq usages, du ch. 12 aux LLM | ch. 12, 16 à 18, 27, B3, B4 |

![Un cercle de vecteurs unitaires se déforme progressivement en ellipse sous l'effet de la matrice A ; la grille suit, e₁ et e₂ deviennent les colonnes de A, et les demi-axes de l'ellipse finale valent 1,91 et 0,74](figures/anim_cercle_deforme.gif)

*Regarde la grille et le cercle bouger ensemble : toute la transformation est décidée par deux flèches, les images de e₁ et e₂ ; à la fin, le cercle est une ellipse dont les demi-axes (traits noirs) sont les valeurs singulières. — [version fixe](figures/anim_cercle_deforme.png) · [pas à pas](figures/anim_cercle_deforme_pas.png)*

<a id="transformation"></a>

## 1. Une matrice est une transformation

> ✋ **Arrête-toi — un quart de tour** — Sans calcul, regarde la matrice
>
> $$\begin{pmatrix} 0 & -1 \cr 1 & 0 \end{pmatrix}.$$
>
> Où envoie-t-elle $\mathbf e_1 = (1, 0)$ et $\mathbf e_2 = (0, 1)$, et que fait-elle au plan ?
> Écris ta réponse avant de lire la suite.
>
> <details><summary>Réponse</summary>
>
> $\mathbf e_1 \mapsto (0, 1)$ (la première colonne) et $\mathbf e_2 \mapsto (-1, 0)$ (la deuxième) : c'est une rotation d'un quart de tour dans le sens direct. Les longueurs et les aires ne changent pas (le déterminant vaut 1).
>
> </details>

En 0B, tu as appris à calculer $\mathbf{A}\mathbf{x}$ ligne par ligne : chaque coordonnée de la sortie est un produit scalaire. Il y a une autre lecture, plus utile pour comprendre, **colonne par colonne** :

$$\mathbf{A}\mathbf{x} = x_1 \cdot \mathbf A_{:,1} + x_2 \cdot \mathbf A_{:,2} + \dots + x_p \cdot \mathbf A_{:,p}.$$

La sortie est un mélange des colonnes de $\mathbf{A}$, dosé par les coordonnées de $\mathbf{x}$. En particulier, $\mathbf{A}\mathbf e_1$ est la première colonne : **les colonnes d'une matrice sont les images des axes**. Une fois que tu sais où vont les axes, tu sais où va tout le plan, parce que la transformation est **linéaire** : elle respecte les sommes et les multiplications par un nombre. La grille reste une grille (des droites parallèles et régulièrement espacées), l'origine ne bouge pas.

![À gauche, la grille, e₁, e₂ et le carré unité ; à droite, après A, la grille penchée, A e₁ = (1,5 ; 0,3), A e₂ = (0,8 ; 1,1) et le carré devenu un parallélogramme d'aire 1,41](figures/alg_transformation.png)

*À regarder : les deux flèches de droite sont exactement les deux colonnes de A ; le carré turquoise devient le parallélogramme qu'elles dessinent.*

Trois conséquences, que tu réutiliseras sans cesse.

- **Le produit de deux matrices, c'est enchaîner deux transformations.** $\mathbf{B}\mathbf{A}\mathbf{x}$ applique d'abord $\mathbf{A}$, puis $\mathbf{B}$. L'ordre compte : tourner puis étirer ne donne pas la même chose qu'étirer puis tourner. C'est pour cela que $\mathbf{A}\mathbf{B} \ne \mathbf{B}\mathbf{A}$ en général, et c'est exactement ce que fait un réseau de neurones sans activation : une suite de transformations linéaires, qui se résume en une seule matrice (ch. 17, la raison d'être des activations).
- **Le déterminant mesure le changement d'aire** (de volume en dimension 3 et plus). Sur la figure, $\det \mathbf{A} = 1{,}5 \times 1{,}1 - 0{,}8 \times 0{,}3 = 1{,}41$ : toute surface est multipliée par 1,41. Un déterminant nul veut dire que le plan est écrasé sur une droite ou un point : on ne peut plus revenir en arrière, la matrice n'a pas d'inverse.
- **Une couche dense est une transformation suivie d'une translation.** $\mathbf{z} = \mathbf{W}\mathbf{x} + \mathbf{b}$ : $\mathbf{W}$ tourne, étire, écrase ; $\mathbf{b}$ décale ; l'activation plie ensuite l'espace. La classification consiste à déformer l'espace jusqu'à ce que les classes se séparent par une droite (ch. 10 et 16).

> ⚠️ **Piège classique — lire une matrice à l'envers** — Avec la convention de PyTorch, une couche `nn.Linear(p, q)` stocke $\mathbf{W}$ de forme $(q, p)$ et calcule $\mathbf{x}\mathbf{W}^\top$ sur un batch rangé en lignes. Les « colonnes images des axes » deviennent alors les **lignes** de `weight`. Vérifie toujours les formes avant d'interpréter.

<a id="propres"></a>

## 2. Valeurs propres : les directions qui ne tournent pas

> ✋ **Arrête-toi — dix fois la même matrice** — On applique dix fois au vecteur $(1, 1)$ la matrice diagonale
>
> $$\begin{pmatrix} 3 & 0 \cr 0 & 0{,}5 \end{pmatrix}.$$
>
> Que devient-il, à peu près ?
> Écris ta réponse avant de lire la suite.
>
> <details><summary>Réponse</summary>
>
> $(3^{10}, 0{,}5^{10}) \approx (59\ 049 ; 0{,}001)$ : la première coordonnée explose, la seconde s'éteint. Le vecteur pointe presque exactement le long de $\mathbf e_1$, la direction de la plus grande valeur propre.
>
> </details>

La plupart des vecteurs changent de direction quand on leur applique une matrice. Certains, non : ils restent sur leur droite et sont seulement étirés, rétrécis ou retournés. Ce sont les **vecteurs propres** (*eigenvectors*), et le facteur d'étirement est la **valeur propre** (*eigenvalue*) :

$$\mathbf{A}\mathbf{v} = \lambda \cdot \mathbf{v}.$$

![À gauche, douze points du cercle unité et leurs images par une matrice symétrique : les points gris tournent, ceux des deux droites propres sont étirés par 1,80 ou rétrécis par 0,50 ; à droite, la même matrice appliquée dix fois à un vecteur : sa direction se cale sur celle de la plus grande valeur propre](figures/alg_valeurs_propres.png)

*À regarder : à gauche, les flèches grises changent de direction, la bleue et l'orange restent sur leur droite ; à droite, dès le deuxième ou troisième pas, le vecteur a presque oublié d'où il partait.*

**Pourquoi c'est si utile : appliquer une matrice plusieurs fois.** Décompose un vecteur sur les vecteurs propres, $\mathbf{x} = c_1\mathbf v_1 + c_2\mathbf v_2$. Alors $\mathbf{A}^k\mathbf{x} = c_1\lambda_1^k\mathbf v_1 + c_2\lambda_2^k\mathbf v_2$ : chaque composante est multipliée par sa valeur propre à la puissance $k$. La plus grande $|\lambda|$ finit toujours par gagner. Trois régimes :

- $|\lambda_1| > 1$ : la norme **explose**, comme $\lambda_1^k$ ;
- $|\lambda_1| < 1$ : tout **s'éteint** vers zéro ;
- $|\lambda_1| = 1$ : la norme reste stable, la seule situation où l'on peut répéter longtemps.

C'est le mécanisme du gradient qui s'évanouit ou explose dans un réseau récurrent (ch. 22), où la même matrice est appliquée à chaque pas de temps. C'est aussi un algorithme : appliquer une matrice encore et encore, en renormalisant, trouve son vecteur propre dominant. Cette **méthode de la puissance** (*power iteration*) sert à la normalisation spectrale (section 5) et au PageRank de Google.

**Le cas des matrices symétriques**, celui des matrices de covariance, est le plus agréable : leurs valeurs propres sont réelles, leurs vecteurs propres orthogonaux. La matrice se lit alors comme « étirer le long de ces axes perpendiculaires ». Le déterminant est le produit des valeurs propres : $1{,}80 \times 0{,}50 = 0{,}90$ sur la figure.

> ⚠️ **Piège classique — une matrice non symétrique** — Ses vecteurs propres ne sont pas orthogonaux, ses valeurs propres peuvent être complexes (une rotation pure n'a aucune direction réelle qui ne tourne pas), et des valeurs propres toutes inférieures à 1 en module n'empêchent pas la norme de **grandir** pendant quelques pas avant de décroître. Pour mesurer ce qu'une matrice quelconque fait aux longueurs, il faut la SVD.

<a id="svd"></a>

## 3. SVD : rotation, étirement, rotation

> ✋ **Arrête-toi — l'étirement d'une couche** — Les valeurs singulières d'une matrice $2 \times 2$ valent 4 et 0,5. Un vecteur de norme 1 entre : quelle est la plus grande norme possible à la sortie ? La plus petite ? Par combien les aires sont-elles multipliées ?
> Écris ta réponse avant de lire la suite.
>
> <details><summary>Réponse</summary>
>
> Au plus 4, au moins 0,5 : le cercle devient une ellipse de demi-axes 4 et 0,5. Les aires sont multipliées par $4 \times 0{,}5 = 2$ (la valeur absolue du déterminant).
>
> </details>

Toute matrice, carrée ou non, symétrique ou non, se décompose en trois gestes simples. C'est la **décomposition en valeurs singulières** (SVD) :

$$\mathbf{A} = \mathbf{U}\boldsymbol{\Sigma}\mathbf{V}^\top.$$

- $\mathbf{V}^\top$ **tourne** (ou retourne) : ses lignes $\mathbf v_1, \mathbf v_2, \dots$ sont des directions orthogonales de l'entrée ;
- $\boldsymbol{\Sigma}$ **étire** le long des axes, par les **valeurs singulières** $\sigma_1 \ge \sigma_2 \ge \dots \ge 0$ ;
- $\mathbf{U}$ **tourne** à nouveau, vers les directions $\mathbf u_1, \mathbf u_2, \dots$ de la sortie.

![Quatre panneaux : le cercle unité avec v₁ et v₂ ; après Vᵀ, une rotation qui amène v₁ et v₂ sur les axes ; après Σ, une ellipse alignée sur les axes de demi-axes 1,91 et 0,74 ; après U, l'ellipse tournée, qui est l'image du cercle par A](figures/alg_svd.png)

*À regarder : seul le troisième panneau change les longueurs ; les deux autres ne font que tourner. La flèche bleue,* $\mathbf v_1$*, finit sur le grand axe : c'est la direction de l'entrée que* $\mathbf{A}$ *étire le plus.*

Ce que la SVD te donne, en une ligne chacun :

- **L'étirement maximal** : $\lVert \mathbf{A}\mathbf{x} \rVert \le \sigma_1 \lVert \mathbf{x} \rVert$, avec égalité pour $\mathbf{x} = \mathbf v_1$. On appelle $\sigma_1$ la **norme spectrale** de $\mathbf{A}$ : le pire cas de ce que la matrice fait à une longueur.
- **L'étirement minimal** : $\sigma_{\min}$, atteint en $\mathbf v_{\min}$. S'il vaut 0, une direction est écrasée.
- **Le lien avec les valeurs propres** : les $\sigma_i^2$ sont les valeurs propres de $\mathbf{A}^\top\mathbf{A}$, et les $\mathbf v_i$ ses vecteurs propres. Pour une matrice symétrique à valeurs propres positives, valeurs singulières et valeurs propres coïncident.
- **Le déterminant** : $|\det \mathbf{A}| = \sigma_1 \sigma_2 \cdots$, le produit des étirements.

En NumPy : `U, s, Vt = np.linalg.svd(A)` rend les valeurs singulières déjà triées, et `np.linalg.norm(A, 2)` donne directement $\sigma_1$.

<a id="rang"></a>

## 4. Rang et conditionnement

> ✋ **Arrête-toi — une matrice qui tient sur deux lignes** — Une matrice $1\ 000 \times 1\ 000$ s'écrit $\mathbf{u}\mathbf{v}^\top$, un vecteur colonne fois un vecteur ligne. Quel est son rang, et combien de nombres suffisent pour la stocker ?
> Écris ta réponse avant de lire la suite.
>
> <details><summary>Réponse</summary>
>
> Rang 1 (toutes ses colonnes sont des multiples de $\mathbf{u}$) ; 2 000 nombres ($\mathbf{u}$ et $\mathbf{v}$) au lieu d'un million.
>
> </details>

**Le rang** est le nombre de valeurs singulières non nulles : la dimension de ce qui sort de la matrice. Une matrice de rang 1 écrase tout le plan sur une droite ; ce qui a été écrasé ne revient pas, aucune inverse ne le retrouvera. En pratique, les valeurs singulières sont rarement exactement nulles, mais elles décroissent souvent vite : la matrice est **presque** de rang faible.

**L'approximation de rang faible** (théorème d'Eckart et Young) : garder les $k$ premiers termes de la SVD, $\mathbf A_k = \sum_{i \le k} \sigma_i \mathbf u_i \mathbf v_i^\top$, donne la meilleure matrice de rang $k$ au sens des moindres carrés. Une matrice $m \times n$ de rang $k$ se stocke avec $k(m + n)$ nombres au lieu de $mn$. C'est l'idée commune à la PCA, à la SVD tronquée des embeddings de mots (B2) et à LoRA (section 5).

**Le conditionnement** est le rapport $\kappa = \sigma_{\max} / \sigma_{\min}$. Il dit à quel point la matrice traite différemment les directions. Un $\kappa$ proche de 1 : toutes les directions sont étirées pareil, une quasi-rotation. Un grand $\kappa$ : la matrice fait du cercle une aiguille, et l'inverser amplifie le bruit. Si tu résous $\mathbf{A}\mathbf{x} = \mathbf{b}$ avec un $\mathbf{b}$ bruité, l'erreur relative sur $\mathbf{x}$ peut atteindre $\kappa$ fois celle de $\mathbf{b}$.

![Trois panneaux : une matrice de rang 1 qui écrase le cercle sur un segment ; une matrice mal conditionnée (κ = 99) qui en fait une aiguille ; deux cents solutions de A x = b pour b bruité de 1 %, étalées le long d'une droite bien au-delà de 1 %](figures/alg_rang_conditionnement.png)

*À regarder : le troisième panneau. Les points orange sont des solutions « exactes » d'un système à peine bruité : elles s'étalent dans la direction que la matrice écrasait.*

Tu as déjà croisé ces deux idées : une régression linéaire sur des features presque colinéaires (des puissances de grand degré au ch. 9) est mal conditionnée, d'où des coefficients énormes et instables ; la régularisation ridge ajoute $\lambda$ à chaque $\sigma_i^2$, ce qui borne le conditionnement. Et une loss dont la vallée est étroite (Rosenbrock, ch. 19) est mal conditionnée au sens de sa courbure : le learning rate doit s'adapter à la direction la plus raide.

<a id="usages"></a>

## 5. À quoi ça sert dans ce workbook

### 5.1 · La PCA (ch. 12)

> ✋ **Arrête-toi — la part de la première composante** — Un nuage de points en 2D a pour matrice de covariance
>
> $$\begin{pmatrix} 4 & 0 \cr 0 & 1 \end{pmatrix}.$$
>
> Quelle part de la variance la première composante principale garde-t-elle ?
> Écris ta réponse avant de lire la suite.
>
> <details><summary>Réponse</summary>
>
> Les valeurs propres sont 4 et 1 ; la première composante (l'axe horizontal) garde $4 / (4 + 1) = 80$ % de la variance.
>
> </details>

La PCA cherche les directions où les données centrées varient le plus. Ce sont les vecteurs propres de la matrice de covariance $\boldsymbol{\Sigma}$, symétrique : section 2. Et ce sont aussi les lignes de $\mathbf{V}^\top$ dans la SVD des données centrées $\mathbf X_c$ : section 3, avec $\lambda_j = s_j^2 / (n - 1)$. Garder $k$ composantes, c'est l'approximation de rang $k$ de la section 4. Le ch. 12 (§12.7) le démontre et `mylearn` le code ; retiens l'image : le nuage est une ellipse, la PCA trouve ses axes et garde les plus longs.

### 5.2 · L'initialisation et l'explosion des gradients (ch. 16 à 18)

> ✋ **Arrête-toi — un facteur par couche** — Chaque couche multiplie la norme du signal par 1,1. Que devient-elle après 50 couches ? Et avec 0,9 ?
> Écris ta réponse avant de lire la suite.
>
> <details><summary>Réponse</summary>
>
> $1{,}1^{50} \approx 117$ et $0{,}9^{50} \approx 0{,}005$ : un écart de 10 % par couche devient un facteur cent, dans un sens ou dans l'autre.
>
> </details>

Sans activation, un réseau profond calcule $\mathbf W_L \cdots \mathbf W_2 \mathbf W_1 \mathbf{x}$, un produit de matrices. La section 3 donne la borne : $\lVert \mathbf W_L \cdots \mathbf W_1 \mathbf{x} \rVert \le \sigma_1(\mathbf W_L) \cdots \sigma_1(\mathbf W_1) \lVert \mathbf{x} \rVert$, un produit de $L$ facteurs. La passe arrière fait la même chose dans l'autre sens : le gradient traverse les matrices transposées $\mathbf W_\ell^\top$ (ch. 18), multipliées par les dérivées des activations (ch. 17). Un facteur un peu supérieur à 1 par couche fait exploser le gradient, un facteur un peu inférieur l'éteint, comme les puissances de valeurs propres de la section 2.

![La norme d'un vecteur à travers 30 couches linéaires aléatoires de 64 neurones, en échelle log : avec des poids × 0,8 elle tombe vers 10⁻³, avec l'échelle de Xavier elle reste près de 1, avec des poids × 1,25 elle monte vers 500](figures/alg_produit_couches.png)

*À regarder : trois droites, en échelle logarithmique. Le facteur par couche, élevé à la puissance 30, décide de tout.*

Pour une matrice aléatoire, la norme spectrale $\sigma_1$ est le **pire cas** ; ce qui compte en moyenne est le facteur typique $\sqrt{n_{in}\ \mathrm{Var}(w)}$, que les initialisations de LeCun, Glorot et He (ch. 16) fixent à 1, en tenant compte de l'activation. On peut aussi initialiser avec des matrices **orthogonales**, dont toutes les valeurs singulières valent exactement 1. Pendant l'entraînement, le clipping du gradient (ch. 22) et la normalisation (ch. 20) gardent les facteurs sous contrôle.

### 5.3 · La normalisation spectrale (ch. 27)

> ✋ **Arrête-toi — diviser par σ₁** — Une matrice a pour norme spectrale 5. Que vaut la norme spectrale de la même matrice divisée par 5 ? De combien, au plus, éloigne-t-elle deux entrées ?
> Écris ta réponse avant de lire la suite.
>
> <details><summary>Réponse</summary>
>
> 1 : toutes les valeurs singulières sont divisées par 5. La couche n'éloigne jamais deux entrées : $\lVert \mathbf{W}(\mathbf{x} - \mathbf{y}) \rVert \le \lVert \mathbf{x} - \mathbf{y} \rVert$.
>
> </details>

Le discriminateur d'un GAN doit rester « doux » : si sa sortie change brutalement pour une petite variation de l'image, le générateur reçoit des gradients inutilisables. La **normalisation spectrale** (T. Miyato et coll., 2018, [arXiv:1802.05957](https://arxiv.org/abs/1802.05957)) divise chaque matrice de poids par sa norme spectrale, $\mathbf{W} / \sigma_1(\mathbf{W})$. Chaque couche n'étire alors plus rien ; avec des activations qui n'étirent pas non plus (ReLU, leaky ReLU), tout le réseau a une pente bornée par 1. Calculer une SVD complète à chaque pas serait trop cher : on estime $\sigma_1$ par **une** itération de la méthode de la puissance (section 2) par pas d'entraînement, en gardant le vecteur d'un pas à l'autre. En PyTorch : `torch.nn.utils.parametrizations.spectral_norm(couche)`.

### 5.4 · LoRA, une mise à jour de rang faible (B4)

> ✋ **Arrête-toi — le prix d'un rang 8** — Une matrice de poids est de forme $4\ 096 \times 4\ 096$. LoRA apprend sa mise à jour sous la forme $\mathbf{B}\mathbf{A}$, avec $\mathbf{B}$ de forme $4\ 096 \times 8$ et $\mathbf{A}$ de forme $8 \times 4\ 096$. Combien de paramètres, contre combien pour une mise à jour complète ?
> Écris ta réponse avant de lire la suite.
>
> <details><summary>Réponse</summary>
>
> $8 \times (4\ 096 + 4\ 096) = 65\ 536$, contre $4\ 096^2 \approx 16{,}8$ millions : 256 fois moins (0,4 %).
>
> </details>

Le fine-tuning complet d'un LLM met à jour toutes ses matrices : des milliards de nombres, et autant d'états d'optimiseur. **LoRA** (E. Hu et coll., 2021, [arXiv:2106.09685](https://arxiv.org/abs/2106.09685)) gèle $\mathbf{W}$ et apprend une correction de **rang $r$** : $\mathbf{W} + \frac{\alpha}{r}\mathbf{B}\mathbf{A}$. C'est la section 4 appliquée à une mise à jour plutôt qu'à des données : on parie que ce qu'il faut changer pour une nouvelle tâche tient dans quelques directions. $\mathbf{B}$ est nulle au départ, donc le modèle commence exactement là où il était ; après l'entraînement, on peut fusionner $\mathbf{B}\mathbf{A}$ dans $\mathbf{W}$, sans coût à l'inférence. B4 (§204.8) en donne la pratique.

### 5.5 · L'attention, un produit de matrices (B3)

> ✋ **Arrête-toi — la forme des scores** — Les requêtes $\mathbf{Q}$ et les clés $\mathbf{K}$ d'une tête ont la forme $(n, d_k)$, avec $n = 1\ 000$ tokens et $d_k = 64$. Quelle est la forme de $\mathbf{Q}\mathbf{K}^\top$, et quel est son rang au plus ?
> Écris ta réponse avant de lire la suite.
>
> <details><summary>Réponse</summary>
>
> $(1\ 000, 1\ 000)$, un score par paire de tokens ; son rang est au plus $64$ : c'est le produit d'une matrice à 64 colonnes par une matrice à 64 lignes.
>
> </details>

Une tête d'attention (B3, §203.2) n'est qu'une suite de produits de matrices, avec une softmax au milieu :

$$\operatorname{Attention}(\mathbf{Q}, \mathbf{K}, \mathbf{V}) = \operatorname{softmax}\Big(\frac{\mathbf{Q}\mathbf{K}^\top}{\sqrt{d_k}}\Big)\mathbf{V}, \qquad \mathbf{Q} = \mathbf{X}\mathbf W_Q,\ \mathbf{K} = \mathbf{X}\mathbf W_K,\ \mathbf{V} = \mathbf{X}\mathbf W_V.$$

Les quatre images s'y lisent. **Transformation** : $\mathbf W_Q$ et $\mathbf W_K$ projettent chaque token dans un petit espace de dimension $d_k$ où « se ressembler » veut dire « avoir un grand produit scalaire ». **Rang** : la matrice des scores $\mathbf{X}\mathbf W_Q\mathbf W_K^\top\mathbf{X}^\top$ est de rang au plus $d_k$, ce qui limite ce qu'une seule tête peut exprimer et justifie d'en mettre plusieurs. **Produit** : la sortie est une moyenne pondérée des lignes de $\mathbf{V}$, une matrice de poids fois une matrice de valeurs. **Coût** : $\mathbf{Q}\mathbf{K}^\top$ demande $n^2 d_k$ multiplications, d'où le coût quadratique en la longueur du contexte (B3, §203.10). Les matrices $\mathbf W_Q$, $\mathbf W_K$, $\mathbf W_V$, $\mathbf W_O$ sont aussi celles que LoRA cible le plus souvent.

## Pour aller plus loin

- G. Sanderson (3Blue1Brown), [*Essence of linear algebra*](https://www.3blue1brown.com/topics/linear-algebra) : seize vidéos courtes, l'intuition géométrique de cette annexe en images animées.
- G. Strang, [*Linear Algebra and Learning from Data*](https://math.mit.edu/~gs/learningfromdata/) (Wellesley-Cambridge Press, 2019) et le cours MIT 18.065 : la SVD et le rang faible au service de l'apprentissage.
- M. P. Deisenroth, A. A. Faisal et C. S. Ong, [*Mathematics for Machine Learning*](https://mml-book.github.io/) (Cambridge University Press, 2020, PDF gratuit), chapitres 2 à 4.
