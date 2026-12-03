# 17 · Fonctions d'activation — solutions

> Lis une solution **après** avoir vraiment essayé (règle des 15 minutes, puis les indices de `04_indices.md`). Pour chaque exercice : la réponse, la démarche (le *pourquoi*), les erreurs fréquentes et une variante pour aller plus loin. Les réponses courtes des quiz, des rappels, des exercices ✏️ 17.1, 17.2, 17.5 et 17.6, des vérifications de ∂ 17.4 et de l'estimation 🧮 17.8 se vérifient aussi dans la partie 0 du notebook ; les exercices du notebook sont résolus et exécutés dans `05_solutions.ipynb`.

**Sommaire** : [🧠 Quiz](#quiz) · [🔁 Rappels](#rappels) · [✏️ ∂ 🧮 Papier-crayon](#papier) · [🗣️ 📄 Réflexion](#reflexion) · [💼 Entretien](#entretien) · [Notebook](#notebook)

<a id="quiz"></a>

## 🧠 Quiz

### 17.Q1 — À quoi sert la fonction d'activation ?
a) **10** : sans activation, le MLP 4-8-8-2 est une application affine de $\mathbb{R}^4$ dans $\mathbb{R}^2$, soit une couche de $4 \times 2 = 8$ poids et 2 biais (contre 130 paramètres pour le réseau de départ). b) **Faux** : $f(z) = 3z + 1$ est affine ; composée avec la couche suivante, elle reste affine, et le réseau s'effondre quand même. c) **C** : multiplier les entrées par les poids, additionner (biais compris), puis appliquer l'activation. d) **Faux** : les trois couches cachées sans non-linéarité entre elles se réduisent déjà à une seule ; une non-linéarité en sortie ne fait que plier le résultat de cette couche unique.
**À retenir** : il faut une non-linéarité **après chaque couche cachée** ; la sortie, elle, peut rester linéaire.

### 17.Q2 — Un nombre en entrée, un nombre en sortie : la forme d'une activation
a) **"(32, 10)"** : une activation élément par élément garde la forme. b) **Vrai** : une activation par couche, la même pour tous ses neurones. c) **A** : fonction de transfert (*transfer function*). d) **Faux** : chaque case ne dépend que de la case correspondante ; c'est la softmax qui regarde toute la ligne.
**À retenir** : `f(Z)` a la forme de `Z` ; une activation est une fonction de $\mathbb{R}$ dans $\mathbb{R}$, appliquée case par case.

### 17.Q3 — Linéaire ou non linéaire ? Classer six courbes
**"LLNNNL"** : $-2z$ et $z/3 + 4$ sont des droites (la seconde est « affine » pour un mathématicien, « linéaire » au sens de la fiche) ; l'escalier a des sauts, $|z|$ et ReLU un coude ; la sixième fonction est écrite en deux morceaux, mais les deux suivent la même formule $0{,}5z$ : c'est une seule droite.
**À retenir** : on juge la **courbe**, pas l'écriture ; une droite qui ne passe pas par l'origine fait s'effondrer le réseau comme une autre.

### 17.Q4 — Pourquoi une activation doit-elle donner une seule valeur par entrée ?
a) **Faux** : la verticale $z = 0$ coupe le cercle en deux points ; le neurone ne saurait quelle valeur envoyer. b) **Vrai** : l'escalier a une seule valeur en chaque point, même s'il saute. c) **AD** : la parabole $a = z^2$ et la marche passent le test de la verticale ; la parabole couchée, le cercle et la droite verticale non.
**À retenir** : une activation doit être une fonction (une valeur par entrée) ; elle n'a pas besoin d'être continue.

### 17.Q5 — Marche unité, Heaviside, signe : les distinguer
a) **0** : à gauche du seuil 0. b) **1** : au seuil, ta librairie prend la valeur de droite. c) **0** : `np.sign` suit la variante des mathématiciens, $\mathrm{sign}(0) = 0$. d) **1** : `step(z, low=-1)` suit la convention de la marche unité, et rend `high` dès que $z \ge 0$ ; ce n'est pas la variante de `np.sign`. e) **Vrai** : une marche est plate de chaque côté du seuil, et n'a pas de dérivée au seuil.
**À retenir** : Heaviside = marche unité de seuil 0 ; la fonction signe a deux variantes en 0, et il faut savoir laquelle on utilise.

### 17.Q6 — ReLU, leaky, paramétrique, décalée : qui fait quoi ?
a) **−0,3** : $0{,}1 \times (-3)$. b) **A** : la pente des entrées négatives est un paramètre appris par rétropropagation (He et coll., 2015). c) **−2** : $\max(-3, -2)$. d) **Faux** : une pente 1 des deux côtés donne l'identité, qui s'effondre dans la couche suivante. e) **0** : PyTorch prend $\mathrm{ReLU}'(0) = 0$.
**À retenir** : leaky = pente fixe, PReLU = pente apprise, décalée = coude déplacé ; jamais une pente 1.

### 17.Q7 — Maxout et ReLU bruitée (facultatif)
a) **1** : en $z = -3$, les trois droites valent $-1{,}5$, $-7$ et $1$. b) **3** : en $z = 2$, elles valent $1$, $3$ et $-4$. c) **2** : $\max(0, z)$, le maximum de la droite nulle et de l'identité. d) **Faux** : le bruit est tiré à chaque passe.
**À retenir** : un maxout garde, en chaque point, la plus haute de ses droites ; deux droites suffisent pour ReLU ou $|z|$.

### 17.Q8 — Saturation : quelles fonctions, et de quel côté ?
a) **"22G0G0"** : la sigmoïde et tanh deviennent plates des deux côtés ; ReLU a une pente nulle pour $z < 0$ ; la leaky ReLU garde sa pente $\alpha$ ; l'ELU a une pente $\alpha e^{z}$ qui tend vers 0 à gauche ; l'identité a une pente 1 partout. b) **0,0025** : $\sigma(6) \approx 0{,}99753$, et $\sigma(6)(1 - \sigma(6)) \approx 0{,}00247$. c) **0,0099** : $\tanh(3) \approx 0{,}99505$, et $1 - 0{,}99505^2 \approx 0{,}00987$. d) **0,25** : en $z = 0$.
**À retenir** : loin de 0, la sigmoïde et tanh ont une pente presque nulle ; tanh sature plus tôt, mais sa pente maximale est 4 fois plus grande.

### 17.Q9 — Swish, SiLU, GELU : des ReLU lissées
a) **−0,1888** : $-0{,}5 \times \sigma(-0{,}5) = -0{,}5 \times 0{,}3775$. b) **Faux** : SiLU descend sous 0 pour $z$ négatif (jusqu'à environ $-0{,}28$), puis remonte vers 0. c) **0,8413** : $1 \times \Phi(1)$. d) **A** : pour $\beta$ très grand, $\sigma(\beta z)$ devient une marche, et $z \cdot \sigma(\beta z)$ tend vers $\max(0, z)$. e) **D** : $\sigma(0) = 1/2$, et $\mathrm{swish}_ 0(z) = z/2$, une droite.
**À retenir** : swish$_\beta$ interpole entre $z/2$ ($\beta = 0$) et ReLU ($\beta \to \infty$) ; SiLU est le cas $\beta = 1$, GELU remplace $\sigma$ par $\Phi$.

### 17.Q10 — Reconnaître six courbes de la galerie
**"BEFDAC"** : courbe 1, une courbe en S de $-1$ à 1 : tanh (B) ; courbe 2, qui descend sous 0 puis remonte vers 0 : SiLU (E) ; courbe 3, un coude net et une pente faible à gauche : la leaky ReLU de pente 0,2 (F) ; courbe 4, qui tend vers $-1$ sans coude : ELU (D) ; courbe 5, une courbe en S de 0 à 1 : la sigmoïde (A) ; courbe 6, toujours positive : softplus (C).
**À retenir** : regarde d'abord ce que fait la courbe pour $z$ négatif : 0, $-1$, une pente, ou un creux.

### 17.Q11 — Softmax : somme à 1, ordre conservé, mais pas une activation
a) **Vrai** : l'exponentielle est croissante. b) **Vrai** : les deux vecteurs ont les mêmes écarts (un décalage de 10). c) **Faux** : doubler les scores double leurs écarts, et change les rapports $e^{z_i - z_j}$. d) **A** : chaque probabilité dépend de tous les scores, alors qu'une activation agit sur un nombre à la fois.
**À retenir** : la softmax ne voit que les **écarts** entre scores ; elle agit sur toute la couche de sortie à la fois.

### 17.Q12 — Vrai ou faux : des scores 0,6 / 0,3 / 0,1 se lisent comme des probabilités
a) **Faux** : des scores bruts ne se comparent pas comme des probabilités. b) **1,35** : $e^{0{,}6 - 0{,}3} = e^{0{,}3} \approx 1{,}350$. c) **0,426** : $e^{0{,}6} / (e^{0{,}6} + e^{0{,}3} + e^{0{,}1}) = 1{,}8221 / 4{,}2772$. d) **Faux** : les écarts sont multipliés par 10 ; la softmax de $6, 3, 1$ donne $(0{,}946 ;\ 0{,}047 ;\ 0{,}006)$, bien plus tranchée.
**À retenir** : après la softmax, « A est deux fois plus probable que B » se lit sur $e^{z_A - z_B}$, pas sur le rapport des scores.

<a id="rappels"></a>

## 🔁 Rappels

### 17.R1 — Ch. 16 : quelle initialisation va avec ReLU, et pourquoi ?
a) **0,04** : $2/50$. b) **0,2** : $\sqrt{0{,}04}$. c) **A** : ReLU met à zéro les valeurs négatives, soit environ la moitié pour une somme pondérée symétrique, et $\mathbb{E}[\mathrm{ReLU}(z)^2] = \mathrm{Var}(z)/2$ ; He double la variance pour compenser. d) **Vrai** : tanh ressemble à l'identité près de 0, et Glorot (ou LeCun) conserve la variance.
**À retenir** : l'initialisation se choisit **avec** l'activation : He pour la famille ReLU, Glorot pour tanh et la sigmoïde (🔬 17.23 le mesure).

### 17.R2 — Ch. 14 : d'où viennent les probabilités d'une forêt aléatoire ?
a) **A** : scikit-learn fait un vote **souple**, la moyenne des `predict_proba` des arbres. b) **0,50** : $(0{,}9 + 0{,}6 + 0)/3$. c) **Faux** : une moyenne de distributions qui somment chacune à 1 somme à 1 ; aucune softmax n'est nécessaire.
Dans ta copie : le vote majoritaire donne la classe 1 (deux arbres sur trois) ; la forêt, avec une probabilité moyenne de 0,5 pour chaque classe, est à égalité, et scikit-learn prend alors la **première** classe dans l'ordre (`argmax`), la classe 0. Vote dur et vote souple peuvent donc se contredire.
**À retenir** : une softmax transforme des scores quelconques en probabilités ; une moyenne de probabilités en est déjà une.

### 17.R3 — Ch. 10 : pourquoi un perceptron à seuil ne s'entraîne pas par gradient ?
a) **0** : $z = 0{,}3$ est sur un palier. b) **Faux** : la règle du perceptron corrige les poids d'après l'erreur commise (un exemple mal classé), sans dérivée. c) **ACE** : la sigmoïde, tanh et la leaky ReLU ont une pente non nulle sauf, au plus, en des points isolés ; le signe et Heaviside sont plats de chaque côté de 0, et ReLU est plate sur toute la demi-droite $z < 0$.
**À retenir** : la descente de gradient a besoin d'une dérivée non nulle là où se trouvent les exemples ; c'est ce que la marche ne donne jamais.

<a id="papier"></a>

## ✏️ ∂ 🧮 Papier-crayon

### Ex 17.1 — Effondrer un réseau linéaire en un seul neurone ✏️
**Réponses** : a) **[14, −7, −7]** ; b) **3,5** ; c) **10,5** ; d) **−3,5** ; e) **17** ; f) **4**.
**Démarche** :

$$\mathbf W_1\mathbf W_2 = \begin{pmatrix} 4 & -5 \cr -1 & 3 \cr 5 & 6 \end{pmatrix}.$$

Sa ligne 1 vaut $(1 \times 2 + (-2)(-1) ;\ 1 \times 1 + (-2) \times 3)$. Puis $\mathbf W_1\mathbf W_2\mathbf W_3 = (4 + 10 ;\ -1 - 6 ;\ 5 - 12) = (14 ;\ -7 ;\ -7)$. Le biais : $\mathbf b_1\mathbf W_2 = (1 \times 2 + (-1)(-1) ;\ 1 \times 1 + (-1) \times 3) = (3 ;\ -2)$ ; plus $\mathbf b_2$, $(3 ;\ 0)$ ; fois $\mathbf W_3$, $3$ ; plus $b_3$ : $3{,}5$. Pour $\mathbf{x} = (1 ;\ 2 ;\ -1)$ : $14 - 14 + 7 + 3{,}5 = 10{,}5$. Couche par couche : $\mathbf z_1 = (1 + 0 - 3 + 1 ;\ -2 + 2 - 1 - 1) = (-1 ;\ -2)$, $\mathbf z_2 = (-2 + 2 + 0 ;\ -1 - 6 + 2) = (0 ;\ -5)$, sortie $0 + 10 + 0{,}5 = 10{,}5$. Avec ReLU, $\mathbf z_1 = (-1 ;\ -2)$ devient $(0 ;\ 0)$ ; la deuxième couche ne voit plus que son biais, $(0 ;\ 2)$, que ReLU garde ; sortie $0 \times 1 + 2 \times (-2) + 0{,}5 = -3{,}5$. Paramètres : $(3 \times 2 + 2) + (2 \times 2 + 2) + (2 \times 1 + 1) = 17$, contre $3 + 1 = 4$.
**Dans ta copie** : avec ReLU, la sortie est égale à celle du neurone équivalent pour les exemples dont **toutes** les pré-activations cachées sont positives ou nulles : ReLU y agit comme l'identité. Ailleurs, elle coupe, et le réseau calcule autre chose.
**Erreurs fréquentes** : multiplier les matrices dans le désordre ($\mathbf W_3$ avant $\mathbf W_2$, ou $\mathbf W_2$ transposée) ; additionner les biais tels quels (2,5) au lieu de les faire passer par les matrices qui les suivent ; oublier $\mathbf b_1$ dans le biais équivalent ($-3{,}5$ : un hasard malheureux, la même valeur que d)) ; appliquer ReLU à la sortie.
**Variante** : pour $\mathbf{x} = (0 ;\ 1 ;\ 0)$, la sortie vaut $-7 + 3{,}5 =$ **−3,5** avec ou sans ReLU : les pré-activations cachées, $(1 ;\ 0)$ puis $(2 ;\ 3)$, sont toutes positives ou nulles, et ReLU n'y change rien.

### Ex 17.2 — Tableau de valeurs de neuf activations ✏️
**Réponses** : a) **[0 ; −0,1 ; −0,5 ; 0,3133 ; −0,6321 ; 0,2689 ; −0,7616 ; −0,2689 ; −0,1587]** ; b) **[1,5 ; 1,5 ; 1,5 ; 1,7014 ; 1,5 ; 0,8176 ; 0,9051 ; 1,2264 ; 1,3998]** ; c) **6**.
**Démarche** : en $z = -1$ : softplus $\ln(1 + e^{-1}) = \ln 1{,}3679 = 0{,}3133$ ; ELU $e^{-1} - 1 = -0{,}6321$ ; sigmoïde $1/(1 + e) = 0{,}2689$ ; tanh $-0{,}7616$ ; SiLU $-1 \times 0{,}2689$ ; GELU $-1 \times \Phi(-1) = -0{,}1587$. En $z = 1{,}5$ : les quatre fonctions linéaires pour $z > 0$ (ReLU, leaky, décalée, ELU) rendent 1,5 ; softplus $\ln(1 + e^{1{,}5}) = \ln 5{,}4817 = 1{,}7014$ ; sigmoïde $0{,}8176$ ; tanh $0{,}9051$ ; SiLU $1{,}5 \times 0{,}8176 = 1{,}2264$ ; GELU $1{,}5 \times 0{,}9332 = 1{,}3998$. Six valeurs négatives en $z = -1$ : leaky, décalée, ELU, tanh, SiLU, GELU.
**Dans ta copie** : ReLU, leaky, décalée et ELU valent toutes $z$ pour $z > 0$ ; parmi les ReLU lissées, SiLU s'en écarte le plus en $z = 1{,}5$ ($1{,}2264$ contre $1{,}5$), parce que $\sigma(1{,}5) = 0{,}82$ est encore loin de 1, alors que $\Phi(1{,}5) = 0{,}93$ en est plus proche ; softplus, elle, dépasse $z$ ($1{,}70$).
**Erreurs fréquentes** : la leaky de PyTorch (pente 0,01) au lieu de 0,1 ; $\ln(1 + e)$ au lieu de $\ln(1 + e^{-1})$ ; ELU positive ($e^{-1}$ au lieu de $e^{-1} - 1$) ; SiLU ou GELU sans le facteur $z$ ; arrondir $\sigma$ avant de multiplier.
**Variante** : en $z = 0$, les neuf valeurs sont **[0 ; 0 ; 0 ; 0,6931 ; 0 ; 0,5 ; 0 ; 0 ; 0]** : seules softplus ($\ln 2$) et la sigmoïde ne valent pas 0.

### Ex 17.3 — Une composition d'affines reste affine ; une ReLU casse tout ∂
1. $(\mathbf{x}\mathbf W_1 + \mathbf b_1)\mathbf W_2 + \mathbf b_2 = \mathbf{x}(\mathbf W_1\mathbf W_2) + (\mathbf b_1\mathbf W_2 + \mathbf b_2)$ par distributivité et associativité du produit matriciel ; $\mathbf W_1\mathbf W_2$ a la forme $(n_0, n_1) \times (n_1, n_2) = (n_0, n_2)$, et $\mathbf b_1\mathbf W_2 + \mathbf b_2$ la taille $n_2$.
2. Par récurrence : un réseau d'une couche est affine. Si les $L - 1$ premières couches calculent $\mathbf{x}\mathbf{A} + \mathbf{c}$, la couche $L$ donne $(\mathbf{x}\mathbf{A} + \mathbf{c})\mathbf W_L + \mathbf b_L$, affine par 1. On obtient $\mathbf W_{\text{eq}} = \mathbf W_1 \cdots \mathbf W_L$ et $\mathbf b_{\text{eq}} = \sum_{\ell=1}^{L} \mathbf b_\ell\mathbf W_{\ell+1} \cdots \mathbf W_L$ (le dernier terme est $\mathbf b_L$ seul).
3. Si $f(z) = cz + d$ : $f(u + v) = cu + cv + d = f(u) + f(v) - f(0)$, et $f(\lambda u) - f(0) = \lambda c u = \lambda (f(u) - f(0))$. Réciproquement, posons $g(u) = f(u) - f(0)$ : $g$ est additive et homogène, donc $g(u) = g(u \times 1) = u \cdot g(1)$, et $f(u) = g(1) \cdot u + f(0)$ est affine. Pour ReLU, avec $u = 1$ et $v = -1$ : $\mathrm{ReLU}(0) = 0$, mais $\mathrm{ReLU}(1) + \mathrm{ReLU}(-1) - \mathrm{ReLU}(0) = 1$ : ReLU n'est pas affine.
4. Une leaky ReLU de pente $\alpha$ est affine si et seulement si $\alpha = 1$ (c'est alors l'identité) : pour $\alpha \ne 1$, $u = 1$ et $v = -1$ donnent $f(0) = 0$ contre $f(1) + f(-1) = 1 - \alpha \ne 0$.
5. La sortie est $\sum_k v_k\ \mathrm{ReLU}(w_k x + b_k) + c$. Chaque terme est continu et affine par morceaux, avec un coude en $x = -b_k/w_k$ si $w_k \ne 0$ (et aucun si $w_k = 0$). Une somme de fonctions continues est continue ; entre deux coudes consécutifs, chaque terme est affine, donc la somme aussi. Au plus $k$ coudes, donc au plus $k + 1$ morceaux.
6. Oui : sur chaque intervalle où la fonction intérieure est affine, la composée est une fonction affine par morceaux d'une fonction affine, donc affine par morceaux, et la continuité se conserve par composition. Un réseau ReLU d'une entrée, de n'importe quelle profondeur, calcule donc une fonction continue affine par morceaux (une ligne brisée) ; le nombre de morceaux peut croître très vite avec la profondeur.
**Erreurs fréquentes** : confondre « linéaire » et « affine » dans la preuve (le biais) ; une récurrence qui oublie d'accumuler les biais ; montrer que ReLU n'est pas affine avec deux nombres de même signe (sur une demi-droite, ReLU **est** affine) ; compter $k$ morceaux au lieu de $k + 1$.
**Variante** : avec trois neurones cachés $\mathrm{ReLU}(x)$, $\mathrm{ReLU}(x - 1)$ et $\mathrm{ReLU}(x - 2)$, de poids sortants $1, -2, 2$, la sortie a des coudes en 0, 1 et 2, soit **4 morceaux**, de pentes successives 0, 1, $-1$ et 1.

### Ex 17.4 — Dériver la sigmoïde, tanh et softplus ∂
1. $\sigma(z) = (1 + e^{-z})^{-1}$, donc $\sigma'(z) = -(1 + e^{-z})^{-2} \times (-e^{-z}) = \frac{1}{1 + e^{-z}} \cdot \frac{e^{-z}}{1 + e^{-z}} = \sigma(z) \cdot (1 - \sigma(z))$, puisque $\frac{e^{-z}}{1 + e^{-z}} = 1 - \frac{1}{1 + e^{-z}}$.
2. $2\sigma(2z) - 1 = \frac{2 - (1 + e^{-2z})}{1 + e^{-2z}} = \frac{1 - e^{-2z}}{1 + e^{-2z}}$ ; en multipliant haut et bas par $e^{z}$ : $\frac{e^{z} - e^{-z}}{e^{z} + e^{-z}} = \tanh(z)$. Par la chaîne, $\tanh'(z) = 4\sigma'(2z) = 4\sigma(2z)(1 - \sigma(2z))$ ; avec $\sigma(2z) = (1 + t)/2$ où $t = \tanh z$ : $4 \cdot \frac{1 + t}{2} \cdot \frac{1 - t}{2} = 1 - t^2$.
3. $\frac{d}{dz}\ln(1 + e^{z}) = \frac{e^{z}}{1 + e^{z}} = \frac{1}{1 + e^{-z}} = \sigma(z)$.
4. $\sigma'' = \sigma'(1 - \sigma) + \sigma \cdot (-\sigma') = \sigma'(1 - 2\sigma)$. Elle s'annule quand $\sigma(z) = 1/2$, en $z = 0$ ; elle est positive avant et négative après : $\sigma'$ est maximale en 0, où elle vaut $\frac12 \cdot \frac12 = \frac14$.
5. $\mathrm{SiLU}' = \sigma + z \cdot \sigma' = \sigma + z \cdot \sigma(1 - \sigma) = \sigma \cdot (1 + z(1 - \sigma))$.

**Vérifications** : a) **0,1875** ($\frac34 \cdot \frac14$) ; b) **0,64** ($\tanh(\ln 2) = \frac{2 - 1/2}{2 + 1/2} = \frac35$, et $1 - \frac{9}{25}$) ; c) **0,8** ($\sigma(\ln 4) = \frac{4}{5}$) ; d) **−0,09375** ($\frac{3}{16}(1 - \frac32)$) ; e) **4** ($\tanh'(0) = 1$, $\sigma'(0) = \frac14$) ; f) **0,9560** ($\frac34(1 + \ln 3 \times \frac14) = 0{,}75 \times 1{,}27465$).
**Erreurs fréquentes** : oublier le facteur $-1$ de la dérivée de $e^{-z}$ (un signe faux) ; écrire $\tanh' = 1 - \tanh$ ; confondre $\mathrm{softplus}' = \sigma$ et $\sigma'$ ; dans 4, dériver $\sigma(1 - \sigma)$ comme si $\sigma$ était une constante.
**Variante** : $\sigma'(\ln 4) = \frac45 \cdot \frac15 =$ **0,16**, et $\tanh'(\ln 3) = 1 - (\frac{3 - 1/3}{3 + 1/3})^2 = 1 - 0{,}8^2 =$ **0,36** ; on vérifie $\tanh'(\ln 3) = 4\sigma'(2\ln 3) = 4 \cdot \frac{9}{10} \cdot \frac{1}{10} = 0{,}36$.

### Ex 17.5 — Maxout et ReLU : construire |x|, une cuvette et une bosse (facultatif) ✏️
**Réponses** : a) **[−0,2 ; 1,4]** ; b) **−0,6** ; c) **[1 ; −2 ; 1]** ; d) **Faux**.
**Démarche** : les intersections deux à deux : $-2z - 1 = 0{,}5z - 0{,}5$ en $z = -0{,}2$ (valeur $-0{,}6$, la troisième droite y vaut $-4{,}6$ : coude) ; $0{,}5z - 0{,}5 = 3z - 4$ en $z = 1{,}4$ (valeur $0{,}2$, la première y vaut $-3{,}8$ : coude) ; $-2z - 1 = 3z - 4$ en $z = 0{,}6$ (valeur $-2{,}2$), mais la deuxième droite y vaut $-0{,}2$, au-dessus : ce n'est pas un point de l'enveloppe. La cuvette suit $-2z - 1$ jusqu'à $-0{,}2$, puis $0{,}5z - 0{,}5$ jusqu'à $1{,}4$, puis $3z - 4$ ; elle est croissante après le premier coude, donc son minimum est $-0{,}6$, au premier coude. Pour c), le chapeau a la pente 0, puis $+1$ sur $[-1, 0]$, $-1$ sur $[0, 1]$, et 0 après : il faut ajouter $+1$ de pente en $-1$, $-2$ en 0, $+1$ en 1.
**Dans ta copie** : 1. $|z| = \max(z, -z) = \mathrm{ReLU}(z) + \mathrm{ReLU}(-z)$. 3. Si $f = \max_k g_k$ avec $g_k$ affines, pour $0 \le t \le 1$ : $g_k(tu + (1 - t)v) = t \cdot g_k(u) + (1 - t) \cdot g_k(v) \le t \cdot f(u) + (1 - t) \cdot f(v)$ pour chaque $k$, donc aussi pour leur maximum : $f$ est convexe. Une bosse n'est pas convexe ($h(0) = 1 > \frac12(h(-1) + h(1)) = 0$), donc aucun maximum de droites ne la donne. 4. Avec plusieurs neurones : une **différence** de deux maxouts, ou une combinaison de ReLU à coefficients de signes différents (c)) ; c'est ce que fait une couche de sortie qui combine des neurones cachés.
**Erreurs fréquentes** : garder les trois intersections comme coudes, sans vérifier la troisième droite ; prendre pour minimum une intersection qui n'est pas sur l'enveloppe ($-2{,}2$) ; dans c), mettre $-1$ au lieu de $-2$ au milieu (la pente doit passer de $+1$ à $-1$).
**Variante** : le maxout de $-z$, $z/2$ et $2z - 3$ a ses coudes en **[0 ; 2]** ($-z = z/2$ en 0, $z/2 = 2z - 3$ en 2 ; $-z = 2z - 3$ en 1 est sous la droite $z/2$) et son minimum, **0**, en $z = 0$.

### Ex 17.6 — Softmax à la main : translation, température, rapports ✏️
**Réponses** : a) **2,01** ; b) **0,241** ; c) **0,241** ; d) **0,859** ; e) **0,167** ; f) **4,06**.
**Démarche** : a) $e^{0{,}8 - 0{,}1} = e^{0{,}7} = 2{,}0138$. b) Les six exponentielles : $1{,}3499$ ; $1{,}1052$ ; $2{,}2255$ ; $1{,}4918$ ; $1{,}2214$ ; $1{,}8221$, de somme $9{,}2159$ : $p_C = 2{,}2255 / 9{,}2159 = 0{,}2415$. c) Un décalage commun ne change rien. d) Les scores divisés par 0,1 : $3, 1, 8, 4, 2, 6$ ; $e^{8} = 2\ 981$ sur une somme de $3\ 469$ : $0{,}859$. e) Quand $T \to \infty$, tous les $z_j/T$ tendent vers 0 et la distribution vers l'uniforme : $1/6$. f) $e^{2 \times 0{,}7} = e^{1{,}4} = 4{,}055$ : le carré de a).
**Dans ta copie** : le rapport vaut 2,01, un peu **plus** de 2, et non « un peu moins de 2 fois », comme on l'estimerait à l'œil sur des barres. Les grands scores semblent « beaucoup réduits » parce que la softmax les compare à la somme de **toutes** les exponentielles : $0{,}8$ devient $0{,}24$ ; les petits scores sont à peine changés parce que leurs exponentielles, proches de 1, sont divisées par une somme proche de 9, qui ramène tout autour de $1/6 \approx 0{,}17$ : $0{,}1$ devient $0{,}12$. Les écarts entre classes, eux, sont écrasés, car les scores sont tous proches les uns des autres.
**Erreurs fréquentes** : comparer les scores bruts ($0{,}8 / 0{,}1 = 8$) ; normaliser les scores sans exponentielle ($0{,}8 / 2{,}4 = 0{,}33$) ; multiplier par $T$ au lieu de diviser ($0{,}173$) ; doubler le rapport au lieu de l'élever au carré ($4{,}03$).
**Variante** : pour trois scores $1, 0, -1$, $p_1 = e / (e + 1 + e^{-1}) =$ **0,665** ; à $T = 2$, $p_1 = e^{0{,}5} / (e^{0{,}5} + 1 + e^{-0{,}5}) =$ **0,506**.

### Ex 17.7 — La Jacobienne de la softmax ∂
1. $\partial p_i / \partial z_i = \frac{e^{z_i} S - e^{z_i} \cdot e^{z_i}}{S^2} = p_i - p_i^2 = p_i(1 - p_i)$ ; pour $j \ne i$, le numérateur ne dépend pas de $z_j$ : $\partial p_i / \partial z_j = \frac{0 \cdot S - e^{z_i} e^{z_j}}{S^2} = -p_i \cdot p_j$. Les deux cas s'écrivent $p_i(\delta_{ij} - p_j)$.
2. $J_{ij} = p_i\delta_{ij} - p_i p_j$, soit $\mathrm{diag}(\mathbf{p}) - \mathbf{p}^\top\mathbf{p}$ ; $p_i p_j = p_j p_i$ et la diagonale est symétrique : $\mathbf{J}$ l'est. Une ligne somme à $p_i - p_i\sum_j p_j = p_i - p_i = 0$, donc $\mathbf{J}\mathbf{1} = \mathbf{0}$ : augmenter tous les logits de $\varepsilon$ ne change pas $\mathbf{p}$ au premier ordre, ce qui traduit l'invariance par décalage. Si $\mathbf{J}^{-1}$ existait, on aurait $\mathbf{1} = \mathbf{J}^{-1}\mathbf{J}\mathbf{1} = \mathbf{J}^{-1}\mathbf{0} = \mathbf{0}$, ce qui est absurde : $\mathbf{J}$ n'est **pas** inversible.
3. $p_1 = \frac{e^{z_1}}{e^{z_1} + e^{z_2}} = \frac{1}{1 + e^{-(z_1 - z_2)}} = \sigma(z_1 - z_2)$, et $J_{11} = p_1(1 - p_1) = \sigma'(z_1 - z_2)$.
4. Avec la chaîne : $\partial \mathcal{L} / \partial p_i = -\mathbb{1}[i = y]/p_y$, donc $\partial \mathcal{L} / \partial z_j = \sum_i \frac{\partial \mathcal{L}}{\partial p_i} J_{ij} = -\frac{1}{p_y} p_y(\delta_{yj} - p_j) = p_j - \mathbb{1}[j = y]$. Directement : $\mathcal{L} = -z_y + \log S$, et $\partial \mathcal{L} / \partial z_j = -\mathbb{1}[j = y] + e^{z_j}/S = p_j - \mathbb{1}[j = y]$. Sous forme vectorielle, $\mathbf{p} - \mathbf{y}$.
5. $e^{\mathbf{z}} = (1, 2, 3)$, $S = 6$, $\mathbf{p} = (\frac16, \frac13, \frac12)$, et

   $$\mathbf{J} = \frac{1}{36}\begin{pmatrix} 5 & -2 & -3 \cr -2 & 8 & -6 \cr -3 & -6 & 9 \end{pmatrix}.$$

   Chaque ligne somme à 0.
6. $K^2 = 2{,}5 \times 10^9$ cases par exemple. Or $\mathbf{g}\mathbf{J} = \mathbf{g}\ \mathrm{diag}(\mathbf{p}) - (\mathbf{g}\cdot\mathbf{p})\mathbf{p} = \mathbf{p} \odot (\mathbf{g} - (\mathbf{g}\cdot\mathbf{p}))$ : un produit scalaire ($2K$ opérations), une soustraction et un produit case par case ($2K$) : environ $4K = 2 \times 10^5$ opérations, sans jamais former $\mathbf{J}$.
**Erreurs fréquentes** : oublier le cas $j \ne i$, ou y mettre un signe $+$ ; écrire $\mathbf{p}\mathbf{p}^\top$ avec $\mathbf{p}$ en ligne (un nombre, pas une matrice) ; conclure que $\mathbf{J}$ est inversible parce qu'elle est symétrique ; dans 4, oublier que seul le terme $i = y$ de la somme survit.
**Variante** : pour $K = 2$ et $\mathbf{z} = (0 ;\ \ln 3)$, $\mathbf{p} = (\frac14, \frac34)$ et

$$\mathbf{J} = \frac{3}{16}\begin{pmatrix} 1 & -1 \cr -1 & 1 \end{pmatrix}.$$

Le facteur $\frac{3}{16}$ vaut $\sigma'(\ln 3)$, comme le prévoit 3.

### Ex 17.8 — Fermi : une activation coûte-t-elle cher face au produit matriciel ? 🧮
**Réponses** : a) **268** ; b) **262** ; c) **1024** ; d) **1,4** ; e) **2,1** ; f) **1,0** ; g) **10,7**.
**Démarche** : a) $256 \times 1\ 024^2 = 268\ 435\ 456$. b) $256 \times 1\ 024 = 262\ 144$. c) Le rapport vaut $n_{in} = 1\ 024$ : chaque valeur d'activation correspond à une somme de 1 024 produits. d) $30 \times 262\ 144 = 7{,}9 \times 10^6$ opérations contre $2 \times 268 \times 10^6 = 5{,}4 \times 10^8$ : $7{,}9 / (537 + 7{,}9) \approx 1{,}4$ %. e) $262\ 144 \times 2 \times 4 = 2\ 097\ 152$ octets. f) $2{,}1 \times 10^6 / 2 \times 10^{12} = 1{,}05 \times 10^{-6}$ s. g) $5{,}37 \times 10^8 / 5 \times 10^{13} = 1{,}07 \times 10^{-5}$ s.
**Dans ta copie** : l'activation fait 1,4 % des opérations, mais environ $1{,}0 / (1{,}0 + 10{,}7) \approx 9$ % du temps, parce qu'elle est limitée par la **mémoire** : elle fait peu de calcul par octet lu. Les bibliothèques « fusionnent » donc l'activation avec le produit matriciel (un seul passage sur les données : la valeur est activée pendant qu'elle est encore dans les registres du GPU), ce qui supprime la lecture et l'écriture de $\mathbf{Z}$.
**Erreurs fréquentes** : compter une multiplication par poids seulement, sans multiplier par la taille du batch ; oublier le facteur 2 d'une multiplication-addition ; compter seulement la lecture (ou seulement l'écriture) dans e) ; oublier la conversion en microsecondes.
**Variante** : avec un batch de 64, a) vaut **67** millions et b) **66** milliers ($65\ 536$) ; le rapport c) reste **1 024**, et la part d) reste 1,4 % : elle ne dépend que de $n_{in}$ et des coûts par opération.

<a id="reflexion"></a>

## 🗣️ 📄 Réflexion

### Ex 17.9 — Expliquer la non-linéarité avec un train articulé 🗣️
**Réponse modèle** : « Imagine un train : chaque wagon est un petit calcul (un neurone, ou une couche), et les wagons sont reliés par des attelages articulés qui leur permettent de pivoter les uns par rapport aux autres. Si on soudait les attelages, le train deviendrait un seul long wagon rigide, incapable de suivre un virage : de même, un réseau sans activation se résume à un seul calcul très simple, qui ne sait tracer que des lignes droites. La fonction d'activation, c'est l'articulation : un petit « pli » après chaque couche, qui permet à l'ensemble de suivre des formes courbes, alors que chaque couche, seule, reste un calcul droit. Plus il y a de wagons articulés, plus le train épouse des courbes compliquées. La limite de l'image : dans un train, ce sont les rails qui imposent la courbe, alors que dans un réseau, c'est l'entraînement qui **apprend** comment chaque wagon doit s'orienter, en réglant les poids. »
**Ce qui compte** : chaque élément de l'image relié à une notion (wagon, attelage, train rigide, virage) ; ce que l'activation apporte (plier) ; une limite honnête de l'image. D'autres limites conviennent : une articulation de wagon ne fait que tourner, alors qu'une activation peut couper (ReLU), écraser (sigmoïde) ou courber ; un train a une seule « ligne » de wagons, un réseau a des couches larges.
**Erreurs fréquentes** : dire que l'activation « active » ou « allume » le neurone (le mot vient de la biologie, mais l'activation est un calcul) ; oublier la limite ; utiliser du jargon (« affine », « non-linéarité ») sans l'expliquer.
**Variante** : explique la même idée avec une feuille de papier : sans pli, on ne peut que la faire glisser ou la tourner ; chaque couche avec activation ajoute un pli, et avec assez de plis, on peut lui donner presque n'importe quelle forme (un origami).

### Ex 17.10 — Hendrycks et Gimpel (2016) : les GELU 📄
1. GELU est $x \cdot \Phi(x)$, où $\Phi$ est la fonction de répartition de $\mathcal{N}(0, 1)$. Les auteurs partent d'un masque aléatoire $m \sim \mathrm{Bernoulli}(\Phi(x))$ qui multiplie l'entrée : plus $x$ est grand, plus il a de chances d'être gardé. Comme le dropout, c'est un masque aléatoire, mais sa probabilité dépend de l'entrée ; comme ReLU, il « coupe » les valeurs négatives, mais de façon probabiliste et non par le signe. GELU est l'**espérance** de cette transformation, $\mathbb{E}[m x] = \Phi(x) \cdot x$ : une fonction déterministe.
2. Deux approximations : $0{,}5x\big(1 + \tanh[\sqrt{2/\pi}(x + 0{,}044715x^3)]\big)$, et $x \cdot \sigma(1{,}702x)$, plus rapide et moins précise. Avec $\Phi(1) = 0{,}841345$, $\mathrm{GELU}(1) = 0{,}841345$ ; l'approximation par tanh donne $u = 0{,}797885 \times 1{,}044715 = 0{,}833562$, $\tanh u = 0{,}682384$, et $0{,}5(1 + 0{,}682384) = 0{,}841192$ : un écart de $1{,}5 \times 10^{-4}$.
3. Classification de MNIST et autoencodeur sur MNIST, étiquetage morpho-syntaxique de tweets, reconnaissance de phonèmes (TIMIT), CIFAR-10 et CIFAR-100. Les auteurs trouvent GELU au moins aussi bonne que ReLU et ELU sur toutes ces tâches, souvent un peu meilleure. Ils conseillent un optimiseur avec moment (comme Adam), et observent que la SiLU fait mieux que ReLU et ELU, mais moins bien que GELU.
4. L'annexe raconte que les auteurs ont proposé la SiLU, $x \cdot \sigma(x)$, dans la même série de travaux ; Elfwing et coll. ont ensuite proposé la même fonction sous un autre nom, puis repris le nom de SiLU ; et l'article sur swish (Ramachandran et coll., 2017) l'a redécouverte par une recherche automatique, sans citer ces travaux.
5. Limites : des réseaux de taille modeste, des datasets petits pour aujourd'hui, peu de répétitions et des écarts souvent faibles (un gain de quelques dixièmes de point peut dépendre des réglages). GELU est devenue l'activation des Transformers surtout parce que BERT et GPT l'ont adoptée, puis que leurs successeurs ont gardé ce choix, et parce que des comparaisons à grande échelle (Shazeer, 2020, pour les variantes GLU) ont montré des gains de perplexité ; c'est une validation empirique, pas une preuve.
**Erreurs fréquentes** : dire que GELU est « aléatoire » (c'est l'espérance d'un masque aléatoire : une fonction déterministe) ; confondre $\Phi$ (la répartition) et $\varphi$ (la densité) ; conclure des petits datasets de l'article à une supériorité générale.
**Variante** : calcule l'approximation $x \cdot \sigma(1{,}702x)$ en $x = 1$ : $\sigma(1{,}702) = 0{,}84579$, soit un écart de **0,0044** avec la valeur exacte, trente fois plus que l'approximation par tanh.

<a id="entretien"></a>

## 💼 Entretien

### 17.E1 — Pourquoi ReLU plutôt que sigmoïde dans les couches cachées ?
**Réponse modèle en 60 secondes** : « La rétropropagation multiplie, couche après couche, les dérivées des activations. Celle de la sigmoïde vaut au plus un quart, et presque zéro dès que l'entrée s'éloigne de zéro : sur dix couches, le gradient peut être divisé par un million, et les premières couches n'apprennent plus. C'est la saturation. La dérivée de ReLU vaut 1 pour toutes les entrées positives : elle ne sature pas de ce côté, elle est très rapide à calculer (une comparaison), et elle produit des activations creuses. Son défaut est symétrique : une pente nulle pour les entrées négatives, d'où les neurones morts, qu'on évite avec l'initialisation de He, un learning rate raisonnable ou une leaky ReLU. La sigmoïde reste indispensable ailleurs : en sortie, pour une probabilité binaire ou multi-étiquette, et dans les portes des LSTM. »
**Ce qui compte** : le mécanisme (le produit des dérivées), un ordre de grandeur, l'avantage de ReLU, son défaut, et la place qui reste à la sigmoïde.
**Relances possibles** : « Et tanh ? » (elle est centrée en 0 et sa pente maximale vaut 1, quatre fois celle de la sigmoïde : elle sature aussi, mais moins vite ; on la garde dans les RNN et pour borner une valeur) · « Pourquoi pas une activation linéaire, qui ne sature jamais ? » (sans non-linéarité, les couches s'effondrent en une seule couche affine, ∂ 17.3 : le réseau ne vaut plus qu'un modèle linéaire, quelle que soit sa profondeur).

### 17.E2 — Qu'est-ce qu'une ReLU morte, et comment l'éviter ?
**Réponse modèle en 60 secondes** : « Un neurone ReLU est mort quand sa pré-activation est négative pour tous les exemples : il sort toujours zéro, sa dérivée est nulle, il ne reçoit plus aucun gradient, et ses poids ne changent plus jamais. Cela arrive surtout après un pas trop grand, qui pousse ses poids ou son biais loin dans la zone négative, avec une mauvaise initialisation, ou avec des entrées non standardisées. Je le détecte en faisant passer un batch et en comptant les neurones qui sortent zéro sur tous les exemples. Pour l'éviter : l'initialisation de He, des entrées standardisées, un learning rate plus petit ou un warmup, et, si cela ne suffit pas, une leaky ReLU, une ELU ou une GELU, dont la pente ne s'annule pas. La batchnorm aide aussi, en recentrant les pré-activations. »
**Ce qui compte** : la définition, la raison pour laquelle c'est définitif, au moins deux causes, une détection, et des remèdes de deux sortes (l'entraînement, l'activation).
**Relances possibles** : « Un neurone mort est-il toujours un problème ? » (pas toujours : quelques neurones morts dans une couche large coûtent surtout de la capacité ; c'est une grande proportion, 30 % ou 50 %, qui signale un réglage à revoir) · « Une leaky ReLU règle-t-elle tout ? » (elle supprime la pente nulle, donc la mort définitive, mais pas la cause : avec un learning rate trop grand, le neurone reste coincé du côté négatif, où sa pente ne vaut que 0,01).

### 17.E3 — Softmax ou sigmoïde en sortie : multi-classe contre multi-étiquette
**Réponse modèle en 60 secondes** : « Pour les sujets d'articles, plusieurs sujets peuvent être vrais en même temps : c'est une tâche multi-étiquette, et je mets une sigmoïde par sujet, chacune entraînée avec une cross-entropy binaire ; les probabilités sont indépendantes, et ne somment pas à 1. Pour un chiffre manuscrit, un seul chiffre est vrai : c'est une tâche multi-classe, et je prends une softmax, qui force les dix probabilités à se partager une somme de 1. Dans PyTorch, le modèle rend des logits bruts, sans softmax : `nn.CrossEntropyLoss` applique elle-même le log-softmax, de façon stable, et `nn.BCEWithLogitsLoss` fait de même avec la sigmoïde pour le multi-étiquette. Je n'applique la softmax ou la sigmoïde qu'à l'inférence, pour lire des probabilités. »
**Ce qui compte** : la distinction entre une et plusieurs classes vraies, la loss qui va avec chaque sortie, et l'endroit où PyTorch fait le calcul.
**Relances possibles** : « Et pour deux classes ? » (une sigmoïde sur un seul logit, ou une softmax sur deux : c'est le même modèle, puisque $\mathrm{softmax}(z_1, z_2)_ 1 = \sigma(z_1 - z_2)$ ; la première version a un vecteur de poids et un biais de moins) · « Et si le modèle applique déjà une softmax avant `nn.CrossEntropyLoss` ? » (la loss la réapplique sur des probabilités : les scores, coincés entre 0 et 1, donnent une distribution presque uniforme, les gradients rapetissent et le réseau apprend mal, sans aucun message d'erreur).

### 17.E4 — Pourquoi GELU et SiLU dans les Transformers ?
**Réponse modèle en 60 secondes** : « GELU, c'est z fois la probabilité qu'une loi normale soit inférieure à z ; SiLU, c'est z fois la sigmoïde de z. Ce sont des ReLU lissées : elles gardent presque telles quelles les grandes valeurs positives, écrasent les négatives, mais sans coude, avec une pente qui reste non nulle un peu en dessous de zéro, et un petit creux négatif. Elles sont dérivables partout et ne laissent pas mourir de neurones. Les Transformers les utilisent surtout pour des raisons empiriques : BERT et GPT ont adopté GELU, avec de meilleurs résultats que ReLU, et les grands modèles récents comme LLaMA utilisent un bloc SwiGLU, où une branche passée dans SiLU multiplie une autre branche, ce qui a amélioré la perplexité à budget égal. Shazeer, qui a proposé ces blocs, avoue lui-même ne pas avoir d'explication théorique. »
**Ce qui compte** : les formules, ce qui les distingue de ReLU, et l'honnêteté sur l'origine empirique du choix.
**Relances possibles** : « Est-ce que je devrais remplacer ReLU par GELU dans mon CNN ? » (pas par principe : sur un CNN ou un petit MLP, le gain est souvent faible et GELU coûte un peu plus cher ; on peut l'essayer, en le validant, ch. 8, comme n'importe quel hyperparamètre) · « Pourquoi la couche cachée d'un bloc SwiGLU est-elle plus étroite ? » (le bloc a trois matrices au lieu de deux ; LLaMA réduit sa largeur aux 2/3 de $4d$ pour garder le même nombre de paramètres, $3 \times d \times \frac{8d}{3} = 8d^2$).

<a id="notebook"></a>

## Exercices du notebook

### Ex 17.11 — Un MLP sans activation sur les lunes : quelle frontière ? 🔮
**Réponses** : a) **False** ; b) **C** ; c) **C**.
**Démarche** : sans activation, le MLP calcule une application affine de ses deux entrées suivie de sa sigmoïde de sortie : c'est le modèle d'une régression logistique, et sa frontière est une droite, quels que soient ses 10 501 paramètres. Ici, son accuracy de test (0,860) est un peu **en dessous** de celle de la régression logistique (0,875), et les deux modèles donnent la même classe sur 97,5 % des points de test ; les directions de leurs poids sont voisines (0,269 ; −0,963 contre 0,327 ; −0,945). Avec ReLU, la frontière devient une ligne brisée qui suit les lunes : de 0,93 à 0,96 selon la machine (le nombre de threads de calcul change les arrondis, et `lbfgs` s'arrête un peu ailleurs).
**Dans tes notes** : trois nombres (deux poids et un biais) décrivent la frontière ; les écarts avec la régression logistique viennent de l'entraînement (une pénalité L2 portée par les 10 000 poids au lieu de deux, l'arrêt de `lbfgs`), pas du modèle.
**Erreurs fréquentes** : croire que la profondeur ou le nombre de paramètres suffit à donner de la puissance ; lire une petite différence d'accuracy entre deux modèles linéaires comme une différence de modèle.
**Variante** : avec les lunes de la graine 1712 (même protocole), la régression logistique et le MLP sans activation font tous deux **0,825**, et le MLP ReLU **0,925**.

### Ex 17.12 — identity, step, relu, leaky_relu et leurs dérivées 🔨
**Réponses** : les exemples de la docstring, les comparaisons à NumPy sur la grille et la copie d'`identity` passent ; les 75 tests de l'exercice passent.
**Démarche** : chaque fonction convertit `z` en un nouveau tableau, `np.array(z, dtype=float)`, puis : `identity` le rend tel quel ; `step` rend `np.where(z >= threshold, high, low)` ; `relu`, `np.where(z > 0, z, 0.0)` ; `leaky_relu`, `np.where(z > 0, z, negative_slope * z)`. Les dérivées : `np.ones_like`, `np.zeros_like`, `(z > 0).astype(float)` et `np.where(z > 0, 1.0, negative_slope)`. Les comparaisons strictes `z > 0` donnent les conventions de PyTorch en 0.
**Dans tes notes** : `np.asarray` ne copie pas un tableau déjà en `float64` ; `identity` rendrait alors le tableau de l'appelant, et le test `test_elementwise_does_not_modify_or_share_its_input[identity]` échouerait.
**Erreurs fréquentes** : `z >= 0` dans les dérivées (1 en 0) ; `z > threshold` dans `step` (la valeur basse au seuil) ; `np.maximum(z, 0)` sur une liste d'entiers (un tableau `int64`) ; un `step_derivative` qui renvoie `None` ou un nombre au lieu d'un tableau.
**Variante** : `leaky_relu_derivative(np.array([-1e-300, 0.0]), negative_slope=0.2)` rend **[0,2 ; 0,2]** : un nombre aussi petit que $-10^{-300}$ est bien négatif, et 0 prend la pente de gauche.

### Ex 17.13 — Sigmoïde, tanh et softplus sans débordement 🔨
**Réponses** : les exemples de la docstring passent ; les six fonctions restent finies et sans avertissement sur $\pm 1\ 000$, $\pm 700$, $\pm 40$ ; `sigmoid(-700)` garde sa valeur à $10^{-6}$ près en relatif ; les 66 tests passent.
**Démarche** : la sigmoïde calcule `e = np.exp(-np.abs(z))`, puis `np.where(z >= 0, 1 / (1 + e), e / (1 + e))` : l'exponentielle n'est jamais prise d'un nombre positif. `tanh` utilise `np.tanh`, déjà stable, et sa dérivée `1 - t * t`. La softplus calcule `bz = beta * z`, repère la zone linéaire `bz > threshold`, remplace `bz` par 0 dans cette zone (pour que la branche écartée ne déborde pas), applique la forme stable $\max(u, 0) + \log(1 + e^{-|u|})$, divise par $\beta$, puis rend `z` dans la zone linéaire. Sa dérivée rend 1 dans la zone linéaire et la sigmoïde stable de $\beta z$ ailleurs.
**Dans tes notes** : la plus petite valeur positive est environ $5 \times 10^{-324}$, en $z = -745$ ; dès $z = -746$, $e^{z}$ s'arrondit à 0. La forme $1 - 1/(1 + e^{z})$ perd tout dès $z \approx -37$, où $1/(1 + e^{z})$ s'arrondit à 1.
**Erreurs fréquentes** : `1 / (1 + np.exp(-z))` (avertissement de débordement pour $z = -1\ 000$) ; une softplus `np.log(1 + np.exp(z))` (`inf` en 1 000) ; `np.where(bz > threshold, z, np.log1p(np.exp(bz)) / beta)`, qui calcule quand même `exp(1000)` ; `bz >= threshold` (la valeur au seuil diffère de PyTorch de $2 \times 10^{-9}$, ce que les tests voient) ; une `softplus_derivative` qui oublie $\beta$.
**Variante** : `tanh(20)` vaut exactement **1.0** en `float64` (l'écart $1 - \tanh 20 \approx 8{,}5 \times 10^{-18}$ est sous le demi-écart entre 1 et le nombre `float64` juste en dessous, $5{,}6 \times 10^{-17}$), et `tanh_derivative(20)` vaut donc **0.0** ; c'est une saturation « numérique », plus brutale que la saturation mathématique.

### Ex 17.14 — ELU, SiLU, GELU et le registre get_activation 🔨
**Réponses** : les exemples de la docstring passent, `gelu` coïncide avec $z \cdot \Phi(z)$ calculé par `scipy.special.erf`, `approximate="exact"` lève `ValueError`, `get_activation("ReLU")` rend `(relu, relu_derivative)` et `"swish"` rend `silu` ; les 78 tests passent.
**Démarche** : `elu` protège sa branche négative avec `np.expm1(np.minimum(z, 0))`, multipliée par $\alpha$ ; sa dérivée vaut 1 pour `z > 0` et `alpha * np.exp(np.minimum(z, 0))` sinon (donc $\alpha$ en 0). `silu` vaut `z * sigmoid(z)` avec la sigmoïde stable, et sa dérivée `s * (1 + z * (1 - s))`. `gelu` vérifie `approximate`, puis calcule $\frac{z}{2}(1 + \mathrm{erf}(z/\sqrt{2}))$ avec `np.vectorize(math.erf, otypes=[float])`, ou l'approximation par tanh ; sa dérivée exacte est $\Phi(z) + z \cdot \varphi(z)$, celle de l'approximation $\frac12(1 + t) + \frac12 z(1 - t^2) \cdot u'(z)$, avec $t = \tanh u$ et $u'(z) = \sqrt{2/\pi} \cdot (1 + 3 \times 0{,}044715 \cdot z^2)$. Le registre est un dictionnaire défini **après** les fonctions, avec un dictionnaire d'alias ; le nom est mis en minuscules, et un nom inconnu lève `ValueError` avec la liste des noms.
**Dans tes notes** : la softmax n'est pas élément par élément ; sa « dérivée » est une Jacobienne, pas un tableau de la forme de `z`, et le registre ne doit offrir que des couples utilisables case par case.
**Erreurs fréquentes** : `np.exp(z) - 1` dans l'ELU, calculé aussi pour $z = 1\ 000$ ; une dérivée de l'approximation écrite avec `1 / np.cosh(u) ** 2`, qui déborde pour $|z|$ grand ; `approximate` vérifié dans `gelu` mais pas dans `gelu_derivative` ; un registre qui rend des `lambda` enveloppant les fonctions (les tests vérifient l'identité) ; oublier `.lower()`.
**Variante** : `gelu([1.0])` vaut **0,84134** et `gelu([1.0], approximate="tanh")` **0,84119** ; `get_activation("GeLU")` rend bien `(gelu, gelu_derivative)`, avec `approximate="none"`, les paramètres par défaut.

### Ex 17.15 — Softmax et log_softmax stables (astuce log-sum-exp) 🔨
**Réponses** : les exemples de la docstring passent, sans avertissement pour des logits de 1 000 et $10^4$ ; les comparaisons à SciPy sur un batch, le long des deux axes, passent ; un nombre seul lève `ValueError` ; les 29 tests passent.
**Démarche** : convertir en un nouveau tableau `float64`, refuser `z.ndim == 0`, soustraire `np.max(z, axis=axis, keepdims=True)`, prendre l'exponentielle, diviser par sa somme le long de `axis` (avec `keepdims=True`). Pour `log_softmax`, garder les écarts au maximum, `shifted`, et soustraire `np.log(np.sum(np.exp(shifted), axis=axis, keepdims=True))`. Le maximum devient $e^0 = 1$ : la somme vaut au moins 1, et son logarithme est fini.
**Dans tes notes** : sans soustraction, les trois exponentielles de `[-1000, -1001, -1003]` s'arrondissent à 0 et le quotient $0/0$ vaut `nan` ; avec soustraction, on obtient $(0{,}7054 ;\ 0{,}2595 ;\ 0{,}0351)$, comme pour les logits $0, -1, -3$, sans rien changer aux mathématiques.
**Erreurs fréquentes** : `z -= z.max(...)` sur le tableau de l'appelant (modifié) ; oublier `keepdims=True` (une erreur de broadcasting, ou une soustraction sur le mauvais axe) ; le maximum de tout le tableau au lieu de celui de chaque ligne (`nan` dès qu'une ligne est bien plus basse que les autres) ; `np.log(softmax(z))`.
**Variante** : `softmax([[0, 0], [1000, 0]], axis=0)` normalise les **colonnes** et rend **[[0 ; 0,5], [1 ; 0,5]]** ; `log_softmax([-1000, 0])` rend **[−1000 ; 0]**, sans aucun avertissement.

### Ex 17.16 — La Jacobienne de la softmax en NumPy 🔨
**Réponses** : l'exemple `[0, 0]` donne `[[0,25 ; −0,25], [−0,25 ; 0,25]]`, un batch de 5 exemples donne un tableau `(5, 4, 4)` égal aux différences centrées de SciPy, symétrique et de lignes de somme nulle ; les 11 tests passent.
**Démarche** : refuser une dimension autre que 1 ou 2 ; calculer `p` avec la softmax stable le long du dernier axe ; former `p[..., :, None] * np.eye(K) - p[..., :, None] * p[..., None, :]`. Les points de suspension rendent l'expression valable pour `(K,)` et pour `(n, K)` ; `p[..., :, None]` a la forme `(n, K, 1)`, `p[..., None, :]` la forme `(n, 1, K)`, et leur produit les `(n, K, K)` produits $p_i p_j$.
**Dans tes notes** : $64 \times 50\ 000^2 = 1{,}6 \times 10^{11}$ nombres, 640 Go en `float32` ; la rétropropagation n'a besoin que de $\mathbf{g}\mathbf{J} = \mathbf{p} \odot (\mathbf{g} - \mathbf{g}\cdot\mathbf{p})$, en $O(K)$, et la cross-entropy la simplifie en $\mathbf{p} - \mathbf{y}$.
**Erreurs fréquentes** : `np.outer(p, p)` sur un batch (il aplatit les deux tableaux) ; une boucle Python sur les exemples (juste, mais lente) ; une softmax non stable dans la fonction ; `p[:, None] * p[None, :]` pour un batch (les axes des exemples se mélangent).
**Variante** : pour `z = [0, ln 3]`, `softmax_derivative` rend **[[0,1875 ; −0,1875], [−0,1875 ; 0,1875]]**, soit $\sigma'(\ln 3)$ et son opposé (∂ 17.7, question 3).

### Ex 17.17 — Chasse au bug : nan, inf et mauvais axe 🐛
**Réponse** : la fonction corrigée de `05_solutions.ipynb` passe les quatre points.
**Démarche** : les quatre erreurs, dans l'ordre où elles se masquent : (1) `np.exp(logits)` déborde pour des logits de l'ordre de 1 000 et donne `inf / inf = nan` : soustraire le maximum de chaque ligne ; (2) `e.sum(axis=0, keepdims=True)` normalise les **colonnes** (une classe sur tout le batch) au lieu des lignes : `axis=1` ; (3) `np.log(proba[...])` vaut `-inf` quand la probabilité de la bonne classe s'arrondit à 0 (un exemple très confiant et faux), et la loss devient infinie : calculer `log_softmax` par log-sum-exp et en prendre la case de la bonne classe ; (4) `1 - np.tanh(h) ** 2` prend la dérivée de tanh en sa **sortie** $h = \tanh z_1$ : `1 - np.tanh(z1) ** 2`, ou `1 - h ** 2`, qui en est la forme « en sortie ».
**Dans tes notes** : dans un vrai entraînement, (1) donnerait des `nan` qui envahissent tous les poids dès qu'un logit grandit ; (2) des probabilités qui ne somment pas à 1 par exemple, et une loss qui dépend de la taille du batch ; (3) une loss `inf` au premier exemple très mal classé, puis des gradients `nan` ; (4) des gradients faux mais plausibles, et un entraînement simplement plus lent ou instable. Sur des données ordinaires (des logits de l'ordre de 1), seule l'erreur d'axe change les sorties ; les erreurs 1 et 3 n'apparaissent qu'aux extrêmes, et la 4 n'apparaît jamais d'elle-même.
**Erreurs fréquentes** : corriger (1) en écrêtant les logits avec `np.clip` (on perd l'information) ; corriger (3) avec `np.log(proba + 1e-12)` (la loss est finie mais fausse : elle plafonne à 27,6 au lieu de suivre l'écart réel) ; appliquer `tanh_derivative` de ta librairie à `h` (la même erreur que (4)).
**Variante** : avec des logits de l'ordre de 50 au lieu de 1 000, les erreurs (1) et (3) **disparaissent** ($e^{50}$ ne déborde pas, et aucune probabilité ne s'arrondit à 0) : seules (2) et (4) restent visibles, ce qui montre pourquoi un test de stabilité doit utiliser des valeurs extrêmes.

### Ex 17.18 — Reproduire la galerie, dérivées comprises 🎨
**Réponses** : a) **−1,28** ; b) **−0,170** ; c) **1,129** ; d) **2,40**.
**Démarche** : une grille de 2 × 5 graphiques, `f` et `f′` de `get_activation` pour chaque nom ; puis une grille fine de $-4$ à $4$ au pas de $10^{-5}$, `np.argmin` et `np.min` pour le minimum de SiLU et celui de GELU, `np.max` pour la dérivée de GELU, `np.argmax` sur la partie $z > 0$ pour la dérivée de SiLU. Les valeurs exactes : SiLU atteint $-0{,}2785$ en $z = -1{,}2785$ ; GELU $-0{,}1700$ en $z = -0{,}7518$ ; la dérivée de GELU culmine à $1{,}1289$ en $z = \sqrt{2}$, celle de SiLU à $1{,}0998$ en $z = 2{,}3994$.
**Dans tes notes** : SiLU et GELU ont une dérivée qui dépasse 1 (de 10 % et 13 % au plus) ; les autres restent sous 1 (ReLU, leaky, ELU avec $\alpha \le 1$, l'identité et tanh, en 0, l'atteignent). Un gradient qui traverse des neurones actifs n'est donc pas réduit par leurs pentes, alors que celle de la sigmoïde apporte un facteur d'au plus 1/4 à chaque couche.
**Erreurs fréquentes** : rendre la **valeur** du minimum au lieu de son abscisse (ou l'inverse) ; une grille trop grossière (au pas de 0,1, l'abscisse du minimum de SiLU tombe sur $-1{,}3$) ; oublier de restreindre d) à $z > 0$ ; tracer la marche avec un segment vertical au seuil.
**Variante** : softplus vaut 1 en $z = \ln(e - 1) =$ **0,5413** (la solution de $\ln(1 + e^{z}) = 1$), un point qu'on retrouve sur la même grille fine.

### Ex 17.19 — Softmax et température : prédire la distribution 🔮
**Réponses** : a) **True** ; b) **True** ; c) **C** ; d) **4**.
**Démarche** : à $T = 0{,}5$, les écarts au premier score deviennent $0, -3, -4, -6, -8$, et $1/(1 + e^{-3} + e^{-4} + e^{-6} + e^{-8}) = 0{,}934$. À $T = 5$, ils deviennent $0 ;\ -0{,}3 ;\ -0{,}4 ;\ -0{,}6 ;\ -0{,}8$, et la plus petite probabilité vaut $0{,}132$. L'entropie croît avec $T$ : 0,03 bit à $T = 0{,}25$, 0,42 à $T = 0{,}5$, 1,35 à $T = 1$ (au-dessus de la moitié du maximum, 1,16), 2,01 à $T = 2$, 2,30 à $T = 8$. À $T = -1$, diviser par un nombre négatif inverse l'ordre des scores : la classe 4, au plus petit score, prend 0,624.
**Dans tes notes** : l'entropie tend vers $\log_2 5 \approx 2{,}32$ bits quand $T \to \infty$ (la distribution uniforme) ; une température négative inverse l'ordre, ce qui n'a pas de sens pour un classifieur (on ne l'utilise jamais) ; un modèle de langage « créatif » prend une température plus grande, proche de 1 ou au-delà, et un modèle « sûr » une petite.
**Erreurs fréquentes** : multiplier par $T$ au lieu de diviser ; raisonner sur les scores bruts au lieu des écarts ; croire que l'ordre ne dépend jamais de $T$ (c'est vrai pour $T > 0$ seulement).
**Variante** : pour trois scores $2, 1, 0$ à $T = 0{,}5$, la classe en tête prend **0,867** : $1/(1 + e^{-2} + e^{-4})$.

### Ex 17.20 — Quatre activations de scikit-learn sur les lunes et les spirales 📦
**Réponses** : a) **0,6389** (la moyenne de l'identité sur les spirales) ; b) **relu** ; c) **tanh** ; d) **−0,1556** (0,8367 − 0,9922).
**Démarche** : une boucle sur les cinq graines, un `MLPClassifier((16,), activation=..., solver="lbfgs", max_iter=3000, random_state=seed)` neuf à chaque tour, `fit_quietly`, `score` sur le test, puis la moyenne. Sur les lunes : identité 0,817, sigmoïde 0,898, tanh 0,907, ReLU 0,929. Sur les spirales : identité 0,639, sigmoïde 0,853, tanh 0,992, ReLU 0,837.
**Dans tes notes** : le classement change d'un problème à l'autre. Avec 16 neurones, une ReLU n'a que 16 coudes pour approcher une spirale ; 16 courbes tanh s'additionnent en une frontière lisse, qui suit mieux les deux bras. Les écarts-types entre graines (ReLU 0,048 et sigmoïde 0,175 sur les spirales, tanh 0,010) montrent qu'une comparaison sur une seule graine peut s'inverser : il faut répéter, comme au ch. 8.
**Erreurs fréquentes** : réutiliser le même modèle d'une graine à l'autre (il repart de ses poids appris) ; garder `adam` par défaut (200 itérations ne suffisent pas, et le classement devient celui de la convergence, pas des activations) ; comparer les accuracies d'entraînement ; répondre b) et c) avant d'avoir le tableau.
**Variante** : avec 64 neurones cachés au lieu de 16, ReLU rattrape presque tanh sur les spirales (**0,982** contre **0,994**), alors que la sigmoïde s'effondre au niveau de l'identité (**0,638**) : la capacité et l'optimisation comptent autant que l'activation.

### Ex 17.21 — Diagnostiquer la saturation sur des histogrammes de pré-activations 📈
**Réponses** : a) **Q** ; b) **S** ; c) **[0,2069 ; 0,0268 ; 0,0909 ; 0,1952]** ; d) **0,2518**.
**Démarche** : Q est centrée en 4 : presque tous ses $z$ sont sur le plateau du haut, et sa pente moyenne, 0,027, est huit fois plus faible que celle de P. R est très large (écart-type 4) : un quart de ses valeurs sont dans la zone rose, mais plus de la moitié restent dans $[-3, 3]$, où la pente est forte ; sa pente moyenne, 0,091, est plus de trois fois celle de Q. S est étroite autour de $-1$ : la sigmoïde y est presque une droite, de pente $\sigma'(-1) \approx 0{,}197$. `saturation_21` rend `slope.mean()` et `np.mean(slope < 0.01)`.
**Dans tes notes** : R a un peu moins de valeurs dans la zone rose que Q (25 % contre 28 %), et sa pente moyenne est pourtant plus de trois fois plus grande : Q n'a presque **aucune** valeur près de 0. Q évoque des biais trop grands ou des entrées non centrées ; R, des poids trop grands ; S, des poids très petits et un biais négatif ; P, une bonne initialisation sur des entrées standardisées.
**Erreurs fréquentes** : juger la saturation à la largeur de la distribution seulement ; utiliser $\sigma$ au lieu de $\sigma'$ dans `saturation_21` ; calculer la part des $|z| > 4{,}6$ (presque la même chose) au lieu de la part des pentes sous 0,01 : la vérification demande les pentes.
**Variante** : une couche de pré-activations $\mathcal{N}(2, 1)$ a une pente moyenne d'environ **0,116** : moins saturée que Q, mais deux fois moins « vivante » que P.

### Ex 17.22 — Une batterie de tests paramétrés pour toutes les activations 🛠️
**Réponse** : la batterie de `05_solutions.ipynb` (cinq tests, quatre paramétrés, 25 cas) passe sur `act_ok` et attrape les cinq versions buggées.
**Démarche** : un test par propriété du contrat, paramétré sur les quatre noms : la pente numérique centrée loin du coude de ReLU attrape `act_bug_3` (la dérivée de tanh prise en sa sortie) ; une fonction croissante attrape `act_bug_2` (qui rend $\sigma(-z)$) ; des valeurs finies pour $\pm 1\ 000$ sous `np.errstate(over="raise", ...)` attrapent `act_bug_4` (la softplus naïve) ; une entrée intacte, pour chaque fonction et chaque dérivée (deux `parametrize` empilés), attrape `act_bug_5` (qui retourne $z$ en place) ; la convention $\mathrm{ReLU}'(0) = 0$ attrape `act_bug_1`.
**Dans tes notes** : en trois points ordinaires ($-1$, 0, 2), `act_bug_1` passe si l'on ne regarde pas la dérivée en 0, `act_bug_4` passe (pas de grande valeur), `act_bug_5` passe (il rend les bonnes valeurs) ; `act_bug_2` est attrapé par une comparaison de valeurs, mais pas par la propriété $\sigma(-z) = 1 - \sigma(z)$, qu'il vérifie.
**Erreurs fréquentes** : un test qui échoue aussi sur la version juste (une pente numérique calculée **sur** le coude de ReLU) ; une propriété vraie pour la version buggée (la symétrie de la sigmoïde) ; des tests qui utilisent des variables du notebook (pytest les exécute dans un fichier à part) ; des tests sans `parametrize`.
**Variante** : une version qui rend $\sigma(z)(1 + \sigma(z))$ comme dérivée de la sigmoïde serait attrapée par **le test de pente numérique, dans son seul cas `[sigmoid]`** (la dérivée de la softplus appelle `sigmoid`, pas `sigmoid_derivative`), mais pas par les tests de valeurs finies ni d'entrée intacte.

### Ex 17.23 — Produit des dérivées sur 10 couches : sigmoïde, tanh, ReLU, GELU 🔬
**Réponse** : la sigmoïde divise le gradient par environ deux millions ($4{,}9 \times 10^{-7}$) ; tanh le garde à 0,27 ; ReLU avec He à 0,96 ; GELU avec He à 0,70.
**Démarche** : `slopes_23` fait la passe avant ($\mathbf{z} = \mathbf{a}\mathbf{W}$, $\mathbf{a} = f(\mathbf{z})$) et garde $f'(\mathbf{z})$ à chaque couche. Les pentes moyennes : 0,21 à 0,24 pour la sigmoïde (jamais plus de 1/4, produit $4{,}4 \times 10^{-7}$) ; 0,61 à 0,95 pour tanh, de plus en plus proches de 1 car ses activations restent près de 0 (produit 0,21) ; environ 0,5 pour ReLU et GELU (produit $9 \times 10^{-4}$).
**Dans tes notes** : le gradient s'évanouit avec la sigmoïde. Pour ReLU, le produit des pentes moyennes est petit parce que la moitié des neurones sont inactifs, mais l'initialisation de He double la variance des poids, et chaque $\mathbf{W}^\top$ compense ce facteur 1/2 : le gradient arrive presque intact. Avec Glorot (`gain = 1`), le rapport tombe à **0,03** environ.
**Erreurs fréquentes** : prendre la dérivée en $\mathbf{a}$ au lieu de $\mathbf{z}$ ; rendre les moyennes au lieu des tableaux ; conclure du seul produit des pentes moyennes que ReLU fait s'évanouir le gradient.
**Variante** : avec He (`gain = 2`) pour tanh, le rapport monte à **1,09** ; avec `gain = 4` pour la sigmoïde, il reste minuscule (**$1{,}2 \times 10^{-4}$**) : aucune initialisation ne compense une pente maximale de 1/4.

### Ex 17.24 — Défi spirales : au moins 97 % avec au plus 2 000 paramètres 🏆
**Réponse** : une standardisation suivie d'un MLP tanh 24-24 entraîné par `lbfgs` avec `alpha = 0.1` (697 paramètres) obtient 0,970 en validation croisée, **0,990** sur le test caché et **0,987** en moyenne sur les quatre autres tirages (spirales de 3 tours) : défi réussi, palier 🌟 atteint.
**Démarche** : partir du résultat de 📦 17.20 (tanh et `lbfgs` sur des spirales), choisir une taille sous la limite ($2 \times 24 + 24 + 24 \times 24 + 24 + 24 + 1 = 697$ paramètres), puis régler `alpha` par validation croisée à 5 folds sur `X_24` seulement. Une fois le solveur `lbfgs` choisi (sans convergence, rien ne marche), le réglage décisif est la **régularisation** : avec `alpha` par défaut ($10^{-4}$), le réseau atteint une accuracy de 1 sur l'entraînement mais 0,88 en validation croisée (0,93 sur le test caché : défi manqué) ; avec `alpha = 0.1`, il atteint 0,97.
**Dans tes notes** : le `MLPClassifier()` par défaut (ReLU, 100 neurones, `adam`, 200 itérations) n'obtient qu'environ 0,55 en validation croisée : il n'a pas convergé sur des entrées aussi petites. L'ordre des réglages, du plus important au moins important : le solveur (ou le nombre d'itérations), `alpha`, puis l'activation et la taille.
**Erreurs fréquentes** : choisir les réglages en regardant le test caché ; un modèle déjà entraîné rendu par `build_24` ; dépasser 2 000 paramètres avec trois couches de 32 ; confondre le nombre de paramètres et le nombre de neurones.
**Variante** : une ReLU 24-24 avec standardisation et `alpha = 0.1` obtient **0,961** en moyenne sur le test caché et les quatre autres tirages (de 0,89 à 0,99 selon le tirage : juste sous le seuil) ; sans standardisation (même `alpha`), elle tombe à 0,73 en moyenne.
