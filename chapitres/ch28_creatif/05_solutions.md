# 28 · Applications créatives — solutions

> Lis une solution **après** avoir vraiment essayé (règle des 15 minutes, puis les indices de `04_indices.md`). Pour chaque exercice : la réponse, la démarche (le *pourquoi*), les erreurs fréquentes et une variante pour aller plus loin. Les réponses courtes des quiz, des rappels et des exercices ✏️ 28.1, 28.2 et 28.4 se vérifient aussi dans la partie 0 du notebook ; les exercices du notebook sont résolus et exécutés dans `05_solutions.ipynb` (démarches plus bas).

**Sommaire** : [🧠 Quiz](#quiz) · [🔁 Rappels](#rappels) · [✏️ ∂ 🧮 Papier-crayon](#papier) · [🗣️ ⚖️ 📄 Réflexion](#reflexion) · [💼 Entretien](#entretien) · [Notebook](#notebook)

<a id="quiz"></a>

## 🧠 Quiz

### 28.Q1 — Pourquoi partir d'un réseau pré-entraîné comme VGG16
a) **Faux** : le réseau est gelé ; seuls les pixels de l'image changent. b) **16** : 13 convolutions et 3 couches denses (les poolings n'ont pas de poids). c) **B** : ses filtres, appris sur plus d'un million de photos, détectent déjà des motifs très variés ; on s'en sert comme d'un instrument de mesure. d) **B** : 1,28 million d'images d'entraînement ; le « demi-million » qui circule est faux, et 14 millions est la taille de toute la base ImageNet. e) **1 000**.
**À retenir** : on emprunte à un réseau pré-entraîné ses détecteurs de motifs ; on n'y touche pas.

### 28.Q2 — Montée de gradient sur l'entrée, poids gelés
a) **B** : les pixels. b) **Vrai** : $\nabla(-a) = -\nabla a$, donc un pas de descente sur $-a$ est un pas de montée sur $a$ ; c'est ainsi qu'on l'écrit avec un optimiseur PyTorch. c) **A** : un bruit ; une image noire allumerait peu de filtres, et une ReLU éteinte ne laisse pas passer de gradient. d) **B** : l'optimiseur ne reçoit que l'image. e) **Vrai** : geler les poids supprime leur gradient, pas celui des tenseurs qui demandent `requires_grad=True`, comme l'image.
**À retenir** : l'image est le seul paramètre ; `Adam([x])`, réseau gelé et en `eval()`.

### 28.Q3 — Visualiser une couche entière, pondérer ses filtres
a) **B**. b) **A** : rayures, couleurs, textures fines ; les parties d'objets viennent plus profond. c) **Vrai** : augmenter $-a_i$, c'est faire baisser $a_i$. d) **512**. e) **28** : trois poolings avant le bloc 4, $224 / 2^3$.
**À retenir** : la visualisation d'une couche additionne les activations de ses filtres, éventuellement pondérées ; la profondeur fait passer des traits aux formes.

### 28.Q4 — Deep dream : ce qui change par rapport à la visualisation d'une couche
a) **« AB »** : une photo au départ et plusieurs couches pondérées ; les poids du réseau ne changent jamais (C), et le rêve fait **monter** les activations, comme la visualisation (D). b) **Vrai**. c) **A** : *inceptionism*, du nom du réseau GoogLeNet (Inception) utilisé par Google. d) **C** : un masque sur le gradient (ou sur l'activation) limite le rêve à une zone. e) **Faux** : la visualisation et le rêve font **monter** une activation ; le transfert de style fait **baisser** des écarts à des cibles.
**À retenir** : deep dream = visualisation de plusieurs couches pondérées, à partir d'une photo (et, dans la version de Google, à plusieurs échelles).

### 28.Q5 — Des yeux partout : l'écho des données d'entraînement
a) **C**. b) **Faux** : plus d'une centaine des 1 000 classes d'ImageNet-1k sont des races de chiens, plus d'un dixième. c) **B** : un réseau ne rêve que de ce qu'il a appris. d) **B** : les couches profondes détectent des parties d'objets ; les couches précoces, des traits et des textures. e) **Vrai**.
**À retenir** : ce qu'un réseau « voit » dans une image renseigne autant sur ses données que sur l'image.

### 28.Q6 — Image de base, référence de style, image générée : que minimise-t-on ?
a) **C** : l'image générée ; la photo et le tableau ne servent qu'à calculer les cibles, et le réseau est gelé. b) **A**. c) **B**. d) **Faux** : contrairement au discriminateur d'un GAN, VGG16 est fixé à l'avance. e) **1** : seule l'image générée passe dans le réseau à chaque pas ; les activations de la photo et les matrices de Gram du tableau ont été calculées une fois.
**À retenir** : trois images, une seule variable ; les deux autres fournissent des cibles calculées une fois.

### 28.Q7 — Ce que la matrice de Gram retient et ce qu'elle oublie
a) **A** : $C \times C$, une ligne et une colonne par filtre. b) **B**. c) **Vrai** : chaque coefficient est une somme sur les positions, que l'on peut parcourir dans n'importe quel ordre (∂ 28.3). d) **B** : $G_{ii} = \frac{1}{CHW}\sum_k F_{ik}^2$, la moyenne des carrés divisée par $C$. e) **Faux** : Li et coll. (2017) montrent qu'égaler les matrices de Gram revient à minimiser une MMD à noyau polynomial du second degré entre les distributions de features : c'est une mesure connue.
**À retenir** : la matrice de Gram garde l'énergie de chaque filtre et leurs co-activations ; elle oublie où elles ont lieu.

### 28.Q8 — Loss de contenu : couches précoces ou profondes ?
a) **A** : une couche précoce garde presque toute l'information des pixels. b) **B** : la structure et les objets restent, les couleurs et les détails fins se perdent. c) **C** : bloc 1, conv 2 impose presque les pixels ; bloc 5, conv 2 (le choix du code de Chollet) ne garde que la disposition, et « toutes les couches » est un choix de couches de style. d) **Faux** : Gatys et coll. prennent `conv4_2`, une couche profonde. e) **B**.
**À retenir** : plus la couche de contenu est profonde, plus le style a de place ; une couche de contenu du premier bloc est un choix inhabituel.

### 28.Q9 — Loss de style, poids relatifs et variation totale
a) **B** : plusieurs couches ; chacune capte des motifs de la taille de son champ récepteur, et leur somme mêle les échelles. b) **40** : $1 / 0{,}025$. c) **C**. d) **Vrai** : changer la normalisation de la matrice de Gram multiplie la loss de style par un facteur qui peut dépasser $10^{10}$ (✏️ 28.4 g) ; les poids se règlent pour **un** code donné. e) **Faux** : c'est l'inverse ; partir de la photo de contenu converge plus vite, car le contenu est déjà juste et il ne reste qu'à y faire passer le style.
**À retenir** : des poids ne se comparent qu'à normalisation égale ; on règle en regardant la valeur de chaque terme.

### 28.Q10 — Générer du texte mot à mot : ce qu'implique « le mot le plus probable »
a) **A** : c'est la définition du glouton. b) **Faux** : le glouton est déterministe ; même début, même suite. c) **B** : des répétitions et des boucles ; un modèle mot à mot ne peut pas sortir un mot hors de son vocabulaire. d) **Faux** : la couche de sortie a exactement un neurone par mot du vocabulaire (les mots rares deviennent souvent `<unk>`). e) **A** : diviser par $T < 1$ agrandit les écarts entre logits, donc la softmax se concentre sur les plus grands.
**À retenir** : le glouton est déterministe et tourne en boucle ; on échantillonne, avec une température, un top-k ou un top-p.

<a id="rappels"></a>

## 🔁 Rappels

### 28.R1 — Ch. 27 : un réseau qui sert de loss (le discriminateur)
a) **A** : le générateur ne voit jamais de vraie image ; il apprend par le gradient qui traverse le discriminateur. b) **B**. c) **Vrai**. d) **B** : chez Gatys, on optimise les pixels d'une image ; le transfert rapide de Johnson et coll. entraîne, lui, un réseau générateur. e) **B** : une loss perceptuelle ; une loss adversariale vient d'un discriminateur qui s'entraîne en même temps.
**À retenir** : dans un GAN comme dans le transfert de style, un réseau dérivable sert de critère ; dans le premier il apprend, dans le second il est gelé.

### 28.R2 — Ch. 25 : mélange de contenu contre mélange de représentations
a) **B** : la moyenne de deux images superpose leurs traits, chacun à moitié d'intensité. b) **A** : le décodeur d'un VAE rend une image qui ressemble aux données, même entre deux codes. c) **Vrai**. d) **1** : $0{,}75 \times 0 + 0{,}25 \times 4$. e) **Faux** : $\frac{1}{4}(F_1 + F_2)(F_1 + F_2)^\top = \frac{1}{4}(F_1F_1^\top + F_2F_2^\top + F_1F_2^\top + F_2F_1^\top)$ ; les termes croisés font la différence avec la moyenne $\frac{1}{2}(F_1F_1^\top + F_2F_2^\top)$.
**À retenir** : mélanger des représentations n'est pas mélanger des pixels ; et une statistique quadratique ne se mélange pas linéairement.

### 28.R3 — Ch. 21 : champ récepteur et hiérarchie des filtres de VGG16
a) **5**. b) **7** : chaque convolution 3 × 3 de stride 1 ajoute 2 pixels au côté du champ récepteur. c) **Vrai**. d) **1** : $32 / 2^5$. e) **36 928** : $64 \times 64 \times 3 \times 3 + 64$.
**À retenir** : les poolings divisent le côté par 2, les convolutions 3 × 3 élargissent le champ récepteur de 2 ; c'est pourquoi les couches profondes voient des motifs plus grands.

<a id="papier"></a>

## ✏️ ∂ 🧮 Papier-crayon

### Ex 28.1 — Tailles des activations et des matrices de Gram le long de VGG16 ✏️
**Réponse** : a) **3 211 264** ; b) **401 408** ; c) **262 144** ; d) **784** ; e) **131 328** ; f) **8** ; g) **Faux**.
**Démarche** : les convolutions gardent la taille, chaque pooling la divise par 2 : les cartes mesurent 224, 112, 56, 28 et 14 pixels de côté dans les blocs 1 à 5. a) $64 \times 224^2$. b) $512 \times 28^2$. c) $512^2$. d) $\frac{64 \times 224^2}{64^2} = \frac{224^2}{64} = 784$ : la matrice de Gram de la première couche est 784 fois plus petite que l'activation qu'elle résume. e) $\frac{512 \times 513}{2}$ : la diagonale et un seul des deux triangles. f) $128 / 2^4$. g) La matrice est $C \times C$ quelle que soit la taille des cartes. Dans ta copie : la loss de style compare deux matrices $C \times C$, qui ont la même taille même si les images diffèrent (la normalisation par $HW$ rend aussi leurs valeurs comparables) ; la loss de contenu compare les activations case par case, donc la photo de contenu et l'image générée doivent avoir la même taille.
**Erreurs fréquentes** : compter quatre poolings avant le bloc 4 (on trouve 14 au lieu de 28) ; oublier les canaux ; croire que la matrice de Gram dépend de la taille de l'image.
**Variante** : pour une entrée de 192 × 192, la couche bloc 3, conv 1 a des cartes de $192 / 4 = 48$ pixels de côté, soit $256 \times 48^2 = 589\ 824$ valeurs ; sa matrice de Gram garde $256^2 = 65\ 536$ coefficients.

### Ex 28.2 — Une matrice de Gram à la main ✏️
**Réponse** : a) **3** ; b) **11** ; c) **1** ; d) **0,917** ; e) **6,917** ; f) **0,369** ; g) **Vrai**.
$$F F^\top = \begin{pmatrix} 6 & 3 & 12 \cr 3 & 11 & 6 \cr 12 & 6 & 24 \end{pmatrix}, \qquad G = \frac{1}{12} F F^\top = \begin{pmatrix} 0{,}5 & 0{,}25 & 1 \cr 0{,}25 & 0{,}917 & 0{,}5 \cr 1 & 0{,}5 & 2 \end{pmatrix}$$
**Démarche** : a) $(1, 0, 2, 1) \cdot (0, 3, 1, 1) = 0 + 0 + 2 + 1$. b) $0 + 9 + 1 + 1$. c) $\frac{(1, 0, 2, 1) \cdot (2, 0, 4, 2)}{12} = \frac{12}{12}$. d) $\frac{11}{12}$. e) La somme des neuf coefficients de $G$ : $\frac{83}{12}$. f) $\frac{3}{\sqrt{6 \times 11}} = \frac{3}{8{,}124}$ (la normalisation se simplifie). g) Retourner chaque carte de gauche à droite permute les positions de la même façon pour les trois filtres. Dans ta copie : la similarité cosinus des filtres 1 et 3 vaut **1**, car la ligne 3 vaut exactement 2 fois la ligne 1 : les deux filtres s'allument aux mêmes endroits, dans les mêmes proportions. Les coefficients dépassent 10 parce que la matrice n'est pas normalisée : la somme porte sur les 64 cases de deux cartes de 8 × 8, et même des produits petits finissent par faire beaucoup.
**Erreurs fréquentes** : normaliser par $HW = 4$ au lieu de $CHW = 12$ (ou ne pas normaliser) ; faire la somme d'une ligne au lieu de la somme de ses carrés pour un coefficient diagonal ; oublier, dans e), que chaque coefficient hors diagonale apparaît deux fois.
**Variante** : avec deux filtres, on trouve (division par 8 pour $G$) une similarité cosinus de $\frac{4}{6} \approx 0{,}667$ :

$$F = \begin{pmatrix} 2 & 0 & 1 & 1 \cr 1 & 1 & 0 & 2 \end{pmatrix}, \qquad F F^\top = \begin{pmatrix} 6 & 4 \cr 4 & 6 \end{pmatrix}, \qquad G = \begin{pmatrix} 0{,}75 & 0{,}5 \cr 0{,}5 & 0{,}75 \end{pmatrix}.$$

### Ex 28.3 — Mélanger les positions ne change pas la matrice de Gram ∂
**Réponse** : la matrice de Gram ne voit que des sommes sur les positions ; elle est invariante par toute permutation des positions commune à tous les canaux (et même par toute transformation orthogonale de l'espace des positions), mais pas par une permutation d'un seul canal ; sa diagonale vaut $\frac{1}{C}(\mu_i^2 + \sigma_i^2)$.
**Démarche** :
1. La colonne $k$ de $FP$ vaut $\sum_m F_{:, m} P_{mk}$ ; comme la colonne $k$ de $P$ a un seul 1, en ligne $\pi(k)$, c'est la colonne $\pi(k)$ de $F$ : $FP$ réordonne les colonnes de $F$, donc les positions. $(PP^\top)_ {ij} = \sum_k P_{ik} P_{jk}$ : pour $i = j$, la ligne $i$ a un seul 1, d'où 1 ; pour $i \ne j$, les 1 des lignes $i$ et $j$ sont dans des colonnes différentes (une colonne n'a qu'un 1), d'où 0. Donc $PP^\top = I$.
2. $G(FP) = \frac{1}{CN} (FP)(FP)^\top = \frac{1}{CN} F P P^\top F^\top = \frac{1}{CN} F F^\top = G(F)$, avec $(AB)^\top = B^\top A^\top$.
3. Oui : le calcul du point 2 n'utilise que $QQ^\top = I$. Mais une matrice orthogonale quelconque **mélange** les valeurs (une rotation de l'espace des positions) : les nouvelles « activations » peuvent devenir négatives, ce qu'aucune ReLU ne produit. La matrice de Gram ne fait pas la différence : elle ne voit que les produits scalaires entre lignes.
4. Les deux filtres s'allument à la première position :

   $$F = \begin{pmatrix} 1 & 0 \cr 1 & 0 \end{pmatrix}, \qquad F F^\top = \begin{pmatrix} 1 & 1 \cr 1 & 1 \end{pmatrix}.$$

   En permutant le seul canal 2 :

   $$F' = \begin{pmatrix} 1 & 0 \cr 0 & 1 \end{pmatrix}, \qquad F' F'^\top = I.$$

   Le coefficient croisé passe de 1 à 0. Les co-activations dépendent de l'**alignement** des canaux, que la loss de style impose.
5. $C \cdot G_{ii} = \frac{1}{N}\sum_k F_{ik}^2$, la moyenne des carrés, qui vaut $\mu_i^2 + \sigma_i^2$ (la variance est la moyenne des carrés moins le carré de la moyenne, ch. 2). La matrice $G$ seule ne donne pas $\mu_i$ : le canal constant $(1, 1)$ ($\mu = 1$, $\sigma = 0$) et le canal $(0, \sqrt{2})$ ($\mu = \sigma = \frac{\sqrt{2}}{2}$) ont la même moyenne des carrés, 1. (Une matrice de Gram « centrée », calculée après avoir retranché les moyennes, donnerait les covariances ; AdaIN aligne directement $\mu_i$ et $\sigma_i$, 🔬 28.25.)
6. La loss de style impose des **statistiques d'ordre 2** des features : l'énergie de chaque filtre et leurs co-activations, moyennées sur toute l'image. Elle laisse libre la **disposition** : les touches de *La Nuit étoilée* peuvent se placer n'importe où, c'est la loss de contenu qui les organise selon la photo. Les tables à trois filtres, $T_{ijl} = \frac{1}{N}\sum_k F_{ik} F_{jk} F_{lk}$, sont des statistiques d'ordre 3, elles aussi invariantes par permutation des positions (même raisonnement : une somme sur $k$) ; elles captureraient des asymétries que l'ordre 2 ignore, pour un coût en $C^3$.
**Erreurs fréquentes** : écrire $(FP)^\top = F^\top P^\top$ (l'ordre s'inverse) ; croire que la matrice de Gram est invariante par toute transformation des cartes (une permutation d'un seul canal la change) ; confondre $G_{ii}$ et la variance.
**Variante** : un retournement de l'image entière (miroir) ne permute pas exactement les positions des cartes d'activation, car les filtres ne sont pas symétriques : la matrice de Gram d'une photo et de son miroir est **proche**, mais pas égale ; seule une permutation des positions **des cartes elles-mêmes** la laisse exactement inchangée.

### Ex 28.4 — Losses de contenu, de style et de variation totale sur un mini-exemple ✏️
**Réponse** : a) **5** ; b) **1,25** ; c) **0,5** ; d) **0,75** ; e) **14** ; f) **0,8764** ; g) **12**.
**Démarche** : a) Écarts $(0, 2, -1, 0)$, carrés $0 + 4 + 1 + 0$. b) $5 / 4$. c) Le produit, puis sa division par $CHW = 2 \times 2 = 4$ :

$$F(\mathbf{x}) F(\mathbf{x})^\top = \begin{pmatrix} 2 & 2 \cr 2 & 4 \end{pmatrix}, \qquad G(\mathbf{x}) = \begin{pmatrix} 0{,}5 & 0{,}5 \cr 0{,}5 & 1 \end{pmatrix}.$$

d) La cible et l'écart :

$$G(\mathbf{s}) = \frac{1}{4}\begin{pmatrix} 4 & 0 \cr 0 & 4 \end{pmatrix} = I, \qquad G(\mathbf{x}) - G(\mathbf{s}) = \begin{pmatrix} -0{,}5 & 0{,}5 \cr 0{,}5 & 0 \end{pmatrix}.$$

Le carré de la norme de l'écart vaut $0{,}25 \times 3 = 0{,}75$. e) Écarts verticaux $(1, 0, 1)$ puis $(-1, 0, 2)$ : carrés $1 + 0 + 1 + 1 + 0 + 4 = 7$ ; horizontaux $(1, -1)$, $(0, 0)$, $(1, 2)$ : $1 + 1 + 0 + 0 + 1 + 4 = 7$ ; total 14 (avec des valeurs absolues, on trouverait 10 : l'écart de 2 fait la différence). f) $0{,}025 \times 5 + 0{,}75 + 10^{-4} \times 14 = 0{,}125 + 0{,}75 + 0{,}0014$. g) Sans la division par 4, l'écart est 4 fois plus grand, son carré 16 fois : $16 \times 0{,}75 = 12$. Dans ta copie : le **style** domine (0,75 sur 0,876, 86 %), alors même que l'écart de contenu (5) est bien plus grand que celui du style ; c'est le rôle de $\alpha$ et $\beta$. Pour une couche de 512 canaux de 28 × 28, $CHW = 401\ 408$ : oublier la normalisation multiplie la loss de style par $401\ 408^2 \approx 1{,}6 \times 10^{11}$, et le réglage $\alpha = 0{,}025$, $\beta = 1$ revient à ignorer complètement le contenu.
**Erreurs fréquentes** : additionner les écarts sans les élever au carré ; oublier une direction dans la variation totale ; prendre la racine de la somme (la norme, au lieu de son carré) ; normaliser la matrice de Gram de la référence et pas celle de l'image générée.
**Variante** : avec $F(\mathbf{x}) = (0, 1, 1, 1)$ pour le contenu, $L_c = 1 + 0 + 1 + 0 = 2$ (et `F.mse_loss` vaut 0,5) ; pour le style :

$$F(\mathbf{x}) = \begin{pmatrix} 1 & 0 \cr 1 & 1 \end{pmatrix}, \qquad G(\mathbf{x}) = \begin{pmatrix} 0{,}25 & 0{,}25 \cr 0{,}25 & 0{,}5 \end{pmatrix},$$

d'où $L_s = 0{,}5625 + 2 \times 0{,}0625 + 0{,}25 = 0{,}9375$.

### Ex 28.5 — Le gradient de la loss de style ∂
**Réponse** : $\frac{\partial}{\partial F} \lVert F F^\top - S \rVert_F^2 = 4 \cdot (F F^\top - S) \cdot F$ ; avec la normalisation, $\frac{\partial L_s}{\partial F} = \frac{4}{N'}\bigl(G(\mathbf{x}) - G(\mathbf{s})\bigr) F$ ; sur l'Ex 28.4 :

$$\begin{pmatrix} -0{,}5 & 0{,}5 \cr 0{,}5 & 0{,}5 \end{pmatrix}.$$
**Démarche** :
1. $\frac{\partial F_{ik}}{\partial F_{ab}} = \delta_{ia}\delta_{kb}$, donc $\frac{\partial}{\partial F_{ab}} \sum_k F_{ik} F_{jk} = \sum_k (\delta_{ia}\delta_{kb} F_{jk} + F_{ik}\delta_{ja}\delta_{kb}) = \delta_{ia} F_{jb} + \delta_{ja} F_{ib}$.
2. $E = \sum_{i,j} D_{ij}^2$ donne $\frac{\partial E}{\partial F_{ab}} = \sum_{i,j} 2 D_{ij} \cdot (\delta_{ia} F_{jb} + \delta_{ja} F_{ib}) = 2 \sum_j D_{aj} F_{jb} + 2 \sum_i D_{ia} F_{ib} = 2(DF)_ {ab} + 2(D^\top F)_ {ab}$. $F F^\top$ est symétrique ; si $S$ l'est aussi, $D^\top = D$, et l'on obtient $4(DF)_ {ab}$. C'est le seul endroit où la symétrie de $S$ sert (une matrice de Gram cible l'est toujours).
3. $L_s = \bigl\lVert \frac{1}{N'} F F^\top - G(\mathbf{s}) \bigr\rVert_F^2 = \frac{1}{N'^2} \bigl\lVert F F^\top - N' G(\mathbf{s}) \bigr\rVert_F^2$, donc $\frac{\partial L_s}{\partial F} = \frac{4}{N'^2}\bigl(F F^\top - N' G(\mathbf{s})\bigr) F = \frac{4}{N'}\bigl(G(\mathbf{x}) - G(\mathbf{s})\bigr) F$.
4. Avec $N' = 4$ (autograd donne la même matrice) :

   $$\frac{4}{4} \begin{pmatrix} -0{,}5 & 0{,}5 \cr 0{,}5 & 0 \end{pmatrix} \begin{pmatrix} 1 & 1 \cr 0 & 2 \end{pmatrix} = \begin{pmatrix} -0{,}5 & 0{,}5 \cr 0{,}5 & 0{,}5 \end{pmatrix}.$$
5. Si $F = 0$, le gradient est nul : la loss de style ne peut rien faire naître d'une couche entièrement éteinte. Derrière une ReLU, une activation nulle vient d'une pré-activation négative ou nulle, où la dérivée de la ReLU vaut 0 : le gradient de ce neurone ne redescend pas vers les pixels. Une image uniforme donne des cartes constantes, et les détecteurs de bords et de textures, qui répondent à des variations, y restent éteints ou presque ; un bruit, ou la photo de contenu, allume dès le départ beaucoup de filtres, avec des valeurs variées. (La loss de contenu, elle, garde un gradient : l'argument porte sur le style.)
6. Par la règle de la chaîne à travers le réseau gelé : $\frac{\partial L_s}{\partial \mathbf{x}} = \sum_\ell \bigl(\frac{\partial F^\ell}{\partial \mathbf{x}}\bigr)^\top \frac{\partial L_s}{\partial F^\ell}$, que la rétropropagation calcule couche par couche ; dans le notebook, c'est `loss.backward()` qui le fait, et le résultat arrive dans `x.grad`.
**Erreurs fréquentes** : oublier l'un des deux termes de la dérivée du produit (on trouve $2DF$ au lieu de $4DF$) ; oublier le facteur $\frac{1}{N'}$ qui sort de la normalisation (le gradient est alors $N'$ fois trop grand) ; confondre $DF$ et $FD$ (les tailles ne collent pas : $D$ est $C \times C$, $F$ est $C \times N$).
**Variante** : avec la même cible $G(\mathbf{s}) = I$, l'écart $D$ et le gradient $DF$ valent

$$F(\mathbf{x}) = \begin{pmatrix} 1 & 0 \cr 1 & 1 \end{pmatrix}, \qquad D = \begin{pmatrix} -0{,}75 & 0{,}25 \cr 0{,}25 & -0{,}5 \end{pmatrix}, \qquad DF = \begin{pmatrix} -0{,}5 & 0{,}25 \cr -0{,}25 & -0{,}5 \end{pmatrix}.$$

### Ex 28.6 — Combien coûte un transfert de style sur CPU ? 🧮
**Réponse** : environ **4,6 minutes** pour 300 pas de VGG16 à 224 × 224, **24 minutes** à 512 × 512, **1 seconde** de calcul pur pour 150 pas de SqueezeNet à 128 × 128 ; les convolutions de VGG16 n'utilisent que **11 %** de ses poids.
**Démarche** :
1. $300 \times 3 \times 15{,}5 \cdot 10^9 \approx 1{,}4 \cdot 10^{13}$ MAC ; à $5 \cdot 10^{10}$ MAC/s, 280 s, soit environ 4,6 minutes.
2. Chaque couche fait le même calcul en chaque pixel de ses cartes, et le nombre de pixels croît comme le carré du côté : $(512 / 224)^2 \approx 5{,}2$, d'où environ 1 450 s, soit 24 minutes.
3. $0{,}35 \cdot 10^9 \times (128 / 224)^2 \approx 1{,}1 \cdot 10^8$ MAC par passe ; $150 \times 3$ passes : $5 \cdot 10^{10}$ MAC, environ 1 s. Le temps mesuré sera plus long : chaque opération de PyTorch a un coût fixe (lancer un noyau, allouer de la mémoire), les petits tenseurs n'atteignent pas la vitesse de pointe du CPU, et les hooks, les matrices de Gram et les mises à jour d'Adam s'ajoutent ; 50 milliards de MAC par seconde est d'ailleurs optimiste pour deux cœurs.
4. $14{,}7 / 138{,}4 \approx 11$ % ; les seuls poids des convolutions pèsent $14{,}7 \cdot 10^6 \times 4 \approx 59$ Mo (56 Mio). On télécharge 553 Mo pour en utiliser 59 : c'est une des raisons de préférer SqueezeNet en mode rapide.
5. $13{,}5 \cdot 10^6 \times 4 \approx 54$ Mo pour les seules sorties des convolutions (davantage avec celles des ReLU et des poolings). La rétropropagation en a besoin : pour dériver une ReLU, il faut savoir où l'entrée était positive ; pour un max-pooling, quel élément était le max ; pour une convolution, le gradient par rapport à son entrée utilise ses poids, et celui par rapport aux poids utilise son entrée. À 512 × 512, il faut multiplier par 5,2.
6. Un pas de Gatys coûte environ 3 passes avant, et il en faut 300 : environ 900 passes, contre une seule. Le réseau rapide est donc environ **900 fois** plus rapide, trois ordres de grandeur, à coût de réseau égal. Le prix : un entraînement préalable, par style, sur des dizaines de milliers de photos, avec les mêmes losses perceptuelles.
**Erreurs fréquentes** : oublier la rétropropagation (compter une passe par pas) ; faire croître le coût comme le côté au lieu de la surface ; oublier que les couches denses de VGG16 ne servent pas.
**Variante** : à 384 × 384, $(384/224)^2 \approx 2{,}94$ : environ 820 s, 14 minutes.

### Ex 28.7 — Vocabulaire de mots et taille de la couche de sortie d'un LSTM 🧮
**Réponse** : environ **2,6 millions** de paramètres, dont **51 %** dans la couche de sortie (1 328 700) ; environ 0,16 mot d'entraînement par paramètre ; un modèle uniforme a une perplexité de 10 300.
**Démarche** :
1. $(128 + 1) \times 10\ 300 = 1\ 328\ 700$.
2. Embedding : $10\ 300 \times 100 = 1\ 030\ 000$. Première couche de LSTM ($d = 100$) : $4 \times 128 \times 228 + 8 \times 128 = 117\ 760$. Seconde ($d = 128$) : $4 \times 128 \times 256 + 1\ 024 = 132\ 096$.
3. Total : $2\ 608\ 556$ ; la couche de sortie en fait $\frac{1\ 328\ 700}{2\ 608\ 556} \approx 51$ %, l'embedding 39 %, les deux LSTM moins de 10 %. Le vocabulaire, pas la « mémoire » du réseau, fait la taille du modèle ; d'où l'intérêt de réduire le vocabulaire, ou de partager les poids de l'embedding et de la sortie (*weight tying*) quand leurs dimensions coïncident.
4. $\frac{427\ 000}{2\ 608\ 556} \approx 0{,}16$ mot par paramètre : le modèle a largement de quoi apprendre le texte par cœur. Il faut une validation tenue à l'écart, du dropout, et se méfier des phrases « presque sensées », qui peuvent être des morceaux recopiés.
5. $(128 + 1) \times 5\ 001 = 645\ 129$ paramètres (5 001 sorties), deux fois moins. Couverture : $\frac{\ln 5\ 000 + 0{,}577}{\ln 10\ 300 + 0{,}577} = \frac{9{,}094}{9{,}817} \approx 0{,}93$ : la moitié des mots du vocabulaire couvre 93 % du texte ; les 7 % restants deviennent `<unk>`.
6. $\ln 10\ 300 \approx 9{,}24$ nats ; perplexité $e^{9{,}24} = 10\ 300$. Une perplexité de 150 : le modèle hésite, en moyenne, comme s'il choisissait uniformément entre 150 mots.
**Erreurs fréquentes** : oublier les biais de la couche de sortie ; compter quatre portes sans le facteur 4 du LSTM ; donner la perplexité en bits ou en logarithme décimal.
**Variante** : avec un vocabulaire de 20 000 mots, la couche de sortie aurait $129 \times 20\ 000 = 2\ 580\ 000$ paramètres, plus que tout le reste du modèle.

<a id="reflexion"></a>

## 🗣️ ⚖️ 📄 Réflexion

### Ex 28.8 — Pourquoi la matrice de Gram capture le style, en cinq lignes 🗣️
**Réponse modèle** : (1) Imagine une centaine de petits détecteurs qui parcourent un tableau : l'un s'allume sur une touche jaune, l'autre sur une courbe, un autre sur un trait sombre. (2) Pour chaque paire de détecteurs, on compte combien de fois ils s'allument **au même endroit** : « touche jaune » et « courbe » ensemble, souvent ; « trait sombre » et « aplat lisse », jamais. (3) Ce tableau de comptes est la matrice de Gram. (4) Il oublie volontairement **où** se trouvent les touches : on ne sait plus s'il y a une église à gauche ou un arbre à droite. (5) C'est justement ce qu'on appelle un style : une manière de peindre qui se retrouve partout sur la toile, quelle que soit la scène.
**Ce qui compte** : des détecteurs de motifs (les filtres) ; des co-occurrences au même endroit, comptées sur toute l'image ; l'oubli de la position, présenté comme une qualité.
**Erreurs fréquentes** : ne parler que des couleurs moyennes (on rate les co-occurrences) ; dire que la matrice garde la place des motifs ; présenter l'oubli de la position comme un défaut ; employer « filtre », « activation » ou « matrice » sans les traduire pour un débutant.
**Variante** : en une phrase pour un chef de projet : « Pour copier un style, on ne regarde pas où sont les choses dans le tableau, mais quels motifs (touches, couleurs, traits) y apparaissent souvent ensemble, et l'on demande à l'image produite d'avoir les mêmes associations. »

### Ex 28.9 — Imiter le style d'un artiste : droit d'auteur, domaine public, consentement ⚖️
**Réponse** :
1. En 2026, dans l'Union européenne, sont dans le domaine public : Van Gogh (depuis 1961), Turner (depuis longtemps), Monet (depuis 1997), Munch et Kandinsky (depuis le 1ᵉʳ janvier 2015). Picasso y entrera le 1ᵉʳ janvier 2044 ; Hopper, en principe, le 1ᵉʳ janvier 2038, mais le statut de *Nighthawks* est discuté (droits américains peut-être non renouvelés, et règle de la durée la plus courte dans l'Union) : dans le doute, on le traite comme protégé. Le tableau de l'auteur du manuel, vivant, est protégé : il faut son accord. (Certains pays ont des règles particulières, et la durée diffère hors de l'Union : aux États-Unis, elle dépend aussi de la date de publication.)
2. Non : selon l'article 14 de la directive 2019/790, quand la durée de protection d'une œuvre d'art visuel a expiré, une reproduction de cette œuvre n'est pas protégée, sauf si elle est elle-même une création originale. Une photo fidèle de *La Nuit étoilée* est donc libre ; vérifier quand même la licence affichée et la créditer.
3. Non : le droit d'auteur protège des **œuvres**, une expression précise, pas un style, une technique ou une idée. Imiter un artiste vivant pose pourtant d'autres questions : la concurrence (des images « à la manière de » vendues moins cher, qui peuvent priver l'artiste de commandes), la confusion du public, l'usage de son nom, son droit moral, et le respect de sa volonté s'il refuse que l'on s'inspire de son travail par une machine. Et les œuvres elles-mêmes, utilisées comme références ou pour entraîner un modèle, sont copiées.
4. L'article 4 autorise les reproductions et extractions d'œuvres licitement accessibles pour la fouille de textes et de données, y compris à des fins commerciales, **sauf** si le titulaire s'y est opposé de manière appropriée, par exemple par des procédés lisibles par machine pour les contenus en ligne (l'*opt-out*). L'article 53 du règlement 2024/1689 impose aux fournisseurs de modèles d'IA à usage général (depuis le 2 août 2025) une politique pour respecter le droit d'auteur de l'Union, qui identifie et respecte ces *opt-out*, et la publication d'un résumé suffisamment détaillé des contenus utilisés pour l'entraînement.
5. Pour chaque image : la photo de contenu (titre, auteur, source, licence) ; l'œuvre de style (titre, artiste, date, statut dans le domaine public, source de la reproduction et sa licence) ; les réglages (réseau et version des poids, couches, $\alpha$, $\beta$, $\lambda$, nombre de pas, optimiseur, taille, graine, point de départ) ; la date et les versions des outils ; la licence choisie pour l'image produite ; et la mention qu'il s'agit d'une image générée.
**Erreurs fréquentes** : dire que « tout ce qui est sur Internet est libre » ; compter les 70 ans à partir de la date du tableau, ou oublier qu'on passe au 1ᵉʳ janvier suivant ; confondre l'œuvre, protégée, et le style, qui ne l'est pas ; croire qu'une photo fidèle d'un tableau libre crée de nouveaux droits ; oublier que l'*opt-out* limite l'exception de fouille de textes et de données ; publier une galerie sans crédits, licences ni réglages.
**Variante** : en quelle année les tableaux de Magritte (peintre belge, mort en 1967) entrent-ils dans le domaine public dans l'Union européenne ? Réponse : $1967 + 70 = 2037$, donc le 1ᵉʳ janvier 2038, comme Hopper ; d'ici là, s'en servir comme référence de style pour une galerie publiée demande l'accord des ayants droit.

### Ex 28.10 — Lire Gatys, Ecker et Bethge (2015), « A Neural Algorithm of Artistic Style » 📄
**Réponse** :
1. VGG-19, dont ils gardent les 16 convolutions et les 5 poolings, sans les couches denses. Ils remplacent le max-pooling par un pooling **moyen**, qui améliore le passage du gradient et donne des images un peu plus agréables selon eux.
2. Le contenu : `conv4_2`. Le style : `conv1_1`, `conv2_1`, `conv3_1`, `conv4_1` et `conv5_1`, chacune de poids $w_\ell = \frac{1}{5}$ (les autres couches ont un poids nul).
3. $L_c = \frac{1}{2}\sum_{i,j} \bigl(F^\ell_{ij} - P^\ell_{ij}\bigr)^2$, où $P^\ell$ est l'activation de la photo ; $G^\ell_{ij} = \sum_k F^\ell_{ik} F^\ell_{jk}$, **non normalisée** ; $E_\ell = \frac{1}{4 N_\ell^2 M_\ell^2}\sum_{i,j}\bigl(G^\ell_{ij} - A^\ell_{ij}\bigr)^2$, où $A^\ell$ est la matrice de Gram du tableau, et $L_s = \sum_\ell w_\ell E_\ell$. $N_\ell$ est le nombre de filtres ($C$ dans la fiche), $M_\ell$ le nombre de positions ($HW$). La fiche divise la matrice de Gram par $CHW = N_\ell M_\ell$ ; au carré, cela fait $\frac{1}{N_\ell^2 M_\ell^2}$ : la même normalisation, au facteur $\frac{1}{4}$ près.
4. $\alpha / \beta = 10^{-3}$ ou $10^{-4}$ pour leurs images. La figure 3 fait varier ce rapport (de $10^{-5}$ à $10^{-2}$, valeurs inscrites au-dessus des colonnes) et le nombre de couches de style (en lignes) : avec un petit rapport, on ne voit presque que la texture du tableau ; avec un grand, la photo domine et le style n'est plus qu'une teinte.
5. D'un bruit blanc, par descente de gradient sur les pixels (la version CVPR 2016 précise L-BFGS). Le notebook part de la photo (plus rapide), prend SqueezeNet, une couche de contenu profonde (`fire6`), quatre couches de style, Adam, et garde les proportions des images.
6. Les reconstructions du contenu, couche par couche, sont presque parfaites dans les premières couches et ne gardent que l'organisation de la scène dans les dernières ; celles du style, avec un nombre croissant de couches, donnent des textures de plus en plus grandes et cohérentes. C'est ce que décrit l'annexe du §28.4 (§28.4.3 et §28.4.4), et ce que trace 🎨 28.22.
7. L'affirmation que le contenu et le style sont **séparables** dans les représentations d'un CNN : les auteurs reconnaissent eux-mêmes qu'on ne peut pas les démêler complètement (on cherche un compromis par $\alpha / \beta$), la « séparation » dépend du choix des couches, et la matrice de Gram mesure une texture, pas tout ce qu'un historien de l'art appelle style (composition, sujet, période). On peut aussi discuter les rapprochements avec la vision biologique, que l'article suggère sans les tester.
**Erreurs fréquentes** : prendre VGG16 pour le réseau de l'article (c'est VGG-19, avec un pooling moyen) ; croire leur matrice de Gram normalisée (le facteur $\frac{1}{4 N_\ell^2 M_\ell^2}$ est dans la loss de style) ; lire le rapport $\alpha / \beta$ à l'envers (plus il est petit, plus le style domine) ; attribuer à l'article une couche de contenu du premier bloc ; tenir la séparation du contenu et du style pour démontrée ; oublier de relier les formules aux exercices ✏️ 28.4 et ∂ 28.5.
**Variante** : pour la couche `conv5_1` de VGG-19 et une image de 512 × 512, que valent $N_\ell$, $M_\ell$ et la taille de la matrice de Gram ? Réponse : 512 filtres ; après quatre poolings, des cartes de 32 × 32, donc $M_\ell = 1\ 024$ ; une matrice de Gram de 512 × 512, qui ne dépend pas de la taille de l'image (seul $M_\ell$ en dépend).

<a id="entretien"></a>

## 💼 Entretien

### 28.E1 — Comment visualiser ce qu'a appris un CNN ?
**Réponse modèle en 60 secondes** : « Il y a trois familles. D'abord regarder directement : les poids de la première couche, qui ressemblent à des détecteurs de bords et de couleurs, et les cartes d'activation d'une image réelle, récupérées avec des hooks. Ensuite la maximisation d'activation : on gèle le réseau et on fait une montée de gradient sur l'image d'entrée pour trouver ce qui excite un filtre ou une classe ; sans régularisation, on obtient du bruit à haute fréquence, donc on ajoute des décalages aléatoires, du flou, plusieurs échelles. Enfin les cartes d'attribution, pour expliquer une décision : la saillance par le gradient, Grad-CAM, qui pondère les cartes d'une couche profonde par le gradient du score. Je compléterais par les images du dataset qui activent le plus un filtre. Les limites : une belle image n'est pas une explication, un neurone répond souvent à plusieurs concepts, et certaines cartes d'attribution changent à peine quand on randomise les poids : il faut les tester. »
**Ce qui compte** : distinguer comprendre un filtre (maximisation) et expliquer une prédiction (attribution) ; citer la régularisation ; être honnête sur les limites.
**Relances possibles** : « Pourquoi la montée de gradient brute donne-t-elle du bruit ? » (le gradient trouve plus facilement des motifs de quelques pixels, de haute fréquence, qui excitent fortement le filtre ; rien ne pousse vers une image naturelle ; on régularise (décalages, flou, octaves, variation totale) ou on paramètre l'image autrement) · « Comment savoir si une carte d'attribution est fiable ? » (des tests de cohérence : elle doit changer quand on randomise les poids ou les labels (Adebayo et coll., 2018), et masquer les zones désignées doit faire chuter le score plus que masquer des zones au hasard) · « À quoi cela sert-il en pratique ? » (à déboguer : repérer qu'un classifieur regarde un filigrane, un fond ou un artefact du dataset plutôt que l'objet)

### 28.E2 — Expliquer le transfert de style neuronal et la matrice de Gram
**Réponse modèle en 60 secondes** : « On part d'une photo, le contenu, et d'un tableau, le style, et on cherche une troisième image. On la passe dans un CNN pré-entraîné gelé, comme VGG. La loss de contenu compare ses activations à une couche profonde avec celles de la photo : elle impose la structure. La loss de style compare, sur plusieurs couches, ses matrices de Gram à celles du tableau. La matrice de Gram d'une couche, c'est le produit des cartes mises à plat par leur transposée : pour chaque paire de filtres, à quel point ils s'activent ensemble. Elle oublie les positions, donc elle décrit la texture, les touches, la palette, pas la scène. On ajoute une variation totale pour lisser, et on optimise les pixels avec L-BFGS ou Adam. On peut la voir comme une distance entre les distributions de features des deux images. »
**Ce qui compte** : les trois images, ce qui est optimisé (les pixels), le réseau gelé, la définition de la matrice de Gram et pourquoi elle oublie la position, la pondération des losses.
**Relances possibles** : « Pourquoi c'est lent, et comment l'accélérer ? » (des centaines de passes avant et arrière par image ; on entraîne plutôt une fois un réseau qui transforme une photo en une passe (Johnson et coll., 2016), ou un réseau à style arbitraire comme AdaIN (2017)) · « Comment régler les poids ? » (en regardant la valeur de chaque terme pondéré au début, puis en ajustant le rapport contenu/style à l'œil ; les valeurs d'un autre code ne se recopient pas, car les normalisations diffèrent) · « Pourquoi la matrice de Gram ? » (elle mesure des statistiques d'ordre 2 des features, invariantes à la position ; Li et coll. (2017) montrent qu'égaler les matrices de Gram revient à minimiser une MMD à noyau polynomial entre les deux distributions de features ; aligner les moyennes et les écarts-types des canaux marche aussi)

### 28.E3 — Quelles stratégies de décodage pour générer du texte ?
**Réponse modèle en 60 secondes** : « Le modèle donne une distribution sur le token suivant ; le décodage choisit. Le glouton prend le plus probable : déterministe, mais il tourne vite en boucle sur un texte libre. La recherche en faisceau garde les k meilleures suites : bien pour la traduction ou le résumé, où il y a une bonne réponse, mais fade et répétitive pour un texte libre. Pour un texte libre, on échantillonne : la température règle la prise de risque, en dessous de 1 plus sûr, au-dessus plus varié ; le top-k ne tire que parmi les k plus probables ; le top-p, parmi le plus petit ensemble dont la probabilité cumulée atteint p, ce qui s'adapte à la confiance du modèle. On ajoute parfois une pénalité de répétition. Pour une tâche à réponse unique, comme extraire un champ, je mets la température près de zéro. »
**Ce qui compte** : glouton et faisceau contre échantillonnage ; la température ; la différence entre top-k (taille fixe) et top-p (taille adaptative) ; le choix selon la tâche.
**Relances possibles** : « Pourquoi le texte le plus probable n'est-il pas le meilleur ? » (le texte humain n'est presque jamais la suite la plus probable selon le modèle ; maximiser la probabilité mène à des phrases génériques et à des boucles, où chaque répétition rend la suivante plus probable (Holtzman et coll.)) · « Quel est le risque d'une température élevée ? » (des tokens peu probables, donc des incohérences et des erreurs factuelles ; le top-p limite ce risque en coupant la queue de la distribution) · « Comment évaluer un modèle de langue indépendamment du décodage ? » (par sa perplexité sur un texte de validation, $e$ puissance la cross-entropy moyenne par token ; puis, pour la génération, par des évaluations humaines ou des mesures de diversité et de répétition)

### 28.E4 — Pourquoi la diffusion a-t-elle remplacé deep dream et le transfert de style de Gatys ?
**Réponse modèle en 60 secondes** : « La méthode de Gatys optimise chaque image pendant des centaines de pas, ne connaît du style que des statistiques de texture, et ne comprend pas la scène : elle peut mettre des touches de ciel sur un visage. Aujourd'hui, je partirais d'un modèle de diffusion latente pré-entraîné : on décrit le style en texte, on garde la structure de la photo avec un ControlNet sur les contours ou la profondeur, ou on part de la photo bruitée en image-à-image ; pour un style précis, un IP-Adapter avec l'image de référence, ou un LoRA entraîné sur quelques œuvres. C'est plus riche, contrôlable et, après distillation, rapide. Si l'outil doit tourner en temps réel sur un téléphone, un réseau feed-forward de transfert rapide (Johnson et coll. pour un style, AdaIN pour n'importe quel style) reste une option légère. Et je vérifierais les droits sur les œuvres de référence. »
**Ce qui compte** : les limites de Gatys (coût par image, texture sans sémantique) ; les briques modernes (diffusion latente, ControlNet, IP-Adapter, LoRA) ; le compromis coût/qualité ; la question des droits.
**Relances possibles** : « Qu'apporte ControlNet ? » (un conditionnement par une image structurelle (contours, profondeur, pose) ajouté à un modèle pré-entraîné gelé : la composition de la photo est gardée, le reste vient du texte ou du style) · « Quelle différence entre LoRA et IP-Adapter ? » (LoRA ajuste le modèle (des matrices de rang faible ajoutées à ses poids) sur quelques images d'un style : un petit entraînement par style ; IP-Adapter injecte une image de référence comme condition, sans réentraîner le modèle pour chaque style) · « Que reste-t-il de Gatys aujourd'hui ? » (les losses perceptuelles, qui servent à entraîner des autoencodeurs d'images et la super-résolution, et l'idée de résumer un style par des statistiques de canaux, qu'on retrouve dans les normalisations adaptatives (AdaIN, StyleGAN))

<a id="notebook"></a>

## Exercices du notebook

Les solutions complètes, exécutées, sont dans `05_solutions.ipynb`. Les chiffres ci-dessous viennent de ce notebook (mode rapide, CPU à deux cœurs) ; les tiens peuvent différer légèrement d'une machine à l'autre, sauf les réponses vérifiées par `wb.check`.

### Ex 28.11 — Un extracteur multi-couches par hooks sur un réseau pré-entraîné gelé 📦
**Réponse** : a) **38 400** (256 canaux de 15 × 10 : la photo mesure 128 × 85 pixels) ; b) **11**.
**Démarche** : un hook par couche, accroché avant la passe, range `output` dans un dictionnaire ; la `lambda` reçoit le nom en argument par défaut (`name=name`), sinon toutes rangeraient sous le dernier nom de la boucle ; les `handle.remove()` dans un `finally` laissent `NET` propre même si la passe échoue. Les activations gardent leur graphe : c'est ce qui permettra de dériver par rapport à l'image. b) 192 → 95 (convolution de stride 2) → 47 → 23 → 11 (trois max-poolings de stride 2, arrondis par excès). Dans tes notes : les ReLU de torchvision sont souvent `inplace` ; un hook sur la convolution enregistrerait un tenseur que la ReLU écrase ensuite (ici, `load_pretrained` a désactivé `inplace`, mais le réflexe reste) ; relancer une cellule qui accroche sans retirer empile les hooks, et chaque passe enregistre plusieurs fois.
**Erreurs fréquentes** : `detach()` ou `torch.no_grad()` dans l'extracteur (plus de gradient vers l'image) ; oublier de retirer les hooks ; la `lambda` sans argument par défaut ; compter un carré de 15 × 15 alors que la photo n'est pas carrée.
**Variante** : `torchvision.models.feature_extraction.create_feature_extractor(NET, {"7": "fire5"})` rend un module qui sort le même tenseur que `extract_11(NET, x, {"fire5": 7})["fire5"]`, sans hooks ; pour la photo de 128 pixels, sa forme est `(1, 256, 10, 15)`.

### Ex 28.12 — Prédire l'image qui excite un filtre précoce, puis un filtre profond 🔮
**Réponse** : a) **A** (médiane 2,0 pixels) ; b) **C** (médiane 13,0 pixels).
**Démarche** : un neurone de `conv1` ne voit que 3 × 3 pixels, et deux neurones voisins sont à 2 pixels l'un de l'autre : il ne peut chercher qu'une couleur, ou une alternance de 2 à 4 pixels (la grille fine des images). Un neurone de `fire8` vient après une convolution de stride 2 et trois poolings de stride 2 : deux voisins sont à 16 pixels l'un de l'autre, et il voit une région bien plus large ; ses motifs se répètent donc à l'échelle de 12 à 15 pixels. Trois images de `fire8` (périodes de 3,9, 1,4 et 3,9 pixels) gardent surtout du bruit de haute fréquence : c'est la limite de la montée de gradient brute (🔬 28.15).
**Erreurs fréquentes** : confondre la taille du motif et celle de l'image (128 pixels) ; croire qu'un filtre profond cherche un objet entier, de la taille de l'image.
**Variante** : avec `fire5` (après deux poolings, voisins à 8 pixels), on attendrait des périodes intermédiaires ; sur huit filtres, la médiane mesurée est pourtant de 11 pixels, proche de celle de `fire8` : la catégorie « au-dessus de 8 » est déjà atteinte à mi-profondeur.

### Ex 28.13 — Visualiser un filtre d'un réseau ImageNet : la montée de gradient du ch. 21 passe à l'échelle 📦
**Réponse** : sur le filtre 5 de `fire3`, 30 pas sur 64 pixels font passer l'activation de 0,0002 à environ 321 ; les six visualisations prennent environ 5 secondes.
**Démarche** : l'image est le seul paramètre (`Adam([x])`), le réseau est gelé ; on minimise $-a(\mathbf{x})$ ; la normalisation d'ImageNet est faite **dans** `activation_13`, l'image reste dans $[0, 1]$ grâce au `clamp_`. Les images de `conv1` sont presque uniformes avec une grille de 2 pixels (le stride de la convolution) : ces filtres cherchent surtout une couleur ; celles de `fire3` à `fire9` montrent des rayures, puis des motifs entrelacés de plus en plus organiques. Sans `clamp_`, des pixels sortent de $[0, 1]$ : l'activation monte encore plus, mais l'image n'est plus affichable et le réseau voit des valeurs qu'il n'a jamais rencontrées.
**Erreurs fréquentes** : donner `net.parameters()` à l'optimiseur ; oublier la normalisation (le filtre « voit » une autre image) ; `loss = a` au lieu de `-a` (on éteint le filtre) ; calculer tout le réseau au lieu de `net[:layer_index + 1]`.
**Variante** : avec `lr=0.01`, l'activation monte moins vite (60 à 185 pas de plus pour le même niveau) ; les images des couches profondes saturent un peu moins (37 à 45 % de pixels à 0 ou 1, au lieu d'environ 50 %), celles de `conv1` autant (98 %).

### Ex 28.14 — Une galerie couche par couche 🎨
**Réponse** : chaque couche s'active au moins 69 fois plus fort qu'au départ (80 pas) ; toutes les images sont dominées par les hautes fréquences (de 71 % à 91 % de la variance au-dessus de la moitié de la fréquence de Nyquist).
**Démarche** : même boucle qu'en 28.13, avec la moyenne des carrés de **toute** la sortie de la couche. La galerie va du fin labyrinthe noir et blanc de `conv1` aux textures serrées de `fire2` à `fire5`, puis à des motifs plus grands mais toujours bruités. La part de hautes fréquences culmine à `fire2` (91 %), puis baisse jusqu'à `fire9` (71 %), mais reste élevée : c'est ce que 28.15 corrige.
**Erreurs fréquentes** : moyenner sur un seul canal (c'est 28.13) ; comparer les activations de couches différentes en valeur absolue (leurs échelles diffèrent ; seul le gain a un sens).
**Variante** : avec une moyenne des activations (sans carré), les gains sont plus faibles et les images moins saturées, car un carré récompense surtout les quelques réponses les plus fortes.

### Ex 28.15 — Régulariser la visualisation : décalages, flou, octaves 🔬
**Réponse** : sur le filtre 100 de `fire7`, la part de hautes fréquences passe de 76 % (brut) à 18 % (flou) et à 7 % (les trois ensemble) ; les décalages seuls la laissent à 83 %, les octaves seules à 61 % ; l'activation atteinte baisse avec le flou (÷ 2) et surtout avec les décalages (÷ 7).
**Démarche** : le flou retire directement les hautes fréquences ; les octaves font naître les grandes structures sur une petite image, puis l'agrandissent ; les décalages empêchent le gradient d'exploiter des motifs alignés sur la grille des pas du réseau, qui excitent fort mais ne survivent pas à un déplacement d'un pixel. L'image régularisée excite moins le filtre, mais elle montre ce qu'il détecte de façon **robuste** : c'est plus informatif qu'un maximum obtenu par un motif fragile.
**Erreurs fréquentes** : faire le pas sur l'image non décalée (le décalage ne sert alors à rien) ; flouter avec le graphe actif ; remplacer `x` par un nouveau tenseur après le flou (l'optimiseur suit l'ancien) : `x.copy_(...)`.
**Variante** : avec `jitter=2` au lieu de 6, l'activation baisse moins (÷ 3,4 au lieu de ÷ 7), et la part de hautes fréquences est la même qu'avec 6 (82 %) : les décalages retirent les motifs fragiles, pas le bruit fin ; c'est le flou qui le retire.

### Ex 28.16 — Deep dream sur une photo libre 📦
**Réponse** : sur la petite fleur, 8 pas et deux octaves multiplient la loss de rêve par environ 4,9 ; avec le masque, la moitié masquée ne bouge pas d'un pixel ; les trois rêves de la photo prennent environ 3 secondes.
**Démarche** : la loss de rêve est la somme pondérée des moyennes des carrés des activations ; on monte avec un gradient normalisé par sa valeur absolue moyenne, ce qui rend le pas indépendant de l'échelle des activations (très différente d'une couche à l'autre) ; à chaque octave, on agrandit le rêve et l'on réinjecte les détails que la réduction avait fait perdre à la photo. Les couches précoces couvrent la photo de couleurs et de textures ; les couches intermédiaires de tourbillons et d'écailles ; les couches profondes de formes plus grandes, où l'on devine des yeux et des têtes, surtout sur le bâtiment et les arbres.
**Erreurs fréquentes** : une descente au lieu d'une montée ; oublier la normalisation du gradient (un pas énorme ou minuscule selon la couche) ; masquer l'image au lieu du gradient (le masque ne protège alors rien) ; oublier `clamp_`.
**Variante** : avec `octaves=1`, le rêve garde des motifs de la même taille partout, plus petits et plus fins : les octaves sont ce qui fait naître les grandes structures.

### Ex 28.17 — Choisir couches et poids, ne rêver que dans une zone 🔬
**Réponse** : avec `{"fire5": 1, "fire7": 2}` et les deux cinquièmes du haut (le ciel et le toit de la pagode), le changement moyen dans la zone est d'environ 0,09 et nul ailleurs.
**Démarche** : le masque multiplie le gradient, donc rien ne change hors de la zone. Un poids plus fort sur une couche profonde fait apparaître des formes plus grandes. Au bord de la zone, des motifs semblent déborder : les neurones qui voient la frontière voient aussi la partie protégée, et le rêve dessine dans la zone autorisée des formes inspirées de ce qui est juste à côté.
**Erreurs fréquentes** : un masque de la taille `(3, H, W)` ou d'une autre taille que la photo ; un masque en booléens non convertis ; plusieurs octaves avec un masque mal redimensionné (le plus proche voisin garde des 0 et des 1).
**Variante** : le masque complémentaire (`1 - mask_17`, les trois cinquièmes du bas) rêve dans le bas de la pagode, les arbres et le lac ; le changement moyen y est du même ordre (≈ 0,10), avec des motifs accrochés aux textures déjà présentes.

### Ex 28.18 — La matrice de Gram en PyTorch, vérifiée contre NumPy 📦
**Réponse** : trois vérifications contre `np.einsum` et `np.diff`, et un gradient qui traverse `gram_matrix_18`.
**Démarche** : `A.shape[-3:]` donne `C, H, W` avec ou sans axe de batch ; `flat @ flat.transpose(-1, -2)` multiplie les deux derniers axes, image par image ; la division par $CHW$ est celle de la fiche. La variation totale additionne les carrés des différences de tranches décalées d'un pixel.
**Erreurs fréquentes** : `flat.T` sur un batch (la transposée inverse **tous** les axes) ; diviser par $HW$ ou par $C^2$ ; passer par NumPy (plus de gradient) ; oublier une direction dans la variation totale.
**Variante** : `torch.einsum("...chw,...dhw->...cd", A, A) / (C * H * W)` donne la même matrice en une ligne ; pour la matrice $F$ ci-dessous, rangée en `(2, 2, 2)`, on trouve $G$ :

$$F = \begin{pmatrix} 2 & 0 & 1 & 1 \cr 1 & 1 & 0 & 2 \end{pmatrix}, \qquad G = \begin{pmatrix} 0{,}75 & 0{,}5 \cr 0{,}5 & 0{,}75 \end{pmatrix}.$$

### Ex 28.19 — Prédire une reconstruction depuis le bruit : contenu profond seul, style seul 🔮
**Réponse** : a) **C** (le rapport vaut 34 à 36 selon la graine) ; b) **Vrai** (corrélations de −0,01 à −0,04).
**Démarche** : `conv1` garde presque toute l'information des pixels (erreur ≈ 0,005, une image presque identique) ; `fire7` ne garde que ce qui sert à détecter : la reconstruction garde la disposition, mais ses couleurs et ses détails sont libres (erreur ≈ 0,16, proche de celle d'un bruit). La loss de style n'impose aucune disposition (∂ 28.3) : la texture du tableau se répartit n'importe où, sans lien avec les zones claires et sombres de la photo.
**Erreurs fréquentes** : croire qu'une grande erreur pixel veut dire « rien de la photo » (la disposition de la scène peut rester) ; attendre une corrélation positive parce que le tableau et la photo sont deux paysages.
**Variante** : avec `fire5` au lieu de `fire7`, l'erreur pixel serait intermédiaire ; la même progression se voit le long de VGG16.

### Ex 28.20 — Lire les courbes de losses d'un transfert de style 📈
**Réponse** : a) **A** ; b) **C** ; c) **3**.
**Démarche** : a) Les essais B et C partent de la photo : leur terme de contenu vaut 0 au pas 0 et n'apparaît qu'ensuite sur l'échelle logarithmique ; l'essai A part d'un bruit (contenu ≈ 1 400 dès le départ, variation totale ≈ 850). b) À la fin, l'essai C a un terme de style d'environ 128 000 pour un contenu d'environ 900 : plus de deux graduations d'écart ; dans B, les deux termes se rejoignent (≈ 660 et ≈ 630) ; dans A, ils restent à moins d'une graduation. c) Le terme de style de A passe d'environ $1{,}6 \cdot 10^6$ à environ $1{,}7 \cdot 10^3$ : trois graduations. Dans tes notes : C a un $\beta$ multiplié par 100 (style) ; A part d'un bruit. La variation totale monte dans B et C parce que le style ajoute des touches et des contrastes à une photo lisse ; un contenu nul au départ veut seulement dire que l'image **est** la photo : il faut qu'il monte un peu pour laisser passer le style.
**Erreurs fréquentes** : lire l'échelle logarithmique comme une échelle linéaire ; confondre le terme pondéré et la loss elle-même (C a le même $L_s$ que B au départ, multiplié par 100).
**Variante** : dans l'essai A, le terme de contenu descend-il d'une graduation ? Non : de ≈ 1 400 à ≈ 920, moins d'un facteur 10 ; c'est le style qui fait l'essentiel de la descente.

### Ex 28.21 — Le transfert de style qui ne produisait que du gris 🐛
**Réponse** : **« BEKS »**.
**Démarche** : K : l'optimiseur reçoit les poids, gelés, et l'image reste grise (diagnostic 1) ; il faut `Adam([x], lr=lr)`. B : le réseau reçoit des pixels dans $[0, 1]$ au lieu d'images normalisées (diagnostic 2 : une moyenne d'environ 0,45 en entrée) ; il faut `net[:index + 1](normalize(x))`. E : la matrice de Gram n'est pas divisée par $CHW$, et le terme de style vaut, au premier pas, des milliards de fois le terme de contenu (diagnostic 3) ; avec la division, le rapport tombe à quelques centaines. S : `clamp_(-3, 3)` confond la plage des pixels normalisés et celle de l'image ; il faut $[0, 1]$ (diagnostic 4). Chaque erreur, seule, a son symptôme : K, une image qui ne bouge pas ; B, des couleurs fausses et des textures mal reconnues ; E, la photo noyée sous la texture ; S, des pixels hors de la plage affichable. Le gris venait de K.
**Erreurs fréquentes** : désigner la ligne J (le départ gris est voulu) ; ajouter `normalize` aux cibles **et** à l'image en deux endroits différents (une seule fonction `features` suffit) ; corriger E en divisant par $C$ seulement.
**Variante** : si l'on corrige seulement K et B, le diagnostic 3 signale un rapport style/contenu de l'ordre de $10^{10}$ ; l'image obtenue ne garde presque rien de la photo.

### Ex 28.22 — Reconstructions de contenu et de style couche par couche 🎨
**Réponse** : 15 reconstructions en une trentaine de secondes ; le contenu reste reconnaissable jusqu'à `fire5` ; à `fire7`, il ne reste qu'une silhouette, à `fire9` plus rien ; seule la reconstruction de style de `conv1` retrouve la palette du tableau.
**Démarche** : même boucle que 28.13, avec une loss d'écart à des cibles. Les reconstructions de contenu de `conv1` et `fire3` sont presque la photo ; à `fire7`, seule une silhouette reste, les couleurs dérivent ; à `fire9`, un bruit coloré. Les reconstructions de style de `conv1` sont des aplats de la palette ; `fire3` et `fire5` donnent des hachures et des touches de plus en plus colorées ; `fire9` ajoute peu. En cumulant les couches, les textures mêlent les échelles. Comme les blocs 4 et 5 de VGG16, les dernières couches n'ajoutent presque plus de style.
**Erreurs fréquentes** : partir de la photo (on ne reconstruit alors rien) ; garder le graphe des cibles ; une loss de style non normalisée qui empêche toute convergence en 120 pas.
**Variante** : avec 400 pas (mode complet), les reconstructions de `fire7` gagnent en netteté, mais pas en couleurs : l'information des couleurs exactes n'est plus dans les activations.

### Ex 28.23 — Transfert de style complet sous budget CPU 📦
**Réponse** : trois transferts de 150 pas en une dizaine de secondes ; sur l'exemple de vérification, la loss totale passe d'environ 715 à 180 en 12 pas.
**Démarche** : cibles calculées une fois ; une fonction interne rend les trois termes pondérés pour une image, utilisée pour l'historique et pour la loss ; `steps + 1` évaluations (la dernière sans pas). Les trois résultats prennent la palette du tableau (les bleus de Van Gogh, les bleus et blancs d'Hokusai, les couleurs vives de Kandinsky), ses touches et ses contours, sur la structure de la photo. Dans un pas, la passe avant et la rétropropagation dans le réseau dominent (≈ 25 ms sur 30 ms à 160 pixels) ; les matrices de Gram et Adam sont négligeables.
**Erreurs fréquentes** : recalculer les cibles à chaque pas ; enregistrer les termes non pondérés ; enregistrer après le pas au lieu d'avant ; deux passes par pas (une pour le contenu, une pour le style) ; un historique de `steps` valeurs au lieu de `steps + 1`.
**Variante** : avec `every=5` et 150 pas, l'historique compte 31 valeurs par terme : les pas 0, 5, …, 145, puis la fin (150).

### Ex 28.24 — Poids contenu/style, variation totale et image de départ 🔬
**Réponse** (réglages de la solution) :

| Réglage | Contenu | Style | Hautes fréquences |
|---|---|---|---|
| β = 1 | 271 | 237 | 6 % |
| β = 10 | 633 | 66 | 9 % |
| β = 100 | 860 | 56 | 10 % |
| β = 10, λ = 0 | 631 | 72 | 10 % |
| β = 10, bruit | 921 | 169 | 58 % |
| β = 100, bruit | 1 083 | 167 | 58 % |

(Repère : la photo a une distance de style de 9 773.)
**Démarche** : en partant de la photo, augmenter $\beta$ fait baisser la distance de style et monter celle de contenu : les points dessinent une frontière ; au-delà de $\beta = 10$, le style ne gagne presque plus rien. $\lambda = 0$ change peu ici, car le style est fait de touches lisses. Partir du bruit est **pire** sur les deux distances à nombre de pas égal : 150 pas ne suffisent pas à effacer le bruit. Un « $\beta/\alpha = 40$ » lu dans un autre code n'a pas de sens ici : notre loss de contenu est une moyenne, notre loss de style une somme sur des matrices normalisées ; seules les valeurs des termes se comparent.
**Erreurs fréquentes** : comparer les réglages avec les losses optimisées (elles dépendent des poids) ; changer plusieurs choses à la fois ; conclure sur une seule image.
**Variante** : avec `{"beta": 0.1}`, la distance de contenu tombe vers 75 et la distance de style remonte vers 680 : le style passe nettement moins, mais reste divisé par plus de 10 par rapport à la photo (9 773).

### Ex 28.25 — Au-delà de Gram : moyennes et écarts-types des canaux 🔬
**Réponse** : à temps égal (≈ 3,5 s), la loss de statistiques donne une distance de contenu de 297 et une distance de style (mesurée par Gram) de 307, contre 633 et 66 pour la loss de Gram.
**Démarche** : la loss de statistiques n'impose que la moyenne et l'écart-type de chaque canal ; elle ne contraint pas les co-activations des paires de filtres, que la matrice de Gram contient hors de la diagonale. L'image prend la palette et une partie des textures, garde mieux la photo, mais la distance de Gram baisse moins. AdaIN applique un style en une passe parce que ces statistiques se transfèrent par une simple opération (normaliser chaque canal du contenu, puis lui donner la moyenne et l'écart-type du style), qu'un décodeur entraîné transforme ensuite en image.
**Erreurs fréquentes** : l'écart-type sans biais (`unbiased=True`) ; les statistiques prises sur tout le tenseur au lieu de canal par canal ; comparer les deux méthodes avec leurs propres losses.
**Variante** : avec $\beta = 10$ pour la loss de statistiques, la distance de contenu double (≈ 600) et la distance de Gram ne baisse pas (≈ 370) : imposer plus fort les moyennes et les écarts-types ne fournit pas les co-activations.

### Ex 28.26 — Crédits, licences et paramètres : documenter une galerie générée 🛠️
**Réponse** : un dossier avec deux PNG et un README que `validate_gallery_26` accepte.
**Démarche** : le README dit, pour chaque image, d'où viennent la photo et le tableau (avec leurs licences), et tous les réglages ; une section « Reproduire » donne le réseau, ses poids, les versions et la date. Dans tes notes : la photo est sous CC BY 2.0, qui permet la réutilisation avec attribution ; une image dérivée se publie au minimum avec ce crédit, et sous une licence compatible (CC BY, par exemple). Pour une publication dans l'Union européenne, signaler que les images sont générées (⚖️ 28.9).
**Erreurs fréquentes** : un PNG en `(3, H, W)` au lieu de `(H, W, 3)` ; des crédits recopiés à la main (qui divergent de ceux de `image_credit`) ; oublier les versions, sans lesquelles l'image ne se refait pas à l'identique.
**Variante** : ajoute au README une empreinte SHA-256 de chaque PNG (`hashlib.sha256(path.read_bytes()).hexdigest()`) : un lecteur vérifie alors qu'il a bien les fichiers d'origine.

### Ex 28.27 — Plus de Verne : réutiliser le code du LSTM mot à mot de 24.30 sur Verne et l'entraîner plus longtemps, du charabia aux phrases 📦
**Réponse** : a) **88 250** tokens ; b) **0,0433** (4,33 % de `<unk>`) ; après 12 epochs, la perplexité de validation descend de 439 à 113.
**Démarche** : seul le tokenizer change vraiment : `[^\W\d_]+['’]?|\S` garde les lettres accentuées dans les mots et colle l'apostrophe d'élision au mot qui précède (« l' », « qu' ») ; l'expression de 24.30 coupe « été » en trois tokens (100 507 tokens au total). Après une epoch, le texte est une suite de mots fréquents et de ponctuation ; après six, des groupes de mots s'accordent (« dans la », « de temps ») ; après douze, des bouts de phrases plausibles apparaissent. La perplexité de validation commence à se stabiliser vers la onzième epoch : 1,2 million de paramètres pour 80 000 mots d'entraînement, le modèle commence à apprendre le texte par cœur (🧮 28.7). Les conjugaisons et les accords multiplient les formes : « était », « étaient », « été »… chacune est un mot du vocabulaire.
**Erreurs fréquentes** : réutiliser le tokenizer de 24.30 ; prendre la validation au début du texte (elle doit être tenue à l'écart, à la fin) ; oublier `model.eval()` dans `mean_loss_27`.
**Variante** : avec un vocabulaire de 2 000 mots, la part de `<unk>` monte vers 11 % et la perplexité baisse mécaniquement (moins de choix) : une perplexité ne se compare qu'à vocabulaire égal.

### Ex 28.28 — Glouton, température, top-k ou top-p : répétitions et diversité 🔬
**Réponse** (moyennes sur cinq graines, 120 mots) : glouton, 94 % de trigrammes répétés et 3 % de mots distincts ; température 0,7 : 4 % et 51 % ; température 1,2 : 0 % et 75 % ; top-k 20 : 1 % et 53 % ; top-p 0,9 : 3 % et 62 %.
**Démarche** : le glouton tombe en boucle (« et, <unk>, et, <unk>… ») : chaque répétition rend la suivante plus probable. La température 1,2 donne le texte le plus varié, mais aussi le plus incohérent (des mots rares mis bout à bout). Le top-k et le top-p coupent la queue de la distribution : le texte reste varié sans mots absurdes. Le top-p s'adapte : quand le modèle est sûr (après « Phileas », « fogg » pèse 84 %), il ne garde que cinq mots ; quand il hésite, il en garde des centaines (262 après « Phileas Fogg »), alors que le top-k en garde toujours 20.
**Erreurs fréquentes** : renormaliser avant de couper ; trier dans le mauvais sens ; un top-p qui garde un mot de moins que le seuil (le mot qui fait franchir $p$ doit être gardé) ; plusieurs tirages par appel (les vérifications comparent des fréquences).
**Variante** : le glouton avec une pénalité de répétition (diviser par 1,5 les logits positifs des mots déjà écrits) fait passer les trigrammes répétés de 94 % à 40 % et les mots distincts à 48 %, mais le texte reste bien plus répétitif qu'un échantillonnage (0 à 4 %).

### Ex 28.29 — Défi : un transfert de style en moins de 2 minutes de CPU, loss de style divisée par 10 et contenu reconnaissable 🏆
**Réponse** (référence) : `style_transfer_23` avec $\beta = 0{,}05$, 300 pas, learning rate 0,02, départ par la photo : environ 7 s, style divisé par 13,4, distance de contenu 96,3 (objectif 110,7).
**Démarche** : le critère de style est facile (les réglages de la partie C le divisent par plus de 100), c'est le contenu qui limite : il faut le plus petit $\beta$ qui divise encore le style par 10. Un pas plus petit et plus de pas évitent d'abîmer la photo pendant les premiers pas, où le gradient de style est fort. Le réglage s'est fait sur d'autres images ; une marge sur le rapport de style protège de la variation d'un tableau à l'autre (÷ 17,7 avec Van Gogh, ÷ 67,7 avec Kandinsky pour les mêmes réglages).
**Erreurs fréquentes** : régler en appelant `evaluate_29` à chaque essai (on apprend le juge) ; viser le style seul ; partir du bruit.
**Variante** : avec $\beta = 0{,}03$ (même pas et même nombre de pas), le contenu descend vers 77 mais le style n'est plus divisé que par 10,2 : à la limite du critère.
