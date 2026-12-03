# 13 · Classifieurs — fiche de cours

> **Ce que tu sauras faire.** Entraîner, régler et comparer les classifieurs qu'on essaie avant tout réseau de neurones : la **régression logistique**, la baseline de référence ; les **k plus proches voisins** (kNN), qui font voter les exemples les plus proches ; les **machines à vecteurs de support** (SVM), qui cherchent la frontière la plus éloignée des deux classes et se courbent grâce à l'**astuce du noyau** ; les **arbres de décision**, qui enchaînent des questions choisies par une mesure d'**impureté** ; et **Naïve Bayes**, la règle de Bayes avec une hypothèse simplificatrice. Tu en écriras quatre toi-même, identiques à scikit-learn, et tu sauras lequel essayer en premier, et pourquoi.

| | |
|---|---|
| **Livre** | vol. 1, ch. 13 « Classifiers », p. 488-538 (§13.1 à §13.7) ; annexe repliée en fin de fiche |
| **Temps total estimé** | ≈ 24 h : la fiche ≈ 1 h 10 (ses ✋ et ses mini-exemples compris), exercices ≈ 22 h, 20 flashcards ≈ 0,7 h ; lecture d'origine facultative (annexe en fin de fiche) |
| **Prérequis** | 0A (classes, récursion, `@dataclass`) · 0B (produit scalaire, règle de la chaîne) · ch. 2 (loi normale) · ch. 4 (Bayes, logsumexp) · ch. 5 (descente de gradient) · ch. 6 (entropie, log-loss) · ch. 7 à 10 (classification, validation croisée, overfitting, perceptron) · ch. 12 (standardisation, fuite) |
| **Fichiers du chapitre** | `02_exercices.md` (quiz, rappels, papier, réflexion, entretien) · `03_notebook.ipynb` · `04_indices.md` · `05_solutions.md` et `05_solutions.ipynb` · `06_mes_reponses.md` · `flashcards.csv` |
| **mylearn** | `logistic.py` : `LogisticRegression` (13.32) · `neighbors.py` : `pairwise_distances` et `KNeighborsClassifier` (13.14) · `tree.py` : impuretés et `split_gain` (13.20), `best_split` (13.22), `DecisionTreeClassifier` (13.24 ; ses options pour les ensembles, 13.25, et `DecisionTreeRegressor`, 13.26, ouvrent le ch. 14) · `naive_bayes.py` : `log_gaussian_pdf`, `logsumexp`, `GaussianNB` (13.28) et `MultinomialNB` (13.29). Le ch. 14 réutilise tes arbres tels quels |

## Feuille de route

**Objectif en une phrase :** savoir entraîner, régler par validation croisée et comparer cinq classifieurs classiques, dont quatre que tu écris toi-même. **Temps :** ≈ 24 h, soit 10 séances de 2 h 30 ; parcours rapide ≈ 9 h.

1. ☐ **Lis** §13.1, §13.2 et §13.2.1 (la régression logistique) → quiz Q1 et Q2, rappel R2 → papier ∂ 13.8 → **notebook**, partie A (le 🔮 13.12, puis 13.31 et 13.32).
2. ☐ **Lis** §13.3 → quiz Q3 et Q4, rappel R1 → papier ✏️ 13.1, 🧮 13.9 → notebook, partie B (13.13 à 13.15).
3. ☐ **Lis** §13.4 → quiz Q5 et Q6 → papier ✏️ 13.4 et 13.5, oral 🗣️ 13.10 → notebook, partie C (13.16 à 13.18), puis le **bilan intermédiaire** du notebook.
4. ☐ **Lis** §13.5 à §13.5.3 → quiz Q7 à Q10, rappel R3 → papier ✏️ 13.2 et 13.3 → notebook, partie D (13.19 à 13.24 ; 13.25 et 13.26 ouvrent le ch. 14).
5. ☐ **Lis** §13.6 et §13.7 → quiz Q11 et Q12 → papier ✏️ 13.6 et 13.7, cas ⚖️ 13.11 → notebook, parties E et F (13.27 à 13.36), puis la **partie 0** (tes réponses courtes, en fin de notebook).
6. ☐ **Entretien** 13.E1 à 13.E5 à voix haute, une minute chacune, puis les **flashcards** (10 min par jour jusqu'au ch. 14).

Si tu bloques : règle des 15 minutes, puis `04_indices.md`, un niveau à la fois. Les encadrés « 📚 Pour aller plus loin » sont facultatifs.

<details>
<summary>Quel exercice pour quelle section (tableau de correspondance)</summary>

| Section | Quiz 🧠 et rappels 🔁 | Papier ✏️ ∂ et réflexion | Notebook | Entretien 💼 |
|---|---|---|---|---|
| 13.1 Pourquoi ce chapitre | Q1 | | 13.12 | E5 |
| 13.2 Paramétrique ou non paramétrique | Q2 | 13.9 | 13.12, 13.35 | E5 |
| 13.2.1 La régression logistique | R2 | 13.8 | 13.31, 13.32 | E5 |
| 13.3 Les k plus proches voisins | Q3, Q4, R1 | 13.1, 13.9 | 13.13, 13.14, 13.15, 13.34 | E1 |
| 13.4 Les machines à vecteurs de support | Q5, Q6, R2 | 13.4, 13.5, 13.10 | 13.16, 13.17, 13.18, 13.36 | E5 |
| 13.5 Les arbres de décision | Q7, Q8 | 13.11 | 13.19, 13.24 | E3 |
| 13.5.1 Construire un arbre | Q8 | | 13.19, 13.24 | E3 |
| 13.5.2 Choisir les splits | Q9, R3 | 13.2, 13.3 | 13.20, 13.22 (13.25, 13.26 au ch. 14) | E2 |
| 13.5.3 Limiter l'overfitting | Q10 | | 13.21, 13.23 | E3 |
| 13.6 Naïve Bayes | Q11 | 13.6, 13.7 | 13.27, 13.28, 13.29, 13.30 | E4 |
| 13.7 Bilan : choisir un classifieur | Q12 | 13.11 | 13.33, 13.35, 13.36 | E5 |

</details>

<details>
<summary>Lire les formules</summary>

Comme au ch. 12, $\mathbf{X}$ est la matrice des données d'entraînement, de forme $(n, p)$ : $n$ exemples en lignes, $p$ features en colonnes ; $\mathbf{x}$ désigne un exemple (une ligne), $x_j$ sa feature $j$, et $y$ son label. Les classes sont numérotées $0, 1, \dots, K - 1$, comme en Python ; $c$ désigne une classe. $\mathbf{w}$ est un vecteur de poids, $b$ un biais, et $\mathbf{w} \cdot \mathbf{x}$ le produit scalaire (0B) ; $\lVert \mathbf{w} \rVert$ est la norme euclidienne. La lettre $k$ désigne le nombre de voisins d'un kNN ; $K$ est le nombre de classes, et $K(\mathbf{x}, \mathbf{z})$ (avec ses deux arguments) un noyau de SVM. La lettre $\alpha$ sert à plusieurs réglages sans rapport entre eux (la pénalité de la régression logistique, l'élagage, le lissage de Naïve Bayes, les coefficients d'un SVM) : chaque section dit de quel $\alpha$ elle parle. $p_c$ est la proportion de la classe $c$ dans un nœud d'arbre ; $\hat p$ une probabilité prédite. $\log$ sans base est le logarithme népérien ($\ln$) ; les entropies des arbres sont en bits ($\log_2$), comme au ch. 6. $\sigma(z)$ est la sigmoïde ; $\mathcal{N}(x;\ \mu, \sigma^2)$ la densité de la loi normale de moyenne $\mu$ et de variance $\sigma^2$ (le même $\sigma$ sert aux deux, le contexte tranche).

</details>

## Objectifs d'apprentissage

À la fin du chapitre, tu sais :
- **expliquer** la différence entre classifieurs paramétriques et non paramétriques (ce qu'ils gardent en mémoire, où ils passent leur temps, ce qu'ils supposent) ;
- **calculer** à la main un vote de k plus proches voisins, une distance à une droite et une marge, une impureté de Gini, une entropie, un gain de split et un posterior de Naïve Bayes ;
- **implémenter** la régression logistique, un kNN, un arbre de décision et Naïve Bayes (gaussien et multinomial), avec l'API `fit` / `predict` / `predict_proba` ;
- **expliquer** la marge d'un SVM, le rôle de C et l'astuce du noyau ;
- **régler** $k$, C, $\gamma$ et la profondeur d'un arbre par validation croisée ;
- **diagnostiquer** l'overfitting d'un arbre et le **limiter** (profondeur, taille minimale des feuilles, élagage) ;
- **choisir** un classifieur de référence selon les données, le budget de calcul et le besoin d'explicabilité.

> 🎯 **Où tu vas t'en servir**
> - **Mini-projet :** MP3 (revenus) : ta régression logistique est la baseline du coffre de test, et les arbres que tu écris ici deviennent les forêts et le boosting du ch. 14 ; l'audit d'équité du MP3 compare un modèle lisible (petit arbre, régression logistique) à un modèle opaque, comme le cas ⚖️ 13.11.
> - **Entretien :** « forces et faiblesses du kNN, et pourquoi standardiser ? » (💼 13.E1), « comment un arbre choisit-il ses splits ? » (13.E2), « 100 % en entraînement, 78 % en validation : que faites-vous ? » (13.E3), « pourquoi Naïve Bayes marche-t-il quand même ? » (13.E4), « quelle baseline en premier ? » (13.E5).
> - **Métier :** la première question d'une revue de projet devant un modèle de deep learning : « et une régression logistique, elle fait combien ? ».
> - **Ce que tu sauras montrer :** `mylearn.logistic`, `mylearn.neighbors`, `mylearn.tree` et `mylearn.naive_bayes`, écrits à la main et identiques à scikit-learn au milliardième près, et un tableau qui compare cinq classifieurs en accuracy, en temps et en mémoire.
> - **Si tu n'as que 20 minutes ce soir :** ✏️ 13.1, 🔮 13.12, les dix premières flashcards.

## L'essentiel en 10 lignes

1. Avant un réseau de neurones, on essaie des classifieurs **classiques** : rapides, bien compris, ils donnent une **baseline** (*modèle de référence*) et révèlent la structure des données.
2. Un classifieur **paramétrique** résume les données par un nombre fixe de paramètres (régression logistique, Naïve Bayes, SVM linéaire) ; un classifieur **non paramétrique** garde une structure qui grandit avec les données (kNN, arbre, SVM à noyau).
3. La **régression logistique** calcule un score $z = \mathbf{w} \cdot \mathbf{x} + b$, le transforme en probabilité par la **sigmoïde** et s'entraîne par descente de gradient sur la **log-loss** ; son gradient vaut $\frac1n \mathbf{X}^\top(\hat{\mathbf{p}} - \mathbf{y})$.
4. Les **k plus proches voisins** font voter les $k$ exemples les plus proches : petit $k$, frontière en dents de scie (overfitting) ; grand $k$, frontière lisse qui efface les petites régions. Les distances exigent des features **à la même échelle**.
5. Un **SVM** cherche l'hyperplan de **marge** maximale ; seuls les **vecteurs de support** le déterminent. **C** est le coût d'un point dans la marge (petit C : marge large et tolérante).
6. L'**astuce du noyau** calcule les produits scalaires d'une transformation $\varphi$ des données sans calculer $\varphi$ ; le noyau **RBF** et sa portée $\gamma$ donnent des frontières courbes. On règle C et $\gamma$ ensemble, par validation croisée.
7. Un **arbre de décision** pose des questions « $x_j \le s$ ? » choisies une à une, de façon **gloutonne**, pour maximiser le **gain** : la baisse d'**impureté** (Gini ou entropie) pondérée par la taille des enfants. Il découpe l'espace en rectangles.
8. Un arbre sans limite apprend l'entraînement par cœur et change beaucoup d'un échantillon à l'autre ; on limite sa profondeur, la taille de ses feuilles, ou on l'**élague**. Il n'a pas besoin de standardisation et se lit comme une suite de règles.
9. **Naïve Bayes** applique la règle de Bayes en supposant les features **indépendantes sachant la classe** (c'est ça, « naïf ») ; il calcule en **log-probabilités**, avec un **lissage** pour les comptes nuls, et marche très bien sur les textes.
10. Aucun classifieur ne gagne partout : on compare plusieurs candidats en **validation croisée**, en pesant l'accuracy, la vitesse, la mémoire et l'**explicabilité**.

![La carte du chapitre : trois classes d'étalements différents qui se chevauchent, puis les frontières de cinq classifieurs entraînés sur ces mêmes points : des droites (régression logistique), une frontière qui ondule (kNN), une courbe lisse (SVM RBF), des marches d'escalier (arbre), des courbes douces (Naïve Bayes gaussien)](figures/carte_classifieurs.png)

*À regarder : les mêmes points, cinq formes de frontières, et des accuracies d'entraînement voisines (0,87 à 0,92, la meilleure pour l'arbre) ; la forme dit ce qu'un modèle sait représenter, l'accuracy d'entraînement ne dit pas lequel généralise.*

## 13.1 · Pourquoi ce chapitre ? ⏩

Face à un nouveau problème de classification, on **explore** d'abord les données avec des classifieurs prêts à l'emploi : ils disent si une frontière simple suffit ou si les classes sont morcelées, et parfois ils résolvent le problème à eux seuls.

Un classifieur simple fournit surtout une **baseline**. Un réseau de neurones qui demande des heures d'entraînement doit faire nettement mieux qu'une régression logistique entraînée en une seconde pour justifier son coût ; s'il ne fait pas mieux, c'est souvent le signe d'un problème de données ou de mise en œuvre. Sur des données **tabulaires** (des lignes et des colonnes, comme Penguins), les méthodes de ce chapitre et les ensembles d'arbres du ch. 14 restent, en 2026, les meilleurs choix dans la grande majorité des cas.

> 💼 **En entreprise** — Une équipe qui présente un modèle de deep learning sans le comparer à une baseline simple (régression logistique, arbre, gradient boosting) se fait presque toujours poser la question en revue de projet : « et une régression logistique, elle fait combien ? ». Savoir entraîner et régler en quelques minutes une régression logistique, un kNN, un SVM, un arbre et un Naïve Bayes, puis comparer leurs scores en validation croisée, est le minimum attendu d'un data scientist. Les questions 💼 13.E1 à 13.E5 portent sur ces réflexes.

## 13.2 · Paramétrique ou non paramétrique ? ⏩

- Un classifieur **paramétrique** suppose d'avance la **forme** de la règle de décision (une droite, un hyperplan, une loi normale par classe) et apprend un **nombre fixe** de paramètres qui la précisent. Une régression logistique sur $p$ features garde $p + 1$ nombres, qu'elle ait vu cent exemples ou dix millions.
- Un classifieur **non paramétrique** ne fixe pas cette forme : sa structure **grandit avec les données**. Un kNN garde tous les exemples d'entraînement ; un arbre ajoute des nœuds tant que les données le justifient ; un SVM à noyau garde ses vecteurs de support, dont le nombre augmente avec $n$. « Non paramétrique » ne veut donc pas dire « sans paramètres » : leur nombre n'est simplement pas fixé d'avance.

| | paramétrique (régression logistique, Naïve Bayes, SVM linéaire) | non paramétrique (kNN, arbre, SVM à noyau) |
|---|---|---|
| ce qui est appris | un nombre fixe de paramètres | une structure qui grandit avec $n$ |
| hypothèse | forte : la forme de la frontière ou des lois | faible : la frontière peut prendre presque toutes les formes |
| risque principal | **underfitting**, si la forme supposée est fausse | **overfitting**, si rien ne limite la structure |
| mémoire | petite, indépendante de $n$ | grandit avec $n$ (kNN : tout le jeu d'entraînement) |

Ce que suppose un algorithme pour généraliser s'appelle son **biais inductif** (*inductive bias*) : tous les classifieurs en ont un (le kNN suppose que des points proches ont la même classe), et la vraie différence entre les deux familles est le nombre de paramètres, **fixé d'avance** ou **croissant avec les données**.

### 13.2.1 · La régression logistique, le classifieur paramétrique de référence ⏩

C'est la première baseline de tout problème de classification tabulaire, et une question d'entretien classique. Elle prolonge le perceptron du ch. 10 : même score linéaire $z = \mathbf{w} \cdot \mathbf{x} + b$, même frontière $\mathbf{w} \cdot \mathbf{x} + b = 0$ (🔁 13.R2), mais au lieu de seuiller $z$ en 0 ou 1, elle le transforme en **probabilité**.

![(a) La sigmoïde et sa dérivée ; (b) la log-loss d'un exemple selon la probabilité prédite, pour un label 1 et un label 0](figures/sigmoide_logloss.png)

*À regarder : à gauche, le score* $z$ *devient une probabilité entre 0 et 1 ; à droite, la log-loss d'un exemple monte en flèche quand le modèle donne une probabilité proche de 0 au bon label.*

> 🧮 **Rappel maths — la sigmoïde et sa dérivée** — La **sigmoïde** est $\sigma(z) = \dfrac{1}{1 + e^{-z}}$. Elle envoie tout réel dans $]0, 1[$ : $\sigma(0) = 0{,}5$, $\sigma(z) \to 1$ en $+\infty$, $\sigma(z) \to 0$ en $-\infty$, et $\sigma(-z) = 1 - \sigma(z)$. Sa dérivée s'écrit avec elle-même : $\sigma'(z) = \sigma(z) \cdot (1 - \sigma(z))$, maximale en 0, où elle vaut $0{,}25$ (∂ 13.8 te le fait démontrer). Sa réciproque est le **logit** : si $\hat p = \sigma(z)$, alors $z = \log\frac{\hat p}{1 - \hat p}$, le logarithme de la **cote** (*odds*) ; d'où le nom de **log-odds** pour $z$. *Mini-exemple :* $\sigma(2) \approx 0{,}881$ et $\sigma'(2) \approx 0{,}881 \times 0{,}119 \approx 0{,}105$. Calculée naïvement, $e^{-z}$ déborde pour $z = -1000$ : la version de `mylearn.logistic.sigmoid`, fournie, n'exponentie jamais un nombre positif (tu écriras la tienne au ch. 17).

**Le modèle.** Pour deux classes codées 0 et 1, la régression logistique prédit

$$\hat p = P(y = 1 \mid \mathbf{x}) = \sigma(\mathbf{w} \cdot \mathbf{x} + b),$$

puis la classe 1 si $\hat p > 0{,}5$, c'est-à-dire si $z > 0$ : la frontière est l'**hyperplan** $\mathbf{w} \cdot \mathbf{x} + b = 0$. Chaque poids se lit simplement : augmenter $x_j$ d'une unité ajoute $w_j$ au log-odds, autrement dit multiplie la cote par $e^{w_j}$. *Mini-exemple :* avec $\mathbf{w} = (2, -1)$, $b = 0{,}5$ et $\mathbf{x} = (1, 1)$, $z = 1{,}5$ et $\hat p = \sigma(1{,}5) \approx 0{,}818$ : classe 1.

> ✋ **Arrête-toi — le prix d'une erreur sûre d'elle** — Le modèle du mini-exemple donne $\hat p \approx 0{,}818$. Que coûte cet exemple en log-loss ($-\ln$ de la probabilité donnée au vrai label) si son vrai label est 1 ? Et s'il est 0 ?
> Écris ta réponse avant de lire la suite.
>
> <details><summary>Réponse</summary>
>
> Label 1 : $-\ln 0{,}818 \approx 0{,}20$. Label 0 : $-\ln(1 - 0{,}818) = -\ln 0{,}182 \approx 1{,}70$, huit fois plus. La log-loss punit d'autant plus une erreur que le modèle en était sûr.
>
> </details>

**L'entraînement.** On cherche $\mathbf{w}$ et $b$ qui minimisent la **log-loss** moyenne du ch. 6 (la cross-entropy binaire) :

$$L(\mathbf{w}, b) = -\frac{1}{n} \sum_{i=1}^{n} \big[\thinspace y_i \log \hat p_i + (1 - y_i) \log(1 - \hat p_i) \thinspace\big].$$

La dérivée se simplifie remarquablement : pour un exemple, $\partial \ell / \partial z = \hat p - y$, l'erreur de probabilité. Par la règle de la chaîne,

$$\nabla_{\mathbf{w}} L = \frac{1}{n} \cdot \mathbf{X}^\top (\hat{\mathbf{p}} - \mathbf{y}), \qquad \frac{\partial L}{\partial b} = \frac{1}{n} \sum_i (\hat p_i - y_i),$$

et la descente de gradient du ch. 5 fait le reste. La log-loss est **convexe** : pas de minimum local piège. Le pas ressemble à la règle du perceptron, avec une probabilité $\hat p$ à la place d'une décision 0 ou 1 : chaque exemple pousse les poids proportionnellement à son erreur (∂ 13.8). Une manipulation du notebook te fait régler $w$ et $b$ à la main, puis laisser le gradient finir.

**La régularisation.** Si les classes sont **séparables** par un hyperplan, la log-loss baisse toujours quand on multiplie $\mathbf{w}$ par un grand nombre, et n'atteint jamais son minimum (∂ 13.8). On ajoute donc une pénalité $\frac{\alpha}{2} \lVert \mathbf{w} \rVert^2$ (Ridge, ch. 9), sur les poids seulement, pas sur $b$ ; comme pour Ridge, elle dépend de l'échelle des features : on **standardise** d'abord (ch. 12). Ta classe `LogisticRegression` (🔨 13.32) suit exactement ces formules.

> ⚠️ **Piège classique — la régularisation par défaut de scikit-learn** — `LogisticRegression()` pénalise **par défaut** (`C=1.0`, l'inverse de la force de pénalité : petit C, forte pénalité, comme pour les SVM). Ses poids sont plus petits que ceux d'une descente sans pénalité ; pour comparer, `C=np.inf`. Un `ConvergenceWarning` demande de standardiser ou d'augmenter `max_iter`.

> 🕰️ **Mise à jour (2026) — la régression logistique, baseline n° 1** — **En 2018 :** souvent absente des présentations, qui lui préféraient `RidgeClassifier`. · **Aujourd'hui :** `LogisticRegression` est la baseline par défaut des problèmes tabulaires et le point de départ des modèles de scoring (crédit, fraude, médecine) ; à plus de deux classes, elle optimise directement la loss **multinomiale** (softmax, ch. 17), et la version 1.8 remplace `penalty` par `l1_ratio` (le workbook a la 1.6.1 : ch. 15). · **Faut-il quand même l'apprendre ?** Oui : c'est un neurone sigmoïde entraîné avec une cross-entropy, la brique des réseaux des ch. 16 à 18. · *Source :* [`LogisticRegression` (scikit-learn 1.6)](https://scikit-learn.org/1.6/modules/generated/sklearn.linear_model.LogisticRegression.html).

## 13.3 · Les k plus proches voisins ⏩

**L'algorithme.** Les **k plus proches voisins** (*k-nearest neighbors*, kNN) classent un nouveau point en trois temps : calculer sa distance à **chaque** exemple d'entraînement, garder les $k$ plus proches, et leur faire **voter** leur classe. L'entraînement ne fait que mémoriser les données : l'algorithme est **paresseux** (*lazy*), tout le travail est repoussé à la prédiction.

```text
fit(X, y):                          # lazy: only store the training set
    keep a copy of X and y
predict_proba(x):
    d[i] <- distance(x, X[i]) for every training sample i
    nearest <- indices of the k smallest d (equal distances: lower index first)
    share[c] <- (number of neighbours of class c) / k      # or weighted by 1/d
predict(x):
    the class with the largest share (ties: the first class)
```

> ✋ **Arrête-toi — voter sur une droite** — Sur une droite, cinq exemples d'entraînement : 1 et 2 de classe 0 ; 4, 5 et 7 de classe 1. Quelle probabilité de la classe 1 donne un kNN au point $x = 3{,}2$ avec $k = 1$, $k = 3$ et $k = 5$ ?
> Écris ta réponse avant de lire la suite.
>
> <details><summary>Réponse</summary>
>
> Les distances valent 2,2 ; 1,2 ; 0,8 ; 1,8 et 3,8. Avec $k = 1$, le plus proche est 4 : probabilité 1. Avec $k = 3$, les voisins sont 4, 2 et 5 : $2/3$. Avec $k = 5$, tout le monde vote : $3/5$.
>
> </details>

**Distances.** La distance **euclidienne** $d(\mathbf{x}, \mathbf{z}) = \sqrt{\sum_j (x_j - z_j)^2}$ est celle de la règle graduée ; la distance de **Manhattan** $d_1(\mathbf{x}, \mathbf{z}) = \sum_j \lvert x_j - z_j \rvert$ additionne les écarts feature par feature, comme un trajet dans une ville en damier. Entre $(1, 2)$ et $(4, 6)$, la première vaut 5 et la seconde 7. Elles ne classent pas toujours les voisins dans le même ordre.

**Égalités et pondération.** À distances égales, ta librairie garde l'ordre des indices (un **tri stable**) ; une égalité de votes donne la **première** classe (d'où un $k$ impair à deux classes). Avec `weights="distance"`, un voisin pèse $1/d$ : dans le ✋, à $k = 3$, la classe 1 reçoit $1/0{,}8 + 1/1{,}8 \approx 1{,}806$ et la classe 0 $1/1{,}2 \approx 0{,}833$, d'où $1{,}806/2{,}639 \approx 0{,}684$.

**Choisir k.** Un petit $k$ suit chaque point : avec du bruit, la frontière devient déchiquetée, c'est de l'**overfitting** (avec $k = 1$, chaque point est son propre voisin : accuracy d'entraînement 1). Un grand $k$ lisse la frontière, mais finit par **éroder** les petites régions : quand $k$ dépasse environ le double du nombre de points d'un petit groupe isolé, ce groupe ne peut plus avoir la majorité, même en son centre, et il disparaît. Le bon $k$ se choisit par **validation croisée** (ch. 8), jamais sur l'accuracy d'entraînement, qui favorise toujours $k = 1$.

![Frontières d'un kNN sur trois classes qui se chevauchent, pour k = 1, 15 et 50 : îlots et dents de scie avec k = 1, frontières lisses avec un grand k](figures/knn_k.png)

*À regarder : les îlots de* $k = 1$ *autour des points isolés, puis des frontières de plus en plus lisses ; entre* $k = 15$ *et* $k = 50$*, l'accuracy d'entraînement ne bouge presque pas (0,78 et 0,79) : seule une validation dit lequel généralise le mieux.*

**Des features à la même échelle.** Une distance additionne les écarts de toutes les features : une masse en grammes écrase une longueur de bec en millimètres. Avant un kNN, on **standardise** (ch. 12, 🔁 13.R1), avec un scaler appris sur l'entraînement seul. Pour la même raison, une feature sans rapport avec la classe ajoute du bruit à toutes les distances.

**La malédiction de la dimension.** Quand le nombre de features augmente sans que le nombre d'exemples suive, les voisins s'éloignent et les distances se ressemblent toutes (ch. 7) : le vote des « plus proches » perd son sens. 🔬 13.15 le mesure en ajoutant des features de bruit à Penguins.

**Le coût.** Le kNN garde tout le jeu d'entraînement, et chaque prédiction calcule $n$ distances en dimension $p$ : jamais de boucle Python, mais du **broadcasting** ou un produit de matrices, par **batches** (🧮 13.9, 🛠️ 13.34 ; les voisins approchés des bases vectorielles sont au bonus B4).

<details>
<summary>📚 Pour aller plus loin — le coût d'un kNN : mémoire, temps, mesures et recherche approchée (≈ 6 min)</summary>

> 🧮 **Rappel maths — compter la mémoire et le temps d'un kNN** — Avec $n$ exemples de $p$ features, le kNN garde $n \times p$ nombres : 8 octets chacun en `float64`, 4 en `float32`, 1 en `uint8`. Une prédiction en force brute fait de l'ordre de $3np$ opérations (une soustraction, un carré et une addition par valeur), plus le tri des distances. *Mini-exemple :* $n = 200\ 000$ exemples de $p = 300$ features en `float32` occupent $200\ 000 \times 300 \times 4 = 240$ millions d'octets, soit 240 Mo ; une requête demande environ $1{,}8 \times 10^8$ opérations, soit environ 0,02 s à $10^{10}$ opérations par seconde ; un million de requêtes, environ cinq heures. Une régression logistique sur les mêmes données garde $p + 1 = 301$ nombres. 🧮 13.9 refait ces calculs pour MNIST.

**Accélérer.** L'identité $\lVert \mathbf{a} - \mathbf{b} \rVert^2 = \lVert \mathbf{a} \rVert^2 - 2 \cdot \mathbf{a} \cdot \mathbf{b} + \lVert \mathbf{b} \rVert^2$ ramène tout à un produit de matrices, plus rapide et moins gourmand en mémoire que le broadcasting, mais un peu moins précis : un carré de distance peut sortir légèrement négatif par arrondi (`np.maximum(…, 0)` avant la racine). Les structures d'arbres (KD-tree, ball tree) évitent de calculer toutes les distances en faible dimension ; au-delà de quelques dizaines de dimensions, on passe aux méthodes **approximatives**.

> 🧮 **Rappel outil — mesurer un temps d'exécution** — `time.perf_counter()` donne une horloge précise : `t0 = time.perf_counter()`, le calcul, puis `time.perf_counter() - t0` en secondes. Une seule mesure est bruitée : on répète et l'on garde le **minimum** ou la **médiane** (`timeit.repeat(lambda: f(X), number=10, repeat=5)`). Pour comparer deux versions, on vérifie d'abord qu'elles donnent le **même résultat** (`np.allclose`), puis on mesure sur des tailles croissantes. Une durée dépend de la machine : on la rapporte, on ne la compare pas d'un ordinateur à l'autre.

> 🕰️ **Mise à jour (2026) — les plus proches voisins à grande échelle** — **En 2018 :** la lenteur de la recherche est notée, sans méthode nommée. · **Aujourd'hui :** les **bases vectorielles** de la recherche sémantique et du RAG (bonus B4) cherchent parmi des millions d'**embeddings** des voisins **approchés** (*approximate nearest neighbors*, ANN), avec l'algorithme **HNSW** (des graphes de proximité superposés, un coût qui croît à peu près comme le logarithme du nombre de points) et des bibliothèques comme **Faiss**. · **Faut-il quand même l'apprendre ?** Oui : le kNN exact reste la référence qui mesure la qualité d'une recherche approchée, et un kNN sur des embeddings pré-entraînés est une baseline redoutable. · *Sources :* [Malkov et Yashunin, arXiv:1603.09320](https://arxiv.org/abs/1603.09320) ; [Faiss](https://github.com/facebookresearch/faiss).

</details>

**kNN et k-means.** Malgré leurs noms, ils n'ont presque rien en commun. Le kNN est **supervisé** : il utilise les labels, et son $k$ est un nombre de voisins. Le k-means du ch. 7 est **non supervisé** : il ignore les labels, et son $k$ est un nombre de groupes.

> ⚠️ **Piège classique — « le kNN ne trace pas de frontière »** — Il n'en **stocke** aucune, mais chaque point du plan reçoit une classe : une frontière existe, implicite, et l'on peut la dessiner (figure ci-dessus). Avec $k = 1$, elle suit les médiatrices entre points de classes différentes : le plan est découpé en **cellules de Voronoï**, une par exemple d'entraînement. Cette frontière peut prendre n'importe quelle forme, y compris plusieurs morceaux séparés pour une même classe.

## 13.4 · Les machines à vecteurs de support ⏩

**Quelle droite choisir ?** Deux nuages de points de classes différentes se séparent souvent par une infinité de droites. La meilleure est celle qui passe **le plus loin** des deux nuages : un nouveau point un peu décalé a alors le moins de chances de tomber du mauvais côté. Une **machine à vecteurs de support** (*support vector machine*, SVM) cherche exactement cette droite (un **hyperplan** en dimension $p$).

> ✋ **Arrête-toi — deux points, une droite** — Deux exemples seulement : A = (0, 0), de classe −1, et B = (4, 0), de classe +1. Quelle droite les sépare en passant le plus loin possible de chacun, et à quelle distance de A et de B passe-t-elle ?
> Écris ta réponse avant de lire la suite.
>
> <details><summary>Réponse</summary>
>
> La médiatrice $x_1 = 2$, à distance 2 de chacun : c'est la **marge**. Toute autre droite qui les sépare passe plus près de l'un des deux.
>
> </details>

Pour écrire « la plus loin » avec $\mathbf{w}$ et $b$, il faut savoir mesurer la distance d'un point à un hyperplan.

> 🧮 **Rappel maths — la distance d'un point à un hyperplan** — L'hyperplan d'équation $\mathbf{w} \cdot \mathbf{x} + b = 0$ a pour **vecteur normal** $\mathbf{w}$, et le signe de $f(\mathbf{x}) = \mathbf{w} \cdot \mathbf{x} + b$ dit de quel côté se trouve $\mathbf{x}$. La distance de $\mathbf{x}$ à l'hyperplan vaut $d = \lvert \mathbf{w} \cdot \mathbf{x} + b \rvert / \lVert \mathbf{w} \rVert$. Multiplier $\mathbf{w}$ et $b$ par un même nombre positif ne change ni l'hyperplan ni cette distance. Dans le ✋, la droite $x_1 = 2$ s'écrit avec $\mathbf{w} = (0{,}5 ;\ 0)$ et $b = -1$ : A et B donnent $f = \mp 1$, et la marge vaut $1/\lVert \mathbf{w} \rVert = 2$.

**La marge.** Codons les deux classes par $y = +1$ et $y = -1$. On choisit l'échelle de $\mathbf{w}$ et $b$ pour que les points les plus proches de l'hyperplan vérifient $\lvert \mathbf{w} \cdot \mathbf{x} + b \rvert = 1$ (comme dans l'exemple ci-dessus). Tous les points satisfont alors $y_i \cdot (\mathbf{w} \cdot \mathbf x_i + b) \ge 1$ : ils sont du bon côté, à distance au moins $1/\lVert \mathbf{w} \rVert$. Les deux hyperplans $\mathbf{w} \cdot \mathbf{x} + b = \pm 1$ (les pointillés des figures) délimitent une **bande** vide de largeur $2/\lVert \mathbf{w} \rVert$ ; la **marge** est la distance de la frontière à chaque bord, $1/\lVert \mathbf{w} \rVert$ (certains appellent marge la bande entière : précise laquelle tu emploies). Maximiser la bande revient à minimiser $\lVert \mathbf{w} \rVert$, d'où le **SVM à marge dure** :

$$\min_{\mathbf{w},\thinspace b}\ \tfrac12 \lVert \mathbf{w} \rVert^2 \quad \text{sous les contraintes} \quad y_i \cdot (\mathbf{w} \cdot \mathbf x_i + b) \ge 1 \ \text{ pour tout } i.$$

Les points posés sur les bords de la bande, pour lesquels la contrainte est une égalité, sont les **vecteurs de support** (« vecteur » veut dire ici « exemple ») : eux seuls fixent la solution. Retire un autre point : rien ne change. ✏️ 13.4 te fait vérifier une solution à la main.

**Quand les classes se chevauchent : la marge souple et C.** Si aucun hyperplan ne sépare les classes, le **SVM à marge souple** (Cortes et Vapnik, 1995) autorise des violations, mais les fait payer : chaque point reçoit une pénalité $\xi_i = \max\big(0,\ 1 - y_i \cdot (\mathbf{w} \cdot \mathbf x_i + b)\big)$, nulle s'il est hors de la bande et du bon côté, entre 0 et 1 s'il est dans la bande mais bien classé, supérieure à 1 s'il est mal classé. On minimise

$$\tfrac12 \lVert \mathbf{w} \rVert^2 + C \sum_i \xi_i.$$

La fonction $\max(0, 1 - y f)$ s'appelle la **hinge loss** (*charnière*). Un **grand C** rend chaque violation coûteuse, d'où une bande étroite (C infini : la marge dure) ; un **petit C** accepte des violations pour élargir la bande. Les vecteurs de support sont maintenant tous les points sur le bord, dans la bande ou du mauvais côté. C joue le rôle inverse de l'$\alpha$ de Ridge : petit C, forte régularisation. Comme pour le kNN, on **standardise** les features.

![(a) SVM à marge dure sur deux classes séparables : frontière, bords de la bande et vecteurs de support entourés ; (b) marge souple sur deux classes qui se chevauchent, avec C = 0,1 : beaucoup plus de vecteurs de support](figures/svm_marge.png)

*À regarder : à gauche, trois points entourés suffisent à fixer la frontière ; à droite, avec un petit C, la bande s'élargit et la plupart des points deviennent des vecteurs de support.*

> ⚠️ **Piège classique — C est un coût, pas une largeur** — « Grand C, grande zone dégagée » est faux : un grand C donne d'ordinaire une bande **plus étroite**, parce qu'il préfère rétrécir la marge plutôt que d'y laisser des points. Lis C comme le **prix** de chaque violation. La manipulation du notebook (après 📦 13.16) te le fait voir.

**Des frontières courbes : relever les données.** Un nuage d'une classe entouré d'un anneau de l'autre : aucune droite ne les sépare. Ajoutons à chaque point une troisième coordonnée qui croît avec sa distance au centre, $z = x_1^2 + x_2^2$ : l'anneau monte, le disque reste en bas, et un **plan** les sépare.

![Un disque entouré d'un anneau, vu d'en haut ; les points montent sur la surface z = x1² + x2², un plan horizontal les sépare, puis, vu d'en haut, ce plan coupe la surface selon un cercle](figures/anim_relevement.gif)

*Regarde l'anneau monter pendant que le disque reste au fond du bol : en 3D, un plan horizontal suffit, et vu d'en haut il redevient un cercle, une frontière courbe. — [version fixe](figures/anim_relevement.png) · [pas à pas](figures/anim_relevement_pas.png) · à ton rythme dans le notebook (cellule 🎞️)*

En général, une transformation $\varphi$ envoie les données dans un espace de plus grande dimension, où un hyperplan correspond à une frontière **courbe** dans l'espace de départ (🎨 13.17). Même idée en une dimension, sur la parabole $(x, x^2)$ :

![(a) Deux classes sur une droite, la classe 1 de part et d'autre de la classe 0 : aucun seuil unique ne les sépare ; (b) relevées sur la parabole (x, x²), elles se séparent par une droite horizontale, qui revient à deux seuils sur l'axe](figures/relevement.png)

*À regarder : une droite horizontale dans le plan relevé redescend en deux seuils sur l'axe de départ.*

**L'astuce du noyau.** Calculer $\varphi$ coûte cher : les transformations utiles ont beaucoup de coordonnées, parfois une infinité. Or l'entraînement et la prédiction d'un SVM s'écrivent uniquement avec des **produits scalaires** entre exemples : la prédiction prend la forme $f(\mathbf{x}) = \sum_{i \in \text{SV}} \alpha_i \cdot y_i \cdot \varphi(\mathbf x_i) \cdot \varphi(\mathbf{x}) + b$, où les $\alpha_i \ge 0$ ne sont non nuls que pour les vecteurs de support. Il suffit donc de savoir calculer $K(\mathbf{x}, \mathbf{z}) = \varphi(\mathbf{x}) \cdot \varphi(\mathbf{z})$, la fonction **noyau** (*kernel*), sans jamais construire $\varphi$ : c'est l'**astuce du noyau** (*kernel trick*). Le modèle garde ses vecteurs de support, dont le nombre grandit avec les données : un SVM à noyau est non paramétrique.

Par exemple, le **noyau polynomial** $K(\mathbf{x}, \mathbf{z}) = (\mathbf{x} \cdot \mathbf{z})^2$ donne le produit scalaire d'un relèvement à trois coordonnées sans le construire (encadré replié ci-dessous, ✏️ 13.5).

**Le noyau RBF et γ.** Le noyau le plus employé est le noyau **gaussien**, ou **RBF** (*radial basis function*) : $K(\mathbf{x}, \mathbf{z}) = e^{-\gamma \lVert \mathbf{x} - \mathbf{z} \rVert^2}$. C'est une mesure de **ressemblance** (1 pour deux points confondus, 0 au loin), et la prédiction devient une somme de « bosses » centrées sur les vecteurs de support. Le paramètre $\gamma > 0$ règle la **portée** de chaque bosse : avec un grand $\gamma$, un point ne ressemble qu'à ses voisins immédiats et la frontière épouse chaque exemple (overfitting, comme un kNN à petit $k$) ; avec un petit $\gamma$, la frontière est presque linéaire. *Mini-exemple :* pour deux points à distance 1, $K = e^{-\gamma}$, soit 0,90 avec $\gamma = 0{,}1$ et 0,37 avec $\gamma = 1$. C et $\gamma$ se règlent **ensemble**, par validation croisée sur une grille logarithmique (📦 13.18).

![Le noyau RBF en fonction de la distance entre deux points, pour γ = 0,1, 1 et 10 : plus γ est grand, plus la ressemblance chute vite](figures/noyau_rbf.png)

*À regarder : avec γ = 10, deux points à distance 1 ne se « ressemblent » déjà plus du tout.*

> ⚠️ **Piège classique — croire que le SVM choisit son noyau** — L'astuce rend calculable le relèvement du noyau que **tu** choisis (`kernel="linear"`, `"poly"`, `"rbf"`) ; c'est toi qui compares noyaux, C et $\gamma$ par validation croisée. `SVC` n'a qu'un noyau **par défaut** (`"rbf"`, `gamma="scale"`, C = 1).

<details>
<summary>📚 Pour aller plus loin — le noyau sur un exemple, plusieurs classes, probabilités, grands jeux (≈ 4 min)</summary>

> 🧮 **Rappel maths — l'astuce du noyau sur un exemple** — En dimension 2, posons $\varphi(\mathbf{x}) = (x_1^2,\ \sqrt 2 \cdot x_1 x_2,\ x_2^2)$. Alors $\varphi(\mathbf{x}) \cdot \varphi(\mathbf{z}) = (x_1 z_1 + x_2 z_2)^2 = (\mathbf{x} \cdot \mathbf{z})^2$ : le **noyau polynomial** de degré 2 donne le produit scalaire dans l'espace relevé à partir du seul produit scalaire de départ. *Mini-exemple :* $\mathbf{x} = (2, 0)$ et $\mathbf{z} = (1, 1)$ : $\varphi(\mathbf{x}) = (4, 0, 0)$, $\varphi(\mathbf{z}) = (1, \sqrt 2, 1)$, leur produit scalaire vaut 4, et $(\mathbf{x} \cdot \mathbf{z})^2 = 4$. Le nombre de coordonnées de $\varphi$ croît comme le carré de $p$ (plus de 5 000 pour $p = 100$), alors que le noyau ne demande qu'un produit scalaire et un carré. Les distances s'en déduisent : $\lVert \varphi(\mathbf{x}) - \varphi(\mathbf{z}) \rVert^2 = K(\mathbf{x}, \mathbf{x}) - 2K(\mathbf{x}, \mathbf{z}) + K(\mathbf{z}, \mathbf{z})$. ✏️ 13.5 te fait vérifier tout cela.

**Plusieurs classes et probabilités.** Un SVM sépare deux classes. Pour $K$ classes, `SVC` fait de l'**un-contre-un**, comme au ch. 7 : un SVM par paire de classes, soit $K(K-1)/2$ SVM, qui votent ; `LinearSVC`, lui, fait de l'un-contre-tous. Un SVM donne un score $f(\mathbf{x})$, pas une probabilité : `SVC(probability=True)` en fabrique une par une calibration (Platt), au prix d'une validation croisée interne qui ralentit l'entraînement, et ces probabilités peuvent contredire `predict` (l'option est dépréciée depuis la version 1.9 : on écrit `CalibratedClassifierCV(SVC(), ensemble=False)`).

> 🕰️ **Mise à jour (2026) — les SVM à noyau aujourd'hui** — **En 2018 :** le SVM à noyau est présenté comme un outil de premier plan. · **Aujourd'hui :** le temps d'entraînement de `SVC` croît **au moins comme le carré** du nombre d'exemples, impraticable au-delà de quelques dizaines de milliers : on passe alors à `LinearSVC` ou `SGDClassifier`, éventuellement après une approximation du noyau (`Nystroem`) ; sur le tabulaire, le gradient boosting (ch. 14) les a largement remplacés, et les réseaux sur les images. · **Faut-il quand même l'apprendre ?** Oui : marge, hinge loss et noyaux restent des idées centrales, et un SVM RBF bien réglé est une excellente baseline sur des jeux de taille moyenne (🏆 13.36). · *Source :* [`SVC` (scikit-learn 1.6)](https://scikit-learn.org/1.6/modules/generated/sklearn.svm.SVC.html).

</details>

## 13.5 · Les arbres de décision ⏩

**L'idée : le jeu des 20 questions.** On devine un objet en posant des questions à réponse oui ou non. Un **arbre de décision** fait de même avec un exemple : à chaque étape, il pose une question sur une feature, du type « $x_j \le s$ ? », et suit la branche « oui » ou « non » jusqu'à une **feuille**, qui donne la prédiction.

| terme | sens | dans scikit-learn et ta librairie |
|---|---|---|
| **nœud** | une case de l'arbre ; les liens entre nœuds sont des **arêtes** | `tree_.node_count` ; `tree.Node` |
| **racine** | le nœud du haut, par où entre chaque exemple | `tree_` nœud 0 ; `root_` |
| **nœud interne** | un nœud qui pose une question « $x_j \le s$ ? » et a deux **enfants** | `tree_.feature`, `tree_.threshold` ; `Node.feature`, `Node.threshold` |
| **feuille** | un nœud sans enfant, qui donne la prédiction | `get_n_leaves()` ; `Node.left is None` |
| **profondeur** | pour un nœud, le nombre d'arêtes jusqu'à la racine (0 pour elle) ; pour l'arbre, la plus grande profondeur d'une feuille | `get_depth()` |

Un arbre **binaire** (chaque nœud interne a exactement deux enfants) a toujours **une feuille de plus que de nœuds internes**, et un arbre de profondeur $D$ a au plus $2^D$ feuilles.

**Prédire.** Chaque feuille garde les **proportions des classes** de ses exemples d'entraînement : un nouvel exemple descend jusqu'à sa feuille, `predict_proba` renvoie ces proportions, `predict` la classe majoritaire. Une comparaison par niveau suffit.

![Un arbre de profondeur 2 dessiné par plot_tree de scikit-learn : chaque nœud indique sa question, son impureté de Gini, son nombre d'exemples et ses effectifs par classe](figures/arbre_schema.png)

*À regarder : à la racine, 240 exemples (113 et 127) et la question « x2 ≤ 4,313 ? » ; la branche True part à gauche, et les feuilles sont d'autant plus foncées qu'elles sont pures.*

**La construction : d'un bloc, de haut en bas, gloutonne.** On cherche la meilleure question pour la racine sur **tous** les exemples, on les répartit entre les deux enfants, puis on recommence dans chaque enfant. Chaque question est choisie au mieux **sur le moment**, sans revenir en arrière : rien ne garantit l'arbre le plus petit ou le plus juste (trouver l'arbre optimal est un problème combinatoire très difficile). Les feuilles ne gardent que des **proportions** : un arbre est bien plus léger qu'un kNN. Ta librairie s'arrête dès qu'aucun split n'a un gain **strictement** positif (scikit-learn accepte un gain nul : sur un « ou exclusif » de quatre points, elle seule fait un arbre).

```text
fit(X, y):  root_ <- build(all the samples, depth=0)
build(samples, depth):
    if the samples are pure, or depth == max_depth, or len(samples) < min_samples_split:
        return a leaf (class proportions of the samples)
    (j, s, gain) <- best_split(samples)          # best question "x_j <= s ?"
    if there is no split with a positive gain:
        return a leaf
    left  <- the samples with x_j <= s
    right <- the other samples
    return a node(j, s, build(left, depth + 1), build(right, depth + 1))
```

**Classification et régression.** Les arbres de scikit-learn et de ta librairie suivent la méthode **CART** (*classification and regression trees*, Breiman et coll., 1984), qui fait aussi des **arbres de régression** : une feuille y prédit la **moyenne** des cibles de ses exemples (encadré replié du §13.5.2). Les ensembles du ch. 14 se servent des deux.

### 13.5.1 · Construire un arbre ⏩

Chaque question « $x_j \le s$ ? » coupe une région par un hyperplan **parallèle à un axe** : en dimension 2, une droite verticale ou horizontale. Un arbre découpe donc l'espace en **rectangles**, une feuille par rectangle. Une frontière oblique se paie cher : l'arbre l'approche par un **escalier**, d'autant plus fin qu'il est profond.

![Un arbre pousse sur 240 points de part et d'autre d'une frontière diagonale, avec quelques labels inversés : à la racine, les coupes candidates en gris et la meilleure en tirets avec son gain de Gini ; puis un niveau par image, des rectangles de plus en plus fins ; à droite, l'accuracy d'entraînement monte jusqu'à 1 pendant que celle de validation plafonne puis baisse](figures/anim_arbre_pousse.gif)

*Regarde les rectangles fins qui apparaissent autour des points bruités dans les derniers niveaux, pendant que la courbe de validation redescend : l'overfitting naît dans les niveaux profonds. — [version fixe](figures/anim_arbre_pousse.png) · [pas à pas](figures/anim_arbre_pousse_pas.png) · à ton rythme dans le notebook (cellule 🎞️)*

**Un arbre surapprend.** Sans limite, l'arbre coupe jusqu'à ce que chaque feuille soit **pure** : il classe parfaitement l'entraînement en isolant chaque point bruité dans son propre petit rectangle. De futurs points qui tomberont dans ces rectangles seront mal classés : c'est de l'**overfitting**, au sens du ch. 9, un modèle à faible biais et à forte **variance**.

**Un arbre est instable.** Deux tirages de 70 % des mêmes données bruitées donnent deux arbres nettement différents : changer la première question change tout ce qui en dépend. 🔬 13.19 mesure cette instabilité. C'est justement cette variance qu'exploitent les **ensembles** du ch. 14 : moyenner de nombreux arbres différents réduit la variance sans beaucoup augmenter le biais.

**Ce qui ne compte pas pour un arbre.** Une question « $x_j \le s$ ? » ne dépend que de l'**ordre** des valeurs de $x_j$ : standardiser ne change pas l'arbre, et les points aberrants des features le gênent peu. En revanche, il ne sait pas **extrapoler** : un arbre de régression ne prédit jamais au-delà des cibles vues.

### 13.5.2 · Choisir les splits ⏩

Pour chaque nœud, il faut choisir une feature $j$ et un seuil $s$. Pour une feature dont les exemples du nœud prennent $m$ valeurs distinctes, on n'essaie que les $m - 1$ seuils situés **au milieu** de deux valeurs consécutives triées (3,5 entre 3 et 4) : tout autre seuil entre ces deux valeurs donnerait la même partition. On essaie toutes les features et tous ces seuils, et l'on garde la question de meilleur **gain**.

> ✋ **Arrête-toi — un split qui isole un seul point** — Un nœud de 100 exemples, 50 de chaque classe. Le split A envoie à gauche **un seul** exemple (de classe 0) et les 99 autres à droite ; le split B fait deux enfants de 50 exemples, (40, 10) et (10, 40). Lequel apprend le plus ? Devine d'abord, puis vérifie avec Gini ($1 - \sum_c p_c^2$) et le gain pondéré de l'encadré suivant.
> Écris ta réponse avant de lire la suite.
>
> <details><summary>Réponse</summary>
>
> B, de loin : chaque enfant a $G = 1 - 0{,}8^2 - 0{,}2^2 = 0{,}32$, d'où un gain de $0{,}5 - 0{,}32 = 0{,}18$. Pour A, l'enfant pur ne pèse que 1/100 et l'autre reste presque à 50/50 : gain d'environ 0,005.
>
> </details>

> 🧮 **Rappel maths — impuretés et gain d'un split** — Soit $p_c$ la proportion de la classe $c$ parmi les exemples d'un nœud. Deux mesures d'**impureté**, nulles pour un nœud pur et maximales quand les classes sont à égalité :
> - l'**impureté de Gini** $G = 1 - \sum_c p_c^2$ : la probabilité que deux exemples tirés au hasard (avec remise) dans le nœud soient de classes différentes, ou de se tromper en répondant une classe **tirée au hasard** selon les proportions du nœud ; son maximum vaut $1 - 1/K$ ;
> - l'**entropie** $H = -\sum_c p_c \log_2 p_c$, en bits, avec $0 \log 0 = 0$ (ch. 6) ; son maximum vaut $\log_2 K$.
>
> *Mini-exemple :* un nœud à 30 % et 70 % a $G = 1 - 0{,}09 - 0{,}49 = 0{,}42$ et $H \approx 0{,}881$ bit. Un split envoie $n_G$ des $n$ exemples à gauche et $n_D$ à droite ; son **gain** est la baisse d'impureté, chaque enfant pesant selon sa **part des exemples** :
> $$\text{gain} = I(\text{parent}) - \frac{n_G}{n} \cdot I(\text{gauche}) - \frac{n_D}{n} \cdot I(\text{droite}).$$
> Avec l'entropie, ce gain s'appelle le **gain d'information** (*information gain*). *Mini-exemple :* 8 exemples, 4 de chaque classe ($G = 0{,}5$), coupés en (3, 1) et (1, 3) : chaque enfant a $G = 0{,}375$, d'où un gain de Gini de $0{,}125$ ; en entropie, $1 - 0{,}811 = 0{,}189$ bit. Avec des **poids** d'exemples (`sample_weight`, dont AdaBoost aura besoin au ch. 14), on remplace partout les comptes par des sommes de poids.

![Trois mesures d'impureté d'un nœud à deux classes selon la proportion p₁ de la classe 1 : l'entropie (et l'entropie divisée par deux), l'impureté de Gini et le taux d'erreur](figures/impuretes.png)

*À regarder : l'entropie divisée par deux colle presque à Gini ; le taux d'erreur, lui, est une ligne brisée.*

**Gini ou entropie ?** Les deux courbes ont la même forme et choisissent le même split dans la grande majorité des cas ; Gini, sans logarithme, est un peu plus rapide, et c'est le défaut de scikit-learn. Le **taux d'erreur** $1 - \max_c p_c$ paraît plus naturel mais choisit mal : sa courbe est en ligne brisée, si bien qu'un split qui ne change la classe majoritaire d'aucun enfant a un gain nul, même s'il rend un enfant pur. *Mini-exemple :* un nœud (80, 20) coupé en (50, 0) et (30, 20) garde un taux d'erreur de 0,2 (gain nul), alors que Gini passe de 0,32 à 0,24 (gain 0,08). La manipulation du notebook (avant 🔨 13.20) te fait chercher ces splits.

> ⚠️ **Piège classique — additionner les impuretés des enfants** — Le gain ne compare pas la **somme** des impuretés des enfants à celle du parent : il faut les **pondérer** par la part des exemples de chaque enfant. Sans pondération, la somme des entropies des enfants dépasse souvent celle du parent même pour un bon split ($2 \times 0{,}811 = 1{,}62$ bit contre 1 bit dans le mini-exemple), alors qu'un split qui isole un seul exemple garde une somme proche de celle du parent : la règle préférerait le mauvais split. Et l'impureté de Gini n'est le taux d'erreur d'aucune réponse fixe (✏️ 13.2).

<details>
<summary>📚 Pour aller plus loin — arbres de régression, coût d'un split et critères de scikit-learn (≈ 4 min)</summary>

**Arbres de régression.** Pour une cible réelle, l'impureté d'un nœud est la **variance** de ses cibles, $\frac1n \sum_i (y_i - \bar y)^2$, et le gain est la baisse de variance pondérée, avec la même formule. *Mini-exemple :* un nœud de cibles 2, 4 et 9 a pour moyenne 5 et pour variance $26/3 \approx 8{,}67$ ; le split $\lbrace 2, 4\rbrace$ et $\lbrace 9\rbrace$ laisse les variances 1 et 0, d'où un gain de $8{,}67 - \frac23 \times 1 = 8$. C'est le critère `squared_error` de scikit-learn, et ta classe `DecisionTreeRegressor` (🔨 13.26, en prologue du ch. 14).

**Le coût.** Pour un nœud de $n$ exemples, essayer tous les seuils d'une feature revient à trier ses valeurs ($n \log n$), puis à balayer les seuils dans l'ordre en mettant à jour les effectifs des deux enfants : chaque candidat se calcule alors en temps constant. Une version naïve, qui recalcule les deux impuretés pour chaque seuil, coûte $n^2$ par feature (🔨 13.22, 🔬 13.35).

> 🕰️ **Mise à jour (2026) — les critères de scikit-learn** — **En 2018 :** le gain d'information est décrit sans dire comment le demander à une bibliothèque. · **Aujourd'hui :** `DecisionTreeClassifier` accepte `criterion="gini"` (défaut), `"entropy"` et `"log_loss"` (alias, depuis la 1.1), avec des impuretés en **bits** ; les features sont **mélangées au hasard** à chaque nœud, même avec `splitter="best"`, si bien que deux questions de même gain se départagent selon `random_state` (ta librairie : le plus petit indice). · **Faut-il quand même l'apprendre ?** Oui : coder le gain toi-même (🔨 13.20) est le meilleur moyen de comprendre ce que l'arbre optimise. · *Source :* [`DecisionTreeClassifier` (scikit-learn 1.6)](https://scikit-learn.org/1.6/modules/generated/sklearn.tree.DecisionTreeClassifier.html).

</details>

### 13.5.3 · Limiter l'overfitting ⏩

L'overfitting naît dans les niveaux profonds de l'arbre. Deux familles de remèdes.

**Arrêter plus tôt (pré-élagage).** On empêche l'arbre de pousser : une **profondeur maximale** (`max_depth`) ; un nombre minimal d'exemples pour découper un nœud (`min_samples_split`) ; un nombre minimal d'exemples dans chaque **feuille** (`min_samples_leaf`), qui interdit les splits isolant un ou deux points ; un gain minimal (`min_impurity_decrease`) ; un nombre maximal de feuilles (`max_leaf_nodes`). Ces **hyperparamètres** se choisissent par validation croisée, en traçant le score de validation selon la profondeur (une courbe de validation, ch. 9). Leur défaut : un split peu utile en apparence peut ouvrir la voie à d'excellents splits plus bas (le « ou exclusif »), et l'arrêt précoce les manque.

**Faire pousser puis couper (élagage).** On construit l'arbre complet, puis on retire les sous-arbres qui n'apportent pas assez : c'est l'**élagage** (*pruning*). La méthode de CART, celle de scikit-learn, est l'**élagage coût-complexité** : pour un arbre $T$, on pénalise son erreur $R(T)$ par son nombre de feuilles $\lvert T \rvert$,
$$R_\alpha(T) = R(T) + \alpha \cdot \lvert T \rvert,$$
et l'on garde le sous-arbre qui minimise ce coût. Plus $\alpha$ (`ccp_alpha`) est grand, plus l'arbre élagué est petit. *Mini-exemple :* un sous-arbre de 5 feuilles commet une erreur de 0,08 ; remplacé par une seule feuille, l'erreur monte à 0,13. Le sous-arbre l'emporte tant que $0{,}08 + 5\alpha < 0{,}13 + \alpha$, soit $\alpha < 0{,}0125$ : au-delà, on le coupe. Dans scikit-learn, $R$ est l'impureté totale des feuilles, pondérée par leur part des exemples, et `cost_complexity_pruning_path` donne la suite des $\alpha$ où l'arbre perd une branche (📦 13.23).

**L'importance des features.** Un arbre mesure la contribution de chaque feature : la somme des gains de ses splits, chacun pondéré par la part des exemples qui atteignent le nœud, puis normalisée (`feature_importances_`, dite MDI). C'est un résumé commode, mais **biaisé** : calculé sur l'entraînement, il favorise les features qui offrent beaucoup de seuils (des valeurs presque toutes distinctes), même sans rapport avec la cible. On lui préfère souvent l'importance par permutation, mesurée sur la validation (ch. 14, bonus B6).

<details>
<summary>📚 Pour aller plus loin — élagage et valeurs manquantes dans scikit-learn (≈ 1 min)</summary>

> 🕰️ **Mise à jour (2026) — élagage et valeurs manquantes** — **En 2018 :** l'élagage est décrit sans méthode, sur des données supposées complètes. · **Aujourd'hui :** scikit-learn élague par coût-complexité depuis la version 0.22 (`ccp_alpha`) ; depuis la 1.3, ses arbres acceptent des **NaN** (chaque seuil essaie d'envoyer les valeurs manquantes à gauche puis à droite), si bien qu'imputer avant un arbre n'est plus obligatoire. Ta librairie, plus simple, refuse les NaN. · **Faut-il quand même l'apprendre ?** Oui : limiter et élaguer reviennent dans tous les ensembles d'arbres (ch. 14). · *Source :* [notes de version 1.3](https://scikit-learn.org/1.6/auto_examples/release_highlights/plot_release_highlights_1_3_0.html).

</details>

## 13.6 · Naïve Bayes ⏩

**Un filtre anti-spam à trois mots.** Sur des messages déjà triés, on a compté la part des spams et la fréquence de chaque mot dans les spams et dans les autres. Pour un nouveau message, on compare $P(\text{spam})$ fois la probabilité de ses mots dans un spam, et la même chose pour un message normal.

> ✋ **Arrête-toi — spam ou pas ?** — $P(\text{spam}) = 0{,}3$. Dans un spam, « gratuit » apparaît avec la probabilité 0,4 et « urgent » 0,5 ; dans un message normal, 0,02 et 0,1. Un message contient les deux mots. En multipliant ces nombres comme si les mots étaient indépendants, quel score pour chaque classe, et quelle décision ?
> Écris ta réponse avant de lire la suite.
>
> <details><summary>Réponse</summary>
>
> Spam : $0{,}3 \times 0{,}4 \times 0{,}5 = 0{,}06$. Normal : $0{,}7 \times 0{,}02 \times 0{,}1 = 0{,}0014$. Spam, avec un posterior $0{,}06 / 0{,}0614 \approx 0{,}98$ : c'est exactement Naïve Bayes.
>
> </details>

Pourquoi multiplier ? Estimer la probabilité de **chaque combinaison** de mots demanderait des exemples de chacune : avec 20 mots, plus d'un million de combinaisons par classe. Le produit remplace cette table impossible par $p$ probabilités à une dimension. C'est la règle de Bayes du ch. 4,
$$P(c \mid \mathbf{x}) = \frac{P(c) \cdot P(\mathbf{x} \mid c)}{P(\mathbf{x})},$$
où le **prior** $P(c)$ est la fréquence de la classe dans l'entraînement, et le dénominateur, le même pour toutes les classes, ne sert qu'à normaliser. Tout le travail est dans la **vraisemblance** $P(\mathbf{x} \mid c)$, que Naïve Bayes découpe grâce à une hypothèse forte.

> 🧮 **Rappel maths — l'indépendance conditionnelle** — Deux features $x_1$ et $x_2$ sont **indépendantes sachant la classe** si, **à l'intérieur de chaque classe**, connaître l'une n'apprend rien sur l'autre : $P(x_1, x_2 \mid c) = P(x_1 \mid c) \cdot P(x_2 \mid c)$. Ce n'est pas l'indépendance tout court, et aucune des deux n'entraîne l'autre. *Mini-exemple :* chez des enfants de 6 à 12 ans, la pointure et le niveau de lecture sont liés, parce que les deux augmentent avec l'âge ; parmi les enfants d'un même âge, ils ne le sont presque plus. Avec $p$ features conditionnellement indépendantes, $P(\mathbf{x} \mid c) = \prod_{j=1}^{p} P(x_j \mid c)$.

**Le classifieur.** Sous cette hypothèse, $P(c \mid \mathbf{x}) \propto P(c) \prod_{j} P(x_j \mid c)$, et Naïve Bayes prédit la classe de plus grand posterior. L'hypothèse est presque toujours **fausse** (chez les manchots, la nageoire et la masse restent corrélées à l'intérieur de chaque espèce). Il reste à choisir la forme des lois $P(x_j \mid c)$ : une loi normale pour des mesures (Naïve Bayes **gaussien**), une loi multinomiale pour des comptes de mots ou de lettres (Naïve Bayes **multinomial**), une loi de Bernoulli pour des features 0/1.

> ⚠️ **Piège classique — ce qui est « naïf »** — C'est l'hypothèse d'**indépendance conditionnelle** des features sachant la classe, et elle seule. Le prior $P(c)$ n'a rien de naïf : il est **estimé sur les données** (la fréquence des classes), comme les moyennes et les variances des gaussiennes. Et ces hypothèses se **vérifient** : corrélations entre features à l'intérieur de chaque classe, histogramme d'une feature par classe.

**Naïve Bayes gaussien.** Pour chaque classe $c$ et chaque feature $j$, on estime la moyenne $\mu_{cj}$ et la variance $\sigma_{cj}^2$ des valeurs de la feature $j$ chez les exemples de la classe $c$ (en divisant par $n_c$). Avec $K$ classes et $p$ features, le modèle garde $2Kp$ nombres plus $K$ priors : il est **paramétrique** et s'entraîne en un seul passage. Contre une variance nulle (une feature constante dans une classe), on ajoute à toutes un petit $\varepsilon$ (`var_smoothing`).

> 🧮 **Rappel maths — la log-densité gaussienne** — La densité de la loi normale (ch. 2) est $\mathcal{N}(x;\ \mu, \sigma^2) = \frac{1}{\sqrt{2\pi\sigma^2}} \cdot e^{-(x - \mu)^2 / (2\sigma^2)}$. Comme Naïve Bayes multiplie des dizaines de densités, on additionne leurs **logarithmes** : $\log \mathcal{N}(x;\ \mu, \sigma^2) = -\tfrac12 \log(2\pi\sigma^2) - \frac{(x - \mu)^2}{2\sigma^2}$. *Mini-exemple :* $x = 12$, $\mu = 10$, $\sigma^2 = 4$ donnent $\approx -2{,}112$. Une densité n'est pas une probabilité : elle peut dépasser 1 (pour $\sigma^2 = 0{,}01$, environ 3,99 au centre), et son logarithme peut être positif. Le terme $-\frac{(x - \mu)^2}{2\sigma^2}$ est quadratique en $x$ : la frontière d'un Naïve Bayes gaussien est **quadratique** (une droite seulement si chaque feature a la même variance dans toutes les classes).

![Naïve Bayes gaussien à une feature : en haut, prior × densité de chaque classe (la classe 1 est plus étalée) ; en bas, le posterior de la classe 1, qui dépasse 0,5 des deux côtés : deux seuils](figures/nb_posterieur.png)

*À regarder : la classe 1, plus étalée, l'emporte des deux côtés de la classe 0 : la frontière est faite de **deux** seuils.*

**Calculer en log-probabilités.** Un produit de 784 densités de l'ordre de 0,01 vaut $10^{-1568}$, sous le plus petit `float64` ($10^{-308}$) : 0 pour toutes les classes. On calcule donc les **log-probabilités jointes** $\ell_c = \log P(c) + \sum_j \log P(x_j \mid c)$, qui suffisent pour choisir la classe. Pour les posteriors, on normalise : $\log P(c \mid \mathbf{x}) = \ell_c - \log \sum_{c'} e^{\ell_{c'}}$, avec l'**astuce logsumexp** du ch. 4 : en notant $m = \max_c \ell_c$, $\log \sum_c e^{\ell_c} = m + \log \sum_c e^{\ell_c - m}$. *Mini-exemple :* pour $\ell = (-1000, -1001)$, le calcul direct donne $\log 0 = -\infty$ ; l'astuce donne $-1000 + \log(1 + e^{-1}) \approx -999{,}687$, et les posteriors 0,731 et 0,269 (🔨 13.28).

**Naïve Bayes multinomial et lissage.** Pour des **comptes** (les occurrences de chaque mot, ou de chaque lettre, d'un texte), on estime la probabilité $\theta_{cj}$ du mot $j$ dans la classe $c$ par sa part des occurrences de la classe, et la log-probabilité jointe d'un texte de comptes $\mathbf{x}$ vaut $\log P(c) + \sum_j x_j \log \theta_{cj}$. Un mot jamais vu dans une classe y a $\theta_{cj} = 0$, et **un seul** de ces mots rend la classe impossible : le **lissage de Laplace** ajoute 1 à chaque compte (encadré replié ci-dessous, ✏️ 13.6, 🔨 13.29).

**Pourquoi ça marche quand même.** Pour **classer**, il suffit que la bonne classe ait le plus grand posterior, pas que ce posterior soit exact (Domingos et Pazzani, 1997) : des features corrélées poussent les probabilités vers 0 ou 1, mais déplacent rarement le maximum. Naïve Bayes est un **bon classifieur** mais un **mauvais estimateur** de probabilités, fiable avec peu d'exemples, d'où son succès sur les textes.

<details>
<summary>📚 Pour aller plus loin — le lissage en détail, des textes aux comptes, les variantes de scikit-learn (≈ 5 min)</summary>

> 🧮 **Rappel maths — le lissage de Laplace** — Le **lissage additif** ajoute $\alpha > 0$ à chaque compte : $\hat\theta_{cj} = \frac{N_{cj} + \alpha}{N_c + \alpha \cdot p}$. Avec $\alpha = 1$, c'est le **lissage de Laplace** ; avec $0 < \alpha < 1$, celui de Lidstone (le ch. 6 appelait lissage de Laplace ce même calcul, quel que soit $\alpha$). Les $\hat\theta_{cj}$ d'une classe font toujours 1 au total, et aucun n'est nul. *Mini-exemple :* un mot vu 9 fois sur 200 passe de $9/200 = 0{,}045$ à $10/250 = 0{,}04$ : le lissage retire un peu de probabilité aux mots fréquents pour en donner aux mots rares. Avec $\alpha = 1$, $\hat\theta_{cj}$ est aussi la moyenne du posterior sous un prior uniforme (la formule $\frac{h+1}{n+2}$ de Laplace, ch. 4, étendue à $p$ mots).

> 🧮 **Rappel outil — des textes aux comptes de mots** — Le **sac de mots** (*bag of words*) garde combien de fois chaque mot apparaît et oublie leur ordre : `CountVectorizer` apprend le vocabulaire sur l'entraînement (`fit`) et renvoie une matrice creuse de comptes (`transform`). La pondération **TF-IDF** baisse le poids des mots présents partout : `TfidfVectorizer` multiplie chaque compte par $\mathrm{idf}(t) = \ln\frac{1 + n}{1 + \mathrm{df}(t)} + 1$ ($n$ documents, $\mathrm{df}(t)$ ceux qui contiennent le mot $t$), puis divise chaque vecteur par sa norme. *Mini-exemple :* sur 3 documents, un mot présent dans un seul a $\mathrm{idf} = \ln 2 + 1 \approx 1{,}693$, un mot présent partout a $\mathrm{idf} = 1$. Un vectoriseur s'apprend sur l'entraînement seul (ch. 12). 📦 13.30 compare ces représentations sur des phrases de Holmes.

**Des réglages, malgré tout.** Naïve Bayes a peu de réglages, mais il en a : `var_smoothing`, $\alpha$ et `fit_prior`, des priors imposés, et le choix de la variante ; un $\alpha$ trop grand écrase les différences entre classes. En grande dimension, ce qui l'aide n'est pas l'éloignement des exemples (il ne mesure aucune distance), mais le fait d'estimer une loi à une dimension par feature et par classe, une tâche facile même avec beaucoup de features.

> 🕰️ **Mise à jour (2026) — Naïve Bayes dans scikit-learn** — **En 2018 :** une seule variante, gaussienne, présentée sans réglage. · **Aujourd'hui :** cinq variantes : `GaussianNB`, `MultinomialNB`, `ComplementNB` (plus robuste aux classes déséquilibrées, souvent meilleur sur les textes), `BernoulliNB` et `CategoricalNB` ; depuis la 1.4, `alpha` est utilisé tel quel, même très petit (`force_alpha=True`) ; la documentation prévient que ses probabilités sont à recalibrer (`CalibratedClassifierCV`, ch. 15). · **Faut-il quand même l'apprendre ?** Oui : c'est la baseline la plus rapide pour les textes, et un exercice parfait pour manier les log-probabilités. · *Source :* [guide utilisateur, section 1.9](https://scikit-learn.org/1.6/modules/naive_bayes.html).

</details>

## 13.7 · Bilan : choisir un classifieur ⏩

Le tableau compare les cinq classifieurs du chapitre, pour $n$ exemples de $p$ features.

| | kNN | SVM à noyau | arbre de décision | Naïve Bayes | régression logistique |
|---|---|---|---|---|---|
| famille | non paramétrique | non paramétrique | non paramétrique | paramétrique | paramétrique |
| entraînement | instantané (stockage) | lent : au moins $n^2$ | rapide : de l'ordre de $p \cdot n \log n$ par niveau | très rapide : un passage | rapide (descente de gradient, convexe) |
| prédiction | lente : $n$ distances | moyenne : un noyau par vecteur de support | très rapide : une question par niveau | très rapide | très rapide : un produit scalaire |
| mémoire | tout le jeu d'entraînement | les vecteurs de support (souvent beaucoup) | les nœuds | $2Kp$ nombres | $p + 1$ nombres (par classe au-delà de deux) |
| mise à l'échelle | indispensable | indispensable | inutile | inutile (gaussien) | recommandée |
| réglages principaux | $k$, distance, pondération | C, noyau, $\gamma$ | profondeur, taille des feuilles, `ccp_alpha` | `var_smoothing`, $\alpha$ | C (pénalité) |
| frontière | quelconque | quelconque (selon le noyau) | en escalier, parallèle aux axes | quadratique (gaussien) | linéaire |
| probabilités | parts de votes, grossières | par calibration seulement | proportions des feuilles, grossières | souvent trop sûres d'elles | souvent bien calibrées |
| explicabilité | « ces exemples-là te ressemblent » | faible | forte (pour un petit arbre) | moyenne | forte (un poids par feature) |

**Comment choisir.** On en essaie plusieurs, bien réglés, en **validation croisée** sur les mêmes folds (ch. 8), et l'on garde le meilleur compromis entre score, coûts et contraintes. Quelques règles de départ : sur des données tabulaires, commencer par une régression logistique et un arbre peu profond, puis passer aux ensembles d'arbres (ch. 14) ; sur des textes, Naïve Bayes et la régression logistique sur TF-IDF ; sur des données de taille moyenne avec une frontière complexe, un SVM RBF ou un kNN, après standardisation. Un SVM **à noyau** n'est pas léger : il garde tous ses vecteurs de support, une part importante du jeu d'entraînement quand les classes se chevauchent. Quand chaque décision doit être expliquée à la personne concernée, choisis un modèle **lisible** (petit arbre, régression logistique), quitte à perdre un peu d'accuracy ; le bonus B6 traite l'explicabilité et le droit (🗣️ 13.10 et ⚖️ 13.11 te font peser ce choix). L'arbre « quel modèle supervisé ? » de [`annexes/quel_modele_quand.md`](../../annexes/quel_modele_quand.md#supervise) résume ces règles (le ch. 15 le dessine).

<details>
<summary>📚 Pour aller plus loin — expliquer une décision : le droit et les outils (≈ 2 min)</summary>

> 🕰️ **Mise à jour (2026) — expliquer les décisions d'un modèle** — **En 2018 :** les arbres sont recommandés parce que leurs décisions se racontent comme une suite de questions. · **Aujourd'hui :** c'est aussi une affaire de droit. Le RGPD (article 22) donne le droit de ne pas faire l'objet d'une décision « fondée exclusivement sur un traitement automatisé » qui produit des effets juridiques ou affecte la personne de manière significative, avec une intervention humaine, un point de vue et une contestation possibles ; le règlement européen sur l'IA (*AI Act*) classe le score de crédit parmi les systèmes **à haut risque** (annexe III, point 5 b), et son article 86 donne droit à des explications claires sur le rôle du système et les principaux éléments de la décision (son calendrier d'application a été discuté : vérifie-le avant de le citer). Côté technique, des outils **post hoc** expliquent aussi des modèles opaques (permutation, SHAP, explications locales, bonus B6), mais une explication post hoc reste une approximation du modèle. · **Faut-il quand même l'apprendre ?** Oui : un modèle lisible par construction reste le choix le plus sûr quand chaque décision doit être justifiée ; on cite le droit avec prudence, sans se substituer à un juriste. · *Sources :* [RGPD, article 22](https://www.leto.legal/articles-rgpd/article-22) ; [AI Act, article 86](https://artificialintelligenceact.eu/article/86/).

</details>

## Les pièges classiques ⚠️ (récapitulatif)

| Piège | Exemple | Ce qu'il faut faire |
|---|---|---|
| kNN ou SVM sans mise à l'échelle | la masse en grammes décide seule des voisins | `StandardScaler` appris sur l'entraînement, dans un `Pipeline` |
| choisir $k$, C ou la profondeur sur l'accuracy d'entraînement | « $k = 1$ est parfait : 100 % » | validation croisée ; l'entraînement favorise toujours le modèle le plus souple |
| additionner les impuretés des enfants | gain = $I(\text{parent}) - I(G) - I(D)$ | pondérer chaque enfant par sa part des exemples |
| lire C comme une largeur de marge | « grand C, grande zone dégagée » | grand C : violations chères, bande plus étroite |
| un $\gamma$ trop grand | 100 % en entraînement, des îlots autour de chaque point | baisser $\gamma$ (ou C) ; validation croisée |
| un arbre sans aucune limite | des feuilles d'un seul exemple | `max_depth`, `min_samples_leaf` ou `ccp_alpha`, par validation croisée |
| se fier aux `feature_importances_` d'un arbre profond | un identifiant en tête des importances | permutation sur la validation ; retirer les colonnes qui identifient les lignes (🐛 13.21) |
| multiplier des probabilités | `np.prod(probas)` qui vaut 0 pour toutes les classes | additionner des log-probabilités, normaliser avec logsumexp |
| oublier le lissage | un mot absent d'une classe rend cette classe impossible | $\alpha > 0$, réglé par validation croisée |

## Liens avec les autres chapitres 🔗

- **Ch. 4, 6, 8, 9, 10, 12** : la règle de Bayes et logsumexp ; l'entropie et la log-loss ; la validation croisée ; overfitting et Ridge ; le perceptron ; la standardisation et la fuite.
- **Ch. 14** : s'ouvre sur 13.25 et 13.26, puis construit forêts, AdaBoost et gradient boosting avec **ton** `tree.py`.
- **Ch. 15 à 18** : `Pipeline`, `GridSearchCV`, la calibration ; un neurone sigmoïde entraîné avec la cross-entropy, c'est une régression logistique.
- **Bonus B4 et B6** : les bases vectorielles ; l'explicabilité post hoc.

## Guide de lecture et de travail

**Lecture.** Toutes les sections numérotées sont marquées ⏩ (la 13.2.1 comprise) : le **parcours rapide** lit la fiche entière, sans les encadrés « 📚 Pour aller plus loin ». Refais chaque mini-exemple sur papier, et réponds à chaque ✋ avant de déplier sa réponse.

**Parcours rapide.** Les quiz, les rappels, 13.1, 13.2, 13.10, 13.11, puis dans le notebook 13.12, 13.31, 13.13, 13.14, 13.16, 13.19, 13.23, 13.30 et 13.33, et l'entretien. Les autres parcours : `docs/PARCOURS.md`.

## Pour aller plus loin

- T. Cover et P. Hart, [« Nearest neighbor pattern classification »](https://doi.org/10.1109/TIT.1967.1053964), 1967 : l'erreur du 1-NN ne dépasse pas le double de la meilleure possible.
- C. Cortes et V. Vapnik, [« Support-vector networks »](https://doi.org/10.1007/BF00994018), *Machine Learning* 20 (3), 1995 : la marge souple et les noyaux réunis.
- J. R. Quinlan, [« Induction of decision trees »](https://doi.org/10.1007/BF00116251), 1986 : ID3 et le gain d'information ; L. Breiman et coll., *Classification and Regression Trees* (1984) : CART.
- P. Domingos et M. Pazzani, [« On the optimality of the simple Bayesian classifier under zero-one loss »](https://doi.org/10.1023/A:1007413511361), *Machine Learning* 29, 1997.
- scikit-learn, guides utilisateur [« Nearest Neighbors »](https://scikit-learn.org/stable/modules/neighbors.html), [« Support Vector Machines »](https://scikit-learn.org/stable/modules/svm.html), [« Decision Trees »](https://scikit-learn.org/stable/modules/tree.html) et celui de [Naïve Bayes](https://scikit-learn.org/stable/modules/naive_bayes.html) ; J. VanderPlas, [*Python Data Science Handbook*](https://jakevdp.github.io/PythonDataScienceHandbook/), 2016 (en ligne, gratuit).

<details>
<summary>📖 Si tu lis Glassner — chapitre 13 (vol. 1, p. 488-538)</summary>

**Correspondance.** Les sections 13.1 à 13.7 de la fiche portent les numéros du livre ; la section 13.2.1 (la régression logistique) n'existe que dans la fiche. Le chapitre (51 pages, une quarantaine de figures, presque aucune formule) raconte : des photographies aériennes de champs à classer (§13.1, p. 490-491) ; les deux familles, présentées comme déduction et induction (§13.2, p. 491-493) ; un vote autour d'une étoile, puis un « sourire » à deux classes, net, bruité, avec deux « yeux » (§13.3, p. 493-501, figures 13.1 à 13.7 : la « île » de 🔬 13.13 en reprend l'idée) ; trois droites entre deux nuages, la marge, C = 100 000 et C = 0,01, un nuage entouré d'un anneau relevé en 3D (§13.4, p. 502-512, figures 13.8 à 13.19 ; 🎨 13.17 et l'animation du relèvement) ; le jeu des 20 questions, un arbre des mois de naissance, des demi-lunes de 600 points nettes puis bruitées (dix feuilles, puis 100), deux tirages de 70 % (§13.5 à §13.5.3, p. 512-528, figures 13.20 à 13.34 ; 🔬 13.19) ; des cercles rouges et bleus à séparer selon leur rayon, seuils 100, 70 et 50 (§13.5.2, p. 526-527) ; Naïve Bayes sur deux nuages gaussiens puis sur des demi-lunes (§13.6, p. 528-535, figures 13.35 à 13.42 ; 🔮 13.27) ; un bilan des forces et faiblesses (§13.7, p. 536-537). La distance à un hyperplan, la marge en formules, les impuretés et le gain, la vraisemblance gaussienne, logsumexp, le lissage et la régression logistique n'existent que dans la fiche.

**Le livre, corrigé.** Les encadrés de la fiche d'origine, résumés ; le texte complet est dans `annexes/errata_livre.md#ch13`.

> ⚠️ **Le livre, corrigé — déduction, induction et prior** — p. 492 : les deux familles apprennent des données (par induction), et la forme supposée d'un modèle n'est pas un prior au sens du ch. 4 ; la vraie distinction est le nombre de paramètres, et ce que le livre appelle hypothèse est le **biais inductif** (section 13.2).

> ⚠️ **Le livre, corrigé — C n'est pas une « clearance »** — p. 506 : le mot fait croire qu'un grand C donne une large zone dégagée ; c'est l'inverse (⚠️ de la section 13.4).

> ⚠️ **Le livre, corrigé — l'astuce du noyau ne choisit pas la transformation** — p. 511-512 : le SVM n'essaie pas « automatiquement de nombreuses transformations » ; il utilise le noyau que tu choisis, et l'astuce calcule des produits scalaires, dont on déduit les distances (⚠️ de la section 13.4).

> ⚠️ **Le livre, corrigé — un arbre ne se construit pas exemple par exemple** — p. 517-518 : le processus « idéalisé » du livre (chaque exemple descend et découpe une feuille) n'est pas celui de CART, qui construit d'un bloc, de haut en bas, sur tous les exemples ; les feuilles ne gardent que des proportions (section 13.5).

> ⚠️ **Le livre, corrigé — le gain d'information et l'impureté de Gini** — p. 527 : (1) les entropies des enfants se **pondèrent**, elles ne s'additionnent pas ; (2) dans une feuille de 10 A et 90 B, répondre A ne se trompe pas 10 % du temps (✏️ 13.2), et Gini n'est le taux d'erreur d'aucune réponse fixe ; (3) Gini ne choisit pas « le split qui a le moins de chances d'erreur » (⚠️ de la section 13.5.2).

> ⚠️ **Le livre, corrigé — ce qui est « naïf »** — p. 529 : ce n'est pas un prior fixé sans regarder les données, c'est l'indépendance conditionnelle ; le prior est estimé, et les hypothèses se vérifient (⚠️ de la section 13.6).

> ⚠️ **Le livre, corrigé — des réglages, et un argument de dimension douteux** — p. 537 : Naïve Bayes a des réglages (`var_smoothing`, $\alpha$, `fit_prior`), et en grande dimension ce n'est pas l'éloignement des exemples qui l'aide (encadré replié de la section 13.6).

> ⚠️ **Le livre, corrigé — un SVM ne garde pas seulement une frontière** — p. 536 : vrai d'un SVM linéaire ; un SVM à noyau garde tous ses vecteurs de support (section 13.7).

**Ce que le livre fait autrement.** Il annonce que le kNN « ne crée pas de frontière » (p. 495 ; ⚠️ de la section 13.3) ; il propose, dans une feuille à 80 % / 20 %, de répondre au hasard selon ces proportions (p. 518), ce qui se trompe plus souvent que la classe majoritaire ; la légende de sa figure 13.21 compte la profondeur en nœuds, mais la valeur donnée (4) compte bien les arêtes ; il décrit l'élagage sans dire comment mesurer « pas trop » de dégradation (p. 528 ; coût-complexité, section 13.5.3) ; il attribue le succès de Naïve Bayes à la fréquence des lois gaussiennes dans la nature (p. 535 ; Domingos et Pazzani, section 13.6) ; il parle d'arbres « à variable catégorielle » et « à variable continue » pour la classification et la régression (p. 516).

**Coquilles et renvois.** Voir `annexes/errata_livre.md#ch13`.

</details>
