# 2 · Hasard et statistiques de base — fiche de cours

> Le vocabulaire statistique qu'on retrouve partout en machine learning, avec une formule, un mini-exemple chiffré et les réglages de NumPy pour chaque notion, sur les données du workbook (surtout les manchots). Tu programmes chaque outil dans `mylearn.stats`, puis tu le compares à NumPy et à SciPy.

| | |
|---|---|
| **Livre** | vol. 1, ch. 2 « Randomness and Basic Statistics », p. 46-96 (§2.1 à §2.9) ; annexe repliée en fin de fiche |
| **Temps total estimé** | ≈ 15 h : la fiche ≈ 1 h 10 (ses ✋ et ses mini-exemples compris), exercices ≈ 13 h, 20 flashcards ≈ 0,7 h ; lecture d'origine facultative (annexe en fin de fiche) |
| **Prérequis** | 0A (NumPy : `axis`, `np.random.default_rng`, tri ; pandas : `describe`, `groupby`, `dropna`) · 0B (Σ, racine carrée, vecteurs et norme ; probabilités : indépendance, espérance, variance, dénombrement) · ch. 1 (vocabulaire du ML) |
| **Fichiers du chapitre** | `02_exercices.md` (quiz, rappels, papier, réflexion, entretien) · `03_notebook.ipynb` · `04_indices.md` · `05_solutions.md` et `05_solutions.ipynb` · `06_mes_reponses.md` · `flashcards.csv` |
| **mylearn** | `stats.py` : 16 fonctions (tendances centrales, dispersion, histogramme, covariance et corrélation, tirages, bootstrap), écrites dans le notebook (2.13, 2.15, 2.16, 2.19, 2.21, 2.22, 2.26, 2.28) |

## Feuille de route

**Objectif en une phrase :** savoir résumer des données, tirer au hasard de façon reproductible, mesurer l'incertitude d'une moyenne et dire si deux variables sont liées, avec des fonctions que tu as écrites toi-même. **Temps :** ≈ 15 h, soit 6 séances de 2 h 30 ; parcours rapide ≈ 7,5 h.

1. ☐ **Lis** §2.1 à §2.3 (centre, dispersion, lois) → quiz Q1 à Q7, rappels R1 à R3 → papier ✏️ 2.1 à 2.5.
2. ☐ **Notebook**, partie A (2.13 à 2.18) : `mylearn.stats` résume les manchots ; manipule la cloche μ/σ avant 2.18.
3. ☐ **Lis** §2.4 à §2.6 (dépendance, remise, bootstrap) → quiz Q8 à Q10, papier 2.6, oral 2.9 → notebook parties B et C (2.19 à 2.24).
4. ☐ **Lis** §2.7 à §2.9 (grande dimension, corrélation, Anscombe) → quiz Q11, Q12, papier 2.7, 2.8, réflexion 2.10 à 2.12 → notebook partie D (2.25 à 2.32).
5. ☐ **Partie 0** du notebook (en fin de notebook) : reporte tes réponses papier, puis compare avec `05_solutions.md`.
6. ☐ **Entretien** E1 à E5 à voix haute, puis les **flashcards** (10 min par jour jusqu'au ch. 3).

Si tu bloques : règle des 15 minutes, puis `04_indices.md`, un niveau à la fois.

<details>
<summary>Quel exercice pour quelle section (tableau de correspondance)</summary>

| Section | Quiz 🧠 et rappels 🔁 | Papier ✏️ ∂ et réflexion | Notebook | Entretien 💼 |
|---|---|---|---|---|
| 2.1 Pourquoi ce chapitre | Q1, R1 | | | |
| 2.2 Variables aléatoires | Q1, Q2, R2 | 2.1, 2.2 | 2.13, 2.16, 2.19 | E1 |
| 2.2.1 Nombres aléatoires en pratique | Q3 | | 2.14 | E5 |
| 2.3 Lois usuelles (2.3.1 à 2.3.4) | Q4, Q5, Q6 | 2.3, 2.4, 2.5 | 2.15, 2.17, 2.18, 2.31 | |
| 2.3.5 Espérance | Q7, R3 | 2.5 | | |
| 2.4 Dépendance, i.i.d. | Q8 | | 2.20 | E2 |
| 2.5 Tirages avec ou sans remise | Q9 | 2.6 | 2.21 | |
| 2.6 Bootstrap | Q10 | 2.6, 2.9, 2.10 | 2.22, 2.23, 2.24 | E3 |
| 2.7 Grande dimension | Q11 | 2.11 | 2.25 (facultatif) | |
| 2.8 Covariance et corrélation | Q12 | 2.7, 2.8, 2.10 | 2.26 à 2.29 | E4 |
| 2.9 Quartet d'Anscombe | Q12 | 2.12 | 2.30, 2.32 | E4 |

</details>

<details>
<summary>Lire les formules</summary>

Comme dans tout le workbook : $x_i$ est la $i$-ième valeur, $n$ le nombre de valeurs, $\bar{x}$ (« x barre ») la moyenne d'un échantillon, $\mu$ (« mu ») la moyenne d'une loi, $\sigma$ (« sigma ») un écart-type (celui d'une loi ou de données), $\mathbb{E}[X]$ l'espérance, $P(\ldots)$ une probabilité (BIBLE §6). Il y a un peu plus de maths qu'au ch. 1, mais rien au-delà de 0B, sauf cinq notions introduites ici dans des encadrés 🧮 (densité, variance corrigée, percentiles, intervalle de confiance, matrice de covariance).

</details>

## Objectifs d'apprentissage

À la fin du chapitre, tu sais :
- **calculer** à la main et en NumPy la moyenne, la médiane, le mode, la variance (en divisant par $n$ ou par $n - 1$), l'écart-type, des percentiles et des z-scores ;
- **implémenter** un tirage dans une loi discrète et des tirages avec ou sans remise, de façon reproductible (graine) ;
- **reconnaître** les lois uniforme, normale, de Bernoulli et catégorielle, et **utiliser** la règle 68-95-99,7 ;
- **expliquer** l'hypothèse i.i.d. et **repérer** une dépendance entre variables ;
- **construire** un intervalle de confiance par bootstrap et **discuter** la taille des rééchantillons ;
- **calculer et interpréter** covariance, corrélation et leurs matrices, sans confondre corrélation et causalité ;
- **justifier** par un graphique pourquoi des statistiques identiques peuvent cacher des données très différentes.

> 🎯 **Où tu vas t'en servir**
> - **Mini-projet :** MP1.1 : les extraits sont tirés avec des graines imposées ; MP1.5 : ton `bootstrap_ci` (2.22) donne les intervalles de l'accuracy et de la ROC-AUC de ton détecteur de langue.
> - **Entretien :** « moyenne ou médiane pour résumer des salaires ? » (💼 2.E1), « explique un intervalle de confiance bootstrap » (2.E3), « corrélation nulle veut-elle dire indépendance ? » (2.E4).
> - **Métier :** la première heure sur un nouveau dataset : `describe()`, histogrammes, matrice de corrélation, et un intervalle plutôt qu'un chiffre seul quand on annonce un score.
> - **Ce que tu sauras montrer :** `mylearn.stats`, 16 fonctions testées contre NumPy et SciPy, dont un bootstrap écrit à la main qui redonne `scipy.stats.bootstrap` à l'identique.
> - **Si tu n'as que 20 minutes ce soir :** ✏️ 2.1, 🔮 2.14, les dix premières flashcards.

## L'essentiel en 10 lignes

1. Résumer des nombres, c'est donner un **centre** (moyenne, médiane, mode) et une **dispersion** (variance, écart-type, percentiles) ; une valeur extrême tire la moyenne, pas la médiane.
2. Une **distribution de probabilité** répartit une probabilité totale de 1 entre les valeurs possibles : chaque valeur a sa probabilité pour une loi **discrète** ; pour une loi **continue**, ce sont des aires sous une **densité**.
3. Une **variable aléatoire** associe un nombre à chaque issue d'une expérience ; **tirer**, c'est en produire une valeur au hasard. L'ordinateur tire des nombres **pseudo-aléatoires**, reproductibles grâce à une **graine**.
4. Quatre lois reviennent partout : **uniforme**, **normale** (la cloche, définie par $\mu$ et $\sigma$), **Bernoulli** (0 ou 1) et **catégorielle** (une classe parmi $K$).
5. L'**espérance** est la moyenne des tirages à long terme ; ce n'est pas forcément une valeur qu'on peut tirer.
6. Beaucoup de méthodes supposent des données **i.i.d.** : tirées indépendamment les unes des autres, toutes selon la même loi.
7. **Avec remise**, un élément tiré peut ressortir ; **sans remise**, il sort au plus une fois.
8. Le **bootstrap** rééchantillonne les données avec remise pour mesurer combien une statistique varierait, et en tire un **intervalle de confiance**.
9. Une donnée décrite par $d$ nombres est un **point** d'un espace à $d$ dimensions : une image de MNIST est un point d'un espace à 784 dimensions.
10. **Covariance** et **corrélation** mesurent si deux variables évoluent ensemble le long d'une droite ; une corrélation ne prouve pas une cause, une corrélation nulle ne prouve pas l'absence de lien, et mieux vaut toujours **regarder** les données (Anscombe).

![La carte du chapitre : un histogramme de masses avec sa moyenne et sa médiane, une roue de loterie, un histogramme bootstrap avec son intervalle, un nuage de points nageoire-masse](figures/carte_chapitre.png)

*À regarder : les quatre gestes du chapitre, de gauche à droite : résumer (1), tirer (2), mesurer l'incertitude (3), relier (4). Chaque section ci-dessous remplit une de ces images.*

## 2.1 · Pourquoi des statistiques ?

Un modèle ne voit que des nombres ; avant de l'entraîner, on les regarde. Sur les manchots, `describe()`, deux histogrammes et un nuage de points suffisent pour décider s'il faut retirer des lignes, changer d'échelle ou préférer la médiane : la préparation des données (ch. 12) et l'évaluation (ch. 8) partent de là.

Le hasard, lui, est partout en machine learning : les poids d'un réseau sont initialisés au hasard, les exemples sont mélangés à chaque epoch, le découpage entraînement/test est tiré au sort (ch. 1), et un modèle de langage choisit chaque mot en tirant dans une distribution. Savoir tirer au hasard, et savoir refaire exactement le même tirage, fait partie du métier.

## 2.2 · Variables aléatoires ⏩

### Résumer une liste de nombres : moyenne, médiane, mode

> ✋ **Arrête-toi — une requête lente** — Sept requêtes vers un site web ont répondu en 120, 95, 110, 2 400, 105, 98 et 110 ms. Sans poser le calcul : la moyenne est-elle plus proche de 100 ms ou de 400 ms ? Et la valeur du milieu de la liste triée ?
> Écris ta réponse avant de lire la suite.
>
> <details><summary>Réponse</summary>
>
> La moyenne vaut $3\ 038 / 7 = 434$ ms, du côté des 400 ; la valeur du milieu de la liste triée (95, 98, 105, **110**, 110, 120, 2 400) vaut 110 ms. Une seule requête lente a fait quadrupler la moyenne (106 ms sans elle), pas le milieu.
>
> </details>

- La **moyenne** (*mean*) : $\bar{x} = \frac{1}{n}\sum_{i=1}^{n} x_i$, la somme divisée par le nombre de valeurs (0B, 101.1.4).
- La **médiane** (*median*) : la valeur du milieu une fois les valeurs **triées** ; avec un nombre pair de valeurs, la moyenne des deux du milieu. La moitié des valeurs est en dessous, l'autre moitié au-dessus. Dans l'exemple, 110 ms : la médiane décrit bien une requête ordinaire, et l'on dit qu'elle est **robuste** aux valeurs extrêmes.
- Le **mode** : la valeur la plus fréquente (ici 110 ms, deux fois). C'est le seul des trois qui a un sens pour des catégories (l'île la plus fréquente, l'espèce la plus représentée). Quand plusieurs valeurs sont à égalité, `statistics.multimode` (Python), `Series.mode()` (pandas) et `mylearn.stats.mode` (2.13) les renvoient **toutes** ; sur une grandeur mesurée finement, presque chaque valeur est unique et le mode ne dit pas grand-chose.

```python
>>> import numpy as np
>>> t = np.array([120, 95, 110, 2400, 105, 98, 110])   # temps de réponse (ms)
>>> t.mean(), np.median(t)
(np.float64(434.0), np.float64(110.0))
```

Sur de vraies données, la moyenne et la médiane racontent déjà quelque chose de la **forme** de la distribution. La masse des manchots forme une bosse étirée vers la droite : les Gentoo, bien plus lourds que les autres espèces, tirent la moyenne au-dessus de la médiane. La longueur de nageoire a deux bosses, une par groupe d'espèces : la moyenne tombe entre les deux, là où il y a peu de manchots.

![Masse et longueur de nageoire des manchots : moyenne et médiane](figures/moyenne_mediane.png)

*À regarder : à gauche, la longue queue des manchots lourds tire la moyenne (trait plein) à droite de la médiane (pointillés) ; à droite, aucune des deux ne tombe sur une bosse : deux espèces mêlées, un seul nombre ne suffit pas.*

### Des comptages à une distribution de probabilité

Une **distribution de probabilité** (*probability distribution*) discrète est une liste de nombres positifs ou nuls de somme 1, un par issue possible. Les comptages des manchots par île (168, 124, 52) n'en sont pas une : leur somme vaut 344. Divisés par 344 (on dit qu'on les **normalise**), ils deviennent 0,488, 0,360 et 0,151 : les probabilités qu'un manchot tiré au hasard vienne de chaque île.

![Comptages des manchots par île, puis probabilités, puis roue](figures/distribution_discrete.png)

*À regarder : les trois panneaux ont les mêmes proportions ; seul l'axe change, des effectifs (344 en tout) aux probabilités (somme 1), puis aux parts de la roue.*

On peut voir la distribution comme une roue de loterie dont chaque part est proportionnelle à sa probabilité : faire tourner la roue, c'est **tirer** une île.

### Variable aléatoire, tirage, loi discrète et densité

Une **variable aléatoire** (*random variable*) $X$ associe un nombre à chaque issue d'une expérience aléatoire (0B, 101.7.3) ; sa **loi** dit avec quelle probabilité elle prend chaque valeur. **Tirer** (*draw*, *sample*) une valeur, c'est produire une valeur au hasard selon cette loi : c'est ce que font `rng.integers(...)` ou `rng.normal(...)`. Pour le programmeur, une variable aléatoire ressemble donc à une fonction de tirage ; pour le mathématicien, c'est la fonction qui va des issues vers les nombres, et la distribution est sa loi, pas son entrée. Les deux visions se rejoignent : on choisit une loi, puis on tire.

- Une variable **discrète** prend des valeurs séparées qu'on peut énumérer, $x_1, x_2, \ldots$ (le plus souvent en nombre fini), chacune avec une probabilité $p_k = P(X = x_k)$, et $\sum_k p_k = 1$. Le tableau des $p_k$ s'appelle la **fonction de masse** (*probability mass function*, **pmf**).
- Une variable **continue** peut prendre n'importe quelle valeur réelle d'un intervalle (une durée, une masse). La probabilité d'une valeur **exacte** y vaut 0 : on ne parle que d'intervalles, dont la probabilité est une **aire** sous une courbe, la **densité** (*probability density function*, **pdf**).

> ✋ **Arrête-toi — une densité qui vaut 2** — Une loi continue a une densité constante de hauteur 2 entre 0 et 0,5, nulle ailleurs. Quelle est la probabilité de tomber entre 0,1 et 0,3 ? Et une densité de 2, est-ce une probabilité de 200 % ?
> Écris ta réponse avant de lire la suite.
>
> <details><summary>Réponse</summary>
>
> $P(0{,}1 \le X \le 0{,}3) = 0{,}2 \times 2 = 0{,}4$ : l'aire d'un rectangle. La densité n'est pas une probabilité : seule l'aire totale (ici $0{,}5 \times 2 = 1$) doit valoir 1, la hauteur peut dépasser 1.
>
> </details>

> 🧮 **Rappel maths — densité : l'aire sous la courbe est une probabilité** — Pour une loi continue de densité $f$, la probabilité que $X$ tombe entre $a$ et $b$ est l'aire sous la courbe de $f$ entre $a$ et $b$ (on l'écrit $\int_a^b f(x)\thinspace dx$, une intégrale, mais tu n'auras pas à la calculer : pense « aire »). L'aire totale sous $f$ vaut 1. Conséquence contre-intuitive : **une densité n'est pas une probabilité** et peut dépasser 1 ; seule l'aire doit rester égale à 1. Un histogramme tracé avec `density=True` (2.16) a exactement cette propriété : la hauteur de chaque barre est le comptage divisé par (nombre de valeurs comptées × largeur de la barre), si bien que l'aire totale des barres vaut 1.

> 🕰️ **Mise à jour (2026) — pdf, pmf et loi catégorielle** — **En 2018 :** on appelait volontiers « pdf » la loi d'une variable discrète comme celle d'une variable continue, et « multinoulli » la loi à plusieurs issues. · **Aujourd'hui :** **pmf** (fonction de masse) pour une loi discrète, **pdf** (densité) pour une loi continue ; la loi à $K$ issues s'appelle **loi catégorielle** (*categorical distribution*), le nom des classes `Categorical` (un indice entre $0$ et $K - 1$) et `OneHotCategorical` (un vecteur one-hot) de `torch.distributions`. · **Faut-il quand même l'apprendre ?** Oui, avec ces mots-là : ce sont ceux des documentations. · *Source :* [PyTorch, « torch.distributions »](https://docs.pytorch.org/docs/stable/distributions.html).

### 2.2.1 · Nombres aléatoires en pratique

Un **générateur pseudo-aléatoire** (*pseudo-random number generator*, PRNG) garde un **état** interne : à chaque appel, un calcul met cet état à jour et en déduit un nombre. Rien n'est tiré au sort, d'où le « pseudo » ; mais les suites obtenues passent les tests statistiques courants. La **graine** (*seed*) fixe l'état de départ : même graine, même suite, et l'expérience devient **reproductible**. Sans graine, NumPy part de l'entropie de ton système d'exploitation, et chaque exécution donne d'autres nombres. Pour la cryptographie, où l'imprévisibilité compte vraiment, on utilise en Python le module `secrets`.

```python
>>> rng = np.random.default_rng(42)          # un générateur, avec sa graine
>>> rng.integers(1, 7, size=5)               # 5 lancers de dé (7 est exclu)
array([1, 5, 4, 3, 3])
>>> np.random.default_rng(42).integers(1, 7, size=5)   # même graine : même suite
array([1, 5, 4, 3, 3])
```

**En ML**, une graine fixée permet de rejouer une expérience à l'identique pour chercher un bug ou comparer deux réglages « toutes choses égales par ailleurs ». `wb.setup(seed=42)` fixe d'un coup les graines du module `random`, de PyTorch et de l'état global de NumPy ; dans ton propre code, crée toujours ton générateur avec une graine explicite, `np.random.default_rng(seed)` (2.14 te montre pourquoi). Mais un résultat obtenu avec **une** graine peut être un coup de chance : on vérifie qu'une amélioration tient sur plusieurs graines (ch. 8).

> 🕰️ **Mise à jour (2026) — graines et générateurs** — **En 2018 :** NumPy s'utilisait avec `np.random.seed(...)` puis `np.random.rand(...)` : un état global, que n'importe quelle partie du code peut modifier. · **Aujourd'hui :** on crée un générateur avec `rng = np.random.default_rng(seed)` (un objet `Generator`, algorithme PCG64 par défaut), puis on appelle ses méthodes (`rng.random`, `rng.integers`, `rng.normal`, `rng.choice`, `rng.permutation`…). L'ancienne interface (`RandomState`, `np.random.seed`, `np.random.rand`) est déclarée « legacy » et figée. · **Faut-il quand même l'apprendre ?** Oui pour l'idée ; pour le code, écris `default_rng`, et sache seulement reconnaître l'ancienne forme dans du code existant. · *Sources :* [NumPy, « Random Generator »](https://numpy.org/doc/stable/reference/random/generator.html) ; [NumPy, « Legacy random generation »](https://numpy.org/doc/stable/reference/random/legacy.html).

## 2.3 · Quelques lois usuelles

Quatre lois, avec leurs formules et leurs fonctions NumPy.

### 2.3.1 · La loi uniforme

La loi **uniforme** sur $[a, b]$ donne la même chance à toutes les valeurs de l'intervalle : sa densité vaut $\frac{1}{b - a}$ sur $[a, b]$ et 0 ailleurs, si bien que $P(c \le X \le d) = \frac{d - c}{b - a}$ pour $a \le c \le d \le b$. Sa moyenne est le milieu $\frac{a + b}{2}$. Pour la loi uniforme sur $[0, 1]$ : $P(0{,}2 \le X \le 0{,}5) = 0{,}3$, et $P(X = 0{,}5) = 0$ (une valeur exacte).

En NumPy, `rng.random()` tire dans $[0, 1)$ (le 1 n'est jamais atteint), `rng.uniform(a, b)` dans $[a, b)$. La version **discrète** donne la même probabilité à chaque entier d'une liste : `rng.integers(1, 7)` simule un dé, la borne haute étant exclue.

### 2.3.2 · La loi normale ⏩

![La règle 68-95-99,7 et une densité qui dépasse 1](figures/densite_normale.png)

*À regarder : à gauche, les trois bandes centrées sur μ et leur part des tirages ; à droite, une cloche étroite dont la hauteur dépasse 1.*

La loi **normale** (ou **gaussienne**, la « courbe en cloche ») a pour densité

$$f(x) = \frac{1}{\sigma\sqrt{2\pi}} \cdot e^{-\frac{(x - \mu)^2}{2\sigma^2}}$$

On la note $\mathcal{N}(\mu, \sigma^2)$ : la **moyenne** $\mu$ place le sommet, l'**écart-type** $\sigma > 0$ règle la largeur ($\sigma^2$ est la **variance**). Elle est symétrique : sa moyenne, sa médiane et son mode sont égaux. Elle est positive partout mais minuscule loin du centre : à $5\sigma$ de la moyenne, sa hauteur ne vaut plus qu'environ quatre millionièmes de celle du sommet. Dans le notebook, avant 2.18, une cellule à curseurs te laisse déplacer $\mu$ et élargir $\sigma$ sur l'histogramme des nageoires des Adélie.

**La règle 68-95-99,7.** Pour toute loi normale, environ 68 % des tirages tombent à moins d'un écart-type de la moyenne, 95 % à moins de deux, 99,7 % à moins de trois (valeurs plus précises : 68,27 %, 95,45 %, 99,73 %).

> ✋ **Arrête-toi — les copies au-dessus de 18** — Les notes d'un examen suivent à peu près $\mathcal{N}(12, 3^2)$. Entre quelles notes trouve-t-on environ 95 % des copies ? Quelle part des copies dépasse 18 ?
> Écris ta réponse avant de lire la suite.
>
> <details><summary>Réponse</summary>
>
> 95 % entre $12 - 2 \times 3 = 6$ et $12 + 2 \times 3 = 18$ (et 68 % entre 9 et 15). Au-dessus de 18 : la moitié des 5 % restants, par symétrie, soit environ 2,5 % des copies.
>
> </details>

Beaucoup de mesures naturelles ont une distribution proche d'une normale (la taille des adultes d'un même sexe, des erreurs de mesure répétées), parce qu'elles résultent de nombreuses petites influences qui s'additionnent. Beaucoup d'autres non : les salaires, les temps d'attente ou les masses de toutes les espèces mélangées sont asymétriques ou à plusieurs bosses (figure du début). Avant d'appliquer la règle, on regarde l'histogramme (2.18).

> ⚠️ **Piège classique — « l'écart-type, c'est les 68 % »** — On présente parfois l'écart-type d'une normale comme la demi-largeur de la bande centrale qui contient 68 % de l'aire. C'est une **propriété** de la loi normale, pas une définition. L'écart-type se définit pour n'importe quelle loi comme la racine de la variance (0B, 101.7.4, et ci-dessous) ; pour une loi uniforme sur $[0, 1]$, par exemple, $\sigma \approx 0{,}289$ et la bande de ± 1 écart-type ne contient que 57,7 % des tirages.

### Mesurer la dispersion de données : variance, écart-type, ddof

Deux listes de huit masses de manchots ont la même moyenne, 4 000 g. Elles ne se ressemblent pourtant pas :

![Deux listes de huit masses de même moyenne, dessinées en points sur un axe : la liste A est serrée autour de 4 000 g, la liste B s'étale de 3 400 à 4 600 g](figures/dispersion.png)

> ✋ **Arrête-toi — de combien plus étalée ?** — Laquelle des deux listes est la plus étalée ? Donne, en grammes, l'**écart typique** d'une valeur à la moyenne pour chaque liste (un ordre de grandeur suffit), puis le rapport entre les deux.
> Écris ta réponse avant de lire la suite.
>
> <details><summary>Réponse</summary>
>
> La liste B, nettement : ses valeurs sont à 50, 150, 300 ou 600 g de la moyenne (un écart typique de l'ordre de 300 g), celles de la liste A à 0, 25, 50 ou 100 g (de l'ordre de 50 g) : un rapport d'environ 6. La formule ci-dessous donne 345 g et 57 g : c'est l'écart-type.
>
> </details>

Pour chiffrer « l'écart typique à la moyenne », on ne peut pas additionner les écarts $x_i - \bar{x}$ : leur somme vaut toujours 0 (les négatifs annulent les positifs). On additionne leurs **carrés**, on divise par le nombre de valeurs, et l'on reprend la racine pour revenir à l'unité des données. Sur $n$ valeurs, la **variance** est la moyenne des carrés des écarts à la moyenne, et l'**écart-type** (*standard deviation*) sa racine :

$$\mathrm{Var}(x) = \frac{1}{n - \mathrm{ddof}}\sum_{i=1}^{n}(x_i - \bar{x})^2 \qquad \sigma = \sqrt{\mathrm{Var}(x)}$$

avec $\mathrm{ddof} = 0$ (on divise par $n$) ou $\mathrm{ddof} = 1$ (on divise par $n - 1$).

**Mini-exemple.** Pour 2, 4, 4, 4, 5, 5, 7, 9 : la moyenne vaut 5 ; les écarts −3, −1, −1, −1, 0, 0, 2, 4 ont des carrés dont la somme vaut 32. Avec ddof = 0 : variance $32 / 8 = 4$, écart-type 2. Avec ddof = 1 : variance $32 / 7 \approx 4{,}571$, écart-type $\approx 2{,}138$. Pour la liste A de la figure, la somme des carrés vaut 26 250 : variance $3\ 281$ g², écart-type 57 g ; pour la liste B, 950 000 : écart-type 345 g.

> 🧮 **Rappel maths — pourquoi diviser par $n - 1$ ?** — On veut souvent estimer la variance d'une **population** entière (tous les manchots Adélie qui existent) à partir d'un **échantillon** (les 151 Adélie mesurés du dataset). En statistique, un échantillon est un **ensemble** d'observations ; au ch. 1, « un échantillon » désignait une seule ligne du dataset : le mot a les deux sens, comme *sample* en anglais, et le contexte tranche. Or les écarts sont mesurés par rapport à $\bar{x}$, la moyenne de l'échantillon, qui est le nombre rendant la somme des carrés des écarts **la plus petite possible** : autour de la vraie moyenne $\mu$, cette somme est plus grande (ou égale). Diviser par $n$ sous-estime donc la variance en moyenne ; on démontre que diviser par $n - 1$ corrige exactement ce biais (résultat admis). Le paramètre **ddof** (*delta degrees of freedom*) fixe le diviseur $n - \mathrm{ddof}$. Avec 8 valeurs, l'écart est de 14 % ; avec 1 000, il devient négligeable. Retiens surtout que les bibliothèques n'ont pas toutes la même valeur par défaut (encadré 🕰️ de la §2.8) : c'est une source classique d'écarts inexpliqués (2.R2, 2.29).

> 🧮 **Rappel maths — percentiles et quantiles** — Le **percentile** $q$ (entre 0 et 100) est la valeur sous laquelle se trouvent environ $q$ % des données : la médiane est le percentile 50, le premier et le troisième **quartile** sont les percentiles 25 et 75 (ceux qu'affiche `describe()` de pandas). Un **quantile** est la même chose sur une échelle de 0 à 1 (le quantile 0,9 est le percentile 90). Entre deux valeurs, on **interpole** : on trie les $n$ valeurs, on les place aux positions $0, 1, \ldots, n - 1$, et le percentile $q$ se trouve à la position $\frac{q}{100}(n - 1)$, entre les deux valeurs voisines, au prorata. Pour 2, 4, 4, 4, 5, 5, 7, 9 : le percentile 90 est à la position $0{,}9 \times 7 = 6{,}3$, entre la valeur n° 6 (7) et la n° 7 (9), donc à $7 + 0{,}3 \times (9 - 7) = 7{,}6$. Plusieurs conventions d'interpolation coexistent (NumPy en propose treize) : celle-ci est la méthode par défaut de NumPy, `'linear'`.

Le **z-score** d'une valeur dit à combien d'écarts-types elle se trouve de la moyenne :

$$z_i = \frac{x_i - \bar{x}}{\sigma}$$

Il n'a pas d'unité. Remplacer chaque valeur d'une colonne par son z-score, c'est la **standardiser** (0A.52) : la colonne a ensuite une moyenne 0 et un écart-type 1. Dans l'exemple, 9 a pour z-score $\frac{9 - 5}{2} = 2$. Pour des données à peu près normales, un $|z| > 3$ est rare (0,3 % des cas) : c'est un premier signal de valeur aberrante, à vérifier avant toute décision.

```python
>>> x = np.array([2, 4, 4, 4, 5, 5, 7, 9])
>>> x.var(), x.var(ddof=1), x.std()
(np.float64(4.0), np.float64(4.571428571428571), np.float64(2.0))
>>> np.percentile(x, [25, 50, 90])
array([4. , 4.5, 7.6])
>>> (x - x.mean()) / x.std()            # les z-scores
array([-1.5, -0.5, -0.5, -0.5,  0. ,  0. ,  1. ,  2. ])
```

### 2.3.3 · La loi de Bernoulli

Une variable de **Bernoulli** ne prend que deux valeurs, 1 (« succès ») avec probabilité $p$ et 0 avec probabilité $1 - p$ : pile ou face, spam ou non, client qui résilie son abonnement ou non. Son espérance et sa variance se calculent en deux lignes (0B) : $\mathbb{E}[X] = 0 \times (1 - p) + 1 \times p = p$ ; comme $X^2 = X$, $\mathbb{E}[X^2] = p$ et $\mathrm{Var}(X) = p - p^2 = p(1 - p)$, qui est maximale pour $p = 0{,}5$.

**Mini-exemple.** Si un e-mail sur dix est un spam, l'indicatrice « c'est un spam » suit une loi de Bernoulli de paramètre $p = 0{,}1$ : espérance 0,1, variance $0{,}1 \times 0{,}9 = 0{,}09$.

**En ML**, les labels d'une classification binaire sont des variables de Bernoulli, et le *dropout* (ch. 20) éteint chaque neurone au hasard selon une loi de Bernoulli.

### 2.3.4 · La loi catégorielle (multinoulli)

La loi **catégorielle** généralise Bernoulli à $K$ issues de probabilités $p_1, \ldots, p_K$ (positives, de somme 1). Un tirage donne le **numéro** d'une catégorie ; on le code souvent par un **vecteur one-hot** : $K$ composantes nulles, sauf un 1 à la place de la catégorie tirée (0A, `one_hot`). Avec $K = 2$, c'est une loi de Bernoulli.

**Tirer dans une loi catégorielle** revient à faire tourner la roue de la §2.2 : on range les probabilités bout à bout entre 0 et 1, on tire $u$ uniforme dans $[0, 1)$, et on regarde dans quel segment il tombe. Avec $p = (0{,}2 ;\ 0{,}5 ;\ 0{,}3)$, les **sommes cumulées** valent $0{,}2$, $0{,}7$ et $1$ : les segments sont $[0 ; 0{,}2)$, $[0{,}2 ; 0{,}7)$ et $[0{,}7 ; 1)$. Pour $u = 0{,}63$, on obtient la catégorie n° 1 (en comptant à partir de 0) ; en one-hot, $(0, 1, 0)$. C'est l'algorithme de `mylearn.stats.sample_categorical` (2.19).

**En ML**, un classifieur à $K$ classes renvoie justement une loi catégorielle (« 92 % Gentoo, 6 % Chinstrap, 2 % Adélie »), et un modèle de langage choisit chaque token en tirant dans une loi catégorielle sur tout son vocabulaire (ch. 1, Panorama).

### 2.3.5 · L'espérance

L'**espérance** d'une variable aléatoire est la moyenne de ses valeurs pondérée par leurs probabilités (0B, 101.7.3) : $\mathbb{E}[X] = \sum_k x_k \cdot p_k$. C'est aussi la limite de la moyenne des tirages quand on tire de plus en plus (la loi des grands nombres, 0B, 101.7.5). Elle n'a aucune raison d'être une valeur possible : une roue qui rapporte 0 € (probabilité 0,7), 2 € (0,2) ou 10 € (0,1) a pour espérance $0 + 0{,}4 + 1 = 1{,}4$ €, un gain qu'elle ne donne jamais.

## 2.4 · Dépendance

Deux variables aléatoires sont **indépendantes** quand connaître la valeur de l'une ne change rien à la loi de l'autre (0B, 101.7.2, pour des événements). Deux lancers de dé sont indépendants. En revanche, si l'on tire d'abord l'espèce d'un manchot, puis la longueur de sa nageoire, la seconde **dépend** de la première : chez les Gentoo, elle tourne autour de 217 mm, chez les Adélie autour de 190 mm. Tu simuleras une dépendance de ce genre en 2.20.

### 2.4.1 · Des variables i.i.d.

Des variables sont **i.i.d.** (*independent and identically distributed*, indépendantes et identiquement distribuées) quand elles sont indépendantes les unes des autres et suivent toutes la même loi : des lancers successifs du même dé, ou des manchots tirés au hasard, avec remise, dans une même population.

**En ML**, on suppose presque toujours que les exemples d'entraînement et de test sont i.i.d. C'est ce qui permet de croire qu'un score mesuré sur le jeu de test vaudra aussi pour les données futures (ch. 1, §1.2.3). Cette hypothèse se casse facilement :
- dans une **série temporelle**, deux jours voisins se ressemblent (les taches solaires, 1.12) : les exemples ne sont pas indépendants, et un découpage au hasard mélange passé et futur (ch. 8, 22) ;
- plusieurs photos de la **même** personne, les unes à l'entraînement, les autres au test, font paraître le modèle meilleur qu'il n'est : c'est une fuite de données (ch. 1) ;
- si les données de test ou de production ne suivent plus la même loi que celles d'entraînement (un autre capteur, une autre époque, une autre population), le score annoncé ne tient plus.

## 2.5 · Tirages avec et sans remise ⏩

Découper un dataset en entraînement et test, former les mini-batches d'une epoch, fabriquer un rééchantillon bootstrap : trois tirages au hasard, et deux règles, comparées ci-dessous.

### 2.5.1 · Avec remise, 2.5.2 Sans remise ⏩

| | **Avec remise** (*with replacement*) | **Sans remise** (*without replacement*) |
|---|---|---|
| En ML | bootstrap (§2.6), *bagging* et forêts aléatoires (ch. 14) | découpage entraînement/test (ch. 1, 8), mélange des exemples et mini-batches d'une epoch (0A) |
| Un élément peut-il sortir deux fois ? | oui | non |
| Nombre de tirages possibles | illimité | au plus $n$, la taille du lot |
| Les tirages sont-ils indépendants ? | oui : chaque tirage se fait dans le lot complet, avec la probabilité $\frac{1}{n}$ pour chaque élément | non : l'élément sorti passe à une probabilité 0, et chacun des autres de $\frac{1}{n}$ à $\frac{1}{n - 1}$ |
| NumPy | `rng.integers(0, n, size)` (des indices), `rng.choice(a, size)` | `rng.permutation(n)[:k]`, `rng.choice(a, size, replace=False)` |

```python
>>> rng = np.random.default_rng(0)
>>> rng.choice(["A", "B", "C", "D"], size=6)                 # avec remise : c'est le défaut !
array(['D', 'C', 'C', 'B', 'B', 'A'], dtype='<U1')
>>> rng.choice(["A", "B", "C", "D"], size=4, replace=False)  # sans remise : une permutation
array(['A', 'C', 'B', 'D'], dtype='<U1')
```

### 2.5.3 · Combien de résultats possibles ?

Tirer $k$ fois parmi $n$ éléments ne donne pas le même nombre de résultats possibles selon la règle (0B, 101.1.7) :
- **avec remise, dans l'ordre** : $n^k$ suites (chaque tirage a $n$ issues) ;
- **sans remise, sans tenir compte de l'ordre** : $\binom{n}{k}$ sous-ensembles ;
- **avec remise, sans tenir compte de l'ordre** : encore plus que $\binom{n}{k}$, puisqu'on ajoute les répétitions.

**Mini-exemple.** Deux tirages parmi 4 objets A, B, C, D : 16 suites avec remise (AA, AB, BA…) ; $\binom{4}{2} = 6$ paires sans remise (AB, AC, AD, BC, BD, CD) ; 10 paires avec remise si l'ordre ne compte pas (les 6 précédentes, plus AA, BB, CC, DD). Tu refais la comparaison en 2.6 avec cinq objets.

> ✋ **Arrête-toi — l'élément qui ne sort jamais** — On tire 10 fois avec remise parmi 10 éléments. À chaque tirage, un élément donné a 9 chances sur 10 de ne pas sortir. Quelle est la probabilité qu'il ne sorte **jamais** des 10 tirages : plutôt 10 %, 35 % ou 90 % ?
> Écris ta réponse avant de lire la suite.
>
> <details><summary>Réponse</summary>
>
> Les tirages sont indépendants : $0{,}9^{10} \approx 0{,}35$, soit 35 %. Environ un tiers des éléments manquent donc à un tirage de 10 parmi 10 avec remise, et ce tiers ne disparaît pas quand $n$ grandit.
>
> </details>

**Combien d'éléments manquent dans un tirage avec remise ?** Tirons $n$ fois avec remise parmi $n$ éléments. Un élément donné n'est pas tiré à un tirage avec probabilité $1 - \frac{1}{n}$, donc jamais (tirages indépendants) avec probabilité $\left(1 - \frac{1}{n}\right)^n$. Quand $n$ grandit, ce nombre se rapproche de $e^{-1} \approx 0{,}368$ : un tirage de $n$ parmi $n$ avec remise contient en moyenne environ **63 %** d'éléments distincts, les autres sont des répétitions. Ce chiffre reviendra au ch. 14 (les exemples « hors du sac » d'une forêt aléatoire).

## 2.6 · Le bootstrap ⏩

Une enquête auprès de 40 salariés d'une ville (un **échantillon**) donne un temps de trajet moyen de 22 minutes. Avec 40 autres salariés, on aurait trouvé un autre chiffre : pour savoir ce que cette moyenne dit de tous les salariés de la ville (la **population**), il faut savoir **de combien** elle varie d'un échantillon à l'autre. Faute d'autres enquêtes, on fabrique des échantillons de rechange à partir de celui qu'on a.

> ✋ **Arrête-toi — le plus lourd des vingt** — Tu as 20 manchots et tu tires 20 fois avec remise parmi eux pour fabriquer un rééchantillon. En moyenne, combien de fois le manchot le plus lourd y apparaît-il ? Et quelle chance a-t-il de n'y être pas du tout ?
> Écris ta réponse avant de lire la suite.
>
> <details><summary>Réponse</summary>
>
> Une fois en moyenne : chacun des 20 tirages le choisit avec probabilité $\frac{1}{20}$, et $20 \times \frac{1}{20} = 1$. Mais il est absent avec probabilité $(1 - \frac{1}{20})^{20} \approx 0{,}36$ : un rééchantillon sur trois ne le contient pas, et d'autres le contiennent deux ou trois fois (regarde les gros points de l'animation).
>
> </details>

![Vingt temps de trajet ; à chaque image, un rééchantillon tiré avec remise s'allume (certains points pris deux ou trois fois, d'autres jamais) et sa moyenne tombe dans l'histogramme de droite ; après 200 rééchantillons, l'intervalle qui contient 95 % des moyennes se dessine](figures/anim_bootstrap.gif)

*Regarde les points orange : à chaque rééchantillon, certains des 20 temps sont pris plusieurs fois (le chiffre dans le point), d'autres jamais, et la moyenne change un peu ; l'histogramme de droite est la distribution bootstrap, bien plus étroite que les données. — [version fixe](figures/anim_bootstrap.png) · [pas à pas](figures/anim_bootstrap_pas.png) · à ton rythme dans le notebook (cellule 🎞️)*

Le **bootstrap** (Efron, 1979) procède ainsi :
1. tirer **avec remise** $n$ éléments parmi les $n$ de l'échantillon : c'est un **rééchantillon** (*bootstrap sample*), où certains éléments apparaissent plusieurs fois et environ 37 % pas du tout (§2.5.3) ;
2. calculer la statistique voulue (moyenne, médiane, corrélation…) sur ce rééchantillon ;
3. recommencer $B$ fois ($B$ = 1 000 à 10 000) : les $B$ valeurs forment la **distribution bootstrap** ;
4. lire sa dispersion : l'**intervalle de confiance percentile** de niveau 95 % garde les 95 % centraux de ces valeurs, en coupant 2,5 % de chaque côté (les percentiles 2,5 et 97,5).

L'écart-type de la distribution bootstrap estime l'**erreur type** (*standard error*) de la statistique : de combien elle varie d'un échantillon à l'autre. Pour une moyenne, elle vaut environ $\sigma / \sqrt{n}$ : il faut quatre fois plus de données pour diviser l'incertitude par deux (2.22 e la mesure sur les manchots Chinstrap).

![Distribution bootstrap d'une moyenne et intervalle à 95 %](figures/bootstrap.png)

*À regarder : la bande verte, l'intervalle à 95 %, est centrée sur la moyenne de l'échantillon (22,0), pas sur la vraie moyenne (25) ; elle la contient, de justesse.*

Sur la figure, 40 temps de trajet simulés (on connaît donc la vraie moyenne, 25 minutes, ce qui n'arrive jamais en vrai) donnent une moyenne de 22,0 minutes et un intervalle à 95 % de 19,0 à 25,2 minutes : il contient ici la vraie valeur, de justesse.

> 🧮 **Rappel maths — ce que veut dire « intervalle de confiance à 95 % »** — Une fois l'intervalle calculé, la vraie valeur est dedans ou pas : il n'y a plus rien d'aléatoire. Le « 95 % » décrit la **méthode** : si l'on refaisait toute l'enquête un grand nombre de fois, en construisant chaque fois un intervalle de la même façon, environ 95 % de ces intervalles contiendraient la vraie valeur (et 5 %, soit un sur vingt, la rateraient). La phrase courante « on est confiant à 95 % que la moyenne est entre 19,0 et 25,2 » est un raccourci acceptable si on l'entend ainsi. Un intervalle est d'autant plus **large** que les données sont dispersées, que l'échantillon est petit (sa largeur diminue environ comme $\frac{1}{\sqrt{n}}$, 0B, 101.7.5) et que le niveau de confiance demandé est élevé (un intervalle à 99 % est plus large qu'un intervalle à 80 %).

**Ce que le bootstrap ne fait pas.** Il ne crée aucune information : il mesure l'incertitude due au **hasard de l'échantillonnage**, pas les défauts de l'échantillon. Si les 40 personnes interrogées habitent toutes près de leur travail, l'intervalle sera étroit… et faux. Il marche mal aussi sur de très petits échantillons (à titre indicatif, moins d'une vingtaine de valeurs) et pour des statistiques extrêmes comme le maximum, que le rééchantillonnage ne peut jamais dépasser.

Tu le programmeras en 2.22, tu compareras la taille des rééchantillons en 2.23 et tu retrouveras tes résultats avec SciPy en 2.24. Il reviendra au ch. 14 : les forêts aléatoires entraînent chaque arbre sur un rééchantillon.

> 🕰️ **Mise à jour (2026) — la taille des rééchantillons du bootstrap** — **En 2018 :** certains exposés construisaient des rééchantillons **petits** (20 éléments tirés dans un échantillon de 500), en très grand nombre, et présentaient leur petite taille comme un avantage. · **Aujourd'hui :** chaque rééchantillon a la **même taille $n$ que l'échantillon** ; c'est cette taille qui fait que la dispersion des rééchantillons imite celle d'un nouvel échantillon. Des rééchantillons plus petits donnent un intervalle **artificiellement large** (de combien ? tu le mesures en 2.23). Augmenter le **nombre** de rééchantillons ($B$) stabilise l'intervalle sans le rétrécir. · **Faut-il quand même l'apprendre ?** Oui : l'idée est la bonne, avec des rééchantillons de taille $n$.
> <details><summary>En pratique, et les sources</summary>
>
> On utilise `scipy.stats.bootstrap`, qui fait 9 999 rééchantillons par défaut et propose l'intervalle percentile (`method='percentile'`), l'intervalle `'basic'` (un percentile « inversé ») et, par défaut, `'BCa'`, corrigé du biais et en général plus précis (2.24). *Sources :* B. Efron et R. J. Tibshirani, *An Introduction to the Bootstrap*, Chapman & Hall/CRC, 1993 ; [SciPy, « scipy.stats.bootstrap »](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.bootstrap.html).
>
> </details>

## 2.7 · Espaces de grande dimension

![Un pixel est un point sur une droite, deux pixels un point dans un plan, trois pixels un point dans un cube ; avec 784 pixels on ne dessine plus, mais la distance entre deux « 1 » (1,6) reste plus petite qu'entre un « 1 » et un « 8 » (7,5)](figures/grande_dimension.png)

*À regarder : chaque pixel ajoute un axe ; à 784 axes, on ne dessine plus, mais la distance garde un sens, et elle range les images.*

Une donnée décrite par $d$ nombres est un **point** d'un espace à $d$ dimensions, chaque nombre donnant la position le long d'un axe (0B, 101.3). Un manchot décrit par ses 4 mesures est un point d'un espace à 4 dimensions ; une image de MNIST, avec ses $28 \times 28 = 784$ pixels, un point d'un espace à 784 dimensions ; une image couleur de CIFAR-10 ($32 \times 32$ pixels × 3 couleurs) un point d'un espace à 3 072 dimensions.

![Une image de MNIST et le vecteur de ses 784 pixels](figures/image_point.png)

*À regarder : la même image, ses lignes mises bout à bout : pour le modèle, c'est une liste de 784 nombres, un point d'un espace à 784 dimensions.*

Au-delà de trois axes, on ne dessine plus, mais on calcule : la distance entre deux images de MNIST est la formule de 0B avec 784 termes au lieu de 2, et il en va de même pour le produit scalaire et la norme.

Ces espaces réservent pourtant des surprises. Leur « volume » grandit si vite avec la dimension que les données y sont toujours **clairsemées** : aucun dataset ne remplit l'espace de toutes les images possibles (tu l'estimes en 2.11). On appelle ces difficultés la **malédiction de la dimension** (*curse of dimensionality* ; on dit aussi fléau de la dimension) ; tu peux les mesurer sur les distances entre chiffres de MNIST en 2.25 (facultatif : elles reviennent aux ch. 7 et 13), et elles justifient la réduction de dimension (ch. 1, ch. 12).

## 2.8 · Covariance et corrélation ⏩

Deux variables mesurées sur les mêmes individus (la masse et la nageoire de chaque manchot) varient-elles **ensemble** ? Pour le voir, on trace un **nuage de points** (*scatter plot*) : un point par individu, une variable par axe (la quatrième image de la carte du chapitre).

### 2.8.1 · La covariance ⏩

> ✋ **Arrête-toi — quatre points** — Quatre individus donnent les points $(1, 1)$, $(2, 3)$, $(3, 2)$, $(4, 4)$. Dessine-les mentalement : quand $x$ est au-dessus de sa moyenne, $y$ l'est-il aussi, plutôt ? La mesure de « varier ensemble » doit-elle sortir positive, négative ou nulle ?
> Écris ta réponse avant de lire la suite.
>
> <details><summary>Réponse</summary>
>
> Positive : les deux points à droite du centre $(2{,}5 ;\ 2{,}5)$ sont aussi au-dessus, les deux à gauche en dessous, malgré le zigzag entre $(2, 3)$ et $(3, 2)$. Le calcul ci-dessous donne 1.
>
> </details>

La **covariance** est la moyenne des **produits des écarts** à la moyenne :

$$\mathrm{Cov}(x, y) = \frac{1}{n - \mathrm{ddof}}\sum_{i=1}^{n}(x_i - \bar{x})(y_i - \bar{y})$$

Quand un individu est au-dessus de la moyenne pour $x$ **et** pour $y$ (ou en dessous pour les deux), le produit est positif ; quand il est au-dessus pour l'une et en dessous pour l'autre, il est négatif. Une covariance **positive** signifie donc que les deux variables ont tendance à monter ensemble, une covariance **négative** que l'une baisse quand l'autre monte, une covariance proche de 0 qu'aucune tendance en ligne droite ne domine. On a $\mathrm{Cov}(x, x) = \mathrm{Var}(x)$. Chaque point est comparé au **centre** du nuage $(\bar{x}, \bar{y})$, jamais à son voisin de gauche : dans un nuage croissant mais bruité, $y$ monte ou descend au hasard d'un point au suivant, et la covariance est pourtant nettement positive.

**Mini-exemple.** Pour les points $(1, 1)$, $(2, 3)$, $(3, 2)$, $(4, 4)$ : $\bar{x} = \bar{y} = 2{,}5$, les écarts valent $(-1{,}5 ; -0{,}5 ; 0{,}5 ; 1{,}5)$ pour $x$ et $(-1{,}5 ; 0{,}5 ; -0{,}5 ; 1{,}5)$ pour $y$, les produits $2{,}25$, $-0{,}25$, $-0{,}25$ et $2{,}25$, de somme 4. Avec ddof = 0 : $\mathrm{Cov}(x, y) = 4 / 4 = 1$.

La covariance a un défaut : son **unité** est le produit des unités (des mm × g pour la nageoire et la masse), et sa taille change avec elles. Mesure la masse en kilogrammes plutôt qu'en grammes, et la covariance est divisée par 1 000 : impossible de dire si une covariance est « grande ».

### 2.8.2 · La corrélation ⏩

Pour se débarrasser des unités, on divise la covariance par les deux écarts-types : c'est le **coefficient de corrélation de Pearson** (*Pearson correlation coefficient*), ou simplement la **corrélation** :

$$r = \frac{\mathrm{Cov}(x, y)}{\sigma_x \cdot \sigma_y} \in [-1, 1]$$

(avec le même ddof partout : il se simplifie). $r = 1$ exactement quand les points sont alignés sur une droite croissante, $r = -1$ sur une droite décroissante ; plus $|r|$ est proche de 1, plus le nuage est serré autour d'une droite. Dans le mini-exemple, $\sigma_x = \sigma_y = \sqrt{1{,}25}$ et $r = \frac{1}{1{,}25} = 0{,}8$. La corrélation ne change pas quand on change d'unité ou d'origine (degrés Celsius ou Fahrenheit, grammes ou kilogrammes) : tu le démontres en 2.8. C'est aussi le **cosinus** de l'angle entre les deux vecteurs d'écarts $(x_i - \bar{x})$ et $(y_i - \bar{y})$ (0B, 101.3.3), ce qui explique qu'elle reste entre −1 et 1.

```python
>>> x, y = np.array([1, 2, 3, 4]), np.array([1, 3, 2, 4])
>>> np.cov(x, y, ddof=0)[0, 1], round(np.corrcoef(x, y)[0, 1], 4)
(np.float64(1.0), np.float64(0.8))
```

![Six nuages de points et leur corrélation](figures/correlations.png)

*À regarder : de gauche à droite, le nuage se desserre puis se renverse ; le dernier est une parabole,* $r \approx 0$ *et pourtant* $y$ *dépend de* $x$*. Dans le notebook, avant 2.27, un curseur te fait déformer un nuage de −1 à 1.*

Des repères courants : $|r|$ en dessous de 0,3 environ, corrélation faible ; entre 0,3 et 0,7, modérée ; au-dessus de 0,7, forte. Ces seuils varient d'un domaine à l'autre : regarde toujours le nuage.

> ⚠️ **Piège classique — deux contresens à éviter** — (1) **Une corrélation nulle ne veut pas dire « aucun lien ».** Elle veut dire « aucun lien **en ligne droite** ». Sur le dernier nuage de la figure, $y$ est presque entièrement déterminé par $x$ (une parabole), et pourtant $r \approx 0$ ; des points en arc de cercle ont eux aussi une covariance nulle, et l'on peut très bien prédire $y$ à partir de $x$. De même, parler de « corrélation non linéaire » pour toute valeur de $r$ autre que ±1 n'est pas le vocabulaire usuel : le $r$ de Pearson mesure toujours la **part linéaire** du lien, et $|r| < 1$ veut simplement dire que les points ne sont pas tous sur une droite. (2) **Corrélation n'est pas causalité.** Les ventes de glaces et les noyades sont corrélées, parce que toutes deux augmentent en été : une troisième variable, la **variable de confusion** (*confounder*), explique les deux. Il peut aussi y avoir une causalité à l'envers, ou une simple coïncidence. Le moyen le plus sûr d'établir une cause est une expérience contrôlée (tirer au sort qui reçoit un traitement).

### Matrices de covariance et de corrélation

> 🧮 **Rappel maths — la matrice de covariance** — Avec $p$ variables (les colonnes d'un tableau $\mathbf{X}$ de forme $(n, p)$, 0B), on range toutes les covariances deux à deux dans un tableau $p \times p$ : la case $(j, k)$ contient $\mathrm{Cov}(\text{colonne } j, \text{colonne } k)$. La **diagonale** contient les variances (la covariance d'une colonne avec elle-même), et le tableau est **symétrique** ($\mathrm{Cov}(x, y) = \mathrm{Cov}(y, x)$). La **matrice de corrélation** fait de même avec $r$ : des 1 sur la diagonale, des valeurs entre −1 et 1 ailleurs. Exemple, avec sa matrice de covariance (ddof = 0) :
>
> $$\mathbf{X} = \begin{pmatrix} 1 & 2 \cr 2 & 4 \cr 3 & 6 \cr 4 & 8 \end{pmatrix}, \qquad \text{covariance} = \begin{pmatrix} 1{,}25 & 2{,}5 \cr 2{,}5 & 5 \end{pmatrix}.$$
>
> La seconde colonne de $\mathbf{X}$ est le double de la première, et la matrice de corrélation n'a que des 1.

En pratique : `df.cov(numeric_only=True)` et `df.corr(numeric_only=True)` en pandas, `np.cov(X, rowvar=False)` et `np.corrcoef(X, rowvar=False)` en NumPy (sans `rowvar=False`, NumPy considère que chaque **ligne** est une variable : piège classique). La matrice de corrélation d'un tableau de features repère d'un coup d'œil les colonnes redondantes (ch. 1, 1.4) ; la matrice de covariance est le point de départ de l'analyse en composantes principales (ch. 12). Tu les calculeras pour les manchots en 2.28.

> 🕰️ **Mise à jour (2026) — diviser par n ou par n − 1** — **En 2018 :** variance, écart-type et covariance se présentaient sans toujours préciser si l'on divise par $n$ ou par $n - 1$. · **Aujourd'hui :** les valeurs par défaut diffèrent : NumPy divise par $n$ pour `var` et `std` (`ddof=0`) mais par $n - 1$ pour `cov` ; pandas par $n - 1$ pour `var`, `std` et `cov` ; le `StandardScaler` de scikit-learn utilise `ddof=0` ; `mylearn.stats` divise par $n$ partout, paramètre réglable. La corrélation n'en dépend pas. · **Faut-il quand même l'apprendre ?** Oui : une cause fréquente d'écarts entre deux calculs « identiques » (2.R2, 2.29). Précise toujours ddof.
> <details><summary>Sources</summary>
>
> [NumPy, `numpy.var`](https://numpy.org/doc/stable/reference/generated/numpy.var.html) et [`numpy.cov`](https://numpy.org/doc/stable/reference/generated/numpy.cov.html) ; [pandas, `DataFrame.std`](https://pandas.pydata.org/docs/reference/api/pandas.DataFrame.std.html) ; [scikit-learn, `StandardScaler`](https://scikit-learn.org/stable/modules/generated/sklearn.preprocessing.StandardScaler.html).
>
> </details>

## 2.9 · Le quartet d'Anscombe

En 1973, le statisticien Francis Anscombe publie quatre petits jeux de 11 points $(x, y)$ qui ont les **mêmes** statistiques : moyenne de $x$ égale à 9, moyenne de $y$ à 7,50, mêmes variances, corrélation 0,816 et même droite de régression $y = 3 + 0{,}5 \cdot x$. Leurs nuages n'ont pourtant rien en commun : un nuage allongé ordinaire, une courbe, une droite parfaite dérangée par un point isolé, et une colonne verticale plus un point extrême.

![Le quartet d'Anscombe](figures/anscombe.png)

*À regarder : la même droite orange et le même r = 0,82 sur les quatre ; seul le I mérite une droite (II est une courbe, III une droite et un point aberrant, IV un seul point qui fait tout).*

La leçon : les statistiques résument, elles ne remplacent pas un **graphique**. Avant de calculer une moyenne ou une corrélation, trace l'histogramme de chaque variable et le nuage de chaque paire de variables. Tu redessines le quartet en 2.30, tu lis l'article en 2.12 et tu fabriques ton propre jeu « mêmes statistiques, autre dessin » en 2.32.

Remarque sur les chiffres : selon les sources, on lit pour le quartet des écarts-types de 3,16 pour $x$ et 1,94 pour $y$, ou des variances de 11 et 4,125. Ce n'est pas une contradiction, mais encore la question du diviseur (§2.3.2) : tu trancheras en 2.12.

> 🕰️ **Mise à jour (2026) — Anscombe et le Datasaurus** — **En 2018 :** le quartet d'Anscombe était l'exemple de référence. · **Aujourd'hui :** l'exemple vedette est le **Datasaurus Dozen** de J. Matejka et G. Fitzmaurice (CHI 2017) : treize nuages (un dinosaure, un cercle, une étoile…) qui partagent, à deux décimales près, moyennes, écarts-types et corrélation, obtenus en déplaçant les points petit à petit. Regarder les données (histogrammes, nuages, *pairplot*) est une étape obligée de toute **analyse exploratoire** (*exploratory data analysis*, EDA). · **Faut-il quand même l'apprendre ?** Oui : le quartet reste l'argument le plus court pour convaincre quelqu'un de tracer ses données.
> <details><summary>Sources</summary>
>
> F. J. Anscombe, « Graphs in Statistical Analysis », *The American Statistician*, 27 (1), 1973 ; [Autodesk Research, « Same Stats, Different Graphs »](https://www.research.autodesk.com/publications/same-stats-different-graphs/).
>
> </details>

## Les pièges classiques ⚠️ (récapitulatif)

| Piège | Exemple | Ce qu'il faut faire |
|---|---|---|
| résumer par la moyenne des données asymétriques | « le salaire moyen de l'équipe est 4 800 € », à cause d'un seul salaire très élevé | donner aussi la médiane, et regarder l'histogramme |
| appeler « probabilités » des comptages | « Biscoe : 168 » | diviser par le total (la somme doit valoir 1) |
| lire une densité comme une probabilité | « la densité vaut 2, donc la probabilité aussi » | une probabilité est une **aire** sous la densité |
| oublier la graine, ou utiliser l'état global | `np.random.seed(0)` au milieu du code | `rng = np.random.default_rng(seed)` et le passer aux fonctions |
| appliquer 68-95-99,7 à n'importe quelle distribution | une loi uniforme, des salaires | vérifier d'abord que l'histogramme ressemble à une cloche |
| mélanger ddof = 0 et ddof = 1 | NumPy et pandas donnent deux écarts-types différents | préciser `ddof` à chaque calcul |
| `np.cov(X)` sur un tableau (individus × variables) | une matrice $n \times n$ au lieu de $p \times p$ | `rowvar=False` |
| croire que `rng.choice` tire sans remise | un « sous-échantillon » avec des doublons | `replace=False` |
| supposer des données i.i.d. quand elles ne le sont pas | découpage au hasard d'une série temporelle | découper dans le temps, grouper par individu (ch. 8) |
| rééchantillonner le bootstrap avec une taille plus petite que $n$ | intervalle bien trop large | rééchantillons de taille $n$ |
| croire que le bootstrap corrige un échantillon biaisé | un sondage auprès des seuls utilisateurs d'une application | se demander d'abord **qui** est dans l'échantillon |
| conclure « pas de lien » de $r \approx 0$ | une relation en U | tracer le nuage |
| conclure « cause » de $r$ élevé | glaces et noyades | chercher une variable de confusion |

## Liens avec les autres chapitres 🔗

- **0A et 0B** : NumPy (`axis`, `default_rng`, tri), pandas (`describe`, `groupby`), Σ, moyenne pondérée, variance et espérance, indépendance, dénombrement, vecteurs, produit scalaire et cosinus.
- **Ch. 1** : le jeu de test et l'accuracy, qui supposent des données i.i.d. ; le découpage entraînement/test, un tirage sans remise ; le mélange des exemples à chaque epoch.
- **Ch. 3 et 4** : probabilités conditionnelles et jointes, règle de Bayes, mesures de la qualité d'un classifieur.
- **Ch. 8** : découpages, validation croisée, variabilité d'un score selon la graine et le découpage.
- **Ch. 12** : standardisation (z-score), valeurs manquantes, matrice de covariance et analyse en composantes principales.
- **Ch. 14** : *bagging* et forêts aléatoires, fondés sur des rééchantillons bootstrap.
- **Ch. 16, 17 et 20** : initialisation aléatoire des poids (lois uniforme et normale), softmax et loi catégorielle, *dropout* (loi de Bernoulli).
- **Ch. 22 et 27, bonus B3 à B5** : générer un texte ou une image, c'est tirer dans une loi apprise.

## Guide de lecture et de travail

**Lecture.** Les sections marquées ⏩ sont celles du **parcours rapide** (§2.2, §2.3.2, §2.5, §2.5.1, §2.5.2, §2.6, §2.8, §2.8.1 et §2.8.2) ; les autres parcours lisent toute la fiche. Refais chaque mini-exemple sur papier, et réponds à chaque ✋ avant de déplier sa réponse.

**Parcours rapide.** Les quiz Q1 à Q3, Q5, Q6 et Q8 à Q10, Q12, les rappels, les exercices papier 2.1, 2.4 et 2.7, l'oral 2.9 et le cas 2.10 ; dans le notebook : les tendances centrales (2.13), la dispersion (2.15), les tirages avec ou sans remise (2.21), le bootstrap (2.22, 2.24), la covariance et la corrélation (2.26, 2.27) ; les cinq questions d'entretien. **Parcours maths** : les quiz Q2, Q4, Q5, Q7 et Q11, le rappel R3, tous les exercices papier (2.1 à 2.8), l'estimation 2.11 et, dans le notebook, les exercices qui programment les formules (2.13, 2.15, 2.16, 2.18, 2.19, 2.21 à 2.23, 2.25 à 2.28, 2.30 et 2.32). **Parcours code** : le rappel 2.R2 et tout le notebook, sauf la lecture de nuages de points 2.27. La liste exacte est dans `docs/PARCOURS.md`.

## Pour aller plus loin

- Brown University, [*Seeing Theory*](https://seeing-theory.brown.edu/) : une introduction très visuelle et interactive aux probabilités et aux statistiques (lois, estimation, intervalles de confiance), gratuite, en anglais.
- [Khan Academy, *Statistiques et probabilités*](https://fr.khanacademy.org/math/statistics-probability) : des cours et exercices gratuits en français, pour reprendre pas à pas moyenne, écart-type, loi normale et corrélation.
- [Autodesk Research, *Same Stats, Different Graphs*](https://www.research.autodesk.com/publications/same-stats-different-graphs/) : la page du Datasaurus Dozen, avec l'animation qui transforme un dinosaure en étoile sans changer les statistiques.
- [SciPy, `scipy.stats.bootstrap`](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.bootstrap.html) : la documentation de l'outil professionnel du bootstrap, avec des exemples commentés (à lire après 2.22).
- B. Efron et R. J. Tibshirani, *An Introduction to the Bootstrap* (Chapman & Hall/CRC, 1993) : la référence de l'inventeur de la méthode, pour qui voudra aller au fond des choses.

<details>
<summary>📖 Si tu lis Glassner — chapitre 2 (vol. 1, p. 46-96)</summary>

**Correspondance.** Les numéros de sections de la fiche sont ceux du livre (§2.1 « Why This Chapter Is Here » à §2.9 « Anscombe's Quartet ») ; les sections « Résumer une liste de nombres », « Mesurer la dispersion » et « Matrices de covariance et de corrélation » sont des ajouts de la fiche, le livre restant qualitatif (pas de formules). Ses images : la casse de voitures et sa roue de fête foraine (§2.2, figures 2.1 à 2.4) ; les lampes à lave et random.org comme sources de hasard (§2.2.1) ; la pièce équilibrée et la pièce truquée (§2.3.3) ; le dé à 20 faces et les dates d'anniversaire (§2.3.4) ; quatre nombres impairs d'espérance 4 (§2.3.5) ; la longueur du pelage selon l'animal tiré (§2.4) ; les livres empruntés ou photocopiés, le café et le poker (§2.5) ; trois objets A, B, C (§2.5.3) ; une population de 5 000 entiers et des bootstraps de 20 (§2.6, figures 2.15 à 2.18) ; la photo de 500 × 500 pixels (§2.7) ; le lac, la neige et les baigneurs, puis la guitare mesurée en plusieurs unités (§2.8) ; ses figures 2.22 à 2.29 (nuages et corrélations) et 2.31-2.32 (Anscombe). Au ch. 14, le livre revient sur le bootstrap pour les forêts aléatoires.

**Le livre, corrigé.**

> ⚠️ **Le livre, corrigé — le mode quand tout est à égalité** — §2.2 : le livre dit qu'une liste n'a « pas de mode » si aucune valeur n'est plus fréquente que les autres. Les bibliothèques font autrement : `statistics.multimode` (Python) et `Series.mode()` (pandas) renvoient **toutes** les valeurs à égalité, et c'est la convention de `mylearn.stats.mode` (2.13).

> ⚠️ **Le livre, corrigé — deux définitions de « variable aléatoire »** — §2.2 : le livre présente une variable aléatoire comme une procédure qui reçoit une distribution et renvoie une valeur tirée selon elle. C'est le point de vue du programmeur ; en mathématiques, une variable aléatoire est une fonction qui associe un nombre à chaque issue possible, et la distribution est sa loi, pas son entrée.

> ⚠️ **Le livre, corrigé — l'écart-type ne se définit pas par les 68 %** — §2.3.2 : le livre présente l'écart-type d'une normale comme la demi-largeur de la bande centrale qui contient 68 % de l'aire. C'est une propriété de la loi normale, pas une définition (⚠️ Piège classique de la §2.3.2).

> ⚠️ **Le livre, corrigé — ce que mesure vraiment la covariance** — §2.8.1 : le livre présente la covariance à partir de la façon dont $y$ change quand on passe d'un point au **suivant**, de gauche à droite. La définition compare chaque point au **centre** du nuage, pas à son voisin.

> ⚠️ **Le livre, corrigé — corrélation nulle et prédiction** — §2.8.2 : le livre montre des points en arc de cercle de covariance nulle (figure 2.24), puis affirme qu'une corrélation nulle signifie qu'on ne peut rien prédire ; il appelle « corrélation non linéaire » toute valeur de $r$ autre que ±1. Voir le ⚠️ « deux contresens » de la §2.8.2.

**Ce que le livre fait autrement.** Il appelle « pdf » la loi d'une variable discrète et « multinoulli » la loi catégorielle (🕰️ de la §2.2) ; il explique les graines sans API (🕰️ de la §2.2.1) ; ses bootstraps sont des rééchantillons de 20 éléments tirés dans un échantillon de 500, en très grand nombre (🕰️ de la §2.6 ; tu le testes en 2.23) ; il donne pour le quartet d'Anscombe des écarts-types de 3,16 et 1,94 (§2.9), là où les tableaux habituels donnent des variances de 11 et 4,125 (2.12). Il ne précise jamais si l'on divise par $n$ ou par $n - 1$ (🕰️ de la §2.8).

**Coquilles et renvois.** Voir `annexes/errata_livre.md#ch2`.

</details>
