# 9 · Overfitting et underfitting — fiche de cours

> **Ce que tu sauras faire.** Lire deux courbes d'erreur et dire si un modèle sous-apprend ou surapprend, choisir le bon remède (plus de données, plus de capacité, une pénalité, l'early stopping), écrire toi-même la régression linéaire, Ridge et le Lasso, et expliquer ce que veulent dire **biais** et **variance**, et pourquoi leur compromis n'est pas une loi.

| | |
|---|---|
| **Livre** | vol. 1, ch. 9 « Overfitting and Underfitting », p. 338-373 (§9.1 à §9.7) ; annexe repliée en fin de fiche |
| **Temps total estimé** | ≈ 15 h : la fiche ≈ 1 h 05 (ses ✋ et ses mini-exemples compris), exercices ≈ 13 h, 20 flashcards ≈ 0,7 h ; lecture d'origine facultative (annexe en fin de fiche) |
| **Prérequis** | 0B (dérivées partielles, minimum d'une fonction, valeur absolue) · ch. 2 (moyenne, variance et ddof, z-score) · ch. 5 (descente de gradient) · ch. 6 (cross-entropy) · ch. 8 (entraînement, validation et test, validation croisée, fuites, $R^2$, `PolyFit`) · ch. 4 (règle de Bayes), pour la seule section facultative 9.7 |
| **Fichiers du chapitre** | `02_exercices.md` (quiz, rappels, papier, réflexion, entretien) · `03_notebook.ipynb` · `04_indices.md` · `05_solutions.md` et `05_solutions.ipynb` · `06_mes_reponses.md` · `flashcards.csv` |
| **mylearn** | `linear.py` : `mean_squared_error`, `mean_absolute_error` et `r2_score` (9.14), `polynomial_features` (9.15), `LinearRegression` (9.16), `Ridge` (9.17), `soft_threshold` et `Lasso` (9.23), `bias_variance_decomposition` (9.24), et, facultatif, `bayes_line_posterior` (9.26). Le MP2 utilise les six premières ; le ch. 12 réutilise Ridge |

## Feuille de route

**Objectif en une phrase :** diagnostiquer l'underfitting et l'overfitting sur des courbes, et régler la capacité d'un modèle (degré, pénalité, durée d'entraînement) par validation. **Temps :** ≈ 15 h, soit 6 séances de 2 h 30 ; parcours rapide ≈ 10 h.

1. ☐ **Lis** §9.1 et §9.2 → quiz Q1 à Q3, rappel R2 → papier ✏️ 9.1 → **notebook** 📦 9.12 puis 🔮 9.13, **avant** de lire §9.3 : le 🔮 te fait prédire ce que la suite explique.
2. ☐ **Lis** §9.3 et §9.4 → quiz Q4 à Q6, rappel R1 → papier ∂ 9.2, ✏️ 9.5, 📈 9.9, ⚖️ 9.10 → notebook, partie A (9.14 à 9.17).
3. ☐ **Lis** §9.5 → quiz Q7 et Q8 → papier ∂ 9.3 (∂ 9.6 facultatif) → notebook, partie B (9.18 à 9.23 ; le 🔮 9.19 avant de toucher aux chemins de régularisation).
4. ☐ **Lis** §9.6 → quiz Q9 et Q10, rappel R3 → papier ✏️ 9.4, oral 🗣️ 9.8, lecture 📄 9.11 → notebook, parties C et D (9.24, puis 9.28 à 9.31 ; 9.25 à 9.27 facultatifs).
5. ☐ **Partie 0** du notebook (en fin de notebook) : reporte tes réponses courtes, puis compare avec `05_solutions.md`.
6. ☐ **Entretien** 9.E1 à 9.E5 à voix haute, puis les **flashcards** (10 min par jour jusqu'au ch. 10).

Si tu bloques : règle des 15 minutes, puis `04_indices.md`, un niveau à la fois. La section 9.7 (une droite par la règle de Bayes) et les encadrés « 📚 Pour aller plus loin » sont facultatifs, sauf l'annexe des formules (moindres carrés, Ridge, Lasso), que les énoncés de 9.16, 9.17 et 9.23 consultent.

<details>
<summary>Quel exercice pour quelle section (tableau de correspondance)</summary>

| Section | Quiz 🧠 et rappels 🔁 | Papier ✏️ ∂ et réflexion | Notebook | Entretien 💼 |
|---|---|---|---|---|
| 9.1 et 9.2 Overfitting et underfitting | Q1, Q2, Q3, R2 | 9.1 | 9.12, 9.13, 9.14, 9.21 | E2 |
| 9.3 Reconnaître l'overfitting | Q4, Q5, R1 | 9.2, 9.9, 9.10 | 9.15, 9.16, 9.18, 9.20, 9.21 | E4 |
| 9.4 L'early stopping | Q6 | 9.5, 9.9 | 9.20 | E4 |
| 9.5 La régularisation | Q7, Q8 | 9.3, 9.6 (facultatif) | 9.17, 9.18, 9.19, 9.22, 9.23, 9.28, 9.31 | E3 |
| 9.6 Biais et variance | Q9, Q10, R3 | 9.4, 9.8, 9.11 | 9.24, 9.25 (facultatif), 9.29, 9.30 | E1, E5 |
| 9.7 Une droite par la règle de Bayes (facultatif) | Q11 | 9.7 | 9.26, 9.27 | |

</details>

<details>
<summary>Lire les formules</summary>

$n$ est le nombre d'exemples et $p$ le nombre de features ; $\mathbf{X}$ est la matrice des données ($n$ lignes, $p$ colonnes), $\mathbf{y}$ le vecteur des cibles et $\hat y_i$ la prédiction pour l'exemple $i$. Un modèle linéaire a des **poids** $\mathbf{w}$ (un par feature) et une **ordonnée à l'origine** $b$ (*intercept*) : $\hat y_i = \mathbf x_i \cdot \mathbf{w} + b$. $\lVert \mathbf{w} \rVert^2 = \sum_j w_j^2$ est la norme L2 au carré, $\lVert \mathbf{w} \rVert_1 = \sum_j |w_j|$ la norme L1. $f$ est la courbe idéale, sans bruit ; $\hat{f}$ un modèle ajusté sur un dataset ; $\bar{f}$ le modèle moyen sur beaucoup de datasets ; $\sigma$ l'écart-type du bruit. La force de la régularisation se note $\lambda$ (lambda) ; scikit-learn et `mylearn` l'appellent `alpha` : c'est le même réglage, avec des conventions d'échelle à surveiller (section 9.5).

</details>

## Objectifs d'apprentissage

À la fin du chapitre, tu sais :
- **diagnostiquer** l'underfitting et l'overfitting à partir des courbes d'entraînement, de validation et d'apprentissage, et **choisir** le remède qui convient ;
- **implémenter** `LinearRegression`, `Ridge`, `Lasso` et `polynomial_features`, et les **vérifier** contre scikit-learn ;
- **expliquer** pourquoi la pénalité L1 met des poids exactement à zéro, et **dériver** les moindres carrés et Ridge en dimension 1 ;
- **appliquer** l'early stopping avec une patience, et **choisir** la force de la régularisation par validation croisée ;
- **mesurer** le biais² et la variance d'une famille de modèles par simulation, et les relier à la complexité ;
- **expliquer** la double descente et ce qu'elle change, ou non, au compromis biais-variance.

> 🎯 **Où tu vas t'en servir**
> - **Mini-projet :** MP2.3 : tes `polynomial_features`, `Ridge` et `Lasso` (9.15, 9.17, 9.23) tracent les courbes de validation qui choisissent le degré et α des prix de California ; MP2.5 : la courbe d'apprentissage de 9.21 dit s'il faut plus de districts.
> - **Entretien :** « expliquez le compromis biais-variance » (💼 9.E1), « L1 ou L2 ? » (9.E3), « comment détectez-vous l'overfitting avant la mise en production ? » (9.E4).
> - **Métier :** devant un modèle décevant, le premier geste d'un data scientist : comparer l'erreur d'entraînement à une référence, puis à la validation, avant de demander des données ou un modèle plus gros.
> - **Ce que tu sauras montrer :** `mylearn.linear`, une régression linéaire, Ridge et un Lasso par descente de coordonnées écrits à la main et identiques à scikit-learn, et une courbe en U du biais et de la variance que tu as mesurée toi-même.
> - **Si tu n'as que 20 minutes ce soir :** ✏️ 9.1, 📦 9.12, les dix premières flashcards.

## L'essentiel en 10 lignes

1. Un modèle fait de l'**underfitting** quand il n'a pas assez appris des données d'entraînement : il se trompe autant sur elles que sur des données nouvelles, et beaucoup. Il fait de l'**overfitting** quand il a appris aussi les détails du hasard de son échantillon : excellent sur l'entraînement, il se trompe nettement plus sur des données nouvelles.
2. On les distingue en comparant l'erreur d'entraînement et l'erreur de **validation**, qui estime l'erreur sur des données nouvelles (ch. 8) : deux erreurs hautes et proches signalent l'underfitting ; une erreur d'entraînement basse et un **écart** qui se creuse, l'overfitting.
3. Au fil de l'entraînement, l'erreur de validation baisse, plafonne, puis remonte quand l'overfitting commence. L'**early stopping** s'arrête après une **patience** sans amélioration et recharge les meilleurs poids.
4. La **capacité** (*capacity*) d'un modèle, sa souplesse, se règle par sa forme (le degré d'un polynôme, le nombre de features, la taille d'un réseau) et par la **régularisation**.
5. Régulariser, c'est ajouter une préférence pour les modèles simples : la plus courante pénalise la taille des poids. La pénalité **L2** (Ridge) rétrécit les poids dans leur ensemble, en général sans les annuler ; la pénalité **L1** (Lasso) en met beaucoup **exactement à zéro**. Leur force $\lambda$ est un hyperparamètre, choisi par validation.
6. Le **biais** et la **variance** décrivent une **famille** de modèles entraînés sur des datasets différents : le biais mesure l'écart entre le modèle moyen et la vraie courbe, la variance la dispersion des modèles autour de leur moyenne.
7. L'erreur **quadratique** attendue sur une donnée nouvelle se décompose exactement en **biais² + variance + bruit** ; le bruit est un plancher qu'aucun modèle ne franchit.
8. Augmenter la capacité fait en général baisser le biais et monter la variance : c'est le **compromis biais-variance**, et sa courbe en U. Ce n'est pas une loi : plus de données fait baisser la variance sans faire monter le biais, et la **double descente** montre que l'erreur peut redescendre au-delà du point où le modèle passe par tous les points d'entraînement.
9. Les remèdes ne sont pas les mêmes : contre l'overfitting, plus de données, plus de régularisation, un modèle plus simple, l'early stopping ; contre l'underfitting, plus de capacité, de meilleures features, moins de régularisation, un entraînement plus long.
10. Plus de données ne soigne pas l'underfitting : avant d'en acheter, trace une courbe d'apprentissage.

![La carte du chapitre : trois polynômes ajustés aux mêmes 15 points bruités d'un cosinus ; le degré 1 est trop rigide, le degré 4 à peu près juste, le degré 12 trop souple, qui ondule entre les points et s'envole aux bords](figures/trois_ajustements.png)

*À regarder : les trois mêmes 15 points, trois capacités ; à gauche la courbe rate la cloche (underfitting), à droite elle passe par chaque point et s'envole aux bords (overfitting).*

## 9.1 · Pourquoi ce chapitre ?

Un modèle n'apprend que de son échantillon, mais on le juge sur les cas qui viendront ensuite. Deux échecs le guettent : n'avoir pas retenu assez de la structure des données, c'est l'**underfitting** (*sous-apprentissage*) ; avoir retenu, en plus de la structure, les accidents propres à cet échantillon-là, c'est l'**overfitting** (*surapprentissage*). Le second est le plus fréquent avec les modèles modernes, très souples.

Ce chapitre est le pivot de la partie II : il donne le vocabulaire (biais, variance, capacité, régularisation) et les gestes (courbes d'erreur, early stopping, choix de $\lambda$ par validation croisée) que tous les chapitres suivants supposent. Tu y construis aussi la première vraie famille de modèles de `mylearn` : la régression linéaire et ses deux versions pénalisées, que le mini-projet de la partie II utilisera.

## 9.2 · Overfitting et underfitting ⏩

Trois erreurs se distinguent, à ne jamais confondre :
- l'**erreur d'entraînement** (*training error*, ou *training loss*), mesurée sur les exemples qui ont servi à apprendre ;
- l'**erreur de généralisation** (*generalization error*), celle que le modèle fera en moyenne sur des données nouvelles de la même source ; c'est elle qui compte, et on ne la connaît jamais exactement ;
- l'**erreur de validation**, mesurée sur un jeu que le modèle n'a pas vu (ch. 8) : une **estimation** de l'erreur de généralisation, bruitée, et optimiste dès qu'on s'en sert pour choisir.

La différence entre l'erreur de validation et l'erreur d'entraînement s'appelle l'**écart de généralisation** (*generalization gap*).

> ✋ **Arrête-toi — deux classifieurs de chiffres** — Un classifieur de chiffres manuscrits se trompe sur 1 % de ses images d'entraînement et sur 14 % de ses images de validation ; un autre sur 20 % et 21 %. Un humain fait moins de 1 % d'erreurs. Quel diagnostic pour chacun ?
> Écris ta réponse avant de lire la suite.
>
> <details><summary>Réponse</summary>
>
> Le premier surapprend : un écart de 13 points. Le second sous-apprend : l'écart est faible, mais le **niveau** est plus de vingt fois celui d'un humain. Pour juger le niveau, il faut une référence.
>
> </details>

| Symptôme | Erreur d'entraînement | Erreur de validation | Écart | Diagnostic |
|---|---|---|---|---|
| le modèle ne capte même pas les exemples | haute | haute, proche | petit | underfitting |
| le modèle colle aux exemples | basse | nettement plus haute | grand, il se creuse | overfitting |
| le modèle a appris l'essentiel | basse | un peu plus haute | petit | bon compromis |

Pour juger le niveau, il faut une **référence** : l'erreur d'un humain, d'un modèle simple, ou le bruit des mesures. Le diagnostic tient alors en trois questions, dans cet ordre :

![L'arbre de diagnostic en trois questions : d'abord, les données et le protocole sont-ils sains ? Sinon, les réparer. Puis, l'erreur d'entraînement est-elle haute face à une référence ? Si oui, underfitting. Sinon, l'écart avec la validation est-il grand ? Si oui, overfitting ; sinon, bon compromis](figures/arbre_diagnostic.png)

*À regarder : la première question n'est pas un score ; une fuite ou des labels faux faussent tous les chiffres qui suivent.*

> 🧮 **Rappel maths — mesurer l'erreur d'une régression**
>
> **L'idée.** On compare chaque prédiction à sa cible par son **résidu** $y_i - \hat y_i$, puis on résume tous les résidus en un nombre.
>
> **La formule.** $\mathrm{MSE} = \frac{1}{n}\sum_i (y_i - \hat y_i)^2$ (*mean squared error*, la loss des moindres carrés, dans l'unité de la cible au carré) ; $\mathrm{RMSE} = \sqrt{\mathrm{MSE}}$ (revenue à l'unité de la cible) ; $\mathrm{MAE} = \frac{1}{n}\sum_i |y_i - \hat y_i|$ (*mean absolute error*, qui ne met pas les grosses erreurs au carré) ; $R^2 = 1 - \frac{\sum_i (y_i - \hat y_i)^2}{\sum_i (y_i - \bar{y})^2}$ (ch. 8 : 1 est parfait, 0 ne fait pas mieux que la moyenne, négatif fait pire).
>
> **Sur un exemple.** Cibles 1, 4, 6 et prédictions 2, 4, 3 : résidus −1, 0 et 3, donc MSE $= 10/3 \approx 3{,}33$, RMSE $\approx 1{,}83$, MAE $= 4/3 \approx 1{,}33$, et $R^2 = 1 - 10/(38/3) \approx 0{,}21$. Le résidu de 3 fournit 9 des 10 unités de la somme des carrés, mais seulement 3 des 4 unités de la somme des valeurs absolues : quelques **points aberrants** (*outliers*) pèsent bien plus sur la MSE que sur la MAE. Entre les deux, la **loss de Huber** (*Huber loss*) est quadratique pour les petits résidus et linéaire au-delà d'un seuil. Dans `mylearn`, ce sont les trois fonctions de 9.14.

### 9.2.1 · L'overfitting : apprendre le hasard de l'échantillon

Imagine un mariage où tu retiens le prénom de chaque invité grâce à un seul détail : la moustache de Walter, les lunettes rouges de Léa. Ça marche pendant la soirée, et ça trompe dès qu'un autre invité porte une moustache. Le mécanisme est général : une règle qui s'appuie sur une particularité de l'échantillon (un détail qui, **par hasard**, suffit à reconnaître les exemples) réussit à l'entraînement et échoue ailleurs. Au ch. 8, c'était le décor des photos (les raccourcis appris) ; l'hôpital d'origine d'une radiographie en est un cousin plus tenace : une corrélation due à la collecte, que plus de données du même genre ne fait pas disparaître. *Mini-exemple.* Dans un jeu d'entraînement de 40 maisons, les trois dont le numéro de rue finit par 7 se trouvent être les plus chères ; un modèle assez souple pour s'en servir obtient une erreur d'entraînement plus basse, et surestimera le prix des maisons nouvelles dont le numéro finit par 7.

Trois parades : **régulariser** (section 9.5), **arrêter l'entraînement à temps** (section 9.4), et, la plus efficace quand elle est possible, **plus de données** : avec 4 000 maisons au lieu de 40, la coïncidence des numéros en 7 disparaît d'elle-même.

### 9.2.2 · L'underfitting ⏩

En face, l'underfitting : le modèle passe à côté d'une partie de la structure des données. Une droite pour une relation en cloche, un modèle à trois features quand il en faudrait dix, une régularisation trop forte, un réseau arrêté après deux epochs : le modèle se trompe dès l'entraînement.

> ⚠️ **Piège classique — « plus de données soigne l'underfitting »** — Non : un modèle trop rigide reste trop rigide avec dix fois plus d'exemples. Ses erreurs d'entraînement et de validation se rejoignent vite et plafonnent haut (panneau (a) de la figure `apprentissage.png`, section 9.3). Plus de données réduit surtout la **variance**, donc l'overfitting. Contre l'underfitting, il faut plus de **capacité** : un modèle plus souple, de meilleures features, moins de régularisation, un entraînement plus long.

| | Contre l'overfitting | Contre l'underfitting |
|---|---|---|
| données | plus d'exemples, augmentation de données | de meilleures features (pas forcément plus d'exemples) |
| modèle | plus simple : moins de features, degré plus bas, réseau plus petit | plus souple : plus de features, degré plus haut, réseau plus grand |
| régularisation | plus forte ($\lambda$ plus grand), dropout | plus faible |
| entraînement | early stopping | plus long, learning rate mieux réglé |

> 💼 **En entreprise** — L'ordre des actions compte, et c'est celui de l'arbre ci-dessus : vérifier les données et le protocole (une fuite fait croire à un modèle excellent, un label faux à un modèle médiocre), comparer l'erreur d'entraînement à une référence, puis seulement l'écart avec la validation. Collecter des données coûte cher : avant d'en demander, trace une courbe d'apprentissage (section 9.3).

## 9.3 · Reconnaître l'overfitting ⏩

### Les courbes d'erreur au fil de l'entraînement

La figure ci-dessous montre une vraie expérience : une régression logistique (un classifieur linéaire qui sort une probabilité, au programme du ch. 13) sur 200 exemples de 150 features, dont 8 seulement portent le signal, entraînée sans pénalité par descente de gradient sur des mini-batches.

![Cross-entropy d'entraînement et de validation au fil des epochs : la validation est la meilleure à l'epoch 36, puis remonte](figures/courbes_erreur.png)

*À regarder : après l'epoch 36, les deux courbes divergent ; chaque epoch de plus n'ajoute que de l'overfitting.*

Avec 150 poids à régler et 200 exemples seulement, le modèle finit par trouver des combinaisons de features qui « expliquent » les labels d'entraînement par hasard. Sa cross-entropy d'entraînement continue de baisser (il devient de plus en plus sûr de lui sur ces exemples) pendant que celle de validation remonte : il est aussi de plus en plus sûr de lui quand il se trompe sur les autres.

### Ajuster une courbe : complexité et capacité

Ajuster une courbe à des points, c'est faire une **régression** : prédire une quantité $y$ à partir d'une entrée $x$. La carte du chapitre (en tête de fiche) le fait sur 15 points bruités d'un cosinus, avec trois polynômes. Le degré 1 ne peut pas suivre la forme en cloche : c'est l'underfitting. Le degré 12 passe tout près de chaque point, mais ses oscillations entre les points et ses envolées aux bords n'ont rien à voir avec la courbe idéale : c'est l'overfitting. La **capacité** d'un modèle mesure la variété des formes qu'il peut prendre ; pour un polynôme, elle croît avec le degré. On la contrôle de deux façons : en changeant la **forme** du modèle (le degré, le nombre de features), ou en le **régularisant** (section 9.5). Choisir le bon degré, c'est choisir un hyperparamètre : on le fait sur la validation (ch. 8). Dans le notebook, après 🔮 9.13, un widget te met les deux boutons dans la main.

> 🧮 **Rappel maths — les features polynomiales**
>
> **L'idée.** Un modèle linéaire devient polynomial si on lui donne pour features les **puissances** de $x$ ; il reste **linéaire en ses poids**, et les mêmes moindres carrés s'appliquent.
>
> **La formule.** Avec les colonnes $x, x^2, \dots, x^d$, la prédiction $w_1 x + \dots + w_d x^d + b$ est un polynôme de degré $d$. Avec $p$ features, on ajoute tous les **monômes** de degré total au plus $d$, produits croisés compris (les **interactions**) : il y en a $\binom{p+d}{d} - 1$, sans la constante.
>
> **Sur un exemple.** Pour $(u, v) = (3 ;\ 0{,}5)$ et $d = 2$ : les colonnes $u, v, u^2, uv, v^2$ valent 3 ; 0,5 ; 9 ; 1,5 ; 0,25. Le nombre de colonnes explose : 9 pour $p = 3$ et $d = 2$, mais 285 pour $p = 10$ et $d = 3$. Deux précautions : les puissances élevées ont des ordres de grandeur très différents, d'où le **z-score** des colonnes (ch. 2, calculé sur l'entraînement seul) ; et un polynôme de haut degré s'emballe aux bords, où peu de points le retiennent. scikit-learn : `PolynomialFeatures` (`include_bias=False` pour éviter la colonne de 1) ; `mylearn` : `polynomial_features` (9.15).

**Les moindres carrés.** Pour ajuster les poids, la méthode standard est celle des **moindres carrés** (*least squares*) : parmi tous les poids possibles, choisir ceux qui rendent la somme des carrés des résidus la plus petite. Pour une droite $\hat{y} = a \cdot x + b$, annuler les deux dérivées partielles (0B, ∂ 9.2) donne $a = \frac{\sum_i (x_i - \bar{x})(y_i - \bar{y})}{\sum_i (x_i - \bar{x})^2}$ et $b = \bar{y} - a \cdot \bar{x}$ : la droite passe par le point moyen. *Mini-exemple.* Les points (0 ; 1), (1 ; 2) et (2 ; 4) : $\bar{x} = 1$, $\bar{y} = 7/3$, $a = 1{,}5$ et $b = 5/6$. Avec $p$ features, on **centre** les données, on résout avec `np.linalg.lstsq` (jamais l'inverse d'une matrice), puis on retrouve $b$ avec les moyennes : c'est ta `LinearRegression` (9.16). Les équations complètes sont dans l'annexe « 📚 Pour aller plus loin » en fin de fiche.

### Le point isolé

Deux classes dans le plan, des ronds en haut, des carrés en bas, et un rond isolé chez les carrés : une frontière peut se contorsionner pour le classer juste. Erreur de saisie ou cas rare, un tel **point aberrant** (*outlier*) pèse peu face à ses nombreux voisins : pour un nouveau point tombé à côté de lui, « carré » reste le meilleur pari, et la frontière simple généralisera en général mieux, quitte à se tromper sur ce point d'entraînement. Le garder, le corriger ou l'écarter est une autre décision, qui se documente (⚖️ 9.10). Une loss robuste (la MAE ou la loss de Huber) ou la régularisation limitent son influence sans le faire disparaître des données.

### Courbes de validation et courbes d'apprentissage

Deux graphiques résument le diagnostic, et tu les traceras dans le notebook :
- la **courbe de validation** (*validation curve*) : l'erreur d'entraînement et celle de validation en fonction d'un hyperparamètre de capacité (le degré, $\lambda$, la profondeur d'un arbre), à données fixées. L'entraînement s'améliore avec la capacité ; la validation dessine en général un U, dont le creux indique le bon réglage (🔬 9.18) ;
- la **courbe d'apprentissage** (*learning curve*) : les mêmes deux erreurs en fonction du **nombre d'exemples d'entraînement**, à modèle fixé (📦 9.21). Elle dit si collecter plus de données vaut la peine.

> ✋ **Arrête-toi — acheter des données ?** — Une droite pour une relation courbe, entraînée sur 20 puis sur 450 exemples : son erreur de validation descendra-t-elle jusqu'au niveau du bruit ? Et celle d'un polynôme de degré 9 ?
> Écris ta réponse avant de lire la suite.
>
> <details><summary>Réponse</summary>
>
> La droite : non, ses deux erreurs se rejoignent et plafonnent loin au-dessus du bruit (underfitting). Le polynôme : oui, son écart énorme avec 20 exemples se referme quand $n$ grandit.
>
> </details>

![Courbes d'apprentissage d'une droite et d'un polynôme de degré 9 sur les mêmes données : la droite plafonne haut, le polynôme se rapproche du bruit quand n grandit](figures/apprentissage.png)

*À regarder : à gauche, les deux courbes collées très au-dessus de la ligne du bruit ; à droite, l'écart qui se referme.*

Lis la figure ainsi. À gauche, avec 20 exemples comme avec 450, les deux erreurs de la droite restent proches et loin au-dessus du bruit ($\sigma^2 = 0{,}16$) : la signature de l'underfitting, et plus de données n'y change rien. À droite, l'écart du polynôme est énorme avec peu d'exemples (overfitting) ; il se referme quand $n$ grandit, et les deux courbes convergent vers le bruit. (Les erreurs sont des **médianes** sur 100 tirages : avec 20 points, un polynôme de degré 9 s'emballe parfois aux bords, et quelques erreurs gigantesques écraseraient une moyenne.) Dans scikit-learn, `learning_curve` et `validation_curve` (module `model_selection`) font les calculs avec une validation croisée ; `LearningCurveDisplay` et `ValidationCurveDisplay` les dessinent. Le notebook rend cette figure manipulable avant 📦 9.21.

## 9.4 · L'early stopping ⏩

Reprends les courbes de la section 9.3 : jusque vers l'epoch 36, les deux cross-entropies baissent ; ensuite, seule celle d'entraînement continue de baisser. Garder le modèle du creux de la validation plutôt que celui de la dernière epoch, c'est l'**early stopping** (*arrêt anticipé*).

![Les courbes d'entraînement et de validation se tracent epoch par epoch ; un repère se pose sur la meilleure validation, une jauge de patience de 20 cases se remplit, l'arrêt tombe à l'epoch 56 et les poids de l'epoch 36 sont gardés, marqués d'un cadenas ; en pointillés, ce qui se serait passé jusqu'à l'epoch 150](figures/anim_early_stopping.gif)

*Regarde la jauge : elle se vide à chaque nouveau record de la validation et se remplit ensuite ; quand elle est pleine, on s'arrête et l'on revient aux poids du record, pas à ceux de l'arrêt. — [version fixe](figures/anim_early_stopping.png) · [pas à pas](figures/anim_early_stopping_pas.png) · à ton rythme dans le notebook (cellule 🎞️)*

Mesurée sur quelques centaines d'exemples, la loss de validation fluctue d'une epoch à l'autre : une hausse isolée n'est souvent qu'un écart du hasard. La règle usuelle ajoute une **patience** : on s'arrête quand la validation ne s'est pas améliorée depuis `patience` epochs, et l'on **revient aux poids de la dernière amélioration** (ceux de la meilleure epoch quand `min_delta`, la baisse minimale qui compte comme une amélioration, vaut 0, sa valeur par défaut).

> ✋ **Arrête-toi — une patience de 2** — Losses de validation des epochs 1 à 8 : 0,48 ; 0,41 ; 0,39 ; 0,40 ; 0,38 ; 0,39 ; 0,40 ; 0,41, avec une patience de 2 et `min_delta` = 0. À quelle epoch s'arrête-t-on, et quels poids recharge-t-on ? Et avec une patience de 1 ?
> Écris ta réponse avant de lire la suite.
>
> <details><summary>Réponse</summary>
>
> Patience 2 : records aux epochs 3 (0,39) puis 5 (0,38) ; les epochs 6 et 7 ne font pas mieux : arrêt à la fin de l'epoch 7, poids de l'epoch 5. Patience 1 : arrêt à l'epoch 4 avec les poids de l'epoch 3, et le minimum est manqué.
>
> </details>

En pseudo-code :

```text
meilleure ← +∞ ; attente ← 0
pour epoch = 1, 2, 3, … :
    entraîner le modèle une epoch
    v ← loss de validation
    si v < meilleure − min_delta :             # une vraie amélioration
        meilleure ← v ; copier les poids ; attente ← 0
    sinon :
        attente ← attente + 1
        si attente = patience : sortir de la boucle
recharger la copie des poids                   # ceux de la dernière amélioration
```

Avec un `min_delta` positif, l'arrêt ne vient jamais plus tard ; mais une baisse trop petite ne met à jour ni la meilleure valeur ni la copie des poids, si bien que les poids gardés ne sont plus forcément ceux de la plus petite loss (exercice 9.5). Deux remarques. (1) La patience est un hyperparamètre, et le nombre d'epochs retenu aussi : tous deux se règlent sur la **validation**, jamais sur le test (ch. 8). (2) L'early stopping est une forme de régularisation : un modèle arrêté tôt a en général des poids plus petits qu'il ne les aurait eus en continuant ; pour une régression linéaire entraînée par descente de gradient à partir de poids nuls, arrêter tôt a un effet voisin de la pénalité L2 de la section 9.5 (I. Goodfellow, Y. Bengio et A. Courville, *Deep Learning*, 2016, §7.8).

> 🕰️ **Mise à jour (2026) — l'early stopping en pratique** — **En 2018 :** les bibliothèques le proposaient déjà, avec des réglages variés. · **Aujourd'hui :** la patience est le mécanisme standard ; en PyTorch pur, on écrit la boucle ci-dessus (ch. 23). Attention aux réglages par défaut : `EarlyStopping` de Keras a `restore_best_weights=False` (le modèle garde les poids de la **dernière** epoch) et celui de PyTorch Lightning ne restaure rien. · **Faut-il quand même l'apprendre ?** Oui : c'est la même règle partout, et il faut savoir quels poids on garde à la fin. · *Sources :* repliées ci-dessous.
>
> <details><summary>Les détails par bibliothèque, et les sources</summary>
>
> PyTorch Lightning : `EarlyStopping(monitor="val_loss", patience=3, min_delta=0.0, mode="min")`, sans restauration (on retrouve les meilleurs poids avec un `ModelCheckpoint`). Keras : patience de 0 par défaut et `restore_best_weights=False`. scikit-learn 1.6 : `MLPClassifier`, `MLPRegressor` et `SGDClassifier` proposent `early_stopping=True` (ils mettent de côté `validation_fraction=0.1` de l'entraînement, avec `n_iter_no_change` comme patience) ; `HistGradientBoostingClassifier` l'active d'office (`early_stopping="auto"`) au-delà de 10 000 exemples. LightGBM et XGBoost arrêtent l'ajout d'arbres quand la validation ne progresse plus (`lightgbm.early_stopping(stopping_rounds)`, attribut `best_iteration`). *Sources :* [Keras, `EarlyStopping`](https://keras.io/api/callbacks/early_stopping/) ; [PyTorch Lightning, code source d'`EarlyStopping`](https://github.com/Lightning-AI/pytorch-lightning/blob/master/src/lightning/pytorch/callbacks/early_stopping.py) ; [scikit-learn 1.6, `HistGradientBoostingRegressor`](https://scikit-learn.org/1.6/modules/generated/sklearn.ensemble.HistGradientBoostingRegressor.html) et [`MLPClassifier`](https://scikit-learn.org/1.6/modules/generated/sklearn.neural_network.MLPClassifier.html) ; [LightGBM, `early_stopping`](https://lightgbm.readthedocs.io/en/latest/pythonapi/lightgbm.early_stopping.html).
>
> </details>

## 9.5 · La régularisation ⏩

Une loss d'entraînement ne distingue pas une régularité durable d'une coïncidence de l'échantillon : en la minimisant, l'optimiseur exploite les deux. Pour l'orienter, on lui impose une **préférence** choisie d'avance pour certaines solutions (un *a priori* au sens du ch. 4) : c'est la **régularisation** (*regularization*). On peut l'inscrire dans l'objectif lui-même, par une pénalité, ou dans la façon d'entraîner (l'early stopping, le dropout, l'augmentation de données). La pénalité la plus répandue préfère les **petits poids** : on ajoute à la loss un terme qui grandit avec leur taille, $\text{loss régularisée} = \text{loss sur les données} + \lambda \times \text{pénalité}(\mathbf{w})$.

Pourquoi de petits poids ? Une règle où une seule feature écrase toutes les autres se laisse piéger par cette feature (la moustache de Walter) ; de petits poids forcent le modèle à tenir compte de plusieurs indices à la fois. Pour un polynôme, de petits coefficients donnent une courbe moins tourmentée : la régularisation est un **bouton de capacité** continu, là où le degré est un bouton à crans.

La **force** $\lambda$ de la régularisation est un **hyperparamètre** : on ne l'apprend pas avec les poids (la loss d'entraînement serait toujours la plus basse pour $\lambda = 0$), on la choisit par validation croisée (ch. 8), le plus souvent sur une grille logarithmique (0,001 ; 0,01 ; 0,1 ; 1 ; 10…). Plus $\lambda$ est grand, plus la taille des poids, mesurée par la pénalité, baisse ; l'erreur d'entraînement monte, la courbe se lisse.

### La pénalité L2 : Ridge

La **régression Ridge** (A. Hoerl et R. Kennard, 1970) ajoute aux moindres carrés la somme des carrés des poids : on minimise $\lVert \mathbf{y} - \mathbf{X}\mathbf{w} - b \cdot \mathbf{1} \rVert^2 + \alpha \lVert \mathbf{w} \rVert^2$ (convention de scikit-learn et de `mylearn` : une **somme** de carrés, sans division par $n$ ; `alpha` est le $\lambda$). L'ordonnée à l'origine n'est **pas** pénalisée : la pénaliser ferait dépendre le modèle de l'origine choisie pour la cible (décaler tous les prix de 1 000 € ne décalerait plus les prédictions de 1 000 €).

> ✋ **Arrête-toi — un poids qui rétrécit** — Une seule feature, sans ordonnée à l'origine, avec $\sum_i x_i y_i = 6$ et $\sum_i x_i^2 = 4$ : les moindres carrés donnent $6/4 = 1{,}5$. La pénalité de Ridge s'ajoute au dénominateur, à côté de $\sum_i x_i^2$. Que vaut le poids pour $\lambda = 2$ ? Pour quelle valeur de $\lambda$ serait-il nul ?
> Écris ta réponse avant de lire la suite.
>
> <details><summary>Réponse</summary>
>
> $6/(4 + 2) = 1$. Jamais nul : le poids rétrécit quand $\lambda$ grandit, mais ne s'annule pour aucune valeur finie tant que $\sum_i x_i y_i \neq 0$.
>
> </details>

En dimension 1, sans ordonnée à l'origine, la solution est donc $w^\ast = \frac{\sum_i x_i y_i}{\sum_i x_i^2 + \lambda}$ (∂ 9.3). Avec plusieurs features, on centre les données et l'on résout un système linéaire avec `np.linalg.solve` : c'est ta classe `Ridge` (9.17) ; l'équation est dans l'annexe « 📚 Pour aller plus loin ». Une précaution capitale : la pénalité traite toutes les features de la même façon, donc elles doivent être sur la **même échelle** (standardise-les avec la moyenne et l'écart-type de l'entraînement seul, sinon c'est une fuite, ch. 8).

### La pénalité L1 : Lasso et les zéros exacts

Le **Lasso** (R. Tibshirani, 1996) pénalise la somme des **valeurs absolues** des poids. La différence paraît mince ; elle change tout : beaucoup de poids deviennent **exactement nuls**, et le modèle est **parcimonieux** (*sparse*). Le Lasso fait donc en même temps une régression et une **sélection de features**. scikit-learn et `mylearn` minimisent $\frac{1}{2n}\lVert \mathbf{y} - \mathbf{X}\mathbf{w} - b \cdot \mathbf{1} \rVert^2 + \alpha \cdot \lVert \mathbf{w} \rVert_1$ : la somme des carrés est divisée par $2n$, contrairement à Ridge, si bien qu'un même `alpha` n'a pas du tout la même force dans `Ridge` et dans `Lasso`.

En dimension 1, minimiser $\frac{1}{2}(w - z)^2 + \gamma\thinspace|w|$, où $z$ est le poids qu'on aurait sans pénalité, donne le **seuillage doux** (*soft thresholding*) $S(z, \gamma) = \operatorname{signe}(z) \cdot \max(|z| - \gamma,\ 0)$ : si $|z| \leq \gamma$, le minimum est exactement en 0 ; sinon, $z$ se rapproche de 0 de $\gamma$. Avec plusieurs features (colonnes et cible centrées), un `alpha` assez grand annule **tous** les poids : c'est le cas dès que $\alpha \geq \alpha_{\max} = \max_j |\mathbf x_{c,j}^\top \mathbf y_c| / n$ (9.22).

> ✋ **Arrête-toi — seuiller de tête** — Que valent $S(1{,}8 ;\ 0{,}5)$ et $S(-0{,}3 ;\ 0{,}5)$ ? Lequel des deux poids le Lasso annule-t-il ?
> Écris ta réponse avant de lire la suite.
>
> <details><summary>Réponse</summary>
>
> 1,3 et 0. Le second : $|-0{,}3| \leq 0{,}5$, le poids tombe **exactement** à 0 ; le premier est seulement rapproché de 0 de 0,5.
>
> </details>

![Pénalités L1 et L2 : en dimension 1, L2 rétrécit le poids et L1 le seuille ; en dimension 2, la solution sous contrainte L1 tombe sur un coin du losange, où une coordonnée est nulle](figures/l1_l2.png)

*À regarder : en (a), la bande orange où L1 rend exactement 0 ; en (b), le point L1 posé sur un coin du losange, sur un axe.*

Le panneau (a) montre le poids pénalisé en fonction de $z$ : L2 le **rétrécit** dans une proportion fixe (ici de moitié), sans jamais l'annuler ; L1 le **seuille** : tout $z$ entre −1 et 1 donne exactement 0. Le panneau (b) donne l'image géométrique : minimiser la loss sous la contrainte « $\lVert \mathbf{w} \rVert^2 \leq 1$ » ou « $\lVert \mathbf{w} \rVert_1 \leq 1$ » revient à minimiser loss + pénalité pour un certain $\lambda$. La plus petite ellipse de la loss qui touche le disque L2 le touche en un point quelconque de son bord : les deux poids sont non nuls. Celle qui touche le losange L1 le touche souvent en un **coin**, sur un axe : un poids est exactement nul. Avec plusieurs features, le Lasso règle les poids un par un par **descente de coordonnées** (*coordinate descent*), chacun par un seuillage doux : c'est ta classe `Lasso` (9.23), dont l'énoncé donne le pseudo-code. Le mélange des deux pénalités s'appelle **Elastic Net**.

> 💼 **En entreprise** — Dans scikit-learn, le nom et le sens du bouton changent d'un modèle à l'autre : `alpha` pour `Ridge`, `Lasso`, `ElasticNet` et `MLPClassifier` (plus grand = plus de régularisation), mais `C` pour `LogisticRegression` et `SVC`, qui joue le rôle de $1/\lambda$ à un facteur près : plus grand = **moins** de régularisation. Lis toujours la documentation avant de balayer une grille, et balaie-la en échelle logarithmique.

### Pénalité sur les poids, dropout, batchnorm

Deux techniques propres aux réseaux de neurones s'ajoutent. Le **dropout** (N. Srivastava et coll., 2014) éteint au hasard, à chaque pas d'entraînement, une fraction des neurones ; le réseau ne peut plus compter sur un neurone en particulier et doit répartir l'information (ch. 20). La **batchnorm** (*batch normalization*, S. Ioffe et C. Szegedy, 2015) renormalise les sorties d'une couche sur chaque mini-batch (ch. 20).

> ⚠️ **Piège classique — la batchnorm n'a pas été conçue pour régulariser** — Elle a été proposée pour **accélérer et stabiliser l'entraînement** ; ses auteurs notent ensuite qu'elle agit aussi comme un régularisateur, au point de rendre parfois le dropout inutile. Ce sont deux effets différents : on ne remplace pas une pénalité sur les poids par une batchnorm sans le vérifier sur la validation. Et la pénalité L1 ne « répartit » pas l'importance entre les features, comme L2 : elle la **concentre** sur quelques-unes.

> 🕰️ **Mise à jour (2026) — la régularisation des réseaux** — **En 2018 :** pénalité sur la taille des poids, dropout et batchnorm. · **Aujourd'hui :** avec Adam (ch. 19), ajouter $\lambda \lVert \mathbf{w} \rVert^2$ à la loss n'équivaut plus à rétrécir les poids à chaque pas ; on **découple** ce rétrécissement, le **weight decay** (*décroissance des poids*) : d'où **AdamW**, l'optimiseur par défaut de la plupart des grands modèles. S'y ajoutent l'augmentation de données, le **label smoothing** et, dans les Transformers, la layer norm. · **Faut-il quand même l'apprendre ?** Oui : la pénalité L2 est la base de tout cela ; les détails viennent aux ch. 19 et 20. · *Sources :* repliées ci-dessous.
>
> <details><summary>Les détails, et les sources</summary>
>
> AdamW (I. Loshchilov et F. Hutter, ICLR 2019) : `torch.optim.AdamW`, `weight_decay=0.01` par défaut dans PyTorch 2.11, alors qu'`Adam` a `weight_decay=0` ; `Adam(..., decoupled_weight_decay=True)` équivaut à AdamW. Des concurrents apparaissent, comme **Muon** (`torch.optim.Muon` dans PyTorch 2.11), dont une variante, MuonClip, a servi à entraîner Kimi K2 (2025). Label smoothing : viser un peu moins que 1 pour la bonne classe, environ 0,9 avec `nn.CrossEntropyLoss(label_smoothing=0.1)`. La layer norm normalise chaque exemple séparément, plutôt que le mini-batch. L'explication de la batchnorm par le « décalage interne des covariables » a été contestée : S. Santurkar et coll. (2018) attribuent le gain surtout à une loss plus lisse. *Sources :* [I. Loshchilov et F. Hutter, « Decoupled Weight Decay Regularization », ICLR 2019](https://arxiv.org/abs/1711.05101) ; [S. Ioffe et C. Szegedy, « Batch Normalization », 2015](https://arxiv.org/abs/1502.03167) ; [S. Santurkar et coll., « How Does Batch Normalization Help Optimization? », NeurIPS 2018](https://proceedings.neurips.cc/paper/2018/hash/905056c1ac1dad141560467e0a99e1cf-Abstract.html) ; [Kimi Team, « Kimi K2: Open Agentic Intelligence », 2025](https://arxiv.org/abs/2507.20534) ; signatures de `torch.optim.AdamW`, `torch.optim.Adam`, `torch.optim.Muon` et `torch.nn.CrossEntropyLoss` relues dans PyTorch 2.11.
>
> </details>

## 9.6 · Biais et variance ⏩

Avoir du **biais**, c'est se tromper de la même façon quel que soit l'échantillon ; avoir de la **variance**, c'est se laisser influencer par des détails qui changent d'un échantillon à l'autre. Pour les rendre précis, il faut un cadre : une **courbe idéale** $f$, du **bruit**, et beaucoup de datasets tirés de la même source. Regarde d'abord l'expérience, la formule viendra ensuite.

![Deux panneaux, une forte et une minuscule pénalité sur des polynômes de degré 9 : à chaque image un nouveau jeu de 20 points bruités d'un sinus apparaît en gris et sa courbe ajustée rejoint le faisceau orange ; à la fin, le modèle moyen en bleu face à la courbe idéale en pointillés, avec le biais² et la variance sous chaque panneau](figures/anim_beaucoup_datasets.gif)

*Regarde les deux faisceaux : à gauche, serré mais loin de la courbe idéale (du biais) ; à droite, large mais centré sur elle (de la variance). — [version fixe](figures/anim_beaucoup_datasets.png) · [pas à pas](figures/anim_beaucoup_datasets_pas.png) · à ton rythme dans le notebook (cellule 🎞️)*

> 🧮 **Rappel maths — biais, variance et la décomposition de l'erreur**
>
> **L'idée.** Le biais compare le modèle **moyen** à la **courbe idéale** ; la variance compare les modèles **entre eux**. Ce sont des propriétés d'une **famille** de modèles, pas d'une courbe isolée.
>
> **La formule.** Chaque jeu d'entraînement $D$, tiré avec $y = f(x) + \varepsilon$ (bruit de moyenne 0 et de variance $\sigma^2$), donne un modèle $\hat f_D$ ; leur moyenne $\bar{f}(x) = \mathbb E_D[\hat f_D(x)]$ est le **modèle moyen**. En un point $x$, $\text{biais}^2(x) = (\bar{f}(x) - f(x))^2$ et $\text{variance}(x) = \mathbb E_D[(\hat f_D(x) - \bar{f}(x))^2]$, et l'erreur quadratique attendue sur une nouvelle mesure se décompose **exactement** :
> $$\mathbb E_{D,\thinspace\varepsilon}\Big[\big(y - \hat f_D(x)\big)^2\Big] = \underbrace{\big(\bar{f}(x) - f(x)\big)^2}_ {\text{biais}^2} + \underbrace{\mathbb E_D\Big[\big(\hat f_D(x) - \bar{f}(x)\big)^2\Big]}_ {\text{variance}} + \underbrace{\sigma^2}_ {\text{bruit}} .$$
>
> **Sur un exemple.** C'est l'objet du ✋ qui suit. Pour le voir, écris $y - \hat f_D = \varepsilon + (f - \bar{f}) + (\bar{f} - \hat f_D)$ et développe le carré : les doubles produits ont une espérance nulle. Ce biais n'a rien à voir avec le biais d'un neurone (ch. 10) ni avec le « biais » d'une pièce (ch. 4) : trois sens pour un même mot. Au ch. 2, la variance divisée par $n$ avait un biais négatif, que la division par $n - 1$ annule : c'est le même mot, pour un estimateur.

> ✋ **Arrête-toi — trois modèles en un point** — Trois modèles, entraînés sur trois jeux, prédisent 1, 2 et 4 en un point où la courbe idéale vaut 2. Calcule le biais², la variance, et l'erreur quadratique moyenne des trois modèles face à la courbe idéale.
> Écris ta réponse avant de lire la suite.
>
> <details><summary>Réponse</summary>
>
> Modèle moyen $7/3$ : biais² $= 1/9 \approx 0{,}11$ ; variance $= \frac{(4/3)^2 + (1/3)^2 + (5/3)^2}{3} = 14/9 \approx 1{,}56$. Erreur moyenne $\frac{1 + 0 + 4}{3} = 15/9$ : exactement $1/9 + 14/9$.
>
> </details>

Trois conséquences. (1) Le bruit $\sigma^2$ est un **plancher** : même le modèle parfait ($\hat{f} = f$) ne descend pas dessous. (2) Face à $f$, le modèle moyen n'a plus que le biais² : moyenner beaucoup de modèles entraînés sur des jeux indépendants supprime leur variance ; le *bagging* (ch. 14) imite cette moyenne avec des rééchantillons d'un seul jeu, et réduit la variance sans l'annuler. (3) Quand on connaît $f$, on peut mesurer chaque terme par simulation, en moyennant sur les points d'évaluation : c'est ta `bias_variance_decomposition` (9.24).

### 9.6.1 · La courbe idéale et le bruit ⏩

Dans le notebook, le cadre est un an de mesures quotidiennes du vent au sommet d'une montagne : une courbe idéale, cachée sous un bruit dont on connaît la loi mais pas les valeurs. Pour parler de biais et de variance, il faut plusieurs datasets : on en fabrique 50 en tirant chaque fois 30 jours **sans remise** parmi les 365 mesures (9.24). Ce n'est pas un bootstrap (qui tire $n$ points avec remise, ch. 2), et ce n'est pas non plus le cadre idéal de l'encadré, où chaque jeu aurait son propre bruit : les sous-échantillons puisent dans la même série. Avec 30 jours sur 365, deux sous-échantillons ont peu de points communs, et l'approximation suffit.

### 9.6.2 et 9.6.3 · Familles rigides, familles souples

L'animation fait varier une seule chose, la pénalité, sur le même modèle : la régularisation de la section 9.5 règle donc directement l'équilibre entre biais et variance. La figure ci-dessous reprend ses deux familles, chiffrées sur 200 jeux, et ajoute toute une gamme de pénalités.

![Deux familles de polynômes de degré 9 sur un sinus (25 courbes dessinées sur 200), avec une forte et une minuscule pénalité, et le biais², la variance et l'erreur totale en fonction de la pénalité](figures/biais_variance.png)

*À regarder : en (c), le biais² qui monte avec la pénalité, la variance qui descend, et leur somme plus le bruit qui dessine un U.*

En (a), la pénalité forte donne des courbes peu dispersées (variance 0,04) qui ratent toutes la forme du sinus de la même façon (biais² 0,19). En (b), la pénalité minuscule donne des courbes qui suivent le sinus en moyenne (biais² 0,0005) mais qui s'éparpillent, surtout aux bords (variance 0,53). Le panneau (c) mesure les deux termes pour toute une gamme de pénalités : leur somme, plus le bruit, dessine le **U** classique, dont le creux est le meilleur réglage.

> ⚠️ **Piège classique — juger le biais aux points traversés** — Une famille dont les courbes passent par très peu de points n'a pas forcément un biais élevé, et une courbe qui passe par tous ses points n'a pas un biais faible : c'est confondre le biais et l'erreur d'entraînement. Le biais se mesure contre la **courbe idéale**, sans bruit, et **en moyenne** sur les datasets ; une courbe qui passe exactement par des points bruités épouse leur bruit, ce qui relève de la variance. Les courbes de (b) ont un biais faible parce que **leur moyenne** suit le sinus.

### 9.6.4 · Le compromis biais-variance, et ses limites

Le long d'un bouton de capacité (le degré, $\lambda$, la durée d'entraînement), le biais baisse et la variance monte quand la capacité augmente : c'est le **compromis biais-variance** (*bias-variance trade-off*), et l'on cherche le creux du U, comme dans le panneau (c).

> ⚠️ **Piège classique — « biais et variance sont inversement liés »** — Ce n'est vrai, en général, que le long d'**un** bouton de capacité, à données fixées. Plusieurs leviers font baisser la variance **sans** faire monter le biais : plus de données (panneau (b) de la courbe d'apprentissage), la moyenne de plusieurs modèles (le bagging, ch. 14) ; un meilleur choix de features peut baisser les deux à la fois. Et un jeu non représentatif crée une erreur systématique qu'aucune réduction de variance ne corrige : un modèle très stable entraîné sur de mauvaises données se trompe de façon très stable.

> 🕰️ **Mise à jour (2026) — la double descente** — **En 2018 :** le compromis paraissait inévitable : un modèle qui colle trop aux données généralise mal. · **Aujourd'hui :** les grands réseaux interpolent leurs données et généralisent. M. Belkin et coll. (*PNAS*, 2019) ont nommé **double descente** (*double descent*) la courbe qui réconcilie les deux : l'erreur de test suit le U, culmine au **seuil d'interpolation** (assez de paramètres pour passer par tous les points), puis **redescend**, avec la solution de plus petite norme. · **Faut-il quand même l'apprendre ?** Oui : le compromis reste le bon cadre pour les modèles de taille raisonnable ; tu reproduis la double descente en 9.30. · *Sources :* repliées ci-dessous.
>
> <details><summary>Les nuances, et les sources</summary>
>
> Belkin et coll. l'observent avec des features aléatoires, des réseaux à une couche cachée, des forêts aléatoires et du boosting. P. Nakkiran et coll. (*Deep Double Descent*, ICLR 2020) la retrouvent dans des réseaux profonds, en fonction de la taille du modèle, mais aussi du **nombre d'epochs** et du nombre d'exemples : dans certains régimes, plus de données fait temporairement **monter** l'erreur de test. Pour les méthodes classiques (régression linéaire, arbres, boosting), A. Curth, A. Jeffares et M. van der Schaar (NeurIPS 2023) montrent que la seconde descente vient d'un changement de « bouton » de complexité en cours de route ; mesurée avec un nombre **effectif** de paramètres, la courbe redevient un U. La double descente dit seulement que « zéro erreur d'entraînement » ne condamne pas un très grand modèle. Tu lis l'article en 📄 9.11. *Sources :* [M. Belkin et coll., « Reconciling modern machine-learning practice and the classical bias–variance trade-off », *PNAS* 116 (32), 2019](https://www.pnas.org/doi/10.1073/pnas.1903070116) ; [P. Nakkiran et coll., « Deep Double Descent: Where Bigger Models and More Data Hurt », ICLR 2020 (arXiv 1912.02292)](https://arxiv.org/abs/1912.02292) ; [A. Curth, A. Jeffares et M. van der Schaar, « A U-turn on Double Descent », NeurIPS 2023](https://neurips.cc/virtual/2023/poster/71830).
>
> </details>

![Schéma de la double descente : l'erreur de test en U, un pic au seuil d'interpolation, puis une seconde descente](figures/double_descente.png)

*À regarder : le pic au seuil d'interpolation, là où l'erreur d'entraînement touche zéro ; c'est un schéma, pas une mesure (la mesure, c'est 9.30).*

Quand le modèle a plus de paramètres que d'exemples, une infinité de poids passent exactement par les points d'entraînement ; parmi eux, `np.linalg.pinv(X) @ y` rend celui de **plus petite norme**. Tu t'en sers comme d'une boîte noire en 🔬 9.30 ; le notebook ajoute un curseur $p/n$ sur la même expérience.

## 9.7 · Ajuster une droite avec la règle de Bayes

Section **facultative** (exercices 9.7, 9.26, 9.27 et Q11, tous facultatifs) : le biais et la variance reposent sur une expérience de pensée, réentraîner le même modèle sur beaucoup de datasets ; le point de vue **bayésien** se contente du jeu qu'on a, et tient une distribution de probabilité sur les modèles candidats, mise à jour par la règle de Bayes du ch. 4. Rien n'en dépend avant le ch. 25.

<details>
<summary>📚 Pour aller plus loin — une droite par la règle de Bayes (≈ 8 min)</summary>

Pour pouvoir tout dessiner, on se limite aux **droites** $y = \text{pente} \times x + \text{ordonnée}$, avec une pente et une ordonnée à l'origine dans $[-2, 2]$, rangées dans un **diagramme pente-ordonnée** : chaque point du carré est une droite (d'après une figure de C. Bishop, *Pattern Recognition and Machine Learning*, 2006, §3.3).

**Une droite proche d'un point.** Un point mesuré $(x_0, y_0)$ ne désigne pas une droite, mais il rend plausibles celles qui passent près de lui. Avec un bruit gaussien d'écart-type $\sigma$, la **vraisemblance** d'une droite est $\exp\big(-(y_0 - \text{pente}\cdot x_0 - \text{ordonnée})^2 / (2\sigma^2)\big)$, à une constante près. Elle vaut 1 sur toutes les droites qui passent par le point : dans le diagramme, une **bande** de pente $-x_0$ (panneau (b) ci-dessous). Ce n'est pas une probabilité des droites (elle vaut 1 tout le long d'une droite infinie du diagramme) : elle ne le devient qu'après multiplication par un prior et normalisation.

![Le point (−0,6 ; 0,5) et cinq droites ; la vraisemblance de chaque droite dans le plan pente-ordonnée, où les cinq droites sont des points ; le posterior après 8 points, avec une croix sur la droite qui les a produits](figures/droite_bayes.png)

*À regarder : en (b), les trois droites qui passent par le point sont alignées au milieu de la bande blanche ; en (c), la tache du posterior, petite, près de la croix.*

**Les mises à jour.** Un **prior** gaussien centré sur la droite horizontale $y = 0$, multiplié par la vraisemblance d'un premier point, donne un **posterior**, qui devient le prior du point suivant : à chaque point, la tache se resserre. Le panneau (c) montre le posterior après 8 points simulés autour de la droite de pente 0,7 et d'ordonnée −0,4 (la croix) : une petite tache centrée près de (0,86 ; −0,39). Avec 8 points bruités, la pente reste surestimée, d'environ 1,65 écart-type du posterior : le posterior résume ce que disent ces 8 points-là, pas la vérité.

> 🧮 **Rappel maths — le posterior d'une droite** — Sur une grille de pentes $a$ et d'ordonnées $b$, avec un prior gaussien d'écart-type $\tau$ centré en (0 ; 0) et un bruit gaussien d'écart-type $\sigma$ :
> $$\log p(a, b \mid \text{données}) = -\frac{a^2 + b^2}{2\tau^2} - \sum_{i=1}^{n} \frac{(y_i - a \cdot x_i - b)^2}{2\sigma^2} + \text{constante}.$$
> On calcule cette somme en **log** (le produit des vraisemblances tomberait à 0 par underflow, ch. 4), on retranche le maximum, on passe à l'exponentielle et l'on divise par la somme de la grille : c'est ta `bayes_line_posterior` (9.26). Traiter les points un par un ou tous d'un coup donne le même résultat. La droite la plus probable (le MAP, ch. 4) minimise $\sum_i (y_i - a x_i - b)^2 + \frac{\sigma^2}{\tau^2}(a^2 + b^2)$ : une **régression Ridge** avec $\lambda = \sigma^2/\tau^2$, l'ordonnée à l'origine étant pénalisée elle aussi. *Mini-exemple.* Avec $\sigma = 0{,}25$ et $\tau = 1$, le prior équivaut à $\lambda = 0{,}0625$ : un prior étroit, ou un bruit fort, donne une régularisation forte.

Appliquer le biais et la variance aux droites tirées du posterior aurait-il un sens pour un bayésien ? Que mesure leur dispersion, et que devient-elle quand les points s'accumulent ? C'est la question 🧠 Q11.

> 🕰️ **Mise à jour (2026) — l'ajustement bayésien aujourd'hui** — **En 2018 :** une grille de pentes et d'ordonnées. · **Aujourd'hui :** pour un modèle linéaire à prior gaussien, la forme fermée suffit ; scikit-learn propose `BayesianRidge` (qui estime aussi le bruit et le prior, et dont `predict(X, return_std=True)` rend l'écart-type de chaque prédiction) ; pour des modèles plus riches, la programmation probabiliste (PyMC, NumPyro) échantillonne le posterior (NUTS) ou l'approxime (inférence variationnelle). La grille ne passe pas à l'échelle : 10 paramètres à 100 valeurs font $10^{20}$ cases. · **Faut-il quand même l'apprendre ?** Oui : la grille rend visible ce que les autres méthodes calculent sans le montrer. · *Sources :* [scikit-learn 1.6, `BayesianRidge`](https://scikit-learn.org/1.6/modules/generated/sklearn.linear_model.BayesianRidge.html) ; [PyMC](https://www.pymc.io/welcome.html).

</details>

## Les pièges classiques ⚠️ (récapitulatif)

| Piège | Exemple | Ce qu'il faut faire |
|---|---|---|
| juger un modèle sur son erreur d'entraînement | « 0,1 % d'erreur, il a tout compris » | comparer avec la validation, et le niveau avec une référence |
| conclure à l'absence d'underfitting sur le seul écart | « train et validation sont proches, tout va bien » | regarder aussi le **niveau** des deux erreurs |
| demander plus de données contre l'underfitting | « avec dix fois plus d'exemples, ça ira » | plus de capacité, de meilleures features, moins de régularisation |
| s'arrêter à la première remontée de la validation | « elle remonte, c'est l'overfitting » | une patience, et les poids de la dernière amélioration |
| garder les poids de la dernière epoch | « l'entraînement s'est arrêté au bon moment » | recharger les poids de la dernière amélioration (`restore_best_weights=True` dans Keras) |
| choisir $\lambda$ ou le nombre d'epochs sur le test | « c'est un réglage, pas un apprentissage » | validation ou validation croisée ; le test une seule fois |
| pénaliser des features d'échelles différentes | « la pénalité est la même pour tous » | standardiser, avec la moyenne et l'écart-type de l'entraînement |
| pénaliser l'ordonnée à l'origine | « c'est un poids comme un autre » | centrer les données, ne pénaliser que $\mathbf{w}$ |
| comparer `alpha` entre `Ridge` et `Lasso` | « même alpha, même force » | Ridge : somme des carrés ; Lasso : divisée par $2n$ ; `C` est l'inverse d'une force |
| calculer $(\mathbf{X}^\top\mathbf{X})^{-1}$ | « c'est la formule du cours » | `np.linalg.lstsq`, ou `np.linalg.solve` pour Ridge |
| juger le biais d'une seule courbe | « elle passe par peu de points, elle est biaisée » | le biais est celui d'une famille, contre la courbe idéale |
| croire le compromis biais-variance inévitable | « on ne peut pas baisser les deux » | plus de données, moyennes de modèles, meilleures features ; double descente |
| supprimer les points qui gênent | « ce sont des aberrations » | vérifier leur origine, documenter, préférer une loss robuste |

## Liens avec les autres chapitres 🔗

- **0B** : dérivées partielles et minimum (les moindres carrés, ∂ 9.2) ; valeur absolue et étude par cas (le seuillage doux).
- **Ch. 2** : variance, ddof et biais de la division par $n$ ; z-score, pour standardiser avant de pénaliser ; bootstrap.
- **Ch. 5** : la descente de gradient, que l'early stopping interrompt (9.20) ; la descente de coordonnées en est une cousine.
- **Ch. 8** : validation, validation croisée et `cross_val_score` pour choisir le degré et $\lambda$ ; le $R^2$ et ta classe `PolyFit`, que `polynomial_features` et `LinearRegression` généralisent ; standardiser sans fuite.
- **Ch. 10 et 16 à 20** : le biais d'un neurone (rien à voir avec le biais statistique) ; dropout, batchnorm, weight decay et la classe `EarlyStopping` de `mylearn.nn` (ch. 20) ; Adam et AdamW (ch. 19).
- **Ch. 12 à 15** : la standardisation dans un pipeline puis Ridge (ch. 12) ; la régression logistique réglée par `C` (ch. 13) ; le bagging qui réduit la variance (ch. 14) ; `GridSearchCV` pour choisir `alpha` (ch. 15).
- **MP2** : le protocole d'évaluation de la partie II, avec tes modèles de ce chapitre.

## Guide de lecture et de travail

**Lecture.** Les sections marquées ⏩ sont celles du **parcours rapide** (§9.2, §9.2.2, §9.3, §9.4, §9.5, §9.6 et §9.6.1) ; les autres parcours lisent toute la fiche. La section 9.7 et les encadrés « 📚 Pour aller plus loin » sont facultatifs. Refais chaque mini-exemple sur papier, et réponds à chaque ✋ avant de déplier sa réponse.

**Parcours rapide.** Les quiz Q1 à Q10 et les trois rappels, les exercices papier 9.1 et 9.5, l'oral 9.8 et la lecture de courbes 9.9, puis, dans le notebook, le tempo de la boutique (9.12), les mesures d'erreur (9.14), `polynomial_features` (9.15), `LinearRegression` (9.16) et `Ridge` (9.17), les courbes de validation (9.18), l'early stopping (9.20), les courbes d'apprentissage (9.21), Ridge contre Lasso sur California (9.22) et ton propre `Lasso` (9.23, que le MP2 utilise), sans oublier les cinq questions d'entretien. **Parcours maths** et **parcours code** : la liste exacte est dans `docs/PARCOURS.md`. Si tu sautes un exercice dont un autre a besoin, lis son corrigé.

## Pour aller plus loin

- G. James, D. Witten, T. Hastie, R. Tibshirani et J. Taylor, [*An Introduction to Statistical Learning with Applications in Python*](https://www.statlearning.com/), Springer, 2023, en accès libre : le compromis biais-variance (§2.2) et Ridge, Lasso et le choix de $\lambda$ par validation croisée (§6.2), avec des laboratoires en Python.
- C. Bishop, *Pattern Recognition and Machine Learning*, Springer, 2006 : §3.2 (la décomposition biais-variance, avec la figure des familles de courbes) et §3.3 (la régression linéaire bayésienne de la section 9.7).
- scikit-learn, guide de l'utilisateur : [« Linear Models »](https://scikit-learn.org/1.6/modules/linear_model.html) (moindres carrés, Ridge, Lasso, Elastic Net et `BayesianRidge`, avec leurs objectifs exacts) et [« Validation curves: plotting scores to evaluate models »](https://scikit-learn.org/1.6/modules/learning_curve.html).
- M. Belkin, D. Hsu, S. Ma et S. Mandal, [« Reconciling modern machine-learning practice and the classical bias–variance trade-off »](https://www.pnas.org/doi/10.1073/pnas.1903070116), *PNAS*, 2019 (📄 9.11).
- R. Tibshirani, « Regression Shrinkage and Selection via the Lasso », *Journal of the Royal Statistical Society B* 58 (1), 1996 : l'article qui a introduit le Lasso.

<details>
<summary>📚 Pour aller plus loin — moindres carrés, Ridge et Lasso en formules (≈ 12 min)</summary>

> 🧮 **Rappel maths — les équations normales** — Avec $p$ features, on range les données dans la matrice $\mathbf{X}$ et l'on minimise $\lVert \mathbf{y} - \mathbf{X}\mathbf{w} \rVert^2$ ; le minimum vérifie les **équations normales** $\mathbf{X}^\top\mathbf{X}\mathbf{w} = \mathbf{X}^\top\mathbf{y}$. Pour l'ordonnée à l'origine, on **centre** : on retire à chaque colonne de $\mathbf{X}$ sa moyenne et à $\mathbf{y}$ la sienne, on résout sur les données centrées, puis $b = \bar{y} - \bar{\mathbf{x}} \cdot \mathbf{w}$ (c'est ce que font scikit-learn et ta `LinearRegression`). En pratique, on ne calcule jamais $(\mathbf{X}^\top\mathbf{X})^{-1}$ : `np.linalg.lstsq(X, y)` résout le problème directement, de façon plus stable (former $\mathbf{X}^\top\mathbf{X}$ élève au carré le **conditionnement** du problème, sa sensibilité aux arrondis). Quand des colonnes sont redondantes (deux features identiques, ou plus de features que d'exemples), il existe une infinité de solutions : `lstsq` rend celle dont les poids ont la plus petite norme, là où `np.linalg.solve` sur les équations normales échoue (`LinAlgError`) ou rend sans prévenir une autre solution, de plus grande norme.

> 🧮 **Rappel maths — Ridge en forme fermée** — Sur les données centrées $\mathbf X_c$ et $\mathbf y_c$, le minimum de $\lVert \mathbf{y} - \mathbf{X}\mathbf{w} - b \cdot \mathbf{1} \rVert^2 + \alpha \lVert \mathbf{w} \rVert^2$ vérifie
> $$\big(\mathbf X_c^\top \mathbf X_c + \alpha \cdot \mathbf{I}\big)\mathbf{w} = \mathbf X_c^\top \mathbf y_c, \qquad b = \bar{y} - \bar{\mathbf{x}} \cdot \mathbf{w},$$
> où $\mathbf{I}$ est la matrice identité. Ajouter $\alpha$ sur la diagonale rend le système toujours résoluble dès que $\alpha > 0$, même avec des features redondantes ou plus de features que d'exemples ; on le résout avec `np.linalg.solve`, sans jamais calculer l'inverse. Sans centrage, pénaliser l'ordonnée à l'origine changerait aussi les poids quand on décale la cible ; des prédictions en degrés Fahrenheit ne seraient plus la simple conversion de celles en degrés Celsius.

> 🧮 **Rappel maths — Lasso : seuillage doux et descente de coordonnées** — La valeur absolue n'est pas dérivable en 0, d'où l'étude par cas du seuillage doux (∂ 9.6, facultatif). Avec plusieurs features, il n'y a pas de formule close ; la **descente de coordonnées** règle les poids un par un, les autres étant fixés, et recommence jusqu'à ce que plus rien ne bouge :
> ```text
> centrer X et y ; w ← 0 ; résidu r ← y                  # r = y − X w, tenu à jour
> répéter (au plus max_iter passes) :
>     pour chaque feature j :
>         ρ_j ← x_jᵀ (r + x_j w_j) / n                   # x_j face au résidu calculé sans la feature j
>         z_j ← x_jᵀ x_j / n
>         nouveau ← S(ρ_j, α) / z_j                       # 0 si la colonne j est nulle
>         r ← r − x_j (nouveau − w_j) ; w_j ← nouveau
>     s'arrêter si le plus grand changement d'un poids pendant la passe est < tol
> b ← moyenne(y) − moyenne(X) · w
> ```
> Si $\alpha \geq \max_j |\mathbf x_{c,j}^\top \mathbf y_c| / n$, tous les poids restent nuls dès la première passe. scikit-learn utilise le même algorithme (J. Friedman, T. Hastie et R. Tibshirani, 2010), avec un critère d'arrêt plus fin (l'écart de dualité).

> 🧮 **Rappel maths — la solution de norme minimale** — Quand $p > n$, les équations $\mathbf{X}\mathbf{w} = \mathbf{y}$ ont une infinité de solutions (dès que les lignes de $\mathbf{X}$ sont indépendantes) : toutes passent exactement par les points d'entraînement. Une seule a la plus petite norme $\lVert \mathbf{w} \rVert$ ; on l'obtient avec la **pseudo-inverse**, `np.linalg.pinv(X) @ y` (ou `np.linalg.lstsq(X, y)`, qui donne la même), construite par la décomposition en valeurs singulières. C'est aussi la limite de Ridge quand $\alpha \to 0$ : la préférence pour la simplicité qui reste quand la pénalité disparaît (📄 9.11 : quel rôle lui donnent Belkin et coll. ?).

</details>

<details>
<summary>📖 Si tu lis Glassner — chapitre 9 (vol. 1, p. 338-373)</summary>

**Correspondance.** Les sections 9.1 à 9.7 de la fiche portent les numéros du livre. Le chapitre (36 pages, vingt figures, aucune formule) raconte : le mariage et la moustache de Walter (§9.2.1, p. 340-341) ; des courbes d'erreur idéalisées (figure 9.1, p. 343) ; une boutique dont la propriétaire règle le tempo de la musique au fil de la journée (§9.3, p. 344-347, figures 9.2 à 9.5 : le fil rouge du notebook, 9.12 et 9.13) ; un rond isolé chez les carrés (figure 9.6, p. 347) ; l'early stopping, qu'il appelle aussi *sensible stopping* (§9.4) ; l'invité à la moustache pour justifier les petits poids (§9.5, p. 350-351) ; le vent au sommet d'une montagne, 50 sous-échantillons de 30 points et des familles de courbes Ridge avec $\lambda = 1$ puis $\lambda = 10^{-5}$ (§9.6.1 à §9.6.3, figures 9.8 à 9.15 : le fil rouge des parties B et C du notebook) ; une droite par la règle de Bayes sur une grille pente-ordonnée, d'après Bishop (§9.7, figures 9.16 à 9.20). Il reprend les définitions du biais et de la variance de P. Domingos (*The Master Algorithm*, 2015). Les mesures d'erreur, les moindres carrés, les formules de Ridge et du Lasso, la décomposition biais² + variance + bruit, les courbes d'apprentissage et la double descente n'existent que dans la fiche.

**Le livre, corrigé.** Les neuf encadrés de la fiche d'origine, résumés ; le texte complet est dans `annexes/errata_livre.md#ch9`.

> ⚠️ **Le livre, corrigé — « plus de données soigne l'underfitting »** — §9.2.2 : c'est surtout un remède à l'overfitting ; contre l'underfitting, il faut plus de capacité (⚠️ de la section 9.2.2).

> ⚠️ **Le livre, corrigé — validation et généralisation** — début du §9.3 : le livre identifie le score de validation et l'erreur de généralisation, puis précise, après sa figure 9.1, qu'on ne fait que l'estimer. L'estimation est bruitée, et optimiste dès qu'on s'en sert pour choisir (section 9.2).

> ⚠️ **Le livre, corrigé — deux confusions du §9.5** — (1) Il écrit que chaque paramètre du classifieur a un poids associé : en machine learning, les poids **sont** les paramètres, et ce sont les **features** qui reçoivent chacune un poids. (2) Il présente la régularisation comme le moyen d'empêcher qu'un poids domine les autres : c'est l'esprit de L2 ; L1 fait l'inverse et concentre le modèle sur quelques features (⚠️ de la section 9.5).

> ⚠️ **Le livre, corrigé — la batchnorm** — §9.5 : il range le dropout et la batchnorm parmi les techniques conçues pour empêcher un élément du réseau de dominer les autres ; la batchnorm a été conçue pour accélérer et stabiliser l'entraînement (⚠️ de la section 9.5).

> ⚠️ **Le livre, corrigé — le biais au ch. 2** — §9.1 et §9.6 : il affirme avoir présenté le biais et la variance au ch. 2, dont il dit qu'ils varient en sens inverse ; son ch. 2 définit la variance de données, jamais le biais. Le ch. 2 du workbook a rencontré le biais une fois, à propos de la division par $n - 1$ (encadré 🧮 de la section 9.6).

> ⚠️ **Le livre, corrigé — le biais et les points traversés** — §9.6.2 et §9.6.4 : il juge le biais d'une famille au nombre de points de données que ses courbes traversent ; c'est confondre biais et erreur d'entraînement (⚠️ de la section 9.6.2).

> ⚠️ **Le livre, corrigé — « inversement liés »** — §9.6.4 : il affirme que le biais et la variance varient en sens inverse et qu'on ne peut pas les avoir faibles tous les deux ; vrai seulement le long d'un bouton de capacité (⚠️ de la section 9.6.4).

> ⚠️ **Le livre, corrigé — un jeu « parfaitement représentatif »** — §9.6.4 : il suggère qu'avec un jeu parfaitement représentatif on pourrait ignorer la variance. Elle vient du hasard de l'échantillon (bruit des labels, taille finie), pas de son manque de représentativité ; un jeu non représentatif crée au contraire une erreur systématique (⚠️ de la section 9.6.4).

> ⚠️ **Le livre, corrigé — la figure 9.18** — §9.7 : sa légende dit y marquer « la probabilité de chaque droite » ; ce qu'elle dessine est la vraisemblance $p(\text{point} \mid \text{droite})$, ramenée à 1 à son maximum, qui ne devient une probabilité des droites qu'après un prior et une normalisation (section 9.7).

**Ce que le livre fait autrement.** Il ne donne aucune formule et ne dit pas comment il ajuste ses courbes (il nomme seulement la régression Ridge, avec $\lambda = 10^{-7}$, figure 9.10) ; il renvoie aux ch. 23 et 24 (Keras) pour l'early stopping (🕰️ de la section 9.4) ; il présente le compromis biais-variance comme inévitable (🕰️ double descente) ; il conclut le §9.7 en disant qu'appliquer biais et variance aux droites du posterior n'aurait pas de sens pour un bayésien (quiz Q11).

**Coquilles et renvois.** Voir `annexes/errata_livre.md#ch9`.

</details>
