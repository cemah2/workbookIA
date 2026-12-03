# 7 · Classification — fiche de cours

> Ce que tu sauras faire à la fin : lire des régions et des frontières de décision, régler un seuil d'après le coût des erreurs, traiter plusieurs classes avec des classifieurs binaires (un-contre-tous, un-contre-un), regrouper des données **sans** labels avec k-means (que tu écris toi-même, de l'algorithme de Lloyd à la silhouette), reconnaître quand préférer DBSCAN ou HDBSCAN, et expliquer pourquoi ajouter des features peut dégrader un modèle. Les quatre algorithmes du chapitre sont courts : le centroïde le plus proche, Lloyd, k-means++ et la silhouette ; les grands classifieurs arrivent au ch. 13.

| | |
|---|---|
| **Livre** | vol. 1, ch. 7 « Classification », p. 266-308 (§7.1 à §7.6.1) ; annexe repliée en fin de fiche |
| **Temps total estimé** | ≈ 17 h : la fiche ≈ 1 h 10 (ses ✋ et ses mini-exemples compris), exercices ≈ 15 h, 19 flashcards ≈ 0,6 h ; lecture d'origine facultative (annexe en fin de fiche) |
| **Prérequis** | 0A (classes Python : `__init__`, attributs, méthodes ; broadcasting et réductions par axe ; `rng.choice`) · 0B (norme, produit scalaire, distance euclidienne, coefficient binomial) · ch. 1 (apprentissage supervisé et non supervisé, hyperparamètre) · ch. 2 (moyenne, écart-type, z-score, loi normale) · ch. 3 (matrice de confusion, precision, recall, seuil) · ch. 4 (règle de Bayes) · ch. 6 (entropie) |
| **Fichiers du chapitre** | `02_exercices.md` (quiz, rappels, papier, réflexion, entretien) · `03_notebook.ipynb` · `04_indices.md` · `05_solutions.md` et `05_solutions.ipynb` · `06_mes_reponses.md` · `flashcards.csv` |
| **mylearn** | `cluster.py` : distances au carré vectorisées, classifieur du centroïde le plus proche, k-means++, classe `KMeans`, silhouette (7.13, 7.14, 7.25, 7.26, 7.28) · `multiclass.py` : `OneVsRestClassifier` et `OneVsOneClassifier` autour de n'importe quel classifieur binaire (7.22, 7.23), réutilisés aux ch. 10 et 13. Ce sont les premières classes « à la scikit-learn » du workbook : `fit` renvoie `self`, les attributs appris finissent par `_` |

## Feuille de route

**Objectif en une phrase :** savoir découper un espace de features en régions (et choisir où passe la frontière quand les classes se mêlent), puis regrouper des données sans labels avec un k-means que tu as écrit, en sachant quand il ment. **Temps :** ≈ 17 h, soit 7 séances de 2 h 30 ; parcours rapide ≈ 11 h.

1. ☐ **Lis** §7.1 à §7.3 (classes, frontières, seuil) → **notebook 7.11** (15 min : ton premier ✅) → quiz Q1 à Q5, vérifiés tout de suite dans la partie 0 du notebook (chaque cellule se vérifie seule), rappel R2, cas ⚖️ 7.10.
2. ☐ **Lis** §7.4 (un-contre-tous, un-contre-un) → quiz Q6, Q7, papier ✏️ 7.1 et 7.2.
3. ☐ **Lis** §7.5 jusqu'à « Combien de clusters ? » → quiz Q8, rappels R1 et R3, papier 7.3, ∂ 7.7, documentation 🛠️ 7.9 → **notebook** partie A (7.12 à 7.16 ; le 🔮 7.12 **avant** « Quand k-means échoue ») ; lis cette section, puis 7.17 et 7.18 (Lloyd et DBSCAN à manipuler).
4. ☐ **Lis** §7.6 → quiz Q9, Q10, papier 7.4, oral 🗣️ 7.8 → le 🔮 7.19 **avant** la §7.6.1 → lis-la → quiz Q11, puis 7.20.
5. ☐ **Notebook** parties C et D (7.22 à 7.31), puis la **partie 0** (en fin de notebook) : reporte tes réponses papier, compare avec `05_solutions.md`.
6. ☐ **Entretien** E1 à E4 à voix haute, puis les **flashcards** (10 min par jour jusqu'au ch. 8).

Si tu bloques : règle des 15 minutes, puis `04_indices.md`, un niveau à la fois.

<details>
<summary>Quel exercice pour quelle section (tableau de correspondance)</summary>

| Section | Quiz 🧠 et rappels 🔁 | Papier ✏️ ∂ et réflexion | Notebook | Entretien 💼 |
|---|---|---|---|---|
| 7.1 Pourquoi ce chapitre | Q1, Q2 | | | |
| 7.2 et 7.2.1 Classer en 2D, frontières, seuil | Q2, Q3, Q4, R2 | 7.7, 7.10 | 7.11, 7.14, 7.15 | |
| 7.3 Plusieurs classes, plusieurs dimensions | Q2, Q5 | | 7.14, 7.24 | |
| 7.4 et 7.4.1 Un-contre-tous | Q6 | 7.1 | 7.16, 7.22, 7.24 | E1 |
| 7.4.2 Un-contre-un | Q7 | 7.1, 7.2 | 7.23, 7.24 | E1 |
| 7.5 Clustering : centroïdes, k-means, choix de k | Q8, R1, R3 | 7.3, 7.7, 7.9 | 7.12 à 7.14, 7.17, 7.18, 7.25 à 7.29, 7.31 | E2, E3 |
| 7.6 La malédiction de la dimension | Q9, Q10 | 7.4, 7.8 | 7.20, 7.30, 7.31 | E4 |
| 7.6.1 Bizarreries de la grande dimension | Q11 | 7.5, 7.6 (facultatifs) | 7.19, 7.20, 7.21 (facultatif) | E4 |

</details>

<details>
<summary>Lire les formules</summary>

$K$ est le nombre de classes, $k$ le nombre de clusters de k-means (`n_clusters` dans scikit-learn), $n$ le nombre d'échantillons et $p$ le nombre de features (la lettre des ch. 2, 9 et 10) ; en géométrie (régions, densité, volumes, distances), on parle de la **dimension** $d$ de l'espace des features, égale à $p$ ; $k$ sert aussi d'indice pour parcourir les classes ou les clusters ($s_k$, $\boldsymbol\mu_k$), le contexte dit lequel. Un échantillon est un vecteur $\mathbf{x} \in \mathbb{R}^p$ (en gras), une ligne de la matrice $\mathbf{X}$ de forme $(n, p)$. $\lVert \mathbf{a} - \mathbf{b} \rVert$ est la distance euclidienne entre deux vecteurs (0B) ; $\boldsymbol\mu_k$ est un centroïde, la moyenne d'un groupe de vecteurs. Au §7.6, $b$ est le nombre de cases par axe ; ne le confonds pas avec $b(i)$, l'une des deux distances de la silhouette (§7.5). Rien ne dépasse 0B et les ch. 1 à 6 : six encadrés 🧮 apportent les outils nouveaux (le seuil de moindre coût, toutes les distances d'un coup, le centroïde le plus proche, Lloyd, k-means++, la silhouette).

</details>

## Objectifs d'apprentissage

À la fin du chapitre, tu sais :
- **distinguer** classification binaire, multi-classe et multi-étiquette, et **lire** des régions et des frontières de décision ;
- **choisir** un seuil de décision d'après le coût des faux positifs et des faux négatifs ;
- **compter** les classifieurs des stratégies un-contre-tous et un-contre-un, **dépouiller** leurs votes, et les **programmer** autour de n'importe quel classifieur binaire ;
- **implémenter** en NumPy vectorisé le classifieur du centroïde le plus proche et k-means (Lloyd, k-means++) ;
- **choisir** un nombre de clusters avec l'inertie et la silhouette, et **reconnaître** les cas où un clustering par densité (DBSCAN, HDBSCAN) convient mieux ;
- **calculer** une densité d'échantillons en dimension $d$, et **expliquer** la malédiction de la dimension et ses parades.

> 🎯 **Où tu vas t'en servir**
> - **Mini-projet :** MP2.4 : ton `KMeans` (7.26) découpe la Californie en zones géographiques, ta silhouette (7.28) éclaire le choix de leur nombre, que la validation croisée tranche ; la carte floutée ci-dessous est ce que tu produiras.
> - **Entretien :** « un-contre-tous ou un-contre-un ? » (💼 7.E1), « explique k-means, ses hypothèses, ses échecs » (7.E2), « combien de clusters sans labels ? » (7.E3), « la malédiction de la dimension » (7.E4).
> - **Métier :** segmenter des clients ou des zones, fixer un seuil avec ceux qui paient les erreurs, et savoir dire quand un clustering ne veut rien dire.
> - **Ce que tu sauras montrer :** `mylearn.cluster`, un k-means complet (Lloyd, k-means++, silhouette) et des méta-estimateurs un-contre-tous et un-contre-un, testés contre scikit-learn.
> - **Si tu n'as que 20 minutes ce soir :** ✏️ 7.1, 🔮 7.12, les dix premières flashcards.

![Vignette floutée du mini-projet 2 : à gauche, la Californie découpée en 256 zones colorées par un k-means ; à droite, les erreurs du modèle de prix, district par district](figures/vignette_mp2.png)

*À regarder : à gauche, chaque couleur est une zone trouvée par k-means sur la latitude et la longitude, le clustering de ce chapitre appliqué à plus de 16 000 districts ; à droite, l'erreur du modèle de prix district par district, que ces zones aident à réduire dans le mini-projet 2.*

## L'essentiel en 10 lignes

1. Classer, c'est attribuer à chaque échantillon une **classe** prise dans une liste fixée ; on compare la **prédiction** du modèle au **label**, la vérité terrain fixée par un expert.
2. Un classifieur découpe l'espace des features en **régions de décision**, séparées par des **frontières de décision** : une droite ou une courbe en 2D, une surface de dimension $d - 1$ en dimension $d$.
3. Quand les classes se recouvrent, aucune frontière n'est parfaite : on calcule une **probabilité** par point, puis on fixe un **seuil**, qui dépend du coût des erreurs autant que des données.
4. **Un-contre-tous** (OvR) : $K$ classifieurs binaires « la classe $k$ contre toutes les autres », et l'on prédit la classe dont le score est le plus grand.
5. **Un-contre-un** (OvO) : $\frac{K(K-1)}{2}$ duels, chacun entraîné sur deux classes seulement ; la classe qui gagne le plus de duels l'emporte, et une règle tranche les égalités.
6. Le **centroïde le plus proche** prédit la classe dont la moyenne est la plus proche : ses frontières sont des morceaux de **médiatrices**.
7. **k-means** regroupe des données **sans labels** en $k$ clusters. L'algorithme de **Lloyd** alterne deux étapes : chaque point rejoint le centre le plus proche, puis chaque centre va à la moyenne de ses points. L'**inertie** ne peut pas augmenter d'une étape à l'autre.
8. k-means s'arrête dans un **minimum local** qui dépend du départ : on soigne l'initialisation (**k-means++**) et on garde le meilleur de plusieurs départs ; $k$ se choisit avec un critère (coude de l'inertie, **silhouette**).
9. **Malédiction de la dimension** : la densité d'échantillons $n / b^d$ s'effondre quand la dimension $d$ (le nombre de features) grandit, et passé un certain point, ajouter des features dégrade le modèle (**phénomène de Hughes**).
10. En grande dimension, l'intuition trompe : les distances se ressemblent toutes et le volume se loge dans l'écorce (§7.6.1). Heureusement, les vraies données ont une **structure** et n'occupent qu'une toute petite partie de l'espace.

## 7.1 · Pourquoi ce chapitre ?

Reconnaître les mots prononcés dans un téléphone, les animaux d'une photo, un fruit mûr ou pas mûr, un e-mail frauduleux, une tumeur maligne : toutes ces tâches choisissent, pour chaque entrée, la catégorie la plus probable dans une liste fixée d'avance. C'est la **classification** (*classification*), et chaque catégorie s'appelle une **classe** (*class*). Le vocabulaire du ch. 1 s'applique : on entraîne le modèle sur des exemples dont on connaît déjà la bonne classe, puis on lui demande de classer des entrées nouvelles.

- Le **label** (*étiquette*) est la classe qu'un humain a attribuée à l'échantillon et que l'on tient pour juste. On l'appelle aussi **valeur réelle** (*actual value*), **vérité terrain** (*ground truth*) ou **label de l'expert** (*expert's label*).
- La **valeur prédite** (*predicted value*) est la classe que le modèle choisit.
- Ce qui compte n'est pas de bien classer les exemples d'entraînement, mais les entrées qui arriveront ensuite : la **généralisation** (ch. 1 et 8).

Le nombre de classes donne son nom au problème :
- **binaire** (*binary*) : exactement deux classes, par exemple une tumeur bénigne ou maligne ;
- **multi-classe** (*multi-class*) : trois classes ou plus, une seule par échantillon, par exemple la langue d'un texte parmi vingt ;
- **multi-étiquette** (*multi-label*) : chaque échantillon peut recevoir plusieurs labels à la fois, ou aucun, par exemple les genres d'un film à la fois comédie et romance, ou une photo où l'on voit un tigre **et** un arbre. La suite du chapitre suppose qu'une classe domine toujours.

Le chapitre ne présente pas encore les grands algorithmes de classification (ils arrivent au ch. 13) : il en programme quatre très courts, pour pratiquer tout de suite. Il présente aussi le **clustering**, qui regroupe des échantillons **sans** labels (l'apprentissage non supervisé du ch. 1).

> 🕰️ **Mise à jour (2026) — le multi-étiquette** — **En 2018 :** on évoquait plusieurs labels par photo en affirmant que les techniques multi-classes s'y généralisent, sans dire comment. · **Aujourd'hui :** la cible est une **matrice binaire** `(n_samples, n_classes)`, un 1 par label présent. La méthode de base entraîne un classifieur binaire par label et garde tous les « oui » ; en deep learning, c'est une **sigmoïde par label** (pas une softmax, qui force une seule classe). · **Faut-il quand même l'apprendre ?** Oui : étiquetage d'images, de textes, de tickets d'assistance, beaucoup de problèmes réels sont multi-étiquettes.
> <details><summary>Détails et sources</summary>
>
> scikit-learn fournit `MultiOutputClassifier` (un modèle indépendant par label) et `ClassifierChain` : les modèles y sont enchaînés, et chacun reçoit en plus les labels des précédents à l'entraînement, puis leurs prédictions au moment de prédire, pour tenir compte des labels qui vont ensemble. *Source :* [scikit-learn 1.6, « Multiclass and multioutput algorithms »](https://scikit-learn.org/1.6/modules/multiclass.html).
>
> </details>

## 7.2 · Classer en 2D ⏩

Le cas le plus facile à dessiner : deux features, donc un point du plan par échantillon, et deux classes, donc deux couleurs (ou deux formes de marqueur). Un simple nuage de points montre alors si les classes se séparent ; on parle de **classification binaire** en 2D.

### 7.2.1 · Classification binaire en 2D ⏩

Le fil conducteur du chapitre est un élevage de poules : on veut savoir si un œuf est **fécondé** d'après son poids et sa longueur. Les labels des œufs d'entraînement viennent du **mirage** (*candling*) : devant une lampe, un spécialiste lit l'ombre du contenu à travers la coquille. C'est une expérience de pensée : rien ne garantit que ces deux mesures suffisent.

Une **méthode à frontière** (*boundary method*) trace une ligne, droite ou courbe, et donne une classe à chacun de ses côtés. Ces lignes découpent le plan en **régions de décision** (*decision regions*), séparées par des **frontières de décision** (*decision boundaries*) ; un œuf nouveau reçoit la classe de la région où il tombe. Entre deux frontières qui classent aussi bien les exemples, on préfère la plus simple. (Le ch. 9 dira pourquoi : une frontière trop tortueuse épouse le hasard des exemples, c'est l'**overfitting**.) Trois situations se présentent :

![Deux classes d'œufs séparées par une droite, par une courbe, ou qui se recouvrent](figures/frontieres.png)

*À regarder : le panneau (c), où des œufs restent du mauvais côté quelle que soit la ligne tracée : c'est le cas courant.*

Dans le troisième cas, les nuages se mêlent : quelle que soit la frontière, des œufs restent du mauvais côté. On raisonne alors en **probabilités** : à chaque point $\mathbf{x}$ du plan, on associe la probabilité $P(\text{fécondé} \mid \mathbf{x})$ qu'un œuf qui tombe là soit fécondé. La règle de Bayes (ch. 4) la donne à partir de trois ingrédients : la part $\pi$ des œufs fécondés (l'a priori), et les densités $f_1$ et $f_0$ des mesures pour chaque classe (deux lois normales, par exemple, ch. 2) :

$$P(\text{fécondé} \mid \mathbf{x}) = \frac{\pi \cdot f_1(\mathbf{x})}{\pi \cdot f_1(\mathbf{x}) + (1 - \pi) \cdot f_0(\mathbf{x})}.$$

*Mini-exemple.* Avec $\pi = 0{,}4$, et, en un point donné, $f_1 = 0{,}05$ et $f_0 = 0{,}02$ : $P = \frac{0{,}4 \times 0{,}05}{0{,}4 \times 0{,}05 + 0{,}6 \times 0{,}02} = \frac{0{,}02}{0{,}032} = 0{,}625$.

Il faut pourtant décider : chaque œuf finira dans un seul bac. On choisit donc un **seuil** $t$ (ch. 3) : on déclare « fécondé » quand $P(\text{fécondé} \mid \mathbf{x}) \ge t$. La frontière est alors une **ligne de niveau** de la carte des probabilités. Baisser le seuil agrandit la région « fécondé » : on rate moins d'œufs fécondés (le recall monte ou reste égal), au prix de plus de faux positifs. Le monter fait l'inverse. Deux politiques extrêmes : ne laisser passer aucun œuf fécondé, ou ne se tromper sur aucun œuf non fécondé. La figure en trace trois sur une même carte.

![Carte de la probabilité d'être fécondé, et les frontières de trois seuils](figures/seuil.png)

*À regarder : le panneau (c) ; les trois lignes sont trois seuils sur la même carte, et la région « fécondé » grandit quand le seuil baisse.*

Où placer la frontière ? Quand les classes se mêlent, aucune frontière n'est « la bonne » : c'est une décision d'éleveur autant que de statisticien. On peut quand même chiffrer ce raisonnement.

> ✋ **Arrête-toi — un seuil de coût** — Garder à tort un œuf non fécondé coûte 1, jeter un œuf fécondé coûte 3. Le seuil qui coûte le moins doit-il être au-dessus ou au-dessous de 0,5 ? Calcule-le si tu peux.
> Écris ta réponse avant de lire la suite.
>
> <details><summary>Réponse</summary>
>
> Au-dessous : rater un œuf fécondé coûte plus cher, on déclare « fécondé » plus facilement. Déclarer « fécondé » coûte $(1 - p) \times 1$, « non fécondé » $p \times 3$ : on déclare « fécondé » dès que $p \ge \frac{1}{4} = 0{,}25$.
>
> </details>

> 🧮 **Rappel maths — le seuil qui minimise le coût moyen**
>
> **L'idée.** Chaque décision a un coût moyen ; on prend la moins chère. Plus un faux négatif coûte cher, plus on déclare « positif » facilement.
>
> **La formule.** Si $p = P(\text{positif} \mid \mathbf{x})$ est **calibrée** (ch. 3), déclarer « positif » coûte en moyenne $(1 - p) \cdot C_{FP}$ et déclarer « négatif » $p \cdot C_{FN}$ (une bonne réponse ne coûte rien). On déclare donc « positif » quand
> $$p \ge t^\ast = \frac{C_{FP}}{C_{FP} + C_{FN}}$$
> (à égalité, les deux choix coûtent autant).
>
> **Sur un exemple.** Garder à tort un œuf non fécondé coûte une place (1) ; jeter un œuf fécondé coûte un poussin (9). Alors $t^\ast = \frac{1}{1 + 9} = 0{,}1$ : on garde tout œuf dont la probabilité d'être fécondé dépasse 10 %.
>
> Le seuil de 0,5 n'est le bon que si les deux erreurs coûtent autant. En pratique, on le choisit sur un jeu de **validation** (ch. 8), jamais sur le test. Dans le notebook, après 7.15, tu fais glisser ce seuil sur une carte d'œufs et tu regardes le coût suivre.

## 7.3 · Plusieurs classes, plusieurs dimensions ⏩

La classe « non fécondé » se dédouble souvent. L'œuf **clair** (*yolker*), jamais fécondé, part à la vente ; l'œuf à **embryon mort** (*quitter*) doit quitter la couveuse, qu'il peut contaminer. Avec les œufs viables, on a trois classes : un problème **multi-classe**. Rien ne change sur le principe : chaque classe reçoit une ou plusieurs régions, et un œuf nouveau prend la classe de la région où il tombe.

On peut aussi mesurer plus de choses sur chaque œuf : la couleur, la circonférence moyenne et l'heure de ponte, soit cinq features avec le poids et la longueur. Un œuf devient un point de $\mathbb{R}^5$. Les régions de décision sont alors des morceaux de l'espace à 5 dimensions, et les frontières des « surfaces » de dimension 4. En général, en dimension $d$, une frontière est de dimension $d - 1$ : une droite dans le plan, un plan dans l'espace, un **hyperplan** (*hyperplane*) au-delà quand elle est plate.

Deux nuances :
- les calculs ne dépendent pas du nombre de dimensions : une distance, une moyenne ou un produit scalaire s'écrivent de la même façon avec 2 ou 784 coordonnées (0B), et le code NumPy aussi ;
- le **coût**, lui, en dépend : temps de calcul et mémoire grandissent avec $p$, et notre intuition, formée en 2D et en 3D, cesse d'être fiable (§7.6).

## 7.4 · Plusieurs classes avec des classifieurs binaires ⏩

Beaucoup de modèles ne savent répondre qu'à une question binaire : le perceptron du ch. 10, les SVM du ch. 13, la régression logistique dans sa forme de base. Deux façons classiques de les combiner traitent $K$ classes ; elles sont parfois efficaces, car un classifieur binaire peut être très rapide.

![Un-contre-tous et un-contre-un sur quatre classes, avec des classifieurs binaires linéaires](figures/ovr_ovo.png)

*À regarder : l'étoile noire ; en (b), aucun classifieur ne dit « oui » et l'argmax des scores tranche quand même ; en (c), elle reçoit les voix des six duels.*

### 7.4.1 · Un-contre-tous (OvR) ⏩

**Un-contre-tous** (*one-versus-rest*, OvR, qu'on appelle aussi *one-versus-all*, OvA, ou *one-against-all*, OAA) entraîne $K$ classifieurs binaires. Le classifieur $k$ apprend à répondre à la question « est-ce la classe $k$ ? » : on recode les labels en 1 pour la classe $k$ et en 0 pour toutes les autres, et on l'entraîne sur **tous** les échantillons. Pour classer un point, on l'envoie aux $K$ classifieurs et l'on garde la classe dont le **score** est le plus grand (une probabilité, ou un score de décision) :

$$\hat{y} = \arg\max_{k}  s_k(\mathbf{x}).$$

Le panneau (b) de la figure montre pourquoi on prend le maximum plutôt que de compter les « oui ». Les $K$ frontières, tracées séparément, laissent des zones où plusieurs classifieurs disent « oui » (hachures obliques) et d'autres où **aucun** ne le dit (pointillés). L'argmax tranche partout, même quand tous les scores sont négatifs. Deux précautions :
- les scores viennent de modèles entraînés séparément : rien ne garantit qu'ils aient la même échelle, ni qu'ils somment à 1. Pour les comparer sans arrière-pensée, il vaut mieux des scores calibrés (ch. 3) ;
- chaque problème binaire est **déséquilibré** : avec 10 classes de même taille, la classe « oui » ne représente que 10 % des exemples.

Côté coût, il y a $K$ modèles à entraîner et $K$ à interroger pour chaque prédiction ; avec beaucoup de classes, on passe plutôt à un seul modèle multi-classe. Le nom *binary relevance* désigne la même construction en **multi-étiquette**, avec une autre décision : on garde **tous** les labels dont le classifieur dit « oui », au lieu d'un seul argmax.

### 7.4.2 · Un-contre-un (OvO) ⏩

**Un-contre-un** (*one-versus-one*, OvO) entraîne un classifieur pour **chaque paire** de classes, sur les seuls échantillons de ces deux classes (les autres classes sont mises de côté).

> ✋ **Arrête-toi — combien de duels ?** — Avec 5 classes A à E, combien de duels un un-contre-un organise-t-il ? Compte les paires sans formule.
> Écris ta réponse avant de lire la suite.
>
> <details><summary>Réponse</summary>
>
> 10 : A affronte les 4 autres, B les 3 suivantes, C les 2 suivantes, D la dernière ; $4 + 3 + 2 + 1 = 10$. C'est $\binom{5}{2} = \frac{5 \times 4}{2}$.
>
> </details>

Le nombre de paires est le coefficient binomial de 0B :

$$N_{\text{OvR}} = K, \qquad N_{\text{OvO}} = \binom{K}{2} = \frac{K(K-1)}{2}.$$

Avec 4 classes, il faut 6 duels (A-B, A-C, A-D, B-C, B-D, C-D). Pour classer un point, on le soumet à **tous** les duels ; chacun vote pour l'une de ses deux classes, et la classe qui récolte le plus de voix l'emporte. Un duel vote même quand le point n'appartient à aucune de ses deux classes (il n'a pas d'autre choix), mais ces voix « hors sujet » se dispersent, alors que la vraie classe peut gagner ses $K - 1$ duels.

*Mini-exemple*, avec trois classes. Les duels donnent A-B → A, A-C → C, B-C → C : C a 2 voix, A en a 1, B aucune ; on prédit C. Si en revanche A bat B, B bat C et C bat A, chaque classe a une voix : il faut une **règle d'égalité**. `mylearn` choisit la classe de plus petit indice (A ici), comme `SVC` de scikit-learn par défaut. `OneVsOneClassifier`, dans scikit-learn, additionne plutôt les « confiances » des duels et garde la classe dont le total est le plus grand (`SVC` le fait aussi avec `break_ties=True`).

Le coût grandit vite : le nombre de duels est presque proportionnel au carré du nombre de classes, 190 duels pour 20 classes, 435 pour 30, plus de 1 000 dès 46 classes, et il faut tous les interroger pour chaque prédiction. En contrepartie, chaque duel s'entraîne sur moins de données : seulement deux classes (l'exercice 7.1 fait le compte). Quand le temps d'entraînement d'un modèle grandit plus vite que le nombre d'exemples, comme pour les SVM à noyau du ch. 13, beaucoup de petits problèmes peuvent coûter moins cher que $K$ gros. Autre avantage, pour l'humain : les votes duel par duel montrent quelles classes se confondent.

> 🕰️ **Mise à jour (2026) — un-contre-tous et un-contre-un** — **En 2018 :** l'OvR et l'OvO étaient présentés comme la façon de faire du multi-classe avec des classifieurs binaires. · **Aujourd'hui :** dans scikit-learn, **tous** les classifieurs gèrent plusieurs classes d'office : on passe un `y` à $K$ classes à `fit`, rien de plus. `SVC` fait de l'un-contre-un en interne, `LinearSVC` de l'un-contre-tous ; `sklearn.multiclass` ne sert que pour choisir la stratégie soi-même. · **Faut-il quand même l'apprendre ?** Oui : « OvR ou OvO ? » revient en entretien, les SVM du ch. 13 en dépendent, et `multiclass.py` te fait écrire un méta-estimateur, un motif très courant.
> <details><summary>Détails et sources</summary>
>
> Beaucoup de classifieurs sont multi-classes par nature (arbres, forêts, k plus proches voisins, `NearestCentroid`, Naïve Bayes, réseaux de neurones avec une softmax en sortie) ; `SVC` et `NuSVC` font de l'un-contre-un. La documentation de `sklearn.multiclass` présente l'OvR comme la stratégie la plus courante et un choix par défaut raisonnable, et l'OvO comme plus lent, à cause de ses $\frac{K(K-1)}{2}$ modèles. *Sources :* [scikit-learn 1.6, « Multiclass and multioutput algorithms »](https://scikit-learn.org/1.6/modules/multiclass.html) ; [documentation de `sklearn.svm.SVC`](https://scikit-learn.org/1.6/modules/generated/sklearn.svm.SVC.html) (paramètre `break_ties`).
>
> </details>

## 7.5 · Clustering ⏩

Au lieu de découper l'espace en régions, on peut regrouper les données d'entraînement elles-mêmes en paquets d'échantillons semblables : des **clusters**. Deux cas : avec des labels, puis sans.

### Avec des labels : le centroïde le plus proche

Imagine que chaque groupe étiqueté grandisse jusqu'à toucher ses voisins : chaque point du plan finit rattaché au groupe **le plus proche**. Pour en faire un algorithme, il faut préciser « le plus proche » ; la réponse la plus simple mesure la distance au **centre de gravité** de chaque groupe.

> ✋ **Arrête-toi — le centre le plus proche** — Deux classes ont pour moyennes $(0, 0)$ et $(4, 0)$. Le point $(1, 3)$ : quelle classe ? Où sont tous les points à égale distance des deux moyennes ?
> Écris ta réponse avant de lire la suite.
>
> <details><summary>Réponse</summary>
>
> Classe de $(0, 0)$ : distances au carré $1 + 9 = 10$ contre $9 + 9 = 18$. Les points à égale distance forment la droite verticale $x = 2$, au milieu du segment et perpendiculaire à lui : la médiatrice.
>
> </details>

> 🧮 **Rappel outil — le classifieur du centroïde le plus proche** — *Entraînement* : pour chaque classe $k$, on calcule son **centroïde** (*centroid*) $\boldsymbol\mu_k = \frac{1}{|C_k|} \sum_{i \in C_k} \mathbf x_i$, la moyenne des échantillons de la classe ($C_k$ est l'ensemble de leurs indices, $|C_k|$ leur nombre). *Prédiction* : on attribue à $\mathbf{x}$ la classe du centroïde le plus proche, $\hat{y}(\mathbf{x}) = \arg\min_k \lVert \mathbf{x} - \boldsymbol\mu_k \rVert^2$ (comparer les carrés des distances donne le même classement, sans racine carrée). Les régions obtenues sont les **cellules de Voronoï** (*Voronoi cells*) des centroïdes : la frontière entre deux classes est un morceau de la **médiatrice** (*perpendicular bisector*) du segment qui joint leurs centroïdes (∂ 7.7 le démontre). *Mini-exemple* : $\boldsymbol\mu_0 = (1, 1)$, $\boldsymbol\mu_1 = (3, 5)$ et $\mathbf{x} = (6, 0)$. On trouve $\lVert \mathbf{x} - \boldsymbol\mu_0 \rVert^2 = 25 + 1 = 26$ et $\lVert \mathbf{x} - \boldsymbol\mu_1 \rVert^2 = 9 + 25 = 34$ : on prédit la classe 0. scikit-learn en a une version, `sklearn.neighbors.NearestCentroid`.

![Les régions du centroïde le plus proche pour cinq groupes étiquetés](figures/centroide.png)

*À regarder : le groupe jaune, très étalé, perd les points entourés au profit de voisins plus serrés : seules les moyennes comptent.*

Ce classifieur ne retient que les moyennes. La forme et l'étalement des classes ne comptent pas. Une autre lecture de « le groupe le plus proche » prend la distance au **point** d'entraînement le plus proche : c'est le classifieur du plus proche voisin, que le ch. 13 généralise aux $k$ plus proches voisins (kNN).

Pour programmer ce classifieur, et k-means juste après, il faut calculer beaucoup de distances : de chaque point à chaque centre. Une boucle Python sur les paires serait très lente.

> 🧮 **Rappel maths — toutes les distances d'un coup** — Le développement du rappel R3 (0B),
> $$\lVert \mathbf{a} - \mathbf{b} \rVert^2 = \lVert \mathbf{a} \rVert^2 - 2 \cdot \mathbf{a} \cdot \mathbf{b} + \lVert \mathbf{b} \rVert^2,$$
> permet de calculer **toutes** les distances au carré entre les lignes d'une matrice $\mathbf{A}$ de forme $(n_a, p)$ et celles d'une matrice $\mathbf{B}$ de forme $(n_b, p)$ sans boucle. Les normes au carré s'obtiennent par une réduction par axe. Les produits scalaires de toutes les paires forment, d'un seul coup, un produit matriciel. Le broadcasting (0A) assemble les trois termes en une matrice $(n_a, n_b)$. *Mini-exemple* : pour $\mathbf{a} = (1, 2)$ et $\mathbf{b} = (3, 4)$, $5 - 2 \times 11 + 25 = 8$, soit bien $2^2 + 2^2$. Les arrondis des flottants peuvent produire de minuscules valeurs **négatives** pour deux points presque confondus : on les remplace par 0 avant de prendre une racine carrée. (Tu l'écris en 7.13 ; la vérification te montre le cas.)

### Sans labels : k-means

Sans labels (apprentissage **non supervisé**, ch. 1), c'est à l'algorithme de trouver les groupes. Le plus connu, **k-means** (*k-moyennes*), représente chaque cluster par la moyenne de ses points, d'où son nom, et il faut lui donner le nombre $k$ de clusters à chercher : un **hyperparamètre**, fixé avant l'entraînement.

Fixer $k$ à l'avance a un prix : k-means rend **toujours** $k$ clusters, qu'ils aient un sens ou non, sans jamais signaler un mauvais choix. Sur des points qui forment 5 paquets, un $k$ trop petit fusionne des paquets distincts, un $k$ trop grand coupe un paquet homogène en morceaux arbitraires. Et même avec le bon $k$, des paquets qui se chevauchent peuvent être partagés autrement que ne le ferait ton œil.

> ✋ **Arrête-toi — une itération à la main** — Trois points sur une droite, 1, 2 et 10, et deux centres de départ placés en 1 et en 2. Chaque point rejoint le centre le plus proche, puis chaque centre va à la moyenne de ses points. Où sont les deux centres après ce premier tour ?
> Écris ta réponse avant de lire la suite.
>
> <details><summary>Réponse</summary>
>
> En 1 et en 6 : le point 10 est plus près de 2 que de 1, donc les groupes sont {1} et {2, 10}, de moyennes 1 et 6. Au tour suivant, 2 rejoint le centre 1 : les centres finissent en 1,5 et 10.
>
> </details>

![L'algorithme de Lloyd sur trois groupes, demi-étape par demi-étape : les points changent de couleur à l'affectation, les centres glissent vers la moyenne de leurs points à la mise à jour, et l'inertie J, tracée à droite, descend de 1 333 à 128 sans jamais remonter](figures/anim_lloyd.gif)

*Regarde les deux temps de chaque itération : ① les couleurs changent, les centres restent ; ② les centres glissent, les couleurs restent ; à droite, J ne remonte jamais, mais stagne plusieurs demi-étapes : partis serrés dans un même groupe, deux centres mettent du temps à s'en dégager (un départ médiocre, que k-means++ évite). — [version fixe](figures/anim_lloyd.png) · [pas à pas](figures/anim_lloyd_pas.png) · à ton rythme dans le notebook (cellule 🎞️)*

> 🧮 **Rappel outil — l'algorithme de Lloyd (k-means)**
>
> **L'idée.** On part de $k$ centres et on alterne deux gestes, qui ne peuvent jamais augmenter l'erreur, jusqu'à ce que plus rien ne bouge.
>
> **La formule.** À partir des centres $\boldsymbol\mu_1, \ldots, \boldsymbol\mu_k$, répéter :
> 1. **affectation** : chaque point rejoint le centre le plus proche, $c_i = \arg\min_j \lVert \mathbf x_i - \boldsymbol\mu_j \rVert^2$ ;
> 2. **mise à jour** : chaque centre devient la moyenne des points qui l'ont rejoint (un centre que personne n'a rejoint garde sa place dans `mylearn` ; scikit-learn le déplace).
>
> On s'arrête quand les affectations ne changent plus, ou après un nombre maximal d'itérations. La qualité d'un découpage est l'**inertie** (*inertia*), la somme des carrés des distances de chaque point à son centre :
> $$J = \sum_{i=1}^{n} \lVert \mathbf x_i - \boldsymbol\mu_{c_i} \rVert^2.$$
> L'affectation choisit pour chaque point le centre le plus proche ; la moyenne est le point qui rend la somme des carrés des écarts la plus petite (ch. 2 et 0B.24) : aucune étape n'augmente $J$. Comme il n'y a qu'un nombre fini de façons de répartir $n$ points en $k$ groupes, l'algorithme s'arrête, mais sur un **minimum local** (*local minimum*) de $J$, pas forcément le meilleur découpage.
>
> <details><summary>Sur un exemple : six points sur une droite, deux itérations</summary>
>
> Les points 0, 2, 3, 9, 11, 12 sur une droite, $k = 2$, centres de départ 0 et 3 :
>
> | étape | groupes | centres | $J$ |
> |---|---|---|---|
> | affectation | {0} et {2, 3, 9, 11, 12} | 0 et 3 | 182 |
> | mise à jour | idem | 0 et 7,4 | 85,2 |
> | affectation | {0, 2, 3} et {9, 11, 12} | 0 et 7,4 | ≈ 49,7 |
> | mise à jour | idem | $\frac{5}{3} \approx 1{,}67$ et $\frac{32}{3} \approx 10{,}67$ | $\frac{28}{3} \approx 9{,}33$ |
>
> L'affectation suivante ne change rien : c'est fini.
>
> </details>

### Le départ compte : minima locaux et k-means++

Le résultat dépend des centres de départ. Un mauvais départ, par exemple trois centres alignés au bord des données, peut piéger l'algorithme dans un découpage médiocre dont il ne sortira pas ; deux centres dans un même groupe s'en sortent parfois, lentement. Dans le notebook, avant 7.17, tu avances Lloyd une demi-étape à la fois depuis trois départs, et tu vois le minimum local se former. Deux remèdes se combinent :
- relancer l'algorithme depuis plusieurs départs (le paramètre `n_init`) et garder le découpage de plus faible inertie ;
- choisir les centres de départ avec soin : c'est **k-means++** (D. Arthur et S. Vassilvitskii, 2007).

> 🧮 **Rappel outil — k-means++ et le tirage pondéré** — Le premier centre est un point des données tiré au hasard, uniformément. Chaque centre suivant est tiré parmi les points avec une probabilité proportionnelle à $D(\mathbf{x})^2$, le carré de la distance de $\mathbf{x}$ au centre déjà choisi le plus proche :
> $$P(\mathbf{x} \text{ choisi}) = \frac{D(\mathbf{x})^2}{\sum_{\mathbf{x}'} D(\mathbf{x}')^2}.$$
> Les points éloignés des centres déjà choisis ont donc plus de chances d'être pris, et un point déjà choisi ($D = 0$) ne peut pas l'être une seconde fois. En NumPy, `rng.choice(n, p=w / w.sum())` tire un indice entre 0 et $n - 1$ avec les probabilités $w / \sum w$ (0A ; ch. 2 pour le générateur). *Mini-exemple* : les points 0, 1, 5 et 9 sur une droite, premier centre 0. Les $D^2$ valent 0, 1, 25 et 81 (total 107), donc le point 9 sera le deuxième centre avec la probabilité $\frac{81}{107} \approx 0{,}76$, le point 5 avec $\frac{25}{107} \approx 0{,}23$, le point 1 avec moins de 1 %.

> 🕰️ **Mise à jour (2026) — k-means dans scikit-learn** — **En 2018 :** k-means était nommé sans algorithme ni réglage. · **Aujourd'hui :** `sklearn.cluster.KMeans` initialise avec `init="k-means++"` (une version « gloutonne », qui essaie plusieurs candidats à chaque étape) ; `n_init="auto"` par défaut depuis la version 1.4, soit **un seul** départ avec k-means++ ; `algorithm="lloyd"` par défaut. Après `fit` : `cluster_centers_`, `labels_`, `inertia_`, `n_iter_`. · **Faut-il quand même l'apprendre ?** Oui : programmer Lloyd et k-means++ (7.25, 7.26) fait comprendre chaque paramètre ; le `KMeans` de `mylearn` garde `n_init=10`, plus simple que `"auto"`.
> <details><summary>Détails et sources</summary>
>
> La règle complète de `n_init="auto"`, selon `init`, est dans la documentation (🛠️ 7.9). La variante `algorithm="elkan"` évite des calculs de distance grâce à l'inégalité triangulaire, au prix de plus de mémoire ; le nom `"full"` a été remplacé par `"lloyd"` en 1.1. Le k-means++ de `mylearn` est la version d'origine. *Sources :* [documentation de `sklearn.cluster.KMeans` (1.6)](https://scikit-learn.org/1.6/modules/generated/sklearn.cluster.KMeans.html) ; [guide « Clustering » de scikit-learn 1.6, section k-means](https://scikit-learn.org/1.6/modules/clustering.html#k-means).
>
> </details>

### Combien de clusters ?

On peut entraîner pour plusieurs valeurs de $k$ et garder celle qui « marche le mieux », ce qui coûte un entraînement par valeur essayée ; et **regarder** les données avant (un nuage de points, ou une projection en 2D quand il y a beaucoup de features, ch. 12) pour viser juste. Reste à dire ce que « marcher le mieux » veut dire.

> ⚠️ **Piège classique — choisir $k$ par l'inertie la plus basse** — La meilleure inertie possible **baisse toujours** quand $k$ augmente, jusqu'à 0 quand chaque point a son propre cluster (un lancer particulier peut faire exception, s'il tombe dans un minimum local). L'inertie seule choisit donc toujours le plus grand $k$ essayé : il faut un critère qui pénalise les découpages inutiles.

Les critères usuels, sans labels :
- la **méthode du coude** (*elbow method*) : on trace l'inertie en fonction de $k$ et l'on cherche le point où elle cesse de baisser vite. C'est simple, mais le coude est souvent flou ;
- le **coefficient de silhouette**, ci-dessous, qui compare la cohésion de chaque cluster à sa séparation des autres ;
- d'autres indices du même genre (Calinski-Harabasz, Davies-Bouldin), et le **besoin métier** : un service marketing qui veut cinq segments de clientèle ne s'intéresse pas au $k$ « optimal ».

> ✋ **Arrête-toi — bien ou mal placé ?** — Un point est en moyenne à 1 des autres points de son cluster, et à 4 des points du cluster voisin. Est-il bien placé ? Et s'il était à 4 de son cluster et à 1 du voisin ? Imagine un score entre −1 et 1 qui le dise.
> Écris ta réponse avant de lire la suite.
>
> <details><summary>Réponse</summary>
>
> Bien placé dans le premier cas, mal dans le second. La silhouette vaut $\frac{4 - 1}{4} = 0{,}75$, puis $\frac{1 - 4}{4} = -0{,}75$ : négative, le point serait mieux dans le cluster voisin.
>
> </details>

> 🧮 **Rappel maths — le coefficient de silhouette** — Pour un point $i$ de cluster $C$ :
> - $a(i)$ est la distance moyenne de $i$ aux **autres** points de $C$ : petite si le cluster est serré ;
> - $b(i)$ est, pour chacun des autres clusters, la distance moyenne de $i$ à ses points, puis la plus petite de ces moyennes (celle du « cluster voisin ») : grande si les clusters sont bien séparés.
>
> $$s(i) = \frac{b(i) - a(i)}{\max(a(i), b(i))} \in [-1, 1].$$
> Près de 1 : $i$ est bien à l'intérieur de son cluster, loin des autres ; près de 0 : il est à la frontière ; négatif : il serait mieux dans le cluster voisin. Par convention, $s(i) = 0$ pour un point seul dans son cluster. Le **score de silhouette** d'un découpage est la moyenne des $s(i)$ ; on préfère le $k$ qui le rend le plus grand. *Mini-exemple* sur une droite : clusters {0, 1, 2} et {6, 7}. Pour le point 2, $a = \frac{2 + 1}{2} = 1{,}5$ et $b = \frac{4 + 5}{2} = 4{,}5$, d'où $s = \frac{3}{4{,}5} \approx 0{,}67$. Pour le point 6, $a = 1$ et $b = \frac{6 + 5 + 4}{3} = 5$, d'où $s = 0{,}8$. Le calcul demande toutes les distances entre paires de points : c'est cher pour de gros datasets.

![La silhouette d'un point, puis de tous les points d'un découpage](figures/silhouette.png)

*À regarder : en (b), les points pâles sont à la frontière entre deux clusters ; leur silhouette est proche de 0.*

Quand on dispose de labels **pour évaluer** (pas pour entraîner), comme les espèces des manchots, on peut aussi comparer les clusters aux vraies classes. La **pureté** (*purity*) attribue à chaque cluster sa classe la plus fréquente et compte la part des points qui la portent. *Mini-exemple* : un cluster contient 40 Adélie et 10 Chinstrap, un autre 5 Adélie et 45 Gentoo ; pureté $= \frac{40 + 45}{100} = 0{,}85$. Attention, elle vaut 1 dès que chaque point forme son propre cluster : on la compare donc à $k$ fixé. scikit-learn propose aussi des indices corrigés du hasard, comme `adjusted_rand_score`. L'entropie du ch. 6 sert de la même façon : celle des labels d'un cluster mesure à quel point il est mélangé (rappel R1).

> 🕰️ **Mise à jour (2026) — choisir le nombre de clusters** — **En 2018 :** on réentraînait pour plusieurs $k$ et l'on gardait « le meilleur », sans critère. · **Aujourd'hui :** `sklearn.metrics` fournit des critères **internes**, qui n'utilisent que les données (`silhouette_score`, `calinski_harabasz_score`, `davies_bouldin_score`), et des critères **externes**, quand des labels de référence existent (`adjusted_rand_score`, `normalized_mutual_info_score`). Les critères internes favorisent les clusters convexes : aucun n'est neutre. · **Faut-il quand même l'apprendre ?** Oui : « comment choisir $k$ sans labels ? » est une question d'entretien classique (E3), et tu programmes la silhouette en 7.28.
> <details><summary>Détails et sources</summary>
>
> `silhouette_samples` donne la silhouette de chaque point ; `homogeneity_score` est un autre critère externe. La documentation prévient que les indices internes sont en général plus favorables aux clusters convexes qu'aux clusters de forme quelconque, comme ceux de DBSCAN. *Source :* [guide « Clustering » de scikit-learn 1.6, section « Clustering performance evaluation »](https://scikit-learn.org/1.6/modules/clustering.html#clustering-performance-evaluation).
>
> </details>

### Quand k-means échoue, et le clustering par densité

> Fais le 🔮 7.12 du notebook **avant** de lire cette section : elle répond à sa question.

k-means fait des hypothèses fortes, qu'il faut connaître pour lire ses résultats :
- les clusters sont à peu près **ronds** et d'étalements comparables : chaque cluster est une cellule de Voronoï de son centre, donc une région **convexe** (le segment qui joint deux de ses points y reste tout entier), délimitée par des morceaux de droites ;
- la distance euclidienne a un sens pour **toutes** les features à la fois. Si l'une est en grammes (de l'ordre de 4 000) et l'autre en millimètres (de l'ordre de 40), la première écrase la seconde : on **standardise** d'abord, par exemple avec des z-scores (ch. 2, puis ch. 12) ;
- tout point appartient à un cluster : k-means n'a pas de notion de **bruit**, et un point aberrant tire son centre vers lui.

![Trois échecs de k-means : groupes allongés, étalements différents, mauvais départ](figures/kmeans_limites.png)

*À regarder : la forme du marqueur est le vrai groupe, la couleur le cluster trouvé ; partout où une même forme porte deux couleurs, k-means a coupé un vrai groupe.*

Quand les groupes ont des formes quelconques, ou quand il y a du bruit, on préfère un **clustering par densité** (*density-based clustering*) : un cluster est une zone dense, séparée des autres par des zones vides. **DBSCAN** classe chaque point selon son voisinage de rayon `eps`. Un **point cœur** (*core point*) a au moins `min_samples` points dans ce voisinage. Les points cœurs proches les uns des autres forment un cluster, avec les points voisins qui ne sont pas cœurs eux-mêmes (les **points de bord**, *border points*). Les autres points sont du **bruit** (*noise*), noté −1. DBSCAN ne demande pas $k$ et suit des formes quelconques, mais il faut choisir `eps`, et un seul `eps` convient mal à des clusters de densités différentes. **HDBSCAN** essaie en quelque sorte toutes les valeurs de `eps` et garde les clusters les plus stables, ce qui lui permet de trouver des clusters de densités différentes. Tu compares ces méthodes à k-means en 7.18, puis tu fais glisser `eps` toi-même.

> 🕰️ **Mise à jour (2026) — le clustering par densité** — **En 2018 :** seul k-means était présenté, avec $k$ fixé à l'avance. · **Aujourd'hui :** scikit-learn propose `DBSCAN` (`eps=0.5`, `min_samples=5` par défaut, le point lui-même compté dans son voisinage ; bruit noté −1) et, depuis la version 1.3, `HDBSCAN` (`min_cluster_size=5`, sans `eps`). Aucun des deux n'a de `predict` : on lit `labels_`, et un point nouveau demande de relancer le clustering ou d'entraîner un classifieur sur les clusters trouvés. · **Faut-il quand même l'apprendre ?** Oui : k-means reste la base, rapide et lisible ; reconnaître quand il échoue, et quoi prendre à la place, fait partie du métier.
> <details><summary>Détails et sources</summary>
>
> `HDBSCAN` note −1 le bruit, −2 les points qui contiennent une valeur infinie, −3 ceux qui contiennent une valeur manquante ; `fit_predict` renvoie les labels directement. *Sources :* documentation scikit-learn 1.6 : [`DBSCAN`](https://scikit-learn.org/1.6/modules/generated/sklearn.cluster.DBSCAN.html) et [`HDBSCAN`](https://scikit-learn.org/1.6/modules/generated/sklearn.cluster.HDBSCAN.html).
>
> </details>

### Quel regroupement ?

Avant de lancer un algorithme, quatre questions suffisent le plus souvent. L'arbre est repris, avec ceux des chapitres suivants, dans [`annexes/quel_modele_quand.md`](../../annexes/quel_modele_quand.md).

![Arbre de décision : as-tu des labels ? oui, c'est de la classification ; non, beaucoup de features ? oui, réduis d'abord ; non, groupes ronds et k connu ? oui, k-means ; non, la densité est-elle la même partout ? oui, DBSCAN ; non, HDBSCAN](figures/arbre_regroupement.png)

*À regarder : la question des formes vient après celle de la dimension ; en grande dimension, aucune méthode fondée sur les distances ne voit bien les formes (§7.6.1).*

## 7.6 · La malédiction de la dimension ⏩

Imagine 300 exemples décrits par 500 features. Chaque mesure apporte un peu d'information, mais elle ajoute aussi une dimension à remplir avec les mêmes exemples. À nombre d'exemples fixé, multiplier les features finit par **dégrader** le classifieur : tu le mesureras en 7.30, en ajoutant des features de bruit à de vraies données. Pense à tes œufs : à chaque mesure ajoutée (la couleur, l'heure de ponte, puis des mesures de plus en plus éloignées de la fécondation), les mêmes œufs doivent remplir un espace plus grand. C'est la **malédiction de la dimension** (*curse of dimensionality*, ou **fléau de la dimension**, ch. 2), une expression de R. Bellman (1957). En classification, la baisse de performance s'appelle aussi le **phénomène de Hughes** (*Hughes phenomenon*, ou *peaking phenomenon*).

Pourquoi ? Une frontière est retenue par les exemples situés de part et d'autre. Dans une région vide, rien ne la retient : des frontières très différentes classent alors aussi bien les exemples d'entraînement, le choix entre elles est arbitraire, et c'est sur les données nouvelles qu'on paie l'erreur. Pour mesurer ce vide, on compte la **densité** d'échantillons. Chaque feature est ramenée à $[0, 1]$, et chaque axe est découpé en $b$ cases.

> ✋ **Arrête-toi — des cases à remplir** — 1 000 exemples, chaque feature découpée en 10 cases. Combien d'exemples par case en moyenne avec 1 feature ? Avec 2, 3, puis 4 features ?
> Écris ta réponse avant de lire la suite.
>
> <details><summary>Réponse</summary>
>
> 100, puis 10, puis 1, puis 0,1 : il y a $10^d$ cases, et chaque feature ajoutée divise la densité par 10. Avec 4 features, neuf cases sur dix sont vides en moyenne.
>
> </details>

En dimension $d$, il y a $b^d$ cases, et $n$ échantillons donnent en moyenne

$$\rho = \frac{n}{b^d} \text{ échantillons par case,} \qquad \text{et il en faut } n = \rho \cdot b^d \text{ pour une densité } \rho.$$

Avec 10 œufs et 5 cases par axe, la densité vaut $\frac{10}{5} = 2$ en dimension 1, $\frac{10}{25} = 0{,}4$ en dimension 2 et $\frac{10}{125} = 0{,}08$ en dimension 3. Dans l'autre sens, garder une densité de 0,5 demande $0{,}5 \times 5^5 \approx 1\ 560$ échantillons en dimension 5, et près de 5 millions en dimension 10. La plupart des cases sont vides, et le classifieur doit décider pour elles sans aucun exemple : il devine.

![Densité de 1 000 échantillons et nombre d'échantillons nécessaires, selon le nombre de features](figures/densite.png)

*À regarder : l'échelle verticale est logarithmique ; une droite qui descend, c'est une division par le même facteur à chaque feature ajoutée.*

> ⚠️ **Piège classique — une densité n'est pas une probabilité** — On lit parfois la densité de 0,08 comme « 8 % de chances qu'une case contienne un échantillon ». Ce n'est pas la même chose : 0,08 est un nombre **moyen** d'échantillons par case, qui peut d'ailleurs dépasser 1, alors qu'une probabilité ne le peut pas. Les deux nombres sont proches ici, mais pas égaux. L'exercice 7.4 calcule la vraie probabilité qu'une case soit vide.

Pourquoi le ML marche-t-il quand même, avec des images de milliers de pixels ? Parce que les vraies données n'occupent qu'une infime partie de l'espace, souvent près d'une « surface » de quelques dimensions : les photos d'un visage qui tourne la tête ne varient presque qu'avec l'angle. P. Domingos parle d'une **bénédiction de la non-uniformité** (*blessing of non-uniformity*, 2012), qu'on appelle aussi **bénédiction de la structure**. C'est l'**hypothèse de la variété** (*manifold hypothesis*). Les 70 000 chiffres manuscrits de MNIST vivent dans un espace de 784 pixels : rien qu'en noir et blanc, il existe $2^{784} \approx 10^{236}$ images possibles, et presque toutes ressemblent à de la neige ; tirées au hasard, elles ne donnent en pratique jamais un chiffre. Là où les données se trouvent, la densité suffit. Malédiction et bénédiction sont des **constats empiriques**, pas des théorèmes ; la chute de la densité, elle, est un simple calcul.

Les parades, que tu retrouveras dans tout le workbook :
- **plus de données**, la plus sûre, qui explique en partie la faim de données du deep learning ;
- **moins de features** : en choisir (sélection de features, ch. 12) ou les résumer (PCA, ch. 12) ;
- la **régularisation** (ch. 9), qui interdit les frontières trop tortueuses ;
- des **modèles qui exploitent la structure**, comme les réseaux convolutifs (ch. 21), qui savent qu'un pixel ressemble à ses voisins ;
- le **savoir du domaine** : mesurer ce qui compte vraiment plutôt que tout ce qui est mesurable.

### 7.6.1 · Bizarreries de la grande dimension

> Fais le 🔮 7.19 du notebook **avant** de lire cette section : elle répond à sa question.

Deux résultats déroutent l'intuition dès que $d$ dépasse 3, et changent des décisions de métier. Ils ne sont pas théoriques : un tableau de 30 colonnes est déjà un nuage de points de $\mathbb{R}^{30}$.

**Les distances se ressemblent.** Répartis uniformément un nombre fixé de points en dimension 1, 2, 3, et ainsi de suite : la distance moyenne entre deux points augmente, lentement, et la distance au plus proche voisin la rattrape. C'est la **concentration des distances** (*distance concentration*) : pour beaucoup de distributions, quand $d$ grandit, l'écart entre la distance au plus proche voisin et la distance au plus lointain devient négligeable devant ces distances elles-mêmes (K. Beyer et coll., 1999). Le « plus proche voisin » n'est alors guère plus proche que les autres points. Les images de MNIST, qui ont de la structure, gardent bien mieux ce contraste (7.20, et 2.25 si tu l'as fait). Les méthodes fondées sur les distances (kNN au ch. 13, k-means, recherche de documents semblables) en souffrent, sauf si les données ont assez de structure. Après 7.20, tu fais glisser $d$ de 1 à 500 et tu regardes l'histogramme des distances se resserrer en un pic.

**Tout est dans l'écorce.** Une boule de rayon $1 - \varepsilon$ a pour volume $(1 - \varepsilon)^d$ fois celui de la boule de rayon 1. La part du volume située dans la « peau » d'épaisseur $\varepsilon$ (en fraction du rayon) vaut donc

$$1 - (1 - \varepsilon)^d.$$

Avec $\varepsilon = 10$ % : $0{,}271$ en dimension 3, $0{,}651$ en dimension 10, $0{,}995$ en dimension 50. En grande dimension, presque tout le volume d'une orange est dans son écorce. Conséquence : des points tirés uniformément dans une boule sont presque tous près de sa surface. De même, les échantillons d'une loi normale en grande dimension sont presque tous loin de son centre, alors que c'est au centre que sa densité est la plus forte : il y a beaucoup plus de volume loin du centre.

![Part du volume d'une boule dans son écorce, selon la dimension, pour trois épaisseurs](figures/ecorce.png)

*À regarder : même une écorce de 1 % du rayon contient la moitié du volume vers la dimension 70.*

À retenir : au-delà de trois features, ne raisonne pas par analogie avec le plan ou l'espace ; **calcule**, ou simule.

<details>
<summary>📚 Pour aller plus loin — la géométrie de la grande dimension : la boule dans le cube, l'hyper-orange (≈ 5 min)</summary>

Belles curiosités, qu'aucune décision de métier n'attend ; ∂ 7.5, ∂ 7.6 et 🎨 7.21, facultatifs, les font calculer et tracer.

**La boule dans le cube.** On place dans un cube la plus grosse boule qui y tienne, et l'on compare leurs volumes. En dimension 1, la « boule » remplit tout le « cube » (un segment) : rapport 1. En 2D, le disque occupe $\frac{\pi}{4} \approx 0{,}785$ du carré ; en 3D, la boule occupe $\frac{\pi}{6} \approx 0{,}524$ du cube. Ensuite, le rapport s'effondre vers 0 : en grande dimension, presque tout le volume du cube est dans ses **coins**.

> 🧮 **Rappel maths — le volume d'une boule en dimension $d$, par récurrence** — La formule générale utilise une fonction spéciale, hors programme. Une récurrence suffit, et on l'admet (elle vient du découpage de la boule en tranches). Le volume $V_d$ de la boule de rayon 1 en dimension $d$ vérifie
> $$V_d = \frac{2\pi}{d} \cdot V_{d-2}, \qquad V_1 = 2 \ (\text{un segment de longueur 2}), \qquad V_2 = \pi \ (\text{le disque}).$$
> *Vérification* : $V_3 = \frac{2\pi}{3} \times 2 = \frac{4\pi}{3}$, le volume connu de la boule. Une boule de rayon $r$ a pour volume $V_d \cdot r^d$. La boule de rayon 1 tient dans le cube de côté 2, de volume $2^d$ : le rapport vaut $\frac{V_d}{2^d}$. ∂ 7.6 suit cette récurrence pas à pas.

**L'hyper-orange.** Une boîte cubique de côté 4 ; dans chacun de ses $2^d$ coins, un ballon de rayon 1 ; au centre, la plus grosse orange possible, qui touche les ballons. Son rayon vaut $r(d) = \sqrt{d} - 1$ (∂ 7.5 le démontre) :

| dimension $d$ | 2 | 3 | 4 | 9 | 10 |
|---|---|---|---|---|---|
| rayon de l'orange | ≈ 0,41 | ≈ 0,73 | 1 | 2 | ≈ 2,16 |

La demi-largeur de la boîte vaut 2 : dès la dimension 10, l'orange en **sort**. On décrit parfois ce paradoxe par une orange « hérissée » qui enverrait des piquants entre les ballons. C'est une mauvaise image : l'orange reste une boule parfaitement ronde. C'est la **boîte** qui défie l'intuition : ses coins s'éloignent du centre comme $\sqrt{d}$, et les ballons, qui y sont logés, s'éloignent avec eux ; le milieu de chaque face, lui, reste à la distance 2 du centre, et aucun ballon ne le protège. L'orange grossit donc en restant ronde et finit par traverser les faces en leur milieu. C'est le **cube** de grande dimension qu'il faudrait dessiner hérissé.

</details>

> 🕰️ **Mise à jour (2026) — la grande dimension aujourd'hui** — **En 2018 :** la grande dimension se résumait à la densité des points et à des curiosités géométriques. · **Aujourd'hui :** c'est le quotidien des **embeddings** (*plongements*), des vecteurs de centaines de coordonnées qui représentent textes, images ou produits (B2). Retrouver les plus proches d'une requête parmi des millions fait la recherche sémantique et le RAG (B4), par une **recherche approchée des plus proches voisins** (HNSW, FAISS), qui ne marche que grâce à la structure des embeddings. · **Faut-il quand même l'apprendre ?** Oui : cela explique qu'on réduise la dimension et qu'on mesure une recherche approchée par son *recall*.
> <details><summary>Détails et sources</summary>
>
> Une recherche exacte comparerait la requête à tous les vecteurs ; la recherche approchée (*approximate nearest neighbor search*) accepte de rater parfois le vrai plus proche voisin pour aller beaucoup plus vite. Les graphes **HNSW** (*Hierarchical Navigable Small World*, Y. Malkov et D. Yashunin) servent d'index dans des bases de données vectorielles et des moteurs de recherche ; **FAISS** (Meta) rassemble ces méthodes d'indexation. Sur des vecteurs uniformes, la concentration des distances rendrait le « plus proche » presque arbitraire. Le *recall* d'une recherche approchée est la part des vrais plus proches voisins retrouvés (le recall du ch. 3). *Sources :* Y. A. Malkov et D. A. Yashunin, « Efficient and robust approximate nearest neighbor search using Hierarchical Navigable Small World graphs », *IEEE TPAMI*, 42 (4), 2020, p. 824-836 ([arXiv:1603.09320](https://arxiv.org/abs/1603.09320)) ; [Wikipédia (en), « Hierarchical navigable small world »](https://en.wikipedia.org/wiki/Hierarchical_navigable_small_world) ; M. Douze et coll., « The Faiss library », *IEEE Transactions on Big Data*, 12 (2), 2026, p. 346-361 ([arXiv:2401.08281](https://arxiv.org/abs/2401.08281)) ; K. Beyer, J. Goldstein, R. Ramakrishnan, U. Shaft, « When Is "Nearest Neighbor" Meaningful? », ICDT 1999 ([DOI 10.1007/3-540-49257-7_15](https://doi.org/10.1007/3-540-49257-7_15)).
>
> </details>

## Les pièges classiques ⚠️ (récapitulatif)

| Piège | Exemple | Ce qu'il faut faire |
|---|---|---|
| confondre multi-classe et multi-étiquette | une softmax pour prédire les genres d'un film | une sortie binaire (sigmoïde) par label |
| garder le seuil de 0,5 sans réfléchir | le même seuil pour un dépistage et pour un filtre anti-spam | $t^\ast = \frac{C_{FP}}{C_{FP} + C_{FN}}$, puis réglage sur la validation |
| comparer des scores OvR comme des probabilités | « 0,9 pour A contre 0,8 pour B : A est sûr à 90 % » | les scores viennent de modèles séparés : les calibrer, ou prendre un modèle multi-classe natif |
| oublier les égalités en OvO | un argmax des votes sans règle explicite | fixer la règle (plus petit indice, ou confiance cumulée) et la documenter |
| lancer k-means sur des features brutes | la masse en grammes écrase la longueur en millimètres | standardiser d'abord |
| choisir $k$ par l'inertie la plus basse | « $k = n$ donne une inertie nulle, c'est parfait » | coude, silhouette, besoin métier |
| se fier à un seul départ de k-means | un minimum local pris pour la solution | k-means++ et plusieurs départs (`n_init`) |
| demander à k-means des formes qu'il ne sait pas faire | des groupes allongés ou enroulés coupés en morceaux | DBSCAN ou HDBSCAN, après avoir regardé les données |
| confondre k-means et kNN | « kNN regroupe les données en k groupes » | k-means est non supervisé ; kNN classe d'après les labels de ses $k$ plus proches voisins (ch. 13) |
| ajouter des features « au cas où » | 500 features pour 300 exemples | sélection, réduction, régularisation, plus de données |
| raisonner en 3D sur des données à 100 dimensions | « le plus proche voisin est forcément proche » | mesurer les distances (7.20) |
| lire une densité comme une probabilité | « 0,08 échantillon par case : 8 % de chances » | une densité est un nombre moyen, elle peut dépasser 1 |

## Liens avec les autres chapitres 🔗

- **0A** : les classes Python (`__init__`, attributs, méthodes) pour écrire `NearestCentroid`, `KMeans` et les méta-estimateurs ; le broadcasting et les réductions par axe pour les distances ; `rng.choice` pour k-means++.
- **0B** : norme, produit scalaire, distance ; le coefficient binomial $\binom{K}{2}$ ; la moyenne, qui minimise la somme des carrés des écarts (0B.24).
- **Ch. 1** : apprentissage supervisé et non supervisé, hyperparamètre, généralisation.
- **Ch. 2** : moyenne, écart-type et z-score (standardiser avant k-means), loi normale (les densités des classes), générateur aléatoire ; la malédiction de la dimension (§2.7, et le contraste des distances sur MNIST de 2.25).
- **Ch. 3** : seuil, precision, recall, calibration ; l'un-contre-tous y servait déjà à calculer des mesures par classe.
- **Ch. 4** : la règle de Bayes donne la probabilité d'une classe en chaque point.
- **Ch. 6** : l'entropie mesure le mélange des labels d'un cluster.
- **Ch. 8** : un jeu de validation pour choisir le seuil et $k$ ; `clone`, qui remplacera `copy.deepcopy` dans les méta-estimateurs.
- **Ch. 9** : une frontière trop tortueuse fait de l'overfitting ; la régularisation, une parade à la dimension.
- **Ch. 10 et 13** : le perceptron, puis les SVM, utilisés avec `multiclass.py` ; le kNN et la malédiction de la dimension (13.15).
- **Ch. 12** : standardisation, sélection de features, PCA, t-SNE et UMAP pour regarder des données en grande dimension.
- **Ch. 17 et suivants** : la softmax, sortie multi-classe des réseaux ; une sigmoïde par label en multi-étiquette.
- **B2 et B4** : les embeddings et la recherche des plus proches voisins dans une base de vecteurs (RAG).
- **MP2** : ton `KMeans` y découpe la Californie en zones.

## Guide de lecture et de travail

**Lecture.** La feuille de route en tête de fiche donne l'ordre. Fais le 🔮 7.12 avant la section « Quand k-means échoue », et le 🔮 7.19 avant la §7.6.1. Les sections marquées ⏩ sont celles du **parcours rapide** : §7.2 à §7.6 de la fiche, sans la §7.1 ni la §7.6.1. Les autres parcours lisent toute la fiche ; l'encadré replié « Pour aller plus loin » sur la géométrie est pour les curieux.

**Travail.** Pour chaque bloc de sections :
1. **Lis** la fiche ; refais les mini-exemples sur papier, et réponds aux ✋ avant d'ouvrir leur réponse.
2. Fais le **quiz** 🧠 correspondant sans la fiche, puis corrige-le avec `05_solutions.md`.
3. Fais les exercices **papier** ✏️ et ∂ dans `mon_travail/ch07_classification/06_mes_reponses.md` ; la partie 0, en fin de notebook, vérifie les réponses chiffrées.
4. Passe au **notebook** (ta copie : `python tools/start_chapter.py 7`) et complète `mylearn/cluster.py` et `mylearn/multiclass.py`.
5. En fin de journée : 10 minutes de **flashcards**, et une ligne dans ton journal.

**Parcours.** Le rapide garde les sections ⏩, tous les quiz et rappels, ✏️ 7.1 et 7.3, 🗣️ 7.8, ⚖️ 7.10, l'entretien, et dans le notebook 7.11 à 7.14, 7.17, 7.18, 7.25, 7.26, 7.28 et 7.29 ; ∂ 7.5, ∂ 7.6 et 🎨 7.21 sont facultatifs pour tous. La liste exacte de chaque parcours est dans `docs/PARCOURS.md`.

## Pour aller plus loin

<details>
<summary>📚 Pour aller plus loin — cinq lectures (≈ 2 min pour choisir)</summary>

- scikit-learn, guide de l'utilisateur : [« Clustering »](https://scikit-learn.org/1.6/modules/clustering.html), avec un tableau qui compare les méthodes et une figure qui les essaie sur des jeux de formes variées ; [« Multiclass and multioutput algorithms »](https://scikit-learn.org/1.6/modules/multiclass.html), pour les stratégies du §7.4.
- Google, [« Présentation du clustering »](https://developers.google.com/machine-learning/clustering?hl=fr), un cours court en français : mesures de similarité, k-means, évaluation, avantages et inconvénients.
- P. Domingos, [« A Few Useful Things to Know About Machine Learning »](https://homes.cs.washington.edu/~pedrod/papers/cacm12.pdf), *Communications of the ACM*, 55 (10), 2012 : douze leçons de métier, dont la malédiction de la dimension et la bénédiction de la non-uniformité.
- B. Carpenter, [« Typical Sets and the Curse of Dimensionality »](https://mc-stan.org/learn-stan/case-studies/curse-dims.html), étude de cas Stan, 2017 : les distances, la boule dans le cube et la « coquille mince » où tombent les tirages d'une loi normale, simulées en R.
- D. Arthur et S. Vassilvitskii, [« k-means++: The Advantages of Careful Seeding »](https://theory.stanford.edu/~sergei/papers/kMeansPP-soda.pdf), *Proceedings of the 18th ACM-SIAM Symposium on Discrete Algorithms* (SODA), 2007 : l'article de k-means++, dont tu programmes la version d'origine en 7.25.

</details>

<details>
<summary>📖 Si tu lis Glassner — chapitre 7 (vol. 1, p. 266-308)</summary>

**Correspondance.** Les numéros de sections de la fiche sont ceux du livre (§7.1 « Why This Chapter Is Here » à §7.6.1 « High Dimensional Weirdness »). Le livre annonce qu'il ne décrit aucun algorithme dans ce chapitre (ils arrivent à son ch. 13) : le centroïde le plus proche, Lloyd, k-means++, la silhouette, DBSCAN et HDBSCAN n'existent que dans la fiche. Ses exemples : les œufs fécondés mirés et leurs trois situations (figures 7.1 à 7.4, la figure des trois situations de la fiche), la carte de probabilité et deux politiques de seuil (figures 7.5 et 7.6, 📈 7.15), les œufs *yolker* et *quitter* (§7.3, 🔨 7.14), un-contre-tous sur cinq classes et les six duels de quatre classes (figures 7.7 à 7.13, ✏️ 7.1 et 7.2), la croissance de groupes étiquetés jusqu'à couvrir le plan (figure 7.14, 🔨 7.14), 200 points en 5 paquets découpés pour k = 2 à 7 (figure 7.16, 🔬 7.29), les frontières arbitraires d'une région vide (figure 7.17), la densité de 10 œufs dans 5 cases par axe (figures 7.18 à 7.24, ✏️ 7.4), la distance moyenne selon la dimension (figure 7.25, 🔮 7.19), la boule dans le cube et l'hyper-orange (figures 7.26 à 7.30, ∂ 7.5, ∂ 7.6, 🎨 7.21), la bénédiction de la structure (figure 7.23). Il cite B. Carpenter (2017) pour l'écorce et T. Strohmer pour la sphère hérissée.

**Le livre, corrigé.**

> ⚠️ **Le livre, corrigé — la légende de la figure 7.5 est inversée** — Au centre de la figure, plus le rouge est vif, plus l'œuf est **probablement fécondé** (et non « non fécondé », comme l'écrit la légende) ; l'image de droite montre la probabilité inverse. Le texte qui précède la figure est juste.

> ⚠️ **Le livre, corrigé — « *weight and volume* »** — §7.3 : pour les deux premières features, lis « poids et longueur ».

> ⚠️ **Le livre, corrigé — « Binary relevance » n'est pas tout à fait un synonyme** — §7.4.1 : le livre range *binary relevance* parmi les noms de l'OvR ; dans la littérature, ce nom désigne la méthode multi-étiquette de base (même entraînement, mais on garde tous les « oui » ; fiche §7.4.1).

> ⚠️ **Le livre, corrigé — deux phrases du §7.4.2** — (1) « *multiclass optimization* » : lis « classification ». (2) Le nombre de duels est comparé à « un peu plus de la moitié » de $K \times K$ : $\frac{K(K-1)}{2}$ est un peu **moins** que $\frac{K^2}{2}$ (quiz Q7).

> ⚠️ **Le livre, corrigé — « Le meilleur k » : selon quel critère ?** — §7.5 : le livre écrit qu'on entraîne « notre réseau » plusieurs fois (il s'agit de k-means) et ne dit pas comment juger chaque $k$ ; l'inertie seule ne marche pas (⚠️ Piège de la fiche, « Combien de clusters ? »).

> ⚠️ **Le livre, corrigé — une densité n'est pas une probabilité** — §7.6 : le livre traduit la densité de 0,08 par « 8 % de chances qu'une petite case contienne un échantillon » (⚠️ Piège de la §7.6 ; ✏️ 7.4 h).

> ⚠️ **Le livre, corrigé — que montre la figure 7.25 ?** — Sa légende parle de la distance au **plus proche voisin**, la phrase qui la précède de la **distance moyenne entre deux points** ; ses valeurs (environ 0,33 en dimension 1, 0,52 en dimension 2) sont celles de la seconde. Les deux quantités n'évoluent pas de la même façon : 7.19 et 7.20 te les font mesurer.

> ⚠️ **Le livre, corrigé — les points de la figure 7.27** — Ils sont en dessous des valeurs exactes : un peu en 2D (vers 0,75 au lieu de $\frac{\pi}{4} \approx 0{,}785$), nettement dès la dimension 3 (vers 0,47 au lieu de $\frac{\pi}{6} \approx 0{,}524$) ; 🎨 7.21 trace les valeurs exactes.

> ⚠️ **Le livre, corrigé — l'hyper-orange** — §7.6.1 : « *in 9 directions* » se lit « en dimension 9 » ; et la « sphère hérissée » que le livre reprend est une mauvaise image (encadré replié « Pour aller plus loin » de la §7.6.1) : les notes de T. Strohmer, qu'il cite, dessinent d'ailleurs hérissé le **cube** de grande dimension, non la boule.

**Coquilles et renvois.** Voir `annexes/errata_livre.md#ch7`.

</details>
