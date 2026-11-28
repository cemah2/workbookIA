# 15 · scikit-learn — fiche de cours

> **Ce que tu sauras faire.** Te servir de scikit-learn comme un professionnel : l'interface commune des estimateurs (`fit`, `predict`, `decision_function`, `predict_proba`, `transform`), puis ce qui est vraiment nouveau après quatorze chapitres de `mylearn` : **composer** (`Pipeline`, `ColumnTransformer`) sans fuite, **régler** (validation croisée, recherche en grille ou au hasard, lecture de `cv_results_`), **décider** (seuil, calibration, classes déséquilibrées) et **livrer** (un pipeline sauvegardé avec ses versions), en lisant la documentation de ta version pour moderniser du code ancien.

| | |
|---|---|
| **Livre** | vol. 1, ch. 15 « Scikit-learn », p. 563-654 (§15.1 à §15.12) ; annexe repliée en fin de fiche |
| **Temps total estimé** | ≈ 15,5 h : la fiche ≈ 1 h 10 (ses ✋ et ses mini-exemples compris), exercices ≈ 13,7 h, 18 flashcards ≈ 0,6 h ; lecture d'origine facultative (annexe en fin de fiche) ; parcours rapide ≈ 9 h |
| **Prérequis** | 0A (classes Python et héritage, `class A(B)`) · ch. 3 (precision, recall, calibration) · ch. 7 (k-means, silhouette) · ch. 8 (validation croisée, stratification, fuite, `clone`) · ch. 9 (Ridge, features polynomiales) · ch. 12 (transformateurs, règle d'or, PCA, `Pipeline`) · ch. 13 (régression logistique, sigmoïde, SVM) · ch. 14 (ensembles, coefficient binomial) |
| **Fichiers du chapitre** | `02_exercices.md` (quiz, rappels, papier, réflexion, entretien) · `03_notebook.ipynb` · `04_indices.md` · `05_solutions.md` et `05_solutions.ipynb` · `06_mes_reponses.md` · `flashcards.csv` |
| **mylearn** | aucun module nouveau : c'est le chapitre de la bibliothèque. Tu y compares ta librairie à scikit-learn, et tu répares dans le notebook (jamais dans `mylearn`, qui reste sans scikit-learn) un adaptateur qui fait accepter un de tes estimateurs par `cross_val_score` (🐛 15.29) |

## Feuille de route

**Objectif en une phrase :** savoir où se fait chaque `fit` quand on enchaîne, évalue et règle des modèles avec scikit-learn, et le prouver par le code. **Temps :** ≈ 15,5 h, soit 6 séances de 2 h 30 ; parcours rapide ≈ 9 h.

1. ☐ **Lis** §15.1 à §15.4 → quiz Q1 à Q5 → papier ✏️ 15.2 → **notebook** : la mise en bouche, puis la partie A (15.9 à 15.12 : un estimateur, ses trois sorties, les datasets, le code de 2018).
2. ☐ **Lis** §15.5 et §15.6 → quiz Q6 à Q9, rappel R1 → papier ✏️ 15.3 → notebook partie B (15.13 à 15.16, facultatifs sauf 15.14 : ce que tu as déjà codé, côté scikit-learn).
3. ☐ **Lis** §15.9 à §15.9.4 (regarde la figure **avant** les encadrés 🧮) → quiz Q10, rappel R3 → papier ✏️ 15.1, estimation 🧮 15.5 → notebook partie C jusqu'à 15.21.
4. ☐ **Lis** §15.9.5 à §15.12 (le GIF **avant** le texte du §15.9.7) → quiz Q11 et Q12, rappel R2, oral 🗣️ 15.6, cas ⚖️ 15.7 → papier ✏️ 15.4 → notebook fin de la partie C (15.22 à 15.24).
5. ☐ **Lis** §15.13 à §15.16 et le bilan → lecture 📄 15.8 → notebook partie D (15.25 à 15.31), puis la **partie 0** en fin de notebook : reporte tes réponses courtes.
6. ☐ **Entretien** 15.E1 à 15.E5 à voix haute, une minute chacune, puis les **flashcards** (10 min par jour jusqu'au checkpoint).

Si tu bloques : règle des 15 minutes, puis `04_indices.md`, un niveau à la fois. Les encadrés repliés sont facultatifs.

<details>
<summary>Quel exercice pour quelle section (tableau de correspondance)</summary>

| Section | Quiz 🧠 et rappels 🔁 | Papier ✏️ et réflexion | Notebook | Entretien 💼 |
|---|---|---|---|---|
| 15.1 à 15.3 Pourquoi, la pile, les conventions | Q1, Q2 | 15.8 | 15.9, 15.12, 15.27 | |
| 15.4 Les estimateurs | Q3, Q4, Q5 | 15.2, 15.8 | 15.9, 15.10, 15.12, 15.29 | E4 |
| 15.5 Clustering, PCA, ensembles | Q6, Q8, Q9, R1 | | 15.13, 15.15, 15.16 (facultatifs), 15.27 | |
| 15.6 Les transformateurs | Q7 | 15.3 | 15.14, 15.28 | E1 |
| 15.9.1 La validation croisée | Q10, R3 | | 15.17 | |
| 15.9.2 à 15.9.4 Les recherches | Q10 | 15.1, 15.5 | 15.18, 15.19, 15.20, 15.23 | E2 |
| 15.9.5 à 15.9.7 Les pipelines | Q11, R2 | 15.1, 15.4, 15.6 | 15.21, 15.22, 15.24 | E3 |
| 15.10 à 15.12 Datasets, découpage | Q12 | 15.7 | 15.11 | |
| 15.13 Les données hétérogènes | | | 15.28, 15.31 | E3 |
| 15.14 Seuil, calibration, déséquilibre | | | 15.25, 15.26 | E4 |
| 15.15 et 15.16 Sauvegarder, brancher | | | 15.29, 15.30 | E5 |

</details>

<details>
<summary>Lire les formules</summary>

$\mathbf{X}$ est la matrice des données, de forme $(n, p)$ : $n$ exemples (des lignes), $p$ features (des colonnes) ; $y$ est le vecteur des labels ou des cibles. Pour un classifieur, $s(\mathbf{x})$ est le **score** que renvoie `decision_function`, $\sigma$ la sigmoïde (ch. 13) et $\hat p$ une probabilité estimée. Pour une recherche d'hyperparamètres, $n_h$ est le nombre de valeurs essayées pour l'hyperparamètre $h$, $k$ le nombre de folds, $n_{\text{iter}}$ le nombre d'essais d'une recherche au hasard et $q$ la part de l'espace des réglages que l'on juge « bonne ». Pour les features polynomiales, $d$ est le **degré** (comme au ch. 9) et $\binom{p + d}{d}$ un coefficient binomial (ch. 14). $C_{FP}$ et $C_{FN}$ sont les coûts d'un faux positif et d'un faux négatif (ch. 3).

</details>

## Objectifs d'apprentissage

À la fin du chapitre, tu sais :
- **utiliser** l'interface commune de scikit-learn : estimateurs, transformateurs, prédicteurs, hyperparamètres au constructeur, attributs appris suffixés par `_` ;
- **choisir** entre `predict`, `decision_function` et `predict_proba`, et **interpréter** leurs sorties (formes, sigmoïde, softmax, seuil) ;
- **construire** des `Pipeline` et des `ColumnTransformer` pour des données hétérogènes, sans fuite ;
- **rechercher** des hyperparamètres en grille et au hasard, **estimer** le coût d'une recherche et **lire** `cv_results_` ;
- **moderniser** du code scikit-learn ancien en lisant la documentation et les avertissements de dépréciation ;
- **comparer** tes propres implémentations à la bibliothèque, résultats et temps de calcul ;
- **sauvegarder** et recharger un modèle entraîné de façon reproductible, avec ses versions.

> 🎯 **Où tu vas t'en servir**
> - **Mini-projet :** MP3.3 met la préparation d'*Adult* dans un `ColumnTransformer` et un `Pipeline` (ton 15.28) ; MP3.5 règle le gradient boosting par une recherche au hasard (15.19) ; MP3.6 choisit le seuil sur les prédictions hors fold (15.25) ; MP3.8 sauvegarde le pipeline avec ses versions (15.30).
> - **Entretien :** « pourquoi jamais `fit` sur le test ? » (💼 15.E1), « grille, hasard ou bayésien ? » (15.E2), « des colonnes numériques et catégorielles : comment prépares-tu ? » (15.E3), « 0,8 veut-il dire 80 % ? » (15.E4), « comment livres-tu ce modèle ? » (15.E5).
> - **Métier :** presque tout projet de données tabulaires est un pipeline scikit-learn ; les recruteurs testent rarement la syntaxe, ils testent les réflexes : où se fait le `fit`, pourquoi un pipeline, quel seuil, comment rejouer un résultat six mois plus tard.
> - **Ce que tu sauras montrer :** un pipeline qui part d'un fichier brut, réglé par une recherche évaluée en validation croisée imbriquée, sauvegardé et rechargé avec ses versions.
> - **Si tu n'as que 20 minutes ce soir :** ✏️ 15.1, 🔮 15.10, les dix premières flashcards.

## L'essentiel en 10 lignes

1. scikit-learn rassemble des centaines d'outils de machine learning **classique** derrière une **interface commune** : on crée un objet avec ses **hyperparamètres**, on l'entraîne avec `fit`, puis on l'utilise avec `predict` ou `transform`. Il ne sert pas à entraîner de grands réseaux de neurones (ce sera PyTorch, à partir du ch. 20).
2. Les données sont une matrice `X` à **deux dimensions** `(n_samples, n_features)`, même pour une seule feature ou un seul exemple ; `y` est un vecteur. `fit` renvoie l'objet lui-même ; ce qu'il apprend est rangé dans des attributs qui finissent par `_` (`coef_`, `cluster_centers_`).
3. Un classifieur a trois sorties : `predict` (une classe), `decision_function` (un **score** sans borne) et `predict_proba` (des **probabilités** qui somment à 1) ; certains classifieurs n'ont pas les deux dernières.
4. Un **transformateur** apprend sa transformation avec `fit` sur l'**entraînement** seul, puis l'applique avec `transform` à toute donnée ; `inverse_transform` revient en arrière, **quand il existe**.
5. Un **ensemble** ou un **pipeline** est lui-même un estimateur : il s'entraîne et prédit comme les autres, et peut entrer dans une recherche d'hyperparamètres.
6. `cross_val_score` et `cross_validate` font la validation croisée ; `KFold` et `StratifiedKFold` décident des folds ; les estimateurs `...CV` choisissent un hyperparamètre par validation croisée **pendant** `fit`.
7. `GridSearchCV` essaie **toutes** les combinaisons d'une grille, `RandomizedSearchCV` un nombre fixé de combinaisons **tirées au hasard** ; la meilleure est réentraînée sur tout l'entraînement (`best_estimator_`, `best_params_`, `cv_results_`).
8. Le coût d'une grille est le **produit** des nombres de valeurs, fois le nombre de folds ; quand peu d'hyperparamètres comptent, la recherche **au hasard** trouve d'aussi bons réglages pour bien moins cher.
9. Un **`Pipeline`** enchaîne des transformateurs et un modèle final (figure ci-dessous) ; dans une validation croisée, il **réapprend chaque transformation dans chaque fold**, ce qui empêche la fuite. Ses hyperparamètres se nomment `étape__paramètre`.
10. Le seuil de décision est un **choix de coût**, pas un dogme à 0,5 ; un modèle se sauvegarde **entier**, avec les **versions** des bibliothèques qui l'ont produit ; le code ancien se modernise en lisant la documentation **de ta version**.

![Anatomie d'un Pipeline PolynomialFeatures, StandardScaler, RidgeClassifier : la rangée fit appelle fit_transform, fit_transform puis fit ; la rangée predict appelle transform, transform puis predict ; sous chaque étape, son nom et une clé de grille comme poly__degree ou ridge__alpha](figures/pipeline_anatomie.png)

*À regarder : la carte du chapitre. `fit` n'appelle `fit` qu'une fois par étape, à l'entraînement ; `predict` ne fait que des `transform`, puis la prédiction ; et chaque clé de grille se lit « étape, deux tirets bas, paramètre ».*

## 15.1 · Pourquoi ce chapitre ?

Faut-il écrire soi-même ses algorithmes ou prendre une bibliothèque ? Coder instruit, mais coûte cher et détourne vers la programmation ; une bibliothèque mûre est relue, testée et rapide. Le workbook a fait les deux, dans cet ordre : tu as écrit dans `mylearn` le k-means, la validation croisée, Ridge, les transformateurs, les arbres et les ensembles ; tu sais donc ce que cache chaque appel de scikit-learn. Ce chapitre te fait passer de l'autre côté : **lire la documentation**, enchaîner les outils sans fuite, et comparer ta librairie à la bibliothèque (🔬 13.35 l'a fait pour les classifieurs ; 📦 15.27 compare six familles de modèles sur les mêmes folds).

Le workbook utilise la version **1.6.1** de scikit-learn, celle de Google Colab (BIBLE §21) ; la dernière publiée est la 1.9.1 (septembre 2026). L'interface `fit`/`predict`/`transform` n'a pas bougé depuis 2017, mais des défauts ont changé (encadré 🕰️ du §15.3), et 🐛 15.12 te fait réparer un programme écrit pour la version 0.19.

> 💼 **En entreprise** — Presque tout projet de données tabulaires commence par scikit-learn : nettoyage et encodage dans un pipeline, une baseline (régression linéaire ou logistique), une validation croisée, quelques modèles plus forts (forêt, gradient boosting), une recherche d'hyperparamètres, puis la sauvegarde du meilleur pipeline. Les questions 💼 15.E1 à 15.E5 portent sur ces réflexes.

## 15.2 · scikit-learn, NumPy et SciPy ⏩

scikit-learn est écrit en Python, et ses calculs s'appuient sur **NumPy** (les tableaux, l'algèbre linéaire) et sur **SciPy** (matrices creuses, optimisation, statistiques), avec des parties critiques compilées (Cython) pour aller vite. Ce qu'elle **est** : une bibliothèque de machine learning classique, sur des données qui tiennent en mémoire, avec une interface unique pour l'apprentissage supervisé, non supervisé, la préparation des données, l'évaluation et le réglage. Ce qu'elle **n'est pas** : un framework de deep learning. Elle a bien un petit réseau (`MLPClassifier`, en boîte noire au ch. 1), sans GPU ni architectures modernes.

La bibliothèque a été présentée par Pedregosa et coll. (*JMLR*, 2011), et sa conception par Buitinck et coll. (2013), un article que tu lis en 📄 15.8. Ses principes : une interface **cohérente** pour tous les objets, des objets **inspectables** (hyperparamètres et résultats sont des attributs publics), des données en tableaux NumPy plutôt qu'en classes à elle, des objets qui se **composent** (pipelines, méta-estimateurs) et des **valeurs par défaut raisonnables**.

## 15.3 · Conventions : importer, lire la documentation, suivre les dépréciations ⏩

**Importer.** Le paquet s'installe sous le nom `scikit-learn` mais s'importe sous le nom `sklearn`, et ses outils sont rangés en **modules** (`sklearn.linear_model`, `sklearn.preprocessing`, `sklearn.model_selection`…). On importe le module pendant qu'on explore, la classe une fois le code stabilisé :

```python
import numpy as np
from sklearn import linear_model            # le module : linear_model.Ridge()
from sklearn.linear_model import Ridge      # ou la classe seule : Ridge()

rng = np.random.default_rng(42)             # un générateur, plutôt que np.random.seed(42) (0A)
```

**Lire la documentation.** Pour chaque outil, la **référence de l'API** donne sa signature, ses paramètres avec leur valeur par défaut, ses attributs après `fit`, ses méthodes, et des notes de version (« *Added in version* », « *Changed in version* », « *Deprecated since version* »). Le **guide utilisateur** explique les méthodes, et la **galerie d'exemples** montre du code complet. Regarde chaque outil la première fois que tu le croises, puis reviens-y, plutôt que de tout mémoriser ; mais lis la documentation **de ta version** : `scikit-learn.org/stable/` suit la dernière (1.9 en 2026), Colab a la 1.6 (`scikit-learn.org/1.6/`). `sklearn.__version__` donne la version installée, et `sklearn.show_versions()` celles de toutes les dépendances, à coller dans tout rapport de bug.

**Suivre les dépréciations.** scikit-learn ne retire pas un paramètre du jour au lendemain. Il le **déprécie** d'abord : pendant deux versions (en général), il marche encore, mais chaque usage affiche un avertissement (`FutureWarning` ou `DeprecationWarning`) qui dit ce qui va disparaître, quand, et souvent par quoi le remplacer ; ensuite seulement, il est retiré, et le vieux code plante (`TypeError: ... got an unexpected keyword argument`, `ImportError`). Un avertissement de dépréciation est donc une **information**, pas un bruit à masquer. Le plus dangereux n'est d'ailleurs pas le code qui plante, mais celui qui tourne et rend un autre résultat parce qu'un **défaut** a changé :

> 🕰️ **Mise à jour (2026) — les défauts qui changent un résultat** — **En 2018 :** (version 0.19) `GridSearchCV` faisait 3 folds et calculait toujours les scores d'entraînement ; `KMeans` lançait 10 initialisations ; `LogisticRegression` utilisait `liblinear` en un-contre-tous ; `Ridge(normalize=True)` mettait les features à l'échelle. · **Aujourd'hui :** 5 folds (0.22) et `return_train_score=False` (0.21) ; `n_init="auto"`, une seule initialisation k-means++ (1.4) ; `lbfgs` et une vraie softmax à plusieurs classes (0.22) ; `normalize` retiré (1.2) : un scaler dans le pipeline. · **Faut-il quand même l'apprendre ?** Oui : écris les arguments qui comptent (`cv=5`, `n_init=10`) au lieu de compter sur un défaut. · *Sources :* notes de version [0.21](https://scikit-learn.org/1.6/whats_new/v0.21.html), [0.22](https://scikit-learn.org/1.6/whats_new/v0.22.html), [1.2](https://scikit-learn.org/1.6/whats_new/v1.2.html), [1.4](https://scikit-learn.org/1.6/whats_new/v1.4.html).

## 15.4 · Les estimateurs ⏩

Le mot **estimateur** désigne, dans scikit-learn, tout objet qui apprend quelque chose à partir de données avec une méthode `fit` : un modèle supervisé, mais aussi un k-means ou un scaler. Selon ce qu'il sait faire ensuite, un estimateur est aussi un **prédicteur** (`predict`, et souvent `score`), un **transformateur** (`transform`) ou les deux. Un **méta-estimateur** en contient d'autres : un pipeline, une recherche d'hyperparamètres, un ensemble. Toute la force de la bibliothèque vient de là : comme tous suivent la même interface, n'importe quel modèle entre dans n'importe quelle validation croisée ou recherche. 📦 15.9 te fait suivre les trois étapes sur une droite de `Ridge` ajustée à un sinus bruité.

### 15.4.1 · Créer un estimateur : les hyperparamètres ⏩

On crée l'objet en lui donnant ses **hyperparamètres**, et rien d'autre : `model = Ridge(alpha=1.0)`. Le constructeur ne voit aucune donnée et n'apprend rien ; il range les arguments, sous le même nom, dans des attributs (`model.alpha`). Un argument qu'on ne donne pas prend sa valeur par défaut, souvent une bonne baseline. `get_params()` renvoie un dictionnaire `{nom: valeur}`, `set_params(alpha=10.0)` les modifie sans recréer l'objet : c'est par elles que les outils de scikit-learn manipulent les modèles (§15.9.3).

### 15.4.2 · Apprendre avec fit ⏩

`model.fit(X, y)` apprend à partir des exemples. `X` est un tableau à deux dimensions, de forme `(n_samples, n_features)` : une ligne par exemple, une colonne par feature, **même s'il n'y a qu'une feature** : `x.reshape(-1, 1)` (le `-1` laisse NumPy calculer le nombre de lignes) ou, pour une colonne d'un DataFrame, `df[["x"]]` (deux paires de crochets : un DataFrame, pas une Series). `y` est un vecteur de forme `(n_samples,)`.

`fit` range ce qu'il apprend dans des **attributs suffixés par un tiret bas** : `coef_` et `intercept_` pour une droite, `classes_` pour un classifieur, `n_features_in_` et, si `X` était un DataFrame, `feature_names_in_`. Avant `fit`, ces attributs n'existent pas (`AttributeError`), et `predict` lève `NotFittedError`. `fit` **renvoie l'objet lui-même**, ce qui permet d'enchaîner `Ridge().fit(X, y).predict(X_new)`. Un second appel à `fit` **repart de zéro** avec les nouvelles données (sauf pour les rares estimateurs qui ont `warm_start` ou `partial_fit`).

> 🔗 **Lien avec le ch. 8 et ta librairie** — Tes classes de `mylearn` suivent ces conventions depuis le ch. 7 : `__init__` ne fait que ranger, `fit` renvoie `self`, les attributs appris finissent par `_`. Ton `clone` du ch. 8 relisait les hyperparamètres dans `vars()` ; celui de scikit-learn les lit avec `get_params()`.

### 15.4.3 · Prédire avec predict ⏩

`model.predict(X_new)` renvoie un tableau d'une valeur par ligne de `X_new` : un nombre pour un régresseur, une classe pour un classifieur. `X_new` doit avoir **deux dimensions** et le même nombre de colonnes que `X` : un nombre seul lève `ValueError: Expected 2D array, got scalar array instead`, et le message propose `reshape(-1, 1)` (une feature) ou `reshape(1, -1)` (un seul exemple).

```python
# En 2018 :        y_left = ridge.predict(x_left)              (un nombre seul)
ends = np.array([[x_left], [x_right]])      # deux exemples d'une feature : forme (2, 1)
y_left, y_right = ridge.predict(ends)
```

Un régresseur et un classifieur ont aussi `score(X, y)` : le $R^2$ pour un régresseur, l'**accuracy** pour un classifieur. Pour une autre mesure, on passe par `sklearn.metrics` (ch. 3) ou par l'argument `scoring` des outils de validation (§15.9.1).

### 15.4.4 · decision_function et predict_proba ⏩

Un classifieur sait souvent dire plus que « la classe 2 ».

> ✋ **Arrête-toi — le signe d'un score** — Une régression logistique à deux classes donne le score −2 à un exemple. Quelle classe prédit-elle, et sa probabilité de la classe `classes_[1]` est-elle au-dessus ou au-dessous de 0,5 ?
> Écris ta réponse avant de lire la suite.
>
> <details><summary>Réponse</summary>
>
> `classes_[0]`, et au-dessous : un score négatif tombe du côté de `classes_[0]`, et $\sigma(-2) = 1/(1 + e^{2}) \approx 0{,}12$. Le score 0 est la frontière, la probabilité 0,5.
>
> </details>

Avec $n$ exemples et $K$ classes, les trois méthodes renvoient :

| méthode | ce qu'elle renvoie | forme, 2 classes | forme, $K > 2$ classes |
|---|---|---|---|
| `predict(X)` | la classe prédite (un élément de `classes_`) | `(n,)` | `(n,)` |
| `decision_function(X)` | un **score** sans borne : plus il est grand, plus le modèle penche vers la classe | `(n,)` : **un seul** score, celui de la classe `classes_[1]` | `(n, K)` : un score par classe |
| `predict_proba(X)` | des **probabilités** estimées, dans $[0, 1]$, qui somment à 1 sur chaque ligne | `(n, 2)` | `(n, K)` |

À deux classes, `predict` renvoie `classes_[1]` quand le score est **strictement positif**, et `classes_[0]` sinon ; avec plus de classes, la classe du plus grand score. Un code qui lit `decision_function(X)[:, 1]` plante donc sur un problème binaire. Pour une régression logistique, la probabilité de `classes_[1]` est la sigmoïde du score (figure et encadré), qui est un **log-odds** (ch. 13).

![(a) Le score decision_function d'une régression logistique en fonction de la feature x : une droite sans borne, dont le signe donne la classe prédite ; (b) predict_proba, la sigmoïde du même score, avec les exemples d'entraînement des deux classes : le seuil 0,5 tombe au même x que le score nul](figures/sorties_classifieur.png)

*À regarder : la ligne verticale tiretée est au même endroit dans les deux panneaux : score nul à gauche, probabilité 0,5 à droite.*

> 🧮 **Rappel maths — de decision_function à predict_proba : sigmoïde et softmax** — Pour une régression logistique à deux classes, la probabilité de la classe `classes_[1]` vaut
> $$\hat p = \sigma(s) = \frac{1}{1 + e^{-s}}, \qquad\text{et inversement}\qquad s = \ln\frac{\hat p}{1 - \hat p}\ \ (\text{le logit}).$$
> $\sigma(0) = 0{,}5$, $\sigma(-s) = 1 - \sigma(s)$, et $\sigma$ croît. Avec $K$ classes, la régression logistique multinomiale donne un score $s_k$ par classe et les probabilités par le **softmax** :
> $$\hat p_k = \frac{e^{s_k}}{\sum_{j=1}^{K} e^{s_j}}.$$
> Ajouter la même constante à tous les scores ne change aucune probabilité (elle se simplifie dans la fraction). *Mini-exemple :* un score de 1 donne $\sigma(1) \approx 0{,}731$, et un score de 3 environ $0{,}953$ ; une probabilité de 0,75 correspond au score $\ln 3 \approx 1{,}099$. Avec trois classes de scores $(1 ;\ 0 ;\ 0)$, la première a la probabilité $e/(e + 2) \approx 0{,}576$. En SciPy : `scipy.special.expit` et `scipy.special.softmax`.

**Tous les classifieurs n'ont pas ces méthodes.** `RidgeClassifier` a un `decision_function` mais pas de `predict_proba` (son score n'a pas de lecture probabiliste) ; un arbre ou une forêt ont `predict_proba` (des proportions de classes dans les feuilles) mais pas de `decision_function` ; un `SVC` a un `decision_function`, et un `predict_proba` seulement avec `probability=True`, obtenu par une calibration interne coûteuse (une validation croisée de plus), que la documentation prévient pouvoir **contredire** `predict` près de la frontière. Même quand `predict_proba` existe, ses valeurs ne sont pas forcément **calibrées** (ch. 3, §15.14). Et un score n'est jamais une probabilité par lui-même : seul un modèle probabiliste, comme la régression logistique, relie les deux.

## 15.5 · Clustering, PCA, ensembles : ce que tu as déjà codé

Tu as écrit le k-means au ch. 7, la PCA au ch. 12 et les ensembles au ch. 14. Dans scikit-learn, ce sont des estimateurs comme les autres : tout ce qu'il faut savoir tient dans le tableau, puis trois pièges.

| ce que tu as codé | l'objet scikit-learn | à la création | les attributs à lire après `fit` |
|---|---|---|---|
| k-means (ch. 7) | `sklearn.cluster.KMeans` | `n_clusters` (8 par défaut), `n_init`, `random_state` ; pas le nombre de features, que `fit` lit dans `X` | `cluster_centers_`, `labels_` (le cluster de chaque exemple d'entraînement), `inertia_` ; `predict(X_new)` : le centre le plus proche |
| silhouette (ch. 7) | `sklearn.metrics.silhouette_score(X, labels)` | | un nombre entre −1 et 1, à comparer d'un $k$ à l'autre |
| clustering par densité (ch. 7) | `DBSCAN`, `HDBSCAN` (1.3) | `eps`, `min_samples` | `labels_`, avec −1 pour les points isolés ; pas de `predict` |
| PCA (ch. 12) | `sklearn.decomposition.PCA` | `n_components`, `whiten` | `components_` (une direction par ligne), `explained_variance_ratio_` ; `transform`, `inverse_transform` |
| forêt aléatoire (ch. 14) | `sklearn.ensemble.RandomForestClassifier` | `n_estimators`, `max_features`, `oob_score` | `estimators_`, `feature_importances_`, `oob_score_` |
| AdaBoost (ch. 14) | `sklearn.ensemble.AdaBoostClassifier` | `estimator` (une souche par défaut, `DecisionTreeClassifier(max_depth=1)`), `n_estimators` | `estimators_`, `estimator_weights_` |
| gradient boosting (ch. 14) | `HistGradientBoostingClassifier` | `learning_rate`, `max_iter`, `early_stopping` | `n_iter_` (les arbres gardés) |

> ⚠️ **Piège classique — choisir $k$ par l'inertie** — L'inertie $\sum_i \lVert \mathbf{x}_i - \boldsymbol{\mu}_{c(i)} \rVert^2$ baisse (en général) quand $k$ augmente : la plus petite ne choisit rien. On cherche un coude, ou l'on compare la silhouette moyenne, ou l'on part du besoin métier. Et k-means suppose des groupes ronds : sur des cercles emboîtés, il coupe chaque cercle en deux, là où DBSCAN et le clustering hiérarchique en liaison simple (`AgglomerativeClustering(linkage="single")`) les retrouvent (figure).

![Trois clusterings des mêmes deux cercles emboîtés : KMeans avec deux clusters coupe chaque cercle en deux moitiés ; DBSCAN avec eps = 0,2 et AgglomerativeClustering en liaison simple retrouvent les deux cercles](figures/clustering.png)

*À regarder : les croix noires de k-means sont au centre de chaque moitié ; les deux autres méthodes suivent les cercles, parce qu'elles regardent les voisins et non un centre.*

> ⚠️ **Piège classique — la PCA ne choisit pas des features** — Elle ne garde **aucune** feature d'origine : elle construit de **nouvelles** features, des combinaisons linéaires de toutes les features centrées (les lignes de `components_`), sans regarder `y`. Retirer des features d'origine, c'est la sélection de features (`SelectKBest`, ch. 12). Le blanchiment (`whiten=True`) ne change ni les directions ni la projection : il **divise** chaque composante par son écart-type, pour une variance de 1 sur l'entraînement ; il aide parfois le modèle suivant (un SVM RBF, un k-means).

> ⚠️ **Piège classique — `n_estimators` n'est qu'un maximum** — AdaBoost s'arrête dès qu'un membre classe parfaitement l'entraînement, ou qu'un membre ne fait pas mieux que le hasard (la règle de SAMME, ch. 14) : compte `len(model.estimators_)` avant de parler d'un ensemble de 50. Et AdaBoost ne fait pas voter ses membres à égalité : il **pondère** chacun par son poids $\alpha_m$. Le modèle de base s'appelle `estimator` (`base_estimator` est retiré depuis la version 1.4 : `TypeError`), et l'argument `algorithm` est déprécié en 1.6.

Les trois exercices du notebook qui refont ces visites (15.13, 15.15, 15.16) sont **facultatifs** : fais-les si tu veux revoir un chapitre par la bibliothèque. 📦 15.27, lui, compare six familles sur les mêmes folds.

## 15.6 · Les transformateurs ⏩

Un **transformateur** modifie les données : mise à l'échelle, encodage, imputation, réduction de dimension, features nouvelles. La règle d'or du ch. 12 : la transformation s'**apprend** sur l'entraînement, puis s'**applique** telle quelle à toute autre donnée (validation, test, production). L'interface la sépare en méthodes :
- `fit(X_train)` calcule les paramètres de la transformation (pour un `MinMaxScaler`, le minimum et le maximum de chaque feature) et les range dans `data_min_`, `data_max_`… ;
- `transform(X)` applique la transformation apprise, à n'importe quelles données ;
- `fit_transform(X_train)` fait les deux d'un coup, **sur l'entraînement seulement**.

> ✋ **Arrête-toi — une valeur de test hors de l'étendue** — Un `MinMaxScaler` est appris sur une feature qui va de 10 à 30 à l'entraînement. Que devient une valeur de test de 40 ?
> Écris ta réponse avant de lire la suite.
>
> <details><summary>Réponse</summary>
>
> $(40 - 10)/(30 - 10) = 1{,}5$ : elle sort de $[0, 1]$, et c'est normal. La transformation est celle de l'entraînement, pas une remise à l'échelle de chaque nouveau paquet.
>
> </details>

Sur l'entraînement, chaque feature arrive exactement dans $[0, 1]$ ; des données de test plus étendues sur une feature et plus resserrées sur l'autre sortent de la boîte d'un côté et n'en occupent qu'une bande de l'autre (figure). Si un modèle ne supporte vraiment pas de valeurs hors de $[0, 1]$, `MinMaxScaler(clip=True)` les ramène aux bords.

![(a) Des points d'entraînement et de test, avec le cadre de l'étendue de l'entraînement ; (b) les mêmes points après un MinMaxScaler appris sur l'entraînement : l'entraînement remplit exactement le carré unité, le test en déborde sur la première feature et n'en occupe qu'une bande sur la seconde](figures/scaler_test.png)

*À regarder : en (b), les ronds bleus remplissent le carré tireté, les triangles orange en sortent à gauche et à droite.*

> 🧮 **Rappel maths — la mise à l'échelle min-max et son inverse** — Pour une feature de minimum $m$ et de maximum $M$ sur l'entraînement,
> $$x' = \frac{x - m}{M - m}, \qquad x = m + (M - m)\, x'.$$
> Les deux formules sont **affines** (une multiplication et une addition) : elles transforment une droite en une droite, et l'on peut donc ramener une droite dans l'espace d'origine en ramenant **deux** de ses points. *Mini-exemple :* une feature de 2 à 6 à l'entraînement ; une valeur de test de 0 devient $(0 - 2)/4 = -0{,}5$, et la valeur transformée 0,4 redevient $2 + 4 \times 0{,}4 = 3{,}6$.

**Les sorties d'un transformateur.** Par défaut, `transform` renvoie un tableau NumPy, même si l'on a donné un DataFrame : on perd le nom des colonnes. Depuis la version 1.2, `set_output(transform="pandas")` lui fait rendre un DataFrame (et `sklearn.set_config(transform_output="pandas")` le fait pour tous) ; `get_feature_names_out()` donne le nom des colonnes produites. Le modèle qui suivra dit dans sa documentation ce qu'il attend : choisis la transformation d'après lui.

### 15.6.1 · Revenir en arrière : inverse_transform

Les prédictions d'un modèle entraîné sur des données transformées sont exprimées dans l'**espace transformé**. Si l'on met à l'échelle les deux coordonnées de points du plan et qu'on ajuste une droite aux points transformés, il faut repasser ses deux extrémités par `inverse_transform` pour la tracer sur les données d'origine : tracée telle quelle, elle tombe complètement à côté. ✏️ 15.3 te fait faire ce calcul à la main, et 📦 15.14 dans le notebook.

> ⚠️ **Piège classique — tous les transformateurs n'ont pas d'inverse_transform** — Les mises à l'échelle, les encodeurs et la `PCA` en ont une, mais pas `PolynomialFeatures`, `Normalizer` (qui divise chaque **ligne** par sa norme), `KMeans` ni `SplineTransformer` : environ la moitié des transformateurs de la version 1.6 n'en ont pas. Un inverse n'est pas toujours exact : celui d'une PCA réduite ne rend qu'une **approximation** (ch. 12). Vérifie avec `hasattr(t, "inverse_transform")` ; pour une **cible** transformée (le logarithme d'un prix), `TransformedTargetRegressor` applique l'inverse aux prédictions à ta place.

## 15.9 · Automatiser ⏩

Tu connais la distinction depuis le ch. 8 : les **paramètres** sont appris par `fit` (les poids d'une droite, les centres d'un k-means), les **hyperparamètres** sont choisis avant. Automatiser leur choix, c'est répéter une boucle « essayer un réglage, le noter » : la validation croisée sert de note, une recherche en grille ou au hasard décide des réglages à essayer. La machine ne va pas plus vite que des boucles écrites à la main : elle s'en charge seulement.

### 15.9.1 · La validation croisée ⏩

Tu as écrit la validation croisée au ch. 8 : $k$ folds, $k$ modèles, chacun noté sur le fold qu'il n'a pas vu. scikit-learn la propose en une ligne :

```python
from sklearn.model_selection import cross_val_score, cross_validate, KFold, StratifiedKFold

scores = cross_val_score(model, X, y, cv=5)                       # un tableau de 5 scores
folds = StratifiedKFold(n_splits=10, shuffle=True, random_state=0)
res = cross_validate(model, X, y, cv=folds, scoring=["accuracy", "f1_macro"],
                     return_train_score=True)                     # un dictionnaire de tableaux
res["test_accuracy"].mean(), res["train_accuracy"].mean(), res["fit_time"].sum()
```

Points à connaître :
- `cv` accepte un entier ou un **objet de découpage** (*CV splitter*). Avec un entier (ou rien : 5 folds par défaut), un classifieur reçoit des folds **stratifiés** (`StratifiedKFold`), un régresseur des folds simples (`KFold`), **sans mélange**. Si les données sont triées (par classe, par date), passe un objet avec `shuffle=True` et un `random_state` : les folds sont alors les mêmes à chaque appel, et deux modèles se comparent sur les **mêmes** folds.
- `cross_validate` rend plus que les scores : plusieurs mesures (`scoring`), les scores d'entraînement (`return_train_score=True`, pour diagnostiquer l'overfitting), les temps, et les modèles entraînés (`return_estimator=True`).
- Les noms de `scoring` sont des chaînes (`"accuracy"`, `"f1_macro"`, `"roc_auc"`, `"neg_mean_squared_error"`…) : les erreurs sont comptées **négativement**, pour que « plus grand » veuille toujours dire « meilleur ».
- Certains estimateurs ont une version suffixée par **`CV`** (`RidgeCV`, `RidgeClassifierCV`, `LassoCV`, `LogisticRegressionCV`) : ils choisissent **leur propre** régularisation par validation croisée **pendant `fit`**, souvent plus vite qu'une recherche générale. `RidgeClassifierCV` essaie par défaut `alphas=(0.1, 1.0, 10.0)` avec un leave-one-out calculé par une formule fermée ; la valeur retenue est dans `alpha_`. Son `score` ne refait **pas** de validation croisée : il rend l'accuracy du modèle déjà entraîné. Pour les scores des folds, c'est `cross_val_score`.

### 15.9.2 · Chercher des hyperparamètres ⏩

Deux stratégies. La **recherche en grille** essaie toutes les combinaisons des valeurs choisies pour chaque hyperparamètre : deux hyperparamètres à cinq valeurs donnent les 25 points d'une grille. La **recherche au hasard** tire des combinaisons au hasard ; on peut s'en servir pour repérer une zone prometteuse, puis lancer une grille fine autour. Le coût monte vite :

> ✋ **Arrête-toi — le prix d'une grille** — Trois hyperparamètres à cinq valeurs chacun, une validation croisée à 5 folds, deux minutes par entraînement : combien d'heures de calcul sur un cœur ?
> Écris ta réponse avant de lire la suite.
>
> <details><summary>Réponse</summary>
>
> $5^3 = 125$ candidats, $\times 5$ folds $= 625$ entraînements (626 avec le réentraînement final), $\times 2$ min $\approx 1\,250$ min, soit près de **21 h**. Un quatrième hyperparamètre à cinq valeurs : quatre jours.
>
> </details>

> 🧮 **Rappel maths — combien de modèles entraîne une recherche ?** — Une grille de $H$ hyperparamètres, avec $n_h$ valeurs pour l'hyperparamètre $h$, compte $\prod_{h=1}^{H} n_h$ **combinaisons** (on dit aussi *candidats*). Chacune est évaluée par une validation croisée à $k$ folds ; avec le réentraînement final du meilleur réglage sur tout l'entraînement (`refit=True`, le défaut), une recherche en grille fait
> $$\Big(\prod_{h} n_h\Big) \times k + 1 \ \text{ entraînements.}$$
> Une recherche au hasard en fait $n_{\text{iter}} \times k + 1$, quel que soit le nombre d'hyperparamètres. Une grille donnée comme une **liste** de dictionnaires additionne les combinaisons de chaque dictionnaire. *Mini-exemple :* deux valeurs d'un hyperparamètre et trois d'un autre, avec 4 folds : $2 \times 3 = 6$ candidats, $6 \times 4 + 1 = 25$ entraînements.

**Pourquoi le hasard bat souvent la grille.** Bergstra et Bengio (*JMLR*, 2012) ont montré que la recherche au hasard trouve d'aussi bons réglages que la grille, ou de meilleurs, pour une fraction du calcul. L'argument tient en une figure : souvent, **seuls un ou deux hyperparamètres comptent vraiment**, et ce ne sont pas les mêmes d'un problème à l'autre. Une grille de $3 \times 3$ n'essaie que **trois** valeurs de l'hyperparamètre important, chacune répétée pour rien sur l'autre axe ; neuf essais au hasard en essaient **neuf**. Un second argument ne dépend pas de la forme du problème : si l'on appelle « bonne » la meilleure part $q$ de l'espace des réglages, $n_{\text{iter}}$ essais indépendants en atteignent au moins un avec une probabilité que l'on sait calculer, quelle que soit la dimension.

![(a) Une grille 3 × 3 sur deux hyperparamètres dont seul le premier compte (la bande sombre) : trois valeurs seulement de h₁ sont essayées ; (b) neuf essais au hasard essaient neuf valeurs de h₁ ; (c) probabilité qu'au moins un de n_iter essais au hasard tombe dans le meilleur q de l'espace, pour q = 2 %, 10 % et 20 %](figures/grille_hasard.png)

*À regarder : les petits traits orange sous l'axe de h₁ : trois en (a), neuf en (b) ; en (c), la courbe de 10 % passe 0,9 vers 22 essais.*

> 🧮 **Rappel maths — la probabilité qu'au moins un essai soit bon** — Chaque essai au hasard tombe dans la meilleure part $q$ de l'espace avec la probabilité $q$, indépendamment des autres. La probabilité qu'**aucun** des $n_{\text{iter}}$ essais n'y tombe vaut $(1 - q)^{n_{\text{iter}}}$, donc
> $$P(\text{au moins un essai dans le meilleur } q) = 1 - (1 - q)^{n_{\text{iter}}}, \qquad n_{\text{iter}} \ge \frac{\ln(1 - P)}{\ln(1 - q)} \ \text{ pour atteindre } P.$$
> *Mini-exemple :* avec $q = 10\,\%$ et 20 essais, $1 - 0{,}9^{20} \approx 0{,}878$ ; pour atteindre 90 %, il faut au moins $\ln 0{,}1 / \ln 0{,}9 \approx 21{,}9$, soit 22 essais. Ce calcul suppose que la « bonne zone » occupe vraiment une part $q$ de l'espace **tel qu'on l'échantillonne** : d'où l'importance de choisir les bonnes distributions (une échelle logarithmique pour une régularisation, §15.9.4).

### 15.9.3 · La recherche en grille ⏩

`GridSearchCV` reçoit un estimateur, une grille et une validation croisée. La grille est un dictionnaire `{nom de l'hyperparamètre: liste de valeurs}` (ou une liste de tels dictionnaires, pour des grilles différentes selon une option, comme les hyperparamètres d'un noyau de SVM) ; les noms sont ceux du constructeur, exactement. 📦 15.18 règle ainsi un `RidgeClassifier` sur des demi-lunes.

```python
from sklearn.model_selection import GridSearchCV

search = GridSearchCV(estimator=RidgeClassifier(),
                      param_grid={"alpha": [0.1, 1, 10], "solver": ["svd", "lsqr"]},
                      cv=5, scoring="accuracy", n_jobs=-1)        # n_jobs=-1 : tous les cœurs
search.fit(X_train, y_train)                 # la recherche entière, puis le refit du meilleur
search.best_params_                          # {'alpha': ..., 'solver': ...}
search.best_score_                           # la moyenne des scores de validation du meilleur
search.best_estimator_.predict(X_new)        # ou directement search.predict(X_new)
search.score(X_test, y_test)                 # le test, une seule fois, à la fin
```

**Ce que contient le résultat.** `cv_results_` est un dictionnaire de tableaux, une case par candidat, qu'on lit mieux en DataFrame (`pd.DataFrame(search.cv_results_)`) : `params` (le réglage), `mean_test_score` et `std_test_score` (moyenne et écart-type des scores sur les folds), `rank_test_score` (1 pour le meilleur), `split0_test_score`… (fold par fold), `mean_fit_time` ; les scores d'entraînement seulement avec `return_train_score=True`. 📈 15.23 te fait lire ce tableau. En cas d'égalité des moyennes, c'est le **premier** candidat dans l'ordre de la grille qui l'emporte ; la grille parcourt les hyperparamètres **par ordre alphabétique de leur nom**, le dernier variant le plus vite (`ParameterGrid` te montre la liste). Avec `refit=True` (le défaut), le meilleur réglage est **réentraîné sur tout ce qu'on a passé à `fit`** : `best_estimator_` est ce modèle-là.

> ⚠️ **Piège classique — « test » dans `cv_results_` veut dire « validation »** — `mean_test_score` est la moyenne des scores sur les folds **mis de côté pendant la validation croisée** : ce sont des scores de **validation** (ch. 8), qui ont servi à choisir le réglage, et sont donc un peu optimistes. Le vrai test est un jeu mis à part **avant** la recherche, utilisé une seule fois, à la fin (`search.score(X_test, y_test)`). Pour estimer honnêtement la performance d'une procédure qui inclut une recherche, on fait une **validation croisée imbriquée** : `cross_val_score(GridSearchCV(...), X, y)`, la recherche se refaisant dans chaque fold extérieur.

**Comment la recherche fabrique ses modèles.** On lui passe un **objet**, et elle en fait des copies neuves avec `clone`, qui relit les hyperparamètres de l'objet (`get_params`) et crée un objet du même type avec les mêmes valeurs, sans rien de ce qu'il aurait appris ; elle change ensuite les hyperparamètres de la copie avec `set_params(**candidat)`. C'est pour cela que tout estimateur doit suivre la convention du §15.4.1 : un constructeur qui range ses arguments sous le même nom, et rien d'autre.

> 🧮 **Rappel outil — get_params, set_params, clone** — `est.get_params()` renvoie `{nom: valeur}` pour chaque argument du constructeur ; pour un méta-estimateur, aussi ceux de ses composants, sous la forme `composant__nom` (§15.9.5). `est.set_params(nom=valeur)` les change et renvoie l'objet. `sklearn.base.clone(est)` fabrique un estimateur neuf aux mêmes hyperparamètres, non entraîné. Ces méthodes ne sont pas magiques : `sklearn.base.BaseEstimator` les écrit pour toi en lisant la **signature** de ton `__init__` (§15.16).

### 15.9.4 · La recherche aléatoire

`RandomizedSearchCV` s'emploie comme `GridSearchCV`, avec deux différences : on lui donne `param_distributions` au lieu de `param_grid`, et `n_iter`, le nombre de combinaisons à essayer (10 par défaut). Pour chaque hyperparamètre, on donne soit une **liste** (une valeur tirée uniformément dans la liste), soit une **distribution** de `scipy.stats`, dans laquelle il tire une valeur nouvelle à chaque essai. Quand toutes les entrées sont des listes, les combinaisons sont tirées **sans remise** ; dès qu'une entrée est une distribution, même discrète comme `randint`, les tirages sont indépendants, avec remise : des doublons deviennent possibles. Fixe `random_state` pour que la recherche soit reproductible.

```python
from scipy.stats import loguniform, randint
from sklearn.model_selection import RandomizedSearchCV

search = RandomizedSearchCV(model, param_distributions={"alpha": loguniform(1e-3, 1e3),
                                                        "max_iter": randint(100, 1000)},
                            n_iter=40, cv=5, random_state=0, n_jobs=-1)
```

> 🧮 **Rappel outil — les distributions de scipy.stats** — `loguniform(a, b)` tire une valeur dont le **logarithme** est uniforme entre $\ln a$ et $\ln b$ : autant de chances entre 0,01 et 0,1 qu'entre 10 et 100, ce qu'on veut pour une régularisation ou un learning rate. `uniform(loc, scale)` tire uniformément dans $[\text{loc},\ \text{loc} + \text{scale}]$ : **attention**, le second argument est la **largeur**, pas la borne haute (`uniform(0.1, 1)` tire entre 0,1 et 1,1). `randint(low, high)` tire un entier de `low` à `high - 1` (la borne haute est exclue, comme `range`).

**Au-delà de la grille et du hasard.** Le **successive halving** (`HalvingGridSearchCV`, `HalvingRandomSearchCV`, encore expérimentales dans scikit-learn) évalue tous les candidats avec peu de ressources, garde le meilleur tiers et recommence avec trois fois plus ; l'**optimisation bayésienne** (Optuna) choisit chaque essai d'après les précédents. La recherche au hasard reste la baseline à laquelle comparer toute méthode plus fine (annexe repliée en fin de fiche).

### 15.9.5 · Les pipelines ⏩

**Le problème.** Régler à la fois un prétraitement et un modèle (le nombre de composantes d'une PCA et la régularisation d'un classifieur, par exemple) demande de régler deux objets ensemble, et de les réapprendre ensemble dans chaque fold. La solution : n'en faire qu'**un** estimateur, un **pipeline**, qui enchaîne des transformateurs et un estimateur final. Son `fit` fait `fit_transform` sur chaque transformateur, dans l'ordre, puis `fit` sur le dernier ; son `predict` fait `transform` sur chaque transformateur, puis `predict` sur le dernier (la carte du chapitre, en tête de fiche).

**Des features polynomiales.** Un `RidgeClassifier` sur les deux coordonnées $x$ et $y$ ne peut tracer qu'une **droite** ; si on lui donne en plus les produits $x^2$, $xy$, $y^2$, $x^3$…, sa frontière, toujours linéaire **dans ces nouvelles features**, devient une courbe dans le plan. C'est le transformateur `PolynomialFeatures(degree=d)`, que tu as écrit au ch. 9 pour une seule variable. Ces features n'apportent aucune information nouvelle, seulement des **combinaisons** que le modèle linéaire ne sait pas fabriquer seul ; plus le degré est élevé, plus la frontière peut se tordre, jusqu'à l'overfitting, que la régularisation `alpha` freine. Degré et régularisation se règlent donc **ensemble**, dans une recherche sur un pipeline (📦 15.22).

![Les frontières d'un pipeline PolynomialFeatures, StandardScaler et RidgeClassifier, peu régularisé, sur deux cercles emboîtés : avec le degré 1, une droite ; avec le degré 2, une courbe fermée qui sépare bien les deux cercles ; avec le degré 8, une frontière tourmentée avec des îlots loin des données](figures/features_polynomiales.png)

*À regarder : le degré 2 suffit à fermer la frontière autour du petit cercle ; le degré 8 invente des îlots là où il n'y a aucun point.*

> 🧮 **Rappel maths — combien de features polynomiales ?** — Avec $p$ features, les **monômes** de degré au plus $d$ sont les produits $x_1^{a_1} x_2^{a_2} \cdots x_p^{a_p}$ avec $a_1 + \dots + a_p \le d$ (les $a_j$ entiers positifs ou nuls ; l'ordre des facteurs ne compte pas). Leur nombre, constante comprise, est
> $$\binom{p + d}{d} = \frac{(p + d)!}{p!\,d!}.$$
> L'idée : un monôme, c'est une façon de répartir au plus $d$ « unités de degré » entre $p$ variables ; on ajoute une variable fictive qui reçoit le reste, pour un total d'exactement $d$, et l'on choisit la place des $d$ unités parmi $p + d$ cases (des étoiles et des barres). `PolynomialFeatures` les produit **tous** par défaut (`include_bias=True` garde la constante 1) ; `interaction_only=True` ne garde que les produits de variables **différentes**. *Mini-exemple :* avec $p = 3$ features $(x, y, z)$ et $d = 2$, $\binom{5}{2} = 10$ monômes : $1$, $x$, $y$, $z$, $x^2$, $y^2$, $z^2$, $xy$, $xz$, $yz$ ; `get_feature_names_out()` les nomme.

**Construire le pipeline.** On donne au `Pipeline` une liste de couples `(nom, objet)` ; `make_pipeline` choisit les noms à ta place (le nom de la classe en minuscules : `"polynomialfeatures"`, `"ridgeclassifier"`).

```python
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler

pipe = Pipeline([("poly", PolynomialFeatures()), ("scale", StandardScaler()), ("ridge", RidgeClassifier())])
same = make_pipeline(PolynomialFeatures(), StandardScaler(), RidgeClassifier())
pipe.named_steps["ridge"], pipe[-1]          # une étape par son nom ou par sa position
grid = {"poly__degree": [1, 2, 3], "ridge__alpha": [0.1, 1, 10]}      # étape, deux tirets bas, paramètre
search = GridSearchCV(pipe, grid, cv=5).fit(X_train, y_train)
```

**Nommer les hyperparamètres d'un pipeline.** Deux étapes peuvent avoir un hyperparamètre du même nom ; la grille désigne donc chacun par le **nom de l'étape** (celui qu'on a choisi dans le pipeline, pas le nom de la variable Python), **deux** tirets bas et le nom de l'hyperparamètre : `ridge__alpha`, `poly__degree`. La convention s'emboîte : dans un pipeline dont une étape est elle-même un pipeline ou un `ColumnTransformer`, on écrit `étape__sous_étape__paramètre`. `pipe.get_params().keys()` liste tous les noms possibles (une faute lève `ValueError: Invalid parameter`). Une étape peut même être un hyperparamètre : `{"scale": [StandardScaler(), MinMaxScaler(), "passthrough"]}` essaie trois prétraitements, dont aucun.

> ⚠️ **Piège classique — le degré 0 n'est pas une droite** — Avec `degree=0`, `PolynomialFeatures` ne produit qu'**une seule colonne de 1** : le modèle ne voit plus aucune feature, et prédit la même classe partout. La droite, c'est le degré **1** (la constante, $x$ et $y$). Quand une grille contient des réglages dégénérés comme celui-là, relis ses résultats avant de conclure (📈 15.23).

> ⚠️ **Piège classique — mettre à l'échelle après les features polynomiales** — Les features polynomiales ont des échelles très différentes (si $x$ va de 0 à 3, $x^6$ va jusqu'à 729) : la pénalité de Ridge, qui traite tous les poids de la même façon (ch. 9), pénalise alors inégalement les features. Un `StandardScaler` **après** `PolynomialFeatures` les remet à égalité, et aide les solveurs itératifs à converger.

### 15.9.6 · La frontière de décision ⏩

Pour voir la frontière d'un classifieur à deux features, on colore chaque point d'une grille fine par la classe prédite ; la frontière est la courbe où le score s'annule, et le score varie en douceur de part et d'autre (un **score**, pas une probabilité, pour un `RidgeClassifier`). Une ligne suffit (📦 15.21) :

```python
from sklearn.inspection import DecisionBoundaryDisplay

disp = DecisionBoundaryDisplay.from_estimator(search.best_estimator_, X_train,
                                              response_method="decision_function",   # ou "predict", "predict_proba"
                                              plot_method="contourf", alpha=0.6)
disp.ax_.scatter(X_train[:, 0], X_train[:, 1], c=y_train, s=10)
```

### 15.9.7 · Les transformations dans le pipeline ⏩

C'est la raison d'être des pipelines. Dans une validation croisée, la transformation doit être **apprise sur les folds d'entraînement du tour**, puis appliquée au fold de validation, et cela **à chaque tour**.

> ✋ **Arrête-toi — combien de folds dans μ et σ ?** — Tu standardises tout `X`, puis tu lances `cross_val_score` à 5 folds. À chaque tour, combien de folds ont servi à calculer la moyenne et l'écart-type du scaler ? Et combien auraient dû servir ?
> Écris ta réponse avant de lire la suite.
>
> <details><summary>Réponse</summary>
>
> Les 5, dont le fold de validation du tour ; il en aurait fallu 4, ceux de l'entraînement du tour. Le fold noté a contribué à sa propre transformation : c'est une fuite.
>
> </details>

![Deux validations croisées à 5 folds, tour après tour. À gauche, une boîte μ, σ apprise une fois sur les 5 folds reçoit une flèche rouge marquée fuite depuis le fold orange de validation, et ne change jamais. À droite, la boîte μ, σ du tour est recalculée à chaque tour à partir des 4 folds bleus, puis une flèche tiretée transform va vers le fold orange](figures/anim_pipeline_cv.gif)

*Regarde la boîte μ, σ : à gauche, ses nombres ne changent jamais et la flèche rouge part toujours du fold noté ; à droite, ils changent à chaque tour et le fold noté ne reçoit qu'un `transform`. — [version fixe](figures/anim_pipeline_cv.png)*

Un prétraitement appris une fois sur toutes les lignes, avant la validation croisée, a vu le fold de validation : c'est la fuite de données du ch. 12, et elle donne un score trop beau. Quand on passe un pipeline à `cross_val_score` ou à `GridSearchCV`, scikit-learn clone le pipeline entier pour chaque tour et chaque candidat, et la règle est respectée **par construction**. On peut enchaîner autant de transformations qu'on veut (features polynomiales, mise à l'échelle, PCA), toutes réapprises dans chaque fold.

![(a) Un scaler appris une fois sur les 5 folds : la flèche qui part du fold de validation (orange) vers la boîte μ, σ est marquée fuite ; (b) cross_val_score sur un pipeline : la boîte μ, σ du tour est apprise sur les 4 folds bleus et n'envoie qu'un transform vers le fold orange](figures/pipeline_cv.png)

*À regarder : la fuite est une **flèche** : celle qui part du fold de validation vers les paramètres de la transformation. En (b), elle n'existe pas.*

L'effet d'une telle fuite est petit pour une simple mise à l'échelle sur beaucoup d'exemples, mais énorme pour une étape qui regarde la **cible**, comme une sélection de features : 🔬 15.24 refait avec un pipeline l'expérience du ch. 8, où une sélection faite avant la validation croisée trouvait du signal dans du bruit pur.

> ⚠️ **Piège classique — une validation croisée dans une recherche** — Un modèle `...CV` dans un `GridSearchCV` refait une validation croisée dans chaque fold, ce qui coûte cher pour pas grand-chose : mieux vaut régler cet hyperparamètre dans la grille. Mais ce n'est pas une règle absolue : la validation croisée imbriquée (§15.9.3) est exactement une validation croisée dans une autre.

## 15.10 · Les datasets ⏩

scikit-learn range ses datasets en trois familles :
- des petits datasets **embarqués**, chargés par `load_*` : `load_iris`, `load_digits` (des chiffres de 8 × 8 pixels), `load_wine`, `load_breast_cancer`, `load_diabetes` ;
- des datasets **téléchargés** à la première demande puis gardés en cache, par `fetch_*` : `fetch_california_housing` (le fil rouge du workbook), `fetch_20newsgroups`, et `fetch_openml`, qui donne accès aux milliers de datasets d'OpenML ;
- des **générateurs** de données synthétiques, `make_*` : `make_moons` (deux demi-lunes), `make_circles` (deux cercles emboîtés), `make_blobs` (des nuages gaussiens), `make_classification` et `make_regression` (des problèmes réglables : nombre de features utiles, de classes, de bruit) ; leurs arguments (`n_samples`, `noise`, `centers`, `cluster_std`, `random_state`) règlent la taille et la difficulté.

Un loader rend un objet `Bunch` (un dictionnaire dont on lit les clés comme des attributs : `data`, `target`, `feature_names`, `DESCR`) ; `return_X_y=True` rend directement `(X, y)`, et `as_frame=True` des objets pandas. 📦 15.11 te fait parcourir les trois familles.

> 🕰️ **Mise à jour (2026) — Boston Housing a disparu** — **En 2018 :** `load_boston()` chargeait un classique de la régression. · **Aujourd'hui :** déprécié en 1.0, **retiré en 1.2** (l'importer lève une `ImportError` qui explique pourquoi) : ses auteurs (1978) y ont construit une variable à partir de la part d'habitants noirs de chaque ville, selon une hypothèse sur la ségrégation que l'étude n'a pas démontrée. La documentation propose California Housing ou Ames Housing. · **Faut-il quand même l'apprendre ?** Non pour le code ; oui pour la leçon : un dataset « classique » peut porter des choix contestables, qu'une fiche de données doit documenter (⚖️ 15.7). · *Sources :* [`load_boston` (scikit-learn 1.1)](https://scikit-learn.org/1.1/modules/generated/sklearn.datasets.load_boston.html) ; `data/cards/california_housing.md`.

## 15.11 · Les utilitaires : train_test_split

`train_test_split`, que tu as écrit au ch. 8, coupe un ou plusieurs tableaux (`X` et `y` ensemble, toujours avec les mêmes lignes) en entraînement et test : `test_size` est une proportion (ou un nombre d'exemples), 0,25 par défaut si l'on ne donne ni `test_size` ni `train_size` ; scikit-learn arrondit la taille du test **au-dessus** ($\lceil t \cdot n \rceil$).

```python
from sklearn.model_selection import train_test_split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, stratify=y, random_state=0)
```

Il **mélange** les lignes avant de couper (`shuffle=True` par défaut) : sur des points générés dans un ordre (un cercle parcouru dans le sens des aiguilles d'une montre, des classes rangées l'une après l'autre), couper sans mélanger donnerait un test qui ne ressemble pas à l'entraînement. `stratify=y` garde les proportions des classes dans les deux parties (indispensable pour une classe rare), et `random_state` rend le découpage reproductible. Mais un mélange n'est pas toujours souhaitable : pour des données ordonnées dans le temps, on coupe **sans** mélanger (le passé pour apprendre, l'avenir pour tester, `TimeSeriesSplit` en validation croisée), et pour des données groupées (plusieurs mesures d'un même patient), on coupe par groupe (`GroupShuffleSplit`, `GroupKFold`, ch. 8).

## 15.12 · Pour finir ⏩

La documentation de scikit-learn s'est beaucoup étoffée : le **guide utilisateur** explique chaque méthode avec ses maths et ses pièges, la **galerie d'exemples** montre des analyses complètes, et la page « *Common pitfalls and recommended practices* » résume les erreurs les plus fréquentes (prétraitement incohérent entre entraînement et test, fuite de données, hasard mal contrôlé). Prends l'habitude d'y aller **avant** les forums. Les quatre sections suivantes traitent ce que tout professionnel doit savoir en plus.

## 15.13 · Les données hétérogènes : ColumnTransformer

Les données réelles mêlent des nombres et des catégories, avec des valeurs manquantes : les manchots bruts du ch. 12 en sont un bon exemple. Chaque type de colonne demande sa préparation (imputer puis standardiser les nombres, encoder les catégories), et tout doit rester dans un pipeline pour la validation croisée. C'est le rôle de `ColumnTransformer` : il applique à chaque groupe de colonnes son propre transformateur, puis met les résultats côte à côte.

> ✋ **Arrête-toi — combien de colonnes en sortie ?** — Un `ColumnTransformer` standardise 3 colonnes numériques, encode en one-hot une colonne catégorielle à 4 valeurs, et ne cite pas une sixième colonne. Combien de colonnes produit-il ?
> Écris ta réponse avant de lire la suite.
>
> <details><summary>Réponse</summary>
>
> $3 + 4 = 7$ : une colonne par catégorie pour le one-hot, et la colonne non citée est **retirée** (`remainder="drop"`, le défaut).
>
> </details>

![Un ColumnTransformer : un DataFrame de six colonnes, trois numériques (age, revenu, achats), deux catégorielles (ville, abonnement) et un identifiant barré ; la branche num impute la médiane puis standardise, la branche cat impute la valeur la plus fréquente puis encode en one-hot ; la sortie met côte à côte num__age, num__revenu, num__achats, puis cat__ville_Lyon, cat__ville_Nantes, cat__ville_Paris, cat__abonnement_annuel, cat__abonnement_mensuel](figures/column_transformer.png)

*À regarder : chaque colonne d'entrée rejoint une branche selon son type, l'identifiant ne rejoint rien, et chaque colonne de sortie porte le nom de sa branche avant deux tirets bas.*

```python
from sklearn.compose import ColumnTransformer, make_column_selector
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

numeric = make_pipeline(SimpleImputer(strategy="median"), StandardScaler())
categorical = make_pipeline(SimpleImputer(strategy="most_frequent"),
                            OneHotEncoder(handle_unknown="ignore", sparse_output=False))
prep = ColumnTransformer([("num", numeric, make_column_selector(dtype_include="number")),
                          ("cat", categorical, make_column_selector(dtype_include=object))])
model = make_pipeline(prep, LogisticRegression(max_iter=1000))
model.fit(df_train, y_train)                 # un DataFrame : les colonnes se choisissent par nom ou par type
prep.get_feature_names_out()                 # 'num__age', 'cat__ville_Lyon'…
```

Ce qu'il faut savoir :
- les colonnes se désignent par leur **nom**, leur position, ou un sélecteur par type (`make_column_selector`) ; les colonnes non citées sont **retirées** par défaut (`remainder="drop"`), ou gardées telles quelles avec `remainder="passthrough"` ;
- les colonnes de sortie suivent l'**ordre** des transformateurs de la liste, et `get_feature_names_out()` les nomme `branche__colonne` ;
- `OneHotEncoder(handle_unknown="ignore")` code une catégorie jamais vue à l'entraînement par une ligne de zéros, au lieu de planter en production (ch. 12) ; `min_frequency` regroupe les catégories rares ;
- avec `set_output(transform="pandas")`, la sortie est un DataFrame aux colonnes nommées ; il faut alors un `OneHotEncoder(sparse_output=False)`, car un DataFrame ne contient pas de matrice creuse ;
- dans une grille, les hyperparamètres d'une étape enfouie s'écrivent bout à bout : `columntransformer__num__simpleimputer__strategy`.

📦 15.28 te fait construire ce pipeline sur les manchots bruts, et 🏆 15.31 s'en sert pour prédire leur sexe.

## 15.14 · Seuil de décision, calibration et classes déséquilibrées

**Le seuil.** `predict` tranche à un seuil fixe : score 0, ou probabilité 0,5 à deux classes. Ce seuil n'a rien de sacré. Si un faux négatif coûte bien plus cher qu'un faux positif (un dépistage, une fraude), on baisse le seuil pour gagner du recall au prix de la precision, comme au ch. 3 ; si chaque alerte coûte une intervention, on le monte.

> ✋ **Arrête-toi — le seuil d'après les coûts** — Un faux négatif coûte 4, un faux positif 1, et les probabilités sont calibrées. À partir de quelle probabilité $p$ vaut-il mieux décider « positif » ?
> Écris ta réponse avant de lire la suite.
>
> <details><summary>Réponse</summary>
>
> Décider « positif » coûte $1 \times (1 - p)$ en moyenne, décider « négatif » $4\,p$ : « positif » dès que $4p > 1 - p$, soit $p > 1/5 = 0{,}2$. En général, $p > C_{FP}/(C_{FP} + C_{FN})$.
>
> </details>

Le seuil est un **hyperparamètre de décision**, à choisir sur une validation (jamais sur le test) d'après une mesure qui reflète le coût réel. Depuis la version 1.5, `TunedThresholdClassifierCV` le choisit par validation croisée (par défaut pour maximiser la *balanced accuracy*, ou toute autre mesure passée à `scoring`), et `FixedThresholdClassifier` applique un seuil fixé soi-même ; tous deux s'utilisent comme un classifieur. 🔬 15.25 te fait régler un seuil, puis le notebook te laisse le faire glisser sur ses scores.

**La calibration.** Un `predict_proba` est **calibré** si, parmi les exemples auxquels il donne 0,8, environ 80 % sont vraiment positifs (ch. 3). La régression logistique l'est souvent à peu près ; un `SVC`, un Naïve Bayes ou une forêt beaucoup moins. `CalibratedClassifierCV(model, method="sigmoid")` (la méthode de Platt : une régression logistique sur les scores) ou `method="isotonic"` (une fonction croissante par morceaux, pour les grands datasets) recalibre les probabilités par validation croisée ; `CalibrationDisplay` trace la courbe de calibration. Calibrer ne change presque pas le classement des exemples (l'AUC), mais rend les probabilités utilisables pour décider d'un seuil ou calculer un coût moyen.

**Les classes déséquilibrées.** Avec 1 % de positifs, prédire toujours « négatif » donne 99 % d'accuracy : l'accuracy ne dit plus rien. On mesure plutôt le recall, la precision, la *balanced accuracy* ou l'aire sous la courbe precision-recall (`average_precision_score`, ch. 3). Trois leviers : **repondérer** les erreurs (`class_weight="balanced"`, qui donne à la classe $c$ le poids $n / (K\, n_c)$, avec $n_c$ ses exemples et $K$ le nombre de classes) ; **rééchantillonner** l'entraînement (sous-échantillonner la classe fréquente, ou suréchantillonner la rare : la bibliothèque `imbalanced-learn`, non installée ici, en fait des pipelines) ; **déplacer le seuil**. Dans les trois cas, on garde des folds **stratifiés**, et l'on ne rééchantillonne que l'entraînement de chaque fold, jamais la validation ni le test. 📦 15.26 compare ces leviers.

## 15.15 · Sauvegarder un modèle et ses versions

Un modèle entraîné dans un notebook disparaît avec lui. Pour le réutiliser (dans une application, un autre notebook, six mois plus tard), on le **sérialise** : on écrit l'objet Python, avec tout ce qu'il a appris, dans un fichier. Le plus simple, pour scikit-learn, est `joblib` :

```python
import json, platform
import joblib, numpy, sklearn

joblib.dump(model, "penguins_sex.joblib")                  # le pipeline entier, prétraitement compris
meta = {"sklearn": sklearn.__version__, "numpy": numpy.__version__, "python": platform.python_version(),
        "cv_accuracy": cv_score, "features": list(model.feature_names_in_)}   # cv_score : ton score mesuré
with open("penguins_sex.json", "w") as f:
    json.dump(meta, f, indent=2)
model_again = joblib.load("penguins_sex.joblib")           # dans le même environnement
```

Trois règles :
1. Sauvegarde le **pipeline entier**, pas le modèle seul : un modèle sans son prétraitement exact ne sert à rien.
2. Un fichier `joblib` ou `pickle` n'est relisible de façon **fiable** qu'avec les **mêmes versions** de scikit-learn (et de NumPy, SciPy) ; depuis la version 1.3, un `InconsistentVersionWarning` prévient quand on charge un modèle produit par une autre version. Note donc les versions à côté du fichier, avec le score de validation et une référence aux données d'entraînement.
3. **Ne charge jamais** un fichier `pickle` ou `joblib` d'une source dont tu n'es pas sûr : le charger peut exécuter du code arbitraire. Pour des fichiers à partager, la documentation propose `skops.io` (qui vérifie les types avant de charger) ou le format **ONNX** (qui ne sert qu'à prédire, sans Python).

🛠️ 15.30 te fait sauvegarder, recharger et versionner un pipeline ; c'est le premier pas vers la mise en production (💼 15.E5, bonus B7).

## 15.16 · Brancher ton propre estimateur

scikit-learn ne vérifie pas qu'un objet hérite de ses classes (on dit du *duck typing*) : il lui suffit d'avoir les bonnes méthodes et de suivre les conventions. Mais plusieurs outils s'appuient sur des méthodes que tu n'as peut-être pas écrites : `clone` et les recherches appellent `get_params` et `set_params` ; `cross_val_score` décide de stratifier les folds si l'objet se déclare **classifieur** ; `score` sert de mesure par défaut. Une classe qui hérite de `sklearn.base.BaseEstimator` reçoit `get_params`, `set_params` et un joli affichage, construits à partir de la signature de son `__init__` ; `ClassifierMixin` (ou `RegressorMixin`) la déclare classifieur (ou régresseur) et lui donne `score`.

L'ordre compte : les mixins **à gauche**, `BaseEstimator` en dernier, `class MonAdaptateur(ClassifierMixin, BaseEstimator)` ; dans l'autre ordre, en 1.6, l'objet n'est plus reconnu comme classifieur, sans aucun message, et `cross_val_score` ne stratifie plus ses folds. Les règles à respecter sont celles que suit `mylearn` depuis le ch. 7 : `__init__` range chaque argument **tel quel** sous **le même nom**, sans calcul ni validation ; `fit` vérifie, apprend, pose les attributs `..._` et renvoie `self`. `sklearn.utils.estimator_checks.check_estimator` lance une batterie de tests de conformité. 🐛 15.29 part d'un classifieur de ta librairie que `cross_val_score` refuse, et te fait réparer l'**adaptateur** qu'un collègue a écrit pour lui.

## Bilan : quelle méthode pour quoi ?

| tu veux… | objet | méthode ou attribut |
|---|---|---|
| choisir un réglage avant d'apprendre | tout estimateur | le constructeur ; `get_params`, `set_params` |
| apprendre | tout estimateur | `fit(X, y)` (ou `fit(X)` sans labels) ; renvoie l'objet |
| lire ce qui a été appris | estimateur entraîné | les attributs `..._` (`coef_`, `classes_`, `cluster_centers_`, `components_`) |
| prédire | prédicteur | `predict(X)` ; `score(X, y)` pour l'accuracy ou le $R^2$ |
| un score ou des probabilités | classifieur | `decision_function(X)`, `predict_proba(X)` (si la classe les a) |
| transformer des données | transformateur | `transform(X)` ; `fit_transform(X_train)` sur l'entraînement ; `inverse_transform` s'il existe |
| enchaîner sans fuite | `Pipeline`, `make_pipeline`, `ColumnTransformer` | comme un estimateur ; hyperparamètres `étape__paramètre` |
| évaluer | `cross_val_score`, `cross_validate` | `cv=` un entier ou `KFold`, `StratifiedKFold`… ; `scoring=` |
| régler | `GridSearchCV`, `RandomizedSearchCV` | `fit`, puis `best_params_`, `best_score_`, `best_estimator_`, `cv_results_` |
| décider à un autre seuil | `TunedThresholdClassifierCV`, `FixedThresholdClassifier` | comme un classifieur |
| garder le modèle | `joblib` | `dump`, `load`, avec les versions |

**Quel modèle essayer en premier ?** Les ch. 13 et 14 t'ont donné les familles, ce chapitre l'outil pour les comparer honnêtement. L'arbre ci-dessous (repris dans [`annexes/quel_modele_quand.md`](../../annexes/quel_modele_quand.md), avec celui des regroupements du ch. 7) dit quoi essayer d'abord ; la validation croisée sur les mêmes folds tranche ensuite.

![Arbre de décision : des données tabulaires ? non : du texte ? oui, Naïve Bayes ou régression logistique sur TF-IDF ; non, un réseau de neurones. Oui : chaque décision doit-elle être expliquée ? oui, petit arbre ou régression logistique ; non : peu d'exemples, peu de features, frontière courbe ? oui, SVM RBF ou kNN après standardisation ; non, gradient boosting ou forêt](figures/arbre_modele.png)

*À regarder : la première question écarte ce qui n'est pas tabulaire, la deuxième met l'explicabilité avant le score, la troisième choisit entre les méthodes à distances et les ensembles d'arbres.*

## Les pièges classiques ⚠️ (récapitulatif)

| Piège | Exemple | Ce qu'il faut faire |
|---|---|---|
| passer une seule feature ou un seul exemple en une dimension | `model.predict(3.0)`, `model.fit(x, y)` avec `x` de forme `(n,)` | `X` toujours en deux dimensions : `x.reshape(-1, 1)` ou `[[3.0]]` |
| appeler `fit` ou `fit_transform` sur le test | `scaler.fit_transform(X_test)` | `fit` sur l'entraînement seul, puis `transform` partout ; mieux : un pipeline |
| prétraiter avant la validation croisée | `StandardScaler().fit_transform(X)` puis `cross_val_score(model, X_scaled, y)` | `cross_val_score(make_pipeline(StandardScaler(), model), X, y)` |
| lire `decision_function(X)[:, 1]` sur un problème binaire | `IndexError: too many indices` | à deux classes, un seul score par exemple, celui de `classes_[1]` |
| prendre un score ou un `predict_proba` non calibré pour une probabilité | « le SVM donne 0,9, donc 90 % de chances » | `CalibratedClassifierCV`, et une courbe de calibration sur une validation |
| croire que tout transformateur s'inverse | `PolynomialFeatures().inverse_transform(...)` : `AttributeError` | `hasattr(t, "inverse_transform")` ; `TransformedTargetRegressor` pour une cible |
| prendre `mean_test_score` pour un score de test | annoncer le `best_score_` d'une recherche comme la performance attendue | un test mis de côté avant la recherche, ou une validation croisée imbriquée |
| se tromper de nom dans une grille de pipeline | `{"alpha": [...]}` ou `{"ridge_alpha": [...]}` pour l'étape `ridge` | `{"ridge__alpha": [...]}` (deux tirets bas) ; vérifier avec `pipe.get_params().keys()` |
| une grille trop grande | 6 hyperparamètres × 10 valeurs × 5 folds : 5 millions d'entraînements | estimer le coût avant ; recherche au hasard, ou successive halving |
| tirer une régularisation uniformément | `uniform(0.001, 100)` : presque tous les tirages entre 1 et 100 | `loguniform(0.001, 100)` |
| oublier le mélange ou la stratification | `KFold(5)` sur des données triées par classe | `StratifiedKFold(5, shuffle=True, random_state=0)` |
| compter sur un ancien défaut | `KMeans(n_clusters=5)` en croyant faire dix initialisations | relire la documentation de **ta** version ; écrire les arguments importants |
| masquer les avertissements | `warnings.filterwarnings("ignore")` en tête de notebook | lire chaque `FutureWarning` et moderniser l'appel |
| sauvegarder le modèle sans son prétraitement ni ses versions | `joblib.dump(model[-1], ...)` sans noter les versions | le pipeline entier, et un fichier de versions et de métadonnées |
| charger un fichier `pickle` inconnu | un modèle téléchargé sur un forum | jamais ; `skops.io` ou ONNX pour partager |

## Liens avec les autres chapitres 🔗

- **0A** : les classes Python et l'héritage, pour l'adaptateur de 🐛 15.29.
- **Ch. 3** : precision, recall, courbes ROC et precision-recall, calibration : les mesures de `scoring`, et le choix du seuil.
- **Ch. 7, 12, 14** : k-means et DBSCAN, la PCA et la règle d'or, les ensembles, retrouvés au §15.5.
- **Ch. 8** : découpage, validation croisée, stratification, fuite de données et `clone`, écrits dans `mylearn.model_selection`.
- **Ch. 9** : Ridge, les features polynomiales et la régularisation, réglées ensemble en §15.9.5.
- **Ch. 13** : la régression logistique (score et sigmoïde), les SVM et leur `predict_proba`.
- **CP3** : le checkpoint de la partie III et son mini-projet, construits avec ces outils.
- **Ch. 20 et suivants** : PyTorch, où l'on retrouve les mêmes idées (séparer modèle et données, valider, régler, sauvegarder) sans l'interface `fit`/`predict`.
- **Bonus B7** : du notebook à la production (sérialisation, versions, API).

## Guide de lecture et de travail

**Lecture.** Les sections marquées ⏩ sont celles du **parcours rapide** (§15.2 à §15.4, §15.6, §15.9 à §15.9.3, §15.9.5 à §15.9.7, §15.10 et §15.12) ; les autres parcours lisent toute la fiche. Refais chaque mini-exemple sur papier, réponds à chaque ✋ avant de déplier sa réponse, et garde la documentation de scikit-learn 1.6 ouverte dans un onglet pendant le notebook.

**Parcours rapide.** Tous les quiz et les trois rappels, les exercices 15.1 et 15.2, l'oral 🗣️ 15.6 et le cas ⚖️ 15.7, puis, dans le notebook, 15.9, 15.10, 15.12, 15.17, 15.18, 15.22, 15.24, 15.25, 15.26, 15.28 et 15.30, sans oublier les cinq questions d'entretien. **Parcours maths** et **parcours code** : la liste exacte est dans `docs/PARCOURS.md`. Si tu sautes un exercice dont un autre a besoin, lis son corrigé.

## Pour aller plus loin

- F. Pedregosa et coll., [« Scikit-learn: Machine Learning in Python »](https://jmlr.csail.mit.edu/papers/v12/pedregosa11a.html), *JMLR* 12, 2011 : l'article qui présente la bibliothèque, à citer quand tu t'en sers ; et L. Buitinck et coll., [« API design for machine learning software: experiences from the scikit-learn project »](https://arxiv.org/abs/1309.0238), 2013 : la conception de l'interface (📄 15.8).
- J. Bergstra et Y. Bengio, [« Random search for hyper-parameter optimization »](https://www.jmlr.org/papers/v13/bergstra12a.html), *JMLR* 13, 2012 : pourquoi la recherche au hasard bat souvent la grille.
- P. Domingos, [« A few useful things to know about machine learning »](https://doi.org/10.1145/2347736.2347755), *Communications of the ACM* 55 (10), 2012 : douze leçons de pratique, courtes et toujours justes.
- Le [MOOC « Machine learning in Python with scikit-learn »](https://www.fun-mooc.fr/fr/cours/machine-learning-python-scikit-learn/) de l'Inria (gratuit, par des mainteneurs de la bibliothèque ; notebooks sur [GitHub](https://github.com/INRIA/scikit-learn-mooc)) : tout ce chapitre, en plus détaillé.
- scikit-learn, [guide utilisateur](https://scikit-learn.org/1.6/user_guide.html) et page [« Common pitfalls and recommended practices »](https://scikit-learn.org/1.6/common_pitfalls.html) (version 1.6).

<details>
<summary>📚 Pour aller plus loin — successive halving et optimisation bayésienne (≈ 2 min)</summary>

Le **successive halving** (*réduction de moitié successive* : `HalvingGridSearchCV` et `HalvingRandomSearchCV`, à activer par `from sklearn.experimental import enable_halving_search_cv`) évalue tous les candidats avec peu de ressources (peu d'exemples, peu d'arbres), garde le meilleur tiers (`factor=3`), et recommence avec trois fois plus de ressources : 🧮 15.5 g) te fait calculer son coût. L'**optimisation bayésienne** et ses cousines choisissent chaque nouvel essai d'après les résultats des précédents ; la bibliothèque la plus utilisée est **Optuna** (Akiba et coll., KDD 2019), dont l'algorithme par défaut est TPE, et qui sait arrêter tôt les essais sans avenir. Bergstra et Bengio demandent de comparer toute méthode plus fine à la recherche au hasard, qui reste souvent celle qu'on lance en premier. *Sources :* [`HalvingGridSearchCV` (1.6)](https://scikit-learn.org/1.6/modules/generated/sklearn.model_selection.HalvingGridSearchCV.html) ; [T. Akiba et coll., « Optuna », KDD 2019 (arXiv:1907.10902)](https://arxiv.org/abs/1907.10902).

</details>

<details>
<summary>📚 Pour aller plus loin — ce qui a encore changé depuis 2018 (≈ 3 min)</summary>

- **seaborn** : `sns.set()` n'est plus qu'un alias de `sns.set_theme()`, que seaborn recommande ([doc](https://seaborn.pydata.org/generated/seaborn.set_theme.html)).
- **Le hasard de NumPy** : `np.random.default_rng(graine)`, plutôt que l'état global `np.random.seed` ([NumPy, « Random sampling »](https://numpy.org/doc/stable/reference/random/index.html)).
- **AdaBoost** : en 0.19, la variante par défaut (SAMME.R) exigeait `predict_proba`, d'où l'`algorithm='SAMME'` des vieux codes autour d'un `RidgeClassifier` ; SAMME.R a été dépréciée en 1.4 puis retirée, et `algorithm` lui-même est déprécié en 1.6 (retrait prévu en 1.8) ; `base_estimator`, déprécié en 1.2, est retiré en 1.4 ([`AdaBoostClassifier` 1.6](https://scikit-learn.org/1.6/modules/generated/sklearn.ensemble.AdaBoostClassifier.html)).
- **`GridSearchCV`** : l'affichage d'un estimateur ne montre que les arguments différents du défaut (`print_changed_only=True`), et un notebook l'affiche en schéma interactif ; `best_parameters_` n'a jamais été un attribut, même en 0.19 (la documentation de 0.19 l'écrivait par erreur dans la description de `refit`) : c'est `best_params_` ([`GridSearchCV` 0.19](https://scikit-learn.org/0.19/modules/generated/sklearn.model_selection.GridSearchCV.html)).
- **Composer** : `ColumnTransformer` (0.20), `make_column_selector`, `get_feature_names_out` (1.0), `set_output(transform="pandas")` (1.2) ([guide « Pipelines and composite estimators »](https://scikit-learn.org/1.6/modules/compose.html)).
- **Frontières et seuils** : `DecisionBoundaryDisplay` (1.1), `TunedThresholdClassifierCV` et `FixedThresholdClassifier` (1.5) ; pour un simple score, la documentation conseille `decision_function` plutôt que le `predict_proba` de `SVC(probability=True)` ([guide « Support Vector Machines »](https://scikit-learn.org/1.6/modules/svm.html)).
- **Persistance** : le guide compare `pickle`/`joblib` (simple, même environnement exigé), `cloudpickle`, `skops.io` (plus sûr) et ONNX (prédire sans Python) ([« Model persistence »](https://scikit-learn.org/1.6/model_persistence.html)).
- **Clustering** : `HDBSCAN` est dans scikit-learn depuis la version 1.3 ; `MinMaxScaler(clip=True)` depuis 0.24.

</details>

<details>
<summary>📖 Si tu lis Glassner — chapitre 15 (vol. 1, p. 563-654)</summary>

**Correspondance.** Les sections 15.1 à 15.12 de la fiche portent les numéros du livre ; §15.5 de la fiche rassemble en un tableau les §15.5 (clustering), §15.7 (« *data refinement* », la PCA) et §15.8 (ensembles) du livre. Les sections 15.13 à 15.16 (données hétérogènes, seuil et calibration, sauvegarde, ton propre estimateur), les encadrés 🧮 et le récapitulatif des pièges n'existent que dans la fiche. Le chapitre (92 pages, beaucoup de code et de figures, peu de maths) avance en trois temps : l'interface commune (§15.1 à §15.4), une visite des familles d'outils avec un petit exemple chacune (§15.5 à §15.8), puis l'automatisation (§15.9 à §15.11). Ses exemples, que le notebook refait avec la version 1.6 : une droite de Ridge ajustée à cent points autour d'un sinus (figures 15.2-15.3, 📦 15.9) ; un k-means de 2 à 9 clusters sur sept nuages gaussiens, jugé à l'œil (figures 15.4-15.5, 📦 15.13) ; un `MinMaxScaler` dont le test sort de $[0, 1]$, puis l'exemple de la circulation du ch. 12 et la droite repassée par `inverse_transform` (figures 15.7 à 15.12, 📦 15.14, ✏️ 15.3) ; un ellipsoïde 3D réduit par une PCA blanchie (figures 15.13-15.14, 📦 15.15) ; AdaBoost de `RidgeClassifier` puis d'arbres sur cinq spirales (figures 15.15 à 15.17, 🔬 15.16) ; `RidgeClassifierCV` et `StratifiedKFold` (📦 15.17) ; une grille `alpha` × `solver` de 18 modèles sur des demi-lunes (📦 15.18) ; quatre hyperparamètres à six valeurs, « 54 jours » (🧮 15.5) ; un pipeline `PolynomialFeatures` + `RidgeClassifier` sur 28 combinaisons (figures 15.28 à 15.35, 📦 15.22) ; les surfaces de `decision_function` en 3D (figures 15.36-15.37, 📦 15.21) ; la transformation dans la boucle de validation croisée (figure 15.38, 🔬 15.24) ; des cercles générés dans le sens des aiguilles d'une montre et coupés sans mélange (figures 15.39 à 15.41, 📦 15.11). Le livre compare `fit` à un tailleur qui prend les mesures d'un client (p. 578), renvoie à des notebooks de l'auteur écrits pour 0.19 (ne les fais pas tourner tels quels) et, pour aller plus loin, aux livres de Müller et Guido (2016) et de Raschka (2015) (p. 652).

**Le livre, corrigé.** Les sept encadrés de la fiche d'origine, résumés ; le texte complet est dans `annexes/errata_livre.md#ch15`.

> ⚠️ **Le livre, corrigé — decision_function et l'exemple du tigre** — p. 582 et 641 : à deux classes, `decision_function` rend **un seul** score par exemple, de forme `(n,)` (§15.4.4) ; p. 581 : un modèle qui donne 49 % au tigre et 48 % au léopard prédit le **tigre**.

> ⚠️ **Le livre, corrigé — tous les transformateurs n'ont pas d'inverse_transform** — p. 594 : environ la moitié n'en ont pas (⚠️ du §15.6.1).

> ⚠️ **Le livre, corrigé — la PCA ne retire pas de features, le blanchiment ne l'améliore pas** — p. 599 : elle fabrique des combinaisons de toutes les features ; le blanchiment ne change pas les directions (⚠️ du §15.5).

> ⚠️ **Le livre, corrigé — AdaBoost pondère, et garde parfois moins de 50 membres** — p. 604-605 : vote pondéré par $\alpha_m$, `n_estimators` est un maximum ; p. 601-602 : les ensembles sont au ch. 14 de ce volume, pas au ch. 13 (⚠️ du §15.5).

> ⚠️ **Le livre, corrigé — RidgeClassifierCV** — p. 607 : la validation croisée a lieu dans `fit` et choisit `alpha` ; `score` rend l'accuracy du modèle entraîné ; le défaut est un leave-one-out efficace, pas 8 folds (§15.9.1). Le renvoi au ch. 8 pour la fuite (p. 609) est juste ; le cas du prétraitement est au §12.10.

> ⚠️ **Le livre, corrigé — le degré 0 n'est pas une droite** — légende de la figure 15.35 (p. 640) : le degré 0 ne garde qu'une colonne de 1 (⚠️ du §15.9.5).

> ⚠️ **Le livre, corrigé — un score n'est pas une probabilité** — p. 643 : la surface de `decision_function` d'un `RidgeClassifier` montre des scores (écrêtés à $[-1, 1]$ pour la figure), pas des probabilités (§15.4.4, §15.9.6).

**Ce que le livre fait autrement.** Il emploie « estimateur » pour le seul apprentissage supervisé (p. 574) ; il pense que les versions suivantes resteront compatibles avec son code (p. 567) ; il explique que `GridSearchCV` reçoit « la routine qui crée l'objet » (p. 620-621), là où la bibliothèque **clone** l'objet qu'on lui passe (§15.9.3) ; il appelle « données de test » les folds de validation de `cv_results_` (p. 625), et la légende de sa figure 15.27 parle de résultats « d'entraînement » pour ces scores de validation ; il conseille de ne jamais mettre un modèle `...CV` dans une recherche (p. 614), ce qui n'est pas une règle (§15.9.7) ; il ne suggère qu'en passant une mise à l'échelle après `PolynomialFeatures` (p. 646) ; il ne parle ni de seuil, ni de calibration, ni de données hétérogènes, ni de sauvegarde. Ses appels de 0.19 qui ne tournent plus : `predict(x_left)` sur un nombre seul (p. 579), `best_parameters_` (p. 622-624), `mean_train_score` sans `return_train_score` (p. 624), `load_boston` (p. 647-648) ; ceux qui tournent mais ont changé : `sns.set()`, `np.random.seed(42)` (p. 572, 577), `KMeans(n_clusters=...)` (p. 583), `AdaBoostClassifier(RidgeClassifier(), algorithm='SAMME')` (p. 603), 3 folds par défaut (p. 615), `normalize=False` affiché par `best_estimator_` (p. 624).

**Coquilles et renvois.** Voir `annexes/errata_livre.md#ch15`.

</details>
