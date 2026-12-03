# Cheatsheet scikit-learn

> Aide-mémoire rempli au fil des chapitres (1, 3, 6 à 10, puis 12 à 15). Une ligne = une commande utile + ce qu'elle fait.

## L'API commune (fit, predict, transform)

| Code | Effet |
|---|---|
| `model = DecisionTreeClassifier(max_depth=2, random_state=0)` | crée le modèle : on fixe les **hyperparamètres** (ch. 1) |
| `model.fit(X_train, y_train)` | entraîne : apprend les **paramètres** ; `X` de forme `(n_samples, n_features)`, `y` de forme `(n_samples,)` ; renvoie le modèle |
| `model.predict(X_new)` | prédit un label par ligne de `X_new` |
| `model.score(X_test, y_test)` | accuracy pour un classifieur (R² pour une régression, ch. 9) |
| `model.predict_proba(X_new)` | une « probabilité » par classe, dans l'ordre de `model.classes_` ; à lire avec prudence : pour un arbre, ce sont les proportions de classes de la feuille atteinte (1.19) |
| `groups = KMeans(n_clusters=3, n_init=10, random_state=0).fit_predict(X)` | non supervisé : `fit` ne reçoit que `X`, et `fit_predict` renvoie un groupe par ligne |
| `model.tree_`, `model.coefs_`, `model.classes_`, `model.n_features_in_` | ce qui a été appris : les attributs appris finissent par un tiret bas |
| `model.predict(np.array([[3.0]]))`, `x.reshape(-1, 1)` | `X` toujours en deux dimensions : un nombre seul lève `ValueError: Expected 2D array` (ch. 15) |
| `model.decision_function(X)` | le score : forme `(n,)` à deux classes (celui de `classes_[1]`, la classe prédite si > 0), `(n, K)` sinon ; pas de `predict_proba` pour `RidgeClassifier` (ch. 15) |
| `sklearn.__version__`, `sklearn.show_versions()` | la version installée, et celles de Python, NumPy, SciPy… ; lire la documentation **de cette version** (`scikit-learn.org/1.6/`) |
| `AdaBoostClassifier(estimator=RidgeClassifier())` | le modèle de base s'appelle `estimator` (`base_estimator` retiré en 1.4) ; `algorithm` est déprécié en 1.6 ; `len(model.estimators_)` compte les membres gardés |

## Découper les données

| Code | Effet |
|---|---|
| `from sklearn.model_selection import train_test_split` | le hold-out (ch. 8) |
| `X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=0)` | 20 % de test, $\lceil 0{,}2 \cdot n \rceil$ exemples (arrondi vers le haut) ; `random_state` rend le découpage reproductible ; l'ordre de sortie est train, test pour chaque tableau |
| `train_test_split(X, y, test_size=0.2, stratify=y, random_state=0)` | découpage stratifié : chaque classe garde sa proportion (refusé avec `shuffle=False`) |
| `train_test_split(X, y, test_size=0.2, shuffle=False)` | les **dernières** lignes en test, sans mélange : pour une série temporelle seulement (un fichier trié par classe donnerait un test d'une seule classe) |
| `KFold(n_splits=5, shuffle=True, random_state=0)` | k-fold, mélangée une fois ; `for train_idx, val_idx in cv.split(X):` donne les indices de chaque tour ; sans `shuffle`, des folds consécutifs, les premiers ayant un exemple de plus |
| `StratifiedKFold(n_splits=5)` ; `cv.split(X, y)` | k-fold stratifiée : chaque fold garde les proportions des classes (avertissement si une classe a moins de 5 membres) |
| `GroupKFold(n_splits=5)` ; `cv.split(X, y, groups)` | un groupe (patient, client, décennie) entier par fold ; `shuffle=True` depuis la version 1.6 ; `StratifiedGroupKFold` stratifie en plus |
| `GroupShuffleSplit(n_splits=1, test_size=0.25, random_state=0)` ; `train, test = next(cv.split(X, y, groups))` | un seul découpage entraînement-test par groupes : les quasi-doublons d'un même objet restent du même côté (🐛 29.13) |
| `TimeSeriesSplit(n_splits=5, gap=0)` | découpages chronologiques : l'entraînement toujours **avant** la validation, et de plus en plus long ; `gap` retire des exemples entre les deux |
| `RepeatedStratifiedKFold(n_splits=5, n_repeats=10, random_state=0)` | k-fold répétée, en remélangeant à chaque répétition (`RepeatedKFold` sans stratification) |
| `LeaveOneOut()` | un exemple par fold : $n$ entraînements |

## Prétraitement

| Code | Effet |
|---|---|
| `PolynomialFeatures(degree=3, include_bias=False).fit_transform(X)` | toutes les puissances et tous les produits des features jusqu'au degré 3 (ch. 9) ; `get_feature_names_out()` nomme les colonnes (`x0`, `x1`, `x0^2`, `x0 x1`, `x1^2`…) ; à standardiser ensuite si un modèle pénalisé suit |
| `scaler = StandardScaler().fit(X_train)` ; `scaler.transform(X)` ; `scaler.inverse_transform(Z)` | z-score avec la moyenne et l'écart-type (ddof = 0) de l'entraînement : `mean_`, `var_`, `scale_` ; une colonne constante est centrée, pas divisée (ch. 12) |
| `MinMaxScaler(feature_range=(0, 1), clip=False)` | min-max avec le minimum et le maximum de l'entraînement (`data_min_`, `data_max_`) ; les données nouvelles ne sont bornées qu'avec `clip=True` (ch. 12) |
| `RobustScaler()`, `MaxAbsScaler()` | médiane et écart interquartile (robuste aux points aberrants) ; division par la plus grande valeur absolue (garde les zéros des matrices creuses) |
| `Normalizer(norm="l2")` | chaque **ligne** divisée par sa norme : rien n'est appris des autres exemples (ch. 12) |
| `PowerTransformer()`, `QuantileTransformer(output_distribution="normal")` | rendre une distribution plus proche d'une loi normale (transformations non linéaires) |
| `SimpleImputer(strategy="median", add_indicator=True)` | remplace chaque NaN par la médiane de sa colonne (`statistics_`) et ajoute les colonnes indicatrices ; `"mean"`, `"most_frequent"`, `"constant"` (`fill_value=`) |
| `KNNImputer(n_neighbors=5)` ; `from sklearn.experimental import enable_iterative_imputer`, puis `IterativeImputer()` | imputer par la moyenne des voisins, ou en prédisant chaque feature à partir des autres (expérimental) |
| `OrdinalEncoder(categories=[["faible", "moyen", "fort"]])` | un entier par catégorie, dans l'ordre donné (par défaut : l'ordre de tri de Python) ; `categories_` |
| `OneHotEncoder(drop="first", handle_unknown="ignore", sparse_output=False)` | une colonne 0/1 par catégorie (moins la première avec `drop`) ; catégorie inconnue → bloc de zéros ; `min_frequency=`, `max_categories=` regroupent les catégories rares ; `get_feature_names_out(["island"])` → `island_Dream`… |
| `TargetEncoder()` (version 1.3) | chaque catégorie remplacée par une moyenne rétrécie de la cible ; `fit_transform` fait un cross fitting interne, à préférer à `fit(X, y).transform(X)` sur l'entraînement |
| `VarianceThreshold(threshold=0.01)` | retire les colonnes de variance trop faible (à régler sur des données à la même échelle) |
| `SelectKBest(f_classif, k=5)`, `SelectKBest(mutual_info_classif, k=5)` | garde les $k$ features au meilleur score univarié (test F, information mutuelle) ; à apprendre sur l'entraînement seul |
| `RFE(estimator, n_features_to_select=5)` | élimination récursive : retire une à une les features les moins utiles pour le modèle |
| `PCA(n_components=0.9, whiten=False, svd_solver="full")` | PCA (ch. 12) : `components_` (une composante par ligne), `explained_variance_`, `explained_variance_ratio_`, `mean_` ; un `float` garde le plus petit $k$ qui dépasse la part demandée ; `inverse_transform(Z)` reconstruit |
| `TSNE(n_components=2, perplexity=30, max_iter=1000, random_state=0).fit_transform(X)` | carte 2D qui garde les voisinages (`sklearn.manifold`) ; pas de `transform` ; `max_iter` s'appelait `n_iter` avant la version 1.5 |
| `umap.UMAP(n_neighbors=15, random_state=0).fit_transform(X)` | UMAP (bibliothèque `umap-learn`) : même usage, avec un `transform` pour des points nouveaux |
| `scaler.set_output(transform="pandas")` ; `sklearn.set_config(transform_output="pandas")` | des `DataFrame` aux colonnes nommées en sortie des transformateurs (version 1.2 ; `"polars"` depuis la 1.4) |
| `TransformedTargetRegressor(regressor=model, transformer=StandardScaler())` | transforme la cible pour l'entraînement et ramène les prédictions dans ses unités (`sklearn.compose`) |

## Modèles courants

| Code | Effet |
|---|---|
| `DecisionTreeClassifier(max_depth=2, random_state=0)` | arbre de décision (ch. 1 en boîte noire ; détail plus bas, ch. 13) |
| `KMeans(n_clusters=3, n_init=10, random_state=0)` | clustering en $k$ groupes (ch. 1, ch. 7) ; mettre les features à la même échelle avant |
| `MLPClassifier(hidden_layer_sizes=(128,), max_iter=30, random_state=0)` | réseau de neurones à une couche cachée de 128 neurones (ch. 1, ch. 16) ; poids dans `coefs_`, biais dans `intercepts_` |
| `KMeans(n_clusters=3, random_state=0).fit(X)` | depuis la version 1.4, `n_init="auto"` : un seul départ avec k-means++ (la règle complète, selon `init` : 7.9) ; attributs `cluster_centers_`, `labels_`, `inertia_`, `n_iter_` (ch. 7) |
| `KMeans(..., init=C0, n_init=1, algorithm="lloyd", tol=1e-4)` | centres de départ imposés (un tableau `(k, n_features)`) : un seul départ, résultat reproductible (7.26) |
| `from sklearn.cluster import kmeans_plusplus` ; `centers, indices = kmeans_plusplus(X, n_clusters=3, random_state=0)` | seulement l'initialisation k-means++ (version « gloutonne ») |
| `DBSCAN(eps=0.5, min_samples=5).fit_predict(X)` | clustering par densité : pas de $k$, bruit noté −1, `min_samples` compte le point lui-même ; pas de `predict` ; standardiser d'abord (ch. 7) |
| `HDBSCAN(min_cluster_size=5).fit_predict(X)` | DBSCAN pour toutes les valeurs de `eps` à la fois : clusters de densités différentes ; −1 bruit, −2 valeur infinie, −3 valeur manquante ; depuis la version 1.3 |
| `NearestCentroid().fit(X, y)` | centroïde le plus proche (`sklearn.neighbors`) : `centroids_`, `classes_` ; ses `decision_function` et `predict_proba` (1.6) normalisent par l'écart-type intra-classe |
| `OneVsRestClassifier(LinearSVC())`, `OneVsOneClassifier(SVC())` | imposer une stratégie multi-classe (`sklearn.multiclass`) ; inutile en général : tous les classifieurs de scikit-learn gèrent plusieurs classes d'office (`SVC` fait de l'OvO, `LinearSVC` de l'OvR) |
| `MultiOutputClassifier(model)`, `ClassifierChain(model)` | multi-étiquette : `y` est une matrice binaire `(n_samples, n_labels)` ; un modèle par label, ou une chaîne où chaque modèle reçoit en plus les labels des précédents à l'entraînement, leurs prédictions au moment de prédire |
| `LinearRegression().fit(X, y)` | moindres carrés (ch. 9) : `coef_` (un poids par feature), `intercept_` ; `score` donne le R² |
| `Ridge(alpha=1.0)` | pénalité L2 : minimise $\lVert y - Xw - b \rVert^2 + \alpha \lVert w \rVert^2$ (une **somme** de carrés), l'ordonnée à l'origine n'est pas pénalisée ; standardiser les features avant ; `RidgeCV(alphas=...)` choisit `alpha` par validation croisée |
| `Lasso(alpha=0.1)`, `ElasticNet(alpha=0.1, l1_ratio=0.5)` | pénalité L1 (ou mélange L1 + L2) : minimise $\frac{1}{2n}\lVert y - Xw - b \rVert^2 + \alpha \lVert w \rVert_1$, donc un même `alpha` n'a pas la force qu'il a dans `Ridge` ; beaucoup de `coef_` exactement nuls ; `ElasticNet` remplace la pénalité par $\alpha\rho\lVert w \rVert_1 + \frac{\alpha(1 - \rho)}{2}\lVert w \rVert^2$, avec $\rho$ = `l1_ratio` ; `LassoCV` ; un `ConvergenceWarning` se règle en standardisant ou en augmentant `max_iter` |
| `alphas, coefs, _ = lasso_path(X, y)` | chemin de régularisation : les poids pour 100 valeurs décroissantes d'`alpha`, `coefs` de forme `(n_features, n_alphas)` ; pas d'ordonnée à l'origine : centrer `X` et `y` avant |
| `BayesianRidge().fit(X, y)` ; `model.predict(X_new, return_std=True)` | régression linéaire bayésienne (ch. 9) : prior gaussien sur les poids, précisions du bruit (`alpha_`, ce n'est pas une force de pénalité) et du prior (`lambda_`) estimées sur les données ; `return_std` donne l'incertitude de chaque prédiction |
| `MLPRegressor(early_stopping=True, validation_fraction=0.1, n_iter_no_change=10)` | early stopping intégré : 10 % de l'entraînement mis de côté, arrêt après 10 epochs sans gain de plus de `tol`, meilleurs poids repris ; même idée dans `SGDRegressor` et `HistGradientBoostingRegressor` (`early_stopping="auto"` : actif au-delà de 10 000 exemples) |
| `Perceptron(max_iter=100, shuffle=False, tol=None).fit(X, y)` | le perceptron de Rosenblatt (ch. 10), règle classique, exemples dans l'ordre ; les valeurs par défaut (`max_iter=1000`, `tol=1e-3`, `shuffle=True`) mélangent et s'arrêtent tôt ; `coef_` de forme `(1, n_features)` pour deux classes, `intercept_` de forme `(1,)` |
| `Perceptron(...).n_iter_` | le nombre d'epochs faites : avec `tol=None`, toujours `max_iter`, même si le perceptron a convergé avant (ch. 10) |
| `Perceptron(...).partial_fit(X, y, classes=[0, 1])` | une epoch de plus à chaque appel (`classes` obligatoire au premier) : pour suivre l'entraînement epoch par epoch (10.13, 10.19) |
| `Perceptron(...).fit(X, y, coef_init=c0, intercept_init=b0)` | partir de poids donnés au lieu de zéro (10.17) |
| `Perceptron()` sur trois classes ou plus | un-contre-tous automatique : `coef_` de forme `(n_classes, n_features)`, les mêmes scores qu'un `OneVsRestClassifier` de perceptrons (10.24) ; `Perceptron()` équivaut à `SGDClassifier(loss="perceptron", eta0=1, learning_rate="constant", penalty=None)` |
| `KNeighborsClassifier(n_neighbors=5, weights="uniform", metric="euclidean", algorithm="brute")` | k plus proches voisins (ch. 13) : `fit` mémorise ; `kneighbors(X)` donne `(dist, ind)` triés ; `weights="distance"` vote en $1/d$ ; standardiser avant (`make_pipeline(StandardScaler(), KNeighborsClassifier())`) ; `kneighbors(X)` sur l'entraînement compte chaque point comme son propre voisin (`kneighbors()` sans argument l'exclut) |
| `SVC(kernel="rbf", C=1.0, gamma="scale")` | SVM à noyau (ch. 13) : `support_vectors_`, `n_support_`, `decision_function` ; `gamma="scale"` vaut $1/(p\ \mathrm{Var}(\mathbf{X}))$ ; un contre un pour plusieurs classes ; `probability=True` calibre par une validation croisée interne (lent ; déprécié en 1.9 : `CalibratedClassifierCV(SVC(), ensemble=False)`) ; entraînement au moins quadratique en $n$ |
| `SVC(kernel="linear", C=...)`, `LinearSVC(C=...)` | SVM linéaire : `coef_` et `intercept_` ; `LinearSVC` (un contre tous, hinge loss au carré par défaut) passe à de grands $n$ |
| `GridSearchCV(make_pipeline(StandardScaler(), SVC()), {"svc__C": np.logspace(-2, 3, 6), "svc__gamma": np.logspace(-3, 1, 5)}, cv=5)` | régler C et $\gamma$ ensemble sur une grille logarithmique (ch. 13, ch. 15) ; `best_params_`, `cv_results_` |
| `DecisionTreeClassifier(criterion="gini", max_depth=None, min_samples_leaf=1, ccp_alpha=0.0, random_state=0)` | arbre CART (ch. 13) : `criterion="entropy"` ou son alias `"log_loss"` (entropie en bits) ; `get_depth()`, `get_n_leaves()`, `feature_importances_` (MDI, biaisée) ; `tree_.feature`, `tree_.threshold`, `tree_.impurity`, `tree_.children_left` ; features mélangées à chaque nœud : fixer `random_state` |
| `plot_tree(tree, feature_names=..., class_names=..., filled=True)` ; `export_text(tree, feature_names=...)` | dessiner l'arbre ; ses règles en texte (`sklearn.tree`) |
| `tree.cost_complexity_pruning_path(X, y)` | `ccp_alphas` et `impurities` : les valeurs de `ccp_alpha` où l'arbre perd une branche, à essayer en validation croisée |
| `DecisionTreeRegressor(criterion="squared_error", max_depth=3)` | arbre de régression : chaque feuille prédit la moyenne de ses cibles ; aucune extrapolation |
| `GaussianNB(var_smoothing=1e-9)` | Naïve Bayes gaussien (ch. 13) : `theta_`, `var_` (ddof = 0, plus `epsilon_`), `class_prior_` ; `predict_joint_log_proba` |
| `MultinomialNB(alpha=1.0)`, `ComplementNB()`, `BernoulliNB()` | Naïve Bayes pour des comptes (lissage $\alpha$, `feature_log_prob_`, `class_log_prior_`), sa variante robuste au déséquilibre, et des features 0/1 |
| `CountVectorizer()`, `TfidfVectorizer()` | du texte aux comptes de mots (sac de mots), ou aux poids TF-IDF ($\ln\frac{1 + n}{1 + \mathrm{df}} + 1$, vecteurs normés) ; `get_feature_names_out()` ; vocabulaire appris sur l'entraînement (`sklearn.feature_extraction.text`) |
| `LogisticRegression(C=1.0, max_iter=100)` | régression logistique (ch. 13) : pénalité L2 **active par défaut** ($C$ = inverse de la force ; `C=np.inf` pour l'enlever ; `penalty=None` est déprécié depuis la version 1.8) ; `coef_` de forme `(1, n_features)` pour deux classes ; multinomiale (softmax) pour trois classes ou plus ; standardiser, sinon `ConvergenceWarning` |
| `BaggingClassifier(estimator=DecisionTreeClassifier(), n_estimators=10, oob_score=True)` | bagging (ch. 14) : chaque membre sur un bootstrap ; vote souple ; `estimators_`, `estimators_samples_`, `oob_score_` |
| `RandomForestClassifier(n_estimators=100, max_features="sqrt", oob_score=True, n_jobs=-1, random_state=0)` | forêt aléatoire (ch. 14) : `max_features` features tirées à chaque nœud ; `feature_importances_` (MDI, sur l'entraînement) ; `RandomForestRegressor` prend `max_features=1.0` par défaut |
| `ExtraTreesClassifier(n_estimators=100, random_state=0)` | ExtraTrees : seuils tirés au hasard, `bootstrap=False` par défaut |
| `AdaBoostClassifier(n_estimators=50, learning_rate=1.0)` | AdaBoost SAMME sur des souches (ch. 14) ; `estimator_weights_`, `estimator_errors_`, `staged_predict` ; le paramètre `algorithm` est déprécié depuis la version 1.6 |
| `GradientBoostingRegressor(n_estimators=100, learning_rate=0.1, max_depth=3, subsample=1.0)` | gradient boosting (ch. 14) : `train_score_`, `staged_predict` ; `criterion="friedman_mse"` par défaut ; `n_iter_no_change` et `validation_fraction` pour l'early stopping |
| `HistGradientBoostingRegressor(max_iter=100, learning_rate=0.1, max_leaf_nodes=31, early_stopping="auto")` | gradient boosting par histogrammes (ch. 14) : NaN acceptés, `categorical_features`, early stopping par défaut au-delà de 10 000 exemples ; `n_iter_` |
| `xgboost.XGBRegressor(n_estimators=1000, learning_rate=0.05, early_stopping_rounds=20)` puis `.fit(X_tr, y_tr, eval_set=[(X_val, y_val)], verbose=False)` | XGBoost (ch. 14, 📦 14.26) : depuis la version 2, `early_stopping_rounds` se passe au **constructeur** (`fit` le refuse) ; `best_iteration` compte à partir de **0** (le nombre d'arbres retenus est `best_iteration + 1`) ; `predict` utilise les arbres jusqu'au meilleur |
| `lightgbm.LGBMRegressor(n_estimators=1000, learning_rate=0.05, verbose=-1)` puis `.fit(X_tr, y_tr, eval_set=[(X_val, y_val)], callbacks=[lightgbm.early_stopping(20)])` | LightGBM (ch. 14, 📦 14.26) : l'early stopping passe par un *callback* ; `best_iteration_` compte à partir de **1** (c'est le nombre d'arbres retenus) ; `verbose=-1` coupe ses messages |
| `VotingClassifier([("lr", lr), ("rf", rf)], voting="soft")`, `StackingClassifier(estimators, final_estimator=LogisticRegression())` | faire voter des modèles différents ; les empiler par un méta-modèle entraîné sur des prédictions de validation croisée |
| `permutation_importance(model, X_val, y_val, n_repeats=10, random_state=0)` | importance par permutation (`sklearn.inspection`) : `importances_mean`, `importances_std` |

## Pipeline et ColumnTransformer

| Code | Effet |
|---|---|
| `make_pipeline(StandardScaler(), NearestCentroid())` | enchaîne prétraitement et modèle ; dans `cross_val_score`, chaque étape est réajustée sur la seule partie d'entraînement de chaque tour : pas de fuite (ch. 8, ch. 15) |
| `make_pipeline(PolynomialFeatures(2), LinearRegression())` | régression polynomiale (8.16) |
| `make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), LogisticRegression())` | imputation, mise à l'échelle et modèle réajustés ensemble dans chaque fold : la parade à la fuite par le prétraitement (ch. 12) |
| `Pipeline([("poly", PolynomialFeatures()), ("ridge", RidgeClassifier())])` | des étapes nommées ; `pipe.named_steps["ridge"]`, `pipe[-1]` ; `make_pipeline` nomme les étapes par leur classe en minuscules (ch. 15) |
| `GridSearchCV(pipe, {"poly__degree": [1, 2, 3], "ridge__alpha": [0.1, 1, 10]})` | régler un pipeline : `étape__paramètre`, deux tirets bas ; `pipe.get_params().keys()` liste les noms ; `{"scale": [StandardScaler(), "passthrough"]}` essaie une étape ou aucune |
| `ColumnTransformer([("num", num_pipe, make_column_selector(dtype_include="number")), ("cat", cat_pipe, make_column_selector(dtype_include=object))])` | une préparation par type de colonne, résultats côte à côte ; `remainder="drop"` par défaut (`"passthrough"` garde les autres colonnes) |
| `OneHotEncoder(handle_unknown="ignore", min_frequency=10)` | une catégorie inconnue devient une ligne de zéros ; les catégories rares sont regroupées |
| `prep.set_output(transform="pandas")`, `prep.get_feature_names_out()` | sortie en DataFrame ; noms des colonnes produites (`num__age`, `cat__ville_Lyon`) |
| `TransformedTargetRegressor(regressor=Ridge(), func=np.log, inverse_func=np.exp)` | apprendre sur une cible transformée et rendre les prédictions dans l'unité d'origine |

## Évaluation et validation croisée

| Code | Effet |
|---|---|
| `cross_val_score(model, X, y, cv=5)` | un score de validation par tour (le `score` du modèle, ou `scoring="f1_macro"`…) ; avec un entier, `StratifiedKFold` pour un classifieur et `KFold` sinon, **sans mélange** (ch. 8) |
| `cross_val_score(model, X, y, cv=KFold(5, shuffle=True, random_state=0))`, `cv=list_of_pairs` | imposer les folds : un découpeur, ou une liste de paires `(train_idx, val_idx)` ; `groups=` pour `GroupKFold` |
| `cross_validate(model, X, y, cv=5, return_train_score=True)` | un dictionnaire : scores de test et d'entraînement, temps d'entraînement et de prédiction |
| `from sklearn.base import clone` ; `clone(model)` | un modèle neuf, mêmes hyperparamètres, rien d'appris (ce que fait `cross_val_score` à chaque tour) |
| `model.get_params()`, `model.set_params(max_depth=3)` | lire et changer les hyperparamètres (ceux de `__init__`) |
| `cross_val_predict(model, X, y, cv=5)` | une prédiction par exemple, faite par le modèle du tour où il était en validation (prédictions « hors fold ») |
| `class MyModel(ClassifierMixin, BaseEstimator):` avec `__init__(self, n_neighbors=5): self.n_neighbors = n_neighbors` | brancher son propre modèle dans scikit-learn : mixins à gauche, `__init__` qui ne fait que ranger ses arguments sous leur nom, tout le travail dans `fit` (qui pose `classes_` et rend `self`) ; `TransformerMixin` pour un transformateur ; `sklearn.utils.estimator_checks.check_estimator` vérifie les conventions (15.29) |
| `validation_curve(model, X, y, param_name="ridge__alpha", param_range=alphas, cv=5)` | courbe de validation (ch. 9) : scores d'entraînement et de validation pour chaque valeur d'un hyperparamètre, deux tableaux `(n_valeurs, n_folds)` ; `ridge__alpha` désigne l'`alpha` de l'étape `ridge` d'un pipeline |
| `sizes, train_scores, val_scores = learning_curve(model, X, y, train_sizes=np.linspace(0.1, 1, 8), cv=5)` | courbe d'apprentissage (ch. 9) : les mêmes scores pour des jeux d'entraînement de plus en plus grands ; `sizes` donne les tailles en nombre d'exemples |
| `scoring="neg_mean_squared_error"`, `"neg_root_mean_squared_error"`, `"neg_mean_absolute_error"` | scikit-learn maximise toujours un score : les erreurs sont rendues **négatives** ; prendre `-scores` pour les lire |
| `permutation_test_score(model, X, y, cv=5, n_permutations=1000)` | le modèle fait-il mieux que le hasard ? permute les **labels** ; renvoie le score, les scores permutés et la p-valeur $(C + 1)/(n_{\text{perm}} + 1)$ |
| `scipy.stats.binomtest(min(b, c), b + c, 0.5).pvalue` | test exact de McNemar : deux classifieurs sur les mêmes exemples, $b$ et $c$ désaccords gagnés par chacun (ch. 8) |
| `from sklearn import metrics` | toutes les mesures d'évaluation (ch. 3) |
| `metrics.mean_squared_error`, `root_mean_squared_error`, `mean_absolute_error`, `r2_score` | mesures d'une régression (ch. 9) ; `root_mean_squared_error` existe depuis la version 1.4, et l'ancien `mean_squared_error(..., squared=False)` a disparu en 1.6 |
| `metrics.confusion_matrix(y_true, y_pred)` | matrice de confusion : vérité en lignes, prédiction en colonnes, labels triés (`[[TN, FP], [FN, TP]]` pour 0/1) ; `labels=[...]` impose l'ordre |
| `metrics.ConfusionMatrixDisplay.from_predictions(y_true, y_pred)` | dessine la matrice de confusion (axes « True label » et « Predicted label ») |
| `metrics.accuracy_score`, `precision_score`, `recall_score`, `f1_score`, `fbeta_score(..., beta=2)` | les mesures de base ; `pos_label=` choisit la classe positive, `zero_division=` la valeur d'un 0/0 |
| `precision_score(..., average="macro")` | plusieurs classes : `"macro"`, `"weighted"`, `"micro"` ou `None` (une valeur par classe) |
| `metrics.classification_report(y_true, y_pred, digits=3)` | precision, recall, F1 et support de chaque classe, accuracy, moyennes macro et pondérée |
| `metrics.classification_report(..., output_dict=True)` | le même rapport en dictionnaire : `report["Gentoo"]["recall"]`, `report["macro avg"]["f1-score"]` |
| `metrics.ConfusionMatrixDisplay.from_predictions(y_true, y_pred, normalize="true")` | chaque ligne divisée par son total : le recall de chaque classe sur la diagonale (`"pred"` : les precisions ; `"all"` : les probabilités jointes) |
| `tn, fp, fn, tp = metrics.confusion_matrix(y_true, y_pred, labels=[neg, pos]).ravel()` | les quatre cases d'une matrice binaire dans un ordre sûr, quels que soient les labels |
| `metrics.balanced_accuracy_score`, `matthews_corrcoef` | mesures robustes au déséquilibre des classes |
| `metrics.roc_curve(y_true, scores)` | FPR, TPR et seuils (le premier seuil vaut `np.inf`) ; `drop_intermediate=False` garde tous les points |
| `metrics.roc_auc_score(y_true, scores)` | aire sous la courbe ROC |
| `metrics.precision_recall_curve(y_true, scores)` | precision, recall (un point de plus que de seuils) et seuils croissants |
| `metrics.average_precision_score(y_true, scores)` | average precision (aire en escalier sous la courbe PR) |
| `metrics.RocCurveDisplay.from_predictions`, `PrecisionRecallDisplay.from_predictions` | tracer les courbes ROC et precision-recall |
| `from sklearn.calibration import calibration_curve, CalibrationDisplay` | diagramme de fiabilité : `calibration_curve(y_true, proba, n_bins=10)` ; par défaut `n_bins=5` (10 dans `mylearn.metrics.calibration_curve`) et `strategy="uniform"` |
| `metrics.brier_score_loss(y_true, proba)` | score de Brier |
| `metrics.log_loss(y_true, proba, labels=range(k))` | log loss, en nats : la cross-entropy moyenne ; probabilités coupées à $[\varepsilon ; 1 - \varepsilon]$ ; `labels` si une classe manque dans `y_true` (ch. 6) |
| `CalibratedClassifierCV(model, method="sigmoid")` | recalibrer un modèle (Platt ; `"isotonic"` avec beaucoup de données) |
| `metrics.silhouette_score(X, labels)`, `silhouette_samples(X, labels)` | coefficient de silhouette (moyen, ou par point) d'un clustering, entre −1 et 1 ; demande entre 2 et $n - 1$ clusters (ch. 7) |
| `metrics.davies_bouldin_score`, `calinski_harabasz_score` | autres critères internes d'un clustering (Davies-Bouldin : plus petit = mieux) |
| `metrics.adjusted_rand_score(y_true, labels)`, `homogeneity_score` | comparer un clustering à des labels de référence, quand on en a pour contrôler |

## Recherche d'hyperparamètres (ch. 15)

| Code | Effet |
|---|---|
| `search = GridSearchCV(model, param_grid={"alpha": [0.1, 1, 10]}, cv=5, scoring="accuracy", n_jobs=-1)` | toutes les combinaisons, chacune notée par validation croisée (5 folds par défaut), puis le meilleur réentraîné sur tout l'entraînement (`refit=True`) |
| `search.best_params_`, `search.best_score_`, `search.best_estimator_`, `search.best_index_` | le meilleur réglage (pas `best_parameters_`), sa moyenne de validation (optimiste), le modèle réentraîné, sa ligne |
| `pd.DataFrame(search.cv_results_)[["params", "mean_test_score", "std_test_score", "rank_test_score"]]` | toutes les lignes ; « test » = folds de validation ; `mean_train_score` seulement avec `return_train_score=True` |
| `RandomizedSearchCV(model, param_distributions={"alpha": loguniform(1e-3, 1e3)}, n_iter=40, random_state=0)` | des combinaisons tirées au hasard (10 par défaut) ; listes tirées sans remise si toutes les entrées sont des listes |
| `scipy.stats.loguniform(a, b)`, `uniform(loc, scale)`, `randint(low, high)` | distributions pour la recherche : log-uniforme ; uniforme sur $[\text{loc}, \text{loc} + \text{scale}]$ (piège) ; entiers de `low` à `high - 1` |
| `from sklearn.experimental import enable_halving_search_cv` puis `HalvingGridSearchCV(model, grid, factor=3)` | successive halving (expérimental) : beaucoup de candidats avec peu de ressources, puis le meilleur tiers avec trois fois plus |
| `cross_val_score(GridSearchCV(model, grid, cv=5), X, y, cv=3)` | validation croisée imbriquée : estime la performance de la procédure « rechercher, puis réentraîner » |

## Seuil, frontières, sauvegarde et versions (ch. 15)

| Code | Effet |
|---|---|
| `DecisionBoundaryDisplay.from_estimator(model, X, response_method="decision_function", plot_method="contourf")` | la frontière d'un modèle à deux features (`sklearn.inspection`, depuis 1.1) ; `disp.ax_` pour ajouter les points |
| `TunedThresholdClassifierCV(model, scoring="f1")`, `FixedThresholdClassifier(model, threshold=0.3)` | choisir le seuil de décision par validation croisée (`best_threshold_`) ou en imposer un (depuis 1.5) |
| `LogisticRegression(class_weight="balanced")` | poids $n/(K \cdot n_c)$ par classe, contre le déséquilibre ; mesurer alors recall, precision, `average_precision_score` |
| `joblib.dump(pipe, "model.joblib")`, `joblib.load("model.joblib")` | sauvegarder et recharger le pipeline entier, **avec les mêmes versions** (sinon `InconsistentVersionWarning`) ; jamais un fichier d'une source inconnue |
| `make_moons`, `make_circles`, `make_blobs`, `make_classification(n_informative=...)`, `fetch_openml(name=..., as_frame=True)` | datasets synthétiques réglables ; des milliers de datasets réels d'OpenML (`load_boston` n'existe plus depuis 1.2) |
