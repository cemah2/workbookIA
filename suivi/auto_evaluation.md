# Auto-évaluation des compétences

> **Modèle tenu par Claude : ne le remplis pas ici.** Ta copie personnelle est `mon_travail/suivi/auto_evaluation.md`, créée par `python tools/start_chapter.py --init`. Les sections des nouveaux chapitres y sont ajoutées automatiquement à la fin, sans toucher à ce que tu as déjà écrit.

À remplir à la fin de chaque chapitre, puis à revoir avant chaque checkpoint. Sois honnête : c'est un outil pour savoir quoi réviser, pas une note.

| Niveau | Signification |
|:-:|---|
| **0** | Je ne sais pas encore de quoi il s'agit. |
| **1** | Je reconnais la notion et je peux la décrire avec le cours sous les yeux. |
| **2** | Je sais l'appliquer seul sur un exercice standard. |
| **3** | Je sais l'expliquer à quelqu'un, l'implémenter from scratch et répondre en entretien. |

Les compétences de chaque chapitre (issues des objectifs de sa fiche) sont ajoutées par Claude à la génération du chapitre. Note la date à chaque évaluation pour voir ta progression : `2 (10/10) → 3 (02/11)`.

<!-- wb:section setup -->
## Mise en place

| Compétence | Niveau |
|---|:-:|
| Ouvrir un notebook dans Colab et exécuter toutes les cellules | |
| Activer un environnement virtuel et lancer Jupyter en local | |
| Utiliser `git pull` pour récupérer les nouveaux chapitres | |
| Lancer les tests `pytest` et lire leur résultat | |
<!-- wb:end setup -->
<!-- wb:section 0A -->
## 0A — Python, notebooks et outils

| Compétence | Niveau |
|---|:-:|
| Utiliser un notebook (Colab ou Jupyter) et le terminal : ordre d'exécution, « Run all », `wb.check`, pytest, git | |
| Écrire du Python lisible : types, structures de données, boucles, compréhensions, fonctions (lambda, `*args`, fermetures) | |
| Lire et écrire des classes (méthodes spéciales, héritage, générateurs), comme celles de scikit-learn et PyTorch | |
| Manipuler des arrays NumPy : formes, masques, broadcasting, réductions par axe, `reshape`, aléatoire reproductible | |
| Explorer un dataset avec pandas (sélection, valeurs manquantes, `groupby`) et le visualiser avec matplotlib | |
| Lire, écrire et sérialiser des fichiers (`pathlib`, JSON, pickle) ; extraire de l'information avec une regex | |
| Documenter, tester et versionner : docstring NumPy, doctest, pytest, commits propres | |
| Écrire des fonctions `mylearn` (`utils`) et les valider par des tests à oracle | |
<!-- wb:end 0A -->
<!-- wb:section 0B -->
## 0B — Maths du lycée au ML

| Compétence | Niveau |
|---|:-:|
| Calculer avec Σ, Π, puissances, valeur absolue, partie entière, coefficients binomiaux, suites géométriques | |
| Reconnaître et manipuler les fonctions usuelles : affine, polynôme, exp, logarithmes, sigmoïde, tanh, cosinus | |
| Calculer normes, distances, produits scalaires, cosinus, produits matrice-vecteur et matriciels, en vérifiant les formes | |
| Dériver (règles usuelles, règle de la chaîne) et trouver un minimum en annulant la dérivée | |
| Calculer dérivées partielles et gradient, lire des lignes de niveau, sommer sur les chemins d'un graphe de calcul | |
| Calculer probabilités, espérance et variance d'une variable discrète, et les confirmer par simulation | |
| Implémenter l'algèbre linéaire en Python pur (`linalg_basics`) et la valider contre NumPy | |
<!-- wb:end 0B -->
<!-- wb:section 1 -->
## 1 — Introduction au machine learning et au deep learning

| Compétence | Niveau |
|---|:-:|
| Expliquer la différence entre un système expert (règles écrites) et un modèle appris à partir d'exemples | |
| Employer le vocabulaire de base : échantillon, feature, label, paramètre, hyperparamètre, loss, learning rate, généralisation | |
| Classer une tâche : classification, régression, clustering, débruitage, réduction de dimension, génération, renforcement | |
| Charger et décrire les quatre fils rouges (Penguins, MNIST, Holmes et Verne, taches solaires) et lire leur data card | |
| Coder une boucle d'entraînement minimale et expliquer l'effet du learning rate | |
| Diagnostiquer une évaluation faussée : mémorisation, test vu à l'entraînement, fuite du label | |
| Situer les LLM, les modèles de diffusion et les modèles de fondation sur la carte du ML (réponse d'entretien en une minute) | |
<!-- wb:end 1 -->
<!-- wb:section 2 -->
## 2 — Hasard et statistiques de base

| Compétence | Niveau |
|---|:-:|
| Calculer à la main et en NumPy moyenne, médiane, mode, variance (ddof 0 ou 1), écart-type, percentiles et z-scores, et choisir entre moyenne et médiane | |
| Distinguer loi discrète (pmf) et densité (aire = probabilité), et reconnaître les lois uniforme, normale, de Bernoulli et catégorielle | |
| Utiliser la règle 68-95-99,7 et dire quand elle ne s'applique pas | |
| Tirer au hasard de façon reproductible (graine, `default_rng`), dans une loi discrète, avec ou sans remise | |
| Expliquer l'hypothèse i.i.d. et repérer ce qui la casse (séries temporelles, doublons, dérive) | |
| Construire un intervalle de confiance par bootstrap, l'expliquer et dire ce qu'il ne corrige pas | |
| Calculer et interpréter covariance, corrélation et leurs matrices, sans confondre corrélation et causalité | |
| Justifier par un graphique (Anscombe) qu'il faut toujours regarder ses données | |
| Écrire les fonctions de `mylearn.stats` et les valider par des tests à oracle | |
<!-- wb:end 2 -->

<!-- wb:section 3 -->
## 3 — Probabilités et mesure de la qualité

| Compétence | Niveau |
|---|:-:|
| Calculer des probabilités simples, conditionnelles, jointes et marginales à partir d'aires, de comptages ou d'une table (`pd.crosstab`) | |
| Ne pas confondre $P(A \mid B)$ et $P(B \mid A)$, et savoir quand deux événements sont indépendants | |
| Construire une matrice de confusion (et la lire dans la disposition de scikit-learn) | |
| Calculer et expliquer accuracy, precision, recall, spécificité, NPV, F1 et les autres mesures | |
| Choisir la mesure et le seuil selon le coût des faux positifs et des faux négatifs | |
| Expliquer pourquoi, quand la maladie est rare, la plupart des résultats positifs d'un très bon test peuvent être faux | |
| Distinguer les moyennes macro, micro et pondérée sur plusieurs classes | |
| Tracer et interpréter une courbe ROC (AUC) et une courbe precision-recall (average precision) | |
| Vérifier la calibration de probabilités (diagramme de fiabilité, score de Brier) | |
| Écrire les fonctions de `mylearn.metrics` et les valider contre scikit-learn | |
<!-- wb:end 3 -->

<!-- wb:section 4 -->
## 4 — Règle de Bayes

| Compétence | Niveau |
|---|:-:|
| Expliquer la différence entre les points de vue fréquentiste et bayésien, sans caricature | |
| Démontrer la règle de Bayes à partir de la règle du produit et nommer ses quatre termes (prior, vraisemblance, évidence, posterior) | |
| Calculer un posterior à la main pour deux hypothèses, puis pour quelques hypothèses, et avec la forme « cotes » | |
| Relier la règle de Bayes à la matrice de confusion (precision, NPV) et à la prévalence, sans inverser la condition | |
| Implémenter la mise à jour séquentielle et vérifier qu'elle ne dépend pas de l'ordre des observations | |
| Diagnostiquer et corriger un underflow en passant aux log-probabilités (astuce log-sum-exp) | |
| Reconnaître la loi Beta dans le posterior du biais d'une pièce et le résumer (MAP, moyenne, $P(\theta > x)$) | |
| Calculer et interpréter un intervalle de crédibilité, et le comparer à un intervalle de confiance bootstrap | |
| Écrire les fonctions de `mylearn.bayes` et les valider par des tests à oracle (SciPy) | |
<!-- wb:end 4 -->

<!-- wb:section 5 -->
## 5 — Courbes et surfaces

| Compétence | Niveau |
|---|:-:|
| Reconnaître une courbe continue, lisse et univoque, et dire pourquoi on l'exige (et ce qui se passe pour ReLU) | |
| Distinguer extrema locaux et globaux, et les repérer sur une courbe échantillonnée | |
| Approcher une dérivée par une différence finie et choisir le pas $h$ (erreur de troncature contre erreur d'arrondi) | |
| Calculer un gradient à la main et numériquement, et interpréter sa direction, sa norme et les lignes de niveau | |
| Implémenter la descente (et la montée) de gradient, et diagnostiquer un learning rate trop petit ou trop grand | |
| Classer un point critique (minimum, maximum, point selle, plat) et expliquer pourquoi les points selles comptent en grande dimension | |
| Vérifier un gradient numérique avec la différentiation automatique de PyTorch | |
| Écrire les fonctions de `mylearn.calculus` et les valider par des tests à oracle (PyTorch, SciPy) | |
<!-- wb:end 5 -->

<!-- wb:section 6 -->
## 6 — Théorie de l'information

| Compétence | Niveau |
|---|:-:|
| Calculer la surprise d'un événement en bits et en nats, et le nombre de bits d'un code de longueur fixe | |
| Calculer l'entropie d'une distribution, et dire quand elle est nulle ou maximale | |
| Construire un code de Huffman à la main et en Python, encoder et décoder, et le comparer au Morse et à l'entropie | |
| Calculer une cross-entropy et une divergence KL, démontrer $H(p, q) = H(p) + \mathrm{KL}(p \parallel q)$ et expliquer l'asymétrie de la KL | |
| Estimer une distribution de lettres ou de mots avec lissage, et réparer une cross-entropy infinie | |
| Relier cross-entropy, log loss et perplexité à l'entraînement des classifieurs et des modèles de langage | |
| Mesurer ce que le contexte fait gagner (bigrammes, compresseurs, blocs de lettres) | |
| Écrire les fonctions de `mylearn.info` et les valider par des tests à oracle (SciPy, scikit-learn, PyTorch) | |
<!-- wb:end 6 -->
<!-- wb:section CP1 -->
## CP1 — Checkpoint de la partie I

| Bilan | Résultat |
|---|:-:|
| Note de l'examen blanc (sur 20), et date | |
| Questions où j'ai eu moins de la moitié des points (remédiation du corrigé faite ?) | |
| Reprise de ces questions une semaine plus tard (date, points) | |
| Note du mini-projet MP1 avec la grille (sur 20) | |
| Je sais redessiner la carte mentale de la partie I de mémoire (0 à 3) | |
| Je sais écrire les 20 formules clés et dire ce que chacune mesure (0 à 3) | |
| Je sais définir à l'oral les 11 mots du vocabulaire de la synthèse (0 à 3) | |
<!-- wb:end CP1 -->
<!-- wb:section 7 -->
## 7 — Classification

| Compétence | Niveau |
|---|:-:|
| Distinguer classification binaire, multi-classe et multi-étiquette, et lire des régions et des frontières de décision | |
| Choisir un seuil de décision d'après le coût des faux positifs et des faux négatifs, et dire qui doit fixer ces coûts | |
| Compter les classifieurs d'un un-contre-tous et d'un un-contre-un, dépouiller des votes, et choisir entre les deux stratégies | |
| Programmer le centroïde le plus proche et les méta-estimateurs `OneVsRestClassifier` et `OneVsOneClassifier` | |
| Dérouler k-means à la main, et programmer Lloyd et k-means++ en NumPy vectorisé (`KMeans`) | |
| Choisir un nombre de clusters avec l'inertie et la silhouette, et reconnaître quand préférer DBSCAN ou HDBSCAN | |
| Calculer une densité d'échantillons, le volume d'une boule et le rayon de l'hyper-orange en dimension $d$ | |
| Expliquer la malédiction de la dimension, le phénomène de Hughes, la concentration des distances et leurs parades | |
<!-- wb:end 7 -->
<!-- wb:section 8 -->
## 8 — Entraînement et test

| Compétence | Niveau |
|---|:-:|
| Décrire la boucle d'entraînement (prédiction, comparaison, mise à jour, epochs) et dire pourquoi le score d'entraînement trompe (mémorisation, raccourcis appris) | |
| Découper des données en entraînement, validation et test, avec ou sans stratification, et calculer les tailles obtenues (hold-out, folds) | |
| Programmer `train_test_split`, la k-fold simple et stratifiée, `clone` et `cross_val_score`, et les vérifier contre scikit-learn | |
| Choisir un hyperparamètre sur un jeu de validation, réentraîner, puis tester une seule fois, et expliquer pourquoi le score de validation du gagnant est optimiste | |
| Repérer une fuite de données dans un protocole (prétraitement, sélection de features, choix sur le test, doublons, features illégitimes, données dépendantes) et la corriger | |
| Choisir le schéma de validation adapté aux données : hold-out, k-fold, groupes (`GroupKFold`), séries temporelles (`TimeSeriesSplit`), validation croisée imbriquée | |
| Chiffrer l'incertitude d'un score (erreur type, taille de test nécessaire) et comparer deux modèles avec un test apparié (permutation, McNemar, bootstrap apparié) | |
| Expliquer en entretien les trois jeux (entraînement, validation, test), la p-valeur, et les causes d'un modèle qui déçoit en production | |
<!-- wb:end 8 -->
<!-- wb:section 9 -->
## 9 — Overfitting et underfitting

| Compétence | Niveau |
|---|:-:|
| Diagnostiquer l'underfitting et l'overfitting sur des courbes d'entraînement, de validation et d'apprentissage, et choisir le remède qui convient | |
| Calculer et interpréter MSE, RMSE, MAE et R², et dire laquelle choisir selon le coût des grosses erreurs | |
| Dériver à la main les moindres carrés, Ridge et Lasso en dimension 1, et expliquer pourquoi la pénalité L1 met des poids exactement à zéro | |
| Programmer `polynomial_features`, `LinearRegression`, `Ridge` et `Lasso` (descente de coordonnées) et les vérifier contre scikit-learn | |
| Appliquer l'early stopping avec patience et `min_delta`, et choisir la force de la régularisation par validation croisée | |
| Mesurer le biais² et la variance d'une famille de modèles par simulation, et vérifier la décomposition biais² + variance + bruit | |
| Ajuster une droite par mises à jour bayésiennes sur une grille pente-ordonnée, et relier le MAP à Ridge | |
| Expliquer en entretien le compromis biais-variance, L1 contre L2, et ce que la double descente change (ou non) | |
<!-- wb:end 9 -->
<!-- wb:section 10 -->
## 10 — Neurones

| Compétence | Niveau |
|---|:-:|
| Décrire le fonctionnement simplifié d'un neurone biologique (neurotransmetteurs, somme, seuil, décharge) et ce que le neurone artificiel en garde | |
| Calculer à la main la sortie d'un perceptron et d'un neurone moderne (poids, biais, activation), avec et sans l'astuce du biais | |
| Trouver des poids pour les portes logiques, démontrer qu'aucun perceptron ne calcule XOR, et câbler XOR avec deux couches | |
| Appliquer à la main la règle d'apprentissage du perceptron, et démontrer le théorème de convergence $(R/\gamma)^2$ | |
| Programmer `sign_step`, `add_bias_column`, `neuron_forward` et la classe `Perceptron`, et les vérifier contre NumPy, PyTorch et scikit-learn | |
| Traduire les poids nommés d'un schéma (AD, DA) en matrice, dans la convention de mylearn et dans celle de PyTorch | |
| Reconnaître sur des courbes d'erreurs si des données sont séparables, et stabiliser un perceptron qui ne converge pas (moyenne des poids, pocket) | |
| Raconter l'histoire du perceptron avec ses nuances, et expliquer en entretien le rôle du biais et des activations dérivables | |
<!-- wb:end 10 -->
<!-- wb:section 11 -->
## 11 — Apprentissage et raisonnement

| Compétence | Niveau |
|---|:-:|
| Décomposer un algorithme en représentation, évaluation et optimisation, et dire ce que le théorème No Free Lunch dit et ne dit pas | |
| Distinguer loss, métrique et objectif, et precision et recall, sur un cas concret | |
| Distinguer déduction, induction et abduction, et juger si un raisonnement est valide et s'il est solide | |
| Vérifier un syllogisme par les règles de distribution, par un diagramme de Venn et par force brute (256 mondes), et nommer les sophismes classiques | |
| Chiffrer une généralisation (erreur type, règle de succession) et repérer un échantillon trop petit ou biaisé | |
| Classer une rétroaction dans les quatre cases du conditionnement opérant | |
| Programmer un bandit, ε-greedy, UCB et Thompson dans `mylearn.bandit`, et les vérifier contre NumPy et SciPy | |
| Comparer équitablement des stratégies par leur regret, et journaliser une expérience pour pouvoir la refaire | |
<!-- wb:end 11 -->
<!-- wb:section CP2 -->
## CP2 — Checkpoint de la partie II

| Bilan | Résultat |
|---|:-:|
| Note de l'examen blanc (sur 20), et date | |
| Questions où j'ai eu moins de la moitié des points (remédiation du corrigé faite ?) | |
| Reprise de ces questions une semaine plus tard (date, points) | |
| Note du mini-projet MP2 avec la grille (sur 20) | |
| Je sais redessiner la carte mentale de la partie II de mémoire (0 à 3) | |
| Je sais écrire les 22 formules clés et dire ce que chacune mesure (0 à 3) | |
| Je sais définir à l'oral les 14 mots du vocabulaire de la synthèse (0 à 3) | |
| Je sais décrire, sans notes, un protocole d'évaluation sans fuite (test gelé, prétraitement dans chaque fold, règle de choix, ouverture unique du test) (0 à 3) | |
<!-- wb:end CP2 -->
<!-- wb:section 12 -->
## 12 — Préparation des données

| Compétence | Niveau |
|---|:-:|
| Choisir un encodage (ordinal, one-hot) selon le type d'une donnée, et l'appliquer à la main et en code | |
| Nettoyer un dataset réel : types, formats, doublons, valeurs manquantes, points aberrants, colonnes inutiles | |
| Implémenter `StandardScaler`, `MinMaxScaler`, `SimpleImputer`, les encodeurs et la PCA avec l'API `fit` / `transform` / `inverse_transform`, et les vérifier contre scikit-learn | |
| Calculer une PCA à la main en dimension 2, et interpréter la variance expliquée pour choisir le nombre de composantes | |
| Distinguer les traitements par échantillon, par feature et par élément, univariés et multivariés, et dire lesquels doivent être appris | |
| Diagnostiquer une fuite de données due au prétraitement, et l'éviter avec un `Pipeline`, en validation croisée comme en production | |
| Visualiser des données en grande dimension avec la PCA, t-SNE et UMAP, en connaissant leurs limites | |
| Assembler des tables avec pandas (dates, jointures, tableaux croisés) et SQL, en comptant les lignes avant et après | |
| Écrire une préparation documentée et les tests de ses propriétés (rien n'est appris hors de l'entraînement, chaque ligne se prépare seule, colonnes alignées) | |
<!-- wb:end 12 -->
<!-- wb:section 13 -->
## 13 — Classifieurs

| Compétence | Niveau |
|---|:-:|
| Expliquer la différence entre classifieurs paramétriques et non paramétriques (mémoire, vitesse, hypothèses) | |
| Calculer à la main un vote kNN, une distance à un hyperplan et une marge, une impureté de Gini, un gain d'information et un posterior de Naïve Bayes | |
| Implémenter un kNN, un arbre de décision (classification et régression), Naïve Bayes gaussien et multinomial et la régression logistique, et les vérifier contre scikit-learn | |
| Expliquer la marge d'un SVM, le rôle de C et l'astuce du noyau | |
| Régler $k$, C, $\gamma$ et la profondeur d'un arbre par validation croisée | |
| Diagnostiquer l'overfitting d'un arbre et le limiter (profondeur, taille minimale des feuilles, élagage coût-complexité) | |
| Calculer en log-probabilités (logsumexp) et lisser des comptes | |
| Choisir un classifieur de référence selon les données, le coût de calcul et le besoin d'explicabilité | |
<!-- wb:end 13 -->
<!-- wb:section 14 -->
## 14 — Ensembles

| Compétence | Niveau |
|---|:-:|
| Expliquer pourquoi un ensemble réduit l'erreur et quand il échoue (erreurs corrélées, membres pires que le hasard, biais commun des données) | |
| Calculer à la main un vote pondéré, la probabilité qu'une majorité se trompe et la part des exemples oubliés par un bootstrap | |
| Dérouler à la main une itération d'AdaBoost et deux itérations de gradient boosting | |
| Implémenter le vote, le bagging, la forêt aléatoire, ExtraTrees, AdaBoost et un gradient boosting de régression, et les vérifier contre scikit-learn | |
| Utiliser HistGradientBoosting, XGBoost et LightGBM avec early stopping | |
| Interpréter l'importance des features (impureté contre permutation) | |
| Choisir entre bagging et boosting selon le biais et la variance du modèle de base | |
<!-- wb:end 14 -->
<!-- wb:section 15 -->
## 15 — scikit-learn

| Compétence | Niveau |
|---|:-:|
| Utiliser l'interface commune de scikit-learn : hyperparamètres au constructeur, `fit` qui renvoie l'objet, attributs appris suffixés par `_`, données en deux dimensions | |
| Choisir entre `predict`, `decision_function` et `predict_proba`, donner leurs formes et passer d'un score à une probabilité (sigmoïde, softmax) | |
| Appliquer la règle d'or des transformateurs (`fit` sur l'entraînement, `transform` partout) et savoir quand `inverse_transform` existe | |
| Construire un `Pipeline` et un `ColumnTransformer` pour des données hétérogènes, et nommer leurs hyperparamètres (`étape__paramètre`) | |
| Rechercher des hyperparamètres en grille et au hasard, estimer le coût d'une recherche et lire `cv_results_` sans le prendre pour un test | |
| Choisir un seuil de décision, calibrer des probabilités et traiter des classes déséquilibrées | |
| Moderniser du code scikit-learn ancien en lisant la documentation de sa version, et sauvegarder un pipeline avec ses versions | |
<!-- wb:end 15 -->
<!-- wb:section CP3 -->
## CP3 — Checkpoint de la partie III

| Bilan | Résultat |
|---|:-:|
| Note de l'examen blanc (sur 20), et date | |
| Questions où j'ai eu moins de la moitié des points (remédiation du corrigé faite ?) | |
| Reprise de ces questions une semaine plus tard (date, points) | |
| Note du mini-projet MP3 avec la grille (sur 20) | |
| Je sais redessiner la carte mentale de la partie III de mémoire (0 à 3) | |
| Je sais écrire les 22 formules clés et dire ce que chacune mesure (0 à 3) | |
| Je sais dire, sans notes, quel classifieur essayer selon les données, et pourquoi (0 à 3) | |
| Je sais construire un pipeline scikit-learn sans fuite, le régler, choisir son seuil et auditer ses erreurs par sous-groupe (0 à 3) | |
<!-- wb:end CP3 -->
<!-- wb:section 16 -->
## 16 — Réseaux feed-forward

| Compétence | Niveau |
|---|:-:|
| Décrire un réseau feed-forward comme un graphe orienté acyclique (parents, descendants, rétroaction, RNN déroulé) et en tirer un ordre d'évaluation par l'algorithme de Kahn | |
| Distinguer un flux synchrone d'un flux asynchrone, appliquer la règle des horodatages et dire ce qui garantit l'ordre de calcul dans un programme (et sur GPU) | |
| Calculer à la main puis en NumPy la passe avant d'un MLP sur un mini-batch, en donnant la forme de chaque tableau et en repérant un biais mal diffusé ou une transposée | |
| Compter les paramètres d'un réseau dense et estimer sa mémoire et son coût de calcul | |
| Expliquer pourquoi une initialisation constante laisse les neurones jumeaux, et le démontrer | |
| Dériver les règles de LeCun, Glorot et He par la variance d'une somme pondérée, les implémenter et choisir selon l'activation | |
| Diagnostiquer, couche par couche, des activations qui s'évanouissent, explosent, saturent ou meurent, et rendre une initialisation reproductible et testée | |
<!-- wb:end 16 -->
<!-- wb:section 17 -->
## 17 — Fonctions d'activation

| Compétence | Niveau |
|---|:-:|
| Démontrer qu'un réseau sans activation se réduit à une seule couche affine, et décrire ce que calcule un réseau ReLU (une fonction affine par morceaux) | |
| Donner la définition, l'allure et la dérivée de la marche, de ReLU et de ses variantes, du maxout, de softplus, de l'ELU, de la sigmoïde, de tanh, de SiLU et de GELU | |
| Implémenter ces activations et leurs dérivées sans débordement ni avertissement, avec les conventions de PyTorch aux points anguleux | |
| Implémenter softmax, log-softmax (log-sum-exp) et la Jacobienne de la softmax, et dériver le gradient de la cross-entropy par rapport aux logits | |
| Expliquer l'effet d'une température et pourquoi la softmax n'est pas une activation au sens du chapitre | |
| Diagnostiquer la saturation et les neurones morts d'une couche, et choisir une activation (et son initialisation) selon la couche | |
| Écrire une batterie de tests pytest paramétrés et de propriétés qui attrape des activations buggées | |
<!-- wb:end 17 -->
<!-- wb:section 18 -->
## 18 — Rétropropagation

| Compétence | Niveau |
|---|:-:|
| Calculer à la main la passe avant, les deltas, les gradients et un pas de mise à jour d'un petit réseau, avec et sans activation | |
| Dériver les équations de la rétropropagation avec la règle de la chaîne, pour un neurone puis en forme matricielle pour un mini-batch | |
| Implémenter les losses avec leur gradient (MSE, cross-entropies sur les logits), la passe arrière d'une couche et d'un MLP, et la vérification numérique d'un gradient | |
| Construire un micro-autograd (`Value`) et s'en servir pour entraîner un petit réseau | |
| Entraîner un MLP from scratch et diagnostiquer le learning rate (divergence, lenteur, plateaux) | |
| Repérer des neurones saturés et des ReLU mortes à partir des activations et des gradients | |
| Expliquer la rétropropagation, son coût face aux différences finies et ses limites, en entretien | |
<!-- wb:end 18 -->
<!-- wb:section 19 -->
## 19 — Optimiseurs

| Compétence | Niveau |
|---|:-:|
| Relier la géométrie de la loss (minima, selles, plateaux, courbure, conditionnement) au comportement de la descente de gradient | |
| Comparer batch, stochastique et mini-batch : bruit, coût d'une epoch, nombre de mises à jour | |
| Calculer à la main les premiers pas d'un planning, du momentum, de Nesterov, d'Adagrad, de RMSprop et d'Adam, correction de biais comprise | |
| Implémenter SGD, Momentum, Nesterov, Adagrad, RMSprop, Adadelta, Adam et AdamW selon `torch.optim`, et le vérifier contre PyTorch | |
| Implémenter des plannings (exponentiel, paliers, bold driver, warmup et cosinus) et le gradient clipping | |
| Expliquer la différence entre Adam avec `weight_decay` et AdamW, et convertir les conventions de régularisation | |
| Choisir un optimiseur et ses hyperparamètres par une comparaison honnête, et défendre ce choix en entretien | |
<!-- wb:end 19 -->
<!-- wb:section 20 -->
## 20 — Deep learning et premiers pas en PyTorch

| Compétence | Niveau |
|---|:-:|
| Décrire l'architecture d'un réseau profond et dimensionner sa couche de sortie et sa loss selon le problème | |
| Manipuler des tenseurs PyTorch (forme, dtype, device) et utiliser l'autograd | |
| Écrire un `nn.Module`, un `Dataset` et un `DataLoader`, et une boucle d'entraînement complète (modes train et eval, device) | |
| Implémenter le dropout, la batchnorm, la layer norm, la pénalité L2 et l'early stopping en NumPy, puis les utiliser dans PyTorch | |
| Prévoir les formes produites par les couches usuelles (dense, convolution, pooling, récurrente, utilitaires) | |
| Mener une ablation de régularisation et interpréter des courbes d'entraînement et de validation | |
| Discuter l'explicabilité, la dérive des données et les biais des décisions automatisées | |
<!-- wb:end 20 -->
<!-- wb:section CP4 -->
## CP4 — Checkpoint de la partie IV

| Bilan | Résultat |
|---|:-:|
| Note de l'examen blanc (sur 20), et date | |
| Questions où j'ai eu moins de la moitié des points (remédiation du corrigé faite ?) | |
| Reprise de ces questions une semaine plus tard (date, points) | |
| Note du mini-projet MP4 avec la grille (sur 20) | |
| Je sais redessiner la carte mentale de la partie IV de mémoire (0 à 3) | |
| Je sais écrire les 24 formules clés et dire ce que chacune mesure (0 à 3) | |
| Je sais faire à la main une passe avant, une passe arrière et un pas d'Adam sur un petit réseau (0 à 3) | |
| Je sais diagnostiquer un entraînement d'après ses courbes et écrire une boucle PyTorch correcte, `train()` et `eval()` compris (0 à 3) | |
| Je sais prouver qu'une implémentation (une couche, un réseau, un entraînement) calcule ce que calcule PyTorch (0 à 3) | |
<!-- wb:end CP4 -->
<!-- wb:section 21 -->
## 21 — Réseaux convolutifs (CNN)

| Compétence | Niveau |
|---|:-:|
| Calculer à la main la taille de sortie, le nombre de paramètres et le champ récepteur d'une pile de convolutions et de poolings | |
| Implémenter en NumPy conv2d, im2col, le max et l'average pooling, la convolution transposée et la rétropropagation d'une convolution, validés contre PyTorch | |
| Expliquer le partage de poids, le rôle des canaux, du padding, du stride et des convolutions 1D et 1 × 1 | |
| Construire et entraîner un CNN PyTorch sur Fashion-MNIST, puis diagnostiquer ses courbes et ses erreurs | |
| Visualiser les filtres et les cartes d'activation d'un réseau pré-entraîné et interpréter ce qu'ils détectent | |
| Construire une attaque FGSM et discuter la robustesse et l'éthique des systèmes de vision | |
| Situer VGG16 face aux architectures actuelles (ResNet, ViT) et aux modèles pré-entraînés de torchvision | |
<!-- wb:end 21 -->

<!-- wb:section 22 -->
## 22 — Réseaux récurrents (RNN, LSTM, GRU)

| Compétence | Niveau |
|---|:-:|
| Organiser des données séquentielles en tenseurs (N, T, D) et construire des fenêtres sans fuite de données | |
| Dérouler à la main une cellule RNN et un pas de LSTM, et compter les poids d'une couche récurrente | |
| Expliquer la rétropropagation dans le temps, la disparition et l'explosion du gradient, et le rôle des portes | |
| Implémenter en NumPy les cellules RNN, LSTM (ordre des portes de PyTorch) et GRU, validées contre torch.nn | |
| Entraîner un LSTM PyTorch pour prévoir une série temporelle et le comparer à une baseline de persistance | |
| Générer du texte caractère par caractère et régler la température d'échantillonnage | |
| Choisir une structure (many-to-one, many-to-many, profonde, bidirectionnelle) et situer les RNN face aux Transformers et aux SSM | |
<!-- wb:end 22 -->

<!-- wb:section 23 -->
## 23 — PyTorch en pratique 1 : du dataset au modèle sauvegardé

| Compétence | Niveau |
|---|:-:|
| Préparer un dataset d'images pour PyTorch : type float32, normalisation apprise sur le train, découpage stratifié, Dataset et DataLoader, graines | |
| Traduire un modèle Keras (Sequential, Dense, compile, fit) en PyTorch (nn.Sequential, une loss et un optimiseur, une boucle) | |
| Écrire une fonction fit() réutilisable, qui passe le modèle en mode entraînement ou évaluation, mesure la validation et garde l'historique | |
| Analyser un entraînement : courbes de loss et d'accuracy, overfitting, matrice de confusion, exemples mal classés | |
| Sauvegarder et recharger un modèle proprement (state_dict, checkpoint complet, prétraitement) et réutiliser un modèle pré-entraîné | |
| Reproduire en PyTorch les callbacks de Keras : meilleur checkpoint, planning de learning rate, early stopping | |
| Expliquer la place de Keras 3, multi-backend, face à PyTorch | |
<!-- wb:end 23 -->

<!-- wb:section 24 -->
## 24 — PyTorch en pratique 2 : améliorer, chercher, CNN et RNN

| Compétence | Niveau |
|---|:-:|
| Mener une démarche d'amélioration expérimentale : un hyperparamètre à la fois, journal d'expériences, lecture des courbes | |
| Régulariser un réseau (dropout, max-norm, batchnorm) et reconnaître un learning rate trop grand | |
| Évaluer et régler un réseau PyTorch avec scikit-learn : estimateur maison, Pipeline sans fuite, validation croisée, recherches en grille et au hasard | |
| Construire et comparer des CNN PyTorch sur CIFAR-10 : pooling ou stride, batchnorm, augmentation de données, blocs résiduels | |
| Préparer une série pour un LSTM (scaler, fenêtres, inverse_transform, RMSE), interpréter les sorties de nn.LSTM et porter l'état d'un batch à l'autre | |
| Générer du texte au niveau du caractère et du mot, avec des embeddings et une température | |
| Écrire dans forward() des modèles à branches, à couches partagées ou gelées, et des blocs résiduels | |
| Mesurer l'effet réel de la précision mixte et de torch.compile | |
<!-- wb:end 24 -->
<!-- wb:section CP5 -->
## CP5 — Checkpoint de la partie V

| Bilan | Résultat |
|---|:-:|
| Note de l'examen blanc (sur 20), et date | |
| Questions où j'ai eu moins de la moitié des points (remédiation du corrigé faite ?) | |
| Reprise de ces questions une semaine plus tard (date, points) | |
| Note du mini-projet MP5 avec la grille (sur 20) | |
| Je sais redessiner la carte mentale de la partie V de mémoire (0 à 3) | |
| Je sais calculer les formes, les paramètres et le champ récepteur d'un CNN, et dérouler un pas de LSTM (0 à 3) | |
| Je sais écrire une boucle PyTorch avec meilleur checkpoint, early stopping et reprise exacte (0 à 3) | |
| Je sais mener une comparaison honnête : baselines, une variable à la fois, journal, plusieurs graines (0 à 3) | |
| Je sais livrer un modèle avec son prétraitement, sa fiche modèle et une analyse d'erreurs (0 à 3) | |
<!-- wb:end CP5 -->
<!-- wb:section 25 -->
## 25 — Autoencodeurs et VAE

| Compétence | Niveau |
|---|:-:|
| Expliquer la compression avec ou sans perte et le rôle du goulot dans un autoencodeur | |
| Construire et entraîner en PyTorch des autoencodeurs denses, convolutifs et débruiteurs | |
| Analyser un espace latent : carte 2D, perturbations, interpolation linéaire et sphérique | |
| Relier un autoencodeur linéaire à l'ACP, par le calcul puis par l'expérience | |
| Dériver l'astuce de reparamétrisation et la divergence KL gaussienne, puis les implémenter en NumPy | |
| Entraîner un VAE, régler le compromis reconstruction/KL (β) et l'utiliser comme générateur | |
| Détecter des anomalies grâce à l'erreur de reconstruction, et en connaître les limites | |
| Situer les autoencodeurs aujourd'hui : espaces latents des modèles de diffusion, latents discrets, autoencodeurs parcimonieux | |
<!-- wb:end 25 -->
<!-- wb:section 26 -->
## 26 — Apprentissage par renforcement

| Compétence | Niveau |
|---|:-:|
| Décrire la boucle agent-environnement et la manipuler avec l'API Gymnasium | |
| Calculer des retours totaux et actualisés, et interpréter le facteur d'actualisation γ | |
| Dériver et appliquer à la main les mises à jour du Q-learning et de SARSA | |
| Implémenter un agent tabulaire complet : politiques, mises à jour, boucle d'entraînement, itération sur les valeurs, mémoire de rejeu | |
| Comparer expérimentalement le Q-learning et SARSA, et régler α, γ et ε | |
| Traiter un état continu par discrétisation, et reconnaître les limites des tables | |
| Mener une expérience de RL reproductible et rapporter un résultat sur plusieurs graines | |
| Situer les méthodes d'aujourd'hui : DQN, PPO, RLHF | |
<!-- wb:end 26 -->
<!-- wb:section 27 -->
## 27 — Réseaux antagonistes génératifs (GAN)

| Compétence | Niveau |
|---|:-:|
| Expliquer le jeu entre générateur et discriminateur et ce que chacun apprend | |
| Écrire la boucle d'entraînement alternée d'un GAN en PyTorch (deux optimiseurs, detach, discriminateur gelé) | |
| Dériver le discriminateur optimal et la valeur des losses à l'équilibre | |
| Construire un DCGAN et un GAN conditionnel en suivant des règles d'architecture éprouvées | |
| Diagnostiquer l'instabilité et l'effondrement de mode à partir de courbes et d'échantillons | |
| Implémenter et utiliser des mesures quantitatives : distance de Wasserstein 1D, distance de Fréchet | |
| Comparer GAN, VAE et diffusion et discuter des usages éthiques (deepfakes, transparence) | |
<!-- wb:end 27 -->
<!-- wb:section 28 -->
## 28 — Applications créatives

| Compétence | Niveau |
|---|:-:|
| Extraire les activations d'un CNN pré-entraîné avec des hooks et prévoir leurs formes | |
| Visualiser filtres et couches par montée de gradient sur l'entrée, avec régularisation | |
| Produire des images deep dream en combinant plusieurs couches pondérées | |
| Calculer une matrice de Gram et les losses de contenu, de style et de variation totale | |
| Réaliser un transfert de style neuronal et en régler les poids sous contrainte CPU | |
| Générer du texte mot à mot et comparer les stratégies de décodage | |
| Discuter droit d'auteur, domaine public et crédit des œuvres utilisées ou produites | |
<!-- wb:end 28 -->
<!-- wb:section 29 -->
## 29 — Datasets et préparation du projet final

| Compétence | Niveau |
|---|:-:|
| Charger un dataset avec scikit-learn, torchvision, Hugging Face `datasets` (à une révision fixée) et OpenML | |
| Juger un dataset avant usage : licence, provenance, retraits, biais | |
| Auditer la qualité : manquants déguisés, doublons, fuites, labels douteux, classes rares | |
| Découper par groupes et repérer une fuite entre entraînement et test | |
| Mesurer un décalage de distribution et ce que récupèrent prétraitement et exemples étiquetés | |
| Écrire une data card et un téléchargement vérifié par somme de contrôle | |
| Choisir et présenter le dataset du projet final | |
<!-- wb:end 29 -->
<!-- wb:section CP6 -->
## CP6 — Checkpoint de la partie VI

| Bilan | Résultat |
|---|:-:|
| Note de l'examen blanc (sur 20), et date | |
| Questions où j'ai eu moins de la moitié des points (remédiation du corrigé faite ?) | |
| Reprise de ces questions une semaine plus tard (date, points) | |
| Note du mini-projet MP6 avec la grille (sur 20) | |
| Je sais redessiner la carte mentale de la partie VI de mémoire (0 à 3) | |
| Je sais tirer un code par reparamétrisation, calculer sa KL et écrire la loss d'un VAE (0 à 3) | |
| Je sais mettre à jour une table Q par Q-learning et par SARSA, et régler γ, α et ε (0 à 3) | |
| Je sais écrire et déboguer un pas de GAN, et dire ce que valent ses losses à l'équilibre (0 à 3) | |
| Je sais évaluer et comparer deux générateurs : distance de Fréchet, modes couverts, mémorisation (0 à 3) | |
| Je sais juger un dataset avant usage : licence, consentement, retraits, fuites (0 à 3) | |
<!-- wb:end CP6 -->
<!-- wb:section B1 -->
## B1 — Transfer learning et modèles pré-entraînés

| Compétence | Niveau |
|---|:-:|
| Choisir entre extraction de features, fine-tuning partiel et fine-tuning complet selon le volume de données et la distance de domaine | |
| Charger un modèle pré-entraîné avec son prétraitement (torchvision, Hugging Face Hub), et lire sa model card et sa licence | |
| Suivre les formes d'un mini-batch dans un backbone et compter les paramètres entraînables de chaque stratégie | |
| Entraîner un linear probe et un k plus proches voisins sur des embeddings figés, et sonder les blocs d'un backbone | |
| Fine-tuner : learning rates par groupe, warmup puis cosinus, dégel progressif, batchnorms en mode eval | |
| Mesurer le gain du pré-entraînement par des courbes d'apprentissage, et diagnostiquer transfert négatif et oubli catastrophique | |
| Classer en zéro-shot avec CLIP et en few-shot par prototypes de classe | |
| Comparer des backbones (accuracy, taille, latence sur CPU) et publier un modèle dérivé avec sa model card | |
<!-- wb:end B1 -->
<!-- wb:section B2 -->
## B2 — Tokenisation et embeddings

| Compétence | Niveau |
|---|:-:|
| Compter les octets et les points de code d'un texte, écrire un caractère en UTF-8 et normaliser un texte (NFC, NFD) | |
| Dérouler un entraînement BPE à la main, départage compris, et encoder un mot nouveau par rang | |
| Écrire un tokenizer BPE (fusions, encodage, décodage sans perte) et le valider contre la bibliothèque `tokenizers` | |
| Comparer des tokenizers réels (BPE octet, WordPiece, Unigram) et mesurer leur fertilité et leur compression selon la langue | |
| Chiffrer le coût d'un texte en tokens (contexte, prix, temps) et le poids d'une table d'embedding | |
| Relier `nn.Embedding` à un produit one-hot × table, et dire quelles lignes reçoivent un gradient | |
| Construire des embeddings par PPMI et SVD, et entraîner un skip-gram avec échantillonnage négatif | |
| Interroger des embeddings (cosinus, voisins, analogies avec exclusion) et construire une recherche sémantique avec des embeddings de phrases | |
| Discuter les biais de la tokenisation (surcoût selon la langue) et des embeddings (stéréotypes), et comment les mesurer | |
<!-- wb:end B2 -->
<!-- wb:section B3 -->
## B3 — Attention et Transformers : un mini-GPT from scratch

| Compétence | Niveau |
|---|:-:|
| Calculer à la main une attention par produit scalaire, avec et sans masque causal, et justifier la division par $\sqrt{d_k}$ (variance du produit scalaire) | |
| Construire et combiner les masques (causal aligné en bas à droite, padding), et passer d'une convention de masque à l'autre (SDPA, `nn.MultiheadAttention`) | |
| Suivre les formes d'une attention multi-têtes (découpage en têtes, attention croisée, GQA) et compter ses paramètres | |
| Calculer un encodage sinusoïdal, l'effet d'un décalage de position, et démontrer la propriété relative de RoPE | |
| Implémenter en NumPy l'attention multi-têtes, les encodages de position et un bloc Transformer pré-LN, validés contre PyTorch | |
| Compter les paramètres d'un GPT bloc par bloc, et distinguer encodeur, décodeur et encodeur-décodeur (masques, objectifs, usages) | |
| Écrire et entraîner un mini-GPT en PyTorch, lire ses courbes et comparer des perplexités ramenées au caractère | |
| Générer avec un KV cache, et chiffrer sa mémoire, le coût quadratique du contexte et le calcul d'un entraînement ($6ND$) | |
| Mener des ablations (position, résiduel, normalisation, têtes) et discuter la mémorisation des données d'entraînement | |
<!-- wb:end B3 -->

<!-- wb:section B4 -->
## B4 — LLM en pratique : Hugging Face, prompting, RAG et LoRA

| Compétence | Niveau |
|---|:-:|
| Estimer la mémoire d'un LLM (poids selon le dtype, KV cache) et dire s'il tient sur une machine donnée | |
| Charger un modèle à une révision figée, générer avec `generate()` en maîtrisant le décodage, l'arrêt et le `generation_config` | |
| Appliquer un chat template (à la main et avec `apply_chat_template`) et éviter ses pièges | |
| Écrire et évaluer des prompts (zéro-shot, few-shot, JSON validé, vote) sur plusieurs formulations et graines | |
| Implémenter le découpage, BM25, la recherche dense, la fusion RRF, recall@k et MRR | |
| Construire, évaluer et diagnostiquer un RAG avec citations vérifiées | |
| Compter, dériver et implémenter LoRA, puis l'appliquer et le fusionner avec peft | |
| Choisir entre prompting, RAG, fine-tuning et un classifieur classique, chiffres à l'appui | |
| Identifier et atténuer les risques d'un système LLM (hallucinations, injection, données personnelles, licences, AI Act) | |
<!-- wb:end B4 -->
<!-- wb:section B5 -->
## B5 — Modèles de diffusion : un DDPM minimal

| Compétence | Niveau |
|---|:-:|
| Dériver la forme fermée $q(\mathbf x_t \mid \mathbf x_0)$ et le posterior d'un pas, et calculer à la main un pas DDPM et un pas DDIM | |
| Calculer un planning de bruit, ses $\bar\alpha_t$ et son rapport signal sur bruit, et choisir entre planning linéaire et cosinus | |
| Implémenter en NumPy les plannings, le bruitage et les pas d'échantillonnage, et les contrôler par l'aller-retour avec le vrai bruit | |
| Écrire et entraîner en PyTorch un petit U-Net conditionné par le pas de temps, avec une moyenne exponentielle des poids | |
| Accélérer l'échantillonnage (DDIM) et mesurer le compromis entre qualité et nombre de pas | |
| Conditionner la génération par une classe et régler la guidance sans classifieur (et sa convention dans diffusers) | |
| Évaluer un générateur (distance de Fréchet, plus proches voisins) et le comparer au VAE et au GAN | |
| Situer le DDPM dans le paysage actuel (diffusion latente, transformers de diffusion, flow matching) et en estimer le coût | |
| Identifier les risques d'un générateur d'images (mémorisation, données personnelles, droits, marquage des contenus) | |
<!-- wb:end B5 -->
<!-- wb:section B6 -->
## B6 — Explicabilité, équité et éthique

| Compétence | Niveau |
|---|:-:|
| Choisir une méthode d'explication selon la question posée (globale ou locale, modèle tabulaire ou réseau) | |
| Calculer des valeurs de Shapley exactes à la main et avec ta librairie, et dire quel fond a servi | |
| Expliquer un modèle tabulaire avec la permutation, la dépendance partielle, les courbes ICE et shap (waterfall, beeswarm, dépendance) | |
| Calculer des gradients intégrés et une carte Grad-CAM, poser les hooks PyTorch et vérifier la complétude | |
| Soumettre une carte d'attribution à un test de santé et dire ce qu'il prouve | |
| Auditer un classifieur par groupe (sélection, TPR, FPR, precision) avec des intervalles, et expliquer le théorème d'impossibilité | |
| Tester une atténuation (retrait de variables, repondération, seuils par groupe) et chiffrer son coût | |
| Rédiger une fiche modèle avec ses rubriques explicabilité et équité | |
| Situer un projet de scoring face au RGPD (art. 22) et à l'AI Act (haut risque, obligations, dates) | |
<!-- wb:end B6 -->
<!-- wb:section B7 -->
## B7 — Du notebook à la production

| Compétence | Niveau |
|---|:-:|
| Transformer un notebook en paquet installable (`pyproject.toml`, layout `src/`, installation éditable) | |
| Écrire une ligne de commande avec `argparse`, du logging et des codes de sortie honnêtes | |
| Écrire une configuration typée et validée, avec des surcharges, et garder les secrets hors du dépôt | |
| Rendre un run reproductible (graines, déterminisme, verrou, commit, empreinte des données) et le journaliser | |
| Rapporter une accuracy sur plusieurs graines avec un intervalle de Student, et comparer deux modèles graine par graine | |
| Tester un projet de ML (tests unitaires, de données, overfitting d'un mini-batch, entraînement fumée) et l'automatiser en CI | |
| Livrer un artefact de modèle complet et le servir par une API qui valide ses entrées | |
| Mesurer une latence (p50, p95) et un débit, et dimensionner un service avec la loi de Little | |
| Exporter un modèle avec `torch.export`, vérifier l'équivalence et mesurer ce que rapportent bfloat16 et int8 | |
| Lire et compléter un Dockerfile ; surveiller la dérive (PSI, test KS) et journaliser dans le respect du RGPD | |
<!-- wb:end B7 -->
<!-- wb:section B8 -->
## B8 — RL moderne : DQN, gradient de politique, PPO et RLHF

| Compétence | Niveau |
|---|:-:|
| Expliquer pourquoi un réseau remplace la table Q, et ce qui rend DQN instable (triade mortelle) puis stable (rejeu, réseau cible) | |
| Calculer une cible DQN et Double DQN, en distinguant une vraie fin (`terminated`) d'une limite de temps (`truncated`) | |
| Écrire un DQN en PyTorch avec la mémoire de rejeu de `rl.py`, un réseau cible, la loss de Huber et un ε décroissant | |
| Dériver le gradient de politique par l'astuce de la log-dérivée, et montrer qu'une baseline ne biaise pas le gradient | |
| Calculer l'avantage par GAE à rebours, et choisir λ en connaissant le compromis biais-variance | |
| Calculer l'objectif clippé de PPO et son gradient, et écrire PPO sur des environnements vectorisés (autoreset compris) | |
| Lire les journaux de PPO (KL approchée, fraction clippée, entropie, variance expliquée) pour diagnostiquer un entraînement | |
| Comparer des variantes sur plusieurs graines et rapporter le résultat honnêtement (évaluation à part, médiane et intervalle, IQM) | |
| Expliquer RLHF, DPO et GRPO, calculer une loss de Bradley-Terry et une loss DPO, et entraîner un modèle de récompense | |
| Reconnaître le piratage de la récompense et proposer une mesure non récompensée pour le détecter | |
<!-- wb:end B8 -->
