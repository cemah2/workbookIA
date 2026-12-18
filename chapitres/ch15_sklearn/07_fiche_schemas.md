# 15 · scikit-learn — fiche de schémas

[🏠 Accueil](../../README.md) · [📘 Fiche](01_fiche.md) · **🖼️ Schémas** · [📝 Exercices](02_exercices.md) · [💡 Indices](04_indices.md) · [✅ Solutions](05_solutions.md)

> **Le chapitre en images.** 17 images, section par section : les 8 figures et animations de la [fiche](01_fiche.md), et 9 schémas en plus.
>
> À parcourir **après** la fiche, pour fixer les idées, puis pour réviser : devant chaque image, dis ce qu'elle montre avant de lire sa légende. Les figures repliées de la fiche (celles qui répondent à un exercice) restent dans la fiche.
>
> Un schéma ne donne jamais la réponse d'un exercice, d'un ✋ ni l'issue d'un 🔮 : ses nombres, quand il en a, sont ceux de la fiche, ou un exemple que la légende annonce comme choisi.

**Sections** : [15.1](#151--pourquoi-ce-chapitre-) · [15.2](#152--scikit-learn-numpy-et-scipy-) · [15.3](#153--conventions--importer-lire-la-documentation-suivre-les-dépréciations-) · [15.4](#154--les-estimateurs-) · [15.5](#155--clustering-pca-ensembles--ce-que-tu-as-déjà-codé) · [15.6](#156--les-transformateurs-) · [15.9](#159--automatiser-) · [15.10](#1510--les-datasets-) · [15.11](#1511--les-utilitaires--train_test_split) · [15.12](#1512--pour-finir-) · [15.13](#1513--les-données-hétérogènes--columntransformer-) · [15.14](#1514--seuil-de-décision-calibration-et-classes-déséquilibrées-) · [15.15](#1515--sauvegarder-un-modèle-et-ses-versions-) · [15.16](#1516--brancher-ton-propre-estimateur)

## 15.1 · Pourquoi ce chapitre ?

→ Dans la fiche : [15.1](01_fiche.md#151--pourquoi-ce-chapitre-)

![En haut, deux cartes : coder soi-même instruit, comme mylearn ; une bibliothèque mûre est relue, testée et rapide, comme scikit-learn. Dessous, une chaîne de six étapes : un pipeline de préparation, une baseline, une validation croisée, des modèles plus forts, une recherche d'hyperparamètres, la sauvegarde du meilleur pipeline.](schemas/fil_projet.png)

*À regarder : c'est le fil de l'encadré « En entreprise » de la §15.1, que suivent les questions d'entretien du chapitre.*

## 15.2 · scikit-learn, NumPy et SciPy ⏩

→ Dans la fiche : [15.2](01_fiche.md#152--scikit-learn-numpy-et-scipy-)

![En bas, deux socles : NumPy, les tableaux et l'algèbre linéaire, et SciPy, matrices creuses, optimisation et statistiques. Au-dessus, scikit-learn. En haut, cinq cartes pour ses principes de conception : une interface cohérente, des objets inspectables, des données en tableaux NumPy, des objets qui se composent, des défauts raisonnables.](schemas/principes.png)

*À regarder : les principes viennent de l'article de Buitinck et coll. (2013), lu en 📄 15.8.*

## 15.3 · Conventions : importer, lire la documentation, suivre les dépréciations ⏩

→ Dans la fiche : [15.3](01_fiche.md#153--conventions--importer-lire-la-documentation-suivre-les-dépréciations-)

![Une frise sur trois versions. Version 1 : le paramètre marche. Version 2 : il est déprécié, il marche encore mais affiche un avertissement, en général pendant deux versions. Version suivante : il est supprimé, le code qui l'utilise s'arrête sur une erreur. Dessous, l'importation : on installe scikit-learn, on importe sklearn point un module.](schemas/depreciation.png)

*À regarder : schéma de principe : lire les avertissements tant qu'ils ne sont que des avertissements.*

## 15.4 · Les estimateurs ⏩

→ Dans la fiche : [15.4](01_fiche.md#154--les-estimateurs-)

![(a) le score d'une régression logistique, une droite dont le signe donne la classe ; (b) sa sigmoïde, la probabilité, qui vaut 0,5 au même x](figures/sorties_classifieur.png)

*À regarder : la ligne verticale tiretée est au même endroit dans les deux panneaux : score nul à gauche, probabilité 0,5 à droite.*

## 15.5 · Clustering, PCA, ensembles : ce que tu as déjà codé

→ Dans la fiche : [15.5](01_fiche.md#155--clustering-pca-ensembles--ce-que-tu-as-déjà-codé)

![Deux cercles emboîtés : KMeans les coupe en moitiés, DBSCAN et le clustering hiérarchique en liaison simple les retrouvent](figures/clustering.png)

*À regarder : les croix de k-means sont au centre de chaque moitié ; les deux autres méthodes suivent les cercles.*

## 15.6 · Les transformateurs ⏩

→ Dans la fiche : [15.6](01_fiche.md#156--les-transformateurs-)

![Un MinMaxScaler appris sur l'entraînement : l'entraînement remplit le carré unité, le test en déborde](figures/scaler_test.png)

*À regarder : en (b), les ronds bleus remplissent le carré tireté, les triangles orange en sortent à gauche et à droite.*

## 15.9 · Automatiser ⏩

→ Dans la fiche : [15.9](01_fiche.md#159--automatiser-)

![(a) une grille 3 × 3 n'essaie que 3 valeurs de h₁ ; (b) 9 essais au hasard en essaient 9 ; (c) la courbe 1 − (1 − q)ⁿ](figures/grille_hasard.png)

*À regarder : les petits traits orange sous l'axe de h₁ : trois en (a), neuf en (b) ; en (c), la courbe de 10 % passe 0,9 vers 22 essais.*

![Frontières d'un pipeline polynomial sur deux cercles emboîtés : une droite au degré 1, une courbe fermée au degré 2, des îlots au degré 8](figures/features_polynomiales.png)

*À regarder : le degré 2 suffit à fermer la frontière autour du petit cercle ; le degré 8 invente des îlots là où il n'y a aucun point.*

![Une validation croisée tour après tour : à gauche, une boîte μ, σ fixe nourrie par le fold de validation (fuite) ; à droite, une boîte recalculée sur les 4 autres folds à chaque tour](figures/anim_pipeline_cv.gif)

*Regarde la boîte μ, σ : à gauche, ses nombres ne changent jamais et la flèche rouge part toujours du fold noté ; à droite, ils changent à chaque tour et le fold noté ne reçoit qu'un `transform`. — [version fixe](figures/anim_pipeline_cv.png) · [pas à pas](figures/anim_pipeline_cv_pas.png) · à ton rythme dans le notebook (cellule 🎞️)*

![(a) la flèche du fold de validation vers μ, σ est marquée fuite ; (b) μ, σ appris sur les 4 folds bleus, puis transform vers le fold orange](figures/pipeline_cv.png)

*À regarder : la fuite est une **flèche** : celle qui part du fold de validation vers les paramètres de la transformation. En (b), elle n'existe pas.*

## 15.10 · Les datasets ⏩

→ Dans la fiche : [15.10](01_fiche.md#1510--les-datasets-)

![Trois cartes. Embarqués, load_ quelque chose : iris, digits, wine, breast_cancer, livrés avec la bibliothèque. Téléchargés, fetch_ quelque chose, au premier appel. Générés, make_ quelque chose, des données synthétiques avec une graine. Dessous, un loader rend un objet Bunch, avec data, target, feature_names et DESCR ; return_X_y égal True rend directement X et y.](schemas/datasets.png)

*À regarder : les noms sont ceux de la §15.10 ; Boston Housing a disparu de la bibliothèque (encadré 🕰️).*

## 15.11 · Les utilitaires : train_test_split

→ Dans la fiche : [15.11](01_fiche.md#1511--les-utilitaires--train_test_split)

![À gauche, un tableau X et sa colonne y, rangés classe après classe. Une flèche, mélanger, donne les mêmes lignes dans un autre ordre, X et y toujours alignés. Puis une coupe sépare l'entraînement du test. Une note : couper sans mélanger des classes rangées l'une après l'autre donnerait un test d'une seule classe ; stratify garde la part de chaque classe.](schemas/split.png)

*À regarder : schéma de principe, avec huit lignes et deux classes choisies pour l'image.*

## 15.12 · Pour finir ⏩

→ Dans la fiche : [15.12](01_fiche.md#1512--pour-finir-)

![Trois cartes : la référence de l'API, pour les paramètres, leurs défauts et les attributs après fit ; le guide utilisateur, pour chaque méthode avec ses maths et ses pièges ; la page Common pitfalls, qui résume les erreurs fréquentes : prétraitement incohérent, fuite de données, hasard mal contrôlé.](schemas/ou_chercher.png)

*À regarder : prendre l'habitude d'ouvrir la documentation officielle d'abord.*

## 15.13 · Les données hétérogènes : ColumnTransformer ⏩

→ Dans la fiche : [15.13](01_fiche.md#1513--les-données-hétérogènes--columntransformer-)

![Un ColumnTransformer : trois colonnes numériques et deux catégorielles rejoignent chacune leur branche, l'identifiant est retiré, la sortie est nommée branche__colonne](figures/column_transformer.png)

*À regarder : chaque colonne d'entrée rejoint une branche selon son type, l'identifiant ne rejoint rien, et chaque colonne de sortie porte le nom de sa branche avant deux tirets bas.*

## 15.14 · Seuil de décision, calibration et classes déséquilibrées ⏩

→ Dans la fiche : [15.14](01_fiche.md#1514--seuil-de-décision-calibration-et-classes-déséquilibrées-)

![Un axe des probabilités de 0 à 1. Un curseur, le seuil : à gauche, prédit négatif ; à droite, prédit positif. Déplacer le seuil vers la gauche rattrape plus de positifs au prix de plus de fausses alertes, vers la droite l'inverse. Dessous, deux cartes : la calibration, quand 0,8 veut dire environ 80 % de positifs, et les classes déséquilibrées, où l'accuracy ne dit plus rien et où l'on regarde precision, recall et F1.](schemas/seuil.png)

*À regarder : schéma de principe : le seuil se choisit sur une validation, d'après le coût réel des erreurs.*

## 15.15 · Sauvegarder un modèle et ses versions ⏩

→ Dans la fiche : [15.15](01_fiche.md#1515--sauvegarder-un-modèle-et-ses-versions-)

![Un pipeline, préparation et modèle, est écrit par joblib.dump dans un fichier, accompagné d'un petit fichier de métadonnées : les versions de scikit-learn, de NumPy et de Python, le score de validation et les features. Dessous, trois règles : le pipeline entier, pas le modèle seul ; les mêmes versions pour relire ; ne jamais charger un fichier pickle ou joblib d'une source douteuse, il peut exécuter du code.](schemas/sauvegarder.png)

*À regarder : ce sont les trois règles de la §15.15 ; skops et ONNX servent à partager sans ce risque.*

## 15.16 · Brancher ton propre estimateur

→ Dans la fiche : [15.16](01_fiche.md#1516--brancher-ton-propre-estimateur)

![Une classe MonAdaptateur, qui hérite de ClassifierMixin à gauche puis de BaseEstimator en dernier, avec fit qui renvoie self et predict. Des flèches la branchent dans Pipeline, cross_val_score et GridSearchCV, qui ne vérifient pas l'héritage mais la présence des bonnes méthodes : c'est le duck typing.](schemas/estimateur.png)

*À regarder : l'ordre compte : les mixins à gauche, BaseEstimator en dernier.*

---

**Et maintenant ?** Les [📝 exercices](02_exercices.md), puis ta copie du notebook. ↩ Retour à la [📘 fiche](01_fiche.md).
