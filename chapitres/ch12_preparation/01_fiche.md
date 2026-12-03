# 12 · Préparation des données — fiche de cours

> **Ce que tu sauras faire.** Rendre un fichier brut utilisable par un modèle sans tricher : le diagnostiquer, le nettoyer, imputer, encoder, mettre à l'échelle, réduire la dimension par une PCA calculée à la main puis codée, en appliquant partout la règle d'or (`fit` sur l'entraînement, `transform` ailleurs), jusque dans la validation croisée grâce à un `Pipeline`.

| | |
|---|---|
| **Livre** | vol. 1, ch. 12 « Data Preparation », p. 431-487 (§12.1 à §12.10) ; annexe repliée en fin de fiche |
| **Temps total estimé** | ≈ 18 h : la fiche ≈ 1 h 10 (ses ✋ et ses mini-exemples compris), exercices ≈ 16 h, 20 flashcards ≈ 0,7 h ; lecture d'origine facultative (annexe en fin de fiche) |
| **Prérequis** | 0A (pandas, classes Python) · 0B (produit scalaire, norme, transposée ; $\mathrm{Var}(aX + b)$) · ch. 2 (moyenne, écart-type, quartiles, z-score, covariance) · ch. 5 (descente de gradient) · ch. 7 (distances) · ch. 8 (validation croisée, fuite de données) · ch. 9 (Ridge) · ch. 11 (moyenne incrémentale) |
| **Fichiers du chapitre** | `02_exercices.md` (quiz, rappels, papier, réflexion, entretien) · `03_notebook.ipynb` · `04_indices.md` · `05_solutions.md` et `05_solutions.ipynb` · `06_mes_reponses.md` · `flashcards.csv` |
| **mylearn** | `preprocessing.py` : `StandardScaler` (12.16), `MinMaxScaler` (12.17), `SimpleImputer` (12.18), `OrdinalEncoder` et `OneHotEncoder` (12.26), `PCA` (12.27). Les ch. 22 à 24 réutiliseront tes scalers (*objets qui mettent à l'échelle*) |

## Feuille de route

**Objectif en une phrase :** savoir ce que chaque étape de préparation apprend des données, donc où faire son `fit`, et le prouver par le code. **Temps :** ≈ 18 h, soit 7 séances de 2 h 30 ; parcours rapide ≈ 10 h.

1. ☐ **Lis** §12.1 à §12.3.1 → quiz Q1 à Q3, rappel R1 → papier ✏️ 12.1 → **notebook** : la mise en bouche, puis la partie A (12.11 à 12.15 : un fichier brut, pandas et SQL).
2. ☐ **Lis** §12.4 et §12.5 → quiz Q4 à Q7, rappels R2 et R3 → papier ✏️ 12.2 à 12.4, ∂ 12.6 → notebook partie B (12.16 à 12.21 : tes scalers et ton imputer).
3. ☐ **Lis** §12.6 et §12.7 (regarde le GIF **avant** les encadrés 🧮) → quiz Q8 et Q9, cas ⚖️ 12.10 → papier ✏️ 12.7, ∂ 12.8 → notebook partie C (12.22 à 12.28 : PCA, sélection, encodeurs).
4. ☐ **Lis** §12.8 à §12.13 → quiz Q10 et Q11, oral 🗣️ 12.9 → notebook partie D (12.29 à 12.33 : échelle et gradient, cartes 2D, fuites, le défi).
5. ☐ **Partie 0** du notebook (en fin de notebook) : reporte tes réponses courtes, puis compare avec `05_solutions.md`.
6. ☐ **Entretien** 12.E1 à 12.E5 à voix haute, une minute chacune, puis les **flashcards** (10 min par jour jusqu'au ch. 13).

Si tu bloques : règle des 15 minutes, puis `04_indices.md`, un niveau à la fois. Les encadrés repliés sont facultatifs.

<details>
<summary>Quel exercice pour quelle section (tableau de correspondance)</summary>

| Section | Quiz 🧠 et rappels 🔁 | Papier ✏️ ∂ et réflexion | Notebook | Entretien 💼 |
|---|---|---|---|---|
| 12.1 et 12.2 La règle d'or | Q1, R1 | 12.9 | 12.20, 12.31, 12.32, 12.33 | |
| 12.3 Les types de données et le one-hot | Q2, Q3 | 12.1 | 12.14, 12.20, 12.26, 12.33 | E5 |
| 12.4 Le nettoyage | Q4 | 12.10 | 12.11, 12.12, 12.14, 12.15, 12.18 | E3 |
| 12.5 Normaliser et standardiser | Q5, Q6, Q7, R2, R3 | 12.2, 12.3, 12.4, 12.6 | 12.13, 12.16, 12.17, 12.19, 12.29 | E2 |
| 12.6 La sélection de features | Q8 | 12.10 | 12.11, 12.25 | |
| 12.7 La réduction de dimension et la PCA | Q8, Q9 | 12.7, 12.8 | 12.22, 12.23, 12.24, 12.27, 12.28 | E4 |
| 12.8 Transformer et revenir en arrière | Q6 | 12.4 | 12.17, 12.21 | |
| 12.9 Par échantillon, par feature, par élément | Q10 | 12.5 (facultatif) | | |
| 12.10 Transformations et validation croisée | Q11 | 12.9 | 12.31 | E1 |
| 12.11 et 12.12 Voir en grande dimension ; pandas et SQL | | | 12.14, 12.15, 12.30 | |
| 12.13 Fabriquer des features | | 12.34 (facultatif) | 12.33 | |

</details>

<details>
<summary>Lire les formules</summary>

$\mathbf{X}$ est la matrice des données, de forme $(n, p)$ : $n$ exemples en lignes, $p$ features en colonnes ; $x_{ij}$ est la feature $j$ de l'exemple $i$. Pour une colonne $j$ de l'**entraînement**, $\min_j$ et $\max_j$ sont sa plus petite et sa plus grande valeur, $\mu_j$ sa moyenne et $\sigma_j$ son écart-type, calculé en divisant par $n$ (ddof = 0, la convention de scikit-learn pour la standardisation). $\boldsymbol{\mu}$ est le vecteur des moyennes et $\mathbf X_c = \mathbf{X} - \boldsymbol{\mu}$ les données **centrées** ($\boldsymbol{\mu}$ retiré de chaque ligne). $\boldsymbol{\Sigma}$ est la matrice de covariance, de forme $(p, p)$, calculée en divisant par $n - 1$ comme au ch. 2. $\mathbf{u}$ désigne un vecteur unitaire ($\lVert\mathbf{u}\rVert = 1$). Pour la PCA, $\lambda_j$ est la variance des données le long de la $j$-ième composante principale, $\mathbf W_k$ la matrice $(k, p)$ des $k$ premières composantes, une par ligne (l'attribut `components_` de scikit-learn), $\mathbf{Z}$ la matrice $(n, k)$ des coordonnées et $\hat{\mathbf{X}}$ la reconstruction. La lettre $k$ désigne ici le nombre de composantes gardées (ce n'est ni le $k$ de k-means ni celui des folds).

</details>

## Objectifs d'apprentissage

À la fin du chapitre, tu sais :
- **choisir** un encodage (ordinal, one-hot) selon le type d'une donnée, et l'**appliquer** à la main et en code ;
- **nettoyer** un dataset réel : types, formats, doublons, valeurs manquantes, points aberrants, colonnes inutiles ;
- **implémenter** `StandardScaler`, `MinMaxScaler`, `SimpleImputer`, les encodeurs et la PCA avec l'API `fit` / `transform` / `inverse_transform` ;
- **calculer** une PCA à la main en dimension 2, et **interpréter** la variance expliquée pour choisir le nombre de composantes ;
- **dire** quelles transformations apprennent quelque chose des données, donc ont besoin d'un `fit` ;
- **diagnostiquer** une fuite de données due au prétraitement, et l'**éviter** avec un `Pipeline`, en validation croisée comme en production ;
- **visualiser** des données en grande dimension avec la PCA, t-SNE et UMAP, en connaissant leurs limites.

> 🎯 **Où tu vas t'en servir**
> - **Mini-projet :** MP3.2 explore les revenus d'*Adult* (types, valeurs manquantes, doublons) sur les seules personnes d'entraînement ; MP3.3 met la préparation dans un `ColumnTransformer` et un `Pipeline`, et mesure la fuite qu'il évite.
> - **Entretien :** « qu'est-ce qu'une fuite de données ? » (💼 12.E1), « standardiser ou normaliser ? » (12.E2), « 15 % de valeurs manquantes : que fais-tu ? » (12.E3), « explique la PCA » (12.E4).
> - **Métier :** le temps d'un data scientist passe surtout entre le fichier brut et le premier entraînement ; une préparation testée et rejouable sépare un notebook d'un modèle livrable.
> - **Ce que tu sauras montrer :** `mylearn.preprocessing`, six transformateurs identiques à ceux de scikit-learn, et une fonction de préparation de Penguins brut avec son test pytest qui prouve l'absence de fuite.
> - **Si tu n'as que 20 minutes ce soir :** ✏️ 12.2, 🔮 12.13, les dix premières flashcards.

## L'essentiel en 10 lignes

1. **La règle d'or** : ce qu'une transformation apprend des données (un minimum, une moyenne, des catégories, des axes) s'apprend sur l'**entraînement seul** (`fit`), puis s'applique tel quel à la validation, au test et à la production (`transform`).
2. Une donnée est **numérique**, **ordinale** (un ordre qui a un sens) ou **nominale** (sans ordre) ; l'**encodage ordinal** la code par des entiers rangés, le **one-hot** par une colonne 0/1 par catégorie.
3. **Nettoyer**, c'est corriger formats et orthographes, retirer les doublons, repérer valeurs manquantes et points aberrants, en cherchant la cause avant de corriger.
4. Une valeur manquante se traite en **supprimant** la ligne ou la colonne, ou en l'**imputant** (moyenne, médiane, valeur la plus fréquente, constante) ; dans les deux cas, on regarde **qui** disparaît ou qui est inventé.
5. La **normalisation min-max** envoie chaque feature dans $[0, 1]$, la **standardisation** lui donne une moyenne 0 et un écart-type 1 : les méthodes à distances, à gradient ou à pénalité en ont besoin, pas les arbres. Un seul point aberrant fausse les deux.
6. Des données nouvelles, transformées avec les paramètres de l'entraînement, peuvent sortir de $[0, 1]$ : c'est normal. `inverse_transform` ramène aux unités d'origine.
7. Seules les transformations qui apprennent quelque chose des **autres exemples** (par feature : une moyenne, un minimum) ont besoin d'un `fit` ; une formule appliquée case par case, ou à une ligne à partir d'elle-même, se calcule partout de la même façon.
8. **Sélectionner** des features, c'est garder des colonnes ; **réduire la dimension**, en fabriquer de nouvelles. La **PCA** trouve des directions orthogonales de variance maximale ; elle est linéaire, ne voit pas les labels et dépend des unités.
9. Ajuster une transformation sur des données qui servent ensuite à évaluer est une **fuite de données** : le score devient trop beau. En validation croisée, le `fit` se refait dans chaque fold ; un `Pipeline` le fait pour toi.
10. **t-SNE** et **UMAP** montrent des données de grande dimension en 2D, sans que les distances entre groupes aient un sens ; **pandas** et **SQL** assemblent les données ; des features **fabriquées** (un logarithme, un rapport) aident souvent plus qu'un modèle plus gros.

![La carte du chapitre, la règle d'or : les paramètres sont appris une fois sur l'entraînement, puis réutilisés tels quels pour transformer la validation, le test et les données de production](figures/regle_or.png)

*À regarder : la flèche orange « réutilisés » ; la rangée du bas (validation, test, production) n'a jamais de `fit`.*

## 12.1 · Pourquoi ce chapitre ?

Ouvre le fichier brut des manchots de Palmer, `penguins_raw.csv` (📦 12.11) : des manchots sans sexe, des oiseaux sans aucune mesure, des noms d'espèces à rallonge, des dates écrites en texte, des colonnes constantes. Aucun modèle ne s'entraîne sur ce fichier tel quel. La **préparation des données** (*data preparation* ; on parle aussi de nettoyage, *data cleaning*) désigne tout ce qu'on fait entre un tel fichier et l'entraînement : vérifier et corriger, encoder les catégories, mettre à l'échelle, réduire le nombre de features. L'enjeu dépasse la propreté : un modèle ne voit que des nombres, et la façon de les lui présenter pèse lourd sur ce qu'il apprendra.

> 💼 **En entreprise** — En 2020, une enquête d'Anaconda auprès de près de 2 400 personnes estimait le temps passé à charger les données à 19 % et à les nettoyer à plus d'un quart, contre 11 à 12 % pour l'entraînement des modèles. *Source :* [HPCwire (2020)](https://www.hpcwire.com/bigdatawire/2020/07/06/data-prep-still-dominates-data-scientists-time-survey-finds/).

## 12.2 · La règle d'or : apprendre la transformation sur l'entraînement ⏩

Beaucoup de transformations dépendent des données : pour ramener une feature dans $[0, 1]$, il faut connaître son minimum et son maximum ; pour la centrer, sa moyenne ; pour encoder une catégorie, la liste des catégories. La règle d'or tient en deux temps (la carte du chapitre, plus haut) :

1. on **apprend** les paramètres de la transformation sur les données d'entraînement, et on les **garde** ;
2. on **applique** la transformation, avec ces mêmes paramètres, à toute donnée qui arrive ensuite : la validation, le test, et chaque nouvelle donnée en production.

**Toute** étape de préparation (recadrer une image, supprimer une colonne, encoder, imputer) fait partie du modèle et se rejoue à l'identique. Deux erreurs opposées violent la règle : **oublier** la transformation sur les données nouvelles (un classifieur entraîné sur des images recadrées échoue sur des photos entières) ; la **réapprendre** sur elles (refaire un `fit` du scaler sur le test ou sur les mesures reçues en production change le sens des nombres que le modèle reçoit, 🐛 12.20). Ajuster la transformation sur des données qui servent ensuite à évaluer crée en plus une fuite de données (§12.10).

> 🕰️ **Mise à jour (2026) — le décalage entre entraînement et service** — **En 2018 :** on conseillait de garder la transformation pour la réappliquer au déploiement. · **Aujourd'hui :** le phénomène porte un nom, le **training-serving skew** (*décalage entre entraînement et service*), et les « Rules of Machine Learning » de Google en tirent des règles classiques : le même code de préparation à l'entraînement et au service, des features enregistrées telles qu'elles sont calculées au service. On sérialise le **pipeline entier**, préparation comprise (ch. 15, bonus B7). · **Faut-il quand même l'apprendre ?** Oui : c'est la règle d'or, à l'échelle d'une équipe. · *Source :* repliée ci-dessous.
>
> <details><summary>Les détails, et la source</summary>
>
> Le décalage vient d'un traitement des données différent dans les deux chaînes, d'un changement des données entre les deux moments, ou d'une boucle de rétroaction entre le modèle et ce qu'il influence. Les règles de M. Zinkevich citées sont les n° 29 (enregistrer les features calculées au service pour s'en servir à l'entraînement), 32 (réutiliser le même code) et 37 (mesurer l'écart). *Source :* [M. Zinkevich, « Rules of Machine Learning » (Google for Developers)](https://developers.google.com/machine-learning/guides/rules-of-ml).
>
> </details>

## 12.3 · Les types de données ⏩

Une feature est **numérique** (on dit aussi **quantitative**) quand sa valeur est un nombre qui se compare et se calcule : une température, un prix, un nombre de pièces. Sinon elle est **catégorielle**, et il y a deux cas :

- **ordinale** (*ordinal*) : les catégories ont un ordre naturel, qui a un sens pour le problème (« faible » < « moyen » < « fort », un niveau de diplôme, une note de une à cinq étoiles) ;
- **nominale** (*nominal*) : aucun ordre n'a de sens (une marque, une ville, une espèce, un numéro de téléphone, même s'il s'écrit avec des chiffres).

Le classement dépend du problème : une couleur est ordinale si le problème se sert de sa longueur d'onde, nominale pour une voiture.

Un modèle numérique ne sait pas multiplier « Biscoe » par un poids : il faut **encoder** les catégories. L'**encodage ordinal** (*ordinal encoding*) remplace chaque catégorie par un entier de $0$ à $K - 1$, où $K$ est le nombre de catégories, en suivant un ordre fixé une fois pour toutes. Cet ordre se donne **explicitement** : par défaut, `OrdinalEncoder` (de scikit-learn comme de ta librairie) range les catégories dans l'ordre de tri de Python, **alphabétique** pour des mots en minuscules, d'où $\text{faible} \to 0$, $\text{fort} \to 1$, $\text{moyen} \to 2$ ; `categories=[["faible", "moyen", "fort"]]` rétablit l'ordre. Une catégorie inconnue au `fit` n'a pas de code.

> ⚠️ **Piège classique — un ordre inventé ne rend pas une donnée ordinale** — Coder trois marques de voiture par 0, 1 et 2 dit à une régression linéaire ou à un k plus proches voisins que la deuxième est « entre » les deux autres : une information fausse, que le modèle utilisera. Une donnée nominale se code en **one-hot**.

### 12.3.1 · Le one-hot ⏩

Le **one-hot** (*one-hot encoding*) remplace une feature à $K$ catégories par $K$ colonnes de 0 et de 1 : la colonne de la catégorie de l'exemple vaut 1, les autres 0. Chaque colonne s'appelle une **variable indicatrice** (*dummy variable*). *Mini-exemple :* une feature « météo » prend les valeurs « soleil », « pluie » et « neige ». Rangées par ordre alphabétique, ses catégories sont neige, pluie, soleil : « pluie » devient $(0, 1, 0)$ et « soleil » $(0, 0, 1)$. Les features numériques de l'exemple restent telles quelles, à côté des nouvelles colonnes.

> ✋ **Arrête-toi — des catégories à égale distance** — Deux vecteurs one-hot différents, de longueur $K$ : leur distance euclidienne change-t-elle quand $K$ passe de 3 à 1 000 ?
> Écris ta réponse avant de lire la suite.
>
> <details><summary>Réponse</summary>
>
> Non : elle vaut toujours $\sqrt{2}$. Les deux vecteurs ne diffèrent que sur deux cases (un 1 contre un 0, puis l'inverse), d'où $\sqrt{1 + 1}$, quel que soit $K$.
>
> </details>

![(a) Trois catégories codées 0, 1 et 2 sur un axe : « pluie » se retrouve entre les deux autres, et « soleil » deux fois plus loin de « neige » que « pluie » ; (b) leurs vecteurs one-hot, aux trois sommets d'un triangle équilatéral de côté √2](figures/onehot_sommets.png)

*À regarder : à gauche, un ordre et des distances que les données n'ont jamais dits ; à droite, trois catégories toutes à la même distance les unes des autres.*

Le one-hot n'invente donc aucun ordre et donne à un modèle linéaire **un poids par catégorie** ; il sert aussi pour les **labels** (la cross-entropy du ch. 6).

Trois réglages comptent en pratique.
- **Retirer une colonne** (`drop="first"`). Les $K$ colonnes font toujours 1 au total, comme la colonne constante de l'ordonnée à l'origine : pour une régression linéaire **sans régularisation**, elles sont colinéaires et les poids ne sont plus uniques. Sans la colonne de la première catégorie, celle-ci devient la référence, codée par des zéros : « pluie » devient $(1, 0)$, « soleil » $(0, 1)$, « neige » $(0, 0)$. `drop="if_binary"` ne le fait que pour deux catégories.
- **Une catégorie inconnue au `fit`** (une nouvelle île). Par défaut, l'encodeur lève une erreur, le plus sûr ; avec `handle_unknown="ignore"`, elle reçoit un bloc de zéros.
- **Beaucoup de catégories.** 10 000 identifiants de produits donneraient 10 000 colonnes presque vides : on regroupe les catégories rares, on les encode autrement (🕰️ ci-dessous), ou on choisit un modèle qui les accepte (💼 12.E5).

> 🕰️ **Mise à jour (2026) — l'encodage des catégories dans scikit-learn** — **En 2018 :** le one-hot se faisait en deux temps, numéroter les catégories puis remplacer chaque numéro par une liste de zéros avec un 1. · **Aujourd'hui :** `OneHotEncoder` fait tout en une étape, garde `categories_`, nomme ses colonnes (`get_feature_names_out`), regroupe les catégories rares (`min_frequency`, `max_categories`, version 1.1). Pour une forte cardinalité, `TargetEncoder` (1.3) remplace chaque catégorie par une moyenne de la cible, apprise sans voir les lignes qu'elle encode. `pd.get_dummies` reste un outil d'exploration (🐛 12.20). · **Faut-il quand même l'apprendre ?** Oui : le one-hot reste l'encodage par défaut (🔨 12.26). · *Sources :* repliées ci-dessous.
>
> <details><summary>Les détails, et les sources</summary>
>
> `handle_unknown="infrequent_if_exist"` envoie les catégories inconnues dans la colonne « infrequent » ; depuis la 1.2, `sparse` s'appelle `sparse_output` (une matrice creuse par défaut) ; la 1.6 ajoute `handle_unknown="warn"`. Le `fit_transform` de `TargetEncoder` utilise un **cross fitting** interne (chaque ligne est encodée par des moyennes calculées sur les autres folds), si bien que `fit(X, y).transform(X)` ne lui est **pas** équivalent sur l'entraînement (🔬 12.31 mesure pourquoi). Appliqué séparément à l'entraînement et au test, `pd.get_dummies` produit des colonnes différentes dès qu'une catégorie manque d'un côté. *Sources :* [`OneHotEncoder`](https://scikit-learn.org/1.6/modules/generated/sklearn.preprocessing.OneHotEncoder.html) ; [`TargetEncoder`](https://scikit-learn.org/1.6/modules/generated/sklearn.preprocessing.TargetEncoder.html) ; [notes de version 1.3](https://scikit-learn.org/1.6/auto_examples/release_highlights/plot_release_highlights_1_3_0.html).
>
> </details>

## 12.4 · Le nettoyage de base ⏩

Cinq vérifications, à faire sur tout dataset brut (📦 12.11), tiennent dans ces lignes de pandas :

```python
df = pd.read_csv("raw.csv", sep=";", decimal=",", na_values=["?"])
df.info()                       # 1. numbers read as text (object, or str with pandas 3) = a format problem
df["species"] = df["species"].str.strip().str.lower()   # 2. one spelling per category, then value_counts()
df.duplicated().sum()           # 3. rows identical to an earlier row
df.isna().sum()                 # 4. missing values per column
df.describe()                   # 5. ranges: sentinels (-999) and outliers stand out
df.nunique()                    # and: 1 distinct value = a constant column (§12.6)
```

**1. Formats.** Des nombres lus comme du texte trahissent une virgule décimale, une unité collée (« 12 kg ») ou une marque d'absence inconnue (« ? ») : `read_csv` accepte `decimal` et `na_values`.

**2. Orthographes.** `"Adelie"` et `"Adelie "` sont deux catégories pour un ordinateur : on uniformise, puis on recompte avec `value_counts()`.

**3. Doublons.** Une ligne copiée pèse deux fois ; on compare sur ce qui identifie un exemple (dans les manchots bruts, la paire identifiant-saison).

**4. Valeurs manquantes.** Une case vide, un « ? » ou une **valeur sentinelle** (*sentinel value* : −999, 0 pour une masse) ; et `x == np.nan` est toujours faux, d'où `isna()`.

**5. Points aberrants.** Un **point aberrant** (ch. 9) est une valeur très loin des autres : on le repère, puis on cherche sa cause.

<details>
<summary>Pour l'anecdote : des gènes renommés à cause d'Excel</summary>

Ouverts dans Excel, des symboles de gènes comme *SEPT2* ou *MARCH1* deviennent des dates (« 2-Sep », « 1-Mar ») ; [Ziemann et coll. (2016)](https://doi.org/10.1186/s13059-016-1044-7) ont trouvé ce défaut dans environ un article sur cinq parmi ceux qui publiaient des listes de gènes sous Excel, et des gènes humains ont été [renommés en 2020](https://www.theregister.com/2020/08/06/excel_gene_names/) (*SEPTIN2*, *MARCHF1*) pour l'éviter. Autre piège de format : « 1.000 » vaut mille dans les conventions allemande et espagnole. Python, NumPy et pandas lisent en revanche correctement la notation scientifique (`float("7e-3")` vaut `0.007`).

</details>

Deux règles les repèrent : un $|z|$ supérieur à 3 (ch. 2), pour des données à peu près normales ; et la règle de Tukey, qui signale ce qui sort de $[Q_1 - 1{,}5\ \mathrm{IQR} ;\ Q_3 + 1{,}5\ \mathrm{IQR}]$, avec les quartiles $Q_1$ et $Q_3$ du ch. 2 et l'**écart interquartile** (*interquartile range*, IQR) $\mathrm{IQR} = Q_3 - Q_1$.

> ✋ **Arrête-toi — le point aberrant qui se cache** — Les valeurs 1, 2, 3, 4, 5, 6, 7, 8 et 30. Le z-score de 30 dépasse-t-il 3 ? Et la règle de Tukey le signale-t-elle ($Q_1 = 3$, $Q_3 = 7$ avec `np.percentile`) ?
> Écris ta réponse avant de lire la suite.
>
> <details><summary>Réponse</summary>
>
> Son z-score ne vaut qu'environ 2,7 : le point aberrant a gonflé l'écart-type qui devait le repérer. Tukey le signale : $\mathrm{IQR} = 4$, l'intervalle est $[3 - 6 ;\ 7 + 6] = [-3 ;\ 13]$, et 30 en sort.
>
> </details>

Repérer n'est pas supprimer : une virgule perdue (un bec de 395 mm au lieu de 39,5) se corrige ; une valeur rare mais vraie (un district très riche) se garde, avec des outils qui la supportent (une mise à l'échelle robuste, §12.5 ; une loss de Huber, ch. 9).

**Les valeurs manquantes : supprimer ou imputer ?**
- **supprimer les lignes** incomplètes (`dropna()`), ou la **colonne** si elle manque presque partout : simple, mais on perd des exemples, et pas au hasard si les valeurs manquent plus souvent dans certains groupes (⚖️ 12.10) ;
- **imputer** (*imputation*) : remplacer chaque valeur manquante par la **moyenne** de la colonne, sa **médiane** (plus robuste), sa valeur la **plus fréquente** ou une **constante**. La statistique s'apprend sur l'**entraînement** (`SimpleImputer`, 🔨 12.18) ; imputer avec la moyenne de tout le dataset est une fuite. *Mini-exemple :* une colonne vaut 2, NaN, 4, 9 et NaN sur l'entraînement ; la moyenne des valeurs observées vaut 5, leur médiane 4. Avec la médiane, les deux NaN deviennent 4, et toute valeur manquante du test deviendra 4 aussi.

Imputer change les données (une variance plus faible, des corrélations affaiblies) : on ajoute souvent une **colonne indicatrice** « cette valeur manquait », car le fait même qu'une valeur manque est parfois une information (un revenu non déclaré). Et si les valeurs manquent **en fonction de leur valeur** (les plus hauts revenus moins souvent déclarés), aucune imputation ne corrige le biais.

<details>
<summary>Les trois situations des statisticiens : MCAR, MAR, MNAR</summary>

Les valeurs manquent **complètement au hasard** (*missing completely at random*, MCAR : un tube de sang cassé) ; **au hasard une fois connues d'autres variables** (*missing at random*, MAR : une mesure plus souvent oubliée sur une île, quelle que soit sa valeur) ; ou **en fonction de la valeur elle-même** (*missing not at random*, MNAR). Supprimer les lignes ne biaise rien dans le premier cas ; une imputation qui tient compte des autres variables corrige le deuxième ; rien, à partir des seules données, ne corrige le troisième.

</details>

> 🕰️ **Mise à jour (2026) — imputer, ou laisser le modèle gérer les valeurs manquantes** — **En 2018 :** on supprimait l'exemple ou l'on « bouchait les trous » au cas par cas. · **Aujourd'hui :** scikit-learn offre `SimpleImputer` (avec `add_indicator=True` pour les colonnes indicatrices), `KNNImputer` (la moyenne des plus proches voisins) et `IterativeImputer`, toujours expérimental ; surtout, les arbres de décision (version 1.3), les forêts aléatoires (1.4) et `HistGradientBoosting…` acceptent les `NaN` et apprennent de quel côté de chaque séparation les envoyer. · **Faut-il quand même l'apprendre ?** Oui : les modèles linéaires, à distances et les réseaux de neurones refusent les `NaN`. · *Sources :* repliées ci-dessous.
>
> <details><summary>Les sources</summary>
>
> [scikit-learn, « Imputation of missing values »](https://scikit-learn.org/1.6/modules/impute.html) (`IterativeImputer` demande d'importer `enable_iterative_imputer`) ; [notes de version 1.3](https://scikit-learn.org/1.6/auto_examples/release_highlights/plot_release_highlights_1_3_0.html) et [1.4](https://scikit-learn.org/1.6/auto_examples/release_highlights/plot_release_highlights_1_4_0.html).
>
> </details>

## 12.5 · Normaliser et standardiser ⏩

Les features vivent souvent à des échelles très différentes (un âge en années, un revenu en euros), et l'échelle tient au hasard de l'unité : des mètres ou des kilomètres portent la même information.

> ✋ **Arrête-toi — qui est le plus proche ?** — A a 30 ans et gagne 30 000 € ; B a 60 ans et gagne 31 000 € ; C a 31 ans et gagne 40 000 €. En unités brutes, quel est le plus proche voisin de A ? Et si l'on mesure chaque feature en écarts-types (15 ans pour l'âge, 10 000 € pour le revenu) ?
> Écris ta réponse avant de lire la suite.
>
> <details><summary>Réponse</summary>
>
> En unités brutes, B : distance d'environ 1 000 contre 10 000 pour C, malgré 30 ans d'écart. En écarts-types, les mêmes distances valent environ 2,0 et 1,0 : c'est C.
>
> </details>

Les grands nombres pèsent plus que les petits pour une partie des méthodes seulement :

- les méthodes à **distances** (k-means, les k plus proches voisins, les SVM à noyau) : la feature en grands nombres domine la distance, comme dans l'arrêt ci-dessus ;
- la **descente de gradient** : des échelles différentes étirent la loss en une vallée longue et étroite, où le learning rate qui convient à une direction est trop grand pour l'autre (🔁 12.R3, 🔬 12.29) ;
- les méthodes **pénalisées** (Ridge, Lasso) : la pénalité porte sur des poids qui dépendent des unités (🔁 12.R2) ;
- la **PCA**, qui cherche les directions de plus grande variance (§12.7).

Les **arbres de décision** y sont insensibles (« masse < 4 000 g » se traduit exactement en « masse < 4 kg »), comme une régression linéaire **sans** pénalité, dont les poids compensent les unités.

### 12.5.1 · La normalisation min-max ⏩

« Normaliser », ici, c'est **ramener chaque feature dans un intervalle fixe**, $[0, 1]$ ou $[-1, 1]$ : la **normalisation min-max** (*min-max scaling*). Pour une valeur $x$ de la feature $j$ :

$$x' = \frac{x - \min_j}{\max_j - \min_j} \qquad\text{et, vers } [a, b] :\qquad x' = a + (b - a) \cdot \frac{x - \min_j}{\max_j - \min_j}$$

*Mini-exemple :* une feature vaut 2, 4 et 9 sur l'entraînement ($\min = 2$, $\max = 9$, étendue 7). La normalisation min-max donne $0$, $\frac{2}{7} \approx 0{,}286$ et $1$ ; vers $[-1, 1]$, elle donne $-1$, $-1 + 2 \times \frac{2}{7} \approx -0{,}429$ et $1$. L'ordre des valeurs et les rapports entre leurs écarts sont conservés (une transformation **affine** croissante). Une feature constante a une étendue nulle : scikit-learn, comme ta librairie, évite la division par 0 (∂ 12.6).

![Un nuage en croissant : (a) brut, à la même échelle sur les deux axes, il paraît plat ; (b) après une normalisation min-max, chaque feature va de 0 à 1 ; (c) après une standardisation, chaque feature a une moyenne 0 et un écart-type 1](figures/mises_echelle.png)

*À regarder : en (a), le croissant paraît plat, faute d'échelle commune ; en (b) et (c), sa forme réapparaît.*

Le min-max ne dépend que de deux valeurs : un seul point aberrant écrase toutes les autres dans un coin de l'intervalle (§12.5.2). Il convient aux bornes connues et stables (des pixels de 0 à 255) et aux algorithmes qui exigent des entrées bornées.

> ⚠️ **Piège classique — « normaliser » a au moins trois sens** — Un min-max de chaque feature (`MinMaxScaler`) ; dans scikit-learn, `Normalizer`, qui divise chaque **ligne** par sa norme (§12.9) ; en probabilités, diviser par le total pour obtenir une somme de 1. En entretien, précise toujours laquelle.

### 12.5.2 · La standardisation ⏩

La **standardisation** (*standardization*) remplace chaque valeur par son z-score (ch. 2) : on retire la moyenne de la feature (le **centrage**), puis on divise par son écart-type (la **réduction**), tous deux calculés sur l'entraînement.

$$z = \frac{x - \mu_j}{\sigma_j} \qquad\text{et, pour revenir en arrière :}\qquad x = z \cdot \sigma_j + \mu_j$$

Après standardisation, chaque feature de l'entraînement a une moyenne 0 et un écart-type 1 (∂ 12.6 le démontre). *Mini-exemple :* pour 2, 4 et 9, $\mu = 5$ ; les écarts à la moyenne valent $-3$, $-1$ et $4$, leurs carrés $9$, $1$ et $16$, d'où $\sigma = \sqrt{26/3} \approx 2{,}944$ ; les z-scores valent environ $-1{,}02$, $-0{,}34$ et $1{,}36$, de somme nulle. La standardisation ne borne rien : une valeur éloignée garde un z-score élevé. Une feature constante (écart-type nul) se repère en comparant son maximum à son minimum : en flottants, sa variance calculée n'est pas toujours exactement nulle.

> ⚠️ **Piège classique — la standardisation ne rend pas les données normales** — Elle déplace et dilate la distribution **sans changer sa forme** : les « 68 % entre $-1$ et $1$ » ne valent que pour des données à peu près normales (57,7 % pour une loi uniforme). Pour s'approcher d'une loi normale, il faut une transformation **non linéaire** (un logarithme, `PowerTransformer`).

> ⚠️ **Piège classique — ddof = 0 ou ddof = 1 ?** — `StandardScaler` divise par $n$ (ddof = 0, comme `np.std`), `pandas.Series.std()` par $n - 1$ : sur 2, 4, 9, 2,944 contre 3,606. Standardiser avec pandas ne redonne pas scikit-learn.

![40 valeurs ordinaires et un point aberrant, mis à l'échelle par min-max, par standardisation et par la version robuste (médiane et écart interquartile), sur un même axe ; le point aberrant de la version robuste sort du cadre, à 43](figures/point_aberrant.png)

*À regarder : sur un même axe, le paquet bleu fait 0,05 de large en min-max, 0,34 en standardisation, 2,24 en version robuste ; seule la robuste lui laisse de la place, le point aberrant partant au loin.*

> 🕰️ **Mise à jour (2026) — des mises à l'échelle robustes** — **En 2018 :** on ne présentait que la normalisation min-max et la standardisation. · **Aujourd'hui :** scikit-learn propose aussi `RobustScaler` (retire la **médiane**, divise par l'**écart interquartile**, que quelques points aberrants ne déplacent presque pas), `PowerTransformer`, `QuantileTransformer` (chaque valeur envoyée sur son rang) et `MaxAbsScaler`. · **Faut-il quand même l'apprendre ?** Oui : min-max et standardisation restent les choix par défaut, et 📦 12.19 compare ces scalers sur les points aberrants de California. · *Source :* [scikit-learn, « Compare the effect of different scalers on data with outliers »](https://scikit-learn.org/1.6/auto_examples/preprocessing/plot_all_scaling.html).

**Laquelle choisir ?** (💼 12.E2) La standardisation par défaut (méthodes linéaires, à distances, à gradient, PCA) ; le min-max pour des données bornées par nature ; la version robuste face aux points aberrants. Au besoin, on choisit par validation, comme un hyperparamètre.

### 12.5.3 · Retenir la transformation ⏩

Une transformation a des **paramètres** ($\min_j$ et $\max_j$, $\mu_j$ et $\sigma_j$, des catégories, des composantes) : on les calcule une fois, sur l'entraînement, et on les **garde**. *Mini-exemple :* avec les paramètres appris sur 2, 4 et 9, une nouvelle valeur 11 donne $\frac{11 - 2}{7} \approx 1{,}29$ en min-max et $\frac{11 - 5}{2{,}944} \approx 2{,}04$ en standardisation. Elle sort de $[0, 1]$ : ce n'est pas un bug, elle dépasse tout ce qu'on a vu à l'entraînement. Les données nouvelles n'ont pas non plus une moyenne exactement nulle après une standardisation : seule compte une transformation **identique** pour toutes.

> 🧮 **Rappel outil — les transformateurs de scikit-learn** — Un **transformateur** (*transformer*, au sens de scikit-learn ; rien à voir avec l'architecture de réseau Transformer) est un objet à trois méthodes. `fit(X)` apprend les paramètres et les range dans des attributs dont le nom finit par `_` (`mean_`, `scale_`, `data_min_`, `categories_`…), puis renvoie l'objet lui-même ; `transform(X)` applique la transformation apprise à n'importe quel `X` qui a les mêmes colonnes ; `inverse_transform(Z)` fait le chemin inverse, quand il existe. `fit_transform(X)` fait les deux sur les mêmes données : on le réserve à l'entraînement. Le constructeur ne fait que **stocker** les options ; tout apprentissage a lieu dans `fit`, et un second `fit` repart de zéro.
> ```python
> from sklearn.preprocessing import StandardScaler
> scaler = StandardScaler()             # only stores the options
> scaler.fit(X_train)                   # learns mean_ and scale_ on the training set
> X_train_s = scaler.transform(X_train)
> X_test_s = scaler.transform(X_test)   # the SAME mean_ and scale_: never fit on the test set
> X_back = scaler.inverse_transform(X_test_s)   # back to the original units
> ```
> Ce sont les conventions de ta librairie `mylearn.preprocessing`. Depuis la version 1.2, `set_output(transform="pandas")` rend des `DataFrame` aux colonnes nommées (ch. 15).

### 12.5.4 · Univariée ou multivariée ⏩

Une transformation est **univariée** quand les paramètres d'une feature ne viennent que de cette feature (un min-max colonne par colonne), **multivariée** quand ils dépendent d'autres features (un min-max **global** : un seul minimum et un seul maximum pour toutes les colonnes).

![Trois plages de features : (a) d'origine ; (b) après un min-max univarié, chacune remplit [0 ; 1] ; (c) après un min-max multivarié, calculé sur toutes les features ensemble](figures/univarie_multivarie.png)

*À regarder : en (c), les trois barres gardent leurs longueurs relatives ; en (b), elles deviennent égales.*

Des features de natures différentes (une masse, une longueur) se transforment séparément ; des colonnes qui mesurent **la même grandeur** dans la même unité (des températures à différentes heures) souvent ensemble (✏️ 12.3 te fait chercher pourquoi).

## 12.6 · La sélection de features ⏩

Moins de features, c'est un entraînement plus rapide, un modèle plus lisible, souvent moins d'overfitting. La **sélection de features** (*feature selection*) garde une partie des colonnes, **telles quelles**. De la plus simple à la plus coûteuse :
- **retirer les colonnes constantes ou presque** (`VarianceThreshold` ; la variance dépend de l'unité) et les colonnes **redondantes** (deux features corrélées à 0,98) ;
- **filtrer selon le lien avec la cible** : `SelectKBest` garde les $k$ meilleures features selon un score univarié (un test statistique, ou l'**information mutuelle** du ch. 6) ;
- **juger un sous-ensemble par un modèle** : retirer une à une les features les moins utiles (`RFE`), ou laisser le Lasso (ch. 9) mettre des poids à zéro.

Une sélection se rejoue comme toute préparation, et celle qui regarde la **cible** s'apprend sur l'entraînement seul : sinon, sur du pur bruit, le score devient excellent et faux (8.25).

## 12.7 · La réduction de dimension ⏩

La **réduction de dimension** (*dimensionality reduction*) fabrique de **nouvelles** features, moins nombreuses, en combinant les anciennes, comme l'indice de masse corporelle (IMC) résume une taille et une masse. Sauf redondance exacte, on perd un peu d'information, ce que mesure l'erreur de reconstruction du §12.7.1.

### 12.7.1 · L'analyse en composantes principales (PCA) ⏩

**L'idée.** La PCA (*principal component analysis*, analyse en composantes principales) cherche une **droite** passant par le centre du nuage et **projette** chaque point sur elle : chaque exemple n'est plus décrit que par sa position le long de la droite. Quelle droite ? Celle où les points projetés restent le plus **étalés**, celle qui garde le plus de ce qui distinguait les exemples ; l'étalement se mesure par la **variance** des positions.

> ✋ **Arrête-toi — la droite qui tourne** — Une droite tourne autour du centre d'un nuage allongé. La variance des points projetés est la plus grande quand la droite fait 20° avec l'axe horizontal. À quel angle est-elle la plus petite ?
> Écris ta réponse avant de lire la suite.
>
> <details><summary>Réponse</summary>
>
> À 110° (20° + 90°) : la direction perpendiculaire, celle de la largeur du nuage. C'est la deuxième composante principale.
>
> </details>

![Un nuage centré et allongé ; une droite tourne de 0° à 180° autour de son centre, chaque point est relié à sa projection, et la courbe de la variance des projections se trace à droite : maximum vers 32°, la composante 1, minimum 90° plus loin, la composante 2](figures/anim_droite_tourne.gif)

*Regarde les pieds orange se resserrer quand la droite traverse la largeur du nuage, et la courbe culminer quand elle suit sa longueur. — [version fixe](figures/anim_droite_tourne.png) · [pas à pas](figures/anim_droite_tourne_pas.png) · à ton rythme dans le notebook (cellule 🎞️)*

La PCA, c'est l'angle qui maximise cette courbe (🎨 12.22 fige deux positions de la droite). Pour le calculer sans faire tourner de droite, trois outils de maths, nouveaux pour toi.

> 🧮 **Rappel maths — la matrice de covariance** — Avec $p$ features, on range les variances (sur la diagonale) et les covariances du ch. 2 (en position $(j, l)$) dans une matrice **symétrique** $\boldsymbol{\Sigma}$ de taille $(p, p)$. Avec les données centrées $\mathbf X_c$ :
> $$\boldsymbol{\Sigma} = \frac{1}{n - 1} \cdot \mathbf X_c^\top \mathbf X_c$$
> car le coefficient $(j, l)$ de $\mathbf X_c^\top \mathbf X_c$ est $\sum_i x_{c,ij} \cdot x_{c,il}$. *Mini-exemple :* les points $(0, 1)$, $(2, 2)$ et $(4, 6)$ ont pour moyenne $(2, 3)$ ; centrés, ils deviennent $(-2, -2)$, $(0, -1)$ et $(2, 3)$. Les sommes valent $\sum x^2 = 8$, $\sum y^2 = 14$, $\sum xy = 10$, d'où, en divisant par $n - 1 = 2$ :
>
> $$\boldsymbol{\Sigma} = \begin{pmatrix} 4 & 5 \cr 5 & 7 \end{pmatrix}.$$
>
> En NumPy, `np.cov(X, rowvar=False)` calcule la même matrice.

> 🧮 **Rappel maths — projeter un point sur une droite** — Soit une droite passant par l'origine, de direction un vecteur **unitaire** $\mathbf{u}$. Le point de la droite le plus proche d'un point $\mathbf{x}$ (sa **projection orthogonale**) est $t \cdot \mathbf{u}$, avec la **coordonnée** $t = \mathbf{x} \cdot \mathbf{u}$, un simple produit scalaire (0B) ; le segment qui va de $t \cdot \mathbf{u}$ à $\mathbf{x}$ est perpendiculaire à la droite. *Mini-exemple :* avec $\mathbf{u} = (0{,}6 ;\ 0{,}8)$ et $\mathbf{x} = (2, 3)$ : $t = 1{,}2 + 2{,}4 = 3{,}6$, la projection est $(2{,}16 ;\ 2{,}88)$, et l'écart $(-0{,}16 ;\ 0{,}12)$ est bien perpendiculaire à $\mathbf{u}$ ($-0{,}096 + 0{,}096 = 0$). Pour un nuage centré, $\mathbf{t} = \mathbf X_c\mathbf{u}$ donne toutes les coordonnées, de variance $\mathbf{u}^\top \boldsymbol{\Sigma}\mathbf{u}$ (∂ 12.8) : c'est la courbe du GIF.
>
> <details><summary>Vérifier sur les trois points de l'encadré précédent</summary>
>
> Avec ce même $\mathbf{u}$, les coordonnées valent $-2{,}8$, $-0{,}8$ et $3{,}6$, de variance $(7{,}84 + 0{,}64 + 12{,}96)/2 = 10{,}72$, et $\mathbf{u}^\top \boldsymbol{\Sigma}\mathbf{u} = 0{,}36 \times 4 + 2 \times 0{,}48 \times 5 + 0{,}64 \times 7 = 10{,}72$.
>
> </details>

> 🧮 **Rappel maths — vecteurs propres et valeurs propres (l'intuition)** — Une matrice carrée transforme un vecteur en un autre vecteur. Un **vecteur propre** (*eigenvector*) de $\boldsymbol{\Sigma}$ est une direction que la matrice ne fait pas tourner : $\boldsymbol{\Sigma}\mathbf{u} = \lambda \cdot \mathbf{u}$, et le nombre $\lambda$ est la **valeur propre** (*eigenvalue*) associée. *Mini-exemple :* prends
>
> $$\boldsymbol{\Sigma} = \begin{pmatrix} 3 & 1 \cr 1 & 3 \end{pmatrix}.$$
>
> Alors $\boldsymbol{\Sigma}(1, 1)^\top = (4, 4)^\top = 4 \cdot (1, 1)^\top$ et $\boldsymbol{\Sigma}(1, -1)^\top = 2 \cdot (1, -1)^\top$ : deux vecteurs propres, de valeurs propres 4 et 2. On admet trois propriétés d'une matrice de covariance : ses $p$ vecteurs propres peuvent être choisis **unitaires et orthogonaux** deux à deux ; ses valeurs propres sont positives ou nulles ; et, pour un vecteur propre unitaire $\mathbf{u}$, la variance du nuage dans la direction $\mathbf{u}$ vaut $\mathbf{u}^\top \boldsymbol{\Sigma}\mathbf{u} = \lambda$. La **direction de variance maximale est le vecteur propre de la plus grande valeur propre** (∂ 12.8 le démontre ; ici $(1, 1)/\sqrt{2}$, variance 4, contre 3 le long de chaque axe). Pour les calculer, on utilise la **décomposition en valeurs singulières** (SVD, *singular value decomposition*), en boîte noire : `np.linalg.svd(Xc, full_matrices=False)` écrit $\mathbf X_c = \mathbf{U}\mathbf{S}\mathbf{V}^\top$, et les lignes de $\mathbf{V}^\top$ sont les vecteurs propres de $\boldsymbol{\Sigma}$, rangés par valeur propre décroissante, avec $\lambda_j = s_j^2/(n - 1)$.
>
> <details><summary>Pourquoi les lignes de V<sup>T</sup> sont les vecteurs propres</summary>
>
> Dans la SVD, les lignes de $\mathbf{V}^\top$ sont unitaires et orthogonales, $\mathbf{S}$ est diagonale, de coefficients positifs $s_1 \ge s_2 \ge \dots$, et les colonnes de $\mathbf{U}$ sont elles aussi unitaires et orthogonales ($\mathbf{U}^\top\mathbf{U} = \mathbf{I}$). D'où $\mathbf X_c^\top \mathbf X_c = \mathbf{V}\mathbf{S}\mathbf{U}^\top\mathbf{U}\mathbf{S}\mathbf{V}^\top = \mathbf{V}\mathbf{S}^2\mathbf{V}^\top$, donc $\boldsymbol{\Sigma}\mathbf{V} = \mathbf{V}\mathbf{S}^2/(n - 1)$ : chaque colonne de $\mathbf{V}$ est un vecteur propre, de valeur propre $s_j^2/(n - 1)$.
>
> </details>

**La PCA en une phrase.** La **première composante principale** (*principal component*) est la direction unitaire $\mathbf u_1$ qui maximise la variance des projections ; la deuxième maximise la variance parmi les directions **orthogonales** à la première, et ainsi de suite. Ce sont les vecteurs propres de $\boldsymbol{\Sigma}$, rangés par valeur propre décroissante ; la variance le long de la composante $j$ vaut $\lambda_j$. On en garde $k$.

```text
fit(X):                                    # on the training set only
    mu  <- mean of each column of X
    Xc  <- X - mu                          # centring is required
    U, S, Vt <- svd(Xc)                    # black box: np.linalg.svd(Xc, full_matrices=False)
    W_k <- first k rows of Vt              # the k components, unit and orthogonal
    lambda_j <- S_j ** 2 / (n - 1)         # variance along each component
transform(X):          Z    <- (X - mu) @ W_k.T          # n x k coordinates
inverse_transform(Z):  Xhat <- Z @ W_k + mu              # back to the p original features
```

Les nouvelles coordonnées ne sont **pas corrélées**, et leur variance décroît d'une composante à la suivante. Le **signe** d'une composante est arbitraire ($-\mathbf{u}$ est aussi un vecteur propre) : une convention le fixe (🔨 12.27).

**Combien de composantes ?** La **part de variance expliquée** (*explained variance ratio*) par la composante $j$ vaut $\lambda_j / \sum_l \lambda_l$, sa part de la variance totale. On garde le plus petit $k$ dont le cumul dépasse un seuil (90 % : `PCA(n_components=0.9)`), ou, mieux, on choisit $k$ comme un **hyperparamètre**, en validation (ch. 15).

![Part de variance expliquée par chacune des 10 composantes d'un dataset synthétique, et sa part cumulée](figures/variance_expliquee.png)

*À regarder : dix features mesurées, mais seulement trois barres hautes ; la courbe cumulée passe 90 % à la troisième.*

**Reconstruire.** $\hat{\mathbf{X}} = \mathbf{Z}\mathbf W_k + \boldsymbol{\mu}$ ramène dans l'espace des features. Avec toutes les composantes, la reconstruction est exacte ; avec $k$, l'erreur de reconstruction (la moyenne des distances au carré entre $\mathbf{x}$ et $\hat{\mathbf{x}}$) vaut la somme des variances des directions écartées, au facteur $(n - 1)/n$ près : aucune projection linéaire de dimension $k$ ne fait mieux.

**Le whitening** (*blanchiment*) divise chaque coordonnée par $\sqrt{\lambda_j}$ : des features non corrélées **et** de variance 1 (`PCA(whiten=True)`). Avec les valeurs propres 4 et 2, une coordonnée de 3 devient $1{,}5$ sur la première composante, $3/\sqrt{2} \approx 2{,}12$ sur la seconde. Il donne autant de poids aux petites directions, souvent du bruit, qu'aux grandes.

![Whitening : (a) un nuage corrélé et ses axes principaux ; (b) ses coordonnées PCA ; (c) après whitening](figures/blanchiment.png)

*À regarder : de (b) à (c), le nuage allongé devient rond.*

**Ce que la PCA ne fait pas.** Elle ignore les **labels** : deux classes allongées côte à côte, comme deux cigares parallèles, se distinguent par la petite direction, qu'elle jette en premier. Elle ne fabrique que des combinaisons **linéaires** (jamais l'IMC). Elle dépend des **unités** (centrer est obligatoire, réduire est un choix, §12.7.2), craint les **points aberrants** (la variance compte les écarts au carré), et ses composantes, des mélanges de toutes les features, s'interprètent mal.

### 12.7.2 · Standardisation et PCA pour des images ⏩

Une image de $h \times l$ pixels se range en une liste de $h \cdot l$ nombres (`image.reshape(-1)`) : chaque pixel devient une feature (les réseaux convolutifs du ch. 21 exploiteront leurs voisinages). Les composantes d'une PCA de pixels sont elles-mêmes des images, et un classifieur peut travailler sur les coordonnées, bien moins nombreuses que les pixels. Ici, les petits chiffres de scikit-learn (`load_digits` : 8 × 8 pixels).

![Les « chiffres propres » : l'image moyenne et six composantes, puis un 3 et un 7 que la PCA n'a pas vus, reconstruits avec k = 1 à 40 composantes, et l'original](figures/chiffres_propres.png)

*À regarder : le 3 devient lisible vers k = 10, alors que l'image a 64 pixels.*

> ⚠️ **Piège classique — standardiser chaque pixel, et juger une PCA sur son entraînement** — (1) **Réduire** chaque pixel est nuisible quand tous ont la même unité : un pixel du fond presque constant voit son bruit amplifié jusqu'à une variance 1 ; on centre seulement. (2) Des reconstructions excellentes des images du `fit` ne disent rien d'une image nouvelle : une PCA se juge sur des données qu'elle n'a pas vues (📦 12.28).

> 🕰️ **Mise à jour (2026) — des eigenfaces aux embeddings** — **En 2018 :** on proposait de classer des images à partir de leurs coordonnées dans une PCA des pixels, dans la lignée des *eigenfaces* (1991). · **Aujourd'hui :** on représente une image par son **embedding**, calculé par un réseau pré-entraîné (bonus B1) : en vérification de visages (LFW, le hasard à 50 %), 60,0 % pour les *eigenfaces*, 99,63 % pour FaceNet (2015). La PCA sert sur ces embeddings, pour les compresser ou les visualiser. · **Faut-il quand même l'apprendre ?** Oui : c'est l'outil de base de toute réduction de dimension. · *Sources :* repliées ci-dessous.
>
> <details><summary>Les détails, et les sources</summary>
>
> DeepFace (2014, dans sa version qui combine plusieurs réseaux) atteint 97,35 % ; DeepFace et FaceNet sont entraînés sur des millions de visages extérieurs au benchmark, et les protocoles d'évaluation ne sont pas tout à fait les mêmes, mais l'écart parle de lui-même. *Sources :* [résultats officiels de LFW](http://vis-www.cs.umass.edu/lfw/results.html) ; [Schroff et coll. (2015), FaceNet](https://arxiv.org/abs/1503.03832) ; [M. Turk et A. Pentland (1991)](https://doi.org/10.1162/jocn.1991.3.1.71).
>
> </details>

## 12.8 · Transformer, puis revenir en arrière ⏩

Quand on transforme aussi la **cible** d'une régression : **un transformateur par grandeur**, chacun appris sur l'entraînement, et le chemin inverse pour revenir aux unités d'origine. Une consommation électrique prédite par la température :

```python
temp_scaler = StandardScaler().fit(T_train)     # T_train: (n, 1) temperatures, the feature
kwh_scaler = StandardScaler().fit(y_train)      # y_train: (n, 1) consumptions in kWh, the target
model.fit(temp_scaler.transform(T_train), kwh_scaler.transform(y_train).ravel())
z_hat = model.predict(temp_scaler.transform(T_new))           # in the scaled units of the target
y_hat = kwh_scaler.inverse_transform(z_hat.reshape(-1, 1))    # back to kWh, with the TARGET's transformer
```

*Mini-exemple :* si `kwh_scaler` a appris $\mu = 12$ kWh et $\sigma = 3$ kWh et que le modèle prédit $\hat{z} = 0{,}8$, la prédiction vaut $12 + 0{,}8 \times 3 = 14{,}4$ kWh. Passer $\hat{z}$ dans `temp_scaler.inverse_transform` donnerait un nombre sans aucun sens. scikit-learn emballe ces deux transformations de la cible dans `TransformedTargetRegressor` (📦 12.21).

Hors de la plage d'entraînement, la transformation ne souffre pas, mais le **modèle** extrapole (ch. 9). Si un algorithme exige $[0, 1]$, `MinMaxScaler(clip=True)` ramène aux bornes, au prix d'une information perdue ($-1{,}2$ et $-0{,}1$ deviennent $0$).

## 12.9 · Par échantillon, par feature, par élément

Une transformation traite le tableau $(n, p)$ **par feature** (chaque colonne, à partir de ses valeurs sur l'entraînement : une standardisation), **par échantillon** (chaque ligne, à partir d'elle-même : un spectre divisé par sa norme, `Normalizer`) ou **par élément** (la même formule dans chaque case : des grammes convertis en kilogrammes, une racine carrée). Seule la transformation par feature **apprend** des paramètres sur les autres exemples, donc a besoin d'un `fit` et obéit à la règle d'or ; les deux autres se calculent partout de la même façon. Attention au cas intermédiaire : diviser des pixels par le maximum **observé** dans le dataset, au lieu de 255, c'est apprendre un paramètre.

## 12.10 · Transformations et validation croisée ⏩

En validation croisée (ch. 8), la règle d'or s'applique **à l'intérieur** de chaque tour : une mise à l'échelle ajustée sur tout le dataset **avant** la boucle a vu le fold de validation, et le score n'est plus celui d'un modèle face à des données nouvelles.

> ✋ **Arrête-toi — combien de fit ?** — Une validation croisée à 5 folds évalue `make_pipeline(StandardScaler(), LogisticRegression())`. Combien de fois le scaler est-il ajusté, et sur quelle part des données à chaque fois ?
> Écris ta réponse avant de lire la suite.
>
> <details><summary>Réponse</summary>
>
> Cinq fois, une par tour, chaque fois sur les 4 folds d'entraînement (80 % des données) ; le fold de validation n'est que transformé. Un sixième `fit`, sur tout l'entraînement, vient ensuite si l'on réentraîne le modèle retenu.
>
> </details>

La bonne boucle refait le `fit` à chaque tour :

```text
for each fold f:
    train <- all the folds except f ;  val <- fold f
    scaler.fit(train)                          # never on val
    model.fit(scaler.transform(train), y_train)
    score_f <- model.score(scaler.transform(val), y_val)
```

En pratique, on ne l'écrit pas à la main : on met le prétraitement et le modèle dans un **`Pipeline`**, que la validation croisée réentraîne en entier à chaque tour.

```python
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_score

pipe = make_pipeline(StandardScaler(), LogisticRegression())
scores = cross_val_score(pipe, X, y, cv=5)    # the scaler is fitted on 4 folds, applied to the 5th
```

Pour une simple mise à l'échelle sur beaucoup d'exemples, la fuite change souvent peu le score ; pour une transformation qui regarde la **cible** (une sélection de features, un encodage par la moyenne de la cible), elle peut être énorme, et elle ne se voit pas : seule une procédure qui l'empêche par construction protège (🔬 12.31).

> ⚠️ **Piège classique — « la bibliothèque s'en occupe »** — `cross_val_score` ne peut réajuster que ce qu'on lui donne. Si tu standardises `X` **avant** de l'appeler, la fonction ne reçoit que des nombres déjà transformés : elle ne sait même pas qu'un scaler a existé. La bibliothèque fait bien les choses seulement quand le prétraitement est **dans** l'estimateur évalué, grâce à un `Pipeline`.

> 🕰️ **Mise à jour (2026) — la fuite par le prétraitement** — **En 2018 :** la fuite s'illustrait par une mise à l'échelle calculée avant la boucle de validation croisée. · **Aujourd'hui :** la page « Common pitfalls » de scikit-learn en fait une pratique standard : découper d'abord, `fit` sur l'entraînement seul, un `Pipeline` donné tel quel à `cross_val_score` ou `GridSearchCV`. · **Faut-il quand même l'apprendre ?** Oui : un `Pipeline` protège de la fuite par le prétraitement, pas des fuites par groupes ou par le temps (ch. 8). · *Source :* [scikit-learn, « Common pitfalls and recommended practices »](https://scikit-learn.org/1.6/common_pitfalls.html).

> 💼 **En entreprise** — À la KDD Cup 2008 (dépistage du cancer du sein), le numéro de patient prédisait le diagnostic, sans doute parce que des sources fusionnées gardaient leur origine : une fuite au sens de Kaufman et coll. (2012), une information sur la cible indisponible au moment de prédire. *Source :* [Kaufman et coll. (2012)](https://doi.org/10.1145/2382577.2382579).

## 12.11 · Voir des données en grande dimension

Pour **regarder** un dataset de dizaines de features, on le projette en 2D. Les deux premières composantes d'une PCA sont un bon premier essai, mais une projection linéaire mélange souvent les groupes. Deux méthodes **non linéaires** font mieux :

- **t-SNE** (van der Maaten et Hinton, 2008) cherche une carte où chaque point garde à peu près ses **voisins** ; son réglage, la **perplexité** (la notion du ch. 6), est le nombre effectif de voisins pris en compte (30 par défaut) ;
- **UMAP** (McInnes et coll., 2018) poursuit le même but, plus vite sur de gros datasets, réglé par `n_neighbors`.

![Les 1 797 petits chiffres de scikit-learn vus en 2D par une PCA (groupes mêlés), par t-SNE et par UMAP (groupes séparés)](figures/pca_tsne_umap.png)

*À regarder : les dix couleurs mêlées à gauche, séparées au milieu et à droite ; les écarts entre groupes, eux, ne veulent rien dire.*

Les **tailles** des groupes et les **distances entre groupes** n'y ont pas forcément de sens, et des réglages peuvent faire apparaître des groupes dans un nuage sans structure (Wattenberg et coll., 2016 ; le notebook te fait tourner le bouton de la perplexité avant 📦 12.30). Ces cartes servent à **voir**, pas à mesurer.

> 🕰️ **Mise à jour (2026) — t-SNE et UMAP pour visualiser** — **En 2018 :** la PCA était la seule méthode présentée pour réduire la dimension. · **Aujourd'hui :** on visualise avec `sklearn.manifold.TSNE` (`max_iter` depuis la version 1.5) et `umap-learn` (0.5). `TSNE` n'a **pas** de `transform` (un point nouveau ne se place pas sur une carte existante), `UMAP` en a un ; on réduit d'abord à une cinquantaine de features par une PCA. · **Faut-il quand même l'apprendre ?** Oui : la PCA compresse, t-SNE et UMAP servent à voir (📦 12.30). · *Sources :* repliées ci-dessous.
>
> <details><summary>Les détails, et les sources</summary>
>
> La fonction de coût de t-SNE n'est pas convexe : deux initialisations donnent des cartes différentes. Le premier appel d'UMAP est lent, le temps que Numba, un compilateur à la volée pour Python, traduise son code en code machine. La PCA reste l'outil pour **compresser** : linéaire, rapide, inversible à l'erreur de reconstruction près, applicable telle quelle à des données nouvelles. *Sources :* [`sklearn.manifold.TSNE`](https://scikit-learn.org/1.6/modules/generated/sklearn.manifold.TSNE.html) ; [umap-learn, « Transforming New Data with UMAP »](https://umap-learn.readthedocs.io/en/latest/transform.html) ; [van der Maaten et Hinton (2008)](https://www.jmlr.org/papers/v9/vandermaaten08a.html) ; [McInnes et coll. (2018)](https://arxiv.org/abs/1802.03426) ; [Wattenberg et coll. (2016), « How to Use t-SNE Effectively »](https://distill.pub/2016/misread-tsne/).
>
> </details>

## 12.12 · Assembler les données avec pandas et SQL ⏩

Avant de nettoyer, il faut souvent **assembler** plusieurs tables (des ventes et des magasins), avec des dates écrites en texte. Deux outils, demandés en entretien, couvrent l'essentiel.

> 🧮 **Rappel outil — dates, jointures et tableaux croisés avec pandas** — `pd.to_datetime` convertit une colonne de texte en dates (`errors="coerce"` met `NaT`, la valeur manquante des dates, sur ce qui ne se lit pas) ; l'accesseur `.dt` en extrait l'année, le mois, le jour de la semaine (`.dt.year`, `.dt.month`, `.dt.dayofweek`), et la différence de deux dates est une durée. `merge` fait une **jointure** : il associe les lignes de deux tables qui partagent une clé. Par défaut (`how="inner"`), il ne garde que les lignes qui ont une correspondance des deux côtés ; avec `how="left"`, toutes les lignes de la table de gauche sont gardées, et celles qui n'ont pas de correspondance reçoivent `NaN` (à compter avant de continuer). `pivot_table` fait un **tableau croisé** : une ligne par valeur d'une clé, une colonne par valeur d'une autre, et dans chaque case une statistique (`aggfunc="sum"`, `"mean"`, `"count"`).
> <details><summary>L'exemple en code</summary>
>
> ```python
> sales = pd.DataFrame({"shop": ["A", "B", "A", "C"],
>                       "date": ["2026-03-01", "2026-03-15", "2026-04-02", "2026-04-20"],
>                       "amount": [120.0, 80.0, 45.0, 60.0]})
> sales["date"] = pd.to_datetime(sales["date"])
> sales["month"] = sales["date"].dt.month
> shops = pd.DataFrame({"shop": ["A", "B"], "city": ["Lyon", "Nantes"]})
> full = sales.merge(shops, on="shop", how="left")      # shop C has no city: NaN
> full.pivot_table(index="city", columns="month", values="amount", aggfunc="sum")
> ```
>
> Le tableau croisé n'a pas de ligne pour le magasin C et a une case vide pour Nantes en avril : deux informations à remarquer.
>
> </details>

> 🧮 **Rappel outil — SQL en six mots-clés** — Les données d'une entreprise vivent souvent dans une **base de données** relationnelle, qu'on interroge en SQL. Une requête s'écrit `SELECT … FROM … JOIN … WHERE … GROUP BY … ORDER BY …`, mais se comprend mieux dans son ordre logique d'évaluation : `FROM` (la table de départ) et `JOIN … ON …` (les tables associées par une clé ; `JOIN` seul ne garde que les lignes qui ont une correspondance, `LEFT JOIN` garde toutes les lignes de la table de gauche), `WHERE` (le filtre des lignes), `GROUP BY` (les groupes, avec des agrégats comme `COUNT(*)`, `AVG(…)`, `SUM(…)`), `SELECT` (les colonnes du résultat) et `ORDER BY` (le tri). En Python, le module `sqlite3` (fourni avec Python) crée une base dans un fichier ou en mémoire, et `pd.read_sql` rend le résultat d'une requête dans un `DataFrame`.
> <details><summary>L'exemple en code (les tables de l'encadré précédent)</summary>
>
> ```python
> import sqlite3
> con = sqlite3.connect(":memory:")            # a database in memory
> sales.to_sql("sales", con, index=False)       # a DataFrame becomes a table
> shops.to_sql("shops", con, index=False)
> query = """
> SELECT s.city, COUNT(*) AS n_sales, AVG(v.amount) AS mean_amount
> FROM sales AS v
> JOIN shops AS s ON v.shop = s.shop
> WHERE v.amount > 50
> GROUP BY s.city
> ORDER BY n_sales DESC
> """
> pd.read_sql(query, con)
> ```
>
> La vente de 45 € est écartée par `WHERE`, celle du magasin C par la jointure (pas de ville) : il reste une vente à Lyon et une à Nantes.
>
> </details>
>
> Une jointure qui perd ou duplique des lignes sans qu'on le remarque est une erreur classique : on compte les lignes avant et après (📦 12.15).

## 12.13 · Fabriquer des features

Nettoyer et mettre à l'échelle ne crée aucune information. Fabriquer des features, le **feature engineering** (ch. 1), en crée à partir de ce qu'on sait du problème, et aide souvent plus qu'un modèle plus gros. Cinq gestes couvrent l'essentiel :

- **le logarithme d'une variable asymétrique** (un prix, un revenu, une population) : $\log(1 + x)$ ramène une longue traîne vers une forme plus symétrique, et un écart de 10 % pèse pareil en bas et en haut de l'échelle ;
- **un rapport** : la masse divisée par la longueur, un revenu par personne, des pièces par logement. Un modèle linéaire ne fabrique pas seul un rapport ; un arbre en a besoin de nombreuses séparations ;
- **un découpage en classes** (*binning*) : un âge en tranches (moins de 25 ans, 25 à 40…), quand l'effet change par paliers ;
- **des dates** : l'année, le mois, le jour de la semaine, une durée entre deux dates (📦 12.14) ;
- **une interaction** : le produit de deux features, quand l'effet de l'une dépend de l'autre.

La règle d'or dit lesquels demandent un `fit` : **ce qui se calcule à partir d'une seule ligne n'en a pas besoin**. Un logarithme, un rapport, le jour de la semaine se calculent de la même façon à l'entraînement et en production. Des tranches définies d'avance (25 et 40 ans) aussi ; des tranches **apprises** sur les données (les quartiles de l'âge, `KBinsDiscretizer`) s'apprennent sur l'entraînement seul, comme un scaler. Enfin, une feature fabriquée ne doit utiliser que ce qui sera connu au moment de prédire : la durée d'un séjour ne prédit pas l'admission à l'hôpital (ch. 8). ✏️ 12.34 (facultatif) te fait choisir ces gestes sur un cas ; le 🏆 12.33 en profite.

## Les pièges classiques ⚠️ (récapitulatif)

| Piège | Exemple | Ce qu'il faut faire |
|---|---|---|
| ajuster une transformation sur tout le dataset | standardiser `X`, puis le découper ou lancer une validation croisée | découper d'abord ; `fit` sur l'entraînement seul ; un `Pipeline` en validation croisée |
| refaire un `fit` sur les données nouvelles | `scaler.fit_transform(X_test)` ; un scaler réappris sur chaque mesure reçue en production | `transform` avec les paramètres appris à l'entraînement |
| croire à un bug quand le test sort de $[0, 1]$ | « la normalisation est cassée : une valeur dépasse 1 » | c'est normal ; `clip=True` seulement si l'algorithme l'exige |
| coder une catégorie nominale par des entiers | trois marques de voiture codées 0, 1 et 2 pour une régression linéaire | one-hot ; un code entier seulement pour un ordre qui a un sens |
| `pd.get_dummies` séparément sur l'entraînement et le test | une catégorie absente du test : une colonne de moins, décalée | `OneHotEncoder` appris sur l'entraînement (`handle_unknown`) |
| supprimer les lignes incomplètes sans regarder lesquelles | `dropna()` retire surtout un groupe ou une période | compter les lignes perdues par groupe ; imputer, avec un indicateur si besoin |
| min-max ou z-score avec des points aberrants | toutes les valeurs ordinaires écrasées près de 0 | `RobustScaler`, ou traiter les points aberrants d'abord |
| PCA sans standardiser des features d'unités différentes | un revenu en euros accapare la première composante face à un âge en années | standardiser d'abord ; seulement centrer si toutes les features ont la même unité |
| lire des distances sur une carte t-SNE | « ces deux groupes sont loin, donc très différents » | t-SNE et UMAP servent à voir des voisinages, pas à mesurer |
| `inverse_transform` avec le mauvais transformateur | la prédiction ramenée avec le scaler de la feature | un transformateur par grandeur ; la cible avec le sien |

## Liens avec les autres chapitres 🔗

- **0A, 0B, ch. 2** : pandas, classes Python ; produit scalaire et transposée ; moyenne, variance, quartiles, covariance.
- **Ch. 5, 7, 9** : descente de gradient, distances et pénalités, toutes sensibles à l'échelle (🔬 12.29, 🔁 12.R2, 12.R3).
- **Ch. 8** : validation croisée et fuites ; **ch. 11** : la moyenne incrémentale (🔁 12.R1).
- **Ch. 13** : arbres insensibles à l'échelle, k plus proches voisins et SVM qui en dépendent.
- **Ch. 15 et MP3** : `Pipeline`, `ColumnTransformer`, recherche d'hyperparamètres, sauvegarde.
- **Ch. 22 à 24, bonus B1** : tes scalers sur des séries temporelles ; les embeddings, successeurs de la PCA des pixels.
- **Annexe [L'algèbre linéaire comme outil](../../annexes/algebre_lineaire_outil.md)** : la PCA vue comme les axes d'une ellipse, entre valeurs propres, SVD et approximation de rang faible.

## Guide de lecture et de travail

**Lecture.** Les sections marquées ⏩ sont celles du **parcours rapide** (§12.2 à §12.8, §12.10 et §12.12) ; les autres parcours lisent toute la fiche. Refais chaque mini-exemple sur papier, et réponds à chaque ✋ avant de déplier sa réponse.

**Parcours rapide.** Tous les quiz et les trois rappels, les exercices 12.1, 12.2 et 12.4, l'oral 🗣️ 12.9 et le cas ⚖️ 12.10, puis, dans le notebook, 12.11, 12.13 à 12.17, 12.19, 12.20, 12.22, 12.23, 12.28 et 12.31, sans oublier les cinq questions d'entretien. **Parcours maths** et **parcours code** : la liste exacte est dans `docs/PARCOURS.md`. Si tu sautes un exercice dont un autre a besoin, lis son corrigé.

## Pour aller plus loin

- scikit-learn, [« Preprocessing data »](https://scikit-learn.org/stable/modules/preprocessing.html) et [« Common pitfalls and recommended practices »](https://scikit-learn.org/stable/common_pitfalls.html) : la référence des scalers, des encodeurs et de l'imputation, et la page sur les fuites par le prétraitement.
- J. Shlens, [« A Tutorial on Principal Component Analysis »](https://arxiv.org/abs/1404.1100), 2014 : la PCA pas à pas, jusqu'à la SVD.
- M. Wattenberg et coll., [« How to Use t-SNE Effectively »](https://distill.pub/2016/misread-tsne/), *Distill*, 2016 : ce qu'une carte t-SNE ne dit pas.
- S. Kaufman et coll., [« Leakage in Data Mining »](https://doi.org/10.1145/2382577.2382579), *ACM TKDD*, 2012 : la fuite, avec des cas de compétitions.
- M. Kuhn et K. Johnson, [*Feature Engineering and Selection*](https://bookdown.org/max/FES/), 2019, en accès libre : fabriquer et choisir des features, avec des cas réels.

<details>
<summary>📚 Pour aller plus loin — l'augmentation de données à la volée (≈ 2 min)</summary>

Une PCA d'images se calcule parfois sur un dataset grossi une fois pour toutes de copies décalées, tournées ou retournées. Aujourd'hui, l'**augmentation de données** (*data augmentation*) se fait à la volée : à chaque passage dans le `Dataset` d'entraînement, chaque image reçoit une transformation tirée au hasard, si bien que le modèle ne voit presque jamais deux fois la même version. Dans PyTorch, la documentation de torchvision recommande `torchvision.transforms.v2` (version 0.15, 2023), qui gère aussi les boîtes et les masques ; tu t'en serviras au ch. 24. Comme toute préparation, l'augmentation se fait **après** le découpage, sur l'entraînement seul : des copies d'une même image de part et d'autre du découpage sont une fuite (🐛 8.24). *Source :* [torchvision 0.26, « Transforming images, videos, boxes and more »](https://docs.pytorch.org/vision/0.26/transforms.html).

</details>

<details>
<summary>📖 Si tu lis Glassner — chapitre 12 (vol. 1, p. 431-487)</summary>

**Correspondance.** Les sections 12.1 à 12.10 de la fiche portent les numéros du livre ; les sections 12.11 (t-SNE et UMAP), 12.12 (pandas et SQL) et 12.13 (fabriquer des features), les maths de la PCA (encadrés 🧮), l'imputation, les mises à l'échelle robustes, l'API des transformateurs et le `Pipeline` n'existent que dans la fiche. Le chapitre (57 pages, une quarantaine de figures) avance en quatre temps : la règle d'or et les types de données (§12.1 à §12.3.1), le nettoyage (§12.4), les mises à l'échelle (§12.5 à §12.5.4), la réduction du nombre de features (§12.6, §12.7), puis la mécanique des transformations (§12.8 à §12.10). Ses exemples : des vaches et des zèbres reconnus sur des carrés de pelage puis sur des photos entières (p. 434-436, la règle d'or oubliée au déploiement) ; les couleurs de l'arc-en-ciel et des vêtements rangés de la tête aux pieds (p. 437) ; les huit couleurs d'une boîte de crayons de 1903 en one-hot (p. 438-440), qu'il emploie d'abord pour les labels et conseille de faire en fin de préparation ; une girafe mal orthographiée (p. 440) ; un troupeau d'éléphants aux échelles hétérogènes et un champ « nombre de têtes » constant (p. 443, p. 450) ; un nuage en forme de guitare normalisé, standardisé puis projeté (p. 444-458) ; des températures transformées ensemble (p. 450) ; l'IMC (p. 451) ; six huskies copiés des milliers de fois pour une PCA de pixels, les *eigendogs* (p. 459-468) ; le trafic du matin prédit par la température de la nuit (p. 468-475, ✏️ 12.4) ; des extraits sonores, des relevés météo et des tailles converties pour les trois découpes du §12.9 (p. 475-480) ; la validation croisée, où son min-max **global** (« *multivariate featurewise* », p. 482) est en fait une transformation multivariée (p. 480-485).

**Le livre, corrigé.** Les huit encadrés de la fiche d'origine, résumés ; le texte complet est dans `annexes/errata_livre.md#ch12`.

> ⚠️ **Le livre, corrigé — un ordre inventé ne rend pas une donnée ordinale** — p. 437 : ranger des catégories nominales dans un ordre arbitraire donne des codes stables, pas une donnée ordinale ; un modèle lirait des distances fausses (⚠️ de la section 12.3).

> ⚠️ **Le livre, corrigé — NaN et « 7e-3 »** — p. 441 : `NaN` est une valeur spéciale des flottants (IEEE 754), dont pandas se sert pour marquer une valeur manquante ; Python lit correctement « 7e-3 » (0,007), et $e \approx 2{,}718$ n'est pas la « constante d'Euler » ($\gamma \approx 0{,}577$).

> ⚠️ **Le livre, corrigé — les 68 % ne valent que pour une loi normale** — p. 446 : la standardisation ne change pas la forme de la distribution (⚠️ de la section 12.5.2).

> ⚠️ **Le livre, corrigé — l'IMC n'est pas ce que fait une PCA** — p. 451 : l'IMC est une combinaison non linéaire ; la PCA ne fabrique que des combinaisons linéaires (section 12.7.1, « Ce que la PCA ne fait pas »). Le livre annonce aussi une compression « sans perdre d'information » (p. 451) avant de reconnaître qu'on en jette une partie (p. 458).

> ⚠️ **Le livre, corrigé — l'étendue n'est pas la variance** — p. 455 : la droite de plus grande étendue des projections (deux points extrêmes) n'est pas forcément celle de plus grande variance (tous les points) ; la PCA suit la variance. Il présente aussi la PCA comme l'outil qui a le plus petit effet sur nos résultats (p. 452) : elle ignore la cible et le modèle.

> ⚠️ **Le livre, corrigé — « 5D », standardiser chaque pixel, les reconstructions et *eigen*** — p. 459-467 : une image couleur de $h \times l$ pixels a $3 \cdot h \cdot l$ dimensions, pas 5 ; les *eigenfaces* centrent sans réduire ; ses reconstructions sont jugées sur l'entraînement ; *eigen* veut dire « propre », pas « même » (⚠️ de la section 12.7.2).

> ⚠️ **Le livre, corrigé — échantillons ou features, et le silence d'un son** — p. 476-477 : au début du §12.9.2, il faut lire « features » ; et un min-max par échantillon sur des amplitudes signées n'envoie pas le silence à 0, mais la pointe la plus négative.

> ⚠️ **Le livre, corrigé — « les bibliothèques modernes font tout bien »** — p. 485 : elles ne réajustent que ce qu'on leur donne, d'où le `Pipeline` (⚠️ de la section 12.10).

**Ce que le livre fait autrement.** Il emploie « normaliser » au seul sens du min-max (§12.5.1) et appelle « variables indicatrices » la liste entière des colonnes d'un one-hot ; il ne présente ni l'imputation (seulement « boucher les trous au cas par cas »), ni les mises à l'échelle robustes, ni le `Pipeline` ; il ne dit pas que seules les transformations par feature ont besoin d'un `fit` (section 12.9).

**Coquilles et renvois.** Voir `annexes/errata_livre.md#ch12`.

</details>
