# California Housing

| | |
|---|---|
| **Fichier de secours** | `data/california_housing.csv` (1,9 Mo) |
| **Chargement** | `wb.datasets.load_california(as_frame=True, return_X_y=False, source="auto")` |
| **Source principale** | `sklearn.datasets.fetch_california_housing` (téléchargé, puis mis en cache) ; la copie CSV est utilisée si le téléchargement échoue |
| **Taille** | 20 640 lignes × 9 colonnes (8 features + la cible) |
| **Tâche type** | régression |
| **Licence** | données publiques du recensement américain, diffusées par StatLib ; pas de licence explicite, usage éducatif courant |
| **Téléchargé le** | 2026-09-29 (le CSV est identique octet pour octet aux valeurs de scikit-learn, vérifié par un test) |

## Provenance
Recensement américain de 1990, une ligne par *block group* (quartier de 600 à 3 000 habitants environ). Référence : Pace, R. K. & Barry, R. (1997). *Sparse Spatial Autoregressions*. Statistics & Probability Letters, 33, 291-297.

## Variables
| Colonne | Description |
|---|---|
| `MedInc` | revenu médian du quartier (en dizaines de milliers de dollars) |
| `HouseAge` | âge médian des logements (années) |
| `AveRooms` | nombre moyen de pièces par ménage |
| `AveBedrms` | nombre moyen de chambres par ménage |
| `Population` | population du quartier |
| `AveOccup` | nombre moyen de personnes par ménage |
| `Latitude`, `Longitude` | position du quartier |
| `MedHouseVal` | **cible** : valeur médiane des logements, en centaines de milliers de dollars (3,5 = 350 000 dollars) |

## Biais et limites
- **Valeurs plafonnées** : la cible est tronquée à 5,0 (≥ 500 000 dollars), l'âge à 52 ans et le revenu à 15. Un modèle ne peut pas apprendre au-delà : à repérer sur un histogramme (ch. 12).
- Moyennes par ménage parfois aberrantes (`AveOccup` jusqu'à 1 243) : quartiers atypiques (foyers, résidences).
- Données de 1990 : les prix d'aujourd'hui n'ont plus rien à voir. C'est un jeu d'entraînement, pas un outil d'estimation.

## ⚖️ Pourquoi pas Boston Housing ?
Le dataset historique « Boston Housing » a été **déprécié dans scikit-learn 1.0 puis retiré en 1.2**. Ses auteurs avaient construit une variable « B » à partir de la proportion d'habitants noirs, en supposant que la ségrégation raciale avait un effet positif sur les prix. Les mainteneurs de scikit-learn déconseillent son usage, sauf pour étudier les questions d'éthique en data science. Ce cas fera l'objet d'un exercice ⚖️.
Source : [documentation scikit-learn 1.1, `load_boston`](https://scikit-learn.org/1.1/modules/generated/sklearn.datasets.load_boston.html).

## Chapitres
8 (400 districts tirés au hasard, revenu médian entre 1 et 8 et valeur non plafonnée : régression polynomiale `PolyFit` du revenu, choix du degré sur un jeu de validation, optimisme du score de validation du degré retenu), 9 (sans les valeurs plafonnées ni les ménages atypiques : 18 980 districts ; `LinearRegression` et $R^2$, courbes d'apprentissage, chemins Ridge et Lasso, une étude Ridge à corriger sur 500 districts, défi 🏆 d'un modèle linéaire régularisé), CP2 (CP2.10 : 2 000 districts, une fuite par la moyenne de la cible par case), MP2 (tous les districts ; jeu de test gelé de 20 %, soit 4 128 districts, graine 2026, ouvert une seule fois), 12 (préparation : où tombent les données de test après un `MinMaxScaler`, sur 200 découpages ; `MinMaxScaler` vers $[-1, 1]$ ; `MedInc` et `AveOccup` face à quatre mises à l'échelle, règle de Tukey ; échelle des features et descente de gradient sur 2 000 districts), 13 (arbre de régression : 2 000 districts pour l'entraînement et 1 000 pour le test, ton arbre identique à celui de scikit-learn, $R^2$ de test 0,57 pour 31 feuilles, 0,44 sans limite), 14 (le découpage du défi, 20 % de test avec `random_state=42` : forêts de régression, score out-of-bag et `n_jobs` sur 5 000 districts ; importance MDI contre permutation, avec une colonne identifiant et une colonne au hasard ajoutées ; courbes d'un gradient boosting selon la profondeur et le learning rate ; ton gradient boosting contre scikit-learn sur 400 districts ; HistGradientBoosting, XGBoost et LightGBM avec early stopping ; un benchmark reproductible ; défi 🏆 RMSE ≤ 0,45, aussi sur trois autres découpages), 15 (forme du fichier chargé par `wb.datasets.load_california`, 20 640 districts et 8 features, en 15.11), CP3 (examen blanc : 🐛 CP3.6, trois fuites dans l'évaluation d'un kNN de régression sur 4 000 districts ; 📈 CP3.8, courbes de validation d'un arbre et de deux gradient boosting sur 6 000 districts), B6 (explicabilité, B6.12 à B6.16 : `wb.explain_data.california()`, un découpage figé de 12 384 districts d'entraînement, 4 128 de validation et 4 128 de test, features arrondies en float32 pour que TreeSHAP reste exact ; coefficients standardisés, importance par permutation, dépendance partielle et ICE, Shapley exact de la librairie, TreeSHAP, choix du fond et feature dupliquée).
