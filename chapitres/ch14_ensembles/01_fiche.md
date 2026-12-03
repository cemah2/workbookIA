# 14 · Ensembles — fiche de cours

> **Ce que tu sauras faire.** Plutôt que de faire confiance à un seul modèle, en entraîner beaucoup et les faire **voter** : savoir quand un vote bat chacun de ses membres, et quand il échoue ; construire les trois ensembles d'arbres qu'on utilise vraiment, le **bagging**, la **forêt aléatoire** et **ExtraTrees** ; puis le **boosting**, qui enchaîne des modèles faibles, avec **AdaBoost** et le **gradient boosting** (HistGradientBoosting, XGBoost, LightGBM), la méthode de référence sur les données tabulaires. Tu les écriras toi-même sur tes arbres du ch. 13, identiques à scikit-learn, et tu sauras régler un gradient boosting par early stopping.

| | |
|---|---|
| **Livre** | vol. 1, ch. 14 « Ensembles », p. 539-562 (§14.1 à §14.7) ; annexe repliée en fin de fiche |
| **Temps total estimé** | ≈ 21 h : la fiche ≈ 1,2 h (ses ✋ et ses mini-exemples compris), exercices ≈ 19,5 h, 20 flashcards ≈ 0,7 h ; lecture d'origine facultative (annexe en fin de fiche) |
| **Prérequis** | 0B (exponentielle, logarithme) · ch. 2 (bootstrap, loi de Bernoulli, variance) · ch. 3 (événements indépendants) · ch. 5 (descente de gradient) · ch. 8 (validation croisée, `clone`) · ch. 9 (biais et variance, MSE, early stopping) · ch. 13 (arbres de décision, régression logistique) |
| **Fichiers du chapitre** | `02_exercices.md` (quiz, rappels, papier, réflexion, entretien) · `03_notebook.ipynb` · `04_indices.md` · `05_solutions.md` et `05_solutions.ipynb` · `06_mes_reponses.md` · `flashcards.csv` |
| **mylearn** | `ensemble.py` : `plurality_vote` et `bootstrap_indices` (14.12), `BaggingClassifier` (14.17), `RandomForestClassifier` et `ExtraTreesClassifier` (14.18), `AdaBoostClassifier` (14.24), `GradientBoostingRegressor` (14.25). Tous les membres sont **tes** arbres du ch. 13 (`tree.py`, finis en prologue du notebook : 13.25 et 13.26), créés par **ton** `clone` du ch. 8 |

## Feuille de route

**Objectif en une phrase :** savoir construire, régler et choisir un ensemble d'arbres, et expliquer en une minute la différence entre bagging et boosting. **Temps :** ≈ 21 h, soit 8 à 9 séances de 2 h 30 ; parcours rapide ≈ 8 h.

1. ☐ **Notebook, prologue** : finis ton arbre du ch. 13 (13.25, 13.26), puis la **mise en bouche**.
2. ☐ **Lis** §14.1 à §14.3 → quiz Q1 à Q3, rappels R2 et R3 → papier ✏️ 14.1 et 14.5, cas ⚖️ 14.9 → notebook, partie A (14.11 à 14.14).
3. ☐ **Lis** §14.4 et §14.5 → quiz Q4 à Q7, rappel R1 → papier ∂ 14.3 → notebook, partie B (14.15 à 14.19).
4. ☐ **Lis** §14.7 et §14.8 → quiz Q8 à Q11 → papier ✏️ 14.6 et 14.7, ∂ 14.4, oral 🗣️ 14.8 → notebook, parties C et D (14.20 à 14.28).
5. ☐ **Lis** §14.9 et le bilan → notebook, partie E (14.29 à 14.33), puis la **partie 0** (tes réponses courtes, en fin de notebook) → lecture 📄 14.10.
6. ☐ **Entretien** 14.E1 à 14.E5 à voix haute, une minute chacune, puis les **flashcards** (10 min par jour jusqu'au ch. 15).

Si tu bloques : règle des 15 minutes, puis `04_indices.md`, un niveau à la fois. Les encadrés « 📚 Pour aller plus loin » et le ✏️ 14.2 sont facultatifs.

<details>
<summary>Quel exercice pour quelle section (tableau de correspondance)</summary>

| Section | Quiz 🧠 et rappels 🔁 | Papier ✏️ ∂ et réflexion | Notebook | Entretien 💼 |
|---|---|---|---|---|
| 14.1 Pourquoi ce chapitre | Q1 | | 14.11 | E1 |
| 14.2 Les ensembles | Q1, Q2, R2 | 14.5, 14.9 | 14.13 | |
| 14.3 Le vote | Q3, R3 | 14.1 | 14.11, 14.12, 14.13, 14.14 | |
| 14.4 Le bagging | Q4, Q5, Q10 | 14.3, 14.8 | 14.12, 14.16, 14.17 | E1 |
| 14.5 Les forêts aléatoires, et ExtraTrees | Q6, Q7, R1 | | 14.15, 14.16, 14.18, 14.19 | E2, E4 |
| 14.7 Le boosting | Q8, Q9, Q10 | 14.2 (facultatif), 14.6, 14.8 | 14.22, 14.23, 14.24 | E1 |
| 14.8 Le gradient boosting | Q11, R1 | 14.4, 14.7, 14.10 | 14.20, 14.21, 14.25, 14.26, 14.27, 14.28 | E3, E5 |
| 14.9 Le boosting en pratique | | | 14.29 à 14.33, 14.34 (facultatif) | E4, E5 |

</details>

<details>
<summary>Lire les formules</summary>

Un ensemble a $M$ **membres** (des classifieurs ou des régresseurs), numérotés $m = 1, \dots, M$ ; $h_m(\mathbf{x})$ est la prédiction du membre $m$ pour l'exemple $\mathbf{x}$. Comme au ch. 13, le jeu d'entraînement a $n$ exemples de $p$ features, $y$ est un label (ou une cible réelle en régression), et les classes sont numérotées $0, 1, \dots, K - 1$. Deux sortes de **poids** se croisent : le poids $w_m$ d'un **votant** (§14.3), que le boosting appelle $\alpha_m$, et le poids $w_i$ d'un **exemple** d'entraînement (AdaBoost) ; l'indice dit de quoi l'on parle ($m$ pour un membre, $i$ pour un exemple). $\mathbb{1}[\cdot]$ vaut 1 si la condition est vraie et 0 sinon. $\varepsilon_m$ est l'erreur pondérée du membre $m$ d'AdaBoost, $F_m(\mathbf{x})$ la prédiction d'un gradient boosting après $m$ étapes, $r_i$ un résidu et $\eta$ le learning rate ; $\phi_j$ est la valeur SHAP de la feature $j$ pour une prédiction (§14.9). $\binom{M}{j}$ est le coefficient binomial (« $j$ parmi $M$ »), $q$ la probabilité qu'un votant ait raison, $\rho$ un coefficient de corrélation et $\sigma^2$ une variance. $\ln$ est le logarithme népérien.

</details>

## Objectifs d'apprentissage

À la fin du chapitre, tu sais :
- **expliquer** pourquoi un ensemble réduit l'erreur et quand il échoue (erreurs corrélées, membres pires que le hasard, biais commun des données) ;
- **calculer** à la main un vote pondéré, la probabilité qu'une majorité se trompe, la part des exemples oubliés par un bootstrap, une itération d'AdaBoost et deux itérations de gradient boosting ;
- **implémenter** le vote, le bootstrap, le bagging, la forêt aléatoire, ExtraTrees, AdaBoost et un gradient boosting de régression, sur tes propres arbres ;
- **utiliser** HistGradientBoosting, XGBoost et LightGBM avec early stopping sur des données tabulaires, catégorielles comprises, sous un budget de calcul ;
- **interpréter** l'importance des features (impureté, gain, permutation), et expliquer une prédiction par ses valeurs SHAP ;
- **choisir** entre bagging et boosting selon le biais et la variance du modèle de base.

> 🎯 **Où tu vas t'en servir**
> - **Mini-projet :** MP3 (revenus) : une forêt et un gradient boosting réglé par early stopping sont les modèles à battre du coffre de test, et l'importance par permutation sert l'audit des features.
> - **Entretien :** « bagging ou boosting, quelle différence ? » (💼 14.E1), « plus d'arbres fait-il surapprendre une forêt ? » (14.E2), « XGBoost ou réseau de neurones sur un tableau ? » (14.E3), « peut-on se fier à `feature_importances_` ? » (14.E4), « comment régler un gradient boosting ? » (14.E5).
> - **Métier :** sur des données tabulaires (crédit, fraude, demande, immobilier), le premier modèle sérieux après une régression linéaire ou logistique est une forêt ou un gradient boosting.
> - **Ce que tu sauras montrer :** `mylearn.ensemble`, un bagging, une forêt, AdaBoost et un gradient boosting écrits sur tes propres arbres, identiques à scikit-learn, un modèle sous 0,45 de RMSE sur California, et un boosting réglé en moins de 60 s qui bat une forêt.
> - **Si tu n'as que 20 minutes ce soir :** ✏️ 14.1, 🔮 14.11, les dix premières flashcards.

## L'essentiel en 10 lignes

1. Un **ensemble** combine les prédictions de plusieurs modèles. Il bat ses membres si chacun fait **mieux que le hasard** et si leurs erreurs sont **peu corrélées** : des copies d'un même modèle ne s'améliorent pas en votant.
2. Un ensemble ne corrige pas un **biais commun** à ses membres : si toutes les données d'entraînement penchent dans le même sens, tous les membres penchent avec elles.
3. Le **vote à la pluralité** donne la classe la plus citée ; le **vote pondéré** additionne des poids. Le **vote souple** (*soft voting*) moyenne les probabilités ; c'est celui des forêts de scikit-learn.
4. Un **bootstrap** tire $n$ exemples **avec remise** parmi $n$ : il contient environ 63,2 % d'exemples distincts ; les autres, **out-of-bag**, donnent une validation gratuite.
5. Le **bagging** entraîne chaque membre sur son propre bootstrap et moyenne leurs prédictions : il réduit surtout la **variance**, et sert donc les modèles instables, comme les arbres profonds.
6. Une **forêt aléatoire** ajoute un tirage de **features** à chaque nœud (`max_features`) : ses arbres sont moins corrélés, et leur moyenne varie moins. **ExtraTrees** tire en plus un **seuil** au hasard par feature candidate.
7. Ajouter des arbres à une forêt ne la fait **pas** surapprendre : au-delà de quelques centaines, on ne gagne plus rien, on perd seulement du temps.
8. Le **boosting** entraîne ses membres **l'un après l'autre**, chacun concentré sur les erreurs des précédents ; il réduit surtout le **biais** et combine des **apprenants faibles**, comme les **souches** (arbres de profondeur 1).
9. **AdaBoost** repondère les exemples (les mal classés pèsent plus) et donne à chaque membre un poids $\alpha_m$ qui grandit quand son erreur pondérée diminue ; sa version multi-classe s'appelle **SAMME**.
10. Le **gradient boosting** ajuste chaque nouvel arbre aux **résidus** (le gradient de la loss, changé de signe), multiplie sa contribution par un **learning rate** et s'arrête par **early stopping** : c'est la méthode de référence sur les données tabulaires.

![La carte du chapitre : à gauche, le bagging, où les données donnent M bootstraps, chacun entraîne un arbre profond en parallèle, et leurs prédictions sont moyennées ; à droite, le boosting, une chaîne de souches où chaque souche voit des exemples repondérés (les mal classés grossissent) et dont les votes s'additionnent avec des poids αₘ](figures/carte_ensembles.png)

*À regarder : les flèches. Le bagging les place côte à côte (des membres indépendants, une moyenne), le boosting les enchaîne (chaque membre dépend du précédent) : toute la fiche décline ces deux schémas.*

## 14.1 · Pourquoi ce chapitre ? ⏩

Les ingénieurs n'ont pas attendu le machine learning pour se méfier d'une machine unique : dans le spatial, on fait calculer la même chose par trois copies d'un circuit et l'on garde la réponse de la majorité, pour qu'une panne isolée passe inaperçue ; c'est la **redondance modulaire triple** (*triple modular redundancy*) de l'ordinateur de la fusée Saturn V. Le machine learning reprend l'idée avec des modèles au lieu de circuits : un **ensemble** est un groupe de modèles dont on combine les prédictions, en espérant que les erreurs de l'un soient rattrapées par les autres.

Deux autres raisons font de ce chapitre l'un des plus utiles du workbook. Une foule de modèles minuscules, bien combinés, peut faire jeu égal avec un modèle bien plus lourd : c'est l'idée du boosting (§14.7). Et sur les données **tabulaires** (des lignes et des colonnes, comme Penguins ou California), les ensembles d'arbres, et le **gradient boosting** en tête, restent en 2026 les modèles à battre, devant les réseaux de neurones (§14.8).

> 💼 **En entreprise** — Sur un problème tabulaire (scoring de crédit, détection de fraude, prévision de la demande, prix de l'immobilier), le premier modèle « sérieux » qu'on entraîne après une régression linéaire ou logistique est presque toujours une forêt aléatoire ou un gradient boosting. Les recruteurs posent des questions précises sur leurs réglages : le nombre d'arbres, le learning rate, la profondeur, l'early stopping (💼 14.E1 à 14.E5).

## 14.2 · Les ensembles ⏩

**Pourquoi un vote aide.** On confie les décisions importantes à des assemblées pour que les travers d'un individu ne décident pas seuls. Pour qu'un vote améliore la décision, il faut deux conditions. D'abord, chaque membre doit faire **mieux que le hasard** : un jury de gens qui se trompent plus souvent qu'ils n'ont raison se trompe encore plus souvent en votant. Ensuite, leurs **erreurs** doivent être **peu corrélées** : dix copies du même modèle font dix fois la même erreur, et le vote n'y change rien.

> ✋ **Arrête-toi — trois votants valent-ils mieux qu'un ?** — Trois votants indépendants ont chacun raison 80 % du temps, à deux classes. La majorité des trois a-t-elle raison plus souvent, moins souvent ou aussi souvent que chacun ? Donne la probabilité.
> Écris ta réponse avant de lire la suite.
>
> <details><summary>Réponse</summary>
>
> Plus souvent : 0,896. La majorité a raison si les trois ont raison ($0{,}8^3 = 0{,}512$) ou exactement deux ($3 \times 0{,}8^2 \times 0{,}2 = 0{,}384$) ; le facteur 3 compte les trois façons de choisir le votant qui se trompe.
>
> </details>

> 🧮 **Rappel maths — la loi binomiale et le vote majoritaire** — On lance $M$ fois une expérience à deux issues, indépendantes et de même probabilité de succès $q$ (des épreuves de Bernoulli, ch. 2 ; on note $q$ cette probabilité, car $p$ est déjà le nombre de features). Le nombre $X$ de succès suit la **loi binomiale** :
> $$P(X = j) = \binom{M}{j} \cdot q^j \cdot (1 - q)^{M - j}, \qquad \binom{M}{j} = \frac{M!}{j! \cdot (M - j)!}.$$
> Le **coefficient binomial** $\binom{M}{j}$ compte les façons de choisir les $j$ succès parmi les $M$ épreuves. Appliquée à $M$ votants indépendants qui ont chacun raison avec la probabilité $q$ (à deux classes, $M$ impair), la majorité a raison quand plus de la moitié des votants ont raison :
> $$P(\text{majorité juste}) = \sum_{j > M/2} \binom{M}{j} \cdot q^j (1 - q)^{M - j}.$$
> *Mini-exemple :* sept votants indépendants justes à 80 % : la somme des quatre termes ($j = 4$ à 7) vaut environ $0{,}967$. Ce résultat, connu depuis Condorcet (1785) sous le nom de **théorème du jury**, a sa face sombre : si $q < 0{,}5$, la majorité fait **pire** que chaque votant, et d'autant plus qu'ils sont nombreux. `scipy.stats.binom.sf(M // 2, M, q)` calcule cette somme.

![(a) Probabilité que la majorité de M votants indépendants ait raison, selon M, pour des votants justes à 42 %, 55 % et 65 % ; (b) variance de la moyenne de M modèles de variance 1, selon M, pour des corrélations ρ = 0, 0,2 et 0,6 : elle ne descend pas sous ρ](figures/vote_majorite.png)

*À regarder : la courbe à 42 % descend quand M grandit (panneau a), et les courbes du panneau (b) s'aplatissent sur leur plancher ρ.*

> ⚠️ **Piège classique — des membres « indépendants » ne suffisent pas** — Il faut aussi que chacun fasse mieux que le hasard. Et l'indépendance est un idéal : des modèles entraînés sur les **mêmes** données font souvent les **mêmes** erreurs, sur les exemples difficiles. Toute la suite du chapitre (bootstraps, features tirées, seuils tirés, repondération) sert à fabriquer des membres **différents** ; ✏️ 14.5 et 🔬 14.13 te font mesurer ce que coûte la corrélation.

**Un ensemble ne corrige pas un biais commun.** Un modèle apprend ce que contiennent ses données, défauts compris. Si les décisions passées qui servent d'exemples étaient injustes envers un groupe, ou si ce groupe est rare dans les données, le modèle prolonge ces travers, et une décision qui touche des personnes (un crédit, un recrutement) en hérite. Faire voter plusieurs modèles entraînés sur les **mêmes** données ne change rien : ils partagent le même biais, qui survit au vote. Diversifier les **sources** des données aide ; même alors, un biais commun à toutes les sources reste. ⚖️ 14.9 te fait examiner un cas.

**Les ensembles hors du ML.** Les climatologues agrègent plusieurs modèles du climat aux hypothèses différentes ; les météorologues relancent un même modèle à partir d'états de départ un peu perturbés (la **prévision d'ensemble**) et en tirent une **probabilité** (« 70 % de chances de pluie » : 70 % des membres prévoient de la pluie), comme le vote souple de la section suivante.

## 14.3 · Le vote ⏩

**Pluralité et majorité.** Le **vote à la pluralité** (*plurality voting*) donne à chaque membre une voix pour sa classe prédite, et la classe qui reçoit le plus de voix gagne, même sans majorité absolue : avec trois classes, 40 % des voix peuvent suffire. Le vote à la **majorité** exige plus de la moitié des voix ; à deux classes et avec un nombre impair de votants, les deux règles se confondent. Les égalités pourraient se départager au hasard ; les bibliothèques préfèrent une règle **déterministe**, pour que les prédictions soient reproductibles : scikit-learn, et ta fonction `plurality_vote` (🔨 14.12), donnent la **plus petite** classe parmi les ex aequo (c'est ce que fait `np.argmax`, qui renvoie le premier maximum).

**Le vote pondéré.** Au lieu d'une voix chacun, les membres pèsent plus ou moins, et l'on additionne pour chaque classe les poids des membres qui la désignent ; la classe de plus grand total l'emporte, une classe que personne ne désigne gardant un total nul. Un poids peut même être négatif (il vote **contre**). Avec des poids $w_m$,

$$\hat y(\mathbf{x}) = \arg\max_k \sum_{m=1}^{M} w_m \cdot \mathbb{1}[h_m(\mathbf{x}) = k].$$

*Mini-exemple :* quatre membres classent une photo ; deux disent « chat », avec les poids 3 et −0,7, deux disent « chien », avec les poids 1,8 et 1,8. Le total de « chat » vaut $3 - 0{,}7 = 2{,}3$, celui de « chien » $3{,}6$ : « chien » l'emporte. Sans les poids, chaque animal a deux voix, et la règle d'égalité donne « chat », le premier dans l'ordre alphabétique.

> ✋ **Arrête-toi — compter les voix ou moyenner les confiances ?** — Trois classifieurs donnent à la classe 1 les probabilités 0,9 ; 0,4 et 0,45 (deux classes). Quelle classe donne un vote qui compte les classes prédites ? Et un vote qui moyenne les probabilités ?
> Écris ta réponse avant de lire la suite.
>
> <details><summary>Réponse</summary>
>
> Compter donne la classe 0 (deux voix contre une : 0,4 et 0,45 sont sous 0,5). Moyenner donne la classe 1 : $1{,}75/3 \approx 0{,}583 > 0{,}5$. Le premier membre, très sûr de lui, pèse plus quand on moyenne.
>
> </details>

**Vote dur et vote souple.** Compter les classes prédites, c'est le **vote dur** (*hard voting*). Quand les membres donnent des **probabilités** (`predict_proba`), on peut les **moyenner** et prendre la classe de plus grande probabilité moyenne : c'est le **vote souple** (*soft voting*), qui tient compte de la confiance de chaque membre. C'est lui qu'utilisent le bagging et les forêts de scikit-learn, et ceux de ta librairie (un écart assumé à la forêt d'origine de Breiman, qui comptait les voix) ; le vote dur est ta fonction `plurality_vote`.

**Voting et stacking.** Rien n'oblige les membres à être du même type. `VotingClassifier` de scikit-learn fait voter des modèles différents (une régression logistique, un kNN, une forêt…), en vote dur (`voting="hard"`) ou souple (`voting="soft"`). Le **stacking** (*empilement*) va plus loin : un second modèle, le **méta-modèle** (souvent une régression logistique), **apprend** à combiner les prédictions des membres. Ses données d'entraînement doivent être des prédictions **hors échantillon** (obtenues par validation croisée), sinon il apprendrait à faire confiance au membre qui a appris l'entraînement par cœur : `StackingClassifier` s'en charge (par défaut, 5 folds). 📦 14.14 te fait comparer les deux sur Penguins.

## 14.4 · Le bagging ⏩

**Bootstrap et agrégation.** Le **bagging** (*bootstrap aggregating*, Breiman, 1996) construit un ensemble de modèles du même type, d'ordinaire des arbres de décision, entraînés chacun sur un jeu un peu différent. Chaque jeu est un **bootstrap** du jeu d'entraînement : $n$ tirages **avec remise** parmi les $n$ exemples, comme au ch. 2, où un même exemple peut sortir plusieurs fois et d'autres jamais. Pour prédire, un nouvel exemple passe dans chaque arbre, et l'on vote (classification) ou l'on prend la **moyenne** (régression).

```text
fit(X, y):
    for m = 1..M:
        rows <- n indices drawn uniformly WITH replacement      # a bootstrap sample
        member[m] <- a fresh, unfitted copy of the template     # clone (ch. 8)
        member[m].fit(X[rows], y[rows])
predict_proba(x):
    mean over m of member[m].predict_proba(x)                   # soft vote
predict(x):
    the class of largest mean probability
```

> ✋ **Arrête-toi — ce qu'un bootstrap oublie** — Un bootstrap de 100 tirages avec remise parmi 100 exemples. Combien d'exemples ne sont **jamais** tirés, à peu près ? Devine un nombre avant de calculer.
> Écris ta réponse avant de lire la suite.
>
> <details><summary>Réponse</summary>
>
> Environ 37. Un exemple échappe à un tirage avec la probabilité 0,99, donc aux 100 tirages avec la probabilité $0{,}99^{100} \approx 0{,}366$ ; sur 100 exemples, 36 ou 37 restent dehors. Le notebook te fait tirer ces billes (manipulation avant 14.12).
>
> </details>

> 🧮 **Rappel maths — la limite de $(1 - 1/n)^n$ et le nombre e** — Dans un bootstrap de $n$ tirages parmi $n$ exemples, un exemple donné n'est jamais tiré avec la probabilité $(1 - 1/n)^n$ (les tirages sont indépendants : ch. 3). Quand $n$ grandit, cette probabilité tend vers $e^{-1} \approx 0{,}368$. L'idée tient en une ligne : $\ln\big((1 - 1/n)^n\big) = n \ln(1 - 1/n)$, et $\ln(1 + u) \approx u$ pour $u$ petit (0B), donc $n \ln(1 - 1/n) \approx -1$. La limite est atteinte très vite ($n = 5$ donne déjà $0{,}328$). Par linéarité de l'espérance, un bootstrap contient en moyenne $n \cdot \big(1 - (1 - 1/n)^n\big) \approx 0{,}632 \cdot n$ exemples **distincts**. ∂ 14.3 te fait démontrer ces résultats.

![(a) Probabilité (1 − 1/n)ⁿ qu'un exemple ne soit jamais tiré dans un bootstrap de taille n, et sa limite e⁻¹ ; (b) nombre de fois qu'un exemple apparaît dans un bootstrap de 1 000 tirages parmi 1 000 : 0 fois pour environ 37 % des exemples, à comparer à la loi de Poisson de moyenne 1](figures/bootstrap.png)

*À regarder : la barre « 0 copie » du panneau (b), environ 37 % des exemples, que l'arbre ne verra jamais.*

**Les exemples out-of-bag.** Chaque arbre n'a donc jamais vu environ 36,8 % des exemples d'entraînement : ce sont ses exemples **out-of-bag** (*hors du sac*, OOB). Pour estimer l'accuracy de l'ensemble sans jeu de validation, on prédit chaque exemple d'entraînement avec les seuls arbres qui ne l'ont **pas** vu : c'est le **score out-of-bag** (`oob_score=True` dans scikit-learn, `oob_score_` après `fit`). C'est une estimation honnête, un peu pessimiste (chaque exemple n'est prédit que par une partie de l'ensemble), qui évite de sacrifier des données à la validation.

**Pourquoi le bagging marche : la variance.** Un arbre profond a peu de biais mais beaucoup de **variance** (ch. 9, ch. 13) : un autre tirage des données donne un autre arbre. Moyenner de nombreux arbres réduit cette variance, sans toucher au biais. Mais les arbres d'un bagging, entraînés sur des bootstraps du **même** jeu, se ressemblent ; l'encadré suivant dit combien cette ressemblance limite le gain.

> 🧮 **Rappel maths — la variance d'une moyenne de modèles corrélés** — Soient $M$ prédictions de même variance $\sigma^2$, dont chaque paire a la même corrélation $\rho$ (covariance $\rho \cdot \sigma^2$). La variance de leur moyenne vaut
> $$\operatorname{Var}\Big(\frac1M \sum_{m} h_m\Big) = \rho \cdot \sigma^2 + \frac{1 - \rho}{M} \cdot \sigma^2.$$
> *Pourquoi :* la variance d'une somme est la somme de toutes les covariances, soit $M$ variances $\sigma^2$ et $M(M - 1)$ covariances $\rho \cdot \sigma^2$ ; on divise par $M^2$. Avec $\rho = 0$, on retrouve $\sigma^2/M$, qui tend vers 0. Avec $\rho > 0$, le second terme disparaît quand $M$ grandit, mais le premier reste : **aucun nombre d'arbres ne descend sous $\rho \cdot \sigma^2$**. *Mini-exemple :* $\sigma^2 = 1$ et $\rho = 0{,}5$ : 10 arbres donnent $0{,}55$, une infinité donne 0,5. Pour aller plus bas, il faut **décorréler** les arbres : c'est l'idée de la forêt aléatoire.

**Les deux réglages.** La taille de chaque bootstrap : $n$ tirages parmi $n$ (`max_samples=1.0` dans `BaggingClassifier` et ta librairie, `None` dans les forêts) ; de plus petits bootstraps rendent les arbres plus différents et plus rapides, au prix d'arbres moins bons. Le nombre d'arbres : plus on en met, plus la variance baisse (encadré 🧮), jusqu'à un gain négligeable, des **rendements décroissants** ; on en met d'ordinaire **100 à 500** (100 par défaut dans scikit-learn), et le score out-of-bag ou la validation croisée dit quand s'arrêter. Le bagging n'aide que les modèles **instables** : moyenner des régressions linéaires entraînées sur des bootstraps redonne à peu près la même régression linéaire.

> ⚠️ **Piège classique — autant d'arbres que de classes** — Une règle qui circule conseille autant de membres que de classes. Elle vient d'un cadre très particulier (des ensembles **en ligne** de membres supposés indépendants) et ne s'applique ni aux forêts, dont les arbres sont corrélés, ni au boosting. Une forêt de trois arbres pour trois classes est bien trop petite.

## 14.5 · Les forêts aléatoires, et ExtraTrees ⏩

*Le §14.6 (ExtraTrees) est fondu ici, d'où le saut du §14.5 au §14.7.*

**Décorréler les arbres.** Pour réduire la corrélation $\rho$ entre les arbres d'un bagging, la **forêt aléatoire** (*random forest*, Breiman, 2001) ajoute un second tirage, à **chaque nœud** : au lieu de chercher le meilleur split parmi les $p$ features, l'arbre n'en examine qu'un petit nombre, tirées **sans remise**, et garde la meilleure ; au nœud suivant, il tire un nouveau sous-ensemble (on parle de *feature bagging*). Une feature très forte ne peut plus s'imposer à la racine de tous les arbres : quand elle n'est pas tirée, l'arbre en essaie une autre, et les arbres deviennent plus différents. Chaque arbre est un peu moins bon, mais leur moyenne est meilleure.

```text
grow(node):                           # the tree of chapter 13, one change
    if the node must be a leaf: stop
    features <- k of the p features drawn WITHOUT replacement   # a new draw at EVERY node
    best split among those k features only
    grow(left child), grow(right child)
```

Ton arbre du ch. 13 sait déjà le faire (`max_features` et `random_state`, 🔨 13.25, en prologue du notebook) : ta forêt (🔨 14.18) n'est qu'un bagging de `DecisionTreeClassifier(max_features=...)`.

**Combien de features par nœud ?** Dans scikit-learn, `max_features` vaut par défaut `"sqrt"` pour la classification, soit $\lfloor\sqrt{p}\rfloor$ features par nœud (3 pour $p = 9$), et 1.0, toutes les features, pour la régression (`RandomForestRegressor`, qui ne fait donc par défaut que du bagging). Un petit `max_features` décorrèle davantage mais affaiblit chaque arbre ; avec `max_features=None`, on retrouve le bagging d'arbres. Les autres réglages sont ceux des arbres (`max_depth`, `min_samples_leaf`), qu'on laisse souvent sans limite : la moyenne se charge de la variance. Une forêt se **parallélise** facilement : ses arbres sont indépendants, et `n_jobs=-1` les entraîne sur tous les cœurs (📦 14.15).

**ExtraTrees : un troisième tirage.** Les **arbres extrêmement aléatoires** (*extremely randomized trees*, Geurts, Ernst et Wehenkel, 2006) tirent aussi les **seuils** : pour chaque feature candidate d'un nœud, un seul seuil au hasard, uniformément entre la plus petite et la plus grande valeur de la feature dans le nœud ; l'arbre garde la meilleure des features candidates, chacune avec son seuil tiré (le `splitter="random"` de ton arbre). Par défaut, scikit-learn n'utilise **pas** de bootstrap pour ExtraTrees : le hasard vient des features et des seuils. Chaque arbre est moins bon, mais les arbres sont encore moins corrélés ; laquelle des deux familles prédit le mieux, et laquelle s'entraîne le plus vite, dépend des données : on compare en validation croisée (🔬 14.16).

| | bagging | forêt aléatoire | ExtraTrees |
|---|---|---|---|
| tirage des exemples | bootstrap | bootstrap | aucun (tout le jeu) par défaut |
| tirage des features | aucun | `max_features` à chaque nœud | `max_features` à chaque nœud |
| seuil de chaque feature | le meilleur | le meilleur | tiré au hasard |
| corrélation entre arbres | forte | moyenne | faible |

![Frontières de décision sur deux classes bruitées : un arbre seul sans limite, un bagging de 100 arbres, une forêt aléatoire de 100 arbres et des ExtraTrees de 100 arbres ; les ensembles lissent les îlots de l'arbre seul](figures/bagging_frontieres.png)

*À regarder : les rectangles qui isolent quelques points dans l'arbre seul (à gauche) disparaissent dans les trois ensembles ; avec ses seuils tirés, ExtraTrees n'a plus les longues lignes droites alignées sur les axes.*

> 🕰️ **Mise à jour (2026) — les forêts dans scikit-learn** — **En 2018 :** il fallait choisir soi-même la taille des bootstraps, le nombre d'arbres et la fraction de features, et `n_estimators` valait 10. · **Aujourd'hui :** `RandomForestClassifier` prend `n_estimators=100` (depuis 0.22), `max_features="sqrt"` (depuis 1.1), `bootstrap=True` et `oob_score` en option ; `ExtraTreesClassifier` a les mêmes défauts, sauf `bootstrap=False`. · **Faut-il quand même l'apprendre ?** Oui : une forêt est une baseline solide, presque sans réglage. · *Source :* [`RandomForestClassifier` (scikit-learn 1.3)](https://scikit-learn.org/1.3/modules/generated/sklearn.ensemble.RandomForestClassifier.html).

**L'importance des features.** Une forêt donne, comme un arbre (ch. 13), un `feature_importances_` : pour chaque feature, la baisse d'impureté pondérée qu'elle apporte dans tous les nœuds où elle sert, moyennée sur les arbres et normalisée pour faire 1 (l'importance **MDI**, *mean decrease in impurity*). C'est gratuit, mais trompeur de deux façons. Cette importance favorise les features à **forte cardinalité** (beaucoup de valeurs distinctes, comme un identifiant ou une mesure continue) : elles offrent tant de seuils qu'un arbre profond trouve toujours à s'en servir, même si elles ne disent rien de la cible. Et elle est calculée sur l'**entraînement** : elle mesure ce que l'arbre a appris par cœur autant que ce qui généralise. L'**importance par permutation** corrige ces deux défauts : on mélange au hasard les valeurs d'une feature dans le jeu de **validation**, et l'on mesure la baisse du score ; une feature inutile ne fait rien perdre, aux fluctuations près. Elle se calcule pour n'importe quel modèle (`sklearn.inspection.permutation_importance`). Attention aux features **corrélées** : en mélanger une seule laisse l'autre porter l'information, et les deux paraissent peu importantes. 📦 14.19 te fait comparer les deux importances sur California.

![Importances des features d'une forêt sur des données synthétiques où seules les trois premières features comptent ; les deux dernières colonnes, sans lien avec la cible, sont un bruit à 3 valeurs et un identifiant (une valeur par ligne) : importance MDI (à l'entraînement) et importance par permutation (sur un jeu de validation)](figures/importances.png)

*À regarder : l'identifiant, sans aucun lien avec la cible, pèse quatre fois plus que le bruit à 3 valeurs en importance MDI (a), et presque rien par permutation (b).*

> 🕰️ **Mise à jour (2026) — peut-on se fier à `feature_importances_` ?** — **En 2018 :** l'importance des features d'une forêt passait pour une explication. · **Aujourd'hui :** la documentation de scikit-learn prévient que l'importance par l'impureté trompe pour les features à forte cardinalité et renvoie à `permutation_importance` ; pour expliquer les prédictions une à une, on utilise les valeurs de Shapley (SHAP, bonus B6). · **Faut-il quand même l'apprendre ?** Oui, comme premier coup d'œil, à confirmer par permutation sur des données que le modèle n'a pas vues. · *Source :* [« Permutation Importance vs Random Forest Feature Importance (MDI) » (scikit-learn 1.6)](https://scikit-learn.org/1.6/auto_examples/inspection/plot_permutation_importance.html).

## 14.7 · Le boosting ⏩

**Apprenants faibles et forts.** Le **boosting** (Schapire, 1990 ; Freund et Schapire, 1997) suit une autre logique que le bagging : au lieu de membres indépendants et forts, il entraîne des membres **faibles**, **l'un après l'autre**, chacun corrigeant les erreurs des précédents. Un **apprenant faible** (*weak learner*) fait à peine mieux que le hasard (à deux classes équilibrées, 51 % d'accuracy suffit) ; un **apprenant fort** a raison la plupart du temps. À deux classes, un classifieur pire que le hasard devient meilleur que le hasard si l'on échange ses deux réponses. L'apprenant faible le plus utilisé est la **souche** (*decision stump*) : un arbre de profondeur 1, une seule question, deux feuilles. Additionner des classifieurs faibles bien pondérés trace des frontières riches : trois droites qui votent avec des poids bien choisis découpent déjà le plan en régions (✏️ 14.2, facultatif). Tout l'art est de choisir ces membres et leurs poids **automatiquement**.

![Dix tours d'AdaBoost avec des souches sur 40 points de deux classes en « ou exclusif », dont 3 labels inversés : à gauche, chaque point a une taille proportionnelle à son poids avant la souche du tour, tracée en tirets, avec son erreur pondérée ε et son poids α ; à droite, les régions prédites par l'ensemble des souches déjà entraînées, les points mal classés entourés et l'accuracy d'entraînement, qui passe de 0,65 à 0,875](figures/anim_adaboost.gif)

*Regarde les points mal classés grossir d'un tour à l'autre, puis la souche suivante se placer pour les attraper, et la frontière de droite se tordre en conséquence. — [version fixe](figures/anim_adaboost.png) · [pas à pas](figures/anim_adaboost_pas.png) · à ton rythme dans le notebook (cellule 🎞️)*

**AdaBoost en six lignes.** L'algorithme **AdaBoost** (*adaptive boosting*, Freund et Schapire, 1997) raconte ceci :
1. au départ, tous les exemples pèsent pareil ;
2. on entraîne une souche avec ces poids ;
3. on mesure son erreur **pondérée** : la part du poids total qu'elle classe mal ;
4. elle reçoit un poids de vote $\alpha$, d'autant plus grand qu'elle se trompe peu ;
5. on **grossit** les exemples qu'elle a mal classés, et l'on recommence au point 2 ;
6. pour prédire, chaque souche vote pour sa classe avec son poids $\alpha$.

> ✋ **Arrête-toi — combien pèsent les erreurs après un tour ?** — Vingt exemples de poids égaux ; une souche en classe mal 3 d'entre eux. On multiplie le poids de ces trois exemples par $(1 - \varepsilon)/\varepsilon$, où $\varepsilon$ est l'erreur pondérée, puis on normalise. Quelle part du poids total portent alors les trois exemples mal classés ?
> Écris ta réponse avant de lire la suite.
>
> <details><summary>Réponse</summary>
>
> La moitié. $\varepsilon = 3/20 = 0{,}15$ ; leur poids total passe de 0,15 à $0{,}15 \times 0{,}85/0{,}15 = 0{,}85$, autant que les 17 autres ($0{,}85$) : la souche suivante ne peut plus les ignorer.
>
> </details>

Le pseudo-code, avec $K$ classes (version **SAMME**, ci-dessous) :

```text
fit(X, y):                                         # K classes, SAMME
    w[i] <- 1/n for every training sample
    for m = 1..M:
        w <- w / sum(w)                            # normalise: the weights sum to 1
        h[m] <- fresh stump fitted with sample_weight = w
        err <- sum of w[i] over the samples that h[m] misclassifies
        if err == 0: keep h[m] with alpha 1 and stop          # perfect member
        if err >= 1 - 1/K: discard h[m] and stop              # no better than chance
        alpha[m] <- learning_rate * (ln((1 - err) / err) + ln(K - 1))
        w[i] <- w[i] * exp(alpha[m]) for every misclassified sample i
predict(x):
    the class k that maximises sum over m of alpha[m] * [h[m](x) == k]
```

Avec les poids des exemples $w_i$ et le learning rate $\eta$ (1 par défaut), les formules s'écrivent

$$\varepsilon_m = \frac{\sum_i w_i \cdot \mathbb{1}[h_m(\mathbf x_i) \ne y_i]}{\sum_i w_i}, \qquad \alpha_m = \eta\left(\ln\frac{1 - \varepsilon_m}{\varepsilon_m} + \ln(K - 1)\right), \qquad w_i \leftarrow w_i \cdot e^{\alpha_m \mathbb{1}[h_m(\mathbf x_i) \ne y_i]}.$$

À deux classes, $\ln(K - 1) = 0$, et $e^{\alpha} = (1 - \varepsilon)/\varepsilon$ : c'est la multiplication du ✋ (pour $\varepsilon = 0{,}15$, $\alpha = \ln(0{,}85/0{,}15) \approx 1{,}735$). Beaucoup de textes écrivent $\alpha_m = \frac12 \ln\frac{1 - \varepsilon_m}{\varepsilon_m}$, avec des labels $\pm 1$ : à deux classes, c'est le même algorithme, à un facteur 2 près sur les $\alpha_m$, qui ne change ni les votes ni les poids normalisés. Dans ton arbre, ces poids remplacent les comptes dans les impuretés (`sample_weight`, 🔨 13.25 et 🔁 14.R1). ✏️ 14.6 te fait dérouler plusieurs tours à la main.

**Plusieurs classes : SAMME.** Le terme $\ln(K - 1)$ vient de **SAMME** (Zhu, Zou, Rosset et Hastie, 2009), la version multi-classe d'AdaBoost. Avec $K$ classes, deviner au hasard se trompe avec la probabilité $1 - 1/K$, et un membre est utile dès que son erreur est plus petite : à cinq classes, un membre qui se trompe dans 65 % des cas reçoit encore $\alpha = \ln(0{,}35/0{,}65) + \ln 4 \approx 0{,}767 > 0$. C'est l'algorithme d'`AdaBoostClassifier` de scikit-learn, et de ta classe (🔨 14.24). Le boosting n'est donc pas réservé à la classification binaire ; le gradient boosting (§14.8) s'applique même à toute loss dérivable.

**Biais, variance et bruit.** Le boosting réduit surtout le **biais** : chaque membre ajoute ce qui manquait aux précédents, et un ensemble de souches trace des frontières très découpées (🎨 14.22). Contrairement à une forêt, il **peut surapprendre** si l'on ajoute trop de membres, surtout avec des labels bruités : AdaBoost donne alors un poids énorme aux exemples dont le label est faux, qu'il ne parvient jamais à classer (sur l'animation, les points que l'ensemble classe encore mal restent gros). On règle donc le nombre de membres et le learning rate par validation, et l'on garde des membres faibles.

> 🕰️ **Mise à jour (2026) — AdaBoost dans scikit-learn** — **En 2018 :** `AdaBoostClassifier` proposait deux variantes, SAMME et SAMME.R. · **Aujourd'hui :** il implémente SAMME, y compris à plusieurs classes, avec des souches par défaut, `n_estimators=50` et `learning_rate=1.0` ; le paramètre `algorithm` est déprécié depuis la version 1.6. · **Faut-il quand même l'apprendre ?** Oui, pour l'intuition (repondérer les erreurs, peser les membres) ; en pratique, on lui préfère le gradient boosting, plus souple et plus robuste au bruit. · *Source :* [`AdaBoostClassifier` (scikit-learn 1.6)](https://scikit-learn.org/1.6/modules/generated/sklearn.ensemble.AdaBoostClassifier.html).

## 14.8 · Le gradient boosting ⏩

**Corriger les résidus.** Le **gradient boosting** (Friedman, 2001) généralise l'idée de corriger les erreurs des membres précédents, et c'est lui qui domine aujourd'hui les données tabulaires. En régression, avec la MSE, l'idée est très simple : on part d'une prédiction **constante**, la moyenne des cibles ; à chaque étape, on entraîne un petit arbre de régression (le `DecisionTreeRegressor` du ch. 13) à prédire ce qui reste à expliquer, les **résidus**, et l'on ajoute ses prédictions, multipliées par le **learning rate** $\eta$.

![Un gradient boosting de régression sur une sinusoïde bruitée, de 0 à 30 arbres de profondeur 2, avec deux learning rates côte à côte, 0,1 à gauche et 1 à droite : en haut, les données et la prédiction F_m qui se construit ; en bas, les résidus y − F_m, qui s'aplatissent vers 0, et l'arbre suivant, en escalier, qui les ajuste ; avec η = 1, la prédiction colle au bruit dès une dizaine d'arbres](figures/anim_gradient_boosting.gif)

*Compare les deux colonnes : avec η = 0,1, la courbe orange s'approche sans trembler ; avec η = 1, elle rejoint les données en quelques arbres, puis épouse leur bruit, et ses résidus tombent presque à zéro. — [version fixe](figures/anim_gradient_boosting.png) · [pas à pas](figures/anim_gradient_boosting_pas.png) · à ton rythme dans le notebook (cellule 🎞️)*

> ✋ **Arrête-toi — une étape à la main** — Deux exemples, de cibles 3 et 4, sont prédits 2,2 tous les deux, et sont les deux seuls exemples d'une feuille du nouvel arbre (qui prédit la moyenne de leurs résidus). Avec $\eta = 0{,}3$, que deviennent leurs deux prédictions ?
> Écris ta réponse avant de lire la suite.
>
> <details><summary>Réponse</summary>
>
> 2,59 toutes les deux. Les résidus valent 0,8 et 1,8, la feuille prédit leur moyenne 1,3, et $2{,}2 + 0{,}3 \times 1{,}3 = 2{,}59$. Chaque étape ne corrige qu'une partie de l'erreur, et un arbre ne distingue pas les exemples d'une même feuille.
>
> </details>

$$F_0 = \bar y, \qquad r_i = y_i - F_{m-1}(\mathbf x_i), \qquad F_m = F_{m-1} + \eta \cdot h_m.$$

```text
fit(X, y):
    F <- mean(y) for every sample                    # init_
    for m = 1..M:
        r <- y - F                                   # residuals = negative gradient of (y - F)^2 / 2
        tree[m] <- fresh DecisionTreeRegressor(max_depth=d) fitted to (X, r)
        F <- F + learning_rate * tree[m].predict(X)
predict(x):
    mean(y) + learning_rate * (sum over m of tree[m].predict(x))
```

✏️ 14.7 te fait dérouler deux étapes à la main, et 🔨 14.25 coder ce boosting.

> 🧮 **Rappel maths — le gradient d'une loss par rapport aux prédictions** — Pourquoi « gradient » ? Regarde la loss d'un exemple comme une fonction de sa **prédiction** $F$, et non des paramètres d'un modèle. Pour la loss quadratique $\ell(y, F) = \frac12 (y - F)^2$, la dérivée vaut $\partial \ell / \partial F = -(y - F)$ : le résidu $y - F$ est exactement la **dérivée changée de signe**, la direction dans laquelle il faut déplacer $F$ pour faire baisser la loss (ch. 5). Ajouter $\eta \times$ (résidus), c'est faire un pas de descente de gradient, sauf que le pas doit être **prédit par un arbre**, pour s'appliquer aussi aux exemples que l'on n'a pas vus. Avec une autre loss, on ajuste l'arbre aux **pseudo-résidus** $-\partial \ell / \partial F$ ; en classification binaire, $F$ est un log-odds, $\hat p = \sigma(F)$, et la log-loss a pour dérivée $\hat p - y$ (🔁 14.R1). ∂ 14.4 te fait démontrer ces résultats.

**Le learning rate et le nombre d'arbres.** Avec $\eta = 1$, chaque arbre corrige tout ce qu'il peut, et le modèle colle vite à l'entraînement, bruit compris (la colonne de droite de l'animation). Un petit $\eta$ (0,05 ou 0,1) corrige un peu à la fois : il faut **plus d'arbres**, mais le modèle généralise d'ordinaire mieux (le **shrinkage**, *rétrécissement*). Les deux réglages vont donc ensemble : on fixe un petit learning rate, puis on choisit le nombre d'arbres par **early stopping** : on suit le score sur un jeu de validation après chaque arbre, et l'on s'arrête quand il ne s'améliore plus depuis un certain nombre d'étapes (l'early stopping du ch. 9, appliqué au nombre d'arbres). Contrairement à une forêt, un gradient boosting **surapprend** si on le laisse ajouter des arbres sans contrôle. Les autres réglages limitent chaque arbre (profondeur de 3 à 8, ou nombre de feuilles ; taille minimale des feuilles) ou ajoutent du hasard (une fraction des exemples par arbre, `subsample` < 1 : le **gradient boosting stochastique**). 📈 14.20 et 🔮 14.21 te font lire ces courbes, et une manipulation du notebook les parcourt learning rate par learning rate.

**Les bibliothèques.** Le `GradientBoostingRegressor` de scikit-learn suit exactement l'algorithme ci-dessus (avec `criterion="squared_error"`) et sert de référence aux tests de ta classe. Sur de vrais volumes, on utilise des implémentations bien plus rapides, qui rangent d'abord les valeurs de chaque feature dans un **histogramme** de quelques centaines d'intervalles (*bins* ; 255 par défaut) et ne testent que les seuils entre deux intervalles :
- **HistGradientBoostingRegressor** et **HistGradientBoostingClassifier** de scikit-learn : rapides au-delà de quelques dizaines de milliers d'exemples, ils acceptent les **valeurs manquantes** sans imputation et les features catégorielles, et activent l'early stopping par défaut au-delà de 10 000 exemples ;
- **XGBoost** (2016) : régularisation des feuilles, parallélisme, GPU ; **LightGBM** (2017) : arbres construits **feuille par feuille**, très rapides sur les gros volumes ; **CatBoost** (2018) : un traitement soigné des features **catégorielles** (absent de l'environnement du workbook).

Tous ont la même logique (un learning rate, un nombre d'arbres réglé par early stopping, des arbres limités) et des réglages par défaut différents : XGBoost prend `learning_rate=0.3` et `max_depth=6`, LightGBM et HistGradientBoosting limitent le **nombre de feuilles** (31) plutôt que la profondeur. 📦 14.26 te les fait comparer sur California, et 🏆 14.28 battre une RMSE de 0,45.

> 🕰️ **Mise à jour (2026) — le gradient boosting, référence des données tabulaires** — **En 2018 :** XGBoost venait de gagner les compétitions, LightGBM et CatBoost sortaient à peine, scikit-learn n'avait pas ses `HistGradientBoosting`. · **Aujourd'hui :** le gradient boosting d'arbres est la méthode de référence sur les données tabulaires ; Grinsztajn et coll. (NeurIPS 2022, 45 datasets) montrent que les arbres restent meilleurs que les réseaux de neurones vers 10 000 exemples ; des modèles de fondation tabulaires (TabPFN, *Nature*, 2025) les concurrencent sur les petits jeux. · **Faut-il quand même l'apprendre ?** Oui : c'est la baseline que tout modèle tabulaire doit battre (📄 14.10). · *Source :* [Grinsztajn et coll., arXiv:2207.08815](https://arxiv.org/abs/2207.08815).

> 🧮 **Rappel outil — fixer les graines d'un ensemble** — Un ensemble tire beaucoup de nombres au hasard : bootstraps, features, seuils, sous-échantillons. Pour qu'une expérience soit **reproductible**, on fixe `random_state`. Ta librairie crée **un** générateur `np.random.default_rng(random_state)` au début de `fit`, et en tire tout le reste, y compris un entier par membre : un ensemble entier se reproduit à partir d'une seule graine. Deux pièges : comparer deux modèles sur **une seule** graine peut faire prendre la chance pour un progrès (on répète sur plusieurs graines) ; et une graine ne suffit pas d'une machine à l'autre, car les versions des bibliothèques et parfois le nombre de cœurs changent aussi les résultats : un benchmark note ses versions (🛠️ 14.27).

## 14.9 · Le boosting en pratique ⏩

Au travail, on n'écrit pas son gradient boosting : on règle HistGradientBoosting, LightGBM ou XGBoost. Le moteur reste celui de l'animation du §14.8 (des arbres qui s'ajoutent, un résidu qui fond) ; autour, cinq gestes, que la partie E du notebook pratique sur **les livraisons**, des colis à l'heure ou en retard.

**L'early stopping intégré.** Avec `early_stopping=True` (ou `"auto"`, le défaut, qui l'active au-delà de 10 000 exemples), HistGradientBoosting met de côté une part de son entraînement (`validation_fraction`, 10 % par défaut), suit son score sur cette validation interne après chaque arbre, et s'arrête quand `n_iter_no_change` arbres de suite (10 par défaut) ne l'ont pas amélioré. Ses attributs en gardent la trace : `n_iter_` (les arbres construits), `train_score_` et `validation_score_`, dont l'entrée 0 est le modèle constant d'avant le premier arbre. Avec `scoring="loss"`, le score est l'**opposé** de la loss, et la loss `squared_error` vaut la moitié de la MSE : on remonte à une RMSE par $\sqrt{-2 \times \text{score}}$.

> ✋ **Arrête-toi — combien d'arbres garde-t-on ?** — Un HistGradientBoosting réglé avec `n_iter_no_change=15` atteint son meilleur score de validation après 120 arbres, puis ne fait plus mieux. Combien d'arbres construit-il, et combien son `predict` en utilise-t-il ? Même question pour LightGBM avec `early_stopping(15)`.
> Écris ta réponse avant de lire la suite.
>
> <details><summary>Réponse</summary>
>
> Les deux en construisent 135 (le meilleur, puis 15 sans progrès). HistGradientBoosting garde et utilise les 135 ; LightGBM retient `best_iteration_` = 120 et son `predict` s'arrête là. Les 15 derniers arbres ont peu d'effet, mais ils existent.
>
> </details>

**Les features catégorielles.** Une colonne comme la ville d'une livraison (100 valeurs) entre de trois façons. En **one-hot** (ch. 12), une colonne 0/1 par ville : un split isole une ville du reste, et cent colonnes ralentissent l'entraînement. En **codes entiers**, chaque ville devient un numéro : un seuil « code ≤ 37 » regroupe des villes qui n'ont rien en commun, puisque l'ordre des numéros est arbitraire. En **natif**, l'arbre trie à chaque nœud les villes selon la moyenne de leur gradient (au premier arbre, leur taux de retard), puis coupe cette liste triée comme une feature numérique : il trouve en un split le meilleur partage des villes en deux groupes. Laquelle des trois gagne dépend de la taille des arbres et du nombre de valeurs rares : 🔮 14.30 te le fait mesurer.

> ✋ **Arrête-toi — un seuil ou une liste triée ?** — Quatre entrepôts, codés 0, 1, 2 et 3, ont des taux de retard de 10 %, 40 %, 12 % et 45 %. Combien de seuils « code ≤ s » faut-il au minimum pour séparer les entrepôts lents (1 et 3) des rapides (0 et 2) ? Et combien de splits natifs ?
> Écris ta réponse avant de lire la suite.
>
> <details><summary>Réponse</summary>
>
> Trois seuils (≤ 0, ≤ 1, ≤ 2), car lents et rapides alternent dans l'ordre des codes. Un seul split natif : triés par taux, les entrepôts se rangent 0, 2, 1, 3, et l'on coupe entre 2 et 1.
>
> </details>

> 🕰️ **Mise à jour (2026) — les catégorielles du gradient boosting** — **En 2018 :** on encodait soi-même ses catégorielles (one-hot) avant scikit-learn ou XGBoost ; seuls LightGBM et CatBoost les prenaient telles quelles. · **Aujourd'hui :** HistGradientBoosting les gère nativement depuis scikit-learn 0.24, et `categorical_features="from_dtype"` est son défaut depuis la version 1.6 : une colonne pandas de type `category` est traitée comme catégorielle (255 valeurs au plus) ; XGBoost aussi (`enable_categorical`, activé par défaut depuis sa version 3.3). · **Faut-il quand même apprendre le one-hot ?** Oui : les modèles linéaires et les réseaux de neurones en ont besoin. · *Source :* [`HistGradientBoostingClassifier` (scikit-learn)](https://scikit-learn.org/stable/modules/generated/sklearn.ensemble.HistGradientBoostingClassifier.html).

**Les importances d'un boosting.** LightGBM et XGBoost en donnent deux sans calcul : le **nombre de splits** de chaque feature (le `feature_importances_` par défaut de LightGBM) et le **gain** total de ses splits (`importance_type="gain"`). Comme l'importance MDI (§14.5), elles se mesurent sur l'entraînement : une colonne aux valeurs toutes distinctes offre un seuil partout, et un arbre finit par s'en servir, même si elle n'est que du bruit. Et une catégorielle encodée en one-hot éparpille son importance sur ses colonnes : il faut les additionner. L'importance par permutation sur la validation mesure ce que le modèle perd sur des données qu'il n'a pas vues ; elle partage toujours l'importance de deux features corrélées (📦 14.31).

**Expliquer une prédiction : les valeurs SHAP.** Une importance dit ce que le modèle utilise en général ; un client veut savoir pourquoi **son** colis est prédit en retard. Les **valeurs SHAP** (Lundberg et Lee, 2017) donnent, pour une prédiction, une contribution $\phi_j$ par feature, qui s'additionnent exactement : log-odds $= \text{base} + \sum_j \phi_j$, où « base » est la moyenne des log-odds du modèle. Pour des arbres, elles se calculent exactement et vite (`shap.TreeExplainer`, ou `pred_contrib=True` dans LightGBM) ; la moyenne des $|\phi_j|$ sur beaucoup de prédictions donne une importance globale. La **dépendance partielle** d'une feature fixe sa valeur pour tous les exemples et moyenne les prédictions (piège : une feature liée à une autre crée des exemples impossibles). La théorie est au bonus B6 ; 📦 14.32 calcule les deux.

**Régler sous un budget.** Les réglages par défaut d'abord, comme référence ; puis un learning rate de 0,05 à 0,1 avec l'early stopping, la taille des arbres (`max_depth` de 2 à 6, ou `max_leaf_nodes` de 15 à 63), le minimum d'exemples par feuille et la régularisation L2, choisis sur une validation tirée de l'entraînement seul. Chaque essai coûte un entraînement : mesure-le (`time.process_time()`, le temps de CPU de tous les fils du processus) et fixe ton budget avant de chercher. 🏆 14.33 demande de battre une forêt en moins de 60 s de CPU.

## Bilan : bagging ou boosting ?

| | bagging, forêt aléatoire, ExtraTrees | AdaBoost, gradient boosting |
|---|---|---|
| membres | entraînés **indépendamment** (en parallèle) | entraînés **l'un après l'autre**, chacun selon les erreurs des précédents |
| modèle de base | fort et instable : arbres profonds | faible : souches, arbres de profondeur 3 à 8 |
| ce qui baisse | surtout la **variance** | surtout le **biais** (et la variance avec un petit learning rate) |
| combinaison | moyenne ou vote, membres égaux | somme pondérée ($\alpha_m$, ou $\eta$ pour chaque arbre) |
| plus de membres | ne surapprend pas, coûte du temps | finit par surapprendre : early stopping |
| réglages sensibles | peu : `max_features`, nombre d'arbres | learning rate, nombre d'arbres, profondeur |
| bruit des labels | robuste | AdaBoost sensible ; gradient boosting plus robuste avec une loss adaptée |
| validation gratuite | score out-of-bag | non (sauf sous-échantillonnage) : un jeu de validation |

Quelques règles de départ, celles de la carte du chapitre : une **forêt aléatoire** quand on veut un bon modèle vite, sans réglage ; un **gradient boosting** (HistGradientBoosting, XGBoost, LightGBM) quand on vise le meilleur score sur des données tabulaires et qu'on a le temps de régler le learning rate, le nombre d'arbres et la profondeur par validation. Dans les deux cas, on compare à une baseline simple (ch. 13) sur les mêmes folds. L'arbre « quel modèle supervisé ? » est dans [`annexes/quel_modele_quand.md`](../../annexes/quel_modele_quand.md#supervise).

## Les pièges classiques ⚠️ (récapitulatif)

| Piège | Exemple | Ce qu'il faut faire |
|---|---|---|
| faire voter des copies du même modèle | dix arbres identiques, entraînés sur les mêmes données sans aléa : aucun gain | diversifier : bootstraps, features tirées, seuils tirés, modèles différents |
| croire qu'un ensemble corrige un biais des données | « 50 modèles votent, donc la décision est équitable » | auditer les données et les erreurs par groupe ; un biais commun survit au vote |
| confondre un tirage sans remise de $n$ exemples avec un bootstrap | `bootstrap=False` et `max_samples=1.0` : chaque arbre voit tout le jeu | avec remise, $n$ tirages parmi $n$ (`bootstrap=True`) |
| peu d'arbres dans une forêt | `n_estimators=3` « parce qu'il y a trois classes » | 100 à 500 arbres ; vérifier sur le score out-of-bag que le gain s'arrête |
| craindre qu'une forêt surapprenne avec plus d'arbres | réduire `n_estimators` pour « éviter l'overfitting » | limiter plutôt la profondeur ou `min_samples_leaf` si besoin |
| laisser un gradient boosting ajouter des arbres sans contrôle | 5 000 arbres avec `learning_rate=0.3` : l'erreur de validation remonte | petit learning rate et early stopping sur un jeu de validation |
| régler l'early stopping sur le jeu de test | « j'arrête quand l'erreur de test remonte » | un jeu de validation séparé ; le test ne sert qu'à la fin |
| se fier aux `feature_importances_` | un identifiant parmi les features les plus importantes | importance par permutation sur la validation |
| lire une importance basse comme « inutile » avec des features corrélées | deux mesures presque identiques, chacune peu importante par permutation | permuter les features corrélées ensemble, ou en retirer une et réévaluer |
| oublier que le vote de scikit-learn est souple | « la forêt prédit la classe la plus votée par les arbres » | `predict` prend l'argmax des probabilités moyennes |
| entraîner le méta-modèle d'un stacking sur des prédictions d'entraînement | le méta-modèle fait confiance au membre qui a tout appris par cœur | prédictions hors échantillon par validation croisée (`StackingClassifier`) |
| lire `validation_score_` comme une RMSE | `np.sqrt(-score)` avec `loss="squared_error"` | la loss vaut la moitié de la MSE : $\sqrt{-2 \times \text{score}}$ |
| se fier au nombre de splits de LightGBM | un numéro de commande parmi les features les plus coupées | permutation sur la validation ; additionner les colonnes d'une catégorielle en one-hot |
| AdaBoost sur des labels très bruités | les poids des exemples aux labels faux explosent | nettoyer les labels, baisser le learning rate, ou passer au gradient boosting |
| conclure sur une seule graine | « ExtraTrees bat la forêt de 0,4 point » sur un seul `random_state` | répéter sur plusieurs graines et regarder l'écart-type |

## Liens avec les autres chapitres 🔗

- **0B, ch. 2, 3** : exponentielle et logarithme ($\alpha_m$, la limite de $(1 - 1/n)^n$) ; bootstrap, loi de Bernoulli, variance ; événements indépendants.
- **Ch. 5, 9** : la descente de gradient, que le gradient boosting fait dans l'espace des prédictions ; biais et variance, ce que réduisent le boosting et le bagging ; l'early stopping.
- **Ch. 7, 8, 11** : l'un-contre-tous (🔁 14.R3) ; la validation croisée et `clone`, qui crée chaque membre de tes ensembles ; les biais d'échantillon qu'un ensemble ne corrige pas (🔁 14.R2).
- **Ch. 13** : tes arbres, avec `sample_weight` (AdaBoost), `max_features` et `random_state` (forêts), `splitter="random"` (ExtraTrees) et `DecisionTreeRegressor` (gradient boosting), finis en prologue du notebook.
- **Ch. 15, ch. 20, bonus B6** : les ensembles dans les pipelines et les recherches d'hyperparamètres ; l'early stopping d'un réseau ; l'explicabilité post hoc (permutation, SHAP).

## Guide de lecture et de travail

**Lecture.** Toutes les sections numérotées sont marquées ⏩ (les 14.8 et 14.9 comprises) : le **parcours rapide** lit la fiche entière, sans les encadrés « 📚 Pour aller plus loin ». Refais chaque mini-exemple sur papier, réponds à chaque ✋ avant de déplier sa réponse, et regarde les deux animations jusqu'à leur dernière image.

**Parcours rapide.** Les quiz et les trois rappels, les exercices 14.1, 14.5 et 14.7, l'oral 🗣️ 14.8 et le cas ⚖️ 14.9, puis dans le notebook 14.11, 14.13, 14.15, 14.20, 14.26, 14.29 et 14.30, et l'entretien. Les autres parcours : `docs/PARCOURS.md`.

## Pour aller plus loin

- L. Breiman, [« Bagging predictors »](https://doi.org/10.1007/BF00058655), 1996, et [« Random forests »](https://doi.org/10.1023/A:1010933404324), 2001 : les deux articles fondateurs, très lisibles ; P. Geurts, D. Ernst et L. Wehenkel, [« Extremely randomized trees »](https://doi.org/10.1007/s10994-006-6226-1), 2006.
- Y. Freund et R. E. Schapire, [« A decision-theoretic generalization of on-line learning and an application to boosting »](https://doi.org/10.1006/jcss.1997.1504), 1997 (AdaBoost) ; J. Zhu, H. Zou, S. Rosset et T. Hastie, [« Multi-class AdaBoost »](https://doi.org/10.4310/SII.2009.v2.n3.a8), 2009 (SAMME) ; J. H. Friedman, [« Greedy function approximation: a gradient boosting machine »](https://doi.org/10.1214/aos/1013203451), 2001.
- T. Chen et C. Guestrin, [« XGBoost: a scalable tree boosting system »](https://doi.org/10.1145/2939672.2939785), KDD 2016 ; G. Ke et coll., [« LightGBM »](https://proceedings.neurips.cc/paper/2017/hash/6449f44a102fde848669bdd9eb6b76fa-Abstract.html), NeurIPS 2017.
- S. M. Lundberg et S.-I. Lee, [« A unified approach to interpreting model predictions »](https://arxiv.org/abs/1705.07874), NeurIPS 2017 (les valeurs SHAP) ; scikit-learn, [« Categorical Feature Support in Gradient Boosting »](https://scikit-learn.org/1.6/auto_examples/ensemble/plot_gradient_boosting_categorical.html).
- T. Hastie, R. Tibshirani et J. Friedman, [*The Elements of Statistical Learning*](https://hastie.su.domains/ElemStatLearn/), 2ᵉ éd., 2009 (en ligne, gratuit), chapitres 10, 15 et 16 ; scikit-learn, guide utilisateur [« Ensembles »](https://scikit-learn.org/1.6/modules/ensemble.html).

<details>
<summary>📚 Pour aller plus loin — les détails des encadrés 🕰️ et leurs sources (≈ 4 min)</summary>

**Voter avec des probabilités, empiler des modèles.** Le guide utilisateur de scikit-learn (« 1.11. Ensembles », version 1.6) précise que ses forêts moyennent les probabilités des arbres, un écart à l'article de Breiman, qui faisait voter chaque arbre pour une classe. `VotingClassifier` propose les deux votes, et `StackingClassifier` (depuis 0.22) apprend la combinaison par un méta-modèle entraîné sur des prédictions de validation croisée. Le vote dur reste la règle quand les membres ne donnent pas de probabilités, et c'est celle des démonstrations théoriques (le théorème du jury).

**Les forêts.** `max_features="sqrt"` est le défaut depuis 1.1 ; l'ancien `"auto"` a disparu en 1.3. Le guide résume le nombre d'arbres ainsi : plus il y en a, mieux c'est, mais plus c'est long, et les résultats cessent de s'améliorer nettement au-delà d'un nombre critique.

**`feature_importances_`.** L'exemple « Permutation Importance vs Random Forest Feature Importance (MDI) » ajoute au Titanic deux colonnes aléatoires, une numérique à valeurs toutes distinctes et une catégorielle à trois valeurs : l'importance MDI place la colonne numérique aléatoire parmi les plus importantes, la permutation sur le test donne aux deux une importance proche de 0.

**AdaBoost.** `algorithm`, qui permettait de choisir SAMME.R, doit disparaître en 1.8 ; l'apprentissage s'arrête plus tôt en cas d'ajustement parfait.

**Le gradient boosting et le tabulaire.** Grinsztajn, Oyallon et Varoquaux (« Why do tree-based models still outperform deep learning on typical tabular data? », NeurIPS 2022) expliquent l'avantage des arbres par leurs biais inductifs : ils résistent aux features inutiles, respectent l'orientation des données (une question par feature) et apprennent facilement des fonctions irrégulières. TabPFN (Hollmann et coll., « Accurate predictions on small data with a tabular foundation model », *Nature* 637, 2025) est un transformer pré-entraîné sur des datasets synthétiques, qui prédit sans nouvel entraînement sur des datasets d'au plus 10 000 exemples, et, en classification, bat en 2,8 s un ensemble des meilleures méthodes réglées pendant 4 h.

*Sources :* [scikit-learn, « 1.11. Ensembles » (1.6)](https://scikit-learn.org/1.6/modules/ensemble.html) ; [`HistGradientBoostingRegressor` (1.6)](https://scikit-learn.org/1.6/modules/generated/sklearn.ensemble.HistGradientBoostingRegressor.html) ; [Hollmann et coll., *Nature*, 2025](https://www.nature.com/articles/s41586-024-08328-6).

</details>

<details>
<summary>📚 Pour aller plus loin — le coût d'un nœud, Friedman et les variantes du gradient boosting (≈ 2 min)</summary>

**Le coût d'un nœud.** Un bagging trie et teste tous les seuils de $p$ features ; une forêt, ceux de `max_features` features ; ExtraTrees, un seul seuil tiré par feature candidate, sans tri. Mais des seuils tirés coupent moins bien, et les arbres d'ExtraTrees sont souvent plus grands : selon les données (et l'arbre qu'on utilise), ExtraTrees s'entraîne plus vite qu'une forêt, ou à peu près aussi vite.

**Le critère de Friedman.** Le défaut de `GradientBoostingRegressor` est `criterion="friedman_mse"`, une formule du gain d'un split équivalente à la baisse de la somme des carrés ; les tests de ta classe fixent `"squared_error"` pour ne dépendre d'aucun écart d'arrondi.

**Le gradient boosting stochastique** (Friedman, 2002) tire sans remise une fraction des exemples à chaque arbre (`subsample`) ; XGBoost tire aussi des colonnes (`colsample_bytree`). Les deux ajoutent du hasard et réduisent la variance, comme dans une forêt.

</details>

<details>
<summary>📖 Si tu lis Glassner — chapitre 14 (vol. 1, p. 539-562)</summary>

**Correspondance.** Les sections 14.1 à 14.5 et 14.7 de la fiche portent les numéros du livre ; le §14.6 (ExtraTrees) est fondu dans le §14.5 ; les §14.8 (le gradient boosting) et §14.9 (le boosting en pratique) n'existent que dans la fiche, comme les maths des encadrés 🧮 (loi binomiale, limite de $(1 - 1/n)^n$, variance d'une moyenne corrélée, gradient par rapport aux prédictions), AdaBoost en détail et l'importance des features. Le chapitre (24 pages, une quinzaine de figures, sans formule) raconte : la redondance triple d'Apollo (§14.1, p. 541) ; les assemblées humaines, les biais des données, les modèles du climat et la prévision d'ensemble (§14.2, p. 542-543) ; la pluralité et le vote pondéré, avec des poids négatifs (§14.3, p. 543-544 ; ✏️ 14.1) ; trois bootstraps de 4 exemples parmi 8 (§14.4, p. 544-546, figures 14.1 et 14.2 ; ∂ 14.3) ; 3 features tirées parmi 5 à chaque nœud (§14.5, p. 547-548, figure 14.3) ; ExtraTrees (§14.6, p. 549) ; des classifieurs à peine meilleurs que le hasard, puis trois droites A, B, C qui votent avec des poids fixés à la main, et un second exemple à quatre droites (§14.7, p. 549-560, figures 14.4 à 14.15 ; ✏️ 14.2).

**Le livre, corrigé.** Les encadrés de la fiche d'origine, résumés ; le texte complet est dans `annexes/errata_livre.md#ch14`.

> ⚠️ **Le livre, corrigé — l'exemple d'Apollo** — p. 541 : l'ordinateur de guidage d'Apollo était unique, non redondant, et le module lunaire avait un ordinateur de secours ; la redondance triple avec vote équipait l'ordinateur de la fusée Saturn V (section 14.1).

> ⚠️ **Le livre, corrigé — des membres « indépendants » ne suffisent pas** — p. 541 : il manque la condition « mieux que le hasard » (⚠️ de la section 14.2).

> ⚠️ **Le livre, corrigé — la taille des bootstraps et le nombre d'arbres** — p. 545-546 : un bootstrap a d'ordinaire $n$ tirages parmi $n$ (la figure 14.1 n'est qu'une illustration) ; la règle « autant de classifieurs que de classes » (Bonab et Can, 2016) vient d'ensembles en ligne de membres indépendants (⚠️ de la section 14.4).

> ⚠️ **Le livre, corrigé — ce que fait vraiment un algorithme de boosting** — p. 560 : les droites et leurs poids sont fixés à la main ; un algorithme de boosting les choisit l'un après l'autre sur des données repondérées, et dans AdaBoost chaque membre donne un poids positif à la classe qu'il prédit, au lieu de « son poids ou rien » (✏️ 14.2 passe d'une convention à l'autre).

> ⚠️ **Le livre, corrigé — le boosting n'est pas réservé au binaire** — p. 560 : AdaBoost.M1 et M2 (1997), puis SAMME (2009), sont multi-classes, et le gradient boosting accepte toute loss dérivable (section 14.7).

**Coquilles et renvois.** Voir `annexes/errata_livre.md#ch14`.

</details>
