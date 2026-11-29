# B6 · Explicabilité, équité et éthique — fiche de cours

> **Ce que tu sauras faire.** Dire **pourquoi** un modèle a pris une décision et **vérifier** que l'explication dit vraiment quelque chose du modèle : permutation, dépendance partielle, valeurs de Shapley (exactes, puis avec shap), gradients intégrés, Grad-CAM et leur test de santé. Puis mesurer l'**équité** d'un classifieur groupe par groupe, comprendre pourquoi des critères raisonnables sont incompatibles, chiffrer le prix d'une correction et documenter le tout dans une fiche modèle, dans le cadre du RGPD et de l'AI Act.

| | |
|---|---|
| **Livre** | aucun chapitre : cette fiche est le cours (le livre évoque la difficulté d'expliquer un réseau au ch. 20, sans outil) |
| **Sections** | 206.1 à 206.11 (numérotation interne du workbook : 206 = bonus B6) |
| **Temps total estimé** | ≈ 18,8 h : la fiche ≈ 1 h 30 (ses ✋, ses mini-exemples et ses animations compris), exercices ≈ 16,7 h, 18 flashcards ≈ 0,6 h ; parcours rapide ≈ 10,3 h |
| **Prérequis** | 0B (gradient) · ch. 2 (`bootstrap_ci`) · ch. 3 (matrice de confusion, TPR, FPR, ta `metrics.py`) · ch. 4 et 5 (Bayes, dérivées) · ch. 14 et 15 (boosting, permutation, `Pipeline`) · ch. 21 (cartes d'activation, FGSM) · ch. 23 et 29 (fiche modèle) · ch. 28 A (hooks) · B1 (ResNet fine-tuné) · MP3 (*Adult*) |
| **Fichiers du chapitre** | `02_exercices.md` (quiz, rappels, papier, réflexion, entretien) · `03_notebook.ipynb` · `04_indices.md` · `05_solutions.md` et `05_solutions.ipynb` · `06_mes_reponses.md` · `flashcards.csv` |
| **mylearn** | `explain.py` : `shapley_values` (B6.14), `integrated_gradients` et `grad_cam` (B6.18), `group_rates`, `demographic_parity_difference` et `equalized_odds_difference` (B6.23), en NumPy ; les hooks restent côté PyTorch |

**Dans l'ordre 2026** : ce chapitre vient après B8 et la partie A du ch. 28 (les hooks, 28.11 à 28.13, dont Grad-CAM a besoin) ; il prépare le reste de l'atelier du ch. 28, la synthèse CP6 et, dans le projet final, l'explicabilité et l'équité (PF.9) et la fiche modèle (PF.12).

## Feuille de route

**Objectif en une phrase :** expliquer un modèle, vérifier l'explication, auditer son équité et écrire ce qu'on a trouvé. **Temps :** ≈ 18,8 h, soit 7 séances de 2 h 30 à 3 h ; parcours rapide ≈ 10,3 h.

1. ☐ **Lis** 206.1 à 206.4 (réponds à chaque ✋ avant de déplier ; regarde l'animation des six ordres) → quiz Q1 à Q6, rappel R2 → ✏️ B6.1, ∂ B6.2, 🧮 B6.7, 📄 B6.11 → **notebook** partie A (B6.12 à B6.17).
2. ☐ **Lis** 206.5 à 206.7 → quiz Q7 à Q9, rappel R1 → ✏️ B6.3 et B6.4 → **notebook** partie B (B6.18 à B6.22).
3. ☐ **Lis** 206.8 à 206.10 → quiz Q10 et Q11, rappel R3 → ✏️ B6.5, ∂ B6.6, ⚖️ B6.10 → **notebook** partie C jusqu'à B6.27 et la manipulation « un seuil par sexe ».
4. ☐ **Lis** 206.11 → quiz Q12, 🗣️ B6.8, ⚖️ B6.9 → **notebook** B6.28 et B6.29, puis la **partie 0** en fin de notebook : reporte tes réponses courtes.
5. ☐ **Entretien** B6.E1 à B6.E5 à voix haute, une minute chacune.
6. ☐ **Flashcards** : 10 minutes par jour jusqu'à la synthèse CP6.

Si tu bloques : 15 minutes, puis `04_indices.md`, un niveau à la fois. Les encadrés repliés se sautent sans dommage.

<details>
<summary>Quel exercice pour quelle section, et ce que lit chaque parcours</summary>

| Section | Quiz 🧠 et rappels 🔁 | Papier ✏️ ∂ 🧮 et réflexion | Notebook | Entretien 💼 |
|---|---|---|---|---|
| 206.1 Pourquoi expliquer | Q1, Q2 | | | |
| 206.2 Explications globales | Q2, Q3, R2 | | B6.12, B6.13 | E1 |
| 206.3 Valeurs de Shapley | Q4, Q5 | B6.1, B6.2, B6.7, B6.8, B6.11 | B6.14, B6.17 | E2 |
| 206.4 SHAP en pratique | Q5, Q6 | B6.2, B6.7, B6.11 | B6.15, B6.16, B6.17 | E1, E2 |
| 206.5 Attributions pour les réseaux | Q7, R1 | B6.3 | B6.18, B6.19 | |
| 206.6 Grad-CAM | Q8, Q9, R1 | B6.4 | B6.18, B6.20, B6.21, B6.22 | E4 |
| 206.7 Limites des explications | Q6, Q9 | | B6.16, B6.22 | E2, E4 |
| 206.8 Biais | Q10 | B6.9, B6.10 | B6.24, B6.26 | E3, E5 |
| 206.9 Équité | Q11, R3 | B6.5, B6.6, B6.10 | B6.23, B6.24, B6.25 | E3 |
| 206.10 Atténuer | | | B6.26, B6.27, B6.29 | E5 |
| 206.11 Éthique et régulation | Q12 | B6.8, B6.9 | B6.28 | |

Tous les parcours lisent la fiche en entier : ses onze sections sont marquées ⏩. **Parcours rapide** : les quiz Q1 à Q5 et Q8 à Q12, les trois rappels, ✏️ B6.1 et B6.5, 🗣️ B6.8, ⚖️ B6.9 et B6.10 ; dans le notebook B6.12, B6.14, B6.15, B6.18, B6.20, B6.23, B6.24 et B6.26 à B6.28 ; les cinq entretiens ; les corrigés de ∂ B6.2, ✏️ B6.3 et ✏️ B6.4 à lire. **Parcours maths** : le quiz Q4, les ✏️ B6.1 et B6.3 à B6.5, ∂ B6.2 et B6.6, 🧮 B6.7, 📄 B6.11, puis dans le notebook B6.14 et B6.18 (ta librairie). **Parcours code** : tout le notebook (B6.12 à B6.29), et les corrigés de ✏️ B6.1, ∂ B6.2, ✏️ B6.3 à B6.5 à lire. Les quiz Q6 et Q7 ne sont dans aucun parcours réduit. La liste exacte est dans `docs/PARCOURS.md`.

**Le notebook** utilise California, Penguins, CIFAR-10 et *Adult* (déjà téléchargés aux chapitres précédents, ou les copies du dépôt) et ton ResNet fine-tuné du B1 s'il existe, sinon un petit CNN entraîné en une minute environ. Aucun exercice n'est marqué 🚀. Les codes de la fiche ont été exécutés le 3 novembre 2026 avec les versions du workbook (Python 3.13, NumPy 2.1, scikit-learn 1.6.1, shap 0.54.1, PyTorch 2.11), sur deux cœurs de CPU, avec **d'autres nombres** que les exercices et des données synthétiques : les résultats sur les fils rouges, c'est toi qui les mesures.

</details>

## Objectifs d'apprentissage

À la fin de ce chapitre, tu sais :
1. **Choisir** une méthode d'explication selon la question posée : globale ou locale, modèle tabulaire ou réseau, interprétable par construction ou expliqué après coup.
2. **Calculer** des valeurs de Shapley exactes en énumérant les coalitions, les **relier** à SHAP et **interpréter** les graphiques waterfall, beeswarm et de dépendance.
3. **Produire** et **critiquer** des cartes d'attribution (gradients intégrés, Grad-CAM) et leur appliquer un **test de santé**.
4. **Mesurer** l'équité d'un classifieur groupe par groupe, avec des intervalles de confiance, et **expliquer** pourquoi tous les critères ne peuvent pas être satisfaits à la fois.
5. **Tester** des stratégies d'atténuation des biais et **chiffrer** leur coût.
6. **Rédiger** une fiche modèle qui documente explicabilité, équité, limites et usage prévu, et **situer** un projet face au RGPD et à l'AI Act.

> 🎯 **Où tu vas t'en servir**
> - **Mini-projet :** le projet final demande des attributions adaptées à ton modèle et un audit par sous-groupe (PF.9), puis une fiche modèle (PF.12) : ta fiche de 🛠️ B6.28 en est le modèle, et ta `group_rates` (🔨 B6.23) l'outil de l'audit.
> - **Entretien :** « comment expliques-tu un gradient boosting à une équipe métier ? » (💼 B6.E1), « qu'est-ce qu'une valeur SHAP, et ses limites ? » (B6.E2), « retirer la variable sensible suffit-il ? » (B6.E5).
> - **Métier :** la question d'un comité des risques, d'un juriste ou d'un client refusé ; et le premier outil de débogage d'un modèle qui a raison pour de mauvaises raisons.
> - **Ce que tu sauras montrer :** un Shapley exact écrit à la main qui redonne TreeSHAP à $10^{-7}$ près, et un audit d'équité avec intervalles, trois corrections chiffrées et la fiche modèle qui les documente.
> - **Si tu n'as que 20 minutes ce soir :** ✏️ B6.5, 🧠 B6.Q4 et B6.Q11, les dix premières flashcards.

## L'essentiel en 10 lignes

1. On explique un modèle pour le **déboguer**, lui **faire confiance** à bon escient et **se conformer** à la loi ; un modèle simple s'explique par sa structure, un modèle complexe par une **explication post hoc**, globale ou locale.
2. L'**importance par permutation** mesure ce que coûte le mélange d'une feature ; la **dépendance partielle** trace la prédiction moyenne quand on impose une valeur à une feature, et les **courbes ICE** montrent ce que cette moyenne cache.
3. La **valeur de Shapley** d'une feature est son apport moyen sur tous les **ordres d'arrivée** des features ; c'est la seule répartition qui vérifie efficacité, symétrie, joueur nul et additivité.
4. Une coalition vaut la prédiction moyenne quand ses features prennent les valeurs de l'exemple et les autres celles d'un **fond** : changer de fond change les valeurs. Le calcul exact coûte $2^M$ coalitions.
5. **SHAP** approche ces valeurs (KernelSHAP pour tout modèle, TreeSHAP exact et rapide pour les arbres) ; avec des features corrélées, il suit ce que fait le **modèle**, pas le monde.
6. Les **gradients intégrés** somment le gradient le long d'un chemin depuis une **ligne de référence** ; leur total vaut exactement l'écart de prédiction (**complétude**), même quand le réseau sature.
7. **Grad-CAM** pondère les cartes d'activation de la dernière couche convolutive par la moyenne des gradients du score d'une classe, garde le positif et agrandit la carte.
8. Une explication peut avoir l'air juste et être fausse : le **test de santé** randomise les poids et vérifie que la carte change ; et une explication décrit le modèle, jamais les causes.
9. Les biais viennent des données, des labels, des mesures, des **variables de substitution** et des **boucles de rétroaction** ; l'équité se mesure par groupe, avec des intervalles, et quand les **taux de base** diffèrent, calibration et égalité des erreurs sont **incompatibles**.
10. On atténue avant, pendant ou après l'entraînement, toujours à un prix ; on documente dans une **fiche modèle**, sous **supervision humaine**, dans le cadre du RGPD (art. 22) et de l'AI Act (le scoring de crédit est **à haut risque**).

![Carte du chapitre en trois colonnes, une par question (pourquoi cette prédiction, où le réseau regarde, les groupes traités pareil), chacune avec ses outils puis sa vérification](figures/carte.png)

*À regarder : chaque colonne finit par une case blanche, la **vérification** ; c'est ce qui sépare une explication d'une belle image.*

<details>
<summary>📐 Conventions de la fiche (notations, et ce qui s'écarte du §6)</summary>

Un modèle est une fonction $f$ qui rend un nombre (une prédiction, une probabilité ou un logit). $\mathbf{x}$ est l'exemple à expliquer, $\mathbf{b}$ une ligne du **fond**. Dans les formules, les features sont numérotées **de 1 à $M$** ; dans le code, ce sont les colonnes **0 à $M - 1$** (la feature 1 est la colonne 0). $S$ est une coalition (un sous-ensemble de features), $\bar S$ son complémentaire, $|S|$ sa taille, $\phi_i$ la valeur de Shapley de la feature $i$. En 206.5, $\mathbf{x}'$ est la ligne de référence et $\alpha \in [0, 1]$ la position sur le chemin ; en 206.6, $A^c$ est la carte d'activation du canal $c$ et $\alpha_c$ son poids. En 206.9, $\hat{y}$ est la décision (0 ou 1), $y$ la vérité, $g$ un groupe, $p$ un **taux de base**.

**Écarts au §6** : le nombre de features s'écrit $M$, comme chez Lundberg et Lee, parce que $p$ sert au taux de base dans la relation de Chouldechova ; $i$ numérote une feature dans les formules de Shapley et des attributions (206.3 à 206.5), une position $(i, j)$ dans une carte en 206.6, et un exemple seulement en 206.2 ; $f$ est le modèle (pas une activation) ; $k$ est une classe en 206.6 (pas un neurone), et la carte $A^c$ garde l'écriture de Selvaraju et coll., sans gras ; $\sigma$ est la sigmoïde.

</details>

---

## 206.1 · Pourquoi expliquer : déboguer, faire confiance, se conformer ; interprétable ou post hoc, global ou local ⏩

### Trois raisons d'expliquer

**Déboguer.** Un modèle peut avoir une excellente accuracy pour une mauvaise raison : dans l'article de LIME (M. Ribeiro et coll., 2016), un classifieur « loup ou husky », entraîné à dessein sur des photos où les loups sont sur la neige, détecte la neige. L'accuracy ne le montre pas, une explication si (les fuites du ch. 12 et du MP3). C'est le premier usage de l'explicabilité, et le plus rentable.

**Faire confiance, à bon escient.** Un médecin ou un conseiller qui reçoit une prédiction doit pouvoir la confronter à ce qu'il sait. Une explication peut aussi l'endormir : une explication convaincante d'une prédiction fausse est pire que rien (206.7).

**Se conformer.** Le RGPD et l'AI Act donnent aux personnes visées par une décision automatisée le droit d'en comprendre la logique (206.11) : un scoring qui ne sait pas dire pourquoi il refuse un crédit pose un problème de conformité.

### Interprétable par construction, ou expliqué après coup

Un modèle est **interprétable par construction** (*interpretable by design*) quand sa structure **est** l'explication : une régression linéaire ou logistique avec peu de features, un arbre peu profond (le chemin jusqu'à la feuille est la règle appliquée), une liste de règles, un modèle additif $f(\mathbf{x}) = \sum_j g_j(x_j)$ dont on trace chaque courbe $g_j$. On lit le modèle lui-même.

Une **explication post hoc** (ch. 13) s'applique à un modèle déjà entraîné, souvent une boîte noire (une forêt, un gradient boosting, un réseau) : elle **approche** son comportement sans en être la règle. Elle est **agnostique** (elle n'interroge le modèle que par ses prédictions : permutation, dépendance partielle, KernelSHAP) ou **spécifique** à une famille (TreeSHAP lit les arbres, Grad-CAM les couches d'un CNN).

C. Rudin (2019) défend une position forte : pour une décision à fort enjeu, préférer un modèle interprétable par construction, car l'écart d'accuracy avec une boîte noire est souvent faible sur des données tabulaires, et une explication post hoc peut être infidèle au modèle. Bon réflexe de projet : **essaie d'abord le modèle simple** et mesure ce qu'apporte la boîte noire (💼 E1).

### Global ou local

> ✋ **Arrête-toi — deux demandes, deux portées** — Un client demande pourquoi **son** prêt est refusé ; une autorité demande si le modèle **s'appuie** sur l'âge. Laquelle appelle une explication globale, laquelle une locale ?
> Écris ta réponse avant de lire la suite.
>
> <details><summary>Réponse</summary>
>
> Le client : locale (une prédiction). L'autorité : globale (tout le modèle, et par groupe). L'une ne se déduit pas de l'autre.
>
> </details>

Une explication **globale** (*global explanation*) décrit le modèle entier (« quelles features comptent le plus ? ») ; une explication **locale** (*local explanation*) décrit **une** prédiction (« pourquoi ce client a-t-il 0,82 ? »). Une feature peu importante en moyenne peut décider d'un cas particulier.

| Question | Portée | Outils de ce chapitre |
|---|---|---|
| quelles features le modèle utilise-t-il, en tout ? | globale | importance par permutation (206.2), moyenne des $\lvert\phi_i\rvert$ (206.4) |
| comment la prédiction dépend-elle d'une feature ? | globale | dépendance partielle et ICE (206.2), graphique de dépendance SHAP (206.4) |
| pourquoi cette prédiction-ci ? | locale | valeurs de Shapley et waterfall (206.3, 206.4), explication contrefactuelle (206.4) |
| où le réseau regarde-t-il dans cette image ? | locale | saillance, gradients intégrés (206.5), Grad-CAM (206.6) |
| le modèle traite-t-il les groupes de la même façon ? | globale, par groupe | indicateurs d'équité (206.9) |

> 🕰️ **Mise à jour (2026) — l'explicabilité post hoc** — **En 2018 :** on opposait une explication *complète* (montrer tous les calculs) à une explication *satisfaisante* (nommer les facteurs décisifs et dire pourquoi ils sont légitimes), sans outil standard. · **Aujourd'hui :** `sklearn.inspection` (permutation, dépendance partielle, ICE), la bibliothèque **shap**, les gradients intégrés et Grad-CAM sont standardisés ; pour les grands modèles de langue, l'**interprétabilité mécaniste** cherche les « features » internes d'un réseau. · **Faut-il quand même l'apprendre ?** Oui : la distinction complète/satisfaisante reste la bonne question, et ces outils sont ceux qu'on attend d'un data scientist. · *Source :* [scikit-learn 1.6, `sklearn.inspection`](https://scikit-learn.org/1.6/inspection.html).

<details>
<summary>Détails et sources : l'interprétabilité mécaniste</summary>

Des **autoencodeurs parcimonieux** (*sparse autoencoders*), entraînés sur les activations d'une couche, les décomposent en directions dont beaucoup sont lisibles par un humain (H. Cunningham et coll., 2023) ; Google DeepMind en a publié pour toutes les couches de Gemma 2 2B et 9B (Gemma Scope, 2024). *Sources :* [Lundberg et Lee, arXiv:1705.07874](https://arxiv.org/abs/1705.07874v2) ; [Cunningham et coll., arXiv:2309.08600](https://arxiv.org/abs/2309.08600v3) ; [Lieberum et coll., Gemma Scope, arXiv:2408.05147](https://arxiv.org/abs/2408.05147v2).

</details>

---

## 206.2 · Explications globales : coefficients, arbres, importance par permutation, dépendance partielle et ICE ⏩

### Coefficients et arbres

Pour un modèle linéaire, le coefficient $w_j$ dit de combien la prédiction bouge quand $x_j$ augmente d'une unité, les autres features **fixées** ; on compare des features **standardisées** (ch. 12), et l'on se méfie des features corrélées, entre lesquelles l'effet se répartit arbitrairement (ch. 9). Pour un arbre, le chemin d'un exemple **est** son explication ; `feature_importances_` (MDI, ch. 14) est gratuite, mais calculée sur l'entraînement et biaisée vers les features à beaucoup de valeurs (🔁 R2).

### L'importance par permutation

L'importance par permutation (ch. 14) répond à : « que perd le modèle si cette feature ne contient plus d'information ? ». On mélange au hasard la colonne $j$ d'un jeu de **validation**, on recalcule le score, et l'on mesure la baisse :

$$I_j = s(\text{modèle}, \mathbf{X}_{\text{val}}, \mathbf{y}) - \frac{1}{K}\sum_{k=1}^{K} s\big(\text{modèle}, \mathbf{X}_{\text{val}}^{(j \text{ mélangée}, k)}, \mathbf{y}\big).$$

Le modèle n'est **pas réentraîné** : on mesure ce que ce modèle-ci tire de la feature.

> ✋ **Arrête-toi — une feature et sa copie** — Le modèle a reçu deux colonnes presque identiques, la surface en m² et la surface en pieds carrés, et s'appuie beaucoup sur la surface. Que vaut l'importance par permutation de chacune ?
> Écris ta réponse avant de lire la suite.
>
> <details><summary>Réponse</summary>
>
> Faible pour chacune : mélanger l'une laisse l'information dans l'autre. La surface compte, mais aucune des deux colonnes ne le montre seule.
>
> </details>

Deux limites, qu'on retrouvera avec SHAP : avec deux features très corrélées, mélanger l'une laisse l'information dans l'autre, et **chacune** paraît peu importante ; et le mélange crée des exemples **irréalistes** (2 pièces et 9 chambres), où le modèle n'a rien appris.

### La dépendance partielle

L'importance dit **combien** une feature compte, pas **comment**. La **dépendance partielle** (*partial dependence*, PDP ; J. Friedman, 2001) trace la prédiction moyenne quand on impose la valeur $v$ à la feature $j$ pour **tous** les exemples, les autres features gardant leurs valeurs :

$$\operatorname{PD}_j(v) = \frac{1}{n}\sum_{i=1}^{n} f\big(v,\ \mathbf{x}_{i,\bar{j}}\big),$$

où $\mathbf{x}_{i,\bar{j}}$ désigne les autres features de l'exemple $i$. Pour un modèle linéaire, c'est une droite de pente $w_j$.

### Les courbes ICE

La moyenne peut cacher l'essentiel. A. Goldstein et coll. (2015) tracent **une courbe par exemple**, $v \mapsto f(v, \mathbf{x}_{i,\bar{j}})$ : ce sont les courbes **ICE** (*individual conditional expectation*), dont la dépendance partielle est la moyenne. Si elles ont toutes la même forme, la moyenne les résume ; si elles se croisent, la feature **interagit** avec une autre, et la moyenne ment.

Leur exemple, que la figure reprend : $y = 0{,}2\,x_1 - 5\,x_2 + 10\,x_2\,\mathbb{1}[x_3 \ge 0] + \text{bruit}$, avec trois features uniformes sur $[-1, 1]$. Quand $x_3 \ge 0$, la prédiction **monte** avec $x_2$ (pente $+5$) ; sinon elle **descend** (pente $-5$). En moyenne, les deux s'annulent : la dépendance partielle de $x_2$ reste bien plus plate que chacune des courbes ICE, comme si $x_2$ ne servait à rien, alors que c'est l'une des deux features les plus importantes par permutation.

![Courbes ICE de x₂ : les bleues (x₃ ≥ 0) montent, les orange (x₃ < 0) descendent ; la dépendance partielle, en noir, reste presque plate](figures/pdp_ice.png)

*À regarder : la courbe noire, presque plate, est la moyenne de courbes qui ne le sont pas du tout ; une PDP plate ne veut pas dire « feature inutile ».*

Dans scikit-learn, `partial_dependence(model, X, features=[1], kind="both")` rend `average` (la PDP) et `individual` (les ICE) ; `centered=True` fait partir toutes les courbes ICE de 0 et fait ressortir les différences de **pente** (🧠 Q3).

<details>
<summary>📚 Pour aller plus loin — le code de la figure (≈ 1 min)</summary>

```python
import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.inspection import partial_dependence, permutation_importance
from sklearn.model_selection import train_test_split

rng = np.random.default_rng(0)
X = rng.uniform(-1, 1, size=(3000, 3))                          # columns 0, 1, 2 = features x1, x2, x3
y = 0.2 * X[:, 0] - 5 * X[:, 1] + 10 * X[:, 1] * (X[:, 2] >= 0) + rng.normal(0, 0.3, 3000)
X_tr, X_va, y_tr, y_va = train_test_split(X, y, random_state=0)
model = HistGradientBoostingRegressor(random_state=0).fit(X_tr, y_tr)
imp = permutation_importance(model, X_va, y_va, n_repeats=10, random_state=0)
print(imp.importances_mean.round(2))                            # [0.   1.9  1.91]  (drop of R²)
pd_ = partial_dependence(model, X_va, features=[1], kind="both")   # x2 is column 1
print(pd_["average"].shape, pd_["individual"].shape)            # (1, 100) (1, 750, 100)
```

Le R² de validation vaut 0,975 ; mélanger $x_2$ ou $x_3$ le fait baisser d'environ 1,9, mélanger $x_1$ presque pas. La grille a 100 valeurs prises entre les percentiles 5 et 95 de la feature. Pour tracer : `PartialDependenceDisplay.from_estimator(model, X_va, [1], kind="both")`.

</details>

> ⚠️ **Piège classique — une dépendance partielle hors des données** — Imposer $v$ à tous les exemples suppose qu'on peut changer $x_j$ sans toucher aux autres. Avec des features corrélées, $\operatorname{PD}_j(v)$ fait la moyenne sur des combinaisons qui n'existent pas. Regarde la distribution de la feature (les traits sous l'axe), méfie-toi des bords, et préfère alors les courbes **ALE** (*accumulated local effects*, D. Apley et J. Zhu, 2016 ; absentes de scikit-learn 1.6), qui ne comparent que des exemples voisins.

Sur California (📦 B6.12), tu compares les coefficients d'une régression, l'importance par permutation d'un gradient boosting et ses courbes de dépendance ; puis tu prédis la forme des courbes ICE de deux features avant de les tracer (🔮 B6.13).

---

## 206.3 · Valeurs de Shapley : jeu coopératif, propriétés, calcul exact par coalitions, rôle du fond ⏩

### Partager un gain entre joueurs

L. Shapley (1953) : $M$ joueurs coopèrent et produisent un gain ; comment le partager **équitablement** ? Un **jeu coopératif** (*cooperative game*) se donne par une **fonction de valeur** (*value function*) $v$ qui associe à chaque **coalition** $S$ (un sous-ensemble de joueurs) ce qu'elle gagnerait seule ; $v(F)$ est le gain de tous, $F = \{1, \dots, M\}$.

On fait entrer les joueurs **un par un** et l'on crédite chacun de sa **contribution marginale** $v(S \cup \{i\}) - v(S)$, où $S$ est le groupe déjà présent. Elle dépend de l'ordre d'arrivée.

> ✋ **Arrête-toi — qui arrive en premier ?** — Trois features expliquent un score d'accord. « revenu » apporte +0,15 quand il arrive le premier, +0,27 quand il arrive le dernier (les deux autres ont déjà bougé le score). Quelle part lui donner, sans favoriser aucun ordre ?
> Écris ta réponse avant de lire la suite.
>
> <details><summary>Réponse</summary>
>
> Sa contribution moyenne sur **tous** les ordres d'arrivée : trois joueurs ont $3! = 6$ ordres. C'est la valeur de Shapley.
>
> </details>

![Les six ordres d'arrivée de revenu, ancienneté et dettes défilent : un escalier de v(∅) = 0,40 à v(F) = 0,62, la marche de revenu en orange ; en bas, ses six apports s'empilent et leur moyenne se pose sur 0,207 ; la fin donne les trois moyennes, de somme 0,22](figures/anim_shapley.gif)

*Regarde la marche orange changer de hauteur d'un ordre à l'autre, puis la barre noire du bas se poser sur la moyenne des six apports. — [version fixe](figures/anim_shapley.png)*

Shapley fait donc la **moyenne sur tous les ordres**. En regroupant les ordres selon le groupe $S$ présent à l'arrivée de $i$ :

$$\phi_i = \sum_{S \subseteq F \setminus \{i\}} \frac{|S|!\,(M - |S| - 1)!}{M!}\left[v(S \cup \{i\}) - v(S)\right].$$

Le poids compte les ordres où $i$ arrive juste après les joueurs de $S$ : $|S|!$ ordres avant lui, $(M - |S| - 1)!$ après, sur $M!$. Dans l'animation ($M = 3$), « revenu » arrive deux fois en premier ($S = \varnothing$, poids $\frac{2}{6}$), une fois après chacun des deux autres seul (poids $\frac{1}{6}$ chacun) et deux fois en dernier (poids $\frac{2}{6}$).

<details>
<summary>🧮 Rappel maths — sous-ensembles, factorielles et poids de Shapley</summary>

Un ensemble de $M$ éléments a $2^M$ sous-ensembles (chaque élément est dedans ou non). La **factorielle** $m! = 1 \times 2 \times \dots \times m$ (avec $0! = 1$) compte les façons d'ordonner $m$ objets, le **coefficient binomial** $\binom{m}{s} = \frac{m!}{s!\,(m-s)!}$ les sous-ensembles de taille $s$ parmi $m$. Le poids de Shapley vaut $\frac{1}{M}\cdot\frac{1}{\binom{M-1}{|S|}}$ : tirer une taille entre 0 et $M - 1$ (probabilité $1/M$), puis un sous-ensemble de cette taille parmi les $M - 1$ autres. Avec $M = 4$, les coalitions sans $i$ ont 0, 1, 2 ou 3 membres ; il y en a $1, 3, 3, 1$, de poids $\frac{0!\,3!}{4!} = \frac{1}{4}$, $\frac{1!\,2!}{4!} = \frac{1}{12}$, $\frac{1}{12}$ et $\frac{1}{4}$ ; la somme $\frac14 + 3 \times \frac{1}{12} + 3 \times \frac{1}{12} + \frac14 = 1$ : c'est une moyenne. Les coalitions extrêmes pèsent plus, chacune, parce qu'elles sont seules de leur taille.

![Les 16 coalitions de 4 features, rangées par taille de ∅ à {1, 2, 3, 4} ; les arêtes relient une coalition à celles qui ont un membre de plus ; huit arêtes orange, où la feature 1 entre, portent les poids 1/4 (depuis ∅ et vers {1, 2, 3, 4}) et 1/12 (les six autres)](figures/coalitions.png)

*À regarder : les deux arêtes extrêmes pèsent 1/4 chacune, les six du milieu 1/12 : les poids somment à 1.*

</details>

### Quatre propriétés, une seule solution

Shapley a montré que sa répartition est la **seule** qui vérifie ensemble quatre propriétés (🧠 Q4) :
- **efficacité** (*efficiency*) : tout le gain est réparti, $\sum_i \phi_i = v(F) - v(\varnothing)$ ;
- **symétrie** : deux joueurs qui apportent toujours la même chose, à toute coalition, reçoivent la même part ;
- **joueur nul** (*null player*) : un joueur qui n'apporte jamais rien reçoit 0 ;
- **additivité** : pour deux jeux $v$ et $w$ joués ensemble, la part dans le jeu $v + w$ est la somme des parts.

### Les features comme joueurs

Pour expliquer $f(\mathbf{x})$, les joueurs sont les $M$ features. Le modèle exige toutes ses entrées : on remplace les absentes par les valeurs d'un **fond** (*background*), $B$ lignes de référence, souvent un échantillon de l'entraînement. Une coalition vaut la prédiction **moyenne** quand les features de $S$ prennent les valeurs de $\mathbf{x}$ et les autres celles de chaque ligne du fond :

$$v(S) = \mathbb{E}_{\mathbf{b} \sim \text{fond}}\left[f(\mathbf{x}_S, \mathbf{b}_{\bar{S}})\right] = \frac{1}{B}\sum_{k=1}^{B} f(\mathbf{x}_S, \mathbf{b}^{(k)}_{\bar S}).$$

Ici $v(\varnothing)$ n'est pas nul : c'est la prédiction moyenne sur le fond, la **valeur de base** (*base value*). L'efficacité devient

$$\sum_{i=1}^{M} \phi_i = f(\mathbf{x}) - \mathbb{E}[f(\mathbf{b})],$$

« la prédiction de ce client, moins la prédiction moyenne, se répartit entre ses features ». C'est la définition de ta `shapley_values` (🔨 B6.14), le Shapley **interventionnel** (*interventional*) : on **impose** les valeurs de $\mathbf{x}$ sur $S$, sans se demander si la combinaison est plausible (206.4).

### Un exemple à deux features

Prends un score $f(\mathbf{x}) = 2x_1 + x_1 x_2$, un exemple $\mathbf{x} = (3, 2)$, donc $f(\mathbf{x}) = 12$, et un fond de deux lignes, $\mathbf{b}^{(1)} = (1, 0)$ et $\mathbf{b}^{(2)} = (1, 2)$. Les quatre coalitions :
- $v(\varnothing) = \frac{1}{2}\big[f(1, 0) + f(1, 2)\big] = \frac{1}{2}(2 + 4) = 3$, la valeur de base ;
- $v(\{1\}) = \frac{1}{2}\big[f(3, 0) + f(3, 2)\big] = \frac{1}{2}(6 + 12) = 9$ : $x_1$ prend la valeur de l'exemple, $x_2$ celles du fond ;
- $v(\{2\}) = \frac{1}{2}\big[f(1, 2) + f(1, 2)\big] = 4$ ;
- $v(\{1, 2\}) = f(3, 2) = 12$.

Avec $M = 2$, les deux poids valent $\frac{0!\,1!}{2!} = \frac{1!\,0!}{2!} = \frac{1}{2}$ : chaque feature reçoit la moyenne de son apport quand elle arrive la première et quand elle arrive la seconde.

$$\phi_1 = \tfrac{1}{2}\big[(9 - 3) + (12 - 4)\big] = 7, \qquad \phi_2 = \tfrac{1}{2}\big[(4 - 3) + (12 - 9)\big] = 2.$$

Contrôle d'efficacité : $7 + 2 = 9 = 12 - 3$. L'additivité s'y lit : le terme $2x_1$ apporte 4 à $\phi_1$ ; l'interaction $x_1 x_2$ vaut 6 en $\mathbf{x}$ et 1 en moyenne sur le fond, et son écart de 5 se partage en 3 et 2 (refais ces deux petits jeux). shap donne les mêmes nombres, à une précaution près : son masqueur `shap.maskers.Independent` ne garde par défaut que **100** lignes du fond (`max_samples=100`) ; pour comparer à ta fonction, passe `max_samples=len(background)`.

<details>
<summary>📚 Pour aller plus loin — l'exemple avec shap, et une coalition à la main (≈ 1 min)</summary>

```python
import numpy as np
import shap

f = lambda X: 2 * X[:, 0] + X[:, 0] * X[:, 1]                   # columns 0, 1 = features x1, x2
x = np.array([3.0, 2.0])
background = np.array([[1.0, 0.0], [1.0, 2.0]])
explainer = shap.explainers.Exact(f, shap.maskers.Independent(background, max_samples=len(background)))
sv = explainer(x[None, :])
print(sv.values, sv.base_values)                                 # [[7. 2.]] [3.]

mask = np.array([True, False])                                   # the coalition {x1}
X_S = background.copy()
X_S[:, mask] = x[mask]                                           # x1 from x, x2 from each background row
print(f(X_S).mean())                                             # 9.0 = v({1})
```

</details>

### Le cas linéaire

> ✋ **Arrête-toi — un modèle linéaire** — $f(\mathbf{x}) = 3x_1 - x_2$, un fond dont la moyenne vaut $(1, 4)$, un exemple $\mathbf{x} = (2, 4)$. Devine $\phi_1$ et $\phi_2$ sans énumérer de coalition.
> Écris ta réponse avant de lire la suite.
>
> <details><summary>Réponse</summary>
>
> $\phi_1 = 3 \times (2 - 1) = 3$ et $\phi_2 = -1 \times (4 - 4) = 0$ : $x_2$ est au niveau moyen du fond. La somme 3 vaut bien $f(\mathbf{x}) - f(\text{moyenne}) = 2 - (-1)$.
>
> </details>

Pour un modèle linéaire $f(\mathbf{x}) = w_0 + \sum_j w_j x_j$, $v(S)$ se calcule terme par terme, et l'apport de $i$ ne dépend plus de $S$. Résultat (∂ B6.2, à démontrer) :

$$\phi_i = w_i\,\big(x_i - \mathbb{E}[x_i]\big),$$

où $\mathbb{E}[x_i]$ est la moyenne de la feature $i$ **sur le fond**. Une feature au niveau moyen reçoit 0 ; une feature à coefficient nul aussi (le joueur nul). Avec $\mathbf{w} = (1{,}5 ;\ -2 ;\ 0{,}5)$ et un fond aléatoire de 20 lignes, `shap.explainers.Exact` redonne cette formule au millionième près : un excellent test pour ta fonction.

### Le fond fait partie de la question

$\phi_i$ répond à « pourquoi ce score **plutôt que le score moyen du fond** ? ». Changer de fond change la question : toute la population, les seuls clients acceptés ou une ligne « client type » donnent des valeurs, et même des signes, différents (🧠 Q5, 🔬 B6.16). Écris toujours **quel fond** a servi.

### Combien ça coûte

Le calcul exact demande $v(S)$ pour les $2^M$ coalitions, chacune sur les $B$ lignes du fond : $2^M \times B$ prédictions. Avec $M = 8$ et $B = 50$, 12 800 prédictions, 0,08 s pour un gradient boosting en un seul appel à `predict` ; avec $M = 12$, 204 800, environ 1,3 s. Chaque feature de plus **double** le coût : d'où le garde-fou `max_features=12` de ta fonction, et les approximations de 206.4 (🧮 B6.7).

---

## 206.4 · SHAP en pratique : TreeExplainer, Explainer, graphiques, features corrélées ⏩

### SHAP, une famille d'explications additives

S. Lundberg et S.-I. Lee (2017, 📄 B6.11) ont remarqué que six méthodes d'explication (LIME, DeepLIFT et des variantes de Shapley, entre autres) ont la même forme, une **explication additive** :

$$f(\mathbf{x}) \approx \phi_0 + \sum_{i=1}^{M} \phi_i .$$

Ils exigent la **précision locale** (la somme redonne $f(\mathbf{x})$), l'**absence** (une feature absente reçoit 0) et la **cohérence** (si une feature apporte plus à toute coalition, sa part ne baisse pas), et montrent que seules les valeurs de Shapley les vérifient : ce sont les **valeurs SHAP** (*SHapley Additive exPlanations*), calculées avec le $v(S)$ de 206.3. Le calcul exact étant exponentiel, ils proposent des approximations :

- **KernelSHAP**, pour n'importe quel modèle, tire des coalitions, calcule leur $v(S)$ sur le fond et ajuste une **régression linéaire pondérée** dont les coefficients sont les $\phi_i$ ; `nsamples` coalitions (par défaut $2M + 2\,048$) : un estimateur **aléatoire**.
- **TreeSHAP** (Lundberg et coll., 2018 et 2020) est **exact** et rapide pour les arbres, forêts et gradient boostings : il parcourt les arbres au lieu d'énumérer les coalitions, sans rien d'exponentiel en $M$.

<details>
<summary>📚 Pour aller plus loin — le noyau de Shapley et le coût de TreeSHAP</summary>

Le *noyau de Shapley* fait retomber la régression de KernelSHAP sur les valeurs de Shapley quand toutes les coalitions sont tirées. Il de Shapley vaut $\pi(S) = \frac{M - 1}{\binom{M}{|S|}\,|S|\,(M - |S|)}$ ; les coalitions vide et pleine ont un poids infini (elles sont imposées comme contraintes). La version « chemins de l'arbre » de TreeSHAP coûte $O(TLD^2)$ par exemple ($T$ arbres de $L$ feuilles, de profondeur $D$), sa version interventionnelle $O(TLR)$ pour un fond de $R$ lignes. Le défaut `nsamples = 2M + 2048` est celui de shap 0.54.1.

</details>

### L'API de shap

`shap.Explainer(model, background)` choisit l'algorithme (`TreeExplainer` pour des arbres, `Exact` jusqu'à 10 features, `Permutation` au-delà) ; `explainer(X)` rend un `shap.Explanation` : `.values` de forme `(n, M)`, `.base_values`, `.data`. Pour un classifieur, on explique une sortie à la fois, la probabilité ou le logit, qui ne donnent pas les mêmes valeurs (📦 B6.17).

Pour les arbres, `TreeExplainer` a deux modes, et ils ne répondent pas à la même question :
- **sans fond** (`feature_perturbation="tree_path_dependent"`), il remplace une feature absente en suivant les deux branches d'un nœud **au prorata des exemples d'entraînement** ; la valeur de base est la prédiction moyenne sur l'entraînement ;
- **avec un fond** (`"interventional"`, le choix automatique dans ce cas), il calcule **exactement** le Shapley interventionnel de 206.3.

TreeSHAP interventionnel coïncide avec le calcul exact à $10^{-7}$ près : c'est l'égalité que vérifie 📦 B6.15 avec ta `shapley_values`.

<details>
<summary>📚 Pour aller plus loin — TreeSHAP contre le calcul exact, en code (≈ 1 min)</summary>

Sur les données de Friedman (`make_friedman1`, six features dont une inutile), avec un fond de 50 lignes (l'écart de $10^{-7}$ vient des seuils des arbres, en simple précision). Avec un autre fond (les 50 lignes où $x_4$ est le plus petit), la valeur de base passe de 14,0 à 9,9, et la valeur SHAP de $x_4$ du premier exemple, de −3,3 à +0,5.

```python
from sklearn.datasets import make_friedman1
from sklearn.ensemble import HistGradientBoostingRegressor

X, y = make_friedman1(n_samples=2000, n_features=6, noise=0.5, random_state=0)
names = [f"x{j + 1}" for j in range(6)]
model = HistGradientBoostingRegressor(max_depth=3, random_state=0).fit(X[:1500], y[:1500])
bg = X[:50]                                                      # the background: 50 training rows
tree = shap.TreeExplainer(model, data=bg, feature_perturbation="interventional", feature_names=names)
sv = tree(X[1500:1700])                                          # 200 explained rows
exact = shap.explainers.Exact(model.predict, shap.maskers.Independent(bg, max_samples=50))
print(abs(sv.values[:10] - exact(X[1500:1510]).values).max())   # 8.0e-08
print(sv.base_values[0].round(4), model.predict(bg).mean().round(4))   # 14.0088 14.0088
```

Les données : $10\sin(\pi x_1 x_2) + 20(x_3 - 0{,}5)^2 + 10 x_4 + 5 x_5$ plus du bruit.

</details>

### Les trois graphiques à connaître

- Le **waterfall** (*graphique en cascade*), `shap.plots.waterfall(sv[0])`, explique **une** prédiction : de la valeur de base en bas à $f(\mathbf{x})$ en haut, une barre par feature (rouge si elle fait monter la prédiction, bleue si elle la fait baisser), la plus grande d'abord. C'est l'explication à montrer à un client (🗣️ B6.8).
- Le **beeswarm** (*essaim d'abeilles*), `shap.plots.beeswarm(sv)`, résume **beaucoup** de prédictions : une ligne par feature, un point par exemple placé à sa valeur SHAP, coloré selon la valeur de la feature (bleu petite, rouge grande) ; les features sont triées par **moyenne des $\lvert\phi_i\rvert$**, une importance globale tirée des explications locales.
- Le **graphique de dépendance** (*dependence plot*), `shap.plots.scatter(sv[:, "x4"], color=sv)` : la valeur de la feature en abscisse, sa valeur SHAP en ordonnée, colorée par la feature qui interagit le plus avec elle. Une dispersion verticale à valeur égale révèle une interaction, comme les courbes ICE.

### Features corrélées : ce que SHAP répartit

Le Shapley interventionnel évalue le modèle sur des combinaisons $(\mathbf{x}_S, \mathbf{b}_{\bar S})$ qui peuvent ne jamais exister : avec des features corrélées, le modèle est interrogé hors de ses données, comme avec la permutation. Deux philosophies s'opposent (H. Chen et coll., 2020, « *True to the model or true to the data?* »). L'**interventionnel** est **fidèle au modèle** : si deux features presque identiques entrent dans un modèle linéaire avec les coefficients 3 et 0, la seconde reçoit $\phi = 0$, car le modèle ne la lit pas. L'**observationnel** (ou conditionnel) tire les features absentes sachant celles de $S$ : **fidèle aux données**, il partage l'effet entre les deux copies, au risque de créditer une feature que le modèle ignore.

Conséquence pratique : entre features corrélées, la répartition dépend de **comment le modèle les a départagées** (une graine, l'ordre des colonnes, la régularisation) ; la **somme** de leurs valeurs est stable, leur **partage** non (🧠 Q6). Ce que fait un gradient boosting de California quand on lui ajoute une copie d'une feature, c'est 🔬 B6.16.

### Deux autres explications locales : substitut et contrefactuel

**LIME** (Ribeiro et coll., 2016) ajuste un **substitut** (*surrogate*) linéaire sur des points tirés autour de $\mathbf{x}$ ; le résultat dépend du voisinage et change d'un tirage à l'autre.

Une **explication contrefactuelle** (ch. 20 ; S. Wachter et coll., 2017) répond à « qu'aurait-il fallu changer pour obtenir une autre décision ? » : le point $\mathbf{x}'$ le plus **proche** de $\mathbf{x}$ dont la prédiction franchit le seuil (« avec 2 300 € de revenu au lieu de 2 000 €, le prêt aurait été accordé »). C'est l'explication la plus utile à une personne (206.11). Limites : il en existe souvent **plusieurs**, la distance doit refléter ce qui est réaliste (on ne rajeunit pas), et le contrefactuel décrit le modèle, pas ce qui ferait vraiment rembourser.

> 🕰️ **Mise à jour (2026) — la bibliothèque shap** — **En 2018 :** shap venait de paraître (2017) et ne comptait que quelques explainers. · **Aujourd'hui :** maintenue par une communauté (licence MIT) ; la **0.54.1** (octobre 2026), celle de Colab et du workbook, a réécrit ses liaisons natives (0.52), n'exige plus numba (0.53) et déplace le GPU dans `shap-cuda`. L'API de ce chapitre (`Explainer`, `TreeExplainer`, `explainers.Exact`, `maskers.Independent`, `shap.plots`) n'a pas changé. · **Faut-il quand même l'apprendre ?** Oui, c'est l'outil standard du tabulaire ; mais après le calcul exact, pour savoir ce qu'il approche. · *Source :* [notes de version de shap](https://shap.readthedocs.io/en/latest/release_notes.html).

<details>
<summary>Détails et sources : les versions de shap</summary>

La **0.52.0** (28 mai 2026) a réécrit ses liaisons natives avec **nanobind** et aligné ses dépendances minimales sur la politique **SPEC 0** ; la **0.53.0** (9 octobre 2026) n'exige plus numba ; la **0.54.1** (16 octobre 2026) déplace le GPU dans un paquet séparé, `shap-cuda`. `TreeExplainer` lit les `HistGradientBoosting` de scikit-learn (vérifié en exécutant). *Sources :* [shap 0.54.1 sur PyPI](https://pypi.org/project/shap/0.54.1/) ; [Lundberg et coll., « Explainable AI for Trees: From Local Explanations to Global Understanding », arXiv:1905.04610](https://arxiv.org/abs/1905.04610v1) (version publiée dans *Nature Machine Intelligence* en 2020 ; complexités de TreeSHAP en Methods 10).

</details>

---

## 206.5 · Attributions pour les réseaux : saillance, gradient × entrée, gradients intégrés ⏩

### Le gradient comme explication

Une image CIFAR-10 a 3 072 entrées : énumérer des coalitions de pixels est hors de question. Mais une passe arrière donne le gradient du score d'une classe par rapport à **chaque** pixel : la **carte de saillance** (*saliency map* ; K. Simonyan et coll., 2014) vaut $\lvert \partial f / \partial x_i \rvert$ (le maximum sur les trois canaux), là où une **petite retouche** changerait le plus le score, comme le gradient de FGSM au ch. 21 (🔁 R1). Variante : **gradient × entrée**, $x_i \,\partial f/\partial x_i$ ; pour un modèle linéaire $\mathbf{w}^\top\mathbf{x}$, c'est exactement $w_i x_i$.

### Le problème de la saturation

> ✋ **Arrête-toi — une pente nulle qui a tout décidé** — $f(x) = \sigma(10x)$, une entrée $x = 1$, une référence $x' = 0$. Combien vaut à peu près $f(1) - f(0)$ ? Et le gradient en $x = 1$ ?
> Écris ta réponse avant de lire la suite.
>
> <details><summary>Réponse</summary>
>
> $f(1) - f(0) \approx 1 - 0{,}5 = 0{,}5$, mais la pente en 1 vaut $10\,\sigma(10)(1 - \sigma(10)) \approx 0{,}0005$ : le gradient en $x$ ne voit presque rien de ce que l'entrée a fait.
>
> </details>

Un gradient est **local** : si le réseau sature, la pente est nulle alors que la feature a tout décidé. Exemple à deux features :

$$f(\mathbf{x}) = \sigma(x_1 x_2 - 2), \qquad \mathbf{x} = (2, 3), \qquad f(\mathbf{x}) = \sigma(4) = 0{,}9820.$$

Par rapport à $(0, 0)$, où $f = \sigma(-2) = 0{,}1192$, la prédiction a gagné $0{,}8628$. Pourtant, en $\mathbf{x}$, la sigmoïde est presque plate : $\partial f/\partial x_1 = \sigma'(4)\,x_2 = 0{,}0530$ et $\partial f/\partial x_2 = \sigma'(4)\,x_1 = 0{,}0353$. Gradient × entrée donne $(0{,}106 ;\ 0{,}106)$, de somme 0,212 : un quart de l'écart.

### Les gradients intégrés

M. Sundararajan, A. Taly et Q. Yan (2017) regardent la pente **le long d'un chemin** : partir d'une **ligne de référence** (*baseline*, à ne pas confondre avec le modèle de référence du ch. 13) $\mathbf{x}'$, une entrée « neutre » (souvent l'image noire), aller en ligne droite jusqu'à $\mathbf{x}$ et accumuler le gradient.

![À gauche, le chemin droit de (0, 0) à (2, 3) sur les courbes de niveau de f ; à droite, les deux dérivées partielles le long du chemin, qui culminent vers α = 0,63 puis retombent presque à 0, l'aire sous ∂f/∂x₁ en bleu clair](figures/ig_chemin.png)

*À regarder : à droite, la pente est presque nulle en α = 1 (au point x), mais l'aire bleue sous la courbe, elle, ne l'est pas.*

Les **gradients intégrés** (*integrated gradients*, IG) font de cette aire l'attribution :

$$\operatorname{IG}_i(\mathbf{x}) = (x_i - x'_i)\int_0^1 \frac{\partial f}{\partial x_i}\big(\mathbf{x}' + \alpha(\mathbf{x} - \mathbf{x}')\big)\, d\alpha .$$

Leur propriété clé, la **complétude** (*completeness*), vient du théorème fondamental de l'analyse (l'intégrale de la dérivée d'une fonction entre 0 et 1 est sa variation entre 0 et 1) appliqué au chemin, avec la règle de la chaîne (0B) : la dérivée de $\alpha \mapsto f(\mathbf{x}' + \alpha(\mathbf{x} - \mathbf{x}'))$ est $\sum_i (x_i - x'_i)\,\partial f/\partial x_i$, donc

$$\sum_{i=1}^{M} \operatorname{IG}_i(\mathbf{x}) = f(\mathbf{x}) - f(\mathbf{x}').$$

C'est l'efficacité de Shapley, transposée. Dans l'exemple, le chemin traverse la zone où la sigmoïde monte fort ; IG vaut $(0{,}4314 ;\ 0{,}4314)$, de somme $0{,}8628$ : tout l'écart.

<details>
<summary>📚 Pour aller plus loin — les deux axiomes des gradients intégrés</summary>

La **sensibilité** : si $\mathbf{x}$ et $\mathbf{x}'$ ne diffèrent que par une feature et ont des prédictions différentes, cette feature reçoit une attribution non nulle (le défaut de la saturation). L'**invariance à l'implémentation** : deux réseaux qui calculent la même fonction reçoivent les mêmes attributions. C'est une cousine de Shapley, pour des joueurs qui entrent « continûment » (la valeur d'Aumann-Shapley).

</details>

### En pratique : une somme à la place de l'intégrale

L'intégrale n'a pas de forme fermée pour un réseau ; on la remplace par une somme sur quelques points du chemin (rectangles à gauche, à droite, au milieu, ou trapèzes : l'encadré replié ci-dessous). Ta `integrated_gradients` (🔨 B6.18) reçoit une fonction `grad_fn` qui rend le gradient pour un **batch** de points ; sa docstring fixe les conventions : `n_steps` compte les **intervalles**, `'left'`, `'right'` et `'midpoint'` utilisent $n$ points de poids $1/n$, `'trapezoid'` $n + 1$ points. Sur la sigmoïde, la somme des attributions s'approche de 0,8628 :

| `n_steps` | left | right | midpoint | trapezoid |
|---|---|---|---|---|
| 5 | 0,8301 | 0,8725 | 0,8685 | 0,8513 |
| 20 | 0,8568 | 0,8674 | 0,8632 | 0,8621 |
| 100 | 0,8617 | 0,8638 | 0,8628 | 0,8628 |

Les auteurs conseillent de **vérifier la complétude** ; selon eux, 20 à 300 pas suffisent en général pour l'approcher à 5 % près.

<details>
<summary>🧮 Rappel maths — approcher une intégrale par une somme</summary>

L'intégrale $\int_0^1 g(\alpha)\,d\alpha$ est l'aire sous la courbe de $g$. On découpe $[0, 1]$ en $n$ intervalles de largeur $h = 1/n$. **Rectangles à gauche** : $h\sum_{k=0}^{n-1} g(k h)$ ; **à droite** : $h\sum_{k=1}^{n} g(kh)$ ; **au milieu** : $h\sum_{k=0}^{n-1} g\big((k + \tfrac12)h\big)$ ; **trapèzes** : $h\big[\tfrac12 g(0) + g(h) + \dots + g((n-1)h) + \tfrac12 g(1)\big]$, sur $n + 1$ points dont les extrêmes comptent pour moitié (l'aire sous la courbe ROC du ch. 3). Avec $g(\alpha) = \alpha^3$ (intégrale $\tfrac14$) et $n = 2$ : à gauche $\tfrac12(0 + \tfrac18) = 0{,}0625$, à droite $\tfrac12(\tfrac18 + 1) = 0{,}5625$, au milieu $\tfrac12(\tfrac{1}{64} + \tfrac{27}{64}) = 0{,}21875$, trapèzes $\tfrac12(0 + \tfrac18 + \tfrac12) = 0{,}3125$. Une fonction croissante est sous-estimée à gauche, surestimée à droite ; le milieu et les trapèzes se trompent bien moins, et leur erreur est divisée par 4 environ quand on double $n$ (fonction régulière).

</details>

<details>
<summary>📚 Pour aller plus loin — les gradients intégrés de la sigmoïde avec PyTorch (≈ 1 min)</summary>

```python
import torch

def f(x):
    return torch.sigmoid(x[..., 0] * x[..., 1] - 2)

def grad_fn(points):                                   # (n, 2) -> (n, 2): one gradient per point
    p = torch.tensor(points, dtype=torch.float64, requires_grad=True)
    f(p).sum().backward()                              # the sum: each output depends on its own row only
    return p.grad.numpy()

x, x_ref = np.array([2.0, 3.0]), np.zeros(2)
alphas = np.linspace(0, 1, 21)                         # 20 intervals, 21 points
g = grad_fn(x_ref + alphas[:, None] * (x - x_ref))     # (21, 2)
ig = (x - x_ref) * np.trapezoid(g, alphas, axis=0)
print(ig.round(4), ig.sum().round(4))                  # [0.431 0.431] 0.8621
```

Le `.sum()` avant `backward()` rend un batch de gradients en une passe : chaque sortie ne dépend que de sa ligne.

</details>

### Le choix de la ligne de référence

IG explique $f(\mathbf{x}) - f(\mathbf{x}')$ : la référence fait partie de la question, comme le fond de Shapley (🧠 Q7). L'image noire attribue 0 à tous les pixels noirs, même s'ils comptent (un chat noir) ; d'autres prennent une image floutée, du bruit ou l'image moyenne. Une bonne référence a une prédiction **proche de « rien »** ; dis toujours laquelle tu as prise. Sur un CNN CIFAR-10, tu compares saillance, gradient × entrée et gradients intégrés (📦 B6.19).

---

## 206.6 · Grad-CAM : cartes d'activation pondérées par les gradients ⏩

### L'idée

Les attributions pixel à pixel sont bruitées. R. Selvaraju et coll. (2017) raisonnent au niveau d'une **couche convolutive profonde** : ses cartes d'activation $A^c$ (ch. 21) portent des notions de haut niveau (une oreille, une roue) et gardent la **position**. Le poids d'un canal est la **moyenne spatiale** du gradient du score de la classe $k$ par rapport à ses activations, et la carte **Grad-CAM** est la somme pondérée des cartes, dont on garde le positif :

$$\alpha_c = \frac{1}{HW}\sum_{i,j} \frac{\partial y^{k}}{\partial A^{c}_{ij}}, \qquad L_{\text{Grad-CAM}} = \operatorname{ReLU}\left(\sum_c \alpha_c A^c\right).$$

$y^k$ est le score de la classe $k$ **avant** la softmax, $H \times W$ la taille des cartes. Le **ReLU** garde les régions qui **augmentent** le score : sans lui, notent les auteurs, la carte montre aussi des régions d'autres classes et localise moins bien.

### Pourquoi la dernière couche convolutive ?

> ✋ **Arrête-toi — quelle couche ?** — Sur un ResNet-18 à 224 pixels, `layer1` donne des cartes de 56 × 56 et `layer4` des cartes de 7 × 7. Laquelle des deux cartes Grad-CAM suivra les bords et les textures, laquelle tombera sur l'objet ?
> Écris ta réponse avant de lire la suite.
>
> <details><summary>Réponse</summary>
>
> `layer1` : une carte fine, éparpillée sur les bords et les textures. `layer4` : une carte grossière, mais sur l'objet de la classe. La profondeur apporte le sens, la taille garde la position.
>
> </details>

![Une photo de Grace Hopper et la carte Grad-CAM de « military uniform » d'un ResNet-18, couche après couche : points épars sur les bords pour layer1 et layer2, tache sur l'uniforme pour layer4](figures/anim_gradcam_couches.gif)

*Regarde la carte passer de points épars sur les contours (`layer1`, `layer2`) à une tache grossière sur l'uniforme (`layer4`). — [version fixe](figures/anim_gradcam_couches.png)*

Plus on avance, plus les canaux portent des notions liées aux classes ; mais après la dernière couche convolutive vient le pooling global (ch. 21), qui efface la position. C'est le meilleur compromis entre **sens** et **localisation** (🧠 Q8) ; une couche précoce donne une carte fine qui suit les bords et les textures (🐛 B6.21).

### Un exemple à la main

Une couche de trois canaux de 2 × 2, ses activations et les gradients du score de la classe :

$$A^1 = \begin{pmatrix} 1 & 0 \\ 2 & 1 \end{pmatrix},\quad A^2 = \begin{pmatrix} 0 & 3 \\ 1 & 0 \end{pmatrix},\quad A^3 = \begin{pmatrix} 2 & 2 \\ 0 & 1 \end{pmatrix};\qquad \frac{\partial y^k}{\partial A^1} = \begin{pmatrix} 0{,}5 & 0{,}5 \\ 0{,}5 & 0{,}5 \end{pmatrix},\quad \frac{\partial y^k}{\partial A^2} = \begin{pmatrix} -1 & -1 \\ 0 & -2 \end{pmatrix},\quad \frac{\partial y^k}{\partial A^3} = \begin{pmatrix} 0{,}5 & 0{,}5 \\ 0{,}5 & 0{,}5 \end{pmatrix}.$$

Les poids sont les moyennes des gradients : $\alpha_1 = 0{,}5$, $\alpha_2 = -4/4 = -1$, $\alpha_3 = 0{,}5$. La somme $0{,}5\,A^1 - A^2 + 0{,}5\,A^3$ vaut $\begin{pmatrix} 1{,}5 & -2 \\ 0 & 1 \end{pmatrix}$ ; le ReLU met $-2$ à 0. Ta `grad_cam` (🔨 B6.18) divise ensuite chaque carte par sa plus grande valeur absolue : $\begin{pmatrix} 1 & 0 \\ 0 & 0{,}67 \end{pmatrix}$ ; une carte nulle reste nulle. Le canal 2 « vote contre » la classe : là où il s'active, la carte s'éteint. En NumPy : `cam = np.maximum(np.tensordot(G.mean(axis=(1, 2)), A, axes=1), 0)` pour des tableaux `(C, H, W)`.

![Les trois cartes de 2 × 2 avec leurs poids 0,5, −1 et 0,5, leur somme pondérée, la carte après ReLU et normalisation, puis agrandie en 8 × 8](figures/gradcam.png)

*À regarder : la case en haut à droite, où le canal 2 vote contre la classe, finit à 0 après le ReLU.*

### Avec PyTorch : deux hooks

Un hook de passe avant (ch. 28, partie A) garde la sortie de la couche, et un hook posé sur ce tenseur garde son gradient pendant la passe arrière ; puis on moyenne, on pondère, on garde le positif et on agrandit.

<details>
<summary>📚 Le code des deux hooks, en douze lignes (à lire avant 📦 B6.20)</summary>

```python
import torch.nn.functional as F

store = {}

def save_activation(module, inputs, output):          # returns None: the output is left unchanged
    store["A"] = output.detach()
    output.register_hook(lambda grad: store.__setitem__("G", grad))

layer = model.features                                 # the last convolutional block of the network
handle = layer.register_forward_hook(save_activation)
scores = model(images)                                 # (N, 10) logits; model in eval() mode
model.zero_grad()
scores.gather(1, target[:, None]).sum().backward()     # the score of the class to explain, per image
handle.remove()

w = store["G"].mean(dim=(2, 3))                        # (N, C): alpha_c
cam = F.relu(torch.einsum("nc,nchw->nhw", w, store["A"]))
cam = F.interpolate(cam[:, None], size=images.shape[-2:], mode="bilinear", align_corners=False)[:, 0]
```

</details>

Quatre détails. **La classe** : `target` est la classe à expliquer, pas forcément la prédite ; sur une erreur, compare les deux cartes (📦 B6.20). **Le hook ne rend rien** : un hook de passe avant qui renvoie une valeur **remplace** la sortie du module. **La taille** : `layer4` d'un ResNet divise la taille de l'image par 32 : 1 × 1 pour une image de 32 pixels, qui ne localise rien. **L'alignement** : carte et image doivent suivre la même convention de redimensionnement (`align_corners`). Enfin, si tous les poids sont gelés (un backbone du B1), la sortie de la couche n'a pas de gradient et `register_hook` lève une erreur : demande le gradient de l'image (`images.requires_grad_()`).

Ta `grad_cam` ne fait que la combinaison, en NumPy, sur les tableaux `(N, C, H, W)` extraits par les hooks ; avec `normalize=True`, multiplier tous les gradients par un même nombre positif ne la change pas. **Guided Grad-CAM**, du même article, multiplie la carte agrandie par une carte de « guided backpropagation » pour gagner en finesse (206.7).

> 🕰️ **Mise à jour (2026) — les bibliothèques d'attribution et d'équité** — **En 2018 :** chacun recodait ses cartes et ses indicateurs. · **Aujourd'hui :** **captum** (0.9.0) pour les gradients intégrés et des dizaines d'autres méthodes, **pytorch-grad-cam** (1.5.7), **fairlearn** (0.15.0) pour les indicateurs et les corrections ; aucune n'est installée sur Colab ni dans le workbook : tes hooks et ta `explain.py` les remplacent. Deux écarts à connaître : le `riemann_trapezoid` de captum vaut ton trapèze **multiplié par $n/(n+1)$**, et fairlearn rend un nombre là où ta `equalized_odds_difference` refuse un groupe sans positif. · **Faut-il quand même l'apprendre ?** Oui : tu sauras vérifier ce qu'elles rendent. · *Source :* [captum 0.9.0](https://github.com/meta-pytorch/captum/releases/tag/v0.9.0).

<details>
<summary>Détails et sources : captum, pytorch-grad-cam, fairlearn, AIF360</summary>

**captum** (organisation `meta-pytorch` ; 0.9.0, avril 2026, qui retire Captum Insights) ; **pytorch-grad-cam** (paquet `grad-cam` 1.5.7, août 2026) ; **fairlearn** (0.15.0, octobre 2026 : `MetricFrame`, `equalized_odds_difference` avec `agg="worst_case"` par défaut, `ThresholdOptimizer`, `ExponentiatedGradient`) ; **AIF360** d'IBM (0.6.1, avril 2024, aucune version depuis). Écarts relevés avec captum 0.9.0 et fairlearn 0.15.0 installés à part : le `n_steps` de captum compte des **points**, et son `riemann_trapezoid` à $n + 1$ points vaut le trapèze de ta docstring multiplié par $n/(n+1)$, parce que ses poids somment à moins de 1 (la note de la docstring, qui les dit égaux, est inexacte) ; fairlearn rend un nombre pour un groupe sans positif ou sans négatif, là où ta `equalized_odds_difference` lève une `ValueError`. *Sources :* [grad-cam sur PyPI](https://pypi.org/project/grad-cam/1.5.7/) ; [fairlearn 0.15, `equalized_odds_difference`](https://fairlearn.org/v0.15/api_reference/generated/fairlearn.metrics.equalized_odds_difference.html) ; [fairlearn 0.15.0 sur PyPI](https://pypi.org/project/fairlearn/0.15.0/) ; [AIF360 sur PyPI](https://pypi.org/project/aif360/0.6.1/) ; [googlecolab/backend-info, `pip-freeze.txt`](https://github.com/googlecolab/backend-info/blob/fecf4f8/pip-freeze.txt) (image du 2 novembre 2026).

</details>

---

## 206.7 · Limites des explications : instabilité, tests de santé, corrélation n'est pas causalité ⏩

### Une explication peut avoir l'air juste et être fausse

Une carte d'attribution se juge à l'œil, et l'œil aime les contours nets qui suivent l'objet. J. Adebayo et coll. (2018) ont montré que certaines méthodes populaires produisent presque la même carte que le réseau soit entraîné ou non : un **détecteur de bords**, qui ne dit rien du modèle.

### Les tests de santé

Leur méthode, le **test de santé** (*sanity check*), part d'une exigence simple : une explication censée décrire le modèle doit **changer quand le modèle change**.
- **Randomisation des paramètres** : on remplace les poids du réseau entraîné par des poids aléatoires, couche par couche en partant de la sortie (randomisation **en cascade**), ou une seule couche à la fois (randomisation **indépendante**), et l'on recalcule la carte pour la même image. Si la carte reste semblable alors que le réseau ne sait plus rien, elle ne dépend pas de ce que le réseau a appris.
- **Randomisation des données** : on réentraîne le réseau sur des labels **mélangés** ; la carte doit être très différente.

On mesure la ressemblance des cartes avant et après par une **corrélation de rangs** de Spearman (les pixels sont-ils rangés dans le même ordre ?). Dans l'article, les gradients purs réussissent le test ; la guided backpropagation et Guided Grad-CAM restent presque inchangées quand on randomise les couches hautes : elles échouent. Ce que donnent Grad-CAM et les gradients intégrés sur ton CNN, tu le mesures en 🔬 B6.22.

Ce que **prouve** un test de santé réussi est limité (🧠 Q9) : la méthode dépend du modèle, ce qui est nécessaire mais ne suffit pas à montrer qu'elle est **fidèle**. Ce que prouve un test raté est fort : la méthode ne peut pas servir à déboguer ce modèle.

### L'instabilité et la manipulation

Une explication se manipule : des perturbations invisibles, à la manière de FGSM, gardent la classe mais **déplacent** la carte, et un modèle peut discriminer tout en répondant de façon anodine aux points artificiels de LIME et KernelSHAP. Une explication fournie par celui qui a intérêt à ce qu'elle soit belle ne vaut pas audit.

<details>
<summary>📚 Pour aller plus loin — les deux articles</summary>

A. Ghorbani, A. Abid et J. Zou (2019) construisent les perturbations qui déplacent la carte ; D. Slack et coll. (2020), le modèle qui détecte les combinaisons hors des données (206.4) et y répond de façon anodine : son explication est « propre ».

</details>

### Corrélation n'est pas causalité

Une valeur SHAP élevée dit que **le modèle** utilise cette feature pour ce cas, pas qu'elle **cause** l'issue : si un modèle de crédit s'appuie sur le nombre de cartes de fidélité, en ouvrir une ne rend pas plus solvable. Une explication ne dit pas **quoi faire** pour changer l'issue réelle ; elle peut révéler qu'un modèle utilise une **variable de substitution** d'un attribut sensible (206.8).

Enfin, une explication dépend de choix extérieurs au modèle : le fond, la ligne de référence, la couche, la classe, le nombre de pas. **Documente-les** (206.11), et préfère les explications que tu peux **vérifier** : complétude, efficacité, TreeSHAP = calcul exact, test de santé.

---

## 206.8 · Biais : données, labels, mesure, variables de substitution, déploiement ; cas célèbres ⏩

### D'où vient un biais

Un modèle apprend ce que contiennent ses données, injustices comprises. « Biais » prend ici un sens de plus qu'aux ch. 0B, 2 et 9 : un **écart systématique de traitement entre des groupes de personnes**, définis par un **attribut sensible** (*sensitive attribute*) : sexe, âge, origine, handicap… Les sources, le long d'un projet :

- **biais de données** (historique ou de représentation) : les données reflètent un monde inégal ou représentent mal certains groupes (un dataset de visages à 80 % de peaux claires ; des salaires passés plus bas pour les femmes). C'est le biais d'échantillonnage du ch. 2, avec des personnes ;
- **biais de labels** : la cible n'est pas ce qu'on croit mesurer ; un label « bon employé » tiré d'évaluations de managers apprend aussi leurs préjugés ;
- **biais de mesure** : une feature, ou la cible, se mesure moins bien pour un groupe. Cas d'école (Z. Obermeyer et coll., 2019) : un algorithme de santé américain prédisait les **dépenses** de soins comme substitut des **besoins** ; or on dépense moins pour les patients noirs à besoins égaux : à score égal, ils étaient nettement plus malades (17,7 % orientés vers un suivi renforcé au lieu de 46,5 % sans cet écart) ;
- **variables de substitution** (ch. 13) : un code postal, un prénom, une situation familiale peuvent porter l'attribut sensible à sa place ;
- **biais de déploiement** : le modèle sert une autre population ou une autre décision que celles pour lesquelles il a été évalué ;
- **boucles de rétroaction** (*feedback loops*) : les décisions fabriquent les futures données. Un outil de police prédictive envoie plus de patrouilles là où il a vu des délits, y fait constater plus de délits et se confirme lui-même (D. Ensign et coll., 2018) ; une banque n'observe que les prêts accordés (le biais de sélection du ch. 20).

Un audit commence donc par des questions : **qui est concerné, qui a produit les labels, quelles colonnes peuvent porter un attribut sensible, qui subira quelle erreur** (💼 E3).

### L'équité par aveuglement

Un modèle qui ne « voit » pas le sexe ne peut pas discriminer selon le sexe ? Cette idée, l'**équité par aveuglement** (MP3), suppose qu'aucune autre colonne ne porte la même information. Cela se **mesure** : peut-on **prédire** l'attribut sensible à partir des autres features (bien mieux que la baseline) ? Les écarts entre groupes **changent-ils** quand on retire l'attribut et qu'on réentraîne ? Et sans l'attribut, on ne peut plus ni **auditer** ni corriger. Sur *Adult*, tu prédis puis mesures l'effet du retrait de `sex` (🔮 B6.26, 💼 E5).

### Cas célèbres

- **COMPAS** (ProPublica, 2016) : un score de risque de récidive utilisé par des tribunaux américains. À score égal, la récidive était à peu près aussi fréquente chez les accusés noirs et blancs (le score était **calibré**) ; mais parmi ceux qui n'ont **pas** récidivé, les noirs avaient été classés « à haut risque » environ deux fois plus souvent (un **FPR** plus élevé). L'éditeur et les journalistes avaient chacun raison selon leur critère : c'est le point de départ du théorème d'impossibilité (206.9).
- **Recrutement chez Amazon** (Reuters, 2018) : un outil expérimental de tri de CV, entraîné sur dix ans de candidatures surtout masculines, pénalisait le mot « women's » ; il a été abandonné.
- **Gender Shades** (J. Buolamwini et T. Gebru, 2018, ⚖️ B6.10) : trois systèmes commerciaux de classification du genre se trompaient au plus 0,8 % du temps sur les hommes à peau claire et jusqu'à 34,7 % sur les femmes à peau foncée ; l'écart n'apparaissait qu'en croisant **deux** attributs (analyse **intersectionnelle**).

<details>
<summary>📚 Pour aller plus loin — Gender Shades après coup, et le NIST</summary>

Gender Shades a testé 1 270 visages de six pays ; sept mois plus tard, les trois éditeurs avaient sorti de nouvelles versions aux écarts réduits (I. D. Raji et J. Buolamwini, 2019). Amazon affirme que ses recruteurs ne se sont jamais servis de l'outil de tri de CV pour évaluer des candidats. En reconnaissance faciale proprement dite, le NIST (2019) trouve des écarts entre groupes démographiques dans la majorité des 189 algorithmes évalués, d'ampleur très variable selon l'algorithme : la question se tranche système par système, et pour un usage donné (⚖️ B6.10).

</details>

> 🕰️ **Mise à jour (2026) — le dataset *Adult*** — **En 2018 :** *Adult* (UCI, 1996), tiré du recensement américain de **1994**, était le banc d'essai standard de l'équité. · **Aujourd'hui :** F. Ding, M. Hardt, J. Miller et L. Schmidt (2021) en montrent les limites : son seuil de **50 000 $** correspondait au 76ᵉ centile des revenus individuels, mais au 89ᵉ pour les femmes, et les écarts d'équité changent beaucoup avec ce seuil ; ils proposent des tâches tirées de l'enquête ACS (paquet **folktables**). · **Faut-il quand même l'apprendre ?** Oui, pour apprendre l'audit sur un cas connu ; mais une conclusion tirée d'*Adult* ne vaut ni pour les États-Unis d'aujourd'hui, ni pour la France. · *Source :* [Ding et coll., « Retiring Adult », arXiv:2108.04884](https://arxiv.org/abs/2108.04884v3) (§2.2).

<details>
<summary>Détails et sources : *Adult* et folktables</summary>

Le seuil de 50 000 $ correspondait au 88ᵉ centile pour la population noire ; l'efficacité des corrections change elle aussi avec ce seuil. folktables couvre le revenu, l'emploi, la santé…, pour plusieurs années et tous les États (non installé ; dernière version 0.0.12, 2023). *Sources :* [folktables](https://github.com/socialfoundations/folktables) ; [folktables sur PyPI](https://pypi.org/project/folktables/0.0.12/).

</details>

---

## 206.9 · Équité : indicateurs de groupe (parité démographique, égalité des chances, equalized odds, calibration) et impossibilités ⏩

### Des taux par groupe

Un classifieur décide $\hat{y} \in \{0, 1\}$ ; la vérité est $y$ ; chaque personne a un groupe $g$. Les indicateurs **de groupe** comparent des taux du ch. 3, calculés sur la **matrice de confusion de chaque groupe** (🔁 R3) :

| Taux du groupe $g$ | Formule | Ce qu'il dit |
|---|---|---|
| taux de base $p_g$ | $\frac{TP + FN}{n_g}$ | la part de positifs réels ($y = 1$) dans le groupe (la prévalence) |
| taux de sélection | $\frac{TP + FP}{n_g} = P(\hat y = 1 \mid g)$ | la part du groupe que le modèle sélectionne |
| TPR (recall) | $\frac{TP}{TP + FN} = P(\hat y = 1 \mid y = 1, g)$ | parmi les positifs du groupe, la part reconnue |
| FPR | $\frac{FP}{FP + TN} = P(\hat y = 1 \mid y = 0, g)$ | parmi les négatifs du groupe, la part sélectionnée à tort |
| precision (PPV) | $\frac{TP}{TP + FP} = P(y = 1 \mid \hat y = 1, g)$ | parmi les sélectionnés du groupe, la part à raison |

C'est ta `group_rates` (🔨 B6.23), plus l'accuracy et l'effectif. Un taux de dénominateur nul (pas de TPR sans positif) vaut `nan`, pas 0.

### Les critères

- **Parité démographique** (*demographic parity*) : même taux de sélection dans tous les groupes. On mesure l'écart par
$$\Delta_{\text{DP}} = \max_g P(\hat{y} = 1 \mid g) - \min_g P(\hat{y} = 1 \mid g).$$
Elle ignore $y$ : si les taux de base diffèrent, l'imposer oblige à sélectionner des négatifs ou à rejeter des positifs. On la mesure aussi par un **rapport** : la « règle des quatre cinquièmes » américaine (1978) voit un indice d'effet défavorable sous 80 % du taux du groupe le mieux servi ([29 CFR 1607.4 D](https://www.ecfr.gov/current/title-29/subtitle-B/chapter-XIV/part-1607/section-1607.4)).
- **Égalité des chances** (*equal opportunity*, M. Hardt, E. Price et N. Srebro, 2016) : même **TPR** dans tous les groupes. « Parmi ceux qui rembourseraient, chacun a la même chance d'obtenir le prêt, quel que soit son groupe. »
- **Equalized odds** (*égalité des taux d'erreur*, même article) : même TPR **et** même FPR. L'écart se mesure par le plus grand des deux écarts, l'agrégation « pire cas » de fairlearn :
$$\Delta_{\text{EO}} = \max\left(\max_g \operatorname{TPR}_g - \min_g \operatorname{TPR}_g,\ \max_g \operatorname{FPR}_g - \min_g \operatorname{FPR}_g\right).$$
- **Parité prédictive** (*predictive parity*) : même precision dans tous les groupes.
- **Calibration par groupe** (ch. 3) : parmi les personnes d'un groupe qui reçoivent le score 0,7, environ 70 % sont positives, dans **chaque** groupe ; on trace une courbe de calibration par groupe. Elle porte sur le score ; la parité prédictive pose une exigence voisine sur la décision, une fois le seuil appliqué.

Le choix du critère est une **décision**, pas un calcul : quelle erreur coûte quoi, et à qui ? Pour un dépistage, rater un malade est grave (égalité des chances) ; pour un signalement à la police, accuser un innocent (égalité des FPR).

### Un audit à la main

> ✋ **Arrête-toi — trois accuracies presque égales** — Un modèle a 85 %, 84 % et 83 % d'accuracy dans trois tranches d'âge. Peut-on conclure qu'il traite les trois tranches de la même façon ?
> Écris ta réponse avant de lire la suite.
>
> <details><summary>Réponse</summary>
>
> Non : l'accuracy mélange les deux erreurs et dépend du taux de base. Il faut le taux de sélection, le TPR et le FPR de chaque tranche, avec leurs effectifs.
>
> </details>

Un modèle sélectionne des dossiers dans trois tranches d'âge. Ses matrices de confusion :

| Tranche | $n$ | TP | FN | FP | TN | taux de base | sélection | TPR | FPR | precision | accuracy |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 18-30 ans | 200 | 20 | 20 | 10 | 150 | 0,20 | 0,15 | 0,500 | 0,0625 | 0,667 | 0,85 |
| 31-50 ans | 500 | 150 | 50 | 30 | 270 | 0,40 | 0,36 | 0,750 | 0,1000 | 0,833 | 0,84 |
| 51 ans et plus | 300 | 60 | 30 | 21 | 189 | 0,30 | 0,27 | 0,667 | 0,1000 | 0,741 | 0,83 |

Les accuracies sont presque égales (0,839 en tout) : « le modèle marche pour tout le monde », dirait un rapport pressé. Pourtant $\Delta_{\text{DP}} = 0{,}36 - 0{,}15 = 0{,}21$, l'écart de TPR vaut $0{,}75 - 0{,}50 = 0{,}25$ et celui de FPR $0{,}1 - 0{,}0625 = 0{,}0375$, d'où $\Delta_{\text{EO}} = 0{,}25$ : la moitié des jeunes qui méritaient d'être sélectionnés l'ont été, contre les trois quarts des 31-50 ans.

![Les trois matrices de confusion, puis la sélection, le TPR et le FPR de chaque tranche avec leurs intervalles bootstrap](figures/audit_groupes.png)

*À regarder : la barre d'erreur du TPR des 18-30 ans, bien plus longue que les autres : 40 positifs seulement.*

### Des écarts avec leurs intervalles

Le TPR des 18-30 ans repose sur **40** positifs : son intervalle bootstrap à 95 % (2 000 tirages avec remise **dans chaque groupe**, ta `bootstrap_ci` du ch. 2) va de 0,34 à 0,66 ; celui des 31-50 ans, sur 200 positifs, de 0,69 à 0,81. L'intervalle de l'**écart** de TPR, sur les mêmes tirages, va de 0,08 à 0,42 : l'écart est probablement réel, mais sa taille très incertaine. Rapporte l'effectif de chaque groupe et un intervalle pour chaque écart (📦 B6.24, 📈 B6.25). Avec beaucoup de groupes croisés, certains écarts sortiront de leur intervalle par hasard (les comparaisons multiples) : choisis tes comparaisons d'avance.

<details>
<summary>📚 Pour aller plus loin — les taux et les écarts de l'audit, en pandas (≈ 1 min)</summary>

```python
import pandas as pd

counts = pd.DataFrame({"tp": [20, 150, 60], "fn": [20, 50, 30], "fp": [10, 30, 21], "tn": [150, 270, 189]},
                      index=["18-30", "31-50", "51+"])
rates = pd.DataFrame({"selection": (counts.tp + counts.fp) / counts.sum(axis=1),
                      "tpr": counts.tp / (counts.tp + counts.fn),
                      "fpr": counts.fp / (counts.fp + counts.tn)})
gaps = rates.max() - rates.min()
print(gaps.round(4).to_dict())        # {'selection': 0.21, 'tpr': 0.25, 'fpr': 0.0375}
print(max(gaps.tpr, gaps.fpr))        # 0.25: the equalized odds difference
```

</details>

### L'impossibilité

> ✋ **Arrête-toi — tout avoir ?** — Deux groupes ont la même precision et le même TPR, mais 20 % de positifs dans l'un, 40 % dans l'autre. Leurs FPR peuvent-ils être égaux ?
> Écris ta réponse avant de lire la suite.
>
> <details><summary>Réponse</summary>
>
> Non (sauf precision de 1) : le groupe où les positifs sont plus fréquents a forcément un FPR plus élevé. La relation qui suit le chiffre.
>
> </details>

Ces critères se contredisent dès que les **taux de base diffèrent**. A. Chouldechova (2017) l'a montré par une identité : en écrivant $TP$, $FP$ et $FN$ d'un groupe de taux de base $p$ en fonction de $p$, de la precision (PPV) et du taux de faux négatifs $\operatorname{FNR} = 1 - \operatorname{TPR}$,

$$\operatorname{FPR} = \frac{p}{1 - p}\cdot\frac{1 - \operatorname{PPV}}{\operatorname{PPV}}\cdot(1 - \operatorname{FNR}).$$

Si deux groupes ont la **même** PPV (parité prédictive) et le **même** FNR (même TPR), leurs FPR sont dans le rapport de $\frac{p}{1-p}$ : tant que la PPV est inférieure à 1, ils ne peuvent être égaux que si leurs taux de base le sont. Exemple : avec PPV = 0,7 et FNR = 0,25 dans les deux groupes, un groupe de taux de base 0,2 a un FPR de $0{,}25 \times \frac{0{,}3}{0{,}7} \times 0{,}75 = 0{,}080$, un groupe de taux de base 0,4 un FPR de $\frac{0{,}4}{0{,}6} \times \frac{0{,}3}{0{,}7} \times 0{,}75 = 0{,}214$. La démonstration de l'identité, à partir des définitions et de la règle de Bayes, est ∂ B6.6.

![Le FPR imposé croît avec le taux de base p, à PPV = 0,7 et FNR = 0,25 fixés ; le groupe A (p = 0,2) et le groupe B (p = 0,4) sont marqués](figures/impossibilite.png)

*À regarder : à PPV et TPR égaux, le FPR monte avec le taux de base ; deux groupes différents ne peuvent pas être sur le même point.*

J. Kleinberg, S. Mullainathan et M. Raghavan (2017) montrent la même chose pour les **scores** : calibration par groupe et égalité des scores moyens des positifs et des négatifs ne vont ensemble que si le score est **parfait** ou les taux de base **égaux**. C'est le **théorème d'impossibilité** : COMPAS ne pouvait être à la fois calibré et à taux d'erreur égaux dans les deux groupes (🧠 Q11). La leçon : **il faut choisir** le critère qui compte pour cette décision, le justifier par écrit, et mesurer ce qu'on sacrifie. Dans le notebook, après 🔬 B6.27, une manipulation te donne un seuil par sexe sur *Adult* et trois jauges : essaie de les mettre toutes au vert.

---

## 206.10 · Atténuer : avant, pendant et après l'entraînement, et le prix à payer ⏩

### Trois moments pour agir

**Avant l'entraînement** (sur les données) :
- collecter mieux : des groupes sous-représentés, des labels revus, une meilleure cible (le cas Obermeyer se corrige par la cible) ;
- retirer des variables de substitution, l'information se répartissant souvent sur plusieurs colonnes ;
- **repondérer** (*reweighing*, F. Kamiran et T. Calders, 2012) : donner à chaque exemple un poids qui rend le groupe et le label **indépendants** dans les données d'entraînement, puis entraîner avec `sample_weight`.

> ✋ **Arrête-toi — le poids des rares** — Deux groupes de même taille ; 10 % de positifs dans le groupe A, 30 % dans le groupe B. Après repondération, un positif de A pèse-t-il plus ou moins que 1 ?
> Écris ta réponse avant de lire la suite.
>
> <details><summary>Réponse</summary>
>
> Plus : $P(A)\,P(y = 1) / P(A, y = 1) = 0{,}5 \times 0{,}2 / 0{,}05 = 2$. Les positifs rares de A comptent double.
>
> </details>

$$w(g, y) = \frac{P(g)\,P(y)}{P(g, y)}.$$

Sur les tranches d'âge de 206.9, les positifs des 18-30 ans, rares, reçoivent $\frac{0{,}2 \times 0{,}33}{0{,}04} = 1{,}65$, leurs négatifs $0{,}8375$, les positifs des 31-50 ans $0{,}825$ ; chaque tranche a alors le même taux de base pondéré, 0,33.

**Pendant l'entraînement** : une **contrainte** ou une pénalité d'équité (la méthode des réductions d'A. Agarwal et coll., 2018, `ExponentiatedGradient` dans fairlearn).

**Après l'entraînement** : un **seuil** de décision par groupe. Hardt et ses coauteurs obtiennent ainsi l'égalité des chances ou l'equalized odds à partir de n'importe quel score, au prix d'un peu de hasard si nécessaire (`ThresholdOptimizer`). Sur des scores synthétiques à deux groupes, le seuil commun 0,5 donne des TPR de 0,856 et 0,912 ; un seuil par groupe, le quantile 0,2 des scores des positifs de la validation, donne 0,799 et 0,800.

```python
thresholds = {g: np.quantile(scores_val[(groups_val == g) & (y_val == 1)], 0.2) for g in np.unique(groups_val)}
y_pred = scores_test >= np.vectorize(thresholds.get)(groups_test)   # one threshold per group
```

### Le prix à payer

Toute correction se paie, et il faut le **chiffrer** (🔬 B6.27) :
- **en performance** : l'accuracy, ou le profit attendu, baisse en général ;
- **en équité individuelle** : deux personnes au même score peuvent recevoir des décisions différentes selon leur groupe ;
- **juridiquement** : utiliser l'attribut sensible **dans la décision** (des seuils par sexe) peut être une discrimination directe, même pour corriger ; l'utiliser **pour mesurer** demande de traiter des données sensibles (206.11) ;
- **en déplacement** : corriger un critère en dégrade souvent un autre, ou un autre groupe ; réaudite **après** chaque correction.

Reste la question de fond : **faut-il automatiser cette décision ?** Parfois, la meilleure atténuation est une personne dans la boucle, ou de ne pas déployer (⚖️ B6.10). Le défi 🏆 B6.29 cherche, sur *Adult*, le meilleur compromis entre écart d'equalized odds et accuracy.

---

## 206.11 · Éthique et régulation en pratique : fiches modèles, supervision humaine, RGPD, AI Act ⏩

### La fiche modèle

M. Mitchell et coll. (2019) accompagnent tout modèle publié d'une **fiche modèle** (ch. 23) en neuf rubriques : détails du modèle ; **usage prévu** (et usages **hors périmètre**) ; facteurs ; métriques (et seuil) ; données d'évaluation ; données d'entraînement ; **analyses quantitatives**, par groupe et croisées ; considérations éthiques ; mises en garde. Pour un modèle de décision, ajoute une rubrique **explicabilité** (méthodes, fond, ce qu'elles montrent, leurs limites) et une rubrique **équité** (critère retenu et **pourquoi**, taux par groupe avec effectifs et intervalles, corrections essayées et leur coût). C'est ta 🛠️ B6.28.

### La supervision humaine

> ✋ **Arrête-toi — un humain qui valide tout** — Un conseiller suit l'avis du modèle dans 99,8 % des dossiers, à raison de 80 dossiers par jour. Est-ce une supervision humaine ?
> Écris ta réponse avant de lire la suite.
>
> <details><summary>Réponse</summary>
>
> Probablement de façade : un taux de désaccord quasi nul, sous pression de temps, signe le biais d'automatisation. Il faut le temps, la compétence et l'autorité de dire non.
>
> </details>

Un « humain dans la boucle » qui valide tout ne supervise rien. Le **biais d'automatisation** (*automation bias*) est la tendance à suivre une recommandation automatique, même fausse, surtout sous pression. Une **supervision humaine** (*human oversight*) réelle demande une personne **compétente**, le **temps** et l'**autorité** de ne pas suivre le modèle, une explication à côté de chaque recommandation, et le suivi de la fréquence à laquelle elle le contredit (jamais : supervision de façade).

### Le RGPD, article 22

L'article 22 du RGPD (ch. 29) donne à toute personne « le droit de ne pas faire l'objet d'une décision fondée exclusivement sur un traitement automatisé […] produisant des effets juridiques la concernant ou l'affectant de manière significative ». Sauf contrat, loi ou consentement explicite ; la personne peut alors « obtenir une intervention humaine » et « contester la décision ». Les articles 13 à 15 ajoutent le droit à des « informations utiles concernant la logique sous-jacente ». Deux arrêts de la Cour de justice de l'UE les précisent pour le scoring :
- **SCHUFA** (C-634/21, 7 décembre 2023) : le calcul automatique, par une agence d'information sur le crédit, d'une **probabilité** de remboursement est **lui-même** une décision automatisée au sens de l'article 22 dès lors que la banque qui la reçoit s'en sert de manière déterminante ;
- **Dun & Bradstreet Austria** (C-203/22, 27 février 2025) : la personne peut exiger qu'on lui explique, de façon concise et compréhensible, la **procédure et les principes concrètement appliqués** à ses données ; ni une formule mathématique complexe ni le détail de toutes les étapes ne suffisent. Dire **dans quelle mesure une variation des données aurait conduit à un autre résultat** peut suffire : une explication contrefactuelle (206.4).

<details>
<summary>📚 Pour aller plus loin — le RGPD dans le détail (≈ 1 min)</summary>

L'intervention humaine, le point de vue et la contestation sont garantis dans les cas du contrat et du consentement (art. 22 § 3). Dans l'arrêt Dun & Bradstreet, la Cour précise aussi que le secret des affaires n'autorise pas un refus de principe : l'entreprise transmet les informations protégées à l'autorité de contrôle ou au juge, qui arbitre (points 58 à 62 et dispositif). *Sources :* [règlement (UE) 2016/679, art. 22](https://eur-lex.europa.eu/eli/reg/2016/679/oj) ; [CJUE, C-634/21, *OQ c. Land Hessen* (SCHUFA)](https://curia.europa.eu/juris/liste.jsf?num=C-634/21) ; [CJUE, C-203/22, *Dun & Bradstreet Austria*](https://curia.europa.eu/juris/liste.jsf?num=C-203/22).

</details>

### L'AI Act

Le règlement européen sur l'IA (règlement (UE) 2024/1689, ch. 20, B1, B4 et B5) classe les systèmes par **niveaux de risque** :
- **risque inacceptable** (art. 5) : pratiques interdites, comme la notation sociale ou la manipulation qui exploite des vulnérabilités ;
- **haut risque** : les domaines de l'**annexe III**, dont l'emploi (point 4 : tri de candidatures) et les services essentiels, où le point 5 b) vise l'évaluation de « la solvabilité des personnes physiques » ou l'établissement de « leur note de crédit », **sauf** la détection de fraude ; et les produits réglementés (annexe I) ;
- **transparence** (art. 50) : dire qu'on parle à une IA, marquer les contenus générés (B4, B5) ;
- **risque minimal** : le reste.

Un **scoring de crédit** des particuliers est donc **à haut risque** (🧠 Q12, ⚖️ B6.9). Son **fournisseur** doit notamment gérer les risques, examiner les biais des données, documenter, journaliser et concevoir le système pour une **supervision humaine** effective (art. 9 à 15). La banque qui l'**utilise** (le « déployeur ») doit le superviser (art. 26), réaliser une **analyse d'impact sur les droits fondamentaux** (art. 27) et donner à la personne visée par une décision défavorable des « explications claires et pertinentes » sur le rôle du système et les principaux éléments de la décision (art. 86).

> 🕰️ **Mise à jour (2026) — la régulation du scoring et des décisions automatisées** — **En 2018 :** aucune réglementation de l'IA ; le RGPD entrait en application. · **Aujourd'hui :** le règlement « omnibus numérique » (UE) **2026/1744** a repoussé les obligations des systèmes à haut risque de l'annexe III (scoring de crédit et recrutement compris) au **2 décembre 2027**, sans changer l'essentiel de leurs exigences, et crée un **article 4 bis** qui autorise à titre exceptionnel le traitement de données sensibles pour **détecter et corriger des biais**. Ce résumé n'est pas un conseil juridique. · **Faut-il quand même l'apprendre ?** Oui : savoir dire qu'un scoring est à haut risque et ce que le RGPD exige déjà, c'est ce qu'on attend d'un profil data en Europe. · *Source :* [règlement (UE) 2024/1689](https://eur-lex.europa.eu/eli/reg/2024/1689/oj).

<details>
<summary>Détails et sources : le règlement 2026/1744 et les lignes directrices</summary>

Le règlement 2026/1744 est paru au Journal officiel le 24 juillet 2026 (en vigueur le 27 juillet) ; il repousse les obligations du 2 août 2026 au 2 décembre 2027 pour l'annexe III, et au 2 août 2028 pour l'annexe I ; un système déjà en service avant cette date n'y est soumis qu'en cas de modification importante (les autorités publiques, au plus tard le 2 août 2030). Le projet de lignes directrices de la Commission (2026) limite l'exception « fraude » aux systèmes dont c'est l'usage principal. En entreprise, la conformité se fait avec un juriste ou le délégué à la protection des données. *Sources :* [service d'assistance de la Commission sur l'AI Act, article 86 (texte consolidé au 27 juillet 2026)](https://ai-act-service-desk.ec.europa.eu/fr/ai-act/article-86) ; [Cuatrecasas, « Digital Omnibus on AI has been published » (2026)](https://www.cuatrecasas.com/en/spain/intellectual-property/art/digital-omnibus-ai-has-been-published) (règlement 2026/1744, art. 4 bis et 113) ; [McCann FitzGerald, projet de lignes directrices sur le haut risque, services essentiels (9 juin 2026)](https://www.mccannfitzgerald.com/knowledge/technology-and-innovation/essential-services-spotlight-eu-ai-act-draft-guidelines-on-high-risk-ai-classification).

</details>

---

## Les pièges classiques ⚠️ (récapitulatif)

<details>
<summary>Le tableau des pièges (≈ 2 min)</summary>

| Piège | Exemple | Ce qu'il faut faire |
|---|---|---|
| Lire une importance comme une cause | « le modèle utilise le nombre de cartes de fidélité, donc en ouvrir une rend solvable » | une explication décrit le modèle ; une question causale demande une expérience ou un raisonnement causal |
| Conclure « inutile » d'une dépendance partielle plate | la PDP de $x_2$ est plate alors que $x_2$ décide de tout, avec $x_3$ | tracer les courbes ICE ; regarder l'importance par permutation |
| Oublier le fond | deux rapports SHAP sur le même modèle, avec des fonds différents, comparés valeur à valeur | écrire le fond avec chaque explication ; le même fond pour tout ce qu'on compare |
| Comparer TreeSHAP « chemins » et Shapley interventionnel | `TreeExplainer(model)` sans fond, comparé à un calcul exact avec un fond | `TreeExplainer(model, data=bg, feature_perturbation="interventional")` |
| Croire TreeSHAP additif sur des données en float64 | `TreeExplainer` interventionnel (shap 0.54.1) sur un `HistGradientBoostingRegressor` de California : écarts jusqu'à 0,53 à la prédiction, car shap parcourt les arbres en float32 et des seuils tombent sur des valeurs répétées | arrondir les features en float32 avant d'ajuster le modèle (`X.astype("float32").astype("float64")`), puis vérifier l'efficacité |
| Croire une carte de saillance au premier coup d'œil | une carte nette qui suit les contours de l'objet | test de santé : randomiser les poids, la carte doit changer |
| Prendre le gradient en un seul point d'un réseau saturé | gradient × entrée explique un quart de l'écart sur une sigmoïde saturée | gradients intégrés, et vérifier la complétude |
| Grad-CAM sur la mauvaise couche ou la mauvaise classe | une couche précoce : une carte fine qui suit les bords ; la classe prédite au lieu de la classe étudiée | la dernière couche convolutive ; `target` = la classe qu'on explique |
| Un hook de passe avant qui renvoie une valeur | `register_forward_hook(lambda m, i, o: (store(o), ...))` : la sortie du module est remplacée | une fonction qui ne renvoie rien ; retirer le hook (`handle.remove()`) après usage |
| Agrandir une carte Grad-CAM de 1 × 1 | un ResNet sur des images de 32 × 32 : `layer4` est en 1 × 1 | agrandir l'image avant le réseau (128 ou 224 pixels), ou une couche plus large |
| Juger l'équité à l'accuracy par groupe | trois tranches à 0,83-0,85 d'accuracy, mais des TPR de 0,50 à 0,75 | taux de sélection, TPR, FPR et precision par groupe, avec effectifs |
| Comparer ses gradients intégrés à captum sans précaution | `riemann_trapezoid` de captum avec `n_steps + 1` points : un écart d'un facteur $n/(n+1)$ | comparer les règles `left`, `right` et `midpoint`, identiques aux `riemann_*` de captum au même nombre de points, ou corriger du facteur |
| Un écart sans intervalle | « TPR de 0,50 contre 0,75 » sur 40 positifs | bootstrap dans chaque groupe ; un intervalle pour l'écart lui-même |
| Déclarer un modèle équitable parce qu'il ne voit pas l'attribut sensible | « on a retiré le sexe des entrées, le rapport conclut à la neutralité » sans aucune mesure | mesurer : prédire l'attribut depuis les autres features, réauditer les écarts après réentraînement |
| Exiger tous les critères à la fois | calibration et taux d'erreur égaux avec des taux de base différents | choisir le critère selon les erreurs qui coûtent, l'écrire, chiffrer ce qu'on sacrifie |
| Corriger un groupe et ne plus regarder les autres | seuils par sexe, écart selon l'âge aggravé | réauditer tous les groupes, et leurs croisements, après chaque correction |

</details>

## Liens avec les autres chapitres 🔗

- **Ch. 2 et 3** : ta `bootstrap_ci` et ta `confusion_matrix`, ici groupe par groupe ; la méthode des trapèzes, de l'AUC aux gradients intégrés.
- **Ch. 14, 15, 21 et 28** : permutation et gradient boosting ; FGSM, un autre gradient par rapport à l'entrée ; les hooks de la partie A du ch. 28 deviennent ceux de Grad-CAM.
- **Ch. 23, 29, B1 et MP3** : la fiche modèle et la data card ; le ResNet du B1 (📦 B6.20) ; *Adult* et l'audit du MP3, ici avec intervalles, critères nommés et corrections.
- **B7 et B8** : la surveillance de la dérive (B7.22) prolonge l'audit ; « qui choisit les préférences » du RLHF (B8.10) est une question de biais de labels.
- **Plus tard** : le projet final (PF.9 et PF.12) reprend l'audit et la fiche modèle ; la synthèse CP6 revient sur l'impossibilité.

<details>
<summary>📚 Pour aller plus loin — cinq lectures (≈ 2 min pour choisir)</summary>

- C. Molnar, *[Interpretable Machine Learning](https://christophm.github.io/interpretable-ml-book/)* (livre en ligne, 3ᵉ édition) : modèles interprétables, permutation, PDP, ICE, ALE, LIME, Shapley et SHAP, contrefactuels, chacun avec ses limites ; le meilleur compagnon des sections 206.1 à 206.4.
- S. Lundberg et S.-I. Lee, « [A Unified Approach to Interpreting Model Predictions](https://arxiv.org/abs/1705.07874v2) », NeurIPS 2017 (📄 B6.11), puis la [documentation de shap](https://shap.readthedocs.io/en/latest/) et ses notebooks d'exemples (« An introduction to explainable AI with Shapley values »).
- J. Adebayo et coll., « [Sanity Checks for Saliency Maps](https://arxiv.org/abs/1810.03292v3) », NeurIPS 2018 : court, très visuel, à lire avant de faire confiance à une carte d'attribution (🔬 B6.22).
- S. Barocas, M. Hardt et A. Narayanan, *[Fairness and Machine Learning: Limitations and Opportunities](https://fairmlbook.org/)* (MIT Press, 2023, en accès libre) : les critères de groupe, leurs incompatibilités, la causalité et les limites des corrections techniques ; le chapitre 3 complète 206.9 et 206.10.
- M. Mitchell et coll., « [Model Cards for Model Reporting](https://arxiv.org/abs/1810.03993v2) », FAT* 2019 : les neuf rubriques et deux fiches complètes en exemple, à garder sous la main pour 🛠️ B6.28.

</details>
