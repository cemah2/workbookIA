# B9 · Mesurer sans se mentir : statistiques de l'évaluation — fiche de cours

> **Ce que tu sauras faire.** Dire **de combien** un score de test peut bouger, construire l'**intervalle** de n'importe quelle métrique, **comparer** deux modèles sur les mêmes exemples (bootstrap apparié, McNemar, permutation, t corrigé), calculer **combien d'exemples** il faut pour voir un écart, mener un **A/B test** sans l'arrêter trop tôt, reconnaître les façons involontaires de se mentir et **écrire le résultat** : un tableau avec intervalles, graines et protocole.

| | |
|---|---|
| **Livre** | aucun chapitre : cette fiche est le cours (le livre parle de jeux d'entraînement et de test, jamais d'intervalles ni de tests) |
| **Sections** | 209.1 à 209.7 (209 = bonus B9) |
| **Temps total estimé** | ≈ 14 h : la fiche ≈ 1 h 10 (ses ✋ et ses mini-exemples compris), exercices ≈ 12 h, 18 flashcards ≈ 0,6 h ; parcours rapide ≈ 8,2 h |
| **Prérequis** | ch. 2 (moyenne, écart-type, erreur type, bootstrap, loi normale) · ch. 3 (accuracy, F1, AUC) · ch. 8 (jeux d'entraînement, validation et test, validation croisée, test par permutation sur les désaccords) · ch. 14 et 15 (gradient boosting, forêt aléatoire, `cross_val_score`, validation croisée imbriquée) · ch. 29 (data card, doublons) · MP5 (fiche modèle) |
| **Fichiers du chapitre** | `02_exercices.md` · `03_notebook.ipynb` · `04_indices.md` · `05_solutions.md` et `05_solutions.ipynb` · `06_mes_reponses.md` · `flashcards.csv` |
| **mylearn** | `eval_stats.py` : `bootstrap_ci` et `paired_bootstrap_diff` (B9.13), `mcnemar_test` et `permutation_test` (B9.16), `sample_size_for_gap` (B9.20) ; NumPy et la bibliothèque standard |

**Dans l'ordre 2026** : ce chapitre vient après le bonus B10 (SQL et la table d'entraînement), dont il évalue les modèles, et avant le bonus B1 (le transfer learning) ; il prépare le projet final (son évaluation, PF.8, et sa fiche modèle) et chaque défi 🏆 des chapitres qui suivent : « mon modèle fait mieux » devient une phrase qu'on prouve.

## Feuille de route

**Objectif en une phrase :** savoir ce qu'un score de test permet d'affirmer, et l'écrire honnêtement. **Temps :** ≈ 14 h, soit 5 séances de 2 h 30 à 3 h ; parcours rapide ≈ 8,2 h.

1. ☐ **Lis** 209.1 et 209.2 (réponds à chaque ✋ avant de déplier) → quiz Q1 à Q4, rappel R2 → ✏️ B9.1 et B9.2 → **notebook** parties A et B (B9.11 à B9.15).
2. ☐ **Lis** 209.3 → quiz Q5 et Q6, rappel R1 → ✏️ B9.3 et B9.4, 📄 B9.10 → **notebook** partie C (B9.16 à B9.19).
3. ☐ **Lis** 209.4 et 209.5 → quiz Q7 → ✏️ B9.5, 🧮 B9.7, 🗣️ B9.8 → **notebook** partie D (B9.20 à B9.22).
4. ☐ **Lis** 209.6 et 209.7 → quiz Q8, rappel R3 → ∂ B9.6, ⚖️ B9.9 → **notebook** partie E (B9.23 à B9.26), puis la **partie 0** en fin de notebook : reporte tes réponses courtes.
5. ☐ **Entretien** B9.E1 à B9.E4 à voix haute, une minute chacune.
6. ☐ **Flashcards** : 10 minutes par jour jusqu'à ton prochain défi 🏆.

Si tu bloques : 15 minutes, puis `04_indices.md`. Les encadrés repliés se sautent sans dommage.

<details>
<summary>Quel exercice pour quelle section, et ce que lit chaque parcours</summary>

| Section | Quiz 🧠 et rappels 🔁 | Papier ✏️ ∂ 🧮 et réflexion | Notebook | Entretien 💼 |
|---|---|---|---|---|
| 209.1 Une métrique est une variable aléatoire | Q1, Q2, R2 | B9.1, B9.8 | B9.11, B9.12 | E1 |
| 209.2 Intervalles par bootstrap | Q3, Q4, R2 | B9.2 | B9.12 à B9.15, B9.18, B9.25 | E1, E2 |
| 209.3 Tests | Q5, Q6, R1 | B9.3, B9.4, B9.10 | B9.16 à B9.19 | E2 |
| 209.4 Puissance | Q7 | B9.5, B9.7 | B9.20, B9.21 | E3 |
| 209.5 Le A/B test | Q7 | B9.5, B9.9 | B9.22 | E3 |
| 209.6 Les pièges | Q8, R3 | B9.6, B9.9 | B9.23, B9.26 | E4 |
| 209.7 Rapporter un résultat | | B9.8 | B9.15, B9.24 à B9.26 | E1, E4 |

Tous les parcours lisent la fiche en entier : ses sept sections sont marquées ⏩. **Parcours rapide** : les quiz sauf Q6, les trois rappels, ✏️ B9.1, B9.3 et B9.5, 🧮 B9.7, 🗣️ B9.8, ⚖️ B9.9 ; dans le notebook B9.13, B9.14, B9.16, B9.18, B9.20 et B9.22 à B9.24 ; les quatre entretiens ; le corrigé de ✏️ B9.2 à lire. **Parcours maths** : les quiz Q2 et Q6, les ✏️ B9.1 à B9.5, ∂ B9.6, 🧮 B9.7, 📄 B9.10, puis dans le notebook les trois exercices de ta librairie (B9.13, B9.16, B9.20). **Parcours code** : tout le notebook (B9.11 à B9.26), et les corrigés des ✏️ B9.2 à B9.5 à lire. La liste exacte est dans `docs/PARCOURS.md`.

**Le notebook** utilise California (classée : le prix du district dépasse-t-il la médiane ? ; et le prix lui-même pour la RMSE), Penguins et des données synthétiques pour les simulations, où l'on connaît la vérité. Aucun exercice n'est marqué 🚀 : tout tourne sur CPU en moins de deux minutes par partie. Les codes de la fiche ont été exécutés le 1er décembre 2026 avec les versions du workbook (Python 3.13, NumPy 2.1, SciPy 1.16, scikit-learn 1.6.1), avec **d'autres nombres** que les exercices.

</details>

## Objectifs d'apprentissage

À la fin de ce chapitre, tu sais :
1. **Estimer** la variance d'une métrique et ses sources (graine, découpage, taille du test), et **dire** ce que vaut un écart de 0,5 point.
2. **Construire** un intervalle de confiance par bootstrap pour une métrique quelconque, et un bootstrap **apparié** pour la différence de deux modèles.
3. **Choisir** et **appliquer** un test : permutation appariée, McNemar, t apparié corrigé sur des folds.
4. **Calculer** combien d'exemples il faut pour voir un écart donné, et **dimensionner** un A/B test.
5. **Reconnaître** les pièges de l'évaluation (choisir sur le test, garder le meilleur de vingt, fuite, sur-ajustement au benchmark, arrêt prématuré) et les **corriger**.
6. **Rapporter** un résultat honnête : estimation, intervalle, test, graines, protocole, dans un tableau et une fiche modèle.

> 🎯 **Où tu vas t'en servir**
> - **Mini-projet :** l'évaluation du projet final (PF.8 : intervalle bootstrap et comparaison appariée à la baseline) et la section « Résultats » de sa fiche modèle, comme celle de ton MP5 (📦 B9.24) ; ta `eval_stats.py` en est l'outil.
> - **Entretien :** « votre modèle gagne 0,5 point : vous déployez ? » (💼 B9.E1), « comment comparez-vous deux modèles ? » (B9.E2), « comment menez-vous un A/B test ? » (B9.E3).
> - **Métier :** la première question d'un lead sur un résultat : « sur combien d'exemples, avec quel intervalle, contre quoi ? ».
> - **Ce que tu sauras montrer :** une comparaison de deux modèles écrite avec ta librairie, un intervalle apparié, un test, une phrase de rapport, et un défi réussi sans gonfler le score.
> - **Si tu n'as que 20 minutes ce soir :** ✏️ B9.1, 🧠 B9.Q2 et B9.Q5, les dix premières flashcards.

## L'essentiel en 10 lignes

1. Un score mesuré sur un test est **une variable aléatoire** : une autre graine, un autre découpage, d'autres exemples de test l'auraient changé.
2. Pour une accuracy $\hat p$ sur $n$ exemples, l'**erreur standard** vaut $\sqrt{\hat p(1-\hat p)/n}$ : un à deux points sur quelques centaines d'exemples, un demi-point sur quelques milliers.
3. Le **bootstrap** rééchantillonne les exemples du test avec remise et recalcule la métrique : ses percentiles donnent un intervalle pour **n'importe quelle** métrique (F1, AUC, RMSE…).
4. Deux modèles notés sur les **mêmes** exemples se comparent **apparié** : le même rééchantillon pour les deux. L'intervalle de la différence est bien plus étroit que ce que suggèrent les deux intervalles séparés.
5. **McNemar** ne regarde que les **désaccords** ; le **test par permutation** échange les prédictions des deux modèles sous l'hypothèse nulle ; une **p-valeur** se lit « si rien ne différait, un écart pareil serait-il rare ? ».
6. Les folds d'une validation croisée partagent leurs exemples d'entraînement : un **t apparié naïf** sur des folds, surtout répétés, est trop sûr de lui ; la correction de **Nadeau et Bengio** gonfle sa variance.
7. La **puissance** est la chance de voir un écart réel ; elle dicte la taille du test : diviser l'écart par deux demande **quatre fois** plus d'exemples.
8. Un **A/B test** se prépare : hypothèse, métrique, **métrique de garde**, taille et durée fixées d'avance ; le **regarder chaque jour** et s'arrêter au premier p < 0,05 multiplie les faux gagnants.
9. Les vrais pièges sont dans le **protocole** : choisir sur le test, garder le **meilleur de vingt**, une fuite, un benchmark sur lequel on a trop réglé, des analyses essayées jusqu'à la bonne ; **Bonferroni** ou, mieux, un jeu de validation à part et un test ouvert une fois.
10. Un résultat s'écrit avec son **intervalle**, son **test**, ses **graines** et son **protocole**, dans un tableau et dans la fiche modèle.

![Carte du chapitre : cinq étapes en chaîne (la mesure, l'incertitude, la comparaison, la décision, le rapport) avec leurs sections, les pièges de 209.6 qui guettent chacune, et un exemple de phrase de rapport](figures/carte.png)

*À regarder : chaque étape transforme un nombre en phrase plus prudente ; les pièges, en jaune, menacent toutes les étapes, pas seulement la dernière.*

<details>
<summary>📐 Conventions de la fiche (notations, et ce qui s'écarte du §6)</summary>

$n$ est le nombre d'exemples **du test** (pas de l'entraînement), $\hat p$ une accuracy mesurée et $p$ sa valeur vraie (sur toute la population). Un écart d'accuracy s'écrit en **points** : de 87,0 % à 87,5 %, le gain est de 0,5 point (pas de 0,5 %). A est en général **ton** modèle, B la **baseline** ; une différence s'écrit toujours A − B. En 209.3, $b$ compte les exemples où A a raison et B tort, $c$ l'inverse ; $d_j$ est la différence du fold $j$, $k$ le nombre de folds ; $t$ est la statistique de Student. En 209.4, $\alpha$ est le niveau du test (5 %), $1 - \beta$ sa puissance, $z_q$ le quantile $q$ de la loi normale centrée réduite ($z_{0{,}975} \approx 1{,}96$, $z_{0{,}80} \approx 0{,}84$). Un intervalle « à 95 % » est un intervalle bilatéral de niveau 95 %.

**Écarts au §6** : $p$ désigne une proportion (une accuracy, un taux de conversion), jamais un nombre de features ; $\alpha$ est un niveau de test, jamais un learning rate.

</details>

---

## 209.1 · Une métrique est une variable aléatoire : graines, découpages, taille du test, erreur standard ⏩

### Trois sources de variance

Tu as entraîné un modèle, tu le notes sur ton test : 89,8 %. Ce nombre n'est pas « l'accuracy du modèle » ; c'est **un tirage**. Trois choses auraient pu le changer :

- **la graine** de l'entraînement : un réseau, une forêt aléatoire, un gradient boosting qui tire ses features au hasard ne donnent pas deux fois le même modèle ;
- **le découpage** entre entraînement et test : un autre partage change à la fois ce que le modèle apprend et ce sur quoi on le note ;
- **les exemples du test** eux-mêmes : même avec un modèle figé, d'autres exemples tirés de la même population donneraient un autre score.

Au ch. 8, tu as vu qu'une accuracy n'est pas un nombre exact ; au ch. 2, que l'**erreur type** d'une moyenne vaut $\sigma/\sqrt n$. Ce chapitre en fait une méthode. Sur les modèles tabulaires de la partie III, c'est souvent la troisième source qui domine, et c'est la seule que l'on peut calculer avec **un seul** test ; les deux autres se mesurent en refaisant l'expérience (🔬 B9.11). Sur des réseaux profonds, la graine pèse souvent autant que le test : Bouthillier et coll. (2021) l'ont mesuré sur plusieurs benchmarks, et recommandent de faire varier toutes les sources à la fois.

> ✋ **Arrête-toi — la bonne graine** — Une collègue a lancé son entraînement avec cinq graines et rapporte la meilleure accuracy. Son chiffre est-il une estimation honnête de ce que vaudra le modèle déployé ?
> Écris ta réponse avant de lire la suite.
>
> <details><summary>Réponse</summary>
>
> Non : garder le meilleur de cinq tirages, c'est choisir sur le bruit ; le chiffre est optimiste. On rapporte la moyenne et la dispersion des cinq (209.6, « Le meilleur de vingt »).
>
> </details>

### L'erreur standard d'une accuracy

Une accuracy est une **moyenne** : chaque exemple vaut 1 si le modèle a raison, 0 sinon. Si le modèle a raison avec une probabilité $p$ sur un exemple tiré au hasard, chaque exemple est un tirage de Bernoulli (ch. 2), d'écart-type $\sqrt{p(1-p)}$, et la moyenne de $n$ tirages indépendants a pour écart-type :

![L'intervalle bootstrap d'une accuracy vraie de 0,75, mesurée sur des tests de 40 à 10 240 exemples : le nuage des 1 000 accuracies rééchantillonnées se contracte autour de la vraie valeur, et sa largeur suit la courbe 2 × 1,96 × √(p(1 − p)/n), qui baisse de moitié chaque fois que n est multiplié par quatre](figures/anim_intervalle.gif)

*Regarde le nuage bleu se resserrer et les points orange suivre la courbe tiretée : quatre fois plus d'exemples, un intervalle deux fois plus étroit. — [version fixe](figures/anim_intervalle.png) · [pas à pas](figures/anim_intervalle_pas.png) · à ton rythme dans le notebook (cellule 🎞️)*

$$\operatorname{SE}(\hat p) = \sqrt{\frac{\hat p(1 - \hat p)}{n}}$$

On l'estime en remplaçant $p$ par la valeur mesurée $\hat p$. Comme $\hat p$ suit à peu près une loi normale quand $n$ est grand (le théorème central limite du ch. 2), l'intervalle approché à 95 % est $\hat p \pm 1{,}96\ \operatorname{SE}$, soit « plus ou moins deux erreurs standard ».

> ✋ **Arrête-toi — de tête** — Une accuracy de 80 % mesurée sur 100 exemples : quelle est son erreur standard, en points ?
> Écris ta réponse avant de lire la suite.
>
> <details><summary>Réponse</summary>
>
> $\sqrt{0{,}8 \times 0{,}2 / 100} = \sqrt{0{,}0016} = 0{,}04$, soit 4 points : l'intervalle à 95 % va d'environ 72 à 88 %. Cent exemples ne départagent presque rien.
>
> </details>

Quelques ordres de grandeur, à garder en tête :

| Accuracy | $n = 200$ | $n = 1\ 000$ | $n = 5\ 000$ | $n = 20\ 000$ |
|---|---|---|---|---|
| 70 % | 3,2 points | 1,4 | 0,65 | 0,32 |
| 90 % | 2,1 points | 0,95 | 0,42 | 0,21 |
| 99 % | 0,70 point | 0,31 | 0,14 | 0,07 |

L'erreur standard est la plus grande à $p = 0{,}5$ et diminue près de 0 ou de 1. Mais près des bords, la loi normale devient une mauvaise approximation : avec 199 réussites sur 200, $\hat p \pm 2\ \operatorname{SE}$ dépasserait presque 100 %. Le bootstrap de 209.2, ou un intervalle de Wilson, s'en sortent mieux.

> 🧮 **Rappel maths — pourquoi $\sqrt n$** — La variance d'une somme de $n$ tirages indépendants est la somme de leurs variances : $n \cdot p(1-p)$. La moyenne divise la somme par $n$, donc sa variance par $n^2$ : $p(1-p)/n$. L'écart-type est la racine : $\sqrt{p(1-p)/n}$. D'où la règle : **pour diviser l'incertitude par deux, il faut quatre fois plus d'exemples**, et pour la diviser par dix, cent fois plus.

### Ce que vaut un gain de 0,5 point

Un nouveau modèle fait 0,5 point de mieux que l'ancien. Est-ce réel ? Compare l'écart à l'erreur standard : sur 1 000 exemples à 90 %, l'erreur standard d'**un** modèle vaut 0,95 point ; un écart de 0,5 point en est la moitié, un bruit banal. Sur 20 000 exemples, l'erreur standard tombe à 0,21 point : 0,5 point devient visible. Mais attention : deux modèles notés **sur les mêmes exemples** ne se comparent pas en empilant deux erreurs standard. Leurs erreurs se recouvrent en grande partie, et la bonne mesure est l'incertitude de **leur différence** (209.2 et 209.3), souvent bien plus petite. La règle de pouce sert de premier filtre : un écart inférieur à l'erreur standard d'un modèle ne prouve rien, quel que soit le test.

> ⚠️ **Piège classique — annoncer un gain sans dire sur combien d'exemples** — « +0,5 point » ne veut rien dire sans $n$. Sur un test de 500 exemples, c'est moins d'un exemple sur deux cents, et l'erreur standard dépasse le point. Écris toujours le nombre d'exemples du test à côté du score, et l'intervalle à côté de l'écart.

---

## 209.2 · Intervalles par bootstrap : une métrique quelconque, puis la différence appariée de deux modèles ⏩

### Rééchantillonner les exemples du test

La formule de 209.1 ne vaut que pour une moyenne. Pour un F1, une AUC, une RMSE, une precision à un seuil donné, il n'y a pas de formule simple. Le **bootstrap** (ch. 2) contourne le problème : il fabrique, à partir du seul test qu'on a, des tests « possibles », et regarde comment la métrique varie de l'un à l'autre.

Recette du **bootstrap percentile** pour une métrique $m$ (on garde le modèle **figé** ; seul le test est rééchantillonné) :

1. tirer $n$ indices au hasard **avec remise** parmi les $n$ exemples du test ;
2. calculer $m$ sur ce rééchantillon (la vérité et les prédictions des exemples tirés) ;
3. recommencer $B$ fois (1 000 à 10 000) ;
4. l'intervalle à 95 % va du percentile 2,5 au percentile 97,5 des $B$ valeurs.

L'**estimation** qu'on rapporte reste la métrique calculée sur **tout** le test ; les rééchantillons ne servent qu'à mesurer sa variabilité.

> ✋ **Arrête-toi — avec ou sans remise** — Que donnerait l'étape 1 si l'on tirait les $n$ indices **sans** remise parmi les $n$ exemples ?
> Écris ta réponse avant de lire la suite.
>
> <details><summary>Réponse</summary>
>
> Chaque rééchantillon serait le test entier, dans un autre ordre : la métrique serait toujours la même, et l'intervalle aurait une largeur nulle. C'est la remise qui fait varier la composition du test.
>
> </details>

Ce que le bootstrap mesure, et ce qu'il ne mesure pas : il estime la variabilité due au **tirage des exemples de test**. Il ne dit rien de la graine ou du découpage, puisque le modèle reste le même ; pour ceux-là, on refait l'entraînement (209.7, « Le tableau »). Et le nombre de rééchantillons $B$ ne change que la **précision du calcul** des percentiles : 1 000 suffisent pour un intervalle à 95 %, 10 000 pour un rapport soigné. Ce n'est pas $B$ qui rend un résultat plus sûr, c'est $n$.

### N'importe quelle métrique

Le même code donne l'intervalle de n'importe quelle métrique, du moment qu'elle se recalcule sur un rééchantillon :

<details>
<summary>📚 Pour aller plus loin — le bootstrap percentile en dix lignes, et ce que dit SciPy (≈ 2 min)</summary>

```python
import numpy as np
from sklearn.metrics import roc_auc_score

rng = np.random.default_rng(0)
y = rng.integers(0, 2, 400)                       # an invented test of 400 examples
score = y + rng.normal(0, 1.1, 400)               # the scores of a model
values = []
for _ in range(2000):
    i = rng.integers(0, 400, 400)                  # 400 indices drawn with replacement
    values.append(roc_auc_score(y[i], score[i]))
print(roc_auc_score(y, score), np.percentile(values, [2.5, 97.5]))
# 0.7678… [0.7182… 0.8115…]
```

`scipy.stats.bootstrap((y, score), statistic, paired=True, method="percentile")` donne le même genre d'intervalle ; sa méthode par défaut est **BCa** (*bias-corrected and accelerated*), qui corrige les percentiles du biais et de l'asymétrie de la distribution bootstrap (ch. 2). Pour les métriques usuelles sur quelques milliers d'exemples, percentile et BCa diffèrent de quelques dixièmes de point. Ta librairie écrit le percentile, plus simple et testable au tirage près.

</details>

Deux précautions. Une AUC n'est définie que si le rééchantillon contient les **deux** classes : avec quelques dizaines d'exemples de chaque, le risque est négligeable, mais sur un test de 30 exemples dont 3 positifs, il ne l'est plus. Et les exemples doivent être **indépendants** : si un patient a dix images, ou un client cinq lignes, on rééchantillonne les **patients** ou les **clients**, pas les lignes (le bootstrap par groupes, comme les `GroupKFold` du ch. 8).

### La différence de deux modèles : apparier

Deux modèles A et B sont notés sur les mêmes exemples. Tentation : calculer l'intervalle de chacun et regarder s'ils se chevauchent. C'est une mauvaise idée. Les deux modèles réussissent et ratent en grande partie **les mêmes** exemples (les faciles et les impossibles) : d'un rééchantillon à l'autre, leurs scores montent et descendent **ensemble**, et leur différence varie bien moins que chacun d'eux.

Le **bootstrap apparié** (ch. 8, 🔬 8.26) en tient compte : à chaque rééchantillon, **les mêmes indices** servent aux deux modèles, et l'on garde la différence $m(\text{A}) - m(\text{B})$. Ses percentiles 2,5 et 97,5 donnent l'intervalle de la différence. S'il ne contient pas 0, l'écart est net au niveau 5 %.

> ✋ **Arrête-toi — qui croire ?** — L'accuracy de A a pour intervalle [86 ; 89], celle de B [84 ; 87], et l'intervalle apparié de A − B vaut [0,5 ; 2,4] point. A bat-il B ?
> Écris ta réponse avant de lire la suite.
>
> <details><summary>Réponse</summary>
>
> Oui, au niveau 5 % : c'est l'intervalle de la **différence** qui répond, et il exclut 0. Le chevauchement des deux intervalles séparés ignore que les deux modèles se trompent ensemble.
>
> </details>

![Deux panneaux : à gauche, les intervalles du F1 de deux modèles, qui se chevauchent largement ; à droite, l'intervalle apparié de leur différence, tout entier à droite de 0](figures/anki_intervalles.png)

*À regarder : les deux barres bleues se chevauchent, la barre orange de la différence ne touche pas 0 (un F1 inventé pour la figure).*

> ⚠️ **Piège classique — conclure « pas de différence » parce que deux intervalles se chevauchent** — Deux intervalles à 95 % qui se chevauchent un peu peuvent cacher une différence nette ; seul l'intervalle de la différence (apparié si les exemples sont les mêmes) répond. L'inverse est vrai : deux intervalles disjoints indiquent en général une différence nette.

---

## 209.3 · Tests : permutation, McNemar, t apparié sur des folds et pourquoi les folds ne sont pas indépendants ⏩

### Hypothèse nulle et p-valeur

Un **test** part d'une **hypothèse nulle** $H_0$, « les deux modèles se valent », et calcule la **p-valeur** : la probabilité, **si $H_0$ était vraie**, d'observer un écart au moins aussi extrême que celui mesuré (ch. 8). Une p-valeur petite (moins de 0,05 par convention) rend $H_0$ peu crédible. Elle ne dit **pas** la probabilité que $H_0$ soit vraie, ni la taille de l'écart, ni son importance pratique. Une p-valeur grande ne prouve pas que les modèles se valent : seulement que ces données ne les départagent pas.

Un intervalle et un test se répondent : l'intervalle à 95 % de la différence exclut 0 à peu près quand le test bilatéral donne p < 0,05. L'intervalle dit en plus **de combien**. Dans un rapport, on donne les deux.

### Le test par permutation apparié

Sous $H_0$, sur un exemple donné, la prédiction de A aurait pu être celle de B et inversement. Le **test par permutation apparié** rejoue ce hasard : il échange, exemple par exemple, les prédictions de A et de B à pile ou face, recalcule la différence de métrique, et recommence $n_{\text{perm}}$ fois. La p-valeur est la part des permutations au moins aussi extrêmes que l'écart observé :

$$p = \frac{C + 1}{n_{\text{perm}} + 1}$$

où $C$ compte les permutations telles que $|d^\ast| \ge |d|$ (le $+1$ compte les données observées, l'une des permutations possibles : la p-valeur n'est jamais nulle). L'avantage du test par permutation : il marche pour **toute** métrique, AUC et F1 compris.

### McNemar

Pour l'accuracy de deux classifieurs, seuls comptent les **désaccords** : un exemple que les deux réussissent, ou que les deux ratent, ne dit rien de leur différence. On compte $b$, les exemples où A a raison et B tort, et $c$, l'inverse.

> ✋ **Arrête-toi — ce qui compte** — Sur 1 000 exemples, A et B ont raison ensemble sur 904, tort ensemble sur 80, A seul a raison sur 12, B seul sur 4. Combien d'exemples entrent dans le test de McNemar ?
> Écris ta réponse avant de lire la suite.
>
> <details><summary>Réponse</summary>
>
> 16 : les 12 + 4 désaccords. Les 984 autres exemples sont les mêmes pour A et pour B.
>
> </details>

Sous $H_0$, chacun des $b + c$ désaccords est gagné par A ou par B à pile ou face : $b$ suit une loi binomiale $\operatorname{Bin}(b + c, \frac12)$. Deux versions :

- le **test exact**, pour peu de désaccords (moins de 25, par convention) : $p = \min\big(1,\ 2 \cdot P(\operatorname{Bin}(b+c, \tfrac12) \le \min(b, c))\big)$ ;
- le **test du χ² corrigé**, pour beaucoup de désaccords :

$$\chi^2 = \frac{(|b - c| - 1)^2}{b + c}$$

comparé à une loi du χ² à un degré de liberté (le carré d'une normale centrée réduite : $p = P(|Z| > \sqrt{\chi^2})$). Le « − 1 », la **correction de continuité**, compense l'approximation d'une loi discrète par une loi continue. Sur l'exemple de l'arrêt ci-dessus ($b = 12$, $c = 4$, 16 désaccords), le test exact donne $p = 2 \times P(\operatorname{Bin}(16, \tfrac12) \le 4) \approx 0{,}077$ : pas assez pour conclure, alors que A a gagné trois désaccords sur quatre.

> 🧮 **Rappel maths — la loi binomiale à pile ou face** — $P(\operatorname{Bin}(m, \tfrac12) = k) = \binom{m}{k}/2^m$ : le nombre de façons de choisir les $k$ désaccords gagnés par A, sur les $2^m$ issues équiprobables. Pour $m = 5$ : $P(\le 1) = (1 + 5)/32 = 0{,}1875$. `math.comb(m, k)` calcule $\binom{m}{k}$ ; `scipy.stats.binomtest(k, m, 0.5)` donne la p-valeur exacte.

À écart d'accuracy égal, McNemar est d'autant plus net que les désaccords sont **rares** : peu de désaccords, presque tous gagnés par le même modèle, c'est une différence franche ; beaucoup de désaccords partagés presque moitié-moitié, c'est deux modèles qui se trompent différemment autant l'un que l'autre. Quand les désaccords sont très peu nombreux (moins d'une dizaine), méfie-toi aussi du bootstrap apparié, qui ne voit que ces quelques exemples : le test exact est alors la référence (🐛 B9.18).

<details>
<summary>📚 Pour aller plus loin — McNemar dans statsmodels (≈ 1 min)</summary>

`statsmodels.stats.contingency_tables.mcnemar([[n11, b], [c, n00]], exact=True)` prend la table 2 × 2 (les accords sur la diagonale) ; `exact=False, correction=True` donne le χ² corrigé de cette fiche. statsmodels est préinstallé sur Colab (0.15.0 en novembre 2026) mais absent de `requirements.txt` : ta librairie et `scipy.stats` suffisent, et les tests de `eval_stats.py` le comparent à statsmodels quand il est là.

</details>

### Le t apparié sur des folds, et sa correction

Avec peu de données, on compare souvent deux modèles par validation croisée : sur chaque fold $j$, la différence $d_j$ des deux scores, puis un **t apparié** :

$$t = \frac{\bar d}{s/\sqrt k}$$

où $\bar d$ et $s$ sont la moyenne et l'écart-type corrigé des $k$ différences, comparé à une loi de Student à $k - 1$ degrés de liberté. Ce test suppose les $d_j$ **indépendants**. Ils ne le sont pas :

![Une validation croisée à 5 folds : les cinq jeux de test, en orange, sont disjoints, mais deux jeux d'entraînement quelconques, en bleu, partagent les trois quarts de leurs exemples](figures/folds.png)

*À regarder : les cases bleues de deux lignes quelconques se recouvrent presque entièrement ; les scores des tours ne sont pas des tirages indépendants.*

> ✋ **Arrête-toi — dix folds** — Dans une validation croisée à 10 folds, chaque jeu d'entraînement contient 90 % des données. Quelle part des données deux jeux d'entraînement ont-ils en commun ?
> Écris ta réponse avant de lire la suite.
>
> <details><summary>Réponse</summary>
>
> 80 % : tout sauf leurs deux folds de test. Les deux modèles ont presque tout vu en commun ; leurs scores sont corrélés.
>
> </details>

Les jeux d'entraînement se recouvrent, et quand on **répète** la validation croisée (10 × 10 folds), chaque exemple sert dix fois de test : on obtient 100 différences, mais pas 100 informations. Le t naïf, qui divise $s$ par $\sqrt{100}$, devient très sûr de lui et conclut à des écarts qui n'existent pas (🔬 B9.19 le mesure). **Nadeau et Bengio** (2003) proposent de gonfler la variance pour tenir compte du recouvrement :

$$t = \frac{\bar d}{\sqrt{\left(\frac1k + \frac{n_{\text{test}}}{n_{\text{train}}}\right) s^2}}$$

avec $n_{\text{test}}/n_{\text{train}} = 1/9$ pour 10 folds. C'est une approximation, mais elle ramène le taux de faux positifs près du niveau annoncé. **Dietterich** (1998, 📄 B9.10) recommandait déjà McNemar quand on peut n'entraîner qu'une fois, et un test « 5 × 2 » sinon.

> 🧮 **Rappel outil — la loi de Student** — Quand on divise une moyenne par un écart-type **estimé** sur $k$ valeurs, le rapport suit une loi de Student à $k - 1$ degrés de liberté, un peu plus large que la normale : son quantile à 97,5 % vaut 2,262 pour 9 degrés de liberté (contre 1,96 pour la normale). `scipy.stats.t.sf(abs(t), k - 1) * 2` donne la p-valeur bilatérale ; `scipy.stats.ttest_1samp(d, 0)` fait tout le calcul naïf.

> ⚠️ **Piège classique — diviser par √k l'écart-type des folds** — L'écart-type des scores de folds divisé par $\sqrt k$ n'est pas l'erreur standard de leur moyenne : les folds partagent leurs exemples d'entraînement. Rapporte l'écart-type des folds tel quel (la dispersion), et pour un test, la correction de Nadeau et Bengio ou McNemar sur un test à part.

---

## 209.4 · Puissance : combien d'exemples pour voir un écart donné ⏩

### Les deux erreurs

Un test peut se tromper de deux façons. L'**erreur de type I** (un faux positif) : conclure à un écart qui n'existe pas ; le niveau $\alpha$ (5 %) en fixe la probabilité quand $H_0$ est vraie. L'**erreur de type II** (un faux négatif) : ne pas voir un écart réel ; sa probabilité s'écrit $\beta$, et la **puissance** du test vaut $1 - \beta$, la chance de voir l'écart quand il existe.

La puissance dépend de trois choses : la taille de l'**écart vrai** (un grand écart se voit facilement), le **nombre d'exemples** (plus il y en a, plus l'erreur standard est petite) et le **niveau** (un $\alpha$ plus sévère demande plus de preuves). Un test peu puissant qui ne voit rien n'a **rien prouvé** : « p > 0,05 » sur 200 exemples ne dit pas que deux modèles se valent.

![Trois courbes de puissance d'un test bilatéral à 5 % pour une accuracy de 0,70 : un écart vrai de 4 points est vu avec 80 % de chances vers 2 000 exemples par groupe, 2 points vers 8 000, 1 point vers 33 000](figures/puissance.png)

*À regarder : chaque fois que l'écart vrai est divisé par deux, la courbe se décale d'un facteur quatre vers la droite.*

### Combien d'exemples

Pour comparer deux proportions $p_1$ et $p_2 = p_1 + \text{écart}$ mesurées sur deux groupes **indépendants** de $n$ exemples chacun (un A/B test), avec un test bilatéral de niveau $\alpha$ et une puissance $1 - \beta$ :

$$n = \frac{\left(z_{1-\alpha/2}\sqrt{2\bar p\bar q} + z_{1-\beta}\sqrt{p_1q_1 + p_2q_2}\right)^2}{(p_2 - p_1)^2}, \quad \bar p = \frac{p_1 + p_2}{2},\ q = 1 - p$$

arrondi à l'entier supérieur, **par groupe**. La règle de pouce qui en sort, pour 5 % et 80 % : $n \approx 16 \cdot p(1-p)/\text{écart}^2$.

> ✋ **Arrête-toi — un écart deux fois plus petit** — Il te faut 1 500 exemples par groupe pour voir 4 points d'écart. Combien en faut-il, à peu près, pour 2 points ?
> Écris ta réponse avant de lire la suite.
>
> <details><summary>Réponse</summary>
>
> Environ 6 000 : l'écart est au carré au dénominateur, donc diviser l'écart par deux multiplie $n$ par quatre.
>
> </details>

Pour deux modèles notés sur le **même** test, la formule est trop pessimiste : la comparaison appariée ne paie que pour les désaccords. Si les deux modèles sont en désaccord sur une part $r$ des exemples, l'erreur standard de la différence vaut à peu près $\sqrt{r/n}$, et l'on voit un écart $\delta$ avec 80 % de chances quand $n \approx 7{,}85 \cdot r/\delta^2$ (le calcul est dans 🧮 B9.7). Avec 5 % de désaccords, un point d'écart demande environ 4 000 exemples ; deux groupes indépendants à 90 % d'accuracy en demanderaient près de 15 000 chacun.

---

## 209.5 · Le A/B test en ligne : hypothèse, taille, durée, arrêt prématuré, métrique de garde ⏩

### Le protocole

Un **A/B test** compare deux versions d'un produit (deux modèles de recommandation, deux seuils de détection) sur de **vrais utilisateurs**, répartis au hasard entre A et B. C'est la seule façon de mesurer l'effet d'un modèle sur ce qui compte vraiment (les achats, les clics, les désabonnements), que le test hors ligne ne voit pas. Il se prépare **avant** de le lancer, par écrit :

1. **l'hypothèse** : « le nouveau modèle augmente le taux de conversion » ;
2. **la métrique principale** (une seule) et le **plus petit écart qui compte** pour l'entreprise ;
3. les **métriques de garde** : ce qui ne doit pas se dégrader ;
4. la **taille** par groupe (209.4) et la **durée**, arrondie à un nombre entier de semaines, parce que les utilisateurs du lundi ne sont pas ceux du samedi ;
5. l'**analyse** : quel test, quel niveau, quand.

La répartition se fait par utilisateur (pas par visite : un même client verrait A puis B), et l'on vérifie qu'elle est équilibrée : un groupe B qui reçoit 52 % des utilisateurs au lieu de 50 % signale un bug de répartition, et rend le test suspect.

### Regarder trop tôt

Le piège le plus courant : regarder les résultats chaque jour et s'arrêter dès que p < 0,05. Chaque coup d'œil est une **nouvelle chance** de franchir le seuil par hasard ; le niveau annoncé, 5 %, ne vaut que pour **un** regard, au moment fixé d'avance. Un **A/A test** (une version comparée à elle-même) le montre : il ne devrait déclarer un gagnant que 5 fois sur 100. Ce qu'il fait quand on le regarde chaque soir, tu le mesureras (🔮 B9.22).

<details>
<summary>🕰️ Mise à jour (2026) — regarder en cours de route sans tricher</summary>

> 🕰️ **Mise à jour (2026) — tests séquentiels et réduction de variance** — **En 2018 :** on enseignait le test à taille fixe, regardé une fois. · **Aujourd'hui :** les plateformes d'expérimentation affichent des p-valeurs « toujours valides » (*always-valid*), qu'on peut consulter à tout moment sans gonfler les faux positifs (Johari et coll., 2017), et réduisent la variance avec la valeur de la métrique avant l'expérience (CUPED, Deng et coll., 2013). · **Faut-il quand même l'apprendre ?** Oui : ces méthodes corrigent le regard continu, elles ne remplacent ni la taille ni le protocole écrits d'avance. · *Sources :* [R. Johari et coll., « Peeking at A/B Tests », KDD 2017](https://arxiv.org/abs/1512.04922) ; [A. Deng et coll., « Improving the Sensitivity of Online Controlled Experiments by Utilizing Pre-Experiment Data », WSDM 2013](https://dl.acm.org/doi/10.1145/2433396.2433413).

</details>

### La métrique de garde

Un modèle de recommandation peut augmenter les clics en proposant des contenus plus racoleurs, et faire fuir les abonnés trois mois plus tard ; un modèle plus gros peut gagner un point de pertinence et doubler la latence. Les **métriques de garde** (*guardrail metrics*) protègent contre ces victoires à la Pyrrhus : latence, taux d'erreur, désabonnements, plaintes, équité entre groupes (B6). On fixe d'avance la dégradation tolérée ; si une garde se dégrade au-delà, on ne déploie pas, quel que soit le gain principal.

> ✋ **Arrête-toi — une victoire chère** — Le A/B test d'un nouveau classement montre +3 % de clics (p = 0,001) et +40 % de latence au 95ᵉ centile, la garde fixée étant +10 %. Tu déploies ?
> Écris ta réponse avant de lire la suite.
>
> <details><summary>Réponse</summary>
>
> Non : une garde dépasse sa limite fixée d'avance. On cherche d'abord à réduire la latence (un modèle plus léger, du cache), puis on relance le test.
>
> </details>

![Un A/B test de gauche à droite : le plan écrit avant de lancer, 40 utilisateurs répartis au hasard entre A et B, deux semaines entières, une seule analyse à la date fixée, puis la décision sur la métrique principale et les métriques de garde](figures/ab_test.png)

*À regarder : le trait pointillé. Tout ce qui est à sa gauche se décide avant de voir un résultat ; la décision, à droite, pose deux questions et pas une.*

---

## 209.6 · Les pièges : le jeu qui a servi à choisir, le meilleur de vingt, la fuite, le benchmark, le p-hacking ⏩

### Le jeu qui a servi à choisir

Un score n'est une estimation honnête que sur des exemples qui **n'ont servi à aucune décision**. Si tu as choisi les hyperparamètres, le seuil, les features ou le modèle en regardant le test, son score est celui du **gagnant d'une sélection** : il est optimiste (ch. 8 et ch. 15, où le `best_score_` de `GridSearchCV` l'était déjà). D'où les trois jeux : l'entraînement pour ajuster, la validation (ou la validation croisée) pour choisir, le test pour mesurer **une fois** ce qui a été choisi.

### Le meilleur de vingt

Même sans test réutilisé, choisir le meilleur de plusieurs candidats gonfle son score. Prends vingt modèles qui valent **exactement** autant, note-les sur la même validation, garde le meilleur :

![Vingt modèles de même valeur vraie (0,593), notés sur 250 exemples de validation, apparaissent un à un ; le meilleur, à 0,636, est repéré en orange ; revu sur 20 000 exemples neufs, il retombe à 0,586, au niveau des autres](figures/anim_vingt_modeles.gif)

*Regarde la barre orange du meilleur monter au-dessus de la ligne tiretée, puis sa version hachurée, sur des exemples neufs, retomber sur la valeur commune. — [version fixe](figures/anim_vingt_modeles.png) · [pas à pas](figures/anim_vingt_modeles_pas.png) · à ton rythme dans le notebook (cellule 🎞️)*

Le maximum de vingt mesures bruitées dépasse leur valeur commune de près de deux erreurs standard (∂ B9.6) : sur 250 exemples, plusieurs points. Plus on essaie de candidats, plus le gagnant paraît bon ; c'est le **biais de sélection**, ou la malédiction du gagnant. Le remède : un test à part, jamais vu pendant le choix, qui note **le gagnant seul** (🔬 B9.23).

La même logique vaut pour les tests. Faire vingt comparaisons au niveau 5 % quand rien ne diffère donne au moins un « gagnant » avec une probabilité $1 - 0{,}95^{20} \approx 64$ %. La **correction de Bonferroni** exige $p < \alpha/m$ pour chacune des $m$ comparaisons : la probabilité d'au moins un faux positif reste alors sous $\alpha$. Elle est simple et prudente, parfois trop (elle perd de la puissance quand les tests sont nombreux) ; mieux vaut encore **réduire** le nombre de comparaisons, ou les confirmer sur un test à part.

> ✋ **Arrête-toi — dix variantes** — Tu compares dix variantes d'un modèle à la baseline et tu veux garder une probabilité de 5 % au plus d'annoncer à tort au moins un gagnant. Quel seuil de p-valeur appliques-tu à chaque comparaison ?
> Écris ta réponse avant de lire la suite.
>
> <details><summary>Réponse</summary>
>
> $0{,}05/10 = 0{,}005$ (Bonferroni) : la somme des dix risques reste sous 5 %.
>
> </details>

### Fuite, benchmark, p-hacking

- **La fuite** : une information du test passe dans l'entraînement (une normalisation calculée sur toutes les données, des doublons entre les jeux, une feature qui contient la réponse ; ch. 8, 12 et 29). Aucun intervalle ne la voit : il mesure le hasard, pas une erreur de protocole. Elle se chasse dans le code et dans la data card.
- **Le sur-ajustement au benchmark** : à force de régler des modèles sur le même test public, une communauté entière choisit sur lui. Quand [Recht et coll. (2019)](https://arxiv.org/abs/1902.10811) ont refait un test d'ImageNet en suivant le protocole d'origine, les accuracies ont baissé de 11 à 14 points, le classement des modèles restant à peu près le même. Pour les LLM s'ajoute la **contamination** : le test était dans les données d'entraînement (ch. 8).
- **Le p-hacking involontaire** : essayer plusieurs prétraitements, plusieurs métriques, plusieurs sous-groupes, plusieurs façons de traiter les valeurs aberrantes, et rapporter celle qui donne p < 0,05. Personne n'a triché, et pourtant le résultat ne vaut rien : c'est le meilleur de vingt, en plus discret. Le remède est de **fixer le protocole avant de regarder** (la métrique, le test, les sous-groupes) et de dire combien d'analyses ont été essayées.

> ⚠️ **Piège classique — « on n'a regardé le test qu'une fois » … à chaque itération** — Ouvrir le test « juste pour voir » après chaque modification, puis garder la version qui y fait le mieux, c'est choisir sur le test. Un test se scelle (le projet final le fait par un journal, B9.26 par une fonction qui refuse la seconde ouverture).

---

## 209.7 · Rapporter un résultat : tableau avec intervalles, graines, protocole, fiche modèle ⏩

### Le tableau

Un résultat honnête répond d'avance aux questions d'un relecteur : **sur quoi** (le test, sa taille, comment il a été tiré), **combien** (l'estimation et son intervalle), **contre quoi** (la baseline, et l'intervalle de la différence), **avec quelle confiance** (le test et sa p-valeur), **avec quelle stabilité** (plusieurs graines), et **dans quelles limites**. Un modèle de tableau :

| | Modèle | Baseline | Différence (appariée) |
|---|---|---|---|
| accuracy (IC 95 %) | 91,4 % [90,2 ; 92,5] | 90,1 % [88,8 ; 91,3] | +1,3 point [0,4 ; 2,2] |
| AUC (IC 95 %) | 0,962 [0,955 ; 0,969] | 0,951 [0,943 ; 0,959] | +0,011 [0,005 ; 0,017] |
| 5 graines (moyenne ± écart-type) | 91,2 % ± 0,3 | — | — |

*(Nombres inventés pour l'exemple.)* Sous le tableau : « test de 2 400 exemples, tirés au hasard et ouverts une fois après le choix du modèle ; intervalles par bootstrap percentile (2 000 rééchantillons, appariés pour la différence) ; McNemar exact sur les 148 désaccords : p = 0,004 ».

> ✋ **Arrête-toi — la phrase qui manque** — « Notre modèle atteint 93,1 % d'accuracy. » Que demande un relecteur avant de croire cette phrase ?
> Écris ta réponse avant de lire la suite.
>
> <details><summary>Réponse</summary>
>
> Sur combien d'exemples et quel test, avec quel intervalle, contre quelle baseline, sur combien de graines, et si le test a servi à choisir quoi que ce soit.
>
> </details>

### La phrase

Une phrase de rapport tient en une ligne : « A bat B de 1,3 point d'accuracy, IC 95 % [0,4 ; 2,2] (bootstrap apparié, 2 400 exemples de test), McNemar p = 0,004 ; résultat stable sur 5 graines ». Si l'intervalle contient 0, la phrase honnête n'est pas « A et B se valent », mais « l'écart mesuré, +0,4 point [−0,5 ; 1,3], ne permet pas de les départager ; pour voir un point d'écart avec 80 % de chances, il faudrait environ $N$ exemples ». Écrire l'intervalle évite les deux fautes symétriques : vendre un bruit, et enterrer un effet qu'on n'avait pas les moyens de voir.

<details>
<summary>🕰️ Mise à jour (2026) — rapporter la variance est devenu la norme</summary>

> 🕰️ **Mise à jour (2026) — barres d'erreur et graines** — **En 2018 :** beaucoup d'articles rapportaient un score unique, d'une seule graine. · **Aujourd'hui :** la liste de vérifications de NeurIPS demande depuis 2021 si l'on a rapporté des barres d'erreur (par exemple sur plusieurs graines), des intervalles de confiance ou des tests de significativité, et Bouthillier et coll. (2021) ont montré que la variance des benchmarks change souvent leurs classements. · **Faut-il quand même l'apprendre ?** Oui : un recruteur ou un relecteur pose la question en premier. · *Sources :* [NeurIPS 2022 Paper Checklist Guidelines](https://neurips.cc/Conferences/2022/PaperInformation/PaperChecklist) ; [X. Bouthillier et coll., « Accounting for Variance in Machine Learning Benchmarks », MLSys 2021](https://arxiv.org/abs/2103.03098).

</details>

### Dans la fiche modèle et le projet final

La fiche modèle de ton MP5 avait une section « Résultats » : elle reçoit désormais ce tableau, le protocole et les limites (📦 B9.24 en écrit une). Le projet final (PF.8) exige un intervalle bootstrap et une comparaison appariée à la baseline, avec un critère de succès fixé avant d'ouvrir le test ; ta `eval_stats.py` en est l'outil, et le défi 🏆 B9.26 la répétition générale.

### Tester le code qui mesure

Le code statistique se trompe sans bruit : un intervalle à 90 % au lieu de 95 %, un rééchantillonnage sans remise, un test unilatéral au lieu de bilatéral donnent des nombres plausibles. On le teste par ses **propriétés** sur des données simulées où l'on connaît la vérité : un intervalle à 95 % doit contenir la vraie valeur environ 95 fois sur 100 (sa **couverture**, ch. 2), un test au niveau 5 % ne doit rejeter que 5 % des fois quand rien ne diffère. Une graine fixe rend le test reproductible ; la tolérance se calcule (sur 200 simulations, la part de succès a un écart-type de 1,5 point autour de 95 %) ; et un bon test attrape des **mutants**, des versions volontairement fausses (🛠️ B9.25).

---

## Les pièges classiques ⚠️ (récapitulatif)

<details>
<summary>Le tableau des pièges (≈ 2 min)</summary>

| Piège | Exemple | Ce qu'il faut faire |
|---|---|---|
| Un score sans taille de test | « 92 % » sur 150 exemples | écrire $n$ et l'intervalle ; erreur standard de tête avant de conclure |
| Comparer deux intervalles séparés | « ils se chevauchent, donc pas de différence » | l'intervalle de la différence, apparié si les exemples sont les mêmes |
| Croire que plus de rééchantillons resserrent l'intervalle | 10 000 rééchantillons « pour être plus précis » | seul $n$ resserre ; $B$ ne règle que la précision du calcul |
| Lire une p-valeur comme une probabilité de $H_0$ | « p = 0,03, donc 97 % de chances que A soit meilleur » | « si A et B se valaient, un tel écart serait rare » ; donner l'intervalle |
| Conclure « équivalents » sur p > 0,05 | 300 exemples, p = 0,4 | dire que le test n'a pas la puissance, chiffrer l'écart détectable |
| t naïf sur des folds (répétés) | 10 × 10 folds, $s/\sqrt{100}$ | McNemar sur un test à part, ou t corrigé de Nadeau et Bengio |
| Rapporter la meilleure graine | « meilleur run : 93,4 % » | moyenne et écart-type de plusieurs graines |
| Garder le meilleur de vingt | le gagnant de la validation annoncé avec son score de validation | un test à part pour le gagnant ; Bonferroni pour une famille de tests |
| Arrêter un A/B test au premier p < 0,05 | regard quotidien, arrêt au jour 4 | taille et durée fixées d'avance, ou un test séquentiel |
| Oublier les métriques de garde | +3 % de clics, +40 % de latence | gardes et tolérances écrites avant le test |
| Rééchantillonner des lignes dépendantes | dix images par patient, bootstrap par image | rééchantillonner les patients (les groupes) |
| Une fuite qu'aucun intervalle ne voit | normalisation calculée sur tout le dataset | chercher la fuite dans le protocole, pas dans les statistiques |

</details>

<details>
<summary>🔗 Liens avec les autres chapitres</summary>

- **Ch. 2** : l'erreur type, le bootstrap, la couverture d'un intervalle et ta `stats.bootstrap_ci`, ici appliqués à une métrique et à une différence.
- **Ch. 3** : accuracy, F1, ROC-AUC, dont on construit ici les intervalles.
- **Ch. 8** : les trois jeux, la validation croisée, le premier test par permutation sur les désaccords et le premier bootstrap apparié (🔬 8.26) ; ce chapitre en fait une librairie.
- **Ch. 14 et 15** : les modèles comparés (gradient boosting, forêt aléatoire) et le score optimiste de `GridSearchCV`.
- **Ch. 29 et MP5** : la data card (doublons, fuites) et la fiche modèle, qui reçoit le tableau de 209.7.
- **Plus tard** : B6 met des intervalles sur ses indicateurs d'équité ; B7 rapporte une accuracy sur plusieurs graines ; B11 évalue des grands modèles de langue avec ces outils ; le projet final (PF.8) les exige.

</details>

<details>
<summary>📚 Pour aller plus loin — cinq lectures</summary>

- T. G. Dietterich, « [Approximate Statistical Tests for Comparing Supervised Classification Learning Algorithms](https://doi.org/10.1162/089976698300017197) », *Neural Computation* 10 (7), 1998 (📄 B9.10) : McNemar, le t sur des rééchantillonnages, le 5 × 2 ; l'article qui a fixé les habitudes.
- C. Nadeau et Y. Bengio, « [Inference for the Generalization Error](https://mlanthology.org/mlj/2003/nadeau2003mlj-inference) », *Machine Learning* 52, 2003 : la correction du t pour des jeux d'entraînement qui se recouvrent.
- B. Efron et R. Tibshirani, *An Introduction to the Bootstrap*, Chapman & Hall, 1993 : le livre de référence, chapitres 1 à 6 et 13.
- R. Kohavi, D. Tang et Y. Xu, *[Trustworthy Online Controlled Experiments](https://experimentguide.com/)*, Cambridge University Press, 2020 : le guide pratique des A/B tests, par ceux qui en ont mené des milliers.
- X. Bouthillier et coll., « [Accounting for Variance in Machine Learning Benchmarks](https://arxiv.org/abs/2103.03098) », MLSys 2021 : combien chaque source de variance pèse, et comment la rapporter.

</details>
