# 8 · Entraînement et test — fiche de cours

> **Ce que tu sauras faire.** Répondre à la question la plus importante du métier, « ce modèle a-t-il vraiment appris ? », avec un protocole honnête : découper des données en entraînement, validation et test, écrire toi-même la validation croisée (simple et stratifiée), reconnaître une fuite de données dans un protocole ou dans du code, chiffrer l'incertitude d'un score et dire si un modèle en bat vraiment un autre.

| | |
|---|---|
| **Livre** | vol. 1, ch. 8 « Training and Testing », p. 310-336 (§8.1 à §8.6) ; annexe repliée en fin de fiche |
| **Temps total estimé** | ≈ 15 h : la fiche ≈ 1 h 05 (ses ✋ et ses mini-exemples compris), exercices ≈ 13 h, 19 flashcards ≈ 0,6 h ; lecture d'origine facultative (annexe en fin de fiche) |
| **Prérequis** | 0A (classes Python, `rng.permutation`, pytest) · 0B (polynômes, sommes) · ch. 1 (généralisation, hyperparamètre, apprentissage supervisé) · ch. 2 (moyenne, écart-type, loi de Bernoulli, tirage sans remise, bootstrap, erreur type) · ch. 3 (accuracy, matrice de confusion) · ch. 5 (descente de gradient) · ch. 7 (centroïde le plus proche, plus proche voisin, seuil de moindre coût) |
| **Fichiers du chapitre** | `02_exercices.md` (quiz, rappels, papier, réflexion, entretien) · `03_notebook.ipynb` · `04_indices.md` · `05_solutions.md` et `05_solutions.ipynb` · `06_mes_reponses.md` · `flashcards.csv` |
| **mylearn** | `model_selection.py` : `train_test_split` (8.13), `kfold_indices` (8.14), `stratified_kfold_indices` (8.21), `clone` et `cross_val_score` (8.22). Tous les chapitres suivants évaluent leurs modèles avec ces fonctions ; le MP2 utilise `kfold_indices` et `clone` |

## Feuille de route

**Objectif en une phrase :** mesurer honnêtement ce que vaut un modèle sur des données qu'il n'a jamais vues, et savoir quand un score ment. **Temps :** ≈ 15 h, soit 6 séances de 2 h 30 ; parcours rapide ≈ 10 h.

1. ☐ **Lis** §8.1 et §8.2 → quiz Q1, Q2, rappel R2 → **notebook** 8.11 puis le 🔮 8.12, **avant** §8.2.1 → **lis** §8.2.1 et §8.3 → quiz Q3 à Q6 → papier ✏️ 8.1 a) et b), 8.3 → notebook, fin de la partie A (8.13 à 8.15).
2. ☐ **Lis** §8.4 → quiz Q7 et Q8, rappels R1 et R3 → papier ✏️ 8.1 c) à e), 8.2, ∂ 8.6, oral 🗣️ 8.7 → notebook partie B (8.16 à 8.20 ; le 🔮 8.17, puis l'optimisme à manipuler).
3. ☐ **Lis** §8.5 → quiz Q9 et Q10 → papier ✏️ 8.1 f) à i), 8.5, 📈 8.8, cas ⚖️ 8.9, lecture 📄 8.10 → notebook partie C (8.21 à 8.23).
4. ☐ **Lis** §8.6 → quiz Q11 → papier ✏️ 8.4 → notebook partie D (8.28 facultatif, puis 8.24 à 8.27).
5. ☐ **Partie 0** du notebook (en fin de notebook) : reporte tes réponses courtes, puis compare avec `05_solutions.md`.
6. ☐ **Entretien** 8.E1 à 8.E5 à voix haute, puis les **flashcards** (10 min par jour jusqu'au ch. 9).

Si tu bloques : règle des 15 minutes, puis `04_indices.md`, un niveau à la fois. Les encadrés repliés (« 📚 Pour aller plus loin », sources des 🕰️) sont facultatifs.

<details>
<summary>Quel exercice pour quelle section (tableau de correspondance)</summary>

| Section | Quiz 🧠 et rappels 🔁 | Papier ✏️ ∂ et réflexion | Notebook | Entretien 💼 |
|---|---|---|---|---|
| 8.1 et 8.2 La boucle d'entraînement | Q1, Q2, R2 | | 8.16 | |
| 8.2.1 Le score d'entraînement trompe | Q3, Q4 | 8.9 | 8.12 | E4 |
| 8.3 Le jeu de test et les fuites | Q5, Q6 | 8.1, 8.3, 8.4, 8.7, 8.10 | 8.11, 8.13, 8.20, 8.24, 8.25, 8.28 (facultatif) | E1, E4 |
| 8.4 Le jeu de validation | Q7, Q8, R1, R3 | 8.1, 8.2, 8.6 | 8.17, 8.18, 8.27 | E1 |
| 8.5 La validation croisée, données dépendantes | Q9, Q10 | 8.1, 8.5, 8.8 | 8.14, 8.15, 8.19, 8.21 à 8.23, 8.25 | E3, E5 |
| 8.6 Utiliser les résultats du test | Q11 | 8.2, 8.4, 8.8 | 8.26, 8.27 | E2 |

</details>

<details>
<summary>Lire les formules</summary>

$n$ est le nombre d'échantillons ; $n_{\text{train}}$, $n_{\text{val}}$ et $n_{\text{test}}$ les tailles des trois jeux ; $t$ la part du test (`test_size`). $k$ est le nombre de folds de la validation croisée (ce n'est plus le $k$ de k-means du ch. 7) ; $s_j$ le score obtenu sur le fold $j$, $\bar{s}$ leur moyenne. $p$ désigne l'accuracy réelle d'un modèle et $\hat{p}$ celle qu'on mesure sur un jeu fini. $\lceil x \rceil$ est l'arrondi à l'entier supérieur (*ceil*) et $\lfloor x \rfloor$ la partie entière (*floor*).

</details>

## Objectifs d'apprentissage

À la fin du chapitre, tu sais :
- **décrire** la boucle d'entraînement (prédiction, comparaison, mise à jour, epochs) et le rôle de chaque jeu (entraînement, validation, test) ;
- **découper** des données en entraînement, validation et test, avec ou sans stratification, et **calculer** les tailles obtenues ;
- **implémenter** `train_test_split`, la k-fold simple et stratifiée, `clone` et `cross_val_score`, et les **vérifier** contre scikit-learn ;
- **détecter** et **corriger** une fuite de données : prétraitement, sélection de features, choix fait sur le test, doublons, groupes, features connues après coup ;
- **chiffrer** l'incertitude d'un score (erreur type, dispersion des folds) et le biais d'optimisme d'une sélection ;
- **choisir** le schéma de validation adapté aux données : hold-out, k-fold, groupes, séries temporelles.

> 🎯 **Où tu vas t'en servir**
> - **Mini-projet :** le MP2 (prix des logements de Californie) est ce chapitre appliqué de bout en bout : ton `kfold_indices` (8.14) et ton `clone` (8.22) y choisissent le degré et α ; le jeu de test y est tiré dès MP2.1, gelé dans un coffre et ouvert une seule fois, en MP2.6.
> - **Entretien :** « pourquoi trois jeux ? » (💼 8.E1), « B bat-il vraiment A ? » (8.E2), « 99 % en test, échec en production : vos hypothèses ? » (8.E4).
> - **Métier :** la première question d'un lead data devant un modèle : « comment as-tu découpé ? » ; le protocole passe avant le score.
> - **Ce que tu sauras montrer :** `mylearn.model_selection`, une validation croisée stratifiée écrite à la main et identique à scikit-learn fold par fold, et un notebook « trop beau pour être vrai » dont tu as trouvé et corrigé les quatre fuites.
> - **Si tu n'as que 20 minutes ce soir :** ✏️ 8.3, 🔮 8.12, les dix premières flashcards.

## L'essentiel en 10 lignes

1. Entraîner, c'est répéter une boucle : le modèle **prédit**, on **compare** sa prédiction au label, un algorithme **met à jour** ses paramètres. Un passage complet sur les données d'entraînement s'appelle une **epoch**.
2. Le score sur les données d'entraînement ne prédit pas le score sur des données nouvelles : le modèle peut avoir appris par cœur, ou s'être appuyé sur un détail sans rapport avec la tâche (un **raccourci appris**).
3. Pour estimer la performance future, il n'existe pas de formule : il faut **mesurer** sur des données que le modèle n'a jamais vues, le **jeu de test**.
4. Le jeu de test reste **sous clé** : on ne s'en sert ni pour apprendre, ni pour choisir, et on ne le regarde qu'une fois, à la fin. Toute information dont le modèle profite et qu'il n'aurait pas en usage réel (le plus souvent, venue du test) est une **fuite de données**.
5. Les fuites prennent six formes discrètes : prétraitement calculé sur toutes les données, features choisies en regardant tout, choix fait sur le test, doublons des deux côtés, groupes coupés en deux, features connues seulement après coup.
6. Pour régler les **hyperparamètres**, on met de côté un **jeu de validation** ; découpage typique : 60 % d'entraînement, 20 % de validation, 20 % de test.
7. Le meilleur score de validation est **optimiste** : on l'a choisi parce qu'il était le plus haut. Seul le test, jamais consulté pendant le choix, donne une estimation honnête.
8. La **validation croisée** à $k$ folds découpe les données d'entraînement en $k$ parts ; chaque part sert une fois de validation pendant que les autres entraînent un modèle **neuf**. On moyenne les $k$ scores et l'on regarde leur dispersion.
9. Un score mesuré sur un jeu fini a une **erreur type** : avec 100 exemples de test, une accuracy de 0,90 est connue à environ ±0,06 près. Pour comparer deux modèles, on les compare **sur les mêmes exemples**, avec un test statistique.
10. Le découpage doit respecter la structure des données : **stratifier** quand les classes sont déséquilibrées, garder ensemble les **groupes** (un patient, un client) et ne jamais mettre le **futur** dans l'entraînement d'une série temporelle.

![La carte du chapitre : trois façons de découper les mêmes données, le hold-out (75 % d'entraînement, 25 % de test), l'entraînement-validation-test (60, 20, 20) et la validation croisée à quatre folds, où le fold de validation change à chaque tour pendant que le test reste de côté](figures/decoupages.png)

*À regarder : la colonne grise du test, à droite, ne bouge jamais ; seuls l'entraînement et la validation échangent leurs rôles d'un tour à l'autre.*

## 8.1 · Pourquoi ce chapitre ?

Le plus souvent, on construit un modèle pour qu'il serve ensuite sur des données nouvelles : classer les e-mails de demain, estimer le prix d'une maison qui n'est pas encore en vente. Le chapitre traite donc de deux gestes indissociables :
- l'**entraînement** (*training*) ajuste les paramètres du modèle aux exemples dont on dispose ; au départ, ces paramètres n'ont aucune valeur utile ;
- l'**évaluation** répond à une autre question : que vaut ce modèle sur des cas qu'il ne connaît pas ? On dit aussi « valider » un modèle dans ce sens large ; à partir de la section 8.4, la **validation** prend un sens précis.

Presque aucune méthode du chapitre n'est propre aux réseaux de neurones : dans le notebook, tu les appliqueras au centroïde le plus proche du ch. 7, au plus proche voisin et à une régression polynomiale.

## 8.2 · La boucle d'entraînement ⏩

Le **jeu d'entraînement** (*training set*) rassemble les exemples étiquetés dont le modèle va apprendre. La boucle qui s'en sert, en pseudo-code :

```text
pour chaque epoch :
    pour chaque exemple (x, y) du jeu d'entraînement, dans un ordre mélangé :
        ŷ ← modèle(x)                                  # prédire
        erreur ← comparer(ŷ, y)                        # comparer au label
        paramètres ← optimiseur(paramètres, erreur)    # corriger
```

L'**optimiseur** (*optimizer*) transforme l'erreur en une correction des paramètres. Il a besoin de trois ingrédients : ce que le modèle a répondu, ce qu'il aurait dû répondre, et la valeur actuelle des paramètres, qu'il modifie. Au ch. 5, c'était la descente de gradient, qui déplace chaque paramètre à contre-pente de la loss ; le ch. 1 (1.16) t'a fait écrire cette boucle pour une droite, et le ch. 19 présentera d'autres optimiseurs.

Une **epoch** est un passage complet sur le jeu d'entraînement ; un entraînement en compte des dizaines, parfois des centaines. Deux réglages de la boucle reviendront dans les chapitres suivants :
- l'ordre des exemples change d'une epoch à l'autre (on les **mélange**), pour que le modèle ne s'adapte pas à une séquence particulière, ni à une série d'exemples semblables qui se suivent ;
- la correction n'a pas lieu après chaque exemple, mais une fois par **mini-batch** (0A), un petit paquet d'exemples dont on combine les erreurs.

> ✋ **Arrête-toi — des mini-batches qui ne tombent pas juste** — 1 000 exemples, des mini-batches de 300 : combien de mises à jour par epoch ?
> Écris ta réponse avant de lire la suite.
>
> <details><summary>Réponse</summary>
>
> 4 : trois mini-batches de 300, puis un dernier de 100, qui compte aussi. En général $\lceil n / b \rceil$ mises à jour par epoch ; avec des mini-batches de 50, ce serait 20 par epoch, 200 en 10 epochs.
>
> </details>

> ⚠️ **Piège classique — « on ne corrige que les erreurs »** — Dans une boucle simplifiée, une prédiction juste ne change rien : c'est la règle du perceptron (ch. 10). Les modèles modernes minimisent une **loss** (ch. 6, la log loss) : un exemple bien classé, mais avec une confiance de 0,6, produit encore un gradient non nul, qui pousse le modèle vers plus de certitude.

> ⚠️ **Piège classique — « on continue tant que le score de test s'améliore »** — Décider quand s'arrêter en regardant le test, c'est déjà s'en servir pour régler le modèle (section 8.3). On surveille un **jeu de validation** (section 8.4) ; s'arrêter quand le score de validation plafonne s'appelle l'*early stopping* (ch. 9), le critère d'arrêt le plus courant avec le budget de calcul.

### 8.2.1 · Pourquoi le score d'entraînement trompe ⏩

Ce qui compte, c'est la performance du modèle une fois **déployé**, sur des données qui n'existent pas encore au moment de l'entraînement (données réelles, de déploiement ou des utilisateurs). Un score très haut sur l'entraînement ne la garantit pas, pour deux raisons :
- le modèle peut **apprendre par cœur** ses exemples sans rien en extraire de général (le mémoriseur du ch. 1, 1.14) ;
- il peut découvrir un **raccourci** (*shortcut learning*) : un détail qui, par hasard, accompagne toujours une classe dans les exemples d'entraînement, mais qui n'a rien à voir avec la tâche.

*Mini-exemple.* Un modèle doit reconnaître des vélos et des trottinettes. Sur les photos d'entraînement, les vélos sont presque toujours photographiés sur une piste cyclable, peinte en vert, et les trottinettes sur un trottoir gris. La couleur du sol suffit alors à classer presque toutes les photos : le modèle peut atteindre 99 % sur l'entraînement sans avoir appris à quoi ressemble un vélo, et se tromper sur la première trottinette garée sur une piste cyclable.

Aucune formule ne lit la performance future dans les paramètres d'un modèle : il faut la **mesurer**, sur des données nouvelles. C'est l'objet du jeu de test.

> 🕰️ **Mise à jour (2026) — la légende du détecteur de chars** — **En 2018 :** l'histoire du détecteur de chars (chars photographiés au soleil, forêts sous les nuages) passait pour un fait. · **Aujourd'hui :** l'enquête de G. Branwen y voit une **légende urbaine** : son point de départ probable est une question hypothétique posée au début des années 1960 ; le phénomène, lui, est réel et étudié sous le nom d'**apprentissage de raccourcis** (Geirhos et coll., 2020), avec des cas documentés en imagerie médicale (⚖️ 8.9). · **Faut-il quand même l'apprendre ?** Oui : la leçon est juste, seule l'anecdote est douteuse ; cite plutôt un cas documenté en entretien. · *Sources :* repliées ci-dessous.
>
> <details><summary>Les détails, et les sources</summary>
>
> Branwen date de 1992 la première version imprimée qu'il a retrouvée de l'histoire sous sa forme habituelle. Geirhos et ses collègues définissent les raccourcis comme des règles de décision qui réussissent sur les benchmarks habituels mais ne se transfèrent pas à des conditions de test plus difficiles. *Sources :* [G. Branwen, « The Neural Net Tank Urban Legend »](https://gwern.net/tank) ; [R. Geirhos et coll., « Shortcut learning in deep neural networks », *Nature Machine Intelligence* 2, 665-673, 2020](https://www.nature.com/articles/s42256-020-00257-z).
>
> </details>

## 8.3 · Le jeu de test ⏩

Le jeu de test répond par l'expérience à la question de la section 8.2.1 : on garde des exemples que le modèle ne verra pas pendant l'entraînement, et l'on compte ses erreurs sur eux. On met donc de côté, avant tout entraînement, un **jeu de test** (*test set*) :
- **représentatif** du déploiement : un test qui ne contient que des photos prises de jour ne dit rien des photos de nuit ; et un jeu représentatif peut ne pas suffire si l'entraînement manque d'un type d'exemples (des chiens issus de croisements, par exemple) ;
- **intouchable** jusqu'à la fin : aucun calcul de l'entraînement, aucun choix ne s'en sert ; on ne le consulte qu'une fois le modèle terminé, pour une estimation unique.

Pendant le test, l'optimiseur ne reçoit rien : on se contente de compter les bonnes et les mauvaises réponses.

![Deux schémas côte à côte : à gauche, le flux d'entraînement, où l'erreur remonte vers l'optimiseur qui change les paramètres ; à droite, le flux de test, où le modèle est figé et l'erreur ne sert qu'à compter](figures/boucle.png)

*À regarder : la flèche orange « les paramètres changent » existe à gauche et pas à droite ; au test, rien ne remonte vers le modèle.*

**Le hold-out.** Le découpage le plus simple, le **hold-out** (*mise de côté*), coupe les données en deux : en général 75 % pour l'entraînement et 25 % pour le test, ou 70 % et 30 %. On tire les exemples du test **au hasard**, après avoir mélangé les données : un fichier est souvent trié (par date, par classe, par source), et les dernières lignes ne ressemblent pas aux premières.

> ✋ **Arrête-toi — un test qui ne tombe pas juste** — 87 exemples et `test_size = 0.2` : 17 ou 18 exemples de test ?
> Écris ta réponse avant de lire la suite.
>
> <details><summary>Réponse</summary>
>
> 18 : $0{,}2 \times 87 = 17{,}4$, et scikit-learn arrondit la taille du test **vers le haut** ; il reste 69 exemples d'entraînement.
>
> </details>

Avec une part $t$ de test, scikit-learn (et ta fonction `train_test_split`, 8.13) arrondit la taille du test vers le haut :

$$n_{\text{test}} = \lceil t \cdot n \rceil, \qquad n_{\text{train}} = n - n_{\text{test}}.$$

*Mini-exemple.* 150 exemples et $t = 0{,}3$ : $n_{\text{test}} = 45$ et $n_{\text{train}} = 105$.

**Stratifier.** Un découpage au hasard peut déséquilibrer les classes. La **stratification** (*stratification*) découpe **classe par classe**, pour que chaque classe garde la même proportion dans l'entraînement et dans le test. C'est indispensable quand une classe est rare : avec 2 % de fraudes et un petit test tiré au hasard, le test peut n'en contenir presque aucune. Une règle simple pour répartir les $n_{\text{test}}$ exemples entre les classes : chaque classe reçoit la partie entière de sa part exacte $n_c \cdot n_{\text{test}} / n$ ; les exemples qui manquent vont, un par un, aux classes dont la partie décimale est la plus grande (méthode du **plus fort reste**). *Mini-exemple.* 120 exemples, trois classes de 60, 39 et 21, et $t = 0{,}25$, donc 30 exemples de test. Parts exactes : 15 ; 9,75 ; 5,25. Parties entières : 15 + 9 + 5 = 29 ; il en manque une, qui va à la classe de partie décimale 0,75. Le test contient 15, 10 et 5 exemples.

> ✋ **Arrête-toi — la précision d'un score** — Un modèle fait 0,95 d'accuracy sur 200 exemples de test. Son accuracy réelle est-elle connue à ±0,3 point près, à ±3 points près, ou à ±10 points près ?
> Écris ta réponse avant de lire la suite.
>
> <details><summary>Réponse</summary>
>
> À ±3 points près, à 95 % : $1{,}96 \times \sqrt{0{,}95 \times 0{,}05 / 200} \approx 0{,}030$. Un écart d'un ou deux points entre deux modèles notés sur 200 exemples ne prouve donc rien.
>
> </details>

> 🧮 **Rappel maths — l'erreur type d'une accuracy**
>
> **L'idée.** Un autre jeu de test, tiré de la même façon, aurait donné une accuracy un peu différente : l'erreur type dit de combien, en moyenne. Elle baisse quand le test grandit, mais lentement.
>
> **La formule.** Sur un test de $n$ exemples, chaque réponse est juste ou fausse : une loi de **Bernoulli** de paramètre $p$, l'accuracy réelle (ch. 2). L'accuracy mesurée $\hat{p}$ est la moyenne de ces $n$ résultats ; sa variance vaut $p(1-p)/n$, donc son **erreur type** (*standard error*) vaut
> $$\mathrm{SE}(\hat{p}) = \sqrt{\frac{p(1-p)}{n}},$$
> qu'on estime en remplaçant $p$ par $\hat{p}$. Pour $n$ assez grand, $\hat{p} \pm 1{,}96\ \mathrm{SE}$ contient l'accuracy réelle dans environ 95 % des cas (ch. 2, intervalle de confiance).
>
> **Sur un exemple.** $\hat{p} = 0{,}8$ sur $n = 400$ exemples : $\mathrm{SE} = \sqrt{0{,}8 \times 0{,}2 / 400} = 0{,}02$, et l'intervalle à 95 % va de $0{,}761$ à $0{,}839$.
>
> Pour diviser l'incertitude par 2, il faut un test **4 fois** plus grand, puisque $n$ est sous une racine. Dans le notebook, après 8.11, tu fais glisser $n$ et tu regardes l'intervalle rétrécir.

**Les fuites de données.** Il y a **fuite de données** (*data leakage* ; on dit aussi que les données sont **contaminées**) quand le modèle, ou les choix qui l'ont construit, profitent d'une information qu'ils n'auraient pas dans l'usage réel : le plus souvent une information venue du jeu de test, parfois une information qui n'existera qu'après le moment de la prédiction. Le score mesuré devient trop beau, et l'on déploie un modèle qui déçoit. D'où la règle d'or : **rien de ce qui sert à évaluer ne sert à construire**.

> ✋ **Arrête-toi — le sens d'une fuite** — Dans un pipeline honnête, ce que `fit` apprend sur l'entraînement sert ensuite au test. Une fuite, c'est une information qui circule dans quel sens ?
> Écris ta réponse avant de lire la suite.
>
> <details><summary>Réponse</summary>
>
> Du test (ou du futur) vers ce qui construit le modèle : le prétraitement, le choix des features, le modèle ou ses réglages. Dans la figure qui suit, chaque flèche rouge va ainsi vers la voie d'entraînement.
>
> </details>

![Radiographie d'un pipeline : les données brutes passent au découpage, puis une voie d'entraînement (prétraitement, sélection des features, modèle) et une voie de test (mêmes transformations, score une fois) ; six flèches rouges numérotées remontent du test ou du futur vers l'entraînement : prétraitement ajusté sur tout, features choisies sur tout, choix sur le score de test, doublons, groupe coupé en deux, feature connue après coup](figures/radiographie_fuites.png)

*À regarder : les pointillés gris descendent (ce que `fit` a appris s'applique au test) ; les flèches rouges vont toutes vers ce qui construit le modèle : cinq remontent du test, la sixième fait entrer dans les données une information du futur. Chacune est une fuite.*

Les six formes, numérotées comme sur la figure :
1. **prétraitement sur toutes les données** : la moyenne et l'écart-type d'une standardisation, la médiane qui remplace les valeurs manquantes, les composantes d'une PCA (ch. 12) se calculent sur l'**entraînement seulement**, puis s'appliquent telles quelles au test ;
2. **sélection de features sur toutes les données** : choisir les features les plus corrélées au label en regardant aussi le test (🔬 8.25 montre jusqu'où cela peut aller) ;
3. **choix fait sur le test** : comparer des modèles ou des réglages sur le test, puis publier le score du meilleur (section 8.4) ;
4. **doublons** : le même exemple (ou un quasi-doublon : la même photo recadrée, le même client inscrit deux fois) des deux côtés du découpage ;
5. **groupes coupés en deux** : plusieurs radios d'un même patient, des mesures prises à des instants voisins, séparées au hasard (section 8.5.2) ;
6. **features illégitimes** : une information qu'on n'aura pas au moment de prédire (une date de sortie d'hôpital pour prédire, à l'admission, la durée du séjour).

> ⚠️ **Piège classique — « le test déçoit : on réentraîne et on reteste »** — Une fois, c'est raisonnable ; dix fois, c'est se servir du test comme d'un jeu de validation : chaque retour est une décision prise en le regardant, et le dernier score devient optimiste. Garde une trace du nombre de fois où tu as consulté le test, et réserve si possible un **nouveau** jeu de test pour l'évaluation finale.

> 🕰️ **Mise à jour (2026) — la taxonomie des fuites** — **En 2018 :** la fuite se définissait comme le fait d'apprendre du test, y compris de ses statistiques. · **Aujourd'hui :** S. Kapoor et A. Narayanan ont recensé en 2023 des fuites dans 294 articles de 17 disciplines, et les classent en trois familles : séparation imparfaite entre entraînement et test, features illégitimes, test hors de la distribution qui intéresse (📄 8.10). Règle de scikit-learn : jamais de `fit` sur le test, et un `Pipeline` pour tout réajuster dans chaque fold (ch. 12 et 15). · **Faut-il quand même l'apprendre ?** Oui : c'est l'erreur qui invalide le plus de résultats publiés. · *Sources :* repliées ci-dessous.
>
> <details><summary>Les sources</summary>
>
> [S. Kapoor et A. Narayanan, « Leakage and the reproducibility crisis in machine-learning-based science », *Patterns* 4 (9), 100804, 2023](https://doi.org/10.1016/j.patter.2023.100804) et [leur liste mise à jour](https://reproducible.cs.princeton.edu/) (648 articles dans 30 disciplines en mai 2024) : huit types de fuites dans les trois familles ; [scikit-learn 1.6, « Common pitfalls and recommended practices »](https://scikit-learn.org/1.6/common_pitfalls.html).
>
> </details>

## 8.4 · Le jeu de validation ⏩

Beaucoup de choix se font **avant** l'entraînement : le learning rate, le degré d'un polynôme, le nombre de features, le modèle lui-même. Ce sont les **hyperparamètres** (ch. 1). Pour les choisir, il faut comparer plusieurs versions du modèle sur des données qu'aucune n'a vues ; mais pas sur le test, réservé à l'évaluation finale. On découpe donc les données en **trois** : entraînement, **validation** (*validation set*) et test, typiquement 60 %, 20 % et 20 % (la deuxième ligne de la carte du chapitre). *Mini-exemple.* 1 000 exemples : 600 pour apprendre les paramètres, 200 pour comparer les réglages, 200 pour l'évaluation finale.

La boucle de recherche d'hyperparamètres :
1. pour chaque réglage candidat, entraîner un modèle neuf sur l'entraînement, puis le noter sur la validation ;
2. garder le réglage qui a le meilleur score de validation ;
3. réentraîner ce réglage sur entraînement + validation, pour profiter de toutes les données (c'est l'usage) ;
4. évaluer **une fois** sur le test.

**Pourquoi ne pas annoncer le score de validation du gagnant ?** Parce que ce score a servi à le désigner. Imagine vingt réglages aussi bons les uns que les autres : leurs scores de validation ne diffèrent que par le hasard du jeu de validation, et le plus haut des vingt est, presque par construction, un score chanceux. Le réglage retenu n'a appris aucun paramètre sur la validation, mais il a été **choisi** grâce à elle : c'est une forme discrète de fuite. Seul un jeu jamais consulté pendant le choix, le test, mesure honnêtement le modèle retenu.

> ✋ **Arrête-toi — la chance du meilleur** — Un réglage a une chance sur 10 de dépasser par chance un certain score de validation. Le meilleur de 5 réglages équivalents a-t-il plutôt 10 %, 41 % ou 50 % de chances de le dépasser ?
> Écris ta réponse avant de lire la suite.
>
> <details><summary>Réponse</summary>
>
> 41 % : il faut que **les cinq** restent sous le seuil pour que le meilleur y reste, soit $0{,}9^5 \approx 0{,}59$ ; le meilleur le dépasse donc avec une probabilité $1 - 0{,}59 = 0{,}41$.
>
> </details>

> 🧮 **Rappel maths — la loi du maximum**
>
> **L'idée.** Le maximum de plusieurs scores reste sous un seuil seulement si **tous** y restent ; plus il y a de scores, plus c'est rare.
>
> **La formule.** Pour $K$ scores **indépendants** $S_1, \dots, S_K$ de même loi, les probabilités se multiplient :
> $$P\big(\max_j S_j < s\big) = P(S < s)^K, \qquad \text{donc} \qquad P\big(\max_j S_j \ge s\big) = 1 - \big(1 - P(S \ge s)\big)^K.$$
>
> **Sur un exemple.** Le calcul de l'arrêt ✋ ci-dessus : $1 - 0{,}9^5 \approx 0{,}41$ ; avec 20 réglages, $1 - 0{,}9^{20} \approx 0{,}88$.
>
> En pratique, les scores ne sont pas indépendants (même jeu de validation, modèles proches), mais le sens de l'effet reste le même (∂ 8.6).

![Trois histogrammes du meilleur score de validation de K réglages qui ont tous la même accuracy réelle, 0,75 : avec K = 1 il est centré sur 0,75, avec K = 5 puis 25 il se décale vers la droite](figures/optimisme.png)

*À regarder : le trait pointillé, la vraie accuracy de chaque réglage, reste à 0,75 ; c'est le choix du maximum qui pousse la courbe vers la droite. Dans le notebook, après 🔮 8.17, tu fais varier K et la taille de la validation.*

> 🧮 **Rappel maths — le coefficient $R^2$ d'une régression**
>
> **L'idée.** Pour juger une **régression** (une valeur numérique à prédire), on compare l'erreur du modèle à celle de la prédiction la plus naïve : la moyenne $\bar{y}$ des cibles.
>
> **La formule.** Avec $SS_{\text{res}} = \sum_i (y_i - \hat y_i)^2$ (erreur du modèle) et $SS_{\text{tot}} = \sum_i (y_i - \bar{y})^2$ (erreur de la moyenne),
> $$R^2 = 1 - \frac{SS_{\text{res}}}{SS_{\text{tot}}}.$$
> $R^2 = 1$ : prédiction parfaite ; $R^2 = 0$ : pas mieux que la moyenne ; $R^2 < 0$ : pire que la moyenne, ce qui arrive sur des données nouvelles quand un modèle extrapole mal.
>
> **Sur un exemple.** Cibles 1, 2, 3, 6 et prédictions 1, 3, 3, 5 : $SS_{\text{res}} = 0 + 1 + 0 + 1 = 2$, $\bar{y} = 3$, $SS_{\text{tot}} = 4 + 1 + 0 + 9 = 14$, donc $R^2 = 1 - 2/14 \approx 0{,}857$.
>
> C'est le score par défaut des régresseurs de scikit-learn (`model.score(X, y)`) et de ta classe `PolyFit` (8.16) ; le ch. 9 y reviendra.

> 💼 **En entreprise** — Le choix d'un seuil de décision (ch. 3 et 7), du nombre de clusters (ch. 7) ou du nombre d'epochs (ch. 9) est un réglage comme un autre : il se fait sur la validation, jamais sur le test. Et un score annoncé sans dire sur quel jeu il a été mesuré ne vaut rien : demande-le toujours.

## 8.5 · La validation croisée ⏩

Un jeu de validation fixe a deux défauts. Il **prend des données** : avec 60 % pour l'entraînement, on apprend sur moins d'exemples. Et il est **unique** : le score dépend du hasard de ce découpage-là. Quand les données sont rares et chères (des images d'une sonde spatiale, des mesures d'une tempête passée), on préfère la **validation croisée** (*cross-validation*). En pseudo-code :

```text
mettre le test de côté (il ne participe à rien de ce qui suit)
pour chaque tour r = 1, ..., R :
    couper les données restantes en (entraînement_r, validation_r)   # un découpage différent à chaque tour
    modèle_r ← un modèle neuf, entraîné sur entraînement_r
    s_r ← score de modèle_r sur validation_r
résultat : la moyenne des s_r, et leur dispersion
```

La validation croisée remplace donc le jeu de validation, **pas** le jeu de test. Chaque score est mesuré sur des exemples que son modèle n'a jamais vus, à condition que chaque tour reparte vraiment de zéro (voir `clone` plus bas) ; et chaque exemple sert à l'entraînement dans la plupart des tours. Le coût : un entraînement par tour.

### 8.5.1 · La validation croisée à k folds ⏩

Dans la **k-fold** (*k-fold cross-validation*), de loin la variante la plus utilisée, tous les découpages viennent d'une seule partition des données en $k$ parts de tailles presque égales, les **folds** (*plis*). Au tour $j$, le fold $j$ sert de validation et les $k - 1$ autres d'entraînement ; après $k$ tours, chaque exemple a servi exactement une fois de validation.

![Deux panneaux, 20 exemples (15 ronds, 5 triangles) et 5 folds : à chaque tour, une ligne s'ajoute où 4 exemples orange valident un modèle neuf entraîné sur les 16 bleus ; à gauche, une k-fold mélangée donne 0 ou 2 triangles selon le fold ; à droite, une k-fold stratifiée met exactement un triangle dans chaque fold](figures/anim_folds.gif)

*Regarde le fold orange glisser d'un tour à l'autre, puis compare les nombres de ▲ en bout de ligne : de 0 à 2 à gauche, un partout à droite. — [version fixe](figures/anim_folds.png) · [pas à pas](figures/anim_folds_pas.png) · à ton rythme dans le notebook (cellule 🎞️)*

Avec $k$ scores $s_1, \dots, s_k$, on rapporte leur moyenne et leur écart-type :

$$\bar{s} = \frac{1}{k}\sum_{j=1}^{k} s_j, \qquad \sigma_s = \sqrt{\frac{1}{k}\sum_{j=1}^{k} \big(s_j - \bar{s}\big)^2}.$$

Valeurs courantes : $k = 5$ ou $k = 10$. Le cas extrême $k = n$ (un exemple par fold) s'appelle le *leave-one-out*. Pour faire plus de tours que de folds, la **k-fold répétée** (`RepeatedKFold`, `RepeatedStratifiedKFold`) **remélange** les données avant chaque répétition : reprendre le même cycle de folds ne mesurerait que le hasard de l'entraînement.

> ✋ **Arrête-toi — des folds inégaux** — 23 exemples, 4 folds : quelles tailles de folds, et sur combien d'exemples s'entraîne-t-on au dernier tour ?
> Écris ta réponse avant de lire la suite.
>
> <details><summary>Réponse</summary>
>
> $23 = 4 \times 5 + 3$ : trois folds de 6 et un de 5. Au dernier tour, le fold de 5 valide, et l'on s'entraîne sur les 18 autres.
>
> </details>

**Quand $n$ n'est pas un multiple de $k$.** Les folds ne peuvent pas être tous égaux : scikit-learn (et ta `kfold_indices`, 8.14) donne un exemple de plus aux $n \bmod k$ **premiers** folds, qui ont donc $\lfloor n/k \rfloor + 1$ exemples, les autres $\lfloor n/k \rfloor$.

**Stratifier les folds.** Comme le hold-out, la k-fold peut être **stratifiée** : chaque fold garde la proportion de chaque classe (panneau de droite de l'animation). La règle de ta fonction `stratified_kfold_indices` (8.21) : on trie les indices des exemples par classe (en gardant l'ordre d'origine à l'intérieur d'une classe), puis on les **distribue comme des cartes**, un par fold à tour de rôle : le fold $i$ reçoit les positions $i$, $i + k$, $i + 2k$… de cet ordre trié. *Mini-exemple.* Labels `[b, a, b, a, a, b, a]` et $k = 3$ : l'ordre trié par classe est (indices des `a`, puis des `b`) 1, 3, 4, 6, 0, 2, 5 ; le fold 0 reçoit les positions 0, 3 et 6, soit les indices 1, 6 et 5 ; le fold 1, les indices 3 et 0 ; le fold 2, les indices 4 et 2. Chaque fold a un ou deux `a` et un `b`, et les tailles 3, 2, 2 diffèrent au plus d'une unité. scikit-learn (`StratifiedKFold`) obtient les mêmes effectifs par classe, à l'ordre des folds près, mais n'affecte pas les mêmes exemples aux folds.

**Cloner un modèle.** « Repartir d'un modèle neuf à chaque tour » se programme avec une fonction **`clone`** : elle fabrique un modèle de la même classe, avec les mêmes **hyperparamètres**, mais **rien d'appris**. Elle s'appuie sur une convention de scikit-learn, que tes classes respectent depuis le ch. 7 : `__init__` ne fait **que ranger** ses arguments, sous leur propre nom, sans calcul ni vérification ; tout ce que `fit` apprend porte un nom qui finit par `_` (`centroids_`, `coef_`). Il suffit alors de relire les attributs qui ne commencent ni ne finissent par `_` et de rappeler la classe avec eux :

```python
params = {name: copy.deepcopy(value) for name, value in vars(model).items()
          if not name.startswith("_") and not name.endswith("_")}
fresh = type(model)(**params)          # same hyperparameters, nothing learnt
```

Sans `clone`, on risque d'entraîner le **même** objet d'un tour à l'autre : selon le modèle, il garde alors des traces des tours précédents (un réseau qui reprend ses poids), et la validation n'est plus honnête.

**`cross_val_score`.** La fonction qui fait tout le tour : pour chaque paire (indices d'entraînement, indices de validation), elle clone le modèle, l'entraîne, le note. Le score est par défaut celui de la méthode `score` du modèle (l'accuracy d'un classifieur, le $R^2$ d'un régresseur) ; on peut passer une autre fonction de score, avec la convention de scikit-learn `scoring(fitted_model, X_val, y_val)`, plus grande = meilleure. Une mesure `m(y_true, y_pred)` du ch. 3 s'y adapte en une ligne : `lambda est, X, y: m(y, est.predict(X))`.

> ⚠️ **Piège classique — « un modèle neuf à chaque tour, donc pas de fuite »** — C'est vrai du modèle, pas de ce qu'on a fait **avant** la boucle : si la standardisation ou la sélection des features a été calculée une fois pour toutes sur l'ensemble des données, chaque fold de validation a déjà « vu » son propre contenu, et les scores sont optimistes, parfois énormément (Ambroise et McLachlan, 2002 ; 🔬 8.25). Toute étape qui apprend quelque chose des données se refait **dans** chaque tour, sur la seule partie d'entraînement. Et la moyenne de validation croisée du réglage choisi est optimiste pour la même raison qu'en section 8.4 : il faut encore le test.

> 🧮 **Rappel maths — la validation croisée imbriquée**
>
> **L'idée.** Pour estimer honnêtement toute une **procédure** (« choisir le réglage par validation croisée, puis réentraîner »), on la place elle-même dans une validation croisée.
>
> **La méthode.** Une boucle **extérieure** découpe les données en folds de test ; dans chaque tour extérieur, une boucle **intérieure** choisit le réglage par validation croisée sur la partie restante, puis le réglage retenu est réentraîné sur cette partie et noté sur le fold de test extérieur. C'est la **validation croisée imbriquée** (*nested cross-validation*), recommandée par Cawley et Talbot (2010) quand on doit annoncer un score sans jeu de test séparé.
>
> **Le prix.** Chaque réglage candidat est entraîné dans chacun des tours extérieurs, sur des données un peu différentes : le nombre d'entraînements est multiplié au moins par le nombre de folds extérieurs (✏️ 8.2 en fait le compte exact).

**La dispersion des folds n'est pas une erreur type.** On est tenté de diviser $\sigma_s$ par $\sqrt{k}$ pour obtenir l'erreur type de $\bar{s}$, comme pour une moyenne de mesures indépendantes (ch. 2). Mais les $k$ scores ne sont pas indépendants : les ensembles d'entraînement se recouvrent largement (avec $k = 5$, deux tours partagent les trois quarts de leurs exemples). [Y. Bengio et Y. Grandvalet (2004)](https://www.jmlr.org/papers/v5/grandvalet04a.html) ont montré qu'il n'existe **aucun** estimateur sans biais de la variance de la k-fold qui vaille pour toutes les distributions des données : $\sigma_s / \sqrt{k}$ sous-estime en général l'incertitude. Retiens que la k-fold **réduit** l'effet du hasard du découpage (🔬 8.23), sans dire tout à fait de combien un score changerait avec d'autres données.

> 🕰️ **Mise à jour (2026) — la validation croisée en deep learning** — **En 2018 :** la validation croisée était recommandée quand les données sont rares, en notant qu'elle multiplie les entraînements. · **Aujourd'hui :** en deep learning, un entraînement coûte des heures ou des jours : on se contente presque toujours d'**un seul jeu de validation**, d'autant que les datasets sont grands (les notes du cours CS231n de Stanford le disent sans détour). La k-fold reste la norme sur les **petits datasets tabulaires**, où un entraînement prend une seconde. · **Faut-il quand même l'apprendre ?** Oui : elle est au cœur de scikit-learn et des entretiens, et le raisonnement vaut partout. · *Sources :* repliées ci-dessous.
>
> <details><summary>Les sources</summary>
>
> [CS231n, « Image Classification »](https://cs231n.github.io/classification/) ; [scikit-learn 1.6, « Cross-validation: evaluating estimator performance »](https://scikit-learn.org/1.6/modules/cross_validation.html).
>
> </details>

### 8.5.2 · Données dépendantes : groupes et séries temporelles

Tous les découpages précédents tirent les exemples au hasard, ce qui suppose les exemples **indépendants** les uns des autres. Deux situations fréquentes violent cette hypothèse.

> 🧮 **Rappel maths — série temporelle et dépendance** — Une **série temporelle** est une suite de mesures ordonnées dans le temps : un nombre de taches solaires par mois (ch. 1 et 5), un chiffre d'affaires par jour. Deux mesures **voisines** se ressemblent : le mois de mars ressemble à février plus qu'à un mois tiré au hasard dix ans plus tôt. Elles ne sont donc pas indépendantes : connaître l'une renseigne sur l'autre. Si l'on mélange les mois avant de découper, le mois de test a presque toujours au moins un de ses deux voisins dans l'entraînement, et un modèle qui recopie son voisin paraît excellent. C'est une fuite, qui ne correspond à aucun usage réel : en production, on prédit le **futur** à partir du **passé**.

- **Groupes** : plusieurs exemples viennent de la même source (les radios d'un patient, les achats d'un client, les phrases d'un locuteur). Si le même patient a des radios des deux côtés, le modèle peut reconnaître le patient plutôt que la maladie. On découpe donc **par groupe** : `GroupKFold` met tous les exemples d'un groupe dans le même fold, et `StratifiedGroupKFold` respecte en plus, autant que possible, les proportions des classes.
- **Séries temporelles** : on ne met jamais le futur dans l'entraînement. `TimeSeriesSplit` construit des découpages successifs où l'entraînement est toujours **avant** la validation, et s'allonge d'un tour à l'autre. Son paramètre `gap` retire quelques mesures entre les deux, quand les features d'un instant utilisent les mesures des instants précédents (📦 8.19).

![Trois découpages des mêmes 24 exemples rangés dans l'ordre du temps et répartis en quatre groupes : une k-fold mélangée, GroupKFold et TimeSeriesSplit](figures/donnees_dependantes.png)

*À regarder : en (a), chaque groupe coloré a des membres orange et bleus au même tour ; en (b), un groupe entier valide à la fois ; en (c), l'orange est toujours à droite du bleu.*

> 🕰️ **Mise à jour (2026) — les découpeurs de scikit-learn** — **En 2018 :** on découpait au hasard, en évoquant seulement des algorithmes « plus sophistiqués » pour garder chaque jeu représentatif. · **Aujourd'hui :** `sklearn.model_selection` propose un découpeur par structure de données : `StratifiedKFold`, `GroupKFold`, `StratifiedGroupKFold`, `TimeSeriesSplit` (avec `gap`), `RepeatedKFold`. Avec `cv=5`, le `cross_val_score` de scikit-learn prend `StratifiedKFold` pour un classifieur, et le tien `kfold_indices`. · **Faut-il quand même l'apprendre ?** Oui : avant de découper, se demander si les exemples sont vraiment indépendants est l'un des réflexes les plus utiles du chapitre. · *Sources :* repliées ci-dessous.
>
> <details><summary>Les détails, et les sources</summary>
>
> `GroupKFold` sait mélanger les groupes depuis la version 1.6 (`shuffle=True`) ; `StratifiedGroupKFold` existe depuis la 1.0 ; `TimeSeriesSplit` a aussi `max_train_size` et `test_size`. `train_test_split` arrondit le test vers le haut ($\lceil t \cdot n \rceil$) et refuse `stratify` avec `shuffle=False` ; à ta `cross_val_score`, tu passes des folds stratifiés explicitement. *Sources :* [scikit-learn 1.6, `sklearn.model_selection`](https://scikit-learn.org/1.6/api/sklearn.model_selection.html) ; [notes de version 1.6](https://scikit-learn.org/stable/whats_new/v1.6.html).
>
> </details>

## 8.6 · Utiliser les résultats du test ⏩

Les évaluations ont deux usages : **estimer**, avant le déploiement, ce que le modèle vaudra sur des données nouvelles, rôle du test (le même chiffre sert à communiquer un résultat) ; et **choisir**, pendant l'entraînement, les hyperparamètres d'un modèle, rôle de la validation ou de la validation croisée. Deux outils rendent ces décisions plus sûres.

**Une accuracy n'est pas un nombre exact.** Avant de dire qu'un modèle en bat un autre de deux points, compare l'écart à l'erreur type (section 8.3) : sur quelques centaines d'exemples, elle vaut déjà un à deux points. Mais deux modèles notés sur les **mêmes** exemples se comparent mieux **exemple par exemple** : ce qui compte, ce sont les exemples où ils **ne sont pas d'accord**. Ceux que les deux réussissent (ou ratent) ne disent rien sur leur différence.

> ✋ **Arrête-toi — cinq désaccords** — A et B ne sont en désaccord que sur 5 exemples de test ; B en gagne 4, A un seul. Si A et B se valaient vraiment, un écart au moins aussi net serait-il rare (moins d'une fois sur 20) ou banal ?
> Écris ta réponse avant de lire la suite.
>
> <details><summary>Réponse</summary>
>
> Banal : à pile ou face sur 5 désaccords, l'écart vaut 3 ou plus (5-0, 4-1, 1-4 ou 0-5) dans $12$ cas sur $2^5 = 32$, soit 0,375. Rien ne permet de dire que B est meilleur.
>
> </details>

![Test par permutation sur 20 désaccords (B en gagne 15, A en gagne 5) : à chaque image, une permutation échange au hasard les réponses de A et de B sur certains désaccords ; l'histogramme des écarts obtenus se construit, les permutations aussi extrêmes que l'écart observé de 10 sont en orange, et la p-valeur se stabilise vers 0,04](figures/anim_permutation.gif)

*Regarde l'histogramme se remplir : les barres orange, au-delà des traits rouges de l'écart observé, ne pèsent qu'environ 4 % des permutations ; c'est la p-valeur. — [version fixe](figures/anim_permutation.png) · [pas à pas](figures/anim_permutation_pas.png) · à ton rythme dans le notebook (cellule 🎞️)*

> 🧮 **Rappel maths — test par permutation et p-valeur**
>
> **L'idée.** Si A et B se valaient, chaque désaccord serait gagné par l'un ou l'autre à pile ou face. On rejoue ce pile ou face des milliers de fois, et l'on regarde si l'écart observé est rare parmi les écarts ainsi fabriqués.
>
> **La formule.** On pose une **hypothèse nulle** $H_0$ : « A et B sont aussi bons l'un que l'autre ». Sur chaque exemple $i$ du test, $d_i = 1$ si seul B a raison, $d_i = -1$ si seul A a raison, $d_i = 0$ s'ils sont d'accord ; la statistique observée est $D = \sum_i d_i$. Sous $H_0$, on peut **échanger** les réponses de A et de B sur chaque exemple (changer le signe de $d_i$) sans changer la loi de $D$. Le **test par permutation** (*permutation test*) refait ces échanges au hasard $n_{\text{perm}}$ fois et compte les $C$ tirages où $|D^\ast| \ge |D|$ ; la **p-valeur** (*p-value*) vaut
> $$p = \frac{C + 1}{n_{\text{perm}} + 1},$$
> la probabilité, **si $H_0$ est vraie**, d'observer un écart au moins aussi extrême (le $+1$ évite d'annoncer une p-valeur nulle).
>
> **Sur un exemple.** L'arrêt ✋ ci-dessus, fait exactement : les $2^5 = 32$ façons de changer les signes sont équiprobables, $|D| \ge 3$ arrive dans 12, d'où $p = 12/32 = 0{,}375$.
>
> Une p-valeur petite (moins de 0,05 par convention) rend $H_0$ peu crédible ; une p-valeur grande ne prouve pas que A et B se valent : les données ne permettent pas de les départager. Ce test exact sur les désaccords est l'idée du **test de McNemar**.

Le **bootstrap apparié** (ch. 2) complète la p-valeur par un ordre de grandeur : on rééchantillonne **les exemples du test** avec remise, en gardant pour chacun les réponses de A **et** de B, et l'on regarde la distribution de l'écart d'accuracy ; ses percentiles 2,5 % et 97,5 % donnent un intervalle (🔬 8.26).

> 🕰️ **Mise à jour (2026) — tests et contamination** — **En 2018 :** on comparait des scores sans parler de significativité ni de tests publics. · **Aujourd'hui :** scikit-learn fournit `permutation_test_score`, qui permute les **labels** pour tester si un modèle fait mieux que le hasard. Pour les grands modèles de langage, entraînés sur une bonne partie du Web, la fuite a changé d'échelle : on parle de **contamination** des benchmarks (Sainz et coll., 2023), et des benchmarks comme LiveBench renouvellent leurs questions pour la limiter. · **Faut-il quand même l'apprendre ?** Oui : « ce score est-il propre ? » est une question d'entretien classique. · *Sources :* repliées ci-dessous.
>
> <details><summary>Les détails, et les sources</summary>
>
> `permutation_test_score` rend une p-valeur $(C + 1)/(n_{\text{perm}} + 1)$, où $C$ compte les permutations au moins aussi bonnes (Ojala et Garriga, 2010). LiveBench renouvelle régulièrement une partie de ses questions à partir de sources récentes (concours, articles, actualités), avec des réponses vérifiables. Même sur des images, les doublons existent : environ 3 % des images de test de CIFAR-10 et 10 % de celles de CIFAR-100 ont un quasi-doublon dans l'entraînement ou dans le test lui-même (Barz et Denzler, 2020). *Sources :* [scikit-learn 1.6, `permutation_test_score`](https://scikit-learn.org/1.6/modules/generated/sklearn.model_selection.permutation_test_score.html) ; [O. Sainz et coll., « NLP Evaluation in trouble », *Findings of EMNLP*, 2023](https://aclanthology.org/2023.findings-emnlp.722/) ; [C. White et coll., « LiveBench », ICLR 2025](https://arxiv.org/abs/2406.19314) ; [B. Barz et J. Denzler, « Do We Train on Test Data? Purging CIFAR of Near-Duplicates », *Journal of Imaging* 6 (6), 41, 2020](https://www.mdpi.com/2313-433X/6/6/41).
>
> </details>

## Les pièges classiques ⚠️ (récapitulatif)

| Piège | Exemple | Ce qu'il faut faire |
|---|---|---|
| juger un modèle sur ses données d'entraînement | « 99 %, il a appris » | mesurer sur des données jamais vues |
| découper un fichier trié sans le mélanger | « les 20 % du bas feront un bon test » | mélanger, et stratifier si les classes sont déséquilibrées |
| standardiser ou choisir les features avant de découper | « ce ne sont que des statistiques » | ajuster tout prétraitement sur l'entraînement seulement, dans chaque tour de validation croisée |
| choisir sur le test et publier ce score | « le modèle n'a pas appris sur le test » | choisir sur la validation, tester une fois |
| annoncer le meilleur score de validation | « c'est une mesure sur des données nouvelles » | réévaluer le réglage retenu sur le test |
| réutiliser le même objet modèle d'un tour à l'autre | « `fit` repart de zéro » | `clone` à chaque tour |
| couper au hasard des données groupées ou temporelles | « les lignes sont indépendantes » | `GroupKFold`, `TimeSeriesSplit` |
| conclure sur un écart de 1 ou 2 points | « B est meilleur » | erreur type, test apparié, bootstrap |
| diviser $\sigma_s$ par $\sqrt{k}$ | « c'est l'erreur type de la moyenne des folds » | les folds ne sont pas indépendants : cette division sous-estime en général l'incertitude |

## Liens avec les autres chapitres 🔗

- **0A** : classes Python et convention `fit` / `predict` ; `rng.permutation` et `rng.choice` ; pytest, pour tester tes découpages (🛠️ 8.20).
- **0B** : polynômes, pour la régression de `PolyFit` (8.16).
- **Ch. 1** : généralisation, hyperparamètres, jeu d'entraînement et de test ; le mémoriseur (1.14) et le score trop beau (1.20).
- **Ch. 2** : moyenne, écart-type, loi de Bernoulli, tirage sans remise ; l'erreur type et le bootstrap (2.22 à 2.24), réutilisés pour comparer deux modèles.
- **Ch. 3** : l'accuracy et les autres mesures, qui deviennent des fonctions de score pour `cross_val_score`.
- **Ch. 5** : la descente de gradient, l'optimiseur de la boucle d'entraînement.
- **Ch. 7** : le centroïde le plus proche et le plus proche voisin, les deux classifieurs du notebook ; le choix de $k$ et du seuil $t^\ast$, deux réglages ; `clone` fait mieux que le `copy.deepcopy` des méta-estimateurs de `multiclass.py` (7.22) : un modèle neuf, sans rien d'appris, même à partir d'un modèle déjà entraîné.
- **Ch. 9** : overfitting et underfitting, courbes d'apprentissage, early stopping sur la validation, $R^2$ ; ta `cross_val_score` y servira à choisir la régularisation.
- **Ch. 12** : prétraitement sans fuite (standardisation, imputation, sélection de features ajustées sur l'entraînement).
- **Ch. 15** : `Pipeline`, `GridSearchCV` et la validation croisée imbriquée avec scikit-learn ; 15.24 refait l'expérience de 8.25 avec un `Pipeline`.
- **MP2** : le protocole complet, du coffre de test à l'intervalle bootstrap, sur les prix de Californie.
- **Ch. 29 et projet final** : les doublons et les fuites d'un vrai dataset.

## Guide de lecture et de travail

**Lecture.** Les sections marquées ⏩ sont celles du **parcours rapide** (§8.2 à §8.6, sans la §8.1) ; les autres parcours lisent toute la fiche. Refais chaque mini-exemple sur papier, et réponds à chaque ✋ avant de déplier sa réponse.

**Parcours rapide.** Tous les quiz et les trois rappels, les exercices papier 8.1 et 8.3, l'oral 8.7 et le cas 8.9, puis, dans le notebook, `train_test_split` de scikit-learn (8.11) et la tienne (8.13), `kfold_indices` (8.14), `PolyFit` (8.16), la boucle de sélection (8.18), la k-fold stratifiée (8.21), `clone` et `cross_val_score` (8.22), les fuites (8.24), la sélection de features sur du bruit (8.25) et la comparaison de deux modèles (8.26), sans oublier les cinq questions d'entretien. **Parcours maths** et **parcours code** : la liste exacte est dans `docs/PARCOURS.md`. Si tu sautes un exercice dont un autre a besoin, lis son corrigé.

## Pour aller plus loin

- scikit-learn, guide de l'utilisateur : [« Cross-validation: evaluating estimator performance »](https://scikit-learn.org/1.6/modules/cross_validation.html), avec une figure de chaque découpeur ; [« Common pitfalls and recommended practices »](https://scikit-learn.org/1.6/common_pitfalls.html), sur les fuites et le hasard.
- S. Kapoor et A. Narayanan, [« Leakage and the reproducibility crisis in machine-learning-based science »](https://doi.org/10.1016/j.patter.2023.100804), *Patterns*, 2023, en accès libre : la taxonomie des fuites et des « fiches d'information sur le modèle » (*model info sheets*) pour s'en prémunir (📄 8.10).
- S. Raschka, [« Model Evaluation, Model Selection, and Algorithm Selection in Machine Learning »](https://arxiv.org/abs/1811.12808), 2018 : une synthèse claire du hold-out, du bootstrap, de la validation croisée (imbriquée comprise) et des tests pour comparer des modèles.
- G. C. Cawley et N. L. C. Talbot, [« On Over-fitting in Model Selection and Subsequent Selection Bias in Performance Evaluation »](https://www.jmlr.org/papers/v11/cawley10a.html), *JMLR* 11, 2010 : pourquoi la sélection d'un modèle biaise son évaluation, et la validation croisée imbriquée.
- C. Ambroise et G. J. McLachlan, [« Selection bias in gene extraction on the basis of microarray gene-expression data »](https://doi.org/10.1073/pnas.102102699), *PNAS* 99 (10), 2002 : la sélection de features faite hors de la validation croisée, qui donne des taux d'erreur presque nuls sur des données sans signal.

<details>
<summary>📖 Si tu lis Glassner — chapitre 8 (vol. 1, p. 310-336)</summary>

**Correspondance.** Les sections 8.1 à 8.6 de la fiche portent les numéros du livre ; la section 8.5.2 (données dépendantes) n'existe que dans la fiche. Le chapitre (27 pages, treize figures, presque aucune formule) avance en six temps : la boucle d'entraînement (§8.2, figure 8.1, où l'optimiseur s'appelle *updater*) ; le piège du score d'entraînement (§8.2.1), avec deux classifieurs de races de chiens qui apprennent le pompon du caniche et le canapé du yorkshire, puis l'anecdote des chars d'assaut (figures 8.2 à 8.4) ; le jeu de test (§8.3, figure 8.5 pour les deux flux, figure 8.7 pour les chiens croisés), avec l'analogie de l'examen dont on a mémorisé les réponses (l'oral 🗣️ 8.7) ; le jeu de validation (§8.4, figures 8.8 et 8.9 : le découpage 60/20/20 et la boucle de recherche) ; la validation croisée, qu'il appelle aussi *rotation validation*, illustrée par des images d'une comète prises pendant un survol et des mesures d'un ouragan disparu (§8.5), puis la k-fold, où il file l'image d'une longue feuille pliée en accordéon (§8.5.1, figures 8.11 à 8.13 : 🎨 8.15 dessine la rotation) ; enfin l'usage des résultats (§8.6). L'erreur type, la stratification, `clone`, les données dépendantes, les tests statistiques et les six fuites de la radiographie n'existent que dans la fiche.

**Le livre, corrigé.** Les six encadrés de la fiche d'origine, résumés ; le texte complet est dans `annexes/errata_livre.md#ch8`.

> ⚠️ **Le livre, corrigé — « tant que le score s'améliore sur les données de test »** — §8.2 : il faut surveiller la **validation** ; s'arrêter en regardant le test, c'est déjà s'en servir pour régler le modèle (⚠️ de la section 8.2).

> ⚠️ **Le livre, corrigé — « on ne corrige que les erreurs »** — §8.2 : c'est la règle du perceptron ; une loss corrige aussi les bonnes réponses peu confiantes. Le livre précise lui-même que sa figure est simplifiée (⚠️ de la section 8.2).

> ⚠️ **Le livre, corrigé — réentraîner et retester** — §8.3 et §8.6 : retourner à l'entraînement chaque fois que le test déçoit fait du test un jeu de validation (⚠️ de la section 8.3).

> ⚠️ **Le livre, corrigé — une coquille et un raccourci au §8.5.1** — au premier tour, il faut lire « on entraîne sur les folds **2 à 5** » (pas 2 à 4), comme le montre la figure 8.13 ; et les folds ne sont de même taille que si $n$ est un multiple de $k$ (section 8.5.1).

> ⚠️ **Le livre, corrigé — répéter la rotation** — §8.5.1 : reprendre le même cycle de folds ne mesure que le hasard de l'entraînement ; la k-fold répétée remélange les données (section 8.5.1).

> ⚠️ **Le livre, corrigé — « pas de fuite, puisqu'on crée un modèle neuf à chaque tour »** — §8.5 : vrai du modèle seulement, si tout prétraitement est refait dans la boucle (⚠️ de la section 8.5.1).

**Ce que le livre fait autrement.** Il présente l'histoire des chars comme un fait (🕰️ de la section 8.2.1) ; il évoque des algorithmes de découpage « plus sophistiqués » sans les nommer (stratification et découpeurs de scikit-learn, section 8.3 et 🕰️ de la section 8.5.2) ; il laisse à l'expérience la suite à donner à un score décevant, sans erreur type ni test (section 8.6).

**Coquilles et renvois.** Voir `annexes/errata_livre.md#ch8`.

</details>
