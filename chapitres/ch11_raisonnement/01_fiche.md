# 11 · Apprentissage et raisonnement — fiche de cours

> **Ce que tu sauras faire.** Dire ce qu'un modèle peut apprendre et à quoi servent sa loss, sa métrique et l'objectif du projet ; faire apprendre un agent par essais et erreurs, programmer les stratégies ε-greedy, UCB et Thompson et les juger par leur regret ; distinguer une conclusion nécessaire d'une conclusion seulement probable, et repérer l'échantillon biaisé qui fait échouer une induction.

| | |
|---|---|
| **Livre** | vol. 1, ch. 11 « Learning and Reasoning », p. 394-430 (§11.1 à §11.7) ; facultatif, annexe repliée en fin de fiche |
| **Temps total estimé** | ≈ 13 h : la fiche ≈ 1 h 05 (ses ✋ et ses mini-exemples compris), exercices ≈ 11 h, 19 flashcards ≈ 0,6 h ; lecture d'origine facultative (annexe en fin de fiche) |
| **Prérequis** | 0A (fonctions, `json`) · 0B (puissances, logarithme népérien, espérance) · ch. 2 (échantillonnage, proportion, loi de Bernoulli) · ch. 3 (precision et recall) · ch. 4 (règle de Bayes, pièce biaisée, loi Beta) · ch. 5 (minimum local et global) · ch. 8 (représentativité, fuite de données, erreur type d'une proportion) · ch. 9 (overfitting) · ch. 10 (perceptron et sa règle d'apprentissage) |
| **Fichiers du chapitre** | `02_exercices.md` (quiz, rappels, papier, réflexion, entretien) · `03_notebook.ipynb` · `04_indices.md` · `05_solutions.md` et `05_solutions.ipynb` · `06_mes_reponses.md` · `flashcards.csv` |
| **mylearn** | `bandit.py` : `BernoulliBandit` et `GaussianBandit` (11.19), `argmax_random_tie`, `epsilon_greedy_action` et `incremental_update` (11.20), `run_bandit` (11.21), `ucb_action` et `thompson_action` (11.23). Le ch. 26 (apprentissage par renforcement) réutilisera les trois fonctions de 11.20 |

## Feuille de route

**Objectif en une phrase :** comprendre ce qu'un modèle peut apprendre, en programmer un qui apprend par essais (le bandit manchot), et savoir quand une conclusion tirée de données tient. **Temps :** ≈ 13 h, soit 5 séances de 2 h 30 ; parcours rapide ≈ 6,5 h. La section 11.7 se lit juste après 11.2 : on apprend par essais avant de parler logique.

1. ☐ **Joue** la mise en bouche du notebook (15 min) : un bandit à trois bras, à la main, avant toute formule.
2. ☐ **Lis** §11.1, §11.2 et §11.7 → quiz Q1 à Q5, rappel R1 → papier ✏️ 11.1, ∂ 11.2, ✏️ 11.7, 11.8 et 📈 11.10.
3. ☐ **Notebook**, parties A à C (11.13 à 11.27 : prédire ce que fait un glouton, écrire `bandit.py`, déboguer, journaliser, comparer, et le défi).
4. ☐ **Lis** §11.3 à §11.6 → quiz Q6, Q9, Q10, rappels R2, R3 → papier ✏️ 11.4, 11.6, oral 🗣️ 11.9 → notebook partie D (11.17, 11.18).
5. ☐ **Partie 0** du notebook (en fin de notebook) : reporte tes réponses courtes, puis compare avec `05_solutions.md`.
6. ☐ **Entretien** 11.E1 à 11.E4 à voix haute, puis les **flashcards** (10 min par jour jusqu'au checkpoint).

Si tu bloques : règle des 15 minutes, puis `04_indices.md`, un niveau à la fois. Facultatifs : l'annexe repliée « Logique pour curieux » et ses exercices (quiz Q7, Q8, Q11, Q12, ✏️ 11.3, 11.5, partie E du notebook) ; la réflexion ⚖️ 11.11 et la lecture 📄 11.12 sont pour le parcours complet.

<details>
<summary>Quel exercice pour quelle section (tableau de correspondance)</summary>

| Section | Quiz 🧠 et rappels 🔁 | Papier ✏️ ∂ et réflexion | Notebook | Entretien 💼 |
|---|---|---|---|---|
| 11.1 Pourquoi ce chapitre | Q1 | 11.9 | mise en bouche | |
| 11.2 Les trois étapes de l'apprentissage | Q1, Q2, Q3, Q4, Q5, R1 | 11.1, 11.12 | 11.18, 11.26, 11.27 | E3 |
| 11.7 Apprendre par essais | R3 | 11.2, 11.7, 11.8, 11.10, 11.11 | 11.13, 11.19 à 11.27 | E1, E2 |
| 11.3 et 11.4 Déduction et induction | Q6 | 11.4, 11.9 | | |
| 11.5 L'induction | Q9, Q10, R2, R3 | 11.4, 11.6, 11.9 | 11.17, 11.18 | E4 |
| 11.6 Raisonnement combiné | | 11.9 | | |
| Logique pour curieux (replié, facultatif) | Q7, Q8, Q11, Q12 | 11.3, 11.5 | 11.14, 11.15, 11.16 | |

</details>

<details>
<summary>Lire les formules</summary>

Pour les bandits, $K$ est le nombre de bras (d'actions), numérotés de 0 à $K - 1$ comme les indices d'un tableau NumPy ; $q_\ast(a)$ la vraie valeur du bras $a$, c'est-à-dire l'espérance de sa récompense (0B), inconnue de l'agent ; $q_\ast = \max_a q_\ast(a)$ celle du meilleur bras ; $A_t$ le bras joué au pas $t$ et $R_t$ la récompense reçue ; $Q_t(a)$ l'estimation de $q_\ast(a)$ avant le pas $t$ et $N_t(a)$ le nombre de fois que $a$ a été joué avant le pas $t$ ; $\varepsilon$ (« epsilon ») la probabilité d'explorer et $c$ la force de l'exploration d'UCB. $\ln$ est le logarithme népérien. En logique (annexe repliée), $S$, $M$ et $P$ désignent le **sujet** de la conclusion, le **moyen terme** (qui relie les deux prémisses) et le **prédicat** de la conclusion.

</details>

## Objectifs d'apprentissage

À la fin du chapitre, tu sais :
- **décomposer** un algorithme d'apprentissage en représentation, évaluation et optimisation, **distinguer** loss, métrique et objectif, et **expliquer** ce que dit, et ne dit pas, le théorème « No Free Lunch » ;
- **classer** une rétroaction dans les quatre cases du conditionnement opérant ;
- **implémenter** un bandit manchot et les stratégies ε-greedy, UCB et Thompson, et **comparer** leurs regrets équitablement ;
- **distinguer** déduction et induction, validité et solidité, et **reconnaître** les deux sophismes du « si… alors… » ;
- **relier** les principes de l'induction (généralisation, syllogisme statistique, prédiction) au vocabulaire du ML, et **repérer** un échantillon biaisé, qu'aucune taille d'échantillon ne corrige.

> 🎯 **Où tu vas t'en servir**
> - **Mini-projet :** l'examen de la partie II te fait coder `epsilon_greedy_action` et une moyenne incrémentale (CP2.11) ; le MP2 propose en extension de choisir α comme un bandit, avec ton `ucb_action` ; ton `epsilon_greedy_action` resservira au ch. 26 (`rl.py`).
> - **Entretien :** « exploration ou exploitation ? » (💼 11.E1), « A/B test ou bandit ? » (11.E2), « que dit No Free Lunch ? » (11.E3), « un biais d'échantillonnage qui a fait échouer un modèle ? » (11.E4).
> - **Métier :** recommandation, tests A/B adaptatifs, choix d'un prix : chaque fois qu'on apprend en agissant ; et la question à poser à tout dataset : « représente-t-il ceux à qui le modèle servira ? »
> - **Ce que tu sauras montrer :** `mylearn.bandit` (ε-greedy, UCB, Thompson) testé, un tournoi équitable avec barres d'erreur, et un agent qui fait quatre fois moins de regret qu'UCB1.
> - **Si tu n'as que 20 minutes ce soir :** la mise en bouche du notebook, 🔮 11.13, ✏️ 11.7, les dix premières flashcards.

## L'essentiel en 10 lignes

1. Selon Domingos (2012), tout algorithme d'apprentissage combine une **représentation** (ce qu'il peut exprimer), une **évaluation** (la mesure qui dit si une solution est bonne) et une **optimisation** (la méthode qui cherche une bonne solution).
2. Ce qu'une représentation ne peut pas exprimer ne s'apprend pas ; ce qu'elle peut exprimer ne s'apprend pas forcément. Plus de puissance, c'est aussi plus de risque de surapprendre (ch. 9).
3. Trois nombres à ne pas confondre : l'**objectif** du projet (des euros, des minutes), la **métrique** qui juge le modèle, la **loss** que l'optimiseur fait baisser. Optimiser, c'est améliorer, pas atteindre l'optimum ; et **No Free Lunch** dit qu'aucun algorithme ne gagne sur tous les problèmes.
4. Le **conditionnement opérant** classe les conséquences d'une action : on **ajoute** (positif) ou on **retire** (négatif) un stimulus, pour **renforcer** ou **punir** l'action. C'est l'ancêtre de l'apprentissage par renforcement.
5. Un **bandit manchot** à $K$ bras est le plus petit problème de renforcement : l'agent doit **explorer** (essayer les bras mal connus) et **exploiter** (jouer le meilleur connu).
6. ε-greedy explore au hasard, UCB là où l'incertitude est grande, Thompson en proportion de la probabilité d'avoir raison. On les compare par leur **regret**, ce que l'on perd à ne pas jouer toujours le meilleur bras.
7. Une **déduction** donne une conclusion **nécessairement** vraie si les prémisses le sont ; une **induction**, une conclusion seulement **probable**, que de nouvelles observations peuvent renverser. Le ML induit.
8. Un raisonnement est **valide** si sa forme garantit la conclusion, **solide** s'il est valide et que ses prémisses sont vraies. « Si X alors Y ; Y ; donc X » est un sophisme : affirmer le conséquent.
9. L'induction va d'un **échantillon** à une **population** ; elle suppose un échantillon **représentatif** (en ML : des exemples i.i.d., sans **dérive** entre l'entraînement et le service).
10. L'erreur type mesure le **hasard** du tirage, pas les défauts de la **collecte** : un échantillon biaisé reste biaisé, quelle que soit sa taille.

![La carte du chapitre : trois blocs reliés par des flèches. 1, ce qu'un modèle peut apprendre (représentation, évaluation, optimisation, No Free Lunch) ; 2, apprendre par essais (action, récompense, explorer ou exploiter, ε-greedy, UCB, Thompson, regret) ; 3, juger une conclusion (déduction nécessaire, induction probable, échantillon représentatif, biais de collecte)](figures/carte_ch11.png)

*À regarder : le chapitre va de ce qu'un modèle peut apprendre (1) à la façon dont il apprend en agissant (2), puis à ce que valent ses conclusions (3).*

## 11.1 · Pourquoi ce chapitre ?

Un modèle de ML passe son temps à conclure : « ce client va résilier », « cette radio montre une fracture ». Deux questions précèdent ce chapitre de très loin. Qu'est-ce qu'une machine peut apprendre, et comment ? Et quand une conclusion tirée de données est-elle justifiée ? Le chapitre y répond avec trois outils : la décomposition de Domingos, qui dit de quoi est fait un algorithme d'apprentissage (§11.2) ; le **bandit manchot**, le plus petit problème où un agent apprend par essais et erreurs, que tu programmes dans `mylearn` (§11.7) ; et la distinction entre déduction et induction, qui dit ce que vaut une conclusion (§11.3 à §11.6).

Si tu ne l'as pas encore fait, joue d'abord la **mise en bouche** du notebook : trente tirages d'un bandit à trois bras, à la main. Tout ce qui suit sur les bandits met des mots et des formules sur ce que tu y auras fait.

## 11.2 · Les trois étapes de l'apprentissage

Pedro Domingos (📄 11.12) décompose ainsi tout algorithme : quel qu'il soit, apprendre combine trois ingrédients.

| Ingrédient | La question qu'il règle | Perceptron (ch. 10) | Régression linéaire (ch. 9) | k-means (ch. 7) |
|---|---|---|---|---|
| **Représentation** | Quelles solutions peut-on exprimer ? | un hyperplan $\mathbf{w}\cdot\mathbf{x} + b = 0$ | une droite (ou un plan) $\hat{y} = \mathbf{w}\cdot\mathbf{x} + b$ | $k$ centroïdes |
| **Évaluation** | Comment juge-t-on une solution ? | les exemples mal classés ($y z \le 0$), à travers la loss $\max(0, -y z)$ (ch. 10) | l'erreur quadratique moyenne | l'inertie |
| **Optimisation** | Comment cherche-t-on une bonne solution ? | la règle de correction après chaque erreur | une formule (moindres carrés) ou la descente de gradient | l'algorithme de Lloyd |

Un même ingrédient se combine avec d'autres. L'hyperplan du perceptron, jugé par la cross-entropy et cherché par descente de gradient, devient la **régression logistique** ; jugé par la largeur de la marge entre les classes, il devient le **SVM** (les deux au ch. 13). La représentation est la même, l'algorithme ne l'est plus.

> ✋ **Arrête-toi — une représentation trop étroite** — Une régression linéaire sur la seule variable $x$ reçoit un million de points de la parabole $y = x^2$, sans bruit. Trouvera-t-elle la parabole ?
> Écris ta réponse avant de lire la suite.
>
> <details><summary>Réponse</summary>
>
> Non : elle ne sait écrire que des droites, et aucune quantité de données n'y change rien. Il faut changer la représentation (ajouter la feature $x^2$, ch. 9).
>
> </details>

### 11.2.1 · La représentation

La **représentation**, c'est l'ensemble des solutions qu'un algorithme est capable d'écrire : la forme de ses paramètres et la façon dont on les lit. Un perceptron écrit une frontière droite et rien d'autre (ch. 10) ; un k-means, $k$ centroïdes (ch. 7). Si la bonne réponse est hors de cet ensemble, l'algorithme en donnera au mieux une approximation. On parle de **puissance de représentation** (*representational power*) ; au ch. 9, on disait la capacité ou la complexité d'un modèle. Cette puissance a un prix, on l'a vu au ch. 9 avec le polynôme de degré 15 qui suivait le bruit ; et une représentation taillée pour ses données, comme les convolutions pour les images (ch. 21), apprend avec moins d'exemples qu'une représentation générique.

On range ce qu'un système peut apprendre en boîtes emboîtées : ce qui est **représentable** ; ce qui est **apprenable en théorie** ; ce qui est **apprenable en pratique**, avec des ressources finies ; ce qui est **apprenable efficacement**, avec les ressources dont on dispose. On ne peut pas stocker tous les chiffres de π, en nombre infini, mais on peut stocker un programme qui les calcule : une représentation peut être un **calcul**, pas seulement une table. Les ouragans de l'an prochain sont représentables (on peut préparer les cases : date de formation, vent maximal…), mais pas apprenables aujourd'hui.

> 🧮 **Rappel maths — compter ce qu'une représentation peut contenir**
>
> **L'idée.** Un nombre fini de bits n'écrit qu'un nombre fini de valeurs ; et un modèle d'une famille donnée n'exprime qu'une partie des fonctions possibles.
>
> **La formule.** Avec $n$ bits, on écrit $2^n$ valeurs : de 0 à $2^n - 1$ sans signe, de $-2^{n-1}$ à $2^{n-1} - 1$ en **complément à deux** (la convention des processeurs pour les entiers signés). Une **fonction booléenne** de $n$ entrées binaires choisit 0 ou 1 pour chacune des $2^n$ combinaisons d'entrées : il y en a $2^{2^n}$.
>
> **Sur un exemple.** 16 bits donnent 65 536 valeurs, de 0 à 65 535, ou de $-32\ 768$ à $32\ 767$. Pour deux entrées, il y a $2^{2^2} = 16$ fonctions booléennes ; un perceptron n'en représente que 14, les fonctions **à seuil** : toutes sauf XOR et sa négation (ch. 10, ✏️ 11.1).

> ⚠️ **Piège classique — « On ne peut jamais savoir si un programme s'arrête »** — Le théorème de Turing (1936) ne dit pas cela. Pour un programme **précis** et une entrée **précise**, la réponse existe (oui ou non), et on sait souvent la démontrer : `while True: pass` ne s'arrête jamais, un programme sans boucle s'arrête toujours. Ce qui est impossible, c'est un **algorithme unique** qui répondrait juste, en un temps fini, pour **tous** les couples (programme, entrée). La fonction « ce programme s'arrête-t-il sur cette entrée ? » est donc représentable (chaque réponse tient en un bit), mais aucun système ne l'apprendra exactement. Et regarder un programme tourner ne prouve jamais qu'il ne s'arrêtera pas.

### 11.2.2 · L'évaluation

Sous le seul mot d'« erreur » se cachent trois nombres qui ne jouent pas le même rôle :
- la **loss** (*fonction de perte*), le nombre que l'optimiseur fait baisser pendant l'entraînement : cross-entropy, erreur quadratique… Elle doit se prêter à l'optimisation, souvent être dérivable (ch. 5) ;
- la **métrique**, le nombre qui juge le modèle sur la validation ou le test : accuracy, precision, recall, F1 (ch. 3 ; ces noms restent en anglais, « précision » serait ambigu). Elle parle le langage du problème, mais elle est souvent en escalier : une petite modification des poids ne change pas le nombre d'exemples bien classés, sa dérivée est nulle presque partout, et la descente de gradient n'en tire rien ;
- l'**objectif**, ce que le projet cherche vraiment : réduire les fraudes, le temps d'attente, un coût.

> ✋ **Arrête-toi — trois nombres, trois rôles** — Un service de livraison prédit les délais. Classe chacun en objectif, métrique ou loss : (1) « 95 % des colis livrés en moins de 30 minutes » ; (2) l'erreur absolue moyenne des délais prédits, sur la validation ; (3) l'erreur quadratique que la descente de gradient fait baisser.
> Écris ta réponse avant de lire la suite.
>
> <details><summary>Réponse</summary>
>
> (1) objectif, (2) métrique, (3) loss. La figure qui suit les range dans cet ordre : le métier, puis le juge du modèle, puis ce que l'optimiseur voit.
>
> </details>

![Trois boîtes en chaîne : l'objectif du projet (fraude : perdre moins de 20 000 euros par mois) traduit en une métrique (recall des fraudes au moins 0,9 à precision au moins 0,5), à laquelle se substitue une loss (cross-entropy avec un poids 10 sur les fraudes)](figures/objectif_metrique_loss.png)

*À regarder : les trois « erreurs » ne vivent pas au même endroit du projet ; chaque flèche est un choix qu'on peut rater.*

On entraîne donc sur une loss qui sert de **substitut** (*surrogate*) à la métrique, et on choisit la métrique qui traduit le mieux l'objectif.

> ⚠️ **Piège classique — accuracy, precision et recall mélangés** — « N'appeler fraude que ce qui en est vraiment une » est la définition de la **precision** (parmi les alertes, la part de vraies fraudes), pas de l'accuracy. « Ne laisser passer presque aucune fraude », c'est le **recall** (parmi les vraies fraudes, la part détectée). L'accuracy compte toutes les bonnes réponses, fraudes et transactions normales confondues : avec 1 % de fraudes, un modèle qui ne détecte rien a 99 % d'accuracy (ch. 3).

### 11.2.3 · L'optimisation

En ML, **optimiser** un modèle, c'est le rendre meilleur pas à pas ; rien ne dit qu'il deviendra **optimal**, c'est-à-dire impossible à améliorer (pour un critère donné). Une descente de gradient s'arrête là où plus aucun petit pas ne fait baisser la loss : un **minimum local**, pas forcément le **minimum global** (ch. 5). Tu peux alléger ton vélo, changer ses pneus et ses vitesses, chaque réglage le rend meilleur, mais il ne deviendra pas un train.

Le ch. 19 présentera une dizaine d'**optimiseurs** (SGD, Adam…). Le théorème **No Free Lunch** (« pas de repas gratuit ») explique pourquoi aucun ne gagne partout. Démontré par Wolpert et Macready (1997) pour l'optimisation, et par Wolpert (1996) pour l'apprentissage supervisé, il dit qu'**en moyenne sur tous les problèmes possibles**, tous les algorithmes se valent : ce qu'un algorithme gagne sur une famille de problèmes, il le perd sur une autre.

Ce théorème est souvent mal cité. Il ne dit pas qu'un algorithme ne fait pas mieux qu'un autre sur **ton** problème. Il dit qu'un algorithme ne gagne que parce que ses hypothèses (son **biais inductif** : préférer les frontières lisses, les modèles simples, les fonctions qui changent peu d'un point voisin à l'autre) correspondent à la structure des problèmes qu'on lui donne. Sans hypothèse sur ce qu'on n'a pas vu, rien ne permet de préférer une prédiction à une autre.

> 🕰️ **Mise à jour (2026) — No Free Lunch et les choix par défaut** — **En 2018 :** on citait le théorème pour dire qu'on choisit l'optimiseur selon le problème, par expérience ou par essais. · **Aujourd'hui :** le théorème est vrai, mais il fait la moyenne sur tous les problèmes possibles, même ceux sans aucune structure. Sur les problèmes réels, quelques choix par défaut dominent : AdamW pour entraîner les réseaux, les arbres boostés pour les données tabulaires, que des modèles de fondation (TabPFN, 2025) battent sur les petits jeux. · **Faut-il quand même l'apprendre ?** Oui : il explique pourquoi on compare toujours plusieurs méthodes, sur ses données, en validation (ch. 8). · *Sources :* repliées ci-dessous.
>
> <details><summary>Les détails, et les sources</summary>
>
> AdamW : Loshchilov et Hutter (ICLR 2019). Les arbres de décision boostés battaient encore l'apprentissage profond sur les 45 datasets tabulaires de taille moyenne (environ 10 000 exemples) de Grinsztajn, Oyallon et Varoquaux (NeurIPS 2022). En 2025, TabPFN, pré-entraîné sur des millions de datasets synthétiques, a dépassé les arbres boostés sur des jeux d'au plus 10 000 exemples (Hollmann et coll., *Nature*, 2025) ; sa version 2.5 (novembre 2025) monte à 50 000 exemples et 2 000 features. *Sources :* [Wolpert et Macready (1997)](https://ieeexplore.ieee.org/document/585893) ; [Wolpert (1996)](https://mlanthology.org/neco/1996/wolpert1996neco-lack) ; [Loshchilov et Hutter (2019)](https://arxiv.org/abs/1711.05101) ; [Grinsztajn et coll. (2022)](https://arxiv.org/abs/2207.08815) ; [Hollmann et coll. (2025)](https://www.nature.com/articles/s41586-024-08328-6) ; [Grinsztajn et coll. (2025)](https://arxiv.org/abs/2511.08667).
>
> </details>

## 11.7 · Apprendre par essais : du conditionnement opérant au bandit manchot ⏩

Un enfant qui apprend à nager ne lit pas de manuel : il essaie, boit la tasse, recommence, et ses gestes changent selon ce qui suit chacun d'eux. Les **behavioristes** (Thorndike, puis B. F. Skinner) ont étudié cet apprentissage en ne regardant que les comportements et leurs conséquences. La **loi de l'effet** : un comportement suivi d'une conséquence satisfaisante tend à se répéter. Le **conditionnement opérant** classe ces conséquences en croisant deux questions : on ajoute ou on retire quelque chose ? le comportement devient-il plus fréquent ou plus rare ? Le ch. 26 en tirera l'**apprentissage par renforcement**.

> ✋ **Arrête-toi — quelle case ?** — Sur un chantier bruyant, mettre un casque supprime le vacarme, et l'ouvrier le remet de plus en plus volontiers. Renforcement ou punition ? Positif ou négatif ?
> Écris ta réponse avant de lire la suite.
>
> <details><summary>Réponse</summary>
>
> Renforcement négatif : on **retire** un stimulus (le bruit), et le comportement devient **plus** fréquent. « Négatif » veut dire « retiré », pas « désagréable ».
>
> </details>

| | **Ajouter** un stimulus (« positif ») | **Retirer** un stimulus (« négatif ») |
|---|---|---|
| **Renforcer** : le comportement devient plus fréquent | **renforcement positif** (récompense) : un « j'aime » sous une photo publiée | **renforcement négatif** (soulagement) : ouvrir son parapluie arrête la pluie sur ta tête, tu l'ouvres plus vite la fois suivante |
| **Punir** : le comportement devient moins fréquent | **punition positive** : la clôture électrique d'un enclos | **punition négative** (pénalité) : un retrait de points sur le permis |

> ⚠️ **Piège classique — « Négatif » ne veut pas dire « désagréable »** — **Positif** veut dire « on ajoute » et **négatif** « on retire », rien d'autre. Le renforcement négatif n'est donc pas une punition : il **augmente** un comportement. Et le retrait de points sur le permis est une **punition négative** (on retire quelque chose), même s'il est désagréable. C'est l'erreur la plus fréquente sur ce sujet.

On présente parfois l'entraînement d'un perceptron comme une **punition positive** : on n'agit qu'après une erreur, on **ajoute** une correction aux poids, pour rendre les erreurs plus rares. L'analogie est lâche (un changement de poids n'est pas un stimulus que l'apprenant perçoit) ; ce qui en reste de solide, c'est la loi de l'effet. L'agent d'un bandit manchot en est l'exemple le plus pur.

### Le bandit manchot

Un **bandit manchot** (*multi-armed bandit*) est une rangée de machines à sous. Chaque **bras** $a$ donne, quand on le tire, une récompense aléatoire de moyenne $q_\ast(a)$, que l'agent ne connaît pas. À chaque pas $t$, l'agent choisit un bras $A_t$ et reçoit une récompense $R_t$ ; son but est d'accumuler le plus de récompenses possible en $T$ pas. C'est le dilemme de toute décision sous incertitude, celui de la mise en bouche : **exploiter** le bras qui semble le meilleur, ou **explorer** un bras mal connu qui est peut-être meilleur ? Un agent qui n'explore jamais peut rester bloqué sur un bras médiocre (🔮 11.13) ; un agent qui explore trop gaspille ses tirages.

> ✋ **Arrête-toi — une moyenne sans mémoire** — Un bras a donné une moyenne $Q = 0{,}5$ sur ses 4 premiers tirages. Le 5ᵉ rapporte 1. Que vaut la nouvelle moyenne, et as-tu besoin des 4 premières récompenses pour la calculer ?
> Écris ta réponse avant de lire la suite.
>
> <details><summary>Réponse</summary>
>
> $0{,}5 + \frac{1}{5}(1 - 0{,}5) = 0{,}6$, soit $(4 \times 0{,}5 + 1)/5$. Non : $Q$ et le nombre de tirages suffisent.
>
> </details>

> 🧮 **Rappel maths — estimer : la moyenne incrémentale**
>
> **L'idée.** On estime la valeur d'un bras par la moyenne de ses récompenses, et l'on corrige cette moyenne à chaque tirage d'une fraction de l'écart entre la récompense reçue et l'estimation.
>
> **La formule.** Après la $n$-ième récompense $R$ du bras : $Q \leftarrow Q + \frac{1}{n}(R - Q)$ (démonstration en ∂ 11.2). Avec un **pas constant** $\alpha \in\ ]0, 1]$ à la place de $1/n$, $Q$ devient une moyenne qui donne plus de poids aux récompenses récentes, utile si les bras changent avec le temps.
>
> **Sur un exemple.** Récompenses 4, 2, 6 : $Q$ vaut 4, puis $4 + \frac{1}{2}(2 - 4) = 3$, puis $3 + \frac{1}{3}(6 - 3) = 4$, la moyenne des trois.

> ✋ **Arrête-toi — combien d'exploitation ?** — Un agent ε-greedy joue le meilleur bras connu avec la probabilité $1 - \varepsilon$, et un bras au hasard parmi les $K$ sinon. Avec $\varepsilon = 0{,}3$, $K = 5$ et des estimations justes, quelle est la probabilité qu'il joue le meilleur bras ?
> Écris ta réponse avant de lire la suite.
>
> <details><summary>Réponse</summary>
>
> $0{,}7 + 0{,}3/5 = 0{,}76$ : en explorant, il tombe aussi sur le meilleur bras une fois sur cinq.
>
> </details>

> 🧮 **Rappel maths — choisir : ε-greedy et UCB**
>
> **L'idée.** ε-greedy explore **au hasard** une petite fraction du temps, pour toujours ; UCB explore **là où l'incertitude est grande** : il ajoute à chaque estimation un bonus qui diminue à mesure que le bras est tiré (l'*optimisme face à l'incertitude*).
>
> **La formule.** ε-greedy : avec la probabilité $1 - \varepsilon$, le bras d'estimation maximale (ex aequo tirés au sort), sinon un bras uniforme parmi les $K$ ; le meilleur bras est joué avec la probabilité $1 - \varepsilon + \varepsilon/K$, et le regret croît **linéairement**. UCB (*upper confidence bound*) : chaque bras jamais tiré d'abord, puis $\arg\max_a \left[Q_t(a) + c\sqrt{\ln t \thinspace/\thinspace N_t(a)}\right]$. La variante UCB1 (Auer et coll., 2002), pour des récompenses entre 0 et 1, prend $c = \sqrt{2}$ et garantit un regret qui ne croît que comme $\ln T$.
>
> **Sur un exemple** ($c = 2$, $t = 25$). Le bras 0 a $Q = 0{,}60$ après 20 tirages, le bras 1 $Q = 0{,}50$ après 4 ; $\ln 25 \approx 3{,}22$ ; bonus $2\sqrt{3{,}22/20} \approx 0{,}80$ et $2\sqrt{3{,}22/4} \approx 1{,}79$ ; scores $1{,}40$ et $2{,}29$ : UCB joue le bras 1, que le glouton ($c = 0$) aurait délaissé.

Une troisième idée évite de régler un $\varepsilon$ ou un $c$ : tenir, pour chaque bras, une **loi** de ce que pourrait être sa probabilité de succès, et la mettre à jour par Bayes après chaque tirage (ch. 4). C'est l'**échantillonnage de Thompson** (1933).

![Échantillonnage de Thompson sur trois bras de Bernoulli, pas après pas : les trois lois Beta se redessinent, un tirage par bras apparaît en tirets, le plus grand est joué, la récompense s'affiche, et la loi du bras joué se resserre ; à droite, les tirages de chaque bras ; après 200 pas, le meilleur bras a été joué 185 fois et sa loi est un pic étroit autour de sa vraie valeur](figures/anim_thompson.gif)

*Regarde les deux mauvais bras : après quelques échecs, leur loi glisse vers la gauche et leur tirage ne gagne presque plus jamais, alors que la loi du bras 2 se resserre en pic. — [version fixe](figures/anim_thompson.png) · [pas à pas](figures/anim_thompson_pas.png) · à ton rythme dans le notebook (cellule 🎞️)*

> 🧮 **Rappel maths — l'échantillonnage de Thompson**
>
> **L'idée.** Chaque bras est une pièce biaisée dont on ignore le biais. À chaque pas, on **tire au hasard** un biais plausible pour chaque bras, et l'on joue le bras dont le tirage est le plus grand : chaque bras est ainsi joué avec la probabilité qu'il soit le meilleur, compte tenu des données.
>
> **La formule.** Pour des récompenses 0 ou 1 et un prior uniforme, après $s$ succès et $f$ échecs, le posterior de la probabilité de succès d'un bras est $\mathrm{Beta}(1 + s, 1 + f)$ (ch. 4). On tire $\theta_a \sim \mathrm{Beta}(1 + s_a, 1 + f_a)$ pour chaque bras (`rng.beta(1 + s, 1 + f)`), et l'on joue $\arg\max_a \theta_a$. Agrawal et Goyal (2012) ont montré que son regret ne croît, lui aussi, que comme $\ln T$.
>
> **Sur un exemple.** La figure ci-dessous : trois bras de 6 succès et 4 échecs, 1 et 1, 18 et 22. Le bras 1, presque inconnu, a sa chance ; le bras 2, assez bien connu et médiocre, presque plus.

![Échantillonnage de Thompson : trois posteriors Beta, un tirage par bras, et la probabilité de jouer chaque bras](figures/thompson.png)

*À regarder : en (b), le bras 1, presque jamais tiré, est joué une fois sur trois ; le bras 2, tiré 40 fois avec un taux de succès médiocre, une fois sur dix.*

> ✋ **Arrête-toi — un regret de tête** — Trois bras de moyennes $0{,}2$, $0{,}6$ et $0{,}5$. Un agent joue les bras 1, 1, 0, puis 2. Que vaut son regret (calculé avec les moyennes) ?
> Écris ta réponse avant de lire la suite.
>
> <details><summary>Réponse</summary>
>
> $0 + 0 + 0{,}4 + 0{,}1 = 0{,}5$ : chaque tirage coûte l'écart entre le meilleur bras (0,6) et le bras joué.
>
> </details>

> 🧮 **Rappel maths — mesurer : le regret**
>
> **L'idée.** Le regret est le manque à gagner : ce qu'on a perdu, en espérance, à ne pas jouer toujours le meilleur bras. Il ne décroît jamais ; une bonne stratégie le fait croître de moins en moins vite.
>
> **La formule.** Le regret (ici le *pseudo-regret*) après $T$ pas : $\sum_{t=1}^{T} \big(q_\ast - q_\ast(A_t)\big)$. Il se calcule avec les **moyennes** des bras, pas avec les récompenses tirées : il juge les décisions, pas la chance.
>
> **Sur un exemple.** Bras de moyennes $0{,}1$, $0{,}4$ et $0{,}7$ ; jouer les bras 0, 2, 2 puis 1 coûte $0{,}6 + 0 + 0 + 0{,}3 = 0{,}9$.

Les trois stratégies ne règlent pas le compromis de la même façon : ε-greedy explore au hasard et sans fin ; UCB explore là où l'incertitude est la plus grande, de façon déterministe ; Thompson explore en proportion de la probabilité d'avoir raison. Laquelle gagne dépend du problème et de l'horizon $T$ (encore No Free Lunch) : tu les compareras en 🔬 11.26, avant le défi 🏆 11.27. Une **initialisation optimiste**, enfin, pousse même un glouton à explorer : des estimations de départ très supérieures à toute récompense font essayer chaque bras, dont l'estimation redescend ensuite (🔮 11.22).

Dans un vrai problème de renforcement, la récompense est souvent **rare** et **retardée** (une partie gagnée ou perdue, à la fin) : savoir quelle action l'a méritée est l'une des grandes difficultés du ch. 26. Le bandit, où chaque action reçoit sa récompense tout de suite, est le terrain où l'on comprend le mieux l'exploration.

> 🕰️ **Mise à jour (2026) — des bandits aux modèles de langage** — **En 2018 :** l'apprentissage par renforcement était renvoyé au ch. 26. · **Aujourd'hui :** les bandits sont une brique courante des produits en ligne : recommandation d'articles traitée comme un **bandit contextuel** (Yahoo!, 2010), tests A/B **adaptatifs** qui envoient plus de visiteurs vers la variante qui gagne, souvent par échantillonnage de Thompson. La récompense a aussi changé les modèles de langage : InstructGPT par **renforcement à partir de retours humains** (RLHF), puis les modèles de raisonnement entraînés sur des récompenses vérifiables. · **Faut-il quand même l'apprendre ?** Oui : exploration et récompense sont la base de tout ce qui précède. · *Sources :* repliées ci-dessous.
>
> <details><summary>Les détails, et les sources</summary>
>
> Chez Yahoo!, sur plus de 33 millions d'événements, un algorithme de type UCB qui tient compte du profil du lecteur a augmenté les clics de 12,5 % par rapport à un bandit qui l'ignore. Russo et coll. (2018) donnent un tutoriel complet de l'échantillonnage de Thompson. Les sorties d'InstructGPT, entraîné avec une récompense apprise à partir de classements faits par des annotateurs, étaient préférées à celles de GPT-3 avec 100 fois moins de paramètres (Ouyang et coll., NeurIPS 2022) ; DeepSeek-R1 apprend par renforcement avec des récompenses vérifiables (encadré du §11.6). *Sources :* [Li et coll. (2010)](https://arxiv.org/abs/1003.0146) ; [Russo et coll. (2018)](https://arxiv.org/abs/1707.02038) ; [Ouyang et coll. (2022)](https://arxiv.org/abs/2203.02155).
>
> </details>

## 11.3 · Déduction et induction ⏩

Un modèle conclut ; reste à savoir ce que vaut sa conclusion. Deux façons de raisonner se partagent le terrain. La **déduction** part de ce qu'on tient pour vrai et en tire ce qui s'ensuit forcément ; l'**induction** part de ce qu'on a observé et en tire ce qui est probablement vrai au-delà. Un modèle de ML fait les deux : il induit une règle pendant l'entraînement, puis l'applique à chaque nouveau cas, comme on applique une prémisse (§11.6).

> ✋ **Arrête-toi — déduction ou induction ?** — « Les 200 dernières livraisons de ce fournisseur étaient conformes ; donc la prochaine le sera. » Déduction ou induction ? La conclusion peut-elle être fausse alors que les 200 observations sont exactes ?
> Écris ta réponse avant de lire la suite.
>
> <details><summary>Réponse</summary>
>
> Induction : la conclusion est seulement probable, et la 201ᵉ livraison peut être défectueuse sans qu'aucune observation soit fausse.
>
> </details>

| | Déduction | Induction |
|---|---|---|
| Point de départ | des prémisses (des règles, des faits) | des observations |
| Lien entre prémisses et conclusion | **nécessaire** : si les prémisses sont vraies, la conclusion ne peut pas être fausse | **probable** : la conclusion peut être fausse même si toutes les observations sont exactes |
| Une nouvelle observation… | ne change rien à la validité | peut renverser la conclusion |
| En ML | appliquer une règle, vérifier une preuve, un programme | apprendre un modèle à partir d'exemples |

> ⚠️ **Piège classique — « Déduire, c'est aller du général au particulier »** — C'est un raccourci d'école. « Tout chat est un félin, tout félin est carnivore, donc tout chat est carnivore » est une déduction qui va du général au général ; « les 100 pommes que j'ai goûtées étaient sucrées, donc la prochaine le sera » une induction qui va du particulier au particulier. Ce qui distingue vraiment les deux, c'est la **nécessité** contre la **probabilité**. Quant au cycle « théorie, prédictions, données », c'est la **méthode hypothético-déductive** des sciences, qui mêle les deux : l'hypothèse naît souvent d'une induction, on en **déduit** des prédictions testables, puis on les confronte aux données.

## 11.4 · La déduction

La forme la plus dépouillée de la déduction est le **syllogisme** : deux prémisses, puis une conclusion. « Tout félin est carnivore ; tout chat est un félin ; donc tout chat est carnivore. » Un raisonnement est **valide** si la conclusion découle de la forme des prémisses, quoi qu'elles disent : c'est une question de logique, pas de vérité. Il est **solide** (*sound*) s'il est valide **et** que ses prémisses sont vraies ; c'est seulement alors que la conclusion est garantie vraie. *Mini-exemple :* « Tout nombre pair est divisible par 4 ; 6 est pair ; donc 6 est divisible par 4 » est valide (même forme que le syllogisme des chats), mais pas solide : la majeure est fausse, et la conclusion aussi. Un raisonnement non valide, lui, ne garantit rien, même si sa conclusion est vraie.

Le raisonnement qui sert le plus en data science part d'un « si… alors… » (on parle de **syllogisme conditionnel**). Deux formes sont valides : *modus ponens* (« s'il pleut, la route est mouillée ; il pleut ; donc la route est mouillée ») et *modus tollens* (« s'il pleut, la route est mouillée ; la route est sèche ; donc il ne pleut pas »). Deux formes ne le sont pas, ce sont des **sophismes** : **affirmer le conséquent** (« la route est mouillée, donc il pleut » : un arrosage suffit) et **nier l'antécédent** (« il ne pleut pas, donc la route est sèche »). Le *modus tollens* est la logique du test : si une hypothèse prédit un résultat et que le résultat n'arrive pas, l'hypothèse tombe.

> ✋ **Arrête-toi — un diagnostic trop rapide** — « Si le modèle surapprend, l'écart entre l'accuracy d'entraînement et celle de validation est grand. L'écart est grand. Donc le modèle surapprend. » Ce raisonnement est-il valide ?
> Écris ta réponse avant de lire la suite.
>
> <details><summary>Réponse</summary>
>
> Non : c'est affirmer le conséquent. Une validation qui ne ressemble pas à l'entraînement (une dérive, un découpage raté) creuse aussi l'écart.
>
> </details>

Pour un programme, la validité est une aubaine : elle se vérifie en manipulant des symboles, sans rien savoir des chats ni des félins. L'annexe repliée « Logique pour curieux », en fin de fiche, montre comment, avec les syllogismes catégoriques, leurs sophismes et un diagramme de Venn. Attention à l'erreur inverse : repérer un sophisme ne réfute pas sa conclusion, qui peut être vraie pour d'autres raisons ; le raisonnement ne l'établit pas, voilà tout.

> ⚠️ **Piège classique — l'hypothèse du monde clos** — « Par élimination, c'est forcément l'un des deux » suppose que la liste des possibles était complète. On l'appelle l'**hypothèse du monde clos** ; si elle est fausse, la conclusion tombe, même avec une élimination parfaite. Un classifieur la fait aussi : entraîné sur les dix chiffres, il range une lettre dans l'un des dix. Et l'élimination ne dit pas plus qu'elle ne prouve : si le coupable est l'un des cinq et que trois sont innocents, on sait seulement qu'**au moins l'un** des deux restants est coupable, pas qu'ils sont complices.

## 11.5 · L'induction ⏩

Une **induction** fait un pari : ce qui a été vrai de tous les cas observés le sera aussi des autres. Pendant des siècles, les Européens n'avaient vu que des cygnes blancs, et « tous les cygnes sont blancs » semblait acquis ; à la fin du XVIIᵉ siècle, des explorateurs en ont vu des noirs en Australie. Des milliers de cygnes blancs ne démontraient pas la règle ; **un seul** cygne noir l'a réfutée (Karl Popper en a fait le cœur de sa philosophie des sciences). Et chaque observation était exacte : personne n'avait mal raisonné. En déduction valide, c'est impossible ; en induction, c'est le risque normal, qu'on réduit en multipliant et en variant les observations, sans jamais l'annuler. La règle de Bayes (ch. 4) chiffre la confiance : chaque observation met à jour la probabilité de l'hypothèse.

On formalise l'induction avec quatre mots : la **population** (tout ce qu'on pourrait observer), l'**échantillon** (*sample set*, quelques membres tirés **au hasard** de la population : un ensemble, au sens statistique du ch. 2, et non une ligne du dataset comme au ch. 1), l'**individu** (un membre) et une **propriété** que possède une partie de la population. Trois principes en découlent. Exemple : une entreprise tire au hasard 400 e-mails de sa messagerie, dont 48 sont des spams, soit 12 %.

| Principe | De… à… | Exemple |
|---|---|---|
| **Généralisation** | de l'échantillon à la population | environ 12 % de tous les e-mails reçus sont des spams |
| **Syllogisme statistique** | de la population à un individu | si 12 % des e-mails sont des spams, un e-mail tiré au hasard dans la messagerie a 12 % de chances d'en être un |
| **Prédiction** | de l'échantillon au prochain individu observé | le prochain e-mail tiré au hasard a environ 12 % de chances d'être un spam (un bayésien parti d'un prior uniforme dirait $(48 + 1)/(400 + 2)$, presque la même chose : 🔁 11.R3) |

On sous-entend d'ordinaire « probablement » ou « environ » dans la conclusion. Les trois principes reposent sur la même hypothèse : l'échantillon est **représentatif** de la population (ch. 8).

> ✋ **Arrête-toi — la précision d'une généralisation** — Sur 100 e-mails tirés au hasard, 20 sont des spams. À combien de points près la part de spams de toute la messagerie est-elle connue, à deux erreurs types près ?
> Écris ta réponse avant de lire la suite.
>
> <details><summary>Réponse</summary>
>
> L'erreur type vaut $\sqrt{0{,}2 \times 0{,}8 / 100} = 0{,}04$ : à 8 points près, entre 12 % et 28 % environ.
>
> </details>

> 🧮 **Rappel maths — combien vaut une généralisation ?**
>
> **L'idée.** Une proportion mesurée sur un échantillon aléatoire varie d'un tirage à l'autre ; l'erreur type mesure cette variation. Elle mesure le hasard du tirage, pas les défauts de la collecte.
>
> **La formule.** Une proportion $\hat{p}$ mesurée sur $n$ individus tirés au hasard a une **erreur type** $\mathrm{SE} = \sqrt{\hat{p}(1-\hat{p})/n}$ (ch. 8) ; la vraie proportion est très probablement à moins de $2\ \mathrm{SE}$. Pour la prédiction, la **règle de succession** de Laplace (ch. 4) donne $(h+1)/(n+2)$ après $h$ cas positifs sur $n$, avec un prior uniforme.
>
> **Sur un exemple.** 48 spams sur 400 : $\mathrm{SE} = \sqrt{0{,}12 \times 0{,}88 / 400} \approx 0{,}016$, soit environ 9 % à 15 % ; la règle de succession donne $49/402 \approx 0{,}122$. Aucune de ces formules ne corrige un échantillon **biaisé**.

### 11.5.1 · Le vocabulaire inductif du ML ⏩

Les mots « généraliser » et « prédire » du ML viennent directement de ces principes. Un modèle **généralise** bien s'il transporte ce qu'il a appris sur le jeu d'entraînement (l'échantillon) aux données qu'il rencontrera en service (la population). Il **prédit** quand il attribue une valeur (un label, un nombre) à un nouvel exemple.

Le principe de généralisation est exactement l'hypothèse qu'on fait en entraînant un modèle : le jeu d'entraînement est représentatif des données futures. En statistique : les exemples sont **indépendants et identiquement distribués** (i.i.d.), tirés de la même loi que les données de service. Elle est fausse plus souvent qu'on ne le croit : la population change avec le temps (on parle de **dérive des données**, *distribution shift*), la collecte privilégie certains cas, le test ressemble trop à l'entraînement (fuite, ch. 8). Chaque fois, l'induction perd son fondement.

### 11.5.2 · Les sophismes inductifs ⏩

L'induction étant souple, elle offre beaucoup de façons de se tromper. Les logiciens leur ont donné des noms ; un data scientist les rencontre sous la forme de quatre histoires.

> ✋ **Arrête-toi — plus de données ?** — Une appli de course à pied estime le niveau moyen des coureurs du pays à partir des sorties que ses utilisateurs enregistrent. Si elle avait dix fois plus d'utilisateurs, son estimation deviendrait-elle juste ?
> Écris ta réponse avant de lire la suite.
>
> <details><summary>Réponse</summary>
>
> Non : ceux qui enregistrent leurs sorties sont des coureurs plus motivés que la moyenne. Plus de données rendent l'estimation plus stable, pas plus juste : le biais est dans la collecte.
>
> </details>

1. **Les survivants.** Une banque étudie ses clients actuels pour savoir quels profils remboursent bien. Les clients refusés, ou partis après un incident, ne sont pas dans ses données : le modèle apprend sur ceux qui ont « survécu » au filtre. *Nom classique : échantillon biaisé (biais du survivant).*
2. **La dérive.** Un modèle de détection de fraude perd 2 points de recall chaque mois depuis six mois ; l'équipe parle de « mauvais mois ». Les fraudeurs ont changé de méthode : l'induction faite il y a un an ne tient plus, et refuser de le voir est une seconde erreur. *Nom classique : induction paresseuse, sur fond de dérive.*
3. **Le label de l'hôpital.** Un modèle détecte une pneumonie sur des radios venues de deux hôpitaux, dont l'un soigne surtout des cas graves. Il apprend à reconnaître l'hôpital (un marqueur dans un coin de l'image) plutôt que la maladie, et s'effondre dans un troisième hôpital. *Nom classique : corrélation prise pour une cause, propre à l'échantillon.*
4. **Les trois clients allemands.** « Nos trois premiers clients allemands ont résilié : les Allemands n'aiment pas le produit. » Trois cas, et sans doute une autre explication (un partenaire commun, une traduction ratée). *Nom classique : généralisation hâtive.*

Le notebook en fait l'expérience sur les manchots (🔬 11.17) : un petit échantillon se trompe par hasard, et l'erreur type le dit ; un échantillon pris sur une seule île se trompe par biais, et aucune taille ne le corrige. En ML, ces erreurs ont des noms techniques : l'**overfitting** est une généralisation hâtive (trop de paramètres pour trop peu d'exemples) ; une évaluation sur un test qui ne ressemble pas aux données de service repose sur un échantillon biaisé ; retirer du test les cas où le modèle échoue est une sélection des données favorables ; ignorer une dérive persistante est une induction paresseuse.

<details>
<summary>Les huit noms classiques et leurs définitions usuelles (pour le quiz Q10 et 🔬 11.18)</summary>

| Sophisme | Définition usuelle | Exemple |
|---|---|---|
| **Généralisation abusive** (*faulty generalization*) | conclure sur tous les cas à partir de quelques-uns ; c'est la famille de la suivante | « nos trois premiers clients allemands ont résilié : les Allemands n'aiment pas le produit » |
| **Généralisation hâtive** (*hasty generalization*) | conclure à partir de trop peu d'observations, ou de cas non représentatifs | « deux clients sont partis après la hausse de prix : la hausse fait fuir les clients » |
| **Induction paresseuse** (*slothful induction*), aussi appelée **appel à la coïncidence** | refuser la conclusion qu'imposent des données nombreuses et nettes (« c'est le hasard ») | « le modèle échoue sur toutes les images de nuit depuis un an, mais c'est une coïncidence » |
| **Échantillon biaisé** (*biased sample*) | l'échantillon n'est pas représentatif, à cause de la façon dont il a été collecté | estimer l'usage d'Internet par un sondage en ligne |
| **Exception écrasante** (*overwhelming exception*) | une généralisation exacte, mais assortie de tant d'exceptions qu'il n'en reste presque rien | « ce médicament n'a aucun effet secondaire, sauf chez les enfants, les seniors, les femmes enceintes et les insuffisants rénaux » |
| **Vivacité trompeuse** (*misleading vividness*) | une anecdote frappante pèse plus que des statistiques nombreuses | un crash d'avion très médiatisé fait croire l'avion plus dangereux que la voiture |
| **Plaidoyer spécial** (*special pleading*) | réclamer pour son cas une exception à une règle qu'on applique aux autres, sans justification | « les sondages qui donnent mon candidat perdant sont mal faits, les autres sont fiables », sans autre critère |
| **Sélection des données favorables** (*cherry picking*) | ne garder que les observations qui confirment, écarter les autres comme « erronées » | retirer du test les images où le modèle se trompe, « des cas à part » |

Ne pas confondre l'échantillon biaisé, un défaut de **collecte** qui trompe même un observateur honnête, avec le **biais de confirmation**, qui consiste à voir ce qu'on veut voir dans des données correctes.

</details>

## 11.6 · Raisonnement combiné ⏩

Une déduction a besoin de prémisses, et celles qui parlent du monde ne tombent pas du ciel. Prends « tout métal conduit l'électricité ; le titane est un métal ; donc le titane conduit l'électricité ». La forme est valide. Mais d'où vient la majeure ? De mesures faites sur un très grand nombre d'échantillons de métaux : c'est une **induction**, qu'aucun calcul ne garantit. Si l'on découvrait demain un métal isolant, le raisonnement resterait valide, mais il cesserait d'être solide : le risque n'est pas dans la forme, il est dans la majeure.

On distingue pour cela deux sortes de prémisses. Une prémisse **rationnelle** se sait vraie par la seule raison, en mathématiques ou en logique : « la somme de deux nombres pairs est paire ». Une prémisse **empirique** se sait vraie par l'observation : « les clients résilient plus en janvier ». Une conclusion déduite d'une prémisse empirique hérite de son incertitude : la chaîne ne vaut pas mieux que son maillon inductif.

En ML, les deux raisonnements se combinent de la même façon. L'**entraînement** est une induction : des exemples, on tire une règle (« un e-mail dont le score dépasse 0,8 est un spam »). L'**utilisation** du modèle applique cette règle à un nouveau cas, comme une prémisse majeure : la conclusion n'est pas plus sûre que la règle apprise, et elle s'effondre si les données de service ne ressemblent plus à celles de l'entraînement.

> 🕰️ **Mise à jour (2026) — les modèles qui « raisonnent »** — **En 2018 :** on parlait de déduction et d'induction pour des algorithmes classiques, qui suivent des règles explicites. · **Aujourd'hui :** demander à un modèle de langage une **chaîne de pensée** améliore ses résultats, et des modèles « de raisonnement » sont entraînés par renforcement sur des réponses vérifiables (DeepSeek-R1, 2025). Le débat reste ouvert sur la nature de ce raisonnement. D'où les approches **neuro-symboliques**, qui confient la déduction à un moteur logique exact. · **Faut-il quand même l'apprendre ?** Oui : distinguer une déduction valide d'une conclusion plausible, c'est ce qu'il faut pour juger ces systèmes. · *Sources :* repliées ci-dessous.
>
> <details><summary>Les détails, et les sources</summary>
>
> La chaîne de pensée (les étapes intermédiaires avant la réponse) améliore nettement l'arithmétique et la logique (Wei et coll., NeurIPS 2022). Avec DeepSeek-R1-Zero, entraîné par renforcement sans aucun exemple de raisonnement écrit par des humains, la vérification de ses propres étapes émerge d'elle-même (DeepSeek-AI, *Nature*, 2025). Sur GSM-Symbolic, changer seulement les nombres d'un problème fait varier les scores, et ajouter une phrase qui semble utile mais ne sert pas fait chuter les scores jusqu'à 65 % (Mirzadeh et coll., ICLR 2025). AlphaGeometry résout 25 des 30 problèmes de géométrie d'olympiade de son test (Trinh et coll., *Nature*, 2024) ; AlphaGeometry 2 résout 84 % des problèmes de géométrie de l'OIM de 2000 à 2024 (Chervonyi et coll., 2025), et une version de Gemini (Deep Think) a atteint le niveau d'une médaille d'or à l'OIM 2025 en rédigeant ses preuves en langue naturelle (Google DeepMind, 2025). Un vérificateur exact, comme la force brute de 🔨 11.15, reste le seul juge d'une déduction. *Sources :* [Wei et coll. (2022)](https://arxiv.org/abs/2201.11903) ; [DeepSeek-AI (2025)](https://doi.org/10.1038/s41586-025-09422-z) ; [Mirzadeh et coll. (2025)](https://arxiv.org/abs/2410.05229) ; [Trinh et coll. (2024)](https://doi.org/10.1038/s41586-023-06747-5) ; [Chervonyi et coll. (2025)](https://arxiv.org/abs/2502.03544) ; [Google DeepMind (2025)](https://deepmind.google/discover/blog/advanced-version-of-gemini-with-deep-think-officially-achieves-gold-medal-standard-at-the-international-mathematical-olympiad/).
>
> </details>

<details>
<summary>📚 Pour aller plus loin — Logique pour curieux : syllogismes, diagrammes de Venn, Hume, Holmes (≈ 15 min)</summary>

Cette annexe est facultative ; ses exercices aussi (quiz Q7, Q8, Q11, Q12, ✏️ 11.3, 11.5, partie E du notebook).

**Le syllogisme catégorique.** Dans un syllogisme **catégorique**, chaque phrase relie deux catégories. Dans « tout félin est carnivore (prémisse **majeure** : elle contient le **prédicat** de la conclusion) ; tout chat est un félin (prémisse **mineure** : elle contient le **sujet**) ; donc tout chat est carnivore », le terme commun aux deux prémisses, « félin », est le **moyen terme** : il fait le lien, puis disparaît de la conclusion. Les logiciens remplacent les mots par des lettres : « Tout $M$ est $P$ ; tout $S$ est $M$ ; donc tout $S$ est $P$ ».

> 🧮 **Rappel maths — les quatre formes de propositions et leur distribution** — Une proposition catégorique a l'une de quatre formes, nommées par des voyelles depuis le Moyen Âge : **A** « Tout $S$ est $P$ » ; **E** « Aucun $S$ n'est $P$ » ; **I** « Quelque $S$ est $P$ » (au moins un) ; **O** « Quelque $S$ n'est pas $P$ ». Un terme est **distribué** si la proposition dit quelque chose de **tous** ses membres : A distribue son sujet ; E ses deux termes ; I aucun ; O son prédicat. Une phrase sur un individu (« Socrate est un homme ») se traite comme une universelle. Un syllogisme catégorique est valide si et seulement s'il respecte quatre règles : (1) le moyen terme est distribué au moins une fois ; (2) un terme distribué dans la conclusion l'est aussi dans sa prémisse ; (3) les deux prémisses ne sont pas toutes deux négatives ; (4) la conclusion est négative si et seulement si une prémisse l'est. Ces règles supposent, comme Aristote, que chaque catégorie a au moins un membre ; la logique moderne ne le suppose pas, et quelques formes cessent alors d'être valides. Les formes valides ont des noms médiévaux dont les voyelles sont celles de la majeure, de la mineure et de la conclusion : **Barbara** (A, A, A : le syllogisme des chats carnivores), **Celarent** (E, A, E), **Ferio** (E, I, O), ou **Darapti** (A, A, I : « tout $M$ est $P$ ; tout $M$ est $S$ ; donc quelque $S$ est $P$ », valide seulement si $M$ a au moins un membre). *Mini-exemple :* « Tout chat a quatre pattes ; toute table a quatre pattes ; donc toute table est un chat » : le moyen terme n'est jamais distribué, la règle (1) est violée.

> 🧮 **Rappel maths — vérifier un syllogisme avec un diagramme de Venn** — Trois cercles $S$, $M$ et $P$ découpent le plan en **8 régions** (figure (a)). Chaque prémisse universelle dit que des régions sont **vides** : on les grise. Chaque prémisse particulière dit qu'une région **contient au moins un élément** : on y met une croix. Le syllogisme est valide si, une fois les prémisses dessinées, la conclusion est **déjà** dessinée (b). Sinon, une région laissée libre fournit un **contre-exemple** (le point violet de (c)). Un ordinateur fait la même chose par force brute : chacune des 8 régions est vide ou non, soit $2^8 = 256$ « mondes » ; le syllogisme est valide si aucun ne rend les prémisses vraies et la conclusion fausse (🔨 11.15). Le diagramme, comme la force brute, laisse une catégorie entière vide si les prémisses le permettent : c'est la lecture moderne, sans l'hypothèse d'Aristote.

![Diagrammes de Venn : les 8 régions, un syllogisme valide et un syllogisme non valide](figures/venn.png)

*À regarder : en (b), la seule région de S qui reste possible est dans P ; en (c), le point violet est un S hors de P que les prémisses n'interdisent pas.*

### Logique 1 (§11.4.1) · Les sophismes syllogistiques

Un sophisme **formel** est une forme invalide qui a l'air valide. Voici les principales, sur des exemples simples.

| Sophisme | Forme | Exemple | Pourquoi c'est faux |
|---|---|---|---|
| **Affirmer le conséquent** | si $X$ alors $Y$ ; $Y$ ; donc $X$ | Si c'est un chat, il a quatre pattes. Cet animal a quatre pattes. Donc c'est un chat. | un chien aussi a quatre pattes |
| **Nier l'antécédent** | si $X$ alors $Y$ ; pas $X$ ; donc pas $Y$ | Si c'est un chat, il a quatre pattes. Cet animal n'est pas un chat. Donc il n'a pas quatre pattes. | idem : le chien |
| **Majeur illicite** | tout $M$ est $P$ ; aucun $S$ n'est $M$ ; donc aucun $S$ n'est $P$ | Tout chat a quatre pattes. Aucun chien n'est un chat. Donc aucun chien n'a quatre pattes. | $P$ est distribué dans la conclusion, pas dans la majeure |
| **Mineur illicite** | tout $M$ est $P$ ; tout $M$ est $S$ ; donc tout $S$ est $P$ | Tout chat a quatre pattes. Tout chat est un mammifère. Donc tout mammifère a quatre pattes. | $S$ est distribué dans la conclusion, pas dans la mineure : la baleine |
| **Moyen terme non distribué** | tout $P$ est $M$ ; tout $S$ est $M$ ; donc tout $S$ est $P$ | Tout chat a quatre pattes. Toute table a quatre pattes. Donc toute table est un chat. | le moyen terme ne relie rien |
| **Prémisses exclusives** | aucun $S$ n'est $M$ ; aucun $M$ n'est $P$ ; donc aucun $S$ n'est $P$ | Aucun chat n'est un poisson. Aucun poisson n'est un mammifère. Donc aucun chat n'est un mammifère. | deux négations n'établissent aucun lien |

Le **syllogisme disjonctif** part d'un « ou » : « le serveur est en panne ou le réseau est coupé ; le serveur fonctionne ; donc le réseau est coupé » est valide, même si le « ou » permet les deux. C'est la forme inverse, « $A$ ou $B$ ; $A$ ; donc pas $B$ », qui exige un « ou » exclusif : « le modèle surapprend ou les données sont bruitées ; il surapprend ; donc les données ne sont pas bruitées » ne tient pas. Si un syllogisme est **valide** et ses prémisses **vraies**, la conclusion est **nécessairement vraie** ; s'il n'est pas valide, il ne dit rien de la conclusion. Dire « ton argument est un sophisme, donc ta conclusion est fausse » est d'ailleurs un sophisme à son tour.

**Réduire le domaine du discours.** L'ensemble des possibilités dont parle un raisonnement s'appelle le **domaine du discours** ; enquêter, c'est le réduire, suspect par suspect, sous l'hypothèse du monde clos (§11.4). ✏️ 11.5 en fait une énigme.

**Hume et le problème de l'induction.** David Hume, empiriste (*Enquête sur l'entendement humain*, 1748), range toute connaissance en deux catégories : les **relations d'idées** (mathématiques, logique), certaines mais muettes sur le monde, et les **faits** (*matters of fact*), connus par l'expérience, qui pourraient être autrement. C'est la « fourche de Hume ». Il montre surtout qu'aucun raisonnement ne justifie l'induction : une déduction ne peut pas établir un fait contingent, et un argument tiré de l'expérience (« l'induction a toujours marché ») tourne en rond. Nous généralisons par **habitude**. C'est le **problème de l'induction**, dont le théorème No Free Lunch (§11.2.3) est un cousin mathématique. Kant (*Critique de la raison pure*, 1781) a répondu en défendant des jugements à la fois **synthétiques** (ils disent quelque chose du monde) et **a priori** (connus sans expérience), une troisième catégorie que la fourche ne prévoit pas.

### Logique 2 (§11.6.1) · Sherlock Holmes, « maître de la déduction »

Certaines maximes de Holmes sont bien déductives : « quand on a éliminé l'impossible, ce qui reste, si improbable soit-il, doit être la vérité » (*Le Signe des quatre*, 1890) décrit la réduction du domaine du discours, sous l'hypothèse que la liste des possibles est complète. Mais ses conclusions les plus spectaculaires viennent d'observations : la montre cabossée et rayée dont il conclut que son propriétaire est négligent, ou le visage de Watson dont il suit les pensées. Ce sont des **abductions** : le philosophe Charles S. Peirce a nommé ainsi l'inférence vers **la meilleure explication** d'une observation (« ces rayures s'expliquent le mieux par des pièces et des clés dans la même poche »). Une abduction est plausible, jamais certaine. Le corpus du workbook contient *Les Aventures de Sherlock Holmes* (1892) : une variante de la maxime de l'impossible (« The Beryl Coronet »), un conseil de méthode, « c'est une erreur capitale de bâtir des théories avant d'avoir des données » (« A Scandal in Bohemia »), et tu compteras en 🔨 11.14 combien de fois Holmes « déduit » ou « observe ».

</details>

## Les pièges classiques ⚠️ (récapitulatif)

| Piège | Exemple | Ce qu'il faut faire |
|---|---|---|
| confondre loss, métrique et objectif | « la loss baisse, donc le projet réussit » | vérifier que la métrique traduit l'objectif, et que la loss sert la métrique |
| croire que « négatif » veut dire « désagréable » | « le renforcement négatif est une punition » | négatif = on retire ; un renforcement augmente toujours le comportement |
| ε-greedy avec `np.argmax` et des estimations à 0 | « au début, peu importe le bras choisi » | `np.argmax` prend toujours le premier ex aequo : tirer au sort parmi les ex aequo (`argmax_random_tie`) |
| UCB sur un bras jamais tiré | « le bonus est juste très grand » | $N = 0$ divise par zéro : jouer d'abord chaque bras jamais tiré |
| Thompson avec $\mathrm{Beta}(s, f)$ | « le posterior a pour paramètres les succès et les échecs » | avec le prior uniforme, c'est $\mathrm{Beta}(1 + s, 1 + f)$ ; $\mathrm{Beta}(0, \cdot)$ n'existe même pas |
| mesurer le regret avec les récompenses tirées | « regret = récompense max observée − récompense reçue » | le pseudo-regret compare les **moyennes** $q_\ast$ et $q_\ast(A_t)$ ; il ne décroît jamais |
| confondre validité et vérité | « la conclusion est vraie, donc le raisonnement est bon » | la validité tient à la forme ; un raisonnement valide à prémisse fausse peut conclure faux |
| affirmer le conséquent | « si les labels sont bruités, l'accuracy baisse ; l'accuracy baisse, donc les labels sont bruités » | chercher les autres causes possibles avant de conclure |
| croire qu'une induction prouve | « 1 000 cas confirment la règle : elle est démontrée » | elle est probable ; un contre-exemple la réfute |
| oublier les prémisses cachées | « par élimination, c'est forcément l'un des deux » | vérifier que la liste des possibles était complète (monde clos) |
| généraliser depuis un échantillon biaisé | « avec plus de données, l'erreur disparaîtra » | l'erreur type mesure le hasard, pas la collecte : corriger la collecte |
| lire No Free Lunch comme « tout se vaut » | « aucun algorithme n'est meilleur qu'un autre » | sur tous les problèmes possibles, oui ; sur le tien, compare en validation |

## Liens avec les autres chapitres 🔗

- **0A** : `json` et `subprocess` (🛠️ 11.25) ; ensembles, `itertools` et `re` pour les exercices facultatifs de logique.
- **0B** : puissances de 2, logarithme népérien (le bonus d'UCB), espérance (la valeur $q_\ast(a)$ d'un bras).
- **Ch. 2** : échantillonnage aléatoire, proportion, loi de Bernoulli (les bandits de Bernoulli).
- **Ch. 3** : accuracy, precision et recall (§11.2.2).
- **Ch. 4** : la règle de Bayes comme formalisation de l'induction ; le posterior Beta d'une pièce, qui fait l'échantillonnage de Thompson ; la règle de succession de Laplace (rappel R3).
- **Ch. 5** : minimum local et minimum global (§11.2.3).
- **Ch. 8** : représentativité, fuite de données, stratifier ou grouper (rappel R2), erreur type d'une proportion (✏️ 11.6), validation pour comparer des méthodes.
- **Ch. 9** : puissance de représentation et overfitting ; les features polynomiales (🔬 11.18).
- **Ch. 10** : le perceptron, sa représentation (un hyperplan) et sa règle d'apprentissage (rappel R1).
- **Ch. 19** : les optimiseurs (SGD, Adam…) dont §11.2.3 annonce la variété.
- **Ch. 26** : l'apprentissage par renforcement, avec `rl.py`, qui réutilise `epsilon_greedy_action`, `argmax_random_tie` et `incremental_update`.

## Guide de lecture et de travail

**Lecture.** La fiche se lit dans l'ordre où elle est écrite : §11.1, §11.2, puis §11.7 (apprendre par essais), puis §11.3 à §11.6. Les sections marquées ⏩ sont celles du **parcours rapide** (§11.7, §11.3, §11.5, §11.5.1, §11.5.2 et §11.6) ; les autres parcours lisent toute la fiche. Les encadrés repliés (« Pour aller plus loin », « Logique pour curieux », les détails des 🕰️) sont facultatifs. Refais chaque mini-exemple sur papier, et réponds à chaque ✋ avant de déplier sa réponse.

**Parcours rapide.** La mise en bouche du notebook, les quiz (sauf Q7, Q8, Q11 et Q12) et les trois rappels, la preuve ∂ 11.2, les exercices 11.7 et 11.8, l'oral 🗣️ 11.9 et la lecture de courbes 📈 11.10, puis, dans le notebook, ta librairie de bandits (11.19 à 11.21) et l'échantillon biaisé chez les manchots (11.17), sans oublier les quatre questions d'entretien. **Parcours maths** et **parcours code** : la liste exacte est dans `docs/PARCOURS.md`.

## Pour aller plus loin

- P. Domingos, [« A few useful things to know about machine learning »](https://homes.cs.washington.edu/~pedrod/papers/cacm12.pdf), *Communications of the ACM* 55 (10), 2012 : douze leçons en dix pages, dont la décomposition représentation, évaluation, optimisation (📄 11.12).
- R. S. Sutton et A. G. Barto, [*Reinforcement Learning: An Introduction*](http://incompleteideas.net/book/the-book-2nd.html), 2ᵉ édition, MIT Press, 2018 (accès libre) : le ch. 2 est la référence sur les bandits (ε-greedy, valeurs optimistes, UCB, le banc d'essai à 10 bras de 📈 11.10) ; pour la théorie complète, T. Lattimore et C. Szepesvári, [*Bandit Algorithms*](https://tor-lattimore.com/downloads/book/book.pdf), Cambridge University Press, 2020 (édition en ligne gratuite).
- D. Russo, B. Van Roy, A. Kazerouni, I. Osband et Z. Wen, [« A Tutorial on Thompson Sampling »](https://arxiv.org/abs/1707.02038), *Foundations and Trends in Machine Learning*, 2018 : l'échantillonnage de Thompson, de la pièce biaisée aux problèmes réels.
- L. Henderson, [« The Problem of Induction »](https://plato.stanford.edu/entries/induction-problem/), *Stanford Encyclopedia of Philosophy*, révision de 2022 : Hume, et tout ce qu'on lui a répondu depuis.
- R. Zach et coll., [*forall x: Calgary*](https://forallx.openlogicproject.org/), manuel libre de logique (licence CC BY) : validité, tables de vérité et déduction naturelle, avec des exercices corrigés.

<details>
<summary>📖 Si tu lis Glassner — chapitre 11 (vol. 1, p. 394-430)</summary>

**Correspondance.** Les sections de la fiche portent les numéros du livre, mais la fiche lit son §11.7 (le conditionnement opérant) juste après le §11.2, et le prolonge par les bandits manchots, qui n'existent que dans la fiche. Le livre (37 pages, douze figures) suit l'ordre 11.1 à 11.7. Il illustre la représentation par les boîtes emboîtées de sa figure 11.1 (π, les ouragans, le problème de l'arrêt) et l'optimisation par du linge suspendu au ruban adhésif ; il raconte un meurtre dans un manoir isolé, élucidé par élimination (§11.4, figure 11.2), le syllogisme de Socrate (figures 11.3 et 11.4), cinq sophismes sur les fruits d'une boutique (figure 11.5), l'induction sur des pommes (figures 11.6 à 11.9) et huit sophismes inductifs dessinés comme des formes tirées de points d'un cercle (figures 11.10 et 11.11, que 🔬 11.18 met en équations), puis Holmes (§11.6.1) et une scène entre parents et enfants pour chaque case du conditionnement opérant (figure 11.12). Les encadrés A/E/I/O, le diagramme de Venn, l'erreur type, les définitions usuelles des sophismes inductifs, les quatre cas de data science et tout ce qui concerne les bandits n'existent que dans la fiche.

**Le livre, corrigé.** Les onze encadrés de la fiche d'origine, résumés ; le texte complet est dans `annexes/errata_livre.md#ch11`. Deux sont devenus des ⚠️ du corps (le problème de l'arrêt, accuracy et precision), deux autres y ont nourri un ⚠️ (le cycle « théorie, données » et le monde clos).

> ⚠️ **Le livre, corrigé — le problème de l'arrêt** — §11.2.1 : le livre dit impossible de prédire si un programme précis s'arrêtera sur une entrée précise ; c'est un algorithme unique, valable pour tous les couples, qui est impossible (⚠️ du §11.2.1).

> ⚠️ **Le livre, corrigé — accuracy, precision et recall mélangés** — §11.2.2 : pour un détecteur de chats, il attribue à l'accuracy la définition de la precision, et propose de pénaliser une precision faible pour obtenir du recall (⚠️ du §11.2.2).

> ⚠️ **Le livre, corrigé — ce qu'il appelle « déduction »** — §11.3 : il décrit la déduction comme le cycle « théorie, données, confirmation », qui est la méthode hypothético-déductive ; et « du général au particulier » n'est qu'une image d'école (⚠️ du §11.3).

> ⚠️ **Le livre, corrigé — une prémisse invérifiée, et une conclusion de trop** — §11.4 : l'élimination du manoir repose sur l'hypothèse du monde clos, jamais vérifiée, et la complicité finale du cuisinier et du majordome ne se déduit pas (⚠️ du §11.4).

> ⚠️ **Le livre, corrigé — le « ou » du syllogisme disjonctif** — §11.4 : il exige un « ou » exclusif, inutile pour « $A$ ou $B$ ; pas $A$ ; donc $B$ » (annexe « Logique pour curieux »).

> ⚠️ **Le livre, corrigé — deux noms venus d'une autre logique, et une boutique incohérente** — §11.4.1 : « affirmer le conséquent » et « nier l'antécédent » sont des sophismes du syllogisme conditionnel ; ses deux premiers exemples se lisent aussi comme un moyen terme non distribué et un majeur illicite. Il déclare les abricots mûrs, puis les donne comme fruit peut-être pas mûr : c'est la pêche qui convient.

> ⚠️ **Le livre, corrigé — « la conclusion est vraie ou pas »** — §11.4.1 : la phrase a perdu un morceau ; valide et prémisses vraies donnent une conclusion nécessairement vraie.

> ⚠️ **Le livre, corrigé — les écarts aux définitions usuelles** — §11.5.2 : il distingue induction paresseuse et appel à la coïncidence (un seul sophisme d'ordinaire) ; son « échantillon biaisé » est le biais de confirmation ; son « exception écrasante » est la sélection des données favorables ; son « plaidoyer spécial » est l'argument d'autorité. La fiche suit les définitions usuelles.

> ⚠️ **Le livre, corrigé — Hume, présenté de façon trompeuse** — §11.6 : il prête à Hume une préférence pour les idées rationnelles ; Hume était empiriste, et son apport est le problème de l'induction (annexe « Logique pour curieux »).

> ⚠️ **Le livre, corrigé — une date à corriger** — §11.6.1 : « The Cardboard Box » a paru dans le *Strand Magazine* en janvier 1893, pas en 1892.

> ⚠️ **Le livre, corrigé — un retour à chaque action ?** — §11.7 : en renforcement, la récompense est souvent rare et retardée, et son signe ne dit pas si un stimulus est ajouté ou retiré (§11.7 de la fiche).

**Ce que le livre fait autrement.** Il présente l'entraînement du perceptron comme une « punition positive » (repris au §11.7, avec ses limites) ; il cite No Free Lunch pour le choix de l'optimiseur (🕰️ du §11.2.3), renvoie au ch. 26 pour le renforcement (🕰️ du §11.7) et parle de déduction pour des algorithmes classiques (🕰️ du §11.6).

**Coquilles et renvois.** Voir `annexes/errata_livre.md#ch11`.

</details>
