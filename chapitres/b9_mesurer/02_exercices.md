# B9 · Mesurer sans se mentir : statistiques de l'évaluation — quiz, rappels, exercices papier, réflexion et entretien

> Écris tes réponses dans **ta copie** `mon_travail/b9_mesurer/06_mes_reponses.md` (créée par `python tools/start_chapter.py B9`), jamais dans ce fichier : il est mis à jour par Claude.
> Les réponses courtes des **quiz**, des **rappels** et des exercices ✏️ B9.1 à B9.5 se vérifient dans la **partie 0** du notebook (`wb.check`). Les questions marquées « dans ta copie », la démonstration ∂ B9.6, l'estimation 🧮 B9.7, la réflexion (🗣️ ⚖️ 📄) et l'entretien se corrigent avec `05_solutions.md`. Indices : `04_indices.md`.
> Formats de réponse : un nombre (`0.3`), `True` ou `False` pour un vrai ou faux, une lettre seule entre guillemets pour un choix (`"E"`), une liste pour plusieurs nombres (`[0.1, -0.2]`).
> Conventions du chapitre (fiche, encadré 📐) : un écart d'accuracy s'écrit en **points** (de 87,0 % à 87,5 % : 0,5 point) ; A − B dans cet ordre ; $z_{0{,}975} = 1{,}959964 \approx 1{,}96$ et $z_{0{,}80} = 0{,}841621 \approx 0{,}84$ ; un percentile se calcule comme `np.percentile` (`method="linear"`) : on trie les $n$ valeurs $x_{(0)} \le \dots \le x_{(n-1)}$, le percentile $q$ est à la position $h = \frac{q}{100}(n - 1)$, et l'on interpole entre ses deux voisines.

**Sommaire** : [🧠 Quiz](#quiz) · [🔁 Rappels](#rappels) · [✏️ ∂ 🧮 Papier-crayon](#papier) · [🗣️ ⚖️ 📄 Réflexion](#reflexion) · [💼 Entretien](#entretien) · [Exercices du notebook](#notebook)

Légende : ★ application directe · ★★ standard · ★★★ approfondi · ★★★★ défi · ⏱️ durée indicative · parcours R = rapide, M = maths, C = code.

<a id="quiz"></a>

## 🧠 Quiz

Sans la fiche, en 3 minutes chacun. Réponds vite, vérifie les réponses courtes dans la partie 0 du notebook, puis lis les explications de `05_solutions.md`.

### B9.Q1 — Une accuracy est une variable aléatoire : graine, découpage, taille du test 🧠 ⏱️ 3 min
*Fiche §209.1 · parcours R*

a) Vrai ou faux : refaire le même entraînement avec une autre graine change en général l'accuracy de test d'un gradient boosting dont chaque arbre tire ses features au hasard.
b) Lequel de ces gestes ne change **pas** l'accuracy mesurée d'un modèle déjà entraîné et figé ? (A) tirer d'autres exemples de test ; (B) calculer ensuite un bootstrap avec plus de rééchantillons ; (C) refaire le découpage entraînement-test avec une autre graine.
c) Sur un test de 2 000 exemples, pour un modèle peu sensible à sa graine, quelle source de variance domine en général ? (A) la graine de l'entraînement ; (B) le tirage des exemples du test.
d) Vrai ou faux : en moyenne, une accuracy mesurée sur un test plus grand tombe plus près de l'accuracy vraie.
e) Ton modèle fait 91,3 % sur le test ; tu relances tout (découpage, entraînement) avec une autre graine et tu obtiens 90,6 %. Quel est « le vrai » résultat ? (A) le premier ; (B) le meilleur des deux ; (C) aucun des deux : ce sont deux tirages, on rapporte la moyenne et la dispersion de plusieurs.

### B9.Q2 — L'erreur standard d'une accuracy : ce que vaut un gain de 0,5 point 🧠 ⏱️ 3 min
*Fiche §209.1 · parcours R, M*

a) L'erreur standard d'une accuracy de 0,90 mesurée sur 400 exemples, en points, à 1 décimale.
b) Par combien faut-il multiplier le nombre d'exemples du test pour diviser l'erreur standard par 2 ?
c) Une accuracy de 0,80 sur 10 000 exemples : la demi-largeur de l'intervalle normal à 95 % ($1{,}96 \times$ l'erreur standard), en points, à 1 décimale.
d) Vrai ou faux : à nombre d'exemples égal, l'erreur standard d'une accuracy est la plus grande quand l'accuracy vaut 0,5.
e) Un gain de 0,5 point sur un test de 1 000 exemples, pour une accuracy d'environ 85 % : (A) nettement plus grand que l'erreur standard d'un modèle ; (B) du même ordre que l'erreur standard d'un modèle, ou plus petit.

### B9.Q3 — Le bootstrap d'une métrique : qu'est-ce qu'on rééchantillonne ? 🧠 ⏱️ 3 min
*Fiche §209.2 · parcours R*

a) Pour l'intervalle de l'accuracy de test d'un modèle figé, on rééchantillonne : (A) les exemples du test, avec remise ; (B) les exemples d'entraînement, puis on réentraîne ; (C) les features.
b) Un rééchantillon de $n$ exemples tirés avec remise parmi $n$ contient, quand $n$ est grand, une part d'exemples **distincts** proche de $1 - 1/e$. Cette part, à 2 décimales.
c) Vrai ou faux : l'intervalle bootstrap de l'accuracy de test mesure aussi la variance due à la graine de l'entraînement.
d) Avec $\alpha = 0{,}05$, la borne basse de l'intervalle percentile est le percentile de quel ordre ? (un nombre, à 1 décimale)
e) Vrai ou faux : le bootstrap percentile donne un intervalle pour une AUC ou un F1, qui n'ont pas de formule simple d'erreur standard.

### B9.Q4 — Deux intervalles qui se chevauchent, une différence appariée qui exclut 0 : qui croire ? 🧠 ★★ ⏱️ 3 min
*Fiche §209.2 · parcours R*

a) Sur le même test, l'accuracy de A a pour intervalle [81,2 ; 84,6], celle de B [79,9 ; 83,3], et l'intervalle apparié de A − B vaut [0,3 ; 2,2] points. Vrai ou faux : on peut conclure que A bat B au niveau 5 %.
b) Pourquoi l'intervalle apparié est-il plus étroit que ne le suggèrent les deux intervalles séparés ? (A) les deux modèles se trompent souvent sur les mêmes exemples : leurs scores montent et descendent ensemble d'un rééchantillon à l'autre ; (B) il utilise plus de rééchantillons ; (C) il écarte les exemples difficiles.
c) À chaque rééchantillon, le bootstrap apparié tire : (A) un même jeu d'indices pour A et pour B ; (B) un jeu d'indices pour A, un autre pour B.
d) Un modèle comparé à lui-même par bootstrap apparié donne l'intervalle : (A) [0 ; 0] ; (B) un intervalle centré sur 0, d'une largeur d'environ quatre erreurs standard.
e) Vrai ou faux : pour une RMSE, un intervalle apparié de A − B tout entier négatif dit que A est meilleur.

### B9.Q5 — McNemar et permutation : seuls les désaccords comptent ; bien lire une p-valeur 🧠 ⏱️ 3 min
*Fiche §209.3 · parcours R*

A et B sont notés sur 500 exemples : 430 réussis par les deux, 40 ratés par les deux, 20 réussis par A seul, 10 par B seul.

a) Combien d'exemples entrent dans le test de McNemar ?
b) La statistique corrigée $(|b - c| - 1)^2/(b + c)$, à 2 décimales.
c) Une p-valeur de 0,03 signifie : (A) la probabilité que A et B se valent est de 3 % ; (B) si A et B se valaient, un écart au moins aussi net arriverait environ 3 fois sur 100 ; (C) A est meilleur avec 97 % de chances.
d) Vrai ou faux : une p-valeur de 0,40 prouve que A et B se valent.
e) Vrai ou faux : sous l'hypothèse nulle, le test par permutation apparié échange les prédictions de A et de B sur un même exemple.

### B9.Q6 — Le t apparié sur des folds : pourquoi les folds ne sont pas indépendants 🧠 ★★ ⏱️ 3 min
*Fiche §209.3 · parcours M*

a) Dans une validation croisée à 10 folds, chaque jeu d'entraînement contient 9/10 des données. Quelle part **d'un jeu d'entraînement** (pas de toutes les données) l'autre jeu d'entraînement d'un tour différent contient-il aussi ? (à 2 décimales)
b) Vrai ou faux : les 10 scores des folds sont indépendants, donc $s/\sqrt{10}$ est l'erreur standard de leur moyenne.
c) Répéter 10 fois la validation croisée (100 scores) et faire un t apparié naïf : (A) le test devient plus fiable, il a plus de valeurs ; (B) le test devient trop sûr de lui et conclut trop souvent à un écart qui n'existe pas.
d) La correction de Nadeau et Bengio remplace $\frac1k$ par $\frac1k + \frac{n_{\text{test}}}{n_{\text{train}}}$ devant $s^2$. Pour 10 folds, que vaut $\frac{n_{\text{test}}}{n_{\text{train}}}$ ? (à 2 décimales)
e) Vrai ou faux : pour une validation croisée à 10 folds faite une fois, la correction multiplie la variance par environ 2,1.

### B9.Q7 — A/B test : hypothèse, taille, durée, arrêt prématuré et métrique de garde 🧠 ⏱️ 3 min
*Fiche §209.4 et §209.5 · parcours R*

a) Le bon ordre : (A) lancer le test, regarder chaque jour, s'arrêter quand c'est significatif ; (B) écrire l'hypothèse, la métrique, les gardes, la taille et la durée, lancer, analyser une fois à la date prévue.
b) Pourquoi faire durer un A/B test un nombre entier de semaines ? (A) le comportement des utilisateurs change selon le jour de la semaine ; (B) les tests statistiques l'exigent.
c) Une métrique de garde est : (A) la métrique qu'on cherche à améliorer ; (B) une métrique qui ne doit pas se dégrader (latence, désabonnements, plaintes).
d) Vrai ou faux : regarder les résultats chaque jour et s'arrêter dès que p < 0,05 garde un taux de faux positifs de 5 %.
e) Pour voir 1 point d'écart sur un taux de 50 % (niveau 5 %, puissance 80 %), il faut par groupe de l'ordre de : (A) 400 personnes ; (B) 4 000 ; (C) 40 000.

### B9.Q8 — Le jeu qui a servi à choisir, le meilleur de vingt, la fuite, le benchmark 🧠 ⏱️ 3 min
*Fiche §209.6 · parcours R*

a) Tu as choisi l'hyperparamètre en regardant le score de test, puis tu rapportes ce score de test : (A) une estimation sans biais ; (B) une estimation optimiste.
b) Vingt comparaisons au niveau 5 % alors qu'aucun écart n'existe, indépendantes : la probabilité d'au moins un faux positif, à 2 décimales.
c) Le seuil de Bonferroni pour 20 comparaisons et un niveau global de 5 %, à 4 décimales.
d) Une fuite (une feature calculée avec l'information du test) : (A) gonfle le score de test ; (B) se voit dans la largeur de l'intervalle bootstrap.
e) Vrai ou faux : essayer dix prétraitements et ne garder que celui qui donne p < 0,05 est du p-hacking, même sans intention de tricher.

<a id="rappels"></a>

## 🔁 Rappels

### B9.R1 — Ch. 8 : test par permutation sur les désaccords et p-valeur 🔁 ★ ⏱️ 5 min
*Ch. 8 (§8.6, rappel maths « test par permutation et p-valeur ») · fiche §209.3 · parcours R*

a) A et B ne sont en désaccord que sur 6 exemples : B en gagne 5, A un seul. Sous l'hypothèse nulle (chaque désaccord gagné à pile ou face), avec $D$ = (désaccords gagnés par B) − (gagnés par A), la probabilité que $|D| \ge 4$, à 2 décimales.
b) Un test par permutation de 999 permutations en trouve 24 au moins aussi extrêmes que l'écart observé. Sa p-valeur, à 3 décimales.
c) Pourquoi le $+1$ au numérateur et au dénominateur ? (A) les données observées sont l'une des permutations possibles : la p-valeur n'est jamais nulle ; (B) pour corriger le biais de la moyenne.
d) Vrai ou faux : les exemples que A et B réussissent tous les deux ne changent pas $D$.

### B9.R2 — Ch. 2 : erreur type, bootstrap et couverture d'un intervalle 🔁 ★ ⏱️ 5 min
*Ch. 2 (§2.6, le bootstrap ; erreur type et couverture) · fiche §209.1 et §209.2 · parcours R*

a) L'erreur type de la moyenne de 25 valeurs d'écart-type 10, à 1 décimale.
b) Une méthode d'intervalle à 95 % qui tient sa promesse, répétée sur 200 échantillons : combien d'intervalles contiennent la vraie valeur, à peu près ?
c) Vrai ou faux : une fois les données tirées, l'intervalle [88,1 ; 91,3] a 95 % de chances de contenir la vraie accuracy.
d) Combien de rééchantillons différents (à l'ordre près) un bootstrap peut-il tirer de 3 valeurs ?

### B9.R3 — Ch. 15 : validation croisée imbriquée : pourquoi le score du gagnant est optimiste 🔁 ★ ⏱️ 5 min
*Ch. 15 (`GridSearchCV`, validation croisée imbriquée) · fiche §209.6 · parcours R*

a) `GridSearchCV(...).best_score_` est : (A) une estimation sans biais du score sur des données nouvelles ; (B) le meilleur score de validation parmi les réglages essayés, donc optimiste.
b) Une validation croisée imbriquée 5 × 3 (5 folds externes, 3 internes) sur une grille de 8 réglages : combien d'ajustements, sans compter les réentraînements du meilleur réglage ?
c) Vrai ou faux : la boucle externe de la validation croisée imbriquée sert à estimer le score de toute la procédure de choix, pas à choisir.
d) Plus la grille essaie de réglages, plus `best_score_` est : (A) optimiste ; (B) pessimiste ; (C) inchangé.

<a id="papier"></a>

## ✏️ ∂ 🧮 Papier-crayon

### Ex B9.1 — Erreur standard d'une accuracy : un gain de 0,5 point sur 2 000 exemples ✏️ ★ ⏱️ 15 min
**Objectif :** juger un gain de 0,5 point avec l'erreur standard, d'abord d'un modèle, puis d'une différence.
**Prérequis :** ch. 2 (erreur type) · fiche §209.1 (« L'erreur standard d'une accuracy », « Ce que vaut un gain de 0,5 point ») · **Parcours :** R, M

Le modèle A fait 87,0 % d'accuracy sur 2 000 exemples de test, le modèle B 86,5 % sur les mêmes 2 000 exemples.

a) L'erreur standard de l'accuracy de A, en points, à 2 décimales.
b) La demi-largeur de l'intervalle normal à 95 % de A ($1{,}96$ erreur standard), en points, à 2 décimales.
c) La borne basse de cet intervalle, en %, à 2 décimales.
d) Vrai ou faux : le gain de 0,5 point est plus grand que l'erreur standard de A.
e) Si les deux accuracies avaient été mesurées sur **deux** tests différents de 2 000 exemples, l'erreur standard de leur différence serait $\sqrt{\operatorname{SE}_ A^2 + \operatorname{SE}_ B^2}$. Sa valeur, en points, à 2 décimales.
f) Le rapport $z$ = 0,5 point divisé par cette erreur standard de la différence, à 2 décimales.
g) Combien d'exemples de test faudrait-il pour que l'erreur standard d'**une** accuracy de 87 % vaille 0,25 point ? (un nombre entier, arrondi au-dessus)

Dans ta copie : pourquoi le calcul e) est-il trop pessimiste quand les deux modèles sont notés sur les **mêmes** exemples, et quel calcul faut-il faire à la place (B9.2, B9.3) ?

### Ex B9.2 — Bootstrap apparié à la main : huit exemples, quatre rééchantillons ✏️ ★★ ⏱️ 20 min
**Objectif :** dérouler un bootstrap apparié à la main et voir ce que change l'appariement.
**Prérequis :** ch. 2 (bootstrap) · fiche §209.2 (« Rééchantillonner les exemples du test », « La différence de deux modèles : apparier ») · **Parcours :** M

Huit exemples de test, numérotés 0 à 7 : la vérité $y = (1, 0, 1, 1, 0, 1, 0, 1)$, les prédictions de A $(1, 0, 1, 0, 0, 1, 1, 1)$ et celles de B $(1, 1, 1, 0, 0, 0, 0, 1)$. Quatre rééchantillons ont été tirés avec remise (les indices des exemples) : r1 = (0, 1, 1, 3, 5, 6, 6, 7) ; r2 = (2, 2, 3, 4, 4, 5, 7, 7) ; r3 = (0, 3, 3, 5, 6, 6, 6, 1) ; r4 = (1, 1, 1, 2, 4, 5, 5, 0).

a) L'accuracy de A sur les huit exemples, à 3 décimales.
b) La différence d'accuracy A − B sur les huit exemples, à 3 décimales.
c) L'accuracy de A sur le rééchantillon r1, à 3 décimales.
d) Les différences A − B sur r1, r2, r3 et r4 (les mêmes indices pour A et B), une liste de 4 nombres à 3 décimales.
e) La moyenne de ces quatre différences, à 4 décimales.
f) Un bootstrap **non apparié** prendrait A sur un rééchantillon et B sur un autre : l'accuracy de A sur r1 moins celle de B sur r2, à 3 décimales.
g) Le percentile 2,5 des quatre différences de d), calculé comme `np.percentile`, à 2 décimales.
h) Le percentile 97,5, à 2 décimales.

Dans ta copie : pourquoi quatre rééchantillons ne suffisent-ils pas, et combien en prend-on en pratique ? Sur r1, l'exemple 6 apparaît deux fois : qu'est-ce que cela change pour A et pour B ? Pourquoi f) peut-il donner un signe opposé à b) alors que A est meilleur sur ces huit exemples ?

### Ex B9.3 — McNemar à la main : la table des désaccords, la statistique corrigée et le test exact ✏️ ★★ ⏱️ 20 min
**Objectif :** appliquer McNemar, dans sa version corrigée et dans sa version exacte, et savoir laquelle choisir.
**Prérequis :** ch. 8 (permutation sur les désaccords) · fiche §209.3 (« McNemar », rappel maths sur la loi binomiale) · **Parcours :** R, M

Deux classifieurs sont notés sur 1 200 exemples : les deux ont raison sur 1 030, les deux ont tort sur 98, A seul a raison sur 47, B seul sur 25. Pour e), $P(\chi^2_1 > x) = \operatorname{erfc}(\sqrt{x/2})$ et $\operatorname{erfc}(1{,}75) \approx 0{,}01333$.

a) L'accuracy de A, à 4 décimales.
b) L'accuracy de B, à 4 décimales.
c) Le nombre de désaccords $b + c$.
d) La statistique corrigée $(|b - c| - 1)^2/(b + c)$, à 3 décimales.
e) La p-valeur du χ² corrigé, à 4 décimales.
f) Vrai ou faux : la différence est significative au niveau 5 %.
g) La statistique **sans** correction de continuité, $(b - c)^2/(b + c)$, à 3 décimales.
h) Un autre cas : $b = 6$, $c = 1$. La p-valeur du test **exact**, $\min\big(1, 2 \cdot P(\operatorname{Bin}(7, \tfrac12) \le 1)\big)$, à 3 décimales.
i) Vrai ou faux : dans le cas h), le test du χ² serait aussi valable.

Dans ta copie : pourquoi les 1 128 exemples d'accord ne comptent-ils pas ? Écris la phrase de rapport pour a) à f).

### Ex B9.4 — t apparié sur dix folds, puis corrigé à la manière de Nadeau et Bengio ✏️ ★★ ⏱️ 20 min
**Objectif :** calculer un t apparié sur des folds, puis sa version corrigée, et voir la conclusion changer.
**Prérequis :** ch. 8 (validation croisée) · fiche §209.3 (« Le t apparié sur des folds, et sa correction », rappel outil sur la loi de Student) · **Parcours :** M

Une validation croisée à 10 folds donne, fold par fold, la différence d'accuracy A − B, en points : 1,2 ; 0,4 ; 2,4 ; −0,9 ; 1,5 ; 0,8 ; 1,1 ; −0,6 ; 0,9 ; 2,2. Le quantile à 97,5 % de la loi de Student à 9 degrés de liberté vaut 2,262.

a) La moyenne $\bar d$, à 1 décimale.
b) L'écart-type corrigé $s$ (divisé par $k - 1$), à 3 décimales.
c) Le t naïf $\bar d/(s/\sqrt{10})$, à 2 décimales.
d) Vrai ou faux : $|t|$ dépasse 2,262 (le t naïf conclut à un écart au niveau 5 %).
e) Le t corrigé $\bar d/\sqrt{(\frac{1}{10} + \frac{1}{9}) \cdot s^2}$, à 2 décimales.
f) Vrai ou faux : le t corrigé dépasse 2,262.
g) Le facteur par lequel la correction multiplie la variance de la moyenne, $(\frac{1}{10} + \frac19)/\frac{1}{10}$, à 2 décimales.

Dans ta copie : lequel des deux croire, et pourquoi ? Que faudrait-il pour trancher (pense à un test à part et à McNemar) ?

### Ex B9.5 — Puissance et taille : combien d'exemples pour voir 2 points, et combien de jours d'A/B test ✏️ ★★ ⏱️ 20 min
**Objectif :** calculer la taille d'un test de deux proportions pour une puissance donnée, puis la durée d'un A/B test.
**Prérequis :** Ex B9.1 · fiche §209.4 (« Combien d'exemples ») et §209.5 (« Le protocole ») · **Parcours :** R, M

Niveau 5 % (bilatéral), puissance 80 % : $z_{0{,}975} = 1{,}959964$, $z_{0{,}80} = 0{,}841621$ ; $n = \left(z_{0{,}975}\sqrt{2\bar p\bar q} + z_{0{,}80}\sqrt{p_1q_1 + p_2q_2}\right)^2/(p_2 - p_1)^2$ par groupe, arrondi à l'entier supérieur (fiche, 209.4).

a) Deux groupes indépendants, $p_1 = 0{,}85$, $p_2 = 0{,}87$ : $n$ par groupe.
b) Le nombre total d'exemples des deux groupes.
c) Pour un écart d'un seul point ($p_2 = 0{,}86$) : $n$ par groupe.
d) Un site marchand convertit 3,0 % de ses visiteurs ; on veut voir une hausse à 3,3 %. $n$ par groupe.
e) Le site reçoit 12 000 visiteurs par jour, répartis à parts égales entre A et B. Combien de jours faut-il (un jour entamé compte) ?
f) Arrondi à un nombre entier de semaines : combien de jours dure le test ?

Dans ta copie : comparer a) et c) : quelle loi retrouves-tu ? Pourquoi arrondir la durée à des semaines entières ? Que vaut la règle de pouce $16 \cdot p(1-p)/\text{écart}^2$ pour a), et pourquoi s'écarte-t-elle un peu ?

### Ex B9.6 — Le meilleur de m modèles identiques : le biais du maximum et la borne de Bonferroni ∂ ★★★ ⏱️ 30 min
**Objectif :** démontrer pourquoi le gagnant d'une sélection est optimiste, et ce que garantit Bonferroni.
**Prérequis :** Ex B9.1 · ch. 2 (espérance, indépendance) · fiche §209.6 (« Le meilleur de vingt ») · **Parcours :** M

$m$ modèles ont la **même** accuracy vraie $p$ ; leurs accuracies de validation $\hat p_1, \dots, \hat p_m$ sont des variables aléatoires d'espérance $p$. On garde $\hat p_{\max} = \max_j \hat p_j$.

1. Montre que $\mathbb{E}[\hat p_{\max}] \ge p$, et que l'inégalité est stricte dès que deux $\hat p_j$ peuvent différer. (Indication : $\hat p_{\max} \ge \hat p_1$.)
2. Si les $\hat p_j$ étaient indépendantes et de loi normale $\mathcal{N}(p, \sigma^2)$, $\mathbb{E}[\hat p_{\max}] \approx p + c_m \cdot \sigma$ avec $c_{20} \approx 1{,}87$. Avec $p = 0{,}60$ et 300 exemples de validation, de combien le gagnant de vingt paraît-il meilleur, en points ? Pourquoi le vrai biais est-il plus petit quand les modèles se trompent sur les mêmes exemples ?
3. Le gagnant est réévalué sur un test **indépendant** de la validation. Montre que l'espérance de son score de test vaut $p$ : le test à part supprime le biais.
4. $m$ tests au niveau $\alpha$, sous l'hypothèse nulle. Montre que la probabilité d'au moins un faux positif vaut $1 - (1 - \alpha)^m$ s'ils sont indépendants, et qu'elle reste toujours inférieure ou égale à $m\alpha$, même s'ils ne le sont pas. (Indication : la probabilité d'une réunion est au plus la somme des probabilités.)
5. En déduis que le seuil $\alpha/m$ (Bonferroni) garantit une probabilité d'au moins un faux positif inférieure ou égale à $\alpha$. Que coûte cette garantie ?

### Ex B9.7 — Fermi : annoter un jeu de test qui départage deux modèles à un point près 🧮 ★★ ⏱️ 15 min
**Objectif :** estimer la taille, le temps et le coût d'un jeu de test capable de voir un écart d'un point.
**Prérequis :** Ex B9.5 · fiche §209.4 (« Combien d'exemples ») · **Parcours :** R, M

Ton équipe compare deux classifieurs de tickets de support, autour de 90 % d'accuracy ; elle veut savoir si le nouveau gagne **un point**. Il n'y a pas de test annoté : il faut le faire annoter. Estime, en donnant chaque hypothèse :

1. le nombre de tickets à annoter si l'on comparait les deux modèles sur deux échantillons **différents** (règle de pouce de 209.4) ;
2. le même nombre pour une comparaison **appariée** sur les mêmes tickets, si les deux modèles sont en désaccord sur 6 % des tickets ($n \approx 7{,}85 \cdot r/\delta^2$, fiche 209.4) ;
3. le temps d'annotation (30 secondes par ticket, deux annotateurs par ticket pour vérifier l'accord) et le coût à 25 € de l'heure ;
4. ce que tu proposerais si le budget ne permet que 1 500 tickets : quel écart pourrait-on voir, et que faudrait-il écrire dans le rapport ?

<a id="reflexion"></a>

## 🗣️ ⚖️ 📄 Réflexion

### Ex B9.8 — « +0,5 point, on déploie ? » : répondre à une manager en cinq lignes 🗣️ ★ ⏱️ 10 min
**Objectif :** expliquer sans jargon pourquoi un petit gain ne se déploie pas sur un seul chiffre.
**Prérequis :** fiche §209.1 et §209.7 · **Parcours :** R

Ta manager, qui n'est pas statisticienne, a vu le tableau de bord : le nouveau modèle de détection de fraude fait 94,2 % contre 93,7 % pour l'actuel, sur 800 transactions de test. Elle veut le déployer lundi. Réponds-lui en cinq lignes au plus, sans « p-valeur », « bootstrap » ni « intervalle de confiance ». Ta réponse doit faire apparaître (1) une image de pourquoi 0,5 point sur 800 transactions ne prouve rien ; (2) ce que tu vas mesurer, en mots simples ; (3) ce qu'il faudrait pour trancher (combien de transactions, ou quelle autre mesure) ; (4) ce qui compte vraiment pour l'entreprise, au-delà de l'accuracy (les fraudes manquées, les clients bloqués) ; (5) une proposition qui respecte son envie d'avancer.

### Ex B9.9 — Arrêter un A/B test dès que p < 0,05, publier la meilleure graine : où commence la tricherie ? ⚖️ ★★ ⏱️ 20 min
**Objectif :** distinguer l'erreur de méthode, la négligence et la tricherie dans un résultat chiffré, et dire ce qu'on doit à ceux qui le liront.
**Prérequis :** fiche §209.5 et §209.6 · **Parcours :** R

Trois situations (inventées pour l'exercice). Pour chacune, réponds dans ta copie : qu'est-ce qui ne va pas, techniquement ? Est-ce une erreur de méthode, une négligence ou une tricherie, et qu'est-ce qui fait la différence ? Qui en subit les conséquences ? Que faut-il faire, et qu'aurait-il fallu écrire avant ?

1. **Le A/B test pressé.** Une équipe produit teste un nouveau modèle de recommandation prévu pour quatre semaines. Au sixième jour, p = 0,03 ; le responsable arrête le test, annonce « +2,1 % de revenus » au comité de direction et généralise le modèle.
2. **La meilleure graine.** Pour un article, un doctorant entraîne son réseau avec dix graines ; il rapporte la meilleure (93,4 %), sans dire qu'il y en a eu dix, et compare à la baseline d'un autre article, qui n'en a lancé qu'une.
3. **Le sous-groupe.** Une start-up de santé teste son modèle de dépistage : aucun gain significatif sur l'ensemble des patients. Elle découpe alors les résultats par âge, sexe, région et appareil de mesure, trouve un sous-groupe (les femmes de plus de 60 ans d'une région) où p = 0,02, et en fait le titre de sa plaquette commerciale.

Pour finir : écris les cinq lignes d'un « plan d'analyse » que l'équipe 1 aurait dû rédiger avant de lancer son test.

### Ex B9.10 — Dietterich (1998) : « Approximate Statistical Tests for Comparing Supervised Classification Learning Algorithms » 📄 ★★★ ⏱️ 40 min
**Objectif :** lire l'article qui a fixé les habitudes de comparaison de classifieurs, et en tirer ce qui vaut encore.
**Prérequis :** Ex B9.3, B9.4 · fiche §209.3 · **Parcours :** M

T. G. Dietterich, *Neural Computation* 10 (7), 1998, p. 1895-1923 ([DOI 10.1162/089976698300017197](https://doi.org/10.1162/089976698300017197) ; une version d'auteur circule librement). Lis l'abstract, l'introduction, la section qui présente les cinq tests et la conclusion ; regarde la figure qui compare les taux d'erreur de type I des tests. Réponds dans ta copie :

1. Quelle question précise l'article pose-t-il, et pourquoi distingue-t-il comparer deux **classifieurs** (déjà entraînés) et comparer deux **algorithmes** (qui seront réentraînés) ?
2. Quels sont les cinq tests étudiés ? Lequel recommande-t-il quand on ne peut entraîner qu'une fois, et lequel quand on peut entraîner dix fois ?
3. Pourquoi le t apparié sur des découpages aléatoires répétés a-t-il un taux d'erreur de type I trop élevé ? Relie sa réponse à 209.3 et à 🔬 B9.19.
4. Qu'apporte la correction de Nadeau et Bengio (2003), venue après ?
5. Ce qui a changé depuis : des tests de plusieurs milliers d'exemples, des réseaux qui coûtent cher à réentraîner, la variance des graines. Quelle partie de l'article reste la plus utile pour ton projet final ?

<a id="entretien"></a>

## 💼 Entretien

Réponds à voix haute en une minute, puis compare avec `05_solutions.md` : réponse modèle et relances possibles.

### B9.E1 — Ton nouveau modèle gagne 0,5 point d'accuracy : le mets-tu en production ? 💼 ★★ ⏱️ 10 min
*Fiche §209.1, §209.2, §209.7 · parcours R*

« Votre nouveau modèle fait 0,5 point d'accuracy de mieux que celui en production. Vous le déployez ? »

### B9.E2 — Comment compares-tu deux modèles de façon rigoureuse ? 💼 ★★ ⏱️ 10 min
*Fiche §209.2, §209.3 · parcours R*

« Comment décidez-vous qu'un modèle est meilleur qu'un autre, de façon rigoureuse ? »

### B9.E3 — Comment dimensionnes-tu et mènes-tu un A/B test ? 💼 ★★ ⏱️ 10 min
*Fiche §209.4, §209.5 · parcours R*

« Nous voulons tester votre modèle de recommandation en production. Comment organisez-vous l'A/B test ? »

### B9.E4 — Tu as essayé vingt variantes et la meilleure gagne 2 points : que rapportes-tu ? 💼 ★★ ⏱️ 10 min
*Fiche §209.6, §209.7 · parcours R*

« Vous avez essayé vingt variantes ; la meilleure fait 2 points de mieux que la baseline sur votre validation. Que rapportez-vous à l'équipe ? »

<a id="notebook"></a>

## Exercices du notebook

Ces exercices sont dans `03_notebook.ipynb`, en cinq parties de difficulté croissante : **la variance** d'une métrique (B9.11, B9.12), **les intervalles** (B9.13 à B9.15), **les tests** (B9.16 à B9.19), **la puissance et l'A/B test** (B9.20 à B9.22), **les pièges et le rapport** (B9.23 à B9.26). La partie 0, en fin de notebook, vérifie les réponses courtes de ce fichier.

| ID | Titre | Type | ★ | ⏱️ | 🚀 |
|---|---|---|---|---|---|
| B9.11 | D'où vient la variance d'une accuracy : graine, découpage, taille du test | 🔬 | ★★ | 25 | |
| B9.12 | Prédire : seize fois plus de rééchantillons, une accuracy de 99 % : que devient l'intervalle ? | 🔮 | ★ | 10 | |
| B9.13 | bootstrap_ci et paired_bootstrap_diff | 🔨 | ★★ | 35 | |
| B9.14 | Quatre métriques, quatre intervalles : accuracy, F1 et AUC sur California classée, RMSE sur California | 📦 | ★★ | 30 | |
| B9.15 | Lire un graphique d'intervalles : chevauchement, différence appariée, conclusion | 📈 | ★★ | 15 | |
| B9.16 | mcnemar_test et permutation_test | 🔨 | ★★ | 35 | |
| B9.17 | Prédire : un point d'écart sur 2 000 exemples, McNemar le voit-il ? | 🔮 | ★ | 10 | |
| B9.18 | La fonction compare_models qui conclut trop vite : quatre erreurs à trouver | 🐛 | ★★ | 25 | |
| B9.19 | Les folds ne sont pas indépendants : faux positifs du t apparié naïf et du t corrigé | 🔬 | ★★★ | 30 | |
| B9.20 | sample_size_for_gap | 🔨 | ★★ | 20 | |
| B9.21 | La puissance par simulation : un test qui ne voit rien n'a rien prouvé | 🔬 | ★★ | 25 | |
| B9.22 | Prédire : un A/A test regardé chaque jour et arrêté dès que p < 0,05, combien de faux gagnants ? | 🔮 | ★ | 10 | |
| B9.23 | Vingt modèles de même valeur : le gagnant de la validation, revu sur un test à part | 🔬 | ★★ | 25 | |
| B9.24 | Rapporter un résultat : le tableau avec intervalles, les graines, le protocole, la fiche modèle | 📦 | ★★ | 25 | |
| B9.25 | Tester du code statistique : un test de couverture reproductible qui attrape un mutant | 🛠️ | ★★ | 20 | |
| B9.26 | Défi : prouve que ton modèle bat la baseline, ou dis honnêtement que tu ne peux pas | 🏆 | ★★★★ | 90 | |

Le notebook utilise California (classée, puis le prix pour la RMSE), Penguins (B9.18) et des données synthétiques où l'on connaît la vérité. Tout tourne sur CPU ; aucun exercice n'est marqué 🚀.
