# B9 · Mesurer sans se mentir : statistiques de l'évaluation — indices

> **Mode d'emploi.** Cherche d'abord seul pendant 15 minutes. Si tu bloques, ouvre **l'indice 1** (la direction), cherche encore 5 minutes, puis l'indice 2 (la méthode), puis l'indice 3 (presque la solution). Ouvrir un indice n'est pas un échec : c'est ne pas chercher avant qui en est un. Note dans ton journal les exercices où tu as eu besoin de l'indice 3 : ce sont eux qu'il faudra refaire dans une semaine.

**Sommaire** : [🧠 Quiz](#quiz) · [🔁 Rappels](#rappels) · [✏️ ∂ 🧮 Papier-crayon](#papier) · [🗣️ ⚖️ 📄 Réflexion](#reflexion) · [💼 Entretien](#entretien) · [Notebook](#notebook)

<a id="quiz"></a>

## 🧠 Quiz

### B9.Q1 — Une accuracy est une variable aléatoire : graine, découpage, taille du test

<details><summary>Indice 1</summary>

Relis « Trois sources de variance » (§209.1).

</details>
<details><summary>Indice 2</summary>

Pour chaque geste, demande-toi : change-t-il le **modèle**, ou les **exemples sur lesquels on le note**, ou rien des deux ? Un calcul fait après coup sur le même test ne change pas la mesure.

</details>
<details><summary>Indice 3</summary>

a) **Vrai** : un modèle qui tire des features au hasard dépend de sa graine. Pour b), lequel des trois gestes ne touche ni au modèle ni au test ? Pour c), compare l'ordre de grandeur de l'erreur standard sur 2 000 exemples (≈ 0,7 point à 90 %) à celui d'un changement de graine d'un modèle stable. Pour d), que devient $\sqrt{p(1-p)/n}$ quand $n$ grandit ? Pour e), un tirage a-t-il plus de valeur qu'un autre ?

</details>

### B9.Q2 — L'erreur standard d'une accuracy : ce que vaut un gain de 0,5 point

<details><summary>Indice 1</summary>

Relis « L'erreur standard d'une accuracy » et son rappel maths (§209.1).

</details>
<details><summary>Indice 2</summary>

$\operatorname{SE} = \sqrt{\hat p(1-\hat p)/n}$, puis × 100 pour des points. La demi-largeur de l'intervalle à 95 % vaut $1{,}96 \times \operatorname{SE}$. L'erreur standard varie comme $1/\sqrt n$.

</details>
<details><summary>Indice 3</summary>

a) $\sqrt{0{,}9 \times 0{,}1/400} = \sqrt{0{,}000225} = 0{,}015$, soit **1,5** point. Pour b), résous $1/\sqrt{kn} = \frac12 \cdot 1/\sqrt n$. Pour c), pose $1{,}96 \times \sqrt{0{,}8 \times 0{,}2/10\ 000}$, en points. Pour d), étudie $p(1-p)$ sur $[0, 1]$. Pour e), calcule $\sqrt{0{,}85 \times 0{,}15/1\ 000}$ en points et compare-le à 0,5.

</details>

### B9.Q3 — Le bootstrap d'une métrique : qu'est-ce qu'on rééchantillonne ?

<details><summary>Indice 1</summary>

Relis « Rééchantillonner les exemples du test » (§209.2).

</details>
<details><summary>Indice 2</summary>

Le modèle est figé ; seul le test est rééchantillonné, avec remise. La probabilité qu'un exemple donné ne soit jamais tiré en $n$ tirages vaut $(1 - 1/n)^n$, qui tend vers $1/e$. L'intervalle percentile coupe $\alpha/2$ de chaque côté.

</details>
<details><summary>Indice 3</summary>

a) **A** : on mesure l'incertitude due aux exemples du test, le modèle ne bouge pas. Pour b), la part des présents est $1 - (1 - 1/n)^n \to 1 - 1/e$ : calcule-la. Pour c), le modèle change-t-il d'un rééchantillon à l'autre ? Pour d), $100 \times \alpha/2$. Pour e), de quoi le bootstrap a-t-il besoin pour une métrique ?

</details>

### B9.Q4 — Deux intervalles qui se chevauchent, une différence appariée qui exclut 0 : qui croire ?

<details><summary>Indice 1</summary>

Relis « La différence de deux modèles : apparier » et son piège classique (§209.2).

</details>
<details><summary>Indice 2</summary>

C'est l'intervalle de la **différence** qui répond à la question « A bat-il B ? ». Apparier, c'est utiliser les mêmes exemples pour les deux modèles à chaque rééchantillon.

</details>
<details><summary>Indice 3</summary>

a) **Vrai** : l'intervalle apparié [0,3 ; 2,2] exclut 0, c'est lui qui décide. Pour b), pourquoi les scores de deux modèles bougent-ils ensemble d'un rééchantillon à l'autre ? Pour c), relis la définition. Pour d), que vaut A − A sur n'importe quel rééchantillon ? Pour e), quelle RMSE est meilleure, la plus petite ou la plus grande ?

</details>

### B9.Q5 — McNemar et permutation : seuls les désaccords comptent ; bien lire une p-valeur

<details><summary>Indice 1</summary>

Relis « McNemar » et « Hypothèse nulle et p-valeur » (§209.3).

</details>
<details><summary>Indice 2</summary>

$b$ = A seul a raison, $c$ = B seul a raison ; les accords ne comptent pas. La p-valeur se calcule **en supposant** $H_0$ vraie.

</details>
<details><summary>Indice 3</summary>

a) $b + c = 20 + 10 =$ **30**. Pour b), pose $(|20 - 10| - 1)^2/30$. Pour c), laquelle des trois phrases commence par « si $H_0$ était vraie » ? Pour d), un test qui ne voit rien a-t-il prouvé quelque chose ? Pour e), que fait-on à chaque permutation ?

</details>

### B9.Q6 — Le t apparié sur des folds : pourquoi les folds ne sont pas indépendants

<details><summary>Indice 1</summary>

Relis « Le t apparié sur des folds, et sa correction » et la figure des folds (§209.3).

</details>
<details><summary>Indice 2</summary>

Deux jeux d'entraînement d'une validation croisée à 10 folds partagent tout sauf leurs deux folds de test : 8/10 des données, sur les 9/10 que contient chacun. Le t naïf suppose les folds indépendants.

</details>
<details><summary>Indice 3</summary>

a) $\frac{8/10}{9/10} = \frac89 \approx$ **0,89**. Pour b), les folds partagent-ils des exemples d'entraînement ? Pour c), répéter la validation croisée apporte-t-il des exemples nouveaux ? Pour d), $n_{\text{test}}/n_{\text{train}}$ quand le test est 1/10 des données et l'entraînement 9/10. Pour e), pose $(\frac{1}{10} + \frac19)/\frac{1}{10}$.

</details>

### B9.Q7 — A/B test : hypothèse, taille, durée, arrêt prématuré et métrique de garde

<details><summary>Indice 1</summary>

Relis « Le protocole », « Regarder trop tôt » et « La métrique de garde » (§209.5), et la règle de pouce de 209.4.

</details>
<details><summary>Indice 2</summary>

Un test se prépare par écrit avant d'être lancé. Le niveau de 5 % ne vaut que pour un regard. Règle de pouce : $n \approx 16 \cdot p(1-p)/\text{écart}^2$ par groupe.

</details>
<details><summary>Indice 3</summary>

a) **B** : tout se fixe avant. Pour b), les utilisateurs du lundi ressemblent-ils à ceux du samedi ? Pour c), une garde protège contre quoi ? Pour d), chaque regard est-il une chance de plus de franchir le seuil ? Pour e), pose $16 \times 0{,}25/0{,}01^2$.

</details>

### B9.Q8 — Le jeu qui a servi à choisir, le meilleur de vingt, la fuite, le benchmark

<details><summary>Indice 1</summary>

Relis tout §209.6.

</details>
<details><summary>Indice 2</summary>

Un score sur des exemples qui ont servi à choisir est celui d'un gagnant. La probabilité qu'aucun des $m$ tests indépendants ne se trompe vaut $(1 - \alpha)^m$. Bonferroni divise le niveau par le nombre de tests.

</details>
<details><summary>Indice 3</summary>

a) **B** : le test a servi à choisir, son score est optimiste. Pour b), pose $1 - 0{,}95^{20}$. Pour c), pose $0{,}05/20$. Pour d), un intervalle mesure-t-il une erreur de protocole ? Pour e), en quoi garder la meilleure de dix analyses ressemble-t-il au meilleur de vingt modèles ?

</details>

<a id="rappels"></a>

## 🔁 Rappels

### B9.R1 — Ch. 8 : test par permutation sur les désaccords et p-valeur

<details><summary>Indice 1</summary>

Relis le rappel maths « test par permutation et p-valeur » du ch. 8 (§8.6), et « Le test par permutation apparié » (§209.3).

</details>
<details><summary>Indice 2</summary>

Sous $H_0$, chacun des 6 désaccords est gagné par B avec probabilité 1/2 : $k$ victoires de B arrivent dans $\binom{6}{k}$ cas sur $2^6 = 64$, et $D = k - (6 - k) = 2k - 6$.

</details>
<details><summary>Indice 3</summary>

a) $|2k - 6| \ge 4$ pour $k \in \lbrace 0, 1, 5, 6\rbrace$ : $\binom60 + \binom61 + \binom65 + \binom66 = 14$ cas sur 64, soit $14/64 \approx$ **0,22**. Pour b), pose $(24 + 1)/(999 + 1)$. Pour c), les données observées font-elles partie des permutations possibles ? Pour d), que vaut $d_i$ pour un exemple réussi par les deux, échangé ou non ?

</details>

### B9.R2 — Ch. 2 : erreur type, bootstrap et couverture d'un intervalle

<details><summary>Indice 1</summary>

Relis §2.6 (le bootstrap) au ch. 2, et le glossaire : « erreur type », « couverture ».

</details>
<details><summary>Indice 2</summary>

Erreur type d'une moyenne : $\sigma/\sqrt n$. Une méthode à 95 % contient la vraie valeur dans 95 % des répétitions. Un rééchantillon de 3 valeurs, à l'ordre près, est un multiensemble de taille 3 parmi 3 valeurs : $\binom{2n-1}{n}$.

</details>
<details><summary>Indice 3</summary>

a) $10/\sqrt{25} =$ **2,0**. Pour b), pose 95 % de 200. Pour c), une fois l'intervalle calculé, la vraie valeur bouge-t-elle encore ? Pour d), pose $\binom{5}{3}$.

</details>

### B9.R3 — Ch. 15 : validation croisée imbriquée : pourquoi le score du gagnant est optimiste

<details><summary>Indice 1</summary>

Relis, au ch. 15, la validation croisée imbriquée et ce que contient `best_score_`.

</details>
<details><summary>Indice 2</summary>

`best_score_` est le maximum des scores de validation croisée des réglages essayés. Dans la validation croisée imbriquée, chaque fold externe refait une recherche complète sur ses données d'entraînement.

</details>
<details><summary>Indice 3</summary>

a) **B** : c'est un maximum, donc optimiste. Pour b), compte 8 réglages × 3 folds internes, pour chacun des 5 folds externes. Pour c), qui choisit, la boucle interne ou l'externe ? Pour d), que devient le maximum quand on ajoute des candidats bruités ?

</details>

<a id="papier"></a>

## ✏️ ∂ 🧮 Papier-crayon

### Ex B9.1 — Erreur standard d'une accuracy : un gain de 0,5 point sur 2 000 exemples ✏️

<details><summary>Indice 1</summary>

Relis « L'erreur standard d'une accuracy » et « Ce que vaut un gain de 0,5 point » (§209.1).

</details>
<details><summary>Indice 2</summary>

$\operatorname{SE} = \sqrt{p(1-p)/n}$ ; demi-largeur $1{,}96\ \operatorname{SE}$ ; pour deux mesures **indépendantes**, les variances s'additionnent ; pour g), retourne la formule : $n = p(1-p)/\operatorname{SE}^2$.

</details>
<details><summary>Indice 3</summary>

a) $\sqrt{0{,}87 \times 0{,}13/2\ 000} = \sqrt{0{,}00005655} \approx 0{,}00752$, soit **0,75** point. Pour b), multiplie a) par 1,96. Pour c), retranche b) de 87,0. Pour d), compare 0,5 à a). Pour e), pose $\sqrt{0{,}87 \times 0{,}13/2\ 000 + 0{,}865 \times 0{,}135/2\ 000}$. Pour f), divise 0,5 point par e). Pour g), pose $0{,}87 \times 0{,}13/0{,}0025^2$ et arrondis au-dessus.

</details>

### Ex B9.2 — Bootstrap apparié à la main : huit exemples, quatre rééchantillons ✏️

<details><summary>Indice 1</summary>

Relis « La différence de deux modèles : apparier » (§209.2) et la convention des percentiles en tête de `02_exercices.md`.

</details>
<details><summary>Indice 2</summary>

Écris d'abord, exemple par exemple, si A a raison (1) ou tort (0), puis la même chose pour B. Un rééchantillon se lit en recopiant ces 0/1 aux indices tirés, **avec les répétitions**. Pour les percentiles : trie les quatre valeurs, $h = \frac{q}{100} \times 3$, interpole.

</details>
<details><summary>Indice 3</summary>

A a raison sur (1, 1, 1, 0, 1, 1, 0, 1) ; B sur (1, 0, 1, 0, 1, 0, 1, 1). a) A réussit 6 exemples sur 8 : **0,750**. Pour b), compte les réussites de B. Pour c), recopie les 0/1 de A aux indices 0, 1, 1, 3, 5, 6, 6, 7 et fais la moyenne. Pour d), fais de même pour A et B sur chaque rééchantillon et soustrais. Pour e), moyenne des quatre. Pour f), A sur r1 moins B sur r2. Pour g), avec les valeurs triées $v_0 \le v_1 \le v_2 \le v_3$, pose $h = 0{,}025 \times 3 = 0{,}075$ et $v_0 + 0{,}075 \cdot (v_1 - v_0)$ ; pour h), $h = 2{,}925$.

</details>

### Ex B9.3 — McNemar à la main : la table des désaccords, la statistique corrigée et le test exact ✏️

<details><summary>Indice 1</summary>

Relis « McNemar » et le rappel maths sur la loi binomiale (§209.3).

</details>
<details><summary>Indice 2</summary>

A a raison quand les deux ont raison **ou** quand A seul a raison. $b$ = A seul, $c$ = B seul. Le χ² corrigé se compare à une loi du χ² à un degré de liberté ; le test exact somme des coefficients binomiaux.

</details>
<details><summary>Indice 3</summary>

a) $(1\ 030 + 47)/1\ 200 = 1\ 077/1\ 200 =$ **0,8975**. Pour b), même calcul avec 25. Pour c), $b + c$. Pour d), pose $(|47 - 25| - 1)^2/72$. Pour e), avec d) $= 6{,}125$, $\sqrt{6{,}125/2} = 1{,}75$ : utilise la valeur de $\operatorname{erfc}$ donnée. Pour f), compare e) à 0,05. Pour g), sans le « − 1 ». Pour h), $P(\operatorname{Bin}(7, \frac12) \le 1) = (\binom70 + \binom71)/2^7$, puis × 2. Pour i), combien de désaccords y a-t-il, et quelle est la règle ?

</details>

### Ex B9.4 — t apparié sur dix folds, puis corrigé à la manière de Nadeau et Bengio ✏️

<details><summary>Indice 1</summary>

Relis « Le t apparié sur des folds, et sa correction » et le rappel outil sur la loi de Student (§209.3).

</details>
<details><summary>Indice 2</summary>

$s^2 = \frac{1}{k-1}\sum_j (d_j - \bar d)^2$ ; t naïf : $\bar d/(s/\sqrt k)$ ; t corrigé : $\bar d/\sqrt{(1/k + 1/9) \cdot s^2}$.

</details>
<details><summary>Indice 3</summary>

a) La somme des dix différences vaut 9,0 : $\bar d =$ **0,9**. Pour b), les écarts à la moyenne sont 0,3 ; −0,5 ; 1,5 ; −1,8 ; 0,6 ; −0,1 ; 0,2 ; −1,5 ; 0 ; 1,3 : somme de leurs carrés, divisée par 9, puis la racine. Pour c), divise $\bar d$ par $s/\sqrt{10}$. Pour d), compare c) à 2,262. Pour e), pose $0{,}9/\sqrt{0{,}2111 \times s^2}$. Pour f), compare e) à 2,262. Pour g), pose $0{,}2111/0{,}1$.

</details>

### Ex B9.5 — Puissance et taille : combien d'exemples pour voir 2 points, et combien de jours d'A/B test ✏️

<details><summary>Indice 1</summary>

Relis « Combien d'exemples » (§209.4) et « Le protocole » (§209.5).

</details>
<details><summary>Indice 2</summary>

Calcule $\bar p = (p_1 + p_2)/2$, les deux racines, la somme pondérée par les $z$, son carré, puis divise par l'écart au carré ; arrondis **au-dessus**. La durée : le total des deux groupes divisé par le trafic quotidien, arrondi au jour supérieur, puis à la semaine supérieure.

</details>
<details><summary>Indice 3</summary>

a) $\bar p = 0{,}86$ ; $1{,}96 \times \sqrt{2 \times 0{,}86 \times 0{,}14} \approx 0{,}9618$ ; $0{,}8416 \times \sqrt{0{,}85 \times 0{,}15 + 0{,}87 \times 0{,}13} \approx 0{,}4128$ ; $(0{,}9618 + 0{,}4128)^2/0{,}02^2 \approx 4 \times 723{,}8$, soit **4 724** par groupe. Pour b), deux groupes. Pour c), recommence avec $p_2 = 0{,}86$ (le dénominateur devient $0{,}01^2$). Pour d), recommence avec $p_1 = 0{,}03$ et $p_2 = 0{,}033$. Pour e), pose $2n/12\ 000$ et arrondis au-dessus. Pour f), le multiple de 7 au-dessus de e).

</details>

### Ex B9.6 — Le meilleur de m modèles identiques : le biais du maximum et la borne de Bonferroni ∂

<details><summary>Indice 1</summary>

Relis « Le meilleur de vingt » (§209.6) ; pour 4, la probabilité d'une réunion d'événements.

</details>
<details><summary>Indice 2</summary>

1. Le maximum est au moins la première valeur, point par point ; passe à l'espérance. 3. Le test est indépendant de la validation, donc du choix. 4. « Au moins un faux positif » est le contraire de « aucun ». La réunion : $P(\cup E_j) \le \sum P(E_j)$.

</details>
<details><summary>Indice 3</summary>

1. $\hat p_{\max} \ge \hat p_1$ toujours, donc $\mathbb{E}[\hat p_{\max}] \ge \mathbb{E}[\hat p_1] = p$ ; pour la stricte inégalité, regarde l'événement où $\hat p_2 > \hat p_1$. 2. Pose $\sigma = \sqrt{0{,}6 \times 0{,}4/300}$, puis $1{,}87 \cdot \sigma$ en points. 3. Conditionne sur le modèle choisi $J$ : $\mathbb{E}[\text{test}_ J \mid J = j] = p$ pour tout $j$. 4. $P(\text{aucun}) = (1 - \alpha)^m$ si indépendants ; sinon, la borne de la réunion. 5. Remplace $\alpha$ par $\alpha/m$ dans la borne.

</details>

### Ex B9.7 — Fermi : annoter un jeu de test qui départage deux modèles à un point près 🧮

<details><summary>Indice 1</summary>

Relis la fin de « Combien d'exemples » (§209.4) : la règle de pouce et le cas apparié.

</details>
<details><summary>Indice 2</summary>

Deux échantillons : $n \approx 16 \cdot p(1-p)/\delta^2$ par groupe. Apparié : $n \approx 7{,}85 \cdot r/\delta^2$, $r$ la part de désaccords. Le temps : nombre de tickets × annotateurs × 30 s. Pour 4, retourne la formule appariée : $\delta \approx \sqrt{7{,}85 \cdot r/n}$.

</details>
<details><summary>Indice 3</summary>

1. $16 \times 0{,}9 \times 0{,}1/0{,}01^2 = 14\ 400$ tickets par groupe, deux groupes. Pour 2, pose $7{,}85 \times 0{,}06/0{,}01^2$. Pour 3, convertis 2 × 30 s par ticket en heures, puis en euros. Pour 4, pose $\sqrt{7{,}85 \times 0{,}06/1\ 500}$ et écris la phrase « avec ce test, on ne pouvait voir qu'un écart de … ».

</details>

<a id="reflexion"></a>

## 🗣️ ⚖️ 📄 Réflexion

### Ex B9.8 — « +0,5 point, on déploie ? » : répondre à une manager en cinq lignes 🗣️

<details><summary>Indice 1</summary>

Relis « Ce que vaut un gain de 0,5 point » (§209.1) et « La phrase » (§209.7).

</details>
<details><summary>Indice 2</summary>

0,5 point sur 800 transactions, c'est 4 transactions. Une image : un sondage sur 800 personnes, ou deux pièces lancées 800 fois. Ce qui compte pour l'entreprise : les fraudes manquées et les clients bloqués à tort, pas l'accuracy.

</details>
<details><summary>Indice 3</summary>

Plan en cinq lignes : (1) « 0,5 point, c'est 4 transactions sur 800 : un autre échantillon aurait pu inverser le classement » ; (2) ce que tu mesures : le nouveau et l'ancien sur les **mêmes** transactions, en ne regardant que celles où ils diffèrent ; (3) ce qu'il faut : quelques milliers de transactions, ou un déploiement test sur une partie du trafic ; (4) les fraudes manquées et les faux blocages, en euros ; (5) une proposition datée qui respecte son envie d'avancer.

</details>

### Ex B9.9 — Arrêter un A/B test dès que p < 0,05, publier la meilleure graine : où commence la tricherie ? ⚖️

<details><summary>Indice 1</summary>

Relis « Regarder trop tôt » (§209.5) et tout §209.6.

</details>
<details><summary>Indice 2</summary>

Pour chaque cas : quel principe est violé (un seul regard prévu, rapporter toutes les graines, fixer les sous-groupes d'avance) ? La différence entre erreur et tricherie tient à ce qu'on **sait** et à ce qu'on **cache** : une erreur dite se corrige, une sélection tue trompe le lecteur.

</details>
<details><summary>Indice 3</summary>

Cas 1 : arrêt prématuré (209.5) ; qui décide sur ce chiffre, et que coûte un faux gagnant généralisé ? Cas 2 : meilleur de dix, et une comparaison déséquilibrée (dix graines contre une) ; que doit écrire l'article ? Cas 3 : p-hacking par sous-groupes (combien de sous-groupes testés ?) ; qui lit la plaquette, et quelles décisions de santé en dépendent ? Le plan d'analyse : hypothèse, métrique principale et gardes, taille et durée, test et niveau, date unique d'analyse.

</details>

### Ex B9.10 — Dietterich (1998) : « Approximate Statistical Tests for Comparing Supervised Classification Learning Algorithms » 📄

<details><summary>Indice 1</summary>

Lis d'abord l'abstract : il nomme les tests et sa recommandation. Puis la conclusion.

</details>
<details><summary>Indice 2</summary>

Les cinq tests : McNemar, la différence de deux proportions, le t apparié sur des découpages aléatoires répétés, le t apparié sur une validation croisée à 10 folds, et le « 5 × 2 cv ». L'article mesure leur erreur de type I (faux positifs) et leur puissance par simulation.

</details>
<details><summary>Indice 3</summary>

Pour 1, un classifieur déjà entraîné ne varie plus ; un algorithme se réentraîne sur d'autres données, d'où une source de variance de plus. Pour 2, McNemar quand l'entraînement coûte cher, le 5 × 2 cv sinon. Pour 3, les découpages aléatoires répétés partagent leurs exemples : relis la figure des folds de la fiche. Pour 4, la variance gonflée de 209.3. Pour 5, pense au test scellé et aux graines de ton projet final.

</details>

<a id="entretien"></a>

## 💼 Entretien

### B9.E1 — Ton nouveau modèle gagne 0,5 point d'accuracy : le mets-tu en production ?

<details><summary>Indice 1</summary>

Relis §209.1, §209.2 et §209.7.

</details>
<details><summary>Indice 2</summary>

Trois questions avant de répondre : sur combien d'exemples, avec quel intervalle de la différence (apparié), et le test a-t-il servi à choisir ? Puis : ce gain compte-t-il pour le métier, à quel coût (latence, maintenance) ?

</details>
<details><summary>Indice 3</summary>

Plan : « ça dépend de trois choses » → la taille du test et l'erreur standard (un ordre de grandeur chiffré) → la comparaison appariée (intervalle de la différence, McNemar) → le protocole (test propre, plusieurs graines) → le coût et les gardes → la décision : un A/B test ou un déploiement progressif.

</details>

### B9.E2 — Comment compares-tu deux modèles de façon rigoureuse ?

<details><summary>Indice 1</summary>

Relis §209.2 et §209.3.

</details>
<details><summary>Indice 2</summary>

Même test, jamais vu ; une comparaison appariée ; un intervalle de la différence et un test adapté à la métrique ; plusieurs graines si l'entraînement est aléatoire.

</details>
<details><summary>Indice 3</summary>

Plan : protocole (validation pour choisir, test scellé pour mesurer) → bootstrap apparié pour l'intervalle de A − B → McNemar pour l'accuracy, permutation pour toute métrique → si validation croisée, le t corrigé et pourquoi → graines → la phrase du rapport.

</details>

### B9.E3 — Comment dimensionnes-tu et mènes-tu un A/B test ?

<details><summary>Indice 1</summary>

Relis §209.4 et §209.5.

</details>
<details><summary>Indice 2</summary>

Avant : hypothèse, métrique principale, plus petit écart utile, gardes, taille et durée. Pendant : répartition aléatoire par utilisateur, vérification de l'équilibre, pas de regard décisionnel. Après : une analyse, un intervalle.

</details>
<details><summary>Indice 3</summary>

Plan : l'hypothèse et la métrique (une seule) → le plus petit écart qui compte → la taille par la puissance (formule ou règle $16 \cdot p(1-p)/\delta^2$) → la durée en semaines entières → les gardes → l'arrêt prématuré et les tests séquentiels → la décision écrite d'avance.

</details>

### B9.E4 — Tu as essayé vingt variantes et la meilleure gagne 2 points : que rapportes-tu ?

<details><summary>Indice 1</summary>

Relis « Le meilleur de vingt » (§209.6) et « La phrase » (§209.7).

</details>
<details><summary>Indice 2</summary>

Le score de validation du gagnant est optimiste ; il faut le revoir sur un test que la sélection n'a pas touché, et dire combien de variantes ont été essayées.

</details>
<details><summary>Indice 3</summary>

Plan : « je ne rapporte pas ces 2 points tels quels » → pourquoi (le maximum de vingt mesures bruitées) → l'ordre de grandeur de l'optimisme (l'erreur standard de la validation) → ce que je fais : le gagnant seul sur le test scellé, avec intervalle apparié → ce que j'écris : le nombre de variantes, le score de test, l'intervalle.

</details>

<a id="notebook"></a>

## 📓 Notebook

### Ex B9.11 — D'où vient la variance d'une accuracy : graine, découpage, taille du test 🔬

<details><summary>Indice 1</summary>

Trois boucles, une par source ; à chaque fois, une seule chose change. Relis « Trois sources de variance » (§209.1).

</details>
<details><summary>Indice 2</summary>

`seed_spread_11` : le découpage reste `X_TRAIN`, `X_TEST`, seule la graine du modèle change. `split_spread_11` : `train_test_split` avec la graine, le modèle avec `random_state=0`. `size_spread_11` : un seul générateur créé avant la boucle, puis `rng.choice(..., replace=False)` à chaque tirage.

</details>
<details><summary>Indice 3</summary>

```python
def size_spread_11(correct, n, n_draws, seed):
    correct = np.asarray(correct, dtype=float)
    rng = np.random.default_rng(seed)               # ONE generator, before the loop
    # for each draw: idx = rng.choice(len(correct), size=n, replace=False); keep correct[idx].mean()
    ...
```
Pour `seed_spread_11` : `HistGradientBoostingClassifier(max_features=0.5, random_state=s).fit(X_TRAIN, Y_TRAIN).score(X_TEST, Y_TEST)`.

</details>

### Ex B9.12 — Prédire : seize fois plus de rééchantillons, une accuracy de 99 % : que devient l'intervalle ? 🔮

<details><summary>Indice 1</summary>

Qu'est-ce qui fait varier la métrique d'un rééchantillon à l'autre : le nombre de rééchantillons, ou la composition du test ?

</details>
<details><summary>Indice 2</summary>

$B$ ne change que la précision avec laquelle on estime les percentiles d'une distribution fixée. La largeur suit $\sqrt{p(1-p)/n}$ : regarde comment $p(1-p)$ change entre 0,90 et 0,99.

</details>
<details><summary>Indice 3</summary>

Pour a), la distribution des accuracies rééchantillonnées dépend-elle du nombre de fois qu'on la tire ? Pour b), calcule $\sqrt{0{,}99 \times 0{,}01}/\sqrt{0{,}90 \times 0{,}10}$ et choisis l'option la plus proche.

</details>

### Ex B9.13 — bootstrap_ci et paired_bootstrap_diff 🔨

<details><summary>Indice 1</summary>

Relis « Rééchantillonner les exemples du test » et « La différence de deux modèles : apparier » (§209.2), et la docstring : l'ordre des tirages est imposé.

</details>
<details><summary>Indice 2</summary>

Valide d'abord (`n_boot`, `alpha`, les longueurs : `np.array` puis `len`), puis l'estimation sur tout le test, puis un générateur `np.random.default_rng(seed)`, une boucle de `n_boot` tirages `rng.integers(0, n, size=n)`, et `np.percentile`. Pour l'apparié : **un** `index` par tirage, servi aux deux modèles.

</details>
<details><summary>Indice 3</summary>

```python
def paired_bootstrap_diff(metric_fn, y_true, pred_a, pred_b, n_boot=1000, seed=0, alpha=0.05):
    # 1. checks: n_boot >= 1, 0 < alpha < 1, one row per example, same shape for pred_a and pred_b
    # 2. diff on all the examples
    rng = np.random.default_rng(seed)
    for k in range(n_boot):
        index = rng.integers(0, n, size=n)                       # the same index for both models
        values[k] = metric_fn(y[index], a[index]) - metric_fn(y[index], b[index])
    # 3. low, high = np.percentile(values, [100 * alpha / 2, 100 * (1 - alpha / 2)])
```

</details>

### Ex B9.14 — Quatre métriques, quatre intervalles : accuracy, F1 et AUC sur California classée, RMSE sur California 📦

<details><summary>Indice 1</summary>

Une seule fonction à appeler, `mylearn.eval_stats.bootstrap_ci`, huit fois, avec la bonne métrique et les bonnes prédictions.

</details>
<details><summary>Indice 2</summary>

Prépare un dictionnaire `métrique → (fonction, vérité, {"A": …, "B": …})` ; l'AUC prend les **probabilités** `PROBA_*`, la RMSE la vérité `R_TEST` ; parcours `ROWS_14` dans l'ordre et range chaque résultat dans une ligne de dictionnaire.

</details>
<details><summary>Indice 3</summary>

```python
def intervals_14(n_boot=1000, seed=0):
    sources = {"accuracy": (accuracy_score, Y_TEST, {"A": PRED_A, "B": PRED_B}), ...}   # F1, AUC (PROBA_*), RMSE
    rows = []
    for metric, model in ROWS_14:
        fn, truth, preds = sources[metric]
        # estimate, low, high = mylearn.eval_stats.bootstrap_ci(fn, truth, preds[model], n_boot=n_boot, seed=seed)
        ...
    return pd.DataFrame(rows)
```
`rmse_14` : la racine de la moyenne des carrés des écarts.

</details>

### Ex B9.15 — Lire un graphique d'intervalles : chevauchement, différence appariée, conclusion 📈

<details><summary>Indice 1</summary>

Lis les nombres imprimés sous la figure plutôt que la figure seule.

</details>
<details><summary>Indice 2</summary>

Deux intervalles se chevauchent si la borne haute de l'un dépasse la borne basse de l'autre. La conclusion vient de l'intervalle orange A − B : contient-il 0 ? Pour la RMSE, plus petit est meilleur.

</details>
<details><summary>Indice 3</summary>

a) Compare la borne haute de B et la borne basse de A sur la ligne accuracy. Pour b) et e), regarde si le 0 est entre les bornes de A − B. Pour c), applique b). Pour d), le signe de A − B pour la RMSE, et si son intervalle exclut 0.

</details>

### Ex B9.16 — mcnemar_test et permutation_test 🔨

<details><summary>Indice 1</summary>

Relis « McNemar » et « Le test par permutation apparié » (§209.3), et les formules de la docstring.

</details>
<details><summary>Indice 2</summary>

McNemar : deux tableaux booléens (A a raison, B a raison), $b$ et $c$ par `np.sum` ; le test exact par `math.comb`, le χ² par `math.erfc` ; le choix automatique à 25. Permutation : un générateur, à chaque tour `swap = rng.random(n) < 0.5`, puis `np.where` pour fabriquer les prédictions échangées (pense aux prédictions 2-D : `swap` reformé en `(n, 1)`).

</details>
<details><summary>Indice 3</summary>

```python
right_a, right_b = a == y, b == y
b_count, c_count = int(np.sum(right_a & ~right_b)), int(np.sum(~right_a & right_b))
# exact: tail = sum(math.comb(m, i) for i in range(min(b, c) + 1)) / 2 ** m ; p = min(1.0, 2 * tail)
# chi-square: p = math.erfc(math.sqrt((abs(b - c) - 1) ** 2 / m / 2))
```
Pour la permutation : `swap = (rng.random(n) < 0.5).reshape((n,) + (1,) * (a.ndim - 1))`, puis `np.where(swap, b, a)` et `np.where(swap, a, b)` ; compte `abs(d_star) >= abs(d) - 1e-12`.

</details>

### Ex B9.17 — Prédire : un point d'écart sur 2 000 exemples, McNemar le voit-il ? 🔮

<details><summary>Indice 1</summary>

McNemar ne regarde que les désaccords : combien y en a-t-il, et comment se partagent-ils ?

</details>
<details><summary>Indice 2</summary>

Avec $b + c$ désaccords, sous $H_0$, $b - c$ a un écart-type d'environ $\sqrt{b + c}$. Un écart de 20 désaccords est-il grand devant $\sqrt{80}$ ? devant $\sqrt{400}$ ? Le test sans appariement compare deux proportions comme si elles venaient de deux tests différents.

</details>
<details><summary>Indice 3</summary>

Pour a), compare 20 à $2\sqrt{80}$ ; pour b), à $2\sqrt{400}$ ; pour c), l'erreur standard de la différence de deux proportions indépendantes autour de 85 % sur 2 000 exemples chacune vaut à peu près $\sqrt{2 \times 0{,}855 \times 0{,}145/2\ 000}$ : compare-la à un point.

</details>

### Ex B9.18 — La fonction compare_models qui conclut trop vite : quatre erreurs à trouver 🐛

<details><summary>Indice 1</summary>

Compare chaque ligne à ce que promet la docstring : un intervalle **apparié** à **95 %**, McNemar **corrigé** et **bilatéral**.

</details>
<details><summary>Indice 2</summary>

Une erreur dans le rééchantillonnage, une dans les percentiles, deux dans la statistique de McNemar et sa p-valeur. Les lignes (A), (B), (E) et (H) font ce qu'elles doivent.

</details>
<details><summary>Indice 3</summary>

Pour chaque ligne suspecte, une question : (C) le même exemple sert-il aux deux modèles ? (D) quels percentiles coupent 2,5 % de chaque côté ? (F) quels exemples entrent dans McNemar ? (G) le χ² est-il déjà bilatéral ? La correction tient en trois lignes changées et une supprimée.

</details>

### Ex B9.19 — Les folds ne sont pas indépendants : faux positifs du t apparié naïf et du t corrigé 🔬

<details><summary>Indice 1</summary>

Relis « Le t apparié sur des folds, et sa correction » (§209.3) ; `scipy.stats.t.sf` donne la queue de la loi de Student.

</details>
<details><summary>Indice 2</summary>

Naïf : moyenne, écart-type corrigé (`ddof=1`), $t = \bar d/(s/\sqrt k)$, $p = 2 \cdot P(T_{k-1} > |t|)$. Corrigé : le dénominateur devient $\sqrt{(1/k + r) \cdot s^2}$ avec $r = \text{test\_share}/(1 - \text{test\_share})$.

</details>
<details><summary>Indice 3</summary>

```python
def corrected_t_19(diffs, test_share):
    d = np.asarray(diffs, dtype=float)
    k = len(d)
    # t = d.mean() / math.sqrt((1 / k + test_share / (1 - test_share)) * d.var(ddof=1))
    # return float(2 * stats.t.sf(abs(t), k - 1))
```

</details>

### Ex B9.20 — sample_size_for_gap 🔨

<details><summary>Indice 1</summary>

Relis « Combien d'exemples » (§209.4) : la formule est dans la docstring.

</details>
<details><summary>Indice 2</summary>

Valide les entrées, calcule $p_2$, $\bar p$, les deux quantiles avec `statistics.NormalDist().inv_cdf`, le numérateur, puis `math.ceil`. Retire $10^{-9}$ avant d'arrondir pour qu'un $n$ entier ne passe pas au suivant par une erreur d'arrondi.

</details>
<details><summary>Indice 3</summary>

```python
z = NormalDist()
z_a, z_b = z.inv_cdf(1 - alpha / 2), z.inv_cdf(power)
p_bar = (p1 + p2) / 2
# numerator = z_a * sqrt(2 p_bar (1 - p_bar)) + z_b * sqrt(p1 (1 - p1) + p2 (1 - p2))
# return int(math.ceil(numerator ** 2 / gap ** 2 - 1e-9))
```

</details>

### Ex B9.21 — La puissance par simulation : un test qui ne voit rien n'a rien prouvé 🔬

<details><summary>Indice 1</summary>

Simule les deux groupes de tous les A/B tests d'un coup : `rng.binomial(n, p, n_sims)` donne `n_sims` nombres de succès.

</details>
<details><summary>Indice 2</summary>

Respecte l'ordre des tirages (A puis B), calcule $\hat p$ et $z$ sur des tableaux, puis la moyenne de `np.abs(z) > 1.959964`.

</details>
<details><summary>Indice 3</summary>

```python
rng = np.random.default_rng(seed)
x_a = rng.binomial(n, p, n_sims)
x_b = rng.binomial(n, p + gap, n_sims)
# p_hat = (x_a + x_b) / (2 * n) ; z = (x_b / n - x_a / n) / np.sqrt(2 * p_hat * (1 - p_hat) / n)
```

</details>

### Ex B9.22 — Prédire : un A/A test regardé chaque jour et arrêté dès que p < 0,05, combien de faux gagnants ? 🔮

<details><summary>Indice 1</summary>

Un seul regard au niveau 5 % : 5 % de faux gagnants. Combien de regards y a-t-il ici ?

</details>
<details><summary>Indice 2</summary>

Les regards ne sont pas indépendants (le jour 12 contient les onze premiers) : le taux est donc bien moins que $1 - 0{,}95^{20}$, mais plus que 5 %.

</details>
<details><summary>Indice 3</summary>

Pour a), place ta réponse entre 5 % et $1 - 0{,}95^{20} \approx 64$ % : plus près de l'un ou de l'autre, sachant que deux soirs consécutifs donnent presque la même statistique ? Pour b), un seul regard au niveau 5 %.

</details>

### Ex B9.23 — Vingt modèles de même valeur : le gagnant de la validation, revu sur un test à part 🔬

<details><summary>Indice 1</summary>

Chaque modèle ne voit que ses trois colonnes, `X[:, eval_data.window(k)]`, à l'entraînement comme au score.

</details>
<details><summary>Indice 2</summary>

`twenty_models_23` : une compréhension de liste sur `range(20)`. `winner_optimism_23` : `np.argmax` sur la validation, puis l'écart validation − test **du même modèle**. `family_error_23` : un seuil (`alpha` ou `alpha / m`), puis `(pvalues < seuil).any(axis=1)`, et la moyenne.

</details>
<details><summary>Indice 3</summary>

```python
def winner_optimism_23(val_scores, test_scores):
    best = int(np.argmax(val_scores))
    # return float(val_scores[best] - test_scores[best])

def family_error_23(pvalues, alpha=0.05, bonferroni=False):
    pvalues = np.asarray(pvalues, dtype=float)
    threshold = alpha / pvalues.shape[1] if bonferroni else alpha
    # the share of the rows with at least one p-value below the threshold
```

</details>

### Ex B9.24 — Rapporter un résultat : le tableau avec intervalles, les graines, le protocole, la fiche modèle 📦

<details><summary>Indice 1</summary>

`fr_interval_24` est du formatage pur ; `results_table_24` appelle six fois ta librairie.

</details>
<details><summary>Indice 2</summary>

Formate avec `f"{x:.{digits}f}"`, puis remplace le point par une virgule et `-` par `−`. L'unité n'apparaît qu'après l'estimation. Pour la table : quatre `bootstrap_ci`, deux `paired_bootstrap_diff`, puis un `DataFrame`.

</details>
<details><summary>Indice 3</summary>

```python
def fr_interval_24(estimate, low, high, digits=1, unit="%"):
    scale = 100 if unit else 1
    def f(x):
        return f"{scale * x:.{digits}f}".replace(".", ",").replace("-", "−")
    # return the estimate, then " " + unit when there is one, then " [low ; high]"
```

</details>

### Ex B9.25 — Tester du code statistique : un test de couverture reproductible qui attrape un mutant 🛠️

<details><summary>Indice 1</summary>

Relis « Tester le code qui mesure » (§209.7) : la vérité doit être connue, la graine fixée, la tolérance calculée.

</details>
<details><summary>Indice 2</summary>

Simule des jeux où le modèle a raison avec la probabilité `p_true` : la vérité tout à 1, la prédiction `(rng.random(n) < p_true).astype(int)` ; l'accuracy vraie est alors `p_true`. Avec 200 jeux, la part de succès d'une méthode à 95 % a un écart-type de $\sqrt{0{,}95 \times 0{,}05/200} \approx 1{,}5$ point. Garde `n_boot` modeste (200) pour rester sous quelques secondes.

</details>
<details><summary>Indice 3</summary>

```python
def test_coverage_25():
    rng = np.random.default_rng(2025)
    p_true, n, runs = 0.8, 150, 200
    hits = 0
    for _ in range(runs):
        right = (rng.random(n) < p_true).astype(int)
        # _, low, high = bootstrap_ci(accuracy, np.ones(n, dtype=int), right, n_boot=200, seed=...)
        # hits += low <= p_true <= high
    # assert 0.90 <= hits / runs <= 0.99, f"coverage {hits / runs:.3f}"
```

</details>

### Ex B9.26 — Défi : prouve que ton modèle bat la baseline, ou dis honnêtement que tu ne peux pas 🏆

<details><summary>Indice 1</summary>

Trois temps, dans l'ordre : choisir sur `CH.X_val`, ouvrir le test une fois, conclure avec ta librairie. Le score n'est pas l'objectif.

</details>
<details><summary>Indice 2</summary>

Un gradient boosting (`HistGradientBoostingClassifier`) avec quelques réglages essayés sur la validation suffit à battre la baseline en validation. Après l'ouverture : `paired_bootstrap_diff(accuracy, y, pred_model, pred_baseline, n_boot=2000)` et `mcnemar_test`. L'affirmation suit l'intervalle : `low > 0`, `high < 0`, ou ni l'un ni l'autre.

</details>
<details><summary>Indice 3</summary>

```python
# 1. for a few settings: fit on CH.X_train, score on CH.X_val; keep the best -> MODEL_26
# 2. X_TEST_26, Y_TEST_26 = CH.open_test(MODEL_26)            # once, after the choice
# 3. diff, low, high = mylearn.eval_stats.paired_bootstrap_diff(accuracy, Y_TEST_26, pa, pb, n_boot=2000)
#    _, _, p = mylearn.eval_stats.mcnemar_test(Y_TEST_26, pa, pb)
#    claim = "better" if low > 0 else "worse" if high < 0 else "not_shown"
```
Et la phrase au client : l'écart mesuré, son intervalle, et le nombre d'exemples qu'il faudrait pour trancher (B9.20).

</details>
