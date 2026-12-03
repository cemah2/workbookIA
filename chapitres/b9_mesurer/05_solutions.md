# B9 · Mesurer sans se mentir : statistiques de l'évaluation — solutions

> Lis une solution **après** avoir vraiment essayé (règle des 15 minutes, puis les indices de `04_indices.md`). Pour chaque exercice : la réponse, la démarche (le *pourquoi*), les erreurs fréquentes et une variante pour aller plus loin. Les réponses courtes des quiz, des rappels et des exercices ✏️ B9.1 à B9.5 se vérifient aussi dans la partie 0 du notebook, où elles sont recalculées avec ta librairie de référence, SciPy et NumPy ; les exercices du notebook sont résolus et exécutés dans `05_solutions.ipynb`.

**Sommaire** : [🧠 Quiz](#quiz) · [🔁 Rappels](#rappels) · [✏️ ∂ 🧮 Papier-crayon](#papier) · [🗣️ ⚖️ 📄 Réflexion](#reflexion) · [💼 Entretien](#entretien) · [Notebook](#notebook)

<a id="quiz"></a>

## 🧠 Quiz

### B9.Q1 — Une accuracy est une variable aléatoire : graine, découpage, taille du test
a) **Vrai** : chaque arbre tire ses features avec le générateur du modèle ; une autre graine donne d'autres arbres, donc d'autres prédictions. b) **B** : un bootstrap calculé après coup ne change ni le modèle ni le test ; il mesure l'incertitude de la mesure, il ne la change pas. Tirer d'autres exemples de test (A) ou redécouper (C) change le nombre mesuré. c) **B** : sur 2 000 exemples à 90 %, l'erreur standard vaut environ 0,7 point ; un modèle stable bouge de quelques dixièmes d'une graine à l'autre (🔬 B9.11 le mesure : 0,36 contre 0,68 point). d) **Vrai** : l'erreur standard $\sqrt{p(1-p)/n}$ diminue avec $n$. e) **C** : deux tirages d'une même expérience ; aucun n'est « le vrai » ; garder le meilleur serait choisir sur le bruit.
**À retenir** : un score est un tirage ; on rapporte une estimation et sa dispersion, jamais le meilleur tirage.

### B9.Q2 — L'erreur standard d'une accuracy : ce que vaut un gain de 0,5 point
a) **1,5** point : $\sqrt{0{,}9 \times 0{,}1/400} = 0{,}015$. b) **4** : l'erreur standard suit $1/\sqrt n$. c) **0,8** point : $1{,}96 \times \sqrt{0{,}16/10\ 000} = 1{,}96 \times 0{,}004 = 0{,}0078$. d) **Vrai** : $p(1-p)$ vaut au plus $1/4$, en $p = 0{,}5$. e) **B** : $\sqrt{0{,}85 \times 0{,}15/1\ 000} \approx 1{,}13$ point ; un gain de 0,5 point en est moins de la moitié.
**À retenir** : l'erreur standard d'une accuracy se calcule de tête ; un gain plus petit qu'elle ne prouve rien.

### B9.Q3 — Le bootstrap d'une métrique : qu'est-ce qu'on rééchantillonne ?
a) **A** : le modèle est figé, on rééchantillonne les exemples du test, avec remise. b) **0,63** : un exemple donné est absent d'un rééchantillon avec probabilité $(1 - 1/n)^n \approx 1/e \approx 0{,}37$ ; la part des présents vaut $1 - 1/e \approx 0{,}632$. c) **Faux** : le modèle ne change pas d'un rééchantillon à l'autre ; la variance de la graine se mesure en réentraînant. d) **2,5** : $100 \times \alpha/2$. e) **Vrai** : il suffit de pouvoir recalculer la métrique sur un rééchantillon.
**À retenir** : le bootstrap rééchantillonne le test, pas le modèle ; il vaut pour toute métrique, et ne voit ni la graine ni le découpage.

### B9.Q4 — Deux intervalles qui se chevauchent, une différence appariée qui exclut 0 : qui croire ?
a) **Vrai** : l'intervalle apparié de la différence exclut 0 ; le chevauchement des intervalles séparés ignore que les deux modèles se trompent ensemble. b) **A** : les exemples faciles sont réussis par les deux, les impossibles ratés par les deux ; leurs scores montent et descendent ensemble d'un rééchantillon à l'autre, et leur différence bouge peu. c) **A** : apparier, c'est utiliser les mêmes indices pour les deux modèles. d) **A** : A − A vaut 0 sur chaque rééchantillon. e) **Vrai** : une RMSE plus petite est meilleure ; A − B < 0 partout favorise A.
**À retenir** : pour comparer deux modèles notés sur les mêmes exemples, l'intervalle de la différence, apparié ; jamais le chevauchement de deux intervalles.

### B9.Q5 — McNemar et permutation : seuls les désaccords comptent ; bien lire une p-valeur
a) **30** : $b + c = 20 + 10$ ; les 470 accords ne disent rien de la différence. b) **2,70** : $(|20 - 10| - 1)^2/30 = 81/30$ ; la p-valeur vaut environ 0,10, pas assez pour conclure. c) **B** : une p-valeur se calcule en supposant $H_0$ vraie ; elle n'est ni la probabilité de $H_0$, ni celle que A soit meilleur. d) **Faux** : une p-valeur grande dit seulement que ces données ne départagent pas A et B. e) **Vrai** : sous $H_0$, les deux prédictions d'un exemple sont interchangeables.
**À retenir** : seuls les désaccords comptent ; « si rien ne différait, un tel écart serait-il rare ? » est la seule lecture d'une p-valeur.

### B9.Q6 — Le t apparié sur des folds : pourquoi les folds ne sont pas indépendants
a) **0,89** : les deux jeux d'entraînement partagent 8/10 des données, sur les 9/10 que contient chacun : $8/9$. b) **Faux** : les jeux d'entraînement se recouvrent presque entièrement ; les scores des folds sont corrélés, et $s/\sqrt{10}$ sous-estime l'incertitude. c) **B** : répéter réutilise les mêmes exemples ; 100 différences portent bien moins de 100 informations, et le t naïf devient trop sûr de lui (🔬 B9.19 : 58 % de faux positifs). d) **0,11** : $n_{\text{test}}/n_{\text{train}} = (1/10)/(9/10) = 1/9$. e) **Vrai** : $(0{,}1 + 0{,}111)/0{,}1 \approx 2{,}11$.
**À retenir** : les folds partagent leurs exemples ; un t sur des folds se corrige (Nadeau et Bengio), ou se remplace par McNemar sur un test à part.

### B9.Q7 — A/B test : hypothèse, taille, durée, arrêt prématuré et métrique de garde
a) **B** : tout se fixe par écrit avant de lancer, l'analyse se fait une fois. b) **A** : les utilisateurs du week-end ne sont pas ceux de la semaine ; une durée en semaines entières les représente tous. c) **B** : une garde protège ce qui ne doit pas se dégrader. d) **Faux** : chaque regard est une chance de plus de franchir le seuil par hasard ; le taux réel dépasse nettement 5 % (🔮 B9.22 le mesure). e) **C** : $16 \times 0{,}25/0{,}01^2 = 40\ 000$ par groupe.
**À retenir** : un A/B test se prépare (hypothèse, métrique, gardes, taille, durée) et ne s'arrête pas au premier p < 0,05.

### B9.Q8 — Le jeu qui a servi à choisir, le meilleur de vingt, la fuite, le benchmark
a) **B** : le score de test du réglage choisi sur le test est celui d'un gagnant, donc optimiste. b) **0,64** : $1 - 0{,}95^{20} \approx 0{,}642$. c) **0,0025** : $0{,}05/20$. d) **A** : une fuite gonfle le score ; aucun intervalle ne la voit, il mesure le hasard du tirage, pas une erreur de protocole. e) **Vrai** : garder l'analyse qui « marche » parmi dix, c'est le meilleur de dix, avec ou sans intention.
**À retenir** : choisir sur un jeu le rend optimiste ; une famille de tests se corrige ; une fuite se cherche dans le protocole.

<a id="rappels"></a>

## 🔁 Rappels

### B9.R1 — Ch. 8 : test par permutation sur les désaccords et p-valeur
a) **0,22** : $D = 2k - 6$ où $k$ est le nombre de désaccords gagnés par B ; $|D| \ge 4$ pour $k \in \lbrace 0, 1, 5, 6\rbrace$, soit $1 + 6 + 6 + 1 = 14$ cas sur $2^6 = 64$, $p = 14/64 \approx 0{,}219$. Cinq victoires sur six ne suffisent pas à conclure. b) **0,025** : $(24 + 1)/(999 + 1)$. c) **A** : les données observées sont l'une des permutations possibles ; le $+1$ les compte, et la p-valeur n'est jamais nulle. d) **Vrai** : un exemple réussi par les deux donne $d_i = 0$, échangé ou non.
**À retenir** : sous $H_0$, chaque désaccord est un pile ou face ; la p-valeur exacte se compte.

### B9.R2 — Ch. 2 : erreur type, bootstrap et couverture d'un intervalle
a) **2,0** : $10/\sqrt{25}$. b) **190** : 95 % de 200. c) **Faux** : une fois l'intervalle calculé, la vraie valeur est dedans ou pas ; le « 95 % » décrit la **méthode**, sur des répétitions. d) **10** : les multiensembles de taille 3 parmi 3 valeurs, $\binom{5}{3} = 10$ ; trop peu pour un bootstrap sérieux.
**À retenir** : l'erreur type baisse en $1/\sqrt n$ ; un intervalle à 95 % est une méthode qui tient sa promesse 95 fois sur 100.

### B9.R3 — Ch. 15 : validation croisée imbriquée : pourquoi le score du gagnant est optimiste
a) **B** : `best_score_` est le maximum des scores de validation croisée des réglages essayés, donc optimiste. b) **120** : $5 \times 3 \times 8$. c) **Vrai** : la boucle externe note toute la procédure, choix compris, sur des données que ce choix n'a pas vues. d) **A** : le maximum de plus de scores bruités monte.
**À retenir** : le score du gagnant d'une recherche est optimiste ; la boucle externe, ou un test à part, le corrige.

<a id="papier"></a>

## ✏️ ∂ 🧮 Papier-crayon

### Ex B9.1 — Erreur standard d'une accuracy : un gain de 0,5 point sur 2 000 exemples ✏️

**Réponse** : a) **0,75** point ; b) **1,47** point ; c) **85,53** % ; d) **Faux** ; e) **1,07** point ; f) **0,47** ; g) **18 096** exemples.

**Démarche** :
- a) $\operatorname{SE}_ A = \sqrt{0{,}87 \times 0{,}13/2\ 000} = \sqrt{5{,}655 \times 10^{-5}} \approx 0{,}00752$, soit 0,75 point.
- b) $1{,}96 \times 0{,}752 \approx 1{,}474$ point ; c) $87{,}0 - 1{,}474 = 85{,}526$ : l'intervalle de A va de 85,5 à 88,5 %.
- d) 0,5 point est plus petit que l'erreur standard d'un seul modèle (0,75) : rien à conclure à ce stade.
- e) Pour deux mesures **indépendantes**, les variances s'ajoutent : $\operatorname{SE}_ B = \sqrt{0{,}865 \times 0{,}135/2\ 000} \approx 0{,}00764$, puis $\sqrt{0{,}00752^2 + 0{,}00764^2} \approx 0{,}01072$, soit 1,07 point. f) $z = 0{,}5/1{,}07 \approx 0{,}47$, très loin de 1,96.
- g) $n = p(1-p)/\operatorname{SE}^2 = 0{,}1131/0{,}0025^2 = 18\ 096$ : diviser l'erreur standard par trois demande neuf fois plus d'exemples.

Dans ta copie : notés sur les **mêmes** exemples, les deux modèles se trompent en grande partie ensemble ; la variance de la différence vaut $\operatorname{Var}(A) + \operatorname{Var}(B) - 2\operatorname{Cov}(A, B)$, et la covariance, positive, la réduit beaucoup. Il faut un calcul apparié : bootstrap apparié (B9.2) ou McNemar (B9.3), qui ne regardent que les désaccords.

**Erreurs fréquentes** : oublier la racine ; rendre l'erreur standard en proportion (0,0075) au lieu de points ; additionner les erreurs standard au lieu des variances ($0{,}75 + 0{,}76 = 1{,}51$) ; appliquer e) à deux modèles notés sur le même test.

**Variante** : avec 20 000 exemples, l'erreur standard de A vaut $\sqrt{0{,}1131/20\ 000} \approx 0{,}24$ point : le gain de 0,5 point en vaut deux. Réponse : à cette taille, le gain devient plausible, mais c'est toujours l'intervalle apparié qui décide.

### Ex B9.2 — Bootstrap apparié à la main : huit exemples, quatre rééchantillons ✏️

**Réponse** : a) **0,750** ; b) **0,125** ; c) **0,625** ; d) **[0,125 ; 0,125 ; −0,125 ; 0,625]** ; e) **0,1875** ; f) **−0,125** ; g) **−0,11** ; h) **0,59**.

**Démarche** : A a raison sur (1, 1, 1, 0, 1, 1, 0, 1), B sur (1, 0, 1, 0, 1, 0, 1, 1).
- a) A : 6/8 = 0,750 ; b) B : 5/8, d'où A − B = 1/8 = 0,125.
- c) Sur r1 = (0, 1, 1, 3, 5, 6, 6, 7), A vaut 1, 1, 1, 0, 1, 0, 0, 1 : 5/8 = 0,625 (les exemples 1 et 6 comptent deux fois).
- d) r1 : A 5/8, B 4/8 (1, 0, 0, 0, 0, 1, 1, 1) → 0,125 ; r2 : A 7/8, B 6/8 → 0,125 ; r3 : A 3/8, B 4/8 → −0,125 ; r4 : A 8/8, B 3/8 → 0,625.
- e) $(0{,}125 + 0{,}125 - 0{,}125 + 0{,}625)/4 = 0{,}1875$.
- f) A sur r1 (5/8) moins B sur r2 (6/8) = −0,125 : le non apparié mélange deux tirages différents, et la différence change même de signe.
- g) Triées : −0,125 ; 0,125 ; 0,125 ; 0,625. Percentile 2,5 : $h = 0{,}075$, $-0{,}125 + 0{,}075 \times 0{,}25 = -0{,}10625$. h) Percentile 97,5 : $h = 2{,}925$, $0{,}125 + 0{,}925 \times 0{,}5 = 0{,}5875$.

Dans ta copie : quatre valeurs donnent des percentiles qui dépendent de chaque tirage ; on en prend 1 000 à 10 000. L'exemple 6, deux fois dans r1, compte deux fois pour A **et** pour B (A s'y trompe, B y a raison) : c'est ce que veut dire apparier. f) mélange la chance de r1 et celle de r2 ; seule la différence sur les **mêmes** indices mesure l'écart entre les modèles.

**Erreurs fréquentes** : compter un exemple répété une seule fois ; tirer des indices différents pour A et B ; prendre la plus petite valeur pour le percentile 2,5 (sans interpolation) ; rapporter la moyenne des rééchantillons (e) comme estimation, au lieu de b).

**Variante** : un cinquième rééchantillon r5 = (7, 7, 7, 7, 7, 7, 7, 7) donne A − B = 0. Réponse : les cinq différences triées sont −0,125 ; 0 ; 0,125 ; 0,125 ; 0,625, et le percentile 2,5 vaut $-0{,}125 + 0{,}1 \times 0{,}125 = -0{,}1125$.

### Ex B9.3 — McNemar à la main : la table des désaccords, la statistique corrigée et le test exact ✏️

**Réponse** : a) **0,8975** ; b) **0,8792** ; c) **72** ; d) **6,125** ; e) **0,0133** ; f) **Vrai** ; g) **6,722** ; h) **0,125** ; i) **Faux**.

**Démarche** : a) $(1\ 030 + 47)/1\ 200 = 0{,}8975$ ; b) $(1\ 030 + 25)/1\ 200 \approx 0{,}8792$ : 1,8 point d'écart. c) $b + c = 47 + 25 = 72$. d) $(22 - 1)^2/72 = 441/72 = 6{,}125$. e) $\sqrt{6{,}125/2} = 1{,}75$, et $\operatorname{erfc}(1{,}75) \approx 0{,}0133$. f) $0{,}0133 < 0{,}05$ : A bat B au niveau 5 %. g) Sans correction : $22^2/72 \approx 6{,}722$, un peu plus fort (la correction est prudente). h) $P(\operatorname{Bin}(7, \frac12) \le 1) = (1 + 7)/128 = 0{,}0625$, puis × 2 : 0,125. i) 7 désaccords, bien moins que 25 : la loi du χ² approche mal une binomiale si petite ; seul le test exact vaut.

Dans ta copie : les 1 128 exemples d'accord sont les mêmes pour A et B ; ils ne disent rien de leur **différence**. Phrase : « A bat B de 1,8 point d'accuracy (89,8 % contre 87,9 %, 1 200 exemples) ; A gagne 47 des 72 désaccords, McNemar corrigé p = 0,013. »

**Erreurs fréquentes** : diviser par $n$ au lieu de $b + c$ ; oublier le « − 1 » ; diviser la p-valeur du χ² par 2 (il est déjà bilatéral) ; oublier le facteur 2 du test exact ; appliquer le χ² à 7 désaccords.

**Variante** : $b = 15$, $c = 5$ (20 désaccords, test exact). Réponse : $P(\operatorname{Bin}(20, \frac12) \le 5) = (1 + 20 + 190 + 1\ 140 + 4\ 845 + 15\ 504)/2^{20} \approx 0{,}0207$, d'où $p \approx 0{,}041$ : juste sous 5 %.

### Ex B9.4 — t apparié sur dix folds, puis corrigé à la manière de Nadeau et Bengio ✏️

**Réponse** : a) **0,9** ; b) **1,064** ; c) **2,68** ; d) **Vrai** ; e) **1,84** ; f) **Faux** ; g) **2,11**.

**Démarche** : a) somme 9,0, moyenne 0,9 point. b) Les écarts 0,3 ; −0,5 ; 1,5 ; −1,8 ; 0,6 ; −0,1 ; 0,2 ; −1,5 ; 0 ; 1,3 ont des carrés de somme 10,18 ; $s^2 = 10{,}18/9 \approx 1{,}131$, $s \approx 1{,}064$. c) $0{,}9/(1{,}064/\sqrt{10}) = 0{,}9/0{,}3363 \approx 2{,}68$. d) $2{,}68 > 2{,}262$ : le t naïf conclut (p ≈ 0,025). e) $\sqrt{(0{,}1 + 0{,}111) \times 1{,}131} = \sqrt{0{,}2388} \approx 0{,}4887$, $0{,}9/0{,}4887 \approx 1{,}84$. f) $1{,}84 < 2{,}262$ : le t corrigé ne conclut pas (p ≈ 0,10). g) $0{,}2111/0{,}1 \approx 2{,}11$ : la variance est plus que doublée.

Dans ta copie : le t corrigé, parce que les dix jeux d'entraînement partagent 8/9 de leurs exemples ; le t naïf traite dix mesures corrélées comme indépendantes. Pour trancher : un test à part, jamais vu, et McNemar sur ses désaccords.

**Erreurs fréquentes** : diviser par $k$ au lieu de $k - 1$ dans $s$ ; corriger avec $1/10$ au lieu de $1/9$ ; comparer à 1,96 (loi normale) au lieu de 2,262 (Student à 9 degrés de liberté).

**Variante** : les mêmes différences, mais **toutes augmentées de 0,5 point** (moyenne 1,4, même $s$). Réponse : t naïf $1{,}4/0{,}3363 \approx 4{,}16$, t corrigé $1{,}4/0{,}4887 \approx 2{,}86 > 2{,}262$ : les deux concluent.

### Ex B9.5 — Puissance et taille : combien d'exemples pour voir 2 points, et combien de jours d'A/B test ✏️

**Réponse** : a) **4 724** ; b) **9 448** ; c) **19 461** ; d) **53 211** ; e) **9** jours ; f) **14** jours.

**Démarche** : a) $\bar p = 0{,}86$ ; $1{,}959964\sqrt{2 \times 0{,}86 \times 0{,}14} \approx 0{,}96180$ ; $0{,}841621\sqrt{0{,}1275 + 0{,}1131} \approx 0{,}41282$ ; $(1{,}37462)^2/0{,}0004 \approx 4 \times 723{,}8$, arrondi à 4 724. b) Deux groupes : 9 448. c) Avec $p_2 = 0{,}86$ : $\bar p = 0{,}855$, numérateur $\approx 1{,}9460$, divisé par $0{,}0001$ : 19 460,1, arrondi à 19 461 : un écart deux fois plus petit, quatre fois plus d'exemples. d) $p_1 = 0{,}03$, $p_2 = 0{,}033$ : 53 210,3, arrondi à 53 211 par groupe. e) $2 \times 53\ 211/12\ 000 \approx 8{,}87$, soit 9 jours. f) Une semaine entière ne suffit pas ; deux : 14 jours.

Dans ta copie : la loi en $1/\text{écart}^2$. Des semaines entières, parce que les jours de la semaine n'ont pas les mêmes visiteurs. La règle de pouce donne $16 \times 0{,}1275/0{,}0004 = 5\ 100$ pour a) : elle arrondit $(1{,}96 + 0{,}84)^2 \times 2 \approx 15{,}7$ à 16 et prend $p(1-p)$ en $p_1$ seulement.

**Erreurs fréquentes** : arrondir à l'entier inférieur ; rendre le total au lieu de « par groupe » ; diviser le trafic d'une journée par $n$ sans le partager entre les deux groupes ; oublier d'arrondir la durée à des semaines.

**Variante** : même site, gain visé de 3,0 à 3,6 % (le double). Réponse : environ quatre fois moins d'exemples, 13 914 par groupe, soit 3 jours, arrondis à 7.

### Ex B9.6 — Le meilleur de m modèles identiques : le biais du maximum et la borne de Bonferroni ∂

**Réponse** : $\mathbb{E}[\hat p_{\max}] > p$ dès que les mesures peuvent différer ; avec 20 modèles et 300 exemples à 60 %, environ **+5,3 points** si les mesures étaient indépendantes ; un test indépendant redonne $p$ ; $P(\text{au moins un faux positif}) = 1 - (1 - \alpha)^m \le m\alpha$, d'où le seuil $\alpha/m$.

**Démarche** :
1. Pour chaque tirage, $\hat p_{\max} \ge \hat p_1$ ; l'espérance conserve l'inégalité : $\mathbb{E}[\hat p_{\max}] \ge \mathbb{E}[\hat p_1] = p$. Si $P(\hat p_2 > \hat p_1) > 0$, alors $\hat p_{\max} - \hat p_1 \ge 0$ est strictement positif avec une probabilité non nulle, et son espérance est strictement positive.
2. $\sigma = \sqrt{0{,}6 \times 0{,}4/300} \approx 0{,}0283$ ; $1{,}87 \times 2{,}83 \approx 5{,}3$ points. Les vingt modèles se trompent en partie sur les mêmes exemples : leurs mesures sont corrélées, elles s'écartent moins les unes des autres, et le maximum dépasse moins la moyenne (🔬 B9.23 mesure 4,4 points).
3. Soit $J$ l'indice choisi sur la validation. Le test est indépendant de la validation, donc de $J$ : pour tout $j$, $\mathbb{E}[\text{test}_ J \mid J = j] = \mathbb{E}[\text{test}_ j] = p$, et donc $\mathbb{E}[\text{test}_ J] = p$.
4. « Au moins un » est le contraire de « aucun » ; indépendants : $P(\text{aucun}) = (1 - \alpha)^m$. Dans tous les cas, $P(\bigcup_j E_j) \le \sum_j P(E_j) = m\alpha$.
5. Avec le seuil $\alpha/m$, chaque $P(E_j) = \alpha/m$, et la réunion reste sous $m \times \alpha/m = \alpha$. Le prix : chaque test devient plus exigeant, donc moins puissant ; un vrai écart modeste peut ne plus se voir.

**Erreurs fréquentes** : croire que le biais disparaît si chaque mesure est sans biais (le maximum ne l'est pas) ; réévaluer le gagnant sur la validation qui l'a choisi ; appliquer $1 - (1-\alpha)^m$ à des tests dépendants comme une égalité.

**Variante** : $m = 5$. Réponse : $1 - 0{,}95^5 \approx 0{,}226$, borne $5 \times 0{,}05 = 0{,}25$, seuil de Bonferroni 0,01 ; pour des normales indépendantes, $c_5 \approx 1{,}16$.

### Ex B9.7 — Fermi : annoter un jeu de test qui départage deux modèles à un point près 🧮

**Réponse** : environ **29 000** tickets pour deux échantillons séparés, environ **4 700** en apparié ; environ **80 heures** et **2 000 €** d'annotation ; avec 1 500 tickets, on ne voit qu'un écart d'environ **1,8 point**.

**Démarche** :
1. Deux échantillons : $16 \times 0{,}09/0{,}0001 = 14\ 400$ par groupe, 28 800 en tout.
2. Apparié : $7{,}85 \times 0{,}06/0{,}0001 \approx 4\ 710$ tickets. Hypothèse clé : 6 % de désaccords ; à vérifier sur quelques centaines de tickets non annotés (le désaccord se mesure sans label !).
3. $4\ 710 \times 2 \times 30$ s $\approx 78{,}5$ h ; à 25 € de l'heure, environ 1 960 €, plus le temps de régler les désaccords entre annotateurs.
4. $\delta \approx \sqrt{7{,}85 \times 0{,}06/1\ 500} \approx 0{,}0177$ : 1,8 point. On annonce ce seuil d'avance : « avec ce test, un écart inférieur à 1,8 point passera inaperçu dans plus d'un cas sur cinq ». Pistes : annoter d'abord les désaccords des deux modèles (les seuls exemples qui comptent pour McNemar), puis un échantillon des accords pour estimer l'accuracy de chacun.

**Erreurs fréquentes** : prendre la formule de deux groupes pour une comparaison appariée (six fois trop d'exemples) ; oublier le double annotateur ; promettre un écart d'un point avec 1 500 tickets.

**Variante** : si les deux modèles ne sont en désaccord que sur 3 % des tickets. Réponse : moitié moins, environ 2 360 tickets ; des modèles proches se départagent avec moins d'exemples, à condition de les comparer apparié.

<a id="reflexion"></a>

## 🗣️ ⚖️ 📄 Réflexion

### Ex B9.8 — « +0,5 point, on déploie ? » : répondre à une manager en cinq lignes 🗣️

**Réponse modèle** :
« 0,5 point sur 800 transactions, c'est 4 transactions : relancer le même test sur d'autres transactions pourrait inverser le classement, comme deux sondages de 800 personnes qui donnent 50,2 et 49,8 %.
Je vais comparer les deux modèles sur exactement les mêmes transactions, en ne regardant que celles où ils ne sont pas d'accord : c'est là que se joue la différence.
Pour trancher sur un écart aussi petit, il faudrait plusieurs milliers de transactions ; on peut les avoir en faisant tourner le nouveau modèle en parallèle, sans qu'il décide, pendant deux semaines.
Ce qui compte pour nous, ce n'est pas l'accuracy, ce sont les fraudes manquées et les bons clients bloqués : je te les donne en euros.
Proposition : lundi, on lance le modèle en parallèle sur toutes les transactions ; dans deux semaines, tu as une décision chiffrée. »

**Ce qui compte** : une image concrète (4 transactions, deux sondages) ; une mesure appariée, dite simplement ; un délai et un moyen pour trancher ; la traduction en coûts métier ; une proposition qui avance. Pas de jargon, pas de refus sec.

### Ex B9.9 — Arrêter un A/B test dès que p < 0,05, publier la meilleure graine : où commence la tricherie ? ⚖️

**Réponse** :
1. **Le A/B test pressé.** Arrêt prématuré : le niveau de 5 % ne valait que pour un regard à quatre semaines ; regarder chaque jour multiplie les faux gagnants (🔮 B9.22 : environ un A/A test sur quatre en déclare un). C'est d'abord une **erreur de méthode**, qui devient **négligence** quand l'équipe savait que le test devait durer quatre semaines et l'a tu au comité. Conséquences : une décision d'investissement fondée sur un bruit, des utilisateurs exposés à un modèle peut-être moins bon. À faire : relancer ou reprendre le test jusqu'au terme prévu, annoncer le résultat avec son intervalle, ou passer à un test séquentiel conçu pour les regards répétés.
2. **La meilleure graine.** Sélection sur le bruit (le meilleur de dix) et comparaison déséquilibrée (dix graines contre une). Quand on **sait** qu'on en a lancé dix et qu'on le cache, c'est une **tricherie** : le lecteur ne peut pas corriger ce qu'il ne voit pas. Conséquences : d'autres chercheurs bâtissent sur un gain qui n'existe pas. À faire : rapporter la moyenne et l'écart-type des dix graines, et relancer la baseline avec autant de graines.
3. **Le sous-groupe.** Une quarantaine de sous-groupes testés à 5 % donnent presque à coup sûr un « gagnant » par hasard ($1 - 0{,}95^{40} \approx 87$ %). En faire le titre d'une plaquette, sans dire combien de sous-groupes ont été essayés, est une **tricherie** par omission. Conséquences : des médecins et des patients qui feraient confiance à un dépistage dont l'effet n'est pas établi ; en santé, une faute grave. À faire : déclarer l'analyse comme exploratoire, corriger (Bonferroni), et confirmer sur une étude nouvelle où ce sous-groupe est fixé **d'avance**.

Le plan d'analyse de l'équipe 1, en cinq lignes : hypothèse (« le nouveau modèle augmente le revenu par visiteur ») ; métrique principale (revenu par visiteur) et plus petit écart utile (+1,5 %) ; gardes (latence p95 ≤ +10 %, taux de retours) ; taille et durée (n par groupe, quatre semaines entières) ; analyse (une fois, à J + 28, test bilatéral à 5 %, intervalle de la différence).

**Erreurs fréquentes** : tout appeler « tricherie » (une erreur de méthode dite se corrige) ; oublier qui subit les conséquences ; oublier que le plan s'écrit **avant**.

**Variante** : le doctorant du cas 2 rapporte les dix graines, mais compare toujours à une baseline à une graine. Réponse : ce n'est plus une tricherie, c'est une comparaison déséquilibrée à corriger (relancer la baseline, ou dire la limite).

### Ex B9.10 — Dietterich (1998) : « Approximate Statistical Tests for Comparing Supervised Classification Learning Algorithms » 📄

**Réponse** :
1. La question : quel test permet de dire qu'un **algorithme** d'apprentissage fera mieux qu'un autre sur une tâche, à partir d'un dataset de taille limitée, sans se tromper trop souvent ? Un classifieur déjà entraîné ne varie plus : seul le tirage du test compte. Un algorithme, lui, sera réentraîné sur d'autres données : la variabilité de l'**entraînement** s'ajoute, et c'est elle que les tests sur un seul découpage ignorent.
2. Cinq tests : McNemar, la différence de deux proportions, le t apparié sur des découpages aléatoires répétés, le t apparié sur une validation croisée à 10 folds, et le **5 × 2 cv** (cinq répétitions d'une validation croisée à deux folds). Il recommande McNemar quand l'algorithme ne peut être entraîné qu'une fois, et le 5 × 2 cv quand on peut l'entraîner dix fois ; le t sur des découpages répétés est à proscrire.
3. Les découpages répétés partagent leurs exemples, d'entraînement et de test : les différences mesurées sont corrélées, et le t, qui les croit indépendantes, sous-estime la variance. Son erreur de type I dépasse nettement le niveau annoncé : c'est ce que 🔬 B9.19 mesure (58 % sur 10 × 10 folds).
3 bis. Le t à 10 folds a un excès plus modeste ; la différence de proportions ignore l'appariement et la variabilité de l'entraînement.
4. Nadeau et Bengio (2003) gonflent la variance par le terme $n_{\text{test}}/n_{\text{train}}$, qui tient compte du recouvrement ; le t corrigé ramène les faux positifs près du niveau, et permet de garder des validations croisées répétées.
5. Aujourd'hui, avec un test scellé de plusieurs milliers d'exemples, McNemar (ou un bootstrap apparié) sur ce test est la méthode la plus utile pour ton projet final ; la distinction classifieur / algorithme rappelle de répéter l'entraînement avec quelques graines pour ne pas confondre un modèle chanceux et une méthode meilleure.

**Erreurs fréquentes** : confondre classifieur et algorithme ; retenir « 10 folds, c'est bien » sans voir l'excès de faux positifs ; croire que l'article invalide McNemar (il le recommande).

**Variante** : lis ensuite Bouckaert et Frank (2004), « Evaluating the Replicability of Significance Tests for Comparing Learning Algorithms ». Réponse attendue : ils ajoutent la **reproductibilité** d'un test (rend-il la même conclusion sur un autre découpage ?) et recommandent une validation croisée répétée avec la correction de variance.

<a id="entretien"></a>

## 💼 Entretien

### B9.E1 — Ton nouveau modèle gagne 0,5 point d'accuracy : le mets-tu en production ? 💼

**Réponse modèle en 60 secondes** : « Pas sur ce seul chiffre. D'abord, sur combien d'exemples ? Sur 1 000 exemples à 90 %, l'erreur standard d'une accuracy vaut déjà près d'un point : 0,5 point peut être du bruit. Ensuite, je compare les deux modèles sur les mêmes exemples, en apparié : l'intervalle bootstrap de la différence, ou McNemar sur les désaccords. Je vérifie que le test n'a servi à aucun choix et que le gain tient sur plusieurs graines. Si l'écart est net, je regarde ce qu'il coûte (latence, maintenance) et ce qu'il rapporte au métier ; et je décide par un A/B test ou un déploiement progressif, avec des métriques de garde. »

**Ce qui compte** : un ordre de grandeur chiffré ; l'appariement ; le protocole (test propre, graines) ; le passage du statistique au métier ; une décision, pas un refus.

**Relances possibles** : « Et si l'intervalle est [0,1 ; 0,9] ? » (le gain est net mais petit : on décide sur son coût et sa valeur métier) · « Pourquoi pas juste deux intervalles côte à côte ? » (ils ignorent que les modèles se trompent ensemble ; seul l'intervalle de la différence répond) · « Combien d'exemples faudrait-il ? » (avec 5 % de désaccords, environ $7{,}85 \times 0{,}05/0{,}005^2 \approx 16\ 000$ pour voir 0,5 point à 80 %).

### B9.E2 — Comment compares-tu deux modèles de façon rigoureuse ? 💼

**Réponse modèle en 60 secondes** : « Je fixe le protocole avant : une validation pour choisir, un test qui ne sert qu'une fois. Les deux modèles sont notés sur les mêmes exemples du test, et je compare **apparié** : un bootstrap apparié donne l'intervalle de la différence, pour n'importe quelle métrique ; pour l'accuracy, McNemar sur les désaccords donne le test. Si je n'ai que de la validation croisée, je corrige le t (Nadeau et Bengio), parce que les folds partagent leurs exemples. Je répète l'entraînement avec quelques graines, et je rapporte l'écart, son intervalle, le test et le protocole. »

**Ce qui compte** : la séparation choix / mesure ; l'appariement ; un test adapté à la métrique ; la dépendance des folds ; les graines ; la phrase du rapport.

**Relances possibles** : « McNemar ou bootstrap ? » (McNemar pour l'accuracy, le bootstrap ou la permutation pour toute autre métrique et pour un intervalle) · « Et si on compare dix modèles ? » (une famille de tests : Bonferroni, ou mieux, choisir sur la validation et ne tester que le gagnant) · « Pourquoi pas un t sur 10 × 10 folds ? » (100 différences corrélées : le t naïf conclut à tort très souvent).

### B9.E3 — Comment dimensionnes-tu et mènes-tu un A/B test ? 💼

**Réponse modèle en 60 secondes** : « Avant de lancer, j'écris le plan : l'hypothèse, une métrique principale, le plus petit écart qui compte pour l'entreprise, et les métriques de garde (latence, désabonnements). J'en déduis la taille par groupe avec un calcul de puissance, environ $16 \cdot p(1-p)/\delta^2$ à 5 % et 80 %, puis la durée, arrondie à des semaines entières. La répartition est aléatoire et par utilisateur, et je vérifie qu'elle est équilibrée. Je ne m'arrête pas au premier p < 0,05 : chaque regard gonfle les faux positifs ; si l'on doit regarder en cours de route, j'utilise un test séquentiel. À la date prévue, j'analyse une fois : écart, intervalle, gardes, décision. »

**Ce qui compte** : le plan écrit d'avance ; la taille par la puissance ; les semaines entières ; les gardes ; l'arrêt prématuré.

**Relances possibles** : « Le trafic ne suffit pas pour voir 1 % ? » (viser un écart plus grand, allonger, réduire la variance avec CUPED, ou accepter de ne pas trancher) · « Un groupe a 52 % des utilisateurs ? » (un défaut de répartition : on cherche le bug avant de lire les résultats) · « Le test gagne mais une garde se dégrade ? » (on ne déploie pas ; on corrige et on relance).

### B9.E4 — Tu as essayé vingt variantes et la meilleure gagne 2 points : que rapportes-tu ? 💼

**Réponse modèle en 60 secondes** : « Pas ces 2 points tels quels : c'est le maximum de vingt mesures bruitées sur la même validation, donc optimiste. Sur quelques centaines d'exemples de validation, le gagnant de vingt modèles équivalents paraît meilleur de plusieurs points par pur hasard. Je réévalue le gagnant seul sur un test scellé, avec l'intervalle apparié de sa différence avec la baseline, et je dis dans le rapport qu'il y a eu vingt variantes. Si je dois comparer les vingt à la baseline, je corrige la famille de tests, par Bonferroni par exemple. »

**Ce qui compte** : nommer le biais de sélection ; un ordre de grandeur ; le test à part ; dire le nombre d'essais.

**Relances possibles** : « Et si on n'a pas de test à part ? » (validation croisée imbriquée, ou on le dit comme une limite et on confirme plus tard) · « Bonferroni n'est-il pas trop sévère ? » (si, avec beaucoup de tests ; d'où l'intérêt de tester peu, ou de contrôler le taux de fausses découvertes) · « Pourquoi le gagnant baisse-t-il sur le test ? » (le choix a profité du bruit de la validation, que le test ne partage pas).

<a id="notebook"></a>

## 📓 Notebook

### Ex B9.11 — D'où vient la variance d'une accuracy : graine, découpage, taille du test 🔬

**Réponse** : écart-type de l'accuracy : **0,36 point** pour la graine du modèle, **0,70** pour le découpage (test de 2 000 exemples), **3,06 / 1,49 / 0,68** pour des tests de 100 / 400 / 1 600 exemples, contre **3,05 / 1,52 / 0,76** pour $\sqrt{p(1-p)/n}$ ; la vérification porte sur l'écart-type des tests de 400 exemples (≈ 0,0149).

**Démarche** : chaque fonction ne fait varier qu'une source. La graine ne change que le modèle : ici, un gradient boosting est stable, et sa variance est la plus faible. Le découpage change le modèle **et** le test : son écart-type (0,70) est celui d'un test de 2 000 exemples (0,68), la part du modèle s'y voit à peine. Le tirage du test suit la formule à quelques pour cent près (les tirages sont sans remise dans une population de 5 160, d'où un écart-type un peu plus petit que la formule à 1 600). Conclusion : sur ce problème, la taille du test domine ; « +0,5 point » sur un seul découpage de 2 000 exemples est dans le bruit.

**Erreurs fréquentes** : changer à la fois la graine et le découpage dans `seed_spread_11` ; créer le générateur dans la boucle (`np.random.default_rng(seed)` à chaque tirage : 300 fois le même tirage, écart-type nul) ; tirer avec remise ; utiliser `np.std` sans `ddof=1` (sans effet sur la vérification, faible ici).

**Variante** : un `MLPClassifier` à la place du gradient boosting. Réponse : un réseau est bien plus sensible à sa graine (initialisation, ordre des batches) : l'écart-type des graines s'approche de celui du test, et il faut plusieurs graines pour le rapporter.

### Ex B9.12 — Prédire : seize fois plus de rééchantillons, une accuracy de 99 % : que devient l'intervalle ? 🔮

**Réponse** : a) **C** (mesuré : rapport 1,02) ; b) **B** (mesuré : 0,32).

**Démarche** : a) Les rééchantillons servent à estimer les percentiles d'une distribution qui ne dépend que du test ; plus de rééchantillons rendent ces percentiles plus précis, pas la distribution plus étroite. b) La largeur suit $\sqrt{p(1-p)/n}$ : $\sqrt{0{,}99 \times 0{,}01}/\sqrt{0{,}90 \times 0{,}10} \approx 0{,}33$. Près de 100 %, l'incertitude absolue est petite ; mais le nombre d'erreurs (une vingtaine sur 2 000) est petit aussi, et la loi normale devient une mauvaise approximation pour une accuracy de 199 sur 200 : on préfère le bootstrap, ou l'intervalle de Wilson.

**Erreurs fréquentes** : croire que $n_{\text{boot}}$ joue comme $n$ ; croire que la largeur ne dépend que de $n$.

**Variante** : un modèle à 50 % sur les mêmes 2 000 exemples. Réponse : $\sqrt{0{,}25}/\sqrt{0{,}09} \approx 1{,}67$ fois plus large que A.

### Ex B9.13 — bootstrap_ci et paired_bootstrap_diff 🔨

**Réponse** : la référence (`solutions/mylearn_ref/eval_stats.py`) :

```python
def bootstrap_ci(metric_fn, y_true, y_pred, n_boot=1000, seed=0, alpha=0.05):
    n_boot = _count(n_boot, "n_boot")                  # an integer >= 1
    alpha = _open_unit(alpha, "alpha")                 # strictly between 0 and 1
    y, pred = _paired(y_true, y_pred)                  # copies, one row per example, at least 2 examples
    n = len(y)
    estimate = float(metric_fn(y, pred))
    rng = np.random.default_rng(seed)
    values = np.empty(n_boot)
    for b in range(n_boot):
        index = rng.integers(0, n, size=n)
        values[b] = metric_fn(y[index], pred[index])
    low, high = np.percentile(values, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return estimate, float(low), float(high)
```

`paired_bootstrap_diff` fait la même boucle avec **un** `index` pour les deux modèles et `values[k] = m(y[i], a[i]) - m(y[i], b[i])`, après avoir vérifié que `pred_a` et `pred_b` ont la même forme.

**Démarche** : les tirages sont imposés (un `rng.integers(0, n, size=n)` par rééchantillon, dans l'ordre) pour que les tests puissent exiger les mêmes nombres que leur référence ; c'est un choix de testabilité, pas une contrainte statistique. Tirer tous les indices d'un coup, `rng.integers(0, n, size=(n_boot, n))`, donne exactement les mêmes, ligne par ligne, et va plus vite : le générateur consomme son flux dans le même ordre. L'estimation est la métrique sur tout le test : la moyenne des rééchantillons est un autre nombre, légèrement biaisé pour une métrique non linéaire (F1, AUC). Les entrées sont copiées par `np.array` : la fonction ne modifie jamais ce qu'elle reçoit.

**Erreurs fréquentes** : créer le générateur dans la boucle (le même rééchantillon à chaque tour) ; tirer les indices de l'apparié deux fois, un pour chaque modèle ; `np.percentile(values, [alpha / 2, 1 - alpha / 2])` (des percentiles 0,025 au lieu de 2,5) ; rendre la moyenne des rééchantillons comme estimation ; oublier de refuser `alpha = 1,5`.

**Variante** : un bootstrap **par groupes** (un patient a plusieurs images). Réponse : on tire des indices de **groupes** avec remise, puis on prend toutes les lignes de chaque groupe tiré ; un rééchantillon n'a alors plus exactement $n$ lignes.

### Ex B9.14 — Quatre métriques, quatre intervalles : accuracy, F1 et AUC sur California classée, RMSE sur California 📦

**Réponse** (1 000 rééchantillons, graine 0) : accuracy A 0,898 [0,885 ; 0,911], B 0,882 [0,867 ; 0,895] ; F1 A 0,898 [0,883 ; 0,912], B 0,880 [0,863 ; 0,895] ; AUC A 0,964 [0,957 ; 0,971], B 0,956 [0,948 ; 0,963] ; RMSE A 0,484 [0,452 ; 0,512], B 0,539 [0,503 ; 0,570] (en centaines de milliers de dollars).

**Démarche** : un dictionnaire qui associe à chaque métrique sa fonction, sa vérité et ses prédictions évite huit appels écrits à la main. L'AUC prend les **probabilités** : avec des classes prédites, elle se réduit à un seul point de la courbe ROC. L'AUC a l'intervalle le plus étroit relativement à sa valeur (environ ±0,7 point) : elle utilise tout l'ordre des probabilités, pas seulement le côté du seuil. L'intervalle de la RMSE n'est pas symétrique : les grosses erreurs, rares, pèsent beaucoup dans un carré, et leur présence ou non dans un rééchantillon tire la RMSE vers le haut.

**Erreurs fréquentes** : `roc_auc_score(y, PRED_A)` ; `mean_squared_error` sans la racine ; comparer à `R_TEST` pour une métrique de classification ; oublier l'ordre de `ROWS_14`.

**Variante** : la precision à un seuil de 0,8 sur `PROBA_A`. Réponse : `metric = lambda y, p: precision_score(y, p >= 0.8)` passée à `bootstrap_ci` avec `PROBA_A` : le bootstrap ne demande qu'une fonction de (vérité, prédictions).

### Ex B9.15 — Lire un graphique d'intervalles : chevauchement, différence appariée, conclusion 📈

**Réponse** : a) **True** ; b) **False** ; c) **A** ; d) **A** ; e) **False**.

**Démarche** : a) B monte jusqu'à 0,8955, A descend jusqu'à 0,8852 : les intervalles se chevauchent. b) L'intervalle apparié de l'accuracy, [0,0070 ; 0,0275], exclut 0. c) Donc A bat B en accuracy au niveau 5 % : le chevauchement de a) ne décide rien. d) La RMSE de A − B vaut −0,056 [−0,069 ; −0,041] : tout négatif, A est nettement meilleur. e) L'AUC de A − B, [0,0050 ; 0,0126], exclut 0. Phrase : « A (gradient boosting) bat B (forêt aléatoire) de 1,6 point d'accuracy, IC 95 % apparié [0,7 ; 2,8], sur 2 000 exemples de test. »

**Erreurs fréquentes** : conclure « pas de différence » sur a) ; lire la RMSE comme un score à maximiser.

**Variante** : si l'intervalle apparié avait été [−0,3 ; 1,9]. Réponse : pas de conclusion au niveau 5 % ; on écrirait l'écart mesuré et son intervalle, sans « A bat B ».

### Ex B9.16 — mcnemar_test et permutation_test 🔨

**Réponse** : la référence, pour McNemar :

```python
right_a, right_b = a == y, b_pred == y
b = int(np.sum(right_a & ~right_b))
c = int(np.sum(~right_a & right_b))
m = b + c
if m == 0:
    return b, c, 1.0
if exact is None:
    exact = m < 25
if exact:
    tail = sum(math.comb(m, i) for i in range(min(b, c) + 1)) / 2 ** m
    return b, c, float(min(1.0, 2 * tail))
return b, c, float(math.erfc(math.sqrt((abs(b - c) - 1) ** 2 / m / 2)))
```

et pour la permutation, une boucle de `n_perm` tours : `swap = (rng.random(n) < 0.5).reshape((n,) + (1,) * (a.ndim - 1))`, `a_star = np.where(swap, b, a)`, `b_star = np.where(swap, a, b)`, puis le compte des `abs(d_star) >= abs(d) - 1e-12` et `(C + 1) / (n_perm + 1)`. Sur A contre B : $b = 70$, $c = 37$, McNemar exact p ≈ 0,0018, corrigé p ≈ 0,0020, permutation p ≈ 0,003 (300 permutations).

**Démarche** : seuls les désaccords entrent dans McNemar (107 exemples sur 2 000). $P(\chi^2_1 > x) = P(|Z| > \sqrt x) = \operatorname{erfc}(\sqrt{x/2})$ : pas besoin de SciPy. La permutation est le même test, pour n'importe quelle métrique : pour l'accuracy, échanger les prédictions d'un exemple d'accord ne change rien, et elle retrouve McNemar. La tolérance de $10^{-12}$ compte les permutations égales à l'écart observé malgré les arrondis. Sur 300 permutations, aucune n'atteint l'écart observé : p = 1/301, la plus petite valeur possible ; pour voir plus fin, il faut plus de permutations.

**Erreurs fréquentes** : diviser par $n$ au lieu de $b + c$ ; oublier le cas $b + c = 0$ (division par zéro) ; choisir le test exact pour $b + c \le 25$ au lieu de $< 25$ ; échanger les prédictions de tous les exemples à la fois ; écrire dans `pred_a` (les entrées doivent rester intactes).

**Variante** : un test **unilatéral** (« A est-il meilleur ? »). Réponse : on ne compte que les $d^\ast \ge d$, et la p-valeur est environ divisée par deux ; à n'utiliser que si le sens a été fixé **avant** de regarder.

### Ex B9.17 — Prédire : un point d'écart sur 2 000 exemples, McNemar le voit-il ? 🔮

**Réponse** : a) **True** (p = 0,034) ; b) **False** (p = 0,34) ; c) **False** (p = 0,37).

**Démarche** : sous $H_0$, $b - c$ a un écart-type d'environ $\sqrt{b + c}$. Avec 80 désaccords, 20 de différence font $20/\sqrt{80} \approx 2{,}2$ écarts-types ; avec 400, $20/\sqrt{400} = 1$. Le même écart d'un point est net quand les deux modèles se ressemblent beaucoup (peu de désaccords, presque tous gagnés par B), banal quand ils se trompent différemment. Le test sans appariement suppose deux tests différents : son erreur standard ($\approx 1{,}1$ point) ignore que les 1 670 ou 1 510 accords sont communs.

**Erreurs fréquentes** : croire que la p-valeur ne dépend que de l'écart d'accuracy ; appliquer un test de deux proportions à deux modèles notés sur le même test.

**Variante** : 40 désaccords, B en gagne 30. Réponse : $(|10 - 30| - 1)^2/40 = 9{,}025$, p ≈ 0,0027 : très net, pour le même point d'écart.

### Ex B9.18 — La fonction compare_models qui conclut trop vite : quatre erreurs à trouver 🐛

**Réponse** : **CDFG**. (C) deux jeux d'indices : le bootstrap n'est plus apparié ; (D) les percentiles 5 et 95 donnent un intervalle à 90 % ; (F) la statistique divise par $n$ au lieu de $b + c$ ; (G) la p-valeur est divisée par 2, alors que le χ² est déjà bilatéral. La correction : un seul `i = rng.integers(0, n, size=n)` pour les deux modèles, `np.percentile(diffs, [2.5, 97.5])`, `(abs(b - c) - 1) ** 2 / (b + c)` (et `p = 1.0` sans désaccord), `stats.chi2.sf(statistic, df=1)`.

**Démarche** : (C) élargit l'intervalle (les deux modèles ne bougent plus ensemble) et peut faire manquer un vrai écart ; (D) le rétrécit et fait conclure trop vite ; (F) écrase la statistique (diviser par 100 au lieu de 5 la rend presque nulle) et fait manquer tout écart ; (G) divise la p-valeur par deux et fait conclure trop vite. Deux erreurs poussent vers une conclusion trop hâtive, deux vers l'aveuglement : c'est pourquoi les résultats « avaient l'air plausibles ». Sur Penguins, la fonction corrigée donne A − B = +5 points [1,0 ; 9,0], 5 désaccords tous gagnés par A, p = 0,074 : pas de gagnant. Avec 5 désaccords, l'intervalle bootstrap, qui ne voit que ces 5 exemples, est trop optimiste ; le test exact (p = 2/32 ≈ 0,063) confirme qu'on ne peut pas conclure. Il faudrait un test plus grand.

**Erreurs fréquentes** : désigner (E), qui est juste ($b$ et $c$ sont bien définis) ; désigner (H), qui ne choisit un gagnant que si la p-valeur passe ; corriger (F) sans traiter $b + c = 0$.

**Variante** : la même fonction pour une AUC. Réponse : McNemar ne s'applique plus (pas de « juste » ou « faux » par exemple) ; on remplace (E) à (G) par un test par permutation sur l'AUC.

### Ex B9.19 — Les folds ne sont pas indépendants : faux positifs du t apparié naïf et du t corrigé 🔬

**Réponse** : sur 100 datasets où les deux modèles se valent : **6 %** de faux positifs pour le t naïf sur 10 folds, **58 %** pour le t naïf sur 10 × 10 folds, **6 %** pour le t corrigé sur 10 × 10 folds ; la vérification porte sur 0,58.

**Démarche** : `naive_t_19` est `scipy.stats.ttest_1samp(d, 0).pvalue` écrit à la main ; `corrected_t_19` remplace $s^2/k$ par $(1/k + 1/9) \cdot s^2$. Sur une validation croisée simple, le t naïf reste proche du niveau ici (les folds de test sont disjoints). Répéter dix fois réutilise chaque exemple dix fois : les 100 différences ne valent guère plus que les 10 premières, mais le t naïf divise par $\sqrt{100}$ : il devient trois fois trop confiant. La correction tient compte du recouvrement des jeux d'entraînement et du fait qu'on n'a qu'**un** dataset ; elle ramène le taux près de 5 %. Elle reste une approximation (la covariance exacte dépend du modèle).

**Erreurs fréquentes** : `d.std()` sans `ddof=1` ; une p-valeur unilatérale (oublier le facteur 2) ; corriger avec `test_share` au lieu de `test_share / (1 - test_share)`.

**Variante** : le t naïf sur les 10 premières différences de **chaque** répétition, puis la moyenne des dix p-valeurs. Réponse : chaque p-valeur est celle d'une validation croisée simple, mais leur moyenne n'est pas une p-valeur ; on ne combine pas des tests sur les mêmes données sans méthode adaptée.

### Ex B9.20 — sample_size_for_gap 🔨

**Réponse** : la référence :

```python
z = NormalDist()
z_alpha, z_beta = z.inv_cdf(1 - alpha / 2), z.inv_cdf(power)
p_bar = (p1 + p2) / 2
numerator = z_alpha * math.sqrt(2 * p_bar * (1 - p_bar)) + z_beta * math.sqrt(p1 * (1 - p1) + p2 * (1 - p2))
return int(math.ceil(numerator ** 2 / gap ** 2 - 1e-9))
```

après les refus (`p`, `p + gap`, `power`, `alpha` dans $]0, 1[$, `gap` non nul). `sample_size_for_gap(0.80, 0.02) = 6 039`, `(0.5, 0.05) = 1 565`.

**Démarche** : la formule vient de la puissance du test z : on veut que $|\text{écart}|\sqrt n$ dépasse $z_{1-\alpha/2}$ fois l'écart-type sous $H_0$ (variance $2\bar p\bar q$) plus $z_{1-\beta}$ fois l'écart-type sous l'alternative (variance $p_1q_1 + p_2q_2$). Le $-10^{-9}$ évite qu'un $n$ exactement entier passe au suivant par une erreur d'arrondi ($4 \times 724{,}0000000001$). La vérification contrôle la définition (la puissance atteint la cible à $n$, pas à $n - 1$), une simulation, et statsmodels quand il est là (taille d'effet en arc sinus : quelques % d'écart).

**Erreurs fréquentes** : `round` au lieu de l'arrondi supérieur ; oublier la racine de $2\bar p\bar q$ ; prendre $z_{1-\alpha}$ (test unilatéral) ; accepter `power=80`.

**Variante** : un groupe B deux fois plus petit que A (ratio 1/2). Réponse : la variance de la différence devient $p_1q_1/n + p_2q_2/(n/2)$ ; il faut plus d'exemples en tout qu'avec deux groupes égaux, d'où la répartition 50/50 par défaut.

### Ex B9.21 — La puissance par simulation : un test qui ne voit rien n'a rien prouvé 🔬

**Réponse** : pour 80 % de base et 2 points d'écart, la puissance simulée vaut **28,1 / 50,3 / 79,2 / 97,7 %** avec 1 509 / 3 019 / 6 039 / 12 078 exemples par groupe, contre 28,8 / 50,8 / 80,0 / 97,7 % pour la formule ; la vérification porte sur 79,2 %.

**Démarche** : `rng.binomial(n, p, n_sims)` simule d'un coup les succès de `n_sims` groupes. La simulation retrouve la formule à un point près (la formule est une approximation normale, la simulation a son propre bruit : $\sqrt{0{,}8 \times 0{,}2/4\ 000} \approx 0{,}6$ point). Avec $n_{80}/4$ exemples par groupe, un A/B test sur trois seulement voit un écart pourtant réel : sept fois sur dix, il conclurait « pas de différence » à tort. D'où : « p > 0,05 » ne veut pas dire « équivalents » ; on rapporte l'intervalle, et l'écart que le test pouvait voir.

**Erreurs fréquentes** : tirer B avant A (l'ordre des tirages change les nombres) ; un $\hat p$ par groupe au dénominateur (un autre test z, un peu différent) ; une p-valeur au lieu de la comparaison $|z| > 1{,}96$.

**Variante** : la même simulation avec un écart **nul**. Réponse : la part des tests qui « voient » un écart tombe à environ 5 % : c'est le niveau, l'erreur de type I.

### Ex B9.22 — Prédire : un A/A test regardé chaque jour et arrêté dès que p < 0,05, combien de faux gagnants ? 🔮

**Réponse** : a) **C** (mesuré : 24,9 %) ; b) **A** (mesuré : 5,6 %).

**Démarche** : chaque soir offre une chance de franchir le seuil ; les statistiques de deux soirs voisins sont très corrélées (elles partagent presque toutes leurs données), donc vingt regards ne font pas $1 - 0{,}95^{20} \approx 64$ %, mais tout de même un A/A test sur quatre déclare un gagnant. Un seul regard au jour 20 garde le niveau annoncé (5,6 %, à l'erreur de simulation près sur 4 000 tests). La figure ci-dessous montre trente A/A tests d'un autre réglage, suivis trente jours :

![Trente A/A tests suivis trente jours : la statistique z de chacun se promène ; ceux qui franchissent ±1,96 au moins un jour sont en orange, bien plus nombreux que ceux qui sont au-delà le dernier jour](figures/peeking.png)

*À regarder : les courbes orange franchissent la bande au moins une fois puis reviennent ; seul le dernier jour compte pour un test à taille fixe.*

**Erreurs fréquentes** : croire que regarder ne change rien ; croire que le taux vaut $1 - 0{,}95^{20}$ (les regards ne sont pas indépendants).

**Variante** : regarder seulement à la fin de chaque semaine (3 regards). Réponse : le taux monte moins, autour de 10 % ; les tests séquentiels conçus pour cela (seuils plus sévères au début, p-valeurs « toujours valides ») le ramènent à 5 %.

### Ex B9.23 — Vingt modèles de même valeur : le gagnant de la validation, revu sur un test à part 🔬

**Réponse** : sur 30 validations de 300 exemples, le gagnant y fait en moyenne **64,1 %**, puis **59,7 %** sur un test de 2 000 exemples : un optimisme moyen de **4,4 points** (vérifié). Sur 5 000 familles de 20 comparaisons sans écart vrai, au moins un « gagnant » à 5 % dans **63,3 %** des cas, **4,6 %** avec Bonferroni.

**Démarche** : par symétrie, les vingt modèles valent exactement autant (environ 59,3 %) ; le gagnant de la validation est celui dont le bruit a été le plus favorable, et ce bruit ne se retrouve pas sur le test. L'optimisme mesuré (4,4 points) est un peu sous le calcul de ∂ B9.6 pour des mesures indépendantes (5,3 points), parce que les modèles partagent des features et se trompent en partie sur les mêmes exemples. Pour la famille de tests, $1 - 0{,}95^{20} = 64{,}2$ % et Bonferroni ramène sous 5 %. Le remède le plus sûr reste structurel : une validation pour choisir, un test à part pour le gagnant seul.

**Erreurs fréquentes** : noter chaque modèle sur toutes les colonnes (`X` au lieu de `X[:, window(k)]`) ; calculer l'optimisme avec le meilleur score de test au lieu du score de test **du gagnant de la validation** ; Bonferroni avec `alpha * m`.

**Variante** : une validation de 3 000 exemples. Réponse : l'erreur standard est divisée par $\sqrt{10} \approx 3{,}2$, et l'optimisme aussi, vers 1,4 point : plus la validation est grande, moins le choix profite du bruit.

### Ex B9.24 — Rapporter un résultat : le tableau avec intervalles, les graines, le protocole, la fiche modèle 📦

**Réponse** : `fr_interval_24(0.8993, 0.8851, 0.9116)` rend `"89,9 % [88,5 ; 91,2]"` ; la table : A accuracy 89,8 % [88,5 ; 91,1], B 88,2 % [86,7 ; 89,5], A AUC 96,4 % [95,7 ; 97,1], B 95,6 % [94,8 ; 96,3], A − B accuracy 1,6 points [0,6 ; 2,7], A − B AUC 0,9 points [0,5 ; 1,3] (1 000 rééchantillons, graine 0). La section de fiche modèle ajoute le protocole, McNemar (p = 0,002) et trois graines.

**Démarche** : le formatage se teste comme du code : des cas avec négatif, sans unité, et des valeurs qui ne tombent pas sur une limite d'arrondi. Une différence s'écrit en **points**, pas en %. La section de la fiche modèle dit sur quoi (2 000 exemples, ouverts une fois), comment (bootstrap percentile apparié), avec quelle confiance (McNemar), avec quelle stabilité (trois graines) et dans quelles limites (un découpage, des données de 1990). Ce qui manque encore pour refaire l'expérience : le commit du code, les versions des bibliothèques, la graine du découpage et l'empreinte des données (B7).

**Erreurs fréquentes** : écrire « 1,6 % » pour une différence de points ; un tiret « - » au lieu du signe moins ; arrondir au moment du calcul au lieu de l'affichage.

**Variante** : ajouter une ligne « A F1 ». Réponse : une ligne de plus dans `lines`, `bootstrap_ci(f1_score, Y_TEST, PRED_A, …)`, et une ligne de plus dans la table Markdown.

### Ex B9.25 — Tester du code statistique : un test de couverture reproductible qui attrape un mutant 🛠️

**Réponse** :

```python
def test_coverage_25():
    rng = np.random.default_rng(2025)
    p_true, n, runs = 0.8, 150, 200
    hits = 0
    for _ in range(runs):
        right = (rng.random(n) < p_true).astype(int)
        _, low, high = bootstrap_ci(lambda y, p: float(np.mean(y == p)), np.ones(n, dtype=int), right,
                                    n_boot=200, seed=int(rng.integers(1_000_000)))
        hits += low <= p_true <= high
    assert 0.90 <= hits / runs <= 0.99, f"coverage {hits / runs:.3f}, expected 0.90 to 0.99"
```

Il passe sur le bootstrap correct (environ 1 s), échoue sur le mutant à 80 % (couverture vers 0,78, loin sous 0,90 : attrapé quelle que soit la graine) et sur le mutant sans remise (couverture nulle). Un mutant à 90 % serait mal choisi : sa couverture tombe sur la borne 0,90, et le test l'attraperait une fois sur deux selon sa graine.

**Démarche** : la vérité est connue par construction (la vérité tout à 1, la prédiction juste avec probabilité `p_true`). Sur 200 jeux, la part de succès d'une méthode à 95 % a un écart-type de $\sqrt{0{,}95 \times 0{,}05/200} \approx 1{,}5$ point : $[0{,}90 ; 0{,}99]$ laisse plus de trois écarts-types de marge en bas, et le bootstrap percentile d'une proportion couvre un peu moins que 95 %. Une plage $[0{,}949 ; 0{,}951]$ échouerait presque à chaque fois sur un code juste. La graine fixe rend le verdict identique à chaque exécution : un test qui échoue une fois sur cinquante au hasard rend l'intégration continue rouge sans raison, et l'équipe apprend à l'ignorer.

**Erreurs fréquentes** : une seule simulation ; une graine différente à chaque exécution ; une plage trop étroite ; un `n_boot` de 1 000 qui fait durer le test une minute.

**Variante** : attraper un troisième mutant, qui rend la moyenne des rééchantillons au lieu de l'estimation. Réponse : la couverture ne le voit pas ; il faut un test d'**égalité** sur un cas fixe (l'estimation doit valoir la métrique sur tout le test), d'où les deux sortes de tests de `test_chb9_eval_stats.py`.

### Ex B9.26 — Défi : prouve que ton modèle bat la baseline, ou dis honnêtement que tu ne peux pas 🏆

**Réponse** (une solution parmi d'autres) : un `HistGradientBoostingClassifier` choisi sur la validation (`learning_rate=0.05`, `max_leaf_nodes=15` : 75,9 % contre 72,7 % pour la baseline) ; test ouvert une fois ; A − B = **+0,2 point**, IC 95 % apparié **[−1,5 ; +2,0]**, McNemar p ≈ **0,87** (161 désaccords contre 157) : **`not_shown`**. Le défi est réussi (zéro faute). La vérité, mesurée sur 200 000 exemples neufs : 74,6 % contre 73,5 %, un écart réel de 1,1 point, que le test de 2 000 exemples ne pouvait pas voir à coup sûr.

**Démarche** : la validation annonçait 3,2 points d'écart : c'était le gagnant de neuf réglages sur 1 000 exemples, optimiste (209.6). Le test, lui, mesure +0,2 point avec un intervalle de ±1,7 point : la conclusion honnête est « non démontré ». Ce n'est pas un échec : c'est la bonne phrase. Au client : « Sur 2 000 exemples jamais vus, le nouveau modèle fait +0,2 point [−1,5 ; +2,0] : on ne peut pas dire qu'il bat la baseline. Pour voir un point d'écart avec 80 % de chances, avec 16 % de désaccords entre les deux modèles, il faudrait environ $7{,}85 \times 0{,}16/0{,}01^2 \approx 12\ 500$ exemples. » Un autre modèle pouvait tomber sur « better » : le défi juge la cohérence de la conclusion avec la preuve, pas son sens.

**Erreurs fréquentes** : annoncer « better » parce que la validation le disait ; rouvrir le test pour essayer un autre modèle (refusé, compté) ; réentraîner le modèle après l'ouverture ; un intervalle non apparié (trop large) ; une p-valeur de deux proportions indépendantes ; « not_shown » écrit comme « les modèles se valent ».

**Variante** : avec un test de 20 000 exemples, la même différence vraie (1,1 point). Réponse : l'intervalle aurait une demi-largeur d'environ $1{,}96\sqrt{0{,}16/20\ 000} \approx 0{,}55$ point ; l'écart serait vu dans la grande majorité des cas, et la conclusion deviendrait « better ».
