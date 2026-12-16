# 4 · Règle de Bayes — fiche de cours

> Une seule formule, qui **met à jour une croyance** quand une observation arrive : la règle de Bayes. Tu la vois d'abord sur un mur peint (exclure, renormaliser, recommencer), tu la nommes terme par terme, tu la relis dans un test de dépistage, puis tu la répètes en boucle sur 2, 5 et 500 hypothèses. La fiche ajoute ce que la pratique exige : les log-probabilités contre l'underflow, la loi Beta, l'estimateur MAP et l'intervalle de crédibilité.

| | |
|---|---|
| **Livre** | vol. 1, ch. 4 « Bayes' Rule », p. 153-204 (§4.1 à §4.7) ; annexe repliée en fin de fiche |
| **Temps total estimé** | ≈ 13 h : la fiche ≈ 1 h (ses ✋ et ses mini-exemples compris), exercices ≈ 11 h, 18 flashcards ≈ 0,6 h ; lecture d'origine facultative (annexe en fin de fiche) |
| **Prérequis** | 0B (notation $\prod$, logarithme et $\log(ab) = \log a + \log b$) · ch. 2 (loi de Bernoulli, espérance, `bootstrap_ci`) · ch. 3 (probabilités conditionnelle, jointe et marginale, règle du produit, formule des probabilités totales, matrice de confusion, precision, NPV, prévalence, `pd.crosstab`) |
| **Fichiers du chapitre** | `02_exercices.md` (quiz, rappels, papier, réflexion, entretien) · `03_notebook.ipynb` · `04_indices.md` · `05_solutions.md` et `05_solutions.ipynb` · `06_mes_reponses.md` · `flashcards.csv` |
| **mylearn** | `bayes.py` : 5 fonctions (l'évidence, la règle de Bayes, la boucle posterior → prior, le biais d'une pièce en log-probabilités, l'intervalle de crédibilité), écrites dans le notebook (4.14, 4.16, 4.24, 4.25) ; leurs idées resservent au ch. 9 (droite ajustée « à la Bayes ») et au ch. 13 (Naïve Bayes) |

## Feuille de route

**Objectif en une phrase :** savoir retourner une probabilité conditionnelle (du « test positif sachant malade » au « malade sachant test positif »), enchaîner des observations sans que le calcul s'effondre, et dire à quel point on est sûr du résultat. **Temps :** ≈ 13 h, soit 5 séances de 2 h 30 ; parcours rapide ≈ 5,5 h.

1. ☐ **Lis** §4.1 à §4.4.2 (les deux écoles, le mur, la règle et ses quatre termes) → quiz Q1 à Q7, rappels R2 et R3 → papier ✏️ 4.1 à 4.3.
2. ☐ **Notebook**, partie A (4.12 à 4.15) : la prédiction 🔮 4.12 **avant** de lire le §4.6.2, puis `evidence`, `bayes_posterior` et Bayes chez les manchots.
3. ☐ **Lis** §4.5 à §4.6.2 et Compléments (1) (dépistage, boucle, underflow) → quiz Q8, Q9, rappel R1, papier 4.4, 4.5, 4.8, oral 4.9 → notebook partie B (4.16 à 4.20).
4. ☐ **Lis** §4.7 et Compléments (2) et (3) (plusieurs hypothèses, loi Beta, MAP, intervalle de crédibilité) → quiz Q10, papier 4.6, 4.7 → notebook parties C et D (4.21 à 4.26 ; manipule le posterior entre 4.21 et 4.22).
5. ☐ **Partie 0** du notebook (en fin de notebook) : reporte tes réponses papier, puis compare avec `05_solutions.md` ; réflexion 4.10 et 4.11.
6. ☐ **Entretien** E1 à E4 à voix haute, puis les **flashcards** (10 min par jour jusqu'au ch. 5).

Si tu bloques : règle des 15 minutes, puis `04_indices.md`, un niveau à la fois.

<details>
<summary>Quel exercice pour quelle section (tableau de correspondance)</summary>

| Section | Quiz 🧠 et rappels 🔁 | Papier ✏️ ∂ et réflexion | Notebook | Entretien 💼 |
|---|---|---|---|---|
| 4.1 Pourquoi ce chapitre | Q1 | | | |
| 4.2 Fréquentiste et bayésien | Q1, Q2, Q3 | 4.10, 4.11 | 4.13, 4.25 | E2, E4 |
| 4.3 Lancer des pièces | Q4, R3 | | 4.13 | |
| 4.4 Une pièce équilibrée ? | Q5 | 4.1, 4.2 | 4.14 | |
| 4.4.1 et 4.4.2 La règle de Bayes, ses quatre termes | Q6, Q7 | 4.1, 4.3, 4.9, 4.10 | 4.14, 4.15, 4.23 | E1, E3 |
| 4.5 Le dépistage : Bayes et la matrice de confusion | Q8, R1 | 4.4, 4.8 | 4.20 | E1 |
| 4.6 et 4.6.1 La boucle posterior → prior | Q9, R2 | 4.5, 4.7, 4.8 | 4.16, 4.18, 4.20, 4.26 | |
| 4.6.2 Quelle pièce avons-nous ? | Q10 | | 4.12, 4.17, 4.19 | |
| 4.7 Plusieurs hypothèses | Q7, Q10 | 4.6, 4.7 | 4.15, 4.18, 4.21, 4.22, 4.24, 4.25, 4.26 | |
| Compléments (1) à (3) : log-probabilités, loi Beta, MAP, intervalle de crédibilité | | 4.11 | 4.18, 4.22, 4.24, 4.25 | E2, E3 |

</details>

<details>
<summary>Lire les formules</summary>

$H$ désigne une **hypothèse** (« la pièce est équilibrée ») et $O$ une **observation** (« le lancer a donné face ») ; $H_1, \ldots, H_K$ sont $K$ hypothèses qui s'excluent et couvrent tous les cas. $P(H \mid O)$ se lit « probabilité de $H$ sachant $O$ », comme au ch. 3. Le **biais** d'une pièce, sa probabilité de tomber sur face, se note $\theta$ (thêta). Dans une suite de lancers, $h$ compte les faces et $t$ les piles, et $n = h + t$. Rien ne dépasse le ch. 3, sauf quatre notions introduites dans des encadrés 🧮 : les cotes et le rapport de vraisemblance, l'underflow des nombres à virgule flottante, l'astuce log-sum-exp et la loi Beta (sa formule est donnée, sans intégrale).

</details>

## Objectifs d'apprentissage

À la fin du chapitre, tu sais :
- **expliquer** la différence entre les points de vue fréquentiste et bayésien, sans caricature ;
- **démontrer** la règle de Bayes à partir de la règle du produit et **nommer** ses quatre termes ;
- **calculer** un posterior à la main pour deux hypothèses, puis pour un petit nombre d'hypothèses ;
- **relier** la règle de Bayes à la matrice de confusion (precision, NPV) et au problème de la prévalence ;
- **implémenter** la mise à jour séquentielle et **vérifier** qu'elle ne dépend pas de l'ordre des observations ;
- **diagnostiquer et corriger** un underflow numérique en passant aux log-probabilités ;
- **calculer et interpréter** un intervalle de crédibilité et le **comparer** à un intervalle de confiance bootstrap.

> 🎯 **Où tu vas t'en servir**
> - **Mini-projet :** MP1.3 : les probabilités de ton détecteur de langue se lisent comme des posteriors, et son prior est la part de chaque langue dans le corpus ; MP1.5 : tu discutes la fiabilité d'un score avec un intervalle, comme en 4.25.
> - **Entretien :** « expliquez-moi la règle de Bayes avec un test médical » (💼 4.E1), « fréquentiste ou bayésien, quelle différence en pratique ? » (4.E2), « qu'est-ce qu'un prior et comment le choisir ? » (4.E3).
> - **Métier :** lire la precision d'un modèle comme un posterior qui dépend de la prévalence, et se méfier d'un score mesuré sur une population qui n'est pas celle du terrain.
> - **Ce que tu sauras montrer :** `mylearn.bayes`, cinq fonctions testées contre SciPy, dont une mise à jour sur 500 hypothèses en log-probabilités qui survit à 20 000 lancers.
> - **Si tu n'as que 20 minutes ce soir :** ✏️ 4.1, 🔮 4.12, les dix premières flashcards.

## L'essentiel en 10 lignes

1. Deux lectures de la probabilité : pour un **fréquentiste**, c'est une fréquence sur des expériences répétées ; pour un **bayésien**, c'est aussi un **degré de croyance**, qui peut porter sur une grandeur inconnue (le biais d'une pièce).
2. La **règle de Bayes** retourne une probabilité conditionnelle : $P(H \mid O) = \frac{P(O \mid H) \cdot P(H)}{P(O)}$. Elle se déduit de la règle du produit en deux lignes.
3. Ses quatre termes : le **prior** (*a priori*) $P(H)$, avant l'observation ; la **vraisemblance** (*likelihood*) $P(O \mid H)$, qui dit si l'observation est probable quand $H$ est vraie ; l'**évidence** (*evidence*) $P(O)$, la probabilité totale de l'observation ; et le **posterior** (*a posteriori*) $P(H \mid O)$, après l'observation.
4. L'évidence se calcule avec la formule des probabilités totales : $P(O) = \sum_i P(O \mid H_i) \cdot P(H_i)$. Elle ne fait que **renormaliser** : le posterior est proportionnel à vraisemblance × prior.
5. Une seule observation peut déjà déplacer la croyance, d'autant plus que la vraisemblance diffère d'une hypothèse à l'autre.
6. Un test médical, une sonde ou un classifieur se lisent avec Bayes : la precision est un posterior, et elle dépend du prior, la **prévalence** (ch. 3).
7. **Boucle posterior → prior** : le posterior d'une observation sert de prior pour la suivante. Si les observations sont indépendantes sachant l'hypothèse, l'ordre n'y change rien.
8. On peut suivre 2, 5 ou 500 hypothèses à la fois. Avec beaucoup de données, le posterior se concentre sur la vérité si elle fait partie des hypothèses (sinon, sur la moins mauvaise), même avec un prior trompeur. Exception : une hypothèse de prior **nul** reste nulle pour toujours, même si c'est la bonne.
9. Multiplier des milliers de probabilités donne 0 en machine (**underflow**, *dépassement par le bas*). On additionne donc des **logarithmes**, et l'on renormalise avec l'astuce **log-sum-exp**.
10. Avec un prior uniforme, le posterior du biais d'une pièce est une **loi Beta** ; on le résume par son mode (le **MAP**, *maximum a posteriori*) et par un **intervalle de crédibilité** (*credible interval*), qui contient le paramètre avec une probabilité donnée.

![La carte du chapitre : le prior, multiplié par la vraisemblance de l'observation, divisé par l'évidence, donne le posterior, qui redevient le prior de l'observation suivante](figures/boucle.png)

*À regarder : tout le chapitre tient dans cette boucle. Un tour = une observation ; le §4.4 fait un tour à la main, le §4.6 enchaîne les tours, le §4.7 élargit la case « prior » à 500 hypothèses.*

## 4.1 · Pourquoi ce chapitre ?

Beaucoup d'articles et de pages de documentation de ML parlent de « prior », de « posterior » ou d'approche « bayésienne ». Ce chapitre te donne de quoi les lire. Il met aussi en avant un atout de l'approche bayésienne : elle oblige à **écrire ce qu'on croit avant de voir les données**. Ce qu'on sait déjà sert alors, au lieu d'être caché dans des choix implicites.

Le nom vient de Thomas Bayes, un pasteur et mathématicien anglais du XVIIIᵉ siècle. Retiens surtout l'idée : une **probabilité qui se met à jour** quand une observation arrive. C'est exactement ce que fait un filtre anti-spam quand un mot suspect apparaît, ou un médecin qui reçoit un résultat d'analyse.

## 4.2 · Fréquentiste et bayésien : deux façons de penser les probabilités

Deux portraits caricaturaux circulent souvent. Un géomètre **fréquentiste** mesure dix fois la hauteur d'une montagne : il postule une valeur exacte, que chaque mesure manque un peu, et c'est en combinant beaucoup de mesures qu'il pense s'en approcher. Un **bayésien** mesure un crayon à la pointe émoussée : il ne postule aucune valeur exacte et raisonne seulement sur des longueurs plus ou moins plausibles, dont la répartition évolue avec les mesures.

Ces portraits déforment un peu les deux écoles. Voici les définitions qu'on utilise d'habitude.
- **Fréquentiste** : une probabilité est la **fréquence limite** d'un événement quand on répète l'expérience un très grand nombre de fois. Un paramètre (la hauteur d'une montagne, le biais d'une pièce) est un nombre **fixe et inconnu**. On ne lui donne pas de probabilité ; on étudie plutôt le comportement de nos méthodes d'estimation sur des répétitions imaginaires.
- **Bayésien** : une probabilité mesure aussi un **degré de certitude** sur une affirmation. On peut donc donner une distribution de probabilité à un paramètre inconnu. Elle ne dit pas que le paramètre « bouge » ; elle décrit **ce que l'on sait** de lui. Un bayésien peut très bien penser que le crayon a une longueur précise ; sa distribution décrit son incertitude sur cette longueur.

> ⚠️ **Piège classique — trois raccourcis sur les deux écoles** — (1) Le nom « fréquentiste » vient de la définition de la probabilité comme **fréquence** à long terme, pas de « la valeur la plus fréquente parmi les mesures » : pour estimer une grandeur à partir de mesures bruitées, un fréquentiste prend d'ailleurs souvent leur **moyenne**, pas leur mode. (2) Un bayésien n'a pas besoin de nier l'existence d'une vraie valeur : sa distribution décrit son incertitude sur elle. (3) L'approche bayésienne ne suit pas « naturellement » une grandeur qui change avec le temps : il faut que le modèle **prévoie** ce changement. Avec la boucle du §4.6 et un biais supposé fixe, le posterior se resserre lancer après lancer et réagit de moins en moins ; après 2 000 lancers, il faut des centaines de nouveaux lancers pour le déplacer nettement.

Selon l'école choisie, on ne pose pas les mêmes questions aux données. L'intervalle de confiance fréquentiste à 95 % est construit pour contenir la vraie valeur dans 95 % des expériences répétées ; l'intervalle de crédibilité bayésien contient la valeur avec une probabilité de 95 %, sachant les données observées (Compléments (3)). Pour les problèmes simples, les deux donnent souvent des résultats très proches ; ils divergent avec peu de données ou des modèles compliqués. Le ML utilise les deux : bootstrap et tests statistiques d'un côté, priors, inférence bayésienne et optimisation bayésienne de l'autre. L'article de VanderPlas (2014), que tu lis en 📄 4.11, présente tout cela avec du code Python.

![À gauche, 25 expériences simulées de 50 lancers d'une pièce de biais 0,6 et leurs intervalles de confiance à 95 % : 23 contiennent le vrai biais, 2 le manquent ; à droite, pour la première expérience seule, 30 faces sur 50, la courbe de certitude sur le biais et son intervalle de 0,46 à 0,72](figures/frequentiste_bayesien.png)

*À regarder : à gauche, le trait vertical ne bouge pas et ce sont les intervalles qui changent d'une expérience à l'autre ; à droite, il n'y a qu'une expérience, et c'est la certitude sur le biais qui s'étale. Données simulées.*

## 4.3 · Lancer des pièces

Le fil rouge du chapitre est la pièce de monnaie : le modèle probabiliste le plus simple qui soit, avec un seul paramètre. Ce paramètre, le **biais** $\theta$, est la probabilité de tomber sur face. Une pièce **équilibrée** a un biais de 0,5 ; une pièce **truquée** (*rigged*) un biais différent : avec $\theta = 0{,}6$, on attend environ 60 % de faces. Chaque lancer suit une **loi de Bernoulli** de paramètre $\theta$ (ch. 2), et deux lancers d'une pièce de biais **connu** sont **indépendants** : $P(\text{face, face}) = \theta^2$.

**L'estimation fréquentiste du biais** est la proportion de faces observées, $\hat\theta = h / n$, recalculée après chaque lancer : c'est la « moyenne courante », que tu traceras en 4.13. Elle fluctue beaucoup au début, puis se stabilise ; son erreur typique diminue comme $1/\sqrt{n}$ (ch. 2). La suite du chapitre pose une autre question : au lieu d'une seule valeur, quelle **distribution de probabilité** donner à $\theta$ après avoir vu les lancers ?

## 4.4 · Cette pièce est-elle équilibrée ? ⏩

Une archéologue a trouvé, dans une épave, un jeu fait de deux pièces identiques d'aspect : l'une est équilibrée, l'autre truquée. On prend une pièce au hasard, on la lance une fois, et l'on se demande laquelle on tient. Raisonnons avec le mur peint du ch. 3, pour **une pièce équilibrée et une pièce de biais 0,9**, chacune choisie avec la probabilité 0,5.

> ✋ **Arrête-toi — une seule face** — Avant tout lancer, chaque pièce a 50 % de chances d'être celle qu'on tient. Le lancer donne face. La pièce truquée (biais 0,9) passe-t-elle à environ 55 %, 65 % ou 90 % ?
> Écris ta réponse avant de lire la suite.
>
> <details><summary>Réponse</summary>
>
> Environ 65 % (0,643 exactement). Face est 1,8 fois plus probable avec la pièce truquée (0,9 contre 0,5) : parmi les mondes où l'on voit face, la part « truquée » pèse $0{,}5 \times 0{,}9 = 0{,}45$ et la part « équilibrée » $0{,}5 \times 0{,}5 = 0{,}25$, d'où $\frac{0{,}45}{0{,}45 + 0{,}25} \approx 0{,}64$ (le mur qui suit dessine ces deux aires). Une seule face ne fait pas 90 % : la pièce équilibrée donne face une fois sur deux, elle aussi.
>
> </details>

![Le mur peint, animé : le mur est partagé en deux selon le prior, chaque moitié est découpée en face et pile selon le biais de la pièce ; le lancer donne face, les zones pile sont grisées, les zones restantes s'étirent pour remplir le mur ; au deuxième puis au troisième lancer, la zone de la pièce truquée envahit le mur](figures/anim_mur_bayes.gif)

*Regarde les deux gestes qui se répètent : on **exclut** les zones incompatibles avec l'observation, puis on **renormalise** (les zones restantes s'étirent jusqu'à remplir le mur) ; le mur obtenu est le prior du lancer suivant. — [version fixe](figures/anim_mur_bayes.png) · [pas à pas](figures/anim_mur_bayes_pas.png) · à ton rythme dans le notebook (cellule 🎞️)*

- Avant tout lancer, le mur est coupé en deux zones égales, « équilibrée » et « truquée ».
- On découpe chaque zone selon ce que la pièce donnerait : la zone équilibrée moitié face, moitié pile ; la zone truquée à 90 % face. L'aire de la zone (équilibrée, face) vaut $0{,}5 \times 0{,}5 = 0{,}25$ ; celle de la zone (truquée, face) $0{,}5 \times 0{,}9 = 0{,}45$.
- On lance : **face**. La fléchette est donc tombée dans l'une des deux zones « face » ; les zones « pile » sont exclues. La probabilité d'avoir la pièce équilibrée est la part de sa zone parmi les zones encore possibles :

$$P(\text{équilibrée} \mid \text{face}) = \frac{0{,}25}{0{,}25 + 0{,}45} = \frac{0{,}25}{0{,}70} \approx 0{,}357.$$

Une seule face fait passer la pièce truquée de 50 % à environ 64 %. Si le lancer avait donné **pile**, le calcul serait $\frac{0{,}5 \times 0{,}5}{0{,}5 \times 0{,}5 + 0{,}5 \times 0{,}1} = \frac{0{,}25}{0{,}30} \approx 0{,}833$ en faveur de la pièce équilibrée. Pile est un indice beaucoup plus fort que face, parce que la pièce truquée donne très rarement pile. Les deux mises à jour ne sont pas symétriques.

### 4.4.1 · La règle de Bayes ⏩

Le dénominateur du calcul, $0{,}25 + 0{,}45 = 0{,}70$, est la probabilité totale d'obtenir face, quelle que soit la pièce : l'aire des deux zones « face » réunies. Chaque terme est une probabilité jointe, qu'on écrit avec la règle du produit (ch. 3) : $P(\text{face}, \text{équilibrée}) = P(\text{face} \mid \text{équilibrée}) \cdot P(\text{équilibrée})$. En notant $H$ l'hypothèse et $O$ l'observation, on obtient la **règle de Bayes** (*Bayes' rule*, ou théorème de Bayes) :

$$P(H \mid O) = \frac{P(O \mid H) \cdot P(H)}{P(O)}, \qquad P(O) = \sum_{i=1}^{K} P(O \mid H_i) \cdot P(H_i).$$

La seconde formule est la formule des probabilités totales du ch. 3 : on additionne une probabilité jointe par hypothèse. Un réflexe à prendre : avant tout calcul, écris ce que tu cherches sous la forme $P(\text{ce que je veux savoir} \mid \text{ce que j'ai observé})$. C'est exactement ce que calcule la règle de Bayes.

### 4.4.2 · Retrouver la règle et nommer ses termes ⏩

La formule se démontre en une ligne à partir de la règle du produit, écrite dans les deux ordres (ch. 3, ∂ 3.4) :

$$P(O \mid H) \cdot P(H) = P(H, O) = P(H \mid O) \cdot P(O) \quad\Longrightarrow\quad P(H \mid O) = \frac{P(O \mid H) \cdot P(H)}{P(O)} \qquad (P(O) > 0).$$

Chaque terme a un nom, à connaître pour lire la documentation :

| Terme | Nom | Ce qu'il dit | Dans l'exemple |
|---|---|---|---|
| $P(H)$ | **prior** (*a priori*) | ce qu'on croit **avant** l'observation | 0,5 pour chaque pièce |
| $P(O \mid H)$ | **vraisemblance** (*likelihood*) | l'observation est-elle probable **si** $H$ est vraie ? | 0,5 (équilibrée) ; 0,9 (truquée) |
| $P(O)$ | **évidence** (*evidence*) | la probabilité de l'observation, toutes hypothèses confondues | 0,70 |
| $P(H \mid O)$ | **posterior** (*a posteriori*) | ce qu'on croit **après** l'observation | 0,357 et 0,643 |

Trois remarques. D'abord, le mot « évidence » est un faux ami : ce n'est ni une chose évidente ni une preuve, c'est un **nombre**, la probabilité de l'observation. On l'appelle aussi **vraisemblance marginale** (*marginal likelihood*) : c'est le nom employé, par exemple, dans la documentation de scikit-learn. Ensuite, les **vraisemblances n'ont pas à sommer à 1** : ce sont des probabilités de la même observation sous des hypothèses différentes (0,5 et 0,9 font 1,4). Ce sont les priors, et les posteriors, qui somment à 1. Enfin, comme $P(O)$ ne dépend pas de l'hypothèse, on écrit souvent

$$P(H_i \mid O) \propto P(O \mid H_i) \cdot P(H_i).$$

Le symbole $\propto$ se lit « proportionnel à » : il reste à diviser par la somme des produits pour que les posteriors somment à 1. C'est ce que font les fonctions de `mylearn.bayes`.

**D'où vient le prior ?** Dans l'idéal, de données antérieures (une étude, un historique) ou d'une contrainte connue (un biais est forcément entre 0 et 1). Sinon, du jugement d'un expert, qu'il faut alors justifier. Sans aucune information, on prend souvent un prior uniforme. On oppose parfois le bayésianisme **subjectif**, où le prior traduit le jugement de l'analyste, et le bayésianisme **automatique**, où une règle fixée d'avance le fournit ; dans la littérature, on parle plus souvent de bayésianisme « objectif » (*objective Bayes*) pour des priors fixés par une règle. Dans les deux cas, le prior est **écrit noir sur blanc** : on peut le discuter, le contester, et mesurer son influence en le faisant varier.

> ✋ **Arrête-toi — une pile, en cotes** — Toujours la pièce équilibrée contre la pièce de biais 0,9, à 1 contre 1 avant le lancer. Le lancer donne **pile**. Par combien la cote « truquée contre équilibrée » est-elle multipliée ?
> Écris ta réponse avant de lire la suite.
>
> <details><summary>Réponse</summary>
>
> Par $\frac{0{,}1}{0{,}5} = 0{,}2$ : elle passe de 1 contre 1 à 0,2 contre 1, soit 1 contre 5, et $P(\text{truquée} \mid \text{pile}) = \frac{0{,}2}{1{,}2} \approx 0{,}167$, le complément du 0,833 du §4.4. Une face multiplie la cote par 1,8 ; une pile la divise par 5 : la pile est l'indice le plus fort.
>
> </details>

> 🧮 **Rappel maths — cotes et rapport de vraisemblance** — La **cote** (*odds*) d'une hypothèse est le rapport $\frac{P(H)}{P(\text{non } H)}$ : une probabilité de 0,8 donne une cote de 4 (« 4 contre 1 »), et l'on revient à la probabilité par $P = \frac{\text{cote}}{1 + \text{cote}}$. Avec deux hypothèses $H_1$ et $H_2$ (non $H_1$, c'est $H_2$), on peut montrer (∂ 4.3) que l'évidence disparaît du rapport des posteriors :
> $$\underbrace{\frac{P(H_1 \mid O)}{P(H_2 \mid O)}}_ {\text{cote a posteriori}} = \underbrace{\frac{P(O \mid H_1)}{P(O \mid H_2)}}_ {\text{rapport de vraisemblance}} \times \underbrace{\frac{P(H_1)}{P(H_2)}}_ {\text{cote a priori}}.$$
> Avec la pièce de biais 0,9, une face multiplie la cote « truquée contre équilibrée » par $\frac{0{,}9}{0{,}5} = 1{,}8$ : de 1 contre 1, elle passe à 1,8 contre 1, soit une probabilité de $\frac{1{,}8}{2{,}8} \approx 0{,}643$. Cette forme sert à enchaîner les observations de tête (4.3, 4.8) ; les **log-cotes** (*log-odds*), elles, s'additionnent : chaque observation ajoute le logarithme de son rapport de vraisemblance.

## 4.5 · Le dépistage : Bayes et la matrice de confusion ⏩

La règle de Bayes relit la matrice de confusion du ch. 3. Un test de dépistage a été mis au point sur des personnes dont on connaissait l'état : son fabricant sait donc ce que le test répond **sachant** l'état de la personne. Le patient, lui, veut l'inverse : son état **sachant** la réponse du test.

> ✋ **Arrête-toi — positif, donc malade ?** — Le test du ch. 3 (§3.8) revient, cette fois pour le lire avec Bayes. Dans une population, 2 % des gens sont malades. Un test détecte 90 % des malades et déclare positifs, à tort, 5 % des gens sains. Tu es positif : ta probabilité d'être malade est-elle plutôt 90 %, 50 % ou 25 % ? Compte sur 10 000 personnes.
> Écris ta réponse avant de lire la suite.
>
> <details><summary>Réponse</summary>
>
> Environ 27 %. Sur 10 000 personnes : 200 malades, dont 180 positifs ; 9 800 saines, dont 490 positives à tort. Parmi les 670 positifs, 180 sont malades : $\frac{180}{670} \approx 0{,}27$. Les faux positifs des 9 800 sains pèsent plus lourd que les vrais positifs des 200 malades.
>
> </details>

![Un arbre d'effectifs : 10 000 personnes se séparent en 200 malades et 9 800 saines ; les malades en 180 positifs et 20 négatifs, les saines en 490 positives et 9 310 négatives ; un cadre entoure les 670 positifs, dont 180 malades seulement](figures/depistage_10000.png)

*À regarder : le cadre des positifs mélange deux origines ; la règle de Bayes ne fait que compter la part des malades dedans, et cette part dépend du nombre de malades au départ.*

Le tableau suivant met les noms du ch. 3 sur les deux colonnes :

| Ce que fournit le fabricant du test | Nom au ch. 3 | Ce que veut le patient | Nom au ch. 3 |
|---|---|---|---|
| $P(\text{positif} \mid \text{malade})$ | recall (sensibilité) | $P(\text{malade} \mid \text{positif})$ | precision |
| $P(\text{négatif} \mid \text{sain})$ | spécificité | $P(\text{sain} \mid \text{négatif})$ | NPV |
| $P(\text{négatif} \mid \text{malade})$ | FNR | $P(\text{malade} \mid \text{négatif})$ | FOR |

La règle de Bayes passe de la colonne de gauche à celle de droite, à condition de connaître le **prior** $P(\text{malade})$, la part de malades dans la population : la **prévalence** du ch. 3. Sur la figure, le calcul s'écrit $P(\text{malade} \mid \text{positif}) = \frac{0{,}90 \times 0{,}02}{0{,}90 \times 0{,}02 + 0{,}05 \times 0{,}98} = \frac{0{,}018}{0{,}067} \approx 0{,}27$ : le numérateur est la zone (malade, positif) du mur, le dénominateur l'aire des deux zones « positif ». Et $P(\text{malade} \mid \text{négatif}) = \frac{20}{20 + 9\ 310} \approx 0{,}002$ : un négatif rassure bien plus qu'un positif n'inquiète, parce que le test manque peu de malades et que les malades sont rares.

Retiens le lien : **la precision d'un test est un posterior**, dont le prior est la prévalence. C'est pourquoi elle change d'une population à l'autre (ch. 3, §3.8). Avec le même test dans une population où 20 % des gens sont malades, les 10 000 personnes donneraient 1 800 vrais positifs pour 400 faux : la precision monterait à 82 %, sans qu'aucune caractéristique du test ait changé. Les exercices 4.4 et 4.8 refont ce raisonnement avec une sonde qui cherche la vie sur des planètes (même tableau, autres mots), et 4.8 envoie plusieurs sondes de suite.

## 4.6 · Répéter la règle de Bayes ⏩

En pratique, les observations arrivent les unes après les autres : lancers, sondes, analyses. Pour les enchaîner, on remarque que le posterior est la meilleure description de ce qu'on sait **une fois l'observation faite**. On l'utilise donc comme **prior** de l'observation suivante : c'est la boucle de la carte du chapitre. On parle de mise à jour séquentielle, ou bayésienne.

### 4.6.1 · La boucle posterior → prior ⏩

> ✋ **Arrête-toi — deux faces de suite** — Avec la pièce équilibrée et la pièce de biais 0,9 du §4.4 (prior 0,5 chacune), $P(\text{face}) = 0{,}7$. Tant qu'on ne sait pas quelle pièce on tient, $P(\text{face, face})$ vaut-elle $0{,}7^2 = 0{,}49$ ?
> Écris ta réponse avant de lire la suite.
>
> <details><summary>Réponse</summary>
>
> Non : $P(\text{face, face}) = 0{,}5 \times 0{,}5^2 + 0{,}5 \times 0{,}9^2 = 0{,}53$. Une première face rend la pièce truquée plus probable, donc une seconde face aussi ($P(\text{face}_ 2 \mid \text{face}_ 1) = \frac{0{,}53}{0{,}7} \approx 0{,}757$). Les lancers sont indépendants **sachant la pièce**, pas en eux-mêmes.
>
> </details>

Pourquoi a-t-on le droit de boucler ? Parce que les lancers d'une même pièce sont **indépendants sachant la pièce** : si l'on sait laquelle on tient, le premier lancer ne change rien au second. Alors la vraisemblance de deux observations est le produit des vraisemblances, $P(o_1, o_2 \mid H) = P(o_1 \mid H) \cdot P(o_2 \mid H)$. En enchaînant les mises à jour, on obtient le même posterior qu'en traitant toutes les observations d'un coup (∂ 4.7) :

$$P(H_i \mid o_1, \ldots, o_n) = \frac{P(H_i) \prod_{k=1}^{n} P(o_k \mid H_i)}{\sum_j P(H_j) \prod_{k=1}^{n} P(o_k \mid H_j)}.$$

Conséquence : **l'ordre des observations n'a pas d'importance**, seul compte leur contenu (pour une pièce : le nombre de faces et de piles).

> ⚠️ **Piège classique — « indépendants sachant la pièce » ne veut pas dire « indépendants »** — Le ✋ ci-dessus le montre : $P(\text{face, face}) = 0{,}53 \neq 0{,}7^2$. C'est précisément ce que la boucle exploite : chaque observation renseigne sur l'hypothèse, donc sur les observations suivantes. L'hypothèse d'indépendance sachant l'hypothèse se discute dans chaque problème : deux sondes envoyées sur la même planète peuvent se tromper pour la même raison (4.8), et deux mots d'un e-mail ne sont pas indépendants sachant « spam » si l'un appelle l'autre (🔁 4.R2).

### 4.6.2 · Exemple : quelle pièce avons-nous ?

Généralisons le jeu de l'épave : une pièce équilibrée et une pièce truquée dont on choisit le biais, une chance sur deux pour chacune, puis une suite de lancers. Après chaque lancer, on trace la probabilité de chaque pièce en barres empilées (tu le refais en 🎨 4.17). La figure ci-dessous prend une pièce de biais 0,65, qui est en fait celle qu'on lance. Sur ces 40 lancers (26 faces, une série ordinaire), la pièce truquée mène, sans être encore certaine.

![Probabilité de chaque pièce après chacun de 40 lancers](figures/barres_lancers.png)

Une grille de biais et de proportions de faces, sur 40 puis 1 000 lancers (tu la calcules en 🔬 4.19), montre trois choses :
- quand les deux pièces ont des biais très différents, quelques lancers suffisent ; quand ils sont proches, il en faut beaucoup plus (combien ? c'est la question du 🔮 4.12) ;
- une série inhabituelle (beaucoup de faces avec une pièce qui en donne peu) peut faire pencher la balance du mauvais côté, mais de moins en moins souvent quand les lancers s'accumulent ;
- plus les observations sont nombreuses, plus le posterior se rapproche de 0 ou de 1… y compris quand **aucune** des deux hypothèses ne décrit bien la pièce. Bayes choisit la **moins mauvaise** des hypothèses proposées ; il ne dit pas si elles sont bonnes.

## 4.7 · Plusieurs hypothèses ⏩

Passons de deux hypothèses à plusieurs. L'archéologue trouve un coffre d'autres paires de pièces, dont les pièces truquées le sont plus ou moins ; pour chaque pièce, on cherche son biais. On commence par 5 hypothèses, $\theta \in \lbrace 0 ;\ 0{,}25 ;\ 0{,}5 ;\ 0{,}75 ;\ 1\rbrace$, avec un prior uniforme (0,2 chacune). À chaque lancer, on multiplie chaque prior par sa vraisemblance ($\theta$ pour face, $1 - \theta$ pour pile), puis on renormalise. Trois faits apparaissent tout de suite :
- la première face **élimine pour toujours** l'hypothèse $\theta = 0$ (vraisemblance nulle), la première pile élimine $\theta = 1$ ;
- les vraisemblances ne somment pas à 1 (pour face : $0 + 0{,}25 + 0{,}5 + 0{,}75 + 1 = 2{,}5$), et ce n'est pas un problème ;
- si les priors forment une distribution (positifs, de somme 1), les posteriors aussi (∂ 4.7) : on parle de « pmf » (*probability mass function*, la fonction de masse), vue au ch. 2.

![Cinq hypothèses sur le biais : la probabilité de chacune au fil des lancers](figures/cinq_hypotheses.png)

Sur cette figure, la pièce a un biais de 0,7, qui ne fait pas partie des cinq hypothèses. Après trois faces, θ = 1 mène ; la première pile (4ᵉ lancer) l'élimine. Après un court duel avec θ = 0,5, θ = 0,75 prend la tête et dépasse 0,9 dès le 11ᵉ lancer. Mais quatre piles de suite (lancers 22 à 25) la font vaciller : au 27ᵉ lancer, θ = 0,5 repasse un instant devant. θ = 0,75 ne reste au-dessus de 0,9 qu'à partir du 38ᵉ lancer. Une hypothèse en tête n'est pas encore une hypothèse sûre.

Avec 500 hypothèses régulièrement espacées entre 0 et 1, on obtient presque une courbe. Le posterior se resserre autour du vrai biais et prend une forme en cloche. Ce n'est pas exactement une gaussienne, c'est une loi Beta (Compléments (2)), mais elle en devient très proche quand $n$ grandit. Sa largeur diminue comme $1/\sqrt{n}$, comme l'erreur d'une moyenne au ch. 2 : il faut quatre fois plus de lancers pour la diviser par deux. Tu le manipules dans le notebook, entre 4.21 et 4.22 : un curseur pour le nombre de lancers, un autre pour le prior.

![500 hypothèses : le posterior se resserre comme 1/√n](figures/concentration.png)

*À regarder : à droite, en échelle log, la largeur du posterior suit la droite en 1/√n : de 10 à 1 000 lancers (× 100), elle n'est divisée que par 10.*

Essayons enfin un **prior trompeur**, une bosse centrée sur 0,8 alors que la pièce a un biais de 0,3. Les données finissent par l'emporter ; à quelle vitesse ? Tu le prédiras, puis le mesureras, en 🔮 4.21. Une règle à retenir : **ne donne jamais un prior exactement nul à une hypothèse que tu n'es pas certain d'exclure**. Aucune quantité de données ne la ressuscitera (∂ 4.7) ; un prior très petit, lui, peut être rattrapé.

## Compléments (1) : log-probabilités et underflow

> ✋ **Arrête-toi — deux mille lancers** — Tu multiplies les 2 000 vraisemblances d'une pièce équilibrée, toutes égales à 0,5, en `float64`. Qu'obtiens-tu ? Et si tu additionnes leurs 2 000 logarithmes népériens ?
> Écris ta réponse avant de lire la suite.
>
> <details><summary>Réponse</summary>
>
> `0.0` exactement : $0{,}5^{2000} \approx 10^{-602}$ est bien en dessous du plus petit `float64` ($\approx 5 \times 10^{-324}$), et la machine arrondit à 0 sans prévenir. En logarithmes : $2\ 000 \times \ln 0{,}5 \approx -1\ 386$, un nombre parfaitement ordinaire.
>
> </details>

![Deux échelles : en probabilités, le produit de n vraisemblances 0,5 glisse de 10 puissance moins 30 (100 lancers) à 10 puissance moins 301 (1 000 lancers) puis tombe à 0 (1 100 lancers) ; en log-probabilités, les mêmes produits valent moins 69, moins 693 et moins 762, sans aucun problème](figures/underflow_log.png)

*À regarder : la ligne du haut a une fin (le 0 rouge), la ligne du bas n'en a pas ; c'est pour cela que tous les calculs de vraisemblance du ML se font en logarithmes.*

La boucle multiplie des probabilités inférieures à 1. Si l'on attend la fin pour normaliser, le produit devient vite minuscule : $0{,}5^{100} \approx 8 \times 10^{-31}$, et après quelques milliers de lancers au plus, l'ordinateur ne le distingue plus de 0. Tu l'as vu en 0B : $0{,}01^{200}$ vaut déjà 0 en `float64`. Toutes les hypothèses valent alors 0, et la normalisation calcule $\frac{0}{0}$ : `nan`.

> 🧮 **Rappel outil — l'underflow des nombres à virgule flottante** — Un `float64` (le type par défaut de NumPy) ne peut pas représenter des nombres positifs arbitrairement petits. Le plus petit nombre « normal » vaut environ $2{,}2 \times 10^{-308}$ (`np.finfo(float).tiny`). En dessous, on perd peu à peu des chiffres (nombres « dénormalisés »), jusqu'à environ $5 \times 10^{-324}$ ; plus bas encore, le résultat est arrondi à **0**. C'est l'**underflow** (*dépassement par le bas*). Il ne provoque aucune erreur ni aucun avertissement lors d'une multiplication : le résultat devient 0, simplement. L'erreur n'apparaît que plus tard, à la division $\frac{0}{0}$.

Deux remèdes :
1. **normaliser à chaque pas**, comme le fait la boucle posterior → prior (`update_discrete`) : les valeurs restent des probabilités de somme 1 ;
2. **passer aux logarithmes**, ce qui transforme le produit en somme (0B) : $\log P(\theta \mid \text{données}) = \log P(\theta) + h \log\theta + t \log(1 - \theta) + \text{constante}$. Une somme de milliers de termes négatifs ne pose aucun problème (−2 000 se représente très bien). Il reste à revenir aux probabilités sans retomber dans l'underflow.

> 🧮 **Rappel maths — l'astuce log-sum-exp** — Pour normaliser des log-probabilités $\ell_i$, on leur **soustrait d'abord leur maximum** $m$, puis on prend l'exponentielle : $p_i = \frac{e^{\ell_i - m}}{\sum_j e^{\ell_j - m}}$. Soustraire $m$ à tous les $\ell_i$ revient à multiplier toutes les probabilités par la même constante $e^{-m}$, qui disparaît à la normalisation ; mais maintenant la plus grande exponentielle vaut $e^0 = 1$ et rien ne s'annule. Exemple : avec $\ell = (-750, -752)$, $e^{-750}$ vaut 0 en `float64`, et le calcul direct donne $\frac{0}{0}$. Après soustraction du maximum, $(0, -2)$ donne $\frac{(1 ;\ 0{,}135)}{1{,}135} \approx (0{,}881 ;\ 0{,}119)$. Le logarithme de la somme se calcule de la même façon, $\log \sum_j e^{\ell_j} = m + \log \sum_j e^{\ell_j - m}$ : c'est `scipy.special.logsumexp`.

Une précaution pour les grilles qui contiennent 0 ou 1 : avec $\theta = 0$, $\log\theta = -\infty$, et $h \log\theta$ donne `nan` quand $h = 0$ (car $0 \times (-\infty)$ n'est pas défini), alors que $\theta^0 = 1$. Ne calcule donc $h \log\theta$ que si $h > 0$, et de même $t \log(1 - \theta)$ que si $t > 0$ (à cause de $\theta = 1$).

Beaucoup de modèles de ML font ce calcul : les modèles de langage, par exemple, additionnent les log-probabilités des mots (ou des morceaux de mots) qu'ils prédisent, au lieu de multiplier des probabilités (ch. 6, perplexité). Tu programmes cette méthode en 4.24 (`coin_bias_posterior`), après avoir vu le bug en 🐛 4.18.

## Compléments (2) : la limite continue, la loi Beta

Multiplions les hypothèses jusqu'à obtenir une courbe continue. Avec un prior **uniforme** sur $[0, 1]$, après $h$ faces et $t$ piles, le posterior est proportionnel à $\theta^h (1 - \theta)^t$ : c'est la densité d'une **loi Beta** de paramètres $a = h + 1$ et $b = t + 1$.

![Lois Beta et intervalle de crédibilité sur une grille](figures/beta_credible.png)

*À regarder : à gauche, chaque face ou pile déforme la loi Beta (une seule face suffit à la pencher) ; à droite, les barres grises des deux queues pèsent 2,5 % chacune, et l'intervalle bleu entre elles contient le MAP 0,6.*

> 🧮 **Rappel maths — la loi Beta** — Une variable continue sur $[0, 1]$ suit la loi $\mathrm{Beta}(a, b)$ (avec $a > 0$ et $b > 0$) si sa densité (ch. 2) vaut
> $$f(\theta) = \frac{\theta^{a-1}(1 - \theta)^{b-1}}{B(a, b)},$$
> où $B(a, b)$ est la constante qui rend égale à 1 l'aire sous la courbe ; pour des entiers, $B(a, b) = \frac{(a-1)! \cdot (b-1)!}{(a+b-1)!}$. Tu n'as pas à calculer d'intégrale : `scipy.stats.beta(a, b)` fournit `pdf`, `cdf`, `ppf`, `mean`, `std` et `interval`. Pour $\mathrm{Beta}(h + 1, t + 1)$, la **moyenne** vaut $\frac{h + 1}{n + 2}$ et le **mode** (le maximum de la densité) $\frac{h}{n}$, dès qu'il y a au moins un lancer. $\mathrm{Beta}(1, 1)$ est la loi uniforme.

> ✋ **Arrête-toi — le prochain lancer** — Prior uniforme sur le biais ; un seul lancer, qui a donné face. Pour un bayésien, quelle est la probabilité que le **prochain** lancer donne face : 1, $\frac{2}{3}$ ou $\frac{1}{2}$ ?
> Écris ta réponse avant de lire la suite.
>
> <details><summary>Réponse</summary>
>
> $\frac{2}{3}$ : c'est la moyenne du posterior $\mathrm{Beta}(2, 1)$, $\frac{h + 1}{n + 2} = \frac{2}{3}$. La proportion observée dit 1, mais le prior uniforme compte comme une face et une pile « fictives » : une seule face ne suffit pas à croire que la pièce ne donne jamais pile.
>
> </details>

*Mini-exemple.* Six faces et quatre piles : le posterior est $\mathrm{Beta}(7, 5)$, de moyenne $\frac{7}{12} \approx 0{,}583$ et de mode 0,6. La moyenne est un peu tirée vers 0,5 par le prior uniforme. Laplace a donné cette formule de la moyenne, $\frac{h + 1}{n + 2}$, au XVIIIᵉ siècle (sa « règle de succession »). C'est aussi, pour un bayésien, la probabilité que le **prochain** lancer donne face : on fait la moyenne de $P(\text{face} \mid \theta) = \theta$ sur tous les biais possibles, chacun pondéré par son posterior (la formule des probabilités totales du ch. 3). Et $P(\theta > 0{,}5 \mid \text{données}) =$ `stats.beta(7, 5).sf(0.5)` $\approx 0{,}726$ : une probabilité sur le **paramètre** lui-même, ce qu'un fréquentiste ne calcule pas.

Mieux encore : si le prior est déjà une loi Beta, $\mathrm{Beta}(a, b)$, le posterior après $h$ faces et $t$ piles est $\mathrm{Beta}(a + h, b + t)$. Le prior et le posterior appartiennent à la même famille : on dit que la loi Beta est un prior **conjugué** (*conjugate prior*) de la loi de Bernoulli. On met alors à jour deux nombres au lieu d'une grille.

> 🕰️ **Mise à jour (2026) — au-delà de la grille** — **En 2018 :** les calculs bayésiens d'introduction se faisaient sur une liste finie d'hypothèses (une « grille »), mise à jour lancer après lancer. · **Aujourd'hui :** la grille reste parfaite pour comprendre, et pour un ou deux paramètres ; mais 100 valeurs par paramètre font $100^{10}$ points pour 10 paramètres. On utilise un **prior conjugué** quand il en existe un (Beta pour une proportion), sinon la **programmation probabiliste** : on décrit le modèle, et la bibliothèque tire des milliers de valeurs de θ dont la répartition imite le posterior (méthodes MCMC). · **Faut-il quand même l'apprendre ?** Oui : la grille montre ce que calculent ces outils.
> <details><summary>Les outils, et les sources</summary>
>
> La programmation probabiliste (*probabilistic programming*) : PyMC et Stan utilisent par défaut l'algorithme NUTS ; ils proposent aussi des approximations plus rapides mais moins exactes, comme l'inférence variationnelle, qui remplace le posterior par une loi plus simple, ajustée par optimisation. *Sources :* [documentation de PyMC, « Introductory Overview of PyMC »](https://www.pymc.io/projects/docs/en/stable/learn/core_notebooks/pymc_overview.html) ; [manuel de référence de Stan](https://mc-stan.org/docs/reference-manual/).
>
> </details>

## Compléments (3) : MAP et intervalle de crédibilité

Un posterior est une distribution entière. Pour le résumer, on donne en général un nombre et une marge :
- l'**estimateur MAP** (*maximum a posteriori*) est l'hypothèse de plus grand posterior : $\hat\theta_{\text{MAP}} = \arg\max_\theta P(\theta \mid \text{données})$. ($\arg\max_\theta$ désigne la valeur de $\theta$ qui rend la quantité maximale, pas ce maximum.) Avec un prior uniforme, c'est aussi la proportion observée $h/n$ : le **maximum de vraisemblance** (*maximum likelihood*) du fréquentiste, c'est-à-dire la valeur de $\theta$ qui rend les données observées les plus probables. Avec un prior non uniforme, le MAP est tiré vers les valeurs que le prior favorise ;
- l'**intervalle de crédibilité** (*credible interval*) à 95 % contient le paramètre avec une probabilité de 0,95, **sachant les données**. Le plus simple laisse 2,5 % de la probabilité de chaque côté (on dit « à queues égales »). Sur une grille, on cumule les posteriors de gauche à droite ; la borne basse est la première valeur où le cumul atteint 0,025, la borne haute la première où il atteint 0,975. C'est `credible_interval` (4.25).

*Mini-exemple* (six faces, quatre piles) : l'intervalle à 95 % de $\mathrm{Beta}(7, 5)$ va d'environ 0,31 à 0,83. Avec dix lancers seulement, il est très large ; avec mille, il serait presque dix fois plus étroit.

**Crédibilité ou confiance ?** L'intervalle de confiance du ch. 2 (bootstrap) répond à une autre question. Sa promesse porte sur la **méthode** : si l'on répétait l'expérience, l'intervalle calculé contiendrait la vraie valeur dans environ 95 % des cas. L'intervalle de crédibilité porte sur le **paramètre**, sachant les données qu'on a. Avec beaucoup de données et un prior peu informatif, les deux se ressemblent souvent. Avec très peu de données, ils peuvent diverger nettement. Exemple : dix piles sur dix lancers. Que peut répondre un bootstrap qui ne rééchantillonne que ces dix piles ? Et un posterior parti d'un prior uniforme ? Tu compares les deux en 4.25.

## Bayes dans le ML d'aujourd'hui

> 🕰️ **Mise à jour (2026) — la règle de Bayes en ML** — **En 2018 :** la règle de Bayes se présentait surtout comme un outil de raisonnement, utile pour lire des articles. · **Aujourd'hui :** elle est au cœur de méthodes courantes : le classifieur **Naïve Bayes** (ch. 13), qui suppose les features indépendantes sachant la classe (rapide, souvent efficace sur les textes, probabilités peu fiables) ; l'**optimisation bayésienne** des hyperparamètres (Optuna, algorithme TPE) ; les **autoencodeurs variationnels** (ch. 25) ; la **quantification d'incertitude** d'un modèle. · **Faut-il quand même l'apprendre ?** Oui : prior, vraisemblance et posterior reviennent partout, et le ch. 9 met un prior sur une droite.
> <details><summary>Sources</summary>
>
> [scikit-learn 1.6, « Naïve Bayes »](https://scikit-learn.org/1.6/modules/naive_bayes.html) ; [documentation d'Optuna, `create_study`](https://optuna.readthedocs.io/en/stable/reference/generated/optuna.create_study.html) et [`TPESampler`](https://optuna.readthedocs.io/en/stable/reference/samplers/generated/optuna.samplers.TPESampler.html) ; D. P. Kingma et M. Welling, « Auto-Encoding Variational Bayes » ([arXiv:1312.6114](https://arxiv.org/abs/1312.6114)).
>
> </details>

## Les pièges classiques ⚠️ (récapitulatif)

| Piège | Exemple | Ce qu'il faut faire |
|---|---|---|
| inverser la condition (« erreur du procureur ») | « l'ADN d'un innocent correspond une fois sur un million, donc l'accusé est coupable à 99,9999 % » | écrire la question avec « sachant » ; $P(O \mid H) \neq P(H \mid O)$ |
| oublier le prior | lire la precision mesurée à l'hôpital comme valable pour toute la population | demander « quelle est la proportion de départ ? » |
| oublier l'évidence | répondre par $P(O \mid H) \cdot P(H)$, qui ne somme pas à 1 sur les hypothèses | diviser par la somme des produits |
| exiger que les vraisemblances somment à 1 | « 0,5 et 0,9 font 1,4, il y a une erreur » | ce sont les priors et les posteriors qui somment à 1 |
| donner un prior nul | exclure d'avance une hypothèse « improbable » | un prior petit, jamais 0, sauf impossibilité certaine |
| croire que deux observations sont indépendantes parce qu'elles le sont sachant l'hypothèse | $P(\text{face, face}) = P(\text{face})^2$ pour une pièce inconnue | indépendantes **sachant** la pièce seulement |
| multiplier des milliers de vraisemblances | un posterior qui vaut `nan` après 2 000 lancers | normaliser à chaque pas, ou additionner des logs |
| calculer $0 \times \log 0$ | `h * np.log(theta)` vaut `nan` pour $h = 0$ et $\theta = 0$ (de même `t * np.log(1 - theta)` pour $t = 0$ et $\theta = 1$) | n'ajouter chaque terme que si son nombre de lancers est positif |
| lire un intervalle de confiance comme un intervalle de crédibilité | « il y a 95 % de chances que la vraie valeur soit dans cet intervalle de confiance » | confiance : promesse sur la méthode ; crédibilité : probabilité sur le paramètre |

## Liens avec les autres chapitres 🔗

- **0B** : notation $\prod$ et $\Sigma$, logarithme et $\log(ab) = \log a + \log b$, probabilités d'événements.
- **Ch. 2** : loi de Bernoulli et lancers simulés, espérance, densité d'une loi continue, vitesse en $1/\sqrt{n}$, intervalle de confiance bootstrap (`bootstrap_ci`, comparé à l'intervalle de crédibilité en 4.25).
- **Ch. 3** : règle du produit et formule des probabilités totales (la règle de Bayes en sort en deux lignes), matrice de confusion, precision, NPV et prévalence.
- **Ch. 6** : log-probabilités, cross-entropy et log loss, qui additionnent des logarithmes comme en 4.24.
- **Ch. 8** : l'incertitude d'une mesure de qualité ; les tests statistiques fréquentistes.
- **Ch. 9** : régression « à la Bayes » : un prior gaussien sur une droite, mis à jour point par point comme en 4.16.
- **Ch. 13** : le classifieur Naïve Bayes, sur les textes de Holmes et de Verne (`mylearn.naive_bayes` réutilise la règle de Bayes).
- **Ch. 25** : les autoencodeurs variationnels et l'inférence variationnelle.

## Guide de lecture et de travail

**Lecture.** Les sections marquées ⏩ sont celles du **parcours rapide** (§4.4, §4.4.1, §4.4.2, §4.5, §4.6, §4.6.1 et §4.7) ; les autres parcours lisent toute la fiche. Refais chaque mini-exemple sur papier, et réponds à chaque ✋ avant de déplier sa réponse. Les trois sections « Compléments » (log-probabilités, loi Beta, MAP et intervalle de crédibilité) sont propres à la fiche.

**Parcours rapide.** Les quiz Q1, Q3, Q5, Q6, Q8, Q9 et Q10, les trois rappels, les exercices papier 4.1 et 4.4, l'oral 4.9 et le cas 4.10, puis, dans le notebook, `evidence` et `bayes_posterior` (4.14), Bayes chez les manchots (4.15), la boucle posterior → prior (4.16), l'underflow (4.18) et la refactorisation (4.23), sans oublier les quatre questions d'entretien. **Parcours maths** : les quiz Q6 et Q7, les rappels R1 et R3, tous les exercices papier (4.1 à 4.8) et, dans le notebook, 4.14, 4.16, 4.18, 4.21, 4.22, 4.24 et 4.25. **Parcours code** : tout le notebook (4.12 à 4.26). La liste exacte est dans `docs/PARCOURS.md`.

## Pour aller plus loin

- 3Blue1Brown, [« Bayes' theorem »](https://www.3blue1brown.com/lessons/bayes-theorem) (vidéo et version écrite, en anglais) : la règle de Bayes dessinée avec des aires, comme le mur peint, sur l'exemple d'un portrait qui fait penser à un bibliothécaire plutôt qu'à un agriculteur. Il montre pourquoi on oublie si souvent le prior.
- A. B. Downey, [*Think Bayes*, 2ᵉ édition](https://allendowney.github.io/ThinkBayes2/), libre en ligne : la statistique bayésienne en Python, avec des grilles comme dans ce chapitre ; le ch. 4 estime une proportion, le ch. 18 présente les priors conjugués.
- J. VanderPlas, « Frequentism and Bayesianism: A Python-driven Primer » (2014, [arXiv:1411.5018](https://arxiv.org/abs/1411.5018)) : l'article de l'exercice 4.11, avec ses exemples en Python.
- [Documentation de PyMC, « Introductory Overview of PyMC »](https://www.pymc.io/projects/docs/en/stable/learn/core_notebooks/pymc_overview.html) : à quoi ressemble un modèle bayésien en pratique, quand la grille ne suffit plus.
- scikit-learn, [guide « Naïve Bayes »](https://scikit-learn.org/1.6/modules/naive_bayes.html) : la règle de Bayes devenue classifieur, que tu programmeras au ch. 13.

<details>
<summary>📖 Si tu lis Glassner — chapitre 4 (vol. 1, p. 153-204)</summary>

**Correspondance.** Les numéros de sections de la fiche sont ceux du livre : §4.1 « Why This Chapter Is Here », §4.2 « Frequentist and Bayesian Probability » (§4.2.1 l'approche fréquentiste et la hauteur de la montagne, §4.2.2 l'approche bayésienne et la longueur du crayon, §4.2.3 la discussion), §4.3 « Coin Flipping » (trois pièces de biais 0,2, 0,5 et 0,8 et leur moyenne courante, figure 4.1, refaite en 4.13), §4.4 « Is This a Fair Coin? » (l'archéologue, l'épave et le jeu de deux pièces, le mur peint des figures 4.2 à 4.12 avec une pièce truquée de biais 2/3, d'où ses posteriors 3/7 après face et 3/5 après pile ; la fiche prend 0,9, les exercices 0,75), §4.4.1 et §4.4.2 (la règle et ses termes ; le livre écrit les règles avec les lettres $F$, $H$, $R$, puis $A$ et $B$, et son $H$ veut dire *heads*, face, pas « hypothèse » ; il oppose bayésianisme « subjectif » et « automatique »), §4.5 « Finding Life Out There » (le vaisseau et sa sonde testée sur 1 000 planètes, figures 4.17 à 4.21 : la fiche raconte la même chose avec un dépistage médical ; le livre prend pour prior la part de planètes habitées du test, 101 sur 1 000, et trouve $P(\text{vie} \mid \text{rien}) \approx 1/870$ et $P(\text{vie} \mid \text{détecté}) \approx 0{,}77$, repris au quiz Q8), §4.6 et §4.6.1 (la règle avec des mots, figure 4.22, et la boucle, figure 4.23), §4.6.2 (30 lancers en barres empilées, figures 4.24 à 4.26, refaites en 4.17 ; les grilles de 30 et 1 000 lancers, figures 4.27 et 4.28, recalculées en 4.19), §4.7 « Multiple Hypotheses » (le coffre de paires de pièces ; 5 hypothèses, figures 4.30 à 4.32, dont `cinq_hypotheses.png` reprend le réglage de la figure 4.32 en miroir, 0,7 au lieu de 0,3 ; 500 hypothèses, figure 4.33 ; le prior trompeur centré sur 0,8, figures 4.34 et 4.35, repris en 4.21). Les trois sections « Compléments » n'existent que dans la fiche.

**Le livre, corrigé.**

> ⚠️ **Le livre, corrigé — trois raccourcis** — §4.2.1 et §4.2.2 : (1) le livre fait venir le nom « fréquentiste » de « la valeur la plus fréquente parmi les mesures » ; il vient de la définition de la probabilité comme **fréquence** à long terme, et un fréquentiste estime d'ailleurs souvent une grandeur par la **moyenne** des mesures, pas leur mode. (2) Son bayésien doute qu'une vraie valeur existe ; un bayésien n'a pas besoin de la nier, sa distribution décrit son incertitude sur elle. (3) Le livre ajoute que l'approche bayésienne suivrait naturellement une grandeur qui change avec le temps ; ce n'est vrai que si le modèle prévoit ce changement (⚠️ Piège classique du §4.2).

> ⚠️ **Le livre, corrigé — une coquille** — §4.5 : une phrase parle des « 100 planètes avec de la vie ». Le reste du texte, la légende de la figure 4.17 et les calculs du livre en comptent bien 101 (100 détectées et 1 manquée) : le recall vaut $\frac{100}{101}$.

> ⚠️ **Le livre, corrigé — une incohérence** — §4.7 : le texte décrit l'hypothèse n° 1 comme une pièce de biais 0,2 (vraisemblances 0,2 et 0,8), alors que la grille annoncée, et les figures 4.30 et 4.31, utilisent 0,25. C'est 0,25 qui compte. Au même endroit, le livre renvoie au « ch. 3 » pour la fonction de masse (pmf), vue au ch. 2.

**Ce que le livre fait autrement.** Il présente les deux écoles par des portraits volontairement caricaturaux (🕰️ devenu ⚠️ au §4.2 ; l'article de VanderPlas, que le livre cite, donne les définitions usuelles) ; il fait tous ses calculs sur une grille mise à jour lancer après lancer, sans log-probabilités, sans loi Beta, sans MAP ni intervalle de crédibilité ; il présente la règle de Bayes comme un outil de lecture d'articles plus que comme un outil de calcul (🕰️ « Bayes dans le ML d'aujourd'hui »).

**Coquilles et renvois.** Voir `annexes/errata_livre.md#ch4`.

</details>
