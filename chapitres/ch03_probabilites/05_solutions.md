# 3 · Probabilités et mesure de la qualité — solutions

> Lis une solution **après** avoir vraiment essayé (règle des 15 minutes, puis les indices de `04_indices.md`). Pour chaque exercice : la réponse, la démarche (le *pourquoi*), les erreurs fréquentes et une variante pour aller plus loin. Les réponses des exercices ✏️ se vérifient aussi dans la partie 0 du notebook ; les exercices du notebook sont résolus et exécutés dans `05_solutions.ipynb`.

**Sommaire** : [🧠 Quiz](#quiz) · [🔁 Rappels](#rappels) · [✏️ ∂ Papier-crayon](#papier) · [🗣️ ⚖️ 📄 Réflexion](#reflexion) · [💼 Entretien](#entretien) · [Notebook](#notebook)

<a id="quiz"></a>

## 🧠 Quiz

### 3.Q1 — Probabilité, pourcentage, degré de confiance
1. **35 %** ; **0,07**. 2. **Faux** : une probabilité est toujours comprise entre 0 et 1 ; « très probable » veut dire proche de 1. 3. **Oui** : pour une variable continue, chaque valeur exacte a une probabilité nulle, et pourtant chaque tirage donne une valeur (ch. 2, Q2). Probabilité nulle ne veut pas dire impossible dans le cas continu. 4. Qu'environ **80 %** de ces fruits, soit à peu près 160 sur 200, soient vraiment mûrs : ta confiance est alors **calibrée**. Si 120 seulement le sont, tu es trop sûr de toi. 5. **Non** : `predict_proba` renvoie un score entre 0 et 1, qui ne se lit comme une probabilité que si le modèle est **calibré** (fiche §3.11). Beaucoup de modèles annoncent des valeurs trop proches de 0 ou de 1. 6. Parce que les documentations et les articles décrivent les méthodes et leurs hypothèses avec ce vocabulaire (données i.i.d., tirage avec remise, stratification, probabilités prédites) : les lire de travers, c'est utiliser les outils de travers (§3.1).

**À retenir** : une probabilité est entre 0 et 1, et une confiance annoncée peut se vérifier.

### 3.Q2 — Fléchettes : pourquoi chaque point du mur doit être aussi probable
1. $\frac{1}{4} =$ **0,25**. 2. C'est elle qui garantit qu'une région deux fois plus grande reçoit deux fois plus de fléchettes : la probabilité ne dépend alors que de l'**aire**, pas de la **position**. Sans elle, une petite tache au centre pourrait être touchée plus souvent qu'une grande tache dans un coin. 3. **Non** : la probabilité d'une région dépend alors aussi de sa position. Il faudrait pondérer chaque point par la densité des impacts (ch. 2), et « probabilité = rapport d'aires » ne vaut plus. 4. **Non** : toutes les aires sont multipliées par 4, et leurs rapports ne changent pas. 5. **0,7** (les régions couvrent tout le mur, donc leurs probabilités s'additionnent à 1). 6. $\frac{130}{500} =$ **0,26**. C'est une estimation : un autre lot de 500 fléchettes donnerait un autre compte, à cause du hasard des tirages (ch. 2). L'erreur typique diminue comme $\frac{1}{\sqrt{n}}$ : 4 fois plus de fléchettes la divisent par 2.

### 3.Q3 — P(A|B) ou P(B|A) ?
1. $P(\text{soif} \mid \text{boit de l'eau})$. 2. $P(\text{positif} \mid \text{malade}) = 0{,}99$, la **sensibilité** (le recall). 3. $P(\text{malade} \mid \text{positif}) = \frac{1}{3}$, la **precision** (valeur prédictive positive). 4. $P(\text{Gentoo} \mid \text{nageoire} > 210\ \text{mm})$ : presque tous les manchots dont la nageoire dépasse 210 mm sont des Gentoo (dans les données, 99 sur 100, soit 0,99), alors qu'une partie des Gentoo a des nageoires de 210 mm ou moins ($P(\text{nageoire} > 210 \mid \text{Gentoo}) = \frac{99}{123} \approx 0{,}80$). 5. **1** (toute fléchette dans B est aussi dans A) ; **0** (aucune fléchette ne peut être dans les deux). 6. **Vrai**, si $P(A) = P(B) > 0$ : $P(A \mid B) = \frac{P(A, B)}{P(B)}$ et $P(B \mid A) = \frac{P(A, B)}{P(A)}$ ont alors le même numérateur et le même dénominateur.

**Erreurs fréquentes** : lire « 99 % des malades ont un test positif » comme « 99 % des positifs sont malades ».

### 3.Q4 — Jointe = conditionnelle × simple
1. $200 \times 0{,}4 =$ **80** dans B ; le quart de ces 80, soit **20**, dans A et B. 2. $P(A, B) = P(A \mid B) \cdot P(B) = 0{,}25 \times 0{,}4 =$ **0,1** (et $\frac{20}{200} = 0{,}1$). 3. $P(A, B) = P(A \mid B) \cdot P(B) = P(B \mid A) \cdot P(A)$. 4. **Vrai** : « A et B » et « B et A » désignent la même partie commune. 5. **Vrai** : la partie commune est incluse dans A, donc son aire est plus petite. 6. $0{,}4 \times 0{,}5 =$ **0,2**.

### 3.Q5 — D'où vient le mot « marginale »
1. Une légende veut que le mot vienne des anciens recueils de tables de probabilités, dont les totaux étaient reportés dans la **marge**. 2. Dans les **marges** : les totaux des lignes et des colonnes, divisés par le total général. 3. **1** et **1** : les cases d'une table couvrent tous les cas, sans chevauchement, et une variable prend forcément l'une de ses valeurs. 4. $P(A) = \sum_b P(A, B = b)$, la somme de la ligne de $A$ dans la table des probabilités jointes. 5. **Faux** : des tables différentes peuvent avoir les mêmes marges. Les marges ne suffisent que si les deux variables sont indépendantes (chaque case vaut alors le produit de ses deux marges). 6. `df["species"].value_counts(normalize=True)`.

### 3.Q6 — Vérité terrain et prédiction
1. Le label qu'on tient pour correct pour cet échantillon. Elle est fournie par un humain qui a vérifié, ou par un test fiable mais coûteux (le test lent de la fiche, §3.7.3). 2. La limite, dans l'espace des features, entre la région où le classifieur répond « positif » et celle où il répond « négatif ». 3. Le **spam**, la classe qu'on cherche à détecter. Ce n'est **pas** un jugement de valeur : « positif » désigne la classe qu'on cherche à détecter, et c'est souvent une mauvaise nouvelle (maladie, fraude). 4. **Faux** : la precision et le recall de la nouvelle classe positive sont d'autres nombres. Pour le filtre anti-spam de la fiche : precision 0,8 et recall 0,667 pour « spam », mais 0,9 et 0,947 pour « normal » (ce sont la NPV et la spécificité du spam). L'accuracy, elle, ne change pas. 5. Sur un **jeu de test** mis de côté avant l'entraînement et jamais utilisé pour régler le modèle (ch. 1). 6. **Oui** : des labels posés à la main contiennent des erreurs (fatigue, cas ambigus), un diagnostic de référence peut se tromper, et ce qu'on appelle « spam » est en partie subjectif. Ces erreurs d'étiquetage limitent le meilleur score atteignable.

### 3.Q7 — Lire une matrice de confusion (et vérifier ses axes)
1. TN = **50**, FP = **5**, FN = **10**, TP = **35** (scikit-learn : `[[TN, FP], [FN, TP]]`). 2. Malades : FN + TP = **45** ; prédictions « malade » : FP + TP = **40**. 3. Il croit lire TP = **50** et TN = **35** : il prend les personnes saines bien classées pour des malades bien classés, et toutes ses mesures sont fausses. 4. Sur la **diagonale principale**, du coin en haut à gauche au coin en bas à droite, dès que les lignes et les colonnes rangent les mêmes classes dans le même ordre (c'est le cas de `confusion_matrix` ; avec `pd.crosstab`, une classe jamais prédite n'a pas de colonne et la diagonale se décale : lis les labels). 5. **100**, le nombre d'échantillons. 6. Parce que la disposition change d'un outil ou d'un auteur à l'autre : vérité en lignes ou en colonnes, positifs d'abord ou labels triés.

### 3.Q8 — Faux positif ou faux négatif : lequel coûte le plus ?
1. Le **faux négatif** (une fraude non détectée, c'est de l'argent perdu) : surveiller le **recall**. 2. Le **faux positif** (un vrai e-mail envoyé aux spams) : la **precision**. 3. Le **faux négatif** (une figurine interdite expédiée, c'est un procès) : le **recall**. 4. Le **faux positif** (une figurine sans yeux expédiée) : la **precision** de la prédiction « yeux présents ». 5. Le **faux négatif** (un malade rassuré à tort, alors qu'un faux positif sera repéré par l'examen suivant) : le **recall**. 6. Le **coût** de chaque type d'erreur dans la situation, et la politique qu'on en tire. On l'écrit **avant** de choisir une mesure et un seuil.

**À retenir** : on retient la precision quand les fausses alertes coûtent cher, et le recall quand les oublis coûtent cher.

### 3.Q9 — L'accuracy face aux classes déséquilibrées
1. Accuracy $\frac{990}{1\ 000} =$ **0,99** ; recall $\frac{0}{10} =$ **0**. 2. Le modèle ne détecte **aucune** fraude : l'accuracy mesure seulement que les fraudes sont rares. 3. L'accuracy de la **classe majoritaire**, celle d'un modèle qui répond toujours la classe la plus fréquente : ici 0,99 aussi. 4. **Non** : sur 20 exemples, l'incertitude est énorme. L'écart-type d'une proportion vaut $\sqrt{0{,}7 \times 0{,}3 / 20} \approx 0{,}1$, et un intervalle à 95 % va à peu près de 0,5 à 0,9 (un bootstrap du ch. 2 le montrerait). Sur 20 000 exemples, l'écart-type tombe à environ 0,003. 5. **Vrai** : chaque erreur compte pour 1, quelle que soit sa classe et quel que soit son coût. 6. La **balanced accuracy**, moyenne des recalls de chaque classe ; le **MCC** utilise aussi les quatre cases de façon équilibrée.

### 3.Q10 — Precision ou recall : le moteur de recherche du wiki
1. TP = **20**, FP = 25 − 20 = **5**, FN = 40 − 20 = **20**, TN = 500 − 20 − 5 − 20 = **455**. 2. Precision $\frac{20}{25} =$ **0,8** ; recall $\frac{20}{40} =$ **0,5**. 3. $\frac{20 + 455}{500} =$ **0,95** : ce chiffre est écrasé par les 455 pages non pertinentes et non renvoyées, et ne dit presque rien de la qualité de la recherche. 4. De la **recherche d'information** : on y parle des documents qu'un moteur « fait revenir » (*recalls*, *retrieves*) pour une requête, et le recall mesure la part des documents pertinents qu'il a fait revenir. 5. Precision $\frac{40}{80} =$ **0,5** ; recall $\frac{40}{40} =$ **1**. 6. L'avocat privilégie le **recall** (ne rien manquer, quitte à lire des documents inutiles). La première page d'un moteur grand public mise sur la **precision** : on veut des résultats pertinents en haut, car l'utilisateur ne lira pas tout.

### 3.Q11 — Tricher sur une seule mesure
1. En déclarant **tout** positif : le recall vaut 1, et la precision vaut $\frac{10}{20} =$ **0,5**, la prévalence. 2. En ne déclarant positif que le cas le plus évident : s'il est juste, la precision vaut 1 et le recall seulement $\frac{1}{10} =$ **0,1** (fiche §3.7.10). 3. Parce qu'une mesure seule se **maximise sans rien apprendre** : il faut regarder l'autre face (precision **et** recall), les combiner (F1) ou montrer toute la courbe. 4. **Vrai** : monter le seuil retire des prédictions positives, donc les TP ne peuvent que diminuer ou rester égaux, alors que le dénominateur TP + FN (le nombre de positifs réels) ne change pas. 5. **Faux** : elle monte en général, mais baisse si le seuil écarte un vrai positif sans écarter de faux positif. Avec les six scores de la fiche, passer du seuil 0,4 au seuil 0,7 fait passer la precision de $\frac{3}{4}$ à $\frac{2}{3}$. 6. Le **FNR** (taux de faux négatifs) ; le **FPR** (taux de faux positifs).

### 3.Q12 — F1 et test « fiable à 99 % »
1. Moyenne ordinaire **0,5** ; F1 $= \frac{2 \times 0{,}9 \times 0{,}1}{0{,}9 + 0{,}1} =$ **0,18**. 2. **Vrai** : une moyenne harmonique est toujours comprise entre le plus petit et le plus grand des deux nombres (∂ 3.8). 3. **Non** : $F_1 = \frac{2 \cdot TP}{2 \cdot TP + FP + FN}$. 4. La **sensibilité** (le recall), $P(\text{positif} \mid \text{malade})$. Pour calculer $P(\text{malade} \mid \text{positif})$, il faut en plus la **prévalence** dans la population testée et la **spécificité** (ou le taux de faux positifs). 5. Parce que les personnes saines sont **beaucoup plus nombreuses** : un petit taux de faux positifs appliqué à un très grand groupe donne plus de cas que presque tous les malades d'un petit groupe (fiche §3.8). 6. Le **confirmer** par un test plus fiable (le test lent et coûteux du livre) avant toute décision lourde.

<a id="rappels"></a>

## 🔁 Rappels

### 3.R1 — Ch. 2 : `ddof`, `np.std` et le piège qu'on oublie
1. Moyenne **4** ; écarts $-2, 0, 0, 2$, carrés $4, 0, 0, 4$, somme 8 ; variance avec $n$ : $\frac{8}{4} =$ **2**. 2. Avec $n - 1$ : $\frac{8}{3} \approx$ **2,667** ; écarts-types $\sqrt{2} \approx$ **1,41** et $\sqrt{8/3} \approx$ **1,63**. 3. `np.std([2, 4, 4, 6])` renvoie **1,414…** (NumPy divise par $n$ : `ddof=0` par défaut) ; `pd.Series([2, 4, 4, 6]).std()` renvoie **1,633…** (pandas divise par $n - 1$ : `ddof=1` par défaut). Deux outils, deux réponses pour les mêmes nombres : c'est le piège. 4. `np.std(x, ddof=1)` (et, symétriquement, `s.std(ddof=0)` en pandas). 5. **Non** : le rapport des deux variances vaut $\frac{n}{n - 1}$, soit $\frac{4}{3} \approx 1{,}33$ pour $n = 4$ mais $1{,}0001$ pour $n = 10\ 000$. Le piège mord sur les petits échantillons, exactement ceux du bootstrap du ch. 2 ou d'un jeu de test de quelques dizaines d'exemples : écris toujours `ddof=` explicitement.

### 3.R2 — 0B : ensembles, intersection, union, complémentaire
1. $|S \cap M| =$ **12** ; $|S \cup M| = 40 + 30 - 12 =$ **58**. 2. $100 - 58 =$ **42**. 3. $P(S) =$ **0,4** ; $P(S \cap M) =$ **0,12** ; $P(S \cup M) =$ **0,58**. 4. $1 - 0{,}4 =$ **0,6**. 5. **Oui** : $P(S) \times P(M) = 0{,}4 \times 0{,}3 = 0{,}12 = P(S \cap M)$. Savoir qu'un élève fait du sport ne change pas la probabilité qu'il fasse de la musique : $P(M \mid S) = \frac{12}{40} = 0{,}3 = P(M)$. 6. Les 12 élèves qui font les deux sont comptés une fois dans S et une fois dans M : on les retire une fois pour ne les compter qu'une seule fois.

### 3.R3 — 0A : pandas, `value_counts(normalize=True)` et `groupby`
1. Le nombre de manchots de chaque espèce, du plus fréquent au moins fréquent (Adelie 152, Gentoo 124, Chinstrap 68). Avec `normalize=True`, les proportions : 0,442 ; 0,360 ; 0,198, les probabilités marginales de l'espèce. 2. **1** (les valeurs manquantes sont ignorées par défaut). 3. Une Series : la masse moyenne de chaque espèce, avec les espèces en index (les NaN sont ignorés). 4. `df.groupby("species")["sex"].value_counts(normalize=True)` donne la proportion de chaque sexe dans chaque espèce ; ou `(df["sex"] == "male").groupby(df["species"]).mean()`, mais les sexes inconnus y comptent comme « pas mâle » : fais d'abord `dropna(subset=["sex"])`. 5. `df[df["island"] == "Biscoe"]`.

<a id="papier"></a>

## ✏️ ∂ Papier-crayon

### Ex 3.1 — Fléchettes et aires : probabilités simples et conditionnelles ✏️
Aires : mur $4 \times 2{,}5 = 10$ m², A $2 \times 1{,}5 = 3$ m², B $2 \times 1 = 2$ m², partie commune ($1{,}5 \le x \le 2{,}5$ et $1 \le y \le 2$) $1 \times 1 = 1$ m².
a) **0,3** · b) **0,2** · c) **0,1** · d) $\frac{1}{2} =$ **0,5** · e) $\frac{1}{3} \approx$ **0,333** · f) $P(A \text{ ou } B) = 0{,}3 + 0{,}2 - 0{,}1 = 0{,}4$, donc **0,6** · g) $400 \times 0{,}2 =$ **80** · h) $400 \times 0{,}1 =$ **40** · i) $\frac{41}{76} \approx$ **0,539** · j) **False**.
**Pourquoi** : sachant B, on ne regarde que B, qui devient le nouveau mur : la moitié de B est dans A, d'où $P(A \mid B) = 0{,}5$. Sachant A, un tiers de A seulement est dans B. Pour j, $P(A) \cdot P(B) = 0{,}06 \ne 0{,}1$ : savoir que la fléchette est dans B fait passer la probabilité d'être dans A de 0,3 à 0,5.
k) Réponse modèle : « 400 fléchettes donnent une **estimation**, qui fluctue autour de la vraie valeur 0,5. Ici, l'élève a eu 76 fléchettes dans B au lieu des 80 attendues, et 41 dans A et B au lieu de 40. Pour l'améliorer, il faut lancer plus de fléchettes : l'écart typique diminue comme $1/\sqrt{n}$ (l'exercice 3.12 le simule). »
**Erreurs fréquentes** : diviser par l'aire du mur en d (on obtient $P(A, B)$) ; échanger d et e ; en f, oublier que la partie commune est comptée deux fois dans $P(A) + P(B)$ (0,5 au lieu de 0,6).
**Variante** : quelle devrait être l'aire commune pour que A et B soient indépendants, sans changer leurs aires ? Il faudrait $P(A, B) = 0{,}06$, soit une partie commune de 0,6 m².

### Ex 3.2 — Les 20 points : matrice de confusion et quatre mesures ✏️
a) **7** · b) **4** · c) **3** · d) **6** · e) **[[6, 4], [3, 7]]** · f) $\frac{13}{20} =$ **0,65** · g) $\frac{7}{11} \approx$ **0,636** · h) $\frac{7}{10} =$ **0,70** · i) $\frac{14}{14 + 4 + 3} = \frac{14}{21} \approx$ **0,667**.
**Démarche** : on parcourt les 20 couples (vérité, prédiction) et on les classe dans un tableau 2 × 2 : (1, 1) est un TP (points 5, 9, 10, 11, 14, 17, 19) ; (0, 1) un FP (points 2, 6, 8, 12) ; (1, 0) un FN (points 4, 16, 18) ; (0, 0) un TN. Vérification : 7 + 4 + 3 + 6 = 20, et 10 positifs (TP + FN). Pour scikit-learn, la première ligne est la vérité 0 : [TN, FP], puis la vérité 1 : [FN, TP]. On vérifie le F1 par l'autre formule, avec la valeur exacte de la precision : $\frac{2 \times \frac{7}{11} \times 0{,}7}{\frac{7}{11} + 0{,}7} = \frac{2}{3} \approx 0{,}667$. Avec la precision arrondie 0,636, on tomberait sur 0,666 : n'arrondis qu'à la fin.
j) Réponse modèle : « Si les positifs sont des fraudes, les 3 faux négatifs (des fraudes non détectées) coûtent le plus cher : je surveille le recall, ici 0,7, soit 3 fraudes sur 10 qui passent. »
**Erreurs fréquentes** : échanger FP et FN (le second mot est la prédiction : un faux positif est un négatif prédit positif) ; échanger TP et TN ; écrire la matrice avec TP en haut à gauche ([[7, 3], [4, 6]]) ou transposée ; calculer le F1 comme une moyenne ordinaire (0,668) ; arrondir trop tôt (0,666).
**Variante** : et si la classe positive était 0 ? Les rôles s'échangent : TP = 6, FP = 3, FN = 4, d'où une precision de $\frac{6}{9} \approx 0{,}667$, un recall de 0,6 et $F_1 = \frac{12}{19} \approx 0{,}632$ au lieu de 0,667. L'accuracy (0,65), la balanced accuracy (0,65) et le MCC (environ 0,30) ne changent pas : dis toujours quelle classe est positive.

### Ex 3.3 — Le glacier : jointes, marginales et conditionnelles ✏️
a) $\frac{60}{150} =$ **0,4** · b) $\frac{80}{150} \approx$ **0,533** · c) $\frac{42}{150} =$ **0,28** · d) $\frac{42}{80} =$ **0,525** · e) $\frac{42}{60} =$ **0,7** · f) $\frac{52}{70} \approx$ **0,743** · g) **False** · h) $300 \times 0{,}28 =$ **84**.
**Pourquoi** : une probabilité jointe divise une case par le **total** (150). Une conditionnelle divise la case par le total de la ligne ou de la colonne de ce qu'on **sait** : « sachant un cornet » divise par les 80 cornets, « sachant la vanille » par les 60 clients vanille. Pour g, $P(V) \cdot P(C) = 0{,}4 \times 0{,}533 \approx 0{,}213 \ne 0{,}28$ : les amateurs de vanille prennent plus souvent un cornet (70 % contre 53 % pour l'ensemble des clients).
i) Réponse modèle : « $P(V \mid C) = 0{,}525$ : parmi les clients qui ont pris un cornet, 52,5 % ont choisi la vanille. $P(C \mid V) = 0{,}7$ : parmi les clients qui ont choisi la vanille, 70 % l'ont prise en cornet. Même case, 42, mais deux groupes de référence différents. »
**Erreurs fréquentes** : diviser par 150 pour une probabilité conditionnelle ; prendre la ligne au lieu de la colonne ; en h, oublier que 300 clients, c'est deux fois plus que 150.
**Variante** : quelle table de 150 clients aurait les mêmes marges (60 vanille, 80 cornets) avec un parfum indépendant du contenant ? Chaque case vaut (total de la ligne × total de la colonne) / 150 : 32 cornets vanille, 28 pots vanille, 48 cornets chocolat et 42 pots chocolat.

### Ex 3.4 — Règle du produit et formule des probabilités totales ∂
1. On multiplie par $P(B) > 0$ les deux membres de $P(A \mid B) = \frac{P(A, B)}{P(B)}$ : $P(A, B) = P(A \mid B) \cdot P(B)$. De même, $P(B \mid A) = \frac{P(B, A)}{P(A)}$ et $P(B, A) = P(A, B)$ (c'est la même partie commune), d'où $P(A, B) = P(B \mid A) \cdot P(A)$.
2. Les deux expressions de $P(A, B)$ sont égales : $P(A \mid B) \cdot P(B) = P(B \mid A) \cdot P(A)$. On divise par $P(B) > 0$ : $P(A \mid B) = \frac{P(B \mid A) \cdot P(A)}{P(B)}$. Si $P(A, B) > 0$, alors $P(A \mid B) = P(B \mid A)$ exactement quand $P(A) = P(B)$ ; si $P(A, B) = 0$, les deux valent 0.
3. B et « non B » ne se chevauchent pas et couvrent le mur : ils découpent A en deux morceaux sans partie commune, $A \cap B$ et $A \cap \text{non } B$. Les aires s'additionnent : $\text{aire}(A) = \text{aire}(A \cap B) + \text{aire}(A \cap \text{non } B)$. En divisant par l'aire du mur, $P(A) = P(A, B) + P(A, \text{non } B)$. La règle du produit, appliquée à chaque terme, donne $P(A) = P(A \mid B) \cdot P(B) + P(A \mid \text{non } B) \cdot P(\text{non } B)$, à condition que $0 < P(B) < 1$, pour que les deux probabilités conditionnelles existent.
4. Les $K$ régions $B = b_j$ découpent A en $K$ morceaux sans partie commune ; les aires s'additionnent, puis la règle du produit s'applique à chaque morceau : $P(A) = \sum_{j=1}^{K} P(A, B = b_j) = \sum_{j=1}^{K} P(A \mid B = b_j) \cdot P(B = b_j)$. La probabilité marginale de $A$ est la somme de sa ligne dans la table des probabilités jointes, c'est-à-dire sa **marge**. Vérification sur les manchots : $\frac{73}{146} \times \frac{146}{333} + \frac{34}{68} \times \frac{68}{333} + \frac{58}{119} \times \frac{119}{333} = \frac{73 + 34 + 58}{333} = \frac{165}{333} = P(\text{femelle})$.
5. $P(A \mid B) = \frac{P(A, B)}{P(B)} = \frac{P(A) \cdot P(B)}{P(B)} = P(A)$. En français : savoir que B s'est produit ne change pas la probabilité de A.
6. $P(V \mid C) \cdot P(C) = 0{,}525 \times \frac{80}{150} = 0{,}28 = P(V, C)$ et $P(C \mid V) \cdot P(V) = 0{,}7 \times 0{,}4 = 0{,}28$. Formule des probabilités totales : $P(V) = P(V \mid C) \cdot P(C) + P(V \mid \text{pot}) \cdot P(\text{pot}) = 0{,}525 \times \frac{80}{150} + \frac{18}{70} \times \frac{70}{150} = 0{,}28 + 0{,}12 = 0{,}4$.

**Pourquoi** : tout vient d'une seule image, la probabilité conditionnelle comme rapport d'aires : sachant B, on ne regarde que B, qui devient le nouveau mur. Multiplier par $P(B)$ remet B à sa place sur le vrai mur (règle du produit) ; découper A en morceaux sans partie commune permet d'additionner leurs aires (probabilités totales). Une démonstration vaut pour tous les cas ; une vérification sur des chiffres, comme en 6, contrôle le résultat sans le prouver.
**Erreurs fréquentes** : oublier la condition $P(B) > 0$ ; confondre **disjoints** et **indépendants**. Deux événements disjoints de probabilités non nulles ne sont **jamais** indépendants, puisque $P(A, B) = 0 \ne P(A) \cdot P(B)$ : savoir que l'un s'est produit garantit que l'autre ne s'est pas produit.
**Variante** : la formule de la question 2 est la **règle de Bayes**, le sujet du ch. 4. Avec la formule des probabilités totales au dénominateur, elle calcule $P(\text{malade} \mid \text{positif})$ à partir de la sensibilité, de la spécificité et de la prévalence.

### Ex 3.5 — Toutes les mesures du tableau récapitulatif ✏️
a) $\frac{50}{1\ 000} =$ **0,050** · b) $\frac{930}{1\ 000} =$ **0,930** · c) $\frac{40}{100} =$ **0,400** · d) $\frac{40}{50} =$ **0,800** · e) $\frac{890}{950} \approx$ **0,937** · f) $\frac{890}{900} \approx$ **0,989** · g) $\frac{60}{950} \approx$ **0,063** · h) $\frac{10}{50} =$ **0,200** · i) $\frac{60}{100} =$ **0,600** · j) $\frac{10}{900} \approx$ **0,011** · k) $\frac{80}{80 + 60 + 10} = \frac{80}{150} \approx$ **0,533** · l) $\frac{1}{2}\left(\frac{40}{50} + \frac{890}{950}\right) = 0{,}86842\ldots \approx$ **0,868** (avec la spécificité arrondie, $\frac{0{,}8 + 0{,}937}{2} = 0{,}8685$ donnerait 0,869 : n'arrondis qu'à la fin) · m) $\frac{40 \times 890 - 60 \times 10}{\sqrt{100 \times 50 \times 950 \times 900}} = \frac{35\ 000}{\sqrt{4\ 275\ 000\ 000}} \approx \frac{35\ 000}{65\ 383} \approx$ **0,535**.
**Pourquoi** : les **taux** divisent par les totaux des lignes, les positifs réels (50) ou les négatifs réels (950) : recall, FNR, spécificité, FPR. Les **valeurs prédictives** divisent par les totaux des colonnes, les prédictions positives (100) ou négatives (900) : precision, FDR, NPV, FOR. Lecture : l'accuracy de 0,93 paraît bonne, mais 6 alertes sur 10 sont fausses (FDR 0,6), alors que le détecteur attrape 8 fraudes sur 10.
n) Réponse modèle : « recall + FNR = 1, spécificité + FPR = 1, precision + FDR = 1, NPV + FOR = 1. Si les fraudes étaient deux fois plus fréquentes, les taux (recall, FNR, spécificité, FPR) et la balanced accuracy ne changeraient pas : ils décrivent le détecteur. La prévalence, la precision, la NPV, le FDR, le FOR, l'accuracy, le F1 et le MCC changeraient. Avec 100 fraudes sur 1 000, on aurait environ 80 TP pour 57 FP : la precision passerait d'environ 0,40 à 0,58. »
**Erreurs fréquentes** : échanger spécificité et NPV, ou FPR et FDR (regarde le dénominateur : une ligne ou une colonne ?) ; diviser par les 1 000 transactions au lieu d'une ligne ou d'une colonne (0,060 pour le FPR, 0,010 pour le FOR) ; oublier la racine carrée du MCC ; prendre pour la prévalence la part de prédictions positives (0,1) ; arrondir trop tôt (0,869 en l).
**Variante** : dans quel cas le MCC vaut-il exactement 0 ? Quand $TP \cdot TN = FP \cdot FN$ : la prédiction est alors indépendante de la vérité (par exemple un classifieur qui tire « positif » au hasard avec une probabilité fixe, en moyenne).

### Ex 3.6 — Trois espèces : moyennes macro, micro et pondérée ✏️
a) **[45, 20, 35]** (totaux des lignes) · b) $[\frac{41}{48}, \frac{13}{18}, \frac{33}{34}] \approx$ **[0,854 ; 0,722 ; 0,971]** (totaux des colonnes au dénominateur) · c) $[\frac{41}{45}, \frac{13}{20}, \frac{33}{35}] \approx$ **[0,911 ; 0,650 ; 0,943]** · d) **[0,882 ; 0,684 ; 0,957]** · e) $\frac{1}{3}\left(\frac{41}{48} + \frac{13}{18} + \frac{33}{34}\right) = 0{,}84899\ldots \approx$ **0,849** · f) $\frac{1}{3}\left(\frac{82}{93} + \frac{26}{38} + \frac{66}{69}\right) = 0{,}84082\ldots \approx$ **0,841** · g) $\frac{1}{100}\left(45 \times \frac{82}{93} + 20 \times \frac{26}{38} + 35 \times \frac{66}{69}\right) = 0{,}86840\ldots \approx$ **0,868** · h) $\frac{87}{100} =$ **0,870**. Avec les F1 arrondis de d, g donnerait 0,86865, soit 0,869 : garde les fractions jusqu'au bout.
**Pourquoi** : chaque espèce devient tour à tour la classe positive. Pour l'Adélie, TP = 41, FP = 48 − 41 = 7 (sept Chinstrap prédits Adélie : c'est la **colonne** Adélie) et FN = 45 − 41 = 4 (trois Adélie prédits Chinstrap et un prédit Gentoo : c'est la **ligne** Adélie), d'où $F_1 = \frac{82}{82 + 7 + 4} = \frac{82}{93} \approx 0{,}882$. De même, Chinstrap : $\frac{26}{26 + 5 + 7} \approx 0{,}684$ ; Gentoo : $\frac{66}{66 + 1 + 2} \approx 0{,}957$.
i) Réponse modèle : « En micro, on additionne les TP (la diagonale : 87), les FP et les FN des trois espèces. Chaque erreur est à la fois un FP pour l'espèce prédite et un FN pour la vraie espèce, donc il y a autant de FP que de FN (13), et precision, recall et F1 micro valent tous $\frac{87}{100}$, l'accuracy. Le Chinstrap est la moins bien reconnue (F1 0,684, recall 0,65 : 7 Chinstrap sur 20 sont pris pour des Adélie). La moyenne macro le montre le mieux (0,841, contre 0,868 pour la pondérée et 0,870 pour la micro), parce que chaque espèce y compte autant ; les scores par espèce le montrent encore mieux. »
**Erreurs fréquentes** : diviser par le total de la ligne pour la precision (c'est le recall) ; pondérer par les prédictions au lieu du support ; calculer le « F1 macro » comme le F1 de la precision macro et du recall macro (0,842) ; faire les moyennes avec les valeurs arrondies de d (0,869 en g).
**Variante** : que deviennent les trois moyennes du F1 si l'on ajoute 100 Gentoo parfaitement reconnus ? Le micro et le pondéré montent vers 1, le macro presque pas (seul le F1 du Gentoo change, et il était déjà élevé) : c'est pour cela que la moyenne macro révèle les petites classes ratées.

### Ex 3.7 — Le test « fiable à 99 % » dans une ville à 1 % de malades ✏️
**Partie 1.** a) **500** · b) $0{,}99 \times 500 =$ **495** · c) **5** · d) 1 % des 49 500 personnes saines, **495** · e) **49 005** · f) $\frac{495}{495 + 495} =$ **0,50** · g) $\frac{49\ 005}{49\ 010} \approx$ **0,9999** · h) $\frac{495 + 49\ 005}{50\ 000} =$ **0,99** · i) 100 malades : TP = 99 et FP = 1 % de 49 900 = 499, d'où $\frac{99}{598} \approx$ **0,166** · j) 5 000 malades : TP = 4 950 et FP = 1 % de 45 000 = 450, d'où $\frac{4\ 950}{5\ 400} \approx$ **0,917**.
**Partie 2.** Matrice de l'article : 100 malades (TP = 99, FN = 1) et 9 900 personnes saines (TN = 9 702, FP = 198). k) $\frac{9\ 702}{9\ 900} =$ **0,98** · l) $\frac{9\ 702}{9\ 703} \approx$ **0,9999**.
**Pourquoi** : un test « fiable à 99 % » ne dit rien, seul, de ce que vaut un résultat positif. Avec 1 % de malades, il y a autant de faux positifs (1 % d'un grand groupe) que de vrais positifs (99 % d'un petit groupe) : un positif sur deux est sain. La precision passe de 0,166 à 0,917 quand la prévalence passe de 0,2 % à 10 %, alors que le test est le même.
m) Réponse modèle : « La première phrase décrit la NPV, $P(\text{sain} \mid \text{négatif})$, qui vaut 0,9999 ici. Le taux de vrais négatifs (la spécificité) de 0,98 veut dire que 98 personnes saines sur 100 reçoivent un résultat négatif. La seconde phrase justifie une spécificité « presque égale à 1 » par l'unique malade déclaré négatif : c'est le raisonnement de la NPV, car ce faux négatif est au dénominateur de la NPV, TN + FN, pas de celui de la spécificité. La spécificité vaut $\frac{TN}{TN + FP} = 0{,}98$ à cause des 198 personnes saines déclarées positives : « presque 1 » se défend pour la valeur, pas pour la raison donnée. Pour l'accuracy : en i, $\frac{99 + 49\ 401}{50\ 000} = 0{,}99$ ; en j, $\frac{4\ 950 + 44\ 550}{50\ 000} = 0{,}99$, comme en h. C'est normal : la sensibilité et la spécificité valent toutes deux 0,99, donc chaque personne, malade ou saine, est bien classée avec la probabilité 0,99, quelle que soit la prévalence. L'accuracy cache complètement l'effondrement de la precision. »
**Erreurs fréquentes** : appliquer un taux à toute la ville au lieu du seul groupe concerné (b = 49 500, c = 500, d = 500, et 0,165 au lieu de 0,166 en i) ; donner la sensibilité (0,99) comme precision ; confondre spécificité et NPV, comme l'article ; en k, reprendre la spécificité de la partie 1 (0,99).
**Variante** : en dessous de quelle prévalence la precision de ce test passe-t-elle sous 0,5 ? La precision vaut $\frac{0{,}99p}{0{,}99p + 0{,}01(1 - p)}$, et elle vaut 0,5 quand $0{,}99p = 0{,}01(1 - p)$, soit $p = 1$ %. En dessous de 1 % de malades, la majorité des positifs sont sains.

### Ex 3.8 — F1, moyenne harmonique : pourquoi elle punit le maillon faible ∂
1. $\frac{1}{a} + \frac{1}{b} = \frac{a + b}{ab}$, donc $H = \frac{2}{(a + b)/(ab)} = \frac{2ab}{a + b}$. Avec $P = \frac{TP}{TP + FP}$ et $R = \frac{TP}{TP + FN}$, on note $D = (TP + FP)(TP + FN)$ : $2PR = \frac{2 \cdot TP^2}{D}$ et $P + R = \frac{TP \cdot [(TP + FN) + (TP + FP)]}{D} = \frac{TP \cdot (2 \cdot TP + FP + FN)}{D}$. Le quotient vaut $F_1 = \frac{2 \cdot TP}{2 \cdot TP + FP + FN}$.
2. $M - H = \frac{a + b}{2} - \frac{2ab}{a + b} = \frac{(a + b)^2 - 4ab}{2(a + b)} = \frac{a^2 - 2ab + b^2}{2(a + b)} = \frac{(a - b)^2}{2(a + b)}$. Un carré est positif ou nul, et $a + b > 0$, donc $M - H \ge 0$, avec égalité seulement si $a = b$.
3. Supposons $a \le b$, donc $\min(a, b) = a$. D'une part, $H - a = \frac{2ab - a^2 - ab}{a + b} = \frac{a(b - a)}{a + b} \ge 0$. D'autre part, $a + b \ge b$, donc $H = \frac{2ab}{a + b} \le \frac{2ab}{b} = 2a$. Pour un modèle au recall de 0,05, le F1 ne dépasse pas 0,1, quelle que soit sa precision.
4. $M = \frac{1 + R}{2}$ tend vers **0,5**, alors que $F_1 = \frac{2R}{1 + R}$ tend vers **0** : la moyenne ordinaire récompense un modèle qui ne trouve presque rien, pas le F1.
5. On multiplie le numérateur et le dénominateur de $F_\beta$ par $\frac{D}{TP}$. Le numérateur devient $(1 + \beta^2) \cdot TP$ ; le dénominateur, $\beta^2 (TP + FN) + (TP + FP) = (1 + \beta^2) \cdot TP + \beta^2 FN + FP$. Avec $\beta = 2$, $F_2 = \frac{5 \cdot TP}{5 \cdot TP + 4 \cdot FN + FP}$. Premier modèle : $\frac{225}{225 + 40 + 10} = \frac{225}{275} \approx 0{,}818$ ; second : $\frac{250}{250 + 20 + 25} = \frac{250}{295} \approx 0{,}847$. Le second gagne malgré 30 erreurs contre 20 : il trouve plus de positifs, et au dénominateur chaque **faux négatif** pèse $\beta^2 = 4$ fois plus qu'un faux positif (4 × 10 + 10 = 50 contre 4 × 5 + 25 = 45). Le $F_1$, qui pèse FN et FP de la même façon, préfère le premier : $\frac{90}{110} \approx 0{,}818$ contre $\frac{100}{130} \approx 0{,}769$.
6. Pour une distance $d$ dans chaque sens, la durée totale vaut $\frac{d}{60} + \frac{d}{20} = \frac{d}{15}$, et la vitesse moyenne $\frac{2d}{d/15} =$ **30 km/h**, la moyenne harmonique de 60 et 20 ($\frac{2 \times 60 \times 20}{80} = 30$). C'est une moyenne harmonique parce qu'on fait la moyenne de vitesses sur une **même distance** : ce sont les durées, les inverses des vitesses, qui s'additionnent.

**Pourquoi** : la moyenne harmonique est l'inverse de la moyenne des inverses. Un petit nombre a un grand inverse, qui pèse lourd dans cette moyenne : c'est pour cela que $H$ reste collée au plus petit des deux nombres (question 3). Le F1 en hérite : il n'est élevé que si la precision **et** le recall le sont, et une precision parfaite ne compense pas un recall presque nul (question 4).
**Erreurs fréquentes** : démontrer seulement sur un exemple numérique ; en 3, oublier de supposer $a \le b$ ; en 6, répondre 40 km/h.
**Variante** : le F1 ne compte pas les TN. Construis deux matrices de même F1, l'une avec 10 TN et l'autre avec 10 000 TN : le F1 ne les distingue pas, alors que la spécificité et l'accuracy les distinguent.

<a id="reflexion"></a>

## 🗣️ ⚖️ 📄 Réflexion

### Ex 3.9 — Precision et recall expliqués à une médecin 🗣️
« Le recall, c'est votre sensibilité : parmi les grains de beauté vraiment suspects, la part que le modèle signale. Un recall faible veut dire des faux négatifs, c'est-à-dire des lésions graves passées inaperçues. La precision, c'est votre valeur prédictive positive : parmi les photos que le modèle signale, la part vraiment suspecte. Une precision faible veut dire des faux positifs, donc des patients inquiétés et des biopsies inutiles. Comme pour vos examens, la precision dépend de la fréquence de la maladie chez les patients sur lesquels on utilise le modèle. »
**Ce qui compte** : les deux correspondances (recall = sensibilité, precision = VPP), un exemple concret de chaque erreur et de son coût, et la dépendance de la precision à la prévalence, que la médecin connaît déjà.
**Erreurs fréquentes** : inverser les correspondances (le recall n'est pas la VPP) ; garder le jargon du machine learning (TP, seuil, score) ou une formule, malgré la consigne ; oublier la prévalence, alors que c'est elle qui fait varier la VPP d'une population de patients à l'autre.
**Variante** : explique-lui, toujours sans formule, pourquoi un F1 de 0,5 ne suffit pas pour juger le modèle. (Le F1 résume la sensibilité et la VPP en restant proche de la plus faible des deux : 0,5 veut dire qu'au moins l'une des deux ne dépasse pas 0,5, mais pas laquelle. Selon le cas, ce sont des lésions manquées ou des biopsies inutiles : il faut donner les deux chiffres.)

### Ex 3.10 — Dépistage de masse : que dire à une personne testée positive ? ⚖️
1. Sur 100 000 personnes : 500 malades (TP = 475, FN = 25) et 99 500 personnes saines (FP = 3 % de 99 500 = 2 985, TN = 96 515). Precision : $\frac{475}{475 + 2\ 985} = \frac{475}{3\ 460} \approx$ **0,137**. Environ **une personne positive sur sept** est malade.
2. Exemple de SMS : « Votre autotest est positif. Ce résultat doit être confirmé : la plupart des tests positifs de ce dépistage, environ six sur sept, concernent des personnes qui ne sont pas malades. Prenez rendez-vous pour un test de confirmation gratuit au [numéro] dans les prochains jours. » Il donne le résultat, le remet à sa place avec un ordre de grandeur, et dit quoi faire.
3. Pour les **faux positifs** : de l'angoisse, des examens de confirmation inutiles (avec leurs propres risques), des coûts, du temps, parfois une étiquette de « malade », voire des conséquences pour une assurance ou un emploi si les données circulent. Pour les **faux négatifs** : une fausse réassurance (« mon test était négatif »), un diagnostic retardé, des symptômes ignorés.
4. Le seuil fixe le compromis entre sensibilité et spécificité : c'est une décision médicale et de santé publique, à prendre par les autorités sanitaires avec les médecins et des représentants des patients, pas par les seuls ingénieurs. Il faut publier la sensibilité, la spécificité, la prévalence de la population visée, la precision et la NPV attendues, le nombre de faux positifs attendus pour 100 000 tests, et la marche à suivre après un résultat positif.
5. Avec 5 % de malades : TP = 4 750, FP = 3 % de 95 000 = 2 850, precision $\frac{4\ 750}{7\ 600} =$ **0,625**. C'est plus **efficace** : il faut environ 1,6 test positif par malade trouvé, contre 7,3 dans la population générale. C'est aussi plus **juste pour les personnes** : beaucoup moins de personnes saines sont inquiétées pour rien, et les moyens de confirmation vont là où est la maladie. Attention cependant à ne pas exclure les personnes à risque que les critères repèrent mal : l'accès au dépistage doit rester équitable.
6. Ce sont des données de santé : pour le RGPD, une **catégorie particulière** de données (article 9), dont le traitement est interdit sauf exceptions, comme le consentement explicite. L'application doit recueillir ce consentement, ne collecter que le nécessaire, chiffrer et sécuriser les données, fixer une durée de conservation, n'en faire aucun autre usage (publicité, assurance) et informer clairement les personnes. En France, l'hébergement de données de santé demande en plus un hébergeur certifié (HDS).

**Pourquoi** : les fausses alertes viennent du très grand groupe des personnes saines : 3 % de 99 500, c'est 2 985 personnes, six fois plus que les 475 malades détectés. Le test n'est pas mauvais, c'est la maladie qui est rare : la prévalence fait la precision (fiche §3.8), et c'est pourquoi le message, le seuil et le ciblage du dépistage se décident avec elle.
**Erreurs fréquentes** : annoncer la sensibilité (0,95) comme la probabilité d'être malade après un test positif ; en 5, garder 99 500 personnes saines alors qu'il n'y en a plus que 95 000 (precision 0,614 au lieu de 0,625) ; un SMS qui affole (« vous êtes probablement malade ») ou qui rassure sans dire quoi faire.
**Variante** : avec la même sensibilité et 0,5 % de malades, quelle spécificité faudrait-il pour qu'un positif sur deux soit malade ? (Il faudrait autant de faux positifs que de vrais : 475 parmi les 99 500 personnes saines, soit un taux de faux positifs d'environ 0,48 % et une spécificité d'environ 0,995, contre 0,97 pour ce test.)

### Ex 3.11 — Fawcett (2006) : une introduction à l'analyse ROC 📄
1. En **théorie de la détection du signal**, pour décrire le compromis entre taux de détection et taux de fausses alarmes, puis en **décision médicale** ; le machine learning s'en est emparé ensuite.
2. $(0, 0)$ : ne jamais déclarer positif ; $(1, 1)$ : toujours déclarer positif ; $(0, 1)$ : la classification parfaite ; la **diagonale** : deviner au hasard. Un classifieur qui déclare positif au hasard avec la probabilité $p$ se place en $(p, p)$.
3. Un classifieur **conservateur**, à gauche du graphe et près de l'axe horizontal (en bas à gauche), ne déclare positif qu'avec des preuves solides : peu de faux positifs, mais un taux de vrais positifs souvent faible. Un classifieur **libéral**, en haut à droite, déclare positif sur de faibles indices : presque tous les positifs sont trouvés, mais avec beaucoup de faux positifs.
4. Le TPR et le FPR sont calculés **à l'intérieur de chaque classe réelle** : ils ne dépendent pas de la proportion des classes. La precision mélange les deux classes (TP + FP au dénominateur), donc elle change avec cette proportion. Remarque : dans la matrice de Fawcett, les **colonnes** sont les classes réelles, encore une autre disposition. Lis toujours les axes.
5. L'AUC est la **probabilité qu'un positif tiré au hasard soit classé plus haut qu'un négatif tiré au hasard**. Elle est équivalente au test des rangs de **Wilcoxon** (Mann-Whitney), et reliée au coefficient de Gini par $\text{Gini} + 1 = 2 \times \text{AUC}$.
6. On trie les échantillons par score décroissant, on les parcourt en ajoutant 1 aux TP pour chaque positif et 1 aux FP pour chaque négatif, et on émet un point (FP/N, TP/P) chaque fois que le score change. Les ex-æquo doivent être traités **ensemble** : sinon la courbe dépend de l'ordre arbitraire des échantillons de même score. Elle serait optimiste si les positifs passaient d'abord, pessimiste sinon. Traités ensemble, ils donnent un segment en diagonale, la performance moyenne.
7. Une courbe ROC **par classe**, cette classe contre toutes les autres, éventuellement pondérée par la fréquence de chaque classe ; ou l'AUC **par paires de classes** de Hand et Till, moyennée sur toutes les paires, qui ne dépend pas de la répartition des classes.

**Pourquoi** : la plupart de ces réponses viennent de deux propriétés de la courbe ROC : elle ne regarde que des taux calculés à l'intérieur de chaque classe réelle, et elle ne dépend que de l'ordre des scores. La première la rend insensible à la proportion des classes (question 4) ; la seconde explique l'interprétation de l'AUC par des paires (un positif, un négatif) et le traitement groupé des ex-æquo, que rien ne permet d'ordonner entre eux (questions 5 et 6).
**Erreurs fréquentes** : lire la matrice de l'article comme celle de scikit-learn, alors que Fawcett met les classes réelles en colonnes ; placer le classifieur conservateur en haut à gauche, vers le point $(0, 1)$, alors qu'il fait peu de faux positifs mais trouve aussi peu de positifs : il est en bas à gauche, près de l'axe horizontal ; croire que la courbe ROC change avec la proportion de positifs, comme la precision.
**Pour aller plus loin** : la section 6 de l'article (l'enveloppe convexe des points ROC, *ROC convex hull*) montre, avec des droites d'iso-performance, qu'un classifieur situé sous l'enveloppe convexe de plusieurs classifieurs n'est optimal pour aucun rapport des coûts des erreurs et des proportions de classes : seuls les points de l'enveloppe peuvent l'être.

<a id="entretien"></a>

## 💼 Entretien

### 3.E1 — 99 % d'accuracy sur la détection de fraude : bonne nouvelle ?

**Réponse modèle en 60 secondes** : « Pas forcément. La fraude est rare : si 1 % des transactions sont frauduleuses, un modèle qui répond toujours "pas de fraude" a 99 % d'accuracy et ne détecte rien. Je regarde d'abord la prévalence et le score de la classe majoritaire, puis la matrice de confusion. Le recall me dit quelle part des fraudes on attrape ; la precision, quelle part des alertes sont de vraies fraudes, ce qui fixe la charge de l'équipe qui vérifie. Comme la classe positive est rare et que la charge des alertes compte, je regarde aussi la courbe precision-recall et l'average precision, à côté de la courbe ROC. Je traduis ensuite en coûts, les fraudes manquées contre les vérifications inutiles, pour choisir le seuil sur un jeu de validation. Enfin, je vérifie qu'il n'y a pas de fuite de données et que le test respecte le temps : entraîner sur le passé, tester sur la suite. »
**Relances possibles** : « Comment choisissez-vous le seuil ? » (sur un jeu de validation, en minimisant le coût attendu, ou en imposant un recall minimal puis en maximisant la precision, comme en 3.29) · « Et à l'entraînement, avec si peu de fraudes ? » (pondérer les classes, `class_weight`, ou rééchantillonner, mais toujours évaluer sur la distribution réelle, ch. 15) · « Un seul chiffre pour le tableau de bord ? » (l'average precision, ou le coût attendu ; le MCC pour une mesure équilibrée).

### 3.E2 — Precision ou recall : anti-spam, dépistage, modération

**Réponse modèle en 60 secondes** : « Ça dépend du coût de chaque erreur. Pour un filtre anti-spam, je privilégie la precision : un faux positif, c'est un vrai e-mail, une facture ou une offre d'emploi, perdu dans les spams, alors qu'un spam qui passe est seulement agaçant. Pour un dépistage médical, je privilégie le recall : rater un malade est grave, et les faux positifs seront triés par un examen de confirmation. La modération de commentaires est plus nuancée. Si le modèle supprime automatiquement, il me faut une bonne precision pour ne pas censurer à tort. S'il envoie les cas douteux à des modérateurs humains, je peux viser un recall élevé. Dans tous les cas, je règle le compromis par le seuil de décision, et je résume avec un F-beta si je veux un seul chiffre, avec β plus grand que 1 pour favoriser le recall. »
**Relances possibles** : « Comment savoir quelle erreur coûte le plus ? » (en discuter avec le métier et chiffrer les deux coûts) · « Pourquoi pas le F1 ? » (il suppose que les deux erreurs coûtent autant ; sinon, un F-beta ou un coût explicite) · « Et les erreurs de la modération ? » (la liberté d'expression d'un côté, la protection des utilisateurs de l'autre : prévoir un recours humain).

### 3.E3 — Expliquer la courbe ROC et l'AUC

**Réponse modèle en 60 secondes** : « Un classifieur donne un score, et on fixe un seuil pour décider. La courbe ROC montre, pour tous les seuils, le taux de vrais positifs (le recall) en fonction du taux de faux positifs. Elle part de (0, 0), quand rien n'est déclaré positif, et arrive en (1, 1), quand tout l'est ; la diagonale correspond au hasard. L'AUC est l'aire sous cette courbe : c'est la probabilité qu'un positif tiré au hasard ait un score plus élevé qu'un négatif tiré au hasard. 0,5, c'est le hasard ; 1, un classement parfait. Elle ne dépend ni du seuil ni de la proportion de positifs, ce qui la rend pratique pour comparer des modèles. Mais quand les positifs sont rares, une belle AUC peut cacher une precision catastrophique : je montre alors aussi la courbe precision-recall et l'average precision. Et l'AUC ne dit rien de la calibration des probabilités. »
**Relances possibles** : « Comment choisir un seuil sur la courbe ROC ? » (selon les coûts des deux erreurs, ou l'indice de Youden, TPR − FPR ; toujours sur un jeu de validation, jamais sur le test) · « Une AUC de 0,3 ? » (des scores inversés : une erreur de labels ou de signe, et en inversant les scores on obtient 0,7) · « Et avec plusieurs classes ? » (une courbe par classe contre les autres, puis une moyenne macro : `roc_auc_score(..., multi_class="ovr")`).

### 3.E4 — F1 macro ou micro : lequel choisir ?

**Réponse modèle en 60 secondes** : « Le F1 micro additionne les TP, FP et FN de toutes les classes avant de calculer : avec un seul label par exemple, il est égal à l'accuracy, et il est dominé par les grandes classes. Le F1 macro est la moyenne simple des F1 de chaque classe : chaque classe compte autant, donc une petite classe mal reconnue le fait baisser. Le F1 pondéré pondère chaque classe par son effectif : un compromis, encore dominé par les grandes classes, qui n'est d'ailleurs pas forcément compris entre le macro et le micro. Sur des classes déséquilibrées où chaque classe compte autant pour le métier, par exemple des maladies rares, je rapporte le F1 macro. Si l'on s'intéresse surtout à la performance moyenne sur la distribution réelle, le micro ou le pondéré suffisent. Dans tous les cas, je montre le rapport par classe, avec `classification_report`. »
**Relances possibles** : « Pourquoi le micro vaut-il l'accuracy ? » (chaque erreur est un FP pour la classe prédite et un FN pour la vraie classe, donc precision et recall micro sont égales, et valent la part de bonnes réponses) · « Et en multi-étiquettes ? » (le micro n'est plus l'accuracy, et scikit-learn propose aussi `average="samples"`) · « Une autre mesure pour le déséquilibre ? » (la balanced accuracy, le MCC).

### 3.E5 — Qu'est-ce qu'un modèle bien calibré ?

**Réponse modèle en 60 secondes** : « Un modèle est bien calibré si ses probabilités sont honnêtes : parmi les cas auxquels il donne 0,8, environ 80 % sont positifs. Je le vérifie avec un diagramme de fiabilité. Je regroupe les prédictions par intervalles de probabilité et je compare, dans chacun, la probabilité moyenne annoncée à la fréquence observée ; un modèle calibré suit la diagonale. Je résume avec le score de Brier ou la log loss. Pour corriger, je recalibre sur un jeu de validation, avec la méthode de Platt (une sigmoïde), la régression isotonique quand j'ai beaucoup de données, ou le *temperature scaling* pour un réseau de neurones ; dans scikit-learn, `CalibratedClassifierCV` s'en charge. C'est indispensable dès qu'on utilise la probabilité elle-même : calcul d'un prix, d'un risque, tri de dossiers. Et ce n'est pas la même chose que bien classer : une bonne AUC ne garantit pas des probabilités justes. »
**Relances possibles** : « Les réseaux profonds sont-ils mal calibrés ? » (C. Guo et ses coauteurs ont montré en 2017 que ceux de l'époque étaient souvent trop sûrs d'eux ; une étude de 2021 trouve des architectures plus récentes parmi les mieux calibrées : on vérifie chaque modèle) · « Recalibrer change-t-il l'AUC ? » (une recalibration croissante, comme Platt, garde l'ordre des scores, donc l'AUC ; la régression isotonique peut créer des ex-æquo et la modifier un peu ; avec `CalibratedClassifierCV` par défaut, qui moyenne plusieurs modèles réentraînés, l'AUC peut aussi changer légèrement ; pour seulement recalibrer un modèle déjà entraîné : `FrozenEstimator`) · « Et si les données changent en production ? » (la calibration se dégrade : il faut la surveiller et recalibrer).

<a id="notebook"></a>

## Notebook, parties A à D

Les réponses ci-dessous sont celles de `05_solutions.ipynb` (exécuté). La référence complète de `mylearn.metrics` est dans `solutions/mylearn_ref/metrics.py` : lis-la **après** avoir réussi les tests. Des méthodes différentes des corrigés sont acceptées tant que les valeurs sont les mêmes ; quand un tirage aléatoire intervient, l'énoncé impose la méthode.

### Ex 3.12 — Dix mille fléchettes : estimer des aires (et π) 🔬
a) **3,148** · b) **0,017** · c) **100**.
**Démarche** :
```python
def estimate_pi(n, rng):
    points = 2 * rng.random((n, 2))                      # n darts, uniform on the 2 m x 2 m wall
    return float(4 * np.mean(((points - 1) ** 2).sum(axis=1) <= 1))


pi_hat_12 = estimate_pi(10_000, np.random.default_rng(3))
rng = np.random.default_rng(12)                          # ONE generator for the 200 estimates
spread_12 = float(np.std([estimate_pi(10_000, rng) for _ in range(200)]))
```
**Pourquoi** : la part des fléchettes dans le disque estime $\frac{\pi}{4}$, le rapport des aires ; multipliée par 4, elle estime $\pi$. Une estimation par comptage fluctue : ses 200 répétitions ont un écart-type d'environ 0,017, l'erreur typique d'une seule estimation (la théorie donne $4\sqrt{p(1 - p)/n} \approx 0{,}016$ avec $p = \frac{\pi}{4}$, et 200 répétitions ne mesurent cet écart-type qu'à 5 % près environ). Cette erreur varie comme $1/\sqrt{n}$ : pour la diviser par 10, il faut $10^2 = 100$ fois plus de fléchettes. La démonstration de la vérification le montre : environ 0,33 avec 25 fléchettes, 0,11 avec 250 et 0,034 avec 2 500 (cent fois plus de fléchettes, une erreur dix fois plus petite). C'est une **méthode de Monte-Carlo** : elle donne l'aire de formes sans formule simple, au prix de beaucoup de tirages.
**Erreurs fréquentes** : tirer $x$ puis $y$ en deux appels (`rng.random(n)` deux fois), ou un tableau de forme (2, n) : c'est juste en principe, mais les fléchettes ne sont plus celles de l'énoncé ; recréer le générateur dans la boucle de b (200 estimations identiques, écart-type nul) ; donner la variance au lieu de l'écart-type ; répondre 10 en c (l'erreur ne diminue que comme la racine de $n$).
**Variante** : estime l'aire d'une forme sans formule simple, par exemple la partie commune des deux disques de 3.13, et compare avec la formule de l'aire d'une lentille (on la trouve dans les tables de géométrie). (Les 100 000 fléchettes de l'expérience de 3.13, lancées sur un mur de 16 m², en mettent 4 039 dans la partie commune : environ $16 \times 0{,}04039 \approx 0{,}646$ m², pour 0,6456 m² d'après la formule.)

### Ex 3.13 — Deux disques : P(A|B) = P(B|A) ? 🔮
a) **`-1`** ($P(B \mid A)$ est la plus grande) · b) **`0`** (égales) · c) **0,25** · d) **0,25** (mesuré avec 100 000 fléchettes).
**Pourquoi** : $P(A \mid B) = \frac{\text{aire}(A \cap B)}{\text{aire}(B)}$ et $P(B \mid A) = \frac{\text{aire}(A \cap B)}{\text{aire}(A)}$ ont le même numérateur. Le dénominateur de $P(B \mid A)$ est l'aire du petit disque : cette probabilité est la plus grande. Leur rapport vaut $\frac{\text{aire}(A)}{\text{aire}(B)} = \left(\frac{0{,}5}{1}\right)^2 = 0{,}25$, quelle que soit la partie commune, qu'on n'a jamais besoin de calculer. Avec deux disques de même rayon, les dénominateurs sont égaux : les deux probabilités aussi. Dans l'expérience, le rapport des deux estimations vaut **exactement** (fléchettes dans A) / (fléchettes dans B), car le nombre de fléchettes de la partie commune se simplifie : c'est l'estimation de $\frac{P(A)}{P(B)}$.
**À retenir** : $P(A \mid B) \cdot P(B) = P(B \mid A) \cdot P(A)$, la règle du produit écrite deux fois. Le ch. 4 en tire la règle de Bayes : $P(A \mid B) = P(B \mid A) \cdot \frac{P(A)}{P(B)}$.
**Erreurs fréquentes** : prédire 0,5 en c (le rapport des rayons, alors qu'une aire varie comme le carré du rayon) ; croire que « se chevauchent » rend les deux probabilités égales.
**Variante** : place $A$ entièrement dans $B$ : que valent $P(B \mid A)$ et $P(A \mid B)$ ? Vérifie avec les fléchettes. ($P(B \mid A) = 1$, puisque toute fléchette tombée dans A est aussi dans B ; $P(A \mid B) = \frac{\text{aire}(A)}{\text{aire}(B)} = 0{,}25$, le même rapport qu'en c : il ne dépend toujours pas de la position des disques.)

### Ex 3.14 — Penguins : espèce × île avec pd.crosstab 📦
a) **[[44, 56, 52], [0, 68, 0], [124, 0, 0]]** (lignes Adelie, Chinstrap, Gentoo ; colonnes Biscoe, Dream, Torgersen) · b) **0,738** · c) **1,00** · d) **0,163** · e) **0,452** · f) **`False`** · g) **`"index"`**.
**Démarche** :
```python
table_14 = pd.crosstab(penguins["species"], penguins["island"])
n_14 = table_14.to_numpy().sum()                                             # 344
p_gentoo_given_biscoe = table_14.loc["Gentoo", "Biscoe"] / table_14["Biscoe"].sum()     # 124 / 168
p_dream_given_chinstrap = table_14.loc["Chinstrap", "Dream"] / table_14.loc["Chinstrap"].sum()
p_adelie_and_dream = table_14.loc["Adelie", "Dream"] / n_14                  # 56 / 344
p_adelie_given_dream = table_14.loc["Adelie", "Dream"] / table_14["Dream"].sum()        # 56 / 124
```
**Pourquoi** : « sachant Biscoe » restreint aux 168 manchots de Biscoe (le total de la colonne) ; « sachant Chinstrap » aux 68 Chinstrap (le total de la ligne), qui vivent tous sur Dream ; la probabilité jointe divise par les 344 manchots. f : si l'espèce et l'île étaient indépendantes, chaque case vaudrait (total de sa ligne × total de sa colonne) / 344 (fiche, ⚠️ « deux marges ne font pas une table ») ; or la table a quatre cases nulles, là où l'indépendance donnerait de 10 à 45 manchots environ. $P(\text{Gentoo} \mid \text{Dream}) = 0$, alors que $P(\text{Gentoo}) = \frac{124}{344} \approx 0{,}36$ : savoir l'île change tout. g : `normalize="index"` divise chaque ligne par son total, donc donne $P(\text{île} \mid \text{espèce})$.
**Erreurs fréquentes** : diviser par le total de la mauvaise marge (b : 1,0 est $P(\text{Biscoe} \mid \text{Gentoo})$) ; partir des 342 manchots de `measured` au lieu des 344 de `penguins` (la 3ᵉ décimale change) ; ajouter `margins=True` à la table de a (elle a alors une ligne et une colonne de plus) ; conclure à l'indépendance d'après une seule case proche du produit.
**Pour le ML** : l'île est une feature très informative ici, mais elle décrit surtout **où** l'équipe a observé les manchots ; un modèle qui s'appuierait sur elle se tromperait pour des Gentoo observés sur une autre île. C'est un premier exemple de biais d'échantillonnage.
**Variante** : `pd.crosstab(penguins["island"], penguins["sex"], normalize="index")` : le sexe dépend-il de l'île ? (Presque pas : sur chaque île, les femelles font de 49 % à 51 % des manchots dont le sexe est connu, tout près de leur part dans l'ensemble, $\frac{165}{333} \approx 0{,}495$. `crosstab` ignore les 11 manchots dont le sexe manque.)

### Ex 3.15 — confusion_matrix à la manière de scikit-learn 🔨
a) **[[146, 3, 2], [6, 61, 1], [14, 19, 90]]** · b) **[[90, 19, 14], [1, 61, 6], [2, 3, 146]]** · c) **19**, puis les 16 tests passent.
**Démarche** : une aide `_check_pair`, qui servira à toutes les fonctions, puis le comptage.
```python
def _check_pair(y_true, y_pred):
    """Two non-empty 1-D arrays of labels, of the same length."""
    a, b = np.asarray(y_true), np.asarray(y_pred)
    if a.ndim != 1 or b.ndim != 1 or len(a) != len(b) or len(a) == 0:
        raise ValueError("y_true and y_pred must be non-empty 1-D arrays of the same length")
    return a, b


def confusion_matrix(y_true, y_pred, labels=None):
    y_true, y_pred = _check_pair(y_true, y_pred)
    labels = np.unique(np.concatenate([y_true, y_pred])) if labels is None else np.asarray(labels)
    index = {label: i for i, label in enumerate(labels.tolist())}     # label -> row and column number
    C = np.zeros((len(labels), len(labels)), dtype=int)
    for t, p in zip(y_true.tolist(), y_pred.tolist()):
        if t not in index or p not in index:
            raise ValueError(f"the label {t!r} or {p!r} is missing from labels")
        C[index[t], index[p]] += 1                                      # row = truth, column = prediction
    return C
```
La référence compte avec `np.add.at(C, (rows, cols), 1)`, sans boucle Python.
**Pourquoi** : les lignes sont la vérité et les colonnes la prédiction, dans l'ordre trié des labels (Adelie, Chinstrap, Gentoo) ; la case (Gentoo, Chinstrap) est en 3ᵉ ligne, 2ᵉ colonne. La diagonale compte 297 bonnes réponses sur 342 (accuracy 0,868). Surtout, la matrice dit **où** sont les erreurs : 33 des 45 erreurs sont des Gentoo de 4 700 g ou moins, que la règle 2 range chez les Chinstrap (long bec) ou que la règle 3 laisse chez les Adélie. Avec `labels`, l'ordre des lignes **et** des colonnes suit la liste donnée.
**Erreurs fréquentes** : prendre les labels de `y_true` seulement (un label prédit mais jamais vrai n'aurait pas de colonne ; un test le vérifie) ; écrire `C[p, t]` (matrice transposée) ; laisser passer un label absent de `labels` au lieu de lever une `ValueError` ; oublier `dtype=int`.
**Variante** : `wb.plot.plot_confusion_matrix(C, class_names=..., normalize=True)` affiche chaque ligne divisée par son total : lis le recall de chaque espèce sur la diagonale (tu le retrouveras en 3.22).

### Ex 3.16 — accuracy, precision, recall, F-beta et F1 (cas binaire) 🔨
a) **0,870** · b) **0,761** · c) **0,689** · d) **0,723** · e) **0,702**, puis les 81 tests du cas binaire passent.
**Démarche** : une aide `_binary_counts` vérifie les labels et compte TP, FP et FN ; une aide `_ratio` applique `zero_division`.
```python
def _binary_counts(y_true, y_pred, pos_label):
    """TP, FP and FN of the class pos_label, after the checks of the binary case."""
    a, b = _check_pair(y_true, y_pred)
    present = np.unique(np.concatenate([a, b]))                         # the labels of y_true AND y_pred
    if len(present) > 2:
        raise ValueError(f"{len(present)} labels found: the binary case allows at most two")
    if len(present) == 2 and pos_label not in present.tolist():
        raise ValueError(f"pos_label={pos_label!r} is not one of the labels")
    t, p = a == pos_label, b == pos_label                               # truly positive, predicted positive
    return int(np.sum(t & p)), int(np.sum(~t & p)), int(np.sum(t & ~p))    # tp, fp, fn


def _ratio(num, den, zero_division):
    return float(num / den) if den != 0 else float(zero_division)


def accuracy(y_true, y_pred):
    a, b = _check_pair(y_true, y_pred)
    return float(np.mean(a == b))


def precision(y_true, y_pred, pos_label=1, average="binary", zero_division=0.0):
    if average != "binary":
        raise NotImplementedError("average=... comes with exercise 3.25")
    tp, fp, fn = _binary_counts(y_true, y_pred, pos_label)
    return _ratio(tp, tp + fp, zero_division)


def recall(y_true, y_pred, pos_label=1, average="binary", zero_division=0.0):
    if average != "binary":
        raise NotImplementedError("average=... comes with exercise 3.25")
    tp, fp, fn = _binary_counts(y_true, y_pred, pos_label)
    return _ratio(tp, tp + fn, zero_division)


def fbeta(y_true, y_pred, beta=1.0, pos_label=1, average="binary", zero_division=0.0):
    if not beta > 0:
        raise ValueError(f"beta must be > 0, got {beta}")
    if average != "binary":
        raise NotImplementedError("average=... comes with exercise 3.25")
    tp, fp, fn = _binary_counts(y_true, y_pred, pos_label)
    b2 = beta ** 2
    return _ratio((1 + b2) * tp, (1 + b2) * tp + b2 * fn + fp, zero_division)


def f1(y_true, y_pred, pos_label=1, average="binary", zero_division=0.0):
    return fbeta(y_true, y_pred, beta=1.0, pos_label=pos_label, average=average, zero_division=zero_division)
```
**Pourquoi** : sur 300 e-mails, le filtre a TP = 51, FN = 23, FP = 16 et TN = 210. Quand il bloque un e-mail, il a raison environ trois fois sur quatre (precision 0,761), et il laisse passer près d'un spam sur trois (recall 0,689). Le $F_2$ (0,702) est plus proche du recall, le plus faible, car $\beta = 2$ multiplie par 4 le poids des FN ; le $F_{0,5}$ (0,746) est plus proche de la precision. Sans `pos_label`, la classe positive par défaut, 1, n'est pas un des labels : `ValueError`, comme scikit-learn, plutôt qu'un 0 silencieux.
**Erreurs fréquentes** : chercher les labels dans `y_true` seulement (un test ajoute un label qui n'apparaît que dans `y_pred`) ; `zero_division` oublié pour le F-beta (quand TP + FN + FP = 0) ; β au lieu de β² dans la formule ; renvoyer un `np.float64` (accepté par les tests, mais la docstring demande un `float`).
**Variante** : trace le $F_\beta$ du filtre pour β de 0,25 à 4 : il va de la precision (β petit) au recall (β grand).

### Ex 3.17 — La matrice à l'envers 🐛
a) **0,855** · b) **0,612** · c) **`"TP"`**.
**Diagnostic** : `confusion_matrix` range les labels dans l'ordre **trié** ; `"malade" < "sain"`, donc la première ligne et la première colonne sont celles des malades, et la matrice vaut `[[TP, FN], [FP, TN]]`. Le `.ravel()` du collègue range TP dans sa variable `tn`, FN dans `fp`, FP dans `fn` et TN dans `tp`. Sa « sensibilité » $\frac{tp}{tp + fn}$ vaut donc $\frac{TN}{TN + FP}$, la **spécificité** (0,947), et sa « precision » $\frac{tp}{tp + fp}$ vaut $\frac{TN}{TN + FN}$, la **NPV** (0,985). Deux chiffres plausibles, et même flatteurs : d'où le danger. Les vraies valeurs sont plus modestes : 153 des 179 malades sont détectés, et seuls 153 des 250 tests positifs concernent des malades (les faux positifs viennent des 1 821 personnes saines, fiche §3.8).
**Correction** :
```python
def screening_report_fixed(y_true, y_pred, positive):
    truth, alarm = np.asarray(y_true) == positive, np.asarray(y_pred) == positive
    tp, fn, fp = np.sum(truth & alarm), np.sum(truth & ~alarm), np.sum(~truth & alarm)
    return {"sensitivity": float(tp / (tp + fn)), "precision": float(tp / (tp + fp))}
```
ou `skm.confusion_matrix(y_true, y_pred, labels=[negative, positive]).ravel()`, qui impose l'ordre.
**Pourquoi ça marchait avec 0 et 1** : triés, 0 vient avant 1 : la matrice est `[[TN, FP], [FN, TP]]`, exactement ce que suppose le `.ravel()`. Avec `"no"`/`"yes"` aussi, par chance ; avec `"fraude"`/`"normal"`, non.
**Comment le repérer** : tester la fonction sur un petit exemple calculé à la main, **avec les labels réels** du projet ; afficher la matrice avec ses labels (`ConfusionMatrixDisplay`) avant d'en extraire des cases.
**Erreurs fréquentes** : répondre en a ou b les chiffres du collègue ; répondre `"TN"` en c par habitude des labels 0/1.
**Variante** : écris un test pytest qui fait échouer `screening_report` et passer ta version, sur les quatre jeux de labels de la vérification.

### Ex 3.18 — Tout positif, un seul positif : prédire les scores 🔮
a) **0,20** · b) **0,333** · c) **0,825** · d) **0,222** · e) **2**.
**Pourquoi** : classifieur 1 : TP = 8, FP = 32, FN = 0, TN = 0 ; accuracy $\frac{8}{40}$, $F_1 = \frac{16}{16 + 32} = \frac{1}{3}$, balanced accuracy $\frac{1 + 0}{2} = 0{,}5$. Classifieur 2 : TP = 1, FP = 0, FN = 7, TN = 32 ; accuracy $\frac{33}{40}$, $F_1 = \frac{2}{2 + 7} = \frac{2}{9}$, balanced accuracy $\frac{1/8 + 1}{2} = 0{,}5625$. L'accuracy préfère largement le classifieur 2, le F1 préfère le 1, et la balanced accuracy les place au niveau du hasard (0,5) ou à peine au-dessus.
**À retenir** : deux classifieurs inutiles peuvent chacun « gagner » selon la mesure choisie. Compare toujours à une baseline triviale (la classe majoritaire, ou tout positif) et regarde la matrice.
**Erreurs fréquentes** : oublier les 32 négatifs bien classés dans l'accuracy du classifieur 2 ; faire la moyenne ordinaire de la precision et du recall au lieu du F1.
**Variante** : le MCC des deux classifieurs (`skm.matthews_corrcoef`) : 0 pour le premier (sa formule donne 0/0, que scikit-learn remplace par 0), environ 0,32 pour le second.

### Ex 3.19 — Le tableau de bord complet : classification_rates 🔨
a) **[0,929 ; 0,901 ; 0,809 ; 0,640]** · b) **`"npv"`**, puis les 14 tests passent.
**Démarche** : l'aide `_binary_counts` de 3.16 fait les contrôles de labels et compte TP, FP et FN (en `int` Python) ; TN s'en déduit.
```python
def classification_rates(y_true, y_pred, pos_label=1, zero_division=0.0):
    tp, fp, fn = _binary_counts(y_true, y_pred, pos_label)             # the label checks of 3.16
    n = len(np.asarray(y_true))
    tn = n - tp - fp - fn

    def ratio(num, den):                                                # the single rule for every division
        return float(num / den) if den != 0 else float(zero_division)

    recall_ = ratio(tp, tp + fn)
    specificity = ratio(tn, tn + fp)
    return {"accuracy": ratio(tp + tn, n), "balanced_accuracy": (recall_ + specificity) / 2,
            "precision": ratio(tp, tp + fp), "recall": recall_, "specificity": specificity,
            "npv": ratio(tn, tn + fn), "fpr": ratio(fp, fp + tn), "fnr": ratio(fn, fn + tp),
            "fdr": ratio(fp, fp + tp), "false_omission_rate": ratio(fn, fn + tn),
            "prevalence": ratio(tp + fn, n), "f1": ratio(2 * tp, 2 * tp + fp + fn),
            "mcc": ratio(tp * tn - fp * fn, np.sqrt(float((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))))}
```
**Pourquoi** : spécificité $\frac{210}{226}$, NPV $\frac{210}{233}$, balanced accuracy $\frac{0{,}689 + 0{,}929}{2}$, MCC $\frac{51 \times 210 - 16 \times 23}{\sqrt{67 \times 74 \times 226 \times 233}}$. Échanger la classe positive échange les rôles : avec « ham » positif, la precision est $\frac{TN}{TN + FN}$ de la matrice « spam », la NPV ; le recall de « ham » est la spécificité de « spam ». Une seule règle `zero_division` pour tous les rapports rend la fonction prévisible dans les cas dégénérés (une classe jamais prédite, aucun positif), là où scikit-learn a des conventions différentes selon les fonctions.
**Erreurs fréquentes** : échanger spécificité et NPV (la première divise par les négatifs réels, la seconde par les prédictions négatives) ; la balanced accuracy comme moyenne de la precision et du recall ; un MCC sans racine carrée ; des clés dans le désordre.
**Variante** : vérifie les quatre identités `fpr = 1 - specificity`, `fnr = 1 - recall`, `fdr = 1 - precision` et `false_omission_rate = 1 - npv` sur le filtre anti-spam.

### Ex 3.20 — Un seuil sur la nageoire : precision et recall en balance 🔬
a) **[0,917 ; 0,992]** · b) **207** · c) **203**.
**Démarche** :
```python
def sweep_20(thresholds):
    rows = []
    for t in thresholds:
        pred = (flipper >= t).astype(int)                      # Gentoo from t mm on (>=, not >)
        rows.append({"threshold": int(t),
                     "precision": mylearn.metrics.precision(is_gentoo, pred),
                     "recall": mylearn.metrics.recall(is_gentoo, pred),
                     "f1": mylearn.metrics.f1(is_gentoo, pred),
                     "fn": int(np.sum((is_gentoo == 1) & (pred == 0))),
                     "fp": int(np.sum((is_gentoo == 0) & (pred == 1)))})
    return pd.DataFrame(rows)


table_20 = sweep_20(np.arange(190, 231))
row_205 = table_20.set_index("threshold").loc[205]
pr_205 = [row_205["precision"], row_205["recall"]]
best_f1_t = int(table_20.loc[table_20["f1"].idxmax(), "threshold"])       # idxmax gives the row, not the threshold
table_20["cost"] = 10 * table_20["fn"] + table_20["fp"]
best_cost_t = int(table_20.loc[table_20["cost"].idxmin(), "threshold"])
```
**Pourquoi** : au seuil 205 mm, 122 des 123 Gentoo sont repérés, avec 11 fausses alertes (precision $\frac{122}{133}$). En montant le seuil, les fausses alertes disparaissent (la precision monte) et des Gentoo sont manqués (le recall baisse). Le F1 culmine à 207 mm (1 FN, 7 FP), mais le F1 suppose qu'un FN et un FP pèsent à peu près autant. Avec un FN dix fois plus cher, le coût est minimal à 203 mm : aucun Gentoo manqué, 15 fausses alertes, coût 15 contre 17 à 207 mm. **Écris les coûts avant de choisir le seuil** (fiche §3.7.4).
**Erreurs fréquentes** : `flipper > t` au lieu de `>=` (tous les seuils décalés d'un millimètre, car les longueurs sont entières) ; inverser les coûts ; choisir « à l'œil » sur la courbe au lieu de calculer.
**Attention** : ici, le seuil est choisi et mesuré sur les **mêmes** manchots : c'est optimiste. En pratique, on choisit le seuil sur un jeu de validation et l'on mesure sur un jeu de test (ch. 8, et le défi 3.29).
**Variante** : pour quel rapport des coûts FN/FP le meilleur seuil passe-t-il de 207 à 203 mm ? (Si un FN coûte $c$ fois un FP, le seuil 207 coûte $c + 7$ et le seuil 203 coûte 15 : 203 l'emporte dès que $c > 8$, et les deux se valent pour $c = 8$. Les seuils 204 à 206 gardent le même FN que 207 avec plus de FP : ils ne gagnent jamais.)

### Ex 3.21 — Simuler le dépistage : la prévalence fait la precision 🔬
a) **0,3255** · b) **[0,047 ; 0,846]** · c) **0,0198** · d) **0,959**.
**Démarche** :
```python
def theoretical_precision(prevalence, sensitivity, specificity):
    true_positives = sensitivity * prevalence
    false_positives = (1 - specificity) * (1 - prevalence)
    return true_positives / (true_positives + false_positives)


def simulate_screening(n, prevalence, sensitivity, specificity, rng):
    sick = rng.random(n) < prevalence                                   # first the sick people
    u = rng.random(n)                                                   # then ONE array u, same generator
    return sick, np.where(sick, u < sensitivity, u < 1 - specificity)


rng = np.random.default_rng(21)
sick_21, positive_21 = simulate_screening(100_000, 0.01, 0.99, 0.98, rng)
precision_21 = np.sum(sick_21 & positive_21) / np.sum(positive_21)
u2 = rng.random(100_000)                                                # d: the second test, right after the first
positive_2 = np.where(sick_21, u2 < 0.99, u2 < 0.02)
both_21 = positive_21 & positive_2                                      # positive to both tests
double_21 = np.sum(sick_21 & both_21) / np.sum(both_21)
```
c : $0{,}99 \cdot p = 0{,}02 \cdot (1 - p)$, donc $p = \frac{0{,}02}{1{,}01} \approx 0{,}0198$.
**Pourquoi** : sur 100 000 personnes, 1 003 malades (tirés au hasard autour de 1 000) donnent environ 990 vrais positifs, mais les 99 000 personnes saines donnent environ 2 000 faux positifs : la precision mesurée (0,3255) est proche de la valeur théorique, $\frac{1}{3}$. Le même test donne une precision inférieure à 5 % si la maladie est dix fois plus rare, et de 85 % si elle est dix fois plus fréquente : sensibilité et spécificité n'ont pas bougé, seule la prévalence a changé. En dessous d'environ 2 % de malades, un positif est plus souvent sain que malade. Le second test s'applique à des personnes dont un tiers environ sont malades : sa precision dépasse 0,95 (la théorie donne 0,961, la simulation 0,959). C'est la logique du **test de confirmation**, qui suppose que les deux tests se trompent indépendamment (ce n'est pas toujours le cas : deux tests qui réagissent à la même chose se trompent souvent ensemble).
**Erreurs fréquentes** : tirer le test avec deux tableaux différents pour les malades et les sains (les nombres changent) ; recréer le générateur entre les malades et le test (le test « sait » alors qui est malade : precision d'environ 0,5) ; oublier le facteur $(1 - p)$ des faux positifs ; recréer le générateur pour le second test (il rejoue des nombres déjà utilisés : les deux tests ne sont plus indépendants) ; écrire 0,1 pour 0,1 % ; chercher c sur une grille trop grossière (un pas de 0,0001 peut donner la mauvaise 4ᵉ décimale).
**Variante** : trace la precision du **second** test en fonction de la prévalence de départ, sur la même figure : à partir de quelle prévalence dépasse-t-elle 0,5 ? (Le second test s'applique à des personnes dont la part de malades est la precision du premier : sa precision dépasse 0,5 dès que celle du premier dépasse 0,0198, la réponse de c. Il suffit pour cela d'une prévalence de départ d'environ 0,04 %, près de 50 fois moins que pour un seul test.)

### Ex 3.22 — Vérifier avec scikit-learn : classification_report et affichages 📦
a) **0,732** · b) **0,854** · c) **0,867** · d) **`"true"`**.
**Démarche** :
```python
print(skm.classification_report(species, expert_pred, digits=3))
skm.ConfusionMatrixDisplay.from_predictions(species, expert_pred, normalize="true", values_format=".2f")
plt.show()
report_22 = skm.classification_report(species, expert_pred, output_dict=True)
recall_gentoo_22 = report_22["Gentoo"]["recall"]
```
**Pourquoi** : `normalize="true"` divise chaque **ligne** (une vraie espèce) par son total : la diagonale donne le recall de chaque espèce, et l'on voit d'un coup d'œil que 27 % des Gentoo sont manqués. Le F1 macro (0,854) est sous le F1 pondéré (0,867) : le Chinstrap, l'espèce au plus petit F1 (0,808), pèse un tiers dans la moyenne macro, mais seulement 68/342 ≈ 20 % dans la pondérée. `output_dict=True` sert à récupérer ces chiffres dans du code (tableau de résultats, suivi d'expériences).
**Erreurs fréquentes** : lire la precision au lieu du recall (les colonnes sont precision, recall, f1-score, support) ; `normalize="pred"`, qui divise les colonnes et met les precisions sur la diagonale ; confondre la ligne `accuracy` (qui vaut le F1 micro) avec `macro avg`.
**Variante** : `skm.classification_report(..., labels=["Gentoo"])` n'affiche que les Gentoo ; compare avec `mylearn.metrics.recall(species, expert_pred, average=None)` quand tu auras fait 3.25.

### Ex 3.23 — Lire la documentation de sklearn.metrics 🛠️
a) **1,0** · b) **[[2, 0], [0, 0]]** · c) **`"ValueError"`** · d) **les colonnes** · e) **0,75** · f) **[0,5 ; 1,0 ; 0,0]** (classes `"a"`, `"b"`, `"c"`, dans l'ordre trié).
**Pourquoi** : a) aucune prédiction positive : la precision vaut 0/0 ; `zero_division=1` la remplace par 1 (sans ce paramètre : 0, avec un avertissement). b) Avec `labels`, scikit-learn **retire** les échantillons dont la vérité ou la prédiction n'est pas dans la liste : il ne reste que les deux `("a", "a")`. La matrice ne somme plus au nombre d'échantillons, sans aucun avertissement : `mylearn.metrics.confusion_matrix` préfère lever une `ValueError`. c) `pos_label=1` par défaut, absent de `"spam"`/`"ham"` : `ValueError`. d) `"pred"` normalise sur les classes prédites, donc chaque colonne somme à 1 (`"true"` : les lignes ; `"all"` : toute la matrice). e) Chaque échantillon compte avec son poids : $\frac{1 \times 1 + 1 \times 0 + 2 \times 1}{4}$. f) Une valeur par classe, classes triées : `"a"` est prédite deux fois, une fois à raison ; `"b"` une fois, à raison ; `"c"` une fois, à tort.
**Les phrases de la documentation** (scikit-learn 1.6) : a) `zero_division` : « Sets the value to return when there is a zero division », et « If set to "warn", this acts like 0, but a warning is also raised » ; b) `labels` de `confusion_matrix` : « List of labels to index the matrix. This may be used to reorder or select a subset of labels » ; c) `pos_label` : « int, float, bool or str, default=1 » et « The class to report if `average='binary'` and the data is binary » ; d) `normalize` : « Normalizes confusion matrix over the true (rows), predicted (columns) conditions or all the population » ; e) `sample_weight` : « Sample weights » (chaque échantillon compte avec son poids, dans le numérateur comme dans le dénominateur) ; f) `average` : « If `None`, the metrics for each class are returned », et `labels` : « By default, all labels in `y_true` and `y_pred` are used in sorted order ».
**Le réflexe** : lire la documentation de **ta** version (le sélecteur de version du site, ou `help()`, qui montre celle qui est installée) ; lire la section du paramètre et ses valeurs par défaut ; puis vérifier sur un exemple minuscule, dont tu connais la réponse. Les pièges de ce genre (échantillons écartés sans bruit, 0 renvoyé à la place d'une mesure indéfinie) ne font pas planter le code : ils faussent les chiffres.
**Erreurs fréquentes** : a) répondre 0, le comportement par défaut, sans lire ce que fixe `zero_division` ; b) croire que les échantillons hors de `labels` sont comptés quelque part ou provoquent une erreur, alors qu'ils disparaissent ; c) répondre `"KeyError"`, ou « aucune erreur », en croyant que scikit-learn choisit seul la classe positive ; d) répondre « lignes », ce que fait `"true"` ; e) $\frac{2}{3} \approx 0{,}667$, en oubliant les poids ; f) ranger les classes dans l'ordre d'apparition, `[1,0 ; 0,5 ; 0,0]`.
**Variante** : que fait `sample_weight` dans `confusion_matrix` ? Prévois, puis vérifie. (Chaque échantillon ajoute son poids à sa case, au lieu de 1 : `skm.confusion_matrix([1, 0, 1], [1, 1, 1], sample_weight=[1, 1, 2])` donne `[[0, 1], [0, 3]]`, et la matrice somme au total des poids, 4, et non au nombre d'échantillons.)

### Ex 3.24 — Courbe ROC et AUC 🔨
a) **[0,794 ; 0,012 ; 0,996 ; 0,980]** (longueur du bec, épaisseur du bec, nageoire, masse) · b) **`"flipper_length_mm"`** · c) **0,988**, puis les 33 tests passent.
**Démarche** : une aide `_sorted_counts`, qui servira aussi à la courbe precision-recall, puis `roc_curve`, `auc` et `roc_auc`.
```python
def _sorted_counts(y_true, y_score, pos_label):
    """TP and FP when predicting positive for score >= t, for each distinct score t (decreasing)."""
    t, s = np.asarray(y_true), np.asarray(y_score, dtype=float)
    if t.ndim != 1 or s.ndim != 1 or len(t) != len(s):
        raise ValueError("y_true and y_score must be 1-D arrays of the same length")
    if np.isnan(s).any():
        raise ValueError("y_score contains NaN")
    classes = np.unique(t)
    if len(classes) != 2 or pos_label not in classes.tolist():
        raise ValueError("y_true must contain exactly two classes, pos_label among them")
    positive = t == pos_label
    order = np.argsort(-s, kind="mergesort")                            # decreasing scores
    s_sorted, pos = s[order], positive[order]
    last = np.r_[np.flatnonzero(np.diff(s_sorted)), len(s) - 1]        # last rank of each distinct score
    return np.cumsum(pos)[last], np.cumsum(~pos)[last], s_sorted[last]


def roc_curve(y_true, y_score, pos_label=1):
    tps, fps, thresholds = _sorted_counts(y_true, y_score, pos_label)
    tps, fps = np.r_[0, tps], np.r_[0, fps]                             # the point (0, 0), threshold +inf
    return fps / fps[-1], tps / tps[-1], np.r_[np.inf, thresholds]


def auc(x, y):
    x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    if x.ndim != 1 or y.ndim != 1 or len(x) < 2 or len(x) != len(y):
        raise ValueError("at least 2 points, and x and y of the same length")
    dx = np.diff(x)
    if not (np.all(dx >= 0) or np.all(dx <= 0)):
        raise ValueError("x must be non-decreasing or non-increasing")
    direction = 1.0 if np.all(dx >= 0) else -1.0
    return float(direction * np.sum(dx * (y[1:] + y[:-1]) / 2))       # trapezoids


def roc_auc(y_true, y_score, pos_label=1):
    fpr, tpr, _ = roc_curve(y_true, y_score, pos_label)
    return auc(fpr, tpr)
```
**Pourquoi** : la nageoire range presque parfaitement les Gentoo : un Gentoo tiré au hasard a une nageoire plus longue qu'un autre manchot dans 99,6 % des paires, un ex-æquo comptant pour moitié (la vérification le compte directement). L'épaisseur du bec a une AUC de 0,012, bien pire que le hasard, parce que les Gentoo ont le bec le **moins** épais : prendre l'opposé du score échange les paires bien et mal rangées, et l'AUC devient $1 - 0{,}012 = 0{,}988$. Une AUC sous 0,5 signale un score rangé à l'envers, pas un score inutile. La longueur du bec (0,794) distingue mal les Gentoo des Chinstrap, qui ont aussi un long bec. L'AUC juge le classement sur tous les seuils à la fois ; elle ne choisit pas le seuil (3.20).
**Erreurs fréquentes** : un point par échantillon au lieu d'un point par score distinct (les nageoires, entières, ont beaucoup d'ex-æquo : l'aire change, et la vérification le signale) ; trier par score croissant (on obtient $1 - \text{AUC}$) ; oublier le point de départ $(0, 0)$ ; des trapèzes de largeur négative quand `x` décroît.
**Variante** : calcule l'AUC de la nageoire par le comptage des paires, puis avec `skm.roc_auc_score` : trois méthodes, une seule valeur.

### Ex 3.25 — Moyennes macro, micro et pondérée 🔨
a) **[0,792 ; 0,000 ; 0,920]** · b) **[0,854 ; 0,868 ; 0,867]** · c) **[0,570 ; 0,757 ; 0,680]** · d) **`"macro"`**, puis les 41 tests des moyennes passent.
**Démarche** : une seule fonction d'aide, `_score(..., kind)`, pour les quatre mesures ; `precision`, `recall` et `fbeta` de 3.16 deviennent de simples appels (`f1` et `accuracy` ne changent pas).
```python
def _divide(num, den, zero_division):
    """num / den element by element, zero_division where den == 0."""
    num, den = np.asarray(num, dtype=float), np.asarray(den, dtype=float)
    out = np.full(num.shape, float(zero_division))
    np.divide(num, den, out=out, where=den != 0)
    return out


def _score(y_true, y_pred, pos_label, average, zero_division, kind, beta=1.0):
    """Precision, recall or F-beta: binary, or combined over the classes."""
    if average not in ("binary", "macro", "micro", "weighted", None):
        raise ValueError(f"unknown average: {average!r}")
    if average == "binary":
        tp, fp, fn = [np.array([count]) for count in _binary_counts(y_true, y_pred, pos_label)]
        support = tp + fn
    else:
        C = confusion_matrix(y_true, y_pred)                            # sorted labels of y_true AND y_pred
        tp = np.diag(C)
        fp, fn, support = C.sum(axis=0) - tp, C.sum(axis=1) - tp, C.sum(axis=1)
    if average == "micro":                                              # pool the counts first
        tp, fp, fn = tp.sum(keepdims=True), fp.sum(keepdims=True), fn.sum(keepdims=True)
    if kind == "precision":
        values = _divide(tp, tp + fp, zero_division)
    elif kind == "recall":
        values = _divide(tp, tp + fn, zero_division)
    else:
        b2 = beta ** 2
        values = _divide((1 + b2) * tp, (1 + b2) * tp + b2 * fn + fp, zero_division)
    if average is None:
        return values
    if average == "macro":
        return float(np.mean(values))
    if average == "weighted":
        return float(np.average(values, weights=support))
    return float(values[0])                                             # "binary" or "micro": one value


def precision(y_true, y_pred, pos_label=1, average="binary", zero_division=0.0):
    return _score(y_true, y_pred, pos_label, average, zero_division, "precision")


def recall(y_true, y_pred, pos_label=1, average="binary", zero_division=0.0):
    return _score(y_true, y_pred, pos_label, average, zero_division, "recall")


def fbeta(y_true, y_pred, beta=1.0, pos_label=1, average="binary", zero_division=0.0):
    if not beta > 0:
        raise ValueError(f"beta must be > 0, got {beta}")
    return _score(y_true, y_pred, pos_label, average, zero_division, "fbeta", beta=beta)
```
**Pourquoi** : la règle à deux espèces est meilleure pour les Gentoo (F1 0,920 contre 0,833), mais elle ignore une espèce : F1 Chinstrap = 0. La moyenne macro, où chaque espèce compte pour un tiers, perd 0,284 ; la pondérée perd 0,187 (les Chinstrap ne sont que 20 % des manchots) ; la micro, qui vaut l'accuracy, perd 0,111. Le F1 micro vaut l'accuracy parce que chaque erreur compte une fois comme FP (pour la classe prédite) et une fois comme FN (pour la vraie classe) : micro-precision et micro-recall valent alors tous deux TP / n.
**Quand préférer la macro** : quand chaque classe compte autant, même rare (une maladie rare, une espèce menacée, une catégorie de fraude). La pondérée reflète la population ; la micro, l'accuracy. Dans tous les cas, regarde aussi les scores par classe.
**Erreurs fréquentes** : oublier une classe jamais prédite (elle doit avoir sa valeur, 0 ici) ; pondérer par le nombre de prédictions au lieu du support ; la micro calculée comme une moyenne des valeurs par classe au lieu d'additionner d'abord TP, FP et FN.
**Variante** : `average=None` avec `precision` pour la règle à deux espèces : que vaut la precision des Chinstrap, et que change `zero_division=1` ? (0 : aucun manchot n'est prédit Chinstrap, la precision vaut $\frac{0}{0}$ et prend la valeur de `zero_division`. Avec `zero_division=1`, elle vaut 1, et la precision macro passe de 0,538 à 0,871 sans que la règle ait changé : dis toujours quelle convention tu as prise. Le F1 des Chinstrap reste 0, car son dénominateur compte les 68 FN.)

### Ex 3.26 — Courbe precision-recall et average precision 🔨
a) **[0,502 ; 0,481]** · b) **[1,00 ; 0,80]** · c) **[0,320 ; 0,377]** · d) **`"B"`** · e) **[0,83 ; 0,91]**, puis les 26 tests passent.
**Démarche** : l'aide `_sorted_counts` de 3.24 donne tout ; il reste les rapports et l'ordre de scikit-learn.
```python
def precision_recall_curve(y_true, y_score, pos_label=1):
    tps, fps, thresholds = _sorted_counts(y_true, y_score, pos_label)   # 3.24: decreasing thresholds
    precision = tps / (tps + fps)
    recall = tps / tps[-1]
    # scikit-learn's order: increasing thresholds, then the closing point (precision 1, recall 0)
    return np.r_[precision[::-1], 1.0], np.r_[recall[::-1], 0.0], thresholds[::-1]


def average_precision(y_true, y_score, pos_label=1):
    precision, recall, _ = precision_recall_curve(y_true, y_score, pos_label)
    p, r = precision[::-1], recall[::-1]          # from the highest threshold: r[0] = 0 (the closing point)
    return float(np.sum(np.diff(r) * p[1:]))      # each gain of recall times the precision reached


def top_precision(y, score, k):
    """Share of frauds among the k highest scores."""
    return float(np.mean(y[np.argsort(-score)[:k]]))


top50_26 = [top_precision(y_26, score, 50) for score in (score_a, score_b)]
top300_26 = [top_precision(y_26, score, 300) for score in (score_a, score_b)]
```
**Pourquoi** : le modèle A reconnaît d'emblée 40 % des fraudes, avec des scores très hauts : ses 50 premières alertes sont toutes des fraudes, et son AP dépasse un peu celle de B, car l'AP pèse surtout le haut de la liste. Mais les autres fraudes, A les distingue mal : à 300 alertes, B en trouve davantage (113 contre 96), et B a une bien meilleure AUC, qui juge le classement sur toute la liste. L'AP, l'AUC et le nombre d'alertes traitables ne désignent donc pas le même modèle : le bon choix dépend du **point de fonctionnement** (ici, 300 alertes par jour).
**Erreurs fréquentes** : calculer l'AP avec des trapèzes (`auc(recall, precision)`, trop optimiste : fiche 🕰️) ; oublier le point final (1, 0) ou laisser les seuils décroissants ; confondre la precision parmi les k premières alertes (part de fraudes dans les alertes) et le recall (part de toutes les fraudes trouvées).
**Variante** : trace la precision parmi les k premières alertes en fonction de k, pour A et B : à partir de quel nombre d'alertes B devient-il meilleur ? (À partir de 183 alertes. Avant, A fait au moins aussi bien, grâce à ses fraudes faciles ; ensuite, B a toujours trouvé au moins autant de fraudes que A, jusqu'au bout de la liste.)

### Ex 3.27 — ROC ou PR ? Lire les courbes d'un problème déséquilibré 📈
a) **`True`** · b) **0,02** · c) **[0,3 ; 0,1]** · d) **0,005** · e) **`"PR"`**.
**Pourquoi** : la ROC n'utilise que des taux (le FPR divise par les négatifs, le recall par les positifs) : elle ne dépend pas de la prévalence, et les deux courbes se confondent. Mais un FPR d'environ 2 % appliqué à 199 000 négatifs fait environ 4 000 fausses alertes, contre 500 positifs trouvés au recall 0,5 : une precision d'environ 0,11, que la courbe PR montre directement. Avec 2 % de positifs, la même lecture donne environ 0,3. Un classifieur au hasard a une precision égale à la prévalence, quel que soit le seuil : sa « courbe » PR est une droite horizontale à 0,005. C'est la ligne de base à laquelle comparer une courbe PR (sur la ROC, c'est la diagonale).
**À retenir** : quand la classe positive est rare et que la qualité des alertes compte, montre la courbe PR (avec sa ligne de base) à côté de la ROC. Et une AP ne se compare qu'entre modèles évalués à la même prévalence (fiche 🕰️, McDermott et coll., 2024).
**Erreurs fréquentes** : lire le recall au lieu du FPR en b ; penser que la ligne de base de la PR est 0,5, comme la diagonale de la ROC ; conclure de la ROC que le modèle est « excellent » pour les deux populations sans regarder les fausses alertes.
**Variante** : avec les formules de la fiche, calcule la precision au recall 0,5 pour une prévalence de 0,1 % : combien de fausses alertes par positif trouvé ? (Avec le FPR lu en b, 0,02 : sur 200 000 cas, 199 800 négatifs donnent environ 3 996 fausses alertes pour 100 positifs trouvés, soit environ 40 fausses alertes par positif, et une precision d'environ 0,024.)

### Ex 3.28 — Calibration : quand la météo annonce 70 % 🔨
a) **[0,180 ; 0,200 ; 0,234]** · b) **[0,714 ; 0,575]** · c) **[0,782 ; 0,782 ; 0,500]**, puis les 19 tests passent.
**Démarche** :
```python
def _check_outcomes(y_true, y_prob):
    """Float arrays of 0/1 outcomes and of probabilities, checked."""
    t, p = np.asarray(y_true), np.asarray(y_prob, dtype=float)
    if t.ndim != 1 or p.ndim != 1 or len(t) != len(p) or len(t) == 0:
        raise ValueError("y_true and y_prob must be non-empty 1-D arrays of the same length")
    if not np.isin(t, [0, 1]).all():
        raise ValueError("y_true must contain only 0 and 1")
    if np.isnan(p).any() or p.min() < 0 or p.max() > 1:
        raise ValueError("y_prob must contain probabilities in [0, 1]")
    return t.astype(float), p


def calibration_curve(y_true, y_prob, n_bins=10):
    t, p = _check_outcomes(y_true, y_prob)
    if int(n_bins) != n_bins or n_bins < 1:
        raise ValueError(f"n_bins must be an integer >= 1, got {n_bins}")
    n_bins = int(n_bins)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    bins = np.searchsorted(edges[1:-1], p)                      # a value on an inner edge goes to the lower bin
    counts = np.bincount(bins, minlength=n_bins)
    positives = np.bincount(bins, weights=t, minlength=n_bins)  # number of 1s in each bin
    sums = np.bincount(bins, weights=p, minlength=n_bins)       # sum of the probabilities in each bin
    keep = counts > 0                                           # the empty bins are left out
    return positives[keep] / counts[keep], sums[keep] / counts[keep]


def brier_score(y_true, y_prob):
    t, p = _check_outcomes(y_true, y_prob)
    return float(np.mean((p - t) ** 2))


shows_70_28 = [float(rain[(forecast >= 0.65) & (forecast < 0.75)].mean()) for forecast in (forecast_a, forecast_b)]
```
**Pourquoi** : A annonce la vraie probabilité du jour : il suit la diagonale du diagramme, et quand l'application affiche « 70 % », il pleut environ 71 % de ces jours-là. B range les jours exactement dans le même ordre que A (même AUC, 0,782 : une transformation croissante des scores ne change pas l'AUC), mais il exagère : quand il affiche « 70 % », il ne pleut que 58 % du temps ; sa courbe est plus plate que la diagonale, trop haute pour les petites probabilités, trop basse pour les grandes. C est parfaitement calibré (un seul point, sur la diagonale), mais inutile : il annonce la même chose tous les jours, et son AUC vaut 0,5. Le score de Brier les classe A, B, C : il mélange la calibration et la qualité du classement (la « résolution »).
**Erreurs fréquentes** : calculer l'intervalle par `int(p * n_bins)` (les valeurs posées sur un bord changent d'intervalle, un test le vérifie) ; garder les intervalles vides (division par zéro) ; confondre la probabilité annoncée moyenne et la fréquence observée ; la racine du Brier ou la moyenne des écarts absolus au lieu de la moyenne des carrés.
**Variante** : recalibre B : pour chaque intervalle, remplace sa prévision par la fréquence observée sur une moitié des jours, puis mesure le Brier sur l'autre moitié. C'est l'idée de la régression isotonique (fiche 🕰️). (Avec les 1 825 premiers jours pour recalibrer et les 1 825 derniers pour mesurer, sur 10 intervalles, le Brier de B passe de 0,205 à 0,187 sur ces jours, tout près de celui de A, 0,181.)

### Ex 3.29 — Recall ≥ 0,99 au meilleur prix 🏆
Objectif atteint quand, sur le test, le recall est au moins 0,99 et la precision au moins 0,10. Le corrigé (modèle B, seuil au quantile 0,5 % des scores des fraudes de validation, environ 1,43) obtient un recall de 0,996 et une precision de 0,115, avec 4 241 alertes pour 490 fraudes.
**Démarche** :
```python
def choose_29(val):
    scores = val.loc[val["fraud"] == 1, "score_b"].to_numpy()   # model B: every fraud gets a higher score
    return "score_b", float(np.quantile(scores, 0.005))          # a margin: the 0.5 % quantile, not the 1 % one
```
**Pourquoi** : le modèle A a la meilleure AP, mais 6 % des fraudes (un nouveau type) ont chez lui des scores de transactions normales : pour en bloquer 99 %, il faut alerter sur presque tout (precision d'environ 0,01). B relève le score de **toutes** les fraudes. Avec B, un seuil qui garde exactement 99 % des fraudes de validation n'en garde que 98,8 % sur le test : le 1 % le plus bas d'environ 500 fraudes, ce sont 5 fraudes, et leurs scores varient beaucoup d'un échantillon à l'autre. Il faut une marge. Trop de marge, en revanche, noie les fraudes : le seuil à la plus basse fraude de validation donne une precision de 0,086 seulement.
**Robustesse** : sur 20 autres couples (validation, test), le quantile à 0,5 % tient ses deux promesses 13 fois ; le quantile à 1 %, sans marge, ne garde le recall que 6 fois. Estimer le bas de la distribution avec **toutes** les fraudes est plus stable : moyenne − 2,58 écarts-types (le quantile à 0,5 % d'une loi normale) tient 17 fois sur 20, parce que les scores des fraudes de B suivent bien une loi normale (à vérifier sur un histogramme avant de s'y fier). Avec environ 500 fraudes, aucune méthode ne garantit 99 % à coup sûr : un engagement de ce type s'annonce avec sa marge d'erreur (un intervalle de confiance, ch. 2), et se surveille en production.
**Erreurs fréquentes** : choisir le modèle d'après l'AP ou l'AUC sans regarder le bas de la distribution ; régler le seuil en regardant le test (le score obtenu ne veut alors plus rien dire) ; prendre le plus petit score de fraude de validation « pour être sûr » (precision sous 0,10).
**Variante** : combien de fraudes faudrait-il dans la validation pour que le quantile à 0,9 % suffise presque toujours ? Essaie avec `make_transactions(200_000, seed)`. (Aucun nombre ne suffit. Sur les 20 jeux de test de la vérification, le quantile à 0,9 % tient le recall 8 fois avec une validation de 50 000 transactions (environ 500 fraudes), 12 fois avec 200 000 (environ 2 000 fraudes), et toujours 12 fois avec un million. Même le seuil exact, qui garde 99,1 % des fraudes, échoue environ 4 fois sur 10 : le test ne compte qu'environ 500 fraudes, et son propre recall fluctue. La marge doit couvrir le bruit de la validation **et** celui du test.)
