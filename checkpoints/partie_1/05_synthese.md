# Checkpoint I · Synthèse de la partie I — Fondations

> Une page à revoir avant l'examen blanc, puis avant la partie II. Compte environ 90 minutes : redessine d'abord la carte mentale, de mémoire, regarde le film de la partie, récite les formules colonne cachée, puis relis les pièges et dis le vocabulaire à voix haute (mode d'emploi en fin de page).

**Les six chapitres en une phrase chacun**
1. **Introduction** : un modèle apprend des règles à partir d'exemples (échantillons, features, labels), et on le juge sur des données qu'il n'a jamais vues.
2. **Statistiques** : résumer des données (moyenne, médiane, variance, corrélation) et mesurer l'incertitude d'un résumé, par le bootstrap.
3. **Probabilités et qualité** : probabilités jointes et conditionnelles ; mesurer un classifieur avec la matrice de confusion, la precision, le recall, les courbes ROC et precision-recall, la calibration.
4. **Bayes** : mettre à jour une croyance (prior) avec des observations (vraisemblance) pour obtenir un posterior, une fois ou en boucle.
5. **Courbes et surfaces** : la dérivée et le gradient donnent la pente ; la descente de gradient la suit vers un minimum, en se méfiant des points selles et du learning rate.
6. **Information** : l'entropie mesure la surprise moyenne, la cross-entropy le coût d'un mauvais modèle, la KL l'écart entre les deux ; la loss des classifieurs et des LLM est une cross-entropy.

## 1. Carte mentale

Commence par la carte à trous : redessine-la sur papier, de mémoire, en remplissant les douze blancs, puis ouvre la carte complète, repliée en dessous, pour comparer.

![La carte de la partie I à trous : les huit blocs et leurs flèches, douze blancs numérotés de (1) à (12)](figures/carte_a_trous.png)

*À regarder : les flèches sans blanc ; chacune se justifie par un exemple, et c'est cet exemple qu'il faut savoir dire.*

<details><summary><b>La carte complète</b> : ne l'ouvre qu'une fois les douze blancs remplis</summary>

![Schéma : Carte mentale (carte Mermaid rendue en image)](figures/mermaid_carte_mentale.png)

<details><summary>Source Mermaid du schéma (GitHub la dessine aussi)</summary>

```mermaid
flowchart TD
  D["Données (ch. 1)<br/>échantillons, features, labels<br/>entraînement et test"]
  S["Statistiques (ch. 2)<br/>moyenne, variance, corrélation<br/>bootstrap"]
  P["Probabilités (ch. 3)<br/>jointe, conditionnelle, marginale"]
  Q["Mesurer la qualité (ch. 3)<br/>matrice de confusion, precision, recall<br/>ROC, PR, calibration"]
  B["Bayes (ch. 4)<br/>prior, vraisemblance, posterior"]
  G["Gradient (ch. 5)<br/>dérivée, point selle<br/>descente de gradient"]
  I["Information (ch. 6)<br/>entropie, cross-entropy, KL<br/>perplexité"]
  L["Loss d'un réseau<br/>une cross-entropy, minimisée<br/>par descente de gradient"]
  D --> S
  S --> P
  P --> Q
  P --> B
  B -->|"precision = Bayes avec la prévalence"| Q
  S -->|"incertitude d'un score : bootstrap"| Q
  P --> I
  I -->|"la loss : la surprise moyenne"| L
  G -->|"comment la faire baisser"| L
  Q -->|"juger le modèle entraîné"| L
  D -->|"le modèle apprend sur l'entraînement"| L
```

</details>

</details>

Redessine-la de mémoire, puis compare : chaque flèche doit pouvoir se justifier par un exemple (« la precision, c'est la règle de Bayes avec la prévalence comme prior »).

## 2. Le film de la partie

Sept animations, une par chapitre de 1 à 6, précédée de celle de 0B qui prépare le ch. 5, à regarder dans l'ordre. Avant de lire la légende, dis à voix haute ce que montre chacune : si tu sais la raconter en deux phrases, la notion tient.

**0B · De la sécante à la tangente**

![Animation : la sécante de x² entre a = 1 et a + h tourne quand h diminue de 2 à 0,01, sa pente passe de 3 à 2,01, et elle se fige sur la tangente de pente 2](../../chapitres/ch00b_maths/figures/anim_secante_tangente.gif)

*Regarde le compteur de pente : 3, puis 2,5, 2,1, 2,01 ; la sécante tourne de moins en moins et se confond avec la tangente, de pente 2 : c'est la dérivée. — [version fixe](../../chapitres/ch00b_maths/figures/anim_secante_tangente.png) · [pas à pas](../../chapitres/ch00b_maths/figures/anim_secante_tangente_pas.png) · à ton rythme dans le notebook du chapitre (cellule 🎞️)*

**1 · Prédire, mesurer l'erreur, corriger**

![Animation : une droite part à plat au milieu d'un nuage de points ; échantillon après échantillon, l'erreur verticale se dessine en rouge et la droite pivote un peu vers le point ; après 20 epochs elle traverse le nuage et la loss est tombée de 4,6 à 0,11](../../chapitres/ch01_introduction/figures/anim_predire_corriger.gif)

*Regarde le trait rouge : c'est l'erreur sur un seul échantillon, et chaque correction ne fait pivoter la droite que d'un peu ; c'est la répétition, epoch après epoch, qui pose la droite sur le nuage. — [version fixe](../../chapitres/ch01_introduction/figures/anim_predire_corriger.png) · [pas à pas](../../chapitres/ch01_introduction/figures/anim_predire_corriger_pas.png) · à ton rythme dans le notebook du chapitre (cellule 🎞️)*

**2 · Le bootstrap**

![Animation : vingt temps de trajet ; à chaque image, un rééchantillon tiré avec remise s'allume (certains points pris deux ou trois fois, d'autres jamais) et sa moyenne tombe dans l'histogramme de droite ; après 200 rééchantillons, l'intervalle qui contient 95 % des moyennes se dessine](../../chapitres/ch02_stats/figures/anim_bootstrap.gif)

*Regarde les points orange : chaque rééchantillon prend certains temps plusieurs fois, d'autres jamais, et sa moyenne tombe dans l'histogramme de droite, bien plus étroit que les données. — [version fixe](../../chapitres/ch02_stats/figures/anim_bootstrap.png) · [pas à pas](../../chapitres/ch02_stats/figures/anim_bootstrap_pas.png) · à ton rythme dans le notebook du chapitre (cellule 🎞️)*

**3 · Le seuil glisse**

![Animation : le seuil glisse de droite à gauche sur deux densités de scores (négatifs en gris, positifs en bleu) ; les quatre aires TP, FP, FN, TN se recolorent, precision et recall changent, et un point orange parcourt la courbe ROC et la courbe precision-recall](../../chapitres/ch03_probabilites/figures/anim_seuil.gif)

*Regarde le point orange parcourir la courbe ROC et la courbe precision-recall pendant que le seuil glisse : une courbe, c'est l'ensemble des seuils. — [version fixe](../../chapitres/ch03_probabilites/figures/anim_seuil.png) · [pas à pas](../../chapitres/ch03_probabilites/figures/anim_seuil_pas.png) · à ton rythme dans le notebook du chapitre (cellule 🎞️)*

**4 · Le mur de Bayes**

![Animation : le mur peint, animé : le mur est partagé en deux selon le prior, chaque moitié est découpée en face et pile selon le biais de la pièce ; le lancer donne face, les zones pile sont grisées, les zones restantes s'étirent pour remplir le mur ; au deuxième puis au troisième lancer, la zone de la pièce truquée envahit le mur](../../chapitres/ch04_bayes/figures/anim_mur_bayes.gif)

*Regarde les deux gestes qui se répètent à chaque lancer : exclure les zones incompatibles avec l'observation, puis renormaliser ; le mur obtenu est le prior du lancer suivant. — [version fixe](../../chapitres/ch04_bayes/figures/anim_mur_bayes.png) · [pas à pas](../../chapitres/ch04_bayes/figures/anim_mur_bayes_pas.png) · à ton rythme dans le notebook du chapitre (cellule 🎞️)*

**5 · Le point selle**

![Animation : une descente de gradient sur la selle x² − y², lâchée un peu au-dessus de la crête : la coordonnée x est multipliée par 0,8 à chaque pas et s'écrase vers le col, la coordonnée y est multipliée par 1,2 et finit par dévaler ; à droite, les deux coordonnées pas à pas en échelle logarithmique](../../chapitres/ch05_courbes/figures/anim_point_selle.gif)

*Regarde le panneau de droite : pendant que x s'écrase vers le col, y grandit du même facteur à chaque pas, puis la bille dévale ; un gradient presque nul n'est pas un minimum. — [version fixe](../../chapitres/ch05_courbes/figures/anim_point_selle.png) · [pas à pas](../../chapitres/ch05_courbes/figures/anim_point_selle_pas.png) · à ton rythme dans le notebook du chapitre (cellule 🎞️)*

**6 · Le code de Huffman**

![Animation : six symboles de probabilités 0,32 à 0,05 dans une file triée ; à chaque étape, les deux groupes les moins probables s'allument, fusionnent en un nœud marqué de leur somme, qui retourne dans la file ; à la fin, les bits 0 et 1 se posent sur les branches et chaque feuille reçoit son mot de code](../../chapitres/ch06_information/figures/anim_huffman.gif)

*Regarde la file du haut : à chaque tour, ses deux cases les moins probables fusionnent en un nœud qui y revient à sa place triée ; les bits ne se posent qu'à la fin. — [version fixe](../../chapitres/ch06_information/figures/anim_huffman.png) · [pas à pas](../../chapitres/ch06_information/figures/anim_huffman_pas.png) · à ton rythme dans le notebook du chapitre (cellule 🎞️)*

## 3. Fiche d'une page : les 20 formules clés

| # | Notion | Formule | Ce qu'il faut savoir dire | Ch. | `mylearn` |
|---|---|---|---|---|---|
| 1 | Moyenne | $\bar{x} = \frac{1}{n} \sum_i x_i$ | sensible aux valeurs extrêmes, contrairement à la médiane | 2 | `stats.mean` |
| 2 | Variance, écart-type | $\sigma^2 = \frac{1}{n - \text{ddof}} \sum_i (x_i - \bar{x})^2$, $\sigma = \sqrt{\sigma^2}$ | ddof = 0 pour NumPy, 1 pour pandas et pour estimer la variance d'une population | 2 | `stats.variance`, `stats.std` |
| 3 | z-score | $z_i = \frac{x_i - \bar{x}}{\sigma}$ | « à combien d'écarts-types de la moyenne » ; colonne par colonne (`axis=0`) | 2 | `stats.zscore` |
| 4 | Corrélation | $r = \frac{\mathrm{Cov}(x, y)}{\sigma_x \sigma_y}$, $\mathrm{Cov} = \frac{1}{n} \sum_i (x_i - \bar{x})(y_i - \bar{y})$ | entre −1 et 1, sans unité, linéaire seulement ; ni causalité ni indépendance | 2 | `stats.correlation` |
| 5 | Intervalle bootstrap | percentiles $50(1 - c)$ et $50(1 + c)$ de la statistique sur $B$ rééchantillons de taille $n$, tirés avec remise | l'incertitude d'une **moyenne** (ou d'un score), pas la dispersion des individus | 2 | `stats.bootstrap_ci` |
| 6 | Probabilité conditionnelle | $P(A \mid B) = \frac{P(A, B)}{P(B)}$ | $P(A \mid B) \ne P(B \mid A)$ en général | 3 | |
| 7 | Règle de Bayes | $P(H \mid O) = \frac{P(O \mid H) \cdot P(H)}{P(O)}$, $P(O) = \sum_j P(O \mid H_j) \cdot P(H_j)$ | le posterior d'aujourd'hui est le prior de demain ; un prior nul reste nul | 4 | `bayes.bayes_posterior`, `bayes.evidence` |
| 8 | Precision | $\frac{TP}{TP + FP}$ | la part des alertes justes ; dépend de la prévalence | 3 | `metrics.precision` |
| 9 | Recall | $\frac{TP}{TP + FN}$ | la part des positifs trouvés ; ne dépend pas de la prévalence | 3 | `metrics.recall` |
| 10 | F1 | $\frac{2 \cdot P \cdot R}{P + R}$ | moyenne harmonique : punit le maillon faible | 3 | `metrics.f1` |
| 11 | AUC | aire sous la courbe ROC (TPR en fonction de FPR $= \frac{FP}{FP + TN}$) | $P(\text{score d'un positif} > \text{score d'un négatif})$ ; 0,5 = hasard ; flatteuse si les positifs sont rares | 3 | `metrics.roc_auc` |
| 12 | Dérivée centrée | $f'(x) \approx \frac{f(x + h) - f(x - h)}{2h}$ | erreur en $h^2$, mais pas de $h$ trop petit : $h \approx 10^{-5}$ | 5 | `calculus.numerical_derivative` |
| 13 | Gradient | $\nabla f = \left(\frac{\partial f}{\partial x_1}, \dots, \frac{\partial f}{\partial x_n}\right)$ | indique la plus forte montée ; nul en un minimum, un maximum **ou** un point selle | 5 | `calculus.numerical_gradient` |
| 14 | Pas de descente | $\mathbf{x} \leftarrow \mathbf{x} - \eta \cdot \nabla f(\mathbf{x})$ | $\eta$ trop petit : lent ; trop grand : oscille ou diverge | 5 | `calculus.gradient_descent` |
| 15 | Entropie | $H(p) = -\sum_i p_i \log_2 p_i$ | surprise moyenne ; de 0 (certain) à $\log_2 n$ (uniforme) ; borne de tout code | 6 | `info.entropy` |
| 16 | Cross-entropy | $H(p, q) = -\sum_i p_i \log_2 q_i \ge H(p)$ | coût de données $p$ envoyées avec le code de $q$ ; infinie si $q_i = 0$ là où $p_i > 0$ | 6 | `info.cross_entropy` |
| 17 | Divergence KL | $\mathrm{KL}(p \parallel q) = \sum_i p_i \log_2 \frac{p_i}{q_i} = H(p, q) - H(p)$ | $\ge 0$, nulle si $q = p$, **pas symétrique** | 6 | `info.kl_divergence` |
| 18 | Perplexité | $e^{\text{loss moyenne en nats}} = 2^{\text{loss en bits}}$ | un nombre de choix équiprobables équivalent ; se compare à tokenizer égal | 6 | `info.perplexity` |
| 19 | Log loss | $-\frac{1}{n} \sum_i \ln \hat p_{i, y_i}$ (binaire : $-\frac{1}{n} \sum_i [y_i \ln \hat p_i + (1 - y_i) \ln (1 - \hat p_i)]$) | la cross-entropy d'un classifieur, en nats ; punit les erreurs sûres d'elles | 6 | `info.log_loss` |
| 20 | Score de Brier | $\frac{1}{n} \sum_i (\hat p_i - y_i)^2$ | erreur quadratique des probabilités ; avec le diagramme de fiabilité, juge la calibration | 3 | `metrics.brier_score` |

## 4. Les pièges de la partie

| Piège | Comment il se voit | Le réflexe |
|---|---|---|
| **ddof selon les bibliothèques** | `np.std` divise par $n$, `pandas.Series.std` par $n - 1$ : 0,82 contre 1 sur les valeurs 1, 2, 3 | dire et fixer le ddof (`ddof=0` ou `ddof=1`), y compris dans un z-score |
| **Matrice de confusion à l'envers** | dans scikit-learn, lignes = vérité, colonnes = prédiction, ordre `[0, 1]` : `[[TN, FP], [FN, TP]]` | lire les axes avant de calculer ; `labels=[neg, pos]` pour fixer l'ordre |
| **Accuracy sur des classes rares** | 99 % d'accuracy avec 1 % de cas positifs : le score du modèle qui répond toujours « non » | comparer au modèle trivial ; regarder recall, precision, courbe PR |
| **Oubli de la prévalence** | un test sensible à 99 % et spécifique à 95 % n'a qu'une precision de 0,17 quand 1 % des gens sont malades | règle de Bayes, ou matrice de confusion sur une population entière (3.7) |
| **Underflow des produits de probabilités** | le produit de 200 probabilités de 0,01 vaut 0 en `float64` | additionner des log-probabilités ; normaliser avec log-sum-exp |
| **Cross-entropy infinie sans lissage** | une issue observée à laquelle le modèle donne 0 coûte $+\infty$ | lisser le **modèle** (Laplace), jamais les données (6.17) |
| **Pas $h$ trop petit** | en dessous du meilleur pas (vers $10^{-5}$ en différence centrée, $10^{-8}$ en différence avant), la dérivée numérique devient plus fausse, pas plus juste | $h \approx 10^{-5}$ en différence centrée (5.12) |
| **Gradient nul ≠ minimum** | une descente partie exactement sur le bon axe d'un point selle s'y arrête | regarder la courbure dans plusieurs directions (5.5, 5.20) |
| **Sens de la KL** | $\mathrm{KL}(p \parallel q) \ne \mathrm{KL}(q \parallel p)$ | dire quelle distribution pondère : celle de gauche |

## 5. Qui sert à quoi plus tard

| Module (chapitre) | Ce que tu y as écrit | Où il revient |
|---|---|---|
| `stats` (ch. 2) | moyenne, variance, z-score, covariance, tirages, bootstrap | standardiser des features (ch. 7, 12) ; covariance et PCA (ch. 12) ; bootstrap des estimateurs et bagging (ch. 9, 14) ; intervalles de confiance des scores (ch. 26, B6 à B8) |
| `metrics` (ch. 3) | matrice de confusion, precision, recall, F1, ROC, PR, calibration | partout où l'on juge un classifieur (ch. 7, 8, 10, 13, 15, 20, 21, 23) ; ROC-AUC (ch. 15, 25) ; calibration et équité (B6) |
| `bayes` (ch. 4) | évidence, posterior, boucle posterior-prior | classification par probabilités (ch. 7) ; boucle posterior-prior (ch. 9, 11) ; Naïve Bayes et log-sum-exp (ch. 13) |
| `calculus` (ch. 5) | dérivée et gradient numériques, descente de gradient | l'entraînement de tous les modèles à paramètres (ch. 8, 9, 12 à 14) ; vérifier la rétropropagation (ch. 16, 18) ; optimiseurs (ch. 19) |
| `info` (ch. 6) | entropie, cross-entropy, KL, Huffman, perplexité, log loss | l'entropie des arbres de décision (ch. 13) ; la cross-entropy, loss des classifieurs et des réseaux (ch. 9, 17, 18, 22, 23) ; la KL du VAE (ch. 25) ; la perplexité des modèles de langage (ch. 22, 28, B2 à B4) ; la KL du RLHF (B8) |

## 6. Vocabulaire à maîtriser à l'oral

Dis chaque définition à voix haute, avec un exemple, **avant** d'ouvrir la réponse.

<details><summary><b>Échantillon</b></summary>Un exemple du dataset (une ligne : un manchot, une image, une transaction). Le mot désigne aussi un sous-ensemble tiré d'une population, dont on calcule des statistiques.</details>
<details><summary><b>Feature</b></summary>Une caractéristique mesurée sur chaque échantillon, une entrée du modèle (la longueur du bec, un pixel, le montant d'une transaction).</details>
<details><summary><b>Label</b></summary>La réponse attendue pour un échantillon (l'espèce, le chiffre, « fraude » ou non) : ce que le modèle apprend à prédire en apprentissage supervisé.</details>
<details><summary><b>Loss</b></summary>Le nombre qui mesure l'erreur du modèle sur les données d'entraînement, et que l'entraînement fait baisser (une cross-entropy pour un classifieur).</details>
<details><summary><b>Learning rate</b></summary>La taille des pas de la descente de gradient, $\eta$ : trop petit, l'entraînement est lent ; trop grand, il oscille ou diverge.</details>
<details><summary><b>Généralisation</b></summary>La capacité d'un modèle à bien prédire sur des données qu'il n'a jamais vues ; on la mesure sur un jeu de test tenu à part.</details>
<details><summary><b>i.i.d.</b></summary>« Indépendants et identiquement distribués » : chaque échantillon est tiré de la même loi, sans dépendre des autres. Hypothèse de la plupart des méthodes (fausse pour les lettres d'un texte ou une série temporelle).</details>
<details><summary><b>Prior</b></summary>La probabilité qu'on donne à une hypothèse avant de voir les nouvelles données ; un prior nul ne peut plus jamais remonter.</details>
<details><summary><b>Posterior</b></summary>La probabilité de l'hypothèse après les données : prior × vraisemblance, divisé par l'évidence ; il devient le prior de l'observation suivante.</details>
<details><summary><b>Gradient</b></summary>Le vecteur des dérivées partielles d'une fonction : il pointe vers la plus forte montée, et la descente de gradient avance dans la direction opposée.</details>
<details><summary><b>Entropie</b></summary>La surprise moyenne d'une source, en bits : 0 si l'issue est certaine, $\log_2 n$ si les $n$ issues sont équiprobables ; une borne inférieure du nombre moyen de bits par symbole de tout code sans perte.</details>

## Mode d'emploi (≈ 90 minutes)

1. **15 min** : redessine la carte à trous de la section 1, de mémoire, en remplissant les douze blancs, puis compare avec la carte complète.
2. **10 min** : le film de la partie (section 2) ; pour chaque animation, dis à voix haute ce qu'elle montre avant de lire la légende.
3. **25 min** : cache les colonnes « Formule » et « Ce qu'il faut savoir dire » de la section 3 ; pour chaque notion, réécris la formule et invente un exemple chiffré.
4. **15 min** : pour chaque piège de la section 4, retrouve l'exercice où tu l'as rencontré.
5. **10 min** : le vocabulaire de la section 6, à voix haute.
6. **15 min** : le paquet de synthèse, des cartes qui relient les chapitres (`flashcards_synthese.csv`, importé par `python tools/export_flashcards.py --checkpoint 1`, avec les cartes clés des chapitres 1 à 6), puis les flashcards en retard.

**Le poster de la partie** : une fois cette révision faite, imprime [le poster de la partie](../../annexes/posters/partie_1.svg) (une page A4 : les formules, cinq schémas clés et tes fonctions `mylearn`, [mode d'emploi](../../annexes/posters/README.md)) et garde-le sous les yeux jusqu'à l'examen blanc.

Ensuite : l'examen blanc (`01_examen_sujet.md`), en conditions réelles, puis le mini-projet (`projets/partie_1_detecteur_langue/`).
