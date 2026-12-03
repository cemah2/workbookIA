# Checkpoint II · Synthèse de la partie II — Concepts

> Une page à revoir avant l'examen blanc, puis avant la partie III. Compte environ 90 minutes : redessine d'abord la carte mentale, de mémoire, regarde le film de la partie, récite les formules en cachant les colonnes de droite, puis relis les pièges et dis le vocabulaire à voix haute (mode d'emploi en fin de page).

**Les cinq chapitres en une phrase chacun**

7. **Classification** : un classifieur découpe l'espace des features en régions ; on combine des classifieurs binaires (un-contre-tous, un-contre-un), on regroupe sans labels avec k-means, et l'on se méfie de la grande dimension, où les données deviennent rares.
8. **Entraînement et test** : on ne juge un modèle que sur des données qu'il n'a jamais vues ; la validation (ou la validation croisée) sert à choisir, le test à mesurer une seule fois, et toute fuite rend le score trop beau.
9. **Overfitting et underfitting** : l'écart entre entraînement et validation signale l'overfitting, leur niveau commun l'underfitting ; on règle la capacité par la forme du modèle, la régularisation (Ridge, Lasso) et l'early stopping, en raisonnant en biais et variance.
10. **Neurones** : un perceptron calcule une somme pondérée, ajoute un biais et compare à 0 ; sa règle d'apprentissage converge sur des données linéairement séparables, et un seul neurone ne calcule pas XOR.
11. **Apprentissage et raisonnement** : apprendre, c'est représenter, évaluer et optimiser ; l'entraînement est une induction, jamais certaine, et l'agent d'un bandit apprend de ses récompenses en arbitrant entre exploration et exploitation.

## 1. Carte mentale

Commence par la carte à trous : redessine-la sur papier, de mémoire, en remplissant les douze blancs, puis ouvre la carte complète, repliée en dessous, pour comparer.

![La carte de la partie II à trous : les huit blocs et leurs flèches, douze blancs numérotés de (1) à (12)](figures/carte_a_trous.png)

*À regarder : les flèches sans blanc ; chacune se justifie par un exemple, et c'est cet exemple qu'il faut savoir dire.*

<details><summary><b>La carte complète</b> : ne l'ouvre qu'une fois les douze blancs remplis</summary>

![Schéma : Carte mentale (carte Mermaid rendue en image)](figures/mermaid_carte_mentale.png)

<details><summary>Source Mermaid du schéma (GitHub la dessine aussi)</summary>

```mermaid
flowchart TD
  C["Classer (ch. 7)<br/>frontières et seuil<br/>un-contre-tous, un-contre-un<br/>centroïde le plus proche"]
  R["Regrouper sans labels (ch. 7)<br/>k-means : Lloyd, k-means++<br/>inertie, silhouette, HDBSCAN"]
  D["La dimension (ch. 7)<br/>densité n / bᵈ, distances<br/>structure des vraies données"]
  P["Évaluer honnêtement (ch. 8)<br/>entraînement, validation, test<br/>k-fold, stratification, fuites"]
  O["Overfitting et underfitting (ch. 9)<br/>courbes, early stopping<br/>Ridge, Lasso, biais² + variance + bruit"]
  N["Le neurone (ch. 10)<br/>poids, biais, seuil<br/>règle du perceptron, XOR"]
  L["Raisonner (ch. 11)<br/>déduction, induction, sophismes<br/>conditionnement opérant"]
  B["Bandits (ch. 11)<br/>ε-greedy, UCB, Thompson<br/>regret"]
  C --> R --> D
  D -->|"trop de features pour trop peu d'exemples"| O
  C -->|"juger un classifieur sans tricher"| P
  P -->|"la validation mesure l'écart"| O
  N -->|"apprendre des poids : les mêmes risques d'overfitting"| O
  N -->|"une frontière linéaire, comme au ch. 7"| C
  L -->|"l'entraînement est une induction"| P
  L -->|"la loi de l'effet"| B
  P -.->|"k, λ, le seuil : choisis sur la validation"| R
```

</details>

</details>

Redessine-la de mémoire, puis compare : chaque flèche doit pouvoir se justifier par un exemple (« trop de features pour trop peu d'exemples : 5 000 gènes mesurés pour 300 patients, le phénomène de Hughes »).

Enfin, la partie en une image : une seule question, généraliser, et ce que chaque chapitre y apporte.

![La partie II en une image : « généraliser, bien prédire sur des données jamais vues » au centre, et cinq branches, une par chapitre (classer et regrouper, évaluer honnêtement, régler la capacité, le neurone, raisonner), chacune avec trois notions et la phrase qui la relie au centre](figures/carte_generaliser.png)

*À regarder : les phrases sur les branches ; chacune dit comment son chapitre sert la même question.*

## 2. Le film de la partie

Huit animations des chapitres 7 à 11, à regarder dans l'ordre. Avant de lire la légende, dis à voix haute ce que montre chacune : si tu sais la raconter en deux phrases, la notion tient.

**7 · L'algorithme de Lloyd**

![Animation : l'algorithme de Lloyd sur trois groupes, demi-étape par demi-étape : les points changent de couleur à l'affectation, les centres glissent vers la moyenne de leurs points à la mise à jour, et l'inertie J, tracée à droite, descend de 1 333 à 128 sans jamais remonter](../../chapitres/ch07_classification/figures/anim_lloyd.gif)

*Regarde les deux temps de chaque itération : les couleurs changent, puis les centres glissent vers la moyenne de leurs points, et l'inertie J ne remonte jamais. — [version fixe](../../chapitres/ch07_classification/figures/anim_lloyd.png) · [pas à pas](../../chapitres/ch07_classification/figures/anim_lloyd_pas.png) · à ton rythme dans le notebook du chapitre (cellule 🎞️)*

**8 · Une k-fold, mélangée puis stratifiée**

![Animation : deux panneaux, 20 exemples (15 ronds, 5 triangles) et 5 folds : à chaque tour, une ligne s'ajoute où 4 exemples orange valident un modèle neuf entraîné sur les 16 bleus ; à gauche, une k-fold mélangée donne 0 ou 2 triangles selon le fold ; à droite, une k-fold stratifiée met exactement un triangle dans chaque fold](../../chapitres/ch08_train_test/figures/anim_folds.gif)

*Regarde le fold orange glisser d'un tour à l'autre, puis compte les ▲ en bout de ligne : de 0 à 2 dans la k-fold mélangée, un partout dans la stratifiée. — [version fixe](../../chapitres/ch08_train_test/figures/anim_folds.png) · [pas à pas](../../chapitres/ch08_train_test/figures/anim_folds_pas.png) · à ton rythme dans le notebook du chapitre (cellule 🎞️)*

**8 · Le test par permutation**

![Animation : test par permutation sur 20 désaccords (B en gagne 15, A en gagne 5) : à chaque image, une permutation échange au hasard les réponses de A et de B sur certains désaccords ; l'histogramme des écarts obtenus se construit, les permutations aussi extrêmes que l'écart observé de 10 sont en orange, et la p-valeur se stabilise vers 0,04](../../chapitres/ch08_train_test/figures/anim_permutation.gif)

*Regarde l'histogramme se remplir : les barres orange, au moins aussi extrêmes que l'écart observé, ne pèsent qu'environ 4 % des permutations ; c'est la p-valeur. — [version fixe](../../chapitres/ch08_train_test/figures/anim_permutation.png) · [pas à pas](../../chapitres/ch08_train_test/figures/anim_permutation_pas.png) · à ton rythme dans le notebook du chapitre (cellule 🎞️)*

**9 · L'early stopping**

![Animation : les courbes d'entraînement et de validation se tracent epoch par epoch ; un repère se pose sur la meilleure validation, une jauge de patience de 20 cases se remplit, l'arrêt tombe à l'epoch 56 et les poids de l'epoch 36 sont gardés, marqués d'un cadenas ; en pointillés, ce qui se serait passé jusqu'à l'epoch 150](../../chapitres/ch09_overfitting/figures/anim_early_stopping.gif)

*Regarde la jauge de patience : elle se vide à chaque record de la validation ; pleine, on s'arrête et l'on revient aux poids du record, pas à ceux de l'arrêt. — [version fixe](../../chapitres/ch09_overfitting/figures/anim_early_stopping.png) · [pas à pas](../../chapitres/ch09_overfitting/figures/anim_early_stopping_pas.png) · à ton rythme dans le notebook du chapitre (cellule 🎞️)*

**9 · Beaucoup de datasets : biais et variance**

![Animation : deux panneaux, une forte et une minuscule pénalité sur des polynômes de degré 9 : à chaque image un nouveau jeu de 20 points bruités d'un sinus apparaît en gris et sa courbe ajustée rejoint le faisceau orange ; à la fin, le modèle moyen en bleu face à la courbe idéale en pointillés, avec le biais² et la variance sous chaque panneau](../../chapitres/ch09_overfitting/figures/anim_beaucoup_datasets.gif)

*Regarde les deux faisceaux : à gauche, serré mais loin de la courbe idéale (du biais) ; à droite, large mais centré sur elle (de la variance). — [version fixe](../../chapitres/ch09_overfitting/figures/anim_beaucoup_datasets.png) · [pas à pas](../../chapitres/ch09_overfitting/figures/anim_beaucoup_datasets_pas.png) · à ton rythme dans le notebook du chapitre (cellule 🎞️)*

**10 · Le perceptron apprend**

![Animation : le perceptron apprend sur douze points, mise à jour par mise à jour : un point mal classé est entouré, son vecteur, multiplié par son label, s'ajoute aux poids (à droite, dans le plan des poids), et la frontière tourne vers lui ; après 13 mises à jour, l'epoch 6 se passe sans erreur](../../chapitres/ch10_neurones/figures/anim_perceptron.gif)

*Regarde chaque erreur : le point raté, multiplié par son label, s'ajoute au vecteur des poids, et la frontière pivote vers lui jusqu'à une epoch sans erreur. — [version fixe](../../chapitres/ch10_neurones/figures/anim_perceptron.png) · [pas à pas](../../chapitres/ch10_neurones/figures/anim_perceptron_pas.png) · à ton rythme dans le notebook du chapitre (cellule 🎞️)*

**10 · Le perceptron face au XOR**

![Animation : la même règle sur douze points tirés autour des quatre coins d'un XOR : la frontière tourne d'une mise à jour à l'autre, et à droite les erreurs comptées à la fin de chaque epoch ne descendent jamais à zéro](../../chapitres/ch10_neurones/figures/anim_perceptron_xor.gif)

*Regarde les barres de droite : quatre à sept erreurs à la fin de chaque epoch, jamais zéro, pendant que la frontière tourne sans fin ; aucune droite ne sépare ces points. — [version fixe](../../chapitres/ch10_neurones/figures/anim_perceptron_xor.png) · [pas à pas](../../chapitres/ch10_neurones/figures/anim_perceptron_xor_pas.png) · à ton rythme dans le notebook du chapitre (cellule 🎞️)*

**11 · L'échantillonnage de Thompson**

![Animation : échantillonnage de Thompson sur trois bras de Bernoulli, pas après pas : les trois lois Beta se redessinent, un tirage par bras apparaît en tirets, le plus grand est joué, la récompense s'affiche, et la loi du bras joué se resserre ; à droite, les tirages de chaque bras ; après 200 pas, le meilleur bras a été joué 185 fois et sa loi est un pic étroit autour de sa vraie valeur](../../chapitres/ch11_raisonnement/figures/anim_thompson.gif)

*Regarde les deux mauvais bras : après quelques échecs, leur loi glisse vers la gauche et leur tirage ne gagne presque plus, pendant que la loi du meilleur bras se resserre en pic. — [version fixe](../../chapitres/ch11_raisonnement/figures/anim_thompson.png) · [pas à pas](../../chapitres/ch11_raisonnement/figures/anim_thompson_pas.png) · à ton rythme dans le notebook du chapitre (cellule 🎞️)*

## 3. Fiche d'une page : les 22 formules clés

| # | Notion | Formule | Ce qu'il faut savoir dire | Ch. | `mylearn` |
|---|---|---|---|---|---|
| 1 | Seuil de coût minimal | $t^\ast = \frac{C_{FP}}{C_{FP} + C_{FN}}$ | 0,5 seulement si les deux erreurs coûtent autant ; il suppose des probabilités calibrées | 7 | |
| 2 | Nombre de classifieurs | $N_{\text{OvR}} = K$, $N_{\text{OvO}} = \frac{K(K-1)}{2}$ | l'un-contre-un fait beaucoup de petits modèles ; une règle d'égalité se documente | 7 | `multiclass.OneVsRestClassifier`, `OneVsOneClassifier` |
| 3 | Centroïde le plus proche | $\hat{y} = \arg\min_k \lVert \mathbf{x} - \boldsymbol\mu_k \rVert^2$ | frontières : des morceaux de médiatrices | 7 | `cluster.NearestCentroid` |
| 4 | Inertie | $J = \sum_i \lVert \mathbf x_i - \boldsymbol\mu_{c_i} \rVert^2$ | ni l'affectation ni la mise à jour ne la font monter ; minimum local | 7 | `cluster.KMeans` (`inertia_`) |
| 5 | k-means++ | $P(\mathbf{x}) = \frac{D(\mathbf{x})^2}{\sum_{\mathbf{x}'} D(\mathbf{x}')^2}$ | les centres de départ s'écartent les uns des autres | 7 | `cluster.kmeans_plusplus` |
| 6 | Silhouette | $s(i) = \frac{b(i) - a(i)}{\max(a(i), b(i))} \in [-1, 1]$ | négative : le point serait mieux dans le cluster voisin | 7 | `cluster.silhouette_samples`, `silhouette_score` |
| 7 | Densité d'échantillons | $\rho = \frac{n}{b^d}$, donc $n = \rho \cdot b^d$ | un nombre moyen par case, pas une probabilité | 7 | |
| 8 | Grande dimension | écorce : $1 - (1 - \varepsilon)^d$ du volume d'une boule dans sa peau d'épaisseur $\varepsilon$ ; distances qui se ressemblent | au-delà de la 3D, calculer plutôt que dessiner | 7 | |
| 9 | Tailles des jeux | $n_{\text{test}} = \lceil t \cdot n \rceil$ ; les $n \bmod k$ premiers folds ont un exemple de plus | mélanger avant de découper, stratifier si les classes sont déséquilibrées | 8 | `model_selection.train_test_split`, `kfold_indices`, `stratified_kfold_indices` |
| 10 | Erreur type d'une accuracy | $\mathrm{SE} = \sqrt{\frac{\hat{p}(1 - \hat{p})}{n}}$, intervalle $\hat{p} \pm 1{,}96\ \mathrm{SE}$ | diviser l'incertitude par 2 demande un test 4 fois plus grand | 8 | |
| 11 | Optimisme de la sélection | $P(\max_j S_j \ge s) = 1 - \big(1 - P(S \ge s)\big)^K$ | plus on essaie de réglages, plus le meilleur score de validation flatte | 8 | |
| 12 | Validation croisée | $\bar{s} = \frac{1}{k}\sum_j s_j$ et leur dispersion $\sigma_s$ | un modèle **cloné** par tour ; $\sigma_s/\sqrt{k}$ n'est pas une erreur type | 8 | `model_selection.clone`, `cross_val_score` |
| 13 | Erreurs d'une régression | $\mathrm{MSE} = \frac{1}{n}\sum_i (y_i - \hat y_i)^2$, $\mathrm{RMSE} = \sqrt{\mathrm{MSE}}$, $\mathrm{MAE} = \frac{1}{n}\sum_i \lvert y_i - \hat y_i \rvert$ | la MSE punit les grosses erreurs, la MAE résiste aux points aberrants | 9 | `linear.mean_squared_error`, `mean_absolute_error` |
| 14 | $R^2$ | $1 - \frac{\sum_i (y_i - \hat y_i)^2}{\sum_i (y_i - \bar{y})^2}$ | 0 : pas mieux que la moyenne ; négatif sur des données nouvelles mal prédites | 8, 9 | `linear.r2_score` |
| 15 | Moindres carrés | $a = \frac{S_{xy}}{S_{xx}}$ avec $S_{xx} = \sum_i (x_i - \bar{x})^2$ et $S_{xy} = \sum_i (x_i - \bar{x})(y_i - \bar{y})$, $b = \bar{y} - a \cdot \bar{x}$ ; en général $\mathbf X_c^\top\mathbf X_c\mathbf{w} = \mathbf X_c^\top\mathbf y_c$, puis $b = \bar{y} - \bar{\mathbf{x}} \cdot \mathbf{w}$ | `np.linalg.lstsq`, jamais l'inverse ; norme minimale s'il y a une infinité de solutions | 9 | `linear.LinearRegression` |
| 16 | Ridge | $(\mathbf X_c^\top\mathbf X_c + \lambda \cdot \mathbf{I})\mathbf{w} = \mathbf X_c^\top\mathbf y_c$ ; en 1D, sans ordonnée (9.3), $w^\ast = \frac{\sum_i x_i y_i}{\sum_i x_i^2 + \lambda}$ ; avec une ordonnée non pénalisée, $w^\ast = \frac{S_{xy}}{S_{xx} + \lambda}$ ($\lambda$ : l'`alpha` du code) | rétrécit, en général sans annuler ; ordonnée non pénalisée ; features standardisées | 9 | `linear.Ridge` |
| 17 | Seuillage doux (Lasso) | $S(z, \gamma) = \operatorname{signe}(z)\max(\lvert z \rvert - \gamma, 0)$ | des poids exactement nuls : une sélection de features | 9 | `linear.soft_threshold`, `Lasso` |
| 18 | Biais et variance | $\mathbb{E}[(y - \hat f_D(x))^2] = (\bar{f} - f)^2 + \mathbb{E}[(\hat f_D - \bar{f})^2] + \sigma^2$ | des propriétés d'une **famille** de modèles ; le bruit est un plancher | 9 | `linear.bias_variance_decomposition` |
| 19 | Perceptron | $\hat{y} = +1$ si $\mathbf{w}\cdot\mathbf{x} + b > 0$, sinon $-1$ | une frontière linéaire ; une somme nulle donne $-1$ | 10 | `perceptron.sign_step`, `neuron_forward` |
| 20 | Règle du perceptron | si $y(\mathbf{w}\cdot\mathbf{x} + b) \le 0$ : $\mathbf{w} \mathrel{+}= \eta \cdot y \cdot \mathbf{x}$, $b \mathrel{+}= \eta \cdot y$ ; au plus $(R/\gamma)^2$ corrections | converge seulement sur des données linéairement séparables | 10 | `perceptron.Perceptron` |
| 21 | Moyenne incrémentale | $Q \leftarrow Q + \frac{1}{n}(R - Q)$ ; pas constant $\alpha$ : oubli exponentiel | aucune somme à garder en mémoire | 11 | `bandit.incremental_update` |
| 22 | Explorer | ε-greedy : le meilleur bras avec $1 - \varepsilon + \frac{\varepsilon}{K}$ ; UCB : $\arg\max_a Q(a) + c\sqrt{\frac{\ln t}{N(a)}}$ ; Thompson : $\mathrm{Beta}(1 + s, 1 + f)$ ; regret $\sum_t (q_\ast - q_\ast(A_t))$ | ε-greedy a un regret linéaire, UCB1 et Thompson un regret en $\ln T$ | 11 | `bandit.epsilon_greedy_action`, `ucb_action`, `thompson_action`, `run_bandit` |

## 4. L'arbre de diagnostic (ch. 9)

Devant un modèle décevant, trois questions, **dans cet ordre**, avant de demander plus de données ou un modèle plus gros :

![L'arbre de diagnostic en trois questions : les données et le protocole sont-ils sains (sinon, les réparer) ; l'erreur d'entraînement est-elle haute face à une référence (si oui, underfitting) ; l'écart entre validation et entraînement est-il grand (si oui, overfitting ; sinon, bon compromis)](../../chapitres/ch09_overfitting/figures/arbre_diagnostic.png)

*À regarder : la première question n'est pas un score ; une fuite ou des labels faux faussent tous les chiffres qui suivent, et c'est le **niveau** de l'erreur d'entraînement, face à une référence, qui dit l'underfitting.*

1. **Données et protocole sains ?** Une fuite (ch. 8), des labels faux, un test déjà consulté : réparer d'abord, aucun score n'a de sens avant.
2. **Erreur d'entraînement haute face à une référence** (un humain, un modèle simple, le bruit) ? Underfitting : plus de capacité, de meilleures features, moins de régularisation, entraîner plus longtemps. Plus de données n'y change rien.
3. **Écart validation − entraînement grand, et qui se creuse ?** Overfitting : plus de données, plus de régularisation (Ridge, Lasso), un modèle plus simple, l'early stopping. Sinon : bon compromis, évaluer **une** fois sur le test.

Cache la figure et récite les trois questions dans l'ordre, puis le remède de chaque feuille : c'est la charpente de la réponse attendue à CP2.12 (« comment savez-vous que votre modèle ne surapprend pas ? »). Le même arbre est une carte du paquet de flashcards du ch. 9, cases vides à remplir.

## 5. Les pièges de la partie

| Piège | Comment il se voit | Le réflexe |
|---|---|---|
| **k-means sur des features brutes** | la masse en grammes écrase la longueur en millimètres | standardiser d'abord, avec les statistiques de l'entraînement |
| **Choisir $k$ à l'inertie la plus basse** | « $k = n$ donne une inertie nulle » | coude, silhouette, besoin métier, ou validation croisée du modèle qui utilise les clusters |
| **Raisonner en 3D sur 30 features** | « le plus proche voisin est forcément proche » | calculer ou simuler (densité, distances) |
| **Prétraiter avant de découper** | une standardisation, une imputation ou une sélection de features calculées sur toutes les données | tout ce qui apprend des données se refait dans chaque tour, sur l'entraînement seul |
| **Choisir sur le test** | « le test donne 0,81 ; j'ajoute une feature et je reteste » | choisir sur la validation, tester une fois |
| **Annoncer le meilleur score de validation** | 0,92 en validation croisée, 0,85 au test | le score du réglage retenu se mesure sur le test |
| **Diviser $\sigma_s$ par $\sqrt{k}$** | une incertitude trop petite | les folds ne sont pas indépendants : le dire, ou comparer sur les mêmes exemples |
| **Plus de données contre l'underfitting** | deux courbes d'apprentissage plates et hautes | plus de capacité, de meilleures features, moins de régularisation |
| **Juger l'underfitting sur le seul écart** | « train et validation sont proches, tout va bien » | regarder aussi le niveau, face à une référence |
| **Un même `alpha` partout** | `Ridge` somme les carrés, `Lasso` les divise par $2n$, `C` est l'inverse d'une force | lire la documentation, balayer une grille logarithmique |
| **Le perceptron mal codé** | `np.sign` (0 en 0), un test `y * z < 0`, des labels 0/1 | `np.where(z > 0, 1, -1)`, `y * z <= 0`, des labels −1/+1 |
| **Les ex aequo d'un bandit** | `np.argmax` joue toujours le premier bras | tirer au hasard parmi les maxima ; l'exploration inclut le meilleur bras |
| **Juger un raisonnement à sa conclusion** | « la conclusion est vraie, donc l'argument tient » | la validité est une affaire de forme ; une induction n'est jamais certaine |

## 6. Qui sert à quoi plus tard

| Module (chapitre) | Ce que tu y as écrit | Où il revient |
|---|---|---|
| `cluster` (ch. 7) | distances au carré vectorisées, centroïde le plus proche, k-means et k-means++, silhouette | le mini-projet MP2 (zones géographiques) ; le kNN, qui n'est pas k-means, au ch. 13 ; `KMeans` et la silhouette de scikit-learn au ch. 15 |
| `multiclass` (ch. 7) | un-contre-tous et un-contre-un autour de n'importe quel classifieur binaire | les perceptrons en un-contre-tous (ch. 10) ; les SVM et les classifieurs binaires du ch. 13 |
| `model_selection` (ch. 8) | `train_test_split`, k-fold simple et stratifiée, `clone`, `cross_val_score` | la préparation sans fuite (ch. 12), le bagging, qui clone un modèle par rééchantillon (ch. 14), les pipelines et la recherche d'hyperparamètres de scikit-learn (ch. 15), le mini-projet MP2 |
| `linear` (ch. 9) | features polynomiales, moindres carrés, Ridge, Lasso, biais et variance | Ridge et ses cousins de scikit-learn, comme `RidgeClassifier` (ch. 13 et 15) ; la réduction de variance du bagging, mesurée (ch. 14) ; la pénalité L2 et l'early stopping des réseaux (ch. 20) ; le mini-projet MP2 |
| `perceptron` (ch. 10) | le seuil, l'astuce du biais, un neurone sur tout un batch, la règle du perceptron | le perceptron multicouche (ch. 16), les fonctions d'activation (ch. 17), la rétropropagation (ch. 18) |
| `bandit` (ch. 11) | estimations incrémentales, ε-greedy, UCB, Thompson, la boucle d'un agent | le Q-learning du ch. 26 réutilise `epsilon_greedy_action` et la mise à jour `incremental_update` vers une cible |

## 7. Vocabulaire à maîtriser à l'oral

Dis chaque définition à voix haute, avec un exemple, **avant** d'ouvrir la réponse.

<details><summary><b>Frontière de décision</b></summary>La limite entre deux régions de l'espace des features où le classifieur prédit des classes différentes : une droite pour un perceptron à deux entrées, un morceau de médiatrice pour le centroïde le plus proche.</details>
<details><summary><b>Un-contre-tous, un-contre-un</b></summary>Deux façons de traiter K classes avec des classifieurs binaires : K modèles « la classe k contre les autres » et le plus grand score ; ou K(K − 1)/2 duels et le plus de voix.</details>
<details><summary><b>Inertie, silhouette</b></summary>L'inertie somme les carrés des distances de chaque point à son centre : la meilleure inertie possible baisse toujours quand k augmente, elle ne suffit donc pas à choisir k. La silhouette compare, pour chaque point, sa distance moyenne à son cluster et au cluster voisin : elle juge la séparation des clusters.</details>
<details><summary><b>Malédiction de la dimension</b></summary>Quand le nombre de features grandit, la densité d'échantillons s'effondre (n / bᵈ) et les distances se ressemblent : à nombre d'exemples fixé, trop de features dégradent le modèle (phénomène de Hughes).</details>
<details><summary><b>Fuite de données</b></summary>Le modèle, ou les choix qui l'ont construit, profitent d'une information qu'ils n'auraient pas en usage réel, le plus souvent venue du test ou des folds de validation : le score devient trop beau.</details>
<details><summary><b>Validation croisée</b></summary>Les données d'entraînement coupées en k folds ; chaque fold sert une fois de validation à un modèle neuf entraîné sur les autres ; on rapporte la moyenne des k scores et leur dispersion. Elle remplace le jeu de validation, pas le test.</details>
<details><summary><b>Hyperparamètre</b></summary>Un réglage fixé avant l'entraînement (le degré, λ, k, le nombre d'epochs) : il se choisit sur la validation, jamais sur le test.</details>
<details><summary><b>Biais, variance</b></summary>Le biais compare le modèle moyen (la moyenne des modèles d'une famille, entraînés sur beaucoup de datasets) à la vraie courbe ; la variance mesure la dispersion des modèles autour de ce modèle moyen. Erreur attendue = biais² + variance + bruit.</details>
<details><summary><b>Régularisation</b></summary>Une préférence pour les modèles simples, ajoutée à l'objectif (pénalités L2 ou L1) ou à l'entraînement (early stopping, dropout) ; sa force est un hyperparamètre.</details>
<details><summary><b>Early stopping</b></summary>Arrêter l'entraînement quand la loss de validation ne s'améliore plus depuis « patience » epochs, et recharger les poids de la dernière amélioration.</details>
<details><summary><b>Séparabilité linéaire</b></summary>Deux classes sont linéairement séparables si un hyperplan les sépare sans erreur ; c'est la condition pour que la règle du perceptron converge (XOR ne l'est pas).</details>
<details><summary><b>Valide, solide</b></summary>Un raisonnement est valide si sa conclusion découle de la forme de ses prémisses ; solide s'il est valide et que ses prémisses sont vraies : seule la solidité garantit la conclusion.</details>
<details><summary><b>Induction</b></summary>Conclure au-delà des cas observés (un modèle qui généralise) : la conclusion n'est que probable, et une seule observation peut la renverser.</details>
<details><summary><b>Exploration, exploitation, regret</b></summary>Exploiter, c'est jouer ce qui semble le meilleur ; explorer, essayer ce qu'on connaît mal. Le regret cumule ce qu'on a perdu, en espérance, à ne pas jouer le meilleur bras.</details>

## Mode d'emploi (≈ 90 minutes)

1. **15 min** : remplis de mémoire les douze blancs de la carte à trous (section 1), compare avec la carte complète, puis redessine la carte image (le centre et ses cinq branches).
2. **10 min** : le film de la partie (section 2) ; pour chaque animation, dis à voix haute ce qu'elle montre avant de lire la légende.
3. **25 min** : cache les colonnes « Formule » et « Ce qu'il faut savoir dire » de la section 3 ; pour chaque notion, réécris la formule et invente un exemple chiffré.
4. **15 min** : redessine l'arbre de diagnostic de la section 4, de mémoire ; puis, pour chaque piège de la section 5, retrouve l'exercice où tu l'as rencontré.
5. **10 min** : le vocabulaire de la section 7, à voix haute.
6. **15 min** : le paquet de synthèse, des cartes qui relient les chapitres (`flashcards_synthese.csv`, importé par `python tools/export_flashcards.py --checkpoint 2`, avec les cartes clés des chapitres 7 à 11, dont l'arbre de diagnostic), puis les flashcards en retard.

**Le poster de la partie** : une fois cette révision faite, imprime [le poster de la partie](../../annexes/posters/partie_2.svg) (une page A4 : les formules, cinq schémas clés et tes fonctions `mylearn`, [mode d'emploi](../../annexes/posters/README.md)) et garde-le sous les yeux jusqu'à l'examen blanc.

Ensuite : l'examen blanc (`01_examen_sujet.md`), en conditions réelles, puis le mini-projet (`projets/partie_2_california_validation/`).
