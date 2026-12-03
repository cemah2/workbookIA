# 22 · Réseaux récurrents (RNN, LSTM, GRU) — fiche de cours

> **Ce que tu sauras faire.** Ce chapitre s'occupe des données où **l'ordre compte** : une phrase, une série de mesures, une vidéo. Son idée centrale tient en une phrase : **une seule cellule, appliquée à chaque pas avec les mêmes poids, porte un état qu'elle relit et réécrit**. Tu en tires les équations des cellules RNN, LSTM et GRU, le comptage de leurs poids, la raison pour laquelle leur gradient fond en remontant le temps, et ce que les portes y changent ; tu les programmes en NumPy, identiques à `torch.nn` ; puis tu prévois une série face à une baseline honnête et tu fais écrire un réseau caractère par caractère.

| | |
|---|---|
| **Livre** | vol. 2, ch. 22 « Recurrent Neural Networks », p. 1023-1089 (§22.1 à §22.9) ; annexe repliée en fin de fiche |
| **Temps total estimé** | ≈ 18,2 h : la fiche ≈ 1 h 10 (ses ✋ et ses animations compris), exercices ≈ 16,4 h, 18 flashcards ≈ 0,6 h ; lecture d'origine facultative (annexe en fin de fiche) ; parcours rapide ≈ 8,2 h |
| **Prérequis** | 0A (tableaux NumPy, `reshape`, tranches) · 0B (produit élément par élément $\odot$, suite géométrique) · ch. 6 (cross-entropy, perplexité) · ch. 8 (découpage train/test) · ch. 9 (MAE, RMSE) · ch. 12 (one-hot, scalers) · ch. 15 (ajuster le prétraitement sur le train seulement) · ch. 16 (couche dense, compter les paramètres) · ch. 17 (sigmoïde, tanh, softmax) · ch. 18 (rétropropagation, règle de la chaîne) · ch. 19 (RMSprop, Adam, gradient clipping) · ch. 20 (`nn.Module`, `DataLoader`, boucle d'entraînement) · ch. 21 (convolution 1D) |
| **Fichiers du chapitre** | `02_exercices.md` (quiz, rappels, papier, réflexion, entretien) · `03_notebook.ipynb` · `04_indices.md` · `05_solutions.md` et `05_solutions.ipynb` · `06_mes_reponses.md` · `flashcards.csv` |
| **mylearn** | `sequences.py` : `build_vocab`, `encode` et `decode` (22.12), `make_windows` et `make_sequence_pairs` (22.13), `temperature_softmax` et `sample_from_logits` (22.20) · `rnn.py` : `rnn_cell_forward` et `rnn_forward` (22.15), `lstm_cell_forward` et `lstm_forward` (22.16), `gru_cell_forward` (22.17), au format `(N, T, D)` de PyTorch avec `batch_first=True` |

## Feuille de route

**Objectif en une phrase :** comprendre une cellule récurrente au point de l'écrire, de compter ses poids et d'expliquer son gradient, puis s'en servir pour prévoir et pour générer. **Temps :** ≈ 18,2 h ; parcours rapide ≈ 8,2 h.

1. ☐ **Notebook d'abord** : la mise en bouche, un réseau qui continue une onde tout seul (2 minutes, rien à écrire).
2. ☐ **Lis** §22.1 à §22.4.2 (réponds à chaque ✋ avant de déplier ; regarde l'animation de la cellule) → quiz Q1 à Q4, rappel R1 → papier ✏️ 22.1, 22.2, 22.3 → 🗣️ 22.9.
3. ☐ **Lis** §22.5 et §22.6 (l'animation du gradient **avant** la formule) → quiz Q5, Q6, rappels R2, R3 → preuve ∂ 22.6 → **notebook** partie A (ta librairie `sequences.py`).
4. ☐ **Lis** §22.7 à §22.8.4 → quiz Q7 à Q11 → ✏️ 22.4, ∂ 22.7, 🧮 22.8, 📄 22.11 → **notebook** partie B (ta librairie `rnn.py`, le gradient mesuré).
5. ☐ **Lis** §22.9 à §22.11 → quiz Q12 → ✏️ 22.5, ⚖️ 22.10 → **notebook** parties C et D, puis la **partie 0** en fin de notebook : reporte tes réponses courtes.
6. ☐ **Entretien** 22.E1 à 22.E5 à voix haute, une minute chacune, puis les **flashcards** (10 min par jour jusqu'au checkpoint).

Si tu bloques : règle des 15 minutes, puis `04_indices.md`, un niveau à la fois. Les encadrés repliés sont facultatifs, comme la robustesse des 🔨 (les tests « robustesse », après ceux du cœur).

<details>
<summary>Quel exercice pour quelle section (tableau de correspondance)</summary>

| Section | Quiz 🧠 et rappels 🔁 | Papier ✏️ ∂ 🧮 et réflexion | Notebook | Entretien 💼 |
|---|---|---|---|---|
| 22.1 et 22.2 Séquences, fenêtres | Q1, R1 | 22.1, 22.10 | 22.13, 22.14 | E1 |
| 22.3 et 22.3.1 L'état | Q2 | 22.2, 22.9 | | |
| 22.4 à 22.4.2 La cellule RNN | Q3, Q4 | 22.2, 22.3 | 22.15 | |
| 22.5 Organiser les entrées | Q5, R3 | | 22.21 | E4 |
| 22.6 Entraîner un RNN | Q6, R2 | 22.6, 22.7 | 22.19 | E2 |
| 22.7 à 22.7.2 Portes, LSTM, GRU | Q7, Q8, Q9 | 22.3, 22.4, 22.7, 22.11 | 22.16, 22.17, 22.18 | E2, E3 |
| 22.8 à 22.8.4 Structures | Q10, Q11 | 22.8, 22.10 | 22.22, 22.28 | |
| 22.9 Générer du texte | Q12 | 22.1, 22.5, 22.10 | 22.12, 22.20, 22.24 à 22.27 | E5 |
| 22.10 Prévoir une série temporelle | R3 | 22.1 | 22.21, 22.23, 22.29 | E4 |
| 22.11 Après les RNN | Q12 | | | E1 |

</details>

## Objectifs d'apprentissage

À la fin du chapitre, tu sais :
- **organiser** des données séquentielles en tenseurs `(N, T, D)` et **construire** des fenêtres d'entraînement sans fuite de données ;
- **dérouler** à la main une cellule RNN et un pas de LSTM, et **compter** les poids d'une couche récurrente ;
- **expliquer** la rétropropagation dans le temps, la disparition et l'explosion du gradient, et le rôle des portes ;
- **implémenter** en NumPy les cellules RNN, LSTM et GRU dans l'ordre des portes de PyTorch, et les **valider** contre `torch.nn` ;
- **entraîner** un LSTM PyTorch pour prévoir une série temporelle et le **comparer** à une baseline de persistance ;
- **générer** du texte caractère par caractère et **régler** la température d'échantillonnage ;
- **choisir** une structure (many-to-one, many-to-many, profonde, bidirectionnelle) et **situer** les RNN face aux Transformers et aux modèles à espace d'états.

> 🎯 **Où tu vas t'en servir**
> - **Mini-projet :** MP5 est un classifieur d'images, mais l'examen du checkpoint V te fait réécrire `rnn_forward` (ton 🔨 22.15), et un projet final sur une série reprend le protocole de 📦 22.23 et du défi 🏆 22.29.
> - **Entretien :** « pourquoi les Transformers ont-ils remplacé les RNN pour le texte ? » (💼 22.E1), « le gradient évanescent » (22.E2), « LSTM ou GRU ? » (22.E3), « valider une série sans fuite » (22.E4), « à quoi sert la température ? » (22.E5).
> - **Métier :** prévoir une charge ou une demande, surveiller des capteurs, débruiter du son sur un petit processeur : un LSTM ou un GRU bien validé contre la persistance reste une baseline qu'on te demandera.
> - **Ce que tu sauras montrer :** des cellules RNN, LSTM et GRU écrites en NumPy, identiques à `torch.nn` au milliardième près, et une prévision des taches solaires jugée face à la persistance.
> - **Si tu n'as que 20 minutes ce soir :** ✏️ 22.2, ✏️ 22.5, 🧠 22.Q8, les dix premières flashcards.

## L'essentiel en 10 lignes

1. Une **séquence** est une suite de valeurs dont l'ordre porte de l'information. Pour l'apprendre avec une couche dense, on la découpe en **fenêtres** de $w$ valeurs qui glissent : une série de $T$ valeurs donne $\left\lfloor \frac{T - w - h}{s} \right\rfloor + 1$ fenêtres pour une cible placée $h$ pas après chaque fenêtre, avec un pas $s$ entre deux départs.
2. Une couche dense donne un poids à chaque position de la fenêtre, mais ne sait pas que la position 3 suit la position 2 : un même ordre mélangé dans toutes les fenêtres lui est indifférent.
3. Un **RNN** applique la **même cellule** à chaque **pas de temps** et lui fait porter un **état** $h_t$, qui change à chaque entrée, même après l'entraînement : $h_t = \tanh(x_t W_{ih} + b_{ih} + h_{t-1} W_{hh} + b_{hh})$.
4. Le **schéma déroulé** dessine une copie de la cellule par pas de temps ; ces copies partagent les mêmes poids. Une couche `nn.RNN` qui lit $D$ valeurs par pas, avec un état de $H$ valeurs, a $H(D + H) + 2H$ paramètres (deux vecteurs de biais) ; un LSTM en a 4 fois plus. Ce nombre ne dépend pas de la longueur de la séquence.
5. Les données entrent en `(échantillons, pas de temps, features)` : `batch_first=True` dans PyTorch, dont le format par défaut est `(T, N, D)`.
6. On entraîne un RNN par **rétropropagation dans le temps** (*backpropagation through time*, BPTT) : la rétropropagation du réseau déroulé, où le gradient d'un poids partagé est la somme de ses contributions à tous les pas.
7. En remontant le temps, le gradient est multiplié à chaque pas par une jacobienne (ch. 17) $\operatorname{diag}(1 - h_k^2) \cdot W_{hh}^\top$ : il **s'évanouit** si ces facteurs sont petits, **explose** s'ils sont grands, et les **dépendances lointaines** deviennent difficiles à apprendre. Le **gradient clipping** limite l'explosion.
8. Une **porte** multiplie une valeur par un nombre entre 0 et 1, calculé par une sigmoïde. Le **LSTM** a une mémoire de cellule $c_t$ et trois portes (oubli $f$, entrée $i$, sortie $o$) : $c_t = f_t \odot c_{t-1} + i_t \odot g_t$ et $h_t = o_t \odot \tanh(c_t)$.
9. Le chemin $c_{t-1} \to c_t$ est **additif** : sa dérivée vaut $f_t$, sans poids ni tanh, et le gradient peut traverser des dizaines de pas si les portes d'oubli restent proches de 1. Le **GRU** obtient le même effet avec deux portes et sans mémoire séparée.
10. Pour générer du texte, on prédit le caractère suivant, on l'ajoute à la fenêtre et on recommence ; on le **tire au sort** dans une softmax divisée par une **température** $T$ (petite : prudent et répétitif, grande : varié puis incohérent), plutôt que de prendre toujours le plus probable.

![La cellule enroulée, avec son délai, et la même cellule déroulée sur quatre pas de temps](figures/deroulement.png)

*À regarder : à gauche la cellule et sa boucle, à droite la même cellule recopiée à chaque pas ; la flèche verte, l'état, est le seul lien entre deux pas : tout le chapitre tient dans cette flèche.*

## 22.1 · Pourquoi ce chapitre ?

> 💼 **En entreprise** — Un fournisseur d'électricité prévoit la consommation de la prochaine demi-heure à partir des deux derniers jours ; une usine surveille ses vibrations et veut une alerte dès qu'une machine dérive ; un casque de visioconférence retire le bruit du clavier en temps réel, sur une puce qui n'a que quelques mégaoctets ; le clavier de ton téléphone propose le mot suivant. Quatre séquences, quatre fois la même contrainte : lire les valeurs **une à une**, avec une mémoire de taille fixe et un coût constant par pas. C'est exactement ce que fait un réseau récurrent ; le débruiteur RNNoise (J.-M. Valin, 2018), par exemple, repose sur des GRU.

Un élément isolé ne suffit pas toujours : le pronom d'une phrase (« elle » renvoie à quelqu'un nommé plus tôt), la température de midi de jours successifs, la traduction, qui dépend de toute la phrase. Les réseaux qui lisent une séquence savent aussi en **produire** une : un texte, une mélodie.

Pour le texte long, les Transformers ont pris le relais (§22.11) ; mais ce que tu apprends ici, l'**état**, les **portes**, la **BPTT**, est le vocabulaire des Transformers du bonus B3 et des modèles à espace d'états qui les concurrencent.

## 22.2 · Introduction : des fenêtres pour une couche dense ⏩

Avant d'introduire un outil nouveau, on essaie l'ancien : une petite **couche dense** qui reçoit quelques mesures successives et prédit la suivante. On fabrique pour cela un **dataset fenêtré** (*windowed dataset*) : chaque exemple est une **fenêtre** de $w$ valeurs consécutives, et sa cible est la valeur qui suit. Les fenêtres se **chevauchent** : la deuxième commence une valeur après la première.

> ✋ **Arrête-toi — combien de fenêtres** — Une série de 10 valeurs, des fenêtres de 3 valeurs, une cible placée 2 pas après la dernière valeur de chaque fenêtre, une nouvelle fenêtre à chaque valeur : combien d'exemples ?
> Écris ta réponse avant de lire la suite.
>
> <details><summary>Réponse</summary>
>
> 6. La dernière fenêtre doit garder sa cible dans la série : elle lit les valeurs 5 à 7 pour prédire la valeur 9 (on numérote à partir de 0), et les départs vont de 0 à 5.
>
> </details>

![Une série coupée en fenêtres de 3 valeurs, et la cible de chacune, 2 pas après la fin de sa fenêtre](figures/fenetres.png)

*À regarder : la dernière ligne ; sa cible tombe sur la dernière valeur de la série, une fenêtre de plus n'aurait pas de cible.*

**Combien de fenêtres ?** Une série de $T$ valeurs, des fenêtres de $w$ valeurs, une cible placée $h$ pas après la dernière valeur de sa fenêtre (l'**horizon** ; $h = 1$ : la valeur suivante) et un **pas** $s$ entre deux départs :
$$N = \left\lfloor \frac{T - w - h}{s} \right\rfloor + 1 .$$
La première fenêtre occupe les valeurs $0$ à $w - 1$ et sa cible la valeur $w - 1 + h$ ; la dernière doit garder sa cible dans la série.

**Le défaut de la couche dense.** Chaque valeur de la fenêtre arrive sur une entrée qui a ses propres poids : le réseau peut tenir compte de la **position**, mais il ne sait pas que l'entrée 2 vient juste après l'entrée 1. Si l'on range les valeurs de **toutes** les fenêtres dans le même ordre mélangé, le réseau apprend exactement aussi bien : il suffit de permuter les poids de sa première couche. Rien ne lui dit qu'un même motif peut apparaître au début ou à la fin de la fenêtre ; et une fenêtre a une taille fixe.

> 🔗 **Lien avec le ch. 21** — Une **convolution 1D** glisse le même petit filtre le long de la séquence : elle sait qu'un motif est le même où qu'il soit, et elle se calcule en parallèle sur toutes les positions. Les réseaux convolutifs temporels (WaveNet, A. van den Oord et coll., 2016 ; TCN, S. Bai et coll., 2018), avec des convolutions **dilatées**, sont des concurrents sérieux des RNN pour l'audio et les séries (🔁 22.R1).

## 22.3 · L'état ⏩

L'idée nouvelle est une unité de calcul qui garde de l'information **d'une entrée à la suivante** : son **état**, ou **état caché** (*hidden state*, $h_t$), interne au réseau par opposition à ses sorties ; on dira simplement « l'état ». Il ne faut pas le confondre avec les poids : après l'entraînement, les poids sont **figés** ; l'état, lui, **change à chaque entrée**, en production comme à l'entraînement. Le réseau a appris, une fois pour toutes, **comment** mettre à jour son état ; c'est cette mise à jour qui retient, au fil de la lecture, ce qui sert (qui est « elle », de quoi parle la phrase).

### 22.3.1 · Se servir de l'état ⏩

Pense à un comptable qui tient **un seul carnet**. Chaque facture qui arrive est traitée en tenant compte de ce que dit le carnet, puis le carnet est mis à jour avant la facture suivante :

| Facture reçue (l'entrée $x_t$) | Ce que dit le carnet (l'état $h_{t-1}$) | Ce qu'il y écrit (l'état $h_t$) |
|---|---|---|
| 300 € de fournitures | « dépenses du mois : 1 200 € » | « dépenses du mois : 1 500 € » |
| un avoir de 100 € | « dépenses du mois : 1 500 € » | « dépenses du mois : 1 400 € » |
| 2 000 € de matériel | « dépenses du mois : 1 400 € » | « 3 400 € : budget dépassé » |

La même règle de mise à jour sert à chaque ligne ; la même facture n'aurait pas le même effet un autre jour, parce que le carnet a changé. Deux conventions de dessin en découlent, qu'on retrouve dans tous les schémas du chapitre : une flèche simple pour l'information qui passe (la facture), une flèche pour l'état, qui est **un seul objet** réutilisé et modifié au fil du temps ; et la mise à jour de l'état ne devient visible qu'**après** le traitement de l'entrée courante.

## 22.4 · La structure d'une cellule RNN ⏩

La cellule travaille en deux temps : l'entrée et l'état courant sont **combinés** (une simple addition, après des poids), puis le résultat devient à la fois la **sortie** et le **nouvel état**. Un petit carré noir, le **délai** (*delay*), tient l'état entre deux pas : l'état calculé maintenant ne servira qu'à l'entrée suivante. Avec une activation, on obtient la cellule d'**Elman** (1990), la cellule RNN « simple ».

> ✋ **Arrête-toi — deux fois la même entrée** — Une cellule à une seule valeur, $h_t = \tanh(0{,}7 \cdot x_t + 0{,}3 \cdot h_{t-1})$, part de $h_0 = 0$ et reçoit deux fois l'entrée 1. Son deuxième état $h_2$ est-il plus grand que $h_1$, égal, ou plus petit ?
> Écris ta réponse avant de lire la suite.
>
> <details><summary>Réponse</summary>
>
> Plus grand : $h_1 = \tanh(0{,}7) \approx 0{,}604$, puis $h_2 = \tanh(0{,}7 + 0{,}3 \times 0{,}604) \approx 0{,}707$. La même entrée donne deux sorties différentes : la seconde « se souvient » de la première.
>
> </details>

![Une cellule h_t = tanh(0,7 x_t + 0,3 h_t−1) déroulée sur trois pas : les entrées 1, 1, −1 donnent h3 = −0,45 ; les mêmes valeurs dans l'ordre −1, 1, 1 donnent h3 = 0,69](figures/anim_cellule_scalaire.gif)

*Suis l'état vert d'une case à l'autre : chaque pas réutilise le précédent, la formule se remplit de ses nombres ; puis les mêmes trois valeurs dans un autre ordre donnent un autre état final. — [version fixe](figures/anim_cellule_scalaire.png) · [pas à pas](figures/anim_cellule_scalaire_pas.png) · à ton rythme dans le notebook (cellule 🎞️)*

$$h_t = \tanh\big(x_t W_{ih} + b_{ih} + h_{t-1} W_{hh} + b_{hh}\big), \qquad t = 1, \dots, T,$$
avec un état de départ $h_0$ (des zéros, le plus souvent) ; vecteurs lignes et formes des matrices : voir l'encadré des conventions au §22.4.1. La sortie de la cellule au pas $t$ est $h_t$ lui-même ; si l'on veut autre chose (une prédiction, des probabilités), on ajoute une couche dense **après** la cellule. La tanh compte : sans elle, la cellule serait un simple filtre linéaire, une somme des entrées passées multipliées par des puissances de $W_{hh}$.

**Enroulé et déroulé.** Le schéma **enroulé** (*rolled*) montre la cellule une fois, avec sa boucle ; le schéma **déroulé** (*unrolled*) dessine une copie par **pas de temps** (*time step*) : les valeurs successives d'une feature (la carte du chapitre, après « L'essentiel »). Ces copies sont **la même cellule**, avec **les mêmes poids** : déroulé, un RNN est un réseau profond de $T$ couches qui partagent leurs poids, ce qui lui permet de lire une séquence de n'importe quelle longueur avec un nombre fixe de paramètres.

### 22.4.1 · Une cellule à plus d'état ⏩

En vrai, l'entrée, l'état et la sortie sont des vecteurs. Pour un agent conversationnel au vocabulaire de 8 000 mots, chaque mot peut être codé en **one-hot** (ch. 12) : un vecteur de 8 000 zéros avec un seul 1. L'état est un vecteur de $H$ nombres, la **taille de l'état** (*hidden size*), un hyperparamètre qu'on choisit, comme le nombre de neurones d'une couche dense : 3 ou 5 dans un exemple, plusieurs centaines dans un vrai système. Elle n'a aucune raison d'être égale à la taille de l'entrée.

**Compter les paramètres.** Avec une entrée de $D$ valeurs et un état de $H$ valeurs, $W_{ih}$ a la forme $(D, H)$, $W_{hh}$ la forme $(H, H)$, et PyTorch ajoute **deux** vecteurs de biais de $H$ valeurs, $b_{ih}$ et $b_{hh}$ (un seul suffirait mathématiquement : leur somme seule compte dans une cellule RNN ; PyTorch les garde pour la compatibilité avec la bibliothèque cuDNN de NVIDIA, et `mylearn` aussi, pour pouvoir copier ses poids ; dans le GRU, ils ne se fusionnent plus, §22.7.2). Une couche `nn.RNN` a donc
$$H(D + H) + 2H \text{ paramètres.}$$
Exemple : $D = 50$, $H = 20$ : $20 \times 70 + 40 = 1\ 440$. Une cellule peut aussi être organisée autrement, avec un groupe de neurones pour la sortie et un seul vecteur de biais pour l'état : ✏️ 22.3 te fait compter une telle cellule, puis celle de PyTorch.

> 📐 **Conventions de la fiche** — On reprend les noms de PyTorch : $N$ exemples (notés $n$ ailleurs), $T$ pas de temps, $D$ features par pas (notées $p$ ailleurs), $H$ valeurs d'état ; et, comme dans le code, les vecteurs et les matrices ne sont pas en gras. Un vecteur d'entrée $x_t$ et un état $h_t$ sont des **lignes** ; un mini-batch empile $N$ lignes : $X_t$ de forme $(N, D)$, et la matrice des états, de forme $(N, H)$. Quelques lettres servent deux fois, comme dans les bibliothèques : $h$ est l'horizon d'une fenêtre (§22.2) et $h_t$ l'état ; $T$ est la longueur d'une séquence, et la température au §22.9 ; $z$ sont les logits au §22.9 et $z_t$ la porte du GRU ; $\sigma$ est la sigmoïde des portes, et $\sigma_{\max}(W)$, dans ∂ 22.6, la plus grande valeur singulière de $W$. Le contexte dit toujours laquelle. Les poids suivent la convention de `mylearn` (ch. 16), $z = x W + b$ avec $W$ de forme $(n_{in}, n_{out})$ ; PyTorch range ses matrices dans l'autre sens : nos $W_{ih}$ sont les `weight_ih.T` de PyTorch. Le symbole $\odot$ (0B) est le produit **élément par élément** de deux vecteurs de même taille : $(a \odot b)_ j = a_j b_j$.

### 22.4.2 · Que représentent les valeurs de l'état ?

Personne ne décide ce que contient la 17ᵉ valeur de l'état : c'est l'entraînement qui en fixe le sens. On peut pourtant y trouver des valeurs lisibles : sur des modèles de texte caractère par caractère, A. Karpathy, J. Johnson et L. Fei-Fei (2015) ont trouvé des valeurs d'état qui suivent la position dans la ligne, l'ouverture d'une parenthèse ou d'un guillemet, ou la profondeur d'indentation d'un code source.

## 22.5 · Organiser les entrées ⏩

Un dataset de séquences a **trois** axes, rangés en `(échantillons, pas de temps, features)`. Un tenseur mal rangé ne provoque aucune erreur : seules les formes comptent pour la bibliothèque, le sens des axes compte pour l'apprentissage. Exemple : 8 températures horaires prises au sommet d'une montagne forment **un** exemple de **8 pas** et **une** feature, `(1, 8, 1)` ; rangées en `(1, 1, 8)`, elles deviennent un seul pas de 8 features différentes, et en `(8, 1, 1)`, huit exemples d'un seul pas, dont le réseau ne peut rien apprendre de séquentiel. Pour un batch de séquences de longueurs différentes, on complète les plus courtes par des zéros (*padding*) et l'on indique leurs vraies longueurs avec `nn.utils.rnn.pack_padded_sequence`, pour que les pas ajoutés ne comptent pas.

> 🕰️ **Mise à jour (2026) — l'ordre des axes dans PyTorch** — **En 2018 :** `(échantillons, pas de temps, features)`, la convention de Keras. · **Aujourd'hui :** `nn.RNN`, `nn.LSTM` et `nn.GRU` attendent par défaut `(T, N, D)`, le temps d'abord ; avec `batch_first=True`, `(N, T, D)`. Les états finaux `h_n` (et `c_n`) gardent toujours la forme `(couches × directions, N, H)`. · **Faut-il quand même l'apprendre ?** Oui : c'est l'erreur la plus fréquente avec les RNN de PyTorch, et elle ne lève souvent aucune erreur ; `return_sequences`, `stateful` et les autres arguments Keras 2 sont traduits dans [`annexes/keras_vers_pytorch.md`](../../annexes/keras_vers_pytorch.md). · *Source :* [documentation de `torch.nn.LSTM`](https://docs.pytorch.org/docs/2.11/generated/torch.nn.LSTM.html).

> ⚠️ **Piège classique — `reshape` au lieu de `permute`** — Pour passer de `(N, T, D)` à `(T, N, D)`, il faut **échanger** deux axes : `x.permute(1, 0, 2)` (ou `x.transpose(0, 1)`). Un `x.reshape(T, N, D)` donne la bonne forme, mais mélange les pas de temps de séquences différentes, sans aucune erreur ; le modèle apprend alors sur du bruit. Contrôle simple : `x_perm[t, n]` doit être égal à `x[n, t]`.

![Deux séquences de trois pas en (N, T, D) ; permute(1, 0, 2) donne une ligne par pas où chaque séquence garde sa couleur ; reshape(3, 2, D) mélange les pas des deux séquences](figures/permute_reshape.png)

*À regarder : la colonne de droite ; sa ligne [1] contient le dernier pas de la séquence 0 et le premier de la séquence 1, un « pas de temps » qui n'existe pas. Le même piège, animé : [le GIF du ch. 23](../ch23_pytorch_1/figures/anim_reshape_permute.gif) (§23.5.1).*

**Séquences et temps.** Les « pas de temps » ne sont pas forcément du temps : les caractères d'un texte forment aussi une séquence. Avec des séries **temporelles**, l'ordre impose en plus des règles de validation (§22.10).

## 22.6 · Entraîner un RNN ⏩

Une fois déroulé sur $T$ pas, un RNN est un réseau ordinaire, à une particularité près : toutes ses couches ont les mêmes poids. On l'entraîne donc par rétropropagation (ch. 18), en faisant remonter les gradients de la loss à travers les $T$ copies : c'est la **rétropropagation dans le temps** (*backpropagation through time*, BPTT). Comme au ch. 21 pour un filtre de convolution, le gradient d'un **poids partagé** est la **somme** de ses contributions à tous les pas :
$$\frac{\partial L}{\partial W_{hh}} = \sum_{t=1}^{T} \frac{\partial L}{\partial W_{hh}}\bigg|_ {\text{pas } t} .$$

> ✋ **Arrête-toi — un produit de vingt facteurs** — En remontant d'un pas, le gradient est multiplié par un facteur d'environ 0,7. Après 20 pas, il vaut à peu près : (A) 0,1 ; (B) $10^{-3}$ ; (C) $10^{-7}$ de ce qu'il était ?
> Écris ta réponse avant de lire la suite.
>
> <details><summary>Réponse</summary>
>
> (B) : $0{,}7^{20} = (0{,}7^{2})^{10} = 0{,}49^{10} \approx 0{,}5^{10} \approx 10^{-3}$ (exactement $8 \times 10^{-4}$). Un produit de facteurs plus petits que 1 fond comme une suite géométrique (0B).
>
> </details>

![Un RNN déroulé sur 20 pas ; le gradient remonte depuis le pas 20, multiplié à chaque pas : par 0,7 il tombe à 10⁻³ au pas 1, par 1,2 il monte à 32, par une porte d'oubli de 0,95 il garde 0,38](figures/anim_gradient_fond.gif)

*Regarde les trois rangées remonter ensemble : les barres bleues fondent, les orange crèvent le plafond, les vertes du LSTM descendent à peine. — [version fixe](figures/anim_gradient_fond.png) · [pas à pas](figures/anim_gradient_fond_pas.png) · à ton rythme dans le notebook (cellule 🎞️)*

**Le gradient qui s'évanouit.** Le problème vient de la façon dont le gradient remonte d'un pas à l'autre. Avec $h_k = \tanh(a_k)$ et $a_k = x_k W_{ih} + h_{k-1} W_{hh} + b$, la règle de la chaîne donne, d'un pas au précédent, la jacobienne (ch. 17) $J_k = \frac{\partial h_k}{\partial h_{k-1}} = \operatorname{diag}(1 - h_k^2) \cdot W_{hh}^\top$ (ses lignes sont les composantes de $h_k$, ses colonnes celles de $h_{k-1}$) ; d'un pas $t$ au pas $T$, on multiplie $T - t$ de ces matrices, dans l'ordre :
$$\frac{\partial h_T}{\partial h_t} = J_T \cdot J_{T-1} \cdots J_{t+1}, \qquad J_k = \operatorname{diag}\big(1 - h_k^2\big) \cdot W_{hh}^\top .$$
Avec une seule valeur d'état, $J_k = (1 - h_k^2) \cdot w_{hh}$ est un simple nombre : pour $w_{hh} = 0{,}8$ et $h_k \approx 0{,}5$, $J_k = 0{,}75 \times 0{,}8 = 0{,}6$ à chaque pas, et $0{,}6^{20} \approx 4 \times 10^{-5}$.
Le gradient de la loss, un vecteur ligne, remonte d'un pas en se multipliant à droite : $\frac{\partial L}{\partial h_{k-1}} = \frac{\partial L}{\partial h_k} J_k$, plus ce que la loss doit directement à $h_{k-1}$.
Chaque facteur $1 - h_k^2$ est entre 0 et 1 (la dérivée de tanh, ch. 17), plus petit encore quand la cellule sature. Avec des facteurs d'environ 0,7, ce que la sortie au pas $T$ doit à une entrée lointaine ne laisse plus qu'une trace infime dans le gradient : c'est le **gradient évanescent** (*vanishing gradient*). À l'inverse, des facteurs d'environ 1,2 donnent, du pas 20 au pas 1 (19 facteurs), $1{,}2^{19} \approx 32$ : le gradient **explose** (*exploding gradient*), et un seul pas de descente peut projeter les poids très loin.

> 🧮 **Rappel maths — un produit de nombreux facteurs** — Si chaque facteur vaut $q$, le produit de $n$ facteurs vaut $q^n$ (0B, suites géométriques) : il tend vers 0 si $|q| < 1$, il explose si $|q| > 1$, et la frontière est très étroite (0,95 et 1,05 donnent, après 100 pas, environ 0,006 et 131). Pour des matrices, le rôle de $|q|$ est tenu par la plus grande **valeur singulière** de $W_{hh}$ (le facteur par lequel la matrice peut le plus allonger un vecteur) : si elle est inférieure à 1, une tanh ne pouvant que réduire, le gradient s'évanouit sûrement (R. Pascanu, T. Mikolov et Y. Bengio, 2013).

> ⚠️ **Piège classique — l'aplatissement de tanh composée** — On lit parfois que le gradient fond parce que tanh composée avec elle-même s'aplatit. C'est une image de la passe **avant**, et elle ne suffit pas : la pente en 0 de tanh composée $n$ fois vaut 1 pour tout $n$ (∂ 22.6). Le gradient remonte en **multipliant** des dérivées de tanh et des matrices $W_{hh}$ : c'est la taille de ces facteurs (petits poids, cellules saturées) qui le fait disparaître, ou exploser.

**Les dépendances à long terme.** Pour relier « deux chats » à un « ils » cinquante mots plus loin, il ne suffit pas d'un état assez grand. La difficulté que nomment Y. Bengio, P. Simard et P. Frasconi (1994) est celle de l'**apprentissage** : même avec un état assez grand, le gradient évanescent empêche la descente de gradient de découvrir qu'une sortie dépend d'une entrée lointaine. Un RNN simple apprend bien les dépendances de quelques pas, mal celles de quelques dizaines.

**Les remèdes.** Contre l'explosion, le **gradient clipping** (ch. 19) ramène la norme du gradient sous un seuil avant chaque pas, sans changer sa direction. Contre la disparition : des cellules à **portes** (LSTM, GRU, §22.7), une initialisation soignée de $W_{hh}$ (orthogonale, ou l'identité avec des ReLU) et des séquences plus courtes : on coupe les longues séquences en morceaux et l'on ne remonte le gradient que sur chacun (*truncated BPTT*), en passant l'état d'un morceau au suivant.

> 🕰️ **Mise à jour (2026) — le gradient explosif a un remède standard** — **En 2018 :** on mentionnait le gradient explosif sans toujours dire comment s'en protéger. · **Aujourd'hui :** on écrit `torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm)` entre `loss.backward()` et `optimizer.step()` dans presque toute boucle d'entraînement d'un RNN ; la fonction rend la norme d'avant le clipping, qu'on peut surveiller. · **Faut-il quand même l'apprendre ?** Oui, c'est un réflexe : tu l'as écrit au ch. 19, tu t'en serviras dans le notebook. · *Source :* [documentation de `clip_grad_norm_`](https://docs.pytorch.org/docs/2.11/generated/torch.nn.utils.clip_grad_norm_.html).

## 22.7 · LSTM et GRU

La réponse la plus répandue est une cellule plus élaborée, le **LSTM** (*Long Short-Term Memory*, S. Hochreiter et J. Schmidhuber, 1997), si courante qu'on dit souvent « LSTM » pour « RNN ». Son nom dit ce qu'il est : une mémoire à court terme (un état, par opposition aux poids, la mémoire à long terme d'un réseau) qui sait durer longtemps. Il gère sa **mémoire de cellule** (*cell memory*) avec des **portes** réglées par des poids appris : une fois l'entraînement fini, les poids ne bougent plus, mais les portes s'ouvrent et se ferment à chaque entrée.

### 22.7.1 · Les portes

Une **porte** (*gate*) est une multiplication : la valeur qui la traverse est multipliée par un nombre $\gamma \in [0, 1]$. À 1, elle passe telle quelle ; à 0, elle est effacée ; entre les deux, elle est réduite. Une porte ne peut ni augmenter une valeur, ni changer son signe. Les valeurs $\gamma$ ne sont pas des poids : elles sont **calculées à chaque pas** par une couche de neurones suivie d'une **sigmoïde** (ch. 17), qui ramène tout nombre entre 0 et 1, à partir de l'entrée courante et de l'état précédent. Une porte agit élément par élément : un vecteur de portes $\gamma$ appliqué à une mémoire $c$ donne $\gamma \odot c$.

Trois usages. **Oublier** : multiplier la mémoire par une porte, pour en effacer une partie. **Se souvenir** : passer de nouvelles valeurs par une porte, puis les **ajouter** à la mémoire. **Sélectionner** : passer la mémoire par une porte pour choisir ce qu'on en montre en sortie. Dans la littérature et dans PyTorch, la porte « se souvenir » s'appelle **porte d'entrée** (*input gate*, $i$) et la porte « sélectionner », **porte de sortie** (*output gate*, $o$) ; la porte d'oubli est la *forget gate* ($f$).

> ✋ **Arrête-toi — une mémoire qui dure** — Une valeur de la mémoire vaut 3. Au pas suivant, la porte d'oubli vaut exactement 1 et la porte d'entrée exactement 0. Que vaut la mémoire ? Et si la porte d'oubli valait 0 ?
> Écris ta réponse avant de lire la suite.
>
> <details><summary>Réponse</summary>
>
> 3 : rien n'est oublié, rien n'est ajouté, la valeur est recopiée telle quelle, autant de pas qu'il le faut. Avec une porte d'oubli à 0, il ne reste que ce que la porte d'entrée fait entrer : rien du passé.
>
> </details>

### 22.7.2 · Le LSTM ⏩

Le LSTM avance en trois étapes, dans l'ordre de PyTorch. On calcule d'abord en une fois les quatre pré-activations, en $4H$ colonnes :
$$[\thinspace a_i \mid a_f \mid a_g \mid a_o\thinspace] = x_t W_{ih} + b_{ih} + h_{t-1} W_{hh} + b_{hh},$$
avec $W_{ih}$ de forme $(D, 4H)$ et $W_{hh}$ de forme $(H, 4H)$. Puis :
$$i_t = \sigma(a_i), \quad f_t = \sigma(a_f), \quad g_t = \tanh(a_g), \quad o_t = \sigma(a_o),$$
$$c_t = f_t \odot c_{t-1} + i_t \odot g_t, \qquad h_t = o_t \odot \tanh(c_t).$$
La porte d'oubli $f_t$ efface une partie de l'ancienne mémoire ; le **candidat** $g_t$ (avec une tanh) propose de nouvelles valeurs, que la porte d'entrée $i_t$ dose avant qu'elles soient ajoutées ; la porte de sortie $o_t$ choisit ce que l'on montre de $\tanh(c_t)$. La cellule a **deux** états qui passent au pas suivant : $c_t$ (la mémoire) et $h_t$ (la sortie, que lisent aussi les portes). Exemple à une valeur : une mémoire $c_{t-1} = 3$, une porte d'oubli de 0,9, une porte d'entrée de 0,2, un candidat de 1 : $c_t = 0{,}9 \times 3 + 0{,}2 \times 1 = 2{,}9$ ; avec une porte de sortie de 0,5, $h_t = 0{,}5 \tanh(2{,}9) \approx 0{,}497$.

![La cellule LSTM en quatre plans : la mémoire, un tube dont l'épaisseur est la valeur (2,5), passe la porte f = 0,3 (0,75), reçoit le candidat g = 0,8 dosé par la porte i = 0,9 (1,47), puis la porte o = 0,5 laisse sortir h = 0,45](figures/anim_lstm_portes.gif)

*Regarde l'épaisseur du tube vert : la porte f l'amincit, l'apport orange de i × g l'épaissit, et seule la porte o touche à la sortie ; sur le tube, rien d'autre qu'un × et un +. — [version fixe](figures/anim_lstm_portes.png) · [pas à pas](figures/anim_lstm_portes_pas.png) · à ton rythme dans le notebook (cellule 🎞️)*

**Ce que permettent les portes.** Si $f_t = 1$ et $i_t = 0$, alors $c_t = c_{t-1}$ (le ✋ du §22.7.1) ; si $f_t = 0$, $c_t = i_t \odot g_t$ ne garde rien du passé ; toute valeur intermédiaire dose le mélange. Le LSTM de 1997 n'avait que les portes d'entrée et de sortie ; la porte d'oubli a été ajoutée par F. Gers, J. Schmidhuber et F. Cummins (2000), et c'est cette version, avec quelques retouches, qu'utilisent les bibliothèques.

**Le chemin additif.** La mise à jour de la mémoire est une **somme**. Si l'on suit seulement le chemin direct $c_{t-1} \to c_t$ (les portes et le candidat étant fixés), sa dérivée est
$$\frac{\partial c_t}{\partial c_{t-1}} = \operatorname{diag}(f_t) :$$
ni matrice de poids, ni dérivée de tanh. Avec des portes d'oubli proches de 1, ce produit décroît lentement : $0{,}95^{50} \approx 0{,}077$ sur 50 pas, quand un RNN simple aux facteurs de 0,7 tombe sous $10^{-7}$. C'est pour cela qu'on initialise souvent le **biais de la porte d'oubli** à une valeur positive (1, recommandé par R. Jozefowicz, W. Zaremba et I. Sutskever, 2015) : au départ de l'entraînement, $f \approx \sigma(1) \approx 0{,}73$ plutôt que 0,5, et le gradient porte plus loin. ∂ 22.7 fait le calcul.

> ⚠️ **Piège classique — pourquoi le LSTM résiste** — On attribue parfois sa résistance à une sortie « linéaire ». Ce n'est pas le cas : $h_t = o_t \odot \tanh(c_t)$, une tanh et une porte. Ce qui aide est le **chemin additif** de la mémoire, dont la dérivée vaut $f_t$ (le « carrousel à erreur constante » de Hochreiter et Schmidhuber). Il ne supprime pas tout : les chemins par $h_{t-1}$ et les portes se comportent comme ceux d'un RNN simple, et une porte d'oubli souvent fermée efface aussi le gradient. Et le LSTM n'évite pas l'explosion : on clippe ses gradients comme ceux d'un RNN simple.

**🪞 Ce que tu écris, ce que PyTorch fait.** Ta librairie `rnn.py` et `torch.nn` calculent les mêmes nombres, au milliardième près (la cellule 🪞 de 22.16 le montre) :

| Ce que tu as écrit (`mylearn.rnn`) | La ligne PyTorch | Ce que PyTorch ajoute |
|---|---|---|
| `rnn_forward(x, W_ih, W_hh, b_ih, b_hh)`, une boucle sur les $T$ pas | `nn.RNN(D, H, batch_first=True)(x)` | des poids créés et initialisés : `weight_ih_l0` est ton `W_ih.T` |
| `lstm_cell_forward` : les quatre blocs $i, f, g, o$ d'un seul produit | `nn.LSTMCell(D, H)` | la même disposition des blocs, en C++ |
| `lstm_forward` → `(outputs, (h_T, c_T))` | `nn.LSTM(D, H, batch_first=True)` → `output, (h_n, c_n)` | plusieurs couches, deux sens ; `h_n` de forme `(couches × sens, N, H)` |
| aucun gradient | `loss.backward()` | l'autograd (la BPTT sans une ligne, 22.19) et cuDNN sur GPU |

> 🕰️ **Mise à jour (2026) — l'initialisation de la porte d'oubli** — **En 2018 :** on la laissait souvent au défaut. · **Aujourd'hui :** Jozefowicz et coll. (2015) conseillent un biais d'oubli de 1 ou 2 ; PyTorch initialise tous ses poids et biais uniformément, sans traitement particulier : on le fait soi-même après avoir créé la couche (la porte voit $b_{ih} + b_{hh}$ : on met à 1 la tranche `[H:2H]` de `bias_ih_l0` et à 0 celle de `bias_hh_l0`, pour chaque couche). · **Faut-il quand même l'apprendre ?** Oui, c'est un détail qui compte sur de longues séquences. · *Source :* [Jozefowicz et coll., ICML 2015](https://proceedings.mlr.press/v37/jozefowicz15.html).

**Le GRU.** Le **GRU** (*gated recurrent unit*, K. Cho et coll., 2014) est une variante plus légère : pas de mémoire séparée, deux portes, une porte de **mise à jour** $z_t$, qui joue à la fois l'oubli et l'entrée, et une porte de **réinitialisation** $r_t$. Dans l'ordre de PyTorch, avec trois blocs de $H$ colonnes $[\thinspace r \mid z \mid n\thinspace]$ :
$$r_t = \sigma(x_t W_{ir} + b_{ir} + h_{t-1} W_{hr} + b_{hr}), \qquad z_t = \sigma(x_t W_{iz} + b_{iz} + h_{t-1} W_{hz} + b_{hz}),$$
$$n_t = \tanh\big(x_t W_{in} + b_{in} + r_t \odot (h_{t-1} W_{hn} + b_{hn})\big), \qquad h_t = (1 - z_t) \odot n_t + z_t \odot h_{t-1}.$$
La porte $r_t$ multiplie le biais $b_{hn}$ avec le reste : dans le GRU, $b_{in}$ et $b_{hn}$ ne se fusionnent donc pas. Attention : certains textes inversent le rôle de $z$ (annexe « Pour aller plus loin »).

![Le LSTM et le GRU côte à côte, mêmes couleurs : le LSTM a un tube de mémoire et trois portes f, i, o ; le GRU n'a pas de tube et deux portes, z et r](figures/lstm_gru.png)

*À regarder : la porte z du GRU est à la place de la porte f du LSTM ; avec z ≈ 1, l'état passe tel quel, comme la mémoire d'un LSTM dont la porte d'oubli reste ouverte.*

**Combien de paramètres ?** Une couche récurrente de PyTorch empile ses blocs de $H$ colonnes : un pour le RNN, quatre pour le LSTM, trois pour le GRU. Avec $D$ entrées et un état de $H$ valeurs :

| Couche | Blocs | Paramètres | $D = 50$, $H = 20$ |
|---|---|---|---|
| `nn.RNN` | 1 | $H(D + H) + 2H$ | 1 440 |
| `nn.GRU` | 3 | $3 \cdot \big(H(D + H) + 2H\big)$ | 4 320 |
| `nn.LSTM` | 4 | $4 \cdot \big(H(D + H) + 2H\big)$ | 5 760 |

**LSTM ou GRU ?** Les comparaisons empiriques (Chung et coll., 2014 ; Jozefowicz et coll., 2015) ne désignent pas de vainqueur général : les résultats sont souvent proches ; le GRU est un peu plus léger et plus rapide ; un LSTM dont le biais d'oubli vaut 1 le rattrape. Le conseil : essayer les deux.

## 22.8 · Les structures de RNN

Les cellules récurrentes se combinent de bien des façons. Une **couche récurrente** (*recurrent layer*, RNN layer) est la cellule appliquée à toute la séquence ; elle rend, au choix, toute la séquence de ses états ou seulement le dernier.

### 22.8.1 · Une ou plusieurs entrées et sorties ⏩

Un schéma célèbre de A. Karpathy (2015) les classe, « plusieurs » voulant dire « une séquence » :

![Cinq structures : one-to-one, one-to-many, many-to-one, many-to-many décalé et synchronisé](figures/structures.png)

*À regarder : où sont les cases orange, les sorties ; sous chacune, ce que la cellule a déjà lu au moment de répondre.*

- **one-to-one** : une entrée, une sortie ; c'est un réseau ordinaire, et un RNN n'y sert à rien ;
- **one-to-many** : une entrée qui lance une séquence ; on donne une note de départ, le réseau compose la suite ;
- **many-to-one** : une séquence lue en entier, une seule sortie ; c'est la classification d'un texte (une critique de film positive ou négative), et c'est la structure du générateur du §22.9, qui lit 40 caractères pour prédire le suivant ;
- **many-to-many décalé** : la séquence d'entrée est lue d'abord, la séquence de sortie produite ensuite ; c'est la traduction, dont l'ordre des mots change d'une langue à l'autre (« une voiture rouge » et *a red car*) ;
- **many-to-many synchronisé** : une sortie par entrée ; étiqueter chaque image d'une vidéo, transformer une voix.

**Le CNN-LSTM.** Pour dire si une balle monte ou descend dans une vidéo, une convolution trouve la balle dans chaque image, et une couche LSTM suit sa position d'une image à l'autre, avant une couche dense à softmax : un **CNN-LSTM**. Si le LSTM reçoit à chaque pas toute la carte de la convolution aplatie, presque tous les poids du réseau sont dans le LSTM : des images de 128 × 128, 8 filtres de stride 2 et un LSTM de 128 en donnent près de 17 millions (🧮 22.8). On réduit beaucoup ce nombre en résumant chaque carte avant le LSTM (un pooling global, par exemple).

### 22.8.2 · Le RNN profond ⏩

On peut empiler des couches récurrentes : c'est un **RNN profond** (*deep RNN*). Chaque couche a son propre état ; la couche $\ell$ reçoit à chaque pas l'état de la couche $\ell - 1$ au même pas. Les couches basses doivent donc rendre **toute leur séquence** d'états, pas seulement le dernier. Dans PyTorch, `nn.LSTM(..., num_layers=3)` empile trois couches et applique, si on le demande (`dropout=...`), un dropout entre elles, jamais après la dernière.

### 22.8.3 · Le RNN bidirectionnel ⏩

Pour comprendre « En disant “j'ai besoin de vacances”, Charles s'assit », mieux vaut lire aussi la phrase à l'envers : on saura qui est « je ». Un **RNN bidirectionnel** (*bidirectional RNN*, BRNN, M. Schuster et K. Paliwal, 1997) fait tourner deux couches récurrentes, chacune avec ses poids : l'une lit la séquence du début à la fin, l'autre de la fin au début, et l'on **combine** leurs deux sorties à chaque position (somme, moyenne, produit ou concaténation). PyTorch (`bidirectional=True`) les **concatène** : la sortie a $2H$ valeurs par pas. Il faut avoir toute la séquence avant de commencer : un BRNN ne convient pas à un traitement en temps réel, mot après mot.

### 22.8.4 · Le RNN bidirectionnel profond ⏩

On combine les deux idées en empilant des couches bidirectionnelles. La puissance de calcul grandit, le nombre de poids aussi, et avec lui le besoin de données ; 📦 22.22 te fera lire les formes de sortie et d'état de ces réseaux dans PyTorch. Ils ont servi à la reconnaissance de la parole, à la description d'images et à l'animation de visages qui parlent.

## 22.9 · Un exemple : générer du Holmes caractère par caractère ⏩

Un générateur de texte s'entraîne sur trois recueils de nouvelles de Sherlock Holmes, un peu plus de 300 000 mots.

**Mots ou caractères ?** Prédire le mot suivant, c'est choisir parmi près de 29 000 mots distincts : long à apprendre. On travaille donc **caractère par caractère** : le texte n'a qu'environ 90 caractères distincts (minuscules, majuscules, chiffres, ponctuation, quelques voyelles accentuées et l'espace), et le réseau n'a qu'une classe sur 90 à prédire. On construit un **vocabulaire** : chaque caractère reçoit un numéro (un *id*), et le texte devient une suite de numéros ; c'est ce que feront `build_vocab`, `encode` et `decode` de ta librairie.

> 🕰️ **Mise à jour (2026) — donner un numéro aux mots** — **En 2018 :** word2vec pour « donner des numéros proches à des mots proches ». · **Aujourd'hui :** word2vec (T. Mikolov et coll., 2013) associe à chaque mot un **vecteur**, pas un numéro ; dans un réseau, on apprend ces vecteurs avec le reste du modèle (`nn.Embedding`). Les modèles de langue découpent le texte en **sous-mots** (*tokens* de BPE), entre le caractère et le mot. · **Faut-il quand même l'apprendre ?** Oui, en introduction : le numéro du vocabulaire n'est qu'un index ; le bonus B2 traite les embeddings et les tokenizers. · *Source :* [documentation de `nn.Embedding`](https://docs.pytorch.org/docs/2.11/generated/torch.nn.Embedding.html).

**Le réseau et ses données.** Chaque exemple est une fenêtre de 40 caractères, et sa cible le caractère suivant ; les fenêtres démarrent tous les 3 caractères, ce qui en fait environ un demi-million. Le réseau : deux couches LSTM de 128 valeurs d'état (la première rend toute sa séquence), puis une couche dense à softmax, qui donne la probabilité de chaque caractère suivant ; un peu plus de 250 000 paramètres ; RMSprop, learning rate de 0,01, mini-batches de 100. C'est une structure **many-to-one** ; un entraînement many-to-many (`make_sequence_pairs`) donnerait une cible à chaque position.

> ⚠️ **Piège classique — ce que mesure la loss** — On croit parfois que le réseau compte les erreurs : prédiction la plus probable fausse, une erreur. Ce n'est pas ce qu'il optimise : la loss est la **cross-entropy** (ch. 6), $-\ln p(\text{vrai caractère})$, qui pénalise aussi une bonne prédiction faite sans confiance, et c'est sa dérivée, non un « juste ou faux », qui entraîne les poids. Compter les erreurs, c'est l'accuracy, qu'on regarde à côté.

**Générer.** On choisit une **amorce** (*seed*) : 40 caractères pris dans le texte. Le réseau prédit le caractère suivant ; on l'ajoute à la fin de la fenêtre, on retire le premier, et l'on recommence, aussi longtemps qu'on veut. Après une epoch, le texte ressemble à de l'anglais par la longueur de ses « mots » ; après quelques dizaines, la plupart des mots existent et la ponctuation se place.

**Toujours le plus probable ?** Prendre à chaque pas le caractère le plus probable, c'est le **décodage glouton** (*greedy decoding*). Ce choix tourne souvent en boucle : une fois qu'une suite de caractères est la plus probable après elle-même, le texte la répète. On **tire au sort** plutôt le caractère suivant dans la distribution prédite, en la réglant par une **température** $T > 0$ :
$$p_i = \frac{e^{z_i / T}}{\sum_j e^{z_j / T}},$$
où $z$ sont les logits (les sorties de la couche dense avant la softmax). $T = 1$ redonne la softmax du modèle ; $T < 1$ accentue les écarts, jusqu'au choix glouton quand $T \to 0$ ; $T > 1$ les aplatit, jusqu'à l'uniforme quand $T \to \infty$. Exemple : les logits $(1, 2, 3)$ donnent au troisième caractère une probabilité de 0,665 avec $T = 1$, de 0,867 avec $T = 0{,}5$. Le **top-k** ne garde que les $k$ logits les plus grands avant de tirer, pour ne jamais choisir un caractère absurde.

![La distribution d'une softmax pour quatre températures](figures/temperature.png)

*À regarder : la barre de « e » ; elle écrase les autres à T = 0,25 et les rejoint presque à T = 2 ; l'ordre des barres, lui, ne change jamais (la manipulation avant 22.20 le fait bouger).*

> 🕰️ **Mise à jour (2026) — échantillonner la suite d'un texte** — **En 2018 :** des exemples de texte souvent générés en prenant le caractère le plus probable. · **Aujourd'hui :** les générateurs échantillonnent avec une température, et souvent un **top-k** ou un **top-p** (*nucleus sampling*, A. Holtzman et coll., 2020 : on tire parmi les tokens les plus probables dont la probabilité cumulée atteint $p$) ; pour une tâche à réponse unique, on règle au contraire la température près de 0. · **Faut-il quand même l'apprendre ?** Oui : ce sont les réglages de toute API de modèle de langue (`temperature`, `top_p`). · *Source :* [Holtzman et coll., ICLR 2020](https://arxiv.org/abs/1904.09751).

**La perplexité.** La loss moyenne d'un modèle de langue est une cross-entropy en nats ; son exponentielle, la **perplexité** (ch. 6), se lit comme un nombre de choix :
$$\text{PPL} = \exp\Big(-\frac{1}{N}\sum_{t=1}^{N} \ln p(x_t \mid x_{<t})\Big).$$
Un modèle qui hésite en moyenne entre 4 caractères également probables a une perplexité de 4 ; un modèle qui tire au hasard parmi 90 caractères, de 90. Comparer deux perplexités n'a de sens qu'avec le même vocabulaire et le même texte de test (🔬 22.27 compare Holmes et Verne).

## 22.10 · Prévoir une série temporelle

Des températures horaires ont servi d'exemples (§22.2, §22.5) ; prévoir une série jusqu'au bout est pourtant un usage courant des RNN (et l'objet du défi 🏆 22.29, sur les taches solaires). Quatre règles évitent les résultats trompeurs.

1. **Une baseline d'abord.** La **persistance** (*naive forecast*) prédit que la valeur dans $h$ pas sera la dernière connue ; pour une série saisonnière, la valeur d'une saison plus tôt. Un modèle qui ne bat pas nettement la persistance n'a rien appris d'utile, même si ses courbes sont belles. On compare sur la même mesure d'erreur (MAE ou RMSE, ch. 9), sur le même test.
2. **Un découpage chronologique.** On entraîne sur le passé et l'on teste sur le futur, sans jamais mélanger les dates avant de couper (ch. 8). Aucune fenêtre d'entraînement ne contient de valeur de test, ni en entrée ni en cible : avec des fenêtres de $w$ valeurs et un horizon $h$, les fenêtres d'entraînement s'arrêtent, cible comprise, avant la première valeur de test.
3. **Un prétraitement appris sur le train.** Le scaler (ch. 12, 15) s'ajuste sur la partie d'entraînement seulement ; une valeur de test peut sortir de $[0, 1]$ après un min-max, et c'est normal.
4. **Une validation qui avance dans le temps.** Pour régler des hyperparamètres, on garde une validation **entre** l'entraînement et le test, ou l'on fait une validation croisée « en avançant » (`TimeSeriesSplit` de scikit-learn) : chaque fold entraîne sur le passé et valide sur la tranche qui suit.

> ✋ **Arrête-toi — une fenêtre de test sur le passé** — Une fenêtre de **test** dont l'entrée lit les derniers mois de la période d'entraînement (sa cible, elle, est dans le test) : fuite de données, ou pas ?
> Écris ta réponse avant de lire la suite.
>
> <details><summary>Réponse</summary>
>
> Pas de fuite : au moment de prévoir, ce passé est connu, comme il le serait en production. La fuite, c'est l'inverse : une fenêtre d'entraînement dont la cible, ou une entrée, tombe dans le test.
>
> </details>

![Une frise entraînement, validation, test et trois fenêtres : une fenêtre d'entraînement entière avant la validation (permise), une fenêtre de test dont l'entrée lit la fin de la validation (permise), une fenêtre d'entraînement dont la cible tombe dans la validation (une fuite, barrée)](figures/frise_series.png)

*À regarder : la cible noire de la fenêtre barrée ; c'est elle, pas l'entrée, qui fait la fuite (🐛 22.21 et 📦 22.23 tracent la même frontière).*

> 🕰️ **Mise à jour (2026) — les RNN pour les séries** — **En 2018 :** des fenêtres de températures, sans prévision menée ni baseline. · **Aujourd'hui :** les LSTM et GRU restent de bonnes baselines sur de petites séries, en embarqué et en flux continu, mais ne battent pas toujours des méthodes plus simples (persistance saisonnière, gradient boosting sur des valeurs retardées) ; des **modèles de fondation** pour séries (Chronos, TimesFM) servent désormais de comparaison. Dans la compétition M5 (2020), seules 36 % des équipes ont battu la persistance saisonnière. · **Faut-il quand même l'apprendre ?** Oui : un LSTM validé contre la persistance est un exercice d'entretien classique. · *Source :* [Makridakis et coll., 2022](https://doi.org/10.1016/j.ijforecast.2021.11.013).

## 22.11 · Après les RNN : Transformers et modèles à espace d'états

Depuis 2017, trois familles se partagent les séquences.

> 🕰️ **Mise à jour (2026) — les Transformers ont pris le relais** — **En 2018 :** les RNN, souvent appelés LSTM, alimentaient presque toute approche des séquences. · **Aujourd'hui :** depuis Vaswani et coll. (2017), les **Transformers**, fondés sur l'**attention**, dominent le texte, la traduction et la parole ; les grands modèles de langage en dérivent. Leur avantage : à l'entraînement, tous les pas se calculent **en parallèle** ; les RNN gardent leur place là où l'on veut une mémoire fixe et un coût constant par pas. · **Faut-il quand même l'apprendre ?** Oui : état, portes et BPTT sont la base de l'attention (B3) et des modèles à espace d'états. · *Source :* [Vaswani et coll., 2017](https://arxiv.org/abs/1706.03762).

- Les **Transformers** remplacent la récurrence par l'**attention** : chaque position regarde directement toutes les autres ; leur coût grandit comme le carré de la longueur, et ils gardent en mémoire tout le contexte pour générer.
- Les **modèles à espace d'états** (*state space models*, SSM), de S4 (A. Gu, K. Goel et C. Ré, 2022) à **Mamba** (A. Gu et T. Dao, 2023), reprennent une **récurrence**, mais **linéaire** : elle se calcule en parallèle pendant l'entraînement (par un balayage, *scan*, ou une convolution), et pas à pas avec une mémoire de taille fixe pour générer ; leur coût est linéaire en la longueur de la séquence.
- Des **RNN modernisés** : xLSTM (M. Beck et coll., 2024), minLSTM et minGRU (L. Feng et coll., 2024) changent les portes ou leur dépendance à $h_{t-1}$ pour se calculer, eux aussi, par un balayage parallèle.

## Les pièges classiques ⚠️ (récapitulatif)

<details>
<summary>Le tableau des douze pièges (≈ 3 min)</summary>

| Piège | Exemple | Ce qu'il faut faire |
|---|---|---|
| Mélanger une série avant de la couper | `train_test_split(X, y, shuffle=True)` sur des fenêtres d'une même série | découper par dates : le passé pour l'entraînement, le futur pour le test |
| Ajuster le scaler sur toute la série | `MinMaxScaler().fit(series)` avant le découpage | `fit` sur l'entraînement, `transform` sur le reste (ch. 15) |
| Des fenêtres qui débordent sur le test | des fenêtres d'entraînement dont la cible est déjà dans la période de test | arrêter les fenêtres d'entraînement, cible comprise, avant le test |
| Le mauvais ordre des axes | un tenseur `(N, T, D)` donné à `nn.LSTM` sans `batch_first=True` | `batch_first=True`, ou `x.permute(1, 0, 2)` ; jamais `reshape` |
| Confondre `output` et `h_n` | prendre `h_n` pour la séquence des états, ou `output` d'un réseau bidirectionnel pour le seul sens avant | `output` : tous les pas de la dernière couche ; `h_n` : le dernier pas de chaque couche et de chaque sens |
| Oublier de remettre l'état à zéro | l'état d'un batch de séquences indépendantes réutilisé pour le batch suivant | un état de départ nul (`h0=None`) par séquence, sauf si les séquences se suivent vraiment |
| Copier les poids de PyTorch sans les transposer | `W_ih = weight_ih` dans une implémentation `x @ W` | `W_ih = weight_ih.T` (forme `(D, kH)`) |
| Se tromper d'ordre de portes | lire les blocs de `weight_ih` comme $f, i, o, g$ | PyTorch range $i, f, g, o$ (LSTM) et $r, z, n$ (GRU) |
| Ne pas surveiller le gradient | la loss devient `nan` après quelques centaines de pas | `clip_grad_norm_`, et afficher la norme qu'il rend |
| Juger un générateur au décodage glouton | des boucles « the the the » ou « and and » | échantillonner avec une température, éventuellement un top-k |
| Comparer des perplexités sur des vocabulaires différents | caractères contre mots, ou deux langues aux alphabets différents | même vocabulaire et même texte de test ; des bits par caractère pour comparer un modèle de caractères et un modèle de mots sur **le même** texte |
| Croire un LSTM sur une série sans baseline | une jolie courbe qui suit la vraie avec un pas de retard | comparer à la persistance ; un modèle qui la recopie a le même score |

</details>

## Liens avec les autres chapitres 🔗

- **0A et 0B** : les tranches et le `reshape` de NumPy (fenêtres), le produit élément par élément $\odot$ et les suites géométriques (gradient évanescent).
- **Ch. 6** : la cross-entropy et la perplexité, la distribution des caractères de Holmes et de Verne.
- **Ch. 8 et 15** : le découpage, la fuite de données, le prétraitement appris sur le train seulement, ici dans le temps.
- **Ch. 12** : le one-hot (les entrées d'un RNN de caractères), les scalers.
- **Ch. 16 à 19** : la couche dense (les blocs de poids d'une cellule), la sigmoïde et la tanh, la rétropropagation, le gradient clipping et RMSprop.
- **Ch. 20 et 21** : la boucle d'entraînement PyTorch, la convolution 1D ; **ch. 23 et 24** : le pipeline complet en PyTorch, les sorties `output` et `h_n` d'un LSTM empilé, la génération mot par mot ; **ch. 25** : les autoencodeurs ; **ch. 28** : la génération de texte créative.
- **Bonus B2** (tokenisation et embeddings), **B3** (attention et Transformers, mini-GPT), **B4** (grands modèles de langue).

## Guide de lecture et de travail

**Lecture.** Toute la fiche est lue par tous les parcours ; les sections marquées ⏩ sont celles qu'exercent les exercices du **parcours rapide**. Réponds à chaque ✋ avant de déplier sa réponse, regarde chaque animation avant la formule qui suit, et refais les mini-exemples sur papier.

**Travail.** Fais ✏️ 22.2 et 22.3 avant le notebook ; ✏️ 22.4 prépare `lstm_cell_forward`, ✏️ 22.5 `temperature_softmax`, ∂ 22.6 l'expérience 🔬 22.19. Les tests de chaque 🔨 ont deux niveaux : le **cœur** décide, la **robustesse** est facultative. Les questions « dans tes notes » vont dans ta copie `06_mes_reponses.md`.

## Pour aller plus loin

<details>
<summary>📚 Pour aller plus loin — lectures (≈ 1 min)</summary>

- C. Olah, [« Understanding LSTM Networks »](https://colah.github.io/posts/2015-08-Understanding-LSTMs/) (2015) : les schémas les plus repris du LSTM, avec les équations, et les variantes (GRU, connexions *peephole*).
- A. Karpathy, [« The Unreasonable Effectiveness of Recurrent Neural Networks »](https://karpathy.github.io/2015/05/21/rnn-effectiveness/) (2015) : des générateurs caractère par caractère sur Shakespeare, Wikipédia, du LaTeX et du C, et ce que contient leur état.
- A. Zhang, Z. Lipton, M. Li et A. Smola, [*Dive into Deep Learning*](https://d2l.ai/), chapitres 9 et 10 (RNN, BPTT, LSTM, GRU, réseaux profonds et bidirectionnels, encodeur-décodeur) : le code PyTorch et les dérivations.
- I. Goodfellow, Y. Bengio et A. Courville, [*Deep Learning*](https://www.deeplearningbook.org/), chapitre 10 (« Sequence Modeling: Recurrent and Recursive Nets ») : la théorie, dépendances à long terme comprises.
- R. Hyndman et G. Athanasopoulos, [*Forecasting: Principles and Practice*](https://otexts.com/fpp3/) (3ᵉ éd., en ligne) : prévoir une série sérieusement, baselines et validation comprises.

</details>

<details>
<summary>📚 Pour aller plus loin — histoire et détails des mises à jour (≈ 3 min)</summary>

**Le nom « LSTM ».** Chez Hochreiter et Schmidhuber (1997), la **mémoire à court terme** d'un réseau récurrent, ce sont ses activations, son état, par opposition à la **mémoire à long terme** que portent ses poids, qui changent lentement pendant l'entraînement. Le LSTM est une mémoire à court terme qui sait durer longtemps : plus de 1 000 pas dans leurs expériences.

**Le GRU.** La cellule vient de K. Cho et coll. (2014), dans un article de traduction automatique ; le nom *gated recurrent unit* et la comparaison avec le LSTM viennent de J. Chung et coll. (2014). Un autre article de Chung et coll. (2015, « Gated Feedback Recurrent Neural Networks ») propose autre chose : des connexions entre les couches d'un RNN profond, contrôlées par des portes.

**Les conventions du GRU.** Certains textes (Chung et coll., 2014) écrivent $h_t = z_t \odot n_t + (1 - z_t) \odot h_{t-1}$, le rôle de $z$ inversé ; et chez Cho et coll., $r_t$ multiplie $h_{t-1}$ **avant** $W_{hn}$, un écart que PyTorch a choisi pour aller plus vite.

**Le BRNN et l'inversion de la phrase.** Le BRNN de Schuster et Paliwal date de 1997. L'astuce de I. Sutskever, O. Vinyals et Q. Le (2014) est autre chose : dans un traducteur *seq2seq*, ils inversent seulement l'ordre des mots de la phrase source, sans réseau bidirectionnel, ce qui rapproche le début de la phrase source du début de la traduction.

**Les Transformers, en détail.** Des RNN gardent leur place en embarqué et en flux : le débruiteur audio RNNoise (J.-M. Valin, 2018, des GRU) ; TiRex (2025), un modèle de fondation pour séries fondé sur xLSTM. Source : [Vaswani et coll., « Attention Is All You Need »](https://arxiv.org/abs/1706.03762).

**Le gradient explosif, en détail.** L'exemple `word_language_model` de PyTorch clippe les gradients de son LSTM à 0,25. Source : [Pascanu et coll., « On the difficulty of training recurrent neural networks », ICML 2013](https://proceedings.mlr.press/v28/pascanu13.html).

**L'initialisation de la porte d'oubli, en détail.** Jozefowicz et coll. attribuent l'idée d'un biais d'oubli positif à Gers et coll. (2000) et la recommandent pour toute implémentation du LSTM.

**Les séries, en détail.** Chronos (Amazon) et TimesFM (Google) sont pré-entraînés sur de très grands corpus de séries et s'utilisent sans entraînement. Sources : [Ansari et coll., « Chronos », 2024](https://arxiv.org/abs/2403.07815) ; [Das et coll., « A decoder-only foundation model for time-series forecasting », 2024](https://arxiv.org/abs/2310.10688).

**Échantillonner, en détail.** Le décodage glouton et la recherche en faisceau donnent des textes répétitifs ; la température s'appelle parfois « chaleur » dans d'anciens tutoriels. Source : [Holtzman et coll., « The Curious Case of Neural Text Degeneration »](https://arxiv.org/abs/1904.09751).

</details>

<details>
<summary>📖 Si tu lis Glassner — chapitre 22 (vol. 2, p. 1023-1089)</summary>

**Correspondance.** Les sections 22.1 à 22.9 de la fiche portent les numéros du livre, qui les présente avec des schémas et sans aucune formule. Les équations des cellules dans l'ordre de PyTorch, le comptage des paramètres, le produit de jacobiennes, le tableau « ce que tu écris, ce que PyTorch fait », les sections 22.10 (prévoir une série temporelle) et 22.11 (après les RNN) et le récapitulatif des pièges n'existent que dans la fiche. Repères : fenêtres et couche dense (p. 1027-1029, figures 22.2 et 22.4), l'état et le robot réparateur qui puise dans une boîte de pièces (p. 1030-1036 ; la fiche garde le seul carnet du comptable), la cellule et son délai (p. 1037-1042), la cellule à 69 poids (p. 1042-1045, figure 22.18 : 3 entrées, un état de 5 valeurs, 4 sorties, que ✏️ 22.3 fait compter), organiser les entrées (p. 1046-1051, figures 22.19 à 22.21), l'entraînement et tanh composée (p. 1051-1053, figure 22.23), les portes et le LSTM d'après les schémas de C. Olah, avec quatre groupes de neurones A à D (p. 1054-1065, figures 22.25 à 22.33), les structures (p. 1066-1076, figures 22.34 à 22.39 ; un CNN-LSTM de 9 classes « d'un peu moins de 17 millions » de poids, trois couches bidirectionnelles de 25 valeurs d'état « d'environ 37 500 poids », sans la taille de l'entrée), le générateur de Holmes (p. 1076-1083 : 89 caractères, un peu plus de 250 000 paramètres comptés comme Keras, une epoch de 30 minutes sur un ordinateur de 2014 sans GPU, 2 min 30 s sur un GPU loué).

**Le livre, corrigé.** Les encadrés de la fiche d'origine, résumés ; le texte complet est dans `annexes/errata_livre.md#ch22`.

> ⚠️ **Le livre, corrigé — des activations « linéaires »** — p. 1043 : la plupart des neurones d'une cellule auraient une activation linéaire ; une cellule sans non-linéarité n'est qu'un filtre linéaire, les cellules réelles ont une tanh (§22.4).

> ⚠️ **Le livre, corrigé — pourquoi le gradient s'évanouit** — p. 1052-1053 : tanh composée s'aplatit ; c'est la passe avant, et la pente en 0 reste 1 ; ce sont les facteurs multipliés en arrière qui font fondre le gradient (piège du §22.6, ∂ 22.6). Le livre écrit aussi « ReLU ou tanh », puis compare à la « sigmoïde » : il s'agit de tanh.

> ⚠️ **Le livre, corrigé — d'où vient le nom « LSTM »** — p. 1054 : l'état serait la mémoire « à long terme » ; chez Hochreiter et Schmidhuber, l'état est la mémoire à court terme, qui sait durer (annexe « Pour aller plus loin »).

> ⚠️ **Le livre, corrigé — pourquoi le LSTM résiste au gradient évanescent** — p. 1065 : une activation de sortie linéaire ; c'est le chemin additif de la mémoire, et le LSTM peut exploser aussi (piège du §22.7.2).

> ⚠️ **Le livre, corrigé — qui a proposé le GRU ?** — p. 1065 : Chung et coll. (2015) ; c'est Cho et coll. (2014) (annexe « Pour aller plus loin »).

> ⚠️ **Le livre, corrigé — d'où vient le BRNN** — p. 1072 : issu de Sutskever et coll. (2014) ; Schuster et Paliwal, 1997, et l'astuce de Sutskever est autre chose (annexe « Pour aller plus loin »).

> ⚠️ **Le livre, corrigé — ce que mesure la loss** — p. 1078 : on compterait les erreurs ; on minimise la cross-entropy (piège du §22.9).

**Ce que le livre fait autrement.** Il n'écrit aucune équation de cellule, compte les biais comme Keras (un seul vecteur par couche), range les données dans l'ordre de Keras, prend le caractère le plus probable pour générer (son notebook, lui, tire avec une « chaleur » que le livre présente au ch. 24), et ne mène aucune prévision de série jusqu'à la comparaison avec une baseline.

**Coquilles et renvois.** Voir `annexes/errata_livre.md#ch22`.

</details>
