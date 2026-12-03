# Glossaire français ↔ anglais

> **Mode d'emploi (3 lignes).** Ce glossaire se **cherche**, il ne se lit pas : Ctrl+F (⌘F) sur le mot, en français ou en anglais. Tu cherches *ce que ça veut dire* : tu es au bon endroit ; tu cherches *où c'est enseigné et exercé* : [`index_notions.md`](index_notions.md) ; *la formule* : [`formulaire.md`](formulaire.md). La carte Anki d'un terme porte le tag `dlwb::chXX` de son chapitre (colonne Ch.).

Règle du workbook (BIBLE §5) : on garde le terme anglais quand c'est l'usage professionnel. Dans le chapitre qui définit un terme, à sa première occurrence, il est écrit « terme retenu (*autre langue*) » ; ensuite, et dans les autres chapitres, seul le terme retenu est employé, sans glose. Chaque nouveau terme d'un chapitre est ajouté ici.

**Colonne « Retenu »** : le terme utilisé dans le workbook. **Ch.** : chapitre où il est introduit (complété au fil de la génération).

## Termes gardés en anglais

| Retenu | En français | Définition courte | Ch. |
|---|---|---|---|
| dataset | jeu de données | ensemble d'exemples utilisés pour entraîner ou évaluer un modèle | 0A |
| feature | caractéristique, variable explicative | une information mesurée sur chaque exemple (ex. la longueur du bec d'un manchot) | 0A |
| label | étiquette | la réponse attendue pour un exemple (ex. l'espèce du manchot) | 0A |
| batch | lot | groupe d'exemples traités ensemble en une étape de calcul | 0A |
| mini-batch | mini-lot | petit batch (quelques dizaines d'exemples) utilisé à chaque mise à jour des poids ; au pluriel, « des mini-batches » (comme « des batches ») | 0A |
| epoch | époque | un passage complet sur tout le dataset d'entraînement | 0A |
| learning rate | taux d'apprentissage | taille des pas faits à chaque mise à jour des poids | 0B |
| loss | perte, fonction de coût | nombre qui mesure à quel point les prédictions sont mauvaises ; on cherche à le minimiser | 0B |
| pipeline | chaîne de traitement | suite d'étapes (préparation, modèle…) enchaînées automatiquement ; `Pipeline` de scikit-learn : réajusté en entier dans chaque fold d'une validation croisée | 12 |
| framework | cadriciel | bibliothèque qui fournit la structure d'un programme (ex. PyTorch) | 15 |
| fine-tuning | réglage fin, affinage, affiner | réentraîner un peu un modèle déjà entraîné sur une nouvelle tâche ; on dit « faire du fine-tuning » ou « un modèle qui a reçu un fine-tuning » (le verbe français de la 2ᵉ colonne est écarté) | 1 |
| embedding | plongement, représentation vectorielle | vecteur de nombres qui représente un objet (mot, image…), souvent calculé par un réseau pré-entraîné | 12 |
| dropout | abandon | désactiver au hasard des neurones pendant l'entraînement pour limiter l'overfitting | 9 |
| pooling | agrégation, sous-échantillonnage | résumer une zone d'une image par un seul nombre (maximum, moyenne) | 20 |
| padding | remplissage, marge | ajouter des valeurs (souvent des zéros) autour d'une donnée pour garder sa taille | 20 |
| stride | pas | décalage entre deux positions successives d'un filtre de convolution ; on dit « une convolution de stride 2 » ; le mot « pas » reste au pas d'un optimiseur et au pas de temps d'une séquence | 20 |
| kernel (dans le code : `kernel_size`) | noyau, filtre | dans la prose des CNN, on dit « noyau » ou « filtre » (DÉROGATION du BIBLE §22 ; voir « noyau (d'une convolution) ») | 21 |
| token | jeton, unité lexicale | morceau de texte (mot, sous-mot, caractère) traité par un modèle de langage | 1 |
| prompt | invite, instruction | texte donné en entrée à un modèle de langage | 1 |
| overfitting | surapprentissage, surajustement | le modèle apprend aussi le hasard de son échantillon : excellent sur l'entraînement, il généralise mal | 9 |
| underfitting | sous-apprentissage | le modèle n'apprend pas assez (trop simple, trop régularisé ou pas assez entraîné) : il se trompe déjà sur l'entraînement | 9 |
| benchmark | banc d'essai, référence | jeu de test standard et public pour comparer des méthodes (ImageNet) ; « banc d'essai » se dit en français pour le montage d'une comparaison (même protocole, mêmes données, mêmes mesures : voir « banc d'essai ») | 1 |
| notebook | carnet | document qui mêle texte, code exécutable et résultats (Jupyter, Colab) | 0A |
| accuracy | exactitude, taux de bonnes réponses | proportion de prédictions correctes | 1 |
| precision | précision (ambigu), valeur prédictive positive (VPP) | parmi les exemples prédits positifs, proportion vraiment positive : $\frac{TP}{TP + FP}$ | 3 |
| recall | rappel, sensibilité, taux de vrais positifs (TPR) | parmi les exemples vraiment positifs, proportion retrouvée : $\frac{TP}{TP + FN}$ | 3 |
| F1-score | score F1 | moyenne harmonique de la precision et du recall : $\frac{2 \cdot TP}{2 \cdot TP + FP + FN}$ | 3 |
| underflow | sous-dépassement, dépassement par le bas | nombre trop petit pour un `float`, arrondi à 0 sans erreur ni avertissement ; on l'évite en additionnant des logarithmes | 0B |
| prior | a priori, loi a priori | ce qu'on croit des hypothèses **avant** les nouvelles données : la distribution $P(H)$ | 4 |
| posterior | a posteriori, loi a posteriori | ce qu'on croit **après** l'observation : $P(H \mid O)$ ; il sert de prior à l'observation suivante | 4 |
| MAP | maximum a posteriori | l'hypothèse (la valeur du paramètre) de plus grand posterior ; avec un prior uniforme, c'est le maximum de vraisemblance | 4 |
| log-sum-exp | astuce du log-somme-exp | $\log\sum_j e^{\ell_j} = m + \log\sum_j e^{\ell_j - m}$, avec $m = \max_j \ell_j$ : normaliser des log-probabilités sans underflow (`scipy.special.logsumexp`) | 4 |

> ⚠️ **accuracy, precision et recall restent en anglais** : en français, « précision » peut désigner l'une ou l'autre notion.

## Termes dits en français

| Retenu | En anglais | Définition courte | Ch. |
|---|---|---|---|
| réseau de neurones | neural network | modèle fait de couches de neurones artificiels reliés entre eux | 1 |
| couche | layer | ensemble de neurones qui reçoivent les mêmes entrées | 1 |
| poids | weights | coefficients appris qui multiplient les entrées d'un neurone | 0B |
| biais | bias | nombre appris ajouté à la somme pondérée d'un neurone (à ne pas confondre avec un biais statistique) | 0B |
| neurone | neuron, unit | calcule une somme pondérée de ses entrées puis applique une fonction d'activation | 1 |
| fonction d'activation | activation function | fonction appliquée à la somme pondérée d'un neurone, $a = f(\mathbf{w}\cdot\mathbf{x} + b)$ ; non linéaire et dérivable dans les réseaux modernes (ReLU, GELU, SiLU, sigmoïde…), un seuil dans le perceptron | 10 |
| descente de gradient | gradient descent | méthode qui ajuste les poids par petits pas dans la direction qui fait baisser la loss | 0B |
| rétropropagation | backpropagation, backprop | algorithme qui calcule efficacement le gradient de la loss par rapport à tous les poids, couche par couche de la sortie vers l'entrée | 18 |
| entraînement | training | phase où le modèle ajuste ses poids à partir des données | 1 |
| validation croisée | cross-validation | évaluer un modèle en le réentraînant sur plusieurs découpages des données ; en k-fold, chaque exemple sert une fois de validation, et l'on moyenne les scores des tours | 8 |
| apprentissage supervisé | supervised learning | apprendre à partir d'exemples étiquetés | 1 |
| apprentissage non supervisé | unsupervised learning | trouver une structure dans des données sans labels | 1 |
| apprentissage par renforcement | reinforcement learning | apprendre par essais et erreurs grâce à des récompenses | 1 |
| matrice de confusion | confusion matrix | tableau qui croise les classes réelles et les classes prédites ; scikit-learn : vérité en lignes, labels triés | 3 |

## Termes ajoutés au fil des chapitres

| Retenu | Autre langue | Définition courte | Ch. |
|---|---|---|---|
| noyau | kernel | le programme qui exécute les cellules d'un notebook et garde les variables en mémoire (à ne pas confondre avec le *kernel* d'une convolution) | 0A |
| terminal | terminal, shell | fenêtre où l'on tape des commandes (`cd`, `python`, `git`) | 0A |
| chemin relatif / absolu | relative / absolute path | chemin qui part du dossier courant / de la racine du disque | 0A |
| variable | variable | nom qui désigne une valeur en mémoire | 0A |
| type | type | nature d'une valeur (`int`, `float`, `str`, `bool`, `list`…) | 0A |
| chaîne de caractères | string (`str`) | texte ; les f-strings (`f"{x:.1f}"`) y insèrent des valeurs | 0A |
| flottant | float | nombre à virgule, stocké avec une précision limitée | 0A |
| liste, tuple | list, tuple | séquences ordonnées : modifiable pour la liste, figée pour le tuple | 0A |
| dictionnaire | dictionary (`dict`) | associe des clés à des valeurs | 0A |
| ensemble | set | collection sans ordre ni doublon | 0A |
| mutable / immuable | mutable / immutable | qu'on peut modifier sur place (liste, dict, array) / non (int, str, tuple) | 0A |
| compréhension | comprehension | construction d'une liste, d'un dict ou d'un ensemble en une ligne : `[f(x) for x in xs if ...]` | 0A |
| fonction, paramètre, argument | function, parameter, argument | bloc de code réutilisable ; le paramètre est le nom dans la définition, l'argument la valeur passée à l'appel | 0A |
| portée | scope | zone du code où un nom est visible (locale à une fonction, ou globale) | 0A |
| fermeture | closure | fonction qui se souvient des variables de la fonction qui l'a créée | 0A |
| docstring | docstring | texte de documentation placé au début d'une fonction ou d'une classe | 0A |
| annotation de type | type hint | indication du type attendu : `def f(x: float) -> str` | 0A |
| exception | exception | erreur signalée par `raise`, rattrapée par `try` / `except` | 0A |
| pile d'appels | call stack | les appels de fonctions en cours, chacun en attente du suivant ; profondeur limitée (`RecursionError`) | 0A |
| traceback | trace de la pile d'appels | message d'erreur qui liste les appels en cours au moment de l'erreur (lire la dernière ligne d'abord) | 0A |
| module, paquet | module, package | fichier `.py` / dossier de modules qu'on importe ; un paquet installable se décrit par un `pyproject.toml` (B7) | 0A |
| classe, objet, méthode, attribut | class, object, method, attribute | modèle d'objets ; un objet ; une fonction d'un objet ; une valeur d'un objet | 0A |
| héritage | inheritance | une classe fille reprend et spécialise une classe mère (`super()`) | 0A |
| générateur | generator | fonction avec `yield`, qui produit ses valeurs une par une, à la demande | 0A |
| sérialiser | serialize | enregistrer un objet dans un fichier (JSON, pickle) pour le relire plus tard | 0A |
| expression régulière | regular expression (regex) | motif qui décrit du texte à chercher (`re.findall`) | 0A |
| array | tableau NumPy (`ndarray`) | tableau de nombres d'un seul type, de forme quelconque | 0A |
| forme | shape | tuple des tailles de chaque dimension d'un array : `(333, 4)` | 0A |
| axe | axis | une des dimensions d'un array ; `axis=0` = les lignes | 0A |
| vectorisation | vectorization | calculer sur un tableau entier plutôt qu'avec une boucle | 0A |
| broadcasting | diffusion | règle qui étire automatiquement des arrays de formes compatibles | 0A |
| vue / copie | view / copy | array qui partage la mémoire d'un autre / array indépendant | 0A |
| masque booléen | boolean mask | tableau de `True`/`False` qui sélectionne des éléments | 0A |
| graine | seed | nombre qui fixe la suite produite par un générateur aléatoire (reproductibilité) | 0A |
| DataFrame, Series | DataFrame, Series | tableau pandas à colonnes nommées ; une colonne | 0A |
| valeur manquante | missing value (NaN, `None`) | mesure absente ; NaN = *Not a Number* | 0A |
| one-hot | encodage one-hot, codage disjonctif | vecteur de 0 avec un seul 1, à la position de la classe | 0A |
| dépôt | repository (repo) | dossier suivi par git, avec tout son historique | 0A |
| commit | commit | photo enregistrée de fichiers, avec un message | 0A |
| branche | branch | ligne d'historique parallèle, fusionnée ensuite (`merge`) | 0A |
| pull request | demande de fusion | proposition de fusionner une branche, relue avant d'être acceptée (GitHub) | 0A |
| test unitaire | unit test | petite fonction qui vérifie automatiquement un comportement (pytest) | 0A |
| oracle | oracle (test) | implémentation de confiance (NumPy, scikit-learn, PyTorch) à laquelle on compare son code | 0A |
| stub | squelette | fonction dont seule la signature et la docstring sont écrites, à compléter | 0A |
| ordre de grandeur | order of magnitude | la puissance de 10 la plus proche d'un nombre : $2^{30} \approx 10^9$ | 0B |
| valeur absolue | absolute value | distance d'un nombre à 0 : $\lvert -3 \rvert = 3$ | 0B |
| partie entière (plancher / plafond) | floor / ceiling | plus grand entier $\le x$ / plus petit entier $\ge x$ : $\lfloor 2{,}7 \rfloor = 2$, $\lceil 2{,}1 \rceil = 3$, $\lceil 4 \rceil = 4$ | 0B |
| moyenne pondérée | weighted average | moyenne où chaque valeur compte selon son poids : $\frac{\sum_i w_i x_i}{\sum_i w_i}$ | 0B |
| moyenne mobile | moving average | moyenne des $k$ dernières valeurs d'une série, recalculée à chaque pas | 0B |
| suite géométrique, raison | geometric sequence, ratio | suite où l'on multiplie toujours par le même nombre $q$ : $u_n = u_0 \cdot q^n$ | 0B |
| factorielle | factorial | $n! = n \times (n - 1) \times \dots \times 1$ : les façons de ranger $n$ objets | 0B |
| coefficient binomial | binomial coefficient, « n choose k » | $\binom{n}{k}$ : les façons de choisir $k$ objets parmi $n$, sans ordre | 0B |
| cardinal | cardinality | nombre d'éléments d'un ensemble fini : $\lvert A \rvert$ | 0B |
| logarithme népérien | natural logarithm | $\ln$, le logarithme de base $e$ ; `np.log` en NumPy | 0B |
| sigmoïde | sigmoid, logistic function | $\sigma(x) = \frac{1}{1 + e^{-x}}$, courbe en S de 0 à 1 | 0B |
| tangente hyperbolique | hyperbolic tangent (tanh) | courbe en S de −1 à 1 : $\tanh(x) = 2\sigma(2x) - 1$ | 0B |
| logit | logit | inverse de la sigmoïde : $\ln\frac{p}{1 - p}$ ; le score avant la sigmoïde | 0B |
| planning en cosinus | cosine schedule, cosine annealing | learning rate qui décroît comme une demi-période de cosinus | 0B |
| composante | component, entry | un des nombres d'un vecteur | 0B |
| norme | norm | longueur d'un vecteur : $\lVert \mathbf{x} \rVert_2 = \sqrt{\sum_i x_i^2}$ (aussi L1, L∞) | 0B |
| produit scalaire | dot product, inner product | $\mathbf{a} \cdot \mathbf{b} = \sum_i a_i b_i$, un nombre | 0B |
| similarité cosinus | cosine similarity | cosinus de l'angle entre deux vecteurs, entre −1 et 1 ; ignore leur longueur | 0B |
| orthogonaux | orthogonal | de produit scalaire nul (perpendiculaires) | 0B |
| produit de Hadamard | element-wise product, Hadamard product | $\mathbf{a} \odot \mathbf{b}$ : produit composante par composante (`a * b`) | 0B |
| transposée | transpose | matrice dont les lignes sont les colonnes de la matrice de départ ($\mathbf{A}^\top$, `A.T`) | 0B |
| produit matriciel | matrix multiplication (matmul) | $(\mathbf{A}\mathbf{B})_ {ij}$ = ligne $i$ de $\mathbf{A}$ · colonne $j$ de $\mathbf{B}$ (`A @ B`) | 0B |
| matrice identité | identity matrix | $\mathbf{I}$ : des 1 sur la diagonale, 0 ailleurs ; $\mathbf{A}\mathbf{I} = \mathbf{A}$ | 0B |
| inverse, déterminant | inverse, determinant | $\mathbf{M}^{-1}\mathbf{M} = \mathbf{I}$ ; existe si et seulement si $\det \mathbf{M} \neq 0$ | 0B |
| taux d'accroissement | difference quotient | $\frac{f(a + h) - f(a)}{h}$ : pente de la sécante | 0B |
| dérivée | derivative | pente de la tangente : $f'(a)$ | 0B |
| règle de la chaîne | chain rule | $(g \circ f)' = (g' \circ f) \times f'$ : on multiplie les dérivées des étapes | 0B |
| dérivée partielle | partial derivative | dérivée par rapport à une variable, les autres étant fixées : $\frac{\partial f}{\partial x}$ | 0B |
| gradient | gradient | vecteur des dérivées partielles ; direction de plus forte montée | 0B |
| ligne de niveau | level curve, contour line | points où une fonction de deux variables garde la même valeur | 0B |
| graphe de calcul | computational graph | schéma des étapes d'un calcul ; la dérivée est la somme sur les chemins | 0B |
| événement, issue | event, outcome | une issue est un résultat possible ; un événement, un ensemble d'issues | 0B |
| indépendance | independence | $P(A \cap B) = P(A) \cdot P(B)$ : savoir que l'un est arrivé ne change rien à l'autre | 0B |
| variable aléatoire | random variable | nombre qui dépend du résultat d'une expérience aléatoire | 0B |
| espérance | expected value, expectation | moyenne des valeurs pondérée par leurs probabilités : $\mathbb{E}[X]$ | 0B |
| variance, écart-type | variance, standard deviation | dispersion autour de l'espérance ; l'écart-type est sa racine | 0B |
| loi des grands nombres | law of large numbers | la fréquence observée tend vers la probabilité quand on répète l'expérience | 0B |
| baseline | modèle de référence | le modèle le plus simple (par exemple, prédire toujours la moyenne ou la classe la plus fréquente), à battre | 0A, 13 |
| log-probabilité, vraisemblance | log-probability, likelihood | logarithme d'une probabilité ; probabilité des données selon le modèle | 0B |
| pente centrée | central difference | estimation de $f'(a)$ par $\frac{f(a + h) - f(a - h)}{2h}$ | 0B |
| vérification du gradient | gradient checking, gradient check | comparer une dérivée calculée (à la main ou par rétropropagation) à une pente numérique | 0B, 18 |
| produit extérieur | outer product | $\mathbf{u}\mathbf{v}^\top$ : la matrice de tous les produits $u_i v_j$ | 0B |
| sac de mots | bag of words | représentation d'un texte par le nombre d'occurrences de chaque mot d'un vocabulaire | 0B |
| échantillon | sample | une observation du dataset : une ligne du tableau (un manchot, une image) | 1 |
| système expert | expert system | programme qui applique des règles écrites à la main d'après des experts humains | 1 |
| feature engineering | ingénierie des features | fabriquer à la main les indices (features, règles) qu'un programme doit surveiller | 1 |
| feature learning | apprentissage des features | un réseau profond apprend lui-même les features utiles, au lieu qu'on les fabrique | 1 |
| paramètre (d'un modèle) | parameter | valeur apprise par l'algorithme pendant l'entraînement (un poids, un seuil) | 1 |
| hyperparamètre | hyperparameter | réglage choisi avant l'entraînement (learning rate, nombre d'epochs, `max_depth`) | 1 |
| modèle | model | la structure d'un programme plus les valeurs de ses paramètres : une représentation simplifiée des données | 1 |
| capacité | capacity, representational power | richesse de ce qu'un modèle peut représenter | 1 |
| généralisation | generalization | le fait de réussir sur des données nouvelles, pas seulement sur les exemples appris | 1 |
| jeu d'entraînement / jeu de test | training set / test set | les exemples qui servent à apprendre / ceux mis de côté pour mesurer la généralisation | 1 |
| déployer | deploy | mettre un modèle en service pour de vrais utilisateurs | 1 |
| classifieur, classe | classifier, class | modèle qui range chaque échantillon dans une catégorie (une classe) d'une liste connue | 1 |
| classification / régression | classification / regression | prédire une catégorie / prédire une quantité (un nombre qui se mesure) | 1 |
| régression vers la moyenne | regression to the mean | une valeur extrême est en moyenne suivie d'une valeur moins extrême (Galton, 1886) | 1 |
| taux d'erreur | error rate | proportion de prédictions fausses : $1 - \text{accuracy}$ | 1 |
| interpolation linéaire | linear interpolation | estimer une valeur manquante sur la droite qui relie ses deux voisines | 1 |
| clustering | partitionnement, regroupement | former des groupes d'échantillons qui se ressemblent, sans labels | 1 |
| débruitage | denoising, noise reduction | retirer le bruit d'un échantillon, ou combler ses valeurs manquantes | 1 |
| réduction de dimension | dimensionality reduction | décrire les échantillons avec moins de features, en gardant l'essentiel | 1 |
| générateur (modèle génératif) | generator, generative model | modèle qui fabrique de nouvelles données ressemblant aux exemples ; dans un GAN, le réseau qui transforme un bruit $\mathbf{z}$ en un échantillon $G(\mathbf{z})$, sans voir de données réelles | 1, 27 |
| apprentissage auto-supervisé | self-supervised learning | la cible est fabriquée à partir de l'entrée elle-même (le mot suivant, une zone masquée, l'entrée à recopier) : pas de labels humains ; à distinguer du semi-supervisé (quelques exemples avec label, beaucoup sans) | 1, 25 |
| apprentissage semi-supervisé | semi-supervised learning | apprendre avec peu d'exemples étiquetés et beaucoup de non étiquetés | 1 |
| agent, environnement, action, récompense | agent, environment, action, reward | vocabulaire du renforcement : qui décide ; le reste du monde ; son choix ; le nombre qui évalue ce choix | 1 |
| exploration / exploitation | exploration / exploitation | essayer d'autres actions / refaire la meilleure connue : le compromis du renforcement | 1 |
| bandit manchot | multi-armed bandit | choisir sans cesse entre plusieurs options au gain inconnu (le cuisinier de 1.22, ch. 11) | 1 |
| deep learning | apprentissage profond | construire des modèles en couches de neurones empilées, qui apprennent leurs propres features | 1 |
| couche dense | dense layer, fully connected layer ; couche pleine, couche entièrement connectée | couche dont chaque neurone reçoit toutes les valeurs de la couche précédente | 1 |
| GPU, TPU, NPU | GPU, TPU, NPU | processeurs spécialisés qui font des milliers de calculs en parallèle (graphique, tensoriel, neuronal) | 1 |
| fuite de données | data leakage | le modèle, ou les choix qui l'ont construit, profitent d'une information qu'ils n'auraient pas en usage réel : le plus souvent venue du jeu de test (statistiques, doublons, choix faits en le regardant), parfois une feature connue seulement après la prédiction ; le score devient trop beau | 1, 8 |
| data card | fiche de données | fiche d'un dataset : provenance, licence, taille, variables, biais et limites | 1 |
| bigramme | bigram | paire de symboles consécutifs (deux caractères, deux mots) | 1 |
| LLM | grand modèle de langage (large language model) | très grand réseau pré-entraîné à prédire le token suivant sur d'immenses textes, puis aligné | 1 |
| alignement, RLHF | alignment, reinforcement learning from human feedback | ajuster un LLM sur des préférences humaines, par renforcement ou des méthodes voisines (DPO) | 1 |
| modèle de fondation | foundation model | modèle géant entraîné une fois sur des données très variées, sans viser une tâche précise, puis réutilisé pour de nombreuses tâches (R. Bommasani et coll., 2021) : LLM, DINOv2, CLIP (bonus B1) | 1 |
| modèle de diffusion | diffusion model | générateur qui apprend à reconstruire une image à partir d'une version bruitée | 1 |
| machine learning (ML) | apprentissage automatique | ensemble des méthodes qui apprennent à partir d'exemples au lieu d'appliquer des règles écrites à la main | 1 |
| jeu de validation | validation set | exemples mis de côté pour comparer des modèles et régler les hyperparamètres, sans toucher au jeu de test | 1 |
| arbre de décision | decision tree | modèle qui pose une suite de questions du type « bec ≤ 40 mm ? » et en déduit une classe (ou une valeur, en régression) ; construit de façon gloutonne en maximisant le gain d'impureté | 1, 13 |
| k-means | k-moyennes | algorithme de clustering qui répartit les échantillons en $k$ groupes autour de $k$ centres (ch. 7) | 1 |
| CPU | processeur central (Central Processing Unit) | le processeur principal d'un ordinateur, polyvalent mais peu parallèle | 1 |
| pré-entraînement | pre-training | premier entraînement, long et général (souvent auto-supervisé), avant un ajustement à une tâche précise | 1 |
| Transformer | Transformer | architecture de réseau fondée sur un mécanisme d'attention, à la base des LLM (2017, bonus B3) | 1 |
| RAG | retrieval-augmented generation, génération augmentée par recherche | donner à un LLM des documents trouvés par une recherche, à consulter avant de répondre (bonus B4) | 1 |
| LoRA | low-rank adaptation | méthode de fine-tuning léger qui n'entraîne que de petites matrices ajoutées au modèle (bonus B4) | 1 |
| hallucination | hallucination | affirmation fausse produite avec aplomb par un modèle génératif | 1 |
| moyenne, médiane, mode | mean, median, mode | le centre d'une liste : somme divisée par l'effectif ; valeur du milieu une fois triée ; valeur la plus fréquente | 2 |
| robuste | robust | se dit d'une statistique peu sensible aux valeurs extrêmes (la médiane l'est, pas la moyenne) | 2 |
| distribution de probabilité, loi | probability distribution | façon de répartir une probabilité totale de 1 entre les valeurs possibles | 2 |
| normaliser (une distribution) | normalize | diviser par le total pour obtenir une somme de 1 (au ch. 12, le mot désigne aussi une mise à l'échelle) | 2 |
| fonction de masse (pmf) | probability mass function | loi discrète : la probabilité de chaque valeur | 2 |
| densité (pdf) | probability density function | loi continue : courbe dont l'aire entre deux bornes est une probabilité ; elle peut dépasser 1 | 2 |
| tirage | draw, sample | produire une valeur au hasard selon une loi | 2 |
| pseudo-aléatoire, générateur | pseudo-random, pseudo-random number generator (PRNG) | suite calculée qui imite le hasard ; même graine, même suite | 2 |
| loi uniforme | uniform distribution | toutes les valeurs d'un intervalle (ou d'une liste) ont la même chance | 2 |
| loi normale, gaussienne | normal distribution, Gaussian distribution | la « courbe en cloche », définie par sa moyenne $\mu$ et son écart-type $\sigma$ | 2 |
| règle 68-95-99,7 | 68-95-99.7 rule, three-sigma rule | pour une loi normale, part des valeurs à moins de 1, 2 et 3 écarts-types de la moyenne | 2 |
| loi de Bernoulli | Bernoulli distribution | variable qui vaut 1 avec la probabilité $p$, 0 sinon | 2 |
| loi catégorielle, multinoulli | categorical distribution | une issue parmi $K$, chacune avec sa probabilité ; codée par un indice ou un vecteur one-hot | 2 |
| ddof | delta degrees of freedom | le diviseur d'une variance est $n - \mathrm{ddof}$ : 0 divise par $n$, 1 par $n - 1$ | 2 |
| percentile, quantile, quartile | percentile, quantile, quartile | valeur sous laquelle se trouve une part donnée des données (quartiles : 25 %, 50 %, 75 %) | 2 |
| z-score, standardiser | z-score, standardize | nombre d'écarts-types entre une valeur et la moyenne ; standardiser, c'est remplacer chaque valeur par son z-score | 2 |
| i.i.d. | independent and identically distributed | des variables indépendantes qui suivent toutes la même loi | 2 |
| tirage avec remise, sans remise | sampling with replacement, without replacement | l'élément tiré peut ressortir / sort au plus une fois | 2 |
| population, échantillon (en statistique) | population, sample | l'ensemble qu'on veut décrire / les observations qu'on a mesurées (au ch. 1, « échantillon » désigne une seule ligne) | 2 |
| bootstrap, rééchantillon | bootstrap, bootstrap sample | tirer $n$ éléments parmi $n$ avec remise, pour mesurer la variabilité d'une statistique (ch. 2) ou entraîner les membres d'un bagging (ch. 14) | 2, 14 |
| intervalle de confiance | confidence interval | intervalle construit par une méthode qui contient la vraie valeur dans, par exemple, 95 % des cas | 2 |
| biais d'échantillonnage | sampling bias, selection bias | échantillon qui ne ressemble pas à la population visée ; aucun calcul ne le corrige | 2 |
| malédiction de la dimension, fléau de la dimension | curse of dimensionality | en grande dimension, les données sont toujours clairsemées (la densité $n / b^d$ s'effondre) et les distances trompeuses | 2, 7 |
| histogramme | histogram | barres qui comptent les valeurs tombant dans des intervalles de même largeur | 2 |
| nuage de points | scatter plot | graphique avec un point par individu et une variable par axe | 2 |
| covariance | covariance | moyenne des produits des écarts à la moyenne de deux variables : leur tendance à varier ensemble | 2 |
| corrélation (de Pearson) | Pearson correlation coefficient | covariance divisée par les deux écarts-types : entre −1 et 1, sans unité, mesure le lien linéaire | 2 |
| matrice de covariance, de corrélation | covariance matrix, correlation matrix | tableau des covariances (ou des corrélations) de toutes les paires de colonnes | 2 |
| variable de confusion | confounder, confounding variable | troisième variable qui influence les deux autres et crée une corrélation sans causalité | 2 |
| analyse exploratoire | exploratory data analysis (EDA) | regarder les données (histogrammes, nuages de points, statistiques) avant de les modéliser | 2 |
| quartet d'Anscombe, Datasaurus | Anscombe's quartet, Datasaurus Dozen | jeux de points aux statistiques identiques mais aux nuages très différents | 2 |
| erreur type | standard error | écart-type d'une statistique d'un échantillon à l'autre ; pour une moyenne, $\sigma/\sqrt{n}$ ; le bootstrap l'estime avec un seul échantillon | 2 |
| couverture (d'un intervalle) | coverage | part des répétitions où l'intervalle de confiance contient la vraie valeur ; elle devrait égaler le niveau annoncé (95 %) | 2 |
| bruit de Monte-Carlo | Monte Carlo error | variation d'un résultat obtenu par tirages au hasard ; elle diminue quand on fait plus de tirages | 2 |
| BCa | bias-corrected and accelerated bootstrap | intervalle bootstrap qui corrige les percentiles du biais et de l'asymétrie ; méthode par défaut de `scipy.stats.bootstrap` | 2 |
| contraste des distances | relative contrast | écart relatif $(d_{\max} - d_{\min})/d_{\min}$ entre la plus grande et la plus petite distance d'un point aux autres ; il s'effondre en grande dimension | 2 |
| paradoxe de Simpson | Simpson's paradox | une corrélation qui change de signe quand on sépare les données en groupes (longueur et épaisseur du bec des manchots : corrélation négative sur l'ensemble, positive dans chaque espèce) | 2 |
| point influent | influential point | point isolé qui, à lui seul, déplace beaucoup une droite ajustée ou une corrélation | 2 |
| probabilité conditionnelle | conditional probability | $P(A \mid B) = \frac{P(A, B)}{P(B)}$ : probabilité de A quand on sait déjà que B s'est produit | 3 |
| probabilité jointe | joint probability | $P(A, B)$ : probabilité que A et B se produisent tous les deux | 3 |
| probabilité simple, marginale | simple probability, marginal probability | probabilité d'un seul événement ; « marginale » parce qu'elle se lit dans les marges (totaux) d'une table de contingence | 3 |
| règle du produit | product rule | $P(A, B) = P(A \mid B) \cdot P(B) = P(B \mid A) \cdot P(A)$ | 3 |
| formule des probabilités totales | law of total probability | $P(A) = \sum_b P(A \mid B = b) \cdot P(B = b)$ | 3 |
| table de contingence | contingency table, cross-tabulation | comptages croisés de deux variables catégorielles (`pd.crosstab`) | 3 |
| vérité terrain | ground truth | le label qu'on tient pour correct (il peut contenir des erreurs), auquel on compare les prédictions | 3 |
| classe positive, négative | positive class, negative class | la classe qu'on cherche à détecter (spam, maladie), et l'autre ; pas un jugement de valeur | 3 |
| frontière de décision | decision boundary | limite, dans l'espace des features, entre les régions prédites positives et négatives | 3 |
| vrai positif, faux positif, faux négatif, vrai négatif | true positive (TP), false positive (FP), false negative (FN), true negative (TN) | les quatre cases d'une matrice de confusion binaire ; le second mot est la prédiction | 3 |
| spécificité | specificity, true negative rate (TNR) | parmi les négatifs réels, proportion bien reconnue : $\frac{TN}{TN + FP}$ | 3 |
| valeur prédictive négative (VPN) | negative predictive value (NPV) | parmi les prédictions négatives, proportion juste : $\frac{TN}{TN + FN}$ | 3 |
| taux de faux positifs, de faux négatifs | false positive rate (FPR, fall-out), false negative rate (FNR, miss rate) | $1 - \text{spécificité}$ et $1 - \text{recall}$ | 3 |
| taux de fausses découvertes, de fausses omissions | false discovery rate (FDR), false omission rate (FOR) | $1 - \text{precision}$ et $1 - \text{NPV}$ | 3 |
| prévalence, taux de base | prevalence, base rate | proportion de positifs dans la population | 3 |
| erreur du taux de base | base rate fallacy | oublier la prévalence : croire qu'un test positif « fiable à 99 % » veut dire 99 % de chances d'être malade | 3 |
| fréquences naturelles, arbre des fréquences naturelles | natural frequencies, natural frequency tree | raisonner en effectifs (sur 10 000 personnes…) plutôt qu'en probabilités, avec un arbre | 3 |
| balanced accuracy | accuracy équilibrée | moyenne des recalls de chaque classe ; en binaire, $\frac{\text{recall} + \text{spécificité}}{2}$ | 3 |
| MCC | Matthews correlation coefficient | corrélation entre vérité et prédiction, de −1 à 1, qui utilise les quatre cases | 3 |
| F-beta | F-beta score | moyenne harmonique pondérée : $\beta > 1$ favorise le recall, $\beta < 1$ la precision | 3 |
| moyenne harmonique | harmonic mean | $\frac{2ab}{a + b}$ : inverse de la moyenne des inverses ; colle au plus petit des deux nombres | 3 |
| moyenne macro, micro, pondérée | macro, micro, weighted average | combiner une mesure sur plusieurs classes : moyenne simple, comptages additionnés, ou moyenne pondérée par le support | 3 |
| un-contre-tous (OvR) | one-versus-rest, one-vs-all (OvA) | $K$ classifieurs binaires « la classe $k$ contre toutes les autres », chacun sur toutes les données ; on prédit la classe de plus grand score (au ch. 3, chaque classe devient tour à tour la classe positive pour calculer ses mesures) | 3, 7 |
| support (d'une classe) | support | nombre d'exemples réels de cette classe dans les données évaluées | 3 |
| score, seuil de décision | score, decision threshold | nombre donné par un classifieur, et valeur à partir de laquelle on prédit « positif » | 3 |
| courbe ROC | ROC curve (receiver operating characteristic) | taux de vrais positifs en fonction du taux de faux positifs, pour tous les seuils | 3 |
| AUC | area under the (ROC) curve | aire sous la courbe ROC : probabilité qu'un positif tiré au hasard ait un score plus élevé qu'un négatif | 3 |
| courbe precision-recall | precision-recall curve | precision en fonction du recall, pour tous les seuils ; à montrer à côté de la ROC quand les positifs sont rares | 3 |
| average precision (AP) | précision moyenne | aire en escalier sous la courbe precision-recall : $\sum_j (R_j - R_{j-1}) \cdot P_j$ | 3 |
| méthode des trapèzes | trapezoidal rule | aire sous une courbe approchée par des trapèzes entre points consécutifs | 3 |
| calibration, calibré | calibration, calibrated | un modèle est calibré si, parmi les cas annoncés à $p$, une proportion $p$ est positive | 3 |
| diagramme de fiabilité | reliability diagram | fréquence observée des positifs en fonction de la probabilité annoncée, par intervalles | 3 |
| méthode de Monte-Carlo | Monte Carlo method | estimer une quantité (une aire, une probabilité) par la moyenne de nombreux tirages au hasard ; l'erreur typique diminue comme $1/\sqrt{n}$ | 3 |
| test de confirmation | confirmatory test | second test, plus fiable, fait aux seuls positifs d'un dépistage : il augmente la precision | 3 |
| point de fonctionnement | operating point | le seuil (ou le nombre d'alertes) auquel un classifieur sera vraiment utilisé ; le meilleur modèle peut en dépendre | 3 |
| ligne de base d'une courbe precision-recall | PR baseline | precision d'un classifieur au hasard : la prévalence, quel que soit le seuil | 3 |
| score de Brier | Brier score | $\frac{1}{n}\sum_i (p_i - y_i)^2$ : écart quadratique moyen entre probabilité annoncée et résultat 0/1 | 3 |
| fréquentiste, bayésien | frequentist, Bayesian | deux lectures de la probabilité : une fréquence limite sur des expériences répétées, ou un degré de certitude, qui peut porter sur un paramètre inconnu | 4 |
| hypothèse, observation | hypothesis, observation | ce dont on cherche la probabilité (« la pièce est truquée ») et ce qu'on a vu (« face ») ; notées $H$ et $O$ dans la fiche du ch. 4 | 4 |
| règle de Bayes, théorème de Bayes | Bayes' rule, Bayes' theorem | $P(H \mid O) = \frac{P(O \mid H) \cdot P(H)}{P(O)}$ : passer de la vraisemblance au posterior grâce au prior | 4 |
| vraisemblance (d'une hypothèse) | likelihood | $P(O \mid H)$ : probabilité de l'observation si l'hypothèse est vraie ; les vraisemblances de plusieurs hypothèses n'ont pas à sommer à 1 | 4 |
| évidence | evidence, marginal likelihood | $P(O) = \sum_j P(O \mid H_j) \cdot P(H_j)$ : probabilité de l'observation, toutes hypothèses confondues ; faux ami, ni une preuve ni une chose évidente | 4 |
| biais (d'une pièce) | bias (of a coin) | probabilité qu'une pièce tombe sur face, notée $\theta$ ; rien à voir avec le biais d'un neurone, ni avec un biais d'échantillonnage, ni avec le biais statistique d'un estimateur (ch. 9) | 4 |
| mise à jour bayésienne, séquentielle | Bayesian updating, sequential updating | appliquer la règle de Bayes observation après observation : le posterior de l'une devient le prior de la suivante | 4 |
| indépendance conditionnelle | conditional independence | indépendance **sachant** une autre variable : $P(o_1, o_2 \mid H) = P(o_1 \mid H) \cdot P(o_2 \mid H)$ ; elle n'entraîne pas l'indépendance tout court | 4, 13 |
| cote | odds | $\frac{P(H)}{P(\text{non } H)}$ : une probabilité de 0,8 donne une cote de 4 (« 4 contre 1 ») ; $P = \frac{\text{cote}}{1 + \text{cote}}$ | 4 |
| rapport de vraisemblance | likelihood ratio | $\frac{P(O \mid H_1)}{P(O \mid H_2)}$ : le facteur par lequel l'observation multiplie la cote de $H_1$ contre $H_2$ | 4 |
| erreur du procureur | prosecutor's fallacy | confondre $P(O \mid H)$ et $P(H \mid O)$ : « un innocent a une chance sur un million de correspondre » ne veut pas dire « l'accusé a une chance sur un million d'être innocent » | 4 |
| intervalle de crédibilité | credible interval | intervalle qui contient le paramètre avec une probabilité donnée (95 %), sachant les données ; « à queues égales » s'il laisse la même probabilité de chaque côté | 4 |
| loi Beta | Beta distribution | loi continue sur $[0, 1]$, de densité proportionnelle à $\theta^{a-1}(1 - \theta)^{b-1}$ ; posterior du biais d'une pièce sous un prior uniforme : $\mathrm{Beta}(h + 1, t + 1)$ | 4 |
| prior conjugué | conjugate prior | prior pour lequel le posterior reste dans la même famille de lois : un prior Beta donne un posterior Beta | 4 |
| règle de succession de Laplace | rule of succession | avec un prior uniforme, après $h$ succès en $n$ essais, la probabilité du succès suivant vaut $\frac{h + 1}{n + 2}$ | 4 |
| nombre dénormalisé | subnormal number, denormal number | `float64` positif plus petit que $2{,}2 \times 10^{-308}$ : il perd des chiffres, jusqu'à environ $5 \times 10^{-324}$ ; en dessous, c'est 0 | 4 |
| grille (d'hypothèses) | grid | valeurs régulièrement espacées d'un paramètre, chacune traitée comme une hypothèse ; leur nombre explose avec la dimension | 4 |
| analyse de sensibilité | sensitivity analysis | refaire un calcul avec plusieurs choix raisonnables (plusieurs priors, par exemple) pour vérifier que la conclusion n'en dépend pas trop | 4 |
| test séquentiel, règle d'arrêt | sequential test, stopping rule | décider après chaque observation de s'arrêter ou de continuer, par exemple dès qu'une hypothèse dépasse 0,95 (A. Wald) | 4 |
| paramètre de nuisance | nuisance parameter | paramètre nécessaire au modèle, mais qui n'intéresse pas en lui-même ; l'approche bayésienne en fait la moyenne (elle le marginalise) | 4 |
| programmation probabiliste | probabilistic programming | décrire un modèle et laisser une bibliothèque (PyMC, Stan) produire des échantillons du posterior | 4 |
| MCMC | Markov chain Monte Carlo (méthodes de Monte-Carlo par chaînes de Markov) | algorithmes qui tirent des échantillons du posterior quand une grille est impossible (trop de paramètres) | 4 |
| refactoriser | refactor | réécrire du code sans changer ce qu'il fait, pour le rendre plus simple et plus sûr (une fonction testée plutôt que trois copies) | 4 |
| courbe continue, lisse, univoque | continuous, smooth, single-valued curve | les trois règles du livre (ch. 5) : sans saut, sans point anguleux, une seule valeur par abscisse ; ajoutons « jamais verticale » ; alors chaque point a une seule dérivée, finie | 5 |
| point anguleux | corner, kink (*cusp* dans le livre) | point où la pente à gauche et la pente à droite diffèrent, comme $\vert x\vert$ ou ReLU en 0 ; le point de rebroussement (*cusp* au sens strict) est un cas plus pointu | 5 |
| extremum local, extremum global | local extremum, global extremum | la plus grande (ou plus petite) valeur dans un voisinage, ou sur tout le domaine ; la valeur d'un extremum global est unique, mais elle peut être atteinte en plusieurs points | 5 |
| sécante | secant | droite qui passe par deux points d'une courbe ; quand les deux points se rapprochent, elle tend vers la tangente | 5 |
| différence finie (avant, arrière, centrée) | finite difference (forward, backward, central) | pente approchée avec un pas $h$ : $\frac{f(x + h) - f(x)}{h}$, $\frac{f(x) - f(x - h)}{h}$, $\frac{f(x + h) - f(x - h)}{2h}$ ; la centrée a une erreur en $h^2$, les deux autres en $h$ | 5 |
| erreur de troncature | truncation error | l'erreur de la formule elle-même (le pas $h$ n'est pas nul) ; elle diminue avec $h$ | 5 |
| erreur d'arrondi | round-off error | l'erreur due aux flottants, qui ne gardent qu'environ 16 chiffres ; dans une différence finie, elle grandit comme $\frac{\varepsilon}{h}$ quand $h$ diminue | 5 |
| epsilon machine | machine epsilon | précision relative d'un `float64`, environ $2{,}2 \times 10^{-16}$ (`np.finfo(float).eps`) | 5 |
| annulation catastrophique | catastrophic cancellation | perte de chiffres exacts quand on soustrait deux nombres presque égaux : il ne reste que les derniers chiffres, ceux qui portent l'erreur d'arrondi | 5 |
| dérivée seconde, courbure | second derivative, curvature | dérivée de la dérivée : positive dans une cuvette (convexe), négative sous un dôme (concave) ; différence seconde $\frac{f(x + h) - 2f(x) + f(x - h)}{h^2}$ | 5 |
| point critique, point stationnaire | critical point, stationary point | point où la dérivée (le gradient) s'annule : maximum, minimum, point selle ou plateau | 5 |
| point d'inflexion à tangente horizontale | stationary inflection point | point de pente nulle où la courbe continue de monter (ou de descendre), comme $x^3$ en 0 ; le livre l'appelle *plateau* | 5 |
| point selle, col | saddle point | point critique où la surface monte dans certaines directions et descend dans d'autres, comme $x^2 - y^2$ en $(0, 0)$ | 5 |
| plateau | plateau | zone où la surface est presque plate : la descente y avance à tout petits pas, et la loss semble avoir convergé | 5 |
| pente dans une direction, dérivée directionnelle | directional derivative | $\nabla f(\mathbf{x}) \cdot \mathbf{u}$ pour un vecteur unitaire $\mathbf{u}$ : maximale dans le sens du gradient, nulle le long d'une ligne de niveau | 5 |
| montée de gradient | gradient ascent | $\mathbf{x} \leftarrow \mathbf{x} + \eta \cdot \nabla f(\mathbf{x})$ : la descente de gradient pour chercher un maximum (`maximize=True` dans `torch.optim.SGD`) | 5 |
| matrice hessienne | Hessian matrix | matrice des dérivées secondes d'une fonction de plusieurs variables ; les signes de ses valeurs propres classent un point critique (ch. 19) | 5 |
| conditionnement | conditioning | rapport entre la plus forte et la plus faible courbure : une surface mal conditionnée (une vallée étroite comme Rosenbrock) force un petit learning rate et ralentit la descente | 5 |
| fonction de Rosenbrock | Rosenbrock function | $(a - x)^2 + b \cdot (y - x^2)^2$, de minimum $(a, a^2)$ au fond d'une vallée étroite et courbe : le banc d'essai classique des optimiseurs | 5 |
| différentiation automatique | automatic differentiation, autodiff | calcul exact (aux arrondis près) d'une dérivée en enregistrant les opérations élémentaires et en appliquant la règle de la chaîne ; en mode inverse, pour quelques évaluations, quel que soit le nombre de paramètres | 5 |
| tenseur | tensor | le tableau de PyTorch, l'équivalent d'un tableau NumPy ; avec `requires_grad=True`, PyTorch enregistre les opérations faites avec lui | 5 |
| sous-gradient | subgradient | en un point anguleux d'une fonction convexe, toute pente comprise entre la pente de gauche et celle de droite ; selon la documentation de PyTorch, celle de plus petite norme (0 pour `torch.relu` en 0), mais chaque opération a sa convention (`torch.clamp` : 1, `torch.maximum` : 0,5 ; 5.21) | 5 |
| test de propriétés | property-based testing | tester une propriété vraie pour beaucoup d'entrées (par exemple, la forme du gradient) plutôt qu'une seule valeur calculée à la main ; *Hypothesis* choisit lui-même les entrées | 5 |
| information (de Shannon), surprise | self-information, surprisal | $-\log_2 p$ : ce qu'apprend un événement de probabilité $p$ ; nulle pour un événement certain, elle s'additionne pour des événements indépendants ; elle ne dépend pas du sens du message | 6 |
| bit (d'information) | bit, shannon (Sh) | unité d'information, avec le logarithme en base 2 ; à distinguer du chiffre binaire, qui peut porter un bit ou moins | 6 |
| nat | nat | unité d'information avec le logarithme népérien : 1 nat $\approx 1{,}443$ bit ; l'unité des losses de PyTorch et de scikit-learn | 6 |
| contexte global, contexte local | global context, local context | ce que l'émetteur et le récepteur partagent avant le message (la langue, la culture, un prior) ; les symboles qui le précèdent dans le message | 6 |
| code de longueur fixe | fixed-length code | chaque symbole reçoit un mot de même longueur : $\lceil \log_2 N \rceil$ bits pour $N$ symboles | 6 |
| code à longueur variable, code adaptatif | variable-length code (*variable-bitrate code* dans le livre) | mots courts pour les symboles fréquents, longs pour les rares : le Morse, le code de Huffman | 6 |
| code préfixe | prefix code, prefix-free code | aucun mot de code n'est le début d'un autre : une suite de bits se lit sans séparateur | 6 |
| inégalité de Kraft | Kraft inequality | $\sum_i 2^{-\ell_i} \le 1$ pour les longueurs d'un code préfixe binaire ; égalité pour un code complet | 6 |
| code de Huffman | Huffman code | le meilleur code préfixe symbole par symbole : on fusionne les deux groupes les moins probables jusqu'à n'en avoir qu'un ; $H \le \bar{L} < H + 1$ | 6 |
| entropie (de Shannon) | (Shannon) entropy | surprise moyenne d'une distribution, $-\sum_i p_i \log_2 p_i$ : 0 pour une issue certaine, au plus $\log_2 n$ (loi uniforme) ; la borne inférieure du nombre moyen de bits par symbole de tout code, qu'on approche en codant de longs blocs | 6 |
| cross-entropy | entropie croisée | $-\sum_i p_i \log_2 q_i$ : coût moyen de données tirées de $p$ envoyées avec un code fait pour $q$ ; la loss de la classification | 6 |
| divergence KL, divergence de Kullback-Leibler | KL divergence, relative entropy | $\mathrm{KL}(p \parallel q) = H(p, q) - H(p)$ : le surcoût du mauvais code ; positive, nulle seulement si $q = p$, pas symétrique ; on écrit $\mathrm{KL}(\text{données} \parallel \text{modèle})$ | 6 |
| divergence de Jensen-Shannon | Jensen-Shannon divergence | moyenne des KL de $p$ et de $q$ vers leur mélange $\frac{p + q}{2}$ : symétrique, toujours finie, au plus 1 bit ; sa racine est une distance | 6 |
| taux de compression | compression ratio | taille comprimée divisée par la taille d'origine (dans le livre : bits du code adaptatif sur bits du code fixe) ; certains auteurs prennent l'inverse | 6 |
| compression sans perte | lossless compression | on retrouve exactement les données d'origine (zlib, ZIP, PNG, FLAC) | 6 |
| lissage de Laplace | Laplace smoothing, add-one smoothing | ajouter un pseudo-compte $\alpha$ à chaque élément d'un vocabulaire avant de normaliser, $\frac{n_i + \alpha}{n + \alpha V}$ : plus aucune probabilité nulle | 6 |
| log loss | log loss, logistic loss | moyenne des $-\ln$ de la probabilité donnée à la vraie classe : la cross-entropy d'un classifieur, en nats | 6 |
| perplexité | perplexity | $e^{\text{loss moyenne par token en nats}}$ : un nombre de choix équivalent ; ne se compare qu'avec le même tokenizer et les mêmes données | 6 |
| entropie conditionnelle | conditional entropy | surprise moyenne d'un symbole quand on connaît son contexte (la lettre précédente) ; jamais plus grande que l'entropie | 6 |
| modèle unigramme, bigramme, trigramme | unigram, bigram, trigram model | modèle qui prédit chaque symbole sans contexte, sachant le précédent, sachant les deux précédents | 6 |
| codage arithmétique | arithmetic coding | code tout un message presque au prix de sa surprise totale, sans arrondir symbole par symbole : il transforme un modèle de prédiction en compresseur | 6 |
| ANS | asymmetric numeral systems | famille de codes aussi efficaces que le codage arithmétique, et plus rapides (FSE, dans zstd) | 6 |
| BPE | byte-pair encoding | algorithme qui construit un vocabulaire de sous-mots en fusionnant les paires les plus fréquentes ; le tokenizer de GPT-2 (50 257 tokens) | 6 |
| label smoothing | lissage des étiquettes | remplacer la cible *one-hot* par un mélange avec la loi uniforme, pour que le modèle ne vise pas 100 % ; option de `torch.nn.CrossEntropyLoss` | 6 |
| distillation | knowledge distillation | entraîner un petit modèle sur les probabilités adoucies (par une température) d'un grand modèle | 6 |
| softmax | softmax | transforme un vecteur de scores en probabilités positives de somme 1 : $\frac{e^{z_k}}{\sum_j e^{z_j}}$ ; la dernière couche d'un classifieur | 6 |
| logits (d'un classifieur) | logits | les scores d'un classifieur avant la softmax, ni positifs ni de somme 1 ; `torch.nn.CrossEntropyLoss` les attend à la place des probabilités (pour deux classes, le logit du 0B) | 6 |
| tokenizer | tokeniseur | programme qui découpe un texte en tokens et les numérote ; la perplexité d'un modèle de langage dépend de ce découpage | 6 |
| redondance (d'une source) | redundancy | ce que l'on peut deviner d'avance : $1 - \frac{H}{\log_2 n}$ ; une langue très redondante se comprime bien | 6 |
| classification binaire, multi-classe, multi-étiquette | binary, multi-class, multi-label classification | deux classes ; trois classes ou plus, une seule par exemple ; plusieurs labels possibles à la fois (une sigmoïde par label) | 7 |
| valeur prédite | predicted value | la classe que le modèle choisit, qu'on compare au label (la vérité terrain) | 7 |
| région de décision | decision region | partie de l'espace des features où le classifieur prédit une même classe ; une classe peut en occuper plusieurs | 7 |
| méthode à frontière | boundary method | classifieur qui découpe l'espace des features par des lignes ou des surfaces ; en dimension $d$, une frontière est de dimension $d - 1$ | 7 |
| hyperplan | hyperplane | en dimension $d$, l'ensemble des $\mathbf{x}$ tels que $\mathbf{w} \cdot \mathbf{x} = c$ : une droite dans le plan, un plan dans l'espace | 7 |
| politique de seuil | threshold policy | choix du seuil de décision selon le coût des erreurs ; pour des probabilités calibrées, le coût moyen est minimal à $t^\ast = \frac{C_{FP}}{C_{FP} + C_{FN}}$ | 7 |
| un-contre-un (OvO) | one-versus-one | un classifieur binaire par paire de classes, entraîné sur ces deux classes seulement : $\frac{K(K-1)}{2}$ duels, qui votent ; une règle tranche les égalités ; c'est la stratégie de `SVC` (ch. 13) | 7 |
| binary relevance | pertinence binaire | méthode multi-étiquette de base : un classifieur binaire par label, et l'on garde tous les labels dont le classifieur dit « oui » | 7 |
| méta-estimateur | meta-estimator | estimateur qui en enveloppe un autre (`OneVsRestClassifier`, `OneVsOneClassifier`, plus tard `Pipeline`) et le copie ou le combine | 7 |
| centroïde | centroid | moyenne des échantillons d'un groupe (son centre de gravité), $\boldsymbol\mu_k = \frac{1}{\vert C_k\vert} \sum_{i \in C_k} \mathbf x_i$ | 7 |
| classifieur du centroïde le plus proche | nearest centroid classifier | prédit la classe dont le centroïde est le plus proche ; ses frontières sont des morceaux de médiatrices (`sklearn.neighbors.NearestCentroid`) | 7 |
| cellules de Voronoï | Voronoi cells | découpage du plan qui donne à chaque centre la région des points dont il est le plus proche | 7, 13 |
| médiatrice | perpendicular bisector | ensemble des points à égale distance de deux points : la droite perpendiculaire au segment qui les joint, passant par son milieu | 7 |
| algorithme de Lloyd | Lloyd's algorithm | l'algorithme standard de k-means : chaque point rejoint le centre le plus proche, puis chaque centre va à la moyenne de ses points, jusqu'à ce que plus rien ne change | 7 |
| inertie | inertia, within-cluster sum of squares | somme des carrés des distances de chaque point à son centre ; aucune étape de k-means ne l'augmente (`inertia_`) | 7 |
| minimum local | local minimum | point où l'on ne peut plus descendre en restant tout près, sans être forcément le plus bas ; k-means s'y arrête, d'où plusieurs départs (`n_init`) | 7 |
| k-means++ | k-means++ | initialisation de k-means : le premier centre au hasard, chaque suivant tiré avec une probabilité proportionnelle au carré de sa distance au centre déjà choisi le plus proche | 7 |
| méthode du coude | elbow method | choisir $k$ là où la courbe de l'inertie en fonction de $k$ cesse de baisser vite | 7 |
| coefficient de silhouette | silhouette coefficient | $\frac{b - a}{\max(a, b)}$, avec $a$ la distance moyenne d'un point aux autres points de son cluster et $b$ la plus petite de ses distances moyennes aux autres clusters ; entre −1 et 1, plus grand = mieux | 7 |
| pureté (d'un clustering) | purity | part des points qui portent la classe la plus fréquente de leur cluster ; vaut 1 dès que chaque point est seul, donc se compare à $k$ fixé | 7 |
| indice de Rand ajusté (ARI) | adjusted Rand index | accord entre deux découpages, corrigé du hasard : 1 s'ils sont identiques, environ 0 pour un découpage au hasard ; ne dépend pas de la numérotation des clusters (`adjusted_rand_score`) | 7 |
| clustering par densité | density-based clustering | un cluster est une zone dense, séparée des autres par des zones vides ; les points isolés sont du bruit (DBSCAN, HDBSCAN) | 7 |
| point cœur, point de bord, bruit | core point, border point, noise | vocabulaire de DBSCAN : au moins `min_samples` points à moins de `eps` ; voisin d'un cœur sans en être un ; ni l'un ni l'autre (noté −1) | 7 |
| densité d'échantillons | sample density | nombre moyen d'échantillons par case quand chaque axe est découpé en $b$ cases : $\frac{n}{b^d}$ ; à ne pas confondre avec une probabilité | 7 |
| phénomène de Hughes | Hughes phenomenon, peaking phenomenon | à nombre d'exemples fixé, la performance monte puis baisse quand on ajoute des features | 7 |
| bénédiction de la non-uniformité, de la structure | blessing of non-uniformity | les vraies données se concentrent près de structures de faible dimension, ce qui contre en partie la malédiction de la dimension (P. Domingos, 2012) | 7 |
| hypothèse de la variété | manifold hypothesis | les données réelles de grande dimension vivent près d'une « surface » (une variété) de dimension bien plus faible | 7 |
| concentration des distances | distance concentration | en grande dimension, sans structure, les distances d'un point aux autres deviennent presque égales : le plus proche voisin n'est guère plus proche que le plus lointain | 7 |
| plus proche voisin (1-NN) | nearest neighbour (1-NN) | classifieur qui donne à un point le label du point d'entraînement le plus proche ; le kNN (ch. 13) fait voter les $k$ plus proches | 7 |
| test de non-régression | regression test | test qui reproduit un bug corrigé, pour l'empêcher de revenir sans qu'on le voie | 7 |
| hypersphère, hypercube | hypersphere, hypercube | la sphère (la boule) et le cube en dimension $d$ ; le volume de la boule de rayon 1 vérifie $V_d = \frac{2\pi}{d} V_{d-2}$ | 7 |
| recherche approchée des plus proches voisins | approximate nearest neighbor search (ANN) | retrouver très vite des vecteurs presque les plus proches d'une requête, sans tout comparer (index HNSW, bibliothèque FAISS) | 7, 13 |
| base de données vectorielle | vector database | base qui stocke des embeddings et répond aux requêtes « les plus proches de ce vecteur » (recherche sémantique, RAG) | 7 |
| cycle de dépréciation | deprecation cycle | une bibliothèque prévient (`FutureWarning`) une ou deux versions avant de changer un comportement par défaut | 7 |
| découpage (des données) | data split | partage des exemples entre entraînement, validation et test ; **stratifié** quand chaque partie garde les proportions des classes (`train_test_split(..., stratify=y)`), par groupes, ou temporel (le passé pour l'entraînement) ; on ne dit pas « split », réservé à la question d'un nœud d'arbre (ch. 13) | 8 |
| hold-out | mise de côté | le découpage le plus simple : une part des données (souvent 25 % ou 30 %) est mise de côté pour le test ; scikit-learn arrondit la taille du test vers le haut, $\lceil t \cdot n \rceil$ | 8 |
| optimiseur | optimizer | l'algorithme qui met à jour les paramètres à partir de l'erreur (descente de gradient, Adam) ; le livre l'appelle *updater* | 8 |
| raccourci appris | shortcut learning | règle de décision qui réussit sur les données habituelles grâce à un détail sans rapport avec la tâche (le décor d'une photo, l'hôpital d'une radiographie), et qui échoue dès que ce détail change | 8 |
| stratification | stratification | découper classe par classe, pour que chaque partie (ou chaque fold) garde les proportions des classes | 8 |
| règle du plus fort reste | largest remainder method | répartir un total entier entre des parts : chacune reçoit la partie entière de sa part exacte, puis les unités qui manquent vont aux plus grandes parties décimales | 8 |
| fold | pli | une des $k$ parts d'une validation croisée k-fold ; les $n \bmod k$ premiers folds ont un exemple de plus | 8 |
| k-fold | validation croisée à $k$ plis | validation croisée à $k$ folds : au tour $j$, le fold $j$ sert de validation et les $k - 1$ autres d'entraînement (`KFold`) | 8 |
| leave-one-out | validation croisée par exclusion d'un exemple (LOOCV) | la k-fold avec $k = n$ : un exemple par fold, $n$ entraînements par réglage | 8 |
| k-fold répétée | repeated k-fold | refaire la k-fold plusieurs fois en **remélangeant** les données, ce qui change les folds (`RepeatedKFold`, `RepeatedStratifiedKFold`) | 8 |
| validation croisée imbriquée | nested cross-validation | une validation croisée extérieure dont chaque tour choisit le réglage par une validation croisée intérieure : elle estime toute la procédure de choix (Cawley et Talbot, 2010) | 8 |
| clone (d'un estimateur) | clone | un nouvel estimateur de la même classe, avec les mêmes hyperparamètres et rien d'appris ; repose sur la convention « `__init__` ne fait que ranger, `fit` crée les attributs en `_` » (`sklearn.base.clone`) | 8 |
| biais d'optimisme (du gagnant) | optimistic bias, winner's curse | le meilleur score de validation parmi $K$ réglages surestime la performance du réglage retenu, puisqu'il contient une part de chance | 8 |
| coefficient de détermination ($R^2$) | coefficient of determination | $1 - SS_{\text{res}} / SS_{\text{tot}}$ : 1 pour une prédiction parfaite, 0 pour la moyenne, négatif si pire ; le score par défaut des régresseurs de scikit-learn | 8 |
| série temporelle | time series | suite de mesures ordonnées dans le temps ; les mesures voisines se ressemblent, et l'on ne met jamais le futur dans l'entraînement (`TimeSeriesSplit`) | 8 |
| découpage par groupes | group k-fold | tous les exemples d'un même groupe (patient, client, locuteur) restent dans le même fold (`GroupKFold`, `StratifiedGroupKFold`) | 8 |
| validation externe | external validation | évaluer un modèle sur des données d'une autre source que celles de l'entraînement (un autre hôpital, une autre période) | 8 |
| hypothèse nulle | null hypothesis | l'hypothèse « pas d'effet » d'un test statistique (ici : les deux modèles se valent) | 8 |
| p-valeur | p-value | la probabilité, **si l'hypothèse nulle est vraie**, d'observer un écart au moins aussi extrême que celui mesuré ; ce n'est pas la probabilité que l'hypothèse soit vraie | 8 |
| test par permutation | permutation test | recrée la loi d'une statistique sous l'hypothèse nulle en échangeant au hasard des labels (ici les réponses de deux modèles) ; p-valeur $(C + 1)/(n_{\text{perm}} + 1)$ | 8 |
| test de McNemar | McNemar's test | compare deux classifieurs notés sur les mêmes exemples à partir de leurs seuls désaccords : à pile ou face sous l'hypothèse nulle | 8 |
| comparaison appariée | paired comparison | comparer deux modèles exemple par exemple (ou fold par fold) sur les mêmes données, ce qui retire la difficulté commune | 8 |
| bootstrap apparié | paired bootstrap | rééchantillonner les exemples du test avec remise, en gardant les réponses des deux modèles, pour un intervalle de leur écart | 8 |
| contamination (d'un benchmark) | benchmark contamination | un modèle a vu pendant son entraînement les questions de test d'un benchmark public : son score est trop beau | 8 |
| dérive des données | data drift | les données de production s'éloignent, avec le temps, de celles de l'entraînement et du test (nouvelle population, nouveau capteur, saison) : le cas d'un décalage de distribution (ch. 29) qui arrive avec le temps | 8 |
| fiche modèle | model card | document qui décrit l'usage prévu d'un modèle, ses données, son évaluation et ses limites (Mitchell et coll., 2019) | 8 |
| test par mutation | mutation testing | juger des tests en vérifiant qu'ils échouent sur des versions volontairement modifiées (boguées) du code | 8 |
| early stopping | arrêt anticipé | arrêter l'entraînement quand l'erreur de validation ne s'améliore plus, puis reprendre les poids de la dernière amélioration (ceux de la meilleure epoch quand `min_delta` = 0) | 9 |
| patience, `min_delta` | patience | nombre d'epochs consécutives sans amélioration de la validation tolérées avant l'arrêt ; `min_delta` : la baisse minimale qui compte comme une amélioration | 9 |
| erreur d'entraînement, erreur de généralisation | training error, generalization error | l'erreur sur les exemples appris ; l'erreur attendue sur des données nouvelles, que l'erreur de validation ou de test ne fait qu'estimer | 9 |
| écart de généralisation | generalization gap | erreur de validation (ou de test) moins erreur d'entraînement : il se creuse avec l'overfitting | 9 |
| point aberrant | outlier | valeur très éloignée des autres : erreur de mesure ou cas rare mais réel ; on cherche d'où il vient avant de l'écarter | 9 |
| régularisation | regularization | toute technique qui limite l'overfitting en contraignant l'apprentissage : pénalité sur les poids, dropout, early stopping, augmentation de données | 9 |
| force de régularisation ($\lambda$, `alpha`, `C`) | regularization strength | le poids de la pénalité : $\lambda$ dans le livre, `alpha` dans `Ridge` et `Lasso` ; `C` dans `LogisticRegression` et `SVC` joue le rôle de son inverse, à un facteur près ; il se choisit sur la validation | 9 |
| Ridge (pénalité L2) | ridge regression, L2 penalty, Tikhonov regularization | ajoute $\lambda \lVert \mathbf{w} \rVert^2$ à la loss : rétrécit les poids dans leur ensemble (leur norme baisse), en général sans les annuler ; l'ordonnée à l'origine n'est pas pénalisée | 9 |
| Lasso (pénalité L1) | lasso, L1 penalty | ajoute $\lambda \lVert \mathbf{w} \rVert_1$ : met des poids exactement à zéro, donc choisit des features (R. Tibshirani, 1996) | 9 |
| parcimonieux | sparse | se dit d'un modèle (ou d'un vecteur) dont beaucoup de coefficients sont exactement nuls | 9 |
| Elastic Net | elastic net | pénalité qui mélange L1 et L2 (`ElasticNet`, paramètre `l1_ratio`) | 9 |
| seuillage doux | soft thresholding | $S(z, \gamma) = \operatorname{signe}(z)\max(\lvert z \rvert - \gamma, 0)$ : rapproche $z$ de 0 de $\gamma$, et le met à 0 si $\lvert z \rvert \le \gamma$ | 9 |
| descente de coordonnées | coordinate descent | optimiser un paramètre à la fois, les autres fixés, par passes successives : l'algorithme du Lasso de scikit-learn | 9 |
| chemin de régularisation | regularization path | les poids appris en fonction de $\lambda$ ; avec le Lasso, ils s'annulent en général un à un quand $\lambda$ grandit (`lasso_path`) | 9 |
| moindres carrés | least squares, ordinary least squares (OLS) | choisir les paramètres qui minimisent la somme des carrés des résidus | 9 |
| résidu | residual | l'écart $y_i - \hat y_i$ entre la cible et la prédiction | 9 |
| équations normales | normal equations | $\mathbf{X}^\top \mathbf{X}\mathbf{w} = \mathbf{X}^\top \mathbf{y}$ : la condition « gradient nul » des moindres carrés | 9 |
| ordonnée à l'origine | intercept | le terme constant $b$ d'un modèle linéaire (`intercept_` dans scikit-learn) ; à ne pas confondre avec le biais statistique | 9 |
| loss de Huber | Huber loss | quadratique pour les petits résidus, linéaire au-delà d'un seuil $\delta$ : un compromis robuste entre MSE et MAE (`HuberRegressor`, `torch.nn.HuberLoss`) ; en RL (B8), elle borne le gradient des cibles amorcées, et `F.smooth_l1_loss(beta)` vaut cette loss divisée par $\beta$ | 9, B8 |
| MAPE | erreur absolue moyenne en pourcentage (*mean absolute percentage error*) | moyenne des $\lvert y_i - \hat y_i \rvert / \lvert y_i \rvert$ : une erreur relative, qui compare des cibles d'ordres de grandeur différents ; inutilisable quand une cible vaut 0 | 9 |
| loss quantile | pinball loss, quantile loss | loss asymétrique : une erreur par défaut coûte plus (ou moins) qu'une erreur par excès, et le modèle vise un quantile plutôt que la moyenne (`mean_pinball_loss`) | 9 |
| prior de Laplace | Laplace prior | loi pointue en 0, de densité proportionnelle à $e^{-\lvert w \rvert / s}$ ; le MAP avec ce prior est un Lasso, comme le MAP avec un prior gaussien est une Ridge | 9 |
| MSE, RMSE, MAE | erreur quadratique moyenne, sa racine, erreur absolue moyenne | moyenne des carrés des résidus ; sa racine, dans l'unité de la cible ; moyenne des valeurs absolues des résidus, moins sensible aux points aberrants | 9 |
| features polynomiales | polynomial features | les puissances et les produits des features jusqu'au degré $d$ : le modèle devient un polynôme en $x$ mais reste linéaire en ses poids | 9 |
| interaction | interaction term | produit de deux features différentes ($x_1 x_2$) parmi les features polynomiales | 9 |
| courbe de validation | validation curve | erreurs d'entraînement et de validation en fonction d'un hyperparamètre de capacité (degré, $\lambda$), à données fixées (`validation_curve`) | 9 |
| courbe d'apprentissage | learning curve | les mêmes erreurs en fonction du nombre d'exemples d'entraînement, à modèle fixé : dit si plus de données aiderait (`learning_curve`) | 9 |
| biais (statistique) | bias | écart entre la moyenne d'un estimateur et la vraie valeur (ch. 2) ; pour une famille de modèles, écart entre le modèle moyen et la courbe idéale ; rien à voir avec le biais d'un neurone ni avec le biais d'une pièce (ch. 4) | 9 |
| variance (d'une famille de modèles) | variance | dispersion des modèles autour du modèle moyen, d'un jeu d'entraînement à l'autre | 9 |
| compromis biais-variance | bias-variance trade-off | le long d'un réglage de capacité, baisser le biais fait en général monter la variance ; l'erreur de test dessine une courbe en U | 9 |
| décomposition biais-variance | bias-variance decomposition | erreur quadratique attendue = biais² + variance + bruit ; le bruit ($\sigma^2$) est l'erreur que même le modèle parfait commet | 9 |
| double descente | double descent | au-delà du seuil d'interpolation, l'erreur de test redescend quand la capacité augmente encore (M. Belkin et coll., 2019) | 9 |
| seuil d'interpolation | interpolation threshold | la capacité à partir de laquelle le modèle passe exactement par tous les points d'entraînement ($p \approx n$ pour un modèle linéaire) | 9 |
| solution de norme minimale, pseudo-inverse | minimum-norm solution, Moore-Penrose pseudo-inverse | parmi les solutions exactes d'un système qui en a une infinité, la plus courte : $\mathbf{X}^{+}\mathbf{y}$ (`np.linalg.pinv`) | 9 |
| features aléatoires | random features | features calculées avec des poids tirés au hasard une fois pour toutes, jamais appris (en 9.30 : $\max(0, \mathbf{x} \cdot \mathbf{v} + c)$) ; seul le modèle linéaire qui les suit s'entraîne (A. Rahimi et B. Recht, 2007) | 9 |
| conditionnement d'une matrice | condition number | rapport entre la plus grande et la plus petite valeur singulière (`np.linalg.cond`) : un système mal conditionné, comme les puissances de grandes valeurs, perd des chiffres à la résolution | 9 |
| batchnorm | normalisation par lot (*batch normalization*) | renormalise les sorties d'une couche sur chaque mini-batch ; conçue pour accélérer et stabiliser l'entraînement, elle régularise aussi un peu (ch. 20) | 9 |
| layer norm | normalisation par couche (*layer normalization*, `nn.LayerNorm`) | normalise chaque exemple séparément ; remplace la batchnorm dans les Transformers | 20 |
| weight decay | décroissance des poids | rétrécir les poids à chaque pas ; équivaut à une pénalité L2 avec la SGD, pas avec Adam, d'où AdamW (I. Loshchilov et F. Hutter, 2019) | 9 |
| augmentation de données | data augmentation | créer des exemples d'entraînement en transformant ceux qu'on a sans changer leur label (rotation, recadrage, bruit) | 9 |
| diagramme pente-ordonnée | slope-intercept diagram | plan dont chaque point est une droite $(a, b)$ : le livre y dessine la vraisemblance d'un point et le posterior des droites | 9 |
| régression linéaire bayésienne | Bayesian linear regression | prior gaussien sur les poids, bruit gaussien : le posterior est gaussien, et sa droite la plus probable (le MAP) est une Ridge avec $\lambda = \sigma^2/\tau^2$, ordonnée pénalisée aussi (`BayesianRidge`) | 9 |
| neurone biologique | neuron | cellule nerveuse : elle reçoit des neurotransmetteurs, additionne les signaux électriques arrivés sur un court intervalle et décharge si le total dépasse un seuil | 10 |
| neurotransmetteur | neurotransmitter | molécule libérée par un neurone et captée par les récepteurs d'un autre ; son effet électrique peut être excitateur ou inhibiteur | 10 |
| synapse | synapse | point de connexion entre deux neurones, séparés par une fente de quelques dizaines de nanomètres ; de l'ordre de $10^{14}$ dans un cerveau humain | 10 |
| connectome | connectome | carte de toutes les connexions entre les neurones d'un individu ; premier connectome complet du cerveau d'un insecte adulte : la mouche du vinaigre (FlyWire, 2024) | 10 |
| cognition incarnée | embodied cognition | thèse selon laquelle l'intelligence a besoin d'un corps et de sens, pas seulement d'un cerveau | 10 |
| unité | unit | autre nom du neurone artificiel, plus neutre : il rappelle que ce n'est qu'une abstraction très simplifiée | 10 |
| neurone formel | McCulloch-Pitts neuron, threshold logic unit | le neurone de 1943 : entrées binaires, somme, seuil, sortie binaire ; poids et seuil fixés à la main | 10 |
| perceptron | perceptron | le neurone de Rosenblatt (1957) : $+1$ si $\mathbf{w}\cdot\mathbf{x} > 0$, $-1$ sinon, avec des poids appris par corrections | 10 |
| règle d'apprentissage du perceptron | perceptron learning rule | sur un exemple mal classé, $y(\mathbf{w}\cdot\mathbf{x} + b) \le 0$ : $\mathbf{w} \leftarrow \mathbf{w} + \eta \cdot y \cdot \mathbf{x}$ et $b \leftarrow b + \eta \cdot y$ | 10 |
| séparabilité linéaire | linear separability | deux classes sont linéairement séparables si un hyperplan laisse chacune d'un côté ; c'est la condition de convergence du perceptron | 10 |
| hyperplan | hyperplane | l'ensemble des points tels que $\mathbf{w}\cdot\mathbf{x} + b = 0$ : une droite dans le plan, un plan dans l'espace | 10 |
| XOR (ou exclusif) | exclusive or | 1 si exactement une des deux entrées vaut 1 ; l'exemple type de données qu'aucune droite ne sépare | 10 |
| marge | margin | distance minimale des exemples à une frontière, du bon côté : $\gamma = \min_i y_i \cdot \mathbf{u}\cdot\mathbf x_i$ avec $\lVert \mathbf{u} \rVert = 1$ | 10 |
| théorème de convergence du perceptron | perceptron convergence theorem | sur des données séparables avec une marge $\gamma$, toutes de norme au plus $R$, le perceptron fait au plus $(R/\gamma)^2$ corrections (A. Novikoff, 1962) | 10 |
| théorème du cycle du perceptron | perceptron cycling theorem | sur des données non séparables, les poids du perceptron restent bornés (Block et Levin, 1970) ; avec des entrées entières, ils finissent par repasser périodiquement par les mêmes valeurs (XOR, 10.13) | 10 |
| perceptron moyenné | averaged perceptron | renvoie la moyenne des poids après chaque exemple, plus stable que les derniers poids (Y. Freund et R. Schapire, 1999) | 10 |
| algorithme pocket | pocket algorithm | garde « en poche » les meilleurs poids rencontrés pendant l'entraînement d'un perceptron (S. Gallant, 1990) | 10 |
| astuce du biais | bias trick | traiter le biais comme le poids d'une entrée constante égale à 1 : $\tilde{\mathbf{x}} = (1, \mathbf{x})$, $\tilde{\mathbf{w}} = (b, \mathbf{w})$ | 10 |
| somme pondérée, pré-activation | weighted sum, pre-activation | $z = \mathbf{w}\cdot\mathbf{x} + b$, avant la fonction d'activation | 10 |
| poids implicites | implicit weights | convention des schémas de réseaux : les poids ne sont pas dessinés, mais chaque flèche en porte un | 10 |
| convention AD (ou DA) | weight naming convention | le nom d'un poids accole ceux de ses deux neurones, la source puis la destination (AD) ou l'inverse (DA) ; en matrice : $W_{jk}$ de $j$ vers $k$ dans mylearn, `weight[k, j]` dans PyTorch | 10 |
| réseau impulsionnel | spiking neural network (SNN) | réseau de neurones qui communiquent par des impulsions datées, plus proche de la biologie ; exécuté sur des puces neuromorphiques | 10 |
| puce neuromorphique | neuromorphic chip | matériel qui simule des neurones impulsionnels à basse consommation (Intel Loihi 2, SpiNNaker2) | 10 |
| estimateur *straight-through* | straight-through estimator (STE) | pendant l'entraînement, remplacer la dérivée nulle d'une marche d'escalier par celle d'une fonction douce, pour laisser passer le gradient | 10 |
| hiver de l'IA | AI winter | période de désillusion où les crédits et l'intérêt pour l'IA s'effondrent (années 1970, fin des années 1980) | 10 |
| représentation | representation | ce qu'un modèle peut exprimer : sa structure de paramètres et la façon de les interpréter (un hyperplan, des centroïdes, un arbre) | 11 |
| évaluation | evaluation | la mesure qui juge une solution (erreurs, MSE, inertie, vraisemblance) | 11 |
| optimisation | optimization | la méthode qui cherche une bonne solution ; améliorer, pas forcément atteindre l'optimum | 11 |
| puissance de représentation | representational power | l'ensemble des fonctions qu'un modèle peut représenter ; un perceptron ne représente que des frontières droites | 11 |
| problème de l'arrêt | halting problem | décider si un programme s'arrête sur une entrée : aucun algorithme ne répond juste pour tous les couples (Turing, 1936) | 11 |
| théorème No Free Lunch | no free lunch theorem | en moyenne sur tous les problèmes possibles, tous les algorithmes se valent (Wolpert et Macready, 1997 ; Wolpert, 1996) | 11 |
| biais inductif | inductive bias | les hypothèses qu'un algorithme fait sur ce qu'il n'a pas vu (frontières lisses, modèles simples) ; sans elles, aucune généralisation | 11, 13 |
| déduction | deduction | raisonnement dont la conclusion est nécessairement vraie si les prémisses le sont | 11 |
| induction | induction | raisonnement qui tire d'observations une conclusion seulement probable | 11 |
| abduction | abduction, inference to the best explanation | inférence vers la meilleure explication d'une observation (Peirce) ; les « déductions » de Sherlock Holmes | 11 |
| méthode hypothético-déductive | hypothetico-deductive method | proposer une hypothèse, en déduire des prédictions testables, les confronter aux données | 11 |
| domaine du discours | domain of discourse | l'ensemble des possibilités dont parle un raisonnement ; une enquête le réduit | 11 |
| hypothèse du monde clos | closed-world assumption | supposer que tout ce qui est possible est dans la liste connue (un classifieur range tout exemple dans une de ses classes) | 11 |
| syllogisme | syllogism | deux prémisses (majeure, mineure), puis une conclusion ; catégorique, conditionnel ou disjonctif | 11 |
| moyen terme | middle term | le terme commun aux deux prémisses, absent de la conclusion | 11 |
| terme distribué | distributed term | terme dont la proposition parle de tous les membres (le sujet d'une A, les deux termes d'une E, le prédicat d'une O) | 11 |
| valide | valid | se dit d'un raisonnement dont la forme garantit la conclusion | 11 |
| solide | sound | valide et à prémisses vraies : la conclusion est alors garantie vraie | 11 |
| sophisme | fallacy | raisonnement fautif qui a l'air correct (formel : une forme invalide) | 11 |
| *modus ponens*, *modus tollens* | modus ponens, modus tollens | les deux formes valides du conditionnel : de $X$ tirer $Y$ ; de non $Y$ tirer non $X$ | 11 |
| affirmation du conséquent | affirming the consequent | sophisme : « si $X$ alors $Y$ ; $Y$ ; donc $X$ » | 11 |
| négation de l'antécédent | denying the antecedent | sophisme : « si $X$ alors $Y$ ; pas $X$ ; donc pas $Y$ » | 11 |
| majeur illicite, mineur illicite | illicit major, illicit minor | le prédicat (majeur) ou le sujet (mineur) de la conclusion y est distribué sans l'être dans sa prémisse | 11 |
| moyen terme non distribué | undistributed middle | le moyen terme n'est distribué dans aucune prémisse : il ne relie rien | 11 |
| généralisation (principe inductif) | generalization | d'une propriété de l'échantillon à la population | 11 |
| syllogisme statistique | statistical syllogism | d'une proportion de la population à un individu tiré au hasard | 11 |
| prédiction (principe inductif) | prediction | d'une propriété de l'échantillon au prochain individu observé | 11 |
| généralisation hâtive | hasty generalization | conclure à partir de trop peu de cas ; un cas de généralisation abusive | 11 |
| échantillon biaisé | biased sample | échantillon non représentatif à cause de sa collecte ; plus de données de même provenance ne le corrigent pas | 11 |
| induction paresseuse | slothful induction, appeal to coincidence | refuser la conclusion qu'imposent des données nettes (« c'est le hasard ») | 11 |
| exception écrasante | overwhelming exception | règle exacte mais assortie de tant d'exceptions qu'elle ne dit presque plus rien | 11 |
| vivacité trompeuse | misleading vividness | une anecdote frappante pèse plus que des statistiques | 11 |
| plaidoyer spécial | special pleading | réclamer pour son cas une exception injustifiée à une règle | 11 |
| fourche de Hume | Hume's fork | relations d'idées (certaines, muettes sur le monde) contre faits (appris par l'expérience, contingents) | 11 |
| problème de l'induction | problem of induction | aucun raisonnement ne justifie l'induction sans tourner en rond (Hume) | 11 |
| conditionnement opérant | operant conditioning | apprentissage par les conséquences d'une action : ajouter ou retirer un stimulus, pour renforcer ou punir (Skinner) | 11 |
| renforcement, punition | reinforcement, punishment | une conséquence qui rend un comportement plus, ou moins, fréquent ; positif = on ajoute, négatif = on retire | 11 |
| ε-greedy | epsilon-greedy | jouer le meilleur bras estimé, sauf avec la probabilité ε, où l'on joue un bras au hasard | 11 |
| initialisation optimiste | optimistic initial values | des estimations de départ trop hautes, qui poussent même un agent glouton à essayer chaque bras | 11 |
| UCB | upper confidence bound | jouer le bras dont la borne $Q + c\sqrt{\ln t / N}$ est la plus haute (UCB1 : $c = \sqrt{2}$) | 11 |
| échantillonnage de Thompson | Thompson sampling | tirer une valeur dans le posterior de chaque bras et jouer le plus grand tirage (Thompson, 1933) | 11 |
| regret | regret | ce que coûtent les décisions par rapport au meilleur bras ; le pseudo-regret $\sum_t (q_\ast - q_\ast(A_t))$ | 11 |
| bandit contextuel | contextual bandit | bandit où l'on observe un contexte (le profil d'un visiteur) avant de choisir le bras | 11 |
| préparation des données | data preparation, data cleaning | tout ce qu'on fait entre les données brutes et l'entraînement : vérifier, corriger, encoder, mettre à l'échelle, réduire | 12 |
| règle d'or (de la préparation) | — | une transformation apprend ses paramètres sur l'entraînement seul (`fit`), puis s'applique telle quelle à la validation, au test et à la production (`transform`) | 12 |
| training-serving skew | décalage entre entraînement et service | écart de performance entre l'entraînement et la mise en service, souvent dû à une préparation différente dans les deux chaînes | 12 |
| donnée numérique (quantitative) | numerical data | un nombre sur lequel une moyenne a un sens | 12 |
| donnée ordinale | ordinal data | des catégories dont l'ordre a un sens pour le problème (faible < moyen < fort) | 12 |
| donnée nominale | nominal data | des catégories sans ordre (une marque, une ville), même écrites avec des chiffres | 12 |
| encodage ordinal | ordinal encoding | remplacer chaque catégorie par un entier de 0 à $K - 1$, dans un ordre fixé une fois pour toutes ; par défaut, l'ordre de tri de Python | 12 |
| variable indicatrice | dummy variable | une colonne 0/1 d'un one-hot ; `drop="first"` en retire une par feature pour une régression sans régularisation | 12 |
| valeur sentinelle | sentinel value | une valeur ordinaire en apparence qui code une absence (−999, 0 pour une masse) ; aucun outil ne la reconnaît seul | 12 |
| imputation | imputation | remplacer une valeur manquante par une valeur plausible (moyenne, médiane, valeur la plus fréquente, constante) apprise sur l'entraînement | 12 |
| colonne indicatrice (de valeur manquante) | missing indicator | une colonne 0/1 qui garde la trace des valeurs imputées (`add_indicator=True`) | 12 |
| MCAR, MAR, MNAR | missing completely at random, missing at random, missing not at random | les trois façons de manquer : complètement au hasard ; au hasard une fois connues d'autres variables ; en fonction de la valeur elle-même (aucune imputation ne corrige alors le biais) | 12 |
| écart interquartile | interquartile range (IQR) | $Q_3 - Q_1$ : l'étendue de la moitié centrale des données, peu sensible aux points aberrants | 12 |
| règle de Tukey | Tukey's fences | signaler les valeurs hors de $[Q_1 - 1{,}5\ \mathrm{IQR} ;\ Q_3 + 1{,}5\ \mathrm{IQR}]$ | 12 |
| normalisation min-max | min-max scaling | ramener chaque feature dans $[0, 1]$ (ou $[a, b]$) avec son minimum et son maximum d'entraînement | 12 |
| standardisation (centrage, réduction) | standardization (centering, scaling) | remplacer chaque valeur par son z-score : retirer la moyenne (centrer), diviser par l'écart-type (réduire), tous deux appris sur l'entraînement | 12 |
| mise à l'échelle robuste | robust scaling | retirer la médiane et diviser par l'écart interquartile (`RobustScaler`) | 12 |
| transformateur (scikit-learn) | transformer | objet à `fit` et `transform` (et `inverse_transform` quand il existe, pour environ la moitié des transformateurs, ch. 15) : il apprend des paramètres, puis les réapplique (sans rapport avec l'architecture Transformer) | 12 |
| scaler | objet de mise à l'échelle | transformateur qui met les features à l'échelle (`StandardScaler`, `MinMaxScaler`, `RobustScaler`) ; ajusté sur l'entraînement seulement, puis appliqué tel quel à la validation et au test | 12 |
| transformation univariée, multivariée | univariate, multivariate transformation | les paramètres d'une feature viennent de ses seules valeurs, ou dépendent aussi des autres features (min-max global, PCA) | 12 |
| par échantillon, par feature, par élément | samplewise, featurewise, elementwise | une transformation calculée sur chaque ligne, sur chaque colonne (apprise sur l'entraînement), ou case par case | 12 |
| sélection de features | feature selection | garder une partie des colonnes telles quelles (`VarianceThreshold`, `SelectKBest`, RFE, Lasso) | 12 |
| information mutuelle | mutual information | combien connaître une variable réduit l'incertitude sur une autre, mesuré avec l'entropie (en nats dans scikit-learn) | 12 |
| RFE | recursive feature elimination | retirer une à une les features les moins utiles en réentraînant le modèle | 12 |
| PCA | analyse en composantes principales (ACP), principal component analysis | projeter les données centrées sur les directions orthogonales de plus grande variance, et n'en garder que $k$ | 12 |
| composante principale | principal component | une direction unitaire de la PCA : un vecteur propre de la matrice de covariance | 12 |
| vecteur propre, valeur propre | eigenvector, eigenvalue | $\boldsymbol{\Sigma}\mathbf{u} = \lambda \cdot \mathbf{u}$ : une direction que la matrice ne fait pas tourner, et son facteur ; pour une covariance, $\lambda$ est la variance le long de $\mathbf{u}$ | 12 |
| SVD | décomposition en valeurs singulières, singular value decomposition | $\mathbf X_c = \mathbf{U}\mathbf{S}\mathbf{V}^\top$ ; les lignes de $\mathbf{V}^\top$ sont les composantes, et $\lambda_j = s_j^2/(n - 1)$ | 12 |
| part de variance expliquée | explained variance ratio | $\lambda_j / \sum_l \lambda_l$ : la part de la variance totale que garde la composante $j$ | 12 |
| erreur de reconstruction | reconstruction error | la moyenne des distances au carré entre un exemple et sa reconstruction à partir de $k$ composantes | 12 |
| whitening | blanchiment | diviser les coordonnées d'une PCA par la racine de leur variance : features non corrélées et de variance 1 | 12 |
| t-SNE, UMAP | t-distributed stochastic neighbor embedding, uniform manifold approximation and projection | deux méthodes non linéaires pour voir des données de grande dimension en 2D, en gardant les voisinages ; les distances entre groupes n'y ont pas de sens | 12 |
| trustworthiness | fiabilité des voisinages | score de 0 à 1 d'une carte en 2D : à peu près la part des voisins d'un point sur la carte qui étaient déjà ses voisins dans l'espace d'origine (`sklearn.manifold.trustworthiness`) | 12 |
| découpage en classes | binning | remplacer une feature numérique par sa tranche (un âge en classes) ; des seuils fixés d'avance ne demandent pas de `fit`, des quantiles appris sur l'entraînement si (`KBinsDiscretizer`) | 12 |
| cross fitting | ajustement croisé | encoder chaque ligne avec des statistiques calculées sur les autres folds (`TargetEncoder`), pour qu'elle n'entre pas dans son propre encodage | 12 |
| jointure | join, merge | associer les lignes de deux tables qui partagent une clé (`merge`, `JOIN`) ; interne par défaut, à gauche avec `how="left"` | 12 |
| tableau croisé | pivot table | une ligne par valeur d'une clé, une colonne par valeur d'une autre, une statistique dans chaque case (`pivot_table`) | 12 |
| SQL | structured query language | le langage des bases de données relationnelles : `SELECT … FROM … JOIN … WHERE … GROUP BY … ORDER BY` | 12 |
| classifieur paramétrique, non paramétrique | parametric, non-parametric classifier | un nombre de paramètres fixé d'avance (régression logistique, Naïve Bayes, SVM linéaire), ou une structure qui grandit avec les données (kNN, arbre, SVM à noyau) | 13 |
| régression logistique | logistic regression | classifieur $\hat p = \sigma(\mathbf{w} \cdot \mathbf{x} + b)$ entraîné sur la log-loss ; frontière linéaire, gradient $\frac1n \mathbf{X}^\top(\hat{\mathbf{p}} - \mathbf{y})$ | 13 |
| log-odds | log-odds | logarithme de la cote, $\log\frac{\hat p}{1 - \hat p}$ : le score $z$ d'une régression logistique ; augmenter $x_j$ de 1 ajoute $w_j$ au log-odds | 13 |
| k plus proches voisins (kNN) | k-nearest neighbors | classer un point par le vote des $k$ exemples d'entraînement les plus proches (votes uniformes ou pondérés par $1/d$) | 13 |
| algorithme paresseux | lazy learner | algorithme dont l'entraînement se réduit à mémoriser les données ; tout le travail se fait à la prédiction (le kNN) | 13 |
| distance de Manhattan | Manhattan distance, $L^1$ distance | $\sum_j \lvert x_j - z_j \rvert$ : la somme des écarts feature par feature (`metric="manhattan"`) | 13 |
| SVM, machine à vecteurs de support | support vector machine | classifieur qui cherche l'hyperplan de marge maximale entre deux classes ; avec un noyau, des frontières courbes | 13 |
| marge (d'un SVM) | margin | distance de la frontière aux bords de la bande vide qui l'entoure (les hyperplans $\mathbf{w}\cdot\mathbf{x} + b = \pm 1$) : $1/\lVert\mathbf{w}\rVert$, la bande ayant une largeur $2/\lVert\mathbf{w}\rVert$ ; la même notion que la marge du perceptron (ch. 10), certains ouvrages appellent marge la largeur entière | 13 |
| vecteur de support | support vector | un exemple sur le bord de la bande, dedans ou du mauvais côté ; seuls ces exemples fixent la solution d'un SVM | 13 |
| marge souple, paramètre C | soft margin, C | SVM qui tolère des violations, chacune payée $C \cdot \xi_i$ : grand C, bande étroite et peu de violations ; petit C, régularisation forte | 13 |
| hinge loss | perte charnière | $\max(0, 1 - y f(\mathbf{x}))$ avec $y = \pm 1$ : nulle pour un exemple bien classé hors de la bande | 13 |
| astuce du noyau | kernel trick | remplacer les produits scalaires $\varphi(\mathbf{x})\cdot\varphi(\mathbf{z})$ d'un espace relevé par une fonction $K(\mathbf{x}, \mathbf{z})$, sans calculer $\varphi$ | 13 |
| noyau (d'un SVM) | kernel | fonction $K(\mathbf{x}, \mathbf{z})$ égale à un produit scalaire après une transformation : linéaire, polynomial $(\mathbf{x}\cdot\mathbf{z})^d$, RBF (à ne pas confondre avec le noyau d'une convolution ni avec celui d'un notebook) | 13 |
| noyau RBF (gaussien) | RBF kernel | $e^{-\gamma\lVert\mathbf{x} - \mathbf{z}\rVert^2}$, une ressemblance entre 0 et 1 ; grand $\gamma$, frontière tortueuse | 13 |
| racine, feuille, nœud interne | root, leaf, internal node | le premier nœud d'un arbre ; un nœud sans enfant, qui donne la prédiction ; un nœud qui pose une question | 13 |
| profondeur (d'un arbre) | depth | le nombre d'arêtes entre la racine et la feuille la plus basse (0 pour une racine seule, `get_depth()`) | 13 |
| CART | classification and regression trees | la méthode d'arbres binaires de Breiman et coll. (1984), en classification et en régression, avec l'élagage coût-complexité ; celle de scikit-learn | 13 |
| algorithme glouton | greedy algorithm | qui fait à chaque étape le meilleur choix du moment, sans revenir en arrière (la construction d'un arbre) | 13 |
| impureté | impurity | mesure du mélange des classes dans un nœud, nulle s'il est pur : Gini, entropie ; en régression, la variance | 13 |
| impureté de Gini | Gini impurity | $1 - \sum_c p_c^2$ : la probabilité de se tromper en étiquetant au hasard selon les proportions du nœud | 13 |
| split | découpe (d'un nœud) | la question d'un nœud d'arbre : une feature et un seuil, qui envoient chaque exemple à gauche ($x_j \le s$) ou à droite ; rien à voir avec le découpage entraînement / test | 13 |
| gain (d'un split), gain d'information | impurity decrease, information gain | $I(\text{parent}) - \frac{n_G}{n} I(G) - \frac{n_D}{n} I(D)$ ; avec l'entropie, le gain d'information | 13 |
| souche | decision stump | un arbre de profondeur 1 : une seule question, l'apprenant faible type d'AdaBoost | 13, 14 |
| pré-élagage, élagage | pre-pruning, pruning | arrêter la croissance d'un arbre (`max_depth`, `min_samples_leaf`…), ou couper les sous-arbres d'un arbre complet | 13 |
| élagage coût-complexité | minimal cost-complexity pruning | garder le sous-arbre qui minimise $R(T) + \alpha\lvert T\rvert$ (`ccp_alpha`) | 13 |
| importance des features (MDI) | mean decrease in impurity | la somme des gains pondérés des splits de chaque feature, normalisée ; biaisée vers les features à beaucoup de valeurs | 13 |
| nuage gaussien | blob | groupe de points tirés autour d'un centre selon une loi normale (`make_blobs` de scikit-learn) | 13 |
| Naïve Bayes (gaussien, multinomial) | naive Bayes, bayésien naïf ; Gaussian, multinomial naive Bayes | classifieur qui applique la règle de Bayes en supposant les features indépendantes sachant la classe : simple et rapide, souvent bon classifieur, mais ses probabilités sont peu fiables ; le gaussien met une loi normale par classe et par feature (mesures), le multinomial une loi multinomiale par classe sur un vocabulaire (comptes de mots) | 4, MP1, 13 |
| lissage additif | additive smoothing, Lidstone smoothing | le lissage du ch. 6 (pseudo-compte $\alpha$), sous son nom général : $\frac{N_{cj} + \alpha}{N_c + \alpha p}$, $p$ étant la taille du vocabulaire ; on réserve souvent « Laplace » à $\alpha = 1$ (*add-one*) et « Lidstone » à $0 < \alpha < 1$ | 13 |
| TF-IDF | term frequency, inverse document frequency | pondérer chaque compte de mot par $\ln\frac{1 + n}{1 + \mathrm{df}} + 1$ pour baisser le poids des mots présents partout (`TfidfVectorizer`) | 13 |
| variable de substitution | proxy, proxy variable ; indicateur indirect, substitut | une feature qui porte indirectement une information qu'on n'a pas donnée au modèle, souvent un attribut sensible qu'elle révèle sans le nommer (un code postal et l'origine sociale ; la place « Husband » ou « Wife » dans le foyer et le sexe) | 2, 13, MP3 |
| explication post hoc | post-hoc explanation | explication d'un modèle déjà entraîné (importance par permutation, SHAP), qui approche son comportement sans en être la règle | 13 |
| ensemble (de modèles) | ensemble, ensemble learning | groupe de modèles dont on combine les prédictions (vote, moyenne, somme pondérée) ; rien à voir avec un ensemble au sens des maths (0A) | 14 |
| vote à la pluralité, vote pondéré | plurality voting, weighted voting | la classe la plus citée gagne, même sans majorité absolue ; chaque classe reçoit la somme des poids des membres qui la désignent | 14 |
| vote dur, vote souple | hard voting, soft voting | compter les classes prédites ; moyenner les probabilités (`predict_proba`) et prendre la plus grande (les forêts de scikit-learn) | 14 |
| théorème du jury | Condorcet's jury theorem | des votants indépendants justes avec la probabilité $q > 0{,}5$ font une majorité de plus en plus juste quand ils sont nombreux ; pire que chacun si $q < 0{,}5$ | 14 |
| out-of-bag (OOB) | hors du sac | les exemples qu'un membre d'un bagging n'a pas tirés (environ 36,8 % du jeu) ; le score out-of-bag les prédit avec les seuls membres qui ne les ont pas vus | 14 |
| bagging | bootstrap aggregating | entraîner chaque membre sur son propre bootstrap et moyenner leurs prédictions ; réduit la variance | 14 |
| pasting | pasting | variante du bagging qui tire sans remise moins de $n$ exemples par membre (`bootstrap=False`, `max_samples` < 1) | 14 |
| forêt aléatoire | random forest | bagging d'arbres avec, à chaque nœud, un tirage de `max_features` features parmi lesquelles chercher le split | 14 |
| feature bagging | tirage de features | le tirage d'un sous-ensemble de features à chaque nœud d'un arbre de forêt aléatoire, qui décorrèle les arbres | 14 |
| ExtraTrees | extremely randomized trees | ensemble d'arbres dont chaque feature candidate reçoit un seuil tiré au hasard, sans bootstrap par défaut | 14 |
| apprenant faible, apprenant fort | weak learner, strong learner | un classifieur à peine meilleur que le hasard (une souche) ; un classifieur juste la plupart du temps | 14 |
| boosting | boosting | entraîner des membres l'un après l'autre, chacun concentré sur les erreurs des précédents, puis les combiner par une somme pondérée ; réduit le biais | 14 |
| AdaBoost | adaptive boosting | boosting qui repondère les exemples (les mal classés pèsent plus) et donne à chaque membre un poids $\alpha_m$ selon son erreur pondérée | 14 |
| SAMME | stagewise additive modeling using a multi-class exponential loss | la version multi-classe d'AdaBoost (Zhu et coll., 2009) : $\alpha_m = \eta \cdot (\ln\frac{1 - \varepsilon_m}{\varepsilon_m} + \ln(K - 1))$ ; celle d'`AdaBoostClassifier` | 14 |
| gradient boosting | gradient boosting | boosting qui ajuste chaque nouvel arbre aux pseudo-résidus (le gradient de la loss changé de signe) et ajoute sa prédiction multipliée par le learning rate | 14 |
| pseudo-résidus | pseudo-residuals | $-\partial \ell / \partial F$, la cible de chaque arbre d'un gradient boosting ; les résidus $y - F$ pour la loss quadratique | 14 |
| shrinkage | rétrécissement | multiplier la contribution de chaque arbre d'un boosting par un learning rate $\eta < 1$ : plus d'arbres, meilleure généralisation | 14 |
| gradient boosting stochastique | stochastic gradient boosting | chaque arbre n'utilise qu'une fraction des exemples, tirée sans remise (`subsample` < 1) | 14 |
| gradient boosting par histogrammes | histogram-based gradient boosting | ranger les valeurs de chaque feature dans quelques centaines d'intervalles et ne tester que leurs bornes (`HistGradientBoosting`, LightGBM, XGBoost) | 14 |
| importance par permutation | permutation importance | baisse du score quand on mélange les valeurs d'une feature sur un jeu de validation (`permutation_importance`) ; corrige les biais de l'importance MDI | 14 |
| importance par retrait | drop-column importance | baisse du score de validation quand on réentraîne le modèle sans une feature (ou un groupe) ; plus coûteuse que la permutation, elle laisse le modèle se rabattre sur des variables de substitution | 14 |
| stacking, méta-modèle | stacking, meta-learner | combiner des modèles par un second modèle entraîné sur leurs prédictions hors échantillon (`StackingClassifier`) | 14 |
| modèle de fondation tabulaire | tabular foundation model | modèle pré-entraîné sur de très nombreux datasets (synthétiques) qui prédit sur un nouveau tableau sans entraînement (TabPFN) | 14 |
| encodage natif (des catégorielles) | native categorical support | l'arbre trie à chaque nœud les catégories selon leur gradient moyen et coupe la liste triée : le meilleur partage en deux groupes en un split (`categorical_features="from_dtype"`, LightGBM, XGBoost) | 14 |
| importance par gain, par nombre de splits | gain importance, split importance | importances d'un boosting lues sur ses arbres (entraînement) : le gain total des splits d'une feature, ou leur nombre (`feature_importances_` par défaut de LightGBM) ; favorisent les features aux nombreuses valeurs | 14 |
| early stopping intégré | built-in early stopping | le modèle met de côté une part de son entraînement et s'arrête seul (`early_stopping`, `validation_fraction`, `n_iter_no_change` ; `n_iter_`, `validation_score_`) | 14 |
| budget de calcul | compute budget | temps (de CPU, d'horloge) fixé avant une recherche de réglages ; `time.process_time()` compte le CPU de tous les fils du processus | 14 |
| estimateur (scikit-learn) | estimator | tout objet qui apprend à partir de données avec `fit` (un modèle, un transformateur, un clustering) ; ses hyperparamètres sont les arguments de son constructeur | 15 |
| prédicteur | predictor | estimateur qui prédit avec `predict` (et souvent `score`, `predict_proba` ou `decision_function`) | 15 |
| attribut appris | fitted attribute | attribut posé par `fit`, dont le nom finit par un tiret bas (`coef_`, `classes_`, `cluster_centers_`) ; il n'existe pas avant `fit` | 15 |
| monôme | monomial | produit de puissances de variables, $x_1^{a_1} \cdots x_p^{a_p}$, de degré $a_1 + \dots + a_p$ ; il y en a $\binom{p + d}{d}$ de degré au plus $d$ (`PolynomialFeatures`) | 15 |
| recherche en grille | grid search | essayer toutes les combinaisons des valeurs choisies pour chaque hyperparamètre, chacune notée par validation croisée (`GridSearchCV`) | 15 |
| recherche au hasard, recherche aléatoire | random search | essayer un nombre fixé de combinaisons tirées dans des listes ou des distributions (`RandomizedSearchCV`, `n_iter`) | 15 |
| candidat (d'une recherche) | candidate | une combinaison de valeurs d'hyperparamètres essayée par une recherche ; une ligne de `cv_results_` | 15 |
| réentraînement final | refit | après une recherche, réentraîner le meilleur candidat sur tout l'entraînement (`refit=True`, `best_estimator_`) | 15 |
| dimension effective | effective dimensionality | le petit nombre d'hyperparamètres qui comptent vraiment pour un problème donné ; l'argument de Bergstra et Bengio (2012) pour la recherche au hasard | 15 |
| distribution log-uniforme | log-uniform distribution | loi dont le logarithme est uniforme : autant de chances par ordre de grandeur (`scipy.stats.loguniform`), pour une régularisation ou un learning rate | 15 |
| optimisation bayésienne | Bayesian optimization | choisir chaque nouvel essai d'hyperparamètres d'après les résultats des précédents, à l'aide d'un modèle du score (Optuna et son algorithme TPE) | 15 |
| duck typing | typage canard | juger un objet à ses méthodes plutôt qu'à sa classe : scikit-learn accepte tout objet qui suit son interface | 15 |
| adaptateur | adapter, wrapper | classe qui enveloppe un objet pour lui donner l'interface qu'attend un autre outil (un estimateur de `mylearn` pour `cross_val_score`) | 15 |
| ColumnTransformer | column transformer | applique à chaque groupe de colonnes sa propre préparation (imputer et standardiser les nombres, encoder les catégories) et met les résultats côte à côte | 15 |
| calibration de Platt, régression isotone | Platt scaling, isotonic regression | recalibrer les scores d'un classifieur par une sigmoïde apprise sur eux, ou par une fonction croissante par morceaux (`CalibratedClassifierCV`) | 15 |
| pondération des classes | class weighting | donner plus de poids aux erreurs sur une classe rare ; `class_weight="balanced"` donne à la classe $c$ le poids $n/(K \cdot n_c)$ | 15 |
| persistance (d'un modèle) | model persistence | sauvegarder un modèle entraîné pour le recharger plus tard (`joblib`, `pickle`, `skops`, ONNX), avec les mêmes versions des bibliothèques | 15 |
| ONNX | Open Neural Network Exchange | format ouvert qui décrit un modèle pour le servir sans Python ; il ne sert qu'à prédire | 15 |
| réseau feed-forward, MLP | feed-forward network, multilayer perceptron | réseau dont les données vont des entrées vers les sorties sans jamais revenir en arrière ; un MLP « 784-128-10 » a une couche cachée de 128 neurones et 10 neurones de sortie | 16 |
| couche cachée | hidden layer | couche de neurones entre l'entrée et la sortie, dont les valeurs n'apparaissent ni dans les données ni dans la prédiction | 16 |
| graphe orienté acyclique (DAG) | directed acyclic graph | graphe dont les arêtes ont un sens et où aucun chemin ne revient à son départ ; le graphe d'un réseau feed-forward | 16 |
| parent, enfant ; ancêtre, descendant | parent, child ; ancestor, descendant | une arête A → B fait de A un parent de B ; un ancêtre de B est le départ d'un chemin qui mène à B | 16 |
| ordre topologique | topological order | liste des nœuds d'un DAG où chacun vient après ses parents : un ordre de calcul ; algorithme de Kahn | 16 |
| rétroaction | feedback | boucle qui ramène la sortie d'un nœud à son entrée ; la passe arrière n'en est pas une | 16 |
| synchrone, asynchrone | synchronous, asynchronous | calculs déclenchés par une horloge commune, ou par chaque nœud dès qu'il a fini ; sur GPU, PyTorch est asynchrone (`torch.cuda.synchronize()` pour chronométrer) | 16 |
| horodatage | time stamp | heure de calcul attachée à une donnée par le nœud qui l'envoie ; un nœud recalcule quand toutes ses entrées sont plus récentes que son dernier calcul | 16 |
| échantillonneur-bloqueur | sample-and-hold | une valeur arrivée sur une arête du graphe y reste disponible jusqu'à ce qu'une autre la remplace (le mot vient de l'électronique) | 16 |
| fan-in, fan-out | entrées, sorties d'une couche | nombre d'entrées $n_{in}$ et de neurones $n_{out}$ d'une couche dense ; ils fixent l'échelle des initialisations | 16 |
| initialisation LeCun, Glorot (Xavier), He (Kaiming) | LeCun, Glorot, He initialization | poids tirés de variance $1/n_{in}$, $2/(n_{in} + n_{out})$ ou $2/n_{in}$, pour garder la variance des activations d'une couche à l'autre (He pour ReLU, Glorot pour tanh) | 16 |
| brisure de symétrie | symmetry breaking | des poids initiaux différents empêchent les neurones d'une couche de rester identiques (« jumeaux ») pendant l'entraînement | 16 |
| neurone mort | dead neuron | neurone ReLU dont la somme pondérée est négative pour tous les exemples : il sort toujours 0 et ne reçoit plus de gradient | 16 |
| LSUV | layer-sequential unit-variance | initialisation réglée sur un batch de données : chaque couche, l'une après l'autre, est divisée par l'écart-type de ses sorties | 16 |
| bloc feed-forward (FFN) | position-wise feed-forward network | MLP à deux couches appliqué à chaque position dans chaque couche d'un Transformer | 16 |
| fonction de transfert | transfer function | autre nom de la fonction d'activation, employé par le livre | 17 |
| effondrement (d'un réseau linéaire) | collapse of a linear network | sans activation, une pile de couches denses est une seule application affine : $\mathbf{W} = \mathbf W_1 \cdots \mathbf W_L$, et la profondeur n'ajoute rien | 17 |
| affine par morceaux | piecewise linear | fonction faite de morceaux de droite, continue quand ils se raccordent en des coudes (ReLU ; l'escalier ne l'est pas) ; ce que calcule un réseau ReLU d'une entrée | 17 |
| marche unité, marche de Heaviside, fonction signe | unit step, Heaviside step, sign function | fonctions en escalier : 0 puis 1 au-delà d'un seuil (au seuil : la valeur de droite, convention du livre et de mylearn), ou $-1$ puis 1 ; dérivée nulle partout où elle existe | 17 |
| ReLU, leaky ReLU, PReLU, ReLU décalée | ReLU, leaky ReLU, parametric ReLU, shifted ReLU | $\max(0, z)$ ; une petite pente $\alpha$ pour $z < 0$ (0,01 par défaut dans PyTorch) ; la même pente, apprise ; $\max(z, -c)$ avec $c > 0$ | 17 |
| maxout | maxout | maximum de plusieurs fonctions affines de la même entrée ; convexe, affine par morceaux, et ReLU en est un cas particulier | 17 |
| ReLU bruitée | noisy ReLU | ReLU appliquée à $z$ plus un bruit gaussien tiré à chaque passe : deux passes du même exemple diffèrent | 17 |
| softplus | softplus | $\frac{1}{\beta}\ln(1 + e^{\beta z})$, une ReLU lissée de dérivée $\sigma(\beta z)$ ; linéaire au-delà d'un seuil, pour ne pas déborder | 17 |
| ELU | exponential linear unit | $z$ pour $z > 0$, $\alpha(e^{z} - 1)$ sinon : lisse, et descend jusqu'à $-\alpha$ | 17 |
| SiLU, swish | sigmoid linear unit, swish | $z \cdot \sigma(\beta z)$ ; SiLU pour $\beta = 1$ ; non monotone, de minimum $\approx -0{,}278$ (pour $\beta = 1$) ; tend vers ReLU quand $\beta \to \infty$ | 17 |
| SwiGLU | unité linéaire à porte (*gated linear unit*, GLU) avec SiLU | bloc feed-forward « à porte » des Transformers récents : $(\mathrm{SiLU}(\mathbf{x}\mathbf{W}) \odot \mathbf{x}\mathbf{V})\mathbf W_2$, la largeur cachée réduite aux 2/3 de $4d$ pour garder le même nombre de paramètres (LLaMA) | 16, 17 |
| GELU | Gaussian error linear unit | $z \cdot \Phi(z)$, avec $\Phi$ la fonction de répartition de $\mathcal{N}(0, 1)$ ; l'activation des Transformers ; approximation par tanh | 17 |
| saturation | saturation | zone où la dérivée d'une activation est presque nulle (les plateaux d'une sigmoïde ou de tanh) : le gradient qui la traverse s'éteint | 17 |
| température (d'une softmax) | temperature | $\mathrm{softmax}(\mathbf{z}/T)$ : $T < 1$ concentre les probabilités sur le plus grand score, $T > 1$ les rapproche de l'uniforme | 17 |
| log-softmax | log-softmax | $z_k - \log\sum_j e^{z_j}$, calculé par log-sum-exp : jamais $\log 0$, même quand une probabilité s'arrondit à 0 | 17 |
| Jacobienne | Jacobian | matrice des dérivées partielles des sorties d'une fonction (une couche, la softmax) par rapport à ses entrées ; ses valeurs singulières disent de combien elle étire ou écrase un vecteur | 16, 17 |
| Jacobienne de la softmax | softmax Jacobian | $\mathbf{J} = \mathrm{diag}(\mathbf{p}) - \mathbf{p}^\top\mathbf{p}$ : symétrique, lignes de somme nulle, non inversible ; $\mathbf{g}\mathbf{J} = \mathbf{p} \odot (\mathbf{g} - \mathbf{g}\cdot\mathbf{p})$ sans la former | 17 |
| test paramétré | parametrized test | un test pytest exécuté une fois par cas d'une liste (`@pytest.mark.parametrize`), chaque cas avec son id | 17 |
| test de propriété | property-based test | test qui vérifie une propriété générale (croissance, symétrie, somme à 1) sur de nombreuses entrées, plutôt qu'une valeur précise | 17 |
| delta (d'un neurone) | delta, error term | $\delta_j = \partial L / \partial z_j$, la dérivée de la loss par rapport à la pré-activation du neurone : $\Delta L \approx \delta_j \cdot \Delta z_j$ ; le livre l'appelle ainsi pour la dérivée par rapport à la sortie | 18 |
| passe avant, passe arrière | forward pass, backward pass | l'aller calcule les sorties couche par couche et garde le cache $(\mathbf a_{\text{prev}}, \mathbf{z})$ ; le retour calcule les deltas et les gradients de la sortie vers l'entrée | 16 |
| étape de mise à jour | update step | $w \leftarrow w - \eta \cdot \partial L / \partial w$ après la rétropropagation ; au sens strict, elle n'en fait pas partie (c'est le rôle des optimiseurs) | 18 |
| règle de la chaîne à plusieurs chemins | multivariable chain rule | la dérivée par rapport à une quantité qui agit par plusieurs chemins est la somme des dérivées le long de chaque chemin : d'où la somme $\sum_k w_{jk} \cdot \delta_k$ | 18 |
| différentiation automatique en mode inverse | reverse-mode automatic differentiation | parcourir le graphe de calcul de la sortie vers les entrées pour obtenir le gradient d'un résultat par rapport à toutes ses entrées, pour un petit multiple du coût du calcul ; la rétropropagation en est un cas | 18 |
| gradient évanescent, explosif | vanishing, exploding gradient | gradient qui diminue de façon géométrique en remontant les couches (ou les pas de temps d'un RNN), parce qu'il est un produit de facteurs presque toujours plus petits que 1 ; des facteurs plus grands que 1 le font exploser (*exploding gradient*) ; dans un RNN, le gradient qui remonte $k$ pas est un produit de $k$ jacobiennes, qui tend sûrement vers 0 si la norme spectrale de $W_{hh}$ est inférieure à 1 | 0B, 22 |
| loss calculée sur les logits | loss on logits | cross-entropy calculée directement à partir des scores bruts (`log_softmax`, forme stable de la BCE) : jamais de $\log 0$, et un gradient $\mathbf{p} - \mathbf{y}$ | 18 |
| erreur relative (d'un gradient) | relative error | $\lvert g_a - g_n\rvert / \max(\lvert g_a\rvert + \lvert g_n\rvert, 10^{-12})$ entre gradient analytique et numérique ; sous $10^{-7}$ juste, au-dessus de $10^{-3}$ un bug | 18 |
| accumulation des gradients | gradient accumulation | les gradients s'ajoutent (`+=`) : un nœud utilisé deux fois reçoit la somme de ses contributions, et plusieurs petits batches peuvent préparer une seule mise à jour ; d'où `zero_grad()` | 18 |
| micro-autograd | micro-autograd | moteur de différentiation automatique minimal sur des scalaires (une classe `Value`, à la manière de *micrograd*) | 18 |
| descente par batch | batch gradient descent | une mise à jour par epoch, avec le gradient moyen de tout l'entraînement : lisse mais rare ; un algorithme hors ligne | 19 |
| descente de gradient stochastique (SGD) | stochastic gradient descent | une mise à jour par exemple, tiré dans un ordre aléatoire : bruitée ; dans les bibliothèques, « SGD » désigne d'habitude la descente par mini-batches | 19 |
| descente par mini-batches | mini-batch gradient descent | une mise à jour par groupe de quelques dizaines d'exemples : le compromis utilisé presque partout | 19 |
| algorithme en ligne, hors ligne | online, offline algorithm | en ligne : traite chaque exemple dès qu'il arrive, sans le garder ; hors ligne : a besoin de tous les exemples à chaque passage | 19 |
| planning (de learning rate) | learning-rate schedule | règle qui fait varier le learning rate au fil des epochs ou des pas : exponentiel, par paliers, sur l'erreur, bold driver, warmup et cosinus | 19 |
| paramètre de décroissance | decay parameter | le facteur $\gamma$, proche de 1, par lequel on multiplie le learning rate : $\eta_k = \eta_0 \cdot \gamma^k$ | 19 |
| planning par paliers | step decay, interval decay | learning rate multiplié par $\gamma$ toutes les $s$ epochs : $\eta_0 \cdot \gamma^{\lfloor k/s \rfloor}$ (`StepLR`) | 19 |
| bold driver | bold driver | planning qui augmente un peu le learning rate quand la loss d'une epoch baisse et le divise par 2 quand elle monte | 19 |
| warmup | échauffement | montée linéaire du learning rate de 0 à sa valeur maximale pendant les premiers pas, avant sa décroissance | 19 |
| momentum | momentum, élan | vitesse gardée d'un pas à l'autre : $b = \mu b + g$, $w \leftarrow w - \eta b$ (convention de PyTorch) ; amortit les zigzags et aide à traverser les plateaux | 19 |
| momentum de Nesterov | Nesterov momentum, Nesterov accelerated gradient | momentum dont le gradient est pris au point où la vitesse va mener ; PyTorch l'écrit au point courant, $w \leftarrow w - \eta \cdot (g + \mu b)$ | 19 |
| tampon (d'un optimiseur) | buffer, optimizer state | ce qu'un optimiseur garde d'un pas à l'autre pour chaque paramètre (vitesse, moyennes mobiles) ; il coûte de la mémoire (deux nombres par paramètre pour Adam) | 19 |
| Adagrad | Adagrad, adaptive gradient | divise le gradient de chaque poids par la racine de la somme de ses carrés : un pas par poids, qui ne fait que rétrécir | 19 |
| RMSprop | RMSprop | divise le gradient de chaque poids par la racine d'une moyenne mobile exponentielle de ses carrés (`alpha=0.99` dans PyTorch) | 19 |
| Adadelta | Adadelta | RMSprop dont le learning rate est remplacé par la racine d'une seconde moyenne mobile, celle des carrés des pas ; $\epsilon$ sous les racines | 19 |
| Adam | Adam, adaptive moment estimation | moyennes mobiles du gradient (un momentum) et de son carré (une échelle), corrigées de leur biais : $w \leftarrow w - \eta \cdot \hat m / (\sqrt{\hat v} + \epsilon)$ | 19 |
| AdamW | AdamW | Adam à weight decay découplé : $w \leftarrow w(1 - \eta\lambda)$, puis le pas d'Adam sur le gradient brut (Loshchilov et Hutter, 2019) | 19 |
| moyenne mobile exponentielle | exponential moving average, EMA | $m_t = \beta m_{t-1} + (1 - \beta) \cdot x_t$ : toutes les valeurs passées comptent, avec des poids $(1 - \beta)\beta^k$ ; mémoire d'environ $1/(1 - \beta)$ valeurs ; appliquée aux poids d'un réseau après chaque pas d'optimisation, c'est l'**EMA des poids**, la copie qui sert à générer (B5) | 19 |
| correction de biais | bias correction | division d'une moyenne mobile partie de 0 par $1 - \beta^t$, la somme de ses poids, pour la remettre au bon niveau dès le premier pas (Adam) | 19 |
| gradient clipping | écrêtage du gradient | si la norme globale de tous les gradients dépasse un seuil $c$, les multiplier tous par $c / \lVert g \rVert$ : même direction, longueur bornée (`clip_grad_norm_`) | 19 |
| apprentissage hiérarchique | hierarchical learning | chaque couche d'un réseau profond travaille sur les sorties de la précédente, donc sur des motifs de plus en plus grands et abstraits | 20 |
| forme (d'un tenseur) | shape | la taille de chaque dimension : `(32, 3, 28, 28)` ; le nombre d'éléments en est le produit | 20 |
| dtype | data type | le type des nombres d'un tenseur : `torch.float32` par défaut pour les réels (NumPy : `float64`), `int64` pour les labels | 20 |
| device | appareil | là où vit un tenseur et où se font ses calculs : `"cpu"` ou `"cuda"` ; modèle et données doivent être sur le même | 20 |
| NCHW | NCHW | l'ordre des axes d'un mini-batch d'images dans PyTorch : exemples, canaux, hauteur, largeur (Keras et TensorFlow : NHWC) | 20 |
| couche d'entrée | input layer | la mémoire où l'on place les données avant la première couche de calcul ; elle n'a pas de neurones | 20 |
| couche de sortie | output layer | la dernière couche, dont le nombre de neurones dépend du problème (1 pour une régression, $K$ pour $K$ classes) ; elle rend des logits | 20 |
| dropout inversé | inverted dropout | dropout qui divise les activations gardées par $1 - p$ pendant l'entraînement, pour ne rien changer en évaluation ; la version de PyTorch | 20 |
| statistiques glissantes | running statistics | moyenne et variance (non biaisée) qu'une batchnorm tient à jour par moyenne mobile pendant l'entraînement et utilise en évaluation (`running_mean`, `running_var`) | 20 |
| buffer (d'un module) | buffer | tenseur d'un `nn.Module` qui n'est pas un paramètre appris mais fait partie de son état (les statistiques glissantes) ; sauvegardé dans le `state_dict` | 20 |
| RMSNorm | root mean square normalization | layer norm sans centrage : on divise par la racine de la moyenne des carrés des features, puis on multiplie par $\gamma$ (LLaMA) | 20 |
| couche utilitaire | utility layer | couche sans neurones qui change la forme ou les valeurs d'un tenseur : aplatissement, remodelage, recadrage, zero-padding, suréchantillonnage, bruit | 20 |
| aplatissement | flatten | remodelage qui met à plat tout un tenseur (sauf, pour `nn.Flatten`, la dimension des exemples) | 20 |
| zero-padding | remplissage de zéros | bordure de zéros ajoutée autour d'une image, par exemple pour qu'une convolution garde sa taille | 20 |
| suréchantillonnage | upsampling | agrandir un tenseur en répétant (ou en interpolant) ses valeurs, sans paramètres (`nn.Upsample`) ; l'inverse du pooling | 20, 25 |
| accuracy top-5 | top-5 accuracy | part des exemples dont la bonne classe est parmi les 5 plus probables ; le top-1 ne compte que la plus probable | 20 |
| connexion résiduelle | residual connection | un bloc calcule $\mathbf{x} + F(\mathbf{x})$ : le gradient garde une voie directe, ce qui permet d'entraîner des réseaux de centaines de couches (ResNet, 2015) ; l'anglais dit parfois aussi *skip connection*, que le workbook réserve à la connexion de saut du U-Net (B5), qui concatène au lieu d'additionner | 20 |
| hook | hook | fonction qu'on accroche à un module PyTorch et qu'il appelle à chaque passe avant ou arrière (pour lire des activations ou des gradients) ; c'est une raison d'appeler `model(x)` plutôt que `model.forward(x)` | 20 |
| `nn.Module` | module | la classe de base des modèles PyTorch : couches en attributs, passe avant dans `forward`, appel par `model(x)` | 20 |
| `Dataset`, `DataLoader` | dataset, data loader | un objet qui rend l'exemple numéro `i` (`__getitem__`) et sa longueur ; un itérateur qui en fait des mini-batches, mélangés ou non | 20 |
| mode entraînement, mode évaluation | training mode, evaluation mode | `model.train()` et `model.eval()` : changent le comportement du dropout et de la batchnorm, pas l'autograd | 20 |
| `state_dict` | state dictionary | dictionnaire des paramètres et des buffers d'un modèle (ou de l'état d'un optimiseur), ce qu'on sauvegarde | 20 |
| checkpoint (d'entraînement) | training checkpoint | sauvegarde qui permet de reprendre un entraînement : modèle, optimiseur, epoch, graines | 20 |
| ablation | ablation study | retirer (ou ajouter) un composant à la fois, toutes choses égales par ailleurs, pour mesurer ce qu'il apporte | 20 |
| explicabilité | explainability, interpretability | capacité à dire pourquoi un modèle a pris une décision ; une explication complète n'est pas forcément satisfaisante | 20 |
| boîte noire | black box | modèle dont on ne peut pas expliquer les décisions de l'extérieur | 20 |
| explication contrefactuelle | counterfactual explanation | « ce qu'il faudrait changer pour obtenir une autre décision » (S. Wachter et coll., 2017) | 20 |
| biais de sélection | selection bias | les données ne représentent qu'une partie des cas : une banque n'observe le remboursement que des prêts qu'elle a accordés | 20 |
| règlement européen sur l'IA | AI Act (règlement (UE) 2024/1689) | règlement qui classe les systèmes d'IA par niveau de risque et leur impose des obligations (transparence, documentation, résumé des données d'entraînement des modèles à usage général, art. 53) | 20 |
| RGPD | GDPR (règlement (UE) 2016/679) | règlement européen sur la protection des données personnelles ; son article 22 encadre les décisions entièrement automatisées | 20 |
| noyau (d'une convolution) | kernel, filter | la petite grille de poids d'un filtre, de forme $(C_{in}, k_h, k_w)$, que l'on fait glisser sur l'image | 21 |
| corrélation croisée | cross-correlation | somme des produits du noyau et de chaque morceau de l'entrée, sans retourner le noyau : ce que calcule `nn.Conv2d` (la convolution des mathématiciens le retourne) | 21 |
| partage de poids | weight sharing | les mêmes poids servent à toutes les positions de l'image : un filtre a un nombre de poids indépendant de la taille de l'image | 21 |
| champ récepteur | receptive field | les pixels de l'entrée dont dépend une sortie ; il grandit avec la profondeur, les strides et les poolings : $r_\ell = r_{\ell-1} + (k_\ell - 1)\prod_{i<\ell} s_i$ | 21 |
| ancre, pixel focal | anchor, focal pixel | la case du noyau posée sur le pixel calculé (en général le centre), et ce pixel | 21 |
| carte d'activation | feature map, activation map ; « carte de caractéristiques » (écarté) | la sortie d'un filtre : une grille qui dit où, dans l'entrée, son motif est présent ; une couche de $C_{out}$ filtres en produit $C_{out}$ | 21 |
| détecteur de motif | feature detector | un filtre vu comme ce qu'il cherche : sa sortie est grande là où l'entrée ressemble à son noyau | 21 |
| dilatation | dilation, atrous convolution | espacer les poids du noyau de $d - 1$ pixels : il couvre $d(k - 1) + 1$ pixels sans poids en plus | 21 |
| convolution par canal | depthwise convolution | `groups=C_in` : un filtre d'un seul canal par canal d'entrée, sans mélange entre canaux | 21 |
| convolution séparable | depthwise separable convolution | une convolution par canal suivie d'une convolution 1 × 1 (MobileNet) | 21 |
| convolution 1 × 1 | pointwise convolution | une couche dense appliquée à chaque pixel, sur ses canaux : change le nombre de canaux à faible coût | 21 |
| convolution 1D | 1D convolution | un filtre qui glisse dans une seule direction (une phrase, un signal) | 21 |
| im2col | im2col, unfold | ranger chaque morceau de l'image dans une colonne, pour faire de la convolution un seul produit matriciel (`F.unfold`) | 21 |
| convolution transposée | transposed convolution, fractionally strided convolution | convolution qui agrandit : chaque pixel dépose une copie du noyau, tous les $s$ pixels ; $H_{out} = (H - 1)s - 2p + k$ ; pas l'inverse d'une convolution | 21 |
| artefacts en damier | checkerboard artifacts | motifs réguliers d'une image générée par une convolution transposée dont le noyau n'est pas un multiple du stride | 21 |
| pooling moyen global | global average pooling | moyenne de chaque canal sur toutes ses positions : $(C, H, W) \to (C,)$ ; la tête des CNN modernes | 21 |
| maximisation d'activation | activation maximization | chercher, par montée de gradient sur l'entrée (poids fixés), l'image qui excite le plus un filtre, une couche ou une classe | 21, 28 |
| Grad-CAM | gradient-weighted class activation mapping | carte d'attribution : les cartes d'une couche profonde pondérées par le gradient du score d'une classe | 21 |
| exemple adversarial | adversarial example | entrée modifiée de façon presque invisible, calculée pour tromper le modèle ; la différence est la perturbation adversariale | 21 |
| attaque ciblée, non ciblée | targeted, untargeted attack | chercher une classe choisie, ou n'importe quelle erreur | 21 |
| perturbation universelle | universal adversarial perturbation | une même perturbation qui trompe un classifieur sur la plupart des images (S.-M. Moosavi-Dezfooli et coll., 2017) | 21 |
| FGSM, PGD | fast gradient sign method, projected gradient descent | $\mathbf{x} + \varepsilon\ \operatorname{sign}(\nabla_{\mathbf{x}} L)$ en un pas ; PGD le répète à petits pas, ramené dans la boule de rayon $\varepsilon$ | 21 |
| entraînement adversarial | adversarial training | entraîner sur des exemples attaqués : la défense la plus solide, coûteuse | 21 |
| transférabilité | transferability | une perturbation calculée pour un modèle en trompe souvent d'autres | 21 |
| Vision Transformer (ViT) | vision transformer | Transformer qui découpe l'image en patchs (16 × 16 pixels) traités comme des tokens | 21 |
| séquence | sequence | données ordonnées où chaque élément a un lien avec ses voisins : un texte, un signal, une série temporelle | 22 |
| fenêtre glissante | sliding window | un morceau de $w$ valeurs consécutives d'une série, qui sert d'entrée ; sa cible est la valeur $h$ pas plus loin (l'horizon) ; $N = \lfloor (T - w - h)/s \rfloor + 1$ fenêtres | 22 |
| réseau récurrent (RNN) | recurrent neural network | réseau qui lit une séquence pas à pas en gardant un état, avec les mêmes poids à chaque pas | 22 |
| état caché | hidden state | le vecteur $h_t$ qu'un RNN met à jour à chaque entrée : un résumé de taille fixe de ce qu'il a lu | 22 |
| taille de l'état | hidden size | le nombre $H$ de valeurs de l'état d'une couche récurrente (`hidden_size` de PyTorch), un hyperparamètre | 22 |
| pas de temps | time step | une position de la séquence ; `nn.LSTM` attend `(T, N, D)` par défaut, `(N, T, D)` avec `batch_first=True` | 22 |
| déroulement | unrolling | dessiner (ou calculer) une copie de la cellule par pas de temps : un réseau profond de $T$ couches aux poids partagés ; le schéma **déroulé** (*unrolled*) s'oppose au schéma **enroulé** (*rolled*), une seule cellule avec une boucle | 22 |
| rétropropagation dans le temps (BPTT) | backpropagation through time | la rétropropagation appliquée au réseau déroulé ; les gradients d'un poids s'additionnent sur tous les pas ; tronquée (*truncated BPTT*) : par morceaux de séquence | 22 |
| dépendance à long terme | long-term dependency | une sortie qui dépend d'une entrée lointaine, que la descente de gradient a du mal à relier | 22 |
| porte | gate | vecteur de valeurs entre 0 et 1 (une sigmoïde) qui multiplie une autre valeur élément par élément | 22 |
| LSTM | long short-term memory | cellule à mémoire $c_t$ et portes d'entrée, d'oubli et de sortie (ordre PyTorch $i, f, g, o$) : $c_t = f \odot c_{t-1} + i \odot g$, $h_t = o \odot \tanh c_t$ (S. Hochreiter et J. Schmidhuber, 1997 ; porte d'oubli : F. Gers et coll., 2000) | 22 |
| mémoire de cellule | cell state | le vecteur $c_t$ d'un LSTM, mis à jour par une somme : le chemin additif où le gradient ne traverse que la porte d'oubli | 22 |
| carrousel à erreur constante | constant error carousel (CEC) | l'unité du LSTM de 1997 reliée à elle-même par un poids fixe de 1 et une activation identité : l'erreur y circule sans s'affaiblir | 22 |
| GRU | gated recurrent unit | cellule à deux portes, réinitialisation $r$ et mise à jour $z$, sans mémoire séparée (ordre PyTorch $r, z, n$) ; trois quarts des paramètres d'un LSTM (K. Cho et coll., 2014) | 22 |
| one-to-many, many-to-one, many-to-many | one-to-many, many-to-one, many-to-many | une entrée et une séquence en sortie ; une séquence et une sortie ; une séquence en entrée et en sortie (synchronisée ou décalée) | 22 |
| RNN profond, bidirectionnel | deep RNN, bidirectional RNN | couches récurrentes empilées (chacune rend toute sa séquence) ; deux RNN qui lisent la séquence dans les deux sens, sorties concaténées ($2H$ par pas) | 22 |
| CNN-LSTM | CNN-LSTM | une convolution appliquée à chaque image, puis un LSTM qui lit la suite des cartes | 22 |
| persistance (en prévision) | persistence, naive forecast | prévoir la dernière valeur connue ; persistance saisonnière : la valeur de la même période du cycle précédent ; la baseline à battre | 22 |
| validation glissante | time series cross-validation, rolling origin | plusieurs coupures successives dans le temps, l'entraînement toujours avant la validation (`TimeSeriesSplit`) | 22 |
| vocabulaire (d'un modèle de langue) | vocabulary | la liste des tokens connus et leur numéro (id) ; les autres deviennent le token inconnu (`<unk>`) | 22 |
| décodage glouton | greedy decoding | prendre à chaque pas le token le plus probable : déterministe, et sujet aux boucles | 22, 28 |
| top-k, top-p | top-k sampling, nucleus sampling | tirer le token suivant parmi les $k$ plus probables, ou parmi le plus petit ensemble dont la probabilité cumulée atteint $p$ (A. Holtzman et coll., 2020) | 22 |
| amorce | seed (text) | le début de texte donné au générateur, qu'il prolonge | 22 |
| modèle à espace d'états (SSM) | state space model | récurrence linéaire entraînable en parallèle (S4, Mamba) : un état de taille fixe, un coût linéaire en la longueur | 22 |
| avertissement | warning | message qui signale un problème possible sans arrêter le programme (`FutureWarning`, `DeprecationWarning`, `UserWarning`) ; une exception non rattrapée, elle, l'arrête | 23 |
| point d'arrêt, débogueur | breakpoint, debugger | `breakpoint()` arrête l'exécution et ouvre `pdb` à cet endroit pour inspecter les variables | 23 |
| backend (de Keras) | backend | la bibliothèque qui fait les calculs sous Keras : Theano, TensorFlow ou CNTK pour Keras 2 ; JAX, TensorFlow ou PyTorch pour Keras 3 | 23 |
| ordre C, ligne par ligne | C order, row-major order | rangement en mémoire où le dernier indice varie le plus vite : l'élément $(i, j, k)$ d'une forme $(D_1, D_2, D_3)$ est à la position $i D_2 D_3 + j D_3 + k$ | 23 |
| tenseur contigu | contiguous tensor | tenseur dont l'ordre de lecture est celui de sa mémoire ; `permute` et `.T` rendent des vues non contiguës, que `view` ne peut pas aplatir et que `.contiguous()` recopie | 23 |
| channels_first, channels_last | channels first, channels last | les canaux d'une image avant ou après la hauteur et la largeur : `(C, H, W)` (PyTorch) ou `(H, W, C)` (Keras, Pillow) ; on convertit avec `permute`, jamais `reshape` | 23 |
| historique (d'entraînement) | training history | les mesures de chaque epoch (loss et accuracy du train et de la validation) que rend `fit()` ; en PyTorch, un dictionnaire de listes | 23 |
| analyse des erreurs | error analysis | regarder où et pourquoi le modèle se trompe : matrice de confusion, exemples mal classés, labels douteux | 23 |
| mode inférence | inference mode | `torch.inference_mode()` : comme `torch.no_grad()`, mais plus strict et un peu plus rapide ; ses tenseurs ne peuvent plus servir à un calcul de gradient | 23 |
| callback | callback | fonction que `fit()` appelle à des moments précis (fin d'epoch…) : checkpoint, planning de learning rate, early stopping ; en PyTorch, quelques lignes dans la boucle | 23 |
| meilleur checkpoint | best checkpoint | les poids de l'epoch où la mesure de validation est la meilleure, sauvegardés pendant l'entraînement et rechargés à la fin | 23 |
| modèle pré-entraîné | pretrained model | modèle publié avec des poids appris sur un grand dataset (ImageNet…), et avec son prétraitement (`weights.transforms()`) et ses conditions d'utilisation | 23 |
| transfer learning | apprentissage par transfert | réutiliser un modèle pré-entraîné pour une nouvelle tâche : geler ses couches et entraîner une nouvelle tête, puis éventuellement faire du fine-tuning | 23 |
| geler (des couches) | freeze | empêcher la mise à jour de poids (`p.requires_grad_(False)`) : ils restent ceux du pré-entraînement | 23 |
| tête (d'un modèle) | head | les dernières couches, propres à la tâche (la couche de classification), que l'on remplace pour une nouvelle tâche | 23 |
| safetensors | safetensors | format de fichier de poids (Hugging Face) qui ne contient que des tenseurs et se charge sans exécuter de code, contrairement à pickle | 23 |
| max-norm (contrainte) | max-norm constraint | après chaque pas, ramener les poids qui arrivent sur un neurone sur la sphère de rayon $c$ si leur norme dépasse $c$ ; en PyTorch, `torch.renorm(W, 2, 0, c)` sous `no_grad` | 24 |
| espace de recherche | search space | l'ensemble des combinaisons d'hyperparamètres qu'une recherche peut essayer, un point par réglage, avec son score | 24 |
| recherche multirésolution | coarse-to-fine search | une grille large et grossière, puis des grilles plus fines autour des meilleures régions | 24 |
| journal d'expériences | experiment log, experiment tracking | une ligne par run : date, commit, réglages complets, graine, métriques, durée, machine ; MLflow, Weights & Biases et TensorBoard le font avec des graphiques | 24 |
| run | exécution | un entraînement complet, avec ses réglages (graine, hyperparamètres) et ses résultats : une ligne du journal d'expériences | 24 |
| données synthétiques | synthetic data | des exemples fabriqués par un programme, à volonté (`IterableDataset` en PyTorch) | 24 |
| worker (d'un `DataLoader`) | processus de chargement | un des `num_workers` processus qui préparent les mini-batches en parallèle de l'entraînement ; chacun a sa graine | 24 |
| multiplication-addition (MAC) | multiply-accumulate | une multiplication suivie d'une addition, l'unité de compte du coût d'une couche : $H_{out}W_{out}C_{out}C_{in}k^2$ pour une convolution, $n_{in}n_{out}$ pour une couche dense ; deux opérations | 24 |
| état porté | stateful RNN, carried state | l'état final de la ligne $i$ d'un batch sert d'état initial à la ligne $i$ du batch suivant ; en PyTorch, `(h, c)` passé au batch suivant après `detach()` | 24 |
| rétropropagation tronquée dans le temps | truncated BPTT | on porte les valeurs de l'état d'un morceau de séquence au suivant, mais pas les gradients (`detach()`) | 24 |
| couche appliquée à chaque pas | time-distributed layer | la même couche, avec les mêmes poids, appliquée à la sortie de chaque pas de temps ; en PyTorch, `nn.Linear` le fait sur la dernière dimension | 24 |
| API fonctionnelle | functional API | dans Keras, construire un modèle en appelant des couches sur des tenseurs, ce qui permet branches, fusions et couches partagées ; en PyTorch, c'est le rôle de `forward()` | 24 |
| couche partagée | shared layer | une même couche (un seul jeu de poids) utilisée à plusieurs endroits ou dans plusieurs modèles | 24 |
| précision mixte | mixed precision | calculer en 16 bits (`float16`, `bfloat16`) ce qui le supporte et garder en 32 bits ce qui demande de la précision (`torch.autocast`) | 24 |
| mise à l'échelle de la loss | loss scaling | multiplier la loss avant `backward()` et diviser les gradients avant le pas, pour que de petits gradients ne s'arrondissent pas à zéro en `float16` (`torch.amp.GradScaler`) | 24 |
| bfloat16 | bfloat16, brain floating point | nombre à virgule de 16 bits qui garde l'exposant du `float32` (moins de chiffres, même étendue) : pas besoin de mise à l'échelle de la loss | 24 |
| compilation (d'un modèle) | compilation, `torch.compile` | transformer un modèle en code optimisé à son premier appel (opérations fusionnées) ; la première passe est lente | 24 |
| autoencodeur | autoencoder | réseau entraîné à recopier son entrée en la faisant passer par un goulot : un encodeur produit un code, un décodeur reconstruit l'entrée | 25 |
| encodeur, décodeur | encoder, decoder | les deux moitiés d'un autoencodeur : l'encodeur $f_\theta$ réduit l'entrée à un code, le décodeur $g_\phi$ reconstruit à partir du code | 25 |
| goulot | bottleneck | la couche la plus étroite d'un autoencodeur, qui force le réseau à résumer son entrée | 25 |
| code, variables latentes | code, latent variables | les valeurs du goulot, qui représentent l'entrée ; *latent* : caché | 25 |
| espace latent | latent space | l'espace des codes, une dimension par variable latente ($d$ dimensions) | 25 |
| compression avec ou sans perte | lossy, lossless compression | sans perte : on retrouve exactement l'original (transformation inversible) ; avec perte : une partie de l'information disparaît | 25 |
| mélange paramétrique | parametric blending | mélanger les nombres qui décrivent deux objets (et non leurs données brutes, le mélange de contenu) | 25 |
| interpolation sphérique (slerp) | spherical linear interpolation | interpolation qui suit l'arc de grand cercle entre deux vecteurs : $\frac{\sin((1-t)\Omega)}{\sin\Omega}\mathbf z_0 + \frac{\sin(t\Omega)}{\sin\Omega}\mathbf z_1$ | 25 |
| autoencodeur débruiteur | denoising autoencoder | autoencodeur qui reçoit une entrée bruitée et doit rendre l'entrée propre | 25 |
| PSNR | peak signal-to-noise ratio | mesure de fidélité d'une image en décibels : $10\log_{10}(1/\text{MSE})$ pour des pixels dans $[0, 1]$ | 25 |
| VAE (autoencodeur variationnel) | variational autoencoder | autoencodeur dont l'encodeur donne une loi (moyenne et variance par latent), avec un terme KL vers le prior $\mathcal{N}(\mathbf{0}, \mathbf{I})$ ; son décodeur seul est un générateur | 25 |
| astuce de reparamétrisation | reparameterization trick | écrire un tirage $z = \mu + \sigma\varepsilon$ avec $\varepsilon \sim \mathcal{N}(0, 1)$ tiré à part, pour que le gradient passe par $\mu$ et $\sigma$ | 25 |
| ELBO | evidence lower bound | borne inférieure de $\ln p(\mathbf{x})$ : reconstruction attendue moins KL entre $q(\mathbf{z} \mid \mathbf{x})$ et le prior ; la loss du VAE est son opposé | 25 |
| β-VAE | β-VAE | VAE dont la KL est multipliée par $\beta$ ; $\beta > 1$ régularise davantage l'espace latent, au prix de reconstructions plus floues | 25 |
| effondrement du posterior | posterior collapse | le VAE ignore certains latents (ou tous) : leur loi devient le prior quelle que soit l'entrée, et leur KL tombe à 0 | 25 |
| détection d'anomalies | anomaly detection | repérer les exemples qui ne ressemblent pas aux données normales ; avec un autoencodeur, par l'erreur de reconstruction | 25 |
| deepfake | hypertrucage (terme de la version française de l'AI Act) | image, son ou vidéo générés ou truqués qui imitent une personne, un lieu ou un événement réels, par exemple pour faire dire ou faire à une personne ce qu'elle n'a pas dit ou fait ; à signaler (AI Act, art. 50) ; le terme anglais est gardé, celui des titres publiés des ch. 25 et 27 | 25 |
| état, transition | state, transition | l'état : les nombres qui décrivent l'environnement à un instant ; une transition : le passage d'un état au suivant après une action | 26 |
| épisode | episode | une suite complète d'interactions, de l'état initial à un état final (une partie entière) | 26 |
| politique | policy | règle qui associe une action, ou une loi de probabilité sur les actions, à chaque état : $a = \pi(s)$ | 26 |
| agent libre, déclenché | free-running, triggered agent | libre : agit de lui-même, en continu ; déclenché : attend qu'on le sollicite (chacun son tour) | 26 |
| processus de décision markovien (MDP) | Markov decision process | états, actions, probabilités de transition et récompenses, où l'état présent suffit pour prédire la suite | 26 |
| observabilité partielle | partial observability | l'agent ne voit qu'une partie de l'état (les cartes des adversaires sont cachées) | 26 |
| attribution du crédit | credit assignment | répartir le mérite d'un résultat tardif entre les actions qui y ont mené | 26 |
| exploration, exploitation | exploration, exploitation | essayer une action pour en savoir plus, ou jouer celle qui semble la meilleure | 26 |
| retour, retour total (TFR) | return, total future reward | somme des récompenses d'un pas et de toutes les suivantes | 26 |
| retour actualisé | discounted return | $G_t = \sum_k \gamma^k r_{t+k}$ ; $G_t = r_t + \gamma G_{t+1}$ | 26 |
| facteur d'actualisation | discount factor | $\gamma \in [0, 1]$ : le poids $\gamma^k$ d'une récompense reçue $k$ pas plus tard ; horizon effectif $\approx 1/(1-\gamma)$ | 26 |
| état terminal, épisode tronqué | terminal state, truncation | terminal : l'épisode est vraiment fini, la cible vaut $r$ ; tronqué : coupé par une limite, on amorce encore sur l'état suivant (`terminated`, `truncated` de Gymnasium) | 26 |
| L-learning | L-learning | algorithme naïf du livre : le retour total d'un coup remplace la valeur de sa case à la fin de chaque partie | 26 |
| table Q, valeur Q | Q-table, Q-value | une ligne par état, une colonne par action ; $Q(s, a)$ estime le retour obtenu en jouant $a$ dans $s$, puis en jouant bien | 26 |
| Q-learning | Q-learning | $Q(s, a) \leftarrow Q(s, a) + \alpha \cdot [r + \gamma \max_{a'} Q(s', a') - Q(s, a)]$, après chaque pas | 26 |
| erreur TD | temporal-difference error | $\delta = r + \gamma \max_{a'} Q(s', a') - Q(s, a)$ (ou avec $Q(s', a')$ pour SARSA) : l'écart entre la cible et la valeur actuelle | 26 |
| amorçage | bootstrapping (RL) | estimer une valeur à partir d'une autre estimation (la cible utilise la table) ; à ne pas confondre avec le bootstrap statistique du ch. 2 | 26 |
| politique gloutonne | greedy policy | jouer toujours l'action de plus grande valeur ($\arg\max_a Q(s, a)$) | 26 |
| politique softmax, de Boltzmann | softmax (Boltzmann) policy | tirer l'action $a$ avec la probabilité $e^{Q(s, a)/\tau} / \sum_b e^{Q(s, b)/\tau}$ | 26 |
| SARSA | SARSA | mise à jour sur $r + \gamma \cdot Q(s', a')$, où $a'$ est l'action choisie et jouée ensuite ; nom tiré de $s, a, r, s', a'$ | 26 |
| on-policy, off-policy | sur politique, hors politique | on-policy : apprend la valeur de la politique suivie, exploration comprise (SARSA) ; off-policy : la valeur d'une autre politique que celle qui produit les données (Q-learning, qui apprend la politique gloutonne) | 26 |
| équation de Bellman | Bellman equation | $Q^\ast(s, a) = \mathbb{E}[r + \gamma \max_{a'} Q^\ast(s', a')]$ : la valeur optimale comme point fixe | 26 |
| itération sur les valeurs | value iteration | appliquer la mise à jour de Bellman à toute la table quand le modèle est connu ; converge vers $Q^\ast$ | 26 |
| deep RL, DQN | deep reinforcement learning, deep Q-network | RL où un réseau remplace la table ; DQN reçoit l'état et rend une valeur Q par action | 26 |
| mémoire de rejeu | replay buffer, experience replay | mémoire des dernières transitions, dans laquelle on tire des mini-batches au hasard | 26 |
| réseau cible | target network | copie figée du réseau, recopiée de temps en temps, qui calcule les cibles de DQN | 26 |
| auto-apprentissage | self-play | l'agent joue contre lui-même ; l'adversaire fait partie de son environnement | 26 |
| RLHF | reinforcement learning from human feedback | ajuster un modèle de langage par RL sur un modèle de récompense appris à partir de préférences humaines, avec une pénalité KL | 26 |
| piratage de la récompense | reward hacking, specification gaming | l'agent maximise la récompense écrite sans faire ce qu'on voulait | 26 |
| recherche en largeur | breadth-first search | explorer un graphe par couches (les nœuds à 1 pas, puis à 2 pas…) : donne le plus court chemin de chaque nœud | 26 |
| récompense façonnée | reward shaping | récompense intermédiaire ajoutée pour guider l'apprentissage (un bonus quand l'agent se rapproche du but) ; sans précaution, elle peut changer ce que l'agent apprend | 26 |
| masque d'actions | action mask | la liste des actions permises dans un état (`info["action_mask"]`), pour ne jamais proposer un coup interdit | 26 |
| discrétiser | discretize | découper une variable continue en intervalles, pour qu'une table puisse lister ses valeurs (l'état de CartPole) | 26 |
| SARSA espéré | expected SARSA | variante de SARSA dont la cible prend l'espérance de $Q(s', \cdot)$ sous la politique, au lieu de l'action tirée | 26 |
| gradient de politique | policy gradient | méthodes qui ajustent directement les paramètres de la politique dans le sens qui augmente le retour espéré (REINFORCE, PPO) | 26 |
| réseau antagoniste génératif (GAN) | generative adversarial network | un générateur et un discriminateur entraînés l'un contre l'autre ; le livre écrit à tort *antagonistic* | 27 |
| discriminateur | discriminator | classifieur binaire qui rend la probabilité qu'un échantillon soit vrai ; appelé critique (*critic*) dans un WGAN | 27 |
| loss non saturante | non-saturating loss | le générateur minimise $-\ln D(G(\mathbf{z}))$ au lieu de $\ln(1 - D(G(\mathbf{z})))$ : même but, gradient fort quand $D$ repère les faux | 27 |
| discriminateur optimal | optimal discriminator | $D^\ast = p_{\text{data}} / (p_{\text{data}} + p_g)$, le meilleur discriminateur pour un générateur fixé | 27 |
| jeu à somme nulle | zero-sum game | jeu où les gains des joueurs s'additionnent à zéro, quelle que soit l'issue | 27 |
| minimax, maximin | minimax, maximin | choisir le coup dont le pire résultat est le meilleur ; $\min_j \max_i$ et $\max_i \min_j$ d'une matrice de gains | 27 |
| équilibre de Nash | Nash equilibrium | couple de stratégies où aucun joueur ne gagne à changer seul la sienne ; pour un GAN, $p_g = p_{\text{data}}$ et $D = \frac{1}{2}$ | 27 |
| DCGAN | deep convolutional GAN | GAN convolutif construit selon les règles de Radford (convolutions de stride 2, convolutions transposées, batchnorm, ReLU et tanh dans $G$, Leaky ReLU dans $D$) | 27 |
| effondrement de mode | mode collapse | le générateur ne couvre qu'une partie des pics (modes) de la distribution des données : total (un seul échantillon) ou partiel ; le livre écrit *modal collapse* | 27 |
| écart-type par mini-batch | minibatch standard deviation | couche de ProGAN qui donne au discriminateur l'écart-type moyen du mini-batch, pour qu'il voie un manque de variété | 27 |
| discrimination par mini-batch | minibatch discrimination | technique de Salimans et coll. (2016) : le discriminateur compare chaque échantillon aux autres du mini-batch | 27 |
| croissance progressive | progressive growing | entraîner un GAN de 4 × 4 jusqu'à la pleine résolution, en ajoutant des couches en fondu | 27 |
| GAN conditionnel | conditional GAN | GAN dont les deux réseaux reçoivent une information $y$ (un label, un texte) ; le générateur produit ce qu'on lui demande | 27 |
| distance de Wasserstein (1D) | Wasserstein distance, earth mover's distance | travail minimal pour transporter une distribution sur l'autre ; en 1D, l'aire entre les fonctions de répartition, la moyenne des écarts des échantillons triés à tailles égales | 27 |
| distance de Fréchet | Fréchet distance | entre deux gaussiennes : $\lVert \boldsymbol\mu_1 - \boldsymbol\mu_2 \rVert^2 + \operatorname{Tr}(\boldsymbol\Sigma_1 + \boldsymbol\Sigma_2 - 2(\boldsymbol\Sigma_1\boldsymbol\Sigma_2)^{1/2})$ | 27 |
| pénalité de gradient (WGAN-GP) | gradient penalty | terme qui pousse vers 1 la norme du gradient du critique, sur des points entre vraies et fausses données, à la place de l'écrêtage des poids du WGAN (Gulrajani et coll., 2017) | 27 |
| FID | Fréchet Inception distance | distance de Fréchet entre les features d'Inception v3 de vraies images et d'images générées ; plus petite, meilleure | 27 |
| precision et recall génératifs | precision and recall for generative models | fidélité (part des échantillons proches de vraies données) et diversité (part des vraies données approchées par un échantillon) | 27 |
| trace | trace | somme des éléments diagonaux d'une matrice carrée, égale à la somme de ses valeurs propres | 27 |
| montée de gradient sur l'entrée | gradient ascent on the input | modifier les pixels d'une image, réseau gelé, pour faire monter une activation : $\mathbf{x} \leftarrow \mathbf{x} + \eta \nabla_{\mathbf{x}} a(\mathbf{x})$ | 28 |
| visualisation de features | feature visualization | images obtenues par maximisation d'activation, régularisées (décalages, flou, octaves) pour être lisibles | 28 |
| octave | octave | une des échelles successives d'une image (réduite puis agrandie) sur lesquelles on optimise, des grandes structures aux détails | 28 |
| deep dream | deep dream, inceptionism | montée de gradient sur une photo qui fait monter une somme pondérée des activations de plusieurs couches : le réseau amplifie ce qu'il croit voir | 28 |
| transfert de style neuronal | neural style transfer | optimiser une image pour qu'elle ait le contenu d'une photo et le style d'un tableau (L. Gatys et coll., 2015) | 28 |
| image de contenu, référence de style, image générée | content image, style reference, generated image | les trois images du transfert de style ; le livre appelle la première « image de base » (*base image*) ; seule la troisième est optimisée | 28 |
| matrice de Gram | Gram matrix | $G = \frac{1}{CHW} F F^\top$ : produits scalaires des cartes d'activation mises à plat ; mesure quels filtres s'activent ensemble, en oubliant la position | 28 |
| loss de contenu | content loss | somme des carrés des écarts entre les activations de l'image générée et celles de la photo, à une couche | 28 |
| loss de style | style loss | somme pondérée, sur plusieurs couches, des carrés des écarts entre matrices de Gram | 28 |
| loss perceptuelle | perceptual loss | loss calculée sur les features d'un réseau pré-entraîné plutôt que sur les pixels (transfert de style, super-résolution, LPIPS) | 28 |
| norme de Frobenius | Frobenius norm | $\lVert M \rVert_F = \sqrt{\sum_{i,j} M_{ij}^2}$, la norme euclidienne de tous les coefficients d'une matrice | 28 |
| variation totale | total variation | somme des (carrés des) écarts entre pixels voisins ; la pénaliser lisse une image | 28 |
| MMD | maximum mean discrepancy | distance entre deux distributions mesurée par l'écart de leurs moyennes dans un espace de features (avec un noyau) | 28 |
| AdaIN | adaptive instance normalization | aligner la moyenne et l'écart-type de chaque canal des features du contenu sur ceux du style, puis refaire l'image par un décodeur appris : un transfert de style de n'importe quel style en une passe (X. Huang et S. Belongie, 2017) | 28 |
| domaine public | public domain | statut d'une œuvre dont les droits patrimoniaux ont expiré (dans l'UE, le 1ᵉʳ janvier qui suit les 70 ans de la mort de l'auteur) | 28 |
| fouille de textes et de données | text and data mining (TDM) | analyse automatisée de contenus ; exception au droit d'auteur dans l'UE (directive 2019/790, art. 4), sauf opposition du titulaire (*opt-out*) | 28 |
| quasi-doublon | near-duplicate | deux exemples presque identiques (même photo recadrée ou recompressée, même objet photographié deux fois) ; s'ils tombent des deux côtés d'un découpage, le test est trop facile | 29 |
| décalage de distribution | distribution shift, dataset shift | les données d'usage ne suivent pas la distribution d'entraînement : décalage des entrées (*covariate shift*), des classes (*label shift*) ou de la relation entre les deux (*concept shift*) ; la dérive des données (ch. 8) en est le cas où le décalage arrive avec le temps | 29 |
| datasheet (d'un dataset) | datasheet for datasets | questionnaire de T. Gebru et coll. (2018) qui documente un dataset en sept sections : motivation, composition, collecte, prétraitement, usages, distribution, maintenance | 29 |
| dataset card | dataset card | la data card d'un dataset du Hugging Face Hub : un README avec ses métadonnées (licence, langues, tâches, tailles) | 29 |
| révision (d'un dataset) | revision | un commit (ou une branche, un tag) du dépôt d'un dataset du Hub ; `load_dataset(..., revision=...)` fige la version chargée | 29 |
| somme de contrôle | checksum, hash | empreinte d'un fichier (SHA-256 : 64 caractères hexadécimaux) ; un octet changé la change complètement : elle vérifie qu'un téléchargement est intact et que la source n'a pas changé | 29 |
| licence Creative Commons | Creative Commons license | famille de licences de contenus : CC0 (aucune condition), CC BY (citer l'auteur), NC (pas d'usage commercial), SA (partager à l'identique), ND (pas de modification) | 29 |
| Croissant | Croissant | format de métadonnées de datasets lisible par machine (MLCommons, 2024), fondé sur schema.org | 29 |
| dataset retiré | retracted dataset | dataset que ses auteurs ne distribuent plus (consentement absent, contenus injurieux ou illégaux) ; une copie sur un miroir ne lève pas le problème | 29 |
| backbone | tronc | les couches d'un réseau pré-entraîné qui transforment une image en embedding $\phi(\mathbf{x})$, de `conv1` au pooling moyen global pour un ResNet ; on le réutilise et l'on remplace la tête | B1 |
| extraction de features | feature extraction | réutiliser un backbone gelé : ses embeddings, calculés une fois, nourrissent un classifieur simple (linear probe, k plus proches voisins) | B1 |
| embedding figé | frozen embedding | embedding d'un backbone qui ne change plus pendant l'entraînement : on le calcule une seule fois et on le sauvegarde (`.npz`) | B1 |
| linear probe | sonde linéaire | régression logistique entraînée sur des embeddings figés, $\operatorname{softmax}(\mathbf{W}\phi(\mathbf{x}) + \mathbf{b})$ ; sert de baseline et à sonder ce que contient une couche (G. Alain et Y. Bengio, 2016) | B1 |
| fine-tuning partiel, complet | partial, full fine-tuning | continuer d'entraîner seulement les derniers blocs et la tête, ou tout le réseau, en partant des poids pré-entraînés | B1 |
| learning rates discriminatifs | discriminative learning rates, discriminative fine-tuning | un learning rate par groupe de paramètres, qui décroît de la tête vers l'entrée : $\eta_\ell = \eta_{\text{tête}} \cdot \gamma^{L-\ell}$ (ULMFiT, J. Howard et S. Ruder, 2018) | B1 |
| groupe de paramètres | parameter group, param group | ensemble de paramètres qu'un optimiseur PyTorch traite avec ses propres réglages (learning rate, weight decay) : `AdamW([{"params": ..., "lr": ...}, ...])` | B1 |
| dégel progressif | gradual unfreezing | fine-tuning qui dégèle un groupe de plus à chaque epoch, de la tête vers l'entrée (ULMFiT) | B1 |
| LP-FT | linear probing then fine-tuning | entraîner d'abord un linear probe, puis fine-tuner tout le réseau : la tête est raisonnable avant que le backbone bouge (A. Kumar et coll., 2022) | B1 |
| L2-SP | L2 starting point | pénalité $\frac{\lambda}{2}\lVert\theta - \theta_0\rVert^2$ qui tire les poids vers leurs valeurs pré-entraînées, et non vers 0 (X. Li, Y. Grandvalet et F. Davoine, 2018) | B1 |
| EWC | elastic weight consolidation | variante de L2-SP qui pondère le rappel de chaque poids par son importance pour l'ancienne tâche (J. Kirkpatrick et coll., 2017) | B1 |
| distance de domaine | domain gap | écart entre le genre de données du pré-entraînement et celui de la tâche cible (photos, radiographies, spectrogrammes…) ; la version « features » du décalage de distribution | B1 |
| transfert négatif | negative transfer | partir d'un modèle pré-entraîné donne un résultat pire que partir de zéro, à budget égal ; se voit contre des baselines | B1 |
| oubli catastrophique | catastrophic forgetting | après un fine-tuning, le modèle ne sait plus faire son ancienne tâche (M. McCloskey et N. Cohen, 1989) ; se mesure par l'accord des prédictions avec l'ancienne tête | B1 |
| few-shot | à quelques exemples | classer avec quelques exemples étiquetés par classe (1, 5, 16), par exemple par prototypes de classe ; pour un LLM, quelques exemples placés dans le prompt (B4) | B1 |
| prototype de classe | class prototype | moyenne des embeddings des exemples d'une classe, $\mathbf m_c = \frac{1}{\vert S_c\vert}\sum_{\mathbf{x} \in S_c} \phi(\mathbf{x})$ ; une image va au prototype le plus proche au sens du cosinus (J. Snell et coll., 2017) | B1 |
| support (few-shot) | support set | l'ensemble $S_c$ des exemples étiquetés d'une classe dans un problème few-shot (à ne pas confondre avec le support d'une classe du ch. 3) | B1 |
| zéro-shot | zero-shot | classer sans aucun exemple de la tâche cible : CLIP compare l'image à une phrase par classe ; pour un LLM, la tâche donnée dans le prompt, sans exemple (B4) | B1 |
| gabarit (de prompt) | prompt template | phrase à trou qui fabrique une phrase par classe pour le zéro-shot : « a photo of a {classe} » | B1 |
| ensemble de prompts | prompt ensembling | moyenne, pour chaque classe, des embeddings normalisés de plusieurs gabarits, puis renormalisation | B1 |
| apprentissage contrastif | contrastive learning | apprendre des embeddings en rapprochant les paires qui vont ensemble (une image et sa légende) et en éloignant les autres paires du mini-batch (CLIP) | B1 |
| échelle des logits (CLIP) | logit scale | $s =$ `model.logit_scale.exp()`, apprise, qui multiplie les cosinus avant la softmax ; `logit_scale_init_value` de `config.json` n'est que sa valeur de départ | B1 |
| latence | latency | temps de réponse d'un modèle à une seule requête (batch de 1), mesuré sur la machine cible | B1 |
| débit | throughput | nombre d'images traitées par seconde en regroupant les requêtes en batches | B1 |
| modèle dérivé | derived model | modèle obtenu par fine-tuning d'un modèle de base : il hérite de ses poids, de sa licence et de ses biais, et sa fiche modèle le cite | B1 |
| accord top-1 | top-1 agreement | part des images pour lesquelles deux classifieurs prédisent la même classe la plus probable ; mesure l'oubli quand on remet l'ancienne tête sur un backbone fine-tuné | B1 |
| démarrage à froid | cold start | premier appel d'un modèle, plus lent (allocations, choix des algorithmes, caches vides) : on le laisse hors de la mesure par des passes de chauffe | B1 |
| identifiant (d'un token) | id | entier de $0$ à $V - 1$ qui numérote un token ; le modèle ne voit que ces identifiants | B2 |
| point de code | code point | entier de 0 à 0x10FFFF qui désigne un caractère Unicode, noté U+00E9 ; `len` d'un `str` compte les points de code | B2 |
| UTF-8 | UTF-8 | encodage qui écrit un point de code sur 1 à 4 octets (l'ASCII sur 1) ; chaque octet dit s'il commence un caractère ou le continue | B2 |
| caractère combinant | combining character | point de code qui s'ajoute au précédent (U+0301, l'accent aigu combinant) : « é » s'écrit U+00E9, ou « e » + U+0301 | B2 |
| NFC, NFD, NFKC | canonical composition, canonical decomposition, compatibility normalization | les formes de normalisation d'Unicode : tout composer, tout décomposer, ou remplacer aussi les variantes de présentation (« ﬁ » → « fi », avec perte d'information) ; `unicodedata.normalize` | B2 |
| pré-tokenizer | pre-tokenizer | découpe le texte en morceaux avant BPE (expression régulière de GPT-2, `Whitespace`) ; aucune fusion ne franchit deux morceaux | B2 |
| fusion (BPE), rang | merge, rank | remplacement d'une paire de tokens voisins par un nouveau token ; le rang est le numéro de la fusion dans la liste ordonnée, qui fixe l'ordre d'application à l'encodage | B2 |
| BPE au niveau octet | byte-level BPE | BPE dont l'alphabet est fait des 256 octets : aucun token inconnu n'est possible (GPT-2, Llama 3, Qwen3) | B2 |
| token spécial | special token | token réservé, jamais découpé : BOS et EOS (début et fin de séquence), PAD (padding), UNK (inconnu), CLS, SEP et MASK (BERT), balises de conversation | B2 |
| offsets | décalages | position (début, fin) de chaque token ou pré-token dans le texte d'origine | B2 |
| WordPiece | WordPiece | méthode de BERT : fusionne la paire au meilleur score $\frac{\operatorname{count}(a, b)}{\operatorname{count}(a)\operatorname{count}(b)}$, marque les suites de mot par `##`, encode de façon gloutonne (M. Schuster et K. Nakajima, 2012) | B2 |
| Unigram (tokenizer) | unigram language model | part d'un grand vocabulaire et l'élague selon la vraisemblance du corpus ; encode par le découpage le plus probable, algorithme de Viterbi (T. Kudo, 2018) | B2 |
| algorithme EM | expectation-maximization | alterne deux étapes jusqu'à la convergence : calculer les quantités cachées avec les paramètres du moment (pour Unigram, découper le corpus), puis réestimer les paramètres (recompter les probabilités des tokens) | B2 |
| algorithme de Viterbi | Viterbi algorithm | programmation dynamique qui trouve le chemin le plus probable (pour Unigram, le découpage d'un mot de plus grande probabilité) sans énumérer tous les chemins | B2 |
| SentencePiece | SentencePiece | bibliothèque qui entraîne BPE ou Unigram sur le texte brut, sans pré-tokenisation, l'espace devenant « ▁ » (T. Kudo et J. Richardson, 2018) | B2 |
| repli sur les octets | byte fallback | un caractère absent du vocabulaire s'écrit avec les tokens de ses octets (Mistral 7B) | B2 |
| fertilité | fertility | nombre moyen de tokens par mot d'un texte, pour un tokenizer donné | B2 |
| compression (d'un tokenizer) | bytes per token | nombre d'octets UTF-8 par token : plus elle est grande, plus le texte est court ; à ne pas confondre avec le taux de compression du ch. 6 | B2 |
| surcoût de tokenisation | tokenization premium | rapport du nombre de tokens d'un texte à celui de sa traduction anglaise, avec le même tokenizer (A. Petrov et coll., 2023) | B2 |
| masque d'attention | attention mask | tenseur de 1 (vrais tokens) et de 0 (padding) que rend le tokenizer avec `padding=True` ; sert au mean pooling et à l'attention | B2 |
| poids liés | weight tying | la couche de sortie d'un modèle de langue réutilise la table d'embedding, $\mathbf W_{\text{out}} = \mathbf{E}$ : $V \times d$ paramètres de moins (O. Press et L. Wolf, 2017) | B2 |
| accès contrôlé (dépôt) | gated, gated repository | dépôt du Hugging Face Hub dont les fichiers ne se téléchargent qu'après avoir accepté une licence (Llama, Gemma) | B2 |
| hypothèse distributionnelle | distributional hypothesis | des mots aux contextes semblables ont des sens semblables (Z. Harris, 1954 ; J. R. Firth, 1957) | B2 |
| matrice de co-occurrences | co-occurrence matrix | $\mathbf{C}[w, c]$, le nombre de fois où le contexte $c$ apparaît dans la fenêtre du mot $w$ ; une ligne par mot, une colonne par contexte | B2 |
| PMI, PPMI | pointwise mutual information, positive PMI | information mutuelle ponctuelle, $\log \frac{p(w, c)}{p(w) \cdot p(c)}$, et sa partie positive $\max(0, \operatorname{PMI})$, nulle quand le compte est nul | B2 |
| lissage des contextes | context distribution smoothing | remplacer $p(c)$ par $\sharp(c)^{\alpha} / \sum_{c'} \sharp(c')^{\alpha}$, $\alpha = 0{,}75$, ce qui baisse la PMI des contextes rares (O. Levy, Y. Goldberg et I. Dagan, 2015) | B2 |
| SVD tronquée | truncated SVD | garder les $d$ plus grandes valeurs singulières, sans centrer : la meilleure approximation de rang $d$, qui accepte une matrice creuse (`TruncatedSVD`) | B2 |
| word2vec | word2vec | modèles qui apprennent des vecteurs de mots par une tâche de prédiction : skip-gram et CBOW (T. Mikolov et coll., 2013) | B2 |
| skip-gram, CBOW | skip-gram, continuous bag of words | chaque mot prédit les mots de sa fenêtre ; ou la moyenne des contextes prédit le mot central | B2 |
| échantillonnage négatif | negative sampling | remplacer la softmax sur les $V$ mots par une régression logistique : le vrai contexte contre $K$ mots tirés au hasard, selon la fréquence à la puissance 3/4 | B2 |
| sous-échantillonnage des mots fréquents | subsampling of frequent words | jeter chaque occurrence d'un mot de fréquence $f$ avec la probabilité $1 - \sqrt{t/f}$, $t \approx 10^{-5}$ | B2 |
| GloVe | global vectors | vecteurs de mots ajustés, par moindres carrés pondérés, au logarithme des comptes de co-occurrences (J. Pennington, R. Socher et C. Manning, 2014) | B2 |
| 3CosAdd | 3CosAdd | résoudre « $a$ est à $b$ ce que $c$ est à ? » par $\arg\max_{x \notin \lbrace a, b, c\rbrace} \cos(\mathbf{x}, \mathbf{b} - \mathbf{a} + \mathbf{c})$ | B2 |
| embedding statique, contextuel | static, contextual embedding | un vecteur par mot, quel que soit le contexte (word2vec) ; ou un vecteur par occurrence, qui dépend de toute la phrase (sortie d'un Transformer) | B2 |
| mean pooling | moyenne des tokens | embedding d'un texte : la moyenne des vecteurs de ses vrais tokens, $\mathbf{s} = \sum_t m_t \mathbf h_t / \sum_t m_t$, avec le masque d'attention | B2 |
| embedding de phrase | sentence embedding | un vecteur par phrase ou passage, comparé par le cosinus (all-MiniLM-L6-v2, multilingual-e5) | B2 |
| siamois (réseau) | siamese network | le même réseau encode deux entrées, et la loss rapproche celles de même sens (Sentence-BERT, N. Reimers et I. Gurevych, 2019) | B2 |
| recherche sémantique | semantic search | retrouver des documents par le sens : indexer leurs embeddings normalisés, puis les classer par cosinus avec celui de la requête | B2 |
| cross-encoder | cross-encoder | modèle qui lit la requête et le document ensemble pour noter leur pertinence : plus précis, trop lent pour tout un corpus, il reclasse les premiers résultats | B2 |
| index (recherche sémantique) | index | les embeddings des documents, calculés une fois et rangés, que chaque requête compare par cosinus (une matrice, ou une base vectorielle) | B2 |
| fichier de référence figé | golden file | sortie attendue enregistrée une fois (les ids d'un texte de référence) qu'un test de non-régression compare à la sortie du jour | B2 |
| programmation dynamique | dynamic programming | résoudre un problème en combinant les solutions de ses sous-problèmes, chacune calculée une fois (la segmentation d'un texte en le moins de tokens, Viterbi) | B2 |
| segmentation la plus courte | shortest (optimal) tokenization | à vocabulaire fixé, le découpage d'un texte en le moins de tokens possible, trouvé par programmation dynamique ; les fusions par rang ne le donnent pas toujours | B2 |
| biais de fréquence (embeddings) | frequency bias | sur un petit corpus, les voisins d'un mot sont souvent des mots de fréquence voisine, en particulier des mots-outils, plutôt que des mots de même sens | B2 |
| encodeur-décodeur | encoder-decoder, seq2seq | deux réseaux : l'encodeur lit la séquence source, le décodeur génère une autre séquence ; d'abord deux RNN (2014), puis un Transformer (2017) | B3 |
| vecteur de contexte | context vector | le dernier état de l'encodeur d'un encodeur-décodeur récurrent, qui doit résumer toute la phrase source : le goulot que l'attention supprime | B3 |
| alignement (traduction) | alignment | quel mot source correspond à quel mot cible ; l'attention de Bahdanau l'apprend comme une distribution de poids (alignement souple), sans annotation. À ne pas confondre avec l'alignement d'un LLM sur des préférences humaines (ch. 1) | B3 |
| attention additive | additive attention | attention de Bahdanau, dont le score est un petit MLP : $e_{ij} = \mathbf{w}^\top \tanh(\mathbf{W}\mathbf s_{i-1} + \mathbf{U}\mathbf h_j)$ | B3 |
| requête, clé, valeur | query, key, value | les trois projections apprises d'un token : ce qu'il cherche ($\mathbf{q} = \mathbf{x}\mathbf W_Q$), ce qu'il montre ($\mathbf{k}$), ce qu'il transmet ($\mathbf{v}$) | B3 |
| attention par produit scalaire mis à l'échelle | scaled dot-product attention | $\operatorname{softmax}(\mathbf{Q}\mathbf{K}^\top / \sqrt{d_k} + \mathbf{M})\mathbf{V}$, la softmax sur les clés ; `F.scaled_dot_product_attention` | B3 |
| carte d'attention | attention map | la matrice des poids d'attention, une ligne par requête (de somme 1), une colonne par clé | B3 |
| auto-attention | self-attention | attention dont les requêtes, les clés et les valeurs viennent de la même séquence ($L = S$) | B3 |
| attention croisée | cross-attention | attention dont les requêtes viennent d'une séquence (la traduction) et les clés et les valeurs d'une autre (la sortie de l'encodeur) | B3 |
| masque causal | causal mask | interdit à chaque requête les clés qui la suivent ; aligné en bas à droite quand $L < S$ (KV cache) : la requête $i$ voit les clés $j \le i + S - L$ | B3 |
| masque de padding | padding mask | vrai sur les vrais tokens, faux sur le padding, de forme $(N, S)$, remis en $(N, 1, 1, S)$ pour les scores ; `True` = autorisé pour SDPA, masqué pour `nn.MultiheadAttention` | B3 |
| tête d'attention | attention head | une des $H$ attentions parallèles d'une attention multi-têtes, de taille $d_h = d/H$, avec sa carte d'attention ; à ne pas confondre avec la tête d'un modèle (ch. 23) | B3 |
| attention multi-têtes (MHA) | multi-head attention | $H$ attentions en parallèle sur des sous-espaces de taille $d/H$, concaténées puis mélangées par $\mathbf W_O$ : $4d^2 + 4d$ paramètres, quel que soit $H$ | B3 |
| projection de sortie | output projection | la matrice $\mathbf W_O$, de forme $(d, d)$, qui mélange les sorties concaténées des têtes | B3 |
| MQA, GQA | multi-query attention, grouped-query attention | une seule tête de clés et de valeurs pour toutes les têtes de requêtes (MQA), ou une par groupe (GQA) : un KV cache plus petit d'autant | B3 |
| équivariance par permutation | permutation equivariance | permuter les entrées permute les sorties de la même façon ; l'auto-attention sans position ni masque l'est : elle ne voit pas l'ordre | B3 |
| encodage de position | positional encoding | vecteur qui dépend de la position, ajouté à l'embedding d'un token ; l'encodage sinusoïdal de 2017 : $PE_{p, 2i} = \sin(p \cdot \omega_i)$, $PE_{p, 2i+1} = \cos(p \cdot \omega_i)$ | B3 |
| positions apprises | learned positional embeddings | une table `nn.Embedding(T_max, d)` de vecteurs de position, apprise avec le modèle (GPT-2, BERT, ViT) ; rien au-delà de $T_{\max}$ | B3 |
| encodage de position rotatif (RoPE) | rotary position embedding | tourner requêtes et clés, paire par paire, d'un angle proportionnel à la position : $\langle R_{m\theta} \mathbf{q}, R_{n\theta} \mathbf{k}\rangle = \langle \mathbf{q}, R_{(n-m)\theta}\mathbf{k}\rangle$ (J. Su et coll., 2021) | B3 |
| pré-LN, post-LN | pre-LN, post-LN | la layer norm à l'entrée de chaque sous-couche, $\mathbf{x} + F(\operatorname{LN}(\mathbf{x}))$ (GPT-2), ou après l'addition résiduelle, $\operatorname{LN}(\mathbf{x} + F(\mathbf{x}))$ (2017) | B3 |
| bloc Transformer | Transformer block | une attention multi-têtes puis un MLP, chacun avec sa connexion résiduelle et sa layer norm : environ $12d^2$ paramètres | B3 |
| modèle de langue causal (auto-régressif) | causal language model | décodeur à masque causal entraîné à prédire le token suivant à chaque position, et qui génère un token à la fois (GPT) | B3 |
| modèle de langue masqué (MLM) | masked language model | encodeur entraîné à retrouver des tokens masqués (15 % des tokens) avec le contexte des deux côtés (BERT) | B3 |
| corruption de segments | span corruption | pré-entraînement de T5 : des segments du texte d'entrée sont remplacés par des marqueurs, que le décodeur doit réécrire | B3 |
| teacher forcing | forçage par l'enseignant | entraîner un décodeur sur la séquence vraie, avec les cibles décalées d'un token ($y_t = x_{t+1}$) : $T$ prédictions en parallèle | B3 |
| biais d'exposition | exposure bias | à la génération, le modèle lit ses propres prédictions, qu'il n'a pas vues à l'entraînement : une erreur peut l'emmener loin | B3 |
| KV cache | key-value cache | les clés et les valeurs des tokens déjà vus, gardées pour chaque couche ; chaque nouveau token passe seul dans le modèle ; mémoire $2 \times L \times T \times n_{kv} d_h \times$ octets | B3 |
| prefill | prefill | la phase d'inférence qui traite tout le prompt d'un coup et remplit le KV cache, avant le décodage token par token | B3 |
| noyau (d'une opération) | kernel | l'implémentation qu'une bibliothèque choisit pour calculer une opération sur un matériel donné : pour `F.scaled_dot_product_attention` sur CPU, `MATH` (la matrice des poids en entier) ou `FLASH_ATTENTION` (par blocs) | B3 |
| softmax en ligne | online softmax | softmax calculée par blocs, en gardant le maximum, la somme des exponentielles et la somme pondérée, remis à l'échelle à chaque nouveau maximum ; exacte | B3 |
| FlashAttention | FlashAttention | attention exacte calculée par blocs dans la mémoire rapide du GPU, sans écrire la matrice $T \times T$ : mémoire linéaire, mêmes FLOPs (T. Dao et coll., 2022) | B3 |
| fenêtre glissante (attention) | sliding window attention | chaque token ne voit que ses $w$ prédécesseurs : un coût en $O(Tw)$ (Mistral 7B, gpt-oss) | B3 |
| mélange d'experts (MoE) | mixture of experts | plusieurs MLP « experts » par bloc, dont quelques-uns seulement servent à chaque token : beaucoup de paramètres, peu de calcul par token | B3 |
| QK-Norm | query-key normalization | normaliser les requêtes et les clés avant le produit scalaire (Qwen3), pour garder l'échelle des scores | B3 |
| lois d'échelle | scaling laws | la loss de test baisse comme une loi de puissance des paramètres, des tokens et du calcul ; Chinchilla : environ 20 tokens par paramètre pour un budget donné | B3 |
| PagedAttention (attention paginée) | PagedAttention | ranger le KV cache par pages de taille fixe, comme la mémoire virtuelle (vLLM) : moins de fragmentation, plus de requêtes servies | B3 |
| décodage spéculatif | speculative decoding | un petit modèle propose plusieurs tokens, que le grand vérifie en une passe, sans changer la distribution des tokens générés | B3 |
| YaRN | yet another RoPE extension | méthode qui étire les fréquences de RoPE pour allonger le contexte d'un modèle déjà entraîné (B. Peng et coll., 2023) | B3 |
| ALiBi | attention with linear biases | ajoute aux scores un biais proportionnel à la distance, sans encodage de position (O. Press et coll., 2021) | B3 |
| patch (ViT) | patch | carré de $P \times P$ pixels d'une image, aplati et projeté en un token (une convolution de noyau $P$ et de stride $P$) | B3 |
| token `[CLS]` | classification token | token appris placé en tête de séquence, dont la sortie sert à classer (BERT, ViT) | B3 |
| mémorisation (modèle de langue) | memorization | le modèle reproduit mot pour mot des passages de ses données d'entraînement ; elle croît avec la taille du modèle, les répétitions et la longueur du prompt (Carlini et coll.) | B3 |
| canari | canary | chaîne secrète aléatoire insérée dans les données d'entraînement pour mesurer si le modèle la recrache (Carlini et coll., 2019) | B3 |
| confidentialité différentielle (DP-SGD) | differential privacy | entraînement aux gradients rognés et bruités exemple par exemple, qui borne l'influence de chaque exemple sur le modèle | B3 |
| modèle de base | base model | LLM après le seul pré-entraînement : il continue n'importe quel texte, sans suivre de consigne | B4 |
| modèle instruct | instruct model | modèle de base qui a reçu un fine-tuning supervisé sur des consignes (SFT), souvent aussi un alignement : il suit des consignes | B4 |
| modèle de chat | chat model | modèle instruct entraîné sur des conversations à rôles (système, utilisateur, assistant), marqués par des tokens spéciaux | B4 |
| SFT | supervised fine-tuning, fine-tuning supervisé | fine-tuning sur des paires consigne-réponse mises en forme par le chat template ; la loss ne porte que sur les tokens de la réponse | B4 |
| chat template | modèle de conversation | gabarit Jinja rangé avec le tokenizer, qui transforme une liste de messages à rôles en texte avec les tokens spéciaux du modèle (`apply_chat_template`) | B4 |
| ChatML | — | format de conversation `<\|im_start\|>rôle … <\|im_end\|>` (Qwen, SmolLM2) ; Llama 3 a le sien | B4 |
| `add_generation_prompt` | — | option d'`apply_chat_template` qui ajoute à la fin le début du tour de l'assistant : le modèle sait que c'est à lui d'écrire | B4 |
| open weights | poids ouverts | poids téléchargeables sous une licence de l'éditeur, sans les données ni le code d'entraînement : pas forcément « open source » | B4 |
| quantification | quantization | ranger chaque poids comme un entier de 8 ou 4 bits, avec une échelle commune à un groupe de poids ; erreur d'au plus la moitié de l'échelle | B4 |
| chaîne d'arrêt | stop string | texte dont l'apparition arrête la génération (`stop_strings`, avec `tokenizer=`) ; il reste dans la sortie | B4 |
| streaming | diffusion au fil de l'eau | afficher les tokens au fur et à mesure de la génération (`TextStreamer`, `TextIteratorStreamer`) | B4 |
| apprentissage en contexte | in-context learning | apprendre une tâche par des exemples placés dans le prompt, sans changer les poids (GPT-3, 2020) | B4 |
| sortie structurée | structured output | réponse dans un format lisible par programme (JSON), à valider avant de s'en servir | B4 |
| génération contrainte | constrained decoding | masquer à chaque pas les tokens qui casseraient une grammaire ou un schéma : la sortie est toujours valide | B4 |
| chain-of-thought | chaîne de pensée, raisonnement pas à pas | faire écrire au modèle ses étapes avant la réponse (Wei et coll., 2022) ; utile surtout aux grands modèles, et pas une preuve | B4 |
| modèle de raisonnement | reasoning model | modèle entraîné à écrire une longue réflexion avant de répondre (le mode `<think>` de Qwen3) | B4 |
| auto-cohérence | self-consistency | tirer plusieurs réponses et garder la plus fréquente (vote majoritaire) | B4 |
| exact match | correspondance exacte | 1 si la réponse normalisée (minuscules, sans ponctuation ni articles) égale la référence, 0 sinon | B4 |
| juge LLM | LLM-as-a-judge | LLM qui note les réponses d'un autre ; biais de position, de longueur et d'auto-complaisance, à valider sur des notes humaines | B4 |
| chunk | morceau | unité de texte indexée par une recherche et montrée au modèle (fenêtre de mots, avec recouvrement) | B4 |
| recouvrement | overlap | unités partagées par deux chunks consécutifs : ils commencent tous les $c - o$ unités | B4 |
| BM25 | Okapi BM25 | score lexical : idf × fréquence saturée ($k_1$) et normalisée par la longueur ($b$), sommé sur les termes de la requête | B4 |
| racinisation | stemming | ramener les formes d'un mot à une racine commune avant l'indexation (« violons » → « violon ») | B4 |
| recherche dense | dense retrieval | recherche par cosinus entre les embeddings de la requête et des documents | B4 |
| bi-encodeur | bi-encoder | modèle qui encode séparément requête et documents : l'index se calcule d'avance (au contraire du cross-encoder) | B4 |
| recherche hybride | hybrid search | combiner une recherche lexicale (BM25) et une recherche dense, souvent par fusion des classements | B4 |
| reciprocal rank fusion (RRF) | fusion par rangs réciproques | fusionner des classements par $\sum_r 1/(k + \operatorname{rang}_ r(d))$, $k = 60$, rangs à partir de 1 | B4 |
| HNSW | hierarchical navigable small world | index de recherche approchée des plus proches voisins par un graphe à plusieurs étages (Malkov et Yashunin) | B4 |
| base de données vectorielle | vector database | logiciel qui range des embeddings dans un index (souvent approché), les met à jour et filtre par métadonnées (FAISS, pgvector, Qdrant) | B4 |
| recall@k | rappel aux k premiers | part des documents pertinents trouvés dans les $k$ premiers résultats, en moyenne sur les questions | B4 |
| MRR | mean reciprocal rank, rang réciproque moyen | moyenne de $1/\text{rang}$ du premier document pertinent (0 si aucun) | B4 |
| mémoire paramétrique, non paramétrique | parametric, non-parametric memory | ce que savent les poids d'un modèle / un index de documents lisible, citable et modifiable (le RAG de Lewis et coll.) | B4 |
| PEFT | parameter-efficient fine-tuning | fine-tuning qui n'entraîne qu'une petite partie des paramètres, ou de petits modules ajoutés ; aussi le nom de la bibliothèque `peft` | B4 |
| adaptateur (PEFT) | adapter | petit module entraînable ajouté à un modèle gelé (LoRA en est un) ; à ne pas confondre avec l'adaptateur d'interface du ch. 15 | B4 |
| rang (LoRA) | rank | dimension $r$ des matrices $\mathbf{A}$ et $\mathbf{B}$ ; $\Delta\mathbf{W} = \frac{\alpha}{r}\mathbf{B}\mathbf{A}$ est de rang au plus $r$ | B4 |
| rsLoRA | rank-stabilized LoRA | LoRA avec le facteur $\alpha/\sqrt{r}$ au lieu de $\alpha/r$, pour les grands rangs (`use_rslora=True`) | B4 |
| DoRA | weight-decomposed low-rank adaptation | LoRA qui sépare une norme apprise par colonne et une direction apprise par LoRA (`use_dora=True`) | B4 |
| fusion d'adaptateur | merging | ajouter $\frac{\alpha}{r}\mathbf{B}\mathbf{A}$ à $\mathbf{W}$ (`merge_and_unload`) : plus aucun surcoût à l'inférence | B4 |
| QLoRA | quantized LoRA | LoRA sur un modèle de base gelé et quantifié en 4 bits (NF4) (Dettmers et coll., 2023) | B4 |
| injection de prompt | prompt injection | instructions glissées dans les données d'un LLM ; **indirecte** quand elles viennent d'un document récupéré (page web, e-mail, passage) | B4 |
| agentivité excessive | excessive agency | un LLM qui a trop d'outils, de droits ou d'autonomie (OWASP LLM03:2026) | B4 |
| appel d'outils | tool calling, function calling | le modèle écrit une demande d'appel (`<tool_call>{"name": …, "arguments": …}</tool_call>`) que le programme valide, exécute et dont il lui rend le résultat (rôle `tool`) | B4 |
| agent (LLM) | LLM agent | LLM qui enchaîne plusieurs appels d'outils vers un but, en choisissant lui-même ses outils et ses étapes ; à ne pas confondre avec l'agent de l'apprentissage par renforcement (ch. 26) | B4 |
| modèle vision-langage (VLM) | vision-language model | LLM qui lit aussi des images, transformées en « tokens visuels » par un encodeur d'images (LLaVA, Qwen2.5-VL) | B4 |
| modèle d'IA à usage général | general-purpose AI model | catégorie de l'AI Act (art. 53) : obligations du fournisseur, « risque systémique » au-delà de $10^{25}$ FLOPs d'entraînement | B4 |
| écriture atomique | atomic write | écrire dans un fichier temporaire du même dossier, puis le renommer d'un coup (`os.replace`) : un lecteur voit l'ancien fichier ou le nouveau, jamais un fichier à moitié écrit (🛠️ B4.29) | B4 |
| délimiteurs (d'un prompt) | delimiters | balises qui encadrent les données dans un prompt (`<passage>…</passage>`), avec une consigne de ne jamais suivre ce qu'elles contiennent ; une parade à l'injection, qui ne suffit pas seule (🔬 B4.24) | B4 |
| abstention | abstention | réponse « je ne sais pas » d'un système qui n'a pas l'information : juste sur une question sans réponse dans les documents, un échec (moins grave qu'une invention) sinon (📈 B4.23) | B4 |
| processus direct | forward process | la chaîne fixée qui ajoute un peu de bruit gaussien à chaque pas, $\mathbf x_t = \sqrt{1 - \beta_t} \cdot \mathbf x_{t-1} + \sqrt{\beta_t} \cdot \boldsymbol\varepsilon_t$, jusqu'à un bruit presque pur ; rien n'y est appris | B5 |
| processus inverse | reverse process | la chaîne apprise qui remonte du bruit pur vers une donnée, un pas de débruitage à la fois | B5 |
| planning de bruit | noise schedule | la suite $\beta_1, \dots, \beta_T$ des variances de bruit ajoutées à chaque pas ; $\alpha_t = 1 - \beta_t$, $\bar\alpha_t = \prod_{s \le t}\alpha_s$ | B5 |
| planning linéaire, planning cosinus (de bruit) | linear, cosine noise schedule | $\beta_t$ linéaire de $10^{-4}$ à $0{,}02$ (Ho et coll.) ; $\bar\alpha$ en $\cos^2$ (Nichol et Dhariwal), qui détruit l'image plus régulièrement ; à ne pas confondre avec le planning en cosinus du learning rate (0B) | B5 |
| forme fermée (du processus direct) | closed form | $\mathbf x_t = \sqrt{\bar\alpha_t} \cdot \mathbf x_0 + \sqrt{1 - \bar\alpha_t} \cdot \boldsymbol{\varepsilon}$ : bruiter une donnée à n'importe quel pas en un seul calcul (`q_sample`) | B5 |
| diffusion à variance préservée | variance preserving diffusion | le facteur $\sqrt{1 - \beta_t}$ garde la variance de chaque valeur à 1 d'un pas à l'autre | B5 |
| rapport signal sur bruit (SNR) | signal-to-noise ratio | $\bar\alpha_t / (1 - \bar\alpha_t)$ : variance venue de l'image sur variance venue du bruit ; on compare les plannings sur $\ln \operatorname{SNR}$ | B5 |
| SNR final nul | zero terminal SNR | planning dont $\bar\alpha_T = 0$ exactement : le dernier pas est un bruit pur, comme le départ de l'échantillonnage (Lin et coll., 2024) | B5 |
| posterior (d'un pas) | forward process posterior | $q(\mathbf x_{t-1} \mid \mathbf x_t, \mathbf x_0) = \mathcal{N}(\tilde{\boldsymbol{\mu}}_ t, \tilde\beta_t\mathbf{I})$ : la loi exacte du pas en arrière quand on connaît l'image propre (`q_posterior_mean_variance`) | B5 |
| prédiction du bruit | ε-prediction, noise prediction | le réseau $\boldsymbol\varepsilon_\theta(\mathbf x_t, t)$ prédit le bruit contenu dans $\mathbf x_t$ ; on en déduit $\hat{\mathbf{x}}_ 0$ (`predict_x0_from_eps`) | B5 |
| loss simplifiée | simplified objective, $L_\text{simple}$ | $\mathbb{E}\lVert \boldsymbol{\varepsilon} - \boldsymbol\varepsilon_\theta(\mathbf x_t, t) \rVert^2$, $t$ tiré au hasard : l'ELBO dont on a retiré les poids de chaque pas | B5 |
| échantillonnage ancestral | ancestral sampling | tirer chaque état à partir du précédent, de $\mathbf x_T$ à $\mathbf x_0$, un bruit neuf à chaque pas sauf au dernier (l'algorithme 2 de DDPM) | B5 |
| échantillonneur | sampler | l'algorithme qui transforme un bruit en donnée avec un réseau entraîné (DDPM, DDIM, Euler…) ; un `scheduler` dans diffusers | B5 |
| DDPM | denoising diffusion probabilistic model | modèle de diffusion de Ho, Jain et Abbeel (2020) : prédiction du bruit, loss simplifiée, échantillonnage ancestral en $T$ pas (`ddpm_step`) | B5 |
| DDIM | denoising diffusion implicit model | échantillonneur de Song, Meng et Ermon (2020) : estimer $\hat{\mathbf{x}}_ 0$, puis le rebruiter à un pas antérieur quelconque ; déterministe avec $\eta = 0$, DDPM avec $\eta = 1$ pas à pas (`ddim_step`) | B5 |
| sous-séquence de pas | timestep spacing | les indices qu'un échantillonneur parcourt (50 parmi 1 000) ; espacements « leading », « trailing », « linspace » de diffusers | B5 |
| inversion DDIM | DDIM inversion | parcourir la trajectoire déterministe de DDIM de l'image vers le bruit, pour retrouver le « bruit » qui donne une image réelle | B5 |
| U-Net | U-Net | réseau en U (Ronneberger et coll., 2015) : un encodeur qui réduit, un décodeur qui remonte, et des connexions de saut entre les deux à chaque résolution | B5 |
| connexion de saut | skip connection | dans un U-Net, la carte de l'encodeur recopiée et **concaténée** sur l'axe des canaux à la carte du décodeur de même taille ; à ne pas confondre avec la connexion résiduelle (ch. 20), qui additionne | B5 |
| group norm | group normalization | normalise les canaux par groupes, pour chaque image séparément : ne dépend pas des autres images du batch (Wu et He, 2018 ; `nn.GroupNorm`) | B5 |
| encodage du pas de temps | timestep embedding | le pas $t$ passé par l'encodage sinusoïdal des positions (B3) puis un MLP ; chaque bloc en tire un biais par canal | B5 |
| distillation (de l'échantillonneur) | step distillation | réentraîner un modèle élève qui fait en peu de pas ce que le maître fait en beaucoup ; autre sens que la distillation de connaissances (ch. 6) | B5 |
| distillation progressive | progressive distillation | l'élève apprend à faire en un pas deux pas DDIM du maître, et l'on recommence (Salimans et Ho, 2022) | B5 |
| modèle de cohérence | consistency model | réseau qui envoie n'importe quel point d'une trajectoire directement à son arrivée : génération en un pas (Song et coll., 2023) | B5 |
| distillation adversariale | adversarial diffusion distillation | distillation avec un discriminateur, pour garder des images nettes en 1 à 4 pas (SDXL Turbo) | B5 |
| guidance par classifieur | classifier guidance | pousser chaque pas dans la direction qui rend la classe plus probable, d'après un classifieur entraîné sur des images bruitées (Dhariwal et Nichol, 2021) | B5 |
| guidance sans classifieur (CFG) | classifier-free guidance | $\tilde{\boldsymbol{\varepsilon}} = (1 + w) \cdot \boldsymbol\varepsilon_\theta(\mathbf x_t, c) - w \cdot \boldsymbol\varepsilon_\theta(\mathbf x_t, \varnothing)$, un seul réseau entraîné avec et sans la condition (Ho et Salimans, 2022) | B5 |
| échelle de guidance | guidance scale | $w$ : 0 = le modèle conditionné seul, plus grand = plus fidèle à la condition et moins varié ; diffusers écrit `guidance_scale` $= 1 + w$ | B5 |
| condition vide | null condition | le label ou le prompt « vide » $\varnothing$, qui remplace la condition pour une part $p_{\text{uncond}}$ des exemples d'entraînement | B5 |
| abandon du label (guidance sans classifieur) | label dropout, condition dropout | pendant l'entraînement, remplacer le label par la condition vide $\varnothing$ avec une probabilité $p_{\text{uncond}}$ (0,1 en général) : un seul réseau apprend les deux prédictions que combine la guidance | B5 |
| score (d'une densité) | score | $\nabla_{\mathbf{x}} \ln p(\mathbf{x})$, la direction où la densité croît le plus vite ; le bruit prédit en est l'opposé à un facteur près ; autre sens que le score d'un classifieur (ch. 3) | B5 |
| v-prédiction | v-prediction | faire prédire $\mathbf{v} = \sqrt{\bar\alpha_t} \cdot \boldsymbol{\varepsilon} - \sqrt{1 - \bar\alpha_t} \cdot \mathbf x_0$ (Salimans et Ho, 2022), plus stable en peu de pas ; autre chose que la vitesse du flow matching | B5 |
| min-SNR | min-SNR weighting | plafonner à $\gamma$ (souvent 5) le poids $\operatorname{SNR}(t)$ de chaque pas ; pour la prédiction du bruit, la loss du pas est multipliée par $\min(\operatorname{SNR}, \gamma)/\operatorname{SNR}$ : les pas peu bruités pèsent moins (Hang et coll., 2023) | B5 |
| mémorisation (générateur d'images) | memorization | le générateur rend, à quelques pixels près, une image de son dataset d'entraînement ; on la cherche par les plus proches voisins, avec un seuil relatif (Carlini et coll., 2023) | B5 |
| débruiteur parfait (d'un dataset fini) | optimal denoiser, ideal denoiser | le bruit que prédirait un réseau entraîné sans fin sur un dataset fini : $\mathbf x_0$ estimé par la moyenne des images d'entraînement pondérée par leur vraisemblance sous $\mathbf x_t$ ; échantillonné, il ne rend que des images du dataset | B5 |
| diffusion latente | latent diffusion | diffuser dans l'espace latent d'un autoencodeur entraîné à part (réduit d'un facteur $f$ par côté), puis décoder une fois (Rombach et coll., 2022 ; Stable Diffusion) | B5 |
| transformer de diffusion (DiT) | diffusion transformer | transformer qui remplace le U-Net : le latent est découpé en patchs, comme dans un ViT (Peebles et Xie, 2023) | B5 |
| MM-DiT | multimodal diffusion transformer | transformer de diffusion où les tokens d'image et de texte ont leurs propres poids et échangent par une attention commune (Stable Diffusion 3) | B5 |
| adaLN-Zero | adaptive layer norm, zero-initialized | le pas et la condition modulent les layer norms de chaque bloc, dont la branche part de zéro (DiT) | B5 |
| flow matching | flow matching | apprendre la vitesse d'un chemin entre bruit et donnée, par une MSE ; avec une ligne droite, $\mathbf x_s = (1 - s) \cdot \mathbf x_0 + s \cdot \boldsymbol{\varepsilon}$ et $\mathbf{v} = \boldsymbol{\varepsilon} - \mathbf x_0$ (Lipman et coll., 2022) | B5 |
| rectified flow | rectified flow | flow matching en ligne droite (Liu et coll., 2022), que l'on peut « redresser » en réentraînant sur les couples (bruit, image) du modèle ; Stable Diffusion 3, FLUX | B5 |
| champ de vitesses | velocity field | la vitesse $\mathbf v_\theta(\mathbf{x}, s)$ qu'un réseau prédit en chaque point et à chaque temps ; on génère en la suivant | B5 |
| méthode d'Euler | Euler method | suivre $\frac{dx}{ds} = v(x, s)$ par petits pas, $x \leftarrow x + h \cdot v$ : remplacer la courbe par sa tangente ; exacte en un pas sur une ligne droite parcourue à vitesse constante | B5 |
| CLIP score | CLIP score | similarité, dans l'espace de CLIP, entre une image générée et son prompt : mesure la fidélité au texte | B5 |
| filigrane | watermark | marque invisible inscrite dans les pixels d'une image générée, lisible par un détecteur ; résiste mieux aux copies que les métadonnées | B5 |
| métadonnées de provenance, C2PA | content credentials, C2PA | manifeste signé, joint au fichier, qui dit quel outil a produit ou modifié le contenu (standard C2PA) ; perdu à la capture d'écran | B5 |
| interprétable par construction | interpretable by design | modèle dont la structure est l'explication (régression à peu de features, arbre peu profond, modèle additif) : on le lit lui-même | B6 |
| explication globale, explication locale | global, local explanation | description du modèle entier (quelles features, comment) / d'une seule prédiction (pourquoi ce score) ; l'une ne se déduit pas de l'autre | B6 |
| méthode agnostique, méthode spécifique | model-agnostic, model-specific method | explication qui n'interroge le modèle que par ses prédictions (permutation, KernelSHAP) / qui lit l'intérieur d'une famille (TreeSHAP, Grad-CAM) | B6 |
| dépendance partielle (PDP) | partial dependence | $\operatorname{PD}_ j(v) = \frac{1}{n}\sum_i f(v, \mathbf x_{i,\bar j})$ : la prédiction moyenne quand on impose $v$ à la feature $j$ (Friedman, 2001) | B6 |
| courbe ICE | individual conditional expectation | la courbe $v \mapsto f(v, \mathbf x_{i,\bar j})$ d'un seul exemple ; la dépendance partielle en est la moyenne (Goldstein et coll., 2015) | B6 |
| courbe ALE | accumulated local effects | effet d'une feature calculé en ne comparant que des exemples voisins, plus sûr que la PDP quand les features sont corrélées (Apley et Zhu) | B6 |
| valeur de Shapley | Shapley value | part d'un joueur dans un jeu coopératif : son apport moyen sur tous les ordres d'arrivée ; pour une feature, $\phi_i = \sum_{S \not\ni i} \frac{\lvert S\rvert!(M - \lvert S\rvert - 1)!}{M!}[v(S \cup \lbrace i\rbrace) - v(S)]$ | B6 |
| jeu coopératif | cooperative game | des joueurs et une fonction de valeur qui dit ce que gagne chaque coalition | B6 |
| fonction de valeur | value function | $v(S)$, le gain d'une coalition ; pour une explication, la prédiction moyenne quand seules les features de $S$ viennent de l'exemple ; autre sens que la fonction de valeur de l'apprentissage par renforcement (ch. 26) | B6 |
| coalition | coalition | sous-ensemble de joueurs (de features) ; $M$ features ont $2^M$ coalitions | B6 |
| contribution marginale | marginal contribution | $v(S \cup \lbrace i\rbrace) - v(S)$ : ce qu'apporte le joueur $i$ en rejoignant la coalition $S$ | B6 |
| efficacité, symétrie, joueur nul, additivité | efficiency, symmetry, null player, additivity | les quatre propriétés qui caractérisent les valeurs de Shapley : tout le gain est réparti ; même apport, même part ; aucun apport, part nulle ; les parts d'une somme de jeux s'ajoutent | B6 |
| fond | background | lignes de référence (souvent un échantillon de l'entraînement) qui remplacent les features absentes d'une coalition ; changer de fond change les valeurs SHAP | B6 |
| valeur de base | base value | $v(\varnothing)$, la prédiction moyenne sur le fond ; $\sum_i \phi_i = f(\mathbf{x}) - v(\varnothing)$ | B6 |
| Shapley interventionnel, observationnel | interventional, observational (conditional) Shapley | on impose les valeurs de l'exemple sur $S$ et l'on prend les autres dans le fond, sans regarder la plausibilité (fidèle au modèle) / on tire les features absentes sachant celles de $S$ (fidèle aux données) | B6 |
| valeurs SHAP | SHapley Additive exPlanations | les valeurs de Shapley d'une espérance du modèle, définies par Lundberg et Lee (2017) comme la seule explication additive à vérifier précision locale, absence et cohérence | B6 |
| précision locale, absence, cohérence | local accuracy, missingness, consistency | les trois propriétés de Lundberg et Lee : la somme redonne la prédiction ; une feature absente reçoit 0 ; une feature dont l'apport augmente partout ne voit pas sa part baisser | B6 |
| KernelSHAP | Kernel SHAP | estime les valeurs SHAP de n'importe quel modèle par une régression linéaire pondérée sur des coalitions tirées ; aléatoire | B6 |
| noyau de Shapley | Shapley kernel | $\pi(S) = \frac{M - 1}{\binom{M}{\lvert S\rvert}\lvert S\rvert(M - \lvert S\rvert)}$, les poids qui font retomber la régression de KernelSHAP sur les valeurs de Shapley | B6 |
| TreeSHAP | Tree SHAP | calcul exact et rapide des valeurs SHAP d'un arbre, d'une forêt ou d'un gradient boosting, en parcourant les arbres ; interventionnel avec un fond | B6 |
| masqueur (shap) | masker | objet de shap qui remplace les features absentes ; `maskers.Independent(bg, max_samples=…)` les prend dans un fond (100 lignes par défaut) | B6 |
| waterfall | graphique en cascade | graphique d'une prédiction : de la valeur de base à $f(\mathbf{x})$, une barre par feature (`shap.plots.waterfall`) | B6 |
| beeswarm | essaim d'abeilles | graphique de beaucoup de prédictions : un point par exemple et par feature, à sa valeur SHAP, coloré par la valeur de la feature (`shap.plots.beeswarm`) | B6 |
| graphique de dépendance (SHAP) | dependence plot | valeur SHAP d'une feature contre sa valeur, colorée par la feature qui interagit le plus (`shap.plots.scatter`) | B6 |
| substitut local, LIME | local surrogate, local interpretable model-agnostic explanations | expliquer une prédiction par un modèle simple ajusté sur des points tirés autour de l'exemple (Ribeiro et coll., 2016) | B6 |
| carte de saillance | saliency map | $\lvert \partial f / \partial x_i \rvert$ pixel par pixel : où une petite retouche changerait le plus le score (Simonyan et coll., 2014) | B6 |
| gradient × entrée | gradient × input | $x_i \cdot \partial f / \partial x_i$ ; exact pour un modèle linéaire, trompeur quand le modèle sature | B6 |
| gradients intégrés | integrated gradients | $\operatorname{IG}_ i = (x_i - x'_ i)\int_0^1 \partial_i f(\mathbf{x}' + \alpha(\mathbf{x} - \mathbf{x}'))\thinspace d\alpha$, le gradient accumulé le long d'un chemin depuis une ligne de référence (Sundararajan et coll., 2017) | B6 |
| ligne de référence (d'une attribution) | baseline | l'entrée « neutre » $\mathbf{x}'$ dont partent les gradients intégrés (image noire, floutée…) ; à ne pas confondre avec la baseline, le modèle de référence (0A, ch. 13) | B6 |
| complétude | completeness | $\sum_i \operatorname{IG}_ i = f(\mathbf{x}) - f(\mathbf{x}')$ : les attributions expliquent tout l'écart à la référence | B6 |
| sensibilité, invariance à l'implémentation | sensitivity, implementation invariance | les deux axiomes des gradients intégrés : une feature qui seule change la prédiction reçoit une attribution non nulle ; deux réseaux qui calculent la même fonction reçoivent les mêmes attributions | B6 |
| SmoothGrad | SmoothGrad | moyenne des gradients de copies légèrement bruitées d'une image, pour des cartes moins bruitées (Smilkov et coll., 2017) | B6 |
| Guided Grad-CAM | Guided Grad-CAM | carte Grad-CAM agrandie multipliée par une carte de guided backpropagation, plus fine ; échoue au test de randomisation (Adebayo et coll.) | B6 |
| test de santé | sanity check | vérifier qu'une explication change quand le modèle change : randomisation des paramètres (en cascade ou indépendante) ou des labels (Adebayo et coll., 2018) | B6 |
| randomisation en cascade, indépendante | cascading, independent randomization | randomiser les couches une à une depuis la sortie en gardant les précédentes randomisées / une seule couche à la fois | B6 |
| interprétabilité mécaniste | mechanistic interpretability | chercher les « features » et les circuits internes d'un réseau, souvent d'un grand modèle de langue | B6 |
| autoencodeur parcimonieux | sparse autoencoder | autoencodeur entraîné sur les activations d'une couche, qui les décompose en directions peu nombreuses à la fois, souvent lisibles (Gemma Scope) | B6 |
| biais (équité) | bias (fairness) | écart systématique de traitement entre des groupes de personnes définis par un attribut sensible ; autre sens que le biais d'un neurone (0B) et le biais statistique (ch. 2, 9) | B6 |
| attribut sensible | sensitive attribute, protected attribute | caractéristique d'une personne protégée contre la discrimination (sexe, âge, origine, handicap…) | B6 |
| biais de labels, de mesure, de déploiement | label, measurement, deployment bias | la cible ne mesure pas ce qu'on croit / une feature ou la cible se mesure moins bien pour un groupe / le modèle sert une autre population ou décision que celles de son évaluation | B6 |
| boucle de rétroaction | feedback loop | les décisions du modèle fabriquent ses futures données et le confirment (police prédictive, prêts accordés seuls observés) | B6 |
| analyse intersectionnelle | intersectional analysis | audit sur les croisements d'attributs (femmes à peau foncée), où des écarts invisibles attribut par attribut apparaissent (Gender Shades) | B6 |
| parité démographique | demographic parity, statistical parity | même taux de sélection dans tous les groupes ; $\Delta_{\text{DP}} = \max_g - \min_g P(\hat y = 1 \mid g)$ | B6 |
| égalité des chances | equal opportunity | même TPR dans tous les groupes (Hardt et coll., 2016) | B6 |
| equalized odds | égalité des taux d'erreur | même TPR et même FPR dans tous les groupes ; $\Delta_{\text{EO}}$ = le plus grand des deux écarts | B6 |
| parité prédictive | predictive parity | même precision dans tous les groupes | B6 |
| calibration par groupe | calibration within groups | parmi les personnes d'un groupe notées $s$, une proportion $s$ est positive, dans chaque groupe | B6 |
| théorème d'impossibilité | impossibility theorem | quand les taux de base diffèrent, calibration (ou parité prédictive) et égalité des taux d'erreur ne tiennent ensemble que dans des cas extrêmes : un score parfait (Kleinberg et coll.), des décisions sans aucun faux positif (Chouldechova) | B6 |
| règle des quatre cinquièmes | four-fifths rule | aux États-Unis, un taux de sélection inférieur à 80 % de celui du groupe le mieux servi est un indice d'effet défavorable (29 CFR 1607.4 D) | B6 |
| comparaisons multiples | multiple comparisons | avec beaucoup d'écarts testés, certains sortent de leur intervalle par hasard : on choisit les comparaisons d'avance | B6 |
| repondération | reweighing | poids $w(g, y) = P(g)P(y)/P(g, y)$ qui rendent le groupe et le label indépendants dans l'entraînement (Kamiran et Calders) | B6 |
| seuils par groupe | group-specific thresholds | un seuil de décision par groupe, choisi après l'entraînement pour égaliser un taux (Hardt et coll. ; `ThresholdOptimizer`) | B6 |
| biais d'automatisation | automation bias | tendance à suivre une recommandation automatique, même fausse | B6 |
| supervision humaine | human oversight | contrôle d'un système d'IA par une personne compétente, qui a le temps et l'autorité de ne pas le suivre (AI Act, art. 14) | B6 |
| analyse d'impact sur les droits fondamentaux (FRIA) | fundamental rights impact assessment | analyse qu'un déployeur de certains systèmes à haut risque (dont le scoring de crédit) mène avant le déploiement (AI Act, art. 27) | B6 |
| déployeur | deployer | dans l'AI Act, celui qui utilise un système d'IA sous sa propre autorité (la banque), par opposition au fournisseur qui le développe | B6 |
| corrélation de rangs (de Spearman) | Spearman rank correlation | corrélation de Pearson des **rangs** de deux séries : 1 quand elles rangent les éléments (les pixels de deux cartes) dans le même ordre, quelle que soit l'échelle ; mesure du test de santé (🔬 B6.22) | B6 |
| bootstrap stratifié (par groupe) | stratified bootstrap | rééchantillonnage avec remise **dans chaque groupe**, qui garde les effectifs des groupes : l'intervalle d'un taux de groupe ou d'un écart entre groupes (📦 B6.24) | B6 |
| paquet | package | un projet Python installable par pip ou uv, décrit par son `pyproject.toml` (nom, version, dépendances, points d'entrée) ; il contient un ou plusieurs dossiers de modules importables (`src/cifarprod/`) | B7 |
| état caché (d'un notebook) | hidden state (of a notebook) | les variables que le noyau garde dans l'ordre où l'on a exécuté les cellules, celles d'une cellule supprimée comprises ; « Redémarrer et tout exécuter » le vide (à ne pas confondre avec l'état caché d'un RNN, ch. 22) | B7 |
| layout `src/` | src layout | ranger le code importable dans `src/<paquet>/` : depuis la racine, le paquet ne s'importe qu'une fois installé, et les tests passent par la version installée | B7 |
| installation éditable | editable install | `pip install -e .` : un lien vers le dossier du code plutôt qu'une copie ; une modification est visible au prochain import (PEP 660) | B7 |
| point d'entrée | entry point | une commande installée avec le paquet (`[project.scripts]`), qui appelle une fonction (`cifarprod = "cifarprod.cli:main"`) | B7 |
| code de sortie | exit code | l'entier qu'un programme rend au système : 0 pour un succès, autre chose pour un échec (2 pour une mauvaise utilisation, celui d'`argparse`) ; ce que lisent un script, une CI et `subprocess.run(...).returncode` | B7 |
| logging | journalisation | le module de Python qui donne à chaque message un niveau et une destination ; configuré une fois, dans le point d'entrée | B7 |
| niveau de log | log level | `DEBUG`, `INFO`, `WARNING`, `ERROR`, `CRITICAL` : un logger laisse passer les messages de son niveau et des niveaux plus graves | B7 |
| logger, handler | logger, handler (gestionnaire) | un logger par module (`logging.getLogger(__name__)`) dit d'où vient un message ; un handler dit où il va (console, fichier, service de collecte) | B7 |
| configuration typée | typed configuration | une `@dataclass` (ou un modèle pydantic) qui déclare chaque réglage avec son type et sa valeur par défaut, et le valide au chargement | B7 |
| surcharge (de configuration) | override | changer un réglage sans toucher au fichier, en ligne de commande (`--set lr=0.01`) | B7 |
| YAML | YAML | format texte de paires `clé: valeur` et de listes, avec commentaires ; PyYAML suit YAML 1.1 (`1e-3` lu comme une chaîne, `no` comme `False`) : lire par `yaml.safe_load` et valider | B7 |
| fichier de verrouillage | lock file | la version exacte de chaque paquet, dépendances indirectes comprises, souvent avec ses empreintes (`uv.lock`, `pylock.toml` de la PEP 751, un `requirements.txt` épinglé) : ce qui a marché | B7 |
| uv, pip-tools, ruff, pre-commit | uv, pip-tools, ruff, pre-commit | outils du projet Python : environnement, installation et verrou (uv) ; `requirements.txt` épinglé (`pip-compile`) ; style et formatage (ruff) ; vérifications avant chaque commit (pre-commit) | B7 |
| empreinte (des données) | data fingerprint | la somme de contrôle SHA-256 du type, de la forme et des octets des données d'un run (et de leurs labels) : un pixel changé la change toute | B7 |
| algorithmes déterministes | deterministic algorithms | `torch.use_deterministic_algorithms(True)` : PyTorch prend une implémentation déterministe là où elle existe, et lève une erreur sinon (`warn_only=True` : un avertissement) | B7 |
| loi de Student | Student's t distribution | la loi qui remplace la loi normale pour l'intervalle d'une moyenne quand l'écart-type est estimé sur $n$ valeurs : quantile $t_{0{,}975;\thinspace n-1}$ (2,776 pour $n = 5$), plus grand que 1,96 | B7 |
| identifiant de run | run ID | nom unique d'un run (date, heure et quelques caractères aléatoires : `20261104-161731-e06339`), qui relie ses métriques et ses artefacts | B7 |
| artefact | artifact | un fichier qu'écrit un run (checkpoint, modèle livré, figure), noté avec son chemin et son empreinte | B7 |
| JSONL | JSON Lines | un objet JSON par ligne, ajouté à la fin du fichier ; un champ nouveau ne gêne pas les anciennes lignes | B7 |
| MLflow | MLflow | outil de suivi d'expériences (runs, paramètres, métriques, artefacts, registre de modèles), absent de Colab et du workbook | B7 |
| fixture (pytest) | fixture | fonction marquée `@pytest.fixture` qui prépare un objet pour les tests qui la nomment en argument ; chaque test en reçoit un neuf | B7 |
| test de données | data test | test du schéma des données (type, forme, étendue des labels), de leur équilibre et du recouvrement entre entraînement et test | B7 |
| test d'overfitting d'un mini-batch | overfit-one-batch test | un réseau correct apprend par cœur quelques images ; sinon, la boucle d'entraînement a un bug | B7 |
| entraînement fumée | smoke test | un entraînement minuscule de bout en bout, qui doit aller au bout, écrire son artefact et rendre 0, sans juger l'accuracy | B7 |
| intégration continue (CI) | continuous integration | rejouer l'installation et les tests à chaque `push` ou *pull request*, sur une machine propre (GitHub Actions) | B7 |
| workflow, job, étape, action | workflow, job, step, action | dans GitHub Actions, le fichier YAML de `.github/workflows/`, ses travaux, leurs étapes (`run:` une commande, `uses:` une action publiée) | B7 |
| ML Test Score | ML Test Score | grille de 28 tests en quatre familles (données, modèle, infrastructure, surveillance) ; le score est la plus faible des quatre sommes (Breck et coll., 2017) | B7 |
| artefact de modèle | model artifact | le dossier versionné qui permet de prédire sans le notebook : poids, architecture, prétraitement, classes dans l'ordre, traçabilité, fiche modèle | B7 |
| inférence par batches, en ligne | batch inference, online inference | prédire d'un coup un grand ensemble à heure fixe (on optimise le débit) / répondre pendant que quelqu'un attend (on optimise la latence) | B7 |
| regroupement dynamique | dynamic batching | un serveur qui attend quelques millisecondes pour réunir en un batch des requêtes arrivées presque ensemble | B7 |
| API HTTP, route | HTTP API, endpoint | un programme qui répond à des requêtes HTTP ; chaque adresse (`/health`, `/predict`) est une route | B7 |
| code de statut | status code | le nombre d'une réponse HTTP : 200 succès, 422 entrée invalide, 500 erreur du serveur | B7 |
| FastAPI, uvicorn, pydantic | FastAPI, uvicorn, pydantic | le framework d'API, le serveur qui le fait tourner, et la bibliothèque qui valide les entrées ; `TestClient` teste l'API sans serveur | B7 |
| p50, p95, p99 | p50, p95, p99 | les 50ᵉ, 95ᵉ et 99ᵉ percentiles des latences : la requête typique, celle que 95 % ne dépassent pas, la queue | B7 |
| SLO | service level objective | objectif de service écrit en percentiles (« 95 % des requêtes en moins de 100 ms ») | B7 |
| loi de Little | Little's law | $L = \lambda W$ : requêtes en cours = débit d'arrivée × temps moyen dans le système, dans un système stable (J. Little, 1961) | B7 |
| exporter (un modèle), `torch.export` | export | enregistrer le graphe de calcul et les poids dans un fichier qui se recharge sans le code du modèle ; `torch.export.export` rend un `ExportedProgram`, enregistré en `.pt2` | B7 |
| garde | guard | condition sur les formes d'entrée sous laquelle un `ExportedProgram` reste valable ; une entrée qui ne la vérifie pas est refusée | B7 |
| TorchScript | TorchScript | l'ancien format d'export de PyTorch (`torch.jit.script`, `torch.jit.trace`), déprécié dans PyTorch 2.11 au profit de `torch.export` | B7 |
| quantification dynamique, statique | dynamic, static quantization | poids des couches listées en int8 et activations quantifiées à la volée, sans calibration / activations calibrées d'avance, convolutions comprises | B7 |
| torchao | torchao | la bibliothèque de quantification de PyTorch qui remplace `torch.ao.quantization` (`quantize_`) ; à installer à une version compatible avec son torch | B7 |
| conteneur, image | container, image | une image est la recette figée d'un environnement (système, Python, paquets, code) ; un conteneur est son exécution isolée | B7 |
| Dockerfile, couche | Dockerfile, layer | la recette d'une image ; chaque instruction crée une couche, gardée en cache et visible dans l'image (`docker history`) | B7 |
| variable d'environnement | environment variable | paire nom-valeur passée par le système au programme (`os.environ`) : ce qui change d'un déploiement à l'autre, et les secrets | B7 |
| secret | secret | une clé d'API ou un mot de passe : jamais dans le dépôt, la configuration ou l'image ; un secret publié se révoque | B7 |
| démo hébergée | hosted demo | une page web autour du modèle (Gradio), hébergée par un service (Hugging Face Spaces) ; une démo n'est pas une production | B7 |
| PSI (indice de stabilité de population) | population stability index | $\sum_k (p_k - q_k)\ln\frac{p_k}{q_k}$ sur des intervalles fixés sur la référence ; la KL symétrisée ; seuils usuels 0,1 et 0,25, des conventions | B7 |
| test de Kolmogorov-Smirnov | Kolmogorov-Smirnov test | compare deux échantillons par $D = \sup_x \lvert F_{\text{réf}}(x) - F_{\text{prod}}(x)\rvert$ et une p-valeur (`scipy.stats.ks_2samp`) | B7 |
| correction de Bonferroni | Bonferroni correction | avec $m$ tests, comparer chaque p-valeur à $0{,}05/m$ pour garder le risque global de fausse alerte sous 5 % | B7 |
| biais de prédiction | prediction bias | écart entre la distribution des classes prédites et celle des classes observées : un signal d'alerte sans attendre les labels (Sculley et coll., 2015) | B7 |
| retour arrière | rollback | remettre en service l'artefact précédent, gardé et prêt, en une minute | B7 |
| déploiement canari, en ombre | canary, shadow deployment | servir un nouveau modèle à une petite part du trafic d'abord / lui envoyer les requêtes et comparer ses réponses sans les servir | B7 |
| gestionnaire de contexte | context manager | un objet qu'on ouvre par `with` : son code de fin s'exécute toujours, même après une erreur dans le bloc (`with running(dossier) as url:` démarre un serveur et l'arrête) | B7 |
| forme exec, forme shell | exec form, shell form | `CMD ["python", "-m", ...]` (une liste JSON : le programme reçoit lui-même les signaux d'arrêt) ou `CMD python -m ...` (lancé par `/bin/sh`, qui ne les transmet pas) | B7 |
| connexion persistante | keep-alive | en HTTP/1.1, une même connexion TCP sert plusieurs requêtes (`requests.Session`, `protocol_version = "HTTP/1.1"` et `Content-Length` côté serveur) | B7 |
| dette technique (du ML) | technical debt | les coûts de maintenance qu'accumulent les raccourcis d'aujourd'hui ; dans un système de ML, souvent au niveau du système plutôt que du code (Sculley et coll., 2015) | B7 |
| code de colle | glue code | le code qui fait entrer les données dans un paquet générique et les en fait sortir ; dans un système mûr, il peut faire l'essentiel du code (« au moins 95 % », Sculley et coll., 2015) | B7 |
| CACE | Changing Anything Changes Everything | dans un système de ML, changer une entrée, une feature ou un réglage change tout le reste du modèle | B7 |
| minimisation, limitation de la conservation | data minimisation, storage limitation | principes du RGPD (art. 5, 1 c et e) : des données limitées à ce qui est nécessaire, gardées une durée écrite | B7 |
| pseudonymisation | pseudonymisation | remplacer un identifiant par un pseudonyme ; les données restent personnelles tant qu'on peut refaire le lien (RGPD, art. 4, point 5) | B7 |
| approximation de fonction | function approximation | remplacer une table par une fonction paramétrée qu'on ajuste (un réseau $Q_\theta$) : elle généralise d'un état aux états voisins | B8 |
| triade mortelle | deadly triad | approximation de fonction, amorçage et apprentissage off-policy réunis : les valeurs peuvent diverger (Sutton et Barto, §11.3) | B8 |
| semi-gradient | semi-gradient | mise à jour qui traite la cible amorcée comme une constante (`torch.no_grad()`, `.detach()`) : la version standard du Q-learning avec un réseau | B8 |
| mise à jour douce (de Polyak) | soft (Polyak) update | $\bar\theta \leftarrow \tau\theta + (1 - \tau)\bar\theta$ à chaque pas, au lieu d'une copie complète du réseau cible ; $\tau = 1$ redonne la copie | B8 |
| surestimation | overestimation bias | le max d'estimations bruitées est biaisé vers le haut, même quand chacune est juste en moyenne ; l'amorçage le propage | B8 |
| double estimateur, Double DQN | double estimator, Double DQN | choisir l'action avec un jeu d'estimations et lire sa valeur dans un autre ; dans Double DQN, le réseau en ligne choisit, le réseau cible note | B8 |
| politique paramétrée | parameterized policy | un réseau qui reçoit l'état et rend une loi de probabilité sur les actions, $\pi_\theta(a \mid s)$ (une softmax pour des actions discrètes) | B8 |
| astuce de la log-dérivée | log-derivative trick | $\nabla_\theta \mathbb E_{p_\theta}[f] = \mathbb E_{p_\theta}[f \cdot \nabla_\theta \log p_\theta]$ : un gradient d'espérance devient une espérance, estimée par tirage | B8 |
| fonction score | score function | $\nabla_\theta \log p_\theta(x)$ ; son espérance est nulle, d'où l'absence de biais d'une baseline | B8 |
| théorème du gradient de politique | policy gradient theorem | $\nabla J = \mathbb{E}[\sum_t \nabla \log \pi_\theta(a_t \mid s_t)(G_t - b(s_t))]$ : seul $\log \pi_\theta$ se dérive, pas l'environnement | B8 |
| REINFORCE | REINFORCE | le gradient de politique de Monte-Carlo de Williams (1992) : un épisode, ses retours, un pas de gradient ; sans biais, on-policy, de forte variance | B8 |
| baseline (d'un gradient de politique) | baseline | valeur $b(s)$ soustraite au retour : ne change pas l'espérance du gradient, en réduit la variance si elle est proche des retours (autre sens que la baseline à battre, ch. 13) | B8 |
| bonus d'entropie | entropy bonus | $-c \cdot H(\pi_\theta)$ ajouté à la loss (avec $c \approx 0{,}01$) pour que la politique ne devienne pas déterministe trop tôt | B8 |
| acteur-critique, acteur, critique | actor-critic, actor, critic | l'acteur est la politique, le critique une fonction de valeur $V_w(s)$ apprise en même temps, qui sert de baseline et estime l'avantage | B8 |
| fonction de valeur (RL) | value function | $V(s)$, le retour espéré depuis $s$ en suivant la politique ; à ne pas confondre avec la fonction de valeur d'une coalition (B6) | B8 |
| avantage | advantage | $A(s, a) = Q(s, a) - V(s)$ : de combien une action fait mieux que la moyenne de la politique dans cet état | B8 |
| GAE | generalized advantage estimation | $\hat A_t = \sum_l (\gamma\lambda)^l \delta_{t+l}$, calculé à rebours ; $\lambda$ règle le compromis biais-variance | B8 |
| rollout | rollout | les $T$ pas que la politique joue dans chacun des $N$ environnements, sans mise à jour entre-temps, avant une itération d'apprentissage | B8 |
| ratio de probabilités | probability ratio | $\rho_t = \pi_\theta(a_t \mid s_t) / \pi_{\text{old}}(a_t \mid s_t)$, calculé comme `exp(logp - logp_old)` | B8 |
| objectif de substitution | surrogate objective | $\mathbb E_t[\rho_t \hat A_t]$ : même gradient que le gradient de politique en $\rho = 1$, mais dangereux à maximiser loin de 1 | B8 |
| région de confiance, TRPO | trust region | maximiser l'objectif de substitution sous une contrainte de KL entre ancienne et nouvelle politique (TRPO, résolu au second ordre) | B8 |
| objectif clippé, PPO | clipped objective, proximal policy optimization | $\mathbb E_t[\min(\rho_t \hat A_t, \operatorname{clip}(\rho_t, 1 \pm \varepsilon)\hat A_t)]$ : le gradient s'annule quand le ratio a assez bougé dans la direction qui améliore l'objectif | B8 |
| KL approchée | approximate KL | estimation de la KL entre $\pi_{\text{old}}$ et $\pi_\theta$ sur le rollout, souvent par la moyenne de $(\rho - 1) - \ln\rho$ | B8 |
| fraction clippée | clip fraction | la part des transitions où $\lvert \rho - 1 \rvert > \varepsilon$ ; ce n'est pas la part des gradients nuls | B8 |
| environnements vectorisés | vectorized environments | $N$ copies d'un environnement pilotées par batch (`gym.make_vec`) ; chaque copie repart seule quand son épisode finit | B8 |
| autoreset (next-step, same-step) | autoreset | remise à zéro automatique d'une copie vectorisée ; en next-step (défaut de gymnasium 1.x), l'appel qui suit la fin ne fait que le reset, et cette transition s'écarte | B8 |
| variance expliquée (d'un critique) | explained variance | $1 - \operatorname{Var}(G - V)/\operatorname{Var}(G)$ : 1 critique parfait, 0 pas mieux qu'une constante ; ignore un décalage constant | B8 |
| efficacité en échantillons | sample efficiency | le nombre d'interactions avec l'environnement qu'il faut à un algorithme pour atteindre un niveau donné | B8 |
| moyenne interquartile (IQM) | interquartile mean | la moyenne des 50 % de runs du milieu : moins sensible qu'une moyenne aux runs aberrants, moins bruitée qu'une médiane (rliable) | B8 |
| bootstrap stratifié (de runs) | stratified bootstrap | en RL, rééchantillonner les runs à l'intérieur de chaque tâche pour un intervalle de confiance sur un score agrégé (rliable) | B8 |
| modèle de récompense | reward model | un réseau $r_\phi$ qui note une réponse, appris sur des préférences ; souvent le modèle SFT avec une sortie scalaire | B8 |
| modèle de Bradley-Terry | Bradley-Terry model | $P(y_w \succ y_l) = \sigma(r(y_w) - r(y_l))$ ; sa loss, $-\log\sigma(r_w - r_l)$, est une régression logistique sur la différence des scores | B8 |
| pénalité KL | KL penalty | $-\beta\ \mathrm{KL}(\pi \parallel \pi_{\text{ref}})$ dans l'objectif du RLHF : la laisse qui garde la politique près de la référence | B8 |
| DPO | direct preference optimization | loss supervisée sur des paires de préférences, Bradley-Terry appliqué aux récompenses implicites $\beta\log(\pi_\theta/\pi_{\text{ref}})$ : ni modèle de récompense, ni critique, ni échantillonnage | B8 |
| GRPO | group relative policy optimization | PPO sans critique : l'avantage d'une réponse est sa récompense normalisée dans un groupe de réponses à la même question | B8 |
| RL à récompenses vérifiables (RLVR) | RL with verifiable rewards | RL dont la récompense se calcule par une règle (réponse juste, tests passés), pour les modèles qui raisonnent | B8 |
| sur-optimisation du modèle de récompense | reward model overoptimization | la récompense apprise monte toujours, la vraie monte, plafonne puis redescend quand la politique s'éloigne de la référence (Gao et coll., 2022) | B8 |
| flagornerie | sycophancy | un modèle de langue qui répond ce que l'utilisateur semble vouloir entendre plutôt que ce qui est vrai | B8 |
| écart simulation-réalité, sim-to-real | reality gap, sim-to-real | l'écart entre le simulateur et le monde réel (frottements, délais, capteurs) ; le passage d'un agent entraîné en simulation au réel | B8 |
| randomisation de domaine | domain randomization | entraîner sur de nombreuses variantes tirées au hasard du simulateur, pour que le réel n'en soit qu'une de plus | B8 |
| RL hors ligne | offline RL | apprendre une politique à partir de données déjà collectées, sans nouvelle interaction | B8 |
| loi de Goodhart | Goodhart's law | « une mesure qui devient un objectif cesse d'être une bonne mesure » : un agent qui optimise une récompense substitut finit par la séparer de ce qu'elle mesurait | B8 |
| résidu de Bellman | Bellman residual | l'écart $Q_\theta(s, a) - (r + \gamma \max_{a'} Q_\theta(s', a'))$ minimisé en dérivant **aussi** à travers la cible : une autre méthode que le semi-gradient, qui apprend en général moins bien | B8 |
| biais de longueur (d'un modèle de récompense) | length bias | un modèle de récompense qui préfère surtout les réponses (ou les trajectoires) les plus longues, parce que la longueur explique la plupart des préférences de ses données ; un agent qui l'optimise allonge ses réponses sans les améliorer | B8 |
| revue de code | code review | relire une implémentation ligne à ligne (face à une référence, ou avant de la fusionner) et documenter chaque écart : ce qu'il change, dans quel cas, et la décision prise | B8 |
| budget de pas (d'environnement) | environment step budget | le nombre maximal d'interactions qu'un entraînement de RL peut consommer, toutes copies et évaluations comprises : la mesure de son efficacité en échantillons | B8 |
| t corrigé (de Nadeau et Bengio) | corrected resampled t-test | t apparié sur les folds d'une validation croisée dont la variance est multipliée par $\frac{1}{k} + \frac{n_{\text{test}}}{n_{\text{train}}}$ au lieu de $\frac1k$ : les jeux d'entraînement se recouvrent, les folds ne sont pas indépendants | B9 |
| puissance (d'un test) | statistical power | la probabilité qu'un test détecte un écart qui existe vraiment ; 80 % par convention ; diviser l'écart visé par deux demande quatre fois plus d'exemples | B9 |
| métrique de garde | guardrail metric | métrique fixée avant un A/B test (latence, plaintes, revenus) dont la dégradation au-delà d'un seuil interdit de déployer, même si la métrique principale gagne | B9 |
| arrêt prématuré (d'un A/B test) | peeking, optional stopping | regarder le test chaque jour et s'arrêter au premier p < 0,05 : le taux de faux gagnants dépasse largement 5 % | B9 |
| A/A test | A/A test | un A/B test dont les deux groupes reçoivent la même version : il doit conclure « pas de différence » dans 95 % des cas ; il vérifie le tirage au sort et la chaîne de mesure | B9 |
| p-hacking | p-hacking | essayer des analyses (métriques, sous-groupes, graines) jusqu'à trouver p < 0,05 et ne rapporter que celle-là | B9 |
| sur-ajustement au benchmark | benchmark overfitting | régler longtemps sur le même test public : les scores montent plus que la vraie performance (ImageNet v2 : −11 à −14 points) | B9 |
| clé primaire | primary key (PK) | colonne (ou groupe de colonnes) qui identifie chaque ligne d'une table : unique et stable | B10 |
| clé étrangère | foreign key (FK) | colonne qui contient la clé primaire d'une autre table (`orders.customer_id`) : le chemin d'une jointure | B10 |
| jointure à gauche, anti-jointure | left join, anti-join | toutes les lignes de gauche, complétées par `NULL` sans correspondant ; l'anti-jointure ne garde que celles sans correspondant (`LEFT JOIN … WHERE droite.cle IS NULL`) | B10 |
| CTE | common table expression | sous-requête nommée par `WITH nom AS (…)`, qui n'existe que le temps de la requête | B10 |
| fonction de fenêtre | window function | calcul sur un groupe de lignes (`OVER (PARTITION BY … ORDER BY …)`) qui garde toutes les lignes : `ROW_NUMBER`, `LAG`, cumul, moyenne glissante | B10 |
| logique à trois valeurs | three-valued logic | en SQL, une condition est vraie, fausse ou inconnue (toute comparaison avec `NULL`) ; `WHERE` ne garde que le vrai | B10 |
| requête paramétrée, injection SQL | parameterized query, SQL injection | une valeur passée à la base à part du texte (`?`, `:nom`) ; sinon un texte bien choisi s'exécute comme du SQL | B10 |
| feature à une date (point-in-time) | point-in-time feature | feature calculée avec les seules lignes datées avant la date de référence, sur $[t - w, t)$ | B10 |
| jointure qui regarde l'avenir | future-looking join, temporal leakage | jointure sans condition `< t` : elle compte des lignes postérieures à la date, que le label regarde | B10 |
| index (de base de données), SCAN, SEARCH | index, table scan, index seek | copie triée d'une ou plusieurs colonnes (un B-tree) qui transforme la lecture de toute la table (`SCAN`) en une descente de quelques pages (`SEARCH`) | B10 |
| cohorte, rétention | cohort, retention | les clients inscrits le même mois ; la part d'entre eux encore actifs $k$ mois plus tard | B10 |

## Termes des checkpoints et des mini-projets (parties I à VI)

| Retenu | Autre langue | Définition courte | Ch. |
|---|---|---|---|
| règle de trois | rule of three | 0 erreur sur $n$ essais indépendants : le taux d'erreur est inférieur à $3/n$ avec 95 % de confiance | MP1 |
| test A/B | A/B test | expérience contrôlée : on tire au sort deux groupes, chacun reçoit une version, et on compare leurs résultats | CP1 |
| encodage par la cible | target encoding | remplacer une catégorie par la moyenne de la cible dans cette catégorie ; à calculer sur l'entraînement de chaque fold seulement, sinon c'est une fuite (CP2.10) | CP2 |
| règle d'une erreur type | one-standard-error rule | parmi des modèles rangés du plus simple au plus complexe, garder le premier dont le score moyen ne dépasse pas le meilleur de plus d'une erreur type (en validation croisée, $\sigma/\sqrt{k}$ : une approximation optimiste) | MP2 |
| successive halving | réduction de moitié successive | réglage d'hyperparamètres par élimination : évaluer beaucoup de candidats avec un petit budget, garder les meilleurs (la moitié, ou le tiers avec `factor=3`, le défaut de `HalvingGridSearchCV`), multiplier le budget d'autant, et recommencer | MP2, 15 |
| équité par aveuglement | fairness through unawareness | retirer un attribut sensible (le sexe) des entrées en espérant un modèle équitable ; échoue dès que d'autres colonnes portent la même information (variables de substitution : `relationship` et `marital-status` dans *Adult*) | MP3 |
| taux de sélection | selection rate | part des exemples qu'un classifieur prédit positifs, dans un groupe ou au total ; à comparer à la prévalence du groupe | MP3 |
| imputation (d'enquête) | survey imputation | compléter la réponse manquante d'une personne interrogée (son revenu) à partir de ses autres réponses ; les statistiques publiées héritent des biais du modèle | MP3 |
| test d'équivalence | equivalence test | test qui donne les mêmes entrées et les mêmes poids à une implémentation et à une référence (PyTorch) et compare leurs sorties et leurs gradients, à une tolérance près | MP4 |
| banc d'essai | benchmark | le montage d'une comparaison de modèles : mêmes données, même protocole d'évaluation et mêmes mesures, fixés **avant** les expériences (le MP6 compare un VAE et un DCGAN) ; la glose *benchmark* accompagne sa première occurrence dans la prose, jamais un titre (« Banc d'essai génératif… ») ; un benchmark public (ImageNet) en fournit les données | MP6 |
| test scellé | held-out test set, sealed test | la part des données mise de côté avant toute expérience, sous un découpage figé (son SHA-256 dans le protocole), et regardée une seule fois, à la fin, pour le modèle retenu et ses baselines ; chaque ouverture est notée (`evaluate.open_sealed_test`) ; une idée du ch. 8 (le jeu de test « sous clé », 8.7), outillée par le projet final | PF |
| F1 de tokens | token F1 | le F1-score entre les mots d'une réponse et ceux de sa référence, vus comme des sacs de mots après normalisation (SQuAD) | B11 |
| kappa de Cohen, kappa quadratique | Cohen's kappa, quadratic weighted kappa | l'accord de deux notateurs corrigé du hasard, $(p_o - p_e)/(1 - p_e)$ ; la version quadratique pèse un désaccord par le carré de son écart sur l'échelle | B11 |
| chevauchement de n-grammes | n-gram overlap | la part des n-grammes (suites de n mots) d'un texte de test présents dans un corpus d'entraînement : le test de contamination d'un benchmark | B11 |
| fidélité au contexte | groundedness, faithfulness | une réponse de RAG est fidèle quand ses passages la justifient : chacune de ses affirmations s'y retrouve | B11 |
| biais de position | position bias | un juge qui compare deux réponses préfère l'une des deux places ; on le mesure en présentant chaque paire dans les deux ordres | B11 |
| time to first token (TTFT) | délai avant le premier token | le temps entre la requête et le premier morceau de réponse : ce que ressent l'utilisateur d'un service en streaming | B11 |
| cache de réponses | response cache | garder la réponse d'une question déjà posée, sous une clé normalisée (ou un embedding proche), pour la resservir sans appeler le modèle | B11 |
| jeu de tests adverses | red teaming, adversarial test set | une liste versionnée d'attaques (injections, demandes hors rôle), chacune avec un critère de succès vérifié par un programme, rejouée à chaque version | B11 |
| batch continu | continuous batching | une requête entre dans le batch dès qu'une autre en sort, au lieu d'attendre le batch suivant (vLLM, TGI) | B11 |
| évaluation continue | continuous evaluation | noter chaque semaine un échantillon tiré au hasard du journal de production, avec l'intervalle de son taux | B11 |
