# 16 · Réseaux feed-forward — fiche de cours

> **Ce que tu sauras faire.** Lire un réseau de neurones comme un **graphe** sans boucle et en déduire l'ordre de ses calculs, calculer sa **passe avant** sur un mini-batch en suivant la forme de chaque tableau ($\mathbf{Z} = \mathbf{X}\mathbf{W} + \mathbf{b}$, le biais diffusé sur chaque ligne), compter ses paramètres et sa mémoire de tête, et surtout **initialiser** ses poids pour qu'un réseau profond ne s'éteigne pas ou n'explose pas avant même d'apprendre (LeCun, Glorot, He), puis le **vérifier** en mesurant ses activations couche par couche.

| | |
|---|---|
| **Livre** | vol. 1, ch. 16 « Feed-Forward Networks », p. 655-671 (§16.1 à §16.4.1) ; annexe repliée en fin de fiche |
| **Temps total estimé** | ≈ 12 h : la fiche ≈ 1 h (ses ✋ et ses mini-exemples compris), exercices ≈ 10,3 h, 19 flashcards ≈ 0,6 h ; lecture d'origine facultative (annexe en fin de fiche) ; parcours rapide ≈ 5,5 h |
| **Prérequis** | 0A (arrays NumPy, broadcasting, `np.random.default_rng`, fonctions récursives) · 0B (produit matriciel, transposée, formes compatibles) · ch. 2 (lois uniforme et normale, variance, écart-type) · ch. 5 (dérivée, gradient numérique) · ch. 10 (neurone artificiel, biais, couche $\mathbf{Z} = \mathbf{X}\mathbf{W} + \mathbf{b}$) · ch. 13 (arbres de décision) · ch. 15 (API de scikit-learn, attributs appris suffixés par `_`) |
| **Fichiers du chapitre** | `02_exercices.md` (quiz, rappels, papier, réflexion, entretien) · `03_notebook.ipynb` · `04_indices.md` · `05_solutions.md` et `05_solutions.ipynb` · `06_mes_reponses.md` · `flashcards.csv` |
| **mylearn** | `nn/layers.py`, le premier module du sous-package `mylearn.nn` : `count_parameters` (16.12), `dense_forward` (16.13), `init_weights` (16.14), `topological_order` (16.16), `init_mlp` et `mlp_forward` (16.17). La convention $\mathbf{W}$ de forme $(n_{in}, n_{out})$ et le cache de `mlp_forward` serviront tels quels à la rétropropagation du ch. 18 |

## Feuille de route

**Objectif en une phrase :** savoir calculer la passe avant d'un MLP et choisir l'initialisation qui garde ses activations vivantes sur toute sa profondeur. **Temps :** ≈ 12 h ; parcours rapide ≈ 5,5 h.

1. ☐ **Lis** §16.1 et §16.2 (réponds à chaque ✋ avant de déplier) → quiz Q1 à Q4, rappel R2 → papier ✏️ 16.4.
2. ☐ **Lis** §16.3 et §16.3.1 → quiz Q5 et Q7 (Q6 et ✏️ 16.5 sont facultatifs).
3. ☐ **Lis** §16.4 (regarde l'animation **avant** la formule) → quiz Q8, rappels R1 et R3 → papier ✏️ 16.1, 16.2, 16.3, 🧮 16.8 → **notebook** partie A.
4. ☐ **Lis** §16.4.1 et §16.5 → quiz Q9, Q10 → preuves ∂ 16.6, 16.7, 🗣️ 16.9, 📄 16.10 → notebook parties B, C et D (la manipulation 🎛️ après 16.23), puis la **partie 0** en fin de notebook : reporte tes réponses courtes.
5. ☐ **Entretien** 16.E1 à 16.E4 à voix haute, une minute chacune.
6. ☐ **Flashcards** : 10 minutes par jour jusqu'au checkpoint.

Si tu bloques : règle des 15 minutes, puis `04_indices.md`, un niveau à la fois. Les encadrés repliés sont facultatifs.

<details>
<summary>Quel exercice pour quelle section (tableau de correspondance)</summary>

| Section | Quiz 🧠 et rappels 🔁 | Papier ✏️ ∂ 🧮 et réflexion | Notebook | Entretien 💼 |
|---|---|---|---|---|
| 16.1 Pourquoi ce chapitre | Q1 | 16.9 | | E4 |
| 16.2 Les graphes | Q1, Q2, Q3, Q4, R2 | 16.4 | 16.16 | E4 |
| 16.3 Synchrone et asynchrone | Q5, Q6 (facultatif) | 16.5 (facultatif) | | |
| 16.3.1 Le graphe en pratique | Q7 | 16.4 | 16.16, 16.17 | |
| 16.4 Les poids et la passe avant en matrices | Q8, R1, R3 | 16.1, 16.2, 16.3, 16.8 | 16.11, 16.12, 16.13, 16.17, 16.18, 16.20 | E3 |
| 16.4.1 L'initialisation | Q9, Q10 | 16.6, 16.7, 16.10 | 16.14, 16.15, 16.19, 16.21 | E1, E2 |
| 16.5 Diagnostiquer les activations | Q10 | 16.7, 16.10 | 16.22, 16.23, 16.24 | E1, E2 |

</details>

<details>
<summary>Lire les formules</summary>

Un réseau dense a $L$ couches de neurones, numérotées $\ell = 1, \dots, L$ ; la couche $\ell$ a $n_\ell$ neurones, et $n_0$ est le nombre de features de l'entrée. Pour une couche, on écrit plus simplement $n_{in}$ (le nombre de ses entrées, son **fan-in**) et $n_{out}$ (le nombre de ses neurones, son **fan-out**). $\mathbf{W}^{(\ell)}$ est la matrice des poids de la couche $\ell$, de forme $(n_{\ell-1}, n_\ell)$, et $\mathbf{b}^{(\ell)}$ son vecteur de biais, de forme $(n_\ell,)$ ; $W_{jk}$ est le poids qui va de l'entrée $j$ au neurone $k$. Un mini-batch $\mathbf{X}$ a la forme $(n, n_0)$, un exemple par ligne. $\mathbf{Z}^{(\ell)}$ contient les sommes pondérées de la couche $\ell$ et $\mathbf{A}^{(\ell)} = f(\mathbf{Z}^{(\ell)})$ ses sorties (ses **activations**), avec $\mathbf{A}^{(0)} = \mathbf{X}$ ; $f$ est la fonction d'activation. $\mathcal{U}(-a, a)$ est la loi uniforme sur $[-a, a]$, $\mathcal{N}(0, \sigma^2)$ la loi normale de moyenne 0 et d'écart-type $\sigma$ ; $\mathbb{E}$ est l'espérance (la moyenne théorique) et $\mathrm{Var}$ la variance. $P$ est le nombre de paramètres d'un réseau. Ici, $L$ est le nombre de couches ; la loss, notée $L$ dans le reste du workbook, n'apparaît que dans ∂ 16.6, sous le nom $\mathcal{L}$.

</details>

## Objectifs d'apprentissage

À la fin du chapitre, tu sais :
- **décrire** un réseau feed-forward comme un graphe orienté acyclique, et en **déduire** un ordre d'évaluation de ses nœuds ;
- **calculer** à la main puis en NumPy la passe avant d'un MLP sur un mini-batch, en suivant les formes de chaque tableau et la diffusion du biais ;
- **compter** les paramètres d'un réseau dense et **estimer** sa mémoire et son coût de calcul ;
- **expliquer** pourquoi une initialisation constante empêche les neurones d'une couche de se différencier ;
- **dériver** et **implémenter** les initialisations LeCun, Glorot et He, et **choisir** la bonne selon l'activation ;
- **diagnostiquer** l'évanouissement ou l'explosion des activations dans un réseau profond, couche par couche.

> 🎯 **Où tu vas t'en servir**
> - **Mini-projet :** MP4.2 bâtit la couche `Dense` de ton mini-framework sur ton `dense_forward` (16.13) et l'initialise avec ton `init_weights` (16.14) ; ta passe avant `mlp_forward` (16.17) et son cache nourrissent la rétropropagation du ch. 18.
> - **Entretien :** « pourquoi pas des poids tous nuls ? » (💼 16.E1), « He ou Glorot ? » (16.E2), « combien de paramètres a ce MLP ? » (16.E3), « feed-forward ou récurrent ? » (16.E4).
> - **Métier :** savoir de tête si un modèle tient sur un GPU, pourquoi un fichier de poids pèse 500 Mo, et vérifier qu'un réseau profond est bien initialisé avant de lancer des heures d'entraînement.
> - **Ce que tu sauras montrer :** une passe avant NumPy qui retrouve au milliardième les prédictions d'un `MLPClassifier` et de PyTorch (📦 16.18), et un réseau ReLU de 50 couches gardé vivant sur des pixels bruts (🏆 16.24).
> - **Si tu n'as que 20 minutes ce soir :** ✏️ 16.1, 🔮 16.11, les dix premières flashcards.

## L'essentiel en 10 lignes

1. Un réseau **feed-forward** (ou **MLP**, *multilayer perceptron*) range ses neurones en couches : chaque couche reçoit les sorties de la précédente et envoie les siennes à la suivante, et les données ne reviennent jamais en arrière.
2. On le dessine comme un **graphe** : des **nœuds** (les neurones) reliés par des **arêtes** orientées ; une arête de A vers B fait de A un **parent** de B, et de B un **enfant** de A.
3. Un graphe sans boucle est un **graphe orienté acyclique** (**DAG**) : on peut toujours en ranger les nœuds dans un **ordre topologique**, où chaque nœud vient après ses parents, et c'est l'ordre dans lequel on les calcule.
4. La **rétroaction** (*feedback*) est une boucle qui ramène la sortie d'un nœud à son entrée ; la **passe arrière** de l'entraînement (ch. 18) parcourt le graphe à l'envers sans créer de boucle.
5. Ce qui déclenche le calcul d'un nœud peut être une horloge commune (**synchrone**) ou l'arrivée de ses entrées (**asynchrone**) ; dans un programme, c'est l'**ordre des instructions** qui garantit l'ordre de calcul.
6. Une couche dense calcule $\mathbf{Z} = \mathbf{X}\mathbf{W} + \mathbf{b}$ sur tout un mini-batch : $\mathbf{X}$ $(n, n_{in})$, $\mathbf{W}$ $(n_{in}, n_{out})$, $\mathbf{b}$ $(n_{out},)$ ajouté à chaque ligne ; un MLP enchaîne $\mathbf{A}^{(\ell)} = f(\mathbf{A}^{(\ell-1)}\mathbf{W}^{(\ell)} + \mathbf{b}^{(\ell)})$.
7. Un réseau dense a $P = \sum_\ell (n_{\ell-1} n_\ell + n_\ell)$ paramètres ; en `float32`, chacun occupe 4 octets, et une passe avant coûte environ une multiplication par poids et par exemple.
8. Des poids **tous égaux** rendent les neurones d'une couche **jumeaux** : ils calculent la même chose et reçoivent les mêmes corrections, pour toujours. On tire donc les poids **au hasard**, avec des biais nuls.
9. Une somme de $n_{in}$ produits a une variance $n_{in}\ \mathrm{Var}(w) \cdot \mathbb{E}[x^2]$ : pour la garder constante d'une couche à l'autre, il faut $\mathrm{Var}(w) = 1/n_{in}$ (**LeCun**), $2/(n_{in} + n_{out})$ (**Glorot**, pour tanh et la sigmoïde) ou $2/n_{in}$ (**He**, pour ReLU).
10. Avec une mauvaise échelle, l'écart-type des activations est multiplié par le même facteur à chaque couche : il **s'évanouit** ou **explose** exponentiellement avec la profondeur, ce qui se voit en mesurant l'écart-type de chaque couche avant d'entraîner.

## 16.1 · Pourquoi ce chapitre ? ⏩

Au ch. 10, un neurone seul ne savait tracer qu'une frontière droite. Toute la puissance d'un réseau vient de l'**organisation** : on range les neurones en **couches**, la couche $\ell$ ne lit que les sorties de la couche $\ell - 1$, et, dans la plupart des architectures, deux neurones d'une même couche n'ont aucune connexion. Chaque couche transforme la représentation que lui donne la précédente : des pixels, une première couche peut tirer des traits, la suivante des combinaisons de traits, et ainsi de suite. On parle de traitement **hiérarchique** ; certaines aires sensorielles du cerveau semblent organisées ainsi, mais retiens l'image, pas une ressemblance biologique (ch. 10).

L'architecture de ce chapitre est la plus courante : l'information ne circule que **dans un sens**, des entrées vers les sorties. Chaque neurone « nourrit » (*feeds*) les neurones qui viennent après lui : c'est un réseau **feed-forward** (on dit aussi **MLP**, ou réseau **dense** quand chaque neurone d'une couche est relié à tous ceux de la suivante). Une couche entre l'entrée et la sortie s'appelle une **couche cachée**, parce que ses valeurs n'apparaissent ni dans les données ni dans la prédiction. On note un MLP par la liste de ses tailles : « 12-16-4 » reçoit 12 features, a une couche cachée de 16 neurones et 4 neurones de sortie ; ses couches de neurones qui calculent sont celles qui ont des poids, la « couche d'entrée » ne faisant que tenir les données. Choisir ces tailles et l'empilement des couches, c'est l'essentiel du travail de conception d'un réseau, et cela se règle en expérimentant. Ce chapitre pose deux fondations : le vocabulaire des graphes qui décrivent la circulation des données, et les valeurs à donner aux poids avant le premier pas d'apprentissage.

> 💼 **En entreprise** — « Combien de paramètres a ce modèle ? », « Pourquoi ne pas initialiser à zéro ? », « He ou Glorot ? » : ces trois questions reviennent dans presque tous les entretiens qui touchent au deep learning, même pour un poste de data scientist qui utilisera surtout PyTorch. Elles vérifient que tu sais ce qu'il y a dans une couche `nn.Linear`, au-delà de l'appel. Les questions d'entretien 💼 16.E1 à 16.E4 portent sur ces réflexes.

> 🕰️ **Mise à jour (2026) — le mot « feed-forward »** — **En 2018 :** un réseau feed-forward est un réseau dont les données ne vont que vers l'avant. · **Aujourd'hui :** même sens, et un second emploi : chaque couche d'un Transformer contient un **bloc feed-forward** (*FFN*), un MLP à deux couches appliqué à chaque position, $\max(0,\ x W_1 + b_1) \cdot W_2 + b_2$ avec $d_{ff} = 4d$ : les deux tiers des paramètres de la couche. · **Faut-il quand même l'apprendre ?** Oui : le MLP de ce chapitre est la brique répétée dans GPT-2 (bonus B3). · *Source :* [A. Vaswani et coll., « Attention Is All You Need », NeurIPS 2017, §3.3](https://arxiv.org/abs/1706.03762).

## 16.2 · Les graphes de réseaux de neurones ⏩

**Nœuds et arêtes.** Un dessin de réseau est un **graphe** au sens mathématique. Il est fait de **nœuds** (on dit aussi **sommets**, *vertices*), dessinés par des cercles, qui sont en général des neurones, et d'**arêtes** (*edges*) : des flèches qui transportent la sortie d'un nœud vers l'entrée d'un autre. La flèche donne le sens de circulation ; quand il n'y a pas d'ambiguïté, on omet la pointe, et la convention est alors que les données vont de gauche à droite, ou de bas en haut. L'image d'une **usine**, où chaque nœud est un poste de travail et chaque arête un convoyeur, est utile ; 🗣️ 16.9 te fait l'exploiter, et en chercher les limites.

**Parent, enfant, ancêtre, descendant.** Les mots de position se lisent dans le sens des données : **avant** désigne le côté des entrées, **après** celui des sorties. Si une arête va de A vers B, A est un **parent** de B et B un **enfant** de A. Un **ancêtre** de B est un nœud d'où part un **chemin** (une suite d'arêtes) qui mène à B, et un **descendant** de A un nœud où mène un chemin parti de A ; un parent est donc un ancêtre direct. Le nombre de flèches qui arrivent à un nœud est son **degré entrant** ; pour un neurone, c'est le **fan-in** du §16.4.1.

**Pas de boucle : le DAG.** Un réseau feed-forward s'interdit les **cycles** : aucun chemin, si long soit-il, ne ramène à son point de départ. C'est un **graphe orienté acyclique** (*directed acyclic graph*, **DAG**). Rien n'interdit en revanche deux chemins différents entre deux nœuds, ni une arête qui « saute » une couche (panneau (b) ci-dessous) : ces **connexions résiduelles** (*skip connections*) sont même au cœur des réseaux profonds modernes (ResNet, Transformers), et le graphe reste un DAG. Les **réseaux récurrents** (RNN, ch. 22) font exception : un nœud y reçoit sa propre sortie du pas de temps précédent ; mais on peut **dérouler** un RNN dans le temps, une copie du réseau par pas de temps, et le dessin redevient un DAG.

![(a) Un MLP 3-4-4-2 : chaque neurone d'une couche est relié à tous ceux de la suivante, et chaque flèche porte un poids ; (b) un graphe orienté acyclique avec une connexion qui saute une couche, et l'ordre d'évaluation de ses nœuds (le plus petit nom prêt d'abord)](figures/graphes.png)

*À regarder : dans le panneau (b), chaque numéro vient après ceux de tous les parents du nœud, même par la connexion qui saute une couche.*

**Pourquoi s'interdire les boucles.** Une boucle crée une **rétroaction** (*feedback*) : la sortie d'un nœud revient à son entrée, puis en ressort modifiée, et ainsi de suite, comme l'**effet Larsen**, ce sifflement qui monte quand un micro s'approche du haut-parleur qui le diffuse. Sans cycle, ce risque disparaît, et le calcul devient simple : on évalue chaque nœud une fois, dans un ordre où ses parents passent avant lui. Attention à une confusion de vocabulaire : pour entraîner un réseau, la rétropropagation (ch. 18) fait circuler une information **des sorties vers les entrées**, en parcourant les arêtes à l'envers. Ce n'est **pas** une rétroaction : le graphe n'a toujours pas de boucle, et aucun nœud ne reçoit sa propre sortie ; on parle de **passe arrière** (*backward pass*), et l'on réserve le mot *feedback* aux boucles.

**Un ordre de calcul : l'ordre topologique.** Un graphe orienté se décrit par la **liste des enfants** de chaque nœud, un dictionnaire Python : `{"P": ["R"], "Q": ["R", "S"], "R": ["T"]}` dit qu'il y a des arêtes P → R, Q → R, Q → S et R → T (S et T, sans enfant, n'ont pas besoin de clé). Un **ordre topologique** est une liste de tous les nœuds où chaque nœud vient **après tous ses parents** : un ordre dans lequel on peut calculer les nœuds, chacun ayant ses entrées prêtes. Il en existe un **si et seulement si** le graphe n'a pas de cycle : avec un cycle A → B → A, ni A ni B ne peut venir en premier. L'**algorithme de Kahn** (1962) compte d'abord les parents de chaque nœud ; il range ensuite, un par un, un nœud **prêt** (dont tous les parents sont déjà rangés), puis retire une unité au compte de chacun de ses enfants, et ainsi de suite. S'il reste des nœuds quand plus aucun n'est prêt, le graphe a un cycle. Un graphe a souvent **plusieurs** ordres topologiques ; pour en fixer un, on prend toujours le plus petit nom prêt, comme `topological_order` de ta librairie (🔨 16.16).

> ✋ **Arrête-toi — l'ordre de Kahn** — Sur le dictionnaire ci-dessus, en prenant toujours le plus petit nom prêt, dans quel ordre l'algorithme range-t-il les cinq nœuds ?
> Écris ta réponse avant de lire la suite.
>
> <details><summary>Réponse</summary>
>
> P, Q, R, S, T. Au départ, P et Q sont prêts : P d'abord ; R attend encore Q ; Q rend R et S prêts ; R (plus petit que S) libère T ; puis S et T.
>
> </details>

Le module `graphlib` de la bibliothèque standard (`TopologicalSorter`) fait le même travail, avec un autre choix parmi les nœuds prêts. Une autre méthode, récursive (0A), range un nœud après avoir rangé tous ses parents : c'est elle qu'utilisera la rétropropagation du ch. 18 sur un graphe de calcul. ✏️ 16.4 te fait dérouler Kahn à la main et compter les ordres possibles.

## 16.3 · Flux synchrone et asynchrone

Une valeur posée sur une arête y **reste** tant qu'une autre ne la remplace pas ; la question est donc : **qu'est-ce qui déclenche le calcul d'un nœud ?** Dans un système **synchrone**, le battement d'une **horloge maître**, commun à tous les nœuds, dont la période se règle sur le nœud le plus **lent** (tous doivent avoir fini avant le battement suivant), comme un convoyeur d'usine qui avance par à-coups. Dans un système **asynchrone**, chaque nœud envoie dès qu'il a fini, sans rythme commun, comme un serveur web qui traite chaque requête dès qu'elle arrive ; c'est le cas général, dont le synchrone est la version où toutes les mises à jour tombent au même instant. Un nœud asynchrone qui attend une valeur **nouvelle** de chacun de ses parents ne peut pas se fier aux valeurs (un parent peut renvoyer la même valeur, qui compte pourtant comme nouvelle) : on joint à chaque valeur un **horodatage**, écrit par l'expéditeur au moment du calcul. Dans un programme, tout cela reste une idée : l'ordre des instructions fait le travail (§16.3.1).

<details>
<summary>📚 Pour aller plus loin — les deux régimes en détail, la règle des horodatages (≈ 3 min ; pour 16.Q6 et ✏️ 16.5, facultatifs)</summary>

| | synchrone | asynchrone |
|---|---|---|
| ce qui déclenche les envois | le battement d'une **horloge maître**, commun à tous les nœuds | la fin du calcul de chaque nœud : il envoie dès qu'il a fini |
| le rythme | une période fixe, réglée sur le nœud le **plus lent** | aucun rythme commun : un nœud rapide n'attend pas un nœud lent |
| ce que lit un nœud | les valeurs du battement précédent, qui ne bougent pas entre deux battements | les valeurs les plus récentes qu'il a reçues, d'âges différents |
| exemples | un convoyeur d'usine qui avance par à-coups | un serveur web qui traite chaque requête dès qu'elle arrive ; une conversation par messages |

Une valeur posée sur une arête reste disponible jusqu'à la suivante : l'électronique appelle ce comportement un **échantillonneur-bloqueur** (*sample-and-hold*). La règle d'un nœud asynchrone qui attend une valeur neuve de chacun de ses parents, avec l'horodatage écrit par le nœud qui **envoie** au moment où il calcule (pas au moment où la valeur est lue) :

```text
on message (value, stamp) from parent p:
    inputs[p] <- (value, stamp)
    if inputs holds a value from every parent and every stamp in inputs is later than last_time:
        output <- compute(values of inputs)          # a new output, even if equal to the previous one
        last_time <- now ; send (output, now) to every child
```

*Mini-exemple :* un nœud qui multiplie deux entrées a calculé à $t = 4$. Les deux entrées reviennent avec leurs valeurs d'avant, la première à $t = 6$, la seconde à $t = 7$ : le nœud recalcule à $t = 7$ (même produit, mais **nouveau**) et note $t = 7$. Une première entrée qui revient à $t = 8$ ne suffit pas : il attend une seconde entrée horodatée après 7. ✏️ 16.5 te fait simuler un nœud plus long, et compter ce que coûterait une règle naïve.

</details>

## 16.3.1 · Le graphe en pratique ⏩

Dans un programme, on n'a presque jamais besoin d'horodatage, parce que l'**ordre des instructions** fait le travail. Dans `h = np.tanh(x @ W1)` suivi de `y = h @ W2`, Python calcule `h` avant `y`, ligne après ligne : écrire les couches dans l'ordre, c'est suivre un ordre topologique du graphe. Le matériel moderne complique ce tableau sans le contredire :
- les **frameworks** (PyTorch, JAX, TensorFlow) enregistrent les opérations d'un calcul dans un **graphe de calcul**, un DAG dont les nœuds sont des opérations ; pour la passe arrière, ils le parcourent dans l'ordre topologique inverse (ch. 18, où tu écriras ce parcours) ;
- sur un **GPU**, les calculs sont lancés de façon **asynchrone** : Python continue avant que le GPU ait fini, et attend seulement quand il a besoin d'un résultat.

> 🕰️ **Mise à jour (2026) — les calculs asynchrones sur GPU** — **En 2018 :** le flux asynchrone et ses horodatages sont une idée générale, rarement utile dans un programme. · **Aujourd'hui :** sur GPU, PyTorch est asynchrone **par défaut** : une opération CUDA part dans une file d'attente et Python reprend la main aussitôt ; il ne se bloque qu'en lisant un résultat (`.item()`). Le piège est la **mesure du temps** : `time.perf_counter()` autour d'un calcul GPU mesure surtout la mise en file ; on appelle `torch.cuda.synchronize()` avant de lire l'heure. · **Faut-il quand même l'apprendre ?** Le DAG, oui ; l'asynchronisme te rattrapera au premier benchmark (ch. 20). · *Source :* [PyTorch, « CUDA semantics »](https://docs.pytorch.org/docs/2.11/notes/cuda.html).

## 16.4 · Les poids et la passe avant en matrices ⏩

**Un poids par arête.** Trois valeurs, nommées R, G et B, entrent dans un neurone, et chacune est multipliée par son poids en entrant. On peut sortir ces multiplications du neurone et les écrire sur les arêtes qui y arrivent : chaque valeur arrive alors **déjà pondérée**, et le calcul est le même. C'est la convention de presque tous les schémas : **chaque arête porte son propre poids**, même quand il n'est pas écrit. Un neurone qui envoie sa sortie à trois neurones a donc trois arêtes sortantes, et trois poids, a priori différents. *Mini-exemple :* un neurone reçoit $(R, G, B) = (0{,}5 ;\ 0{,}1 ;\ 0{,}9)$ par des arêtes de poids $(2 ;\ 4 ;\ -1)$, et a un biais de $0{,}2$ : sa somme pondérée vaut $1 + 0{,}4 - 0{,}9 + 0{,}2 = 0{,}7$. Apprendre, c'est modifier ces nombres-là pour que la sortie s'améliore.

**Une couche, un mini-batch.** Le ch. 10 a rangé les poids d'une couche dans une matrice $\mathbf{W}$ de forme $(n_{in}, n_{out})$, une **colonne par neurone** : $W_{jk}$ est le poids de l'entrée $j$ vers le neurone $k$, porté par l'arête $j \to k$ ; les poids qui **partent** d'une entrée $j$ forment la ligne $j$. Un mini-batch de $n$ exemples se range une **ligne par exemple**.

> ✋ **Arrête-toi — les formes d'une couche** — Un mini-batch de 50 exemples à 20 features entre dans une couche de 8 neurones. Quelles formes ont $\mathbf{W}$, $\mathbf{b}$ et le tableau $\mathbf{Z}$ des sommes pondérées ?
> Écris ta réponse avant de lire la suite.
>
> <details><summary>Réponse</summary>
>
> $\mathbf{W}$ : (20, 8), une ligne par entrée et une colonne par neurone ; $\mathbf{b}$ : (8,), un biais par neurone ; $\mathbf{Z}$ : (50, 8), une ligne par exemple et une colonne par neurone. Le batch n'apparaît ni dans $\mathbf{W}$ ni dans $\mathbf{b}$.
>
> </details>

![Une couche dense sur un mini-batch de 4 exemples : la ligne 1 de X (bleu) rencontre chaque colonne de W (orange) et remplit une case de X @ W (1×2 + 2×1 = 4, puis 1 et −4), les 12 cases se remplissent, puis le vecteur b = (1, −2, 3), en jaune, est recopié sur chaque ligne et donne Z, de forme (4, 3)](figures/anim_passe_avant.gif)

*Suis la case qui s'allume : une ligne de X (un exemple) fois une colonne de W (un neurone) donne une case de Z, puis b descend sur chaque ligne sans changer la forme. — [version fixe](figures/anim_passe_avant.png) · [pas à pas](figures/anim_passe_avant_pas.png) · à ton rythme dans le notebook (cellule 🎞️)*

Une seule ligne de code calcule toutes les sommes pondérées du batch :

$$\mathbf{Z} = \mathbf{X}\mathbf{W} + \mathbf{b}, \qquad \mathbf{X} \in \mathbb{R}^{n \times n_{in}},\quad \mathbf{W} \in \mathbb{R}^{n_{in} \times n_{out}},\quad \mathbf{b} \in \mathbb{R}^{n_{out}},\quad \mathbf{Z} \in \mathbb{R}^{n \times n_{out}}.$$

$Z_{ik} = \sum_j X_{ij} W_{jk} + b_k$ est la somme pondérée du neurone $k$ pour l'exemple $i$. Le produit $\mathbf{X}\mathbf{W}$ n'est possible que si le nombre de colonnes de $\mathbf{X}$ égale le nombre de lignes de $\mathbf{W}$ (0B) ; le vecteur $\mathbf{b}$, de forme $(n_{out},)$, est **ajouté à chaque ligne** par *broadcasting* (0A) : NumPy aligne les formes par la droite, $(n, n_{out})$ et $(n_{out},)$, et recopie $\mathbf{b}$ sur les $n$ lignes. Chaque ligne de $\mathbf{Z}$ ne dépend que de la ligne correspondante de $\mathbf{X}$ : calculer un batch ou ses exemples un par un donne le même résultat. *Mini-exemple :* deux exemples $(1, 0)$ et $(0, 2)$, deux neurones de biais $(0{,}5 ;\ 0)$ et de poids

$$\mathbf{W} = \begin{pmatrix} 1 & -1 \cr 3 & 0{,}5 \end{pmatrix}.$$

La première ligne de $\mathbf{Z}$ vaut $(1 + 0{,}5 ;\ -1 + 0) = (1{,}5 ;\ -1)$, la seconde $(6 + 0{,}5 ;\ 1 + 0) = (6{,}5 ;\ 1)$.

![La passe avant d'une couche dense : X de forme (n, n_in) multiplié par W de forme (n_in, n_out), plus le biais de forme (n_out,) recopié sur chaque ligne, donne Z de forme (n, n_out)](figures/passe_avant.png)

*À regarder : la dimension intérieure* $n_{in}$ *disparaît dans le produit ;* $n$ *vient de X,* $n_{out}$ *de W.*

> ⚠️ **Piège classique — un biais mal diffusé, une matrice transposée** — Deux erreurs de forme passent inaperçues quand les dimensions coïncident. (1) Écrire le biais en colonne, `b.reshape(-1, 1)`, de forme $(n_{out}, 1)$ : NumPy l'aligne alors sur les **exemples** et non sur les neurones ; la somme lève une erreur… sauf si le batch a justement $n_{out}$ exemples, et le biais du neurone $k$ s'ajoute alors à l'exemple $k$. (2) Copier des poids de PyTorch, qui range `weight` en $(n_{out}, n_{in})$ (ch. 10), sans les transposer : `X @ W` lève une erreur… sauf si la couche est carrée, et le réseau calcule alors autre chose sans rien dire. Une couche carrée et un batch de la même taille masquent les deux erreurs : c'est pourquoi les tests de ta librairie utilisent des formes toutes différentes, et vérifient qu'un exemple donne le même résultat seul ou dans un batch (🐛 16.20).

**Empiler les couches.** Un MLP applique les couches l'une après l'autre, chacune sur les sorties de la précédente, dans l'ordre topologique du graphe :

$$\mathbf{A}^{(0)} = \mathbf{X}, \qquad \mathbf{Z}^{(\ell)} = \mathbf{A}^{(\ell-1)}\mathbf{W}^{(\ell)} + \mathbf{b}^{(\ell)}, \qquad \mathbf{A}^{(\ell)} = f\big(\mathbf{Z}^{(\ell)}\big), \qquad \ell = 1, \dots, L.$$

La forme de $\mathbf{W}^{(\ell)}$ est $(n_{\ell-1}, n_\ell)$ : le nombre de lignes de chaque matrice doit égaler le nombre de colonnes de la précédente. La dernière couche a souvent une activation à part (aucune pour une régression, une softmax pour une classification, ch. 17), voire aucune : `mlp_forward` rend alors les **logits**, les sommes pondérées de sortie. Pour la rétropropagation du ch. 18, il faudra connaître, couche par couche, l'entrée $\mathbf{A}^{(\ell-1)}$ et la somme pondérée $\mathbf{Z}^{(\ell)}$ : `mlp_forward(..., return_cache=True)` les garde dans une liste de couples `(a_prev, z)`, le **cache** de la passe avant.

```text
mlp_forward(X, params, f, f_out):
    a <- X
    cache <- empty list
    for each layer (W, b) of params, in order:
        z <- a @ W + b                     # (n, n_in) @ (n_in, n_out) + (n_out,)
        cache.append((a, z))               # what the backward pass of chapter 18 needs
        a <- f(z)  for a hidden layer,  f_out(z) for the last one (identity if None)
    return a  (and the cache)
```

> 🧮 **Rappel maths — une non-linéarité utilisée comme une boîte noire** — Les fonctions d'activation sont le sujet du ch. 17 ; ce chapitre-ci n'en utilise que deux, comme un « pliage » appliqué à chaque valeur : la **tangente hyperbolique** `np.tanh(z)`, qui écrase toute valeur dans $]-1, 1[$, vaut à peu près $z$ près de 0 et sature (tend vers $\pm 1$) quand $|z|$ grandit ; et **ReLU**, `np.maximum(0, z)`, qui garde les valeurs positives et remplace les négatives par 0. Elles s'appliquent **élément par élément**. Pourquoi en faut-il une ? Sans activation, deux couches se réduisent à une : $(\mathbf{X}\mathbf W_1 + \mathbf b_1)\mathbf W_2 + \mathbf b_2 = \mathbf{X}(\mathbf W_1\mathbf W_2) + (\mathbf b_1\mathbf W_2 + \mathbf b_2)$, et un réseau de cent couches linéaires ne trace toujours que des frontières droites (ch. 10). *Mini-exemple :* `np.maximum(0, np.array([-2.0, 0.5]))` rend `[0, 0.5]` ; `np.tanh(0.1)` vaut environ 0,0997 et `np.tanh(3)` environ 0,995. Ta `mlp_forward` reçoit l'activation en argument (`activation=np.tanh`, ou `lambda z: np.maximum(0, z)`) : tes fonctions du ch. 17 s'y brancheront sans rien changer.

**Compter les paramètres.** Une couche de $n_{in}$ entrées et $n_{out}$ neurones a $n_{in} n_{out}$ poids (une arête de chaque entrée vers chaque neurone) et $n_{out}$ biais. Pour tout le réseau :

$$P = \sum_{\ell=1}^{L} \big(n_{\ell-1} \cdot n_\ell + n_\ell\big).$$

*Mini-exemple :* le MLP 3-4-4-2 de la figure du §16.2 a $(3 \times 4 + 4) + (4 \times 4 + 4) + (4 \times 2 + 2) = 16 + 20 + 10 = 46$ paramètres. De tête, on garde surtout les grands produits : un MLP 3072-1024-1024-10 pour de petites images en couleur (32 × 32 pixels × 3 couleurs) a environ $3\ 072 \times 1\ 024 \approx 3{,}1$ millions de poids dans sa première couche, $1\ 024^2 \approx 1{,}05$ million dans la deuxième, et dix mille dans la dernière : environ 4,2 millions de paramètres, dont les trois quarts dans la première couche. La première couche domine dès que l'entrée est grande : c'est l'une des raisons des couches convolutives (ch. 21), qui partagent leurs poids.

**Mémoire et calcul.** Chaque paramètre en `float32` occupe **4 octets** (8 en `float64`, le défaut de NumPy) : un million de paramètres font 4 Mo. Une passe avant coûte environ **une multiplication et une addition par poids et par exemple** : pour un batch de $n$ exemples, $n \sum_\ell n_{\ell-1} n_\ell$ multiplications. L'entraînement coûte environ **trois fois** la passe avant (la passe arrière en demande à peu près deux). Il faut aussi garder en mémoire le cache de la passe avant, qui grandit avec la taille du batch, et, pendant l'entraînement, les gradients et l'état de l'optimiseur (ch. 19 ; 🕰️ du §16.5 pour les formats sur 2 octets). 🧮 16.8 te fait estimer ces ordres de grandeur pour MNIST.

> 🧮 **Rappel outil — les poids d'un `MLPClassifier` de scikit-learn** — Le `MLPClassifier` (ch. 1, 📦 1.23) est un MLP comme celui de ce chapitre. `MLPClassifier(hidden_layer_sizes=(64,))` a une couche cachée de 64 neurones ; la couche de sortie a un neurone par classe (un seul pour deux classes). Après `fit`, il expose ses paramètres appris, suffixés par `_` (ch. 15) : `coefs_`, la liste des matrices de poids, de forme `(n_in, n_out)` **comme dans ta librairie** ; `intercepts_`, la liste des vecteurs de biais ; et `n_layers_`, le nombre de couches **en comptant l'entrée**. Son activation cachée par défaut est ReLU ; sa sortie est une softmax à plusieurs classes, une sigmoïde à deux classes. *Mini-exemple :* entraîné sur 8 features et 4 classes, `MLPClassifier(hidden_layer_sizes=(32, 16))` a trois matrices de poids, `(8, 32)`, `(32, 16)` et `(16, 4)`, et `n_layers_ == 4`. Avec ta `mlp_forward`, ces listes suffisent pour refaire ses prédictions (📦 16.18). PyTorch, lui, range les poids d'une couche `nn.Linear` en `(n_out, n_in)` (ch. 10).

## 16.4.1 · L'initialisation ⏩

**Pas la même valeur partout.** Avant toute donnée, il faut donner une valeur à chaque poids. L'idée la plus simple, une même constante pour tous, ne marche pas : si tous les neurones d'une couche cachée ont les mêmes poids entrants et le même biais, ils calculent la même sortie pour chaque exemple ; si leurs poids sortants sont égaux aussi, ils jouent exactement le même rôle dans la suite du réseau. Ils reçoivent donc le même gradient, la même correction, et restent identiques après chaque pas (ils avancent « au pas », *lockstep*) : la couche se comporte comme un **seul** neurone recopié, quelle que soit sa largeur. On parle de **symétrie** des neurones, et l'initialisation doit la **briser**. Il suffit que les poids soient **différents** : des poids tirés au hasard, avec des **biais nuls** (les poids différencient déjà les neurones). Une initialisation à zéro est le pire cas (∂ 16.6, question 6). ∂ 16.6 te fait démontrer que la symétrie ne se brise jamais toute seule, et 🔮 16.19 te fait prédire ce qu'il en reste sur un petit réseau.

**Uniforme ou normale.** L'**initialisation uniforme** tire chaque poids uniformément dans un petit intervalle autour de 0, par exemple $[-0{,}05 ;\ 0{,}05]$ : toutes les valeurs de l'intervalle sont aussi probables, et aucune n'en sort. L'**initialisation normale** tire chaque poids selon une loi normale centrée en 0 : les valeurs proches de 0 sont les plus fréquentes, les grandes de plus en plus rares. Les deux lois se décrivent par leur **écart-type** : $\mathcal{U}(-a, a)$ a une variance $a^2/3$, donc un écart-type $a/\sqrt{3}$ (environ $0{,}058$ pour $a = 0{,}1$) ; $\mathcal{N}(0, \sigma^2)$ a l'écart-type $\sigma$. En NumPy, avec `rng = np.random.default_rng(seed)` : `rng.uniform(-a, a, size=(n_in, n_out))` et `rng.normal(0.0, sigma, size=(n_in, n_out))`.

![Deux initialisations, 20 000 tirages chacune : uniforme sur [−0,2 ; 0,2] (densité constante 2,5) et normale d'écart-type 0,1 (pic de densité environ 4) ; l'histogramme normalisé suit la densité théorique](figures/lois_initialisation.png)

*À regarder : l'axe vertical monte à 4, au-dessus de 1 : ce sont des densités, pas des probabilités.*

> ⚠️ **Piège classique — une densité n'est pas une probabilité** — Pour une loi **continue**, ces courbes sont des **densités** (ch. 2) : une probabilité est l'**aire** sous la courbe entre deux valeurs, et la densité elle-même peut dépasser 1. La hauteur du plateau d'une loi uniforme est fixée, $1/(2a)$, pour que l'aire totale fasse 1 ; le pic d'une densité normale vaut $1/(\sigma\sqrt{2\pi})$, bien plus que 1 pour un petit $\sigma$. Une loi normale n'a pas de bornes : on n'y choisit pas des « limites », mais un écart-type, et une valeur à plus de trois écarts-types reste possible (0,3 % des tirages). 🎨 16.15 te fait calculer ces hauteurs.

**La variance d'une somme pondérée : l'expérience.** Pourquoi l'échelle des poids compte-t-elle tant ? Un neurone de $n_{in}$ entrées additionne $n_{in}$ produits $w_j x_j$. Prends des entrées de variance 1 et des poids de $\mathcal{U}(-0{,}1 ;\ 0{,}1)$, une échelle fixe. Avec 10 entrées, la somme pondérée $z$ a un écart-type d'environ **0,18** ; avec 100 entrées, **0,58** ; avec 1 000 entrées, **1,83**. Chaque fois que la largeur est multipliée par 10, l'écart-type de $z$ est multiplié par $\sqrt{10} \approx 3{,}2$ : la même initialisation donne des sorties d'échelles très différentes selon la largeur de la couche, et chaque couche recommence sur les sorties de la précédente.

> ✋ **Arrête-toi — la bonne échelle** — Les poids restent centrés. Comment faut-il choisir $\mathrm{Var}(w)$ pour que l'écart-type de $z$ ne dépende plus de $n_{in}$, et reste égal à celui des entrées ?
> Écris ta réponse avant de lire la suite.
>
> <details><summary>Réponse</summary>
>
> Inversement proportionnelle à $n_{in}$ : $\mathrm{Var}(w) = 1/n_{in}$. L'expérience montre une variance de $z$ proportionnelle à $n_{in}\ \mathrm{Var}(w)$ (100 fois $0{,}1^2/3$ donne 0,333, soit l'écart-type 0,58) ; il faut donc que ce produit vaille 1.
>
> </details>

![La somme pondérée z de n_in entrées de variance 1, pour 10, 100 et 1 000 entrées : à gauche, avec des poids de U(−0,1 ; 0,1), les courbes s'élargissent (écarts-types 0,18, 0,60 et 1,80) ; à droite, avec des poids de variance 1/n_in, elles se superposent (écart-type ≈ 1)](figures/variance_fan_in.png)

*À regarder : à gauche, chaque largeur a sa propre échelle ; à droite, la règle en* $1/n_{in}$ *les ramène toutes à la même.*

La formule qui sort de l'expérience, pour des poids centrés indépendants des entrées, et un biais nul :

$$\mathrm{Var}(z) = n_{in}\ \mathrm{Var}(w) \cdot \mathbb{E}[x^2].$$

Quand les entrées sont elles-mêmes centrées, $\mathbb{E}[x^2] = \mathrm{Var}(x)$, et la couche **multiplie** la variance par $n_{in}\ \mathrm{Var}(w)$. ∂ 16.7 te fait refaire ce calcul et en tirer les trois règles ci-dessous.

<details>
<summary>La démonstration, en trois propriétés de la variance (≈ 2 min)</summary>

Trois propriétés de la variance, pour des variables aléatoires (ch. 2). (1) $\mathrm{Var}(aX) = a^2\ \mathrm{Var}(X)$ pour une constante $a$ : multiplier les poids par 2 multiplie leur variance par 4. (2) La variance d'une somme de variables **décorrélées** (deux à deux de covariance nulle, ce qui est le cas de variables indépendantes) est la somme de leurs variances. (3) Pour deux variables indépendantes, $\mathbb{E}[XY] = \mathbb{E}[X] \cdot \mathbb{E}[Y]$ ; et $\mathrm{Var}(X) = \mathbb{E}[X^2] - \mathbb{E}[X]^2$.

Applique-les à $z = \sum_{j=1}^{n_{in}} w_j x_j$ (biais nul), avec des poids indépendants entre eux et du vecteur des entrées, **centrés** ($\mathbb{E}[w] = 0$), de même variance $\mathrm{Var}(w)$ ; les entrées ont toutes le même $\mathbb{E}[x^2]$. Chaque produit a une moyenne nulle, $\mathbb{E}[w_j x_j] = \mathbb{E}[w_j] \cdot \mathbb{E}[x_j] = 0$, et une variance $\mathbb{E}[w_j^2 x_j^2] = \mathbb{E}[w_j^2] \cdot \mathbb{E}[x_j^2] = \mathrm{Var}(w) \cdot \mathbb{E}[x_j^2]$ ; deux produits différents sont décorrélés, car $\mathbb{E}[w_j x_j \cdot w_k x_k] = \mathbb{E}[w_j] \cdot \mathbb{E}[w_k] \cdot \mathbb{E}[x_j x_k] = 0$ (même si les entrées sont corrélées entre elles). La somme des $n_{in}$ variances donne $\mathrm{Var}(z) = n_{in}\ \mathrm{Var}(w) \cdot \mathbb{E}[x^2]$. Pour l'expérience : $\mathcal{U}(-0{,}1 ;\ 0{,}1)$ a la variance $0{,}1^2/3 \approx 0{,}00333$, donc $\mathrm{Var}(z) \approx 100 \times 0{,}00333 = 0{,}333$ pour 100 entrées (écart-type 0,58), et 3,33 pour 1 000 (écart-type 1,83).

</details>

**Les trois règles.** Pour que la variance ne change pas d'une couche à l'autre, il faut $n_{in}\ \mathrm{Var}(w) = 1$ dans une couche sans activation, ou avec une activation qui ressemble à l'identité près de 0, comme tanh : c'est la règle de **LeCun** (LeCun, Bottou, Orr et Müller, 1998), qui recommandait aussi des entrées normalisées. **Glorot** et Bengio (2010, Xavier étant le prénom de Glorot) regardent aussi la passe arrière (ch. 18) : les gradients traversent chaque couche dans l'autre sens, en additionnant $n_{out}$ produits, et leur variance est multipliée par $n_{out}\ \mathrm{Var}(w)$. On ne peut pas avoir à la fois $n_{in}\ \mathrm{Var}(w) = 1$ et $n_{out}\ \mathrm{Var}(w) = 1$ quand $n_{in} \ne n_{out}$ ; ils prennent la **moyenne des deux fans**, $(n_{in} + n_{out})/2$ : c'est la règle de tanh (et, approximativement, de la sigmoïde). **He**, Zhang, Ren et Sun (2015) traitent ReLU : elle met à zéro la moitié des valeurs (les négatives), et pour une somme pondérée $z$ symétrique autour de 0, $\mathbb{E}[\mathrm{ReLU}(z)^2] = \mathrm{Var}(z)/2$ ; pour compenser ce facteur $1/2$, ils doublent la variance des poids :

$$\text{LeCun : } \mathrm{Var}(w) = \frac{1}{n_{in}}, \qquad \text{Glorot (Xavier) : } \mathrm{Var}(w) = \frac{2}{n_{in} + n_{out}}, \qquad \text{He (Kaiming) : } \mathrm{Var}(w) = \frac{2}{n_{in}}.$$

Chaque règle se décline en deux lois de **même variance** : la version **normale** tire $\mathcal{N}(0, \mathrm{Var}(w))$, la version **uniforme** tire $\mathcal{U}(-a, a)$ avec $a^2/3 = \mathrm{Var}(w)$.

> ✋ **Arrête-toi — de la normale à l'uniforme** — Une règle donne l'écart-type $\sigma = 0{,}1$ pour sa version normale. Quelle borne $a$ faut-il à sa version uniforme $\mathcal{U}(-a, a)$, de même variance ?
> Écris ta réponse avant de lire la suite.
>
> <details><summary>Réponse</summary>
>
> $a = \sqrt{3} \cdot \sigma \approx 0{,}173$ : l'uniforme a la variance $a^2/3$, qu'on égale à $\sigma^2$. La borne est toujours $\sqrt{3} \approx 1{,}73$ fois l'écart-type.
>
> </details>

Ce sont les six méthodes de ta `init_weights` (🔨 16.14), qui accepte aussi `"xavier_uniform"` et `"xavier_normal"` comme autres noms des méthodes de Glorot :

| Méthode | Variance des poids | Normale : écart-type | Uniforme : borne $a$ | Pour quelle activation |
|---|---|---|---|---|
| LeCun | $1/n_{in}$ | $\sqrt{1/n_{in}}$ | $\sqrt{3/n_{in}}$ | aucune (linéaire), tanh ; SELU |
| Glorot (Xavier) | $2/(n_{in} + n_{out})$ | $\sqrt{2/(n_{in} + n_{out})}$ | $\sqrt{6/(n_{in} + n_{out})}$ | tanh, sigmoïde, softmax de sortie |
| He (Kaiming) | $2/n_{in}$ | $\sqrt{2/n_{in}}$ | $\sqrt{6/n_{in}}$ | ReLU et ses variantes |

*Mini-exemple :* une couche de 300 entrées et 300 neurones. LeCun normale : écart-type $\sqrt{1/300} \approx 0{,}058$. Glorot uniforme : borne $\sqrt{6/600} = 0{,}1$. He normale : $\sqrt{2/300} \approx 0{,}082$. La sigmoïde, qui n'est pas centrée en 0 (sa sortie vaut 0,5 en 0), ne suit qu'approximativement le raisonnement de Glorot ; à la sortie d'un réseau, on garde souvent la règle des couches cachées.

> ⚠️ **Piège classique — essayer les règles au hasard** — Les six méthodes ne sont pas des options interchangeables à tirer au sort : chaque règle découle d'un **principe** (garder la variance des activations, et des gradients, d'une couche à l'autre) et d'une **activation** (He pour ReLU, Glorot pour tanh). Une initialisation inadaptée ne donne pas un résultat « un peu moins bon » : dans un réseau profond, elle peut empêcher tout apprentissage, et son influence ne s'efface pas toute seule avec l'entraînement (Glorot et Bengio, 2010 : avec la sigmoïde et une échelle fixe, la dernière couche cachée sature dès le départ et l'apprentissage stagne longtemps). Le bon réflexe : choisir la règle de l'activation, puis **mesurer** l'écart-type des activations couche par couche avant d'entraîner (§16.5). Une échelle fixe comme $\pm 0{,}05$, indépendante de la largeur, est justement ce qu'il ne faut pas faire. 📄 16.10 te fait lire l'article.

> 🕰️ **Mise à jour (2026) — les initialisations par défaut des bibliothèques** — **En 2018 :** les règles de LeCun, Glorot et He sont connues, mais l'on ne dit pas ce que font les bibliothèques **par défaut**. · **Aujourd'hui :** **PyTorch** initialise `nn.Linear` avec `kaiming_uniform_(weight, a=math.sqrt(5))`, soit $\mathcal{U}(\pm 1/\sqrt{n_{in}})$ : une variance $1/(3 n_{in})$, trois fois **plus petite** que LeCun, malgré le nom ; pour He, `nn.init.kaiming_normal_(layer.weight, nonlinearity="relu")`. **Keras** prend `glorot_uniform` ; GPT-2 tire $\mathcal{N}(0 ;\ 0{,}02^2)$. · **Faut-il quand même l'apprendre ?** Oui : ces règles expliquent tous ces choix. · *Source :* [PyTorch, `torch.nn.Linear`](https://docs.pytorch.org/docs/2.11/generated/torch.nn.Linear.html).

<details>
<summary>📚 Pour aller plus loin — Keras, scikit-learn et GPT-2 en détail (≈ 1 min)</summary>

Les versions normales de **Keras** (`GlorotNormal`, `HeNormal`, `LecunNormal`) tirent une loi normale **tronquée** (les valeurs à plus de deux écarts-types sont retirées), réglée pour garder la variance de la règle ; ses biais sont nuls. **scikit-learn** initialise son `MLPClassifier` en Glorot uniforme, **biais compris** (tirés au hasard eux aussi), sauf avec `activation="logistic"`, où la borne vaut $\sqrt{2/(n_{in} + n_{out})}$ (fonction `_init_coef` de son code source). Les biais de `nn.Linear` sont tirés dans le même intervalle que ses poids. **GPT-2** (`initializer_range=0.02`) réduit encore les projections qui terminent chaque bloc d'un facteur $1/\sqrt{2N}$, où $N$ est le nombre de blocs (deux projections par bloc), parce que leurs sorties s'additionnent le long des connexions résiduelles. Sources : [`torch.nn.init`](https://docs.pytorch.org/docs/2.11/nn.init.html) ; [Keras, « Layer weight initializers »](https://keras.io/api/layers/initializers/) ; [Hugging Face, `GPT2Config`](https://huggingface.co/docs/transformers/model_doc/gpt2) ; [scikit-learn, `MLPClassifier` (version 1.6)](https://scikit-learn.org/1.6/modules/generated/sklearn.neural_network.MLPClassifier.html).

</details>

## 16.5 · Diagnostiquer l'évanouissement et l'explosion des activations

**Une multiplication par couche.** Sans activation, chaque couche multiplie la variance de ses entrées par $g = n_{in}\ \mathrm{Var}(w)$, le **gain** de la couche. Après $L$ couches de même gain, la variance a été multipliée par $g^L$, et l'écart-type par $g^{L/2}$.

> ✋ **Arrête-toi — trente couches de gain 1,25** — Un réseau linéaire de 30 couches a un gain $g = 1{,}25$ à chaque couche, à peine plus que 1. L'écart-type de sa sortie est-il environ 1,25 fois, 30 fois ou 1 000 fois celui de son entrée ?
> Écris ta réponse avant de lire la suite.
>
> <details><summary>Réponse</summary>
>
> Environ 30 fois : $1{,}25^{30/2} = 1{,}25^{15} \approx 28$. Un gain de 0,8 le diviserait par autant : une **exponentielle** de la profondeur (0B).
>
> </details>

Avec ReLU, le facteur $1/2$ s'ajoute à chaque couche : une initialisation de LeCun ($g = 1$) divise la variance par 2 à chaque couche ReLU, soit par un million environ après 20 couches, et l'initialisation de He ($g = 2$) compense exactement. La figure mesure ce phénomène sur un réseau linéaire de 30 couches.

![Écart-type des sorties de chaque couche d'un réseau linéaire de 30 couches de largeur 200, pour Var(w) = 0,8/n_in, 1/n_in et 1,25/n_in : les mesures suivent la formule √g^ℓ, et s'éloignent de 1 exponentiellement avec la profondeur, sauf pour g = 1](figures/variance_profondeur.png)

*À regarder : sur une échelle logarithmique, une exponentielle est une droite ; seule* $g = 1$ *reste à plat.*

**Les symptômes.** Une échelle trop petite fait **s'évanouir** les activations : les couches profondes ne sortent presque plus que des 0, la sortie du réseau ne dépend presque plus de l'entrée, et les gradients de la passe arrière, qui traversent les mêmes poids, s'évanouissent aussi : les premières couches n'apprennent rien. Une échelle trop grande les fait **exploser** : les valeurs grandissent sans fin dans un réseau ReLU (jusqu'à `inf` et `nan`), ou **saturent** dans un réseau tanh, où presque toutes les sorties valent $\pm 1$ ; sur ce plateau, la pente de tanh est presque nulle, et les gradients s'évanouissent à leur tour. Avec ReLU, un neurone dont la somme pondérée est négative pour **tous** les exemples sort toujours 0 : c'est un **neurone mort**, qui ne reçoit plus aucun gradient (ch. 17 et 18).

**Mesurer avant d'entraîner.** Le diagnostic ne coûte qu'une passe avant : sur un batch d'exemples, on calcule l'écart-type de $\mathbf{Z}^{(\ell)}$ (ou de $\mathbf{A}^{(\ell)}$) pour chaque couche, et l'on regarde son évolution avec la profondeur ; l'histogramme des activations de chaque couche montre la saturation (des pics en $\pm 1$ pour tanh) ou les morts (un pic en 0 pour ReLU). Le cache de `mlp_forward` contient tout ce qu'il faut. Un écart-type qui reste de l'ordre de 1 sur toutes les couches est bon signe ; une décroissance ou une croissance régulière signale une échelle à corriger. 📈 16.22 te fait lire de tels histogrammes, 🔬 16.23 mesurer ces profils sur 20 couches, et la manipulation 🎛️ qui suit 16.23 dans le notebook te laisse tourner le gain $g$ et changer d'activation sur vingt couches.

**Les données comptent aussi.** Les règles supposent des entrées **centrées et réduites** (moyenne 0, variance 1) : c'est l'une des raisons de la standardisation du ch. 12. Des pixels bruts entre 0 et 255, tous positifs, ont une variance de plusieurs milliers et une moyenne loin de 0 : la première couche reçoit des sommes énormes, quelle que soit la règle. On standardise donc les entrées, ou l'on règle l'échelle de chaque couche **sur les données** : c'est l'idée de l'initialisation *LSUV* (*layer-sequential unit-variance*, Mishkin et Matas, 2016), qui part de poids orthogonaux, fait passer un batch dans le réseau et divise les poids de chaque couche, l'une après l'autre, par l'écart-type mesuré de ses sorties. 🏆 16.24 te met au défi de garder vivant un réseau ReLU de 50 couches nourri de pixels bruts.

**Les remèdes modernes.** Une bonne initialisation ne suffit pas toujours à entraîner un réseau de plusieurs dizaines de couches ; trois techniques l'aident : les couches de **normalisation** (batchnorm, layer norm, ch. 20), qui recentrent et réduisent les activations pendant l'entraînement ; les **connexions résiduelles** (ResNet, 2015 ; ch. 21), qui ajoutent l'entrée d'un bloc à sa sortie ; et des activations moins sujettes à la saturation (ReLU et ses successeurs, ch. 17). Les règles de ce chapitre restent le point de départ de toutes ces méthodes.

> 🕰️ **Mise à jour (2026) — float32, bfloat16, précision mixte** — **En 2018 :** un paramètre occupe 4 octets en `float32`. · **Aujourd'hui :** on entraîne souvent en **précision mixte** : `torch.autocast` calcule les produits en `bfloat16` (2 octets, même plage de valeurs que `float32`, moins de chiffres), et l'on garde une copie `float32` des poids. Un modèle d'un milliard de paramètres pèse 2 Go en `bfloat16`, mais l'entraînement avec Adam garde aussi gradients et deux moyennes (ch. 19) : environ 16 octets par paramètre. · **Faut-il quand même l'apprendre ?** Oui : ces ordres de grandeur décident si un modèle tient sur ton GPU (🧮 16.8). · *Source :* [PyTorch, « Automatic Mixed Precision »](https://docs.pytorch.org/docs/2.11/amp.html).

## Les pièges classiques ⚠️ (récapitulatif)

<details>
<summary>Le tableau des quatorze pièges (≈ 3 min)</summary>

| Piège | Exemple | Ce qu'il faut faire |
|---|---|---|
| compter les couches avec l'entrée | « un MLP 50-20-5 a trois couches de poids » | compter les couches de neurones qui calculent : deux matrices de poids, deux couches |
| oublier les biais dans le compte des paramètres | 100-50-10 : « 5 500 paramètres » | $P = \sum_\ell (n_{\ell-1} n_\ell + n_\ell)$ : 5 560 ; vérifier avec `count_parameters` ou `sum(p.numel() for p in model.parameters())` |
| appeler « rétroaction » la passe arrière | « la rétropropagation crée une boucle de feedback » | la passe arrière parcourt le même DAG à l'envers ; une rétroaction est une boucle du graphe |
| confondre forme `(n, n_in)` et `(n_in, n)` | un batch rangé avec un exemple par colonne | une ligne par exemple, `W` en `(n_in, n_out)`, `Z = X @ W + b` |
| biais diffusé sur le mauvais axe | `b.reshape(-1, 1)` : silencieux quand le batch a `n_out` exemples | `b` de forme `(n_out,)` ; tester qu'un exemple seul et dans un batch donne la même sortie |
| poids PyTorch copiés sans transposer | `X @ layer.weight` : silencieux pour une couche carrée | `X @ layer.weight.T + layer.bias`, ou des formes toutes différentes dans les tests |
| initialiser tous les poids à la même valeur | `np.zeros((n_in, n_out))` ou `np.full(..., 0.05)` | des poids tirés au hasard, des biais nuls |
| prendre la variance pour l'écart-type | `rng.normal(0, 2 / n_in, ...)` pour He | `rng.normal(0, np.sqrt(2 / n_in), ...)` : `normal` attend un écart-type |
| une échelle fixe quelle que soit la largeur | $\pm 0{,}05$ pour une couche de 4 000 entrées comme pour une de 10 | une variance en $1/n_{in}$ (LeCun, Glorot, He) |
| He pour tanh, Glorot pour un réseau ReLU profond | 20 couches ReLU en Glorot : variance divisée par 2 à chaque couche (environ $10^{-6}$ à la fin) | He pour ReLU, Glorot (ou LeCun) pour tanh ; mesurer l'écart-type par couche |
| croire que PyTorch initialise en He | « `nn.Linear` utilise `kaiming_uniform_`, donc He » | son défaut est $\mathcal{U}(\pm 1/\sqrt{n_{in}})$ ; appeler `nn.init.kaiming_normal_` pour He |
| fixer une graine **dans** la fonction d'initialisation | `np.random.default_rng(0)` dans `init_weights` : toutes les couches carrées identiques | recevoir un générateur `rng` en argument, et le partager entre les couches (🛠️ 16.21) |
| nourrir un réseau de données brutes | pixels entre 0 et 255 : la première couche sature ou explose | standardiser les entrées (ch. 12), ou régler l'échelle sur les données (LSUV) |
| chronométrer un calcul GPU sans synchroniser | `perf_counter()` autour de `model(x)` sur CUDA : quelques microsecondes | `torch.cuda.synchronize()` avant de lire l'heure |

</details>

## Liens avec les autres chapitres 🔗

- **0A et 0B** : le broadcasting du biais, `np.random.default_rng`, les fonctions récursives ; le produit matriciel et ses formes, l'exponentielle de la profondeur ($g^L$).
- **Ch. 2 et 5** : les lois uniforme et normale, la variance, les densités ; le gradient numérique avec lequel 🔮 16.19 entraîne des neurones jumeaux.
- **Ch. 10, 12 et 13** : le neurone, le biais et les conventions de PyTorch ; la standardisation que supposent les règles d'initialisation ; un arbre de décision, DAG dont chaque nœud sauf la racine a un seul parent (🔁 16.R2).
- **Ch. 1 et 15** : le `MLPClassifier` de scikit-learn et ses attributs appris `coefs_` et `intercepts_`.
- **Ch. 17 et 18** : les fonctions d'activation, leur saturation et leurs neurones morts ; la rétropropagation, qui reprend le cache de `mlp_forward` et parcourt un graphe de calcul dans l'ordre topologique inverse.
- **Ch. 19 à 22, bonus B3** : les optimiseurs, `nn.Linear` et `nn.init`, la batchnorm, les connexions résiduelles, les RNN déroulés en DAG, le bloc feed-forward d'un Transformer.

## Guide de lecture et de travail

**Lecture.** Toute la fiche est lue par tous les parcours ; les sections marquées ⏩ sont celles qu'exercent les exercices du **parcours rapide** (le §16.3 en est absent : ses exercices sont facultatifs). Réponds à chaque ✋ avant de déplier sa réponse, regarde l'animation du §16.4 avant sa formule, et refais les mini-exemples sur papier.

**Travail.** Les exercices papier viennent avant le code : ✏️ 16.1 à 16.3 avant `count_parameters` et `dense_forward`, ∂ 16.7 avant `init_weights`. Dans le notebook, écris et teste chaque fonction de `mylearn.nn.layers` avant de passer à la suivante : `mlp_forward` s'appuie sur `dense_forward`, `init_mlp` sur `init_weights`. Parcours rapide : les quiz Q1 à Q4 et Q8 à Q10, les trois rappels, ✏️ 16.1 à 16.3, 🧮 16.8, 🗣️ 16.9, puis 16.12, 16.13, 16.14 et 16.17 dans le notebook, et les quatre questions d'entretien (`docs/PARCOURS.md`).

## Pour aller plus loin

Glorot et Bengio pour les histogrammes couche par couche, He et coll. pour ReLU, LeCun et coll. pour les conseils pratiques, Mishkin et Matas pour LSUV : liens dans l'encadré replié.

<details>
<summary>📚 Pour aller plus loin — lectures (≈ 1 min)</summary>

- X. Glorot et Y. Bengio, [« Understanding the difficulty of training deep feedforward neural networks »](https://proceedings.mlr.press/v9/glorot10a.html), AISTATS 2010 : l'article qui a montré le rôle de l'initialisation dans les réseaux profonds, avec ses histogrammes d'activations couche par couche ; la lecture de 📄 16.10.
- K. He, X. Zhang, S. Ren et J. Sun, [« Delving Deep into Rectifiers »](https://arxiv.org/abs/1502.01852), ICCV 2015 : l'initialisation de He pour ReLU (sa section 2.2 refait le calcul de variance de cette fiche, pour la passe avant et la passe arrière).
- Y. LeCun, L. Bottou, G. Orr et K.-R. Müller, [« Efficient BackProp »](https://leon.bottou.org/papers/lecun-98x), dans *Neural Networks: Tricks of the Trade*, Springer, 1998 : des conseils pratiques toujours valables (normaliser les entrées, choisir l'échelle des poids selon le fan-in).
- D. Mishkin et J. Matas, [« All you need is a good init »](https://arxiv.org/abs/1511.06422), ICLR 2016 : l'initialisation LSUV, réglée sur les données.
- I. Goodfellow, Y. Bengio et A. Courville, [*Deep Learning*](https://www.deeplearningbook.org/), MIT Press, 2016 (en ligne, gratuit), chapitre 6 (réseaux feed-forward, graphes de calcul) et section 8.4 (stratégies d'initialisation).

</details>

<details>
<summary>📖 Si tu lis Glassner — chapitre 16 (vol. 1, p. 655-671)</summary>

**Correspondance.** Les sections 16.1 à 16.4.1 de la fiche portent les numéros du livre. Le §16.4 de la fiche réunit le §16.4 du livre (les poids sur les arêtes, figures 16.2 à 16.4, p. 664-667) et la passe avant en matrices, que le livre ne fait pas ; le §16.5 (diagnostic des activations), les encadrés 🧮 et le récapitulatif des pièges n'existent que dans la fiche. Le livre est court et sans formule : il dessine les graphes de gauche à droite et de bas en haut (figure 16.1, p. 658-661), compare l'usine et ses convoyeurs (p. 659), prend l'effet Larsen pour la rétroaction, compare le synchrone à une horloge de parquet et l'asynchrone à une conversation par SMS (p. 662-663), illustre les horodatages par un nœud qui additionne trois entrées (p. 663), et présente les lois uniforme et normale aux figures 16.5 et 16.6 (p. 667-670), puis les six méthodes nommées (p. 670). Le §16.3 de la fiche résume en 150 mots ses p. 661-664.

**Le livre, corrigé.** Les trois encadrés de la fiche d'origine, résumés ; le texte complet est dans `annexes/errata_livre.md#ch16`.

> ⚠️ **Le livre, corrigé — une densité n'est pas une probabilité** — Figure 16.6 : la légende parle de « probabilités » presque nulles en $\pm 0{,}05$, et la figure 16.5 dessine un plateau dont la hauteur « importe peu » ; ce sont des densités, de hauteurs $1/(2a)$ et $1/(\sigma\sqrt{2\pi})$, et la courbe du livre correspond à un écart-type d'environ $0{,}05/3$ (⚠️ du §16.4.1, 🎨 16.15).

> ⚠️ **Le livre, corrigé — l'influence de l'initialisation ne s'efface pas toujours** — p. 668 : vrai d'un petit réseau peu profond, faux d'un réseau profond (Glorot et Bengio, 2010) ; le livre note lui-même qu'on emploie rarement ces lois telles quelles (p. 669), sans donner la raison des règles nommées (⚠️ du §16.4.1, §16.5, 📄 16.10).

> ⚠️ **Le livre, corrigé — « en essayer quelques-unes »** — p. 670 : le choix suit l'activation (He pour ReLU, Glorot pour tanh), puis se vérifie en mesurant les activations couche par couche ; essayer d'autres méthodes ne vient qu'après (⚠️ du §16.4.1).

**Coquilles et renvois.** Voir `annexes/errata_livre.md#ch16`.

</details>
