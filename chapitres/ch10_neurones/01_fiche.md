# 10 · Neurones — fiche de cours

> **Ce que tu sauras faire.** Calculer à la main ce que répond un neurone, lire sa frontière de décision (une droite, un plan, un hyperplan), dire pourquoi un neurone seul ne calcule pas XOR et comment une couche de plus y parvient, écrire toi-même la règle d'apprentissage du perceptron et la vérifier contre scikit-learn, et passer d'un schéma de réseau à une matrice de poids sans te tromper de convention.

| | |
|---|---|
| **Livre** | vol. 1, ch. 10 « Neurons », p. 375-392 (§10.1 à §10.4) ; annexe repliée en fin de fiche |
| **Temps total estimé** | ≈ 12 h : la fiche ≈ 45 min (ses ✋ et ses mini-exemples compris), exercices ≈ 10 h, 19 flashcards ≈ 0,6 h ; lecture d'origine facultative (annexe en fin de fiche) |
| **Prérequis** | 0A (classes Python, docstrings au format NumPy, doctest, pytest) · 0B (produit scalaire, norme, droites, produit de matrices) · ch. 3 (matrice de confusion, accuracy) · ch. 5 (dérivée, descente de gradient) · ch. 7 (frontière de décision, centroïde le plus proche, un-contre-tous et un-contre-un) · ch. 8 (découpage entraînement et test, validation) · ch. 9 (pénalité L2 sur les poids) |
| **Fichiers du chapitre** | `02_exercices.md` (quiz, rappels, papier, réflexion, entretien) · `03_notebook.ipynb` · `04_indices.md` · `05_solutions.md` et `05_solutions.ipynb` · `06_mes_reponses.md` · `flashcards.csv` |
| **mylearn** | `perceptron.py` : `sign_step` et `add_bias_column` (10.12), `neuron_forward` (10.14), la classe `Perceptron` (10.21) ; elle se combine avec `multiclass.py` (ch. 7) en 10.24. Les chapitres de réseaux (16 à 18) partent de ce neurone |

## Feuille de route

**Objectif en une phrase :** comprendre qu'un neurone est une somme pondérée suivie d'une décision, donc une frontière droite, et le programmer, avec la règle qui apprend ses poids. **Temps :** ≈ 12 h, soit 5 séances de 2 h 30 ; parcours rapide ≈ 6 h.

1. ☐ **Lis** §10.1 à §10.3 → quiz Q1, Q2, Q4 → oral 🗣️ 10.8.
2. ☐ **Lis** §10.3.1, puis « À l'entrée : le biais » (§10.3.3) → **notebook 10.12** (10 min : ton premier ✅) → quiz Q5, Q6, rappels R2 et R3 → papier ✏️ 10.1, 10.3, ∂ 10.4, ✏️ 10.6.
3. ☐ **Lis** §10.3.2 et §10.3.3 → quiz Q7 à Q9, rappel R1 → papier ✏️ 10.2, 10.5, 🧮 10.9, ⚖️ 10.10.
4. ☐ **Notebook**, partie A (10.13 à 10.16 : un neurone, puis un petit réseau, câblés à la main), partie B (10.17 à 10.21 : apprendre, avec scikit-learn puis avec ta classe `Perceptron`), partie C (10.22 à 10.25 : déboguer, mesurer, combiner, et le défi « Mark I »).
5. ☐ **Partie 0** du notebook (en fin de notebook) : reporte tes réponses courtes, puis compare avec `05_solutions.md`.
6. ☐ **Entretien** 10.E1 à 10.E4 à voix haute, puis les **flashcards** (10 min par jour jusqu'au ch. 11).

Si tu bloques : règle des 15 minutes, puis `04_indices.md`, un niveau à la fois. La preuve guidée ∂ 10.7, la lecture 📄 10.11, le quiz Q3 et les encadrés repliés (« Pour la culture », « Pour aller plus loin ») sont facultatifs.

<details>
<summary>Quel exercice pour quelle section (tableau de correspondance)</summary>

| Section | Quiz 🧠 et rappels 🔁 | Papier ✏️ ∂ et réflexion | Notebook | Entretien 💼 |
|---|---|---|---|---|
| 10.1 Pourquoi ce chapitre | Q1 | | | |
| 10.2 Les vrais neurones | Q2, Q3 (facultatif) | 10.8, 10.9 | | E4 |
| 10.3 Les neurones artificiels | Q4 | 10.8, 10.9, 10.10 | | E4 |
| 10.3.1 Le perceptron | Q5, Q6, R2, R3 | 10.1, 10.3, 10.4, 10.6, 10.11 (facultatif) | 10.12, 10.17, 10.18, 10.21, 10.22 | E1 |
| 10.3.2 L'histoire du perceptron | Q7 | 10.4, 10.5, 10.7 (facultatif), 10.10 | 10.13, 10.16, 10.19, 10.21, 10.23, 10.24, 10.25 | E1 |
| 10.3.3 Les neurones modernes | Q8, Q9, R1 | 10.1, 10.2, 10.5 | 10.12, 10.14, 10.15, 10.16, 10.20, 10.22, 10.24 | E2, E3 |

</details>

<details>
<summary>Lire les formules</summary>

$x_j$ est la $j$-ième entrée d'un neurone, $w_j$ son poids, $b$ le biais ; en gras, les vecteurs $\mathbf{x} = (x_1, \dots, x_p)$ et $\mathbf{w}$ ($p$ entrées : les $p$ features d'un exemple, la lettre du ch. 9), avec le produit scalaire $\mathbf{w}\cdot\mathbf{x} = \sum_j w_j x_j$ (0B). $z = \mathbf{w}\cdot\mathbf{x} + b$ est la **somme pondérée** (on dit aussi pré-activation), $f$ la fonction d'activation, $a = f(z)$ la sortie. Les labels d'un perceptron valent $y_i \in \lbrace-1, +1\rbrace$ ; $\eta$ (« êta ») est le learning rate (*pas d'apprentissage*), `eta0` dans le code. $\lVert \mathbf{x} \rVert$ est la norme euclidienne, $R$ la plus grande norme des exemples et $\gamma$ (« gamma ») la marge. Pour une couche, $\mathbf{X}$ est la matrice d'un batch (une ligne par exemple) et $\mathbf{W}$ la matrice des poids.

</details>

## Objectifs d'apprentissage

À la fin du chapitre, tu sais :
- **décrire** le fonctionnement simplifié d'un neurone biologique, et ce que le neurone artificiel en garde ou en jette ;
- **calculer** à la main la sortie d'un perceptron et d'un neurone moderne (poids, biais, activation), avec et sans l'astuce du biais ;
- **trouver** des poids pour les portes logiques, et **démontrer** qu'un perceptron seul ne peut pas calculer XOR ;
- **implémenter** la règle d'apprentissage du perceptron et la **vérifier** contre scikit-learn ;
- **lire** un schéma de réseau (poids implicites, conventions de nommage) et le **traduire** en matrice de poids, dans la convention de mylearn et dans celle de PyTorch ;
- **situer** le perceptron dans l'histoire : McCulloch et Pitts, le Mark I, Minsky et Papert, la rétropropagation.

> 🎯 **Où tu vas t'en servir**
> - **Mini-projet :** le MP2 n'en a pas besoin ; ton `neuron_forward` devient la couche `Linear` du mini-framework du MP4 (ch. 16 à 20), et l'examen de la partie II te fait dérouler une epoch du perceptron à la main (CP2.8).
> - **Entretien :** « qu'est-ce qu'un perceptron, et quelle est sa limite ? » (💼 10.E1), « à quoi sert le biais ? » (10.E2), « pourquoi plus de seuil dans les réseaux modernes ? » (10.E3).
> - **Métier :** copier des poids d'une bibliothèque à l'autre, lire le schéma d'un article : la convention des poids (transposer ou pas) est une erreur classique, et silencieuse.
> - **Ce que tu sauras montrer :** `mylearn.perceptron`, un perceptron écrit à la main dont les poids sont exactement ceux de scikit-learn, et un défi « Mark I » réussi à 95 % sur des chiffres manuscrits.
> - **Si tu n'as que 20 minutes ce soir :** ✏️ 10.1, 🔨 10.12, les dix premières flashcards.

## L'essentiel en 10 lignes

1. Un neurone biologique reçoit des messages chimiques, les transforme en petits signaux électriques positifs ou négatifs, les **additionne** sur un court intervalle et ne **décharge** que si le total dépasse un **seuil**.
2. Le neurone artificiel n'en garde que ce squelette : une somme pondérée, puis une décision. C'est une caricature, d'où le nom plus neutre d'**unité** que préfèrent beaucoup d'auteurs.
3. 1943 : McCulloch et Pitts montrent que des réseaux de neurones formels peuvent réaliser des expressions logiques. 1957 : Rosenblatt propose le **perceptron**, dont les poids s'**apprennent** à partir d'exemples.
4. Le perceptron calcule $z = \sum_j w_j x_j$ et sort $+1$ si $z > 0$, $-1$ sinon (ou 1 et 0, selon les versions).
5. Géométriquement, il coupe l'espace des entrées par un hyperplan : il ne peut séparer que des classes **linéairement séparables**. AND l'est, **XOR** ne l'est pas.
6. Sa règle d'apprentissage corrige les poids après chaque erreur : $\mathbf{w} \leftarrow \mathbf{w} + \eta \cdot y \cdot \mathbf{x}$. Sur des données séparables avec une marge $\gamma$, elle s'arrête après au plus $(R/\gamma)^2$ corrections ; sinon, elle ne s'arrête jamais.
7. 1969 : Minsky et Papert démontrent les limites des perceptrons à une seule couche de poids appris ; l'intérêt et les crédits s'effondrent (l'histoire réelle est plus nuancée). 1986 : la **rétropropagation** entraîne des réseaux à plusieurs couches, qui calculent XOR sans peine.
8. Le neurone moderne ajoute un **biais** $b$ (la frontière ne passe plus forcément par l'origine) et remplace le seuil par une **fonction d'activation** : $a = f(\mathbf{w}\cdot\mathbf{x} + b)$.
9. **Astuce du biais** : avec $\tilde{\mathbf{x}} = (1, \mathbf{x})$ et $\tilde{\mathbf{w}} = (b, \mathbf{w})$, on a $z = \tilde{\mathbf{w}}\cdot\tilde{\mathbf{x}}$ : le biais devient le poids d'une entrée constante.
10. Sur les schémas, poids et biais sont **implicites**. On nomme un poids par ses deux neurones (AD : de A vers D ; certains auteurs écrivent DA). En code, une couche est une matrice : $\mathbf{Z} = \mathbf{X}\mathbf{W} + \mathbf{b}$ dans mylearn, `x @ weight.T + bias` dans PyTorch.

![La carte du chapitre : à gauche un neurone biologique très simplifié (dendrites, corps cellulaire, axone, terminaisons) ; à droite un perceptron à quatre entrées, chacune multipliée par son poids, une somme, puis un seuil qui répond +1 ou −1](figures/neurone.png)

*À regarder : le même plan de part et d'autre, des signaux qui arrivent, une somme, un seuil ; tout le reste de la biologie a disparu à droite.*

## 10.1 · Pourquoi ce chapitre ?

Un réseau de neurones profond assemble des milliers, voire des millions, de petites unités de calcul bâties sur le même modèle, les **neurones artificiels**, reliées par des poids qui se comptent parfois en milliards. Comprendre une seule de ces unités, ce qu'elle calcule, ce qu'elle ne peut pas calculer et comment elle apprend, c'est comprendre la brique de tout ce qui suit.

Beaucoup de méthodes s'en passent très bien : le k-means du ch. 7, la régression linéaire par moindres carrés du ch. 9 ou les arbres de décision du ch. 13 calculent leur résultat par une formule ou par un algorithme dédié, sans aucun neurone (le centroïde le plus proche du ch. 7 aussi, même si sa décision est celle d'un neurone à seuil : rappel R2). Les neurones deviennent indispensables quand on veut apprendre des fonctions très générales à partir de données brutes (images, sons, textes) : ce sont les réseaux des ch. 16 à 20 et de la suite du workbook.

## 10.2 · Les vrais neurones ⏩

Le **neurone** est la cellule nerveuse spécialisée dans le traitement de l'information. La plupart des neurones sont bâtis sur le même plan (figure (a) de la carte du chapitre) : des **dendrites** ramifiées qui reçoivent les messages, un **corps cellulaire** qui contient le noyau, un long prolongement, l'**axone**, qui transporte la réponse, et des **terminaisons** qui la transmettent aux neurones suivants. Le traitement suit quatre étapes :
1. un neurone voisin libère des molécules, les **neurotransmetteurs**, qui se fixent un court instant sur des **récepteurs** du neurone ;
2. chaque fixation provoque un petit signal électrique, **positif** (il pousse vers la décharge : on dit excitateur) ou **négatif** (il la freine : inhibiteur) ;
3. le corps cellulaire fait le bilan des signaux reçus dans une courte fenêtre de temps : il les **additionne** et compare le total à un **seuil** ;
4. si le total dépasse le seuil, le neurone émet une impulsion électrique qui parcourt l'axone (c'est la **décharge** : tout ou rien, sans demi-mesure), et ses terminaisons libèrent à leur tour des neurotransmetteurs vers d'autres neurones.

Deux neurones sont dits **connectés** quand l'un peut recevoir les neurotransmetteurs de l'autre. En général, ils ne se touchent pas : dans une synapse chimique, la plus courante, un espace de quelques dizaines de nanomètres, la fente synaptique, les sépare. Le schéma de câblage complet d'un cerveau s'appelle le **connectome** ; il diffère d'une personne à l'autre et se modifie avec l'expérience. Le machine learning de ce workbook ne cherche pas à le copier : il conçoit des architectures pour des tâches bien définies, et elles y réussissent très bien.

<details>
<summary>📚 Pour la culture — connectomes, émulation du cerveau et ordres de grandeur (≈ 4 min)</summary>

**Connectome et cognition incarnée.** Certains chercheurs voient dans le connectome une clé de la pensée et de l'identité, au même titre que les neurones. Une autre école, celle de la **cognition incarnée**, juge qu'on ne comprendra pas l'intelligence en étudiant un cerveau isolé : elle se construirait dans l'interaction d'un corps, de ses sens et de son environnement. Une voie plus directe consisterait à **émuler** un cerveau : reproduire en machine un très grand nombre de neurones simplifiés et attendre qu'un comportement intelligent apparaisse. Les projets de ce genre, sur des puces spécialisées ou des supercalculateurs, n'ont rien produit qui ressemble à de l'intelligence.

> 🧮 **Rappel maths — ordres de grandeur** — Un cerveau humain adulte compte environ **86 milliards** de neurones (Azevedo et coll., 2009 : $86{,}1 \pm 8{,}1$ milliards, dont 69 dans le cervelet et 16 dans le cortex). Le nombre de **synapses**, les points de connexion, n'est connu qu'à un facteur 5 près : de $1 \times 10^{14}$ à $5 \times 10^{14}$, soit de l'ordre de **mille à plusieurs milliers de connexions par neurone**. Le tout consomme environ **20 W**. Le ver *C. elegans* a 302 neurones, la mouche du vinaigre environ 140 000. Tu t'en serviras pour comparer un cerveau et un grand modèle de langage (🧮 10.9) : un nombre de **paramètres** et un nombre de **synapses** ne mesurent pas la même chose.

> 🕰️ **Mise à jour (2026) — connectomes et émulation du cerveau** — **En 2018 :** le connectome était une idée de recherche, et les tentatives d'émulation (les puces SpiNNaker, une puce d'IBM de 2014) n'avaient pas produit d'intelligence. · **Aujourd'hui :** le premier connectome complet du cerveau d'un insecte adulte, la mouche du vinaigre, a été publié en 2024 par le consortium FlyWire : 139 255 neurones et environ 54,5 millions de synapses. Un modèle simplifié construit à partir de ce seul câblage (Shiu et coll., 2024) a prédit des circuits sensorimoteurs, ensuite testés chez la mouche. En 2025, le projet MICrONS a cartographié un millimètre cube de cortex visuel de souris : plus de 200 000 cellules et plus de 500 millions de connexions. Côté matériel « neuromorphique », Intel a présenté en avril 2024 Hala Point (1 152 puces Loihi 2, 1,15 milliard de neurones artificiels, 2 600 W au maximum), l'université technique de Dresde a mis en service en 2025 un supercalculateur de 35 000 puces SpiNNaker2, et l'université du Zhejiang a annoncé en août 2025 Darwin Monkey, plus de 2 milliards de neurones. Ces machines exécutent des réseaux **impulsionnels** (*spiking neural networks*), plus proches de la biologie et très économes, mais qui restent une niche : aucune n'a produit d'intelligence générale, et les grands modèles de langage sont faits des neurones très simplifiés de ce chapitre. · **Faut-il quand même l'apprendre ?** Non, c'est de la culture générale ; elle évite, en entretien, de confondre réseau de neurones et cerveau (💼 10.E4). · *Sources :* [S. Dorkenwald et coll., *Nature* 634, 2024](https://doi.org/10.1038/s41586-024-07558-y) ; [P. K. Shiu et coll., *Nature* 634, 2024](https://doi.org/10.1038/s41586-024-07763-9) ; [NIH, MICrONS, avril 2025](https://www.nih.gov/news-events/news-releases/scientists-map-unprecedented-detail-connections-visual-perception-mouse-brain) ; [Intel, Hala Point, avril 2024](https://www.edge-ai-vision.com/2024/04/intel-builds-worlds-largest-neuromorphic-system-to-enable-more-sustainable-ai/) ; [université technique de Dresde, SpiNNcloud, avril 2025](https://tu-dresden.de/ing/der-bereich/news/milestone-for-energy-efficient-ai-systems-tud-launches-spinncloud-supercomputer) ; [université du Zhejiang, Darwin Monkey, 2025](https://www.zju.edu.cn/english/2025/0910/c19573a3079424/page.htm).

</details>

## 10.3 · Les neurones artificiels ⏩

Un neurone artificiel est au vrai neurone ce qu'un plan de métro est à la ville : les stations et les lignes qui les relient y sont, les rues, les distances et les immeubles ont disparu. Il garde l'idée centrale, **additionner des signaux pondérés puis décider**, et laisse de côté la chimie des neurotransmetteurs, la forme des dendrites, le moment précis de chaque impulsion, la croissance et la disparition des connexions… Son « apprentissage » n'a qu'un lointain rapport avec le renforcement des synapses : c'est une mise à jour de nombres, calculée par un algorithme.

Le mot « neurone » entretient pourtant un malentendu : on passe vite de « réseau de neurones » à « cerveau artificiel », puis à des machines qui penseraient ou voudraient quelque chose. Pour l'éviter, beaucoup d'auteurs parlent plutôt d'**unités** (*units*). L'usage a gardé les mots de la biologie, et ce workbook aussi, en les prenant pour ce qu'ils sont : une métaphore.

> ⚠️ **Piège classique — « Inspiré du cerveau » ne veut pas dire « fonctionne comme le cerveau »** — L'inspiration biologique a donné l'idée de départ, en 1943 et en 1957. Ce qui fait marcher les réseaux actuels vient surtout d'ailleurs : la rétropropagation, les grandes quantités de données, les GPU, des architectures comme l'attention. Même les convolutions, inspirées du cortex visuel, n'en gardent que l'idée de petits champs récepteurs locaux. Et savoir si le cerveau apprend par un mécanisme proche de la rétropropagation reste une question ouverte en neurosciences.

### 10.3.1 · Le perceptron ⏩

**1943 : le neurone formel.** W. McCulloch, neurophysiologiste, et W. Pitts, jeune logicien, proposent une abstraction mathématique du neurone : des entrées binaires (0 ou 1), une somme, un seuil, une sortie binaire. Leur article établit que des réseaux de tels neurones peuvent réaliser toute expression logique satisfaisant certaines conditions. Or les machines calculent avec de la logique : biologie, logique et calcul se rejoignent pour la première fois dans un même modèle. Ces neurones ne **s'entraînent** pas : poids et seuils sont fixés à la main.

**1957 : le perceptron.** F. Rosenblatt propose un modèle de neurone dont les **poids** sont des nombres réels qui s'ajustent à partir d'exemples. Avec $p$ entrées réelles $x_1, \dots, x_p$ et autant de poids $w_1, \dots, w_p$, le perceptron calcule la **somme pondérée** puis la compare à 0 (figure (b) de la carte du chapitre).

> ✋ **Arrête-toi — une sortie de tête** — Trois entrées $\mathbf{x} = (1, 0, 2)$ et des poids $\mathbf{w} = (0{,}5 ;\ -1 ;\ 0{,}25)$ : que vaut la somme pondérée, et que répond le perceptron ? Et pour $\mathbf{x} = (0, 1, 4)$, où la somme tombe pile sur le seuil : que devrait-il répondre, d'après toi ? (la convention vient juste après)
> Écris ta réponse avant de lire la suite.
>
> <details><summary>Réponse</summary>
>
> $z = 0{,}5 + 0 + 0{,}5 = 1 > 0$, donc $+1$. Puis $z = 0 - 1 + 1 = 0$ : pas strictement positif, donc $-1$.
> Une somme exactement nulle tombe du côté $-1$ : c'est la convention qui suit.
>
> </details>

$$z = \sum_{j=1}^{p} w_j x_j = \mathbf{w}\cdot\mathbf{x}, \qquad \hat{y} = \begin{cases} +1 & \text{si } z > 0 \cr -1 & \text{sinon.} \end{cases}$$

Attention à la convention : une somme **exactement nulle** donne $-1$. Certaines versions sortent 1 et 0 au lieu de $+1$ et $-1$ ; c'est la même décision, codée autrement. La fonction qui transforme $z$ en $\pm 1$ s'appelle ici `sign_step` (ce n'est pas `np.sign`, qui renvoie 0 en 0).

**La géométrie d'un perceptron.** Les entrées pour lesquelles $z = 0$ forment une droite dans le plan (deux entrées), un plan dans l'espace (trois entrées), un **hyperplan** en général : c'est la **frontière de décision**. D'un côté, $z > 0$ et le perceptron répond $+1$ ; de l'autre, il répond $-1$. Le vecteur $\mathbf{w}$ est perpendiculaire à la frontière et pointe vers le côté $+1$. Un perceptron est donc un **classifieur linéaire**, exactement comme le centroïde le plus proche à deux classes du ch. 7 (rappel R2).

> ✋ **Arrête-toi — quelle porte ?** — Deux entrées qui valent 0 ou 1, un neurone qui sort 1 si $x_1 + x_2 - 1{,}5 > 0$ et 0 sinon (poids $(1, 1)$, biais $-1{,}5$). Quelle porte logique calcule-t-il ?
> Écris ta réponse avant de lire la suite.
>
> <details><summary>Réponse</summary>
>
> AND : la somme $x_1 + x_2$ vaut 0, 1, 1 ou 2, et seule l'entrée $(1, 1)$ dépasse 1,5.
> La droite $x_1 + x_2 = 1{,}5$ isole le coin $(1, 1)$ : c'est la figure (a) qui suit.
>
> </details>

![La porte AND, séparée par une droite, et la porte XOR, qu'aucune droite ne sépare](figures/portes.png)

*À regarder : en (b), les deux points bleus sont sur une diagonale, les deux orange sur l'autre ; chacune des trois droites essayées laisse une couleur des deux côtés.*

> 🧮 **Rappel maths — séparabilité linéaire**
>
> **L'idée.** Deux classes sont séparables par un neurone seul quand une droite (un hyperplan, en dimension plus grande) les laisse chacune d'un côté.
>
> **La formule.** Deux classes sont **linéairement séparables** s'il existe $\mathbf{w}$ et $b$ tels que $\mathbf{w}\cdot\mathbf x_i + b > 0$ pour toute une classe et $< 0$ pour toute l'autre. Un perceptron ne peut classer parfaitement que des données linéairement séparables.
>
> **Sur un exemple.** Les **portes logiques** à deux entrées 0 ou 1. AND est séparable (le ✋ ci-dessus) ; OR, NOT et NAND le sont aussi (✏️ 10.3). **XOR** (« ou exclusif » : 1 si exactement une entrée vaut 1) ne l'est pas : ses deux points de sortie 1, $(0, 1)$ et $(1, 0)$, sont aux coins opposés du carré, et aucune droite ne sépare deux diagonales qui se croisent. Tu le démontreras en ∂ 10.4, de deux façons.

**Comment le perceptron apprend.** Rosenblatt ne fixe pas les poids à la main : il part de poids nuls et les **corrige** à chaque erreur. L'animation montre l'idée avant la formule : quand un point est mal classé, on ajoute à $\mathbf{w}$ le vecteur de ce point, multiplié par son label, et la frontière **tourne** vers lui.

> ✋ **Arrête-toi — une correction** — Poids nuls, biais nul, $\eta = 1$. Le premier exemple est $\mathbf{x} = (2, 1)$, de label $y = -1$. Est-il mal classé ? Si oui, que deviennent $\mathbf{w}$ et $b$ après la correction ?
> Écris ta réponse avant de lire la suite.
>
> <details><summary>Réponse</summary>
>
> Oui : $z = 0$, donc $y z = 0 \le 0$ ; une somme nulle compte comme une erreur. Correction : $\mathbf{w} = (0, 0) - (2, 1) = (-2, -1)$ et $b = 0 - 1 = -1$.
> Sur ce même exemple, $z$ vaut maintenant $-4 - 1 - 1 = -6$ : bien classé.
>
> </details>

![Le perceptron apprend sur douze points, mise à jour par mise à jour : un point mal classé est entouré, son vecteur, multiplié par son label, s'ajoute aux poids (à droite, dans le plan des poids), et la frontière tourne vers lui ; après 13 mises à jour, l'epoch 6 se passe sans erreur](figures/anim_perceptron.gif)

*Regarde, sur chaque image d'erreur, la flèche verte à droite (le point raté, multiplié par son label) s'ajouter au vecteur des poids ; sur l'image suivante, la frontière a pivoté du côté du point entouré, jusqu'à ce qu'une epoch entière passe sans erreur. — [version fixe](figures/anim_perceptron.png) · [pas à pas](figures/anim_perceptron_pas.png) · à ton rythme dans le notebook (cellule 🎞️)*

> 🧮 **Rappel maths — la règle d'apprentissage du perceptron**
>
> **L'idée.** On ne touche aux poids que sur une erreur, et on les pousse du côté du label de l'exemple raté.
>
> **La formule.** Labels $y \in \lbrace-1, +1\rbrace$, départ $\mathbf{w} = \mathbf{0}$, $b = 0$, exemples parcourus un par un. Un exemple $(\mathbf x_i, y_i)$ est **mal classé** quand $y_i(\mathbf{w}\cdot\mathbf x_i + b) \le 0$, **somme nulle comprise** ; alors, et seulement alors :
> $$\mathbf{w} \leftarrow \mathbf{w} + \eta \cdot y_i \cdot \mathbf x_i, \qquad b \leftarrow b + \eta \cdot y_i.$$
> Un passage complet sur les exemples est une **epoch** (ch. 8). On s'arrête après une epoch sans aucune correction, ou après un nombre maximal d'epochs.
>
> **Sur un exemple.** C'est le ✋ qui précède : sur l'exemple corrigé, $y z$ passe de 0 à 6, soit $0 + \eta(\lVert \mathbf{x} \rVert^2 + 1)$. C'est général : une correction augmente toujours $y_i z_i$ sur l'exemple corrigé (sans garantie pour les autres). Dans `mylearn`, c'est ta classe `Perceptron` (10.21) ; c'est aussi une descente de sous-gradient stochastique (ch. 5) sur la loss $\max(0, -y z)$, que scikit-learn implémente ainsi (`Perceptron` équivaut à `SGDClassifier(loss="perceptron", eta0=1, learning_rate="constant", penalty=None)`).

### 10.3.2 · L'histoire du perceptron ⏩

Après des simulations sur ordinateur, Rosenblatt fait construire une machine dédiée, le **Mark I Perceptron**, présentée en public en 1960. De la taille d'une armoire, elle lit une image par **400 cellules photoélectriques** disposées en carré de **20 × 20**. Ses poids sont des **potentiomètres** (des résistances réglables par un bouton) que des **moteurs électriques** tournent pour apprendre. Sur le papier, le succès était assuré pour les bons problèmes : si deux familles d'images sont séparables par un hyperplan, la règle finit par trouver une frontière qui les sépare (le théorème de convergence, plus bas).

La suite tient en trois temps. D'abord, la plupart des problèmes intéressants ne sont pas linéairement séparables, et personne ne sait étendre la méthode. Ensuite, en 1969, *Perceptrons*, l'ouvrage de M. Minsky et S. Papert, démontre que ces limites tiennent à la **structure** du perceptron : des questions simples lui échappent, comme la parité du nombre de pixels allumés (XOR en est le cas à deux entrées) ou la connexité d'une figure. L'intérêt et les crédits s'effondrent. Enfin, en 1986, Rumelhart, Hinton et Williams montrent comment entraîner des réseaux à plusieurs couches, qui font sans difficulté ce qu'une unité isolée ne peut pas faire : un réseau à deux couches calcule XOR (✏️ 10.5, 🔨 10.16).

![Chronologie : du neurone formel de 1943 au deep learning](figures/chronologie.png)

*À regarder : la bande grise de 1969 à 1986, les dix-sept ans où les perceptrons passent de mode, entre deux idées : apprendre une couche, puis apprendre plusieurs couches.*

<details>
<summary>📚 Pour la culture — le Mark I de plus près, les hivers de l'IA et l'histoire nuancée (≈ 4 min)</summary>

**La démonstration de 1958.** En juillet 1958, la Marine américaine présente à la presse un IBM 704 qui apprend, en une cinquantaine d'essais, à distinguer des cartes marquées à gauche de cartes marquées à droite ; le *New York Times* rapporte qu'on attend de cet « embryon » d'ordinateur qu'il puisse un jour marcher, parler, voir, écrire, se reproduire et avoir conscience de son existence (⚖️ 10.10).

**Le Mark I de plus près.** Construit au Cornell Aeronautical Laboratory, à Buffalo, il avait trois étages : les 400 photocellules étaient reliées **au hasard**, par des connexions fixes, à 512 unités d'« association », et seules les connexions de ces unités vers les 8 unités de réponse s'apprenaient, par les potentiomètres motorisés. C'est l'ancêtre des modèles à features aléatoires (9.30).

**Les hivers de l'IA.** En 1973, au Royaume-Uni, le rapport Lighthill juge sévèrement l'ensemble de l'IA, dont les crédits publics sont alors fortement réduits. Une promesse excessive, une déception, des financements coupés : le mécanisme se répétera dans les années 1980.

> 🕰️ **Mise à jour (2026) — l'histoire du perceptron** — **En 2018 :** le récit courant disait que l'ouvrage de Minsky et Papert avait fermé la porte aux perceptrons, puis qu'« environ quinze ans » plus tard (dix-sept, en fait) on avait trouvé comment entraîner plusieurs couches. · **Aujourd'hui :** les historiens nuancent ce récit, devenu « l'histoire officielle ». M. Olazaran (1996) montre que les arguments de *Perceptrons* circulaient dès le milieu des années 1960 : l'ouvrage a **consolidé** un abandon déjà engagé plutôt qu'il ne l'a provoqué. Les causes étaient multiples : l'absence de méthode pour entraîner plusieurs couches, la concurrence pour les crédits avec l'IA symbolique ; la mort accidentelle de Rosenblatt, en 1971, a ensuite privé le domaine de son principal défenseur. Minsky et Papert ne démontraient rien sur les réseaux à plusieurs couches : leur pessimisme sur ces réseaux était un jugement intuitif. Enfin, la rétropropagation n'est pas née en 1986 : la différentiation automatique en mode inverse remonte à S. Linnainmaa (1970) ; P. Werbos en a esquissé l'usage pour les réseaux dans sa thèse de 1974, puis l'a décrit en 1982 ; l'article de Rumelhart, Hinton et Williams l'a rendue célèbre en montrant ce que les couches cachées apprennent. · **Faut-il quand même l'apprendre ?** Oui : la version nuancée sert en entretien et dans les débats sur les « hivers » de l'IA (⚖️ 10.10). · *Sources :* [M. Olazaran, *Social Studies of Science* 26 (3), 1996](https://doi.org/10.1177/030631296026003005) ; [D. E. Rumelhart, G. E. Hinton et R. J. Williams, *Nature* 323, 1986](https://doi.org/10.1038/323533a0) ; [Cornell Chronicle, 2019](https://nbb.cornell.edu/news/professors-perceptron-paved-way-ai-60-years-too-soon).

</details>

**Quand la règle s'arrête-t-elle ?** Sur des données séparables, toujours, et d'autant plus vite que les classes sont bien écartées. Il faut pour cela deux nombres : $R$, la plus grande norme des exemples, et la **marge** $\gamma$, la distance du point le plus proche à une frontière qui sépare tout (figure ci-dessous).

> ✋ **Arrête-toi — une borne de tête** — Des exemples de norme au plus $R = 3$, séparés avec une marge $\gamma = 0{,}3$ : avec la borne $(R/\gamma)^2$, au plus combien de corrections ? Et si la marge est divisée par deux ?
> Écris ta réponse avant de lire la suite.
>
> <details><summary>Réponse</summary>
>
> $(3 / 0{,}3)^2 = 10^2 = 100$ corrections au plus ; avec $\gamma = 0{,}15$, $20^2 = 400$.
> La marge est au carré au dénominateur : la diviser par 2 multiplie la borne par 4.
>
> </details>

![La marge γ et le rayon R du théorème de convergence](figures/marge.png)

*À regarder : la bande entre les deux tirets, vide de tout point : plus elle est large face au cercle de rayon R, moins il faut de corrections.*

> 🧮 **Rappel maths — le théorème de convergence du perceptron (Novikoff, 1962)**
>
> **L'idée.** Une marge large garantit une convergence rapide ; sans marge, aucune garantie.
>
> **La formule.** Si $\lVert \mathbf x_i \rVert \le R$ pour tout $i$ et qu'un vecteur $\mathbf{u}$ de norme 1 sépare les classes avec une marge $\gamma > 0$ ($y_i \cdot \mathbf{u}\cdot\mathbf x_i \ge \gamma$ pour tout $i$), la règle sans biais, partie de $\mathbf{w} = \mathbf{0}$, fait **au plus $(R/\gamma)^2$ corrections**, quels que soient l'ordre des exemples, $\eta$, le nombre d'exemples et la dimension. Avec un biais, on applique le théorème aux vecteurs $(1, \mathbf x_i)$ de l'astuce du biais.
>
> **Sur un exemple.** C'est le ✋ qui précède. La borne décrit le **pire** cas : des données tirées au hasard en demandent bien moins (🔬 10.23). La preuve tient en trois lignes, repliée ci-dessous (∂ 10.7, facultatif, la refait pas à pas).

<details>
<summary>📚 Pour aller plus loin — la preuve de convergence en trois lignes (≈ 2 min)</summary>

Avec $\eta = 1$ : chaque correction fait croître $\mathbf{u}\cdot\mathbf{w}$ d'au moins $\gamma$, donc $\mathbf{u}\cdot\mathbf w_k \ge k\gamma$ après $k$ corrections ; elle fait croître $\lVert \mathbf{w} \rVert^2$ d'au plus $R^2$ (le terme croisé $2y \cdot \mathbf{w}\cdot\mathbf{x}$ est $\le 0$ puisque l'exemple était mal classé), donc $\lVert \mathbf w_k \rVert \le \sqrt{k} \cdot R$. Or $\mathbf{u}\cdot\mathbf w_k \le \lVert \mathbf w_k \rVert$ (Cauchy-Schwarz, $\mathbf{u}$ étant de norme 1) : $k\gamma \le \sqrt{k} \cdot R$, soit $k \le (R/\gamma)^2$. Un pas $\eta$ quelconque multiplie tous les poids par $\eta$ et ne change pas la borne.

</details>

**Et sur des données qui ne sont pas séparables ?** Aucune epoch n'est sans erreur, et l'algorithme tourne indéfiniment : la dernière correction peut toujours casser ce que les précédentes avaient réparé.

![La même règle sur douze points tirés autour des quatre coins d'un XOR : la frontière tourne d'une mise à jour à l'autre, et à droite les erreurs comptées à la fin de chaque epoch ne descendent jamais à zéro](figures/anim_perceptron_xor.gif)

*Regarde les barres de droite : quatre à sept erreurs à la fin de chaque epoch, jamais zéro, pendant que la frontière continue de tourner. — [version fixe](figures/anim_perceptron_xor.png) · [pas à pas](figures/anim_perceptron_xor_pas.png) · à ton rythme dans le notebook (cellule 🎞️)*

En pratique, quand les données ne sont pas séparables, ou que la marge est si petite que la convergence se fait attendre, on limite le nombre d'epochs et l'on fait la **moyenne** des poids successifs, ce qui donne un classifieur plus stable (le perceptron moyenné, 🏆 10.25).

![Le perceptron au travail sur douze points : les frontières successives, puis les erreurs par epoch](figures/apprentissage.png)

*À regarder : en (b), la courbe bleue tombe à 0 et y reste (séparable) ; la courbe orange, avec un seul label inversé, ne quitte jamais 2.*

### 10.3.3 · Les neurones modernes ⏩

Le neurone des réseaux actuels ne change que deux choses au perceptron, une à l'entrée et une à la sortie. On l'appelle encore parfois perceptron, le plus souvent neurone, ou unité.

> ✋ **Arrête-toi — sans biais** — Un neurone à deux entrées calcule $z = w_1 x_1 + w_2 x_2$, sans biais. Quels que soient ses poids, peut-il répondre $+1$ à l'entrée $(0, 0)$ ?
> Écris ta réponse avant de lire la suite.
>
> <details><summary>Réponse</summary>
>
> Non : en $(0, 0)$, $z = 0$, donc $-1$, pour tous les poids. L'origine est toujours sur la frontière.
> Il faut un nombre qui ne dépend pas des entrées pour déplacer la frontière : le biais.
>
> </details>

**À l'entrée : le biais.** Le neurone moderne ajoute à sa somme pondérée un paramètre qui lui est propre, son **biais** $b$ : $z = \mathbf{w}\cdot\mathbf{x} + b$. Contrairement aux entrées, le biais ne dépend pas des données ; il s'apprend comme les poids. Son rôle est géométrique : sans biais, la frontière $\mathbf{w}\cdot\mathbf{x} = 0$ passe toujours par l'origine ; le biais la **déplace**. Il joue aussi le rôle d'un seuil réglable : $\mathbf{w}\cdot\mathbf{x} + b > 0$ équivaut à $\mathbf{w}\cdot\mathbf{x} > -b$. C'est l'ordonnée à l'origine (*intercept*) de la régression du ch. 9, et, comme elle, il n'est en général pas pénalisé dans une régularisation L2 (rappel R1).

**À la sortie : la fonction d'activation.** Le test « $z > 0$ ? » est remplacé par une fonction $f$ quelconque, la **fonction d'activation**, qui transforme la somme en la sortie du neurone ; la figure en montre quatre, avec leurs dérivées.

![Quatre fonctions d'activation et leurs dérivées](figures/activations.png)

*À regarder : en (b), la dérivée du seuil est plate à zéro partout ; celles de la sigmoïde, de tanh et de ReLU ne le sont pas.*

$$a = f(\mathbf{w}\cdot\mathbf{x} + b).$$

Le seuil du perceptron n'en est qu'un cas particulier (la fonction échelon, *step function*). La raison du changement apparaît au ch. 18 : pour entraîner un réseau à plusieurs couches par descente de gradient (ch. 5), il faut savoir comment un petit changement d'un poids modifie la sortie, donc une activation **dérivable**. Or la dérivée du seuil est nulle partout (sauf en 0, où elle n'existe pas) : elle ne dit jamais dans quel sens corriger (💼 10.E3). La sigmoïde, tanh ou ReLU fournissent une pente utilisable. Autre raison : sans activation non linéaire, empiler des couches ne sert à rien, car une composée de fonctions affines reste affine (✏️ 10.5 h).

> 🕰️ **Mise à jour (2026) — les fonctions d'activation** — **En 2018 :** le seuil était déjà remplacé par d'autres fonctions, présentées au ch. 17. · **Aujourd'hui :** surtout **ReLU**, **GELU** (BERT, les GPT) ou **SiLU** (souvent dans une couche « SwiGLU », comme dans les modèles Llama), toutes dans `torch.nn` ; le seuil ne sert plus à entraîner par gradient, sauf avec des astuces de dérivée de substitution. · **Faut-il quand même l'apprendre ?** Oui : le perceptron reste la brique conceptuelle de tous les réseaux, et « pourquoi pas un seuil ? » est un classique d'entretien. · *Sources :* repliées ci-dessous.
>
> <details><summary>Les détails, et la source</summary>
>
> Les réseaux binarisés et les réseaux impulsionnels gardent une sortie en marche d'escalier, mais remplacent sa dérivée, pendant l'entraînement, par celle d'une fonction douce (*straight-through estimator*, gradient de substitution). Attention : `nn.Threshold` de PyTorch n'est pas le seuil du perceptron (il garde $z$ au-dessus du seuil, et remplace le reste par une valeur fixe). *Source :* [PyTorch, `torch.nn`, « Non-linear Activations »](https://docs.pytorch.org/docs/stable/nn.html#non-linear-activations-weighted-sum-nonlinearity).
>
> </details>

**Dessiner un neurone.** Les schémas de réseaux économisent l'encre, et il faut savoir les lire :
- les **poids sont implicites** : la multiplication de chaque entrée par son poids n'est presque jamais dessinée ; au mieux, le nom du poids est écrit sur la flèche. Une flèche entre deux neurones porte **toujours** un poids, même quand rien ne l'indique ;
- une petite **marche d'escalier** dans le neurone (la fonction échelon) rappelle qu'une fonction d'activation, quelle qu'elle soit, suit la somme ;
- l'**astuce du biais** (*bias trick*) traite le biais comme une entrée de plus : on ajoute une entrée constante égale à 1, dont le poids est $b$. Avec $\tilde{\mathbf{x}} = (1, x_1, \dots, x_p)$ et $\tilde{\mathbf{w}} = (b, w_1, \dots, w_p)$, on a $z = \tilde{\mathbf{w}}\cdot\tilde{\mathbf{x}}$. Pour un batch, cela revient à ajouter une colonne de 1 en tête de la matrice des données (`add_bias_column`, 10.12), comme la colonne de 1 des moindres carrés au ch. 9. La plupart des schémas, finalement, ne dessinent ni le biais ni les poids ;
- dans un réseau, chaque flèche relie la sortie d'un neurone à l'entrée d'un autre.

**Nommer les poids.** Pour parler d'un poids précis, on lui donne le nom de ses deux neurones. Dans la convention de ce chapitre, **AD** est le poids qui multiplie la sortie du neurone A avant qu'elle n'entre dans le neurone D : la source d'abord, la destination ensuite. Certains auteurs écrivent **DA**, la destination d'abord : c'est l'ordre des indices quand on écrit une couche $\mathbf{z} = \mathbf{W}\mathbf{x}$, avec une ligne de $\mathbf{W}$ par neurone, comme PyTorch. Quand tu lis un schéma ou un article, commence par repérer laquelle des deux conventions il suit.

> ✋ **Arrête-toi — la forme d'une couche** — Une couche de 3 neurones reçoit 4 entrées. Quelle est la forme de sa matrice de poids $\mathbf{W}$ dans mylearn (une ligne par entrée) ? Celle de `weight` dans PyTorch ? Combien de nombres ajustables en tout, biais compris ?
> Écris ta réponse avant de lire la suite.
>
> <details><summary>Réponse</summary>
>
> mylearn : $(4, 3)$ ; PyTorch : $(3, 4)$, la transposée. En tout $4 \times 3 + 3 = 15$ nombres, un biais par neurone.
> La matrice ne dit pas d'elle-même dans quel sens on l'a rangée : c'est la convention qui le dit.
>
> </details>

![Une couche de deux neurones : les noms des poids, la matrice W de mylearn et la matrice weight de PyTorch](figures/couche.png)

*À regarder : la case AD est en ligne A, colonne D à gauche, et en ligne D, colonne A à droite : la même matrice, transposée.*

> 🧮 **Rappel maths — d'un schéma à une matrice : une couche en une ligne**
>
> **L'idée.** Tous les neurones d'une couche lisent les mêmes entrées : on range leurs poids côte à côte, une colonne par neurone, et un seul produit de matrices calcule tout le batch.
>
> **La formule.** $n_{\text{out}}$ neurones qui reçoivent les mêmes $n_{\text{in}}$ entrées ont une matrice $\mathbf{W}$ de forme $(n_{\text{in}}, n_{\text{out}})$, dont l'élément $W_{jk}$ est le poids de l'entrée $j$ vers le neurone $k$, et un vecteur $\mathbf{b}$ de $n_{\text{out}}$ biais. Pour un batch $\mathbf{X}$ de forme $(n, n_{\text{in}})$, une ligne par exemple :
> $$\mathbf{Z} = \mathbf{X}\mathbf{W} + \mathbf{b}, \qquad \mathbf{A} = f(\mathbf{Z}),$$
> où $\mathbf{Z}$ a la forme $(n, n_{\text{out}})$ (le vecteur $\mathbf{b}$ est ajouté à chaque ligne par *broadcasting*, 0A).
>
> **Sur un exemple.** Un seul neurone, c'est le cas $n_{\text{out}} = 1$ : `neuron_forward(X, w, b)` calcule `f(X @ w + b)` (10.14). Avec les noms des poids, la ligne de $\mathbf{W}$ est la **source** et la colonne la **destination** : $W_{jk}$ est le poids « $jk$ », dans l'ordre AD. PyTorch range les mêmes poids dans l'autre sens.

> 🕰️ **Mise à jour (2026) — les conventions des bibliothèques** — **En 2018 :** les auteurs écrivaient AD ou DA, et le biais pouvait être traité comme une entrée de plus. · **Aujourd'hui :** `torch.nn.Linear(in_features, out_features)` stocke `weight` avec la forme `(out_features, in_features)`, la convention « DA », et calcule `x @ weight.T + bias` ; la couche `Dense` de Keras range son `kernel` en `(input_dim, units)` et calcule `x @ kernel + bias`, comme mylearn. Le biais reste un **vecteur séparé**. · **Faut-il quand même l'apprendre ?** Oui : copier des poids sans transposer est une erreur classique, et silencieuse quand la matrice est carrée (🔨 10.15). · *Sources :* [PyTorch, `torch.nn.Linear`](https://docs.pytorch.org/docs/stable/generated/torch.nn.Linear.html) ; [Keras, `Dense` layer](https://keras.io/api/layers/core_layers/dense/).

**En résumé.** Un neurone biologique additionne des signaux et décharge au-delà d'un seuil ; des neurones formels peuvent réaliser la logique, donc le calcul ; le neurone artificiel moderne pondère ses entrées, y ajoute un biais et passe le total dans une fonction d'activation ; reliés entre eux, ces neurones forment un réseau de neurones. Un neurone seul ne trace qu'une frontière linéaire, et sa règle d'apprentissage ne s'arrête que si une telle frontière existe.

## Les pièges classiques ⚠️ (récapitulatif)

| Piège | Exemple | Ce qu'il faut faire |
|---|---|---|
| utiliser `np.sign` comme seuil | « +1 ou −1, c'est la même chose » | `np.sign(0)` vaut 0 : la convention du perceptron donne −1 en 0 (`np.where(z > 0, 1.0, -1.0)`) |
| tester `y * z < 0` pour détecter une erreur | « z = 0 n'est pas une erreur » | `y * z <= 0` : partis de zéro, avec `< 0`, les poids ne bougent jamais |
| garder les labels 0 et 1 dans la règle | « le label 0 est la classe négative » | coder les labels en −1 et +1 : avec 0, les exemples de cette classe ne corrigent rien |
| oublier le biais | « les poids suffisent » | sans biais, la frontière passe par l'origine (AND devient impossible) |
| croire qu'un perceptron finit toujours par converger | « il suffit d'attendre » | seulement si les données sont linéairement séparables ; sinon limiter les epochs |
| oublier de standardiser les entrées | « le perceptron s'adapte » | une feature en grammes écrase les autres, et le biais, corrigé de ±η, rattrape mal : standardiser |
| copier une matrice de poids PyTorch dans `X @ W` | « une matrice de poids est une matrice de poids » | `weight` de PyTorch a la forme `(n_out, n_in)` : transposer |
| empiler des couches sans activation | « plus de couches, plus de puissance » | sans non-linéarité, plusieurs couches font une seule fonction affine |
| confondre réseau de neurones et cerveau | « ça marche comme le cerveau » | c'est une métaphore : l'unité ne garde que la somme et le seuil |

## Liens avec les autres chapitres 🔗

- **0A** : classes Python et convention `fit` / `predict` ; docstrings au format NumPy et doctest (🛠️ 10.20) ; pytest.
- **0B** : produit scalaire, norme, inégalité de Cauchy-Schwarz (∂ 10.7), équation d'une droite, produit de matrices.
- **Ch. 3** : la matrice de confusion, l'accuracy et le recall d'un classifieur binaire (rappel R3).
- **Ch. 5** : la descente de gradient, dont la règle du perceptron est un cas particulier, et la dérivée qui manque au seuil.
- **Ch. 7** : la frontière linéaire du centroïde le plus proche (rappel R2) ; un-contre-tous et un-contre-un, réutilisés avec des perceptrons (🔬 10.24).
- **Ch. 8** : découpage entraînement et test, validation, pour choisir le nombre d'epochs (🏆 10.25).
- **Ch. 9** : le biais est l'intercept, non pénalisé ; la régularisation L2 des poids (rappel R1) ; les features aléatoires (9.30), héritières du Mark I.
- **Ch. 13** : le SVM, classifieur linéaire de **marge maximale** (la marge $\gamma$ de 10.23), et les noyaux qui rendent XOR séparable en ajoutant des features (∂ 10.4).
- **Ch. 16 à 18** : réseaux de neurones à plusieurs couches, fonctions d'activation (ch. 17), rétropropagation (ch. 18).

## Guide de lecture et de travail

**Lecture.** Les sections marquées ⏩ sont celles du **parcours rapide** (§10.2, §10.3, §10.3.1, §10.3.2 et §10.3.3) ; les autres parcours lisent toute la fiche. Les encadrés repliés « Pour la culture » et « Pour aller plus loin » sont facultatifs. Refais chaque mini-exemple sur papier, et réponds à chaque ✋ avant de déplier sa réponse.

**Parcours rapide.** Les quiz (sauf Q3) et les trois rappels, les exercices papier 10.1 et 10.3, la preuve ∂ 10.4 et l'oral 10.8, puis, dans le notebook, `sign_step` et `add_bias_column` (10.12), la prédiction sur AND, OR et XOR (10.13), `neuron_forward` (10.14), le perceptron de scikit-learn (10.18), les courbes d'erreurs par epoch (10.19) et ta classe `Perceptron` (10.21), sans oublier les quatre questions d'entretien. Lis les corrigés de 10.2 et de 10.6, dont ces exercices ont besoin. **Parcours maths** et **parcours code** : la liste exacte est dans `docs/PARCOURS.md`.

## Pour aller plus loin

- F. Rosenblatt, [« The perceptron: a probabilistic model for information storage and organization in the brain »](https://doi.org/10.1037/h0042519), *Psychological Review* 65 (6), 386-408, 1958 : l'article fondateur, lisible sans mathématiques avancées (📄 10.11, facultatif).
- M. Minsky et S. Papert, *Perceptrons: An Introduction to Computational Geometry*, MIT Press, 1969 ; édition augmentée en 1988, avec un prologue et un épilogue où les auteurs répondent au renouveau des réseaux.
- M. Olazaran, [« A Sociological Study of the Official History of the Perceptrons Controversy »](https://doi.org/10.1177/030631296026003005), *Social Studies of Science*, 1996 : l'histoire nuancée de la controverse.
- H. Daumé III, [*A Course in Machine Learning*](http://ciml.info/), chapitre « The Perceptron » (accès libre) : la règle, la preuve de convergence, le perceptron moyenné et le perceptron voté, très clairement.
- Y. Freund et R. E. Schapire, [« Large margin classification using the perceptron algorithm »](https://doi.org/10.1023/A:1007662407062), *Machine Learning* 37, 277-296, 1999 : pourquoi moyenner les poids d'un perceptron le rend meilleur sur des données nouvelles (🏆 10.25).

<details>
<summary>📖 Si tu lis Glassner — chapitre 10 (vol. 1, p. 375-392)</summary>

**Correspondance.** Les sections 10.1 à 10.3.3 de la fiche portent les numéros du livre ; son §10.4 (« Summing Up ») est le paragraphe « En résumé ». Le chapitre (18 pages, huit figures, aucune formule) part du neurone biologique (§10.2, figure 10.1 : un croquis de neurone), décrit le perceptron (§10.3.1, figure 10.2 : la figure (b) de la carte du chapitre), raconte le Mark I, *Perceptrons* et la renaissance de 1986 (§10.3.2), puis le neurone moderne (§10.3.3) : le biais (figure 10.3), les poids implicites et l'astuce du biais (figures 10.4 à 10.6), un réseau (figure 10.7) et les poids nommés AD, BF d'un réseau de six neurones A à F (figure 10.8, reprise en 🔨 10.15). Il cite l'ouvrage de Rosenblatt de 1962. La règle d'apprentissage du perceptron, la séparabilité linéaire, la preuve pour XOR, le théorème de convergence, la forme matricielle d'une couche et les conventions des bibliothèques n'existent que dans la fiche ; le livre écrit seulement que la machine ajuste ses poids et que la théorie garantissait le succès pour les bons problèmes. Il y reviendra au ch. 11, où il présente l'entraînement du perceptron comme une « punition positive ».

**Le livre, corrigé.** Les deux encadrés de la fiche d'origine, résumés ; le texte complet est dans `annexes/errata_livre.md#ch10`.

> ⚠️ **Le livre, corrigé — « Deux psychiatres » : à moitié vrai** — §10.3.1 : le livre présente les auteurs de 1943 comme deux psychiatres férus de mathématiques. C'est juste pour Warren McCulloch, neurophysiologiste de formation médicale, alors professeur de psychiatrie ; Walter Pitts était un logicien autodidacte d'une vingtaine d'années, sans diplôme (section 10.3.1).

> ⚠️ **Le livre, corrigé — le Mark I de plus près, et deux références** — §10.3.2 : le Mark I a été construit au Cornell Aeronautical Laboratory, à Buffalo ; le livre laisse entendre que toutes ses connexions s'apprenaient, alors que seules celles des 512 unités d'association vers les 8 unités de réponse étaient apprises (« Pour la culture », section 10.3.2). Dans les références : l'article de 1986 est paru dans *Nature*, vol. 323, pages 533-536 (et non « vol. 223, no. 9 ») ; le premier auteur de *Perceptrons* est Marvin Minsky, pas « Martin ».

**Ce que le livre fait autrement.** Il annonce que le seuil est remplacé par d'autres fonctions, sans dire pourquoi (🕰️ des activations) ; il traite le biais comme une entrée de plus et nomme les poids source d'abord (🕰️ des conventions) ; il raconte l'histoire courte de *Perceptrons* (🕰️ de l'histoire) ; il évoque les connectomes et les puces neuromorphiques de 2014 (🕰️ des connectomes).

**Coquilles et renvois.** Voir `annexes/errata_livre.md#ch10`.

</details>
