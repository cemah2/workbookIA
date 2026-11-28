# 28 · Applications créatives — fiche de cours

> **Ce que tu sauras faire.** Garder un réseau déjà entraîné, le **geler**, et dériver par rapport à l'**image d'entrée** plutôt qu'aux poids : tu fais apparaître ce que cherche un filtre ou une couche d'un réseau ImageNet, avec des *hooks* PyTorch que tu réutiliseras pour expliquer un classifieur (bonus B6). Tu sais résumer un style par des **matrices de Gram**, écrire les trois losses du transfert de style, et choisir une stratégie de décodage d'un texte (température, top-k, top-p). Le deep dream, le transfert de style complet et le texte sur Verne forment un **atelier facultatif**, pour le plaisir de voir un réseau peindre.

| | |
|---|---|
| **Livre** | vol. 2, ch. 28 « Creative Applications », p. 1603-1647 (§28.1 à §28.5) ; annexe repliée en fin de fiche |
| **Temps total estimé** | ≈ 8,5 h : la fiche ≈ 35 min (ses ✋ et son animation compris), exercices ≈ 7,3 h, 18 flashcards ≈ 0,6 h ; atelier facultatif ≈ 8 h de plus ; lecture d'origine facultative (annexe en fin de fiche) ; parcours rapide ≈ 4,4 h |
| **Prérequis** | 0B (produit matriciel, transposée) · ch. 5 (descente de gradient) · ch. 6 (cross-entropy, perplexité) · ch. 12 (normalisation des entrées) · ch. 18 (règle de la chaîne sur des sommes indexées) · ch. 20 (autograd, `requires_grad`, optimiseurs) · ch. 21 (VGG16, cartes d'activation, montée de gradient sur un petit CNN) · ch. 22 (LSTM, température) · ch. 23 (modèles pré-entraînés de torchvision) ; pour l'atelier, ch. 24 (génération mot à mot sur Holmes) |
| **Fichiers du chapitre** | `02_exercices.md` (quiz, rappels, papier, réflexion, entretien) · `03_notebook.ipynb` · `04_indices.md` · `05_solutions.md` et `05_solutions.ipynb` · `06_mes_reponses.md` · `flashcards.csv` |
| **mylearn** | aucun module : la matrice de Gram et les losses tiennent en une ligne chacune ; tu les écris à la main (✏️ 28.2, 28.4) puis en PyTorch, vérifiées contre NumPy (📦 28.18) |

**Dans l'ordre 2026** : ce chapitre vient après B8 et prépare B6 par sa partie A (les *hooks* et le gradient par rapport à l'image, dont Grad-CAM se sert) ; le reste (deep dream, transfert de style, texte sur Verne) est un atelier facultatif, à faire après B6 et avant le checkpoint CP6.

## Feuille de route

**Objectif en une phrase :** dériver par rapport à l'image d'un réseau gelé pour voir ce qu'il a appris, et résumer un style par des statistiques de ses activations. **Temps :** ≈ 8,5 h ; parcours rapide ≈ 4,4 h ; l'atelier facultatif ≈ 8 h de plus.

1. ☐ **Notebook d'abord** : la mise en bouche (1 minute, rien à écrire : un bruit qui devient une photo peinte).
2. ☐ **Lis** §28.1 à §28.3 (réponds à chaque ✋ avant de déplier) → quiz Q1 à Q5, rappel R3 → ✏️ 28.1 → **notebook** partie A (28.11 à 28.15).
3. ☐ **Lis** §28.4 (regarde l'animation) → quiz Q6 à Q9, rappels R1 et R2 → ✏️ 28.2, 28.4, ∂ 28.3, 28.5, 🧮 28.6, 🗣️ 28.8, ⚖️ 28.9, 📄 28.10 → **notebook** 📦 28.18 (début de la partie C).
4. ☐ **Lis** §28.5 et §28.6 → quiz Q10 → 🧮 28.7 → **notebook** la manipulation du décodage (début de la partie D), puis la **partie 0** en fin de notebook : reporte tes réponses courtes.
5. ☐ **Entretien** 28.E1 à 28.E4 à voix haute, une minute chacune, puis les **flashcards** (10 min par jour jusqu'au checkpoint).
6. ☐ **Atelier facultatif**, quand tu veux : les parties B à D du notebook (deep dream, transfert de style complet et son défi, texte sur Verne), avec les deux annexes repliées « Pour aller plus loin ».

Si tu bloques : 15 minutes, puis `04_indices.md`. Les encadrés repliés et les exercices *facultatifs* se sautent sans dommage.

<details>
<summary>Quel exercice pour quelle section (tableau de correspondance)</summary>

| Section | Quiz 🧠 et rappels 🔁 | Papier ✏️ ∂ 🧮 et réflexion | Notebook | Entretien 💼 |
|---|---|---|---|---|
| 28.1 Pourquoi ce chapitre | Q1 | | | E4 |
| 28.2 et 28.2.1 Visualiser, choisir un réseau | Q1, R3 | 28.1 | 28.11 | E1 |
| 28.2.2 Visualiser un filtre | Q2 | | 28.12, 28.13, 28.15 | E1 |
| 28.2.3 Visualiser une couche | Q3 | | 28.14, 28.15 | E1 |
| 28.3 Le deep dream | Q4, Q5 | | 28.16, 28.17 (atelier) | E4 |
| 28.4 et 28.4.2 Le transfert de style, vue d'ensemble | Q6, R1, R2 | 28.9, 28.10 | 28.23 (atelier) | E2 |
| 28.4.1 Le style dans une matrice | Q7 | 28.2, 28.3, 28.10 | 28.18 | E2 |
| 28.4.3 et 28.4.4 Les losses de contenu et de style | Q8, Q9 | 28.1, 28.4, 28.5 | 28.19, 28.22 (atelier) | E2 |
| 28.4.5 Réaliser le transfert | Q9 | 28.4, 28.6 | 28.20, 28.21, 28.23, 28.24, 28.26, 28.29 (atelier) | |
| 28.4.6 Discussion | Q7 | 28.3, 28.8, 28.9 | 28.24, 28.25 (atelier) | E4 |
| 28.5 Générer du texte mot à mot | Q10 | 28.7 | manipulation du décodage ; 28.27, 28.28 (atelier) | E3 |
| 28.6 La génération d'images aujourd'hui | | 28.9 | 28.26 (atelier) | E4 |

</details>

## Objectifs d'apprentissage

À la fin de ce chapitre, tu sais :
1. **Extraire** les activations de plusieurs couches d'un CNN pré-entraîné avec des *hooks*, et **prévoir** leurs formes.
2. **Visualiser** un filtre ou une couche par montée de gradient sur l'image d'entrée, et **régulariser** cette visualisation.
3. **Expliquer** ce que le deep dream change à la visualisation, et pourquoi il fait surgir des yeux et des chiens.
4. **Calculer** une matrice de Gram et les losses de contenu, de style et de variation totale, et **dériver** le gradient de la loss de style.
5. **Décrire** un transfert de style neuronal et la façon d'en régler les poids ; dans l'atelier, le **réaliser** sous contrainte de CPU.
6. **Comparer** les stratégies de décodage d'un texte (glouton, température, top-k, top-p).
7. **Discuter** du droit d'auteur, du domaine public et du crédit dû aux œuvres utilisées ou produites.

> 🎯 **Où tu vas t'en servir**
> - **Mini-projet :** le bonus B6 accroche tes *hooks* de 📦 28.11 à un ResNet pour ses cartes Grad-CAM ; le MP6 et le projet final documentent leurs galeries d'images générées comme 🛠️ 28.26 (atelier) : sources, licences, réglages.
> - **Entretien :** « comment visualiser ce qu'a appris un CNN ? » (💼 28.E1), « pourquoi la matrice de Gram capture-t-elle le style ? » (28.E2), « quelles stratégies de décodage pour générer du texte ? » (28.E3), « pourquoi la diffusion a-t-elle remplacé tout cela ? » (28.E4).
> - **Métier :** regarder ce que regarde un classifieur d'images avant de le croire (« il a appris le filigrane »), et régler `temperature` et `top_p` d'une API de modèle de langue en sachant ce qu'ils coupent.
> - **Ce que tu sauras montrer :** un extracteur d'activations par *hooks* testé et la galerie de ce que cherchent les filtres d'un réseau ImageNet ; avec l'atelier, ton transfert de style, documenté comme une galerie publiable.
> - **Si tu n'as que 20 minutes ce soir :** ✏️ 28.2, 🔮 28.12, les dix premières flashcards.

## L'essentiel en 10 lignes

1. Tout le chapitre repose sur une idée : un réseau pré-entraîné **gelé** sert d'instrument de mesure, et l'on modifie les **pixels** de l'image d'entrée par descente ou montée de gradient ; les poids ne bougent jamais.
2. Les **hooks** de PyTorch récupèrent en une passe les activations de plusieurs couches, sans modifier le réseau.
3. **Visualiser un filtre** : partir d'un bruit et faire monter la moyenne des carrés de sa carte d'activation, $a(\mathbf{x})$, par $\mathbf{x} \leftarrow \mathbf{x} + \eta\,\nabla_{\mathbf{x}}\, a(\mathbf{x})$ ; pour une **couche**, on additionne ses filtres.
4. Les premières couches répondent à des traits et des textures fines ; les couches profondes, à des motifs plus grands et à des parties d'objets : la hiérarchie du ch. 21, rendue visible.
5. Le **deep dream** part d'une **photo** et fait monter plusieurs couches à la fois : le réseau amplifie ce qu'il croit voir, l'écho de ses données d'entraînement (des yeux, des chiens).
6. Le **transfert de style** cherche une image $\mathbf{x}$ qui a le contenu d'une photo $\mathbf{c}$ et le style d'un tableau $\mathbf{s}$ : il **minimise** $L = \alpha L_c + \beta L_s + \lambda L_{TV}$.
7. Le style se résume par la **matrice de Gram** de chaque couche, $G = \frac{1}{CHW} F F^\top$ : $G_{ij}$ mesure à quel point les filtres $i$ et $j$ s'activent **ensemble**, quelle que soit la position.
8. La loss de contenu compare des activations à une couche profonde ; la loss de style, des matrices de Gram à plusieurs couches ; la **variation totale** lisse ; les poids se règlent en regardant la valeur de chaque terme.
9. Pour le texte, le mot le plus probable à chaque pas (le **glouton**) tourne en boucle : on **échantillonne** avec une température, un top-k ou un top-p.
10. Ces techniques d'images sont historiques (la **diffusion** les a remplacées), mais le gradient par rapport à l'entrée sert toujours à expliquer un réseau, et les losses perceptuelles à entraîner des générateurs.

![Montée de gradient sur l'image d'entrée d'un réseau gelé : l'image passe dans le réseau, l'activation d'un filtre en sort, et la rétropropagation revient jusqu'aux pixels, seuls mis à jour](figures/montee_gradient.png)

*À regarder : la carte du chapitre. La flèche orange revient jusqu'à l'image, jamais aux poids ; visualisation, deep dream et transfert de style ne diffèrent que par ce qu'on met dans la case de droite.*

> 📐 **Conventions de la fiche** — L'image générée (celle que l'on optimise) est $\mathbf{x}$, l'image de contenu $\mathbf{c}$, la référence de style $\mathbf{s}$. À la couche $\ell$, l'activation $A^\ell$ a $C_\ell$ canaux (un par filtre) de $H_\ell \times W_\ell$ ; $F^\ell \in \mathbb{R}^{C_\ell \times H_\ell W_\ell}$ est la même activation, chaque carte mise à plat en une ligne. On omet l'indice $\ell$ quand une seule couche est en jeu. « Bloc 3, conv 1 » est la première convolution du troisième bloc de VGG16 (`block3_conv1` dans Keras, `features[10]` dans torchvision). $\lVert M \rVert_F$ est la norme de Frobenius (encadré 🧮 du §28.4.4).

---

## 28.1 · Pourquoi ce chapitre ?

Un réseau entraîné est une **fonction dérivable de son entrée** : on peut s'en servir comme d'un critère à optimiser. Les mêmes calculs servent à comprendre un réseau (que détecte ce filtre ?), à le tromper (les exemples adversariaux du ch. 21), à l'expliquer (Grad-CAM, bonus B6) et à mesurer la ressemblance entre deux images (les losses perceptuelles, encore utilisées partout). Ce chapitre en tire aussi des jeux, le deep dream et le transfert de style, qui ont marqué 2015 ; la diffusion les a remplacés, d'où leur place dans un atelier facultatif.

## 28.2 · Visualiser les filtres

Au ch. 21, tu as visualisé les filtres d'un petit CNN par montée de gradient. On reprend la méthode sur un grand réseau, entraîné sur ImageNet.

### 28.2.1 · Choisir un réseau ⏩

Le réseau classique de ces expériences est **VGG16** (K. Simonyan et A. Zisserman, 2014), déjà rencontré au ch. 21 : cinq blocs de convolutions 3 × 3 (padding 1, la taille est gardée), de 2, 2, 3, 3 et 3 convolutions, à 64, 128, 256, 512 et 512 filtres ; chaque bloc se termine par un max-pooling 2 × 2 de stride 2, qui divise le côté par 2. Pour une entrée de 224 × 224 × 3, la première convolution sort 64 cartes de 224 × 224, la dernière 512 cartes de 14 × 14. Il a été entraîné sur ImageNet-1k : environ **1,28 million** d'images de 1 000 classes. Les couches denses de la fin ne servent pas ici : on regarde les activations, pas les prédictions. N'importe quel CNN entraîné ferait l'affaire ; le notebook prend, en mode rapide, **SqueezeNet 1.1** (F. Iandola et coll., 2016), 1,2 million de paramètres et 5 Mo de poids, entraîné sur la même base.

Pour récupérer les activations de plusieurs couches en une seule passe, PyTorch offre un mécanisme précis : les *hooks*.

> 🧮 **Rappel outil — les *hooks* de PyTorch** — Un *hook* est une fonction que l'on accroche à un module et que PyTorch appelle à chaque passe avant : `handle = module.register_forward_hook(fn)`, où `fn(module, inputs, output)` reçoit la sortie du module. Pour enregistrer plusieurs couches : un dictionnaire `acts = {}`, et pour chaque couche `layer.register_forward_hook(lambda m, i, o, name=name: acts.__setitem__(name, o))` ; après `model(x)`, `acts["block3_conv1"]` contient le tenseur, **avec** son graphe de calcul (pas de `detach()` si l'on veut rétropropager). `handle.remove()` décroche le hook : oublier de le faire en relançant une cellule empile les hooks. Deux pièges : les ReLU de torchvision sont créées avec `inplace=True`, et la sortie d'une convolution peut alors être écrasée par la ReLU qui suit (accrocher le hook à la ReLU, ou désactiver `inplace`) ; et une passe complète calcule aussi les couches inutiles, qu'on évite en coupant le réseau après la dernière couche utile, `model.features[:k]`.

> ✋ **Arrête-toi — couper le réseau** — Tu ne veux que les activations de bloc 3, conv 1 de VGG16, c'est-à-dire `features[10]`. Quelle tranche `features[:k]` suffit à les calculer ?
> Écris ta réponse avant de lire la suite.
>
> <details><summary>Réponse</summary>
>
> `features[:11]` : les modules 0 à 10 inclus. Les modules suivants ne changent pas la sortie de `features[10]`, ils ne coûteraient que du temps de calcul.
>
> </details>

> 🕰️ **Mise à jour (2026) — charger un réseau pré-entraîné** — **En 2018 :** `keras.applications.VGG16(weights='imagenet')`. · **Aujourd'hui :** `torchvision.models.vgg16(weights="DEFAULT")` (l'argument `pretrained=True` est déprécié depuis torchvision 0.13) ; `weights.transforms()` donne le prétraitement attendu, dont la normalisation d'ImageNet. VGG16 (553 Mo, dont 90 % pour ses couches denses) est dépassé en classification, mais reste un réseau de losses perceptuelles, dont LPIPS. · **Faut-il quand même l'apprendre ?** Oui : charger des poids, retrouver leur prétraitement et geler le réseau sont les gestes de tout transfer learning (bonus B1). · *Source :* [documentation de torchvision](https://docs.pytorch.org/vision/0.26/models.html) ; R. Zhang et coll., CVPR 2018, [arXiv:1801.03924](https://arxiv.org/abs/1801.03924).

### 28.2.2 · Visualiser un filtre ⏩

On choisit un **filtre cible**, par exemple le filtre 17 de la première convolution du bloc 2. On part d'une image de bruit, on la passe dans le réseau, et l'on résume la réponse du filtre par un seul nombre, son **activation** : la moyenne de sa carte, ou mieux, la moyenne de ses carrés.

> ✋ **Arrête-toi — la moyenne ou les carrés ?** — Après une ReLU, une carte de quatre positions vaut $(0, 0, 0, 4)$, une autre $(1, 1, 1, 1)$. Laquelle a la plus grande moyenne ? Et la plus grande moyenne des carrés ?
> Écris ta réponse avant de lire la suite.
>
> <details><summary>Réponse</summary>
>
> Même moyenne (1 et 1) ; moyenne des carrés 4 contre 1. Le carré favorise quelques réponses très fortes plutôt que beaucoup de réponses moyennes.
>
> </details>

$$a(\mathbf{x}) = \frac{1}{HW}\sum_{h, w} A_{c, h, w}(\mathbf{x})^2 .$$

Plus le filtre trouve son motif à de nombreux endroits, et fortement, plus $a$ est grand. Après la ReLU, les activations sont déjà positives : le carré ne sert pas à les rendre positives, il change l'objectif (la moyenne simple marche aussi). On rétropropage alors **jusqu'aux pixels**, sans toucher aux poids, et l'on fait un pas de **montée de gradient** :
$$\mathbf{x} \leftarrow \mathbf{x} + \eta\, \nabla_{\mathbf{x}}\, a(\mathbf{x}).$$
Après quelques centaines de pas, l'image montre « ce que cherche » le filtre. Il y a bien une mise à jour à chaque pas, celle des **pixels** ; et comme un optimiseur minimise toujours, on écrit la montée comme la descente de $-a(\mathbf{x})$, en gardant le nom « loss » pour ce que l'optimiseur fait baisser.

> 🧮 **Rappel outil — dériver par rapport à une image en PyTorch** — L'image devient le paramètre : `x = torch.rand(1, 3, H, W, requires_grad=True)`, et l'optimiseur ne reçoit qu'elle, `torch.optim.Adam([x], lr=0.05)`. Le réseau est gelé (`for p in model.parameters(): p.requires_grad_(False)`) et en mode `model.eval()`. Pour une montée : `loss = -a`, puis `opt.zero_grad()`, `loss.backward()`, `opt.step()`. Deux détails comptent. (1) Le réseau attend des images **normalisées** comme pendant son entraînement : on optimise l'image en $[0, 1]$ et l'on normalise dans la passe avant, `model((x - mean) / std)`. (2) Les pixels restent dans la plage valide : après chaque pas, `with torch.no_grad(): x.clamp_(0, 1)`. Certains codes divisent aussi le gradient par sa moyenne quadratique, pour un pas indépendant de l'échelle de l'activation ; Adam le fait de lui-même, à sa façon.

Sans précaution, l'image obtenue est un bruit de haute fréquence, à peine lisible : le gradient trouve plus facilement des motifs de quelques pixels, que l'œil ne voit pas, qu'une forme cohérente. Les visualisations réussies **régularisent** : elles décalent l'image au hasard de quelques pixels à chaque pas (*jitter*), la floutent légèrement, pénalisent la variation totale (§28.4.5), ou travaillent à plusieurs échelles (des **octaves** : on optimise une petite image, on l'agrandit, et l'on continue). Tu mesures l'effet de chacune en 🔬 28.15.

> 🕰️ **Mise à jour (2026) — visualiser ce qu'un réseau a appris** — **En 2018 :** la montée de gradient brute, sur un bruit. · **Aujourd'hui :** les visualisations de référence combinent montée de gradient et régularisations soignées (transformations aléatoires, image paramétrée dans l'espace de Fourier, octaves). Pour **expliquer une décision**, on préfère les cartes d'attribution comme Grad-CAM (bonus B6) ; l'interprétabilité mécaniste cherche les circuits que forment les neurones. · **Faut-il quand même l'apprendre ?** Oui : c'est le premier outil pour regarder dans un CNN, et le même gradient sert aux exemples adversariaux et aux cartes de saillance. · *Source :* C. Olah, A. Mordvintsev, L. Schubert, « Feature Visualization », [Distill, 2017](https://distill.pub/2017/feature-visualization/).

### 28.2.3 · Visualiser une couche

Pour voir ce que cherche une couche entière, on additionne les activations de **tous** ses filtres, puis on fait la même montée de gradient. Sur VGG16, on obtient des rayures et des couleurs au bloc 1, des textures aux blocs 2 et 3, puis des cercles concentriques, des spirales, des morceaux de tubes au bloc 4, et des motifs plus organiques ensuite. Comme on part d'un bruit, chaque essai donne une image différente, mais du même genre (🎨 28.14). On peut aussi **pondérer** les filtres avant de les additionner, pour privilégier certains motifs ; un poids négatif cherche au contraire une image qui **éteint** le filtre.

## 28.3 · Le deep dream

Le **deep dream** (*inceptionism*, A. Mordvintsev, C. Olah et M. Tyka, Google, 2015 ; le nom vient du réseau utilisé, GoogLeNet, dit aussi Inception) change deux choses à la visualisation d'une couche : il part d'une **photo**, et il fait monter une somme **pondérée** des activations de **plusieurs** couches. Partout où la photo ressemble un peu à un motif qu'une de ces couches détecte, le gradient renforce la ressemblance : le réseau amplifie ce qu'il croit voir. Avec des couches précoces, la photo se couvre de traits et de textures ; avec des couches profondes, des yeux, des museaux, des pattes apparaissent dans les nuages. Pour ne rêver que dans une zone (le ciel, pas le visage), on multiplie le gradient par un **masque** avant la mise à jour.

Pourquoi tant d'yeux et de chiens ? Parce qu'un réseau ne rêve que de ce qu'il a appris : ImageNet-1k contient beaucoup d'animaux, et plus d'une centaine de ses 1 000 classes sont des races de chiens. Entraîné sur des radiographies, un réseau ferait surgir des côtes. Ce qu'un réseau voit dans une image dit autant sur ses données que sur l'image. Les octaves et le gradient normalisé de la version de Google sont dans l'annexe repliée en fin de fiche, avec l'atelier (📦 28.16).

## 28.4 · Le transfert de style ⏩

Le **transfert de style neuronal** (L. Gatys, A. Ecker et M. Bethge, 2015) part de deux images : une photo $\mathbf{c}$, dont on veut garder le **contenu**, et un tableau $\mathbf{s}$, la **référence de style**. Il fabrique une troisième image $\mathbf{x}$, l'**image générée**, qui montre la photo peinte « à la manière » du tableau. Ce n'est pas un mélange de pixels (la moyenne des deux images donnerait une superposition en transparence, comme la moyenne de deux chiffres MNIST au ch. 25) : on mélange des **représentations**, la structure d'une image et des statistiques de l'autre. Le style, ici, se limite à l'apparence : des couleurs, des textures, des formes de touches, et leur répartition sur la toile. Ces statistiques se lisent dans les activations d'un CNN, résumées par des matrices de Gram.

### 28.4.1 · Le style dans une matrice ⏩

On prend une couche de $C$ filtres et ses cartes de $H \times W$. Pour chaque **paire** de filtres $(i, j)$, on multiplie leurs cartes case par case et l'on additionne.

> ✋ **Arrête-toi — deux filtres qui ne se croisent pas** — Deux filtres, deux positions : le filtre 1 vaut $(2, 0)$, le filtre 2 vaut $(0, 2)$. Que vaut la somme des produits case par case de leurs deux cartes ?
> Écris ta réponse avant de lire la suite.
>
> <details><summary>Réponse</summary>
>
> 0 : $2 \times 0 + 0 \times 2$. Les deux filtres ne s'allument jamais au même endroit ; le coefficient n'est grand que s'ils s'activent fortement **ensemble**.
>
> </details>

Rangés dans un tableau $C \times C$, ces nombres forment la **matrice de Gram** de la couche. Avec les cartes mises à plat en lignes ($F \in \mathbb{R}^{C \times HW}$), c'est un simple produit matriciel, que l'on normalise :
$$G_{ij} = \frac{1}{CHW}\sum_{k=1}^{HW} F_{ik}\, F_{jk}, \qquad G = \frac{1}{CHW}\, F F^\top .$$
Exemple : deux filtres, deux positions, $F = \begin{pmatrix} 3 & 1 \\ 0 & 2 \end{pmatrix}$. Alors $F F^\top = \begin{pmatrix} 10 & 2 \\ 2 & 4 \end{pmatrix}$ et, avec $CHW = 4$, $G = \begin{pmatrix} 2{,}5 & 0{,}5 \\ 0{,}5 & 1 \end{pmatrix}$ : les filtres 1 et 2 ne s'activent ensemble qu'à la seconde position, d'où un petit $G_{12}$.

![Trois cartes d'activation, les mêmes avec les positions mélangées, et leur matrice de Gram commune](figures/gram.png)

*À regarder : les deux lignes de cartes n'ont rien de commun à l'œil, et pourtant une seule matrice de Gram ; le grand coefficient hors diagonale relie les filtres 1 et 3, qui s'allument aux mêmes endroits.*

Ce que la matrice de Gram **garde** : pour chaque filtre, l'énergie de ses activations (la diagonale $G_{ii}$, proportionnelle à la moyenne de ses carrés, **diagonale comprise** dans la matrice), et pour chaque paire, leur tendance à s'allumer ensemble. Ce qu'elle **oublie** : **où** cela se passe. La somme porte sur toutes les positions, et mélanger les positions (de la même façon pour tous les filtres) ne change rien (∂ 28.3). C'est ce qu'on attend d'une description du style : des coups de pinceau courts et colorés, partout sur la toile, quelle que soit la scène.

> 🧮 **Rappel maths — matrice de Gram, symétrie et taille** — Pour des vecteurs $\mathbf{f}_1, \dots, \mathbf{f}_C$ (les lignes de $F$), la matrice de Gram rassemble leurs produits scalaires, $(F F^\top)_{ij} = \mathbf{f}_i \cdot \mathbf{f}_j$. Elle est **symétrique** et sa diagonale est positive ou nulle ($\mathbf{f}_i \cdot \mathbf{f}_i = \lVert \mathbf{f}_i \rVert^2$). Sa taille, $C \times C$, ne dépend que du **nombre de filtres** : on compare les matrices de Gram d'une photo et d'un tableau de tailles différentes. Sans la division par $CHW$, un coefficient croît avec la taille des cartes, et la loss de style change d'échelle d'une couche à l'autre. En PyTorch : `F = A.reshape(C, H * W)` puis `G = F @ F.T / (C * H * W)`, ou `torch.einsum("chw,dhw->cd", A, A) / A.numel()` (📦 28.18).

### 28.4.2 · Vue d'ensemble ⏩

Comme pour la visualisation, on part d'un bruit (ou de la photo) et l'on modifie les pixels de $\mathbf{x}$ par gradient ; mais cette fois on **minimise**. Les cibles se calculent une fois pour toutes, avant la boucle : les activations de $\mathbf{c}$ aux couches de contenu, les matrices de Gram de $\mathbf{s}$ aux couches de style. À chaque pas, une seule image passe dans le réseau, $\mathbf{x}$, et l'on calcule
$$L(\mathbf{x}) = \alpha\, L_c(\mathbf{x}) + \beta\, L_s(\mathbf{x}) + \lambda\, L_{TV}(\mathbf{x}),$$
un compromis entre ressembler à la photo par le contenu, au tableau par le style, et rester lisse.

![Les trois images et les trois losses du transfert de style : la photo, le tableau et l'image générée passent dans le même réseau gelé ; on compare activations et matrices de Gram, et la rétropropagation revient aux pixels de l'image générée](figures/transfert_style.png)

*À regarder : trois images, un seul réseau gelé, et une seule image mise à jour, celle du bas.*

> ✋ **Arrête-toi — qui baisse le plus vite ?** — Avant de regarder l'animation : on part d'un bruit. Des trois termes, contenu, style et lissage, lequel devrait baisser le plus vite au début ?
> Écris ta réponse avant de lire la suite.
>
> <details><summary>Réponse</summary>
>
> Le style : imiter des statistiques (des couleurs, des textures, sans souci de leur place) demande peu de pas ; le contenu, qui impose chaque structure à sa place, descend lentement et reste loin de zéro.
>
> </details>

![Un transfert de style parti d'un bruit coloré : en 500 pas, l'image générée fait apparaître le temple de la photo, peint avec les bleus, les beiges et les traits de La Grande Vague d'Hokusai ; à droite, les trois termes de la loss, chacun divisé par sa valeur de départ, descendent : le style chute en une cinquantaine de pas, le lissage plus lentement, le contenu le moins](figures/anim_transfert_style.gif)

*Regarde le temple sortir du bruit vers le pas 100, puis se couvrir des traits de la vague, pendant que la courbe de style a déjà touché le fond. — [version fixe](figures/anim_transfert_style.png)*

Le réseau joue ici le rôle du discriminateur d'un GAN (ch. 27) : une fonction dérivable qui dit « à quel point l'image est bonne », et dont le gradient guide ce qu'on optimise. Mais il est **gelé** et fixé à l'avance, et ce qu'on optimise est une image, pas un générateur. Une loss calculée sur les activations d'un réseau pré-entraîné plutôt que sur les pixels s'appelle une **loss perceptuelle**.

### 28.4.3 · La loss de contenu

La loss de contenu compare, case par case, les activations de $\mathbf{x}$ et de $\mathbf{c}$ à une ou plusieurs couches $\mathcal{C}$, par des **carrés** de différences (des différences signées se compenseraient) :
$$L_c(\mathbf{x}) = \sum_{\ell \in \mathcal{C}} \bigl\lVert F^\ell(\mathbf{x}) - F^\ell(\mathbf{c}) \bigr\rVert^2 .$$
`F.mse_loss` de PyTorch en prend la **moyenne**, ce qui divise la loss par le nombre de valeurs (✏️ 28.4). Reconstruire la photo depuis un bruit avec la loss de contenu d'une seule couche montre ce que la couche retient : une couche précoce rend la photo presque au pixel près ; une couche profonde ne garde que la disposition et les formes. C'est pourquoi on prend le contenu sur une couche **profonde** (Gatys et coll. : `conv4_2` de VGG19) : elle fixe la structure et laisse les textures libres pour le style ; une couche précoce imposerait presque les pixels, et le style ne passerait qu'avec un poids $\beta$ énorme.

### 28.4.4 · La loss de style ⏩

On garde la matrice de Gram de la référence de style à chaque couche de style $\mathcal{S}$. À chaque pas, on calcule celles de $\mathbf{x}$ aux mêmes couches, et l'on additionne les écarts au carré, avec un poids $w_\ell$ par couche :
$$L_s(\mathbf{x}) = \sum_{\ell \in \mathcal{S}} w_\ell\, \bigl\lVert G^\ell(\mathbf{x}) - G^\ell(\mathbf{s}) \bigr\rVert_F^2 .$$
Le style d'une couche précoce donne des taches de couleur ; plus on additionne de couches profondes, plus les textures gagnent en échelle, chaque couche captant des motifs de la taille de son champ récepteur. Gatys et coll. prennent la première convolution de chacun des cinq blocs, avec $w_\ell = \frac{1}{5}$.

> 🧮 **Rappel maths — la norme de Frobenius et son gradient** — $\lVert M \rVert_F^2 = \sum_{i,j} M_{ij}^2$, la norme euclidienne de tous les coefficients mis bout à bout (c'est aussi $\operatorname{Tr}(M^\top M)$) : la loss de style est une somme de carrés. Pour $S$ symétrique, la règle de la chaîne sur des sommes indexées (ch. 18) donne $\frac{\partial}{\partial F}\lVert F F^\top - S \rVert_F^2 = 4\,(F F^\top - S)\, F$ (∂ 28.5). Le gradient est nul quand les matrices de Gram coïncident, et il est **proportionnel à $F$** : une couche entièrement éteinte ne reçoit aucun gradient de style. C'est pourquoi on part d'un bruit ou de la photo, qui allument beaucoup de filtres, plutôt que d'une image uniforme.

### 28.4.5 · Réaliser le transfert ⏩

Une troisième loss, la **variation totale**, atténue le bruit de pixel à pixel : pour une image d'un canal, elle additionne les carrés des écarts entre pixels voisins, horizontalement et verticalement,
$$L_{TV}(\mathbf{x}) = \sum_{i,j} (x_{i+1,j} - x_{i,j})^2 + (x_{i,j+1} - x_{i,j})^2 ,$$
chaque somme portant sur les paires qui existent (et sur les canaux d'une image couleur). Une image lisse a une petite variation totale ; un bruit de haute fréquence, une grande.

> ✋ **Arrête-toi — la variation d'un damier** — Une image d'un canal de 2 × 2 vaut $\begin{pmatrix} 0 & 1 \\ 1 & 0 \end{pmatrix}$. Que vaut sa variation totale ?
> Écris ta réponse avant de lire la suite.
>
> <details><summary>Réponse</summary>
>
> 4 : deux paires verticales et deux horizontales, chacune d'écart 1 au carré. Le damier est l'image la plus « agitée » possible à cette taille.
>
> </details>

**Les poids ne se recopient pas.** Le bon rapport $\alpha / \beta$ dépend de la normalisation des matrices de Gram, du nombre de couches, de la moyenne ou de la somme dans chaque loss, et de l'échelle des pixels : deux codes qui normalisent différemment diffèrent de plusieurs ordres de grandeur. Dire que le style a « 40 fois plus d'influence » parce que $\beta / \alpha = 40$ n'a donc pas de sens. Le bon réflexe : suivre, au début, la **valeur** de chaque terme pondéré, et les équilibrer (📈 28.20). Sur CPU, le coût est réel : chaque pas fait une passe avant et une rétropropagation complètes, et il en faut des centaines (🧮 28.6) ; le notebook travaille avec SqueezeNet sur des images de 128 à 192 pixels. Les autres réglages pratiques (taille de l'image, point de départ, optimiseur) et la question des tableaux encore protégés sont dans l'annexe repliée « le transfert de style en pratique ».

### 28.4.6 · Discussion ⏩

L'algorithme de Gatys a eu une descendance nombreuse (contrôle des couleurs, vidéo sans scintillement), mais il reste lent : des centaines de pas d'optimisation pour **chaque** image.

> 🕰️ **Mise à jour (2026) — le transfert de style rapide** — **En 2018 :** l'optimisation des pixels, image par image (Gatys). · **Aujourd'hui :** dès 2016, J. Johnson et coll. entraînent **une fois** un réseau qui applique **un** style en une passe avant, avec les mêmes losses perceptuelles ; en 2017, AdaIN (X. Huang, S. Belongie) traite **n'importe quel** style en temps réel, en alignant la **moyenne** et l'**écart-type** de chaque canal (🔬 28.25). · **Faut-il quand même l'apprendre ?** Oui : Gatys est la façon la plus simple de comprendre ce que mesurent les losses. · *Source :* J. Johnson et coll., [arXiv:1603.08155](https://arxiv.org/abs/1603.08155) ; X. Huang, S. Belongie, [arXiv:1703.06868](https://arxiv.org/abs/1703.06868).

**Pourquoi la matrice de Gram capture-t-elle le style ?** L'idée vient du modèle de **textures** de Gatys et coll. de la même année, qui prolonge les modèles de textures par statistiques résumées (J. Portilla et E. Simoncelli, 2000). Y. Li et coll. (2017) l'expliquent : égaler les matrices de Gram revient à minimiser une distance entre les **distributions** des features des deux images, une MMD (*maximum mean discrepancy*) à noyau polynomial du second degré, où chaque position de la carte est un échantillon. Le style est une distribution de features ; d'autres noyaux, ou le seul alignement des moyennes et des écarts-types des canaux, marchent aussi. Ce qu'on ignore encore, c'est pourquoi ces statistiques coïncident si bien avec ce que **nous** appelons un style.

## 28.5 · Générer du texte mot à mot

Un **modèle mot à mot** (par exemple deux couches de LSTM, ch. 22) reçoit une suite de mots (des indices, souvent passés dans un embedding, ch. 24) et rend une distribution de probabilité sur tout son vocabulaire, par une couche dense suivie d'une softmax. Il ne peut pas inventer de mot : il choisit parmi ceux qu'il connaît, et les mots rares se regroupent sous un token inconnu `<unk>`.

Choisir à chaque pas le mot **le plus probable** (le décodage **glouton**) est **déterministe** : un même début donne toujours la même suite, et en pratique cette suite tombe vite dans une boucle (« de la de la de la », ou une phrase entière qui revient). Pour des sorties variées, on **échantillonne** : on tire le mot suivant au hasard selon les probabilités du modèle, modifiées par l'un de ces trois réglages.

> 🧮 **Rappel maths — température, top-k et top-p** — Le modèle rend des logits $z_i$ ; la **température** $T$ les divise avant la softmax, $p_i = \frac{e^{z_i / T}}{\sum_j e^{z_j / T}}$ : $T < 1$ accentue les écarts (jusqu'au glouton quand $T \to 0$), $T > 1$ les aplatit (jusqu'à l'uniforme). Le **top-k** ne garde que les $k$ mots les plus probables, renormalise, puis tire. Le **top-p** (*nucleus sampling*, A. Holtzman et coll.) garde le plus petit ensemble des mots les plus probables dont la probabilité cumulée atteint $p$ : quand le modèle hésite, l'ensemble est grand ; quand il est sûr, il se réduit à un ou deux mots. La qualité d'un modèle se mesure, elle, sans décodage, par la **perplexité** $e^{L_{CE}}$ (ch. 6) : un modèle uniforme sur 10 000 mots a une perplexité de 10 000.

> ✋ **Arrête-toi — combien de mots pour le top-p ?** — Probabilités triées $(0{,}6 ; 0{,}25 ; 0{,}1 ; 0{,}05)$, top-p avec $p = 0{,}8$ : combien de mots restent candidats, et avec quelles probabilités après renormalisation ?
> Écris ta réponse avant de lire la suite.
>
> <details><summary>Réponse</summary>
>
> Deux : $0{,}6 + 0{,}25 = 0{,}85 \geq 0{,}8$ (le premier seul n'atteint pas 0,8). Renormalisés : $0{,}6 / 0{,}85 \approx 0{,}71$ et $0{,}25 / 0{,}85 \approx 0{,}29$.
>
> </details>

![La distribution du mot suivant à trois températures, et le top-p](figures/decodage.png)

*À regarder : mêmes logits, trois températures ; à $T = 2$ les mots rares remontent, et le top-p (barres grises écartées) coupe la queue avant de tirer.*

La manipulation du début de la partie D du notebook fait varier ces trois curseurs sur un vrai texte (*Le Tour du monde en quatre-vingts jours*) ; l'atelier entraîne un LSTM mot à mot sur ce roman (📦 28.27) et mesure les répétitions de chaque stratégie (🔬 28.28).

> 🕰️ **Mise à jour (2026) — générer du texte** — **En 2018 :** un LSTM mot à mot, et le mot le plus probable. · **Aujourd'hui :** les modèles de langue sont des **Transformers** (bonus B2 à B4), entraînés sur des milliers de milliards de tokens découpés en **sous-mots** (BPE : le mot inconnu disparaît). Pour un texte libre, on échantillonne avec une température et un top-p, car le glouton et la recherche en faisceau produisent des textes répétitifs ; pour une réponse unique, on règle la température près de 0. · **Faut-il quand même l'apprendre ?** Oui : ce sont les réglages `temperature`, `top_p` et `top_k` des API de modèle de langue. · *Source :* A. Holtzman et coll., ICLR 2020, [arXiv:1904.09751](https://arxiv.org/abs/1904.09751).

## 28.6 · La génération d'images aujourd'hui

> 🕰️ **Mise à jour (2026) — de Gatys à la diffusion** — **En 2018 :** le deep dream et le transfert de style comme outils de création. · **Aujourd'hui :** la génération d'images passe par les modèles de **diffusion** (bonus B5), le plus souvent latents (Stable Diffusion, FLUX) ; un style s'obtient par le texte, par **LoRA** (des matrices de rang faible ajoutées aux poids), par une image de référence (**IP-Adapter**), et l'on garde la structure d'une photo avec **ControlNet** (contours, profondeur, pose). · **Faut-il quand même l'apprendre ?** Oui : le gradient par rapport à l'entrée, les losses perceptuelles et les statistiques de features sont toujours là. · *Source :* R. Rombach et coll., [arXiv:2112.10752](https://arxiv.org/abs/2112.10752) ; L. Zhang et coll., [arXiv:2302.05543](https://arxiv.org/abs/2302.05543).

| | Deep dream | Transfert de style (Gatys) | Transfert rapide (Johnson, AdaIN) | Diffusion guidée |
|---|---|---|---|---|
| Ce qu'on optimise | les pixels d'une photo | les pixels d'une image | les poids d'un réseau, une fois | les poids d'un débruiteur, une fois |
| Coût par image | des centaines de pas | des centaines de pas | une passe avant | des dizaines de passes (moins après distillation) |
| Ce qu'on contrôle | les couches et leurs poids | une photo, un tableau, trois poids | une photo, un style | un texte, une image de référence, des contours |
| Ce qu'il faut | un CNN pré-entraîné | un CNN pré-entraîné | un CNN pré-entraîné et une base de photos | des centaines de millions d'images légendées |

> 🕰️ **Mise à jour (2026) — le droit d'auteur et les générateurs** — **En 2018 :** des tableaux, dont certains encore protégés, utilisés librement comme références de style. · **Aujourd'hui :** le droit d'auteur protège une **œuvre**, pas un style ; dans l'Union européenne, une œuvre entre dans le domaine public 70 ans après la mort de son auteur, et une reproduction fidèle d'une œuvre du domaine public n'est pas protégée (directive 2019/790, art. 14). L'exception de fouille de textes et de données (art. 4) autorise l'entraînement sauf *opt-out* du titulaire, et le règlement sur l'IA (2024/1689, art. 53) impose aux fournisseurs de modèles une politique de droit d'auteur. · **Faut-il quand même l'apprendre ?** Oui : qui publie des images générées doit créditer ses sources (⚖️ 28.9, 🛠️ 28.26). · *Source :* [directive (UE) 2019/790](https://eur-lex.europa.eu/eli/dir/2019/790/oj) ; [règlement (UE) 2024/1689](https://eur-lex.europa.eu/eli/reg/2024/1689/oj).

> 💼 **En entreprise** — Les techniques de ce chapitre servent rarement telles quelles, mais leurs briques sont partout. Les losses perceptuelles (sur les features de VGG ou LPIPS) entraînent la super-résolution, le débruitage et les autoencodeurs des modèles de diffusion. La visualisation et les cartes d'attribution servent à déboguer un classifieur (« il regarde le filigrane, pas l'objet »). Et toute équipe qui publie des images ou des textes générés tient un registre de leur provenance : modèle, version, réglages, références et licences.

## Les pièges classiques ⚠️ (récapitulatif)

| Piège | Exemple | Ce qu'il faut faire |
|---|---|---|
| Donner `model.parameters()` à l'optimiseur | les poids bougent, l'image presque pas, et la loss baisse « pour rien » | l'optimiseur ne reçoit que l'image, `Adam([x])` ; geler les poids avec `requires_grad_(False)` |
| Oublier la normalisation d'ImageNet | activations faussées, couleurs délavées | normaliser dans la passe avant, `model((x - mean) / std)` |
| Ne pas ramener les pixels dans la plage valide | des pixels à −3 ou à 4 : une image saturée ou grise | `x.clamp_(0, 1)` sous `torch.no_grad()` après chaque pas |
| Oublier `model.eval()` | batchnorm et dropout changent les activations d'un pas à l'autre | `model.eval()` avant de commencer |
| Une matrice de Gram non normalisée | la loss de style vaut $10^{9}$ et écrase tout | diviser par $CHW$, et suivre la valeur de chaque terme pondéré |
| Additionner des différences sans carré | des écarts de signes opposés se compensent, la loss est faussement nulle | `((A - B) ** 2).sum()` ou `F.mse_loss` |
| Un hook sur une convolution suivie d'une ReLU `inplace` | l'activation enregistrée est déjà passée par la ReLU | accrocher le hook à la ReLU, ou désactiver `inplace` |
| Des hooks empilés | relancer la cellule ajoute un hook de plus | garder les `handle` et appeler `handle.remove()` dans un `finally` |
| Recopier les poids $\alpha$, $\beta$ d'un autre code | rien ne change, ou tout est style | afficher la valeur de chaque terme, puis équilibrer |
| Décoder un texte en glouton | « le capitaine le capitaine le capitaine » | échantillonner avec une température, un top-k ou un top-p ; juger le modèle à sa perplexité |
| Publier sans crédits | une galerie dont on ne sait ni les sources, ni les licences, ni les réglages | un README par galerie : sources, licences, réseau, couches, poids, pas, graine |

## Liens avec les autres chapitres 🔗

- **Ch. 5 et 20** : la descente de gradient et les optimiseurs, appliqués ici aux pixels d'une image.
- **Ch. 6** : la cross-entropy et la perplexité d'un modèle de langue.
- **Ch. 12** : la normalisation des entrées, ici celle d'ImageNet.
- **Ch. 18** : la règle de la chaîne sur des sommes indexées, pour le gradient de la loss de style.
- **Ch. 21** : VGG16, le champ récepteur, les cartes d'activation, la montée de gradient sur un petit CNN et les exemples adversariaux.
- **Ch. 22 et 24** : le LSTM, la température, la génération mot à mot sur Holmes, reprise ici sur Verne.
- **Ch. 23** : les modèles pré-entraînés de torchvision.
- **Ch. 25 et 27** : mélanger des représentations plutôt que des pixels ; un réseau qui sert de loss (le discriminateur).
- **Bonus B1, B4, B5, B6** : le transfer learning, les modèles de langue, la diffusion, Grad-CAM.

## Pour aller plus loin

- L. A. Gatys, A. S. Ecker, M. Bethge, « A Neural Algorithm of Artistic Style », [arXiv:1508.06576](https://arxiv.org/abs/1508.06576) (📄 28.10), puis Y. Li et coll., « Demystifying Neural Style Transfer », IJCAI 2017, [arXiv:1701.01036](https://arxiv.org/abs/1701.01036).
- A. Mordvintsev, C. Olah, M. Tyka, [« Inceptionism: Going Deeper into Neural Networks »](https://research.google/blog/inceptionism-going-deeper-into-neural-networks/), Google Research, 2015.
- C. Olah, A. Mordvintsev, L. Schubert, « Feature Visualization », [Distill, 2017](https://distill.pub/2017/feature-visualization/).
- Le tutoriel [*Neural Transfer Using PyTorch*](https://docs.pytorch.org/tutorials/advanced/neural_style_tutorial.html) : un transfert de style complet, avec VGG19 et L-BFGS.
- A. Holtzman et coll., « The Curious Case of Neural Text Degeneration », ICLR 2020, [arXiv:1904.09751](https://arxiv.org/abs/1904.09751).

<details>
<summary>📚 Pour aller plus loin — le deep dream en détail (≈ 2 min)</summary>

Le deep dream fait monter, sur une photo, une somme pondérée des activations de plusieurs couches :
$$L_{\text{dream}}(\mathbf{x}) = \sum_\ell w_\ell\, \frac{\lVert A^\ell(\mathbf{x}) \rVert^2}{C_\ell H_\ell W_\ell}.$$
Les poids $w_\ell$ sont des hyperparamètres, choisis à l'essai. La version de Google ajoute trois ingrédients. Un gradient **normalisé** à chaque pas (divisé par sa valeur absolue moyenne), pour que le pas ne dépende pas de l'échelle des activations, très différente d'une couche à l'autre. Des **décalages** aléatoires (le *jitter* du §28.2.2). Et surtout des **octaves** : on rêve d'abord sur une version réduite de la photo, on agrandit le résultat, on y réinjecte les détails perdus à la réduction, et l'on continue ; les grandes structures naissent à petite échelle, les détails à grande échelle. Le masque peut aussi appliquer des couches différentes à des régions différentes (🔬 28.17). Un masque appliqué au gradient laisse quand même des motifs déborder au bord de la zone : chaque pixel modifié change les activations de tous les neurones dont le champ récepteur le contient.

</details>

<details>
<summary>📚 Pour aller plus loin — le transfert de style en pratique (≈ 3 min)</summary>

**Le choix de la couche de contenu.** Gatys et coll. prennent `conv4_2` de VGG19, le code de F. Chollet `block5_conv2`. Certaines implémentations prennent une couche du premier bloc : elle impose presque les pixels de la photo, le style ne passe alors qu'avec un $\beta$ très fort (40 fois $\alpha$, par exemple), et ce réglage ne se compare pas à celui d'une couche profonde (🔬 28.24).

**La normalisation de Gatys.** L'article divise chaque terme de style par $4 C^2 (HW)^2$, ce qui revient à la normalisation de $G$ par $CHW$ à un facteur 4 près. Les échelles des couches diffèrent beaucoup (512 × 512 au bloc 4 contre 64 × 64 au bloc 1) : la normalisation évite qu'une couche écrase les autres, les poids $w_\ell$ affinent le dosage.

**La variation totale.** La variation totale de L. Rudin, S. Osher et E. Fatemi (1992, en débruitage) prend la norme du gradient, $\sum \lVert \nabla x \rVert$, plutôt que son carré : elle lisse en gardant mieux les contours nets. Le code de Chollet élève chaque terme $(\Delta_v^2 + \Delta_h^2)$ à la puissance 1,25. Elle ne figure pas dans l'article de Gatys ; elle vient des implémentations suivantes, dont celle de Johnson et coll. (2016). En PyTorch : `((x[..., 1:, :] - x[..., :-1, :]) ** 2).sum() + ((x[..., :, 1:] - x[..., :, :-1]) ** 2).sum()`.

![La variation totale d'une photo, de la même photo bruitée, puis de la photo bruitée floutée](figures/variation_totale.png)

*À regarder : le bruit multiplie la variation totale, le flou la ramène près de celle de la photo.*

**Trois réglages pratiques.**
- *La taille de l'image.* Sans ses couches denses, un CNN accepte n'importe quelle taille : on garde les proportions de la photo, en réduisant seulement le grand côté pour le temps de calcul, plutôt que de la déformer en 224 × 224.
- *Le point de départ.* Partir de la photo de contenu (ou d'un mélange de la photo et d'un bruit) converge en beaucoup moins de pas qu'un bruit et garde mieux la scène ; partir d'un bruit donne des résultats plus libres, différents à chaque essai. L'animation du §28.4.2 part d'un bruit, avec un poids de contenu plus fort que celui du notebook.
- *L'optimiseur.* Gatys et coll. et le code de Chollet utilisent L-BFGS, une méthode de quasi-Newton ; Adam, avec un learning rate de 0,01 à 0,05 pour des pixels dans $[0, 1]$, marche bien aussi et se règle plus simplement (le notebook l'utilise).

**Des tableaux encore protégés.** Picasso (mort en 1973) est protégé dans l'Union européenne jusqu'à la fin de 2043, Hopper (mort en 1967) en principe jusqu'à la fin de 2037 ; Munch et Kandinsky (morts en 1944) n'y sont libres que depuis 2015 ; Van Gogh, Turner, Monet ou Hokusai le sont depuis longtemps. S'en servir pour fabriquer des images demande une autorisation, ou une exception (citation, recherche) selon le pays. Le notebook n'utilise que des œuvres du domaine public et des photos libres, avec leurs crédits (⚖️ 28.9, 🛠️ 28.26).

**Les tableaux à trois filtres.** Des statistiques d'ordre 3 existent, mais leur taille ($C^3$, plus de 134 millions de coefficients pour 512 filtres) les rend peu pratiques.

</details>

<details>
<summary>📖 Si tu lis Glassner — chapitre 28 (vol. 2, p. 1603-1647)</summary>

**Correspondance.** Les sections 28.1 à 28.5 de la fiche portent les numéros du livre (un chapitre court, très illustré et sans formule) ; la fiche donne les formules qu'il ne donne pas (les losses, leur normalisation, le gradient de la loss de style), les outils de PyTorch (*hooks*, `requires_grad` sur une image) et les stratégies de décodage. Le §28.6 n'existe pas dans le livre (2018). Le livre appelle « image de base » l'image de contenu ; il prend VGG16 pour tout, visualise une image par couche (fig. 28.7), fait rêver une grenouille, un chien et un chat, reconstruit contenu et style couche par couche (fig. 28.19, 28.23, 28.24), puis peint une grenouille à la manière de neuf tableaux (fig. 28.26, 28.27) avec la loss de contenu sur bloc 1, conv 2, le style sur toutes les convolutions, $\alpha = 0{,}025$, $\beta = 1$, $\lambda \approx 10^{-4}$, depuis un bruit, en 224 × 224. Il termine par deux couches de LSTM de 128 cellules entraînées sur son propre texte (environ 427 000 mots, 10 300 mots de vocabulaire), décodées par le mot le plus probable.

**Le livre, corrigé.** Les encadrés de la fiche d'origine, résumés ; le texte complet est dans `annexes/errata_livre.md#ch28`.

> ⚠️ **Le livre, corrigé — la taille d'ImageNet** — §28.2.1 : pas « un demi-million » de photos, mais environ 1,28 million d'images d'entraînement (ImageNet-1k) ; les 14 millions sont la base complète.

> ⚠️ **Le livre, corrigé — l'« erreur » qu'on maximise** — §28.2.2 : il y a bien une mise à jour, celle des pixels, et un optimiseur minimise toujours : on descend sur $-a(\mathbf{x})$ (§28.2.2).

> ⚠️ **Le livre, corrigé — des filtres ou des couches ?** — après la fig. 28.7 : les « deuxième et troisième filtres du bloc 4 » sont des **couches** entières (bloc 4, conv 2 et conv 3).

> ⚠️ **Le livre, corrigé — la numérotation et les renvois** — §28.3 imprimé « 23.3 » ; VGG16 est aux §21.9.1 et §23.9.4, la génération mot à mot au §24.5.11.

> ⚠️ **Le livre, corrigé — ce qui entre dans la matrice** — §28.4.1 : la liste des paires oublie la diagonale, mélange numérotations à partir de 0 et de 1, et ses exemples ne sont pas normalisés (§28.4.1).

> ⚠️ **Le livre, corrigé — des différences, au carré** — §28.4.3 : « la somme des différences » se compenserait ; toutes les implémentations additionnent des carrés (§28.4.3).

> ⚠️ **Le livre, corrigé — quelle couche pour le contenu ?** — §28.4.5 : bloc 1, conv 2 impose presque les pixels ; Gatys et coll. prennent une couche profonde (§28.4.3 et l'annexe « en pratique »).

> ⚠️ **Le livre, corrigé — des tableaux qui ne sont pas libres** — fig. 28.26 : deux Picasso et *Nighthawks* de Hopper sont encore protégés dans l'Union européenne (annexe « en pratique »).

> ⚠️ **Le livre, corrigé — « personne ne sait vraiment »** — §28.4.6 : l'idée vient du modèle de textures de Gatys et coll., et Li et coll. (2017), qu'il cite, l'expliquent par une MMD (§28.4.6).

> ⚠️ **Le livre, corrigé — itérations ou epochs ?** — §28.5 : « 250 itérations » feraient moins d'une epoch ; il faut sans doute lire 250 epochs, et ses phrases ont été choisies à la main.

> ⚠️ **Le livre, corrigé — le mot le plus probable** — §28.5 : le glouton est déterministe et boucle ; des sorties variées demandent d'échantillonner (§28.5).

**Coquilles et renvois.** Voir `annexes/errata_livre.md#ch28`.

</details>
