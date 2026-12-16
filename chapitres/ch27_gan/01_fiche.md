# 27 · Réseaux antagonistes génératifs (GAN) — fiche de cours

> **Ce que tu sauras faire.** Faire apprendre à un réseau à **fabriquer** des données qu'il n'a jamais vues, en le mettant face à un second réseau chargé de le démasquer : écrire en PyTorch la boucle à deux joueurs, dire ce que valent ses losses à l'équilibre (et pourquoi elles ne disent rien de la qualité), construire un DCGAN et un GAN conditionnel, reconnaître un effondrement de mode, et **mesurer** un générateur avec la distance de Fréchet (la formule du FID) que tu écris dans ta librairie. C'est l'idée adversariale, qui survit aujourd'hui dans les modèles de diffusion.

| | |
|---|---|
| **Livre** | vol. 2, ch. 27 « Generative Adversarial Networks », p. 1558-1602 (§27.1 à §27.7.2) ; annexe repliée en fin de fiche |
| **Temps total estimé** | ≈ 16 h : la fiche ≈ 1 h (ses ✋ et ses animations compris), exercices ≈ 14,4 h, 18 flashcards ≈ 0,6 h ; lecture d'origine facultative (annexe en fin de fiche) ; parcours rapide ≈ 6,4 h |
| **Prérequis** | 0B (dérivée nulle, logarithme) · ch. 2 (moyenne, écart-type, covariance) · ch. 3 (precision et recall) · ch. 6 (cross-entropy, divergence KL) · ch. 12 (matrice de covariance, valeurs propres) · ch. 17 (sigmoïde, tanh, Leaky ReLU) · ch. 19 (Adam) · ch. 20 (batchnorm, autograd, optimiseurs) · ch. 21 (convolution de stride 2) · ch. 23 (checkpoint complet) · ch. 24 (classifieur CNN) · ch. 25 (convolution transposée, interpolation latente) |
| **Fichiers du chapitre** | `02_exercices.md` (quiz, rappels, papier, réflexion, entretien) · `03_notebook.ipynb` · `04_indices.md` · `05_solutions.md` et `05_solutions.ipynb` · `06_mes_reponses.md` · `flashcards.csv` |
| **mylearn** | `gen_metrics.py` : distance de Wasserstein 1D, distance de Fréchet entre deux gaussiennes (la formule du FID) et à partir de features ; NumPy seulement ; resservira au MP6 et en B5 |

**Dans l'ordre 2026** : ce chapitre vient après le ch. 25 (les autoencodeurs et le VAE, l'autre générateur) et prépare B5 (la diffusion), qui reprend ta distance de Fréchet pour comparer les trois familles.

## Feuille de route

**Objectif en une phrase :** passer de « deux réseaux qui s'affrontent » à « je sais entraîner un GAN, lire ses courbes et le mesurer ». **Temps :** ≈ 16 h ; parcours rapide ≈ 6,4 h.

1. ☐ **Notebook d'abord** : la mise en bouche (2 minutes, rien à écrire).
2. ☐ **Lis** §27.1 à §27.4.3 (réponds à chaque ✋ avant de déplier) → quiz Q1 à Q4, Q6, rappel R1 → ✏️ 27.3 → **notebook** 27.11 et 27.12 (ta mesure, puis ta boucle).
3. ☐ **Lis** §27.4.4 et §27.5 (regarde l'animation de la gaussienne) → quiz Q5, Q7 → ✏️ 27.2, 27.4, ∂ 27.5, 27.6, 📄 27.10 → **notebook** 27.13 à 27.18 (la manipulation « discriminateur optimal » après 27.13), puis le bilan intermédiaire.
4. ☐ **Lis** §27.6 à §27.7.2 (regarde l'animation de l'anneau) → quiz Q8 à Q10, rappel R3 → ✏️ 27.1, 🧮 27.7 → **notebook** 27.20, 27.24.
5. ☐ **Lis** §27.8 à §27.10 → rappel R2 → 🗣️ 27.8, ⚖️ 27.9 → **notebook** 27.22, 27.23, 27.25 à 27.28, puis la **partie 0** en fin de notebook : reporte tes réponses courtes.
6. ☐ **Entretien** 27.E1 à 27.E5 à voix haute, une minute chacune.
7. ☐ **Flashcards** : 10 minutes par jour jusqu'au checkpoint.

Si tu bloques : 15 minutes, puis `04_indices.md`. Les encadrés repliés et les exercices *facultatifs* (27.19, 27.21) se sautent sans dommage.

<details>
<summary>Quel exercice pour quelle section (tableau de correspondance)</summary>

| Section | Quiz 🧠 et rappels 🔁 | Papier ✏️ ∂ 🧮 et réflexion | Notebook | Entretien 💼 |
|---|---|---|---|---|
| 27.1 Pourquoi ce chapitre | Q1 | 27.9 | | E3 |
| 27.2 Le faussaire et l'inspectrice, la boucle | Q2, Q3, Q4 | 27.8 | 27.12, 27.19 (facultatif) | E1 |
| 27.3 Pourquoi « antagonistes » | Q5, R1 | 27.2 | | |
| 27.4 à 27.4.3 Implémenter et entraîner | Q6 | 27.3, 27.6 | 27.12, 27.16, 27.18 | E1 |
| 27.4.4 Le jeu | Q5 | 27.2, 27.4, 27.5, 27.10 | 27.13, 27.14 | |
| 27.5 Un GAN en action | Q7 | 27.4 | 27.13 à 27.15, 27.17 | E5 |
| 27.6 et 27.6.1 DCGAN, les règles | Q8, R3 | 27.1 | 27.20, 27.21 (facultatif), 27.26 | |
| 27.7 et 27.7.1 Les difficultés, les grandes images | Q9 | 27.6, 27.7 | 27.17, 27.18 | E5 |
| 27.7.2 L'effondrement de mode | Q10 | | 27.24 | E2 |
| 27.8 Mesurer un générateur | R2 | | 27.11, 27.22, 27.23, 27.28 | E4 |
| 27.9 et 27.10 Le GAN conditionnel, les GAN aujourd'hui | | 27.9 | 27.25, 27.27 | E3 |

</details>

## Objectifs d'apprentissage

À la fin de ce chapitre, tu sais :
1. **Expliquer** le jeu entre le générateur et le discriminateur, et ce que chacun apprend à chaque pas.
2. **Écrire** en PyTorch la boucle d'entraînement alternée d'un GAN : deux optimiseurs, `detach`, label 1 pour le générateur.
3. **Dériver** le discriminateur optimal et la valeur des losses à l'équilibre ($2 \ln 2$ et $\ln 2$, pas 0,5).
4. **Construire** un DCGAN et un GAN conditionnel en suivant des règles d'architecture éprouvées.
5. **Diagnostiquer** l'instabilité et l'effondrement de mode à partir de courbes et d'échantillons.
6. **Implémenter** et **utiliser** des mesures : distance de Wasserstein 1D, distance de Fréchet (FID).
7. **Comparer** GAN, VAE et diffusion, et **discuter** des usages des images générées (deepfakes, transparence).

> 🎯 **Où tu vas t'en servir**
> - **Mini-projet :** MP6 : ton DCGAN de 📦 27.20 face au VAE du ch. 25, jugé par ta `frechet_distance_from_features` (🔨 27.22) et par la répartition des classes générées (🔬 27.24) ; ton checkpoint complet de 🛠️ 27.27.
> - **Entretien :** « comment entraîne-t-on un GAN, avec quelles losses ? » (💼 27.E1), « qu'est-ce que le *mode collapse* ? » (27.E2), « comment évaluer un modèle génératif, et que vaut le FID ? » (27.E4).
> - **Métier :** la loss adversariale et le FID sont partout en génération d'images (décodeurs de diffusion latente, super-résolution, distillation en quelques pas) ; savoir lire une courbe de GAN évite de conclure à l'échec d'un entraînement qui va bien.
> - **Ce que tu sauras montrer :** un DCGAN qui dessine des chiffres, entraîné par ta propre boucle, et mesuré par une distance de Fréchet écrite à la main et testée contre SciPy.
> - **Si tu n'as que 20 minutes ce soir :** ✏️ 27.4, 🔮 27.13, les dix premières flashcards.

## L'essentiel en 10 lignes

1. Un **GAN** (*Generative Adversarial Network*, réseau antagoniste génératif) met face à face deux réseaux : un **générateur** $G$ qui transforme un bruit $\mathbf{z}$ en un échantillon $G(\mathbf{z})$, et un **discriminateur** $D$ qui rend la probabilité que son entrée soit une vraie donnée.
2. $D$ est un classifieur binaire ordinaire : label 1 pour les vrais, 0 pour les faux, cross-entropy binaire. $G$ ne voit jamais de donnée réelle : il apprend par le gradient qui lui revient **à travers** $D$.
3. On alterne, à chaque mini-batch : un pas de $D$ sur des vrais et des faux (les faux **détachés** de $G$), puis un pas de $G$ à travers $D$, avec le label « vrai » ; deux optimiseurs, un par réseau ; **tous** les échantillons donnent un gradient, bien ou mal classés.
4. Le jeu s'écrit $\min_G \max_D V(D, G)$ avec $V = \mathbb E_{\mathbf{x}}[\ln D(\mathbf{x})] + \mathbb E_{\mathbf{z}}[\ln(1 - D(G(\mathbf{z})))]$ ; en pratique, $G$ minimise plutôt $-\ln D(G(\mathbf{z}))$, la loss **non saturante**, qui garde un gradient quand $D$ repère facilement les faux.
5. Pour un $G$ fixé, le meilleur discriminateur est $D^\ast = p_{\text{data}} / (p_{\text{data}} + p_g)$ ; le jeu atteint son optimum quand $p_g = p_{\text{data}}$, où $D = \frac{1}{2}$ partout.
6. À cet équilibre, chaque terme de cross-entropy vaut $\ln 2 \approx 0{,}693$ : la loss de $D$ (vrais + faux) vaut $2 \ln 2 \approx 1{,}386$, celle de $G$, $\ln 2$ ; ni l'une ni l'autre ne mesure la qualité des images.
7. Un **DCGAN** est un GAN convolutif construit selon les règles de Radford : convolutions de stride 2 au lieu du pooling, convolutions transposées pour agrandir, batchnorm, ReLU et tanh dans $G$, Leaky ReLU dans $D$, Adam avec un learning rate de $2 \cdot 10^{-4}$ et $\beta_1 = 0{,}5$.
8. Le GAN n'a aucune garantie de converger en pratique ; il est sensible aux hyperparamètres, et sujet à l'**effondrement de mode** (*mode collapse*) : le générateur ne produit plus qu'une partie de la variété des données, et saute souvent d'un mode à l'autre.
9. On mesure un générateur par des distances entre distributions : la distance de **Wasserstein** en 1D, la distance de **Fréchet** entre deux gaussiennes ajustées sur des features (le **FID**), ou une precision et un recall génératifs.
10. Depuis 2021, la **diffusion** a supplanté les GAN pour l'essentiel de la génération d'images ; l'idée adversariale survit comme loss d'appoint, pour la super-résolution, et pour distiller un modèle de diffusion en quelques pas.

> 📐 **Conventions de la fiche** — On note $G$ le générateur, $D$ le discriminateur, $\mathbf{z} \sim p_z$ le bruit d'entrée (souvent une gaussienne $\mathcal{N}(\mathbf{0}, \mathbf{I})$ de dimension 64 à 512), $\mathbf{x} \sim p_{\text{data}}$ une vraie donnée, $p_g$ la distribution des échantillons $G(\mathbf{z})$. $D(\cdot) \in [0, 1]$ est la probabilité, selon $D$, que l'entrée soit **vraie** ; on appelle **logit** la valeur $a$ avant la sigmoïde, $D = \sigma(a)$. $\ln$ est le logarithme népérien, celui des losses de PyTorch.

---

## 27.1 · Pourquoi ce chapitre ? ⏩

Générer, c'est produire de **nouveaux** échantillons qui ressemblent aux données sans les copier : un visage qui n'existe pas, un plan de jardin, un meuble assorti à un salon. Deux usages reviennent : fabriquer des données d'entraînement supplémentaires pour d'autres réseaux, et proposer des pistes à un humain qui choisira. Après l'entraînement, on jette le plus souvent le discriminateur et on garde le générateur : chaque nouveau bruit donne un nouvel échantillon.

> ⚠️ **Piège classique — des données « autant qu'on veut »** — Les échantillons d'un GAN ne contiennent pas plus d'information que les données qui l'ont entraîné. Un classifieur entraîné seulement sur des images générées fait nettement moins bien que sur autant d'images réelles (S. Ravuri et O. Vinyals, NeurIPS 2019, [arXiv:1905.10887](https://arxiv.org/abs/1905.10887)). Les données générées servent surtout à **compléter** un jeu réel, par exemple pour une classe rare.

## 27.2 · Une métaphore : le faussaire et l'inspectrice ⏩

Un faussaire fabrique de faux billets sans avoir jamais vu de vrai billet. Une inspectrice reçoit une pile mélangée de vrais et de faux, et dit pour chacun « vrai » ou « faux ». Chaque jour, chacun fait **un pas** d'apprentissage :

- **le pas de l'inspectrice** : elle reprend une liasse de vrais et une liasse des faux du jour, et corrige sa façon de juger sur **tous** les billets : elle renforce ce qui l'a fait répondre juste, corrige ce qui l'a trompée ;
- **le pas du faussaire** : il fait juger ses faux par l'inspectrice telle qu'elle est devenue, et corrige sa fabrication dans la direction qui les ferait passer pour vrais : **tous** ses faux comptent, ceux qui passent comme ceux qui sont repérés.

L'inspectrice devient plus exigeante, le faussaire plus habile ; si tout se passe bien, les faux finissent par ne plus se distinguer des vrais. C'est exactement la boucle d'un GAN, avec deux réseaux de neurones à la place des deux personnes :

![Le jeu d'un GAN : les données et les faux G(z) entrent dans le discriminateur ; l'étape de D apprend vrais → 1 et faux → 0 avec les faux détachés ; l'étape de G apprend faux → 1 à travers D gelé](figures/jeu_gan.png)

*À regarder : la carte du chapitre ; les deux étapes partagent les mêmes faux* $G(\mathbf{z})$*, mais seule celle du bas fait bouger* $G$.

### 27.2.1 · Apprendre sans voir de vrai billet

Pourquoi ne pas montrer de vrais billets au faussaire ? Parce qu'on veut une méthode qui marche même quand on ne sait pas décrire ce qui fait un vrai : la même opposition qu'au ch. 1 entre des features écrites à la main et des features apprises. Mais le faussaire n'avance pas par essais aveugles : il reçoit un **gradient** qui traverse le discriminateur. Il doit donc être une fonction dérivable de ses poids, un réseau de neurones ; un procédé chimique dont on ne connaît pas la dérivée ne s'entraîne pas ainsi. Et ce qu'il « sait » des données lui arrive par ce gradient, celui d'un discriminateur qui, lui, les a vues.

### 27.2.2 · Faussaire et inspectrice deviennent des réseaux

Le discriminateur devient un classifieur binaire (vrai ou faux), d'architecture quelconque ; le générateur, un réseau qui transforme des nombres aléatoires en une donnée, d'architecture quelconque lui aussi. Les verdicts de $D$ tombent dans les quatre cases d'une matrice de confusion (ch. 3, « vrai » pour positif) : vrai positif (un vrai reconnu), faux négatif (un vrai pris pour un faux), faux positif (un faux qui passe), vrai négatif (un faux repéré). Mais aucune case ne décide qui apprend : la cross-entropy de chaque échantillon donne un gradient, d'autant plus fort que le verdict est mauvais.

> ✋ **Arrête-toi — un verdict juste, encore une leçon ?** — Un vrai billet est reconnu avec $D(\mathbf{x}) = 0{,}95$. Sa cross-entropy (label 1) est-elle nulle ? Le discriminateur reçoit-il un gradient pour ce billet ?
> Écris ta réponse avant de lire la suite.
>
> <details><summary>Réponse</summary>
>
> Non : $-\ln 0{,}95 \approx 0{,}05 > 0$, donc un petit gradient, qui pousse $D(\mathbf{x})$ encore un peu vers 1. Un verdict juste apprend peu, mais il apprend : aucun seuil ne coupe le gradient.
>
> </details>

### 27.2.3 · Un pas de chacun, à chaque mini-batch

En pratique, la journée est un **mini-batch** : $m$ vrais et $m$ bruits. Le discriminateur fait un pas de gradient sur les $2m$ échantillons (vrais → 1, faux → 0), puis le générateur fait un pas sur ses $m$ faux, jugés par le discriminateur mis à jour (faux → 1). C'est l'algorithme 1 de Goodfellow et coll. (2014), celui de tous les codes actuels ; le §27.4.3 l'écrit en PyTorch.

> ⚠️ **Piège classique — le round en quatre temps** — On lit encore un « round » où chaque réseau n'apprend que de ses **erreurs** : un vrai montré à $D$ (qui apprend s'il se trompe), un faux montré à $D$ (G apprend s'il est repéré), un autre faux (D apprend s'il est dupé), puis de nouveau l'étape du générateur, pour que les deux apprennent « au même rythme ». Ce n'est pas l'algorithme qu'on utilise : $D$ apprend de **tout** son mini-batch, $G$ de **tous** ses faux, quel que soit le verdict (un faux qui passe avec $D(G(\mathbf{z})) = 0{,}7$ donne encore un gradient à $G$). Et le « même rythme » n'est pas une règle : le WGAN fait cinq pas du critique par pas du générateur, TTUR donne à chaque réseau son propre learning rate (🔬 27.19, facultatif, compare les deux).

## 27.3 · Pourquoi « antagonistes » ? ⏩

On peut voir le faussaire et l'inspectrice comme des complices qui progressent ensemble, ou comme des adversaires. C'est la seconde lecture qui est exacte, et c'est celle de l'article fondateur (« Generative **Adversarial** Nets », I. Goodfellow et coll., 2014, [arXiv:1406.2661](https://arxiv.org/abs/1406.2661)) : $D$ et $G$ jouent sur la **même** fonction de valeur, l'un pour la faire monter, l'autre pour la faire baisser. L'idée vient de la **théorie des jeux**, l'étude mathématique des situations où des joueurs ont des intérêts opposés ou mêlés. En français, on dit **réseau antagoniste génératif**, ou simplement GAN.

## 27.4 · Implémenter un GAN ⏩

Une implémentation Keras de 2018 construisait **trois modèles** : le générateur, le discriminateur, et un modèle combiné qui enchaîne les deux ($\mathbf{z} \to G \to D \to$ probabilité). Ce dernier ne contient pas de copies : ce sont les **mêmes** couches, les mêmes poids, partagés (le partage de couches du ch. 24). En PyTorch, le modèle combiné disparaît : on écrit `D(G(z))` à la volée (§27.4.3).

### 27.4.1 · Le discriminateur ⏩

N'importe quel classifieur binaire : une entrée de la forme des données, une sortie dans $[0, 1]$, 1 pour « vrai », 0 pour « faux », $\frac{1}{2}$ pour « je ne sais pas ». En PyTorch, on lui fait rendre le **logit** (pas de sigmoïde en sortie) et on utilise `nn.BCEWithLogitsLoss`, plus stable numériquement.

### 27.4.2 · Le générateur ⏩

Une entrée de bruit $\mathbf{z}$ (le plus souvent une gaussienne de dimension 64 à 512), une sortie de la forme des données. Comme tout réseau, le générateur est une fonction : à bruit égal, échantillon égal. Le bruit sert donc de code, et ses composantes sont des **variables latentes**. Contrairement au VAE (ch. 25), aucun encodeur ne relie une donnée réelle à son code : l'espace latent n'est appris que par ce que le générateur en fait.

### 27.4.3 · Entraîner le GAN ⏩

Chaque itération fait deux étapes, sur un mini-batch de $m$ vrais et de $m$ bruits.

**Étape du discriminateur.** On calcule les faux $G(\mathbf{z})$ et on entraîne $D$ comme un classifieur : label 1 pour les vrais, 0 pour les faux,
$$L_D = -\frac{1}{m}\sum_i \ln D(\mathbf x_i) \ -\  \frac{1}{m}\sum_i \ln\bigl(1 - D(G(\mathbf z_i))\bigr).$$
Les faux sont **détachés** (`fake.detach()`) : la loss de $D$ ne doit pas remonter dans $G$.

**Étape du générateur.** On repasse les faux dans $D$ (mis à jour) avec le label **1** : le générateur veut que $D$ les prenne pour des vrais,
$$L_G = -\frac{1}{m}\sum_i \ln D(G(\mathbf z_i)).$$
Le gradient traverse $D$ jusqu'aux poids de $G$, mais seul l'optimiseur de $G$ fait un pas : $D$ est « gelé » pour cette étape.

```python
bce = nn.BCEWithLogitsLoss()
opt_d = torch.optim.Adam(D.parameters(), lr=2e-4, betas=(0.5, 0.999))
opt_g = torch.optim.Adam(G.parameters(), lr=2e-4, betas=(0.5, 0.999))
for real in loader:
    z = torch.randn(len(real), nz)
    fake = G(z)
    # 1) discriminator step: reals -> 1, fakes -> 0, fakes detached from G
    logits_real, logits_fake = D(real), D(fake.detach())
    loss_d = bce(logits_real, torch.ones_like(logits_real)) + bce(logits_fake, torch.zeros_like(logits_fake))
    opt_d.zero_grad()
    loss_d.backward()
    opt_d.step()
    # 2) generator step: fakes -> 1 through the updated D; only opt_g steps
    logits = D(fake)
    loss_g = bce(logits, torch.ones_like(logits))
    opt_g.zero_grad()
    loss_g.backward()
    opt_g.step()
```

> 🧮 **Rappel outil — `.detach()` et les deux optimiseurs** — `fake.detach()` rend le même tenseur, coupé du graphe de calcul : un `backward()` qui part de là ne touche pas $G$. Sans lui, `loss_d.backward()` déposerait des gradients dans $G$, et ici l'oubli se voit tout de suite : le premier `backward()` libère le graphe de $G$, et `loss_g.backward()` lève « Trying to backward through the graph a second time ». À l'étape de $G$, `loss_g.backward()` dépose aussi des gradients dans $D$ : sans danger tant que seul `opt_g.step()` est appelé et que `opt_d.zero_grad()` les efface avant le pas suivant de $D$ (🐛 27.16).

> 🧮 **Rappel maths — la cross-entropy binaire et ses logits** — Pour une probabilité prédite $p$ et un label $y \in \lbrace 0, 1\rbrace$, la cross-entropy binaire (ch. 6, ch. 18) vaut $-[y \ln p + (1 - y)\ln(1 - p)]$ : $-\ln p$ pour un vrai, $-\ln(1 - p)$ pour un faux. Avec un logit $a$ et $p = \sigma(a)$ : $-\ln \sigma(a) = \ln(1 + e^{-a})$ et $-\ln(1 - \sigma(a)) = \ln(1 + e^{a})$, que `BCEWithLogitsLoss` calcule sans jamais former $\sigma(a)$, donc sans $\ln 0$ (✏️ 27.3).

**La loss non saturante.** Dans le jeu d'origine, le générateur minimise $\ln(1 - D(G(\mathbf{z})))$. Au début, ses faux sont mauvais et $D$ les repère sans peine.

> ✋ **Arrête-toi — quelle courbe est plate ?** — Au début de l'entraînement, $D(G(\mathbf{z}))$ est proche de 0. Laquelle des deux fonctions de $D(G(\mathbf{z}))$, $\ln(1 - D(G(\mathbf{z})))$ ou $-\ln D(G(\mathbf{z}))$, est presque plate près de 0 ? Laquelle donnera le plus de gradient au générateur ?
> Écris ta réponse avant de lire la suite.
>
> <details><summary>Réponse</summary>
>
> $\ln(1 - u)$ est plate près de $u = 0$ (elle vaut $\approx -u$) : presque pas de gradient. $-\ln u$ y plonge vers $+\infty$ : sa pente est énorme. C'est pour cela qu'on entraîne $G$ avec la seconde.
>
> </details>

La première fonction **sature** : son gradient s'éteint justement quand le générateur en a le plus besoin. Minimiser plutôt $-\ln D(G(\mathbf{z}))$ vise le même but (rendre $D(G(\mathbf{z}))$ grand) avec un gradient fort quand $D(G(\mathbf{z}))$ est petit. Par rapport au logit $a$ du faux, les dérivées valent $-D$ et $-(1 - D)$ (∂ 27.6, 🔬 27.18). C'est ce que calcule la boucle ci-dessus avec le label 1.

![Les deux losses du générateur et le gradient qu'elles donnent au logit du faux](figures/saturation.png)

*À regarder : à droite, la bande verte (le début de l'entraînement) : la courbe minimax y est presque à zéro, la non saturante presque à 1.*

> 🕰️ **Mise à jour (2026) — de Keras à PyTorch** — **En 2018 :** trois modèles Keras, le discriminateur gelé par `trainable = False` dans le modèle combiné (un drapeau qui ne prenait effet qu'à la compilation, un piège classique). · **Aujourd'hui :** deux optimiseurs, `fake.detach()` à l'étape de $D$, `D(G(z))` écrit à la volée à l'étape de $G$, des logits et `nn.BCEWithLogitsLoss` (le tutoriel officiel garde, lui, une sigmoïde et `nn.BCELoss`). · **Faut-il quand même l'apprendre ?** Oui pour l'idée : le modèle combiné à couches partagées, c'est le graphe que PyTorch construit à la volée. · *Source :* [tutoriel DCGAN de PyTorch](https://docs.pytorch.org/tutorials/beginner/dcgan_faces_tutorial.html).

### 27.4.4 · Le jeu ⏩

Imagine un jeu de territoires : chaque coup possible laisse à l'adversaire une meilleure réponse qui lui rapporte 5, 10 ou 20 territoires ; en supposant qu'il joue toujours au mieux, on choisit le coup qui ne lui laisse que 5. C'est le raisonnement **minimax**.

> 🧮 **Rappel maths — somme nulle, minimax et équilibre de Nash** — Un jeu est **à somme nulle** quand ce que gagne un joueur, l'autre le perd, quelle que soit l'issue : les gains s'additionnent à zéro (le poker sans commission en est un, même si le pot grossit : somme nulle ne veut pas dire « ressources en quantité fixe »). Avec une matrice des gains du joueur Ligne (lignes : ses coups ; colonnes : ceux de Colonne), Ligne joue prudemment le coup dont le **pire** gain est le meilleur (le **maximin**, $\max_i \min_j g_{ij}$) ; Colonne, le coup dont le **plus grand** gain laissé à Ligne est le plus petit (le **minimax**, $\min_j \max_i g_{ij}$). On a toujours maximin $\le$ minimax ; s'ils sont égaux, le couple de coups est un **point selle**. Exemple, la matrice des gains
>
> $$\begin{pmatrix} 2 & 4 \cr 1 & 0 \end{pmatrix}.$$
>
> Son maximin vaut $\max(2, 0) = 2$ et son minimax $\min(2, 4) = 2$ : point selle en (ligne 1, colonne 1). Un **équilibre de Nash** est un couple de stratégies où **aucun** joueur ne gagne à changer seul la sienne ; dans un jeu à somme nulle, c'est un point selle (au besoin entre stratégies tirées au hasard). L'ordre compte : $\max_D \min_G$ n'est pas $\min_G \max_D$, et la descente de gradient alternée ne sait pas toujours lequel elle résout (✏️ 27.2).

Le GAN est un tel jeu, sur des réseaux plutôt que sur une matrice :
$$\min_G \max_D \  V(D, G) = \mathbb E_{\mathbf{x} \sim p_{\text{data}}}[\ln D(\mathbf{x})] + \mathbb E_{\mathbf{z} \sim p_z}[\ln(1 - D(G(\mathbf{z})))].$$
$D$ veut $V$ grand (dire « vrai » aux vrais, « faux » aux faux), $G$ veut $V$ petit. $L_D$ ci-dessus est exactement $-V$ estimé sur un mini-batch. (Avec la loss non saturante, $G$ ne minimise plus exactement ce que $D$ maximise : le jeu n'est plus, à la lettre, à somme nulle.)

> ✋ **Arrête-toi — le meilleur verdict en un point** — En un point $\mathbf{x}$, les vrais sont deux fois plus fréquents que les faux. Le meilleur discriminateur possible, s'il ne voit que ce point, doit répondre quelle probabilité de « vrai » ? Et là où il n'y a que des faux ?
> Écris ta réponse avant de lire la suite.
>
> <details><summary>Réponse</summary>
>
> $\frac{2}{3}$ : sur trois échantillons qui tombent là, deux sont vrais. Là où il n'y a que des faux, 0. C'est la formule de $D^\ast$ ci-dessous, avec $a = 2b$.
>
> </details>

**Le discriminateur optimal.** Pour un générateur fixé, on peut maximiser $V$ point par point. En un $\mathbf{x}$ donné, avec $a = p_{\text{data}}(\mathbf{x})$ et $b = p_g(\mathbf{x})$, il faut maximiser $a \ln y + b \ln(1 - y)$ sur $y \in\thinspace ]0, 1[$ : la dérivée $\frac{a}{y} - \frac{b}{1-y}$ s'annule en $y = \frac{a}{a+b}$ (∂ 27.5). D'où
$$D^\ast(\mathbf{x}) = \frac{p_{\text{data}}(\mathbf{x})}{p_{\text{data}}(\mathbf{x}) + p_g(\mathbf{x})}.$$
Là où le générateur produit trop, $D^\ast < \frac{1}{2}$ ; là où il ne produit rien, $D^\ast = 1$ ; là où les deux densités sont égales, $D^\ast = \frac{1}{2}$.

![Deux densités et le discriminateur optimal qui les sépare](figures/discriminateur_optimal.png)

*À regarder : à droite,* $D^\ast$ *croise ½ exactement là où les deux courbes de gauche se croisent ; la manipulation du notebook (après 27.13) te laisse déplacer* $p_g$.

En remplaçant $D$ par $D^\ast$, la valeur du jeu devient $V(D^\ast, G) = -\ln 4 + 2\ \mathrm{JS}(p_{\text{data}} \parallel p_g)$, où $\mathrm{JS}$ est la **divergence de Jensen-Shannon** (`js_divergence` de ta librairie, ch. 6) : la moyenne des divergences KL de chaque distribution à leur mélange $m = \frac{1}{2}(p_{\text{data}} + p_g)$. Elle est positive, nulle seulement si $p_g = p_{\text{data}}$. Le meilleur générateur est donc celui qui reproduit **exactement** les données, et la valeur du jeu y vaut $-\ln 4$ (théorème 1 de Goodfellow et coll., 📄 27.10).

L'**équilibre de Nash** du GAN, $p_g = p_{\text{data}}$ et $D = \frac{1}{2}$, existe pour des réseaux de capacité infinie entraînés jusqu'au bout. Des réseaux réels, entraînés par petits pas alternés, peuvent osciller autour de lui sans l'atteindre (§27.7).

## 27.5 · Un GAN en action ⏩

Le plus petit GAN qui soit : des nombres tirés d'une gaussienne, un générateur et un discriminateur de deux couches cachées de 16 neurones, des mini-batches de 64. Regarde ce qui se passe epoch après epoch :

![Un GAN apprend une gaussienne 1D : l'histogramme orange des faux part de 0, glisse vers celui des vrais centré en −2, le dépasse en s'étalant, puis revient s'y caler ; D(x) en tirets s'aplatit vers ½ ; à droite, la loss de D se pose sur 2 ln 2 ≈ 1,386 et n'en bouge plus](figures/anim_gan_1d.gif)

*Regarde la loss de droite : dès l'epoch 5 elle est collée à 1,386, alors que l'histogramme des faux n'a pas fini de se recaler. — [version fixe](figures/anim_gan_1d.png) · [pas à pas](figures/anim_gan_1d_pas.png) · à ton rythme dans le notebook (cellule 🎞️)*

Les faux partent d'une petite tache près de 0, glissent vers les vrais, **dépassent** la cible en s'étalant (au début, le discriminateur n'a vu de faux que d'un côté de la cible : il apprend « de ce côté-là, c'est faux » et pousse tout vers l'autre), puis reviennent se caler. Pendant ce temps, $D(x)$ s'aplatit vers $\frac{1}{2}$ : quand les deux histogrammes se superposent, il ne sait plus trancher. Sur un nuage de points 2D, on voit la même trajectoire : une traînée près de l'origine qui rejoint le centre, le dépasse, s'allonge, puis revient (🎨 27.15).

On entraîne par mini-batches, mais le discriminateur de ces exemples reçoit **un** point et rend **une** probabilité : le mini-batch ne fait que moyenner les gradients. Il ne peut donc pas remarquer qu'un mini-batch entier est trop serré ; lui donner une statistique du mini-batch, c'est un remède contre l'effondrement de mode (§27.7.2).

> ⚠️ **Piège classique — 68 % en deux dimensions** — La règle des 68 % vaut pour **une** dimension. Pour une gaussienne 2D d'écart-type 1 dans chaque direction, la distance au centre suit une loi de Rayleigh : $P(r \le 1) = 1 - e^{-1/2} \approx 39$ %, et il faut un rayon d'environ 1,52 pour contenir 68 % des points (Q7).

> ⚠️ **Piège classique — la loss « idéale » vaut ln 2, pas 0,5** — On lit souvent que les losses d'un GAN devraient idéalement se stabiliser à 0,5. C'est la **sortie** de $D$ qui vaut idéalement $\frac{1}{2}$. Chaque terme de cross-entropy vaut alors $-\ln \frac{1}{2} = \ln 2 \approx 0{,}693$, et la loss de $D$ qui additionne vrais et faux vaut $2 \ln 2 \approx 1{,}386$ (✏️ 27.4, 📈 27.14). Une courbe qui se pose sur 0,69 (un seul terme) ou sur 1,39 (la somme) est donc à l'équilibre, pas en échec. Et une loss à l'équilibre ne garantit pas de bonnes images : un GAN se juge sur ses échantillons et des mesures comme le FID (§27.8).

## 27.6 · DCGAN ⏩

Pour des images, on prend des couches convolutives (ch. 21) : on parle de **DCGAN** (*Deep Convolutional GAN*). Le générateur part d'un petit tenseur ($7 \times 7$ pour MNIST, obtenu par une couche dense remise en forme) et double sa taille par des convolutions transposées ; le discriminateur fait le chemin inverse, par des convolutions de stride 2. Les tailles se suivent avec les formules du ch. 21 et du ch. 25 :
$$H_{\text{out}} = \left\lfloor \frac{H_{\text{in}} + 2p - k}{s} \right\rfloor + 1 \quad\text{(convolution)}, \qquad H_{\text{out}} = (H_{\text{in}} - 1)s - 2p + k + p_{\text{out}} \quad\text{(transposée)}.$$
Avec $k = 4$, $s = 2$, $p = 1$ : une convolution divise la taille par deux, une convolution transposée la double (✏️ 27.1).

> ✋ **Arrête-toi — combien d'étages ?** — Un discriminateur reçoit des images de $64 \times 64$ et n'utilise que des convolutions $k = 4$, $s = 2$, $p = 1$. Combien lui en faut-il pour arriver à des cartes de $4 \times 4$ ?
> Écris ta réponse avant de lire la suite.
>
> <details><summary>Réponse</summary>
>
> Quatre : $64 \to 32 \to 16 \to 8 \to 4$, chaque convolution divisant la taille par deux, puisque $\lfloor (H + 2 - 4)/2 \rfloor + 1 = H/2$ pour $H$ pair. C'est l'architecture du DCGAN d'origine, sur des visages de $64 \times 64$.
>
> </details>

### 27.6.1 · Des règles empiriques ⏩

L'article de Radford, Metz et Chintala (2016) a dégagé des règles qui rendent l'entraînement d'un GAN convolutif bien plus fiable. Les voici, telles que les donne l'article (la place de la batchnorm, avant l'activation, vient de son code et de l'usage) :
- **pas de pooling** : des convolutions de stride 2 dans $D$ pour réduire, des **convolutions transposées** de stride 2 dans $G$ pour agrandir ;
- **pas de couches denses cachées** : la première couche de $G$ (une multiplication de matrice remise en forme) et la sortie de $D$ (aplatie vers une seule valeur) sont les seules ;
- **batchnorm** partout, sauf sur la sortie de $G$ et sur l'entrée de $D$, entre la convolution et son activation ;
- **ReLU** dans $G$, **tanh** en sortie (donc des images ramenées dans $[-1, 1]$) ; **Leaky ReLU** de pente 0,2 dans **$D$** ;
- **Adam** avec un learning rate de $2 \cdot 10^{-4}$ et $\beta_1 = 0{,}5$ pour les deux réseaux, des mini-batches de 128, des poids initialisés selon $\mathcal{N}(0;\thinspace 0{,}02^2)$.

Ces règles servent de point de départ pour un modèle neuf ; un modèle déjà réglé se garde tel quel (🔬 27.21, facultatif, compare une architecture de 2016 à celle de Radford).

![Un DCGAN pour des images de 32 × 32 : le générateur part de 100 nombres, passe par un tenseur 256 × 4 × 4 et double trois fois la taille par des convolutions transposées ; le discriminateur fait le chemin inverse par trois convolutions, jusqu'à un seul logit](figures/dcgan.png)

*À regarder : les deux rangées se répondent, taille pour taille ; la batchnorm est partout sauf à la sortie de G et à l'entrée de D. Exemple dessiné pour la figure, nombres de canaux arbitraires.*

> 🕰️ **Mise à jour (2026) — agrandir sans damier** — **En 2018 :** préférer les convolutions transposées au suréchantillonnage. · **Aujourd'hui :** une convolution transposée dont le noyau n'est pas un multiple du stride produit souvent des motifs en **damier** ; on agrandit plutôt par un suréchantillonnage (au plus proche voisin) suivi d'une convolution, comme ProGAN et StyleGAN ; un noyau multiple du stride ($k = 4$, $s = 2$) limite le défaut sans l'interdire. · **Faut-il quand même l'apprendre ?** Oui : la convolution transposée reste partout (décodeurs, U-Net), et savoir d'où vient le damier aide à le corriger. · *Source :* A. Odena, V. Dumoulin et C. Olah, *Distill*, 2016, [doi:10.23915/distill.00003](https://doi.org/10.23915/distill.00003).

> 💼 **En entreprise** — Un GAN se règle à deux réseaux à la fois : chaque essai coûte deux fois plus, et une loss qui baisse ne dit rien de la qualité. On part d'une architecture publiée qui marche (le DCGAN du tutoriel PyTorch, StyleGAN2), on change une chose à la fois, et l'on suit à chaque epoch une **grille d'échantillons pour un bruit fixé** et une mesure (FID) sur un jeu de validation, en gardant un checkpoint complet (🛠️ 27.27).

## 27.7 · Les difficultés

Un GAN est un équilibre fragile : si l'un des deux réseaux prend trop d'avance, l'autre ne rattrape plus. Avec la loss minimax, un discriminateur trop fort renvoie au générateur des gradients presque nuls (la saturation, 🔬 27.18) ; un générateur trop rapide face à un discriminateur trop lent produit de mauvais échantillons que personne ne corrige (📈 27.14). Les hyperparamètres (learning rates, architecture, taille du bruit) changent tout, et il faut les chercher pour deux réseaux à la fois ; les architectures de référence donnent aux deux réseaux des tailles voisines.

> ⚠️ **Piège classique — « on ne sait rien prouver sur la convergence des GAN »** — C'est trop court. Goodfellow et coll. (2014) prouvent que $p_g$ converge vers $p_{\text{data}}$ si, à chaque étape, $D$ est entraîné jusqu'à son optimum et si les réseaux ont une capacité infinie. Heusel et coll. (2017) prouvent qu'avec des learning rates d'échelles différentes (TTUR), l'entraînement converge vers un équilibre de Nash **local**, sous des hypothèses de petits pas. Mescheder et coll. (2018) montrent qu'un GAN non régularisé ne converge pas toujours, même localement, et qu'une pénalité sur le gradient de $D$ aux données réelles (R1) l'y aide. Il n'existe pas de garantie **globale** pour des réseaux réels ([arXiv:1801.04406](https://arxiv.org/abs/1801.04406)).

> 🕰️ **Mise à jour (2026) — stabiliser l'entraînement** — **En 2018 :** des règles d'architecture, et un renvoi au WGAN. · **Aujourd'hui :** le **WGAN-GP** remplace la cross-entropy par une estimation de la distance de Wasserstein, avec une pénalité de gradient ([arXiv:1704.00028](https://arxiv.org/abs/1704.00028)) ; la **normalisation spectrale** borne la pente du discriminateur couche par couche ([arXiv:1802.05957](https://arxiv.org/abs/1802.05957)) ; la **pénalité R1** est celle de StyleGAN2 ; TTUR donne à chaque réseau son learning rate. · **Faut-il quand même l'apprendre ?** Oui : ces techniques réparent les défauts que tu vas provoquer dans le notebook. · *Source :* les articles cités.

### 27.7.1 · Les grandes images ⏩

Sur des images de $1\ 000 \times 1\ 000$ pixels (3 millions de nombres en couleur), le discriminateur sépare vrais et faux sans effort, et ses gradients, qui portent sur des millions de pixels à la fois, n'indiquent plus de direction utile au générateur ; le calcul et la mémoire explosent aussi (🧮 27.7).

> 🕰️ **Mise à jour (2026) — la croissance progressive** — **En 2018 :** la **croissance progressive** (Karras et coll., 2018) commence à $4 \times 4$ et double la résolution par étapes jusqu'à $1\ 024 \times 1\ 024$ ; chaque étape ajoute des couches côté haute résolution (la sortie de $G$, l'entrée de $D$), introduites **en fondu** (un poids $\alpha$ passe de 0 à 1), et l'essentiel du calcul se fait sur de petites images. · **Aujourd'hui :** StyleGAN2 l'a abandonnée pour une architecture de taille fixe, et la diffusion travaille dans l'espace latent d'un autoencodeur. · **Faut-il quand même l'apprendre ?** L'idée seulement : du grossier vers le fin revient partout. · *Source :* [arXiv:1710.10196](https://arxiv.org/abs/1710.10196), [arXiv:1912.04958](https://arxiv.org/abs/1912.04958).

### 27.7.2 · L'effondrement de mode

Un générateur peut trouver **un** échantillon que le discriminateur accepte, et ne plus produire que lui, quel que soit le bruit : il a fait ce qu'on lui demandait (tromper $D$), pas ce qu'on voulait (imiter toute la variété des données). On parle d'**effondrement de mode** (*mode collapse*) **total** quand tous les échantillons se ressemblent, **partiel** quand le générateur ne couvre que quelques-uns des groupes de données, le cas le plus fréquent (un DCGAN mal réglé qui ne dessine presque que des 1).

> ✋ **Arrête-toi — et ensuite ?** — Les données forment huit groupes ; le générateur n'en produit plus qu'un. Sur ce groupe, le discriminateur optimal $D^\ast$ est-il au-dessus ou en dessous de ½ ? Que va faire le générateur ?
> Écris ta réponse avant de lire la suite.
>
> <details><summary>Réponse</summary>
>
> En dessous : les faux y sont huit fois trop nombreux ($p_g > p_{\text{data}}$), donc $D^\ast < \frac{1}{2}$. Le discriminateur apprend à rejeter ce groupe, et le générateur, poussé hors de là, part vers un autre groupe… que $D$ rejettera à son tour.
>
> </details>

![À gauche, un GAN au discriminateur ordinaire : son nuage orange ne couvre qu'un des huit groupes bleus de l'anneau et saute d'un groupe à l'autre tous les quelques centaines de pas ; à droite, le même GAN dont le discriminateur voit aussi l'écart-type du mini-batch finit par couvrir les huit groupes](figures/anim_effondrement.gif)

*Suis le nuage orange de gauche : il ne reste jamais longtemps sur le même groupe, l'entraînement tourne en rond autour de l'anneau. — [version fixe](figures/anim_effondrement.png) · [pas à pas](figures/anim_effondrement_pas.png) · à ton rythme dans le notebook (cellule 🎞️)*

![Un mélange de six gaussiennes, puis deux générateurs effondrés](figures/effondrement.png)

*À regarder : l'effondrement partiel (deux modes sur six) et total (un point) ; c'est ce que mesure le nombre de modes couverts de 🔬 27.24.*

> ⚠️ **Piège classique — le « mode » d'effondrement de mode** — Le mode n'est pas « une manière de fonctionner » : c'est celui des statistiques, un **pic** de la distribution des données (un chiffre de MNIST, une gaussienne d'un mélange). Et un générateur effondré ne « cesse pas d'apprendre » : $D$ rejette le mode surreprésenté, $G$ saute vers un autre, et l'entraînement peut **tourner en rond**, comme dans l'animation. Le remède qui mesure la diversité du mini-batch est la **discrimination par mini-batch** (Salimans et coll., 2016, [arXiv:1606.03498](https://arxiv.org/abs/1606.03498)) ; la couche d'écart-type par mini-batch de ProGAN en est la version simple.

Comment le voir ? Sur des données jouets, en comptant les groupes couverts (🔬 27.24) ; sur des images, avec un classifieur qui donne la classe de chaque échantillon (l'histogramme des chiffres générés), ou un recall génératif bas (§27.8). Les remèdes : donner à $D$ une statistique du mini-batch (écart-type par mini-batch), une loss de Wasserstein avec pénalité de gradient, un bruit plus riche, des learning rates mieux équilibrés.

## 27.8 · Mesurer un générateur

Juger ses GAN à l'œil ne suffit pas. On veut des nombres : comparer deux réglages, suivre l'entraînement, savoir quand s'arrêter. On compare alors deux **distributions**, celle des données et celle des échantillons.

**La distance de Wasserstein en 1D.** Imagine chaque échantillon comme des tas de sable sur une droite : la distance de Wasserstein-1 (*earth mover's distance*) est le travail minimal pour déplacer un tas sur l'autre. En 1D, le meilleur plan de transport est simple : on trie les deux échantillons et on apparie le plus petit avec le plus petit, et ainsi de suite.

> ✋ **Arrête-toi — déplacer du sable** — Deux échantillons de deux nombres, $u = (4, 1)$ et $v = (2, 2)$, chaque nombre pesant $\frac{1}{2}$. Quel est le travail minimal pour transformer l'un en l'autre ?
> Écris ta réponse avant de lire la suite.
>
> <details><summary>Réponse</summary>
>
> Triés, $(1, 4)$ et $(2, 2)$ : on déplace 1 vers 2 (distance 1) et 4 vers 2 (distance 2), chacun de poids ½, soit $\frac{1 + 2}{2} = 1{,}5$.
>
> </details>

C'est aussi l'aire entre les deux fonctions de répartition. Pour deux échantillons de même taille $n$ :
$$W_1(u, v) = \frac{1}{n}\sum_{i=1}^{n} \bigl| u_{(i)} - v_{(i)} \bigr|.$$
Contrairement à la loss du GAN, elle mesure **où** sont les échantillons, et elle reste informative même quand les deux distributions ne se recouvrent pas (🔨 27.11).

![La distance de Wasserstein 1D, aire entre deux fonctions de répartition](figures/wasserstein.png)

*À regarder : l'aire orange entre les deux escaliers ; chaque marche décalée d'une distance* $d$ *y ajoute* $d/n$.

**La distance de Fréchet et le FID.** En grande dimension, on résume chaque ensemble par une gaussienne : sa moyenne $\boldsymbol{\mu}$ et sa matrice de covariance $\boldsymbol{\Sigma}$ (ch. 2, ch. 12). La distance de Fréchet (ou de Wasserstein-2) entre deux gaussiennes a une formule fermée :
$$d_F^2 = \lVert \boldsymbol\mu_1 - \boldsymbol\mu_2 \rVert^2 + \operatorname{Tr}\Bigl(\boldsymbol\Sigma_1 + \boldsymbol\Sigma_2 - 2\bigl(\boldsymbol\Sigma_1 \boldsymbol\Sigma_2\bigr)^{1/2}\Bigr).$$
Le premier terme compare les centres, le second les étalements et les orientations. Le **FID** (*Fréchet Inception Distance*, M. Heusel et coll., 2017, [arXiv:1706.08500](https://arxiv.org/abs/1706.08500)) applique cette formule non aux pixels mais aux **features** d'un réseau entraîné (les 2 048 valeurs de l'avant-dernière couche d'Inception v3) : deux images proches pour ce réseau ont des features proches. Plus le FID est petit, mieux c'est ; 0 pour deux échantillons de la même distribution, à l'aléa près. Dans le notebook, faute d'Inception, tu prendras les features d'un petit CNN entraîné sur MNIST (🔨 27.22, 📦 27.23).

> 🧮 **Rappel maths — la trace et la racine carrée d'une matrice** — La **trace** $\operatorname{Tr}(\mathbf{A})$ est la somme des éléments diagonaux d'une matrice carrée ; c'est aussi la somme de ses valeurs propres. Une matrice de covariance est symétrique et à valeurs propres positives ou nulles (ch. 12) : $\boldsymbol{\Sigma} = \mathbf{Q}\boldsymbol{\Lambda}\mathbf{Q}^\top$, et sa **racine carrée** $\boldsymbol{\Sigma}^{1/2} = \mathbf{Q}\boldsymbol{\Lambda}^{1/2}\mathbf{Q}^\top$ est la matrice dont le carré redonne $\boldsymbol{\Sigma}$. Le produit $\boldsymbol\Sigma_1\boldsymbol\Sigma_2$ n'est pas symétrique en général, mais il a les mêmes valeurs propres que $\boldsymbol\Sigma_1^{1/2}\boldsymbol\Sigma_2\boldsymbol\Sigma_1^{1/2}$, réelles et positives ou nulles, et $\operatorname{Tr}\bigl((\boldsymbol\Sigma_1\boldsymbol\Sigma_2)^{1/2}\bigr) = \sum_i \sqrt{\lambda_i(\boldsymbol\Sigma_1\boldsymbol\Sigma_2)}$ : les valeurs propres suffisent (les arrondis peuvent en rendre de minuscules négatives, ou des parties imaginaires infimes, qu'on ramène à 0).
> <details><summary>Le cas diagonal, et un exemple</summary>
>
> Pour des covariances **diagonales**, tout se simplifie : $d_F^2 = \lVert \boldsymbol\mu_1 - \boldsymbol\mu_2 \rVert^2 + \sum_j (\sigma_{1j} - \sigma_{2j})^2$, avec $\sigma_{1j}$ et $\sigma_{2j}$ les écarts-types. Exemple : $\boldsymbol\Sigma_1 = \operatorname{diag}(9, 1)$ et $\boldsymbol\Sigma_2 = \operatorname{diag}(1, 1)$, mêmes moyennes : $9 + 1 + 1 + 1 - 2(3 + 1) = 4 = (3 - 1)^2 + (1 - 1)^2$.
>
> </details>

**Precision et recall génératifs.** Un seul nombre mêle deux qualités différentes : la **fidélité** (chaque échantillon ressemble-t-il à une vraie donnée ?) et la **diversité** (le générateur couvre-t-il toute la variété des données ?). T. Kynkäänniemi et coll. (2019, [arXiv:1904.06991](https://arxiv.org/abs/1904.06991)) les séparent en une **precision** (la part des échantillons qui tombent près de vraies données) et un **recall** (la part des vraies données qui ont un échantillon près d'elles), dans un espace de features. Un générateur effondré sur un seul chiffre parfait a une precision haute et un recall bas (🔁 R2).

> 🕰️ **Mise à jour (2026) — évaluer un générateur** — **En 2018 :** le jugement visuel. · **Aujourd'hui :** le FID est la mesure standard depuis 2017, complété par la precision et le recall génératifs ; il dépend du nombre d'échantillons (biaisé vers le haut sur peu d'images : on compare toujours au même nombre, souvent 50 000) et des features d'Inception, qui jugent mal des images loin d'ImageNet ; Stein et coll. (2023) recommandent des features auto-supervisées comme celles de DINOv2. · **Faut-il quand même l'apprendre ?** Oui : coder la formule oblige à comprendre ce qu'elle compare, et le FID reste le nombre qu'on te demandera en entretien. · *Source :* [arXiv:1706.08500](https://arxiv.org/abs/1706.08500) ; [arXiv:2306.04675](https://arxiv.org/abs/2306.04675).

## 27.9 · Le GAN conditionnel

Pour un jardin adapté à **cet** endroit ou un fauteuil pour **ce** salon, il faut choisir ce que l'on génère. Un **GAN conditionnel** (M. Mirza et S. Osindero, 2014, [arXiv:1411.1784](https://arxiv.org/abs/1411.1784)) donne la même information $y$ (un label, un texte, une image) aux deux réseaux : le générateur reçoit $(\mathbf{z}, y)$, le discriminateur juge des couples $(\mathbf{x}, y)$, et un vrai 7 présenté avec le label 3 devient un « faux ». Le moyen le plus simple d'injecter un label : un **embedding** (ch. 24) appris, concaténé au bruit dans $G$, et transformé en un canal supplémentaire de l'image dans $D$ (📦 27.25). C'est l'ancêtre direct du conditionnement par le texte des modèles d'images actuels. CycleGAN (J.-Y. Zhu et coll., 2017), lui, transforme une photo en tableau sans paires d'exemples : deux GAN, et une contrainte de **cohérence cyclique** (aller puis revenir doit redonner l'image de départ).

## 27.10 · Les GAN aujourd'hui

> 🕰️ **Mise à jour (2026) — la place des GAN** — **En 2018 :** les GAN, méthode phare de génération, loin devant le VAE. · **Aujourd'hui :** depuis 2021, les modèles de **diffusion** battent les GAN sur ImageNet ([arXiv:2105.05233](https://arxiv.org/abs/2105.05233)), plus variés et plus stables. Les GAN restent utiles pour aller **vite** (super-résolution, temps réel), comme **loss adversariale** d'appoint (les autoencodeurs de la diffusion latente ont un discriminateur) et pour **distiller** une diffusion en un à quatre pas ([arXiv:2311.17042](https://arxiv.org/abs/2311.17042)). · **Faut-il quand même l'apprendre ?** Oui : la boucle à deux réseaux et les distances entre distributions servent bien au-delà des GAN ; la diffusion est le sujet de B5. · *Source :* les articles cités.

![Trois façons de générer : le VAE décode un code tiré de N(0, I) en une passe, le GAN fait de même avec un générateur appris contre un discriminateur, la diffusion part du bruit pur et applique T fois un débruiteur ; trois pastilles par critère : le VAE perd la fidélité, le GAN la diversité, la diffusion la vitesse](../../annexes/figures/trois_facons_de_generer.png)

*À regarder : chaque famille perd un des trois critères ; le GAN, net et rapide, paie en diversité (l'effondrement de mode du §27.7.2). L'arbre de décision complet est dans `annexes/quel_modele_quand.md` (section 4).*

<details>
<summary>📚 Pour aller plus loin — GAN, VAE et diffusion en un tableau (≈ 1 min)</summary>

| | GAN | VAE (ch. 25) | Diffusion (B5) |
|---|---|---|---|
| Ce qu'on entraîne | deux réseaux en compétition | un encodeur et un décodeur, une seule loss | un réseau qui retire du bruit, une seule loss |
| Génération | un passage, très rapide | un passage, très rapide | des dizaines de passages (moins après distillation) |
| Qualité des images | nette | souvent floue | nette |
| Diversité | risque d'effondrement de mode | bonne | très bonne |
| Stabilité de l'entraînement | délicate | bonne | bonne |
| Encodeur (image → code) | non | oui | pas directement |

</details>

> 🕰️ **Mise à jour (2026) — signaler les contenus générés** — **En 2018 :** la question n'était pas posée. · **Aujourd'hui :** dans l'Union européenne, l'AI Act (art. 50) impose aux fournisseurs de systèmes génératifs de **marquer** leurs sorties de façon détectable par une machine, et aux déployeurs qui diffusent un *deepfake* dans un cadre professionnel de le **signaler** (obligations allégées pour une œuvre manifestement artistique, satirique ou fictive) ; côté technique, la norme **C2PA** attache au fichier une provenance signée. · **Faut-il quand même l'apprendre ?** Oui : qui entraîne ou déploie un générateur doit savoir ce qu'il doit signaler (⚖️ 27.9). · *Source :* [règlement (UE) 2024/1689, art. 50](https://eur-lex.europa.eu/eli/reg/2024/1689/oj) ; [c2pa.org](https://c2pa.org/).
> <details><summary>Les dates d'application et les filigranes</summary>
>
> Ces obligations s'appliquent depuis le 2 août 2026, avec un délai jusqu'au 2 décembre 2026 pour le marquage des systèmes déjà sur le marché (règlement (UE) 2026/1744, dit « omnibus numérique ») ; des lignes directrices de la Commission et un code de bonnes pratiques volontaire les accompagnent. Des filigranes invisibles sont aussi intégrés par plusieurs générateurs.
>
> </details>

## Les pièges classiques ⚠️ (récapitulatif)

<details>
<summary>Le tableau des onze pièges (≈ 3 min)</summary>

| Piège | Exemple | Ce qu'il faut faire |
|---|---|---|
| Oublier `detach()` à l'étape de $D$ | `D(fake)` dans `loss_d` : « backward through the graph a second time » si `fake` resert à l'étape de $G$ ; sinon, des gradients en trop dans $G$ | `D(fake.detach())` à l'étape de $D$, `D(fake)` à l'étape de $G$ |
| Entraîner $G$ avec le label « faux » | `bce(D(fake), zeros)` minimisé par $G$ : il apprend à être **repéré** | le label 1 pour l'étape de $G$ (loss non saturante) |
| Oublier un `zero_grad()` | les gradients s'accumulent d'une itération à l'autre ; $D$ reçoit aussi ceux de l'étape de $G$ | `opt_d.zero_grad()` avant `loss_d.backward()`, `opt_g.zero_grad()` avant `loss_g.backward()` |
| Une sigmoïde en sortie de $D$ et `BCEWithLogitsLoss` | la sigmoïde est appliquée deux fois ; la loss ne descend jamais sous un plancher | un logit en sortie de $D$ et `BCEWithLogitsLoss`, ou une sigmoïde et `BCELoss` |
| Des images dans $[0, 1]$ et une tanh en sortie de $G$ | $D$ distingue les faux à leurs pixels négatifs | ramener les images dans $[-1, 1]$ : `x * 2 - 1` |
| Attendre une loss de 0,5 | « la loss de $D$ vaut 1,39, l'entraînement a raté » | à l'équilibre, $\ln 2$ par terme, $2 \ln 2$ pour la somme ; juger sur les images et le FID |
| Juger un GAN à sa loss | une loss de $G$ qui baisse pendant un effondrement de mode | une grille d'échantillons pour un bruit fixé, et une mesure (FID, modes couverts) |
| Une loss du générateur qui sature | loss minimax et SGD : $D(G(\mathbf{z})) \to 0$ dès le début, le générateur ne bouge plus | loss non saturante ; un optimiseur comme Adam ; des learning rates équilibrés |
| Générer en mode `train()` | les batchnorms utilisent les statistiques du mini-batch : l'image d'un $\mathbf{z}$ dépend des autres | `G.eval()` et `torch.no_grad()` pour générer |
| Comparer des FID calculés différemment | deux nombres de 50 000 et de 1 000 échantillons, ou des features différentes | même extracteur, même nombre d'échantillons, même jeu de référence |
| Un checkpoint incomplet | reprendre avec les seuls poids : les moments d'Adam et les générateurs aléatoires repartent de zéro | sauver $G$, $D$, les deux optimiseurs, l'epoch et les états aléatoires |

</details>

## Liens avec les autres chapitres 🔗

- **Ch. 3** : la matrice de confusion des verdicts du discriminateur ; la precision et le recall, réutilisés pour juger un générateur.
- **Ch. 6** : la cross-entropy binaire, la divergence KL et la divergence de Jensen-Shannon, qui est la valeur du jeu au discriminateur optimal.
- **Ch. 12** : la matrice de covariance et ses valeurs propres, dans la distance de Fréchet.
- **Ch. 17 à 20** : sigmoïde, tanh, Leaky ReLU, Adam, batchnorm ; `train()` et `eval()`.
- **Ch. 21 et 25** : convolutions de stride 2 et convolutions transposées ; le VAE, l'autre générateur, et l'interpolation latente (`interpolate_latents`).
- **Ch. 23 et 24** : le checkpoint complet ; le partage des couches ; le classifieur CNN qui fournit les features du FID.
- **Ch. 26** : l'auto-apprentissage, un autre jeu où l'adversaire évolue avec soi.
- **Mini-projet MP6 et bonus B5** : ta distance de Fréchet comparera le DCGAN, le VAE et un modèle de diffusion.

## Guide de lecture et de travail

**Lecture.** Toute la fiche est lue par tous les parcours ; les sections marquées ⏩ sont celles qu'exercent les exercices du **parcours rapide** (il laisse de côté §27.2.1 à §27.2.3, l'introduction de §27.7 et §27.7.2, que les quiz suffisent à travailler). Réponds à chaque ✋ avant de déplier sa réponse, et recopie la boucle du §27.4.3 dans une cellule pour l'essayer.

**Travail.** ✏️ 27.3 avant 27.12, ✏️ 27.4 avant les 🔮 27.13 et 📈 27.14, ✏️ 27.1 avant le DCGAN de 27.20. Le notebook suit deux phases : les GAN jouets (1D, 2D), où tout s'entraîne en quelques secondes, puis les DCGAN sur MNIST et Fashion-MNIST, avec leur évaluation. Les questions « dans tes notes » vont dans ta copie `06_mes_reponses.md`.

## Pour aller plus loin

<details>
<summary>📚 Pour aller plus loin — lectures (≈ 1 min)</summary>

- I. Goodfellow, « NIPS 2016 Tutorial: Generative Adversarial Networks », [arXiv:1701.00160](https://arxiv.org/abs/1701.00160) : le tutoriel de l'inventeur, avec la loss non saturante, l'effondrement de mode et les astuces d'entraînement.
- Le tutoriel officiel [DCGAN de PyTorch](https://docs.pytorch.org/tutorials/beginner/dcgan_faces_tutorial.html) : la boucle de la fiche (avec une sigmoïde et `BCELoss`), sur des visages.
- A. Radford, L. Metz et S. Chintala, « Unsupervised Representation Learning with Deep Convolutional Generative Adversarial Networks », ICLR 2016, [arXiv:1511.06434](https://arxiv.org/abs/1511.06434) : les règles du DCGAN, et l'arithmétique dans l'espace latent.
- M. Heusel et coll., « GANs Trained by a Two Time-Scale Update Rule Converge to a Local Nash Equilibrium », NeurIPS 2017, [arXiv:1706.08500](https://arxiv.org/abs/1706.08500) : TTUR et la définition du FID.
- T. Karras et coll., « Analyzing and Improving the Image Quality of StyleGAN », CVPR 2020, [arXiv:1912.04958](https://arxiv.org/abs/1912.04958) : l'état de l'art des GAN d'images, et ce qui a remplacé la croissance progressive.

</details>

<details>
<summary>📖 Si tu lis Glassner — chapitre 27 (vol. 2, p. 1558-1602)</summary>

**Correspondance.** Les sections 27.1 à 27.7.2 de la fiche portent les numéros du livre ; les §27.8 (mesurer un générateur), §27.9 (le GAN conditionnel) et §27.10 (les GAN aujourd'hui) n'y figurent pas. Le livre n'a ni formule ni code : la fiche ajoute les losses et leur valeur à l'équilibre, le discriminateur optimal, la boucle PyTorch, les vraies règles de Radford, les distances de Wasserstein et de Fréchet.

**Ce que le livre fait autrement.** Il raconte l'idée avec Glenn le faussaire et Dawn l'inspectrice (des billets de 10 000 « Solars »), et une figure des **quatre verdicts** où chaque case dit qui apprend : personne pour un vrai positif, $D$ pour un faux négatif ou un faux positif, $G$ pour un vrai négatif ; il en tire un round d'apprentissage en quatre temps (§27.2.2, §27.2.3), que la fiche remplace dès le départ par la boucle standard. Il construit trois modèles Keras (dont le modèle combiné, $D$ gelé par `trainable = False`), un jeu de territoires pour le minimax, et l'expérience du nuage de 10 000 points centré en $(5, 5)$ (un générateur 4 → 16 → 2 qui reçoit, selon le texte, 4 nombres uniformes ; le code de l'auteur tire un bruit gaussien). Son DCGAN pour MNIST vient d'un dépôt GitHub (Gildenblat, 2016) : 100 nombres → une couche dense de 1 024 → une couche dense de **6 272** neurones ($7 \times 7 \times 128$) → deux fois « suréchantillonnage puis convolution », des tanh partout, du max-pooling dans $D$ ; il rapporte qu'y appliquer les règles de Radford l'a dégradé. Il décrit en détail la croissance progressive pour les grandes images.

**Le livre, corrigé.** Les encadrés de la fiche d'origine, résumés ; le texte complet est dans `annexes/errata_livre.md#ch27`.

> ⚠️ **Le livre, corrigé — des données « autant qu'on veut »** — §27.1 : les échantillons n'apportent pas plus d'information que les données d'entraînement (piège du §27.1).

> ⚠️ **Le livre, corrigé — ce qu'il faut pour être un générateur** — §27.2.1 : un faux vin ou un tableau « par essais et erreurs » ne s'entraîne pas comme un GAN ; le générateur reçoit un gradient, il doit être dérivable (§27.2.1).

> ⚠️ **Le livre, corrigé — le round en quatre temps** — §27.2.3 : ni la boucle standard, ni le code qu'il cite ; aucun seuil ne décide qui apprend (piège du §27.2.3). Le notebook de l'auteur garde l'ordre en quatre temps, mais chaque étape apprend de tout son mini-batch.

> ⚠️ **Le livre, corrigé — Antagonistic, non : Adversarial** — §27.3 : l'article s'intitule « Generative Adversarial Nets » ; le nom ne vient pas d'« antagonistic ».

> ⚠️ **Le livre, corrigé — le VAE est au ch. 25** — §27.4.2 : pas au « ch. 24 » ; les mini-batches sont aux ch. 18 et 19, pas au « ch. 8 ».

> ⚠️ **Le livre, corrigé — le poker** — §27.4.4 : le poker sans commission est l'exemple type du jeu à somme nulle, même si le pot grossit (encadré 🧮 du §27.4.4).

> ⚠️ **Le livre, corrigé — le discriminateur ne voit pas le mini-batch** — §27.5 : son discriminateur juge un point à la fois ; c'est la discrimination par mini-batch, plus tard, qui lui donne une statistique du mini-batch (§27.5).

> ⚠️ **Le livre, corrigé — 68 % dans un cercle de rayon 1** — §27.5 : en 2D, 39 % seulement (piège du §27.5).

> ⚠️ **Le livre, corrigé — la loss « idéale » vaut ln 2, pas 0,5** — §27.5, fig. 27.21 : ses courbes, qui tracent chacune un terme de cross-entropy et se posent vers 0,69, sont à l'équilibre (piège du §27.5).

> ⚠️ **Le livre, corrigé — la légende de la fig. 27.22** — elle annonce le générateur en haut ; le dessin le montre en bas.

> ⚠️ **Le livre, corrigé — les règles de Radford** — §27.6.1 : Adam à $10^{-3}$ pour $G$ et $10^{-4}$ pour $D$, « Leaky ReLU dans le générateur » et une convolution transposée qui « agrandit après la convolution » : l'article dit $2 \cdot 10^{-4}$ et $\beta_1 = 0{,}5$ pour les deux, Leaky ReLU dans le **discriminateur**, et une convolution transposée intercale des zéros **puis** convolue (§27.6.1).

> ⚠️ **Le livre, corrigé — « aucune preuve de convergence »** — §27.7 : des résultats existent, sous hypothèses (piège du §27.7).

> ⚠️ **Le livre, corrigé — un discriminateur « plus puissant »** — §27.5 puis §27.7 : la seconde consigne (les deux réseaux à égalité) est la bonne (🔮 27.17).

> ⚠️ **Le livre, corrigé — la croissance progressive** — §27.7.1 : les couches arrivent côté haute résolution, en fondu, et la résolution double à chaque étape (512 puis 1 024, pas 128) (encadré 🕰️ du §27.7.1).

> ⚠️ **Le livre, corrigé — « modal collapse » et ce qui se passe ensuite** — §27.7.2 : *mode collapse*, au sens statistique ; le générateur saute de mode en mode au lieu de « cesser d'apprendre » ; le remède décrit est la discrimination par mini-batch, pas le WGAN ; le « scénario Helvetica » est bien un clin d'œil de Goodfellow et coll. à *Look Around You* (piège du §27.7.2).

**Coquilles et renvois.** Voir `annexes/errata_livre.md#ch27`.

</details>
