# B5 · Modèles de diffusion : un DDPM minimal — fiche de cours

> **Ce que tu sauras faire.** Presque tous les générateurs d'images d'aujourd'hui abîment les données avec du bruit gaussien, pas à pas, puis entraînent un réseau à **défaire un pas de bruit** ; enchaîné depuis du bruit pur, ce débruitage génère. Tu dérives ses deux formules, tu les codes en NumPy, tu entraînes un petit **U-Net** sur MNIST, tu l'accélères (**DDIM**), tu le guides (**guidance sans classifieur**) et tu l'évalues face au VAE et au GAN. Chapitre propre au workbook : cette fiche est le cours.

| | |
|---|---|
| **Livre** | — (chapitre propre au workbook ; sections 205.1 à 205.9, 205 = bonus B5) |
| **Temps total estimé** | ≈ 20 h : la fiche ≈ 1 h 10 (ses ✋ et ses animations compris), exercices ≈ 18 h, 19 flashcards ≈ 0,6 h ; parcours rapide ≈ 11 h |
| **Prérequis** | ch. 2 et 4 (variance d'une somme, Bayes) · ch. 19 à 21 (AdamW, moyenne mobile, boucle PyTorch, convolutions) · ch. 25 (débruiteur, VAE, ELBO) · ch. 27 (distance de Fréchet) · B3 (encodage sinusoïdal, ViT) |
| **Fichiers du chapitre** | `02_exercices.md` (quiz, rappels, papier, réflexion, entretien) · `03_notebook.ipynb` · `04_indices.md` · `05_solutions.md` et `05_solutions.ipynb` · `06_mes_reponses.md` · `flashcards.csv` |
| **mylearn** | `diffusion.py` (NumPy) : les plannings et `noise_schedule` (B5.12), `q_sample` (B5.14), le posterior et $\hat{\mathbf{x}}_ 0$ (B5.16), `ddpm_step` et `ddim_step` (B5.17) ; il réutilise ta `positional_encoding` (B3) et ta distance de Fréchet (ch. 27) |

**Dans l'ordre 2026** : ce chapitre vient après le ch. 27 (les GAN) et clôt la piste générative ouverte au ch. 25, dont il reprend le débruiteur et l'espace latent ; il prépare la synthèse du checkpoint CP6, qui compare les trois familles, après le ch. 26 et B8 (l'apprentissage par renforcement).

## Feuille de route

**Objectif en une phrase :** passer de « une diffusion, c'est du débruitage » à « je sais écrire ses pas, entraîner un petit modèle, l'accélérer, le guider et le mesurer ». **Temps :** ≈ 20 h ; parcours rapide ≈ 11 h.

1. ☐ **Lis** §205.1 et §205.2 (réponds à chaque ✋ avant de déplier ; regarde l'animation) → quiz Q1 à Q3, 🗣️ B5.9 → ✏️ B5.2, B5.3, ∂ B5.6.
2. ☐ **Lis** §205.3 et §205.4 → quiz Q4 à Q6, rappels R1 et R3 → ∂ B5.7 → **notebook** partie A jusqu'à B5.16.
3. ☐ **Lis** §205.5 et §205.6 → quiz Q7, Q8 → ✏️ B5.4, B5.5 → **notebook** B5.17 et B5.18, puis la partie B (les jouets 2D).
4. ☐ **Lis** §205.7 et §205.8 → quiz Q9, Q10, rappel R2 → ✏️ B5.1, ⚖️ B5.10 → **notebook** partie C jusqu'à B5.25 (ton U-Net, son entraînement, DDPM contre DDIM).
5. ☐ **Lis** §205.9 → quiz Q11, 🧮 B5.8, 📄 B5.11 → **notebook** B5.26 à B5.31 (guidance, mémorisation, comparaison, script, défi), puis la **partie 0** en fin de notebook : reporte tes réponses courtes.
6. ☐ **Entretien** B5.E1 à B5.E5 à voix haute, une minute chacune, puis les **flashcards** (10 min par jour jusqu'au checkpoint).

Si tu bloques : 15 minutes, puis `04_indices.md`. Les encadrés repliés se sautent sans dommage.

<details>
<summary>Quel exercice pour quelle section (tableau de correspondance)</summary>

| Section | Quiz 🧠 et rappels 🔁 | Papier ✏️ ∂ 🧮 et réflexion | Notebook | Entretien 💼 |
|---|---|---|---|---|
| 205.1 L'idée | Q1, R3 | B5.9 | | E1 |
| 205.2 Le processus direct | Q2, Q3 | B5.2, B5.3, B5.6, B5.11 | B5.12, B5.13, B5.14, B5.15, B5.22 | |
| 205.3 Le processus inverse et la loss | Q4, R3 | B5.7, B5.11 | B5.16, B5.19, B5.23 | E1, E2 |
| 205.4 Le débruiteur | Q5, Q6, R1 | B5.11 | B5.19, B5.21 | |
| 205.5 Échantillonnage DDPM | Q7 | B5.4, B5.7, B5.11 | B5.16, B5.17, B5.18, B5.19, B5.22, B5.24 | E1 |
| 205.6 Accélérer | Q7, Q8 | B5.5, B5.8 | B5.17, B5.18, B5.24, B5.25, B5.30, B5.31 | E3 |
| 205.7 Conditionner | Q9 | B5.1 | B5.26, B5.27 | E4 |
| 205.8 Évaluer | Q10, R2 | B5.10 | B5.25, B5.28, B5.29, B5.31 | |
| 205.9 Paysage actuel | Q11 | B5.8, B5.10 | B5.20 | E3, E5 |

</details>

## Objectifs d'apprentissage

À la fin de ce chapitre, tu sais :
1. **Dériver** la forme fermée $q(\mathbf x_t \mid \mathbf x_0)$ et le posterior $q(\mathbf x_{t-1} \mid \mathbf x_t, \mathbf x_0)$, et **calculer** à la main un pas DDPM et un pas DDIM.
2. **Implémenter** en NumPy les plannings de bruit, le bruitage et les pas d'échantillonnage, et les **tester** par leurs propriétés (l'aller-retour exact avec le vrai bruit).
3. **Écrire** et **entraîner** en PyTorch un petit U-Net conditionné par le pas de temps, avec une moyenne exponentielle des poids.
4. **Accélérer** l'échantillonnage par DDIM et **mesurer** le compromis entre qualité et nombre de pas.
5. **Conditionner** la génération par une classe et **régler** la guidance sans classifieur.
6. **Évaluer** un générateur (distance de Fréchet, plus proches voisins) et le **comparer** au VAE et au GAN.
7. **Situer** le DDPM dans le paysage actuel : diffusion latente, transformers de diffusion, flow matching.

> 🎯 **Où tu vas t'en servir**
> - **Mini-projet :** pas de mini-projet pour un bonus, mais 📦 B5.29 évalue ton DDPM avec le code du MP6 (`genbench`), face au VAE et au DCGAN ; la synthèse de CP6 compare les trois familles.
> - **Entretien :** « explique un modèle de diffusion, de l'entraînement à la génération » (💼 B5.E1), « pourquoi prédire le bruit ? » (B5.E2), « comment accélérer l'échantillonnage ? » (B5.E3), « qu'est-ce que la guidance sans classifieur ? » (B5.E4), « diffusion ou flow matching ? » (B5.E5).
> - **Métier :** lire les réglages d'un pipeline de génération (`num_inference_steps`, `guidance_scale`) et chiffrer leur coût ; vérifier qu'un bon score ne cache pas de copie.
> - **Ce que tu sauras montrer :** une librairie NumPy des pas DDPM et DDIM testée contre diffusers, un U-Net entraîné en quelques minutes de CPU qui génère des chiffres, et un script `sample.py` reproductible.
> - **Si tu n'as que 20 minutes ce soir :** ✏️ B5.1, 🗣️ B5.9, les dix premières flashcards.

## L'essentiel en 10 lignes

1. Un **modèle de diffusion** apprend à **débruiter** : on abîme une donnée par $T$ petits ajouts de bruit gaussien (le **processus direct**, fixé), et un réseau apprend à remonter la chaîne (le **processus inverse**). Partir de bruit pur et remonter donne une donnée nouvelle.
2. Chaque pas fait $\mathbf x_t = \sqrt{1 - \beta_t} \cdot \mathbf x_{t-1} + \sqrt{\beta_t} \cdot \boldsymbol{\varepsilon}$ ; le **planning de bruit** $\beta_1, \dots, \beta_T$ dit combien de bruit on ajoute à chaque pas.
3. Les variances de gaussiennes indépendantes s'additionnent, donc les $t$ premiers pas n'en font qu'un : $\mathbf x_t = \sqrt{\bar\alpha_t} \cdot \mathbf x_0 + \sqrt{1 - \bar\alpha_t} \cdot \boldsymbol{\varepsilon}$, avec $\bar\alpha_t = \prod_{s \le t}(1 - \beta_s)$. On bruite n'importe quelle image à n'importe quel pas en un seul calcul.
4. Le **rapport signal sur bruit** $\bar\alpha_t / (1 - \bar\alpha_t)$ décroît de très grand à presque 0 ; le planning **cosinus** le fait décroître plus régulièrement que le planning **linéaire**.
5. Le réseau $\boldsymbol\varepsilon_\theta(\mathbf x_t, t)$ apprend à **prédire le bruit** ajouté, par une simple MSE : c'est la **loss simplifiée**, une version repondérée de l'ELBO du VAE.
6. Sachant $\mathbf x_0$, le pas en arrière $q(\mathbf x_{t-1} \mid \mathbf x_t, \mathbf x_0)$ est une gaussienne connue (le **posterior**) ; l'échantillonnage **DDPM** y remplace $\mathbf x_0$ par l'estimation qu'en donne le réseau, et ajoute un peu de bruit : $T$ passes du réseau, un tirage à chaque pas.
7. Le débruiteur est un **U-Net** : un encodeur, un décodeur et des **connexions de saut** entre les deux ; le pas $t$ y entre par un **encodage sinusoïdal**, comme une position dans un Transformer.
8. **DDIM** réutilise le même réseau sans réentraînement : il estime $\hat{\mathbf{x}}_ 0$, puis le rebruite directement au niveau d'un pas bien antérieur, sans tirage. 50 pas au lieu de 1 000, et un même bruit de départ donne toujours la même image.
9. La **guidance sans classifieur** entraîne un seul réseau avec et sans la condition, puis extrapole : $(1 + w) \cdot \boldsymbol\varepsilon_\theta(\mathbf x_t, c) - w \cdot \boldsymbol\varepsilon_\theta(\mathbf x_t, \varnothing)$ ; $w$ échange de la diversité contre de la fidélité à la condition.
10. Aujourd'hui, la diffusion se fait dans l'**espace latent** d'un autoencodeur, avec un **transformer** à la place du U-Net, et souvent par **flow matching** (une ligne droite entre la donnée et le bruit) ; on l'évalue par des distances de Fréchet et en cherchant ce qu'elle **recopie** de ses données d'entraînement.

![Une spirale de points de plus en plus floue jusqu'à une tache gaussienne ; flèche du haut, le processus direct fixé ; flèche du bas, le processus inverse appris](figures/chaine.png)

*À regarder : la carte du chapitre ; la flèche du haut ne s'apprend pas (§205.2), celle du bas est le réseau (§205.3 à §205.5), que la suite accélère, guide et mesure.*

> 📐 **Conventions de la fiche** — Les pas vont de $t = 1$ à $t = T$ dans les formules (comme chez Ho et coll., 2020), mais sont des **indices de 0 à $T - 1$** dans le code : le pas $t$ est l'indice $t - 1$, `alpha_bars[i]` vaut $\bar\alpha_{i+1}$, et $\bar\alpha_0 = 1$. Chaque exemple chiffré donne les deux (« pas $t = 4$, indice 3 »). $\boldsymbol{\varepsilon}$ est le vrai bruit, $\boldsymbol\varepsilon_\theta$ celui que prédit le réseau, $\mathbf{z}$ le bruit tiré pendant l'échantillonnage.

<details>
<summary>📐 Les autres notations, et les écarts au §6 (≈ 1 min)</summary>

$\mathbf x_0$ est la donnée propre, $\mathbf x_T$ le bruit presque pur. $\mathcal{N}(\boldsymbol{\mu}, \sigma^2\mathbf{I})$ est une gaussienne de moyenne $\boldsymbol{\mu}$ dont chaque coordonnée a la variance $\sigma^2$. Une donnée a $p$ valeurs (784 pixels pour MNIST, ramenés dans $[-1, 1]$), un batch en contient $N$ (comme dans les docstrings). En 205.9, le temps du flow matching s'écrit $s \in [0, 1]$, pour ne pas le confondre avec le pas $t$ (en 205.2, le $s$ du planning cosinus est un petit décalage, celui des docstrings) ; $q$ et $p_\theta$ sont des lois, $p$ seul un nombre de valeurs. $\ln$ est le logarithme naturel. **Écarts au §6** : $\mathbf x_t$ désigne la donnée **au pas $t$** (pas l'exemple numéro $t$), et $\sigma_t$ un écart-type d'échantillonnage (pas une activation) ; $\eta$ est le réglage de hasard de DDIM (pas un learning rate) et $f$ la courbe du planning cosinus ou le facteur de réduction d'un autoencodeur (pas une activation), comme dans les articles.

</details>

---

## 205.1 · L'idée : détruire par du bruit, apprendre à reconstruire ⏩

### Détruire est facile

Prends une image de MNIST, ramenée dans $[-1, 1]$. Ajoute à chaque pixel un tout petit bruit gaussien, et recommence mille fois. L'image prend du grain, puis se devine de moins en moins ; à la fin, il ne reste qu'un nuage de pixels gaussiens indépendants, le même quelle que soit l'image de départ. Cette destruction ne demande aucun apprentissage : c'est le **processus direct** (*forward process*), fixé une fois pour toutes. Le mot « diffusion » vient de là : comme une goutte d'encre dans l'eau, la structure s'étale jusqu'à disparaître.

![En haut, un chiffre et une spirale se noient dans le bruit pendant que ᾱ descend de 1 à 0 ; en bas, un U-Net remonte depuis quatre bruits purs, x_t à gauche, son estimation x̂₀ à droite, nette bien avant x_t](figures/anim_bruiter_debruiter.gif)

*Regarde la rangée du bas : l'estimation x̂₀, à droite, devient un chiffre net alors que x_t, à gauche, est encore plein de grain ; c'est cette estimation que chaque pas utilise (§205.5). — [version fixe](figures/anim_bruiter_debruiter.png) · [pas à pas](figures/anim_bruiter_debruiter_pas.png) · à ton rythme dans le notebook (cellule 🎞️)*

### Reconstruire s'apprend

Le **processus inverse** (*reverse process*) va dans l'autre sens : partir du bruit pur et retirer, pas après pas, un peu de bruit. Si chaque pas direct n'ajoute qu'**un peu** de bruit, chaque pas inverse n'a qu'**un peu** à retirer : regarder une image légèrement bruitée et dire quel bruit s'y trouve, un réseau sait l'apprendre. Le même réseau sert à tous les pas ; il reçoit le numéro du pas $t$ en plus de l'image. Pour **générer**, on tire un bruit pur $\mathbf x_T \sim \mathcal{N}(\mathbf{0}, \mathbf{I})$ et l'on applique le pas inverse $T$ fois : chaque bruit de départ donne une image différente, qui ne figure pas dans le dataset.

> ✋ **Arrête-toi — débruiter en un seul coup** — Un pixel bruité pourrait venir, avec la même probabilité, d'un pixel propre de valeur 0,2 ou de valeur 0,8. Un réseau entraîné par MSE doit rendre un seul nombre : lequel minimise l'erreur moyenne ? Et que devient une image entière débruitée ainsi en un coup ?
> Écris ta réponse avant de lire la suite.
>
> <details><summary>Réponse</summary>
>
> 0,5, la moyenne des deux cibles (MSE de 0,09, contre 0,18 pour 0,2 ou 0,8). Pixel par pixel, l'image rendue est la moyenne de toutes les images compatibles : une tache floue.
>
> </details>

Pourquoi tant de petits pas plutôt qu'un seul grand ? Un débruitage en un coup n'a pas de bonne réponse unique : mille images auraient pu donner ce bruit, et un réseau entraîné par MSE rendrait leur **moyenne**, une tache floue (le ✋ ci-dessus). Un petit pas a une réponse presque certaine : l'image d'avant ressemble beaucoup à l'image d'après (🧠 Q2).

<details>
<summary>🧮 Rappel maths — la MSE apprend une moyenne (≈ 1 min)</summary>

Si la même entrée $x$ peut avoir plusieurs cibles $y$, la prédiction $\hat{y}$ qui minimise l'erreur quadratique moyenne $\mathbb{E}[(y - \hat{y})^2]$ est la **moyenne** des cibles possibles, $\mathbb{E}[y \mid x]$ (ch. 9 : c'est pour cela qu'une régression prédit une moyenne). Exemple : pour des cibles $-1$ et $+1$ équiprobables, $\hat{y} = 0$ donne une MSE de 1, et $\hat{y} = 1$ une MSE de 2. Un débruiteur entraîné par MSE prédit donc la moyenne de tout ce qui est compatible avec ce qu'il voit : nette quand il y a peu de bruit, floue quand il y en a beaucoup.

</details>

### Trois façons de fabriquer une image

> 🔗 **Lien avec les ch. 25 et 27** — Le **débruiteur** du ch. 25 retirait un bruit **d'un seul niveau** pour rendre une image propre ; le modèle de diffusion apprend tous les niveaux à la fois, du grain léger au bruit pur, et c'est en les enchaînant qu'il génère (ligne 2 de la vignette ci-dessous). La diffusion ressemble aussi à un VAE à $T$ étages dont l'« encodeur » est fixé (le bruitage) et dont tous les codes $\mathbf x_1, \dots, \mathbf x_T$ ont la taille de l'image ; sa loss vient de la même ELBO (205.3). Le **VAE** et le **GAN** génèrent en **une** passe (le GAN en apprenant contre un discriminateur, sans loss de reconstruction : instable, sujet à l'effondrement de mode) ; la diffusion, stable à entraîner et qui couvre bien les modes, paie par **beaucoup de passes** du réseau (🧠 Q1, 🔁 R3).

![Trois lignes : le débruiteur du ch. 25 en une passe ; la diffusion, le même débruiteur appliqué T fois depuis le bruit pur ; la diffusion latente, sur un petit latent décodé par un VAE](../ch25_autoencodeurs/figures/vignette_debruiteur_diffusion.png)

*À regarder : de la ligne 1 à la ligne 2, le débruiteur ne change pas, on l'applique à tous les niveaux de bruit ; la ligne 3 est la diffusion latente du §205.9.*

![Trois façons de générer : VAE et GAN en une passe, la diffusion en T passes d'un débruiteur ; le VAE perd la fidélité, le GAN la diversité, la diffusion la vitesse](../../annexes/figures/trois_facons_de_generer.png)

*À regarder : la diffusion gagne en fidélité et en diversité, et perd la vitesse, que le §205.6 regagne ; l'arbre de décision est dans `annexes/quel_modele_quand.md` (section 4).*

La méthode de ce chapitre est le **DDPM** (*denoising diffusion probabilistic models*) de J. Ho, A. Jain et P. Abbeel (2020, 📄 B5.11), qui ont repris une idée de J. Sohl-Dickstein et coll. (2015), simplifié la loss et choisi de **prédire le bruit**.

<details>
<summary>🕰️ Mise à jour (2026) — la génération d'images : des GAN aux transformers de diffusion (≈ 1 min)</summary>

**En 2018 :** les GAN (ch. 27) et le transfert de style (ch. 28) ; la diffusion n'est publiée que deux ans plus tard. · **Aujourd'hui :** les générateurs dont l'architecture est publiée (Stable Diffusion 3, FLUX.1 et FLUX.2, Qwen-Image, Wan pour la vidéo) sont des **transformers de diffusion** entraînés dans l'espace latent d'un autoencodeur, souvent par **flow matching** ; des versions **distillées** génèrent en 1 à 4 pas. · **Faut-il quand même l'apprendre ?** Oui : le DDPM reste la porte d'entrée, et ses idées se retrouvent dans tous ces modèles (205.9). · *Sources :* [Esser et coll., arXiv:2403.03206](https://arxiv.org/abs/2403.03206v1) ; [Black Forest Labs, « FLUX.2 »](https://bfl.ai/blog/flux-2).

Stable Diffusion 3 (2024), FLUX.1 (2024) et FLUX.2 (novembre 2025 ; 32 milliards de paramètres pour FLUX.2 [dev]), Wan pour la vidéo, tous à poids téléchargeables, et Qwen-Image-2.0 (rapport technique de mai 2026). En tête du classement d'Artificial Analysis consulté le 2 novembre 2026, on trouve des modèles fermés (OpenAI, Google, Microsoft) dont l'architecture n'est pas publiée en détail ; OpenAI a décrit la génération d'images de GPT-4o (mars 2025) comme **autorégressive**, et non comme une diffusion. Sources : [Qwen-Image-2.0, arXiv:2605.10730](https://arxiv.org/abs/2605.10730v1) ; [Wan, arXiv:2503.20314](https://arxiv.org/abs/2503.20314v2) ; [Artificial Analysis, classement texte vers image](https://artificialanalysis.ai/text-to-image/arena/leaderboard-text) ; [OpenAI, fiche système de la génération d'images de GPT-4o](https://openai.com/index/gpt-4o-image-generation-system-card-addendum/).

</details>

---

## 205.2 · Le processus direct : planning de bruit, ᾱ_t et forme fermée q(x_t | x_0) ⏩

### Un pas de bruit

À chaque pas, on rétrécit un peu l'image et l'on ajoute un peu de bruit :

$$q(\mathbf x_t \mid \mathbf x_{t-1}) = \mathcal{N}\big(\sqrt{1 - \beta_t} \cdot \mathbf x_{t-1},\ \beta_t \mathbf{I}\big), \qquad \text{soit} \qquad \mathbf x_t = \sqrt{1 - \beta_t} \cdot \mathbf x_{t-1} + \sqrt{\beta_t} \cdot \boldsymbol\varepsilon_t, \quad \boldsymbol\varepsilon_t \sim \mathcal{N}(\mathbf{0}, \mathbf{I}).$$

Le nombre $\beta_t \in (0, 1)$, petit ($10^{-4}$ à $10^{-2}$), est la **variance du bruit** ajouté au pas $t$ ; la suite $\beta_1, \dots, \beta_T$ est le **planning de bruit** (*noise schedule*). La seconde écriture est l'astuce de reparamétrisation du ch. 25 : « moyenne + écart-type × bruit standard ».

> ✋ **Arrête-toi — pourquoi rétrécir ?** — Un pixel a la variance 1. On lui ajoute un bruit indépendant de variance $\beta = 0{,}36$ : quelle variance obtiens-tu sans rétrécir, puis en multipliant d'abord le pixel par $\sqrt{1 - \beta} = 0{,}8$ ?
> Écris ta réponse avant de lire la suite.
>
> <details><summary>Réponse</summary>
>
> 1 + 0,36 = 1,36 sans rétrécir ; 0,8² × 1 + 0,36 = 0,64 + 0,36 = 1 avec. Les variances s'ajoutent, et multiplier par $a$ multiplie la variance par $a^2$.
>
> </details>

**Pourquoi rétrécir par $\sqrt{1 - \beta_t}$ ?** Pour garder la variance stable : si une coordonnée de $\mathbf x_{t-1}$ a la variance 1, celle de $\mathbf x_t$ vaut $(1 - \beta_t) \cdot 1 + \beta_t = 1$ (le ✋ ci-dessus ; la règle est dans l'encadré replié). Sans ce facteur, la variance grandirait à chaque pas et le bruit final n'aurait pas d'échelle fixe. On parle de diffusion **à variance préservée**. On note aussi $\alpha_t = 1 - \beta_t$.

<details>
<summary>🧮 Rappel maths — somme de deux gaussiennes indépendantes, vérifiée sur un million de tirages (≈ 1 min)</summary>

Si $X \sim \mathcal{N}(\mu_1, \sigma_1^2)$ et $Y \sim \mathcal{N}(\mu_2, \sigma_2^2)$ sont **indépendantes**, alors $X + Y \sim \mathcal{N}(\mu_1 + \mu_2,\ \sigma_1^2 + \sigma_2^2)$ : les moyennes s'ajoutent (toujours vrai), les **variances** s'ajoutent (grâce à l'indépendance, ch. 2), et la somme reste **gaussienne** (propriété propre aux gaussiennes, admise ici). Ce sont les variances qui s'ajoutent, pas les écarts-types : $\mathcal{N}(1, 0{,}3^2) + \mathcal{N}(-2, 0{,}4^2) = \mathcal{N}(-1, 0{,}5^2)$, car $0{,}09 + 0{,}16 = 0{,}25$, et l'écart-type vaut 0,5, pas 0,7. Et $aX \sim \mathcal{N}(a\mu_1, a^2\sigma_1^2)$.

```python
import numpy as np

rng = np.random.default_rng(0)
s = rng.normal(1.0, 0.3, 1_000_000) + rng.normal(-2.0, 0.4, 1_000_000)   # two independent Gaussians
print(s.mean().round(2), s.std().round(2))                                # -1.0 0.5
```

</details>

### La forme fermée

Enchaîne deux pas : $\mathbf x_t$ devient $\sqrt{\alpha_t \alpha_{t-1}} \cdot \mathbf x_{t-2}$ plus **deux** bruits gaussiens indépendants, qui n'en font qu'un. En répétant jusqu'à $\mathbf x_0$, on obtient la **forme fermée** (*closed form*) du processus direct :

$$\bar\alpha_t = \prod_{s=1}^{t} \alpha_s, \qquad q(\mathbf x_t \mid \mathbf x_0) = \mathcal{N}\big(\sqrt{\bar\alpha_t} \cdot \mathbf x_0,\ (1 - \bar\alpha_t) \cdot \mathbf{I}\big), \qquad \mathbf x_t = \sqrt{\bar\alpha_t} \cdot \mathbf x_0 + \sqrt{1 - \bar\alpha_t} \cdot \boldsymbol{\varepsilon}.$$

Le calcul complet est la dérivation ∂ B5.6. Ce qu'il change en pratique : **on n'a jamais besoin de simuler la chaîne**. Pour fabriquer un exemple d'entraînement au pas 700, on tire un seul $\boldsymbol{\varepsilon}$ et l'on calcule $\mathbf x_{700}$ directement. Le coefficient $\sqrt{\bar\alpha_t}$ dit **quelle part de l'image** reste, $\sqrt{1 - \bar\alpha_t}$ **quelle part de bruit** il y a, et leurs carrés font 1 : $\bar\alpha_t$ est la part de la variance qui vient de l'image (🧠 Q3).

### Un planning jouet, à la main

Prends $T = 5$ et un planning **linéaire** de $\beta_1 = 0{,}02$ à $\beta_5 = 0{,}10$ (juste pour calculer). Alors $\beta = (0{,}02 ;\ 0{,}04 ;\ 0{,}06 ;\ 0{,}08 ;\ 0{,}10)$, $\alpha = (0{,}98 ;\ 0{,}96 ;\ 0{,}94 ;\ 0{,}92 ;\ 0{,}90)$ et, par produits successifs :

| pas $t$ (indice) | 1 (0) | 2 (1) | 3 (2) | 4 (3) | 5 (4) |
|---|---|---|---|---|---|
| $\bar\alpha_t$ | 0,98 | 0,9408 | 0,8844 | 0,8136 | 0,7322 |
| $\sqrt{\bar\alpha_t}$ (part de l'image) | 0,9899 | 0,9700 | 0,9404 | 0,9020 | 0,8557 |
| $\sqrt{1 - \bar\alpha_t}$ (part du bruit) | 0,1414 | 0,2433 | 0,3401 | 0,4317 | 0,5174 |

Au pas 4 (indice 3), une valeur de pixel $x_0 = 0{,}6$ et un bruit $\varepsilon = -0{,}5$ donnent $x_4 = 0{,}90200 \times 0{,}6 + 0{,}43174 \times (-0{,}5) = 0{,}3253$ (garde cinq décimales dans les calculs intermédiaires de cette fiche, sinon le dernier chiffre bouge). Avec si peu de pas et des $\beta$ si petits, ce planning jouet ne détruit rien : les vrais plannings prennent $T = 1\ 000$.

<details>
<summary>📚 Pour aller plus loin — le planning jouet en NumPy (≈ 1 min)</summary>

```python
betas = np.linspace(0.02, 0.10, 5)                 # toy linear schedule, T = 5
alpha_bars = np.cumprod(1 - betas)                 # alpha_bar_t, indices 0..4
print(alpha_bars.round(4))                         # [0.98   0.9408 0.8844 0.8136 0.7322]
x4 = np.sqrt(alpha_bars[3]) * 0.6 + np.sqrt(1 - alpha_bars[3]) * (-0.5)
print(round(x4, 4))                                # 0.3253  (step t = 4 is index 3)
```

</details>

### Le planning linéaire de Ho et coll.

Ho et ses coauteurs prennent $T = 1\ 000$ et des $\beta_t$ qui croissent **linéairement** de $10^{-4}$ à $0{,}02$ : petits, pour que chaque pas inverse reste presque gaussien, et assez nombreux pour qu'il reste aussi peu d'image que possible dans $\mathbf x_T$. C'est `linear_beta_schedule(1000)` de ta librairie (🔨 B5.12), identique à `np.linspace(1e-4, 0.02, 1000)`.

> ✋ **Arrête-toi — ce qu'il reste au bout** — 200 pas, tous de $\beta = 0{,}005$. Sachant que $\ln(1 - \beta) \approx -\beta$ pour $\beta$ petit, que vaut à peu près $\bar\alpha_{200}$, et quelle part de l'image reste-t-il ?
> Écris ta réponse avant de lire la suite.
>
> <details><summary>Réponse</summary>
>
> $\ln \bar\alpha_{200} \approx -200 \times 0{,}005 = -1$, donc $\bar\alpha_{200} \approx e^{-1} \approx 0{,}37$ ; la part de l'image, $\sqrt{0{,}37} \approx 0{,}61$ : plus de la moitié de l'image reste, la chaîne est trop courte.
>
> </details>

Pour savoir ce qu'il reste au bout, cette approximation suffit :

$$\ln \bar\alpha_T = \sum_{t=1}^{T} \ln(1 - \beta_t) \approx -\sum_{t=1}^{T} \beta_t, \qquad \bar\alpha_T \approx e^{-\sum_t \beta_t}.$$

Attention : ce résultat dépend de $T$. Avec les mêmes bornes mais $T = 200$, la somme des $\beta$ vaut $200 \times 0{,}01005 = 2{,}01$, et $\bar\alpha_{200} \approx e^{-2{,}01} \approx 0{,}134$ (le produit exact donne 0,1322) : il reste $\sqrt{0{,}132} \approx 36$ % de l'image au bout, on ne part plus d'un bruit pur. Raccourcir la chaîne demande de **grossir les $\beta$** : on multiplie les deux bornes par $1\ 000 / T$ (le notebook le fait, à $T = 400$). ✏️ B5.2 fait le calcul pour $T = 4$ et $T = 1\ 000$.

### Le planning cosinus de Nichol et Dhariwal

A. Nichol et P. Dhariwal (2021) ont remarqué que le planning linéaire détruit l'information **plus vite que nécessaire** (on pouvait sauter jusqu'à 20 % de la fin de la chaîne sans beaucoup abîmer le FID). Ils définissent directement $\bar\alpha$, par une courbe lente au début, à peu près linéaire au milieu, lente à la fin :

$$f(u) = \cos^2\left(\frac{u + s}{1 + s} \cdot \frac{\pi}{2}\right), \qquad \bar\alpha(u) = \frac{f(u)}{f(0)}, \qquad u = \frac{t}{T} \in [0, 1].$$

On en tire les $\beta$ par rapport de deux valeurs consécutives, $\beta_t = 1 - \bar\alpha_t / \bar\alpha_{t-1}$, écrêtés à $0{,}999$ (près de $u = 1$, ce rapport tend vers 1). Le petit décalage $s = 0{,}008$ évite des $\beta$ quasi nuls au début.

<details>
<summary>📚 Pour aller plus loin — le choix de s, la docstring de `cosine_beta_schedule`, diffusers (≈ 1 min)</summary>

Les auteurs ont choisi $s$ pour que $\sqrt{\beta}$ du premier pas soit un peu plus petit que l'écart entre deux niveaux de gris, $1/127{,}5$ (les entiers de 0 à 255 ramenés dans $[-1, 1]$) ; avec $T = 1\ 000$, le premier $\beta$ vaut environ $4{,}1 \times 10^{-5}$. Le cos² est un choix « arbitraire », disent-ils : d'autres courbes de même allure marcheraient aussi ; le dernier $\beta$ vaut exactement le plafond.

Dans ta librairie, `cosine_beta_schedule(T)` évalue $f$ aux $T + 1$ points $u = 0, 1/T, \dots, 1$, puis fait les rapports : l'indice $i$ (de 0 à $T - 1$) reçoit $\beta = \min\big(1 - \bar\alpha((i+1)/T) / \bar\alpha(i/T),\ 0{,}999\big)$, et la docstring écrit $\bar\alpha(t)$ pour la valeur de la courbe au point $t/T$. Les deux plannings sont ceux de diffusers (`beta_schedule="linear"` et `"squaredcos_cap_v2"`) : on l'a vérifié à $10^{-7}$ près (diffusers calcule en float32).

```python
betas_200 = np.linspace(1e-4, 0.02, 200)           # same bounds, T = 200
print(np.prod(1 - betas_200).round(4), np.exp(-betas_200.sum()).round(4))   # 0.1322 0.134
```

</details>

![ᾱ_t et ln SNR en fonction de t/T : le linéaire à T = 1000 tombe vite à 0, le cosinus descend presque en ligne droite, le linéaire à T = 200 finit vers 0,13](figures/plannings.png)

*À regarder : la seconde moitié de la courbe linéaire (T = 1 000) est presque collée à 0, des pas où il ne reste rien à voir ; la courbe cosinus y garde encore de l'image.*

### Le rapport signal sur bruit

Pour comparer des plannings, on regarde la part de signal et la part de bruit à chaque pas par le **rapport signal sur bruit** (*signal-to-noise ratio*, SNR) :

$$\operatorname{SNR}(t) = \frac{\bar\alpha_t}{1 - \bar\alpha_t}.$$

C'est le rapport de la variance qui vient de l'image à celle qui vient du bruit : énorme au début (49 au pas 1 du planning jouet), 1 quand les deux parts sont égales, presque 0 à la fin (2,73 au pas 5 du jouet, qui ne va donc pas assez loin). On trace son **logarithme** (figure, à droite) : le cosinus le fait décroître presque linéairement au milieu de la chaîne, le linéaire passe beaucoup de pas où il ne reste presque rien à voir. ✏️ B5.3 l'utilise pour dire à quel pas un chiffre devient illisible, et 📈 B5.15 te fait lire les courbes à côté d'une grille d'images bruitées.

> ⚠️ **Piège classique — un SNR final qui n'est pas nul** — Bien des plannings publiés n'atteignent pas $\bar\alpha_T = 0$ : celui de Stable Diffusion laissait assez de signal au dernier pas pour que le modèle ne sache produire que des images de luminosité moyenne (S. Lin et coll., 2024). Avant d'entraîner, affiche $\bar\alpha$ au dernier indice de ton planning, et commence l'échantillonnage au **dernier** indice.

### Bruiter un batch : `noise_schedule` et `q_sample`

Toutes les constantes dérivées des $\beta$ se calculent une fois : `noise_schedule(betas)` (🔨 B5.12) les range dans un dictionnaire de tableaux de forme `(T,)` (les neuf clés de sa docstring, dont `alpha_bars_prev`, qui vaut 1 à l'indice 0, et les trois constantes du posterior de 205.3).

`q_sample(x0, t, alpha_bars, noise)` (🔨 B5.14) applique la forme fermée à un batch où **chaque exemple a son propre pas**. La difficulté est une question de formes : `t` a la forme `(N,)`, `alpha_bars[t]` aussi, mais `x0` a la forme `(N, 1, 28, 28)` ; il faut redonner au coefficient la forme `(N, 1, 1, 1)` pour que le broadcasting (0A) l'applique à tous les pixels de **son** image.

> ⚠️ **Piège classique — `alpha_bars[t]` sans remise en forme** — `np.sqrt(alpha_bars[t]) * x0` avec `t` de forme `(3,)` et `x0` de forme `(3, 1, 4, 4)` aligne le coefficient sur le **dernier** axe (la largeur) : si l'image a justement 3 colonnes, le calcul passe sans erreur et donne n'importe quoi. Remets le coefficient en forme `(N, 1, …, 1)`, et teste avec des tailles toutes différentes.

<details>
<summary>📚 Pour aller plus loin — bruiter trois petites images à trois pas, en NumPy (≈ 1 min)</summary>

```python
x0 = rng.uniform(-1, 1, size=(3, 1, 4, 4))         # 3 tiny "images" in [-1, 1]
t = np.array([0, 2, 4])                            # one step index per image
eps = rng.standard_normal(x0.shape)
a = np.sqrt(alpha_bars[t]).reshape(-1, 1, 1, 1)    # (3,) -> (3, 1, 1, 1)
b = np.sqrt(1 - alpha_bars[t]).reshape(-1, 1, 1, 1)
x_t = a * x0 + b * eps
print(a.shape, x_t.shape)                          # (3, 1, 1, 1) (3, 1, 4, 4)
```

</details>

---

## 205.3 · Le processus inverse et la loss simplifiée : prédire le bruit, lien avec l'ELBO ⏩

### Ce qu'on voudrait : $q(\mathbf x_{t-1} \mid \mathbf x_t)$

Pour générer, il faudrait savoir tirer $\mathbf x_{t-1}$ connaissant $\mathbf x_t$. Cette loi dépend de toutes les images possibles, on ne la connaît pas. Mais quand $\beta_t$ est petit, elle est **presque gaussienne** : on l'approche par une gaussienne dont un réseau donne la moyenne,

$$p_\theta(\mathbf x_{t-1} \mid \mathbf x_t) = \mathcal{N}\big(\boldsymbol\mu_\theta(\mathbf x_t, t),\ \sigma_t^2 \mathbf{I}\big).$$

Ensuite, si l'on connaît **aussi** l'image propre $\mathbf x_0$, la loi du pas en arrière se calcule exactement.

### Le posterior : un pas en arrière quand on connaît $\mathbf x_0$

La règle de Bayes (ch. 4) retourne le pas direct : $q(\mathbf x_{t-1} \mid \mathbf x_t, \mathbf x_0)$ est proportionnel à $q(\mathbf x_t \mid \mathbf x_{t-1}) \times q(\mathbf x_{t-1} \mid \mathbf x_0)$, un produit de deux densités gaussiennes en $\mathbf x_{t-1}$, donc une gaussienne (encadré replié ci-dessous) : le **posterior** du pas $t$ (Ho et coll., éq. 6 et 7),

$$q(\mathbf x_{t-1} \mid \mathbf x_t, \mathbf x_0) = \mathcal{N}\big(\tilde{\boldsymbol{\mu}}_ t,\ \tilde\beta_t \mathbf{I}\big), \qquad \tilde{\boldsymbol{\mu}}_ t = \frac{\sqrt{\bar\alpha_{t-1}} \cdot \beta_t}{1 - \bar\alpha_t} \cdot \mathbf x_0 + \frac{\sqrt{\alpha_t} \cdot (1 - \bar\alpha_{t-1})}{1 - \bar\alpha_t} \cdot \mathbf x_t, \qquad \tilde\beta_t = \frac{1 - \bar\alpha_{t-1}}{1 - \bar\alpha_t} \cdot \beta_t.$$

La moyenne est un **mélange pondéré** de l'image propre et de l'image bruitée (les coefficients `posterior_mean_coef1` et `posterior_mean_coef2` de `noise_schedule` ; $\tilde\beta_t$ est `posterior_variance`). Au premier pas ($t = 1$, indice 0), $\bar\alpha_0 = 1$ : le premier coefficient vaut 1, le second 0 et la variance 0. Et $\tilde\beta_t \le \beta_t$ toujours, puisque $1 - \bar\alpha_{t-1} < 1 - \bar\alpha_t$ : savoir où l'on va réduit l'incertitude du pas. La dérivation est l'exercice ∂ B5.7.

Sur le planning jouet, au pas 4 (indice 3), avec $x_0 = 0{,}6$ et $x_4 = 0{,}3253$ : $\tilde\mu_4 = 0{,}40361 \times 0{,}6 + 0{,}59511 \times 0{,}32533 = 0{,}4358$ et $\tilde\beta_4 = 0{,}0496$. Une vérification numérique de la règle de Bayes sur une grille fine redonne les mêmes nombres ; c'est l'un des tests de ta `q_posterior_mean_variance` (🔨 B5.16).

<details>
<summary>🧮 Rappel maths — produit de deux densités gaussiennes, et la vérification sur une grille (≈ 2 min)</summary>

En dimension 1, le produit de deux densités gaussiennes $\mathcal{N}(x;\ m_1, v_1)$ et $\mathcal{N}(x;\ m_2, v_2)$, vu comme une fonction de $x$, est proportionnel à la densité d'**une** gaussienne $\mathcal{N}(x;\ m, v)$ avec

$$\frac{1}{v} = \frac{1}{v_1} + \frac{1}{v_2}, \qquad m = v\left(\frac{m_1}{v_1} + \frac{m_2}{v_2}\right).$$

Les **inverses des variances** (les « précisions ») s'ajoutent, et la moyenne est la moyenne des deux moyennes pondérée par leurs précisions : la plus sûre des deux tire plus fort. Exemple : $\mathcal{N}(x;\ 2, 1) \times \mathcal{N}(x;\ 5, 0{,}5)$ donne $1/v = 1 + 2 = 3$, $v = 1/3$, et $m = \frac{1}{3}(2 + 10) = 4$, plus près de 5, la plus précise. On le démontre en développant les deux exposants, $-\frac{(x - m_1)^2}{2v_1} - \frac{(x - m_2)^2}{2v_2}$, puis en **complétant le carré** : on regroupe les termes en $x^2$ et en $x$ sous la forme $-\frac{(x - m)^2}{2v} + \text{constante}$. La constante disparaît dans la normalisation, car une densité intègre à 1.

```python
from scipy.stats import norm

ab, ab_prev, beta = alpha_bars[3], alpha_bars[2], betas[3]       # step t = 4 is index 3
x0, xt = 0.6, np.sqrt(ab) * 0.6 + np.sqrt(1 - ab) * (-0.5)
g = np.linspace(-5, 5, 200_001)                                    # candidate values of x_{t-1}
dens = norm.pdf(xt, np.sqrt(1 - beta) * g, np.sqrt(beta)) * norm.pdf(g, np.sqrt(ab_prev) * x0, np.sqrt(1 - ab_prev))
dens /= np.trapezoid(dens, g)                                      # Bayes: normalise the product
m = np.trapezoid(g * dens, g)
print(round(m, 4), round(np.trapezoid((g - m) ** 2 * dens, g), 4))  # 0.4358 0.0496
```

</details>

### Prédire le bruit

À la génération, on ne connaît pas $\mathbf x_0$ : c'est lui qu'on cherche. Mais la forme fermée le relie à $\mathbf x_t$ et au bruit.

> ✋ **Arrête-toi — retrouver l'image** — À un pas où $\mathbf x_t = 0{,}6 \cdot \mathbf x_0 + 0{,}8 \cdot \boldsymbol{\varepsilon}$, tu observes un pixel $x_t = 1{,}0$, et un réseau te dit que le bruit y vaut $\varepsilon = 0{,}5$. Que vaut le pixel propre ?
> Écris ta réponse avant de lire la suite.
>
> <details><summary>Réponse</summary>
>
> $x_0 = (1{,}0 - 0{,}8 \times 0{,}5) / 0{,}6 = 0{,}6 / 0{,}6 = 1{,}0$ : on retire le bruit, puis on divise par la part de l'image.
>
> </details>

Si un réseau devine le bruit $\boldsymbol\varepsilon_\theta(\mathbf x_t, t)$ contenu dans $\mathbf x_t$, on en déduit une estimation de l'image propre en inversant la formule,

$$\hat{\mathbf{x}}_ 0 = \frac{\mathbf x_t - \sqrt{1 - \bar\alpha_t} \cdot \boldsymbol\varepsilon_\theta(\mathbf x_t, t)}{\sqrt{\bar\alpha_t}},$$

c'est `predict_x0_from_eps` (🔨 B5.16), et l'on met $\hat{\mathbf{x}}_ 0$ dans la moyenne du posterior. En simplifiant, la moyenne du pas inverse ne dépend plus que de $\mathbf x_t$ et du bruit prédit :

$$\boldsymbol\mu_\theta(\mathbf x_t, t) = \frac{1}{\sqrt{\alpha_t}}\left(\mathbf x_t - \frac{\beta_t}{\sqrt{1 - \bar\alpha_t}} \cdot \boldsymbol\varepsilon_\theta(\mathbf x_t, t)\right).$$

Ho et ses coauteurs ont comparé : faire prédire $\mathbf x_0$ au réseau donnait de moins bons échantillons, et avec la loss simplifiée, prédire le bruit marchait nettement mieux que prédire $\tilde{\boldsymbol{\mu}}_ t$. Une raison intuitive : le bruit est toujours une gaussienne standard, de la même échelle à tous les pas, alors que la moyenne à prédire change d'échelle avec $t$.

> 🔗 **Lien avec la reparamétrisation (ch. 25)** — C'est la même écriture qu'au ch. 25 : $\mathbf x_t = \sqrt{\bar\alpha_t} \cdot \mathbf x_0 + \sqrt{1 - \bar\alpha_t} \cdot \boldsymbol{\varepsilon}$ est un tirage de $\mathcal{N}(\sqrt{\bar\alpha_t} \cdot \mathbf x_0, 1 - \bar\alpha_t)$ écrit « moyenne + écart-type × bruit ». Dans le VAE, ce bruit tiré à part laissait passer le gradient ; ici, il devient la **cible** du réseau.

### La loss simplifiée

D'où l'entraînement (algorithme 1 de Ho et coll.), répété jusqu'à convergence : une image $\mathbf x_0$ du dataset, un indice $t$ uniforme dans $\lbrace 0, \dots, T-1\rbrace$ (un par image du batch), un bruit $\boldsymbol{\varepsilon} \sim \mathcal{N}(\mathbf{0}, \mathbf{I})$, $\mathbf x_t$ par la forme fermée (`q_sample`), puis un pas de gradient sur

$$L_{\text{simple}} = \mathbb E_{t,\ \mathbf x_0,\ \boldsymbol{\varepsilon}}\left[\big\lVert \boldsymbol{\varepsilon} - \boldsymbol\varepsilon_\theta(\mathbf x_t, t) \big\rVert^2\right].$$

C'est une **MSE sur le bruit** (`F.mse_loss(model(x_t, t), eps)`) : pas d'adversaire, pas de terme KL à doser. Chaque batch mélange des pas tirés au hasard, si bien qu'un seul réseau apprend tous les niveaux de bruit. La loss n'atteint jamais 0 : c'est la qualité des **échantillons**, pas la valeur de la loss, qui dit quand arrêter (📦 B5.23).

### Le lien avec l'ELBO

D'où vient cette loss ? Comme le VAE (ch. 25), le modèle de diffusion maximise une borne inférieure de $\ln p_\theta(\mathbf x_0)$, l'ELBO, où les $\mathbf x_1, \dots, \mathbf x_T$ jouent le rôle des latents et le processus direct celui de l'encodeur (fixé, sans paramètres). Elle se décompose en un terme par pas, qui compare le **posterior exact** au **pas appris** ; avec la paramétrisation par le bruit, chacun devient une MSE sur le bruit **multipliée par un poids** qui dépend du pas. $L_{\text{simple}}$ est l'ELBO **dont on a retiré ces poids** : les pas très bruités, où le réseau doit inventer la forme de l'image, comptent alors davantage, et les auteurs ont observé de meilleurs échantillons ainsi, au prix d'une vraisemblance un peu moins bonne.

<details>
<summary>📚 Pour aller plus loin — l'ELBO terme à terme, et les poids retirés (≈ 2 min)</summary>

Son opposé se décompose en une somme de termes, un par pas :

$$L_{\text{VLB}} = \underbrace{\mathrm{KL}\big(q(\mathbf x_T \mid \mathbf x_0) \parallel p(\mathbf x_T)\big)}_ {\text{constante}} + \sum_{t=2}^{T} \underbrace{\mathrm{KL}\big(q(\mathbf x_{t-1} \mid \mathbf x_t, \mathbf x_0) \parallel p_\theta(\mathbf x_{t-1} \mid \mathbf x_t)\big)}_ {L_{t-1}} \  - \ln p_\theta(\mathbf x_0 \mid \mathbf x_1).$$

Chaque terme $L_{t-1}$ compare deux gaussiennes de variances fixées, dont la KL se réduit, à une constante près, à l'écart de leurs moyennes au carré divisé par $2\sigma_t^2$ (ch. 6 et 25). Avec la paramétrisation par le bruit, Ho et ses coauteurs obtiennent (leur éq. 12)

$$L_{t-1} = \mathbb{E}\left[\frac{\beta_t^2}{2\sigma_t^2 \cdot \alpha_t \cdot (1 - \bar\alpha_t)}\thinspace\big\lVert \boldsymbol{\varepsilon} - \boldsymbol\varepsilon_\theta(\mathbf x_t, t) \big\rVert^2\right] + \text{constante}.$$

Ces poids sont bien plus grands pour les petits $t$ que pour les grands ; les retirer donne plus d'importance aux débruitages « plus difficiles », disent les auteurs. Le premier terme ne dépend d'aucun paramètre : on l'ignore.

</details>

<details>
<summary>🕰️ Mise à jour (2026) — paramétrisations et pondérations : ε, x₀ ou la vitesse v, min-SNR (≈ 1 min)</summary>

**En 2018 :** pas de diffusion, donc pas de question. · **Aujourd'hui :** prédire $\boldsymbol{\varepsilon}$ n'est qu'un choix parmi trois, qui contiennent la même information une fois $\mathbf x_t$ et $t$ connus : $\boldsymbol{\varepsilon}$, $\mathbf x_0$, ou la **vitesse** $\mathbf{v}$ de Salimans et Ho (2022), plus stable en peu de pas ; la pondération **min-SNR** (Hang et coll., 2023) accélère la convergence. · **Faut-il quand même l'apprendre ?** Oui, la prédiction du bruit d'abord : c'est la plus simple, et les autres s'en déduisent. · *Sources :* [Salimans et Ho, arXiv:2202.00512](https://arxiv.org/abs/2202.00512v2) ; [Hang et coll., arXiv:2303.09556](https://arxiv.org/abs/2303.09556v3).

La vitesse s'écrit $\mathbf{v} = \sqrt{\bar\alpha_t} \cdot \boldsymbol{\varepsilon} - \sqrt{1 - \bar\alpha_t} \cdot \mathbf x_0$. Le calcul de $\hat{\mathbf{x}}_ 0$ divise par $\sqrt{\bar\alpha_t}$, qui tend vers 0 aux grands $t$ : une erreur sur $\boldsymbol\varepsilon_\theta$ y devient énorme, d'où l'intérêt de $\mathbf{v}$ en peu de pas. Le choix change la difficulté de la tâche et le poids effectif de chaque pas : min-SNR plafonne le poids des pas très peu bruités. Les modèles récents décalent aussi leurs plannings vers plus de bruit quand la résolution augmente : une grande image garde plus d'information à bruit égal. Sources : [Lin et coll., arXiv:2305.08891](https://arxiv.org/abs/2305.08891v4) ; [Esser et coll., arXiv:2403.03206](https://arxiv.org/abs/2403.03206v1) (§5.3.2, décalage selon la résolution).

</details>

### En pratique : la moyenne exponentielle des poids

Les poids d'un réseau de diffusion bougent beaucoup d'un pas d'optimisation à l'autre. Pour générer, on utilise une **moyenne mobile exponentielle des poids** (EMA, ch. 19) : une copie $\theta_{\text{EMA}}$, mise à jour après chaque pas d'optimisation par

$$\theta_{\text{EMA}} \leftarrow \rho \cdot \theta_{\text{EMA}} + (1 - \rho) \cdot \theta,$$

qui garde la mémoire d'environ $1/(1 - \rho)$ pas. Ho et ses coauteurs prennent $\rho = 0{,}9999$ pour 800 000 pas. Sur quelques milliers de pas de CPU, une telle EMA resterait presque égale aux poids aléatoires du départ : $\rho$ se choisit selon le nombre de pas (📦 B5.23). La copie EMA sert à générer et à évaluer ; le réseau entraîné continue l'optimisation.

> ⚠️ **Piège classique — évaluer le mauvais réseau** — Générer avec les poids bruts au lieu de la copie EMA, ou l'inverse en fin d'un entraînement trop court pour la valeur de $\rho$ choisie, change nettement les échantillons. Sauvegarde les deux, et dis lequel tu évalues.

---

## 205.4 · Le débruiteur : U-Net minuscule et encodage du pas de temps ⏩

### Une image en entrée, une image en sortie

Le réseau reçoit une image bruitée `(N, 1, 28, 28)` et le pas `t`, et rend une prédiction du bruit de **la même forme**. Il faut voir loin (ce nuage ressemble à un 3) et rester précis au pixel près ; un autoencodeur (ch. 25) fait tout passer par son goulot, et les détails fins s'y perdent.

### Le U-Net et ses connexions de saut

Le **U-Net** d'O. Ronneberger, P. Fischer et T. Brox (2015), conçu pour la segmentation d'images médicales (une sortie par pixel), résout ce problème. Il a la forme d'un U :
un **encodeur** qui réduit la taille (28 × 28 → 14 × 14 → 7 × 7, convolutions de stride 2) en multipliant les canaux, un **décodeur** qui remonte (convolutions transposées, ch. 21), et des **connexions de saut** (*skip connections*) : à chaque résolution, la carte de l'encodeur est **recopiée et concaténée** (sur l'axe des canaux) à celle du décodeur de même taille.

![Un petit U-Net : 28 × 28 → 14 × 14 → 7 × 7 puis retour, deux arcs de connexions de saut par concaténation, et l'encodage du pas t envoyé à chaque bloc résiduel](figures/unet.png)

*À regarder : les deux arcs bleus, qui sautent le bas du U ; et les pointillés : le pas t entre dans chaque bloc, pas seulement à l'entrée.*

Le chemin du bas voit l'image entière en petit, et décide « c'est un 3, la boucle est en haut » ; les connexions de saut rendent au décodeur les détails à pleine résolution que la réduction avait écrasés (🧠 Q6). Sans elles, la sortie serait floue, comme celle d'un autoencodeur.

> ⚠️ **Piège classique — deux « skip connections »** — *Skip connection* désigne aussi la **connexion résiduelle** du ch. 20, $\mathbf{x} + F(\mathbf{x})$, qui **additionne**. Celle du U-Net **concatène** une carte de l'encodeur à une carte du décodeur : les canaux s'additionnent, et la convolution suivante doit l'attendre (`in_channels` = canaux du décodeur + canaux de l'encodeur). Un U-Net de diffusion contient les deux.

### Dire au réseau quel est le pas : l'encodage du pas de temps

Le même réseau ne doit pas faire la même chose au pas 10 (retirer un léger grain) et au pas 900 (deviner une forme dans du bruit) : le pas $t$ est une **entrée** (🧠 Q5). Donné tel quel, un nombre de 0 à 999, il marche mal : une seule valeur, d'une échelle sans rapport avec celle des activations. On utilise l'**encodage sinusoïdal** des positions d'un Transformer (B3, 🔁 R1), le pas tenant le rôle de la position : des sinus et cosinus de fréquences géométriquement espacées, les rapides distinguent deux pas voisins, les lentes deux pas lointains ; un petit MLP en fait un **encodage du pas de temps** appris, $\mathbf e_t$.

Ta `positional_encoding(seq_len, d_model)` (B3) calcule la table des $T$ encodages ; il suffit de prendre ses lignes `t`.

<details>
<summary>📚 Pour aller plus loin — sinus et cosinus, dans quel ordre ? (≈ 1 min)</summary>

Ta `positional_encoding` range sinus et cosinus en alternance (colonnes paires et impaires), alors que le code de DDPM les met en deux moitiés, sinus puis cosinus, et le `UNet2DModel` de diffusers cosinus puis sinus : ce sont des permutations des colonnes, sans effet pour le MLP qui suit.

</details>

### Un bloc résiduel conditionné par le pas

Dans chaque bloc, $\mathbf e_t$ passe par une couche dense qui en tire **un nombre par canal**, ajouté à toute la carte de ce canal : un biais qui dépend de $t$. Le bloc a deux convolutions 3 × 3, cette couche du pas, et deux **group norms** (Y. Wu et K. He, 2018), qui normalisent les canaux par groupes, pour chaque image séparément : contrairement à la batchnorm (ch. 20), elles ignorent les autres images du batch, bruitées à des niveaux très différents. Une group norm a deux paramètres par canal, $\gamma$ et $\beta$.

> ✋ **Arrête-toi — compter un petit bloc** — Un bloc `ResBlock(8, 8, t_dim=16)` : deux convolutions 3 × 3 de 8 vers 8 canaux (avec biais), une couche dense du pas de 16 vers 8 (avec biais), deux group norms sur 8 canaux. Combien de paramètres ?
> Écris ta réponse avant de lire la suite.
>
> <details><summary>Réponse</summary>
>
> Chaque convolution : $8 \times 8 \times 9 + 8 = 584$, soit 1 168 ; la couche du pas : $16 \times 8 + 8 = 136$ ; les group norms : $2 \times 2 \times 8 = 32$. Total : 1 336.
>
> </details>

Le même compte pour le bloc du U-Net de la figure, `ResBlock(64, 64, t_dim=128)` : deux convolutions $64 \times 64 \times 3 \times 3 + 64 = 36\ 928$ chacune, la couche du pas $128 \times 64 + 64 = 8\ 256$, deux group norms à $2 \times 64$ paramètres : $82\ 368$. Le U-Net complet de la figure en a 740 865. Tu écriras le tien en 📦 B5.21, et une version en MLP pour des points 2D en 📦 B5.19, où l'on **concatène** l'encodage du pas aux deux coordonnées.

<details>
<summary>📚 Pour aller plus loin — le bloc en PyTorch, vérifié à 82 368 paramètres (≈ 1 min)</summary>

```python
import torch, torch.nn as nn, torch.nn.functional as F

class ResBlock(nn.Module):
    """Two 3x3 convolutions; the step embedding adds one bias per channel."""
    def __init__(self, c_in, c_out, t_dim):
        super().__init__()
        self.norm1, self.conv1 = nn.GroupNorm(8, c_in), nn.Conv2d(c_in, c_out, 3, padding=1)
        self.time = nn.Linear(t_dim, c_out)
        self.norm2, self.conv2 = nn.GroupNorm(8, c_out), nn.Conv2d(c_out, c_out, 3, padding=1)
        self.skip = nn.Conv2d(c_in, c_out, 1) if c_in != c_out else nn.Identity()

    def forward(self, x, temb):                            # x: (N, c_in, H, W), temb: (N, t_dim)
        h = self.conv1(F.silu(self.norm1(x)))
        h = h + self.time(temb)[:, :, None, None]          # (N, c_out) -> (N, c_out, 1, 1)
        h = self.conv2(F.silu(self.norm2(h)))
        return h + self.skip(x)                             # residual connection

block = ResBlock(64, 64, t_dim=128)
print(sum(p.numel() for p in block.parameters()))          # 82368
```

Ho et ses coauteurs le disent ainsi : le temps est donné au réseau « par l'encodage de position sinusoïdal du Transformer », ajouté dans chaque bloc résiduel.

</details>

> 💼 **En entreprise** — Personne ne réécrit un U-Net de diffusion pour un projet : diffusers fournit `UNet2DModel`. L'écrire une fois, petit, sert à lire ses configurations et à diagnostiquer une forme qui ne passe pas.

---

## 205.5 · Échantillonnage DDPM : moyenne du posterior, variance, T pas ⏩

### L'algorithme

Pour générer (algorithme 2 de Ho et coll.), on part de $\mathbf x_T \sim \mathcal{N}(\mathbf{0}, \mathbf{I})$ et l'on répète, pour $t = T, \dots, 1$ :

$$\mathbf x_{t-1} = \frac{1}{\sqrt{\alpha_t}}\left(\mathbf x_t - \frac{\beta_t}{\sqrt{1 - \bar\alpha_t}} \cdot \boldsymbol\varepsilon_\theta(\mathbf x_t, t)\right) + \sigma_t \cdot \mathbf{z}, \qquad \mathbf{z} \sim \mathcal{N}(\mathbf{0}, \mathbf{I}),$$

avec $\mathbf{z} = \mathbf{0}$ au dernier pas ($t = 1$, indice 0) : on ne rajoute pas de bruit à l'image qu'on rend. Ce tirage pas à pas, où chaque état ne dépend que du précédent, s'appelle l'**échantillonnage ancestral** (*ancestral sampling*). C'est `ddpm_step(x_t, t, eps_pred, schedule, rng)` de ta librairie (🔨 B5.17), appelée $T$ fois par le notebook avec la sortie du U-Net.

**Quelle variance ?** Le réseau ne prédit que la moyenne ; $\sigma_t^2$ est une constante : $\beta_t$ (la variance du pas direct) ou $\tilde\beta_t$ (celle du posterior), « similaires » en qualité selon Ho et coll. Ta librairie prend $\tilde\beta_t$ par défaut (`variance="posterior"`, le `"fixed_small"` de diffusers) ; Nichol et Dhariwal (2021) font **apprendre** la variance, pour échantillonner en moins de pas.

### Un pas à la main

Reprends le planning jouet ($T = 5$), au pas $t = 4$ (indice 3), avec $x_4 = 0{,}3253$ (le pixel de 205.2) et un réseau qui prédit $\varepsilon_\theta = -0{,}4$ (le vrai bruit était $-0{,}5$ : le réseau se trompe un peu). Le réseau en déduit d'abord une estimation du pixel propre : $\hat x_0 = (0{,}32533 - 0{,}43174 \times (-0{,}4)) / 0{,}90200 = 0{,}5521$. Les deux coefficients du posterior valent ici 0,40361 (devant $\hat x_0$) et 0,59511 (devant $x_4$).

> ✋ **Arrête-toi — où tombe la moyenne ?** — La moyenne du pas est $0{,}40 \cdot \hat x_0 + 0{,}60 \cdot x_4$, avec $x_4 = 0{,}33$ et $\hat x_0 = 0{,}55$. Tombe-t-elle entre les deux ? Plus près de laquelle ? Donne-la à deux décimales.
> Écris ta réponse avant de lire la suite.
>
> <details><summary>Réponse</summary>
>
> Entre les deux (les poids sont positifs et font 1), plus près de $x_4$, qui pèse 0,60 : $0{,}40 \times 0{,}55 + 0{,}60 \times 0{,}33 = 0{,}22 + 0{,}198 \approx 0{,}42$. Le pas ne saute pas jusqu'à $\hat x_0$ : il en fait 40 % du chemin.
>
> </details>

![Sur un axe : x_t = 0,3253, x̂₀ = 0,5521, la moyenne μ = 0,4165 au repère des 40 % entre les deux, la gaussienne d'écart-type 0,2228 autour de μ et le tirage 0,6838](figures/pas_ddpm.png)

*À regarder : le pas DDPM en trois gestes : estimer x₀ (orange), avancer de 40 % vers lui depuis x_t (le point noir), puis tirer dans la petite gaussienne ; le vrai x₀, en gris, n'est connu de personne.*

<details>
<summary>Le calcul complet, à cinq décimales : moyenne, écart-type, tirage (≈ 1 min)</summary>

$\beta_4 = 0{,}08$, $1/\sqrt{\alpha_4} = 1/\sqrt{0{,}92} = 1{,}04257$, $\beta_4 / \sqrt{1 - \bar\alpha_4} = 0{,}08 / 0{,}43174 = 0{,}18530$.

1. **Moyenne** : $\mu = 1{,}04257 \times (0{,}32533 - 0{,}18530 \times (-0{,}4)) = 1{,}04257 \times 0{,}39945 = 0{,}4165$ ; par le détour de $\hat x_0$, $0{,}40361 \times 0{,}55214 + 0{,}59511 \times 0{,}32533 = 0{,}4165$ aussi.
2. **Écart-type** : $\tilde\beta_4 = \frac{1 - 0{,}88435}{1 - 0{,}81360} \times 0{,}08 = 0{,}04964$, donc $\sigma_4 = 0{,}22279$.
3. **Tirage** : avec $z = 1{,}2$, $x_3 = 0{,}41646 + 0{,}22279 \times 1{,}2 = 0{,}6838$.

</details>

Résultat : $\mu = 0{,}4165$, $\sigma_4 = 0{,}2228$ ($\tilde\beta_4 = 0{,}0496$), et avec le tirage $z = 1{,}2$, $x_3 = 0{,}6838$.

Avec le vrai bruit, $\hat x_0$ redonnerait exactement $0{,}6$ et la moyenne serait celle du posterior exact, $0{,}4358$. Le chemin par $\hat{\mathbf{x}}_ 0$ permet d'**écrêter** l'estimation dans $[-1, 1]$ avant de calculer la moyenne (`clip_x0=1.0` de ta librairie, `clip_sample=True` par défaut dans diffusers) : aux grands $t$, une petite erreur sur $\boldsymbol\varepsilon_\theta$ donne un $\hat{\mathbf{x}}_ 0$ hors de la plage des pixels, et l'écrêtage évite qu'elle se propage. Sans écrêtage, les deux chemins donnent la même moyenne ; tes tests le vérifient. ✏️ B5.4 te fait un pas complet avec d'autres nombres.

<details>
<summary>📚 Pour aller plus loin — le pas en NumPy, par les deux chemins (≈ 1 min)</summary>

```python
eps_pred, z = -0.4, 1.2
a, ab, ab_prev = 1 - betas[3], alpha_bars[3], alpha_bars[2]
mean = (xt - betas[3] / np.sqrt(1 - ab) * eps_pred) / np.sqrt(a)            # Algorithm 2
var = betas[3] * (1 - ab_prev) / (1 - ab)                                     # beta tilde
x0_hat = (xt - np.sqrt(1 - ab) * eps_pred) / np.sqrt(ab)
coef1, coef2 = betas[3] * np.sqrt(ab_prev) / (1 - ab), (1 - ab_prev) * np.sqrt(a) / (1 - ab)
print(round(mean, 4), round(coef1 * x0_hat + coef2 * xt, 4), round(mean + np.sqrt(var) * z, 4))
# 0.4165 0.4165 0.6838
```

Les deux choix de variance sont les deux extrêmes raisonnables : $\beta_t$ serait optimal si les données étaient elles-mêmes du bruit gaussien, $\tilde\beta_t$ si le dataset n'avait qu'une seule image.

</details>

### Ce que coûte un échantillon

L'échantillonnage DDPM est **lent** : $T$ passes du réseau, l'une après l'autre (chacune dépend de la précédente), soit 1 000 passes là où un GAN ou un VAE n'en font qu'une. Il est **aléatoire** : un $\mathbf{z}$ neuf à chaque pas, si bien que deux générations depuis le même $\mathbf x_T$ donnent deux images différentes (🧠 Q7). L'animation le montre en 2D, avec le prédicteur de bruit **exact** d'un mélange de trois gaussiennes (calculable sans réseau, en formule fermée) : depuis les mêmes points de départ, deux séries de tirages mènent à des arrivées différentes.

![Trajectoires en 2D vers trois gaussiennes, pas après pas : DDPM agité, deux essais par départ qui finissent ailleurs ; DDIM lisse et court, un point par départ](figures/anim_trajectoires.gif)

*Compare les deux panneaux à chaque image : à gauche, les points zigzaguent et les deux essais d'un même départ se séparent ; à droite, chaque point glisse en ligne presque droite vers sa gaussienne (§205.6). — [version fixe](figures/anim_trajectoires.png) · [pas à pas](figures/anim_trajectoires_pas.png) · à ton rythme dans le notebook (cellule 🎞️)*

Sur deux cœurs de CPU, une passe du U-Net de 205.4 sur 64 images prend environ 0,13 s (0,2 GFLOP par image) : 1 000 pas font plus de deux minutes pour 64 chiffres.

> ⚠️ **Piège classique — l'échelle et le dernier pas** — Trois erreurs donnent un échantillonneur qui ne produit que du gris, sans jamais planter : des images laissées dans $[0, 1]$ au lieu de $[-1, 1]$, un décalage d'un cran entre le pas de l'article et l'indice du code, du bruit ajouté au dernier pas. Avant tout entraînement, vérifie l'aller-retour avec le **vrai** bruit : bruite une image avec `q_sample`, passe le bruit exact à ton échantillonneur, il doit retrouver l'image (🔬 B5.18).

---

## 205.6 · Accélérer : DDIM déterministe, moins de pas, distillation ⏩

### L'idée de DDIM

J. Song, C. Meng et S. Ermon (2020) remarquent que l'entraînement n'utilise que la forme fermée $q(\mathbf x_t \mid \mathbf x_0)$, jamais l'enchaînement des pas : d'autres processus ont les mêmes formes fermées, donc **le même réseau**, et se remontent bien plus vite. Leur méthode, **DDIM** (*denoising diffusion implicit models*), fait à chaque pas deux choses :

1. estimer l'image propre, $\hat{\mathbf{x}}_ 0 = (\mathbf x_t - \sqrt{1 - \bar\alpha_t} \cdot \boldsymbol\varepsilon_\theta) / \sqrt{\bar\alpha_t}$ ;
2. la **rebruiter** au niveau d'un pas antérieur $t' < t$, quelconque, en réutilisant le bruit prédit :

$$\mathbf x_{t'} = \sqrt{\bar\alpha_{t'}} \cdot \hat{\mathbf{x}}_ 0 + \sqrt{1 - \bar\alpha_{t'}} \cdot \boldsymbol\varepsilon_\theta(\mathbf x_t, t) \qquad (\text{DDIM},\ \eta = 0).$$

Aucun tirage : à partir du même $\mathbf x_T$, on obtient toujours la même image. Et $t'$ peut être très loin de $t$ : on remonte la chaîne par une **sous-séquence de pas**, par exemple 50 indices régulièrement espacés parmi 1 000, sans réentraîner (🧠 Q8). Les auteurs génèrent des images de qualité comparable 10 à 50 fois plus vite.

**Avec le même planning jouet**, du pas 4 (indice 3) au pas 2 (indice 1), avec $\hat x_0 = 0{,}5521$ et $\varepsilon_\theta = -0{,}4$ : $x_2 = 0{,}9699 \times 0{,}5521 - 0{,}2433 \times 0{,}4 = 0{,}4382$, en un seul pas au lieu de deux. Pour $t' = 0$ (l'indice $-1$ de ta librairie, où $\bar\alpha = 1$), DDIM rend directement $\hat x_0$ ; avec le **vrai** bruit, il retrouve exactement $\mathbf x_0$, le test de ta `ddim_step` (🔨 B5.17). ✏️ B5.5 te fait un pas DDIM avec d'autres nombres.

### Le paramètre η

DDIM a un réglage $\eta$, entre 0 et 1, qui réintroduit du hasard. Le pas général est

$$\mathbf x_{t'} = \sqrt{\bar\alpha_{t'}} \cdot \hat{\mathbf{x}}_ 0 + \sqrt{1 - \bar\alpha_{t'} - \sigma^2} \cdot \boldsymbol\varepsilon_\theta + \sigma \cdot \mathbf{z}, \qquad \sigma = \eta \cdot \sqrt{\frac{1 - \bar\alpha_{t'}}{1 - \bar\alpha_t}} \cdot \sqrt{1 - \frac{\bar\alpha_t}{\bar\alpha_{t'}}}.$$

Avec $\eta = 0$, on retrouve le pas déterministe. Avec $\eta = 1$ et $t' = t - 1$, $\sigma^2$ vaut exactement $\tilde\beta_t$ et le pas est **exactement** un pas DDPM (sur le planning jouet au pas 4 : $\sigma^2 = 0{,}0496 = \tilde\beta_4$). DDPM et DDIM sont donc les deux bouts d'une même famille. Ta `ddim_step` refuse un $\eta$ hors de $[0, 1]$ et un $t'$ qui n'est pas strictement avant $t$.

### Pourquoi c'est plus rapide

DDIM avec $\eta = 0$ suit une trajectoire **continue et déterministe** du bruit vers l'image, et chaque pas en est une approximation par une tangente : plus la trajectoire est droite, moins il faut de pas. DDPM ajoute à chaque pas un bruit qu'il faut ensuite retirer, et a besoin de petits pas pour que ce va-et-vient se compense : l'animation de 205.5 le montre.

> ✋ **Arrête-toi — le prix du temps** — Sur une chaîne de 400 pas, une passe du réseau sur ton batch prend 0,05 s. Combien de temps pour générer ce batch par DDPM (tous les pas), puis par DDIM en 20 pas ?
> Écris ta réponse avant de lire la suite.
>
> <details><summary>Réponse</summary>
>
> 400 × 0,05 = 20 s contre 20 × 0,05 = 1 s : vingt fois moins, le rapport des nombres de passes, puisque le réseau coûte presque tout le temps de calcul.
>
> </details>

📦 B5.24 compare sur MNIST DDPM à 1 000 pas et DDIM à 50 pas, en qualité et en temps ; 🔬 B5.25 cherche combien de pas DDIM suffisent, avec les deux plannings.

> ⚠️ **Piège classique — une sous-séquence qui ne part pas du dernier indice** — Pour 50 pas parmi 1 000, l'espacement `"leading"` (le défaut de `DDIMScheduler` dans diffusers 0.40) commence à l'indice 980, pas à 999, alors que $\mathbf x_T$ est un bruit pur ; `"trailing"` donne 999, 979, …, 19. Construis ta sous-séquence explicitement (`np.linspace(T - 1, 0, n).round().astype(int)`) et affiche-la.

### La distillation

DDIM accélère sans réentraîner ; pour aller plus loin, on **réentraîne** un modèle élève à faire en peu de pas ce que le maître fait en beaucoup : une **distillation** des pas de l'échantillonneur (ch. 6 : un élève apprend d'un maître). FLUX.1 [schnell] génère ainsi en 1 à 4 pas.

<details>
<summary>📚 Pour aller plus loin — trois familles de distillation (≈ 1 min)</summary>

- **distillation progressive** (Salimans et Ho, 2022) : l'élève apprend à faire en un pas ce que le maître fait en deux (DDIM), et l'on recommence en divisant par deux à chaque fois : de 8 192 pas à 4, avec un FID de 3,0 sur CIFAR-10 en 4 pas ;
- **modèles de cohérence** (*consistency models*, Y. Song et coll., 2023) : un réseau apprend à envoyer **n'importe quel** point d'une trajectoire directement à son arrivée, ce qui permet de générer en un seul pas ;
- **distillation adversariale** (A. Sauer et coll., 2023, SDXL Turbo) : on ajoute un discriminateur, comme dans un GAN, pour garder des images nettes en 1 à 4 pas.

L'**inversion DDIM** : comme le chemin DDIM est déterministe, on peut le parcourir **à l'envers**, de $\mathbf x_0$ vers $\mathbf x_T$, et retrouver un « bruit » qui donne une image réelle donnée, pour la modifier (la rebruiter un peu, puis la débruiter sous une autre condition) ou interpoler entre deux images.

</details>

> 💼 **En entreprise** — Le coût d'un générateur en production est celui de l'échantillonnage : pas × coût d'une passe × images. Les leviers, dans l'ordre : un meilleur échantillonneur, un modèle distillé publié, la précision réduite, puis la distillation maison ; et l'on mesure la qualité **à chaque** réglage (🧮 B5.8).

---

## 205.7 · Conditionner : label de classe et guidance sans classifieur ⏩

### Donner la classe au réseau

Pour générer « un 7 », on donne au réseau un **label de classe** $c$ en plus de $\mathbf x_t$ et $t$ : $\boldsymbol\varepsilon_\theta(\mathbf x_t, t, c)$. Le plus simple : une table `nn.Embedding(n_classes + 1, d)` donne un vecteur par classe, qu'on **ajoute** à l'encodage du pas ; la ligne supplémentaire sert à la classe « vide » $\varnothing$, « pas de condition ». Pour un texte, le conditionnement passe par l'**attention croisée** (B3) : les requêtes viennent des pixels, les clés et les valeurs des tokens du prompt.

Un modèle conditionné génère souvent des 7 hésitants, qui pourraient passer pour des 1. Pour **renforcer** la condition, P. Dhariwal et A. Nichol (2021) proposaient la **guidance par classifieur** : un second réseau, entraîné sur des images bruitées, pousse chaque pas vers la classe.

### La guidance sans classifieur

J. Ho et T. Salimans (2022) se passent du classifieur. Pendant l'entraînement, on remplace le label par $\varnothing$ avec une probabilité $p_{\text{uncond}}$ (0,1 ou 0,2 marchent aussi bien l'un que l'autre ; 0,5 est moins bon) : **un seul** réseau apprend à la fois la version conditionnée et la version sans condition. À l'échantillonnage, on fait **deux** prédictions à chaque pas et on les combine :

$$\tilde{\boldsymbol{\varepsilon}} = (1 + w) \cdot \boldsymbol\varepsilon_\theta(\mathbf x_t, c) - w \cdot \boldsymbol\varepsilon_\theta(\mathbf x_t, \varnothing) = \boldsymbol\varepsilon_\theta(\mathbf x_t, c) + w \cdot \big(\boldsymbol\varepsilon_\theta(\mathbf x_t, c) - \boldsymbol\varepsilon_\theta(\mathbf x_t, \varnothing)\big),$$

puis on utilise $\tilde{\boldsymbol{\varepsilon}}$ à la place de $\boldsymbol\varepsilon_\theta$ dans le pas DDPM ou DDIM. C'est la **guidance sans classifieur** (*classifier-free guidance*, CFG). L'**échelle de guidance** $w \ge 0$ règle la force : $w = 0$ redonne le modèle conditionné seul ; $w > 0$ **extrapole** dans la direction « ce que la condition change », au-delà du modèle conditionné.

> ✋ **Arrête-toi — au-delà du modèle conditionné** — Pour un pixel, $\varepsilon_\theta(\mathbf x_t, c) = 1{,}0$ et $\varepsilon_\theta(\mathbf x_t, \varnothing) = 0{,}4$. Que vaut $\tilde\varepsilon$ pour $w = 2$ ? Est-il entre les deux prédictions ?
> Écris ta réponse avant de lire la suite.
>
> <details><summary>Réponse</summary>
>
> $3 \times 1{,}0 - 2 \times 0{,}4 = 2{,}2$ : hors de l'intervalle $[0{,}4 ;\ 1{,}0]$, au-delà de la prédiction conditionnée ; on a ajouté deux fois l'écart 0,6. La guidance extrapole, elle ne fait pas une moyenne.
>
> </details>

Avec deux valeurs de bruit prédit : $\boldsymbol\varepsilon_\theta(\mathbf x_t, c) = (0{,}4 ;\ -1{,}0)$, $\boldsymbol\varepsilon_\theta(\mathbf x_t, \varnothing) = (0{,}1 ;\ -0{,}6)$ et $w = 0{,}5$ : $\tilde{\boldsymbol{\varepsilon}} = 1{,}5 \times (0{,}4 ;\ -1{,}0) - 0{,}5 \times (0{,}1 ;\ -0{,}6) = (0{,}55 ;\ -1{,}2)$. L'écart entre les deux prédictions, $(0{,}3 ;\ -0{,}4)$, est ajouté une demi-fois de plus. ✏️ B5.1 te fait la combinaison pour trois valeurs de $w$.

<details>
<summary>Pourquoi ça marche ? Le classifieur implicite (≈ 1 min)</summary>

Le bruit prédit est lié à la direction dans laquelle la densité des données augmente le plus vite (le **score** $\nabla \ln p(\mathbf x_t)$, à un facteur $-\sqrt{1 - \bar\alpha_t}$ près). La différence $\boldsymbol\varepsilon_\theta(\mathbf x_t, c) - \boldsymbol\varepsilon_\theta(\mathbf x_t, \varnothing)$ correspond alors, au même facteur près, au gradient de $\ln p(c \mid \mathbf x_t)$, par la règle de Bayes : un classifieur **implicite**, que le modèle contient sans qu'on l'ait entraîné à part. Guider, c'est suivre ce classifieur implicite plus fort que le modèle ne le ferait seul.

</details>

![Points en 2D sur trois gaussiennes : sans condition, partout ; la classe 2 à w = 0, écart-type 0,33 ; à w = 0,5, nuage plus serré (0,27) et éloigné des autres classes](figures/guidance.png)

*À regarder : du panneau du milieu à celui de droite, le nuage de la classe se resserre et s'éloigne des deux autres : plus fidèle à sa classe, moins varié.*

Ho et Salimans le mesurent sur ImageNet : le meilleur FID s'obtient avec une **petite** guidance ($w = 0{,}1$ ou $0{,}3$), le meilleur Inception Score (un classifieur d'ImageNet reconnaît chaque image avec assurance) avec une guidance forte ($w \ge 4$), et entre les deux, plus de guidance donne des échantillons plus fidèles à leur classe et **moins variés** (🧠 Q9). Sur Fashion-MNIST, tu le prédiras en 🔮 B5.26 avant de le mesurer en 📦 B5.27.

> ⚠️ **Piège classique — deux conventions pour l'échelle de guidance** — Dans diffusers et la plupart des interfaces, la guidance s'écrit $\boldsymbol\varepsilon_\theta(\mathbf x_t, \varnothing) + s \cdot \big(\boldsymbol\varepsilon_\theta(\mathbf x_t, c) - \boldsymbol\varepsilon_\theta(\mathbf x_t, \varnothing)\big)$, avec `guidance_scale` $= s = 1 + w$ : $s = 1$ est le modèle conditionné sans guidance. Le défaut de Stable Diffusion, $s = 7{,}5$, correspond à $w = 6{,}5$ dans la convention de Ho et Salimans, celle de ce chapitre. Avant de comparer deux chiffres de guidance, vérifie la convention.

La guidance a un prix : **deux** passes du réseau par pas (on les fait en un seul batch, en empilant les entrées avec $c$ et avec $\varnothing$), donc un échantillonnage deux fois plus cher.

---

## 205.8 · Évaluer : distance de Fréchet, diversité, mémorisation ⏩

### La distance de Fréchet

On évalue un modèle de diffusion comme le GAN du ch. 27 (🔁 R2) : on calcule des **features** pour des images réelles et générées par un réseau entraîné (l'avant-dernière couche d'Inception v3 pour le FID ; d'un petit classifieur MNIST dans le notebook), on ajuste une gaussienne à chaque nuage, et l'on mesure leur **distance de Fréchet** :

$$d_F^2 = \lVert \boldsymbol\mu_r - \boldsymbol\mu_g \rVert^2 + \operatorname{Tr}\big(\boldsymbol\Sigma_r + \boldsymbol\Sigma_g - 2(\boldsymbol\Sigma_r \boldsymbol\Sigma_g)^{1/2}\big).$$

C'est ta `frechet_distance_from_features` du ch. 27, et le code d'évaluation du mini-projet MP6 resservira tel quel (📦 B5.29). Trois règles pour que deux nombres se comparent : **les mêmes features**, **le même nombre d'images** (la distance estimée est biaisée vers le haut quand on a peu d'images, d'où les 50 000 échantillons du FID publié), **le même jeu de référence**. Une distance sur 64 images générées ne se compare qu'à une autre distance sur 64 images.

Pour un modèle de diffusion, elle sert surtout à **régler l'échantillonnage** (pas, planning, $\eta$, guidance, EMA ou non) : la courbe « distance contre temps de calcul » est la façon honnête de choisir (🔬 B5.25 ; 🏆 B5.31).

### Fidélité et diversité

Un seul nombre mélange deux qualités. Les **precision et recall génératifs** du ch. 27 les séparent : la part des échantillons près de vraies données (fidélité), la part des vraies données qui ont un échantillon près d'elles (diversité). Ainsi Nichol et Dhariwal ont montré qu'un DDPM couvre mieux la distribution qu'un GAN ; la guidance déplace le curseur dans l'autre sens.

### La mémorisation

Un générateur peut aussi être « trop bon » : rendre, à quelques pixels près, une image de son dataset d'entraînement. C'est la **mémorisation** (*memorization*) : vie privée, droit d'auteur, marques ; et aucune distance de Fréchet ne la voit, un modèle qui recopierait le dataset aurait une distance excellente (🧠 Q10).

Pour la chercher, on compare chaque échantillon à son **plus proche voisin** dans le dataset d'entraînement (ch. 13). Une distance faible ne suffit pas (des ciels bleus unis sont proches de beaucoup d'images) : N. Carlini et ses coauteurs (2023) déclarent une image « extraite » quand elle est **anormalement** proche de son voisin, comparée aux distances de ce voisin à ses propres voisins.

> ✋ **Arrête-toi — proche, ou anormalement proche ?** — Un échantillon est à la distance 2 de son plus proche voisin $a$ dans le dataset ; $a$ est à la distance 8 de sa propre voisine la plus proche. Avec le seuil « moins d'un tiers de cette distance », est-ce une copie ? Et si $a$ était à 4 de sa voisine ?
> Écris ta réponse avant de lire la suite.
>
> <details><summary>Réponse</summary>
>
> $2/8 = 0{,}25 < 1/3$ : copie. $2/4 = 0{,}5 > 1/3$ : pas une copie, ce coin du dataset est simplement dense (des images toutes proches les unes des autres).
>
> </details>

Leur constat principal : les modèles de diffusion de leur étude **mémorisent plus que les GAN** de même FID, la mémorisation augmente avec la qualité, et les images **dupliquées** dans le dataset sont de loin les plus mémorisées. Dans 🔬 B5.28, tu cherches les plus proches voisins de tes échantillons, pour deux tailles de dataset d'entraînement.

<details>
<summary>📚 Pour aller plus loin — les résultats de Carlini et coll. en détail (≈ 1 min)</summary>

- sur **Stable Diffusion**, en générant 500 images pour chacune des 350 000 légendes les plus dupliquées du dataset (175 millions d'images), ils retrouvent 94 images d'entraînement au sens strict de leur définition, et 109 en ajoutant celles qu'une inspection visuelle juge presque identiques : des photos de personnes, des logos ; Imagen, plus gros, en recrache davantage ;
- sur des modèles de diffusion entraînés sur **CIFAR-10**, ils extraient 1 280 images d'entraînement (2,5 % du dataset) ;
- les modèles de diffusion de leur étude **mémorisent plus que les GAN** de même FID (deux fois plus que StyleGAN-ADA), et la mémorisation augmente quand la qualité augmente ;
- les images **dupliquées** dans le dataset sont de loin les plus mémorisées : dédupliquer le dataset est la première parade, sans être suffisante.

G. Somepalli et ses coauteurs (2023) mesurent aussi la réplication de contenus par recherche d'images, et en trouvent dans Stable Diffusion.

</details>

<details>
<summary>🕰️ Mise à jour (2026) — évaluer un générateur : FID critiqué, DINOv2, CLIP score (≈ 1 min)</summary>

**En 2018 :** le jugement visuel, puis le FID tout neuf (ch. 27). · **Aujourd'hui :** le FID reste le nombre standard, critiqué : ses features d'Inception jugent mal ce qui s'éloigne d'ImageNet, et il ne suit pas toujours le jugement humain ; Stein et coll. (2023) recommandent une distance de Fréchet sur les features de **DINOv2** (B1), avec les precision et recall génératifs, le **CLIP score** pour le texte vers image, et une recherche de mémorisation. · **Faut-il quand même l'apprendre ?** Oui : la distance de Fréchet est le langage commun, à condition de dire sur quelles features et sur combien d'images. · *Sources :* [Stein et coll., arXiv:2306.04675](https://arxiv.org/abs/2306.04675v2) ; [Carlini et coll., arXiv:2301.13188](https://arxiv.org/abs/2301.13188v1).

G. Stein et coll. (2023) ont mené la plus grande évaluation humaine de générateurs publiée jusque-là : aucune des 17 mesures qu'ils comparent ne suit bien le jugement humain, aucune ne sait non plus détecter la mémorisation. Le **CLIP score** est la similarité entre l'image et le prompt dans l'espace de CLIP (B1). Sources : [Hessel et coll., CLIPScore, arXiv:2104.08718](https://arxiv.org/abs/2104.08718v3) ; [Somepalli et coll., arXiv:2212.03860](https://arxiv.org/abs/2212.03860v3).

</details>

---

## 205.9 · Paysage actuel : diffusion latente, transformers de diffusion, flow matching, texte vers image ⏩

### La diffusion latente

Un DDPM sur des pixels coûte cher : une image de 512 × 512 en couleurs a 786 432 valeurs, toutes traitées à chaque pas. R. Rombach et ses coauteurs (2022) font la diffusion dans l'**espace latent** d'un autoencodeur entraîné à part (ch. 25) : un **encodeur** réduit l'image d'un facteur $f$ en largeur et en hauteur (pour Stable Diffusion 1.x, $f = 8$ et 4 canaux : 512 × 512 × 3 devient 64 × 64 × 4, 48 fois moins de valeurs), la diffusion apprend et génère dans cette grille, exactement comme dans ce chapitre, et le **décodeur** rend l'image une seule fois, à la fin. C'est la **diffusion latente** (*latent diffusion*), le principe de Stable Diffusion (🧮 B5.8 chiffre ce qu'elle gagne).

> 🔗 **Lien avec le ch. 25** — L'autoencodeur d'une diffusion latente est un VAE à faible poids de KL : on lui demande une reconstruction fidèle, pas un espace où tirer au hasard ; c'est la diffusion qui génère (ligne 3 de la vignette du §205.1).

### Les transformers de diffusion

W. Peebles et S. Xie (2023) remplacent le U-Net par un **transformer de diffusion** (*diffusion transformer*, DiT) : le latent est découpé en **patchs**, comme une image dans un ViT (B3) ; pour une image de 256 × 256, le latent de 32 × 32 × 4 en patchs de 2 × 2 donne 256 tokens. Stable Diffusion 3, FLUX, Qwen-Image et les modèles vidéo comme Wan sont des transformers de diffusion.

<details>
<summary>📚 Pour aller plus loin — adaLN-Zero, DiT-XL/2, MM-DiT (≈ 1 min)</summary>

Dans un DiT, le pas et la classe ne passent plus par un biais ajouté, mais modulent les layer norms de chaque bloc (*adaLN-Zero*). Le plus grand modèle de Peebles et Xie, DiT-XL/2, atteint un FID de 2,27 sur ImageNet 256 × 256. Dans le MM-DiT de Stable Diffusion 3 (P. Esser et coll., 2024), les tokens d'image et de texte ont chacun leurs poids, et une attention commune les fait échanger dans les deux sens ; les modèles vidéo comme Wan lisent le texte par attention croisée.

</details>

### Flow matching et rectified flow

Le **flow matching** (Y. Lipman et coll., 2022) et le **rectified flow** (X. Liu et coll., 2022), sous des formes voisines, simplifient encore le processus direct : au lieu de la chaîne de DDPM, une **ligne droite** entre la donnée et le bruit, parcourue par un temps $s \in [0, 1]$ :

$$\mathbf x_s = (1 - s) \cdot \mathbf x_0 + s \cdot \boldsymbol{\varepsilon}, \qquad \frac{d\mathbf x_s}{ds} = \boldsymbol{\varepsilon} - \mathbf x_0 = \mathbf{v}.$$

Le réseau apprend la **vitesse** $\mathbf{v}$ de chaque point, par une MSE comme en 205.3 : $\big\lVert (\boldsymbol{\varepsilon} - \mathbf x_0) - \mathbf v_\theta(\mathbf x_s, s) \big\rVert^2$, avec $s$ tiré au hasard. Pour générer, on part d'un bruit pur ($s = 1$) et l'on suit le **champ de vitesses** (*velocity field*) appris jusqu'à $s = 0$, par la méthode d'Euler (encadré replié après le ✋).

> ✋ **Arrête-toi — combien de pas pour une ligne droite ?** — Un point part de $x = 3$ et suit une vitesse **constante** $v = -2$ pendant une durée 1. Combien de pas d'Euler faut-il pour arriver exactement, et où arrive-t-il ?
> Écris ta réponse avant de lire la suite.
>
> <details><summary>Réponse</summary>
>
> Un seul : $x = 3 + 1 \times (-2) = 1$, exact, parce que la vitesse ne change pas en route. C'est la promesse des trajectoires droites : très peu de pas.
>
> </details>

<details>
<summary>🧮 Rappel maths — la méthode d'Euler (≈ 1 min)</summary>

Pour suivre une trajectoire dont on connaît la vitesse en chaque point, $\frac{dx}{ds} = v(x, s)$, on avance par petits pas en supposant la vitesse constante sur chaque pas : $x(s + h) \approx x(s) + h \cdot v(x(s), s)$. C'est remplacer la courbe par sa tangente (0B). L'erreur vient de la courbure : sur $\frac{dy}{ds} = y$ avec $y(0) = 1$, la valeur exacte en $s = 1$ est $e \approx 2{,}718$ ; Euler donne $2$ en un pas ($h = 1$), $2{,}25$ en deux, $2{,}441$ en quatre, $2{,}594$ en dix. Si la vitesse est **constante** le long du chemin, un seul pas est exact. Pour remonter le temps (de $s = 1$ vers $s = 0$), on prend $h < 0$, soit $x \leftarrow x - |h| \cdot v$.

</details>

Chaque trajectoire de l'entraînement est droite, mais le réseau n'apprend qu'une **moyenne** des vitesses des trajectoires qui passent par un point (le ✋ de 205.1 vaut aussi ici) : le champ appris n'est pas exactement droit ; rectifier, c'est réentraîner sur les couples (bruit, image) du premier modèle pour le redresser. Ne confonds pas cette vitesse avec la « $\mathbf{v}$-prédiction » de Salimans et Ho, une autre combinaison de $\boldsymbol{\varepsilon}$ et de $\mathbf x_0$. Stable Diffusion 3 et FLUX sont des transformers de **rectified flow**. Tu compares les deux méthodes en 2D en 🔬 B5.20 (💼 E5).

<details>
<summary>📚 Pour aller plus loin — la boucle d'Euler, le lien avec DDIM, le sens du temps (≈ 2 min)</summary>

```python
x = rng.standard_normal((n, 2))                    # s = 1: pure noise (2-D points here)
for k in range(n_steps, 0, -1):                    # s = k/n_steps -> (k-1)/n_steps
    x = x - (1 / n_steps) * v_model(x, k / n_steps)    # one Euler step backwards in s
```

Le lien avec ce chapitre est étroit : la ligne droite du flow matching est un planning de bruit particulier (le signal décroît comme $1 - s$, le bruit croît comme $s$, sans préserver la variance) ; connaissant $\mathbf x_s$ et $s$, prédire $\mathbf{v}$ revient à prédire $\mathbf x_0 = \mathbf x_s - s \cdot \mathbf{v}$ ou $\boldsymbol{\varepsilon} = \mathbf x_s + (1 - s) \cdot \mathbf{v}$, et DDIM avec $\eta = 0$ est lui-même une méthode d'Euler, dans d'autres variables. Attention au sens du temps : Lipman et coll. vont du bruit ($s = 0$) vers la donnée ($s = 1$) ; Stable Diffusion 3, et ce chapitre, de la donnée ($s = 0$) vers le bruit ($s = 1$). SD3 tire $s$ plus souvent au milieu de $[0, 1]$ qu'aux bords, là où la tâche est la plus difficile.

</details>

### Du texte à l'image, et au-delà

Un modèle texte vers image moderne assemble donc un **encodeur de texte**, un **autoencodeur** d'images, un **transformer de diffusion** entraîné par flow matching dans l'espace latent, la **guidance sans classifieur**, souvent une **distillation**, et des fine-tunings sur des préférences humaines (le RLHF de B8) ; avec un axe de temps en plus, la même recette produit de la vidéo. Le DDPM de ce chapitre en contient chaque idée, en petit.

<details>
<summary>🕰️ Mise à jour (2026) — la bibliothèque diffusers, ses défauts, FLUX.2 (≈ 1 min)</summary>

**En 2018 :** Keras 2 seulement ; diffusers n'existe qu'à partir de 2022. · **Aujourd'hui :** diffusers (Hugging Face) fournit les échantillonneurs (`DDPMScheduler`, `DDIMScheduler`, `FlowMatchEulerDiscreteScheduler`…), les réseaux et des pipelines pré-entraînés ; le workbook la fige à 0.40.0 et s'en sert d'oracle pour tester ta `diffusion.py`. Ses défauts : écrêtage de $\hat{\mathbf{x}}_ 0$ activé, espacement `"leading"` pour DDIM, `guidance_scale` $= 1 + w$. · **Faut-il quand même l'apprendre ?** Oui pour s'en servir en projet, après avoir écrit soi-même les pas. · *Source :* [documentation de diffusers 0.40](https://huggingface.co/docs/diffusers/v0.40.0/en/api/schedulers/ddim).

diffusers compte plus de quarante échantillonneurs, des réseaux (`UNet2DModel`, des transformers de diffusion) et des pipelines prêts à l'emploi pour des modèles pré-entraînés. La version 0.40.0 (`requirements.txt`) s'installe avec torch 2.11 et transformers 5.21 ; les tests de ta `diffusion.py` qui s'en servent sont ignorés si elle est absente. Ses conventions sont celles de la fiche : indices de 0 à $T - 1$, variance $\tilde\beta_t$ par défaut (`variance_type="fixed_small"`). FLUX.2 utilise comme encodeur de texte un modèle vision-langage de 24 milliards de paramètres ; Qwen-Image-2.0-RL (2026) emprunte le fine-tuning par préférences aux modèles de langue. Sources : [`DDPMScheduler`](https://huggingface.co/docs/diffusers/v0.40.0/en/api/schedulers/ddpm) ; [diffusers sur PyPI](https://pypi.org/project/diffusers/0.40.0/).

</details>

### Transparence et provenance des contenus générés

Une image générée peut tromper (un faux document, un **deepfake**). Deux outils complémentaires signalent son origine : les **métadonnées de provenance** signées du standard **C2PA**, qu'une capture d'écran fait disparaître, et un **filigrane** invisible inscrit dans les pixels, plus robuste, que seul un détecteur adapté lit.

> 🕰️ **Mise à jour (2026) — la transparence des contenus générés** — **En 2018 :** aucune règle sur les contenus générés. · **Aujourd'hui :** l'article 50 de l'AI Act (règlement (UE) 2024/1689) s'applique depuis le **2 août 2026** : les fournisseurs de systèmes génératifs marquent leurs images, sons, vidéos et textes de façon **lisible par machine** et détectable (les systèmes déjà sur le marché ont jusqu'au 2 décembre 2026), et qui diffuse un deepfake doit dire qu'il est artificiel. · **Faut-il quand même l'apprendre ?** Oui : dès qu'un projet génère des images pour d'autres personnes, le marquage fait partie du livrable (⚖️ B5.10). · *Sources :* [règlement (UE) 2024/1689, art. 50](https://eur-lex.europa.eu/eli/reg/2024/1689/oj) ; [Commission européenne, code de bonnes pratiques](https://digital-strategy.ec.europa.eu/en/policies/code-practice-ai-generated-content).

<details>
<summary>📚 Pour aller plus loin — le code de bonnes pratiques, C2PA 2.4 (≈ 1 min)</summary>

Le **code de bonnes pratiques** sur la transparence des contenus générés, publié par la Commission le 10 juin 2026 et signé par environ 190 organisations fin juillet, propose de combiner métadonnées signées et filigrane invisible. OpenAI annonçait en mars 2025 des métadonnées C2PA sur toutes les images de GPT-4o ; la spécification C2PA est révisée plusieurs fois par an (version 2.4 en avril 2026). Sources : [Baker Botts, « EU AI Act Article 50 Transparency Obligations Go Live » (septembre 2026)](https://www.bakerbotts.com/thought-leadership/publications/2026/september/eu-ai-act-article-50-transparency-obligations-go-live) ; [spécification C2PA 2.4](https://spec.c2pa.org/specifications/specifications/2.4/specs/_attachments/C2PA_Specification.pdf) ; [OpenAI, fiche système (PDF), « C2PA metadata on all assets »](https://cdn.openai.com/11998be9-5319-4302-bfbf-1167e093f1fb/Native_Image_Generation_System_Card.pdf).

</details>

---

## Les pièges classiques ⚠️ (récapitulatif)

<details>
<summary>Quatorze pièges, d'un coup d'œil (≈ 2 min)</summary>

| Piège | Exemple | Ce qu'il faut faire |
|---|---|---|
| Confondre le pas de l'article et l'indice du code | `alpha_bars[t]` avec $t$ de 1 à $T$ : décalage d'un cran, et `alpha_bars[T]` hors du tableau | indices de 0 à $T - 1$ partout dans le code ; `alpha_bars_prev[0] = 1` |
| Mettre $\bar\alpha_t$ là où il faut $\sqrt{\bar\alpha_t}$ | `ab * x0 + (1 - ab) * eps` : la variance n'est plus préservée | coefficients $\sqrt{\bar\alpha_t}$ et $\sqrt{1 - \bar\alpha_t}$, dont les **carrés** font 1 |
| Laisser les images dans $[0, 1]$ | le bruit et l'écrêtage supposent $[-1, 1]$ : échantillons gris | `x * 2 - 1` avant l'entraînement, `(x + 1) / 2` pour afficher |
| Ajouter du bruit au dernier pas | `x = mean + sigma * z` aussi à l'indice 0 : images granuleuses | aucun tirage à l'indice 0 |
| Garder le planning linéaire en raccourcissant la chaîne | `np.linspace(1e-4, 0.02, 200)` : il reste 13 % de la variance de l'image à la fin | multiplier les bornes par $1\ 000/T$, ou le planning cosinus ; afficher $\bar\alpha$ au dernier indice |
| Oublier de remettre `alpha_bars[t]` en forme | un coefficient de forme `(N,)` aligné sur la largeur de l'image | forme `(N, 1, …, 1)`, avec autant d'axes que `x0` : `(N, 1, 1, 1)` pour des images, `(N, 1)` pour des points 2D |
| Concaténer au lieu d'additionner, ou l'inverse | une connexion de saut ajoutée, ou une convolution dont `in_channels` oublie la concaténation | concaténation dans le U-Net, et la convolution suivante attend la somme des canaux |
| Passer le pas brut au réseau | `t` comme un flottant de 0 à 999 | encodage sinusoïdal (ta `positional_encoding`), puis un MLP |
| Juger un entraînement à sa loss | « la loss ne baisse plus depuis 2 epochs » | regarder des échantillons à bruit de départ fixé, et une distance de Fréchet |
| Générer avec les poids bruts | les échantillons varient d'une epoch à l'autre | générer avec la copie EMA, réglée selon le nombre de pas d'entraînement |
| Une sous-séquence DDIM qui ne part pas du dernier indice | espacement `"leading"` : premier pas à l'indice 980 sur 1 000 | `np.linspace(T - 1, 0, n)` ou `"trailing"`, et l'afficher |
| Confondre les deux conventions de guidance | `guidance_scale = 5` lu comme $w = 5$ (c'est $w = 4$) | diffusers : $s = 1 + w$ ; dire laquelle on utilise |
| Comparer des distances de Fréchet incomparables | 64 échantillons contre 10 000, ou deux extracteurs de features | mêmes features, même nombre d'images, même référence |
| Conclure « il génère » sans chercher la copie | une distance de Fréchet excellente sur un petit dataset | plus proches voisins dans le dataset d'entraînement |

</details>

## Liens avec les autres chapitres 🔗

<details>
<summary>D'où vient chaque notion, et où elle resservira (≈ 1 min)</summary>

- **Ch. 2 et 4** : la loi normale, la variance d'une somme de variables indépendantes (la forme fermée) ; la règle de Bayes, le prior et le posterior (le posterior d'un pas).
- **Ch. 13** : les plus proches voisins, pour chercher la mémorisation.
- **Ch. 19 et 20** : AdamW, la moyenne mobile exponentielle (devenue EMA des poids) ; la boucle d'entraînement PyTorch, les connexions résiduelles, les normalisations (la group norm en est une de plus).
- **Ch. 21** : convolutions de stride 2, convolution transposée et suréchantillonnage, les deux branches du U-Net ; ses artefacts en damier se retrouvent dans un décodeur mal réglé.
- **Ch. 25** : le débruiteur, ancêtre direct du réseau de diffusion ; l'astuce de reparamétrisation, qui écrit la forme fermée ; l'ELBO, d'où vient la loss ; l'espace latent, où se fait la diffusion latente.
- **Ch. 27** : le DCGAN et l'effondrement de mode, à comparer ; ta distance de Fréchet et le code du MP6, qui évaluent les trois générateurs sur MNIST.
- **B1 et B3** : CLIP et DINOv2, pour conditionner par du texte et évaluer ; l'encodage sinusoïdal (ta `positional_encoding`), réutilisé pour le pas de temps ; l'attention croisée et le ViT, à la base des transformers de diffusion.
- **B6** : documenter un modèle (fiche modèle), la supervision humaine et l'AI Act, vus du côté de l'explicabilité et de l'équité.
- **B7** : passer du notebook au projet : ligne de commande avec `argparse`, configuration, graines et suivi des runs ; ton échantillonneur autonome (🛠️ B5.30) en est un premier pas.
- **B8** : le modèle de récompense appris sur des préférences humaines et le RLHF, que le fine-tuning des générateurs d'images récents emprunte aux modèles de langue (Qwen-Image-2.0-RL, 2026).

</details>

## Guide de lecture et de travail

**Tous les parcours lisent la fiche en entier** (≈ 1 h 10) : c'est le cours, d'où ses neuf sections ⏩ ; les encadrés repliés se sautent. Refais à la main ses exemples chiffrés, écris tes réponses papier dans `mon_travail/b5_diffusion/06_mes_reponses.md` et vérifie-les dans la partie 0 du notebook.

**Le notebook** télécharge MNIST et Fashion-MNIST (une fois) et entraîne en mode rapide un petit U-Net en quelques minutes de CPU ; les modes complets 🚀 tournent mieux sur un GPU de Colab. Les exercices de chaque parcours : `docs/PARCOURS.md`.

<details>
<summary>Les exercices de chaque parcours, en détail (≈ 1 min)</summary>

**Parcours rapide** : toute la fiche, les quiz Q1 à Q3 et Q5 à Q11, les trois rappels, les ✏️ B5.1, B5.2 et B5.4, 🧮 B5.8, 🗣️ B5.9 et ⚖️ B5.10 ; dans le notebook B5.12 à B5.14, B5.16, B5.17, B5.19 et B5.21 à B5.24 ; les cinq entretiens ; les corrigés de ✏️ B5.5, ∂ B5.6 et ∂ B5.7 à lire. **Parcours maths** : le quiz Q3, les ✏️ B5.1 à B5.5, ∂ B5.6 et B5.7, 🧮 B5.8, 📄 B5.11, puis dans le notebook B5.12, B5.14 et B5.16 à B5.20 (ta librairie, ses contrôles et les jouets 2D). **Parcours code** : tout le notebook (B5.12 à B5.31), et les corrigés de ✏️ B5.1 à B5.3, ✏️ B5.5, ∂ B5.6 et ∂ B5.7 à lire. Le quiz Q4 n'est dans aucun parcours réduit : fais-le dans le parcours complet. **Si tu bloques** : règle des 15 minutes, puis les indices de `04_indices.md`, un niveau à la fois.

</details>

<details>
<summary>📚 Pour aller plus loin — lectures (≈ 1 min)</summary>

- J. Ho, A. Jain et P. Abbeel, « [Denoising Diffusion Probabilistic Models](https://arxiv.org/abs/2006.11239v2) », NeurIPS 2020 (📄 B5.11) : la forme fermée, le posterior, la loss simplifiée et les deux algorithmes en une page chacun ; l'annexe B donne tous les réglages.
- L. Weng, « [What are Diffusion Models?](https://lilianweng.github.io/posts/2021-07-11-diffusion-models/) » (2021, mis à jour jusqu'en avril 2024) : toutes les dérivations de ce chapitre, pas à pas, puis DDIM, la guidance, la diffusion latente et la distillation, avec les notations de Ho et coll.
- C. Luo, « [Understanding Diffusion Models: A Unified Perspective](https://arxiv.org/abs/2208.11970v1) », 2022 : du VAE à la diffusion par l'ELBO, et l'équivalence des prédictions de $\boldsymbol{\varepsilon}$, de $\mathbf x_0$ et du score.
- J. Song, C. Meng et S. Ermon, « [Denoising Diffusion Implicit Models](https://arxiv.org/abs/2010.02502v4) », ICLR 2021, puis J. Ho et T. Salimans, « [Classifier-Free Diffusion Guidance](https://arxiv.org/abs/2207.12598v1) », 2022 : les deux articles derrière l'échantillonnage rapide et la guidance de ce chapitre.
- Le [cours de Hugging Face sur la diffusion](https://github.com/huggingface/diffusion-models-class/tree/72bf3dd739da641075dcff0ee54ce28e7a38a8ab) : DDPM avec diffusers, fine-tuning, guidance et Stable Diffusion, en notebooks qui tournent sur Colab.

</details>
