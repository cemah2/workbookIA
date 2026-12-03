# 25 · Autoencodeurs et VAE — fiche de cours

> **Ce que tu sauras faire.** Entraîner un réseau à recopier ses entrées à travers un passage étroit, pour qu'il invente son propre code, l'**espace latent** ; t'en servir pour réduire la dimension, débruiter et repérer des anomalies ; comprendre pourquoi ce code ne sait pas générer, puis écrire, en PyTorch et entièrement en NumPy, le **VAE** qui y remédie : l'astuce de reparamétrisation, la divergence KL entre gaussiennes, le compromis β. C'est l'étage du bas des générateurs d'images d'aujourd'hui.

| | |
|---|---|
| **Livre** | vol. 2, ch. 25 « Autoencoders », p. 1380-1457 (§25.1 à §25.10) ; annexe repliée en fin de fiche |
| **Temps total estimé** | ≈ 23,5 h : la fiche ≈ 1 h 05 (ses ✋ et son animation compris), exercices ≈ 22 h, 18 flashcards ≈ 0,6 h ; lecture d'origine facultative (annexe en fin de fiche) ; parcours rapide ≈ 11,3 h |
| **Prérequis** | ch. 2 (loi normale, règle des 68 %) · ch. 3 (ROC-AUC) · ch. 6 (divergence KL, nats) · ch. 12 (ACP, vecteurs propres) · ch. 16 à 19 (couches denses, ReLU et sigmoïde, cross-entropy binaire, rétropropagation, Adam) · ch. 20 (PyTorch, `nn.Module`) · ch. 21 (convolution, pooling, stride, convolution transposée) · ch. 23 et 24 (`DataLoader`, `state_dict`) |
| **Fichiers du chapitre** | `02_exercices.md` (quiz, rappels, papier, réflexion, entretien) · `03_notebook.ipynb` · `04_indices.md` · `05_solutions.md` et `05_solutions.ipynb` · `06_mes_reponses.md` · `flashcards.csv` |
| **mylearn** | `vae.py` : la reparamétrisation (passes avant et arrière), la divergence KL gaussienne et son gradient, l'interpolation linéaire et sphérique entre deux codes ; resservira au ch. 27 (les GAN), au MP6 et en B5 |

**Dans l'ordre 2026** : ce chapitre vient après B11 (évaluer et servir un LLM), qui suit B4 (les grands modèles de langage), et prépare le ch. 27 (les GAN), puis B5 (la diffusion), qui reprend son débruiteur et son espace latent.

## Feuille de route

**Objectif en une phrase :** passer de « un réseau qui recopie son entrée » à « un générateur dont je sais d'où viennent les codes ». **Temps :** ≈ 23,5 h ; parcours rapide ≈ 11,3 h.

1. ☐ **Notebook d'abord** : la mise en bouche (2 minutes, rien à écrire).
2. ☐ **Lis** §25.1 à §25.4 (réponds à chaque ✋ avant de déplier) → quiz Q1 à Q6, rappel R1 → ✏️ 25.1, 25.2, 🧮 25.9 → **notebook** 25.14 à 25.16.
3. ☐ **Lis** §25.5 et §25.6 → quiz Q7 à Q9, Q11 → ✏️ 25.6, ∂ 25.8 → **notebook** 25.17 à 25.23 (la manipulation « ligne droite ou grand cercle » après 25.20).
4. ☐ **Lis** §25.7 et §25.8 → quiz Q10, rappel R2 → ✏️ 25.3, 25.4 → **notebook** partie B, puis le bilan intermédiaire.
5. ☐ **Lis** §25.9 à §25.11 (regarde l'animation de la reparamétrisation) → quiz Q12, rappel R3 → ∂ 25.5, 25.7, 🧮 25.10, 🗣️ 25.11, ⚖️ 25.12, 📄 25.13 → **notebook** partie C (la manipulation β après 25.36, puis 25.38 en quatre marches), puis la **partie 0** en fin de notebook : reporte tes réponses courtes.
6. ☐ **Entretien** 25.E1 à 25.E5 à voix haute, une minute chacune.
7. ☐ **Flashcards** : 10 minutes par jour jusqu'au checkpoint.

Si tu bloques : 15 minutes, puis `04_indices.md`. Les encadrés repliés se sautent sans dommage.

<details>
<summary>Quel exercice pour quelle section (tableau de correspondance)</summary>

| Section | Quiz 🧠 et rappels 🔁 | Papier ✏️ ∂ 🧮 et réflexion | Notebook | Entretien 💼 |
|---|---|---|---|---|
| 25.1 et 25.2 Pourquoi, avec ou sans perte | Q1, Q2 | 25.9 | 25.37 | |
| 25.2.3 Mélanger deux représentations | Q3 | 25.2 | 25.21 | |
| 25.3 Le plus simple des autoencodeurs | Q4, Q5, R1 | 25.1, 25.9 | 25.14, 25.15 | |
| 25.4 Un meilleur autoencodeur | Q6, R2 | 25.1 | 25.15, 25.16, 25.22 | |
| 25.5 à 25.5.3 L'espace latent, mélanger | Q7, Q8 | 25.6 | 25.18 à 25.21 | |
| 25.5.4 et 25.7.2 Une entrée jamais vue | Q11 | | 25.17, 25.24, 25.37 | E4 |
| 25.6 L'autoencodeur et l'ACP | Q9 | 25.8 | 25.23 | E1 |
| 25.7 et 25.7.1 Autoencodeurs convolutifs | Q10 | 25.3, 25.12 | 25.24 | |
| 25.8 Débruiter | Q10 | 25.3, 25.4 | 25.25 à 25.27, 25.39 | |
| 25.9 et 25.9.1 Le VAE, la distribution des latents | Q12 | 25.6, 25.7, 25.11, 25.12 | 25.29, 25.31, 25.33 | E2 |
| 25.9.2 La structure d'un VAE | Q12, R3 | 25.5, 25.13 | 25.28, 25.30, 25.38 | E3 |
| 25.10 Explorer le VAE | Q12 | 25.6, 25.10 | 25.31 à 25.35 | E5 |
| 25.11 β, anomalies, aujourd'hui | | 25.7, 25.10 | 25.34, 25.36, 25.37 | E4, E5 |

</details>

## Objectifs d'apprentissage

À la fin de ce chapitre, tu sais :
1. **Expliquer** ce qu'est une compression avec ou sans perte, et le rôle du goulot dans un autoencodeur.
2. **Construire et entraîner** en PyTorch des autoencodeurs denses, convolutifs et débruiteurs.
3. **Analyser** un espace latent : carte à deux dimensions, perturbations, interpolation linéaire et sphérique.
4. **Relier** un autoencodeur linéaire à l'ACP, par le calcul puis par l'expérience.
5. **Dériver** l'astuce de reparamétrisation et la divergence KL gaussienne, puis les **implémenter** en NumPy.
6. **Entraîner** un VAE, **régler** le compromis entre reconstruction et KL (β) et l'**utiliser** comme générateur.
7. **Détecter** des anomalies grâce à l'erreur de reconstruction, et en connaître les limites.
8. **Situer** les autoencodeurs aujourd'hui : espaces latents des modèles de diffusion, latents discrets, autoencodeurs parcimonieux.

> 🎯 **Où tu vas t'en servir**
> - **Mini-projet :** MP6.3 : ton VAE convolutif, sa loss à la bonne échelle et son β (📦 25.30, 🔬 25.36) ; MP6.6 : la galerie d'interpolations sphériques avec ta `interpolate_latents` (🔨 25.20).
> - **Entretien :** « pourquoi un VAE génère-t-il, et pas un autoencodeur ? » (💼 25.E2), « explique l'astuce de reparamétrisation » (25.E3), « pourquoi Stable Diffusion travaille-t-il dans un espace latent ? » (25.E5).
> - **Métier :** la détection d'anomalies par reconstruction (pièces, transactions, capteurs) et les espaces latents des générateurs d'images, deux usages courants d'un ingénieur ML en 2026.
> - **Ce que tu sauras montrer :** un VAE écrit deux fois, en PyTorch et entièrement en NumPy avec ta librairie, vérifié contre `torch.autograd`, et son décodeur exporté en générateur testé.
> - **Si tu n'as que 20 minutes ce soir :** 🧠 25.Q12, 🔮 25.14, les dix premières flashcards.

## L'essentiel en 10 lignes

1. Une compression est **sans perte** si l'on peut retrouver exactement l'original, **avec perte** sinon ; JPEG et MP3 jettent beaucoup d'information, choisie pour que l'œil ou l'oreille la remarquent peu.
2. Un **autoencodeur** est un réseau entraîné à recopier son entrée : un **encodeur** $f_\theta$ réduit $\mathbf{x}$ à un **code** $\mathbf{z}$ de quelques nombres (le **goulot**), un **décodeur** $g_\phi$ reconstruit $\hat{\mathbf{x}} = g_\phi(\mathbf{z})$, et la loss mesure l'écart entre $\hat{\mathbf{x}}$ et $\mathbf{x}$.
3. La cible est l'entrée elle-même : aucun label n'est nécessaire. C'est de l'apprentissage **auto-supervisé**.
4. Un code n'est utile que si le réseau ne peut pas tricher : entraîné sur une seule image, un autoencodeur la mémorise au lieu de la comprimer.
5. La qualité dépend du nombre de latents (ce que le code peut porter) et de la capacité de l'encodeur et du décodeur (ce qu'ils savent calculer) ; un autoencodeur ne comprime bien que le genre de données qu'il a vu.
6. L'espace latent d'un autoencodeur classique est mal rangé : des régions vides, d'autres où les classes se mélangent ; décoder un point au hasard, ou le milieu de deux codes, donne souvent une forme sans signification.
7. Un autoencodeur **linéaire** entraîné à l'erreur quadratique apprend le même sous-espace que l'ACP ; les couches non linéaires et les convolutions lui permettent d'aller au-delà.
8. Un autoencodeur **débruiteur** reçoit une image bruitée et doit rendre l'image propre : il apprend ce qu'est une image plausible.
9. Un **VAE** fait sortir de l'encodeur une moyenne $\boldsymbol{\mu}$ et une log-variance $\log\boldsymbol{\sigma}^2$ par latent, tire $\mathbf{z} = \boldsymbol{\mu} + \boldsymbol{\sigma} \odot \boldsymbol{\varepsilon}$ avec $\boldsymbol{\varepsilon} \sim \mathcal{N}(\mathbf{0}, \mathbf{I})$ (l'**astuce de reparamétrisation**, qui laisse passer le gradient), et ajoute à la loss une **divergence KL** qui rapproche chaque code du prior $\mathcal{N}(\mathbf{0}, \mathbf{I})$.
10. Une fois entraîné, le décodeur d'un VAE seul est un **générateur** : on lui donne des tirages de $\mathcal{N}(\mathbf{0}, \mathbf{I})$, il rend des images nouvelles et plausibles. Aujourd'hui, ce rôle est surtout celui d'un premier étage : les générateurs d'images travaillent dans l'espace latent d'un autoencodeur de ce type.

![Un autoencodeur : l'encodeur réduit l'entrée de p valeurs à un code de d valeurs, le goulot, puis le décodeur la reconstruit ; la loss compare la sortie à l'entrée](figures/autoencodeur.png)

*À regarder : la carte du chapitre ; tout ce qui suit change une seule pièce de ce schéma : la largeur du goulot (§25.4), les couches (§25.7), l'entrée bruitée (§25.8), un code tiré au hasard (§25.9).*

> 📐 **Conventions de la fiche** — Une entrée $\mathbf{x}$ a $p$ valeurs (les $784$ pixels d'une image MNIST, ramenés dans $[0, 1]$), un code $\mathbf{z}$ en a $d$ : $d$ est la dimension de l'**espace latent**, comme dans `mylearn.vae`. Les mini-batches d'images sont en $(N, C, H, W)$. $\odot$ est le produit élément par élément, $\ln$ le logarithme népérien (les KL sont en **nats**) ; on garde l'écriture usuelle $\log\sigma^2$ pour la **log-variance**, la sortie `log_var` de l'encodeur ; $\mathcal{N}(\mu, \sigma^2)$ est la loi normale de moyenne $\mu$ et de **variance** $\sigma^2$.

## 25.1 · Pourquoi ce chapitre ? ⏩

Jusqu'ici, tous les réseaux du workbook recevaient une entrée et rendaient une réponse à son sujet : une classe, un nombre, le mot suivant. Un autoencodeur rend **l'entrée elle-même**, après l'avoir fait passer par un passage étroit. Ce détour apparemment inutile oblige le réseau à découvrir ce qui compte dans ses données. Il a deux usages pratiques, **réduire la dimension** d'un dataset (un résumé de quelques nombres par exemple, plus rapide à traiter ensuite) et **retirer le bruit** d'images, puis un troisième pour la variante **variationnelle** : fabriquer de nouvelles données qui ressemblent aux anciennes sans en copier aucune. S'y ajoute un quatrième, devenu courant : repérer ce qui ne ressemble pas aux données d'entraînement, parce que le réseau le reconstruit mal (§25.11).

L'autoencodeur n'est pas un concurrent des formats de compression : il apprend un code adapté à **son** dataset ; entraîné sur des chansons de trois minutes, il compresserait mal une symphonie.

## 25.2 · Introduction : comprimer

Un MP3 tient dans environ un dixième de la place d'un enregistrement brut, une photo JPEG dans un quinzième ou un vingtième, souvent sans différence visible. Les deux suivent le schéma de l'autoencodeur : un **encodeur** produit une forme compacte, un **décodeur** reconstruit à partir d'elle une version de l'original.

### 25.2.1 · Avec ou sans perte

Une transformation est **sans perte** quand elle est **inversible** : on retrouve exactement l'entrée à partir de la sortie (le ZIP, le code Morse du ch. 6). Elle est **avec perte** quand une partie de l'information disparaît pour de bon (retirer les voyelles d'un message, arrondir chaque nombre). Ce qui compte est le test de l'inversibilité, pas la taille. Un compresseur sans perte ne peut pas raccourcir **tous** les messages (il y a moins de messages courts que de longs) : il gagne sur les fréquents et perd un peu sur les rares (Huffman, ch. 6).

### 25.2.2 · Un encodage taillé pour son domaine

JPEG et MP3 jettent la plus grande partie de l'information, mais pas n'importe laquelle : leurs concepteurs ont étudié l'œil et l'oreille et retirent d'abord ce qu'on remarque le moins, au prix d'un compromis entre taille et **fidélité**. Un algorithme conçu par des spécialistes pour un type de données bat un autoencodeur généraliste sur ce type de données ; l'autoencodeur, lui, s'adapte tout seul à des données pour lesquelles personne n'a écrit d'algorithme.

### 25.2.3 · Mélanger deux représentations ⏩

Une idée reviendra tout le chapitre : on peut mélanger deux objets de deux façons.
- Le **mélange de contenu** combine les données brutes : superposer deux photos à 50 % chacune donne deux images transparentes l'une sur l'autre, pas un animal intermédiaire.
- Le **mélange paramétrique** (*parametric blending*) combine les nombres qui **décrivent** les objets : pour deux formes décrites par leur position, leur taille et leur teinte, mélanger ces paramètres donne une forme intermédiaire, à mi-chemin sur chaque paramètre.

![Deux rectangles mélangés : en haut, par leurs pixels (deux rectangles transparents superposés) ; en bas, par leurs paramètres (un rectangle intermédiaire)](figures/melanges.png)

*À regarder : la ligne du bas ne contient à chaque étape qu'un seul rectangle ; c'est ce qu'on espère d'un bon espace latent.*

Le mélange paramétrique ne marche que si les paramètres ont une structure qui s'y prête. Les codes compressés n'en ont souvent aucune : écris deux noms de fruits lettre par lettre, prends pour chaque position la lettre « du milieu » dans l'alphabet, et tu obtiens une suite de lettres qui ne veut rien dire. L'espoir du chapitre est qu'un autoencodeur, et surtout un VAE, apprenne un code où le milieu de deux codes se décode en un objet intermédiaire sensé.

## 25.3 · Le plus simple des autoencodeurs ⏩

Pour comprimer, il suffit de forcer les données à passer par un endroit du réseau qui a moins de nombres que l'entrée. Prends des photos de $100 \times 100$ pixels en niveaux de gris, soit $10\ 000$ valeurs, et deux couches denses : la première, de 20 neurones, est l'**encodeur** ; la seconde, de $10\ 000$ neurones (un par pixel), est le **décodeur**. Le passage étroit s'appelle le **goulot** (*bottleneck*), et ses 20 valeurs le **code**, ou les **variables latentes** (du latin *lateo*, « être caché »). Chaque image est à la fois l'entrée et la cible : on parle d'apprentissage **auto-supervisé** (*self-supervised*), puisque la cible est fabriquée à partir de l'entrée.

$$\mathbf{z} = f_\theta(\mathbf{x}), \qquad \hat{\mathbf{x}} = g_\phi(\mathbf{z}), \qquad L_{\text{rec}} = \frac{1}{n}\sum_{i=1}^{n} \lVert \mathbf x_i - \hat{\mathbf{x}}_ i \rVert^2$$

L'erreur quadratique (la MSE, ch. 9) est le choix le plus simple. Pour des pixels dans $[0, 1]$, on emploie souvent la **cross-entropy binaire** pixel par pixel (ch. 18), qui traite chaque pixel comme une probabilité d'être allumé.

> ✋ **Arrête-toi — un pixel blanc rendu gris clair** — Un pixel vaut 1 et le réseau rend 0,9. Que vaut l'erreur quadratique de ce pixel ? Et sa cross-entropy binaire, $-\ln 0{,}9$ ? Laquelle punit le plus ce petit écart ?
> Écris ta réponse avant de lire la suite.
>
> <details><summary>Réponse</summary>
>
> Erreur quadratique : $(1 - 0{,}9)^2 = 0{,}01$. Cross-entropy : $-\ln 0{,}9 \approx 0{,}105$, dix fois plus : elle punit davantage un pixel « sûr » mal rendu, et son gradient ne s'écrase pas près de 0 ou de 1.
>
> </details>

La cross-entropy binaire d'une image s'écrit :

$$L_{\text{BCE}} = -\sum_{j=1}^{p} \left[x_j \ln \hat x_j + (1 - x_j) \ln (1 - \hat x_j)\right]$$

> 🕰️ **Mise à jour (2026) — l'apprentissage auto-supervisé** — **En 2018 :** l'autoencodeur passait pour un cas un peu à part, qualifié de « semi-supervisé » (un terme qui désigne en fait un mélange de données étiquetées et non étiquetées). · **Aujourd'hui :** l'auto-supervision est la façon normale de pré-entraîner les grands modèles : prédire le mot suivant pour un LLM, reconstruire les morceaux masqués d'une image pour un *masked autoencoder*. · **Faut-il quand même l'apprendre ?** Oui : l'autoencodeur en est l'ancêtre le plus simple. · *Sources :* [LeCun et Misra, Meta AI, 2021](https://ai.meta.com/blog/self-supervised-learning-the-dark-matter-of-intelligence/) ; [He et coll., CVPR 2022](https://arxiv.org/abs/2111.06377).

**L'autoencodeur qui ne savait redessiner qu'une image.** Entraîné longtemps sur une seule photo (un tigre), le réseau la reconstruit presque parfaitement, moustaches comprises : 20 nombres suffiraient-ils pour $10\ 000$ pixels ? Non : il l'a **mémorisée**. On l'explique d'ordinaire par les **biais** des $10\ 000$ neurones de sortie, qui suffisent à ranger toute l'image, et l'on montre qu'une image entièrement noire, où seuls les biais agissent, redonne encore un tigre reconnaissable. Où un réseau range-t-il vraiment une image ? Le 🔮 25.14 te le fera chercher. Quoi qu'il en soit, un réseau de plusieurs centaines de milliers de paramètres pour ranger $10\ 000$ nombres n'a rien comprimé du tout.

Le vrai test est d'entraîner le réseau sur **beaucoup** d'images : avec une centaine de photos, il ne peut plus tricher, et sa reconstruction du tigre devient une tache floue sans rapport. Augmenter le goulot aiderait, mais irait contre le but : on veut le plus petit code possible.

> 💼 **En entreprise** — L'erreur d'entraînement ne prouve rien : une reconstruction parfaite des images d'entraînement peut cacher une mémorisation. On juge un autoencodeur comme tout modèle : sur des données qu'il n'a pas vues, avec un jeu de validation et un jeu de test (ch. 8).

## 25.4 · Un meilleur autoencodeur ⏩

Sur MNIST ($28 \times 28 = 784$ pixels, $60\ 000$ images d'entraînement), le même autoencodeur à deux couches denses, avec un goulot de 20, rend des chiffres flous mais reconnaissables. Avec 10 latents, les chiffres se déforment (un 4 tourne au 9) ; avec 3, ce sont des taches qui rappellent vaguement des chiffres. Un autoencodeur a besoin de deux choses : **assez de latents** pour porter l'information, et **assez de capacité** (de poids, de couches) pour calculer un bon code et le décoder.

D'où l'**autoencodeur profond** : plusieurs couches denses de plus en plus étroites jusqu'au goulot, puis de plus en plus larges jusqu'à la sortie, souvent en divisant la largeur par deux d'une couche à l'autre (une habitude, pas une règle). Toujours avec 20 latents, les reconstructions deviennent bien plus nettes.

En PyTorch, un autoencodeur est un `nn.Module` qui contient deux sous-modules, ce qui permet d'appeler l'encodeur ou le décodeur seul. Un modèle plus petit que ceux du notebook, pour la structure :

```python
import torch
from torch import nn

class TinyAE(nn.Module):
    def __init__(self, d=8):
        super().__init__()
        self.encoder = nn.Sequential(nn.Flatten(), nn.Linear(784, 64), nn.ReLU(), nn.Linear(64, d))
        self.decoder = nn.Sequential(nn.Linear(d, 64), nn.ReLU(), nn.Linear(64, 784),
                                     nn.Unflatten(1, (1, 28, 28)))

    def forward(self, x):                  # x: (N, 1, 28, 28), pixels in [0, 1]
        return self.decoder(self.encoder(x))   # logits, one per pixel

model = TinyAE()
loss_fn = nn.BCEWithLogitsLoss()           # sigmoid + binary cross-entropy, in one stable function
for x, _ in loader:                        # the labels are ignored
    loss = loss_fn(model(x), x)            # the target is the input itself
    optimizer.zero_grad(); loss.backward(); optimizer.step()
```

Deux détails comptent. Le code `z` n'a **pas d'activation** : un latent peut être négatif ou grand. Et la sortie est faite de **logits** : `BCEWithLogitsLoss` y applique la sigmoïde à l'intérieur, de façon stable, et l'on écrit `torch.sigmoid(model(x))` pour obtenir l'image reconstruite.

<details>
<summary>🕰️ Mise à jour (2026) — les couches d'un autoencodeur en PyTorch (≈ 1 min)</summary>

**En 2018 :** Keras 2, `Dense`, `Conv2D`, `UpSampling2D`, sortie sigmoïde et loss `binary_crossentropy`. · **Aujourd'hui :** `nn.Linear`, `nn.Conv2d`, `nn.Upsample` ou `nn.ConvTranspose2d`, et `nn.BCEWithLogitsLoss` sur des logits, que la documentation de PyTorch recommande plutôt que `nn.Sigmoid` suivi de `nn.BCELoss`, pour la stabilité numérique. · **Faut-il quand même l'apprendre ?** Oui : les architectures classiques se traduisent couche pour couche (`annexes/keras_vers_pytorch.md`). · *Sources :* [BCEWithLogitsLoss](https://docs.pytorch.org/docs/2.11/generated/torch.nn.BCEWithLogitsLoss.html), [ConvTranspose2d](https://docs.pytorch.org/docs/2.11/generated/torch.nn.ConvTranspose2d.html), [Upsample](https://docs.pytorch.org/docs/2.11/generated/torch.nn.Upsample.html).

</details>

## 25.5 · Explorer l'autoencodeur

À quoi ressemble le code d'un autoencodeur profond à 20 latents, et que fait le décodeur de codes modifiés ?

### 25.5.1 · Les variables latentes de près

Dans la version classique, une ReLU au goulot rend les 20 latents positifs, jusqu'à quelques centaines. On leur ajoute un bruit uniforme de plus en plus fort : entre −1 et 1, rien ne change ; entre −10 et 10, les traits s'abîment mais les chiffres restent lisibles ; entre −100 et 100, on ne reconnaît plus rien. Ajouter ±100 à **un seul** latent abîme certains chiffres et presque pas d'autres : ceux qui dépendaient peu de ce latent. Enfin, des latents tirés au hasard entre 0 et 25 se décodent en taches blanches qui ne sont pas des chiffres.

La conclusion compte pour la suite : dans un autoencodeur classique, **rien n'indique où sont les codes valides**. Un bruit ne se juge qu'en proportion de l'échelle des latents, et un code tiré au hasard tombe presque toujours dans une région que le décodeur n'a jamais reçue.

### 25.5.2 · L'espace des paramètres

Pour voir l'espace latent, on réduit le goulot à **2** latents, au prix de reconstructions très floues, et l'on place en points colorés les codes de $10\ 000$ images (la moitié haute de la figure du §25.9.1). La carte est structurée : les 0, les 1 et les 3 ont leurs régions, les 4, 7 et 9 se chevauchent, et un coin rassemble plusieurs classes en vrac ; à l'intérieur d'une région, des styles proches (des 1 droits, puis des 1 penchés) ont des codes proches. Décoder une grille de points de la carte montre des chiffres qui se transforment d'une région à l'autre. Mais la carte a aussi de grands **espaces vides**, et ses classes s'étalent en longues traînées.

### 25.5.3 · Mélanger des variables latentes ⏩

Revenu à 20 latents, on fait un **mélange paramétrique** où les paramètres sont les latents : la moyenne des codes de deux chiffres, latent par latent, décodée. Le résultat n'est pas une superposition des deux images : le réseau cherche une forme qui a quelque chose des deux, parfois un troisième chiffre (un mélange de 2 et de 4 qui ressemble à un 8). Avec six étapes entre deux codes, les formes intermédiaires deviennent vite étranges, même entre deux 5 : la ligne droite traverse des régions vides de l'espace latent.

L'interpolation **linéaire** entre deux codes $\mathbf z_0$ et $\mathbf z_1$ s'écrit $\mathbf{z}(t) = (1 - t) \cdot \mathbf z_0 + t \cdot \mathbf z_1$, pour $t$ de 0 à 1. Pour les espaces latents gaussiens du VAE, on lui préfère souvent l'interpolation **sphérique**.

> ✋ **Arrête-toi — la norme d'un tirage en dimension 400** — Pour $\mathbf{z} \sim \mathcal{N}(\mathbf{0}, \mathbf I_{400})$, quelle norme $\lVert\mathbf{z}\rVert$ attends-tu, à peu près ? Et pour le milieu de deux tirages indépendants ?
> Écris ta réponse avant de lire la suite.
>
> <details><summary>Réponse</summary>
>
> $\mathbb{E}\lVert\mathbf{z}\rVert^2 = 400$, donc une norme proche de $\sqrt{400} = 20$. Le milieu a des coordonnées de variance $\tfrac{1}{4} + \tfrac{1}{4} = \tfrac{1}{2}$, donc une norme proche de $\sqrt{200} \approx 14$ : bien plus près du centre que tout tirage.
>
> </details>

> 🧮 **Rappel maths — la norme d'un tirage gaussien en grande dimension** — Si $\mathbf{z} \sim \mathcal{N}(\mathbf{0}, \mathbf I_d)$, ses $d$ coordonnées sont des gaussiennes indépendantes de moyenne 0 et de variance 1, donc $\mathbb{E}\lVert \mathbf{z} \rVert^2 = \sum_{j} \mathbb{E}[z_j^2] = d$. Quand $d$ grandit, $\lVert\mathbf{z}\rVert$ se concentre autour de $\sqrt{d}$ : presque aucun tirage ne tombe près du centre, alors que la densité y est la plus forte (il y a très peu de place près du centre en grande dimension). En deux dimensions, $P(\lVert\mathbf{z}\rVert \le r) = 1 - e^{-r^2/2}$. Le milieu de deux tirages indépendants a une norme typique plus petite : la ligne droite entre deux codes typiques passe par une zone où presque aucun code n'existe.

![Les normes de 40 000 tirages de N(0, I_d) pour trois dimensions d : elles se rassemblent autour de √d](figures/normes_gaussiennes.png)

*À regarder : plus* $d$ *est grand, plus le pic est étroit et loin de 0 ; aucun tirage de grande dimension n'est « près du centre ».*

> 🧮 **Rappel maths — l'interpolation sphérique (slerp)** — Soit $\Omega$ l'angle entre $\mathbf z_0$ et $\mathbf z_1$, avec $\cos\Omega = \frac{\mathbf z_0 \cdot \mathbf z_1}{\lVert\mathbf z_0\rVert\thinspace\lVert\mathbf z_1\rVert}$. L'interpolation sphérique est
> $$\text{slerp}(\mathbf z_0, \mathbf z_1; t) = \frac{\sin((1 - t) \cdot \Omega)}{\sin\Omega} \cdot \mathbf z_0 + \frac{\sin(t \cdot \Omega)}{\sin\Omega} \cdot \mathbf z_1, \qquad 0 \le t \le 1.$$
> Pour $t = 0$ elle vaut $\mathbf z_0$, pour $t = 1$ elle vaut $\mathbf z_1$. Entre deux vecteurs de même norme, elle reste sur la sphère de cette norme et avance d'un angle constant : elle suit l'arc de grand cercle au lieu de couper par l'intérieur. Quand $\sin\Omega$ est presque nul (vecteurs parallèles ou opposés), on revient à la ligne droite. Ken Shoemake l'a introduite en 1985 pour animer des rotations ; T. White l'a proposée pour les espaces latents gaussiens en 2016.

![Sept points entre deux codes de même norme : la ligne droite coupe à l'intérieur du cercle, slerp suit l'arc](figures/slerp.png)

*À regarder : les points orange de la ligne droite se rapprochent du centre au milieu du trajet ; les points bleus du slerp restent sur le cercle.*

### 25.5.4 · Une entrée jamais vue ⏩

Donne à un autoencodeur de chiffres une photo réduite à $28 \times 28$ pixels (le tigre, par exemple) : il n'a aucun moyen de la représenter. Il « voit » un chiffre là où il n'y en a pas et rend un assemblage de morceaux de chiffres, avec le cadre noir que presque toutes les images MNIST ont sur leurs bords. Le code n'a de sens que pour le genre de données qui l'a construit. Cette faiblesse devient un outil, la **détection d'anomalies** (§25.11), à condition d'en connaître les limites.

## 25.6 · Discussion : l'autoencodeur et l'ACP

L'ACP (ch. 12) garde les directions où les données varient le plus. Un autoencodeur bien précis fait exactement la même chose : c'est un résultat ancien (Bourlard et Kamp 1988, Baldi et Hornik 1989).

> ✋ **Arrête-toi — un plan, puis une sphère** — Des points en 3D vivent exactement dans un plan qui passe par l'origine. Un autoencodeur linéaire à 2 latents, bien entraîné : quelle erreur de reconstruction ? Et si les points vivent sur une sphère ?
> Écris ta réponse avant de lire la suite.
>
> <details><summary>Réponse</summary>
>
> Erreur nulle pour le plan : un code linéaire de 2 nombres suffit à décrire un plan. Pour la sphère, l'erreur ne s'annule pas : une projection linéaire sur un plan écrase la surface courbe, il faut un encodeur non linéaire.
>
> </details>

> 🧮 **Rappel maths — projection orthogonale et ACP** — Pour un vecteur unitaire $\mathbf{w}$, la projection orthogonale de $\mathbf{x}$ sur la droite engendrée par $\mathbf{w}$ est $(\mathbf{w}^\top\mathbf{x})\mathbf{w}$ : le nombre $\mathbf{w}^\top\mathbf{x}$ est sa coordonnée sur la droite. Pour des données centrées de matrice de covariance $\mathbf{C}$, la variance des coordonnées vaut $\mathbf{w}^\top\mathbf{C}\mathbf{w}$, et, par Pythagore, l'erreur moyenne de projection vaut la variance totale moins cette quantité. Minimiser l'erreur de projection, c'est donc maximiser la variance projetée : la meilleure droite est celle du premier vecteur propre de $\mathbf{C}$ (ch. 12). Avec $d$ directions, $\mathbf{X}\mathbf{W}\mathbf{W}^\top$ projette sur le sous-espace des colonnes orthonormées de $\mathbf{W}$, et
> $$\min_{\mathbf{W}} \lVert \mathbf{X} - \mathbf{X}\mathbf{W}\mathbf{W}^\top \rVert_F^2$$
> est atteint quand ces colonnes engendrent le sous-espace des $d$ premières composantes principales.

Un **autoencodeur linéaire** (des couches sans activation, sans biais, sur des données centrées), entraîné à l'erreur quadratique avec un code de $d$ valeurs, calcule une reconstruction de ce type : son code est $\mathbf{z} = \mathbf W_e^\top\mathbf{x}$, sa sortie $\hat{\mathbf{x}} = \mathbf W_d\mathbf{z}$. À l'optimum, sa sortie est la projection sur le sous-espace des $d$ premières composantes principales. Il en retrouve le **sous-espace**, pas les axes eux-mêmes : une rotation du code, compensée par le décodeur, donne la même reconstruction, et rien ne force ses latents à être orthogonaux ni rangés par variance. La démonstration ∂ 25.8 le fait dans le plan, l'expérience 🔬 25.23 le vérifie sur MNIST.

![Un nuage centré, la droite apprise par un autoencodeur linéaire à un latent, et les reconstructions (projections)](figures/ae_lineaire_acp.png)

*À regarder : chaque point reconstruit tombe perpendiculairement sur la droite, comme une projection de l'ACP.*

> ⚠️ **Piège classique — un autoencodeur profond n'est pas une ACP** — L'équivalence ne vaut que pour l'autoencodeur **linéaire** entraîné à l'erreur quadratique. Avec des ReLU, l'encodeur peut suivre une surface courbe (une **variété**) que l'ACP ne peut approcher qu'avec plus de dimensions ; c'est justement pour cela qu'on l'utilise (Hinton et Salakhutdinov, 2006). Dire « un autoencodeur, c'est une ACP » d'un réseau profond est faux.

<details>
<summary>📚 Pour aller plus loin — des chiffres reconstruits par l'ACP (≈ 1 min)</summary>

![Des chiffres reconstruits à partir de k composantes principales : un code de k nombres, avec perte](figures/acp_chiffres.png)

*À regarder : avec peu de composantes, l'ACP rend des chiffres flous mais lisibles ; c'est la référence linéaire qu'un autoencodeur doit battre.*

</details>

> 💼 **En entreprise** — ACP d'abord : sur des données tabulaires, essaie l'ACP avant un autoencodeur : elle est exacte, sans hyperparamètres, rapide, et ses composantes s'interprètent. L'autoencodeur se justifie quand les données ont une structure non linéaire (images, sons) ou quand on veut aussi débruiter ou générer.

## 25.7 · Autoencodeurs convolutifs ⏩

Pour des images, les convolutions s'imposent (ch. 21). L'autoencodeur convolutif classique réduit une image de $28 \times 28$ à un bloc de $7 \times 7$ par deux max poolings, avec des convolutions $3 \times 3$ de 16, puis 8, puis 3 filtres : son code est un petit tenseur à 3 canaux. Le décodeur fait le chemin inverse avec deux **suréchantillonnages** (*upsampling*), qui doublent la hauteur et la largeur en répétant chaque valeur, chacun suivi d'une convolution, la seconde à un seul filtre, qui rend l'image. En PyTorch, le suréchantillonnage est `nn.Upsample(scale_factor=2)` ; une convolution de `padding=1` garde la taille, un `MaxPool2d(2)` la divise par deux, et ne change pas le nombre de canaux (✏️ 25.3 suit toutes les formes).

Entraîné, cet autoencodeur rend des chiffres presque identiques aux entrées, bien meilleurs que ceux des autoencodeurs denses, avec un code pourtant plus grand qu'eux. Les expériences de bruit donnent la même histoire qu'au §25.5.1 : un bruit léger passe, un bruit fort détruit les chiffres, un code aléatoire se décode en taches.

> 🧮 **Rappel maths — la taille de sortie d'une convolution transposée** — Au ch. 21, la convolution transposée sert à agrandir une image en apprenant comment. Pour une entrée de hauteur $H_{in}$, un noyau $k$, un stride $s$, un padding $p$ et un `output_padding` $p_{out}$ :
> $$H_{out} = (H_{in} - 1) \cdot s - 2p + k + p_{out}.$$
> Plusieurs tailles d'entrée d'une convolution de stride 2 donnent la même taille de sortie (on arrondit vers le bas) ; `output_padding` (strictement plus petit que le stride) choisit laquelle retrouver au retour. Les poids de `nn.ConvTranspose2d(C_in, C_out, k)` ont la forme `(C_in, C_out, k, k)`, l'inverse de ceux de `nn.Conv2d`.

### 25.7.1 · Mélanger les variables latentes ⏩

Les moyennes de codes du convolutif ressemblent davantage à des fondus enchaînés : la transition d'un 1 à un 0 superpose les deux traits plus qu'elle ne transforme l'un en l'autre. Entre deux 5, en revanche, toutes les étapes sont des 5 lisibles, mieux qu'avec l'autoencodeur dense.

### 25.7.2 · Une entrée jamais vue ⏩

La photo réduite passe un peu mieux dans le convolutif : vues de loin, ses grandes masses sombres se placent à peu près là où étaient les siennes. Le réseau cherche toujours la photo dans un espace de chiffres, mais ses filtres locaux conservent un peu de la structure de l'image.

## 25.8 · Débruiter ⏩

Un usage très répandu des autoencodeurs est le **débruitage** : retirer des points trop clairs ou trop sombres d'une image, comme les grains d'une photo prise de nuit ou d'un rendu 3D arrêté trop tôt. On fabrique des paires (image bruitée, image propre) : à chaque pixel d'une image, on ajoute un tirage gaussien, puis on **écrête** dans $[0, 1]$. L'autoencodeur reçoit l'image **bruitée** en entrée et l'image **propre** comme cible.

```python
noisy = (clean + sigma * torch.randn_like(clean)).clamp(0.0, 1.0)   # new noise at every batch
loss = loss_fn(model(noisy), clean)                                # the target is the clean image
```

L'architecture classique vient d'un billet de blog de F. Chollet (2016) : deux convolutions de 32 filtres suivies chacune d'un pooling, puis deux convolutions suivies chacune d'un suréchantillonnage, et une convolution finale à un filtre. Son « code » a **plus** de valeurs que l'image : ce n'est plus de la compression, et ce n'est pas un problème, puisque le but est de retirer le bruit. Une seconde version remplace pooling et suréchantillonnage par des convolutions de stride 2 et des convolutions transposées, pour un résultat très proche et un entraînement plus rapide (🔬 25.27 mesure les deux).

> ✋ **Arrête-toi — des décibels de tête** — Une image débruitée a une MSE de 0,001 face à l'image propre (pixels dans $[0, 1]$). Quel PSNR, en décibels ? Et si l'on divise cette MSE par 4 ?
> Écris ta réponse avant de lire la suite.
>
> <details><summary>Réponse</summary>
>
> $10 \log_{10}(1 / 0{,}001) = 30$ dB. Diviser la MSE par 4 ajoute $10 \log_{10} 4 \approx 6$ dB : 36 dB.
>
> </details>

> 🧮 **Rappel maths — le PSNR** — Pour mesurer un débruitage, on compare l'image rendue à l'image propre par le **PSNR** (*peak signal-to-noise ratio*), en décibels. Pour des pixels dans $[0, 1]$ (la valeur maximale vaut 1) :
> $$\text{PSNR} = 10 \log_{10} \frac{1}{\text{MSE}}.$$
> Diviser la MSE par 10 ajoute 10 dB. Plus le PSNR est grand, plus l'image est proche de l'originale. Il ne dit pas tout : deux images de même PSNR peuvent paraître très différentes à l'œil (on complète par des mesures de structure, comme le SSIM, ou par l'œil).

![Trois lignes : 1) le débruiteur du chapitre rend un chiffre propre à partir d'un chiffre bruité, en une passe ; 2) la diffusion part du bruit pur et applique le même débruiteur T fois ; 3) la diffusion latente fait la même chose sur un petit latent, puis le décodeur d'un VAE rend l'image](figures/vignette_debruiteur_diffusion.png)

*À regarder : de la ligne 1 à la ligne 2, le débruiteur ne change pas, on l'applique à tous les niveaux de bruit ; de la ligne 2 à la ligne 3, on débruite un latent au lieu des pixels, et le décodeur du VAE fait le dernier pas.*

> 🕰️ **Mise à jour (2026) — le débruitage** — **En 2018 :** un autoencodeur convolutif sur MNIST bruité. · **Aujourd'hui :** les moteurs de rendu embarquent des débruiteurs neuronaux (Intel Open Image Denoise, NVIDIA OptiX) ; surtout, débruiter pour apprendre est au cœur des **modèles de diffusion**, qui génèrent une image en débruitant un bruit pur, étape par étape (la figure ci-dessus). · **Faut-il quand même l'apprendre ?** Oui : le débruiteur du chapitre est l'ancêtre direct du réseau qui fait le travail dans une diffusion (bonus B5). · *Sources :* [Ho, Jain et Abbeel, NeurIPS 2020](https://arxiv.org/abs/2006.11239) ; [Open Image Denoise](https://www.openimagedenoise.org/) ; [OptiX](https://developer.nvidia.com/optix-denoiser).

## 25.9 · Les autoencodeurs variationnels ⏩

Les autoencodeurs vus jusqu'ici cherchent le code le plus efficace pour reconstruire. Le **VAE** (*variational autoencoder*) garde la même forme, mais vise autre chose : une fois entraîné, il doit pouvoir **générer** autant de nouvelles données qu'on veut, semblables à celles du dataset sans en copier aucune, comme un peintre qui aurait tant peint de cerisiers qu'il en invente de nouveaux, plausibles. Donner des nombres au hasard au décodeur d'un autoencodeur classique ne donne que des taches : il faut un espace latent organisé autrement.

Autre différence : un autoencodeur entraîné est **déterministe** (la même entrée donne toujours la même sortie) ; un VAE tire un nombre au hasard dans son encodeur, et rend une sortie un peu différente à chaque passage de la même entrée.

### 25.9.1 · La distribution des variables latentes ⏩

![En haut, la carte à 2 latents d'un autoencodeur : des traînées colorées par chiffre autour d'un coin où tout se mêle, des axes de −8 à 14, et douze croix rouges, des tirages de N(0, I), toutes dans ce coin ; en bas, celle d'un VAE : un disque dense de −3 à 3 où les douze mêmes croix se répartissent ; à droite de chaque carte, sa grille décodée ; sous chaque carte, les douze tirages décodés](figures/carte_latente_ae_vae.png)

*À regarder : les croix rouges. Chez l'autoencodeur, les douze tirages de* $\mathcal{N}(\mathbf{0}, \mathbf{I})$ *tombent tous dans le coin mêlé (son échelle est arbitraire : rien ne dit où tirer) et se décodent surtout en 9 ; chez le VAE, ils couvrent tout le disque et donnent des chiffres variés.*

La carte de l'autoencodeur classique a deux défauts pour générer : des **zones vides**, où un code tiré au hasard ne correspond à rien, et des **zones mêlées**, où plusieurs chiffres se partagent les mêmes codes. Un espace latent dont on puisse tirer des codes doit remplir trois exigences :
1. tous les codes sont **rassemblés dans une région connue**, pour savoir où tirer ;
2. des entrées semblables ont des **codes proches** ;
3. il y a **le moins de trous possible**.

Pour la première, le VAE impose que les codes suivent, latent par latent, une **gaussienne centrée réduite** : moyenne 0, écart-type 1, soit environ 68 % des valeurs entre −1 et 1 (ch. 2). C'est le **prior** $p(\mathbf{z}) = \mathcal{N}(\mathbf{0}, \mathbf{I})$ : en dimension $d$, $d$ gaussiennes indépendantes, une bosse dense au centre. Une fois l'entraînement fini, on tire des codes de cette loi pour générer. L'idéal n'est jamais atteint : il y a un compromis entre la ressemblance des codes à cette gaussienne et la précision des reconstructions, que l'entraînement règle de lui-même.

> 🧮 **Rappel maths — densité et espérance d'une gaussienne** — Une variable continue $z$ a une **densité** $q(z)$ : la probabilité qu'elle tombe dans un petit intervalle autour de $z$ vaut à peu près $q(z)$ fois la largeur de l'intervalle (ch. 2). Pour la loi $\mathcal{N}(\mu, \sigma^2)$,
> $$q(z) = \frac{1}{\sqrt{2\pi\sigma^2}} \cdot \exp\left(-\frac{(z - \mu)^2}{2\sigma^2}\right), \qquad \ln q(z) = -\tfrac{1}{2}\ln(2\pi\sigma^2) - \frac{(z - \mu)^2}{2\sigma^2}.$$
> L'**espérance** d'une fonction $h(z)$ est la moyenne de $h$ pondérée par la densité, $\mathbb{E}[h(z)] = \int h(z) \cdot q(z)\thinspace dz$ : la valeur moyenne de $h(z)$ sur un très grand nombre de tirages. Deux espérances servent tout le chapitre : $\mathbb{E}[(z - \mu)^2] = \sigma^2$ (la définition de la variance) et $\mathbb{E}[z^2] = \mu^2 + \sigma^2$. En dimension $d$, une loi $\mathcal{N}(\boldsymbol{\mu}, \text{diag}(\boldsymbol{\sigma}^2))$ a des coordonnées indépendantes, et sa densité est le produit des $d$ densités.

Pour les deux autres exigences, on raisonne à l'envers : supposons que des entrées semblables aient déjà des codes proches ; alors on peut ajouter un peu de hasard au code d'une entrée avant de le décoder, et l'image produite ressemblera encore à l'entrée. Si l'on **impose** ce hasard pendant l'entraînement, en punissant les sorties qui s'éloignent de l'entrée, le réseau n'a pas d'autre choix que de ranger les codes de cette façon : les voisins d'un code doivent se décoder en images semblables, ce qui remplit les trous et sépare les classes.

### 25.9.2 · La structure d'un VAE ⏩

Le VAE a été proposé au même moment par deux équipes (Kingma et Welling ; Rezende, Mohamed et Wierstra).

**Un encodeur probabiliste.** Pour chaque entrée $\mathbf{x}$, l'encodeur ne rend plus un code mais les paramètres d'une gaussienne : une moyenne $\mu_j$ et une variance $\sigma_j^2$ pour chacun des $d$ latents. Cette loi, notée $q(\mathbf{z} \mid \mathbf{x})$, est le **posterior approché** : là où le VAE pense que le code de $\mathbf{x}$ se trouve. En pratique, la seconde tête rend $\log\sigma_j^2$ plutôt que $\sigma_j$ : n'importe quel réel convient, alors qu'un écart-type doit être positif, et l'on calcule $\sigma_j = \exp\left(\tfrac{1}{2}\log\sigma_j^2\right)$.

**L'astuce de reparamétrisation.** On tire ensuite le code dans cette gaussienne. Mais un tirage « $\mathbf{z} \sim \mathcal{N}(\boldsymbol{\mu}, \boldsymbol{\sigma}^2)$ » ne se dérive pas : le nombre obtenu n'est pas une fonction de $\boldsymbol{\mu}$ et $\boldsymbol{\sigma}$, et la rétropropagation (ch. 18) n'a rien à remonter. L'astuce consiste à sortir le hasard du chemin : on tire $\boldsymbol{\varepsilon} \sim \mathcal{N}(\mathbf{0}, \mathbf{I})$, qui ne dépend d'aucun poids, et l'on calcule $\mathbf{z} = \boldsymbol{\mu} + \boldsymbol{\sigma} \odot \boldsymbol{\varepsilon}$.

![À gauche, un tirage dans le graphe bloque le gradient ; à droite, la reparamétrisation fait de ε une entrée, et le gradient passe par μ et σ](figures/reparametrisation.png)

*À regarder : à droite, ε arrive par le bas comme une entrée de plus ; aucune flèche de gradient ne doit remonter vers lui.*

![Animation : 200 tirages ε restent fixes à gauche ; au milieu, le nuage z = μ + σ ε se déplace quand μ change et s'étire quand σ change, un point orange suivi d'un panneau à l'autre ; à droite, le gradient remonte de la loss vers z, puis vers μ et σ, jamais vers ε](figures/anim_reparametrisation.gif)

*Regarde le point orange : il ne change jamais de place à gauche, et c'est μ et σ qui le déplacent à droite ; le hasard est tiré une fois, tout le reste se dérive. — [version fixe](figures/anim_reparametrisation.png) · [pas à pas](figures/anim_reparametrisation_pas.png) · à ton rythme dans le notebook (cellule 🎞️)*

$$\mathbf{z} = \boldsymbol{\mu} + \boldsymbol{\sigma} \odot \boldsymbol{\varepsilon}, \qquad \boldsymbol{\sigma} = e^{\frac{1}{2}\log \boldsymbol{\sigma}^2}.$$

Le code a la même loi qu'avant, mais il est maintenant une fonction dérivable de $\boldsymbol{\mu}$ et de $\log\boldsymbol{\sigma}^2$, avec $\boldsymbol{\varepsilon}$ comme une entrée de plus : $\partial z_j/\partial \mu_j = 1$, et la dérivée par rapport à $\log\sigma_j^2$ se calcule par la règle de la chaîne (∂ 25.5). Le gradient atteint l'encodeur, jamais le bruit.

**Une loss en deux termes.** La loss du VAE ajoute à l'erreur de reconstruction une **divergence KL** entre le posterior approché et le prior :

$$L_{\text{VAE}} = \underbrace{\mathbb E_{q(\mathbf{z} \mid \mathbf{x})}\left[-\ln p(\mathbf{x} \mid \mathbf{z})\right]}_ {\text{reconstruction}} + \beta\ \underbrace{\mathrm{KL}\left(q(\mathbf{z} \mid \mathbf{x}) \parallel \mathcal{N}(\mathbf{0}, \mathbf{I})\right)}_ {\text{régularisation}}, \qquad \beta = 1.$$

Le premier terme est l'erreur de reconstruction calculée sur le code tiré : une cross-entropy binaire sommée sur les pixels si l'on modélise chaque pixel comme une probabilité, une erreur quadratique si l'on suppose un bruit gaussien. On l'estime avec **un seul** tirage de $\boldsymbol{\varepsilon}$ par exemple et par pas. Le second terme pousse chaque $q(\mathbf{z} \mid \mathbf{x})$ vers le prior : des moyennes près de 0 et des variances près de 1. Les deux termes tirent en sens contraire, et c'est leur équilibre qui range l'espace latent. Le coefficient $\beta$ vaut 1 dans le VAE standard ; le §25.11 montre ce qui change quand on le règle.

> ✋ **Arrête-toi — la pénalité d'un latent** — Un latent a $\mu = 0$ et $\sigma = 1$ : que doit valoir sa pénalité KL face à $\mathcal{N}(0, 1)$ ? Et si l'encodeur fait tendre $\sigma$ vers 0, pour rendre un code précis comme un autoencodeur classique ?
> Écris ta réponse avant de lire la suite.
>
> <details><summary>Réponse</summary>
>
> 0 : la loi du code est exactement le prior. Quand $\sigma \to 0$, la pénalité tend vers $+\infty$ (le terme $-\ln\sigma^2$ explose) : la KL interdit au VAE de redevenir un autoencodeur classique.
>
> </details>

Avec un prior gaussien et un posterior gaussien de covariance diagonale, la KL a une forme fermée, latent par latent :

$$\mathrm{KL}\left(\mathcal{N}(\mu, \sigma^2) \parallel \mathcal{N}(0, 1)\right) = \tfrac{1}{2}\left(\mu^2 + \sigma^2 - 1 - \ln \sigma^2\right),$$

et l'on somme sur les $d$ latents (les dimensions sont indépendantes, ch. 6). Attention aux lettres : ici, $q$ est la loi que l'encodeur apprend et le prior est fixé ; c'est la loi apprise qui est en premier, à l'inverse de la règle du ch. 6 pour un modèle qu'on ajuste aux données, $\mathrm{KL}(\text{données} \parallel \text{modèle})$, et comme dans la pénalité du RLHF (ch. 6). Cette KL est toujours positive ou nulle, et nulle exactement pour $\mu = 0$ et $\sigma = 1$. La dérivation ∂ 25.7 part des deux espérances du rappel ci-dessus ; en NumPy, ta fonction `gaussian_kl` la calcule pour chaque exemple.

> ⚠️ **Piège classique — ce que mesure le terme KL** — On lit parfois que la KL du VAE mesure l'écart entre l'encodeur et le décodeur, et que la réduire les rend « miroirs » l'un de l'autre. C'est faux : la KL compare la loi des codes d'une entrée, $q(\mathbf{z} \mid \mathbf{x})$, au prior $\mathcal{N}(\mathbf{0}, \mathbf{I})$ ; le décodeur n'y apparaît pas. C'est l'erreur de reconstruction qui oblige le décodeur à défaire ce que fait l'encodeur.

<details>
<summary>📚 Pour aller plus loin — l'ELBO, d'où vient cette loss (≈ 1 min)</summary>

Le VAE veut maximiser la probabilité $p(\mathbf{x})$ que son décodeur donne aux images du dataset, une intégrale sur tous les codes possibles qu'on ne sait pas calculer. On montre que $\ln p(\mathbf{x})$ est toujours au moins égal à $\mathbb E_{q}[\ln p(\mathbf{x} \mid \mathbf{z})] - \mathrm{KL}(q(\mathbf{z} \mid \mathbf{x}) \parallel p(\mathbf{z}))$, une **borne inférieure** appelée **ELBO** (*evidence lower bound*). La loss du VAE est l'opposé de l'ELBO : la minimiser, c'est pousser la borne vers le haut. L'article de Kingma et Welling (📄 25.13) en donne la démonstration ; leur introduction de 2019 ([arXiv:1906.02691](https://arxiv.org/abs/1906.02691)) enseigne le VAE avec ses maths, comme cette fiche.

</details>

En PyTorch, l'encodeur se termine par deux têtes, et la loss s'écrit en quelques lignes (le notebook te fait écrire le modèle complet en 📦 25.30) :

```python
h = self.body(x)                                   # shared layers of the encoder
mu, log_var = self.to_mu(h), self.to_log_var(h)    # two heads, (N, d) each
z = mu + torch.exp(0.5 * log_var) * torch.randn_like(mu)          # reparameterization
logits = self.decoder(z)
rec = F.binary_cross_entropy_with_logits(logits, x, reduction="sum") / len(x)
kl = 0.5 * (mu**2 + log_var.exp() - 1 - log_var).sum() / len(x)
loss = rec + beta * kl                              # per example, beta = 1 for a VAE
```

Attention aux échelles : la reconstruction est **sommée** sur les 784 pixels, comme la KL sur les $d$ latents. Une reconstruction moyennée sur les pixels serait 784 fois plus petite, et la KL écraserait tout : c'est un $\beta$ caché.

## 25.10 · Explorer le VAE ⏩

Reprends l'autoencodeur dense profond à 20 latents, ajoute le tirage au bout de l'encodeur et la nouvelle loss. Les reconstructions sont bonnes. Passée huit fois dans le réseau, la même image de 2 donne huit sorties voisines mais différentes, surtout vers la fin du trait. Ajouter aux latents un bruit de 10 % de leur valeur ne change presque rien, et même avec 30 %, les sorties restent des chiffres, parfois d'une autre forme mais jamais une tache : l'espace latent s'est rangé. Les moyennes de codes de deux chiffres ressemblent à des chiffres ; les interpolations restent mieux formées qu'avant, même si certaines étapes ne sont pas des chiffres. Une photo étrangère, elle, ressort cette fois comme un tracé fermé, qui a l'allure d'un chiffre et non d'une tache.

Avec 2 latents seulement, le nuage des codes remplit à peu près le disque où la gaussienne est dense, et une grille de codes de −3 à 3 sur chaque axe se décode en chiffres presque partout (la moitié basse de la figure du §25.9.1). Puis on retire l'encodeur et l'on donne au décodeur des codes tirés de $\mathcal{N}(\mathbf{0}, \mathbf{I})$ : la plupart sont des chiffres reconnaissables, un peu flous ; un VAE plus profond, à 50 latents, donne des chiffres plus nets. Une fois entraîné, on peut jeter l'encodeur et ne garder que le décodeur : c'est un **générateur**.

> 🕰️ **Mise à jour (2026) — le VAE dans les générateurs d'images** — **En 2018 :** le VAE était présenté comme un générateur d'images. · **Aujourd'hui :** ses images restent floues (les GAN et la diffusion font mieux), mais il est devenu un **composant** : la diffusion latente (Stable Diffusion et ses successeurs) encode une image de $512 \times 512 \times 3$ en un latent de $64 \times 64 \times 4$ avec un autoencodeur régularisé par une petite KL, diffuse dans cet espace, puis décode. · **Faut-il quand même l'apprendre ?** Oui : c'est de là que viennent les latents d'un générateur d'images (🧮 25.10). · *Sources :* [Rombach et coll., CVPR 2022](https://arxiv.org/abs/2112.10752) ; [AutoencoderKL](https://huggingface.co/docs/diffusers/api/models/autoencoderkl).

![Trois façons de générer : le VAE décode un code tiré de N(0, I) en une passe, le GAN fait de même avec un générateur jugé par un discriminateur, la diffusion part du bruit pur et applique T fois un débruiteur ; à droite, trois pastilles par critère : le VAE est fort en diversité et en vitesse mais flou, le GAN fort en fidélité et en vitesse mais menacé d'effondrement des modes, la diffusion forte en fidélité et en diversité mais lente](../../annexes/figures/trois_facons_de_generer.png)

*À regarder : chaque famille perd sur un des trois critères ; le VAE perd la fidélité (images floues). La même figure revient au ch. 27, en B5 et dans `annexes/quel_modele_quand.md`.*

## 25.11 · Le compromis β, les anomalies, et les autoencodeurs aujourd'hui ⏩

> ✋ **Arrête-toi — les deux bouts du réglage** — Dans $L = \text{reconstruction} + \beta\ \mathrm{KL}$, que devient le VAE avec $\beta = 0$ ? Et avec un $\beta$ immense ?
> Écris ta réponse avant de lire la suite.
>
> <details><summary>Réponse</summary>
>
> $\beta = 0$ : plus rien ne tire les codes vers le prior, on retrouve un autoencodeur classique (un peu bruité), bon reconstructeur, mauvais générateur. $\beta$ immense : chaque $q(\mathbf{z} \mid \mathbf{x})$ devient le prior, le code n'apprend plus rien de l'entrée, et le décodeur rend la même image moyenne pour tout le monde.
>
> </details>

**Le compromis β et l'effondrement du posterior.** Multiplier la KL par $\beta \ne 1$ déplace l'équilibre. Avec $\beta > 1$ (le **β-VAE** de Higgins et coll., 2017), les codes collent davantage au prior : l'espace latent est plus régulier, les tirages plus souvent valides, et chaque latent tend à porter un facteur de variation séparé (l'épaisseur, l'inclinaison), mais les reconstructions sont plus floues. Avec $\beta < 1$, on se rapproche d'un autoencodeur classique : des reconstructions nettes, un espace latent moins bien rangé. Poussé trop loin vers le prior, le VAE peut ignorer certains latents, voire tous : leur $q(z_j \mid \mathbf{x})$ devient égal au prior, quelle que soit l'entrée, et leur KL tombe à 0. C'est l'**effondrement du posterior** (*posterior collapse*). Il se voit sur les courbes : une KL qui s'écrase vers 0 pendant que la reconstruction stagne, et des sorties qui ne dépendent plus de l'entrée (📈 25.34). On compte les **latents actifs** en regardant la KL de chaque latent, moyennée sur les données ; le remède le plus connu est de faire monter $\beta$ progressivement de 0 à sa valeur finale, le *KL annealing* (Bowman et coll., 2016). La manipulation β du notebook (après 🔬 25.36) montre six VAE dont les latents s'éteignent un à un.

**Détecter des anomalies.** Un autoencodeur entraîné sur des données normales reconstruit mal ce qui ne leur ressemble pas : l'erreur de reconstruction sert de **score d'anomalie**. On fixe un seuil sur un jeu de validation de données normales (par exemple le 99ᵉ centile de leurs erreurs), et l'on évalue le score comme un classifieur, avec la ROC-AUC (ch. 3), sur des exemples des deux sortes. C'est simple et utile (pièces défectueuses, transactions inhabituelles, capteurs), avec trois pièges. Un autoencodeur trop capable reconstruit bien **tout**, anomalies comprises. Une anomalie « simple » (une image presque vide) peut être mieux reconstruite que les données normales. Et un modèle génératif peut donner une **vraisemblance** plus haute à des données d'un autre domaine qu'aux siennes : des modèles entraînés sur CIFAR-10 trouvent les chiffres de SVHN plus probables que les images de CIFAR-10 (Nalisnick et coll., 2019). On valide donc toujours sur de vraies anomalies, ou des anomalies réalistes, avant d'y croire (🔬 25.37).

**Les autoencodeurs aujourd'hui.** L'idée s'est diversifiée : latents discrets (VQ-VAE), masques (MAE), dictionnaires parcimonieux pour lire l'intérieur des LLM (encadré replié ci-dessous).

<details>
<summary>🕰️ Mise à jour (2026) — latents discrets, masques et dictionnaires (≈ 2 min)</summary>

**En 2018 :** des latents continus, pour réduire la dimension, débruiter et générer. · **Aujourd'hui :** le **VQ-VAE** (van den Oord et coll., 2017) et le **VQGAN** (Esser et coll., 2021) arrondissent chaque latent au plus proche d'un dictionnaire appris : une image devient une suite de « mots » (des tokens d'image), que des modèles de type Transformer savent générer. Pour apprendre des représentations d'images, les **masked autoencoders** (He et coll., 2022) masquent la plupart des morceaux d'une image et entraînent le réseau à les reconstruire. Et des **autoencodeurs parcimonieux** (*sparse autoencoders*), dont le code est très large mais presque toujours nul, servent à décomposer les activations internes des grands modèles de langage en caractéristiques interprétables (Bricken et coll., 2023 ; bonus B6). · **Faut-il quand même l'apprendre ?** Oui : tous reprennent le schéma encodeur, goulot ou code contraint, décodeur, et la loss de reconstruction de ce chapitre. · *Sources :* [arXiv:1711.00937](https://arxiv.org/abs/1711.00937) (VQ-VAE) ; [arXiv:2012.09841](https://arxiv.org/abs/2012.09841) (VQGAN) ; [arXiv:2111.06377](https://arxiv.org/abs/2111.06377) (MAE) ; [Towards Monosemanticity](https://transformer-circuits.pub/2023/monosemantic-features).

</details>

> ⚖️ **Usages détournés** — Les premiers *deepfakes* de visages (fin 2017) reposaient sur des autoencodeurs : un encodeur commun à deux visages, et un décodeur par visage ; on encode une vidéo du premier visage et on la décode avec le décodeur du second. La même technique sert au doublage de films et aux effets spéciaux, et à fabriquer des vidéos trompeuses de personnes réelles sans leur accord. La réflexion ⚖️ 25.12 te fait examiner le mécanisme, les usages et ce qu'en disent les lois.

## Les pièges classiques ⚠️ (récapitulatif)

<details>
<summary>Le tableau des quinze pièges (≈ 3 min)</summary>

| Piège | Exemple | Ce qu'il faut faire |
|---|---|---|
| Juger un autoencodeur sur ses images d'entraînement | une reconstruction parfaite d'une seule image, qui cache une mémorisation | mesurer l'erreur de reconstruction sur une validation, et regarder des entrées très différentes |
| Une activation au goulot sans raison | une ReLU ou une sigmoïde sur le code, qui interdit les latents négatifs ou les écrase | un code linéaire (sans activation), sauf choix délibéré |
| Une sigmoïde suivie de `BCELoss` | des `nan` ou des gradients nuls quand une sortie sature | `BCEWithLogitsLoss` sur des logits ; `torch.sigmoid` seulement pour afficher |
| Bruiter la cible d'un débruiteur | `loss_fn(model(noisy), noisy)` : le réseau apprend à recopier le bruit | l'entrée bruitée, la cible propre |
| Un bruit tiré une seule fois | `noisy = clean + noise` calculé avant la boucle, le même à chaque epoch | un bruit neuf à chaque mini-batch |
| Oublier d'écrêter | des pixels bruités hors de $[0, 1]$ face à une sortie sigmoïde | `.clamp(0, 1)` après le bruit |
| Décoder des codes au hasard avec un autoencodeur classique | des tirages uniformes ou gaussiens donnés au décodeur | un VAE, dont le prior dit où tirer ; ou des codes proches de codes réels |
| Prendre $\sigma$ au lieu de $\log\sigma^2$ en sortie de l'encodeur | une tête linéaire qui rend des écarts-types négatifs | une tête qui rend $\log\sigma^2$, et $\sigma = e^{\frac{1}{2}\log\sigma^2}$ |
| Confondre $e^{\log\sigma^2}$ et $e^{\frac{1}{2}\log\sigma^2}$ | `z = mu + torch.exp(log_var) * eps` : on tire avec la variance au lieu de l'écart-type | `torch.exp(0.5 * log_var)` |
| Moyenner la reconstruction sur les pixels, sommer la KL | `F.binary_cross_entropy(..., reduction="mean") + kl.sum(dim=1).mean()` : un β caché de 784 | les deux termes à la même échelle (sommés par exemple, puis moyennés sur le batch) |
| Un tirage aléatoire en évaluation | des reconstructions et des scores qui changent d'un appel à l'autre | utiliser $\boldsymbol{\mu}$ comme code pour reconstruire ou noter ; tirer seulement pour générer |
| Conclure trop vite à l'effondrement ou à son absence | une KL totale correcte, mais la plupart des latents inutilisés | regarder la KL par latent (latents actifs) |
| Un score d'anomalie validé sur une seule sorte d'anomalie | un seuil réglé sur MNIST contre Fashion-MNIST, appliqué à des défauts réels | valider sur des anomalies réalistes, avec la ROC-AUC |
| Interpoler en ligne droite dans un espace gaussien de grande dimension | des étapes intermédiaires de norme trop petite, floues | `slerp`, ou au moins comparer les deux |
| Une sortie de taille 27 au lieu de 28 | `ConvTranspose2d(…, kernel_size=3, stride=2, padding=1)` sans `output_padding` | appliquer la formule de taille, ou vérifier la forme sur `torch.zeros(1, C, H, W)` |

</details>

## Liens avec les autres chapitres 🔗

- **Ch. 2 et 6** : la loi normale et la règle des 68 % ; la divergence KL (ici entre deux gaussiennes), les nats, la compression sans perte.
- **Ch. 3** : la ROC-AUC, pour évaluer un score d'anomalie.
- **Ch. 9 et 18** : l'erreur quadratique et la cross-entropy binaire, la règle de la chaîne qui fait passer le gradient par $\boldsymbol{\mu}$ et $\boldsymbol{\sigma}$.
- **Ch. 12** : l'ACP, que l'autoencodeur linéaire retrouve ; t-SNE et UMAP pour visualiser un espace latent de grande dimension.
- **Ch. 16, 19 et 20** : couches denses, Adam, la boucle d'entraînement PyTorch ; `mylearn.nn` et `mylearn.optim` servent au VAE entièrement en NumPy (🔨 25.38).
- **Ch. 21, 23 et 24** : convolution, pooling, stride, convolution transposée ; sauvegarder un sous-modèle (`state_dict` du décodeur).
- **Ch. 27** : les GAN, l'autre grande famille de générateurs, et l'interpolation dans leur espace latent (ta fonction `interpolate_latents` resservira).
- **B5 et B6** : la diffusion, qui reprend le débruiteur, et la diffusion latente, qui travaille dans l'espace d'un autoencodeur ; les autoencodeurs parcimonieux pour l'interprétabilité.

## Guide de lecture et de travail

**Lecture.** Toute la fiche est lue par tous les parcours ; les sections marquées ⏩ sont celles qu'exercent les exercices du **parcours rapide** (il laisse de côté §25.2 à §25.2.2, §25.5 à §25.5.2 et §25.6). Réponds à chaque ✋ avant de déplier sa réponse, et recopie les extraits de code dans une cellule pour les essayer.

**Travail.** ✏️ 25.1 avant 25.15, ✏️ 25.3 et 25.4 avant la partie B, ∂ 25.5 et 25.7 avant les 🔨 25.28 et 25.29. À la fin, tu auras un générateur de chiffres exportable seul, et un VAE que tu auras entièrement écrit en NumPy. Les questions « dans tes notes » vont dans ta copie `06_mes_reponses.md`.

## Pour aller plus loin

<details>
<summary>📚 Pour aller plus loin — lectures (≈ 1 min)</summary>

- D. P. Kingma et M. Welling, « An Introduction to Variational Autoencoders », *Foundations and Trends in Machine Learning*, 2019, [arXiv:1906.02691](https://arxiv.org/abs/1906.02691) : le VAE par ses auteurs, avec toutes les maths.
- C. Doersch, « Tutorial on Variational Autoencoders », 2016, [arXiv:1606.05908](https://arxiv.org/abs/1606.05908) : une introduction pas à pas.
- G. E. Hinton et R. R. Salakhutdinov, « Reducing the Dimensionality of Data with Neural Networks », *Science* 313, 2006, [doi:10.1126/science.1127647](https://doi.org/10.1126/science.1127647) : des autoencodeurs profonds qui battent l'ACP.
- I. Higgins et coll., « β-VAE: Learning Basic Visual Concepts with a Constrained Variational Framework », ICLR 2017, [openreview.net/forum?id=Sy2fzU9gl](https://openreview.net/forum?id=Sy2fzU9gl).
- Le chapitre 14 (« Autoencoders ») de I. Goodfellow, Y. Bengio et A. Courville, *Deep Learning*, MIT Press, 2016, [deeplearningbook.org/contents/autoencoders.html](https://www.deeplearningbook.org/contents/autoencoders.html).
- Z. Xiao, K. Kreis et A. Vahdat, « Tackling the Generative Learning Trilemma with Denoising Diffusion GANs », ICLR 2022, [arXiv:2112.07804](https://arxiv.org/abs/2112.07804) : la figure « trois façons de générer » (fidélité, diversité, vitesse) vient de leur idée de trilemme.

</details>

<details>
<summary>📖 Si tu lis Glassner — chapitre 25 (vol. 2, p. 1380-1457)</summary>

**Correspondance.** Les sections 25.1 à 25.10 de la fiche portent les numéros du livre ; le §25.11 (β, anomalies, autoencodeurs aujourd'hui) n'y figure pas. Le livre n'a ni formule ni code : la fiche ajoute la reparamétrisation dérivée, la KL gaussienne, l'ELBO, le lien exact avec l'ACP, slerp et le PSNR, et traduit chaque réseau en PyTorch. Les §25.2 à §25.2.2 (JPEG, MP3) sont résumés en quelques lignes.

**Ce que le livre fait autrement.** Il raconte la compression avec un message de vœux envoyé par miroirs dont on retire les voyelles (p. 1384-1385), transforme la photo d'un tigre en son pour la comprimer en MP3 (des stries horizontales, contre les blocs de JPEG, p. 1386-1388), mélange « cherry » et « orange » lettre à lettre (p. 1391-1392) ; ses expériences utilisent Keras 2, 50 epochs, un goulot ReLU (latents positifs) ; le VAE profond à 50 latents vient d'un exemple de la bibliothèque Caffe (p. 1450-1454).

**Le livre, corrigé.** Les encadrés de la fiche d'origine, résumés ; le texte complet est dans `annexes/errata_livre.md#ch25`.

> ⚠️ **Le livre, corrigé — « semi-supervisé »** — p. 1395 : l'autoencodeur relève de l'apprentissage **auto-supervisé** ; « semi-supervisé » désigne un mélange de données étiquetées et non étiquetées (§25.3).

> ⚠️ **Le livre, corrigé — un autoencodeur profond n'est pas une ACP** — p. 1419 : l'équivalence ne vaut que pour l'autoencodeur linéaire, pas pour celui de la fig. 25.21 (piège du §25.6).

> ⚠️ **Le livre, corrigé — les canaux après le second pooling** — p. 1420 : pas « 7 par 7 par 7 » ; un pooling garde le nombre de canaux de la convolution qui précède (✏️ 25.3).

> ⚠️ **Le livre, corrigé — numéros et durées** — p. 1427-1430 : la section est numérotée « 26.8 » et le §25.10 « 29.10 » ; les renvois aux figures 25.44 à 25.47 sont décalés ; le débruiteur le plus rapide est la version à convolutions de stride 2 (fig. 25.49), et le tenseur « à la fin du décodage » est celui de la fin de l'encodage.

> ⚠️ **Le livre, corrigé — ce que mesure le terme KL** — p. 1442-1443 : la KL ne compare pas l'encodeur au décodeur, mais $q(\mathbf{z} \mid \mathbf{x})$ au prior (piège du §25.9.2).

> ⚠️ **Le livre, corrigé — quelques renvois** — figures 25.49 → 25.51, 25.54 → 25.56, 25.57 → 25.59 ; la légende de la fig. 25.69 parle de 20 nombres pour un VAE à 2 latents ; MLP veut dire *multilayer perceptron* ; l'article de Rezende, Mohamed et Wierstra a paru à ICML 2014.

**Coquilles et renvois.** Voir `annexes/errata_livre.md#ch25`.

</details>
