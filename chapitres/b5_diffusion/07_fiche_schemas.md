# B5 · Modèles de diffusion : un DDPM minimal — fiche de schémas

[🏠 Accueil](../../README.md) · [📘 Fiche](01_fiche.md) · **🖼️ Schémas** · [📝 Exercices](02_exercices.md) · [💡 Indices](04_indices.md) · [✅ Solutions](05_solutions.md)

> **Le chapitre en images.** 12 images, section par section : les 8 figures et animations de la [fiche](01_fiche.md), et 4 schémas en plus.
>
> À parcourir **après** la fiche, pour fixer les idées, puis pour réviser : devant chaque image, dis ce qu'elle montre avant de lire sa légende. Les figures repliées de la fiche (celles qui répondent à un exercice) restent dans la fiche.
>
> Un schéma ne donne jamais la réponse d'un exercice, d'un ✋ ni l'issue d'un 🔮 : ses nombres, quand il en a, sont ceux de la fiche, ou un exemple que la légende annonce comme choisi.

**Sections** : [205.1](#2051--lidée--détruire-par-du-bruit-apprendre-à-reconstruire-) · [205.2](#2052--le-processus-direct--planning-de-bruit-ᾱ_t-et-forme-fermée-qx_t--x_0-) · [205.3](#2053--le-processus-inverse-et-la-loss-simplifiée--prédire-le-bruit-lien-avec-lelbo-) · [205.4](#2054--le-débruiteur--u-net-minuscule-et-encodage-du-pas-de-temps-) · [205.5](#2055--échantillonnage-ddpm--moyenne-du-posterior-variance-t-pas-) · [205.6](#2056--accélérer--ddim-déterministe-moins-de-pas-distillation-) · [205.7](#2057--conditionner--label-de-classe-et-guidance-sans-classifieur-) · [205.8](#2058--évaluer--distance-de-fréchet-diversité-mémorisation-) · [205.9](#2059--paysage-actuel--diffusion-latente-transformers-de-diffusion-flow-matching-texte-vers-image-)

## 205.1 · L'idée : détruire par du bruit, apprendre à reconstruire ⏩

→ Dans la fiche : [205.1](01_fiche.md#2051--lidée--détruire-par-du-bruit-apprendre-à-reconstruire-)

![En haut, un chiffre et une spirale se noient dans le bruit pendant que ᾱ descend de 1 à 0 ; en bas, un U-Net remonte depuis quatre bruits purs, x_t à gauche, son estimation x̂₀ à droite, nette bien avant x_t](figures/anim_bruiter_debruiter.gif)

*Regarde la rangée du bas : l'estimation x̂₀, à droite, devient un chiffre net alors que x_t, à gauche, est encore plein de grain ; c'est cette estimation que chaque pas utilise (§205.5). — [version fixe](figures/anim_bruiter_debruiter.png) · [pas à pas](figures/anim_bruiter_debruiter_pas.png) · à ton rythme dans le notebook (cellule 🎞️)*

![Trois lignes : le débruiteur du ch. 25 en une passe ; la diffusion, le même débruiteur appliqué T fois depuis le bruit pur ; la diffusion latente, sur un petit latent décodé par un VAE](../ch25_autoencodeurs/figures/vignette_debruiteur_diffusion.png)

*À regarder : de la ligne 1 à la ligne 2, le débruiteur ne change pas, on l'applique à tous les niveaux de bruit ; la ligne 3 est la diffusion latente du §205.9.*

![Trois façons de générer : VAE et GAN en une passe, la diffusion en T passes d'un débruiteur ; le VAE perd la fidélité, le GAN la diversité, la diffusion la vitesse](../../annexes/figures/trois_facons_de_generer.png)

*À regarder : la diffusion gagne en fidélité et en diversité, et perd la vitesse, que le §205.6 regagne ; l'arbre de décision est dans `annexes/quel_modele_quand.md` (section 4).*

## 205.2 · Le processus direct : planning de bruit, ᾱ_t et forme fermée q(x_t | x_0) ⏩

→ Dans la fiche : [205.2](01_fiche.md#2052--le-processus-direct--planning-de-bruit-ᾱ_t-et-forme-fermée-qx_t--x_0-)

![ᾱ_t et ln SNR en fonction de t/T : le linéaire à T = 1000 tombe vite à 0, le cosinus descend presque en ligne droite, le linéaire à T = 200 finit vers 0,13](figures/plannings.png)

*À regarder : la seconde moitié de la courbe linéaire (T = 1 000) est presque collée à 0, des pas où il ne reste rien à voir ; la courbe cosinus y garde encore de l'image.*

## 205.3 · Le processus inverse et la loss simplifiée : prédire le bruit, lien avec l'ELBO ⏩

→ Dans la fiche : [205.3](01_fiche.md#2053--le-processus-inverse-et-la-loss-simplifiée--prédire-le-bruit-lien-avec-lelbo-)

![Une chaîne : une image propre x0 du dataset ; un pas t tiré au hasard et un bruit epsilon gaussien ; l'image bruitée x_t, mélange de x0 et du bruit selon le planning ; le réseau reçoit x_t et t et prédit le bruit ; la loss est l'erreur quadratique entre le vrai bruit et le bruit prédit. Une note : pour générer, on garde une moyenne exponentielle des poids.](schemas/entrainer.png)

*À regarder : c'est l'algorithme d'entraînement de Ho et coll., sans valeurs.*

## 205.4 · Le débruiteur : U-Net minuscule et encodage du pas de temps ⏩

→ Dans la fiche : [205.4](01_fiche.md#2054--le-débruiteur--u-net-minuscule-et-encodage-du-pas-de-temps-)

![Un petit U-Net : 28 × 28 → 14 × 14 → 7 × 7 puis retour, deux arcs de connexions de saut par concaténation, et l'encodage du pas t envoyé à chaque bloc résiduel](figures/unet.png)

*À regarder : les deux arcs bleus, qui sautent le bas du U ; et les pointillés : le pas t entre dans chaque bloc, pas seulement à l'entrée.*

## 205.5 · Échantillonnage DDPM : moyenne du posterior, variance, T pas ⏩

→ Dans la fiche : [205.5](01_fiche.md#2055--échantillonnage-ddpm--moyenne-du-posterior-variance-t-pas-)

![Sur un axe : x_t = 0,3253, x̂₀ = 0,5521, la moyenne μ = 0,4165 au repère des 40 % entre les deux, la gaussienne d'écart-type 0,2228 autour de μ et le tirage 0,6838](figures/pas_ddpm.png)

*À regarder : le pas DDPM en trois gestes : estimer x₀ (orange), avancer de 40 % vers lui depuis x_t (le point noir), puis tirer dans la petite gaussienne ; le vrai x₀, en gris, n'est connu de personne.*

![Trajectoires en 2D vers trois gaussiennes, pas après pas : DDPM agité, deux essais par départ qui finissent ailleurs ; DDIM lisse et court, un point par départ](figures/anim_trajectoires.gif)

*Compare les deux panneaux à chaque image : à gauche, les points zigzaguent et les deux essais d'un même départ se séparent ; à droite, chaque point glisse en ligne presque droite vers sa gaussienne (§205.6). — [version fixe](figures/anim_trajectoires.png) · [pas à pas](figures/anim_trajectoires_pas.png) · à ton rythme dans le notebook (cellule 🎞️)*

## 205.6 · Accélérer : DDIM déterministe, moins de pas, distillation ⏩

→ Dans la fiche : [205.6](01_fiche.md#2056--accélérer--ddim-déterministe-moins-de-pas-distillation-)

![Deux frises du bruit vers l'image. En haut, DDPM fait un pas par indice de la chaîne, avec un tirage à chaque pas. En bas, DDIM estime l'image propre puis saute vers un indice bien plus bas, en quelques grands sauts, sans tirage : à partir du même bruit, on obtient toujours la même image.](schemas/ddim_sauts.png)

*À regarder : schéma de principe, sans nombre de pas ni temps : ils se calculent dans le ✋ et 🧮 B5.8.*

## 205.7 · Conditionner : label de classe et guidance sans classifieur ⏩

→ Dans la fiche : [205.7](01_fiche.md#2057--conditionner--label-de-classe-et-guidance-sans-classifieur-)

![Points en 2D sur trois gaussiennes : sans condition, partout ; la classe 2 à w = 0, écart-type 0,33 ; à w = 0,5, nuage plus serré (0,27) et éloigné des autres classes](figures/guidance.png)

*À regarder : du panneau du milieu à celui de droite, le nuage de la classe se resserre et s'éloigne des deux autres : plus fidèle à sa classe, moins varié.*

## 205.8 · Évaluer : distance de Fréchet, diversité, mémorisation ⏩

→ Dans la fiche : [205.8](01_fiche.md#2058--évaluer--distance-de-fréchet-diversité-mémorisation-)

![Trois cartes. La distance de Fréchet : les features d'images réelles et générées, comparées par leurs moyennes et leurs covariances. Fidélité et diversité : la precision et le recall génératifs les séparent. La mémorisation : comparer chaque échantillon à son plus proche voisin dans le dataset d'entraînement, et à la distance de ce voisin aux siens.](schemas/evaluer_gen.png)

*À regarder : ce sont les trois mesures de la §205.8 ; le seuil de copie se calcule dans le ✋ de la section.*

## 205.9 · Paysage actuel : diffusion latente, transformers de diffusion, flow matching, texte vers image ⏩

→ Dans la fiche : [205.9](01_fiche.md#2059--paysage-actuel--diffusion-latente-transformers-de-diffusion-flow-matching-texte-vers-image-)

![Une chaîne : un texte passe dans un encodeur de texte ; un transformer de diffusion, entraîné par flow matching, débruite un latent sous la guidance sans classifieur ; le décodeur de l'autoencodeur rend l'image. Dessous, deux façons de signaler une image générée : des métadonnées de provenance C2PA, qu'une capture d'écran efface, et un filigrane invisible dans les pixels, plus robuste.](schemas/texte_image.png)

*À regarder : les pièces de la §205.9 ; le DDPM du chapitre contient chaque idée, en petit.*

---

**Et maintenant ?** Les [📝 exercices](02_exercices.md), puis ta copie du notebook. ↩ Retour à la [📘 fiche](01_fiche.md).
