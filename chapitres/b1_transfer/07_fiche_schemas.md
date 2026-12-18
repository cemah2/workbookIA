# B1 · Transfer learning et modèles pré-entraînés — fiche de schémas

[🏠 Accueil](../../README.md) · [📘 Fiche](01_fiche.md) · **🖼️ Schémas** · [📝 Exercices](02_exercices.md) · [💡 Indices](04_indices.md) · [✅ Solutions](05_solutions.md)

> **Le chapitre en images.** 10 images, section par section : les 5 figures et animations de la [fiche](01_fiche.md), et 5 schémas en plus.
>
> À parcourir **après** la fiche, pour fixer les idées, puis pour réviser : devant chaque image, dis ce qu'elle montre avant de lire sa légende. Les figures repliées de la fiche (celles qui répondent à un exercice) restent dans la fiche.
>
> Un schéma ne donne jamais la réponse d'un exercice, d'un ✋ ni l'issue d'un 🔮 : ses nombres, quand il en a, sont ceux de la fiche, ou un exemple que la légende annonce comme choisi.

**Sections** : [201.1](#2011--pourquoi-réutiliser--coût-des-données-et-du-calcul-hiérarchie-des-features-) · [201.2](#2012--trouver-et-charger-un-modèle-pré-entraîné--torchvision-hugging-face-hub-fiches-modèles-licences-) · [201.3](#2013--extraction-de-features--embeddings-figés-linear-probe-k-plus-proches-voisins-) · [201.4](#2014--fine-tuning--partiel-complet-dégel-progressif-learning-rates-discriminatifs-batchnorm-) · [201.5](#2015--adapter-lentrée-et-la-sortie--résolution-canaux-normalisation-nouvelle-tête-) · [201.6](#2016--peu-de-données--courbes-dapprentissage-augmentation-few-shot-) · [201.7](#2017--quand-le-transfert-échoue--distance-de-domaine-transfert-négatif-oubli-catastrophique-) · [201.8](#2018--modèles-de-fondation--auto-supervisé-dinov2-texte-image-clip-zéro-shot-) · [201.9](#2019--coût-dusage--taille-latence-cpu-choix-dun-backbone-pour-la-production-)

## 201.1 · Pourquoi réutiliser : coût des données et du calcul, hiérarchie des features ⏩

→ Dans la fiche : [201.1](01_fiche.md#2011--pourquoi-réutiliser--coût-des-données-et-du-calcul-hiérarchie-des-features-)

![En haut, un classifieur pré-entraîné coupé en deux : le backbone, toutes les couches jusqu'à l'avant-dernière, qui transforme une image en embedding, et la tête, qui rend les classes. Dessous, trois lignes : extraction de features, tout le backbone gelé ; fine-tuning partiel, les derniers blocs dégelés ; fine-tuning complet, tout s'entraîne en partant des poids pré-entraînés.](schemas/ce_qui_bouge.png)

*À regarder : gris : gelé ; orange : entraîné. Le choix dépend du nombre d'images étiquetées et de leur ressemblance avec le pré-entraînement.*

## 201.2 · Trouver et charger un modèle pré-entraîné : torchvision, Hugging Face Hub, fiches modèles, licences ⏩

→ Dans la fiche : [201.2](01_fiche.md#2012--trouver-et-charger-un-modèle-pré-entraîné--torchvision-hugging-face-hub-fiches-modèles-licences-)

![En haut, trois sources : torchvision.models, des classifieurs d'images entraînés sur ImageNet-1k ; le Hugging Face Hub, les modèles de fondation avec leur fiche et leur licence ; timm, des centaines d'architectures de vision. Dessous, les six réponses qu'on cherche dans une fiche modèle : licence, données d'entraînement, usage prévu, prétraitement, performances, limites.](schemas/sources.png)

*À regarder : les trois sources et les six questions de la §201.2 ; public ne veut pas dire libre.*

## 201.3 · Extraction de features : embeddings figés, linear probe, k plus proches voisins ⏩

→ Dans la fiche : [201.3](01_fiche.md#2013--extraction-de-features--embeddings-figés-linear-probe-k-plus-proches-voisins-)

![Une chaîne : les images passent une seule fois dans le backbone gelé, en mode eval, et l'on garde leurs embeddings dans un cache. Deux classifieurs simples se branchent dessus : un linear probe, une régression logistique sur les embeddings, et les k plus proches voisins au sens du cosinus. Une note : la tête est remplacée par nn.Identity pour récupérer l'embedding.](schemas/extraction.png)

*À regarder : schéma de principe, sans dimensions ni comptes de paramètres.*

## 201.4 · Fine-tuning : partiel, complet, dégel progressif, learning rates discriminatifs, batchnorm ⏩

→ Dans la fiche : [201.4](01_fiche.md#2014--fine-tuning--partiel-complet-dégel-progressif-learning-rates-discriminatifs-batchnorm-)

![À gauche : trois groupes à learning rates discriminatifs (tête, bloc 4, bloc 3, rapport 0,5 de l'un à l'autre), un warmup de 6 pas puis une décroissance en cosinus jusqu'à 0 au pas 60 ; à droite : un dégel progressif, ici un groupe de plus toutes les deux epochs (la tête seule, puis le bloc 4, puis le bloc 3)](figures/planning_lr.png)

*À regarder : à gauche, les trois groupes gardent le même rapport pendant tout le planning ; à droite, un groupe de plus s'entraîne toutes les deux epochs.*

## 201.5 · Adapter l'entrée et la sortie : résolution, canaux, normalisation, nouvelle tête ⏩

→ Dans la fiche : [201.5](01_fiche.md#2015--adapter-lentrée-et-la-sortie--résolution-canaux-normalisation-nouvelle-tête-)

![Quatre cartes. La résolution : ce que le réseau a appris dépend de l'échelle des objets. Les canaux : trois attendus, on répète un canal gris. La normalisation : la moyenne et l'écart-type du pré-entraînement, pas ceux de ton dataset. La nouvelle tête : K sorties pour le même nombre d'entrées. Dessous, une règle : créer l'optimiseur après avoir remplacé la tête.](schemas/adapter.png)

*À regarder : ce sont les quatre réglages de la §201.5, sans formes de tenseurs.*

## 201.6 · Peu de données : courbes d'apprentissage, augmentation, few-shot ⏩

→ Dans la fiche : [201.6](01_fiche.md#2016--peu-de-données--courbes-dapprentissage-augmentation-few-shot-)

![Un plan d'embeddings. Deux classes, chacune avec quelques exemples étiquetés, le support : des ronds bleus et des carrés orange. Pour chaque classe, une croix marque son prototype, la moyenne de ses exemples. Une nouvelle image, une étoile, va dans la classe du prototype le plus proche.](schemas/prototypes.png)

*À regarder : positions choisies pour l'image ; ajouter une classe, c'est calculer un prototype de plus.*

## 201.7 · Quand le transfert échoue : distance de domaine, transfert négatif, oubli catastrophique ⏩

→ Dans la fiche : [201.7](01_fiche.md#2017--quand-le-transfert-échoue--distance-de-domaine-transfert-négatif-oubli-catastrophique-)

![Matrice deux sur deux : peu de données et domaine proche, extraction de features ; beaucoup de données et domaine proche, fine-tuning complet avec un petit learning rate ; peu de données et domaine lointain, le cas difficile, où l'on sonde les blocs intermédiaires et l'on cherche un modèle plus proche ; beaucoup de données et domaine lointain, fine-tuning complet comparé à un entraînement from scratch](figures/matrice_decision.png)

*À regarder : les deux axes (combien de données, à quelle distance d'ImageNet) ; la case en bas à droite est la seule où l'on compare au from scratch.*

![Fine-tuning d'un ResNet-18 ImageNet sur CIFAR-10, pas après pas : pour le portrait de Grace Hopper, la classe ImageNet « uniforme militaire » (43 %) glisse hors du top-5 lu par la tête d'origine, pendant que l'accuracy sur CIFAR-10 monte de 11 % à 64 %](figures/anim_oubli.gif)

*Regarde la barre orange quitter le top-5 pendant que la courbe bleue monte : le réseau apprend CIFAR-10 en oubliant ce qu'il savait d'ImageNet (fine-tuning complet, un seul learning rate de* $2 \times 10^{-5}$*, 1 000 images). — [version fixe](figures/anim_oubli.png) : la dernière image, où « uniforme militaire » est sorti du top-5 (19ᵉ) · [pas à pas](figures/anim_oubli_pas.png) · à ton rythme dans le notebook (cellule 🎞️)*

## 201.8 · Modèles de fondation : auto-supervisé (DINOv2), texte-image (CLIP), zéro-shot ⏩

→ Dans la fiche : [201.8](01_fiche.md#2018--modèles-de-fondation--auto-supervisé-dinov2-texte-image-clip-zéro-shot-)

![Zéro-shot de CLIP : l'image et trois phrases « a photo of a … » donnent des cosinus 0,31, 0,27 et 0,22 ; multipliés par s = 100 puis passés dans une softmax, ils donnent 0,982, 0,018 et 0,0001](figures/clip_zero_shot.png)

*À regarder : les trois cosinus sont presque égaux ; c'est la multiplication par* $s = 100$ *qui les sépare avant la softmax.*

## 201.9 · Coût d'usage : taille, latence CPU, choix d'un backbone pour la production ⏩

→ Dans la fiche : [201.9](01_fiche.md#2019--coût-dusage--taille-latence-cpu-choix-dun-backbone-pour-la-production-)

![Accuracy top-1 sur ImageNet en fonction des GFLOPS par image (échelle logarithmique) pour treize backbones de torchvision, l'aire de chaque point étant proportionnelle au nombre de paramètres ; VGG16, le plus gros et l'un des plus coûteux, est aussi le moins précis](figures/backbones.png)

*À regarder : à droite, des points qui coûtent dix fois plus sans être plus haut ; la taille d'un point (les paramètres) ne dit pas sa hauteur.*

---

**Et maintenant ?** Les [📝 exercices](02_exercices.md), puis ta copie du notebook. ↩ Retour à la [📘 fiche](01_fiche.md).
