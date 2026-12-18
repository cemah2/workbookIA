# 29 · Datasets et préparation du projet final — fiche de schémas

[🏠 Accueil](../../README.md) · [📘 Fiche](01_fiche.md) · **🖼️ Schémas** · [📝 Exercices](02_exercices.md) · [💡 Indices](04_indices.md) · [✅ Solutions](05_solutions.md)

> **Le chapitre en images.** 8 images, section par section : les 1 figures et animations de la [fiche](01_fiche.md), et 7 schémas en plus.
>
> À parcourir **après** la fiche, pour fixer les idées, puis pour réviser : devant chaque image, dis ce qu'elle montre avant de lire sa légende. Les figures repliées de la fiche (celles qui répondent à un exercice) restent dans la fiche.
>
> Un schéma ne donne jamais la réponse d'un exercice, d'un ✋ ni l'issue d'un 🔮 : ses nombres, quand il en a, sont ceux de la fiche, ou un exemple que la légende annonce comme choisi.

**Sections** : [29.1](#291--les-datasets-publics-) · [29.2](#292--mnist-et-fashion-mnist-) · [29.3](#293--les-datasets-des-bibliothèques-) · [29.4](#294--les-collections-de-datasets-) · [29.5](#295--des-datasets-plus-récents-) · [29.6](#296--auditer-un-dataset-) · [29.7](#297--le-décalage-de-distribution-) · [29.8](#298--documenter-et-télécharger-)

## 29.1 · Les datasets publics ⏩

→ Dans la fiche : [29.1](01_fiche.md#291--les-datasets-publics-)

![Une chaîne de trois choix dans l'ordre : un modèle déjà entraîné, ajusté sur nos données ; un entraînement complet sur un dataset choisi ; la collecte, en dernier recours. Dessous, trois réflexes : lire les règles du dataset, licence et données personnelles ; l'inspecter à la main ; se souvenir qu'une liste de liens vieillit vite.](schemas/partir_existant.png)

*À regarder : c'est l'ordre de la §29.1 ; les licences CC BY, CC BY-NC et « recherche seulement » y sont décrites.*

## 29.2 · MNIST et Fashion-MNIST ⏩

→ Dans la fiche : [29.2](01_fiche.md#292--mnist-et-fashion-mnist-)

![Trois cartes. MNIST : des chiffres centrés, nets, sans fond. Fashion-MNIST : le même format, des vêtements. Le monde réel : des fonds, des angles, des écritures et des appareils variés. Une note : un bon score sur MNIST ne dit presque rien de ce que le modèle fera ailleurs.](schemas/propres.png)

*À regarder : schéma de principe ; les écarts mesurés sont à prédire dans les 🔮 29.8 et 29.9.*

## 29.3 · Les datasets des bibliothèques ⏩

→ Dans la fiche : [29.3](01_fiche.md#293--les-datasets-des-bibliothèques-)

![Quatre cartes : scikit-learn avec ses trois familles, les datasets livrés load, téléchargés fetch et générés make ; keras.datasets ; torchvision.datasets ; Hugging Face datasets avec load_dataset. Dessous, un piège : une taille annoncée se vérifie en la mesurant.](schemas/bibliotheques.png)

*À regarder : les noms viennent de la §29.3.*

## 29.4 · Les collections de datasets ⏩

→ Dans la fiche : [29.4](01_fiche.md#294--les-collections-de-datasets-)

![En haut, quatre sources actuelles : le Hugging Face Hub, avec une dataset card, une licence et des versions ; Kaggle, avec un compte et une clé d'API ; OpenML et fetch_openml ; le dépôt UCI refait. En bas, barrées, des sources fermées : deeplearning.net, DataMarket et Papers with Code, fermé en 2025.](schemas/collections.png)

*À regarder : d'après l'encadré « les collections » de la §29.4.*

## 29.5 · Des datasets plus récents ⏩

→ Dans la fiche : [29.5](01_fiche.md#295--des-datasets-plus-récents-)

![Une frise : MS-Celeb-1M retiré en 2019, des photos sans consentement ; 80 Million Tiny Images retiré en 2020, pour des labels racistes et injurieux ; LAION-5B retiré fin 2023, puis republié nettoyé en 2024 sous le nom Re-LAION-5B. À part, CelebA, réservé à la recherche non commerciale. Une note : une copie sur un miroir reste un problème.](schemas/retires.png)

*À regarder : d'après l'encadré « des datasets retirés ou restreints » de la §29.5.*

## 29.6 · Auditer un dataset ⏩

→ Dans la fiche : [29.6](01_fiche.md#296--auditer-un-dataset-)

![Deux panneaux, la même série de 60 jours de ventes. En haut, les jours sont découpés au hasard : chaque jour de test est prédit à partir de ses voisins immédiats, dont souvent le lendemain, et l'erreur moyenne vaut 0,8. En bas, le découpage suit le temps : entraînement, puis validation, puis test ; le modèle ne s'appuie que sur le passé, et l'erreur moyenne vaut 3,0](figures/anim_fuite_temps.gif)

*Regarde, en haut, chaque croix (une prédiction) collée à ses voisins des deux côtés : la prédiction s'appuie sur le lendemain, et l'erreur de test paraît quatre fois plus petite qu'elle ne le sera. — [version fixe](figures/anim_fuite_temps.png) · [pas à pas](figures/anim_fuite_temps_pas.png) · à ton rythme dans le notebook (cellule 🎞️)*

## 29.7 · Le décalage de distribution ⏩

→ Dans la fiche : [29.7](01_fiche.md#297--le-décalage-de-distribution-)

![Trois cartes. Le décalage des entrées, covariate shift : par exemple une autre caméra. Le décalage des classes, label shift : des classes plus ou moins fréquentes. Le décalage de la relation entre les deux, concept shift : le même mot change de sens. Dessous : seul un jeu de test qui vient d'ailleurs les révèle.](schemas/decalages.png)

*À regarder : ce sont les trois familles de la §29.7, avec des exemples choisis pour l'image.*

## 29.8 · Documenter et télécharger ⏩

→ Dans la fiche : [29.8](01_fiche.md#298--documenter-et-télécharger-)

![En haut, six cartes : d'où viennent les données, quoi, sous quelles conditions, pour quoi, avec quelles limites, comment l'obtenir à l'identique. En bas, une chaîne : télécharger le fichier, calculer son empreinte SHA-256, la comparer à l'empreinte attendue ; si elles diffèrent, refuser le fichier.](schemas/data_card.png)

*À regarder : ce sont les questions de la §29.8 ; ce que change un octet est le ✋ de la section.*

---

**Et maintenant ?** Les [📝 exercices](02_exercices.md), puis ta copie du notebook. ↩ Retour à la [📘 fiche](01_fiche.md).
