# Quel modèle quand ?

*Des arbres de décision courts, pour choisir une méthode **avant** de calculer. Chacun naît dans le chapitre qui en enseigne les branches, et se retrouve ici, avec sa figure, pour les synthèses des checkpoints, les projets et les entretiens (`docs/AMELIORATIONS.md` §2.11).*

**Mode d'emploi.** Pars de la première question, suis les réponses, lis la feuille : elle nomme une méthode et le chapitre où tu l'as écrite. Un arbre ne remplace pas une mesure : il dit quoi essayer en premier, la validation (ch. 8) tranche ensuite.

| Arbre | Né au | Pour choisir |
|---|---|---|
| [Quel regroupement ?](#regroupement) | ch. 7 | un algorithme de clustering, ou pas de clustering du tout |
| [Quel modèle supervisé ?](#supervise) | ch. 15 (partie III) | le premier classifieur à essayer, avant de comparer en validation croisée |
| [Quelle activation ?](#activation) | ch. 17 (partie IV) | l'activation de la sortie d'après la tâche, celle des couches cachées d'après le réseau |
| [Trois façons de générer](#generer) | ch. 25 (partie VI), repris au ch. 27 et en B5 | la famille de générateur d'après ce qui compte le plus : la fidélité, la diversité ou la vitesse |

<a id="regroupement"></a>

## 1. Quel regroupement ? (ch. 7)

![Arbre de décision : as-tu des labels ? oui, c'est de la classification ; non, beaucoup de features ? oui, réduis d'abord ; non, groupes ronds et k connu ? oui, k-means ; non, la densité est-elle la même partout ? oui, DBSCAN ; non, HDBSCAN](../chapitres/ch07_classification/figures/arbre_regroupement.png)

*À regarder : les deux premières questions écartent les cas où le clustering n'est pas le bon outil (des labels existent) ou ne peut pas voir (trop de features) ; les deux suivantes choisissent entre k-means et la densité.*

1. **As-tu des labels ?** Oui : ce n'est pas du regroupement, c'est de la **classification** : le centroïde le plus proche (ch. 7), les k plus proches voisins et les autres classifieurs du ch. 13. Des labels qui ne servent qu'à **évaluer** (les espèces des manchots en 7.17) ne comptent pas : ils jugent un clustering, ils ne l'entraînent pas.
2. **Beaucoup de features (plus d'une vingtaine) ?** Oui : les distances se ressemblent toutes (concentration des distances, fiche du ch. 7, §7.6.1) ; **réduis d'abord** la dimension (sélection de features, PCA, ch. 12), standardise, puis reviens ici.
3. **Groupes à peu près ronds, d'étalements voisins, et $k$ connu ou imposé ?** Oui : **k-means** (Lloyd, k-means++, plusieurs départs ; 7.25, 7.26), $k$ choisi par la silhouette (7.28, 7.29), le coude ou le besoin métier. C'est aussi le choix quand il faut affecter des points nouveaux (`predict`).
4. **Formes quelconques ou bruit : la densité est-elle la même partout ?** Oui : **DBSCAN** (un seul rayon `eps`) ; non : **HDBSCAN**, qui essaie en quelque sorte tous les rayons (7.18). Ni l'un ni l'autre n'a de `predict`.

**Les pièges qui font mentir l'arbre** : des features à des échelles différentes (standardiser avant toute distance) ; un seul départ de k-means (un minimum local) ; choisir $k$ par l'inertie la plus basse (elle baisse toujours) ; croire qu'un clustering existe parce qu'un algorithme en rend un (k-means rend toujours $k$ clusters).

<a id="supervise"></a>

## 2. Quel modèle supervisé ? (partie III, ch. 13 à 15)

![Arbre « quel modèle supervisé ? » : tabulaire ou non, explicable ou non, peu d'exemples à frontière courbe ou non](../chapitres/ch15_sklearn/figures/arbre_modele.png)

*À regarder : la première question écarte ce qui n'est pas tabulaire, la deuxième met l'explicabilité avant le score, la troisième choisit entre les méthodes à distances et les ensembles d'arbres.*

1. **Des données tabulaires ?** Non : **du texte** → Naïve Bayes multinomial ou régression logistique sur TF-IDF (ch. 13), rapides et solides ; **des images, du son, des séquences** → un réseau de neurones (parties IV et V : les ch. 20 et suivants diront quand il en vaut la peine).
2. **Chaque décision doit-elle être expliquée** à la personne concernée (crédit, santé, recrutement) ? Oui : un **petit arbre** (une règle lisible) ou une **régression logistique** (des coefficients), quitte à perdre un peu d'accuracy ; le bonus B6 traite l'explicabilité et le droit.
3. **Peu d'exemples (quelques milliers), peu de features, une frontière courbe ?** Oui : **SVM à noyau RBF** ou **kNN**, après standardisation (ch. 13) ; au-delà de quelques dizaines de milliers d'exemples, le SVM à noyau devient trop lent. Non : **gradient boosting** (`HistGradientBoostingClassifier`, qui gère les valeurs manquantes et les catégories) ou **forêt aléatoire** (ch. 14) : l'état de l'art sur le tabulaire.

**Toujours** : une baseline (`DummyClassifier`, régression logistique standardisée) et une validation croisée sur **les mêmes folds** pour tous les candidats (ch. 8, 📦 15.27) ; l'arbre dit quoi essayer en premier, la mesure tranche. Le tableau « Quel classifieur quand ? » de la synthèse du checkpoint III détaille les hypothèses, la mémoire et les hyperparamètres de chaque modèle.

**Les pièges qui font mentir l'arbre** : comparer des modèles sur des folds différents ; régler un modèle et laisser les autres par défaut ; juger un problème déséquilibré à l'accuracy (ch. 15, §15.14) ; oublier la mise à l'échelle avant un kNN ou un SVM (le ch. 15, 📦 15.27, mesure la chute).

<a id="activation"></a>

## 3. Quelle activation ? (ch. 17)

![Arbre « quelle activation ? » : la couche de sortie se choisit d'après la tâche (identité, softplus, sigmoïde par classe, softmax), une couche cachée d'après le réseau (ReLU avec He, GELU ou SwiGLU, sigmoïde et tanh dans les portes)](../chapitres/ch17_activations/figures/arbre_activations.png)

*À regarder : la première question sépare la sortie, où la tâche décide, des couches cachées, où le type de réseau décide.*

1. **La couche de sortie ?** La tâche décide : **identité** pour une régression (n'importe quel réel) ; **softplus** (ou l'exponentielle) pour une quantité positive ; **une sigmoïde par classe** pour une classification binaire ou multi-étiquette (des probabilités indépendantes) ; **softmax** pour une classification multi-classe (une seule classe vraie), calculée en PyTorch **dans la loss** (`nn.CrossEntropyLoss` reçoit les logits).
2. **Une couche cachée d'un MLP ou d'un CNN ?** **ReLU**, avec l'initialisation de He (ch. 16) ; une leaky ReLU ou une ELU si des neurones meurent (🔬 16.23).
3. **Un Transformer ?** **GELU**, ou un bloc **SwiGLU** (SiLU), comme les modèles publiés (ch. 24, bonus B3).
4. **Un réseau récurrent (LSTM, GRU) ?** La **sigmoïde** dans les portes, **tanh** pour l'état (ch. 22).

**Toujours** : la loss va avec la sortie (erreur quadratique, cross-entropy binaire, cross-entropy) ; l'arbre dit quoi essayer en premier, la validation tranche (📦 17.20 compare les quatre activations de scikit-learn sur deux problèmes).

**Les pièges qui font mentir l'arbre** : une softmax en plus devant `nn.CrossEntropyLoss` (l'entraînement traîne sans erreur) ; une softmax sur une tâche multi-étiquette ; des sigmoïdes empilées dans les couches cachées d'un réseau profond (saturation, 🔬 17.23) ; ReLU avec l'initialisation de Glorot sur beaucoup de couches.

<a id="generer"></a>

## 4. Trois façons de générer (ch. 25, 27 et B5)

![Trois façons de générer : le VAE décode un code tiré de N(0, I) en une passe, le GAN fait de même avec un générateur appris contre un discriminateur, la diffusion part du bruit pur et applique T fois un débruiteur ; trois pastilles par critère (fidélité, diversité, vitesse) : le VAE perd la fidélité, le GAN la diversité, la diffusion la vitesse](figures/trois_facons_de_generer.png)

*À regarder : chaque ligne perd un des trois critères ; c'est le « trilemme » génératif (Xiao, Kreis et Vahdat, ICLR 2022, [arXiv:2112.07804](https://arxiv.org/abs/2112.07804)).*

1. **Il faut des images nettes, variées, et le temps de calcul n'est pas la contrainte ?** Une **diffusion** (B5) : la qualité de référence en 2026, au prix de 20 à 1 000 passes du débruiteur par image (moins avec DDIM ou la distillation).
2. **Il faut générer en une passe, vite (temps réel, petit matériel) ?** Un **GAN** (ch. 27) : net et rapide, mais l'entraînement est instable et il peut ne produire qu'une partie des modes des données (effondrement des modes : compte les classes générées).
3. **Il faut aussi un encodeur (compresser, mesurer une distance dans un espace latent, détecter des anomalies, servir de premier étage) ?** Un **VAE** (ch. 25) : un espace latent rangé et des tirages variés, des images floues ; c'est le rôle qu'il tient dans la diffusion latente, où il fournit l'espace dans lequel on diffuse.

**Toujours** : juger un générateur par un protocole écrit avant les expériences (distance de Fréchet sur plusieurs graines, classes générées, plus proches voisins pour la mémorisation : MP6), jamais sur quelques images choisies.

**Les pièges qui font mentir l'arbre** : comparer des modèles de tailles ou de budgets d'entraînement très différents ; régler β (VAE) ou le nombre de pas (diffusion) sur le test ; croire qu'une image nette est une image nouvelle (vérifie les plus proches voisins du dataset).
