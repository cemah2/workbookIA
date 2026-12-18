# 1 · Introduction au machine learning et au deep learning — fiche de schémas

[🏠 Accueil](../../README.md) · [📘 Fiche](01_fiche.md) · **🖼️ Schémas** · [📝 Exercices](02_exercices.md) · [💡 Indices](04_indices.md) · [✅ Solutions](05_solutions.md)

> **Le chapitre en images.** 12 images, section par section : les 9 figures et animations de la [fiche](01_fiche.md), et 3 schémas en plus.
>
> À parcourir **après** la fiche, pour fixer les idées, puis pour réviser : devant chaque image, dis ce qu'elle montre avant de lire sa légende. Les figures repliées de la fiche (celles qui répondent à un exercice) restent dans la fiche.
>
> Un schéma ne donne jamais la réponse d'un exercice, d'un ✋ ni l'issue d'un 🔮 : ses nombres, quand il en a, sont ceux de la fiche, ou un exemple que la légende annonce comme choisi.

**Sections** : [1.1](#11--le-machine-learning--extraire-du-sens-des-données-) · [1.2](#12--apprendre-à-partir-dexemples-étiquetés-) · [1.3](#13--apprentissage-supervisé) · [1.4](#14--apprentissage-non-supervisé) · [1.5](#15--générateurs) · [1.6](#16--apprentissage-par-renforcement) · [1.7](#17--deep-learning-) · [1.8](#18--la-suite-du-workbook)

## 1.1 · Le machine learning : extraire du sens des données ⏩

→ Dans la fiche : [1.1](01_fiche.md#11--le-machine-learning--extraire-du-sens-des-données-)

![Deux chaînes. En haut, le système expert : une spécialiste écrit des règles, par exemple plus de 4 700 grammes donne Gentoo, sinon un bec de plus de 45 millimètres donne Chinstrap, sinon Adélie ; le programme les applique. En bas, le machine learning : des exemples avec leur bonne réponse entrent dans un algorithme, qui trouve lui-même les règles ; le modèle obtenu répond aux nouveaux cas.](schemas/expert_ml.png)

*À regarder : les règles sont celles de l'exemple de la fiche. Le ML inverse la démarche : les exemples viennent d'abord.*

## 1.2 · Apprendre à partir d'exemples étiquetés ⏩

→ Dans la fiche : [1.2](01_fiche.md#12--apprendre-à-partir-dexemples-étiquetés-)

![Les manchots d'entraînement du notebook : deux features et le label](figures/manchots_features_label.png)

*À regarder : chaque point est une ligne du tableau ; les deux axes sont deux features, la couleur est le label. Apprendre, ce sera tracer des frontières entre les couleurs.*

![Une droite part à plat au milieu d'un nuage de points ; échantillon après échantillon, l'erreur verticale se dessine en rouge et la droite pivote un peu vers le point ; après 20 epochs elle traverse le nuage et la loss est tombée de 4,6 à 0,11](figures/anim_predire_corriger.gif)

*Regarde le trait rouge : c'est l'erreur sur un seul échantillon, et chaque correction ne fait pivoter la droite que d'un peu dans sa direction ; c'est la répétition, 24 corrections par epoch pendant 20 epochs, qui finit par poser la droite sur le nuage. — [version fixe : la droite après 20 epochs, sans les étapes](figures/anim_predire_corriger.png) · [pas à pas](figures/anim_predire_corriger_pas.png) · à ton rythme dans le notebook (cellule 🎞️)*

![Schéma : La version pour ordinateur : échantillons, features, labels (carte Mermaid rendue en image)](figures/mermaid_la_version_pour_ordinateur_echantillons.png)

*Figure de la fiche. Schéma : La version pour ordinateur : échantillons, features, labels (carte Mermaid rendue en image).*

![Trois boîtes, entraînement, validation et test, découpées une fois dans les données étiquetées ; l'entraînement apprend les paramètres, la validation règle les hyperparamètres, le test juge une seule fois ; une croix rouge barre la flèche du test vers le réglage](figures/train_val_test.png)

*À regarder : la croix rouge. Le jeu de validation existe pour que le test n'ait jamais à servir deux fois.*

## 1.3 · Apprentissage supervisé

→ Dans la fiche : [1.3](01_fiche.md#13--apprentissage-supervisé)

![Régression : une droite ou une courbe à travers les mêmes points](figures/regression_droite_courbe.png)

*À regarder : les deux modèles passent près des mêmes points ; la courbe, avec deux paramètres de plus, suit aussi les accidents du bruit.*

## 1.4 · Apprentissage non supervisé

→ Dans la fiche : [1.4](01_fiche.md#14--apprentissage-non-supervisé)

![Clustering : des points sans labels, puis trois groupes trouvés](figures/clustering.png)

*À regarder : à gauche, tout ce que reçoit l'algorithme ; à droite, ce qu'il renvoie : des numéros de groupe, pas des noms.*

![Réduction de dimension : 2 nombres par voiture sur la carte, 1 seul le long de la route](figures/reduction_dimension.png)

*À regarder : les cinq voitures gardent leur ordre et leurs écarts ; on a seulement changé de système de repérage.*

## 1.5 · Générateurs

→ Dans la fiche : [1.5](01_fiche.md#15--générateurs)

![Trois boîtes : des exemples, comme des visages, des textes ou des mélodies ; l'apprentissage, qui capture ce qu'ils ont en commun ; des données nouvelles, qui ressemblent aux exemples sans les recopier. Dessous, quatre cartes pour les familles d'apprentissage en 2026 : supervisé, non supervisé, renforcement, et la case majeure d'aujourd'hui, l'auto-supervisé.](schemas/generateur.png)

*À regarder : la case auto-supervisé vient de l'encadré 🕰️ : les données fournissent elles-mêmes la réponse.*

## 1.6 · Apprentissage par renforcement

→ Dans la fiche : [1.6](01_fiche.md#16--apprentissage-par-renforcement)

![Schéma : Apprentissage par renforcement (carte Mermaid rendue en image)](figures/mermaid_apprentissage_par_renforcement.png)

*Figure de la fiche. Schéma : Apprentissage par renforcement (carte Mermaid rendue en image).*

## 1.7 · Deep learning ⏩

→ Dans la fiche : [1.7](01_fiche.md#17--deep-learning-)

![Deux exemples de chaque chiffre de MNIST](figures/mnist_exemples.png)

*À regarder : deux écritures du même chiffre se ressemblent moins que deux chiffres différents écrits de la même main ; c'est ce qui rend les règles écrites à la main impossibles ici.*

## 1.8 · La suite du workbook

→ Dans la fiche : [1.8](01_fiche.md#18--la-suite-du-workbook)

![Une chaîne de six étapes : les bases (probabilités, statistiques, information, chapitres 2 à 6) ; les concepts et le ML classique avec scikit-learn (parties II et III) ; les réseaux de neurones (partie IV) ; les architectures, en PyTorch (partie V) ; le génératif et le renforcement (partie VI) ; les bonus, ce qui est apparu depuis 2018 : Transformers, LLM, diffusion.](schemas/parcours.png)

*À regarder : chaque partie se termine par un checkpoint : un examen blanc, une synthèse et un mini-projet.*

---

**Et maintenant ?** Les [📝 exercices](02_exercices.md), puis ta copie du notebook. ↩ Retour à la [📘 fiche](01_fiche.md).
