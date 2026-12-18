# 7 · Classification — fiche de schémas

[🏠 Accueil](../../README.md) · [📘 Fiche](01_fiche.md) · **🖼️ Schémas** · [📝 Exercices](02_exercices.md) · [💡 Indices](04_indices.md) · [✅ Solutions](05_solutions.md)

> **Le chapitre en images.** 12 images, section par section : les 10 figures et animations de la [fiche](01_fiche.md), et 2 schémas en plus.
>
> À parcourir **après** la fiche, pour fixer les idées, puis pour réviser : devant chaque image, dis ce qu'elle montre avant de lire sa légende. Les figures repliées de la fiche (celles qui répondent à un exercice) restent dans la fiche.
>
> Un schéma ne donne jamais la réponse d'un exercice, d'un ✋ ni l'issue d'un 🔮 : ses nombres, quand il en a, sont ceux de la fiche, ou un exemple que la légende annonce comme choisi.

**Sections** : [7.1](#71--pourquoi-ce-chapitre-) · [7.2](#72--classer-en-2d-) · [7.3](#73--plusieurs-classes-plusieurs-dimensions-) · [7.4](#74--plusieurs-classes-avec-des-classifieurs-binaires-) · [7.5](#75--clustering-) · [7.6](#76--la-malédiction-de-la-dimension-)

## 7.1 · Pourquoi ce chapitre ?

→ Dans la fiche : [7.1](01_fiche.md#71--pourquoi-ce-chapitre-)

![Un échantillon, un fruit, décrit par ses features, comme la couleur et le poids. Un classifieur lui attribue une classe prédite. À côté, le label, la classe qu'un humain a attribuée et que l'on tient pour juste, aussi appelé valeur réelle ou vérité terrain. Dessous, trois cartes : binaire, deux classes ; multiclasse, plus de deux classes ; multi-label, plusieurs classes à la fois pour un même échantillon.](schemas/vocabulaire.png)

*À regarder : les mots sont ceux de la §7.1 ; comparer la classe prédite au label, c'est ce que mesure le ch. 3.*

## 7.2 · Classer en 2D ⏩

→ Dans la fiche : [7.2](01_fiche.md#72--classer-en-2d-)

![Deux classes d'œufs séparées par une droite, par une courbe, ou qui se recouvrent](figures/frontieres.png)

*À regarder : le panneau (c), où des œufs restent du mauvais côté quelle que soit la ligne tracée : c'est le cas courant.*

![Carte de la probabilité d'être fécondé, et les frontières de trois seuils](figures/seuil.png)

*À regarder : le panneau (c) ; les trois lignes sont trois seuils sur la même carte, et la région « fécondé » grandit quand le seuil baisse.*

## 7.3 · Plusieurs classes, plusieurs dimensions ⏩

→ Dans la fiche : [7.3](01_fiche.md#73--plusieurs-classes-plusieurs-dimensions-)

![À gauche, cinq features mesurées sur un œuf : le poids, la longueur, la couleur, la circonférence moyenne et l'heure de ponte, qui forment un point d'un espace à cinq dimensions. À droite, trois classes : fécondé, clair, et embryon mort. Dessous, la règle : en dimension d, une frontière entre régions est de dimension d moins 1.](schemas/oeufs.png)

*À regarder : les features et les classes sont celles de l'exemple de la fiche ; les calculs ne changent pas avec la dimension.*

## 7.4 · Plusieurs classes avec des classifieurs binaires ⏩

→ Dans la fiche : [7.4](01_fiche.md#74--plusieurs-classes-avec-des-classifieurs-binaires-)

![Un-contre-tous et un-contre-un sur quatre classes, avec des classifieurs binaires linéaires](figures/ovr_ovo.png)

*À regarder : l'étoile noire ; en (b), aucun classifieur ne dit « oui » et l'argmax des scores tranche quand même ; en (c), elle reçoit les voix des six duels.*

## 7.5 · Clustering ⏩

→ Dans la fiche : [7.5](01_fiche.md#75--clustering-)

![Les régions du centroïde le plus proche pour cinq groupes étiquetés](figures/centroide.png)

*À regarder : le groupe jaune, très étalé, perd les points entourés au profit de voisins plus serrés : seules les moyennes comptent.*

![L'algorithme de Lloyd sur trois groupes, demi-étape par demi-étape : les points changent de couleur à l'affectation, les centres glissent vers la moyenne de leurs points à la mise à jour, et l'inertie J, tracée à droite, descend de 1 333 à 128 sans jamais remonter](figures/anim_lloyd.gif)

*Regarde les deux temps de chaque itération : ① les couleurs changent, les centres restent ; ② les centres glissent, les couleurs restent ; à droite, J ne remonte jamais, mais stagne plusieurs demi-étapes : partis serrés dans un même groupe, deux centres mettent du temps à s'en dégager (un départ médiocre, que k-means++ évite). — [version fixe](figures/anim_lloyd.png) · [pas à pas](figures/anim_lloyd_pas.png) · à ton rythme dans le notebook (cellule 🎞️)*

![La silhouette d'un point, puis de tous les points d'un découpage](figures/silhouette.png)

*À regarder : en (b), les points pâles sont à la frontière entre deux clusters ; leur silhouette est proche de 0.*

![Trois échecs de k-means : groupes allongés, étalements différents, mauvais départ](figures/kmeans_limites.png)

*À regarder : la forme du marqueur est le vrai groupe, la couleur le cluster trouvé ; partout où une même forme porte deux couleurs, k-means a coupé un vrai groupe.*

![Arbre de décision : as-tu des labels ? oui, c'est de la classification ; non, beaucoup de features ? oui, réduis d'abord ; non, groupes ronds et k connu ? oui, k-means ; non, la densité est-elle la même partout ? oui, DBSCAN ; non, HDBSCAN](figures/arbre_regroupement.png)

*À regarder : la question des formes vient après celle de la dimension ; en grande dimension, aucune méthode fondée sur les distances ne voit bien les formes (§7.6.1).*

## 7.6 · La malédiction de la dimension ⏩

→ Dans la fiche : [7.6](01_fiche.md#76--la-malédiction-de-la-dimension-)

![Densité de 1 000 échantillons et nombre d'échantillons nécessaires, selon le nombre de features](figures/densite.png)

*À regarder : l'échelle verticale est logarithmique ; une droite qui descend, c'est une division par le même facteur à chaque feature ajoutée.*

![Part du volume d'une boule dans son écorce, selon la dimension, pour trois épaisseurs](figures/ecorce.png)

*À regarder : même une écorce de 1 % du rayon contient la moitié du volume vers la dimension 70.*

---

**Et maintenant ?** Les [📝 exercices](02_exercices.md), puis ta copie du notebook. ↩ Retour à la [📘 fiche](01_fiche.md).
