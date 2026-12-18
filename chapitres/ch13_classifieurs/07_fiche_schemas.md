# 13 · Classifieurs — fiche de schémas

[🏠 Accueil](../../README.md) · [📘 Fiche](01_fiche.md) · **🖼️ Schémas** · [📝 Exercices](02_exercices.md) · [💡 Indices](04_indices.md) · [✅ Solutions](05_solutions.md)

> **Le chapitre en images.** 12 images, section par section : les 10 figures et animations de la [fiche](01_fiche.md), et 2 schémas en plus.
>
> À parcourir **après** la fiche, pour fixer les idées, puis pour réviser : devant chaque image, dis ce qu'elle montre avant de lire sa légende. Les figures repliées de la fiche (celles qui répondent à un exercice) restent dans la fiche.
>
> Un schéma ne donne jamais la réponse d'un exercice, d'un ✋ ni l'issue d'un 🔮 : ses nombres, quand il en a, sont ceux de la fiche, ou un exemple que la légende annonce comme choisi.

**Sections** : [13.1](#131--pourquoi-ce-chapitre--) · [13.2](#132--paramétrique-ou-non-paramétrique--) · [13.3](#133--les-k-plus-proches-voisins-) · [13.4](#134--les-machines-à-vecteurs-de-support-) · [13.5](#135--les-arbres-de-décision-) · [13.6](#136--naïve-bayes-) · [13.7](#137--bilan--choisir-un-classifieur-)

## 13.1 · Pourquoi ce chapitre ? ⏩

→ Dans la fiche : [13.1](01_fiche.md#131--pourquoi-ce-chapitre--)

![Une chaîne : explorer les données avec des classifieurs prêts à l'emploi ; en tirer une baseline, un score de référence obtenu vite ; un modèle coûteux, comme un réseau de neurones entraîné des heures, doit faire nettement mieux que cette baseline pour valoir son coût.](schemas/baseline.png)

*À regarder : une équipe qui présente un modèle profond sans baseline simple ne peut pas dire ce qu'il apporte.*

## 13.2 · Paramétrique ou non paramétrique ? ⏩

→ Dans la fiche : [13.2](01_fiche.md#132--paramétrique-ou-non-paramétrique--)

![(a) La sigmoïde et sa dérivée ; (b) la log-loss d'un exemple selon la probabilité prédite, pour un label 1 et un label 0](figures/sigmoide_logloss.png)

*À regarder : à gauche, le score* $z$ *devient une probabilité entre 0 et 1 ; à droite, la log-loss d'un exemple monte en flèche quand le modèle donne une probabilité proche de 0 au bon label.*

## 13.3 · Les k plus proches voisins ⏩

→ Dans la fiche : [13.3](01_fiche.md#133--les-k-plus-proches-voisins-)

![Frontières d'un kNN sur trois classes qui se chevauchent, pour k = 1, 15 et 50 : îlots et dents de scie avec k = 1, frontières lisses avec un grand k](figures/knn_k.png)

*À regarder : les îlots de* $k = 1$ *autour des points isolés, puis des frontières de plus en plus lisses ; entre* $k = 15$ *et* $k = 50$*, l'accuracy d'entraînement ne bouge presque pas (0,78 et 0,79) : seule une validation dit lequel généralise le mieux.*

## 13.4 · Les machines à vecteurs de support ⏩

→ Dans la fiche : [13.4](01_fiche.md#134--les-machines-à-vecteurs-de-support-)

![(a) SVM à marge dure sur deux classes séparables : frontière, bords de la bande et vecteurs de support entourés ; (b) marge souple sur deux classes qui se chevauchent, avec C = 0,1 : beaucoup plus de vecteurs de support](figures/svm_marge.png)

*À regarder : à gauche, trois points entourés suffisent à fixer la frontière ; à droite, avec un petit C, la bande s'élargit et la plupart des points deviennent des vecteurs de support.*

![Un disque entouré d'un anneau, vu d'en haut ; les points montent sur la surface z = x1² + x2², un plan horizontal les sépare, puis, vu d'en haut, ce plan coupe la surface selon un cercle](figures/anim_relevement.gif)

*Regarde l'anneau monter pendant que le disque reste au fond du bol : en 3D, un plan horizontal suffit, et vu d'en haut il redevient un cercle, une frontière courbe. — [version fixe](figures/anim_relevement.png) · [pas à pas](figures/anim_relevement_pas.png) · à ton rythme dans le notebook (cellule 🎞️)*

![(a) Deux classes sur une droite, la classe 1 de part et d'autre de la classe 0 : aucun seuil unique ne les sépare ; (b) relevées sur la parabole (x, x²), elles se séparent par une droite horizontale, qui revient à deux seuils sur l'axe](figures/relevement.png)

*À regarder : une droite horizontale dans le plan relevé redescend en deux seuils sur l'axe de départ.*

![Le noyau RBF en fonction de la distance entre deux points, pour γ = 0,1, 1 et 10 : plus γ est grand, plus la ressemblance chute vite](figures/noyau_rbf.png)

*À regarder : avec γ = 10, deux points à distance 1 ne se « ressemblent » déjà plus du tout.*

## 13.5 · Les arbres de décision ⏩

→ Dans la fiche : [13.5](01_fiche.md#135--les-arbres-de-décision-)

![Un arbre de profondeur 2 dessiné par plot_tree de scikit-learn : chaque nœud indique sa question, son impureté de Gini, son nombre d'exemples et ses effectifs par classe](figures/arbre_schema.png)

*À regarder : à la racine, 240 exemples (113 et 127) et la question « x2 ≤ 4,313 ? » ; la branche True part à gauche, et les feuilles sont d'autant plus foncées qu'elles sont pures.*

![Un arbre pousse sur 240 points de part et d'autre d'une frontière diagonale, avec quelques labels inversés : à la racine, les coupes candidates en gris et la meilleure en tirets avec son gain de Gini ; puis un niveau par image, des rectangles de plus en plus fins ; à droite, l'accuracy d'entraînement monte jusqu'à 1 pendant que celle de validation plafonne puis baisse](figures/anim_arbre_pousse.gif)

*Regarde les rectangles fins qui apparaissent autour des points bruités dans les derniers niveaux, pendant que la courbe de validation redescend : l'overfitting naît dans les niveaux profonds. — [version fixe](figures/anim_arbre_pousse.png) · [pas à pas](figures/anim_arbre_pousse_pas.png) · à ton rythme dans le notebook (cellule 🎞️)*

![Trois mesures d'impureté d'un nœud à deux classes selon la proportion p₁ de la classe 1 : l'entropie (et l'entropie divisée par deux), l'impureté de Gini et le taux d'erreur](figures/impuretes.png)

*À regarder : l'entropie divisée par deux colle presque à Gini ; le taux d'erreur, lui, est une ligne brisée.*

## 13.6 · Naïve Bayes ⏩

→ Dans la fiche : [13.6](01_fiche.md#136--naïve-bayes-)

![Naïve Bayes gaussien à une feature : en haut, prior × densité de chaque classe (la classe 1 est plus étalée) ; en bas, le posterior de la classe 1, qui dépasse 0,5 des deux côtés : deux seuils](figures/nb_posterieur.png)

*À regarder : la classe 1, plus étalée, l'emporte des deux côtés de la classe 0 : la frontière est faite de **deux** seuils.*

## 13.7 · Bilan : choisir un classifieur ⏩

→ Dans la fiche : [13.7](01_fiche.md#137--bilan--choisir-un-classifieur-)

![Cinq candidats, kNN, SVM à noyau, arbre de décision, Naïve Bayes, régression logistique, entrent dans une même validation croisée, sur les mêmes folds, chacun bien réglé. On garde le meilleur compromis entre le score, le temps d'entraînement et de prédiction, la mémoire et la facilité à expliquer.](schemas/choisir.png)

*À regarder : schéma de principe : le tableau de la §13.7 donne les forces de chacun ; la mesure tranche.*

---

**Et maintenant ?** Les [📝 exercices](02_exercices.md), puis ta copie du notebook. ↩ Retour à la [📘 fiche](01_fiche.md).
