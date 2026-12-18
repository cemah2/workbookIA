# B6 · Explicabilité, équité et éthique — fiche de schémas

[🏠 Accueil](../../README.md) · [📘 Fiche](01_fiche.md) · **🖼️ Schémas** · [📝 Exercices](02_exercices.md) · [💡 Indices](04_indices.md) · [✅ Solutions](05_solutions.md)

> **Le chapitre en images.** 13 images, section par section : les 7 figures et animations de la [fiche](01_fiche.md), et 6 schémas en plus.
>
> À parcourir **après** la fiche, pour fixer les idées, puis pour réviser : devant chaque image, dis ce qu'elle montre avant de lire sa légende. Les figures repliées de la fiche (celles qui répondent à un exercice) restent dans la fiche.
>
> Un schéma ne donne jamais la réponse d'un exercice, d'un ✋ ni l'issue d'un 🔮 : ses nombres, quand il en a, sont ceux de la fiche, ou un exemple que la légende annonce comme choisi.

**Sections** : [206.1](#2061--pourquoi-expliquer--déboguer-faire-confiance-se-conformer--interprétable-ou-post-hoc-global-ou-local-) · [206.2](#2062--explications-globales--coefficients-arbres-importance-par-permutation-dépendance-partielle-et-ice-) · [206.3](#2063--valeurs-de-shapley--jeu-coopératif-propriétés-calcul-exact-par-coalitions-rôle-du-fond-) · [206.4](#2064--shap-en-pratique--treeexplainer-explainer-graphiques-features-corrélées-) · [206.5](#2065--attributions-pour-les-réseaux--saillance-gradient--entrée-gradients-intégrés-) · [206.6](#2066--grad-cam--cartes-dactivation-pondérées-par-les-gradients-) · [206.7](#2067--limites-des-explications--instabilité-tests-de-santé-corrélation-nest-pas-causalité-) · [206.8](#2068--biais--données-labels-mesure-variables-de-substitution-déploiement--cas-célèbres-) · [206.9](#2069--équité--indicateurs-de-groupe-parité-démographique-égalité-des-chances-equalized-odds-calibration-et-impossibilités-) · [206.10](#20610--atténuer--avant-pendant-et-après-lentraînement-et-le-prix-à-payer-) · [206.11](#20611--éthique-et-régulation-en-pratique--fiches-modèles-supervision-humaine-rgpd-ai-act-)

## 206.1 · Pourquoi expliquer : déboguer, faire confiance, se conformer ; interprétable ou post hoc, global ou local ⏩

→ Dans la fiche : [206.1](01_fiche.md#2061--pourquoi-expliquer--déboguer-faire-confiance-se-conformer--interprétable-ou-post-hoc-global-ou-local-)

![En haut, trois cartes de raisons : déboguer, un modèle peut avoir raison pour une mauvaise raison ; faire confiance à bon escient ; se conformer au RGPD et à l'AI Act. En bas, deux voies : un modèle interprétable par construction, dont la structure est l'explication, et une explication post hoc, calculée après coup sur une boîte noire.](schemas/pourquoi.png)

*À regarder : ce sont les raisons et les deux voies de la §206.1.*

## 206.2 · Explications globales : coefficients, arbres, importance par permutation, dépendance partielle et ICE ⏩

→ Dans la fiche : [206.2](01_fiche.md#2062--explications-globales--coefficients-arbres-importance-par-permutation-dépendance-partielle-et-ice-)

![Courbes ICE de x₂ : les bleues (x₃ ≥ 0) montent, les orange (x₃ < 0) descendent ; la dépendance partielle, en noir, reste presque plate](figures/pdp_ice.png)

*À regarder : la courbe noire, presque plate, est la moyenne de courbes qui ne le sont pas du tout ; une PDP plate ne veut pas dire « feature inutile ».*

## 206.3 · Valeurs de Shapley : jeu coopératif, propriétés, calcul exact par coalitions, rôle du fond ⏩

→ Dans la fiche : [206.3](01_fiche.md#2063--valeurs-de-shapley--jeu-coopératif-propriétés-calcul-exact-par-coalitions-rôle-du-fond-)

![Les six ordres d'arrivée de revenu, ancienneté et dettes défilent : un escalier de v(∅) = 0,40 à v(F) = 0,62, la marche de revenu en orange ; en bas, ses six apports s'empilent et leur moyenne se pose sur 0,207 ; la fin donne les trois moyennes, de somme 0,22](figures/anim_shapley.gif)

*Regarde la marche orange changer de hauteur d'un ordre à l'autre, puis la barre noire du bas se poser sur la moyenne des six apports. — [version fixe](figures/anim_shapley.png) · [pas à pas](figures/anim_shapley_pas.png) · à ton rythme dans le notebook (cellule 🎞️)*

## 206.4 · SHAP en pratique : TreeExplainer, Explainer, graphiques, features corrélées ⏩

→ Dans la fiche : [206.4](01_fiche.md#2064--shap-en-pratique--treeexplainer-explainer-graphiques-features-corrélées-)

![Un graphique en cascade horizontal schématique. Il part de la valeur de base phi zéro, la prédiction moyenne sur le fond. Chaque feature ajoute sa contribution, vers la droite si elle augmente la prédiction, vers la gauche si elle la diminue. La dernière barre arrive à f de x : la somme des contributions et de la valeur de base redonne la prédiction.](schemas/cascade.png)

*À regarder : contributions inventées pour l'image ; c'est la forme d'un waterfall de shap.*

## 206.5 · Attributions pour les réseaux : saillance, gradient × entrée, gradients intégrés ⏩

→ Dans la fiche : [206.5](01_fiche.md#2065--attributions-pour-les-réseaux--saillance-gradient--entrée-gradients-intégrés-)

![À gauche, le chemin droit de (0, 0) à (2, 3) sur les courbes de niveau de f ; à droite, les deux dérivées partielles le long du chemin, qui culminent vers α = 0,63 puis retombent presque à 0, l'aire sous ∂f/∂x₁ en bleu clair](figures/ig_chemin.png)

*À regarder : à droite, la pente est presque nulle en α = 1 (au point x), mais l'aire bleue sous la courbe, elle, ne l'est pas.*

## 206.6 · Grad-CAM : cartes d'activation pondérées par les gradients ⏩

→ Dans la fiche : [206.6](01_fiche.md#2066--grad-cam--cartes-dactivation-pondérées-par-les-gradients-)

![Une photo de Grace Hopper et la carte Grad-CAM de « military uniform » d'un ResNet-18, couche après couche : points épars sur les bords pour layer1 et layer2, tache sur l'uniforme pour layer4](figures/anim_gradcam_couches.gif)

*Regarde la carte passer de points épars sur les contours (`layer1`, `layer2`) à une tache grossière sur l'uniforme (`layer4`). — [version fixe](figures/anim_gradcam_couches.png) · [pas à pas](figures/anim_gradcam_couches_pas.png) · à ton rythme dans le notebook (cellule 🎞️)*

![Les trois cartes de 2 × 2 avec leurs poids 0,5, −1 et 0,5, leur somme pondérée, la carte après ReLU et normalisation, puis agrandie en 8 × 8](figures/gradcam.png)

*À regarder : la case en haut à droite, où le canal 2 vote contre la classe, finit à 0 après le ReLU.*

## 206.7 · Limites des explications : instabilité, tests de santé, corrélation n'est pas causalité ⏩

→ Dans la fiche : [206.7](01_fiche.md#2067--limites-des-explications--instabilité-tests-de-santé-corrélation-nest-pas-causalité-)

![Une chaîne en deux branches. Le modèle entraîné donne une carte d'explication. Le même modèle aux poids tirés au hasard donne une autre carte. On compare les deux cartes par une corrélation de rangs de Spearman : si elles se ressemblent, l'explication ne décrit pas le modèle. Dessous, un rappel : une valeur élevée dit que le modèle utilise une feature, pas qu'elle cause l'issue.](schemas/sante.png)

*À regarder : le principe d'Adebayo et coll. (2018), sans résultat chiffré.*

## 206.8 · Biais : données, labels, mesure, variables de substitution, déploiement ; cas célèbres ⏩

→ Dans la fiche : [206.8](01_fiche.md#2068--biais--données-labels-mesure-variables-de-substitution-déploiement--cas-célèbres-)

![Cinq cartes : les données, historiques ou mal représentées ; les labels, produits par des personnes ; la mesure, une cible qui mesure autre chose que ce qu'on croit ; les variables de substitution, qui portent un attribut sensible sans le nommer ; le déploiement, un usage différent de celui prévu.](schemas/sources_biais.png)

*À regarder : les cinq sources de la §206.8 ; un audit commence par des questions, avant les calculs.*

## 206.9 · Équité : indicateurs de groupe (parité démographique, égalité des chances, equalized odds, calibration) et impossibilités ⏩

→ Dans la fiche : [206.9](01_fiche.md#2069--équité--indicateurs-de-groupe-parité-démographique-égalité-des-chances-equalized-odds-calibration-et-impossibilités-)

![Les trois matrices de confusion, puis la sélection, le TPR et le FPR de chaque tranche avec leurs intervalles bootstrap](figures/audit_groupes.png)

*À regarder : la barre d'erreur du TPR des 18-30 ans, bien plus longue que les autres : 40 positifs seulement.*

![Le FPR imposé croît avec le taux de base p, à PPV = 0,7 et FNR = 0,25 fixés ; le groupe A (p = 0,2) et le groupe B (p = 0,4) sont marqués](figures/impossibilite.png)

*À regarder : à PPV et TPR égaux, le FPR monte avec le taux de base ; deux groupes différents ne peuvent pas être sur le même point.*

## 206.10 · Atténuer : avant, pendant et après l'entraînement, et le prix à payer ⏩

→ Dans la fiche : [206.10](01_fiche.md#20610--atténuer--avant-pendant-et-après-lentraînement-et-le-prix-à-payer-)

![Une chaîne de trois moments. Avant l'entraînement, sur les données : collecter mieux, repondérer. Pendant : une contrainte ou une pénalité d'équité. Après : un seuil de décision par groupe. Dessous, le prix à chiffrer : en performance et en équité selon d'autres critères. Et une question de fond : l'automatiser, ou non.](schemas/attenuer.png)

*À regarder : les trois moments de la §206.10, sans les poids de repondération du ✋.*

## 206.11 · Éthique et régulation en pratique : fiches modèles, supervision humaine, RGPD, AI Act ⏩

→ Dans la fiche : [206.11](01_fiche.md#20611--éthique-et-régulation-en-pratique--fiches-modèles-supervision-humaine-rgpd-ai-act-)

![Une pyramide de quatre étages, du sommet à la base : risque inacceptable, des pratiques interdites comme la notation sociale ; haut risque, dont le tri de candidatures et la note de crédit, avec des obligations pour le fournisseur ; transparence, dire qu'on parle à une IA et marquer les contenus générés ; risque minimal, le reste.](schemas/ai_act.png)

*À regarder : les niveaux de la §206.11 ; un scoring de crédit des particuliers est à haut risque.*

---

**Et maintenant ?** Les [📝 exercices](02_exercices.md), puis ta copie du notebook. ↩ Retour à la [📘 fiche](01_fiche.md).
