# 25 · Autoencodeurs et VAE — fiche de schémas

[🏠 Accueil](../../README.md) · [📘 Fiche](01_fiche.md) · **🖼️ Schémas** · [📝 Exercices](02_exercices.md) · [💡 Indices](04_indices.md) · [✅ Solutions](05_solutions.md)

> **Le chapitre en images.** 14 images, section par section : les 9 figures et animations de la [fiche](01_fiche.md), et 5 schémas en plus.
>
> À parcourir **après** la fiche, pour fixer les idées, puis pour réviser : devant chaque image, dis ce qu'elle montre avant de lire sa légende. Les figures repliées de la fiche (celles qui répondent à un exercice) restent dans la fiche.
>
> Un schéma ne donne jamais la réponse d'un exercice, d'un ✋ ni l'issue d'un 🔮 : ses nombres, quand il en a, sont ceux de la fiche, ou un exemple que la légende annonce comme choisi.

**Sections** : [25.1](#251--pourquoi-ce-chapitre--) · [25.2](#252--introduction--comprimer) · [25.3](#253--le-plus-simple-des-autoencodeurs-) · [25.4](#254--un-meilleur-autoencodeur-) · [25.5](#255--explorer-lautoencodeur) · [25.6](#256--discussion--lautoencodeur-et-lacp) · [25.7](#257--autoencodeurs-convolutifs-) · [25.8](#258--débruiter-) · [25.9](#259--les-autoencodeurs-variationnels-) · [25.10](#2510--explorer-le-vae-) · [25.11](#2511--le-compromis-β-les-anomalies-et-les-autoencodeurs-aujourdhui-)

## 25.1 · Pourquoi ce chapitre ? ⏩

→ Dans la fiche : [25.1](01_fiche.md#251--pourquoi-ce-chapitre--)

![En haut, un classifieur : une image entre, une classe sort. En dessous, un autoencodeur : une image entre, passe par un passage étroit, et la même image ressort, reconstruite. Trois cartes donnent ses usages : réduire la dimension, retirer le bruit, et, pour la variante variationnelle, fabriquer de nouvelles données.](schemas/detour.png)

*À regarder : schéma de principe : le code est appris pour son dataset, ce n'est pas un format de compression universel.*

## 25.2 · Introduction : comprimer

→ Dans la fiche : [25.2](01_fiche.md#252--introduction--comprimer)

![Deux rectangles mélangés : en haut, par leurs pixels (deux rectangles transparents superposés) ; en bas, par leurs paramètres (un rectangle intermédiaire)](figures/melanges.png)

*À regarder : la ligne du bas ne contient à chaque étape qu'un seul rectangle ; c'est ce qu'on espère d'un bon espace latent.*

## 25.3 · Le plus simple des autoencodeurs ⏩

→ Dans la fiche : [25.3](01_fiche.md#253--le-plus-simple-des-autoencodeurs-)

![Une chaîne : l'entrée x passe dans l'encodeur f, qui rend un code z de moins de nombres, le goulot ; le décodeur g rend x chapeau. Une flèche de retour compare x et x chapeau : c'est la loss de reconstruction, erreur quadratique ou cross-entropy binaire pixel par pixel. Aucun label n'est nécessaire.](schemas/goulot.png)

*À regarder : schéma de principe, sans tailles : compter les paramètres est l'exercice ✏️ 25.1.*

## 25.4 · Un meilleur autoencodeur ⏩

→ Dans la fiche : [25.4](01_fiche.md#254--un-meilleur-autoencodeur-)

![À gauche, des couches denses dessinées comme des barres verticales de hauteur décroissante jusqu'au goulot, puis croissante jusqu'à la sortie. À droite, le code PyTorch : une classe avec deux sous-modules, encoder et decoder, et deux remarques : le code z n'a pas d'activation, et la sortie est faite de logits pour BCEWithLogitsLoss.](schemas/profond.png)

*À regarder : hauteurs schématiques, sans nombre de neurones.*

## 25.5 · Explorer l'autoencodeur

→ Dans la fiche : [25.5](01_fiche.md#255--explorer-lautoencodeur)

![Les normes de 40 000 tirages de N(0, I_d) pour trois dimensions d : elles se rassemblent autour de √d](figures/normes_gaussiennes.png)

*À regarder : plus* $d$ *est grand, plus le pic est étroit et loin de 0 ; aucun tirage de grande dimension n'est « près du centre ».*

![Sept points entre deux codes de même norme : la ligne droite coupe à l'intérieur du cercle, slerp suit l'arc](figures/slerp.png)

*À regarder : les points orange de la ligne droite se rapprochent du centre au milieu du trajet ; les points bleus du slerp restent sur le cercle.*

## 25.6 · Discussion : l'autoencodeur et l'ACP

→ Dans la fiche : [25.6](01_fiche.md#256--discussion--lautoencodeur-et-lacp)

![Un nuage centré, la droite apprise par un autoencodeur linéaire à un latent, et les reconstructions (projections)](figures/ae_lineaire_acp.png)

*À regarder : chaque point reconstruit tombe perpendiculairement sur la droite, comme une projection de l'ACP.*

## 25.7 · Autoencodeurs convolutifs ⏩

→ Dans la fiche : [25.7](01_fiche.md#257--autoencodeurs-convolutifs-)

![Des blocs dessinés comme des images de plus en plus petites et de plus en plus épaisses : des convolutions à stride réduisent l'image jusqu'à un bloc latent. Puis des convolutions transposées l'agrandissent de nouveau jusqu'à une image de la taille de l'entrée.](schemas/convolutif.png)

*À regarder : schéma de principe, sans les formes : les suivre est l'exercice ✏️ 25.3.*

## 25.8 · Débruiter ⏩

→ Dans la fiche : [25.8](01_fiche.md#258--débruiter-)

![Trois lignes : 1) le débruiteur du chapitre rend un chiffre propre à partir d'un chiffre bruité, en une passe ; 2) la diffusion part du bruit pur et applique le même débruiteur T fois ; 3) la diffusion latente fait la même chose sur un petit latent, puis le décodeur d'un VAE rend l'image](figures/vignette_debruiteur_diffusion.png)

*À regarder : de la ligne 1 à la ligne 2, le débruiteur ne change pas, on l'applique à tous les niveaux de bruit ; de la ligne 2 à la ligne 3, on débruite un latent au lieu des pixels, et le décodeur du VAE fait le dernier pas.*

## 25.9 · Les autoencodeurs variationnels ⏩

→ Dans la fiche : [25.9](01_fiche.md#259--les-autoencodeurs-variationnels-)

![En haut, la carte à 2 latents d'un autoencodeur : des traînées colorées par chiffre autour d'un coin où tout se mêle, des axes de −8 à 14, et douze croix rouges, des tirages de N(0, I), toutes dans ce coin ; en bas, celle d'un VAE : un disque dense de −3 à 3 où les douze mêmes croix se répartissent ; à droite de chaque carte, sa grille décodée ; sous chaque carte, les douze tirages décodés](figures/carte_latente_ae_vae.png)

*À regarder : les croix rouges. Chez l'autoencodeur, les douze tirages de* $\mathcal{N}(\mathbf{0}, \mathbf{I})$ *tombent tous dans le coin mêlé (son échelle est arbitraire : rien ne dit où tirer) et se décodent surtout en 9 ; chez le VAE, ils couvrent tout le disque et donnent des chiffres variés.*

![À gauche, un tirage dans le graphe bloque le gradient ; à droite, la reparamétrisation fait de ε une entrée, et le gradient passe par μ et σ](figures/reparametrisation.png)

*À regarder : à droite, ε arrive par le bas comme une entrée de plus ; aucune flèche de gradient ne doit remonter vers lui.*

![Animation : 200 tirages ε restent fixes à gauche ; au milieu, le nuage z = μ + σ ε se déplace quand μ change et s'étire quand σ change, un point orange suivi d'un panneau à l'autre ; à droite, le gradient remonte de la loss vers z, puis vers μ et σ, jamais vers ε](figures/anim_reparametrisation.gif)

*Regarde le point orange : il ne change jamais de place à gauche, et c'est μ et σ qui le déplacent à droite ; le hasard est tiré une fois, tout le reste se dérive. — [version fixe](figures/anim_reparametrisation.png) · [pas à pas](figures/anim_reparametrisation_pas.png) · à ton rythme dans le notebook (cellule 🎞️)*

## 25.10 · Explorer le VAE ⏩

→ Dans la fiche : [25.10](01_fiche.md#2510--explorer-le-vae-)

![Trois façons de générer : le VAE décode un code tiré de N(0, I) en une passe, le GAN fait de même avec un générateur jugé par un discriminateur, la diffusion part du bruit pur et applique T fois un débruiteur ; à droite, trois pastilles par critère : le VAE est fort en diversité et en vitesse mais flou, le GAN fort en fidélité et en vitesse mais menacé d'effondrement des modes, la diffusion forte en fidélité et en diversité mais lente](../../annexes/figures/trois_facons_de_generer.png)

*À regarder : chaque famille perd sur un des trois critères ; le VAE perd la fidélité (images floues). La même figure revient au ch. 27, en B5 et dans `annexes/quel_modele_quand.md`.*

## 25.11 · Le compromis β, les anomalies, et les autoencodeurs aujourd'hui ⏩

→ Dans la fiche : [25.11](01_fiche.md#2511--le-compromis-β-les-anomalies-et-les-autoencodeurs-aujourdhui-)

![Une chaîne : entraîner l'autoencodeur sur des données normales ; mesurer l'erreur de reconstruction d'un exemple, qui sert de score d'anomalie ; fixer un seuil sur des erreurs de validation normales, par exemple leur 99ᵉ centile ; évaluer avec la ROC-AUC. Dessous, trois cartes de pièges : un autoencodeur trop capable reconstruit tout ; une anomalie simple est parfois mieux reconstruite ; un modèle génératif peut juger plus probables des données d'un autre domaine.](schemas/anomalies.png)

*À regarder : ce sont la méthode et les pièges de la §25.11 ; le 🔬 25.37 les met à l'épreuve.*

---

**Et maintenant ?** Les [📝 exercices](02_exercices.md), puis ta copie du notebook. ↩ Retour à la [📘 fiche](01_fiche.md).
