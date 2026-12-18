# 0B · Maths du lycée au ML — fiche de schémas

[🏠 Accueil](../../README.md) · [📘 Fiche](01_fiche.md) · **🖼️ Schémas** · [📝 Exercices](02_exercices.md) · [💡 Indices](04_indices.md) · [✅ Solutions](05_solutions.md)

> **Le chapitre en images.** 12 images, section par section : les 12 figures et animations de la [fiche](01_fiche.md), et 0 schémas en plus.
>
> À parcourir **après** la fiche, pour fixer les idées, puis pour réviser : devant chaque image, dis ce qu'elle montre avant de lire sa légende. Les figures repliées de la fiche (celles qui répondent à un exercice) restent dans la fiche.
>
> Un schéma ne donne jamais la réponse d'un exercice, d'un ✋ ni l'issue d'un 🔮 : ses nombres, quand il en a, sont ceux de la fiche, ou un exemple que la légende annonce comme choisi.

**Sections** : [101.1](#1011--nombres-notations-et-dénombrement) · [101.2](#1012--fonctions-usuelles) · [101.3](#1013--vecteurs) · [101.4](#1014--matrices) · [101.5](#1015--dérivées) · [101.6](#1016--fonctions-de-plusieurs-variables) · [101.7](#1017--probabilités)

## 101.1 · Nombres, notations et dénombrement

→ Dans la fiche : [101.1](01_fiche.md#1011--nombres-notations-et-dénombrement)

![Une série bruitée et ses moyennes mobiles d'ordre 3 et 9](figures/moyenne_mobile.png)

*À regarder : k = 9 (orange) est plus lisse que k = 3, mais en retard d'environ quatre points sur les pics.*

![qᵏ pour q = 0,5 ; 0,9 ; 0,99 et 1,05, en échelle logarithmique](figures/suites_geometriques.png)

*À regarder : en échelle logarithmique, chaque suite est une droite ; sa pente, c'est* $\ln q$*. Il faut environ 69 étapes à* $0{,}99^k$ *pour passer sous 0,5 (on saura le calculer avec les logarithmes, 101.2.4).*

## 101.2 · Fonctions usuelles

→ Dans la fiche : [101.2](01_fiche.md#1012--fonctions-usuelles)

![Allure des fonctions usuelles : affine, parabole, exponentielle, logarithme, sigmoïde, tanh, cosinus, valeur absolue](figures/fonctions_usuelles.png)

*À regarder : celles qui explosent, celles qui saturent (σ, tanh), celle qui oscille (cos).*

![exp et ln, symétriques par rapport à y = x ; log₂, ln et log₁₀](figures/exp_log.png)

*À regarder : ln est le reflet de eˣ dans le miroir y = x ; les trois logarithmes passent par (1, 0).*

## 101.3 · Vecteurs

→ Dans la fiche : [101.3](01_fiche.md#1013--vecteurs)

![Somme de deux vecteurs : on met les flèches bout à bout](figures/vecteurs.png)

*À regarder : b recopiée au bout de a ; la flèche verte est a + b = (4, 3).*

![Les vecteurs a et b de l'exemple : leur produit scalaire et l'angle de 45° entre eux](figures/produit_scalaire.png)

*À regarder : l'arc θ = 45° entre a et b.*

## 101.4 · Matrices

→ Dans la fiche : [101.4](01_fiche.md#1014--matrices)

![Une ligne de A s'allume en bleu, une colonne de B en orange, leurs trois produits s'écrivent et leur somme tombe dans la case (i, j) de AB ; les quatre cases, puis la formule](figures/anim_produit_matriciel.gif)

*Suis la ligne bleue et la colonne orange : chaque case de AB est leur produit scalaire, et le nombre de colonnes de A doit être celui des lignes de B. — [version fixe](figures/anim_produit_matriciel.png) · [pas à pas](figures/anim_produit_matriciel_pas.png) · à ton rythme dans le notebook (cellule 🎞️)*

## 101.5 · Dérivées

→ Dans la fiche : [101.5](01_fiche.md#1015--dérivées)

![La sécante de x² entre a = 1 et a + h tourne quand h diminue de 2 à 0,01, sa pente passe de 3 à 2,01, et elle se fige sur la tangente de pente 2](figures/anim_secante_tangente.gif)

*Regarde le compteur de pente : 3 → 2,5 → 2,1 → 2,01 ; la sécante tourne de moins en moins et se confond avec la tangente. — [version fixe](figures/anim_secante_tangente.png) · [pas à pas](figures/anim_secante_tangente_pas.png) · à ton rythme dans le notebook (cellule 🎞️)*

![Une fonction et sa dérivée : f′ s'annule aux extremums](figures/variations.png)

*À regarder :* $f'$ *(en bas) coupe l'axe exactement sous le sommet et le creux de* $f$ *(en haut) ; son signe dit où* $f$ *monte.*

## 101.6 · Fonctions de plusieurs variables

→ Dans la fiche : [101.6](01_fiche.md#1016--fonctions-de-plusieurs-variables)

![Lignes de niveau de x² + 4y², flèches du gradient et un pas de descente depuis (2, 1)](figures/lignes_de_niveau.png)

*À regarder : les flèches coupent les ellipses à angle droit, et elles sont plus longues là où les lignes sont serrées (selon* $y$).

![Une bille dx part de x, se dédouble, chaque copie est multipliée par la dérivée écrite sur son arête (×2 puis ×4 en haut, ×3 puis ×1 en bas), et les deux arrivent en z où elles s'additionnent : 8 + 3 = 11](figures/anim_somme_chemins.gif)

*Suis les deux billes : chacune est multipliée à chaque flèche qu'elle traverse, et en z leurs valeurs s'additionnent (8 + 3 = 11). — [version fixe](figures/anim_somme_chemins.png) · [pas à pas](figures/anim_somme_chemins_pas.png) · à ton rythme dans le notebook (cellule 🎞️)*

## 101.7 · Probabilités

→ Dans la fiche : [101.7](01_fiche.md#1017--probabilités)

![Fréquence des 6 dans trois séries de lancers de dé : elle se rapproche de 1/6](figures/grands_nombres.png)

*À regarder : après mille lancers, les trois séries se serrent autour de 1/6.*

---

**Et maintenant ?** Les [📝 exercices](02_exercices.md), puis ta copie du notebook. ↩ Retour à la [📘 fiche](01_fiche.md).
