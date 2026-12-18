# 5 · Courbes et surfaces — fiche de schémas

[🏠 Accueil](../../README.md) · [📘 Fiche](01_fiche.md) · **🖼️ Schémas** · [📝 Exercices](02_exercices.md) · [💡 Indices](04_indices.md) · [✅ Solutions](05_solutions.md)

> **Le chapitre en images.** 9 images, section par section : les 8 figures et animations de la [fiche](01_fiche.md), et 1 schémas en plus.
>
> À parcourir **après** la fiche, pour fixer les idées, puis pour réviser : devant chaque image, dis ce qu'elle montre avant de lire sa légende. Les figures repliées de la fiche (celles qui répondent à un exercice) restent dans la fiche.
>
> Un schéma ne donne jamais la réponse d'un exercice, d'un ✋ ni l'issue d'un 🔮 : ses nombres, quand il en a, sont ceux de la fiche, ou un exemple que la légende annonce comme choisi.

**Sections** : [5.1](#51--pourquoi-ce-chapitre-) · [5.2](#52--introduction--fonctions-courbes-et-surfaces) · [5.3](#53--la-dérivée-) · [5.4](#54--le-gradient-)

## 5.1 · Pourquoi ce chapitre ?

→ Dans la fiche : [5.1](01_fiche.md#51--pourquoi-ce-chapitre-)

![À gauche, une chaîne : les poids, le réseau, la loss, un seul nombre. À droite, une courbe en cuvette, la loss en fonction d'un poids, avec un point de départ, la pente en ce point et une flèche qui descend. Dessous, deux rôles : la rétropropagation calcule le gradient, la descente de gradient modifie les poids.](schemas/descendre.png)

*À regarder : courbe schématique, à une seule variable ; un vrai réseau en a des millions.*

## 5.2 · Introduction : fonctions, courbes et surfaces

→ Dans la fiche : [5.2](01_fiche.md#52--introduction--fonctions-courbes-et-surfaces)

![Quatre courbes qui enfreignent les règles : un saut, un point anguleux, deux valeurs pour un même x, une tangente verticale](figures/courbes_interdites.png)

*Figure de la fiche. Quatre courbes qui enfreignent les règles : un saut, un point anguleux, deux valeurs pour un même x, une tangente verticale.*

## 5.3 · La dérivée ⏩

→ Dans la fiche : [5.3](01_fiche.md#53--la-dérivée-)

![Extrema locaux et globaux d'une courbe, et zones d'influence des minima](figures/extrema.png)

*À regarder : chaque bande colorée réunit les points de départ qui descendent vers le même minimum ; une descente ne sort jamais de sa bande.*

![Les sécantes symétriques de exp se resserrent sur la tangente](figures/secantes.png)

*À regarder : à droite, pour un même* $h$*, la pente centrée (carrés) colle à la dérivée bien avant la pente avant (ronds).*

![Pas fixes dans le sens du signe contre descente de gradient](figures/pas_descente.png)

*À regarder : à gauche, un pas de longueur fixe finit par sauter d'un côté à l'autre du minimum sans jamais s'y poser ; à droite, le pas proportionnel à la pente rétrécit de lui-même.*

## 5.4 · Le gradient ⏩

→ Dans la fiche : [5.4](01_fiche.md#54--le-gradient-)

![Lignes de niveau, flèches du gradient et une descente sur une surface à deux bosses et deux creux](figures/carte_gradient.png)

*À regarder : les flèches coupent les lignes de niveau à angle droit et s'allongent là où les lignes se resserrent ; la descente, en orange, va contre elles, vers un creux.*

![Les quatre sortes de points critiques](figures/points_critiques.png)

*À regarder : le point orange est au même endroit sur les quatre surfaces, avec un gradient nul ; seule la forme autour décide : creux, sommet, plat, ou col qui monte dans une direction et descend dans l'autre (la selle).*

![Une descente de gradient sur la selle x² − y², lâchée un peu au-dessus de la crête : la coordonnée x est multipliée par 0,8 à chaque pas et s'écrase vers le col, la coordonnée y est multipliée par 1,2 et finit par dévaler ; à droite, les deux coordonnées pas à pas en échelle logarithmique](figures/anim_point_selle.gif)

*Regarde les deux droites du panneau de droite : pendant que x s'écrase (on croit converger), y grandit du même facteur à chaque pas, invisible d'abord, puis la bille dévale ; un gradient presque nul n'est pas un minimum. — [version fixe](figures/anim_point_selle.png) · [pas à pas](figures/anim_point_selle_pas.png) · à ton rythme dans le notebook (cellule 🎞️)*

![Descente de gradient dans la vallée de Rosenbrock](figures/rosenbrock.png)

*À regarder : à droite, f tombe de plus de 100 à environ 5 en quelques pas (la chute dans la vallée), puis il faut 3 000 pas pour la suivre vers (1, 1), sans l'atteindre.*

---

**Et maintenant ?** Les [📝 exercices](02_exercices.md), puis ta copie du notebook. ↩ Retour à la [📘 fiche](01_fiche.md).
