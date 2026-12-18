# 18 · Rétropropagation — fiche de schémas

[🏠 Accueil](../../README.md) · [📘 Fiche](01_fiche.md) · **🖼️ Schémas** · [📝 Exercices](02_exercices.md) · [💡 Indices](04_indices.md) · [✅ Solutions](05_solutions.md)

> **Le chapitre en images.** 13 images, section par section : les 5 figures et animations de la [fiche](01_fiche.md), et 8 schémas en plus.
>
> À parcourir **après** la fiche, pour fixer les idées, puis pour réviser : devant chaque image, dis ce qu'elle montre avant de lire sa légende. Les figures repliées de la fiche (celles qui répondent à un exercice) restent dans la fiche.
>
> Un schéma ne donne jamais la réponse d'un exercice, d'un ✋ ni l'issue d'un 🔮 : ses nombres, quand il en a, sont ceux de la fiche, ou un exemple que la légende annonce comme choisi.

**Sections** : [18.4](#184--sorties-des-neurones-et-erreur-du-réseau-) · [18.5](#185--un-réseau-minuscule-) · [18.6](#186--étape-1--les-deltas-des-neurones-de-sortie-) · [18.7](#187--étape-2--utiliser-les-deltas-pour-changer-les-poids-) · [18.8](#188--étape-3--les-deltas-des-autres-neurones-) · [18.9](#189--la-rétropropagation-en-action-) · [18.10](#1810--avec-les-fonctions-dactivation-) · [18.11](#1811--le-learning-rate-) · [18.12](#1812--discussion) · [18.13](#1813--les-losses-calculées-sur-les-logits) · [18.14](#1814--vérifier-un-gradient) · [18.15](#1815--un-micro-autograd)

## 18.4 · Sorties des neurones et erreur du réseau ⏩

→ Dans la fiche : [18.4](01_fiche.md#184--sorties-des-neurones-et-erreur-du-réseau-)

![Deux boîtes en chaîne. Étape 1, la rétropropagation proprement dite : un nombre, le delta, pour chaque neurone, calculé de la sortie vers l'entrée. Étape 2 : les deltas servent à changer les poids. Dessous, ce que mesure un delta : de combien la loss change quand la sortie du neurone change un peu.](schemas/deux_etapes.png)

*À regarder : schéma de principe : la §18.4 précise le sens et la taille de ce changement.*

## 18.5 · Un réseau minuscule ⏩

→ Dans la fiche : [18.5](01_fiche.md#185--un-réseau-minuscule-)

![Six neurones en trois colonnes : les entrées X et Y, les neurones cachés A et B, les sorties C et D. Chaque fil porte le nom de son poids : XA, XB, YA, YB, puis AC, AD, BC, BD. Dessous, les deux matrices de poids, une ligne par neurone de départ.](schemas/minuscule.png)

*À regarder : le réseau et les noms des poids sont ceux de la §18.5 ; ses valeurs sont dans les exercices.*

## 18.6 · Étape 1 : les deltas des neurones de sortie ⏩

→ Dans la fiche : [18.6](01_fiche.md#186--étape-1--les-deltas-des-neurones-de-sortie-)

![La cuvette de la loss quadratique pour le label (1 ; 0), vue de dessus : le point des deux sorties part de (−0,3 ; 0,6) et descend à petits pas vers le label ; à droite, la tranche à P2 actuel et sa tangente, redessinées à chaque pas, avec la pente δ₁ et le minimum de la tranche](figures/anim_cuvette.gif)

*Regarde la tranche de droite : à chaque pas elle change, sa pente (le delta) rapetisse, et son minimum n'est pas 0 tant que* $P_2$ *est faux. D'où les petits pas : chaque mouvement change les deltas. — [version fixe](figures/anim_cuvette.png) · [pas à pas](figures/anim_cuvette_pas.png) · à ton rythme dans le notebook (cellule 🎞️)*

## 18.7 · Étape 2 : utiliser les deltas pour changer les poids ⏩

→ Dans la fiche : [18.7](01_fiche.md#187--étape-2--utiliser-les-deltas-pour-changer-les-poids-)

![Deux neurones, A et C, reliés par le poids AC. A sort A_o ; C a le delta δ_C. Une boîte donne le gradient du poids : la dérivée de la loss par rapport à AC vaut A_o fois δ_C. Dessous, la mise à jour : on retire au poids le learning rate fois ce gradient.](schemas/gradient_poids.png)

*À regarder : la formule est celle de la §18.7, en général ∂L/∂w_ij = a_i · δ_j.*

## 18.8 · Étape 3 : les deltas des autres neurones ⏩

→ Dans la fiche : [18.8](01_fiche.md#188--étape-3--les-deltas-des-autres-neurones-)

![Le réseau X, Y vers A, B vers C, D : la passe avant allume les neurones en bleu (A = 1,5 ; B = 2 ; C = −0,25 ; D = 0,25), les deltas de sortie apparaissent en orange (−0,25 et −0,75), deux flèches orange remontent de C et D vers A puis vers B où leurs contributions s'additionnent (δA = 0,25 ; δB = −0,25), chaque fil s'épaissit selon son gradient, puis les huit poids bougent et la loss passe de 0,3125 à 0,0351](figures/anim_retropropagation.gif)

*Suis les flèches orange : chaque delta caché est la somme de ce qui revient par chaque chemin, et chaque fil reçoit (sortie de départ) × (delta d'arrivée). — [version fixe](figures/anim_retropropagation.png) · [pas à pas](figures/anim_retropropagation_pas.png) · à ton rythme dans le notebook (cellule 🎞️)*

## 18.9 · La rétropropagation en action ⏩

→ Dans la fiche : [18.9](01_fiche.md#189--la-rétropropagation-en-action-)

![Cinq couches côte à côte, de tailles 2, 2, 4, 3 et 2, comme le réseau de la §18.9. Des flèches orange numérotées remontent de la sortie vers l'entrée : 1, les deltas de la couche de sortie ; 2, ceux de la couche de 3 ; 3, ceux de la couche de 4 ; 4, ceux de la première couche cachée. Une flèche bleue, au-dessus, rappelle que la passe avant va dans l'autre sens.](schemas/ordre_retour.png)

*À regarder : le réseau 2 → 2 → 4 → 3 → 2 est celui de la §18.9 ; la couche d'entrée n'a pas de delta.*

## 18.10 · Avec les fonctions d'activation ⏩

→ Dans la fiche : [18.10](01_fiche.md#1810--avec-les-fonctions-dactivation-)

![Un neurone caché j au centre. À gauche, la passe avant lui apporte les sorties de la couche d'avant. À droite, la passe arrière lui apporte les deltas de la couche d'après, pondérés par les poids. Le neurone multiplie leur somme par la dérivée de son activation en z, f prime de z_j, pour obtenir son propre delta.](schemas/local.png)

*À regarder : la formule est celle de la §18.10 : δ_j = f′(z_j) · Σ w_jk · δ_k.*

## 18.11 · Le learning rate ⏩

→ Dans la fiche : [18.11](01_fiche.md#1811--le-learning-rate-)

![Une chaîne de trois boîtes : le gradient, une pente qui ne vaut que près du point ; multiplié par le learning rate η ; le pas réellement fait sur les poids. Dessous, deux rappels : η n'est pas une fraction bornée par 1, et un plateau, où le gradient est minuscule, ralentit l'entraînement sans qu'il soit fini.](schemas/lr_pas.png)

*À regarder : schéma de principe : l'expérience de la §18.11.1 montre les effets de η sur de vraies courbes.*

## 18.12 · Discussion

→ Dans la fiche : [18.12](01_fiche.md#1812--discussion)

![À gauche, le gradient qui arrive au logit d'une sortie sigmoïde dont le label vaut 1, avec la cross-entropy (σ(z) − y) et avec l'erreur quadratique ((σ(z) − y) σ′(z)) ; à droite, les pré-activations de trois neurones ReLU sur un même batch : vivant, presque éteint, mort](figures/sortie_saturee.png)

*À regarder : à gauche, plus la sortie se trompe (z très négatif), plus la cross-entropy pousse, alors que l'erreur quadratique s'éteint ; à droite, un neurone dont tout l'histogramme est à gauche de 0 ne reçoit plus rien.*

![Une couche dense pour n = 6 exemples, 4 entrées, 3 neurones, chaque bloc dessiné à l'échelle : à l'aller X (6, 4) @ W (4, 3) + b = Z (6, 3) ; au retour dW = Xᵀ (4, 6) @ Δ (6, 3), db = 1ᵀ @ Δ, dX = Δ @ Wᵀ (3, 4)](figures/formes_retropropagation.png)

*À regarder : chaque gradient a exactement la forme de son tableau (*$d\mathbf{W}$ *comme* $\mathbf{W}$, $d\mathbf{X}$ *comme* $\mathbf{X}$*), et la dimension commune d'un produit est toujours celle qui disparaît. Le produit matriciel lui-même s'anime au ch. 0B ([`anim_produit_matriciel.gif`](../ch00b_maths/figures/anim_produit_matriciel.gif)).*

## 18.13 · Les losses calculées sur les logits

→ Dans la fiche : [18.13](01_fiche.md#1813--les-losses-calculées-sur-les-logits)

![Trois cartes. L'erreur quadratique moyenne, pour une régression, de gradient deux sur m fois y chapeau moins y. La cross-entropy binaire sur le logit z, de gradient sigma de z moins y. La cross-entropy softmax sur K classes, de gradient p moins y. Dessous, la raison de travailler sur les logits : ne jamais calculer une probabilité puis son logarithme, qui peut valoir moins l'infini.](schemas/losses_logits.png)

*À regarder : les gradients sont ceux de la §18.13 ; ∂ 18.8 démontre celui de la softmax.*

## 18.14 · Vérifier un gradient

→ Dans la fiche : [18.14](01_fiche.md#1814--vérifier-un-gradient)

![À gauche, on évalue la loss en w plus epsilon et en w moins epsilon, on fait la différence divisée par deux epsilon : c'est le gradient numérique. À droite, le gradient analytique de la rétropropagation. Au centre, l'erreur relative compare les deux. Une échelle donne les ordres de grandeur en float64 : sous 10 puissance moins 7, le gradient est juste ; au-dessus de 10 puissance moins 3, il y a presque sûrement un bug.](schemas/verifier.png)

*À regarder : les seuils sont ceux de la §18.14, en float64 avec ε = 10⁻⁶.*

## 18.15 · Un micro-autograd

→ Dans la fiche : [18.15](01_fiche.md#1815--un-micro-autograd)

![Le graphe de calcul de f = (a × b + c) × a pour a = 3, b = −1, c = 4 : les valeurs se remplissent de gauche à droite (d = −3, e = 1, f = 3), puis f, e et d, dans l'ordre topologique inverse, envoient leur gradient à leurs parents ; a reçoit +1 puis −3, soit −2](figures/anim_graphe_calcul.gif)

*Suis le nœud `a` : il reçoit deux contributions, l'une de `f`, l'autre de `d`, et son gradient est leur somme. Chaque image a sa ligne de code en bas. — [version fixe](figures/anim_graphe_calcul.png) · [pas à pas](figures/anim_graphe_calcul_pas.png) · à ton rythme dans le notebook (cellule 🎞️)*

---

**Et maintenant ?** Les [📝 exercices](02_exercices.md), puis ta copie du notebook. ↩ Retour à la [📘 fiche](01_fiche.md).
