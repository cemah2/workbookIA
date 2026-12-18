# 16 · Réseaux feed-forward — fiche de schémas

[🏠 Accueil](../../README.md) · [📘 Fiche](01_fiche.md) · **🖼️ Schémas** · [📝 Exercices](02_exercices.md) · [💡 Indices](04_indices.md) · [✅ Solutions](05_solutions.md)

> **Le chapitre en images.** 6 images, section par section : les 4 figures et animations de la [fiche](01_fiche.md), et 2 schémas en plus.
>
> À parcourir **après** la fiche, pour fixer les idées, puis pour réviser : devant chaque image, dis ce qu'elle montre avant de lire sa légende. Les figures repliées de la fiche (celles qui répondent à un exercice) restent dans la fiche.
>
> Un schéma ne donne jamais la réponse d'un exercice, d'un ✋ ni l'issue d'un 🔮 : ses nombres, quand il en a, sont ceux de la fiche, ou un exemple que la légende annonce comme choisi.

**Sections** : [16.1](#161--pourquoi-ce-chapitre--) · [16.2](#162--les-graphes-de-réseaux-de-neurones-) · [16.3](#163--flux-synchrone-et-asynchrone) · [16.4](#164--les-poids-et-la-passe-avant-en-matrices-) · [16.5](#165--diagnostiquer-lévanouissement-et-lexplosion-des-activations)

## 16.1 · Pourquoi ce chapitre ? ⏩

→ Dans la fiche : [16.1](01_fiche.md#161--pourquoi-ce-chapitre--)

![Un réseau de quatre couches de neurones, de gauche à droite : la couche d'entrée, deux couches cachées, la couche de sortie. Chaque neurone d'une couche est relié à tous ceux de la suivante, aucun à ses voisins de couche. Une flèche sous le réseau indique le sens unique, des entrées vers les sorties. Des légendes rappellent que chaque couche transforme la représentation que lui donne la précédente.](schemas/couches.png)

*À regarder : schéma de principe ; un MLP se note par la liste de ses tailles, comme dans la fiche.*

## 16.2 · Les graphes de réseaux de neurones ⏩

→ Dans la fiche : [16.2](01_fiche.md#162--les-graphes-de-réseaux-de-neurones-)

![(a) Un MLP 3-4-4-2 : chaque neurone d'une couche est relié à tous ceux de la suivante, et chaque flèche porte un poids ; (b) un graphe orienté acyclique avec une connexion qui saute une couche, et l'ordre d'évaluation de ses nœuds (le plus petit nom prêt d'abord)](figures/graphes.png)

*À regarder : dans le panneau (b), chaque numéro vient après ceux de tous les parents du nœud, même par la connexion qui saute une couche.*

## 16.3 · Flux synchrone et asynchrone

→ Dans la fiche : [16.3](01_fiche.md#163--flux-synchrone-et-asynchrone)

![Un tableau à deux colonnes. Ce qui déclenche les envois : le battement d'une horloge commune, ou la fin du calcul de chaque nœud. Le rythme : une période réglée sur le nœud le plus lent, ou aucun rythme commun. Ce que lit un nœud : les valeurs du battement précédent, ou les plus récentes, d'âges différents. Exemples : un convoyeur qui avance par à-coups, ou un serveur web.](schemas/synchrone.png)

*À regarder : c'est le tableau de la §16.3, en raccourci.*

## 16.4 · Les poids et la passe avant en matrices ⏩

→ Dans la fiche : [16.4](01_fiche.md#164--les-poids-et-la-passe-avant-en-matrices-)

![Une couche dense sur un mini-batch de 4 exemples : la ligne 1 de X (bleu) rencontre chaque colonne de W (orange) et remplit une case de X @ W (1×2 + 2×1 = 4, puis 1 et −4), les 12 cases se remplissent, puis le vecteur b = (1, −2, 3), en jaune, est recopié sur chaque ligne et donne Z, de forme (4, 3)](figures/anim_passe_avant.gif)

*Suis la case qui s'allume : une ligne de X (un exemple) fois une colonne de W (un neurone) donne une case de Z, puis b descend sur chaque ligne sans changer la forme. — [version fixe](figures/anim_passe_avant.png) · [pas à pas](figures/anim_passe_avant_pas.png) · à ton rythme dans le notebook (cellule 🎞️)*

![La passe avant d'une couche dense : X de forme (n, n_in) multiplié par W de forme (n_in, n_out), plus le biais de forme (n_out,) recopié sur chaque ligne, donne Z de forme (n, n_out)](figures/passe_avant.png)

*À regarder : la dimension intérieure* $n_{in}$ *disparaît dans le produit ;* $n$ *vient de X,* $n_{out}$ *de W.*

## 16.5 · Diagnostiquer l'évanouissement et l'explosion des activations

→ Dans la fiche : [16.5](01_fiche.md#165--diagnostiquer-lévanouissement-et-lexplosion-des-activations)

![Écart-type des sorties de chaque couche d'un réseau linéaire de 30 couches de largeur 200, pour Var(w) = 0,8/n_in, 1/n_in et 1,25/n_in : les mesures suivent la formule √g^ℓ, et s'éloignent de 1 exponentiellement avec la profondeur, sauf pour g = 1](figures/variance_profondeur.png)

*À regarder : sur une échelle logarithmique, une exponentielle est une droite ; seule* $g = 1$ *reste à plat.*

---

**Et maintenant ?** Les [📝 exercices](02_exercices.md), puis ta copie du notebook. ↩ Retour à la [📘 fiche](01_fiche.md).
