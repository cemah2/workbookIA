# 19 · Optimiseurs — fiche de schémas

[🏠 Accueil](../../README.md) · [📘 Fiche](01_fiche.md) · **🖼️ Schémas** · [📝 Exercices](02_exercices.md) · [💡 Indices](04_indices.md) · [✅ Solutions](05_solutions.md)

> **Le chapitre en images.** 11 images, section par section : les 7 figures et animations de la [fiche](01_fiche.md), et 4 schémas en plus.
>
> À parcourir **après** la fiche, pour fixer les idées, puis pour réviser : devant chaque image, dis ce qu'elle montre avant de lire sa légende. Les figures repliées de la fiche (celles qui répondent à un exercice) restent dans la fiche.
>
> Un schéma ne donne jamais la réponse d'un exercice, d'un ✋ ni l'issue d'un 🔮 : ses nombres, quand il en a, sont ceux de la fiche, ou un exemple que la légende annonce comme choisi.

**Sections** : [19.1](#191--pourquoi-ce-chapitre-) · [19.2](#192--lerreur-comme-géométrie) · [19.3](#193--ajuster-le-learning-rate) · [19.4](#194--les-stratégies-de-mise-à-jour) · [19.5](#195--les-variantes-de-la-descente-de-gradient-) · [19.6](#196--choisir-un-optimiseur-) · [19.7](#197--adamw-le-weight-decay-découplé) · [19.8](#198--warmup-et-décroissance-en-cosinus) · [19.9](#199--le-gradient-clipping)

## 19.1 · Pourquoi ce chapitre ?

→ Dans la fiche : [19.1](01_fiche.md#191--pourquoi-ce-chapitre-)

![À gauche, la ligne du chapitre 18 : w devient w moins eta fois g, avec un eta fixe et délicat à régler. Une flèche mène à trois idées du chapitre : une mémoire des gradients passés, le momentum ; un pas réglé pour chaque paramètre, les méthodes adaptatives ; un eta qui change au fil de l'entraînement, le planning. À droite, en PyTorch, l'optimiseur est un objet créé en une ligne.](schemas/remplacer.png)

*À regarder : schéma de principe : chaque optimiseur du chapitre est une autre façon de calculer le pas.*

## 19.2 · L'erreur comme géométrie

→ Dans la fiche : [19.2](01_fiche.md#192--lerreur-comme-géométrie)

![Trois paysages en courbes de niveau, avec les flèches de −gradient : une cuvette dont toutes les flèches convergent vers le minimum, une selle x² − y² où les flèches arrivent dans une direction et repartent dans l'autre, un plateau entre deux pentes où les flèches sont presque nulles](figures/paysages.png)

*À regarder : la longueur des flèches ; au centre de la selle et sur tout le plateau, elles disparaissent, et la descente avec elles.*

## 19.3 · Ajuster le learning rate

→ Dans la fiche : [19.3](01_fiche.md#193--ajuster-le-learning-rate)

![Trois plannings sur 120 pas, constant, par paliers et warmup puis cosinus, avec en dessous un poids qui descend une parabole avec des gradients bruités sous chacun : à pas constant il s'agite jusqu'au bout, par paliers il se calme marche après marche, avec le cosinus il démarre doucement et se pose](figures/anim_plannings.gif)

*Regarde la fin : seul un planning qui finit petit laisse le poids se poser malgré le bruit, et le warmup lui évite le grand saut du premier pas. — [version fixe](figures/anim_plannings.png) · [pas à pas](figures/anim_plannings_pas.png) · à ton rythme dans le notebook (cellule 🎞️)*

## 19.4 · Les stratégies de mise à jour

→ Dans la fiche : [19.4](01_fiche.md#194--les-stratégies-de-mise-à-jour)

![Une epoch sur 300 exemples découpée de trois façons : par batch, un seul bloc et 1 mise à jour ; en descente stochastique, 300 mises à jour ; par mini-batches de 32, dix blocs dont le dernier de 12 exemples, donc 10 mises à jour](figures/strategies_mise_a_jour.png)

*À regarder : chaque bloc se termine par une mise à jour. Les trois stratégies lisent les mêmes 300 exemples ; seul change le nombre de corrections qu'elles en tirent.*

## 19.5 · Les variantes de la descente de gradient ⏩

→ Dans la fiche : [19.5](01_fiche.md#195--les-variantes-de-la-descente-de-gradient-)

![Quatre billes partent du même point d'une vallée étroite (courbures 0,2 et 20) et font 60 pas : SGD zigzague d'un bord à l'autre et avance à peine le long du fond ; le momentum et Nesterov ondulent puis filent vers le minimum ; Adam part en diagonale, à pas réguliers, et dépasse un peu le fond ; à droite, la loss de chacune et les tampons du momentum et d'Adam](figures/anim_course_optimiseurs.gif)

*Regarde la bille bleue : chaque pas la renvoie de l'autre côté de la vallée, alors que la vitesse du momentum, faite de gradients qui s'annulent d'un bord à l'autre, ne garde que la composante le long du fond. — [version fixe](figures/anim_course_optimiseurs.png) · [pas à pas](figures/anim_course_optimiseurs_pas.png) · au ralenti dans le lecteur du notebook (cellule 🎞️)*

![À gauche, une suite bruitée de moyenne 1, sa moyenne mobile pour β = 0,8 et 0,95, qui partent de 0 et mettent du temps à rejoindre 1, et les mêmes divisées par 1 − β^t, qui sont au bon niveau dès le départ ; à droite, les poids (1 − β)β^k des valeurs passées selon leur âge, qui décroissent bien plus lentement pour β = 0,95](figures/moyenne_mobile.png)

*À regarder : les courbes pleines partent de 0 et rampent vers 1 ; divisées par* $1 - \beta^t$ *(tiretés), elles sont au bon niveau dès le premier pas.*

![Un poids reçoit un gradient qui alterne de signe pendant 12 pas, puis garde le même signe : les pas de SGD alternent ; la vitesse du momentum reste petite puis se remplit ; pour Adam, m̂ reste près de 0 puis monte vers 1 tandis que √v̂ reste à 1, et le pas d'Adam passe de presque rien à presque η](figures/anim_tampons.gif)

*Suis les jauges de droite : quand les signes alternent, la vitesse et* $\hat m$ *se vident ; quand ils s'accordent, elles se remplissent, et* $\sqrt{\hat v}$*, lui, ne voit que la taille. — [version fixe](figures/anim_tampons.png) · [pas à pas](figures/anim_tampons_pas.png) · à ton rythme dans le notebook (cellule 🎞️)*

## 19.6 · Choisir un optimiseur ⏩

→ Dans la fiche : [19.6](01_fiche.md#196--choisir-un-optimiseur-)

![Trois cartes. Un bon point de départ : Adam, ou AdamW. Sur certains problèmes, comme la vision, SGD avec momentum ou Nesterov généralise parfois mieux. Toujours : comparer, chacun bien réglé, sur la validation, par une recherche d'hyperparamètres. Dessous, le théorème No Free Lunch : pas de meilleur optimiseur partout, ce qui n'interdit pas des préférences fondées sur l'expérience.](schemas/choisir.png)

*À regarder : les conseils sont ceux de la §19.6 ; un classement publié dépend beaucoup de l'effort de réglage de chacun.*

## 19.7 · AdamW, le weight decay découplé

→ Dans la fiche : [19.7](01_fiche.md#197--adamw-le-weight-decay-découplé)

![Deux chaînes. En haut, la pénalité L2 dans Adam : lambda fois w est ajouté au gradient, puis Adam rééchelonne le tout, et le rétrécissement des poids dépend de l'historique des gradients. En bas, AdamW : le poids est d'abord multiplié par 1 moins eta lambda, puis le pas d'Adam est calculé sur le gradient seul.](schemas/adamw.png)

*À regarder : les deux coïncident avec SGD, pas avec Adam (Loshchilov et Hutter, 2019) ; AdamW prend weight_decay=1e-2 par défaut.*

## 19.8 · Warmup et décroissance en cosinus

→ Dans la fiche : [19.8](01_fiche.md#198--warmup-et-décroissance-en-cosinus)

![Une courbe du learning rate en fonction du pas d'entraînement. Il monte en ligne droite de 0 à eta max pendant les T_w premiers pas, le warmup. Puis il redescend en demi-arche de cosinus jusqu'à eta min : doucement au début, vite au milieu, doucement à la fin.](schemas/planning.png)

*À regarder : courbe schématique, sans valeurs : la §19.8 donne la formule et un exemple chiffré.*

## 19.9 · Le gradient clipping

→ Dans la fiche : [19.9](01_fiche.md#199--le-gradient-clipping)

![Trois gradients et leur version après clipping par la norme : deux, plus longs que le rayon c, sont ramenés sur le cercle en gardant leur direction ; le troisième, plus court, ne change pas](figures/clipping.png)

*À regarder : les flèches longues sont raccourcies jusqu'au cercle sans tourner ; la courte reste telle quelle.*

---

**Et maintenant ?** Les [📝 exercices](02_exercices.md), puis ta copie du notebook. ↩ Retour à la [📘 fiche](01_fiche.md).
