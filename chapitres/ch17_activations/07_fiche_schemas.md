# 17 · Fonctions d'activation — fiche de schémas

[🏠 Accueil](../../README.md) · [📘 Fiche](01_fiche.md) · **🖼️ Schémas** · [📝 Exercices](02_exercices.md) · [💡 Indices](04_indices.md) · [✅ Solutions](05_solutions.md)

> **Le chapitre en images.** 11 images, section par section : les 6 figures et animations de la [fiche](01_fiche.md), et 5 schémas en plus.
>
> À parcourir **après** la fiche, pour fixer les idées, puis pour réviser : devant chaque image, dis ce qu'elle montre avant de lire sa légende. Les figures repliées de la fiche (celles qui répondent à un exercice) restent dans la fiche.
>
> Un schéma ne donne jamais la réponse d'un exercice, d'un ✋ ni l'issue d'un 🔮 : ses nombres, quand il en a, sont ceux de la fiche, ou un exemple que la légende annonce comme choisi.

**Sections** : [17.1](#171--pourquoi-ce-chapitre-) · [17.2](#172--ce-que-fait-une-fonction-dactivation-) · [17.4](#174--lescalier-et-les-marches-) · [17.5](#175--les-fonctions-linéaires-par-morceaux-) · [17.6](#176--les-fonctions-lisses-) · [17.7](#177--la-galerie-des-activations-) · [17.8](#178--la-softmax-) · [17.9](#179--calculer-sans-débordement) · [17.10](#1710--choisir-une-activation-et-tester-une-famille-de-fonctions)

## 17.1 · Pourquoi ce chapitre ?

→ Dans la fiche : [17.1](01_fiche.md#171--pourquoi-ce-chapitre-)

![Trois entrées x1, x2, x3, chacune multipliée par son poids, entrent dans une somme avec le biais : c'est la pré-activation z. Une boîte, la fonction d'activation f, transforme z en sortie a. La boîte f est mise en valeur : c'est le sujet du chapitre.](schemas/neurone.png)

*À regarder : schéma de principe : tout le chapitre porte sur la seconde boîte.*

## 17.2 · Ce que fait une fonction d'activation ⏩

→ Dans la fiche : [17.2](01_fiche.md#172--ce-que-fait-une-fonction-dactivation-)

![Un réseau 1-n-1 dont les neurones ReLU s'ajoutent un à un, de 1 à 6 : en bas, l'apport de chaque neurone, une demi-droite qui part de son coude ; en haut, la sortie, une ligne brisée dont chaque coude porte le numéro du neurone qui le crée, et en tirets les mêmes poids sans activation, toujours une droite](figures/anim_coudes.gif)

*Suis les numéros : chaque neurone ReLU ajouté plie la sortie à l'endroit où sa pré-activation change de signe, alors que les mêmes poids sans activation (tirets) ne donnent jamais qu'une droite. — [version fixe](figures/anim_coudes.png) · [pas à pas](figures/anim_coudes_pas.png) · à ton rythme dans le notebook (cellule 🎞️)*

## 17.4 · L'escalier et les marches ⏩

→ Dans la fiche : [17.4](01_fiche.md#174--lescalier-et-les-marches-)

![Trois cartes en chaîne. Une marche ou un escalier : une sortie constante par paliers. Sa pente : nulle sur chaque palier, indéfinie au saut. La conséquence : la descente de gradient ne reçoit aucune information pour corriger les poids. Dessous, ce qui sert quand même : la marche unité décide d'un label, une fois le réseau entraîné.](schemas/marches.png)

*À regarder : schéma de principe, sans courbe : les graphes de la galerie sont à tracer en 🎨 17.18.*

## 17.5 · Les fonctions linéaires par morceaux ⏩

→ Dans la fiche : [17.5](01_fiche.md#175--les-fonctions-linéaires-par-morceaux-)

![Quatre cartes. ReLU : 0 pour z négatif, z sinon. Leaky ReLU : une petite fraction de z pour z négatif. ReLU paramétrique : cette fraction est apprise, comme un poids. Maxout : le maximum de plusieurs sommes pondérées. Dessous, une note : toutes sont linéaires par morceaux, donc non linéaires dès que leurs morceaux ne forment pas une seule droite.](schemas/relu_famille.png)

*À regarder : ce sont les définitions de la §17.5 ; leurs graphes sont dans la carte du chapitre.*

## 17.6 · Les fonctions lisses ⏩

→ Dans la fiche : [17.6](01_fiche.md#176--les-fonctions-lisses-)

![Les fonctions lisses, à côté des fonctions qu'elles arrondissent : softplus et ReLU, ELU et ReLU décalée, sigmoïde et tanh, SiLU et GELU](figures/lisses.png)

*À regarder : chaque fonction lisse suit de près, loin de 0, la fonction anguleuse qu'elle arrondit ; tout se joue autour de 0.*

![Les pré-activations d'une couche sigmoïde s'élargissent, d'un écart-type de 0,3 à 7 : à gauche leur histogramme sous la sigmoïde, la zone où la pente est inférieure à 0,05 en rose ; à droite l'histogramme des pentes, qui glisse vers 0, avec la part des pentes sous 0,05, la pente moyenne et son produit sur dix couches](figures/anim_saturation.gif)

*Regarde l'histogramme des pentes : plus les pré-activations s'étalent, plus la masse tombe sous 0,05, et le produit sur dix couches tombe de 8 × 10⁻⁷ à 3 × 10⁻¹³. — [version fixe](figures/anim_saturation.png) · [pas à pas](figures/anim_saturation_pas.png) · à ton rythme dans le notebook (cellule 🎞️)*

## 17.7 · La galerie des activations ⏩

→ Dans la fiche : [17.7](01_fiche.md#177--la-galerie-des-activations-)

![Trois cartes, une par colonne du tableau de la galerie. Monotone : la sortie ne redescend jamais quand z augmente. Sature : la dérivée tend vers 0 quand z part vers l'infini, d'un côté ou des deux ; pour ReLU, elle est exactement nulle à gauche. Les valeurs : l'intervalle où tombe la sortie, borné ou non.](schemas/lire_galerie.png)

*À regarder : les réponses, activation par activation, sont dans le tableau de la §17.7 et la carte du chapitre.*

## 17.8 · La softmax ⏩

→ Dans la fiche : [17.8](01_fiche.md#178--la-softmax-)

![Quatre scores et leur softmax à trois températures : à T = 0,5 la distribution se concentre sur A, à T = 3 elle s'aplatit, et l'ordre des classes reste le même](figures/temperature.png)

*À regarder : les mêmes quatre scores ; seule la température change, et avec elle la hauteur des barres, jamais leur ordre.*

![À gauche, une softmax de trois classes avant et après qu'on augmente le premier logit : p₁ monte, p₂ et p₃ baissent, et les trois écarts somment à 0 ; à droite, la Jacobienne 3 × 3 pour p = (0,2 ; 0,3 ; 0,5), diagonale positive, le reste négatif, chaque ligne de somme nulle](figures/jacobienne.png)

*À regarder : un seul logit poussé fait bouger les trois barres ; dans la matrice, chaque ligne somme à 0 et la matrice est symétrique.*

## 17.9 · Calculer sans débordement

→ Dans la fiche : [17.9](01_fiche.md#179--calculer-sans-débordement)

![Quatre cartes. Ne prendre l'exponentielle que d'un nombre négatif ou nul, en choisissant la forme de la formule. Se méfier de np.where, qui calcule les deux branches partout avant de choisir. Soustraire le maximum avant la softmax, qui n'en change pas le résultat. Calculer les logarithmes directement, avec log_softmax. Dessous, un dernier principe : les dérivées se calculent en z, pas en a.](schemas/debordement.png)

*À regarder : ce sont les règles de la §17.9 ; un débordement ne lève pas d'erreur en NumPy, il rend inf ou nan.*

## 17.10 · Choisir une activation, et tester une famille de fonctions

→ Dans la fiche : [17.10](01_fiche.md#1710--choisir-une-activation-et-tester-une-famille-de-fonctions)

![Arbre de décision : quelle couche ? La dernière : quelle tâche ? régression, identité ; quantité positive, softplus ; binaire ou multi-étiquette, une sigmoïde par classe ; multi-classe, softmax, calculée dans la loss en PyTorch. Les autres : quel réseau ? MLP ou CNN, ReLU avec He, leaky ou ELU si des neurones meurent ; Transformer, GELU ou SwiGLU ; LSTM ou GRU, sigmoïde dans les portes et tanh pour l'état](figures/arbre_activations.png)

*À regarder : la première question sépare la sortie, où la tâche décide, des couches cachées, où le type de réseau décide ; l'arbre est repris dans `annexes/quel_modele_quand.md`.*

---

**Et maintenant ?** Les [📝 exercices](02_exercices.md), puis ta copie du notebook. ↩ Retour à la [📘 fiche](01_fiche.md).
