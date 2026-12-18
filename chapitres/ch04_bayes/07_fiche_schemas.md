# 4 · Règle de Bayes — fiche de schémas

[🏠 Accueil](../../README.md) · [📘 Fiche](01_fiche.md) · **🖼️ Schémas** · [📝 Exercices](02_exercices.md) · [💡 Indices](04_indices.md) · [✅ Solutions](05_solutions.md)

> **Le chapitre en images.** 8 images, section par section : les 6 figures et animations de la [fiche](01_fiche.md), et 2 schémas en plus.
>
> À parcourir **après** la fiche, pour fixer les idées, puis pour réviser : devant chaque image, dis ce qu'elle montre avant de lire sa légende. Les figures repliées de la fiche (celles qui répondent à un exercice) restent dans la fiche.
>
> Un schéma ne donne jamais la réponse d'un exercice, d'un ✋ ni l'issue d'un 🔮 : ses nombres, quand il en a, sont ceux de la fiche, ou un exemple que la légende annonce comme choisi.

**Sections** : [4.1](#41--pourquoi-ce-chapitre-) · [4.2](#42--fréquentiste-et-bayésien--deux-façons-de-penser-les-probabilités) · [4.3](#43--lancer-des-pièces) · [4.4](#44--cette-pièce-est-elle-équilibrée--) · [4.5](#45--le-dépistage--bayes-et-la-matrice-de-confusion-) · [4.6](#46--répéter-la-règle-de-bayes-) · [4.7](#47--plusieurs-hypothèses-)

## 4.1 · Pourquoi ce chapitre ?

→ Dans la fiche : [4.1](01_fiche.md#41--pourquoi-ce-chapitre-)

![Une boucle de trois boîtes : ce que l'on croit avant, le prior ; des données qui arrivent ; ce que l'on croit après, le posterior. Une flèche ramène le posterior à la place du prior, pour les données suivantes.](schemas/mise_a_jour.png)

*À regarder : schéma de principe : le posterior d'aujourd'hui est le prior de demain.*

## 4.2 · Fréquentiste et bayésien : deux façons de penser les probabilités

→ Dans la fiche : [4.2](01_fiche.md#42--fréquentiste-et-bayésien--deux-façons-de-penser-les-probabilités)

![À gauche, 25 expériences simulées de 50 lancers d'une pièce de biais 0,6 et leurs intervalles de confiance à 95 % : 23 contiennent le vrai biais, 2 le manquent ; à droite, pour la première expérience seule, 30 faces sur 50, la courbe de certitude sur le biais et son intervalle de 0,46 à 0,72](figures/frequentiste_bayesien.png)

*À regarder : à gauche, le trait vertical ne bouge pas et ce sont les intervalles qui changent d'une expérience à l'autre ; à droite, il n'y a qu'une expérience, et c'est la certitude sur le biais qui s'étale. Données simulées.*

## 4.3 · Lancer des pièces

→ Dans la fiche : [4.3](01_fiche.md#43--lancer-des-pièces)

![En haut, une pièce de biais thêta, la probabilité de tomber sur face ; chaque lancer suit une loi de Bernoulli. En bas, deux cartes. L'estimation fréquentiste : une seule valeur, la proportion de faces h sur n, qui fluctue au début puis se stabilise. L'approche bayésienne : une distribution sur thêta tout entière, mise à jour après chaque lancer.](schemas/piece.png)

*À regarder : schéma de principe : le chapitre passe d'une valeur à une distribution pour le même paramètre.*

## 4.4 · Cette pièce est-elle équilibrée ? ⏩

→ Dans la fiche : [4.4](01_fiche.md#44--cette-pièce-est-elle-équilibrée--)

![Le mur peint, animé : le mur est partagé en deux selon le prior, chaque moitié est découpée en face et pile selon le biais de la pièce ; le lancer donne face, les zones pile sont grisées, les zones restantes s'étirent pour remplir le mur ; au deuxième puis au troisième lancer, la zone de la pièce truquée envahit le mur](figures/anim_mur_bayes.gif)

*Regarde les deux gestes qui se répètent : on **exclut** les zones incompatibles avec l'observation, puis on **renormalise** (les zones restantes s'étirent jusqu'à remplir le mur) ; le mur obtenu est le prior du lancer suivant. — [version fixe](figures/anim_mur_bayes.png) · [pas à pas](figures/anim_mur_bayes_pas.png) · à ton rythme dans le notebook (cellule 🎞️)*

## 4.5 · Le dépistage : Bayes et la matrice de confusion ⏩

→ Dans la fiche : [4.5](01_fiche.md#45--le-dépistage--bayes-et-la-matrice-de-confusion-)

![Un arbre d'effectifs : 10 000 personnes se séparent en 200 malades et 9 800 saines ; les malades en 180 positifs et 20 négatifs, les saines en 490 positives et 9 310 négatives ; un cadre entoure les 670 positifs, dont 180 malades seulement](figures/depistage_10000.png)

*À regarder : le cadre des positifs mélange deux origines ; la règle de Bayes ne fait que compter la part des malades dedans, et cette part dépend du nombre de malades au départ.*

## 4.6 · Répéter la règle de Bayes ⏩

→ Dans la fiche : [4.6](01_fiche.md#46--répéter-la-règle-de-bayes-)

![Probabilité de chaque pièce après chacun de 40 lancers](figures/barres_lancers.png)

*Figure de la fiche. Probabilité de chaque pièce après chacun de 40 lancers.*

## 4.7 · Plusieurs hypothèses ⏩

→ Dans la fiche : [4.7](01_fiche.md#47--plusieurs-hypothèses-)

![Cinq hypothèses sur le biais : la probabilité de chacune au fil des lancers](figures/cinq_hypotheses.png)

*Figure de la fiche. Cinq hypothèses sur le biais : la probabilité de chacune au fil des lancers.*

![500 hypothèses : le posterior se resserre comme 1/√n](figures/concentration.png)

*À regarder : à droite, en échelle log, la largeur du posterior suit la droite en 1/√n : de 10 à 1 000 lancers (× 100), elle n'est divisée que par 10.*

---

**Et maintenant ?** Les [📝 exercices](02_exercices.md), puis ta copie du notebook. ↩ Retour à la [📘 fiche](01_fiche.md).
