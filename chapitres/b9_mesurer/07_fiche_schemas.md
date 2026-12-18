# B9 · Mesurer sans se mentir : statistiques de l'évaluation — fiche de schémas

[🏠 Accueil](../../README.md) · [📘 Fiche](01_fiche.md) · **🖼️ Schémas** · [📝 Exercices](02_exercices.md) · [💡 Indices](04_indices.md) · [✅ Solutions](05_solutions.md)

> **Le chapitre en images.** 7 images, section par section : les 6 figures et animations de la [fiche](01_fiche.md), et 1 schémas en plus.
>
> À parcourir **après** la fiche, pour fixer les idées, puis pour réviser : devant chaque image, dis ce qu'elle montre avant de lire sa légende. Les figures repliées de la fiche (celles qui répondent à un exercice) restent dans la fiche.
>
> Un schéma ne donne jamais la réponse d'un exercice, d'un ✋ ni l'issue d'un 🔮 : ses nombres, quand il en a, sont ceux de la fiche, ou un exemple que la légende annonce comme choisi.

**Sections** : [209.1](#2091--une-métrique-est-une-variable-aléatoire--graines-découpages-taille-du-test-erreur-standard-) · [209.2](#2092--intervalles-par-bootstrap--une-métrique-quelconque-puis-la-différence-appariée-de-deux-modèles-) · [209.3](#2093--tests--permutation-mcnemar-t-apparié-sur-des-folds-et-pourquoi-les-folds-ne-sont-pas-indépendants-) · [209.4](#2094--puissance--combien-dexemples-pour-voir-un-écart-donné-) · [209.5](#2095--le-ab-test-en-ligne--hypothèse-taille-durée-arrêt-prématuré-métrique-de-garde-) · [209.6](#2096--les-pièges--le-jeu-qui-a-servi-à-choisir-le-meilleur-de-vingt-la-fuite-le-benchmark-le-p-hacking-) · [209.7](#2097--rapporter-un-résultat--tableau-avec-intervalles-graines-protocole-fiche-modèle-)

## 209.1 · Une métrique est une variable aléatoire : graines, découpages, taille du test, erreur standard ⏩

→ Dans la fiche : [209.1](01_fiche.md#2091--une-métrique-est-une-variable-aléatoire--graines-découpages-taille-du-test-erreur-standard-)

![L'intervalle bootstrap d'une accuracy vraie de 0,75, mesurée sur des tests de 40 à 10 240 exemples : le nuage des 1 000 accuracies rééchantillonnées se contracte autour de la vraie valeur, et sa largeur suit la courbe 2 × 1,96 × √(p(1 − p)/n), qui baisse de moitié chaque fois que n est multiplié par quatre](figures/anim_intervalle.gif)

*Regarde le nuage bleu se resserrer et les points orange suivre la courbe tiretée : quatre fois plus d'exemples, un intervalle deux fois plus étroit. — [version fixe](figures/anim_intervalle.png) · [pas à pas](figures/anim_intervalle_pas.png) · à ton rythme dans le notebook (cellule 🎞️)*

## 209.2 · Intervalles par bootstrap : une métrique quelconque, puis la différence appariée de deux modèles ⏩

→ Dans la fiche : [209.2](01_fiche.md#2092--intervalles-par-bootstrap--une-métrique-quelconque-puis-la-différence-appariée-de-deux-modèles-)

![Deux panneaux : à gauche, les intervalles du F1 de deux modèles, qui se chevauchent largement ; à droite, l'intervalle apparié de leur différence, tout entier à droite de 0](figures/anki_intervalles.png)

*À regarder : les deux barres bleues se chevauchent, la barre orange de la différence ne touche pas 0 (un F1 inventé pour la figure).*

## 209.3 · Tests : permutation, McNemar, t apparié sur des folds et pourquoi les folds ne sont pas indépendants ⏩

→ Dans la fiche : [209.3](01_fiche.md#2093--tests--permutation-mcnemar-t-apparié-sur-des-folds-et-pourquoi-les-folds-ne-sont-pas-indépendants-)

![Une validation croisée à 5 folds : les cinq jeux de test, en orange, sont disjoints, mais deux jeux d'entraînement quelconques, en bleu, partagent les trois quarts de leurs exemples](figures/folds.png)

*À regarder : les cases bleues de deux lignes quelconques se recouvrent presque entièrement ; les scores des tours ne sont pas des tirages indépendants.*

## 209.4 · Puissance : combien d'exemples pour voir un écart donné ⏩

→ Dans la fiche : [209.4](01_fiche.md#2094--puissance--combien-dexemples-pour-voir-un-écart-donné-)

![Trois courbes de puissance d'un test bilatéral à 5 % pour une accuracy de 0,70 : un écart vrai de 4 points est vu avec 80 % de chances vers 2 000 exemples par groupe, 2 points vers 8 000, 1 point vers 33 000](figures/puissance.png)

*À regarder : chaque fois que l'écart vrai est divisé par deux, la courbe se décale d'un facteur quatre vers la droite.*

## 209.5 · Le A/B test en ligne : hypothèse, taille, durée, arrêt prématuré, métrique de garde ⏩

→ Dans la fiche : [209.5](01_fiche.md#2095--le-ab-test-en-ligne--hypothèse-taille-durée-arrêt-prématuré-métrique-de-garde-)

![Un A/B test de gauche à droite : le plan écrit avant de lancer, 40 utilisateurs répartis au hasard entre A et B, deux semaines entières, une seule analyse à la date fixée, puis la décision sur la métrique principale et les métriques de garde](figures/ab_test.png)

*À regarder : le trait pointillé. Tout ce qui est à sa gauche se décide avant de voir un résultat ; la décision, à droite, pose deux questions et pas une.*

## 209.6 · Les pièges : le jeu qui a servi à choisir, le meilleur de vingt, la fuite, le benchmark, le p-hacking ⏩

→ Dans la fiche : [209.6](01_fiche.md#2096--les-pièges--le-jeu-qui-a-servi-à-choisir-le-meilleur-de-vingt-la-fuite-le-benchmark-le-p-hacking-)

![Vingt modèles de même valeur vraie (0,593), notés sur 250 exemples de validation, apparaissent un à un ; le meilleur, à 0,636, est repéré en orange ; revu sur 20 000 exemples neufs, il retombe à 0,586, au niveau des autres](figures/anim_vingt_modeles.gif)

*Regarde la barre orange du meilleur monter au-dessus de la ligne tiretée, puis sa version hachurée, sur des exemples neufs, retomber sur la valeur commune. — [version fixe](figures/anim_vingt_modeles.png) · [pas à pas](figures/anim_vingt_modeles_pas.png) · à ton rythme dans le notebook (cellule 🎞️)*

## 209.7 · Rapporter un résultat : tableau avec intervalles, graines, protocole, fiche modèle ⏩

→ Dans la fiche : [209.7](01_fiche.md#2097--rapporter-un-résultat--tableau-avec-intervalles-graines-protocole-fiche-modèle-)

![Un tableau à remplir, sans nombres : des lignes accuracy avec son intervalle à 95 %, AUC avec son intervalle, et plusieurs graines en moyenne et écart-type ; des colonnes modèle, baseline et différence appariée. Dessous, le gabarit de la phrase : A bat B de tant de points, intervalle, méthode, taille du test.](schemas/tableau.png)

*À regarder : un gabarit vide : les nombres viennent de tes mesures.*

---

**Et maintenant ?** Les [📝 exercices](02_exercices.md), puis ta copie du notebook. ↩ Retour à la [📘 fiche](01_fiche.md).
