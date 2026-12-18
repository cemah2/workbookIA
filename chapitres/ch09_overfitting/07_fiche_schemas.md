# 9 · Overfitting et underfitting — fiche de schémas

[🏠 Accueil](../../README.md) · [📘 Fiche](01_fiche.md) · **🖼️ Schémas** · [📝 Exercices](02_exercices.md) · [💡 Indices](04_indices.md) · [✅ Solutions](05_solutions.md)

> **Le chapitre en images.** 10 images, section par section : les 8 figures et animations de la [fiche](01_fiche.md), et 2 schémas en plus.
>
> À parcourir **après** la fiche, pour fixer les idées, puis pour réviser : devant chaque image, dis ce qu'elle montre avant de lire sa légende. Les figures repliées de la fiche (celles qui répondent à un exercice) restent dans la fiche.
>
> Un schéma ne donne jamais la réponse d'un exercice, d'un ✋ ni l'issue d'un 🔮 : ses nombres, quand il en a, sont ceux de la fiche, ou un exemple que la légende annonce comme choisi.

**Sections** : [9.1](#91--pourquoi-ce-chapitre-) · [9.2](#92--overfitting-et-underfitting-) · [9.3](#93--reconnaître-loverfitting-) · [9.4](#94--learly-stopping-) · [9.5](#95--la-régularisation-) · [9.6](#96--biais-et-variance-) · [9.7](#97--ajuster-une-droite-avec-la-règle-de-bayes)

## 9.1 · Pourquoi ce chapitre ?

→ Dans la fiche : [9.1](01_fiche.md#91--pourquoi-ce-chapitre-)

![Trois cartes. L'underfitting : le modèle n'a pas retenu assez de la structure des données. Le bon réglage : la structure, sans les accidents. L'overfitting : le modèle a retenu, en plus de la structure, les accidents propres à son échantillon. Dessous, ce que le chapitre apporte : le vocabulaire, biais, variance, capacité, régularisation, et les gestes, courbes d'erreur, early stopping, choix de lambda par validation croisée.](schemas/deux_echecs.png)

*À regarder : c'est le plan du chapitre : la §9.2 montre les deux échecs sur des courbes.*

## 9.2 · Overfitting et underfitting ⏩

→ Dans la fiche : [9.2](01_fiche.md#92--overfitting-et-underfitting-)

![L'arbre de diagnostic en trois questions : d'abord, les données et le protocole sont-ils sains ? Sinon, les réparer. Puis, l'erreur d'entraînement est-elle haute face à une référence ? Si oui, underfitting. Sinon, l'écart avec la validation est-il grand ? Si oui, overfitting ; sinon, bon compromis](figures/arbre_diagnostic.png)

*À regarder : la première question n'est pas un score ; une fuite ou des labels faux faussent tous les chiffres qui suivent.*

## 9.3 · Reconnaître l'overfitting ⏩

→ Dans la fiche : [9.3](01_fiche.md#93--reconnaître-loverfitting-)

![Cross-entropy d'entraînement et de validation au fil des epochs : la validation est la meilleure à l'epoch 36, puis remonte](figures/courbes_erreur.png)

*À regarder : après l'epoch 36, les deux courbes divergent ; chaque epoch de plus n'ajoute que de l'overfitting.*

![Courbes d'apprentissage d'une droite et d'un polynôme de degré 9 sur les mêmes données : la droite plafonne haut, le polynôme se rapproche du bruit quand n grandit](figures/apprentissage.png)

*À regarder : à gauche, les deux courbes collées très au-dessus de la ligne du bruit ; à droite, l'écart qui se referme.*

## 9.4 · L'early stopping ⏩

→ Dans la fiche : [9.4](01_fiche.md#94--learly-stopping-)

![Les courbes d'entraînement et de validation se tracent epoch par epoch ; un repère se pose sur la meilleure validation, une jauge de patience de 20 cases se remplit, l'arrêt tombe à l'epoch 56 et les poids de l'epoch 36 sont gardés, marqués d'un cadenas ; en pointillés, ce qui se serait passé jusqu'à l'epoch 150](figures/anim_early_stopping.gif)

*Regarde la jauge : elle se vide à chaque nouveau record de la validation et se remplit ensuite ; quand elle est pleine, on s'arrête et l'on revient aux poids du record, pas à ceux de l'arrêt. — [version fixe](figures/anim_early_stopping.png) · [pas à pas](figures/anim_early_stopping_pas.png) · à ton rythme dans le notebook (cellule 🎞️)*

## 9.5 · La régularisation ⏩

→ Dans la fiche : [9.5](01_fiche.md#95--la-régularisation-)

![Pénalités L1 et L2 : en dimension 1, L2 rétrécit le poids et L1 le seuille ; en dimension 2, la solution sous contrainte L1 tombe sur un coin du losange, où une coordonnée est nulle](figures/l1_l2.png)

*À regarder : en (a), la bande orange où L1 rend exactement 0 ; en (b), le point L1 posé sur un coin du losange, sur un axe.*

## 9.6 · Biais et variance ⏩

→ Dans la fiche : [9.6](01_fiche.md#96--biais-et-variance-)

![Deux panneaux, une forte et une minuscule pénalité sur des polynômes de degré 9 : à chaque image un nouveau jeu de 20 points bruités d'un sinus apparaît en gris et sa courbe ajustée rejoint le faisceau orange ; à la fin, le modèle moyen en bleu face à la courbe idéale en pointillés, avec le biais² et la variance sous chaque panneau](figures/anim_beaucoup_datasets.gif)

*Regarde les deux faisceaux : à gauche, serré mais loin de la courbe idéale (du biais) ; à droite, large mais centré sur elle (de la variance). — [version fixe](figures/anim_beaucoup_datasets.png) · [pas à pas](figures/anim_beaucoup_datasets_pas.png) · à ton rythme dans le notebook (cellule 🎞️)*

![Deux familles de polynômes de degré 9 sur un sinus (25 courbes dessinées sur 200), avec une forte et une minuscule pénalité, et le biais², la variance et l'erreur totale en fonction de la pénalité](figures/biais_variance.png)

*À regarder : en (c), le biais² qui monte avec la pénalité, la variance qui descend, et leur somme plus le bruit qui dessine un U.*

![Schéma de la double descente : l'erreur de test en U, un pic au seuil d'interpolation, puis une seconde descente](figures/double_descente.png)

*À regarder : le pic au seuil d'interpolation, là où l'erreur d'entraînement touche zéro ; c'est un schéma, pas une mesure (la mesure, c'est 9.30).*

## 9.7 · Ajuster une droite avec la règle de Bayes

→ Dans la fiche : [9.7](01_fiche.md#97--ajuster-une-droite-avec-la-règle-de-bayes)

![Une chaîne : un prior sur les droites, centré sur la droite horizontale ; multiplié par la vraisemblance d'un premier point, qui favorise les droites passant près de lui ; il donne un posterior. Une flèche ramène ce posterior à la place du prior pour le point suivant. Une note : chaque droite est un point du plan pente, ordonnée à l'origine.](schemas/bayes_droite.png)

*À regarder : schéma de principe en boîtes : la section facultative le dessine sur une grille de pentes et d'ordonnées.*

---

**Et maintenant ?** Les [📝 exercices](02_exercices.md), puis ta copie du notebook. ↩ Retour à la [📘 fiche](01_fiche.md).
