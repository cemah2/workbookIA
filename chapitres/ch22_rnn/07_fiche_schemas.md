# 22 · Réseaux récurrents (RNN, LSTM, GRU) — fiche de schémas

[🏠 Accueil](../../README.md) · [📘 Fiche](01_fiche.md) · **🖼️ Schémas** · [📝 Exercices](02_exercices.md) · [💡 Indices](04_indices.md) · [✅ Solutions](05_solutions.md)

> **Le chapitre en images.** 12 images, section par section : les 9 figures et animations de la [fiche](01_fiche.md), et 3 schémas en plus.
>
> À parcourir **après** la fiche, pour fixer les idées, puis pour réviser : devant chaque image, dis ce qu'elle montre avant de lire sa légende. Les figures repliées de la fiche (celles qui répondent à un exercice) restent dans la fiche.
>
> Un schéma ne donne jamais la réponse d'un exercice, d'un ✋ ni l'issue d'un 🔮 : ses nombres, quand il en a, sont ceux de la fiche, ou un exemple que la légende annonce comme choisi.

**Sections** : [22.1](#221--pourquoi-ce-chapitre-) · [22.2](#222--introduction--des-fenêtres-pour-une-couche-dense-) · [22.3](#223--létat-) · [22.4](#224--la-structure-dune-cellule-rnn-) · [22.5](#225--organiser-les-entrées-) · [22.6](#226--entraîner-un-rnn-) · [22.7](#227--lstm-et-gru) · [22.8](#228--les-structures-de-rnn) · [22.9](#229--un-exemple--générer-du-holmes-caractère-par-caractère-) · [22.10](#2210--prévoir-une-série-temporelle) · [22.11](#2211--après-les-rnn--transformers-et-modèles-à-espace-détats)

## 22.1 · Pourquoi ce chapitre ?

→ Dans la fiche : [22.1](01_fiche.md#221--pourquoi-ce-chapitre-)

![Une phrase : Marie a fini son rapport ; elle l'envoie. Une flèche relie le pronom elle au prénom Marie, nommé plus tôt. Dessous, quatre cartes de séquences lues une valeur à la fois : la consommation d'électricité, les vibrations d'une machine, le bruit d'un micro, le mot suivant proposé par un clavier.](schemas/sequences.png)

*À regarder : phrase choisie pour l'image ; les quatre séquences sont celles de l'encadré « En entreprise » de la §22.1.*

## 22.2 · Introduction : des fenêtres pour une couche dense ⏩

→ Dans la fiche : [22.2](01_fiche.md#222--introduction--des-fenêtres-pour-une-couche-dense-)

![Une série coupée en fenêtres de 3 valeurs, et la cible de chacune, 2 pas après la fin de sa fenêtre](figures/fenetres.png)

*À regarder : la dernière ligne ; sa cible tombe sur la dernière valeur de la série, une fenêtre de plus n'aurait pas de cible.*

## 22.3 · L'état ⏩

→ Dans la fiche : [22.3](01_fiche.md#223--létat-)

![Une chaîne de trois cellules identiques, dépliées dans le temps. Chaque cellule reçoit une entrée x_t et l'état précédent h_t moins 1, et écrit le nouvel état h_t, qui passe à la cellule suivante. Une note : la même règle, avec les mêmes poids, sert à chaque pas ; la même entrée n'a pas le même effet si le carnet a changé.](schemas/etat.png)

*À regarder : c'est l'image du comptable de la §22.3, sans ses montants.*

## 22.4 · La structure d'une cellule RNN ⏩

→ Dans la fiche : [22.4](01_fiche.md#224--la-structure-dune-cellule-rnn-)

![Une cellule h_t = tanh(0,7 x_t + 0,3 h_t−1) déroulée sur trois pas : les entrées 1, 1, −1 donnent h3 = −0,45 ; les mêmes valeurs dans l'ordre −1, 1, 1 donnent h3 = 0,69](figures/anim_cellule_scalaire.gif)

*Suis l'état vert d'une case à l'autre : chaque pas réutilise le précédent, la formule se remplit de ses nombres ; puis les mêmes trois valeurs dans un autre ordre donnent un autre état final. — [version fixe](figures/anim_cellule_scalaire.png) · [pas à pas](figures/anim_cellule_scalaire_pas.png) · à ton rythme dans le notebook (cellule 🎞️)*

## 22.5 · Organiser les entrées ⏩

→ Dans la fiche : [22.5](01_fiche.md#225--organiser-les-entrées-)

![Deux séquences de trois pas en (N, T, D) ; permute(1, 0, 2) donne une ligne par pas où chaque séquence garde sa couleur ; reshape(3, 2, D) mélange les pas des deux séquences](figures/permute_reshape.png)

*À regarder : la colonne de droite ; sa ligne [1] contient le dernier pas de la séquence 0 et le premier de la séquence 1, un « pas de temps » qui n'existe pas. Le même piège, animé : [le GIF du ch. 23](../ch23_pytorch_1/figures/anim_reshape_permute.gif) (§23.5.1).*

## 22.6 · Entraîner un RNN ⏩

→ Dans la fiche : [22.6](01_fiche.md#226--entraîner-un-rnn-)

![Un RNN déroulé sur 20 pas ; le gradient remonte depuis le pas 20, multiplié à chaque pas : par 0,7 il tombe à 10⁻³ au pas 1, par 1,2 il monte à 32, par une porte d'oubli de 0,95 il garde 0,38](figures/anim_gradient_fond.gif)

*Regarde les trois rangées remonter ensemble : les barres bleues fondent, les orange crèvent le plafond, les vertes du LSTM descendent à peine. — [version fixe](figures/anim_gradient_fond.png) · [pas à pas](figures/anim_gradient_fond_pas.png) · à ton rythme dans le notebook (cellule 🎞️)*

## 22.7 · LSTM et GRU

→ Dans la fiche : [22.7](01_fiche.md#227--lstm-et-gru)

![La cellule LSTM en quatre plans : la mémoire, un tube dont l'épaisseur est la valeur (2,5), passe la porte f = 0,3 (0,75), reçoit le candidat g = 0,8 dosé par la porte i = 0,9 (1,47), puis la porte o = 0,5 laisse sortir h = 0,45](figures/anim_lstm_portes.gif)

*Regarde l'épaisseur du tube vert : la porte f l'amincit, l'apport orange de i × g l'épaissit, et seule la porte o touche à la sortie ; sur le tube, rien d'autre qu'un × et un +. — [version fixe](figures/anim_lstm_portes.png) · [pas à pas](figures/anim_lstm_portes_pas.png) · à ton rythme dans le notebook (cellule 🎞️)*

![Le LSTM et le GRU côte à côte, mêmes couleurs : le LSTM a un tube de mémoire et trois portes f, i, o ; le GRU n'a pas de tube et deux portes, z et r](figures/lstm_gru.png)

*À regarder : la porte z du GRU est à la place de la porte f du LSTM ; avec z ≈ 1, l'état passe tel quel, comme la mémoire d'un LSTM dont la porte d'oubli reste ouverte.*

## 22.8 · Les structures de RNN

→ Dans la fiche : [22.8](01_fiche.md#228--les-structures-de-rnn)

![Cinq structures : one-to-one, one-to-many, many-to-one, many-to-many décalé et synchronisé](figures/structures.png)

*À regarder : où sont les cases orange, les sorties ; sous chacune, ce que la cellule a déjà lu au moment de répondre.*

## 22.9 · Un exemple : générer du Holmes caractère par caractère ⏩

→ Dans la fiche : [22.9](01_fiche.md#229--un-exemple--générer-du-holmes-caractère-par-caractère-)

![La distribution d'une softmax pour quatre températures](figures/temperature.png)

*À regarder : la barre de « e » ; elle écrase les autres à T = 0,25 et les rejoint presque à T = 2 ; l'ordre des barres, lui, ne change jamais (la manipulation avant 22.20 le fait bouger).*

## 22.10 · Prévoir une série temporelle

→ Dans la fiche : [22.10](01_fiche.md#2210--prévoir-une-série-temporelle)

![Une frise entraînement, validation, test et trois fenêtres : une fenêtre d'entraînement entière avant la validation (permise), une fenêtre de test dont l'entrée lit la fin de la validation (permise), une fenêtre d'entraînement dont la cible tombe dans la validation (une fuite, barrée)](figures/frise_series.png)

*À regarder : la cible noire de la fenêtre barrée ; c'est elle, pas l'entrée, qui fait la fuite (🐛 22.21 et 📦 22.23 tracent la même frontière).*

## 22.11 · Après les RNN : Transformers et modèles à espace d'états

→ Dans la fiche : [22.11](01_fiche.md#2211--après-les-rnn--transformers-et-modèles-à-espace-détats)

![Trois cartes. Les Transformers : chaque position regarde toutes les autres par l'attention ; le coût grandit comme le carré de la longueur. Les modèles à espace d'états, de S4 à Mamba : une récurrence linéaire, calculée en parallèle pour s'entraîner, pas à pas avec une mémoire fixe pour générer ; un coût linéaire. Les RNN modernisés, comme xLSTM, minLSTM ou minGRU, eux aussi calculés par un balayage parallèle.](schemas/familles.png)

*À regarder : ce sont les trois familles de la §22.11 ; le bonus B3 construit un Transformer.*

---

**Et maintenant ?** Les [📝 exercices](02_exercices.md), puis ta copie du notebook. ↩ Retour à la [📘 fiche](01_fiche.md).
