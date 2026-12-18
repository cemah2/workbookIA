# 24 · PyTorch en pratique 2 : améliorer, chercher, CNN et RNN — fiche de schémas

[🏠 Accueil](../../README.md) · [📘 Fiche](01_fiche.md) · **🖼️ Schémas** · [📝 Exercices](02_exercices.md) · [💡 Indices](04_indices.md) · [✅ Solutions](05_solutions.md)

> **Le chapitre en images.** 9 images, section par section : les 6 figures et animations de la [fiche](01_fiche.md), et 3 schémas en plus.
>
> À parcourir **après** la fiche, pour fixer les idées, puis pour réviser : devant chaque image, dis ce qu'elle montre avant de lire sa légende. Les figures repliées de la fiche (celles qui répondent à un exercice) restent dans la fiche.
>
> Un schéma ne donne jamais la réponse d'un exercice, d'un ✋ ni l'issue d'un 🔮 : ses nombres, quand il en a, sont ceux de la fiche, ou un exemple que la légende annonce comme choisi.

**Sections** : [24.1](#241--pourquoi-ce-chapitre-) · [24.2](#242--améliorer-le-modèle-) · [24.3](#243--utiliser-scikit-learn-) · [24.4](#244--réseaux-convolutifs-) · [24.5](#245--les-rnn) · [24.6](#246--lapi-fonctionnelle-) · [24.7](#247--précision-mixte-et-compilation)

## 24.1 · Pourquoi ce chapitre ?

→ Dans la fiche : [24.1](01_fiche.md#241--pourquoi-ce-chapitre-)

![Une chaîne de trois étapes : le MLP du chapitre 23, à améliorer ; les CNN du chapitre 21, construits avec la bibliothèque ; les RNN du chapitre 22, construits de même. Dessous, les outils de la fin du chapitre : précision mixte et compilation.](schemas/plan.png)

*À regarder : c'est le plan du chapitre, en raccourci.*

## 24.2 · Améliorer le modèle ⏩

→ Dans la fiche : [24.2](01_fiche.md#242--améliorer-le-modèle-)

![Une boucle de quatre boîtes : choisir un objectif, par exemple réduire l'overfitting ; changer un seul hyperparamètre ; mesurer sur la validation ; noter le run dans un journal. Une flèche de retour mène à l'objectif suivant. Dessous, le but : un réglage assez bon et le plus petit réseau qui suffit, pas le meilleur réglage possible.](schemas/ameliorer.png)

*À regarder : schéma de principe de la §24.2 ; les effets mesurés de chaque réglage sont à observer dans le notebook.*

## 24.3 · Utiliser scikit-learn ⏩

→ Dans la fiche : [24.3](01_fiche.md#243--utiliser-scikit-learn-)

![À gauche, une grille de 3 × 3 réglages sur deux hyperparamètres, dont un seul compte ; à droite, 9 réglages tirés au hasard : la grille n'essaie que 3 valeurs de l'hyperparamètre important, le tirage en essaie 9 et trouve un meilleur score](figures/recherche.png)

*À regarder : les projections sur l'axe du bas. La grille empile ses points sur trois colonnes ; le hasard en pose neuf, et l'un d'eux tombe près du pic.*

## 24.4 · Réseaux convolutifs ⏩

→ Dans la fiche : [24.4](01_fiche.md#244--réseaux-convolutifs-)

![Une photo de CIFAR-10 et sept versions transformées : miroir, recadrage décalé avec marge, petite rotation, luminosité et contraste, recadrage et miroir, léger agrandissement ; en dernier, un retournement haut-bas, barré : une transformation implausible](figures/augmentation.png)

*À regarder : le cheval reste un cheval dans les six premières versions ; la dernière, la tête en bas, n'arrive jamais dans CIFAR-10.*

## 24.5 · Les RNN

→ Dans la fiche : [24.5](01_fiche.md#245--les-rnn)

![Une somme de deux sinus : le train (200 points) puis, plus loin, le test ; en encart, une fenêtre de 5 points et la valeur qui la suit, la cible](figures/sinus.png)

*À regarder : l'encart. Une fenêtre de 5 points est un exemple, la valeur qui la suit est sa cible ; le test commence plus loin, sur la même courbe.*

![Un LSTM de 2 couches déroulé sur 5 pas : à chaque pas, la sortie de la couche du haut entre dans output ; au dernier pas, h_n et c_n sortent, une ligne par couche ; puis, en bidirectionnel, un second sens lit de droite à gauche, chaque case d'output double de largeur et h_n a quatre lignes](figures/anim_sorties_lstm.gif)

*Suis la bande du haut : `output` se remplit d'une case par pas, toujours depuis la couche du haut ; `h_n` ne reçoit qu'à la fin, une ligne par couche ; en bidirectionnel, tout double. — [version fixe](figures/anim_sorties_lstm.png) · [pas à pas](figures/anim_sorties_lstm_pas.png) · à ton rythme dans le notebook (cellule 🎞️)*

## 24.6 · L'API fonctionnelle ⏩

→ Dans la fiche : [24.6](01_fiche.md#246--lapi-fonctionnelle-)

![Deux réseaux de vingt blocs ; le gradient remonte de la sortie vers l'entrée, une barre par bloc : sans raccourcis, il est multiplié à chaque bloc par un facteur plus petit que 1 et vaut 1,4 millième à l'entrée ; avec raccourcis, chaque facteur est proche de 1 et il vaut encore 0,76 à l'entrée](figures/anim_residuel.gif)

*Regarde la barre orange qui remonte vers l'entrée : en haut, elle fond bloc après bloc ; en bas, chaque pont ajoute 1 à la dérivée et elle reste visible jusqu'au bout. — [version fixe](figures/anim_residuel.png) · [pas à pas](figures/anim_residuel_pas.png) · à ton rythme dans le notebook (cellule 🎞️)*

![À gauche, un bloc ordinaire : deux convolutions l'une après l'autre ; à droite, un bloc résiduel : les mêmes convolutions calculent F(x), et un raccourci ajoute x à leur sortie avant la ReLU](figures/bloc_residuel.png)

*À regarder : le raccourci orange ne traverse aucune couche ; quand la forme change (stride 2, plus de canaux), il devient une convolution* $1 \times 1$ *pour que l'addition reste possible.*

## 24.7 · Précision mixte et compilation

→ Dans la fiche : [24.7](01_fiche.md#247--précision-mixte-et-compilation)

![Deux cartes. La précision mixte : des calculs en 16 bits là où c'est sans danger, en float16 ou bfloat16, le reste en 32 bits. La compilation : torch.compile fusionne les opérations, la première passe est lente. Dessous, comment mesurer honnêtement : chauffer d'abord, mesurer plusieurs pas, garder la médiane, synchroniser le GPU.](schemas/accelerer.png)

*À regarder : les deux outils ne font gagner que sur certains matériels : c'est la mesure qui décide.*

---

**Et maintenant ?** Les [📝 exercices](02_exercices.md), puis ta copie du notebook. ↩ Retour à la [📘 fiche](01_fiche.md).
