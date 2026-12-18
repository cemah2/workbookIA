# 10 · Neurones — fiche de schémas

[🏠 Accueil](../../README.md) · [📘 Fiche](01_fiche.md) · **🖼️ Schémas** · [📝 Exercices](02_exercices.md) · [💡 Indices](04_indices.md) · [✅ Solutions](05_solutions.md)

> **Le chapitre en images.** 10 images, section par section : les 8 figures et animations de la [fiche](01_fiche.md), et 2 schémas en plus.
>
> À parcourir **après** la fiche, pour fixer les idées, puis pour réviser : devant chaque image, dis ce qu'elle montre avant de lire sa légende. Les figures repliées de la fiche (celles qui répondent à un exercice) restent dans la fiche.
>
> Un schéma ne donne jamais la réponse d'un exercice, d'un ✋ ni l'issue d'un 🔮 : ses nombres, quand il en a, sont ceux de la fiche, ou un exemple que la légende annonce comme choisi.

**Sections** : [10.1](#101--pourquoi-ce-chapitre-) · [10.2](#102--les-vrais-neurones-) · [10.3](#103--les-neurones-artificiels-)

## 10.1 · Pourquoi ce chapitre ?

→ Dans la fiche : [10.1](01_fiche.md#101--pourquoi-ce-chapitre-)

![À gauche, un réseau : des milliers d'unités toutes bâties sur le même modèle, reliées par des poids. Une loupe isole une seule unité : ce qu'elle calcule, ce qu'elle ne peut pas calculer, comment elle apprend. À droite, des méthodes qui s'en passent : k-means, moindres carrés, arbres de décision ; et le cas où les neurones deviennent indispensables : apprendre des fonctions très générales sur des images, des sons, des textes.](schemas/brique.png)

*À regarder : comprendre une seule unité, c'est comprendre la brique de tout ce qui suit.*

## 10.2 · Les vrais neurones ⏩

→ Dans la fiche : [10.2](01_fiche.md#102--les-vrais-neurones-)

![Une chaîne de quatre parties : les dendrites reçoivent les signaux d'autres neurones ; le corps cellulaire les intègre ; l'axone transmet un signal ; au bout, les synapses libèrent des neurotransmetteurs vers le neurone suivant, sans le toucher. Dessous, le connectome : la carte de toutes les connexions.](schemas/neurone_bio.png)

*À regarder : schéma de principe, très simplifié : le neurone artificiel n'en garde que l'idée de sommer puis de décider.*

## 10.3 · Les neurones artificiels ⏩

→ Dans la fiche : [10.3](01_fiche.md#103--les-neurones-artificiels-)

![La porte AND, séparée par une droite, et la porte XOR, qu'aucune droite ne sépare](figures/portes.png)

*À regarder : en (b), les deux points bleus sont sur une diagonale, les deux orange sur l'autre ; chacune des trois droites essayées laisse une couleur des deux côtés.*

![Le perceptron apprend sur douze points, mise à jour par mise à jour : un point mal classé est entouré, son vecteur, multiplié par son label, s'ajoute aux poids (à droite, dans le plan des poids), et la frontière tourne vers lui ; après 13 mises à jour, l'epoch 6 se passe sans erreur](figures/anim_perceptron.gif)

*Regarde, sur chaque image d'erreur, la flèche verte à droite (le point raté, multiplié par son label) s'ajouter au vecteur des poids ; sur l'image suivante, la frontière a pivoté du côté du point entouré, jusqu'à ce qu'une epoch entière passe sans erreur. — [version fixe](figures/anim_perceptron.png) · [pas à pas](figures/anim_perceptron_pas.png) · à ton rythme dans le notebook (cellule 🎞️)*

![Chronologie : du neurone formel de 1943 au deep learning](figures/chronologie.png)

*À regarder : la bande grise de 1969 à 1986, les dix-sept ans où les perceptrons passent de mode, entre deux idées : apprendre une couche, puis apprendre plusieurs couches.*

![La marge γ et le rayon R du théorème de convergence](figures/marge.png)

*À regarder : la bande entre les deux tirets, vide de tout point : plus elle est large face au cercle de rayon R, moins il faut de corrections.*

![La même règle sur douze points tirés autour des quatre coins d'un XOR : la frontière tourne d'une mise à jour à l'autre, et à droite les erreurs comptées à la fin de chaque epoch ne descendent jamais à zéro](figures/anim_perceptron_xor.gif)

*Regarde les barres de droite : quatre à sept erreurs à la fin de chaque epoch, jamais zéro, pendant que la frontière continue de tourner. — [version fixe](figures/anim_perceptron_xor.png) · [pas à pas](figures/anim_perceptron_xor_pas.png) · à ton rythme dans le notebook (cellule 🎞️)*

![Le perceptron au travail sur douze points : les frontières successives, puis les erreurs par epoch](figures/apprentissage.png)

*À regarder : en (b), la courbe bleue tombe à 0 et y reste (séparable) ; la courbe orange, avec un seul label inversé, ne quitte jamais 2.*

![Quatre fonctions d'activation et leurs dérivées](figures/activations.png)

*À regarder : en (b), la dérivée du seuil est plate à zéro partout ; celles de la sigmoïde, de tanh et de ReLU ne le sont pas.*

![Une couche de deux neurones : les noms des poids, la matrice W de mylearn et la matrice weight de PyTorch](figures/couche.png)

*À regarder : la case AD est en ligne A, colonne D à gauche, et en ligne D, colonne A à droite : la même matrice, transposée.*

---

**Et maintenant ?** Les [📝 exercices](02_exercices.md), puis ta copie du notebook. ↩ Retour à la [📘 fiche](01_fiche.md).
