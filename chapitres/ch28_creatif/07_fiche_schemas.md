# 28 · Applications créatives — fiche de schémas

[🏠 Accueil](../../README.md) · [📘 Fiche](01_fiche.md) · **🖼️ Schémas** · [📝 Exercices](02_exercices.md) · [💡 Indices](04_indices.md) · [✅ Solutions](05_solutions.md)

> **Le chapitre en images.** 8 images, section par section : les 4 figures et animations de la [fiche](01_fiche.md), et 4 schémas en plus.
>
> À parcourir **après** la fiche, pour fixer les idées, puis pour réviser : devant chaque image, dis ce qu'elle montre avant de lire sa légende. Les figures repliées de la fiche (celles qui répondent à un exercice) restent dans la fiche.
>
> Un schéma ne donne jamais la réponse d'un exercice, d'un ✋ ni l'issue d'un 🔮 : ses nombres, quand il en a, sont ceux de la fiche, ou un exemple que la légende annonce comme choisi.

**Sections** : [28.1](#281--pourquoi-ce-chapitre-) · [28.2](#282--visualiser-les-filtres) · [28.3](#283--le-deep-dream) · [28.4](#284--le-transfert-de-style-) · [28.5](#285--générer-du-texte-mot-à-mot) · [28.6](#286--la-génération-dimages-aujourdhui)

## 28.1 · Pourquoi ce chapitre ?

→ Dans la fiche : [28.1](01_fiche.md#281--pourquoi-ce-chapitre-)

![Deux panneaux. À gauche, l'entraînement : l'image est fixe, le gradient modifie les poids. À droite, ce chapitre : les poids sont figés, le gradient modifie l'image. Dessous, quatre usages du même calcul : comprendre un filtre, tromper un réseau, l'expliquer, comparer deux images.](schemas/inverser.png)

*À regarder : schéma de principe de la §28.1.*

## 28.2 · Visualiser les filtres

→ Dans la fiche : [28.2](01_fiche.md#282--visualiser-les-filtres)

![Une boucle. Une image de bruit entre dans le réseau, coupé après la couche voulue, aux poids figés. On résume la réponse du filtre cible par un nombre, son activation, la moyenne des carrés de sa carte. Son gradient par rapport à l'image dit comment changer chaque pixel ; on fait un pas pour monter, puis on recommence. Une note : sans régularisation, l'image tourne au bruit de haute fréquence.](schemas/montee.png)

*À regarder : schéma de principe ; l'image obtenue pour chaque filtre est à découvrir dans le 🔮 28.12.*

## 28.3 · Le deep dream

→ Dans la fiche : [28.3](01_fiche.md#283--le-deep-dream)

![Une photo entre dans le réseau. On additionne, avec des poids, les activations de plusieurs couches, des précoces et des profondes. Le gradient renforce dans la photo ce qui ressemble déjà un peu à un motif appris : des traits pour les couches précoces, des yeux et des museaux pour les profondes. Un masque limite le rêve à une zone. Un réseau ne rêve que de ce qu'il a appris.](schemas/reve.png)

*À regarder : schéma de principe ; le détail des octaves est en annexe repliée.*

## 28.4 · Le transfert de style ⏩

→ Dans la fiche : [28.4](01_fiche.md#284--le-transfert-de-style-)

![Trois cartes d'activation, les mêmes avec les positions mélangées, et leur matrice de Gram commune](figures/gram.png)

*À regarder : les deux lignes de cartes n'ont rien de commun à l'œil, et pourtant une seule matrice de Gram ; le grand coefficient hors diagonale relie les filtres 1 et 3, qui s'allument aux mêmes endroits.*

![Les trois images et les trois losses du transfert de style : la photo, le tableau et l'image générée passent dans le même réseau gelé ; on compare activations et matrices de Gram, et la rétropropagation revient aux pixels de l'image générée](figures/transfert_style.png)

*À regarder : trois images, un seul réseau gelé, et une seule image mise à jour, celle du bas.*

![Un transfert de style parti d'un bruit coloré : en 500 pas, l'image générée fait apparaître le temple de la photo, peint avec les bleus, les beiges et les traits de La Grande Vague d'Hokusai ; à droite, les trois termes de la loss, chacun divisé par sa valeur de départ, descendent : le style chute en une cinquantaine de pas, le lissage plus lentement, le contenu le moins](figures/anim_transfert_style.gif)

*Regarde le temple sortir du bruit vers le pas 100, puis se couvrir des traits de la vague, pendant que la courbe de style a déjà touché le fond. — [version fixe](figures/anim_transfert_style.png) · [pas à pas](figures/anim_transfert_style_pas.png) · à ton rythme dans le notebook (cellule 🎞️)*

## 28.5 · Générer du texte mot à mot

→ Dans la fiche : [28.5](01_fiche.md#285--générer-du-texte-mot-à-mot)

![La distribution du mot suivant à trois températures, et le top-p](figures/decodage.png)

*À regarder : mêmes logits, trois températures ; à* $T = 2$ *les mots rares remontent, et le top-p (barres grises écartées) coupe la queue avant de tirer.*

## 28.6 · La génération d'images aujourd'hui

→ Dans la fiche : [28.6](01_fiche.md#286--la-génération-dimages-aujourdhui)

![Quatre cartes, de gauche à droite. Le deep dream et le transfert de style de Gatys optimisent les pixels d'une image, en des centaines de pas. Le transfert rapide, de Johnson ou AdaIN, entraîne une fois les poids d'un réseau, puis une passe avant suffit. La diffusion guidée entraîne une fois un débruiteur sur des centaines de millions d'images légendées, puis génère en des dizaines de passes.](schemas/aujourdhui.png)

*À regarder : ce sont les lignes du tableau de la §28.6.*

---

**Et maintenant ?** Les [📝 exercices](02_exercices.md), puis ta copie du notebook. ↩ Retour à la [📘 fiche](01_fiche.md).
