# 6 · Théorie de l'information — fiche de schémas

[🏠 Accueil](../../README.md) · [📘 Fiche](01_fiche.md) · **🖼️ Schémas** · [📝 Exercices](02_exercices.md) · [💡 Indices](04_indices.md) · [✅ Solutions](05_solutions.md)

> **Le chapitre en images.** 12 images, section par section : les 6 figures et animations de la [fiche](01_fiche.md), et 6 schémas en plus.
>
> À parcourir **après** la fiche, pour fixer les idées, puis pour réviser : devant chaque image, dis ce qu'elle montre avant de lire sa légende. Les figures repliées de la fiche (celles qui répondent à un exercice) restent dans la fiche.
>
> Un schéma ne donne jamais la réponse d'un exercice, d'un ✋ ni l'issue d'un 🔮 : ses nombres, quand il en a, sont ceux de la fiche, ou un exemple que la légende annonce comme choisi.

**Sections** : [6.1](#61--pourquoi-ce-chapitre-) · [6.2](#62--surprise-et-contexte) · [6.3](#63--le-bit-une-unité-) · [6.4](#64--mesurer-linformation-) · [6.5](#65--la-taille-dun-événement-) · [6.6](#66--les-codes-adaptatifs-) · [6.7](#67--lentropie-) · [6.8](#68--la-cross-entropy-) · [6.9](#69--la-divergence-kl-) · [6.10](#610--bits-nats-log-loss-et-perplexité) · [6.11](#611--le-contexte-réduit-la-surprise)

## 6.1 · Pourquoi ce chapitre ?

→ Dans la fiche : [6.1](01_fiche.md#61--pourquoi-ce-chapitre-)

![Une chaîne de cinq boîtes : la source du message, l'émetteur qui le code en symboles, le canal, où du bruit peut s'ajouter, le récepteur qui décode, et le destinataire. Dessous, les deux sens du mot information : au quotidien, ce que le message veut dire ; chez Shannon, une quantité qui se mesure, indépendante du sens.](schemas/shannon.png)

*À regarder : schéma de principe de la question de 1948 : combien de symboles faut-il, au minimum, pour transmettre ?*

## 6.2 · Surprise et contexte

→ Dans la fiche : [6.2](01_fiche.md#62--surprise-et-contexte)

![Deux cartes de contexte. Le contexte global : la langue, le sujet, ce qu'on sait déjà. Le contexte local : les mots qui précèdent. Dessous, une échelle : un mot attendu surprend peu, un mot inattendu surprend beaucoup. À droite, un numéro de série tiré au hasard n'a aucun contexte local utile, un texte en a beaucoup.](schemas/contexte.png)

*À regarder : schéma qualitatif, sans valeurs : la surprise se mesure au §6.4.*

## 6.3 · Le bit, une unité ⏩

→ Dans la fiche : [6.3](01_fiche.md#63--le-bit-une-unité-)

![Un tableau à trois lignes : le logarithme en base 2 donne des bits ; le logarithme népérien, ln, donne des nats, l'unité de PyTorch ; le logarithme en base 10 donne des bans. Une note : un bit n'est ni un fil, ni le 0 ou le 1 gravé dans une puce, c'est une quantité d'information.](schemas/unites.png)

*À regarder : les trois unités mesurent la même chose, comme les centimètres et les pouces.*

## 6.4 · Mesurer l'information ⏩

→ Dans la fiche : [6.4](01_fiche.md#64--mesurer-linformation-)

![À gauche, la surprise −log₂ p d'un événement selon sa probabilité ; à droite, l'entropie d'une pièce selon la probabilité de pile (§6.7)](figures/surprise.png)

*À regarder, à gauche : la courbe descend d'un bit chaque fois que* $p$ *double, et grimpe sans limite vers* $p = 0$.

## 6.5 · La taille d'un événement ⏩

→ Dans la fiche : [6.5](01_fiche.md#65--la-taille-dun-événement-)

![Trois colonnes. Avec 1 chiffre, deux codes, 0 et 1, pour deux mots. Avec 2 chiffres, quatre codes. Avec 3 chiffres, huit codes, de 000 à 111, pour huit mots. Dessous, la règle : pour N mots, il faut le plafond de log en base 2 de N chiffres par mot.](schemas/code_fixe.png)

*À regarder : les mots sont inventés pour l'image ; chaque chiffre de plus double le nombre de mots qu'on peut numéroter.*

## 6.6 · Les codes adaptatifs ⏩

→ Dans la fiche : [6.6](01_fiche.md#66--les-codes-adaptatifs-)

![Le mot WATSON avec un code fixe de 5 symboles par lettre, et en Morse : 14 points et traits, mais 5 silences pour séparer les 6 lettres](figures/morse_fixe.png)

*À regarder : les cases hachurées. Sans elles, le Morse ne se lit pas ; le code fixe, lui, se lit 5 par 5.*

![Six symboles de probabilités 0,32 à 0,05 dans une file triée ; à chaque étape, les deux groupes les moins probables s'allument, fusionnent en un nœud marqué de leur somme, qui retourne dans la file ; à la fin, les bits 0 et 1 se posent sur les branches et chaque feuille reçoit son mot de code](figures/anim_huffman.gif)

*Regarde la file du haut : à chaque tour, ce sont toujours ses deux premières cases qui disparaissent, et le nœud créé y revient à sa place triée ; les bits n'arrivent qu'à la fin. — [version fixe](figures/anim_huffman.png) · [pas à pas](figures/anim_huffman_pas.png) · à ton rythme dans le notebook (cellule 🎞️)*

## 6.7 · L'entropie ⏩

→ Dans la fiche : [6.7](01_fiche.md#67--lentropie-)

![Trois distributions sur quatre issues, en barres. À gauche, une issue certaine : l'entropie vaut 0. Au milieu, une distribution inégale : une entropie intermédiaire. À droite, quatre issues également probables : l'entropie atteint son maximum, log en base 2 du nombre d'issues.](schemas/entropie.png)

*À regarder : distributions schématiques, sans valeurs : seule compte la forme, concentrée ou étalée.*

## 6.8 · La cross-entropy ⏩

→ Dans la fiche : [6.8](01_fiche.md#68--la-cross-entropy-)

![Deux chaînes. En haut, les données suivent p et le code est fait pour p : le coût moyen est l'entropie H de p. En bas, les mêmes données codées avec un code fait pour une autre distribution q : le coût moyen est la cross-entropy H de p, q, jamais plus petite. À droite, en machine learning : p est la bonne réponse, q les probabilités du modèle, et la loss de l'exemple est moins le log de la probabilité donnée à la bonne classe.](schemas/cross_entropy.png)

*À regarder : schéma de principe : aucun code ne bat celui des vraies fréquences ; l'écart se paie en bits.*

## 6.9 · La divergence KL ⏩

→ Dans la fiche : [6.9](01_fiche.md#69--la-divergence-kl-)

![À gauche, deux distributions du temps qu'il fait ; à droite, le terme de chaque issue dans les deux KL : leurs sommes diffèrent](figures/cross_entropie.png)

*À regarder, à droite : les barres orange des averses et des orages, qui font presque toute la différence entre les deux sens.*

## 6.10 · Bits, nats, log loss et perplexité

→ Dans la fiche : [6.10](01_fiche.md#610--bits-nats-log-loss-et-perplexité)

![Une seule échelle verticale graduée trois fois : en nats, en bits et en perplexité, avec les repères d'une pièce, d'un dé, de 27 symboles équiprobables et de l'anglais lu avec un long contexte](figures/echelle_perplexite.png)

*À regarder : les trois graduations ne sont qu'une seule grandeur ; monter d'un bit double la perplexité.*

## 6.11 · Le contexte réduit la surprise

→ Dans la fiche : [6.11](01_fiche.md#611--le-contexte-réduit-la-surprise)

![Sur la seconde moitié des lettres de Verne, ce que le contexte fait gagner, en bits par lettre, à des modèles appris sur la première moitié](figures/contexte.png)

*À regarder : la première lettre de contexte fait gagner le plus ; chaque lettre de plus gagne moins, et demande plus de texte pour être apprise.*

---

**Et maintenant ?** Les [📝 exercices](02_exercices.md), puis ta copie du notebook. ↩ Retour à la [📘 fiche](01_fiche.md).
