# Les posters des parties

Une page A4 par partie, à imprimer et à épingler au-dessus de ton bureau : **les formules qui comptent** (10 à 15,
tirées de la fiche d'une page de la synthèse), **cinq schémas clés** des fiches, **tes fonctions `mylearn`** de la
partie avec leurs paramètres obligatoires, et la ligne des chapitres. Le poster ne t'apprend rien de neuf : il te
remet sous les yeux ce que tu as déjà travaillé, assez souvent pour que ça reste.

## Quand l'imprimer

1. **Avant le checkpoint, après la révision.** Fais d'abord la synthèse de la partie (`05_synthese.md` : carte
   mentale de mémoire, formules colonnes cachées) et le notebook de révision ; imprime ensuite le poster et garde-le
   sous les yeux pendant les jours qui précèdent l'examen blanc. Le poster vient après l'effort de mémoire, jamais à
   sa place : relire une page, c'est reconnaître, pas se rappeler.
2. **Pendant la partie suivante.** Laisse-le affiché : la partie II s'appuie sur la I, la IV sur la III, et un coup
   d'œil au poster évite de rouvrir une fiche pour retrouver une formule.
3. **Au moment de le remplacer**, essaie de réciter ses formules sans le regarder, comme une flashcard : celles qui
   résistent vont dans ta liste de révision.

## Comment l'imprimer

- **Le SVG** (`partie_N.svg`) est la version à imprimer : il s'ouvre dans n'importe quel navigateur, puis
  « Imprimer », format A4 portrait, **taille réelle** (100 %, sans « ajuster à la page »). Les formules et le texte
  sont vectoriels, donc nets à toute taille.
- **Le PNG** (`partie_N.png`, 150 points par pouce) sert à le regarder à l'écran ou sur GitHub ; il s'imprime aussi,
  un peu moins net.
- En noir et blanc, tout reste lisible : la couleur ne porte aucune information à elle seule (charte de
  [`docs/VISUELS.md`](../../docs/VISUELS.md)).

| Partie | À imprimer | Aperçu |
|---|---|---|
| I · Fondations (ch. 1 à 6) | [partie_1.svg](partie_1.svg) | [partie_1.png](partie_1.png) |
| II · Concepts (ch. 7 à 11) | [partie_2.svg](partie_2.svg) | [partie_2.png](partie_2.png) |
| III · ML classique (ch. 12 à 15) | [partie_3.svg](partie_3.svg) | [partie_3.png](partie_3.png) |
| IV · Réseaux de neurones (ch. 16 à 20) | [partie_4.svg](partie_4.svg) | [partie_4.png](partie_4.png) |
| V · Architectures (ch. 21 à 24) | [partie_5.svg](partie_5.svg) | [partie_5.png](partie_5.png) |
| VI · Génératif et RL (ch. 25 à 29, avec B5 et B8) | [partie_6.svg](partie_6.svg) | [partie_6.png](partie_6.png) |

## Ce qu'il y a dessus

- **Les formules** sont celles de la fiche d'une page de la synthèse (`checkpoints/partie_N/05_synthese.md`), sans
  la colonne « ce qu'il faut savoir dire » : c'est à toi de la dire en regardant la formule.
- **Les schémas** sont des figures des fiches, telles quelles ; la légende sous chacun donne son chapitre, pour
  retrouver la section qui l'explique.
- **Les fonctions `mylearn`** viennent des contrats des chapitres de la partie : entre parenthèses, les paramètres
  obligatoires ; « … » signale des paramètres facultatifs (ou, sur une ligne trop longue, d'autres paramètres) ;
  `relu(z) · _derivative` veut dire que `relu_derivative(z)` existe aussi. La signature complète est dans la
  docstring de ton fichier `mylearn/`.

Un aperçu de la partie I :

![Le poster de la partie I : quatorze formules à gauche (variance, Bayes, precision, recall, entropie, KL…), cinq schémas à droite (bootstrap, ROC et PR, dépistage, descente, cross-entropy), les fonctions mylearn des ch. 2 à 6 en bas](partie_1.png)
