# 0A · Python, notebooks et outils — fiche de schémas

[🏠 Accueil](../../README.md) · [📘 Fiche](01_fiche.md) · **🖼️ Schémas** · [📝 Exercices](02_exercices.md) · [💡 Indices](04_indices.md) · [✅ Solutions](05_solutions.md)

> **Le chapitre en images.** 17 images, section par section : les 9 figures et animations de la [fiche](01_fiche.md), et 8 schémas en plus.
>
> À parcourir **après** la fiche, pour fixer les idées, puis pour réviser : devant chaque image, dis ce qu'elle montre avant de lire sa légende. Les figures repliées de la fiche (celles qui répondent à un exercice) restent dans la fiche.
>
> Un schéma ne donne jamais la réponse d'un exercice, d'un ✋ ni l'issue d'un 🔮 : ses nombres, quand il en a, sont ceux de la fiche, ou un exemple que la légende annonce comme choisi.

**Sections** : [100.1](#1001--prise-en-main--notebooks-terminal-et-workbook) · [100.2](#1002--valeurs-variables-et-types) · [100.3](#1003--structures-de-données) · [100.4](#1004--contrôle-du-flux) · [100.5](#1005--fonctions) · [100.6](#1006--modules-erreurs-et-fichiers) · [100.7](#1007--classes-et-objets) · [100.8](#1008--numpy) · [100.9](#1009--pandas) · [100.10](#10010--matplotlib) · [100.11](#10011--outils-du-développeur)

## 100.1 · Prise en main : notebooks, terminal et workbook

→ Dans la fiche : [100.1](01_fiche.md#1001--prise-en-main--notebooks-terminal-et-workbook)

![La page du notebook à gauche (trois cellules), la mémoire du noyau à droite ; trois frises : exécuter les trois cellules dans l'ordre, les exécuter puis répéter les deux dernières, redémarrer puis tout exécuter](figures/noyau_memoire.png)

*À regarder : la page ne change jamais ; seule la mémoire de droite bouge, à chaque exécution, et se vide au redémarrage.*

## 100.2 · Valeurs, variables et types

→ Dans la fiche : [100.2](01_fiche.md#1002--valeurs-variables-et-types)

![Cinq cartes, une par type : int, un nombre entier comme 181 ; float, un nombre à virgule comme 181.0 ; str, un texte comme le texte 181 entre guillemets ; bool, True ou False ; NoneType, la valeur None. Dessous, trois conversions : int du texte 181 donne 181, float du texte 3.5 donne 3.5, str de 181 donne le texte 181.](schemas/types.png)

*À regarder : les valeurs sont celles de la fiche : 181 et le texte « 181 » se ressemblent à l'écran, pas pour Python.*

## 100.3 · Structures de données

→ Dans la fiche : [100.3](01_fiche.md#1003--structures-de-données)

![La liste de cinq nageoires 181, 186, 195, 193, 190 dessinée en cases, indices 0 à 4 au-dessus, −5 à −1 en dessous, frontières 0 à 5 entre les cases ; trois tranches surlignées : de 1 à 3, les deux premières, et tout à l'envers](figures/tranches_frontieres.png)

*À regarder : un indice désigne une case, une tranche désigne deux **frontières** entre les cases ; c'est pour cela que la fin est « exclue » et que `[a:b]` a `b − a` éléments.*

![À gauche, une boîte contenant 1, 2, 3, 4 et portant deux post-it a et b, et une boîte neuve c = a.copy() ; à droite, la liste par défaut de def add avec une liste vide par défaut, dessinée à côté de la définition, qui grossit à chaque appel](figures/etiquettes_boites.png)

*À regarder : un nom est un post-it collé sur une boîte ; deux post-it sur la même boîte voient les mêmes changements (le panneau de droite sert au §100.5.1).*

## 100.4 · Contrôle du flux

→ Dans la fiche : [100.4](01_fiche.md#1004--contrôle-du-flux)

![Une cascade de trois tests sur la masse d'un manchot : masse inférieure à 3 500 grammes, sinon inférieure à 4 500, sinon le bloc else. Chaque test vrai mène à son bloc, puis directement à la suite ; un test faux passe au suivant. À droite, la boucle for : un tour par élément ; while : un tour tant que la condition reste vraie.](schemas/if_elif.png)

*À regarder : les seuils sont ceux de l'exemple de la fiche ; inverser les deux premiers tests changerait le classement.*

## 100.5 · Fonctions

→ Dans la fiche : [100.5](01_fiche.md#1005--fonctions)

![À gauche, l'appel kg(3750, decimals=3). Ses deux arguments se rangent dans les paramètres mass_g et decimals de la fonction ; decimals a une valeur par défaut, 1, utilisée si on l'omet. Au milieu, le corps de la fonction, dans un cadre « portée locale » : ses variables n'existent que pendant l'appel. À droite, return renvoie une valeur, qui remplace l'appel.](schemas/fonction.png)

*À regarder : la fonction est celle de la fiche ; ce qui est créé dans le cadre disparaît à la fin de l'appel.*

## 100.6 · Modules, erreurs et fichiers

→ Dans la fiche : [100.6](01_fiche.md#1006--modules-erreurs-et-fichiers)

![En haut, une fonction qui reçoit une liste vide refuse l'entrée avec raise ValueError et un message. L'exception remonte vers l'appel. En bas, deux chemins dans un bloc try : si rien ne se passe, le résultat est utilisé et le bloc except est sauté ; si une ValueError arrive, le bloc except s'exécute, et le programme continue. Une note rappelle de lire un traceback par sa dernière ligne.](schemas/exceptions.png)

*À regarder : schéma de principe : raise refuse une entrée invalide avec un message clair, plutôt qu'un résultat faux.*

## 100.7 · Classes et objets

→ Dans la fiche : [100.7](01_fiche.md#1007--classes-et-objets)

![En haut, la classe Penguin, avec __init__ qui range l'espèce et la masse dans self, et une méthode. Deux flèches mènent à deux objets fabriqués selon ce plan, chacun avec ses propres attributs. En bas, l'héritage : Centerer hérite de Transformer et récupère fit_transform sans l'écrire, comme tous les estimateurs de scikit-learn partagent fit et transform.](schemas/classe.png)

*À regarder : les noms sont ceux de la fiche, le second objet est choisi pour l'image : un objet garde ses attributs, la classe garde le code commun.*

## 100.8 · NumPy

→ Dans la fiche : [100.8](01_fiche.md#1008--numpy)

![Cinq cases mémoire du tableau b ; la vue (tranche de 1 à 3) est une fenêtre orange posée sur les cases 1 et 2, où l'écriture de 99 a modifié b ; la copie par masque est deux cases neuves à côté](figures/vue_copie.png)

*À regarder : la fenêtre orange n'a pas de cases à elle ; les cases vertes de la copie, si.*

![Trois broadcasts dessinés en grilles de cases, les copies virtuelles en pointillé : (4, 2) + (2,) recopie le vecteur vers le bas, (4, 2) + (4, 1) vers la droite, (3, 1) + (1, 4) donne (3, 4) ; un quatrième cas barré, (4, 2) + (4,), avec les formes alignées à droite et 2 ≠ 4](figures/broadcasting.png)

*À regarder : les cases en pointillé sont les copies que NumPy fait semblant de faire ; dans le cas barré, les formes alignées **à droite** opposent 2 et 4.*

![Un vecteur a de forme (4,) dessiné en ligne, sa version colonne de forme (4, 1) ; la ligne se recopie vers le bas, la colonne vers la droite, et le résultat (4, 4) de la soustraction se remplit case par case](figures/anim_broadcasting.gif)

*Regarde les copies en pointillé : la ligne descend, la colonne glisse vers la droite, et seize différences apparaissent là où tu attendais quatre zéros. — [version fixe](figures/anim_broadcasting.png) · [pas à pas](figures/anim_broadcasting_pas.png) · à ton rythme dans le notebook (cellule 🎞️)*

![Une matrice M de forme (2, 3) ; des flèches verticales écrasent ses lignes vers un vecteur (3,) marqué axis=0, des flèches horizontales écrasent ses colonnes vers un vecteur (2,) marqué axis=1](figures/axis_disparait.png)

*À regarder : les flèches écrasent l'axe nommé ; ce qui reste a une valeur par colonne (`axis=0`) ou par ligne (`axis=1`).*

![À gauche, np.arange(6) dessiné en ruban coloré, replié en (2, 3) puis en (3, 2) sans changer l'ordre de lecture ; à droite, np.stack empile a et b sur un nouvel axe (2, 2) et np.concatenate les colle en un ruban (4,)](figures/reshape_stack.png)

*À regarder : les couleurs du ruban suivent les plis ; `stack` ajoute une dimension, `concatenate` n'en ajoute pas.*

## 100.9 · pandas

→ Dans la fiche : [100.9](01_fiche.md#1009--pandas)

![Un DataFrame de quatre lignes indexées 10 à 13 ; loc désigne une case par ses labels (index 11 et colonne island), iloc la même case par ses positions (1, 1), et un masque booléen est une colonne de ✓ et ✗ à gauche des lignes](figures/loc_iloc.png)

*À regarder : `loc` lit les noms (bleu), `iloc` compte les positions (orange) ; le masque garde les lignes cochées ✓.*

## 100.10 · matplotlib

→ Dans la fiche : [100.10](01_fiche.md#10010--matplotlib)

![Un grand cadre, la figure, créé par plt.subplots(1, 3). Il contient trois axes côte à côte : ax.plot trace une courbe, ax.scatter un nuage de points, ax.hist un histogramme. Chaque axe a son titre et ses axes nommés ; la légende n'apparaît que s'il y a plusieurs séries.](schemas/matplotlib.png)

*À regarder : les tracés sont schématiques, sans données : seule compte la place de chaque appel.*

## 100.11 · Outils du développeur

→ Dans la fiche : [100.11](01_fiche.md#10011--outils-du-développeur)

![Quatre boîtes en ligne : le dossier de travail, la zone de préparation, l'historique local, GitHub. git add mène du dossier à la préparation, git commit de la préparation à l'historique, git push de l'historique vers GitHub, et git pull ramène les commits de GitHub. Dessous, git status dit où en est chaque fichier, et le fichier .gitignore liste ce qui ne doit jamais entrer.](schemas/git.png)

*À regarder : un commit est une photo du projet avec un message ; push et pull synchronisent avec GitHub.*

![Trois boîtes. Le stub, un squelette copié dans mon_travail, avec signatures, docstrings et raise NotImplementedError. Ton code, qui remplace chaque raise. Les tests pytest, qui comparent ta fonction à un oracle : NumPy, SciPy, scikit-learn ou PyTorch. Une flèche de retour : un test rouge renvoie à ton code ; la référence de solutions sert si tu sautes un chapitre.](schemas/mylearn.png)

*À regarder : un test ne montre pas la solution : il compare ta réponse à celle d'une bibliothèque de confiance.*

---

**Et maintenant ?** Les [📝 exercices](02_exercices.md), puis ta copie du notebook. ↩ Retour à la [📘 fiche](01_fiche.md).
