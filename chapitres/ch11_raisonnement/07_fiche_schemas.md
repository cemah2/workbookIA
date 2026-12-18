# 11 · Apprentissage et raisonnement — fiche de schémas

[🏠 Accueil](../../README.md) · [📘 Fiche](01_fiche.md) · **🖼️ Schémas** · [📝 Exercices](02_exercices.md) · [💡 Indices](04_indices.md) · [✅ Solutions](05_solutions.md)

> **Le chapitre en images.** 8 images, section par section : les 3 figures et animations de la [fiche](01_fiche.md), et 5 schémas en plus.
>
> À parcourir **après** la fiche, pour fixer les idées, puis pour réviser : devant chaque image, dis ce qu'elle montre avant de lire sa légende. Les figures repliées de la fiche (celles qui répondent à un exercice) restent dans la fiche.
>
> Un schéma ne donne jamais la réponse d'un exercice, d'un ✋ ni l'issue d'un 🔮 : ses nombres, quand il en a, sont ceux de la fiche, ou un exemple que la légende annonce comme choisi.

**Sections** : [11.1](#111--pourquoi-ce-chapitre-) · [11.2](#112--les-trois-étapes-de-lapprentissage) · [11.7](#117--apprendre-par-essais--du-conditionnement-opérant-au-bandit-manchot-) · [11.3](#113--déduction-et-induction-) · [11.4](#114--la-déduction) · [11.5](#115--linduction-) · [11.6](#116--raisonnement-combiné-)

## 11.1 · Pourquoi ce chapitre ?

→ Dans la fiche : [11.1](01_fiche.md#111--pourquoi-ce-chapitre-)

![En haut, deux questions : qu'est-ce qu'une machine peut apprendre, et comment ? quand une conclusion tirée de données est-elle justifiée ? Dessous, trois cartes : la décomposition de Domingos, ce dont est fait un algorithme d'apprentissage ; le bandit manchot, apprendre par essais et erreurs ; déduction et induction, ce que vaut une conclusion.](schemas/trois_outils.png)

*À regarder : c'est le plan du chapitre ; la mise en bouche du notebook joue trente tirages d'un bandit à la main.*

## 11.2 · Les trois étapes de l'apprentissage

→ Dans la fiche : [11.2](01_fiche.md#112--les-trois-étapes-de-lapprentissage)

![Trois boîtes en chaîne : l'objectif du projet (fraude : perdre moins de 20 000 euros par mois) traduit en une métrique (recall des fraudes au moins 0,9 à precision au moins 0,5), à laquelle se substitue une loss (cross-entropy avec un poids 10 sur les fraudes)](figures/objectif_metrique_loss.png)

*À regarder : les trois « erreurs » ne vivent pas au même endroit du projet ; chaque flèche est un choix qu'on peut rater.*

## 11.7 · Apprendre par essais : du conditionnement opérant au bandit manchot ⏩

→ Dans la fiche : [11.7](01_fiche.md#117--apprendre-par-essais--du-conditionnement-opérant-au-bandit-manchot-)

![Échantillonnage de Thompson sur trois bras de Bernoulli, pas après pas : les trois lois Beta se redessinent, un tirage par bras apparaît en tirets, le plus grand est joué, la récompense s'affiche, et la loi du bras joué se resserre ; à droite, les tirages de chaque bras ; après 200 pas, le meilleur bras a été joué 185 fois et sa loi est un pic étroit autour de sa vraie valeur](figures/anim_thompson.gif)

*Regarde les deux mauvais bras : après quelques échecs, leur loi glisse vers la gauche et leur tirage ne gagne presque plus jamais, alors que la loi du bras 2 se resserre en pic. — [version fixe](figures/anim_thompson.png) · [pas à pas](figures/anim_thompson_pas.png) · à ton rythme dans le notebook (cellule 🎞️)*

![Échantillonnage de Thompson : trois posteriors Beta, un tirage par bras, et la probabilité de jouer chaque bras](figures/thompson.png)

*À regarder : en (b), le bras 1, presque jamais tiré, est joué une fois sur trois ; le bras 2, tiré 40 fois avec un taux de succès médiocre, une fois sur dix.*

## 11.3 · Déduction et induction ⏩

→ Dans la fiche : [11.3](01_fiche.md#113--déduction-et-induction-)

![Un tableau à deux colonnes. Point de départ : la déduction part de prémisses tenues pour vraies, l'induction d'observations. Lien avec la conclusion : nécessaire pour la déduction, probable pour l'induction. Une nouvelle observation : elle ne change rien à une déduction valide, elle peut renverser une induction. En ML : appliquer une règle d'un côté, apprendre à partir d'exemples de l'autre.](schemas/deduction_induction.png)

*À regarder : c'est le tableau de la §11.3, en raccourci.*

## 11.4 · La déduction

→ Dans la fiche : [11.4](01_fiche.md#114--la-déduction)

![Deux cartes. Modus ponens : si P alors Q ; P est vrai ; donc Q. Modus tollens : si P alors Q ; Q est faux ; donc P est faux. Dessous, une note : une forme valide se vérifie en manipulant des symboles, sans rien savoir du sujet ; toute autre forme se vérifie avant d'y croire.](schemas/modus.png)

*À regarder : seules les deux formes valides de la fiche sont dessinées : les autres sont à diagnostiquer dans les exercices.*

## 11.5 · L'induction ⏩

→ Dans la fiche : [11.5](01_fiche.md#115--linduction-)

![Au centre, une population, et un échantillon tiré au hasard dedans. Trois flèches pour les trois principes : la généralisation, de l'échantillon à la population ; le syllogisme statistique, de la population à un individu ; la prédiction, de l'échantillon au prochain individu observé. Une note : tous supposent un échantillon représentatif, et on sous-entend « environ » ou « probablement » dans la conclusion.](schemas/induction.png)

*À regarder : les trois principes sont ceux du tableau de la §11.5, sans ses nombres.*

## 11.6 · Raisonnement combiné ⏩

→ Dans la fiche : [11.6](01_fiche.md#116--raisonnement-combiné-)

![Deux étapes. L'entraînement : des exemples, par induction, donnent une règle, comme un modèle. La prédiction : la règle, plus un nouveau cas, donnent par déduction une conclusion. Une note : la règle n'est que probable, donc la conclusion n'est pas plus sûre que l'induction qui l'a produite.](schemas/combine.png)

*À regarder : schéma de principe de la §11.6 : une déduction n'est pas plus solide que ses prémisses.*

---

**Et maintenant ?** Les [📝 exercices](02_exercices.md), puis ta copie du notebook. ↩ Retour à la [📘 fiche](01_fiche.md).
