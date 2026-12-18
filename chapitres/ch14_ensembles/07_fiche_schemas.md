# 14 · Ensembles — fiche de schémas

[🏠 Accueil](../../README.md) · [📘 Fiche](01_fiche.md) · **🖼️ Schémas** · [📝 Exercices](02_exercices.md) · [💡 Indices](04_indices.md) · [✅ Solutions](05_solutions.md)

> **Le chapitre en images.** 9 images, section par section : les 6 figures et animations de la [fiche](01_fiche.md), et 3 schémas en plus.
>
> À parcourir **après** la fiche, pour fixer les idées, puis pour réviser : devant chaque image, dis ce qu'elle montre avant de lire sa légende. Les figures repliées de la fiche (celles qui répondent à un exercice) restent dans la fiche.
>
> Un schéma ne donne jamais la réponse d'un exercice, d'un ✋ ni l'issue d'un 🔮 : ses nombres, quand il en a, sont ceux de la fiche, ou un exemple que la légende annonce comme choisi.

**Sections** : [14.1](#141--pourquoi-ce-chapitre--) · [14.2](#142--les-ensembles-) · [14.3](#143--le-vote-) · [14.4](#144--le-bagging-) · [14.5](#145--les-forêts-aléatoires-et-extratrees-) · [14.7](#147--le-boosting-) · [14.8](#148--le-gradient-boosting-) · [14.9](#149--le-boosting-en-pratique-)

## 14.1 · Pourquoi ce chapitre ? ⏩

→ Dans la fiche : [14.1](01_fiche.md#141--pourquoi-ce-chapitre--)

![À gauche, la redondance modulaire triple de la fusée Saturn V : trois copies d'un circuit calculent la même chose, et la majorité l'emporte, pour qu'une panne isolée passe inaperçue. À droite, la même idée en machine learning : plusieurs modèles, une combinaison de leurs prédictions. Dessous, deux raisons d'y tenir : des modèles minuscules bien combinés égalent un gros modèle, et le gradient boosting reste le modèle à battre sur les données tabulaires.](schemas/redondance.png)

*À regarder : les exemples sont ceux de la §14.1 ; la combinaison rattrape les erreurs à condition qu'elles diffèrent.*

## 14.2 · Les ensembles ⏩

→ Dans la fiche : [14.2](01_fiche.md#142--les-ensembles-)

![(a) Probabilité que la majorité de M votants indépendants ait raison, selon M, pour des votants justes à 42 %, 55 % et 65 % ; (b) variance de la moyenne de M modèles de variance 1, selon M, pour des corrélations ρ = 0, 0,2 et 0,6 : elle ne descend pas sous ρ](figures/vote_majorite.png)

*À regarder : la courbe à 42 % descend quand M grandit (panneau a), et les courbes du panneau (b) s'aplatissent sur leur plancher ρ.*

## 14.3 · Le vote ⏩

→ Dans la fiche : [14.3](01_fiche.md#143--le-vote-)

![Quatre cartes. Le vote dur : chaque membre donne sa classe prédite, on compte les voix. Le vote souple : chaque membre donne ses probabilités, on les moyenne. Le vote pondéré : chaque voix a un poids. Le stacking : un modèle apprend comment combiner les autres. Dessous, VotingClassifier fait voter des modèles de types différents.](schemas/votes.png)

*À regarder : ce sont les définitions de la §14.3, sans exemple chiffré : les exercices en dépouillent.*

## 14.4 · Le bagging ⏩

→ Dans la fiche : [14.4](01_fiche.md#144--le-bagging-)

![(a) Probabilité (1 − 1/n)ⁿ qu'un exemple ne soit jamais tiré dans un bootstrap de taille n, et sa limite e⁻¹ ; (b) nombre de fois qu'un exemple apparaît dans un bootstrap de 1 000 tirages parmi 1 000 : 0 fois pour environ 37 % des exemples, à comparer à la loi de Poisson de moyenne 1](figures/bootstrap.png)

*À regarder : la barre « 0 copie » du panneau (b), environ 37 % des exemples, que l'arbre ne verra jamais.*

## 14.5 · Les forêts aléatoires, et ExtraTrees ⏩

→ Dans la fiche : [14.5](01_fiche.md#145--les-forêts-aléatoires-et-extratrees-)

![Frontières de décision sur deux classes bruitées : un arbre seul sans limite, un bagging de 100 arbres, une forêt aléatoire de 100 arbres et des ExtraTrees de 100 arbres ; les ensembles lissent les îlots de l'arbre seul](figures/bagging_frontieres.png)

*À regarder : les rectangles qui isolent quelques points dans l'arbre seul (à gauche) disparaissent dans les trois ensembles ; avec ses seuils tirés, ExtraTrees n'a plus les longues lignes droites alignées sur les axes.*

![Importances des features d'une forêt sur des données synthétiques où seules les trois premières features comptent ; les deux dernières colonnes, sans lien avec la cible, sont un bruit à 3 valeurs et un identifiant (une valeur par ligne) : importance MDI (à l'entraînement) et importance par permutation (sur un jeu de validation)](figures/importances.png)

*À regarder : l'identifiant, sans aucun lien avec la cible, pèse quatre fois plus que le bruit à 3 valeurs en importance MDI (a), et presque rien par permutation (b).*

## 14.7 · Le boosting ⏩

→ Dans la fiche : [14.7](01_fiche.md#147--le-boosting-)

![Dix tours d'AdaBoost avec des souches sur 40 points de deux classes en « ou exclusif », dont 3 labels inversés : à gauche, chaque point a une taille proportionnelle à son poids avant la souche du tour, tracée en tirets, avec son erreur pondérée ε et son poids α ; à droite, les régions prédites par l'ensemble des souches déjà entraînées, les points mal classés entourés et l'accuracy d'entraînement, qui passe de 0,65 à 0,875](figures/anim_adaboost.gif)

*Regarde les points mal classés grossir d'un tour à l'autre, puis la souche suivante se placer pour les attraper, et la frontière de droite se tordre en conséquence. — [version fixe](figures/anim_adaboost.png) · [pas à pas](figures/anim_adaboost_pas.png) · à ton rythme dans le notebook (cellule 🎞️)*

## 14.8 · Le gradient boosting ⏩

→ Dans la fiche : [14.8](01_fiche.md#148--le-gradient-boosting-)

![Un gradient boosting de régression sur une sinusoïde bruitée, de 0 à 30 arbres de profondeur 2, avec deux learning rates côte à côte, 0,1 à gauche et 1 à droite : en haut, les données et la prédiction F_m qui se construit ; en bas, les résidus y − F_m, qui s'aplatissent vers 0, et l'arbre suivant, en escalier, qui les ajuste ; avec η = 1, la prédiction colle au bruit dès une dizaine d'arbres](figures/anim_gradient_boosting.gif)

*Compare les deux colonnes : avec η = 0,1, la courbe orange s'approche sans trembler ; avec η = 1, elle rejoint les données en quelques arbres, puis épouse leur bruit, et ses résidus tombent presque à zéro. — [version fixe](figures/anim_gradient_boosting.png) · [pas à pas](figures/anim_gradient_boosting_pas.png) · à ton rythme dans le notebook (cellule 🎞️)*

## 14.9 · Le boosting en pratique ⏩

→ Dans la fiche : [14.9](01_fiche.md#149--le-boosting-en-pratique-)

![Cinq cartes. L'early stopping intégré, qui arrête d'ajouter des arbres. Les features catégorielles, en one-hot, en codes ou nativement. Les importances, nombre de splits ou gain. Les valeurs SHAP, qui expliquent une prédiction. Le réglage sous un budget : les défauts d'abord, puis le learning rate avec l'early stopping.](schemas/boosting_pratique.png)

*À regarder : les noms sont ceux de HistGradientBoosting, LightGBM et XGBoost, le moteur de l'animation de la §14.8.*

---

**Et maintenant ?** Les [📝 exercices](02_exercices.md), puis ta copie du notebook. ↩ Retour à la [📘 fiche](01_fiche.md).
