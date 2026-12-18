# 26 · Apprentissage par renforcement — fiche de schémas

[🏠 Accueil](../../README.md) · [📘 Fiche](01_fiche.md) · **🖼️ Schémas** · [📝 Exercices](02_exercices.md) · [💡 Indices](04_indices.md) · [✅ Solutions](05_solutions.md)

> **Le chapitre en images.** 14 images, section par section : les 6 figures et animations de la [fiche](01_fiche.md), et 8 schémas en plus.
>
> À parcourir **après** la fiche, pour fixer les idées, puis pour réviser : devant chaque image, dis ce qu'elle montre avant de lire sa légende. Les figures repliées de la fiche (celles qui répondent à un exercice) restent dans la fiche.
>
> Un schéma ne donne jamais la réponse d'un exercice, d'un ✋ ni l'issue d'un 🔮 : ses nombres, quand il en a, sont ceux de la fiche, ou un exemple que la légende annonce comme choisi.

**Sections** : [26.1](#261--pourquoi-ce-chapitre-) · [26.2](#262--les-objectifs-) · [26.3](#263--la-structure-du-rl-) · [26.4](#264--flippers-) · [26.5](#265--le-l-learning) · [26.6](#266--le-q-learning) · [26.7](#267--sarsa-) · [26.8](#268--la-vue-densemble-) · [26.9](#269--le-rejeu-dexpérience-) · [26.10](#2610--deux-applications) · [26.11](#2611--le-rl-et-les-modèles-de-langage) · [26.12](#2612--rapporter-un-résultat-de-rl)

## 26.1 · Pourquoi ce chapitre ?

→ Dans la fiche : [26.1](01_fiche.md#261--pourquoi-ce-chapitre-)

![Trois cartes. L'apprentissage supervisé reçoit la bonne réponse pour chaque exemple. Le non supervisé n'en reçoit aucune. L'apprentissage par renforcement reçoit seulement une récompense, après ses actions, et apprend par essais et erreurs, comme un animal qu'on dresse.](schemas/entre_deux.png)

*À regarder : le renforcement est un cadre, que des dizaines d'algorithmes savent résoudre.*

## 26.2 · Les objectifs ⏩

→ Dans la fiche : [26.2](01_fiche.md#262--les-objectifs-)

![À gauche, l'amie qui apprend, l'agent, avec ses notes privées. À droite, nous, l'environnement. De nous vers elle partent le plateau, la liste des coups permis et un nombre qui récompense son dernier coup ; d'elle vers nous part un coup. Elle ne connaît ni les règles ni le but, seulement la consigne de chercher les grandes récompenses.](schemas/morpion.png)

*À regarder : c'est le morpion de la §26.2.1, sans ses récompenses chiffrées.*

## 26.3 · La structure du RL ⏩

→ Dans la fiche : [26.3](01_fiche.md#263--la-structure-du-rl-)

![Les poids γ^k de quatre facteurs d'actualisation : à γ = 0,4 une récompense lointaine ne compte presque plus après cinq pas, à γ = 1 elle compte entièrement](figures/poids_gamma.png)

*À regarder : la vitesse à laquelle chaque courbe tombe ; à γ = 0,95, une récompense reçue dans vingt pas compte encore pour un tiers.*

## 26.4 · Flippers ⏩

→ Dans la fiche : [26.4](01_fiche.md#264--flippers-)

![Flippers : un plateau de départ, un coup qui retourne la tuile encadrée, et les six plateaux gagnants (trois lignes, trois colonnes)](figures/flippers.png)

*À regarder : le coup du milieu ne fait qu'une chose, retourner une tuile ; le plateau de départ est à deux coups de la ligne du bas.*

## 26.5 · Le L-learning

→ Dans la fiche : [26.5](01_fiche.md#265--le-l-learning)

![Une table : une ligne par plateau, une colonne par tuile à retourner, toutes les valeurs à 0 au départ. Dans chaque état, l'agent joue la colonne de plus grande valeur, au hasard entre les ex æquo. À la fin de la partie, chaque coup joué reçoit une valeur, d'autant plus grande que la victoire est venue vite.](schemas/table_l.png)

*À regarder : schéma de principe, au départ de l'apprentissage ; ce qu'y fait le camion est le 🔮 26.16.*

## 26.6 · Le Q-learning

→ Dans la fiche : [26.6](01_fiche.md#266--le-q-learning)

![Une mise à jour du Q-learning : dans la ligne de s, la case de l'action jouée a1 vaut 0,4 ; dans la ligne de s', le maximum 0,5 est en a2 ; la cible vaut 0,1 + 0,8 × 0,5 = 0,5 et la case devient 0,45](figures/mise_a_jour_q.png)

*À regarder : les deux cases colorées ne sont pas dans la même colonne. Le max de* $s'$ *n'a rien à voir avec l'action qu'on vient de jouer : seule la case de* $(s, a_1)$ *change.*

![ε-greedy et softmax pour une même ligne de cinq actions : ε-greedy donne la même petite probabilité aux quatre actions non gloutonnes, softmax suit les valeurs, et devient presque gloutonne quand τ baisse](figures/politiques.png)

*À regarder : sous ε-greedy, la pire action (*$a_2$*) est tirée aussi souvent que la deuxième meilleure ; sous softmax, elle ne l'est presque jamais.*

![Un couloir de huit cases et un but à droite ; l'agent va droit au but à chaque épisode et la table, partie de zéros, se remplit d'une case par épisode en partant du but : 1, puis 0,8, 0,64… avec γ = 0,8, jusqu'à 0,21 au départ ; 1, 0,5, 0,25… avec γ = 0,5, et presque rien au départ](figures/anim_remontee_q.gif)

*Suis le cadre orange : à chaque épisode, une seule case de plus reçoit sa valeur, celle qui précède la dernière case connue ; la couleur pâlit d'un facteur γ à chaque pas, bien plus vite en bas (γ = 0,5). — [version fixe](figures/anim_remontee_q.png) · [pas à pas](figures/anim_remontee_q_pas.png) · à ton rythme dans le notebook (cellule 🎞️)*

## 26.7 · SARSA ⏩

→ Dans la fiche : [26.7](01_fiche.md#267--sarsa-)

![Deux colonnes. Le Q-learning vise r plus gamma fois le maximum de Q sur les actions de l'état suivant : il est off-policy et apprend la valeur de la meilleure politique. SARSA vise r plus gamma fois Q de l'action a prime réellement tirée : il est on-policy et apprend la valeur de la politique qu'il joue, exploration comprise.](schemas/deux_cibles.png)

*À regarder : ce sont les deux formules de la §26.7, sans valeurs : la comparaison chiffrée est le ✋ et l'✏️ 26.4.*

## 26.8 · La vue d'ensemble ⏩

→ Dans la fiche : [26.8](01_fiche.md#268--la-vue-densemble-)

![À gauche, une table de valeurs, une case par couple état et action, qui grandit avec le nombre d'états. Une flèche mène à droite : un réseau de neurones reçoit l'état et rend une valeur par action. On ne range plus les valeurs, on les calcule.](schemas/table_reseau.png)

*À regarder : schéma de principe ; les tailles de tables se calculent dans ✏️ 26.2 et 🧮 26.9.*

## 26.9 · Le rejeu d'expérience ⏩

→ Dans la fiche : [26.9](01_fiche.md#269--le-rejeu-dexpérience-)

![L'agent joue et range chaque transition s, a, r, s prime, fin dans une mémoire de capacité fixe, d'où les plus anciennes sortent. Des mini-batches tirés au hasard dans cette mémoire servent à apprendre : chaque transition sert plusieurs fois et des transitions qui se suivent ne sont plus côte à côte. Un réseau cible, copie figée recopiée de temps en temps, calcule les cibles.](schemas/rejeu.png)

*À regarder : c'est le schéma de DQN décrit dans la §26.9.*

## 26.10 · Deux applications

→ Dans la fiche : [26.10](01_fiche.md#2610--deux-applications)

![Deux cartes. Le go : AlphaGo, en 2016, apprenait sur des parties humaines avec un réseau de politique, un réseau de valeur et une recherche arborescente de Monte-Carlo ; AlphaGo Zero, en 2017, n'a reçu que les règles et a tout appris contre lui-même. L'image de synthèse : l'équation du transport de la lumière ressemble à celle de Bellman, et sert à apprendre où lancer les rayons utiles.](schemas/applications.png)

*À regarder : dans l'auto-apprentissage, l'adversaire fait partie de l'environnement de chaque joueur.*

## 26.11 · Le RL et les modèles de langage

→ Dans la fiche : [26.11](01_fiche.md#2611--le-rl-et-les-modèles-de-langage)

![Trois chaînes côte à côte : RLHF (préférences, modèle de récompense, PPO avec une pénalité KL, modèle aligné), DPO (les mêmes paires de préférences, une référence figée, une loss supervisée, sans modèle de récompense ni rollout), GRPO (une question, plusieurs réponses, des récompenses vérifiables, un avantage de groupe, une mise à jour clippée)](../b8_rl_moderne/figures/rlhf_dpo.png)

*À regarder : la colonne du milieu. Le RLHF apprend un modèle de récompense puis fait du RL avec PPO ; DPO s'en passe et n'est plus qu'une loss supervisée ; GRPO revient au RL, avec des récompenses qu'on peut vérifier (la réponse est-elle juste ?).*

## 26.12 · Rapporter un résultat de RL

→ Dans la fiche : [26.12](01_fiche.md#2612--rapporter-un-résultat-de-rl)

![À gauche, cinq courbes d'apprentissage schématiques, une par graine, très différentes les unes des autres, et leur moyenne avec une bande d'intervalle. À droite, la liste de ce qu'un résultat sérieux donne : plusieurs graines, au moins cinq ; une moyenne et un intervalle par bootstrap ; la configuration complète ; les mêmes graines d'évaluation pour toutes les méthodes.](schemas/graines.png)

*À regarder : courbes inventées pour l'image, schématiques.*

---

**Et maintenant ?** Les [📝 exercices](02_exercices.md), puis ta copie du notebook. ↩ Retour à la [📘 fiche](01_fiche.md).
