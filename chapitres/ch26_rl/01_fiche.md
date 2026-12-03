# 26 · Apprentissage par renforcement — fiche de cours

> **Ce que tu sauras faire.** Écrire un agent qui apprend seul, par essais et récompenses, sans qu'on lui donne jamais la bonne réponse : un petit jeu solitaire, Flippers, puis les environnements de Gymnasium (un lac gelé, une falaise, un bâton en équilibre, le morpion). Tu écris le **Q-learning** et **SARSA**, les deux algorithmes tabulaires de référence, tu sais dire ce que règlent $\alpha$, $\gamma$ et $\varepsilon$, et pourquoi une table ne passe pas à l'échelle : c'est la porte du RL moderne (DQN, PPO, le RLHF des modèles de langage, bonus B8).

| | |
|---|---|
| **Livre** | vol. 2, ch. 26 « Reinforcement Learning », p. 1458-1557 (§26.1 à §26.10) ; annexe repliée en fin de fiche |
| **Temps total estimé** | ≈ 24 h : la fiche ≈ 1 h (ses ✋ et ses animations compris), exercices ≈ 22,3 h, 19 flashcards ≈ 0,6 h ; lecture d'origine facultative (annexe en fin de fiche) ; parcours rapide ≈ 11,8 h |
| **Prérequis** | 0A (classes, dictionnaires, générateur aléatoire de NumPy) · 0B (sommes, suite géométrique, espérance) · ch. 2 (intervalle de confiance bootstrap) · ch. 11 (bandit à bras multiples, ε-greedy, UCB) · ch. 16 (un réseau comme approximateur de fonction) · ch. 17 (softmax et température) · ch. 19 (moyenne mobile) · ch. 23 (sauvegarder et reprendre un entraînement) |
| **Fichiers du chapitre** | `02_exercices.md` (quiz, rappels, papier, réflexion, entretien) · `03_notebook.ipynb` · `04_indices.md` · `05_solutions.md` et `05_solutions.ipynb` · `06_mes_reponses.md` · `flashcards.csv` |
| **mylearn** | `rl.py` : retours, politiques gloutonne et softmax, mises à jour du Q-learning et de SARSA, boucle d'entraînement tabulaire, évaluation d'une politique, itération sur les valeurs, mémoire de rejeu ; il réutilise `bandit.py` (ch. 11) |

**Dans l'ordre 2026** : ce chapitre vient après B5 (la diffusion) et prépare B8, qui remplace la table par un réseau (DQN), apprend directement la politique (PPO) et l'applique aux modèles de langage (RLHF, DPO).

## Feuille de route

**Objectif en une phrase :** écrire un agent tabulaire qui apprend par essais et récompenses, et savoir pourquoi il converge, ou pas. **Temps :** ≈ 24 h ; parcours rapide ≈ 11,8 h.

1. ☐ **Notebook d'abord** : la mise en bouche (2 minutes, rien à écrire : un bâton qui tombe, puis qui tient).
2. ☐ **Lis** §26.1 à §26.3.4 (réponds à chaque ✋ avant de déplier) → quiz Q1 à Q4, rappel R1 → **notebook** 26.13 (FrozenLake, en image).
3. ☐ **Lis** §26.3.5 à §26.5.1 → quiz Q5 à Q7, rappel R2 → ✏️ 26.1, ∂ 26.7, 🗣️ 26.10 → **notebook** fin de la partie A (26.14 à 26.18, puis la manipulation α).
4. ☐ **Lis** §26.6 (regarde l'animation de la remontée) → quiz Q8 à Q10, rappel R3 → ✏️ 26.3, 26.5, 26.6, ∂ 26.8 → **notebook** parties B et C (la manipulation ε et τ avant 26.19).
5. ☐ **Lis** §26.7 → quiz Q11 → ✏️ 26.4 → **notebook** partie D : le 🔮 26.28 **avant** d'ouvrir l'animation de la falaise.
6. ☐ **Lis** §26.8 à §26.12 → quiz Q12 → ✏️ 26.2, 🧮 26.9, ⚖️ 26.11, 📄 26.12 → **notebook** parties E et F, puis la **partie 0** en fin de notebook : reporte tes réponses courtes.
7. ☐ **Entretien** 26.E1 à 26.E5 à voix haute, une minute chacune, puis les **flashcards** (10 min par jour jusqu'au checkpoint).

Si tu bloques : 15 minutes, puis `04_indices.md`. Les encadrés repliés et les exercices *facultatifs* se sautent sans dommage.

<details>
<summary>Quel exercice pour quelle section (tableau de correspondance)</summary>

| Section | Quiz 🧠 et rappels 🔁 | Papier ✏️ ∂ 🧮 et réflexion | Notebook | Entretien 💼 |
|---|---|---|---|---|
| 26.1 et 26.2 Pourquoi, les objectifs | Q1 | 26.11 | | |
| 26.2.1 Apprendre un nouveau jeu | Q2 | | 26.35 | |
| 26.3 à 26.3.4 La boucle agent-environnement | Q3, Q4, R1 | | 26.13 | |
| 26.3.5 La vue d'ensemble | Q5 | 26.10 | 26.26 | E3 |
| 26.3.6 Garder l'expérience | R2 | | 26.18 | |
| 26.3.7 Les récompenses | Q6 | 26.1, 26.7, 26.11 | 26.14, 26.15, 26.32 | E2 |
| 26.4 Flippers | Q7 | 26.2 | 26.17 | |
| 26.5 et 26.5.1 Le L-learning | Q7 | 26.8 | 26.16, 26.18 | |
| 26.6 à 26.6.3 Le Q-learning | Q8, Q9, R3 | 26.3, 26.5, 26.8 | 26.19 à 26.22 | E3 |
| 26.6.4 et 26.6.5 La convergence, le Q-learning en action | Q10 | 26.6, 26.8 | 26.22 à 26.27 | |
| 26.7 à 26.7.2 SARSA, la comparaison | Q11 | 26.4 | 26.28 à 26.30 | E1 |
| 26.8 La vue d'ensemble, les grandes tables | Q12 | 26.2, 26.9, 26.12 | 26.36, 26.38 | E4 |
| 26.9 Le rejeu d'expérience | Q12 | 26.12 | 26.31, 26.33 | E4 |
| 26.10 Deux applications | Q12 | | 26.37 | |
| 26.11 et 26.12 Le RL et les modèles de langage, rapporter un résultat | | 26.11 | 26.32, 26.34 | E5 |

</details>

## Objectifs d'apprentissage

À la fin de ce chapitre, tu sais :
1. **Décrire** la boucle agent-environnement (état, action, récompense, épisode, politique) et la **manipuler** avec l'API Gymnasium.
2. **Calculer** des retours totaux et actualisés, et **interpréter** le facteur d'actualisation $\gamma$.
3. **Dériver** et **appliquer à la main** les mises à jour du Q-learning et de SARSA.
4. **Implémenter** un agent tabulaire complet : politiques, mises à jour, boucle d'entraînement, itération sur les valeurs, mémoire de rejeu.
5. **Comparer** expérimentalement le Q-learning et SARSA, et **régler** $\alpha$, $\gamma$ et $\varepsilon$.
6. **Traiter** un état continu par discrétisation, et **reconnaître** les limites des tables.
7. **Mener** une expérience de RL reproductible et **rapporter** un résultat sur plusieurs graines.
8. **Situer** les méthodes d'aujourd'hui : DQN, PPO, RLHF.

> 🎯 **Où tu vas t'en servir**
> - **Mini-projet :** le volet facultatif du MP6 : ton agent de morpion entraîné contre lui-même (🔬 26.37), évalué contre minimax ; au projet final, la variante « apprentissage par renforcement » (graines d'évaluation scellées, ta `evaluate_policy`).
> - **Entretien :** « Q-learning ou SARSA ? » (💼 26.E1), « à quoi sert γ ? » (26.E2), « exploration ou exploitation ? » (26.E3), « pourquoi une mémoire de rejeu et un réseau cible ? » (26.E4), « pourquoi du RL pour les LLM ? » (26.E5).
> - **Métier :** le RL vit en recommandation, en robotique, en finance et surtout dans l'ajustement des modèles de langage ; la compétence qui sert partout est d'écrire une récompense qu'un agent malin ne peut pas détourner, et de juger un résultat sur plusieurs graines.
> - **Ce que tu sauras montrer :** une librairie `rl.py` testée, un CartPole tenu 475 pas par une simple table, et un agent de morpion qui ne perd plus contre un joueur parfait.
> - **Si tu n'as que 20 minutes ce soir :** ✏️ 26.3, 🔮 26.28, les dix premières flashcards.

## L'essentiel en 10 lignes

1. En **apprentissage par renforcement** (*reinforcement learning*, RL), un agent observe un **état**, choisit une **action**, et l'environnement lui renvoie une **récompense** et un nouvel état ; une partie complète est un **épisode**.
2. L'agent cherche une **politique** (*policy*), une règle qui choisit l'action dans chaque état, qui maximise la somme des récompenses à venir, pas la récompense immédiate.
3. Le **retour actualisé** $G_t = r_t + \gamma r_{t+1} + \gamma^2 r_{t+2} + \dots$ pondère les récompenses lointaines par $\gamma^k$ ; avec $\gamma = 1$, c'est le retour total ; l'horizon effectif est d'environ $1/(1-\gamma)$ pas.
4. Une **table Q** donne, pour chaque état et chaque action, une estimation $Q(s, a)$ du retour qu'on peut espérer en jouant $a$ dans $s$, puis en jouant au mieux.
5. Le **Q-learning** corrige $Q(s, a)$ après chaque pas : $Q(s, a) \leftarrow Q(s, a) + \alpha \cdot [r + \gamma \max_{a'} Q(s', a') - Q(s, a)]$, sans attendre la fin de l'épisode ; un état terminal ne vaut rien au-delà de sa récompense.
6. **SARSA** fait la même chose avec $Q(s', a')$, la valeur de l'action **réellement** choisie ensuite, au lieu du maximum. Il apprend ainsi la valeur de sa politique exploratoire : il est **on-policy** (*sur politique*), là où le Q-learning, qui apprend celle de la politique optimale, est **off-policy** (*hors politique*).
7. Il faut **explorer** (essayer des actions mal connues) autant qu'**exploiter** (jouer la meilleure connue) : ε-greedy choisit une action au hasard avec la probabilité $\varepsilon$, softmax tire chaque action selon $e^{Q/\tau}$.
8. Le learning rate $\alpha$ règle la part du nouveau dans chaque mise à jour : proche de 1, la table oublie tout à chaque surprise ; petit ou décroissant, elle fait la moyenne du hasard.
9. Une table ne passe pas à l'échelle : déjà $3^{16}$ codages de plateau au morpion 4 × 4 ; le **deep RL** remplace la table par un réseau, et stabilise l'apprentissage par une **mémoire de rejeu** (*replay buffer*) et un réseau cible (DQN).
10. Aujourd'hui, le RL entraîne des agents de jeux (AlphaZero), des robots et surtout des modèles de langage : le **RLHF** les ajuste sur des préférences humaines, et des méthodes plus récentes, sur des récompenses vérifiables.

![La boucle agent-environnement, avec les noms de l'API Gymnasium : l'agent envoie une action par env.step, l'environnement rend l'état suivant, la récompense, terminated, truncated et info](figures/boucle.png)

*À regarder : la carte du chapitre. Tout tient dans cette boucle ; les algorithmes ne diffèrent que par ce que l'agent fait de la flèche du bas (l'état suivant et la récompense).*

> 📐 **Conventions de la fiche** — $s$ l'état, $a$ l'action, $r$ la récompense, $s'$ l'état suivant, $t$ le numéro du pas, $\gamma$ le facteur d'actualisation, $\alpha$ le learning rate (le $\eta$ des réseaux ; la lettre du RL, déjà celle du bandit au ch. 11), $\varepsilon$ le taux d'exploration, $\pi(a \mid s)$ la probabilité qu'une politique choisisse $a$ dans $s$ : les notations de Sutton et Barto et de Gymnasium. Un écart d'indice : leur $R_{t+1}$ est notre $r_t$, la récompense de l'action du pas $t$ (celle que rend `step`) ; les deux $G_t$ sont le même retour.

---

## 26.1 · Pourquoi ce chapitre ?

L'apprentissage supervisé a besoin de la bonne réponse pour chaque exemple, l'apprentissage non supervisé n'en a besoin pour aucun. Entre les deux, beaucoup de problèmes n'ont pas de bonne réponse connue, mais on sait dire si un résultat est meilleur ou pire qu'un autre. Un robot humanoïde qui apprend à marcher : on ne sait pas écrire la suite parfaite de commandes de ses moteurs, mais on sait encourager tout ce qui le fait avancer debout et décourager le reste.

Le RL n'est pas un algorithme mais un cadre, que des dizaines d'algorithmes savent résoudre, par essais et erreurs, comme un animal qu'on dresse par récompenses (ch. 11).

## 26.2 · Les objectifs ⏩

Le RL convient quand on ne connaît pas la meilleure action, mais qu'on sait mesurer le résultat : des ascenseurs qui doivent attendre au bon étage selon l'heure, avec pour mesure l'attente des usagers ; des cultures qu'on plante plus ou moins tôt, profond et espacé. Trois traits reviennent :
- il n'y a souvent pas de réponse objectivement juste, seulement des réponses meilleures que d'autres pour le critère choisi ;
- la récompense peut n'arriver qu'à la fin, après des dizaines d'actions (une partie gagnée ou perdue) ;
- l'environnement est incertain : un adversaire qui surprend, une demande qui varie, une pluie qui manque.

> 💼 **En entreprise** — Le critère qu'on récompense **est** le problème qu'on résout : des ascenseurs récompensés sur l'attente moyenne peuvent laisser quelques usagers attendre très longtemps ; une recommandation récompensée sur les clics apprend le piège à clics. On écrit la récompense avant tout algorithme, on se demande comment un agent malin la gonflerait sans faire ce qu'on veut, et on surveille d'autres mesures (⚖️ 26.11, 🔬 26.32).

### 26.2.1 · Apprendre un nouveau jeu

Imagine qu'on apprenne le morpion à une amie sans lui dire que c'est un jeu : nous tenons le rôle de l'environnement. À chaque tour, elle reçoit le plateau, la liste des coups permis, un nombre qui récompense son dernier coup, et la consigne de chercher les plus grandes récompenses ; elle garde pour elle ses notes, ses **informations privées**. Lui laisser proposer les neuf cases, même occupées, pour qu'elle apprenne seule à éviter les coups interdits, est l'une des deux façons de traiter les coups illégaux (📦 26.35).

## 26.3 · La structure du RL ⏩

Toute la suite tient dans la boucle de la carte du chapitre, en trois temps :
1. l'agent choisit une action, d'après l'état ;
2. l'environnement l'exécute, change d'état et renvoie une récompense ;
3. l'agent se met à jour avec ce qu'il vient d'apprendre.

Le processus part d'un **état initial** ; une partie complète, du premier état au dernier, est un **épisode** ; l'entraînement enchaîne des centaines ou des milliers d'épisodes.

### 26.3.1 · Premier temps : l'agent choisit une action ⏩

L'**état** est l'ensemble des nombres qui décrivent l'environnement (dans un jeu de plateau : la position des pièces). Pour choisir, l'agent se sert de sa **politique**, une règle qui associe une action à chaque état, et de ses informations privées, qui lui servent à l'améliorer. C'est l'**environnement** qui exécute l'action.

### 26.3.2 · Deuxième temps : l'environnement répond ⏩

L'environnement remplace son état et la liste des actions possibles, et envoie une **récompense** (*reward*) : un nombre, d'autant plus grand que l'action était bonne pour le critère choisi.

### 26.3.3 · Troisième temps : l'agent se met à jour ⏩

L'agent révise ses informations privées et sa politique, puis attend le tour suivant.

> 🕰️ **Mise à jour (2026) — Gym, puis Gymnasium** — **En 2018 :** la bibliothèque de référence était Gym d'OpenAI. · **Aujourd'hui :** son successeur maintenu est **Gymnasium** (Farama Foundation). `state, info = env.reset(seed=…)` démarre un épisode ; `state, reward, terminated, truncated, info = env.step(action)` joue un pas. `terminated` : l'épisode s'est **vraiment** fini (but atteint, chute) ; `truncated` : on l'a coupé de l'extérieur (une limite de temps). La différence compte pour la cible (§26.6.1). · **Faut-il quand même l'apprendre ?** Oui : c'est la boucle de la carte, et `env.observation_space.n`, `env.action_space.n` donnent la taille de la table Q. · *Source :* [Gymnasium, Basic Usage](https://gymnasium.farama.org/v1.4.0/introduction/basic_usage/).

### 26.3.4 · Des variantes de la version simple ⏩

Un agent ou un environnement peut agir sans arrêt, de lui-même (une plante pousse pendant que le fermier agit), ou attendre qu'on le sollicite (le backgammon, chacun son tour). Le cas « tour à tour » est le plus simple à simuler, et c'est celui de tous les exercices.

### 26.3.5 · La vue d'ensemble ⏩

Les actions font passer l'environnement d'un état à un autre. Des états, des actions, des probabilités de transition $P(s' \mid s, a)$ et des récompenses forment un **processus de décision markovien** (*Markov decision process*, MDP). « Markovien » veut dire que l'état présent suffit pour prédire la suite : connaître le passé n'apprend rien de plus. C'est le cadre où le Q-learning est garanti de marcher (∂ 26.8). Un environnement est **partiellement observable** quand l'agent ne voit pas tout l'état (des cartes cachées, un capteur bruité).

Deux difficultés traversent tout le chapitre :
- l'**attribution du crédit** (*credit assignment*) : quand une partie est gagnée au 40ᵉ coup, lesquels des 40 coups ont mérité la victoire ?
- le **dilemme exploration-exploitation** : jouer le coup qu'on sait bon, ou essayer un coup mal connu qui pourrait être meilleur ? C'est le dilemme du bandit à bras multiples du ch. 11, mais avec des états.

### 26.3.6 · Garder l'expérience

L'agent peut garder la trace de chaque coup de chaque partie, avec un **score** par coup qui estime son intérêt dans cette situation, et marquer les coups jamais essayés. C'est l'idée de la table qui viendra : une case par état et par action.

### 26.3.7 · Les récompenses ⏩

Une récompense **immédiate** suit chaque action ; la récompense à **long terme** est l'objectif (gagner). La **récompense totale** d'un épisode est la somme de toutes ses récompenses. Mais une victoire tout de suite vaut-elle autant qu'une victoire dans cent coups ? On pondère souvent la récompense reçue dans $k$ pas par $\gamma^k$, avec $0 \le \gamma \le 1$ le **facteur d'actualisation** (*discount factor*).

> ✋ **Arrête-toi — une victoire dans trois pas** — Un épisode rapporte les récompenses $(0, 0, 1)$ ; avec $\gamma = 0{,}5$, combien vaut-il depuis son premier pas ?
> Écris ta réponse avant de lire la suite.
>
> <details><summary>Réponse</summary>
>
> $0 + 0{,}5 \times 0 + 0{,}5^2 \times 1 = 0{,}25$. La victoire arrive deux pas après le premier : elle compte pour $\gamma^2$ fois sa valeur.
>
> </details>

![Les poids γ^k de quatre facteurs d'actualisation : à γ = 0,4 une récompense lointaine ne compte presque plus après cinq pas, à γ = 1 elle compte entièrement](figures/poids_gamma.png)

*À regarder : la vitesse à laquelle chaque courbe tombe ; à γ = 0,95, une récompense reçue dans vingt pas compte encore pour un tiers.*

Pour un épisode de $T$ pas, le **retour** (*return*) du pas $t$ est

$$G_t = r_t + \gamma \cdot r_{t+1} + \gamma^2 \cdot r_{t+2} + \dots + \gamma^{T-1-t} \cdot r_{T-1} = \sum_{k=0}^{T-1-t} \gamma^k \cdot r_{t+k}.$$

Avec $\gamma = 1$, $G_t$ est la récompense totale qui reste à venir ; avec $\gamma = 0$, il ne reste que $r_t$. Le retour se calcule à rebours, en un seul passage : $G_{T-1} = r_{T-1}$, puis

$$G_t = r_t + \gamma \cdot G_{t+1}.$$

C'est le principe de toute la suite : la valeur d'un coup, c'est ce qu'il rapporte tout de suite, plus la valeur actualisée de ce qui vient après.

> 🧮 **Rappel maths — la somme d'une suite géométrique** — Pour $0 \le \gamma < 1$, $1 + \gamma + \gamma^2 + \dots + \gamma^{n-1} = \frac{1 - \gamma^n}{1 - \gamma}$, et la somme infinie vaut $\frac{1}{1-\gamma}$ (0B, Ex 0B.13 et 0B.14). Conséquence pratique : avec des récompenses bornées par $r_{\max}$, un retour actualisé reste fini même pour une tâche sans fin, et ne dépasse pas $\frac{r_{\max}}{1-\gamma}$. On appelle **horizon effectif** ce nombre $\frac{1}{1-\gamma}$ : à peu près le nombre de pas que l'agent « regarde » devant lui (∂ 26.7).

> ⚠️ **Piège classique — γ n'est pas une confiance** — On lit parfois que $\gamma$ mesure notre confiance dans la régularité de l'environnement : proche de 1 s'il est presque déterministe, proche de 0 s'il est chaotique. Non : $\gamma$ fait partie de l'**objectif**. Il dit combien on préfère une récompense proche à une récompense lointaine, et rend finie la somme d'une tâche sans fin. Le hasard de l'environnement se traite par des **moyennes** (le learning rate $\alpha$, les espérances de l'équation de Bellman). Un petit $\gamma$ rend l'agent myope même dans un monde parfaitement prévisible : avec $\gamma = 0{,}2$, une victoire reçue trois pas plus tard ne pèse plus que $0{,}2^3 = 0{,}008$ fois sa valeur. On commence vers $0{,}9$ et on prend souvent $0{,}99$.

On récompense le **résultat** de l'action, pas l'action elle-même. Un environnement **déterministe** répond toujours de la même façon à la même action dans le même état ; un environnement **stochastique** répond avec une part de hasard.

## 26.4 · Flippers ⏩

Pour garder l'attention sur les algorithmes, le chapitre s'exerce sur un jeu solitaire minuscule. Neuf tuiles sur une grille 3 × 3 ; chacune est vide d'un côté et marquée d'un point de l'autre. Un coup consiste à **retourner une tuile**. On part d'un plateau tiré au hasard, et on gagne quand le plateau a **exactement trois points** qui forment une ligne ou une colonne complète, toutes les autres tuiles vides : il y a donc six plateaux gagnants (les diagonales ne comptent pas). Le but : gagner en retournant le moins de tuiles possible.

![Flippers : un plateau de départ, un coup qui retourne la tuile encadrée, et les six plateaux gagnants (trois lignes, trois colonnes)](figures/flippers.png)

*À regarder : le coup du milieu ne fait qu'une chose, retourner une tuile ; le plateau de départ est à deux coups de la ligne du bas.*

Un plateau est un motif de 9 bits : il y en a $2^9 = 512$. Le nombre minimal de coups pour gagner depuis un plateau est sa distance de Hamming au plus proche des six plateaux gagnants (le nombre de tuiles qui diffèrent) : jamais plus de 6 (🔬 26.17 calcule toute la répartition).

## 26.5 · Le L-learning

Le premier algorithme du chapitre est volontairement naïf ; on l'appelle **L-learning**, « L » pour *lousy*, médiocre. Il garde une **table L** : une ligne par plateau, une colonne par tuile à retourner, toutes les valeurs à 0. Pendant une partie, l'agent joue dans chaque état l'action de plus grande valeur (au hasard entre les ex æquo). Toutes les récompenses valent 0, sauf celle du coup gagnant, d'autant plus grande que la partie est courte. À la fin de la partie, chaque coup joué reçoit le total des récompenses qui l'ont suivi, qui **remplace** la valeur de sa case. C'est un cas particulier d'une méthode connue, le contrôle de **Monte-Carlo** (attendre la fin de l'épisode et donner à chaque coup le retour réellement obtenu), avec un learning rate $\alpha = 1$ : on remplace au lieu de faire la moyenne. Sans hasard, il semble apprendre ; le 🔮 26.16 et le 🔬 26.18 te font vérifier si c'est vrai des 506 plateaux non gagnants.

### 26.5.1 · L'imprévu ⏩

Ajoutons du hasard : de temps en temps, un gros camion passe, la table tremble, et une tuile se retourne seule. Une case qui valait la valeur d'une victoire en deux coups reçoit, après une partie que le camion a rallongée, la valeur d'une victoire en cinq coups, qui **efface** la bonne ; une autre case du même état vaut alors davantage, et l'agent oublie son meilleur coup jusqu'à ce qu'un autre hasard le répare. Une seule malchance suffit à défaire ce que des centaines de parties avaient appris.

Le remède tient en une idée : au lieu de remplacer, faire la **moyenne**. Une case qui a vu cent bonnes parties et une mauvaise doit rester proche de la bonne valeur ; c'est le rôle du learning rate $\alpha$ (§26.6.1), et la manipulation α du notebook te le montre.

## 26.6 · Le Q-learning

Le **Q-learning** (« Q » pour *quality*, la qualité d'une action dans un état ; C. Watkins, 1989) garde une **table Q** de même forme que la table L, mais change trois choses : la façon de calculer la nouvelle valeur, la façon de la combiner avec l'ancienne, et la politique. Surtout, il met à jour la table **après chaque pas**, sans attendre la fin de l'épisode : il marche donc aussi pour des tâches très longues ou sans fin.

### 26.6.1 · Les valeurs Q et leur mise à jour ⏩

$Q(s, a)$ estime le retour qu'on obtiendra en jouant $a$ dans $s$, puis en jouant au mieux ensuite. Pour estimer cette suite sans l'attendre, le Q-learning regarde l'état suivant $s'$ dans sa propre table.

> ✋ **Arrête-toi — quelle valeur de s′ ?** — L'agent arrive dans $s'$, dont la ligne vaut $(0{,}2 ; 0{,}7 ; 0{,}4)$, et sa politique exploratoire jouera peut-être l'action 0 au pas suivant. Quel nombre de cette ligne résume le mieux « tout ce qui viendra, en jouant au mieux » ?
> Écris ta réponse avant de lire la suite.
>
> <details><summary>Réponse</summary>
>
> 0,7, le maximum de la ligne : $Q$ suppose qu'on jouera au mieux ensuite, quelle que soit l'action que l'exploration tirera vraiment.
>
> </details>

La meilleure valeur de la ligne de $s'$, $\max_{a'} Q(s', a')$, résume tout ce qui viendra. La **cible** de la mise à jour est donc

$$y = r + \gamma \max_{a'} Q(s', a'),$$

ce qu'on gagne tout de suite plus la valeur actualisée de la suite : connaître ce qu'on dépose aujourd'hui sur un compte et ce qu'il vaudra d'ici la fin du mois, c'est déjà connaître le solde de fin de mois. On appelle **amorçage** (*bootstrapping*) cette façon d'estimer une valeur à partir d'une autre estimation.

Puis on **mélange** la cible avec l'ancienne valeur, dans la proportion $\alpha$, le **learning rate** (le pas de la mise à jour) :

$$Q(s, a) \leftarrow (1 - \alpha) \cdot Q(s, a) + \alpha \cdot y = Q(s, a) + \alpha \cdot \delta, \qquad \delta = y - Q(s, a).$$

$\delta$ est l'**erreur TD** (erreur de différence temporelle, *temporal-difference error*) : l'écart entre ce que la table prévoyait et ce qu'elle apprend en un pas. C'est exactement la mise à jour incrémentale du bandit (ch. 11), avec la cible $y$ au lieu d'un gain observé : `incremental_update(Q[s, a], y, alpha)`. Avec $\alpha = 0$, rien ne change ; avec $\alpha = 1$, on remplace, comme le L-learning.

Exemple, avec les nombres de la figure : $Q(s, a_1) = 0{,}4$, $r = 0{,}1$, $\gamma = 0{,}8$, et la ligne de $s'$ a pour maximum 0,5, dans la colonne $a_2$. La cible vaut $0{,}1 + 0{,}8 \times 0{,}5 = 0{,}5$, l'erreur $\delta = 0{,}1$ ; avec $\alpha = 0{,}5$, la case devient $0{,}45$.

![Une mise à jour du Q-learning : dans la ligne de s, la case de l'action jouée a1 vaut 0,4 ; dans la ligne de s', le maximum 0,5 est en a2 ; la cible vaut 0,1 + 0,8 × 0,5 = 0,5 et la case devient 0,45](figures/mise_a_jour_q.png)

*À regarder : les deux cases colorées ne sont pas dans la même colonne. Le max de* $s'$ *n'a rien à voir avec l'action qu'on vient de jouer : seule la case de* $(s, a_1)$ *change.*

> ✋ **Arrête-toi — coupé ou fini ?** — Un épisode de CartPole est coupé par la limite de 500 pas alors que le bâton tient encore. Dans la cible du dernier pas, garde-t-on le terme $\gamma \max_{a'} Q(s', a')$ ?
> Écris ta réponse avant de lire la suite.
>
> <details><summary>Réponse</summary>
>
> Oui : l'épisode est coupé (`truncated`), pas fini ; l'état $s'$ avait encore un avenir. On ne retire ce terme que si $s'$ est terminal (`terminated`).
>
> </details>

> 🧮 **Rappel maths — état terminal ou épisode coupé** — Si $s'$ est **terminal** (la partie est finie), il n'y a pas de suite : la cible est $y = r$, sans le terme $\gamma \max_{a'} Q(s', a')$, quelle que soit la ligne de $s'$ dans la table. Si l'épisode a seulement été **coupé** (une limite de temps, le `truncated` de Gymnasium), on garde l'amorçage. Confondre les deux est une erreur classique (🐛 26.24) : un agent qui traite la limite de temps comme une fin apprend que le dernier état ne vaut rien.

> ⚠️ **Piège classique — α proche de 1** — Un $\alpha$ « proche de 1 », 0,9 ou 0,95, remplace presque la valeur à chaque mise à jour : on retrouve le défaut du L-learning dès que l'environnement est stochastique. Dans un environnement aléatoire, on prend un $\alpha$ petit (autour de 0,1) ou qui décroît au fil des visites ; les preuves de convergence du Q-learning supposent que $\sum_t \alpha_t$ diverge et que $\sum_t \alpha_t^2$ converge (comme $\alpha = 1/n(s, a)$, où $n(s, a)$ compte les visites de la case). Un $\alpha$ proche de 1 ne convient qu'à un environnement presque déterministe ; 🔬 26.27 mesure à partir de quel niveau de hasard il décroche.

### 26.6.2 · La politique du Q-learning ⏩

Une politique purement **gloutonne** (*greedy*), qui joue toujours la meilleure action connue, n'explore jamais : une action sous-estimée au début ne sera plus jamais essayée. Deux politiques standard mêlent exploration et exploitation.

> ✋ **Arrête-toi — la part de l'action gloutonne** — Quatre actions, ε-greedy avec $\varepsilon = 0{,}4$ : avec quelle probabilité l'agent joue-t-il sa meilleure action ?
> Écris ta réponse avant de lire la suite.
>
> <details><summary>Réponse</summary>
>
> $0{,}6 + 0{,}4/4 = 0{,}7$ : l'exploration tire parmi **toutes** les actions, la meilleure comprise.
>
> </details>

**ε-greedy.** Avec la probabilité $1 - \varepsilon$, on joue l'action de plus grande valeur ; avec la probabilité $\varepsilon$, on joue une action tirée au hasard **parmi toutes** les actions. Avec $|\mathcal{A}|$ actions, l'action gloutonne est donc jouée avec la probabilité $1 - \varepsilon + \frac{\varepsilon}{|\mathcal{A}|}$, et chacune des autres avec $\frac{\varepsilon}{|\mathcal{A}|}$. Ta fonction `epsilon_greedy_action` du ch. 11 fait exactement cela, et départage les ex æquo au hasard. On fait souvent **décroître** $\varepsilon$ : beaucoup d'exploration au début, presque plus à la fin (DQN passe de 1 à 0,1 sur son premier million d'images).

**Softmax** (ou politique de **Boltzmann**). Chaque action est tirée avec une probabilité qui croît avec sa valeur :

$$\pi(a \mid s) = \frac{e^{Q(s, a)/\tau}}{\sum_b e^{Q(s, b)/\tau}},$$

où la **température** $\tau > 0$ règle l'exploration : grande, presque uniforme ; petite, presque gloutonne. C'est la softmax du ch. 17 ; on soustrait le maximum des $Q/\tau$ avant l'exponentielle pour éviter les dépassements. Contrairement à ε-greedy, softmax explore surtout les **bonnes** actions : une action très mauvaise n'est presque jamais tirée.

![ε-greedy et softmax pour une même ligne de cinq actions : ε-greedy donne la même petite probabilité aux quatre actions non gloutonnes, softmax suit les valeurs, et devient presque gloutonne quand τ baisse](figures/politiques.png)

*À regarder : sous ε-greedy, la pire action (*$a_2$*) est tirée aussi souvent que la deuxième meilleure ; sous softmax, elle ne l'est presque jamais.*

> ⚠️ **Piège classique — ε-greedy et softmax** — Deux variantes circulent et ne sont pas les définitions standard. Une ε-greedy qui explore « parmi les **autres** actions que la meilleure » : la standard tire parmi **toutes** (✏️ 26.5 calcule l'écart), et $\varepsilon = 0{,}1$ est courant, pas « 0,01 ou moins ». Une « softmax » qui divise les valeurs par leur somme, $Q / \sum Q$ : ce n'est pas une softmax, et elle ne marche ni pour une ligne de zéros (le début de tout apprentissage), ni pour des valeurs négatives ; la vraie passe par l'exponentielle et une température. Enfin, « ε-soft » n'est pas une variante d'ε-greedy mais la famille des politiques qui donnent à chaque action au moins $\varepsilon / |\mathcal{A}|$, dont ε-greedy fait partie (Sutton et Barto, §5.4).

### 26.6.3 · Tout assembler ⏩

Un pas du Q-learning, dans l'ordre :
1. dans l'état $s$, choisir une action $a$ avec la politique (ε-greedy ou softmax) ;
2. la jouer, recevoir $r$ et $s'$ (et savoir si $s'$ est terminal) ;
3. calculer la cible $y = r + \gamma \max_{a'} Q(s', a')$ (ou $y = r$ si $s'$ est terminal) ;
4. mélanger : $Q(s, a) \leftarrow Q(s, a) + \alpha \cdot (y - Q(s, a))$ ;
5. passer à $s'$, et recommencer jusqu'à la fin de l'épisode.

$\alpha$, $\gamma$ et $\varepsilon$ se règlent par l'expérience : ils dépendent de l'environnement et de la tâche.

### 26.6.4 · L'éléphant dans la pièce ⏩

Tout cela suppose que les valeurs de l'état suivant soient justes. D'où viendraient-elles, puisque la table part de zéros ? On ne s'en préoccupe pas. Au début, l'agent joue presque au hasard ; si les récompenses sont nulles sauf à la victoire, toutes les cibles valent 0. Puis une victoire arrive : la dernière action reçoit une valeur positive. La prochaine fois qu'une action mène à l'état qui précède la victoire, sa cible contient cette valeur, multipliée par $\gamma$ : l'information **remonte** la chaîne des états.

> ✋ **Arrête-toi — jusqu'où remonte la valeur ?** — Avant de regarder l'animation : la valeur du but remonte un couloir en perdant un facteur $\gamma = 0{,}5$ à chaque case. Sept cases plus loin, en reste-t-il plus ou moins de 1 % ?
> Écris ta réponse avant de lire la suite.
>
> <details><summary>Réponse</summary>
>
> Moins : $0{,}5^7 \approx 0{,}008$, soit 0,8 %. Avec $\gamma = 0{,}5$, l'horizon effectif est de $1/(1 - 0{,}5) = 2$ pas.
>
> </details>

![Un couloir de huit cases et un but à droite ; l'agent va droit au but à chaque épisode et la table, partie de zéros, se remplit d'une case par épisode en partant du but : 1, puis 0,8, 0,64… avec γ = 0,8, jusqu'à 0,21 au départ ; 1, 0,5, 0,25… avec γ = 0,5, et presque rien au départ](figures/anim_remontee_q.gif)

*Suis le cadre orange : à chaque épisode, une seule case de plus reçoit sa valeur, celle qui précède la dernière case connue ; la couleur pâlit d'un facteur γ à chaque pas, bien plus vite en bas (γ = 0,5). — [version fixe](figures/anim_remontee_q.png) · [pas à pas](figures/anim_remontee_q_pas.png) · à ton rythme dans le notebook (cellule 🎞️)*

Dans ce couloir, l'agent va droit au but et chaque pas est mis à jour dans l'ordre : la valeur remonte d'**un pas par épisode** (✏️ 26.6). Un agent qui explore remonte plus vite, s'il repasse dans un état dont le suivant vient de recevoir une valeur. Grâce à l'exploration, chaque case finit par être visitée assez souvent, et la table **converge** vers les bonnes valeurs ; les preuves (C. Watkins et P. Dayan, 1992) demandent que chaque case soit visitée une infinité de fois et un $\alpha$ qui décroît, et la convergence est asymptotique, pas monotone : avec un $\alpha$ constant et du hasard, les valeurs fluctuent autour des bonnes.

> 🧮 **Rappel maths — l'équation de Bellman** — Les « bonnes valeurs » ont un nom : $Q^\ast(s, a)$, le meilleur retour moyen qu'on puisse espérer en jouant $a$ dans $s$. Elles vérifient l'**équation d'optimalité de Bellman** :
> $$Q^\ast(s, a) = \sum_{s'} P(s' \mid s, a) \cdot \Big[r(s, a, s') + \gamma \max_{a'} Q^\ast(s', a')\Big],$$
> où la somme est une **espérance** sur les états suivants possibles (0B, ch. 2), et où le terme $\max$ vaut 0 quand $s'$ est terminal. La cible du Q-learning est un échantillon de cette espérance : au lieu de connaître $P$, on observe une seule transition, et le taux $\alpha$ fait la moyenne de ces échantillons au fil des visites. Quand on **connaît** $P$, on peut résoudre l'équation directement, en répétant la mise à jour de Bellman sur toute la table jusqu'à ce qu'elle ne bouge plus : c'est l'**itération sur les valeurs** (*value iteration*, 🔨 26.26), la référence exacte des exercices. ∂ 26.8 montre que $Q^\ast$ est le point fixe de cette mise à jour.

Le Q-learning répond ainsi aux deux difficultés du §26.3.5 : l'attribution du crédit, par la remontée des valeurs, et l'exploration, par sa politique.

### 26.6.5 · Le Q-learning en action ⏩

Sur Flippers avec camion (une chance sur dix, à chaque coup, qu'une tuile se retourne), un Q-learning à $\alpha = 0{,}95$, $\gamma = 0{,}2$ et $\varepsilon = 0{,}1$, mesuré après 300, 3 000 et 6 000 parties, raccourcit ses parties au fil de l'entraînement, sans atteindre le minimum ; beaucoup de cases restent à 0. Tu refais cette expérience (🔬 26.25), puis tu balaies $\alpha$, $\gamma$ et $\varepsilon$ pour voir lesquels de ces réglages étaient mauvais (🔬 26.27).

## 26.7 · SARSA ⏩

Le Q-learning met à jour $Q(s, a)$ comme si l'action suivante allait être la meilleure de $s'$. Or la politique ε-greedy jouera parfois une autre action. **SARSA** (pour *State, Action, Reward, State, Action* ; G. Rummery et M. Niranjan, 1994 ; le nom vient de R. Sutton, 1996) choisit l'action suivante $a'$ **avant** la mise à jour, s'en sert, puis la joue vraiment au pas suivant.

> ✋ **Arrête-toi — la cible de SARSA** — Même transition pour les deux algorithmes, mais l'exploration a tiré dans $s'$ la **pire** action de sa ligne. La cible de SARSA est-elle plus haute, plus basse ou égale à celle du Q-learning ?
> Écris ta réponse avant de lire la suite.
>
> <details><summary>Réponse</summary>
>
> Plus basse (ou égale si toute la ligne vaut la même chose) : SARSA met $Q(s', a')$ de l'action tirée, le Q-learning le maximum de la ligne.
>
> </details>

$$Q(s, a) \leftarrow Q(s, a) + \alpha \cdot \big[r + \gamma \cdot Q(s', a') - Q(s, a)\big].$$

La seule différence avec le Q-learning est $Q(s', a')$ au lieu de $\max_{a'} Q(s', a')$. Quand $a'$ est l'action gloutonne, les deux mises à jour sont identiques.

Ce ne sont pas deux versions, dont l'une corrigerait l'autre, mais deux objectifs. Le Q-learning est **off-policy** : il apprend $Q^\ast$, la valeur de la politique gloutonne optimale, quelle que soit la politique exploratoire qui produit les données. SARSA est **on-policy** : il apprend la valeur de la politique qu'il suit, exploration comprise. Les deux regardent un seul pas en avant. Quand l'exploration coûte cher, SARSA apprend un chemin plus prudent, qui tient compte de ses propres faux pas ; le Q-learning apprend le chemin optimal, qui n'est le meilleur qu'une fois l'exploration arrêtée (🔮 26.28 et 🔬 26.29, au bord d'une falaise).

<details>
<summary>À ouvrir après le 🔮 26.28 : la falaise en images</summary>

![CliffWalking, une grille de 4 sur 12 dont la rangée du bas est une falaise entre le départ et l'arrivée ; toutes les 50 parties, le chemin glouton de SARSA (bleu, trait plein) et celui du Q-learning (orange, tireté) : le Q-learning longe la falaise dès la partie 100, SARSA monte jusqu'à la rangée du haut ; en 500 parties, le Q-learning tombe 194 fois, SARSA 53](figures/anim_falaise.gif)

*Compare les deux compteurs de chutes : le chemin du Q-learning est le plus court, mais c'est en le suivant avec* $\varepsilon = 0{,}1$ *qu'il tombe le plus souvent. — [version fixe](figures/anim_falaise.png) · [pas à pas](figures/anim_falaise_pas.png) · à ton rythme dans le notebook (cellule 🎞️)*

</details>

### 26.7.1 · SARSA en action

Sur Flippers, avec les mêmes réglages, SARSA raccourcit ses parties au moins aussi vite que le Q-learning.

### 26.7.2 · Comparer Q-learning et SARSA

Après de longs entraînements, les deux finissent proches. Pour conclure qu'un algorithme est meilleur, il faut dire ce qu'on mesure : le retour **pendant** l'entraînement (exploration comprise, le terrain de SARSA) ou celui de la politique **gloutonne**, sans exploration (le terrain du Q-learning) ; et le mesurer sur plusieurs graines (🔬 26.29). Une table de SARSA a des valeurs plus basses parce que sa cible utilise l'action tirée au lieu du maximum (le maximum du Q-learning a même tendance à surestimer) : on compare des politiques sur leurs retours, pas des tables.

## 26.8 · La vue d'ensemble ⏩

Vu de loin, le RL n'est qu'un échange de nombres : l'agent n'a besoin ni des règles ni même de savoir qu'il joue. Mais la table grandit vite : $2^9 = 512$ lignes et 9 colonnes pour Flippers ; au morpion, chaque case peut être vide, une croix ou un rond, ce qui fait au plus $3^9$ codages de plateau, dont seulement 5 478 réellement atteignables en jouant ; le morpion 4 × 4 compte déjà $3^{16}$ codages, et le go 19 × 19 un nombre de codages astronomique (✏️ 26.2 et 🧮 26.9 les comptent).

La solution : ne plus ranger les valeurs dans une table, mais les **calculer** avec une fonction apprise, un réseau de neurones qui reçoit l'état et rend un **vecteur** de valeurs, une par action ; l'agent prend le maximum. C'est le **deep RL**. Le premier succès marquant est le DQN (*Deep Q-Network*) de DeepMind, qui a appris des dizaines de jeux Atari à partir des pixels de l'écran (V. Mnih et coll., 2013 puis 2015 ; 📄 26.12). Un état continu, comme les quatre nombres de CartPole, peut aussi se **découper** en intervalles pour tenir dans une table (📦 26.36) : c'est le défi du chapitre (🏆 26.38).

## 26.9 · Le rejeu d'expérience ⏩

Un agent peut tourner en rond, ou oublier une bonne stratégie qu'il n'a pas jouée depuis longtemps, comme un musicien qui reprend son instrument après des années et refait ses vieux exercices. Le remède est le **rejeu d'expérience** (*experience replay*) : réapprendre sur des transitions déjà vécues.

> 🕰️ **Mise à jour (2026) — la mémoire de rejeu de DQN** — **En 2018 :** on rejouait des séquences entières depuis leur état de départ. · **Aujourd'hui :** DQN (2013-2015) garde dans une **mémoire de rejeu** les dernières transitions $(s, a, r, s', \text{fin})$, jusqu'à une capacité fixe, et apprend sur des mini-batches **tirés au hasard** : chaque transition sert plusieurs fois, et des transitions qui se suivent ne sont plus côte à côte. Un **réseau cible**, copie figée recopiée de temps en temps, calcule les cibles. · **Faut-il quand même l'apprendre ?** Oui : tu l'écris dans `rl.py` (🔨 26.31), il resservira au DQN de B8. · *Source :* [Mnih et coll., *Nature* 518, 2015](https://doi.org/10.1038/nature14236).

<details>
<summary>📚 Pour aller plus loin — d'où vient le rejeu, et le rejeu prioritaire (≈ 1 min)</summary>

L'idée de rejouer l'expérience vient de L.-J. Lin (1992), qui rejouait des épisodes entiers à rebours ; une mise à jour rejouée peut aussi bien baisser une valeur que la monter. Des variantes tirent plus souvent les transitions où l'erreur $\delta$ est grande : le rejeu prioritaire (T. Schaul et coll., « Prioritized Experience Replay », ICLR 2016, [arXiv:1511.05952](https://arxiv.org/abs/1511.05952)). Le réseau cible n'apparaît que dans la version de 2015 de DQN (*Nature*) ; celle de 2013 n'avait que la mémoire de rejeu.

</details>

## 26.10 · Deux applications

**Le go.** Longtemps jugé hors de portée des machines, il a été dominé par AlphaGo (DeepMind, 2016), qui apprenait d'abord sur des parties humaines et combinait un réseau de politique, un réseau de valeur et une recherche arborescente de Monte-Carlo (MCTS), puis par **AlphaGo Zero** (2017), qui n'a reçu que les règles et a tout appris en jouant contre lui-même, en près de cinq millions de parties pour la version de trois jours. Pendant l'**auto-apprentissage** (*self-play*), l'adversaire fait partie de l'environnement de chaque joueur, et les deux s'améliorent ensemble (🔬 26.37 le fait au morpion).

> 🧮 **Rappel maths — minimax, le joueur parfait** — Dans un jeu à deux joueurs, à tour de rôle et sans hasard, comme le morpion, on peut calculer l'arbre de toutes les parties possibles. **Minimax** le remonte depuis les fins de partie (gagnée, nulle ou perdue) : quand c'est à toi de jouer, une position vaut celle de ton meilleur coup (le max) ; quand c'est à l'adversaire, celle de son meilleur coup pour lui, donc du pire pour toi (le min). Le joueur qui suit ce calcul est **parfait** : il joue toujours le coup qui donne le meilleur résultat dans le pire des cas, et ne peut pas être battu. Au morpion, deux joueurs parfaits font match nul. Le notebook le fournit comme adversaire de référence (📦 26.35, 🔬 26.37) ; au go, l'arbre est bien trop grand pour ce calcul (✏️ 26.2), d'où l'auto-apprentissage. Le ch. 27 revient sur ce principe avec les jeux à somme nulle.

**L'image de synthèse.** L'équation du transport de la lumière ressemble à celle de Bellman, et a servi à apprendre où lancer les rayons utiles (K. Dahm et A. Keller, 2017).

> 🕰️ **Mise à jour (2026) — le RL après 2018** — **En 2018 :** des méthodes tabulaires de valeur, puis DQN et AlphaGo. · **Aujourd'hui :** AlphaZero (2018), puis MuZero (2020), qui apprend aussi le modèle du jeu ; ailleurs, le **gradient de politique** apprend directement la politique : **PPO** (2017) et SAC (2018), dans Stable-Baselines3 et CleanRL (B8). · **Faut-il quand même l'apprendre ?** Oui : valeur d'une action, cible amorcée, exploration et rejeu sont au cœur de toutes ces méthodes. · *Sources :* [Schulman et coll., 2017, arXiv:1707.06347](https://arxiv.org/abs/1707.06347) ; [Schrittwieser et coll., *Nature* 588, 2020, arXiv:1911.08265](https://arxiv.org/abs/1911.08265).

## 26.11 · Le RL et les modèles de langage

L'usage le plus visible du RL aujourd'hui est l'ajustement des grands modèles de langage, que B8 (§208.7) traite en entier. L'idée, dans le vocabulaire de ce chapitre : l'**état** est la conversation, l'**action** le token suivant, l'**épisode** une réponse entière, et la récompense n'arrive qu'à la fin.

![Trois chaînes côte à côte : RLHF (préférences, modèle de récompense, PPO avec une pénalité KL, modèle aligné), DPO (les mêmes paires de préférences, une référence figée, une loss supervisée, sans modèle de récompense ni rollout), GRPO (une question, plusieurs réponses, des récompenses vérifiables, un avantage de groupe, une mise à jour clippée)](../b8_rl_moderne/figures/rlhf_dpo.png)

*À regarder : la colonne du milieu. Le RLHF apprend un modèle de récompense puis fait du RL avec PPO ; DPO s'en passe et n'est plus qu'une loss supervisée ; GRPO revient au RL, avec des récompenses qu'on peut vérifier (la réponse est-elle juste ?).*

Le **RLHF** (*reinforcement learning from human feedback*, InstructGPT, 2022) entraîne un **modèle de récompense** sur des réponses classées par des personnes, puis ajuste le modèle de langage par PPO pour maximiser cette note, tenu près du modèle de départ par une pénalité KL (le terme du VAE au ch. 25). Or un agent optimise ce qu'on récompense, pas ce qu'on voulait : c'est le **piratage de la récompense** (*reward hacking*), comme ce bateau de course virtuel qui tournait en rond pour ramasser les mêmes bonus (OpenAI, 2016), ou un modèle de langage qui flatte l'évaluateur ; d'où la laisse KL, et des mesures qu'on surveille sans les récompenser (⚖️ 26.11, 💼 26.E5).

## 26.12 · Rapporter un résultat de RL

Deux entraînements qui ne diffèrent que par la graine peuvent donner des courbes très différentes. Un résultat sérieux se donne sur **plusieurs graines** (au moins cinq, souvent davantage : deux groupes de cinq graines peuvent déjà donner des courbes significativement différentes), avec une moyenne et un intervalle (le bootstrap du ch. 2), la configuration complète enregistrée, et les mêmes graines d'évaluation pour toutes les méthodes comparées (P. Henderson et coll., 2018 ; 🛠️ 26.34).

## Les pièges classiques ⚠️ (récapitulatif)

| Piège | Exemple | Ce qu'il faut faire |
|---|---|---|
| Amorcer sur un état terminal | `target = r + gamma * Q[s_next].max()` même quand la partie est finie | `target = r` si `terminated` |
| Traiter une coupure comme une fin | `done = terminated or truncated`, puis aucune valeur pour l'état suivant | n'arrêter l'amorçage que sur `terminated` ; `truncated` termine l'épisode, pas sa valeur |
| Prendre le max sur la mauvaise ligne | `Q[s].max()` au lieu de `Q[s_next].max()` | la cible regarde l'état **suivant** |
| Départager les ex æquo toujours vers la même action | `np.argmax(Q[s])` sur une table de zéros : l'agent joue toujours l'action 0 | un tirage au hasard parmi les ex æquo (`argmax_random_tie`, ch. 11) |
| Ne jamais explorer | une politique purement gloutonne | ε-greedy ou softmax, souvent avec un $\varepsilon$ qui décroît |
| Un $\alpha$ proche de 1 dans un environnement aléatoire | la table oublie tout à chaque malchance | $\alpha$ petit (≈ 0,1) ou décroissant |
| Un $\gamma$ trop petit | l'agent ne voit pas une victoire reçue cinq pas plus tard ($0{,}2^5 \approx 0{,}0003$) | $\gamma$ proche de 1 (0,9 à 0,99), sauf raison précise |
| Évaluer avec l'exploration | une politique jugée sur ses coups aléatoires, ou deux méthodes comparées avec des $\varepsilon$ différents | évaluer la politique gloutonne, à part, sur des graines fixées |
| Conclure sur une seule graine | « SARSA bat le Q-learning » après un seul entraînement | plusieurs graines, une moyenne et un intervalle |
| Des coups illégaux joués ou appris | l'agent du morpion propose une case occupée | un masque d'actions (`info["action_mask"]`) dans le choix et dans le max |
| Une récompense mal conçue | une pénalité trop forte par coup qui pousse à perdre vite, un bonus qu'on peut ramasser en boucle | récompenser le but, tester la récompense sur des comportements extrêmes |
| Comparer des valeurs Q entre méthodes | « la table de SARSA a des valeurs plus basses, donc il apprend moins » | comparer les politiques sur leurs retours, pas les tables |

## Liens avec les autres chapitres 🔗

- **0B et ch. 2** : la suite géométrique, l'espérance ; l'intervalle de confiance bootstrap pour rapporter un résultat sur plusieurs graines.
- **Ch. 11** : le bandit à bras multiples est un RL à un seul état ; `epsilon_greedy_action`, `argmax_random_tie` et `incremental_update` de ta librairie servent directement dans `rl.py`.
- **Ch. 16 et 17** : un réseau comme approximateur de fonction (le deep RL), la softmax et sa température.
- **Ch. 19** : la moyenne mobile exponentielle, qui est exactement la mise à jour à $\alpha$ constant.
- **Ch. 23** : sauvegarder et reprendre un entraînement, une configuration en JSON, la reproductibilité.
- **Ch. 25** : la pénalité KL, qu'on retrouve dans le RLHF.
- **Ch. 27** : les GAN, un autre jeu à deux joueurs qui apprennent l'un contre l'autre.
- **B8**, juste après ce chapitre dans l'ordre 2026 : DQN (ta mémoire de rejeu y resservira), gradient de politique et PPO, puis le RLHF des modèles de langage (modèle de récompense, DPO, GRPO) ; **B4** : les modèles de langage en pratique.

## Pour aller plus loin

- R. S. Sutton et A. G. Barto, *Reinforcement Learning: An Introduction*, 2ᵉ éd., MIT Press, 2018, en libre accès sur [incompleteideas.net/book/the-book-2nd.html](http://incompleteideas.net/book/the-book-2nd.html) : la référence, chapitres 2, 3 et 6 pour ce chapitre.
- C. J. C. H. Watkins et P. Dayan, « Q-learning », *Machine Learning* 8, 1992, [doi:10.1007/BF00992698](https://doi.org/10.1007/BF00992698) : l'article fondateur, avec la preuve de convergence.
- La documentation de Gymnasium, [gymnasium.farama.org](https://gymnasium.farama.org/v1.4.0/) (version 1.4.0, celle du workbook), et ses environnements FrozenLake, CliffWalking et CartPole, ceux du notebook.
- OpenAI, *Spinning Up in Deep RL*, [spinningup.openai.com](https://spinningup.openai.com/) : une introduction claire au deep RL (DQN, gradient de politique, PPO).
- P. Henderson et coll., « Deep Reinforcement Learning that Matters », AAAI 2018, [arXiv:1709.06560](https://arxiv.org/abs/1709.06560) : pourquoi une seule graine ne prouve rien en RL.

<details>
<summary>📚 Pour aller plus loin — le RL et les modèles de langage en détail (≈ 2 min)</summary>

**Le RLHF.** Un modèle de langage pré-entraîné sait prolonger un texte, pas forcément répondre utilement. On l'ajuste d'abord sur des réponses écrites par des personnes ; on leur demande ensuite de classer plusieurs réponses (4 à 9) à une même question ; on entraîne sur ces classements un modèle de récompense ; puis on ajuste le modèle de langage par PPO pour maximiser cette note, avec une pénalité KL **à chaque token** (L. Ouyang et coll., « Training language models to follow instructions with human feedback », NeurIPS 2022, [arXiv:2203.02155](https://arxiv.org/abs/2203.02155)).

**DPO, puis des récompenses vérifiables.** DPO (R. Rafailov et coll., NeurIPS 2023, [arXiv:2305.18290](https://arxiv.org/abs/2305.18290)) obtient un effet voisin directement à partir des paires de préférences, sans modèle de récompense ni boucle de RL. Pour les modèles qui raisonnent (mathématiques, code), on revient au RL avec des récompenses **vérifiables** : la réponse est-elle juste, le programme passe-t-il ses tests ? GRPO (Z. Shao et coll., « DeepSeekMath », 2024, [arXiv:2402.03300](https://arxiv.org/abs/2402.03300), introduit avec un modèle de récompense appris) compare plusieurs réponses à une même question pour estimer leur avantage, sans réseau de valeur ; DeepSeek-R1 (2025, [arXiv:2501.12948](https://arxiv.org/abs/2501.12948)) l'a appliqué à des récompenses vérifiables. Tout cela est le sujet de B8, §208.7.

**Gymnasium en détail.** Gym (OpenAI, 2016) n'est plus maintenu depuis 2022 ; Gymnasium a repris son API et l'a corrigée : `reset` rend `(state, info)` et accepte une graine, `step` rend cinq valeurs au lieu de quatre (l'ancien `done` est séparé en `terminated` et `truncated`). Les anciens codes `done = True` à la limite de temps sont la source du piège « traiter une coupure comme une fin ».

</details>

<details>
<summary>📖 Si tu lis Glassner — chapitre 26 (vol. 2, p. 1458-1557)</summary>

**Correspondance.** Les sections 26.1 à 26.10 de la fiche portent les numéros du livre (100 pages sans une équation : tout passe par des schémas et des tableaux de nombres) ; la fiche donne pour chaque idée la formule et la notation de Sutton et Barto. Les §26.11 et §26.12 n'existent pas dans le livre (2018). Le livre appelle **TFR** (*total future reward*) le retour à $\gamma = 1$ et **DFR** (*discounted future reward*) le retour actualisé, et la récompense reçue après l'action du pas $t$ sa récompense « immédiate ». Ses exemples, que la fiche reprend sans les attribuer : le robot qui marche (p. 1461), les ascenseurs et les cultures (p. 1462-1463), l'amie qui apprend le morpion (p. 1463-1469), la boucle en trois temps (fig. 26.4, p. 1470), le tableau des agents libres et déclenchés (peintre, cuisinier et minuteur, backgammon, p. 1476-1478), la télécommande (p. 1484), la partie de 10 coups pesée par sept valeurs de $\gamma$ (fig. 26.12 à 26.14, p. 1487-1489, que reproduit 🎨 26.15), Flippers (p. 1490-1491), le L-learning avec des récompenses qui semblent suivre $1/\sqrt{n}$ et deux plateaux bien joués après 6 000 parties (fig. 26.23 à 26.26, p. 1492-1505), le camion qui fait passer une case de 0,7 à 0,44 (fig. 26.27 et 26.28, p. 1505-1509), le compte en banque (p. 1511), le Q-learning sur Flippers ($\alpha = 0{,}95$, $\gamma = 0{,}2$, $\varepsilon = 0{,}1$, parties coupées à 100 coups, chacun des 512 plateaux joué 10 fois ; après 300, 3 000 et 6 000 parties, des parties de 36, 20 puis 18 coups au plus, p. 1521-1531), SARSA (après 6 000 parties, 14 coups au plus, p. 1535-1543), la comparaison sur 100 000 parties (3,2 coups pour le Q-learning, 2,8 pour SARSA, fig. 26.58 à 26.60, p. 1545-1547, que reproduit 🎨 26.30), le musicien et le rejeu (p. 1550-1551), le go (p. 1551-1552), le rendu de rayons (p. 1552-1554).

**Le livre, corrigé.** Les encadrés de la fiche d'origine, résumés ; le texte complet est dans `annexes/errata_livre.md#ch26`.

> ⚠️ **Le livre, corrigé — MDP et observabilité** — p. 1478 : les actions ne sont pas des « transitions » (le passage d'un état à un autre, que l'action provoque avec une certaine probabilité), le cadre du MDP est justement celui où le Q-learning est garanti de marcher, et l'observabilité partielle vient de ce que l'agent ne peut pas voir, pas de variables qu'on choisit de cacher (§26.3.5).

> ⚠️ **Le livre, corrigé — ce que mesure γ** — p. 1485 : $\gamma$ n'est pas une confiance dans la régularité de l'environnement, c'est une partie de l'objectif ; avec le $\gamma = 0{,}2$ du livre pour Flippers, une victoire trois pas plus loin ne pèse que 0,008 (piège du §26.3.7).

> ⚠️ **Le livre, corrigé — le L-learning a un nom** — p. 1492-1505 : c'est du contrôle de Monte-Carlo avec $\alpha = 1$ ; son nom n'existe pas dans la littérature, son principe si (§26.5).

> ⚠️ **Le livre, corrigé — α proche de 1** — p. 1513 : le livre conseille 0,9 ou 0,99 et utilise $\alpha = 0{,}95$ partout ; dans un environnement aléatoire, on prend un $\alpha$ petit ou décroissant (piège du §26.6.1).

> ⚠️ **Le livre, corrigé — ε-greedy et softmax** — p. 1515-1516 : ε-greedy tire parmi **toutes** les actions, avec $\varepsilon$ souvent 0,1 ; la « softmax » $Q / \sum Q$ n'en est pas une ; « ε-soft » est une famille, pas une variante (piège du §26.6.2).

> ⚠️ **Le livre, corrigé — la convergence** — p. 1520 : pas « graduellement à coup sûr » ; il faut visiter chaque case une infinité de fois avec un $\alpha$ décroissant, et la convergence est asymptotique (§26.6.4).

> ⚠️ **Le livre, corrigé — Flippers en chiffres** — p. 1521 : « la plupart des plateaux en 3 ou 4 coups » est vrai de justesse (🔬 26.17) ; $\gamma = 0{,}2$ justifié par « 20 % de confiance » ; des valeurs Q jusqu'à 1,85 alors qu'avec des récompenses d'au plus 1 et $\gamma = 0{,}2$ aucune ne peut dépasser 1,25 : la récompense réellement utilisée n'est pas donnée.

> ⚠️ **Le livre, corrigé — un « défaut » du Q-learning ?** — p. 1532 et 1546 : le max n'est pas une erreur que SARSA corrigerait ; off-policy et on-policy sont deux objectifs (§26.7).

> ⚠️ **Le livre, corrigé — les chiffres de la comparaison** — p. 1543-1547 : 11 dans le texte, 15 sur la figure, puis 12 ou 11 ; les courbes de la fig. 26.58 se croisent vers 3 000 parties ; un écart final d'un tiers de coup, pas « presque un demi » ; si l'exploration n'est pas coupée pendant les parties de mesure (p. 1522), on compare chaque agent en explorant, le terrain de SARSA (§26.7.2).

> ⚠️ **Le livre, corrigé — des tables mal comptées** — p. 1548 : le morpion 4 × 4 a 16 colonnes, pas 9 ; $3^{169} \approx 4 \times 10^{80}$, soit quelques univers, pas « un milliard » (§26.8).

> ⚠️ **Le livre, corrigé — ce que rend un DQN, et AlphaGo** — p. 1549 : un DQN rend un vecteur de valeurs, une par action, pas « un numéro de coup et sa valeur » ; AlphaGo n'approchait pas de table Q (réseaux de politique et de valeur, MCTS) (§26.8, §26.10).

> ⚠️ **Le livre, corrigé — références** — « Sutton et Baro, 2017 » : A. G. Barto, 2ᵉ édition de 2018 ; Dahm et Keller : arXiv 1701.07403 (pas 1712.07403) ; Levinovitz dans *Wired* : 2014, pas 2017.

Le livre décrit aussi le rejeu d'expérience comme des séquences rejouées depuis leur état de départ, qui donneraient à chaque action rejouée un petit coup de pouce (p. 1551) ; une mise à jour rejouée peut aussi bien baisser une valeur (🕰️ du §26.9).

**Coquilles et renvois.** Voir `annexes/errata_livre.md#ch26`.

</details>
