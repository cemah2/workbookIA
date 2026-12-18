# B8 · RL moderne : DQN, gradient de politique, PPO et RLHF — fiche de schémas

[🏠 Accueil](../../README.md) · [📘 Fiche](01_fiche.md) · **🖼️ Schémas** · [📝 Exercices](02_exercices.md) · [💡 Indices](04_indices.md) · [✅ Solutions](05_solutions.md)

> **Le chapitre en images.** 13 images, section par section : les 10 figures et animations de la [fiche](01_fiche.md), et 3 schémas en plus.
>
> À parcourir **après** la fiche, pour fixer les idées, puis pour réviser : devant chaque image, dis ce qu'elle montre avant de lire sa légende. Les figures repliées de la fiche (celles qui répondent à un exercice) restent dans la fiche.
>
> Un schéma ne donne jamais la réponse d'un exercice, d'un ✋ ni l'issue d'un 🔮 : ses nombres, quand il en a, sont ceux de la fiche, ou un exemple que la légende annonce comme choisi.

**Sections** : [208.1](#2081--des-tables-aux-réseaux--approximation-de-fonction-états-continus-instabilité-) · [208.2](#2082--dqn--réseau-q-mémoire-de-rejeu-réseau-cible-loss-de-huber-double-dqn-) · [208.3](#2083--gradient-de-politique--politique-paramétrée-reinforce-baseline-variance-) · [208.4](#2084--acteur-critique--fonction-de-valeur-erreur-td-avantage-gae-) · [208.5](#2085--ppo--ratio-de-probabilités-objectif-clippé-entropie-environnements-vectorisés-) · [208.6](#2086--pratique-du-deep-rl--hyperparamètres-graines-évaluation-bibliothèques-de-référence-) · [208.7](#2087--rl-et-modèles-de-langue--rlhf-modèle-de-récompense-dpo-grpo-piratage-de-la-récompense-) · [208.8](#2088--limites--efficacité-en-échantillons-généralisation-sim-to-real-sécurité-)

## 208.1 · Des tables aux réseaux : approximation de fonction, états continus, instabilité ⏩

→ Dans la fiche : [208.1](01_fiche.md#2081--des-tables-aux-réseaux--approximation-de-fonction-états-continus-instabilité-)

![Trois cercles qui se chevauchent : l'approximation de fonction, un réseau à la place de la table ; le bootstrapping, une cible calculée avec la valeur estimée elle-même ; l'apprentissage off-policy, sur des transitions d'une autre politique. Au centre, où les trois se rencontrent : l'instabilité possible. Une note : avec deux sur trois, on sait l'éviter.](schemas/triade.png)

*À regarder : d'après Sutton et Barto (2018, §11.3), comme le décrit la §208.1.*

## 208.2 · DQN : réseau Q, mémoire de rejeu, réseau cible, loss de Huber, Double DQN ⏩

→ Dans la fiche : [208.2](01_fiche.md#2082--dqn--réseau-q-mémoire-de-rejeu-réseau-cible-loss-de-huber-double-dqn-)

![La boucle du DQN : environnement, réseau en ligne, mémoire de rejeu, mini-batch, réseau cible, loss et copie périodique des poids](figures/boucle_dqn.png)

*À regarder : la flèche « sans gradient » vers le réseau cible, et la copie périodique des poids : entre deux copies, la cible est figée.*

![Le max d'estimations bruitées surestime ; choisir sur un jeu d'estimations et lire la valeur sur un autre ne surestime pas](figures/surestimation.png)

*Figure de la fiche. Le max d'estimations bruitées surestime ; choisir sur un jeu d'estimations et lire la valeur sur un autre ne surestime pas.*

## 208.3 · Gradient de politique : politique paramétrée, REINFORCE, baseline, variance ⏩

→ Dans la fiche : [208.3](01_fiche.md#2083--gradient-de-politique--politique-paramétrée-reinforce-baseline-variance-)

![Estimations du gradient d'un bandit, sans baseline (nuage large, trajectoire qui erre) et avec baseline (nuage serré au même centre, trajectoire droite)](figures/anim_baseline.gif)

*Regarde la croix noire : le vrai pas, la moyenne des 200 estimations. Même centre des deux côtés, mais le nuage de gauche est bien plus étalé, et sa politique erre là où celle de droite avance (un bandit à trois bras, aux récompenses toutes positives). — [version fixe](figures/anim_baseline.png) · [pas à pas](figures/anim_baseline_pas.png) · à ton rythme dans le notebook (cellule 🎞️)*

## 208.4 · Acteur-critique : fonction de valeur, erreur TD, avantage, GAE ⏩

→ Dans la fiche : [208.4](01_fiche.md#2084--acteur-critique--fonction-de-valeur-erreur-td-avantage-gae-)

![Le poids de l'erreur TD l pas plus loin dans l'avantage GAE, pour γ = 0,99 et cinq valeurs de λ](figures/gae_lambda.png)

*À regarder : avec λ = 0, seul le pas présent compte ; avec λ = 0,95, l'avantage regarde encore à une vingtaine de pas ; avec λ = 1, jusqu'au bout de l'épisode, et la variance avec.*

## 208.5 · PPO : ratio de probabilités, objectif clippé, entropie, environnements vectorisés ⏩

→ Dans la fiche : [208.5](01_fiche.md#2085--ppo--ratio-de-probabilités-objectif-clippé-entropie-environnements-vectorisés-)

![Un terme de l'objectif clippé en fonction du ratio, pour un avantage positif et pour un avantage négatif ; les zones à gradient nul sont grisées](figures/clip_ppo.png)

*À regarder : les deux paliers plats (gris) sont les seuls endroits où le gradient s'annule ; à gauche du panneau A > 0 et à droite du panneau A < 0, la courbe garde sa pente : un écart dans la mauvaise direction est toujours corrigé. Le notebook te laisse déplacer ε et A (🎛️ après B8.19).*

![Deux copies d'un environnement vectorisé en mode next-step : après une fin d'épisode, l'appel suivant ne fait que le reset](figures/autoreset.png)

*À regarder : la case grise de chaque copie, juste après sa case rouge (la fin d'épisode) : ce pas ne fait que le reset, et c'est lui que ton rollout marquera `valid = False` ; les deux copies ne finissent pas au même moment.*

## 208.6 · Pratique du deep RL : hyperparamètres, graines, évaluation, bibliothèques de référence ⏩

→ Dans la fiche : [208.6](01_fiche.md#2086--pratique-du-deep-rl--hyperparamètres-graines-évaluation-bibliothèques-de-référence-)

![Deux colonnes. Pendant l'entraînement, les retours affichés sont joués avec exploration, par une politique qui change en route. L'évaluation, à part : la politique figée et gloutonne, des épisodes dédiés, des graines d'évaluation fixées, et plusieurs graines d'entraînement. Dessous, les sources de hasard à fixer : random, NumPy, PyTorch, et l'environnement au premier reset.](schemas/evaluer_agent.png)

*À regarder : schéma de principe ; comment résumer plusieurs graines est le ✋ de la section.*

## 208.7 · RL et modèles de langue : RLHF, modèle de récompense, DPO, GRPO, piratage de la récompense ⏩

→ Dans la fiche : [208.7](01_fiche.md#2087--rl-et-modèles-de-langue--rlhf-modèle-de-récompense-dpo-grpo-piratage-de-la-récompense-)

![Les tokens d'une réponse apparaissent un à un avec leur pénalité KL, la récompense tombe à la fin ; puis DPO compare deux réponses](figures/anim_llm_politique.gif)

*Regarde quand arrive* $r_\phi$ *: seulement à la fin, alors que la pénalité KL tombe token par token ; sous DPO, plus de récompense du tout, seulement deux réponses et leurs écarts à la référence (valeurs inventées pour l'image). — [version fixe](figures/anim_llm_politique.png) · [pas à pas](figures/anim_llm_politique_pas.png) · à ton rythme dans le notebook (cellule 🎞️)*

![RLHF, DPO et GRPO : trois façons d'aligner un modèle de langue](figures/rlhf_dpo.png)

*À regarder : la ligne du milieu n'a ni modèle de récompense ni PPO ; la ligne du bas n'a pas de critique, et sa récompense se vérifie.*

![PPO sur un modèle de récompense appris : sa note reste haute, la vraie récompense retombe, le chariot dérive vers le bord](figures/anim_goodhart.gif)

*Regarde la courbe tiretée (la vraie récompense : rester près du centre) : elle plafonne vers 20 000 pas puis retombe, alors que la note du modèle appris reste haute, et le chariot quitte la bande verte. Le RLHF miniature de 📦 B8.26, avec un modèle de récompense appris sur des trajectoires courtes près du centre. — [version fixe](figures/anim_goodhart.png) · [pas à pas](figures/anim_goodhart_pas.png) · à ton rythme dans le notebook (cellule 🎞️)*

![Une boucle de quatre boîtes : préférences humaines, modèle de récompense, politique optimisée par PPO, réponses flatteuses, et retour aux préférences collectées sur ces réponses](figures/flagornerie.png)

*À regarder : aucune boîte n'est fautive à elle seule ; un léger penchant des préférences devient un comportement, puis les nouvelles comparaisons, faites sur ces réponses, le renforcent.*

## 208.8 · Limites : efficacité en échantillons, généralisation, sim-to-real, sécurité ⏩

→ Dans la fiche : [208.8](01_fiche.md#2088--limites--efficacité-en-échantillons-généralisation-sim-to-real-sécurité-)

![Quatre cartes. L'appétit d'interactions : bien plus d'expérience qu'un humain. La généralisation : un agent souvent entraîné et évalué dans le même environnement. De la simulation au réel : frottements, délais, capteurs bruités. La sécurité : une récompense mal spécifiée qu'un agent exploite.](schemas/limites.png)

*À regarder : les quatre limites de la §208.8 ; la robustesse à un environnement changé est le 🔮 B8.23.*

---

**Et maintenant ?** Les [📝 exercices](02_exercices.md), puis ta copie du notebook. ↩ Retour à la [📘 fiche](01_fiche.md).
