# Checkpoint VI · Synthèse de la partie VI — Génératif et apprentissage par renforcement

> Une page à revoir avant l'examen blanc, puis avant le projet final. Dans l'ordre conseillé 2026, ce checkpoint clôt le bloc « génératif + RL moderne » : ch. 25, 27, B5, puis 26, B8, avec B6 et l'atelier du ch. 28 en route. Compte environ 90 minutes : redessine d'abord la carte mentale, de mémoire, regarde le film de la partie, récite les formules en cachant les colonnes de droite, puis relis les tableaux et dis le vocabulaire à voix haute (mode d'emploi en fin de page).

**Les chapitres du bloc en une phrase chacun**

- **25. Autoencodeurs et VAE** : un réseau qui recopie son entrée à travers un goulot invente son propre code ; le VAE rend ce code probabiliste (une moyenne et une variance par latent), le tire par reparamétrisation et le régularise par une KL vers $\mathcal{N}(\mathbf{0}, \mathbf{I})$, ce qui en fait un générateur.
- **27. GAN** : un générateur et un discriminateur s'entraînent l'un contre l'autre ; l'équilibre (le discriminateur répond ½ partout) est rarement atteint proprement : instabilité, effondrement de mode, et une évaluation par des mesures comme la distance de Fréchet.
- **B5. Diffusion** : détruire une image en mille petits pas de bruit est facile, apprendre à prédire ce bruit aussi ; générer, c'est partir d'un bruit pur et débruiter pas à pas (DDPM), ou en moins de pas (DDIM).
- **26. Apprentissage par renforcement** : un agent apprend par essais et récompenses, sans exemples corrigés ; le Q-learning et SARSA estiment, après chaque pas, la valeur de chaque action dans chaque état, avec un compromis permanent entre explorer et exploiter.
- **B8. RL moderne** : un réseau remplace la table (DQN), ou l'on apprend la politique elle-même (gradient de politique, PPO et son clip) ; le RLHF applique PPO à un modèle de langue, sous la laisse d'une KL.
- **28. Atelier « gradient par rapport à l'entrée »** et **29. Datasets**, en rappel : un réseau gelé sert d'instrument de mesure (filtres, matrice de Gram) ; avant d'entraîner, on juge et on documente les données (licence, retraits, fuites, data card). Les bonus lus en route (B1 à B4, B7, B6) reviennent en rappel : l'attention de B3 est dans l'examen.

## 1. Carte mentale

Commence par la carte à trous : redessine-la sur papier, de mémoire, en remplissant les douze blancs, puis ouvre la carte complète, repliée en dessous, pour comparer.

![La carte de la partie VI à trous : les huit blocs et leurs flèches, douze blancs numérotés de (1) à (12)](figures/carte_a_trous.png)

*À regarder : les flèches sans blanc ; chacune se justifie par un exemple, et c'est cet exemple qu'il faut savoir dire.*

<details><summary><b>La carte complète</b> : ne l'ouvre qu'une fois les douze blancs remplis</summary>

![Schéma : Carte mentale (carte Mermaid rendue en image)](figures/mermaid_carte_mentale.png)

<details><summary>Source Mermaid du schéma (GitHub la dessine aussi)</summary>

```mermaid
flowchart TD
  AE["Représenter (ch. 25)<br/>autoencodeur, goulot<br/>espace latent, débruitage"]
  VAE["Générer en régularisant (ch. 25)<br/>VAE : μ, log σ², reparamétrisation<br/>reconstruction + β · KL"]
  GAN["Générer par un jeu (ch. 27)<br/>G contre D, BCE<br/>D* = p_data / (p_data + p_g)"]
  DIF["Générer en débruitant (B5)<br/>prédire le bruit, ᾱ_t<br/>DDPM, DDIM, guidance"]
  EV["Évaluer un générateur (ch. 27, B5)<br/>distance de Fréchet<br/>modes couverts, mémorisation"]
  RL["Agir (ch. 26)<br/>récompense, γ, table Q<br/>Q-learning, SARSA, exploration"]
  DRL["Agir en grand (B8)<br/>DQN, gradient de politique<br/>PPO et son clip, RLHF"]
  DATA["Les données (ch. 29)<br/>licence, audit, fuites<br/>décalage, data card"]
  AE --> VAE --> DIF
  GAN --> DIF
  VAE --> EV
  GAN --> EV
  DIF --> EV
  RL --> DRL
  DRL -.->|"une KL qui retient le modèle"| VAE
  DATA --> AE
  DATA --> GAN
  DATA --> RL
```

</details>

</details>

Redessine-la de mémoire, puis compare : chaque flèche doit pouvoir se justifier par un exemple (« le débruiteur du ch. 25 devient le réseau de B5, qui prédit le bruit à tous les niveaux » ; « le RLHF de B8 retient la politique par une KL, comme le VAE retient son encodeur par une KL vers le prior »).

## 2. Le film de la partie

Sept animations des chapitres du bloc, à regarder dans l'ordre. Avant de lire la légende, dis à voix haute ce que montre chacune : si tu sais la raconter en deux phrases, la notion tient.

**25 · La reparamétrisation**

![Animation : les tirages ε restent fixes, le nuage z = μ + σ ε bouge avec μ et σ, le gradient remonte vers μ et σ, jamais vers ε](../../chapitres/ch25_autoencodeurs/figures/anim_reparametrisation.gif)

*Regarde le point orange : il ne bouge pas à gauche, c'est μ et σ qui le déplacent ; le hasard est tiré une fois, tout le reste se dérive. — [version fixe](../../chapitres/ch25_autoencodeurs/figures/anim_reparametrisation.png) · [pas à pas](../../chapitres/ch25_autoencodeurs/figures/anim_reparametrisation_pas.png) · à ton rythme dans le notebook du chapitre (cellule 🎞️)*

**27 · Un GAN apprend une gaussienne**

![Animation : l'histogramme des faux glisse vers celui des vrais, D(x) s'aplatit vers ½, la loss de D se pose sur 2 ln 2](../../chapitres/ch27_gan/figures/anim_gan_1d.gif)

*Regarde la loss de D : collée à 1,386 dès l'epoch 5, alors que les faux n'ont pas fini de se recaler ; la loss ne dit pas la qualité. — [version fixe](../../chapitres/ch27_gan/figures/anim_gan_1d.png) · [pas à pas](../../chapitres/ch27_gan/figures/anim_gan_1d_pas.png) · à ton rythme dans le notebook du chapitre (cellule 🎞️)*

**B5 · Bruiter, puis débruiter**

![Animation : en haut, un chiffre se noie dans le bruit ; en bas, un U-Net remonte depuis un bruit pur, x_t à gauche, l'estimation x̂₀ à droite](../../chapitres/b5_diffusion/figures/anim_bruiter_debruiter.gif)

*Regarde la rangée du bas : l'estimation x̂₀ devient un chiffre net bien avant x_t ; c'est elle que chaque pas DDPM utilise. — [version fixe](../../chapitres/b5_diffusion/figures/anim_bruiter_debruiter.png) · [pas à pas](../../chapitres/b5_diffusion/figures/anim_bruiter_debruiter_pas.png) · à ton rythme dans le notebook du chapitre (cellule 🎞️)*

**26 · Les valeurs Q remontent depuis le but**

![Animation : un couloir de huit cases ; la table Q se remplit d'une case par épisode en partant du but, pour γ = 0,8 et γ = 0,5](../../chapitres/ch26_rl/figures/anim_remontee_q.gif)

*Suis le cadre orange : une seule case de plus par épisode reçoit sa valeur, qui pâlit d'un facteur γ à chaque pas, bien plus vite en bas (γ = 0,5). — [version fixe](../../chapitres/ch26_rl/figures/anim_remontee_q.png) · [pas à pas](../../chapitres/ch26_rl/figures/anim_remontee_q_pas.png) · à ton rythme dans le notebook du chapitre (cellule 🎞️)*

**B8 · PPO apprend CartPole**

![Animation : CartPole joué par un agent PPO après 0, 20 000 et 100 000 pas, à côté de sa courbe de retour](../../chapitres/b8_rl_moderne/figures/anim_progres_cartpole.gif)

*Regarde la courbe pendant que le chariot joue : à 20 000 pas, il tient des centaines de pas, irrégulièrement ; à 100 000, les 500 à chaque épisode. — [version fixe](../../chapitres/b8_rl_moderne/figures/anim_progres_cartpole.png) · [pas à pas](../../chapitres/b8_rl_moderne/figures/anim_progres_cartpole_pas.png) · à ton rythme dans le notebook du chapitre (cellule 🎞️)*

**B8 · Goodhart : la récompense apprise piratée**

![Animation : PPO sur un modèle de récompense appris ; la note apprise reste haute, la vraie récompense retombe, le chariot dérive vers le bord](../../chapitres/b8_rl_moderne/figures/anim_goodhart.gif)

*Compare les deux courbes : la vraie récompense (tirets) plafonne puis retombe pendant que la note apprise reste haute ; c'est le piratage de la récompense. — [version fixe](../../chapitres/b8_rl_moderne/figures/anim_goodhart.png) · [pas à pas](../../chapitres/b8_rl_moderne/figures/anim_goodhart_pas.png) · à ton rythme dans le notebook du chapitre (cellule 🎞️)*

**B3 · L'attention, en rappel**

![Animation : la phrase « le chat que Marie a adopté dort », chaque mot remplit sa ligne de la carte d'attention 7 × 7](../../chapitres/b3_transformers/figures/anim_attention.gif)

*Suis la ligne orange de la carte : chaque mot distribue un poids total de 1, et « dort » en met 0,60 sur « chat ». — [version fixe](../../chapitres/b3_transformers/figures/anim_attention.png) · [pas à pas](../../chapitres/b3_transformers/figures/anim_attention_pas.png) · à ton rythme dans le notebook du chapitre (cellule 🎞️)*

## 3. Fiche d'une page : les 20 formules clés

| # | Notion | Formule | Ce qu'il faut savoir dire | Ch. | `mylearn` |
|---|---|---|---|---|---|
| 1 | Reparamétrisation | $\mathbf{z} = \boldsymbol{\mu} + e^{\frac{1}{2}\log\boldsymbol{\sigma}^2} \odot \boldsymbol{\varepsilon}$, $\boldsymbol{\varepsilon} \sim \mathcal{N}(\mathbf{0}, \mathbf{I})$ | le hasard devient une entrée : le gradient remonte vers $\boldsymbol{\mu}$ et $\log\boldsymbol{\sigma}^2$ ; $\partial z / \partial \log\sigma^2 = \frac{1}{2}\sigma\varepsilon$ | 25 | `vae.reparameterize`, `reparameterize_backward` |
| 2 | KL gaussienne | $\frac{1}{2}\sum_j(\mu_j^2 + \sigma_j^2 - 1 - \ln\sigma_j^2)$ | nulle pour $\mu = 0$, $\sigma = 1$ ; une variance minuscule coûte cher | 25 | `vae.gaussian_kl`, `gaussian_kl_grad` |
| 3 | Loss du VAE | $L = \underbrace{\textstyle\sum_{\text{pixels}} \text{BCE}}_ {\text{rec}} + \beta\ \mathrm{KL}$, par image | la reconstruction **sommée** sur les pixels ; moyennée, elle cache un β de 784 | 25 | |
| 4 | Interpolation sphérique | $\text{slerp}(\mathbf z_0, \mathbf z_1; t) = \frac{\sin((1-t)\Omega)}{\sin\Omega}\mathbf z_0 + \frac{\sin(t\Omega)}{\sin\Omega}\mathbf z_1$ | en grande dimension, les tirages gaussiens vivent sur une coquille : la ligne droite passe par un centre trop « vide » | 25 | `vae.interpolate_latents` |
| 5 | Retour actualisé | $G_t = \sum_{k \ge 0} \gamma^k r_{t+k+1}$, au plus $\frac{r_{\max}}{1 - \gamma}$ | horizon effectif $\approx \frac{1}{1-\gamma}$ ; $\gamma$ fait partie de l'objectif | 26 | `rl.discounted_return`, `returns_to_go` |
| 6 | Q-learning | $Q(s,a) \leftarrow Q(s,a) + \alpha \cdot [r + \gamma \max_{a'} Q(s', a') - Q(s,a)]$ | off-policy ; cible $r$ seule sur un état **terminal** (pas sur une troncature) | 26 | `rl.q_learning_update` |
| 7 | SARSA | $Q(s,a) \leftarrow Q(s,a) + \alpha \cdot [r + \gamma \cdot Q(s', a') - Q(s,a)]$ | on-policy : l'action $a'$ réellement choisie, exploration comprise | 26 | `rl.sarsa_update` |
| 8 | ε-greedy | gloutonne avec $1 - \varepsilon + \frac{\varepsilon}{K}$, chaque autre $\frac{\varepsilon}{K}$ | le tirage au hasard peut tomber sur la gloutonne ; égalités départagées au hasard | 11, 26 | `bandit.epsilon_greedy_action` |
| 9 | Bellman | $Q^\ast(s,a) = \mathbb{E}[r + \gamma \max_{a'} Q^\ast(s', a')]$ | le point fixe que vise le Q-learning ; l'itération sur les valeurs le calcule quand on connaît le modèle | 26 | `rl.value_iteration` |
| 10 | Losses d'un GAN | $L_D = -\ln D(\mathbf{x}) - \ln(1 - D(G(\mathbf{z})))$ ; $L_G = -\ln D(G(\mathbf{z}))$ (non saturante) | à l'équilibre : $D = \frac{1}{2}$, $L_D = 2\ln 2 \approx 1{,}39$, $L_G = \ln 2 \approx 0{,}69$ | 27 | |
| 11 | Discriminateur optimal | $D^\ast(\mathbf{x}) = \frac{p_{\text{data}}(\mathbf{x})}{p_{\text{data}}(\mathbf{x}) + p_g(\mathbf{x})}$ | maximiser $a\ln y + b\ln(1-y)$ point par point | 27 | |
| 12 | Distance de Wasserstein 1D | $W_1 = \frac{1}{n}\sum_i \lvert u_{(i)} - v_{(i)} \rvert$ (échantillons triés, même taille) | une distance entre deux lois qui reste informative quand elles ne se recouvrent pas | 27 | `gen_metrics.wasserstein_1d` |
| 13 | Distance de Fréchet | $\lVert \boldsymbol\mu_1 - \boldsymbol\mu_2 \rVert^2 + \operatorname{Tr}(\boldsymbol\Sigma_1 + \boldsymbol\Sigma_2 - 2(\boldsymbol\Sigma_1\boldsymbol\Sigma_2)^{1/2})$ | sur les features d'un classifieur (FID : Inception v3) ; dépend de l'extracteur et du nombre d'images | 27 | `gen_metrics.frechet_distance` |
| 14 | Matrice de Gram | $G = \frac{1}{CHW} F F^\top$, $C \times C$ | garde les co-activations, oublie les positions : une texture, un style | 28 | |
| 15 | Forme fermée du bruitage | $\mathbf x_t = \sqrt{\bar\alpha_t} \cdot \mathbf x_0 + \sqrt{1 - \bar\alpha_t} \cdot \boldsymbol{\varepsilon}$, $\bar\alpha_t = \prod_{s \le t}(1 - \beta_s)$ | on bruite n'importe quelle image au pas $t$ en un seul tirage ; $\bar\alpha_t$ est la part de variance qui vient de l'image | B5 | `diffusion.noise_schedule`, `q_sample` |
| 16 | Un pas DDPM | $\mathbf x_{t-1} = \frac{1}{\sqrt{\alpha_t}}\big(\mathbf x_t - \frac{\beta_t}{\sqrt{1 - \bar\alpha_t}} \cdot \boldsymbol\varepsilon_\theta\big) + \sigma_t \mathbf{z}$, $\mathbf{z} = \mathbf{0}$ au dernier pas | le réseau prédit le bruit ; $\hat{\mathbf{x}}_ 0 = (\mathbf x_t - \sqrt{1 - \bar\alpha_t} \cdot \boldsymbol\varepsilon_\theta)/\sqrt{\bar\alpha_t}$ ; $T$ passes l'une après l'autre | B5 | `diffusion.ddpm_step`, `predict_x0_from_eps` |
| 17 | Cible DQN | $y = r + \gamma \cdot (1 - d) \cdot \max_{a'} Q_{\bar\theta}(s', a')$ | la cible du Q-learning, calculée par un réseau cible figé ; $d = 1$ seulement si `terminated` | B8 | |
| 18 | Objectif clippé de PPO | $\min\big(\rho_t \hat A_t,\ \operatorname{clip}(\rho_t, 1 - \varepsilon, 1 + \varepsilon) \cdot \hat A_t\big)$, $\rho_t = \pi_\theta / \pi_{\text{old}}$ | gradient nul seulement quand l'écart améliore déjà l'objectif ; plusieurs epochs sur le même rollout | B8 | `deep_rl.clipped_surrogate` |
| 19 | Mémoire d'un dataset | $N \times H \times W \times C \times$ (octets par valeur) | `uint8` sur le disque, `float32` par mini-batch | 29 | |
| 20 | Référence majoritaire | accuracy $= \max_c n_c / N$ | à battre avant toute chose ; le recall de la classe rare dit le reste | 29 | |

## 4. Comparer les modèles génératifs

![Trois façons de générer : VAE et GAN en une passe, diffusion en T passes ; fidélité, diversité et vitesse notées par des points](../../annexes/figures/trois_facons_de_generer.png)

*À regarder : aucune des trois familles n'a les trois points forts à la fois ; la diffusion paie sa qualité en passes du réseau (la figure revient dans `annexes/quel_modele_quand.md`).*

| | Autoencodeur | VAE | GAN | Diffusion |
|---|---|---|---|---|
| **Objectif** | recopier l'entrée à travers un goulot | maximiser une borne de la vraisemblance (l'ELBO) | tromper un discriminateur | retirer un bruit ajouté pas à pas |
| **Loss** | reconstruction | reconstruction + β · KL | BCE de $D$ et de $G$ (ou variantes : Wasserstein) | erreur quadratique sur le bruit prédit, $\lVert \boldsymbol{\varepsilon} - \boldsymbol\varepsilon_\theta(\mathbf x_t, t) \rVert^2$ |
| **Génère ?** | mal : son espace latent a des trous | oui : décoder $\mathbf{z} \sim \mathcal{N}(\mathbf{0}, \mathbf{I})$ | oui, en une passe | oui, en $T$ pas (1 000 pour DDPM, 20 à 50 pour DDIM) |
| **Forces** | compression, débruitage, anomalies | stable, espace latent régulier, interpolations | images nettes, génération rapide | qualité et diversité, entraînement stable |
| **Faiblesses** | pas un générateur | images floues, effondrement du posterior si β trop grand | instable, effondrement de mode, pas de vraisemblance | génération lente, coûteuse |
| **Mesures** | erreur de reconstruction, PSNR | reconstruction et KL séparées | distance de Fréchet, classes couvertes, voisins (mémorisation) | distance de Fréchet, et les mêmes contrôles |

## 5. L'apprentissage par renforcement, des tables à PPO

- **La boucle** : `state, info = env.reset(seed=…)`, puis `state, reward, terminated, truncated, info = env.step(action)` jusqu'à `terminated or truncated`. `terminated` : l'épisode est vraiment fini (pas d'amorçage) ; `truncated` : coupé de l'extérieur (on amorce quand même).
- **Le retour** : la somme des récompenses actualisées par $\gamma$ ; un petit $\gamma$ rend l'agent myope : l'avenir compte peu.
- **Bellman → Q-learning, SARSA** : une mise à jour après chaque pas, vers la cible $r + \gamma \cdot$(max, ou action choisie). Off-policy contre on-policy ; au bord d'une falaise, SARSA apprend le chemin prudent.
- **Explorer** : ε-greedy (souvent décroissant), softmax, ou une table initialisée de façon optimiste.
- **Régler** : $\alpha$ petit ou décroissant si l'environnement est aléatoire ; $\gamma$ entre 0,9 et 0,99 ; plusieurs graines et un intervalle pour rapporter un résultat.
- **Au-delà des tables (B8)** : quand les états ne tiennent plus dans une table (CartPole a des états continus), un réseau remplace la table. **DQN** garde la cible du Q-learning et la stabilise par une mémoire de rejeu et un réseau cible (Double DQN corrige la surestimation).
- **Apprendre la politique elle-même** : le gradient de politique (REINFORCE) pousse les actions suivies d'un bon retour ; une **baseline** (un critique $V(s)$) réduit sa variance, et l'**avantage** $\hat A$ (erreur TD, GAE) dit si l'action a fait mieux que prévu.
- **PPO** : plusieurs epochs sur un même rollout grâce au ratio $\rho = \pi_\theta / \pi_{\text{old}}$ et à l'objectif clippé ($\varepsilon = 0{,}2$) ; on lit à chaque itération la KL approchée, la fraction clippée, l'entropie et la variance expliquée du critique.
- **RLHF** : un modèle de récompense appris de préférences (Bradley-Terry), puis PPO sous une pénalité KL vers le modèle de départ ; DPO s'en passe, GRPO se passe du critique. Le piège : optimiser trop longtemps une récompense apprise (Goodhart).

## 6. En rappel : le gradient par rapport à l'entrée (ch. 21 et 28)

Un même geste, quatre usages (l'atelier du ch. 28 est facultatif, sauf sa partie A, les hooks, et la matrice de Gram) : on **gèle** le réseau et l'on dérive par rapport à l'**image**.

| Usage | Ce qui monte ou descend | Ch. |
|---|---|---|
| Exemple adversarial (FGSM) | la loss **monte**, en un pas $\varepsilon\ \operatorname{sign}(\nabla_{\mathbf{x}} L)$ | 21 |
| Visualiser un filtre ou une couche | son activation **monte**, à partir d'un bruit | 28 |
| Deep dream | les activations de plusieurs couches **montent**, à partir d'une photo | 28 |
| Transfert de style | les écarts de contenu et de style **descendent** | 28 |

Les réglages qui comptent : `requires_grad_(False)` sur les poids et `requires_grad_(True)` sur l'image, `model.eval()`, l'optimiseur qui ne reçoit que `[x]`, la normalisation d'ImageNet **dans** la passe avant, les pixels ramenés dans $[0, 1]$ après chaque pas.

## 7. Check-list d'un dataset

![Check-list d'un dataset : huit questions avant d'entraîner, en trois familles (le droit et l'histoire, ce qu'il contient, ce qu'il permet de mesurer)](../../chapitres/ch29_datasets/figures/checklist_dataset.png)

*À regarder : chaque case a sa commande (« Comment le voir ») et ses exercices du ch. 29 ; c'est la même check-list que l'étape PF.3 du projet final.*

Deux questions s'ajoutent quand les données montrent des **personnes** (des visages, des voix, des textes) : leurs droits (RGPD, consentement, droit à l'image), et une **data card** qui écrit ce que tu as trouvé (provenance, contenu, licence, usage prévu, limites et biais, téléchargement vérifié par une révision figée et un SHA-256).

## 8. Les pièges de la partie

| Piège | Symptôme | La règle |
|---|---|---|
| Amorcer sur un état terminal | des valeurs Q fausses près de la fin des épisodes | cible $r$ seule si `terminated` ; amorcer si seulement `truncated` |
| `detach` oublié à l'étape de $D$ | « Trying to backward through the graph a second time », ou $G$ poussé par la loss de $D$ | `D(fake.detach())` pour $D$, `D(fake)` avec le label 1 pour $G$ |
| La KL mal pondérée | images floues (β trop grand, ou reconstruction **moyennée** sur les pixels), ou espace latent troué (KL oubliée) | reconstruction sommée sur les pixels ; régler β en lisant les deux termes |
| La loss « idéale » 0,5 | arrêter ou juger un GAN sur sa loss | à l'équilibre $2\ln 2$ et $\ln 2$ ; juger sur des échantillons et une distance de Fréchet |
| La normalisation d'ImageNet oubliée | couleurs fausses, transfert de style délavé | `model((x - mean) / std)` dans la passe avant, pixels dans $[0, 1]$ |
| `log_var` lu comme $\log\sigma$ | une KL et des tirages faux | $\sigma = e^{\frac{1}{2}\log\sigma^2}$ |
| Un score de test trop beau | 99 à 100 % sur une tâche difficile | doublons, groupes, colonne fuyante, choix faits sur le test |
| `alpha_bars[t]` sans remise en forme, ou décalé d'un pas | un DDPM qui ne produit que du gris, ou un calcul qui passe sans erreur sur des images carrées | `alpha_bars[t].reshape(-1, 1, 1, 1)` ; le pas $t$ est l'indice $t - 1$ |
| Le clip de PPO lu dans les deux sens | « le clip empêche de corriger une mauvaise action » | le min garde le terme pessimiste : un ratio monté avec un avantage négatif garde son gradient |
| Une récompense apprise optimisée trop longtemps | la note monte, le vrai comportement se dégrade | une pénalité KL, une vraie évaluation à côté, l'arrêt avant le piratage |
| Un résultat RL sur une seule graine | une courbe « meilleure » qui ne se reproduit pas | au moins cinq graines, un intervalle, évaluation sans exploration |

## 9. Vocabulaire à maîtriser à l'oral

Dis chaque définition à voix haute, avec un exemple, **avant** d'ouvrir la réponse.

<details><summary><b>Espace latent</b></summary>L'espace des codes que l'encodeur produit ; un bon espace latent place près l'un de l'autre des exemples semblables, et (pour un VAE) se laisse échantillonner.</details>
<details><summary><b>Prior, posterior approché</b></summary>Le prior $\mathcal{N}(\mathbf{0}, \mathbf{I})$ est fixé d'avance ; le posterior approché $q(\mathbf{z} \mid \mathbf{x})$ est la gaussienne que l'encodeur rend pour une image donnée.</details>
<details><summary><b>Effondrement du posterior</b></summary>La KL tombe à 0 : l'encodeur rend le prior pour toutes les images, le décodeur ignore le code et produit une image moyenne (β trop grand, décodeur trop puissant).</details>
<details><summary><b>ELBO</b></summary>La borne inférieure de la log-vraisemblance que maximise un VAE ; la loss du VAE en est l'opposé : reconstruction + KL.</details>
<details><summary><b>Politique, valeur, table Q</b></summary>La politique choisit l'action ; $Q(s, a)$ estime le retour obtenu en jouant $a$ dans $s$ puis en jouant au mieux ; la table Q en a une case par couple.</details>
<details><summary><b>On-policy, off-policy</b></summary>Apprendre la valeur de la politique qu'on suit (SARSA) ou d'une autre, la gloutonne (Q-learning), avec les données de n'importe quelle politique.</details>
<details><summary><b>Exploration, exploitation</b></summary>Essayer pour apprendre ou jouer ce qu'on croit le meilleur ; ε-greedy en fait un tirage.</details>
<details><summary><b>Rejeu d'expérience</b></summary>Garder les transitions dans une mémoire et en réutiliser des mini-batches tirés au hasard : moins de corrélation, plus d'apprentissage par épisode.</details>
<details><summary><b>Équilibre d'un GAN</b></summary>$p_g = p_{\text{data}}$ : le discriminateur répond ½ partout, aucun des deux ne gagne à changer seul.</details>
<details><summary><b>Effondrement de mode</b></summary>Le générateur ne produit qu'une partie des modes des données (quelques chiffres, une seule pose) ; on le voit en comptant les classes générées.</details>
<details><summary><b>Loss non saturante</b></summary>$-\ln D(G(\mathbf{z}))$ au lieu de $\ln(1 - D(G(\mathbf{z})))$ : même point fixe, un gradient fort quand le générateur est mauvais.</details>
<details><summary><b>Distance de Fréchet (FID)</b></summary>La distance entre deux gaussiennes ajustées aux features de vraies images et d'images générées ; plus petite, meilleure, mais dépendante de l'extracteur.</details>
<details><summary><b>Planning de bruit, ᾱ_t</b></summary>Les $\beta_t$ choisis d'avance (linéaire, cosinus) ; $\bar\alpha_t = \prod_{s \le t}(1 - \beta_s)$ dit quelle part de variance vient encore de l'image au pas $t$.</details>
<details><summary><b>Échantillonnage ancestral (DDPM), DDIM</b></summary>DDPM : $T$ pas aléatoires, chacun ne dépend que du précédent ; DDIM : un chemin déterministe ($\eta = 0$) qui saute des pas, avec le même réseau.</details>
<details><summary><b>Guidance sans classifieur</b></summary>Combiner la prédiction conditionnelle et la non conditionnelle, $(1 + w) \cdot \boldsymbol\varepsilon_c - w \cdot \boldsymbol\varepsilon_\varnothing$ : plus $w$ est grand, plus l'image colle à la classe, moins elle est variée.</details>
<details><summary><b>Avantage</b></summary>$\hat A =$ ce que l'action a rapporté moins ce que le critique attendait : positif, on la rend plus probable ; négatif, moins.</details>
<details><summary><b>Objectif clippé (PPO)</b></summary>Le ratio des probabilités nouvelle / ancienne, coupé à $[1 - \varepsilon, 1 + \varepsilon]$ dans le sens qui améliorerait l'objectif : des pas prudents, plusieurs epochs par rollout.</details>
<details><summary><b>Piratage de la récompense</b></summary>L'agent maximise la lettre de la récompense (un modèle appris, une règle mal écrite), pas l'intention ; la loi de Goodhart appliquée au RL.</details>
<details><summary><b>Matrice de Gram</b></summary>Les produits scalaires des cartes d'activation deux à deux, normalisés : quels filtres s'activent ensemble, sans dire où.</details>
<details><summary><b>Data card</b></summary>La notice d'un dataset : provenance, contenu, licence, usage prévu, limites et biais, téléchargement reproductible.</details>
<details><summary><b>Décalage de distribution</b></summary>Des données d'usage différentes de celles d'entraînement (entrées, classes ou relation) : le score de test ne dit plus rien sans un test venu d'ailleurs.</details>

## Mode d'emploi (≈ 90 minutes)

1. **15 min** : remplis de mémoire les douze blancs de la carte à trous (section 1), puis compare avec la carte complète.
2. **10 min** : le film de la partie (section 2) ; pour chaque animation, dis à voix haute ce qu'elle montre avant de lire la légende.
3. **25 min** : cache les colonnes « Formule » et « Ce qu'il faut savoir dire » de la section 3 ; pour chaque notion, réécris la formule et invente un exemple chiffré (un tirage reparamétrisé, une mise à jour de Q-learning, un pas DDPM sur le planning jouet de B5, un ratio clippé).
4. **15 min** : recopie le tableau de la section 4 de mémoire ; pour chaque ligne de la section 8, retrouve l'exercice où tu as vu ce piège.
5. **10 min** : le vocabulaire de la section 9, à voix haute.
6. **15 min** : le paquet de synthèse, 24 cartes qui relient les chapitres (`flashcards_synthese.csv`, importé par `python tools/export_flashcards.py --checkpoint 6`, avec les cartes clés des chapitres 25 à 29), puis les flashcards en retard de B5 et de B8.

**Le poster de la partie** : une fois cette révision faite, imprime [le poster de la partie](../../annexes/posters/partie_6.svg) (une page A4 : les formules, cinq schémas clés et tes fonctions `mylearn`, [mode d'emploi](../../annexes/posters/README.md)) et garde-le sous les yeux jusqu'à l'examen blanc.

Ensuite : l'examen blanc (`01_examen_sujet.md`), en conditions réelles, puis le mini-projet (`projets/partie_6_generatif/`).
