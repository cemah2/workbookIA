# PARCOURS

> Généré par `python tools/syllabus.py build` à partir du syllabus (`docs/SYLLABUS.md`). Chaque exercice y porte ses parcours (colonne « Parcours » : R, M, C).

Quel que soit le parcours : fiche du chapitre, flashcards chaque jour, **checkpoints, mini-projets et projet final en entier** (ils font partie des quatre parcours). Les listes ci-dessous donnent les **exercices** à faire ; les plages `18.Q1–Q12` se lisent « de 18.Q1 à 18.Q12 ».

**Règles des prérequis.** Un exercice de notebook qui réutilise le code d'un exercice de notebook antérieur (fonction `mylearn`, modèle, données préparées) a toujours ce prérequis dans son parcours : c'est vérifié automatiquement. Les autres prérequis sont des connaissances : quand l'un d'eux n'est pas dans ton parcours, lis son corrigé (`05_solutions`), compté pour un tiers de son temps (lignes « corrigés à lire »). Si tu sautes un chapitre entier, ses modules `mylearn` sont pris dans la référence pour les chapitres suivants (voir le README, § « Ta librairie mylearn »).

**Lecture.** Le parcours rapide lit toute la fiche, mais seulement les sections du livre couvertes par ses exercices pratiques (la liste figure dans le SYLLABUS, chapitre par chapitre, et le guide de lecture de la fiche les signale ⏩) ; ses 🧠 et 💼 se préparent avec la fiche. Les autres parcours lisent tout. Les chapitres sans livre (0A, 0B, bonus) sont lus en entier par tous : la fiche y est le cours.

| Parcours | Exercices | Exercices (temps) | Corrigés à lire | Lecture | Flashcards, synthèses, projets | **Total** |
|---|---|---|---|---|---|---|
| [Parcours complet](#complet) | 2153 | 674 h | 0 (0,0 h) | 51 h | 90 h | **815 h** |
| [Parcours rapide](#rapide) | 1396 | 337 h | 58 (7,3 h) | 51 h | 90 h | **486 h** |
| [Parcours orienté maths](#maths) | 852 | 315 h | 9 (0,4 h) | 51 h | 90 h | **456 h** |
| [Parcours orienté code](#code) | 954 | 467 h | 190 (19 h) | 51 h | 90 h | **627 h** |

À 10 h par semaine : complet ≈ 82 semaines, rapide ≈ 49 semaines.

<a id="ordre-2026"></a>

## Ordre conseillé 2026

1. L'ordre historique suit la table des matières du livre de 2018 : la partie VI (génératif et apprentissage par renforcement), puis les huit bonus, puis le projet final.
2. Dans cet ordre, l'attention et les Transformers (B3) arrivent après les GAN et le deep dream, très tard pour qui vise un emploi en 2026.
3. L'ordre 2026 est le même jusqu'à CP5, puis place les données (ch. 29) et le transfer learning (B1) d'abord, la mise en production (B7) pendant que ton MP5 est chaud, puis la piste texte (B2 → B3 → B4).
4. Chaque notion historique arrive juste avant son successeur moderne : autoencodeur, GAN puis diffusion (25 → 27 → B5), Q-learning puis DQN, PPO et RLHF (26 → B8) ; le ch. 28 vient avant B6, qui n'en demande que la partie A.
5. Les ID, les dossiers et les prérequis ne bougent pas : l'ordre historique (celui des listes ci-dessous) reste possible, et chaque notion requise par un chapitre est vue avant lui dans les deux ordres (vérifié).

**L'ordre** : 0A → … → CP5 comme dans l'ordre historique, puis 29 → B10 → B9 → B1 → B7 → B2 → B3 → B4 → B11 → 25 → 27 → B5 → 26 → B8 → 28 → B6 → CP6 → PF.

| Étape | Chapitre | Complet | Cumul | Rapide | Cumul |
|---|---|---|---|---|---|
| 1 à 31 | [0A → CP5](#complet) (parties 0 à V, comme l'ordre historique) | 492 h | 492 h | 287 h | 287 h |
| 32 | [29 · Datasets et préparation du projet final](#complet-29) | 9,2 h | 502 h | 7,2 h | 294 h |
| 33 | [B10 · SQL et la donnée avant le modèle](#complet-b10) | 8,4 h | 510 h | 5,3 h | 300 h |
| 34 | [B9 · Mesurer sans se mentir : statistiques de l'évaluation](#complet-b9) | 14 h | 524 h | 8,2 h | 308 h |
| 35 | [B1 · Transfer learning et modèles pré-entraînés](#complet-b1) | 18 h | 542 h | 10 h | 318 h |
| 36 | [B7 · Du notebook à la production](#complet-b7) | 17 h | 559 h | 9,5 h | 327 h |
| 37 | [B2 · Tokenisation et embeddings](#complet-b2) | 19 h | 579 h | 9,0 h | 336 h |
| 38 | [B3 · Attention et Transformers : un mini-GPT from scratch](#complet-b3) | 22 h | 600 h | 11 h | 348 h |
| 39 | [B4 · LLM en pratique : Hugging Face, prompting, RAG et LoRA](#complet-b4) | 21 h | 621 h | 13 h | 360 h |
| 40 | [B11 · Évaluer et servir un LLM](#complet-b11) | 9,3 h | 631 h | 7,4 h | 368 h |
| 41 | [25 · Autoencodeurs et VAE](#complet-25) | 23 h | 654 h | 11 h | 379 h |
| 42 | [27 · Réseaux antagonistes génératifs (GAN)](#complet-27) | 16 h | 670 h | 6,4 h | 385 h |
| 43 | [B5 · Modèles de diffusion : un DDPM minimal](#complet-b5) | 20 h | 690 h | 11 h | 396 h |
| 44 | [26 · Apprentissage par renforcement](#complet-26) | 24 h | 714 h | 12 h | 408 h |
| 45 | [B8 · RL moderne : DQN, gradient de politique, PPO et RLHF](#complet-b8) | 20 h | 734 h | 6,5 h | 414 h |
| 46 | [28 · Applications créatives](#complet-28) — B6 n'en demande que la partie A, les hooks (≈ 2 h) ; l'atelier facultatif (parties B à D) se fait quand tu veux | 8,5 h | 742 h | 5,3 h | 420 h |
| 47 | [B6 · Explicabilité, équité et éthique](#complet-b6) | 18 h | 761 h | 11 h | 431 h |
| 48 | [CP6 · Checkpoint VI — Génératif et apprentissage par renforcement](#complet-cp6) | 14 h | 774 h | 14 h | 445 h |
| 49 | [PF · Projet final : un projet de bout en bout sur ton propre dataset](#complet-pf) | 41 h | 815 h | 41 h | 486 h |

Les Transformers (B3) commencent vers la 579ᵉ heure du parcours complet (336ᵉ du rapide), contre la 625ᵉ (362ᵉ) dans l'ordre historique. Les grands modèles de langage (B4) commencent vers la 600ᵉ heure du parcours complet (348ᵉ du rapide), contre la 646ᵉ (373ᵉ) dans l'ordre historique.

Les heures de ce tableau comptent tout le chapitre (la fiche, les exercices du parcours et les flashcards ; pour un checkpoint, la révision, la synthèse, l'examen et le mini-projet) ; les lignes repliées des parcours, plus bas, ne comptent que les exercices.

<a id="complet"></a>

## Parcours complet

Tout le workbook, dans l'ordre : l'objectif d'exhaustivité de la bible.

![Parcours complet : une case par chapitre, proportionnelle à son temps, dans l'ordre 2026 ci-dessus](figures/frise_complet.svg)

**2153 exercices, 674 h d'exercices, ≈ 815 h au total.** La frise suit l'ordre 2026 ci-dessus ; les chapitres ci-dessous sont rangés par partie (clique sur une ligne pour voir ses ID).

### Partie 0 · Prérequis

<a id="complet-0a"></a>

<details><summary><b>ch. 0A</b> Python, notebooks et outils (complet) : 84 ex., 20 h — Python et NumPy · classes · pytest · git · pandas</summary>

0A.Q1–Q12, 0A.1–41, 0A.44, 0A.47, 0A.49, 0A.51–67, 0A.E1–E5

0A.42 (facultatif), 0A.43 (facultatif), 0A.45 (facultatif), 0A.46 (facultatif), 0A.48 (facultatif), 0A.50 (facultatif)

</details>

<a id="complet-0b"></a>

<details><summary><b>ch. 0B</b> Maths du lycée au ML (complet) : 74 ex., 17 h — dérivées et règle de la chaîne · vecteurs et matrices · lignes de niveau · probabilités</summary>

0B.Q1–Q12, 0B.R1–R3, 0B.1–6, 0B.8–45, 0B.47–54, 0B.E1–E5

0B.7 (facultatif), 0B.46 (facultatif)

</details>

### Partie I · Fondations

<a id="complet-1"></a>

<details><summary><b>ch. 1</b> Introduction au machine learning et au deep learning (complet) : 43 ex., 9,5 h — vocabulaire du ML · boucle d'entraînement · généralisation · panorama 2026</summary>

1.Q1–Q11, 1.R1–R3, 1.1–25, 1.E1–E4

</details>

<a id="complet-2"></a>

<details><summary><b>ch. 2</b> Hasard et statistiques de base (complet) : 52 ex., 13 h — statistiques descriptives · bootstrap · intervalle de confiance · corrélation</summary>

2.Q1–Q12, 2.R1–R3, 2.1–24, 2.26–32, 2.E1–E5

2.25 (facultatif)

</details>

<a id="complet-3"></a>

<details><summary><b>ch. 3</b> Probabilités et mesure de la qualité (complet) : 49 ex., 13 h — probabilité conditionnelle · matrice de confusion · precision et recall · ROC et AUC · calibration</summary>

3.Q1–Q12, 3.R1–R3, 3.1–29, 3.E1–E5

</details>

<a id="complet-4"></a>

<details><summary><b>ch. 4</b> Règle de Bayes (complet) : 43 ex., 11 h — prior et posterior · mise à jour séquentielle · log-probabilités · MAP</summary>

4.Q1–Q10, 4.R1–R3, 4.1–26, 4.E1–E4

</details>

<a id="complet-5"></a>

<details><summary><b>ch. 5</b> Courbes et surfaces (complet) : 42 ex., 11 h — dérivée numérique · gradient · descente de gradient · point selle</summary>

5.Q1–Q10, 5.R1–R3, 5.1–20, 5.22–25, 5.E1–E4

5.21 (facultatif)

</details>

<a id="complet-6"></a>

<details><summary><b>ch. 6</b> Théorie de l'information (complet) : 46 ex., 13 h — entropie · cross-entropy · divergence KL · Huffman · perplexité</summary>

6.Q1–Q12, 6.R1–R3, 6.1–27, 6.E1–E4

</details>

<a id="complet-cp1"></a>

<details><summary><b>CP1</b> Checkpoint I — Fondations (complet) : 14 ex., 1,9 h — examen blanc · révision cumulative · mini-projet : détecteur de langue</summary>

CP1.1–14

</details>

### Partie II · Concepts

<a id="complet-7"></a>

<details><summary><b>ch. 7</b> Classification (complet) : 49 ex., 15 h — frontière de décision · k-means et k-means++ · silhouette · malédiction de la dimension</summary>

7.Q1–Q11, 7.R1–R3, 7.1–4, 7.7–20, 7.22–31, 7.E1–E4

7.5 (facultatif), 7.6 (facultatif), 7.21 (facultatif)

</details>

<a id="complet-8"></a>

<details><summary><b>ch. 8</b> Entraînement et test (complet) : 47 ex., 13 h — validation et test · validation croisée · fuite de données · test par permutation</summary>

8.Q1–Q11, 8.R1–R3, 8.1–27, 8.E1–E5

8.28 (facultatif)

</details>

<a id="complet-9"></a>

<details><summary><b>ch. 9</b> Overfitting et underfitting (complet) : 50 ex., 13 h — overfitting · Ridge et Lasso · courbes de validation · biais et variance</summary>

9.Q1–Q10, 9.R1–R3, 9.1–5, 9.8–24, 9.28–31, 9.E1–E5

9.Q11 (facultatif), 9.6 (facultatif), 9.7 (facultatif), 9.25 (facultatif), 9.26 (facultatif), 9.27 (facultatif)

</details>

<a id="complet-10"></a>

<details><summary><b>ch. 10</b> Neurones (complet) : 41 ex., 10 h — perceptron · séparabilité linéaire · XOR</summary>

10.Q1–Q2, 10.Q4–Q9, 10.R1–R3, 10.1–6, 10.8–10, 10.12–25, 10.E1–E4

10.Q3 (facultatif), 10.7 (facultatif), 10.11 (facultatif)

</details>

<a id="complet-11"></a>

<details><summary><b>ch. 11</b> Apprentissage et raisonnement (complet) : 46 ex., 11 h — induction et biais d'échantillonnage · bandit manchot · ε-greedy, UCB, Thompson · regret</summary>

11.Q1–Q6, 11.Q9–Q10, 11.R1–R3, 11.1–2, 11.4, 11.6–13, 11.17–27, 11.E1–E4

11.Q7 (facultatif), 11.Q8 (facultatif), 11.Q11 (facultatif), 11.Q12 (facultatif), 11.3 (facultatif), 11.5 (facultatif), 11.14 (facultatif), 11.15 (facultatif), 11.16 (facultatif)

</details>

<a id="complet-cp2"></a>

<details><summary><b>CP2</b> Checkpoint II — Concepts (complet) : 13 ex., 2,0 h — examen blanc · révision cumulative · mini-projet : évaluation honnête</summary>

CP2.1–13

</details>

### Partie III · ML classique

<a id="complet-12"></a>

<details><summary><b>ch. 12</b> Préparation des données (complet) : 53 ex., 16 h — pandas · standardiser et encoder · imputation · PCA · fuite par le prétraitement</summary>

12.Q1–Q11, 12.R1–R3, 12.1–4, 12.6–33, 12.E1–E5

12.5 (facultatif), 12.34 (facultatif)

</details>

<a id="complet-13"></a>

<details><summary><b>ch. 13</b> Classifieurs (complet) : 56 ex., 22 h — kNN · SVM et noyau · arbre de décision · Naïve Bayes · régression logistique</summary>

13.Q1–Q12, 13.R1–R3, 13.1–36, 13.E1–E5

</details>

<a id="complet-14"></a>

<details><summary><b>ch. 14</b> Ensembles (complet) : 53 ex., 20 h — bagging et forêt aléatoire · AdaBoost · gradient boosting · stacking</summary>

14.Q1–Q11, 14.R1–R3, 14.1, 14.3–33, 14.E1–E5

14.2 (facultatif), 14.34 (facultatif)

</details>

<a id="complet-15"></a>

<details><summary><b>ch. 15</b> scikit-learn (complet) : 51 ex., 14 h — Pipeline · ColumnTransformer · GridSearchCV · seuil de décision · classes déséquilibrées</summary>

15.Q1–Q12, 15.R1–R3, 15.1–12, 15.14, 15.17–31, 15.E1–E5

15.13 (facultatif), 15.15 (facultatif), 15.16 (facultatif)

</details>

<a id="complet-cp3"></a>

<details><summary><b>CP3</b> Checkpoint III — ML classique (complet) : 14 ex., 1,9 h — examen blanc · révision cumulative · mini-projet : pipeline tabulaire et équité</summary>

CP3.1–14

</details>

### Partie IV · Réseaux

<a id="complet-16"></a>

<details><summary><b>ch. 16</b> Réseaux feed-forward (complet) : 41 ex., 10 h — passe avant · formes d'un mini-batch · initialisation · comptage des paramètres</summary>

16.Q1–Q5, 16.Q7–Q10, 16.R1–R3, 16.1–4, 16.6–24, 16.E1–E4

16.Q6 (facultatif), 16.5 (facultatif)

</details>

<a id="complet-17"></a>

<details><summary><b>ch. 17</b> Fonctions d'activation (complet) : 43 ex., 11 h — ReLU, GELU, sigmoïde · softmax stable · saturation · neurones morts</summary>

17.Q1–Q6, 17.Q8–Q12, 17.R1–R3, 17.1–4, 17.6–24, 17.E1–E4

17.Q7 (facultatif), 17.5 (facultatif)

</details>

<a id="complet-18"></a>

<details><summary><b>ch. 18</b> Rétropropagation (complet) : 50 ex., 18 h — rétropropagation · deltas · losses sur les logits · vérification du gradient</summary>

18.Q1–Q12, 18.R1–R3, 18.1–30, 18.E1–E5

</details>

<a id="complet-19"></a>

<details><summary><b>ch. 19</b> Optimiseurs (complet) : 48 ex., 14 h — momentum · Adam et AdamW · plannings de learning rate · gradient clipping</summary>

19.Q1–Q12, 19.R1–R3, 19.1–28, 19.E1–E5

</details>

<a id="complet-20"></a>

<details><summary><b>ch. 20</b> Deep learning et premiers pas en PyTorch (complet) : 52 ex., 18 h — tenseurs et autograd · boucle PyTorch · dropout et batchnorm · connexions résiduelles</summary>

20.Q1–Q12, 20.R1–R3, 20.1–5, 20.7–20, 20.22–32, 20.E1–E5

20.6 (facultatif), 20.21 (facultatif)

</details>

<a id="complet-cp4"></a>

<details><summary><b>CP4</b> Checkpoint IV — Réseaux de neurones (complet) : 15 ex., 2,0 h — examen blanc · révision cumulative · mini-projet : mini-framework NumPy</summary>

CP4.1–15

</details>

### Partie V · Architectures

<a id="complet-21"></a>

<details><summary><b>ch. 21</b> Réseaux convolutifs (CNN) (complet) : 52 ex., 19 h — convolution · padding et stride · champ récepteur · CNN en PyTorch · FGSM</summary>

21.Q1–Q12, 21.R1–R3, 21.1–32, 21.E1–E5

</details>

<a id="complet-22"></a>

<details><summary><b>ch. 22</b> Réseaux récurrents (RNN, LSTM, GRU) (complet) : 49 ex., 16 h — cellule RNN · LSTM et GRU · gradient évanescent · séries temporelles · génération de texte</summary>

22.Q1–Q12, 22.R1–R3, 22.1–29, 22.E1–E5

</details>

<a id="complet-23"></a>

<details><summary><b>ch. 23</b> PyTorch en pratique 1 : du dataset au modèle sauvegardé (complet) : 50 ex., 14 h — Dataset et DataLoader · fonction fit() · checkpoints · callbacks</summary>

23.Q1–Q12, 23.R1–R3, 23.1–30, 23.E1–E5

</details>

<a id="complet-24"></a>

<details><summary><b>ch. 24</b> PyTorch en pratique 2 : améliorer, chercher, CNN et RNN (complet) : 51 ex., 19 h — journal d'expériences · recherche d'hyperparamètres · CNN profonds · augmentation de données</summary>

24.Q1–Q12, 24.R1–R3, 24.1–12, 24.14–23, 24.25–28, 24.30–31, 24.E1–E5

24.13 (facultatif), 24.24 (facultatif), 24.29 (facultatif)

</details>

<a id="complet-cp5"></a>

<details><summary><b>CP5</b> Checkpoint V — Architectures (CNN, RNN, PyTorch en pratique) (complet) : 15 ex., 2,0 h — examen blanc · révision cumulative · mini-projet : classifieur CIFAR-10</summary>

CP5.1–15

</details>

### Partie VI · Génératif et RL

<a id="complet-25"></a>

<details><summary><b>ch. 25</b> Autoencodeurs et VAE (complet) : 59 ex., 22 h — autoencodeur · débruitage · VAE · reparamétrisation · détection d'anomalies</summary>

25.Q1–Q12, 25.R1–R3, 25.1–39, 25.E1–E5

</details>

<a id="complet-26"></a>

<details><summary><b>ch. 26</b> Apprentissage par renforcement (complet) : 58 ex., 22 h — Q-learning et SARSA · exploration · mémoire de rejeu · gymnasium</summary>

26.Q1–Q12, 26.R1–R3, 26.1–29, 26.31–38, 26.E1–E5

26.30 (facultatif)

</details>

<a id="complet-27"></a>

<details><summary><b>ch. 27</b> Réseaux antagonistes génératifs (GAN) (complet) : 46 ex., 14 h — générateur et discriminateur · DCGAN · effondrement de mode · distance de Fréchet</summary>

27.Q1–Q10, 27.R1–R3, 27.1–18, 27.20, 27.22–28, 27.E1–E5

27.19 (facultatif), 27.21 (facultatif)

</details>

<a id="complet-28"></a>

<details><summary><b>ch. 28</b> Applications créatives (complet) : 46 ex., 7,3 h — hooks PyTorch · visualiser un filtre · matrice de Gram · transfert de style · décodage de texte</summary>

28.Q1–Q10, 28.R1–R3, 28.1–15, 28.18, 28.E1–E4

28.16 (facultatif), 28.17 (facultatif), 28.19 (facultatif), 28.20 (facultatif), 28.21 (facultatif), 28.22 (facultatif), 28.23 (facultatif), 28.24 (facultatif), 28.25 (facultatif), 28.26 (facultatif), 28.27 (facultatif), 28.28 (facultatif), 28.29 (facultatif)

</details>

<a id="complet-29"></a>

<details><summary><b>ch. 29</b> Datasets et préparation du projet final (complet) : 31 ex., 7,9 h — sources et licences · audit de qualité · décalage de distribution · data card</summary>

29.Q1–Q8, 29.R1–R3, 29.1–16, 29.E1–E4

</details>

<a id="complet-cp6"></a>

<details><summary><b>CP6</b> Checkpoint VI — Génératif et apprentissage par renforcement (complet) : 14 ex., 2,0 h — examen blanc · révision cumulative · mini-projet : VAE contre GAN</summary>

CP6.1–14

</details>

### Partie VII · Bonus

<a id="complet-b1"></a>

<details><summary><b>ch. B1</b> Transfer learning et modèles pré-entraînés (complet) : 47 ex., 16 h — extraction de features · fine-tuning · CLIP zéro-shot · oubli catastrophique</summary>

B1.Q1–Q11, B1.R1–R3, B1.1–28, B1.E1–E5

</details>

<a id="complet-b2"></a>

<details><summary><b>ch. B2</b> Tokenisation et embeddings (complet) : 55 ex., 17 h — Unicode · BPE from scratch · embeddings · recherche sémantique</summary>

B2.Q1–Q12, B2.R1–R3, B2.1–35, B2.E1–E5

</details>

<a id="complet-b3"></a>

<details><summary><b>ch. B3</b> Attention et Transformers : un mini-GPT from scratch (complet) : 51 ex., 20 h — attention multi-têtes · masque causal · mini-GPT · KV cache</summary>

B3.Q1–Q12, B3.R1–R3, B3.1–31, B3.E1–E5

</details>

<a id="complet-b4"></a>

<details><summary><b>ch. B4</b> LLM en pratique : Hugging Face, prompting, RAG et LoRA (complet) : 51 ex., 19 h — prompting · BM25 et RAG · LoRA · évaluation de LLM</summary>

B4.Q1–Q12, B4.R1–R3, B4.1–31, B4.E1–E5

</details>

<a id="complet-b5"></a>

<details><summary><b>ch. B5</b> Modèles de diffusion : un DDPM minimal (complet) : 50 ex., 18 h — processus direct · pas DDPM et DDIM · U-Net · guidance · mémorisation</summary>

B5.Q1–Q11, B5.R1–R3, B5.1–31, B5.E1–E5

</details>

<a id="complet-b6"></a>

<details><summary><b>ch. B6</b> Explicabilité, équité et éthique (complet) : 49 ex., 16 h — Shapley et SHAP · Grad-CAM · audit d'équité · RGPD et AI Act</summary>

B6.Q1–Q12, B6.R1–R3, B6.1–29, B6.E1–E5

</details>

<a id="complet-b7"></a>

<details><summary><b>ch. B7</b> Du notebook à la production (complet) : 44 ex., 15 h — paquet Python · tests et intégration continue · API FastAPI · Docker · dérive</summary>

B7.Q1–Q11, B7.R1–R3, B7.1–25, B7.E1–E5

</details>

<a id="complet-b8"></a>

<details><summary><b>ch. B8</b> RL moderne : DQN, gradient de politique, PPO et RLHF (complet) : 48 ex., 18 h — DQN · gradient de politique · PPO · RLHF et DPO · piratage de la récompense</summary>

B8.Q1–Q12, B8.R1–R3, B8.1–28, B8.E1–E5

</details>

<a id="complet-b9"></a>

<details><summary><b>ch. B9</b> Mesurer sans se mentir : statistiques de l'évaluation (complet) : 41 ex., 12 h — Le meilleur de m modèles identiques · bootstrap_ci et paired_bootstrap_diff · mcnemar_test et permutation_test · prouve que ton modèle bat la…</summary>

B9.Q1–Q8, B9.R1–R3, B9.1–26, B9.E1–E4

</details>

<a id="complet-b10"></a>

<details><summary><b>ch. B10</b> SQL et la donnée avant le modèle (complet) : 32 ex., 7,2 h — query_df et table_profile · Jointures sur la boutique · point_in_time_features · la table d'entraînement d'un modèle de…</summary>

B10.Q1–Q5, B10.R1–R3, B10.1–21, B10.E1–E3

</details>

<a id="complet-b11"></a>

<details><summary><b>ch. B11</b> Évaluer et servir un LLM (complet) : 32 ex., 8,0 h — exact_match, token_f1 et judge_agreement · Quatre métriques contre des notes humaines · Le harnais d'évaluation qui flatte le… · la fiche d'évaluation d'un petit RAG</summary>

B11.Q1–Q4, B11.R1–R3, B11.1–22, B11.E1–E3

</details>

### Partie PF · Projet final

<a id="complet-pf"></a>

<details><summary><b>PF</b> Projet final : un projet de bout en bout sur ton propre dataset (complet) : 13 ex., 41 h — ton dataset · baselines · test scellé · ablations · soutenance</summary>

PF.1–13

</details>

<a id="rapide"></a>

## Parcours rapide

L'essentiel pour être employable (data scientist, ML engineer) : concepts centraux, pratique scikit-learn et PyTorch, toutes les questions d'entretien, les implémentations clés. On peut revenir plus tard sur le reste.

![Parcours rapide : une case par chapitre, proportionnelle à son temps, dans l'ordre 2026 ci-dessus](figures/frise_rapide.svg)

**1396 exercices, 337 h d'exercices, ≈ 486 h au total.** La frise suit l'ordre 2026 ci-dessus ; les chapitres ci-dessous sont rangés par partie (clique sur une ligne pour voir ses ID).

### Partie 0 · Prérequis

<details><summary><b>ch. 0A</b> Python, notebooks et outils (rapide) : 49 ex., 12 h — Python et NumPy · classes · pytest · git · pandas</summary>

0A.Q1–Q6, 0A.Q10–Q12, 0A.5, 0A.7–8, 0A.10, 0A.13–14, 0A.16, 0A.18, 0A.20–28, 0A.30–36, 0A.44, 0A.47, 0A.49, 0A.51–54, 0A.57, 0A.61–62, 0A.66, 0A.E1–E5

Corrigés à lire : 0A.1–4, 0A.12, 0A.55.

</details>

<details><summary><b>ch. 0B</b> Maths du lycée au ML (rapide) : 44 ex., 8,8 h — dérivées et règle de la chaîne · vecteurs et matrices · lignes de niveau · probabilités</summary>

0B.Q1–Q12, 0B.R1–R3, 0B.3–4, 0B.6, 0B.8–11, 0B.15, 0B.18, 0B.20, 0B.22–23, 0B.25, 0B.27, 0B.31–32, 0B.39–40, 0B.42–45, 0B.52–53, 0B.E1–E5

Corrigés à lire : 0B.1, 0B.5, 0B.7, 0B.26, 0B.29, 0B.41.

</details>

### Partie I · Fondations

<details><summary><b>ch. 1</b> Introduction au machine learning et au deep learning (rapide) : 28 ex., 4,3 h — vocabulaire du ML · boucle d'entraînement · généralisation · panorama 2026</summary>

1.Q1–Q11, 1.R1–R3, 1.1, 1.6–7, 1.9–11, 1.14, 1.16, 1.18, 1.23, 1.E1–E4

</details>

<details><summary><b>ch. 2</b> Hasard et statistiques de base (rapide) : 29 ex., 5,8 h — statistiques descriptives · bootstrap · intervalle de confiance · corrélation</summary>

2.Q1–Q3, 2.Q5–Q6, 2.Q8–Q10, 2.Q12, 2.R1–R3, 2.1, 2.4, 2.7, 2.9–10, 2.13, 2.15, 2.21–22, 2.24, 2.26–27, 2.E1–E5

</details>

<details><summary><b>ch. 3</b> Probabilités et mesure de la qualité (rapide) : 30 ex., 6,2 h — probabilité conditionnelle · matrice de confusion · precision et recall · ROC et AUC · calibration</summary>

3.Q1–Q4, 3.Q6–Q12, 3.R1–R3, 3.2, 3.7, 3.9–10, 3.15–16, 3.20, 3.22, 3.24, 3.27–28, 3.E1–E5

</details>

<details><summary><b>ch. 4</b> Règle de Bayes (rapide) : 23 ex., 4,1 h — prior et posterior · mise à jour séquentielle · log-probabilités · MAP</summary>

4.Q1, 4.Q3, 4.Q5–Q6, 4.Q8–Q10, 4.R1–R3, 4.1, 4.4, 4.9–10, 4.14–16, 4.18, 4.23, 4.E1–E4

</details>

<details><summary><b>ch. 5</b> Courbes et surfaces (rapide) : 23 ex., 3,8 h — dérivée numérique · gradient · descente de gradient · point selle</summary>

5.Q1, 5.Q3–Q5, 5.Q7–Q8, 5.Q10, 5.R1–R3, 5.1–3, 5.8, 5.11, 5.15, 5.17–18, 5.E1–E4

5.21 (facultatif)

</details>

<details><summary><b>ch. 6</b> Théorie de l'information (rapide) : 25 ex., 4,5 h — entropie · cross-entropy · divergence KL · Huffman · perplexité</summary>

6.Q1–Q3, 6.Q6, 6.Q8, 6.Q10–Q12, 6.R1–R3, 6.1, 6.3, 6.5, 6.9, 6.12–13, 6.16, 6.18, 6.20, 6.22, 6.E1–E4

</details>

<details><summary><b>CP1</b> Checkpoint I — Fondations (rapide) : 14 ex., 1,9 h — examen blanc · révision cumulative · mini-projet : détecteur de langue</summary>

CP1.1–14

</details>

### Partie II · Concepts

<details><summary><b>ch. 7</b> Classification (rapide) : 32 ex., 8,4 h — frontière de décision · k-means et k-means++ · silhouette · malédiction de la dimension</summary>

7.Q1–Q11, 7.R1–R3, 7.1, 7.3, 7.8, 7.10–14, 7.17–18, 7.25–26, 7.28–29, 7.E1–E4

Corrigés à lire : 7.7, 7.20, 7.23.

</details>

<details><summary><b>ch. 8</b> Entraînement et test (rapide) : 33 ex., 7,9 h — validation et test · validation croisée · fuite de données · test par permutation</summary>

8.Q1–Q11, 8.R1–R3, 8.1, 8.3, 8.7, 8.9, 8.11, 8.13–14, 8.16, 8.18, 8.21–22, 8.24–26, 8.E1–E5

Corrigés à lire : 8.23.

</details>

<details><summary><b>ch. 9</b> Overfitting et underfitting (rapide) : 33 ex., 7,5 h — overfitting · Ridge et Lasso · courbes de validation · biais et variance</summary>

9.Q1–Q10, 9.R1–R3, 9.1, 9.5, 9.8–9, 9.12, 9.14–18, 9.20–23, 9.E1–E5

9.Q11 (facultatif)

Corrigés à lire : 9.2–3, 9.11, 9.24.

</details>

<details><summary><b>ch. 10</b> Neurones (rapide) : 26 ex., 4,4 h — perceptron · séparabilité linéaire · XOR</summary>

10.Q1–Q2, 10.Q4–Q9, 10.R1–R3, 10.1, 10.3–4, 10.8, 10.12–14, 10.18–19, 10.21, 10.E1–E4

10.Q3 (facultatif)

Corrigés à lire : 10.2, 10.6.

</details>

<details><summary><b>ch. 11</b> Apprentissage et raisonnement (rapide) : 29 ex., 4,5 h — induction et biais d'échantillonnage · bandit manchot · ε-greedy, UCB, Thompson · regret</summary>

11.Q1–Q6, 11.Q9–Q10, 11.R1–R3, 11.2, 11.7–10, 11.17, 11.19–21, 11.E1–E4

11.Q7 (facultatif), 11.Q8 (facultatif), 11.Q11 (facultatif), 11.Q12 (facultatif), 11.3 (facultatif)

Corrigés à lire : 11.6, 11.11, 11.26.

</details>

<details><summary><b>CP2</b> Checkpoint II — Concepts (rapide) : 13 ex., 2,0 h — examen blanc · révision cumulative · mini-projet : évaluation honnête</summary>

CP2.1–13

</details>

### Partie III · ML classique

<details><summary><b>ch. 12</b> Préparation des données (rapide) : 36 ex., 7,8 h — pandas · standardiser et encoder · imputation · PCA · fuite par le prétraitement</summary>

12.Q1–Q11, 12.R1–R3, 12.1–2, 12.4, 12.9–11, 12.13–17, 12.19–20, 12.22–23, 12.28, 12.31, 12.E1–E5

Corrigés à lire : 12.7.

</details>

<details><summary><b>ch. 13</b> Classifieurs (rapide) : 33 ex., 7,0 h — kNN · SVM et noyau · arbre de décision · Naïve Bayes · régression logistique</summary>

13.Q1–Q12, 13.R1–R3, 13.1–2, 13.10–14, 13.16, 13.19, 13.23, 13.30–31, 13.33, 13.E1–E5

Corrigés à lire : 13.4.

</details>

<details><summary><b>ch. 14</b> Ensembles (rapide) : 31 ex., 6,2 h — bagging et forêt aléatoire · AdaBoost · gradient boosting · stacking</summary>

14.Q1–Q11, 14.R1–R3, 14.1, 14.5, 14.7–9, 14.11, 14.13, 14.15, 14.20, 14.26, 14.29–30, 14.E1–E5

Corrigés à lire : 14.4.

</details>

<details><summary><b>ch. 15</b> scikit-learn (rapide) : 35 ex., 7,5 h — Pipeline · ColumnTransformer · GridSearchCV · seuil de décision · classes déséquilibrées</summary>

15.Q1–Q12, 15.R1–R3, 15.1–2, 15.6–7, 15.9–10, 15.12, 15.17–18, 15.22, 15.24–26, 15.28, 15.30, 15.E1–E5

Corrigés à lire : 15.4.

</details>

<details><summary><b>CP3</b> Checkpoint III — ML classique (rapide) : 14 ex., 1,9 h — examen blanc · révision cumulative · mini-projet : pipeline tabulaire et équité</summary>

CP3.1–14

</details>

### Partie IV · Réseaux

<details><summary><b>ch. 16</b> Réseaux feed-forward (rapide) : 23 ex., 3,7 h — passe avant · formes d'un mini-batch · initialisation · comptage des paramètres</summary>

16.Q1–Q4, 16.Q8–Q10, 16.R1–R3, 16.1–3, 16.8–9, 16.12–14, 16.17, 16.E1–E4

Corrigés à lire : 16.23.

</details>

<details><summary><b>ch. 17</b> Fonctions d'activation (rapide) : 24 ex., 5,0 h — ReLU, GELU, sigmoïde · softmax stable · saturation · neurones morts</summary>

17.Q1, 17.Q3, 17.Q6, 17.Q8–Q9, 17.Q11–Q12, 17.R1–R3, 17.1–2, 17.6, 17.11–15, 17.20, 17.23, 17.E1–E4

</details>

<details><summary><b>ch. 18</b> Rétropropagation (rapide) : 32 ex., 6,8 h — rétropropagation · deltas · losses sur les logits · vérification du gradient</summary>

18.Q1–Q4, 18.Q6–Q11, 18.R1–R3, 18.1–4, 18.9–10, 18.12, 18.14–16, 18.18–19, 18.22, 18.30, 18.E1–E5

Corrigés à lire : 18.24.

</details>

<details><summary><b>ch. 19</b> Optimiseurs (rapide) : 29 ex., 5,5 h — momentum · Adam et AdamW · plannings de learning rate · gradient clipping</summary>

19.Q1–Q3, 19.Q5, 19.Q7–Q9, 19.Q11–Q12, 19.R1–R3, 19.1, 19.4–5, 19.9–11, 19.14, 19.16, 19.18–19, 19.23–24, 19.E1–E5

Corrigés à lire : 19.25.

</details>

<details><summary><b>ch. 20</b> Deep learning et premiers pas en PyTorch (rapide) : 34 ex., 9,6 h — tenseurs et autograd · boucle PyTorch · dropout et batchnorm · connexions résiduelles</summary>

20.Q1–Q7, 20.Q11–Q12, 20.R1–R3, 20.1–3, 20.10–11, 20.13, 20.15–19, 20.22–25, 20.27–28, 20.E1–E5

</details>

<details><summary><b>CP4</b> Checkpoint IV — Réseaux de neurones (rapide) : 15 ex., 2,0 h — examen blanc · révision cumulative · mini-projet : mini-framework NumPy</summary>

CP4.1–15

</details>

### Partie V · Architectures

<details><summary><b>ch. 21</b> Réseaux convolutifs (CNN) (rapide) : 29 ex., 6,7 h — convolution · padding et stride · champ récepteur · CNN en PyTorch · FGSM</summary>

21.Q1–Q6, 21.Q11–Q12, 21.R1–R3, 21.1–4, 21.8–10, 21.12, 21.22–24, 21.27, 21.29, 21.E1–E5

</details>

<details><summary><b>ch. 22</b> Réseaux récurrents (RNN, LSTM, GRU) (rapide) : 29 ex., 6,4 h — cellule RNN · LSTM et GRU · gradient évanescent · séries temporelles · génération de texte</summary>

22.Q1–Q3, 22.Q5–Q6, 22.Q8, 22.Q10, 22.Q12, 22.R1–R3, 22.1–3, 22.5, 22.8–9, 22.12–13, 22.15, 22.20–23, 22.E1–E5

</details>

<details><summary><b>ch. 23</b> PyTorch en pratique 1 : du dataset au modèle sauvegardé (rapide) : 29 ex., 7,2 h — Dataset et DataLoader · fonction fit() · checkpoints · callbacks</summary>

23.Q6, 23.Q9–Q12, 23.R1–R3, 23.1, 23.3–4, 23.9, 23.12–13, 23.15–19, 23.21–23, 23.25, 23.30, 23.E1–E5

Corrigés à lire : 23.2, 23.6–7.

</details>

<details><summary><b>ch. 24</b> PyTorch en pratique 2 : améliorer, chercher, CNN et RNN (rapide) : 33 ex., 9,0 h — journal d'expériences · recherche d'hyperparamètres · CNN profonds · augmentation de données</summary>

24.Q1–Q4, 24.Q7–Q8, 24.Q10–Q11, 24.R1–R3, 24.1–2, 24.4, 24.7–9, 24.11–12, 24.14, 24.16–20, 24.22–23, 24.28, 24.E1–E5

</details>

<details><summary><b>CP5</b> Checkpoint V — Architectures (CNN, RNN, PyTorch en pratique) (rapide) : 15 ex., 2,0 h — examen blanc · révision cumulative · mini-projet : classifieur CIFAR-10</summary>

CP5.1–15

</details>

### Partie VI · Génératif et RL

<details><summary><b>ch. 25</b> Autoencodeurs et VAE (rapide) : 41 ex., 9,3 h — autoencodeur · débruitage · VAE · reparamétrisation · détection d'anomalies</summary>

25.Q1–Q12, 25.R1–R3, 25.1, 25.3, 25.5, 25.9–12, 25.14–16, 25.20–21, 25.24, 25.26, 25.28–31, 25.34–35, 25.37, 25.E1–E5

Corrigés à lire : 25.6–7.

</details>

<details><summary><b>ch. 26</b> Apprentissage par renforcement (rapide) : 39 ex., 10 h — Q-learning et SARSA · exploration · mémoire de rejeu · gymnasium</summary>

26.Q1–Q12, 26.R1–R3, 26.1–4, 26.9–11, 26.13–14, 26.16, 26.19–23, 26.28, 26.31, 26.34, 26.36, 26.E1–E5

Corrigés à lire : 26.5.

</details>

<details><summary><b>ch. 27</b> Réseaux antagonistes génératifs (GAN) (rapide) : 28 ex., 4,8 h — générateur et discriminateur · DCGAN · effondrement de mode · distance de Fréchet</summary>

27.Q1–Q10, 27.R1–R3, 27.1, 27.3–4, 27.7–9, 27.12–14, 27.20, 27.E1–E5

</details>

<details><summary><b>ch. 28</b> Applications créatives (rapide) : 28 ex., 4,1 h — hooks PyTorch · visualiser un filtre · matrice de Gram · transfert de style · décodage de texte</summary>

28.Q1–Q10, 28.R1–R3, 28.1–2, 28.6, 28.8–9, 28.11–13, 28.18, 28.E1–E4

28.20 (facultatif), 28.23 (facultatif)

</details>

<details><summary><b>ch. 29</b> Datasets et préparation du projet final (rapide) : 26 ex., 5,7 h — sources et licences · audit de qualité · décalage de distribution · data card</summary>

29.Q1–Q8, 29.R1–R3, 29.4–5, 29.7–15, 29.E1–E4

Corrigés à lire : 29.6.

</details>

<details><summary><b>CP6</b> Checkpoint VI — Génératif et apprentissage par renforcement (rapide) : 14 ex., 2,0 h — examen blanc · révision cumulative · mini-projet : VAE contre GAN</summary>

CP6.1–14

</details>

### Partie VII · Bonus

<details><summary><b>ch. B1</b> Transfer learning et modèles pré-entraînés (rapide) : 33 ex., 7,8 h — extraction de features · fine-tuning · CLIP zéro-shot · oubli catastrophique</summary>

B1.Q1–Q10, B1.R1–R3, B1.1, B1.4–5, B1.7–9, B1.11, B1.13, B1.17–20, B1.24, B1.26–27, B1.E1–E5

Corrigés à lire : B1.2–3.

</details>

<details><summary><b>ch. B2</b> Tokenisation et embeddings (rapide) : 33 ex., 7,1 h — Unicode · BPE from scratch · embeddings · recherche sémantique</summary>

B2.Q1–Q2, B2.Q4–Q11, B2.R1–R3, B2.1, B2.3, B2.5, B2.8, B2.10–11, B2.13–18, B2.23, B2.28, B2.30, B2.E1–E5

Corrigés à lire : B2.2, B2.4.

</details>

<details><summary><b>ch. B3</b> Attention et Transformers : un mini-GPT from scratch (rapide) : 33 ex., 9,4 h — attention multi-têtes · masque causal · mini-GPT · KV cache</summary>

B3.Q1–Q7, B3.Q9–Q11, B3.R1–R3, B3.1–3, B3.5, B3.8–9, B3.12, B3.14–15, B3.17–20, B3.23, B3.31, B3.E1–E5

Corrigés à lire : B3.4, B3.7.

</details>

<details><summary><b>ch. B4</b> LLM en pratique : Hugging Face, prompting, RAG et LoRA (rapide) : 37 ex., 10 h — prompting · BM25 et RAG · LoRA · évaluation de LLM</summary>

B4.Q1–Q12, B4.R1–R3, B4.1, B4.3–4, B4.7–9, B4.12, B4.14–15, B4.17–22, B4.25–26, B4.E1–E5

Corrigés à lire : B4.2, B4.5–6.

</details>

<details><summary><b>ch. B5</b> Modèles de diffusion : un DDPM minimal (rapide) : 34 ex., 8,4 h — processus direct · pas DDPM et DDIM · U-Net · guidance · mémorisation</summary>

B5.Q1–Q3, B5.Q5–Q11, B5.R1–R3, B5.1–2, B5.4, B5.8–10, B5.12–14, B5.16–17, B5.19, B5.21–24, B5.E1–E5

Corrigés à lire : B5.5–7.

</details>

<details><summary><b>ch. B6</b> Explicabilité, équité et éthique (rapide) : 33 ex., 9,1 h — Shapley et SHAP · Grad-CAM · audit d'équité · RGPD et AI Act</summary>

B6.Q1–Q5, B6.Q8–Q12, B6.R1–R3, B6.1, B6.5, B6.8–10, B6.12, B6.14–15, B6.18, B6.20, B6.23–24, B6.26–28, B6.E1–E5

Corrigés à lire : B6.2–4.

</details>

<details><summary><b>ch. B7</b> Du notebook à la production (rapide) : 28 ex., 7,3 h — paquet Python · tests et intégration continue · API FastAPI · Docker · dérive</summary>

B7.Q1–Q8, B7.Q11, B7.R1–R3, B7.5–7, B7.9–11, B7.14–15, B7.17–18, B7.23, B7.E1–E5

Corrigés à lire : B7.3.

</details>

<details><summary><b>ch. B8</b> RL moderne : DQN, gradient de politique, PPO et RLHF (rapide) : 27 ex., 4,6 h — DQN · gradient de politique · PPO · RLHF et DPO · piratage de la récompense</summary>

B8.Q1, B8.Q3–Q12, B8.R1–R3, B8.1, B8.4–5, B8.8–10, B8.12–13, B8.E1–E5

Corrigés à lire : B8.2–3.

</details>

<details><summary><b>ch. B9</b> Mesurer sans se mentir : statistiques de l'évaluation (rapide) : 28 ex., 6,3 h — bootstrap_ci et paired_bootstrap_diff · Quatre métriques · mcnemar_test et permutation_test · La fonction compare_models qui conclut trop…</summary>

B9.Q1–Q5, B9.Q7–Q8, B9.R1–R3, B9.1, B9.3, B9.5, B9.7–9, B9.13–14, B9.16, B9.18, B9.20, B9.22–24, B9.E1–E4

Corrigés à lire : B9.2.

</details>

<details><summary><b>ch. B10</b> SQL et la donnée avant le modèle (rapide) : 22 ex., 4,0 h — Jointures sur la boutique · le dernier événement par client · point_in_time_features · Les classiques d'entretien</summary>

B10.Q1–Q5, B10.R1–R3, B10.1, B10.4, B10.6–9, B10.11, B10.13, B10.15–16, B10.19, B10.E1–E3

</details>

<details><summary><b>ch. B11</b> Évaluer et servir un LLM (rapide) : 27 ex., 6,0 h — Quatre métriques contre des notes humaines · Le harnais d'évaluation qui flatte le… · Cinq formulations d'un QCM · Un jeu de tests adverses versionné</summary>

B11.Q1–Q4, B11.R1–R3, B11.1–2, B11.4–7, B11.9–13, B11.15–17, B11.19–21, B11.E1–E3

</details>

### Partie PF · Projet final

<details><summary><b>PF</b> Projet final : un projet de bout en bout sur ton propre dataset (rapide) : 13 ex., 41 h — ton dataset · baselines · test scellé · ablations · soutenance</summary>

PF.1–13

</details>

<a id="maths"></a>

## Parcours orienté maths

Pour comprendre en profondeur : calculs à la main, démonstrations, estimations de Fermi et implémentations à forte composante mathématique.

![Parcours orienté maths : une case par chapitre, proportionnelle à son temps, dans l'ordre historique](figures/frise_maths.svg)

**852 exercices, 315 h d'exercices, ≈ 456 h au total.** La frise suit l'ordre historique ; les chapitres ci-dessous sont rangés par partie (clique sur une ligne pour voir ses ID).

### Partie 0 · Prérequis

<details><summary><b>ch. 0A</b> Python, notebooks et outils (maths) : 34 ex., 9,3 h — Python et NumPy · classes · pytest · git · pandas</summary>

0A.Q11, 0A.1–8, 0A.14, 0A.16, 0A.18, 0A.20–28, 0A.30, 0A.32–35, 0A.44, 0A.47, 0A.49, 0A.51–53, 0A.63–64

</details>

<details><summary><b>ch. 0B</b> Maths du lycée au ML (maths) : 64 ex., 15 h — dérivées et règle de la chaîne · vecteurs et matrices · lignes de niveau · probabilités</summary>

0B.Q1–Q12, 0B.1–6, 0B.8–30, 0B.32–44, 0B.47–54

0B.7 (facultatif), 0B.46 (facultatif)

Corrigés à lire : 0B.R1–R3.

</details>

### Partie I · Fondations

<details><summary><b>ch. 1</b> Introduction au machine learning et au deep learning (maths) : 9 ex., 2,0 h — vocabulaire du ML · boucle d'entraînement · généralisation · panorama 2026</summary>

1.R1, 1.R3, 1.1–5, 1.11, 1.16

</details>

<details><summary><b>ch. 2</b> Hasard et statistiques de base (maths) : 29 ex., 8,8 h — statistiques descriptives · bootstrap · intervalle de confiance · corrélation</summary>

2.Q2, 2.Q4–Q5, 2.Q7, 2.Q11, 2.R3, 2.1–8, 2.11, 2.13, 2.15–16, 2.18–19, 2.21–23, 2.26–28, 2.30, 2.32

2.25 (facultatif)

Corrigés à lire : 2.Q9, 2.12.

</details>

<details><summary><b>ch. 3</b> Probabilités et mesure de la qualité (maths) : 23 ex., 8,6 h — probabilité conditionnelle · matrice de confusion · precision et recall · ROC et AUC · calibration</summary>

3.Q4, 3.R1–R2, 3.1–8, 3.12–13, 3.15–16, 3.19–21, 3.24–28

</details>

<details><summary><b>ch. 4</b> Règle de Bayes (maths) : 19 ex., 5,6 h — prior et posterior · mise à jour séquentielle · log-probabilités · MAP</summary>

4.Q6–Q7, 4.R1, 4.R3, 4.1–8, 4.14, 4.16, 4.18, 4.21–22, 4.24–25

</details>

<details><summary><b>ch. 5</b> Courbes et surfaces (maths) : 22 ex., 5,8 h — dérivée numérique · gradient · descente de gradient · point selle</summary>

5.Q3, 5.Q5–Q7, 5.Q9, 5.R2–R3, 5.1–7, 5.9, 5.11–13, 5.15, 5.17–18, 5.24

</details>

<details><summary><b>ch. 6</b> Théorie de l'information (maths) : 23 ex., 7,4 h — entropie · cross-entropy · divergence KL · Huffman · perplexité</summary>

6.Q5, 6.Q8, 6.Q11, 6.R1–R3, 6.1–8, 6.10, 6.12–13, 6.16, 6.20, 6.22–24, 6.26

</details>

<details><summary><b>CP1</b> Checkpoint I — Fondations (maths) : 14 ex., 1,9 h — examen blanc · révision cumulative · mini-projet : détecteur de langue</summary>

CP1.1–14

</details>

### Partie II · Concepts

<details><summary><b>ch. 7</b> Classification (maths) : 20 ex., 6,6 h — frontière de décision · k-means et k-means++ · silhouette · malédiction de la dimension</summary>

7.Q9, 7.Q11, 7.R1–R3, 7.1–4, 7.7, 7.13, 7.15, 7.19–20, 7.25–26, 7.28

7.5 (facultatif), 7.6 (facultatif), 7.21 (facultatif)

</details>

<details><summary><b>ch. 8</b> Entraînement et test (maths) : 16 ex., 5,8 h — validation et test · validation croisée · fuite de données · test par permutation</summary>

8.Q10, 8.R2, 8.1–6, 8.8, 8.11, 8.13–14, 8.21–23, 8.26

</details>

<details><summary><b>ch. 9</b> Overfitting et underfitting (maths) : 21 ex., 6,8 h — overfitting · Ridge et Lasso · courbes de validation · biais et variance</summary>

9.Q7, 9.R2–R3, 9.1–5, 9.9, 9.11, 9.14–17, 9.23–24, 9.30

9.6 (facultatif), 9.7 (facultatif), 9.26 (facultatif), 9.27 (facultatif)

</details>

<details><summary><b>ch. 10</b> Neurones (maths) : 15 ex., 4,8 h — perceptron · séparabilité linéaire · XOR</summary>

10.R2, 10.1–6, 10.9, 10.12, 10.14–15, 10.17, 10.21, 10.23

10.7 (facultatif)

</details>

<details><summary><b>ch. 11</b> Apprentissage et raisonnement (maths) : 14 ex., 4,0 h — induction et biais d'échantillonnage · bandit manchot · ε-greedy, UCB, Thompson · regret</summary>

11.R3, 11.1–2, 11.4, 11.6–8, 11.19–21, 11.23

11.3 (facultatif), 11.5 (facultatif), 11.15 (facultatif)

</details>

<details><summary><b>CP2</b> Checkpoint II — Concepts (maths) : 13 ex., 2,0 h — examen blanc · révision cumulative · mini-projet : évaluation honnête</summary>

CP2.1–13

</details>

### Partie III · ML classique

<details><summary><b>ch. 12</b> Préparation des données (maths) : 20 ex., 5,7 h — pandas · standardiser et encoder · imputation · PCA · fuite par le prétraitement</summary>

12.Q5, 12.Q7, 12.Q9, 12.R1–R3, 12.1–4, 12.6–8, 12.16, 12.22–24, 12.27, 12.29

12.5 (facultatif)

</details>

<details><summary><b>ch. 13</b> Classifieurs (maths) : 24 ex., 11 h — kNN · SVM et noyau · arbre de décision · Naïve Bayes · régression logistique</summary>

13.Q5–Q6, 13.Q9, 13.Q11, 13.R1–R3, 13.1–9, 13.16–17, 13.20, 13.22, 13.24, 13.26, 13.28, 13.32

</details>

<details><summary><b>ch. 14</b> Ensembles (maths) : 15 ex., 4,2 h — bagging et forêt aléatoire · AdaBoost · gradient boosting · stacking</summary>

14.Q4, 14.Q9, 14.Q11, 14.R1–R3, 14.1, 14.3–7, 14.13, 14.25

14.2 (facultatif)

</details>

<details><summary><b>ch. 15</b> scikit-learn (maths) : 15 ex., 3,3 h — Pipeline · ColumnTransformer · GridSearchCV · seuil de décision · classes déséquilibrées</summary>

15.Q8, 15.R1–R3, 15.1–5, 15.9, 15.17–20

15.15 (facultatif)

</details>

<details><summary><b>CP3</b> Checkpoint III — ML classique (maths) : 14 ex., 1,9 h — examen blanc · révision cumulative · mini-projet : pipeline tabulaire et équité</summary>

CP3.1–14

</details>

### Partie IV · Réseaux

<details><summary><b>ch. 16</b> Réseaux feed-forward (maths) : 17 ex., 5,6 h — passe avant · formes d'un mini-batch · initialisation · comptage des paramètres</summary>

16.Q10, 16.R3, 16.1–4, 16.6–8, 16.10, 16.13–14, 16.17, 16.19, 16.22–23

16.5 (facultatif)

</details>

<details><summary><b>ch. 17</b> Fonctions d'activation (maths) : 18 ex., 6,5 h — ReLU, GELU, sigmoïde · softmax stable · saturation · neurones morts</summary>

17.R3, 17.1–4, 17.6–8, 17.10, 17.12–16, 17.19, 17.21, 17.23

17.5 (facultatif)

</details>

<details><summary><b>ch. 18</b> Rétropropagation (maths) : 20 ex., 8,9 h — rétropropagation · deltas · losses sur les logits · vérification du gradient</summary>

18.R1, 18.1–9, 18.11–12, 18.14–16, 18.18, 18.22, 18.26–27, 18.30

Corrigés à lire : 18.Q8.

</details>

<details><summary><b>ch. 19</b> Optimiseurs (maths) : 18 ex., 6,7 h — momentum · Adam et AdamW · plannings de learning rate · gradient clipping</summary>

19.Q6, 19.R1, 19.1–9, 19.12, 19.16–19, 19.23, 19.26

</details>

<details><summary><b>ch. 20</b> Deep learning et premiers pas en PyTorch (maths) : 19 ex., 8,3 h — tenseurs et autograd · boucle PyTorch · dropout et batchnorm · connexions résiduelles</summary>

20.1, 20.3–5, 20.7–9, 20.12–13, 20.15–19, 20.22–23, 20.25, 20.32

20.6 (facultatif)

Corrigés à lire : 20.Q11.

</details>

<details><summary><b>CP4</b> Checkpoint IV — Réseaux de neurones (maths) : 15 ex., 2,0 h — examen blanc · révision cumulative · mini-projet : mini-framework NumPy</summary>

CP4.1–15

</details>

### Partie V · Architectures

<details><summary><b>ch. 21</b> Réseaux convolutifs (CNN) (maths) : 21 ex., 10 h — convolution · padding et stride · champ récepteur · CNN en PyTorch · FGSM</summary>

21.Q3, 21.Q9, 21.R2, 21.1–8, 21.11–12, 21.14–15, 21.18, 21.22, 21.27–28, 21.30–31

</details>

<details><summary><b>ch. 22</b> Réseaux récurrents (RNN, LSTM, GRU) (maths) : 14 ex., 5,8 h — cellule RNN · LSTM et GRU · gradient évanescent · séries temporelles · génération de texte</summary>

22.Q6, 22.1–8, 22.11, 22.13, 22.15–16, 22.19

</details>

<details><summary><b>ch. 23</b> PyTorch en pratique 1 : du dataset au modèle sauvegardé (maths) : 15 ex., 5,8 h — Dataset et DataLoader · fonction fit() · checkpoints · callbacks</summary>

23.R3, 23.1–4, 23.7–8, 23.11–13, 23.15–16, 23.18, 23.23, 23.25

Corrigés à lire : 23.6.

</details>

<details><summary><b>ch. 24</b> PyTorch en pratique 2 : améliorer, chercher, CNN et RNN (maths) : 13 ex., 4,8 h — journal d'expériences · recherche d'hyperparamètres · CNN profonds · augmentation de données</summary>

24.R2, 24.1–7, 24.10, 24.19–20, 24.22–23

</details>

<details><summary><b>CP5</b> Checkpoint V — Architectures (CNN, RNN, PyTorch en pratique) (maths) : 15 ex., 2,0 h — examen blanc · révision cumulative · mini-projet : classifieur CIFAR-10</summary>

CP5.1–15

</details>

### Partie VI · Génératif et RL

<details><summary><b>ch. 25</b> Autoencodeurs et VAE (maths) : 24 ex., 11 h — autoencodeur · débruitage · VAE · reparamétrisation · détection d'anomalies</summary>

25.Q9, 25.Q12, 25.R3, 25.1–10, 25.13, 25.15–16, 25.20, 25.23, 25.28–30, 25.34, 25.36, 25.38

</details>

<details><summary><b>ch. 26</b> Apprentissage par renforcement (maths) : 19 ex., 8,5 h — Q-learning et SARSA · exploration · mémoire de rejeu · gymnasium</summary>

26.Q6, 26.Q8, 26.1–9, 26.12–14, 26.19–22, 26.26

</details>

<details><summary><b>ch. 27</b> Réseaux antagonistes génératifs (GAN) (maths) : 15 ex., 6,0 h — générateur et discriminateur · DCGAN · effondrement de mode · distance de Fréchet</summary>

27.Q5, 27.1–7, 27.10–12, 27.18, 27.20, 27.22, 27.27

</details>

<details><summary><b>ch. 28</b> Applications créatives (maths) : 13 ex., 3,5 h — hooks PyTorch · visualiser un filtre · matrice de Gram · transfert de style · décodage de texte</summary>

28.Q7, 28.1–7, 28.10–11, 28.18

28.23 (facultatif), 28.25 (facultatif)

</details>

<details><summary><b>ch. 29</b> Datasets et préparation du projet final (maths) : 13 ex., 5,0 h — sources et licences · audit de qualité · décalage de distribution · data card</summary>

29.1–3, 29.6–15

Corrigés à lire : 29.4.

</details>

<details><summary><b>CP6</b> Checkpoint VI — Génératif et apprentissage par renforcement (maths) : 14 ex., 2,0 h — examen blanc · révision cumulative · mini-projet : VAE contre GAN</summary>

CP6.1–14

</details>

### Partie VII · Bonus

<details><summary><b>ch. B1</b> Transfer learning et modèles pré-entraînés (maths) : 11 ex., 4,4 h — extraction de features · fine-tuning · CLIP zéro-shot · oubli catastrophique</summary>

B1.1–7, B1.10–11, B1.13, B1.16

</details>

<details><summary><b>ch. B2</b> Tokenisation et embeddings (maths) : 17 ex., 6,7 h — Unicode · BPE from scratch · embeddings · recherche sémantique</summary>

B2.Q12, B2.1–9, B2.12, B2.15–17, B2.19–20, B2.22

</details>

<details><summary><b>ch. B3</b> Attention et Transformers : un mini-GPT from scratch (maths) : 17 ex., 8,6 h — attention multi-têtes · masque causal · mini-GPT · KV cache</summary>

B3.Q3, B3.1–8, B3.11–12, B3.14–15, B3.18–20, B3.26

</details>

<details><summary><b>ch. B4</b> LLM en pratique : Hugging Face, prompting, RAG et LoRA (maths) : 8 ex., 3,2 h — prompting · BM25 et RAG · LoRA · évaluation de LLM</summary>

B4.1–3, B4.5–7, B4.11, B4.25

</details>

<details><summary><b>ch. B5</b> Modèles de diffusion : un DDPM minimal (maths) : 17 ex., 7,2 h — processus direct · pas DDPM et DDIM · U-Net · guidance · mémorisation</summary>

B5.Q3, B5.1–8, B5.11–12, B5.14, B5.16–20

</details>

<details><summary><b>ch. B6</b> Explicabilité, équité et éthique (maths) : 11 ex., 4,6 h — Shapley et SHAP · Grad-CAM · audit d'équité · RGPD et AI Act</summary>

B6.Q4, B6.1–7, B6.11, B6.14, B6.18

</details>

<details><summary><b>ch. B7</b> Du notebook à la production (maths) : 5 ex., 1,4 h — paquet Python · tests et intégration continue · API FastAPI · Docker · dérive</summary>

B7.1–5

</details>

<details><summary><b>ch. B8</b> RL moderne : DQN, gradient de politique, PPO et RLHF (maths) : 13 ex., 4,5 h — DQN · gradient de politique · PPO · RLHF et DPO · piratage de la récompense</summary>

B8.Q6, B8.1–8, B8.11, B8.18–19, B8.25

</details>

<details><summary><b>ch. B9</b> Mesurer sans se mentir : statistiques de l'évaluation (maths) : 13 ex., 4,6 h — Bootstrap apparié à la main · Le meilleur de m modèles identiques · bootstrap_ci et paired_bootstrap_diff · mcnemar_test et permutation_test</summary>

B9.Q2, B9.Q6, B9.1–7, B9.10, B9.13, B9.16, B9.20

</details>

<details><summary><b>ch. B10</b> SQL et la donnée avant le modèle (maths) : 9 ex., 2,2 h — Exécuter une requête à la main · Combien de lignes ? INNER · Fenêtres à la main · point_in_time_features</summary>

B10.1–5, B10.9, B10.15–17

</details>

<details><summary><b>ch. B11</b> Évaluer et servir un LLM (maths) : 11 ex., 3,0 h — Servir à la main · ngram_overlap, puis l'audit de contamination d'un… · Cinq formulations d'un QCM · Lire le tableau de bord de…</summary>

B11.1–5, B11.9, B11.11, B11.14–15, B11.19, B11.21

</details>

### Partie PF · Projet final

<details><summary><b>PF</b> Projet final : un projet de bout en bout sur ton propre dataset (maths) : 13 ex., 41 h — ton dataset · baselines · test scellé · ablations · soutenance</summary>

PF.1–13

</details>

<a id="code"></a>

## Parcours orienté code

Pour devenir solide en implémentation : from scratch, bibliothèques, chasses au bug, défis, expériences et compétences pro.

![Parcours orienté code : une case par chapitre, proportionnelle à son temps, dans l'ordre historique](figures/frise_code.svg)

**954 exercices, 467 h d'exercices, ≈ 627 h au total.** La frise suit l'ordre historique ; les chapitres ci-dessous sont rangés par partie (clique sur une ligne pour voir ses ID).

### Partie 0 · Prérequis

<details><summary><b>ch. 0A</b> Python, notebooks et outils (code) : 75 ex., 19 h — Python et NumPy · classes · pytest · git · pandas</summary>

0A.Q3–Q12, 0A.1–4, 0A.6–8, 0A.10–41, 0A.44, 0A.47, 0A.49, 0A.51–67

0A.42 (facultatif), 0A.43 (facultatif), 0A.45 (facultatif), 0A.46 (facultatif), 0A.48 (facultatif), 0A.50 (facultatif)

Corrigés à lire : 0A.5.

</details>

<details><summary><b>ch. 0B</b> Maths du lycée au ML (code) : 25 ex., 6,8 h — dérivées et règle de la chaîne · vecteurs et matrices · lignes de niveau · probabilités</summary>

0B.R1–R3, 0B.32–45, 0B.47–49, 0B.51–54

0B.46 (facultatif)

Corrigés à lire : 0B.2–4, 0B.6–9, 0B.12–13, 0B.15, 0B.17–18, 0B.20–23, 0B.25–27, 0B.29–30.

</details>

### Partie I · Fondations

<details><summary><b>ch. 1</b> Introduction au machine learning et au deep learning (code) : 18 ex., 6,1 h — vocabulaire du ML · boucle d'entraînement · généralisation · panorama 2026</summary>

1.R2, 1.9–25

Corrigés à lire : 1.Q10, 1.R3.

</details>

<details><summary><b>ch. 2</b> Hasard et statistiques de base (code) : 20 ex., 7,8 h — statistiques descriptives · bootstrap · intervalle de confiance · corrélation</summary>

2.R2, 2.13–24, 2.26, 2.28–32

2.25 (facultatif)

Corrigés à lire : 2.Q9, 2.1–4, 2.7, 2.11–12.

</details>

<details><summary><b>ch. 3</b> Probabilités et mesure de la qualité (code) : 18 ex., 7,6 h — probabilité conditionnelle · matrice de confusion · precision et recall · ROC et AUC · calibration</summary>

3.R3, 3.12–26, 3.28–29

Corrigés à lire : 3.2–3, 3.5–7.

</details>

<details><summary><b>ch. 4</b> Règle de Bayes (code) : 15 ex., 6,4 h — prior et posterior · mise à jour séquentielle · log-probabilités · MAP</summary>

4.12–26

Corrigés à lire : 4.1, 4.4.

</details>

<details><summary><b>ch. 5</b> Courbes et surfaces (code) : 14 ex., 5,9 h — dérivée numérique · gradient · descente de gradient · point selle</summary>

5.11–16, 5.18–20, 5.22–25

5.21 (facultatif)

Corrigés à lire : 5.1–3, 5.5.

</details>

<details><summary><b>ch. 6</b> Théorie de l'information (code) : 15 ex., 7,3 h — entropie · cross-entropy · divergence KL · Huffman · perplexité</summary>

6.12–19, 6.21–27

Corrigés à lire : 6.1, 6.3–6.

</details>

<details><summary><b>CP1</b> Checkpoint I — Fondations (code) : 14 ex., 1,9 h — examen blanc · révision cumulative · mini-projet : détecteur de langue</summary>

CP1.1–14

</details>

### Partie II · Concepts

<details><summary><b>ch. 7</b> Classification (code) : 22 ex., 12 h — frontière de décision · k-means et k-means++ · silhouette · malédiction de la dimension</summary>

7.9, 7.11–20, 7.22–31

7.21 (facultatif)

Corrigés à lire : 7.R2–R3, 7.1–7.

</details>

<details><summary><b>ch. 8</b> Entraînement et test (code) : 18 ex., 8,2 h — validation et test · validation croisée · fuite de données · test par permutation</summary>

8.11–27

8.28 (facultatif)

Corrigés à lire : 8.1, 8.3, 8.6.

</details>

<details><summary><b>ch. 9</b> Overfitting et underfitting (code) : 20 ex., 8,8 h — overfitting · Ridge et Lasso · courbes de validation · biais et variance</summary>

9.12–24, 9.28–31

9.25 (facultatif), 9.26 (facultatif), 9.27 (facultatif)

Corrigés à lire : 9.1–5, 9.7, 9.11.

</details>

<details><summary><b>ch. 10</b> Neurones (code) : 14 ex., 6,1 h — perceptron · séparabilité linéaire · XOR</summary>

10.12–25

Corrigés à lire : 10.4–6.

</details>

<details><summary><b>ch. 11</b> Apprentissage et raisonnement (code) : 15 ex., 6,3 h — induction et biais d'échantillonnage · bandit manchot · ε-greedy, UCB, Thompson · regret</summary>

11.13, 11.17–27

11.14 (facultatif), 11.15 (facultatif), 11.16 (facultatif)

Corrigés à lire : 11.2–4, 11.6, 11.8.

</details>

<details><summary><b>CP2</b> Checkpoint II — Concepts (code) : 13 ex., 2,0 h — examen blanc · révision cumulative · mini-projet : évaluation honnête</summary>

CP2.1–13

</details>

### Partie III · ML classique

<details><summary><b>ch. 12</b> Préparation des données (code) : 27 ex., 12 h — pandas · standardiser et encoder · imputation · PCA · fuite par le prétraitement</summary>

12.R1–R3, 12.11–33

12.34 (facultatif)

Corrigés à lire : 12.1–2, 12.4, 12.7.

</details>

<details><summary><b>ch. 13</b> Classifieurs (code) : 27 ex., 17 h — kNN · SVM et noyau · arbre de décision · Naïve Bayes · régression logistique</summary>

13.R1–R3, 13.12–32, 13.34–36

Corrigés à lire : 13.1, 13.3–8.

</details>

<details><summary><b>ch. 14</b> Ensembles (code) : 28 ex., 15 h — bagging et forêt aléatoire · AdaBoost · gradient boosting · stacking</summary>

14.R1–R3, 14.10–33

14.34 (facultatif)

Corrigés à lire : 14.1, 14.3, 14.5–7.

</details>

<details><summary><b>ch. 15</b> scikit-learn (code) : 31 ex., 11 h — Pipeline · ColumnTransformer · GridSearchCV · seuil de décision · classes déséquilibrées</summary>

15.Q2–Q4, 15.Q7, 15.R1–R3, 15.8–12, 15.14, 15.17–31

15.13 (facultatif), 15.15 (facultatif), 15.16 (facultatif)

Corrigés à lire : 15.1–6.

</details>

<details><summary><b>CP3</b> Checkpoint III — ML classique (code) : 14 ex., 1,9 h — examen blanc · révision cumulative · mini-projet : pipeline tabulaire et équité</summary>

CP3.1–14

</details>

### Partie IV · Réseaux

<details><summary><b>ch. 16</b> Réseaux feed-forward (code) : 13 ex., 5,5 h — passe avant · formes d'un mini-batch · initialisation · comptage des paramètres</summary>

16.11–21, 16.23–24

Corrigés à lire : 16.1, 16.3–4.

</details>

<details><summary><b>ch. 17</b> Fonctions d'activation (code) : 13 ex., 5,9 h — ReLU, GELU, sigmoïde · softmax stable · saturation · neurones morts</summary>

17.11–20, 17.22–24

Corrigés à lire : 17.1–2.

</details>

<details><summary><b>ch. 18</b> Rétropropagation (code) : 17 ex., 11 h — rétropropagation · deltas · losses sur les logits · vérification du gradient</summary>

18.12–21, 18.23–29

Corrigés à lire : 18.4.

</details>

<details><summary><b>ch. 19</b> Optimiseurs (code) : 15 ex., 8,2 h — momentum · Adam et AdamW · plannings de learning rate · gradient clipping</summary>

19.13–22, 19.24–28

Corrigés à lire : 19.1–2.

</details>

<details><summary><b>ch. 20</b> Deep learning et premiers pas en PyTorch (code) : 19 ex., 12 h — tenseurs et autograd · boucle PyTorch · dropout et batchnorm · connexions résiduelles</summary>

20.13–20, 20.22–24, 20.26–32

20.21 (facultatif)

Corrigés à lire : 20.1.

</details>

<details><summary><b>CP4</b> Checkpoint IV — Réseaux de neurones (code) : 15 ex., 2,0 h — examen blanc · révision cumulative · mini-projet : mini-framework NumPy</summary>

CP4.1–15

</details>

### Partie V · Architectures

<details><summary><b>ch. 21</b> Réseaux convolutifs (CNN) (code) : 21 ex., 13 h — convolution · padding et stride · champ récepteur · CNN en PyTorch · FGSM</summary>

21.12–32

Corrigés à lire : 21.1–7.

</details>

<details><summary><b>ch. 22</b> Réseaux récurrents (RNN, LSTM, GRU) (code) : 18 ex., 11 h — cellule RNN · LSTM et GRU · gradient évanescent · séries temporelles · génération de texte</summary>

22.12–29

Corrigés à lire : 22.1–2, 22.4–6.

</details>

<details><summary><b>ch. 23</b> PyTorch en pratique 1 : du dataset au modèle sauvegardé (code) : 19 ex., 8,9 h — Dataset et DataLoader · fonction fit() · checkpoints · callbacks</summary>

23.12–30

Corrigés à lire : 23.2–4, 23.6–7.

</details>

<details><summary><b>ch. 24</b> PyTorch en pratique 2 : améliorer, chercher, CNN et RNN (code) : 21 ex., 14 h — journal d'expériences · recherche d'hyperparamètres · CNN profonds · augmentation de données</summary>

24.11–12, 24.14–23, 24.25–28, 24.30–31

24.13 (facultatif), 24.24 (facultatif), 24.29 (facultatif)

Corrigés à lire : 24.1–6.

</details>

<details><summary><b>CP5</b> Checkpoint V — Architectures (CNN, RNN, PyTorch en pratique) (code) : 15 ex., 2,0 h — examen blanc · révision cumulative · mini-projet : classifieur CIFAR-10</summary>

CP5.1–15

</details>

### Partie VI · Génératif et RL

<details><summary><b>ch. 25</b> Autoencodeurs et VAE (code) : 26 ex., 16 h — autoencodeur · débruitage · VAE · reparamétrisation · détection d'anomalies</summary>

25.14–39

Corrigés à lire : 25.1, 25.3–8.

</details>

<details><summary><b>ch. 26</b> Apprentissage par renforcement (code) : 26 ex., 17 h — Q-learning et SARSA · exploration · mémoire de rejeu · gymnasium</summary>

26.13–29, 26.31–38

26.30 (facultatif)

Corrigés à lire : 26.1, 26.3–5, 26.8.

</details>

<details><summary><b>ch. 27</b> Réseaux antagonistes génératifs (GAN) (code) : 18 ex., 9,4 h — générateur et discriminateur · DCGAN · effondrement de mode · distance de Fréchet</summary>

27.11–18, 27.20, 27.22–28

27.19 (facultatif), 27.21 (facultatif)

Corrigés à lire : 27.1, 27.3–4, 27.6.

</details>

<details><summary><b>ch. 28</b> Applications créatives (code) : 19 ex., 2,5 h — hooks PyTorch · visualiser un filtre · matrice de Gram · transfert de style · décodage de texte</summary>

28.11–15, 28.18

28.16 (facultatif), 28.17 (facultatif), 28.19 (facultatif), 28.20 (facultatif), 28.21 (facultatif), 28.22 (facultatif), 28.23 (facultatif), 28.24 (facultatif), 28.25 (facultatif), 28.26 (facultatif), 28.27 (facultatif), 28.28 (facultatif), 28.29 (facultatif)

Corrigés à lire : 28.2–3.

</details>

<details><summary><b>ch. 29</b> Datasets et préparation du projet final (code) : 10 ex., 4,8 h — sources et licences · audit de qualité · décalage de distribution · data card</summary>

29.7–16

Corrigés à lire : 29.4, 29.6.

</details>

<details><summary><b>CP6</b> Checkpoint VI — Génératif et apprentissage par renforcement (code) : 14 ex., 2,0 h — examen blanc · révision cumulative · mini-projet : VAE contre GAN</summary>

CP6.1–14

</details>

### Partie VII · Bonus

<details><summary><b>ch. B1</b> Transfer learning et modèles pré-entraînés (code) : 18 ex., 11 h — extraction de features · fine-tuning · CLIP zéro-shot · oubli catastrophique</summary>

B1.11–28

Corrigés à lire : B1.3, B1.5, B1.10.

</details>

<details><summary><b>ch. B2</b> Tokenisation et embeddings (code) : 23 ex., 12 h — Unicode · BPE from scratch · embeddings · recherche sémantique</summary>

B2.13–35

Corrigés à lire : B2.2–4, B2.6–7.

</details>

<details><summary><b>ch. B3</b> Attention et Transformers : un mini-GPT from scratch (code) : 20 ex., 14 h — attention multi-têtes · masque causal · mini-GPT · KV cache</summary>

B3.12–31

Corrigés à lire : B3.2–4, B3.6–7.

</details>

<details><summary><b>ch. B4</b> LLM en pratique : Hugging Face, prompting, RAG et LoRA (code) : 21 ex., 14 h — prompting · BM25 et RAG · LoRA · évaluation de LLM</summary>

B4.4, B4.12–31

Corrigés à lire : B4.2, B4.5–6.

</details>

<details><summary><b>ch. B5</b> Modèles de diffusion : un DDPM minimal (code) : 20 ex., 12 h — processus direct · pas DDPM et DDIM · U-Net · guidance · mémorisation</summary>

B5.12–31

Corrigés à lire : B5.1–3, B5.5–7.

</details>

<details><summary><b>ch. B6</b> Explicabilité, équité et éthique (code) : 18 ex., 10 h — Shapley et SHAP · Grad-CAM · audit d'équité · RGPD et AI Act</summary>

B6.12–29

Corrigés à lire : B6.1–5.

</details>

<details><summary><b>ch. B7</b> Du notebook à la production (code) : 17 ex., 11 h — paquet Python · tests et intégration continue · API FastAPI · Docker · dérive</summary>

B7.9–25

Corrigés à lire : B7.1–4.

</details>

<details><summary><b>ch. B8</b> RL moderne : DQN, gradient de politique, PPO et RLHF (code) : 17 ex., 13 h — DQN · gradient de politique · PPO · RLHF et DPO · piratage de la récompense</summary>

B8.12–28

Corrigés à lire : B8.1–2, B8.4–7.

</details>

<details><summary><b>ch. B9</b> Mesurer sans se mentir : statistiques de l'évaluation (code) : 16 ex., 7,2 h — bootstrap_ci et paired_bootstrap_diff · Quatre métriques · mcnemar_test et permutation_test · prouve que ton modèle bat la…</summary>

B9.11–26

Corrigés à lire : B9.2–5.

</details>

<details><summary><b>ch. B10</b> SQL et la donnée avant le modèle (code) : 14 ex., 4,6 h — query_df et table_profile · Jointures sur la boutique · point_in_time_features · la table d'entraînement d'un modèle de…</summary>

B10.8–21

</details>

<details><summary><b>ch. B11</b> Évaluer et servir un LLM (code) : 15 ex., 5,2 h — exact_match, token_f1 et judge_agreement · Quatre métriques contre des notes humaines · Le harnais d'évaluation qui flatte le… · la fiche d'évaluation d'un petit RAG</summary>

B11.8–22

</details>

### Partie PF · Projet final

<details><summary><b>PF</b> Projet final : un projet de bout en bout sur ton propre dataset (code) : 13 ex., 41 h — ton dataset · baselines · test scellé · ablations · soutenance</summary>

PF.1–13

</details>
