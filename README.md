# Workbook Deep Learning : de la théorie à la pratique

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/cemah2/workbookIA/blob/main/00_setup/demo.ipynb)

Un cours complet de machine learning et de deep learning en français, à faire **seul, sans professeur et sans GPU**, pour une **reconversion** vers les métiers de l'IA et de la data : 39 chapitres, six mini-projets et un projet final, du calcul à la main jusqu'au modèle livré. Chaque chapitre apporte de la compréhension (intuition, maths, code), une librairie construite de tes propres mains (`mylearn`), des réflexes professionnels (tests, git, reproductibilité) et des questions d'entretien. On part du niveau lycée en maths et du niveau débutant en Python : les chapitres 0A et 0B posent tout ce qui sert ensuite.

Le workbook accompagne le livre **« Deep Learning: From Basics to Practice »** d'Andrew Glassner (2018), le met à jour (2026) et le prolonge par huit chapitres bonus (transfer learning, Transformers, LLM, diffusion, explicabilité, production, RL moderne) ; les fiches sont un cours à part entière, lisibles sans le livre.

## 🚀 Commencer en 3 étapes (45 minutes)

1. **Clique sur le badge** ci-dessus : la démo s'ouvre dans Google Colab (rien à installer). Autorise l'accès à Google Drive quand il est demandé : le dépôt y est copié, ton travail y sera sauvegardé.
2. **Exécution → Tout exécuter** : en moins d'une minute, tu vois les données, un premier curseur à bouger, et `wb.check` qui te dit ✅ ou ❌ sans jamais donner la réponse.
3. **La dernière cellule** prépare ta copie du chapitre 0A et t'indique où l'ouvrir. Avant de t'y mettre, fais [`hello_ml.ipynb`](00_setup/hello_ml.ipynb) (20 minutes) : ta première prédiction, pour savoir où tout cela mène.

Le pas à pas, clic par clic, avec « ce que tu dois voir » à chaque étape : [`00_setup/JOUR_1.md`](00_setup/JOUR_1.md). Sur ton ordinateur plutôt que sur Colab : [`00_setup/INSTALL_LOCAL.md`](00_setup/INSTALL_LOCAL.md) (une heure, puis `python 00_setup/check_env.py`, qui t'annonce la commande suivante).

## 🔁 La boucle d'un chapitre

![La boucle d'un chapitre : lire la fiche, papier, notebook, tests, flashcards, journal](docs/figures/boucle_chapitre.svg)

`python tools/start_chapter.py 18` copie le notebook et les squelettes `mylearn` du chapitre dans `mon_travail/` (jamais rien d'écrasé) et imprime le plan du chapitre en cinq lignes. Puis la boucle : la **fiche** (`01_fiche.md`, bloc par bloc, c'est le cours), le **papier** (quiz 🧠, rappels 🔁, calculs ✏️ dans `06_mes_reponses.md`, vérifiés dans le notebook), le **notebook** (ta copie : prédire 🔮 avant d'exécuter, coder, `wb.check`), les **tests** (`pytest tests/test_ch18_*.py` compare ta librairie à NumPy, scikit-learn ou PyTorch), les **flashcards** (`export_flashcards.py --chapter 18`, puis `--due` pour les rappels), le **journal** (trois lignes). Bloqué ? Les indices en trois niveaux (`04_indices.md`), puis les solutions ; `wb.check` t'envoie vers l'indice au deuxième ❌.

À la fin d'une partie, `start_chapter.py CP1` copie la révision cumulative, l'examen blanc et le kit du mini-projet ; `start_chapter.py PF` copie le kit du projet final. Comment étudier (choisir son parcours en cinq questions, une séance type, une semaine type, quand sauter, quand on décroche, demander de l'aide à Claude en mode tuteur) : [`docs/METHODE.md`](docs/METHODE.md).

## 📚 Le plan

<!-- wb:readme plan -->
| Partie | Chapitres | Checkpoint : examen blanc, synthèse, mini-projet |
|---|---|---|
| **0 · Prérequis** | ✅ [0A · Python, notebooks et outils](chapitres/ch00a_python/01_fiche.md) · [🖼️](chapitres/ch00a_python/07_fiche_schemas.md)<br>✅ [0B · Maths du lycée au ML](chapitres/ch00b_maths/01_fiche.md) · [🖼️](chapitres/ch00b_maths/07_fiche_schemas.md) | — |
| **I · Fondations** | ✅ [1 · Introduction au machine learning et au deep learning](chapitres/ch01_introduction/01_fiche.md) · [🖼️](chapitres/ch01_introduction/07_fiche_schemas.md)<br>✅ [2 · Hasard et statistiques de base](chapitres/ch02_stats/01_fiche.md) · [🖼️](chapitres/ch02_stats/07_fiche_schemas.md)<br>✅ [3 · Probabilités et mesure de la qualité](chapitres/ch03_probabilites/01_fiche.md) · [🖼️](chapitres/ch03_probabilites/07_fiche_schemas.md)<br>✅ [4 · Règle de Bayes](chapitres/ch04_bayes/01_fiche.md) · [🖼️](chapitres/ch04_bayes/07_fiche_schemas.md)<br>✅ [5 · Courbes et surfaces](chapitres/ch05_courbes/01_fiche.md) · [🖼️](chapitres/ch05_courbes/07_fiche_schemas.md)<br>✅ [6 · Théorie de l'information](chapitres/ch06_information/01_fiche.md) · [🖼️](chapitres/ch06_information/07_fiche_schemas.md) | ✅ [CP1](checkpoints/partie_1/README.md) · mini-projet [MP1 Détecteur de langue anglais / français from scratch](projets/partie_1_detecteur_langue/) · [🖼️](projets/partie_1_detecteur_langue/SCHEMAS.md) |
| **II · Concepts** | ✅ [7 · Classification](chapitres/ch07_classification/01_fiche.md) · [🖼️](chapitres/ch07_classification/07_fiche_schemas.md)<br>✅ [8 · Entraînement et test](chapitres/ch08_train_test/01_fiche.md) · [🖼️](chapitres/ch08_train_test/07_fiche_schemas.md)<br>✅ [9 · Overfitting et underfitting](chapitres/ch09_overfitting/01_fiche.md) · [🖼️](chapitres/ch09_overfitting/07_fiche_schemas.md)<br>✅ [10 · Neurones](chapitres/ch10_neurones/01_fiche.md) · [🖼️](chapitres/ch10_neurones/07_fiche_schemas.md)<br>✅ [11 · Apprentissage et raisonnement](chapitres/ch11_raisonnement/01_fiche.md) · [🖼️](chapitres/ch11_raisonnement/07_fiche_schemas.md) | ✅ [CP2](checkpoints/partie_2/README.md) · mini-projet [MP2 Prix des logements californiens : un protocole d'évaluation honnête](projets/partie_2_california_validation/) · [🖼️](projets/partie_2_california_validation/SCHEMAS.md) |
| **III · ML classique** | ✅ [12 · Préparation des données](chapitres/ch12_preparation/01_fiche.md) · [🖼️](chapitres/ch12_preparation/07_fiche_schemas.md)<br>✅ [13 · Classifieurs](chapitres/ch13_classifieurs/01_fiche.md) · [🖼️](chapitres/ch13_classifieurs/07_fiche_schemas.md)<br>✅ [14 · Ensembles](chapitres/ch14_ensembles/01_fiche.md) · [🖼️](chapitres/ch14_ensembles/07_fiche_schemas.md)<br>✅ [15 · scikit-learn](chapitres/ch15_sklearn/01_fiche.md) · [🖼️](chapitres/ch15_sklearn/07_fiche_schemas.md) | ✅ [CP3](checkpoints/partie_3/README.md) · mini-projet [MP3 Prédire un revenu à partir du recensement : pipeline tabulaire complet et audit d'équité](projets/partie_3_revenus/) · [🖼️](projets/partie_3_revenus/SCHEMAS.md) |
| **IV · Réseaux** | ✅ [16 · Réseaux feed-forward](chapitres/ch16_feedforward/01_fiche.md) · [🖼️](chapitres/ch16_feedforward/07_fiche_schemas.md)<br>✅ [17 · Fonctions d'activation](chapitres/ch17_activations/01_fiche.md) · [🖼️](chapitres/ch17_activations/07_fiche_schemas.md)<br>✅ [18 · Rétropropagation](chapitres/ch18_backprop/01_fiche.md) · [🖼️](chapitres/ch18_backprop/07_fiche_schemas.md)<br>✅ [19 · Optimiseurs](chapitres/ch19_optimiseurs/01_fiche.md) · [🖼️](chapitres/ch19_optimiseurs/07_fiche_schemas.md)<br>✅ [20 · Deep learning et premiers pas en PyTorch](chapitres/ch20_deep_learning/01_fiche.md) · [🖼️](chapitres/ch20_deep_learning/07_fiche_schemas.md) | ✅ [CP4](checkpoints/partie_4/README.md) · mini-projet [MP4 Un mini-framework de deep learning en NumPy, validé contre PyTorch](projets/partie_4_mini_framework/) · [🖼️](projets/partie_4_mini_framework/SCHEMAS.md) |
| **V · Architectures** | ✅ [21 · Réseaux convolutifs (CNN)](chapitres/ch21_cnn/01_fiche.md) · [🖼️](chapitres/ch21_cnn/07_fiche_schemas.md)<br>✅ [22 · Réseaux récurrents (RNN, LSTM, GRU)](chapitres/ch22_rnn/01_fiche.md) · [🖼️](chapitres/ch22_rnn/07_fiche_schemas.md)<br>✅ [23 · PyTorch en pratique 1 : du dataset au modèle sauvegardé](chapitres/ch23_pytorch_1/01_fiche.md) · [🖼️](chapitres/ch23_pytorch_1/07_fiche_schemas.md)<br>✅ [24 · PyTorch en pratique 2 : améliorer, chercher, CNN et RNN](chapitres/ch24_pytorch_2/01_fiche.md) · [🖼️](chapitres/ch24_pytorch_2/07_fiche_schemas.md) | ✅ [CP5](checkpoints/partie_5/README.md) · mini-projet [MP5 Classifieur d'images CIFAR-10 de bout en bout](projets/partie_5_classifieur_cifar10/) · [🖼️](projets/partie_5_classifieur_cifar10/SCHEMAS.md) |
| **VI · Génératif et RL** | ✅ [25 · Autoencodeurs et VAE](chapitres/ch25_autoencodeurs/01_fiche.md) · [🖼️](chapitres/ch25_autoencodeurs/07_fiche_schemas.md)<br>✅ [26 · Apprentissage par renforcement](chapitres/ch26_rl/01_fiche.md) · [🖼️](chapitres/ch26_rl/07_fiche_schemas.md)<br>✅ [27 · Réseaux antagonistes génératifs (GAN)](chapitres/ch27_gan/01_fiche.md) · [🖼️](chapitres/ch27_gan/07_fiche_schemas.md)<br>✅ [28 · Applications créatives](chapitres/ch28_creatif/01_fiche.md) · [🖼️](chapitres/ch28_creatif/07_fiche_schemas.md)<br>✅ [29 · Datasets et préparation du projet final](chapitres/ch29_datasets/01_fiche.md) · [🖼️](chapitres/ch29_datasets/07_fiche_schemas.md) | ✅ [CP6](checkpoints/partie_6/README.md) · mini-projet [MP6 Banc d'essai génératif : VAE contre GAN sur Fashion-MNIST](projets/partie_6_generatif/) · [🖼️](projets/partie_6_generatif/SCHEMAS.md) *(dans l'[ordre 2026](docs/PARCOURS.md#ordre-2026) : après B6)* |
| **VII · Bonus** | ✅ [B1 · Transfer learning et modèles pré-entraînés](chapitres/b1_transfer/01_fiche.md) · [🖼️](chapitres/b1_transfer/07_fiche_schemas.md)<br>✅ [B2 · Tokenisation et embeddings](chapitres/b2_tokenisation/01_fiche.md) · [🖼️](chapitres/b2_tokenisation/07_fiche_schemas.md)<br>✅ [B3 · Attention et Transformers : un mini-GPT from scratch](chapitres/b3_transformers/01_fiche.md) · [🖼️](chapitres/b3_transformers/07_fiche_schemas.md)<br>✅ [B4 · LLM en pratique : Hugging Face, prompting, RAG et LoRA](chapitres/b4_llm/01_fiche.md) · [🖼️](chapitres/b4_llm/07_fiche_schemas.md)<br>✅ [B5 · Modèles de diffusion : un DDPM minimal](chapitres/b5_diffusion/01_fiche.md) · [🖼️](chapitres/b5_diffusion/07_fiche_schemas.md)<br>✅ [B6 · Explicabilité, équité et éthique](chapitres/b6_explicabilite/01_fiche.md) · [🖼️](chapitres/b6_explicabilite/07_fiche_schemas.md)<br>✅ [B7 · Du notebook à la production](chapitres/b7_production/01_fiche.md) · [🖼️](chapitres/b7_production/07_fiche_schemas.md)<br>✅ [B8 · RL moderne : DQN, gradient de politique, PPO et RLHF](chapitres/b8_rl_moderne/01_fiche.md) · [🖼️](chapitres/b8_rl_moderne/07_fiche_schemas.md)<br>✅ [B9 · Mesurer sans se mentir : statistiques de l'évaluation](chapitres/b9_mesurer/01_fiche.md) · [🖼️](chapitres/b9_mesurer/07_fiche_schemas.md)<br>✅ [B10 · SQL et la donnée avant le modèle](chapitres/b10_sql/01_fiche.md) · [🖼️](chapitres/b10_sql/07_fiche_schemas.md)<br>✅ [B11 · Évaluer et servir un LLM](chapitres/b11_llm_eval/01_fiche.md) · [🖼️](chapitres/b11_llm_eval/07_fiche_schemas.md) | — |
| **Fin** | ✅ [Projet final : un projet de bout en bout sur ton propre dataset](projets/projet_final/) · [🖼️](projets/projet_final/SCHEMAS.md) | — |

✅ publié · 🛠️ en cours de génération · 📅 planifié. Les liens des chapitres mènent à leur fiche (`01_fiche.md`) ; le dossier contient aussi les exercices, le notebook, les indices, les solutions, ta feuille de réponses et les flashcards ; 🖼️ mène à la fiche de schémas du chapitre ou du projet, le même contenu en images. Le tableau suit l'ordre historique (celui du livre) ; l'ordre conseillé, le même jusqu'à CP5, entrelace ensuite la partie VI et les bonus : voir « Quatre parcours » ci-dessous.
<!-- wb:end plan -->

Le plan détaillé (exercices, signatures `mylearn`, sections du livre couvertes, calendrier indicatif) est dans [`docs/SYLLABUS.md`](docs/SYLLABUS.md).

## 🧭 Quatre parcours

<!-- wb:readme parcours -->
| Parcours | Pour qui | Exercices | Temps total | À 10 h par semaine |
|---|---|---|---|---|
| [Parcours complet](docs/PARCOURS.md#complet) | tout le workbook, dans l'ordre | 2153 | ≈ 815 h | ≈ 82 semaines |
| [Parcours rapide](docs/PARCOURS.md#rapide) | l'essentiel pour être employable | 1396 | ≈ 486 h | ≈ 49 semaines |
| [Parcours orienté maths](docs/PARCOURS.md#maths) | comprendre en profondeur (calculs, démonstrations) | 852 | ≈ 456 h | ≈ 46 semaines |
| [Parcours orienté code](docs/PARCOURS.md#code) | devenir solide en implémentation (from scratch, bibliothèques, débogage) | 954 | ≈ 627 h | ≈ 63 semaines |

**Ordre conseillé : l'ordre 2026.** Jusqu'à CP5, celui du plan ci-dessus ; ensuite 29 → B10 → B9 → B1 → B7 → B2 → B3 → B4 → B11 → 25 → 27 → B5 → 26 → B8 → 28 → B6 → CP6 → PF : les données et le transfer learning d'abord, puis la piste texte (jusqu'aux LLM), la piste générative, l'apprentissage par renforcement et l'éthique ([pourquoi, et les heures cumulées](docs/PARCOURS.md#ordre-2026)). L'ordre historique, celui du livre, reste possible : les ID et les prérequis sont les mêmes.

Les temps comptent la lecture (livre et fiche), les exercices, les corrigés des prérequis hors parcours, les flashcards, les synthèses, les mini-projets et le projet final, communs aux quatre parcours (détail : [`docs/PARCOURS.md`](docs/PARCOURS.md), généré par `python tools/syllabus.py build`).
<!-- wb:end parcours -->

Chaque exercice indique ses parcours (R, M, C) ; les checkpoints, les mini-projets et le projet final font partie des quatre. Les ID des exercices sont stables : on change de parcours en cours de route sans rien perdre (« Choisir son parcours en cinq questions », [`docs/METHODE.md` §1](docs/METHODE.md)).

## 🏆 Portfolio : mini-projets et projet final

Chaque partie se termine par un mini-projet prêt pour un portfolio : cahier des charges, kit de départ (`depart/`), solution de référence (`solution/`), grille d'évaluation, README type, et des tests qui vérifient ton code. Ton dépôt `mon_travail/` est ton portfolio : `start_chapter.py --init` y crée un `README.md` « Mon parcours » que `python tools/progress.py` remplit (progression, badges, mini-projets faits, fonctions `mylearn` qui passent leurs tests).

![Ton portfolio se construit : un livrable montrable par partie, de 0A au projet final](docs/figures/portfolio.svg)

| Mini-projet | Ce qu'il montre |
|---|---|
| [MP1 · Détecteur de langue anglais / français](projets/partie_1_detecteur_langue/) | un classifieur Naïve Bayes *from scratch*, des probabilités jusqu'à l'évaluation |
| [MP2 · Prix des logements californiens](projets/partie_2_california_validation/) | un protocole d'évaluation honnête : validation croisée, test gelé, choix justifié |
| [MP3 · Prédire un revenu à partir du recensement](projets/partie_3_revenus/) | un pipeline scikit-learn sans fuite, puis un audit d'équité, avec model card et data card |
| [MP4 · Un mini-framework de deep learning en NumPy](projets/partie_4_mini_framework/) | couches, rétropropagation et optimiseurs, prouvés justes contre PyTorch |
| [MP5 · Classifieur d'images CIFAR-10 de bout en bout](projets/partie_5_classifieur_cifar10/) | des baselines au modèle livré avec sa ligne de commande et sa fiche modèle |
| [MP6 · Banc d'essai génératif : VAE contre GAN](projets/partie_6_generatif/) | deux modèles génératifs comparés sous un même protocole, sur Fashion-MNIST |

**Projet final** ([`projets/projet_final/`](projets/projet_final/)) : un projet de bout en bout sur un dataset que tu choisis, en 13 étapes (4 à 6 semaines). Tu cadres le problème avec une métrique et un critère de succès fixés à l'avance, tu documentes ton dataset (data card du ch. 29), tu compares une baseline classique et un modèle de deep learning sous un protocole figé, tu évalues une seule fois sur un test scellé, puis tu livres un dépôt professionnel (paquet testé, intégration continue, model card) et tu le présentes comme en entretien technique. Le dossier contient :

| Fichier | Contenu |
|---|---|
| [`README.md`](projets/projet_final/README.md) | le cahier des charges : choix du dataset, règle du test scellé, budget, jalons, les 13 étapes et leurs livrables |
| [`GRILLE.md`](projets/projet_final/GRILLE.md) | la grille sur 20 : critères observables, comment les vérifier, pénalités |
| [`04_indices.md`](projets/projet_final/04_indices.md) | trois indices par étape, sur d'autres datasets que le tien |
| [`SOUTENANCE.md`](projets/projet_final/SOUTENANCE.md) | le plan des dix minutes de présentation, la démonstration et une banque de questions d'entretien |
| [`exemple/`](projets/projet_final/exemple/) | un exemple de cadrage et de protocole sur Bike Sharing (UCI), sans aucun résultat de modèle |
| [`depart/`](projets/projet_final/depart/) | le kit de départ, un dépôt modèle : paquet `projet` (configuration et ligne de commande fournies, ouverture unique du test scellé), tests, notebooks, intégration continue, gabarits des documents |

Il n'y a pas de solution de référence : le projet est le tien, et la grille sert à l'auto-évaluation puis à la correction par Claude (P9).

Le lien entre ces compétences et les métiers visés (data analyst, data scientist, ML engineer, AI engineer) est dans [`annexes/metiers.md`](annexes/metiers.md).

## 🧪 Ta librairie mylearn

Chapitre après chapitre, tu écris ta propre librairie de machine learning dans `mon_travail/mylearn/` : statistiques, métriques, k-means, régressions, arbres et forêts, couches, activations, rétropropagation, optimiseurs, convolution, RNN, VAE, Q-learning, tokenizer BPE, attention, diffusion, explicabilité… `start_chapter.py` y copie les squelettes (signatures, docstrings, `raise NotImplementedError`) et `pytest` compare ton code à des bibliothèques de confiance (NumPy, SciPy, scikit-learn, PyTorch). Les signatures sont figées dans [`docs/SYLLABUS.md`](docs/SYLLABUS.md), qui montre aussi le graphe des modules (un module réutilise ceux des chapitres précédents).

Préfère la commande du chapitre (`python -m pytest tests/test_ch18_backward.py -q`, donnée par le notebook et par `start_chapter.py`) ou `python -m pytest tests/ -q -m mylearn` pour toute ta librairie ; `python -m pytest tests/ -q` lance aussi les tests de l'outillage (`tests/infra/`).

**Tu as sauté un chapitre ?** Pas de problème : quand un module d'un chapitre **précédent** te manque (par exemple `tree.py` du ch. 13, que `ensemble.py` du ch. 14 réutilise), les notebooks et les tests prennent la version de référence (`solutions/mylearn_ref/`) à sa place, avec un message. Les modules du chapitre que tu étudies ne sont jamais remplacés : une vérification ✅ vient toujours de ton code. Pour écrire toi-même un module sauté : `python tools/start_chapter.py 13`.

## ⭐ Règles d'or

1. **Essaie vraiment avant de regarder une solution.** L'effort de récupération est ce qui fait apprendre.
2. **Règle des 15 minutes** : bloqué 15 min → indice 1 ; encore 5 min → indice 2, puis l'indice 3 (le mode d'emploi de `04_indices.md`).
3. **Prédis avant d'exécuter** (🔮) : écris ton hypothèse, puis compare.
4. **Travaille uniquement dans `mon_travail/`** : les autres dossiers sont mis à jour par `git pull`.
5. **Une séance = une entrée de journal et au moins un ✅.** Même courte.
6. **Révise tes flashcards chaque jour**, même 10 minutes ; le paquet Rappels (`--due`) à la fin de chaque chapitre.
7. **Quand tu décroches : reprends par Anki et un exercice ★**, pas par le chapitre entier.
8. **Commite ton travail** régulièrement (`mon_travail/`) : ton dépôt GitHub est ton portfolio.

---

## Pour un recruteur, pour un mainteneur

**Pour un recruteur** : ce dépôt montre un parcours complet, du calcul à la main jusqu'au modèle livré. Le plus parlant : les [six mini-projets de portfolio](#-portfolio--mini-projets-et-projet-final), la librairie [`mylearn`](#-ta-librairie-mylearn) écrite en NumPy et testée contre scikit-learn et PyTorch, le [projet final](projets/projet_final/), et le `README.md` « Mon parcours » du dépôt de l'apprenant.

> Le livre n'est pas inclus dans ce dépôt (droits d'auteur). Les exercices et les fiches sont originaux ; ils renvoient aux sections du livre sous la forme « (livre §18.5) ». Voir [Crédits et licences](#crédits-et-licences). L'historique de la génération est dans [`suivi/PROGRESS.md`](suivi/PROGRESS.md), la méthode de génération dans [`docs/GENERATION.md`](docs/GENERATION.md).

### En chiffres

<!-- wb:readme chiffres -->
| | |
|---|---|
| **Exercices** | **2 153** : 2 055 dans les 42 chapitres (0A, 0B, 1 à 29, B1 à B11), 85 dans les 6 examens blancs, 13 étapes du projet final |
| **Par type** | 🧠 465 · 🔁 123 · ✏️ 266 · ∂ 72 · 🔨 205 · 📦 209 · 🔬 124 · 🔮 97 · 🐛 53 · 📈 53 · 🧮 40 · 🗣️ 48 · ⚖️ 42 · 📄 36 · 🎨 27 · 🏆 43 · 💼 200 · 🛠️ 50 |
| **Vérifications automatiques** | 6 205 réponses vérifiées par `wb.check` (empreinte, jamais la réponse en clair) |
| **Tests** | **6 749 tests** pytest : 5 244 pour `mylearn` (ton code, comparé à NumPy, scikit-learn ou PyTorch) et 1 505 pour l'outillage du workbook |
| **Notebooks** | 126 : 84 dans les chapitres (exercices et solutions exécutées), 24 pour les examens blancs, 15 pour les mini-projets et le projet final, 3 pour la mise en place |
| **Flashcards** | 786 cartes en 42 sous-paquets Anki |
| **mylearn** | 41 modules, 287 fonctions et classes publiques aux signatures figées |
| **Index et glossaire** | 1 634 notions et 1 664 renvois, 1 299 termes au glossaire |

*Compté le 2026-12-01 par `python tools/repo_stats.py --write` : exercices du contrat (`docs/syllabus/data/*.json`), réponses de `src/wb/answers.json`, cartes acceptées par `export_flashcards.py --check`, tests de `pytest --collect-only --impl=ref`, fichiers `.ipynb` hors `mon_travail/`, stubs de `MANIFEST.json`, en-tête de l'index.*
<!-- wb:end chiffres -->

### 🗂️ Structure du dépôt

```
workbookIA/
├── 00_setup/            le premier jour (JOUR_1.md), la démo, hello_ml.ipynb, check_env.py, guides Colab et local
├── chapitres/           un dossier par chapitre (ch00a_python … ch29_datasets, b1_transfer … b8_rl_moderne) :
│                        01_fiche, 02_exercices, 03_notebook, 04_indices, 05_solutions (.md et .ipynb exécuté),
│                        06_mes_reponses, flashcards.csv, figures/
├── checkpoints/         partie_1 … partie_6 : examen blanc (sujet, notebook, corrigé, copie) et synthèse
├── projets/             les six mini-projets (depart/, solution/) et le projet final (cahier des charges, grille, indices, soutenance, exemple/, depart/)
├── annexes/             glossaire, index des notions, formulaire, posters, cheatsheets, erreurs fréquentes, Keras → PyTorch, Anki, ressources, métiers
├── src/wb/              utilitaires du workbook : setup, wb.check, datasets, données synthétiques, graphiques…
├── templates/mylearn_stubs/   squelettes de mylearn (figés, MANIFEST.json)
├── solutions/mylearn_ref/     implémentation de référence de mylearn
├── tests/               tests de mylearn (test_chXX_<module>.py) et de l'outillage (tests/infra/)
├── data/                datasets légers versionnés et leurs fiches (data/cards/)
├── docs/                METHODE.md (comment étudier), BIBLE.md (la spécification), GENERATION.md, SYLLABUS.md et PARCOURS.md (générés)
├── suivi/               PROGRESS.md (génération), modèles de ton tableau de bord, journal, auto-évaluation, remédiation
├── tools/               scripts (voir Outils) ; tools/chapters/ : un script de construction par chapitre
├── exports/             decks Anki générés (non versionné)
└── mon_travail/         TON espace : copies des notebooks, ta librairie mylearn, ton suivi (les mises à jour n'y touchent jamais)
```

### 🧰 Outils

| Commande | Rôle |
|---|---|
| `python 00_setup/check_env.py` | vérifie ton installation |
| `python tools/start_chapter.py 18` | démarre un chapitre (copie ta version du notebook, imprime le plan en cinq lignes), un checkpoint (`CP1`) ou le projet final (`PF`) ; `--init` crée `mon_travail/mylearn` et tes fichiers de suivi |
| `python tools/progress.py` | coche ton tableau de bord d'après tes ✅, dessine ta progression et tes badges dans `mon_travail/README.md` |
| `python -m pytest tests/test_ch18_<module>.py -q` | teste ton module du chapitre (`tests/ -m mylearn` : toute ta librairie ; `--impl=ref` : la référence) |
| `python tools/export_flashcards.py` | fusionne les flashcards en un deck Anki à sous-paquets (`--chapter 3` : un chapitre ; `--due` : les rappels à faire ; `--checkpoint 1` : la synthèse d'une partie ; `--tag entretien` : l'oral ; `--apkg` : un paquet `.apkg`, avec genanki) |
| `python tools/syllabus.py check` | vérifie le contrat (exercices, prérequis, parcours, stubs) ; `build` régénère le SYLLABUS, les parcours, le tableau de bord, l'index des notions et les tableaux de ce README |
| `python tools/repo_stats.py --write` | recompte les chiffres de ce README |
| `python tools/run_all_notebooks.py` | outil de génération : exécute les notebooks du dépôt (jamais tes copies de `mon_travail/`) et mesure leur durée |
| `python tools/build_answers.py` | outil de génération : construit `src/wb/answers.json` à partir des notebooks de solutions exécutés |
| `python tools/build_posters.py` | outil de génération : redessine les posters A4 des parties (`annexes/posters/`) à partir des synthèses et des contrats `mylearn` |

### 📎 Annexes

| Annexe | Contenu |
|---|---|
| [Index des notions](annexes/index_notions.md) | chaque notion, de A à Z : le chapitre et la section de la fiche qui l'enseignent, les exercices qui la pratiquent, les chapitres qui la réutilisent ; renvois depuis l'anglais (généré) |
| [Glossaire](annexes/glossaire.md) | les termes français ↔ anglais, avec leur définition courte et leur chapitre (BIBLE §5) |
| [Formulaire](annexes/formulaire.md) | toutes les formules, par chapitre, et les conventions des bibliothèques |
| [Posters des parties](annexes/posters/README.md) | une page A4 par partie (I à VI) à imprimer avant le checkpoint, après la révision : les formules clés, cinq schémas des fiches, tes fonctions `mylearn` |
| [Cheatsheets](annexes/cheatsheets/) | NumPy, pandas, scikit-learn, PyTorch, git |
| [L'algèbre linéaire comme outil](annexes/algebre_lineaire_outil.md) | quatre images (une matrice transforme le plan, valeurs propres, SVD, rang et conditionnement) et ce qu'elles expliquent : PCA, initialisation et explosion des gradients, normalisation spectrale, LoRA, attention |
| [Erreurs fréquentes](annexes/erreurs_frequentes.md) | les messages d'erreur et les bugs classiques, avec leur cause et leur remède |
| [De Keras 2 à PyTorch](annexes/keras_vers_pytorch.md) | lire du vieux code Keras 2 (livres, tutoriels, dépôts de 2017-2019) : chaque appel, son équivalent PyTorch, ce qu'il est devenu dans Keras 3 et la section de fiche qui l'enseigne (ch. 23, 24) |
| [Errata du livre](annexes/errata_livre.md) | si tu lis Glassner en parallèle : les coquilles et les corrections du livre, chapitre par chapitre |
| [Anki](annexes/anki.md) | importer le deck global ou un chapitre, les rappels `--due`, la synthèse d'une partie, le contrat Anki du workbook |
| [Ressources](annexes/ressources.md) | documentation officielle, cours et livres vérifiés |
| [Métiers](annexes/metiers.md) | les compétences du workbook, métier par métier |
| [Fiches des datasets](data/cards/) | provenance, licence, biais et limites de chaque dataset |

### Versions

Python 3.13 et les versions préinstallées sur Colab (PyTorch 2.11, scikit-learn 1.6, NumPy 2.1, pandas 2.2…) : détail et justification dans [`docs/BIBLE.md` §21](docs/BIBLE.md#21-versions-figées). Les extras de `pyproject.toml` (`torch`, `hf`, `rl`…) installent les dépendances d'un groupe de chapitres ; `anki`, celle de l'export `.apkg` des flashcards (genanki, facultatif).

### Crédits et licences

- **Le livre** : Andrew Glassner, *Deep Learning: From Basics to Practice*, 2 volumes, 2018. Le workbook n'en recopie aucun passage : les fiches sont des résumés originaux, les exercices sont originaux, et les idées d'exemples reprises (la pièce truquée, Flippers, le réseau minuscule du ch. 18…) sont réécrites. Les PDF du livre ne sont jamais versionnés. Le code et les figures du livre sont publiés par l'auteur sous licence MIT ; ses dépôts de notebooks ne sont plus en ligne, mais des copies existent : [volume 1](https://github.com/bssrdf/DeepLearningBookCode-Volume1) et [volume 2](https://github.com/bssrdf/DeepLearningBookCode-Volume2) (voir aussi les [ressources de l'auteur](https://github.com/blueberrymusic/DeepLearningBook-Resources)).
- **Les datasets** : chacun a sa fiche dans [`data/cards/`](data/cards/), avec sa provenance et sa licence. Palmer Penguins (CC0), MNIST (CC BY-SA 3.0), Fashion-MNIST (MIT), CIFAR-10 (sans licence formelle, citer le rapport technique), California Housing (recensement américain de 1990, via StatLib), *Adult* et 20 Newsgroups (CC BY 4.0, UCI), les taches solaires (SILSO, **CC BY-NC 4.0** : usage non commercial), *The Adventures of Sherlock Holmes* et *Le Tour du monde en quatre-vingts jours* (domaine public, Project Gutenberg), des photos sous CC BY 2.0 et des tableaux du domaine public ([`data/cards/images.md`](data/cards/images.md)). L'exemple de calibrage du projet final décrit Bike Sharing (UCI, CC BY 4.0), qui n'est pas versionné.
- **CleanRL** : le chapitre B8 fait relire `ppo.py` de [CleanRL](https://github.com/vwxyzjn/cleanrl) (licence MIT), téléchargé à un commit figé et jamais installé.
- **nanoGPT** : le mini-GPT du chapitre B3 suit la structure de [nanoGPT](https://github.com/karpathy/nanoGPT) d'A. Karpathy (licence MIT), crédité dans la fiche.
- **Les modèles pré-entraînés** (ResNet-18, MobileNetV3, SqueezeNet et VGG16 de torchvision ; DINOv2, CLIP, MiniLM, SmolLM2, Qwen2.5… du Hugging Face Hub) sont téléchargés à des révisions figées, jamais versionnés ; leurs licences (BSD 3-Clause pour torchvision, Apache 2.0 ou MIT pour la plupart des modèles du Hub, les conditions d'ImageNet, les restrictions de la fiche de CLIP) sont détaillées dans [`data/cards/pretrained.md`](data/cards/pretrained.md).
- **Les bibliothèques** : NumPy, pandas, Matplotlib, scikit-learn, PyTorch, Hugging Face (transformers, datasets, tokenizers, peft), Gymnasium, XGBoost, LightGBM, SHAP, FastAPI, pytest et genanki (facultatif), chacune sous sa propre licence.
