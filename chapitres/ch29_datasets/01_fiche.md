# 29 · Datasets et préparation du projet final — fiche de cours

> **Ce que tu sauras faire.** Trouver un dataset pour un vrai projet (Hugging Face Hub, Kaggle, OpenML, UCI), vérifier qu'on a le droit de s'en servir et qu'il n'a pas été retiré, l'**auditer** avant d'entraîner quoi que ce soit (valeurs manquantes déguisées, doublons, fuites entre découpages, labels douteux, classes rares), mesurer ce que coûte un **décalage de distribution**, puis le **documenter** (une data card) et le **télécharger de façon reproductible** (révision figée, somme de contrôle SHA-256). Tu termines avec le dataset de ton projet final choisi, documenté et téléchargeable à l'octet près.

| | |
|---|---|
| **Livre** | vol. 2, ch. 29 « Datasets », p. 1648-1657 (§29.1 à §29.5) ; annexe repliée en fin de fiche |
| **Temps total estimé** | ≈ 9,2 h : la fiche ≈ 40 min (ses ✋ et son animation compris), exercices ≈ 7,9 h, 18 flashcards ≈ 0,6 h ; lecture d'origine facultative (annexe en fin de fiche) ; parcours rapide ≈ 7,2 h |
| **Prérequis** | 0A (pandas : `read_csv`, `info`, `describe`, `value_counts`, `isna`) · ch. 2 (échantillon et population) · ch. 8 (découpage, stratification) · ch. 12 (préparation des données, fuite par le prétraitement) · ch. 15 (scikit-learn) · ch. 20 et 23 (`Dataset`, `DataLoader`, un classifieur PyTorch sur Fashion-MNIST) · ch. 24 (augmentation, normalisation dans un `Pipeline`) |
| **Fichiers du chapitre** | `02_exercices.md` (quiz, rappels, papier, réflexion, entretien) · `03_notebook.ipynb` · `04_indices.md` · `05_solutions.md` et `05_solutions.ipynb` · `06_mes_reponses.md` · `flashcards.csv` |
| **mylearn** | aucun module : les outils d'audit tiennent en quelques lignes de pandas, et le livrable est la data card de ton projet |

**Dans l'ordre 2026** : ce chapitre vient juste après le checkpoint de la partie V (CP5) et prépare B10 (SQL et la table d'entraînement datée), puis B9 et B1 (le transfer learning, qui y puise ses datasets et ses licences), B7 et le projet final, dont il pose les deux premiers livrables.

## Feuille de route

**Objectif en une phrase :** passer de « j'ai trouvé un dataset » à « je sais qu'il est utilisable, ce qu'il cache, et je peux le retélécharger à l'identique ». **Temps :** ≈ 9,2 h, soit 4 séances de 2 h 30 ; parcours rapide ≈ 7,2 h.

1. ☐ **Lis** §29.1 à §29.3 (réponds à chaque ✋ avant de déplier) → **notebook** 29.7 et 29.8 → quiz Q1 à Q6, rappel R3 → ✏️ 29.1.
2. ☐ **Lis** §29.4 et §29.5 → quiz Q7 et Q8 → 🧮 29.3 → **notebook** 29.9 à 29.11.
3. ☐ **Lis** §29.6 et §29.7 (regarde l'animation de la fuite par le temps) → rappels R1 et R2 → ✏️ 29.2 → **notebook** partie B : la manipulation « classe rare », puis 29.12 à 29.14.
4. ☐ **Lis** §29.8 → ⚖️ 29.5, 📄 29.6 → **notebook** 29.15 (la data card de **ton** projet) et le défi 29.16, puis la **partie 0** en fin de notebook : reporte tes réponses courtes ; termine par 🗣️ 29.4, ton projet en cinq lignes.
5. ☐ **Entretien** 29.E1 à 29.E4 à voix haute, une minute chacune.
6. ☐ **Flashcards** : 10 minutes par jour jusqu'au bonus B1.

Si tu bloques : 15 minutes, puis `04_indices.md`. Les encadrés repliés se sautent sans dommage.

<details>
<summary>Quel exercice pour quelle section (tableau de correspondance)</summary>

| Section | Quiz 🧠 et rappels 🔁 | Papier ✏️ 🧮 et réflexion | Notebook | Entretien 💼 |
|---|---|---|---|---|
| 29.1 Les datasets publics | Q1, Q2, Q3, R3 | 29.4, 29.5 | 29.15 | E1, E4 |
| 29.2 MNIST et Fashion-MNIST | Q4 | 29.1 | 29.8, 29.10 | |
| 29.3 Les datasets des bibliothèques | Q5, Q6 | 29.1, 29.5 | 29.7, 29.10 | |
| 29.4 Les collections | Q7 | 29.6 | 29.11, 29.15 | E2 |
| 29.5 Des datasets plus récents | Q8 | 29.3, 29.5 | 29.11 | E4 |
| 29.6 Auditer un dataset | R1, R2 | 29.2 | 29.12, 29.13, 29.16 | E1, E3 |
| 29.7 Le décalage de distribution | R3 | | 29.9, 29.14 | |
| 29.8 Documenter et télécharger | | 29.4, 29.6 | 29.15 | E2 |

</details>

## Objectifs d'apprentissage

À la fin de ce chapitre, tu sais :
1. **Charger** des datasets avec scikit-learn, torchvision, Hugging Face `datasets` et OpenML.
2. **Évaluer** un dataset avant de l'utiliser : licence, provenance, retraits, biais.
3. **Auditer** sa qualité : valeurs manquantes (même déguisées), doublons, fuites entre découpages, labels suspects, unités incohérentes, classes rares.
4. **Mesurer** l'effet d'un décalage de distribution sur un modèle.
5. **Rédiger** une data card et un script de téléchargement reproductible (révision figée, SHA-256).
6. **Choisir** et **présenter** le dataset de ton projet final.

> 🎯 **Où tu vas t'en servir**
> - **Mini-projet :** le projet final : PF.1 reprend ton pitch (🗣️ 29.4), PF.2 ta data card et ton téléchargement vérifié (🛠️ 29.15), PF.3 l'audit de la check-list ci-dessous (📈 29.12, 🐛 29.13, 🏆 29.16) ; dès B1, juste après, tu choisis tes datasets avec elle.
> - **Entretien :** « comment choisis-tu et valides-tu un dataset ? » (💼 29.E1), « 99,5 % au test : comment vérifies-tu qu'il n'y a pas de fuite ? » (29.E3), « un dataset public pour un produit : que vérifies-tu ? » (29.E4).
> - **Métier :** le choix et l'audit des données décident souvent plus du résultat que le modèle ; c'est la première chose qu'un lead data regarde dans un projet, avant le score.
> - **Ce que tu sauras montrer :** la data card du dataset de ton projet, un script qui le retélécharge à l'octet près, et un audit qui a trouvé huit défauts plantés dans un tableau.
> - **Si tu n'as que 20 minutes ce soir :** ✏️ 29.2, 🔮 29.8, les dix premières flashcards.

## L'essentiel en 10 lignes

1. Avant d'entraîner de zéro, cherche ce qui existe : un modèle pré-entraîné à ajuster (transfer learning, bonus B1), sinon un dataset public, et seulement ensuite une collecte.
2. Un dataset public n'est pas un dataset libre : lis sa **licence** (usage commercial ? attribution ? recherche seulement ?), son histoire (a-t-il été retiré ?) et ce qu'il contient (données personnelles, œuvres protégées).
3. **Inspecte** toujours les données : des champs vides, des codes comme −999 qui jouent les valeurs manquantes, des doublons, des labels mal orthographiés, des unités mélangées.
4. MNIST est propre et facile ; Fashion-MNIST a exactement le même format et il est plus difficile : c'est le benchmark suivant.
5. Les bibliothèques fournissent des datasets prêts à charger : `sklearn.datasets`, `torchvision.datasets`, Hugging Face `datasets` ; **mesure** leurs tailles sur les données chargées, les descriptions recopiées se trompent souvent.
6. Les grandes collections d'aujourd'hui : Hugging Face Hub, Kaggle, OpenML, le dépôt UCI ; chaque dataset y a une page (sa *dataset card*) qui donne licence, taille et usage prévu.
7. Une **fuite** entre entraînement et test (doublons, quasi-doublons, une colonne qui contient la réponse, des jours de test entourés de jours d'entraînement) donne un score trop beau pour être vrai ; on la cherche avant de célébrer.
8. Un modèle excellent sur son dataset peut s'effondrer sur des données d'une autre source : c'est le **décalage de distribution** ; on le mesure sur un jeu de test qui vient d'ailleurs.
9. Une **data card** (ou *datasheet*) dit d'où viennent les données, ce qu'elles contiennent, à quoi elles servent et à quoi pas, leurs biais et leur licence.
10. Un téléchargement **reproductible** fixe une révision (un commit, une version) et vérifie une **somme de contrôle** (SHA-256) : le même script donne les mêmes octets, dans un an comme aujourd'hui.

![Huit cases à cocher en trois familles. Le droit et l'histoire : 1 licence, 2 source et histoire. Ce qu'il contient : 3 taille vraie, 4 manquants déguisés, 5 doublons. Ce qu'il permet de mesurer : 6 fuite, 7 classes rares, 8 décalage. Chaque case donne la question, la commande qui y répond et l'exercice qui l'entraîne](figures/checklist_dataset.png)

*À regarder : les huit questions à poser à un dataset avant d'entraîner, chacune avec la commande qui y répond ; c'est le plan du chapitre, et la liste que tu rempliras pour ton projet final.*

<details><summary>La check-list en texte, à copier et à cocher</summary>

Copie ce tableau dans la data card de ton dataset (ou dans la première cellule de ton notebook d'exploration) : une case cochée a sa commande et son constat, une case sans objet dit pourquoi.

| ✓ | Case | La question | Comment le voir | Ce que j'ai trouvé, ce que j'en ai fait |
|---|---|---|---|---|
| [ ] | 1. Licence | Usage commercial ? Attribution ? « Recherche seulement » ? | dataset card ; `license:` | |
| [ ] | 2. Source et histoire | Qui l'a collecté, quand ? Retiré ? Révision figée ? | `revision=` ; SHA-256 | |
| [ ] | 3. Taille vraie | Combien d'exemples, de classes ? Mesure, ne recopie pas. | `X.shape` ; `value_counts()` | |
| [ ] | 4. Manquants déguisés | −999, « ? », une date en 1900 jouent les valeurs manquantes. | `describe()` : min, max | |
| [ ] | 5. Doublons | Exacts ou presque : la même photo recadrée des deux côtés. | `duplicated()` ; hachage ; groupes | |
| [ ] | 6. Fuite | Une colonne qui recopie la cible ? Une information du futur ? | `crosstab` ; découper par le temps | |
| [ ] | 7. Classes rares | Une classe à 2 % ? L'accuracy ne la verra pas. | `value_counts(normalize=True)` | |
| [ ] | 8. Décalage | Le test vient-il d'ailleurs, comme l'usage réel ? | un test d'une autre source | |

</details>

> 📐 **Conventions de la fiche** — Un *dataset* est un ensemble d'exemples ; on le découpe en entraînement, validation et test (ch. 8). $N$ est le nombre d'exemples, $n_c$ celui de la classe $c$. Les tailles en octets suivent le SI : 1 Mo = $10^6$ octets, 1 Go = $10^9$ octets ; un `uint8` occupe 1 octet, un `float32` 4 octets.

---

## 29.1 · Les datasets publics ⏩

Entraîner un grand réseau coûte du temps et du calcul. On part donc de l'existant : un système déjà entraîné, éventuellement ajusté sur nos données (le transfer learning du bonus B1) ; quand ce n'est pas possible, un entraînement complet sur un dataset choisi ; et la collecte en dernier recours. Trois réflexes viennent avec : **lire les règles** attachées à un dataset (beaucoup de bases de visages sont réservées à la recherche, sur demande ; d'autres contiennent des données protégées), **inspecter** les données à la main avant d'investir du temps (des fautes de frappe, des cases laissées vides, des classes qui n'ont qu'un seul exemple, des fichiers ou des trames vidéo qui manquent), et se souvenir qu'une liste de liens vieillit vite : des datasets naissent, d'autres disparaissent.

Les trois ont pris de l'importance. Côté droit : une licence dit ce qu'on peut faire des données (CC BY : tout, avec attribution ; CC BY-NC : pas d'usage commercial ; « recherche seulement » : ni produit ni service) ; les données personnelles relèvent du RGPD ; les œuvres protégées, du droit d'auteur. Côté histoire : plusieurs datasets célèbres ont été **retirés** (encadré 🕰️ du §29.5). Côté qualité : les audits systématiques de grands datasets ont trouvé des erreurs de labels jusque dans les jeux de test de référence (C. Northcutt et coll., « Pervasive Label Errors in Test Sets Destabilize Machine Learning Benchmarks », NeurIPS 2021, [arXiv:2103.14749](https://arxiv.org/abs/2103.14749) : au moins 3,3 % d'erreurs en moyenne sur dix jeux de test).

> ✋ **Arrête-toi — propre ne suffit pas** — Un dataset de 50 000 photos de grains de beauté, sans un seul champ vide ni doublon, toutes prises dans un même hôpital scandinave. Quel défaut aucun `df.isna()` ni `df.duplicated()` ne verra ?
> Écris ta réponse avant de lire la suite.
>
> <details><summary>Réponse</summary>
>
> Il n'est sans doute pas **représentatif** : surtout des peaux claires, un seul type d'appareil. Le modèle héritera de ces absences, et seule la provenance (la data card) le révèle.
>
> </details>

> ⚠️ **Piège classique — propre n'est pas représentatif** — Des données « assez propres » ne suffisent pas : il faut aussi qu'elles soient **représentatives** de l'usage visé (ch. 2, biais d'échantillonnage). Des photos de visages prises surtout en studio, des textes surtout anglais, des chiffres écrits par des employés américains ne représentent pas tous les utilisateurs. Un modèle hérite des absences de son dataset ; une data card doit le dire.

## 29.2 · MNIST et Fashion-MNIST ⏩

MNIST sert d'exemple dans tout le workbook. Ses chiffres sont centrés, nets, sans fond : un modèle à 99 % sur MNIST ne dit presque rien de ce qu'il ferait sur des données du monde réel. **Fashion-MNIST** (H. Xiao, K. Rasul, R. Vollgraf, 2017, Zalando) garde exactement le même format (70 000 images en niveaux de gris de 28 × 28, 10 classes, 60 000 pour l'entraînement et 10 000 pour le test) avec des vêtements, des chaussures et des sacs. C'est la marche suivante : on change une ligne de code, la tâche devient plus dure, et l'on peut encore regarder les erreurs une à une (🔮 29.8).

> 🕰️ **Mise à jour (2026) — où trouver MNIST** — **En 2018 :** le site de Yann LeCun. · **Aujourd'hui :** le site d'origine est souvent inaccessible ou refuse les téléchargements automatiques ; `torchvision.datasets.MNIST` passe par des miroirs, Hugging Face héberge `ylecun/mnist`, le workbook garde sa copie versionnée (`wb.datasets.load_mnist`) ; Fashion-MNIST vit sur le dépôt GitHub de Zalando (licence MIT). · **Faut-il quand même l'apprendre ?** Oui : MNIST reste le test minimal d'un code, et un projet ne doit pas dépendre d'une seule URL. · *Source :* [code de `torchvision.datasets.MNIST`](https://github.com/pytorch/vision/blob/v0.26.0/torchvision/datasets/mnist.py) ; [zalandoresearch/fashion-mnist](https://github.com/zalandoresearch/fashion-mnist).

## 29.3 · Les datasets des bibliothèques ⏩

Beaucoup de bibliothèques fournissent des datasets prêts à charger, en une ligne : c'est la façon la plus rapide de tester une idée, avec un format connu et une licence en général claire. Avant d'en charger un gros, une estimation de tête évite de saturer la mémoire.

> ✋ **Arrête-toi — la mémoire d'un dataset d'images** — 100 000 images en couleur de 64 × 64 pixels : combien de Go en `uint8`, puis en `float32` ? Tiennent-elles dans les 12 Go de mémoire d'un Colab gratuit ?
> Écris ta réponse avant de lire la suite.
>
> <details><summary>Réponse</summary>
>
> $10^5 \times 64 \times 64 \times 3 \approx 1{,}23 \cdot 10^9$ octets, soit **1,23 Go** en `uint8`, et quatre fois plus, **4,9 Go**, en `float32`. Ça tient, mais une seule copie de travail en plus et l'on frôle la limite : on garde l'`uint8` et l'on convertit mini-batch par mini-batch.
>
> </details>

La règle de ce calcul : mémoire $= N \times H \times W \times C \times$ (octets par valeur), avec $C = 1$ pour du niveau de gris, 3 pour de la couleur (✏️ 29.1).

### 29.3.1 · scikit-learn ⏩

`sklearn.datasets` offre trois familles : de petits datasets livrés avec la bibliothèque (`load_iris`, `load_digits`, `load_diabetes`, `load_breast_cancer`, `load_wine`, `load_linnerud`), des datasets téléchargés à la demande et mis en cache (`fetch_california_housing`, `fetch_20newsgroups`, `fetch_covtype`, `fetch_lfw_people`, `fetch_olivetti_faces`, `fetch_rcv1`), et des générateurs (`make_classification`, `make_moons`…). Chacun rend un objet `Bunch` (`.data`, `.target`, `.feature_names`, `.DESCR`), ou un DataFrame avec `as_frame=True`. Et `fetch_openml(name=..., version=...)` donne accès aux milliers de datasets d'OpenML (📦 29.11). Seuls 20 Newsgroups et RCV1 sont des textes ; Diabetes, Iris, Linnerud, Covertype ou Breast Cancer sont des tableaux de nombres.

> ⚠️ **Piège classique — croire la taille annoncée** — Une liste recopiée vieillit et se trompe : `load_digits` contient **1 797** images de 8 × 8, pas les 5 620 du dataset complet de l'UCI dont il est tiré ; un dataset change aussi de taille d'une version à l'autre. On **mesure** sur les données chargées (`X.shape`, `np.unique(y)`) et l'on cite la version (📦 29.7).

> 🕰️ **Mise à jour (2026) — Boston Housing** — **En 2018 :** listé parmi les datasets de scikit-learn et de Keras. · **Aujourd'hui :** `load_boston`, déprécié en 1.0, a été **retiré** dans scikit-learn 1.2 : sa variable `B` avait été construite à partir de la proportion de population noire du quartier, sous l'hypothèse d'un effet sur les prix ; la documentation renvoie vers California Housing ou Ames Housing, que le workbook utilise. · **Faut-il quand même l'apprendre ?** Oui, comme leçon : un dataset classique peut encoder un choix contestable, et lire la description des variables fait partie de l'audit. · *Source :* [notes de version de scikit-learn 1.0](https://scikit-learn.org/1.6/whats_new/v1.0.html) ; [documentation de `load_boston`, scikit-learn 1.1](https://scikit-learn.org/1.1/modules/generated/sklearn.datasets.load_boston.html).

### 29.3.2 · Keras ⏩

Keras fournit `keras.datasets` : MNIST, Fashion-MNIST, CIFAR-10 et CIFAR-100, IMDB (critiques de films, sentiment), Reuters (dépêches, 46 sujets), Boston Housing et California Housing. Chaque fonction `load_data()` rend deux couples `(x_train, y_train), (x_test, y_test)` de tableaux NumPy. Les tailles se comptent entraînement **et** test : CIFAR-10 a 60 000 images (50 000 + 10 000), IMDB 50 000 critiques (25 000 + 25 000). IMDB et Reuters y sont déjà **découpés en mots et encodés** en entiers : pratique, mais on y perd le texte brut.

> 🕰️ **Mise à jour (2026) — charger des données en PyTorch** — **En 2018 :** `keras.datasets`. · **Aujourd'hui :** Keras 3 le garde ; en PyTorch, `torchvision.datasets` (MNIST, FashionMNIST, CIFAR10, `ImageFolder` pour un dossier à soi) rend des `Dataset` à passer à un `DataLoader`, avec des `transforms` (ch. 20 et 23) ; Hugging Face `datasets` charge le Hub par `load_dataset("nom", revision=...)`, au format Arrow, avec un mode *streaming* pour ce qui ne tient pas sur le disque. · **Faut-il quand même l'apprendre ?** Oui : les trois API se ressemblent (un nom, un découpage, des transformations), et passer de l'une à l'autre est un geste quotidien (📦 29.10). · *Source :* [`torchvision.datasets`](https://docs.pytorch.org/vision/0.26/datasets.html) ; [Hugging Face `datasets`](https://huggingface.co/docs/datasets).

> 🧮 **Rappel outil — Hugging Face `datasets` et `huggingface_hub`** — `from datasets import load_dataset` ; `ds = load_dataset("zalando-datasets/fashion_mnist", revision="<sha du commit>")` rend un `DatasetDict` (`ds["train"]`, `ds["test"]`) ; `ds["train"][0]` est un dictionnaire (`{"image": <PIL.Image>, "label": 9}`) ; `ds["train"].features` décrit les colonnes (`ClassLabel` donne les noms des classes) ; `ds["train"].with_format("numpy")` ou `.to_pandas()` convertit. `revision=` fixe une version précise du dataset (un commit de son dépôt sur le Hub) : sans elle, on charge la dernière, qui peut changer. Pour **chercher** sans télécharger : `from huggingface_hub import HfApi` ; `HfApi().list_datasets(search="mnist", limit=10)` ; `HfApi().dataset_info(nom)` donne le `sha` de la dernière révision, la licence (`card_data["license"]`) et la liste des fichiers. Le téléchargement va dans un cache (`~/.cache/huggingface`) et n'est pas refait.

## 29.4 · Les collections de datasets ⏩

Des sites recensent les datasets. En 2018, on citait des listes sur GitHub (*Awesome Deep Learning*), deeplearning.net, DeepMind, Kaggle, deeplearning4j, StatLib, la *Time Series Data Library* de DataMarket, le dépôt UCI et une page de Wikipédia. Plusieurs de ces liens sont morts ; les grandes sources ont changé d'échelle.

> 🕰️ **Mise à jour (2026) — les collections** — **En 2018 :** neuf collections, de 7 à 1 000 datasets chacune. · **Aujourd'hui :** deeplearning.net et DataMarket sont morts. Les grandes sources : le **Hugging Face Hub** (plusieurs centaines de milliers de datasets, chacun avec sa *dataset card*, sa licence et ses versions), **Kaggle** (autant ; l'outil `kaggle` demande un compte et une clé d'API), **OpenML** (des milliers de tableaux, `fetch_openml`) et le **dépôt UCI** refait, plus de 600 datasets. *Papers with Code* a fermé en 2025. · **Faut-il quand même l'apprendre ?** Oui : savoir **où** chercher, puis juger une page de dataset, est la première étape d'un projet (📦 29.11). · *Source :* repliée ci-dessous.
> <details><summary>Kaggle sans compte, et les sources</summary>
>
> La bibliothèque plus récente `kagglehub` télécharge beaucoup de datasets publics de Kaggle sans compte, mais pas ceux dont il faut accepter les règles. Sources : [huggingface.co/datasets](https://huggingface.co/datasets) ; [kaggle.com/datasets](https://www.kaggle.com/datasets) ; [openml.org](https://www.openml.org) ; [archive.ics.uci.edu](https://archive.ics.uci.edu).
>
> </details>

## 29.5 · Des datasets plus récents ⏩

Les datasets « nouveaux » de 2018 étaient AVA (actions dans des films), Celebrity in Places, COCO (objets en contexte, environ 330 000 images), le Cornell Movie-Dialogs Corpus, Google Speech Commands, Kinetics (actions dans des vidéos), CelebA (202 599 visages de 10 177 célébrités, annotés), LSUN (scènes), Matterport3D (maisons en 3D), le Million Song Dataset, MSRA-CFW (visages de célébrités trouvés sur le web), NSynth (notes de musique), Open Images, Quick, Draw!, Quora Question Pairs, des images de Street View, YouTube-BoundingBoxes. Beaucoup sont devenus des références ; certains sont énormes (Open Images : 9 millions d'images ; 🧮 29.3) ; plusieurs ont changé de taille d'une version à l'autre (Speech Commands est passé de 65 000 à 105 829 enregistrements dans sa version 2) : on cite toujours la version.

> 🕰️ **Mise à jour (2026) — des datasets retirés ou restreints** — **En 2018 :** CelebA et MSRA-CFW listés sans réserve. · **Aujourd'hui :** MS-Celeb-1M (10 millions de photos de 100 000 personnes, sans consentement) a été retiré en 2019 ; *80 Million Tiny Images* en 2020, pour des labels racistes et injurieux ; LAION-5B fin 2023, après la détection de liens vers des contenus pédocriminels, puis republié nettoyé en 2024 (Re-LAION-5B). CelebA reste réservé à la recherche non commerciale. Une copie sur un miroir reste un problème. · **Faut-il quand même l'apprendre ?** Oui : vérifier qu'un dataset n'a pas été retiré, et pourquoi, fait partie du choix (⚖️ 29.5). · *Source :* repliée ci-dessous.
> <details><summary>Les sources</summary>
>
> A. Birhane et V. Prabhu, « Large image datasets: A pyrrhic win for computer vision? », WACV 2021, [arXiv:2006.16923](https://arxiv.org/abs/2006.16923) (Tiny Images) ; annonces de LAION (2023-2024) ; [page de CelebA](https://mmlab.ie.cuhk.edu.hk/projects/CelebA.html). MS-Celeb-1M venait de Microsoft, *80 Million Tiny Images* du MIT.
>
> </details>

## 29.6 · Auditer un dataset ⏩

Un audit répond à une question : **ces données peuvent-elles entraîner et évaluer honnêtement mon modèle ?** On le fait avant toute modélisation, avec pandas (ch. 0A, ch. 12), en suivant la check-list du début de fiche. Le premier piège ne se voit pas avec `isna()`.

> ✋ **Arrête-toi — un manquant déguisé** — Une colonne de températures, autour de 20 °C ; 2 % des lignes valent −999 (« pas de mesure »). Que vaut, à peu près, sa moyenne ?
> Écris ta réponse avant de lire la suite.
>
> <details><summary>Réponse</summary>
>
> $0{,}98 \times 20 + 0{,}02 \times (-999) \approx 19{,}6 - 20 \approx$ **0 °C** : un été glacial. Deux lignes sur cent suffisent à tout fausser ; `describe()` le montre par un minimum absurde.
>
> </details>

| Défaut | Comment le voir | Que faire |
|---|---|---|
| valeurs manquantes | `df.isna().sum()` ; mais aussi des **codes** : −999, 0, `"?"`, `"NA"`, une date en 1900 | les recoder en `NaN` (`df.replace(-999, np.nan)`), puis décider : imputer (ch. 12) ou retirer |
| doublons exacts | `df.duplicated().sum()` | les retirer avant le découpage |
| quasi-doublons entre découpages | mêmes valeurs à un détail près (un identifiant, un bruit infime, une image recadrée) ; pour des images, un hachage des pixels ou des features | découper **par groupe** (un objet, une personne, un patient : tous ses exemples du même côté) |
| colonne constante | `df.nunique() == 1` | la retirer : elle n'apporte rien |
| fuite de la cible | une colonne qui contient la réponse (un code, une date postérieure, un identifiant trié) ; une accuracy de 100 % | la retirer ; se demander ce qu'on connaîtra **au moment de prédire** |
| fuite par le temps | des exemples datés, découpés au hasard | découper par le temps : le test **après** l'entraînement |
| unités incohérentes | `describe()` : des valeurs dix fois trop grandes, une distribution à deux bosses | convertir, en notant la règle |
| labels douteux | `value_counts()` : fautes, majuscules, espaces ; des exemples mal classés | normaliser, corriger, ou écarter |
| classe très rare | `value_counts(normalize=True)` | découpage stratifié (ch. 8), métrique adaptée (recall, F1), et une baseline « classe majoritaire » |

**Les groupes.** Plusieurs exemples liés (quatre photos d'un même objet, dix radios d'un même patient, une phrase et sa traduction) se ressemblent plus entre eux qu'avec le reste. Découpés au hasard, ils tombent des deux côtés, et le test ne mesure plus la généralisation à un **nouvel** objet, mais la reconnaissance d'un objet déjà vu : c'est le 🐛 29.13. `GroupShuffleSplit` et `GroupKFold` gardent chaque groupe d'un seul côté.

> ✋ **Arrête-toi — des jours découpés au hasard** — Tu prédis les ventes d'un magasin, une ligne par jour, et tu découpes les jours au hasard en entraînement et test. Pour un jour de test, le modèle peut-il s'aider des ventes du **lendemain** ?
> Écris ta réponse avant de lire la suite.
>
> <details><summary>Réponse</summary>
>
> **Oui** : le lendemain d'un jour de test est presque toujours dans l'entraînement. Le modèle interpole entre hier et demain, ce qu'il ne pourra jamais faire en production, où demain n'existe pas encore.
>
> </details>

**Le temps.** Des exemples datés posent le même problème que les groupes, en pire : l'information du futur passe dans le passé. L'animation suit un même modèle sur une série de ventes : il prédit un jour de test par la moyenne des deux jours d'entraînement les plus proches dans le temps.

![Deux panneaux, la même série de 60 jours de ventes. En haut, les jours sont découpés au hasard : chaque jour de test est prédit à partir de ses voisins immédiats, dont souvent le lendemain, et l'erreur moyenne vaut 0,8. En bas, le découpage suit le temps : entraînement, puis validation, puis test ; le modèle ne s'appuie que sur le passé, et l'erreur moyenne vaut 3,0](figures/anim_fuite_temps.gif)

*Regarde, en haut, chaque croix (une prédiction) collée à ses voisins des deux côtés : la prédiction s'appuie sur le lendemain, et l'erreur de test paraît quatre fois plus petite qu'elle ne le sera. — [version fixe](figures/anim_fuite_temps.png) · [pas à pas](figures/anim_fuite_temps_pas.png) · à ton rythme dans le notebook (cellule 🎞️)*

La règle : pour des données datées, l'entraînement, puis la validation, puis le test, dans l'ordre du temps (`TimeSeriesSplit` pour une validation croisée). Le score baisse ; c'est le seul qui dit ce que le modèle fera demain.

> ✋ **Arrête-toi — une accuracy de 95 %** — Un dataset médical : 95 % de patients sains, 5 % de malades. Un modèle annonce 95 % d'accuracy au test. Qu'a-t-il appris, au minimum ?
> Écris ta réponse avant de lire la suite.
>
> <details><summary>Réponse</summary>
>
> Peut-être **rien** : répondre « sain » à tout le monde donne déjà 95 %. Il faut regarder le recall et le F1 de la classe rare, et battre la baseline « classe majoritaire ».
>
> </details>

C'est l'objet de la manipulation qui ouvre la partie B du notebook : à mesure que la classe rare se raréfie, l'accuracy monte et le F1 de cette classe s'effondre. Le 📈 29.12 fait ensuite le profil d'un dataset inconnu, le 🐛 29.13 traque une fuite par doublons, et le 🏆 29.16 te donne un dataset où **huit** défauts ont été plantés.

## 29.7 · Le décalage de distribution ⏩

Un modèle apprend la distribution de son dataset. Sur des données d'une autre source, même pour la même tâche, ses performances peuvent chuter : c'est le **décalage de distribution** (*distribution shift*). Il en existe trois formes.

> ✋ **Arrête-toi — quel décalage ?** — Un modèle de dépistage, entraîné dans l'hôpital A, est déployé dans l'hôpital B : mêmes appareils, mêmes protocoles, mais la maladie y est deux fois plus fréquente. Qu'est-ce qui a changé : les images, la fréquence des classes, ou le sens du diagnostic ?
> Écris ta réponse avant de lire la suite.
>
> <details><summary>Réponse</summary>
>
> La **fréquence des classes** : c'est un décalage des labels. Les images d'un malade restent les mêmes ; ce sont les proportions, donc la baseline et la precision, qui bougent.
>
> </details>

On distingue le décalage des entrées (*covariate shift* : des chiffres écrits plus gros, une autre caméra, un autre hôpital), celui des classes (*label shift* : une maladie plus fréquente ici que là) et celui de la relation entre les deux (*concept shift* : le même mot change de sens). Le seul moyen de le voir est un **jeu de test qui vient d'ailleurs** : les 🔮 29.9 et 🔬 29.14 entraînent un modèle sur MNIST et le testent sur les chiffres de scikit-learn, redimensionnés, puis cherchent à réduire l'écart par le prétraitement et par quelques exemples étiquetés.

## 29.8 · Documenter et télécharger ⏩

Une data card répond, en une page, à : **d'où** viennent les données (source, date, révision) ; **quoi** (exemples, variables, labels, tailles, découpages) ; **sous quelles conditions** (licence, données personnelles, retraits) ; **pour quoi** (usage prévu, usages déconseillés) ; **avec quelles limites** (biais, défauts connus, ce qui manque) ; et **comment l'obtenir à l'identique** (le script de téléchargement).

> 🕰️ **Mise à jour (2026) — documenter un dataset** — **En 2018 :** rien de systématique. · **Aujourd'hui :** la *datasheet* (T. Gebru et coll., 2018) pose une série de questions : motivation, composition, collecte, prétraitement, usages, distribution, maintenance ; les *dataset cards* du Hugging Face Hub en sont la forme courante ; le format **Croissant** (MLCommons, 2024) décrit les métadonnées d'un dataset pour les machines ; le règlement européen sur l'IA demande aux fournisseurs de modèles à usage général un résumé des contenus d'entraînement. · **Faut-il quand même l'apprendre ?** Oui : la data card de ton projet final est un livrable (🛠️ 29.15), sur le modèle des fiches de `data/cards/` du workbook. · *Source :* repliée ci-dessous.
> <details><summary>Les dates, la fiche modèle et les sources</summary>
>
> L'obligation de l'AI Act (art. 53) s'applique depuis le 2 août 2025, sur un modèle de résumé publié par le Bureau de l'IA en juillet 2025 ; jusqu'au 2 août 2027 pour les modèles mis sur le marché avant. Pour les modèles, le pendant de la data card est la fiche modèle (M. Mitchell et coll., 2019 ; ch. 8 et 23). Sources : Gebru et coll., « Datasheets for Datasets », [arXiv:1803.09010](https://arxiv.org/abs/1803.09010) (version *Communications of the ACM*, 2021) ; [mlcommons.org/croissant](https://mlcommons.org/working-groups/data/croissant/) ; [règlement (UE) 2024/1689](https://eur-lex.europa.eu/eli/reg/2024/1689/oj).
>
> </details>

Le dernier point, l'obtenir à l'identique, repose sur une empreinte du fichier.

> ✋ **Arrête-toi — un octet de différence** — Tu changes un seul octet d'un fichier de 2 Go. Sur les 64 chiffres hexadécimaux de son empreinte SHA-256, combien changent, à peu près ?
> Écris ta réponse avant de lire la suite.
>
> <details><summary>Réponse</summary>
>
> Une soixantaine : la nouvelle empreinte n'a plus rien à voir, chaque chiffre a 15 chances sur 16 de changer ($64 \times 15/16 = 60$). C'est ce qui rend la vérification sûre : aucune empreinte « presque bonne ».
>
> </details>

> 🧮 **Rappel outil — une somme de contrôle SHA-256** — Une fonction de hachage transforme un fichier, de n'importe quelle taille, en une empreinte de taille fixe ; SHA-256 donne 256 bits, écrits en 64 chiffres hexadécimaux. Changer un seul octet du fichier change complètement l'empreinte, et l'on ne sait pas fabriquer deux fichiers différents de même empreinte. En Python : `import hashlib` ; `hashlib.sha256(Path(f).read_bytes()).hexdigest()` pour un petit fichier ; pour un gros, lis-le par morceaux (`h = hashlib.sha256()` puis `h.update(chunk)` dans une boucle, et `h.hexdigest()`). Un script de téléchargement reproductible fixe l'**adresse** et la **révision** (un tag, un commit, une version), télécharge dans un fichier temporaire, compare l'empreinte à celle qui est écrite dans le script, et ne garde le fichier que si elles coïncident (🛠️ 29.15).

> 💼 **En entreprise** — Le choix des données décide souvent plus du résultat que le choix du modèle. Une équipe sérieuse tient un registre de ses datasets (source, licence, version, empreinte, data card), vérifie les droits avant tout usage commercial avec son service juridique, découpe par groupe et par le temps pour éviter les fuites, et garde un jeu de test « d'ailleurs » pour surveiller le décalage de distribution après le déploiement.

## Les pièges classiques ⚠️ (récapitulatif)

| Piège | Exemple | Ce qu'il faut faire |
|---|---|---|
| Croire la taille annoncée | « 5 620 images » pour `load_digits`, qui en a 1 797 | vérifier sur les données chargées : `X.shape` |
| Prendre « public » pour « libre » | un dataset « recherche seulement » utilisé dans un produit | lire la licence et les conditions avant de commencer |
| Utiliser un dataset retiré | une copie de MS-Celeb-1M trouvée sur un miroir | chercher l'histoire du dataset ; préférer une version officielle maintenue |
| Rater des manquants déguisés | `-999` dans une colonne de mesures : la moyenne est faussée | `describe()`, `value_counts()` ; recoder en `NaN` |
| Découper après avoir dupliqué | des images augmentées ou recadrées des deux côtés du découpage | dédupliquer, puis découper par groupe ; augmenter seulement l'entraînement |
| Découper des jours au hasard | des ventes du lendemain dans l'entraînement d'un jour de test | découper par le temps |
| Garder une colonne qui contient la réponse | un code de qualité qui encode la classe : 100 % d'accuracy | se demander ce qu'on connaîtra au moment de prédire |
| Se fier à l'accuracy d'une classe rare | 95 % de sains : 95 % d'accuracy sans rien apprendre | recall, F1 de la classe rare ; la baseline « classe majoritaire » |
| Évaluer seulement sur la même source | 99 % sur MNIST, beaucoup moins sur d'autres chiffres | un jeu de test d'une autre source |
| Un téléchargement non figé | la nouvelle version du dataset change les résultats | `revision=` ; une somme de contrôle SHA-256 |

## Liens avec les autres chapitres 🔗

- **Ch. 2 et 8** : échantillon et population, biais d'échantillonnage ; découpages stratifiés et jeu de test intouché.
- **Ch. 12 et 24** : préparation des données, valeurs manquantes, fuite par le prétraitement ; l'augmentation, réservée à l'entraînement.
- **Ch. 15** : les datasets de scikit-learn et `fetch_openml`.
- **Ch. 20 et 23** : `Dataset`, `DataLoader`, `torchvision.datasets` ; une boucle d'entraînement comme celle de `train_mlp`, le petit réseau de 29.8, 29.9 et 29.14.
- **Bonus B1, B2, B4** : les mêmes questions de licence et de data card pour des modèles pré-entraînés et des corpus de textes ; **ch. 28** : licences des œuvres, droit d'auteur, domaine public.
- **Projet final** : 🛠️ 29.15 (data card et script de téléchargement) et 🗣️ 29.4 (présentation) en sont les deux premiers livrables ; la check-list du début de fiche guide l'audit de PF.3.

## Guide de lecture et de travail

**Lecture.** La fiche entière est courte et lue par tous les parcours ; ses sections marquées ⏩ le sont aussi par le parcours rapide. Réponds à chaque ✋ avant de déplier sa réponse ; les encadrés 🕰️ disent ce qui a changé depuis 2018, leurs détails repliés se sautent.

**Travail.** Chaque exercice prépare ton projet final : charger et mesurer (partie A du notebook), puis auditer et documenter (partie B), jusqu'à la data card de 29.15. Les questions « dans tes notes » vont dans ta copie `06_mes_reponses.md`.

## Pour aller plus loin

<details>
<summary>📚 Pour aller plus loin — lectures (≈ 1 min)</summary>

- T. Gebru et coll., « Datasheets for Datasets », [arXiv:1803.09010](https://arxiv.org/abs/1803.09010) : les questions à se poser sur un dataset (📄 29.6).
- M. Mitchell et coll., « Model Cards for Model Reporting », FAT* 2019, [arXiv:1810.03993](https://arxiv.org/abs/1810.03993) : le pendant pour les modèles.
- C. Northcutt, A. Athalye, J. Mueller, « Pervasive Label Errors in Test Sets Destabilize Machine Learning Benchmarks », NeurIPS 2021 Datasets and Benchmarks, [arXiv:2103.14749](https://arxiv.org/abs/2103.14749) : des erreurs de labels jusque dans les jeux de test de référence.
- La documentation de [Hugging Face `datasets`](https://huggingface.co/docs/datasets) et la page [*Dataset Cards*](https://huggingface.co/docs/hub/datasets-cards) du Hub.
- P. W. Koh et coll., « WILDS: A Benchmark of in-the-Wild Distribution Shifts », ICML 2021, [arXiv:2012.07421](https://arxiv.org/abs/2012.07421) : des décalages de distribution réels, mesurés.
- S. Kapoor et A. Narayanan, « Leakage and the Reproducibility Crisis in Machine-Learning-Based Science », *Patterns*, 2023, [arXiv:2207.07048](https://arxiv.org/abs/2207.07048) : une typologie des fuites (groupes, temps, prétraitement) et leurs dégâts dans des articles publiés.

</details>

<details>
<summary>📖 Si tu lis Glassner — chapitre 29 (vol. 2, p. 1648-1657)</summary>

**Correspondance.** Les sections 29.1 à 29.5 de la fiche portent les numéros du livre ; les §29.6 (auditer un dataset), §29.7 (le décalage de distribution) et §29.8 (documenter et télécharger) n'y figurent pas. Le chapitre du livre est un annuaire de dix pages, sans figure ni code : il se lit en vingt minutes, pour l'idée générale (partir de l'existant, vérifier les règles, inspecter les données), en gardant à l'esprit que ses chiffres et ses liens datent de 2018.

**Ce que le livre fait autrement.** Il conseille de partir d'un système déjà entraîné, puis d'un dataset public, et insiste sur la lecture des règles d'usage et l'inspection à la main ; il recense ensuite les datasets de scikit-learn et de Keras, neuf collections en ligne (dont Kaggle, « plus de 1 000 datasets », et l'UCI, « environ 400 ») et dix-sept datasets alors récents, dont CelebA et MSRA-CFW sans réserve. Il ne parle ni de fuite, ni de décalage de distribution, ni de documentation des données.

**Le livre, corrigé.** Les encadrés de la fiche d'origine, résumés ; le texte complet est dans `annexes/errata_livre.md#ch29`.

> ⚠️ **Le livre, corrigé — représentatif de quoi ?** — §29.1 : des données « assez propres » ne suffisent pas, elles doivent aussi être représentatives de l'usage visé (piège du §29.1).

> ⚠️ **Le livre, corrigé — les chiffres de la liste de scikit-learn** — §29.3.1 : Digits, 1 797 images et non 5 620 (piège du §29.3.1) ; Boston, 506 quartiers et non 500 maisons ; Olivetti, 400 images ; LFW, 13 233 images en niveaux de gris, réduites ; Diabetes, Iris, Linnerud, Covertype et Breast Cancer sont des tableaux de nombres, pas des textes.

> ⚠️ **Le livre, corrigé — les tailles de la liste de Keras** — §29.3.2 : il ne compte souvent que l'entraînement ; CIFAR-10 et CIFAR-100 ont 60 000 images chacun, MNIST et Fashion-MNIST 70 000, IMDB 50 000 critiques, Reuters 11 228 dépêches.

> ⚠️ **Le livre, corrigé — quelques chiffres** — §29.5 : COCO, environ 330 000 images (plus de 200 000 annotées) ; Speech Commands, 105 829 enregistrements dans sa version 2.

**Coquilles et renvois.** Voir `annexes/errata_livre.md#ch29`.

</details>
