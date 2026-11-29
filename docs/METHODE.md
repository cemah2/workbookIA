# MÉTHODE — Comment étudier avec le workbook

Ce guide est pour toi, l'apprenant : comment choisir ton parcours, organiser tes séances et tes semaines, tenir
des centaines d'heures sans décrocher (≈ 780 h pour le parcours complet, ≈ 460 h pour le rapide : [PARCOURS](PARCOURS.md)), et demander de l'aide sans te faire donner la réponse. Le premier jour, clic par clic,
est dans [`00_setup/JOUR_1.md`](../00_setup/JOUR_1.md). La construction du workbook par Claude (sessions, prompts
P0 à P11) est décrite à part, dans [`GENERATION.md`](GENERATION.md) : elle ne te concerne pas pour étudier.

---

## 1. Choisir son parcours en cinq questions

Quatre parcours existent ([`PARCOURS.md`](PARCOURS.md)) ; chaque exercice porte ses lettres (R rapide, M maths,
C code ; les checkpoints, les mini-projets et le projet final sont dans les quatre). Réponds aux cinq questions,
compte les lettres :

| Question | Réponse | Lettre |
|---|---|---|
| **Objectif métier** | data analyst ou data scientist en entreprise, le plus vite possible | R |
| | ML engineer, AI engineer : écrire et déboguer des modèles | C |
| | chercheur, ingénieur R&D, ou le goût de comprendre jusqu'au bout | M |
| **Temps par semaine** | moins de 8 h | R |
| | 8 à 12 h | R ou C |
| | plus de 12 h | complet |
| **Les maths** | « je préfère voir d'abord, démontrer plus tard » | R ou C |
| | « une formule que je ne sais pas retrouver me gêne » | M |
| **Le code** | je débute en Python | R (0A entier, pas de raccourci) |
| | je code déjà tous les jours | C |
| **L'échéance** | un emploi dans moins d'un an | R |
| | pas d'échéance ferme | complet, ou M + C |

Majorité de R : **parcours rapide** (≈ 553 h, l'essentiel pour être employable) ; de M : **orienté maths** (≈ 571 h) ;
de C : **orienté code** (≈ 740 h) ; pas de majorité, ou du temps : **parcours complet** (≈ 923 h). Dans le doute,
commence par le rapide : il contient tout ce qui est indispensable, et on y ajoute toujours.

**Changer en cours de route est sans coût.** Les ID des exercices sont stables et chaque exercice porte ses parcours :
pour passer du rapide à l'orienté code au chapitre 9, il suffit de faire désormais les exercices marqués C, et de
rattraper ceux des chapitres précédents dont un exercice a besoin (le notebook te le dit : « prérequis : 7.12 »).
Rien n'est à refaire, rien n'est perdu dans ton tableau de bord.

## 2. La boucle d'un chapitre

![La boucle d'un chapitre : lire la fiche, papier, notebook, tests, flashcards, journal](figures/boucle_chapitre.svg)

1. **`python tools/start_chapter.py N`** copie le notebook, ta feuille de réponses `06_mes_reponses.md` et les
   squelettes `mylearn` dans `mon_travail/`, ton espace personnel (sur Colab : [`00_setup/COLAB.md` §2](../00_setup/COLAB.md#2-démarrer-un-chapitre)),
   et imprime le plan du chapitre en cinq lignes.
2. **La fiche** (`01_fiche.md`) est le cours : lis « L'essentiel en 10 lignes » et les objectifs (10 minutes), puis
   suis son ordre conseillé, **bloc par bloc**. Quand la fiche pose un ✋ « Arrête-toi », écris ta réponse avant de
   lire la suite : c'est là que l'on apprend. La fiche entière compte 1 à 2 heures de lecture ; son en-tête donne le
   temps du chapitre.
3. **Quiz 🧠 et rappels 🔁 du bloc**, sans le livre, puis les **exercices papier ✏️ et ∂**, dans ta copie de
   `06_mes_reponses.md`. La partie 0 du notebook vérifie les réponses chiffrées.
4. **Le notebook** (ta copie `mon_travail/<chapitre>/03_notebook.ipynb`) : à chaque 🔮, écris ta prédiction **avant**
   d'exécuter ; aux cellules à curseur, devine avant de bouger. `wb.check` te dit ✅ ou ❌ sans révéler la réponse,
   et t'envoie vers l'indice au deuxième ❌.
5. **Les tests** : `python -m pytest tests/test_chNN_<module>.py -q` (la commande exacte est dans le notebook et dans
   la sortie de `start_chapter.py`) comparent tes fonctions `mylearn` à NumPy, scikit-learn ou PyTorch ; la première
   ligne de chaque échec dit ce qui était attendu.
6. **Corriger** : les indices (`04_indices.md`, trois niveaux), puis les solutions ; ou une conversation **tuteur**
   avec Claude (prompt P8, §6). Les réponses 💼 se disent **à voix haute**, comme en entretien.
7. **Flashcards** : `python tools/export_flashcards.py --chapter N`, puis `--due` (le paquet Rappels des chapitres
   qu'il est temps de revoir) ; import dans Anki : [`annexes/anki.md`](../annexes/anki.md).
8. **Journal** (`mon_travail/suivi/journal.md`) : trois lignes (fait, compris en une phrase, question), et
   `python tools/progress.py` quand tu veux voir ta progression.

**Règle d'or** : ne lis jamais une solution avant d'avoir *vraiment* essayé. L'effort de récupération, c'est ce qui
fait apprendre. **Règle des 15 minutes** : bloqué 15 minutes, tu ouvres l'indice 1 ; encore 5 minutes, l'indice 2,
puis l'indice 3 ; après, la solution, que tu réécris sans la regarder le lendemain.

## 3. Une séance type de 2 heures

| Minutes | Quoi | Pourquoi |
|---|---|---|
| 0 à 10 | **Anki** : les cartes dues du paquet racine | le rappel prépare le travail, et c'est le seul moment où tu le feras vraiment |
| 10 à 15 | **relire ta dernière entrée de journal** et le bandeau de reprise de `wb.setup()` | tu sais où tu en es en cinq minutes, pas en trente |
| 15 à 90 | **exercices** : un bloc de la fiche, ses quiz, son papier, son notebook | le cœur ; une seule section de la fiche par séance suffit souvent |
| 90 à 105 | **correction** : indices, solutions, tests ; un ❌ que tu comprends vaut un ✅ | l'erreur comprise est ce qui reste |
| 105 à 115 | **journal** : trois lignes, et la question que tu poseras | une séance sans trace s'oublie |
| 115 à 120 | **commit** de `mon_travail/`, et le prochain exercice noté pour demain | la séance suivante démarre sans friction |

Une séance d'une heure garde la même forme, avec 35 minutes d'exercices. Une séance sans ✅ n'est pas une séance
ratée si le journal dit ce qui bloque : c'est la question du tuteur de demain.

## 4. Une semaine type à 10 heures

- **4 séances de 2 h** (par exemple mardi, jeudi, samedi, dimanche) : un bloc de fiche chacune, avec son notebook.
- **1 séance d'1 h de révision** : les flashcards en retard, un exercice ★ d'un chapitre précédent refait sans
  regarder, et le paquet Rappels (`export_flashcards.py --due`) si un chapitre s'est terminé.
- **1 h en pointillé** : les 💼 à voix haute en marchant, la lecture de la fiche suivante dans les transports.
- **La semaine d'un checkpoint** : une fois la synthèse révisée, imprime le poster de la partie
  ([`annexes/posters/`](../annexes/posters/README.md)) et garde-le sous les yeux jusqu'à l'examen blanc.

À ce rythme : un chapitre de la partie I en une à deux semaines, le parcours rapide en un an environ, le complet en
deux. Les en-têtes des fiches donnent des heures ; compte plutôt en **séances** : « ≈ 13 h » = six séances de 2 h.
Le tableau de bord (`mon_travail/suivi/tableau_de_bord.md`) est coché par `tools/progress.py` d'après tes ✅ ; tu
n'as rien à remplir à la main.

## 5. Quand sauter, quand revenir, quand on décroche

**Sauter.** Un exercice marqué *facultatif* ou hors de ton parcours se saute sans remords. Un chapitre entier peut
se sauter : les notebooks et les tests des chapitres suivants prennent la version de référence des modules
`mylearn` manquants, avec un message ; tu reviendras l'écrire plus tard (`start_chapter.py 13`). Ce qu'on ne saute
pas : 0A si tu débutes en Python, les checkpoints, les mini-projets.

**Revenir.** Un rappel 🔁 te renvoie à un chapitre ancien : fais-le, c'est ce qu'on oublie vraiment. Un ❌ répété sur
une notion d'un chapitre précédent : refais l'exercice ★ de ce chapitre que l'indice te désigne, pas le chapitre. Les
révisions cumulatives des checkpoints (`06_revision.ipynb`, 20 questions, une semaine après le dernier chapitre de la
partie) sont là pour ça.

**Décrocher.** Cela arrivera, souvent au milieu d'un long chapitre (9, 13, 18, 23-24, 28). Le protocole de reprise :
1. une séance de 30 minutes seulement : Anki (10 min, sans rattraper tout le retard : suspends les chapitres lointains,
   [`annexes/anki.md` §6](../annexes/anki.md)), la lecture de ta dernière entrée de journal, et **un exercice ★** du
   chapitre en cours, pas le ★★★ qui t'a arrêté ;
2. le lendemain, une séance normale, en commençant par l'indice 1 de l'exercice qui bloquait ;
3. si le blocage tient à une notion, le tuteur (P8) ; si c'est la fatigue d'un long chapitre, passe au bilan
   intermédiaire du chapitre (commit, flashcards, auto-évaluation) et reprends le lendemain.

Les règles qui tiennent sur la durée : **une séance = une entrée de journal et au moins un ✅** ; **quand tu décroches,
reprends par Anki et un ★**.

## 6. Demander de l'aide à Claude

- **Tuteur (prompt P8)** : une conversation où Claude te guide sans donner la réponse (il connaît la bible et le
  chapitre). Donne-lui l'ID de l'exercice, ce que tu as essayé et le message exact de `wb.check` ou de pytest.
- **Correction (prompt P9)** : Claude lit `mon_travail/<chapitre>/` (tes réponses papier, ton notebook, ta
  librairie) et te rend une correction argumentée ; il n'y écrit jamais.
- **Retour (prompt P7)** : trop dur, trop long, pas clair : ton retour calibre les chapitres suivants.
- **Une erreur dans le workbook** (une réponse enregistrée fausse, une cellule qui plante) : prompt P6, avec l'ID et
  le message.

Les prompts sont dans ton fichier `02_PROMPTS.md` (hors du dépôt). Pour tout le reste, le dépôt répond : les
indices, les solutions, [`annexes/erreurs_frequentes.md`](../annexes/erreurs_frequentes.md), le glossaire et
l'index des notions.
