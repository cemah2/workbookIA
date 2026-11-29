# V8c — Révisions cumulatives et checkpoints 1 à 5 (A0-23, A2-41/A4-44/A5-45, part CP1-CP5 de A1-58/A2-40/A6-63/A6-T8/A5-T8)

## Fait

### 1. Les cinq révisions cumulatives (A0-23)
- **Banques** `tools/chapters/revision/cp2.json` à `cp6.json`, sur le modèle de `cp1.json` (générées par un script de travail, puis validées par `build_revision.py N --check`) :

  | Banque | Sur la partie | Sur les parties d'avant | Valeurs `wb.check` | Rédigées | Sources `rappel:` |
  |---|---|---|---|---|---|
  | CP2 | 10 (ch. 7 à 11) | 10 (0B, 2 à 6) | 16 | 4 | 10 |
  | CP3 | 10 (ch. 12 à 15) | 10 (6 à 11) | 16 | 4 | 7 |
  | CP4 | 10 (ch. 16 à 20) | 10 (6, 8, 10, 12 à 15) | 15 | 5 | 8 |
  | CP5 | 10 (ch. 21 à 24) | 10 (3, 11, 13, 14, 17 à 20) | 15 | 5 | 9 |
  | CP6 | 10 (ch. 25, 26, 27, 29) | 10 (3, 15, 19 à 24) | 14 | 6 | 9 |

  - La moitié « partie » vient surtout des cartes « calcule » des chapitres, avec des **nombres neufs**.
  - La moitié « avant » vient surtout des 🔁 des chapitres **suivants** (`rappel:16.R3`, `rappel:25.R3`, `rappel:B6.R1`…) : c'est le biais voulu vers ce que les rappels redemanderont.
  - Chaque erreur classique a son message ; une seule question par chapitre au plus sur le même calcul que CP1.
- **Notebooks** `checkpoints/partie_2..6/06_revision.ipynb` et `06_revision_solutions.ipynb`, écrits par `build_revision.py`.
  - Solutions exécutées (`--inplace`, ≈ 2 s chacune).
  - `build_answers.py` lancé sur chacune : 76 réponses ajoutées, aucune bonne réponse changée.
  - « Tout exécuter » à vide : vert, ≈ 2 s chacun.
- **Contrôle de type apprenant** sur les 76 valeurs : réponse brute, réponse arrondie au nombre de décimales demandé, et chaque erreur prévue. 0 échec : chaque bonne réponse passe, chaque erreur reçoit sa piste.
- **`start_chapter.py CPN`** copie bien `06_revision.ipynb` pour N = 2 à 6 (vérifié en `dry_run`, rien d'écrit dans `mon_travail/`).
- **READMEs CP2 à CP6** :
  - une ligne `06_revision.ipynb` dans le tableau (« une semaine après le dernier chapitre, avant la synthèse ») ;
  - l'étape 2 du déroulé et l'étape 1 (ce que copie `start_chapter.py`) ;
  - le temps total passe à 14 h 10 ou 12 h 10.
  - CP1 : l'étape 1 dit aussi que la révision est copiée.
- **Test** `tests/infra/test_build_revision.py` :
  - nouveau test paramétré `test_real_banks_of_cp2_to_cp6_are_valid_and_cumulative` : 10 questions sur la partie, tous ses chapitres couverts (le 28, facultatif dans l'ordre 2026, toléré absent), au moins 6 sources `rappel:` ;
  - `test_generated_notebooks…` et `test_answers_json…` paramétrés sur les six parties ;
  - nouveau `test_checkpoint_readme_announces_the_revision`.
  - 33 tests verts.

### 2. Examens (A2-41, A4-44, A5-45)
- **CP2.9** : vérifié, déjà fait en V3 (« Bandits et induction » : regret, ε-greedy, induction, biais de sélection). Rien à changer.
- **CP4.15** 📈 ★ ⏱️ 5 min · 0,5 point (nouveau, en fin de liste), « Dessiner la courbe de loss d'un scénario, lire un histogramme de gradients par couche ».
  - a) à c) : trois scénarios, avec la bonne allure parmi les cinq allures P à T de `cp4_15_allures.png` : planning par paliers → P ; initialisation entièrement nulle → Q, plate à ln 10 ; η > 2/λmax → R, divergence jusqu'à `nan`. Les distracteurs sont S (plateau puis chute) et T (baisse saine).
  - d) une lettre sur `cp4_15_gradients.png` : les gradients réels d'un MLP à six couches sigmoïdes au premier mini-batch (digits de scikit-learn), avec des écarts-types de 6,7·10⁻⁴ (couche 6) à 7,6·10⁻⁸ (couche 1) → V, évanouissement.
  - e) rédigé : un remède et sa raison.
  - Barème : CP4.2 passe de 3 à 2,5 points (b, c, d, e et f perdent 0,1 chacun).
  - Totaux : 15 questions, 119 min.
- **CP5.15** 📈 ★ ⏱️ 4 min · 1 point (nouveau), « Lire quatre images » (`cp5_15_images.png`, calculée pour de vrai) :
  - ① un noyau de Sobel horizontal → B ;
  - ② huit cartes après ReLU, dont cinq éteintes → D (filtres morts) ;
  - ③ la sortie de `ConvTranspose2d(k=3, s=2)` sur une entrée uniforme, avec les valeurs 1, 2 et 4 → E (damier) ;
  - ④ une FGSM réelle, ε = 0,1, sur une régression softmax (digits) : « 1 » à 98,8 % devient « 9 » à 80,3 % → F.
  - Huit lectures proposées, quatre distracteurs.
  - Barème redistribué : CP5.1 passe de 2 à 1,5 point (0,2 par extrait, g à 0,3) et de 10 à 8 min ; CP5.2 de 2,5 à 2 points (d 0,4, e 0,3, f 0,5, g 0,2) ; CP5.3 de 10 à 9 min.
  - Totaux : 15 questions, 120 min.
- **Pour chaque examen** :
  - sujet (tableau, total, durée), corrigé (section complète avec démarche, erreurs fréquentes et remédiation, barème récapitulatif, liste des questions rédigées), copie `04_mes_reponses.md` et README mis à jour ;
  - `cp4.json` et `cp5.json` : l'exercice ajouté, les points et minutes changés, `study_notes` (53 et 44 réponses vérifiées) et une phrase dans `notes`.
  - Les ID de remédiation existent et ne sont pas facultatifs : 18.22, 19.Q7, 19.1, 16.E1, 17.21, 20.32, 18.E3 ; 21.19, 21.Q4, 21.27, 17.E2, 21.Q9, 21.6, 21.29, 21.Q11.
- **Notebooks** :
  - `build_cp4.py` et `build_cp5.py` ajoutent les `Paper` CP4.15 et CP5.15 (lettres, une piste pour chaque mauvaise lettre).
  - Solutions exécutées `--inplace` : CP4 en 4,0 s, CP5 en 47,8 s.
  - `build_answers.py` : 8 réponses ajoutées, aucune changée.
  - Contrôle `wb.check` : bonne lettre ✅ et lettre piège ❌ avec sa piste, pour les 8 réponses.
- **Figures** :
  - `figures_cp4.py --only 15` et `figures_cp5.py --only 15` dessinent les nouvelles figures en quelques secondes, sans téléchargement.
  - Sans `--only`, les deux scripts réentraînent aussi les figures de CP4.8 et CP5.7, comme avant.

### 3. Synthèses CP1 à CP5
- **CP1, carte à trous** : `tools/chapters/figures_cp1.py --only carte` → `checkpoints/partie_1/figures/carte_a_trous.png`.
  - La carte est rendue par mmdc (`mermaid_png.render`) depuis la **source Mermaid de la synthèse elle-même**, avec douze mots remplacés par des blancs numérotés. Le script refuse un blanc introuvable : la carte à trous suit la carte si elle change.
  - Dans la synthèse, elle est posée avant la carte complète, avec sa légende « *À regarder : …* » ; le mode d'emploi commence par elle.
- **CP2, carte image** : `figures_cp2.py --only carte` → `carte_generaliser.png`.
  - « Généraliser » au centre, cinq branches (ch. 7 à 11) de trois notions chacune, et la phrase qui relie chaque branche au centre.
  - Posée avant la carte Mermaid détaillée, avec sa légende ; le mode d'emploi la cite.
- **CP5, « le film de la partie »** : nouvelle section 2 (les sections suivantes renumérotées, le mode d'emploi refait, 90 min).
  - 8 GIF des ch. 21 à 24 : noyau qui glisse, filtres qui apprennent, damier, gradient dans le temps, portes du LSTM, reshape contre permute, boucle `fit()`, bloc résiduel.
  - Chaque GIF a sa légende d'une ligne qui commence par un verbe d'observation, et le lien « version fixe » (VISUELS §2.7).
- **Cartes Mermaid → PNG (A6-54)** : déjà rendues pour les six synthèses (V1). `mermaid_png.py --check` : 0 PNG à refaire, les blocs restent bien enveloppés malgré les images ajoutées.
- **Paquets transversaux** `checkpoints/partie_1..5/flashcards_synthese.csv` : 22 cartes chacun.
  - Comparaisons entre chapitres et avec les parties d'avant ; 4 à 6 cartes « calcule » aux nombres neufs ; 2 cartes `dlwb::entretien` ; 2 ou 3 cartes image (des figures `anki_*` des chapitres, avec des questions nouvelles qui ne montrent pas leur réponse).
  - Les versos font tous moins de 185 caractères.
  - `export_flashcards.py --checkpoint N --check` : vert pour N = 1 à 6 (55, 46, 42, 47, 40 et 48 cartes).
  - Synthèses (mode d'emploi) et READMEs citent le paquet.

## Choix
- **CP6** : seuls la révision (`06_revision*`, `revision/cp6.json`) et une ligne du README, que demande A0-23, sont de moi. L'examen, la synthèse et le paquet de CP6 restent ceux de V8b.
- **Révision CP6** : ses 10 questions de partie portent sur les ch. 25 à 29, pas sur les bonus. Dans `ORDER`, B5 et B8 viennent après CP6 : un apprenant de l'ordre historique ne les a pas faits.
- **Barème de CP4** : CP4.15 vaut 0,5 point pour ne toucher qu'une question (CP4.2, 16 min pour 3 points, la plus chargée). L'examen reste sous 120 min.
- **Barème de CP5** : à 119 min, il fallait reprendre 3 minutes. CP5.1 (six 🔮 ★) passe à 8 min et CP5.3 à 9 min : ce sont les questions les plus mécaniques.
- **Allures de CP4.15** : elles sont schématiques (des formules), annoncées comme « allures », parce que la question demande de *dessiner* une courbe. L'histogramme, lui, vient d'un vrai réseau.

## Écarts pour PROGRESS
- CP4 : **CP4.15 ajouté** (📈 ★, 5 min, 0,5 pt) ; CP4.2 passe de 3 à 2,5 pts ; 114 → 119 min ; 14 → 15 questions ; 49 → 53 réponses vérifiées.
- CP5 : **CP5.15 ajouté** (📈 ★, 4 min, 1 pt) ; CP5.1 passe de 2 à 1,5 pt et de 10 à 8 min ; CP5.2 de 2,5 à 2 pts ; CP5.3 de 10 à 9 min ; 119 → 120 min ; 14 → 15 questions ; 40 → 44 réponses.
- Révisions cumulatives CP2 à CP6 : 100 questions nouvelles (ID `CPN.revK`), dont 76 vérifiées par `wb.check`.
- **`syllabus.py build` est à lancer par V8a** : `cp4.json` et `cp5.json` ont changé (exercices, minutes, points, `study_notes`).

## Vérifications
- `python tools/syllabus.py check` : 0 problème.
- `build_revision.py N --check` : banque valide pour N = 2 à 6.
- `run_all_notebooks.py` :
  - les 5 solutions de révision `--inplace`, et les 5 révisions à vide ;
  - solutions CP4 et CP5 `--inplace` ; examens CP4 et CP5 à vide (voir l'addendum).
- `build_answers.py` sur les sept notebooks touchés : seulement des ajouts.
- `export_flashcards.py --checkpoint N --check` : vert pour N = 1 à 6.
- `mermaid_png.py --check` sur les cinq synthèses : rien à refaire.
- `pytest tests/infra` : résultat en fin de rapport.

## Reste à faire
- Le relecteur de V8 :
  - re-résoudre à l'aveugle CP4.15 et CP5.15, et quelques questions de chaque révision ;
  - relire les paquets de 22 cartes (les cartes image surtout : je n'ai pas regardé chaque PNG des chapitres, seulement leurs flashcards d'origine).
- `syllabus.py build` (V8a), pour que SYLLABUS, PARCOURS et le tableau de bord prennent CP4.15 et CP5.15.

## Ligne proposée pour le §22
| 2026-11-29 | **V8c, révisions cumulatives et checkpoints 1 à 5 (A0-23, A2-41, A4-44, A5-45, A1-58, A2-40, A6-63)** : les cinq révisions `06_revision.ipynb` de CP2 à CP6, chacune avec 20 questions, la moitié sur la partie et l'autre sur les parties d'avant, tirées des 🔁 des chapitres suivants. CP4.15 (📈 : dessiner l'allure d'une loss, lire un histogramme de gradients par couche) et CP5.15 (📈 : lire un noyau, des cartes éteintes, un damier, une FGSM) ajoutés, avec un barème redistribué. Carte à trous de CP1, rendue depuis la source Mermaid ; carte image de CP2 ; film de la partie de CP5 ; un paquet de synthèse de 22 cartes par checkpoint. **Règle** : une révision cumulative n'interroge que des chapitres antérieurs au checkpoint dans `ORDER` (les bonus de l'ordre 2026 en sont exclus) ; une carte à trous se génère depuis la source Mermaid de la synthèse, jamais à la main. | rapport `docs/audit_s80/rapports/V8/V8c.md` |

## Addendum : vérifications finales
- Examens CP4 et CP5, « Tout exécuter » à vide : verts (2,8 s et 2,6 s).
- `pytest tests/infra` complet : 1 358 verts, 16 skips, 6 échecs.
  - Les 6 échecs sont tous dans `test_syllabus.py` (documents générés : SYLLABUS, PARCOURS, tableau de bord, index, tableaux et figures du README).
  - Ils disparaîtront quand V8a lancera `syllabus.py build`, qui prendra aussi en compte `cp4.json`, `cp5.json` et les changements de V8b.
  - Aucun autre échec, `answers.json` compris.
