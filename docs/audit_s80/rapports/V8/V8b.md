# V8b — Checkpoint 6 et projet final (A6-55, A6-57, part CP6/PF de A1-58/A2-40/A6-63/A6-T8/A5-T8)

## Fait

### 1. CP6 réécrit pour le bloc « génératif + RL moderne »
- **Contrat** `docs/syllabus/data/cp6.json` : 14 questions, 120 min, 20 points (`syllabus.py check` : 0 problème).
  - **CP6.5** (même ID) : « Diffusion : un pas DDPM à la main sur le planning jouet de la fiche B5 » ✏️ ★, 7 min, 1 pt. Planning jouet de la fiche B5 (T = 5, β de 0,02 à 0,10), au pas t = 3, x₃ = 0,5, ε_θ = 0,3, z = −0,5 : nombres différents du pas de la fiche (t = 4) et de ✏️ B5.4 (planning T = 4). Réponses : x̂₀ = 0,4232, μ = 0,4611, [β̃₃, x₂] = [0,0307 ; 0,3735] ; d) rédigé (pas de bruit au dernier pas, 1 000 passes contre une).
  - **CP6.14** (nouveau) : « RL moderne : le ratio clippé de PPO, valeur et gradient d'un terme » ✏️ ★, 6 min, 1 pt. log π_old = −1,0, log π_θ = −0,7, ε = 0,2 : ρ = 1,3499 ; Â = +1,5 → [1,8000 ; 0] ; Â = −1,5 → [−2,0248 ; −1,5000] ; d) rédigé (le clip dans un seul sens, plusieurs epochs).
  - **CP6.1 i** : le nombre d'images de Fashion-MNIST cède la place à la forme des poids d'attention (2, 10, 10) (B3 en rappel) ; CP6.1 vaut 2 points (0,2 par item), CP6.3 1,5 point ; CP6.7 et CP6.12 perdent une minute chacune.
  - « − le 📈 deep dream » : **l'examen n'en avait pas** (l'audit visait la part du ch. 28). Ce qui sort, c'est la matrice de Gram (ancien CP6.5, 1 pt) ; la forme de la matrice de Gram reste en rappel en CP6.1 h.
  - Types et étoiles selon le §17 : les mêmes 10 types ; CP6.5 et CP6.14 en ★ (une notion appliquée à un cas travaillé). Les `notes` justifient les types de B5/B8 absents (🗣️, 📄 ; 🛠️, 🔬, 📦, 🏆 exclus).
  - `requires` du MP6 inchangé (`vae.interpolate_latents`) ; la troisième entrée est un livrable **facultatif**, sans fonction `mylearn` exigée.
  - `prereq` de CP6.5/CP6.14 : 25 et 26 (la règle « prérequis antérieur » de `syllabus.py` suit `ORDER`, où B5 et B8 viennent après CP6) ; B5, B8 et B3 vont dans `covers`.
- **Sujet**, **corrigé** (démarches, barème, erreurs fréquentes, remédiation), **copie** `04_mes_reponses.md`, **README** du checkpoint : mis à jour.
- **Remédiation** : 77 ID cités, tous existants et aucun facultatif ; ni 27.19, ni 27.21, ni 28.16-28.29 (vérifié par un script) ; CP6.5 → B5.4, B5.2, B5.Q3, B5.Q7, B5.16, B5.17 ; CP6.14 → B8.5, B8.Q8, B8.19, B8.E2, B8.9 ; CP6.1 : 29.Q4 → B3.3 ; CP6.12 : 28.E4 → B5.E1.
- **Notebooks** (`tools/chapters/build_cp6.py`) reconstruits : 10 questions papier, 40 vérifications papier + 3 de code = 43 réponses. Les solutions ont été exécutées (`--inplace`, 5,4 s). Le notebook d'examen passe « Tout exécuter » à vide (3,4 s). `build_answers.py` a refusé à juste titre trois bonnes réponses changées (CP6.1i, CP6.5a, CP6.5b) : **acceptées avec `--accept-answer-changes`, parce que les questions sont nouvelles** (réécriture voulue, pas une dérive). `build_answers.py --check` est vert.
- Contrôle de type apprenant par `wb.check` sur 25 saisies (justes, mal arrondies, erreurs classiques) : chaque bonne réponse passe, et chaque erreur prévue reçoit sa piste.

### 2. Synthèse CP6
- `05_synthese.md` réécrite :
  - les chapitres du bloc en une phrase (25, 27, B5, 26, B8, plus 28/29 et les bonus en rappel) ;
  - la **carte mentale** Mermaid redessinée (B5, B8, un nœud d'évaluation) et rendue en PNG par `tools/mermaid_png.py` (mmdc) ;
  - **« Le film de la partie »** : 7 GIF (25 reparamétrisation, 27 GAN 1D, B5 bruiter/débruiter, 26 remontée des Q, B8 CartPole et Goodhart, B3 attention), chacun suivi d'une légende d'une phrase qui commence par un verbe d'observation et du lien « version fixe » (VISUELS §2.7) ;
  - les **20 formules clés** : la loss de style et la montée de gradient sortent ; la forme fermée, le pas DDPM, la cible DQN et l'objectif clippé entrent ;
  - la figure `annexes/figures/trois_facons_de_generer.png` avant le tableau comparatif ; le RL « des tables à PPO » ; le gradient par rapport à l'entrée gardé en rappel ;
  - la **check-list** remplacée par `chapitres/ch29_datasets/figures/checklist_dataset.png`, avec deux compléments (les personnes, la data card) ;
  - trois pièges nouveaux (`alpha_bars[t]`, le clip lu dans les deux sens, la récompense apprise piratée), six définitions nouvelles, et le mode d'emploi refait (90 min).
  - Tous les liens d'images existent (vérifié).
- `flashcards_synthese.csv` : **24 cartes** de comparaison entre chapitres (VAE/GAN/diffusion, les deux KL, SARSA/PPO on-policy, Q-learning → DQN, D et modèle de récompense, Goodhart…), dont 3 cartes image (anki_goodhart, anki_carte_attention, anki_xt_x0, avec des questions nouvelles qui ne montrent pas leur réponse) et 2 cartes `dlwb::entretien`. Tous les versos font moins de 220 caractères. `export_flashcards.py --checkpoint 6 --check` : 48 cartes (24 + les cartes clés des ch. 25-29), 3 images, 0 problème ; l'export réel copie bien les 3 médias.

### 3. MP6 : troisième entrée facultative
- Cahier des charges (`projets/partie_6_generatif/README.md`) : phrase d'ouverture, section « Une troisième entrée, facultative : le DDPM du bonus B5 » (comment, même protocole, coût, ce qu'il faut en dire), livrable 6 *(facultatif)*, ligne MP6.5 (+ 30 min), note sous la grille (pas de point en plus ; elle compte dans « Évaluation rigoureuse » et « README »), extension « diffusion latente » recentrée.
- Kit : `build_mp6.py` ajoute à MP6.5 un énoncé et une cellule `WITH_DDPM = False`, identiques dans `depart/` et `solution/`. Quand elle est activée, la cellule entraîne avec la recette de B5.23 via `wb.diffusion` (TinyUNet, EMA, entraînement plafonné à 150 s en mode rapide, sauvegarde hors du dépôt), tire `n_eval` images par DDIM en 50 pas, mesure la distance de Fréchet, les classes et la mémorisation contre le même seuil, ajoute « DDPM » à `results*.json` et écrit `figures/ddpm*.png`. Désactivée par défaut, elle **ne change pas le budget FAST_MODE**. Le modèle `depart/README.md` gagne un commentaire pour la ligne « DDPM, 1 graine ».
- `cp6.json` : livrable facultatif, une phrase dans `brief`, l'extension réécrite.

### 4. Projet final
- `README.md` :
  - deux lignes au tableau des variantes : **LLM / RAG** (baseline BM25 de B4.17 et LLM sans récupération ; RAG cité ; recall@k et exactitude des réponses citées ; piège : la contamination ; découpage par document) et **génératif mesuré** (plancher, VAE et « générateur » qui recopie ; DCGAN ou DDPM ; distance de Fréchet, classes, mémorisation ; piège : la mémorisation et un classifieur des features entraîné sur le test) ;
  - la ligne Prérequis et la phrase qui suit le tableau (renvoi à la grille et au banc d'essai du MP6) ;
  - **PF.3** cite et affiche la check-list du ch. 29, et un critère demande ses huit cases.
- `GRILLE.md` : section « Les variantes LLM / RAG et génératif mesuré » avant les pénalités. Elle dit, étape par étape, comment se lit chaque critère qui change, avec les mêmes points (les blocs PF.x et leurs sommes sont intacts). `depart/docs/grille.md` est régénéré par `build_pf.py`.
- `pf.json` : chapitres 25, 27 et B5 ajoutés (la banque de questions de `SOUTENANCE.md` est régénérée) ; `study_notes` cite les deux variantes. `build_pf.py` réécrit les trois notebooks du kit avec des identifiants de cellule différents seulement (contenu identique).
- Renvois vérifiés par un script :
  - §29.1, §29.6, §29.8 et §206.8 existent, avec les bons titres ;
  - les ID d'exercices cités par README, GRILLE, 04_indices, SOUTENANCE (hors banque) et le README du MP6 existent ; aucun n'est facultatif et aucun emoji ne contredit le type du contrat.

## Visuels
- `checkpoints/partie_6/figures/mermaid_carte_mentale.png` (mmdc, relu : 8 nœuds, lisible, flèche pointillée B8 → VAE « une KL qui retient le modèle »).
- Aucun GIF nouveau : la synthèse et les cartes reprennent ceux des chapitres.

## Vérifications
- `python tools/syllabus.py check` : 0 problème.
- `pytest` sur les tests infra touchés (terminology, mermaid_png, wb_exams, repo_structure, mistakes_keys, export_flashcards) : 170 tests verts ; la passe complète de `tests/infra` est en fin de rapport.
- `run_all_notebooks.py` : solutions CP6 `--inplace` (5,4 s) ; examen CP6 à vide (3,4 s) ; solution MP6 `--inplace` (211 s, pic ≈ 2,0 Go ; `results_rapide.json` ne change que par les secondes) ; kit MP6 à vide sur une copie (3,7 s, la cellule DDPM affiche ℹ️). Copie de la solution avec `WITH_DDPM = True` (hors dépôt) : 361 s au total, la cellule DDPM 144 s (1 252 pas d'entraînement en 96 s, 48 s pour échantillonner 2 000 images), distance de Fréchet 116,9 (DCGAN 127,0, VAE 220,6), 0 % de quasi-copies, pic ≈ 2,3 Go ; ces chiffres sont repris comme repère dans le cahier des charges.
- `pytest tests/infra` complet : 1 336 tests verts, 7 en échec, **aucun de mon périmètre** : 6 portent sur les documents générés (SYLLABUS, PARCOURS, tableau de bord, index, tables et figures du README), qu'il faut régénérer par `syllabus.py build` (V8a) ; le 7ᵉ, `test_answers_json_is_valid_and_up_to_date`, vient de `chapitres/b1_transfer/05_solutions.ipynb` cellule 8 (taguée `answer` sans sortie : un autre agent est en train de le travailler). `build_answers.py --check` passait juste avant, CP6 compris.

## Choix
- Les ID restent stables : CP6.5 change de contenu, sur le précédent de CP2.9 et CP6.8 ; CP6.14 est ajouté en fin de liste (il vient donc après le rappel CP6.13 dans le sujet).
- On reste à 120 min, le plafond du §17, plutôt que de couper une question.
- Les critères des variantes du PF ne prennent pas de points nouveaux (la somme de 20 tient) : ils disent comment lire les critères existants.
- Les cartes image renvoient aux images des chapitres (`../../chapitres/...`) : `export_flashcards` les aplatit en `partie_6__anki_*.png`.

## Écarts pour PROGRESS
- CP6 : CP6.5 « Matrice de Gram » → « Diffusion : un pas DDPM à la main » (même ID) ; **CP6.14 ajouté** ; CP6.1 i changé ; points de CP6.1 (2,5 → 2) et de CP6.3 (2 → 1,5) ; durées de CP6.5, CP6.7 et CP6.12 ; 114 → 120 min ; 39 → 43 réponses vérifiées.
- MP6 : cellule facultative `WITH_DDPM`, livrable 6 facultatif.
- PF : `pf.json` gagne les chapitres 25, 27 et B5 (banque de SOUTENANCE).
- `syllabus.py build` est à lancer par V8a : `cp6.json` (titres, minutes, points, synthèse, study_notes) et `pf.json` ont changé.

## Reste à faire
- Le relecteur et l'apprenant simulé de V8 : re-résoudre CP6.5 et CP6.14 à l'aveugle, et lire la synthèse sans le corrigé.
- Les parts CP1-CP5 de la ligne A1-58/A2-40/A6-63 (film, paquets de cartes).
- `--checkpoint 6` ne prend que les cartes clés de la partie VI (25-29) ; celles de B5/B8 ne viennent qu'à travers `flashcards_synthese.csv`. Si l'ordre 2026 devient la référence de `export_flashcards`, V8a ou une passe suivante pourra l'étendre.

## Ligne proposée pour le §22
| 2026-11-29 | **V8b, CP6 et projet final (A6-55, A6-57)** : CP6 écrit pour le bloc « génératif + RL moderne » de l'ordre 2026. CP6.5 devient un pas DDPM à la main (planning jouet de la fiche B5, nombres neufs) et CP6.14 le ratio clippé de PPO ; la matrice de Gram (ch. 28) reste un item flash ; 14 questions, 120 min. Synthèse : « le film de la partie » (7 GIF légendés), 20 formules, la check-list du ch. 29 en figure, un paquet `flashcards_synthese.csv` de 24 cartes. MP6 : troisième entrée DDPM facultative, cellule désactivée par défaut. PF : variantes LLM / RAG et génératif mesuré, leurs critères dans la grille, sans points nouveaux. **Règle** : une question de checkpoint sur un bonus de l'ordre 2026 garde un prérequis antérieur dans `ORDER` et met le bonus dans `covers` ; une variante du PF se note avec les critères existants, relus étape par étape, jamais avec des points en plus. | rapport `docs/audit_s80/rapports/V8/V8b.md` |
