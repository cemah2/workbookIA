# V7 — relecture (VR)

État : terminé (relecture du 2026-11-29).

## Corrections faites
- **B3.27** : la pente MATH de 2,59 est revenue sur machine calme (7,8 → 74,9 ms entre 1 024 et 2 048 tokens : la matrice de 64 Mio sort des caches, effet physique, pas la charge). Tolérance 1,5–2,5 → 1,5–3,0 (`chB3_code2.py`, commentaire), message de succès qui explique le dépassement de 2, `05_solutions.md` (fourchette 1,8–2,6 et la raison du cache).
- **`challenge_report(unit="%")`** : l'écart s'écrit en points (« écart 2,6 points », « 0,5 point ») ; `src/wb/nbtools.py`, docstring, `test_challenge_report_diagnoses_a_failed_challenge` (deux assertions). Aucun texte d'apprenant ne citait l'ancien libellé.
- **`wb.widgets.explore`** : un tuple de trois nombres est toujours (lo, hi, step) ; dit dans la docstring du module et celle d'`explore`, et dans `docs/VISUELS.md` (Spécifications), avec l'exemple de la liste pour un choix.
- **CP6 corrigé** (`checkpoints/partie_6/03_examen_corrige.md`) : remédiation de CP6.9 27.19 (facultatif) → 27.18 (loss saturante ou non : le label de G, la lettre G de la question) dans le texte et le tableau ; 28.18 reste (au parcours). `cp6.json` ne cite ni 27.19, 27.21 ni 28.16-28.29.
- **`syllabus.rapide_sections`** : non corrigé ici (pas local : la correction `and not is_optional(ex)` retire une section ⏩ dans trois chapitres, 5 (§5.1), 11 (§11.4) et 28 (§28.4.2), et demande `syllabus.py build` + les ⏩ de trois fiches) → **reporté en V8** (ligne A0-44, bilan des `optional`).
- **B6, les trois jauges** : fiche (§206.9 « essaie de les mettre toutes au vert, en sélectionnant encore »), commentaire de la cellule et question du notebook (« Si oui, que valent alors les TPR… ») disent la même chose : aucune ne prétend que c'est impossible ; rien à corriger.
- **AMÉLIORATIONS §5** : ligne A6-60/A6-61 réécrite (« faits en V7 » : A6-60 par B6, A6-61 par B7).
- **Suivi git** : `data/precomputed/*` versionnés (le plus gros : `ch28/transfer.npz`, 1,03 Mo ; B5 1 000 ko en quatre fichiers) ; `ddpm_ddim.png`, `variance_baseline.png` et `galerie_animee_rapide.gif` ne sont plus suivis.
- **« le livre » hors annexe** dans les 02/04/05 des treize chapitres : deux restes dans `b6_explicabilite/05_solutions.md` (B6.23 et B6.24 : « le livre et beaucoup de cours », « un exemple du livre au ch. 2 »), retirés.
- **B3 §203.2, ✋ « que regarde dort ? »** : « chat » est à cinq pas de « dort » (quatre mots entre eux) ; la réponse disait « quatre pas » pour le RNN : corrigé.
- **✋ re-résolus** (126 encadrés des treize fiches, calculs refaits) : tous justes ; deux retouches : B3 (ci-dessus) et B6 §206.9 « La relation qui suit le chiffre » → « La relation qui suit en donne la valeur ». Remarque : ch. 29 §29.8 et B7 ont le même ✋ SHA-256 (« ≈ 60 chiffres changent ») ; laissé (rappel à trois chapitres d'écart dans l'ordre 2026).
- **Chaîne B3** : `build_chB3.py` (PYTHONPATH avec `solutions`), 05 `--inplace` : ✅ 370 s (cellule la plus lente 151 s, pic mémoire 2,6 Go), B3.27 ✅ avec une pente MATH de 2,35 ; `build_answers.py` : aucune réponse changée.
- **Tests** : `syllabus.py check` 0 problème ; `build_answers.py --check` et `export_flashcards.py --check` verts ; `pytest tests/infra` 1339 verts ; `pytest --impl=ref` sur tout `tests/` : 6327 verts.
- **AMÉLIORATIONS §3 V7** : ligne « conv. » cochée, avec une note de relecture (A6-64 compris : il n'a pas de ligne à lui) ; A6-20 était déjà coché.
- **`predicted`** (signalé par B8) : la piste d'une prédiction ratée ne répète plus « (tu as prédit « 0 ») » quand la ligne l'a déjà dit ; `src/wb/nbtools.py` + `test_predicted_does_not_repeat_the_prediction`. Aucun 05 exécuté ne montrait l'ancien texte.

## Vérifié sans correction
- Renvois : `annexes/figures/trois_facons_de_generer.png` cité par 25, 27, B5 et `annexes/quel_modele_quand.md` ; `vignette_debruiteur_diffusion.png` du ch. 25 cité par B5 ; `checklist_dataset.png` citée par le README du projet final (PF.3). Les trois fichiers existent.
- Lignes « Dans l'ordre 2026 » des treize fiches : chaînées CP5 → 29 → B1 → B7 → B2 → B3 → B4 → 25 → 27 → B5 → 26 → B8 → B6 → 28 → CP6, cohérentes avec les 🎯. **Pour V8** : B6 et le ch. 28 se coupent (28-A, les hooks, avant B6, puis l'atelier après) parce que B6 requiert 28.11-28.13 : `ORDER_2026` devra placer 28 avant B6 (ou ses exercices 28.11-28.13), sinon `check` refusera le `requires` de B6.
- 🔁 reciblés (29.R1/R2, B3.R2, B5.R3, B8.R1 ; 23.R3 l'était en V6) : énoncé, indices, solutions, 06 et réponses enregistrées cohérents (25 sous-réponses passées par `wb.check`) ; les sections citées par les indices existent (§24.3.3, §24.4.6, §12.2, §12.4, §12.10).
- GIF : 23 nouveaux, tous avec PNG jumeau et légende à verbe d'observation (« Regarde », « Suis », « Compare ») et lien « version fixe » ; deux au-dessus de la cible de 400 ko et sous le plafond, justifiés par leurs rapports (`anim_transfert_style` 472 ko, `anim_bruiter_debruiter` 425 ko). Relus : `anim_gan_1d` (la loss 2 ln 2 qu'il montre est enseignée par la fiche et ✏️ 27.4 avant 🔮 27.13 c), `anim_trajectoires`, `anim_attention`, cartes image `anki_trajectoires`, `anki_goodhart`, `anki_saturation` (B4) : pas de réponse visible, pas de fuite vers un 🔮.
- PNG sans légende « À regarder » en B7 (`integration_continue`, `latences`, `psi`, `ks`) et B8 (`surestimation`) : figures non touchées par V7 (pas de passe rétroactive, §2.7).
- Sections des fiches contre `chXX.json` : toutes les `ref` présentes ; annexe Glassner (correspondance, errata) dans les cinq fiches à livre ; jargon de fabrication : aucun.

## Reporté (V8)
- `syllabus.rapide_sections` compte les facultatifs (5 §5.1, 11 §11.4, 28 §28.4.2).
- `ORDER_2026` : B6 après 28-A (ci-dessus).
- CP6 réécrit (A6-55) : la remédiation de CP6.5 garde 28.18 (au parcours).

## Ligne proposée pour le §22
| 2026-11-29 | **Vérification de V7 (VR)** : 126 ✋ re-résolus (deux retouches : B3 « cinq pas », B6) ; « le livre » retiré de deux solutions de B6 ; 🔁 reciblés vérifiés par `wb.check` ; CP6.9 remédie par 27.18 au lieu de 27.19 (facultatif) ; B3.27 accepte une pente MATH de 1,5 à 3 (à 2 048 tokens la matrice de 64 Mio sort des caches : 2,35 à 2,59 mesurés sur machine calme) ; `challenge_report(unit="%")` écrit l'écart en points ; `predicted` ne répète plus la prédiction ; `wb.widgets` : un tuple de trois nombres est toujours (lo, hi, step) (docstrings, VISUELS) ; AMÉLIORATIONS : « conv. » coché, A6-60/A6-61 faits. **Règle** : une vérification fondée sur une mesure de temps encadre l'effet physique attendu (caches, coûts fixes), pas seulement le bruit de la machine. Reportés en V8 : `rapide_sections` et les facultatifs, B6 après 28-A dans `ORDER_2026`. | rapport `docs/audit_s80/rapports/V7/VR.md`. |

## Constats de l'apprenant simulé (VL) appliqués à mon départ
`docs/audit_s80/rapports/V7/VL.md` était encore en cours d'écriture ; appliqués (fiches seules, aucune reconstruction) :
- B1 §201.4 : le dégel progressif « un groupe de plus par epoch » contredisait `planning_lr.png` (toutes les deux epochs) → « à intervalles réguliers (une epoch dans ULMFiT, deux dans la figure) ».
- B1 `anim_oubli` : la légende dit que la version fixe est la dernière image, où la classe est sortie du top-5 (19ᵉ).
- Ch. 29 `anim_fuite_temps` : « les flèches rouges » n'existent pas dans le PNG fixe → « chaque croix (une prédiction) collée à ses voisins des deux côtés ».
Non appliqués (demandent une reconstruction de notebook ou une décision ; à reprendre quand le rapport VL sera complet) : 29.7b et B7.22e (messages `mistakes` à écrire), 29.15 (somme factice acceptée), 🎉 gratuit de B7.9, diagnostic de la porte de validation de B1.28, titres de panneaux statiques qui montrent un nom de variable (`part_rare = 0,05`, `images_par_classe = 10`, `batch = 32`), tableau d'en-tête de B7 (partie 0 en tête), flashcard B7 « 0,95⁵ », B1 widget « gain du pré-entraînement » (fine-tuning) contre 🔮 B1.20 (linear probe).

## Deuxième passe : le rapport complet de l'apprenant (VL), sur demande du coordinateur (en cours)
