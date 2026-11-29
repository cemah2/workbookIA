# V7 — relecture (VR)

État : en cours.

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
