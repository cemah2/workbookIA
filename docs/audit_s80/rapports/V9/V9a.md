# V9a — Checkpoints 1 à 4 et détails de révision

## Fait

1. **Révision CP1 : 10 + 10.** `tools/chapters/revision/cp1.json` : 10 questions sur la partie I (rev1, 3, 4, 5, 6, 8, 16, 17, 18, 19 ; chaque chapitre 1 à 6 interrogé) et 10 sur 0A/0B. Cinq questions remplacées, mêmes ID (les ID ne sont jamais réutilisés pour autre chose qu'une révision) :
   - rev2 (variance ddof = 0, doublon de rev14) → 0A §100.2.1, `23 // 5` et `23 % 5` (pièges : arrondi au plus proche, inversion) ;
   - rev7 (gradient de x² + 3y², doublon de rev6) → 0A §100.8.4, forme de `(4, 1) + (3,)` (pièges : `[4, 1]`, `[3, 4]`) ;
   - rev9 (cross-entropy d'une proba 0,5, proche de rev8/rev12) → 0A §100.10.2, `axes[1, 0]` d'un `plt.subplots(2, 3)` compté à partir de 1 ;
   - rev10 (bits d'un code de longueur fixe) → 0B §101.7.1, « au moins un 6 en trois lancers » (complémentaire ; pièges 0,5, (5/6)³, (1/6)³) ;
   - rev11 (deux cartes rouges sans remise, du ch. 2) → 0B §101.7.2, P(A ∪ B) pour A, B indépendants (pièges 0,8 et 0,15).
   Couverture 0A/0B : Python, NumPy (×2), pandas, matplotlib, probabilités de 0B (×3), log, règle de la chaîne. Notebooks régénérés, solutions exécutées, `build_answers.py` : CP1.rev2/7/9/10/11 changées, **acceptées** (`--accept-answer-changes`) parce que ce sont des questions nouvelles ; chaque bonne réponse et chaque erreur prévue vérifiées par `wb.check`. README de CP1 : « la moitié sur les ch. 1 à 6, l'autre sur 0A et 0B ». Test : `test_real_bank_of_cp1_is_valid` exige 10/10 et les sections 100.2, 100.8, 100.9, 100.10, 101.7.
2. **Cartes à trous et films de CP2, CP3, CP4** (`05_synthese.md`, `figures_cpN.py`) :
   - carte à trous rendue depuis la source Mermaid de la synthèse (douze blancs chacune), carte complète repliée dessous (`<details>`), comme CP1. Le code de CP1 est devenu partagé : `figures_cp1.gapped_mermaid(part, filled)` et `render_gapped` ; chaque `figures_cpN.py` a sa table `TROUS` et l'option `trous` (ne dessine que la carte). CP2 : la carte image (`carte_generaliser.png`, qui montrait « un-contre-tous », « early stopping », « XOR »…) passe **après** la carte complète ; CP4 : blancs numérotés dans l'ordre du dessin (l'initialisation est en haut). Images relues.
   - « Le film de la partie », nouvelle section 2 (les suivantes renumérotées, mode d'emploi et index des notions suivent) : CP2 huit GIF (ch. 7 à 11, tous), CP3 six (ch. 12 à 15, tous), CP4 neuf (ch. 16 à 20 ; `anim_cuvette`, `anim_tampons` et `anim_retropropagation_184` laissés de côté). Chaque GIF : texte alternatif repris de la fiche, une légende d'une ligne « Regarde… » adaptée de celle de la fiche, lien « version fixe ». Aucune animation créée. Phrase d'en-tête, mode d'emploi (10 min de film, formules 30 → 25 min, vocabulaire 15 → 10 min) et README de chaque checkpoint mis à jour.
   - **CP1 corrigée au passage** : le blanc (4) « precision » se lisait sur la flèche « precision = Bayes avec la prévalence » ; le blanc porte maintenant sur « recall ». Carte régénérée.
   - Test `tests/infra/test_checkpoint_synthese.py` : carte à trous avant la carte complète repliée (CP1-CP4) ; 10 à 12 blancs numérotés 1..n ; aucun mot d'un blanc lisible ailleurs sur la carte (il a trouvé le défaut de CP1) ; film de CP2 à CP6 : GIF et PNG existants, légende d'une ligne, chaque chapitre des parties II à V présent, mode d'emploi qui le cite.
3. **Détails VL V8** :
   - « Propriétés du code : 0 sur 0 » : le texte n'était pas partagé (une copie par `build_cpN.py`). Une fonction `wb.nbtools.properties_summary(questions, checked, pending_note="")` écrit « pas encore vérifiées (écris le code, puis exécute sa cellule de vérification) » quand rien n'est vérifié ; utilisée par CP1 à CP4 (CP5/CP6 disaient déjà « pas encore écrite : ⏳ », hors périmètre). Test dans `test_wb_nbtools.py` (avec la vérification que les quatre notebooks d'examen l'appellent). Notebooks d'examen de CP1-CP4 régénérés, solutions exécutées (≤ 9 s), `build_answers.py` sans changement, « Tout exécuter » à vide vert.
   - 0A/0B dans les révisions : en-têtes et liens disent « 0B, « Logarithmes : ln, log₂, log₁₀, changement de base » » au lieu de « ch. 0B, §101.2.4 » (`build_revision.is_prelude`, `_prelude_title`) ; `revision_check` / `revision_self` (`_fiche_pointer`) disent « fiche 0A, « … » » ; le bilan de `progress.py` écrit « §101.7.4 (0B) » sans « ch. ». Révisions CP1 et CP2 (qui a une question 0B) régénérées et réexécutées. Tests mis à jour (`test_build_revision.py`, `test_progress_tool.py`).
   - CP3.4 b/e : commentaire du notebook « a string, 'Adélie' or 'Chinstrap' », et le sujet le dit (« dans le notebook, une chaîne : `'Adélie'` ou `'Chinstrap'` »).
   - Légende FGSM de CP5.15 (sujet) : « un chiffre manuscrit de 8 × 8 pixels … (un modèle linéaire, une régression softmax) », et une ligne sous la figure : l'écart de 0,1 se voit sur 64 pixels, dix fois moins suffit sur une photo de 224 × 224. La figure elle-même n'a pas changé.
   - Ancres de PARCOURS : chaque ligne du tableau « Ordre conseillé 2026 » renvoie à la ligne du chapitre dans le parcours complet (`#complet-29`, `#complet-b1`… ; `syllabus.track_anchor`, une ancre `<a id>` avant chaque ligne du parcours complet), la première ligne à `#complet` ; le tableau de bord garde des noms simples. Test dans `test_syllabus.py`. `syllabus.py check` (0 problème, ⚠️ B4.10 seul) puis `build` lancés.

## Vérifications

`build_revision.py N --check` (N = 1..6), `build_answers.py --check`, `mermaid_png.py --check`, `syllabus.py check` et `build`, `build_index.py --check`, `export_flashcards.py --check`, `pytest tests/infra` : **1403 passed, 16 skipped** (un premier passage a trouvé « jeux de données » dans un titre du film de CP2 → « datasets », §5). Notebooks exécutés : `06_revision_solutions` de CP1 et CP2, `03_examen_solutions` de CP1 à CP4 (`--inplace`), puis `build_answers.py` dessus ; « Tout exécuter » à vide de `02_examen_notebook` (CP1-CP4) et `06_revision` (CP1, CP2).

## Écarts pour PROGRESS

Révision CP1 : rev2, rev7, rev9, rev10, rev11 remplacées (0A/0B), réponses acceptées ; synthèses CP2-CP4 : sections renumérotées (film en section 2) ; blanc (4) de la carte à trous de CP1 : « recall » au lieu de « precision ».

## Reste à faire

- CP5 et CP6 n'ont toujours pas de carte à trous (hors périmètre ; le mécanisme `gapped_mermaid` est prêt : une table `TROUS` par fichier).
- CP1 n'a pas de film (non demandé ; ch. 1 à 6 ont des GIF).
- La dérive du chariot de `anim_goodhart.gif` (liste VR) n'était pas dans cette part.

## Ligne proposée pour le §22

| 2026-11-29 | **V9a, checkpoints 1 à 4 et détails de révision** : révision de CP1 à 10 questions sur la partie I et 10 sur 0A/0B (Python, NumPy, pandas, matplotlib, probabilités ; cinq questions remplacées, mêmes ID, réponses acceptées) ; cartes à trous (douze blancs, carte complète repliée) et « film de la partie » (8, 6 et 9 GIF des chapitres, légende « Regarde… ») pour CP2, CP3, CP4 ; `gapped_mermaid` partagé ; `properties_summary` (« pas encore vérifiées » au lieu de « 0 sur 0 ») ; 0A/0B nommés par le titre de la section dans les révisions, plus « §101.x » ; ancres par étape dans le tableau de l'ordre 2026. **Règle** : le mot d'un blanc ne figure nulle part ailleurs sur la carte à trous, flèches comprises (testé : la flèche « precision = Bayes avec la prévalence » révélait le blanc (4) de CP1). | rapport `docs/audit_s80/rapports/V9/V9a.md` |
