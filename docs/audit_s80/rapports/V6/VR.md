# V6 — relecture (VR)

Journal tenu au fil de l'eau (survit à un redémarrage).

## Constats et corrections
- Environnement : le venv `/root/venv313` avait disparu au redémarrage ; recréé selon CLAUDE.md. `test_fiche_conventions.py` : 228 verts.
- Figures orphelines (plus citées nulle part, remplacées par les GIF) : `champ_recepteur.png`, `transposee.png` (ch. 21), `gradient.png`, `lstm.png` (ch. 22), `remodeler.png` (ch. 23) : fonctions retirées de `figures_ch21/22/23.py` (docstrings ajustées), fichiers supprimés.
- `stride_pooling.png` : la copie du ch. 24 (« gardée pour mémoire ») et sa fonction dans `figures_ch24.py` supprimées ; seule la figure du ch. 21 reste, liée par le ch. 24 (§24.4).
- `decoding_explorer` du ch. 22 (modèle de caractères) disait « mots triés », « 6 mot(s) retenu(s) », « tirages du mot suivant » : nouveau paramètre `unit=` de `wb.widgets.decoding_explorer` (défaut « mot », test `test_decoding_explorer_names_its_unit`), `unit="caractère"` dans `widgets_ch22.py`.
- Manipulation patience / `min_delta` (ch. 23, après 23.27) : graduations 0,28…0,40 par pas de 0,02 (avant : 0,33 / 0,38 arrondis de 0,325 / 0,375) ; le repli statique ne montrait que la patience alors que la consigne fait aussi pousser `min_delta` : seconde grille (quatre `min_delta` à patience 3), Markdown ajusté.
- `annexes/erreurs_frequentes.md` : renvoi §24.5.4 (section fondue) → §24.5.3.
- CP5, `03_examen_corrige.md` : le barème récapitulatif reçoit la colonne « Relis dans les fiches » (règle V5, sections renumérotées des ch. 21-24) ; 24.13, devenu facultatif, retiré de la remédiation de CP5.6 (hors sujet : early stopping) et suffixé « (facultatif) » en CP5.7.
- README : `annexes/keras_vers_pytorch.md` ajoutée au tableau des annexes et à l'arborescence.
- Fiches 21 (🕰️ « de mnist_cnn.py à PyTorch ») et 22 (🕰️ « l'ordre des axes ») : lien vers `annexes/keras_vers_pytorch.md`, là où le texte parle de Keras (les 🕰️ restent sous 120 mots).
- Ch. 23 : deux « MLP du livre » restaient dans `04_indices.md` (23.29) et `05_solutions.md` (23.24) → « MLP de référence ».
- Ch. 24, énoncé de 📦 24.24 (notebook) : « une recette, adaptée de celle du livre » → « une recette » (`build_ch24.py`).
- Flashcards : la carte image du ch. 24 montrait `anim_sorties_lstm.png`, dont l'image écrit la réponse (« output : (N, T, 2H) », « h_n et c_n : (2L, N, H) ») → nouvelle `anki_sorties_lstm.png` (`anim_ch24.anki_lstm_outputs`, formes remplacées par « ? ») ; ch. 22 et 24 n'avaient que 2 et 3 cartes image (A5-46 : 4 à 6 par chapitre) : ch. 22 + `anki_deroule.png` (« l'état ou les poids ? ») et `anki_gradient.png` (« lequel est le LSTM ? »), deux cartes texte converties, 18 cartes inchangé ; ch. 24 + `anki_recherche.png` (grille ou hasard, carte texte convertie) : 4 cartes image, 18 cartes.
- Ch. 21, `05_solutions.md` (21.32) : « la session 80 (V6) est passée à 7 epochs » (jargon de fabrication) → « la solution s'arrête à 7 epochs ».
  Test : `WORKSHOP_JARGON` reconnaît aussi « session NN » (`test_fiche_conventions.py`).
- Tiers core / robust : un apprenant qui passe le cœur voyait encore une ligne ❌ par test de robustesse raté (sous un verdict 🔸 « facultative ») ; `run_pytest_group(tiers=…)` marque désormais 🔸 chaque échec d'un niveau facultatif (`_fail_mark`, `src/wb/nbtools.py`), test `test_run_pytest_group_tiers_core_then_robust` adapté (aucune ligne ❌).
- Chaîne : 05 du ch. 22 ré-exécuté en 407 s, mais la cellule de 🔨 22.25 (le générateur LSTM) prend 298 s sur ce conteneur (2 cœurs, OMP_NUM_THREADS=2), au-delà des 3 min par cellule (le constructeur mesurait 80-133 s) : à surveiller sur machine calme.
- `docs/AMELIORATIONS.md` §3 V6 : lignes « conv. » et A5-20 cochées (toutes les lignes V6 sont ☑).
- Vérifié sans correction : 23 ✋ recalculés (6 + 5 + 6 + 6), tous justes et placés avant leur réponse ; légendes « Regarde… / À regarder » partout ; 🕰️ du corps ≤ 120 mots ; 🎯 cinq lignes, ID valides ; ⚠️ attendus (A5-12) présents ; renvois §21-24 de tout le dépôt (84) pointent vers des sections existantes (seul §24.5.4 corrigé) ; index des notions à jour ; 11 GIF (≤ 271 ko, 7-12 s, repère fixe, PNG jumeau) relus ; `anim_reshape_permute.gif` (11,8 s, deux séquences sur la même bande mémoire immobile, 0,4 s par image, dernière tenue 3,4 s) : lisible, une seule idée, gardé tel quel (cité sous ce nom par 21, 22, 24) ; 7 grilles de widgets relues ; A5-20 en place (21.32, 22.29, 23.29, 24.31) ; MP5 non touché par V6 (budget inchangé), `requires` de CP5 sans exercice facultatif ; 23.R3 reciblé juste (26, 13, 6, 1 152, True).
