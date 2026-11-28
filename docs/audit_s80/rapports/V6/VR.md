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
