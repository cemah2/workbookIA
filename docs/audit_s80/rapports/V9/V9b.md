# V9b — posters A4 par partie (A0-34), dérive du GIF Goodhart, grilles statiques

*Rapport tenu au fur et à mesure (en cours).*

## Fait

### 1. `anim_goodhart.gif` (B8)
- Cause : le chariot était bien placé à |x| moyen, mais sur la piste entière [−2,4 ; 2,4] dans un panneau de ≈ 220 px,
  et |x| ne va que de 0,27 à 1,09 m (0,63 à 1,09 après les premières images) : ≈ 17 px de course, invisible à l'œil.
- Correction (`tools/chapters/anim_chB8.py`, `cart()` et l'appel dans `anim_goodhart()`) : demi-piste zoomée
  [0 ; 2,4] (on trace |x|), repères « centre » et « bord 2,4 m », **traînée** des positions passées en tirets qui
  s'estompent sous la piste (VISUELS §4.6), flèche du centre au chariot. La bande verte (|x| < 0,5) reste entière.
- Régénéré deux fois (seul `anim_goodhart()`, pas les autres GIF de B8) : mêmes octets ; GIF 17 images, 720×320,
  6,8 s, 157 ko. PNG jumeau relu, image intermédiaire relue (|x| = 0,66 : le chariot a nettement bougé). Légendes de
  la fiche et de la synthèse inchangées (« le chariot dérive vers le bord », « quitte la bande verte ») : désormais
  vraies à l'œil. Aucun autre changement à B8.

### 2. Posters A4 (A0-34)
- `tools/build_posters.py` (nouveau) : `python tools/build_posters.py [N…] [--check]` écrit
  `annexes/posters/partie_N.svg` (vectoriel, texte en tracés, images intégrées à 200 dpi, ≈ 550-660 ko) et
  `partie_N.png` (A4 à 150 dpi, 1240×1753, ≈ 375-465 ko) pour N = 1..6.
  - formules : 12 à 14 lignes par partie de la table « Fiche d'une page » de la synthèse, choisies **par nom de
    notion** dans `POSTERS` (le build échoue si un nom disparaît) ; mathtext de matplotlib, avec une table
    `MATHTEXT` pour ce qu'il ne connaît pas (`\lVert`, `\lvert`, `\ge`, `\le`, `\big(`, `\bmod`, `\underbrace`,
    `\frac14`, `w \mathrel{+}= …` → `w ← w + …`) ; une formule trop large passe à la ligne à ses « ; » puis à ses
    virgules hors maths, la taille descend de 10 à 7,5 pt pour tenir ;
  - cinq schémas par partie, PNG existants de `chapitres/*/figures/` (dont le PNG jumeau de `anim_noyau_glisse`),
    jamais une carte `anki_*` ;
  - fonctions `mylearn` des contrats des chapitres de `cpN.json` (+ B5 et B8 pour la partie VI, ordre 2026, déduits
    de la colonne « Ch. » de la table) ; signature courte = paramètres obligatoires, « … » s'il y en a d'autres ;
    `f` et `f_derivative` sur une ligne ; une ligne trop longue perd ses derniers paramètres au profit de « … » ;
  - ligne des chapitres (titres courts des contrats), titre de la partie (celui du checkpoint, taille ajustée).
  - Charte : `wb.plot.set_style()`, encre, gris, accent bleu `CATEGORICAL[0]`, DejaVu Sans ; page A4 entière
    (`savefig.bbox = None`, sinon le « tight » de `wb.plot` recadre). Déterministe : `svg.hashsalt`, pas de date ni
    de logiciel dans les métadonnées ; deux exécutions → mêmes octets (`--check` vert, et le test).
- Les six PNG relus en entier : rien de tronqué ; titres longs (V, VI) réduits pour tenir sur une ligne.
- `annexes/posters/README.md` : quand l'imprimer (avant le checkpoint, après la révision ; pendant la partie
  suivante ; le réciter avant de le remplacer), comment (SVG à 100 %, PNG pour l'écran), tableau des six, ce qu'il
  y a dessus, aperçu de la partie I.
- Cité par : `README.md` (tableau des annexes, arborescence, tableau des outils), chaque `05_synthese.md` (un
  paragraphe « **Le poster de la partie** » juste avant « Ensuite : l'examen blanc »), `docs/METHODE.md` §4 (une
  puce « La semaine d'un checkpoint »).
- Test infra `tests/infra/test_posters.py` (11 tests) : les six posters existent et se régénèrent à l'identique,
  30 images existantes, PNG de `chapitres/*/figures/`, aucune `anki_*`, 10-15 formules trouvées dans les synthèses,
  liens des synthèses et des README, signature courte, réécriture mathtext (chaque cas est parsé par matplotlib).

## Choix
- Sélection des formules à la main (par nom) plutôt qu'une règle automatique : les plus courtes et les plus
  réutilisées ; écartées : « Layer norm » (IV, formule en mots), « Comparer deux réglages » (V, idem), les très
  longues (Adam, batchnorm, LSTM, GRU) qui ne tiennent pas dans la colonne.
- La colonne « ce qu'il faut savoir dire » n'est pas reprise (place, et c'est l'exercice de récitation).
- PNG à 150 dpi (le SVG est la version d'impression) ; texte des schémas petit à l'impression (≈ 4 pt) : ce sont des
  repères visuels de figures déjà vues, la légende dit le chapitre.

## Écarts pour PROGRESS
- Nouveaux fichiers : `tools/build_posters.py`, `annexes/posters/` (README + 6 SVG + 6 PNG),
  `tests/infra/test_posters.py`.

## Constat hors périmètre
- `tests/infra/test_terminology.py::…[dataset]` échoue sur `checkpoints/partie_2/05_synthese.md:88`
  (« **9 · Beaucoup de jeux de données : biais et variance** », film de la partie, travail en cours de V9a) :
  « dataset » attendu. Non touché.

## Reste à faire
(voir la section 3 ci-dessous une fois les grilles relancées)

## Ligne proposée pour le §22
- Posters A4 des parties (A0-34) : `tools/build_posters.py` les génère des synthèses (formules choisies par nom de
  notion), des contrats `mylearn` et de PNG existants (jamais d'`anki_*`) ; déterministes (`--check`, test infra) ;
  une formule nouvelle ou renommée dans une synthèse se répercute en relançant l'outil. Une animation dont l'objet
  bouge de moins de ≈ 30 px se zoome et prend une traînée (cas `anim_goodhart`).
