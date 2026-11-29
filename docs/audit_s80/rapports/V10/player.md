# V10 · animations contrôlables (lecteur, planche « pas à pas », rythme)

*Rapport tenu au fil de l'eau. Demande de l'utilisateur (2026-11-29) : pouvoir mettre pause, avancer, reculer.*

## Fait

### 1-3. Outil, planche, rythme (`src/wb/anim.py`)
- **Rythme** : `anim.durations(n, fps, hold_last, *, fast=False)` (l'ancien `_durations` en reste un alias) :
  `fps` plafonné à `FPS_CAP = 4` sauf `fast=True`, `HOLD_FIRST = 0,8 s` de plus sur la première image,
  `HOLD_LAST_MIN = 2 s` au moins sur la dernière. `write_gif`, `gif`, `gif_from_figures` prennent `fast=` ;
  défauts passés à `fps=4`, `hold_last=2.0`. `tools/chapters/anim_ch19.py` (qui encode lui-même, avec la
  transparence) appelle `anim.durations(..., fast=fast)` et la course des optimiseurs passe `fast=True` (60 images,
  8 i/s). `wb.plot.episode_gif` (films d'épisode du ch. 26) passe `fast=True` : un film garde son `fps`.
- **Planche** : `anim.contact_sheet(gif, out_png=None, n=8, *, width=1100)` → `<gif>_pas.png` ;
  `contact_sheet_image` (image PIL), `key_frames(N, n)` (réparties, première et dernière incluses),
  `read_frames(path)` (images RGB composées + durées). Grille de 2 ou 4 colonnes (la plus proche de 4:3), chaque
  vignette titrée « image k / N · t = 1,2 s » (la dernière en orange `ROLE["current"]`), style `wb.plot`,
  déterministe, < 400 ko (palette de 256 couleurs au-delà, erreur si encore trop lourde). Appelée par `write_gif`
  (`sheet=False` pour s'en passer) et par le `gif` de `anim_ch19.py`.
- **Lecteur** : `anim.player(path, *, fps=None, title=None, caption=None, loop=True, static=None)` : `Play`
  (lecture / pause, bouton de boucle ↻ ; `repeat` en 8.x, `_repeat` en 7.x) lié par `jslink` à un `IntSlider`,
  ⏮ / ⏭ (bornés), libellé « image 7 / 24 · t = 1,2 s », `ToggleButtons` de vitesse ×0,25 à ×2 (change
  l'intervalle du `Play`), `Image` mise à jour côté noyau (PNG de chaque image précalculés). Intervalle de base :
  la durée médiane des images du GIF (hors première et dernière), ou `1000 / fps`. Repli statique quand
  `wb.widgets.is_interactive()` est faux : en-tête Markdown (titre, nombre d'images, durée, légende, une ligne
  « Planche des images clés : dans Jupyter ou Colab, un lecteur s'affiche ici… ») puis la planche à 760 px,
  128 couleurs (40 à 100 ko par GIF dans un notebook enregistré).
- **`anim.players(chapter)`** : `"21"`, `"0A"`, `"B3"` ou un dossier du dépôt (`"projets/partie_4_mini_framework/solution"`) ;
  sans argument, le chapitre du dossier courant. Un lecteur par GIF `figures/anim_*.gif` **que la fiche montre**
  (`chapter_gifs` : dans l'ordre de la fiche ; `01_fiche.md`, sinon `README.md`), titré d'après le nom de fichier,
  avec la légende « Regarde… » tirée de la fiche (`sheet_caption` : le paragraphe en italique sous l'image, coupé
  avant « — [version fixe] », liens retirés).
- **Tests** (`tests/infra/test_wb_anim.py`, 11 nouveaux) : rythme (plafond, `fast`, tenues, relecture des
  durées d'un GIF écrit), `key_frames`, planche écrite par `gif` (déterministe, < 400 ko, 1 100 px, `sheet=False`),
  colonnes selon la forme, lecteur en repli sans ipywidgets (en-tête + planche, déterministe, < 150 ko), lecteur
  avec le vrai ipywidgets 8.1.9 (⏭, ⏮ borné, ×0,25 → intervalle × 4), `sheet_caption`, `players("21")` (ordre de la
  fiche, légendes, MP4, B7 sans GIF, ID inconnu), GIF de corrigé exclu (`anim_retropropagation_184`). Les deux
  tests existants qui fixaient l'ancien rythme sont mis à jour ; le test de reproductibilité des démonstrations
  compare aussi les `_pas.png`.
- `tests/infra/test_repo_structure.py` : tout GIF montré par un Markdown a son `_pas.png`, et tout lien
  `[pas à pas](…_pas.png)` mène à un fichier qui existe. `tests/infra/test_fiche_conventions.py` (`check_visuals`) :
  le gabarit avec « pas à pas » est accepté, un `_pas.png` lié mais absent est signalé (test sur faux chapitre).

### 3 bis. Régénération des GIF
- 39 scripts relancés un à un sous chien de garde (`figures_ch00a` … `figures_ch17`, `anim_ch18` … `anim_ch28`,
  `figures_ch29`, `figures_chB1`, `figures_chB2`, `anim_chB3` … `anim_chB8`, `figures_demo_visuels`) : tous rc = 0,
  3 à 31 s chacun, pic ≈ 1,3 Go. `git status` : seuls les 74 GIF suivis (durées) et les `_pas.png` ont bougé ;
  **aucune figure fixe n'a changé**.
- Vérification image par image (`read_frames`, sha256 des pixels de toutes les images) avant / après :
  **74 GIF sur 74 ont exactement les mêmes images** ; seules les durées changent. Aucun GIF au-dessus de 1 Mo
  (poids inchangés à quelques octets près). Durées : + 0,8 s (première image), plus le plafond de 4 i/s pour les
  GIF qui allaient plus vite (`anim_droite_tourne` ch. 12, `anim_noyau_glisse` ch. 21, `anim_cartpole` ch. 26 à
  5 i/s) et le minimum de 2 s sur la dernière image (ceux à 1,2-1,9 s). Le plus long : `anim_retropropagation`
  12,7 s (0,9 i/s voulu). ⚠️ hors bornes douces (> 8 s) déjà signalés avant (rythmes lents voulus).
- MP4 (`anim_frontiere`) et MP6 (`galerie_animee`) : écrits par l'exécution de leur notebook ; leur planche est
  faite ici par `contact_sheet` sur le GIF existant (le GIF de MP4 est réécrit au nouveau rythme par l'exécution
  du notebook de solutions de la chaîne) ; MP6 n'est pas relancé (entraînements), son GIF garde l'ancien rythme
  jusqu'à la prochaine exécution (il passera à 4 i/s : `interpolation_gif` demande 7 i/s sans `fast=True`).
  `.gitignore` : `projets/*/solution/figures/*_rapide_pas.png` (planche du GIF du mode rapide, non suivi).

### 4. Fiches
- Script (remplacement exact, idempotent) : après chaque `[version fixe…](x.png)` d'un GIF,
  « · [pas à pas](x_pas.png) · à ton rythme dans le notebook (cellule 🎞️) » ; **118 liens dans 47 fichiers**
  (38 fiches, ch18 `05_solutions.md`, 6 synthèses (« dans le notebook du chapitre »), `docs/VISUELS.md`
  (démos), README de solution de MP4 et MP6). Variantes : la course des optimiseurs (fiche 19, synthèse CP4)
  dit « au ralenti dans le lecteur du notebook (cellule 🎞️) » ; MP6 et le corrigé 18.4 n'ont que « pas à pas »
  (pas de lecteur pour eux) ; B1, dont la légende continue après le lien, reçoit l'ajout en fin de légende.
  `00_setup/JOUR_1.md` ne montre aucun GIF : rien à changer. Gabarit du §3 de `docs/VISUELS.md` mis à jour.
- Budget de mots : l'ajout faisait passer cinq fiches au-dessus de 9 000 mots visibles (0B, 15, 21, B6, B8, de
  3 à 43 mots). `tools/syllabus.py fiche_words` ne compte plus cette navigation (`_ANIM_NAV`) : budget et temps
  de lecture (125 mots/min) inchangés.

### 5. Notebooks
- `tools/nbbuild.py` : `write_notebook` insère, juste après la cellule taguée `setup`, les deux cellules fournies
  (`player_cells`, `with_player_cells`) : un Markdown « ### 🎞️ Les animations de ce chapitre, à ton rythme » de
  trois lignes (à quoi ça sert ; ▶ ⏸ ⏮ ⏭, curseur, vitesse ; la planche sur GitHub) et
  `wb.anim.players("<ID>")`. Règle : les deux notebooks d'un chapitre dont la fiche montre un `anim_*.gif`, et le
  notebook de solutions d'un mini-projet dont le README en montre un (MP4 : `players("projets/partie_4_mini_framework/solution")`) ;
  idempotent. **Aucun builder modifié.** B7 (sans GIF), les checkpoints (leurs GIF sont ceux des chapitres),
  MP6 (`galerie_animee` n'est pas un `anim_`, c'est le produit du notebook) n'ont pas la cellule.

### 6. Colab
- La cellule de setup ne change pas : le lecteur n'emploie que des contrôles de base d'ipywidgets (`Play`,
  `IntSlider`, `Button`, `ToggleButtons`, `Image`, `HTML`, `jslink`), que Colab affiche sans
  `output.enable_custom_widget_manager()` (réservé aux widgets tiers ; constat déjà écrit au §5 de
  `docs/VISUELS.md` en session 80, `00_setup/COLAB.md` n'en parle pas et n'a pas besoin d'en parler). Colab a
  ipywidgets 7.7.1 : la boucle du `Play` y est le trait `_repeat` (8.x : `repeat`), `player` pose celui qui existe ;
  `Play`, `show_repeat`, `interval` et `jslink` existent dans les deux versions. Non testé sur un vrai Colab ici
  (pas de navigateur) : à confirmer d'un clic à la prochaine session Colab (lecture, ⏭, ×0,25).

### 5 bis. La chaîne des notebooks
- 38 chapitres + MP4 : `build_chXX.py` → `run_all_notebooks.py …05_solutions.ipynb --inplace` → `build_answers.py`
  (un à la fois, sous verrou et chien de garde), ≈ 1 h 45 en tout (18 s à 6 min par chapitre, pic ≈ 1,8 Go).
  Tous : build 0, exécution 0 (0 erreur, 0 hors budget), build_answers 0 ; `answers.json` **inchangé** (5 838
  réponses, `--check` vert : aucune bonne réponse n'a bougé, pas de `--accept`).
- Contrôle de dérive (sources des cellules comparées à HEAD) : chaque notebook = HEAD + les 2 cellules en
  position 2-3, rien d'autre (B1 signalé « dérive » à tort : sa version du WIP précédent avait déjà les cellules) ;
  le notebook de départ de MP4 n'a changé que d'identifiants de cellule.
- Incident : les builders des chapitres bonus importent `mylearn_ref` et demandent `solutions` dans le
  `PYTHONPATH` (la consigne V8 le dit) ; premier passage en échec pour B2-B4 (notebooks exécutés sans la cellule,
  restaurés), relancés avec le bon chemin. ch01-ch02 relancés (ils avaient tourné avec une version de `players`
  qui renvoyait une liste, affichée en fin de cellule) : désormais `players` ne renvoie rien.
- Vérifié dans les 39 notebooks de solutions : la cellule 🎞️ a deux sorties par GIF (en-tête Markdown + planche),
  pas de `execute_result`, pas d'erreur. Poids : les 38 `05_solutions.ipynb` passent de 68 à 73 Mo (planches à
  128 couleurs) ; les 74 `_pas.png` (70 de chapitres, 2 démos, MP4, MP6) pèsent 17 Mo au total (≈ 240 ko chacune, toutes < 400 ko).
- « Tout exécuter » à vide d'un 03 sur trois (0A, 2, 5, 8, 11, 14, 17, 20, 23, 26, 29, B3, B6) : 13/13 OK.
- `docs/visuels_demo/demo_widgets.ipynb` réexécuté (réécrit par `figures_demo_visuels.py`).
- `syllabus.py check` : 0 problème ; `pytest tests/infra` : 1 417 réussis, 16 sautés ; `syllabus.py build` :
  aucun fichier généré ne change (0 fiche au-dessus de 9 000 mots, temps de lecture inchangés) ;
  `export_flashcards.py --check` vert. `tests/infra/test_checkpoint_synthese.py` accepte le gabarit « pas à pas »
  dans « le film de la partie ».

## Choix
- Titre d'un lecteur tiré du nom de fichier (consigne) : sans accents (« Predire corriger », « Mur bayes ») ; la
  légende « Regarde… » de la fiche, juste dessous, porte le sens. Un champ de titre explicite reste possible
  (`player(..., title=)`).
- `players` ne montre que les GIF **de la fiche** (pas `anim_retropropagation_184`, corrigé de 18.4 qui aurait
  été montré en tête du notebook d'exercices ; pas `anim_cartpole`, déjà affiché à sa place dans le notebook du
  ch. 26).
- Planche du notebook plus légère que celle du fichier (760 px, 128 couleurs) pour ne pas alourdir les notebooks
  enregistrés.
- Cellule ajoutée dans `nbbuild.write_notebook`, pas dans `chapter_kit` : c'est le seul point par lequel passent
  tous les builders (chapitres et mini-projets).

## Écarts (pour PROGRESS)
- Aucun exercice, ID, stub ou réponse touché. Deux cellules fournies de plus en tête des notebooks de 38
  chapitres et de la solution de MP4.
- `fiche_words` ne compte plus la navigation « pas à pas » (sinon cinq fiches passaient au-dessus de 9 000 mots).
- MP6 non relancé : `galerie_animee.gif` garde son ancien rythme jusqu'à sa prochaine exécution.

## Reste à faire
- Confirmer le lecteur sur un vrai Colab (ipywidgets 7.7.1, `_repeat`).
- MP6 : décider si `interpolation_gif` (7 i/s, mouvement continu) doit passer `fast=True` ; à défaut il sera
  ralenti à 4 i/s (≈ 6 s) à la prochaine exécution, et son docstring « about 3 s » devra suivre.

## Ligne proposée pour le §22 de la BIBLE
| 2026-11-29 | **Animations à ton rythme (V10, demande de l'apprenant)** : `wb.anim` impose le rythme (4 i/s au plus sauf `fast=True` explicite, première image + 0,8 s, dernière ≥ 2 s ; course des optimiseurs et films d'épisode en `fast`), écrit la planche `anim_<sujet>_pas.png` (8 images clés numérotées, temps d'apparition) à côté de chaque GIF, et fournit `player` / `players("ID")` (▶ ⏸, ⏮ ⏭, curseur, vitesse ×0,25-×2, boucle ; repli : la planche). Les fiches et synthèses lient « · [pas à pas](…_pas.png) · à ton rythme dans le notebook (cellule 🎞️) », navigation non comptée dans les 9 000 mots ; `nbbuild.write_notebook` ajoute la cellule 🎞️ après le setup des deux notebooks de tout chapitre dont la fiche montre un GIF (et de la solution de MP4), sans toucher aux builders ; `players` ne montre que les GIF de la fiche (jamais celui d'un corrigé). 74 GIF régénérés, images identiques pixel pour pixel. Charte : `docs/VISUELS.md` §4 bis. |

## Entrée PROGRESS proposée
- **V10 (session 80) : animations contrôlables.** Lecteur `wb.anim.player` / `players` dans une cellule 🎞️ en tête
  des notebooks des 38 chapitres à GIF et de MP4 ; planche « pas à pas » `_pas.png` pour les 70 GIF de chapitres,
  les 2 démos, MP4 et MP6 ; rythme plafonné à 4 i/s, première image tenue 0,8 s, dernière ≥ 2 s ; 118 liens
  « pas à pas » dans 47 Markdown ; 39 notebooks de solutions réexécutés, `answers.json` inchangé ; tests infra verts.
