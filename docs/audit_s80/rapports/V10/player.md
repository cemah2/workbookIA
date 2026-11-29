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
