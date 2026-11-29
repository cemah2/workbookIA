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
