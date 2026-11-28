# Session 80, INFRA : infrastructure des visuels pédagogiques

## Ce qui a été fait

| Fichier | Rôle |
|---|---|
| `src/wb/anim.py` (nouveau) | `gif(path, draw, frames, fps=6, hold_last=1.5, size=(640, 400), setup=None, colors=128, webp=False)` : rend `draw(ax, t)` image par image (Agg, style `wb.plot`, taille en pixels fixe, jamais `bbox tight`), quantise toutes les images sur **une palette partagée** (pas de scintillement, déterministe), écrit le GIF (boucle, dernière image tenue) et le **PNG de la dernière image** à côté ; `gif_from_figures`, `inspect`, `GifInfo`. Garde-fous : largeur ≤ 720 px, 2 à 60 images (⚠️ hors de 8-24 et de 3-8 s), plafond 1 Mo (refus, fichier effacé), ⚠️ au-delà de 400 ko. WebP animé en option quand Pillow le sait (le cas ici : `features.check("webp")`). |
| `src/wb/widgets.py` (nouveau) | `explore`, `slider_plot`, `compare`, `stepper`, `static_grid`, `is_interactive`, `STATIC`. Repli automatique en grille statique (4 valeurs, un seul paramètre varie) quand : ipywidgets absent (ℹ️ une fois), pas de noyau Jupyter (script, pytest, moteur `inprocess`), `WB_STATIC_WIDGETS=1`, `static=True` ou `wbw.STATIC = True`. Valeurs de départ = défauts de la fonction ; curseur log automatique si `hi/lo ≥ 100`. |
| `src/wb/__init__.py` | expose `wb.anim` et `wb.widgets` (imports légers : numpy seulement). |
| `tools/run_all_notebooks.py` | pose `WB_STATIC_WIDGETS=1` (setdefault) : les solutions exécutées gardent les grilles, aucune vue de widget, aucune sortie stderr (vérifié par test avec les deux moteurs). |
| `docs/VISUELS.md` (nouveau) | la charte : palette (vérification daltonisme : simulation de Machado 2009 + ΔE CIELAB ; les 4 premières couleurs restent séparées, ΔE ≥ 22, dans les trois dichromaties ; à partir de la 5ᵉ, paires à ΔE ≈ 13 → **4 couleurs max** dans une animation, jamais la couleur seule), tailles, polices, emplacement des fichiers, gabarit de référence dans une fiche (alt + légende « Regarde… » + « (version fixe) »), 8 règles d'une bonne animation, règles des widgets, section Colab, « ce qui ne marche pas », commandes de vérification. |
| `tools/chapters/figures_demo_visuels.py` (nouveau) → `docs/visuels_demo/` | (a) `anim_descente_lr.gif/.png` : descente sur L = w², 3 learning rates côte à côte, 16 images, 720×320, 6,0 s, 183 ko ; (b) `anim_convolution.gif/.png` : noyau 3×3 sur image 6×6, carte 4×4 qui se remplit, produit écrit sous les panneaux, 16 images, 720×300, 6,0 s, 186 ko ; (c) `demo_widgets.ipynb` construit avec `nbbuild` (`setup_cell("demo")`), exécuté par `run_all_notebooks.py --inplace` : 3 grilles statiques enregistrées, « Mode interactif : False ». Les deux GIF et les PNG ont été relus (outil Read) ; la convolution est vérifiée contre `torch.nn.functional.conv2d`. |
| `tests/infra/test_wb_anim.py` (8 tests) | déterminisme (deux exécutions, mêmes octets GIF et PNG), dimensions, durée, boucle, refus (largeur, nb d'images, extension, poids), avertissements, WebP, **démonstrations à jour et reproductibles** (le script relancé dans un tmp donne les octets commis). |
| `tests/infra/test_wb_widgets.py` (15 tests) | détection (hors noyau ; ipywidgets simulé absent dans un noyau ; `WB_STATIC_WIDGETS` ; `STATIC`), spécifications et grilles, `vary`/`grid`, fonction sans `ax`, `compare`, `stepper` (frise, bornes), chemin interactif avec de vrais ipywidgets (types des contrôles, redessin à chaque changement, boutons), notebook de démo sans erreur ni stderr ni vue de widget, `run_all_notebooks` en moteur `inprocess` sur la démo → code 0 et 3 images. |
| `tests/infra/test_repo_structure.py` | nouveau test : toute image référencée par un Markdown (hors blocs de code, hors `depart/` des kits) existe ; tout GIF a son PNG jumeau et le Markdown le lie ; `docs/visuels_demo/*.ipynb` entre dans les notebooks contrôlés (cellule de setup standard, pas de magie, pas d'erreur enregistrée). |
| `requirements.txt`, `pyproject.toml` (extra `dev`), `00_setup/check_env.py`, `docs/BIBLE.md` §21 | `ipywidgets==8.1.9` (installé dans `/root/venv313`, `uv pip check` sans conflit). Colab : 7.7.1 (`pip-freeze.txt` de `googlecolab/backend-info`), mêmes contrôles ; **non figé sur la version de Colab** car 7.x exige `widgetsnbextension~=3.6` et le vieux `notebook`, incompatibles avec JupyterLab 4.5.4 ; rien n'est installé sur Colab. `check_env.py` : ligne non bloquante (⚠️ si absent). |
| `tools/repo_stats.py`, `README.md` | `docs/` exclu du compte des notebooks (la démo n'est pas un notebook du cours) ; bloc « En chiffres » régénéré (876 tests infra). |

**Colab, ligne de setup** : aucune à ajouter. Les contrôles de base d'ipywidgets (curseurs, boutons, cases, `Output`, `HBox`/`VBox`) fonctionnent nativement ; `output.enable_custom_widget_manager()` ne concerne que les widgets tiers (ipympl, plotly FigureWidget…), que le workbook n'utilise pas. Documenté dans `VISUELS.md` §5 et la docstring de `widgets.py`.

**Vérifications finales** : `pytest tests/infra` → 859 passés, 16 ignorés (puis 87 passés sur les deux fichiers touchés après la mise à jour du README) ; `check_env.py` → 36 OK, 1 avertissement, 0 problème ; `syllabus.py check` → 0 problème ; ruff F propre sur les nouveaux fichiers. Rien de commité, rien dans `mon_travail/`, aucun chapitre touché.

## Mode d'emploi pour les agents qui écriront les visuels (20 lignes)

1. Lis `docs/VISUELS.md` (10 min) et regarde les trois modèles de `docs/visuels_demo/`.
2. Une **animation** va dans `tools/chapters/figures_chXX.py`, à côté des figures fixes : `from wb import anim`.
3. Écris `draw(ax, t)` (ou `draw(axes, t)` avec `setup(fig)` qui crée les panneaux) ; `t` = 0 … frames − 1.
4. Dans `draw`, **tout est redessiné** à chaque image ; pose `set_xlim`/`set_ylim` à la main (repère fixe).
5. Appelle `anim.gif(OUT / "anim_<sujet>.gif", draw, frames=16, fps=4, hold_last=2.0, size=(720, 320), setup=setup)`.
6. Lis la ligne affichée (images, taille, durée, poids) ; vise 12-16 images, 4-6 s, < 400 ko ; ⚠️ = corrige.
7. Relis le PNG jumeau (outil Read) : la dernière image doit se suffire (titre, compteur, verdict).
8. Relance le script deux fois et compare `sha256sum` : mêmes octets (pas d'aléa sans graine, pas d'horloge).
9. Dans la fiche : `![alt qui décrit tout](figures/anim_<sujet>.gif)` puis `*Regarde … — [version fixe](figures/anim_<sujet>.png)*`.
10. Au plus 4 couleurs, les 4 premières de `wb.plot.CATEGORICAL`, jamais la couleur seule ; nombres en français (`fr()`).
11. Une **manipulation** va dans une cellule de notebook : `from wb import widgets as wbw`.
12. Écris `draw(ax, T=1.0)` : dessine sur l'axe reçu, ne crée pas de figure, défauts = valeurs de départ parlantes, axes fixes.
13. `wbw.explore(draw, T=(0.1, 10.0))` (curseur ; log automatique si hi/lo ≥ 100), `wbw.compare(draw, {"T": 0.5}, {"T": 3}, labels=(…), T=(…))`, `wbw.stepper(draw_step, n_steps=12)` avec `draw_step(ax, i)` qui ne dépend que de `i`.
14. Termine la cellule par `plt.show()` ; le Markdown au-dessus dit quoi regarder en une phrase.
15. Un seul paramètre varie dans la grille (`vary=`, `grid={"T": [...]}` pour choisir les valeurs) ; 2 curseurs maximum par cellule.
16. Teste le repli : `python tools/run_all_notebooks.py <notebook>` (pose `WB_STATIC_WIDGETS=1`) ou `wbw.STATIC = True` ; le notebook de solutions s'enregistre avec `--inplace` : ce sont ces grilles que montre GitHub.
17. Pas de `%matplotlib widget`, pas de `FuncAnimation` en direct, pas de `time.sleep`, pas de HTML/JS dans une fiche, pas de vidéo.
18. Vérifie : `pytest -q tests/infra/test_wb_anim.py tests/infra/test_wb_widgets.py tests/infra/test_repo_structure.py` (images existantes, PNG jumeau lié).
19. Si tu ajoutes une brique à `wb.anim` ou `wb.widgets`, son test va dans `tests/infra/test_wb_anim.py` / `test_wb_widgets.py` (BIBLE §22, R3 B).
20. Ne touche pas aux GIF à la main (Pillow les réécrit depuis le script) ; un GIF publié se régénère par son script, jamais par retouche.

## Lignes à reporter

**BIBLE §22** :

`| 2026-11-28 | **Infrastructure des visuels pédagogiques (session 80)** : `wb.anim.gif` (GIF déterministe à palette partagée, taille en pixels fixe, boucle, dernière image tenue, PNG jumeau de la dernière image, WebP en option ; 8-24 images, 3-8 s, ≤ 720 px, cible 400 ko, plafond 1 Mo refusé) et `wb.widgets` (`explore`, `slider_plot`, `compare`, `stepper` sur ipywidgets, repli automatique en grille statique de 4 valeurs sans ipywidgets, hors d'un noyau ou sous `WB_STATIC_WIDGETS=1`, que pose `run_all_notebooks.py`) ; charte `docs/VISUELS.md` (4 couleurs au plus dans une animation : au-delà de la 4ᵉ, des paires de la palette tombent à ΔE ≈ 13 en deutéranopie ; une image par mécanisme, un repère fixe, une légende « Regarde… » et un lien « version fixe » obligatoire, vérifié par test) ; modèles `docs/visuels_demo/` ; `ipywidgets==8.1.9` en local (Colab : 7.7.1, mêmes contrôles ; la 7.x ne cohabite pas avec JupyterLab 4.5), aucune ligne de setup à ajouter sur Colab (les contrôles de base n'exigent pas `enable_custom_widget_manager`). | GitHub n'affiche ni HTML interactif ni vues de widgets : ce qui se voit dans une fiche ou un notebook enregistré est un GIF/PNG ou la grille du repli ; deux exécutions doivent donner les mêmes octets. |`

**suivi/PROGRESS.md** :

`| 2026-11-28 | Session 80 : infrastructure des visuels (`wb.anim`, `wb.widgets`, `docs/VISUELS.md`, modèles `docs/visuels_demo/`, 23 tests infra + test des images référencées, `ipywidgets==8.1.9`) ; aucun chapitre modifié : les agents suivants ajoutent les animations et manipulations décidées par les auditeurs, en suivant le mode d'emploi de la charte. |`

## Points d'attention pour la suite

- `test_demo_animations_are_up_to_date_and_reproducible` relance le script de démo (~10 s) : toute retouche du style `wb.plot` ou une montée de version de matplotlib/Pillow (figées, §21) changera les octets → relancer `figures_demo_visuels.py`. Même logique à prévoir pour les GIF des chapitres (leur script est la source).
- Les valeurs de la grille log (`0,1 · 0,464 · 2,15 · 10`) sont réparties géométriquement ; passer `grid={"T": [0.1, 0.5, 2, 10]}` pour des valeurs rondes.
- Sur Colab avec ipywidgets 7.7.1 l'API utilisée (sliders, `FloatLogSlider`, `SelectionSlider`, `Dropdown`, `Checkbox(indent=False)`, `Button`, `Output`, `Layout`) existe ; non testé sur un vrai Colab (pas d'accès ici), testé avec 8.1.9 en local, chemin interactif couvert par test sans frontal.
