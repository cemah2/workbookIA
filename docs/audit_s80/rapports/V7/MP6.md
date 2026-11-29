# V7 — MP6 (mini-projet de la partie VI) : la galerie animée (A6-56)

## Fait
- **`genbench.evaluate.interpolate`** existait déjà (avec son test `test_interpolate_starts_and_ends_on_the_two_codes`) : je ne l'ai pas modifiée.
- **Nouvelle fonction fournie** `genbench.evaluate.interpolation_gif(path, paths, titles, fps=7)` (docstring « Provided » : `build_mp6.py` la recopie donc telle quelle dans le kit de départ ; exportée par `genbench/__init__.py`). Elle prend les chemins rendus par `interpolate` (2 à 6 chemins de 8 à 16 images) et écrit, avec `wb.anim.gif` (importé dans le corps de la fonction), un GIF en boucle : un panneau par chemin, côte à côte, et sous eux la position t sur le chemin. L'animation fait un aller-retour et s'arrête au milieu (t = 0.50) : c'est ce que montre le PNG jumeau. Elle refuse des longueurs ou un nombre de titres incohérents (ValueError). Les marges sont fixes, sans constrained layout : les panneaux ne bougent pas d'une image à l'autre (le premier rendu les décalait).
- **Test** : `test_interpolation_gif_goes_back_and_forth_and_keeps_a_still_twin` dans `solution/test_genbench.py` (16 images pour 9 pas, PNG de même taille, < 1 Mo, 2 à 8 s, refus) ; 20 tests verts. Le `test_genbench.py` du kit (les tests de l'apprenant) n'a pas changé.
- **Notebook** (`tools/chapters/build_mp6.py`) : énoncé de MP6.6 complété ; la cellule de la galerie écrit `figures/galerie_animee{SUFFIX}.gif` (les 3 paires du VAE en slerp, puis le DCGAN en slerp et en linéaire, 11 pas) et l'affiche ; MP6.7 vérifie que le README montre `figures/galerie_animee.gif` (ou `_rapide.gif`), avec un suffixe calculé pour tout type de fichier, plus seulement `.png` ; une question de plus dans les notes de MP6.6 et une observation dans le corrigé.
- **Budget FAST_MODE** : 05 en mode rapide en 207 s (3,4 min, avant : 3,6 min), sans dépassement, avec un pic mémoire d'environ 2,0 Go ; le GIF se rend en quelques secondes. Le 03 du kit, lancé à vide sur une copie, passe en 3,9 s : MP6.6 attend (⏳) `interpolate`, et MP6.7 attend le GIF.
- **GIF du mode complet** (`solution/figures/galerie_animee.gif`, 332 ko, + `.png`) : la graine 0 réentraînée hors du dépôt (script de scratchpad), avec les mêmes appels que le notebook en `FAST_MODE = False` (VAE β = 1, DCGAN interrompu puis repris). Les historiques sont **identiques** à `results.json` (VAE val_rec 216,27 / KL 17,20 ; DCGAN loss_d des 10 epochs au chiffre près). Le notebook entier en mode complet le régénère.
- **README** : cahier des charges (`projets/partie_6_generatif/README.md` : tableau des modules, livrable 4, étape MP6.6, ligne « Galerie » de la grille) ; README de portfolio de la solution (le GIF sous le résumé, avec sa légende « À regarder… » et le lien vers la version fixe ; `interpolation_gif` dans la méthode ; 20 tests) ; modèle `depart/README.md` (le GIF en tête de « La galerie », avec la consigne : le remonter sous le résumé, et le nom du fichier `_rapide.gif`).
- **Contrat** `cp6.json` : la livrable « figures » cite la galerie animée (remplacement exact). `requires` = `["vae.interpolate_latents"]` seulement : **ni 27.19, ni 27.21, ni 28.B-D** (vérifié, comme les rapports 27 et 28). Le cahier des charges et le notebook de MP6 ne citent aucun exercice du ch. 28 ni 27.19/27.21. `syllabus.py check` : 0 problème.
- `.gitignore` : `projets/*/solution/figures/*_rapide.gif` ajouté (additif). `AMELIORATIONS.md` : A6-56 coché.
- Vérifs : `pytest tests/infra/test_projects.py test_terminology.py test_repo_structure.py test_tools.py test_mistakes_keys.py` : vert ; `pytest projets/partie_6_generatif/solution` : 20 tests verts.

## Visuels
- `projets/partie_6_generatif/solution/figures/galerie_animee.gif` (mode complet, 20 images, 720 × 250 px, 3,6 s, 332 ko) et `galerie_animee.png` (le milieu des chemins). En relisant le PNG : la basket qui monte en bottine, la robe, le pantalon qui devient sac par une forme intermédiaire ; le DCGAN passe d'un pull à un sac, et le slerp et le linéaire sont presque identiques.
- `galerie_animee_rapide.gif` / `.png` (mode rapide, 371 ko) : le panneau linéaire du DCGAN pâlit au milieu du chemin.

## Apprenant sommaire
- Un `interpolate` écrit autrement (slerp à la main en PyTorch, décodage par `sigmoid(model.decode)`) passé à `interpolation_gif` donne un GIF valide (196 ko) ; des chemins de 5 pas sont refusés avec un message lisible. La fonction du kit est identique à celle de la solution (diff vide).

## Reste à faire / à signaler
- **Le commit WIP du coordinateur (30c5206 et précédents) a versionné `solution/figures/galerie_animee_rapide.gif`** avant que j'ajoute la règle `.gitignore` : à retirer de l'index avec `git rm --cached projets/partie_6_generatif/solution/figures/galerie_animee_rapide.gif` (je n'ai rien commité).
- Hors périmètre (déjà noté par le rapport 27) : `checkpoints/partie_6/03_examen_corrige.md` cite 27.19, devenu facultatif, dans la remédiation de CP6.9 : à reprendre en V8.
- V8 : la troisième entrée facultative (le DDPM de B5.29) n'est pas faite ; `interpolation_gif` acceptera un troisième générateur tel quel (2 à 6 chemins).
- `syllabus.py build` à lancer par le coordinateur (le texte de la livrable de `cp6.json` a changé).

## Écarts pour PROGRESS
- MP6 : nouvelle fonction fournie `genbench.evaluate.interpolation_gif` et nouveau livrable `figures/galerie_animee.gif` (vérifié par MP6.7) ; la livrable « figures » de `cp6.json` est complétée ; solution : 20 tests au lieu de 19.

## Ligne proposée pour le §22
| 2026-11-29 | **V7, MP6 (A6-56)** : galerie animée. `genbench.evaluate.interpolation_gif` est une fonction fournie (elle passe dans le kit) qui anime les chemins de `interpolate` avec `wb.anim` : 5 panneaux, aller-retour, arrêt et PNG au milieu, 332 ko ; le GIF du mode complet vient de la graine 0 réentraînée avec des historiques identiques à `results.json` ; MP6.7 exige le GIF dans le README. **Règle** : un GIF de projet garde des marges fixes (`set_layout_engine("none")`) ; avec constrained layout, un texte qui bouge décale les panneaux d'une image à l'autre. Un GIF de grille complète (une bande de vignettes par chemin) dépasse 1 Mo sur des images de GAN texturées ; un panneau par chemin tient sous 400 ko. | rapport `docs/audit_s80/rapports/V7/MP6.md` |
