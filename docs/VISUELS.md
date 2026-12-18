# Charte des visuels pédagogiques : figures, animations, manipulations

*Session 80. Complète le §12 de la BIBLE (fiches) et la charte graphique de `src/wb/plot.py`. Les trois modèles
à imiter sont dans `docs/visuels_demo/` (générés par `tools/chapters/figures_demo_visuels.py`).*

Le workbook a trois sortes de visuels, du plus simple au plus riche :

| Visuel | Où | Outil | Ce que voit GitHub |
|---|---|---|---|
| **Figure fixe** (PNG) | fiche `01_fiche.md`, solutions | `tools/chapters/figures_chXX.py`, style `wb.plot` | l'image |
| **Animation** (GIF + PNG de la dernière image + planche « pas à pas ») | fiche `01_fiche.md` ; lecteur dans les notebooks (cellule 🎞️) | `wb.anim.gif` dans `figures_chXX.py` ; `wb.anim.players` | le GIF qui boucle, le PNG en « version fixe », la planche « pas à pas » |
| **Manipulation** (curseurs, boutons) | notebooks `03_notebook.ipynb`, `05_solutions.ipynb` | `wb.widgets` (`explore`, `compare`, `stepper`) | la **grille statique** du repli, enregistrée dans le notebook de solutions |

Une animation montre **un mécanisme qui se déroule** (un noyau qui glisse, une descente qui avance) ; une
manipulation laisse l'apprenant **tourner un bouton** et voir l'effet. Ni l'une ni l'autre ne remplace la figure
fixe quand une image suffit : on n'anime que ce qui bouge pour de vrai.

## 1. Palette, tailles, polices

Le style vient de `wb.plot.set_style()` (appelé par `wb.setup()`, par `wb.anim.gif` et par les grilles de
`wb.widgets`) : fond blanc, grille discrète `#e4e3df`, pas de cadre en haut ni à droite, police par défaut de
matplotlib (DejaVu Sans, présente partout : Colab, Linux, Windows, macOS, donc rendu identique), titres en gras
12 pt, étiquettes 10,5 pt, graduations 9,5 pt, traits de 2 pt.

Les formules des titres, étiquettes et légendes (mathtext de matplotlib) suivent la règle de la BIBLE §6 : la
multiplication y est explicite (`$(1 - \beta) \cdot \beta^k$`, `$3 \times 4$`), mais les formes « sûres pour
GitHub » des fiches (`\mathbf x_i`, `\cr`, `\thinspace`) n'y servent pas : mathtext garde `\mathbf{x}_i` et `\,`.

**Palette catégorielle** `wb.plot.CATEGORICAL`, toujours dans cet ordre :

| Rang | Couleur | Hex | Rôle conseillé |
|---|---|---|---|
| 1 | bleu | `#2a78d6` | la série principale, « le modèle », la référence |
| 2 | orange | `#eb6834` | ce qui bouge, le point courant, la fenêtre du noyau, l'alternative |
| 3 | vert d'eau | `#1baf7a` | une troisième série (le « lent », la validation…) |
| 4 | jaune | `#eda100` | une quatrième série, un surlignage |
| 5-8 | magenta, vert, violet, rouge | `#e87ba4` `#008300` `#4a3aa7` `#e34948` | figures fixes à plus de quatre classes seulement |

**Palette sémantique** `wb.plot.ROLE` (session 80, A0-46) : les mêmes couleurs, nommées par **rôle**, pour qu'un
rôle garde sa couleur d'un chapitre à l'autre : `data` bleu (les observations, la référence), `model` orange (la
prédiction, la courbe qu'on ajuste, l'alternative), `target` vert d'eau (la vérité, la validation), `highlight`
jaune ; `forward` bleu et `backward` orange (les deux passes du ch. 18) ; `current` orange (le point qui bouge) ;
`error` = `BAD`, `good` = `GOOD` ; `fixed` et `noise` = `TEXT_MUTED` (le repère gelé, le bruit). Un modèle seul (une
courbe de loss, une frontière) garde le bleu de la série principale ; face aux données, il prend l'orange de ce qui
bouge. `wb.plot.role_color("backward")` donne la couleur et liste les rôles sur un nom inconnu.

Encre `TEXT = #0b0b0b`, texte secondaire `TEXT_MUTED = #52514e` (le repère fixe d'une animation, les
tangentes, ce qui ne bouge pas), `GOOD = #008300`, `BAD = #c62828` ; dégradés `wb.plot.sequential_cmap()`
(bleus) pour une grandeur positive, `wb.plot.diverging_cmap()` (bleu-gris-rouge) pour une grandeur signée
(poids d'un noyau, carte de sortie).

**Accessibilité (vérifiée en session 80).** Les couleurs ont été passées dans la simulation de Machado et al.
(2009) des trois dichromaties et comparées en CIELAB. Les **quatre premières** restent toutes séparées
(écart ΔE ≥ 22 pour chaque paire, en protanopie, deutéranopie et tritanopie). À partir de la cinquième, des
paires se rapprochent (vert d'eau / magenta et vert / rouge en deutéranopie : ΔE ≈ 13). Règles :

- une animation ou une manipulation utilise **au plus quatre couleurs**, les quatre premières de la palette ;
- une couleur ne porte jamais seule une information : on ajoute une **étiquette** (le `lr = 0,10` écrit dans
  le titre du panneau), un **marqueur** (rond, carré) ou un **style de trait** (plein, tireté) ;
- les luminances sont contrastées (bleu 0,19 ; orange 0,28 ; vert d'eau 0,32 ; jaune 0,44 en luminance
  relative) : une impression en niveaux de gris reste lisible ;
- jamais de rouge et de vert comme seule opposition (« bon / mauvais » s'écrit aussi ✅ / ❌ ou en toutes
  lettres).

**Tailles.** Une figure fixe de fiche : 110 dpi, largeur de 6 à 10,5 pouces (660 à 1 155 px). Une
animation : **720 px de large au plus** (c'est ce que GitHub affiche sans réduire), 300 à 400 px de haut,
`size=(640, 400)` pour un panneau, `(720, 320)` pour trois. La grille statique d'une manipulation : 3,3 pouces par
panneau, une seule ligne.

**Nombres en français** dans les figures : virgule décimale, vrai signe moins « − », espace fine avant les
milliers (`fr()` des scripts `figures_chXX.py`).

## 2. Où vivent les fichiers

```
chapitres/<dossier>/figures/
    <sujet>.png                ← figure fixe (tools/chapters/figures_chXX.py)
    anim_<sujet>.gif           ← animation (wb.anim.gif, même script)
    anim_<sujet>.png           ← la dernière image du GIF, écrite par wb.anim.gif, jamais à la main
    anim_<sujet>_pas.png       ← la planche « pas à pas » (8 images clés), écrite par wb.anim.gif, jamais à la main
docs/visuels_demo/             ← les modèles : anim_descente_lr, anim_convolution, demo_widgets.ipynb
chapitres/<dossier>/schemas/   ← les schémas de la fiche de schémas (tools/schemas/*.py)
projets/<dossier>/schemas/     ← ceux de la fiche de schémas d'un projet (tools/schemas/projets.py)
```

- **La fiche de schémas** (`07_fiche_schemas.md` d'un chapitre, `SCHEMAS.md` d'un projet) est **générée** par
  `python tools/fiches_schemas.py` : les figures visibles de la fiche, plus les schémas déclarés avec `@schema(...)`
  dans `tools/schemas/*.py` (kit `tools/schemakit.py`). Un nouveau schéma n'y donne jamais la réponse d'un exercice,
  d'un ✋ ni l'issue d'un 🔮 ; on regarde chaque image avant de publier (`--check` signale les textes qui débordent
  ou se chevauchent).

- Le préfixe `anim_` est obligatoire ; le sujet est un mot ou deux en minuscules (`anim_noyau_glisse`,
  `anim_pas_lr`).
- Le script `figures_chXX.py` d'un chapitre dessine **toutes** ses figures, fixes et animées, de façon
  **déterministe** : pas d'horodatage, pas de `np.random` sans graine, pas de mesure de temps. Le relancer
  deux fois donne les mêmes octets (c'est ce que vérifie le test des démonstrations ; fais-en autant pour un
  chapitre : `sha256sum` avant et après).
- Les manipulations ne produisent aucun fichier : elles vivent dans les cellules des notebooks ; leurs grilles de
  repli sont enregistrées comme toute sortie du notebook de solutions (`run_all_notebooks.py … --inplace`).
- Budget d'un GIF : **cible < 400 ko, plafond 1 Mo** (`wb.anim.gif` refuse au-delà), 8 à 24 images, 3 à 8 s,
  boucle ; le rythme (4 images par seconde au plus, première image tenue 0,8 s de plus, dernière 2 s au moins) est
  imposé par `wb.anim` (§4 bis). Un chapitre n'a en général **qu'une ou deux** animations : au-delà,
  la fiche pèse et l'attention se disperse.

## 3. Référencer une animation dans une fiche

Le GIF, puis une ligne en italique qui dit **quoi regarder** et donne la **version fixe** (le PNG jumeau) :

```markdown
![Descente de gradient sur L = w² pour trois learning rates : 0,1 descend lentement, 0,4 descend vite, 0,95 oscille](figures/anim_descente_lr.gif)

*Regarde la taille des pas : à lr = 0,95 le point saute d'un côté à l'autre du minimum à chaque pas. —
[version fixe](figures/anim_descente_lr.png) · [pas à pas](figures/anim_descente_lr_pas.png) · à ton rythme dans le notebook (cellule 🎞️)*
```

Tel quel, avec les deux modèles de `docs/visuels_demo/` :

![Descente de gradient sur L = w² pour trois learning rates : 0,1 descend lentement, 0,4 descend vite, 0,95 oscille](visuels_demo/anim_descente_lr.gif)

*Regarde la taille des pas : à lr = 0,95 le point saute d'un côté à l'autre du minimum à chaque pas. —
[version fixe](visuels_demo/anim_descente_lr.png) · [pas à pas](visuels_demo/anim_descente_lr_pas.png) · à ton rythme dans le notebook (cellule 🎞️)*

![Un noyau 3×3 glisse sur une image 6×6, position par position, et remplit la carte de sortie 4×4 ; le produit de la position courante est écrit sous les panneaux](visuels_demo/anim_convolution.gif)

*Suis le cadre orange : chaque position du noyau sur l'image donne une case de la carte, la somme des produits
écrite en bas. — [version fixe](visuels_demo/anim_convolution.png) · [pas à pas](visuels_demo/anim_convolution_pas.png) · à ton rythme dans le notebook (cellule 🎞️)*

- Le **texte alternatif** décrit ce que montre l'animation entière (pas « animation de… ») : c'est ce que lit
  un lecteur d'écran et ce qui reste si l'image ne charge pas.
- La légende tient en **une phrase** qui commence par un verbe d'observation (« Regarde… », « Compare… »,
  « Suis… ») et nomme ce qui doit sauter aux yeux ; puis le lien `[version fixe](… .png)`, la planche
  `[pas à pas](…_pas.png)` et « à ton rythme dans le notebook (cellule 🎞️) » (dans une synthèse : « dans le
  notebook du chapitre »).
- Le lien vers le PNG est **obligatoire** : `tests/infra/test_repo_structure.py` vérifie que toute image
  référencée existe, que tout GIF a son PNG jumeau et que la fiche le lie.
- Dans le guide de lecture de la fiche, une animation ne compte pas dans le temps de lecture au-delà de sa durée
  (quelques secondes) : on ne change pas le calcul des 125 mots par minute.

## 4. Ce qui fait une bonne animation pédagogique

1. **Une seule idée.** Le GIF montre un mécanisme et un seul ; s'il faut en montrer deux, ce sont deux GIF (ou une
   figure fixe pour le second).
2. **Un paramètre qui varie**, et c'est le temps de l'animation : le pas de la descente, la position du noyau,
   l'epoch. Le reste est **gelé** (mêmes données, mêmes axes).
3. **Un repère fixe** qui ne bouge jamais d'une image à l'autre : la parabole, l'image d'entrée, la grille de
   sortie dessinée vide dès la première image (en `TEXT_MUTED`). Les limites d'axes sont posées à la main
   (`ax.set_xlim`, `ax.set_ylim`) : un axe qui se recale à chaque image rend le mouvement illisible.
4. **Une légende qui dit quoi regarder**, dans la fiche (§3) et dans l'image : le compteur (« pas 7 »), la
   valeur courante (`w = 0,329`), le calcul de l'image courante (le produit du noyau), en police à chasse fixe
   pour que les chiffres ne sautent pas.
5. **Un début et une fin lisibles.** La première image montre l'état initial (le point de départ, la carte
   vide) ; la dernière, l'état final complet, **tenue plus longtemps** (`hold_last`) ; c'est elle qui sert de
   version fixe, elle doit donc se suffire à elle-même (titre, étiquettes, verdict).
6. **Lent.** 4 images par seconde au plus pour un mécanisme discret (un pas, une position) : l'œil doit
   pouvoir lire les nombres ; `wb.anim` plafonne `fps` à 4 (§4 bis). Une traînée (les positions passées, en
   transparence) donne le mouvement sans accélérer.
7. **Rien d'un exercice.** Comme les figures fixes (en-tête de `figures_ch18.py`), une animation n'utilise ni
   les nombres ni les cas d'un exercice du chapitre, et ne révèle pas l'issue d'un 🔮.
8. **Déterministe et léger** : §2.

Squelette (`tools/chapters/figures_chXX.py`) :

```python
from wb import anim

def setup(fig):                       # facultatif : plusieurs panneaux
    axes = fig.subplots(1, 3, sharey=True)
    fig.suptitle("…")
    return axes

def draw(axes, t):                    # t = 0 … frames − 1 ; tout redessiner à chaque image
    for ax in axes:
        ax.set_xlim(-2, 2); ax.set_ylim(-0.2, 4.2)       # le repère fixe
        …

anim.gif(OUT / "anim_sujet.gif", draw, frames=16, fps=4, hold_last=2.0, size=(720, 320), setup=setup)
```

`anim.gif` écrit le GIF et le PNG, affiche une ligne (`anim_sujet.gif: 16 images, 720×320 px, 6,0 s, 183 ko`) et
⚠️ si l'on sort des bornes du §2. `anim.inspect(path)` relit nombre d'images, taille, durée, poids.
`anim.gif_from_figures(path, [fig, …])` accepte des figures déjà faites (toutes de la même taille).
`webp=True` écrit aussi un WebP animé (plus léger, affiché par GitHub) ; le GIF reste la référence.

## 4 bis. Rythme, planche « pas à pas », lecteur

L'apprenant l'a dit : « elles sont un peu rapides parfois, je n'ai pas le temps de bien voir ». Trois réponses,
toutes dans `wb.anim`, sans rien à faire dans les scripts :

- **Rythme** (`wb.anim.durations`, appliqué par `write_gif`, donc par `gif` et `gif_from_figures`) : `fps`
  plafonné à **4 images par seconde** (`FPS_CAP`) sauf `fast=True` explicite ; la **première image tenue 0,8 s**
  de plus (`HOLD_FIRST` : le début se lit) ; la **dernière 2 s au moins** (`HOLD_LAST_MIN`). Seule exception
  aujourd'hui : la course des optimiseurs du ch. 19 (60 images, 8 i/s, `fast=True`), dont la légende renvoie au
  lecteur du notebook pour le ralenti ; et les films d'épisode de `wb.plot.episode_gif` (un film, pas un
  mécanisme). Le poids ne bouge pas (mêmes images, autres durées) ; si un GIF dépassait le plafond, on réduit les
  couleurs ou la taille, jamais le nombre d'images.
- **Planche « pas à pas »** (`wb.anim.contact_sheet(gif, out_png=None, n=8)`, appelée par `write_gif`) :
  `anim_<sujet>_pas.png`, 8 images clés réparties (la première et la dernière incluses), en grille de 2 ou 4
  colonnes selon la forme des images (la plus proche de 4:3), chacune titrée « image 7 / 24 · t = 1,2 s » (le
  moment où elle apparaît ; la dernière en orange), 1 100 px de large, déterministe, < 400 ko. La fiche la lie
  après la version fixe (§3). Une planche s'obtient aussi pour un GIF déjà écrit : `contact_sheet(path)`.
- **Lecteur** (`wb.anim.player(path, fps=None, title=None)`) : dans Jupyter ou Colab, ▶ / ⏸ (le `Play`
  d'ipywidgets, avec son bouton de boucle ↻), ⏮ / ⏭ une image, un curseur d'image (« image 7 / 24 · t = 1,2 s »)
  et la vitesse (×0,25, ×0,5, ×1, ×2). Sans ipywidgets, hors noyau ou dans un notebook enregistré
  (`wb.widgets.is_interactive()` faux), il affiche la planche (760 px, 128 couleurs, 40 à 100 ko) : c'est elle que
  montrent GitHub et les notebooks de solutions exécutés. `wb.anim.players("21")` affiche un lecteur par GIF
  **que la fiche montre** (dans son ordre, avec sa légende « Regarde… » ; un GIF de corrigé, comme
  `anim_retropropagation_184`, ou propre au notebook, comme `anim_cartpole`, n'y est pas).
- **La cellule 🎞️** « Les animations de ce chapitre, à ton rythme » (un Markdown de trois lignes et
  `wb.anim.players("<ID>")`) est ajoutée juste après la cellule de setup par `tools/nbbuild.py`
  (`write_notebook`), dans les deux notebooks de tout chapitre dont la fiche montre une animation, et dans le
  notebook de solutions d'un mini-projet dont le README en montre une (MP4) : aucun builder n'a de ligne à ajouter.

## 5. Ce qui fait une bonne manipulation (widget)

API (`from wb import widgets as wbw`, détails dans la docstring de `src/wb/widgets.py` et le notebook
`docs/visuels_demo/demo_widgets.ipynb`) :

| Brique | Interactif | Repli statique |
|---|---|---|
| `wbw.explore(draw, T=(0.1, 10.0), k=(2, 4))` | un curseur par paramètre, redessine à chaque changement | 4 panneaux où **un** paramètre varie (`vary=`, `grid={…}`), les autres à leur valeur de départ |
| `wbw.slider_plot(draw, T=[0.2, 1, 5])` | un seul curseur | ces valeurs exactes |
| `wbw.compare(draw, {"T": 0.5}, {"T": 3}, labels=("froide", "chaude"), T=(0.1, 10))` | deux colonnes, chacune ses curseurs | les deux panneaux |
| `wbw.stepper(draw_step, n_steps=12)` | « ◀ », « ▶ pas suivant », « ↺ », un curseur | frise des pas 0, 1, 2 et du dernier (`static_steps=`) |

Spécifications : `(lo, hi[, step])` → curseur (entier si les trois sont entiers, **logarithmique** si
`lo > 0` et `hi / lo ≥ 100`, par exemple un learning rate) ; une liste → un choix ; `bool` → une case.
Un **tuple de deux ou trois nombres est toujours un curseur** : `(0.1, 0.5, 0.9)` se lit « de 0,1 à 0,5 par pas de
0,9 », pas « trois valeurs » ; pour trois valeurs à choisir, écris une **liste** `[0.1, 0.5, 0.9]`.
Titres de la grille statique : un symbole reste tel quel (« T = 0,1 »), un nom Python fait de mots perd ses
soulignés (`part_rare` → « part rare : 0,05 ») ; `labels={"recouvrement": "recouvrement : {} %"}` (`explore`,
`slider_plot`) donne le libellé exact. Jamais un nom de variable dans une figure.

Règles :

- **Un paramètre à la fois.** Un `explore` à deux curseurs, c'est le maximum ; au-delà, deux cellules. Dans la
  grille statique, un seul varie.
- **La fonction dessine sur l'axe reçu** (`draw(ax, T=1.0)`), ne crée pas de figure, n'appelle pas
  `plt.show()`, ne lit aucune variable que la cellule ne définit pas juste au-dessus. Si son premier paramètre ne
  s'appelle pas `ax`, elle dessine sur l'axe courant (`plt.plot`) : `explore` l'a posé.
- **Des valeurs de départ parlantes** : ce sont les paramètres par défaut de la fonction (`T=1.0`, pas le milieu
  de la plage), et les bornes sont celles où l'effet se voit (pas de curseur dont les trois quarts ne montrent
  rien).
- **Des limites d'axes fixes** (`ax.set_ylim(0, 1)`), pour comparer les réglages et non les échelles.
- **Un repère** : `compare` garde le réglage de gauche comme référence ; un `explore` peut tracer la courbe de
  référence en `TEXT_MUTED` sous celle qui bouge.
- **Déterministe** : un `stepper` redessine l'état après `i` pas à partir de `i` seul (on peut reculer) ; pas
  d'état caché entre deux appels ; graine fixée si un tirage intervient.
- **Léger** : un redessin doit prendre moins d'une seconde (pas d'entraînement dans `draw` ; précalcule, puis
  `draw` ne fait que tracer).
- **La cellule finit par `plt.show()`**, comme toute cellule graphique, et son Markdown dit quoi regarder (une
  phrase, comme la légende d'un GIF).
- Le **repli statique** doit se suffire : c'est lui que montrent le notebook de solutions exécuté et GitHub.
  Vérifie-le : `python tools/run_all_notebooks.py <notebook>` (il pose `WB_STATIC_WIDGETS=1`) ou
  `wbw.STATIC = True` dans une cellule.

Quand le repli est utilisé : `ipywidgets` absent (un message ℹ️ une fois par session), code hors d'un noyau
Jupyter (script, pytest, moteur `inprocess`), `WB_STATIC_WIDGETS=1` (posé par `run_all_notebooks.py`),
`static=True` dans l'appel, ou `wbw.STATIC = True`.

**Colab.** `ipywidgets` 7.7.1 y est préinstallé (Python 3.13) ; les contrôles de base que ce module utilise
(curseurs, boutons, cases, zone de sortie, `HBox`/`VBox`) y fonctionnent **sans rien activer** :
`from google.colab import output; output.enable_custom_widget_manager()` ne sert qu'aux widgets tiers
(ipympl, FigureWidget de plotly, ipycytoscape…), que le workbook n'utilise pas. La cellule de setup ne change
donc pas. En local, `requirements.txt` fige `ipywidgets==8.1.9` (même API ; la 7.x de Colab ne cohabite pas avec
JupyterLab 4.5, BIBLE §21), qui s'active sans étape supplémentaire dans JupyterLab 4 et VS Code.
Le lecteur d'animation (§4 bis) n'emploie lui aussi que des contrôles de base (`Play`, `IntSlider`, `Button`,
`ToggleButtons`, `Image`, `HTML`, `jslink`) : rien à activer sur Colab non plus. Seule différence entre les deux
versions : la boucle du `Play` s'appelle `_repeat` en 7.x et `repeat` en 8.x ; `wb.anim.player` pose celle qui
existe.

## 6. Ce qui ne marche pas (et qu'on ne fait pas)

- **HTML ou JavaScript interactif dans une fiche** : GitHub affiche le Markdown et retire les `<script>`, les
  `<iframe>` et les gestionnaires d'événements ; un `plotly` ou un `bokeh` exporté en HTML est une page blanche.
  Dans une fiche : GIF, PNG ou SVG seulement.
- **Les widgets dans une fiche ou dans un notebook lu sur GitHub** : GitHub ne rend pas les vues
  `application/vnd.jupyter.widget-view+json` ; seule la grille statique du repli se voit. D'où la règle : on
  n'enregistre jamais un notebook avec des vues de widgets (`run_all_notebooks.py --inplace` pose le repli ;
  `tests/infra/test_wb_widgets.py` le vérifie pour la démonstration).
- **Les vidéos** (`.mp4`, `.webm`) : GitHub les affiche dans certaines pages mais pas de façon fiable dans un
  Markdown de dépôt, elles pèsent lourd, ne bouclent pas, et le dépôt est cloné dans le Drive de l'apprenant :
  le poids se paie à chaque clone. Pas de vidéo.
- **Les animations qui dépendent du temps machine** (`FuncAnimation` affichée en direct, `time.sleep` dans une
  boucle de cellule, un rafraîchissement par `clear_output` en boucle) : rien n'en reste dans le notebook
  enregistré, et le résultat change d'une machine à l'autre. Une animation est un **fichier** écrit à l'avance
  par `wb.anim`, ou une manipulation `wb.widgets` qui redessine à la demande.
- **`%matplotlib widget` / `notebook`** (ipympl) : magie interdite dans les notebooks (BIBLE §12) et widget
  tiers qui demande une activation sur Colab. Le backend `inline` suffit.
- **Un GIF de plus de 720 px de large ou de plus de 1 Mo** : réduit par GitHub, lent sur Drive. Plutôt moins
  d'images, moins de couleurs (`colors=64`) ou un panneau de moins.
- **La couleur seule** pour distinguer plus de quatre choses (§1).

## 7. Vérifications

```bash
python tools/chapters/figures_chXX.py            # écrit les figures et les GIF, affiche poids et durées
python tools/chapters/schemas.py ch23 b10        # les seuls schémas en boîtes et flèches (hors ligne, quelques secondes)
python tools/run_all_notebooks.py chapitres/chXX_*/05_solutions.ipynb --inplace   # grilles de repli enregistrées
python -m pytest -q tests/infra/test_wb_anim.py tests/infra/test_wb_widgets.py tests/infra/test_repo_structure.py
```

Pour le seul lecteur : `wb.anim.player("chapitres/ch21_cnn/figures/anim_noyau_glisse.gif")` dans un notebook ;
`static=True` montre la planche.

Les tests vérifient : le déterminisme de `wb.anim` (deux exécutions, mêmes octets) et des deux démonstrations,
les bornes du §2, le repli statique sans `ipywidgets` et sous `run_all_notebooks.py`, l'absence d'erreur et de
sortie rouge dans le notebook de démonstration, et que toute image d'un Markdown existe, avec le PNG jumeau et son
lien pour chaque GIF.
