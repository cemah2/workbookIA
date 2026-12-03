# V12 · Multiplication explicite et formules robustes sur GitHub

Rien n'est commité. 469 fichiers modifiés, plus 3 nouveaux : `tools/fix_mult_notation.py`, `tests/infra/test_fix_mult_notation.py` (64 cas) et `tests/infra/test_notation_multiplication.py`, sans compter ce rapport et `github_probe.md`.

## 1. Ce que l'apprenant voyait (consigne a du coordinateur)

Diagnostic fait sur le HTML que GitHub produit lui-même. `gh api -H "Accept: application/vnd.github.html+json" repos/cemah2/workbookia/contents/<fichier>` a été appelé sur 144 Markdown (fiches, exercices, corrigés, synthèses, annexes), soit 32 421 formules :

- **GitHub retire l'antislash de tout échappement Markdown placé *dans* une formule**, avant que MathJax ne la lise. Ça touche toutes les formules, en ligne ou en bloc. `$\hat{y} = w\,x + b$` arrive donc à MathJax sous la forme `$\hat{y} = w,x + b$` : c'est la « virgule » que voit l'apprenant. Sur 427 `\,` du corpus, aucun ne survit. Mêmes dégâts pour `\|` (KL : « (p ,|, q) »), `\{ \}` (les accolades d'ensemble disparaissent), `\\` (les lignes d'une matrice se collent), `\!`, `\;`, `\#` et `\%`. Ce dernier devient un commentaire TeX, si bien que la fin de la formule est perdue.
- **Il existe aussi des formules jamais rendues** : environ 1 150 avant correction, comptées par l'émulateur ci-dessous. Quatre causes :
  1. un `_` placé après `}` ou `)` (`\mathbf{x}_i`), ou un `*` (`w^*`), ouvre une emphase. Celle-ci traverse plusieurs formules de la ligne, qui ne sont alors plus détectées ;
  2. une espace juste avant le `$` fermant (`$\frac{13}{20} = $ **0,65**`, 260 cas dans les corrigés) ;
  3. une formule placée dans une *italique*. Sur 200 cas, aucune n'est rendue : c'est le cas de toutes les légendes « *À regarder : … $p$ … *» ;
  4. un « $ » monétaire (« 0,15 $ ») qui s'apparie avec le `$` d'une formule.
  
  À cela s'ajoutent les formules du texte d'un lien (index des notions) et, très probablement, les formules en ligne qui contiennent un `&` (0 rendue sur 88).
- Hypothèses du coordinateur écartées : le tiret cadratin, l'emoji, le `;` entre deux formules et le `{,}` ne cassent rien. Les 0,5 → `0{,}5` s'affichent bien.
- Méthode : un émulateur (cmark-gfm, puis détection des `$` dans un nœud de texte hors `em`, `a` et `code`, sans espace intérieure). Il retrouve 31 218 des 31 400 formules rendues par GitHub. Les écarts viennent des matrices (`&`) et des blocs multilignes.
- Après correction, l'émulateur rend 41 984 formules sur 41 984 dans les 319 Markdown, contre 40 871 sur 42 025 avant. KaTeX ne signale aucune erreur sur ces formules, ni sur les 8 352 des notebooks et des flashcards (1 erreur avant correction). MathJax 3 et KaTeX acceptent toutes les formes introduites.
- **À confirmer sur le vrai GitHub** : `docs/audit_s80/rapports/V12/github_probe.md` est une sonde de 10 cas, dont `\cr`, `\ `, l'italique coupée et la matrice en ligne. Il faut la pousser, puis la relire avec la commande `gh api` ci-dessus.

## 2. L'outil `tools/fix_mult_notation.py`

- **Ce qu'il traite.** Les Markdown, les CSV et les JSON (chaque chaîne). Dans les `.py`, chaque littéral (les littéraux adjacents sont joints, raw ou non, f-strings comprises). Dans les `.ipynb`, seulement les cellules Markdown, réécrites au même format JSON.
- **Ce qu'il saute dans les `.py`** : une chaîne de code (une ligne Python hors bloc clôturé), une expression régulière, et une modification dont l'entourage figure dans une cellule de code d'un notebook. Il a fallu ajouter ces exclusions après une première passe qui avait réécrit deux regex de `chapter_kit.py`. Ce fichier a été restauré.
- **Les figures** (`figures_*`, `anim_*`) ne reçoivent que la règle de multiplication : mathtext lit les formes d'origine.
- **Règle de multiplication** (BIBLE §6) : `\,` entre deux opérandes devient `\cdot`, et `\times` entre deux nombres. Le produit matriciel (gras × gras) devient une juxtaposition, `\mathbf{U}\mathbf{S}\mathbf{V}^\top`, car `\mathbf{a} \cdot \mathbf{b}` est le produit scalaire du workbook.
- **Cas gardés** : séparateur de milliers, différentielle dans une intégrale, après une fonction (`\log`, `\sum`, `\mathbb{E}`, `\nabla`, `p(`, `\text{Var}`), à l'intérieur de `\text{}`, et quand l'un des deux côtés n'est pas un opérande.
- **Formes sûres pour GitHub** (identiques à l'œil dans Obsidian, Jupyter et Anki) :
  - les `\,` gardés deviennent `3\ 800`, `\thinspace dx`, `\log p`, `p(x)`, `5\ \text{ms}` et `p \parallel q` ;
  - `\|` → `\Vert`, `\{` → `\lbrace`, `\\` → `\cr`, `\#` → `\sharp`, `\;` → `\ `, `\!` supprimé ;
  - `*` → `\ast` ;
  - un indice après `}` s'écrit `\mathbf x_i` (accolades ôtées autour d'un seul symbole), sinon `)_ {jk}` ;
  - plus d'espace à l'intérieur des `$` ;
  - « 14 % » sort de la formule ;
  - l'italique s'interrompt autour d'une formule ;
  - « $ » monétaire → « dollar(s) » ;
  - `|` → `\vert` dans un tableau ;
  - `](` → `] (`.
- **`--check`** liste ce qu'il laisse à la main.
- **Tests** : `tests/infra/test_fix_mult_notation.py` (64 cas, dont tous ceux de la consigne) et `tests/infra/test_notation_multiplication.py`. Ce second test exige que l'outil ne change plus rien dans les fiches, exercices, indices, corrigés, synthèses, annexes, cartes de données, projets et cellules Markdown des notebooks (12 tests, 7 s). Il plafonne aussi à 97 le nombre de matrices en ligne.

## 3. Remplacements (comptés sur HEAD, tous fichiers)

| Type | Nombre |
|---|---|
| `\,` → `\cdot` | 3 427 (fiches 540, autres Markdown 2 084, notebooks 397, sources des builders 220, JSON du syllabus 135, flashcards 34, figures 17) |
| `\,` → `\times` | 38 |
| `\,` → juxtaposition (produit matriciel) | 151 |
| `\,` gardés en tant que règle | 2 462 : milliers 2 033, espacement 203, avant `\text` 172, fonction 27, différentielle 21, matrice devant une parenthèse 6. Sous forme sûre pour GitHub : `\ ` 2 204, `\thinspace` 225, supprimés 25, et 166 `\,\|\,` → `\parallel` |
| Autres échappements | `\\` → `\cr` 268, `\{` / `\}` 164 chacun, `\|` 163, `\#` 87, `\;` 42, `\!` 28 |
| Emphase | `*` → `\ast` 309 ; indices : 2 787 accolades ôtées, 518 espaces |
| Markdown | 257 espaces intérieures retirées, 84 italiques coupées, 92 « $ » → « dollars », 42 « % » sortis, 8 `|` de tableau, 1 `](` |

## 4. Cas ambigus traités à la main

- **4 `\%` au milieu d'une formule** :
  - la division euclidienne de 0A (fiche, et `ch0A.json`) passe en code : `` `a == b * (a // b) + (a % b)` `` ;
  - ch. 2, indice : « la moitié de 100 % moins la réponse 2 » ;
  - B6, corrigé : `\times 0{,}04` au lieu de `\times 4\,\%`.
- **Cas relus un à un, puis réglés par une règle de l'outil** :
  - `\sigma\,(-\sigma')` et `\sigma\,(1 + z(1 - \sigma))` (ch. 17), `\pi\,(t - T_w)` (ch. 19) et `G\,(H\,D + …)` (synthèse 5) sont des produits. Seuls `f`, `g` et `h` devant `(` restent ambigus, et il n'en reste aucun ;
  - `\text{wd}\,w` ×4, `\operatorname{TPR}\,p` ×5, `\operatorname{FNR}\,pn` ×2, `\operatorname{tr}\,\lambda` et `\text{query}\,\mathbf{W}_q` ×3 sont des produits ;
  - `\text{Var}\,a` ×2 est une fonction : il devient `\text{Var}\ a` ;
  - `\mathbf{x}\,\underbrace{…}` est un produit ;
  - les 4 `\,dx` dans `\int_a^b` sont des différentielles (correction de la détection des bornes) ;
  - `\nabla_\theta\,\mathbb{E}` et `\nabla_{\mathbf{x}}\, a` sont des gradients, donc `\nabla` est traité comme un opérateur. Une première passe les avait changés en `\cdot` ; ces fichiers ont été restaurés puis repassés.
- **Index des notions** : `tools/build_index.py` écrit en texte simple les formules des liens et des italiques (« T × T », « x₀ », « R² », « L<sub>simple</sub> »), et les trie dans la même forme.
- **Reste, signalé par `--check`** : 97 matrices dans une formule en ligne (`&`) dans les Markdown, 116 en comptant les notebooks et les sources. GitHub ne les rend pas (hypothèse forte, à confirmer avec la sonde). La correction consiste à les mettre sur leur propre ligne en `$$…$$` : c'est une réécriture de prose, que je n'ai pas faite.

## 5. Avant / après

1. ch. 1, ✋ : `$\hat{y} = w\,x + b$` et `$w \leftarrow w + \eta\,(y - \hat{y})\,x$` deviennent `$\hat{y} = w \cdot x + b$` et `$w \leftarrow w + \eta \cdot (y - \hat{y}) \cdot x$`. GitHub affichait « w,x » et « η,(y − ŷ),x ».
2. ch. 6 : `$H(p, q) = H(p) + \mathrm{KL}(p \,\|\, q)$` devient `$H(p, q) = H(p) + \mathrm{KL}(p \parallel q)$`. GitHub affichait « KL(p ,|, q) ».
3. B5 : `$\mathbf{x}_t = \sqrt{1 - \beta_t}\,\mathbf{x}_{t-1} + \sqrt{\beta_t}\,\boldsymbol{\varepsilon}$` devient `$\mathbf x_t = \sqrt{1 - \beta_t} \cdot \mathbf x_{t-1} + \sqrt{\beta_t} \cdot \boldsymbol\varepsilon$`. Côté matrices : `\mathbf{U}\,\mathbf{S}\,\mathbf{V}^\top` devient `\mathbf{U}\mathbf{S}\mathbf{V}^\top`.

## 6. Unicode « · » et « × » dans une formule (consigne b, sans changer la décision)

Testé avec KaTeX 0.16.11 et MathJax 3.2.2 : les deux s'affichent, mais pas à l'identique.

- **Unicode** : le brut est lisible, même quand une formule n'est pas rendue. En revanche, l'espacement n'est pas celui d'un opérateur :
  - KaTeX traite « · » comme une ponctuation (`<mo separator>`) ;
  - MathJax traite « × » comme un identifiant (`<mi>×</mi>`), donc « 3×4 » sort collé ;
  - les éditeurs et l'outil ne distinguent plus le produit d'un point de texte.
- **`\cdot` et `\times`** : le rendu est correct partout, avec un espacement d'opérateur binaire. Le brut reste lisible (« w \cdot x »), et maintenant que les formules rendent sur GitHub, l'apprenant ne voit plus le brut.

## 7. Chaîne

- **Notebooks**
  - Builders et notebooks concordent. Les 55 builders (chapitres, checkpoints, mini-projets) et les 6 révisions ont été relancés dans une copie du dépôt. Toutes les cellules Markdown et les Markdown générés sont identiques aux fichiers patchés, et non seulement ceux des ch. 1, 18 et B3. Seule différence : l'ordre d'impression des ensembles dans 10 cellules `mistakes` de B7 et B8, qui n'est pas déterministe et existait déjà ; ces cellules n'ont pas été touchées.
  - 92 notebooks patchés en place. Les cellules de code, les sorties, les métadonnées et les identifiants sont identiques à HEAD, donc aucune réexécution des 05 n'a été nécessaire. `build_answers.py --check` est vert et `answers.json` n'a pas changé (aucun `mistakes` ne contenait `\,`).
  - « Tout exécuter » à vide des 03 des ch. 1, 18 et B3 : 3/3 OK.
- **Contrôles** : `syllabus.py check` → 0 problème. `export_flashcards.py --check` est vert ; deux versos de ch. 5 et B6 passent au-dessus de 220 caractères à cause des `\cdot`, ce qui ne donne qu'un message ℹ️. `build_revision.py --check 1..6` est vert. `pytest tests/infra` : 1 563 réussis, 16 sautés.
- **`syllabus.py`** : `fiche_words` ne compte plus les espaces ajoutées par ces formes, sinon 7 fiches dépassaient 9 000 mots. Aucun temps de lecture ne change. `syllabus.py build` met à jour `SYLLABUS.md` (dollars) et l'index.
- **Figures**
  - Les 11 scripts relancés ne déplacent que les 15 images dont le texte change : `deux_passes`, `moyenne_mobile`, `nb_posterieur`, `sigmoide_logloss`, `canaux`, `melanges`, `montee_gradient`, `cout`, `positions`, `lora`, `boucle_dqn`, `mise_a_jour_q`, et l'animation `anim_produit_matriciel` (`.gif`, `.png` et `_pas.png`). `deux_passes` et `melanges` relues.
  - Posters : les 6 ont été régénérés, et `build_posters.py` relit les formes sûres pour GitHub. `--check` est vert.
- **Documentation** : règle ajoutée au §6 de la BIBLE, et une phrase au §1 de `docs/VISUELS.md` sur les formules des figures.

## Ligne proposée pour le §22

| 2026-12-03 | **Multiplication explicite et formules robustes sur GitHub (V12, demande de l'utilisateur)** : GitHub retire l'antislash des échappements Markdown *dans* les formules (`\,` → « , », d'où « w,x »), laisse une emphase `_`/`*` traverser une formule et ne rend ni une formule en italique, ni une formule dans un lien, ni `$x = $` (espace intérieure). Règle (§6) : `\cdot` entre symboles, `\times` entre nombres, juxtaposition pour un produit matriciel ; aucune ponctuation échappée dans une formule (`3\ 800`, `\thinspace dx`, `\parallel`, `\Vert`, `\lbrace`, `\cr`, `\sharp`, « % » hors de la formule), `\ast`, `\mathbf x_i` ou `)_ {jk}`, l'italique coupée autour d'une formule, « dollars » en toutes lettres. `tools/fix_mult_notation.py` a appliqué ces règles à 469 fichiers (3 427 `\cdot`, 38 `\times`, 151 juxtapositions ; 92 notebooks patchés en place, code et sorties intacts, builders resynchronisés) ; `tests/infra/test_notation_multiplication.py` les fait respecter. Restent les 97 matrices en ligne (`&`), à passer en `$$…$$`. |

## Entrée PROGRESS proposée

- **V12 (session 80) : formules lisibles sur GitHub.** Le « w,x » venait de GitHub, qui retire l'antislash de `\,` dans les formules. Multiplication explicite (`\cdot`, `\times`, juxtaposition matricielle) et formes sûres pour GitHub appliquées par `tools/fix_mult_notation.py` aux fiches, exercices, indices, corrigés, synthèses, annexes, flashcards, JSON du syllabus, builders et notebooks (cellules Markdown en place), soit 469 fichiers. 15 figures et 6 posters régénérés. Index des notions sans formule dans les liens. Test infra `test_notation_multiplication.py`. Émulateur GitHub : 41 984 formules rendues sur 41 984. `answers.json` inchangé.
- **Écarts** :
  - les milliers deviennent `3\ 800` et non plus `3\,800`, comme le prévoyait la consigne ;
  - « $ » devient « dollars » ;
  - `fiche_words` ne compte pas les espaces des formules ;
  - la sonde GitHub reste à pousser ;
  - les 97 matrices en ligne restent à réécrire.

## 8. Complément : les matrices des formules en ligne

- **Avant le complément, deux erreurs de l'outil ont été corrigées** :
  - un séparateur de milliers suivi d'une virgule décimale (`1\,001{,}6`) avait été lu comme deux nombres, ce qui donnait `1 \times 001{,}6`. Après correction de l'outil, 15 fichiers sont refaits depuis la version d'avant V12, les quatre retouches manuelles étant réappliquées. Cas touchés : ch. 1, 2, 5, 8, 10, 18, 29, B4, B9 et le corrigé du CP1. Le cas `1\,001{,}6` est ajouté aux tests ;
  - dans la variante du corrigé du ch. 5, `\mathbf{v}^\top A \cdot \mathbf{v}` redevient `\mathbf{v}^\top A\mathbf{v}`.
- **Les 97 formules en ligne qui contenaient une matrice (`&`) sont toutes traitées** : 70 réécritures dans 34 Markdown.
  - Chaque matrice passe sur sa propre ligne en `$$…$$`, et la phrase est réécrite autour : « … vaut », la formule, puis « Elle a deux valeurs propres… ». Dans une citation ✋ ou 🧮, la formule garde le préfixe `> ` ; dans une liste, elle est indentée. Quand plusieurs matrices se suivent, elles partagent une ligne, séparées par `\qquad`.
  - Dans les cellules de tableau, où une formule ne peut pas être seule sur sa ligne, les matrices sont écrites par lignes : « la matrice de lignes $(2, 4)$ et $(1, 2)$ ». Cela concerne 0B.21 d à f, les corrigés de 0B.20 c et g et de 0B.21 b et f, et la ligne « inverse 2 × 2 » du formulaire (avec sa source `ch0B.json`).
  - Trois parenthèses ou erreurs fréquentes de 0B et du ch. 12 sont écrites de la même façon.
  - Aucune matrice dans les flashcards ni dans les messages `mistakes`.
- **Builders** : `build_ch05.py` (2 notes), `build_ch12.py` (1 note), `build_ch21.py` (le contrat de Sobel et de la netteté) et `ch28_parts.py` (l'exemple de 28.18) sont modifiés. Les cellules Markdown de 6 notebooks sont patchées en place (9 remplacements ; code et sorties intacts). `build_ch05`, `build_ch12`, `build_ch21` et `build_ch28` ont été relancés dans une copie du dépôt : les cellules Markdown et de code sont identiques aux notebooks patchés.
- **Tests et règle** :
  - `test_notation_multiplication.py::test_no_matrix_in_an_inline_formula` refuse désormais toute matrice dans une formule en ligne, dans les Markdown, les flashcards et les cellules Markdown des notebooks. Le plafond de 97 a été supprimé ;
  - la BIBLE §6 précise l'écriture par lignes dans un tableau, une flashcard ou un message `mistakes`.
- **Chaîne** :
  - `syllabus.py check` : 0 problème ; `build_answers.py --check` vert, `answers.json` inchangé ; `export_flashcards.py --check` vert ; `build_posters.py --check` vert ; `build_revision.py --check 1..6` vert ;
  - `pytest tests/infra` : 1 566 réussis, 16 sautés ;
  - « Tout exécuter » à vide des 03 des ch. 21 et 28 : 2/2 OK ;
  - émulateur GitHub : 41 985 formules rendues sur 41 985 ; KaTeX : 0 erreur.
- **Reste** :
  - la sonde `github_probe.md` est poussée avec le commit, mais il faut encore la relire avec `gh api` pour confirmer le rendu de `\cr`, de `\ ` et de l'italique coupée ;
  - la matrice en ligne de la sonde (cas 8) est le seul `&` en ligne qui reste, volontairement, puisqu'il sert à vérifier l'hypothèse.
