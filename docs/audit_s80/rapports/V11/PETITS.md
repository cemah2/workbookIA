# V11 · Petits ajouts : annexe d'algèbre linéaire, B2 partie F, B3.31

*Rapport du 2026-12-01.*

## Fait

### 1. Annexe `annexes/algebre_lineaire_outil.md`
- 3 201 mots visibles (≈ 26 min), 301 repliés. Quatre images : une matrice est une transformation, les valeurs propres (directions qui ne tournent pas, puissances), la SVD (rotation, étirement, rotation), le rang et le conditionnement. Puis cinq usages : PCA (ch. 12), initialisation et explosion des gradients (ch. 16 à 18 : produit de matrices, plus grande valeur singulière), normalisation spectrale (ch. 27), LoRA (B4), attention (B3). Un ✋ par section (9), réponse repliée.
- Figures : `tools/chapters/figures_annexe_algebre.py` (déterministe, vérifié par sha256 sur deux exécutions) → `annexes/figures/alg_transformation.png`, `alg_valeurs_propres.png`, `alg_svd.png`, `alg_rang_conditionnement.png`, `alg_produit_couches.png` et le GIF `anim_cercle_deforme.gif` (15 images, 7,8 s, 191 ko, par `wb.anim.gif`, avec son PNG et sa planche `_pas`).
- Citée par une ligne (remplacement exact) dans les « Liens » de 0B, 12, 18, B4, et dans la table des annexes du README (écrite à la main, pas générée).
- Test `tests/infra/test_annexe_algebre.py` (9 tests) : images citées présentes, GIF < 2 Mo avec ses jumeaux, 2 500 à 3 600 mots visibles, un ✋ replié par section, les cinq renvois.

### 2. B2, partie F « Classer des textes avec un petit encodeur » (B2.32 à B2.35, parcours C, 125 min d'exercices)
- Données : nouveau module `src/wb/textclf.py` (`reviews`, `eval_stats`, `trainable_parameters`, `reference_finetune`). 800 + 400 avis courts en anglais, étiquetés par une règle, quatre constructions (simple, négation, « but », « although »), toutes les phrases différentes, et un test aux **adjectifs jamais vus** à l'entraînement. Aucun dataset externe. Test `tests/infra/test_wb_textclf.py` (11 tests).
- Encodeur : all-MiniLM-L6-v2, déjà dans le cache HF (celui de B2.28). Aucun téléchargement.
- B2.32 📦 : embeddings figés et `LogisticRegression(C=10)` → **0,835 [0,7975 ; 0,870]**, avec `bootstrap_ci` de B9. Vérifiée par `wb.check(computed=True)`. B2.33 📦 ★★★ : fine-tuning du dernier bloc seul plus une tête (copie du modèle, 8 epochs, ≈ 20-30 s sur deux cœurs) → **0,958** ; contrôles : modèle partagé intact, seul `encoder.layer.5` apprend, couches gelées identiques, accuracy ≥ 0,90 ; `n_trainable_33 = 1 775 234` vérifié par `wb.check`. B2.34 🔮 (`guarded`, `measured=`) : l'écart apparié exclut 0 (+0,123 [0,088 ; 0,160], McNemar 54 contre 5) ; c'est sur « mais » que le figé se trompe le plus (29 %). B2.35 📈 : les écarts par construction avec leurs intervalles (3 sur 4 excluent 0 ; plus grand gain sur « mais »).
- Le 🔮 et le 📈 jugent les prédictions **précalculées** du corrigé (`data/precomputed/chB2/finetune.json`, 67 Ko, `tools/chapters/precompute_chB2_textclf.py`), les mêmes pour tous. L'apprenant voit sa propre accuracy à côté.
- Calibrage sur trois graines : 0,9575, 0,9525 et 0,955 (seuil de B2.33 à 0,90).
- Fiche : §202.11 (en-tête + une phrase + ✋ visibles ; le corps et le GIF `anim_fine_tuning.gif` sont repliés, ce dernier « à ouvrir après le 🔮 B2.34 »). Le budget est tenu : **8 996** mots visibles sur 9 000. La feuille de route, la table de correspondance et l'en-tête « ≈ 19 h ; exercices ≈ 17,5 h » sont mis à jour.
- Fichiers touchés : `02_exercices.md` (table), `04_indices.md` et `05_solutions.md` (4 entrées chacun), `06_mes_reponses.md`, et le contrat `chB2.json` (4 exercices, section 202.11, notes). Côté outils : `chB2_parts_f.py`, `chB2_code_f.py`, `chB2_parts.py` (PART_F) et `build_chB2.py` (en-tête, objectifs, bilan).

### 3. B3.31 📄 « Lire un article en 40 minutes » (parcours R et C, 45 min)
- Méthode en six étapes minutées (titre/résumé/figures → figure 1 → tableau 2 → section 3 → tableau 1 et ce qu'on reproduit → ce qu'on ne croit pas sur parole), avec le 🗣️ « explique la figure 1 à voix haute » (deux minutes, enregistré, réécouté avec une grille). L'article est cité par son lien arXiv, sans copie du texte.
- Neuf réponses `wb.check` en partie 0 (B3.31a à i) :
  - a) N = 6 ;
  - b) d_model = 512 ;
  - c) h = 8 ;
  - d) d_k = 64 ;
  - e) BLEU EN-DE du grand modèle 28,4 ;
  - f) A (l'auto-attention est en O(n²·d)) ;
  - g) n/d = 50/512 ≈ 0,098 ;
  - h) n = d = 512 ;
  - i) vrai (O(n) opérations séquentielles pour une couche récurrente).
  Chaque réponse a ses messages d'erreur ciblés.
- Contrat `chB3.json`, `02`, `04`, `05` (réponse, réponse modèle du 🗣️, démarche, erreurs, variante GPT-2) et `06` sont mis à jour. Dans la fiche : la feuille de route et la table de correspondance, et l'en-tête passe à « ≈ 22 h ; exercices ≈ 20 h ; rapide ≈ 11,5 h ». B3.11 (parcours M) reste l'étude approfondie.

### Chaîne
- B3 : `build_chB3.py` → `05 --inplace` 369 s (cellule la plus lente 146 s, budget OK) → `build_answers` : seulement B3.31a à i ajoutées.
- B2 : `build_chB2.py` → `05 --inplace` 105 s (cellule la plus lente 24 s), exécuté deux fois → aucun ❌, ❓ ni ⏳ → `build_answers` : B2.32a à c, B2.33, B2.34a et b, B2.35a et b ajoutées. Aucune ancienne réponse changée (B2.35b : seuls les messages, avant toute publication). `--check` vert.
- 03 de B2 et de B3 « Tout exécuter » à vide : OK.
- `syllabus.py check` : 0 problème. `export_flashcards --check` B2 et B3 : OK. `pytest --impl=ref` B2/B3 : 357 verts.
- `tests/infra` : 1 474 verts, 13 rouges, tous hors de mon périmètre (documents générés que `syllabus.py build` n'a pas réécrits, ordre 2026 et en-têtes de rappel de B9/B10).

### Joué l'apprenant
- Copie de la partie F remplie autrement que le corrigé : mean pooling maison avec `einsum`, gel par `named_parameters`, `nn.CrossEntropyLoss`, `groupby(sort=False)`, la lettre par `"ABCD"[...]`. Résultat : 32a à c, 33, 35a et b ✅.
- Fautes plantées : `n_trainable` sans la tête → message « tu as oublié la tête » ; 🔮 faux (`False`, `"B"`) → « tu as prédit B ; le pire cas du figé : mais (0,290 d'erreurs), soit C », avec sa piste.
- B3.31 : bonnes réponses sous d'autres formes (`"28,4"`, `"a"`, 0.0977) ✅ ; fautes plantées (27,3 ; 10,24 ; 85 ; 12 ; `"B"`) → leurs messages.

## Choix
- **Données synthétiques plutôt que Verne contre Holmes** : français contre anglais, la tâche serait triviale (100 % pour les deux modèles), donc rien à comparer. Les règles avec « but » et « although » donnent une tâche où la moyenne figée échoue de façon explicable.
- **C = 10** pour la régression logistique : avec C = 1, « négation » et « mais » font jeu égal pour le figé (0,66 chacun), donc le 🔮 b n'avait pas de réponse unique. C = 1 reste une variante, et sert de message d'erreur.
- **Les intervalles de B9 sans prérequis déclaré** : B9 vient avant B2 dans l'ordre 2026, mais après dans `ORDER`. Déclarer le prérequis ferait refuser `syllabus.py check`, et le repli automatique de `load_mylearn` ne s'applique pas. `wb.textclf.eval_stats(mylearn)` prend donc l'`eval_stats` de l'apprenant s'il répond, sinon la référence chargée sous un autre alias (une ligne ℹ️), sans jamais remplacer `mylearn`.
- **B2.35b** : « l'intervalle le plus large » était à égalité (0,15 / 0,16 / 0,16). La question est devenue « la construction du plus grand écart », une réponse stable.
- Pour B3.31, B3.11 garde l'étude détaillée de l'article. B3.31 apprend une méthode, et ses neuf réponses courtes se lisent dans les figures et tableaux.

## Faits de l'article (B3.31) : sûrs ou non
- **Sûrs** (dans ma mémoire, et concordants avec le corrigé de B3.11 déjà dans le dépôt) : N = 6 ; d_model = 512 ; h = 8 ; d_k = d_v = 64 ; d_ff = 2 048 ; BLEU EN-DE 28,4 (grand modèle) et 27,3 (base) ; tableau 1 (auto-attention O(n²·d), O(1), O(1) ; récurrente O(n·d²), O(n), O(n)) ; 8 GPU P100, 12 h (base) et 3,5 jours (grand) ; « Outputs (shifted right) », « Add & Norm ».
- **Moins sûrs**, utilisés seulement dans le texte et jamais dans un `wb.check` :
  - EN-FR : 41,8 (résumé, tableau 2) contre 41,0 (section 6.1). L'écart est repris du corrigé de B3.11 ;
  - la liste exacte des concurrents du tableau 2 (ByteNet, GNMT, ConvS2S, MoE…) ;
  - la note du tableau 2 sur l'estimation du coût (temps × GPU × débit) ;
  - la section sur l'analyse syntaxique de l'anglais (je l'ai citée sans chiffres) ;
  - la variante GPT-2 : 1,5 milliard de paramètres, et 7 jeux sur 8 en zéro-shot.
- **Liens de l'annexe non vérifiés** (pas de web) : 3Blue1Brown *Essence of linear algebra*, G. Strang *Linear Algebra and Learning from Data*, *Mathematics for Machine Learning* (mml-book.github.io), arXiv 1802.05957 et 2106.09685.

## Écarts (pour PROGRESS)
- B2 : quatre exercices ajoutés (B2.32 à B2.35, partie F, parcours C), une section 202.11 et un module `wb.textclf`. Les données précalculées `data/precomputed/chB2/finetune.json` sont versionnables (67 Ko).
- B3 : un exercice ajouté (B3.31 📄, parcours R et C).
- Une nouvelle annexe, qui n'est dans aucun contrat de chapitre.
- Pendant mon travail, une partie de mes fichiers a été committée par quelqu'un d'autre (`git log` : commit à 05:57). Je n'ai rien committé ; au moment du rapport, `git status` ne montre plus que les deux fiches B2 et B3 modifiées.

## Reste à faire
- `syllabus.py build` (coordinateur) : SYLLABUS, PARCOURS, tableau de bord, index, README. Vérifier ensuite que les en-têtes (B2 ≈ 19 h ; B3 ≈ 22 h, rapide ≈ 11,5 h) concordent.
- Relecteur indépendant : la fiche §202.11, l'annexe (9 ✋ à re-résoudre) et les réponses de B3.31 à revérifier sur l'article (v7).
- Flashcards : aucune carte ajoutée (B2 et B3 restent à 18). Une carte « calcule » (n/d du tableau 1) et une carte « image » de l'annexe seraient naturelles.
- À valider sur Colab : la partie F (MiniLM 90 Mo, fine-tuning ≈ 30 s).

## Ligne proposée pour le §22
| 2026-12-01 | **Petits ajouts V11** : annexe « L'algèbre linéaire comme outil » (quatre images, cinq usages, 9 ✋, GIF `anim_cercle_deforme`, citée par 0B, 12, 18, B4 et le README) ; **B2 partie F** (B2.32 à B2.35, parcours C) : avis étiquetés par règle (`wb.textclf`, test aux adjectifs jamais vus), MiniLM figé + régression logistique (C = 10) contre fine-tuning du seul dernier bloc, comparaison appariée par `eval_stats` de B9. Comme B9 suit B2 dans `ORDER`, il n'y a ni prérequis déclaré ni repli : `wbclf.eval_stats` prend la version de l'apprenant, sinon la référence sous un autre alias. Le 🔮 et le 📈 jugent les prédictions précalculées du corrigé. **B3.31** 📄 « Lire un article en 40 minutes » (parcours R et C, 9 réponses `wb.check` lues dans les figures et tableaux de Vaswani et coll.). | Angles morts signalés par l'apprenant ; une comparaison de modèles se juge sur un intervalle apparié, pas sur un chiffre. |
