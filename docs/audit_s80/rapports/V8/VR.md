# V8 — Relecture (VR) et constats de l'apprenant simulé (VL)

## 1. Ordre 2026

- `ORDER_2026`, `check` (0 problème) : vérifiés ; 28 avant B6 (partie A) tenu. Les treize lignes « Dans l'ordre 2026 » et les 🎯 relus : cohérents avec la liste et entre eux.
- **27.R1 reciblé** (même ID, décision du coordinateur) : « Ch. 25 : l'espace latent du VAE, sa KL, et le bruit d'un GAN ». Cinq items : KL d'un latent (μ = 0,6, log σ² = 0 → 0,18), « la KL compare-t-elle des images ? » (faux), trous de l'espace latent AE contre VAE (A), « un GAN a-t-il un encodeur ? » (faux), ce qui range les codes dans N(0, I) (A). Mis à jour : énoncé, indices, solution (avec erreurs fréquentes), `06_mes_reponses.md`, `build_ch27.py` (messages), contrat (`prereq` 25, `covers` 27.4.2, fil « — », `recall_from` 26 → 25). Solutions du ch. 27 réexécutées (200 s), « Run all » à vide vert, `build_answers.py` : 27.R1a/c/d changées, **acceptées** (`--accept-answer-changes`) parce que la question est nouvelle ; chaque bonne réponse et chaque erreur prévue vérifiées par `wb.check`. Le test qui fige les avertissements de `check` ne garde que B4.10 (⚖️ hors parcours).
- Un indice du ch. 27 (27.7, indice 2) renvoyait à un encadré du ch. 26 (lu après dans l'ordre 2026) : il renvoie au §101.1.5 de 0B.
- **Frises** : relues (rendues en PNG) ; une case coupée par le retour à la ligne n'était nommée que sur son plus grand morceau (le noir de CP4, le rose de B4 restaient muets) : chaque morceau assez large porte maintenant son étiquette (`build_frise`).
- **Listes repliées de PARCOURS** : les mots-clés étaient les titres tronqués des exercices les plus longs (« Le test « fiable à 99… », « Mises à jour de Q-learning et… ») ; ils viennent d'une table écrite à la main, `CHAPTER_KEYWORDS` (3 à 5 notions par chapitre, repli automatique si un chapitre manque). La note du ch. 28 du tableau 2026 n'est plus entre parenthèses imbriquées ; une phrase sous le tableau dit que ses heures comptent tout le chapitre (VL).
- README : le tableau du plan (ordre historique) dit sous CP6 « dans l'ordre 2026 : après B6 », et sa légende renvoie à l'ordre conseillé (générateur `render_readme_plan`). JOUR_1 : lien vers `PARCOURS.md#ordre-2026` ; « 900 heures » (JOUR_1, METHODE) remplacé (VL).
- ⏩ de §5.1, §11.4, §28.4.2 relus : fiches, guides de lecture et SYLLABUS concordent ; test vert.

## 2. Checkpoints

- **À l'aveugle** : CP4.15 (P, Q, R, V), CP5.15 (B, D, E, F), CP6.5 (x̂₀ = 0,4232 ; μ = 0,4611 ; [0,0307 ; 0,3735]), CP6.14 (1,3499 ; [1,8000 ; 0] ; [−2,0248 ; −1,5000]), CP6.1 i ((2, 10, 10)) : tout concorde avec les corrigés.
- Barèmes : 20 points et ≤ 120 min pour les six. Temps relevés (VL) : CP2.3 16, CP2.6 18, CP2.8 14 (120 min) ; CP3.4 9, CP3.5 13 (116 min) ; CP4.2 19, CP4.14 3, CP4.15 4 (120 min) : contrats, sujets, READMEs, `study_notes`.
- Remédiations : script sur les six corrigés, synthèses, READMEs ; seul écart, **24.13 (facultatif)** dans la remédiation de CP5.7 : retiré.
- **CP1.6 f** (VL) : la valeur exacte est 0,8406 (0,841) ; avec 0,319 arrondi on obtient 0,84051, à la limite. Le corrigé écrit le calcul avec 0,3191 et dit pourquoi garder les décimales ; le sujet dit « sans arrondir b) » ; `wb.check` donne une piste pour 0,840. CP1.11 h : le sujet demande « finie (vrai ou faux) », comme le notebook.
- CP5.15 (E) : « taille du noyau pas multiple du stride » ; CP6.14 d) : « appuie-toi sur la dérivée de b) ». Figure de CP4.15 : l'histogramme de la couche 6 n'est plus tronqué.
- **Révisions** : 20 questions chacune, sections vérifiées (`--check`), « Tout exécuter » à vide vert, `start_chapter.py CPN` les copie. **CP6** (VL, coordinateur) : cinq questions remplacées, 2 sur B5 (forme fermée, passes DDIM guidé contre DDPM), 2 sur B8 (ratio et clip de PPO, cible DQN avec `terminated`), 1 sur le ch. 28 (matrice de Gram) ; 10 sur la partie, 6 sources `rappel:` ; titre et README alignés sur l'ordre 2026 (« une semaine après B6 / le ch. 29 »). CP4.rev7 : piste pour 3 (le gradient) ; CP2.rev3 : `drop_last=False` dit ; libellé « liste » pour une réponse liste ; `revision_self` n'affiche plus `True` ; chapitres de l'en-tête triés. `build_answers.py` : CP6.rev8/13/14/16 changées et rev18 ajoutée, acceptées (questions nouvelles). CP1 garde 15/5 : sa partie « d'avant » n'est que 0A-0B (V1) ; à trancher si l'on veut 10/10.
- **Bilan des révisions** (VL) : `progress.py` ignorait les ID `CPN.revK` alors que les notebooks le promettaient ; `revision_summary` écrit une ligne par checkpoint (faites / 20, sues, sections à relire) dans la console et dans `mon_travail/README.md` ; test ajouté. Légende de `progression.svg` : ◆ réussi · ◇ pas encore ; « 1 module copié ».
- **Synthèses** : cartes mentales PNG relues (lisibles) ; films CP5 et CP6 : chaque GIF existe, légende d'observation. **CP1** : la carte complète est repliée sous la carte à trous ; trois réponses se lisaient ailleurs sur l'image (« entraînement », « bootstrap », « cross-entropy ») : (1) devient « labels », (8) blanchit les deux entropies, (10) « incertitude » ; figure régénérée depuis la source Mermaid.
- **Cartes image** (15, toutes relues) : CP2 `anki_epochs` (la légende donnait « validation ») et CP3 `anki_frontieres` (réponse fausse : le Naïve Bayes et la logistique sont aussi insensibles à l'échelle ; panneaux sans nom) réécrites ; CP1 flèche B nommée ; CP1 concentration : 20 et 2 000 lancers au recto ; CP6 attention et Goodhart reformulées ; deux tournures (VL). `export_flashcards.py --checkpoint N --check` vert pour N = 1..6.
- `anim_lstm_portes.gif` (VL) : les images de transition titrent « … » (plus de valeur finale au-dessus d'une valeur intermédiaire).

## 3. MP6 et projet final

- MP6 : entrée DDPM facultative, désactivée, budget inchangé (V8b) : relu.
- PF : `pf.json` gagne le ch. 26 (la variante RL du README le cite ; banque de SOUTENANCE : 124 questions, 25 chapitres). Variante LLM / RAG (VL) : la contamination vise la question retouchée après une recherche, pas l'écriture depuis le passage (permise, reformulée, figée avant toute recherche) ; 150 à 300 questions, ≥ 100 au test, ≈ 1 min chacune ; PF.6 lu pour un RAG sans fine-tuning ; naïf / classique / retenu définis pour les deux variantes. Kit : `recall_at_k` et `frechet_from_features` (TODO PF.8, docstrings qui renvoient à B4.17 et à `genbench`) et leurs tests ; section « Les deux variantes » dans `04_indices.md`. Check-list du ch. 29 en Markdown à cocher (repliée) à côté de l'image, dans la fiche et dans PF.3.

## 4. Heures

Rapide 463 h < 500 h : aucun `optional` de plus.

## 5. Chaîne

`syllabus.py check` (0 problème, 1 ⚠️ B4.10) et `build` ; `repo_stats.py --write` ; `build_answers.py --check` vert ; `export_flashcards.py --check` et `--checkpoint 1..6` ; `mermaid_png.py --check` ; `build_pf.py --check` ; `pytest tests/infra` : **1376 passed, 16 skipped**. Notebooks réexécutés : solutions du ch. 27, de CP1 et des six révisions (`--inplace`), puis `build_answers.py` dessus.

## Non fait (détails VL, pour V9)

Films et cartes à trous de CP2-CP4 ; ancres par étape dans le tableau 2026 ; « 0 sur 0 » des propriétés du code ; numérotation 100/101 de 0A/0B dans les révisions ; forme de la réponse de CP3.4 b/e ; dérive du chariot dans `anim_goodhart.gif` ; légende de la figure FGSM de CP5.15.

## Écarts pour PROGRESS

27.R1 retitré et reciblé (même ID ; `recall_from` du ch. 27 : 26 → 25) ; minutes de CP2.3/2.6/2.8, CP3.4/3.5, CP4.2/4.14/4.15 ; `pf.json` + ch. 26 ; révision CP6 : rev8, rev13, rev14, rev16, rev18 remplacées.

## Ligne proposée pour le §22

| 2026-11-29 | **Vérification de la vague V8 (relecteur + apprenant simulé)** : CP4.15, CP5.15, CP6.5, CP6.14 et CP6.1 i re-résolus à l'aveugle (concordent) ; 27.R1 reciblé sur le ch. 25 (espace latent et KL du VAE contre bruit du GAN, même ID, réponses acceptées), `check` n'avertit plus que pour B4.10 ; mots-clés de PARCOURS écrits à la main (`CHAPTER_KEYWORDS`), frises nommées sur chaque morceau ; révision de CP6 alignée sur l'ordre 2026 (B5, B8, ch. 28), bilan des révisions dans `progress.py` ; carte à trous de CP1 repliée et sans réponse lisible ailleurs ; deux cartes image fausses ou révélatrices réécrites ; temps de cinq questions d'examen relevés ; variantes LLM / RAG et génératif outillées (jeu de questions, PF.6 sans entraînement, `recall_at_k`, `frechet_from_features`, check-list en texte). **Règles** : une révision cumulative suit l'ordre de son examen (celle de CP6 interroge B5 et B8, comme lui) ; une carte à trous ne laisse aucune réponse lisible ailleurs sur l'image ; une carte image ne pose pas une question dont la légende ou le titre de l'image donne la réponse. | rapport `docs/audit_s80/rapports/V8/VR.md` |
