# AMÉLIORATIONS : plan de la passe pédagogique (session 80)

*Synthèse des sept audits de la session 80 (A0 transversal, A1 parties 0 et I, A2 partie II, A3 partie III, A4 partie IV, A5 partie V, A6 partie VI, bonus et projet final : ≈ 370 propositions). Ce document est le **contrat des agents constructeurs** : il fixe les invariants, les conventions nouvelles, le backlog fusionné et les huit vagues d'exécution. Les storyboards détaillés des visuels restent dans les rapports d'audit, copiés dans `docs/audit_s80/A0.md` … `A6.md` par la vague 1 (tant que la copie n'est pas faite, ils sont dans `scratchpad/s80/Ax/rapport.md`) ; un pointeur « A5 §2 » désigne la ligne de l'ID dans le tableau du rapport A5, « A5 §3 n° 1 » le paragraphe détaillé.*

## 1. Pourquoi cette passe, et ce que les audits disent d'une seule voix

**Pourquoi.** Le workbook est terminé (29 chapitres, 6 checkpoints, 8 bonus, un projet final) et il a été construit pour accompagner un livre. L'apprenant d'aujourd'hui l'étudie **sans le livre**, seul, 900 heures durant, sur Colab ou un PC sans GPU. Le seul critère de cette passe est la qualité de l'apprentissage : garder tout ce qui est juste et vérifié, et transformer un manuel de référence en un cours qui se **voit**, se **manipule** et **accompagne**. Rien n'est renuméroté, rien n'est supprimé du dépôt : on déplace, on replie, on marque facultatif, on ajoute du mouvement.

### 1.1 Le diagnostic en une page

| Ce que mesurent les audits | Chiffre | Source |
|---|---|---|
| Mots par fiche | 415 600 mots pour 39 fiches, **10 650 en moyenne**, 28 fiches au-dessus de 9 000, maximum 15 430 (0A), 15 300 (ch. 13), 15 140 (ch. 24) ; 1 à 2 h de lecture avant le premier geste | A1 à A6, mesure session 80 |
| Poids du livre | **1 572** occurrences de « le livre » dans les fiches, **190** encadrés « Le livre, corrigé » dans 28 fiches (15 au ch. 27, 12 au ch. 26, 11 aux ch. 11 et 28), des renvois de pages dans chaque paragraphe des ch. 12 à 15 et 21 à 24 ; le ch. 27 enseigne la boucle fausse du livre avant la vraie | A1 §1.6, A2 §1.6, A3 §1.4, A5 §1.4, A6 §1.3 |
| Visuels | **230 PNG** matplotlib (justes, reproductibles, alt text), **0 GIF, 0 widget**, 6 cartes Mermaid invisibles sur Colab ; la première figure du ch. 18 arrive au §18.6 | A0 §1.4-5, tous |
| Arrêts actifs | **11** « avant de lire la suite / devine » dans 39 fiches (0 dans la plupart) ; les mini-exemples sont toujours résolus sous les yeux du lecteur | A1 §1.4, A2 §1.7, A3 §1.6, A4 §1.6, A5 §1.6, A6 §1.2 |
| Heures | parcours complet **923 h**, rapide 553 h ; 0A + 0B = 49 h avant la première prédiction ; partie III 106 h, partie IV ≈ 110 h, partie V 115 h ; l'attention (B3) arrive vers la **700ᵉ heure** du parcours complet, après 36 h de GAN et de deep dream | PARCOURS, A1 §1.5, A3 §5 T7, A4 §1.2, A5 §1.9, A6 §1.4 |
| Paliers | 13.20→13.26 (5 h d'arbre sans victoire), 18 (27 h d'un bloc), 21.15 et 21.31 (90 et 100 min de contrats), 25.38, B3.16, B8.20 (100 à 150 min sans vérification intermédiaire) | A3 §1.7, A4 §1.2, A5 §1.3, A6 §1.6 |
| Premier jour | 8 à 10 manœuvres et trois fenêtres entre la page GitHub et la première cellule de 0A ; la démo télécharge 175 Mo et renvoie vers un syllabus de 126 000 mots | A0 §1.2 |
| Suivi | un tableau de bord de 22 000 mots à cocher à la main ; rien ne se calcule alors que `wb.check` sait ce qui est ✅ ; pas de jalon visible entre deux checkpoints (60 à 120 h) | A0 §1.3, §1.7 |
| Rétention | 967 cartes Anki actives et bonnes, mais verbales (0 carte « calcule », 0 carte image), versos jusqu'à 400 caractères (ch. 13), 25 à 30 cartes par chapitre ; 🔁 qui visent N−1 plutôt que ce qu'on oublie vraiment | A0 §1.6, A3 §1.11, A4 §1.12 |

**Le ressenti d'apprenant, dans les mots des sept rapports** : « tout est là, tout est vrai, tout est vérifié, mais c'est un mur de texte, je ne vois rien bouger, et je dois tout gérer moi-même ». Le risque n'est pas de mal apprendre, c'est de décrocher : avant le ch. 1, au milieu du ch. 9, au ch. 13, au ch. 18, aux ch. 23-24, au ch. 28.

### 1.2 Les forces à ne pas casser

1. **La boucle de retour** : `wb.check` diagnostique sans révéler (signe, facteur 100, arrondi, transposée), 94 à 100 % des réponses ont un message `mistakes` qui dit *où* chercher ; les tests `mylearn` disent l'attendu sur leur première ligne ; les 🐛 enchaînent des diagnostics ; les 🔮 sont verrouillés par `guarded`.
2. **La rigueur du contenu** : conventions tenues d'un chapitre à l'autre, oracles NumPy/PyTorch « au milliardième », corrections du livre justes, 🕰️ sourcés, fils rouges réutilisés.
3. **Les indices en trois niveaux** et la politique « jamais la réponse ».
4. **Les mini-projets et le projet final** : coffre de test, model card, grille sur 20, vrais livrables de portfolio (MP2, MP3, MP5, PF cités comme les meilleurs objets du dépôt).
5. **L'outillage** : cellule de setup unique, `start_chapter.py` qui n'écrase rien, repli sur la référence, figures reproductibles par script, `run_all_notebooks.py`.
6. **Les exemples chiffrés avant la formule**, respectés presque partout (exceptions listées par les audits : SVM marge dure, AdaBoost, Naïve Bayes, champ récepteur, Jacobienne, batchnorm, Adadelta).

Toute modification d'un chapitre repasse la chaîne complète de vérification (§2.1) ; aucune des forces ci-dessus n'est négociable.

## 2. Invariants et conventions

### 2.1 Invariants (décision du coordinateur)

- Les **ID d'exercices sont stables** ; un exercice n'est jamais supprimé ni renuméroté. Il peut devenir **facultatif** (§2.2), changer de parcours, voir son énoncé, ses indices, sa solution ou sa cellule de vérification réécrits.
- Les **stubs `mylearn`** (`templates/mylearn_stubs/`) et `MANIFEST.json` ne changent pas ; le MANIFEST ne fait que grandir (un nouvel exercice 📦 sans stub, comme B4.31, est possible ; un nouveau stub n'est ajouté que par un nouvel ID, jamais modifié).
- **Personne n'écrit dans `mon_travail/`** pendant la génération. Les outils que l'apprenant lance (`wb.check`, `wb.setup`, `tools/progress.py`, `start_chapter.py`) y écrivent **pour son compte, sur sa machine** : la BIBLE §7 le dit explicitement (vague 1).
- **Chaque chapitre modifié repasse toute la chaîne** : `python tools/chapters/build_chXX.py` (ou l'édition des sources), `figures_chXX.py`, `run_all_notebooks.py …05_solutions.ipynb --inplace`, `build_answers.py` (jamais `--accept-answer-changes` sans vérification réponse par réponse), `run_all_notebooks.py …03_notebook.ipynb`, `syllabus.py check` puis `build`, `pytest -q`, `pytest -q --impl=ref`, `export_flashcards.py --check`, `test_terminology.py`, budget FAST_MODE (< 10 min, aucune cellule > 3 min, sur machine calme).
- Les règles « Toujours valable » de `suivi/PROGRESS.md` et le §22 de la BIBLE restent en vigueur ; un conflit se tranche par une ligne au §22.

### 2.2 Le champ `optional` du contrat

**Format** (dans `docs/syllabus/data/chXX.json`, par exercice) :

```json
{"id": "9.23", "type": "🔨", "title": "Lasso par descente de coordonnées", "stars": 3, "minutes": 90,
 "tracks": ["maths", "code"], "optional": true, "optional_why": "forme fermée hors du besoin du MP2"}
```

**Effets** (`tools/syllabus.py`, vague 1) : `optional: true` retire l'exercice du **temps** de tous les parcours (il reste listé, suffixé « (facultatif) » dans le SYLLABUS, PARCOURS, le tableau des exercices du notebook et le tableau de bord) ; `check` refuse un exercice facultatif qui est prérequis de code d'un exercice obligatoire ou cité dans un `requires` de checkpoint ; `optional_why` est obligatoire (une ligne). Un exercice facultatif garde ses tests, sa solution, ses indices et son `wb.check` : il n'est **jamais** supprimé. Dans le notebook, son en-tête porte « ★ … ⏱️ 90 min · *facultatif : …* ».

**Test** : `tests/infra/test_syllabus.py` (champ booléen, `optional_why` présent, aucun facultatif dans une chaîne de prérequis obligatoire, totaux des parcours recalculés sans lui).

### 2.3 Encadré ✋ Arrête-toi

**Format** (BIBLE §14) :

```markdown
> ✋ **Arrête-toi — sujet** — Une question d'une ligne : un calcul de tête, un choix fermé, une prédiction.
> Écris ta réponse avant de lire la suite.
>
> <details><summary>Réponse</summary>
>
> La réponse, et en deux lignes pourquoi (jamais plus).
>
> </details>
```

Règles : **au moins 4 par fiche**, un par concept clé, placé **avant** la formule ou la figure qui répond, jamais sur la même ligne que sa réponse ; en 0A la réponse peut être « tape-le » (Python répond) ; la question ne reprend ni les nombres ni le cas d'un exercice (règle existante des mini-exemples), et ne révèle l'issue d'aucun 🔮. Les mini-exemples déjà présents fournissent la matière : on pose la question, on replie le calcul.

**Test** : `tests/infra/test_fiche_conventions.py` (nouveau, vague 1) : pour toute fiche de la liste `CONVERTED` (grandie à chaque vague), ≥ 4 encadrés `> ✋ **Arrête-toi —`, chacun suivi d'un `<details>` dans les 6 lignes ; `test_terminology.py` connaît le libellé.

### 2.4 Encadré 🎯 Où tu vas t'en servir

**Format**, en tête de fiche, juste après les objectifs d'apprentissage et avant « L'essentiel en 10 lignes » :

```markdown
> 🎯 **Où tu vas t'en servir**
> - **Mini-projet :** MP2.3 : ton `kfold_indices` choisit α ; MP2.6 : le coffre de test que tu scelles ici.
> - **Entretien :** « comment as-tu découpé tes données ? » (💼 E1), « pourquoi pas le score de validation du gagnant ? » (E3).
> - **Métier :** la première question d'un lead data sur un modèle : le protocole, avant le score.
> - **Ce que tu sauras montrer :** une validation croisée écrite à la main et comparée à scikit-learn fold par fold.
> - **Si tu n'as que 20 minutes ce soir :** ✏️ 8.3, 🔮 8.17, les dix premières flashcards.
```

Cinq lignes, toujours ces cinq libellés, dans cet ordre ; les ID cités existent (le test les vérifie contre le syllabus) ; la ligne « 20 minutes » ne cite que des exercices ★ ou ★★ du chapitre.

**Test** : `test_fiche_conventions.py` : présence, les cinq libellés, ID valides.

### 2.5 Budget : ≤ 9 000 mots visibles par fiche

**Règle** : les mots **visibles** d'une fiche (hors contenu des blocs `<details>`) ne dépassent pas 9 000 ; ce qui dépasse va dans une annexe repliée **« Pour aller plus loin »** (démonstrations, formes fermées, variantes d'algorithmes, histoire, curiosités), dans l'annexe Glassner (§2.6) ou est coupé (les coupes de chaque vague sont listées au §4). Les encadrés 🕰️ font 120 mots au plus dans le corps, le reste replié. Le temps de lecture de l'en-tête (125 mots/min) se calcule sur les mots visibles ; `syllabus.py build` reporte séparément « visibles » et « repliés ».

**Format de l'annexe** :

```markdown
<details>
<summary>📚 Pour aller plus loin — sujet (≈ N min)</summary>

…

</details>
```

**Test** : `test_fiche_conventions.py` compte les mots hors `<details>` (≤ 9 000 pour `CONVERTED`, avertissement sinon) ; `syllabus.py` lit le même compteur (`fiche_minutes`).

### 2.6 Annexe « Si tu lis Glassner » et ⚠️ Piège

**Règle** : le corps d'une fiche ne parle du livre qu'**une fois**, dans l'en-tête (« Livre : vol. 1, ch. 18, p. … », une ligne). Tous les encadrés « Le livre, corrigé », le tableau de correspondance sections du livre ↔ sections de la fiche, les renvois de pages et les résumés d'exemples du livre migrent dans une annexe repliée **en fin de fiche** :

```markdown
<details>
<summary>📖 Si tu lis Glassner — chapitre 18 (vol. 1, p. 649-706)</summary>

**Correspondance.** | Livre | Fiche | … (le tableau de l'en-tête actuel)

**Le livre, corrigé.** Les encadrés tels quels, précédés de leur page.

**Coquilles et renvois.** Voir `annexes/errata_livre.md#ch18`.

</details>
```

Les erreurs du livre qui sont de **vrais pièges** (le signe du delta, « plus de données soigne l'underfitting », le dropout « par epoch », la loss idéale d'un GAN à ln 2, C n'est pas une largeur…) restent dans le corps sous la forme `> ⚠️ **Piège classique — sujet** — …`, **sans dire « le livre »**. Les coquilles pures (pagination, légendes, numéros de figures, dates) vont dans `annexes/errata_livre.md` (une table par chapitre : page · ce que dit le livre · ce qu'il faut lire). L'encadré 🕰️ du §14 devient `> 🕰️ **Mise à jour (2026) — sujet** — **En 2018 :** … · **Aujourd'hui :** … · **Faut-il quand même l'apprendre ?** … · *Source :*` (le champ « Le livre : » est renommé). Le type 🎨 s'intitule « Reproduire une figure » ; les titres d'exercices « … du livre » perdent ces deux mots dans le JSON quand le sens le permet (l'ID ne change pas). Les « Ordre conseillé » et « Lecture du parcours rapide » se réécrivent en sections de **la fiche** : la liste ⏩ désigne désormais des sections de la fiche (test existant adapté).

**Test** : pour `CONVERTED`, aucun « Le livre, corrigé » hors de l'annexe ; « le livre » / « Glassner » / « p. NNN » hors `<details>` : une occurrence au plus (l'en-tête) ; l'annexe existe ; chaque chapitre a sa section dans `annexes/errata_livre.md`.

### 2.7 Visuels

La charte est `docs/VISUELS.md` (palette, tailles, nommage `anim_<sujet>.gif` + PNG jumeau, légende « *Regarde… — [version fixe]* », budget < 400 ko, repli statique des widgets, ce qui ne marche pas) ; ce plan ne la redit pas. S'y ajoutent trois règles :

1. **Au moins une animation GIF et un widget par chapitre technique.** Sont dispensés d'animation, non de widget : ch. 1, 11, 29 ; dispensés des deux : B7 (une dispense de plus se justifie au §22). Le GIF vit dans la fiche, le widget dans le notebook (cellule **fournie**, jamais TODO, jamais vérifiée, avant l'exercice qu'elle éclaire, précédée d'un 🔮 quand le geste surprend).
2. **Une figure ou un visuel avant toute formule qui introduit un concept clé** : la première image d'une fiche arrive dans « L'essentiel en 10 lignes » ou juste après (la « carte du chapitre » : souvent une figure existante déplacée, A0-32) ; une section qui ouvre par une formule est réécrite (liste des exceptions par chapitre dans les audits).
3. **Toute figure touchée par une vague reçoit sa légende** d'une ligne (« *À regarder : …* » pour un PNG, « *Regarde… — [version fixe]* » pour un GIF). Pas de passe rétroactive sur les 230 PNG hors de ce cadre.

Les briques partagées de `wb.widgets` (construites en vague 1 depuis les doublons des audits, puis réutilisées) : `lr_explorer` (parabole / vallée : 0B.50, 1.17, 5.19, 18.12, 19), `decoding_explorer` (température, top-k, top-p : 17.19, 22.20, 28.5, B3, B4), `threshold_explorer` (seuil, matrice, ROC/PR, coûts, prévalence : ch. 3, 7, 15, B6 par groupe), `fit_explorer` (degré / α / k / C-γ : ch. 9, 13), `histogram_by_layer` (gain, activation : ch. 16, 17). Les images d'environnement RL (`wb.plot.show_env`, `episode_gif`) arrivent en vague 7.

**Tests** : `test_wb_anim.py`, `test_wb_widgets.py`, `test_repo_structure.py` (image existante, PNG jumeau, lien) existent ; `test_fiche_conventions.py` ajoute : ≥ 1 `anim_*.gif` par fiche convertie non dispensée, ≥ 1 appel `wb.widgets`/`wbw.` dans son notebook, aucune sortie `application/vnd.jupyter.widget-view+json` dans un notebook de solutions.

### 2.8 Flashcards

**Règle** : 15 à 20 cartes par chapitre (les paquets de 22 à 30 sont réduits : une idée par carte, verso ≤ 25 mots, les listes éclatées ou supprimées) ; parmi elles **au moins 3 cartes « calcule »** (recto : un mini-cas chiffré ; verso : le résultat et la ligne de calcul ; tag `dlwb::chXX::calcule`), **au moins 2 cartes « image »** (recto : `<img src="figures/anki_<sujet>.png">` sans légende, une question ; verso : la figure légendée ou le diagnostic ; tag `dlwb::chXX::image` ; le PNG est produit par `figures_chXX.py`), et le tag **`dlwb::entretien`** sur toute carte qui prépare un 💼 (recto : la question du recruteur ; verso : la réponse en 60 secondes, ≤ 25 mots). `export_flashcards.py` copie les médias dans `exports/media/`, avertit au-delà de 25 mots au verso, exporte `--tag entretien` et `--due N` (les 5 cartes clés des ch. N−1, N−3, N−7, sous-paquet « Rappels »).

**Test** : `export_flashcards.py --check` (15 ≤ n ≤ 20 pour `CONVERTED`, tags présents, images existantes, longueur des versos).

### 2.9 Outillage apprenant (vague 1)

- **`mon_travail/suivi/checks.jsonl`** : `wb.check` (et `checked`, `verdict`, `run_pytest_group`) ajoute une ligne `{"id": "18.4", "status": "correct|wrong|pending", "t": "2026-11-28T10:12:03", "chapter": "18", "attempt": 3}` : jamais la valeur, jamais le hash, jamais le message. Écrit seulement si `mon_travail/suivi/` existe (le dépôt de l'apprenant) ; silencieux sinon (notebooks de solutions, tests, génération). Versionné avec `mon_travail/`.
- **Bandeau de reprise** dans `wb.setup()` : « Dernière séance : … · ch. 18 : 14/29 ✅ · Prochain : 18.15 (🔨 ★★★, 45 min) · Bloqué ? `04_indices.md` · Anki : il y a N jours » (date posée par `wb.anki_done()`).
- **L'échec mène à l'indice** : au 2ᵉ ❌ consécutif sur un ID, « 💡 Indice 1 : `chapitres/ch18_backprop/04_indices.md`, Ex 18.4 » ; au 4ᵉ, « Indice 2, puis le tuteur (prompt P8) » ; après ✅ suite à des ❌, « note dans ton journal ce qui t'a débloqué ». Le ⏳ d'une partie 0 dit « réponse papier à reporter depuis `06_mes_reponses.md` ». Jamais la réponse.
- **`tools/progress.py`** : coche les ✅ dans `mon_travail/suivi/tableau_de_bord.md` (sans toucher aux cases cochées à la main), régénère « Progression globale », dessine `mon_travail/suivi/progression.svg` (une barre par partie, losange par checkpoint, « 212 h / 553 h · parcours rapide »), pose 12 badges SVG reliés à une preuve dans `mon_travail/README.md` (créé par `start_chapter.py --init` : « Mon parcours », mini-projets, fonctions `mylearn` qui passent leurs tests) ; `wb.chapter_report("18")` imprime le bilan d'un chapitre.
- **Jour 1** : `00_setup/JOUR_1.md` (45 min, six étapes, captures annotées, « ce que tu dois voir »), la démo tient en 60 s sans téléchargement, finit sur un slider et sur la **première cellule de 0A** (elle lance `start_chapter.py 0A` et imprime le chemin de la copie) ; `00_setup/hello_ml.ipynb` (30 min, aucun TODO : un arbre sur Penguins, dix chiffres MNIST prédits, « voilà ce que tu écriras toi-même aux ch. 13 et 18 »).
- **Révision cumulative** : `checkpoints/partie_N/06_revision.ipynb`, 20 questions courtes `wb.check` (moitié la partie, moitié les précédentes, biais vers les 🔁), à faire une semaine après le dernier chapitre et avant la synthèse ; chaque ❌ renvoie à la section de la fiche. Générateur `tools/chapters/build_revision.py` (vague 1, CP1 en modèle), les cinq autres en vague 8.

**Tests** : `test_wb_check.py` (journal : format, absence de valeur, silence hors `mon_travail/`), `test_tools.py` (`progress.py` sur un `mon_travail/` factice ; cases manuelles préservées), nouveau `test_premier_jour.py` (démo < 60 s hors réseau en FAST_MODE, `start_chapter.py 0A` depuis un dépôt vierge, `check_env.py` annonce la commande suivante, `hello_ml.ipynb` passe « Run all »).

### 2.10 Ordre 2026

`ORDER` de `tools/syllabus.py` ne change pas (clé des ID et des prérequis « antérieurs »). S'y ajoute `ORDER_2026` : `… CP5 → 29 → B1 → B7 → B2 → B3 → B4 → 25 → 27 (allégé) → B5 → 26 → B8 → B6 → 28 (atelier facultatif) → CP6 → PF`. `syllabus.py check` vérifie que tout `requires` (code et connaissances) de chaque chapitre et checkpoint précède dans cet ordre ; `build` publie dans `docs/PARCOURS.md` une section « Ordre conseillé 2026 » (frise SVG par parcours, listes d'ID repliées sous une ligne lisible par chapitre), le README le conseille par défaut, l'ordre historique reste possible ; chaque fiche des ch. 25-29 et B1-B8 reçoit une ligne « Dans l'ordre 2026 : vient après … / prépare … ». Aucun dossier ne bouge. Détails et contraintes : rapport A6 §3 n° 1 et §5 T1.

### 2.11 Annexes nouvelles

- `annexes/errata_livre.md` : toutes les coquilles du livre, par chapitre (§2.6) ; créée en vague 1 (structure + chapitres déjà audités en P5), remplie par chaque vague.
- `annexes/keras_vers_pytorch.md` : tableau Keras 2 du livre · PyTorch · Keras 3, où migrent `keras.json`, `to_yaml`, `predict_classes`, `KerasClassifier`, `fit_generator`/`ImageDataGenerator`, `stateful`, `TimeDistributed`, `return_sequences` (vague 6).
- `annexes/quel_modele_quand.md` : arbres de décision partagés avec leurs figures : quel regroupement (A2-26), quel modèle supervisé (A3-40), quelle activation (A4-48), un réseau ou pas (ch. 20), trois façons de générer (A6-39) ; créée en vague 4, complétée en vagues 5 et 7, citée par les fiches et les synthèses.

### 2.12 Trois conventions de forme retenues des audits

- **Feuille de route** : l'en-tête d'une fiche (« Comment utiliser ce chapitre », ordre conseillé, tableau, « Lire les formules » : 800 à 1 000 mots) devient une check-list de **8 lignes** (objectif en une phrase, temps, six étapes ☐ « lis … → quiz … → papier … → notebook … → entretien → flashcards »), le tableau de correspondance partant dans l'annexe Glassner et « Lire les formules » dans un `<details>` (A1-11, A3-32, A5-40).
- **Partie 0 des notebooks** : déplacée **après** les parties de code (ou à la fin de la partie dont elle vérifie la section), titres en `#### 21.Q1` pour la table des matières de Colab, un Markdown qui annonce « N réponses courtes à reporter » ; les ID et les checks ne changent pas (A1-10, A5-39).
- **Mise en bouche** : en tête du notebook, une cellule fournie, non notée, qui montre la destination en 2 minutes (cinq classifieurs sur Penguins, la frontière d'un réseau qui apprend, une convolution sur une photo) avec la phrase « à la fin du chapitre, tu auras écrit ceci toi-même » ; recommandée à partir de la partie II, obligatoire pour les chapitres de plus de 20 h (A3-13, A4-18, A4-19, A5-41). Les chapitres de plus de 20 h ont aussi un **bilan intermédiaire** (commit, flashcards, auto-évaluation) au milieu (A4-47).
- **Feedback des 🔮 et des défis** : quand une prédiction est fausse, `guarded`/`wb.check` affichent **la valeur mesurée** (« tu as prédit B ; mesuré : 0,03 %, soit C ») puisque l'expérience vient de tourner ; un 🏆 qui échoue imprime un diagnostic (`wb.nbtools.challenge_report` : train/val, paramètres par couche, secondes par epoch, piste conditionnelle), jamais un simple ❌ (A3-46, A5-20, A4-31).
## 3. Le backlog

Un tableau par vague. Colonne « Fait » : `☐` → `☑` par l'agent qui livre (c'est ici que se coche l'avancement). Les ID d'origine sont tous conservés ; une ligne qui en porte plusieurs est une fusion. Impact **F**ort / **M**oyen / **f**aible ; effort **P**etit (< 2 h d'agent), **M**oyen (demi-journée), **G**rand (session ou plus). Colonne « Storyboard » : où lire le détail d'un visuel.

### V1 — Fondations

| Fait | ID | Où | Type | Description | Imp. | Eff. | Storyboard |
|---|---|---|---|---|---|---|---|
| ☑ | V1-00 | `docs/audit_s80/` | navigation | Copier les sept rapports d'audit (`A0.md` … `A6.md`) et `AUDIT_COMMUN.md` dans le dépôt : les pointeurs de ce plan y renvoient | F | P | — |
| ☐ | A0-27, A0-28, A0-29, A0-30, A1-T1, A1-T2, A2-T2, A2-T3, A3-T1, A3-T2, A4-T1, A5-T1, A5-T2, A6-T2, A6-T3 | `src/wb/anim.py`, `src/wb/widgets.py`, `docs/VISUELS.md`, `docs/visuels_demo/` | ajout | **Livré par l'agent INFRA** (session 80) : `wb.anim.gif` déterministe + PNG jumeau, `wb.widgets.explore/compare/stepper/slider_plot` avec repli statique (`WB_STATIC_WIDGETS=1`), `ipywidgets` figé, charte, trois démonstrations, tests. V1 vérifie la livraison et ajoute les briques partagées ci-dessous | F | G | VISUELS.md |
| ☑ | A0-46, A0-47 | `src/wb/plot.py`, `src/wb/figures.py` | ajout | Palette sémantique nommée (`ROLE` : `data`, `model`, `target`, `error`, `forward`, `backward` sur `CATEGORICAL`, documentée dans VISUELS §1) ; factoriser `save`, `fr`, `french_number`, `DPI`, largeurs {6, 9, 12} dupliqués dans chaque `figures_chXX.py`. *V1a : `ROLE` et `wb.figures` livrés ; les scripts `figures_chXX.py` migrent vers `wb.figures` quand une vague les touche* | M | M | A0 §5.3 |
| ☑ | A1-17, A1-27, A1-44, A4-02 | `src/wb/widgets.py` → `lr_explorer` | widget | Brique partagée : parabole 1D (sliders η, x₀, bouton « un pas », facteur 1 − ηa, verdict converge / oscille / diverge) et vallée 2D (x² + 10y² ou gaussienne) ; réutilisée en 0B.50, 1.17, 5.19, 18.12, 19.14 | F | M | A1 §3 n° 5 ; A4 §3 (A4-02) |
| ☑ | A4-13, A5-07, A6-10, A1-20 | `src/wb/widgets.py` → `decoding_explorer(logits, vocab, samples=…)` | widget | Brique partagée : température (log), top-k, top-p ; barres triées, entropie en bits, probabilité du max, continuations précalculées ; réutilisée en 17.19, 22.20, 28.5, B3 §203.9, B4 §204.3 ; version 0B « score → sigmoïde » *(livrée comme `decoding_explorer([score, 0], ["positif", "négatif"])` : la softmax à deux classes est la sigmoïde)* | F | M | A6 §3 n° 8 ; A5 §2 (A5-07) |
| ☑ | A1-36, A2-08, A3-48, A6-13 | `src/wb/widgets.py` → `threshold_explorer` | widget | Brique partagée : seuil sur deux densités de scores, aires TP/FP/FN/TN, matrice 2×2, précision/rappel/F1, point courant sur ROC et PR, sliders prévalence et coûts C_FP/C_FN (marque à t*), variante « un seuil par groupe » (B6) *(livrée par un appel `scores=, labels=` par groupe ; la grille à trois jauges d'équité reste à écrire en V7)* | F | M | A1 §3 n° 2 |
| ☑ | A2-01, A3-04, A3-05, A2-18 | `src/wb/widgets.py` → `fit_explorer` | widget | Brique partagée : un modèle scikit-learn, un ou deux hyperparamètres (degré/α, k, C/γ), la frontière ou la courbe, MSE/accuracy train et validation, case « nouveau tirage » (variance) | F | M | A2 §3 (A2-01) ; A3 §3 n° 2-3 |
| ☑ | A4-05, A4-07 | `src/wb/widgets.py` → `histogram_by_layer` | widget | Brique partagée : 20 mini-histogrammes d'activations par couche selon gain g et activation ; écart-type par couche en log ; part des pentes < 0,05 | F | M | A4 §3 (A4-05, A4-07) |
| ☑ | A0-31, A0-32, A1-15, A1-24, A1-53, A1-54, A1-55, A2-09, A2-12, A2-35, A2-36, A3-01, A3-02, A3-03, A3-14, A3-32, A3-T3, A4-15, A4-17, A4-35, A4-T2, A4-T3, A4-T4, A4-T5, A4-T7, A5-04, A5-16, A5-39, A5-40, A5-T3, A5-T9, A6-02, A6-21, A6-T4, A6-T5, A2-T1, A2-T4, A2-T5, A2-T6 | `docs/BIBLE.md` §11, §12, §14, §15, §22 | réécriture | Inscrire les conventions du §2 (✋, 🎯, budget 9 000, annexe Glassner, ⚠️ Piège sans « le livre », 🕰️ « En 2018 », feuille de route, partie 0, mise en bouche, visuels, flashcards, `optional`, règle `mon_travail/`) ; 🎨 renommé « Reproduire une figure » ; une ligne au §22 | F | M | §2 de ce plan |
| ☑ | A2-T7, A3-T7, A0-44 | `tools/syllabus.py`, `tests/infra/test_syllabus.py`, `tools/nbbuild.py`, `chapter_kit.py` | ajout | Champ `optional` / `optional_why` (§2.2) : durées des parcours, affichage « (facultatif) » dans SYLLABUS, PARCOURS, tableau de bord, tableau du notebook ; compteur de mots visibles / repliés dans `build` | F | M | — |
| ☑ | (nouveau) | `tests/infra/test_fiche_conventions.py` | ajout | Le test des conventions (§2.3 à §2.8) sur la liste `CONVERTED`, vide au départ ; messages qui disent la règle et la fiche fautive | F | M | — |
| ☑ | A0-05, A1-62, A0-03, A0-42 | `src/wb/checker.py`, `src/wb/core.py`, `src/wb/nbtools.py`, `templates/notebook_setup_cell.py` | feedback | `checks.jsonl` + `wb.progress()` (✅/❌/⏳ de la séance) + bandeau de reprise dans `wb.setup()` + `wb.anki_done()` ; règle `mon_travail/` au §7 | F | M | A0 §3 n° 2 |
| ☑ | A0-08, A0-09, A0-38, A0-37, A0-36 | `src/wb/checker.py`, `src/wb/nbtools.py` | feedback | 2ᵉ ❌ → indice 1, 4ᵉ → indice 2 et P8 ; champ facultatif `why` de `record` (« tu sais calculer un delta de sortie ») affiché après ✅ et « premier ✅ du ch. N » ; ⏳ de partie 0 explicite ; `run_pytest_group` imprime « 7/12 tests passent (+3) » ; messages d'erreur Python → ancre de `annexes/erreurs_frequentes.md` | F | M | A0 §3 n° 6 |
| ☑ | A0-06, A0-07, A0-25, A0-24, A0-18 | `tools/progress.py`, `tools/start_chapter.py --init` | navigation | Tableau de bord coché, « Progression globale » calculée, `progression.svg`, 12 badges, `mon_travail/README.md`, `wb.chapter_report` ; le tableau de bord modèle est découpé par partie (`suivi/tdb/partie_N.md`) ou généré | F | M | A0 §3 n° 3 |
| ☑ | A0-01, A0-02, A0-04, A0-39, A0-40, A0-41, A0-48, A1-01, A1-T9 | `00_setup/JOUR_1.md`, `demo.ipynb`, `hello_ml.ipynb`, `COLAB.md`, `check_env.py`, `start_chapter.py` | ajout | Le jour 1 en une page et 45 min ; démo < 60 s sans Fashion-MNIST ni CIFAR-10, slider manchots, dernière cellule → 0A ; `hello_ml.ipynb` ; captures annotées de l'édition dans Colab ; `start_chapter.py` imprime le plan du chapitre en 5 lignes et le chemin de la copie ; `check_env.py` annonce la commande suivante | F | M | A0 §3 n° 1 ; A1 §3 n° 1 |
| ☐ | A0-10 | `00_setup/COLAB.md` | navigation | `wb.colab_link("0A")` par l'API Drive : **à prototyper, à valider sur Colab par l'utilisateur (P6)** avant d'être documenté ; repli = chemin exact (A0-01). *V1d : repli documenté (COLAB.md §2, JOUR_1 étape 6, démo, `start_chapter.py` sur Colab) ; prototype non livré* | F | M | A0 §2 |
| ☑ | A0-11, A0-12, A0-13, A0-14, A0-15, A0-26, A0-45, A1-T10 | `README.md`, `docs/METHODE.md`, `docs/GENERATION.md` | réécriture | README pour l'apprenant d'abord (Commencer, la boucle d'un chapitre en SVG, le plan, les parcours, portfolio ; chiffres/outils/versions en bas) ; METHODE = « comment étudier » (parcours en 5 questions, séance type, semaine type, quand sauter, quand on décroche, « séances » à côté des heures), la génération part dans `GENERATION.md` ; frise « ton portfolio se construit » ; règles d'or de motivation | M | M | A0 §3 n° 9-10 |
| ☑ | A0-19, A0-35 | `suivi/journal.md`, `src/wb/core.py`, `annexes/glossaire.md`, `index_notions.md` | réécriture | Gabarit de journal en 3 champs + `wb.journal()` qui pose une question de rappel tirée des flashcards ; mode d'emploi en 3 lignes en tête du glossaire et de l'index | M | P | A0 §2 |
| ☑ | A0-21, A0-22, A1-57, A2-T9, A3-T4, A4-T4, A5-T7, A6-T8 | `tools/export_flashcards.py`, `annexes/anki.md` | flashcards | Cartes image (médias copiés), longueur des versos, tag `entretien`, `--due`, `--checkpoint N` (paquet de synthèse), plafond 20 et plancher 15 vérifiés par `--check` sur `CONVERTED` ; « le contrat Anki » dans `anki.md` | M | M | §2.8 |
| ☑ | A0-23 | `tools/chapters/build_revision.py`, `checkpoints/partie_1/06_revision.ipynb` | ajout | Le générateur de révision cumulative et le notebook de CP1 en modèle (20 questions, renvois aux sections) | F | M | A0 §3 n° 7 |
| ☑ | A0-33, A1-58, A2-40, A5-44, A6-54, A1-T8 | `tools/mermaid_png.py`, `checkpoints/partie_N/05_synthese.md`, fiches à Mermaid | schéma | Rendu PNG de chaque carte Mermaid (matplotlib ou `mmdc`), posé à côté du bloc source ; les 6 synthèses et les 3 fiches concernées | M | P | — |
| ☑ | A3-46, A3-T5, A5-20, A5-T6, A4-31, A4-32 | `tools/chapters/chapter_kit.py` (`guarded`), `src/wb/nbtools.py` | feedback | Un 🔮 faux affiche la valeur mesurée ; `challenge_report(...)` pour les 🏆 ; `diagnose_steps(ref, mine)` : premier pas qui diverge, écart relatif, motif (tampon non gardé, correction de biais, eps) ; appliqués dans chaque vague | F | M | A5 §3 n° 10 |
| ☑ | A6-02, A5-T5 | `annexes/errata_livre.md` | ajout | Structure (une table par chapitre : page · le livre dit · il faut lire) et les coquilles déjà relevées par les audits P5 ; chaque vague y verse les siennes | F | P | A6 §3 n° 2 |
| ☑ | A0-§6 | `tests/infra/test_premier_jour.py` | ajout | Le test « premier jour » (§2.9) | M | P | A0 §6 |

**Définition du terminé (V1)** : `pytest -q tests/infra` vert ; `syllabus.py check` et `build` verts avec le champ `optional` (aucun exercice encore marqué) ; `docs/visuels_demo/demo_widgets.ipynb` et `00_setup/hello_ml.ipynb` passent « Run all » en repli statique ; la BIBLE porte les conventions et une ligne au §22 ; `CONVERTED` est vide mais le test tourne sur une fiche témoin modifiée à blanc ; `progress.py` testé sur un `mon_travail/` factice ; rien dans `mon_travail/`. **Estimation** : 6 à 8 sessions d'agent (dont 3 déjà faites par INFRA).

### V2 — Parties 0 et I (0A, 0B, ch. 1 à 6, CP1, MP1)

| Fait | ID | Ch. | Emplacement | Type | Description | Imp. | Eff. | Storyboard |
|---|---|---|---|---|---|---|---|---|
| ☑ | conv. | 0A-6 | toutes les fiches | réécriture | Les conventions du §2 : ✋ (≥ 4, les candidats sont dans A1-15/24/55), 🎯, budget, annexe Glassner (19 encadrés, A1-53), feuille de route, partie 0 déplacée, flashcards 15-20 avec calcule/image/entretien. *Relecture VR : les huit fiches dans `CONVERTED` ; 02/04/05 et notebooks des ch. 1-4 et 6 ne parlent plus du livre ; `start_chapter.py` lit la « Feuille de route »* | F | G | A1 §3 n° 3, 7, 10 |
| ☑ | A1-02, A1-03, A1-04, A1-06, A1-07, A1-08, A1-09, A1-61 | 0A | §100.1.1, §100.3.1, §100.8.2, §100.8.4, §100.8.5, §100.8.6, §100.9 | schéma | Les huit schémas de 0A (noyau = mémoire séparée ; frontières entre cases ; étiquettes sur les boîtes ; fenêtre vs copie ; broadcasting en trois panneaux + cas interdit ; `axis` = l'axe qui disparaît ; `reshape` replie / `stack` crée un axe ; `loc` vs `iloc`) : chaque figure **avant** le texte qu'elle remplace à moitié | F | M | A1 §3 n° 4 |
| ☑ | A1-05 | 0A | §100.8.4, 0A.56 | animation | GIF `(n,) − (n,1) → (n,n)` : la ligne se recopie vers le bas, la colonne vers la droite | F | M | A1 §2 |
| ☑ | A1-10, A1-11, A1-12, A1-13 | 0A, 0B | notebook 0A, têtes de fiche, §100.5.3-4, §100.6.5-6, §100.7.2-4, §100.8.8 | navigation | Le notebook 0A s'ouvre sur 0A.13 ; guide de lecture remonté en plan de 12 séances (0A) et 8 (0B) ; sections avancées marquées « 🔭 À lire quand un chapitre te l'indique » et regroupées en fin ; MNIST en ouverture de §100.8 ; 0A.42, 0A.43, 0A.45, 0A.46, 0A.48, 0A.50 `optional` | F | P | A1 §3 n° 7 |
| ☑ | A1-16, A1-21 | 0B | §101.4.3, §101.6.4 | animation | Le produit matriciel (ligne bleue × colonne orange → case) et la somme sur les chemins (la bille dx qui se dédouble, 8 + 3 = 11) : les deux GIF que le ch. 18 réutilise | F | M | A1 §3 n° 8 |
| ☑ | A1-17 | 0B | 0B.49/50 | widget | `lr_explorer` sur les lignes de niveau de x² + 4y² | F | P | A1 §3 n° 5 |
| ☑ | A1-18, A1-19, A1-20, A1-22 | 0B | §101.5.1, §101.1.5, §101.2.5, §101.3.3 | animation + widget | Sécante → tangente (GIF) ; suites géométriques qᵏ (widget, « c'est ce qui arrive à un gradient ») ; sigmoïde et échelle ; produit scalaire et projection | M | P | A1 §2 |
| ☑ | A1-25 | 0B | §101.2.3-4 | ajout | « Pourquoi le ML vit en log » avant les règles (`0.1**1000 → 0.0`) | M | P | — |
| ☑ | A1-26, A1-27, A1-29, A1-30, A1-28 | 1 | §1.2.2, 1.17, §1.2.3, 1.14/1.20, §1.1/§1.8 | animation + widget + schéma + coupe | GIF « prédire / comparer / corriger » (la droite pivote, la loss descend) ; `lr_explorer` après 1.17 ; schéma train/val/test (croix sur test → réglage) ; barres train vs test dans 1.14 ; le panorama 2026 devient une frise, le texte en `annexes/panorama.md` ; anecdotes du livre coupées | F | M | A1 §2 |
| ☑ | A1-31, A1-32, A1-33, A1-34, A1-35 | 2 | dispersion, §2.6, §2.3.2, §2.8.2, §2.7 | réécriture + animation + widget | Variance par la question avant la formule ; GIF du bootstrap (tirage avec remise, histogramme, intervalle) ; widgets μ/σ et corrélation r ; A1-35 (schéma grande dimension) seulement si le budget le permet | F | M | A1 §2 |
| ☑ | A1-36, A1-37, A1-38, A1-39 | 3 | §3.7.10 / 3.20, §3.8, §3.4, §3.7.11 | widget + schéma | `threshold_explorer` (le widget de la partie I) ; l'arbre des 10 000 (fréquences naturelles) ; conditionnelle à trois sliders ; F1 vs moyenne | F | M | A1 §3 n° 2 |
| ☑ | A1-40, A1-41, A1-42, A1-43 | 4 | §4.4, §4.7 / 4.19, §4.5, Au-delà (1) | animation + widget + réécriture + schéma | GIF du mur (exclure, renormaliser, recommencer) ; widget posterior (lancers, prior) ; les planètes remplacées par le dépistage en fréquences naturelles ; échelle log de l'underflow | F | M | A1 §3 n° 6 |
| ☑ | A1-44, A1-45, A1-46, A1-47 | 5 | §5.3 / 5.19, Au-delà (2), §5.4 / 5.20, Au-delà (3) | widget + animation + schéma | `lr_explorer` (bol 1D puis vallée 2D) ; slider du pas h (courbe en V) ; GIF du point selle ; graphe de calcul de Rosenbrock dessiné comme la somme sur les chemins ; l'encadré PyTorch réduit à 5 lignes, 5.21 `optional` | F | M | A1 §3 n° 5 |
| ☑ | A1-48, A1-49, A1-50, A1-51, A1-52 | 6 | §6.4, §6.7, §6.6 / 6.23, §6.8-6.9, Au-delà (1) | réécriture + widget + animation + schéma | L'information par les 20 questions avant −log₂ p ; widget entropie d'une pièce ; GIF de Huffman (file de fusions) ; widget p/q (H, H(p,q), KL, surcoût, bouton « échange ») ; échelle nats ↔ bits ↔ perplexité | F | M | A1 §3 n° 9 |
| ☑ | A1-56 | 2-6 | 🔁 | exercice | Un 🔁 sur trois vise un piège qu'on oublie (ddof, `(n,)` vs `(n,1)`, « indépendants sachant H », pas fixe vs pas de descente) : énoncé changé, ID gardé. *2.R2 `(n,)` vs `(n, 1)`, 3.R1 ddof, 4.R2 indépendants sachant la classe, 5.R3 et 6.R1 pas fixe vs pas de descente* | M | P | — |
| ☑ | A1-60 | MP1 | `README.md` | ajout | La figure finale attendue en tête et une démo en 10 lignes avant les 7 étapes | M | P | — |
| ☑ | coupes | 0A, 0B, 1-6 | voir A1 §4 | coupe | Anecdotes du livre (1 §1.1, 3 §3.4, 4 §4.5, 6 §2) ; tableau du broadcasting et `>>>` réduits de moitié ; doublon sigmoïde/tanh en 0B ; une version de chaque règle de dérivation ; `heapq`/`itertools` → « à lire au ch. 6 » ; `optional` : 0B.7, 0B.46, 2.25 | M | P | A1 §4 |

**Terminé (V2)** : les huit fiches dans `CONVERTED` et vertes au test des conventions ; ≥ 1 GIF et ≥ 1 widget par chapitre (0A : GIF A1-05 + slider broadcasting ou vectorisation remplacé par `axis` interactif si besoin ; 0B : deux GIF + `lr_explorer`) ; toute la chaîne du §2.1 ; `errata_livre.md` rempli pour 1-6 ; `06_revision.ipynb` de CP1 relu après les changements. **Estimation** : 9 à 11 sessions (0A et 0B en deux chacun).

### V3 — Partie II (ch. 7 à 11, CP2, MP2)

| Fait | ID | Ch. | Emplacement | Type | Description | Imp. | Eff. | Storyboard |
|---|---|---|---|---|---|---|---|---|
| ☐ | conv. | 7-11 | fiches, notebooks | réécriture | Conventions du §2 : ✋ (A2-35 donne cinq candidats), 🎯 (A2-12 : vers le MP2, l'E1, le métier), budget, annexe Glassner (36 encadrés, A2-09 : sept deviennent ⚠️ Piège), feuille de route, partie 0 déplacée, sous-titres « Cette fiche accompagne… » → « Ce que tu sauras faire », 🧮 en trois blocs L'idée / La formule / Sur un exemple (A2-36), flashcards 15-20 (A2-38, A2-39 : cartes image `courbes_9_9`, `kmeans_limites`, `donnees_dependantes` ; au ch. 11, retirer Darapti, Hume, Cardboard Box) | F | G | A2 §3 |
| ☐ | A2-04, A2-25, A2-26, A2-14, A2-24 | 7 | §7.5, §7.6 | animation + widget + schéma + coupe | GIF de Lloyd (affectation / déplacement, J décroît) + `stepper` « demi-étape suivante » avec menu de départ (minimum local) ; widget DBSCAN (eps, min_samples) ; arbre « quel regroupement ? » (→ `annexes/quel_modele_quand.md`) ; widget concentration des distances (d → 500, bouton MNIST) ; volume de la boule, hyper-orange, ∂ 7.5, ∂ 7.6, 🎨 7.21 → « Pour aller plus loin » et `optional` | F | M | A2 §3 (A2-04) |
| ☐ | A2-08 | 7 | §7.2.1 | widget | `threshold_explorer` sur la carte des œufs avec coûts C_FP / C_FN et marque à t* | F | P | A2 §2 |
| ☐ | A2-47 | 7 | 7.13 | feedback | Test des distances négatives (« ta matrice contient −3e−13 : clippe à 0 ») | f | P | — |
| ☐ | A2-07, A2-15, A2-16, A2-28, A2-29 | 8 | §8.4, §8.5.1, §8.3, §8.3 encadré, §8.6 | widget + animation + schéma | Widget « optimisme de la sélection » (K, n_val, histogramme du meilleur score) ; GIF rotation des folds (+ variante stratifiée) ; radiographie d'un pipeline avec ses six fuites ; widget erreur type d'une accuracy ; GIF du test par permutation | F | M | A2 §3 (A2-07) |
| ☐ | A2-17, A2-44 | 8 | notebook | exercice | « Le détective des fuites » (six mini-codes, `fuite_x = True/False` + ligne coupable) en 🔬 facultatif si le temps ; 8.23 et 8.25 : boucles fournies, 25 min ★★ | M | M | A2 §2 |
| ☐ | A2-01, A2-30 | 9 | §9.3, 9.12/9.13 | widget | `fit_explorer` degré / log α / nouveau tirage : **le widget canonique de la partie** ; widget courbe d'apprentissage (n) | F | M | A2 §3 (A2-01) |
| ☐ | A2-05, A2-06 | 9 | §9.4, §9.6 | animation | GIF early stopping (curseur, meilleure validation, patience, cadenas) ; GIF « beaucoup de datasets » (faisceau serré loin / faisceau large autour) à la place de deux encadrés 🧮 | F | M | A2 §3 (A2-05/06) |
| ☐ | A2-18, A2-19, A2-37 | 9 | §9.5, §9.6.4, §9.2 | widget + schéma | Chemin de régularisation L1/L2 (α) ; double descente (p/n sur 9.30) ; arbre de diagnostic en 3 questions (repris dans la synthèse CP2 et en flashcard) | M | M | A2 §2 |
| ☐ | A2-10, A2-45 | 9 | fiche entière, 9.31 | coupe | Cœur 9.2-9.6 ; équations normales, Ridge fermé, seuillage doux, norme minimale, posterior d'une droite → « Pour aller plus loin » ; `optional` : 9.7, 9.23, 9.26, 9.27 ; 9.31 ramené à 45 min avec renvoi au MP2 ; cible 15 h | F | M | A2 §4 |
| ☐ | A2-03, A2-20, A2-22, A2-23, A2-48 | 10 | §10.3.1, 10.16, §10.3.2, 10.7/10.23, 10.21/10.22 | animation + widget + coupe + feedback | GIF du perceptron (la droite tourne ; variante XOR qui tourne sans fin) ; widget w1/w2/b sur AND/OR/XOR (second onglet : deux neurones cachés) ; histoire → « Pour la culture » replié, Q3/Q7 fusionnés, 10.11 et ∂ 10.7 `optional`, preuve de convergence repliée ; frontière avant/après dans les 🐛 | F | M | A2 §3 (A2-03) |
| ☐ | A2-02, A2-31, A2-34 | 11 | Au-delà : bandits, `thompson.png`, ordre conseillé | widget + animation + navigation | Le bandit à la main (trois boutons, Q, N, regret en escalier, puis ε et 500 pas) **en premier** dans le chapitre ; GIF Thompson (les Beta se resserrent) | F | M | A2 §3 (A2-02) |
| ☐ | A2-11, A2-32, A2-33 | 11 | §11.2-11.7 | coupe + réécriture + schéma | Recentrer « ce qu'un modèle peut apprendre, et apprendre par essais » : garder 11.2, 11.5, bandits ; 11.3-11.4 en une page ; A/E/I/O, règles, noms médiévaux, Venn, Hume/Kant, Peirce, Holmes → annexe repliée « Logique pour curieux » ; conditionnement opérant → 6 lignes + tableau ; `optional` : 11.3, 11.5, 11.14, 11.15, 11.16, Q7, Q8, Q11, Q12 ; schéma objectif → métrique → loss ; sophismes → quatre cas de data science ; cible 12 h | F | M | A2 §4 |
| ☐ | A2-42 | 7-9, MP2 | têtes de fiche, README | navigation | Vignette floutée de la carte des résidus du MP2 dès le ch. 7 (« voilà ce que tu produiras ») ; teaser du MP2 dans les 🎯 des ch. 8 et 9 | M | P | — |
| ☐ | A2-13 (partiel), A2-T10 | 7-11 | notebooks, fiches des ch. 12-14 | navigation | Partie 0 déplacée et annoncée (§2.12) ; dans les chapitres consommateurs (12-14), une phrase « si tu n'as pas écrit Lasso, la référence est utilisée » là où un exercice devenu facultatif alimente `fallback="ref"` | M | P | — |

**Terminé (V3)** : cinq fiches dans `CONVERTED` ; ch. 9 ≈ 15 h et ch. 11 ≈ 12 h dans le SYLLABUS ; les `optional` passent `syllabus.py check` (aucun n'est prérequis du MP2) ; `errata_livre.md` pour 7-11 ; chaîne du §2.1. **Estimation** : 7 à 8 sessions.
### V4 — Partie III (ch. 12 à 15, CP3, MP3)

| Fait | ID | Ch. | Emplacement | Type | Description | Imp. | Eff. | Storyboard |
|---|---|---|---|---|---|---|---|---|
| ☐ | conv. | 12-15 | fiches, notebooks | réécriture | Conventions du §2 : ✋ (A3-03 : sept candidats), 🎯 (vers MP3, E1-E5, le métier), budget (les quatre fiches dépassent, trois de 50 % : A3-01/02 rendent ≈ 2 000 mots chacune), annexe Glassner (27 encadrés, renvois de pages), feuille de route (A3-32), partie 0 déplacée, mise en bouche (A3-13 : cinq classifieurs sur Penguins ; forêt + HistGB ; `df.info()` ; pipeline sauvegardé et rechargé), flashcards 15-20 à versos ≤ 25 mots, 5 cartes image et 5 `entretien` par chapitre (A3-14), « ⏱️ réponds à voix haute en 60 s » sous chaque 💼 (A3-49) | F | G | A3 §3 n° 1, 7, 9, 10 |
| ☐ | A3-09, A3-19, A3-26, A3-36 | 12 | §12.7.1, §12.5.2, §12.3.1, Au-delà | animation + widget + schéma | GIF « la droite tourne » (variance des projections selon l'angle, avant les trois 🧮) + widget angle ; widget point aberrant (min-max, z-score, robuste) ; one-hot = sommets d'un triangle ; widget perplexité de t-SNE (six cartes précalculées, trustworthiness) | F | M | A3 §3 n° 6 |
| ☐ | A3-27, A3-28 | 12 | §12.4, §12.9 | coupe | Cinq vérifications en cinq phrases autour du bloc de code, anecdotes repliées ; §12.9 en 6 lignes, encadré audio supprimé, ✏️ 12.5 `optional` | M | P | A3 §4 |
| ☐ | A3-42 | 12 | Au-delà (après SQL) | ajout | Section de 300 mots + ✏️ facultatif « feature engineering » (log d'une variable asymétrique, rapports, binning, interactions, « ce qui se calcule d'une ligne seule n'a pas besoin de fit ») : **en dernier dans la vague** | M | P | A3 §2 |
| ☐ | A3-04, A3-05 | 13 | §13.3 / 13.13, §13.4 / 13.16 | widget | `fit_explorer` k (avec l'île de 15 points) et C/γ (bande, vecteurs de support, n_SV) | F | M | A3 §3 n° 2-3 |
| ☐ | A3-06, A3-47 | 13 | §13.5.1, §13.4 | animation | GIF « l'arbre pousse » (coupes candidates, gain, un niveau par image, overfitting dans les niveaux profonds) ; GIF du relèvement (anneaux → paraboloïde → plan) | F | M | A3 §3 n° 4 |
| ☐ | A3-16, A3-17, A3-18, A3-20, A3-35 | 13 | §13.4, §13.6, régression logistique, §13.5.2 | réécriture + widget | Marge par l'exemple à deux points avant ½‖w‖² ; Naïve Bayes par le filtre à trois mots ; widget NB gaussien (σ, prior → un ou deux seuils) ; widget w/b + bouton « un pas de gradient » sur la log-loss ; widget Gini / entropie / taux d'erreur (le cas où le taux d'erreur ne voit rien) | M | M | A3 §2 |
| ☐ | A3-11, A3-33, A3-12 | 13 | partie C, ordre des parties, parcours rapide | navigation + exercice | Casser le palier : 13.25 et 13.26 en prologue du ch. 14 (ID gardés), squelette optionnel de `_build` dans l'indice 0 de 13.24, cellule « 🎉 ton premier split » après 13.22 ; la régression logistique (13.31-13.32) en partie A′ juste après 13.12 ; vrai parcours rapide (29 h → ≈ 18 h : retirer du ⏩ coût/accélérer/HNSW, multi-classe du SVM, arbres de régression, NB multinomial, RGPD) | F | M | A3 §3 n° 8 |
| ☐ | A3-43, A3-45 | 13 | §13.3, §13.7 | coupe | « Accélérer » en trois lignes + note B4 ; RGPD/AI Act → une phrase + renvoi B6 | f | P | — |
| ☐ | A3-07, A3-08, A3-15 | 14 | §14.7, gradient boosting | animation + réécriture | GIF AdaBoost (poids = taille, souche du tour, frontière cumulée) et GIF gradient boosting (F_m qui s'affine, résidus qui s'aplatissent, deux η côte à côte) ; §14.7 inversé : image → récit en 6 lignes → mini-exemple → pseudo-code | F | P | A3 §3 n° 5 |
| ☐ | A3-21, A3-22, A3-37, A3-23 | 14 | §14.2, learning rate, §14.4, bilan | widget + schéma | Widget q/ρ/M du vote ; slider learning rate sur les courbes précalculées de 14.21 ; bouton « tirer un bootstrap » (63,2 %) ; schéma bagging (parallèle) / boosting (série) | M | P | A3 §2 |
| ☐ | A3-50 | 14 | 14.17/14.18 | exercice | « Ta forêt contre celle de scikit-learn » : frontières côte à côte avec **tes** classes | M | P | — |
| ☐ | A3-29, A3-44 | 14 | §14.7, §14.6 | coupe | Droites qui votent → deux phrases, ✏️ 14.2 `optional` ; ExtraTrees fondu dans §14.5 | M | P | A3 §4 |
| ☐ | A3-10, A3-24, A3-25 | 15 | §15.9.7, §15.9.5, Au-delà | schéma | `pipeline_cv.png` refaite (la flèche de fuite ⚡ depuis le fold orange) ; anatomie d'un `Pipeline` (fit vs predict, `step__param`) ; `ColumnTransformer` en image | F | P | A3 §2 |
| ☐ | A3-38, A3-48 | 15 | §15.9.2, seuil et calibration | widget | Grille vs hasard (n_iter, surface) ; `threshold_explorer` sur `MODEL_25` avec coûts FN = 10, FP = 1 | M | P | A3 §2 |
| ☐ | A3-30, A3-31 | 15 | §15.5, §15.7, §15.8, 🕰️ | coupe | Trois sections → un tableau « ce que tu as codé ↔ l'objet scikit-learn ↔ l'attribut » ; 🕰️ ramenés aux changements qui modifient un résultat | M | P | A3 §4 |
| ☐ | A3-39 | 12-15 | 🔁 | exercice | 🔁 qui demandent un calcul de mémoire (gradient de la log-loss, meilleur seuil d'un arbre) | M | P | — |
| ☐ | A3-40, A3-T6, A2-26 | annexe | `annexes/quel_modele_quand.md`, §13.7, synthèse CP3, README MP3 | schéma | Création de l'annexe avec l'arbre « quel modèle quand ? » (tabulaire, texte, explicable, frontière complexe) et l'arbre des regroupements de V3 ; cité trois fois | M | P | A3 §2 |
| ☐ | A3-41 | MP3 | étape MP3.8 | exercice | Livrable « pitch de 3 minutes » (script de 15 lignes), 1 point de la grille | M | P | — |
| ☐ | A3-T7 | 12-15 | SYLLABUS | navigation | Après les coupes, viser ≈ 85 h pour la partie (106 h aujourd'hui) ; vérifier l'en-tête de chaque fiche | M | P | — |

**Terminé (V4)** : quatre fiches dans `CONVERTED` à ≤ 9 000 mots visibles ; ch. 13 rapide ≈ 18 h ; `quel_modele_quand.md` créée ; `errata_livre.md` pour 12-15 ; le CP3 et le MP3 relus (renvois aux exercices déplacés 13.25/13.26) ; chaîne du §2.1. **Estimation** : 7 à 8 sessions.

### V5 — Partie IV (ch. 16 à 20, CP4, MP4)

| Fait | ID | Ch. | Emplacement | Type | Description | Imp. | Eff. | Storyboard |
|---|---|---|---|---|---|---|---|---|
| ☐ | conv. | 16-20 | fiches, notebooks | réécriture | Conventions du §2 : ✋ (A4-35 : onze candidats), 🎯 avec la ligne « 20 minutes » (A4-17), budget, annexe Glassner (les corrections du livre restent utiles : elles deviennent ⚠️ Piège sans « le livre », A4 §4 « ne pas couper »), feuille de route, mise en bouche (A4-18 : le réseau 2-4-4-1 de référence qui apprend les lunes, frontière animée ; A4-19 : la course d'optimiseurs de référence en tête du ch. 19), bilan intermédiaire du ch. 18 (A4-47 : 18a / 18b), flashcards 15-20 avec 5 cartes « calcule » et 3 images (A4-36), 🔁 internes à la partie (A4-37, A4-T5) | F | G | A4 §3 |
| ☐ | A4-07, A4-12, A4-27, A4-20, A4-42 | 16 | évanouissement / 16.23, §16.2, §16.4.1, §16.3 | widget + animation + réécriture + coupe | `histogram_by_layer` (gain g, activation) ; GIF X @ W + b (ligne × colonne, b diffusé) ; la variance d'une somme par l'expérience chiffrée puis ✋ puis démonstration repliée ; synchrone/asynchrone → 150 mots, ✏️ 16.5 `optional`, Q5-Q6 fusionnés ; 🕰️ float32 / bfloat16 / `autocast` (petit, en dernier) | F | M | A4 §3 (A4-07) |
| ☐ | A4-05, A4-13, A4-14, A4-28, A4-48, A4-21 | 17 | §17.6 / 17.21, §17.8 / 17.19, §17.2, Jacobienne, §17.7, §17.3-17.5 | widget + réécriture + schéma + coupe | Slider de saturation (σ des pré-activations, couches, part des pentes < 0,05, facteur restant) ; `decoding_explorer` en version température seule ; widget « combien de coudes ? » (1-n-1 ReLU) ; Jacobienne par le cas K = 2 ; arbre de choix des activations (→ `quel_modele_quand.md`) ; escalier / marches / maxout / ReLU bruitée → un paragraphe + « Pour aller plus loin », ✏️ 17.5 `optional` | F | M | A4 §3 (A4-05) |
| ☐ | A4-01 | 18 | §18.8-§18.10, notebook avant 18.15 | animation | **Le GIF « un gradient remonte le réseau »** sur le réseau X,Y → A,B → C,D de ✏️ 18.4 : passe avant (bleu), deltas de sortie (orange), somme sur les chemins vers A puis B, arêtes épaissies par a_i·δ_j, poids qui bougent, loss qui baisse | F | M | A4 §3 (A4-01) |
| ☐ | A4-11, A4-02, A4-10, A4-06 | 18 | début §18.4.1, §18.11, §18.6, micro-autograd | widget + animation | « Touche un poids, regarde la loss » (8 sliders, arêtes colorées par le signe de ∂L/∂w, bouton « un pas ») ; `lr_explorer` à la place de `pas_parabole.png` ; GIF des petits pas sur la cuvette (tranche et tangente redessinées) ; GIF du graphe de calcul (`backward` en ordre topologique inverse, « += » sur a) | F | M | A4 §3 (A4-11, A4-02) |
| ☐ | A4-15, A4-16, A4-22, A4-26, A4-30, A4-33, A4-40 | 18 | §18.1-18.3, « Lire les formules », §18.2.1 / 18.13, §18.12.9-10, partie 0, 18.22, 18.23 | réécriture + schéma + coupe + exercice | §18.1-18.3 en 400 mots avec ✋ (le coût des différences finies) ; cheat-sheet des formes (X, W, Z, Δ, dW = XᵀΔ, db, dX = ΔWᵀ dessinés à l'échelle ; aussi dans la synthèse CP4) ; méthode lente coupée, 18.13 réduit à c) ; histoire → trois lignes ; ✏️ 18.30 « à trous » nouveau ID (parcours R) avant 18.4 ; générateur de courbes de loss à sliders après 18.22 ; LR range test en fin de 18.23 | F | M | A4 §3 (A4-49 + A4-16) |
| ☐ | A4-03, A4-04, A4-34, A4-49, A4-23 | 19 | §19.2.1 / partie B, §19.5, plannings, §19.5.3-5, §19.3.3 / §19.5.4 | widget + animation + schéma + coupe | Course d'optimiseurs (menu paysage : vallée, selle, Rosenbrock, plateau ; sliders η, μ, β₁, β₂ ; jauges des tampons) + GIF de 60 images dans la fiche ; GIF « ce que voit chaque optimiseur » (jauges b_t, m̂, √v̂ sur un gradient qui alterne) ; widget warmup / cosinus ; schéma de filiation SGD → momentum → Nesterov / Adagrad → RMSprop → Adam → AdamW ; bold driver et Adadelta en une phrase, 19.15 et 19.17 n'exigent plus que les deux premiers (Adadelta en palier 🌟 facultatif) | F | M | A4 §3 (A4-03, A4-49) |
| ☐ | A4-32 | 19 | 19.16-19.18 | feedback | `diagnose_steps` contre `torch.optim` : premier pas qui diverge, motif (tampon, correction de biais, eps) | M | M | A4 §2 |
| ☐ | A4-08, A4-09, A4-50, A4-29, A4-38 | 20 | §20.4.3, §20.4.4 / §20.4.8, résiduel, §20.4.4, PyTorch en pratique | animation + widget + schéma + réécriture | GIF dropout (un masque par passe et par exemple, ×1/(1−p), `eval()`) ; widget batchnorm vs layer norm (grille 6×8, batch 1 → 64, train/eval) ; GIF « la voie directe » (30 blocs, le gradient fond sans résiduel) ; BN par le tableau de ✏️ 20.4 avant les formules ; **tableau mylearn ↔ PyTorch** (`mlp_forward` ↔ `model(x)`, cache ↔ autograd, `opt.step(grads)` ↔ `optimizer.step()`…), repris dans le README du MP4 | F | M | A4 §2 |
| ☐ | A4-24, A4-25, A4-39 | 20 | §20.4.5-20.4.8, §20.5-20.6, §20.8, après 20.23 | coupe + exercice | Aperçus conv/pool/récurrent et zoo des couches → tableau d'une demi-page « nom PyTorch · effet sur la forme · chapitre » ; 🎨 20.21 et ✏️ 20.6 `optional` (VGG16 au ch. 21) ; analogie bancaire → 250 mots ; nouvel exercice 20.32 « regarder les gradients par couche » (hooks, sigmoïdes qui écrasent), parcours M/C, **en dernier** | M | P | A4 §4 |
| ☐ | A4-46, A4-T6 | 16-20 | cellules de vérification | feedback | Replier les cellules de 40-80 lignes dans des helpers `wb.nbtools` (règle en vigueur depuis le ch. 21), à l'occasion de la reconstruction | M | M | A4 §2 |
| ☐ | A4-45 | MP4 | étape MP4.5 | ajout | Animation de la frontière de décision pendant l'entraînement (`wb.anim`) pour le README de portfolio | M | P | — |

**Terminé (V5)** : cinq fiches dans `CONVERTED` ; ≈ 4 h rendues (A4 §3 « coupe coordonnée ») ; le ch. 18 a deux victoires (18a / 18b) ; les nouveaux ID 18.30 et 20.32 dans les JSON et le MANIFEST inchangé ; `errata_livre.md` pour 16-20 ; CP4 relu (cheat-sheet dans la synthèse) ; chaîne du §2.1. **Estimation** : 7 à 8 sessions.

### V6 — Partie V (ch. 21 à 24, CP5, MP5)

| Fait | ID | Ch. | Emplacement | Type | Description | Imp. | Eff. | Storyboard |
|---|---|---|---|---|---|---|---|---|
| ☐ | conv. | 21-24 | fiches, notebooks | réécriture | Conventions du §2 : ✋ (A5-16 : seize candidats ; A5-04 avant la formule du champ récepteur), 🎯 (A5-18 : le ch. 22 ouvre par un 💼 concret, l'encadré « les Transformers ont pris le relais » part en fin ; A5-19 : un vrai « pourquoi » au ch. 23 : « ta `fit()` jusqu'au projet final »), budget (−25 à −30 % des fiches 23-24, −15 % des 21-22), annexe Glassner + `errata_livre.md` (A5-12 : ne restent en ⚠️ que dropout par passe, normalisation ≠ régularisation, test ≠ validation, lr du dropout avec Adam, champ récepteur, convolution dilatée) + `annexes/keras_vers_pytorch.md` (A5-13), renvois de pages hors du corps (A5-50), feuille de route et ordre des ID aligné (A5-40), partie 0 repliée (A5-39), mise en bouche (A5-41 : trois noyaux sur une photo CIFAR-10), flashcards 15-20 dont 4 à 6 cartes image (A5-46) | F | G | A5 §3 n° 6-7 |
| ☐ | A5-01, A5-02 | 21 | §21.3, notebook avant 21.12 | animation + widget | GIF du noyau 3×3 qui glisse sur la grille 7×7 (produits verts/rouges, somme dans la sortie 5×5) ; widget k / stride / padding / dilation sur une grille 9×9 avec la formule des tailles recalculée et la rangée perdue en rouge (la démo INFRA `anim_convolution` est le point de départ) | F | P | A5 §3 n° 1 |
| ☐ | A5-03, A5-14, A5-22, A5-23, A5-25 | 21 | §21.3.3, §21.8, §21.4, §21.3.2, §21.9.2 | animation | Champ récepteur qui s'élargit couche par couche (1 → 3 → 6 → 10) ; « la vue tampon » de la transposée (d'où vient le damier) ; le filtre 3×3×3 qui produit **une** carte ; im2col en mouvement ; la montée de gradient de 21.28 (60 pas) : **choisir deux ou trois** pour rester dans le budget de la fiche, les autres en figure fixe | F | P | A5 §2 |
| ☐ | A5-21, A5-26, A5-48 | 21 | §21.2.2-21.3.1, FGSM, §21.4.2 | schéma | Du neurone à la couche (trois vignettes) ; « une image, trois versions » (x, ε·sign(∇) ×20, x_adv, et le bruit aléatoire qui ne fait rien) ; `stride_pooling.png` du ch. 24 remonté au ch. 21 | M | P | A5 §2 |
| ☐ | A5-24, A5-15 | 21 | avant 21.19, après 21.22 | widget + animation | « Dessine ton filtre » (neuf curseurs, somme des poids, phrase) ; « voir les filtres apprendre » : hook sur `conv1.weight` toutes les 50 mises à jour → grille de huit instantanés + carte d'activation ; le notebook de solutions produit le GIF de la fiche (§21.3.1) | F | M | A5 §3 n° 9 |
| ☐ | A5-09, A5-17, A5-T4 | 21, 22 | notebooks (7 × et 5 × le contrat commun), 21.15, 21.31, `tests/test_ch21_conv.py` | coupe + exercice | Le bloc « Mode d'emploi + Contrat commun » une seule fois ; trois puces de contrat par exercice, les refus dans la docstring ; marqueurs `core` / `robust` (`pytest.ini`, `run_pytest_group(tiers=…)` : « ✅ conv2d juste (6/6) · 🔸 robustesse 4/9, facultative ») ; 21.15 « 45 min + 30 facultatives » | F | M | A5 §3 n° 3 |
| ☐ | A5-08 | 21, 22 | 21.25, 21.26, 21.29, 22.19, 22.28 | exercice | Cellules « 📝 Mon hypothèse » + `wb.check` booléen/lettre **avant** les expériences qui surprennent ; 21.13 et 21.20 restent en ★ échauffement | F | P | A5 §3 n° 4 |
| ☐ | A5-11 | 21, 22 | fin de 21.15 et 22.16, §21.7, §22.7.2 | ajout | « 🪞 Le même calcul, deux écritures » : `mylearn.conv.conv2d` contre `F.conv2d`, `lstm_forward` contre `nn.LSTM` (écart 1e-16, temps) ; tableau « ce que tu as écrit ↔ la ligne PyTorch ↔ ce que PyTorch ajoute » | F | P | A5 §3 n° 8 |
| ☐ | A5-05, A5-06 | 22 | §22.7.2, §22.6 | animation | La cellule LSTM en quatre plans (vannes f, i, o ; le tube additif de c) ; le gradient qui fond pas après pas (× 0,7 → 0,49 → 0,34…, puis 1,2, puis LSTM à f = 0,95) | F | P | A5 §3 n° 2 |
| ☐ | A5-07, A5-27, A5-30, A5-31, A5-29, A5-28 | 22 | §22.9 / 22.20, §22.4, 22.19, GRU, séries, §22.5 | widget + animation + schéma | `decoding_explorer` (T, top-k, bigramme de 22.24) ; GIF de la cellule scalaire (l'ordre compte) ; widget gain de W_hh / biais d'oubli / T sur la norme du gradient ; vignette LSTM et GRU côte à côte ; frise train/val/test avec les fenêtres (la fuite barrée, réutilisée en 22.21 et 22.23) ; renvoi au GIF reshape/permute du ch. 23 | M | P | A5 §2 |
| ☐ | A5-51, A5-54 | 22 | §22.3.1, ✏️ 22.3 | coupe | Une seule analogie (le carnet du comptable) ; 22.3 h) et i) en variante de la solution | f | P | A5 §4 |
| ☐ | A5-10, A5-32, A5-33, A5-38 | 23 | §23.5.1, §23.7 / §23.8.3, 23.27, 23.12 | animation + widget + exercice | **GIF reshape contre permute** (la bande mémoire immobile, le curseur qui saute, l'image aux pixels mélangés), référencé par 21, 22 et 24 ; GIF du jeton qui parcourt la boucle `fit()` (cadenas « sans gradient » à la validation) ; widget patience / min_delta sur `HISTORY_19` ; exercice 🛠️ « lire la documentation PyTorch » (trois questions vérifiées) | F | P | A5 §3 n° 5 |
| ☐ | A5-49, A5-53 | 23 | §23.3.5, 23.28 | coupe | Paragraphe XLA/TorchTPU supprimé ; 23.28 lie `templates/MODEL_CARD.md` au lieu de redécrire | f | P | — |
| ☐ | A5-34, A5-35, A5-36, A5-37 | 24 | §24.2.2 / 24.11, §24.4.6 / avant 24.22, §24.6.2, §24.5.8-10 | widget + animation | Bruit du gradient selon B (nuage de flèches en 1/√B, pas par epoch) ; cases à cocher d'augmentation + « 8 tirages » + `wb.check` sur VerticalFlip ; GIF du bloc résiduel (le pont, lien avec le LSTM) ; GIF `output` contre `h_n` (bidirectionnel double la largeur) | M | P | A5 §2 |
| ☐ | A5-42, A5-52, A5-43 | 24 | §24.5.3-5, §24.2.6, les sept boucles d'entraînement | coupe | Trois sections du livre → dix lignes ; max-norm repliée, ∂ 24.6 (2ᵉ partie) et 24.13 `optional` (parcours M) ; `optional` : 24.24, 24.29 ; 24.30 au parcours C seul ; les énoncés des boucles répétées disent « au ch. 23 tu l'écriras une fois pour toutes », 24.25 réutilise `fit_18` ; cible −20 % | M | M | A5 §4 |
| ☐ | A5-20 | 21, 22, 24 | 21.32, 22.29, 24.31 | feedback | `challenge_report` : train/val, paramètres par couche, secondes par epoch, piste conditionnelle ; pour 22.29, RMSE par phase du cycle et persistance saisonnière | F | M | A5 §3 n° 10 |

**Terminé (V6)** : quatre fiches dans `CONVERTED` ; `keras_vers_pytorch.md` créée et citée ; les tests `core`/`robust` verts en `--impl=ref`, le stub échoue toujours ; `errata_livre.md` pour 21-24 ; CP5 relu ; chaîne du §2.1. **Estimation** : 7 à 8 sessions.

### V7 — Partie VI et bonus (ch. 25 à 29, B1 à B8, MP6)

| Fait | ID | Ch. | Emplacement | Type | Description | Imp. | Eff. | Storyboard |
|---|---|---|---|---|---|---|---|---|
| ☐ | conv. | 25-29, B1-B8 | fiches, notebooks | réécriture | Conventions du §2 sur treize fiches : ✋ (A6-21 : six candidats, au moins un par section ⏩ de plus de 800 mots), 🎯, budget (B3 14 400 → ≈ 11 500 visibles avant repli, A6-26 ; B4 14 800), annexe Glassner et `errata_livre.md` (48 encadrés, dix restent en ⚠️ Piège : ln 2, round en quatre temps, γ, α, ε-greedy/softmax, KL du VAE, AE ≠ ACP, mode collapse, convergence des GAN), ⏩ marqués aussi dans les bonus (A6 §4), flashcards 15-20 avec cartes image (carte d'attention, Goodhart, grille de guidance), 🔁 vers le chapitre historique correspondant (A6-64), ligne « Dans l'ordre 2026 » dans chaque fiche | F | G | A6 §3 n° 2 |
| ☐ | A6-28, A6-29, A6-30, A6-14, A6-32, A6-31, A6-62 | 25 | §25.9.1, §25.5.3 / 25.20, §25.9.2, 25.36, §25.8, §25.2, 25.14 | schéma + widget + animation + coupe | Carte latente AE (trous) vs VAE (disque) avec la grille décodée ; slider t linéaire vs slerp ; GIF de la reparamétrisation (le nuage ε fixe, μ et σ qui bougent) ; slider β sur six VAE FAST précalculés (latents qui s'éteignent) ; vignette débruiteur → diffusion → diffusion latente (réutilisée en B5) ; JPEG/MP3/tigre → 8 lignes ; 25.14 c) raisonnable par un schéma à trous | F | M | A6 §2 |
| ☐ | A6-20 | 25, B3, B8 | 25.38, B3.16, B8.20 | feedback | Trois marches au lieu d'un mur : chaque monolithe découpé en 3-4 cellules `checked` sans changer l'ID (encodeur / reparamétrisation / décodeur / boucle ; attention+résiduel / MLP / bloc ; rollout / avantages / mise à jour / boucle), indices 1-3 alignés | F | M | A6 §3 n° 9 |
| ☐ | A6-04, A6-05, A6-11, A6-36, A6-33, A6-34, A6-15, A6-T6 | 26 | §26.6.4, §26.7 / 26.28-29, §26.5-26.6.1, §26.6.2, `mise_a_jour_q.png`, cellules d'environnement, 26.37-26.38 | animation + widget + schéma | GIF de la remontée des valeurs Q (couloir de 8 cases, un pas par épisode, dégradé γ) ; GIF CliffWalking (rendu `rgb_array`) SARSA bleu / Q-learning rouge + slider ε ; widget α (dents de scie contre moyenne) ; widget ε / τ ; exemple de la mise à jour Q unifié (le max de s′ sur une autre colonne) ; `wb.plot.show_env` et `episode_gif` (CartPole, morpion contre minimax) : **la victoire visible** | F | M | A6 §3 n° 4 |
| ☐ | A6-16, A6-35 | 26 | Au-delà (RL et LLM), §26.3.4, §26.10, §26.5 | coupe | RLHF/DPO/GRPO → 10 lignes + `rlhf_dpo.png` + pointeur B8 ; agents libres/déclenchés, rendu de rayons, construction du L-learning → 2 lignes / 1 phrase / 10 lignes (le widget α fait le reste) ; cible 7 500 mots | F | P | A6 §4 |
| ☐ | A6-06, A6-37, A6-17 | 27 | §27.5, §27.7.2, §27.4.4, §27.2 | animation + widget + réécriture | GIF gaussienne 1D (les faux glissent vers les vrais, D → ½, L_D → 2 ln 2) et GIF de l'anneau (le nuage saute de mode en mode, puis l'écart-type par mini-batch) ; widget discriminateur optimal (D* = a/(a+b), JS) ; **la métaphore du faussaire racontée directement avec la boucle standard**, `quatre_verdicts.png` retirée, `jeu_gan.png` à sa place | F | P | A6 §3 n° 5 |
| ☐ | A6-38, A6-39 | 27 | §27.6.1, §27.7.1, 27.19, 27.21, fin de fiche | coupe + schéma | Gildenblat/6 272 et croissance progressive → 🕰️ de 4 lignes ; 27.19 et 27.21 `optional` (hors de tous les parcours) ; figure « trois façons de générer » (VAE / GAN / diffusion, fidélité-diversité-vitesse) dans `annexes/quel_modele_quand.md`, citée par 25, 27, B5 et la synthèse CP6 | M | P | A6 §4 |
| ☐ | A6-18, A6-40 | 28 | chapitre entier, 28.23 | coupe + animation | **Atelier facultatif** : partie A (hooks, 28.11-28.13, requise par B6) au parcours ; deep dream et transfert de style `optional` ; fiche coupée à ≈ 4 000 mots visibles (§28.2, Gram, décodage, « aujourd'hui »), le reste en « Pour aller plus loin » ; GIF du transfert de style (bruit → résultat, trois losses) comme victoire de l'atelier | F | M | A6 §3 n° 10 |
| ☐ | A6-52 | 29 | Au-delà : auditer un dataset | schéma | Infographie « check-list d'un dataset » (8 cases), reprise dans la synthèse CP6 et PF.3 | M | P | A6 §2 |
| ☐ | A6-46, A6-47 | B1 | B1.21 / §201.6, B1.23 | widget + animation | Slider « images par classe » sur les résultats de B1.21 (from scratch / probe / fine-tuning, barres d'erreur) ; GIF de l'oubli catastrophique (le top-5 ImageNet qui glisse pendant que CIFAR monte) | M | P | A6 §2 |
| ☐ | A6-12, A6-48 | B2 | §202.1 / B2.13-14, §202.3 | widget + animation | Bac à sable tokenizer (texte, GPT-2 / BERT / multilingue, fertilité, prix) ; GIF des fusions BPE (« low lower lowest newer wider ») | F | P | A6 §2 |
| ☐ | A6-03, A6-25 | B3 | §203.2, §203.1 | animation | **L'attention sur une vraie phrase** (« le chat que Marie a adopté dort » : arcs d'épaisseur αᵢⱼ, la carte 7×7 qui se remplit ; une tête du mini-GPT de B3.24) avant Q, K, V ; GIF du goulot puis de l'alignement de Bahdanau | F | M | A6 §3 n° 3 |
| ☐ | A6-22, A6-23, A6-24, A6-27, A6-10 | B3 | B3.13 / §203.2, §203.9, §203.5, §203.8 | widget + animation + schéma | Widget √d_k (histogramme des scores, la ligne d'attention qui devient one-hot, norme du gradient) ; GIF du KV cache (masque qui grandit, lignes réutilisées grisées, compteur n contre n²/2) ; GIF RoPE (l'angle ne dépend que de m − n) ; treemap des paramètres de GPT-2 small et du mini-GPT ; `decoding_explorer` sur le mini-GPT de B3.20 | M | M | A6 §2 |
| ☐ | A6-26 | B3 | §203.10 | coupe | FlashAttention en 🕰️ de 6 lignes, ViT dans l'énoncé de B3.28, lois d'échelle → 🔗 B4 | M | P | A6 §4 |
| ☐ | A6-58, A6-10 | B4 | §204.6 / B4.20, §204.3 | widget | Slider taille de chunk / recouvrement sur des index précalculés (recall@5, MRR : BM25, dense, hybride) ; `decoding_explorer` | M | P | A6 §2 |
| ☐ | A6-19, A6-T9 | B4 | nouvelle section §204.4 bis, nouvel exercice 📦 B4.31 | ajout | **Appels d'outils et agents** : 600 mots, schéma de la boucle (LLM → appel JSON validé → exécution → résultat réinjecté), limites (boucles, injection par le résultat, coût) ; B4.31 : SmolLM2/Qwen de B4.14 avec deux outils (`search_holmes` = le BM25 de B4.17, `calc`), 10 questions, taux d'appels bien formés, un essai d'injection ; 🕰️ de 10 lignes sur les VLM (B4 §204.1) et le MoE (B3 §203.6) ; **dernier item de la vague** (décision 6) ; nouvel ID, MANIFEST en croissance seulement | F | M | A6 §2 |
| ☐ | A6-07, A6-41, A6-42, A6-43, A6-44, A6-45 | B5 | §205.1, §205.5 / §205.3, §205.6 / B5.24-25, §205.7 / B5.26, §205.2 / B5.15, B5.18 / B5.24 | animation + schéma + widget | **GIF bruiter / débruiter** à deux rangées (le chiffre et la spirale qui se noient ; depuis le bruit, x_t et x̂₀ côte à côte) ; le pas DDPM comme barycentre sur un axe 1D ; sliders nombre de pas DDIM / η, guidance w, t et planning linéaire/cosinus (grilles précalculées) ; GIF trajectoires DDPM (agitées) contre DDIM (lisses) | F | P | A6 §3 n° 6 |
| ☐ | A6-13, A6-49, A6-60 | B6 | §206.9 / B6.27, §206.3, §206.6 | widget + animation | `threshold_explorer` à deux groupes (parité, égalité des chances, equalized odds en jauges : on ne met pas les trois au vert) ; GIF de Shapley à trois joueurs (les six ordres, la moyenne des contributions) ; Grad-CAM couche après couche seulement si le budget le permet | F | P | A6 §2 |
| ☐ | A6-08, A6-09, A6-50, A6-51, A6-15 | B8 | §208.7 / B8.26, §208.7, §208.5, §208.3, B8.13 / B8.28 | animation + widget | Courbe de Goodhart tracée en direct (récompense substitut qui monte, vraie qui redescend, trois vignettes du chariot) + schéma de la boucle de la flagornerie ; « un LLM est une politique » (tokens = actions, pénalité KL par token, récompense terminale ; puis DPO côte à côte) ; widget ε / A du clipping PPO (zone de gradient nul) ; GIF baseline (même centre, nuage serré) ; GIF CartPole de l'agent à 0, 20 k, 100 k pas | F | P | A6 §3 n° 7 |
| ☐ | A6-56 | MP6 | README | ajout | Livrable « galerie animée » : GIF d'interpolation slerp (VAE et GAN) par `evaluate.interpolate` | M | P | — |

**Terminé (V7)** : treize fiches dans `CONVERTED` ; ≈ 25 h et 1 h 30 de lecture rendues (ch. 27-28) ; les `optional` passent `check` (28.11-28.13 restent requis par B6) ; B4.31 dans `chB4.json`, SYLLABUS et MANIFEST ; `show_env`/`episode_gif` testés (`gymnasium[classic-control]` vérifié) ; `errata_livre.md` complet ; chaîne du §2.1 sur les treize chapitres (budget FAST_MODE : les widgets travaillent sur du précalculé, `data/precomputed/chXX/` versionné quand c'est petit). **Estimation** : 13 à 15 sessions.

### V8 — Ordre 2026, checkpoints, projet final, bilan

| Fait | ID | Où | Type | Description | Imp. | Eff. | Storyboard |
|---|---|---|---|---|---|---|---|
| ☐ | A6-01, A6-53, A6-59, A6-T1 | `tools/syllabus.py`, `docs/PARCOURS.md`, `README.md`, fiches 25-29 et B1-B8 | navigation | `ORDER_2026`, `check` contre les `requires`, section « Ordre conseillé 2026 » dans PARCOURS, README qui le conseille, ligne « Dans l'ordre 2026 » (déjà posée en V7, vérifiée ici) ; le ch. 29 avant B1, B7 juste après MP5 | F | G | A6 §3 n° 1 ; §5 T1 |
| ☐ | A0-16, A0-17 | `docs/PARCOURS.md` | schéma + réécriture | Frise SVG par parcours (39 chapitres proportionnels au temps, six checkpoints et PF en jalons, générée par `build`) ; listes d'ID repliées sous une ligne lisible par chapitre (3 à 5 mots-clés) | M | M | A0 §2 |
| ☐ | A6-55 | `checkpoints/partie_6/` | exercice | CP6 réécrit pour le bloc « génératif + RL moderne » (25, 27, B5, 26, B8) : + un pas DDPM à la main, + un ratio PPO clippé, − le 📈 deep dream ; MP6 : troisième entrée facultative (le DDPM de B5.29) | M | M | A6 §2 |
| ☐ | A0-23 | `checkpoints/partie_2..6/06_revision.ipynb` | ajout | Les cinq révisions cumulatives restantes avec `build_revision.py` | F | M | A0 §3 n° 7 |
| ☐ | A2-41, A4-44, A5-45 | `01_examen_sujet.md` de CP2, CP4, CP5 | exercice | CP2.9 : « échantillon biaisé ou dérive ? » à la place des syllogismes ; CP4 : une question « dessine la courbe de loss » et une lecture d'histogramme de gradients ; CP5 : 📈 « lire une image » (filtre, carte vide, damier, FGSM), barème redistribué | M | P | — |
| ☐ | A1-58, A2-40, A6-63, A6-T8, A5-T8 | `checkpoints/partie_N/05_synthese.md`, `flashcards_synthese.csv` | schéma + flashcards | Carte mentale « à trous » à redessiner (CP1) ; carte image de la partie II (généraliser, cinq branches) ; les GIF des chapitres liés depuis la synthèse (CP5, CP6 : « le film de la partie ») ; paquet transversal de 20-25 cartes par checkpoint (`export_flashcards.py --checkpoint N`) | M | M | — |
| ☐ | A6-57 | `projets/projet_final/README.md` | ajout | Variantes acceptées : **LLM / RAG** (baseline BM25, recall@k, exactitude citée, contamination) et **génératif mesuré** (distance de Fréchet, mémorisation) | M | P | A6 §2 |
| ☐ | A0-44 | PARCOURS, tableau de bord | coupe | Bilan des `optional` posés par V2-V7 : le parcours rapide sous 500 h ; 🛠️ git répétés et ⚖️ redondants marqués si les vagues ne l'ont pas fait | M | P | — |
| ☐ | A0-34 | `annexes/posters/` | schéma | Un poster A4 par partie (formules, cinq schémas, fonctions `mylearn`), **si le temps** | M | M | A0 §2 |
| ☐ | bilan | `suivi/PROGRESS.md`, `docs/BIBLE.md` §22, ce fichier | navigation | Bilan chiffré de la passe (mots visibles par fiche, GIF et widgets par chapitre, ✋ par fiche, heures des parcours, cartes) comparé au §1.1 ; `CONVERTED` = toutes les fiches ; `test_fiche_conventions.py` sans liste (toutes les fiches) | F | P | — |

**Terminé (V8)** : `syllabus.py check` vert avec `ORDER_2026` ; les six `06_revision.ipynb` passent « Run all » ; CP6 et PF relus par un apprenant simulé en FAST_MODE ; le tableau du §1.1 refait ; une ligne au §22 ; les cases de ce fichier toutes cochées ou reportées au §5. **Estimation** : 4 à 5 sessions.
## 4. Les vagues d'exécution

Les vagues se font **dans l'ordre** : V1 fournit les outils et les tests que V2 à V7 utilisent ; V8 suppose les `optional` et les lignes « ordre 2026 » posés par les vagues précédentes. À l'intérieur d'une vague, un agent constructeur par chapitre (deux pour 0A, 0B, 18, 24), et pour chaque chapitre l'ordre de la décision 6 : **d'abord les visuels et les arrêts actifs, ensuite les coupes et l'annexe Glassner, enfin les ajouts** ; un chapitre dont le temps manque livre ses visuels et ses ✋ et reporte le reste au §5 plutôt que l'inverse. Après chaque chapitre, deux sous-agents indépendants comme pour la génération (BIBLE §19) : l'un re-résout les ✋ et les nouvelles réponses à l'aveugle, l'autre joue l'apprenant sur le notebook en repli statique puis en lisant les légendes des GIF **sans** le texte (la légende doit suffire à savoir quoi regarder).

| Vague | Objectif | Chapitres | Retenu (ID) | Coupes | Terminé | Estim. |
|---|---|---|---|---|---|---|
| **V1** | Fondations : outils, conventions, tests, jour 1, errata | `src/wb`, `tools`, BIBLE, `00_setup`, README, METHODE, annexes, CP1 (révision) | A0-01 à A0-15, A0-18, A0-19, A0-21 à A0-30, A0-33, A0-35 à A0-42, A0-45 à A0-48 ; A1-01, A1-62 ; A3-46, A5-20 (outils) ; A6-02 (annexe) ; les T transversaux de tous les rapports ; les briques `lr_explorer`, `decoding_explorer`, `threshold_explorer`, `fit_explorer`, `histogram_by_layer` | Démo : Fashion-MNIST et CIFAR-10 ; README : « En chiffres », « Outils », « Versions » en bas ; METHODE §1-4, §6-7 → `GENERATION.md` ; tableau de bord monolithique | §3 V1 | 6-8 sessions |
| **V2** | Parties 0 et I : la porte d'entrée, le premier modèle, Bayes et l'information qui bougent | 0A, 0B, 1-6, CP1, MP1 | A1-02 à A1-13, A1-15 à A1-22, A1-24 à A1-34, A1-36 à A1-56, A1-60, A1-61 ; A1-35 si le budget le permet | A1 §4 : anecdotes du livre, 3 500 mots de 0A en « avancé », broadcasting et `axis` réduits de moitié, sigmoïde/tanh, dérivation en un exemple, `heapq`/`itertools`, PyTorch au ch. 5 ; `optional` : 0A.42-43, 0A.45-46, 0A.48, 0A.50, 0B.7, 0B.46, 2.25, 5.21 | §3 V2 | 9-11 sessions |
| **V3** | Partie II : alléger 9 et 11, mettre en mouvement Lloyd, le perceptron, les bandits, la validation | 7-11, CP2 (teasers), MP2 | A2-01 à A2-12, A2-13 (partiel), A2-14 à A2-20, A2-22 à A2-26, A2-28 à A2-39, A2-42, A2-44, A2-45, A2-47, A2-48, A2-T10 | A2 §4 : 36 « Le livre, corrigé », logique formelle du ch. 11 en annexe, conditionnement opérant, maths du ch. 9 en « Pour aller plus loin », géométrie de la grande dimension, histoire du ch. 10, boucles de 8.23/8.25 fournies, sous-titres « accompagne le chapitre » ; `optional` : 7.5, 7.6, 7.21, 9.7, 9.23, 9.26, 9.27, 10.7, 10.11, 11.3, 11.5, 11.14, 11.15, 11.16, 11.Q7, Q8, Q11, Q12 | §3 V3 | 7-8 sessions |
| **V4** | Partie III : sortir Glassner, rendre kNN / SVM / arbres / boosting manipulables, casser le palier de l'arbre | 12-15, CP3, MP3 | A3-01 à A3-33, A3-35 à A3-50 ; A3-42 en dernier | A3 §4 : 27 encadrés et renvois de pages, §12.9, anecdotes Excel, droites qui votent, §15.5/15.7/15.8, archéologie des 🕰️, accélérer/HNSW, RGPD, ExtraTrees, en-têtes de 800-1 000 mots ; `optional` : 12.5, 14.2 ; ne pas couper 15.12 ni les « Au-delà » du ch. 12 | §3 V4 | 7-8 sessions |
| **V5** | Partie IV : le gradient qu'on voit remonter, la bille qu'on voit rouler, deux victoires au ch. 18 | 16-20, CP4 (cheat-sheet), MP4 | A4-01 à A4-40, A4-42, A4-45 à A4-50 ; A4-39 et A4-42 en dernier | A4 §4 : synchrone/asynchrone, escalier/maxout, méthode lente, histoire de la rétropropagation, bold driver/Adadelta, zoo des couches et VGG16, analogie bancaire, 🕰️ > 120 mots ; `optional` : 16.5, 17.5, 20.6, 20.21 ; 19.15/19.17 allégés ; ne pas couper les corrections conceptuelles ni ✏️ 18.4, ∂ 16.7, 18.7, 18.8, 19.5, 20.3-20.4, les 🔮 et les 🏆 | §3 V5 | 7-8 sessions |
| **V6** | Partie V : le noyau qui glisse, la porte qui s'ouvre, le gradient qui fond ; moins de contrats, plus de surprises | 21-24, CP5, MP5 | A5-01 à A5-43 (A5-43 partiel), A5-46, A5-48 à A5-54 | A5 §4 : contrat commun répété, listes de `ValueError`, coquilles, migration Keras → annexe, renvois de pages, XLA, max-norm, §24.5.3-5, 22.3 h-i, « les Transformers ont pris le relais » en tête, robot réparateur, tableau à 5 colonnes ; `optional` : 24.13 (M seul), 24.24, 24.29, 24.30 (C seul) | §3 V6 | 7-8 sessions |
| **V7** | Partie VI et bonus : l'attention, la diffusion, le RL et le RLHF animés ; le ch. 28 en atelier ; agents en dernier | 25-29, B1-B8, MP6 | A6-02 à A6-52, A6-54 (déjà en V1), A6-56, A6-58, A6-62, A6-64 ; A6-60 si le budget le permet ; A6-19 et A6-T9 en dernier | A6 §4 : 48 encadrés, métaphore du faussaire version livre, deep dream et transfert de style hors parcours, 27.19/27.21, RLHF détaillé au ch. 26, JPEG/MP3, agents libres/déclenchés, L-learning détaillé, Gildenblat, FlashAttention/lois d'échelle/ViT dans B3 ; `optional` : 27.19, 27.21, 28.B-D | §3 V7 | 13-15 sessions |
| **V8** | Ordre 2026, checkpoints, projet final, bilan | `syllabus.py`, PARCOURS, README, CP1-CP6, PF | A6-01, A6-53, A6-55, A6-57, A6-59, A6-63 ; A0-16, A0-17, A0-23 (CP2-6), A0-34, A0-44 ; A1-58, A2-40, A2-41, A4-44, A5-45 | — | §3 V8 | 4-5 sessions |

Total grossier : **60 à 70 sessions d'agent**, dont la moitié en visuels. Une vague se livre en un ou plusieurs commits `amélio-VN: …` (un par chapitre), jamais à cheval sur deux chapitres.

## 5. Ce qu'on ne fera pas, et pourquoi

| ID | Proposition | Décision | Pourquoi |
|---|---|---|---|
| A0-43 | Remédiation « générique » pré-remplie | non retenu | La remédiation naît de la correction P9 du travail réel ; des exercices génériques seraient du remplissage (BIBLE §15.8). |
| A0-20 | Niveau d'auto-évaluation proposé par `progress.py` | reporté | Utile seulement quand `checks.jsonl` a vécu quelques parties ; à revoir après V4 avec des données. |
| A0-10 | `wb.colab_link` par l'API Drive | conditionné | Dépend des portées d'autorisation Drive sur Colab : prototypé en V1, documenté seulement après validation par l'utilisateur (P6) ; le chemin exact (A0-01) reste le repli. |
| A1-14 | Slider « boucle Python vs NumPy » | non retenu | Dépend du temps machine (VISUELS §6) : la mesure de 0A.55 suffit. |
| A1-23 | GIF de la loi des grands nombres | non retenu | Impact faible ; le ch. 2 a déjà son GIF (bootstrap) et le budget est d'une ou deux animations par chapitre. |
| A1-59 | Examen blanc de 20 min après le ch. 3 | non retenu | La révision cumulative (A0-23) et le CP1 couvrent le besoin ; un troisième format d'évaluation alourdit. |
| A1-35 | Schéma « un point = une image » | si le budget le permet | Faible ; le widget de concentration des distances (A2-14) dit la même chose au ch. 7. |
| A2-13 | Formulaire `ipywidgets` pour la partie 0 | partiel | L'état d'un widget n'est pas enregistré dans le notebook (VISUELS §6) et « Run all » ne le rejouerait pas ; on retient le déplacement et le repli de la partie 0 (§2.12), pas le formulaire. Les ID des sous-réponses ne changent pas. |
| A2-21, A4-43 | Sliders sur les fonctions d'activation | non retenu | Les galeries statiques (`activations.png`, 17.18) suffisent ; impact faible, et le ch. 17 a déjà deux widgets (saturation, coudes). |
| A2-27 | Clic sur un point du plan (OvR/OvO) | non retenu | Interaction à la souris hors de l'API `wb.widgets` ; `ovr_ovo.png` reste. |
| A2-43 | Garde-fou `git log` et frise du commit du coffre (MP2) | non retenu | Faible ; la règle est déjà dans le cahier des charges et vérifiée par la grille. |
| A2-46 | Section « En une phrase pour l'entretien » par section | non retenu | Doublon des 💼 « réponse en 60 secondes » et des cartes `entretien` (§2.8). |
| A3-34 | Slider d'angle dans la cellule de vérification de 12.22 | non retenu | Doublon du widget A3-09 ; une cellule de vérification ne porte pas de widget. |
| A4-41 | Paysage de loss 2D d'un vrai réseau (Li et coll.) | reporté | Faible impact, effort moyen, coût CPU ; à envisager quand les visuels prioritaires de la partie IV seront livrés. |
| A5-43 | `wb.training.fit` unique pour les ch. 24-29 | partiel | Toucher les contrats de six chapitres pour une redite assumée ; on retient les phrases « c'est la 3ᵉ fois… au ch. 23 une fois pour toutes » et la réutilisation de `fit_18` en 24.25. |
| A5-47 | Variante CNN 1D / TCN contre LSTM | reporté | Ajout de contenu (décision 6), effort moyen ; candidat pour une passe ultérieure si le ch. 22 tient dans son budget. |
| A6-60, A6-61 | GIF Grad-CAM par couche ; slider latence/débit B7 | non retenu (A6-60 si le budget le permet) | Faibles ; B6 a son widget (seuils par groupe) et son GIF (Shapley), B7 est dispensé. |
| A0-31 (rétroactif) | Légende « À regarder » sous les 230 PNG existants | partiel | Appliquée à toute figure touchée par une vague, obligatoire pour les GIF ; pas de passe rétroactive isolée (coût sans lecture critique). |
| A0-32 (strict) | Une figure d'ouverture **nouvelle** par fiche | partiel | Retenu comme règle « une image avant la première formule clé » (§2.7) : le plus souvent une figure existante remontée, pas 39 figures nouvelles. |
| A6-T9 (SSM/Mamba) | Section sur les SSM | non retenu | La mention existante en B3 suffit, dit l'auditeur lui-même ; VLM et MoE tiennent en deux 🕰️ (V7). |
| A4-T7 | Plafond à 6 000-8 000 mots | non retenu tel quel | Le coordinateur fixe 9 000 mots visibles (§2.5) ; descendre plus bas se décidera au bilan V8 avec les chiffres. |

Tout item « reporté » ou « si le budget le permet » est repris dans le bilan de V8 (§3 V8, dernière ligne) : retenu pour une passe suivante ou abandonné, avec une ligne au §22.

## 6. Suivi

1. **Dans ce fichier** : l'agent qui livre coche `☑` la ligne du backlog (et seulement elle) dans le même commit que le chapitre ; un item partiel reste `☐` avec une note en italique à la fin de la description (« *livré sans A3-36* »). La liste `CONVERTED` de `tests/infra/test_fiche_conventions.py` est la source de vérité de l'avancement par fiche.
2. **Dans `docs/BIBLE.md` §22** : une ligne par vague à son ouverture (« Vague VN ouverte : objectif, chapitres, dérogations prévues ») et une à sa clôture (ce qui a été livré, les exceptions accordées : une dispense d'animation, un dépassement de budget justifié, un `optional` contesté). Toute décision prise en cours de vague qui change une convention du §2 passe par une ligne au §22 **avant** d'être appliquée, et ce fichier est mis à jour dans le même commit.
3. **Dans `suivi/PROGRESS.md`** : une section « Vague VN (dates) » au format des sessions (ce qui est fait, les choix, les « toujours valable » nouveaux), et la ligne « Prochaine étape » qui nomme la vague suivante et son premier chapitre ; la section « Côté apprenant » dit ce qui change pour lui (ex. : « le ch. 9 est plus court de 7 h ; ses exercices 9.23, 9.26 et 9.27 sont facultatifs ; relance `start_chapter.py 9` pour la nouvelle version du notebook, tes fichiers ne sont jamais écrasés »).
4. **Chiffres de contrôle** à chaque clôture de vague, reportés dans la section PROGRESS de la vague : mots visibles par fiche, nombre de ✋, de GIF et de widgets par chapitre, cartes par chapitre, heures du chapitre dans les quatre parcours, durée du notebook de solutions sur machine calme. Le tableau du §1.1 est refait en V8.
5. **Commits** : `amélio-V2 ch09: …` (un par chapitre), puis `amélio-V2: clôture` qui met à jour ce fichier, PROGRESS et le §22 ; `git fetch origin main` et rebase avant de pousser (CLAUDE.md).
