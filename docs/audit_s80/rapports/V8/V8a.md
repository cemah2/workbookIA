# V8a — Navigation et ordre 2026 (A6-01/53/59/T1, A0-16/17, A0-44, outillage du bilan)

## Fait

1. **`ORDER_2026`** (`tools/syllabus.py`) : identique à `ORDER` jusqu'à CP5, puis
   `29 → B1 → B7 → B2 → B3 → B4 → 25 → 27 → B5 → 26 → B8 → 28 → B6 → CP6 → PF`. `ORDER` n'a pas bougé
   (`wb.impl.CHAPTER_ORDER` reste égal). `ORDER_2026_NOTES["28"]` : « B6 n'en demande que la partie A (les hooks,
   ≈ 2 h) ; l'atelier facultatif (parties B à D) se fait quand tu veux ».
   - `order_2026_problems(chapters)` → (erreurs, avertissements), appelée par `validate` (donc par `check` et `build`).
     Erreurs : notion `requires` d'un chapitre, chapitre réuni par un checkpoint (`chapters`), fonction appelée par un
     mini-projet (`miniproject.requires`), prérequis de code placés après dans l'ordre 2026. Avertissements (affichés
     ⚠️ par `check`, sans échec) : prérequis de connaissance et `recall_from` placés après.
   - Avertissements actuels (figés par un test, une nouvelle entrée devient une décision) : **27.R1** (rappel sur
     l'auto-apprentissage du ch. 26) et `recall_from` 26 du ch. 27 ; **B4.10** (⚖️ hors parcours, prérequis 28).
2. **`build`** :
   - `docs/PARCOURS.md` : section « Ordre conseillé 2026 » (ancre `#ordre-2026`) : cinq raisons, la liste, un tableau
     des heures par chapitre et cumulées (complet et rapide), et le rang des Transformers et des LLM : **B3 à la
     551ᵉ heure du complet (322ᵉ du rapide) au lieu de la 619ᵉ (360ᵉ)**, B4 à la 571ᵉ (332ᵉ) au lieu de la 639ᵉ (371ᵉ).
   - `suivi/tableau_de_bord.md` : même tableau dans un bloc `<!-- wb:ordre2026 -->` de l'en-tête (après
     « Progression globale », sans case à cocher, `progress.py` et `start_chapter.py` intacts).
   - README (bloc `parcours`, généré) : « Ordre conseillé : l'ordre 2026 » + lien vers PARCOURS ; l'ordre historique
     reste possible.
   - Frises SVG `docs/figures/frise_{complet,rapide,maths,code}.svg` (A0-16) : une case par chapitre proportionnelle
     à son temps dans le parcours, couleur de partie, checkpoints et PF en noir avec losange, quatre lignes, graduation
     tous les 50 h, légende ; ordre 2026 pour complet et rapide, historique pour maths et code (consigne du brief) ;
     déterministes (aucune date). En tête de chaque parcours de PARCOURS et dans `00_setup/JOUR_1.md`, nouvelle
     section « Ce qui t'attend » (frise du rapide).
   - Listes d'ID repliées (A0-17) : un `<details>` par chapitre, résumé « ch. 18 Rétropropagation (rapide) : N ex.,
     X h — 3 à 5 mots-clés » (`chapter_keywords` : titres courts des exercices les plus longs du parcours, hors 🧠 🔁
     💼 📄 et facultatifs ; `short_title`). Facultatifs (« (facultatif) ») et corrigés à lire dans le repli.
3. **Décision B6 / ch. 28** (coordinateur) : 28 avant B6. Lignes « Dans l'ordre 2026 » réécrites par remplacement
   exact : **B8** (« viennent ensuite le ch. 28 (B6 n'en demande que la partie A, les *hooks*, ≈ 2 h), puis B6… »),
   **28** (« vient après B8 et avant B6, qui ne te demande que sa partie A… ≈ 2 h ; le reste du chapitre se fait avant
   CP6, et l'atelier facultatif (parties B à D…) quand tu veux, avant ou après B6 »), **B6** (« vient après le ch. 28,
   dont il ne demande que la partie A (les hooks de Grad-CAM, ≈ 2 h ; l'atelier facultatif, quand tu veux)… » : ligne
   raccourcie pour rester à 8 997 mots visibles, budget 9 000).
4. **Lignes des treize fiches** vérifiées et testées (`test_order_2026_lines_of_the_fiches_agree_with_the_order`) :
   une seule ligne par fiche, le premier chapitre cité est le prédécesseur immédiat dans `ORDER_2026`, tout ce qui
   est cité avant « prépare / avant / ensuite » vient avant, tout ce qui suit vient après. Les dix autres lignes
   passaient déjà.
5. **`rapide_sections`** ne compte plus les exercices `optional`. ⏩ retirés (remplacement exact) : **ch. 5 §5.1**
   (titre + liste du guide de lecture), **ch. 11 §11.4** (titre + guide), **ch. 28 §28.4.2** (titre ; pas de liste
   dans le guide). Temps de lecture inchangés (fiches converties : la fiche seule compte).
6. **`test_fiche_conventions.py`** : liste `CONVERTED` supprimée, `SHEETS` = les 39 fiches (ordre du contrat hors
   checkpoints) ; nouveau test : toutes publiées, et `syllabus.converted` (marqueur Glassner) vrai exactement pour les
   chapitres du livre (0A, 0B et bonus n'ont pas d'annexe). Le test de jargon parcourt toutes les fiches.
7. `docs/VISUELS.md` et la docstring de `wb.widgets.explore` disaient déjà « un tuple de trois nombres est toujours
   (lo, hi, step), une liste des valeurs discrètes » (V7) : rien à faire.
8. Tests ajoutés (`tests/infra/test_syllabus.py`) : ordre 2026 = historique jusqu'à CP5, 28 avant B6 ; `check`
   refuse B6 placé avant 28 (message « hooks ») ; avertissements connus ; lignes des fiches ; frises à jour,
   déterministes, une case par chapitre dans l'ordre, un losange par checkpoint ; JOUR_1 ; repli lisible de PARCOURS ;
   `rapide_sections` sans facultatifs.
9. Chaîne : `syllabus.py check` (0 problème, 3 ⚠️), `syllabus.py build`, `repo_stats.py --write`,
   `pytest tests/infra` : **1375 passed, 16 skipped** (pic 1,7 Go). Aucun notebook touché.

## Choix

- **B6 / ch. 28** : `requires` réel de B6 = « hooks PyTorch » (from 28) ; aucun prérequis de code vers un exercice du
  ch. 28 (B6.20 dépend de B6.18 et B1), mais le texte de B6 (§ Grad-CAM : « Un hook de passe avant (ch. 28, partie A) »,
  renvois finaux) s'appuie sur 28.11-28.13. Plutôt que d'affaiblir ce `requires`, 28 passe avant B6 (décision du
  coordinateur) ; le coût est nul pour l'apprenant puisque l'atelier (≈ 8 h) est facultatif.
- Soft prereqs et rappels en avertissement, pas en erreur : le brief demande les `requires` et les prérequis de code ;
  un rappel « en avance » se lit avec son corrigé.
- Frises maths/code en ordre historique (consigne). Si le coordinateur préfère l'ordre 2026 partout :
  `FRISE_TRACKS` dans `syllabus.py`, une ligne.

## Bilan A0-44 (heures des parcours)

| Parcours | Avant la passe | Après V8a |
|---|---|---|
| Complet | 923 h (§1.1) | **777 h** |
| Rapide | 553 h (§1.1) | **463 h** |
| Maths | ≈ 564 h (premier PARCOURS conservé, début de V3) | **442 h** |
| Code | ≈ 730 h (idem) | **599 h** |

63 exercices facultatifs (27 h, dont 2 h et 10 exercices du rapide). Le rapide est **sous 500 h** : aucune proposition
de 🛠️ git ou ⚖️ à rendre facultatif (pour mémoire, le rapide garde 18 🛠️ dont 0A.10, 0A.61, 0A.62 et 32 ⚖️, 13 h).

## Écarts pour PROGRESS

- Contrats inchangés (aucun exercice ajouté, retiré, ni rendu facultatif).
- Fiches touchées par remplacement exact : ch. 5 (⏩ §5.1 + guide), ch. 11 (⏩ §11.4 + guide), ch. 28 (⏩ §28.4.2,
  ligne « Dans l'ordre 2026 »), B6 et B8 (lignes « Dans l'ordre 2026 »). `00_setup/JOUR_1.md` : « Ce qui t'attend ».
- Nouveaux fichiers générés : `docs/figures/frise_{complet,rapide,maths,code}.svg`.

## Reste à faire

- **27.R1** (et `recall_from` 26 du ch. 27) : dans l'ordre 2026, le ch. 27 précède le ch. 26 ; le rappel sur le
  self-play se lit en avance. À recibler (même ID, sur un chapitre déjà lu dans les deux ordres, par exemple le ch. 25
  ou le ch. 22) par le propriétaire du ch. 27, avec `--accept` justifié ; puis retirer « 27 » et
  « 27.R1 » de `test_order_2026_warnings_are_the_known_ones`.
- B4.10 (⚖️ hors de tout parcours) cite le ch. 28 : sans effet sur les parcours, laissé en avertissement.
- Bilan chiffré complet de la passe (mots, GIF, widgets, ✋, cartes) : hors de ma part (ligne « bilan », partie
  non outillage).

## Ligne proposée pour le §22 (posée dans BIBLE)

2026-11-29 — Ordre 2026 et navigation (V8a) : `ORDER_2026` (… CP5 → 29 → B1 → B7 → B2 → B3 → B4 → 25 → 27 → B5 → 26
→ B8 → 28 → B6 → CP6 → PF), `ORDER` inchangé ; B6 requiert les hooks : 28 avant B6, seule sa partie A (≈ 2 h) compte,
l'atelier se fait quand on veut ; `check` : erreurs `requires` / checkpoint / mini-projet / code, avertissements
connaissance et rappels ; PARCOURS, tableau de bord, README, frises SVG, listes repliées ; `rapide_sections` sans
facultatifs ; `test_fiche_conventions` sur toutes les fiches.
