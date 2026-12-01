# V11 · VR — relecteur de la vague 11

*Rapport tenu au fil de l'eau (2026-12-01).*

## 0. Échecs de `tests/infra` réglés en premier
- `test_order_2026_is_the_historical_order_up_to_cp5` : le test attend désormais `29 → B10 → B9 → B1 → B7` et `B4 < B11 < 25`.
- `test_order_2026_lines_of_the_fiches_agree_with_the_order` : lignes « Dans l'ordre 2026 » réécrites pour B10 (le second « ch. 29 » tombait après « avant »), B9 (« B10 (le tabulaire moderne) » → « SQL et la table d'entraînement »), B1 (vient après B9), B4 (le chapitre suivant est B11, puis 25), ch. 29 (prépare B10, puis B9 et B1).
- `test_recall_headers_…` : titres des 🔁 B9.R1-R3 en minuscule (contrat `chB9.json`, `build_chB9.py`, les deux notebooks, `06_mes_reponses.md`).
- `syllabus.py build` relancé ; `pytest tests/infra` : 1 487 verts, 16 ignorés.

## 1. Justesse
- **Re-résolu à l'aveugle puis passé dans `wb.checker.check_entry`** (127 réponses, toutes ✅) : 🔁 et ✏️ B9.R1-R3, B9.1-B9.5 ; B10.R1-R3, B10.1-B10.4 ; B11.R1-R3, B11.1-B11.5 ; les neuf réponses courtes de 📄 B3.31. ∂ B9.6, 🧮 B9.7, 🧮 B10.5 (pages, profondeur 4, 24 pages, 5 s / 2,4 ms) et 🧮 B11.5 refaits : d'accord avec le corrigé, variantes comprises (B9.3 p ≈ 0,041 ; B9.4 4,16 / 2,86 ; B9.5 13 914 ; B9.6 c₅ ≈ 1,16).
- **B3.31** (*Attention is all you need*, v7) : N = 6, d_model = 512, h = 8, d_k = 64, BLEU EN-DE big 28,4, f = A, n/d = 0,098, n = d = 512, Vrai : tous certains (figure 1, tableaux 1-3, §3.2). Pistes du 6. justes : 41,8 (résumé, tableau 2) contre 41,0 (§6.1) ; coût du tableau 2 estimé (temps × GPU × débit annoncé) ; 12 h sur 8 P100 (base), 3,5 jours (big). Seul point de mémoire non revérifié ici : le 3,3 × 10¹⁸ FLOPs du modèle de base (je le crois exact). **Corrigé** : un caractère de tabulation dans `$d_{\text{model}}$` de l'énoncé b) (le `\t` avait été interprété), `02_exercices.md`.
- **✋** (fiches B9, B10, B11, §14.9 du ch. 14, annexe d'algèbre linéaire) : tous re-résolus. Corrigés : B11 « 2 points sur 500 » (l'écart, 2,0 points, n'est **pas** plus grand que l'erreur type de 2,05 : « À peine » → « Non, il lui est à peu près égal ») ; B10 « le compte qui fuit » (« égal pour celui qui part » seulement s'il ne revient pas après l'horizon ; « l'écart **est** le label » → « **contient** le label ») ; annexe : titre « cent fois la même matrice » pour une matrice appliquée **dix** fois.
- Nombres des fiches recalculés : erreur standard 4 points (80 % sur 100), Bonferroni 0,005, KV cache de Qwen2.5-0,5B (24 couches, 2 têtes KV × 64, 12 Kio/token, 48 Mio pour 4 096, GQA 14/2 = 7), batch 8/3 = 2,7 req/s, 1,1⁵⁰ ≈ 117, 0,9⁵⁰ ≈ 0,005, LoRA 65 536 = 1/256, ImageNet v2 −11 à −14 points : justes.
- **Notes humaines de B11** : 40 tirées au hasard (graine 11) relues contre la question, les références, la preuve et la réponse. Aucune injuste ; deux limites, laissées telles quelles (les changer déplacerait kappas, 🔮 et réponses enregistrées pour un cas discutable) : `qwen2.5:H16` « on the western border of Surrey » noté 0 (un 1 se défendrait : c'est où se trouve Stoke Moran) et `qwen2.5:H22` « Foul and venomous beast » noté 1 (un 0 se défendrait : l'animal n'est pas nommé) ; elles se compensent. Les questions de Verne posées à l'assistant Holmes sont notées comme des questions sans réponse (2 = « I don't know ») : cohérent sur les 33 notes.
- **Zheng et coll. (2023)** : « over 80% agreement, the same level of agreement between humans » vérifié dans le résumé (arXiv 2306.05685) ; la phrase du 🕰️ reste.

## 2. Cohérence
- B9 cité là où l'on compare deux modèles : ajouté au corrigé de 🏆 14.33 (l'écart à la forêt se juge par l'intervalle apparié, 🔬 8.26, repris en B9) et de 📦 14.34 (trois log-loss à 0,0004 : aucun écart démontrable, voir B9) ; projet final : indice 1 de PF.8 (🔨 B9.13, B9.16, 📈 B9.15) et ligne de `GRILLE.md` « intervalle apparié (voir B9) ». B11 le cite déjà (prérequis, 🔁 B11.R2, 🎯).
- Ordre 2026 : `syllabus.py`, PARCOURS, README, frises (les trois bonus y sont), lignes des fiches (voir §0), 🎯 : cohérents. 🔁 des nouveaux bonus : B9 → 8, 2, 15 ; B10 → 29, 12, 0A ; B11 → B4, B9, B3 : tous en arrière.
- `start_chapter.py B9|B10|B11 --dry-run` copie `eval_stats.py`, `sqltools.py`, `llm_eval.py` ; MANIFEST les contient ; BIBLE §8 a ses trois lignes. Remarque (préexistante, B1 et B7 déjà concernés) : la liste « modules de chapitres précédents absents » suit l'ordre historique (`wb.impl.CHAPTER_ORDER`), donc pour B9 elle cite B2-B8 et 25-28 ; sans effet sur les copies, non changé.
- Glossaire : B10 et B11 avaient leurs termes, **B9 aucun** : 7 termes ajoutés (t corrigé de Nadeau et Bengio, puissance, métrique de garde, arrêt prématuré, A/A test, p-hacking, sur-ajustement au benchmark ; les autres, bootstrap apparié, McNemar, Bonferroni, biais du gagnant, existaient aux ch. 2, 8, B7). Formulaire et index : les trois bonus y sont.
- `tools/build_posters.py` : `re.findall(r"B\d", …)` → `r"B\d+"` (B10 aurait été lu B1) ; `--check` vert.

## 3. Conventions
- ✋ : B9 10, B10 9, B11 11 ; 🎯 présents ; GIF avec PNG jumeau et planche `_pas.png` (B9 ×2, B10, B11 ×2, B2) ; cellule 🎞️ dans les quatre notebooks ; tests `core`/`robust` dans les trois modules ; `challenge_report` dans les trois défis et au ch. 14 ; `untouched` au 🐛 de B9 (ceux de B10 et B11 ne sont pas des fonctions : ⏳ par leurs propres moyens).

## 5. Dépendances
- **statsmodels : reste hors de `requirements.txt`**. Il n'est qu'un oracle de plus (5 tests sur 76, McNemar et puissance, déjà couverts par SciPy) ; il est préinstallé sur Colab ; les tests le sautent proprement : vérifié en le masquant (`sys.modules['statsmodels'] = None`) : 71 verts, 5 ignorés avec la raison. L'ajouter imposerait patsy/formulaic en local pour rien.
- **lightgbm / xgboost** : déjà figés dans `requirements.txt` (BIBLE §4 les prévoit aux ch. 14-15) ; 14.32 (SHAP sur LightGBM) en dépend, 14.34 est facultatif : rien à changer.
