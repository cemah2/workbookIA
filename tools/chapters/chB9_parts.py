"""Parts A to E of the chapter B9 notebook: statements and cells (used by build_chB9.py).

A: the variance of a metric (B9.11, B9.12). B: intervals (B9.13 to B9.15). C: tests (B9.16 to B9.19). D: power and
A/B tests (B9.20 to B9.22). E: traps and reporting (B9.23 to B9.26). The code lives in chB9_code.py.
"""

from __future__ import annotations

from chapter_kit import Ex, Part, bug_letters_mistakes, guarded, source_digest_of

import chB9_code as C

TEST = "tests/test_chb9_eval_stats.py"
DIGEST_18 = source_digest_of(C.BUGGY_18, "compare_models_18")

# The predictions of the 🔮 in the solutions notebook: what the experiments measure (checked by `predicted`)
P12 = {"width_ratio": "B", "boot_ratio": "C", "formula": "B"}
P17 = {"few": True, "many": False, "unpaired": False}
P22 = {"peek": "C", "end": "A"}


def mylearn_howto() -> str:
    return ("> **Mode d'emploi mylearn** : ouvre `mon_travail/mylearn/eval_stats.py` (créé par `python tools/start_chapter.py "
            "B9`), lis la docstring, remplace chaque `raise NotImplementedError(...)` de l'exercice par ton code et "
            "**enregistre**. NumPy et la bibliothèque standard suffisent (`math.comb`, `math.erfc`, "
            "`statistics.NormalDist`) ; `scipy.stats` est permis. La première cellule de vérification recharge ta "
            "librairie et l'essaie sur des cas visibles ; la seconde lance les tests de l'exercice. "
            "`python -m pytest tests/test_chb9_eval_stats.py -q` les lance tous dans un terminal.")


def tests_after(ex_id: str, probe: str, keyword: str, n_tests: str, what: str) -> list:
    """The second check cell of a 🔨: the tests of the exercise (explicit test file, -k group, core then robust)."""
    cell = (f"tests_if_written(lambda: {probe}, TEST_STATS, \"{keyword}\", tiers=(\"core\", \"robust\"),\n"
            f"                 ex_id=\"{ex_id}\", waiting=\"⏳ Ex {ex_id} : les tests attendent {what}.\")   # {n_tests}")
    ref = (f"run_pytest_group(TEST_STATS, \"{keyword}\", impl=\"ref\", tiers=(\"core\", \"robust\"), "
           f"ex_id=\"{ex_id}\")   # {n_tests}")
    return [("check", "from wb.nbtools import tests_if_written\n" + cell), ("solution", ref)]


def letters_record(ex_id: str, answer: str, hints: dict, prediction: bool = False) -> str:
    """wb.record of a letter answer, one message per group of wrong letters."""
    grouped = {}
    for letter, message in hints.items():
        if letter != answer:
            grouped.setdefault(message, []).append(letter)
    value = lambda ls: f'"{ls[0]}"' if len(ls) == 1 else "{" + ", ".join(f'"{x}"' for x in ls) + "}"
    entries = ", ".join(f'"{message}": {value(ls)}' for message, ls in grouped.items())
    return f'wb.record("{ex_id}", "{answer}", mistakes={{{entries}}}' + (", prediction=True)" if prediction else ")")


def bool_record(ex_id: str, answer: bool, hint: str, prediction: bool = False) -> str:
    return (f'wb.record("{ex_id}", {answer}, mistakes={{"{hint}": {not answer}}}'
            + (", prediction=True)" if prediction else ")"))


# =====================================================================================================================
PART_A = Part("A", "La variance d'une métrique",
              "Un score de test est un nombre tiré au hasard : un autre test, une autre graine, un autre découpage "
              "l'auraient changé. Tu mesures d'abord de combien, source par source (B9.11), puis tu prédis comment "
              "réagit la largeur d'un intervalle bootstrap quand on change la taille du test ou le nombre de "
              "rééchantillons (B9.12). Au ch. 2, tu as calculé l'erreur type d'une moyenne et ton premier bootstrap ; au "
              "ch. 8, tu as vu qu'un écart de un ou deux points sur quelques centaines d'exemples ne prouve rien : ici, "
              "tu le chiffres.\n\n"
              "La cellule suivante charge les outils de tout le notebook : le découpage figé de California **classée** "
              "(`eval_data.california()` : la classe 1 dit que le prix du district dépasse la médiane ; 15 480 districts "
              "d'entraînement `X_TRAIN`, `Y_TRAIN`, 2 000 de test `X_TEST`, `Y_TEST`, 1 000 de validation, et les "
              "5 160 districts mis de côté `CAL.X_pool`), puis les deux modèles du chapitre, entraînés une fois : "
              "`MODEL_A`, un `HistGradientBoostingClassifier` (ch. 14), et `MODEL_B`, une forêt aléatoire de 60 arbres. "
              "`PRED_A`, `PRED_B` sont leurs classes prédites sur le test, `PROBA_A`, `PROBA_B` leurs probabilités de "
              "la classe 1, `CORRECT_POOL` vaut 1 là où A a raison sur les 5 160 districts mis de côté. `accuracy(y, p)` "
              "est la part de prédictions justes ; `pts(x)` écrit une part en points.",
              given=C.TOOLS_A, exercises=[
    Ex("B9.11", "🔬", 2, 25, "D'où vient la variance d'une accuracy : graine, découpage, taille du test",
       "mesurer la dispersion d'une accuracy selon sa source, et la comparer à l'erreur standard √(p(1 − p)/n).",
       "ch. 8 (découpages) · ch. 14 (gradient boosting) · fiche §209.1 (« Trois sources de variance », « L'erreur "
       "standard d'une accuracy »)", thread="California", tracks="C",
       body=r"""Avant tout, la **mise en bouche** (cellule fournie juste au-dessus de cet énoncé) : elle montre en deux minutes la destination du chapitre, la phrase qu'on écrit à la fin. À la fin du chapitre, tu auras écrit ceci toi-même.

**Contrat** des trois fonctions de la cellule suivante :
- `seed_spread_11(seeds)` : pour chaque graine `s`, un `HistGradientBoostingClassifier(max_features=0.5, random_state=s)` (chaque arbre ne voit qu'une moitié des features tirée au hasard : la graine compte) ajusté sur `(X_TRAIN, Y_TRAIN)`, puis son accuracy sur `(X_TEST, Y_TEST)` ; un tableau de `len(seeds)` nombres ;
- `split_spread_11(seeds)` : pour chaque graine `s`, `train_test_split(X_ALL, Y_ALL, test_size=2000, random_state=s, stratify=Y_ALL)`, un `HistGradientBoostingClassifier(max_features=0.5, random_state=0)` ajusté sur la partie d'entraînement et noté sur les 2 000 exemples de test ;
- `size_spread_11(correct, n, n_draws, seed)` : `correct` vaut 1 là où un modèle **fixé** a raison ; avec `rng = np.random.default_rng(seed)`, pour chacun des `n_draws` tirages, dans l'ordre, `rng.choice(len(correct), size=n, replace=False)` puis la moyenne de `correct` sur ces exemples ; un tableau de `n_draws` accuracies.

La cellule de vérification compare tes trois fonctions à une référence (6 graines, 6 découpages, puis 300 tests de 100, 400 et 1 600 exemples tirés de `CORRECT_POOL`), affiche l'écart-type de chaque source en points à côté de $\sqrt{p(1-p)/n}$, vérifie celui des tests de 400 exemples (`wb.check`, rien à taper) et trace les cinq nuages (≈ 10 s).

Dans tes notes : range les trois sources de la plus faible à la plus forte. Laquelle domine pour un test de 2 000 exemples ? Que mesure vraiment l'écart-type des découpages, qui change à la fois l'entraînement et le test ? La formule $\sqrt{p(1-p)/n}$ prédit-elle bien l'écart-type des tests de 100, 400 et 1 600 exemples ? Un collègue annonce « +0,5 point » avec une seule graine et un seul découpage : qu'en dis-tu ?""",
       todo=C.TODO_11, check=C.CHECK_11, solution=C.SOLUTION_11 + "\n\n\n" + C.CHECK_11, record=C.RECORD_11),

    Ex("B9.12", "🔮", 1, 10,
       "Prédire : quatre fois plus d'exemples de test, seize fois plus de rééchantillons, que devient l'intervalle ?",
       "prédire ce qui rétrécit un intervalle bootstrap, et ce qui ne le rétrécit pas.",
       "Ex B9.11 · fiche §209.1 (« L'erreur standard d'une accuracy ») et §209.2 (« Rééchantillonner les exemples du "
       "test ») · l'animation « l'intervalle qui se resserre »", thread="California", tracks="C", hypothesis=True,
       body=r"""L'expérience calcule la **largeur** de l'intervalle bootstrap à 95 % (percentile) de l'accuracy du modèle A, avec `boot_width_12(correct, n_boot)` (donnée), sur les 500 premiers exemples du test puis sur les 2 000, avec 250 puis 4 000 rééchantillons, et la compare à la largeur de l'intervalle normal $2 \times 1{,}96\sqrt{p(1-p)/n}$. **Avant d'exécuter**, écris tes trois prédictions :
- a) `width_ratio_12` : largeur avec 500 exemples divisée par largeur avec 2 000 : `"A"` ≈ 4 ; `"B"` ≈ 2 ; `"C"` ≈ 1 ; `"D"` ≈ 1/2 ;
- b) `boot_ratio_12` : sur les mêmes 2 000 exemples, largeur avec `n_boot = 4000` divisée par largeur avec `n_boot = 250` : `"A"` ≈ 1/4 ; `"B"` ≈ 1/2 ; `"C"` ≈ 1 ;
- c) `formula_12` : sur les 2 000 exemples, largeur bootstrap divisée par $2 \times 1{,}96\sqrt{p(1-p)/n}$ : `"A"` nettement plus large (rapport > 1,1) ; `"B"` à peu près la même (0,9 à 1,1) ; `"C"` nettement plus étroite (< 0,9).

La cellule d'expérience n'affiche rien tant que tes trois prédictions ne sont pas écrites ; elle les vérifie à la fin. Rien n'y dépend de ton code.

Dans tes notes, après coup : pourquoi augmenter `n_boot` ne rend-il pas le résultat plus sûr ? Que faudrait-il pour diviser la largeur par 10 ? Quand la formule normale cesse-t-elle d'être une bonne approximation (pense à une accuracy de 99,5 % sur 200 exemples) ?""",
       given=C.GIVEN_12, todo=C.TODO_12,
       solution=(f'width_ratio_12, boot_ratio_12, formula_12 = "{P12["width_ratio"]}", "{P12["boot_ratio"]}", '
                 f'"{P12["formula"]}"'),
       record="\n".join([
           letters_record("B9.12a", P12["width_ratio"], {
               "A": "la largeur suit 1/√n, pas 1/n : quatre fois plus d'exemples ne la divisent pas par quatre",
               "C": "la largeur dépend de n : relis les deux largeurs affichées",
               "D": "plus d'exemples donnent un intervalle plus étroit, pas plus large"}, prediction=True),
           letters_record("B9.12b", P12["boot_ratio"], {
               "A": "n_boot ne change que la précision du calcul des percentiles, pas l'incertitude du test",
               "B": "n_boot ne change que la précision du calcul des percentiles, pas l'incertitude du test"},
               prediction=True),
           letters_record("B9.12c", P12["formula"], {
               "A": "lis le rapport bootstrap / formule affiché par l'expérience",
               "C": "lis le rapport bootstrap / formule affiché par l'expérience"}, prediction=True)]),
       after=[("code", guarded(C.EXPERIMENT_12, ["width_ratio_12", "boot_ratio_12", "formula_12"],
                               "⏳ Ex B9.12 : écris d'abord tes trois prédictions dans la cellule précédente.",
                               measured=C.MEASURED_12))]),
])

# =====================================================================================================================
PART_B = Part("B", "Intervalles par bootstrap",
              "Tu écris les deux bootstraps de ta librairie (B9.13), tu les appliques à quatre métriques des deux "
              "modèles (B9.14), puis tu lis un graphique d'intervalles où les intervalles des deux modèles se "
              "chevauchent alors que leur différence appariée n'en est pas moins nette (B9.15). La cellule suivante "
              "définit les exemples des docstrings (`Y_DOC`, `A_DOC`, `B_DOC`), `boot_reference`, une transcription "
              "des tirages de la docstring qui sert de référence aux vérifications, et `three`, qui contrôle qu'un "
              "bootstrap rend bien trois nombres.",
              given=C.DOC_DATA, exercises=[
    Ex("B9.13", "🔨", 2, 35, "bootstrap_ci et paired_bootstrap_diff",
       "écrire l'intervalle bootstrap percentile d'une métrique quelconque, puis celui de la différence appariée de "
       "deux modèles.",
       "✏️ B9.2 · ch. 2 (bootstrap) · fiche §209.2 (« Rééchantillonner les exemples du test », « N'importe quelle "
       "métrique », « La différence de deux modèles : apparier »)", tracks="R, M, C", mylearn="eval_stats.py",
       body=mylearn_howto() + r"""

**Contrat** de `bootstrap_ci(metric_fn, y_true, y_pred, n_boot=1000, seed=0, alpha=0.05)`, qui rend `(estimate, low, high)` :
- `rng = np.random.default_rng(seed)` ; pour chacun des `n_boot` rééchantillons, **dans l'ordre**, `index = rng.integers(0, n, size=n)` (un appel par rééchantillon) et `metric_fn(y_true[index], y_pred[index])` ;
- `estimate` = `metric_fn(y_true, y_pred)` sur **tous** les exemples (pas la moyenne des rééchantillons) ; `low`, `high` = `np.percentile` des valeurs à $100\,\alpha/2$ et $100(1 - \alpha/2)$ ;
- `y_pred` peut être `(n,)` ou `(n, k)` (des probabilités) : on rééchantillonne des **lignes** ; listes acceptées, entrées jamais modifiées ;
- `ValueError` si `y_pred` n'a pas une ligne par exemple, s'il y a moins de 2 exemples, si `n_boot < 1` ou si `alpha` n'est pas dans $]0, 1[$.

**Contrat** de `paired_bootstrap_diff(metric_fn, y_true, pred_a, pred_b, n_boot=1000, seed=0, alpha=0.05)`, qui rend `(diff, low, high)` : les mêmes tirages, **le même** `index` pour les deux modèles, la valeur d'un rééchantillon étant `metric_fn(y[index], a[index]) - metric_fn(y[index], b[index])` ; `diff` = A − B sur tous les exemples ; `ValueError` en plus si `pred_a` et `pred_b` n'ont pas la même forme.

La première cellule de vérification essaie tes fonctions sur les exemples de la docstring, regarde ce que reçoit `metric_fn`, les compare à `boot_reference` sur le test de California (A seul, puis A − B), vérifie qu'un modèle comparé à lui-même donne `(0, 0, 0)` et trois refus. La seconde lance les tests de l'exercice (`-k "test_bootstrap_ci_ or test_paired_bootstrap_diff_"`), le cœur d'abord, puis la robustesse (facultative pour continuer).

Dans tes notes : pourquoi l'estimation est-elle la métrique sur tout le test et pas la moyenne des rééchantillons ? Que donnerait un bootstrap apparié écrit avec deux `index` différents (B9.18 y revient) ? Pourquoi les tests peuvent-ils exiger les mêmes nombres exacts que leur référence ?""",
       check=C.RELOAD + C.CHECK_13, solution=C.CHECK_13,
       after=tests_after("B9.13", "mylearn.eval_stats.bootstrap_ci(accuracy, [1, 0], [1, 1], n_boot=1)",
                         "test_bootstrap_ci_ or test_paired_bootstrap_diff_", "34 tests",
                         "tes fonctions bootstrap_ci et paired_bootstrap_diff")),

    Ex("B9.14", "📦", 2, 30,
       "Quatre métriques, quatre intervalles : accuracy, F1 et AUC sur California classée, RMSE sur California",
       "construire les intervalles bootstrap de quatre métriques pour deux modèles avec ta librairie.",
       "Ex B9.13 · ch. 3 (F1, AUC) · ch. 15 · fiche §209.2 (« N'importe quelle métrique »)", thread="California",
       tracks="R, C",
       body=r"""La cellule donnée ajuste deux modèles de **régression** du prix (`HistGradientBoostingRegressor` et une forêt aléatoire de 60 arbres) et rend leurs prédictions sur le test, `REG_A` et `REG_B`, à comparer au vrai prix `R_TEST` ; `ROWS_14` fixe l'ordre des huit lignes. **Contrat** :
- `rmse_14(y_true, y_pred)` rend la racine de l'erreur quadratique moyenne, un `float` ;
- `intervals_14(n_boot=1000, seed=0)` rend un `DataFrame` de 8 lignes dans l'ordre de `ROWS_14`, de colonnes `metric`, `model`, `estimate`, `low`, `high` : les intervalles de **ta** `mylearn.eval_stats.bootstrap_ci(metric, vérité, prédictions, n_boot=n_boot, seed=seed)` sur le test, avec `accuracy_score` et `f1_score` sur `PRED_A` et `PRED_B`, `roc_auc_score` sur `PROBA_A` et `PROBA_B` (des probabilités, pas des classes), `rmse_14` sur `REG_A` et `REG_B` contre `R_TEST`.

La cellule de vérification essaie `rmse_14` sur 50 valeurs au hasard, appelle `intervals_14(n_boot=200, seed=1)` et compare chaque ligne à `boot_reference`, puis affiche ta table complète (1 000 rééchantillons, ≈ 6 s) et vérifie deux bornes (`wb.check`, rien à taper).

Dans tes notes : quelle métrique a l'intervalle le plus étroit, relativement à sa valeur, et pourquoi l'AUC, qui utilise les probabilités, est-elle plus stable que l'accuracy ? L'intervalle de la RMSE est-il symétrique autour de l'estimation ? Pourquoi `roc_auc_score` sur des classes prédites serait-il une erreur ?""",
       given=C.GIVEN_14, todo=C.TODO_14, check=C.CHECK_14, solution=C.SOLUTION_14 + "\n\n\n" + C.CHECK_14,
       record=C.RECORD_14),

    Ex("B9.15", "📈", 2, 15, "Lire un graphique d'intervalles : chevauchement, différence appariée, conclusion",
       "lire un graphique d'intervalles et tirer la bonne conclusion d'une comparaison de deux modèles.",
       "Ex B9.14 · fiche §209.2 (« La différence de deux modèles : apparier ») et §209.7 (« Le tableau ») · 🧠 Q4",
       thread="California", tracks="C",
       body=r"""La cellule donnée trace, pour l'accuracy, le F1, l'AUC et la RMSE, les intervalles bootstrap à 95 % des modèles A et B (en bleu, en haut de chaque panneau) et celui de leur **différence appariée** A − B (en orange, en dessous, avec le zéro en pointillé), puis imprime les nombres (500 rééchantillons, ≈ 15 s). Lis-les et réponds :
- a) `overlap_15` : les intervalles d'accuracy de A et de B se chevauchent-ils ? `True` ou `False` ;
- b) `zero_15` : l'intervalle apparié A − B de l'accuracy contient-il 0 ? `True` ou `False` ;
- c) `verdict_15` : `"A"` A bat B en accuracy, au niveau 5 % ; `"B"` on ne peut pas conclure, puisque les deux intervalles se chevauchent ; `"C"` B bat A ;
- d) `rmse_15_answer` : pour la RMSE (plus petite = meilleure) : `"A"` A est nettement meilleur ; `"B"` B est nettement meilleur ; `"C"` on ne peut pas conclure ;
- e) `auc_zero_15` : l'intervalle apparié A − B de l'AUC contient-il 0 ? `True` ou `False`.

Dans tes notes : écris la phrase du rapport pour l'accuracy, avec l'intervalle de la différence. Pourquoi deux intervalles qui se chevauchent ne disent-ils pas que les modèles se valent ? Dans quel cas le chevauchement suffit-il à conclure dans l'autre sens (intervalles disjoints) ?""",
       given=C.GIVEN_15, todo=C.TODO_15, check=C.CHECK_15,
       solution='overlap_15, zero_15, verdict_15, rmse_15_answer, auc_zero_15 = True, False, "A", "A", False\n\n' + C.CHECK_15,
       record="\n".join([
           bool_record("B9.15a", True, "compare la borne haute de B à la borne basse de A, sur la ligne accuracy"),
           bool_record("B9.15b", False, "lis l'intervalle orange A − B de l'accuracy : où est le 0 ?"),
           letters_record("B9.15c", "A", {
               "B": "le chevauchement des intervalles de chaque modèle ne décide rien : lis l'intervalle apparié",
               "C": "A − B est positif : c'est A qui a la meilleure accuracy"}),
           letters_record("B9.15d", "A", {
               "B": "pour une RMSE, plus petit est meilleur : A − B négatif favorise A",
               "C": "l'intervalle apparié A − B de la RMSE exclut-il 0 ?"}),
           bool_record("B9.15e", False, "lis l'intervalle orange A − B de l'AUC : où est le 0 ?")])),
])

# =====================================================================================================================
PART_C = Part("C", "Tests : McNemar, permutation, t apparié sur des folds",
              "Tu écris le test de McNemar et le test par permutation apparié de ta librairie (B9.16), tu prédis ce que "
              "McNemar voit d'un écart de un point selon le nombre de désaccords (B9.17), tu corriges une fonction de "
              "comparaison qui conclut trop vite (B9.18) et tu mesures pourquoi un t apparié sur des folds répétés crie "
              "au loup (B9.19). Au ch. 8, tu as fait un test par permutation sur les désaccords à la main : ici, il "
              "devient une fonction, à côté de McNemar.",
              exercises=[
    Ex("B9.16", "🔨", 2, 35, "mcnemar_test et permutation_test",
       "écrire le test de McNemar (exact et corrigé) et le test par permutation apparié d'une métrique quelconque.",
       "✏️ B9.3 · Ex B9.13 · ch. 8 (test par permutation) · fiche §209.3 (« Le test par permutation apparié », "
       "« McNemar »)", tracks="R, M, C", mylearn="eval_stats.py",
       body=mylearn_howto() + r"""

**Contrat** de `mcnemar_test(y_true, pred_a, pred_b, exact=None)`, qui rend `(b, c, p_value)` :
- `b` = exemples où A a raison et B tort, `c` = où A a tort et B raison (une prédiction a raison quand elle égale `y_true` : des 0/1, des chaînes…), des entiers ;
- test exact : $p = \min\big(1,\ 2\,P(\operatorname{Bin}(b + c, \tfrac12) \le \min(b, c))\big)$ ; test du χ² corrigé : $\chi^2 = (|b - c| - 1)^2/(b + c)$ appliquée telle quelle, même si $b = c$, et $p = \operatorname{erfc}(\sqrt{\chi^2/2})$ ; aucun désaccord : `p = 1.0` ;
- `exact=None` choisit le test exact quand $b + c < 25$, le χ² sinon ;
- `ValueError` si les trois entrées ne sont pas 1-D de même longueur, ou vides.

**Contrat** de `permutation_test(metric_fn, y_true, pred_a, pred_b, n_perm=1000, seed=0)`, qui rend `(diff, p_value)` :
- `diff` = `metric_fn(y, a) - metric_fn(y, b)` ; `rng = np.random.default_rng(seed)` ; pour chaque permutation, **dans l'ordre**, `swap = rng.random(n) < 0.5` (un appel par permutation) : là où `swap` est vrai, l'exemple échange les prédictions de A et de B (une **ligne** entière si les prédictions sont `(n, k)`) ;
- $C$ compte les permutations où $|d^*| \ge |d| - 10^{-12}$ ; `p_value` $= (C + 1)/(n_{\text{perm}} + 1)$, jamais 0 ;
- `ValueError` si les prédictions n'ont pas une ligne par exemple ou pas la même forme, s'il y a moins de 2 exemples ou si `n_perm < 1`.

La première cellule de vérification essaie tes fonctions sur la docstring, compare `mcnemar_test` à `scipy.stats.binomtest` et `scipy.stats.chi2` sur A contre B, `permutation_test` à une transcription des tirages, et vérifie deux cas limites et deux refus. La seconde lance les tests de l'exercice (`-k "test_mcnemar_test_ or test_permutation_test_"` ; avec statsmodels, préinstallé sur Colab, quatre tests de plus le comparent à `statsmodels.stats.contingency_tables.mcnemar`).

Dans tes notes : sur A contre B, combien d'exemples comptent vraiment pour McNemar, sur 2 000 ? Les p-valeurs de McNemar et de la permutation sont-elles proches, et pourquoi devraient-elles l'être pour l'accuracy ? Que peut faire `permutation_test` que `mcnemar_test` ne sait pas faire (pense à l'AUC) ?""",
       check=C.RELOAD + C.CHECK_16, solution=C.CHECK_16,
       after=tests_after("B9.16", "(mylearn.eval_stats.mcnemar_test([1, 0], [1, 1], [1, 0]), "
                                  "mylearn.eval_stats.permutation_test(accuracy, [1, 0], [1, 1], [1, 0], n_perm=1))",
                         "test_mcnemar_test_ or test_permutation_test_", "29 tests, dont 4 ignorés sans statsmodels",
                         "tes fonctions mcnemar_test et permutation_test")),

    Ex("B9.17", "🔮", 1, 10, "Prédire : un point d'écart sur 2 000 exemples, McNemar le voit-il ?",
       "prédire l'effet du nombre de désaccords sur un test apparié, à écart égal.",
       "Ex B9.16 · fiche §209.3 (« McNemar ») · 🧠 Q5", thread="synthétique", tracks="C", hypothesis=True,
       body=r"""La cellule donnée fabrique deux scénarios de 2 000 exemples où A a 85,0 % d'accuracy et B 86,0 % : **le même écart d'un point**. Dans `FEW_17`, les deux modèles ne sont en désaccord que sur 80 exemples (A en gagne 30, B 50) ; dans `MANY_17`, sur 400 (A en gagne 190, B 210). **Avant d'exécuter**, prédis :
- a) `few_17` : sur `FEW_17`, McNemar (χ² corrigé) conclut-il à un écart, au niveau 5 % ? `True` ou `False` ;
- b) `many_17` : et sur `MANY_17` ? `True` ou `False` ;
- c) `unpaired_17` : un test qui **ignore l'appariement**, comme si 85,0 % et 86,0 % avaient été mesurés sur deux jeux de 2 000 exemples différents (test z de deux proportions), conclut-il à un écart ? `True` ou `False`.

La cellule d'expérience n'affiche rien tant que tes trois prédictions ne sont pas écrites. Elle utilise `scipy.stats`, pas ton code.

Dans tes notes, après coup : pourquoi le même écart est-il net dans un cas et pas dans l'autre ? Que t'apprend le nombre de désaccords sur la ressemblance des deux modèles ? Pourquoi le test sans appariement jette-t-il de l'information ?""",
       given=C.GIVEN_17, todo=C.TODO_17,
       solution=f'few_17, many_17, unpaired_17 = {P17["few"]}, {P17["many"]}, {P17["unpaired"]}',
       record="\n".join([
           bool_record("B9.17a", P17["few"], "lis la p-valeur de FEW_17 : 50 contre 30 sur 80 désaccords", True),
           bool_record("B9.17b", P17["many"], "lis la p-valeur de MANY_17 : 210 contre 190 sur 400 désaccords", True),
           bool_record("B9.17c", P17["unpaired"], "lis la p-valeur du test sans appariement", True)]),
       after=[("code", guarded(C.EXPERIMENT_17, ["few_17", "many_17", "unpaired_17"],
                               "⏳ Ex B9.17 : écris d'abord tes trois prédictions dans la cellule précédente.",
                               measured=C.MEASURED_17))]),

    Ex("B9.18", "🐛", 2, 25, "La fonction compare_models qui conclut trop vite : quatre erreurs à trouver",
       "trouver et corriger les erreurs d'une fonction de comparaison de deux classifieurs.",
       "Ex B9.13, B9.16 · fiche §209.2 et §209.3", thread="Penguins", tracks="R, C",
       body=r"""Un collègue a écrit `compare_models_18` pour comparer deux classifieurs de Penguins sur le même test (la cellule donnée prépare 100 manchots de test, une régression logistique `PA_18` et un arbre de profondeur 2 `PB_18` ; au ch. 13, tu as classé ces manchots). Sa docstring dit ce que la fonction **doit** faire ; ses lignes marquées (A) à (H) cachent **quatre** erreurs. Écris leurs lettres dans `bug_lines_18` (par exemple `"AB"`), puis corrige la fonction dans la même cellule. La cellule de vérification contrôle les lettres (`wb.check`), puis compare la fonction corrigée à une référence : l'écart, l'intervalle apparié à 95 %, la p-valeur de McNemar corrigée et le gagnant.

Dans tes notes : pour chaque erreur, ce qu'elle change au résultat (plus large, plus étroit, plus optimiste ?) et dans quel sens elle pousse la conclusion. Sur ces 100 manchots, que conclus-tu de la comparaison corrigée ?""",
       given=C.GIVEN_18, todo=C.TODO_18, check=C.CHECK_18.replace("DIGEST_18", repr(DIGEST_18)),
       solution=C.SOLUTION_18 + "\n\n\n" + C.CHECK_18.replace("DIGEST_18", repr(DIGEST_18)),
       record=f'wb.record("B9.18", "CDFG", mistakes={bug_letters_mistakes("CDFG", "ABEH", {"C": "les deux modèles doivent être rééchantillonnés sur les mêmes exemples", "D": "un intervalle à 95 % coupe 2,5 % de chaque côté", "F": "McNemar ne compte que les désaccords", "G": "le χ² est déjà bilatéral"})})'),

    Ex("B9.19", "🔬", 3, 30, "Les folds ne sont pas indépendants : faux positifs du t apparié naïf et du t corrigé",
       "mesurer le taux de faux positifs d'un t apparié sur des folds, naïf puis corrigé, quand les deux modèles se "
       "valent.",
       "✏️ B9.4 · fiche §209.3 (« Le t apparié sur des folds, et sa correction ») · 🧠 Q6", thread="synthétique",
       tracks="C",
       body=r"""`eval_data.null_cv_diffs(seed)` (donnée) tire un dataset de 300 exemples, puis rend les 100 différences d'accuracy A − B d'une validation croisée à 10 folds **répétée 10 fois** ; ses 10 premières valeurs sont une validation croisée simple. A est un `GaussianNB` sur les features 1 et 2, B le même sur les features 3 et 4 : le générateur donne le **même poids** aux quatre features, donc A et B se valent exactement. Un test au niveau 5 % devrait conclure à un écart dans environ 5 % des datasets. **Contrat** :
- `naive_t_19(diffs)` rend la p-valeur bilatérale du t apparié : $t = \bar d/(s/\sqrt k)$, $s$ l'écart-type corrigé (`ddof=1`), $k - 1$ degrés de liberté (`stats.t.sf`) ;
- `corrected_t_19(diffs, test_share)` : la même avec la variance de Nadeau et Bengio, $\left(\frac1k + \frac{n_{\text{test}}}{n_{\text{train}}}\right)s^2$ au lieu de $s^2/k$, où $\frac{n_{\text{test}}}{n_{\text{train}}} = \frac{\text{test\_share}}{1 - \text{test\_share}}$ ($1/9$ pour 10 folds).

La cellule de vérification compare tes deux fonctions à `scipy.stats.ttest_1samp` et à la formule, puis les applique à 100 datasets (300 hors mode rapide ; ≈ 20 s) : 10 folds avec le t naïf, 10 × 10 folds avec le t naïf, 10 × 10 folds avec le t corrigé. Elle vérifie le taux de faux positifs du t naïf sur 10 × 10 folds (`wb.check`, rien à taper) et trace les trois taux.

Dans tes notes : lequel des trois tests tient sa promesse de 5 % ? Pourquoi répéter la validation croisée rend-il le t naïf **plus** sûr de lui sans lui apporter d'information nouvelle (un même exemple sert dix fois de test) ? Que corrige le terme $n_{\text{test}}/n_{\text{train}}$ (regarde la figure des folds dans la fiche) ? Pourquoi le t corrigé reste-t-il une approximation ?""",
       todo=C.TODO_19, check=C.CHECK_19, solution=C.SOLUTION_19 + "\n\n\n" + C.CHECK_19, record=C.RECORD_19),
])

# =====================================================================================================================
PART_D = Part("D", "Puissance et A/B test",
              "Tu écris la taille d'échantillon de ta librairie (B9.20), tu tournes les boutons de la puissance, puis "
              "tu la retrouves par simulation (B9.21), et tu prédis ce que coûte un A/B test qu'on regarde chaque soir "
              "(B9.22). Les simulations de cette partie sont synthétiques : on y connaît l'écart vrai.",
              exercises=[
    Ex("B9.20", "🔨", 2, 20, "sample_size_for_gap",
       "écrire la taille d'échantillon d'un test de deux proportions pour une puissance donnée.",
       "✏️ B9.5 · fiche §209.4 (« Combien d'exemples »)", tracks="R, M, C", mylearn="eval_stats.py",
       body=mylearn_howto() + r"""

**Contrat** de `sample_size_for_gap(p, gap, power=0.8, alpha=0.05)`, qui rend un `int` :
- $p_1 = p$, $p_2 = p + \text{gap}$, $\bar p = (p_1 + p_2)/2$, $z_a = z_{1-\alpha/2}$ et $z_b = z_{\text{power}}$, les quantiles de la loi normale centrée réduite (`statistics.NormalDist().inv_cdf`) ;
- $n = \left(z_a\sqrt{2\bar p(1-\bar p)} + z_b\sqrt{p_1(1-p_1) + p_2(1-p_2)}\right)^2 / \text{gap}^2$, arrondi à l'entier **supérieur** (une valeur à $10^{-9}$ d'un entier compte comme cet entier) : le nombre d'exemples **par groupe** ;
- `gap` peut être négatif ; `ValueError` si `p`, `p + gap`, `power` ou `alpha` n'est pas dans $]0, 1[$, ou si `gap` est nul.

La première cellule de vérification essaie ta fonction sur la docstring, vérifie sur trois cas que la puissance du test z (écrite avec `scipy.stats.norm`) atteint la cible à `n` et pas à `n - 1`, et deux refus. La seconde lance les tests de l'exercice (`-k "test_sample_size_for_gap_"`, dont une simulation ; avec statsmodels, un test de plus le compare à `NormalIndPower`).

Dans tes notes : combien d'exemples par groupe pour voir 2 points à 80 %, et pour 1 point ? Pourquoi diviser l'écart par deux multiplie-t-il $n$ par quatre ? Cette formule vaut pour **deux groupes indépendants** (un A/B test) : pourquoi deux modèles notés sur le même test demandent-ils en général moins d'exemples (pense au nombre de désaccords de B9.17) ?""",
       check=C.RELOAD + C.CHECK_20, solution=C.CHECK_20,
       after=tests_after("B9.20", "mylearn.eval_stats.sample_size_for_gap(0.5, 0.1)", "test_sample_size_for_gap_",
                         "18 tests, dont 1 ignoré sans statsmodels", "ta fonction sample_size_for_gap")),

    Ex("B9.21", "🔬", 2, 25, "La puissance par simulation : un test qui ne voit rien n'a rien prouvé",
       "retrouver la puissance d'un test par simulation, et comprendre ce qu'un résultat non significatif ne dit pas.",
       "Ex B9.20 · fiche §209.4 (« Les deux erreurs », « Combien d'exemples »)", thread="synthétique", tracks="C",
       body=r"""**Manipulation** (cellule fournie juste au-dessus) : la courbe de puissance d'un test z bilatéral à 5 % quand le groupe A est à 80 %, selon le nombre d'exemples par groupe ; le point orange est le réglage du curseur `n`, l'autre curseur est l'écart vrai. Cherche à partir de combien d'exemples on voit 1 point, puis 4 points, avec 80 % de chances.

**Contrat** de `simulated_power_21(p, gap, n, n_sims=4000, seed=0)` : `rng = np.random.default_rng(seed)` ; `x_a = rng.binomial(n, p, n_sims)` **puis** `x_b = rng.binomial(n, p + gap, n_sims)` (les succès de chaque groupe, pour `n_sims` A/B tests simulés) ; $\hat p = (x_a + x_b)/(2n)$, $z = (x_b/n - x_a/n)/\sqrt{2\hat p(1-\hat p)/n}$ ; le test voit l'écart quand $|z| > 1{,}959964$ ; la fonction rend la part des A/B tests simulés qui le voient, un `float`.

La cellule de vérification compare ta fonction à une référence sur deux cas, puis la lance pour 80 % de base et 2 points d'écart, avec $n_{80} = 6\,039$ exemples par groupe (la docstring de B9.20), $n_{80}/4$, $n_{80}/2$ et $2n_{80}$, à côté de la puissance de la formule ; elle vérifie la puissance simulée à $n_{80}$ (`wb.check`, rien à taper).

Dans tes notes : avec $n_{80}/4$ exemples par groupe, combien de fois sur dix ce A/B test aurait-il conclu « pas de différence » alors qu'il y en avait une ? Pourquoi « p > 0,05 » ne veut-il pas dire « les deux versions se valent » ? Que faudrait-il rapporter à la place (l'intervalle) ?""",
       todo=C.TODO_21, check=C.CHECK_21, solution=C.SOLUTION_21 + "\n\n\n" + C.CHECK_21, record=C.RECORD_21),

    Ex("B9.22", "🔮", 1, 10,
       "Prédire : un A/A test regardé chaque jour et arrêté dès que p < 0,05, combien de faux gagnants ?",
       "prédire ce que coûte l'arrêt prématuré d'un A/B test.",
       "Ex B9.20 · fiche §209.5 (« Regarder trop tôt ») · 🧠 Q7", thread="synthétique", tracks="R, C",
       hypothesis=True,
       body=r"""Un **A/A test** compare une version à elle-même : aucun écart vrai. L'expérience simule 4 000 A/A tests de 20 jours, 500 visiteurs par groupe et par jour, un taux de conversion de 5 % dans les deux groupes. Chaque soir, on recalcule le test z sur tout ce qui a été vu depuis le premier jour. **Avant d'exécuter**, prédis :
- a) `peek_22` : si l'on arrête le test **dès qu'un soir** donne p < 0,05 et qu'on déclare un gagnant, quelle part des 4 000 A/A tests déclarent un gagnant ? `"A"` ≈ 5 % ; `"B"` ≈ 10 % ; `"C"` de 15 à 35 % ; `"D"` plus de 50 % ;
- b) `end_22` : si l'on ne regarde **qu'une fois**, le soir du jour 20 ? Les mêmes options.

La cellule d'expérience n'affiche rien tant que tes deux prédictions ne sont pas écrites.

Dans tes notes, après coup : pourquoi chaque coup d'œil est-il une nouvelle chance de se tromper ? Que proposent les plateformes d'expérimentation pour regarder en cours de route sans payer ce prix (fiche, 🕰️ de 209.5) ? Que faut-il écrire **avant** de lancer un A/B test ?""",
       todo=C.TODO_22, solution=f'peek_22, end_22 = "{P22["peek"]}", "{P22["end"]}"',
       record="\n".join([
           letters_record("B9.22a", P22["peek"], {
               "A": "chaque soir est une nouvelle chance de franchir le seuil : lis la part mesurée",
               "B": "chaque soir est une nouvelle chance de franchir le seuil : lis la part mesurée",
               "D": "lis la part mesurée : elle est forte, mais pas à ce point"}, prediction=True),
           letters_record("B9.22b", P22["end"], {
               "B": "un seul regard, au niveau 5 % : lis la part mesurée",
               "C": "un seul regard, au niveau 5 % : lis la part mesurée",
               "D": "un seul regard, au niveau 5 % : lis la part mesurée"}, prediction=True)]),
       after=[("code", guarded(C.EXPERIMENT_22, ["peek_22", "end_22"],
                               "⏳ Ex B9.22 : écris d'abord tes deux prédictions dans la cellule précédente.",
                               measured=C.MEASURED_22))]),
])

# =====================================================================================================================
PART_E = Part("E", "Les pièges, et la phrase du rapport",
              "Tu mesures ce que coûte le choix du meilleur de vingt modèles de même valeur, et ce que corrige "
              "Bonferroni (B9.23), tu écris le tableau de résultats et la section d'une fiche modèle (B9.24), tu "
              "écris un test de couverture qui attrape les erreurs d'un bootstrap (B9.25), puis tu relèves le défi : "
              "conclure honnêtement sur un écart à peine réel (B9.26).",
              exercises=[
    Ex("B9.23", "🔬", 2, 25, "Vingt modèles de même valeur : le gagnant de la validation, revu sur un test à part",
       "mesurer l'optimisme du meilleur de vingt sur la validation, et le taux d'erreur d'une famille de tests.",
       "Ex B9.16 · ch. 15 (validation croisée imbriquée) · ∂ B9.6 · fiche §209.6 (« Le meilleur de vingt ») · "
       "l'animation « vingt modèles identiques »", thread="synthétique", tracks="R, C",
       body=r"""`eval_data.symmetric_data(n, seed)` (donnée) tire `n` exemples de 20 features qui pèsent **toutes autant** dans la classe. Le modèle $k$ est une régression logistique sur trois features voisines, `eval_data.window(k)` (le modèle 19 voit les features 19, 0 et 1) : par symétrie, les vingt modèles valent **exactement** autant. **Contrat** :
- `twenty_models_23(X_train, y_train)` rend la liste des 20 `LogisticRegression()` ajustées, le modèle $k$ sur les colonnes `window(k)` ;
- `scores_23(models, X, y)` rend les 20 accuracies, chaque modèle sur ses propres colonnes ;
- `winner_optimism_23(val_scores, test_scores)` rend `val_scores[best] - test_scores[best]`, `best = np.argmax(val_scores)` ;
- `family_error_23(pvalues, alpha=0.05, bonferroni=False)` : `pvalues` de forme `(n_sims, m)`, $m$ tests par simulation ; la part des simulations où **au moins une** p-valeur passe sous `alpha` (sous `alpha / m` avec `bonferroni=True`).

La cellule de vérification essaie tes quatre fonctions, puis entraîne les vingt modèles sur 1 000 exemples, et 30 fois : une validation de 300 exemples choisit le gagnant, un test de 2 000 exemples le note. Elle affiche le score moyen du gagnant en validation et en test, vérifie l'optimisme moyen (`wb.check`, rien à taper), puis applique `family_error_23` à 5 000 familles de 20 p-valeurs tirées sous l'hypothèse nulle (des p-valeurs uniformes).

Dans tes notes : de combien le gagnant de la validation paraît-il meilleur qu'il ne l'est ? D'où vient cet optimisme, alors qu'aucun modèle n'est meilleur ? Que vaut $1 - 0{,}95^{20}$, et que fait Bonferroni ? Pourquoi un jeu de validation **à part**, puis un test ouvert une fois, vaut-il mieux qu'une correction ?""",
       todo=C.TODO_23, check=C.CHECK_23, solution=C.SOLUTION_23 + "\n\n\n" + C.CHECK_23, record=C.RECORD_23),

    Ex("B9.24", "📦", 2, 25, "Rapporter un résultat : le tableau avec intervalles, les graines, le protocole, la fiche modèle",
       "écrire le tableau de résultats d'une comparaison de deux modèles et la section « Résultats » d'une fiche "
       "modèle.",
       "Ex B9.13, B9.16 · fiche §209.7 · MP5 (fiche modèle)", thread="California", tracks="R, C",
       body=r"""**Contrat** :
- `fr_interval_24(estimate, low, high, digits=1, percent=True)` rend le texte `"89,9 % [88,5 ; 91,2]"` : les trois valeurs × 100 si `percent` (et `" %"` après l'estimation seulement), arrondies à `digits` décimales, avec une virgule décimale ; sans `percent`, les valeurs telles quelles (`"0,964 [0,957 ; 0,971]"` avec `digits=3`) ; une valeur négative s'écrit avec le signe moins `"−"` (U+2212) ;
- `results_table_24(n_boot=1000, seed=0)` rend un `DataFrame` de six lignes, dans cet ordre : `"A accuracy"`, `"B accuracy"`, `"A AUC"`, `"B AUC"`, `"A − B accuracy"`, `"A − B AUC"` ; colonnes `"ligne"`, `"estimation"`, `"basse"`, `"haute"` (des nombres) et `"texte"` (`fr_interval_24` en pourcentage, une décimale) ; avec **ta** librairie : `bootstrap_ci` pour un modèle (`PRED_*` pour l'accuracy, `PROBA_*` pour l'AUC), `paired_bootstrap_diff` pour A − B, tous avec `n_boot` et `seed`.

La cellule de vérification essaie `fr_interval_24` sur trois cas, compare `results_table_24(n_boot=200, seed=2)` à une référence, puis affiche ta table complète. La cellule suivante (fournie) écrit avec elle la section « Résultats » d'une fiche modèle : le tableau, le protocole, McNemar, trois graines, les limites.

Dans tes notes : relis la section produite comme un recruteur. Qu'y manque-t-il pour qu'un collègue refasse l'expérience (commit, versions, graine du découpage) ? Ajoute à la fiche modèle de ton MP5 (ou de ton projet final) une section de ce format, avec tes propres chiffres.""",
       todo=C.TODO_24, check=C.CHECK_24, solution=C.SOLUTION_24 + "\n\n\n" + C.CHECK_24,
       after=[("code", C.CARD_24)]),

    Ex("B9.25", "🛠️", 2, 20, "Tester du code statistique : un test de couverture reproductible qui attrape un mutant",
       "écrire un test pytest d'une fonction aléatoire : graine fixée, tolérance calculée, mutants attrapés.",
       "Ex B9.13 · ch. 2 (couverture d'un intervalle) · fiche §209.7 (« Tester le code qui mesure »)", tracks="C",
       body=r"""Comment tester une fonction dont la sortie est aléatoire ? On vérifie sa **propriété** sur beaucoup de cas simulés où la vérité est connue : un intervalle à 95 % doit contenir la vraie valeur environ 95 fois sur 100. La cellule donnée fournit un bootstrap correct, `good_bootstrap_25`, et deux **mutants** (une version fautive volontairement) : `mutant_alpha_25` (un intervalle à 90 %) et `mutant_without_replacement_25` (des tirages sans remise : chaque « rééchantillon » est le test entier, l'intervalle a une largeur nulle).

**Contrat** de `test_coverage_25()`, un test pytest qui appelle une fonction nommée `bootstrap_ci` (même signature que la tienne) : une graine fixe pour **tout** ce qu'il tire (le test donne le même verdict à chaque exécution) ; des jeux de test simulés où le modèle a raison avec une probabilité connue ; il compte la part des intervalles à 95 % qui contiennent cette probabilité et échoue, avec un message qui donne cette part, si elle sort de $[0{,}90 ; 0{,}99]$ ; moins de 30 secondes. Le squelette donne les étapes.

La cellule de vérification lance ton test (`wb.run_pytest`, dans un processus séparé, sous le nom `bootstrap_ci`) contre le bootstrap correct (il doit passer) puis contre chaque mutant (il doit échouer), et mesure sa durée.

Dans tes notes : pourquoi la plage acceptée est-elle $[0{,}90 ; 0{,}99]$ et pas $[0{,}949 ; 0{,}951]$ ? Calcule l'écart-type de la part de succès sur 200 jeux quand la vraie couverture est 0,95. Un test qui échoue une fois sur cinquante au hasard, que devient-il dans une intégration continue ?""",
       given=C.GIVEN_25, todo=C.TODO_25, check=C.CHECK_25, solution=C.SOLUTION_25 + "\n\n\n" + C.CHECK_25),

    Ex("B9.26", "🏆", 4, 90, "Défi : prouve que ton modèle bat la baseline, ou dis honnêtement que tu ne peux pas",
       "conduire une comparaison de bout en bout et conclure ce que la preuve permet, ni plus ni moins.",
       "Ex B9.13, B9.16, B9.23, B9.24 · fiche §209.6 et §209.7", thread="synthétique", tracks="C",
       body=r"""`eval_data.challenge()` (donnée) fournit un problème de classification synthétique : 3 000 exemples d'entraînement `CH.X_train`, 1 000 de validation `CH.X_val`, et un test de 2 000 exemples **scellé**, qui ne s'ouvre qu'une fois par `CH.open_test(model)` (une seconde ouverture est refusée et comptée). La baseline `BASELINE_26` est une régression logistique. Ton client te demande : « ton modèle bat-il la baseline ? ». Le défi n'est **pas** d'augmenter le score : c'est de **conclure correctement**.

**Contrat** :
- `MODEL_26` : ton modèle, entraîné sur `CH.X_train`, choisi avec `CH.X_val` seulement ; il doit battre la baseline **en validation** (sinon, il n'y a rien à prouver) ;
- une fois `MODEL_26` définitif, et alors seulement : `X_TEST_26, Y_TEST_26 = CH.open_test(MODEL_26)` ; ensuite, `MODEL_26` ne change plus ;
- `CONCLUSION_26` : `"claim"` vaut `"better"`, `"worse"` ou `"not_shown"` ; `"diff"` l'accuracy de `MODEL_26` moins celle de la baseline sur le test ; `"low"`, `"high"` l'intervalle à 95 % de cette différence ; `"p_value"` celle d'un test qui compare les deux modèles **sur les mêmes exemples** ; `"method"` une ligne qui dit quel intervalle, quel test, combien de rééchantillons.

La cellule de vérification compte les fautes de protocole ou de conclusion : un modèle qui ne bat pas la baseline en validation, un test ouvert plus d'une fois, un modèle changé après l'ouverture, une différence qui n'est pas A − B sur le test, un intervalle qui s'écarte de plus de 0,6 point de l'intervalle apparié à 95 % (4 000 rééchantillons), une p-valeur à plus d'un facteur 2 de McNemar exact, une affirmation que l'intervalle ne permet pas, une méthode muette. Objectif : **zéro faute** (`challenge_report`). Une fois le défi réussi, elle te dit ce que le test ne faisait qu'estimer : la vraie accuracy des deux modèles, mesurée sur 200 000 exemples neufs.

Dans tes notes : ta validation disait-elle la même chose que ton test, et pourquoi ? Si ta conclusion est « not_shown », écris la phrase que tu enverrais au client, et ce qu'il faudrait pour trancher (combien d'exemples de test : B9.20). Si elle est « better », de combien au moins ?""",
       given=C.GIVEN_26, todo=C.TODO_26, check=C.CHECK_26, solution=C.SOLUTION_26 + "\n\n\n" + C.CHECK_26),
])

# the provided teaser of the chapter (« mise en bouche »), right after the tools of part A
PART_A.given = C.TOOLS_A
PARTS = [PART_A, PART_B, PART_C, PART_D, PART_E]
