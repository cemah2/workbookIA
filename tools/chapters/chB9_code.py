"""The code cells of the chapter B9 notebook (used by build_chB9.py through chB9_parts.py).

Every exercise has its TODO (definitions only), its check, its solution and, for a 🔮, its experiment. The checks
compare the learner's results with references written here (NumPy, SciPy, scikit-learn), never with the learner's
own functions, and never with mylearn_ref (the exercise notebook loads the learner's library under ``mylearn``).
"""

RELOAD = 'mylearn = wb.load_mylearn("learner", missing_ok=True, fallback="ref", chapter="B9")   # reload your saved file\n'

# =====================================================================================================================
# Part A · the variance of a metric
# =====================================================================================================================
TOOLS_A = r'''# Tools of the notebook: California (frozen split), the two models of the chapter, your library eval_stats.py
import math
import time
import warnings

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from sklearn.model_selection import train_test_split
from wb import datasets
from wb import eval_data
from wb import widgets as wbw
from wb.nbtools import (StopCheck, challenge_report, checked, filled, refuses, run_pytest_group, same, untouched,
                        verdict, written)

TEST_STATS = "tests/test_chb9_eval_stats.py"             # the tests of your library eval_stats.py
CAL = eval_data.california()                              # frozen: 15 480 / 2 000 test / 1 000 validation
X_TRAIN, Y_TRAIN = CAL.X_train, CAL.y_train               # Y: 1 when the price is above the median of all districts
X_TEST, Y_TEST = CAL.X_test, CAL.y_test
X_ALL, PRICE_ALL = datasets.load_california(return_X_y=True)
Y_ALL = (np.asarray(PRICE_ALL) > CAL.threshold).astype(int)

MODEL_A = HistGradientBoostingClassifier(random_state=0).fit(X_TRAIN, Y_TRAIN)                       # model A
MODEL_B = RandomForestClassifier(n_estimators=60, min_samples_leaf=3, random_state=0).fit(X_TRAIN, Y_TRAIN)  # B
PRED_A, PRED_B = MODEL_A.predict(X_TEST), MODEL_B.predict(X_TEST)                  # labels on the test
PROBA_A, PROBA_B = MODEL_A.predict_proba(X_TEST)[:, 1], MODEL_B.predict_proba(X_TEST)[:, 1]
CORRECT_POOL = (MODEL_A.predict(CAL.X_pool) == CAL.y_pool).astype(int)   # 1 where A is right, 5 160 held-out districts


def accuracy(y, p):
    """The share of right predictions (the metric_fn of most cells)."""
    return float(np.mean(np.asarray(y) == np.asarray(p)))


def power_reference(n, p1, gap, alpha=0.05):
    """Power of the two-sided pooled z-test with n examples per group (the far tail neglected)."""
    p2, z_a = p1 + gap, stats.norm.ppf(1 - alpha / 2)
    p_bar = (p1 + p2) / 2
    return stats.norm.cdf((abs(gap) * math.sqrt(n) - z_a * math.sqrt(2 * p_bar * (1 - p_bar)))
                          / math.sqrt(p1 * (1 - p1) + p2 * (1 - p2)))


def pts(x, digits=1):
    """A share in points, the French way: 0.0123 -> '1,2'."""
    return f"{100 * x:.{digits}f}".replace(".", ",").replace("-", "−")


def points(x, digits=1):
    """A gap with its unit, the French way: 0.016 -> '1,6 point', 0.044 -> '4,4 points'."""
    return f"{pts(x, digits)} point" + ("s" if abs(round(100 * x, digits)) >= 2 else "")


def fr(x, digits=3):
    """A number with a decimal comma: 0.0336 -> '0,034'."""
    return f"{x:.{digits}f}".replace(".", ",").replace("-", "−")


print(f"California classée : {len(X_TRAIN)} districts d'entraînement, {len(X_TEST)} de test, {len(CAL.X_val)} de "
      f"validation ; classe 1 = prix au-dessus de {CAL.threshold:.3f} (cent mille dollars), la médiane.\n"
      f"Modèle A (HistGradientBoosting) : accuracy de test {pts(accuracy(Y_TEST, PRED_A))} % ; modèle B (forêt "
      f"aléatoire) : {pts(accuracy(Y_TEST, PRED_B))} %.")'''

TEASER = r'''# Provided: the destination of the chapter in 2 minutes (nothing to write, nothing checked)
rng_teaser = np.random.default_rng(0)
n_teaser = len(Y_TEST)
right_a, right_b = PRED_A == Y_TEST, PRED_B == Y_TEST
draws_teaser = rng_teaser.integers(0, n_teaser, size=(2000, n_teaser))          # 2 000 resamples of the test
gaps_teaser = right_a[draws_teaser].mean(axis=1) - right_b[draws_teaser].mean(axis=1)
low_teaser, high_teaser = np.percentile(gaps_teaser, [2.5, 97.5])
b_teaser, c_teaser = int(np.sum(right_a & ~right_b)), int(np.sum(~right_a & right_b))
p_teaser = stats.binomtest(min(b_teaser, c_teaser), b_teaser + c_teaser, 0.5).pvalue
print(f"accuracy de A moins celle de B : {points(right_a.mean() - right_b.mean())}, IC 95 % apparié [{pts(low_teaser)} ; "
      f"{pts(high_teaser)}] ; désaccords : A en gagne {b_teaser}, B {c_teaser} ; McNemar exact p = {fr(p_teaser)}.")
print("La phrase du rapport : « A bat B de " + points(right_a.mean() - right_b.mean()) + " d'accuracy, IC 95 % ["
      + pts(low_teaser) + " ; " + pts(high_teaser) + "], McNemar p = " + fr(p_teaser) + ", sur 2 000 exemples de "
      "test ouverts une fois. »")'''

# --- 🔬 B9.11 --------------------------------------------------------------------------------------------------------
TODO_11 = r'''def seed_spread_11(seeds):
    """The accuracy on (X_TEST, Y_TEST) of HistGradientBoostingClassifier(max_features=0.5, random_state=s) fitted on
    (X_TRAIN, Y_TRAIN), for each seed s: an array of len(seeds) floats."""
    raise NotImplementedError("Ex B9.11: seed_spread_11")


def split_spread_11(seeds):
    """For each seed s: train_test_split(X_ALL, Y_ALL, test_size=2000, random_state=s, stratify=Y_ALL), then
    HistGradientBoostingClassifier(max_features=0.5, random_state=0) fitted on the training part and scored on the
    2 000 test examples: an array of len(seeds) floats."""
    raise NotImplementedError("Ex B9.11: split_spread_11")


def size_spread_11(correct, n, n_draws, seed):
    """`correct` holds one 0/1 per example (1 where the model is right). With rng = np.random.default_rng(seed), for
    each of the n_draws draws, in order: rng.choice(len(correct), size=n, replace=False), then the mean of `correct`
    on these examples. Returns an array of n_draws accuracies."""
    raise NotImplementedError("Ex B9.11: size_spread_11")'''

SOLUTION_11 = r'''def seed_spread_11(seeds):
    """The accuracy on the test of a gradient boosting fitted with each seed (the split is fixed)."""
    return np.array([HistGradientBoostingClassifier(max_features=0.5, random_state=s).fit(X_TRAIN, Y_TRAIN)
                     .score(X_TEST, Y_TEST) for s in seeds])


def split_spread_11(seeds):
    """The accuracy on 2 000 test examples for each split (the seed of the model is fixed)."""
    scores = []
    for s in seeds:
        X_tr, X_te, y_tr, y_te = train_test_split(X_ALL, Y_ALL, test_size=2000, random_state=s, stratify=Y_ALL)
        scores.append(HistGradientBoostingClassifier(max_features=0.5, random_state=0).fit(X_tr, y_tr).score(X_te, y_te))
    return np.array(scores)


def size_spread_11(correct, n, n_draws, seed):
    """The accuracy of one fixed model on n_draws test sets of n examples drawn from the held-out districts."""
    correct = np.asarray(correct, dtype=float)
    rng = np.random.default_rng(seed)
    return np.array([correct[rng.choice(len(correct), size=n, replace=False)].mean() for _ in range(n_draws)])'''

CHECK_11 = r'''SEEDS_11 = range(6)
SPREAD_11 = {}
with checked("B9.11"):
    got_11 = seed_spread_11(SEEDS_11)
    want_11 = np.array([HistGradientBoostingClassifier(max_features=0.5, random_state=s).fit(X_TRAIN, Y_TRAIN)
                        .score(X_TEST, Y_TEST) for s in SEEDS_11])
    if same("B9.11", "seed_spread_11(range(6))", got_11, want_11):
        SPREAD_11["graine du modèle"] = np.asarray(got_11)
    got_11 = split_spread_11(SEEDS_11)
    want_11 = []
    for s in SEEDS_11:
        X_tr, X_te, y_tr, y_te = train_test_split(X_ALL, Y_ALL, test_size=2000, random_state=s, stratify=Y_ALL)
        want_11.append(HistGradientBoostingClassifier(max_features=0.5, random_state=0).fit(X_tr, y_tr).score(X_te, y_te))
    if same("B9.11", "split_spread_11(range(6))", got_11, want_11):
        SPREAD_11["découpage"] = np.asarray(got_11)
    for n_11 in (100, 400, 1600):
        rng_11 = np.random.default_rng(11)
        want_11 = [CORRECT_POOL[rng_11.choice(len(CORRECT_POOL), size=n_11, replace=False)].mean() for _ in range(300)]
        got_11 = size_spread_11(CORRECT_POOL, n_11, 300, 11)
        if same("B9.11", f"size_spread_11(CORRECT_POOL, {n_11}, 300, 11)", got_11, want_11):
            SPREAD_11[f"test de {n_11}"] = np.asarray(got_11)
    if len(SPREAD_11) == 5:
        p_11 = CORRECT_POOL.mean()
        rows_11 = [(name, 100 * v.std(ddof=1)) for name, v in SPREAD_11.items()]
        print("Écart-type de l'accuracy, en points :")
        for name, sd in rows_11:
            print(f"  {name:<18} {sd:5.2f}")
        for n_11 in (100, 400, 1600, 2000):
            print(f"  √(p(1 − p)/n), n = {n_11:<5} {100 * math.sqrt(p_11 * (1 - p_11) / n_11):5.2f}")
        wb.check("B9.11", float(SPREAD_11["test de 400"].std(ddof=1)), computed=True)
        fig_11, ax_11 = plt.subplots(figsize=(8, 3.2))
        for k, (name, v) in enumerate(SPREAD_11.items()):
            ax_11.scatter(100 * v, np.full(len(v), k) + np.random.default_rng(k).uniform(-0.2, 0.2, len(v)), s=10,
                          alpha=0.6)
        ax_11.set_yticks(range(len(SPREAD_11)), list(SPREAD_11))
        ax_11.set_xlabel("accuracy (%)")
        ax_11.set_title("D'où vient la variance d'une accuracy")
        plt.show()'''

RECORD_11 = r'''sd_11 = float(size_spread_11(CORRECT_POOL, 400, 300, 11).std(ddof=1))
rng_r11 = np.random.default_rng(11)
with_replacement_11 = float(np.std([CORRECT_POOL[rng_r11.integers(0, len(CORRECT_POOL), 400)].mean()
                                    for _ in range(300)], ddof=1))
formula_11 = math.sqrt(CORRECT_POOL.mean() * (1 - CORRECT_POOL.mean()) / 400)
wb.record("B9.11", sd_11, decimals=4, mistakes={
    "tes tirages sont avec remise : relis replace=False dans le contrat de size_spread_11": with_replacement_11,
    "c'est la formule √(p(1 − p)/n) : la vérification attend l'écart-type mesuré sur tes 300 tirages": formula_11})'''

# --- 🔮 B9.12 --------------------------------------------------------------------------------------------------------
GIVEN_12 = r'''def boot_width_12(correct, n_boot, seed=0):
    """Width of the 95 % percentile bootstrap interval of an accuracy (correct: one 0/1 per example)."""
    correct = np.asarray(correct, dtype=float)
    draws = np.random.default_rng(seed).integers(0, len(correct), size=(n_boot, len(correct)))
    low, high = np.percentile(correct[draws].mean(axis=1), [2.5, 97.5])
    return float(high - low)'''

TODO_12 = r'''boot_ratio_12 = ...   # a) on the 2 000 test examples of model A: width with n_boot = 4 000 / width with
                      #    n_boot = 250: "A" ≈ 1/4, "B" ≈ 1/2, "C" ≈ 1
high_acc_12 = ...     # b) a model right on 99 % of 2 000 examples / model A (≈ 90 %) on its 2 000 examples, the same
                      #    n_boot: "A" ≈ 1 (the width only depends on n), "B" ≈ 1/3, "C" ≈ 3'''

EXPERIMENT_12 = r'''test_12 = CORRECT_POOL[:2000]                       # the 2 000 test districts: 1 where model A is right
w250_12, w4000_12 = boot_width_12(test_12, 250), boot_width_12(test_12, 4000)
sharp_12 = (np.random.default_rng(12).random(2000) < 0.99).astype(int)    # a model right on 99 % of the examples
w_a_12, w99_12 = boot_width_12(test_12, 1000), boot_width_12(sharp_12, 1000)
print(f"modèle A ({pts(test_12.mean())} %), 2 000 exemples : n_boot = 250 → {pts(w250_12, 2)} points ; "
      f"n_boot = 4 000 → {pts(w4000_12, 2)} (rapport {fr(w4000_12 / w250_12, 2)})")
print(f"modèle à {pts(sharp_12.mean())} % : largeur {pts(w99_12, 2)} points, contre {pts(w_a_12, 2)} pour A "
      f"(rapport {fr(w99_12 / w_a_12, 2)})")
wb.check("B9.12a", boot_ratio_12)
wb.check("B9.12b", high_acc_12)'''

MEASURED_12 = {
    "boot_ratio_12": ("w4000_12 / w250_12", 'lambda v: "A" if v < 0.375 else "B" if v < 0.75 else "C"'),
    "high_acc_12": ("w99_12 / w_a_12", 'lambda v: "C" if v > 2 else "A" if v > 0.6 else "B"'),
}

# =====================================================================================================================
# Part B · intervals
# =====================================================================================================================
DOC_DATA = r'''Y_DOC = np.array([1, 0, 1, 1, 0, 1, 0, 1, 1, 0])      # the examples of the docstrings
A_DOC = np.array([1, 0, 1, 0, 0, 1, 0, 1, 1, 1])
B_DOC = np.array([1, 1, 1, 0, 0, 0, 0, 1, 0, 1])


def boot_reference(metric, y, *preds, n_boot=1000, seed=0, alpha=0.05):
    """The draws of the docstrings (one rng.integers(0, n, size=n) per resample, the same for every model), then
    np.percentile: (estimate, low, high) of one model, or of the difference of two."""
    y, preds = np.asarray(y), [np.asarray(p) for p in preds]
    rng, n, values = np.random.default_rng(seed), len(y), []
    for _ in range(n_boot):
        i = rng.integers(0, n, size=n)
        scores = [float(metric(y[i], p[i])) for p in preds]
        values.append(scores[0] if len(scores) == 1 else scores[0] - scores[1])
    full = [float(metric(y, p)) for p in preds]
    low, high = np.percentile(values, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return (full[0] if len(full) == 1 else full[0] - full[1]), float(low), float(high)


def three(ex_id, name, result):
    """The tuple (estimate, low, high) of a bootstrap function, or ❌ and stop."""
    if not (isinstance(result, tuple) and len(result) == 3):
        verdict(ex_id, False, "", f"{name} doit rendre un tuple de trois nombres (estimation, basse, haute), "
                                  f"reçu {type(result).__name__}.")
        raise StopCheck
    return np.array([float(v) for v in result])'''

CHECK_13 = r'''with checked("B9.13"):
    S = mylearn.eval_stats
    calls_13 = []

    def spy_13(y, p):                                  # what does metric_fn receive?
        calls_13.append((type(y).__name__, len(y), np.shape(p)))
        return accuracy(y, p)

    got_13 = three("B9.13", "bootstrap_ci", S.bootstrap_ci(spy_13, Y_DOC.copy(), A_DOC.copy(), n_boot=200, seed=0))
    same("B9.13", "bootstrap_ci : l'exemple de la docstring", got_13, [0.8, 0.5975, 1.0])
    verdict("B9.13", len(calls_13) == 201 and all(t == "ndarray" and k == 10 for t, k, _ in calls_13),
            "metric_fn a reçu 201 fois des tableaux de 10 exemples (le test entier, puis 200 rééchantillons).",
            f"metric_fn a été appelée {len(calls_13)} fois (attendu 201 : une fois sur tout le test, puis une fois "
            f"par rééchantillon), sur {sorted({(t, k) for t, k, _ in calls_13})[:3]}.")
    same("B9.13", "bootstrap_ci sur le test de California (modèle A, n_boot=500, seed=3, alpha=0.1)",
         three("B9.13", "bootstrap_ci", S.bootstrap_ci(accuracy, Y_TEST, PRED_A, n_boot=500, seed=3, alpha=0.1)),
         boot_reference(accuracy, Y_TEST, PRED_A, n_boot=500, seed=3, alpha=0.1))
    same("B9.13", "paired_bootstrap_diff : l'exemple de la docstring",
         three("B9.13", "paired_bootstrap_diff", S.paired_bootstrap_diff(accuracy, Y_DOC, A_DOC, B_DOC, n_boot=200)),
         [0.3, 0.0, 0.6])
    same("B9.13", "paired_bootstrap_diff d'un modèle avec lui-même",
         three("B9.13", "paired_bootstrap_diff", S.paired_bootstrap_diff(accuracy, Y_DOC, A_DOC, A_DOC.copy(), n_boot=50)),
         [0.0, 0.0, 0.0])
    same("B9.13", "paired_bootstrap_diff sur California (A − B, n_boot=500, seed=3)",
         three("B9.13", "paired_bootstrap_diff", S.paired_bootstrap_diff(accuracy, Y_TEST, PRED_A, PRED_B, n_boot=500, seed=3)),
         boot_reference(accuracy, Y_TEST, PRED_A, PRED_B, n_boot=500, seed=3))
    refuses("B9.13", "alpha = 1,5", lambda: S.bootstrap_ci(accuracy, Y_DOC, A_DOC, alpha=1.5))
    refuses("B9.13", "n_boot = 0", lambda: S.bootstrap_ci(accuracy, Y_DOC, A_DOC, n_boot=0))
    refuses("B9.13", "pred_b de 9 prédictions pour 10 exemples",
            lambda: S.paired_bootstrap_diff(accuracy, Y_DOC, A_DOC, B_DOC[:9]))'''

# --- 📦 B9.14 --------------------------------------------------------------------------------------------------------
GIVEN_14 = r'''from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor

R_TRAIN, R_TEST = CAL.r_train, CAL.r_test                 # the price itself (hundreds of thousands of dollars)
REG_A = HistGradientBoostingRegressor(random_state=0).fit(X_TRAIN, R_TRAIN).predict(X_TEST)
REG_B = RandomForestRegressor(n_estimators=60, min_samples_leaf=3, random_state=0).fit(X_TRAIN, R_TRAIN).predict(X_TEST)
ROWS_14 = [("accuracy", "A"), ("accuracy", "B"), ("F1", "A"), ("F1", "B"), ("AUC", "A"), ("AUC", "B"),
           ("RMSE", "A"), ("RMSE", "B")]'''

TODO_14 = r'''def rmse_14(y_true, y_pred):
    """Root mean squared error, a float."""
    raise NotImplementedError("Ex B9.14: rmse_14")


def intervals_14(n_boot=1000, seed=0):
    """A DataFrame of 8 rows in the order of ROWS_14, columns metric, model, estimate, low, high: the intervals of
    mylearn.eval_stats.bootstrap_ci(metric, truth, predictions, n_boot=n_boot, seed=seed) on the test, with
    accuracy_score and f1_score on PRED_A / PRED_B, roc_auc_score on PROBA_A / PROBA_B, rmse_14 on REG_A / REG_B
    against R_TEST."""
    raise NotImplementedError("Ex B9.14: intervals_14")'''

SOLUTION_14 = r'''def rmse_14(y_true, y_pred):
    """Root mean squared error."""
    y_true, y_pred = np.asarray(y_true, dtype=float), np.asarray(y_pred, dtype=float)
    return float(np.sqrt(np.mean((y_true - y_pred) ** 2)))


def intervals_14(n_boot=1000, seed=0):
    """The 8 intervals of the chapter's two models, one row per (metric, model)."""
    sources = {"accuracy": (accuracy_score, Y_TEST, {"A": PRED_A, "B": PRED_B}),
               "F1": (f1_score, Y_TEST, {"A": PRED_A, "B": PRED_B}),
               "AUC": (roc_auc_score, Y_TEST, {"A": PROBA_A, "B": PROBA_B}),
               "RMSE": (rmse_14, R_TEST, {"A": REG_A, "B": REG_B})}
    rows = []
    for metric, model in ROWS_14:
        fn, truth, preds = sources[metric]
        estimate, low, high = mylearn.eval_stats.bootstrap_ci(fn, truth, preds[model], n_boot=n_boot, seed=seed)
        rows.append({"metric": metric, "model": model, "estimate": estimate, "low": low, "high": high})
    return pd.DataFrame(rows)'''

CHECK_14 = r'''TABLE_14 = None
with checked("B9.14"):
    rng_14 = np.random.default_rng(14)
    y_14, p_14 = rng_14.normal(size=50), rng_14.normal(size=50)
    same("B9.14", "rmse_14 sur 50 valeurs au hasard", rmse_14(y_14, p_14), math.sqrt(np.mean((y_14 - p_14) ** 2)))
    small_14 = intervals_14(n_boot=200, seed=1)
    if not isinstance(small_14, pd.DataFrame) or list(small_14.columns[:5]) != ["metric", "model", "estimate", "low", "high"]:
        verdict("B9.14", False, "", "intervals_14 doit rendre un DataFrame de colonnes metric, model, estimate, low, high.")
        raise StopCheck
    verdict("B9.14", [tuple(r) for r in small_14[["metric", "model"]].itertuples(index=False)] == ROWS_14,
            "les 8 lignes sont dans l'ordre de ROWS_14.", "les lignes ne suivent pas l'ordre de ROWS_14.")
    sources_14 = {"accuracy": (accuracy_score, Y_TEST, {"A": PRED_A, "B": PRED_B}),
                  "F1": (f1_score, Y_TEST, {"A": PRED_A, "B": PRED_B}),
                  "AUC": (roc_auc_score, Y_TEST, {"A": PROBA_A, "B": PROBA_B}),
                  "RMSE": (lambda y, p: math.sqrt(np.mean((y - p) ** 2)), R_TEST, {"A": REG_A, "B": REG_B})}
    for (metric, model), row in zip(ROWS_14, small_14.itertuples(index=False)):
        fn, truth, preds = sources_14[metric]
        same("B9.14", f"{metric} du modèle {model} (n_boot=200, seed=1)", [row.estimate, row.low, row.high],
             boot_reference(fn, truth, preds[model], n_boot=200, seed=1), rtol=1e-9, atol=1e-9)
    TABLE_14 = intervals_14()
    show_14 = TABLE_14.copy()
    show_14["intervalle"] = [f"{e:.3f} [{lo:.3f} ; {hi:.3f}]".replace(".", ",") for e, lo, hi in
                             zip(show_14.estimate, show_14.low, show_14.high)]
    print(show_14[["metric", "model", "intervalle"]].to_string(index=False))
    auc_a_14 = TABLE_14[(TABLE_14.metric == "AUC") & (TABLE_14.model == "A")].iloc[0]
    rmse_b_14 = TABLE_14[(TABLE_14.metric == "RMSE") & (TABLE_14.model == "B")].iloc[0]
    wb.check("B9.14a", float(auc_a_14.low), computed=True)
    wb.check("B9.14b", float(rmse_b_14.high), computed=True)'''

RECORD_14 = r'''table_r14 = intervals_14()
auc_r14 = table_r14[(table_r14.metric == "AUC") & (table_r14.model == "A")].iloc[0]
rmse_r14 = table_r14[(table_r14.metric == "RMSE") & (table_r14.model == "B")].iloc[0]
wb.record("B9.14a", float(auc_r14.low), decimals=4, mistakes={
    "c'est l'AUC sur tout le test, pas la borne basse de son intervalle": float(auc_r14.estimate),
    "c'est la borne haute : la vérification attend la borne basse": float(auc_r14.high),
    "l'AUC se calcule sur les probabilités (PROBA_A), pas sur les classes prédites": float(
        boot_reference(roc_auc_score, Y_TEST, PRED_A, n_boot=1000, seed=0)[1])})
wb.record("B9.14b", float(rmse_r14.high), decimals=4, mistakes={
    "c'est la borne basse : la vérification attend la borne haute": float(rmse_r14.low),
    "c'est la MSE, pas la RMSE : prends la racine carrée": float(
        boot_reference(lambda y, p: np.mean((y - p) ** 2), R_TEST, REG_B, n_boot=1000, seed=0)[2])})'''

# --- 📈 B9.15 --------------------------------------------------------------------------------------------------------
GIVEN_15 = r'''# Provided: the intervals of each model and of the paired difference A − B, for the four metrics (≈ 15 s)
rmse_15 = lambda y, p: math.sqrt(np.mean((np.asarray(y) - np.asarray(p)) ** 2))
SOURCES_15 = {"accuracy": (accuracy_score, Y_TEST, PRED_A, PRED_B), "F1": (f1_score, Y_TEST, PRED_A, PRED_B),
              "AUC": (roc_auc_score, Y_TEST, PROBA_A, PROBA_B), "RMSE": (rmse_15, R_TEST, REG_A, REG_B)}
FOREST_15 = {}
for name, (fn, truth, pa, pb) in SOURCES_15.items():
    FOREST_15[name] = {"A": boot_reference(fn, truth, pa, n_boot=500), "B": boot_reference(fn, truth, pb, n_boot=500),
                       "A − B": boot_reference(fn, truth, pa, pb, n_boot=500)}
fig_15, axes_15 = plt.subplots(1, 4, figsize=(13, 2.8))
for ax, (name, rows) in zip(axes_15, FOREST_15.items()):
    for k, (label, (est, low, high)) in enumerate(list(rows.items())[:2]):
        ax.plot([low, high], [1 - k, 1 - k], lw=3, color="#2a78d6")
        ax.plot([est], [1 - k], "ko", ms=4)
    ax.set_yticks([1, 0], ["A", "B"])
    ax.set_title(name)
    inset = ax.inset_axes([0.0, -0.95, 1.0, 0.45])
    est, low, high = rows["A − B"]
    inset.plot([low, high], [0, 0], lw=3, color="#eb6834")
    inset.plot([est], [0], "ko", ms=4)
    inset.axvline(0, color="grey", ls=":")
    inset.set_yticks([0], ["A − B"])
    span = max(abs(low), abs(high)) * 1.3
    inset.set_xlim(-span, span)
plt.subplots_adjust(bottom=0.45, wspace=0.45)
plt.show()
for name, rows in FOREST_15.items():
    print(name.ljust(9), "  ".join(f"{label} {e:.4f} [{lo:.4f} ; {hi:.4f}]".replace(".", ",")
                                    for label, (e, lo, hi) in rows.items()))'''

TODO_15 = r'''overlap_15 = ...      # a) do the accuracy intervals of A and B overlap? True or False
zero_15 = ...         # b) does the paired interval A − B of the accuracy contain 0? True or False
verdict_15 = ...      # c) "A": A beats B in accuracy at 5 % ; "B": no conclusion, the two intervals overlap ;
                      #    "C": B beats A
rmse_15_answer = ...  # d) the RMSE: "A": A is clearly better ; "B": B is clearly better ; "C": no conclusion
auc_zero_15 = ...     # e) does the paired interval A − B of the AUC contain 0? True or False'''

CHECK_15 = r'''wb.check("B9.15a", overlap_15)
wb.check("B9.15b", zero_15)
wb.check("B9.15c", verdict_15)
wb.check("B9.15d", rmse_15_answer)
wb.check("B9.15e", auc_zero_15)'''

# =====================================================================================================================
# Part C · tests
# =====================================================================================================================
CHECK_16 = r'''def mcnemar_reference(y, a, b, exact):
    right_a, right_b = np.asarray(a) == np.asarray(y), np.asarray(b) == np.asarray(y)
    nb, nc = int(np.sum(right_a & ~right_b)), int(np.sum(~right_a & right_b))
    if nb + nc == 0:
        return nb, nc, 1.0
    if exact:
        return nb, nc, float(min(1.0, stats.binomtest(min(nb, nc), nb + nc, 0.5).pvalue))
    return nb, nc, float(stats.chi2.sf((abs(nb - nc) - 1) ** 2 / (nb + nc), df=1))


def permutation_reference(metric, y, a, b, n_perm, seed):
    y, a, b = np.asarray(y), np.asarray(a), np.asarray(b)
    observed, rng, count = metric(y, a) - metric(y, b), np.random.default_rng(seed), 0
    for _ in range(n_perm):
        swap = rng.random(len(y)) < 0.5
        count += abs(metric(y, np.where(swap, b, a)) - metric(y, np.where(swap, a, b))) >= abs(observed) - 1e-12
    return observed, (count + 1) / (n_perm + 1)


with checked("B9.16"):
    S = mylearn.eval_stats
    got_16 = S.mcnemar_test(Y_DOC, A_DOC, B_DOC)
    same("B9.16", "mcnemar_test : l'exemple de la docstring (test exact)", np.array(got_16, dtype=float), [3, 0, 0.25])
    same("B9.16", "mcnemar_test(exact=False) de la docstring", S.mcnemar_test(Y_DOC, A_DOC, B_DOC, exact=False)[2],
         0.24821307898992362)
    for exact_16 in (True, False):
        same("B9.16", f"mcnemar_test sur California, A contre B, exact={exact_16}",
             np.array(S.mcnemar_test(Y_TEST, PRED_A, PRED_B, exact=exact_16), dtype=float),
             mcnemar_reference(Y_TEST, PRED_A, PRED_B, exact_16))
    same("B9.16", "mcnemar_test sans désaccord", np.array(S.mcnemar_test(Y_DOC, A_DOC, A_DOC.copy()), dtype=float),
         [0, 0, 1.0])
    same("B9.16", "permutation_test sur California (n_perm=300, seed=5)",
         np.array(S.permutation_test(accuracy, Y_TEST, PRED_A, PRED_B, n_perm=300, seed=5), dtype=float),
         permutation_reference(accuracy, Y_TEST, PRED_A, PRED_B, 300, 5))
    same("B9.16", "permutation_test d'un modèle avec lui-même",
         np.array(S.permutation_test(accuracy, Y_DOC, A_DOC, A_DOC.copy(), n_perm=99), dtype=float), [0.0, 1.0])
    refuses("B9.16", "mcnemar_test sur des entrées vides", lambda: S.mcnemar_test([], [], []))
    refuses("B9.16", "permutation_test avec n_perm = 0", lambda: S.permutation_test(accuracy, Y_DOC, A_DOC, B_DOC, n_perm=0))'''

# --- 🔮 B9.17 --------------------------------------------------------------------------------------------------------
GIVEN_17 = r'''def scenario_17(both_right, a_only, b_only, both_wrong, seed=17):
    """Truth and the predictions of two binary classifiers with exactly these four counts, in a shuffled order."""
    kinds = np.repeat([0, 1, 2, 3], [both_right, a_only, b_only, both_wrong])
    kinds = np.random.default_rng(seed).permutation(kinds)
    y = np.random.default_rng(seed + 1).integers(0, 2, size=len(kinds))
    a = np.where((kinds == 0) | (kinds == 1), y, 1 - y)
    b = np.where((kinds == 0) | (kinds == 2), y, 1 - y)
    return y, a, b


FEW_17 = scenario_17(both_right=1670, a_only=30, b_only=50, both_wrong=250)     # A 85,0 %, B 86,0 %, 80 désaccords
MANY_17 = scenario_17(both_right=1510, a_only=190, b_only=210, both_wrong=90)   # A 85,0 %, B 86,0 %, 400 désaccords
for name, (y, a, b) in (("FEW_17", FEW_17), ("MANY_17", MANY_17)):
    print(f"{name} : A {pts(accuracy(y, a))} %, B {pts(accuracy(y, b))} %, désaccords {int(np.sum(a != b))}")'''

TODO_17 = r'''few_17 = ...        # a) FEW_17 (80 disagreements): is McNemar (chi-square, corrected) significant at 5 %? True or False
many_17 = ...       # b) MANY_17 (400 disagreements): significant at 5 %? True or False
unpaired_17 = ...   # c) a test that ignores the pairing (two proportions 85.0 % and 86.0 % of 2 000 examples each):
                    #    significant at 5 %? True or False'''

EXPERIMENT_17 = r'''def corrected_p_17(y, a, b):
    nb, nc = int(np.sum((a == y) & (b != y))), int(np.sum((a != y) & (b == y)))
    return float(stats.chi2.sf((abs(nb - nc) - 1) ** 2 / (nb + nc), df=1)), nb, nc


p_few_17, *counts_few_17 = corrected_p_17(*FEW_17)
p_many_17, *counts_many_17 = corrected_p_17(*MANY_17)
pa_17, pb_17, n_17 = 0.85, 0.86, 2000
pooled_17 = (pa_17 + pb_17) / 2
z_17 = (pb_17 - pa_17) / math.sqrt(2 * pooled_17 * (1 - pooled_17) / n_17)
p_unpaired_17 = float(2 * stats.norm.sf(abs(z_17)))
print(f"FEW_17  : A gagne {counts_few_17[0]}, B gagne {counts_few_17[1]} : McNemar p = {fr(p_few_17, 4)}")
print(f"MANY_17 : A gagne {counts_many_17[0]}, B gagne {counts_many_17[1]} : McNemar p = {fr(p_many_17, 4)}")
print(f"sans appariement (deux proportions) : z = {fr(z_17, 2)}, p = {fr(p_unpaired_17, 4)}")
wb.check("B9.17a", few_17)
wb.check("B9.17b", many_17)
wb.check("B9.17c", unpaired_17)'''

MEASURED_17 = {"few_17": "bool(p_few_17 < 0.05)", "many_17": "bool(p_many_17 < 0.05)",
               "unpaired_17": "bool(p_unpaired_17 < 0.05)"}

# --- 🐛 B9.18 --------------------------------------------------------------------------------------------------------
GIVEN_18 = r'''from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

PENGUINS = datasets.load_penguins(dropna=True)
MEASURES = ["bill_length_mm", "bill_depth_mm", "flipper_length_mm", "body_mass_g"]
XP_TR, XP_TE, YP_TR, YP_TE = train_test_split(PENGUINS[MEASURES], PENGUINS["species"].to_numpy(), test_size=0.3,
                                              random_state=18, stratify=PENGUINS["species"])
PA_18 = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000)).fit(XP_TR, YP_TR).predict(XP_TE)
PB_18 = DecisionTreeClassifier(max_depth=2, random_state=0).fit(XP_TR, YP_TR).predict(XP_TE)
print(f"Penguins : {len(YP_TE)} manchots de test ; régression logistique {pts(accuracy(YP_TE, PA_18))} %, "
      f"arbre de profondeur 2 {pts(accuracy(YP_TE, PB_18))} %")'''

BUGGY_18 = r'''def compare_models_18(y_true, pred_a, pred_b, n_boot=1000, seed=0):
    """Compare A and B on the same test examples: the accuracy gap A − B, its paired 95 % interval, McNemar's p-value
    (chi-square with the continuity correction, two-sided), and the model that wins at 5 % ("aucun" otherwise)."""
    y_true, pred_a, pred_b = np.asarray(y_true), np.asarray(pred_a), np.asarray(pred_b)
    rng = np.random.default_rng(seed)                                             # (A)
    n = len(y_true)
    gap = np.mean(pred_a == y_true) - np.mean(pred_b == y_true)                   # (B)
    diffs = []
    for _ in range(n_boot):
        i_a = rng.integers(0, n, size=n)
        i_b = rng.integers(0, n, size=n)                                          # (C)
        diffs.append(np.mean(pred_a[i_a] == y_true[i_a]) - np.mean(pred_b[i_b] == y_true[i_b]))
    low, high = np.percentile(diffs, [5, 95])                                     # (D)
    b = int(np.sum((pred_a == y_true) & (pred_b != y_true)))                      # (E)
    c = int(np.sum((pred_a != y_true) & (pred_b == y_true)))
    statistic = (abs(b - c) - 1) ** 2 / n                                         # (F)
    p_value = stats.chi2.sf(statistic, df=1) / 2                                  # (G)
    winner = "A" if gap > 0 else "B"
    better = winner if p_value < 0.05 else "aucun"                                # (H)
    return {"gap": gap, "low": low, "high": high, "p_value": p_value, "better": better}'''

TODO_18 = r'''bug_lines_18 = ...   # the letters of the faulty lines, e.g. "AB" (then correct them in the function below)

''' + BUGGY_18

SOLUTION_18 = r'''bug_lines_18 = "CDFG"


def compare_models_18(y_true, pred_a, pred_b, n_boot=1000, seed=0):
    """Compare A and B on the same test examples: the accuracy gap A − B, its paired 95 % interval, McNemar's p-value
    (chi-square with the continuity correction, two-sided), and the model that wins at 5 % ("aucun" otherwise)."""
    y_true, pred_a, pred_b = np.asarray(y_true), np.asarray(pred_a), np.asarray(pred_b)
    rng = np.random.default_rng(seed)                                             # (A)
    n = len(y_true)
    gap = np.mean(pred_a == y_true) - np.mean(pred_b == y_true)                   # (B)
    diffs = []
    for _ in range(n_boot):
        i = rng.integers(0, n, size=n)                                            # (C) one index for both models
        diffs.append(np.mean(pred_a[i] == y_true[i]) - np.mean(pred_b[i] == y_true[i]))
    low, high = np.percentile(diffs, [2.5, 97.5])                                 # (D) 95 %: 2.5 % on each side
    b = int(np.sum((pred_a == y_true) & (pred_b != y_true)))                      # (E)
    c = int(np.sum((pred_a != y_true) & (pred_b == y_true)))
    statistic = (abs(b - c) - 1) ** 2 / (b + c) if b + c else 0.0                 # (F) the disagreements only
    p_value = stats.chi2.sf(statistic, df=1) if b + c else 1.0                    # (G) the chi-square is two-sided
    winner = "A" if gap > 0 else "B"
    better = winner if p_value < 0.05 else "aucun"                                # (H)
    return {"gap": gap, "low": low, "high": high, "p_value": p_value, "better": better}'''

CHECK_18 = r'''wb.check("B9.18", bug_lines_18)
with checked("B9.18"):
    if not untouched("B9.18", compare_models_18, DIGEST_18, "compare_models_18"):
        got_18 = compare_models_18(YP_TE, PA_18, PB_18, n_boot=800, seed=4)
        gap_18, low_18, high_18 = boot_reference(accuracy, YP_TE, PA_18, PB_18, n_boot=800, seed=4)
        right_a_18, right_b_18 = PA_18 == YP_TE, PB_18 == YP_TE
        b_18, c_18 = int(np.sum(right_a_18 & ~right_b_18)), int(np.sum(~right_a_18 & right_b_18))
        p_18 = float(stats.chi2.sf((abs(b_18 - c_18) - 1) ** 2 / (b_18 + c_18), df=1))
        same("B9.18", "gap", got_18["gap"], gap_18)
        same("B9.18", "[low, high] : l'intervalle apparié à 95 %", [got_18["low"], got_18["high"]], [low_18, high_18])
        same("B9.18", "p_value : McNemar corrigé, sur les désaccords, bilatéral", got_18["p_value"], p_18)
        better_18 = ("A" if gap_18 > 0 else "B") if p_18 < 0.05 else "aucun"
        verdict("B9.18", got_18["better"] == better_18, f"better = {better_18!r}.",
                f"better vaut {got_18['better']!r}, attendu {better_18!r}.")
        print(f"Penguins : A − B = {points(gap_18)} [{pts(low_18)} ; {pts(high_18)}], désaccords : A en gagne {b_18}, "
              f"B {c_18} ; McNemar corrigé p = {fr(p_18)}")'''

# --- 🔬 B9.19 --------------------------------------------------------------------------------------------------------
TODO_19 = r'''def naive_t_19(diffs):
    """Two-sided p-value of the paired t-test on the fold differences: t = mean / (s / sqrt(k)), s the corrected
    standard deviation (ddof=1), k the number of differences, k - 1 degrees of freedom (stats.t.sf)."""
    raise NotImplementedError("Ex B9.19: naive_t_19")


def corrected_t_19(diffs, test_share):
    """The same with the variance of Nadeau and Bengio: (1 / k + n_test / n_train) * s**2 instead of s**2 / k, with
    n_test / n_train = test_share / (1 - test_share) (0.1 for 10 folds: 1/9)."""
    raise NotImplementedError("Ex B9.19: corrected_t_19")'''

SOLUTION_19 = r'''def naive_t_19(diffs):
    """Paired t-test as if the k differences were independent."""
    d = np.asarray(diffs, dtype=float)
    k = len(d)
    t = d.mean() / (d.std(ddof=1) / math.sqrt(k))
    return float(2 * stats.t.sf(abs(t), k - 1))


def corrected_t_19(diffs, test_share):
    """Corrected resampled t-test (Nadeau and Bengio, 2003)."""
    d = np.asarray(diffs, dtype=float)
    k = len(d)
    t = d.mean() / math.sqrt((1 / k + test_share / (1 - test_share)) * d.var(ddof=1))
    return float(2 * stats.t.sf(abs(t), k - 1))'''

CHECK_19 = r'''N_DATASETS_19 = 100 if FAST_MODE else 300
RATES_19 = None
with checked("B9.19"):
    rng_19 = np.random.default_rng(19)
    for k_19 in (5, 10, 30):
        d_19 = rng_19.normal(0.01, 0.03, size=k_19)
        same("B9.19", f"naive_t_19 sur {k_19} différences (contre scipy.stats.ttest_1samp)", naive_t_19(d_19),
             stats.ttest_1samp(d_19, 0).pvalue)
        t_19 = d_19.mean() / math.sqrt((1 / k_19 + 1 / 9) * d_19.var(ddof=1))
        same("B9.19", f"corrected_t_19 sur {k_19} différences, test_share = 0,1", corrected_t_19(d_19, 0.1),
             2 * stats.t.sf(abs(t_19), k_19 - 1))
    start_19 = time.perf_counter()
    p_19 = {"10 folds, t naïf": [], "10 × 10 folds, t naïf": [], "10 × 10 folds, t corrigé": []}
    for seed_19 in range(N_DATASETS_19):
        d_19 = eval_data.null_cv_diffs(seed_19)          # 100 fold differences of two models of equal value
        p_19["10 folds, t naïf"].append(naive_t_19(d_19[:10]))
        p_19["10 × 10 folds, t naïf"].append(naive_t_19(d_19))
        p_19["10 × 10 folds, t corrigé"].append(corrected_t_19(d_19, 0.1))
    RATES_19 = {name: float(np.mean(np.array(ps) < 0.05)) for name, ps in p_19.items()}
    print(f"{N_DATASETS_19} datasets, deux modèles de même valeur ({time.perf_counter() - start_19:.0f} s) : "
          "part des tests qui concluent à un écart (à 5 %)")
    for name, rate in RATES_19.items():
        print(f"  {name:<26} {pts(rate, 0)} %")
    wb.check("B9.19", float(np.mean(np.array(p_19["10 × 10 folds, t naïf"][:100]) < 0.05)), computed=True)
    fig_19, ax_19 = plt.subplots(figsize=(6.5, 2.8))
    ax_19.barh(list(RATES_19), [100 * r for r in RATES_19.values()], color=["#2a78d6", "#eb6834", "#1baf7a"])
    ax_19.axvline(5, color="grey", ls="--")
    ax_19.set_xlabel("faux positifs (%) : la ligne grise est le 5 % promis")
    plt.show()'''

RECORD_19 = r'''naive_r19 = float(np.mean(np.array(p_19["10 × 10 folds, t naïf"][:100]) < 0.05))
corrected_r19 = float(np.mean(np.array(p_19["10 × 10 folds, t corrigé"][:100]) < 0.05))
wb.record("B9.19", naive_r19, decimals=4, mistakes={
    "c'est le taux du t corrigé : la vérification attend celui du t naïf sur 10 × 10 folds": corrected_r19})'''

# =====================================================================================================================
# Part D · power and A/B tests
# =====================================================================================================================
CHECK_20 = r'''with checked("B9.20"):
    S = mylearn.eval_stats
    same("B9.20", "sample_size_for_gap(0.80, 0.02) de la docstring", S.sample_size_for_gap(0.80, 0.02), 6039)
    same("B9.20", "sample_size_for_gap(0.5, 0.05) de la docstring", S.sample_size_for_gap(0.5, 0.05), 1565)
    for p_20, gap_20, power_20 in ((0.9, 0.01, 0.8), (0.03, 0.006, 0.9), (0.7, -0.05, 0.8)):
        n_20 = S.sample_size_for_gap(p_20, gap_20, power=power_20)
        verdict("B9.20", isinstance(n_20, (int, np.integer)) and power_reference(n_20, p_20, gap_20) >= power_20 - 1e-9
                > power_reference(n_20 - 1, p_20, gap_20) - 2e-9,
                f"p = {p_20}, écart {gap_20}, puissance {power_20} : n = {n_20}, le plus petit qui l'atteint.",
                f"p = {p_20}, écart {gap_20}, puissance {power_20} : n = {n_20!r} n'est pas le plus petit entier dont la "
                f"puissance atteint {power_20} (puissance à n : {power_reference(n_20, p_20, gap_20):.4f}).")
    refuses("B9.20", "un écart nul", lambda: S.sample_size_for_gap(0.8, 0.0))
    refuses("B9.20", "power = 80 (un pourcentage)", lambda: S.sample_size_for_gap(0.8, 0.02, power=80))'''

WIDGET_21 = r'''# Provided: the power of a two-sided z-test at 5 %, for an accuracy (or a rate) of 0.80 in group A
def power_curve_21(ax, n=2000, gap=0.02):
    grid = np.geomspace(100, 50_000, 200)
    p1, p2 = 0.80, 0.80 + gap
    p_bar = (p1 + p2) / 2
    curve = lambda m: stats.norm.cdf((gap * np.sqrt(m) - 1.959964 * np.sqrt(2 * p_bar * (1 - p_bar)))
                                     / np.sqrt(p1 * (1 - p1) + p2 * (1 - p2)))
    ax.plot(grid, curve(grid), color="#2a78d6", lw=2)
    ax.plot([n], [curve(n)], "o", color="#eb6834", ms=9)
    ax.axhline(0.8, color="grey", ls=":")
    ax.set_xscale("log")
    ax.set_ylim(0, 1.02)
    ax.set_xlabel("exemples par groupe")
    ax.set_ylabel("puissance")
    ax.set_title(f"écart vrai {gap * 100:.1f} points : puissance {100 * curve(n):.0f} % à n = {n:.0f}".replace(".", ","))


wbw.explore(power_curve_21, n=(100, 20000), gap=(0.005, 0.05), vary="n", grid={"n": [500, 2000, 6000, 20000]})
plt.show()'''

TODO_21 = r'''def simulated_power_21(p, gap, n, n_sims=4000, seed=0):
    """The share of n_sims simulated A/B tests, n examples per group, where a two-sided pooled z-test at 5 % sees the
    gap: rng = np.random.default_rng(seed); x_a = rng.binomial(n, p, n_sims), then x_b = rng.binomial(n, p + gap,
    n_sims); p_hat = (x_a + x_b) / (2 n); z = (x_b / n - x_a / n) / sqrt(2 p_hat (1 - p_hat) / n); seen when
    |z| > 1.959964. A float."""
    raise NotImplementedError("Ex B9.21: simulated_power_21")'''

SOLUTION_21 = r'''def simulated_power_21(p, gap, n, n_sims=4000, seed=0):
    """Monte Carlo power of the pooled two-proportion z-test."""
    rng = np.random.default_rng(seed)
    x_a = rng.binomial(n, p, n_sims)
    x_b = rng.binomial(n, p + gap, n_sims)
    p_hat = (x_a + x_b) / (2 * n)
    z = (x_b / n - x_a / n) / np.sqrt(2 * p_hat * (1 - p_hat) / n)
    return float(np.mean(np.abs(z) > 1.959964))'''

CHECK_21 = r'''def simulated_reference(p, gap, n, n_sims, seed):
    rng = np.random.default_rng(seed)
    x_a, x_b = rng.binomial(n, p, n_sims), rng.binomial(n, p + gap, n_sims)
    p_hat = (x_a + x_b) / (2 * n)
    return float(np.mean(np.abs((x_b - x_a) / n / np.sqrt(2 * p_hat * (1 - p_hat) / n)) > 1.959964))


with checked("B9.21"):
    for args_21 in ((0.8, 0.02, 1000, 500, 1), (0.5, 0.05, 1565, 2000, 2)):
        same("B9.21", f"simulated_power_21{args_21}", simulated_power_21(*args_21), simulated_reference(*args_21))
    N80_21 = 6039                                          # sample_size_for_gap(0.80, 0.02): the docstring of B9.20
    sizes_21 = [N80_21 // 4, N80_21 // 2, N80_21, 2 * N80_21]
    sims_21 = [simulated_power_21(0.8, 0.02, n, 4000, 21) for n in sizes_21]
    closed_21 = [power_reference(n, 0.8, 0.02) for n in sizes_21]
    for n, s, c in zip(sizes_21, sims_21, closed_21):
        print(f"n = {n:>6} par groupe : simulée {pts(s, 1)} %, formule {pts(c, 1)} %")
    wb.check("B9.21", simulated_power_21(0.8, 0.02, N80_21, 4000, 21), computed=True)'''

RECORD_21 = r'''wb.record("B9.21", simulated_power_21(0.8, 0.02, 6039, 4000, 21), decimals=4, mistakes={
    "c'est la puissance de la formule, pas celle de ta simulation": float(power_reference(6039, 0.8, 0.02))})'''

# --- 🔮 B9.22 --------------------------------------------------------------------------------------------------------
TODO_22 = r'''peek_22 = ...   # a) A/A test, 20 days of 500 visitors per group, rate 5 % in both: looked at every evening, stopped as
                #    soon as p < 0.05: the share of tests that declare a winner. "A" ≈ 5 %, "B" ≈ 10 %,
                #    "C" 15 to 35 %, "D" more than 50 %
end_22 = ...    # b) the same tests, looked at only once, on the evening of day 20: the same four options'''

EXPERIMENT_22 = r'''rng_22 = np.random.default_rng(22)
tests_22, days_22, per_day_22, rate_22 = 4000, 20, 500, 0.05
conv_a_22 = rng_22.binomial(per_day_22, rate_22, size=(tests_22, days_22)).cumsum(axis=1)
conv_b_22 = rng_22.binomial(per_day_22, rate_22, size=(tests_22, days_22)).cumsum(axis=1)
seen_22 = per_day_22 * np.arange(1, days_22 + 1)
pooled_22 = (conv_a_22 + conv_b_22) / (2 * seen_22)
z_22 = (conv_b_22 - conv_a_22) / seen_22 / np.sqrt(2 * pooled_22 * (1 - pooled_22) / seen_22)
p_22 = 2 * stats.norm.sf(np.abs(z_22))
peek_rate_22 = float(np.mean((p_22 < 0.05).any(axis=1)))
end_rate_22 = float(np.mean(p_22[:, -1] < 0.05))
print(f"{tests_22} A/A tests : regardés chaque soir, {pts(peek_rate_22, 1)} % déclarent un gagnant ; "
      f"regardés une fois au jour {days_22}, {pts(end_rate_22, 1)} %")
wb.check("B9.22a", peek_22)
wb.check("B9.22b", end_22)'''

MEASURED_22 = {
    "peek_22": ("peek_rate_22", 'lambda v: "A" if v < 0.075 else "B" if v < 0.15 else "C" if v <= 0.35 else "D"',
                'unit="%"'),
    "end_22": ("end_rate_22", 'lambda v: "A" if v < 0.075 else "B" if v < 0.15 else "C" if v <= 0.35 else "D"',
               'unit="%"'),
}

# =====================================================================================================================
# Part E · traps and reporting
# =====================================================================================================================
TODO_23 = r'''from sklearn.linear_model import LogisticRegression


def twenty_models_23(X_train, y_train):
    """For k in range(20): LogisticRegression() fitted on the columns eval_data.window(k) of X_train (3 neighbouring
    features of 20). A list of 20 fitted models."""
    raise NotImplementedError("Ex B9.23: twenty_models_23")


def scores_23(models, X, y):
    """The accuracy of each model k on (X, y), each one on its own columns eval_data.window(k): an array of 20."""
    raise NotImplementedError("Ex B9.23: scores_23")


def winner_optimism_23(val_scores, test_scores):
    """val_scores[best] - test_scores[best], best = np.argmax(val_scores): how much the winner of the validation
    loses on a test it never saw. A float."""
    raise NotImplementedError("Ex B9.23: winner_optimism_23")


def family_error_23(pvalues, alpha=0.05, bonferroni=False):
    """pvalues: an array (n_sims, m), m tests per simulation. The share of the simulations with at least one p-value
    below alpha (below alpha / m with bonferroni=True). A float."""
    raise NotImplementedError("Ex B9.23: family_error_23")'''

SOLUTION_23 = r'''from sklearn.linear_model import LogisticRegression


def twenty_models_23(X_train, y_train):
    """Twenty logistic regressions, model k on the features window(k)."""
    return [LogisticRegression().fit(X_train[:, eval_data.window(k)], y_train) for k in range(20)]


def scores_23(models, X, y):
    """The accuracy of each model on its own features."""
    return np.array([m.score(X[:, eval_data.window(k)], y) for k, m in enumerate(models)])


def winner_optimism_23(val_scores, test_scores):
    """What the validation winner loses on the test."""
    best = int(np.argmax(val_scores))
    return float(val_scores[best] - test_scores[best])


def family_error_23(pvalues, alpha=0.05, bonferroni=False):
    """The family-wise error rate of m tests per simulation."""
    pvalues = np.asarray(pvalues, dtype=float)
    threshold = alpha / pvalues.shape[1] if bonferroni else alpha
    return float(np.mean((pvalues < threshold).any(axis=1)))'''

CHECK_23 = r'''OPTIMISM_23 = None
with checked("B9.23"):
    X_tr_23, y_tr_23 = eval_data.symmetric_data(1000, seed=1)
    models_23 = twenty_models_23(X_tr_23, y_tr_23)
    verdict("B9.23", len(models_23) == 20 and all(list(m.coef_.shape) == [1, 3] for m in models_23),
            "20 modèles, chacun sur 3 features.", "twenty_models_23 doit rendre 20 modèles ajustés sur 3 features.")
    X_v_23, y_v_23 = eval_data.symmetric_data(300, seed=1000)
    want_23 = [LogisticRegression().fit(X_tr_23[:, eval_data.window(k)], y_tr_23).score(X_v_23[:, eval_data.window(k)],
                                                                                          y_v_23) for k in range(20)]
    same("B9.23", "scores_23 sur une validation de 300 exemples", scores_23(models_23, X_v_23, y_v_23), want_23)
    same("B9.23", "winner_optimism_23 d'un petit exemple", winner_optimism_23(np.array([0.6, 0.7, 0.65]),
                                                                              np.array([0.62, 0.61, 0.66])), 0.09)
    pv_23 = np.array([[0.2, 0.03, 0.9], [0.5, 0.4, 0.06], [0.011, 0.8, 0.7], [0.02, 0.01, 0.3]])
    same("B9.23", "family_error_23 de 4 simulations de 3 tests", family_error_23(pv_23), 0.75)
    same("B9.23", "family_error_23(..., bonferroni=True) : seuil 0,05 / 3", family_error_23(pv_23, bonferroni=True), 0.5)
    gaps_23, best_val_23, best_test_23 = [], [], []
    for rep in range(30):
        X_v, y_v = eval_data.symmetric_data(300, seed=1000 + rep)
        X_t, y_t = eval_data.symmetric_data(2000, seed=5000 + rep)
        val, test = scores_23(models_23, X_v, y_v), scores_23(models_23, X_t, y_t)
        gaps_23.append(winner_optimism_23(val, test))
        best_val_23.append(val.max())
        best_test_23.append(test[int(np.argmax(val))])
    OPTIMISM_23 = float(np.mean(gaps_23))
    print(f"30 validations de 300 exemples : le gagnant y fait en moyenne {pts(np.mean(best_val_23))} %, "
          f"puis {pts(np.mean(best_test_23))} % sur un test de 2 000 exemples (optimisme moyen {points(OPTIMISM_23)})")
    wb.check("B9.23", OPTIMISM_23, computed=True)
    null_p_23 = np.random.default_rng(23).random((5000, 20))   # 20 comparisons where nothing differs, 5 000 times
    print(f"20 comparaisons sans aucun écart vrai : au moins un « gagnant » à 5 % dans "
          f"{pts(family_error_23(null_p_23))} % des cas ; avec Bonferroni (0,05 / 20) : "
          f"{pts(family_error_23(null_p_23, bonferroni=True))} %")'''

RECORD_23 = r'''X_tr_r23, y_tr_r23 = eval_data.symmetric_data(1000, seed=1)
models_r23 = twenty_models_23(X_tr_r23, y_tr_r23)
gaps_r23, mean_gap_r23 = [], []
for rep in range(30):
    X_v, y_v = eval_data.symmetric_data(300, seed=1000 + rep)
    X_t, y_t = eval_data.symmetric_data(2000, seed=5000 + rep)
    val, test = scores_23(models_r23, X_v, y_v), scores_23(models_r23, X_t, y_t)
    gaps_r23.append(winner_optimism_23(val, test))
    mean_gap_r23.append(val.mean() - test.mean())
wb.record("B9.23", float(np.mean(gaps_r23)), decimals=4, mistakes={
    "c'est l'écart moyen de tous les modèles : la vérification attend celui du gagnant de la validation": float(
        np.mean(mean_gap_r23))})'''

# --- 📦 B9.24 --------------------------------------------------------------------------------------------------------
TODO_24 = r'''def fr_interval_24(estimate, low, high, digits=1, unit="%"):
    """'89,9 % [88,5 ; 91,2]': with unit "%" or "points", the three values × 100, the unit after the estimate (" %",
    " points"); with unit "", the values as they are ('0,964 [0,957 ; 0,971]' with digits=3). Rounded to `digits`
    decimals with a decimal comma; a negative value is written with a minus sign "−" (U+2212)."""
    raise NotImplementedError("Ex B9.24: fr_interval_24")


def results_table_24(n_boot=1000, seed=0):
    """A DataFrame, one row per line of the report, in this order: "A accuracy", "B accuracy", "A AUC", "B AUC",
    "A − B accuracy", "A − B AUC"; columns "ligne", "estimation", "basse", "haute" (floats) and "texte"
    (fr_interval_24 with 1 decimal: unit "%" for a model, "points" for a difference). mylearn.eval_stats: bootstrap_ci for one model (PRED_* for the accuracy,
    PROBA_* for the AUC), paired_bootstrap_diff for A − B, all with n_boot and seed."""
    raise NotImplementedError("Ex B9.24: results_table_24")'''

SOLUTION_24 = r'''def fr_interval_24(estimate, low, high, digits=1, unit="%"):
    """An estimate and its interval, written the French way."""
    scale = 100 if unit else 1

    def f(x):
        return f"{scale * x:.{digits}f}".replace(".", ",").replace("-", "−")

    return f"{f(estimate)}{' ' + unit if unit else ''} [{f(low)} ; {f(high)}]"


def results_table_24(n_boot=1000, seed=0):
    """The six lines of the report: each model, then the paired differences."""
    S = mylearn.eval_stats
    lines = [("A accuracy", S.bootstrap_ci(accuracy_score, Y_TEST, PRED_A, n_boot=n_boot, seed=seed)),
             ("B accuracy", S.bootstrap_ci(accuracy_score, Y_TEST, PRED_B, n_boot=n_boot, seed=seed)),
             ("A AUC", S.bootstrap_ci(roc_auc_score, Y_TEST, PROBA_A, n_boot=n_boot, seed=seed)),
             ("B AUC", S.bootstrap_ci(roc_auc_score, Y_TEST, PROBA_B, n_boot=n_boot, seed=seed)),
             ("A − B accuracy", S.paired_bootstrap_diff(accuracy_score, Y_TEST, PRED_A, PRED_B, n_boot=n_boot, seed=seed)),
             ("A − B AUC", S.paired_bootstrap_diff(roc_auc_score, Y_TEST, PROBA_A, PROBA_B, n_boot=n_boot, seed=seed))]
    return pd.DataFrame([{"ligne": name, "estimation": e, "basse": lo, "haute": hi,
                          "texte": fr_interval_24(e, lo, hi, unit="points" if name.startswith("A − B") else "%")}
                         for name, (e, lo, hi) in lines])'''

CHECK_24 = r'''REPORT_24 = None
with checked("B9.24"):
    for args_24, want_24 in (((0.8993, 0.8851, 0.9116), "89,9 % [88,5 ; 91,2]"),
                             ((0.0172, -0.0021, 0.0274, 1, "points"), "1,7 points [−0,2 ; 2,7]"),
                             ((0.96436, 0.95731, 0.97108, 3, ""), "0,964 [0,957 ; 0,971]")):
        got_24 = fr_interval_24(*args_24)
        verdict("B9.24", got_24 == want_24, f"fr_interval_24{args_24} = {want_24!r}.",
                f"fr_interval_24{args_24} : attendu {want_24!r}, reçu {got_24!r}.")
    table_24 = results_table_24(n_boot=200, seed=2)
    if not isinstance(table_24, pd.DataFrame) or list(table_24.columns[:5]) != ["ligne", "estimation", "basse", "haute",
                                                                                "texte"]:
        verdict("B9.24", False, "", "results_table_24 doit rendre un DataFrame de colonnes ligne, estimation, basse, "
                                    "haute, texte.")
        raise StopCheck
    refs_24 = [boot_reference(accuracy_score, Y_TEST, PRED_A, n_boot=200, seed=2),
               boot_reference(accuracy_score, Y_TEST, PRED_B, n_boot=200, seed=2),
               boot_reference(roc_auc_score, Y_TEST, PROBA_A, n_boot=200, seed=2),
               boot_reference(roc_auc_score, Y_TEST, PROBA_B, n_boot=200, seed=2),
               boot_reference(accuracy_score, Y_TEST, PRED_A, PRED_B, n_boot=200, seed=2),
               boot_reference(roc_auc_score, Y_TEST, PROBA_A, PROBA_B, n_boot=200, seed=2)]
    names_24 = ["A accuracy", "B accuracy", "A AUC", "B AUC", "A − B accuracy", "A − B AUC"]
    verdict("B9.24", list(table_24["ligne"]) == names_24, "les six lignes, dans l'ordre.",
            f"les lignes doivent être {names_24}, reçu {list(table_24['ligne'])}.")
    texts_24 = [fr_interval_24(*r, unit="points" if k >= 4 else "%") for k, r in enumerate(refs_24)]
    verdict("B9.24", list(table_24["texte"]) == texts_24, "la colonne texte est celle de fr_interval_24.",
            f"la colonne texte : attendu {texts_24[:2]}…, reçu {list(table_24['texte'])[:2]}…")
    same("B9.24", "estimation, basse, haute des six lignes (n_boot=200, seed=2)",
         table_24[["estimation", "basse", "haute"]].to_numpy(dtype=float), np.array(refs_24))
    REPORT_24 = results_table_24()
    print(REPORT_24[["ligne", "texte"]].to_string(index=False))'''

CARD_24 = r'''# Provided: the « Résultats » section of a model card, written from your table (Markdown, to copy into the card of
# your project: MP5, final project)
from IPython.display import Markdown, display

if REPORT_24 is None:
    print("⏳ Ex B9.24 : la section de la fiche modèle attend ta results_table_24.")
else:
    seeds_24 = [HistGradientBoostingClassifier(random_state=s, max_features=0.5).fit(X_TRAIN, Y_TRAIN)
                .score(X_TEST, Y_TEST) for s in (0, 1, 2)]
    nb_24, nc_24 = int(np.sum((PRED_A == Y_TEST) & (PRED_B != Y_TEST))), int(np.sum((PRED_A != Y_TEST) & (PRED_B == Y_TEST)))
    p_24 = stats.chi2.sf((abs(nb_24 - nc_24) - 1) ** 2 / (nb_24 + nc_24), df=1)
    text_24 = dict(zip(REPORT_24["ligne"], REPORT_24["texte"]))
    display(Markdown(
        "## Résultats\n\n"
        "| | Modèle A (HistGradientBoosting) | Modèle B (forêt aléatoire) | A − B (apparié) |\n|---|---|---|---|\n"
        f"| accuracy | {text_24['A accuracy']} | {text_24['B accuracy']} | {text_24['A − B accuracy']} |\n"
        f"| AUC | {text_24['A AUC']} | {text_24['B AUC']} | {text_24['A − B AUC']} |\n\n"
        f"**Protocole.** California, classe « prix au-dessus de la médiane » ; {len(X_TRAIN)} districts d'entraînement, "
        f"{len(Y_TEST)} de test, ouverts une fois, après le choix des modèles ; intervalles à 95 % par bootstrap "
        "percentile (1 000 rééchantillons des exemples de test, apparié pour les différences).\n\n"
        f"**Test.** McNemar (χ² corrigé) sur les {nb_24 + nc_24} désaccords : A en gagne {nb_24}, B {nc_24}, p = "
        f"{fr(p_24)}.\n\n"
        f"**Graines.** Modèle A refait avec trois graines (max_features = 0,5) : {pts(np.mean(seeds_24))} % ± "
        f"{pts(np.std(seeds_24, ddof=1), 2)} (écart-type).\n\n"
        "**Limites.** Un seul découpage ; données de 1990 ; le test ne dit rien d'un autre territoire."))'''

# --- 🛠️ B9.25 --------------------------------------------------------------------------------------------------------
GIVEN_25 = r'''# Provided: one correct bootstrap and two mutants, written without mylearn (the tests run in a separate process)
def good_bootstrap_25(metric_fn, y_true, y_pred, n_boot=1000, seed=0, alpha=0.05):
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    rng = np.random.default_rng(seed)
    values = [metric_fn(y_true[i], y_pred[i]) for i in (rng.integers(0, len(y_true), len(y_true)) for _ in range(n_boot))]
    low, high = np.percentile(values, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return float(metric_fn(y_true, y_pred)), float(low), float(high)


def mutant_alpha_25(metric_fn, y_true, y_pred, n_boot=1000, seed=0, alpha=0.05):
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    rng = np.random.default_rng(seed)
    values = [metric_fn(y_true[i], y_pred[i]) for i in (rng.integers(0, len(y_true), len(y_true)) for _ in range(n_boot))]
    low, high = np.percentile(values, [10, 90])                                   # an 80 % interval
    return float(metric_fn(y_true, y_pred)), float(low), float(high)


def mutant_without_replacement_25(metric_fn, y_true, y_pred, n_boot=1000, seed=0, alpha=0.05):
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    rng = np.random.default_rng(seed)
    values = [metric_fn(y_true[i], y_pred[i]) for i in (rng.permutation(len(y_true)) for _ in range(n_boot))]
    low, high = np.percentile(values, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return float(metric_fn(y_true, y_pred)), float(low), float(high)'''

TODO_25 = r'''def test_coverage_25():
    """The 95 % interval of bootstrap_ci contains the true accuracy in 90 to 99 % of simulated test sets."""
    rng = np.random.default_rng(...)           # 1. a fixed seed: the test gives the same verdict at every run
    p_true, n, runs = ..., ..., ...            # 2. a true accuracy, the size of a test set, the number of test sets
    hits = 0
    for _ in range(runs):
        ...                                    # 3. simulate a test set where the model is right with probability p_true,
        ...                                    #    compute bootstrap_ci(...) and count whether [low, high] holds p_true
    assert ..., ...                            # 4. the share of hits in [0.90, 0.99], with a message that gives it'''

SOLUTION_25 = r'''def test_coverage_25():
    """The 95 % interval of bootstrap_ci contains the true accuracy in 90 to 99 % of simulated test sets."""
    rng = np.random.default_rng(2025)
    p_true, n, runs = 0.8, 150, 200
    hits = 0
    for _ in range(runs):
        right = (rng.random(n) < p_true).astype(int)
        _, low, high = bootstrap_ci(lambda y, p: float(np.mean(y == p)), np.ones(n, dtype=int), right,
                                    n_boot=200, seed=int(rng.integers(1_000_000)))
        hits += low <= p_true <= high
    assert 0.90 <= hits / runs <= 0.99, f"coverage {hits / runs:.3f}, expected 0.90 to 0.99"'''

CHECK_25 = r'''with checked("B9.25"):
    if Ellipsis in test_coverage_25.__code__.co_consts:
        print("⏳ Ex B9.25 : remplace les ... de test_coverage_25 par ton test.")
        raise StopCheck
    start_25 = time.perf_counter()
    good_25 = wb.run_pytest(test_coverage_25, subject=good_bootstrap_25, name="bootstrap_ci", quiet=True)
    seconds_25 = time.perf_counter() - start_25
    verdict("B9.25", good_25.ok, f"ton test passe sur un bootstrap correct ({seconds_25:.0f} s).",
            f"ton test échoue sur un bootstrap correct ({good_25.summary}) : la plage acceptée est trop étroite, ou le "
            "test ne simule pas ce qu'il croit.")
    for mutant_25, what_25 in ((mutant_alpha_25, "un intervalle à 80 % au lieu de 95 %"),
                               (mutant_without_replacement_25, "un tirage sans remise (largeur nulle)")):
        caught_25 = wb.run_pytest(test_coverage_25, subject=mutant_25, name="bootstrap_ci", quiet=True)
        verdict("B9.25", caught_25.failed > 0, f"ton test attrape le mutant : {what_25}.",
                f"ton test laisse passer le mutant : {what_25} ({caught_25.summary}).")
    verdict("B9.25", seconds_25 < 30, f"il tourne en {seconds_25:.0f} s.",
            f"il prend {seconds_25:.0f} s : un test unitaire tient en quelques secondes (moins de runs ou de n_boot).")'''

# --- 🏆 B9.26 --------------------------------------------------------------------------------------------------------
GIVEN_26 = r'''from sklearn.linear_model import LogisticRegression

CH = eval_data.challenge()        # CH.X_train (3 000), CH.X_val (1 000); the test (2 000) is sealed: CH.open_test(model)
BASELINE_26 = LogisticRegression(max_iter=1000).fit(CH.X_train, CH.y_train)
print(f"Baseline (régression logistique) : accuracy de validation {pts(BASELINE_26.score(CH.X_val, CH.y_val))} %.")'''

TODO_26 = r'''MODEL_26 = ...         # your model, fitted on CH.X_train, chosen with CH.X_val only

# Once MODEL_26 is final, and only then (a second opening is refused and counted):
# X_TEST_26, Y_TEST_26 = CH.open_test(MODEL_26)

CONCLUSION_26 = {
    "claim": ...,      # "better", "worse" or "not_shown": what the test allows you to write about MODEL_26 − BASELINE_26
    "diff": ...,       # the accuracy of MODEL_26 minus that of BASELINE_26 on the test
    "low": ...,        # the 95 % interval of this difference
    "high": ...,
    "p_value": ...,    # the p-value of a test that compares the two models on the same examples
    "method": ...,     # one line: which interval, which test, how many resamples
}'''

SOLUTION_26 = r'''best_26 = None
for lr_26 in (0.03, 0.05, 0.1):
    for leaves_26 in (4, 7, 15):
        candidate = HistGradientBoostingClassifier(learning_rate=lr_26, max_leaf_nodes=leaves_26, max_iter=200,
                                                   random_state=0).fit(CH.X_train, CH.y_train)
        score = candidate.score(CH.X_val, CH.y_val)
        if best_26 is None or score > best_26[0]:
            best_26 = (score, lr_26, leaves_26, candidate)
MODEL_26 = best_26[3]
print(f"choisi sur la validation : learning_rate = {best_26[1]}, max_leaf_nodes = {best_26[2]} "
      f"(validation {pts(best_26[0])} % contre {pts(BASELINE_26.score(CH.X_val, CH.y_val))} % pour la baseline)")
X_TEST_26, Y_TEST_26 = CH.open_test(MODEL_26)
pa_26, pb_26 = MODEL_26.predict(X_TEST_26), BASELINE_26.predict(X_TEST_26)
diff_26, low_26, high_26 = mylearn.eval_stats.paired_bootstrap_diff(accuracy, Y_TEST_26, pa_26, pb_26, n_boot=2000)
_, _, p_26 = mylearn.eval_stats.mcnemar_test(Y_TEST_26, pa_26, pb_26)
CONCLUSION_26 = {"claim": "better" if low_26 > 0 else "worse" if high_26 < 0 else "not_shown",
                 "diff": diff_26, "low": low_26, "high": high_26, "p_value": p_26,
                 "method": "bootstrap apparié (2 000 rééchantillons, percentile 95 %), McNemar"}
print(CONCLUSION_26)'''

CHECK_26 = r'''def challenge_check_26():
    if MODEL_26 is ... or not isinstance(CONCLUSION_26, dict) or any(v is ... for v in CONCLUSION_26.values()):
        print("⏳ Ex B9.26 : choisis MODEL_26, ouvre le test une fois, puis remplis CONCLUSION_26.")
        return
    if not CH.openings:
        print("⏳ Ex B9.26 : ouvre le test (X_TEST_26, Y_TEST_26 = CH.open_test(MODEL_26)) une fois ton modèle choisi.")
        return
    faults, hints = 0, []
    if MODEL_26.score(CH.X_val, CH.y_val) <= BASELINE_26.score(CH.X_val, CH.y_val):
        faults += 1
        hints.append("ton modèle ne bat même pas la baseline sur la validation : il n'y a rien à prouver ; reprends le "
                     "choix sur CH.X_val (un gradient boosting, quelques réglages)")
    if CH.refused:
        faults += 1
        hints.append(f"le test a été ouvert {1 + CH.refused} fois : une seule ouverture, après le choix du modèle")
    if not CH.same_model(MODEL_26):
        faults += 1
        hints.append("MODEL_26 ne prédit plus sur le test ce qu'il prédisait à l'ouverture : il a été changé ou "
                     "réentraîné après avoir vu le test")
    X_t, y_t = CH.test_set()
    pa, pb = MODEL_26.predict(X_t), BASELINE_26.predict(X_t)
    right_a, right_b = pa == y_t, pb == y_t
    diff = right_a.mean() - right_b.mean()
    draws = np.random.default_rng(0).integers(0, len(y_t), size=(4000, len(y_t)))
    low_ref, high_ref = np.percentile(right_a[draws].mean(axis=1) - right_b[draws].mean(axis=1), [2.5, 97.5])
    nb, nc = int(np.sum(right_a & ~right_b)), int(np.sum(~right_a & right_b))
    p_ref = float(stats.binomtest(min(nb, nc), nb + nc, 0.5).pvalue) if nb + nc else 1.0
    c = CONCLUSION_26
    if abs(float(c["diff"]) - diff) > 1e-9:
        faults += 1
        hints.append(f"diff ne vaut pas l'accuracy de MODEL_26 moins celle de la baseline sur le test ({fr(diff, 4)})")
    if abs(float(c["low"]) - low_ref) > 0.006 or abs(float(c["high"]) - high_ref) > 0.006:
        faults += 1
        wider = (float(c["high"]) - float(c["low"])) > 1.3 * (high_ref - low_ref)
        hints.append("ton intervalle s'écarte de l'intervalle apparié à 95 % de plus de 0,6 point"
                     + (" : il est bien plus large, as-tu rééchantillonné les deux modèles séparément ?" if wider else
                        " : vérifie le niveau (2,5 et 97,5) et que c'est bien la différence qu'on rééchantillonne"))
    p = float(c["p_value"])
    if not (0.5 <= p / max(p_ref, 1e-300) <= 2 or (p < 1e-3 and p_ref < 1e-3)):
        faults += 1
        hints.append(f"ta p-valeur ({fr(p)}) n'est pas celle d'un test apparié sur ces exemples (McNemar exact : "
                     f"{fr(p_ref)}) ; un test qui ignore l'appariement se trompe ici")
    expected = "better" if low_ref > 0 else "worse" if high_ref < 0 else "not_shown"
    if c["claim"] != expected:
        faults += 1
        hints.append(f"ton affirmation « {c['claim']} » ne suit pas l'intervalle apparié : avec [{pts(low_ref)} ; "
                     f"{pts(high_ref)}] points, la conclusion honnête est « {expected} »")
    if not isinstance(c["method"], str) or len(c["method"].split()) < 3:
        faults += 1
        hints.append("method : une ligne qui dit quel intervalle, quel test, combien de rééchantillons")
    ok = challenge_report("B9.26", "fautes de protocole ou de conclusion :", faults, 0, higher_is_better=False, digits=0,
                          hints=hints, see="B9.13, B9.16, B9.23, B9.24")
    if ok:
        truth_model, truth_base = CH.truth(MODEL_26, BASELINE_26)
        print(f"Ce que le test ne faisait qu'estimer (200 000 exemples neufs) : ton modèle {pts(truth_model)} %, la "
              f"baseline {pts(truth_base)} %, soit un écart vrai de {points(truth_model - truth_base)}. Ton test de "
              f"2 000 exemples mesurait {points(diff)}, IC 95 % [{pts(low_ref)} ; {pts(high_ref)}].")


challenge_check_26()'''
