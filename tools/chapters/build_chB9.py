#!/usr/bin/env python
"""Build the two notebooks of bonus chapter B9 from a single source (used by Claude).

    python tools/chapters/build_chB9.py
    python tools/run_all_notebooks.py chapitres/b9_mesurer/05_solutions.ipynb --inplace
    python tools/build_answers.py chapitres/b9_mesurer/05_solutions.ipynb
    python tools/run_all_notebooks.py chapitres/b9_mesurer/03_notebook.ipynb

Part 0 checks the short answers of the quizzes Q1 to Q8, of the recalls R1 to R3 and of the ✏️ paper exercises
B9.1 to B9.5 (02_exercices.md). The derivation ∂ B9.6, the estimate 🧮 B9.7, the reflection (🗣️ B9.8, ⚖️ B9.9,
📄 B9.10) and the interview are corrected with 05_solutions.md. The answers are computed by hand formulas in the
context cell of the solutions notebook, then checked against the libraries: the reference library (eval_stats),
SciPy (binomtest, chi2, t, norm, ttest_1samp), NumPy (percentile), math.comb: part 0 downloads nothing.
The notebook exercises (B9.11 to B9.26) come in five parts: A, the variance of a metric; B, intervals; C, tests;
D, power and A/B tests; E, traps and reporting (chB9_parts.py, chB9_code.py).
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from chapter_kit import (Paper, badge, check_unique_keys, code, md, paper_cells, part_cells,  # noqa: E402
                         setup_cell, v5_cells, write_notebook)

CHAPTER = "B9"
FOLDER = "chapitres/b9_mesurer"

# ---------------------------------------------------------------------------
# Part 0: short answers of the quizzes, the recalls and the paper exercises (02_exercices.md)
# ---------------------------------------------------------------------------
PAPER_CONTEXT = r'''# The short answers only use the numbers of their statements (02_exercices.md)
import math

import numpy as np
from scipy import stats

Z975, Z80 = 1.959964, 0.841621          # the quantiles of the statements (z_{0,975} and z_{0,80})

# quiz Q2: standard errors of an accuracy
Q2A = 100 * math.sqrt(0.9 * 0.1 / 400)
Q2C = 100 * 1.96 * math.sqrt(0.8 * 0.2 / 10_000)
# quiz Q3: share of distinct examples in a resample, 1 - (1 - 1/n)^n -> 1 - 1/e
Q3B = 1 - math.exp(-1)
# quiz Q5: 430 both right, 40 both wrong, 20 A only, 10 B only
Q5A = 20 + 10
Q5B = (abs(20 - 10) - 1) ** 2 / (20 + 10)
# quiz Q6: two training sets of a 10-fold cross-validation share 8/10 of the data, out of 9/10 each
Q6A = 8 / 9
Q6D = 1 / 9
# quiz Q8: twenty null comparisons at 5 %
Q8B = 1 - 0.95 ** 20
Q8C = 0.05 / 20
# recall R1: 6 disagreements, B wins 5, A wins 1: P(|D| >= 4) for D = (B wins) - (A wins) under heads or tails
R1A = sum(math.comb(6, k) for k in range(7) if abs(2 * k - 6) >= 4) / 2 ** 6
R1B = (24 + 1) / (999 + 1)
# recall R2
R2A = 10 / math.sqrt(25)
R2D = math.comb(2 * 3 - 1, 3)
# recall R3: nested cross-validation 5 x 3 on a grid of 8 settings
R3B = 5 * 3 * 8

# ✏️ B9.1: A 87.0 %, B 86.5 %, on the same 2 000 test examples
SE_A_B91 = math.sqrt(0.87 * 0.13 / 2000)
SE_B_B91 = math.sqrt(0.865 * 0.135 / 2000)
HW_A_B91 = 1.96 * SE_A_B91
LOW_A_B91 = 87.0 - 100 * HW_A_B91
SE_DIFF_B91 = math.sqrt(SE_A_B91 ** 2 + SE_B_B91 ** 2)
Z_B91 = 0.005 / SE_DIFF_B91
N_B91 = math.ceil(0.87 * 0.13 / 0.0025 ** 2 - 1e-9)

# ✏️ B9.2: eight examples, four resamples given by their indices
Y_B92 = np.array([1, 0, 1, 1, 0, 1, 0, 1])
A_B92 = np.array([1, 0, 1, 0, 0, 1, 1, 1])
B_B92 = np.array([1, 1, 1, 0, 0, 0, 0, 1])
RESAMPLES_B92 = [[0, 1, 1, 3, 5, 6, 6, 7], [2, 2, 3, 4, 4, 5, 7, 7], [0, 3, 3, 5, 6, 6, 6, 1], [1, 1, 1, 2, 4, 5, 5, 0]]
RIGHT_A_B92, RIGHT_B_B92 = (A_B92 == Y_B92).astype(float), (B_B92 == Y_B92).astype(float)
ACC_A_B92 = RIGHT_A_B92.mean()
DIFF_B92 = RIGHT_A_B92.mean() - RIGHT_B_B92.mean()
ACC_A_R1_B92 = RIGHT_A_B92[RESAMPLES_B92[0]].mean()
DIFFS_B92 = [RIGHT_A_B92[r].mean() - RIGHT_B_B92[r].mean() for r in RESAMPLES_B92]
MEAN_DIFFS_B92 = float(np.mean(DIFFS_B92))
UNPAIRED_B92 = RIGHT_A_B92[RESAMPLES_B92[0]].mean() - RIGHT_B_B92[RESAMPLES_B92[1]].mean()
LOW_B92, HIGH_B92 = (float(v) for v in np.percentile(DIFFS_B92, [2.5, 97.5]))

# ✏️ B9.3: 1 200 examples: both right 1 030, both wrong 98, A only 47, B only 25
ACC_A_B93, ACC_B_B93 = (1030 + 47) / 1200, (1030 + 25) / 1200
M_B93 = 47 + 25
CHI2_B93 = (abs(47 - 25) - 1) ** 2 / M_B93
P_B93 = math.erfc(math.sqrt(CHI2_B93 / 2))
CHI2_RAW_B93 = (47 - 25) ** 2 / M_B93
P_EXACT_B93 = min(1.0, 2 * sum(math.comb(7, k) for k in range(2)) / 2 ** 7)      # b = 6, c = 1

# ✏️ B9.4: ten fold differences (points), t at 9 degrees of freedom, threshold 2.262
D_B94 = np.array([1.2, 0.4, 2.4, -0.9, 1.5, 0.8, 1.1, -0.6, 0.9, 2.2])
MEAN_B94, S_B94 = float(D_B94.mean()), float(D_B94.std(ddof=1))
T_NAIVE_B94 = MEAN_B94 / (S_B94 / math.sqrt(10))
T_CORR_B94 = MEAN_B94 / math.sqrt((1 / 10 + 1 / 9) * S_B94 ** 2)
FACTOR_B94 = (1 / 10 + 1 / 9) / (1 / 10)


# ✏️ B9.5: sizes of the two-sided z-test of two proportions (alpha 5 %, power 80 %)
def n_b95(p1, gap, z_a=Z975, z_b=Z80):
    p2 = p1 + gap
    p_bar = (p1 + p2) / 2
    return (z_a * math.sqrt(2 * p_bar * (1 - p_bar)) + z_b * math.sqrt(p1 * (1 - p1) + p2 * (1 - p2))) ** 2 / gap ** 2


N2_B95 = math.ceil(n_b95(0.85, 0.02))
N1_B95 = math.ceil(n_b95(0.85, 0.01))
N_AB_B95 = math.ceil(n_b95(0.03, 0.003))
DAYS_B95 = math.ceil(2 * N_AB_B95 / 12_000)
WEEKS_DAYS_B95 = 7 * math.ceil(DAYS_B95 / 7)
'''

LIBRARY_CHECKS = r'''
# The same answers from the libraries: the reference eval_stats, SciPy, NumPy (no download)
S = mylearn.eval_stats
# Q5 and B9.3: McNemar from labels built with the counts of the statements
def labels_b9(both_right, a_only, b_only, both_wrong):
    kinds = np.repeat([0, 1, 2, 3], [both_right, a_only, b_only, both_wrong])
    y = np.ones(len(kinds), dtype=int)
    return y, np.where((kinds == 0) | (kinds == 1), 1, 0), np.where((kinds == 0) | (kinds == 2), 1, 0)


assert math.isclose(S.mcnemar_test(*labels_b9(430, 20, 10, 40), exact=False)[2],
                    stats.chi2.sf(Q5B, df=1), rel_tol=1e-12)
b_93, c_93, p_93 = S.mcnemar_test(*labels_b9(1030, 47, 25, 98))
assert (b_93, c_93) == (47, 25) and math.isclose(p_93, P_B93, rel_tol=1e-12)
assert math.isclose(S.mcnemar_test(*labels_b9(10, 6, 1, 3))[2], P_EXACT_B93, rel_tol=1e-12)
assert math.isclose(stats.binomtest(1, 7, 0.5).pvalue, P_EXACT_B93, rel_tol=1e-12)
# R1: the exact permutation p-value of 6 disagreements, by enumeration of the 2^6 swaps
signs = np.array([[1 if (k >> j) & 1 else -1 for j in range(6)] for k in range(64)])
observed = np.array([1, 1, 1, 1, 1, -1])                      # +1: B wins, -1: A wins
assert math.isclose(np.mean(np.abs((signs * observed).sum(axis=1)) >= 4), R1A)
# B9.2: the four resamples by hand, then the percentiles of np.percentile (linear method)
assert np.allclose(DIFFS_B92, [0.125, 0.125, -0.125, 0.625])
# B9.4: the naive t of scipy
assert math.isclose(stats.ttest_1samp(D_B94, 0).statistic, T_NAIVE_B94, rel_tol=1e-12)
assert stats.t.ppf(0.975, 9) < T_NAIVE_B94 and T_CORR_B94 < stats.t.ppf(0.975, 9)
# B9.5: the reference sample_size_for_gap (exact quantiles) gives the same sizes
assert S.sample_size_for_gap(0.85, 0.02) == N2_B95 and S.sample_size_for_gap(0.85, 0.01) == N1_B95
assert S.sample_size_for_gap(0.03, 0.003) == N_AB_B95
# Q3: the share of distinct examples of a resample of 10 000, simulated
rng = np.random.default_rng(0)
assert abs(np.mean([len(np.unique(rng.integers(0, 10_000, 10_000))) / 10_000 for _ in range(20)]) - Q3B) < 0.005
print("✅ Les réponses de la partie 0 concordent avec eval_stats, SciPy et NumPy.")
'''

TF = "True or False"
LETTER = 'the letter of your choice, e.g. "E"'
WHOLE = "a whole number"
DEC1 = "a number, 1 decimal"
DEC2 = "a number, 2 decimals"
DEC3 = "a number, 3 decimals"
DEC4 = "a number, 4 decimals"
LIST4 = "a list of four numbers, 3 decimals"


def letters(answer: str, hints: dict) -> str:
    """Mistakes for a multiple-choice question: one message per group of other letters (a set when shared)."""
    grouped = {}
    for letter, message in hints.items():
        if letter != answer:
            grouped.setdefault(message, []).append(letter)
    value = lambda ls: f'"{ls[0]}"' if len(ls) == 1 else "{" + ", ".join(f'"{x}"' for x in ls) + "}"
    return "mistakes={" + ", ".join(f'"{message}": {value(ls)}' for message, ls in grouped.items()) + "}"


def flip(answer: bool, hint: str) -> str:
    return f'mistakes={{"{hint}": {not answer}}}'


PAPER = [
    Paper("B9.Q1", "Une accuracy est une variable aléatoire : graine, découpage, taille du test", [
        ("a", TF, "True", flip(True, "un modèle qui tire des features au hasard change avec sa graine : relis 209.1")),
        ("b", LETTER, '"B"', letters("B", {"A": "un autre tirage du test change la mesure", "C": "un autre découpage change "
                                                                                                "l'entraînement et le test"})),
        ("c", LETTER, '"B"', letters("B", {"A": "relis « Trois sources de variance » : laquelle pèse le plus sur 2 000 exemples ?"})),
        ("d", TF, "True", flip(True, "l'erreur standard diminue avec n : relis 209.1")),
        ("e", LETTER, '"C"', letters("C", {"A": "le premier tirage n'a rien de spécial", "B": "garder le meilleur des deux, c'est choisir sur le bruit"})),
    ]),
    Paper("B9.Q2", "L'erreur standard d'une accuracy : ce que vaut un gain de 0,5 point", [
        ("a", DEC1, "Q2A", r'''decimals=1, mistakes={"relis l'unité : en points (× 100), et prends la racine de p(1 − p)/n": Q2A / 100}'''),
        ("b", WHOLE, "4", r'''mistakes={"l'erreur standard suit 1/√n : pour la diviser par 2, combien faut-il multiplier n ?": 2}'''),
        ("c", DEC1, "Q2C", r'''decimals=1, mistakes={"la demi-largeur vaut 1,96 erreur standard, pas une": Q2C / 1.96,
          "relis l'unité : en points": Q2C / 100}'''),
        ("d", TF, "True", flip(True, "p(1 − p) est le plus grand en p = 0,5")),
        ("e", LETTER, '"B"', letters("B", {"A": "calcule l'erreur standard à 85 % sur 1 000 exemples, en points"})),
    ]),
    Paper("B9.Q3", "Le bootstrap d'une métrique : qu'est-ce qu'on rééchantillonne ?", [
        ("a", LETTER, '"A"', letters("A", {"B": "on mesure l'incertitude du test : le modèle reste fixé",
                                           "C": "on rééchantillonne des exemples, pas des colonnes"})),
        ("b", DEC2, "Q3B", r'''decimals=2, mistakes={"c'est la part des exemples absents : on demande celle des présents": 1 - Q3B,
          "tous ne sont pas présents : un tirage avec remise en répète": 1.0}'''),
        ("c", TF, "False", flip(False, "le modèle reste le même dans chaque rééchantillon : la graine ne bouge pas")),
        ("d", DEC1, "2.5", r'''decimals=1, mistakes={"on coupe α/2 de chaque côté": 5.0}'''),
        ("e", TF, "True", flip(True, "le bootstrap ne demande que de pouvoir recalculer la métrique")),
    ]),
    Paper("B9.Q4", "Deux intervalles qui se chevauchent, une différence appariée qui exclut 0 : qui croire ?", [
        ("a", TF, "True", flip(True, "c'est l'intervalle de la différence appariée qui répond : contient-il 0 ?")),
        ("b", LETTER, '"A"', letters("A", {"B": "le nombre de rééchantillons ne change pas la largeur",
                                           "C": "aucun exemple n'est écarté"})),
        ("c", LETTER, '"A"', letters("A", {"B": "deux jeux d'indices différents, ce n'est plus apparié"})),
        ("d", LETTER, '"A"', letters("A", {"B": "un modèle comparé à lui-même : la différence de chaque rééchantillon vaut 0"})),
        ("e", TF, "True", flip(True, "pour une RMSE, plus petit est meilleur")),
    ]),
    Paper("B9.Q5", "McNemar et permutation : seuls les désaccords comptent ; bien lire une p-valeur", [
        ("a", WHOLE, "Q5A", r'''mistakes={"les exemples réussis ou ratés par les deux ne comptent pas": 500,
          "ne compte que les désaccords : A seul plus B seul": 470}'''),
        ("b", DEC2, "Q5B", r'''decimals=2, mistakes={"tu as oublié la correction de continuité (− 1)": (20 - 10) ** 2 / 30,
          "divise par le nombre de désaccords, pas par n": (abs(20 - 10) - 1) ** 2 / 500}'''),
        ("c", LETTER, '"B"', letters("B", {"A": "une p-valeur se calcule en supposant H0 vraie : elle ne dit pas sa probabilité",
                                           "C": "une p-valeur n'est pas une probabilité que A soit meilleur"})),
        ("d", TF, "False", flip(False, "ne pas voir d'écart ne prouve pas qu'il n'y en a pas")),
        ("e", TF, "True", flip(True, "sous H0, les deux prédictions d'un exemple sont interchangeables")),
    ]),
    Paper("B9.Q6", "Le t apparié sur des folds : pourquoi les folds ne sont pas indépendants", [
        ("a", DEC2, "Q6A", r'''decimals=2, mistakes={"relis : la part d'un jeu d'entraînement (9/10 des données) que l'autre contient aussi": 0.8}'''),
        ("b", TF, "False", flip(False, "les jeux d'entraînement se recouvrent : relis la figure des folds")),
        ("c", LETTER, '"B"', letters("B", {"A": "répéter réutilise les mêmes exemples : aucune information nouvelle"})),
        ("d", DEC2, "Q6D", r'''decimals=2, mistakes={"c'est n_test / n_train = 1/9, pas n_test / n = 1/10": 0.1}'''),
        ("e", TF, "True", flip(True, "calcule (1/10 + 1/9) / (1/10)")),
    ]),
    Paper("B9.Q7", "A/B test : hypothèse, taille, durée, arrêt prématuré et métrique de garde", [
        ("a", LETTER, '"B"', letters("B", {"A": "s'arrêter dès que c'est significatif fausse le niveau du test"})),
        ("b", LETTER, '"A"', letters("A", {"B": "aucune loi statistique ne l'exige : c'est le comportement des utilisateurs"})),
        ("c", LETTER, '"B"', letters("B", {"A": "celle qu'on cherche à améliorer est la métrique principale"})),
        ("d", TF, "False", flip(False, "chaque coup d'œil est une nouvelle chance de franchir le seuil")),
        ("e", LETTER, '"C"', letters("C", {"A": "applique n ≈ 2 (z_a + z_b)² p(1 − p) / écart², avec p = 0,5 et un écart de 0,01",
                                           "B": "applique n ≈ 2 (z_a + z_b)² p(1 − p) / écart², avec p = 0,5 et un écart de 0,01"})),
    ]),
    Paper("B9.Q8", "Le jeu qui a servi à choisir, le meilleur de vingt, la fuite, le benchmark", [
        ("a", LETTER, '"B"', letters("B", {"A": "le test a servi à choisir : son score est celui du gagnant, donc optimiste"})),
        ("b", DEC2, "Q8B", r'''decimals=2, mistakes={"c'est la borne mα, pas la probabilité exacte 1 − (1 − α)^m": 1.0,
          "c'est la probabilité qu'aucun ne soit un faux positif": 0.95 ** 20}'''),
        ("c", DEC4, "Q8C", r'''decimals=4, mistakes={"Bonferroni divise le niveau par le nombre de tests": 0.05 * 20}'''),
        ("d", LETTER, '"A"', letters("A", {"B": "un intervalle mesure le hasard du tirage, pas une erreur de protocole"})),
        ("e", TF, "True", flip(True, "garder l'analyse qui donne p < 0,05, c'est choisir sur le bruit")),
    ]),
    Paper("B9.R1", "test par permutation sur les désaccords et p-valeur", [
        ("a", DEC2, "R1A", r'''decimals=2, mistakes={"tu n'as compté qu'un côté : |D| ≥ 4 arrive aussi quand A gagne": R1A / 2,
          "compte les cas où |D| ≥ 4, pas seulement D = 4": 2 * 6 / 64}'''),
        ("b", DEC3, "R1B", r'''decimals=3, mistakes={"n'oublie pas le + 1 au numérateur et au dénominateur": 24 / 999}'''),
        ("c", LETTER, '"A"', letters("A", {"B": "le + 1 compte les données observées parmi les permutations"})),
        ("d", TF, "True", flip(True, "un exemple réussi par les deux donne d = 0, échangé ou non")),
    ]),
    Paper("B9.R2", "erreur type, bootstrap et couverture d'un intervalle", [
        ("a", DEC1, "R2A", r'''decimals=1, mistakes={"l'erreur type divise l'écart-type par √n, pas par n": 10 / 25}'''),
        ("b", WHOLE, "190", r'''mistakes={"95 % de 200": 195}'''),
        ("c", TF, "False", flip(False, "une fois les données tirées, l'intervalle contient la valeur ou non : 95 % décrit la méthode")),
        ("d", WHOLE, "R2D", r'''mistakes={"à l'ordre près : ce ne sont pas les 3³ suites": 27}'''),
    ]),
    Paper("B9.R3", "validation croisée imbriquée : pourquoi le score du gagnant est optimiste", [
        ("a", LETTER, '"B"', letters("B", {"A": "best_score_ est le meilleur parmi les réglages essayés"})),
        ("b", WHOLE, "R3B", r'''mistakes={"chaque tour externe refait toute la recherche interne": 3 * 8,
          "n'oublie pas les 3 folds internes de chaque réglage": 5 * 8}'''),
        ("c", TF, "True", flip(True, "la boucle externe note la procédure entière, choix compris")),
        ("d", LETTER, '"A"', letters("A", {"B": "le maximum de plus de scores bruités monte", "C": "le maximum de plus de scores bruités monte"})),
    ]),
    Paper("B9.1", "Erreur standard d'une accuracy : un gain de 0,5 point sur 2 000 exemples", [
        ("a", DEC2, "100 * SE_A_B91", r'''decimals=2, mistakes={"relis l'unité : en points (× 100), la racine de p(1 − p)/n": SE_A_B91}'''),
        ("b", DEC2, "100 * HW_A_B91", r'''decimals=2, mistakes={"la demi-largeur vaut 1,96 erreur standard": 100 * SE_A_B91,
          "la demi-largeur, pas la largeur": 200 * HW_A_B91}'''),
        ("c", DEC2, "LOW_A_B91", r'''decimals=2, mistakes={"la borne basse : 87,0 moins la demi-largeur": 87.0 + 100 * HW_A_B91}'''),
        ("d", TF, "False", flip(False, "compare 0,5 point à l'erreur standard de a)")),
        ("e", DEC2, "100 * SE_DIFF_B91", r'''decimals=2, mistakes={"les variances s'ajoutent, pas les erreurs standard": 100 * (SE_A_B91 + SE_B_B91),
          "les variances s'additionnent : la racine de la somme des carrés": 100 * (SE_A_B91 ** 2 + SE_B_B91 ** 2)}'''),
        ("f", DEC2, "Z_B91", r'''decimals=2, mistakes={"divise par l'erreur standard de la différence e), pas par celle d'un modèle": 0.005 / SE_A_B91}'''),
        ("g", WHOLE, "N_B91", r'''mistakes={"0,25 point vaut 0,0025 : n = p(1 − p) / 0,0025²": math.ceil(0.87 * 0.13 / 0.25 ** 2)}''', ),
    ]),
    Paper("B9.2", "Bootstrap apparié à la main : huit exemples, quatre rééchantillons", [
        ("a", DEC3, "ACC_A_B92", r'''decimals=3'''),
        ("b", DEC3, "DIFF_B92", r'''decimals=3, mistakes={"A − B, dans cet ordre": -DIFF_B92}'''),
        ("c", DEC3, "ACC_A_R1_B92", r'''decimals=3, mistakes={"l'exemple 1 et l'exemple 6 comptent deux fois chacun dans r1": RIGHT_A_B92[[0, 1, 3, 5, 6, 7]].mean()}'''),
        ("d", LIST4, "DIFFS_B92", r'''decimals=3'''),
        ("e", DEC4, "MEAN_DIFFS_B92", r'''decimals=4'''),
        ("f", DEC3, "UNPAIRED_B92", r'''decimals=3, mistakes={"A sur r1 moins B sur r2 : deux rééchantillons différents": DIFFS_B92[0]}'''),
        ("g", DEC2, "LOW_B92", r'''decimals=2, mistakes={"np.percentile interpole : ce n'est pas la plus petite valeur": min(DIFFS_B92)}'''),
        ("h", DEC2, "HIGH_B92", r'''decimals=2, mistakes={"np.percentile interpole : ce n'est pas la plus grande valeur": max(DIFFS_B92)}'''),
    ]),
    Paper("B9.3", "McNemar à la main : la table des désaccords, la statistique corrigée et le test exact", [
        ("a", DEC4, "ACC_A_B93", r'''decimals=4'''),
        ("b", DEC4, "ACC_B_B93", r'''decimals=4'''),
        ("c", WHOLE, "M_B93", r'''mistakes={"ne compte que les désaccords": 1200, "les désaccords : A seul plus B seul": 47 - 25}'''),
        ("d", DEC3, "CHI2_B93", r'''decimals=3, mistakes={"tu as oublié la correction de continuité": CHI2_RAW_B93,
          "divise par b + c, pas par n": (abs(47 - 25) - 1) ** 2 / 1200}'''),
        ("e", DEC4, "P_B93", r'''decimals=4, mistakes={"le χ² est déjà bilatéral : ne divise pas par 2": P_B93 / 2}'''),
        ("f", TF, "True", flip(True, "compare la p-valeur e) à 0,05")),
        ("g", DEC3, "CHI2_RAW_B93", r'''decimals=3'''),
        ("h", DEC3, "P_EXACT_B93", r'''decimals=3, mistakes={"le test est bilatéral : multiplie par 2": P_EXACT_B93 / 2,
          "P(Bin(7, 1/2) ≤ 1) compte 0 et 1 succès": 2 * 7 / 128}'''),
        ("i", TF, "False", flip(False, "b + c = 7 < 25 : le χ² est trop approximatif")),
    ]),
    Paper("B9.4", "t apparié sur dix folds, puis corrigé à la manière de Nadeau et Bengio", [
        ("a", DEC1, "MEAN_B94", r'''decimals=1'''),
        ("b", DEC3, "S_B94", r'''decimals=3, mistakes={"l'écart-type corrigé divise par k − 1 = 9": float(D_B94.std(ddof=0))}'''),
        ("c", DEC2, "T_NAIVE_B94", r'''decimals=2, mistakes={"divise l'écart-type par √k avant de diviser la moyenne": MEAN_B94 / S_B94}'''),
        ("d", TF, "True", flip(True, "compare |t| à 2,262")),
        ("e", DEC2, "T_CORR_B94", r'''decimals=2, mistakes={"le facteur est 1/k + n_test/n_train = 1/10 + 1/9": MEAN_B94 / math.sqrt((1 / 10 + 1 / 10) * S_B94 ** 2)}'''),
        ("f", TF, "False", flip(False, "compare |t| corrigé à 2,262")),
        ("g", DEC2, "FACTOR_B94", r'''decimals=2'''),
    ]),
    Paper("B9.5", "Puissance et taille : combien d'exemples pour voir 2 points, et combien de jours d'A/B test", [
        ("a", WHOLE, "N2_B95", r'''mistakes={"arrondis à l'entier supérieur": math.floor(n_b95(0.85, 0.02)),
          "c'est le total des deux groupes : on demande par groupe": 2 * N2_B95}'''),
        ("b", WHOLE, "2 * N2_B95", r'''mistakes={"le total compte les deux groupes": N2_B95}'''),
        ("c", WHOLE, "N1_B95", r'''mistakes={"arrondis à l'entier supérieur": math.floor(n_b95(0.85, 0.01))}'''),
        ("d", WHOLE, "N_AB_B95", r'''mistakes={"arrondis à l'entier supérieur": math.floor(n_b95(0.03, 0.003))}'''),
        ("e", WHOLE, "DAYS_B95", r'''mistakes={"les deux groupes se partagent les 12 000 visiteurs du jour": math.ceil(N_AB_B95 / 12_000),
          "arrondis à l'entier supérieur : un jour entamé compte": math.floor(2 * N_AB_B95 / 12_000)}'''),
        ("f", WHOLE, "WEEKS_DAYS_B95", r'''mistakes={"des semaines entières : arrondis le nombre de jours au multiple de 7 supérieur": DAYS_B95}'''),
    ]),
]
for _p in PAPER:
    for _sub in _p.subs:
        check_unique_keys(f"f({_sub[3]})", f"{_p.id}{_sub[0]}")

PAPER_INTRO = ("## Partie 0 · Vérifier tes réponses courtes (quiz, rappels, ✏️ B9.1 à B9.5)\n\n"
               "**{N_SUBS} réponses courtes à reporter**, une cellule par question. Fais d'abord les quiz, les rappels "
               "et les exercices de `02_exercices.md` **sur papier**, dans ta copie de `06_mes_reponses.md`. Reporte "
               "ensuite chaque réponse courte ici : **la valeur** que tu as trouvée, pas l'expression Python, sinon tu "
               "ne vérifies rien. Un nombre : `42` ou `0.3` (en Python, le séparateur décimal est un **point** ; `0,3` "
               "sans guillemets serait un couple de deux nombres) ; un vrai ou faux : `True` ou `False` ; un choix : la "
               "lettre seule, entre guillemets (`\"E\"`) ; une liste : `[0.1, -0.2]`. Arrondis comme l'énoncé le "
               "demande, et seulement à la fin du calcul. Les réponses pas encore remplies affichent ⏳. Les questions "
               "« dans ta copie », la démonstration ∂ B9.6, l'estimation 🧮 B9.7, la réflexion (🗣️ B9.8, ⚖️ B9.9, "
               "📄 B9.10) et l'entretien se corrigent avec `05_solutions.md`.")

# ---------------------------------------------------------------------------
# Parts A to E (exercises B9.11 to B9.26)
# ---------------------------------------------------------------------------
import chB9_code as C  # noqa: E402
from chB9_parts import PARTS  # noqa: E402

for _part in PARTS:
    for _ex in _part.exercises:
        check_unique_keys(_ex.record or "x = 1", _ex.id)


def header_cells(kind: str) -> list:
    rel = f"{FOLDER}/{'03_notebook' if kind == 'exercise' else '05_solutions'}.ipynb"
    rows = ["| Partie | ID | Titre | Type | ★ | ⏱️ |", "|---|---|---|---|---|---|"]
    for part in PARTS:
        for i, ex in enumerate(part.exercises):
            rows.append(ex.table_row(part.key if i == 0 else ""))
    rows.append("| 0 (en fin de notebook) | B9.Q1 à B9.Q8, B9.R1 à B9.R3, B9.1 à B9.5 | vérifier tes réponses courtes "
                "| 🧠 🔁 ✏️ | ★ à ★★ | |")
    if kind == "exercise":
        title = "# B9 · Mesurer sans se mentir : statistiques de l'évaluation — notebook d'exercices"
        how = ("Les parties A à E sont les exercices de code ; la partie 0, en fin de notebook, vérifie tes réponses "
               "courtes aux quiz, aux rappels et aux exercices papier. Chaque exercice de code : un énoncé, une "
               "cellule à compléter (les `...` et les `raise NotImplementedError`), puis une cellule de vérification "
               "(`wb.check`, ou des tests). « Tout exécuter » (*Run all*) va jusqu'au bout même si rien n'est rempli : "
               "ce qui n'est pas fait affiche ⏳. Les questions « dans tes notes » qui n'ont pas de cellule 📝 se "
               "notent dans la section « Notes sur le notebook » de ta copie de `06_mes_reponses.md`. Bloqué 15 "
               "minutes ? `04_indices.md`.\n\n"
               "> Travaille dans **ta copie** (`mon_travail/b9_mesurer/03_notebook.ipynb`, créée par "
               "`python tools/start_chapter.py B9`) : ce fichier-ci est mis à jour par Claude. Sur Colab, le badge "
               "ouvre cette version du dépôt, qui n'est pas enregistrée : crée puis ouvre ta copie comme l'explique "
               "`00_setup/COLAB.md` §2.")
    else:
        title = "# B9 · Mesurer sans se mentir : statistiques de l'évaluation — solutions (notebook exécuté)"
        how = ("Les réponses des exercices, exécutées. Les démarches détaillées (le *pourquoi*, les erreurs "
               "fréquentes, les variantes) sont dans `05_solutions.md`. Les cellules marquées `answer` "
               "enregistrent les réponses vérifiées par `wb.check` (`tools/build_answers.py`).")
    return [md(f"{title}\n\n{badge(rel)}\n\n{how}\n\n" + "\n".join(rows))]


def objectives_cell() -> list:
    return [md("## Objectifs et rappel express\n\n"
               "- Mesurer la variance d'une accuracy et ses sources (graine, découpage, taille du test).\n"
               "- Écrire et utiliser un intervalle bootstrap pour n'importe quelle métrique, et le bootstrap apparié "
               "de la différence entre deux modèles.\n"
               "- Écrire et choisir un test : McNemar, permutation appariée, t apparié corrigé sur des folds.\n"
               "- Calculer la taille d'un test ou d'un A/B test pour voir un écart donné, et ne pas l'arrêter trop tôt.\n"
               "- Reconnaître le biais du meilleur de vingt, corriger une famille de tests, et écrire un résultat "
               "honnête.\n\n"
               "**Rappel express.** $\\operatorname{SE}(\\hat p) = \\sqrt{\\hat p(1 - \\hat p)/n}$ ; bootstrap "
               "percentile : les percentiles $100 \\cdot \\alpha/2$ et $100(1 - \\alpha/2)$ des métriques de $B$ "
               "rééchantillons des exemples du test (le **même** rééchantillon pour deux modèles comparés). McNemar : "
               "$\\chi^2 = (|b - c| - 1)^2/(b + c)$, ou le test binomial exact sur les $b + c$ désaccords. Permutation : "
               "$p = (C + 1)/(n_{\\text{perm}} + 1)$. t corrigé : $\\bar d / \\sqrt{(1/k + n_{\\text{test}}/"
               "n_{\\text{train}}) \\cdot s^2}$. Taille par groupe : $n = (z_{1-\\alpha/2}\\sqrt{2\\bar p\\bar q} + "
               "z_{1-\\beta}\\sqrt{p_1q_1 + p_2q_2})^2/(p_2 - p_1)^2$. Bonferroni : seuil $\\alpha/m$.")]


def teaser_cells() -> list:
    return [md("### Mise en bouche (2 minutes, fournie)\n\nLa destination du chapitre : la différence de deux modèles, "
               "son intervalle et son test, puis la phrase qu'on écrit dans un rapport. À la fin du chapitre, tu auras "
               "écrit ceci toi-même, avec ta librairie."),
            code(C.TEASER)]


def widget_cells() -> list:
    return [md("### Manipulation (fournie) : la puissance selon `n` et l'écart vrai\n\nTourne le curseur `n` : le point "
               "orange glisse sur la courbe de puissance ; tourne `gap` : toute la courbe se déplace. Regarde où la "
               "courbe passe 80 % pour un écart de 1, 2 puis 4 points."),
            code(C.WIDGET_21)]


def footer_cells(kind: str) -> list:
    return [md("## ✅ Bilan\n\n"
               "**Auto-évaluation** (note-toi de 0 à 3 dans `mon_travail/suivi/auto_evaluation.md`) :\n"
               "1. Sais-tu dire de combien une accuracy bouge d'un test à l'autre, et ce que vaut un gain de 0,5 point "
               "sur ton test ?\n"
               "2. Sais-tu construire un intervalle bootstrap pour n'importe quelle métrique, et apparier la "
               "comparaison de deux modèles ?\n"
               "3. Sais-tu choisir entre McNemar, la permutation et un t corrigé, et dire pourquoi un t naïf sur des "
               "folds répétés se trompe ?\n"
               "4. Sais-tu dimensionner un A/B test, et dire pourquoi on ne l'arrête pas au premier p < 0,05 ?\n"
               "5. Sais-tu écrire un résultat honnête : estimation, intervalle, test, graines, protocole ?\n\n"
               "**Pour aller plus loin** : l'article de Dietterich (📄 B9.10) et le livre de Kohavi, Tang et Xu sur les "
               "expériences en ligne, cités dans la fiche. La suite, dans l'ordre conseillé : le bonus B1 (transfer "
               "learning), puis le projet final, dont l'évaluation (PF.8) reprend ce chapitre.")]


def part0_cells(kind: str) -> list:
    """Part 0, at the end of the notebook: the short answers, with level-4 titles (the table of contents of Colab)."""
    intro = PAPER_INTRO.replace("{N_SUBS}", str(sum(len(p.subs) for p in PAPER)))
    cells = paper_cells(kind, PAPER, PAPER_CONTEXT + LIBRARY_CHECKS, intro)
    for cell in cells:
        source = "".join(cell["source"])
        if cell["cell_type"] == "markdown" and source.startswith(("**Ex B9.", "**B9.")) and source.endswith("**"):
            cell["source"] = "#### " + source[2:-2]
    return cells


def build(kind: str) -> list:
    cells = header_cells(kind)
    cells.append(setup_cell(kind, chapter=CHAPTER) if kind == "exercise" else setup_cell(kind))
    cells += objectives_cell()
    for part in PARTS:
        part_block = part_cells(part, kind)
        if part.key == "A":                       # the teaser, right after the tools of part A
            part_block = part_block[:2] + teaser_cells() + part_block[2:]
        if part.key == "D":                       # the manipulation, right before the statement of B9.21
            at = next(k for k, c in enumerate(part_block)
                      if c["cell_type"] == "markdown" and "".join(c["source"]).startswith("### Ex B9.21 "))
            part_block = part_block[:at] + widget_cells() + part_block[at:]
        cells += part_block
    cells += part0_cells(kind)
    cells += footer_cells(kind)
    return cells


def main() -> int:
    write_notebook(f"{FOLDER}/03_notebook.ipynb", v5_cells(build("exercise"), "exercise"))   # long checks folded
    write_notebook(f"{FOLDER}/05_solutions.ipynb", v5_cells(build("solution"), "solution"))
    n_checks = sum(len(p.subs) for p in PAPER)
    n_ex = sum(len(part.exercises) for part in PARTS)
    print(f"✅ {FOLDER}/03_notebook.ipynb and 05_solutions.ipynb written ({len(PAPER)} paper exercises, "
          f"{n_checks} paper checks, {n_ex} notebook exercises)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
