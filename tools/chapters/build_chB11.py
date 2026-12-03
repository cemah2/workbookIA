#!/usr/bin/env python
"""Build the two notebooks of bonus chapter B11 from a single source (used by Claude).

    python tools/chapters/build_chB11.py
    python tools/run_all_notebooks.py chapitres/b11_llm_eval/05_solutions.ipynb --inplace
    python tools/build_answers.py chapitres/b11_llm_eval/05_solutions.ipynb
    python tools/run_all_notebooks.py chapitres/b11_llm_eval/03_notebook.ipynb

Part 0 checks the short answers of the quizzes Q1 to Q4, of the recalls R1 to R3, of the ✏️ paper exercises B11.1 to
B11.4 and of the estimate 🧮 B11.5 (02_exercices.md). The answers are written by hand in the context cell of the
solutions notebook, then checked against the reference llm_eval.py, scikit-learn and NumPy in the next cell. The
reflection (🗣️ B11.6, ⚖️ B11.7) and the interview are corrected with 05_solutions.md. The notebook itself (B11.8 to
B11.22) has six parts: scoring an answer (A), the judge (B), benchmarks (C), the RAG and its safety (D), serving (E),
monitoring and the challenge (F); chB11_parts.py and chB11_code.py hold the cells. The slow data are precomputed by
tools/chapters/precompute_chB11.py (data/precomputed/chB11/).
"""

from __future__ import annotations

import dataclasses
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from chapter_kit import (Paper, badge, check_unique_keys, code, fold_checks, md, paper_cells, part_cells,  # noqa: E402
                         setup_cell, write_notebook)

CHAPTER = "B11"
FOLDER = "chapitres/b11_llm_eval"

# ---------------------------------------------------------------------------
# Part 0: short answers of the quizzes, the recalls and the paper exercises (02_exercices.md)
# ---------------------------------------------------------------------------
PAPER_CONTEXT = r'''# The short answers, written from the statements of 02_exercices.md (checked in the next cell)
import math

# recall R1: first relevant passage at ranks 1, 3, absent, 2, 6
R1_RANKS = [1, 3, None, 2, 6]
R1A = sum(r is not None and r <= 3 for r in R1_RANKS) / len(R1_RANKS)
R1B = sum(1 / r for r in R1_RANKS if r is not None) / len(R1_RANKS)
# recall R2: A right / B wrong on 14 questions, A wrong / B right on 6
R2B = (abs(14 - 6) - 1) ** 2 / (14 + 6)
# recall R3: 12 layers, 12 heads of 64, keys and values, float16, in KiB per token
R3B = 2 * 12 * 12 * 64 * 2 / 1024

# ✏️ B11.1: two references, six replies
REFS_1 = ["the Red Lion inn", "Red Lion"]
REPLIES_1 = ["The Red Lion Inn.", "red lion", "at the Red Lion, an inn", "the Black Lion inn", "Lion", "I don't know"]
B111C = 6 / 7                                  # "at red lion inn" against "red lion inn": P = 3/4, R = 1
B111D = 2 / 3                                  # "black lion inn" against "red lion inn": 2 of 3 words
B111E = 2 / 3                                  # "lion" against "red lion": P = 1, R = 1/2
EM_1 = [1, 1, 0, 0, 0, 0]
F1_1 = [1, 1, B111C, B111D, B111E, 0]
B111F, B111G = sum(EM_1) / 6, sum(F1_1) / 6

# ✏️ B11.2: ten answers graded by a human and by a judge
HUMAN_2 = [2, 2, 1, 0, 2, 0, 1, 2, 0, 2]
JUDGE_2 = [2, 2, 2, 0, 2, 1, 1, 2, 2, 2]
B112A = sum(h == j for h, j in zip(HUMAN_2, JUDGE_2)) / 10
share_h = [HUMAN_2.count(k) / 10 for k in range(3)]
share_j = [JUDGE_2.count(k) / 10 for k in range(3)]
B112B = sum(a * b for a, b in zip(share_h, share_j))
B112C = (B112A - B112B) / (1 - B112B)
observed_w = sum((h - j) ** 2 for h, j in zip(HUMAN_2, JUDGE_2)) / 10
expected_w = sum(share_h[i] * share_j[j] * (i - j) ** 2 for i in range(3) for j in range(3))
B112D = 1 - observed_w / expected_w

# ✏️ B11.3: one sentence of the corpus, one question of a benchmark
B113A, B113B = 11, 8 / 11                      # 13 words -> 11 trigrams, 8 of them (from "it is a") in the corpus
B113C, B113D = 6, 3 / 6                        # 6 eight-grams, the 3 that start at "it", "is" and "a"
B113E = 5 / 11                                 # "theorise": the 3 trigrams that contain it are lost

# ✏️ B11.4: ten latencies, tokens, KV cache
TIMES_4 = [0.8, 0.9, 0.9, 1.0, 1.0, 1.1, 1.2, 1.3, 2.5, 4.0]
B114A = (1.0 + 1.1) / 2
B114B = 2.5 + 0.55 * (4.0 - 2.5)               # position 0.95 x 9 = 8.55
B114C = 10 / sum(TIMES_4)
B114D = 10_000 * (900 * 0.15 + 60 * 0.60) / 1e6
B114E = 2 * 16 * 8 * 64 * 4096 * 2 / 2**20
B114F = 8 * B114E / 1024

# 🧮 B11.5: 2 000 employees
B115A = 2000 * 5 * 20
B115B = B115A * (2000 * 0.15 + 200 * 0.60) / 1e6
B115C = 1.50 * 730
B115D = B115A / (20 * 8 * 3600)
'''

LIBRARY_CHECKS = r'''
# The same answers from the reference llm_eval.py, scikit-learn and NumPy
import numpy as np
from sklearn.metrics import cohen_kappa_score

L = mylearn.llm_eval
assert [L.exact_match(r, REFS_1) for r in REPLIES_1] == EM_1
assert np.allclose([L.token_f1(r, REFS_1) for r in REPLIES_1], F1_1)
agree = L.judge_agreement(HUMAN_2, JUDGE_2)
assert math.isclose(agree["agreement"], B112A) and math.isclose(agree["kappa"], B112C)
assert math.isclose(cohen_kappa_score(HUMAN_2, JUDGE_2), B112C)
assert math.isclose(cohen_kappa_score(HUMAN_2, JUDGE_2, weights="quadratic"), B112D)
weights = [(h - j) ** 2 for h, j in zip(HUMAN_2, JUDGE_2)]
assert weights.index(max(weights)) + 1 == 9
corpus = "It is a capital mistake to theorize before one has data."
question = "Complete the sentence: it is a capital mistake to theorize before one has"
assert np.isclose(L.ngram_overlap(corpus, [question], n=3)[0], B113B)
assert np.isclose(L.ngram_overlap(corpus, [question], n=8)[0], B113D)
assert np.isclose(L.ngram_overlap(corpus, [question.replace("theorize", "theorise")], n=3)[0], B113E)
summary = L.latency_summary(TIMES_4)
assert np.isclose(summary["p50"], B114A) and np.isclose(summary["p95"], B114B) and np.isclose(summary["throughput"], B114C)
assert np.isclose(np.percentile(TIMES_4, 95), B114B)
print("✅ the paper answers agree with the reference llm_eval.py, scikit-learn and NumPy")
'''

exec(PAPER_CONTEXT)  # the builder computes a few mistakes with the same constants

TF = "True or False"
LETTER = 'the letter of your choice, e.g. "B"'
WHOLE = "a whole number"
DEC1 = "a number, 1 decimal"
DEC2 = "a number, 2 decimals"
DEC3 = "a number, 3 decimals"


def letters(answer: str, hints: dict) -> str:
    """Mistakes for a multiple-choice question: one message for each other letter (shared messages grouped)."""
    grouped: dict[str, list] = {}
    for letter, message in hints.items():
        if letter != answer:
            grouped.setdefault(message, []).append(letter)
    value = lambda ls: f'"{ls[0]}"' if len(ls) == 1 else "{" + ", ".join(f'"{x}"' for x in ls) + "}"  # noqa: E731
    return "mistakes={" + ", ".join(f'"{message}": {value(ls)}' for message, ls in grouped.items()) + "}"


def tf(answer: bool, message: str) -> str:
    return f'mistakes={{"{message}": {not answer}}}'


PAPER = [
    Paper("B11.Q1", "Exact match, F1 de tokens, ROUGE, embeddings : ce que chaque métrique voit", [
        ("a", TF, "True", tf(True, "relis « Exact match et F1 de tokens » (§211.1) : que fait la normalisation du point final ?")),
        ("b", LETTER, '"D"', letters("D", {"A": "une paraphrase n'a aucun mot en commun : relis « ROUGE et similarité d'embeddings » (§211.1)",
                                           "B": "une paraphrase n'a aucun mot en commun : relis « ROUGE et similarité d'embeddings » (§211.1)",
                                           "C": "une paraphrase n'a aucun mot en commun : relis « ROUGE et similarité d'embeddings » (§211.1)"})),
        ("c", TF, "True", tf(True, "relis « Ce que ces métriques ne voient pas » (§211.1) : le F1 compte-t-il des mots ou du sens ?")),
        ("d", LETTER, '"A"', letters("A", {"B": "une lettre se compare à une lettre : relis « Questions fermées d'abord » (§211.1)",
                                           "C": "une lettre se compare à une lettre : relis « Questions fermées d'abord » (§211.1)"})),
        ("e", TF, "False", tf(False, "relis la définition (§211.1) : un sac de mots a-t-il un ordre ? C'est ROUGE-L qui le regarde")),
    ]),
    Paper("B11.Q2", "Le juge automatique : protocole, biais de position, de longueur et de verbosité", [
        ("a", LETTER, '"A"', letters("A", {"B": "un juge ne sait pas décrire ses biais : on les mesure. Relis « Ses biais » (§211.2)",
                                           "C": "des paires différentes mélangent la position et les réponses : relis « Ses biais » (§211.2)"})),
        ("b", TF, "True", tf(True, "relis « Ses biais » (§211.2) : que gagne un juge qui voit la référence ?")),
        ("c", TF, "False", tf(False, "relis « L'accord avec des humains » (§211.2) : quel accord donne le hasard quand 90 % des réponses sont justes ?")),
        ("d", LETTER, '"B"', letters("B", {"A": "des réponses plus longues nourrissent le biais : relis « Ses biais » (§211.2)",
                                           "C": "la température ne touche pas à la préférence pour la longueur : relis « Ses biais » (§211.2)"})),
        ("e", TF, "True", tf(True, "relis « Ses biais » (§211.2) : l'auto-préférence")),
    ]),
    Paper("B11.Q3", "Benchmarks : ce qu'ils mesurent, contamination, formulations du prompt, intervalles", [
        ("a", TF, "True", tf(True, "relis « La contamination » (§211.3) : un score sur des questions déjà lues mesure quoi ?")),
        ("b", LETTER, '"A"', letters("A", {"B": "relis « La contamination » (§211.3) : avec les données d'entraînement en main, on cherche des n-grammes",
                                           "C": "un modèle ne sait pas dire ce qu'il a lu : relis « La contamination » (§211.3)"})),
        ("c", TF, "True", tf(True, "relis « La formulation du prompt » (§211.3)")),
        ("d", LETTER, '"B"', letters("B", {"A": "un écart positif peut venir du hasard des 200 questions : relis « +2 points et les intervalles » (§211.3)",
                                           "C": "avec des mesures appariées, 200 questions disent déjà quelque chose : relis le bootstrap apparié de B9"})),
        ("e", TF, "True", tf(True, "relis « Un modèle qui en note un autre » (§211.2) : d'où viennent les questions d'une arène ?")),
    ]),
    Paper("B11.Q4", "RAG, sécurité, service et surveillance : vrai ou faux", [
        ("a", TF, "True", tf(True, "relis « Évaluer par pièces » (§211.4) : que mesure le recall@k ?")),
        ("b", TF, "False", tf(False, "relis « Fidélité au contexte » (§211.4) : juste et justifiée, est-ce pareil ?")),
        ("c", LETTER, '"A"', letters("A", {"B": "citer un passage ne dit pas si la réponse existe : relis « Hallucinations » (§211.4)",
                                           "C": "la perplexité ne dit pas si un fait est inventé : relis « Hallucinations » (§211.4)"})),
        ("d", TF, "True", tf(True, "relis « Latence, débit, coût » (§211.6) : la définition du p95")),
        ("e", TF, "False", tf(False, "relis « Le batch » (§211.6) et regarde l'animation : que se passe-t-il sur un CPU déjà occupé ?")),
        ("f", LETTER, '"B"', letters("B", {"A": "float32 tient sur 4 octets, int8 sur 1 : relis « Quantification » (§211.6)",
                                           "C": "float32 tient sur 4 octets, int8 sur 1 : relis « Quantification » (§211.6)"})),
        ("g", TF, "False", tf(False, "relis « La dérive des questions » (§211.7) : le modèle a-t-il changé ?")),
    ]),
    Paper("B11.R1", "Recall@k, MRR et la réponse citée d'un RAG", [
        ("a", DEC2, "R1A", r'''decimals=2, mistakes={"le passage au rang 3 compte : rang ≤ 3": 0.4, "le passage absent ne compte pas": 0.8}'''),
        ("b", DEC2, "R1B", r'''decimals=2, mistakes={"un passage absent compte 0 et reste dans la moyenne : divise par 5": round(R1B * 5 / 4, 2)}'''),
        ("c", TF, "True", tf(True, "relis B4 : le bon passage sous les yeux suffit-il pour bien répondre ?")),
        ("d", LETTER, '"A"', letters("A", {"B": "un numéro entre crochets ne prouve rien : relis la vérification des citations de B4",
                                           "C": "une citation vérifiée dit que le passage soutient la réponse, pas qu'elle est juste"})),
    ]),
    Paper("B11.R2", "Bootstrap apparié et McNemar : quand un écart entre deux modèles est-il réel ?", [
        ("a", LETTER, '"B"', letters("B", {"A": "les deux modèles répondent aux mêmes questions : relis le bootstrap apparié de B9"})),
        ("b", DEC2, "R2B", r'''decimals=2, mistakes={"sans la correction de continuité : retire 1 à |b − c| avant le carré": 3.2}'''),
        ("c", TF, "True", tf(True, "relis B9 : que veut dire p > 0,05 ?")),
    ]),
    Paper("B11.R3", "Le KV cache : ce qu'il garde, ce qu'il évite de recalculer, ce qu'il coûte en mémoire", [
        ("a", LETTER, '"A"', letters("A", {"B": "relis B3 : que réutilise le pas suivant de la génération ?",
                                           "C": "relis B3 : que réutilise le pas suivant de la génération ?"})),
        ("b", WHOLE, "int(R3B)", r'''mistakes={"les clés ET les valeurs : multiplie par 2": 18, "float16 tient sur 2 octets, pas 4": 72, "1 Kio = 1 024 octets": 36864}, fractional="un nombre entier de Kio"'''),
        ("c", TF, "True", tf(True, "relis « Le KV cache » (§211.6) : de quoi dépend sa mémoire ?")),
    ]),
    Paper("B11.1", "Exact match et F1 de tokens à la main sur six réponses", [
        ("a", WHOLE, "1", r'''mistakes={"normalise d'abord : minuscules, ponctuation et « the » retirés": 0}, fractional="un exact match vaut 0 ou 1"'''),
        ("b", WHOLE, "1", r'''mistakes={"compare aussi à la seconde référence, « Red Lion »": 0}, fractional="un exact match vaut 0 ou 1"'''),
        ("c", DEC3, "B111C", r'''decimals=3, mistakes={"garde la MEILLEURE des deux références": 2 / 3, "« an » est un article : il disparaît à la normalisation": 2 * (3 / 5) / (3 / 5 + 1)}'''),
        ("d", DEC3, "B111D", r'''decimals=3, mistakes={"garde la meilleure des deux références : « the Red Lion inn »": 0.4}'''),
        ("e", DEC3, "B111E", r'''decimals=3, mistakes={"garde la meilleure des deux références : « Red Lion »": 0.5}'''),
        ("f", DEC3, "B111F", r'''decimals=3, mistakes={"(1) et (2) valent toutes deux 1 après normalisation": 1 / 6}'''),
        ("g", DEC3, "B111G", r'''decimals=3, mistakes={"la réponse (6) compte pour 0 dans la moyenne : divise par 6": round(B111G * 6 / 5, 3)}'''),
        ("h", LETTER, '"B"', letters("B", {"A": "compare tes réponses c) et d)", "C": "relis c) : la réponse (3) a un F1 élevé"})),
    ]),
    Paper("B11.2", "Un juge et un humain sur dix réponses : accord, kappa de Cohen, kappa quadratique", [
        ("a", DEC2, "B112A", r'''decimals=2, mistakes={"compte les colonnes où les deux notes sont égales": 0.6}'''),
        ("b", DEC2, "B112B", r'''decimals=2, mistakes={"multiplie la part de chaque note chez l'humain par sa part chez le juge, puis additionne": 1 / 3}'''),
        ("c", DEC3, "B112C", r'''decimals=3, mistakes={"κ = (p_o − p_e) / (1 − p_e), pas p_o − p_e": round(B112A - B112B, 3)}'''),
        ("d", DEC3, "B112D", r'''decimals=3, mistakes={"le désaccord 0 contre 2 pèse (2 − 0)² = 4": round(1 - 0.4 / 1.36, 3), "c'est le kappa sans poids": round(B112C, 3)}'''),
        ("e", WHOLE, "9", r'''mistakes={"cherche le plus grand écart (i − j)², pas un écart de 1": {3, 6}}, fractional="un numéro de réponse est un entier"'''),
        ("f", TF, "True", tf(True, "compte les 2 du juge et ceux de l'humain")),
    ]),
    Paper("B11.3", "Contamination à la main : les n-grammes qu'une question partage avec un corpus", [
        ("a", WHOLE, "B113A", r'''mistakes={"13 mots donnent 13 − 3 + 1 trigrammes": 13, "compte aussi « complete », « the » et « sentence »": 8}, fractional="un nombre de n-grammes est un entier"'''),
        ("b", DEC3, "B113B", r'''decimals=3, mistakes={"le trigramme « it is a » est aussi dans le corpus": 7 / 11}'''),
        ("c", WHOLE, "B113C", r'''mistakes={"13 mots donnent 13 − 8 + 1 huit-grammes": 5}, fractional="un nombre de n-grammes est un entier"'''),
        ("d", DEC3, "B113D", r'''decimals=3, mistakes={"seuls les huit-grammes qui commencent à « it », « is » et « a » sont entiers dans le corpus": 0.667}'''),
        ("e", DEC3, "B113E", r'''decimals=3, mistakes={"trois trigrammes contiennent « theorise » : ils disparaissent": 7 / 11}'''),
        ("f", LETTER, '"A"', letters("A", {"B": "un 13-gramme ne se calcule pas plus vite : relis le ✋ « la bonne longueur » (§211.3)",
                                           "C": "les questions ont des longueurs variées : relis le ✋ « la bonne longueur » (§211.3)"})),
    ]),
    Paper("B11.4", "Servir à la main : p50, p95, débit, coût en tokens et mémoire du KV cache", [
        ("a", DEC2, "B114A", r'''decimals=2, mistakes={"dix valeurs : la médiane est la moyenne de la 5e et de la 6e": 1.0, "c'est la moyenne, pas la médiane": 1.47}'''),
        ("b", DEC3, "B114B", r'''decimals=3, mistakes={"interpole entre la 9e et la 10e valeur à la position 0,95 × 9 = 8,55": 4.0, "position 0,95 × 9, pas 0,95 × 10": 2.5 + 0.5 * 1.5}'''),
        ("c", DEC3, "B114C", r'''decimals=3, mistakes={"le débit est un nombre de requêtes par seconde : 10 divisé par la durée totale": round(sum(TIMES_4) / 10, 3)}'''),
        ("d", DEC2, "B114D", r'''decimals=2, mistakes={"les prix sont inversés : 0,15 $ pour les tokens envoyés": 10_000 * (900 * 0.60 + 60 * 0.15) / 1e6}'''),
        ("e", WHOLE, "int(B114E)", r'''mistakes={"clés ET valeurs : multiplie par 2": 64, "float16 : 2 octets par nombre, pas 4": 256}, fractional="un nombre entier de Mio"'''),
        ("f", DEC1, "B114F", r'''decimals=1, mistakes={"un batch de 8 séquences : multiplie le cache d'une séquence par 8": 0.1}'''),
        ("g", TF, "True", tf(True, "compare 8 / 2,4 et 1 / 1,0 requêtes par seconde, puis la durée d'attente")),
    ]),
    Paper("B11.5", "Fermi : un assistant RAG pour 2 000 employés, API facturée au token ou GPU loué", [
        ("a", WHOLE, "B115A", r'''mistakes={"5 questions par jour ouvré et par employé, 20 jours": 2000 * 5}, fractional="un nombre de requêtes est un entier"'''),
        ("b", WHOLE, "round(B115B)", r'''mistakes={"les tokens envoyés coûtent 0,15 $ le million, les reçus 0,60 $": round(B115A * (2000 * 0.60 + 200 * 0.15) / 1e6)}, fractional="arrondis à l'entier"'''),
        ("c", WHOLE, "round(B115C)", r'''mistakes={"le GPU est loué tout le mois, 730 heures, pas seulement les heures de bureau": round(1.5 * 8 * 20)}, fractional="arrondis à l'entier"'''),
        ("d", DEC2, "B115D", r'''decimals=2, mistakes={"seulement les 8 heures de bureau de 20 jours : 160 heures": round(B115A / (30 * 24 * 3600), 2)}'''),
        ("e", LETTER, '"A"', letters("A", {"B": "compare tes réponses b) et c)", "C": "compare tes réponses b) et c)"})),
    ]),
]
for _p in PAPER:
    for _sub in _p.subs:
        check_unique_keys(f"f({_sub[3]})", f"{_p.id}{_sub[0]}")

PAPER_INTRO = ("## Partie 0 · Vérifier tes réponses courtes (quiz, rappels, ✏️ B11.1 à B11.4, 🧮 B11.5)\n\n"
               "**{N_SUBS} réponses courtes à reporter**, une cellule par question. Fais d'abord les quiz, les rappels et "
               "les exercices de `02_exercices.md` **sur papier**, dans ta copie de `06_mes_reponses.md`. Reporte ensuite "
               "chaque réponse courte ici : **la valeur** que tu as trouvée, pas l'expression Python, sinon tu ne vérifies "
               "rien. Un nombre : `42` ou `0.3` (en Python, le séparateur décimal est un **point**) ; un vrai ou faux : "
               "`True` ou `False` ; un choix : la lettre seule, entre guillemets (`\"B\"`). Arrondis comme l'énoncé le "
               "demande, et seulement à la fin du calcul. Les réponses pas encore remplies affichent ⏳. La réflexion "
               "(🗣️ B11.6, ⚖️ B11.7) et l'entretien se corrigent avec `05_solutions.md`.")

# ---------------------------------------------------------------------------
# Parts A to F (exercises B11.8 to B11.22)
# ---------------------------------------------------------------------------
import chB11_code as C  # noqa: E402
from chB11_parts import PARTS  # noqa: E402

for _part in PARTS:
    for _ex in _part.exercises:
        check_unique_keys(_ex.record or "x = 1", _ex.id)


def kind_part(part, kind: str):
    """The part with its tools for this notebook: «KIND» is "learner" (exercise notebook) or "ref" (solutions)."""
    return dataclasses.replace(part, given=part.given.replace("«KIND»", "learner" if kind == "exercise" else "ref"))


def header_cells(kind: str) -> list:
    rel = f"{FOLDER}/{'03_notebook' if kind == 'exercise' else '05_solutions'}.ipynb"
    rows = ["| Partie | ID | Titre | Type | ★ | ⏱️ |", "|---|---|---|---|---|---|"]
    for part in PARTS:
        for i, ex in enumerate(part.exercises):
            rows.append(ex.table_row(part.key if i == 0 else ""))
    rows.append("| 0 | B11.Q1 à B11.Q4, B11.R1 à B11.R3, B11.1 à B11.5 | vérifier tes réponses courtes | 🧠 🔁 ✏️ 🧮 | ★ à ★★ | |")
    if kind == "exercise":
        title = "# B11 · Évaluer et servir un LLM — notebook d'exercices"
        how = ("Chaque exercice de code : un énoncé, une cellule à compléter (les `...` et les `raise NotImplementedError`), "
               "puis une cellule de vérification (`wb.check`, ou des tests). « Tout exécuter » (*Run all*) va jusqu'au "
               "bout même si rien n'est rempli : ce qui n'est pas fait affiche ⏳. La partie 0, en fin de notebook, "
               "vérifie tes réponses courtes aux quiz, aux rappels et aux exercices papier. Les questions « dans tes "
               "notes » se notent dans la section « Notes sur le notebook » de ta copie de `06_mes_reponses.md`. "
               "Bloqué 15 minutes ? `04_indices.md`.\n\n"
               "> Travaille dans **ta copie** (`mon_travail/b11_llm_eval/03_notebook.ipynb`, créée par "
               "`python tools/start_chapter.py B11`) : ce fichier-ci est mis à jour par Claude. Sur Colab, le badge "
               "ouvre cette version du dépôt, qui n'est pas enregistrée : crée puis ouvre ta copie comme l'explique "
               "`00_setup/COLAB.md` §2.\n\n"
               "> **Mémoire et temps** : les réponses des modèles, le juge et les mesures lentes sont lus dans des fichiers "
               "précalculés ; seul SmolLM2 (≈ 540 Mo) se charge, en partie E, pour quelques minutes de calcul en tout.")
    else:
        title = "# B11 · Évaluer et servir un LLM — solutions (notebook exécuté)"
        how = ("Les réponses des exercices, exécutées. Les démarches détaillées (le *pourquoi*, les erreurs "
               "fréquentes, les variantes) sont dans `05_solutions.md`. Les cellules marquées `answer` "
               "enregistrent les réponses vérifiées par `wb.check` (`tools/build_answers.py`). Les mesures de temps "
               "(B11.20, B11.22) dépendent de la machine : ce sont leurs rapports qui comptent.")
    return [md(f"{title}\n\n{badge(rel)}\n\n{how}\n\n" + "\n".join(rows))]


def objectives_cell() -> list:
    return [md("## Objectifs et rappel express\n\n"
               "- Noter des réponses générées (exact match, F1 de tokens, ROUGE-L, embeddings) et savoir laquelle suit "
               "le jugement humain.\n"
               "- Mesurer les biais d'un juge automatique et son accord avec des humains, avec un intervalle.\n"
               "- Auditer un benchmark : contamination par n-grammes, variance des formulations, différences appariées.\n"
               "- Évaluer un RAG étage par étage et le protéger par un filtre et des tests adverses.\n"
               "- Mesurer le coût du service (p50, p95, débit, int8, KV cache, streaming, cache) et lire un tableau "
               "de bord de production.\n\n"
               "**Rappel express.** F1 de tokens : $2PR/(P + R)$ sur des sacs de mots normalisés. Kappa : "
               "$(p_o - p_e)/(1 - p_e)$. Chevauchement : la part des n-grammes d'un texte présents dans le corpus. "
               "KV cache : $2 L \\cdot n_{kv} \\cdot d_{tête} \\cdot T$ nombres par séquence. Un taux sur $n$ réponses a une "
               "erreur type d'environ $\\sqrt{p(1-p)/n}$ : on le rapporte avec son intervalle.")]


def teaser_cells() -> list:
    return [md("### Mise en bouche (2 minutes)\n\nLa fiche d'évaluation des deux RAG de B4, lue dans leurs réponses "
               "précalculées. **À la fin du chapitre, tu auras écrit ceci toi-même**, pour ton propre RAG, avec la "
               "latence et le test d'injection en plus (B11.22)."),
            code(C.TEASER)]


def footer_cells(kind: str) -> list:
    return [md("## ✅ Bilan\n\n"
               "**Auto-évaluation** (note-toi de 0 à 3 dans `mon_travail/suivi/auto_evaluation.md`) :\n"
               "1. Sais-tu choisir une métrique pour une réponse courte ou ouverte, et dire ce qu'elle ne voit pas ?\n"
               "2. Sais-tu vérifier un juge automatique : ses biais, son kappa avec des humains, son intervalle ?\n"
               "3. Sais-tu dire si « +2 points » sur un benchmark veut dire quelque chose, et le chercher contaminé ?\n"
               "4. Sais-tu évaluer un RAG par étages, le tester contre des attaques et chiffrer son service ?\n\n"
               "**Pour aller plus loin** : les lectures de la fin de la fiche. La suite, dans l'ordre conseillé : le "
               "ch. 25 (autoencodeurs et VAE) ; ton projet final, dans sa variante LLM / RAG, reprend la fiche du défi.")]


def part0_cells(kind: str) -> list:
    """Part 0, at the end of the notebook: the short answers, with level-4 titles (the table of contents of Colab)."""
    intro = PAPER_INTRO.replace("{N_SUBS}", str(sum(len(p.subs) for p in PAPER)))
    cells = paper_cells(kind, PAPER, PAPER_CONTEXT + LIBRARY_CHECKS, intro)
    for cell in cells:
        source = "".join(cell["source"])
        if cell["cell_type"] == "markdown" and source.startswith(("**Ex B11.", "**B11.")) and source.endswith("**"):
            cell["source"] = "#### " + source[2:-2]
    return cells


def build(kind: str) -> list:
    cells = header_cells(kind)
    cells.append(setup_cell(kind, chapter=CHAPTER) if kind == "exercise" else setup_cell(kind))
    cells += objectives_cell()
    parts = [kind_part(part, kind) for part in PARTS]
    first = part_cells(parts[0], kind)
    cells += first[:2] + teaser_cells() + first[2:]     # the teaser needs the tools of part A
    for part in parts[1:]:
        cells += part_cells(part, kind)
    cells += part0_cells(kind)
    cells += footer_cells(kind)
    return fold_checks(cells) if kind == "exercise" else cells


def main() -> int:
    write_notebook(f"{FOLDER}/03_notebook.ipynb", build("exercise"))
    write_notebook(f"{FOLDER}/05_solutions.ipynb", build("solution"))
    n_checks = sum(len(p.subs) for p in PAPER)
    n_ex = sum(len(part.exercises) for part in PARTS)
    print(f"✅ {FOLDER}/03_notebook.ipynb and 05_solutions.ipynb written ({len(PAPER)} paper exercises, "
          f"{n_checks} paper checks, {n_ex} notebook exercises)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
