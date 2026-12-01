"""Part F of the chapter B2 notebook (« Classer des textes avec un petit encodeur », B2.32 to B2.35): statements and
cells (used by chB2_parts.py, which appends it to PARTS)."""

from __future__ import annotations

from chapter_kit import Ex, Part, guarded

import chB2_code_f as C

PART_F = Part("F", "Classer des textes avec un petit encodeur",
              "MiniLM sait déjà faire un vecteur d'une phrase (B2.28). Pour **classer** des phrases, deux façons de "
              "s'en servir, les mêmes qu'en B1 pour les images : garder l'encodeur **figé** et entraîner une "
              "régression logistique sur ses embeddings (B2.32), ou **fine-tuner** son dernier bloc avec une tête de "
              "classification (B2.33). Laquelle choisir se décide par une mesure honnête : un intervalle, pas un "
              "chiffre seul (B9). Les données sont des avis courts, étiquetés par une règle (`wb.textclf`, aucune "
              "source externe) : quatre constructions de phrase, dont deux où il faut comprendre « but » et "
              "« although », et un test écrit avec des adjectifs **jamais vus** à l'entraînement. Lis d'abord la "
              "fiche §202.11 (son animation s'ouvre **après** le 🔮 B2.34 : elle en montre la réponse).\n\n"
              "> 🔗 **Lien avec le bonus B9** — Les intervalles viennent de **ton** `mylearn.eval_stats` "
              "(`bootstrap_ci`, `paired_bootstrap_diff`, `mcnemar_test`) si tu as fait B9, sinon de sa référence : "
              "les tirages sont fixés par le contrat, les nombres sont les mêmes.",
              given=C.GIVEN_F)

PART_F.exercises.extend([
    Ex("B2.32", "📦", 2, 30, "Embeddings figés et régression logistique : une baseline, avec son intervalle",
       "classer des phrases avec un encodeur figé et une régression logistique, et rapporter l'accuracy avec son "
       "intervalle de confiance.",
       "Ex B2.28 · fiche §202.11 · bonus B9 (`bootstrap_ci`, ou sa référence) · ch. 13 (régression logistique)",
       thread="synth", tracks="C",
       body=r"""Les phrases sont dans `REVIEWS_TRAIN` et `REVIEWS_TEST` (colonnes `text`, `label` : 1 positif, 0 négatif, `kind` : la construction). Tu gardes MiniLM tel quel : chaque phrase devient un vecteur de 384 nombres, `SM_CLF.embed(textes)` (la moyenne masquée de B2.28, de norme 1), et un modèle linéaire apprend à les séparer.

**Contrat**
- `frozen_classifier_32(X_train, y_train)` : rend une `LogisticRegression(C=10.0, max_iter=1000)` entraînée (une régularisation faible : 384 features, 800 phrases) sur les embeddings.
- `X_TRAIN_32`, `X_TEST_32` : les embeddings de l'entraînement `(800, 384)` et du test `(400, 384)` ; `pred_32` : les prédictions sur le test ; `acc_32` : l'accuracy de test (la fonction `accuracy` est fournie).
- `ci_32` : le triplet `(estimation, bas, haut)` de `STATS.bootstrap_ci(accuracy, Y_TEST, pred_32, n_boot=1000, seed=0)`.

La vérification contrôle ton classifieur sur un petit échantillon, puis `acc_32` et les deux bornes (4 décimales, calculées par ton code). Dans tes notes : l'accuracy d'entraînement, affichée par le corrigé, et celle du test : que dit l'écart ? Combien de phrases de test une demi-largeur d'intervalle représente-t-elle ? Pourquoi le test n'a-t-il aucun adjectif de l'entraînement ?""",
       todo=C.TODO_32, check=C.CHECK_32, solution=C.SOLUTION_32, record=C.RECORD_32),

    Ex("B2.33", "📦", 3, 50, "Fine-tuner le dernier bloc de MiniLM, le reste gelé",
       "adapter un encodeur pré-entraîné à une tâche en n'entraînant que son dernier bloc et une tête linéaire, "
       "sans toucher au modèle partagé.",
       "Ex B2.32 · fiche §202.11 · B1 (fine-tuning partiel) · ch. 20 (boucle d'entraînement, AdamW)",
       thread="synth", tracks="C",
       body=r"""MiniLM a 6 blocs Transformer. Tu en gèles 5 et tu laisses apprendre le **dernier**, avec une tête `nn.Linear(384, 2)` sur la moyenne masquée de ses sorties. La recette (FAST_MODE comme mode complet) : 8 epochs, batches de 32, AdamW avec un learning rate de `3e-4` pour le bloc et `1e-3` pour la tête. Environ une minute sur deux cœurs.

**Contrat**
- `mean_pool_33(model, tok, texts)` : un tenseur `(B, 384)`, la moyenne de `last_hidden_state` sur les vrais tokens (le masque d'attention), **sans** normalisation ; avec gradient (il sert à l'entraînement).
- `finetune_33(model, tok, texts, labels, epochs=8, lr_block=3e-4, lr_head=1e-3, batch_size=32, seed=0)` : rend `(modèle, tête)`. Le modèle rendu est une **copie** : `SM_CLF.model` ne doit pas bouger, les cellules suivantes s'en servent. Dans la copie, seuls les paramètres de `model.encoder.layer[-1]` ont `requires_grad=True`. La tête est créée après `torch.manual_seed(seed)` ; à l'epoch `e`, les phrases passent dans l'ordre `np.random.default_rng(seed + e).permutation(n)` ; le modèle est en `train()` pendant l'entraînement.
- `predict_33(model, head, tok, texts, batch_size=64)` : un tableau NumPy de 0 et de 1, le modèle en `eval()`, sans gradient. Refus : aucun, les textes viennent du notebook.

La première cellule de vérification compare ta moyenne à `SM_CLF.embed` (après normalisation), lance ton `finetune_33` sur les 800 phrases, puis vérifie que le modèle partagé n'a pas changé, que seul le dernier bloc apprend, que les couches gelées sont identiques et que l'accuracy de test atteint 0,90. Puis tu comptes les paramètres qui apprennent (`n_trainable_33`, un entier). Dans tes notes : combien de temps a pris l'entraînement, et quelle part des paramètres de MiniLM a appris ? Pourquoi un fine-tuning complet coûterait-il plus, en calcul et en mémoire ?""",
       todo=C.TODO_33, check=C.CHECK_33, solution=C.SOLUTION_33 + "\n\n\n" + C.CHECK_33,
       after=[("todo", C.TODO_33B), ("check", C.CHECK_33B), ("solution", C.SOLUTION_33B), ("record", C.RECORD_33)]),

    Ex("B2.34", "🔮", 2, 20, "Prédire : figé contre fine-tuné, l'écart dépasse-t-il le bruit ?",
       "prédire si le gain du fine-tuning est réel, au sens d'un intervalle apparié, et où se trompe le modèle figé.",
       "Ex B2.32, B2.33 · fiche §202.11 · bonus B9 (`paired_bootstrap_diff`, `mcnemar_test`)",
       thread="synth", tracks="C", hypothesis=True,
       body=r"""Pour que tout le monde juge la même expérience, elle compare les prédictions de test du fine-tuning **du corrigé** (précalculées, la même recette que B2.33 ; ton résultat s'affiche à côté) à celles du modèle figé de B2.32, recalculées. Elle mesure l'écart d'accuracy (fine-tuné − figé) avec `STATS.paired_bootstrap_diff` (`n_boot=1000`, `seed=0`), le test de McNemar, et le taux d'erreur du modèle figé dans chaque construction. **Avant d'exécuter**, écris tes deux prédictions :
- a) `excludes_zero_34` : `True` si l'intervalle à 95 % de l'écart **exclut 0** (le gain est plus grand que le bruit d'un test de 400 phrases), `False` sinon ;
- b) `worst_kind_34` : la construction où le modèle **figé** fait le plus d'erreurs : `"A"` simple, `"B"` négation, `"C"` mais, `"D"` bien que.

La cellule d'expérience n'affiche rien tant que tes deux prédictions ne sont pas écrites.""",
       todo=C.TODO_34, solution='excludes_zero_34, worst_kind_34 = True, "C"', record=C.RECORD_34,
       after=[("code", guarded(C.EXPERIMENT_34, ["excludes_zero_34", "worst_kind_34"],
                               "⏳ Ex B2.34 : écris d'abord tes deux prédictions dans la cellule précédente.",
                               measured=C.MEASURED_34)),
              ("md", "🎞️ **Maintenant seulement**, l'animation de la fiche (§202.11, « À ouvrir après le 🔮 B2.34 ») : "
                     "le fine-tuning en images, à ton rythme."),
              ("code", '# Provided: the animation that answers B2.34, now that your predictions are written\n'
                       'wb.anim.players("B2", only="anim_fine_tuning")'),
              ("md", "Dans tes notes : pour chaque prédiction ratée, ce qui t'a trompé. Pourquoi une moyenne de "
                     "vecteurs de tokens figés a-t-elle du mal avec « The food was great, but the service was "
                     "awful. » ? Que peut faire de plus un bloc d'attention qui apprend ? Et si l'écart n'était que "
                     "d'un point : que conclurais-tu, et que ferais-tu avant de choisir le modèle le plus cher ?")]),

    Ex("B2.35", "📈", 2, 25, "Lire les écarts par construction de phrase, avec leurs intervalles",
       "décomposer une comparaison de modèles par sous-groupe, et voir qu'un sous-groupe plus petit donne un "
       "intervalle plus large.",
       "Ex B2.34 · fiche §202.11 · bonus B9 (intervalles appariés, comparaisons multiples)",
       thread="synth", tracks="C",
       body=r"""Une accuracy globale cache où se font les gains. Tu refais la comparaison de B2.34 construction par construction, sur les 100 phrases de test de chacune.

**Contrat**
- `by_kind_35(kinds, y_true, pred_a, pred_b, stats)` : un DataFrame, une ligne par construction (dans l'ordre où elles apparaissent dans `kinds`), les colonnes `acc_a`, `acc_b` (l'accuracy de chaque modèle sur ces phrases), `diff`, `low`, `high` (le triplet de `stats.paired_bootstrap_diff(accuracy, …, pred_a, pred_b, n_boot=1000, seed=0)` sur ces phrases).
- `table_35` : `by_kind_35(REVIEWS_TEST.kind, Y_TEST, pred_ft_34, pred_frozen_34, STATS)` (a = fine-tuné, b = figé).
- `n_shown_35` : le nombre de constructions dont l'intervalle de l'écart exclut 0 ; `largest_35` : la lettre (`"A"` à `"D"`, l'ordre de B2.34) de la construction où le fine-tuning gagne le plus (la plus grande valeur de `diff`).

La vérification essaie `by_kind_35` sur un petit cas visible, trace les quatre écarts avec leurs intervalles, puis vérifie tes deux réponses. Dans tes notes : pourquoi les intervalles sont-ils plus larges qu'en B2.34 ? Où le fine-tuning ne change-t-il rien de mesurable, et pourquoi n'y avait-il rien à gagner ? Le plus grand écart a-t-il aussi l'intervalle le plus étroit ? Tu as regardé quatre sous-groupes : qu'en dit la correction de Bonferroni (B9), et le verdict change-t-il ?""",
       todo=C.TODO_35, check=C.CHECK_35, solution=C.SOLUTION_35 + "\n\n\n" + C.CHECK_35, record=C.RECORD_35),
])
