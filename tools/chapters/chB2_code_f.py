"""Code cells of part F of the chapter B2 notebook (« Classer des textes avec un petit encodeur », B2.32 to B2.35),
used by chB2_parts_f.py (used by Claude).

Each constant is the source of one cell: GIVEN_* (both notebooks), TODO_* (exercise notebook), SOLUTION_* (solutions
notebook), CHECK_* and EXPERIMENT_* (both, after the learner's cell), RECORD_* (solutions).
"""

GIVEN_F = r'''# Part F: the reviews labelled by rules (wb.textclf), MiniLM, and the statistics of B9
import copy
import time

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import LogisticRegression
from torch import nn
from wb import text as wbtext
from wb import textclf as wbclf
from wb.nbtools import StopCheck, checked, fr, returned, verdict, written

torch.set_num_threads(min(4, torch.get_num_threads()))
REVIEWS_TRAIN, REVIEWS_TEST = wbclf.reviews("train"), wbclf.reviews("test")   # 800 and 400 sentences
Y_TRAIN, Y_TEST = REVIEWS_TRAIN.label.to_numpy(), REVIEWS_TEST.label.to_numpy()
KINDS = wbclf.KINDS                                     # simple, négation, mais, bien que (A, B, C, D)
SM_CLF = wbtext.try_sentence_model("minilm", "B2.32")   # all-MiniLM-L6-v2, frozen (the model of B2.28)
STATS = wbclf.eval_stats(mylearn)                       # your eval_stats of B9 (else the reference, same numbers)


def accuracy(y_true, y_pred):
    """The share of right predictions (the metric given to bootstrap_ci and paired_bootstrap_diff)."""
    return float(np.mean(np.asarray(y_true) == np.asarray(y_pred)))


for kind in KINDS:
    print(f"{kind:>9} : {REVIEWS_TRAIN.text[REVIEWS_TRAIN.kind == kind].iloc[0]!r}")
print(f"entraînement : {len(REVIEWS_TRAIN)} phrases ; test : {len(REVIEWS_TEST)} phrases, aux adjectifs jamais vus "
      f"à l'entraînement ({', '.join(wbclf.POSITIVE['test'] + wbclf.NEGATIVE['test'])}).")'''

# --- B2.32 ---------------------------------------------------------------------------------------------------------
TODO_32 = r'''def frozen_classifier_32(X_train, y_train):
    """LogisticRegression(C=10.0, max_iter=1000) fitted on the frozen sentence embeddings X_train (N, 384)."""
    raise NotImplementedError("frozen_classifier_32")


X_TRAIN_32 = ...   # SM_CLF.embed of the training texts: (800, 384)
X_TEST_32 = ...    # the same for the test texts: (400, 384)
pred_32 = ...      # the predictions (0 or 1) of frozen_classifier_32 on the test set
acc_32 = ...       # its test accuracy
ci_32 = ...        # (estimate, low, high): STATS.bootstrap_ci(accuracy, Y_TEST, pred_32, n_boot=1000, seed=0)'''

SOLUTION_32 = r'''def frozen_classifier_32(X_train, y_train):
    """LogisticRegression(C=10.0, max_iter=1000) fitted on the frozen sentence embeddings X_train (N, 384)."""
    return LogisticRegression(C=10.0, max_iter=1000).fit(X_train, y_train)


start_32 = time.perf_counter()
X_TRAIN_32 = SM_CLF.embed(list(REVIEWS_TRAIN.text))
X_TEST_32 = SM_CLF.embed(list(REVIEWS_TEST.text))
clf_32 = frozen_classifier_32(X_TRAIN_32, Y_TRAIN)
pred_32 = clf_32.predict(X_TEST_32)
acc_32 = accuracy(Y_TEST, pred_32)
ci_32 = STATS.bootstrap_ci(accuracy, Y_TEST, pred_32, n_boot=1000, seed=0)
print(f"embeddings figés + régression logistique : accuracy de test {fr(acc_32, 3)}, intervalle à 95 % "
      f"[{fr(ci_32[1], 3)} ; {fr(ci_32[2], 3)}] ({fr(time.perf_counter() - start_32, 1)} s) ; "
      f"accuracy d'entraînement {fr(clf_32.score(X_TRAIN_32, Y_TRAIN), 3)}")'''

CHECK_32 = r'''if SM_CLF is None:
    print("⏳ Ex B2.32 : la vérification attend all-MiniLM-L6-v2 (connexion au Hub, ou Colab).")
else:
    with checked("B2.32"):
        clf_check_32 = frozen_classifier_32(SM_CLF.embed(list(REVIEWS_TRAIN.text[:40])), Y_TRAIN[:40])
        if not returned("B2.32", "frozen_classifier_32", clf_check_32):
            raise StopCheck
        verdict("B2.32", isinstance(clf_check_32, LogisticRegression) and clf_check_32.C == 10.0
                and hasattr(clf_check_32, "coef_"),
                "frozen_classifier_32 rend une LogisticRegression entraînée (C = 10).",
                "frozen_classifier_32 doit rendre la LogisticRegression(C=10.0, max_iter=1000) après fit (fit rend le modèle).")
        for name in ("X_TRAIN_32", "X_TEST_32", "pred_32", "acc_32", "ci_32"):
            if globals().get(name) is ...:
                print(f"⏳ Ex B2.32 : remplis {name}.")
                raise StopCheck
        verdict("B2.32", np.shape(X_TRAIN_32) == (800, 384) and np.shape(X_TEST_32) == (400, 384),
                "les embeddings ont les formes (800, 384) et (400, 384).",
                f"attendu des embeddings de formes (800, 384) et (400, 384), reçu {np.shape(X_TRAIN_32)} et {np.shape(X_TEST_32)}.")
        if len(ci_32) != 3:
            print("❌ Ex B2.32 : ci_32 doit être le triplet (estimation, bas, haut) que rend bootstrap_ci.")
            raise StopCheck
        wb.check("B2.32a", acc_32, computed=True)
        wb.check("B2.32b", ci_32[1], computed=True)
        wb.check("B2.32c", ci_32[2], computed=True)'''

RECORD_32 = r'''wb.record("B2.32a", acc_32, decimals=4, mistakes={
    "c'est l'accuracy d'entraînement : on demande celle du test": clf_32.score(X_TRAIN_32, Y_TRAIN),
    "relis le contrat : C = 10 (le C par défaut de scikit-learn, 1, régularise plus)": accuracy(
        Y_TEST, LogisticRegression(max_iter=1000).fit(X_TRAIN_32, Y_TRAIN).predict(X_TEST_32))})
wb.record("B2.32b", ci_32[1], decimals=4, mistakes={
    "c'est un intervalle à 90 % : alpha = 0.05": STATS.bootstrap_ci(accuracy, Y_TEST, pred_32, n_boot=1000, seed=0, alpha=0.1)[1],
    "c'est la borne haute : on demande la borne basse": ci_32[2]})
wb.record("B2.32c", ci_32[2], decimals=4, mistakes={
    "c'est un intervalle à 90 % : alpha = 0.05": STATS.bootstrap_ci(accuracy, Y_TEST, pred_32, n_boot=1000, seed=0, alpha=0.1)[2],
    "c'est la borne basse : on demande la borne haute": ci_32[1]})'''

# --- B2.33 ---------------------------------------------------------------------------------------------------------
TODO_33 = r'''def mean_pool_33(model, tok, texts):
    """(B, 384) tensor: the mean of last_hidden_state over the real tokens (attention mask), not normalized."""
    raise NotImplementedError("mean_pool_33")


def finetune_33(model, tok, texts, labels, epochs=8, lr_block=3e-4, lr_head=1e-3, batch_size=32, seed=0):
    """(fine-tuned copy of model, head): only the last block of the copy and a linear head nn.Linear(384, 2) learn."""
    raise NotImplementedError("finetune_33")


def predict_33(model, head, tok, texts, batch_size=64):
    """NumPy array of 0 and 1: the class of each text, the model in eval() and without gradient."""
    raise NotImplementedError("predict_33")'''

SOLUTION_33 = r'''def mean_pool_33(model, tok, texts):
    """(B, 384) tensor: the mean of last_hidden_state over the real tokens (attention mask), not normalized."""
    batch = tok(list(texts), padding=True, return_tensors="pt")
    h = model(**batch).last_hidden_state                          # (B, T, 384)
    m = batch["attention_mask"].unsqueeze(-1).to(h.dtype)          # (B, T, 1): 0 on the padding
    return (h * m).sum(dim=1) / m.sum(dim=1)


def finetune_33(model, tok, texts, labels, epochs=8, lr_block=3e-4, lr_head=1e-3, batch_size=32, seed=0):
    """(fine-tuned copy of model, head): only the last block of the copy and a linear head nn.Linear(384, 2) learn."""
    model = copy.deepcopy(model)                                   # never touch the shared model
    for p in model.parameters():
        p.requires_grad_(False)
    block = model.encoder.layer[-1]
    for p in block.parameters():
        p.requires_grad_(True)
    torch.manual_seed(seed)
    head = nn.Linear(model.config.hidden_size, 2)
    opt = torch.optim.AdamW([{"params": block.parameters(), "lr": lr_block},
                             {"params": head.parameters(), "lr": lr_head}])
    texts, y = list(texts), torch.as_tensor(np.asarray(labels), dtype=torch.long)
    for epoch in range(epochs):
        model.train()
        order = np.random.default_rng(seed + epoch).permutation(len(texts))
        for start in range(0, len(order), batch_size):
            idx = order[start:start + batch_size]
            loss = nn.functional.cross_entropy(head(mean_pool_33(model, tok, [texts[i] for i in idx])), y[idx])
            opt.zero_grad()
            loss.backward()
            opt.step()
    model.eval()
    return model, head


def predict_33(model, head, tok, texts, batch_size=64):
    """NumPy array of 0 and 1: the class of each text, the model in eval() and without gradient."""
    model.eval()
    texts = list(texts)
    with torch.inference_mode():
        pooled = torch.cat([mean_pool_33(model, tok, texts[i:i + batch_size]) for i in range(0, len(texts), batch_size)])
        return head(pooled).argmax(dim=1).numpy()'''

CHECK_33 = r'''if SM_CLF is None:
    print("⏳ Ex B2.33 : la vérification attend all-MiniLM-L6-v2 (connexion au Hub, ou Colab).")
else:
    with checked("B2.33"):
        tok_33 = SM_CLF.tokenizer
        texts_33 = ["The tea was fine.", "The room was not clean, but the view was superb."]
        pooled_33 = mean_pool_33(SM_CLF.model, tok_33, texts_33)
        if not returned("B2.33", "mean_pool_33", pooled_33):
            raise StopCheck
        want_33 = torch.as_tensor(SM_CLF.embed(texts_33))
        got_33 = torch.as_tensor(np.asarray(pooled_33.detach() if torch.is_tensor(pooled_33) else pooled_33), dtype=torch.float32)
        verdict("B2.33", got_33.shape == (2, 384) and torch.allclose(nn.functional.normalize(got_33, dim=1), want_33, atol=1e-5),
                "mean_pool_33 : la moyenne masquée de last_hidden_state (normalisée, elle redonne SM_CLF.embed).",
                "mean_pool_33 : une fois normalisés, tes vecteurs devraient redonner SM_CLF.embed : le padding entre-t-il dans ta moyenne ?")
        before_33 = {k: v.clone() for k, v in SM_CLF.model.state_dict().items()}
        start_33 = time.perf_counter()
        model_33, head_33 = finetune_33(SM_CLF.model, tok_33, REVIEWS_TRAIN.text, Y_TRAIN)
        seconds_33 = time.perf_counter() - start_33
        verdict("B2.33", all(torch.equal(v, SM_CLF.model.state_dict()[k]) for k, v in before_33.items())
                and model_33 is not SM_CLF.model,
                "le modèle partagé SM_CLF.model n'a pas bougé : tu as entraîné une copie.",
                "SM_CLF.model a changé : entraîne une copie (copy.deepcopy), les cellules qui suivent en ont besoin intact.")
        learning_33 = {name.split(".")[2] if name.startswith("encoder.layer.") else name.split(".")[0]
                       for name, p in model_33.named_parameters() if p.requires_grad}
        verdict("B2.33", learning_33 == {str(len(model_33.encoder.layer) - 1)},
                "seuls les poids du dernier bloc (encoder.layer.5) apprennent dans le modèle.",
                f"attendu des gradients pour le seul dernier bloc (« 5 »), reçu : {sorted(learning_33) or 'aucun'}.")
        moved_33 = [k for k, v in before_33.items() if not k.startswith("encoder.layer.5.")
                    and not torch.equal(v, model_33.state_dict()[k])]
        verdict("B2.33", not moved_33, "les couches gelées sont restées identiques.",
                f"des poids gelés ont changé ({moved_33[:3]}) : un optimiseur qui reçoit tous les paramètres les "
                "modifie quand même (le weight decay d'AdamW) ; ne lui donne que le dernier bloc et la tête.")
        pred_33 = predict_33(model_33, head_33, tok_33, REVIEWS_TEST.text)
        if not returned("B2.33", "predict_33", pred_33):
            raise StopCheck
        acc_ft_33 = accuracy(Y_TEST, pred_33)
        print(f"fine-tuning du dernier bloc : {fr(seconds_33, 0)} s ; accuracy de test {fr(acc_ft_33, 3)} "
              f"(figé, B2.32 : {fr(acc_32, 3) if isinstance(acc_32, float) else '…'})")
        verdict("B2.33", acc_ft_33 >= 0.90, "accuracy de test d'au moins 0,90 : le fine-tuning a appris.",
                f"accuracy de test {fr(acc_ft_33, 3)} sous 0,90 : relis la recette (learning rates, 8 epochs, train() "
                "pendant l'entraînement, eval() pour prédire).")
'''

TODO_33B = r'''n_trainable_33 = ...   # the number of parameters of model_33 and head_33 that learn (count them, do not guess)'''

CHECK_33B = r'''if "model_33" not in globals():
    print("⏳ Ex B2.33 : la cellule de vérification précédente doit d'abord entraîner model_33 et head_33.")
elif n_trainable_33 is ...:
    print("⏳ Ex B2.33 : remplis n_trainable_33.")
else:
    wb.check("B2.33", n_trainable_33)'''

SOLUTION_33B = r'''n_trainable_33 = sum(p.numel() for m in (model_33, head_33) for p in m.parameters() if p.requires_grad)
print(f"{n_trainable_33:_} paramètres apprennent, sur {sum(p.numel() for p in model_33.parameters()) + 770:_} au "
      "total".replace("_", " "))'''

RECORD_33 = r'''block_33 = model_33.encoder.layer[-1]
wb.record("B2.33", n_trainable_33, mistakes={
    "tu as oublié la tête : ses 384 × 2 poids et ses 2 biais apprennent aussi": wbclf.trainable_parameters(model_33),
    "c'est tout MiniLM : seuls le dernier bloc et la tête apprennent": sum(p.numel() for p in model_33.parameters()) + 770,
    "tu as oublié les biais ou les layer norms du bloc : compte avec p.numel() sur block.parameters()": sum(
        p.numel() for n, p in block_33.named_parameters() if n.endswith("weight") and p.dim() == 2) + 770})'''

# --- B2.34 ---------------------------------------------------------------------------------------------------------
TODO_34 = r'''excludes_zero_34 = ...   # a) True or False: the 95 % interval of (fine-tuned − frozen) accuracy excludes 0
worst_kind_34 = ...      # b) where the FROZEN model errs most: "A" simple, "B" négation, "C" mais, "D" bien que'''

EXPERIMENT_34 = r'''REF_FT = wbclf.reference_finetune()          # the fine-tuning of the solution, precomputed (the same for everyone)
pred_ft_34 = REF_FT["pred"]
X_tr_34, X_te_34 = SM_CLF.embed(list(REVIEWS_TRAIN.text)), SM_CLF.embed(list(REVIEWS_TEST.text))
pred_frozen_34 = LogisticRegression(C=10.0, max_iter=1000).fit(X_tr_34, Y_TRAIN).predict(X_te_34)
diff_34 = STATS.paired_bootstrap_diff(accuracy, Y_TEST, pred_ft_34, pred_frozen_34, n_boot=1000, seed=0)
b_34, c_34, p_34 = STATS.mcnemar_test(Y_TEST, pred_ft_34, pred_frozen_34)
errors_34 = pd.Series({kind: 1 - accuracy(Y_TEST[REVIEWS_TEST.kind == kind], pred_frozen_34[REVIEWS_TEST.kind == kind])
                       for kind in KINDS})
print(f"fine-tuné (référence) : {fr(accuracy(Y_TEST, pred_ft_34), 3)} ; "
      f"figé : {fr(accuracy(Y_TEST, pred_frozen_34), 3)}")
print(f"écart apparié : {fr(diff_34[0], 3)}, intervalle à 95 % [{fr(diff_34[1], 3)} ; {fr(diff_34[2], 3)}] ; "
      f"McNemar : {b_34} phrases que seul le fine-tuné réussit, {c_34} que seul le figé réussit, p = {p_34:.1e}")
print("taux d'erreur du modèle figé par construction :", ", ".join(f"{k} {fr(v, 3)}" for k, v in errors_34.items()))
if isinstance(globals().get("acc_ft_33"), float):
    print(f"ton fine-tuning (B2.33) : {fr(acc_ft_33, 3)}")
wb.check("B2.34a", excludes_zero_34)
wb.check("B2.34b", worst_kind_34)'''

MEASURED_34 = {
    "excludes_zero_34": ('bool(diff_34[1] > 0 or diff_34[2] < 0)', None, 'label="l\'intervalle exclut 0"'),
    "worst_kind_34": ('f"{errors_34.idxmax()} ({fr(errors_34.max(), 3)} d\'erreurs)"',
                      'wbclf.KIND_LETTERS[errors_34.idxmax()]', 'label="le pire cas du figé"'),
}

# --- B2.35 ---------------------------------------------------------------------------------------------------------
TODO_35 = r'''def by_kind_35(kinds, y_true, pred_a, pred_b, stats):
    """DataFrame indexed by kind, columns acc_a, acc_b, diff, low, high: the accuracy of each model on the sentences
    of that kind, and stats.paired_bootstrap_diff(accuracy, ..., pred_a, pred_b, n_boot=1000, seed=0) on them."""
    raise NotImplementedError("by_kind_35")


table_35 = ...      # by_kind_35 of the fine-tuned (a) against the frozen (b) predictions of B2.34
n_shown_35 = ...    # the number of kinds whose interval of the difference excludes 0
largest_35 = ...    # the letter ("A" to "D") of the kind where the fine-tuning gains the most (largest diff)'''

SOLUTION_35 = r'''def by_kind_35(kinds, y_true, pred_a, pred_b, stats):
    """DataFrame indexed by kind, columns acc_a, acc_b, diff, low, high: the accuracy of each model on the sentences
    of that kind, and stats.paired_bootstrap_diff(accuracy, ..., pred_a, pred_b, n_boot=1000, seed=0) on them."""
    kinds, y_true, pred_a, pred_b = map(np.asarray, (kinds, y_true, pred_a, pred_b))
    rows = {}
    for kind in dict.fromkeys(kinds):                                  # the kinds in their order of appearance
        m = kinds == kind
        diff, low, high = stats.paired_bootstrap_diff(accuracy, y_true[m], pred_a[m], pred_b[m], n_boot=1000, seed=0)
        rows[kind] = {"acc_a": accuracy(y_true[m], pred_a[m]), "acc_b": accuracy(y_true[m], pred_b[m]),
                      "diff": diff, "low": low, "high": high}
    return pd.DataFrame.from_dict(rows, orient="index")


table_35 = by_kind_35(REVIEWS_TEST.kind, Y_TEST, pred_ft_34, pred_frozen_34, STATS)
n_shown_35 = int(((table_35.low > 0) | (table_35.high < 0)).sum())
largest_35 = wbclf.KIND_LETTERS[table_35["diff"].idxmax()]
print(table_35.round(3).to_string())'''

CHECK_35 = r'''with checked("B2.35"):
    check_35 = by_kind_35(["x", "y", "x", "y", "x", "y"], [1, 0, 1, 1, 0, 0], [1, 0, 1, 1, 0, 1], [0, 0, 1, 0, 0, 1], STATS)
    if not returned("B2.35", "by_kind_35", check_35):
        raise StopCheck
    verdict("B2.35", isinstance(check_35, pd.DataFrame) and list(check_35.index) == ["x", "y"]
            and {"acc_a", "acc_b", "diff", "low", "high"} <= set(check_35.columns)
            and np.allclose(check_35.loc["x", ["acc_a", "acc_b"]].astype(float), [1.0, 2 / 3])
            and np.isclose(float(check_35.loc["y", "diff"]), 1 / 3),
            "by_kind_35 : une ligne par construction (dans l'ordre), les deux accuracies et l'écart a − b.",
            "by_kind_35 sur un petit cas visible (x : 3 phrases, y : 3 phrases) : attendu acc_a 1 et acc_b 2/3 pour x, "
            "un écart de 1/3 pour y ; relis le contrat (l'index, les colonnes, a moins b).")
    if table_35 is ... or n_shown_35 is ... or largest_35 is ...:
        print("⏳ Ex B2.35 : remplis table_35, n_shown_35 et largest_35.")
        raise StopCheck
    verdict("B2.35", list(table_35.index) == list(KINDS), "table_35 : les quatre constructions, dans l'ordre de KINDS.",
            f"table_35 doit avoir les quatre constructions {list(KINDS)} en index, reçu {list(table_35.index)}.")
    fig_35, ax_35 = plt.subplots(figsize=(7, 3.2))
    x_35 = np.arange(len(table_35))
    ax_35.errorbar(x_35, table_35["diff"], yerr=[table_35["diff"] - table_35.low, table_35.high - table_35["diff"]],
                   fmt="o", capsize=6, color="#2a78d6")
    ax_35.axhline(0, color="#52514e", lw=1)
    ax_35.set_xticks(x_35, [f"{wbclf.KIND_LETTERS[k]} · {k}" for k in table_35.index])
    ax_35.set_ylabel("accuracy : fine-tuné − figé")
    ax_35.set_title("L'écart par construction de phrase, avec son intervalle à 95 % (100 phrases chacune)")
    plt.show()
    wb.check("B2.35a", n_shown_35)
    wb.check("B2.35b", largest_35)'''

RECORD_35 = r'''mistakes_35a = {"un écart positif ne suffit pas : compte les intervalles dont la borne basse dépasse 0":
               int((table_35["diff"] > 0).sum())}
mistakes_35b = {"c'est l'intervalle le plus large : on demande le plus grand écart (la colonne diff)":
               wbclf.KIND_LETTERS[(table_35.high - table_35.low).idxmax()],
               "c'est là où le modèle figé réussit le mieux : on demande le plus grand écart (diff)":
               wbclf.KIND_LETTERS[table_35.acc_b.idxmax()]}
wb.record("B2.35a", n_shown_35, mistakes={k: v for k, v in mistakes_35a.items() if v != n_shown_35})
wb.record("B2.35b", largest_35, mistakes={k: v for k, v in mistakes_35b.items() if v != largest_35})'''

RECORD_34 = r'''wb.record("B2.34a", True, mistakes={
    "l'écart apparié est plus grand que le bruit : relis la borne basse de l'intervalle affiché": False})
wb.record("B2.34b", "C", mistakes={
    "« simple » : l'adjectif suffit, même à une moyenne de vecteurs (relis les taux d'erreur affichés)": "A",
    "« négation » : « not » est un mot de la phrase, que la moyenne garde (relis les taux d'erreur affichés)": "B",
    "« bien que » : relis les taux d'erreur affichés, et le ✋ de §202.11": "D"})'''
