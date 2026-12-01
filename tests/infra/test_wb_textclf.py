"""wb.textclf: the reviews labelled by rules of part F of bonus B2, and its precomputed fine-tuning."""

import numpy as np
import pytest

from wb import textclf

pd = pytest.importorskip("pandas")


def test_sizes_balance_and_uniqueness():
    for split, n in textclf.SIZES.items():
        df = textclf.reviews(split)
        assert len(df) == n, f"expected {n} sentences in {split}, got {len(df)}"
        assert df.text.is_unique, f"expected every sentence of {split} once"
        assert (df.kind.value_counts() == n // 4).all(), f"expected {n // 4} sentences of each kind in {split}"
        assert 0.35 < df.label.mean() < 0.65, f"expected roughly balanced labels in {split}, got {df.label.mean():.2f}"


def test_frozen():
    assert textclf.review_rows("test") == textclf.review_rows("test"), "expected the same sentences at every call"
    assert textclf.review_rows("train")[0] == ("The room was wonderful.", 1, "simple"), \
        "expected the frozen first sentence of the training set (seed 2026)"


def test_test_adjectives_never_seen_in_training():
    train = " ".join(textclf.reviews("train").text)
    for word in textclf.POSITIVE["test"] + textclf.NEGATIVE["test"]:
        assert f" {word}" not in train, f"expected the test adjective {word!r} absent from the training set"


@pytest.mark.parametrize("kind,text,label", [
    ("simple", "The food was great.", 1),
    ("négation", "The food was not great.", 0),
    ("mais", "The food was great, but the service was awful.", 0),
    ("bien que", "The service was awful, although the food was great.", 0),
])
def test_rules(kind, text, label):
    row = textclf._sentence(kind, label, ("food", "service"), "great", "awful")
    assert row == text, f"expected the {kind} pattern to give {text!r} for label {label}, got {row!r}"


def test_rule_holds_on_every_sentence():
    pos = set(textclf.POSITIVE["train"] + textclf.POSITIVE["test"])
    for text, label, kind in textclf.review_rows("train") + textclf.review_rows("test"):
        words = text.rstrip(".").replace(",", "").split()
        adjectives = [w for w in words if w in pos or w in set(textclf.NEGATIVE["train"] + textclf.NEGATIVE["test"])]
        main = {"simple": adjectives[0], "négation": adjectives[0], "mais": adjectives[-1],
                "bien que": adjectives[0]}[kind]
        expected = int(main in pos) if kind != "négation" else int(main not in pos)
        assert label == expected, f"expected label {expected} for {text!r} ({kind}), got {label}"


def test_bad_split():
    with pytest.raises(ValueError, match="split"):
        textclf.review_rows("val")


def test_reference_finetune_file():
    ref = textclf.reference_finetune()
    test = textclf.reviews("test")
    assert ref["pred"].shape == (400,), f"expected 400 predictions, got {ref['pred'].shape}"
    assert ref["labels"] == test.label.tolist(), "expected the labels of the precomputed run to be those of the test"
    assert len(ref["frames"]) == ref["recipe"]["epochs"] + 1, "expected one frame per epoch, plus the start"
    acc = float(np.mean(ref["pred"] == test.label.to_numpy()))
    assert abs(acc - ref["accuracy_by_epoch"][-1]) < 1e-4, f"expected the stored accuracy, got {acc}"


def test_eval_stats_falls_back_to_the_reference(capsys):
    class NoB9:
        @property
        def eval_stats(self):
            raise NotImplementedError("bootstrap_ci")

    stats = textclf.eval_stats(NoB9())
    assert "référence" in capsys.readouterr().out, "expected an ℹ️ line that says the reference is used"
    y = np.array([0, 1, 1, 0])
    assert stats.bootstrap_ci(lambda a, b: float(np.mean(a == b)), y, y, n_boot=10, seed=0) == (1.0, 1.0, 1.0)
