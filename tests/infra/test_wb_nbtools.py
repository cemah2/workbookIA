"""Tests of wb.nbtools: the tools of the check cells, on the scenarios met in chapters 12 to 20.

Each scenario is what a learner's code does wrong (a function that returns None, a tuple instead of an
array, a wrong shape, an exception, a cell run twice, code not written yet, an endless loop) and what the
check cell must print.
"""

import textwrap
from pathlib import Path

import numpy as np
import pytest

import wb
from wb.errors import MylearnMissingError
from wb.nbtools import (StopCheck, as_numpy, checked, filled, fitted, fr, letters_text, own_code, pair, print_answer,
                        refuses, returned, run_pytest_group, same, shape_text, verdict, written)

ROOT = Path(__file__).resolve().parents[2]


def out(capsys) -> str:
    return capsys.readouterr().out


# ---------------------------------------------------------------------------
# verdict, filled, fr, returned
# ---------------------------------------------------------------------------
def test_verdict_prints_one_line_and_returns_nothing(capsys):
    assert verdict("21.4", True, "bien", "mal") is None
    assert verdict("21.4", np.bool_(False), "bien", "mal") is None
    assert out(capsys) == "✅ Ex 21.4 : bien\n❌ Ex 21.4 : mal\n"


def test_filled_fr_and_returned(capsys):
    assert filled(1, "a", 0.0) and not filled(1, ...) and not filled(None)
    assert fr(0.12345) == "0,123" and fr(2, digits=1) == "2,0"
    assert returned("21.4", "f", 0) is True
    assert returned("21.4", "f", None) is False
    assert out(capsys) == "❌ Ex 21.4 : f renvoie None : as-tu oublié le return ?\n"


def test_the_module_is_reachable_from_wb():
    assert wb.nbtools.checked is checked


# ---------------------------------------------------------------------------
# checked and written
# ---------------------------------------------------------------------------
def run_checked(body, ex_id="21.4"):
    """Run body() inside checked(ex_id), then mark that the cell went on."""
    with checked(ex_id):
        body()
    print("suite")


def raise_(exc):
    def body():
        raise exc
    return body


def test_checked_code_not_written_yet_is_pending_and_the_cell_goes_on(capsys):
    run_checked(raise_(NotImplementedError("softmax_rows")))
    run_checked(raise_(MylearnMissingError("mylearn.nn.attention")))
    text = out(capsys)
    assert text.count("⏳ Ex 21.4 : pas encore fait") == 2 and text.count("suite") == 2
    assert "❌" not in text


def _load_file(path: Path, name: str):
    import importlib.util

    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_checked_names_the_file_and_chapter_of_an_earlier_function_not_written(tmp_path, capsys):
    """retrieval.py (B4) calls cosine_similarity_matrix of embeddings.py (B2), still a stub: the ⏳ names that file and
    its chapter (MANIFEST.json), not the function of the exercise."""
    package = tmp_path / "mylearn"
    package.mkdir()
    (package / "embeddings.py").write_text(textwrap.dedent('''
        def cosine_similarity_matrix(A, B):
            raise NotImplementedError("cosine_similarity_matrix() is not implemented yet")
    '''))
    embeddings = _load_file(package / "embeddings.py", "wb_test_embeddings")
    (package / "retrieval.py").write_text("def cosine_top_k(q, D, k=5):\n    return cosine_similarity_matrix([q], D)\n")
    retrieval = _load_file(package / "retrieval.py", "wb_test_retrieval")
    retrieval.cosine_similarity_matrix = embeddings.cosine_similarity_matrix
    with checked("B4.18"):
        retrieval.cosine_top_k([1.0], [[1.0]])
    with checked("B4.18"):                               # the function of the exercise itself: the usual ⏳
        embeddings.cosine_similarity_matrix([[1.0]], [[1.0]])
    lines = out(capsys).splitlines()
    assert lines[0] == ("⏳ Ex B4.18 : pas encore fait : cosine_similarity_matrix() (mylearn/embeddings.py, ch. B2), "
                        "qu'appelle ton code, n'est pas encore écrite.")
    assert lines[1] == "⏳ Ex B4.18 : pas encore fait (cosine_similarity_matrix() is not implemented yet)."


def test_checked_an_exception_of_the_learner_becomes_one_line(capsys):
    run_checked(raise_(IndexError("index 3 is out of bounds for axis 0 with size 3")))
    assert out(capsys) == ("❌ Ex 21.4 : ton code lève IndexError : index 3 is out of bounds for axis 0 with size 3"
                           " (voir annexes/erreurs_frequentes.md#python-et-numpy)\nsuite\n")


def test_checked_an_attribute_read_on_none_hints_at_the_return(capsys):
    """Scenario 18.26: `__add__` without return, then `.backward()` on its result."""
    run_checked(raise_(AttributeError("'NoneType' object has no attribute 'backward'")))
    text = out(capsys)
    assert text.startswith("❌ Ex 21.4 : ton code lève AttributeError : 'NoneType' object has no attribute 'backward'")
    assert "oublie-t-elle son return ?" in text and text.endswith("suite\n")


def test_checked_a_type_error_on_none_gets_the_message_of_wb_attempt(capsys):
    def body():
        a, b = None                                          # a function without return, then unpacked
    run_checked(body)
    text = out(capsys)
    assert "❌ Ex 21.4 : une valeur vaut None" in text and "oublié son `return`" in text and "suite" in text


def test_checked_a_tensor_given_to_numpy_is_not_a_forgotten_return(capsys):
    """Scenario 25.28: reparameterize returns a tensor, then np.mean(...) on it (audit P5 V-VI, A10 14)."""
    torch = pytest.importorskip("torch")
    run_checked(lambda: np.mean(torch.ones(3)))
    text = out(capsys)
    assert text.startswith("❌ Ex 21.4 : ton code lève TypeError : mean() received an invalid combination")
    assert "un tenseur PyTorch" in text and "return" not in text and text.endswith("suite\n")


def test_checked_torch_load_of_a_safetensors_file_points_to_load_file(tmp_path, capsys):
    """Scenario B7.13 (session 76, V4): torch.load on a .safetensors file; PyTorch advises weights_only=False, which
    is not repeated, and following it gives a cryptic "invalid load key": both point to safetensors' load_file."""
    torch = pytest.importorskip("torch")
    safetensors_torch = pytest.importorskip("safetensors.torch")
    path = tmp_path / "w.safetensors"
    safetensors_torch.save_file({"a": torch.ones(3)}, str(path))
    run_checked(lambda: torch.load(path))
    text = out(capsys)
    assert text.startswith("❌ Ex 21.4 : ton code lève UnpicklingError : Weights only load failed ; ")
    assert "safetensors.torch.load_file" in text and "will likely succeed" not in text and text.endswith("suite\n")
    run_checked(lambda: torch.load(path, weights_only=False))
    text = out(capsys)
    assert "invalid load key" in text and "safetensors.torch.load_file" in text


def test_checked_never_prints_an_empty_message(capsys):
    """Scenario 24.18: scikit-learn's message starts with a new line (audit P5 V-VI, A10 18)."""
    run_checked(raise_(ValueError("\nAll the 12 fits failed.\nIt is very likely that your model is misconfigured.")))
    run_checked(raise_(RuntimeError()))
    lines = out(capsys).splitlines()
    assert lines[0] == "❌ Ex 21.4 : ton code lève ValueError : All the 12 fits failed."
    assert "❌ Ex 21.4 : ton code lève RuntimeError : (sans message)" in lines


def test_checked_stops_quietly_on_stopcheck(capsys):
    def body():
        print("❌ Ex 21.4 : la raison")
        raise StopCheck
    run_checked(body)
    assert out(capsys) == "❌ Ex 21.4 : la raison\nsuite\n"


def test_checked_lets_an_unrelated_import_error_through():
    with pytest.raises(ImportError):
        with checked("21.4"):
            import a_module_that_does_not_exist_anywhere  # noqa: F401


def test_a_check_cell_run_twice_prints_the_same_lines(capsys):
    """Nothing is remembered between two runs of a cell."""
    def cell():
        with checked("21.4"):
            same("21.4", "f(x)", np.array([1.0, 2.0]), [1.0, 3.0])
            raise ValueError("boom")
        print("fin")
    cell()
    first = out(capsys)
    cell()
    assert out(capsys) == first and first.count("❌") == 2


def test_written():
    def ok():
        return 1
    assert written(ok)
    assert not written(raise_(NotImplementedError()))
    assert not written(raise_(MylearnMissingError("mylearn.x")))
    assert not written(raise_(ImportError("no module mylearn.x")))
    assert written(raise_(ValueError("a bug: the tests will say which")))


# ---------------------------------------------------------------------------
# same, as_numpy
# ---------------------------------------------------------------------------
def test_same_agreeing_values(capsys):
    assert same("21.4", "f(x)", [1.0, 2.0 + 1e-13], np.array([1.0, 2.0])) is True
    assert same("21.4", "g(x)", np.full((4, 6), np.nan), np.full((4, 6), np.nan)) is True
    text = out(capsys)
    assert "✅ Ex 21.4 : f(x) : [1.0, 2.0], comme attendu." in text
    assert "✅ Ex 21.4 : g(x) : un tableau (4, 6), comme attendu." in text


def test_same_a_function_that_returns_none(capsys):
    assert same("21.4", "softmax_rows", None, np.ones(3)) is False
    assert out(capsys) == "❌ Ex 21.4 : softmax_rows renvoie None : as-tu oublié le return ?\n"


def test_same_not_an_array_of_numbers(capsys):
    assert same("21.4", "f", {"a": 1}, np.ones(3)) is False
    assert same("21.4", "f", [np.ones(2), np.ones(3)], np.ones(3)) is False     # ragged
    text = out(capsys)
    assert "attendu un tableau de nombres, reçu un objet dict." in text
    assert "reçu un objet list." in text


def test_same_a_tuple_instead_of_an_array(capsys):
    """`return out, cache` where only out was expected: the message names the tuple."""
    got = (np.ones((2, 3)), np.zeros((2, 3)))
    assert same("21.4", "f(x)", got, np.ones((2, 3))) is False
    assert out(capsys) == ("❌ Ex 21.4 : f(x) : attendu la forme (2, 3), reçu un tuple de 2 valeurs "
                           "(de forme (2, 2, 3) une fois converti).\n")


def test_same_a_wrong_shape(capsys):
    assert same("21.4", "f(x)", np.ones((3, 2)), np.ones((2, 3))) is False
    assert out(capsys) == "❌ Ex 21.4 : f(x) : attendu la forme (2, 3), reçu la forme (3, 2).\n"


def test_same_small_arrays_show_both_values(capsys):
    assert same("21.4", "f(x)", [0.5, 0.25], [0.5, 0.5]) is False
    assert out(capsys) == "❌ Ex 21.4 : f(x) : attendu [0.5, 0.5], reçu [0.5, 0.25].\n"


def test_same_large_arrays_show_the_first_difference():
    """Scenario 17.15: a softmax over axis 0 instead of axis 1."""
    z = np.arange(24.0).reshape(4, 6) / 10
    want = np.exp(z) / np.exp(z).sum(axis=1, keepdims=True)
    got = np.exp(z) / np.exp(z).sum(axis=0, keepdims=True)
    import contextlib
    import io
    buffer = io.StringIO()
    with contextlib.redirect_stdout(buffer):
        assert same("17.15", "softmax(z)", got, want) is False
    text = buffer.getvalue()
    assert text.startswith("❌ Ex 17.15 : softmax(z) : première différence à l'indice (0, 0) : attendu ")
    assert f"attendu {want[0, 0]:.8g}, reçu {got[0, 0]:.8g}" in text
    assert f"plus grand écart {np.abs(got - want).max():.3g}" in text


def test_same_large_vector_with_infinite_values(capsys):
    got = np.zeros(10)
    got[3] = np.inf
    assert same("21.4", "f", got, np.zeros(10)) is False
    text = out(capsys)
    assert "première différence à l'indice 3 : attendu 0, reçu inf (plus grand écart inf)." in text
    got[3] = np.nan
    assert same("21.4", "f", got, np.zeros(10)) is False
    assert out(capsys).endswith("première différence à l'indice 3 : attendu 0, reçu nan.\n")


def test_same_and_as_numpy_read_a_tensor():
    torch = pytest.importorskip("torch")
    t = torch.tensor([[1.0, 2.0]], requires_grad=True) * 2
    assert as_numpy(t).dtype == np.float64 and as_numpy(t).tolist() == [[2.0, 4.0]]
    assert same("20.4", "t", t, np.array([[2.0, 4.0]]))
    assert as_numpy(None) is None and as_numpy("abc") is None


def test_same_and_as_numpy_read_a_list_of_tensors(capsys):
    """Scenario: `return [h, c]` with tensors that require grad (audit P5 V-VI, A10 10)."""
    torch = pytest.importorskip("torch")
    t = torch.ones(2, requires_grad=True)
    assert as_numpy([t * 1, t * 2]).tolist() == [[1.0, 1.0], [2.0, 2.0]]
    assert as_numpy((t * 3, [4.0, 5.0])).tolist() == [[3.0, 3.0], [4.0, 5.0]]
    run_checked(lambda: same("21.4", "f", [t * 1, t * 2], np.ones((2, 2))))
    text = out(capsys)
    assert text.startswith("❌ Ex 21.4 : f : attendu [[1.0, 1.0], [1.0, 1.0]], reçu [[1.0, 1.0], [2.0, 2.0]].")
    assert "lève" not in text


def test_as_numpy_refuses_complex_numbers(capsys):
    assert as_numpy(np.array([1 + 2j, 3.0])) is None and as_numpy([1j]) is None
    assert same("21.4", "fft", np.array([1.0 + 0j, 2.0 + 1j]), [1.0, 2.0]) is False
    assert "attendu un tableau de nombres, reçu un objet ndarray" in out(capsys)


@pytest.mark.parametrize("make", ["numpy", "torch"])
def test_same_says_when_a_float32_result_is_right_to_single_precision(capsys, make):
    """Scenario 21.15: conv2d computed in float32, values that print like the expected ones (A10 11)."""
    want = np.array([-11.850715, 0.25, 3.0])
    if make == "torch":
        torch = pytest.importorskip("torch")
        got = torch.tensor(want, dtype=torch.float32)
    else:
        got = want.astype(np.float32)
    assert same("21.15", "conv2d", got, want) is False
    text = out(capsys)
    assert "ton résultat est en float32, la précision attendue est celle du float64" in text
    assert same("21.15", "conv2d", np.float32([1.0, 2.0]), [1.0, 2.5]) is False      # really wrong: no hint
    assert "float32" not in out(capsys)


# ---------------------------------------------------------------------------
# pair, refuses, fitted, shape_text, print_answer
# ---------------------------------------------------------------------------
def test_pair_unpacks_a_good_result():
    out_, mask = pair("20.16", "dropout_forward", (np.ones(2), np.zeros(2)))
    assert out_.tolist() == [1.0, 1.0] and mask.tolist() == [0.0, 0.0]
    loss, grad = pair("18.12", "mse_loss", [np.float32(0.5), np.ones(2)], names=("loss", "grad"), floats=("loss",))
    assert type(loss) is float and loss == 0.5


def test_pair_an_array_of_two_rows_is_not_unpacked(capsys):
    """Scenario 20.16: dropout_forward returns only out, of shape (2, 4)."""
    run_checked(lambda: pair("20.16", "dropout_forward", np.ones((2, 4))), ex_id="20.16")
    assert out(capsys) == ("❌ Ex 20.16 : dropout_forward doit rendre le couple (out, mask), reçu un ndarray de "
                           "forme (2, 4).\nsuite\n")


@pytest.mark.parametrize("result, names, expected", [
    (None, ("out", "mask"), "dropout_forward renvoie None : as-tu oublié le return ?"),
    ((1, 2), ("dx", "dgamma", "dbeta"), "doit rendre le triplet (dx, dgamma, dbeta), reçu un tuple de 2 valeurs."),
    (0.5, ("loss", "grad"), "doit rendre le couple (loss, grad), reçu un float."),
], ids=["none", "two-values-for-a-triplet", "a-float-for-a-couple"])
def test_pair_wrong_results_stop_the_check(capsys, result, names, expected):
    with pytest.raises(StopCheck):
        pair("20.16", "dropout_forward", result, names=names)
    assert expected in out(capsys)


def test_pair_a_loss_that_is_not_a_float(capsys):
    with pytest.raises(StopCheck):
        pair("18.12", "mse_loss", (np.array([0.5]), np.ones(2)), names=("loss", "grad"), floats=("loss",))
    assert out(capsys) == ("❌ Ex 18.12 : mse_loss : loss doit être un float Python, reçu ndarray "
                           "(convertis avec float(...)).\n")


# ---------------------------------------------------------------------------
# own_code: the learner's code must not hand back the reference
# ---------------------------------------------------------------------------
def _reference_answer(x):
    return 2 * x


class _ReferenceAgent:
    def act(self, x):
        return x + 1


def test_own_code_stops_on_a_reference_called_under_any_name(capsys):
    """Scenarios B8.13, B8.17, B8.20 (session 78): the learner's function returns what the reference computes, by
    its name, an alias, a stored function or a method; a broad except of the learner does not hide it."""
    alias = _reference_answer
    table = {"f": _reference_answer}

    def by_alias(x):
        return alias(x)

    def by_table(x):
        return table["f"](x)

    def by_method(x):
        return _ReferenceAgent().act(x)

    def swallowing(x):
        try:
            return _reference_answer(x)
        except Exception:                 # noqa: BLE001 - a broad except of the learner
            return 0

    refs = {"wbr.answer": _reference_answer, "wbr.Agent": _ReferenceAgent}
    for learner in (by_alias, by_table, by_method, swallowing):
        with checked("B8.13"):
            with own_code("B8.13", "train_13", refs):
                learner(3)
            print("not reached")
        print("suite")
        text = out(capsys)
        assert text.startswith("❌ Ex B8.13 : train_13 appelle wbr.") and "not reached" not in text, learner.__name__
        assert text.endswith("suite\n") and "la référence" in text
    assert _reference_answer(3) == 6, "the watch ends with the block"


def test_own_code_lets_the_learners_own_code_and_its_errors_through(capsys):
    def mine(x):
        return 3 * x

    with checked("B8.13"):
        with own_code("B8.13", "train_13", {"wbr.answer": _reference_answer}):
            value = mine(2)
        print(f"value {value}")
    assert out(capsys) == "value 6\n"
    run_checked(lambda: own_code_raising(), ex_id="B8.13")
    assert out(capsys) == ("❌ Ex B8.13 : ton code lève ZeroDivisionError : division by zero "
                           "(voir annexes/erreurs_frequentes.md#python-et-numpy)\nsuite\n")
    with pytest.raises(NotImplementedError):          # code not written yet goes up (checked prints ⏳)
        with own_code("B8.13", "train_13", {"wbr.answer": _reference_answer}):
            raise NotImplementedError("train_13")
    assert _reference_answer(1) == 2


def own_code_raising():
    with own_code("B8.13", "train_13", {"wbr.answer": _reference_answer}):
        return 1 / 0


def test_refuses(capsys):
    def bad_p():
        raise ValueError("p must be in [0, 1), got 1.5")
    def other():
        raise TypeError("unsupported operand")
    assert refuses("20.16", "p = 1,5", bad_p) is True
    assert refuses("20.16", "p = 1,5", lambda: None) is False
    assert refuses("20.16", "p = 1,5", other) is False
    text = out(capsys)
    assert "✅ Ex 20.16 : p = 1,5 : ValueError levée (p must be in [0, 1), got 1.5)." in text
    assert "❌ Ex 20.16 : p = 1,5 : attendu ValueError, mais rien n'a été levé." in text
    assert "❌ Ex 20.16 : p = 1,5 : attendu ValueError, reçu TypeError : unsupported operand" in text
    with pytest.raises(NotImplementedError):
        refuses("20.16", "p", raise_(NotImplementedError()))
    with pytest.raises(NotImplementedError):         # a stub is not "the RuntimeError we expected" (A10 19)
        refuses("20.16", "p", raise_(NotImplementedError()), error=RuntimeError)
    with pytest.raises(MylearnMissingError):         # nor "the AttributeError we expected"
        refuses("20.16", "p", raise_(MylearnMissingError("mylearn.x")), error=AttributeError)
    run_checked(lambda: refuses("20.16", "p", raise_(NotImplementedError()), error=RuntimeError), ex_id="20.16")
    assert out(capsys) == "⏳ Ex 20.16 : pas encore fait.\nsuite\n"


def test_fitted_survives_a_fit_without_return_self():
    class NoReturn:
        def fit(self, X, y=None, sample_weight=None):
            self.seen_ = (len(X), y is not None, sample_weight)
    model = NoReturn()
    assert fitted(model, [1, 2, 3]) is model and model.seen_ == (3, False, None)
    assert fitted(model, [1, 2], [0, 1], sample_weight=[1, 1]).seen_ == (2, True, [1, 1])


@pytest.mark.parametrize("value, expected", [
    ("[2, 3]", "(2, 3)"), ("2, 3", "(2, 3)"), ("torch.Size([2, 3])", "(2, 3)"), ((2, 3), "(2, 3)"),
    ([np.int64(4)], "(4,)"), ("(5,)", "(5,)"), ("deux", "deux"), ((2.0, 3), (2.0, 3)), ((True,), (True,)),
    ("8 x 16 x 28", "(8, 16, 28)"), ("8×16", "(8, 16)"), ("(2; 3)", "(2, 3)"), ("2 3", "(2, 3)"),
    (np.array([4, 7]), "(4, 7)"), ("erreur", "erreur"), ("2.5, 3", "2.5, 3"),
], ids=["list-text", "bare-text", "torch-size-text", "tuple", "numpy-int", "one-dim", "word", "float", "bool",
        "times-x", "times-sign", "semicolon", "spaces", "numpy-array", "error-word", "decimal-text"])
def test_shape_text(value, expected):
    assert shape_text(value) == expected


@pytest.mark.parametrize("value, sort, expected", [
    ("ACE", False, "ACE"), ("a, c et e", False, "ACE"), ("(D) (B)", False, "DB"), ("(D) (B)", True, "BD"),
    (["F", "b"], True, "BF"), ("I ou F", False, "IF"), (..., False, ...), (None, True, None),
], ids=["plain", "words", "parentheses", "sorted", "list", "ou", "ellipsis", "none"])
def test_letters_text(value, sort, expected):
    assert letters_text(value, sort=sort) == expected


def test_shape_text_reads_a_torch_size():
    torch = pytest.importorskip("torch")
    assert shape_text(torch.zeros(2, 3).shape) == "(2, 3)"


def test_print_answer(capsys):
    print_answer("21.4", np.array([1 / 3, 2.0]))
    print_answer("21.5", ["a", "b"])
    print_answer("21.6", 0.5)
    assert out(capsys) == "21.4: [0.3333, 2.0]\n21.5: ['a', 'b']\n21.6: 0.5\n"


# ---------------------------------------------------------------------------
# run_pytest_group
# ---------------------------------------------------------------------------
GROUP_TESTS = '''
import os
import time
import pytest


@pytest.fixture
def broken():
    raise RuntimeError("fixture down")


def test_passes():
    assert os.environ["COLUMNS"] == "1000"


def test_value_is_wrong():
    assert 3 == 4, "expected 3 rows, got 4: " + "x" * 300 + " END"


def test_reads_an_attribute_on_none():
    None.transform


def test_fit_returns_self():
    assert False, "fit must return self"


def test_f_does_not_modify_its_input():
    assert False, "expected x unchanged by f"


def test_not_written():
    raise NotImplementedError("Ex 21.4 : softmax_rows")


def test_uses_a_broken_fixture(broken):
    pass


def test_slow():
    time.sleep(60)
'''

GROUP_CONFTEST = '''
import pytest


class _Pending:
    def __init__(self, text):
        self.text = text
        self.reprcrash = self

    @property
    def message(self):
        return self.text

    def toterminal(self, tw):
        tw.line(self.text)


@pytest.hookimpl(hookwrapper=True)
def pytest_runtest_makereport(item, call):
    outcome = yield
    report = outcome.get_result()
    if report.when == "call" and call.excinfo is not None and call.excinfo.errisinstance(NotImplementedError):
        report.longrepr = _Pending(f"⏳ pas encore implémenté : {call.excinfo.value}")
'''


@pytest.fixture
def group_root(tmp_path):
    """A tiny repository: tests/test_group.py and a conftest that marks NotImplementedError with ⏳ (as ours)."""
    (tmp_path / "tests").mkdir()
    (tmp_path / "tests" / "test_group.py").write_text(textwrap.dedent(GROUP_TESTS), encoding="utf-8")
    (tmp_path / "tests" / "conftest.py").write_text(textwrap.dedent(GROUP_CONFTEST), encoding="utf-8")
    return tmp_path


def test_run_pytest_group_prints_each_failure_on_two_lines(group_root, capsys):
    result = run_pytest_group("tests/test_group.py", "not slow", root=group_root)
    text = out(capsys)
    lines = text.splitlines()
    assert (result.passed, result.failed, result.errors, result.pending) == (1, 5, 1, 1)
    assert not result.ok
    assert "💡 un attribut est lu sur None" in lines[0]
    # the clearest failures first (an attribute on None, return self, an input modified), then the others,
    # the ⏳ at the end
    order = [line.split()[1] for line in lines if line[:1] in "❌⏳"]
    assert order == ["test_reads_an_attribute_on_none", "test_fit_returns_self", "test_f_does_not_modify_its_input",
                     "test_value_is_wrong", "test_uses_a_broken_fixture", "test_not_written"]
    i = lines.index("❌ test_value_is_wrong")
    assert lines[i + 1].startswith("   AssertionError: expected 3 rows, got 4: xxx") and lines[i + 1].endswith(" END")
    assert "❌ test_uses_a_broken_fixture (erreur hors du test : import, fixture…)" in lines
    i = lines.index("⏳ test_not_written")
    assert lines[i + 1] == "   pas encore implémenté : Ex 21.4 : softmax_rows"
    assert lines[-1].startswith("pytest: 5 failed, 1 passed, 1 deselected, 1 error")


def test_run_pytest_group_hides_what_exceeds_max_shown(group_root, capsys):
    run_pytest_group("tests/test_group.py", "not slow and not passes", root=group_root, max_shown=2)
    text = out(capsys)
    assert sum(line[:1] in "❌⏳" for line in text.splitlines()) == 2
    assert "   … et 4 autre(s) test(s) en échec, dont 1 pas encore écrit(s)" in text


def test_run_pytest_group_all_green(group_root, capsys):
    result = run_pytest_group(group_root / "tests" / "test_group.py", "passes", root=group_root)
    assert result.ok and result.passed == 1
    assert out(capsys).startswith("pytest: 1 passed, 7 deselected")


def test_run_pytest_group_stops_an_endless_loop(group_root, capsys):
    result = run_pytest_group("tests/test_group.py", "slow", root=group_root, timeout=3)
    assert result.timed_out and not result.ok
    assert out(capsys) == ("❌ les tests n'ont pas fini en 3 s : une boucle de ton code ne s'arrête-t-elle pas ?\n")


def test_run_pytest_group_shows_a_module_that_does_not_import(tmp_path, capsys):
    """The conftest stops pytest with one line (pytest.exit): that line, then a readable summary."""
    (tmp_path / "test_import.py").write_text(textwrap.dedent('''
        import pytest

        def test_a():
            pytest.exit("❌ mylearn/x.py ne s'importe pas : SyntaxError ligne 3.", returncode=1)
    '''), encoding="utf-8")
    run_pytest_group("test_import.py", root=tmp_path)
    lines = out(capsys).splitlines()
    assert lines[0] == "❌ mylearn/x.py ne s'importe pas : SyntaxError ligne 3."
    assert len(lines) == 2 and lines[1].startswith("pytest: ") and "!!!" not in lines[1]


def test_run_pytest_group_passes_env_and_args(tmp_path, capsys):
    """The tests of another project (chapter B7): its src/ through env, its own options through args."""
    (tmp_path / "src" / "pkg_b7").mkdir(parents=True)
    (tmp_path / "src" / "pkg_b7" / "__init__.py").write_text("VALUE = 3\n", encoding="utf-8")
    (tmp_path / "test_env.py").write_text(textwrap.dedent('''
        import pytest
        import pkg_b7

        def test_value():
            assert pkg_b7.VALUE == 3

        @pytest.mark.slow
        def test_long():
            pass
    '''), encoding="utf-8")
    result = run_pytest_group("test_env.py", root=tmp_path, env={"PYTHONPATH": str(tmp_path / "src")},
                              args=["-m", "not slow"])
    assert result.ok and result.passed == 1
    assert out(capsys).startswith("pytest: 1 passed, 1 deselected")


TIER_TESTS = '''
import pytest


@pytest.mark.core
def test_value_one():
    assert 1 == 1


@pytest.mark.core
def test_value_two():
    assert 2 == 2


@pytest.mark.robust
def test_refuses_a_bad_size():
    assert False, "expected ValueError for size 0"


@pytest.mark.robust
def test_does_not_modify_x():
    pass


def test_unmarked():
    pass
'''


def _tier_root(tmp_path, text=TIER_TESTS):
    (tmp_path / "test_tiers.py").write_text(textwrap.dedent(text), encoding="utf-8")
    (tmp_path / "pytest.ini").write_text("[pytest]\nmarkers =\n    core: heart\n    robust: edge cases\n",
                                         encoding="utf-8")
    return tmp_path


def test_run_pytest_group_tiers_core_then_robust(tmp_path, capsys):
    """A5-17: the heart first (it decides), then the optional robustness, one verdict line per tier."""
    result = run_pytest_group("test_tiers.py", root=_tier_root(tmp_path), tiers=("core", "robust"), ex_id="21.15",
                              what="ta convolution")
    lines = out(capsys).splitlines()
    assert result.ok and result.passed == 2
    assert result.tiers["robust"].passed == 1 and result.tiers["robust"].failed == 1
    assert lines[0] == "— cœur (obligatoire) —"
    assert "— robustesse (facultatif pour continuer) —" in lines
    assert "🔸 test_refuses_a_bad_size" in lines and not any(l.startswith("❌") for l in lines)   # VR V6
    assert lines[-2] == "✅ Ex 21.15 : cœur juste (2/2) pour ta convolution."
    assert lines[-1] == "🔸 Ex 21.15🌟 : robustesse 1/2, facultative pour continuer."


def test_run_pytest_group_tiers_wait_for_the_heart(group_root, capsys):
    """Nothing of the heart written yet (⏳ only): the optional tiers are not run, one line says they wait."""
    (group_root / "tests" / "test_group.py").write_text(textwrap.dedent('''
        import pytest

        @pytest.mark.core
        def test_core():
            raise NotImplementedError("f")

        @pytest.mark.robust
        def test_robust():
            raise NotImplementedError("f")
    '''), encoding="utf-8")
    (group_root / "pytest.ini").write_text("[pytest]\nmarkers =\n    core: c\n    robust: r\n", encoding="utf-8")
    result = run_pytest_group("tests/test_group.py", root=group_root, tiers=("core", "robust"), ex_id="21.14",
                              what="ta fonction")
    lines = out(capsys).splitlines()
    assert list(result.tiers) == ["core"] and result.pending == 1
    assert "⏳ robustesse : après le cœur." in lines
    assert lines[-1] == "⏳ Ex 21.14 : cœur : les tests attendent ta fonction."


def test_run_pytest_group_tiers_not_written_and_without_id(tmp_path, capsys):
    text = TIER_TESTS.replace("assert 1 == 1", "raise NotImplementedError('f')").replace("assert 2 == 2", "assert 2 == 3")
    run_pytest_group("test_tiers.py", root=_tier_root(tmp_path, text), tiers=("core", "robust"))
    lines = out(capsys).splitlines()
    assert lines[-2] == "❌ cœur 0/2 : corrige d'abord ces tests-là."
    assert lines[-1] == "🔸 robustesse 1/2, facultative pour continuer."


@pytest.mark.parametrize("test_file, error", [
    ("tests", ValueError), ("tests/", ValueError), ("tests/conftest.py", ValueError),
    ("tests/test_missing.py", FileNotFoundError),
], ids=["folder", "folder-slash", "not-a-test-file", "missing-file"])
def test_run_pytest_group_needs_one_explicit_test_file(group_root, test_file, error):
    with pytest.raises(error):
        run_pytest_group(test_file, root=group_root)


def test_run_pytest_group_refuses_an_unknown_impl(group_root):
    with pytest.raises(ValueError, match="impl"):
        run_pytest_group("tests/test_group.py", impl="mine", root=group_root)


def test_run_pytest_group_on_the_stubs_and_the_reference(capsys):
    """The real conftest: the empty skeletons are ⏳ (never ❌), the reference is green."""
    keyword = "test_dropout_forward_docstring_example"
    stubs = run_pytest_group("tests/test_ch20_regularization.py", keyword, impl="stubs", root=ROOT)
    text = out(capsys)
    assert stubs.failed == stubs.pending == 1 and "❌" not in text
    assert text.splitlines()[0] == "⏳ test_dropout_forward_docstring_example"
    assert text.splitlines()[1].startswith("   pas encore implémenté : ")
    ref = run_pytest_group("tests/test_ch20_regularization.py", keyword, impl="ref", root=ROOT)
    assert ref.ok and out(capsys).startswith("pytest: 1 passed")


# ---------------------------------------------------------------------------
# Feedback of the experiments (V1c): predicted, challenge_report, diagnose_steps
# ---------------------------------------------------------------------------
from wb.nbtools import StepDiagnosis, challenge_report, diagnose_steps, predicted  # noqa: E402


def test_predicted_tells_what_was_measured(capsys, monkeypatch):
    monkeypatch.setenv("WB_CHECKS_LOG", "0")
    thresholds = lambda v: "A" if v < 10 else "B" if v < 50 else "C" if v < 500 else "D"   # noqa: E731
    result = predicted("19.14a", "B", 309, thresholds)                     # the recorded answer is C
    text = out(capsys)
    assert not result.passed
    assert "❌ Ex 19.14a : tu as prédit B ; mesuré : 309, soit C." in text
    assert "Piste" in text                                                  # the hint of wb.check follows
    assert predicted("19.14a", "C", 309, "C").passed
    text = out(capsys)
    assert text.startswith("✅ Ex 19.14a") and "(mesuré : 309)" in text and "soit" not in text   # never the option
    predicted("19.14b", False, True)                                        # a boolean prediction
    text = out(capsys)
    assert "tu as prédit faux ; mesuré : vrai." in text and "soit" not in text
    assert "relis l'énoncé" not in text                                     # nothing in a statement gives a prediction
    predicted("19.14a", ..., 309)
    assert out(capsys).startswith("⏳ Ex 19.14a : pas encore fait")
    predicted("19.14a", "B", 0.0003, unit="%")
    assert "mesuré : 0,03 %" in out(capsys)
    predicted("99.99", "B", 1)
    assert out(capsys).startswith("❓ Ex 99.99")


def test_predicted_without_hint_does_not_say_read_the_statement_again(capsys, monkeypatch):
    """V2, apprenant simulé (6.14 b, 6.25 b) : a boolean 🔮 without recorded hint said « relis l'énoncé »."""
    from wb import checker as C

    monkeypatch.setenv("WB_CHECKS_LOG", "0")
    C.record("99.97", True)                             # an id absent from answers.json, no mistakes
    try:
        predicted("99.97", False, True)
    finally:
        C.RECORDED.pop("99.97", None)
    text = out(capsys)
    assert "tu as prédit faux ; mesuré : vrai." in text and "relis l'énoncé" not in text and "📝" in text


def test_predicted_names_an_empty_prediction(capsys, monkeypatch):
    """V4 (ch. 13 → 14): an empty string (« aucune lettre ») was printed « tu as prédit  ; »."""
    from wb import checker as C

    monkeypatch.setenv("WB_CHECKS_LOG", "0")
    C.record("99.96", "DE", ordered=False)
    try:
        predicted("99.96", "", "DE")
    finally:
        C.RECORDED.pop("99.96", None)
    text = out(capsys)
    assert "tu as prédit « » (aucune lettre) ; mesuré : DE." in text, text
    assert "prédit  ;" not in text


def test_predicted_counts_one_attempt_per_call(capsys, monkeypatch, tmp_path):
    """A wrong prediction is one ❌ in the learner's log, not two (the hint « Deux ❌ de suite » comes at the second
    call, as with ``wb.check``); session 80, V2 (found by the simulated learner of 0A.29)."""
    log = tmp_path / "checks.jsonl"
    monkeypatch.setenv("WB_CHECKS_LOG", str(log))
    predicted("19.14a", "B", 309, "C")
    first = out(capsys)
    assert "❌ Ex 19.14a" in first and "Deux ❌" not in first, first
    assert sum(1 for line in log.read_text(encoding="utf-8").splitlines() if '"19.14a"' in line) == 1
    predicted("19.14a", "B", 309, "C")
    assert "Deux ❌ de suite" in out(capsys)


def test_challenge_report_diagnoses_a_failed_challenge(capsys, monkeypatch):
    monkeypatch.setenv("WB_CHECKS_LOG", "0")
    ok = challenge_report("21.32", "accuracy de validation", 0.874, 0.90, unit="%", train=0.99, val=0.874,
                          params={"conv1": 1_234, "fc1": 1_180_160, "fc2": 5_000}, seconds_per_epoch=38,
                          budget_seconds=180, hints=["un pooling moyen global", (False, "jamais imprimé"),
                                                     (lambda: True, "une epoch de plus ne suffira pas")],
                          see="21.23, 21.26")
    text = out(capsys)
    assert ok is False
    lines = text.splitlines()
    assert lines[0] == "❌ Ex 21.32 : accuracy de validation 87,4 %, objectif ≥ 90 % (écart 2,6 points). Bilan :"
    assert "train / validation : 99 % / 87,4 % : le modèle apprend par cœur" in text
    assert "99 % dans « fc1 » (1 180 160 sur 1 186 394) : la couche qui pèse le plus." in text
    assert "pooling moyen global si" not in text                 # VL V7: no architecture advice by default
    assert "38,0 s / epoch : tu n'as droit qu'à 4 epoch(s) dans le budget de 3 min" in text
    assert "piste : un pooling moyen global" in text and "une epoch de plus" in text and "jamais imprimé" not in text
    assert "revois Ex 21.23, 21.26" in text
    assert challenge_report("21.32", "accuracy de validation", 0.91, 0.90, unit="%") is True
    assert out(capsys) == "✅ Ex 21.32 : accuracy de validation 91 % ≥ 90 % : objectif atteint.\n"
    challenge_report("22.29", "RMSE", 31.2, 25.0, higher_is_better=False, train=30.5, val=31.2)
    text = out(capsys)
    assert "RMSE 31,200, objectif ≤ 25,000 (écart 6,200)" in text
    assert "il n'apprend pas assez" in text                                 # no gap train / val: underfitting
    challenge_report("16.24", "accuracy", 84.0, 90.0, train=85.0, val=84.0)  # percentages given as such
    assert "il n'apprend pas assez" in out(capsys)
    # V4, 13.36: a training score already perfect is variance, and a SVM gets its own advice (no epochs)
    challenge_report("13.36", "accuracy de test", 0.958, 0.96, unit="%", train=1.0, val=0.958,
                     advice_overfit="baisse γ ou C", advice_underfit="plus de composantes")
    text = out(capsys)
    assert "l'entraînement est déjà parfait, l'écart vient de la variance ; baisse γ ou C." in text
    assert "n'apprend pas assez" not in text and "epochs" not in text
    # VR V6 (24.31): a small model that lacks capacity is never told to shrink its biggest layer
    challenge_report("24.31", "accuracy de validation", 0.2248, 0.70, unit="%", train=0.2266, val=0.2248,
                     params={"3 Conv2d": 4_640, "7 Linear": 778})
    text = out(capsys)
    assert "il n'apprend pas assez" in text and "ne réduis aucune couche" in text
    assert "(écart 47,52 points)" in text                                # VR V7: a gap of percentages is in points
    assert "plus étroite" not in text and "pooling moyen global" not in text
    challenge_report("B3.30", "loss", 2.43, 1.76, higher_is_better=False, params={"table": 7744},
                     params_hint="une couche dense plus étroite")
    text = out(capsys)
    assert "100 % dans « table » (7 744 sur 7 744) : la couche qui pèse le plus ; une couche dense plus étroite." in text


def test_untouched_answers_pending_while_the_given_function_is_unchanged(capsys, monkeypatch):
    from wb.nbtools import source_digest, untouched

    monkeypatch.setenv("WB_CHECKS_LOG", "0")
    digest = source_digest(_descent)
    assert digest is not None and len(digest) == 64
    assert untouched("14.23", _descent, digest, "_descent") is True
    assert out(capsys).startswith("⏳ Ex 14.23 : pas encore corrigé (_descent est encore la version donnée)")
    assert untouched("14.23", _descent, "0" * 64, "_descent") is False and out(capsys) == ""
    assert untouched("14.23", len, digest, "len") is False      # a builtin has no source: the check runs


def _descent(x0, lr, n, k=1.0, sign=-1, momentum=None, keep_buffer=True):
    x, v, out_ = np.array(x0, float), np.zeros(2), []
    for _ in range(n):
        g = x.copy()                                                        # L = ‖x‖² / 2
        if momentum is None:
            x = x + sign * lr * k * g
        else:
            v = (momentum * v if keep_buffer else 0.0) + g
            x = x - lr * v
        out_.append(x.copy())
    return out_


X0 = [1.0, -2.0]


def test_diagnose_steps_names_the_first_step_the_gap_and_the_cause(capsys, monkeypatch):
    monkeypatch.setenv("WB_CHECKS_LOG", "0")
    ref = _descent(X0, 0.1, 6)
    d = diagnose_steps(ref, _descent(X0, 0.1, 6))
    assert isinstance(d, StepDiagnosis) and d.ok and bool(d) and d.pattern == "ok" and d.first_bad is None
    d = diagnose_steps(ref, _descent(X0, 0.1, 6, k=2.0), start=X0)
    assert d.pattern == "constant_factor" and d.first_bad == 0 and d.factor == pytest.approx(2.0)
    assert "2,000 fois celle de la référence" in d.message
    d = diagnose_steps(ref, _descent(X0, 0.1, 6, k=0.1), start=X0, beta1=0.9)
    assert d.pattern == "constant_factor" and "correction de biais" in d.message
    d = diagnose_steps(ref, _descent(X0, 0.1, 6, sign=+1), start=X0)
    assert d.pattern == "sign" and "ajouté au lieu d'être retranché" in d.message
    d = diagnose_steps(ref, _descent(X0, 0.1, 6, k=2.0))                   # without start: the first step is wrong
    assert d.pattern == "first_step" and d.first_bad == 0 and d.rel_gap == pytest.approx(1 / 9, rel=1e-6)
    d = diagnose_steps(ref, [r * (1 + 1e-5) for r in ref])                   # above rtol, far below 1e-4
    assert d.pattern == "tiny" and "eps" in d.message
    with_momentum = _descent(X0, 0.1, 6, momentum=0.9)
    d = diagnose_steps(with_momentum, _descent(X0, 0.1, 6, momentum=0.9, keep_buffer=False), ex_id="19.16")
    assert d.pattern == "buffer" and d.first_bad == 1
    assert out(capsys).startswith("❌ Ex 19.16 : ton optimiseur s'écarte de la référence : le premier pas est juste, "
                                  "l'écart apparaît au pas 2")
    d = diagnose_steps(ref, ref[:4] + [ref[4] * 3, ref[5]], names=[f"epoch {i}" for i in range(1, 7)])
    assert d.pattern == "later" and d.first_bad == 4 and "epoch 5" in d.message
    d = diagnose_steps(ref, ref[:3])
    assert d.pattern == "later" and not d.ok and "fournit 3 au lieu de 6" in d.message
    d = diagnose_steps(ref, [np.zeros(3)] + ref[1:])
    assert d.pattern == "first_step" and "forme (3,)" in d.message
    diagnose_steps(ref, ref, ex_id="19.17")
    assert out(capsys) == "✅ Ex 19.17 : les 6 pas coïncident avec la référence.\n"
    with pytest.raises(ValueError, match="at least one step"):
        diagnose_steps([], [])
    with pytest.raises(ValueError, match="forgotten return"):
        diagnose_steps(ref, [None] * 6)


def test_predicted_rounds_a_share_and_says_prediction_missed(capsys, monkeypatch):
    """VL V3 (8.17 b, 7.16): « mesuré : 48,67 % » read badly, and a missed 🔮 said « Erreur classique »."""
    from wb import checker as C

    monkeypatch.setenv("WB_CHECKS_LOG", "0")
    C.record("99.96", 0.5, decimals=2, mistakes={"le hasard pur donne une chance sur deux": 0.3})
    try:
        predicted("99.96", 0.5, 0.4867, unit="%")
        assert "(mesuré : 49 %)" in out(capsys)
        predicted("99.96", 0.3, 0.087, unit="%")
        text = out(capsys)
        assert "mesuré : 8,7 %" in text and "Prédiction ratée. Piste :" in text and "Erreur classique" not in text
    finally:
        C.RECORDED.pop("99.96", None)


def test_predicted_does_not_repeat_the_prediction(capsys, monkeypatch):
    """VR V7 (B8): « tu as prédit 0 ; … Prédiction ratée (tu as prédit « 0 »). » said the prediction twice."""
    from wb import checker as C

    monkeypatch.setenv("WB_CHECKS_LOG", "0")
    C.record("99.95", 2, prediction=True, mistakes={"le clip coupe le gradient d'un seul côté": 0})
    try:
        predicted("99.95", 0, 2)
    finally:
        C.RECORDED.pop("99.95", None)
    text = out(capsys)
    assert "tu as prédit 0 ; mesuré : 2. Prédiction ratée. Piste : le clip coupe" in text, text
    assert text.count("prédit") == 1


# ---------------------------------------------------------------------------
# V5 (A4-46): the helpers that fold the verification cells of ch. 16 to 20
# ---------------------------------------------------------------------------
def test_tests_if_written_waits_then_runs(monkeypatch, capsys):
    from wb import nbtools

    calls = []
    monkeypatch.setattr(nbtools, "run_pytest_group", lambda *a, **k: calls.append((a, k)) or "result")

    def not_yet():
        raise NotImplementedError

    assert nbtools.tests_if_written(not_yet, "tests/test_ch18_backward.py", "test_mse_loss_",
                                    waiting="⏳ Ex 18.12 : les tests attendent ta fonction.") is None
    assert capsys.readouterr().out.strip() == "⏳ Ex 18.12 : les tests attendent ta fonction."
    assert calls == []
    assert nbtools.tests_if_written(lambda: 1, "tests/test_ch18_backward.py", "test_mse_loss_",
                                    waiting="⏳ …", max_shown=3) == "result"
    assert calls == [(("tests/test_ch18_backward.py", "test_mse_loss_", "learner"), {"max_shown": 3})]
    # the solutions notebook: the reference is written, the tests always run
    assert nbtools.tests_if_written(not_yet, "tests/test_ch18_backward.py", impl="ref", waiting="⏳ …") == "result"
    assert calls[-1][0] == ("tests/test_ch18_backward.py", None, "ref")


def test_numeric_grad_matches_the_analytic_gradient_and_restores_the_array():
    from wb.nbtools import numeric_grad, relative_error

    rng = np.random.default_rng(0)
    W, x = rng.normal(size=(3, 2)), rng.normal(size=(4, 3))
    G = rng.normal(size=(4, 2))
    before = W.copy()
    grad = numeric_grad(lambda: float(np.sum(G * np.tanh(x @ W))), W)
    analytic = x.T @ (G * (1 - np.tanh(x @ W) ** 2))
    assert grad.shape == W.shape and relative_error(grad, analytic) < 1e-7
    assert np.array_equal(W, before)                                   # restored exactly
    assert relative_error([5.0], [-5.0]) == 1.0 and relative_error([0.0], [0.0]) == 0.0
    with pytest.raises(TypeError, match="float NumPy array"):
        numeric_grad(lambda: 0.0, np.ones(3, dtype=int))               # an int array cannot take x + eps
    with pytest.raises(TypeError, match="float NumPy array"):
        numeric_grad(lambda: 0.0, [1.0, 2.0])


NAMES_22 = ["relu"]          # defined outside the test function: run_pytest does not copy it


@pytest.mark.parametrize("name", NAMES_22)
def _param_test_22(name):
    assert name


def test_run_pytest_says_a_collection_error_in_one_line(capsys):
    """VL V5 (17.22): a name defined outside the tests made a wall of 1 000-character rules, then the NameError."""
    from wb.testing import readable_output, run_pytest

    result = run_pytest([_param_test_22])
    out = capsys.readouterr().out
    assert not result.ok
    assert "❌ pytest n'a pas pu lire tes tests : `NAMES_22` n'existe pas" in out
    assert "=" * 61 not in out and "_" * 61 not in out
    assert readable_output("=" * 900 + " 1 failed " + "=" * 900).count("=") == 120


def test_properties_summary_says_not_yet_checked_rather_than_zero_out_of_zero():
    """VL V8 (CP2, CP3): « Propriétés du code (CP2.10, CP2.11) : 0 sur 0 » when the code was not written yet."""
    from wb.nbtools import properties_summary

    assert properties_summary("CP2.10, CP2.11", []).startswith("Propriétés du code (CP2.10, CP2.11) : pas encore "
                                                               "vérifiées")
    assert properties_summary("CP3.6, CP3.7", [True, False, True]) == "Propriétés du code (CP3.6, CP3.7) : 2 sur 3."
    note = "les parties de CP4.9 encore ⏳ ne sont pas comptées"
    assert properties_summary("CP4.9", [True], note) == f"Propriétés du code (CP4.9) : 1 sur 1 ({note})."
    assert "0 sur 0" not in properties_summary("CP4.9", [], note)
    root = Path(__file__).resolve().parents[2]
    for part in (1, 2, 3, 4):     # the exam notebooks of CP1 to CP4 print their summary with it
        text = (root / "checkpoints" / f"partie_{part}" / "02_examen_notebook.ipynb").read_text(encoding="utf-8")
        assert "properties_summary(" in text and "sur {len(checked)}" not in text, f"CP{part}"
