"""Tools of the check cells of the exercise notebooks (chapter 21 on).

Until chapter 20, each chapter copied these helpers into its "Tools" cell, and the
copies drifted apart (BIBLE §22, audit P5 R3). One import replaces them::

    from wb.nbtools import checked, written, same, verdict, returned, pair, StopCheck, run_pytest_group

    with checked("21.6"):                                   # ⏳ / one ❌ line, the cell goes on
        out = mylearn.conv.pad2d(x, 1)
        if returned("21.6", "pad2d", out):
            same("21.6", "pad2d(x, 1)", out, expected)
    if written(lambda: mylearn.conv.pad2d(np.ones((1, 1, 2, 2)), 1)):
        run_pytest_group("tests/test_ch21_conv.py", "test_pad2d_")
    else:
        print("⏳ Ex 21.6 : les tests attendent ta fonction.")

Every message for the learner is in French and starts with ✅, ❌ or ⏳ followed by
``Ex <id>``. Nothing here imports PyTorch: a tensor is recognised only when the
notebook has already imported ``torch``.
"""

from __future__ import annotations

import contextlib
import math
import os
import re
import subprocess
import sys
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from wb import progress
from wb.checker import NONE_TYPE_ERROR, attempt
from wb.errors import MylearnMissingError

__all__ = [
    "verdict",
    "filled",
    "fr",
    "returned",
    "StopCheck",
    "checked",
    "written",
    "as_numpy",
    "same",
    "pair",
    "refuses",
    "ReferenceCalled",
    "watched",
    "own_code",
    "fitted",
    "shape_text",
    "letters_text",
    "print_answer",
    "GroupResult",
    "run_pytest_group",
    "error_anchor",
    "said",
    "predicted",
    "challenge_report",
    "StepDiagnosis",
    "diagnose_steps",
    "revision_check",
    "revision_self",
    "properties_summary",
    "numeric_grad",
    "relative_error",
    "tests_if_written",
]

# Errors that mean "the learner's code is not written yet": ⏳, never ❌.
_NOT_WRITTEN = (NotImplementedError, ImportError, MylearnMissingError)
_NONE_HINT = " ; une fonction ou une méthode oublie-t-elle son return ?"
_TENSOR_HINT = (" ; une fonction NumPy a-t-elle reçu un tenseur PyTorch ? (rends un tableau NumPy : "
                "t.detach().cpu().numpy())")
_TORCH_ARGUMENTS = "received an invalid combination of arguments"   # np.mean(tensor) and the like
_PICKLE_HINT = (" ; torch.load ne lit que ce qu'écrit torch.save (un pickle) : un fichier .safetensors se lit par "
                "safetensors.torch.load_file, et on ne passe jamais weights_only=False pour un fichier qu'on n'a pas "
                "écrit soi-même")
_PICKLE_ERRORS = ("Weights only load failed", "invalid load key")   # torch.load on a file that is not its pickle


def _torch_tensor_type():
    """``torch.Tensor`` if the notebook has imported torch, else None (never imports it)."""
    torch = sys.modules.get("torch")
    return getattr(torch, "Tensor", None) if torch is not None else None


# ---------------------------------------------------------------------------
# Verdicts
# ---------------------------------------------------------------------------
def verdict(ex_id: str, ok, success: str, failure: str) -> None:
    """Print ``✅ Ex <id> : success`` or ``❌ Ex <id> : failure``.

    It returns None (as the copies of chapters 12 to 20), so that a call on the last line of a cell displays
    nothing more; :func:`same` returns its own verdict.
    """
    said(ex_id, "correct" if ok else "wrong", f"✅ Ex {ex_id} : {success}" if ok else f"❌ Ex {ex_id} : {failure}")


def said(ex_id: str, status: str, line: str) -> None:
    """Print a verdict line and count it in the learner's log (``wb.progress``: the hint to read after two ❌ in a
    row, the first ✅ of a chapter); every ✅ / ❌ / ⏳ line of this module goes through it."""
    print(line)
    extras = progress.after_check(ex_id, status)
    if _DEFERRED:                       # inside a verification block or a bilan: the 💡 lines come at its end (VL V7)
        _DEFERRED[-1].extend(e for e in extras if e not in _DEFERRED[-1])
        return
    for extra in extras:
        print(extra)


_DEFERRED: list[list[str]] = []        # one list of pending 💡 / 🎉 lines per open block (nested blocks merge up)


@contextlib.contextmanager
def deferred_hints():
    """Hold the lines that ``said`` prints after a verdict (💡 hints, 🎉 first ✅) until the end of the block, so that
    they never cut a list of verdicts or the bilan of a challenge in two (VL V7, 25.39)."""
    _DEFERRED.append([])
    try:
        yield
    finally:
        pending = _DEFERRED.pop()
        if _DEFERRED:
            _DEFERRED[-1].extend(e for e in pending if e not in _DEFERRED[-1])
        else:
            for extra in pending:
                print(extra)


def filled(*values) -> bool:
    """True when none of the values is still ``...`` (or None): the answer has been written."""
    return all(value is not ... and value is not None for value in values)


def fr(x, digits: int = 3) -> str:
    """A number written the French way, with a decimal comma (for the messages in French)."""
    return f"{x:.{digits}f}".replace(".", ",")


def returned(ex_id: str, name: str, value) -> bool:
    """False, with a ❌ line, when the function ``name`` returned None (a forgotten return); True otherwise."""
    if value is None:
        said(ex_id, "wrong", f"❌ Ex {ex_id} : {name} renvoie None : as-tu oublié le return ?")
        return False
    return True


def source_digest(fn) -> str | None:
    """The sha256 of the source of ``fn`` (``inspect.getsource``, stripped), or None when it cannot be read."""
    import hashlib
    import inspect

    try:
        text = inspect.getsource(fn)
    except (OSError, TypeError):
        return None
    return hashlib.sha256(text.strip().encode("utf-8")).hexdigest()


def untouched(ex_id: str, fn, digest: str, what: str) -> bool:
    """True, with a ⏳ line, while the buggy function of a 🐛 is still the one the notebook gives (its source has
    the sha256 ``digest``): a « Run all » on an empty notebook then logs no ❌ (V4, 14.23 and 15.12). False as soon
    as the source changed, or when it cannot be read (the check then runs as usual)."""
    if source_digest(fn) != digest:
        return False
    said(ex_id, "pending", f"⏳ Ex {ex_id} : pas encore corrigé ({what} est encore la version donnée) : corrige-la, "
                           "puis relance cette cellule.")
    return True


# ---------------------------------------------------------------------------
# Protected blocks
# ---------------------------------------------------------------------------
class StopCheck(Exception):
    """Raised once a ❌ line is printed (by :func:`pair`) when the rest of the check would make no sense.

    :func:`checked` stops the block quietly on it.
    """


_MYLEARN_FILE = re.compile(r"[/\\](?:mylearn|mylearn_ref|mylearn_stubs)[/\\](.+\.py)$")


def _chapter_of_module(rel: str) -> str:
    """The chapter whose ``start_chapter.py`` copies the mylearn file ``rel`` (MANIFEST.json), or "?"."""
    try:
        from wb.impl import _manifest

        for chapter, files in _manifest().get("chapters", {}).items():
            if rel in files:
                return chapter
    except Exception:  # noqa: BLE001 - a message helper never fails
        pass
    return "?"


def _pending_elsewhere(exc: BaseException) -> str | None:
    """For a ``NotImplementedError`` raised in a mylearn file that another mylearn file called (``cosine_top_k`` of
    ``retrieval.py`` calls ``cosine_similarity_matrix`` of ``embeddings.py``, chapter B2): « f() (mylearn/file.py,
    ch. X), qu'appelle ton code, n'est pas encore écrite », so that the learner knows which file to open. None when
    the error comes from the file of the exercise itself (or from no mylearn file)."""
    import traceback

    frames = [(frame, _MYLEARN_FILE.search(frame.filename.replace("\\", "/")))
              for frame in traceback.extract_tb(exc.__traceback__)]
    inside = [(frame, match.group(1)) for frame, match in frames if match]
    if len(inside) < 2 or all(rel == inside[-1][1] for _, rel in inside[:-1]):
        return None
    frame, rel = inside[-1]
    return (f"{frame.name}() (mylearn/{rel}, ch. {_chapter_of_module(rel)}), qu'appelle ton code, n'est pas encore "
            "écrite")


@contextlib.contextmanager
def checked(ex_id: str):
    """Like ``wb.attempt`` (⏳ while the code is not written yet), but any other error of the learner's code
    becomes one ❌ line instead of stopping the cell, so that what follows (the tests) can say more.

    - ``NotImplementedError``, a missing mylearn module: ⏳ (``wb.attempt``); when the function not written yet is
      in another mylearn file than the one that calls it (a module of an earlier chapter), the ⏳ names its file
      and its chapter;
    - ``TypeError`` about a None used as a value: the forgotten-return message of ``wb.attempt``;
    - :class:`StopCheck`: the reason is already printed, the block stops silently;
    - any other exception: ``❌ Ex <id> : ton code lève <type> : <message>`` (never an empty message), with
      a hint about a forgotten ``return`` when the message is about None (an ``AttributeError`` on None),
      or about a tensor given to NumPy (PyTorch's "received an invalid combination of arguments"), or about
      ``torch.load`` given a file that is not its pickle (a ``.safetensors`` file).
    """
    with deferred_hints(), attempt(ex_id):
        try:
            yield
        except NotImplementedError as exc:
            elsewhere = _pending_elsewhere(exc)
            if elsewhere is None:
                raise
            said(ex_id, "pending", f"⏳ Ex {ex_id} : pas encore fait : {elsewhere}.")
        except _NOT_WRITTEN:
            raise
        except StopCheck:
            pass
        except Exception as exc:                      # a bug in the learner's code: report it, go on
            message = str(exc).strip()                # scikit-learn's messages may start with a new line
            if isinstance(exc, TypeError) and NONE_TYPE_ERROR.search(message):
                raise                                 # wb.attempt explains the forgotten return
            if NONE_TYPE_ERROR.search(message):
                hint = _NONE_HINT
            elif _TORCH_ARGUMENTS in message:
                hint = _TENSOR_HINT
            elif any(text in message for text in _PICKLE_ERRORS):
                hint = _PICKLE_HINT
                if _PICKLE_ERRORS[0] in message:              # PyTorch's advice (weights_only=False) is not repeated
                    message = _PICKLE_ERRORS[0]
            else:
                hint = ""
            shown = message[:300] or "(sans message)"
            anchor = error_anchor(exc)
            where = f" (voir annexes/erreurs_frequentes.md#{anchor})" if anchor else ""
            said(ex_id, "wrong", f"❌ Ex {ex_id} : ton code lève {type(exc).__name__} : {shown}{hint}{where}")


# The section of annexes/erreurs_frequentes.md that explains an error, by its type and message (A0-36): the first
# pattern that matches wins, so the frameworks come before the generic Python errors.
_ERROR_SECTIONS = (
    (re.compile(r"torch|tensor|cuda|autograd|grad\b|device|requires_grad|DataLoader|Module", re.I), "pytorch"),
    (re.compile(r"sklearn|estimator|NotFitted|fit\(|transform|Pipeline|n_features|feature names", re.I), "scikit-learn"),
    (re.compile(r"DataFrame|Series|pandas|loc\[|iloc|groupby|KeyError", re.I), "pandas"),
    (re.compile(r"broadcast|shape|axis|ndarray|numpy|dtype|matmul|dimension|index \d+ is out of bounds|"
                r"NameError|TypeError|ZeroDivisionError|IndexError|ValueError|RecursionError|AttributeError", re.I),
     "python-et-numpy"),
)


def error_anchor(exc: BaseException) -> str | None:
    """The anchor of ``annexes/erreurs_frequentes.md`` for an exception of the learner's code, or None.

    >>> error_anchor(ValueError("operands could not be broadcast together with shapes (3,) (4,)"))
    'python-et-numpy'
    """
    text = f"{type(exc).__module__}.{type(exc).__name__}: {exc}"
    for pattern, anchor in _ERROR_SECTIONS:
        if pattern.search(text):
            return anchor
    return None


def written(probe) -> bool:
    """False while ``probe()`` stops on code not written yet (``NotImplementedError``, no mylearn module);
    True otherwise, even when it raises another error (the tests then say which)."""
    try:
        probe()
    except _NOT_WRITTEN:
        return False
    except Exception:
        return True
    return True


def tests_if_written(probe, test_file, keyword: str | None = None, impl: str = "learner", *, waiting: str,
                     **kwargs) -> GroupResult | None:
    """Run ``run_pytest_group(test_file, keyword, impl, **kwargs)`` once ``probe`` shows the code is written
    (``written(probe)``); print the ⏳ line ``waiting`` otherwise and return None (V5, A4-46: the four lines
    « if written(...): run_pytest_group(...) else: print("⏳ ...") » of the verification cells of ch. 16 to 20).

    In the solutions notebook (``impl="ref"``) the tests always run: the reference is written."""
    if impl == "ref" or written(probe):
        return run_pytest_group(test_file, keyword, impl, **kwargs)
    print(waiting)
    return None


# ---------------------------------------------------------------------------
# Gradients (the oracle of the checks of ch. 16 to 18: never the learner's gradient_check)
# ---------------------------------------------------------------------------
def numeric_grad(f, array, eps: float = 1e-6) -> np.ndarray:
    """Central finite differences of the scalar function ``f()`` with respect to every entry of ``array``.

    ``array`` (a float NumPy array that ``f`` reads, a weight of the network) is changed in place, one entry at a
    time, then restored exactly; the result has its shape. ``f`` takes no argument: it closes over ``array``."""
    if not isinstance(array, np.ndarray) or not np.issubdtype(array.dtype, np.floating):
        raise TypeError(f"numeric_grad expects a float NumPy array changed in place, got {type(array).__name__}"
                        + (f" of dtype {array.dtype}" if isinstance(array, np.ndarray) else ""))
    grad = np.zeros_like(array, dtype=float)
    for idx in np.ndindex(array.shape):
        old = array[idx]
        array[idx] = old + eps
        plus = f()
        array[idx] = old - eps
        minus = f()
        array[idx] = old
        grad[idx] = (plus - minus) / (2 * eps)
    return grad


def relative_error(a, b) -> float:
    """``max |a − b| / max(|a| + |b|, 1e-12)``, entry by entry (the measure of ``gradient_check``, ch. 18)."""
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    return float(np.max(np.abs(a - b) / np.maximum(np.abs(a) + np.abs(b), 1e-12)))


# ---------------------------------------------------------------------------
# Comparisons
# ---------------------------------------------------------------------------
def as_numpy(value):
    """A float64 NumPy array from a tensor (detached, on the CPU), an array, a list or a number; None if
    impossible (None itself, a dict, a ragged list, complex numbers...).

    A list or a tuple of tensors (``return [h, c]``) is converted element by element, so that a tensor that
    requires grad is detached there too."""
    if value is None:
        return None
    tensor = _torch_tensor_type()
    if tensor is not None and isinstance(value, tensor):
        value = value.detach().cpu()
        return None if value.is_complex() else value.double().numpy()
    try:
        if tensor is not None and isinstance(value, (list, tuple)) and any(isinstance(v, tensor) for v in value):
            value = [v.detach().cpu().double().numpy() if isinstance(v, tensor) else v for v in value]
        arr = np.asarray(value)
        if np.iscomplexobj(arr):                      # float() would drop the imaginary part (ComplexWarning)
            return None
        return arr.astype(float)
    except (TypeError, ValueError, RuntimeError):     # RuntimeError: a nested tensor that requires grad
        return None


def _describe(value, arr) -> str:
    """How a value of the wrong shape is described: a tuple is named as such (a `return a, b`)."""
    if isinstance(value, tuple):
        return f"un tuple de {len(value)} valeurs (de forme {arr.shape} une fois converti)"
    return f"la forme {arr.shape}"


def same(ex_id: str, label: str, got, want, rtol: float = 1e-9, atol: float = 1e-12) -> bool:
    """✅ if ``got`` (array, list or tensor) equals ``want`` up to rounding (``np.allclose``, NaN equal to NaN),
    ❌ otherwise with what differs; returns the verdict.

    The ❌ line says, in this order: None (a forgotten return), not an array of numbers, a wrong shape
    (a tuple is named), then the values: both of them when ``want`` has at most 6 values, otherwise the
    first index that differs and the largest gap. A ``float32`` (or ``float16``) result that is right to
    single precision is told so: its values print like the expected ones.
    """
    if got is None:
        said(ex_id, "wrong", f"❌ Ex {ex_id} : {label} renvoie None : as-tu oublié le return ?")
        return False
    arr = as_numpy(got)
    if arr is None:
        said(ex_id, "wrong", f"❌ Ex {ex_id} : {label} : attendu un tableau de nombres, reçu un objet {type(got).__name__}.")
        return False
    want = as_numpy(want)
    if arr.shape != want.shape:
        said(ex_id, "wrong", f"❌ Ex {ex_id} : {label} : attendu la forme {want.shape}, reçu {_describe(got, arr)}.")
        return False
    close = np.isclose(arr, want, rtol=rtol, atol=atol, equal_nan=True)
    ok = bool(close.all())
    shown = np.round(arr, 8).tolist() if arr.size <= 6 else f"un tableau {arr.shape}"
    if ok or want.size <= 6:
        failure = f"{label} : attendu {np.round(want, 8).tolist()}, reçu {shown}."
    else:
        bad = tuple(int(i) for i in np.argwhere(~close)[0])
        at = bad if arr.ndim > 1 else bad[0]
        with np.errstate(invalid="ignore", over="ignore"):
            gaps = np.abs(arr - want)[~close]
        gaps = gaps[~np.isnan(gaps)]                  # a NaN against a number has no size of gap
        largest = f" (plus grand écart {gaps.max():.3g})" if gaps.size else ""
        failure = (f"{label} : première différence à l'indice {at} : attendu {float(want[bad]):.8g}, reçu "
                   f"{float(arr[bad]):.8g}{largest}.")
    if not ok and _single_precision(got) and np.allclose(arr, want, rtol=1e-5, atol=1e-6, equal_nan=True):
        failure = (failure[:-1] + f" : ton résultat est en {_single_precision(got)}, la précision attendue est "
                   "celle du float64 (convertis avec np.asarray(..., dtype=float), ou calcule en float64).")
    verdict(ex_id, ok, f"{label} : {shown}, comme attendu.", failure)
    return ok


def _single_precision(value) -> str:
    """``"float32"`` or ``"float16"`` when ``value`` (a NumPy array or scalar, a tensor) has that dtype, else ``""``."""
    name = str(getattr(value, "dtype", "")).removeprefix("torch.")
    return name if name in ("float32", "float16", "bfloat16") else ""


def _count_word(n: int) -> str:
    return {2: "couple", 3: "triplet"}.get(n, f"tuple de {n} valeurs")


def pair(ex_id: str, label: str, result, names=("out", "mask"), floats=()):
    """The values of a result that must be a tuple ``(out, mask)``, ``(loss, grad)``, ``(dx, dgamma, dbeta)``...

    Otherwise one ❌ line, then :class:`StopCheck` (caught by :func:`checked`), instead of unpacking an array
    of two rows by mistake. ``floats`` lists the names that must be real numbers (a Python float or a NumPy
    floating scalar): they are returned as Python floats.

    >>> with checked("20.16"):
    ...     out, mask = pair("20.16", "dropout_forward", R.dropout_forward(x, p=0.5))
    """
    names = tuple(names)
    if result is None:
        said(ex_id, "wrong", f"❌ Ex {ex_id} : {label} renvoie None : as-tu oublié le return ?")
        raise StopCheck
    if not isinstance(result, (tuple, list)) or len(result) != len(names):
        if isinstance(result, (tuple, list)):
            what = f"un {type(result).__name__} de {len(result)} valeurs"
        else:
            what = f"un {type(result).__name__}"
            if hasattr(result, "shape"):
                what += f" de forme {tuple(np.shape(result))}"
        said(ex_id, "wrong", f"❌ Ex {ex_id} : {label} doit rendre le {_count_word(len(names))} ({', '.join(names)}), "
             f"reçu {what}.")
        raise StopCheck
    values = list(result)
    for i, name in enumerate(names):
        if name not in floats:
            continue
        value = values[i]
        if isinstance(value, bool) or not isinstance(value, (float, np.floating)):
            said(ex_id, "wrong", f"❌ Ex {ex_id} : {label} : {name} doit être un float Python, reçu "
                 f"{type(value).__name__} (convertis avec float(...)).")
            raise StopCheck
        values[i] = float(value)
    return tuple(values)


def refuses(ex_id: str, label: str, call, error=ValueError) -> bool:
    """✅ if ``call()`` raises ``error``, ❌ otherwise (another error, or nothing); code not written yet
    (``NotImplementedError``, no mylearn module) goes up to :func:`checked`, which prints ⏳."""
    try:
        call()
    except _NOT_WRITTEN:              # before `except error`: NotImplementedError is a RuntimeError
        raise
    except error as exc:
        said(ex_id, "correct", f"✅ Ex {ex_id} : {label} : {error.__name__} levée ({str(exc)[:120]}).")
        return True
    except Exception as exc:
        said(ex_id, "wrong",
             f"❌ Ex {ex_id} : {label} : attendu {error.__name__}, reçu {type(exc).__name__} : {str(exc)[:160]}")
        return False
    said(ex_id, "wrong", f"❌ Ex {ex_id} : {label} : attendu {error.__name__}, mais rien n'a été levé.")
    return False


class ReferenceCalled(BaseException):
    """Raised inside the watched block of :func:`watched` when one of its reference functions starts; ``label`` names
    it. A BaseException, so that a broad ``except Exception`` of the learner's code does not swallow it."""

    def __init__(self, label: str):
        super().__init__(label)
        self.label = label


_WATCH_TOOLS = (4, 3)          # sys.monitoring tool ids without a reserved use (0 debugger, 1 coverage, 2 profiler...)


def _code_objects(obj) -> list:
    """The code objects of a function, a method or the functions of a class (none for a builtin)."""
    import inspect

    if isinstance(obj, type):
        return [code for value in vars(obj).values() if not isinstance(value, type) for code in _code_objects(value)]
    obj = inspect.unwrap(getattr(obj, "__func__", obj))
    code = getattr(obj, "__code__", None)
    return [code] if code is not None else []


@contextlib.contextmanager
def watched(references: dict):
    """Inside the block, a call to one of the ``references`` (``{label: function, method or class}``), under any name
    (an alias, a ``from ... import``, a function stored in a dict: its code object is watched with ``sys.monitoring``,
    on these code objects only), raises :class:`ReferenceCalled`. Yields the list of the labels seen (it stays filled
    when the learner's code catches the exception). Without ``sys.monitoring`` (Python < 3.12) or a free tool id,
    nothing is watched."""
    monitoring = getattr(sys, "monitoring", None)
    codes = {}
    for label, reference in references.items():
        for code in _code_objects(reference):
            codes.setdefault(code, label)
    tool = None
    if monitoring is not None and codes:
        for candidate in _WATCH_TOOLS:
            try:
                monitoring.use_tool_id(candidate, "wb.nbtools.watched")
            except ValueError:                          # taken by another tool (or by an enclosing block)
                continue
            tool = candidate
            break
    seen: list = []
    if tool is not None:
        def on_start(code, offset):
            label = codes.get(code)
            if label is not None:
                seen.append(label)
                raise ReferenceCalled(label)

        monitoring.register_callback(tool, monitoring.events.PY_START, on_start)
        for code in codes:
            monitoring.set_local_events(tool, code, monitoring.events.PY_START)
    try:
        yield seen
    finally:
        if tool is not None:
            for code in codes:
                monitoring.set_local_events(tool, code, 0)
            monitoring.register_callback(tool, monitoring.events.PY_START, None)
            monitoring.free_tool_id(tool)


@contextlib.contextmanager
def own_code(ex_id: str, name: str, references: dict):
    """Run the learner's code ``name`` (inside the block) while the reference functions are :func:`watched`: when one
    of them starts, the block stops and prints one line ``❌ Ex <id> : <name> appelle <label>, une fonction de la
    référence...``, then raises :class:`StopCheck` (caught by :func:`checked`). The check would otherwise measure the
    reference instead of the learner's code. ``references`` maps a label shown to the learner (``"wbr.train_dqn"``)
    to a function, a method or a class. Only the learner's call goes inside the block: the check computes its expected
    values outside.

    >>> with checked("B8.13"):
    ...     with own_code("B8.13", "train_dqn_13", wbr.reference_answers()):
    ...         out = train_dqn_13(env, 0, 600)
    """
    seen: list = []
    try:
        with watched(references) as seen:
            yield
    except ReferenceCalled:
        pass
    except BaseException:
        if not seen:                                    # an error of the learner's code: checked reports it
            raise                                       # (after a borrowed call, any later error is its consequence)
    if seen:
        print(f"❌ Ex {ex_id} : {name} appelle {seen[0]}, une fonction de la référence du notebook : la vérification "
              "mesurerait la référence, pas ton code. Écris ce calcul toi-même, d'après le contrat de l'énoncé.")
        raise StopCheck


def fitted(model, X, y=None, **fit_params):
    """The model after ``model.fit(X)`` or ``model.fit(X, y)``: no chained call, so that a ``fit`` that forgets
    ``return self`` (the tests report it) does not stop the check cells."""
    if y is None:
        model.fit(X, **fit_params)
    else:
        model.fit(X, y, **fit_params)
    return model


_SHAPE_TEXT = re.compile(r"\s*(torch\.Size)?[\s(\[]*\d+(\s*[,;x×*\s]\s*\d+)*\s*,?[\s)\]]*\s*", flags=re.IGNORECASE)


def shape_text(value):
    """A shape written as ``"[2, 3]"``, ``"2, 3"``, ``"2 x 3"``, ``"2×3"``, ``"torch.Size([2, 3])"``, a tuple, a
    list, a 1-D NumPy array of integers or a ``torch.Size``, rewritten as the string ``"(2, 3)"``; any other
    value is returned unchanged."""
    if isinstance(value, np.ndarray) and value.ndim == 1 and np.issubdtype(value.dtype, np.integer):
        value = value.tolist()
    if isinstance(value, (tuple, list)) and value and all(isinstance(v, (int, np.integer)) and not isinstance(v, bool)
                                                          for v in value):
        return str(tuple(int(v) for v in value))
    if isinstance(value, str) and _SHAPE_TEXT.fullmatch(value):
        return str(tuple(int(n) for n in re.findall(r"\d+", value)))
    return value


def letters_text(value, sort: bool = False):
    """Letters typed as ``"ACE"``, ``"a, c et e"``, ``"(A) (C) (E)"`` or ``["A", "C", "E"]`` -> ``"ACE"``
    (in alphabetical order when ``sort``, for a set of letters); ``...`` and None are returned unchanged."""
    if value is ... or value is None:
        return value
    if isinstance(value, (list, tuple, set)):
        value = " ".join(str(v) for v in value)
    value = re.sub(r"(?i)\b(et|and|ou|or)\b", " ", str(value))
    letters = "".join(ch for ch in value if ch.isalpha()).upper()
    return "".join(sorted(letters)) if sort else letters


def print_answer(ex_id: str, value, **_) -> None:
    """Solutions notebook: show the value that the exercise notebook checks with ``wb.check``."""
    shown = value
    if isinstance(value, (np.ndarray, list, tuple)):
        try:
            shown = np.round(np.asarray(value, dtype=float), 4).tolist()
        except (TypeError, ValueError):   # a list of names
            shown = value
    print(f"{ex_id}:", shown)


# ---------------------------------------------------------------------------
# Running a group of tests of a mylearn module
# ---------------------------------------------------------------------------
@dataclass
class GroupResult:
    """Counts of :func:`run_pytest_group` (``pending``: failures on code not written yet, among ``failed``)."""

    passed: int = 0
    failed: int = 0
    errors: int = 0
    pending: int = 0
    summary: str = ""
    timed_out: bool = False
    tiers: dict = field(default_factory=dict)     # run_pytest_group(..., tiers=...): each marker's result

    @property
    def ok(self) -> bool:
        """True when at least one test ran and none failed."""
        return self.passed > 0 and self.failed == 0 and self.errors == 0 and not self.timed_out

    def _ipython_display_(self) -> None:   # the lines are already printed: a last-line call shows nothing more
        pass


_PENDING_MARK = "⏳"
# Tests whose failure is the simplest to fix (return self, copies, new arrays, Python scalars): shown first.
_CLEAR_FIRST = ("returns_self", "copies", "does_not_modify", "new_array", "new_float", "python_int",
                "python_float")
_NONE_ATTRIBUTE = "'NoneType' object has no attribute"
_SUMMARY = re.compile(r"\d+ (passed|failed|errors?|skipped|deselected|xfailed|xpassed)\b|no tests ran")


def _minutes(seconds: float) -> str:
    if seconds >= 60 and seconds % 60 == 0:
        return f"{seconds / 60:.0f} min"
    return f"{seconds:.0f} s"


def _count(summary: str, word: str) -> int:
    return sum(int(n) for n in re.findall(rf"(\d+) {word}", summary))


def _test_path(test_file, root: Path) -> str:
    """The test file, relative to ``root`` when possible; a directory (``tests/``) is refused."""
    path = Path(test_file)
    full = path if path.is_absolute() else root / path
    if full.is_dir() or not path.name.startswith("test_") or path.suffix != ".py":
        raise ValueError(f"run_pytest_group needs one explicit test file (tests/test_chXX_<module>.py), "
                         f"not {str(test_file)!r}")
    if not full.is_file():
        raise FileNotFoundError(f"no test file {full}")
    try:
        return full.resolve().relative_to(root.resolve()).as_posix()
    except ValueError:
        return str(full)


def run_pytest_group(test_file, keyword: str | None = None, impl: str = "learner", timeout: float = 300,
                     *, max_shown: int = 8, root=None, env: dict | None = None, args=(), tiers=None,
                     ex_id: str | None = None, what: str = "ta fonction", _log_key: str | None = None,
                     _fail_mark: str = "❌") -> GroupResult:
    """Run the tests of ``test_file`` selected by ``keyword`` (``pytest -k``), on the learner's code by default.

    Parameters
    ----------
    test_file : str or Path
        One explicit test file, relative to the repository (``"tests/test_ch21_conv.py"``); never the
        ``tests/`` folder.
    keyword : str, optional
        The ``-k`` expression (``"test_pad2d_ or test_conv_output_size_"``); None runs the whole file.
    impl : {"learner", "ref", "stubs"}
        Passed as ``--impl`` (``"ref"`` in the solutions notebook).
    timeout : float
        Seconds before the run is stopped (an endless loop in the learner's code) with one ❌ line.
    max_shown : int
        At most this many failures are printed.
    root : path, optional
        The repository (default: ``wb.repo_root()``, which reads ``WB_ROOT``); the folder of another project (the
        package of chapter B7) runs that project's tests.
    env : dict, optional
        Variables added to the environment of pytest (``{"PYTHONPATH": ...}`` for a project's ``src/``).
    args : sequence of str, optional
        More arguments for pytest (``["-c", "pyproject.toml", "--strict-markers"]``).
    tiers : sequence of str, optional
        Pytest markers run one after the other (``("core", "robust")``, A5-17): the first tier is the heart of the
        exercise (the function computes the right thing), the next ones are optional (refusals, copies, edge
        cases). Each tier prints its failures and its summary under a title, then one line per tier says where
        the learner stands: ``✅ Ex 21.15 : cœur juste (6/6) pour ta convolution.`` and
        ``🔸 Ex 21.15🌟 : robustesse 4/9, facultative pour continuer.`` (each failure of an optional tier is marked 🔸,
        never ❌: the heart passed, nothing is wrong yet). The returned result is the first tier's,
        with ``.tiers`` mapping each marker to its result.
    ex_id : str, optional
        With ``tiers``: the exercise whose verdict the tier lines give and count in the learner's log (the first
        tier under ``ex_id``, the others under ``ex_id + "🌟"``, the optional step, as the paliers of chapter 19).
    what : str
        With ``tiers``: the words for the learner's code in the tier lines (« ta convolution »).

    Each failure is printed on two lines: ``❌ <test name>`` (``⏳`` when the function is not written yet),
    then its reason (the first line of pytest's message, read with ``COLUMNS=1000``). Real failures come
    first, the simplest to fix before the others (``return self``, copies, inputs left unchanged, new
    arrays, Python scalars: the names in ``_CLEAR_FIRST``), then the ⏳ ones; a 💡 line points
    to a forgotten ``return`` when an attribute is read on None; the last line is pytest's summary.
    """
    if impl not in ("learner", "ref", "stubs"):
        raise ValueError(f"impl must be 'learner', 'ref' or 'stubs', got {impl!r}")
    if tiers:
        return _run_tiers(test_file, keyword, impl, timeout, tuple(tiers), ex_id=ex_id, what=what,
                          max_shown=max_shown, root=root, env=env, args=args)
    if root is None:
        from wb.core import repo_root
        root = repo_root()
    root = Path(root)
    rel = _test_path(test_file, root)
    command = [sys.executable, "-m", "pytest", rel, "-q", "-p", "no:cacheprovider", "--color=no", "-rfE",
               "--tb=no"]
    if keyword:
        command += ["-k", keyword]
    if impl != "learner":
        command.append(f"--impl={impl}")
    command += [str(a) for a in args]
    try:
        result = subprocess.run(command, cwd=root, capture_output=True, text=True, timeout=timeout,
                                env={**os.environ, **(env or {}), "COLUMNS": "1000"})   # long lines: each reason
    except subprocess.TimeoutExpired:
        print(f"❌ les tests n'ont pas fini en {_minutes(timeout)} : une boucle de ton code ne s'arrête-t-elle pas ?")
        return GroupResult(summary="timeout", timed_out=True)

    lines = result.stdout.strip().splitlines()
    failures = []                                        # (rank, pending, kind, name, reason)
    for line in lines:
        if not line.startswith(("FAILED ", "ERROR ")):
            continue
        kind, _, rest = line.partition(" ")
        node, _, reason = rest.partition(" - ")
        name = node.split("::", 1)[1] if "::" in node else node
        pending = reason.startswith(_PENDING_MARK)
        clear_first = any(key in name for key in _CLEAR_FIRST) or _NONE_ATTRIBUTE in reason
        rank = 2 if pending else (0 if clear_first else 1)
        failures.append((rank, pending, kind, name, reason))
    failures.sort(key=lambda f: f[0])                    # stable: pytest's order within each rank

    for line in lines:                                   # conftest notes: modules not created yet, import errors
        text = line.strip()
        if text.startswith("ℹ️"):
            print(text)
        elif "Exit: " in text:
            print(text.split("Exit: ", 1)[1].strip(" !"))
    if any(_NONE_ATTRIBUTE in f[4] for f in failures):
        print("💡 un attribut est lu sur None : une fonction ou une méthode (fit doit rendre self) "
              "oublie-t-elle son return ?")
    for _, pending, kind, name, reason in failures[:max_shown]:
        mark = _PENDING_MARK if pending else _fail_mark
        reason = reason.removeprefix(_PENDING_MARK).strip()
        where = " (erreur hors du test : import, fixture…)" if kind == "ERROR" else ""
        print(f"{mark} {name}{where}" + (f"\n   {reason[:800]}" if reason else ""))
    hidden = failures[max_shown:]
    if hidden:
        n_pending = sum(f[1] for f in hidden)
        detail = f", dont {n_pending} pas encore écrit(s)" if n_pending else ""
        print(f"   … et {len(hidden)} autre(s) test(s) en échec{detail}")
    counts = [line for line in lines if "Exit: " not in line and _SUMMARY.search(line)]
    summary = (counts[-1].strip("= ") if counts else lines[-1].strip("=! ")[:300] if lines
               else result.stderr.strip()[-300:])
    group = GroupResult(passed=_count(summary, "passed"), failed=_count(summary, "failed"),
                        errors=_count(summary, "errors?"), pending=sum(f[1] for f in failures), summary=summary)
    if impl == "learner" and progress.is_active():
        _tests_progress(rel, keyword if _log_key is None else _log_key, group)
    print("pytest:", summary)
    return group


TIER_NAMES = {"core": "cœur", "robust": "robustesse"}     # the markers of tests/test_ch21_conv.py (pyproject.toml)


def _run_tiers(test_file, keyword, impl, timeout, tiers, *, ex_id, what, max_shown, root, env, args) -> GroupResult:
    """``run_pytest_group(..., tiers=...)``: one run per marker, a title before each, then one verdict line per tier."""
    groups = {}
    for rank, tier in enumerate(tiers):
        name = TIER_NAMES.get(tier, tier)
        first = groups.get(tiers[0])
        if rank > 0 and first is not None and first.pending and first.passed == 0 \
                and first.pending == first.failed + first.errors:   # nothing written yet: the next tiers can wait
            print(f"⏳ {name} : après le cœur.")
            break
        print(f"— {name} ({'obligatoire' if rank == 0 else 'facultatif pour continuer'}) —")
        groups[tier] = run_pytest_group(test_file, keyword, impl, timeout, max_shown=max_shown if rank == 0 else
                                        min(max_shown, 4), root=root, env=env, args=[*args, "-m", tier],
                                        _log_key=f"{keyword or ''} [{tier}]",
                                        _fail_mark="❌" if rank == 0 else "🔸")   # an optional tier never shows ❌
    for rank, (tier, group) in enumerate(groups.items()):
        name = TIER_NAMES.get(tier, tier)
        total = group.passed + group.failed + group.errors
        if group.timed_out:
            status, line = "wrong", f"❌ {name} : les tests n'ont pas fini"
        elif total == 0:
            status, line = None, f"ℹ️ {name} : aucun test de ce niveau ({group.summary})"
        elif group.ok:
            status = "correct"
            line = (f"✅ {name} juste ({group.passed}/{total}) pour {what}" if rank == 0 else
                    f"✅ {name} {group.passed}/{total} : refus et cas limites compris")
        elif group.pending == group.failed + group.errors and group.passed == 0:
            status, line = "pending", f"⏳ {name} : les tests attendent {what}"
        else:
            status = "wrong"
            line = (f"❌ {name} {group.passed}/{total} : corrige d'abord ces tests-là" if rank == 0 else
                    f"🔸 {name} {group.passed}/{total}, facultative pour continuer")
        if ex_id is None or status is None:
            print(line + ".")
        else:
            label = ex_id if rank == 0 else f"{ex_id}🌟"
            first, _, rest = line.partition(" ")
            said(label, status, f"{first} Ex {label} : {rest}.")
    first = groups[tiers[0]]
    first.tiers = groups
    return first


def _tests_progress(rel: str, keyword: str | None, group: GroupResult) -> None:
    """« 📈 7/12 tests passent (+3 depuis la dernière exécution) » when some fail (A0-37), before pytest's summary;
    the counts go to the learner's log (``event: tests``), where the badges and the README read them."""
    total = group.passed + group.failed + group.errors
    if total == 0 or group.passed == total:
        if total:
            progress.log_event("tests", file=rel, keyword=keyword or "", passed=group.passed, total=total)
        return
    previous = [r for r in progress.read_log()
                if r.get("event") == "tests" and r.get("file") == rel and (r.get("keyword") or "") == (keyword or "")]
    delta = ""
    if previous:
        gain = group.passed - int(previous[-1].get("passed", 0))
        delta = f" ({gain:+d} depuis la dernière exécution)" if gain else " (comme à la dernière exécution)"
    print(f"📈 {group.passed}/{total} tests passent{delta}.")
    progress.log_event("tests", file=rel, keyword=keyword or "", passed=group.passed, total=total)


# ---------------------------------------------------------------------------
# Feedback of the experiments: 🔮 predictions, 🏆 challenges, optimizer steps
# (docs/AMELIORATIONS.md §2.12 ; A3-46, A5-20, A4-31, A4-32)
# ---------------------------------------------------------------------------
def _shown_value(value, digits: int = 3, unit: str = "", coarse: bool = False) -> str:
    """A measured value for a message: a float with a decimal comma, a percentage when ``unit == "%"`` (the
    value is then a share in 0 … 1; ``coarse``: rounded as a prediction is read, 49 % rather than 48,67 %), a bool
    as « vrai » / « faux », anything else as text."""
    if isinstance(value, (bool, np.bool_)):
        return "vrai" if value else "faux"
    if unit == "%" and isinstance(value, (int, float, np.integer, np.floating)):
        if coarse:                                                          # a prediction: 49 % · 8,7 % · 0,03 %
            pct = 100 * float(value)
            decimals = 0 if abs(pct) >= 10 else 1 if abs(pct) >= 1 else 2
            text = f"{pct:.{decimals}f}".rstrip("0").rstrip(".") if decimals else f"{pct:.0f}"
        else:
            text = f"{100 * float(value):.2f}".rstrip("0").rstrip(".")     # 87,4 % · 90 % · 0,03 %
        return (text or "0").replace(".", ",") + " %"
    if isinstance(value, (int, np.integer)):
        return str(int(value))
    if isinstance(value, (float, np.floating)):
        text = fr(float(value), digits) if 1e-3 <= abs(value) < 1e6 or value == 0 else f"{float(value):.3g}".replace(".", ",")
        return text + (f" {unit}" if unit else "")
    return str(value)


# The messages of ``wb.check`` when no hint was recorded: « relis l'énoncé » is wrong after a prediction.
_GENERIC_WRONG = ("Ce n'est pas la bonne réponse : relis l'énoncé", "Ce n'est pas la réponse attendue.")
_PREDICTION_MISSED = ("Ce n'était pas ça, et c'est fait pour : note dans la cellule 📝 ce qui t'a trompé, "
                      "puis passe à la suite.")


def predicted(ex_id: str, prediction, measured, choice=None, *, unit: str = "", digits: int = 3,
              label: str = "mesuré"):
    """``wb.check`` for a 🔮 prediction, once the experiment has run: the verdict also says **what was measured**.

    ``measured`` is the value the experiment produced (a number, a share with ``unit="%"``, a bool, a text);
    ``choice`` is the option that this measurement corresponds to (``"C"``), or a function ``measured -> option``
    (the thresholds of the statement), so that a wrong prediction reads « tu as prédit B ; mesuré : 0,03 %,
    soit C », followed by the hint of ``wb.check``; a right one « ✅ … (mesuré : 0,03 %) ». A prediction not
    written yet, or an unknown ID, prints what ``wb.check`` would. Returns the :class:`wb.checker.CheckResult`.
    """
    from wb.checker import check

    # ``check`` already counts the attempt in the learner's log (and computes the hint after two ❌): the lines are
    # printed from ``result.extra``, never counted a second time through ``said``.
    result = check(ex_id, prediction, quiet=True)
    if result.status not in ("correct", "wrong"):
        if result.status == "pending":
            print(f"⏳ Ex {ex_id} : {result.message}")
        else:                                            # unknown id, wrong type: not an attempt to count
            print(f"❓ Ex {ex_id} : {result.message}")
        for line in result.extra:
            print(line)
        return result
    shown = _shown_value(measured, digits, unit, coarse=True)
    if callable(choice):
        choice = choice(measured)
    if result.passed:
        print(f"✅ Ex {ex_id} : {result.message.rstrip('.')} ({label} : {shown}).")
    else:
        mine = _shown_value(prediction, digits, unit, coarse=True) if not isinstance(prediction, str) else prediction
        if isinstance(prediction, str) and not prediction.strip():   # « tu as prédit  ; » read as a bug (V4, ch. 13)
            mine = "« » (aucune lettre)"
        also = f", soit {choice}" if choice is not None else ""
        message = result.message
        if message.startswith(_GENERIC_WRONG):           # no hint recorded: nothing in the statement gives the answer
            message = _PREDICTION_MISSED
        elif message.startswith("Erreur classique."):    # a missed prediction is not a mistake of calculation
            message = "Prédiction ratée." + message[len("Erreur classique."):]
        elif message.startswith("Prédiction ratée (tu as prédit"):  # VR V7 (B8): the line already says what
            message = re.sub(r"^Prédiction ratée \(tu as prédit « .*? »\)\.", "Prédiction ratée.", message, count=1)
        print(f"❌ Ex {ex_id} : tu as prédit {mine} ; {label} : {shown}{also}. {message}")
    for line in result.extra:
        print(line)
    return result


def _share_scale(*values) -> float:
    """100 when the metrics are percentages (a value above 1), else 1 (shares in 0 … 1)."""
    return 100.0 if any(v is not None and abs(float(v)) > 1 for v in values) else 1.0


def challenge_report(ex_id: str, criterion: str, measured, target, *, higher_is_better: bool = True,
                     unit: str = "", digits: int = 3, train=None, val=None, params: dict | None = None,
                     seconds_per_epoch=None, budget_seconds=None, hints=(), see: str = "",
                     advice_overfit: str | None = None, advice_underfit: str | None = None,
                     params_hint: str | None = None) -> bool:
    """The report of a 🏆 challenge: the criterion, what was measured, the gap to the target, and the leads.

    One ✅ line when the target is reached. Otherwise a ❌ line with the gap, then one line per diagnosis the
    numbers allow, never a bare verdict:

    - ``train`` / ``val`` (the metric on both sets): a large gap, or a training score already perfect (≥ 0,99 for
      a score to maximise), means the model learns by heart (variance: regularise, augment); both low means it
      lacks capacity or epochs. ``advice_overfit`` / ``advice_underfit`` replace the default advice, written for a
      network (a SVM has no epochs: « baisse γ ou C, augmente k » for chapter 13, V4);
    - ``params`` (``{"conv1": 1_234, "fc": 1_180_160}``): the layer that holds more than half of the parameters
      (never advised to shrink when ``train`` / ``val`` say the model lacks capacity); ``params_hint`` adds the
      advice of the caller (« une couche dense plus étroite, ou un pooling moyen global avant elle » for a CNN):
      no architecture advice by default, it would be wrong for a character model or a denoiser (VL V7);
    - ``seconds_per_epoch`` and ``budget_seconds``: how many epochs the budget allows;
    - ``hints``: texts, or ``(condition, text)`` pairs printed when the condition (a bool or a callable) holds;
    - ``see``: the exercises that showed the way out (« 21.23, 21.26 »).

    Returns True when the target is reached. Percentages: give shares in 0 … 1 with ``unit="%"`` (the gap is then
    written in points: « écart 2,6 points »).
    """
    measured_f, target_f = float(measured), float(target)
    ok = measured_f >= target_f if higher_is_better else measured_f <= target_f
    sign = "≥" if higher_is_better else "≤"
    shown, goal = _shown_value(measured_f, digits, unit), _shown_value(target_f, digits, unit)
    if ok:
        said(ex_id, "correct", f"✅ Ex {ex_id} : {criterion} {shown} {sign} {goal} : objectif atteint.")
        return True
    if unit == "%":                              # VR V7: a gap between two percentages is in points, not in %
        pts = 100 * abs(target_f - measured_f)
        text = (f"{pts:.2f}".rstrip("0").rstrip(".") or "0").replace(".", ",")
        gap = f"{text} point{'s' if pts >= 2 else ''}"
    else:
        gap = _shown_value(abs(target_f - measured_f), digits, unit)
    with deferred_hints():              # the 💡 of the log come after the whole bilan
        said(ex_id, "wrong", f"❌ Ex {ex_id} : {criterion} {shown}, objectif {sign} {goal} (écart {gap}). Bilan :")
        _challenge_lines(higher_is_better, unit, digits, train, val, params, seconds_per_epoch, budget_seconds,
                         hints, see, advice_overfit, advice_underfit, params_hint)
    return False


def _challenge_lines(higher_is_better, unit, digits, train, val, params, seconds_per_epoch, budget_seconds, hints,
                     see, advice_overfit, advice_underfit, params_hint) -> None:
    """The bilan of a failed challenge (see :func:`challenge_report`), one « · » line per diagnosis."""
    lines = []
    lacks_capacity = False                       # VR V6: then no layer is « the one to shrink »
    if train is not None and val is not None:
        scale = _share_scale(train, val) if unit != "%" else 1.0
        tr, va = float(train) / scale, float(val) / scale
        tr_s, va_s = _shown_value(train, digits, unit), _shown_value(val, digits, unit)
        overfit_gap = (tr - va) if higher_is_better else (va - tr)
        perfect = higher_is_better and tr >= 0.99 and va < tr       # V4: 100 % / 95,8 % is variance, not a lack
        overfit = advice_overfit or "régularise (dropout, weight decay) ou augmente les données"
        underfit = advice_underfit or "plus de capacité, d'epochs ou un learning rate mieux réglé"
        if overfit_gap > 0.05:
            lines.append(f"train / validation : {tr_s} / {va_s} : le modèle apprend par cœur ; {overfit}.")
        elif perfect:
            lines.append(f"train / validation : {tr_s} / {va_s} : l'entraînement est déjà parfait, l'écart vient de "
                         f"la variance ; {overfit}.")
        else:
            lacks_capacity = True
            lines.append(f"train / validation : {tr_s} / {va_s} : il n'apprend pas assez ; {underfit}.")
    if params:
        total = sum(int(v) for v in params.values())
        if total > 0:
            name, count = max(params.items(), key=lambda kv: int(kv[1]))
            share = int(count) / total
            where = f"paramètres : {fr(100 * share, 0)} % dans « {name} » ({int(count):,} sur {total:,})".replace(",", " ")
            if lacks_capacity:
                where += " : le réseau manque de capacité, ne réduis aucune couche."
            elif share > 0.5:
                where += f" : la couche qui pèse le plus{' ; ' + params_hint.rstrip('.') if params_hint else ''}."
            else:
                where += " : répartis sans couche dominante."
            lines.append(where)
    if seconds_per_epoch is not None:
        text = f"temps : {fr(float(seconds_per_epoch), 1)} s / epoch"
        if budget_seconds is not None and float(seconds_per_epoch) > 0:
            allowed = int(float(budget_seconds) // float(seconds_per_epoch))
            text += (f" : tu n'as droit qu'à {allowed} epoch(s) dans le budget de {_minutes(float(budget_seconds))}"
                     + (" ; réduis la largeur ou la taille des images." if allowed < 5 else "."))
        lines.append(text)
    for hint in hints:
        if isinstance(hint, str):
            lines.append(f"piste : {hint}")
            continue
        condition, text = hint
        if condition() if callable(condition) else bool(condition):
            lines.append(f"piste : {text}")
    if see:
        lines.append(f"revois Ex {see} : la parade y est montrée.")
    for line in lines:
        print(f"   · {line}")


@dataclass
class StepDiagnosis:
    """The result of :func:`diagnose_steps`: ``first_bad`` is the index of the first step that differs (None when
    all agree), ``rel_gap`` its relative gap, ``pattern`` one of ``ok``, ``tiny``, ``constant_factor``,
    ``sign``, ``first_step``, ``buffer``, ``later``; ``message`` says it in French."""

    first_bad: int | None
    rel_gap: float
    pattern: str
    message: str
    factor: float | None = None

    @property
    def ok(self) -> bool:
        return self.first_bad is None

    def __bool__(self) -> bool:
        return self.ok


def diagnose_steps(ref, mine, names=None, *, start=None, rtol: float = 1e-6, atol: float = 1e-8,
                   beta1: float | None = None, beta2: float | None = None, ex_id: str | None = None,
                   label: str = "ton optimiseur") -> StepDiagnosis:
    """Compare the parameter after each step of the learner's optimiser (``mine``) with the reference (``ref``:
    ``torch.optim`` or the solution), both sequences of arrays, one per step, and name **the first step that
    differs, the relative gap and the likely cause**:

    - ``tiny``: the gap is below 1e-4 relative: the place of eps (inside or outside the square root) or the
      order of two operations, not the algorithm;
    - ``constant_factor``: the first wrong update has the right direction but another size (a sum instead of a
      mean, a learning rate applied twice; with ``beta1`` and ``beta2``, the factor of the missing bias
      correction is recognised);
    - ``sign``: the first wrong update goes the other way (the gradient is added, not subtracted);
    - ``first_step``: the first step is already wrong: the update formula itself (``start``, the parameter before
      the first step, lets the two previous patterns be told apart on that step);
    - ``buffer``: the first step is right and the second is not: a buffer (momentum, variance) is not kept
      between the steps, or is updated after being used;
    - ``later``: the steps diverge later (a counter, a schedule, a threshold).

    ``names`` labels the steps (default « pas 1 », « pas 2 »…). With ``ex_id``, prints one ✅ / ❌ line.
    """
    ref_steps = [as_numpy(r) for r in ref]
    my_steps = [as_numpy(m) for m in mine]
    if not ref_steps:
        raise ValueError("expected at least one step")
    if any(m is None for m in my_steps):
        raise ValueError("mine must hold arrays (or tensors), not None: a forgotten return?")
    n = min(len(ref_steps), len(my_steps))
    names = list(names) if names is not None else [f"pas {i + 1}" for i in range(max(len(ref_steps), len(my_steps)))]
    first_bad = None
    for i in range(n):
        if my_steps[i].shape != ref_steps[i].shape or not np.allclose(my_steps[i], ref_steps[i], rtol=rtol, atol=atol):
            first_bad = i
            break
    if first_bad is None:
        if len(my_steps) != len(ref_steps):
            message = (f"les {n} premiers pas coïncident, mais {label} en fournit {len(my_steps)} au lieu de "
                       f"{len(ref_steps)}.")
            result = StepDiagnosis(n, 0.0, "later", message)
        else:
            result = StepDiagnosis(None, 0.0, "ok", f"les {n} pas coïncident avec la référence.")
        if ex_id:
            said(ex_id, "correct" if result.ok else "wrong", f"{'✅' if result.ok else '❌'} Ex {ex_id} : {result.message}")
        return result
    i = first_bad
    r, m = ref_steps[i], my_steps[i]
    if r.shape != m.shape:
        message = f"au {names[i]}, {label} rend la forme {m.shape} au lieu de {r.shape}."
        result = StepDiagnosis(i, float("inf"), "first_step" if i == 0 else "later", message)
        if ex_id:
            said(ex_id, "wrong", f"❌ Ex {ex_id} : {message}")
        return result
    rel_gap = float(np.max(np.abs(m - r)) / max(float(np.max(np.abs(r))), atol))
    gap_text = f"{rel_gap:.2g}".replace(".", ",")
    factor = None
    cosine = None
    prev = (as_numpy(start) if i == 0 else ref_steps[i - 1]) if (i > 0 or start is not None) else None
    if prev is not None and prev.shape == r.shape:
        d_ref, d_my = (r - prev).ravel(), (m - (prev if i == 0 else my_steps[i - 1])).ravel()
        norm_ref, norm_my = float(np.linalg.norm(d_ref)), float(np.linalg.norm(d_my))
        if norm_ref > atol and norm_my > atol:
            cosine = float(np.dot(d_my, d_ref) / (norm_ref * norm_my))
            factor = float(np.dot(d_my, d_ref) / norm_ref ** 2)
    colinear = i == 0 and cosine is not None and abs(cosine) > 0.999     # only the first step is read this way
    if rel_gap < 1e-4:
        pattern = "tiny"
        message = (f"l'écart apparaît au {names[i]} mais reste minuscule ({rel_gap:.1e} en relatif) : ce n'est pas "
                   "l'algorithme ; regarde la place de eps (dans la racine ou dehors) ou l'ordre de deux opérations.")
    elif colinear and factor < 0:
        pattern = "sign"
        message = (f"au {names[i]}, la mise à jour part dans l'autre sens (facteur {fr(factor, 2).replace('-', '−')}) : le gradient est "
                   "ajouté au lieu d'être retranché.")
    elif colinear and abs(factor - 1) > 1e-3:
        pattern = "constant_factor"
        message = (f"au {names[i]}, la mise à jour va dans la bonne direction mais vaut {fr(factor, 3)} fois celle "
                   "de la référence :")
        candidates = []
        if beta1 is not None:
            candidates += [1 - beta1, 1 / (1 - beta1)]
            if beta2 is not None:
                candidates += [(1 - beta1) / math.sqrt(1 - beta2), math.sqrt(1 - beta2) / (1 - beta1)]
        if any(abs(factor - c) <= 0.02 * max(1.0, abs(c)) for c in candidates):
            message += " c'est le facteur de la correction de biais, oubliée (ou appliquée deux fois)."
        else:
            message += (" une somme au lieu d'une moyenne, un learning rate appliqué deux fois, un coefficient "
                        "oublié ?")
    elif i == 0:
        pattern = "first_step"
        message = (f"le premier pas est déjà faux (écart relatif {gap_text}) : c'est la formule de la mise à "
                   "jour elle-même ; refais-la à la main sur un scalaire.")
    elif i == 1:
        pattern = "buffer"
        message = (f"le premier pas est juste, l'écart apparaît au {names[1]} (écart relatif {gap_text}) : un "
                   "tampon (moment, variance, vitesse) n'est pas gardé entre les pas, ou il est mis à jour après "
                   "avoir servi.")
    else:
        pattern = "later"
        message = (f"les {i} premiers pas sont justes, l'écart apparaît au {names[i]} (écart relatif {gap_text}) : "
                   "un compteur de pas, un planning ou un seuil qui change de régime à ce moment-là.")
    result = StepDiagnosis(i, rel_gap, pattern, message, factor)
    if ex_id:
        said(ex_id, "wrong", f"❌ Ex {ex_id} : {label} s'écarte de la référence : {message}")
    return result


# ---------------------------------------------------------------------------------------- cumulative revision
def _fiche_pointer(fiche: str, section: str) -> str:
    """« fiche ch. 3, §3.7 · Mesurer la qualité d'un classifieur (chapitres/ch03_probabilites/01_fiche.md) »."""
    folder = Path(fiche).parent.name
    m = re.fullmatch(r"ch(\d+)([ab]?)(?:_.*)?", folder)
    chapter = f"{int(m.group(1))}{m.group(2).upper()}" if m else folder.split("_")[0].upper()
    if chapter.startswith("0"):     # 0A / 0B: not their internal numbering 100.x / 101.x, a beginner looks for a « ch. 101 »
        title = re.sub(r"^10[01](?:\.\d+)+\s*(?:·\s*)?", "", section).strip()
        return f"fiche {chapter}, " + (f"« {title} »" if title else f"section {section}") + f" ({fiche})"
    return f"fiche ch. {chapter}, §{section} ({fiche})"


def properties_summary(questions: str, checked, pending_note: str = "") -> str:
    """The line of an exam's summary about the properties of the learner's code (checkpoints, part B):
    « Propriétés du code (CP2.10, CP2.11) : 3 sur 4. », or « pas encore vérifiées » when no property was checked yet
    (the code is not written, or its check cell was not run), never « 0 sur 0 ». ``checked`` holds one bool per
    property; ``pending_note`` (« les parties de CP4.9 encore ⏳ ne sont pas comptées ») is added in parentheses."""
    checked = [bool(ok) for ok in checked]
    if not checked:
        return (f"Propriétés du code ({questions}) : pas encore vérifiées (écris le code, puis exécute sa cellule "
                "de vérification).")
    note = f" ({pending_note})" if pending_note else ""
    return f"Propriétés du code ({questions}) : {sum(checked)} sur {len(checked)}{note}."


def revision_check(ex_id: str, value, *, fiche: str, section: str, decimals: int | None = None):
    """``wb.check`` for a question of a cumulative revision (``checkpoints/partie_N/06_revision.ipynb``): a ❌ adds
    the section of the fiche to reread, the way the ⏳ says what to do. Returns the :class:`CheckResult`."""
    from wb.checker import check

    result = check(ex_id, value, decimals)
    if result.status == "wrong":
        print(f"   📖 À relire avant la synthèse : {_fiche_pointer(fiche, section)}.")
    return result


def revision_self(ex_id: str, knew, *, fiche: str, section: str) -> bool | None:
    """Self-assessment of a question whose answer is a text (compared with the solutions notebook): ``knew`` is
    True (« je savais »), False (« je ne savais pas ») or ``...`` (not done yet). The verdict is logged in the
    learner's journal as an event ``revision`` (never a value), so that ``tools/progress.py`` can count it.
    Returns ``knew`` as a bool, or None when it is not filled."""
    if knew is None or knew is Ellipsis or isinstance(knew, str) and knew.strip() in ("", "..."):
        print(f"⏳ Ex {ex_id} : pas encore fait (réponds d'abord, compare avec le corrigé, puis mets True ou False).")
        return None
    if isinstance(knew, str):
        text = knew.strip().lower()
        if text not in ("true", "false", "oui", "non", "vrai", "faux"):
            print(f"❌ Ex {ex_id} : réponds par True (je savais) ou False (je ne savais pas), pas par un texte.")
            return None
        knew = text in ("true", "oui", "vrai")
    knew = bool(knew)
    if knew:
        print(f"✅ Ex {ex_id} : su. Garde la carte dans Anki, elle reviendra d'elle-même.")
    else:
        print(f"📖 Ex {ex_id} : à revoir : {_fiche_pointer(fiche, section)} ; relis la section, puis la carte.")
    log = getattr(progress, "log_event", None)
    if callable(log):
        log("revision", id=str(ex_id), knew=knew)
    return knew
