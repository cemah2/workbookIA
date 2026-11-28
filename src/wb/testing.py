"""Run pytest on test functions written in a notebook (🛠️ exercises, from chapter 0A on).

>>> result = wb.run_pytest([test_simple, test_raises], subject=my_function, name="min_max_scale")
>>> result.passed, result.failed

The source code of the tests (and of the function under test, renamed if needed)
is copied into a temporary ``test_notebook.py`` file, preceded by
``import math``, ``import numpy as np`` and ``import pytest`` (plus an optional
``preamble``, such as ``import pandas as pd``); then pytest runs
**for real** on this file, in a separate process. Tests can therefore use
``assert``, ``pytest.approx``, ``pytest.raises`` and ``@pytest.mark.parametrize``
exactly as in a ``tests/test_*.py`` file.
"""

from __future__ import annotations

import inspect
import os
import re
import subprocess
import sys
import tempfile
import textwrap
from dataclasses import dataclass
from pathlib import Path

HEADER = "import math\n\nimport numpy as np\nimport pytest\n\n\n"


@dataclass
class PytestResult:
    """Counts of a pytest run, with its summary line and full output."""

    passed: int
    failed: int
    errors: int
    summary: str
    output: str

    @property
    def ok(self) -> bool:
        """True when at least one test ran and none failed."""
        return self.passed > 0 and self.failed == 0 and self.errors == 0

    def __repr__(self) -> str:
        return f"PytestResult(passed={self.passed}, failed={self.failed}, errors={self.errors})"


def source_of(obj, name: str | None = None) -> str:
    """Source code of a function or class (decorators included), renamed to ``name`` if given."""
    try:
        source = textwrap.dedent(inspect.getsource(obj))
    except (OSError, TypeError) as exc:
        raise ValueError(
            f"impossible de lire le code source de {obj!r} : définis-le avec `def` dans une cellule "
            "(une fonction créée par `lambda` ou dans une boucle n'a pas de source lisible)."
        ) from exc
    if name and name != obj.__name__:
        pattern = rf"^(\s*)(def|class)\s+{re.escape(obj.__name__)}\b"
        source = re.sub(pattern, rf"\1\2 {name}", source, count=1, flags=re.MULTILINE)
    return source


def _count(summary: str, word: str) -> int:
    match = re.search(rf"(\d+) {word}", summary)
    return int(match.group(1)) if match else 0


def run_pytest(tests, *, subject=None, name: str | None = None, extra=(), preamble: str = "",
               quiet: bool = False, timeout: float = 120.0) -> PytestResult:
    """Run the test functions ``tests`` with pytest, in a separate process.

    Parameters
    ----------
    tests : callable or list of callables
        Test functions (their names should start with ``test_``).
    subject : callable or class, optional
        The code under test, copied before the tests.
    name : str, optional
        Name given to ``subject`` in the test file (e.g. run the tests written for
        ``min_max_scale`` against a function called ``scale_bug_1``).
    extra : list of callables or classes
        Other helpers the tests need, copied with their own names.
    preamble : str
        Extra module-level code written after the standard imports, e.g.
        ``"import pandas as pd"`` when the tests or the subject use pandas.
    quiet : bool
        If False, print pytest's summary line (and the details when something fails).

    Returns
    -------
    PytestResult
        ``passed``, ``failed``, ``errors``, ``summary``, ``output`` and ``ok``.
    """
    if callable(tests) and not isinstance(tests, (list, tuple)):
        tests = [tests]
    parts = [HEADER]
    if preamble:
        parts.append(textwrap.dedent(preamble).strip("\n") + "\n\n\n")
    for obj in extra:
        parts.append(source_of(obj) + "\n\n")
    if subject is not None:
        parts.append(source_of(subject, name) + "\n\n")
    for test in tests:
        parts.append(source_of(test) + "\n\n")
    with tempfile.TemporaryDirectory(prefix="wb_pytest_") as tmp:   # removed afterwards
        folder = Path(tmp)
        path = folder / "test_notebook.py"
        path.write_text("".join(parts), encoding="utf-8")
        command = [sys.executable, "-m", "pytest", str(path), "-q", "-p", "no:cacheprovider", "--color=no",
                   "--code-highlight=no", "--rootdir", str(folder)]
        try:   # COLUMNS=1000: the reason of each failure is not cut at 80 characters in the short summary
            completed = subprocess.run(command, cwd=folder, capture_output=True, text=True, timeout=timeout,
                                       env={**os.environ, "COLUMNS": "1000"})
        except subprocess.TimeoutExpired:
            message = f"tes tests ont dépassé {timeout:.0f} s : une boucle infinie ?"
            if not quiet:
                print(f"❌ {message}")
            return PytestResult(0, 0, 1, "timeout", message)
    output = (completed.stdout + completed.stderr).strip()
    lines = [line for line in completed.stdout.strip().splitlines() if line.strip()]
    summary = lines[-1].strip("= ") if lines else output.splitlines()[-1] if output else "no output"
    result = PytestResult(_count(summary, "passed"), _count(summary, "failed"), _count(summary, "error"),
                          summary, output)
    if not quiet:
        if not result.ok:
            print(readable_output(output))
        print(f"pytest : {summary}")
    return result


_RULE = re.compile(r"([=_!*-])\1{59,}")
_COLLECT_NAME = re.compile(r"NameError: name '(\w+)' is not defined")


def readable_output(output: str) -> str:
    """pytest's output for a notebook: separator lines of COLUMNS=1000 characters cut to 60 (the reasons keep
    their full length), and a collection error said in one French line first (VL V5, 17.22: a list defined outside
    the test file)."""
    text = _RULE.sub(lambda m: m.group(1) * 60, output)
    if "ERROR collecting" in output or "errors during collection" in output:
        name = _COLLECT_NAME.search(output)
        what = (f"`{name.group(1)}` n'existe pas dans le fichier de test (seules tes fonctions de test, et ce que "
                "l'énoncé fournit, y sont copiées : écris la valeur directement dans le test ou dans "
                "`@pytest.mark.parametrize(...)`)") if name else "le fichier de test ne se lit pas (voir l'erreur ci-dessous)"
        text = f"❌ pytest n'a pas pu lire tes tests : {what}.\n" + text
    return text
