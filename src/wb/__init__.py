"""wb: utilities of the Deep Learning workbook.

>>> import wb
>>> cfg = wb.setup(seed=42, fast=True)   # seeds, device, plot style, environment report
>>> wb.check("2.3", my_answer)           # checks an answer without revealing it
>>> X, y = wb.synth.make_moons(200)      # synthetic data
>>> df = wb.datasets.load_penguins()     # common-thread datasets
>>> wb.plot.plot_decision_boundary(model, X, y)
>>> mylearn = wb.load_mylearn("learner") # your own library (or "ref" in solutions)
>>> from wb.nbtools import checked, same, run_pytest_group   # tools of the check cells (ch. 21 on)
>>> from wb import exams                 # oracles of part B of the exam notebooks (CP4 on), out of sight
>>> bb = wb.transfer.load_backbone("resnet18")   # frozen pre-trained backbones and cached embeddings (B1)
>>> tok = wb.text.load_tokenizer("gpt2")         # texts, frozen splits and real tokenizers (B2)
>>> wb.anim.gif(path, draw, frames=12)           # deterministic GIF + still PNG for a sheet (docs/VISUELS.md)
>>> wb.widgets.explore(draw, T=(0.1, 10.0))      # sliders in a live notebook, a static grid otherwise
>>> wb.progress()                        # this session and this chapter (mon_travail/suivi/checks.jsonl)
>>> wb.chapter_report("18"); wb.journal(); wb.anki_done()   # the chapter's balance, a recall question, Anki

Importing ``wb`` is light: PyTorch is only imported by ``setup()`` (if
installed) and by the functions that need it.
"""

from wb import anim, datasets, plot, synth, text, transfer, widgets
from wb._versions import __version__
from wb.checker import attempt, check, check_paper, record
from wb.core import Config, by_mode, ensure, environment_report, get_device, is_colab, repo_root, seed_everything, setup, timer
from wb.impl import load_mylearn
from wb import progress  # noqa: E402  (the learner's log; the module is callable: wb.progress() is its summary)
from wb.progress import anki_done, chapter_report, journal
from wb import nbtools  # noqa: E402  (after wb.checker, which it uses)
from wb.testing import run_pytest

__all__ = [
    "__version__",
    "setup",
    "Config",
    "by_mode",
    "ensure",
    "timer",
    "get_device",
    "is_colab",
    "repo_root",
    "seed_everything",
    "environment_report",
    "check",
    "check_paper",
    "attempt",
    "record",
    "load_mylearn",
    "run_pytest",
    "progress",
    "chapter_report",
    "journal",
    "anki_done",
    "datasets",
    "synth",
    "plot",
    "nbtools",
    "transfer",
    "text",
    "anim",
    "widgets",
]

