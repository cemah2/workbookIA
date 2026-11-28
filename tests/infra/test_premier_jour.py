"""The first day (AMELIORATIONS §2.9, A0 §6): the demo runs in less than a minute without any download,
``start_chapter.py --init`` then ``0A`` work from a blank copy of the repository, ``hello_ml.ipynb`` passes « Run all »
without a single answer, ``check_env.py`` announces the next command, and JOUR_1.md keeps its promises.

The two notebook runs are marked ``slow`` (≈ 10 to 30 s each); ``WB_DEMO_BUDGET`` (seconds) relaxes the budget of the
demo on a loaded machine (the contract is 60 s on a calm CPU).
"""

import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools"))

import start_chapter  # noqa: E402

SETUP = ROOT / "00_setup"
DEMO_BUDGET = float(os.environ.get("WB_DEMO_BUDGET", "60"))


def _run_notebook(path: Path, tmp_path: Path) -> tuple[bool, float, str]:
    """Execute a notebook with run_all_notebooks.py (FAST_MODE, static widgets, headless): (ok, seconds, output)."""
    report = tmp_path / "report.md"
    env = {**os.environ, "WB_HEADLESS": "1", "WB_STATIC_WIDGETS": "1", "WB_CHECKS_LOG": "0"}
    proc = subprocess.run([sys.executable, "tools/run_all_notebooks.py", str(path.relative_to(ROOT)),
                           "--report", str(report)], cwd=ROOT, capture_output=True, text=True, env=env)
    text = report.read_text(encoding="utf-8") if report.exists() else ""
    row = next((line for line in text.splitlines() if line.startswith(f"| {path.relative_to(ROOT).as_posix()} |")), "")
    cells = [cell.strip() for cell in row.split("|")]
    seconds = float(cells[3]) if len(cells) > 4 else float("inf")
    return proc.returncode == 0 and "✅" in row, seconds, proc.stdout + proc.stderr


def _snapshot(folder: Path) -> set:
    return {p.relative_to(folder).as_posix() for p in folder.rglob("*")} if folder.exists() else set()


@pytest.mark.slow
def test_demo_runs_in_less_than_a_minute_without_touching_mon_travail(tmp_path):
    before = _snapshot(ROOT / "mon_travail")
    ok, seconds, output = _run_notebook(SETUP / "demo.ipynb", tmp_path)
    assert ok, f"expected the demo to pass « Run all »:\n{output[-2000:]}"
    assert seconds < DEMO_BUDGET, f"expected the demo in less than {DEMO_BUDGET:.0f} s, measured {seconds:.1f} s"
    assert _snapshot(ROOT / "mon_travail") == before, "the demo run by a tool must not write into mon_travail/"


@pytest.mark.slow
def test_hello_ml_passes_run_all(tmp_path):
    ok, seconds, output = _run_notebook(SETUP / "hello_ml.ipynb", tmp_path)
    assert ok, f"expected hello_ml.ipynb to pass « Run all »:\n{output[-2000:]}"
    assert seconds < 120, f"expected hello_ml.ipynb in less than two minutes, measured {seconds:.1f} s"


def test_demo_has_no_download_and_ends_in_chapter_0a():
    nb = json.loads((SETUP / "demo.ipynb").read_text(encoding="utf-8"))
    sources = ["".join(c["source"]) for c in nb["cells"]]
    code = "\n".join(s for s, c in zip(sources, nb["cells"]) if c["cell_type"] == "code")
    for forbidden in ("load_fashion_mnist", "load_cifar10", "make_env", "load_california", "load_holmes"):
        assert forbidden not in code, f"the first-day demo must not call {forbidden} (downloads or slow imports)"
    assert "SYLLABUS" not in "\n".join(sources), "the demo must not send the learner to the syllabus"
    last = code.strip().splitlines()
    assert "start_chapter.py" in code and '"0A"' in code, "the last cell must start chapter 0A"
    assert "WB_HEADLESS" in code and "--dry-run" in code, "run by a tool, the last cell only simulates the copy"
    assert "wbw.explore(" in code, "the demo holds a first slider (wb.widgets.explore)"
    assert "wb.check(\"demo.1\"" in code and "wb.check(\"demo.2\"" in code
    assert last, "the demo is not empty"


def test_hello_ml_has_no_todo_and_no_check():
    nb = json.loads((SETUP / "hello_ml.ipynb").read_text(encoding="utf-8"))
    code = "\n".join("".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code")
    text = "\n".join("".join(c["source"]) for c in nb["cells"])
    assert "TODO" not in code and "wb.check(" not in code and "NotImplementedError" not in code
    assert "DecisionTreeClassifier" in code and "predict(" in code, "a first prediction with a scikit-learn model"
    assert "load_penguins" in code and "load_mnist" in code
    assert "0A" in text and "0B" in text, "the notebook says where the learner goes next"


def _blank_copy(tmp_path: Path) -> Path:
    """A blank repository: chapter 0A, the mylearn stubs, the tracking models, nothing in mon_travail/."""
    root = tmp_path / "repo"
    for rel in ("chapitres/ch00a_python/03_notebook.ipynb", "chapitres/ch00a_python/06_mes_reponses.md",
                "chapitres/ch00a_python/01_fiche.md"):
        (root / rel).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(ROOT / rel, root / rel)
    shutil.copytree(ROOT / "templates" / "mylearn_stubs", root / "templates" / "mylearn_stubs",
                    ignore=shutil.ignore_patterns("__pycache__"))
    for extra in (ROOT / "templates").glob("*.md"):
        shutil.copyfile(extra, root / "templates" / extra.name)
    (root / "suivi").mkdir()
    for name in start_chapter.TRACKERS:
        shutil.copyfile(ROOT / "suivi" / name, root / "suivi" / name)
    (root / "tests").mkdir()
    return root


def test_start_chapter_init_then_0a_from_a_blank_copy(tmp_path):
    root = _blank_copy(tmp_path)
    lines = []
    assert start_chapter.start_chapter(None, root=root, out=lines.append) == 0
    assert (root / "mon_travail" / "mylearn" / "__init__.py").exists()
    assert (root / "mon_travail" / "suivi" / "tableau_de_bord.md").exists()
    assert not any("⚠️" in line for line in lines), lines
    lines = []
    assert start_chapter.start_chapter("0A", root=root, out=lines.append) == 0
    assert (root / "mon_travail" / "ch00a_python" / "03_notebook.ipynb").exists()
    assert (root / "mon_travail" / "ch00a_python" / "06_mes_reponses.md").exists()
    assert (root / "mon_travail" / "mylearn" / "_example.py").exists()
    assert not any("⚠️" in line for line in lines), lines
    plan = [line for line in lines if line.startswith("📋")]
    assert plan and "Python" in plan[0], "the plan of the chapter is printed (A0-40)"
    assert any(line.strip().startswith("1. ") for line in lines), "the first steps of the advised order are printed"
    assert any("mon_travail/ch00a_python/03_notebook.ipynb" in line for line in lines), "the path of the copy"
    # a second run never overwrites
    marker = root / "mon_travail" / "ch00a_python" / "03_notebook.ipynb"
    marker.write_text("mine", encoding="utf-8")
    assert start_chapter.start_chapter("0A", root=root, out=lambda *_: None) == 0
    assert marker.read_text(encoding="utf-8") == "mine"


def test_chapter_plan_reads_the_fiche():
    plan = start_chapter.chapter_plan(ROOT / "chapitres" / "ch18_backprop")
    assert plan[0].startswith("📋 18 · Rétropropagation")
    assert any("⏱️" in line for line in plan)
    assert 3 <= len(plan) <= 6 and all(len(line) <= 130 for line in plan), plan
    assert start_chapter.chapter_plan(ROOT / "nowhere") == []


def test_check_env_announces_the_next_command():
    proc = subprocess.run([sys.executable, "00_setup/check_env.py", "--quick"], cwd=ROOT, capture_output=True,
                          text=True, env={**os.environ, "PYTHONIOENCODING": "utf-8"})
    assert proc.returncode == 0, proc.stdout[-1500:] + proc.stderr[-500:]
    assert "Prochaine commande : python tools/start_chapter.py" in proc.stdout, proc.stdout[-800:]
    assert "JOUR_1.md" in proc.stdout


def test_jour_1_links_resolve_and_name_the_six_steps():
    text = (SETUP / "JOUR_1.md").read_text(encoding="utf-8")
    for link in re.findall(r"\]\(([^)#:]+)(?:#[^)]*)?\)", text):
        assert (SETUP / link).exists(), f"JOUR_1.md: broken link {link}"
    steps = re.findall(r"^## (\d)\. ", text, re.M)
    assert steps == ["1", "2", "3", "4", "5", "6"], steps
    assert text.count("**Ce que tu dois voir**") >= 5, "each step says what the learner must see"
    assert "hello_ml.ipynb" in text and "demo.ipynb" in text and "mon_travail" in text


def test_setup_readme_and_colab_point_to_the_first_day():
    for name in ("README.md", "COLAB.md"):
        assert "JOUR_1.md" in (SETUP / name).read_text(encoding="utf-8"), f"00_setup/{name} must link JOUR_1.md"
    assert "JOUR_1.md" in (ROOT / "README.md").read_text(encoding="utf-8")
