"""tools/fix_mult_notation.py: explicit multiplication, and formulas that GitHub renders like Obsidian and Jupyter."""

import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools"))

from fix_mult_notation import fix_markdown, fix_math, fix_notebook_text, fix_python, fix_json_text, github_math

# --- the multiplication rule alone (BIBLE §6): ``\,`` between two operands becomes ``\cdot``
MULTIPLICATION = [
    (r"3\,800", r"3\,800", "thousands separator"),
    (r"1\,000\,000", r"1\,000\,000", "two thousands separators"),
    (r"\eta \times 1\,001{,}6", r"\eta \times 1\,001{,}6", "thousands before a decimal comma"),
    (r"w\,x", r"w \cdot x", "two symbols"),
    (r"\eta\,(y-\hat{y})\,x", r"\eta \cdot (y-\hat{y}) \cdot x", "the perceptron's update"),
    (r"\log\,p", r"\log\,p", "after an operator-function"),
    (r"\int f\,dx", r"\int f\,dx", "a differential"),
    (r"\int_a^b f(x)\,dx", r"\int_a^b f(x)\,dx", "a differential, bounded integral"),
    (r"\int f(x)\,\mathrm{d}x", r"\int f(x)\,\mathrm{d}x", "an upright differential"),
    (r"a_i\,b_i", r"a_i \cdot b_i", "indexed symbols"),
    (r"2\,\pi", r"2 \cdot \pi", "a number and a symbol"),
    (r"\frac{1}{2}\,\sigma^2", r"\frac{1}{2} \cdot \sigma^2", "a fraction and a power"),
    (r"2\,3", r"2 \times 3", "two numbers"),
    (r"0{,}5\,\delta", r"0{,}5 \cdot \delta", "a decimal number and a symbol"),
    (r"\sum_k\,w_k", r"\sum_k\,w_k", "after a sum and its index"),
    (r"\mathbb{E}\,[X]", r"\mathbb{E}\,[X]", "after an expectation"),
    (r"p\,(x)", r"p\,(x)", "a density applied"),
    (r"p \,\|\, q", r"p \,\|\, q", "spacing around a relation"),
    (r"5\,\text{ms}", r"5\,\text{ms}", "before a unit"),
    (r"\text{a\,b}", r"\text{a\,b}", "inside \\text"),
    (r"\eta\,d\mathbf{W}", r"\eta \cdot d\mathbf{W}", "a gradient named dW, outside an integral"),
    (r"\mathbf{x}^\top\,\mathbf{w}", r"\mathbf{x}^\top\mathbf{w}", "a matrix product: juxtaposition"),
    (r"\mathbf{U}\,\mathbf{S}\,\mathbf{V}^\top", r"\mathbf{U}\mathbf{S}\mathbf{V}^\top", "three matrices"),
    (r"\lambda\,\mathbf{u}", r"\lambda \cdot \mathbf{u}", "a scalar times a vector"),
    (r"\mathbf{g}\,(\mathbf{A}\mathbf{x})", r"\mathbf{g}\,(\mathbf{A}\mathbf{x})", "a matrix product before a parenthesis"),
    (r"\nabla_\theta\,\mathbb{E}[f]", r"\nabla_\theta\,\mathbb{E}[f]", "a gradient is an operator"),
    (r"\sigma(2)\,(1 - \sigma(2))", r"\sigma(2) \cdot (1 - \sigma(2))", "two parentheses"),
    (r"\operatorname{TPR}\,p", r"\operatorname{TPR} \cdot p", "a named quantity"),
    (r"\text{Var}\,a", r"\text{Var}\,a", "a named function"),
]


@pytest.mark.parametrize("before, after, why", MULTIPLICATION, ids=[c[2] for c in MULTIPLICATION])
def test_multiplication_rule(before, after, why):
    assert fix_math(before) == after, f"expected {after!r} for {before!r} ({why})"


def test_function_like_symbol_before_a_parenthesis_is_left_to_a_human():
    text, report = fix_markdown(r"$f\,(x)$", github=False)
    assert text == r"$f\,(x)$", "expected f\\,(x) unchanged: f applied, or f times x?"
    assert report.ambiguous, "expected f\\,(x) listed as ambiguous"


# --- the GitHub-safe forms: no backslash-punctuation, no emphasis delimiter, a word for every spacing
GITHUB = [
    (r"3\,800", r"3\ 800", "thousands: a control space"),
    (r"w\,x", r"w \cdot x", "a product"),
    (r"\log\,p", r"\log p", "after a function: TeX spaces it"),
    (r"p\,(x)", r"p(x)", "a density applied"),
    (r"\mathbb{E}\,[X]", r"\mathbb{E}[X]", "an expectation"),
    (r"\int f\,dx", r"\int f\thinspace dx", "a differential"),
    (r"\mathrm{KL}(p \,\|\, q)", r"\mathrm{KL}(p \parallel q)", "the KL bar"),
    (r"\|\mathbf{w}\|_2", r"\Vert\mathbf{w}\Vert_2", "a norm"),
    (r"\{1, 2\}", r"\lbrace 1, 2\rbrace", "a set"),
    (r"\begin{pmatrix} 1 & 2 \\ 3 & 4 \end{pmatrix}", r"\begin{pmatrix} 1 & 2 \cr 3 & 4 \end{pmatrix}", "rows"),
    (r"w^*", r"w^\ast", "a star"),
    (r"\mathbf{x}_i", r"\mathbf x_i", "an index after a bold letter"),
    (r"\hat{y}_{i}", r"\hat y_{i}", "an index after an accent"),
    (r"(\mathbf{X})_{jk}", r"(\mathbf{X})_ {jk}", "an index after a parenthesis"),
    (r"x_i", r"x_i", "an index after a letter: nothing to do"),
    (r"5\,\text{ms}", r"5\ \text{ms}", "a unit"),
    (r"\operatorname{sign}\!\big(x\big)", r"\operatorname{sign}\big(x\big)", "a negative space"),
    (r"\#(w, c)\,N", r"\sharp(w, c) \cdot N", "a count"),
    (r"a\;b", r"a\ b", "a medium space"),
    (r"\text{Var}\,a", r"\text{Var}\ a", "a named function before a letter"),
    (r"\nabla_\theta\,\mathbb{E}[f]", r"\nabla_\theta \mathbb{E}[f]", "a gradient"),
]


@pytest.mark.parametrize("before, after, why", GITHUB, ids=[c[2] for c in GITHUB])
def test_github_safe_formula(before, after, why):
    assert github_math(before) == after, f"expected {after!r} for {before!r} ({why})"


MARKDOWN = [
    ("a) $\\frac{13}{20} = $ **0,65**", "a) $\\frac{13}{20} =$ **0,65**", "no space inside the dollars"),
    ("*À regarder : vers $p = 0$ quand $p$ baisse.*", "*À regarder : vers* $p = 0$ *quand* $p$ *baisse.*",
     "italics split around the formulas"),
    ("*Pour **tous** les $d_h$ tokens*", "*Pour **tous** les* $d_h$ *tokens*", "italics with bold inside"),
    ("soit $4/5 = 80\\,\\%$ ; ensuite", "soit $4/5 = 80$ % ; ensuite", "a percent leaves the formula"),
    ("coûte 0,15 $ ; puis $x$", "coûte 0,15 dollar ; puis $x$", "a currency sign"),
    ("total $3\\,000$ $ et $y$", "total $3\\ 000$ dollars et $y$", "a currency sign after a formula"),
    ("| a | $|x|$ et $\\mathrm{KL}(p \\,\\\\|\\, q)$ |", "| a | $\\vert x\\vert$ et $\\mathrm{KL}(p \\parallel q)$ |",
     "pipes in a table"),
    ("$S[\\pi](s)$", "$S[\\pi] (s)$", "not a Markdown link"),
    ("`$a\\,b$` et ```\n$a\\,b$\n```", "`$a\\,b$` et ```\n$a\\,b$\n```", "code is never touched"),
]


@pytest.mark.parametrize("before, after, why", MARKDOWN, ids=[c[2] for c in MARKDOWN])
def test_markdown_forms(before, after, why):
    assert fix_markdown(before)[0] == after, f"expected {after!r} for {before!r} ({why})"


def test_python_literals_keep_their_escaping():
    source = 'A = r"$w\\,x$"\nB = "$w\\\\,x + 2\\\\,3$"\nC = ("$\\\\eta\\\\," "(y)$")\nD = f"{{$a\\\\,b$}}"\n'
    fixed, _ = fix_python(source)
    ns = {}
    exec(fixed, ns)  # noqa: S102 - a test of generated literals
    assert ns["A"] == "$w \\cdot x$", "expected the raw literal fixed with single backslashes"
    assert ns["B"] == "$w \\cdot x + 2 \\times 3$", "expected the non-raw literal fixed with doubled backslashes"
    assert ns["C"] == "$\\eta \\cdot (y)$", "expected adjacent literals read as one string"
    assert ns["D"] == "{$a \\cdot b$}", "expected the f-string's doubled braces kept"


def test_python_skips_an_edit_found_in_a_code_cell():
    source = 'LABEL = "plt.xlabel(r\'$\\\\mathbf{x}_i$ et plus\')"\n'
    fixed, report = fix_python(source, code_corpus="plt.xlabel(r'$\\mathbf{x}_i$ et plus')")
    assert fixed == source, "expected a string of a code cell left as it is"
    assert report.counts["skipped: code cell"] + report.counts["skipped: code"] >= 1, "expected the skip counted"


def test_figure_labels_get_the_multiplication_rule_only():
    source = 'ax.set_title(r"$\\eta\\,\\mathbf{x}_i$")\n'
    fixed, _ = fix_python(source, github=False)
    assert fixed == 'ax.set_title(r"$\\eta \\cdot \\mathbf{x}_i$")\n', "expected mathtext labels without GitHub forms"


def test_json_strings():
    text = json.dumps({"q": "Dans \\( \\mathrm{KL}(p \\,\\|\\, q) \\), et $w\\,x$"}, ensure_ascii=False)
    fixed, _ = fix_json_text(text)
    assert json.loads(fixed)["q"] == "Dans \\( \\mathrm{KL}(p \\parallel q) \\), et $w \\cdot x$", "expected both delimiters"


def test_notebook_markdown_cells_only():
    nb = {"cells": [{"cell_type": "markdown", "metadata": {}, "source": ["$w\\,x$\n", "fin"]},
                    {"cell_type": "code", "metadata": {}, "source": ["# $w\\,x$\n"], "outputs": [],
                     "execution_count": None}],
          "metadata": {}, "nbformat": 4, "nbformat_minor": 5}
    text = json.dumps(nb, indent=1, ensure_ascii=False) + "\n"
    fixed, _ = fix_notebook_text(text)
    out = json.loads(fixed)
    assert out["cells"][0]["source"] == ["$w \\cdot x$\n", "fin"], "expected the Markdown cell fixed, lines kept"
    assert out["cells"][1]["source"] == ["# $w\\,x$\n"], "expected the code cell untouched"
    assert fixed.count("\n") == text.count("\n"), "expected the same JSON layout"
