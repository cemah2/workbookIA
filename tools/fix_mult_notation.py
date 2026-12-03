#!/usr/bin/env python
"""Make every multiplication explicit in the formulas: ``\\,`` between two operands becomes ``\\cdot``.

    python tools/fix_mult_notation.py FILE...            # rewrite the files in place, print the counts
    python tools/fix_mult_notation.py --dry-run FILE...  # print the counts, write nothing
    python tools/fix_mult_notation.py --check FILE...    # list the occurrences left to a human (exit 1 if any)

Rule (BIBLE §6): the multiplication is always explicit, ``\\cdot`` between symbols (``w \\cdot x``), ``\\times``
between two numbers (``3 \\times 4``). The thin space ``\\,`` stays only as a thousands separator (``3\\,800``),
before a differential (``\\,dx``, ``\\,\\mathrm{d}x``), after an operator-function (``\\log\\,p``, ``\\sum_k\\,w_k``,
``\\mathbb{E}\\,[X]``, ``p\\,(x)``), inside ``\\text{…}`` / ``\\mathrm{…}``, and as a plain spacing where one side is
not an operand (``p \\,\\|\\, q``, ``y\\,|\\,x``, ``5\\,\\text{ms}``, ``x \\,.``).

Only the maths is touched: ``$…$``, ``$$…$$``, ``\\(…\\)`` and ``\\[…\\]`` of a Markdown text, outside code spans and
fenced blocks. File kinds:

- ``.md``, ``.csv``, ``.txt``: the text itself;
- ``.json``: every JSON string (the backslash is written ``\\\\``);
- ``.py``: every string literal (adjacent literals are joined first; raw or not, the replacement is written so that
  the value of the string is right);
- ``.ipynb``: the Markdown cells only (code cells and outputs are never touched).

``--check`` lists what the tool refuses to decide (``AMBIGUOUS``): a function-like symbol before a parenthesis
(``\\sigma\\,(z)``: σ applied to z, or σ times z?), ``\\,d`` followed by a letter outside an integral (differential
or a variable ``d``?), an unknown command on the right, a ``\\,`` outside the maths. They are left as they are.
"""

from __future__ import annotations

import argparse
import io
import json
import re
import sys
import tokenize
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

# ---------------------------------------------------------------------------------------------- vocabulary

GREEK = set(
    "alpha beta gamma delta epsilon varepsilon zeta eta theta vartheta iota kappa lambda mu nu xi pi varpi rho "
    "varrho sigma varsigma tau upsilon phi varphi chi psi omega Gamma Delta Theta Lambda Xi Pi Sigma Upsilon Phi "
    "Psi Omega".split()
)
# Commands after which a thin space is the operator-function spacing (never a product).
FUNCTIONS = set(
    "log ln lg exp sin cos tan sinh cosh tanh arcsin arccos arctan max min arg argmax argmin sqrt sum prod int "
    "iint oint Pr det lim limsup liminf sup inf deg dim ker exp gcd bigcup bigcap coprod nabla".split()
)
# Commands that start an operand on the right of ``\,`` (or end one on its left).
OPERAND_COMMANDS = GREEK | set(
    "hat bar tilde vec dot ddot widehat widetilde overline underline check breve acute grave mathbf boldsymbol bm "
    "mathcal mathbb mathsf mathit mathfrak mathscr frac dfrac tfrac cfrac binom dbinom sqrt partial nabla ell "
    "infty hbar imath jmath top star prime emptyset left bigl Bigl biggl Biggl big Big bigg Bigg lVert lvert "
    "langle lfloor lceil operatorname underbrace overbrace".split()
) | FUNCTIONS
# Commands whose brace group is words or a unit: no product decided inside, none decided against them.
TEXT_COMMANDS = {"text", "mathrm", "textrm", "textbf", "textit", "mbox", "operatorname", "texttt", "textsf"}
# Symbols that are often a function: ``\sigma\,(z)`` is left to a human.
FUNCTION_LIKE = {"f", "g", "h"}
# Words in ``\\text{…}`` / ``\\operatorname{…}`` that name a function: ``\\text{Var}\\,a`` is Var(a), not a product.
TEXT_FUNCTIONS = {"Var", "Cov", "E", "KL", "softmax", "sign", "ReLU", "exp", "log"}
OPENERS_AFTER_LEFT = {"(", "[", "\\{", "|", "\\|", ".", "\\lVert", "\\lvert", "\\langle"}


@dataclass
class Edit:
    start: int  # value positions of the ``\,``
    end: int
    replacement: str  # value text
    kind: str


@dataclass
class Report:
    counts: Counter = field(default_factory=Counter)
    ambiguous: list = field(default_factory=list)  # (where, context, reason)

    def merge(self, other: "Report") -> None:
        self.counts.update(other.counts)
        self.ambiguous.extend(other.ambiguous)


# ---------------------------------------------------------------------------------------------- maths segments


def _code_spans(text: str) -> list[tuple[int, int]]:
    """Spans of fenced code blocks and inline code spans of a Markdown text."""
    spans = []
    for m in re.finditer(r"(?ms)^[ \t]*(```|~~~).*?^[ \t]*\1[^\n]*$", text):
        spans.append((m.start(), m.end()))
    fence_count = len(spans)
    fence_starts = bool(spans)
    pos = 0
    while True:
        m = re.compile(r"(`+)").search(text, pos)
        if not m:
            break
        if fence_starts and any(a <= m.start() < b for a, b in spans[:fence_count]):
            pos = m.end()
            continue
        ticks = m.group(1)
        close = re.compile(r"(?<!`)" + re.escape(ticks) + r"(?!`)").search(text, m.end())
        if not close:
            pos = m.end()
            continue
        spans.append((m.start(), close.end()))
        pos = close.end()
    return spans


CURRENCY = re.compile(r"(?:(?<=\d[ \u00a0\u202f])|(?<=\d\$ )|(?<=\d\*\* ))\$(?=[\s.,;:)!?]|$)")


def _is_currency(text: str, i: int) -> bool:
    """A ``$`` written after an amount (``0,15 $``, ``50 000 $``): a currency sign, never a delimiter."""
    return bool(CURRENCY.match(text, i))


def _currency_edits(text: str, report: Report) -> list[Edit]:
    """``0,15 $`` → ``0,15 dollar``, ``18 $`` → ``18 dollars``: a ``$`` in the prose pairs with a formula's."""
    edits = []
    for m in CURRENCY.finditer(text):
        before = re.sub(r"(\$|\*\*)?[ \u00a0\u202f]$", "", text[: m.start()])
        amount = re.search(r"(?:\d{1,3}(?:(?:\\[ ,]|[ \u00a0\u202f])\d{3})*|\d+)(?:(?:\{,\}|,)\d+)?$", before)
        number = re.sub(r"\\[ ,]|[ \u00a0\u202f]", "", amount.group(0)).replace("{,}", ".").replace(",", ".") if amount else "2"
        value = float(number)
        edits.append(Edit(m.start(), m.end(), "dollar" if value < 2 else "dollars", "currency"))
        report.counts["currency $ → dollars"] += 1
    return edits


def math_segments(text: str) -> list[tuple[int, int]]:
    """(start, end) of the content of each maths segment of a Markdown text (delimiters excluded)."""
    code_end = {}
    for a, b in _code_spans(text):
        code_end[a] = max(b, code_end.get(a, 0))
    segments = []
    i, n = 0, len(text)
    while i < n:
        if i in code_end:
            i = code_end[i]
            continue
        c = text[i]
        if c == "\\" and i + 1 < n and text[i + 1] in "([":
            closer = "\\)" if text[i + 1] == "(" else "\\]"
            j = text.find(closer, i + 2)
            if j != -1:
                segments.append((i + 2, j))
                i = j + 2
                continue
            i += 2
            continue
        if c == "\\" and i + 1 < n:
            i += 2  # an escaped character (``\$``) is not a delimiter
            continue
        if c == "$" and _is_currency(text, i):
            i += 1
            continue
        if c == "$":
            if text.startswith("$$", i):
                j = text.find("$$", i + 2)
                if j != -1:
                    segments.append((i + 2, j))
                    i = j + 2
                    continue
                i += 2
                continue
            j = i + 1
            while j < n:
                if text[j] == "\\":
                    j += 2
                    continue
                if text[j] == "$" or text.startswith("\n\n", j):
                    break
                j += 1
            if j < n and text[j] == "$":
                segments.append((i + 1, j))
                i = j + 1
                continue
        i += 1
    return segments


# ---------------------------------------------------------------------------------------------- one ``\,``


def _match_open_brace(s: str, close: int) -> int:
    depth = 0
    for k in range(close, -1, -1):
        if s[k] == "}" and not _escaped(s, k):
            depth += 1
        elif s[k] == "{" and not _escaped(s, k):
            depth -= 1
            if depth == 0:
                return k
    return -1


def _match_close_brace(s: str, open_: int) -> int:
    depth = 0
    for k in range(open_, len(s)):
        if s[k] == "{" and not _escaped(s, k):
            depth += 1
        elif s[k] == "}" and not _escaped(s, k):
            depth -= 1
            if depth == 0:
                return k
    return -1


def _escaped(s: str, k: int) -> bool:
    count = 0
    while k - 1 - count >= 0 and s[k - 1 - count] == "\\":
        count += 1
    return count % 2 == 1


def _text_ranges(seg: str) -> list[tuple[int, int]]:
    ranges = []
    for m in re.finditer(r"\\(" + "|".join(sorted(TEXT_COMMANDS)) + r")\s*\{", seg):
        close = _match_close_brace(seg, m.end() - 1)
        if close != -1:
            ranges.append((m.end(), close))
    return ranges


def _command_before(s: str, end: int) -> str | None:
    """The command name that ends at ``end`` (``\\alpha`` for ``…\\alpha``), or None."""
    m = re.search(r"\\([A-Za-z]+)$", s[:end])
    if m and not _escaped(s, m.start()):
        return m.group(1)
    return None


def _left(s: str) -> tuple[str, str]:
    """Classify what ends ``s`` (the text left of a ``\\,``): (kind, base).

    kind: ``number`` (a bare number), ``operand``, ``func`` (an operator-function, with its indices),
    ``textgroup`` (a ``\\text{…}`` group), ``none`` (an operator, a relation, a spacing, the start).
    """
    s = s.rstrip(" ")
    had_suffix = False
    # strip indices, exponents and primes: ``w_{jk}``, ``x^2``, ``\sum_k``, ``\mathbf{x}^\top``, ``f'``
    while True:
        if s.endswith("'"):
            s, had_suffix = s[:-1].rstrip(" "), True
            continue
        if s.endswith("}") and not _escaped(s, len(s) - 1):
            o = _match_open_brace(s, len(s) - 1)
            if o > 0 and s[o - 1] in "_^" and not _escaped(s, o - 1):
                s, had_suffix = s[: o - 1].rstrip(" "), True
                continue
        m = re.search(r"([_^])\s*(\\[A-Za-z]+|[A-Za-z0-9*])$", s)
        if m and not _escaped(s, m.start()):
            s, had_suffix = s[: m.start()].rstrip(" "), True
            continue
        break
    if not s:
        return "none", ""
    c = s[-1]
    if c.isdigit():
        m = re.search(r"\d+(?:\{,\}\d+|\.\d+)?(?:\\,\d{3})*$", s)
        before = s[: m.start()] if m else s
        if had_suffix or (before and (before[-1].isalpha() or before[-1] in "_^}")):
            return "operand", c
        return "number", m.group(0) if m else c
    if c.isalpha():
        cmd = _command_before(s, len(s))
        if cmd is not None:
            if cmd in FUNCTIONS:
                return "func", "\\" + cmd
            if cmd in OPERAND_COMMANDS:
                return "operand", "\\" + cmd
            return "none", "\\" + cmd
        return "operand", s[-1]
    if c in ")]!":
        return "operand", c
    if c == "|":
        prev = s[:-1].rstrip(" ")
        if prev.endswith("\\"):  # ``\|`` closing a norm
            p2 = prev[:-1].rstrip(" ")
            return ("operand", "|") if p2 and (p2[-1].isalnum() or p2[-1] in ")}]") else ("none", "|")
        return ("operand", "|") if prev and (prev[-1].isalnum() or prev[-1] in ")}]'") else ("none", "|")
    if c == "}" and not _escaped(s, len(s) - 1):
        o = _match_open_brace(s, len(s) - 1)
        if o == -1:
            return "none", "}"
        inner = s[o + 1 : -1]
        k = o
        # walk back over consecutive groups: ``\frac{a}{b}``
        while k > 0 and s[k - 1] == "}" and not _escaped(s, k - 1):
            k2 = _match_open_brace(s, k - 1)
            if k2 == -1:
                break
            k = k2
        cmd = _command_before(s, k)
        if cmd is None:
            if inner == ",":  # ``0{,}5`` cannot end here (digits follow); a bare ``{,}`` is not an operand
                return "none", "}"
            return "operand", "{}"
        if cmd in TEXT_COMMANDS:
            return "textgroup", "\\" + cmd + "{" + inner + "}"
        if cmd == "mathbb" and inner.strip() == "E":
            return "func", "\\mathbb{E}"
        if cmd in ("mathcal",):
            return "operand", "\\mathcal"
        if cmd in OPERAND_COMMANDS or cmd in {"color", "boxed", "underbrace", "overbrace"}:
            return "operand", "\\" + cmd
        return "none", "\\" + cmd
    return "none", c


def _right(s: str, integral: bool) -> tuple[str, str]:
    """Classify what starts ``s`` (the text right of a ``\\,``): (kind, detail).

    kind: ``number``, ``thousands`` (exactly three digits), ``operand``, ``paren`` (an opening parenthesis or
    bracket), ``differential``, ``text``, ``none``, ``unknown`` (a command the tool does not know).
    """
    s = s.lstrip(" ")
    if not s:
        return "none", ""
    c = s[0]
    if c.isdigit():
        m = re.match(r"\d+", s)
        if len(m.group(0)) == 3 and not s[3:4].isdigit() and not s.startswith("{,}", 3) and not s[3:4] == ".":
            return "thousands", m.group(0)
        return "number", m.group(0)
    if c.isalpha():
        if c == "d" and re.match(r"d[A-Za-z]", s):
            return ("differential", s[:2]) if integral else ("maybe-differential", s[:2])
        if c == "d" and re.match(r"d\s*\\(?!mathrm)[A-Za-z]+", s) and integral:
            return "differential", "d\\…"
        return "operand", c
    if c in "([":
        return "paren", c
    if c == "\\":
        m = re.match(r"\\([A-Za-z]+)", s)
        if not m:
            if s.startswith("\\{"):
                return "paren", "\\{"
            if s.startswith("\\|"):
                return "none", "\\|"
            return "none", s[:2]
        cmd = m.group(1)
        rest = s[m.end() :].lstrip(" ")
        if cmd == "mathrm" and re.match(r"\{\s*d\s*\}", rest):
            return "differential", "\\mathrm{d}"
        if cmd in TEXT_COMMANDS:
            return "text", "\\" + cmd
        if cmd in {"left", "bigl", "Bigl", "biggl", "Biggl", "big", "Big", "bigg", "Bigg"}:
            return ("paren", "\\" + cmd) if rest[:1] in "([" or rest.startswith("\\{") else ("none", "\\" + cmd)
        if cmd in OPERAND_COMMANDS:
            return "operand", "\\" + cmd
        if cmd in NOT_OPERAND_COMMANDS:
            return "none", "\\" + cmd
        return "unknown", "\\" + cmd
    return "none", c


NOT_OPERAND_COMMANDS = set(
    "cdot times div pm mp leq le geq ge neq ne approx sim simeq propto equiv to rightarrow leftarrow Rightarrow "
    "Leftarrow leftrightarrow iff implies mapsto in notin subset subseteq supset cup cap land lor quad qquad "
    "right bigr Bigr biggr Biggr end begin mid parallel ll gg colon ldots cdots dots vdots ddots odot otimes "
    "oplus circ ast setminus perp vert Vert rangle rfloor rceil rVert rvert hfill nonumber tag label underset "
    "overset stackrel newline displaystyle textstyle scriptstyle middle phantom hspace vphantom".split()
)


def _context(seg: str, i: int, width: int = 22) -> str:
    return seg[max(0, i - width) : i + 2 + width].replace("\n", " ")


def decide(seg: str, i: int, text_ranges=None) -> tuple[str, str]:
    """What to do with the ``\\,`` at ``seg[i:i+2]`` of a maths segment: (kind, reason).

    kind: ``cdot``, ``times``, ``keep`` or ``ambiguous``.
    """
    if text_ranges is None:
        text_ranges = _text_ranges(seg)
    if any(a <= i < b for a, b in text_ranges):
        return "keep", "inside \\text"
    integral = bool(re.search(r"\\i+nt(?![A-Za-z])|\\oint(?![A-Za-z])", seg))
    lkind, lbase = _left(seg[:i])
    rkind, rdetail = _right(seg[i + 2 :], integral)
    if rkind == "thousands" and lkind == "number":
        return "keep", "thousands"
    if rkind == "differential":
        return "keep", "differential"
    if lkind == "none" or rkind == "none":
        return "keep", "spacing"
    if lkind == "func":
        return "keep", "function"
    if rkind == "text":
        return "keep", "text on the right"
    if rkind == "maybe-differential":
        return "ambiguous", f"\\,{rdetail} outside an integral: differential or a variable d?"
    if rkind == "unknown":
        return "ambiguous", f"unknown command {rdetail} on the right"
    if lkind == "textgroup":
        word = re.search(r"\{(.*)\}$", lbase).group(1).strip()
        if rkind == "paren" or word in TEXT_FUNCTIONS:
            return "keep", "function"
        return "cdot", "a named quantity times an operand"
    if rkind == "paren":
        if lbase in ("p", "q", "P") and re.search(r"(?<![A-Za-z\\])[pqP]\s*$", seg[:i].rstrip(" ")):
            return "keep", "function"
        if lbase in FUNCTION_LIKE and re.search(r"(?<![A-Za-z])" + re.escape(lbase) + r"\s*$", seg[:i]):
            return "ambiguous", f"{lbase}\\,( : function applied, or a product?"
    if lkind == "number" and rkind == "number":
        return "times", "two numbers"
    if _bold_left(seg[:i]) and _bold_right(seg[i + 2 :]):
        if rkind == "paren":  # ``\mathbf{g}\,(\mathbf{A}\mathbf{x})``: a thin space, not ``\mathbf{g}(…)``
            return "keep", "matrix product before a parenthesis"
        return "matmul", "a matrix product: juxtaposition (\\cdot is the dot product)"
    return "cdot", "two operands"


BOLD = re.compile(r"\\(mathbf|boldsymbol|bm)\b")


def _bold_left(s: str) -> bool:
    """The operand that ends ``s`` is a vector or a matrix (bold, maybe transposed or indexed), or a parenthesis
    that holds one: ``\\mathbf{X}^\\top``, ``\\hat{\\mathbf{X}}``, ``(\\mathbf{A}\\mathbf{x})``."""
    s = s.rstrip(" ")
    # strip indices and exponents
    while True:
        if s.endswith("}") and not _escaped(s, len(s) - 1):
            o = _match_open_brace(s, len(s) - 1)
            if o > 0 and s[o - 1] in "_^":
                s = s[: o - 1].rstrip(" ")
                continue
        m = re.search(r"[_^]\s*(\\[A-Za-z]+|[A-Za-z0-9*])$", s)
        if m:
            s = s[: m.start()].rstrip(" ")
            continue
        break
    if s.endswith("}"):
        o = _match_open_brace(s, len(s) - 1)
        k = o
        while k > 0 and s[k - 1] == "}":
            k = _match_open_brace(s, k - 1)
        m = re.search(r"\\([A-Za-z]+)$", s[:k]) if k > 0 else None
        return bool(m and (m.group(1) in ("mathbf", "boldsymbol", "bm") or BOLD.search(s[o:])))
    if s.endswith(")") or s.endswith("]"):
        depth, k = 0, len(s) - 1
        while k >= 0:
            if s[k] in ")]":
                depth += 1
            elif s[k] in "([":
                depth -= 1
                if depth == 0:
                    break
            k -= 1
        return bool(BOLD.search(s[max(k, 0) :]))
    m = re.search(r"\\(mathbf|boldsymbol|bm)\s*\\?[A-Za-z]+$", s)
    return bool(m)


def _bold_right(s: str) -> bool:
    """The operand that starts ``s`` is a vector or a matrix, or a parenthesis that holds one."""
    s = s.lstrip(" ")
    if re.match(r"\\(mathbf|boldsymbol|bm)\b|\\(hat|tilde|bar|widehat)\s*\{\s*\\(mathbf|boldsymbol)", s):
        return True
    m = re.match(r"(\\underbrace\{|\\left|\\big[lr]?|\\Big[lr]?)?\s*([(\[])", s)
    if m:
        depth = 0
        for k in range(m.start(2), len(s)):
            if s[k] in "([":
                depth += 1
            elif s[k] in ")]":
                depth -= 1
                if depth == 0:
                    return bool(BOLD.search(s[m.start(2) : k]))
    return False


def _replacement(text: str, start: int, end: int, op: str) -> str:
    before = text[start - 1] if start > 0 else " "
    after = text[end] if end < len(text) else " "
    return ("" if before.isspace() else " ") + op + ("" if after.isspace() else " ")


# ---------------------------------------------------------------------------------------------- GitHub-safe maths
#
# GitHub applies the Markdown backslash escapes *inside* ``$…$`` and ``$$…$$`` before MathJax sees the formula
# (``\,`` arrives as ``,``, ``\|`` as ``|``, ``\{`` as ``{``, ``\\`` as ``\``), lets an emphasis started by ``_`` or
# ``*`` run across a formula (which then is not rendered), refuses ``$ x $`` with a space inside the dollars and
# never renders a formula inside ``*italics*`` or a link. Obsidian, Jupyter and Anki protect the maths first, so a
# formula written without these constructs renders the same everywhere: that is what ``github_safe`` writes.
ESCAPE_WORDS = {
    "|": "\\Vert",
    "{": "\\lbrace",
    "}": "\\rbrace",
    "\\": "\\cr",
    "!": "",
    ";": "\\ ",
    ":": "\\ ",
    "#": "\\sharp",
}
PARALLEL = r"\\,\s*\\{1,2}\|\s*\\,"
# Commands whose single-token argument can lose its braces before an index: ``\mathbf{x}_i`` → ``\mathbf x_i``.
UNBRACE_BEFORE_INDEX = {"mathbf", "boldsymbol", "bm", "hat", "bar", "tilde", "vec", "mathcal", "mathbb", "widehat",
                        "widetilde", "dot", "ddot", "check", "breve", "overline"}


def _word_join(replacement: str, following: str) -> str:
    """Add a space after a control word when the next character is a letter (``\\Vert x``, not ``\\Vertx``)."""
    if re.search(r"\\[A-Za-z]+$", replacement) and following[:1].isalnum():
        return replacement + " "
    return replacement


def segment_edits(seg: str, github: bool = True, where: str = "", report: Report | None = None,
                  table: bool = False) -> list[Edit]:
    """Edits of one maths segment (positions relative to ``seg``).

    Always: a ``\\,`` between two operands becomes ``\\cdot`` (``\\times`` between two numbers). With ``github``,
    also the GitHub-safe forms: every other ``\\,`` and every backslash-punctuation escape become a control word
    or a plain space, ``*`` becomes ``\\ast``, and an index ``_`` that follows a punctuation character is made
    unable to open an emphasis.
    """
    report = report if report is not None else Report()
    edits: list[Edit] = []
    text_ranges = _text_ranges(seg)
    in_text = lambda k: any(a <= k < b for a, b in text_ranges)  # noqa: E731
    i, n = 0, len(seg)
    while i < n:
        c = seg[i]
        if c == "\\" and i + 1 < n:
            nxt = seg[i + 1]
            if nxt.isalpha():
                m = re.match(r"\\[A-Za-z]+", seg[i:])
                i += m.end()
                continue
            if nxt == ",":
                edits.extend(_thin_space_edits(seg, i, github, where, report, in_text(i)))
                # a ``\,\|\,`` pattern (``\,\\|\,`` in a table) is consumed whole
                m = re.match(PARALLEL, seg[i:]) if github else None
                i += m.end() if m else 2
                continue
            if github and table and seg.startswith("\\\\|", i):  # ``\\|``: a table's escaped ``\|``
                edits.append(Edit(i, i + 3, _word_join("\\Vert", seg[i + 3 : i + 4]), "escape"))
                report.counts["escape \\|"] += 1
                i += 3
                continue
            if github and nxt in ESCAPE_WORDS and not in_text(i):
                if nxt == "\\" and re.match(r"\\\\\s*\[[^\]]*\]", seg[i:]):  # ``\\[2mm]``: the extra space is dropped
                    m = re.match(r"\\\\\s*\[[^\]]*\]", seg[i:])
                    edits.append(Edit(i, i + m.end(), "\\cr ", "escape"))
                    report.counts["escape \\\\[…]"] += 1
                    i += m.end()
                    continue
                word = _word_join(ESCAPE_WORDS[nxt], seg[i + 2 : i + 3])
                if nxt == "!" and seg[i + 2 : i + 3].isalpha() and re.search(r"\\[A-Za-z]+$", seg[:i]):
                    word = " "
                edits.append(Edit(i, i + 2, word, "escape"))
                report.counts["escape \\" + nxt] += 1
                i += 2
                continue
            if github and nxt == "%" and not in_text(i):
                report.counts["ambiguous"] += 1
                report.ambiguous.append((where, _context(seg, i), "\\% in a formula: GitHub reads a comment"))
            i += 2
            continue
        if github and c == "|" and table and not in_text(i):
            edits.append(Edit(i, i + 1, _word_join("\\vert", seg[i + 1 : i + 2]), "pipe"))
            report.counts["table pipe → \\vert"] += 1
        elif github and c == "]" and seg[i + 1 : i + 2] == "(":
            edits.append(Edit(i + 1, i + 1, " ", "link"))
            report.counts["](: space"] += 1
        elif github and c == "*" and not in_text(i):
            edits.append(Edit(i, i + 1, _word_join("\\ast", seg[i + 1 : i + 2]), "star"))
            report.counts["star"] += 1
        elif github and c == "_" and i > 0 and not in_text(i) and not _escaped(seg, i):
            prev = seg[i - 1]
            replaced_escape = seg[i - 2 : i] in ("\\|", "\\}", "\\{") and not _escaped(seg, i - 2)
            if not prev.isalnum() and not replaced_escape and seg[i + 1 : i + 2] not in ("", " "):
                edits.extend(_index_edits(seg, i, report))
        i += 1
    return edits


def _index_edits(seg: str, i: int, report: Report) -> list[Edit]:
    """``_`` after a punctuation character: unbrace ``\\mathbf{x}_i`` → ``\\mathbf x_i``, else write ``}_ {…}``."""
    if seg[i - 1] == "}" and not _escaped(seg, i - 1):
        o = _match_open_brace(seg, i - 1)
        cmd = _command_before(seg, o) if o > 0 else None
        inner = seg[o + 1 : i - 1]
        if cmd in UNBRACE_BEFORE_INDEX and re.fullmatch(r"[A-Za-z0-9]|\\[A-Za-z]+", inner):
            sep = " " if inner[0].isalnum() else ""
            report.counts["index: unbraced"] += 1
            return [Edit(o, o + 1, sep, "index"), Edit(i - 1, i, "", "index")]
    report.counts["index: spaced"] += 1
    return [Edit(i + 1, i + 1, " ", "index")]


def _thin_space_edits(seg, i, github, where, report, inside_text) -> list[Edit]:
    if inside_text:
        report.counts["keep:inside \\text"] += 1
        if github:
            report.counts["ambiguous"] += 1
            report.ambiguous.append((where, _context(seg, i), "\\, inside \\text{…}: GitHub shows a comma"))
        return []
    if github:
        m = re.match(PARALLEL, seg[i:])
        if m:
            report.counts["github: \\,\\|\\, → \\parallel"] += 1
            return [Edit(i, i + m.end(), _spaced(seg, i, i + m.end(), "\\parallel"), "parallel")]
    kind, reason = decide(seg, i)
    if kind == "matmul":
        report.counts["matmul"] += 1
        before, after = seg[:i], seg[i + 2 :]
        glue = " " if re.search(r"\\[A-Za-z]+$", before) and after[:1].isalpha() else ""
        return [Edit(i, i + 2, glue, "matmul")]
    if kind in ("cdot", "times"):
        report.counts[kind] += 1
        op = "\\cdot" if kind == "cdot" else "\\times"
        return [Edit(i, i + 2, _spaced(seg, i, i + 2, op), kind)]
    if kind == "ambiguous":
        report.counts["ambiguous"] += 1
        report.ambiguous.append((where, _context(seg, i), reason))
        return []
    report.counts["keep:" + reason] += 1
    if not github:
        return []
    after = seg[i + 2 : i + 3]
    if reason == "thousands":
        word = "\\ "
    elif reason == "function":
        before = seg[:i].rstrip(" ")
        if before.endswith("}") and after[:1].isalnum():  # ``\text{Var}\,a`` → ``\text{Var}\ a``
            word = "\\ "
        else:
            word = " " if (re.search(r"[A-Za-z]$", before) and after.isalpha()) or re.search(r"\\[A-Za-z]+$", before) else ""
    elif reason == "text on the right":
        word = "\\ "
    else:  # differential, spacing
        word = _word_join("\\thinspace", after)
    report.counts["github: kept \\, → " + (word.strip() or "nothing")] += 1
    return [Edit(i, i + 2, word, "thin")]


def _spaced(seg: str, start: int, end: int, op: str) -> str:
    return _replacement(seg, start, end, op)


def markdown_edits(text: str, where: str = "", github: bool = True) -> tuple[list[Edit], Report]:
    """Edits of a Markdown value (its maths made explicit and GitHub-safe), and the report."""
    report = Report()
    edits: list[Edit] = []
    covered = set()
    segments = math_segments(text)
    for a, b in segments:
        seg = text[a:b]
        covered.update(range(a, b))
        line_start = text.rfind("\n", 0, a) + 1
        table = text[line_start:a].lstrip().startswith("|")
        inline = text[a - 1 : a] == "$" and text[a - 2 : a] != "$$"
        percent = re.search(r"\s*(\\,)?\s*\\%\s*$", seg) if github and inline else None
        if percent:
            # ``$x \approx 14\,\%$`` → ``$x \approx 14$ %``: GitHub reads ``%`` as a TeX comment
            edits.append(Edit(a + percent.start(), b + 1, "$ %", "percent"))
            report.counts["percent moved out"] += 1
            seg = seg[: percent.start()]
        for e in segment_edits(seg, github, where, report, table):
            edits.append(Edit(a + e.start, a + e.end, e.replacement, e.kind))
        if github and inline:
            # ``$x = $`` → ``$x =$``: GitHub wants no space just inside the dollars
            lead = len(seg) - len(seg.lstrip())
            trail = 0 if percent else len(seg) - len(seg.rstrip())
            if lead and lead < len(seg):
                edits.append(Edit(a, a + lead, "", "dollar space"))
                report.counts["dollar space"] += 1
            if trail and trail < len(seg):
                edits.append(Edit(b - trail, b, "", "dollar space"))
                report.counts["dollar space"] += 1
            if "&" in seg:
                report.counts["ambiguous"] += 1
                report.ambiguous.append((where, _context(text, a), "& in an inline formula: GitHub does not render it"))
    if github:
        edits.extend(_italic_edits(text, segments, report, where))
        edits.extend(_currency_edits(text, report))
    # ``\,`` outside the maths (and outside code): reported
    code = _code_spans(text)
    for m in re.finditer(r"\\,", text):
        if m.start() in covered or _escaped(text, m.start()) or any(x <= m.start() < y for x, y in code):
            continue
        report.counts["outside maths"] += 1
        report.counts["ambiguous"] += 1
        report.ambiguous.append((where, _context(text, m.start()), "\\, outside the maths"))
    return edits, report


def _italic_edits(text: str, segments, report: Report, where: str) -> list[Edit]:
    """``*a $x$ b*`` → ``*a* $x$ *b*``: GitHub never renders a formula inside italics."""
    masked = list(text)
    def bounds(a, b):
        """Outer (start, end) of a formula, delimiters included."""
        if text[a - 2 : a] in ("$$", "\\(", "\\["):
            return a - 2, b + 2
        return a - 1, b + 1

    for a, b in segments:
        start, end = bounds(a, b)
        for k in range(start, end):
            if 0 <= k < len(masked) and masked[k] not in "\n":
                masked[k] = "$" if k in (start, end - 1) else "x"
    for a, b in _code_spans(text):
        for k in range(a, b):
            if masked[k] != "\n":
                masked[k] = "c"
    masked = "".join(masked)
    masked = re.sub(r"\*\*(?=\S)(.+?)(?<=\S)\*\*", lambda m: "BB" + m.group(1) + "BB", masked)
    edits = []
    for m in re.finditer(r"(?<![*\w\\])\*(?![*\s])([^*\n]+?)(?<![\s*\\])\*(?![*\w])", masked):
        inner_start, inner_end = m.start(1), m.end(1)
        if "$" not in masked[inner_start:inner_end]:
            continue
        maths = [(a, b) for a, b in segments if inner_start <= bounds(a, b)[0] and bounds(a, b)[1] <= inner_end]
        if not any(text[a - 1] == "$" for a, b in maths):  # ``\(…\)`` is not GitHub maths: nothing to rescue
            continue
        if not maths:
            continue
        # pieces of text between the formulas; each one with a letter keeps its italics
        pieces, cursor = [], inner_start
        for a, b in maths:
            open_, close = bounds(a, b)
            pieces.append((cursor, open_))
            cursor = close
        pieces.append((cursor, inner_end))
        edits.append(Edit(m.start(), m.start() + 1, "", "italics"))
        edits.append(Edit(m.end() - 1, m.end(), "", "italics"))
        for p, q in pieces:
            chunk = text[p:q]
            core = chunk.strip()
            if not re.search(r"\w", core):
                continue
            s = p + (len(chunk) - len(chunk.lstrip()))
            e = q - (len(chunk) - len(chunk.rstrip()))
            edits.append(Edit(s, s, "*", "italics"))
            edits.append(Edit(e, e, "*", "italics"))
        report.counts["italics split"] += 1
    return edits


def apply_edits(text: str, edits: list[Edit]) -> str:
    for e in sorted(edits, key=lambda e: (e.start, e.end), reverse=True):
        text = text[: e.start] + e.replacement + text[e.end :]
    return text


def fix_markdown(text: str, where: str = "", github: bool = True) -> tuple[str, Report]:
    edits, report = markdown_edits(text, where, github)
    return apply_edits(text, edits), report


def fix_math(seg: str) -> str:
    """Multiplication only, on one maths segment (no delimiters): ``w\\,x`` → ``w \\cdot x``."""
    out, _ = fix_markdown("$" + seg + "$", github=False)
    return out[1:-1]


def github_math(seg: str) -> str:
    """Multiplication and GitHub-safe forms, on one maths segment (no delimiters)."""
    return apply_edits(seg, segment_edits(seg, github=True))


# ---------------------------------------------------------------------------------------------- Python sources


def _decode_literal(src: str) -> tuple[str, list[tuple[int, int]], bool]:
    """Value of a Python string literal and, for each value character, its (start, end) in ``src``.

    Returns (value, spans, raw). Escapes of a non-raw literal map to their source span; ``{{`` of an f-string maps
    to one ``{``.
    """
    m = re.match(r"([A-Za-z]*)('''|\"\"\"|'|\")", src)
    prefix, quote = m.group(1).lower(), m.group(2)
    raw, fstr = "r" in prefix, "f" in prefix
    body_start, body_end = m.end(), len(src) - len(quote)
    value, spans = [], []
    k = body_start
    simple = {"\\": "\\", "'": "'", '"': '"', "n": "\n", "t": "\t", "r": "\r", "a": "\a", "b": "\b", "f": "\f",
              "v": "\v", "0": "\0"}
    while k < body_end:
        ch = src[k]
        if fstr and ch in "{}" and src[k : k + 2] in ("{{", "}}"):
            value.append(ch)
            spans.append((k, k + 2))
            k += 2
            continue
        if ch == "\\" and not raw and k + 1 < body_end:
            nxt = src[k + 1]
            if nxt == "\n":
                k += 2
                continue
            if nxt in simple and not (nxt == "0" and src[k + 2 : k + 3].isdigit()):
                value.append(simple[nxt])
                spans.append((k, k + 2))
                k += 2
                continue
            if nxt == "x":
                value.append(chr(int(src[k + 2 : k + 4], 16)))
                spans.append((k, k + 4))
                k += 4
                continue
            if nxt in "uU":
                width = 4 if nxt == "u" else 8
                value.append(chr(int(src[k + 2 : k + 2 + width], 16)))
                spans.append((k, k + 2 + width))
                k += 2 + width
                continue
            if nxt == "N":
                close = src.index("}", k)
                import unicodedata

                value.append(unicodedata.lookup(src[k + 3 : close]))
                spans.append((k, close + 1))
                k = close + 1
                continue
            if nxt in "01234567":
                mo = re.match(r"[0-7]{1,3}", src[k + 1 :])
                value.append(chr(int(mo.group(0), 8)))
                spans.append((k, k + 1 + len(mo.group(0))))
                k += 1 + len(mo.group(0))
                continue
            # invalid escape: both characters stay
            value.append("\\")
            spans.append((k, k + 1))
            k += 1
            continue
        value.append(ch)
        spans.append((k, k + 1))
        k += 1
    return "".join(value), spans, raw


def _string_groups(source: str) -> list[list[tuple[int, int]]]:
    """Groups of adjacent string literals (implicit concatenation), as (start, end) offsets in ``source``."""
    lines = source.splitlines(keepends=True)
    offsets = [0]
    for line in lines:
        offsets.append(offsets[-1] + len(line))

    def off(pos):
        return offsets[pos[0] - 1] + pos[1]

    groups, current = [], []
    fstart, depth = None, 0
    for tok in tokenize.generate_tokens(io.StringIO(source).readline):
        name = tokenize.tok_name[tok.type]
        if name == "FSTRING_START":
            if depth == 0:
                fstart = off(tok.start)
            depth += 1
            continue
        if name == "FSTRING_END":
            depth -= 1
            if depth == 0:
                current.append((fstart, off(tok.end)))
            continue
        if depth:
            continue
        if name == "STRING":
            current.append((off(tok.start), off(tok.end)))
        elif name in ("NL", "COMMENT"):
            continue
        else:
            if current:
                groups.append(current)
            current = []
    if current:
        groups.append(current)
    return groups


REGEX_HINT = re.compile(r"\(\?P[<=]|\(\?[:=!]|\\[swdSWD][*+?]|\[\^")


CODE_LINE = re.compile(
    r"^\s*(def \w+\(|class \w+|import \w|from [\w.]+ import |for \w[\w, ]* in |if .*:\s*$|with .*:\s*$|return\b|"
    r"print\(|plt\.|ax\.|axes\[|fig\.|wb\.\w+\(|[A-Za-z_][\w.]*(\[[^\]]*\])?\s*=[^=]|#  )"
)


def code_like(value: str) -> bool:
    """A string with a line of Python outside a fenced block: code (a cell, a ``mistakes`` dict), not Markdown."""
    text = re.sub(r"(?ms)^```.*?^```", "", value)
    return any(CODE_LINE.match(line) for line in text.splitlines())


def fix_python(source: str, where: str = "", github: bool = True, code_corpus: str = "") -> tuple[str, Report]:
    """Every string literal of a Python source (adjacent literals joined), as Markdown.

    ``code_corpus``: the code cells of the notebooks; an edit whose surroundings appear there belongs to a code
    cell (a matplotlib label of a builder's code string) and is skipped, since code cells are never touched.
    """
    report = Report()
    replacements = []  # (src_start, src_end, text)
    for group in _string_groups(source):
        value, spans, raws, owner = "", [], [], []
        for index, (a, b) in enumerate(group):
            v, sp, raw = _decode_literal(source[a:b])
            value += v
            spans.extend((a + x, a + y) for x, y in sp)
            raws.extend([raw] * len(v))
            owner.extend([index] * len(v))
        if "$" not in value and "\\(" not in value and "\\[" not in value:
            continue
        line = source.count("\n", 0, group[0][0]) + 1
        if REGEX_HINT.search(value):  # a regular expression: ``$`` is an anchor, ``*`` a quantifier
            report.counts["skipped: regular expression"] += 1
            continue
        if code_like(value):  # the source of a code cell (or a fragment of one): never touched
            report.counts["skipped: code"] += 1
            continue
        edits, rep = markdown_edits(value, f"{where}:{line}", github)
        if code_corpus and edits:
            kept = []
            for e in edits:
                window = value[max(0, e.start - 12) : e.end + 12]
                if len(window) >= 16 and window in code_corpus:
                    report.counts["skipped: code cell"] += 1
                    continue
                kept.append(e)
            edits = kept
        report.merge(rep)
        for e in edits:
            if e.start == e.end:
                src_start = src_end = spans[e.start][0] if e.start < len(spans) else spans[-1][1]
                raw = raws[min(e.start, len(raws) - 1)]
            else:
                if owner[e.start] != owner[e.end - 1]:
                    report.counts["ambiguous"] += 1
                    report.ambiguous.append((f"{where}:{line}", value[e.start : e.end], "edit across two literals"))
                    continue
                src_start, src_end = spans[e.start][0], spans[e.end - 1][1]
                raw = raws[e.start]
            text = e.replacement if raw else e.replacement.replace("\\", "\\\\")
            replacements.append((src_start, src_end, text))
    for a, b, t in sorted(replacements, reverse=True):
        source = source[:a] + t + source[b:]
    return source, report


# ---------------------------------------------------------------------------------------------- other files


def fix_json_text(text: str, where: str = "") -> tuple[str, Report]:
    """JSON: every string literal, decoded, fixed, and written back with the same escapes elsewhere."""
    report = Report()
    out, last = [], 0
    for m in re.finditer(r'"((?:[^"\\]|\\.)*)"', text):
        raw_body = m.group(1)
        if "$" not in raw_body and "\\\\(" not in raw_body and "\\\\[" not in raw_body:
            continue
        value = json.loads(m.group(0))
        fixed, rep = fix_markdown(value, where)
        report.merge(rep)
        if fixed != value:
            encoded = json.dumps(fixed, ensure_ascii="\\u" in raw_body)
            out.append(text[last : m.start()])
            out.append(encoded)
            last = m.end()
    out.append(text[last:])
    return "".join(out), report


def fix_notebook_text(text: str, where: str = "") -> tuple[str, Report]:
    """Markdown cells of a notebook; the JSON is rewritten the way ``nbbuild.write_notebook`` writes it."""
    report = Report()
    nb = json.loads(text)
    changed = False
    for index, cell in enumerate(nb.get("cells", [])):
        if cell.get("cell_type") != "markdown":
            continue
        source = cell["source"]
        joined = "".join(source) if isinstance(source, list) else source
        fixed, rep = fix_markdown(joined, f"{where}#cell{index}")
        report.merge(rep)
        if fixed != joined:
            cell["source"] = fixed.splitlines(keepends=True) if isinstance(source, list) else fixed
            changed = True
    if not changed:
        return text, report
    return _dump_like(nb, text), report


def _dump_like(nb: dict, original: str) -> str:
    """Serialise ``nb`` with the formatting of ``original`` (indent and ascii guessed, as nbformat writes)."""
    for indent in (1, 2):
        for ascii_ in (False, True):
            again = json.dumps(json.loads(original), indent=indent, ensure_ascii=ascii_, sort_keys=True)
            if again.rstrip("\n") == original.rstrip("\n"):
                return json.dumps(nb, indent=indent, ensure_ascii=ascii_, sort_keys=True) + (
                    "\n" if original.endswith("\n") else ""
                )
            again = json.dumps(json.loads(original), indent=indent, ensure_ascii=ascii_)
            if again.rstrip("\n") == original.rstrip("\n"):
                return json.dumps(nb, indent=indent, ensure_ascii=ascii_) + ("\n" if original.endswith("\n") else "")
    raise ValueError("unknown notebook formatting: cannot rewrite it byte for byte")


def _is_figure_source(path: Path) -> bool:
    """matplotlib's mathtext draws these labels: the multiplication rule only, no GitHub forms."""
    return path.suffix == ".py" and re.match(r"(figures|anim)_", path.name) is not None


_CODE_CORPUS: str | None = None


def code_corpus() -> str:
    """The code cells of every notebook of the repository (learner's space excluded)."""
    global _CODE_CORPUS
    if _CODE_CORPUS is None:
        parts = []
        for nb_path in sorted(ROOT.glob("**/*.ipynb")):
            rel = nb_path.relative_to(ROOT).as_posix()
            if rel.startswith(("mon_travail/", ".git/")) or "/.ipynb_checkpoints/" in rel:
                continue
            try:
                nb = json.loads(nb_path.read_text(encoding="utf-8"))
            except (ValueError, OSError):
                continue
            for cell in nb.get("cells", []):
                if cell.get("cell_type") == "code":
                    src = cell.get("source", "")
                    parts.append("".join(src) if isinstance(src, list) else src)
        _CODE_CORPUS = "\n\x00\n".join(parts)
    return _CODE_CORPUS


def fix_text(text: str, path: Path) -> tuple[str, Report]:
    where = path.as_posix()
    suffix = path.suffix
    if suffix == ".py":
        if _is_figure_source(path):
            return fix_python(text, where, github=False)
        return fix_python(text, where, github=True, code_corpus=code_corpus())
    if suffix == ".json":
        return fix_json_text(text, where)
    if suffix == ".ipynb":
        return fix_notebook_text(text, where)
    return fix_markdown(text, where)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("files", nargs="+", type=Path)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--check", action="store_true", help="list what is left to a human; write nothing")
    mode.add_argument("--dry-run", action="store_true", help="print the counts; write nothing")
    args = parser.parse_args(argv)
    total = Report()
    changed_files = 0
    for path in args.files:
        text = path.read_text(encoding="utf-8")
        try:
            rel = path.resolve().relative_to(ROOT)
        except ValueError:
            rel = path
        fixed, report = fix_text(text, Path(rel))
        total.merge(report)
        if fixed != text:
            changed_files += 1
            if not (args.check or args.dry_run):
                path.write_text(fixed, encoding="utf-8")
    if args.check:
        todo = total.counts["cdot"] + total.counts["times"]
        for where, context, reason in total.ambiguous:
            print(f"AMBIGUOUS {where}: …{context}… ({reason})")
        if todo:
            print(f"TO FIX: {todo} \\, between two operands (run without --check)")
        return 1 if (total.ambiguous or todo) else 0
    for key, value in sorted(total.counts.items()):
        print(f"{key}: {value}")
    print(f"files changed: {changed_files}{' (dry run)' if args.dry_run else ''}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
