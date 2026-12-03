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
    "iint oint Pr det lim limsup liminf sup inf deg dim ker exp gcd bigcup bigcap coprod".split()
)
# Commands that start an operand on the right of ``\,`` (or end one on its left).
OPERAND_COMMANDS = GREEK | set(
    "hat bar tilde vec dot ddot widehat widetilde overline underline check breve acute grave mathbf boldsymbol bm "
    "mathcal mathbb mathsf mathit mathfrak mathscr frac dfrac tfrac cfrac binom dbinom sqrt partial nabla ell "
    "infty hbar imath jmath top star prime emptyset left bigl Bigl biggl Biggl big Big bigg Bigg lVert lvert "
    "langle lfloor lceil operatorname".split()
) | FUNCTIONS
# Commands whose brace group is words or a unit: no product decided inside, none decided against them.
TEXT_COMMANDS = {"text", "mathrm", "textrm", "textbf", "textit", "mbox", "operatorname", "texttt", "textsf"}
# Symbols that are often a function: ``\sigma\,(z)`` is left to a human.
FUNCTION_LIKE = {"f", "g", "h", "F", "G", "L", "\\sigma", "\\phi", "\\varphi", "\\psi", "\\pi", "\\ell", "\\mathcal"}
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
    pos = 0
    while True:
        m = re.compile(r"(`+)").search(text, pos)
        if not m:
            break
        if any(a <= m.start() < b for a, b in spans):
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


def math_segments(text: str) -> list[tuple[int, int]]:
    """(start, end) of the content of each maths segment of a Markdown text (delimiters excluded)."""
    code = _code_spans(text)
    segments = []
    i, n = 0, len(text)
    while i < n:
        inside_code = next((b for a, b in code if a <= i < b), None)
        if inside_code is not None:
            i = inside_code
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
    integral = bool(re.search(r"\\i+nt\b|\\oint\b", seg))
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
        if rkind == "paren":
            return "keep", "function"
        return "ambiguous", f"{lbase} before an operand"
    if rkind == "paren":
        if lbase in ("p", "q", "P") and re.search(r"(?<![A-Za-z\\])[pqP]\s*$", seg[:i].rstrip(" ")):
            return "keep", "function"
        if lbase in FUNCTION_LIKE and re.search(r"(?<![A-Za-z])" + re.escape(lbase) + r"\s*$", seg[:i]):
            return "ambiguous", f"{lbase}\\,( : function applied, or a product?"
    if lkind == "number" and rkind == "number":
        return "times", "two numbers"
    return "cdot", "two operands"


def _replacement(text: str, start: int, end: int, op: str) -> str:
    before = text[start - 1] if start > 0 else " "
    after = text[end] if end < len(text) else " "
    return ("" if before.isspace() else " ") + op + ("" if after.isspace() else " ")


def markdown_edits(text: str, where: str = "") -> tuple[list[Edit], Report]:
    """Edits of a Markdown value (``\\,`` replaced in its maths), and the report."""
    report = Report()
    edits: list[Edit] = []
    covered = set()
    for a, b in math_segments(text):
        seg = text[a:b]
        tr = _text_ranges(seg)
        for m in re.finditer(r"\\,", seg):
            i = m.start()
            if _escaped(seg, i):
                continue
            covered.add(a + i)
            kind, reason = decide(seg, i, tr)
            if kind in ("cdot", "times"):
                op = "\\cdot" if kind == "cdot" else "\\times"
                edits.append(Edit(a + i, a + i + 2, _replacement(text, a + i, a + i + 2, op), kind))
                report.counts[kind] += 1
            elif kind == "keep":
                report.counts["keep:" + reason] += 1
            else:
                report.counts["ambiguous"] += 1
                report.ambiguous.append((where, _context(seg, i), reason))
    # ``\,`` outside the maths (and outside code): reported
    code = _code_spans(text)
    for m in re.finditer(r"\\,", text):
        if m.start() in covered or _escaped(text, m.start()) or any(x <= m.start() < y for x, y in code):
            continue
        report.counts["outside maths"] += 1
        report.ambiguous.append((where, _context(text, m.start()), "\\, outside the maths"))
    return edits, report


def apply_edits(text: str, edits: list[Edit]) -> str:
    for e in sorted(edits, key=lambda e: e.start, reverse=True):
        text = text[: e.start] + e.replacement + text[e.end :]
    return text


def fix_markdown(text: str, where: str = "") -> tuple[str, Report]:
    edits, report = markdown_edits(text, where)
    return apply_edits(text, edits), report


def fix_math(seg: str) -> str:
    """Fix one maths segment (no delimiters): the convenience form the tests use."""
    out, _ = fix_markdown("$" + seg + "$")
    return out[1:-1]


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


def fix_python(source: str, where: str = "") -> tuple[str, Report]:
    report = Report()
    replacements = []  # (src_start, src_end, text)
    for group in _string_groups(source):
        value, spans, raws = "", [], []
        for a, b in group:
            v, sp, raw = _decode_literal(source[a:b])
            value += v
            spans.extend((a + x, a + y) for x, y in sp)
            raws.extend([raw] * len(v))
        if "\\," not in value:
            continue
        line = source.count("\n", 0, group[0][0]) + 1
        edits, rep = markdown_edits(value, f"{where}:{line}")
        report.merge(rep)
        for e in edits:
            src_start, src_end = spans[e.start][0], spans[e.end - 1][1]
            text = e.replacement if raws[e.start] else e.replacement.replace("\\", "\\\\")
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
        if "\\\\," not in raw_body:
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


def fix_text(text: str, path: Path) -> tuple[str, Report]:
    where = path.as_posix()
    suffix = path.suffix
    if suffix == ".py":
        return fix_python(text, where)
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
