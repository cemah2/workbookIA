#!/usr/bin/env python
"""Build the A4 poster of each part (I to VI): ``annexes/posters/partie_N.svg`` and its ``.png`` render.

    python tools/build_posters.py            # writes the twelve files
    python tools/build_posters.py --check    # exit 1 if a file would change (nothing written)

One page to print and pin above the desk, generated from what already exists, never drawn by hand:

- **the formulas**: 10 to 15 rows of the table « Fiche d'une page » of ``checkpoints/partie_N/05_synthese.md``,
  chosen by their notion name in ``POSTERS`` (the build fails if a name disappears from the synthesis), rendered
  with matplotlib's mathtext (``MATHTEXT`` rewrites the few LaTeX commands mathtext lacks);
- **five key pictures**: existing PNG files of ``chapitres/*/figures/`` (or the PNG twin of a GIF), never a new
  figure; the flashcard images ``anki_*.png`` are excluded (they hide their answer);
- **the mylearn functions of the part**, with a short signature (the parameters without default value, ``…`` when
  there are optional ones), read from the contracts ``docs/syllabus/data/chXX.json`` of the chapters of the part
  (``cpN.json``) and of the bonus chapters the formula table cites (B5 and B8 for part VI, 2026 order);
- **the line of the chapters** of the part, short titles from the same contracts.

Charter of ``docs/VISUELS.md``: style, ink, muted text and palette of ``wb.plot``, DejaVu Sans. Deterministic: the
SVG carries no date and fixed ids (``svg.hashsalt``), the PNG no software tag; two runs write the same bytes
(``tests/infra/test_posters.py``).
"""

from __future__ import annotations

import argparse
import ast
import io
import json
import re
import sys
from dataclasses import dataclass
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.image import imread  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from wb import plot as wbplot  # noqa: E402

OUT = ROOT / "annexes" / "posters"
DATA = ROOT / "docs" / "syllabus" / "data"
ROMAN = {1: "I", 2: "II", 3: "III", 4: "IV", 5: "V", 6: "VI"}
INK, MUTED, GRID = wbplot.TEXT, wbplot.TEXT_MUTED, wbplot.GRID
ACCENT = wbplot.CATEGORICAL[0]

PAGE_W, PAGE_H = 8.27, 11.69          # A4 portrait, inches
MARGIN = 0.42
PNG_DPI = 150                          # 1240 × 1754 px: sharp on screen, readable printed; the SVG stays vector
SVG_IMAGE_DPI = 200                    # resolution of the pictures embedded in the SVG


@dataclass(frozen=True)
class Poster:
    formulas: tuple[str, ...]                        # notion names, as in the synthesis table
    figures: tuple[tuple[str, str], ...]             # (path from chapitres/, caption)


POSTERS = {
    1: Poster(
        formulas=("Variance, écart-type", "z-score", "Corrélation", "Règle de Bayes", "Precision", "Recall", "F1",
                  "Dérivée centrée", "Pas de descente", "Entropie", "Cross-entropy", "Divergence KL", "Perplexité",
                  "Score de Brier"),
        figures=(("ch02_stats/figures/bootstrap.png", "Le bootstrap : rééchantillonner avec remise (ch. 2)"),
                 ("ch03_probabilites/figures/roc_pr.png", "Courbes ROC et precision-recall (ch. 3)"),
                 ("ch04_bayes/figures/depistage_10000.png", "Bayes sur 10 000 personnes : la prévalence (ch. 4)"),
                 ("ch05_courbes/figures/pas_descente.png", "Des pas qui suivent la pente (ch. 5)"),
                 ("ch06_information/figures/cross_entropie.png", "Entropie, cross-entropy et KL (ch. 6)")),
    ),
    2: Poster(
        formulas=("Nombre de classifieurs", "Inertie", "Silhouette", "Erreur type d'une accuracy",
                  "Optimisme de la sélection", "Validation croisée", "$R^2$", "Seuillage doux (Lasso)",
                  "Biais et variance", "Perceptron", "Règle du perceptron", "Moyenne incrémentale"),
        figures=(("ch07_classification/figures/kmeans_lloyd.png", "L'algorithme de Lloyd, pas à pas (ch. 7)"),
                 ("ch08_train_test/figures/decoupages.png", "Entraînement, validation, test (ch. 8)"),
                 ("ch09_overfitting/figures/courbes_erreur.png", "Les courbes d'erreur (ch. 9)"),
                 ("ch09_overfitting/figures/biais_variance.png", "Biais et variance (ch. 9)"),
                 ("ch10_neurones/figures/neurone.png", "Un neurone artificiel (ch. 10)")),
    ),
    3: Poster(
        formulas=("Min-max", "Distance euclidienne, kNN", "Noyau", "Gini", "Entropie d'un nœud", "Gain d'un split",
                  "Vote majoritaire", "Bootstrap", "Variance d'une moyenne corrélée", "Gradient boosting",
                  "Probabilité de tirer une bonne zone", "Seuil de coût minimal", "Poids des classes"),
        figures=(("ch12_preparation/figures/regle_or.png", "La règle d'or : ajuster sur l'entraînement seul (ch. 12)"),
                 ("ch13_classifieurs/figures/svm_marge.png", "Le SVM et sa marge (ch. 13)"),
                 ("ch13_classifieurs/figures/arbre_rectangles.png", "Un arbre découpe en rectangles (ch. 13)"),
                 ("ch14_ensembles/figures/gradient_boosting.png", "Le gradient boosting corrige les résidus (ch. 14)"),
                 ("ch15_sklearn/figures/pipeline_cv.png", "Un pipeline dans la validation croisée (ch. 15)")),
    ),
    4: Poster(
        formulas=("Couche dense", "Nombre de paramètres", "ReLU et ses variantes", "Sigmoïde et tanh",
                  "Softmax stable", "Cross-entropy sur les logits", "Descente de gradient", "Momentum (PyTorch)",
                  "AdamW", "Clipping par la norme globale", "Dropout inversé", "Pénalité L2",
                  "Connexion résiduelle"),
        figures=(("ch16_feedforward/figures/passe_avant.png", "La passe avant, couche par couche (ch. 16)"),
                 ("ch17_activations/figures/famille_relu.png", "La famille ReLU (ch. 17)"),
                 ("ch18_backprop/figures/deux_passes.png", "Passe avant, passe arrière (ch. 18)"),
                 ("ch19_optimiseurs/figures/paysages.png", "Les optimiseurs sur trois paysages (ch. 19)"),
                 ("ch20_deep_learning/figures/residuel.png", "La connexion résiduelle (ch. 20)")),
    ),
    5: Poster(
        formulas=("Taille de sortie", "Corrélation croisée", "Paramètres d'une convolution", "Champ récepteur",
                  "Convolution transposée", "Cellule RNN", "Paramètres récurrents", "Température", "Perplexité",
                  "Cross-entropy sur les logits", "Mises à jour", "Coût d'une convolution"),
        figures=(("ch21_cnn/figures/anim_noyau_glisse.png", "Un noyau glisse sur l'image (ch. 21)"),
                 ("ch21_cnn/figures/padding_stride.png", "Padding et stride (ch. 21)"),
                 ("ch22_rnn/figures/deroulement.png", "Un RNN déroulé dans le temps (ch. 22)"),
                 ("ch23_pytorch_1/figures/pipeline.png", "Du dataset au modèle sauvegardé (ch. 23)"),
                 ("ch24_pytorch_2/figures/bloc_residuel.png", "Un bloc résiduel (ch. 24)")),
    ),
    6: Poster(
        formulas=("Reparamétrisation", "KL gaussienne", "Retour actualisé", "Q-learning", "SARSA", "Bellman",
                  "Losses d'un GAN", "Discriminateur optimal", "Distance de Wasserstein 1D", "Matrice de Gram",
                  "Forme fermée du bruitage", "Cible DQN", "Objectif clippé de PPO", "Référence majoritaire"),
        figures=(("ch25_autoencodeurs/figures/reparametrisation.png", "La reparamétrisation du VAE (ch. 25)"),
                 ("ch27_gan/figures/jeu_gan.png", "Le jeu du générateur et du discriminateur (ch. 27)"),
                 ("b5_diffusion/figures/chaine.png", "Bruiter puis débruiter pas à pas (B5)"),
                 ("ch26_rl/figures/mise_a_jour_q.png", "Une mise à jour du Q-learning (ch. 26)"),
                 ("b8_rl_moderne/figures/clip_ppo.png", "Le clip de PPO (B8)")),
    ),
}

# LaTeX commands that mathtext (matplotlib 3.10) does not know, and their mathtext spelling.
MATHTEXT = [(r"\underbrace{\textstyle\sum_{\text{pixels}} \text{BCE}}_{\text{rec}}", r"\sum_{\text{pixels}} \text{BCE}"),
            (r"\lVert", r"\Vert"), (r"\rVert", r"\Vert"), (r"\lvert", "|"), (r"\rvert", "|"),
 (r"\bmod", r"\ \mathrm{mod}\ "), (r"\big(", "("), (r"\big)", ")"),
            (r"\textstyle", ""), (r"\ge", r"\geq"), (r"\le", r"\leq")]


# --- sources ------------------------------------------------------------------------------------------------------
def formula_table(n: int) -> dict[str, dict]:
    """Rows of the table « Fiche d'une page » of a synthesis, by notion name."""
    text = (ROOT / "checkpoints" / f"partie_{n}" / "05_synthese.md").read_text(encoding="utf-8")
    match = re.search(r"^## \d+\. Fiche d'une page[^\n]*\n(.*?)\n## ", text, re.S | re.M)
    if not match:
        raise SystemExit(f"partie_{n}/05_synthese.md: no section « Fiche d'une page »")
    rows = {}
    for line in match.group(1).splitlines():
        if not re.match(r"\| \d+ \|", line):
            continue
        cells = [c.strip() for c in re.split(r"(?<!\\)\|", line.strip())[1:-1]]
        rows[cells[1]] = {"notion": cells[1], "formula": cells[2], "chapters": cells[4]}
    return rows


def mathtext(cell: str) -> str:
    """A Markdown cell (text and $…$) as a matplotlib string: no Markdown marks, LaTeX that mathtext parses."""
    cell = cell.replace("**", "").replace("`", "")

    def fix(match: re.Match) -> str:
        math = match.group(1)
        # the GitHub-safe forms of the syntheses (BIBLE §6), back to what mathtext reads
        math = re.sub(r"\\(mathbf|boldsymbol|hat|bar|tilde|vec|mathcal|mathbb|widehat|dot|ddot) ?(\\[A-Za-z]+|\w)",
                      r"\\\1{\2}", math)
        for word, short in ((r"\thinspace", r"\,"), (r"\lbrace", r"\{"), (r"\rbrace", r"\}"), (r"\ast", "*")):
            math = re.sub(re.escape(word) + r"(?![A-Za-z]) ?", lambda _m, short=short: short, math)
        math = re.sub(r"(\\mathbf\{\w\}|\b\w) \\mathrel\{\+\}=", r"\1 \\leftarrow \1 +", math)   # w += … → w ← w + …
        for old, new in MATHTEXT:
            if old in (r"\ge", r"\le"):
                math = re.sub(re.escape(old) + r"(?![a-zA-Z])", lambda _m, new=new: new, math)
            else:
                math = math.replace(old, new)
        math = re.sub(r"\\frac(\d)(\d)", r"\\frac{\1}{\2}", math)   # \frac14 → \frac{1}{4}
        return f"${math}$"

    return re.sub(r"\$(.+?)\$", fix, cell)


def contract(chapter: str) -> dict:
    name = chapter.zfill(2) if chapter.isdigit() else chapter
    return json.loads((DATA / f"ch{name}.json").read_text(encoding="utf-8"))


def part_chapters(n: int, table: dict[str, dict]) -> list[str]:
    """The chapters of the checkpoint, then the bonus chapters its formula table cites (2026 order)."""
    chapters = list(json.loads((DATA / f"cp{n}.json").read_text(encoding="utf-8"))["chapters"])
    for row in table.values():
        for ch in re.findall(r"B\d+", row["chapters"]):
            if ch not in chapters:
                chapters.append(ch)
    return chapters


def short_title(title: str) -> str:
    return re.split(r" : | \(", title)[0]


def short_signature(signature: str) -> str:
    """``def f(x: T, y: T = 1) -> R`` → ``f(x, …)``: the parameters without default value, ``…`` for the rest."""
    signature = signature.strip()
    two_lines = re.match(r"class (\w+):\s*def __init__\((.*)$", signature, re.S)   # « class C:\n def __init__(…) »
    if two_lines:
        signature = f"class {two_lines.group(1)}({two_lines.group(2)}"
    source = re.sub(r"^class ", "def ", signature)
    source = re.sub(r"\)\s*$", ") -> None", source) if "->" not in source else source
    node = ast.parse(source + ": pass").body[0]
    args = node.args
    positional = args.posonlyargs + args.args
    required = [a.arg for a in positional[:len(positional) - len(args.defaults)] if a.arg not in ("self", "cls")]
    required += [a.arg for a, d in zip(args.kwonlyargs, args.kw_defaults) if d is None]
    optional = len(args.defaults) + sum(d is not None for d in args.kw_defaults) + bool(args.vararg or args.kwarg)
    inside = ", ".join(required + (["…"] if optional else []))
    return f"{node.name}({inside})"


def mylearn_functions(chapters: list[str]) -> list[tuple[str, list[str]]]:
    """(module header, short signatures) for every mylearn file of these chapters; ``f`` and ``f_derivative`` share
    one line."""
    blocks = []
    for ch in chapters:
        for module in contract(ch)["mylearn"]:
            if module["file"].startswith("_"):
                continue
            sigs = [short_signature(a["signature"]) for a in module["api"]]
            names = [s.split("(")[0] for s in sigs]
            lines = []
            for sig, name in zip(sigs, names):
                if name.endswith("_derivative") and name[:-len("_derivative")] in names:
                    continue
                lines.append(sig + (" · _derivative" if f"{name}_derivative" in names else ""))
            if lines:
                label = f"ch. {ch}" if ch[0].isdigit() else ch
                blocks.append((f"{module['file']} · {label}", lines))
    return blocks


# --- drawing ------------------------------------------------------------------------------------------------------
class Page:
    """An A4 figure addressed in inches from the top-left corner."""

    def __init__(self):
        self.fig = plt.figure(figsize=(PAGE_W, PAGE_H), facecolor="white")
        self.renderer = self.fig.canvas.get_renderer()

    def text(self, x: float, y: float, s: str, **kw):
        kw.setdefault("color", INK)
        kw.setdefault("va", "top")
        return self.fig.text(x / PAGE_W, 1 - y / PAGE_H, s, **kw)

    def width(self, artist) -> float:
        return artist.get_window_extent(self.renderer).width / self.fig.dpi

    def height(self, artist) -> float:
        return artist.get_window_extent(self.renderer).height / self.fig.dpi

    def hline(self, x0: float, x1: float, y: float, color: str = GRID, lw: float = 0.8) -> None:
        self.fig.add_artist(plt.Line2D([x0 / PAGE_W, x1 / PAGE_W], [1 - y / PAGE_H] * 2, color=color, lw=lw))

    def image(self, path: Path, x: float, y: float, w: float, h: float) -> tuple[float, float]:
        """The picture fitted in the box (x, y, w, h), centred horizontally, top-aligned; returns its size."""
        pixels = imread(path)
        ratio = pixels.shape[1] / pixels.shape[0]
        iw, ih = (w, w / ratio) if w / ratio <= h else (h * ratio, h)
        ax = self.fig.add_axes(((x + (w - iw) / 2) / PAGE_W, 1 - (y + ih) / PAGE_H, iw / PAGE_W, ih / PAGE_H))
        ax.imshow(pixels, interpolation="antialiased")
        ax.set_axis_off()
        return iw, ih


def wrap_tokens(page: Page, tokens: list[str], width: float, sep: str = "  ·  ", **kw) -> list[str]:
    lines, current = [], ""
    for token in tokens:
        trial = token if not current else current + sep + token
        probe = page.text(0, 0, trial, **kw)
        fits = page.width(probe) <= width
        probe.remove()
        if fits or not current:
            current = trial
        else:
            lines.append(current)
            current = token
    return lines + [current]


def split_outside_math(s: str, sep: str) -> list[str]:
    parts, current = [], ""
    for piece in s.split(sep):
        current = piece if not current else current + sep + piece
        if current.count("$") % 2 == 0:
            parts.append(current.strip() + (sep.strip() if sep == ", " else ""))
            current = ""
    if current:
        parts.append(current.strip())
    if sep == ", " and parts:
        parts[-1] = parts[-1].rstrip(",")
    return parts


def fitted_formula(page: Page, s: str, width: float, max_size: float = 10) -> tuple[list[str], float, list[float]]:
    """The formula as one line (or split at its top-level « ; »), the largest font size ≤ 10 pt that fits and the
    measured height of each line."""
    candidates = [[s]]
    for sep in (" ; ", ", "):     # then one line per clause, then per comma (never inside $…$)
        parts = [q for p in candidates[-1] for q in split_outside_math(p, sep)]
        if len(parts) > len(candidates[-1]):
            candidates.append(parts)
    for lines in candidates:
        for size in [x for x in (10, 9.5, 9, 8.5, 8, 7.5) if x <= max_size]:
            widths, heights = [], []
            for line in lines:
                probe = page.text(0, 0, line, fontsize=size)
                widths.append(page.width(probe))
                heights.append(page.height(probe))
                probe.remove()
            if max(widths) <= width:
                return lines, size, heights
    raise SystemExit(f"formula too wide for the poster column even at 7.5 pt: {s}")


def build(n: int) -> plt.Figure:
    spec = POSTERS[n]
    table = formula_table(n)
    missing = [name for name in spec.formulas if name not in table]
    if missing:
        raise SystemExit(f"partie_{n}: notions not found in the synthesis table: {missing}")
    if not 10 <= len(spec.formulas) <= 15 or len(spec.figures) != 5:
        raise SystemExit(f"partie_{n}: expected 10-15 formulas and 5 pictures")
    chapters = part_chapters(n, table)
    cp = json.loads((DATA / f"cp{n}.json").read_text(encoding="utf-8"))
    title = cp["title"].split(" — ", 1)[1] if " — " in cp["title"] else cp["title"]

    page = Page()
    x0, x1 = MARGIN, PAGE_W - MARGIN
    y = MARGIN

    # header
    for size in (17, 16, 15, 14, 13, 12):   # the title on one line, as large as the page allows
        heading = page.text(x0, y, f"Partie {ROMAN[n]} · {title}", fontsize=size, weight="bold")
        if page.width(heading) <= x1 - x0:
            break
        heading.remove()
    y += 0.38
    tokens = [f"{'ch. ' + ch if ch[0].isdigit() else ch} {short_title(contract(ch)['title'])}" for ch in chapters]
    for line in wrap_tokens(page, tokens, x1 - x0, fontsize=8.5):
        page.text(x0, y, line, fontsize=8.5, color=MUTED)
        y += 0.17
    y += 0.05
    page.hline(x0, x1, y, color=ACCENT, lw=1.6)
    y += 0.14

    # footer first (its height decides the body's): the mylearn functions in columns
    blocks = mylearn_functions(chapters)
    fs, line_h = 6.0, 0.104
    entries = []
    for header, lines in blocks:
        entries.append((header, True))
        entries += [(line, False) for line in lines]
        entries.append(("", False))
    entries = entries[:-1]
    n_cols = 4
    col_w = (x1 - x0) / n_cols
    rows = -(-len(entries) // n_cols)
    while True:   # never break a module just after its header
        columns, current = [], []
        for entry in entries:
            if len(current) >= rows or (entry[1] and len(current) >= rows - 1):
                columns.append(current)
                current = []
            if entry[0] or current:
                current.append(entry)
        columns.append(current)
        if len(columns) <= n_cols:
            break
        rows += 1
    footer_h = 0.3 + rows * line_h
    footer_y = PAGE_H - MARGIN - footer_h
    page.hline(x0, x1, footer_y - 0.1, color=ACCENT, lw=1.2)
    page.text(x0, footer_y, "Tes fonctions mylearn de la partie", fontsize=9.5, weight="bold")
    page.text(x1, footer_y + 0.02, "entre parenthèses : les paramètres obligatoires ; « … » : il y en a d'autres, "
              "facultatifs", fontsize=6.8, color=MUTED, ha="right")
    for c, column in enumerate(columns):
        for r, (s, is_header) in enumerate(column):
            while True:   # too wide: drop the last required parameters, « … » says there are more
                artist = page.text(x0 + c * col_w, footer_y + 0.26 + r * line_h, s, fontsize=fs, family="monospace",
                                   weight="bold" if is_header else "normal", color=ACCENT if is_header else INK)
                if page.width(artist) <= col_w - 0.05:
                    break
                artist.remove()
                match = re.match(r"(\w+)\((.*)\)(.*)$", s)
                params = [p for p in match.group(2).split(", ") if p and p != "…"] if match else []
                if not params:
                    raise SystemExit(f"partie_{n}: mylearn line too wide for its column: {s}")
                s = f"{match.group(1)}({', '.join(params[:-1] + ['…'])}){match.group(3)}"

    # body: formulas on the left, pictures on the right
    body_top, body_bottom = y, footer_y - 0.22
    gap = 0.22
    left_w = 3.95
    right_x, right_w = x0 + left_w + gap, x1 - (x0 + left_w + gap)
    page.text(x0, body_top, "Les formules", fontsize=9.5, weight="bold")
    page.text(right_x, body_top, "Les schémas", fontsize=9.5, weight="bold")
    top = body_top + 0.26

    for max_size in (10, 9.5, 9, 8.5):   # the largest formulas that fill the column without overflowing
        items = []
        for name in spec.formulas:
            row = table[name]
            lines, size, line_heights = fitted_formula(page, mathtext(row["formula"]), left_w - 0.1, max_size)
            items.append((mathtext(row["notion"]), row["chapters"], lines, size, line_heights))
        heights = [0.19 + sum(h + 0.04 for h in line_heights) for *_, line_heights in items]
        spare = (body_bottom - top - sum(heights)) / len(items)
        if spare >= 0.04:
            break
    else:
        raise SystemExit(f"partie_{n}: the formulas overflow the column ({-spare:.2f} in per row)")
    yy = top
    for (notion, chs, lines, size, line_heights), h in zip(items, heights):
        page.text(x0, yy, notion, fontsize=7.6, weight="bold", color=ACCENT)
        page.text(x0 + left_w, yy, f"ch. {chs}" if chs[0].isdigit() else chs, fontsize=7, color=MUTED, ha="right")
        ly = yy + 0.19
        for line, lh in zip(lines, line_heights):
            page.text(x0 + 0.08, ly, line, fontsize=size)
            ly += lh + 0.04
        yy += h + spare
        if yy < body_bottom - 0.05:
            page.hline(x0, x0 + left_w, yy - spare / 2, lw=0.6)

    caption_h = 0.17
    box_h = (body_bottom - top) / len(spec.figures) - caption_h - 0.06
    yy = top
    for rel, caption in spec.figures:
        path = ROOT / "chapitres" / rel
        _, ih = page.image(path, right_x, yy, right_w, box_h)
        page.text(right_x + right_w / 2, yy + ih + 0.03, caption, fontsize=7, color=MUTED, ha="center")
        yy += box_h + caption_h + 0.06
    return page.fig


def render(n: int) -> tuple[bytes, bytes]:
    wbplot.set_style()
    plt.rcParams["svg.hashsalt"] = "workbook-poster"
    plt.rcParams["savefig.bbox"] = None          # the whole A4 page, margins included (wb.plot crops to « tight »)
    plt.rcParams["savefig.facecolor"] = "white"
    fig = build(n)
    svg, png = io.BytesIO(), io.BytesIO()
    fig.savefig(svg, format="svg", dpi=SVG_IMAGE_DPI, metadata={"Date": None, "Creator": None})
    fig.savefig(png, format="png", dpi=PNG_DPI, metadata={"Software": None})
    plt.close(fig)
    return svg.getvalue(), png.getvalue()


def figures_used() -> list[Path]:
    """Every picture a poster embeds (the infra test checks that they exist)."""
    return [ROOT / "chapitres" / rel for spec in POSTERS.values() for rel, _ in spec.figures]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--check", action="store_true", help="exit 1 if a poster would change; write nothing")
    parser.add_argument("parts", nargs="*", type=int, help="parts to build (default: 1 to 6)")
    args = parser.parse_args(argv)
    stale = []
    OUT.mkdir(parents=True, exist_ok=True)
    for n in args.parts or sorted(POSTERS):
        svg, png = render(n)
        for suffix, data in (("svg", svg), ("png", png)):
            path = OUT / f"partie_{n}.{suffix}"
            if path.exists() and path.read_bytes() == data:
                continue
            if args.check:
                stale.append(path.relative_to(ROOT))
            else:
                path.write_bytes(data)
                print(f"{path.relative_to(ROOT)}: {len(data) // 1024} ko")
    if stale:
        print("posters out of date (python tools/build_posters.py):", *stale, sep="\n  ")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
