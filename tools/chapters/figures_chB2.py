#!/usr/bin/env python
"""Draw the figures of chapter B2 (used by Claude).

    python tools/chapters/figures_chB2.py              # draw the five figures (offline, a few seconds)
    python tools/chapters/figures_chB2.py --measure    # recompute the measured constants from the Hub (network)

Writes small PNG files into chapitres/b2_tokenisation/figures/:

- ``niveaux.png``: one French sentence cut into characters, words and the sub-words of two real tokenizers;
- ``fusions_bpe.png``: the six BPE merges learned on the toy corpus of section 202.3, step by step (computed here,
  with the tie rule of ``tokenizers.trainers.BpeTrainer``);
- ``fertilite.png``: tokens needed for the Universal Declaration of Human Rights in 15 languages, relative to
  English, for four tokenizers;
- ``skipgram.png``: the skip-gram with negative sampling as a diagram (one centre word, two positive contexts, three
  negatives drawn at random, two embedding tables);
- ``carte_embeddings.png``: a 2D PCA map of count-based embeddings (PPMI + truncated SVD) learned on Holmes in about
  two seconds, for five groups of words.

The sub-words and the token counts were read with transformers 5.21 on 2026-11-01 and are stored below as
constants, so that the figures redraw offline; ``--measure`` reads them again and prints any difference. None of the
figures uses the words, corpora or numbers of an exercise: the BPE corpus differs from those of 02_exercices.md, the
UDHR is not Holmes or Verne, and the map leaves out « Holmes », « Watson » and « letter » (📦 B2.24).
"""

from __future__ import annotations

import re
import sys
from collections import Counter
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch  # noqa: E402
from matplotlib.ticker import FixedLocator, FuncFormatter, NullFormatter, ScalarFormatter  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from wb import plot as wbplot  # noqa: E402

OUT = ROOT / "chapitres" / "b2_tokenisation" / "figures"
C = wbplot.CATEGORICAL
DPI = 110
INK = wbplot.TEXT
MUTED = wbplot.TEXT_MUTED

# --- measured constants (transformers 5.21, tokenizers 0.23.3, 2026-11-01) -------------------------------------
SENTENCE = "Les chatons s'endorment paisiblement."
SUBWORDS = {
    "GPT-2 (BPE octet, 50 257)": ["Les", "Ġchat", "ons", "Ġs", "'", "endor", "ment", "Ġpa", "isible", "ment", "."],
    "CamemBERT (Unigram, 32 006)": ["▁Les", "▁chaton", "s", "▁s", "'", "end", "or", "ment", "▁paisible", "ment", "."],
}
TOKENIZERS = {"GPT-2": "openai-community/gpt2", "gpt-oss (o200k)": "openai/gpt-oss-20b",
              "Qwen3": "Qwen/Qwen3-0.6B", "XLM-R (e5)": "intfloat/multilingual-e5-small"}
SUBWORD_REPOS = {"GPT-2 (BPE octet, 50 257)": "openai-community/gpt2",
                 "CamemBERT (Unigram, 32 006)": "almanach/camembert-base"}
# UDHR in XML (github.com/unicode-org/udhr, files udhr_<code>.xml): every <para>, joined by newlines.
LANGS = {"eng": "anglais", "fra": "français", "deu_1996": "allemand", "spa": "espagnol", "fin": "finnois",
         "tur": "turc", "rus": "russe", "ell_monotonic": "grec", "arb": "arabe", "kor": "coréen",
         "jpn": "japonais", "cmn_hans": "chinois", "hin": "hindi", "tha": "thaï", "tam": "tamoul", "mya": "birman"}
UDHR_TOKENS = {  # tokens without special tokens: GPT-2, gpt-oss (o200k), Qwen3, XLM-R (e5)
    "eng": (1935, 1888, 1887, 2135), "fra": (3900, 2502, 2956, 2745), "deu_1996": (4408, 2420, 3102, 2393),
    "spa": (3839, 2321, 2754, 2416), "fin": (5330, 3448, 4517, 2758), "tur": (4860, 2824, 3262, 2367),
    "rus": (12551, 2653, 3296, 2470), "ell_monotonic": (13697, 4126, 10268, 3106), "arb": (7369, 2245, 2615, 2131),
    "kor": (9675, 2583, 2747, 2276), "jpn": (6317, 3424, 2761, 2338), "cmn_hans": (5732, 2192, 1708, 1867),
    "hin": (17123, 3133, 10168, 2764), "tha": (17815, 3779, 4958, 2367), "tam": (37077, 4554, 14538, 3452),
    "mya": (43027, 8061, 23363, 4742),
}

# --- the toy corpus of section 202.3 ------------------------------------------------------------------------------
BPE_CORPUS = {"chat": 5, "chats": 2, "chaton": 3, "rat": 4, "raton": 2}


def french_number(value: float, _pos=None) -> str:
    """Tick label with a French decimal comma, a thin space for thousands and a true minus sign."""
    return f"{value:,.10g}".replace(",", " ").replace(".", ",").replace("-", "−")


def save(fig, name: str) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    for ax in fig.axes:
        for axis in (ax.xaxis, ax.yaxis):
            if (axis.get_scale() == "linear" and axis.get_visible()
                    and isinstance(axis.get_major_formatter(), ScalarFormatter)):
                axis.set_major_formatter(FuncFormatter(french_number))
    fig.savefig(OUT / name, dpi=DPI, bbox_inches="tight")
    plt.close(fig)


def arrow(ax, start, end, color=INK, lw=1.2, rad=0.0, style="-|>"):
    ax.add_patch(FancyArrowPatch(start, end, arrowstyle=style, mutation_scale=10, color=color, lw=lw,
                                 connectionstyle=f"arc3,rad={rad}", shrinkA=2, shrinkB=2))


def chips(ax, y, pieces, colors, x0=0.0, h=0.62, fontsize=10, char_w=0.105, pad=0.16, gap=0.07):
    """Draw a row of rounded boxes, one per piece; returns the right end."""
    x = x0
    for i, piece in enumerate(pieces):
        w = max(len(piece), 1) * char_w + pad
        ax.add_patch(FancyBboxPatch((x, y - h / 2), w, h, boxstyle="round,pad=0.01,rounding_size=0.06",
                                    fc=colors[i % len(colors)], ec=INK, lw=0.7))
        ax.text(x + w / 2, y, piece.replace(" ", "␣"), ha="center", va="center", fontsize=fontsize,
                family="DejaVu Sans Mono", color=INK)
        x += w + gap
    return x


# --- 0. the map of the chapter: text -> tokens -> ids -> rows of the table -> vectors -------------------------------
CARTE_TOKENS = ["Le", "Ġchat", "Ġd", "ort", "."]          # GPT-2 on « Le chat dort. » (transformers 5.21, 2026-11-01)
CARTE_IDS = [3123, 8537, 288, 419, 13]


def figure_carte() -> None:
    """The map of the chapter, under « L'essentiel en 10 lignes »: the five steps from a text to its vectors."""
    fig, ax = plt.subplots(figsize=(10.6, 3.5))
    ax.set_xlim(0, 10.6)
    ax.set_ylim(-0.9, 3.0)
    ax.axis("off")
    light = ["#cde2fb", "#fde0cf"]
    tops = 2.55
    heads = [(0.75, "texte"), (2.75, "tokens"), (4.75, "identifiants"), (6.85, "table d'embedding E"),
             (9.2, "vecteurs")]
    for x, h in heads:
        ax.text(x, tops, h, ha="center", fontsize=10, weight="bold")
    ax.text(0.75, 1.25, "« Le chat\ndort. »", ha="center", va="center", fontsize=11)
    ax.text(0.75, 0.35, "13 octets UTF-8", ha="center", fontsize=8.5, color=MUTED)
    ys = [2.0, 1.55, 1.1, 0.65, 0.2]
    for k, (tok, i, y) in enumerate(zip(CARTE_TOKENS, CARTE_IDS, ys)):
        ax.add_patch(FancyBboxPatch((2.25, y - 0.17), 1.0, 0.34, boxstyle="round,pad=0.01,rounding_size=0.05",
                                    fc=light[k % 2], ec=INK, lw=0.7))
        ax.text(2.75, y, tok, ha="center", va="center", fontsize=10, family="DejaVu Sans Mono")
        ax.text(4.75, y, str(i), ha="center", va="center", fontsize=10,
                family="DejaVu Sans Mono")
        arrow(ax, (3.3, y), (4.3, y), color=MUTED, lw=0.8)
    # the table: a tall grey block, five rows lit (the rows read), arrows from the ids
    ax.add_patch(plt.Rectangle((6.2, -0.05), 1.3, 2.3, fc="#f0efec", ec=INK, lw=0.8))
    ax.text(6.85, -0.25, "V = 50 257 lignes, d colonnes", ha="center", fontsize=8.3, color=MUTED, va="top")
    rows = {13: 2.1, 288: 1.75, 419: 1.45, 3123: 0.9, 8537: 0.4}      # the rows in the order of the ids
    rng = np.random.default_rng(2)
    for k, (y, i) in enumerate(zip(ys, CARTE_IDS)):
        r = rows[i]
        ax.add_patch(plt.Rectangle((6.2, r - 0.07), 1.3, 0.14, fc=C[1], ec="none", alpha=0.85))
        arrow(ax, (5.2, y), (6.15, r), color=MUTED, lw=0.7)
        ax.text(8.4, y, f"E[{i}]", ha="right", va="center", fontsize=8.3, family="DejaVu Sans Mono", color=MUTED)
        for j, v in enumerate(rng.normal(size=6)):
            ax.add_patch(plt.Rectangle((8.5 + j * 0.24, y - 0.15), 0.22, 0.3,
                                       fc=plt.get_cmap("RdBu_r")(0.5 + 0.18 * v), ec="white", lw=0.5))
    ax.text(6.85, 2.32, "chaque id lit sa ligne", ha="center", fontsize=8.3, color=MUTED)
    ax.text(9.2, -0.25, "5 vecteurs de d nombres", ha="center", fontsize=8.3, color=MUTED, va="top")
    # the two halves of the chapter
    for x0, x1, label in ((0.1, 5.4, "tokenisation : découper et numéroter (§202.1 à §202.6)"),
                          (5.6, 10.5, "embeddings : un vecteur par token (§202.7 à §202.10)")):
        ax.annotate("", xy=(x0, -0.62), xytext=(x1, -0.62),
                    arrowprops=dict(arrowstyle="-", color=INK, lw=1.0))
        ax.text((x0 + x1) / 2, -0.82, label, ha="center", fontsize=9.3, color=INK)
    ax.set_title("La carte du chapitre : du texte aux vecteurs que lit un modèle de langue (tokenizer de GPT-2)",
                 fontsize=10.5)
    save(fig, "carte.png")


# --- 1. three levels ----------------------------------------------------------------------------------------------
def figure_levels() -> None:
    chars = list(SENTENCE)
    words = re.findall(r"\w+|[^\w\s]+", SENTENCE)          # the 'whitespace' pre-tokenizer of the chapter
    rows = [(f"caractères ({len(chars)})", chars, 0.075, 0.07, 8.5),
            (f"mots et ponctuation ({len(words)})", words, 0.105, 0.16, 10)]
    rows += [(f"{name}\n{len(toks)} tokens", toks, 0.105, 0.16, 10) for name, toks in SUBWORDS.items()]
    light = ["#cde2fb", "#fde0cf", "#d3f0e4", "#fbe8b5"]
    fig, ax = plt.subplots(figsize=(11.2, 3.9))
    for k, (label, pieces, cw, pad, fs) in enumerate(rows):
        y = -k * 1.05
        ax.text(-0.25, y, label, ha="right", va="center", fontsize=9.5, color=INK)
        chips(ax, y, pieces, light, char_w=cw, pad=pad, fontsize=fs, gap=0.05 if k == 0 else 0.07)
    ax.set_xlim(-3.1, 7.9)
    ax.set_ylim(-3.6, 0.55)
    ax.axis("off")
    ax.set_title(f"« {SENTENCE} » à trois niveaux (Ġ et ▁ marquent l'espace qui précède le token)", fontsize=10.5)
    save(fig, "niveaux.png")


# --- 2. BPE merges step by step -------------------------------------------------------------------------------------
def learn_bpe(words: dict[str, int], n_merges: int):
    """Plain BPE at char level, ties broken like BpeTrainer: the smallest pair of ids (alphabet sorted by code point)."""
    vocab = sorted({ch for w in words for ch in w})
    index = {s: i for i, s in enumerate(vocab)}
    seqs = {tuple(index[ch] for ch in w): f for w, f in words.items()}
    steps = [(None, 0, [], {w: list(w) for w in words})]
    for _ in range(n_merges):
        counts = Counter()
        for seq, f in seqs.items():
            for pair in zip(seq, seq[1:]):
                counts[pair] += f
        best_count = max(counts.values())
        best = min(p for p, c in counts.items() if c == best_count)
        ties = sorted(p for p, c in counts.items() if c == best_count and p != best)
        new_id = len(vocab)
        vocab.append(vocab[best[0]] + vocab[best[1]])
        new = {}
        for seq, f in seqs.items():
            out, i = [], 0
            while i < len(seq):
                if i + 1 < len(seq) and (seq[i], seq[i + 1]) == best:
                    out.append(new_id)
                    i += 2
                else:
                    out.append(seq[i])
                    i += 1
            new[tuple(out)] = f
        seqs = new
        segm = {"".join(vocab[t] for t in s): [vocab[t] for t in s] for s in seqs}
        steps.append(((vocab[best[0]], vocab[best[1]]), best_count,
                      [(vocab[a], vocab[b]) for a, b in ties], segm))
    return vocab, steps


def figure_merges() -> None:
    vocab, steps = learn_bpe(BPE_CORPUS, 6)
    words = list(BPE_CORPUS)
    fig, ax = plt.subplots(figsize=(11.0, 6.4))
    col_x = [0.0] + [2.05 * (j + 1) for j in range(len(words))]
    for j, w in enumerate(words):
        ax.text(col_x[j + 1] + 0.75, 0.75, f"{w} × {BPE_CORPUS[w]}", ha="center", fontsize=10, weight="bold")
    for k, (pair, count, ties, segm) in enumerate(steps):
        y = -k * 0.86
        if pair is None:
            label = "départ : caractères\nalphabet a c h n o r s t (ids 0 à 7)"
        else:
            label = f"fusion {k} : {pair[0]} + {pair[1]} → {pair[0] + pair[1]}\n(compte {count})"
            if ties:
                label += "   égalité avec " + ", ".join(f"{a} + {b}" for a, b in ties)
        ax.text(col_x[0] + 1.75, y, label, ha="right", va="center", fontsize=8.6,
                color=C[7] if ties else INK)
        new_token = None if pair is None else pair[0] + pair[1]
        for j, w in enumerate(words):
            colors = ["#fbe8b5" if piece == new_token else "#e8eef8" for piece in segm[w]]
            chips(ax, y, segm[w], colors, x0=col_x[j + 1] + 0.05, h=0.5, fontsize=9.5, char_w=0.14, pad=0.1,
                  gap=0.05)
    ax.set_xlim(-2.2, col_x[-1] + 2.0)
    ax.set_ylim(-len(steps) * 0.86 + 0.3, 1.1)
    ax.axis("off")
    ax.set_title("BPE pas à pas : chaque fusion remplace la paire la plus fréquente (comptes pondérés par les "
                 "fréquences des mots)\nà égalité, BpeTrainer prend la plus petite paire d'identifiants "
                 "(ici c + h = (1, 2) avant h + at = (2, 8)) ; en jaune, le token créé à chaque étape", fontsize=9.8)
    save(fig, "fusions_bpe.png")


# --- 2 bis. the animation of the BPE merges (« low lower lowest newer wider ») ---------------------------------------
ANIM_CORPUS = {"low": 3, "lower": 3, "lowest": 1, "newer": 5, "wider": 2}
ANIM_MERGES = 7
LIGHT = "#e8eef8"          # a token of the alphabet
NEW = "#f9dc84"            # the token created by the last merge (also in the legend of every frame: the GIF palette)


def bpe_states(words: dict[str, int], n_merges: int) -> list[dict]:
    """Each state of a char-level BPE: the segmentation, the weighted pair counts, the chosen pair, the total tokens.

    Ties go to the smallest pair of ids (alphabet sorted by code point, then the merged tokens in order), as
    ``BpeTrainer`` and ``learn_bpe`` above."""
    vocab, steps = learn_bpe(words, n_merges)
    index = {s: i for i, s in enumerate(vocab)}
    states = []
    for k, (_pair, _count, _ties, segm) in enumerate(steps):
        counts = Counter()
        for w, f in words.items():
            for a, b in zip(segm[w], segm[w][1:]):
                counts[(a, b)] += f
        ranked = sorted(counts.items(), key=lambda pc: (-pc[1], index[pc[0][0]], index[pc[0][1]]))
        chosen = steps[k + 1][0] if k + 1 < len(steps) else None
        states.append({"segm": segm, "ranked": ranked, "chosen": chosen,
                       "tokens": sum(len(segm[w]) * f for w, f in words.items()),
                       "merges": [s[0] for s in steps[1:k + 1]],
                       "merge_counts": [s[1] for s in steps[1:k + 1]]})
    return states


def anim_bpe() -> None:
    """GIF: at each step the most frequent pair of neighbours is highlighted, then merged; the table of merges
    grows on the right and the number of tokens of the corpus goes down."""
    from wb import anim

    states = bpe_states(ANIM_CORPUS, ANIM_MERGES)
    frames = [(0, "sel")]
    for k in range(1, len(states)):
        frames.append((k, "mer"))
        if k < len(states) - 1:
            frames.append((k, "sel"))
    mono = "DejaVu Sans Mono"
    orange, blue = C[1], C[0]
    max_count = states[0]["ranked"][0][1]

    def setup(fig):
        fig.set_layout_engine(None)
        words = fig.add_axes([0.01, 0.30, 0.50, 0.58])
        counts = fig.add_axes([0.04, 0.03, 0.47, 0.23])
        table = fig.add_axes([0.55, 0.03, 0.44, 0.85])
        return words, counts, table

    def draw(axes, t):
        ax_w, ax_c, ax_t = axes
        k, phase = frames[t]
        st = states[k]
        chosen = st["chosen"] if phase == "sel" else None
        new_token = "".join(st["merges"][-1]) if phase == "mer" and st["merges"] else None
        fig = ax_w.figure
        title = ("départ : chaque mot coupé en caractères" if k == 0 else
                 f"fusion {k} : {st['merges'][-1][0]} + {st['merges'][-1][1]} → {new_token}" if phase == "mer" else
                 f"après {k} fusion{'s' if k > 1 else ''} : on recompte les paires")
        fig.suptitle(f"BPE — {title}", fontsize=11, x=0.01, ha="left", weight="bold")
        # the words, as rows of chips
        ax_w.set_xlim(0, 10)
        ax_w.set_ylim(-len(ANIM_CORPUS) + 0.4, 0.9)
        ax_w.axis("off")
        ax_w.text(0, 0.55, "mot × fréquence", fontsize=9, color=MUTED, va="center")
        for x0, fc, ec, lw, label in ((4.0, LIGHT, orange, 2.4, "paire choisie"), (7.2, NEW, INK, 0.7, "token créé")):
            ax_w.add_patch(FancyBboxPatch((x0, 0.42), 0.5, 0.26, boxstyle="round,pad=0.01,rounding_size=0.05",
                                          fc=fc, ec=ec, lw=lw))
            ax_w.text(x0 + 0.65, 0.55, label, fontsize=8.6, color=MUTED, va="center")
        for r, (w, f) in enumerate(ANIM_CORPUS.items()):
            y = -r
            ax_w.text(0, y, f"{w} × {f}", fontsize=9.5, family=mono, va="center", color=INK)
            pieces = st["segm"][w]
            x = 3.1
            for i, piece in enumerate(pieces):
                width = len(piece) * 0.36 + 0.24
                in_pair = chosen is not None and (
                    (i + 1 < len(pieces) and (piece, pieces[i + 1]) == chosen)
                    or (i > 0 and (pieces[i - 1], piece) == chosen))
                fc = NEW if piece == new_token else LIGHT
                ax_w.add_patch(FancyBboxPatch((x, y - 0.3), width, 0.6, boxstyle="round,pad=0.01,rounding_size=0.08",
                                              fc=fc, ec=orange if in_pair else INK, lw=2.4 if in_pair else 0.7))
                ax_w.text(x + width / 2, y, piece, ha="center", va="center", fontsize=10.5, family=mono, color=INK)
                x += width + 0.12
        # the pair counts: the five most frequent pairs, the chosen one in orange
        ax_c.set_xlim(0, max_count * 1.18)
        ax_c.set_ylim(4.6, -0.8)
        for side in ("top", "right", "left", "bottom"):
            ax_c.spines[side].set_visible(False)
        ax_c.set_yticks([])
        ax_c.set_xticks([])
        top = st["ranked"][:5]
        if phase == "sel":
            ax_c.text(0, -0.75, "comptes des paires voisines (pondérés par les fréquences)", fontsize=8.6,
                      color=MUTED, va="center")
            for i, ((a, b), n) in enumerate(top):
                is_best = (a, b) == chosen
                ax_c.barh(i, n, height=0.62, color=orange if is_best else "#c9d6ea")
                ax_c.text(n + 0.15, i, f"{a} {b} : {n}", va="center", fontsize=8.6, family=mono,
                          color=INK, weight="bold" if is_best else "normal")
            if len(top) > 1 and top[1][1] == top[0][1]:
                ax_c.text(max_count * 1.17, 1, "égalité : la plus petite\npaire d'identifiants passe", fontsize=8,
                          color=MUTED, va="center", ha="right")
        else:
            ax_c.text(0, -0.75, "", fontsize=8.6)
            if t == len(frames) - 1:
                ax_c.text(0.0, 1.9, f"bilan : {ANIM_MERGES} fusions, {states[0]['tokens']} → {st['tokens']} tokens ;\n"
                          "« lower » = lo + wer, pas low + er :\nBPE compte les paires, il ignore les suffixes",
                          fontsize=9.2, va="center", color=INK)
            else:
                ax_c.text(0.0, 1.9, f"le token « {new_token} » remplace la paire\ndans tous les mots qui la contiennent",
                          fontsize=9.2, va="center", color=INK)
        # the table of merges and the token counter
        ax_t.set_xlim(0, 1)
        ax_t.set_ylim(ANIM_MERGES + 2.6, -0.6)
        ax_t.axis("off")
        ax_t.text(0.02, 0, "fusions apprises (le modèle)", fontsize=9.2, weight="bold", va="center")
        for r in range(ANIM_MERGES):
            y = r + 1.1
            if r < len(st["merges"]):
                (a, b), n = st["merges"][r], st["merge_counts"][r]
                last = phase == "mer" and r == len(st["merges"]) - 1
                ax_t.text(0.02, y, f"rang {r} : {a} + {b} → {a + b}", fontsize=9.6, family=mono, va="center",
                          color=INK, bbox=dict(fc=NEW, ec="none", pad=1.5) if last else None)
                ax_t.text(0.97, y, f"({n})", fontsize=9, family=mono, va="center", ha="right", color=MUTED)
            else:
                ax_t.text(0.02, y, f"rang {r} : …", fontsize=9.6, family=mono, va="center", color="#c8c7c2")
        y = ANIM_MERGES + 1.75
        ax_t.text(0.02, y, f"tokens du corpus : {states[0]['tokens']} → {st['tokens']}", fontsize=10.2, family=mono,
                  va="center", color=blue, weight="bold")

    anim.gif(OUT / "anim_fusions_bpe.gif", draw, frames=len(frames), fps=2, hold_last=2.5, size=(720, 380),
             colors=256, setup=setup)


# --- 3. fertility by language ---------------------------------------------------------------------------------------
def figure_fertility() -> None:
    codes = [c for c in LANGS if c != "eng"]
    eng = np.array(UDHR_TOKENS["eng"], float)
    ratios = np.array([np.array(UDHR_TOKENS[c]) / eng for c in codes])
    order = np.argsort(ratios[:, 0])
    codes = [codes[i] for i in order]
    ratios = ratios[order]
    names = list(TOKENIZERS)
    fig, ax = plt.subplots(figsize=(9.6, 6.8))
    y = np.arange(len(codes))
    h = 0.2
    for k, name in enumerate(names):
        ax.barh(y + (k - 1.5) * h, ratios[:, k], height=h, color=C[k], label=name)
    ax.axvline(1, color=INK, lw=1)
    ax.set_xscale("log")
    ticks = [0.8, 1, 1.5, 2, 3, 5, 10, 20]
    ax.xaxis.set_major_locator(FixedLocator(ticks))
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _p: french_number(v) + " ×"))
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.set_xlim(0.75, 26)
    ax.set_yticks(y, [LANGS[c] for c in codes])
    ax.invert_yaxis()
    ax.set_xlabel("tokens nécessaires, rapportés à ceux du texte anglais (échelle log)")
    ax.set_title("Déclaration universelle des droits de l'homme (préambule et 30 articles) : le même texte "
                 "dans 16 langues", fontsize=10)
    ax.legend(loc="upper right", fontsize=9, frameon=False, title="tokenizer", title_fontsize=9)
    ax.grid(axis="x", color=wbplot.GRID, lw=0.6)
    ax.set_axisbelow(True)
    save(fig, "fertilite.png")


# --- 4. skip-gram with negative sampling ---------------------------------------------------------------------------
def figure_skipgram() -> None:
    fig, ax = plt.subplots(figsize=(10.8, 5.0))
    sentence = ["le", "vieux", "phare", "éclaire", "la", "côte"]
    xs = np.arange(len(sentence)) * 1.45
    centre = 3
    for i, (x, w) in enumerate(zip(xs, sentence)):
        fc = "#fbe8b5" if i == centre else ("#d3f0e4" if abs(i - centre) <= 2 and i != centre else "#f0efec")
        ax.add_patch(FancyBboxPatch((x - 0.55, 3.6), 1.1, 0.55, boxstyle="round,pad=0.02,rounding_size=0.08",
                                    fc=fc, ec=INK, lw=0.8))
        ax.text(x, 3.875, w, ha="center", va="center", fontsize=10)
    ax.annotate("", xy=(xs[1] - 0.6, 3.45), xytext=(xs[5] + 0.6, 3.45),
                arrowprops=dict(arrowstyle="|-|", color=MUTED, lw=1, mutation_scale=4))
    ax.text(xs[3], 3.2, "fenêtre de 2 : contextes positifs vieux, phare, la, côte (on en montre deux)",
            ha="center", fontsize=8.8, color=MUTED)
    # the two tables
    ax.add_patch(FancyBboxPatch((-0.6, 0.2), 2.3, 2.3, boxstyle="round,pad=0.02", fc="#cde2fb", ec=INK, lw=0.8))
    ax.text(0.55, 2.2, "table des mots $\\mathbf{E}$\nforme $(V, d)$, lignes $\\mathbf{v}_w$", ha="center", va="top", fontsize=9)
    ax.text(0.55, 1.05, "$\\mathbf{v}_{\\text{éclaire}}$", ha="center", fontsize=12)
    ax.add_patch(FancyBboxPatch((7.4, 0.2), 2.3, 2.3, boxstyle="round,pad=0.02", fc="#fde0cf", ec=INK, lw=0.8))
    ax.text(8.55, 2.2, "table des contextes $\\mathbf{E}'$\nforme $(V, d)$, lignes $\\mathbf{u}_c$", ha="center", va="top", fontsize=9)
    rows = [("phare", "+", C[5]), ("côte", "+", C[5]), ("fromage", "−", C[7]), ("lundi", "−", C[7]),
            ("parce", "−", C[7])]
    for k, (w, sign, col) in enumerate(rows):
        yy = 1.65 - k * 0.32
        ax.text(8.55, yy, f"$\\mathbf{{u}}_{{\\text{{{w}}}}}$", ha="center", va="center", fontsize=10, color=col)
        ax.text(5.3, yy, (f"$\\sigma(\\mathbf{{u}}_{{\\text{{{w}}}}}^\\top\\mathbf{{v}}) \\to 1$" if sign == "+"
                          else f"$\\sigma(\\mathbf{{u}}_{{\\text{{{w}}}}}^\\top\\mathbf{{v}}) \\to 0$"),
                ha="center", va="center", fontsize=9.5, color=col)
        arrow(ax, (1.8, 1.15), (4.2, yy), color=col, lw=0.9)
        arrow(ax, (7.35, yy), (6.45, yy), color=col, lw=0.9)
    arrow(ax, (xs[3], 3.55), (0.9, 2.55), color=INK, lw=1.1, rad=0.15)
    ax.text(10.2, 1.65, "contextes vrais :\nlabel 1", fontsize=8.8, color=C[5], va="center")
    ax.text(10.2, 0.6, "K = 3 négatifs\ntirés au hasard\n(fréquence$^{0,75}$) :\nlabel 0", fontsize=8.8,
            color=C[7], va="center")
    ax.set_xlim(-1.0, 12.3)
    ax.set_ylim(0.0, 4.4)
    ax.axis("off")
    ax.set_title("Skip-gram avec échantillonnage négatif : une régression logistique sur des produits scalaires "
                 "d'embeddings", fontsize=10)
    save(fig, "skipgram.png")


# --- 5. a 2D map of count-based embeddings --------------------------------------------------------------------------
MAP_GROUPS = {
    "nombres": ["two", "three", "four", "five", "six", "twenty", "hundred"],
    "famille": ["father", "mother", "sister", "brother", "husband", "daughter", "son", "uncle"],
    "corps": ["hand", "hands", "eyes", "head", "lips", "shoulder", "fingers"],
    "moments": ["morning", "evening", "night", "day", "week", "year", "minutes", "month"],
    "couleurs": ["red", "black", "white", "blue", "grey", "yellow", "green", "golden"],
}


# labels moved away from a neighbouring point or label (offset in points, horizontal alignment)
MAP_LABEL_OFFSETS = {"white": (4, 6, "left"), "grey": (4, -3, "left"), "yellow": (4, -11, "left"),
                     "fingers": (4, -11, "left"), "evening": (-4, 3, "right"), "minutes": (3, -11, "left")}


def ppmi_svd_embeddings(text: str, n_words: int = 4000, window: int = 2, dim: int = 100, alpha: float = 0.75):
    """PPMI (context smoothing alpha) of a symmetric window, then a truncated SVD weighted by sqrt of S."""
    import scipy.sparse as sp
    from sklearn.decomposition import TruncatedSVD

    words = re.findall(r"[a-z]+", text.lower())
    vocab = [w for w, _ in Counter(words).most_common(n_words)]
    index = {w: i for i, w in enumerate(vocab)}
    ids = np.array([index.get(w, -1) for w in words])
    rows, cols = [], []
    for d in range(1, window + 1):
        a, b = ids[:-d], ids[d:]
        ok = (a >= 0) & (b >= 0)                  # words outside the vocabulary are skipped, not merged
        rows += [a[ok], b[ok]]
        cols += [b[ok], a[ok]]
    r, c = np.concatenate(rows), np.concatenate(cols)
    counts = sp.coo_matrix((np.ones(len(r)), (r, c)), shape=(n_words, n_words)).tocsr().tocoo()
    total = counts.sum()
    p_w = np.asarray(counts.tocsr().sum(axis=1)).ravel() / total
    c_alpha = np.asarray(counts.tocsr().sum(axis=0)).ravel() ** alpha
    p_c = c_alpha / c_alpha.sum()
    pmi = np.log((counts.data / total) / (p_w[counts.row] * p_c[counts.col]))
    keep = pmi > 0
    M = sp.csr_matrix((pmi[keep], (counts.row[keep], counts.col[keep])), shape=(n_words, n_words))
    svd = TruncatedSVD(dim, algorithm="arpack", random_state=0)
    US = svd.fit_transform(M)                      # U S
    E = US / np.sqrt(svd.singular_values_)          # U S^(1/2): the « p = 0.5 » of Levy, Goldberg & Dagan (2015)
    return E / np.linalg.norm(E, axis=1, keepdims=True), index


def figure_map() -> None:
    from sklearn.decomposition import PCA
    from wb import datasets

    E, index = ppmi_svd_embeddings(datasets.load_holmes())
    words = [w for ws in MAP_GROUPS.values() for w in ws]
    P = PCA(2, svd_solver="full").fit_transform(E[[index[w] for w in words]])
    fig, ax = plt.subplots(figsize=(8.6, 6.4))
    k = 0
    for g, (name, ws) in enumerate(MAP_GROUPS.items()):
        pts = P[k:k + len(ws)]
        ax.scatter(pts[:, 0], pts[:, 1], s=28, color=C[g], label=name, zorder=3)
        for w, (x, y) in zip(ws, pts):
            dx, dy, ha = MAP_LABEL_OFFSETS.get(w, (3, 3, "left"))
            ax.annotate(w, (x, y), xytext=(dx, dy), textcoords="offset points", fontsize=8.5, color=C[g], ha=ha)
        k += len(ws)
    ax.margins(x=0.1, y=0.06)                       # room for the labels of the points on the edges
    ax.set_xlabel("composante principale 1")
    ax.set_ylabel("composante principale 2")
    ax.set_title("Holmes : embeddings PPMI + SVD (4 000 mots, fenêtre de 2, d = 100), projetés par PCA",
                 fontsize=10)
    ax.legend(fontsize=9, frameon=False, loc="best")
    ax.grid(color=wbplot.GRID, lw=0.6)
    ax.set_axisbelow(True)
    save(fig, "carte_embeddings.png")


# --- 6. the images of three flashcards (no answer in the image) -----------------------------------------------------
def anki_merges() -> None:
    """The toy corpus of section 202.3 in characters: which pair merges first? (answer: a + t, 16 times)."""
    fig, ax = plt.subplots(figsize=(5.6, 2.9))
    ax.set_xlim(0, 10)
    ax.set_ylim(-len(BPE_CORPUS) + 0.3, 0.9)
    ax.axis("off")
    for r, (w, f) in enumerate(BPE_CORPUS.items()):
        ax.text(0.1, -r, f"{w} × {f}", fontsize=10.5, family="DejaVu Sans Mono", va="center")
        chips(ax, -r, list(w), [LIGHT], x0=3.0, h=0.62, fontsize=11, char_w=0.3, pad=0.28, gap=0.12)
    ax.set_title("Quelle paire voisine BPE fusionne-t-elle en premier ?", fontsize=10.5)
    save(fig, "anki_fusions.png")


def anki_fertility() -> None:
    """Four languages, GPT-2 against XLM-R, relative to English: why do the bars of GPT-2 climb so high?"""
    codes = ["fra", "rus", "hin", "mya"]
    eng = np.array(UDHR_TOKENS["eng"], float)
    fig, ax = plt.subplots(figsize=(5.6, 3.0))
    y = np.arange(len(codes))
    for k, (col, name) in enumerate(((0, "GPT-2"), (3, "XLM-R"))):
        ax.barh(y + (k - 0.5) * 0.36, [UDHR_TOKENS[c][col] / eng[col] for c in codes], height=0.34,
                color=C[0 if k == 0 else 1], label=name)
    ax.axvline(1, color=INK, lw=1)
    ax.set_yticks(y, [LANGS[c] for c in codes])
    ax.invert_yaxis()
    ax.set_xlabel("tokens, rapportés au texte anglais")
    ax.legend(frameon=False, fontsize=9, loc="upper right")
    ax.set_title("Le même texte dans quatre langues : pourquoi GPT-2 monte-t-il si haut ?", fontsize=10)
    save(fig, "anki_fertilite.png")


def anki_gradient() -> None:
    """The gradient of a (6, 2) embedding table after a batch: which tokens were read, which one twice?"""
    grad = np.zeros((6, 2))
    grad[1] = 1.0
    grad[4] = 2.0
    fig, ax = plt.subplots(figsize=(3.6, 3.4))
    ax.imshow(grad, cmap=wbplot.sequential_cmap(), vmin=0, vmax=2.2, aspect="auto")
    for (i, j), v in np.ndenumerate(grad):
        ax.text(j, i, french_number(v), ha="center", va="center", fontsize=10, color="white" if v > 1.5 else INK)
    ax.set_yticks(range(6), [f"ligne {i}" for i in range(6)])
    ax.set_xticks([0, 1], ["dim. 0", "dim. 1"])
    ax.set_title("Gradient d'une table (V = 6, d = 2)\naprès un batch, loss = somme des sorties", fontsize=9.5)
    save(fig, "anki_gradient.png")


# --- measurement (network) ------------------------------------------------------------------------------------------
def measure() -> int:
    """Re-read the sub-words and the UDHR token counts (needs the Hub and a UDHR clone in data/downloads/udhr)."""
    import subprocess
    import xml.etree.ElementTree as ET

    from transformers import AutoTokenizer

    problems = 0
    for name, repo in SUBWORD_REPOS.items():
        tok = AutoTokenizer.from_pretrained(repo)
        got = tok.convert_ids_to_tokens(tok.encode(SENTENCE, add_special_tokens=False))
        if got != SUBWORDS[name]:
            problems += 1
            print(f"❌ {name}: {got}")
    udhr = ROOT / "data" / "downloads" / "udhr"
    if not udhr.exists():
        subprocess.run(["git", "clone", "-q", "--depth", "1", "https://github.com/unicode-org/udhr", str(udhr)],
                       check=True)
    toks = [AutoTokenizer.from_pretrained(repo) for repo in TOKENIZERS.values()]
    for code in LANGS:
        root = ET.parse(udhr / "data" / "udhr" / f"udhr_{code}.xml").getroot()
        ns = root.tag.split("}")[0].strip("{")
        text = "\n".join(t for t in ("".join(p.itertext()).strip() for p in root.iter(f"{{{ns}}}para")) if t)
        got = tuple(len(t.encode(text, add_special_tokens=False)) for t in toks)
        if got != UDHR_TOKENS[code]:
            problems += 1
        print(("✅" if got == UDHR_TOKENS[code] else "❌"), code, got)
    _, steps = learn_bpe(BPE_CORPUS, 6)
    from tokenizers import Tokenizer, models, pre_tokenizers, trainers

    tok = Tokenizer(models.BPE())
    tok.pre_tokenizer = pre_tokenizers.Whitespace()
    tok.train_from_iterator([" ".join(w for w, f in BPE_CORPUS.items() for _ in range(f))],
                            trainers.BpeTrainer(vocab_size=14, min_frequency=2, show_progress=False))
    import json

    ref = [tuple(m) if isinstance(m, list) else tuple(m.split()) for m in json.loads(tok.to_str())["model"]["merges"]]
    mine = [s[0] for s in steps[1:]]
    print(("✅" if ref == mine else "❌"), "BPE merges equal to BpeTrainer:", mine)
    return int(problems > 0 or ref != mine)


def anim_fine_tuning() -> None:
    """anim_fine_tuning.gif (§202.11, folded « after the 🔮 B2.34 »): the 400 test sentences of part F projected on two
    fixed axes (x: the direction of the final head, y: the first principal direction of what remains), from the
    encoder as downloaded (epoch 0) to the end of the fine-tuning of its last block (epoch 8). Blue: positive reviews,
    orange: negative; small dots: one clause (simple, négation), big dots: two clauses (mais, bien que). Read from
    data/precomputed/chB2/finetune.json (precompute_chB2_textclf.py): no model is loaded here."""
    import json

    from wb import anim

    data = json.loads((ROOT / "data" / "precomputed" / "chB2" / "finetune.json").read_text(encoding="utf-8"))
    frames = [np.array(f) for f in data["frames"]]
    labels = np.array(data["labels"])
    two = np.isin(np.array(data["kinds"]), ["mais", "bien que"])
    allpts = np.concatenate(frames)
    lo, hi = allpts.min(axis=0), allpts.max(axis=0)
    pad = 0.06 * (hi - lo)
    pos, neg = C[0], C[1]

    def draw(ax, k):
        pts = frames[k]
        for mask, size, alpha in ((~two, 14, 0.55), (two, 46, 0.85)):
            for lab, col in ((1, pos), (0, neg)):
                m = mask & (labels == lab)
                ax.scatter(pts[m, 0], pts[m, 1], s=size, color=col, alpha=alpha, edgecolors="white", linewidths=0.4)
        ax.axvline(0, color=wbplot.TEXT_MUTED, lw=0.8, ls="--")
        ax.set_xlim(lo[0] - pad[0], hi[0] + pad[0])
        ax.set_ylim(lo[1] - pad[1], hi[1] + pad[1])
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_xlabel("← négatif · direction de la tête finale · positif →")
        what = "l'encodeur tel quel" if k == 0 else f"après l'epoch {k} sur {len(frames) - 1}"
        ax.set_title(f"Les 400 phrases de test : {what}", fontsize=11)
        ax.text(0.01, 0.02, "bleu : positif · orange : négatif · gros points : « but », « although »",
                transform=ax.transAxes, fontsize=8, color=wbplot.TEXT_MUTED)

    anim.gif(OUT / "anim_fine_tuning.gif", draw, frames=len(frames), fps=1.5, hold_last=2.5, size=(640, 440),
             colors=96)


def main() -> int:
    if "--measure" in sys.argv:
        return measure()
    figure_carte()
    figure_levels()
    figure_merges()
    anim_bpe()
    figure_fertility()
    figure_skipgram()
    figure_map()
    anki_merges()
    anki_fertility()
    anki_gradient()
    if "--no-textclf" not in sys.argv:
        anim_fine_tuning()
    print(f"✅ figures written to {OUT.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
