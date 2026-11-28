"""The animations and the flashcard images of chapter 23 (V6, session 80), called by figures_ch23.py (used by Claude).

- ``anim_reshape_permute.gif`` (A5-10, referenced by chapters 21, 22 and 24: keep the name): the band of the twelve
  values of ``torch.arange(12)`` stays still at the bottom (the memory); above it, the same twelve cells glide into the
  shapes (2, 6) and (3, 2, 2), each keeping its number and its shade: nothing moves in memory. Then ``a.T``: the cells
  move, and a cursor that reads the view row by row jumps in the band (0, 6, 1, 7…): the view is no longer contiguous.
  Second sequence: a 2 × 2 colour image stored (H, W, C); ``reshape(3, 2, 2)`` gives three « channels » that mix the
  colours and a wrong image, ``permute(2, 0, 1)`` reads the band by jumps of 3 and gives the right one. The last frame
  sums up both lessons (it is the « version fixe »);
- ``anim_fit_boucle.gif`` (A5-32): the loop of ``fit()`` as a mechanism. A token (one mini-batch) leaves the
  DataLoader, goes through the forward pass, the loss, the backward pass and the update (the weights change shade),
  and comes back; at the end of each epoch a grey token goes to the validation (``model.eval()``, a padlock: no
  gradient, the weights do not change) and one point is added to each curve of the history;
- ``anki_*.png``: the images of the « image » flashcards, without the answer written on them.

None of them uses the numbers of an exercise of the chapter (✏️ 23.1: twelve letters reshaped to (3, 4), (4, 3),
(2, 3, 2), (2, 2, 3); ✏️ 23.2: a 2 × 3 colour image; ✏️ 23.6: sixteen given losses; 📈 23.19 and 🔬 23.27: the
history of the notebook).
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.patches import Arc, FancyArrowPatch, FancyBboxPatch, Rectangle  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from wb import anim  # noqa: E402
from wb import plot as wbplot  # noqa: E402

OUT = ROOT / "chapitres" / "ch23_pytorch_1" / "figures"
C = wbplot.CATEGORICAL
BLUE, ORANGE, TEAL, YELLOW = C[0], C[1], C[2], C[3]
INK, MUTED = wbplot.TEXT, wbplot.TEXT_MUTED
GOOD, BAD = wbplot.GOOD, wbplot.BAD
GREY = "#c4c3bf"
LIGHT = "#f2f2f0"
TINT = {"R": "#e8a3a3", "V": "#a8d5b5", "B": "#a9c4ea"}      # the three channels, light (black text stays legible)
DPI = 110


def num(value: float, digits: int = 2) -> str:
    """A number the French way: 0,25 ; −1 ; 2."""
    text = f"{value:.{digits}f}"
    if "." in text:
        text = text.rstrip("0").rstrip(".")
    return text.replace(".", ",").replace("-", "−")


def save(fig, name: str) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / name, dpi=DPI, bbox_inches="tight", metadata={"Software": None})
    plt.close(fig)


def full_axes(fig, width: float = 18.0, height: float = 10.0):
    """One axis over the whole figure, in units where 1 = 40 px (720 × 400 px figure)."""
    fig.set_layout_engine("none")
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, width)
    ax.set_ylim(0, height)
    ax.axis("off")
    return ax


def square(ax, x, y, text, face, size=0.9, fontsize=10, edge=MUTED, lw=0.8, text_color=INK, family=None):
    """A cell centred on (x, y)."""
    ax.add_patch(Rectangle((x - size / 2, y - size / 2), size, size, facecolor=face, edgecolor=edge, lw=lw))
    if text:
        ax.text(x, y, text, ha="center", va="center", fontsize=fontsize, color=text_color, family=family)


def frame_around(ax, x, y, size=0.9, color=ORANGE, lw=2.6):
    pad = 0.08
    ax.add_patch(Rectangle((x - size / 2 - pad, y - size / 2 - pad), size + 2 * pad, size + 2 * pad,
                           facecolor="none", edgecolor=color, lw=lw, zorder=5))


# ------------------------------------------------------------------ 1. reshape against permute (A5-10)
SHADE = [wbplot.sequential_cmap()(0.18 + 0.065 * v) for v in range(12)]
BAND_X0, BAND_Y = 3.4, 0.85            # the memory band: cell v centred at (BAND_X0 + v, BAND_Y)


def band_xy(v: int) -> tuple[float, float]:
    return BAND_X0 + v, BAND_Y


def pos_row(v):                         # (12,)
    return 3.4 + v, 5.6


def pos_2x6(v):
    i, j = divmod(v, 6)
    return 6.4 + j, 6.6 - 1.05 * i


def pos_3x2x2(v):
    a, rest = divmod(v, 4)
    i, j = divmod(rest, 2)
    return 4.6 + 3.6 * a + j, 6.6 - 1.05 * i


def pos_T(v):                           # a.T, shape (6, 2): a.T[i, j] = a[j, i] = 6 j + i
    j, i = divmod(v, 6)
    return 8.4 + 1.0 * j, 8.75 - 0.95 * i


def lerp(p, q, s):
    return p[0] + (q[0] - p[0]) * s, p[1] + (q[1] - p[1]) * s


def draw_band(ax, labels=None, faces=None, read=()):
    """The memory: twelve cells that never move; ``read`` frames the cells being read."""
    ax.text(BAND_X0 - 0.75, BAND_Y + 0.05, "mémoire", ha="right", va="center", fontsize=10, color=MUTED,
            style="italic")
    for v in range(12):
        x, y = band_xy(v)
        face = faces[v] if faces is not None else SHADE[v]
        square(ax, x, y, labels[v] if labels is not None else str(v), face,
               text_color="white" if faces is None and v >= 6 else INK, fontsize=9.5)
        if labels is not None:                       # the position, when the cell shows something else
            ax.text(x, y - 0.62, str(v), ha="center", va="top", fontsize=7, color=MUTED)
    for v in read:
        frame_around(ax, *band_xy(v))
    ax.text(BAND_X0 + 11 + 0.75, BAND_Y + 0.05, "(ne bouge jamais)", ha="left", va="center", fontsize=8.5,
            color=MUTED)


def draw_values(ax, positions, framed=()):
    for v in range(12):
        x, y = positions[v]
        square(ax, x, y, str(v), SHADE[v], text_color="white" if v >= 6 else INK)
    for v in framed:
        frame_around(ax, *positions[v])


# the image of the second sequence: 2 x 2 pixels, (R, V, B) in [0, 1]
PIXELS = np.array([[[0.95, 0.55, 0.10], [0.20, 0.45, 0.90]],
                   [[0.15, 0.70, 0.35], [0.95, 0.85, 0.20]]])
FLAT = PIXELS.reshape(12)
CH = "RVB"
IMG_LABELS = [f"{CH[v % 3]}{v // 3}" for v in range(12)]          # R0 V0 B0 R1 ... (channel, pixel)
IMG_FACES = [TINT[CH[v % 3]] for v in range(12)]
WRONG_PLANES = np.arange(12).reshape(3, 2, 2)                      # reshape: the band read in order
RIGHT_PLANES = np.arange(12).reshape(2, 2, 3).transpose(2, 0, 1)   # permute: read by jumps of 3


def draw_image(ax, x0, y0, pixels, size=1.0, title=None, mark=None):
    """A 2 x 2 colour image with its top-left corner at (x0, y0 + 2 size)."""
    for h in range(2):
        for w in range(2):
            ax.add_patch(Rectangle((x0 + w * size, y0 + (1 - h) * size), size, size,
                                   facecolor=tuple(pixels[h, w]), edgecolor="white", lw=1.2))
    if title:
        ax.text(x0, y0 + 2 * size + 0.18, title, ha="left", va="bottom", fontsize=9, color=INK)
    if mark is not None:
        good = mark
        ax.text(x0 + 2 * size + 0.15, y0 + size, "✓" if good else "✗", ha="left", va="center", fontsize=17,
                color=GOOD if good else BAD, fontweight="bold")


def draw_planes(ax, x0, y0, planes, size=0.8, filled=3):
    """Three planes (C, H, W) of band indices; plane c drawn from x0 + 2.5 size c."""
    step = 2.5 * size
    for c in range(3):
        for h in range(2):
            for w in range(2):
                x = x0 + step * c + w * size + size / 2
                y = y0 + (1 - h) * size + size / 2
                if c < filled:
                    v = int(planes[c, h, w])
                    square(ax, x, y, IMG_LABELS[v], IMG_FACES[v], size=size, fontsize=8.5 if size >= 0.7 else 7)
                else:
                    square(ax, x, y, "", LIGHT, size=size, edge=GREY)
        ax.text(x0 + step * c + size, y0 - 0.12, f"[{c}]", ha="center", va="top", fontsize=8, color=MUTED)


def planes_to_image(planes):
    return np.stack([FLAT[planes[c]] for c in range(3)], axis=-1)    # (2, 2, 3) shown as an image


def anim_reshape_permute():
    poses = {"row": [pos_row(v) for v in range(12)], "2x6": [pos_2x6(v) for v in range(12)],
             "3x2x2": [pos_3x2x2(v) for v in range(12)], "T": [pos_T(v) for v in range(12)]}
    reading_T = [int(v) for v in np.arange(12).reshape(2, 6).T.reshape(12)]       # 0, 6, 1, 7, ...
    frames = []
    frames += [("glide", "row", "row", 1.0), ("glide", "row", "2x6", 0.5), ("glide", "row", "2x6", 1.0),
               ("glide", "2x6", "3x2x2", 0.5), ("glide", "2x6", "3x2x2", 1.0)]
    frames += [("glide", "3x2x2", "2x6", 1.0), ("glide", "2x6", "T", 0.5), ("glide", "2x6", "T", 1.0)]
    frames += [("readT", k) for k in range(1, 7)]
    frames += [("img", "start"), ("img", "wrong_planes"), ("img", "wrong_image")]
    frames += [("img", "right", 1), ("img", "right", 2), ("img", "right", 3), ("img", "right_image")]
    frames += [("summary",)]

    def title(ax, text):
        ax.text(0.3, 9.55, text, ha="left", va="center", fontsize=11, color=INK, fontweight="bold")

    def caption(ax, text, color=INK):
        ax.text(0.3, 2.75, text, ha="left", va="center", fontsize=9.5, color=color, family="monospace")

    def setup(fig):
        return full_axes(fig)

    def draw(ax, t):
        f = frames[t]
        if f[0] == "glide":
            _, a, b, s = f
            pos = [lerp(p, q, s) for p, q in zip(poses[a], poses[b])]
            target = b if s == 1.0 else None
            draw_band(ax)
            draw_values(ax, pos)
            if a == "row" and b == "row":
                title(ax, "t = torch.arange(12) : une forme (12,), la mémoire lue dans l'ordre")
                caption(ax, "t[k] est la case k de la mémoire")
            elif b in ("2x6", "3x2x2") and a in ("row", "2x6"):
                title(ax, "reshape : les mêmes cases, regroupées autrement")
                if target == "2x6":
                    caption(ax, "t.reshape(2, 6) : lue ligne par ligne -> 0, 1, 2, ... même ordre")
                elif target == "3x2x2":
                    for k in range(3):
                        ax.text(5.1 + 3.6 * k, 7.35, f"[{k}]", ha="center", va="bottom", fontsize=9, color=MUTED)
                    caption(ax, "t.reshape(3, 2, 2) : 3 blocs de 2 x 2, toujours 0, 1, 2, ...")
                else:
                    caption(ax, "rien ne bouge dans la mémoire : une vue, gratuite")
            else:
                title(ax, "permute (ou .T) : un autre ordre de lecture")
                if target == "T":
                    caption(ax, "a = t.reshape(2, 6) ; a.T a la forme (6, 2)")
                else:
                    caption(ax, "a = t.reshape(2, 6) ; a.T échange les deux axes")
        elif f[0] == "readT":
            k = f[1]                                  # rows 0 .. k-1 of a.T already read
            pos = poses["T"]
            read = reading_T[: 2 * k]
            current = reading_T[2 * k - 2: 2 * k]
            draw_band(ax, read=current)
            draw_values(ax, pos, framed=current)
            for v in read[:-2]:
                x, y = pos[v]
                ax.add_patch(Rectangle((x - 0.45, y - 0.45), 0.9, 0.9, facecolor="white", alpha=0.45, lw=0))
            title(ax, "permute (ou .T) : un autre ordre de lecture")
            ax.annotate("", xy=band_xy(current[1]), xytext=band_xy(current[0]),
                        arrowprops=dict(arrowstyle="-|>", color=ORANGE, lw=1.8, connectionstyle="arc3,rad=-0.3"))
            seq = ", ".join(str(v) for v in read)
            caption(ax, f"a.T lue ligne par ligne : {seq}" + (", ..." if k < 6 else ""))
            if k == 6:
                ax.text(11.0, 6.2, "la lecture saute dans la mémoire :\nvue non contiguë\n"
                        "a.T.view(12) refuse\na.T.reshape(12) copie", ha="left", va="center", fontsize=9.5,
                        color=INK, linespacing=1.4)
        elif f[0] == "img":
            kind = f[1]
            draw_band(ax, labels=IMG_LABELS, faces=IMG_FACES)
            draw_image(ax, 0.6, 4.6, PIXELS, title="x : (H, W, C)")
            if kind == "start":
                title(ax, "Une image 2 x 2 en couleur, rangée (H, W, C)")
                caption(ax, "en mémoire : R, V, B du pixel 0, puis du pixel 1...")
                return
            if kind.startswith("wrong"):
                title(ax, "x.reshape(3, 2, 2) : la mémoire relue dans l'ordre")
                draw_planes(ax, 4.4, 4.8, WRONG_PLANES)
                ax.text(4.4, 6.78, "« canaux » [c] : (C, H, W)", ha="left", va="bottom", fontsize=9, color=INK)
                if kind == "wrong_image":
                    draw_image(ax, 11.8, 4.6, planes_to_image(WRONG_PLANES), title="l'image lue",
                               mark=False)
                    caption(ax, "chaque « canal » mélange R, V et B : pixels mélangés", color=BAD)
                else:
                    caption(ax, "le canal [0] reçoit R0 V0 B0 R1 : les 4 premières cases")
                return
            title(ax, "x.permute(2, 0, 1) : lire la mémoire par sauts de 3")
            filled = f[2] if kind == "right" else 3
            draw_planes(ax, 4.4, 4.8, RIGHT_PLANES, filled=filled)
            ax.text(4.4, 6.78, "canaux [c] : (C, H, W)", ha="left", va="bottom", fontsize=9, color=INK)
            if kind == "right":
                c = filled - 1
                read = [int(v) for v in RIGHT_PLANES[c].reshape(4)]
                for v in read:
                    frame_around(ax, *band_xy(v))
                caption(ax, f"canal [{c}] ({CH[c]}) : cases {', '.join(str(v) for v in read)} de la mémoire")
            else:
                draw_image(ax, 11.8, 4.6, planes_to_image(RIGHT_PLANES), title="l'image lue",
                           mark=True)
                caption(ax, "chaque canal est pur : la bonne image", color=GOOD)
        else:                                          # the summary, the fixed version
            title(ax, "reshape garde l'ordre de la mémoire ; permute le change")
            for v in range(12):
                j, i = divmod(v, 6)
                square(ax, 0.75 + 0.6 * j, 8.25 - 0.6 * i, str(v), SHADE[v], size=0.55, fontsize=8,
                       text_color="white" if v >= 6 else INK)
            ax.text(0.45, 8.7, "a.T : (6, 2)", ha="left", va="bottom", fontsize=9, color=INK)
            ax.text(2.25, 6.75, "lue ligne par ligne :\n0, 6, 1, 7, 2, 8...\nnon contiguë :\nview refuse,\n"
                    "reshape copie", ha="left", va="center", fontsize=9, color=INK, linespacing=1.35)
            ax.plot([5.5, 5.5], [3.3, 9.1], color=GREY, lw=1)
            draw_image(ax, 5.9, 5.1, PIXELS, size=0.8, title="x : (H, W, C)")
            ax.text(8.4, 8.75, "x.reshape(3, 2, 2)", ha="left", va="center", fontsize=9, color=INK,
                    family="monospace")
            draw_planes(ax, 8.4, 7.0, WRONG_PLANES, size=0.6)
            draw_image(ax, 13.6, 7.0, planes_to_image(WRONG_PLANES), size=0.6, mark=False)
            ax.text(8.4, 5.95, "x.permute(2, 0, 1)", ha="left", va="center", fontsize=9, color=INK,
                    family="monospace")
            draw_planes(ax, 8.4, 4.2, RIGHT_PLANES, size=0.6)
            draw_image(ax, 13.6, 4.2, planes_to_image(RIGHT_PLANES), size=0.6, mark=True)
            draw_band(ax, labels=IMG_LABELS, faces=IMG_FACES)
            caption(ax, "de (H, W, C) à (C, H, W) : permute, jamais reshape")

    return anim.gif(OUT / "anim_reshape_permute.gif", draw, frames=len(frames), fps=2.5, hold_last=3.0,
                    size=(720, 400), setup=setup, colors=128)


# ------------------------------------------------------------------ 2. the token in the loop of fit() (A5-32)
STATIONS = {   # name: (x, y, w, h, label)
    "loader": (0.2, 5.15, 2.7, 1.5, "DataLoader\nmini-batches\nmélangés"),
    "avant": (3.5, 7.1, 3.7, 1.25, "passe avant\nlogits = model(xb)"),
    "loss": (9.9, 7.1, 3.7, 1.25, "loss\nloss_fn(logits, yb)"),
    "arriere": (9.9, 4.1, 3.7, 1.25, "passe arrière\nloss.backward()"),
    "maj": (3.5, 4.1, 3.7, 1.25, "mise à jour\noptimizer.step()"),
    "val": (14.2, 4.3, 3.6, 4.05, ""),
}
TRAIN_LOSS = [0.66, 0.47, 0.40]           # illustrative values (no exercise uses them)
VAL_LOSS = [0.52, 0.45, 0.43]
BATCH_LOSS = [[0.94, 0.71, 0.58], [0.51, 0.46, 0.44], [0.42, 0.40, 0.38]]


def padlock(ax, x, y, s=0.5, color=MUTED):
    """A small padlock: body centred at (x, y)."""
    ax.add_patch(Arc((x, y + 0.35 * s), 0.6 * s, 0.9 * s, theta1=0, theta2=180, color=color, lw=2.2))
    ax.add_patch(FancyBboxPatch((x - 0.45 * s, y - 0.45 * s), 0.9 * s, 0.8 * s,
                                boxstyle="round,pad=0.02,rounding_size=0.06", facecolor=color, edgecolor=color))


def anim_fit_boucle():
    rng = np.random.default_rng(2323)
    weights = [rng.normal(0, 0.6, (3, 4))]
    for _ in range(9):
        weights.append(weights[-1] + rng.normal(0, 0.35, (3, 4)))
    frames = [(1, 1, "loader"), (1, 1, "avant"), (1, 1, "loss"), (1, 1, "arriere"), (1, 1, "maj"),
              (1, 2, "avant"), (1, 2, "maj"), (1, 3, "avant"), (1, 3, "maj"), (1, 0, "val"),
              (2, 1, "maj"), (2, 2, "maj"), (2, 3, "maj"), (2, 0, "val"),
              (3, 1, "maj"), (3, 2, "maj"), (3, 3, "maj"), (3, 0, "val")]

    def updates_done(epoch, batch, station):
        done = 3 * (epoch - 1) + (batch if station == "maj" else batch - 1)
        return 3 * epoch if station == "val" else max(done, 0)

    def setup(fig):
        ax = full_axes(fig)
        hist = fig.add_axes([0.08, 0.1, 0.86, 0.2])
        return ax, hist

    def box(ax, name, active, color):
        x, y, w, h, label = STATIONS[name]
        face = color if active else LIGHT
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.15",
                                    facecolor=face, edgecolor=color, lw=1.6))
        if label:
            ax.text(x + w / 2, y + h / 2, label, ha="center", va="center", fontsize=8.2,
                    color="white" if active else INK, family="monospace", linespacing=1.3)

    def arrow(ax, a, b, color=GREY, rad=0.0):
        ax.add_patch(FancyArrowPatch(a, b, arrowstyle="-|>", mutation_scale=12, color=color, lw=1.4,
                                     connectionstyle=f"arc3,rad={rad}", shrinkA=0, shrinkB=0))

    def token(ax, x, y, grey=False):
        face = MUTED if grey else ORANGE
        ax.add_patch(FancyBboxPatch((x - 0.55, y - 0.3), 1.1, 0.6, boxstyle="round,pad=0.02,rounding_size=0.12",
                                    facecolor=face, edgecolor=INK, lw=1.0, zorder=6))
        ax.text(x, y, "xb, yb", ha="center", va="center", fontsize=8, color="white", family="monospace",
                zorder=7, fontweight="bold")

    def draw(axes, t):
        ax, hist = axes
        epoch, batch, station = frames[t]
        k = updates_done(epoch, batch, station)
        in_val = station == "val"
        # the loop: arrows first
        arrow(ax, (2.9, 6.3), (3.5, 7.3))
        arrow(ax, (7.2, 7.72), (9.9, 7.72))
        arrow(ax, (11.75, 7.1), (11.75, 5.35))
        arrow(ax, (9.9, 4.72), (7.2, 4.72))
        arrow(ax, (3.5, 4.9), (2.9, 5.5))
        for name, color in [("loader", TEAL), ("avant", BLUE), ("loss", BLUE), ("arriere", ORANGE), ("maj", ORANGE)]:
            box(ax, name, station == name, color)
        ax.text(8.55, 8.85, "pour chaque mini-batch, en mode model.train()", ha="center", va="center", fontsize=8.5,
                color=MUTED if in_val else INK, family="monospace")
        # the weights, in the middle of the loop
        ax.text(8.55, 6.95, "poids", ha="center", va="bottom", fontsize=8.5, color=INK)
        w = weights[k]
        cmap = wbplot.diverging_cmap()
        for i in range(3):
            for j in range(4):
                ax.add_patch(Rectangle((7.55 + 0.5 * j, 6.4 - 0.5 * i), 0.46, 0.46,
                                       facecolor=cmap(float(np.clip(0.5 + w[i, j] / 3.0, 0, 1))), edgecolor="white",
                                       lw=0.8))
        ax.text(8.55, 5.0, f"{k} mise{'s' if k > 1 else ''} à jour", ha="center", va="center", fontsize=8.2,
                color=MUTED, family="monospace")
        # the validation box
        x, y, wv, hv, _ = STATIONS["val"]
        ax.add_patch(FancyBboxPatch((x, y), wv, hv, boxstyle="round,pad=0.02,rounding_size=0.15",
                                    facecolor=MUTED if in_val else LIGHT, edgecolor=MUTED, lw=1.6))
        tc = "white" if in_val else INK
        ax.text(x + wv / 2, y + hv - 0.35, "fin d'epoch :\nvalidation", ha="center", va="top", fontsize=9, color=tc,
                linespacing=1.3)
        ax.text(x + wv / 2, y + 1.35, "model.eval()\ninference_mode()", ha="center", va="center", fontsize=8.2,
                color=tc, family="monospace", linespacing=1.3)
        padlock(ax, x + wv / 2, y + 2.3, s=0.55, color="white" if in_val else MUTED)
        arrow(ax, (13.6, 7.72), (14.2, 7.72), color=MUTED, rad=0.0)
        # the token
        if in_val:
            token(ax, x + wv / 2, y + 0.5, grey=True)
            status = f"epoch {epoch} · validation : aucun gradient, poids inchangés"
        else:
            sx, sy, sw, sh, _ = STATIONS[station]
            below = {"loader": sy - 0.4, "avant": sy - 0.45, "loss": sy - 0.45, "arriere": sy + sh + 0.45,
                     "maj": sy + sh + 0.45}[station]
            token(ax, sx + sw / 2, below)
            loss = BATCH_LOSS[epoch - 1][batch - 1]
            extra = {"loss": f" · loss = {num(loss)}", "maj": " · les poids changent",
                     "arriere": " · gradients dans p.grad", "avant": "", "loader": ""}[station]
            status = f"epoch {epoch} · mini-batch {batch}/3{extra}"
        ax.text(0.3, 9.5, status, ha="left", va="center", fontsize=10, color=INK, family="monospace",
                fontweight="bold")
        # the history
        n = epoch if in_val else epoch - 1
        hist.set_xlim(0.7, 3.3)
        hist.set_ylim(0.3, 0.75)
        hist.set_xticks([1, 2, 3])
        hist.set_yticks([0.4, 0.6])
        hist.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _p: num(v, 1)))
        hist.tick_params(labelsize=8)
        hist.set_xlabel("epoch", fontsize=8.5, labelpad=1)
        if n:
            e = np.arange(1, n + 1)
            hist.plot(e, TRAIN_LOSS[:n], "o-", color=BLUE, lw=1.8, ms=5, label="train_loss")
            hist.plot(e, VAL_LOSS[:n], "s--", color=TEAL, lw=1.8, ms=5, label="val_loss")
            hist.legend(fontsize=7.5, loc="upper right", frameon=False)
        hist.text(0.01, 0.95, "historique", transform=hist.transAxes, fontsize=8.5, va="top", color=INK)

    return anim.gif(OUT / "anim_fit_boucle.gif", draw, frames=len(frames), fps=2.5, hold_last=2.5,
                    size=(720, 400), setup=setup, colors=96)


# ------------------------------------------------------------------ 3. the images of the flashcards
def anki_arret() -> None:
    """A validation loss over 14 epochs; question: with patience 3, where does it stop, which weights are reloaded?"""
    losses = [0.70, 0.55, 0.48, 0.46, 0.47, 0.45, 0.455, 0.46, 0.47, 0.48, 0.44, 0.49, 0.50, 0.52]
    fig, ax = plt.subplots(figsize=(6.0, 2.8))
    e = np.arange(1, len(losses) + 1)
    ax.plot(e, losses, "o-", color=TEAL, lw=1.8, ms=5)
    for x, v in zip(e, losses):
        ax.text(x, v + 0.012, num(v, 3), ha="center", va="bottom", fontsize=7, color=INK)
    ax.set_xticks(e)
    ax.set_xlabel("epoch")
    ax.set_ylabel("loss de validation")
    ax.set_ylim(0.40, 0.75)
    ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _p: num(v, 2)))
    save(fig, "anki_arret.png")


def anki_image_melangee() -> None:
    """A 2 x 2 colour image and the image that a reshape (instead of a permute) gives; no answer written."""
    fig, ax = plt.subplots(figsize=(4.4, 2.2))
    ax.set_xlim(0, 8)
    ax.set_ylim(0, 3.6)
    ax.axis("off")
    draw_image(ax, 0.6, 0.5, PIXELS, size=1.1, title="avant : (H, W, C)")
    ax.annotate("", xy=(5.0, 1.6), xytext=(3.2, 1.6), arrowprops=dict(arrowstyle="-|>", color=INK, lw=1.4))
    ax.text(4.1, 1.85, "?", ha="center", va="bottom", fontsize=12, color=INK)
    draw_image(ax, 5.3, 0.5, planes_to_image(WRONG_PLANES), size=1.1, title="après, affichée")
    save(fig, "anki_image_melangee.png")


def anki_courbes() -> None:
    """Train loss going down, validation loss going up again, validation accuracy still rising."""
    e = np.arange(1, 31)
    train = 0.62 * np.exp(-e / 7) + 0.05
    val = 0.42 + 0.0009 * (e - 9) ** 2 - 0.08 * np.exp(-e / 3)
    acc = 0.83 + 0.065 * (1 - np.exp(-e / 6))
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(7.2, 2.6))
    a1.plot(e, train, color=BLUE, lw=1.8, label="loss d'entraînement")
    a1.plot(e, val, color=TEAL, lw=1.8, ls="--", label="loss de validation")
    a1.set_xlabel("epoch")
    a1.legend(fontsize=7.5, frameon=False)
    a2.plot(e, acc, color=ORANGE, lw=1.8, label="accuracy de validation")
    a2.set_xlabel("epoch")
    a2.legend(fontsize=7.5, frameon=False, loc="lower right")
    for a in (a1, a2):
        a.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _p: num(v, 2)))
    fig.tight_layout()
    save(fig, "anki_courbes.png")


def anki_debut() -> None:
    """The first epochs of two trainings on 10 balanced classes: one starts near 2.3, the other far above."""
    steps = np.arange(0, 41)
    normal = 2.30 * np.exp(-steps / 12) + 0.55 * (1 - np.exp(-steps / 12))
    odd = 9.5 * np.exp(-steps / 6) + 0.7 * (1 - np.exp(-steps / 6))
    fig, ax = plt.subplots(figsize=(5.6, 2.6))
    ax.plot(steps, normal, color=BLUE, lw=1.8, label="entraînement A")
    ax.plot(steps, odd, color=ORANGE, lw=1.8, ls="--", label="entraînement B")
    ax.set_xlabel("mise à jour")
    ax.set_ylabel("loss du mini-batch")
    ax.legend(fontsize=8, frameon=False)
    ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _p: num(v, 1)))
    save(fig, "anki_debut.png")


def main() -> int:
    wbplot.set_style()
    for info in (anim_reshape_permute(), anim_fit_boucle()):
        print(f"✅ {info}")
    wbplot.set_style()
    anki_arret()
    anki_image_melangee()
    anki_courbes()
    anki_debut()
    return 0


if __name__ == "__main__":
    sys.exit(main())
