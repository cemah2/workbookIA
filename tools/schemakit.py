"""Planche à dessin des « fiches de schémas » (``07_fiche_schemas.md`` d'un chapitre, ``SCHEMAS.md`` d'un projet).

Une fiche de schémas raconte un chapitre (ou un mini-projet) en images. Elle montre les figures de la fiche et
ajoute des schémas, déclarés dans ``tools/schemas/*.py`` avec le décorateur ``schema`` :

    @schema("ch00a_python", "fstring", "4", "Une f-string remplace chaque accolade par une valeur",
            "Le texte alternatif, qui décrit le dessin…", "La légende : ce qu'il faut regarder.", 200)
    def fstring(d):
        d.box(40, 60, 120, 44, "nom", color="blue")
        ...

La fonction reçoit une ``Board`` : une planche de 720 unités de large et ``height`` de haut, dont l'axe y descend
(on dessine comme on lit), titre déjà écrit. Couleurs et encres sont celles de ``wb.plot`` (docs/VISUELS.md §1) :
le texte est toujours à l'encre, les quatre premières couleurs de ``CATEGORICAL`` servent aux formes (plus le gris,
et ``GOOD`` / ``BAD`` pour un verdict), et une couleur ne porte jamais seule une information : chaque forme colorée
a son texte.

Règles (BIBLE §22, fiches de schémas) : un schéma est original, ne recopie aucune figure du livre, ne donne jamais
la réponse d'un exercice ni d'un ✋, ni l'issue d'un 🔮 (aucun nombre, ou ceux du texte visible de la fiche, ou
un exemple que la légende annonce comme choisi), et n'invente aucune mesure. ``check_layout`` signale les textes
qui sortent de l'image, se chevauchent ou débordent de leur boîte : après un changement, regarde l'image.
"""

from __future__ import annotations

import sys
from collections.abc import Callable
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import numpy as np  # noqa: E402
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch, Polygon, Rectangle  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from wb import plot as wbplot  # noqa: E402  (la palette commune des notebooks et des figures)

WIDTH = 720            # unités de la planche
INCHES = 8.0           # largeur de l'image
DPI = 140              # 1 120 pixels de large : net à l'écran, léger une fois réduit à 256 couleurs
BASE, SMALL = 10.0, 9.0
INK, MUTED = wbplot.TEXT, wbplot.TEXT_MUTED
MONO = {"fontfamily": "DejaVu Sans Mono"}
_C = wbplot.CATEGORICAL
COLORS = {"blue": _C[0], "orange": _C[1], "aqua": _C[2], "yellow": _C[3], "red": wbplot.BAD, "green": wbplot.GOOD,
          "violet": _C[6], "gray": "#8a8984"}
TINTS = {"blue": "#e1edfb", "orange": "#fce6dc", "aqua": "#d8f3e9", "yellow": "#fdf0cc", "red": "#f9e0e0",
         "green": "#dcefdc", "violet": "#e6e3f6", "gray": "#ecebe8", "pale": "#f4f3f0", "white": "#ffffff"}
SCHEMAS: dict[tuple[str, str], Callable] = {}    # (dossier du chapitre ou "projets/<dossier>", nom) → dessin
META: dict[tuple[str, str], dict] = {}           # la même clé → section, titre, texte alternatif, légende, rang


def set_style() -> None:
    """Réglages de matplotlib pour les schémas : ceux de ``wb.plot``, contours des formes rétablis, sans grille."""
    wbplot.set_style()
    matplotlib.rcParams.update({"font.size": BASE, "text.color": INK, "patch.linewidth": 1.0, "axes.grid": False})


def fr(value: float, decimals: int = 2) -> str:
    """Un nombre à la française : virgule décimale, espace fine tous les trois chiffres, signe moins typographique."""
    text = f"{value:,.{decimals}f}".replace(",", "\u202f").replace(".", ",")
    return text.replace("-", "−")


def light(name: str) -> str:
    """The fill of a shape: the tint of a named colour, or the colour given."""
    return TINTS.get(name, name)


def strong(name: str) -> str:
    """The plain colour (strokes, bars, dots) of a named colour."""
    return COLORS.get(name, {"pale": COLORS["gray"], "white": COLORS["gray"]}.get(name, name))


def schema(where: str, name: str, section: str, title: str, alt: str, caption: str, height: float = 220):
    """Declare a diagram of a fiche de schémas.

    ``where`` : le dossier du chapitre (« ch23_pytorch_1 ») ou du projet (« projets/partie_1_detecteur_langue ») ;
    ``section`` : la section de la fiche qu'il illustre (« 23.6 » pour « ## 23.6 · … »), ou la rubrique d'une fiche
    de projet (``mission``, ``protocole``, ``idees``, ``deroule``, ``grille``) ; ``title`` : le message, écrit en
    haut de l'image (78 caractères au plus) ; ``alt`` : le texte alternatif, qui décrit le dessin ; ``caption`` : la
    ligne sous l'image, qui dit quoi regarder (« *À regarder : …* » dans la fiche de schémas).
    """
    if (where, name) in SCHEMAS:
        raise ValueError(f"schéma déclaré deux fois : {where}/{name}")
    assert caption[-1] in ".?…" and not set(caption) & set("*$"), f"{where}/{name} : la légende finit par un point, sans * ni $"
    assert len(alt) >= 60 and alt[-1] == "." and not set(alt) & set('[]"<>*$'), f"{where}/{name} : texte alternatif"
    assert len(title) <= 78, f"{where}/{name} : titre trop long ({len(title)} caractères, 78 au plus)"

    def register(function: Callable) -> Callable:
        def draw():
            set_style()
            board = Board(height, title)
            function(board)
            return board.fig

        draw.__name__ = function.__name__
        SCHEMAS[(where, name)] = draw
        META[(where, name)] = {"section": section, "title": title, "alt": alt, "caption": caption, "rank": len(META)}
        return draw

    return register


class Board:
    """A board: ``d.box(...)``, ``d.arrow(...)``, ``d.text(...)``… Coordinates in units, y pointing down."""

    def __init__(self, height: float, title: str):
        import matplotlib.pyplot as plt

        self.h = height
        self.fig = plt.figure(figsize=(INCHES, INCHES * height / WIDTH))
        self.ax = self.fig.add_axes((0, 0, 1, 1))
        self.ax.set_xlim(0, WIDTH)
        self.ax.set_ylim(height, 0)
        self.ax.set_aspect("equal")
        self.ax.axis("off")
        self.fig.board = self
        self.contents: list[tuple[object, tuple[float, float, float, float]]] = []   # a text and the box that holds it
        self.text(12, 15, title, size=BASE + 1, weight="bold", ha="left")

    # ── shapes ──────────────────────────────────────────────────────────────────────────────────────────────
    def rect(self, x, y, w, h, fill="gray", edge="auto", lw=1.2, ls="-", radius=0.0, z=2, solid=False):
        """A rectangle whose top-left corner is (x, y). A named fill gets an edge of its colour; ``solid``: the
        plain colour, no edge (a bar, a data cell)."""
        ec = (strong(fill) if fill in TINTS else "none") if edge == "auto" else strong(edge)
        if fill in ("white", "pale") and edge == "auto":
            ec = "#b8bec4"
        if solid:
            self.ax.add_patch(Rectangle((x, y), w, h, fc=strong(fill), ec="none", zorder=z))
            return
        if radius:
            patch = FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={radius}", fc=light(fill), ec=ec,
                                   lw=lw, ls=ls, zorder=z)
        else:
            patch = Rectangle((x, y), w, h, fc=light(fill), ec=ec, lw=lw, ls=ls, zorder=z)
        self.ax.add_patch(patch)

    def group(self, x, y, w, h, label=None, color="gray", ls="--"):
        """A dashed frame around a group, with a label at the top left."""
        self.ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=9", fc="none",
                                         ec=strong(color), lw=1.1, ls=ls, zorder=1))
        if label:
            self.text(x + 8, y - 9, label, size=SMALL, color=MUTED, ha="left")

    def circle(self, x, y, r, fill="gray", edge="auto", lw=1.2, z=3):
        """A disc: a named fill gives a tint and a coloured edge."""
        ec = (strong(fill) if fill in TINTS else "white") if edge == "auto" else strong(edge)
        self.ax.add_patch(Circle((x, y), r, fc=light(fill), ec=ec, lw=lw, zorder=z))

    def dot(self, x, y, color="blue", r=4.5, z=5):
        """A plain dot."""
        self.ax.add_patch(Circle((x, y), r, fc=strong(color), ec="white", lw=1.0, zorder=z))

    def poly(self, points, fill="gray", edge="none", lw=1.2, z=3):
        self.ax.add_patch(Polygon(points, closed=True, fc=light(fill), ec=strong(edge), lw=lw, zorder=z,
                                  joinstyle="round"))

    def line(self, x1, y1, x2, y2, color=MUTED, lw=1.3, ls="-", z=2):
        self.ax.plot([x1, x2], [y1, y2], color=strong(color), lw=lw, ls=ls, zorder=z, solid_capstyle="round")

    def trace(self, xs, ys, color=INK, lw=2.0, ls="-", z=3):
        self.ax.plot(xs, ys, color=strong(color), lw=lw, ls=ls, zorder=z)

    def arrow(self, x1, y1, x2, y2, color=MUTED, lw=1.3, head=10, ls="-", rad=0.0, z=4):
        self.ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>", mutation_scale=head, lw=lw, ls=ls,
                                          color=strong(color), connectionstyle=f"arc3,rad={rad}", shrinkA=0,
                                          shrinkB=0, zorder=z))

    def path(self, points, color=MUTED, lw=1.3, ls="-", head=10):
        """A broken arrow through ``points``; the head is at the last one."""
        xs, ys = zip(*points[:-1])
        self.ax.plot(xs, ys, color=strong(color), lw=lw, ls=ls, zorder=4, solid_capstyle="butt")
        self.arrow(*points[-2], *points[-1], color=color, lw=lw, head=head, ls=ls)

    # ── text ────────────────────────────────────────────────────────────────────────────────────────────────
    def text(self, x, y, s, size=BASE, color=INK, ha="center", va="center", weight="normal", inside=None, **kw):
        """A text. ``inside``: the box (x, y, w, h) that must hold it (checked by ``check_layout``)."""
        artist = self.ax.text(x, y, s, fontsize=size, color=strong(color), ha=ha, va=va, fontweight=weight, zorder=6,
                              linespacing=1.3, **kw)
        if inside is not None:
            self.contents.append((artist, inside))
        return artist

    def lines(self, x, y, texts, step=16, size=SMALL, color=MUTED, ha="center", weight="normal", **kw):
        """Several lines of text from ``y`` down; returns the y of the next line."""
        for s in texts:
            if s:
                self.text(x, y, s, size=size, color=color, ha=ha, weight=weight, **kw)
            y += step
        return y

    def note(self, y, *texts, size=SMALL, color=MUTED, x=WIDTH / 2, weight="normal"):
        """One or several centred lines of annotation, in gray."""
        self.lines(x, y, texts, size=size, color=color, weight=weight)

    def code(self, x, y, rows, w=None, step=15, size=SMALL, fill="pale"):
        """A few lines of code in a light panel; (x, y) is the top-left corner. Returns the bottom of the panel."""
        w = w or max(len(s) for s in rows) * 6.5 + 22
        h = len(rows) * step + 12
        self.rect(x, y, w, h, fill, edge="#d5d9dd", radius=5, lw=0.9)
        for i, s in enumerate(rows):
            self.text(x + 10, y + 13 + i * step, s, size=size, ha="left", inside=(x + 4, y, w - 8, h), **MONO)
        return y + h

    # ── assembled pieces ────────────────────────────────────────────────────────────────────────────────────
    def box(self, x, y, w, h, title, sub=None, color="blue", weight=None, edge="auto", ls="-", size=BASE, radius=7,
            mono=False):
        """A rounded box whose top-left corner is (x, y): a title and, below it, a smaller second line."""
        self.rect(x, y, w, h, color, edge=edge, ls=ls, radius=radius)
        zone = (x + 3, y, w - 6, h)
        kw = MONO if mono else {}
        if sub:
            k = sub.count("\n") + 1                   # une seconde ligne sur plusieurs lignes : le bloc se recentre
            line = SMALL / 0.82 * 1.3
            top = y + h / 2 - (size / 0.82 + 4 + k * line) / 2
            self.text(x + w / 2, top + size / 0.82 / 2, title, size=size, weight=weight or "bold", inside=zone, **kw)
            self.text(x + w / 2, top + size / 0.82 + 4 + k * line / 2, sub, size=SMALL, color=MUTED, inside=zone)
        elif title:
            self.text(x + w / 2, y + h / 2, title, size=size, weight=weight or "normal", inside=zone, **kw)

    def chain(self, y, items, x0=20, x1=700, h=52, gap=28, arrows=True, color=MUTED):
        """Boxes of the same width joined by arrows. ``items``: (title, second line or None, colour).
        Returns the centres of the boxes and their width."""
        n = len(items)
        w = (x1 - x0 - (n - 1) * gap) / n
        centres = []
        for i, (title, sub, c) in enumerate(items):
            x = x0 + i * (w + gap)
            self.box(x, y, w, h, title, sub, c, weight="bold")
            centres.append(x + w / 2)
            if arrows and i < n - 1:
                self.arrow(x + w + 4, y + h / 2, x + w + gap - 4, y + h / 2, color=color, head=9)
        return centres, w

    def cards(self, y, h, items, x0=20, x1=700, gap=14, step=16):
        """Cards side by side. ``items``: (colour, title, lines) or (colour, title, lines, footer in bold)."""
        n = len(items)
        w = (x1 - x0 - (n - 1) * gap) / n
        for i, item in enumerate(items):
            c, title, body = item[:3]
            x = x0 + i * (w + gap)
            zone = (x + 3, y, w - 6, h)
            self.rect(x, y, w, h, c, radius=9)
            self.text(x + w / 2, y + 19, title, weight="bold", inside=zone)
            yy = y + 42
            for s in body:
                self.text(x + w / 2, yy, s, size=SMALL, color=MUTED, inside=zone)
                yy += step
            if len(item) > 3 and item[3]:
                self.text(x + w / 2, y + h - 15, item[3], size=SMALL, weight="bold", inside=zone)
        return w

    def table(self, x, y, columns, rows, widths, hl=26, color="blue", size=SMALL, mono=()):
        """A table of text: a coloured header, then rows. (x, y): top-left corner; ``mono``: the columns written in
        a fixed-width font. Returns the bottom of the table."""
        xx = x
        for name, w in zip(columns, widths):
            self.rect(xx + 1, y + 1, w - 2, hl - 2, color)
            if name:
                self.text(xx + w / 2, y + hl / 2, name, size=size, weight="bold", inside=(xx, y, w, hl))
            xx += w
        for i, row in enumerate(rows):
            xx, yy = x, y + (i + 1) * hl
            for j, (cell, w) in enumerate(zip(row, widths)):
                self.rect(xx + 1, yy + 1, w - 2, hl - 2, "pale" if j else "gray", edge="none")
                if str(cell):
                    self.text(xx + w / 2, yy + hl / 2, str(cell), size=size, weight="bold" if j == 0 else "normal",
                              inside=(xx, yy, w, hl), **(MONO if j in mono else {}))
                xx += w
        return y + (len(rows) + 1) * hl

    def cells(self, x, y, values, cw=40, ch=30, color="gray", strong_at=(), strong_color="orange", size=BASE,
              above=None, **kw):
        """A row of cells; ``strong_at``: the positions to bring out; ``above``: small texts over the cells."""
        for i, v in enumerate(values):
            self.rect(x + i * cw + 1.5, y + 1.5, cw - 3, ch - 3, strong_color if i in strong_at else color)
            if str(v):
                self.text(x + i * cw + cw / 2, y + ch / 2, str(v), size=size,
                          weight="bold" if i in strong_at else "normal", inside=(x + i * cw, y, cw, ch), **kw)
            if above is not None:
                self.text(x + i * cw + cw / 2, y - 10, str(above[i]), size=SMALL, color=MUTED)

    def grid(self, x, y, values, c=30, fill="gray", fills=None, size=BASE, ch=None, **kw):
        """A table of cells (width ``c``, height ``ch``) whose top-left corner is (x, y); ``fills[i][j]`` replaces a
        colour."""
        ch = ch or c
        for i, row in enumerate(values):
            for j, v in enumerate(row):
                tint = fills[i][j] if fills is not None and fills[i][j] is not None else fill
                self.rect(x + j * c + 1.2, y + i * ch + 1.2, c - 2.4, ch - 2.4, tint)
                if v is not None and str(v) != "":
                    self.text(x + j * c + c / 2, y + i * ch + ch / 2, str(v), size=size, **kw)

    def hbars(self, x, y, w, items, vmax, hb=18, step=28):
        """Horizontal bars. ``items``: (name, value, colour, text after the bar)."""
        for i, (name, v, c, after) in enumerate(items):
            yy = y + i * step
            length = max(2.0, w * v / vmax)
            self.text(x - 8, yy + hb / 2, name, size=SMALL, color=MUTED, ha="right")
            self.ax.add_patch(Rectangle((x, yy), length, hb, fc=strong(c), ec="none", zorder=2))
            self.text(x + length + 7, yy + hb / 2, after, size=SMALL, weight="bold", ha="left")

    def stack(self, x, y, w, h, n, color="blue", step=5):
        """A pile of ``n`` cards (4 drawn at most): layers, blocks. The front card is at (x, y)."""
        k = min(n, 4)
        for i in range(k):
            self.rect(x + (k - 1 - i) * step, y - (k - 1 - i) * step, w, h, color, z=2 + i)

    def network(self, x0, y0, layers, dx=90, dy=30, r=9, colors=None, edges="#c9cdd2"):
        """A small dense network: ``layers`` gives the number of neurons of each layer. Returns the centres."""
        centres = []
        tall = max(layers)
        for k, n in enumerate(layers):
            centres.append([(x0 + k * dx, y0 + (tall - n) * dy / 2 + i * dy) for i in range(n)])
        for a, b in zip(centres, centres[1:]):
            for p in a:
                for q in b:
                    self.line(*p, *q, color=edges, lw=0.8, z=1)
        for k, layer in enumerate(centres):
            for p in layer:
                self.circle(*p, r, (colors or ["blue"] * len(layers))[k], lw=1.0)
        return centres


class Frame:
    """A coordinate frame on a board: the zone (x, y, w, h) stands for ``xlim`` × ``ylim`` (mathematical y, up)."""

    def __init__(self, d: Board, x, y, w, h, xlim=(0, 1), ylim=(0, 1)):
        self.d, self.x, self.y, self.w, self.h, self.xlim, self.ylim = d, x, y, w, h, xlim, ylim

    def px(self, v):
        return self.x + (np.asarray(v, dtype=float) - self.xlim[0]) / (self.xlim[1] - self.xlim[0]) * self.w

    def py(self, v):
        return self.y + self.h - (np.asarray(v, dtype=float) - self.ylim[0]) / (self.ylim[1] - self.ylim[0]) * self.h

    def axes(self, xlabel=None, ylabel=None, x0=None, y0=None, color="#b8bec4"):
        """The two axes: at y = ``y0`` and x = ``x0`` (0 when it is in the zone, else the bottom or left edge)."""
        y0 = (0 if self.ylim[0] <= 0 <= self.ylim[1] else self.ylim[0]) if y0 is None else y0
        x0 = (0 if self.xlim[0] <= 0 <= self.xlim[1] else self.xlim[0]) if x0 is None else x0
        self.d.line(self.x, self.py(y0), self.x + self.w, self.py(y0), color=color, lw=1.0, z=1)
        self.d.line(self.px(x0), self.y, self.px(x0), self.y + self.h, color=color, lw=1.0, z=1)
        if xlabel:
            self.d.text(self.x + self.w, self.py(y0) + 12, xlabel, size=SMALL, color=MUTED, ha="right")
        if ylabel:
            self.d.text(self.px(x0) + 6, self.y - 2, ylabel, size=SMALL, color=MUTED, ha="left")

    def curve(self, xs, ys, color=INK, lw=2.0, ls="-", z=3):
        """A curve; what leaves the zone is not drawn."""
        xs, ys = np.asarray(xs, dtype=float), np.asarray(ys, dtype=float)
        outside = (ys < self.ylim[0]) | (ys > self.ylim[1]) | (xs < self.xlim[0]) | (xs > self.xlim[1])
        self.d.trace(self.px(xs), self.py(np.where(outside, np.nan, ys)), color=color, lw=lw, ls=ls, z=z)

    def area(self, xs, ys, fill="blue", base=0.0, z=2):
        xs, ys = np.asarray(xs, dtype=float), np.asarray(ys, dtype=float)
        points = ([(self.px(xs[0]), self.py(base))] + list(zip(self.px(xs), self.py(ys)))
                  + [(self.px(xs[-1]), self.py(base))])
        self.d.poly(points, fill=fill, z=z)

    def dot(self, x, y, color="blue", r=4.0):
        self.d.dot(self.px(x), self.py(y), color=color, r=r)

    def segment(self, x1, y1, x2, y2, color=MUTED, lw=1.3, ls="-", z=2):
        self.d.line(self.px(x1), self.py(y1), self.px(x2), self.py(y2), color=color, lw=lw, ls=ls, z=z)

    def arrow(self, x1, y1, x2, y2, color=MUTED, lw=1.5, head=10, ls="-", rad=0.0):
        self.d.arrow(self.px(x1), self.py(y1), self.px(x2), self.py(y2), color=color, lw=lw, head=head, ls=ls, rad=rad)

    def label(self, x, y, s, dx=0.0, dy=0.0, **kw):
        """A text at (x, y), shifted by (dx, dy) units of the board."""
        return self.d.text(self.px(x) + dx, self.py(y) + dy, s, **kw)


def check_layout(fig) -> list[str]:
    """Les défauts de mise en page d'une planche : un texte hors de l'image, deux textes qui se chevauchent, un
    texte plus large que sa boîte, une police de moins de 9 points."""
    board = fig.board
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    width, height = fig.canvas.get_width_height()
    texts = [(t, t.get_window_extent(renderer)) for t in board.ax.texts if t.get_text().strip()]
    defects = []
    for t, b in texts:
        short = t.get_text()[:34]
        if b.x0 < 2 or b.x1 > width - 2 or b.y0 < 1 or b.y1 > height - 1:
            defects.append(f"texte hors de l'image : « {short} »")
        if t.get_fontsize() < 9:
            defects.append(f"police de moins de 9 points : « {short} »")
    for i, (t, a) in enumerate(texts):
        for u, b in texts[i + 1:]:
            if min(a.x1, b.x1) - max(a.x0, b.x0) > 2 and min(a.y1, b.y1) - max(a.y0, b.y0) > 2.5:
                defects.append(f"textes superposés : « {t.get_text()[:26]} » et « {u.get_text()[:26]} »")
    for artist, (x, y, w, h) in board.contents:
        b = artist.get_window_extent(renderer)
        (x0, _), (x1, _) = board.ax.transData.transform((x, y + h)), board.ax.transData.transform((x + w, y))
        if b.x0 < x0 - 1 or b.x1 > x1 + 1:
            defects.append(f"texte plus large que sa boîte : « {artist.get_text()[:34]} »")
    return defects
