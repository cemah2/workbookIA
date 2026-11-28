"""The provided cells of chapter 21 written in V6 (session 80), read by build_ch21.py (used by Claude).

Each block between two markers ``# === cell: <name> ===`` is the source of one provided (never TODO, never
checked) cell of both notebooks:

- ``teaser`` (A5-41): the mise en bouche, three hand-made kernels applied to a CIFAR-10 photo by ``F.conv2d``;
- ``sizes`` (A5-02): the manipulation before 21.12, kernel size, stride, padding and dilation on a 9 × 9 image,
  the formula of the sizes recomputed in the title, the pixels that no window reads crossed out (four controls,
  beyond the rule of two sliders, because the storyboard asks for the four settings of the formula; the static
  grid shows five fixed scenarios, one per lesson);
- ``filter`` (A5-24): « dessine ton filtre » before 21.19, nine sliders, the sum of the weights and its sentence,
  the kernel applied to a photo and to a synthetic image (static: three fixed kernels);
- ``learn`` (A5-15): « voir les filtres apprendre » after 21.22 (optional), the first convolution of a fresh
  copy of the learner's convnet captured every few updates of a short training, with the activation map of one
  filter on one image;
- ``mirror`` (A5-11): « 🪞 le même calcul, deux écritures » at the end of 21.15, the learner's ``conv2d`` and
  ``F.conv2d`` side by side.

Run as a script, it executes the cells ``sizes`` and ``filter`` in static mode (a quick look at the grids).
"""

# This file is READ by build_ch21.py (split at the markers), never imported: the cells below run in a notebook,
# where ``wb``, ``torch``, ``nn``, ``F``, ``mylearn``, the data of the notebook and the learner's functions exist.
# A quick look at the static grids, from the repository: python tools/chapters/widgets_ch21.py
import re as _re
import sys as _sys
from pathlib import Path as _Path


def cell(name: str) -> str:
    """The source of the cell ``name`` (the text between its marker and the next one)."""
    text = _Path(__file__).read_text(encoding="utf-8").split("# === cells ===\n", 1)[1]
    blocks = _re.split(r"^# === cell: (\w+) ===\n", text, flags=_re.M)
    return dict(zip(blocks[1::2], blocks[2::2]))[name].strip("\n")


if __name__ == "__main__":
    import matplotlib

    matplotlib.use("Agg")
    _sys.path.insert(0, str(_Path(__file__).resolve().parents[2] / "src"))
    import wb

    for _name in ("teaser", "sizes", "filter"):
        exec(cell(_name), {"wb": wb})                     # noqa: S102 (our own source)
    raise SystemExit(0)
raise ImportError("widgets_ch21.py is read by build_ch21.py, not imported (see its docstring)")

# === cells ===\n", 1)[1], flags=re.M)
    found = dict(zip(blocks[1::2], blocks[2::2]))
    return found[name].strip("\n")


if __name__ == "__main__":
    import matplotlib

    matplotlib.use("Agg")
    import wb

    namespace = {"wb": wb}
    for name in ("sizes", "filter"):
        exec(cell(name), namespace)                        # noqa: S102 (our own source)
    raise SystemExit(0)

# === cells ===
# === cell: teaser ===
# Mise en bouche (provided, not graded): three hand-made 3 x 3 kernels on a CIFAR-10 photo, with F.conv2d
import matplotlib.pyplot as plt
import numpy as np

try:
    import torch
    import torch.nn.functional as F
except ImportError:
    torch = None
if torch is None:
    print("⏳ PyTorch absent sur cet ordinateur : ce chapitre se fait sur Colab (00_setup/INSTALL_LOCAL.md).")
else:
    photos_t, _ = wb.datasets.load_cifar10("test")
    photo_t = photos_t[13].astype(np.float32) / 255                 # a horse, 32 x 32 x 3
    gray_t = photo_t @ np.array([0.299, 0.587, 0.114], dtype=np.float32)   # its luminance, 32 x 32
    kernels_t = {"bords verticaux": [[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]],
                 "bords horizontaux": [[-1, -2, -1], [0, 0, 0], [1, 2, 1]],
                 "flou": [[1 / 9] * 3] * 3}
    weight_t = torch.tensor(list(kernels_t.values()), dtype=torch.float32)[:, None]   # (3 filters, 1 channel, 3, 3)
    maps_t = F.conv2d(torch.from_numpy(gray_t)[None, None], weight_t, padding=1)[0]  # (3, 32, 32): one map per filter
    fig_t, axes_t = plt.subplots(1, 4, figsize=(11, 3), layout="constrained")
    axes_t[0].imshow(photo_t)
    axes_t[0].set_title("la photo (32 × 32)")
    for ax, name, fmap in zip(axes_t[1:], kernels_t, maps_t):
        lim = float(fmap.abs().max())
        ax.imshow(fmap, cmap="gray" if name == "flou" else "RdBu_r", vmin=None if name == "flou" else -lim,
                  vmax=None if name == "flou" else lim)
        ax.set_title(name)
    for ax in axes_t:
        ax.axis("off")
    plt.show()
# === cell: sizes ===
# Manipulation (provided, not graded): kernel size k, stride s, padding p and dilation d on a 9 x 9 image
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Rectangle
from wb import widgets as wbw

SIDE_EX = 9                                                    # the image is 9 x 9 pixels


def draw_sizes(ax, k=3, stride=1, padding=0, dilation=1):
    """The padded image, the focal pixels (orange), the kernel at its first and last positions (blue), the pixels
    that no window reads (crossed out), and the formula of the output size with the numbers in place."""
    n = SIDE_EX + 2 * padding
    span = dilation * (k - 1) + 1                              # the window covers d(k - 1) + 1 cells
    free = n - span
    h_out = free // stride + 1 if free >= 0 else 0
    starts = [stride * i for i in range(h_out)]
    read = np.zeros((n, n), dtype=bool)
    taps = [dilation * u for u in range(k)]
    for a in starts:
        for b in starts:
            for u in taps:
                read[a + u, [b + v for v in taps]] = True
    for i in range(n):
        for j in range(n):
            inside = padding <= i < padding + SIDE_EX and padding <= j < padding + SIDE_EX
            face = "white" if inside else "#e8e7e3"
            ax.add_patch(Rectangle((j, -i - 1), 1, 1, fc=face, ec="#52514e" if inside else "#c4c3bf", lw=0.6))
            if not inside:
                ax.text(j + 0.5, -i - 0.5, "0", ha="center", va="center", fontsize=6.5, color="#9a9994")
            elif not read[i, j]:
                ax.plot([j + 0.15, j + 0.85], [-i - 0.85, -i - 0.15], color="#c62828", lw=1.4)
                ax.plot([j + 0.15, j + 0.85], [-i - 0.15, -i - 0.85], color="#c62828", lw=1.4)
    for a in starts:
        for b in starts:                                           # the focal pixel: under the centre of the window
            c_i, c_j = a + span // 2, b + span // 2
            ax.add_patch(Rectangle((c_j + 0.3, -c_i - 0.7), 0.4, 0.4, fc="#eb6834", ec="none"))
    for k_pos, style in ((0, "-"), (len(starts) - 1, "--")):
        if not starts:
            break
        a = b = starts[k_pos]
        ax.add_patch(Rectangle((b, -a - span), span, span, fill=False, ec="#2a78d6", lw=2.2, ls=style))
        for u in taps:
            for v in taps:
                ax.plot(b + v + 0.5, -a - u - 0.5, "o", color="#2a78d6", ms=3.5)
    lost = int((~read[padding:padding + SIDE_EX, padding:padding + SIDE_EX]).sum())
    formula = (f"⌊({SIDE_EX} + 2·{padding} − {dilation}·({k} − 1) − 1) / {stride}⌋ + 1 = {h_out}" if h_out else
               "la fenêtre ne tient pas : pas de sortie")
    ax.set_title(f"k = {k}, s = {stride}, p = {padding}, d = {dilation}\nH_out = {formula}"
                 + (f"\n{lost} pixel(s) jamais lu(s) (croix)" if lost and h_out else "\naucun pixel perdu"),
                 fontsize=9.5)
    ax.set_xlim(-0.3, SIDE_EX + 6.3)                           # fixed limits: up to p = 3 on each side
    ax.set_ylim(-SIDE_EX - 6.3, 0.3)
    ax.set_aspect("equal")
    ax.axis("off")


SCENARIOS_EX = [dict(k=3, stride=1, padding=0, dilation=1),   # the output shrinks by k - 1
                dict(k=3, stride=1, padding=1, dilation=1),   # p = (k - 1) / 2 keeps the size
                dict(k=5, stride=1, padding=2, dilation=1),   # the same rule with k = 5 (question 1 b)
                dict(k=5, stride=3, padding=0, dilation=1),   # the floor: the last row and column are never read
                dict(k=3, stride=1, padding=0, dilation=2)]   # a dilated kernel covers 5 cells with 9 weights
if wbw.is_interactive():
    wbw.explore(draw_sizes, k=[1, 3, 5, 7], stride=[1, 2, 3], padding=(0, 3), dilation=[1, 2, 3], size=(6.4, 6.4))
else:
    fig, axes = plt.subplots(1, 5, figsize=(18, 4.6), layout="constrained")
    for ax, setting in zip(axes, SCENARIOS_EX):
        draw_sizes(ax, **setting)
    plt.show()
# === cell: filter ===
# Manipulation (provided, not graded): draw your own 3 x 3 filter and watch what it does
import matplotlib.pyplot as plt
import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
from wb import widgets as wbw

photos_f, _ = wb.datasets.load_cifar10("test")
PHOTO_F = photos_f[11].astype(np.float64) @ np.array([0.299, 0.587, 0.114]) / 255   # a truck, in grey (32 x 32)
yy_f, xx_f = np.mgrid[0:32, 0:32]
SYNTH_F = np.zeros((32, 32))
SYNTH_F[5:15, 4:14] = 1.0                                       # a square
SYNTH_F[(yy_f - 22) ** 2 + (xx_f - 22) ** 2 <= 36] = 0.6        # a disk
SYNTH_F[np.abs(yy_f - xx_f - 12) <= 1] = 0.35                   # a diagonal bar


def correlate_same(image, kernel):
    """The cross-correlation of nn.Conv2d, the borders copied (replicate) so that the size is kept."""
    padded = np.pad(image, 1, mode="edge")
    return np.einsum("ijuv,uv->ij", sliding_window_view(padded, (3, 3)), kernel)


def draw_filter(ax, w00=0, w01=0, w02=0, w10=0, w11=1, w12=0, w20=0, w21=0, w22=0):
    """The kernel, its sum and what it means, then the kernel applied to the photo and to the synthetic image."""
    kernel = np.array([[w00, w01, w02], [w10, w11, w12], [w20, w21, w22]], dtype=float)
    total = kernel.sum()
    ax.axis("off")
    k_ax = ax.inset_axes([0.0, 0.08, 0.26, 0.8])
    k_ax.imshow(kernel, cmap="RdBu_r", vmin=-5, vmax=5)
    for i in range(3):
        for j in range(3):
            k_ax.text(j, i, f"{kernel[i, j]:+.0f}".replace("+0", "0").replace("-", "−"), ha="center", va="center",
                      fontsize=11)
    k_ax.set_xticks([])
    k_ax.set_yticks([])
    k_ax.set_title(f"noyau · somme {total:+.0f}".replace("+0", "0").replace("-", "−"), fontsize=9.5)
    for place, image, name in ((0.32, PHOTO_F, "photo"), (0.67, SYNTH_F, "formes")):
        sub = ax.inset_axes([place, 0.08, 0.32, 0.8])
        out = correlate_same(image, kernel)
        lim = max(float(np.abs(out).max()), 1e-9)
        if total != 0 and (kernel >= 0).all():
            sub.imshow(out, cmap="gray", vmin=0, vmax=lim)          # an average: the brightness, rescaled
        else:
            sub.imshow(out, cmap="RdBu_r", vmin=-lim, vmax=lim)     # signed: red positive, blue negative
        sub.set_xticks([])
        sub.set_yticks([])
        sub.set_title(name, fontsize=9.5)
    if total == 0:
        sentence = "somme 0 : une zone uniforme donne 0, seuls les bords et les motifs répondent"
    elif total == 1:
        sentence = "somme 1 : une zone uniforme passe telle quelle"
    else:
        sentence = f"somme {total:.0f} : une zone uniforme est multipliée par {total:.0f}".replace("-", "−")
    ax.set_title(sentence, fontsize=10)


KERNELS_F = [dict(w11=1),                                                    # identity: sum 1
             dict(w00=1, w01=2, w02=1, w20=-1, w21=-2, w22=-1),              # horizontal edges: sum 0
             dict(w00=1, w01=1, w02=1, w10=1, w11=1, w12=1, w20=1, w21=1, w22=1)]   # box blur: sum 9
if wbw.is_interactive():
    wbw.explore(draw_filter, size=(10, 3.6), **{f"w{i}{j}": (-5, 5) for i in range(3) for j in range(3)})
else:
    fig, axes = plt.subplots(3, 1, figsize=(10, 9.6), layout="constrained")
    for ax, setting in zip(axes, KERNELS_F):
        draw_filter(ax, **{"w11": 0, **setting})
    plt.show()
# === cell: learn ===
# Watch the filters learn (provided, optional, nothing to write): a fresh copy of YOUR convnet of 21.22, its 32
# first filters captured every few updates of a short training, and the activation map of filter 0 on one image
try:
    fresh_l = make_convnet_22()
    ready_l = isinstance(fresh_l, nn.Module)
except NotImplementedError:
    ready_l = False
if not ready_l:
    print("⏳ Voir les filtres apprendre : écris d'abord make_convnet_22 (21.22).")
else:
    state_l = torch.get_rng_state()                                        # restored at the end: no effect on what follows
    torch.manual_seed(2122)
    fresh_l = make_convnet_22().to(DEVICE)
    conv1_l = next(m for m in fresh_l.modules() if isinstance(m, nn.Conv2d))     # its first convolution
    optimizer_l = torch.optim.Adam(fresh_l.parameters(), lr=1e-3)
    n_l = len(X_TRAIN)                                                     # the training images of part C
    order_l = torch.randperm(n_l, generator=torch.Generator().manual_seed(0))
    steps_l = n_l // 128
    keep_l = sorted({round(steps_l * f) for f in (0, 0.04, 0.1, 0.2, 0.35, 0.55, 0.8)} | {steps_l - 1})
    shots_l, step_l = [], 0
    fresh_l.train()
    for start in range(0, n_l - 127, 128):                                 # one epoch, mini-batches of 128
        if step_l in keep_l:
            shots_l.append((step_l, conv1_l.weight.detach().cpu().clone()))   # a snapshot of conv1.weight
        idx = order_l[start:start + 128]
        loss_l = nn.functional.cross_entropy(fresh_l(X_TRAIN[idx].to(DEVICE)), Y_TRAIN[idx].to(DEVICE))
        optimizer_l.zero_grad()
        loss_l.backward()
        optimizer_l.step()
        step_l += 1
    image_l = X_VAL[:1]                                                    # one validation image
    fig_l, axes_l = plt.subplots(3, len(shots_l), figsize=(2 * len(shots_l), 6.4), layout="constrained")
    for col, (step, weight) in enumerate(shots_l):
        grid = weight[:8, 0]                                               # the first 8 filters, 3 x 3 each
        tiles = torch.cat([torch.cat([grid[r * 4 + c] / grid[r * 4 + c].abs().max() for c in range(4)], 1)
                           for r in range(2)], 0)
        axes_l[0, col].imshow(tiles, cmap="RdBu_r", vmin=-1, vmax=1)
        axes_l[0, col].set_title(f"mise à jour {step}", fontsize=9)
        with torch.no_grad():
            amap = nn.functional.conv2d(image_l, weight[:1])[0, 0]         # filter 0 of this moment, on the image
        axes_l[1, col].imshow(amap, cmap="RdBu_r")
        axes_l[2, col].imshow(image_l[0, 0], cmap="gray")
    axes_l[0, 0].set_ylabel("8 filtres 3 × 3")
    axes_l[1, 0].set_ylabel("carte du filtre 0")
    axes_l[2, 0].set_ylabel("l'image")
    for ax in axes_l.ravel():
        ax.set_xticks([])
        ax.set_yticks([])
    plt.show()
    torch.set_rng_state(state_l)
# === cell: mirror ===
# 🪞 The same computation, two writings (provided, nothing to write): your conv2d (NumPy) and F.conv2d (PyTorch)
from wb.errors import MylearnMissingError

rng_m = np.random.default_rng(2115)
x_m, w_m, b_m = rng_m.normal(size=(2, 3, 9, 9)), rng_m.normal(size=(4, 3, 3, 3)), rng_m.normal(size=4)
try:
    mine_m = mylearn.conv.conv2d(x_m, w_m, b_m, stride=2, padding=1)
except (NotImplementedError, MylearnMissingError):
    mine_m = None
    print("⏳ 🪞 : écris d'abord ta fonction conv2d (21.15).")
if mine_m is not None:
    torch_m = F.conv2d(torch.tensor(x_m), torch.tensor(w_m), torch.tensor(b_m), stride=2, padding=1).numpy()
    seconds_m = {}
    for name_m, run_m in [("ta conv2d (NumPy)", lambda: mylearn.conv.conv2d(x_m, w_m, b_m, stride=2, padding=1)),
                          ("F.conv2d (PyTorch)", lambda: F.conv2d(torch.tensor(x_m), torch.tensor(w_m),
                                                                  torch.tensor(b_m), stride=2, padding=1))]:
        start_m = time.perf_counter()
        for _ in range(20):
            run_m()
        seconds_m[name_m] = (time.perf_counter() - start_m) / 20
    print(f"{'':22}{'ta conv2d (NumPy)':>26}{'F.conv2d (PyTorch)':>26}")
    print(f"{'forme de la sortie':22}{str(np.shape(mine_m)):>26}{str(torch_m.shape):>26}")
    for row in range(2):
        mine_row = " ".join(f"{v:7.3f}" for v in np.asarray(mine_m)[0, 0, row, :3])
        torch_row = " ".join(f"{v:7.3f}" for v in torch_m[0, 0, row, :3])
        print(f"{'sortie[0, 0, ' + str(row) + ', :3]':22}{mine_row:>26}{torch_row:>26}")
    print(f"{'temps par appel':22}{seconds_m['ta conv2d (NumPy)'] * 1e3:>23.2f} ms"
          f"{seconds_m['F.conv2d (PyTorch)'] * 1e3:>23.2f} ms")
    print(f"plus grand écart : {np.abs(np.asarray(mine_m) - torch_m).max():.1e}")
