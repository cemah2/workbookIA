"""The provided cells of chapter 22 written in V6 (session 80), read by build_ch22.py (used by Claude).

Each block between two markers ``# === cell: <name> ===`` is the source of one provided (never TODO, never
checked) cell of both notebooks:

- ``teaser`` (A5-41, mise en bouche): a small GRU learns a wave in a few seconds, then continues it alone by reading
  its own predictions; then 200 characters written by the Holmes generator of 22.25 after 20 epochs (precomputed,
  the string ``"__HOLMES_SAMPLE__"`` is replaced by the builder with a sample of history_ch22.json);
- ``mirror`` (A5-11): « 🪞 le même calcul, deux écritures » at the end of 22.16, the learner's ``lstm_forward`` and
  ``nn.LSTM`` side by side, the weights copied with ``.T`` (no timing: 22.18 measures it);
- ``decoding`` (A5-07): the manipulation before 22.20, ``wbw.decoding_explorer`` on six logits (temperature and
  top-k; the static grid shows four temperatures); no continuation of the bigram model of 22.24 (it would give away
  its 🔮);
- ``gradient`` (A5-30): after the experiment of 22.19, the gain of an orthogonal W_hh (RNN) and the forget bias
  (LSTM) on the decay of the gradient over 100 steps, two sliders (the storyboard asked for T too: it is fixed at
  100, the rule of two sliders; the static grid shows four settings).

Every cell that creates torch modules or draws random numbers does it inside ``torch.random.fork_rng``: the global
generator is left as it was, so that the numbers of the exercises do not depend on these cells.
Run as a script, it executes ``decoding`` and ``gradient`` in static mode (a quick look at the grids).
"""

# This file is READ by build_ch22.py (split at the markers), never imported: the cells below run in a notebook,
# where ``wb``, ``torch``, ``nn``, ``F``, ``mylearn``, the data of the notebook and the learner's functions exist.
# A quick look at the static grids, from the repository: python tools/chapters/widgets_ch22.py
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
    import torch
    import torch.nn as nn

    import wb

    for _name in ("decoding", "gradient"):
        exec(cell(_name), {"wb": wb, "torch": torch, "nn": nn})      # noqa: S102 (our own source)
    raise SystemExit(0)
raise ImportError("widgets_ch22.py is read by build_ch22.py, not imported (see its docstring)")

# === cells ===
# === cell: teaser ===
# Mise en bouche (provided, not graded): a small GRU learns a wave, then continues it alone
import matplotlib.pyplot as plt
import numpy as np

try:
    import torch
    import torch.nn as nn
except ImportError:
    torch = None
if torch is None:
    print("⏳ PyTorch absent sur cet ordinateur : ce chapitre se fait sur Colab (00_setup/INSTALL_LOCAL.md).")
else:
    t_t = np.arange(520)
    wave_t = np.sin(2 * np.pi * t_t / 40) * (1 + 0.4 * np.sin(2 * np.pi * t_t / 230))   # its amplitude breathes
    series_t = torch.tensor(wave_t[:400], dtype=torch.float32)       # the GRU sees the first 400 steps only
    blocks_t = series_t.unfold(0, 31, 3)                              # windows of 30 values and the next one
    X_t, y_t = blocks_t[:, :30, None], blocks_t[:, 30]
    with torch.random.fork_rng(devices=[]):                           # the global generator is left untouched
        torch.manual_seed(22)
        gru_t, head_t = nn.GRU(1, 16, batch_first=True), nn.Linear(16, 1)
        optimizer_t = torch.optim.Adam([*gru_t.parameters(), *head_t.parameters()], lr=0.01)
        for _ in range(150):                                          # a few seconds on a CPU
            out_t, _ = gru_t(X_t)
            loss_t = ((head_t(out_t[:, -1]).squeeze(-1) - y_t) ** 2).mean()
            optimizer_t.zero_grad()
            loss_t.backward()
            optimizer_t.step()
    window_t = list(wave_t[370:400])                                   # then it writes the next 120 steps alone
    with torch.no_grad():
        for _ in range(120):
            out_t, _ = gru_t(torch.tensor(window_t[-30:], dtype=torch.float32)[None, :, None])
            window_t.append(float(head_t(out_t[:, -1])))
    fig, ax = plt.subplots(figsize=(10, 3))
    ax.plot(t_t[:400], wave_t[:400], color="#2a78d6", lw=1.2, label="ce que le GRU a vu (400 pas)")
    ax.plot(t_t[400:], wave_t[400:], color="#52514e", lw=1.0, ls="--", label="la suite réelle")
    ax.plot(t_t[400:], window_t[30:], color="#eb6834", lw=2.0, label="ce que le GRU écrit seul, pas après pas")
    ax.axvline(400, color="#52514e", lw=0.8)
    ax.set_ylim(-1.7, 2.4)
    ax.set_xlabel("pas de temps")
    ax.set_title(f"Un GRU de 16 valeurs d'état, entraîné quelques secondes (loss finale {loss_t.item():.4f})".replace(".", ","))
    ax.legend(loc="upper left", fontsize=8.5, ncol=3)
    plt.show()
    print("Et le générateur de Holmes de 22.25, après 20 epochs (calculé à l'avance), à la température 0,5 :")
    print("   " + "__HOLMES_SAMPLE__"[:200].replace("\n", " "))
# === cell: mirror ===
# 🪞 The same computation, two writings (provided, nothing to write): your lstm_forward (NumPy) and nn.LSTM (PyTorch)
from wb.errors import MylearnMissingError

with torch.random.fork_rng(devices=[]):                                # the global generator is left untouched
    torch.manual_seed(22016)
    lstm_m = nn.LSTM(3, 4, batch_first=True).double()                  # PyTorch: weight_ih_l0 has the shape (4H, D)
    x_m = torch.randn(2, 5, 3, dtype=torch.float64)
w_m = {name: p.detach().numpy() for name, p in lstm_m.named_parameters()}
try:
    mine_m, (h_mine_m, c_mine_m) = mylearn.rnn.lstm_forward(
        x_m.numpy(), w_m["weight_ih_l0"].T, w_m["weight_hh_l0"].T, w_m["bias_ih_l0"], w_m["bias_hh_l0"])
except (NotImplementedError, MylearnMissingError):
    mine_m = None
    print("⏳ 🪞 : écris d'abord ta fonction lstm_forward (22.16).")
except Exception as error_m:                                           # a bug of the learner's function: say it
    mine_m = None
    print(f"⏳ 🪞 : ta lstm_forward lève {type(error_m).__name__} ({error_m}) : fais d'abord passer le cœur de 22.16.")
if mine_m is not None:
    with torch.no_grad():
        theirs_m, (h_n_m, c_n_m) = lstm_m(x_m)
    rows_m = [("poids d'entrée", f"W_ih {w_m['weight_ih_l0'].T.shape}", f"weight_ih_l0 {w_m['weight_ih_l0'].shape}"),
              ("forme de outputs", str(np.shape(mine_m)), str(tuple(theirs_m.shape))),
              ("état final : h_T / h_n", str(np.shape(h_mine_m)), str(tuple(h_n_m.shape))),
              ("outputs[0, -1, :3]", " ".join(f"{v:6.3f}" for v in np.asarray(mine_m)[0, -1, :3]),
               " ".join(f"{v:6.3f}" for v in theirs_m[0, -1, :3].numpy()))]
    print(f"{'':24}{'ta lstm_forward (NumPy)':>27}{'nn.LSTM (PyTorch)':>27}")
    for label_m, left_m, right_m in rows_m:
        print(f"{label_m:24}{left_m:>27}{right_m:>27}")
    gap_m = max(np.abs(np.asarray(mine_m) - theirs_m.numpy()).max(), np.abs(np.asarray(c_mine_m) - c_n_m[0].numpy()).max())
    print(f"plus grand écart (outputs et c_T) : {gap_m:.1e}")
    print("Les mêmes poids, rangés dans l'autre sens (W_ih = weight_ih_l0.T), les mêmes quatre blocs i, f, g, o.")
# === cell: decoding ===
# Manipulation (provided, not graded): temperature and top-k on the next character
import matplotlib.pyplot as plt
from wb import widgets as wbw

LETTERS_D = ["e", "a", "i", "o", "u", "y"]
LOGITS_D = [2.0, 1.2, 0.5, 0.0, -0.5, -1.0]           # the logits of the figure of the sheet (§22.9)
wbw.decoding_explorer(LOGITS_D, LETTERS_D, T=1.0, vary="T", grid={"T": [0.25, 0.5, 1.0, 2.0]}, n_samples=8, unit="caractère",
                      title="La voyelle suivante : la température aplatit ou creuse, top-k coupe la queue")
plt.show()
# === cell: gradient ===
# Manipulation (provided, not graded): the gain of W_hh (RNN) and the forget bias (LSTM) against the decay of the gradient
import matplotlib.pyplot as plt
import numpy as np
from wb import widgets as wbw

T_G, H_G = 100, 32
with torch.random.fork_rng(devices=[]):                                # the global generator is left untouched
    torch.manual_seed(2230)
    X_G = torch.randn(16, T_G, 1, dtype=torch.float64)
    RNN_G = nn.RNN(1, H_G, batch_first=True).double()
    LSTM_G = nn.LSTM(1, H_G, batch_first=True).double()
    ORTHO_G = torch.empty(H_G, H_G, dtype=torch.float64)
    nn.init.orthogonal_(ORTHO_G)                                       # every singular value equals 1


def decay_g(model):
    """log10 of ||dL/dx_t|| / ||dL/dx_T|| against the distance T - t, L = the sum of the outputs of the last step."""
    inputs = X_G.clone().requires_grad_(True)
    output, _ = model(inputs)
    output[:, -1].sum().backward()
    norms = inputs.grad.norm(dim=(0, 2)).numpy()[::-1]
    return np.log10(np.maximum(norms / norms[0], 1e-30))


def draw_gradient(ax, gain=1.0, forget_bias=0.0):
    with torch.no_grad():
        RNN_G.weight_hh_l0.copy_(gain * ORTHO_G)                       # every singular value of W_hh equals the gain
        LSTM_G.bias_ih_l0[H_G:2 * H_G] = forget_bias                   # the forget gate sees b_ih + b_hh
        LSTM_G.bias_hh_l0[H_G:2 * H_G] = 0.0
    ax.plot(decay_g(RNN_G), color="#2a78d6", lw=2, label=f"RNN tanh, W_hh = {gain:.2f} × orthogonale".replace(".", ","))
    ax.plot(decay_g(LSTM_G), color="#1baf7a", lw=2, ls="--",
            label=f"LSTM, biais d'oubli {forget_bias:.1f}".replace(".", ","))
    ax.axhline(0, color="#52514e", lw=0.8)
    ax.axhline(-6, color="#52514e", lw=0.8, ls=":")
    ax.text(T_G - 1, -5.6, "un millionième", ha="right", fontsize=8, color="#52514e")
    ax.set_ylim(-25, 10)
    ax.set_xlim(0, T_G - 1)
    ax.set_xlabel("distance au dernier pas")
    ax.set_ylabel("log10 du rapport des normes")
    ax.legend(loc="lower left", fontsize=8)


SETTINGS_G = [dict(gain=0.6, forget_bias=0.0), dict(gain=1.0, forget_bias=1.0), dict(gain=1.3, forget_bias=2.0),
              dict(gain=2.0, forget_bias=3.0)]
if wbw.is_interactive():
    wbw.explore(draw_gradient, gain=(0.5, 2.0), forget_bias=(-2.0, 3.0), size=(7.5, 4.2))
else:
    fig, axes = plt.subplots(1, 4, figsize=(15, 4.0), layout="constrained", sharey=True)
    for ax, setting in zip(axes, SETTINGS_G):
        draw_gradient(ax, **setting)
        ax.set_title(f"gain {setting['gain']:.1f}, biais d'oubli {setting['forget_bias']:.0f}".replace(".", ","),
                     fontsize=10)
    plt.show()
