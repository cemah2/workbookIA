"""The animations and the new figures of chapter 26 (V7, session 80), called by figures_ch26.py (used by Claude).

- ``anim_remontee_q.gif`` (A6-04): a corridor of 8 cells and a goal (+1) on the right; an agent that walks
  straight to the goal at each episode, Q-learning with alpha = 1. One image per episode: the value of each cell
  (max over its actions) as a colour and a number; at episode k, the k cells nearest to the goal hold
  gamma**0 … gamma**(k-1). Two rows: gamma = 0.8 (the gradient reaches the start) and gamma = 0.5 (the start
  barely gets anything: the effective horizon);
- ``anim_falaise.gif`` (A6-05): CliffWalking 4 x 12 as gymnasium draws it (``rgb_array``, through
  ``wb.plot.show_env``); SARSA and Q-learning learn side by side (alpha = 0.3, gamma = 1, epsilon = 0.1); every
  50 episodes, the greedy path of each one and the number of falls so far. Q-learning's path runs along the cliff
  from episode 100 on; SARSA's climbs to the top row; Q-learning falls about four times as often;
- ``cliff_ch26.json``: the greedy paths of SARSA on CliffWalking for seven constant values of epsilon (alpha = 0.2,
  3 000 episodes, seed 1), read by build_ch26.py for the manipulation that follows 🔮 26.28 (the path comes down
  towards the cliff when epsilon goes to 0);
- ``mise_a_jour_q.png`` (A6-33): one Q-learning update with the numbers of the sheet (Q = 0.4, r = 0.1, gamma = 0.8,
  max = 0.5, alpha = 0.5 -> 0.45); the action played (a1) and the best action of s' (a2) are different columns;
- ``anki_falaise.png``, ``anki_politiques.png``: the images of the « image » flashcards, without the answer;
- ``anim_cartpole.gif``: the mise en bouche of the notebook (not of the sheet): CartPole played at random (it falls
  within a few dozen steps), then by a greedy table of 12 cells (the angle and its speed), which holds the 500 steps.
  The design of that table is not shown (it is a way to win 🏆 26.38): only the episode.

None of them uses the numbers of an exercise of the chapter: ✏️ 26.3 (Q = 0.5, r = 0.2, gamma = 0.9), ✏️ 26.5
(Q = (1, 2, 4, 0), epsilon = 0.2), ✏️ 26.6 (a chain of 3 states, gamma = 0.9), 🔮 26.28 (alpha = 0.5, seed 2628).
The two CliffWalking figures show the outcome of 🔮 26.28: the sheet folds them under « after 🔮 26.28 ».
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib
import matplotlib.ticker

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.patches import FancyArrowPatch, Rectangle  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from wb import anim  # noqa: E402
from wb import plot as wbplot  # noqa: E402

OUT = ROOT / "chapitres" / "ch26_rl" / "figures"
CLIFF_JSON = Path(__file__).resolve().parent / "cliff_ch26.json"
C = wbplot.CATEGORICAL
INK, MUTED = wbplot.TEXT, wbplot.TEXT_MUTED
DPI = 110


def fr(x: float, digits: int = 2) -> str:
    return f"{x:.{digits}f}".replace(".", ",").replace("-", "−")


# --- anim_remontee_q.gif -------------------------------------------------------------------------------------------
N_CELLS = 8
GAMMAS = (0.8, 0.5)


def corridor_values(gamma: float, episode: int) -> np.ndarray:
    """max_a Q of the 8 cells after `episode` episodes (alpha = 1, straight walk, reward 1 on reaching the goal)."""
    values = np.zeros(N_CELLS)
    for i in range(N_CELLS):
        distance = N_CELLS - 1 - i                    # steps between cell i and the cell next to the goal
        if distance < episode:
            values[i] = gamma ** distance
    return values


def anim_remontee() -> None:
    cmap = wbplot.sequential_cmap()

    def setup(fig):
        return fig.subplots(2, 1)

    def draw(axes, t):
        axes[0].figure.suptitle(
            "La table part de zéros : épisode 0" if t == 0 else
            f"Fin de l'épisode {t} : une case de plus a reçu sa valeur", fontsize=11, fontweight="bold")
        for ax, gamma in zip(axes, GAMMAS):
            ax.set_xlim(-1.7, N_CELLS + 3.3)
            ax.set_ylim(-0.75, 1.25)
            ax.axis("off")
            values = corridor_values(gamma, t)
            for i, v in enumerate(values):
                new = t > 0 and i == N_CELLS - t
                ax.add_patch(Rectangle((i, 0), 1, 1, fc=cmap(0.08 + 0.92 * v) if v > 0 else "#f4f4f2",
                                       ec=C[1] if new else wbplot.GRID, lw=3 if new else 1, zorder=3 if new else 2))
                ax.text(i + 0.5, 0.5, fr(v) if v > 0 else "0", ha="center", va="center", fontsize=9.5,
                        family="monospace", color="white" if v > 0.55 else INK, zorder=4)
            ax.add_patch(Rectangle((N_CELLS, 0), 1, 1, fc="#d7f0e5", ec=wbplot.GRID, lw=1))
            ax.text(N_CELLS + 0.5, 0.5, "but\n+1", ha="center", va="center", fontsize=9, color=INK)
            ax.text(0.5, -0.35, "départ", ha="center", va="center", fontsize=8.5, color=MUTED)
            ax.text(-0.25, 0.5, f"γ = {fr(gamma, 1)}", ha="right", va="center", fontsize=10.5, fontweight="bold")
            ax.text(N_CELLS + 1.25, 0.5, f"Q(départ)\n{fr(values[0], 3)}", ha="left", va="center", fontsize=9,
                    family="monospace", color=INK)
            ax.annotate("", xy=(N_CELLS - 0.05, 1.12), xytext=(0.05, 1.12),
                        arrowprops=dict(arrowstyle="-|>", color=MUTED, lw=1))
            ax.text(N_CELLS / 2, 1.2, "l'agent va droit au but à chaque épisode", ha="center", va="bottom",
                    fontsize=8, color=MUTED)

    anim.gif(OUT / "anim_remontee_q.gif", draw, frames=N_CELLS + 1, fps=1.5, hold_last=1.9, size=(720, 330),
             setup=setup, colors=96)


# --- CliffWalking: SARSA and Q-learning (anim_falaise.gif, cliff_ch26.json, anki_falaise.png) ------------------------
START, GOAL = 36, 47


def cliff_run(algorithm: str, episodes: int, epsilon: float, seed: int, alpha: float, every: int = 50,
              gamma: float = 1.0, max_steps: int = 200):
    """Tabular SARSA (``"sarsa"``) or Q-learning (``"q_learning"``) on CliffWalking, epsilon-greedy with random
    ties. Returns {episode: (greedy path, falls so far)} every `every` episodes."""
    import gymnasium as gym

    env = gym.make("CliffWalking-v1")
    rng = np.random.default_rng(seed)
    Q = np.zeros((48, 4))

    def act(s):
        if rng.random() < epsilon:
            return int(rng.integers(4))
        row = Q[s]
        return int(rng.choice(np.flatnonzero(row == row.max())))

    falls, snaps = 0, {}
    for episode in range(1, episodes + 1):
        s, _ = env.reset(seed=int(rng.integers(2**31)))
        a = act(s)
        for _ in range(max_steps):
            s2, r, terminated, truncated, _ = env.step(a)
            falls += r == -100
            a2 = act(s2)
            nxt = 0.0 if terminated else (Q[s2].max() if algorithm == "q_learning" else Q[s2, a2])
            Q[s, a] += alpha * (r + gamma * nxt - Q[s, a])
            s, a = s2, a2
            if terminated or truncated:
                break
        if episode % every == 0:
            snaps[episode] = (greedy_path(Q), int(falls))
    return snaps


def greedy_path(Q, max_len: int = 40) -> list[int]:
    """The greedy path from the start; it ends at the goal, or after max_len steps when it loops."""
    import gymnasium as gym

    env = gym.make("CliffWalking-v1")
    s, _ = env.reset(seed=0)
    path = [int(s)]
    for _ in range(max_len):
        s, _, terminated, _, _ = env.step(int(np.argmax(Q[s])))
        path.append(int(s))
        if terminated:
            break
    return path


def reaches(path) -> bool:
    return path[-1] == GOAL


def cliff_env():
    import gymnasium as gym

    env = gym.make("CliffWalking-v1", render_mode="rgb_array")
    env.reset(seed=0)
    return env


def anim_falaise() -> None:
    runs = {name: cliff_run(algorithm, 500, 0.1, 3, alpha=0.3)
            for name, algorithm in (("SARSA", "sarsa"), ("Q-learning", "q_learning"))}
    episodes = sorted(runs["SARSA"])
    env = cliff_env()
    colours = {"SARSA": C[0], "Q-learning": C[1]}

    def draw(ax, t):
        episode = episodes[t]
        paths = {}
        notes = []
        for name in ("SARSA", "Q-learning"):
            path, falls = runs[name][episode]
            if reaches(path):
                paths[f"{name} ({len(path) - 1} pas)"] = path
            else:
                paths[f"{name} (pas encore d'arrivée)"] = []
            notes.append(f"{name} {falls:3d}")
        wbplot.show_env(env, paths, ax=ax, colors=[colours["SARSA"], colours["Q-learning"]])
        ax.set_title(f"Épisode {episode} : le chemin glouton de chaque table\n"
                     f"chutes depuis le début : {' · '.join(notes)}", fontsize=10.5, family="monospace")

    anim.gif(OUT / "anim_falaise.gif", draw, frames=len(episodes), fps=2, hold_last=2.5, size=(720, 330),
             colors=96)

    # the image card: the last two paths, without their names
    fig, ax = plt.subplots(figsize=(7.2, 2.8))
    last = {"chemin A": runs["SARSA"][episodes[-1]][0], "chemin B": runs["Q-learning"][episodes[-1]][0]}
    wbplot.show_env(env, last, ax=ax, colors=[C[0], C[1]])
    fig.savefig(OUT / "anki_falaise.png", dpi=DPI, bbox_inches="tight")
    plt.close(fig)


def cliff_epsilon_paths() -> dict:
    """SARSA's greedy path on CliffWalking for seven constant epsilons (written to cliff_ch26.json)."""
    out = {}
    for epsilon in (0.3, 0.2, 0.1, 0.05, 0.02, 0.01, 0.0):
        path, falls = cliff_run("sarsa", 3000, epsilon, 1, alpha=0.2, every=3000)[3000]
        out[f"{epsilon:g}"] = {"path": path, "falls": falls}
    data = {"about": "SARSA on CliffWalking-v1, alpha 0.2, gamma 1, 3000 episodes, seed 1, constant epsilon "
                     "(tools/chapters/anim_ch26.py)", "paths": out}
    CLIFF_JSON.write_text(json.dumps(data, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    return data


# --- mise_a_jour_q.png ---------------------------------------------------------------------------------------------
def figure_q_update() -> None:
    q_s = [0.2, 0.4, 0.1, 0.3]                       # the row of s: a1 is the action played
    q_next = [0.3, 0.1, 0.5, 0.2]                    # the row of s': its best action is a2, another column
    a, alpha, gamma, r = 1, 0.5, 0.8, 0.1
    best = int(np.argmax(q_next))
    target = r + gamma * max(q_next)
    new = q_s[a] + alpha * (target - q_s[a])
    fig, ax = plt.subplots(figsize=(9.6, 3.7))
    ax.set_xlim(0, 10.6)
    ax.set_ylim(0.2, 4.6)
    ax.axis("off")

    def row(y, values, label, mark, colour, note):
        ax.text(0.2, y + 0.3, label, ha="left", va="center", fontsize=10.5, color=INK)
        for j, v in enumerate(values):
            on = j == mark
            ax.add_patch(Rectangle((1.6 + j, y), 1.0, 0.6, fc=colour if on else "#f4f4f2", ec=INK, lw=0.8))
            ax.text(2.1 + j, y + 0.3, fr(v, 1), ha="center", va="center", fontsize=10.5,
                    color="white" if on else INK)
        ax.text(5.75, y + 0.3, note, ha="left", va="center", fontsize=9.5, color=colour)

    for j in range(4):
        ax.text(2.1 + j, 4.35, f"$a_{j}$", ha="center", fontsize=10, color=MUTED)
    row(3.4, q_s, "ligne de $s$", a, C[1], "l'action jouée : $a_1$, la case qu'on corrige")
    row(1.9, q_next, "ligne de $s'$", best, C[0], "la meilleure action de $s'$ : $a_2$, une autre colonne")
    ax.add_patch(FancyArrowPatch((4.1, 2.55), (2.6, 3.35), arrowstyle="-|>", mutation_scale=14, color=C[0], lw=1.4,
                                 connectionstyle="arc3,rad=0.25"))
    ax.text(0.2, 1.05, f"cible  $y = r + \\gamma \\cdot \\max_{{a'}} Q(s', a')$ = {fr(r, 1)} + {fr(gamma, 1)} × "
            f"{fr(max(q_next), 1)} = {fr(target, 1)}", ha="left", va="center", fontsize=10.5, color=INK)
    ax.text(0.2, 0.45, f"$Q(s, a_1) \\leftarrow$ {fr(q_s[a], 1)} + {fr(alpha, 1)} × ({fr(target, 1)} − "
            f"{fr(q_s[a], 1)}) = {fr(new, 2)}        ($r$ = {fr(r, 1)}, $\\gamma$ = {fr(gamma, 1)}, "
            f"$\\alpha$ = {fr(alpha, 1)})", ha="left", va="center", fontsize=10.5, color=INK)
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / "mise_a_jour_q.png", dpi=DPI, bbox_inches="tight")
    plt.close(fig)


# --- anki_politiques.png -------------------------------------------------------------------------------------------
def figure_anki_policies() -> None:
    q = np.array([0.5, 1.5, 0.0, 1.0])
    eps = 0.3
    p_eps = np.full(4, eps / 4)
    p_eps[int(np.argmax(q))] += 1 - eps
    z = q / 0.5
    p_soft = np.exp(z - z.max())
    p_soft /= p_soft.sum()
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.8), sharey=True)
    for ax, p, name in zip(axes, (p_soft, p_eps), ("politique 1", "politique 2")):
        ax.bar(range(4), p, color=C[0])
        ax.set_xticks(range(4), [f"$a_{j}$\nQ = {fr(v, 1)}" for j, v in enumerate(q)], fontsize=8.5)
        ax.set_ylim(0, 1)
        ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: fr(v, 1)))
        ax.set_title(name, fontsize=10)
    axes[0].set_ylabel("probabilité")
    fig.tight_layout()
    fig.savefig(OUT / "anki_politiques.png", dpi=DPI, bbox_inches="tight")
    plt.close(fig)


# --- anim_cartpole.gif: the mise en bouche of the notebook (a random policy, then a table of 12 cells) ------------
ANGLE_EDGES, SPIN_EDGES = (-0.05, 0.0, 0.05), (-0.5, 0.5)


def cartpole_cell(obs) -> int:
    """The cell of a CartPole observation: the angle (4 intervals) and its speed (3): 12 cells."""
    return int(np.digitize(obs[2], ANGLE_EDGES)) * 3 + int(np.digitize(obs[3], SPIN_EDGES))


def cartpole_table(episodes: int = 800, seed: int = 2600) -> np.ndarray:
    """A tabular Q-learning on the 12 cells (alpha 0.2, gamma 0.99, epsilon from 1 to 0.01 over half of training,
    200 steps per episode at most)."""
    import gymnasium as gym

    env = gym.make("CartPole-v1")
    rng = np.random.default_rng(seed)
    Q = np.zeros((12, 2))
    for episode in range(episodes):
        epsilon = max(0.01, 1.0 - 0.99 * episode / (episodes / 2))
        obs, _ = env.reset(seed=int(rng.integers(2**31)))
        s = cartpole_cell(obs)
        for _ in range(200):
            a = int(rng.integers(2)) if rng.random() < epsilon else int(rng.choice(np.flatnonzero(Q[s] == Q[s].max())))
            obs, r, terminated, truncated, _ = env.step(a)
            s2 = cartpole_cell(obs)
            target = r if terminated else r + 0.99 * Q[s2].max()
            Q[s, a] += 0.2 * (target - Q[s, a])
            s = s2
            if terminated or truncated:
                break
    return Q


def anim_cartpole() -> None:
    import gymnasium as gym

    Q = cartpole_table()
    seed = 7
    runs = {}
    for name in ("au hasard", "une table Q entraînée"):
        env = gym.make("CartPole-v1", render_mode="rgb_array")
        rng = np.random.default_rng(seed)
        obs, _ = env.reset(seed=seed)
        frames, steps, done = [env.render()], 0, False
        while not done:
            action = int(rng.integers(2)) if name == "au hasard" else int(np.argmax(Q[cartpole_cell(obs)]))
            obs, _, terminated, truncated, _ = env.step(action)
            steps += 1
            frames.append(env.render())
            done = terminated or truncated
        runs[name] = (frames, steps, truncated)
    longest = max(len(frames) for frames, _, _ in runs.values())
    shown = list(range(0, longest, 20)) + [longest - 1]

    def setup(fig):
        return fig.subplots(1, 2)

    def draw(axes, t):
        k = shown[t]
        for ax, (name, (frames, steps, truncated)) in zip(axes, runs.items()):
            j = min(k, len(frames) - 1)
            ax.imshow(frames[j][90:330], interpolation="nearest")
            ax.set_xticks([])
            ax.set_yticks([])
            for spine in ax.spines.values():
                spine.set_visible(False)
            if j < len(frames) - 1:
                status = f"pas {j}"
            else:
                status = f"tenu {steps} pas (fin du temps)" if truncated else f"tombé au pas {steps}"
            ax.set_title(f"{name}\n{status}", fontsize=10, family="monospace")

    anim.gif(OUT / "anim_cartpole.gif", draw, frames=len(shown), fps=5, hold_last=2.0, size=(720, 260),
             setup=setup, colors=48)


def main() -> None:
    wbplot.set_style()
    figure_q_update()
    figure_anki_policies()
    anim_remontee()
    anim_falaise()
    cliff_epsilon_paths()
    anim_cartpole()


if __name__ == "__main__":
    main()
