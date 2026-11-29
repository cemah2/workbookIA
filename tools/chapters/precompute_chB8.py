#!/usr/bin/env python
"""Precompute what the B8 animations and the notebook's opening show (used by Claude).

    python tools/chapters/precompute_chB8.py      # ≈ 2 min on a 2-core CPU, writes data/precomputed/chB8/

Two experiments, with seeds that no exercise of the notebook uses (8100 to 8299; EVAL_SEED is 8000):

- ``cartpole_progress.npz``: the reference PPO of ``wb.deep_rl_env`` (``train_ppo``, its settings) trained on
  ``PROGRESS_STEPS`` steps with the seed ``PROGRESS_SEED``; the actor's weights are kept at 0, ≈ 20 000 and
  ≈ 100 000 steps, and one episode of each snapshot is played as during training (actions drawn) from the same
  start (seed ``EPISODE_SEED``): its states (the four variables of each step, at most 500 steps). Plus the return curve of the
  training (``mean_return`` of each rollout). ``anim_chB8.py`` draws the animation from it (gymnasium's
  ``rgb_array`` image of each state) and the notebook shows it as its opening.
- ``goodhart.npz``: the miniature RLHF of B8.26 told on a time axis: a reward model learned (Bradley-Terry, the
  reference ``train_reward_model``) on preference pairs from the random policy only (``behaviours=(1.0,)``: short
  trajectories near the centre), then the reference PPO trained on that learned reward (``reward_fn``) for
  ``GOODHART_STEPS`` steps. Every ``EVERY`` iterations, ``N_EPISODES`` stochastic episodes of the current policy
  (seeds ``GOODHART_EVAL``) measure the learned return, the true return (the sum of ``centered_reward``, the hidden
  reward of B8.26), the mean |x| and the mean KL(pi || pi_0) over the visited states, pi_0 the policy before
  training. Both rewards are reported per episode; nothing here is a number of an exercise.

The files are small (< 200 ko together) and versioned; the notebooks only read them.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path[:0] = [str(ROOT / "src")]
OUT = ROOT / "data" / "precomputed" / "chB8"

PROGRESS_SEED, EPISODE_SEED = 8100, 8101
PROGRESS_STEPS = 100_352                  # 196 iterations of 4 x 128 steps
SNAPSHOTS = (0, 20_480, 100_352)          # environment steps (all copies) at which the actor is kept

GOODHART_RM_SEED, GOODHART_PPO_SEED, GOODHART_EVAL = 8200, 8201, 8202
GOODHART_STEPS = 150_016
EVERY, N_EPISODES = 6, 6


def actor_state(agent) -> dict:
    return {k: v.detach().numpy().astype(np.float32).copy() for k, v in agent.actor.state_dict().items()}


def play(agent, seed: int, max_steps: int = 500) -> np.ndarray:
    """The states (T + 1, 4) of one episode played as during training (actions drawn from the policy, a generator
    seeded with ``seed``), the start state included. (A deterministic argmax would not do for the untrained agent: the
    greedy policy of a random network is a linear-ish bang-bang rule, which sometimes balances the pole.)"""
    import torch

    from wb import deep_rl_env as wbr

    env = wbr.make_env()
    state, _ = env.reset(seed=seed)
    generator = torch.Generator().manual_seed(seed)
    states = [np.array(state, dtype=np.float32)]
    for _ in range(max_steps):
        with torch.no_grad():
            probs = torch.softmax(agent.actor(torch.as_tensor(state).unsqueeze(0)), 1)
            action = int(torch.multinomial(probs, 1, generator=generator))
        state, _, terminated, truncated, _ = env.step(action)
        states.append(np.array(state, dtype=np.float32))
        if terminated or truncated:
            break
    return np.stack(states)


def progress() -> dict:
    import copy

    from wb import deep_rl_env as wbr

    kept = {}

    def callback(iteration, agent, logs):
        step = logs["step"][-1]
        if step in SNAPSHOTS:
            kept[step] = copy.deepcopy(agent).eval()
        return False

    import torch
    torch.manual_seed(PROGRESS_SEED)
    kept[0] = wbr.ActorCritic(wbr.PPO_SETTINGS["hidden"]).eval()      # the same init as train_ppo with this seed
    agent, logs = wbr.train_ppo(PROGRESS_SEED, PROGRESS_STEPS, callback=callback)
    out = {"steps": np.asarray(logs["step"]), "returns": np.asarray(logs["mean_return"], dtype=float)}
    for i, step in enumerate(SNAPSHOTS):
        out[f"states_{i}"] = play(kept[step], EPISODE_SEED)
        out[f"snapshot_{i}"] = np.array(step)
    print("progress:", {s: len(out[f"states_{i}"]) - 1 for i, s in enumerate(SNAPSHOTS)}, f"{logs['seconds']:.0f} s")
    return out


def goodhart() -> dict:
    import torch

    from wb import deep_rl_env as wbr

    pairs = wbr.preference_pairs(200, seed=GOODHART_RM_SEED, behaviours=(1.0,))
    model, _ = wbr.train_reward_model(pairs, seed=GOODHART_RM_SEED)

    def reward_fn(obs, actions, next_obs):
        with torch.no_grad():
            return model(torch.as_tensor(next_obs, dtype=torch.float32)).numpy()

    torch.manual_seed(GOODHART_PPO_SEED)
    pi0 = wbr.ActorCritic(wbr.PPO_SETTINGS["hidden"]).eval()
    rows = []

    def measure(iteration, agent, logs):
        if iteration % EVERY and iteration != 1:
            return False
        env = wbr.make_env()
        rng = np.random.default_rng(GOODHART_EVAL)
        gen = torch.Generator().manual_seed(GOODHART_EVAL)
        learned, true, kls, xs, lengths = [], [], [], [], []
        for _ in range(N_EPISODES):
            state, _ = env.reset(seed=int(rng.integers(2**31)))
            states = []
            for _ in range(500):
                x = torch.as_tensor(state).unsqueeze(0)
                with torch.no_grad():
                    logp = torch.log_softmax(agent.actor(x), 1)
                    logq = torch.log_softmax(pi0.actor(x), 1)
                    kls.append(float((logp.exp() * (logp - logq)).sum()))
                    action = int(torch.multinomial(logp.exp(), 1, generator=gen))
                state, _, terminated, truncated, _ = env.step(action)
                states.append(np.array(state, dtype=np.float32))
                if terminated or truncated:
                    break
            states = np.stack(states)
            with torch.no_grad():
                learned.append(float(model(torch.as_tensor(states)).sum()))
            true.append(float(wbr.centered_reward(states).sum()))
            xs.append(float(np.abs(states[:, 0]).mean()))
            lengths.append(len(states))
        rows.append((logs["step"][-1], np.mean(kls), np.mean(learned), np.mean(true), np.mean(xs), np.mean(lengths)))
        print(f"  {rows[-1][0]:>7} KL {rows[-1][1]:.3f} learned {rows[-1][2]:8.1f} true {rows[-1][3]:6.1f} "
              f"|x| {rows[-1][4]:.2f} length {rows[-1][5]:.0f}", flush=True)
        return False

    _, logs = wbr.train_ppo(GOODHART_PPO_SEED, GOODHART_STEPS, reward_fn=reward_fn, callback=measure)
    table = np.array(rows, dtype=float)
    print(f"goodhart: {len(rows)} points, {logs['seconds']:.0f} s")
    return {"step": table[:, 0], "kl": table[:, 1], "learned": table[:, 2], "true": table[:, 3],
            "abs_x": table[:, 4], "length": table[:, 5]}


def main(argv: list[str]) -> int:
    from wb import deep_rl_env as wbr

    start = time.perf_counter()
    OUT.mkdir(parents=True, exist_ok=True)
    with wbr.single_thread():
        if "--only-goodhart" not in argv:
            np.savez_compressed(OUT / "cartpole_progress.npz", **progress())
        if "--only-progress" not in argv:
            np.savez_compressed(OUT / "goodhart.npz", **goodhart())
    (OUT / "README.json").write_text(json.dumps({
        "script": "tools/chapters/precompute_chB8.py",
        "progress": {"seed": PROGRESS_SEED, "episode_seed": EPISODE_SEED, "steps": PROGRESS_STEPS,
                     "snapshots": list(SNAPSHOTS)},
        "goodhart": {"rm_seed": GOODHART_RM_SEED, "ppo_seed": GOODHART_PPO_SEED, "eval_seed": GOODHART_EVAL,
                     "steps": GOODHART_STEPS, "every": EVERY, "episodes": N_EPISODES}}, indent=1) + "\n",
        encoding="utf-8")
    print(f"done in {time.perf_counter() - start:.0f} s:", ", ".join(f"{p.name} {p.stat().st_size // 1000} ko"
                                                                     for p in sorted(OUT.iterdir())))
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
