"""wb.plot.show_env and wb.plot.episode_gif: the image of an RL environment and the GIF of an episode (V7, ch. 26).

Rendering with the Agg backend. gymnasium's ``rgb_array`` images need pygame (``gymnasium[classic-control]``,
``pygame`` 2.6.1 in requirements.txt, as on Colab): the tests that need it skip without it, and the drawings that replace those
images are tested on their own (``render_mode`` left to None).
"""

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pytest  # noqa: E402

gym = pytest.importorskip("gymnasium")

from wb import anim, plot  # noqa: E402
from wb.envs import TicTacToe, minimax_policy  # noqa: E402

SARSA_PATH = [36, 24, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 35, 47]
Q_PATH = [36, 24, 25, 26, 27, 28, 29, 30, 31, 32, 33, 34, 35, 47]


@pytest.fixture(autouse=True)
def _close():
    plot.set_style()
    yield
    plt.close("all")


def _has_pygame() -> bool:
    try:
        import pygame  # noqa: F401
    except ImportError:
        return False
    return True


needs_pygame = pytest.mark.skipif(not _has_pygame(), reason="pygame absent: gymnasium[classic-control] not installed")


def _lines(ax):
    return [line for line in ax.get_lines() if len(line.get_xdata()) > 1]


def test_show_env_draws_a_grid_without_rgb_array_and_puts_the_path_through_the_cell_centres():
    env = gym.make("FrozenLake-v1")                  # no render mode: the drawing
    env.reset(seed=0)
    ax = plot.show_env(env, [0, 4, 8, 9], title="lac")
    assert ax.get_title() == "lac"
    assert not ax.get_images(), "expected a drawing (no rgb_array image without render_mode)"
    assert ax.get_xlim() == (0, 4) and ax.get_ylim() == (4, 0)
    (line,) = _lines(ax)
    np.testing.assert_allclose(line.get_xdata(), [0.5, 0.5, 0.5, 1.5])
    np.testing.assert_allclose(line.get_ydata(), [0.5, 1.5, 2.5, 2.5])
    holes = [p for p in ax.patches if getattr(p, "get_facecolor", None) and p.get_width() == 1
             and np.allclose(p.get_facecolor()[:3], matplotlib.colors.to_rgb("#3b3a37"))]
    assert len(holes) == 4, f"expected the 4 holes of the 4 x 4 lake, found {len(holes)}"


def test_show_env_draws_the_cliff_and_one_style_per_labelled_path():
    env = gym.make("CliffWalking-v1")
    env.reset(seed=0)
    ax = plot.show_env(env, {"SARSA": SARSA_PATH, "Q-learning": Q_PATH})
    assert ax.get_xlim() == (0, 12) and ax.get_ylim() == (4, 0)
    lines = _lines(ax)
    assert [line.get_label() for line in lines] == ["SARSA", "Q-learning"]
    assert lines[0].get_color() != lines[1].get_color()
    assert lines[0].get_linestyle() != lines[1].get_linestyle(), "a colour never carries the information alone"
    assert lines[0].get_marker() != lines[1].get_marker()
    assert ax.get_legend() is not None
    cliff = [p for p in ax.patches if getattr(p, "get_width", None) and p.get_width() == 1
             and np.allclose(p.get_facecolor()[:3], matplotlib.colors.to_rgb("#8a6a4a"))]
    assert len(cliff) == 10


@needs_pygame
def test_show_env_uses_the_rgb_array_image_of_gymnasium_when_there_is_one():
    env = gym.make("CliffWalking-v1", render_mode="rgb_array")
    env.reset(seed=0)
    ax = plot.show_env(env, SARSA_PATH)
    (image,) = ax.get_images()
    assert image.get_array().shape[:2] == env.render().shape[:2]
    assert tuple(image.get_extent()) == (0, 12, 4, 0), "the image is laid on the cells, so the path fits it"
    assert len(_lines(ax)) == 1


@needs_pygame
def test_classic_control_renders_cartpole():
    """gymnasium[classic-control] is installed and works (the brief of V7: « vérifié »)."""
    env = gym.make("CartPole-v1", render_mode="rgb_array")
    env.reset(seed=0)
    frame = env.render()
    assert frame.shape == (400, 600, 3) and frame.dtype == np.uint8
    ax = plot.show_env(env)
    assert ax.get_images()


def test_show_env_draws_cartpole_and_tictactoe_without_pygame():
    cart = gym.make("CartPole-v1")
    cart.reset(seed=0)
    ax = plot.show_env(cart)
    assert not ax.get_images() and _lines(ax), "expected the cart and the pole drawn from the state"
    ttt = TicTacToe(opponent="random", seed=1)
    ttt.reset()
    ttt.step(4)
    ax = plot.show_env(ttt)
    marks = sorted(t.get_text() for t in ax.texts)
    assert marks == ["O", "X"], marks


def test_episode_gif_plays_one_episode_and_is_deterministic(tmp_path):
    def policy(state):
        return int(state[2] > 0)                     # push towards the side the pole leans to

    first = plot.episode_gif(gym.make("CartPole-v1"), policy, tmp_path / "a.gif", seed=3, max_frames=12)
    second = plot.episode_gif(gym.make("CartPole-v1"), policy, tmp_path / "b.gif", seed=3, max_frames=12)
    assert (tmp_path / "a.gif").read_bytes() == (tmp_path / "b.gif").read_bytes()
    assert (tmp_path / "a.png").exists(), "the PNG of the last image goes with the GIF"
    assert first == {**second, "path": first["path"]}
    assert first["steps"] > 5 and first["return"] == first["steps"] and first["terminated"]
    info = anim.inspect(tmp_path / "a.gif")
    assert info["n_frames"] == first["frames"] <= 12
    assert info["size"] == (360, 260)


def test_episode_gif_stops_at_max_steps_and_reads_the_result_of_a_game(tmp_path):
    result = plot.episode_gif(gym.make("CartPole-v1"), lambda s: int(s[2] > 0), tmp_path / "c.gif", seed=0,
                              max_steps=4)
    assert result["steps"] == 4 and not result["terminated"] and not result["truncated"]
    rng = np.random.default_rng(0)
    game = plot.episode_gif(TicTacToe(opponent="minimax"), lambda s: minimax_policy(s, rng), tmp_path / "t.gif")
    assert game["terminated"] and game["return"] == 0.0, "two perfect players draw"
    assert game["frames"] == game["steps"] + 1, "one image per move when the game is short"


def test_episode_gif_accepts_an_array_policy(tmp_path):
    """The greedy policy of mylearn.rl is an array of actions indexed by the state, not a function."""
    env = gym.make("FrozenLake-v1", is_slippery=False)
    policy = np.array([1, 2, 1, 0, 1, 0, 1, 0, 2, 1, 1, 0, 0, 2, 2, 0])      # down, down, right, right, down, right
    result = plot.episode_gif(env, policy, tmp_path / "lake.gif")
    assert result["terminated"] and result["return"] == 1.0 and result["steps"] == 6
