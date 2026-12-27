from typing import Any

from litrl.env.env import Env
from litrl.env.make import make
from litrl.env.typing import GymId

RIGHT, LEFT = 2, 3
BALL_X_RAM, PADDLE_X_RAM = 99, 72
LIVES = 5


def play_episode(env: Env[Any, Any], *, seed: int | None) -> list[float]:
    """Play an episode with the paddle following the ball, and return the reward of each step."""
    env.reset(seed=seed, options={"record": False})
    ale = env.unwrapped.ale
    rewards: list[float] = []
    terminated, truncated = False, False
    while not (terminated or truncated):
        ram = ale.getRAM()
        action = RIGHT if ram[BALL_X_RAM] > ram[PADDLE_X_RAM] else LEFT
        _, reward, terminated, truncated, _ = env.step(action)
        rewards.append(float(reward))
    return rewards


def test_validation_episode_is_a_whole_game_scored_in_game_points() -> None:
    env = make(GymId.BREAKOUT, val=True)
    rewards = play_episode(env, seed=0)
    lives = env.unwrapped.ale.lives()
    env.close()

    assert lives == 0  # the policy never presses FIRE, yet every ball was served
    assert max(rewards) > 1  # a brick of the upper rows


def test_training_episode_is_one_life_with_clipped_rewards() -> None:
    env = make(GymId.BREAKOUT)
    ale = env.unwrapped.ale
    rewards = play_episode(env, seed=0)
    lives_after_first_episode = ale.lives()
    while not ale.game_over():
        rewards += play_episode(env, seed=None)
    env.close()

    assert lives_after_first_episode == LIVES - 1
    assert set(rewards) == {0.0, 1.0}
