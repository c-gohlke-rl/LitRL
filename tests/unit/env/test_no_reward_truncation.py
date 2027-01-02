from typing import Any

import gymnasium as gym

from litrl.env.make import NoRewardTruncationEnv, make
from litrl.env.typing import GymId

MAX_STEPS = 3
LIVES = 5
BREAKOUT_MAX_STEPS = 50  # an unplayed ball falls in about 23 steps, so two of the five lives are lost by then
NOOP = 0


class RewardsEnv(gym.Env[int, int]):
    """An episode that pays the rewards it is given, one a step, and never ends."""

    def __init__(self, rewards: list[float]) -> None:
        self.rewards = rewards
        self.steps = 0

    def reset(self, *, seed: int | None = None, options: dict[str, Any] | None = None) -> tuple[int, dict[str, Any]]:
        super().reset(seed=seed, options=options)
        self.steps = 0
        return 0, {}

    def step(self, action: int) -> tuple[int, float, bool, bool, dict[str, Any]]:  # noqa: ARG002
        self.steps += 1
        return 0, self.rewards[self.steps - 1], False, False, {}


def steps_until_truncated(env: gym.Env[int, int]) -> int:
    env.reset()
    steps, truncated = 0, False
    while not truncated:
        _, _, _, truncated, _ = env.step(NOOP)
        steps += 1
    return steps


def test_episode_is_truncated_at_the_max_steps_without_a_reward() -> None:
    env = NoRewardTruncationEnv(RewardsEnv([0.0] * 10), MAX_STEPS)

    assert steps_until_truncated(env) == MAX_STEPS
    assert steps_until_truncated(env) == MAX_STEPS  # a reset starts the count again


def test_a_reward_starts_the_count_again() -> None:
    env = NoRewardTruncationEnv(RewardsEnv([0.0, 0.0, 1.0, 0.0, -1.0, 0.0, 0.0, 0.0, 0.0]), MAX_STEPS)

    assert steps_until_truncated(env) == 8  # three steps after the reward of the fifth


def test_truncated_breakout_training_episode_is_followed_by_a_new_game() -> None:
    env = make(GymId.BREAKOUT, max_steps_without_reward=BREAKOUT_MAX_STEPS)
    ale = env.unwrapped.ale
    env.reset(seed=0)
    truncated = False
    while not truncated:  # a paddle that stays put scores nothing and loses lives, each of which ends an episode
        _, _, terminated, truncated, _ = env.step(NOOP)
        if terminated:
            env.reset()
    lives_when_truncated = ale.lives()
    env.reset()
    lives_after_reset = ale.lives()
    env.close()

    assert 0 < lives_when_truncated < LIVES
    assert lives_after_reset == LIVES
