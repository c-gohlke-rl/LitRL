from litrl.env.make import make
from litrl.env.typing import GymId

LIFE_LOSS_REWARD = -5.0
LIVES = 5
NOOP = 0


def test_life_loss_reward_is_added_to_the_training_step_that_loses_a_life() -> None:
    env = make(GymId.BREAKOUT, life_loss_reward=LIFE_LOSS_REWARD)
    env.reset(seed=0)
    rewards = []
    for _ in range(LIVES):  # a paddle that stays put scores nothing and loses each life, which ends the episode
        terminated = False
        while not terminated:
            _, reward, terminated, _, _ = env.step(NOOP)
            rewards.append((float(reward), terminated))
        env.reset()
    env.close()

    assert [reward for reward, terminated in rewards if terminated] == [LIFE_LOSS_REWARD] * LIVES
    assert {reward for reward, terminated in rewards if not terminated} == {0.0}


def test_validation_game_keeps_the_rewards_of_the_game() -> None:
    env = make(GymId.BREAKOUT, val=True, life_loss_reward=LIFE_LOSS_REWARD)
    env.reset(seed=0)
    terminated, rewards = False, set()
    while not terminated:
        _, reward, terminated, _, _ = env.step(NOOP)
        rewards.add(float(reward))
    env.close()

    assert rewards == {0.0}
