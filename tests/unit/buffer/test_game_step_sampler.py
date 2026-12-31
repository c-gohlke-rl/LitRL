import torch
from tensordict import TensorDict
from torchrl.data import LazyTensorStorage
from torchrl.data.replay_buffers.replay_buffers import TensorDictReplayBuffer

from litrl.common.replay_sampler import GAME_STEP, GameStepSampler

DRAWS = 20_000


def sampled_share_of_each_step(game_steps: list[int], floor: float) -> torch.Tensor:
    buffer = TensorDictReplayBuffer(
        storage=LazyTensorStorage(max_size=len(game_steps)),
        sampler=GameStepSampler(floor),
        batch_size=DRAWS,
    )
    buffer.extend(TensorDict({GAME_STEP: torch.tensor(game_steps)}, batch_size=len(game_steps)))
    torch.manual_seed(0)
    return torch.bincount(buffer.sample()[GAME_STEP]) / DRAWS


def test_steps_are_sampled_equally_often_however_many_transitions_hold_them() -> None:
    shares = sampled_share_of_each_step([0] * 1000 + [1] * 100, floor=0.05)
    assert torch.allclose(shares, torch.tensor([0.5, 0.5]), atol=0.02)


def test_step_that_fewer_games_than_the_floor_reached_is_sampled_as_if_the_floor_had() -> None:
    # One game in a thousand reached step 1; with a floor of 5% it weighs 1 / 50 of step 0, so 1 / 51 of the draws.
    shares = sampled_share_of_each_step([0] * 1000 + [1], floor=0.05)
    assert torch.allclose(shares, torch.tensor([50 / 51, 1 / 51]), atol=0.005)
