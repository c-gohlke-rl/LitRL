from pathlib import Path

import pytest
import torch
from tensordict import TensorDict
from torchrl.data import TensorDictReplayBuffer

from litrl.common.replay_storage import FilledMemmapStorage, StackedFramesStorage
from litrl.env.make import make
from litrl.env.typing import GymId

CAPACITY = 100
STEPS = 350  # more than three times the capacity: the buffers wrap around
STACK_SIZE = 4


def breakout_transitions() -> list[TensorDict]:
    """Play random actions on the training env of Breakout and return the transitions as SAC stores them."""
    env = make(GymId.BREAKOUT)
    env.action_space.seed(0)
    obs, _ = env.reset(seed=0)
    transitions = []
    for _ in range(STEPS):
        action = env.action_space.sample()
        next_obs, reward, terminated, truncated, _ = env.step(action)
        transitions.append(
            TensorDict(
                {
                    "obs": torch.tensor(obs, dtype=torch.uint8).unsqueeze(0),
                    "action": torch.tensor([action]),
                    "next_obs": torch.tensor(next_obs, dtype=torch.uint8).unsqueeze(0),
                    "reward": torch.tensor([float(reward)]),
                    "terminated": torch.tensor([terminated]),
                    "truncated": torch.tensor([truncated]),
                },
                batch_size=1,
            ),
        )
        obs = env.reset()[0] if terminated or truncated else next_obs
    env.close()
    return transitions


@pytest.fixture(scope="module", name="transitions")
def transitions_fixture() -> list[TensorDict]:
    return breakout_transitions()


def episodes(transitions: list[TensorDict]) -> int:
    return 1 + sum(int(transition["terminated"].item()) for transition in transitions)


def make_buffer(storage: type[FilledMemmapStorage]) -> TensorDictReplayBuffer:
    return TensorDictReplayBuffer(storage=storage(max_size=CAPACITY), batch_size=32)


def assert_same_entries_and_sample(buffer: TensorDictReplayBuffer, expected: TensorDictReplayBuffer) -> None:
    assert len(buffer) == len(expected)
    assert (buffer[:] == expected[:]).all()
    torch.manual_seed(0)
    expected_sample = expected.sample()
    torch.manual_seed(0)
    sample = buffer.sample()
    assert sample.keys() == expected_sample.keys()
    assert (sample == expected_sample).all()


def test_breakout_episodes_end_and_restart_within_the_transitions(transitions: list[TensorDict]) -> None:
    ends = [step for step, transition in enumerate(transitions) if transition["terminated"].item()]
    assert len(ends) >= 2
    restart = transitions[ends[0] + 1]["obs"][0]
    # A new episode starts on a stack of its first frame, with none of the frames of the episode before.
    assert (restart == restart[0]).all()
    assert not torch.equal(restart[0], transitions[ends[0]]["next_obs"][0, -1])


def test_stacked_frames_storage_returns_the_transitions_of_the_plain_storage(transitions: list[TensorDict]) -> None:
    plain, stacked = make_buffer(FilledMemmapStorage), make_buffer(StackedFramesStorage)
    for step, transition in enumerate(transitions):
        plain.extend(transition.copy())
        stacked.extend(transition.copy())
        if step % 7 == 0 or step == STEPS - 1:
            assert_same_entries_and_sample(stacked, plain)


def test_stacked_frames_storage_writes_each_frame_once(transitions: list[TensorDict]) -> None:
    buffer = make_buffer(StackedFramesStorage)
    for transition in transitions:
        buffer.extend(transition.copy())

    # A frame per transition and one more per episode; the positions of overwritten transitions are written again.
    assert len(buffer.storage.frames) <= CAPACITY + episodes(transitions) + STACK_SIZE
    assert buffer.storage._storage["obs"].shape == (CAPACITY, STACK_SIZE)
    assert buffer.storage._storage["obs"].dtype == torch.int64


@pytest.mark.parametrize("writes", [60, CAPACITY, 250], ids=["partly filled", "full", "wrapped around"])
def test_restored_stacked_frames_storage_continues_like_the_original(
    writes: int, transitions: list[TensorDict], tmp_path: Path
) -> None:
    plain, original = make_buffer(FilledMemmapStorage), make_buffer(StackedFramesStorage)
    for transition in transitions[:writes]:
        plain.extend(transition.copy())
        original.extend(transition.copy())

    original.storage.save_filled(tmp_path)
    restored = make_buffer(StackedFramesStorage)
    restored.load_state_dict(original.state_dict())
    restored.storage.load_filled(tmp_path)

    assert_same_entries_and_sample(restored, plain)
    for transition in transitions[writes:]:
        plain.extend(transition.copy())
        restored.extend(transition.copy())
    assert_same_entries_and_sample(restored, plain)
    # The restored storage writes over the frames of overwritten transitions too; it starts on a stack of its own.
    assert len(restored.storage.frames) <= CAPACITY + episodes(transitions) + 2 * STACK_SIZE
