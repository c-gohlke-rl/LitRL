from typing import Any

import pytest
import torch
from tensordict import TensorDict
from torchrl.data import TensorDictReplayBuffer

from litrl.common.config import ConfigId, get_config
from litrl.common.replay_storage import FilledMemmapStorage
from litrl.model.make import make_model

CAPACITY = 8


def leading_dims(state: dict[str, Any]) -> set[int]:
    """Return the first dimension of every tensor of a tensordict's state dict."""
    dims: set[int] = set()
    for value in state.values():
        if isinstance(value, torch.Tensor):
            dims.add(value.shape[0])
        elif isinstance(value, dict):
            dims |= leading_dims(value)
    return dims


def make_buffer() -> TensorDictReplayBuffer:
    return TensorDictReplayBuffer(storage=FilledMemmapStorage(max_size=CAPACITY), batch_size=4)


def transitions(start: int, stop: int) -> TensorDict:
    steps = torch.arange(start, stop)
    return TensorDict(
        {"obs": steps.float().unsqueeze(1).expand(-1, 3), "next": {"reward": steps.float()}},
        batch_size=stop - start,
    )


@pytest.mark.parametrize(
    "config_id", [ConfigId.SAC_CARTPOLE, ConfigId.MASAC_CONNECT_FOUR, ConfigId.ALPHAGO_CONNECT_FOUR]
)
def test_checkpointed_buffer_holds_only_its_filled_entries(config_id: ConfigId) -> None:
    model = make_model(get_config(config_id))
    assert model.cfg.buffer.max_size == 1_000_000
    filled = 5
    model.buffer.extend(transitions(0, filled))

    state = model.buffer.state_dict()

    assert leading_dims(state["_storage"]["_storage"]) == {filled}


def test_buffer_state_shares_the_memory_of_its_filled_entries() -> None:
    buffer = make_buffer()
    filled = 3
    buffer.extend(transitions(0, filled))

    obs = buffer.state_dict()["_storage"]["_storage"]["obs"]

    assert obs.data_ptr() == buffer[:]["obs"].data_ptr()
    assert obs.untyped_storage().nbytes() == filled * 3 * obs.element_size()


@pytest.mark.parametrize("writes", [3, CAPACITY, CAPACITY + 3], ids=["partly filled", "full", "wrapped around"])
def test_buffer_restored_from_its_state_continues_like_the_original(writes: int) -> None:
    original = make_buffer()
    original.extend(transitions(0, writes))

    restored = make_buffer()
    restored.load_state_dict(original.state_dict())

    assert len(restored) == len(original) == min(writes, CAPACITY)
    assert (restored[:] == original[:]).all()
    torch.manual_seed(0)
    expected_sample = original.sample()
    torch.manual_seed(0)
    assert (restored.sample() == expected_sample).all()

    # The next writes land on the same entries, up to the capacity of the config.
    for buffer in (original, restored):
        buffer.extend(transitions(100, 100 + CAPACITY - 2))
    assert len(restored) == len(original) == CAPACITY
    assert (restored[:] == original[:]).all()


def test_empty_buffer_restores_as_empty() -> None:
    restored = make_buffer()
    restored.load_state_dict(make_buffer().state_dict())

    assert len(restored) == 0
    restored.extend(transitions(0, 3))
    assert len(restored) == 3
