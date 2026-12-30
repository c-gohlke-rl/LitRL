import errno
import os
from pathlib import Path
from typing import Any

import pytest
import torch
from tensordict import MemoryMappedTensor, TensorDict
from torchrl.data import TensorDictReplayBuffer

from litrl.common.config import ConfigId, get_config
from litrl.common.replay_storage import FilledMemmapStorage
from litrl.model.make import make_model

CAPACITY = 8


def make_buffer() -> TensorDictReplayBuffer:
    return TensorDictReplayBuffer(storage=FilledMemmapStorage(max_size=CAPACITY), batch_size=4)


def transitions(start: int, stop: int) -> TensorDict:
    steps = torch.arange(start, stop)
    return TensorDict(
        {"obs": steps.float().unsqueeze(1).expand(-1, 3), "next": {"reward": steps.float()}},
        batch_size=stop - start,
    )


def restored_from(original: TensorDictReplayBuffer, path: Path) -> TensorDictReplayBuffer:
    """Return a new buffer with the state of the original and the entries it saved to the directory."""
    restored = make_buffer()
    restored.load_state_dict(original.state_dict())
    restored.storage.load_filled(path)
    return restored


@pytest.mark.parametrize(
    "config_id", [ConfigId.SAC_CARTPOLE, ConfigId.MASAC_CONNECT_FOUR, ConfigId.EXPERT_ITERATION_CONNECT_FOUR]
)
def test_saved_buffer_holds_only_its_filled_entries(config_id: ConfigId, tmp_path: Path) -> None:
    model = make_model(get_config(config_id))
    filled = 5
    assert model.cfg.buffer.max_size > filled
    model.buffer.extend(transitions(0, filled))

    model.buffer.storage.save_filled(tmp_path)

    assert TensorDict.load_memmap(tmp_path).batch_size == (filled,)
    assert tmp_path.joinpath("obs.memmap").stat().st_size == filled * 3 * torch.float32.itemsize


def test_buffer_state_holds_none_of_its_entries() -> None:
    buffer = make_buffer()
    buffer.extend(transitions(0, 3))

    assert buffer.state_dict()["_storage"] == {"initialized": True, "_len": 3}


@pytest.mark.parametrize("writes", [3, CAPACITY, CAPACITY + 3], ids=["partly filled", "full", "wrapped around"])
def test_buffer_restored_from_its_state_continues_like_the_original(writes: int, tmp_path: Path) -> None:
    original = make_buffer()
    original.extend(transitions(0, writes))

    original.storage.save_filled(tmp_path)
    restored = restored_from(original, tmp_path)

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


def test_saving_again_replaces_the_saved_entries(tmp_path: Path) -> None:
    original = make_buffer()
    original.extend(transitions(0, 3))
    original.storage.save_filled(tmp_path)
    original.extend(transitions(3, CAPACITY + 2))

    original.storage.save_filled(tmp_path)
    restored = restored_from(original, tmp_path)

    assert len(restored) == CAPACITY
    assert (restored[:] == original[:]).all()


def test_save_that_fails_midway_keeps_the_saved_entries(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    path = tmp_path.joinpath("buffer")
    original = make_buffer()
    original.extend(transitions(0, CAPACITY))
    original.storage.save_filled(path)
    saved = make_buffer()
    saved.load_state_dict(original.state_dict())
    expected = original[:].clone()
    original.extend(transitions(CAPACITY, CAPACITY + 3))

    from_tensor = MemoryMappedTensor.from_tensor
    files_written = 0

    def fail_on_second_file(*args: Any, **kwargs: Any) -> Any:
        nonlocal files_written
        if files_written == 1:
            raise OSError(errno.ENOSPC, os.strerror(errno.ENOSPC))
        files_written += 1
        return from_tensor(*args, **kwargs)

    monkeypatch.setattr(MemoryMappedTensor, "from_tensor", fail_on_second_file)
    with pytest.raises(OSError, match="No space left"):
        original.storage.save_filled(path)
    monkeypatch.undo()

    saved.storage.load_filled(path)
    assert (saved[:] == expected).all()

    # The files of the failed save do not get in the way of the next one.
    original.storage.save_filled(path)
    assert (restored_from(original, path)[:] == original[:]).all()
    assert [entry.name for entry in tmp_path.iterdir()] == ["buffer"]


def test_save_stopped_between_its_renames_restores_the_entries_saved_before(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = tmp_path.joinpath("buffer")
    original = make_buffer()
    original.extend(transitions(0, CAPACITY))
    original.storage.save_filled(path)
    saved = make_buffer()
    saved.load_state_dict(original.state_dict())
    expected = original[:].clone()
    original.extend(transitions(CAPACITY, CAPACITY + 3))

    rename = Path.rename
    renames = 0

    def fail_on_second_rename(self: Path, target: Path) -> Path:
        nonlocal renames
        if renames == 1:
            raise KeyboardInterrupt
        renames += 1
        return rename(self, target)

    monkeypatch.setattr(Path, "rename", fail_on_second_rename)
    with pytest.raises(KeyboardInterrupt):
        original.storage.save_filled(path)
    monkeypatch.undo()
    assert not path.exists()

    saved.storage.load_filled(path)
    assert (saved[:] == expected).all()


def test_entries_of_another_save_than_the_state_are_refused(tmp_path: Path) -> None:
    original = make_buffer()
    original.extend(transitions(0, 3))
    state = original.state_dict()
    original.extend(transitions(3, 5))
    original.storage.save_filled(tmp_path)

    restored = make_buffer()
    restored.load_state_dict(state)
    with pytest.raises(ValueError, match="holds 5 entries and the checkpoint counts 3"):
        restored.storage.load_filled(tmp_path)


def test_empty_buffer_restores_as_empty(tmp_path: Path) -> None:
    original = make_buffer()
    original.storage.save_filled(tmp_path)
    restored = restored_from(original, tmp_path)

    assert len(restored) == 0
    restored.extend(transitions(0, 3))
    assert len(restored) == 3
