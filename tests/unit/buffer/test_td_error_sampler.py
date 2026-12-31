from pathlib import Path

import pytest
import torch
from lightning import Trainer
from tensordict import TensorDict
from torchrl.data.replay_buffers.replay_buffers import TensorDictReplayBuffer
from torchrl.data.replay_buffers.storages import LazyTensorStorage

from litrl.common.config import ConfigId, get_config
from litrl.common.logger import LitRLLogger
from litrl.common.replay_sampler import MIN_ERROR, PRIORITY_WEIGHT, TdErrorSampler
from litrl.model.make import make_model

N_TRANSITIONS = 4
N_DRAWS = 100_000


def make_buffer(exponent: float, weight_exponent: float) -> TensorDictReplayBuffer:
    buffer = TensorDictReplayBuffer(
        storage=LazyTensorStorage(N_TRANSITIONS),
        sampler=TdErrorSampler(N_TRANSITIONS, exponent, weight_exponent),
        batch_size=N_DRAWS,
    )
    buffer.extend(TensorDict({"obs": torch.arange(N_TRANSITIONS)}, batch_size=[N_TRANSITIONS]))
    return buffer


def test_transitions_are_sampled_in_proportion_to_a_power_of_their_error() -> None:
    torch.manual_seed(0)
    buffer = make_buffer(exponent=0.5, weight_exponent=1.0)
    errors = torch.tensor([1.0, 4.0, 9.0, 16.0]) - MIN_ERROR
    buffer.update_priority(torch.arange(N_TRANSITIONS), errors)

    batch = buffer.sample()

    shares = torch.bincount(batch["obs"], minlength=N_TRANSITIONS) / N_DRAWS
    assert shares.tolist() == pytest.approx([0.1, 0.2, 0.3, 0.4], abs=0.01)
    # The weights undo the sampling in full: each is the inverse of its transition's priority, the largest being 1.
    weight_of = {int(obs): float(weight) for obs, weight in zip(batch["obs"], batch[PRIORITY_WEIGHT], strict=True)}
    assert [weight_of[obs] for obs in range(N_TRANSITIONS)] == pytest.approx([1, 1 / 2, 1 / 3, 1 / 4])


def test_a_new_transition_has_the_largest_priority_seen() -> None:
    torch.manual_seed(0)
    buffer = make_buffer(exponent=1.0, weight_exponent=0.0)
    buffer.update_priority(torch.arange(N_TRANSITIONS), torch.tensor([3.0, 1.0, 1.0, 1.0]) - MIN_ERROR)

    buffer.extend(TensorDict({"obs": torch.tensor([N_TRANSITIONS])}, batch_size=[1]))  # overwrites the first one

    shares = torch.bincount(buffer.sample()["obs"], minlength=N_TRANSITIONS + 1) / N_DRAWS
    assert shares.tolist() == pytest.approx([0, 1 / 6, 1 / 6, 1 / 6, 1 / 2], abs=0.01)


def test_sac_gives_the_transitions_it_trained_on_their_error_as_priority(tmp_path: Path) -> None:
    warm_start_steps, batches = 100, 5
    cfg = get_config(
        ConfigId.SAC_CARTPOLE,
        overrides=[
            f"model.cfg.warm_start_steps={warm_start_steps}",
            "model.cfg.prioritized_replay={exponent: 0.6, weight_exponent: 0.4}",
            "model.cfg.buffer.batch_size=16",
            "model.cfg.val_episodes=1",
        ],
    )
    model = make_model(cfg)
    trainer = Trainer(
        logger=LitRLLogger(save_dir=str(tmp_path.joinpath("mlruns"))),
        accelerator="cpu",
        max_epochs=1,
        limit_train_batches=batches,
        num_sanity_val_steps=0,
        enable_progress_bar=False,
        enable_checkpointing=False,
    )
    trainer.fit(model)

    priorities = model.buffer.sampler.state_dict()["priorities"][: len(model.buffer)]
    updated = int((priorities != 1).sum())
    assert 0 < updated <= batches * 16
    assert bool((priorities > 0).all())
