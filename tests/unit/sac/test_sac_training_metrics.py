import math
from typing import Any

import pytest
import torch
from lightning import Trainer

from litrl.common.config import ConfigId, get_config
from litrl.model.make import make_model
from litrl.model.sac.model import Sac

CARTPOLE_ACTIONS = 2


def train_briefly(model: Sac[Any]) -> dict[str, float]:
    trainer = Trainer(
        max_epochs=1,
        limit_train_batches=5,
        limit_val_batches=0,
        num_sanity_val_steps=0,
        logger=False,
        enable_checkpointing=False,
        enable_progress_bar=False,
        accelerator="cpu",
    )
    trainer.fit(model)
    return {name: float(value) for name, value in trainer.logged_metrics.items()}


def cartpole_sac(overrides: tuple[str, ...] = ()) -> Sac[Any]:
    model = make_model(get_config(ConfigId.SAC_CARTPOLE, overrides=["model.cfg.warm_start_steps=50", *overrides]))
    assert isinstance(model, Sac)
    return model


def test_training_logs_its_losses_and_the_state_of_the_policy() -> None:
    model = cartpole_sac()
    metrics = train_briefly(model)
    assert {
        "critic_loss",
        "td_error_q1",
        "td_error_q2",
        "actor_loss",
        "alpha",
        "entropy",
        "q",
        "logits_std",
    } <= metrics.keys()
    assert all(math.isfinite(value) for value in metrics.values())
    assert metrics["alpha"] == pytest.approx(model.alpha)
    assert 0 < metrics["entropy"] <= math.log(CARTPOLE_ACTIONS)
    assert metrics["logits_std"] > 0
    # The critic loss is the sum of the two mean squared errors, which the squared mean absolute errors cannot exceed.
    assert 0 < metrics["td_error_q1"] ** 2 + metrics["td_error_q2"] ** 2 <= metrics["critic_loss"] * (1 + 1e-5)


def test_logits_std_is_zero_when_the_policy_ignores_the_state() -> None:
    model = cartpole_sac()
    # With zero weights only the bias of the last layer gets a gradient, so the logits stay the same for every state.
    for parameter in list(model.actor.parameters())[:-1]:
        torch.nn.init.zeros_(parameter)
    assert train_briefly(model)["logits_std"] == 0


def test_training_aims_for_the_annealed_target_entropy() -> None:
    last, trained_batches = 0.4, 5
    model = cartpole_sac(
        overrides=(
            "model.cfg.target_entropy_scale=0.8",
            f"model.cfg.target_entropy_scale_end={last}",
            f"model.cfg.target_entropy_anneal_steps={trained_batches - 1}",
        ),
    )
    # The last batch trains with, and logs, the target at the end of the anneal.
    assert train_briefly(model)["target_entropy"] == pytest.approx(last * math.log(CARTPOLE_ACTIONS))


def test_each_training_step_collects_the_configured_steps_of_experience() -> None:
    warm_start_steps, env_steps, trained_batches = 50, 4, 5
    model = cartpole_sac(overrides=(f"model.cfg.env_steps_per_training_step={env_steps}",))
    train_briefly(model)
    assert len(model.buffer) == warm_start_steps + env_steps * trained_batches


@pytest.mark.parametrize(("interval", "copied"), [(5, True), (6, False)])
def test_target_critic_is_copied_once_the_update_interval_has_passed(*, interval: int, copied: bool) -> None:
    model = cartpole_sac(overrides=("model.cfg.tau=1", f"model.cfg.target_update_interval={interval}"))
    before = [parameter.clone() for parameter in model.critic_target.parameters()]
    train_briefly(model)  # 5 training steps
    expected = list(model.critic.parameters()) if copied else before
    for parameter, value in zip(model.critic_target.parameters(), expected, strict=True):
        assert torch.equal(parameter, value)
