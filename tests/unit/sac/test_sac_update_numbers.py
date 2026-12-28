"""One SAC update on hand-made batches, checked against numbers worked out by hand."""

import math
from typing import Any, Generator
from unittest.mock import patch

import pytest
import torch
from tensordict import TensorDict
from torch import nn

from litrl.common.config import ConfigId, get_config
from litrl.model.make import make_model
from litrl.model.sac.model import Sac

ALPHA = 0.5
GAMMA = 0.9
TAU = 0.25
CARTPOLE_ACTIONS = 2
CONNECT_FOUR_ACTIONS = 7
ONLY_LEGAL_MOVE = 2
SURE_OF_ACTION_0 = [50.0, 0.0]  # logits of a policy without entropy
UNIFORM = [0.0, 0.0]
ACTING_STEPS = 20


def sac(name: ConfigId, epsilon: float = 0) -> Sac[Any]:
    overrides = [f"model.cfg.gamma={GAMMA}", f"model.cfg.tau={TAU}", f"model.cfg.epsilon={epsilon}"]
    model = make_model(get_config(name, overrides=overrides))
    assert isinstance(model, Sac)
    with torch.no_grad():
        model.log_alpha.fill_(math.log(ALPHA))
    return model


@pytest.fixture()
def cartpole() -> Generator[Sac[Any], None, None]:
    model = sac(ConfigId.SAC_CARTPOLE)
    yield model
    model.teardown("fit")


@pytest.fixture()
def connect_four() -> Generator[Sac[Any], None, None]:
    model = sac(ConfigId.SAC_CONNECT_FOUR)
    yield model
    model.teardown("fit")


def set_outputs(net: nn.Sequential, outputs: list[float]) -> None:
    """Make the network return these values, whatever its input."""
    last = net[-1]
    assert isinstance(last, nn.Linear)
    with torch.no_grad():
        last.weight.zero_()
        last.bias.copy_(torch.tensor(outputs))


def make_batch(model: Sac[Any], fields: dict[str, torch.Tensor]) -> TensorDict:
    """Fill in what the test leaves out: states of zeros and transitions that neither terminate nor truncate."""
    batch_size = len(fields["reward"])
    zeros = torch.zeros(batch_size, dtype=torch.int8)
    obs = torch.zeros(batch_size, *model.obs.shape[1:])
    defaults = {"obs": obs, "next_obs": obs, "terminated": zeros, "truncated": zeros}
    return TensorDict({**defaults, **fields}, batch_size=batch_size)


def update(model: Sac[Any], batch: TensorDict) -> dict[str, float]:
    """Run one training step on the batch, outside a trainer, and return what it logs."""
    logged: dict[str, Any] = {}
    with (
        patch.object(model, "optimizers", return_value=list(model.configure_optimizers())),
        patch.object(model, "manual_backward", side_effect=torch.Tensor.backward),
        patch.object(model, "log_dict", side_effect=logged.update),
        patch.object(model, "acquire_experience"),
    ):
        model.training_step(batch, 0)
    return {name: torch.as_tensor(value).item() for name, value in logged.items()}


def td_target(model: Sac[Any], fields: dict[str, torch.Tensor]) -> float:
    """Return the critic's target for a transition of reward 1: the TD error of an online critic that returns zero."""
    batch = make_batch(model, {"action": torch.tensor([0, 0]), "reward": torch.ones(2), **fields})
    n_actions = model.critic.q1(batch["obs"]).shape[1]
    set_outputs(model.critic.q1, [0.0] * n_actions)
    return update(model, batch)["td_error_q1"]


def test_target_bootstraps_from_the_smaller_target_critic(cartpole: Sac[Any]) -> None:
    set_outputs(cartpole.actor.net, SURE_OF_ACTION_0)
    set_outputs(cartpole.critic_target.q1, [1.0, 4.0])
    set_outputs(cartpole.critic_target.q2, [3.0, 2.0])
    assert td_target(cartpole, {}) == pytest.approx(1 + GAMMA * 1)


def test_target_adds_the_entropy_of_the_next_policy(cartpole: Sac[Any]) -> None:
    set_outputs(cartpole.actor.net, UNIFORM)
    set_outputs(cartpole.critic_target.q1, [0.0, 0.0])
    set_outputs(cartpole.critic_target.q2, [0.0, 0.0])
    assert td_target(cartpole, {}) == pytest.approx(1 + GAMMA * ALPHA * math.log(CARTPOLE_ACTIONS))


def test_terminated_transition_does_not_bootstrap(cartpole: Sac[Any]) -> None:
    set_outputs(cartpole.critic_target.q1, [1.0, 4.0])
    set_outputs(cartpole.critic_target.q2, [3.0, 2.0])
    terminated = torch.ones(2, dtype=torch.int8)
    assert td_target(cartpole, {"terminated": terminated}) == pytest.approx(1)


def test_truncated_transition_bootstraps(cartpole: Sac[Any]) -> None:
    set_outputs(cartpole.actor.net, SURE_OF_ACTION_0)
    set_outputs(cartpole.critic_target.q1, [1.0, 4.0])
    set_outputs(cartpole.critic_target.q2, [3.0, 2.0])
    truncated = torch.ones(2, dtype=torch.int8)
    assert td_target(cartpole, {"truncated": truncated}) == pytest.approx(1 + GAMMA * 1)


def test_illegal_next_actions_have_no_weight_in_the_target(connect_four: Sac[Any]) -> None:
    next_values = [9.0] * CONNECT_FOUR_ACTIONS
    next_values[ONLY_LEGAL_MOVE] = 5.0
    set_outputs(connect_four.actor.net, [0.0] * CONNECT_FOUR_ACTIONS)
    set_outputs(connect_four.critic_target.q1, next_values)
    set_outputs(connect_four.critic_target.q2, next_values)
    mask = torch.ones(2, CONNECT_FOUR_ACTIONS, dtype=torch.int8)
    next_mask = torch.zeros(2, CONNECT_FOUR_ACTIONS, dtype=torch.int8)
    next_mask[:, ONLY_LEGAL_MOVE] = 1
    # One legal move: the policy has no choice, so no entropy either.
    assert td_target(connect_four, {"mask": mask, "next_mask": next_mask}) == pytest.approx(1 + GAMMA * 5)


def test_critic_loss_on_a_mixed_batch_of_states(connect_four: Sac[Any]) -> None:
    model = connect_four
    torch.manual_seed(0)
    with torch.no_grad():
        for parameter in model.critic_target.parameters():
            parameter.add_(0.05 * torch.randn_like(parameter))
    obs, next_obs = torch.randn(4, *model.obs.shape[1:]), torch.randn(4, *model.obs.shape[1:])
    action = torch.tensor([0, 1, 6, 4])
    reward = torch.tensor([1.0, -1.0, 0.5, 2.0])
    terminated = torch.tensor([0, 1, 0, 0], dtype=torch.int8)
    truncated = torch.tensor([0, 0, 1, 0], dtype=torch.int8)
    mask = torch.ones(4, CONNECT_FOUR_ACTIONS, dtype=torch.int8)
    mask[:, 3] = 0
    next_mask = torch.ones(4, CONNECT_FOUR_ACTIONS, dtype=torch.int8)
    next_mask[:, 5] = 0
    next_mask[0] = 0
    next_mask[0, ONLY_LEGAL_MOVE] = 1
    with torch.no_grad():
        probs = torch.softmax(model.actor.net(next_obs).masked_fill(next_mask == 0, -torch.inf), dim=1)
        log_probs = torch.where(probs > 0, probs.log(), 0)
        next_q = torch.min(model.critic_target.q1(next_obs), model.critic_target.q2(next_obs))
        next_value = (probs * (next_q - ALPHA * log_probs)).sum(1)
        target = reward + GAMMA * (1 - terminated) * next_value
        q1 = model.critic.q1(obs)[range(4), action]
        q2 = model.critic.q2(obs)[range(4), action]
        critic_loss = ((q1 - target) ** 2).mean() + ((q2 - target) ** 2).mean()
    fields = {
        "obs": obs,
        "next_obs": next_obs,
        "action": action,
        "reward": reward,
        "terminated": terminated,
        "truncated": truncated,
        "mask": mask,
        "next_mask": next_mask,
    }
    assert update(model, make_batch(model, fields))["critic_loss"] == pytest.approx(critic_loss.item())


def test_actor_step_moves_the_policy_towards_the_better_action(cartpole: Sac[Any]) -> None:
    set_outputs(cartpole.actor.net, UNIFORM)
    set_outputs(cartpole.critic.q1, [1.0, 2.0])
    set_outputs(cartpole.critic.q2, [1.0, 2.0])
    # The critic is already right about these transitions, so its own step leaves it as it is.
    terminated = torch.ones(2, dtype=torch.int8)
    fields = {"action": torch.tensor([0, 1]), "reward": torch.tensor([1.0, 2.0]), "terminated": terminated}
    batch = make_batch(cartpole, fields)
    logged = update(cartpole, batch)
    # Per action: probability * (alpha * log probability - Q).
    per_action = [0.5 * (ALPHA * math.log(0.5) - 1), 0.5 * (ALPHA * math.log(0.5) - 2)]
    assert logged["actor_loss"] == pytest.approx(sum(per_action) / CARTPOLE_ACTIONS)
    probs = torch.softmax(cartpole.actor(batch["obs"]), dim=1)
    assert torch.all(probs[:, 1] > 1 / CARTPOLE_ACTIONS)


@pytest.mark.parametrize(("logits", "direction"), [(UNIFORM, -1), (SURE_OF_ACTION_0, 1)])
def test_alpha_falls_when_entropy_is_above_its_target_and_rises_below(
    cartpole: Sac[Any],
    logits: list[float],
    direction: int,
) -> None:
    set_outputs(cartpole.actor.net, logits)
    update(cartpole, make_batch(cartpole, {"action": torch.tensor([0, 1]), "reward": torch.zeros(2)}))
    assert (cartpole.log_alpha.item() - math.log(ALPHA)) * direction > 0


def test_target_critic_moves_a_share_tau_of_the_way_to_the_critic(cartpole: Sac[Any]) -> None:
    before = [parameter.clone() for parameter in cartpole.critic_target.parameters()]
    with torch.no_grad():
        for parameter in cartpole.critic.parameters():
            parameter.add_(1)
    cartpole.on_train_batch_end(None, None, 0)
    for old, new in zip(before, cartpole.critic_target.parameters(), strict=True):
        assert torch.allclose(new, old + TAU)


@pytest.mark.parametrize(("epsilon", "actions"), [(0, {0}), (1, {0, 1})])
def test_epsilon_is_the_share_of_random_actions(epsilon: float, actions: set[int]) -> None:
    model = sac(ConfigId.SAC_CARTPOLE, epsilon=epsilon)
    set_outputs(model.actor.net, SURE_OF_ACTION_0)
    with patch.object(model, "log"):
        for _ in range(ACTING_STEPS):
            model.acquire_experience()
    assert set(model.buffer[:ACTING_STEPS]["action"].tolist()) == actions
    model.teardown("fit")
