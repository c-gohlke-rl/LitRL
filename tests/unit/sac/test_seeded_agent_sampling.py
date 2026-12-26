from typing import Any, Callable

import numpy as np
import pytest
import torch

from litrl.common.agent import Agent
from litrl.env.connect_four import ConnectFour
from litrl.model.alphago.actor import Actor as AlphaGoActor
from litrl.model.alphago.agents import StochasticActor
from litrl.model.sac.agents import SacStochasticAgent
from litrl.model.sac.model import Actor as SacActor
from litrl.schema.model import NetworkType

OBS_SIZE = 6 * 7 * 2
N_ACTIONS = 7
SEED = 123
MOVES = 20

AgentBuilder = Callable[[int], Agent[Any, Any]]


def sac_agent_builder() -> AgentBuilder:
    actor = SacActor((OBS_SIZE,), np.int64(N_ACTIONS), hidden_size=8, n_hidden_layers=1, network=NetworkType.MLP)
    return lambda seed: SacStochasticAgent(actor, torch.Generator().manual_seed(seed))


def alphago_agent_builder() -> AgentBuilder:
    actor = AlphaGoActor(obs_shape=OBS_SIZE, hidden_size=8, n_actions=N_ACTIONS)
    return lambda seed: StochasticActor(actor, torch.Generator().manual_seed(seed))


def moves(agent: Agent[Any, Any]) -> list[int]:
    """Sample the opening move again and again: a new network is close to uniform over the seven columns."""
    env = ConnectFour()
    env.reset(seed=0)
    return [int(agent.get_action(env)) for _ in range(MOVES)]


@pytest.mark.parametrize("builder", [sac_agent_builder, alphago_agent_builder])
def test_stochastic_agents_with_the_same_seed_act_the_same(builder: Callable[[], AgentBuilder]) -> None:
    build = builder()
    first = moves(build(SEED))
    torch.rand(1)  # the global stream moves on between two evaluations
    assert moves(build(SEED)) == first
    assert moves(build(SEED + 1)) != first


@pytest.mark.parametrize("agent", [SacStochasticAgent, StochasticActor])
def test_stochastic_agent_needs_a_generator(agent: type[Agent[Any, Any]]) -> None:
    with pytest.raises(TypeError, match="generator"):
        agent(torch.nn.Identity())  # type: ignore[call-arg]
