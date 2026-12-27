from typing import Any

import numpy as np
import torch

from litrl import make
from litrl.common.agent import RandomMultiAgent
from litrl.common.config import ConfigId, get_config
from litrl.env.typing import PettingZooId
from litrl.model.sac.agents import SacStochasticAgent
from litrl.model.sac.masac import MaSac
from litrl.model.sac.model import Actor
from litrl.schema.model import MultiagentConfigSchema, NetworkType


def masac_with_actor() -> MaSac:
    """Build a MaSac holding only its config and an actor: `update_actor` needs nothing else."""
    model = MaSac.__new__(MaSac)
    torch.nn.Module.__init__(model)
    cfg = get_config(ConfigId.MASAC_CONNECT_FOUR).model.cfg
    assert isinstance(cfg, MultiagentConfigSchema)
    model.cfg = cfg
    model.actor = Actor(
        observation_shape=(84,), n_actions=np.int64(7), hidden_size=8, n_hidden_layers=1, network=NetworkType.MLP
    )
    return model


def test_update_actor_replaces_random_opponent_then_updates_it() -> None:
    env: Any = make(PettingZooId.CONNECT_FOUR, opponent=RandomMultiAgent(np.random.default_rng(0)))
    model = masac_with_actor()
    assert isinstance(model.get_opponent(env), RandomMultiAgent)

    model.update_actor(env)
    opponent = model.get_opponent(env)
    assert isinstance(opponent, SacStochasticAgent)
    first_actor = opponent._actor
    assert first_actor is not model.actor

    model.update_actor(env)
    kept_opponent = model.get_opponent(env) is opponent
    assert kept_opponent
    assert opponent._actor is not first_actor
