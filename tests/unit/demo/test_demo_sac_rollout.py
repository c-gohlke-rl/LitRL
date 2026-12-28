from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
from src import app_state
from src.app_state import AppState
from src.typing import AgentType, CpuConfig, RolloutPolicy

from litrl.algo.mcts.agent import MCTSAgent
from litrl.algo.mcts.rollout import VanillaRollout
from litrl.common.config import ConfigId, get_config
from litrl.model.make import make_model
from litrl.model.sac.agents import SacDeterministicAgent
from litrl.model.sac.masac import MaSac

if TYPE_CHECKING:
    import pytest


def test_sac_rollouts_of_one_position_play_different_moves(monkeypatch: pytest.MonkeyPatch) -> None:
    model = make_model(get_config(ConfigId.MASAC_CONNECT_FOUR))
    assert isinstance(model, MaSac)
    monkeypatch.setattr(app_state, "best_sac_agent", lambda: SacDeterministicAgent(model.actor))
    state = AppState(np.random.default_rng(seed=123))
    state.set_config(CpuConfig(agent_type=AgentType.MCTS, simulations=7, rollout_policy=RolloutPolicy.SAC))
    assert isinstance(state.agent, MCTSAgent)
    evaluation = state.agent._cfg.evaluation_strategy
    assert isinstance(evaluation, VanillaRollout)

    moves = {int(evaluation.rollout_agent.get_action(state.env)) for _ in range(50)}

    assert len(moves) > 1
