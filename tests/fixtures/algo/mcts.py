import numpy as np
import pytest

from litrl.algo.mcts.mcts import MCTS
from litrl.algo.mcts.mcts_config import MCTSConfig
from litrl.algo.mcts.rollout import VanillaRollout
from litrl.algo.mcts.selection import UcbSelection
from litrl.algo.mcts.typing import MultiAgentMctsEnv
from litrl.common.agent import RandomMultiAgent

SEED = 123


@pytest.fixture()
def simulations() -> int:
    return 7


@pytest.fixture()
def mcts_config(simulations: int) -> MCTSConfig:
    return MCTSConfig(
        simulations=simulations,
        evaluation_strategy=VanillaRollout(RandomMultiAgent(np.random.default_rng(SEED))),
        selection=UcbSelection(exploration_coef=1),
    )


@pytest.fixture()
def mcts(env: MultiAgentMctsEnv, mcts_config: MCTSConfig) -> MCTS:
    return MCTS(env=env, cfg=mcts_config)
