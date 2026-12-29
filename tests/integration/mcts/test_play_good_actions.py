from typing import Any

import numpy as np
import pytest

from litrl.algo.mcts.mcts import MCTS
from litrl.algo.mcts.mcts_config import MCTSConfig
from litrl.algo.mcts.rollout import EvaluationStrategy, VanillaRollout
from litrl.algo.mcts.selection import PriorStrategy, PuctSelection, UcbSelection
from litrl.algo.mcts.typing import MultiAgentMctsEnv
from litrl.common.agent import RandomMultiAgent
from litrl.env.connect_four import ConnectFour
from litrl.env.typing import MultiAgentEnv

SEED = 123
MUST_BLOCK = 5


class NeverTheBlock(PriorStrategy):
    """A policy that gives the column that must be blocked no probability, for either player."""

    def priors(self, env: MultiAgentMctsEnv) -> dict[int, float]:
        actions = env.legal_actions()
        return {action: 0.0 if action == MUST_BLOCK else 1 / (len(actions) - 1) for action in actions}


class DrawUntilOver(EvaluationStrategy):
    """Rate every unfinished position a draw and a finished one by its outcome."""

    def evaluate(self, env: MultiAgentEnv[Any, Any, Any], as_player: str) -> float:
        if not env.terminations[env.agent_selection]:
            return 0.0
        reward = float(env._cumulative_rewards[env.agent_selection])
        return reward if env.agent_selection == as_player else -reward


class TestPlayGoodActions:
    @pytest.mark.parametrize(
        ("connect_four", "simulations", "expected_action"),
        [("board34_p0", 50, 3), ("board34_p1", 50, 4)],
        indirect=["connect_four"],
    )
    def test_find_winning_play(
        self,
        connect_four: ConnectFour,
        simulations: int,
        expected_action: int,
    ) -> None:
        mcts_config = MCTSConfig(
            simulations=simulations,
            evaluation_strategy=VanillaRollout(RandomMultiAgent(np.random.default_rng(SEED))),
            selection=UcbSelection(exploration_coef=1),
        )
        mcts = MCTS(env=connect_four, cfg=mcts_config)
        action = mcts.get_action()
        assert mcts.root.edges[action].reward_sum == mcts.root.edges[action].visits
        assert action == expected_action

    @pytest.mark.parametrize(
        ("connect_four", "simulations", "expected_action"),
        [("board_fork_23_p0", 250, 4), ("board_block_fork_23_p0", 500, 4), ("board_block_fork_23_p1", 500, 4)],
        indirect=["connect_four"],
    )
    def test_find_fork(
        self,
        connect_four: ConnectFour,
        simulations: int,
        expected_action: int,
    ) -> None:
        mcts_config = MCTSConfig(
            simulations=simulations,
            evaluation_strategy=VanillaRollout(RandomMultiAgent(np.random.default_rng(SEED))),
            selection=UcbSelection(exploration_coef=1),
        )
        mcts = MCTS(env=connect_four, cfg=mcts_config)
        action = mcts.get_action()
        assert action == expected_action

    @pytest.mark.parametrize("connect_four", ["board_block_column_5_p1"], indirect=True)
    @pytest.mark.parametrize("seed", range(10))
    def test_block_winning_play(self, connect_four: ConnectFour, seed: int) -> None:
        mcts_config = MCTSConfig(
            simulations=100,
            evaluation_strategy=VanillaRollout(RandomMultiAgent(np.random.default_rng(seed))),
            selection=UcbSelection(exploration_coef=1),
        )
        mcts = MCTS(env=connect_four, cfg=mcts_config)
        assert mcts.get_action() == 5

    @pytest.mark.parametrize("connect_four", ["board_block_column_5_p1"], indirect=True)
    def test_puct_blocks_a_win_its_policy_does_not_look_at(self, connect_four: ConnectFour) -> None:
        selection = PuctSelection(NeverTheBlock(), exploration_coef=1)
        mcts = MCTS(env=connect_four, cfg=MCTSConfig(100, DrawUntilOver(), selection))

        assert mcts.get_action() == MUST_BLOCK
        assert all(edge.refuted for action, edge in mcts.root.edges.items() if action != MUST_BLOCK)
