import numpy as np
import pytest

from litrl.algo.mcts.agent import MCTSAgent
from litrl.algo.mcts.expansion import expand
from litrl.algo.mcts.mcts import MCTS
from litrl.algo.mcts.mcts_config import MCTSConfig
from litrl.algo.mcts.rollout import VanillaRollout
from litrl.algo.mcts.selection import UcbSelection
from litrl.algo.mcts.typing import AnyNode
from litrl.common.agent import RandomMultiAgent
from litrl.env.connect_four import ConnectFour
from tests.fixtures.algo.hardcoded import HardcodedRolloutAgent

SEED = 123


def steer(node: AnyNode, action: int) -> None:
    """Visit every other edge of `node`, which leaves `action` as the only unvisited one for the selection to take."""
    for other_action, edge in node.edges.items():
        if other_action != action:
            edge.update(0)


def steer_after(mcts: MCTS, env: ConnectFour, first_action: int, second_action: int) -> None:
    """Make the selection walk from the root through `first_action`, then `second_action`."""
    steer(mcts.root, first_action)
    child_env = env.copy()
    child_env.step(first_action)
    child = mcts.root.children[first_action]
    expand(child_env, child)
    steer(child, second_action)


class TestMCTS:
    @pytest.mark.parametrize("connect_four", ["board34_p0"], indirect=True)
    def test_mcts_winning_select(self, connect_four: ConnectFour) -> None:
        mcts_config = MCTSConfig(
            simulations=1,
            evaluation_strategy=VanillaRollout(RandomMultiAgent(np.random.default_rng(SEED))),
            selection=UcbSelection(exploration_coef=1),
        )
        mcts = MCTS(env=connect_four, cfg=mcts_config)
        steer(mcts.root, action=3)
        mcts.simulate()
        assert mcts.root.edges[3].visits == 1
        assert mcts.root.edges[3].reward_sum == 1

    @pytest.mark.parametrize("connect_four", ["board34_p0"], indirect=True)
    def test_mcts_losing_select(self, connect_four: ConnectFour) -> None:
        mcts_config = MCTSConfig(
            simulations=1,
            evaluation_strategy=VanillaRollout(RandomMultiAgent(np.random.default_rng(SEED))),
            selection=UcbSelection(exploration_coef=1),
        )
        mcts = MCTS(env=connect_four, cfg=mcts_config)
        steer_after(mcts, connect_four, first_action=2, second_action=4)
        mcts.simulate()
        assert mcts.root.edges[2].visits == 1
        assert mcts.root.edges[2].reward_sum == -1
        assert mcts.root.children[2].edges[4].visits == 1
        assert mcts.root.children[2].edges[4].reward_sum == 1

    @pytest.mark.parametrize("connect_four", ["board34_p0"], indirect=True)
    def test_mcts_winning_rollout(self, connect_four: ConnectFour) -> None:
        mcts_config = MCTSConfig(
            simulations=1,
            evaluation_strategy=VanillaRollout(rollout_agent=HardcodedRolloutAgent(actions=iter([3]))),
            selection=UcbSelection(exploration_coef=1),
        )
        mcts = MCTS(env=connect_four, cfg=mcts_config)
        steer_after(mcts, connect_four, first_action=2, second_action=2)
        mcts.simulate()
        assert mcts.root.edges[2].visits == 1
        assert mcts.root.edges[2].reward_sum == 1
        assert mcts.root.children[2].edges[2].visits == 1
        assert mcts.root.children[2].edges[2].reward_sum == -1

    @pytest.mark.parametrize("connect_four", ["board34_p0"], indirect=True)
    def test_mcts_losing_rollout(self, connect_four: ConnectFour) -> None:
        mcts_config = MCTSConfig(
            simulations=1,
            evaluation_strategy=VanillaRollout(rollout_agent=HardcodedRolloutAgent(actions=iter([2, 4]))),
            selection=UcbSelection(exploration_coef=1),
        )
        mcts = MCTS(env=connect_four, cfg=mcts_config)
        steer_after(mcts, connect_four, first_action=2, second_action=2)
        mcts.simulate()
        assert mcts.root.edges[2].visits == 1
        assert mcts.root.edges[2].reward_sum == -1
        assert mcts.root.children[2].edges[2].visits == 1
        assert mcts.root.children[2].edges[2].reward_sum == 1

    def test_run_n_simulations(
        self,
        connect_four: ConnectFour,
        simulations: int = 3,
    ) -> None:
        mcts_config = MCTSConfig(
            simulations=simulations,
            evaluation_strategy=VanillaRollout(RandomMultiAgent(np.random.default_rng(SEED))),
            selection=UcbSelection(exploration_coef=1),
        )
        mcts = MCTS(env=connect_four, cfg=mcts_config)
        mcts.get_action()
        assert mcts.root.visits == simulations

    @pytest.mark.parametrize("connect_four", ["full_board2_p1"], indirect=True)
    def test_illegal_actions(
        self,
        connect_four: ConnectFour,
        simulations: int = 50,
    ) -> None:
        mcts_config = MCTSConfig(
            simulations=simulations,
            evaluation_strategy=VanillaRollout(RandomMultiAgent(np.random.default_rng(SEED))),
            selection=UcbSelection(exploration_coef=1),
        )
        mcts = MCTS(env=connect_four, cfg=mcts_config)
        mcts.get_action()
        assert mcts.root.visits == simulations

    def test_agent_step(
        self,
        connect_four: ConnectFour,
        simulations: int = 50,
    ) -> None:
        mcts_config = MCTSConfig(
            simulations=simulations,
            evaluation_strategy=VanillaRollout(RandomMultiAgent(np.random.default_rng(SEED))),
            selection=UcbSelection(exploration_coef=1),
        )
        agent = MCTSAgent(mcts_config)
        action = agent.get_action(connect_four)
        agent.step(connect_four, action)
        assert agent.mcts is not None
        assert agent.mcts.root.depth == 1
        assert agent.mcts.root.visits > 0
        assert agent.mcts.root.visits < simulations

    @pytest.mark.parametrize("n_steps", [1, 2])
    def test_agent_reset_restores_root_perspective(
        self,
        connect_four: ConnectFour,
        n_steps: int,
        simulations: int = 20,
    ) -> None:
        """After a reset the rewards must be scored for the player to move at the game root again."""
        mcts_config = MCTSConfig(
            simulations=simulations,
            evaluation_strategy=VanillaRollout(RandomMultiAgent(np.random.default_rng(SEED))),
            selection=UcbSelection(exploration_coef=1),
        )
        agent = MCTSAgent(mcts_config)
        for _ in range(n_steps):
            agent.step(connect_four, agent.get_action(connect_four))
        assert agent.mcts is not None
        assert agent.mcts.root.depth == n_steps

        agent.reset(connect_four)
        agent.get_action(connect_four)
        assert agent.mcts is not None
        assert agent.mcts.root.depth == 0
