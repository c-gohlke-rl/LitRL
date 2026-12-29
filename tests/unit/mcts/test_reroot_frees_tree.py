from __future__ import annotations

import gc
import weakref
from typing import TYPE_CHECKING

import numpy as np
import pytest

from litrl.algo.mcts.agent import MCTSAgent
from litrl.algo.mcts.mcts_config import MCTSConfig
from litrl.algo.mcts.rollout import VanillaRollout
from litrl.algo.mcts.selection import UcbSelection
from litrl.common.agent import RandomMultiAgent

if TYPE_CHECKING:
    from litrl.env.connect_four import ConnectFour

SIMULATIONS = 30
SEED = 123
MOVES = 3


@pytest.fixture()
def agent() -> MCTSAgent:
    rollout = VanillaRollout(RandomMultiAgent(np.random.default_rng(SEED)))
    return MCTSAgent(
        MCTSConfig(simulations=SIMULATIONS, evaluation_strategy=rollout, selection=UcbSelection(exploration_coef=1))
    )


def test_moving_the_root_frees_the_moves_not_played(agent: MCTSAgent, connect_four: ConnectFour) -> None:
    action = agent.get_action(connect_four)
    assert agent.mcts is not None
    first_root = weakref.ref(agent.mcts.root)
    not_played = [weakref.ref(child) for move, child in agent.mcts.root.children.items() if move != action]
    agent.step(connect_four, action)

    for _ in range(MOVES):
        agent.step(connect_four, agent.get_action(connect_four))
    gc.collect()

    assert first_root() is None
    assert [node() for node in not_played] == [None] * len(not_played)


def test_search_counts_no_visit_above_its_root(agent: MCTSAgent, connect_four: ConnectFour) -> None:
    action = agent.get_action(connect_four)
    assert agent.mcts is not None
    first_root = agent.mcts.root
    agent.step(connect_four, action)
    assert first_root.visits == SIMULATIONS

    for _ in range(MOVES):
        agent.step(connect_four, agent.get_action(connect_four))

    assert first_root.visits == SIMULATIONS
    assert all(edge.parent is agent.mcts.root for edge in agent.mcts.root.edges.values())


def test_game_after_a_reset_is_searched_from_an_empty_tree(agent: MCTSAgent, connect_four: ConnectFour) -> None:
    for _ in range(MOVES):
        agent.step(connect_four, agent.get_action(connect_four))

    connect_four.reset()
    agent.on_reset(connect_four)
    agent.get_action(connect_four)

    assert agent.mcts is not None
    assert agent.mcts.root.depth == 0
    assert agent.mcts.root.visits == SIMULATIONS
