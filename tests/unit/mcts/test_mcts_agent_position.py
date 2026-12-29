from __future__ import annotations

import numpy as np
import pytest

from litrl import make_multiagent
from litrl.algo.mcts.agent import MCTSAgent
from litrl.algo.mcts.mcts_config import MCTSConfig
from litrl.algo.mcts.rollout import VanillaRollout
from litrl.algo.mcts.selection import UcbSelection
from litrl.common.agent import RandomMultiAgent
from litrl.env.connect_four import ConnectFour

SIMULATIONS = 50
SEED = 123
SPREAD = [0, 1, 2, 3, 4, 5]  # six moves that leave every column open
STACKED = [0, 0, 0, 0, 0, 0]  # six moves that fill column 0


@pytest.fixture()
def agent() -> MCTSAgent:
    rollout = VanillaRollout(RandomMultiAgent(np.random.default_rng(SEED)))
    return MCTSAgent(
        MCTSConfig(simulations=SIMULATIONS, evaluation_strategy=rollout, selection=UcbSelection(exploration_coef=1))
    )


def game_at(moves: list[int]) -> ConnectFour:
    env = make_multiagent()
    env.reset(seed=SEED)
    for move in moves:
        env.step(move)
    return env


def legal_moves(env: ConnectFour) -> set[int]:
    return set(np.flatnonzero(env.observe(env.agent_selection)["action_mask"]).tolist())


def assert_searches_the_position_of(agent: MCTSAgent, env: ConnectFour) -> None:
    action = agent.get_action(env)
    assert agent.mcts is not None
    root_env = agent.mcts.root.env
    assert isinstance(root_env, ConnectFour)
    assert root_env.board == env.board
    assert set(agent.mcts.root.edges) == legal_moves(env)
    assert action in legal_moves(env)


def test_new_game_at_the_same_depth_is_searched_from_its_own_position(agent: MCTSAgent) -> None:
    env = game_at(SPREAD)
    agent.get_action(env)

    env.reset()
    for move in STACKED:
        env.step(move)

    assert_searches_the_position_of(agent, env)
    assert agent.mcts is not None
    assert agent.mcts.root.visits == SIMULATIONS  # nothing left of the search of the first game


def test_move_played_in_another_game_does_not_move_the_tree(agent: MCTSAgent) -> None:
    env = game_at(SPREAD)
    agent.get_action(env)

    env.reset()
    for move in STACKED:
        env.step(move)
    agent.step(env, 1)

    assert_searches_the_position_of(agent, env)


def test_other_board_at_the_same_position_is_searched_itself(agent: MCTSAgent) -> None:
    first = game_at(SPREAD)
    agent.get_action(first)
    first.step(0)

    assert_searches_the_position_of(agent, game_at(SPREAD))


def test_tree_is_kept_while_the_agent_is_told_every_move(agent: MCTSAgent) -> None:
    env = game_at(SPREAD)
    agent.get_action(env)
    tree = agent.mcts
    assert tree is not None
    visits_below = tree.root.edges[3].visits

    agent.step(env, 3)

    assert agent.mcts is tree
    assert tree.root.visits == visits_below - 1 > 0  # the visit that created the node has no move below it
    assert_searches_the_position_of(agent, env)
    assert agent.mcts is tree
