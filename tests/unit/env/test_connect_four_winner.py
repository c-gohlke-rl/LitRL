from __future__ import annotations

import numpy as np
import pytest
from pettingzoo.classic.connect_four_v3 import raw_env as ConnectFourRaw

from litrl.env.connect_four import ConnectFour, ConnectFourAgentID

DRAWN_GAME = [
    *[0] * 6,
    *[1] * 6,
    *[2] * 6,
    4,
    *[3] * 6,
    *[4] * 5,
    *[5] * 6,
    *[6] * 6,
]  # every row ends as 1 1 1 2 1 1 1 or 2 2 2 1 2 2 2


def new_games() -> tuple[ConnectFour, ConnectFourRaw]:
    """Return a game and PettingZoo's own game, which scans the whole board after every move."""
    env, reference = ConnectFour(), ConnectFourRaw()
    env.reset(seed=0)
    reference.reset(seed=0)
    return env, reference


def step_both(env: ConnectFour, reference: ConnectFourRaw, action: int) -> None:
    env.step(action)
    reference.step(action)
    assert env.board == reference.board
    assert env.agent_selection == reference.agent_selection
    assert env.terminations == reference.terminations
    assert env.rewards == reference.rewards
    assert env._cumulative_rewards == reference._cumulative_rewards


def test_random_games_end_as_in_pettingzoo(n_games: int = 500) -> None:
    rng = np.random.default_rng(0)
    moves = 0
    outcomes = set()
    for _ in range(n_games):
        env, reference = new_games()
        while not env.terminations[env.agent_selection]:
            legal_actions = [column for column in range(7) if env.board[column] == 0]
            step_both(env, reference, int(rng.choice(legal_actions)))
            moves += 1
        outcomes.add(env.rewards["player_0"])
    assert moves > 10_000
    assert outcomes >= {-1, 1}  # both players win some games


@pytest.mark.parametrize(
    ("actions", "winner"),
    [
        pytest.param([0, 0, 1, 1, 2, 2, 3], "player_0", id="horizontal, left edge"),
        pytest.param([3, 3, 4, 4, 6, 6, 5], "player_0", id="horizontal, right edge, last piece inside the line"),
        pytest.param([0, 1, 0, 1, 0, 1, 0], "player_0", id="vertical, left edge"),
        pytest.param([6, 6, 6, 0, 6, 0, 6, 0, 6], "player_0", id="vertical, up to the top right corner"),
        pytest.param([0, 1, 0, 1, 0, 1, 6, 1], "player_1", id="vertical, second player"),
        pytest.param([0, 1, 1, 2, 2, 3, 2, 3, 3, 6, 3], "player_0", id="diagonal from the bottom left corner"),
        pytest.param([6, 5, 5, 4, 4, 3, 4, 3, 3, 0, 3], "player_0", id="diagonal from the bottom right corner"),
        pytest.param([0, 1, 1, 2, 2, 3, 0, 3, 3, 6, 3, 6, 2], "player_0", id="diagonal, last piece inside the line"),
        pytest.param([0, 4, 4, 5, 5, 6, 6], None, id="no line from the end of a row to the start of the next"),
        pytest.param([0, 0, 1, 1, 2, 2], None, id="three in a row"),
    ],
)
def test_line_of_four_ends_the_game(actions: list[int], winner: ConnectFourAgentID | None) -> None:
    env, reference = new_games()
    for action in actions[:-1]:
        step_both(env, reference, action)
        assert not any(env.terminations.values())
    step_both(env, reference, actions[-1])

    if winner is None:
        assert not any(env.terminations.values())
        assert env.rewards == {"player_0": 0, "player_1": 0}
    else:
        loser = "player_1" if winner == "player_0" else "player_0"
        assert all(env.terminations.values())
        assert env.rewards == {winner: 1, loser: -1}


def test_full_board_without_a_line_is_a_draw() -> None:
    env, reference = new_games()
    for action in DRAWN_GAME[:-1]:
        step_both(env, reference, action)
        assert not any(env.terminations.values())
    step_both(env, reference, DRAWN_GAME[-1])

    assert 0 not in env.board
    assert all(env.terminations.values())
    assert env.rewards == {"player_0": 0, "player_1": 0}
