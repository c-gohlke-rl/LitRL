from __future__ import annotations

import numpy as np
import pytest
from pettingzoo.classic.connect_four_v3 import raw_env as ConnectFourRaw

from litrl.env.connect_four import N_COLUMNS, ConnectFour, ConnectFourAgentID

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


def assert_same_state(env: ConnectFour, reference: ConnectFourRaw) -> None:
    assert env.board == reference.board
    assert env.agents == reference.agents
    assert env.agent_selection == reference.agent_selection
    assert env._agent_selector == reference._agent_selector
    assert env.terminations == reference.terminations
    assert env.truncations == reference.truncations
    assert env.rewards == reference.rewards
    assert env._cumulative_rewards == reference._cumulative_rewards
    assert env.infos == reference.infos


def step_both(env: ConnectFour, reference: ConnectFourRaw, action: int | None) -> None:
    env.step(action)  # type: ignore[arg-type]  # None is the action of a player whose game is over
    reference.step(action)
    assert_same_state(env, reference)


def finished_games(actions: list[int]) -> tuple[ConnectFour, ConnectFourRaw]:
    env, reference = new_games()
    for action in actions:
        step_both(env, reference, action)
    assert all(env.terminations.values())
    return env, reference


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
            assert env.episode_steps == np.count_nonzero(env.board)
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


@pytest.mark.parametrize(
    "actions",
    [
        pytest.param([0, 1, 0, 1, 0, 1, 0], id="first player won"),
        pytest.param([0, 1, 0, 1, 0, 1, 6, 1], id="second player won"),
        pytest.param(DRAWN_GAME, id="draw"),
    ],
)
def test_steps_after_the_game_ended_are_as_in_pettingzoo(actions: list[int]) -> None:
    env, reference = finished_games(actions)
    moves = env.episode_steps

    for game in (env, reference):
        with pytest.raises(ValueError, match="the only valid action is None"):
            game.step(3)
    assert_same_state(env, reference)

    step_both(env, reference, None)
    assert len(env.agents) == 1
    step_both(env, reference, None)
    assert env.agents == []
    assert env.rewards == {}
    assert env.episode_steps == moves


def test_move_in_a_full_column_is_refused_as_in_pettingzoo() -> None:
    env, reference = new_games()
    for _ in range(6):
        step_both(env, reference, 0)

    for game in (env, reference):
        with pytest.raises(AssertionError, match="played illegal move"):
            game.step(0)
    assert_same_state(env, reference)
    assert env.episode_steps == 6

    step_both(env, reference, 1)
    assert env.episode_steps == 7


def test_move_right_of_the_board_is_refused_as_in_pettingzoo() -> None:
    env, reference = new_games()
    for game in (env, reference):
        with pytest.raises(IndexError):
            game.step(7)
    assert_same_state(env, reference)
    assert env.episode_steps == 0


@pytest.mark.parametrize("action", [-1, -N_COLUMNS])
def test_move_left_of_the_board_is_refused(action: int) -> None:
    env = ConnectFour()
    env.reset(seed=0)
    board_before = env.board.copy()

    with pytest.raises(AssertionError, match="played illegal move"):
        env.step(action)

    assert env.board == board_before
    assert env.episode_steps == 0


def test_human_render_mode_draws_after_every_move(monkeypatch: pytest.MonkeyPatch) -> None:
    env = ConnectFour()
    env.reset(seed=0)
    env.render_mode = "human"
    boards: list[list[int]] = []
    monkeypatch.setattr(env, "render", lambda: boards.append(env.board.copy()))

    env.step(3)
    env.step(3)

    assert [sum(board) for board in boards] == [1, 3]
