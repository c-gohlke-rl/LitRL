from __future__ import annotations

from typing import TYPE_CHECKING, Generator

import pytest
from src import app as backend

from litrl.algo.mcts.agent import MCTSAgent

if TYPE_CHECKING:
    from fastapi.testclient import TestClient

GAME = {"X-Game-Id": "alice"}
DRAW = [5, 5, 5, 0, 5, 4, 4, 6, 6, 3, 5, 1, 3, 5, 2, 1, 2, 3, 0, 4, 1]
DRAW += [4, 3, 0, 2, 2, 2, 1, 0, 0, 0, 2, 1, 6, 1, 3, 4, 4, 3, 6, 6, 6]
ENDINGS = {
    "visitor wins": ([0, 1, 0, 1, 0, 1, 0], 1),
    "bot wins": ([6, 0, 5, 0, 6, 0, 5, 0], -1),
    "draw": (DRAW, 0),
}


@pytest.fixture(autouse=True)
def _no_games() -> Generator[None, None, None]:
    backend._games.clear()
    yield
    backend._games.clear()


@pytest.fixture(params=list(ENDINGS))
def finished(request: pytest.FixtureRequest, client: TestClient) -> list[list[list[int]]]:
    """Play a game to its end, the visitor through the API and the bot's replies on the game, and return the board."""
    moves, outcome = ENDINGS[request.param]
    for visitor_move, bot_move in zip(moves[::2], moves[1::2] + [None], strict=False):
        assert client.post("/connect_four/play", params={"action": visitor_move}, headers=GAME).status_code == 200
        if bot_move is not None:
            backend._games["alice"].step(bot_move)
    observed = client.get("/connect_four/observe", headers=GAME).json()
    assert observed["outcome"] == outcome
    assert observed["turn"] is None
    grid: list[list[list[int]]] = observed["grid"]
    return grid


@pytest.mark.parametrize("action", range(7))
def test_visitor_cannot_move_once_the_game_is_over(
    client: TestClient,
    finished: list[list[list[int]]],
    action: int,
) -> None:
    refused = client.post("/connect_four/play", params={"action": action}, headers=GAME)
    assert refused.status_code == 409
    assert refused.json() == {"detail": "the game is over"}
    assert client.get("/connect_four/observe", headers=GAME).json()["grid"] == finished


@pytest.mark.parametrize("agent_type", ["mcts", "random"])
def test_bot_cannot_move_once_the_game_is_over(
    client: TestClient,
    finished: list[list[list[int]]],
    agent_type: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    searches: list[object] = []
    monkeypatch.setattr(MCTSAgent, "get_action", lambda _, env: searches.append(env))
    cpu_config = {"agent_type": agent_type, "simulations": 5000}
    refused = client.post("/connect_four/bot_play", json=cpu_config, headers=GAME)
    assert refused.status_code == 409
    assert refused.json() == {"detail": "the game is over"}
    assert searches == []
    assert client.get("/connect_four/observe", headers=GAME).json()["grid"] == finished
