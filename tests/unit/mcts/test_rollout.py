from types import SimpleNamespace

import pytest

from litrl.algo.mcts.rollout import VanillaRollout
from litrl.env.connect_four import ConnectFour
from tests.fixtures.algo.hardcoded import HardcodedRolloutAgent


class FinishedGame:
    """A finished game, seen by the player whose turn it would be."""

    def __init__(self, reward: float) -> None:
        self.agent_selection = "player_0"
        self.unwrapped = SimpleNamespace(agent_selection=self.agent_selection)
        self.terminations = {self.agent_selection: True}
        self.truncations = {self.agent_selection: False}
        self._cumulative_rewards = {self.agent_selection: reward}


class TestRollout:
    @pytest.mark.parametrize("connect_four", ["board34_p0"], indirect=True)
    def test_rollout_win(self, connect_four: ConnectFour) -> None:
        rollout = VanillaRollout(rollout_agent=HardcodedRolloutAgent(iter([3])))
        reward = rollout.evaluate(connect_four, as_player="player_0")
        assert reward == 1
        reward = rollout.evaluate(connect_four, as_player="player_1")
        assert reward == -1

    @pytest.mark.parametrize("connect_four", ["board34_p0"], indirect=True)
    def test_rollout_lose(self, connect_four: ConnectFour) -> None:
        rollout = VanillaRollout(rollout_agent=HardcodedRolloutAgent(iter([2, 4])))
        reward = rollout.evaluate(connect_four, as_player="player_0")
        assert reward == -1
        reward = rollout.evaluate(connect_four, as_player="player_1")
        assert reward == 1

    @pytest.mark.parametrize("as_player", ["player_0", "player_1"])
    def test_rollout_draw(self, as_player: str) -> None:
        rollout = VanillaRollout(rollout_agent=HardcodedRolloutAgent(iter([])))
        reward = rollout.evaluate(FinishedGame(reward=0), as_player=as_player)  # type: ignore[arg-type]
        assert reward == 0

    @pytest.mark.parametrize(("as_player", "expected"), [("player_0", -1), ("player_1", 1)])
    def test_rollout_finished_game(self, as_player: str, expected: float) -> None:
        rollout = VanillaRollout(rollout_agent=HardcodedRolloutAgent(iter([])))
        reward = rollout.evaluate(FinishedGame(reward=-1), as_player=as_player)  # type: ignore[arg-type]
        assert reward == expected
