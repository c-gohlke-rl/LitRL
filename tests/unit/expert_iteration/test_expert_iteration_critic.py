import pytest
import torch

from litrl.algo.mcts.mcts import MCTS
from litrl.algo.mcts.mcts_config import MCTSConfig
from litrl.algo.mcts.selection import UcbSelection
from litrl.env.connect_four import ConnectFour
from litrl.model.expert_iteration.agents import ExpertIterationEvaluator
from litrl.model.expert_iteration.critic import Critic

OBS_SIZE = 6 * 7 * 2
MOVER_VALUE = 0.6


class ConstantCritic(Critic):
    """A critic that gives every position the same value for the player about to move."""

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        del x
        return torch.tensor([MOVER_VALUE])


class PositionCritic(Critic):
    """A critic whose value depends on the position and is exact in floating point."""

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        weights = torch.arange(x.shape[1]) / 64
        return torch.remainder((x * weights).sum(dim=1), 2) - 1


def test_critic_predicts_outcomes_between_loss_and_win() -> None:
    torch.manual_seed(0)
    critic = Critic(obs_shape=OBS_SIZE, hidden_size=8)
    with torch.no_grad():
        for parameter in critic.parameters():
            parameter.mul_(100)  # saturate the network in both directions
    values = critic(torch.randn(256, OBS_SIZE))
    assert values.min() >= -1
    assert values.max() <= 1
    assert values.min() < -0.9
    assert values.max() > 0.9


class TestExpertIterationEvaluator:
    def test_ongoing_game_is_valued_from_the_requested_player(self, connect_four: ConnectFour) -> None:
        evaluator = ExpertIterationEvaluator(ConstantCritic(obs_shape=OBS_SIZE, hidden_size=8))
        mover = connect_four.agent_selection
        other = next(agent for agent in connect_four.agents if agent != mover)
        assert evaluator.evaluate(connect_four, as_player=mover) == pytest.approx(MOVER_VALUE)
        assert evaluator.evaluate(connect_four, as_player=other) == pytest.approx(-MOVER_VALUE)

    @pytest.mark.parametrize("connect_four", ["board34_p0"], indirect=True)
    def test_finished_game_is_scored_by_its_outcome(self, connect_four: ConnectFour) -> None:
        evaluator = ExpertIterationEvaluator(ConstantCritic(obs_shape=OBS_SIZE, hidden_size=8))
        connect_four.step(3)  # player_0 wins
        assert evaluator.evaluate(connect_four, as_player="player_0") == 1
        assert evaluator.evaluate(connect_four, as_player="player_1") == -1

    def test_seeded_search(self, connect_four: ConnectFour) -> None:
        evaluator = ExpertIterationEvaluator(PositionCritic(obs_shape=OBS_SIZE, hidden_size=8))
        mcts = MCTS(
            connect_four,
            MCTSConfig(simulations=200, evaluation_strategy=evaluator, selection=UcbSelection(exploration_coef=1)),
        )
        assert mcts.get_action() == 0
        assert [edge.visits for edge in mcts.root.edges.values()] == [36, 32, 31, 27, 25, 25, 24]
        assert [edge.reward_sum for edge in mcts.root.edges.values()] == [
            -13.75,
            -13.84375,
            -13.8125,
            -13.5625,
            -13.21875,
            -13.53125,
            -13.1875,
        ]
