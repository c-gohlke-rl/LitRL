import pytest

from litrl.algo.mcts.edge import Edge


class TestEdge:
    def test_update(self, child_edge: Edge) -> None:
        assert child_edge.visits == 0
        child_edge.update(reward=1)
        assert child_edge.visits == 1
        assert child_edge.reward_sum == 1

    def test_ucb_converts_stored_outcomes(self, child_edge: Edge) -> None:
        assert child_edge.ucb(exploration_coef=0, parent_visits=0) == float("inf")
        for outcome in (1, 1, -1, 0):
            child_edge.update(outcome)
        assert child_edge.reward_sum == 1
        assert child_edge.ucb(exploration_coef=0, parent_visits=4) == pytest.approx(0.625)
