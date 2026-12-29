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

    def test_puct_tries_an_edge_without_visits_first_whatever_its_prior(self, child_edge: Edge) -> None:
        child_edge.prior = 0
        assert child_edge.puct(exploration_coef=2, parent_visits=3) == float("inf")

    def test_puct_weighs_the_prior_less_with_each_visit(self, child_edge: Edge) -> None:
        child_edge.prior = 0.5
        child_edge.update(1)
        assert child_edge.puct(exploration_coef=2, parent_visits=3) == pytest.approx(1 + 2 * 0.5 * 2 / 2)
        for outcome in (1, -1, 0):
            child_edge.update(outcome)
        assert child_edge.puct(exploration_coef=2, parent_visits=8) == pytest.approx(0.625 + 2 * 0.5 * 3 / 5)

    def test_puct_never_follows_a_refuted_edge(self, child_edge: Edge) -> None:
        child_edge.prior = 1
        child_edge.refuted = True
        assert child_edge.puct(exploration_coef=2, parent_visits=3) == float("-inf")
