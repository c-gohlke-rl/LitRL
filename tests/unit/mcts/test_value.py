import pytest

from litrl.algo.mcts.value import outcome_to_value


@pytest.mark.parametrize(("outcome", "value"), [(-1, 0), (0, 0.5), (1, 1)])
def test_outcome_to_value(outcome: float, value: float) -> None:
    assert outcome_to_value(outcome) == value
