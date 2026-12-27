import numpy as np
import pytest

from litrl.algo.unit_commitment.agent import MILPAgent
from litrl.algo.unit_commitment.interface import Network, UnitCommitmentInput
from litrl.algo.unit_commitment.unit_commitment import UnitCommitmentMILP
from litrl.env.make import make
from litrl.env.typing import GymId
from litrl.env.unit_commitment import HORIZON


def two_generators(
    demand: list[float],
    hours_since_switch: list[int],
    network: Network | None = None,
) -> UnitCommitmentInput:
    """Build a cheap generator that is slow to switch and an expensive one that switches every hour."""
    return UnitCommitmentInput(
        demand=np.array(demand),
        hours_since_switch=np.array(hours_since_switch),
        min_output=np.array([50.0, 10.0]),
        max_output=np.array([100.0, 50.0]),
        marginal_cost=np.array([10.0, 50.0]),
        no_load_cost=np.array([100.0, 20.0]),
        startup_cost=np.array([1000.0, 30.0]),
        min_up=np.array([3, 1]),
        min_down=np.array([2, 1]),
        lost_load_cost=1000.0,
        network=network,
    )


def test_plan_serves_the_demand_at_the_lowest_cost() -> None:
    results = UnitCommitmentMILP.optimize(two_generators(demand=[100, 120, 30], hours_since_switch=[-2, -1]))

    # The cheap generator runs all three hours and produces at least 50 MW; the other one covers the 20 MW above
    # its capacity in the second hour.
    assert results.commitment.tolist() == [[True, False], [True, True], [True, False]]
    assert results.output == pytest.approx(np.array([[100, 0], [100, 20], [50, 0]]))
    assert results.lost_load == pytest.approx(np.zeros(3))
    assert results.costs.fuel.value == pytest.approx(np.array([[1100, 0], [1100, 1020], [600, 0]]))
    assert results.costs.startup.value == pytest.approx(np.array([[1000, 0], [0, 30], [0, 0]]))
    assert results.costs.lost_load.value == pytest.approx(np.zeros(3))
    assert results.objective_value == pytest.approx(4850)


def test_load_is_lost_when_serving_it_costs_more() -> None:
    results = UnitCommitmentMILP.optimize(two_generators(demand=[1], hours_since_switch=[-2, -1]))

    # Starting the small generator costs 30 + 20 + 50 * 10, losing 1 MW costs 1000.
    assert results.commitment.tolist() == [[True, False]] or results.commitment.tolist() == [[False, True]]
    assert results.objective_value == pytest.approx(30 + 20 + 50 * 10)

    results = UnitCommitmentMILP.optimize(two_generators(demand=[0.1], hours_since_switch=[-2, -1]))
    assert not results.commitment.any()
    assert results.lost_load == pytest.approx([0.1])
    assert results.objective_value == pytest.approx(100)


def test_generator_that_just_started_stays_on_for_its_minimum_up_time() -> None:
    results = UnitCommitmentMILP.optimize(two_generators(demand=[0, 0, 0], hours_since_switch=[1, -1]))

    # On for one hour out of three, the slow generator runs two more hours although nothing is demanded.
    assert results.commitment[:, 0].tolist() == [True, True, False]


def test_generator_that_just_stopped_stays_off_for_its_minimum_down_time() -> None:
    results = UnitCommitmentMILP.optimize(two_generators(demand=[100, 100, 100, 100], hours_since_switch=[-1, -1]))

    assert results.commitment[:, 0].tolist() == [False, True, True, True]
    assert results.commitment[0, 1]


def test_minimum_times_hold_within_the_plan() -> None:
    # Demand only in the first and last hour: the slow generator cannot stop for a single hour in between.
    results = UnitCommitmentMILP.optimize(two_generators(demand=[100, 0, 100], hours_since_switch=[3, -1]))

    assert results.commitment[:, 0].tolist() == [True, True, True]


def test_line_at_capacity_moves_production_behind_it() -> None:
    # The cheap generator at bus 0, the expensive one and the demand at bus 1, one line of 60 MW between them.
    network = Network(
        generator_bus=np.array([0, 1]),
        demand_share=np.array([0.0, 1.0]),
        line_from=np.array([0]),
        line_to=np.array([1]),
        susceptance=np.array([1.0]),
        capacity=np.array([60.0]),
    )
    results = UnitCommitmentMILP.optimize(two_generators(demand=[100], hours_since_switch=[-2, -1], network=network))

    assert results.output == pytest.approx(np.array([[60, 40]]))
    assert results.line_flow == pytest.approx(np.array([[60]]))
    assert results.lost_load == pytest.approx(np.zeros((1, 2)))
    assert results.objective_value == pytest.approx((1000 + 100 + 60 * 10) + (30 + 20 + 40 * 50))


def test_flow_splits_over_parallel_paths() -> None:
    # A triangle of equal lines, the cheap generator at bus 0, the expensive one and the demand at bus 2. A third of
    # what bus 0 sends takes the detour over bus 1, so the 40 MW of the direct line let 60 MW through.
    network = Network(
        generator_bus=np.array([0, 2]),
        demand_share=np.array([0.0, 0.0, 1.0]),
        line_from=np.array([0, 1, 0]),
        line_to=np.array([1, 2, 2]),
        susceptance=np.array([1.0, 1.0, 1.0]),
        capacity=np.array([100.0, 100.0, 40.0]),
    )
    results = UnitCommitmentMILP.optimize(two_generators(demand=[90], hours_since_switch=[-2, -1], network=network))

    assert results.output == pytest.approx(np.array([[60, 30]]))
    assert results.line_flow == pytest.approx(np.array([[20, 20, 40]]))


def test_load_behind_a_full_line_is_lost() -> None:
    # Both generators at bus 0 and the demand at bus 1: the line serves 60 MW of the 100 MW.
    network = Network(
        generator_bus=np.array([0, 0]),
        demand_share=np.array([0.0, 1.0]),
        line_from=np.array([0]),
        line_to=np.array([1]),
        susceptance=np.array([1.0]),
        capacity=np.array([60.0]),
    )
    results = UnitCommitmentMILP.optimize(two_generators(demand=[100], hours_since_switch=[-2, -1], network=network))

    assert results.lost_load == pytest.approx(np.array([[0, 40]]))
    assert results.costs.lost_load.value == pytest.approx(np.array([[0, 40_000]]))


def test_agent_plays_the_day_at_the_cost_of_its_first_plan() -> None:
    env = make(GymId.UNIT_COMMITMENT, val=False)
    env.reset(seed=7)
    planned = UnitCommitmentMILP.optimize(UnitCommitmentInput.from_env(env.unwrapped))
    agent = MILPAgent()

    costs = []
    terminated = False
    while not terminated:
        _, _, terminated, _, info = env.step(agent.get_action(env))
        costs.append(info["cost"])

    assert len(costs) == HORIZON
    assert sum(costs) == pytest.approx(planned.objective_value, rel=1e-4)
