import numpy as np
import pytest

from litrl.algo.unit_commitment.dataset import PlannedDay, random_day
from litrl.algo.unit_commitment.interface import Network, UnitCommitmentInput
from litrl.algo.unit_commitment.merit_order import block_sizes, fuel_cost_score, repair_minimum_times, stack_blocks
from litrl.algo.unit_commitment.price_repair import (
    Dispatcher,
    dispatch,
    handover_by_price,
    repair_by_price,
    repair_from_state,
    search_by_price,
)
from litrl.algo.unit_commitment.unit_commitment import UnitCommitmentMILP

N_BLOCKS = 4


def test_dispatch_costs_what_the_milp_gives_for_the_same_plan() -> None:
    day = PlannedDay.plan(random_day(np.random.default_rng(1), n_buses=8), tolerance=0.01)

    plan = dispatch(day.unit_commitment_input, day.commitment)

    assert plan.cost == pytest.approx(day.objective_value, rel=1e-6)
    assert plan.cost == pytest.approx(
        UnitCommitmentMILP.cost_of_plan(day.unit_commitment_input, day.commitment, plan.output),
        rel=1e-6,
    )


def test_dispatch_prices_lost_load_at_its_cost() -> None:
    unit_commitment_input = random_day(np.random.default_rng(2), n_buses=8)
    nothing_on = np.zeros(unit_commitment_input.demand.shape, dtype=np.bool_)

    plan = dispatch(unit_commitment_input, nothing_on)

    assert plan.lost_load == pytest.approx(unit_commitment_input.demand)
    assert plan.price == pytest.approx(np.full(plan.price.shape, unit_commitment_input.lost_load_cost))
    assert plan.cost == pytest.approx(unit_commitment_input.lost_load_cost * unit_commitment_input.demand.sum())


def test_a_dispatcher_gives_the_same_plan_after_other_plans() -> None:
    day = PlannedDay.plan(random_day(np.random.default_rng(4), n_buses=8), tolerance=0.01)
    dispatcher = Dispatcher(day.unit_commitment_input)

    dispatcher.dispatch(np.zeros(day.commitment.shape, dtype=np.bool_))
    dispatcher.dispatch(~day.commitment & ~np.isnan(day.unit_commitment_input.max_output)[np.newaxis, :])
    plan = dispatcher.dispatch(day.commitment)

    assert plan.cost == pytest.approx(day.objective_value, rel=1e-6)
    assert dispatcher.n_dispatches == 3


def test_a_dispatcher_solves_only_the_hours_that_change() -> None:
    unit_commitment_input = random_day(np.random.default_rng(5), n_buses=8)
    everything_on = np.tile(~np.isnan(unit_commitment_input.max_output), (unit_commitment_input.horizon, 1))
    dispatcher = Dispatcher(unit_commitment_input)
    dispatcher.dispatch(everything_on)
    one_hour_off = everything_on.copy()
    one_hour_off[3] = False

    plan = dispatcher.dispatch(one_hour_off)

    assert dispatcher.n_hours_solved == unit_commitment_input.horizon + 1
    assert plan.lost_load[3] == pytest.approx(unit_commitment_input.demand[3])
    assert plan.cost == pytest.approx(dispatch(unit_commitment_input, one_hour_off).cost, rel=1e-9)


def test_repair_then_search_bring_a_plan_that_is_short_of_generators_close_to_the_solver() -> None:
    day = PlannedDay.plan(random_day(np.random.default_rng(3), n_buses=12), tolerance=0.01)
    unit_commitment_input = day.unit_commitment_input
    # A fuel-cost merit order that stops at 90% of the load: it loses load before the repair.
    stacked = stack_blocks(
        fuel_cost_score(unit_commitment_input, N_BLOCKS),
        unit_commitment_input.demand.sum(axis=1) * 0.9,
        block_sizes(unit_commitment_input, N_BLOCKS),
        committed=None,
    )
    start, _ = repair_minimum_times(stacked > 0, unit_commitment_input.min_up, unit_commitment_input.min_down)
    dispatcher = Dispatcher(unit_commitment_input)
    cost_before = dispatcher.dispatch(start).cost

    repaired, repaired_plan = repair_by_price(
        unit_commitment_input,
        dispatcher,
        start,
        max_dispatches=40,
        share_of_lost_load=0.5,
    )
    commitment, plan = search_by_price(unit_commitment_input, dispatcher, repaired, max_dispatches=200)

    assert repaired_plan.lost_load.sum() == pytest.approx(0.0, abs=1e-6)
    assert repaired_plan.cost < cost_before
    assert plan.cost <= repaired_plan.cost
    assert day.objective_value * (1 - 1e-3) <= plan.cost < 1.02 * day.objective_value
    assert plan.cost == pytest.approx(
        UnitCommitmentMILP.cost_of_plan(unit_commitment_input, commitment, None), rel=1e-6
    )


def test_a_handover_makes_the_change_that_neither_generator_makes_alone() -> None:
    # 70 MW to serve for four hours. Each generator runs between 60 and 100 MW, so both together produce too much.
    unit_commitment_input = UnitCommitmentInput(
        demand=np.tile([[35.0, 35.0]], (4, 1)),
        hours_since_switch=np.array([-1, -1]),
        min_output=np.array([60.0, 60.0]),
        max_output=np.array([100.0, 100.0]),
        marginal_cost=np.array([20.0, 60.0]),
        no_load_cost=np.array([0.0, 0.0]),
        startup_cost=np.array([0.0, 0.0]),
        min_up=np.array([1, 1]),
        min_down=np.array([1, 1]),
        lost_load_cost=1000.0,
        network=Network(capacity=np.array([[0.0, 500.0], [500.0, 0.0]])),
    )
    costly_one_on = np.tile([[False, True]], (4, 1))
    dispatcher = Dispatcher(unit_commitment_input)

    searched, searched_plan = search_by_price(unit_commitment_input, dispatcher, costly_one_on, max_dispatches=100)
    handed, plan = handover_by_price(unit_commitment_input, dispatcher, searched, n_givers=3, max_candidates=50)

    assert searched.tolist() == costly_one_on.tolist()
    assert searched_plan.cost == pytest.approx(4 * 70 * 60)
    assert handed.tolist() == np.tile([[True, False]], (4, 1)).tolist()
    assert plan.cost == pytest.approx(4 * 70 * 20)


def test_repair_counts_the_hours_before_the_day() -> None:
    # On for 1 hour with 3 to stay on; off for 1 hour with 3 to stay off; on for long, with a stop of 2 hours at least.
    unit_commitment_input = UnitCommitmentInput(
        demand=np.zeros((6, 3)),
        hours_since_switch=np.array([1, -1, 5]),
        min_output=np.array([10.0, 10.0, 10.0]),
        max_output=np.array([50.0, 50.0, 50.0]),
        marginal_cost=np.array([20.0, 20.0, 20.0]),
        no_load_cost=np.array([0.0, 0.0, 0.0]),
        startup_cost=np.array([0.0, 0.0, 0.0]),
        min_up=np.array([3, 3, 3]),
        min_down=np.array([3, 3, 2]),
        lost_load_cost=1000.0,
        network=Network(capacity=np.zeros((3, 3))),
    )
    plan = np.array([[False, True, False]] + [[False, True, True]] * 5)

    repaired, _ = repair_from_state(plan, unit_commitment_input)

    assert repaired[:, 0].tolist() == [True, True, False, False, False, False]
    assert repaired[:, 1].tolist() == [False, False, True, True, True, True]
    assert repaired[:, 2].tolist() == [True] * 6
