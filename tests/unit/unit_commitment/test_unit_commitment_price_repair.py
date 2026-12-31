import numpy as np
import pytest

from litrl.algo.unit_commitment.dataset import PlannedDay, random_day
from litrl.algo.unit_commitment.merit_order import block_sizes, fuel_cost_score, repair_minimum_times, stack_blocks
from litrl.algo.unit_commitment.price_repair import dispatch, repair_by_price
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


def test_repair_brings_a_plan_that_is_short_of_generators_close_to_the_solver() -> None:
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
    cost_before = dispatch(unit_commitment_input, start).cost

    commitment, plan, n_dispatches = repair_by_price(
        unit_commitment_input,
        start,
        max_dispatches=40,
        share_of_lost_load=0.5,
    )

    assert plan.lost_load.sum() == pytest.approx(0.0, abs=1e-6)
    assert day.objective_value * (1 - 1e-6) <= plan.cost < 1.05 * day.objective_value
    assert plan.cost < cost_before
    assert 1 < n_dispatches <= 40
    assert plan.cost == pytest.approx(
        UnitCommitmentMILP.cost_of_plan(unit_commitment_input, commitment, None), rel=1e-6
    )
