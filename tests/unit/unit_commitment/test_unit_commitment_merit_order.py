import numpy as np
import pytest

from litrl.algo.unit_commitment.dataset import PlannedDay, random_day
from litrl.algo.unit_commitment.merit_order import (
    block_fill,
    block_sizes,
    fuel_cost_score,
    plan_by_merit_order,
    repair_minimum_times,
    stack_blocks,
)
from litrl.algo.unit_commitment.unit_commitment import UnitCommitmentMILP

N_BLOCKS = 4


def test_blocks_add_up_to_the_output() -> None:
    sizes = np.array([[50.0, 25.0, 25.0], [0.0, 0.0, 0.0]])

    fill = block_fill(np.array([[60.0, 0.0], [0.0, 0.0]]), sizes)

    # 60 MW take the minimum output and 10 of the 25 MW of the next block; the second bus has no generator.
    assert fill.tolist() == [[[1.0, 0.4, 0.0], [0.0, 0.0, 0.0]], [[0.0, 0.0, 0.0], [0.0, 0.0, 0.0]]]


def test_stack_takes_the_blocks_of_highest_score_until_the_load_is_met() -> None:
    sizes = np.array([[50.0, 50.0], [10.0, 40.0]])
    score = np.array([[[3.0, 1.0], [2.0, 0.0]]])

    output = stack_blocks(score, np.array([75.0]), sizes, committed=None)

    # 50 MW from the first generator, the 10 MW minimum of the second, then 15 of the next best block.
    assert output.tolist() == [[65.0, 10.0]]


def test_stack_runs_a_committed_generator_at_its_minimum_at_least() -> None:
    sizes = np.array([[50.0, 50.0], [10.0, 40.0]])
    score = np.array([[[3.0, 1.0], [2.0, 0.0]]])

    output = stack_blocks(score, np.array([20.0]), sizes, committed=np.array([[False, True]]))

    assert output.tolist() == [[0.0, 20.0]]


def test_repair_extends_a_short_run_and_fills_a_short_stop() -> None:
    commitment = np.array([[True, True], [False, False], [True, False], [True, False], [False, False]])

    repaired, n_changed = repair_minimum_times(commitment, min_up=np.array([1, 3]), min_down=np.array([2, 1]))

    # The first generator stops for one hour of the two it needs; the second runs one hour of the three it needs.
    assert repaired[:, 0].tolist() == [True, True, True, True, False]
    assert repaired[:, 1].tolist() == [True, True, True, False, False]
    assert n_changed == 2


def test_scores_made_from_a_plan_give_its_commitment_back() -> None:
    day = PlannedDay.plan(random_day(np.random.default_rng(0), n_buses=8), tolerance=0.01)
    sizes = block_sizes(day.unit_commitment_input, N_BLOCKS)
    used = block_fill(day.output, sizes) > 0
    # The blocks the plan uses come first, lower blocks before higher ones.
    score = np.where(used, 10.0, -10.0) - np.arange(1 + N_BLOCKS, dtype=np.float64)

    output = stack_blocks(score, day.output.sum(axis=1), sizes, committed=None)

    assert ((output > 0) == day.commitment).all()
    assert output.sum(axis=1) == pytest.approx(day.output.sum(axis=1), rel=1e-6)


def test_cost_of_the_solver_plan_is_its_objective() -> None:
    day = PlannedDay.plan(random_day(np.random.default_rng(1), n_buses=8), tolerance=0.01)

    cost = UnitCommitmentMILP.cost_of_plan(day.unit_commitment_input, day.commitment, output=None)

    assert cost == pytest.approx(day.objective_value, rel=1e-6)


def test_merit_order_on_fuel_cost_serves_the_load_at_a_higher_cost_than_the_solver() -> None:
    day = PlannedDay.plan(random_day(np.random.default_rng(2), n_buses=8), tolerance=0.01)
    unit_commitment_input = day.unit_commitment_input

    score = fuel_cost_score(unit_commitment_input, N_BLOCKS)
    commitment, output, _ = plan_by_merit_order(score, unit_commitment_input, margin=0.0)

    assert (output.sum(axis=1) >= unit_commitment_input.demand.sum(axis=1) - 1e-6).all()
    cost = UnitCommitmentMILP.cost_of_plan(unit_commitment_input, commitment, output)
    assert day.objective_value < cost < np.inf
