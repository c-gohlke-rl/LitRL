from pathlib import Path

import numpy as np
import pytest

from litrl.algo.unit_commitment.dataset import PlannedDay, plan_days, random_day
from litrl.env.unit_commitment import HORIZON

N_BUSES = 6


def test_random_day_has_a_connected_grid_and_demand_within_its_capacity() -> None:
    unit_commitment_input = random_day(np.random.default_rng(0), n_buses=N_BUSES)

    assert unit_commitment_input.demand.shape == (HORIZON, N_BUSES)
    assert unit_commitment_input.network is not None
    capacity = unit_commitment_input.network.capacity
    assert (capacity == capacity.T).all()
    # The ring gives every bus a line to the next one.
    assert (capacity[np.arange(N_BUSES), (np.arange(N_BUSES) + 1) % N_BUSES] > 0).all()
    assert unit_commitment_input.has_generator.sum() >= N_BUSES / 2
    assert unit_commitment_input.demand.sum(axis=1).max() < np.nansum(unit_commitment_input.max_output)


def test_planned_day_comes_back_from_its_file(tmp_path: Path) -> None:
    plan_days(tmp_path, first_seed=3, n_days=1, min_buses=N_BUSES, max_buses=N_BUSES, tolerance=0.01)

    day = PlannedDay.load(tmp_path / "day_3.npz")

    expected = random_day(np.random.default_rng(3), n_buses=N_BUSES)
    assert day.unit_commitment_input.demand == pytest.approx(expected.demand)
    assert day.commitment.shape == (HORIZON, N_BUSES)
    # A generator produces within its range while it is on and nothing while it is off.
    assert np.abs(day.output[~day.commitment]).max(initial=0) < 1e-6
    assert (day.output >= day.commitment * day.min_output - 1e-6).all()
    assert not day.commitment[:, np.isnan(day.max_output)].any()
    assert float(day.objective_value) > 0
