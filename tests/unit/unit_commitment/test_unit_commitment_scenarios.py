from pathlib import Path

import numpy as np

from litrl.common.config import get_unit_commitment_config
from litrl.env.unit_commitment import HORIZON, MAX_OUTPUT, read_scenarios
from scripts.unit_commitment.scenarios import draw_demand, is_servable, write_scenarios


def test_drawn_day_is_servable() -> None:
    demand = draw_demand(np.random.default_rng(0))
    assert demand.shape == (HORIZON + 1, len(MAX_OUTPUT))
    assert is_servable(demand, get_unit_commitment_config().lines)


def test_day_that_demands_more_than_the_lines_bring_is_not_servable() -> None:
    demand = draw_demand(np.random.default_rng(0))
    # The peaker produces up to 100 MW and its line brings up to 50 MW.
    demand[12] = [0, 0, 151]
    assert not is_servable(demand, get_unit_commitment_config().lines)


def test_day_below_the_least_a_generator_produces_is_not_servable() -> None:
    demand = draw_demand(np.random.default_rng(0))
    demand[12] = [10, 0, 0]  # the peaker produces at least 20 MW
    assert not is_servable(demand, get_unit_commitment_config().lines)


def test_scenarios_are_read_as_they_were_written(tmp_path: Path) -> None:
    rng = np.random.default_rng(0)
    scenarios = np.stack([draw_demand(rng), draw_demand(rng)])
    path = tmp_path.joinpath("scenarios.parquet")
    write_scenarios(scenarios, path)
    assert (read_scenarios(path) == scenarios).all()
