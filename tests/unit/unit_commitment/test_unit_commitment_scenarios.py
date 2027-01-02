from pathlib import Path

import numpy as np
import pytest

from litrl.common.config import get_unit_commitment_config
from litrl.env.typing import GymId
from litrl.env.unit_commitment import HORIZON, read_scenarios
from scripts.unit_commitment.scenarios import draw_demand, is_servable, write_scenarios

CONFIG = get_unit_commitment_config(GymId.UNIT_COMMITMENT)


@pytest.mark.parametrize("env_id", [GymId.UNIT_COMMITMENT, GymId.UNIT_COMMITMENT_10_BUSES])
def test_drawn_day_is_servable(env_id: GymId) -> None:
    config = get_unit_commitment_config(env_id)
    demand = draw_demand(np.random.default_rng(0), config.generators)
    assert demand.shape == (HORIZON + 1, len(config.generators))
    assert is_servable(demand, config.generators, config.lines)


def test_day_that_demands_more_than_the_lines_bring_is_not_servable() -> None:
    demand = draw_demand(np.random.default_rng(0), CONFIG.generators)
    # The peaker produces up to 100 MW and its line brings up to 50 MW.
    demand[12] = [0, 0, 151]
    assert not is_servable(demand, CONFIG.generators, CONFIG.lines)


def test_day_below_the_least_a_generator_produces_is_not_servable() -> None:
    demand = draw_demand(np.random.default_rng(0), CONFIG.generators)
    demand[12] = [10, 0, 0]  # the peaker produces at least 20 MW
    assert not is_servable(demand, CONFIG.generators, CONFIG.lines)


def test_scenarios_are_read_as_they_were_written(tmp_path: Path) -> None:
    rng = np.random.default_rng(0)
    scenarios = np.stack([draw_demand(rng, CONFIG.generators), draw_demand(rng, CONFIG.generators)])
    path = tmp_path.joinpath("scenarios.parquet")
    write_scenarios(scenarios, path)
    assert (read_scenarios(path, len(CONFIG.generators)) == scenarios).all()
