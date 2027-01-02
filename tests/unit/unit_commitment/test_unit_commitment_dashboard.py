from pathlib import Path

import pytest

from litrl.env.unit_commitment import COST_COMPONENTS, GENERATORS, HORIZON
from scripts.unit_commitment.dashboard import cost_figure, dispatch_figure, load_day, run_options, totals
from scripts.unit_commitment.run import log_day, play_day


def test_logged_day_is_read_back_and_drawn(tmp_path: Path) -> None:
    env = play_day(seed=7)

    run_id = log_day(env, seed=7, save_dir=tmp_path)

    assert [option["value"] for option in run_options()] == [run_id]
    day = load_day(run_id)
    assert day["outputs"] == env.outputs.tolist()
    assert day["costs"] == env.costs.tolist()
    assert day["demand"] == env.demand[:HORIZON].tolist()
    assert totals(day)["Total cost"] == f"{env.costs.sum():,.0f} $"
    dispatch = dispatch_figure(day)
    assert [trace.name for trace in dispatch.data] == [*GENERATORS, "Demand"]
    assert list(dispatch.data[0].y) == pytest.approx(env.outputs[:, 0])
    cost = cost_figure(day)
    assert [trace.name for trace in cost.data] == list(COST_COMPONENTS)
    assert sum(sum(trace.y) for trace in cost.data) == pytest.approx(env.costs.sum())
