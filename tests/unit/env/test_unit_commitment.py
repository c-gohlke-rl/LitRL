import subprocess  # nosec B404  # a fresh interpreter is the only way to see what an import loads
import sys

import kaleido
import numpy as np
import numpy.typing as npt
import pytest

from litrl.env.make import make
from litrl.env.typing import GymId
from litrl.env.unit_commitment import HORIZON, MAX_OUTPUT, REWARD_SCALE, UnitCommitment
from litrl.schema.unit_commitment import LineSchema


def outputs(baseload: float, mid_merit: float, peaker: float) -> npt.NDArray[np.float32]:
    return np.array([baseload, mid_merit, peaker], dtype=np.float32)


ALL_ON = MAX_OUTPUT.astype(np.float32)
# From the baseload bus to the mid-merit bus, and from there to the peaker bus.
LINES = [LineSchema(buses=(0, 1), capacity=150), LineSchema(buses=(1, 2), capacity=50)]


@pytest.fixture()
def env() -> UnitCommitment:
    env = UnitCommitment(LINES)
    env.reset(seed=123)
    return env


def test_reward_is_minus_the_cost_of_the_hour(env: UnitCommitment) -> None:
    env.demand[0] = [300, 0, 50]
    _, reward, _, _, info = env.step(outputs(300, 0, 50))
    fuel = (500 + 20 * 300) + (100 + 80 * 50)
    assert info["cost"] == pytest.approx(fuel + 5000 + 200)  # the baseload generator and the peaker start
    assert reward == -info["cost"] / REWARD_SCALE


def test_lost_load_is_charged(env: UnitCommitment) -> None:
    env.demand[0] = [350, 0, 0]
    _, _, _, _, info = env.step(outputs(300, 0, 0))
    assert info["cost"] == pytest.approx(500 + 20 * 300 + 5000 + 1000 * 50)
    assert env.costs[0].tolist() == pytest.approx([500 + 20 * 300, 5000, 1000 * 50])  # fuel, start-up, lost load


def test_lines_carry_what_a_bus_produces_beyond_its_demand(env: UnitCommitment) -> None:
    env.demand[0] = [150, 100, 50]
    _, _, _, _, info = env.step(outputs(300, 0, 0))
    assert info["cost"] == pytest.approx(500 + 20 * 300 + 5000)  # no load is lost


def test_load_behind_a_full_line_is_lost(env: UnitCommitment) -> None:
    env.demand[0] = [0, 0, 100]
    _, _, _, _, info = env.step(outputs(300, 0, 0))
    # The line to the peaker bus carries 50 of the 100 MW demanded there.
    assert env.costs[0].tolist() == pytest.approx([500 + 20 * 300, 5000, 1000 * 50])


def test_running_generator_stays_within_its_output_range(env: UnitCommitment) -> None:
    with pytest.raises(ValueError, match="output range"):
        env.step(outputs(100, 0, 0))  # the baseload generator produces at least 150 MW


def test_minimum_up_and_down_times_are_enforced(env: UnitCommitment) -> None:
    env.step(outputs(0, 100, 0))
    with pytest.raises(ValueError, match="minimum up or down time"):
        env.step(outputs(0, 0, 0))  # started an hour ago, the mid-merit generator stays on
    for _ in range(2):
        env.step(outputs(0, 100, 0))

    env.step(outputs(0, 0, 0))
    with pytest.raises(ValueError, match="minimum up or down time"):
        env.step(outputs(0, 100, 0))  # stopped an hour ago, the mid-merit generator stays off
    _, _, _, _, info = env.step(outputs(0, 0, 50))  # the peaker may start again
    # The lines carry the peaker's 50 MW to wherever they are demanded.
    assert info["cost"] == pytest.approx(100 + 80 * 50 + 200 + 1000 * (env.demand[4].sum() - 50))


def test_episode_lasts_a_day_and_is_reproducible() -> None:
    episodes = []
    for _ in range(2):
        env = make(GymId.UNIT_COMMITMENT, val=False)
        obs, _ = env.reset(seed=7)
        observations, rewards, terminated = [obs], [], False
        while not terminated:
            obs, reward, terminated, _, _ = env.step(ALL_ON)
            assert env.observation_space.contains(obs)
            observations.append(obs)
            rewards.append(reward)
        assert len(rewards) == HORIZON
        episodes.append((np.array(observations), rewards))
    assert np.array_equal(episodes[0][0], episodes[1][0])
    assert episodes[0][1] == episodes[1][1]


def test_render_draws_the_played_hours(env: UnitCommitment) -> None:
    blank = env.render()
    env.step(ALL_ON)
    frame = env.render()
    assert frame.shape == blank.shape == (600, 800, 3)
    assert frame.dtype == np.uint8
    assert not np.array_equal(frame, blank)


def test_close_stops_the_browser_that_render_started(env: UnitCommitment) -> None:
    env.render()
    env.close()
    with pytest.warns(RuntimeWarning, match="Server already closed"):
        kaleido.stop_sync_server()
    assert env.render().shape == (600, 800, 3)  # a closed env starts a browser again when it renders
    env.close()


def test_close_without_a_render_does_not_import_kaleido() -> None:
    """Importing kaleido reads the command line of the running program."""
    code = (
        "import sys; from litrl.env.unit_commitment import UnitCommitment; "
        "env = UnitCommitment(lines=[]); env.reset(seed=0); env.close(); print('kaleido' in sys.modules)"
    )
    result = subprocess.run(  # nosec B603  # fixed command, no outside input
        [sys.executable, "-c", code], capture_output=True, text=True, check=True
    )
    assert result.stdout.strip() == "False"


def test_figure_plots_the_played_hours(env: UnitCommitment) -> None:
    env.demand[0] = [400, 200, 100]
    env.step(ALL_ON)
    traces = {trace.name: list(trace.y) for trace in env.figure().data}
    assert [traces[generator] for generator in ("Baseload", "Mid-merit", "Peaker")] == [[300], [200], [100]]
    assert traces["Fuel"] == [(500 + 20 * 300) + (300 + 35 * 200) + (100 + 80 * 100)]
    assert traces["Start-up"] == [5000 + 1500 + 200]
    assert traces["Lost load"] == pytest.approx([1000 * 100])
    assert len(traces["Demand"]) == HORIZON
