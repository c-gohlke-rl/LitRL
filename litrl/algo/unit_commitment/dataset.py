"""Days of demand on random grids, planned with the MILP, to learn from.

Run `python -m litrl.algo.unit_commitment.dataset --help` to label days into a folder.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import numpy.typing as npt
from loguru import logger

from litrl.algo.unit_commitment.interface import Network, UnitCommitmentInput
from litrl.algo.unit_commitment.unit_commitment import UnitCommitmentMILP
from litrl.env.unit_commitment import (
    HORIZON,
    LOST_LOAD_COST,
    MARGINAL_COST,
    MAX_OUTPUT,
    MIN_DOWN,
    MIN_OUTPUT,
    MIN_UP,
    NO_LOAD_COST,
    STARTUP_COST,
)

if TYPE_CHECKING:
    from typing_extensions import Self

MIN_GENERATOR_SHARE = 0.5  # of the buses, the fewest that have a generator
COST_SPREAD = 0.1  # how far the costs of a generator move from those of its type
MIN_LINE_CAPACITY, MAX_LINE_CAPACITY = 50.0, 200.0  # MW
MIN_DEMAND_LEVEL, MAX_DEMAND_LEVEL = 0.8, 1.15  # of the env's day, scaled to the capacity of the grid
MAX_PEAK_SHIFT = 2.0  # hours the peak moves from the env's
DEMAND_NOISE = 0.05  # how far the demand of a bus moves in an hour


def random_day(rng: np.random.Generator, n_buses: int) -> UnitCommitmentInput:
    """Draw a grid and a day of demand.

    The generators are the env's three types in turn, each with its own costs, at a random half or more of the
    buses. A ring joins every bus and as many random lines are added. The demand is the env's day, moved in level
    and in time, and split between the buses.
    """
    kind = np.arange(n_buses) % len(MIN_OUTPUT)
    n_generators = max(1, round(rng.uniform(MIN_GENERATOR_SHARE, 1.0) * n_buses))
    has_generator = np.zeros(n_buses, dtype=np.bool_)
    has_generator[rng.choice(n_buses, size=n_generators, replace=False)] = True
    cost_factor = rng.uniform(1 - COST_SPREAD, 1 + COST_SPREAD, size=(3, n_buses))

    capacity = np.zeros((n_buses, n_buses))
    ring = [(bus, (bus + 1) % n_buses) for bus in range(n_buses)]
    chords = [tuple(rng.choice(n_buses, size=2, replace=False)) for _ in range(n_buses)]
    for start, end in [*ring, *chords]:
        capacity[start, end] = capacity[end, start] = rng.uniform(MIN_LINE_CAPACITY, MAX_LINE_CAPACITY)

    hours = np.arange(HORIZON)
    peak_shift = rng.uniform(-MAX_PEAK_SHIFT, MAX_PEAK_SHIFT)
    daily_shape = 350 - 130 * np.cos(2 * np.pi * (hours - 4 - peak_shift) / 24)
    level = rng.uniform(MIN_DEMAND_LEVEL, MAX_DEMAND_LEVEL)
    total = daily_shape * level * MAX_OUTPUT[kind][has_generator].sum() / MAX_OUTPUT.sum()
    noise = rng.uniform(1 - DEMAND_NOISE, 1 + DEMAND_NOISE, size=(HORIZON, n_buses))

    return UnitCommitmentInput(
        demand=total[:, np.newaxis] * rng.dirichlet(np.ones(n_buses))[np.newaxis, :] * noise,
        hours_since_switch=-MIN_DOWN[kind],
        min_output=np.where(has_generator, MIN_OUTPUT[kind], 0.0),
        max_output=np.where(has_generator, MAX_OUTPUT[kind], np.nan),
        marginal_cost=MARGINAL_COST[kind] * cost_factor[0],
        no_load_cost=NO_LOAD_COST[kind] * cost_factor[1],
        startup_cost=STARTUP_COST[kind] * cost_factor[2],
        min_up=MIN_UP[kind],
        min_down=MIN_DOWN[kind],
        lost_load_cost=LOST_LOAD_COST,
        network=Network(capacity=capacity),
    )


# The arrays of a `UnitCommitmentInput` that a file of a planned day holds under their own name.
_INPUT_ARRAYS = (
    "demand",
    "hours_since_switch",
    "min_output",
    "max_output",
    "marginal_cost",
    "no_load_cost",
    "startup_cost",
    "min_up",
    "min_down",
)


@dataclass(frozen=True)
class PlannedDay:
    """A day on a grid and its plan."""

    unit_commitment_input: UnitCommitmentInput
    commitment: npt.NDArray[np.bool_]  # (hours, buses), whether the generator is on
    output: npt.NDArray[np.float64]  # (hours, buses), MW
    objective_value: float  # $

    @classmethod
    def plan(cls: type[Self], unit_commitment_input: UnitCommitmentInput, tolerance: float) -> Self:
        """Plan the day with the relax-and-fix solve."""
        results = UnitCommitmentMILP.optimize_relax_and_fix(unit_commitment_input, tolerance)
        return cls(unit_commitment_input, results.commitment, results.output, results.objective_value)

    def save(self, path: Path) -> None:
        network = self.unit_commitment_input.network
        if network is None:
            msg = "Only a day on a network can be saved"
            raise ValueError(msg)
        np.savez_compressed(
            path,
            capacity=network.capacity,
            lost_load_cost=self.unit_commitment_input.lost_load_cost,
            commitment=self.commitment,
            output=self.output,
            objective_value=self.objective_value,
            **{name: getattr(self.unit_commitment_input, name) for name in _INPUT_ARRAYS},
        )

    @classmethod
    def load(cls: type[Self], path: Path) -> Self:
        with np.load(path) as arrays:
            unit_commitment_input = UnitCommitmentInput(
                **{name: arrays[name] for name in _INPUT_ARRAYS},
                lost_load_cost=float(arrays["lost_load_cost"]),
                network=Network(capacity=arrays["capacity"]),
            )
            return cls(unit_commitment_input, arrays["commitment"], arrays["output"], float(arrays["objective_value"]))


def plan_days(  # noqa: PLR0913  # each argument is a choice of the dataset
    folder: Path,
    *,
    first_seed: int,
    n_days: int,
    min_buses: int,
    max_buses: int,
    tolerance: float,
) -> None:
    """Plan `n_days` random days, one per seed from `first_seed`, each into `<folder>/day_<seed>.npz`."""
    folder.mkdir(parents=True, exist_ok=True)
    for seed in range(first_seed, first_seed + n_days):
        rng = np.random.default_rng(seed)
        unit_commitment_input = random_day(rng, n_buses=int(rng.integers(min_buses, max_buses + 1)))
        PlannedDay.plan(unit_commitment_input, tolerance).save(folder / f"day_{seed}.npz")
        logger.info(f"Planned day {seed - first_seed + 1} of {n_days}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=plan_days.__doc__)
    parser.add_argument("--folder", type=Path, required=True)
    parser.add_argument("--first-seed", type=int, required=True)
    parser.add_argument("--n-days", type=int, required=True)
    parser.add_argument("--min-buses", type=int, required=True)
    parser.add_argument("--max-buses", type=int, required=True)
    parser.add_argument("--tolerance", type=float, required=True, help="of the relax-and-fix solve")
    arguments = parser.parse_args()
    plan_days(
        folder=arguments.folder,
        first_seed=arguments.first_seed,
        n_days=arguments.n_days,
        min_buses=arguments.min_buses,
        max_buses=arguments.max_buses,
        tolerance=arguments.tolerance,
    )
