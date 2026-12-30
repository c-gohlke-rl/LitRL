"""Plan a day without a solver: each hour, take blocks of output in the order of their score until the load is met.

A generator offers its output in blocks. The first is its minimum output, and taking it switches the generator on;
the others split the range up to its maximum. Minus the score of a block is its price in the hour's merit order.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    import numpy.typing as npt

    from litrl.algo.unit_commitment.interface import UnitCommitmentInput


def block_sizes(unit_commitment_input: UnitCommitmentInput, n_blocks: int) -> npt.NDArray[np.float64]:
    """MW of each block, (generators, 1 + n_blocks): the minimum output, then `n_blocks` equal parts of the rest."""
    max_output = np.nan_to_num(unit_commitment_input.max_output)
    part = (max_output - unit_commitment_input.min_output) / n_blocks
    return np.concatenate(
        [unit_commitment_input.min_output[:, np.newaxis], np.repeat(part[:, np.newaxis], n_blocks, axis=1)],
        axis=1,
    )


def block_fill(output: npt.NDArray[np.float64], sizes: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
    """Share of each block that `output` (hours, generators) uses, (hours, generators, blocks)."""
    start = np.cumsum(sizes, axis=1) - sizes
    with np.errstate(divide="ignore", invalid="ignore"):
        fill = (output[:, :, np.newaxis] - start) / sizes
    return np.clip(np.nan_to_num(fill), 0.0, 1.0)


def fuel_cost_score(unit_commitment_input: UnitCommitmentInput, n_blocks: int) -> npt.NDArray[np.float64]:
    """Score every block of a generator by its cost per MWh at full output, the same in every hour."""
    max_output = np.nan_to_num(unit_commitment_input.max_output)
    with np.errstate(divide="ignore", invalid="ignore"):
        no_load = np.nan_to_num(unit_commitment_input.no_load_cost / max_output)
    cost = no_load + unit_commitment_input.marginal_cost
    return np.tile(-cost[np.newaxis, :, np.newaxis], (unit_commitment_input.horizon, 1, 1 + n_blocks))


def stack_blocks(
    score: npt.NDArray[np.float64],
    load: npt.NDArray[np.float64],
    sizes: npt.NDArray[np.float64],
    committed: npt.NDArray[np.bool_] | None,
) -> npt.NDArray[np.float64]:
    """Take the blocks of each hour from the highest score down until the load is met. Return the outputs in MW.

    `score` is (hours, generators, blocks) and `load` (hours,). With `committed` (hours, generators), those
    generators run at least their minimum output and the others stay off.
    """
    # A block is taken only after the blocks below it in the same generator.
    score = np.minimum.accumulate(score, axis=2)
    has_generator = sizes.sum(axis=1) > 0
    score = np.where(has_generator[np.newaxis, :, np.newaxis], score, -np.inf)
    if committed is not None:
        score = np.where(committed[:, :, np.newaxis], score, -np.inf)
        score[:, :, 0] = np.where(committed, np.inf, -np.inf)
    n_hours, n_generators, n_blocks = score.shape
    flat = score.reshape(n_hours, -1)
    # The stable sort keeps the lower block first between equal scores of a generator.
    order = np.argsort(-flat, axis=1, kind="stable")
    sorted_score = np.take_along_axis(flat, order, axis=1)
    sorted_size = sizes.ravel()[order]
    load_left = load[:, np.newaxis] - (np.cumsum(sorted_size, axis=1) - sorted_size)
    # A generator cannot run below its minimum: its first block is taken whole.
    taken = np.where(order % n_blocks == 0, sorted_size, np.clip(load_left, 0.0, sorted_size))
    taken = np.where((load_left > 0) & (sorted_score != -np.inf), taken, 0.0)
    taken = np.where(sorted_score == np.inf, sorted_size, taken)
    output = np.zeros_like(taken)
    np.put_along_axis(output, order, taken, axis=1)
    return output.reshape(n_hours, n_generators, n_blocks).sum(axis=2)


def _runs(sequence: npt.NDArray[np.bool_]) -> list[tuple[int, int, bool]]:
    """Return (start, end, state) of each run of equal values."""
    changes = np.flatnonzero(np.diff(sequence.astype(np.int64)) != 0) + 1
    edges = [0, *changes.tolist(), len(sequence)]
    return [(start, end, bool(sequence[start])) for start, end in zip(edges[:-1], edges[1:], strict=True)]


def repair_minimum_times(
    commitment: npt.NDArray[np.bool_],
    min_up: npt.NDArray[np.int64],
    min_down: npt.NDArray[np.int64],
) -> tuple[npt.NDArray[np.bool_], int]:
    """Keep a generator on through a stop that is too short, and on for its minimum up time once started.

    Every generator is off before the first hour and free to start. Also return the number of runs changed.
    """
    repaired, horizon, n_changed = commitment.copy(), len(commitment), 0
    for generator in np.flatnonzero(commitment.any(axis=0)):
        changed = True
        while changed:
            changed = False
            for start, end, is_on in _runs(repaired[:, generator]):
                if not is_on and start > 0 and end < horizon and end - start < min_down[generator]:
                    repaired[start:end, generator] = True
                elif is_on and end < horizon and end - start < min_up[generator]:
                    repaired[start : start + min_up[generator], generator] = True
                else:
                    continue
                n_changed += 1
                changed = True
                break
    return repaired, n_changed


def plan_by_merit_order(
    score: npt.NDArray[np.float64],
    unit_commitment_input: UnitCommitmentInput,
    margin: float,
) -> tuple[npt.NDArray[np.bool_], npt.NDArray[np.float64], int]:
    """Plan the day from the scores of the blocks, (hours, generators, blocks).

    The plan produces the load of the grid plus a share `margin` of it. Return the commitment, the outputs and the
    number of runs that had to be changed to respect the minimum up and down times.
    """
    sizes = block_sizes(unit_commitment_input, n_blocks=score.shape[2] - 1)
    load = unit_commitment_input.demand.reshape(unit_commitment_input.horizon, -1).sum(axis=1) * (1 + margin)
    first = stack_blocks(score, load, sizes, committed=None)
    commitment, n_changed = repair_minimum_times(
        first > 0,
        unit_commitment_input.min_up,
        unit_commitment_input.min_down,
    )
    return commitment, stack_blocks(score, load, sizes, committed=commitment), n_changed
