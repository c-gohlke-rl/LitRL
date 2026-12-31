"""Improve an on/off plan with the prices of power that its dispatch gives.

With the on/off plan fixed, each hour is a least-cost routing of power over the lines: one sparse linear program
for the day. Its dual values are the price of power at each bus and hour. Where load is lost, the idle generators
that would earn the most at those prices are switched on; where none is lost, the runs that lose money are
switched off. A move is kept when the cost of the day falls.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
import scipy.sparse as sp
from scipy.optimize import linprog

from litrl.algo.unit_commitment.merit_order import repair_minimum_times, runs

if TYPE_CHECKING:
    import numpy.typing as npt

    from litrl.algo.unit_commitment.interface import UnitCommitmentInput

_NO_LOST_LOAD = 1e-6  # MW


@dataclass(frozen=True)
class Dispatch:
    """The cheapest way to run an on/off plan."""

    cost: float  # $ of the day: fuel, startups and lost load
    output: npt.NDArray[np.float64]  # MW, (hours, generators)
    lost_load: npt.NDArray[np.float64]  # MW, (hours, buses)
    price: npt.NDArray[np.float64]  # $/MWh of one more MW of demand, (hours, buses)


def dispatch(unit_commitment_input: UnitCommitmentInput, commitment: npt.NDArray[np.bool_]) -> Dispatch:
    """Choose the outputs of the generators that are on and route the power, for a grid with a network."""
    network = unit_commitment_input.network
    if network is None:
        msg = "dispatch needs a network"
        raise ValueError(msg)
    demand = unit_commitment_input.demand
    n_hours, n_buses = demand.shape
    senders, receivers = np.nonzero(network.capacity)
    n_lines = len(senders)
    line = np.arange(n_lines)
    leaving = sp.csr_matrix((np.ones(n_lines), (senders, line)), shape=(n_buses, n_lines)) - sp.csr_matrix(
        (np.ones(n_lines), (receivers, line)),
        shape=(n_buses, n_lines),
    )
    # The variables of an hour are the output per bus, the flow per direction of each line and the lost load per
    # bus, with demand - output + leaving - lost load <= 0 at each bus.
    hour = sp.hstack([-sp.identity(n_buses), leaving, -sp.identity(n_buses)], format="csr")
    is_on = commitment.astype(np.float64)
    max_output = np.nan_to_num(unit_commitment_input.max_output)
    cost = np.concatenate(
        [
            np.nan_to_num(unit_commitment_input.marginal_cost),
            np.zeros(n_lines),
            np.full(n_buses, unit_commitment_input.lost_load_cost),
        ],
    )
    lower = np.concatenate(
        [is_on * unit_commitment_input.min_output[np.newaxis, :], np.zeros((n_hours, n_lines + n_buses))],
        axis=1,
    )
    upper = np.concatenate(
        [is_on * max_output[np.newaxis, :], np.tile(network.capacity[senders, receivers], (n_hours, 1)), demand],
        axis=1,
    )
    result = linprog(
        np.tile(cost, n_hours),
        A_ub=sp.block_diag([hour] * n_hours, format="csr"),
        b_ub=-demand.ravel(),
        bounds=np.stack([lower.ravel(), upper.ravel()], axis=1),
        method="highs",
    )
    started = np.maximum(
        np.diff(is_on, axis=0, prepend=unit_commitment_input.running[np.newaxis, :].astype(np.float64)),
        0.0,
    )
    fixed_cost = (is_on * np.nan_to_num(unit_commitment_input.no_load_cost)[np.newaxis, :]).sum() + (
        started * np.nan_to_num(unit_commitment_input.startup_cost)[np.newaxis, :]
    ).sum()
    solution = result.x.reshape(n_hours, -1)
    return Dispatch(
        cost=float(result.fun + fixed_cost),
        output=solution[:, :n_buses],
        lost_load=solution[:, n_buses + n_lines :],
        price=-result.ineqlin.marginals.reshape(n_hours, n_buses),
    )


def hourly_profit(
    unit_commitment_input: UnitCommitmentInput,
    price: npt.NDArray[np.float64],
) -> npt.NDArray[np.float64]:
    """$ each generator would earn per hour at these prices if it ran, (hours, generators); -inf without one."""
    max_output = np.nan_to_num(unit_commitment_input.max_output)
    spread = price - np.nan_to_num(unit_commitment_input.marginal_cost)[np.newaxis, :]
    profit = (
        np.maximum(spread, 0.0) * (max_output - unit_commitment_input.min_output)[np.newaxis, :]
        + spread * unit_commitment_input.min_output[np.newaxis, :]
        - np.nan_to_num(unit_commitment_input.no_load_cost)[np.newaxis, :]
    )
    return np.where(np.isnan(unit_commitment_input.max_output)[np.newaxis, :], -np.inf, profit)


def _switch_on(
    unit_commitment_input: UnitCommitmentInput,
    commitment: npt.NDArray[np.bool_],
    plan: Dispatch,
    share_of_lost_load: float,
) -> npt.NDArray[np.bool_]:
    """In each hour that loses load, switch on the idle generators that would earn the most."""
    candidate = commitment.copy()
    profit = hourly_profit(unit_commitment_input, plan.price)
    max_output = np.nan_to_num(unit_commitment_input.max_output)
    for hour in np.flatnonzero(plan.lost_load.sum(axis=1) > _NO_LOST_LOAD):
        idle = np.where(candidate[hour], -np.inf, profit[hour])
        order = np.argsort(-idle)
        order = order[np.isfinite(idle[order])]
        covered_before = np.cumsum(max_output[order]) - max_output[order]
        candidate[hour, order[covered_before < share_of_lost_load * plan.lost_load[hour].sum()]] = True
    return candidate


def _losing_runs(
    unit_commitment_input: UnitCommitmentInput,
    commitment: npt.NDArray[np.bool_],
    plan: Dispatch,
) -> list[tuple[float, int, int, int]]:
    """($ earned, generator, start, end) of each run that loses money at the plan's prices, the worst first."""
    profit = hourly_profit(unit_commitment_input, plan.price)
    startup_cost = np.nan_to_num(unit_commitment_input.startup_cost)
    losing = []
    for generator in np.flatnonzero(commitment.any(axis=0)):
        for start, end, is_on in runs(commitment[:, generator]):
            if not is_on or (start == 0 and unit_commitment_input.running[generator]):
                continue
            earned = float(profit[start:end, generator].sum() - startup_cost[generator])
            if earned < 0:
                losing.append((earned, int(generator), start, end))
    return sorted(losing)


def repair_by_price(
    unit_commitment_input: UnitCommitmentInput,
    commitment: npt.NDArray[np.bool_],
    *,
    max_dispatches: int,
    share_of_lost_load: float,
) -> tuple[npt.NDArray[np.bool_], Dispatch, int]:
    """Improve the on/off plan until no move lowers the cost. Return it, its dispatch and the number of dispatches.

    A move that switches generators on covers `share_of_lost_load` of the load lost in each hour. A move that
    switches runs off takes a quarter of the losing runs, then fewer after one is rejected.
    """
    plan = dispatch(unit_commitment_input, commitment)
    n_dispatches = 1
    share_of_runs = 0.25
    while n_dispatches < max_dispatches:
        is_adding = plan.lost_load.sum() > _NO_LOST_LOAD
        n_runs = 0
        if is_adding:
            candidate = _switch_on(unit_commitment_input, commitment, plan, share_of_lost_load)
        else:
            losing = _losing_runs(unit_commitment_input, commitment, plan)
            if len(losing) == 0:
                break
            n_runs = max(1, int(len(losing) * share_of_runs))
            candidate = commitment.copy()
            for _, generator, start, end in losing[:n_runs]:
                candidate[start:end, generator] = False
        candidate, _ = repair_minimum_times(candidate, unit_commitment_input.min_up, unit_commitment_input.min_down)
        if np.array_equal(candidate, commitment):
            break
        candidate_plan = dispatch(unit_commitment_input, candidate)
        n_dispatches += 1
        if candidate_plan.cost < plan.cost:
            commitment, plan = candidate, candidate_plan
        elif is_adding or n_runs == 1:
            break
        else:
            share_of_runs /= 4
    return commitment, plan, n_dispatches
