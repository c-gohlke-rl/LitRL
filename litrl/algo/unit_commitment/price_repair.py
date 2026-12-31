"""Improve an on/off plan with the prices of power that its dispatch gives.

With the on/off plan fixed, each hour is a least-cost routing of power over the lines: one sparse linear program
for the day. Its dual values are the price of power at each bus and hour. `repair_by_price` first moves many
generators at once: where load is lost, the idle generators that would earn the most at those prices are switched
on; where none is lost, the runs that lose money are switched off. `search_by_price` then tries single changes.
A move is kept when the cost of the day falls.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import highspy
import numpy as np
import scipy.sparse as sp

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


class Dispatcher:
    """The dispatch of a grid kept in HiGHS: a new on/off plan only changes bounds, so its solve starts warm."""

    def __init__(self, unit_commitment_input: UnitCommitmentInput) -> None:
        network = unit_commitment_input.network
        if network is None:
            msg = "dispatch needs a network"
            raise ValueError(msg)
        self._input = unit_commitment_input
        demand = unit_commitment_input.demand
        self._n_hours, self._n_buses = demand.shape
        senders, receivers = np.nonzero(network.capacity)
        self._n_lines = len(senders)
        line = np.arange(self._n_lines)
        shape = (self._n_buses, self._n_lines)
        leaving = sp.csr_matrix((np.ones(self._n_lines), (senders, line)), shape=shape) - sp.csr_matrix(
            (np.ones(self._n_lines), (receivers, line)),
            shape=shape,
        )
        # The variables of an hour are the output per bus, the flow per direction of each line and the lost load
        # per bus, with demand - output + leaving - lost load <= 0 at each bus.
        hour = sp.hstack([-sp.identity(self._n_buses), leaving, -sp.identity(self._n_buses)], format="csr")
        matrix = sp.block_diag([hour] * self._n_hours, format="csc")
        cost = np.concatenate(
            [
                np.nan_to_num(unit_commitment_input.marginal_cost),
                np.zeros(self._n_lines),
                np.full(self._n_buses, unit_commitment_input.lost_load_cost),
            ],
        )
        upper = np.concatenate(
            [
                np.zeros((self._n_hours, self._n_buses)),
                np.tile(network.capacity[senders, receivers], (self._n_hours, 1)),
                demand,
            ],
            axis=1,
        )
        model = highspy.HighsLp()
        model.num_col_, model.num_row_ = matrix.shape[1], matrix.shape[0]
        model.col_cost_ = np.tile(cost, self._n_hours)
        model.col_lower_ = np.zeros(matrix.shape[1])
        model.col_upper_ = upper.ravel()
        model.row_lower_ = np.full(matrix.shape[0], -highspy.kHighsInf)
        model.row_upper_ = -demand.ravel()
        model.a_matrix_.format_ = highspy.MatrixFormat.kColwise
        model.a_matrix_.start_, model.a_matrix_.index_, model.a_matrix_.value_ = (
            matrix.indptr,
            matrix.indices,
            matrix.data,
        )
        self._solver = highspy.Highs()
        self._solver.setOptionValue("output_flag", False)  # noqa: FBT003
        self._solver.passModel(model)
        per_hour = 2 * self._n_buses + self._n_lines
        self._output_columns = (
            (np.arange(self._n_hours)[:, np.newaxis] * per_hour + np.arange(self._n_buses)[np.newaxis, :])
            .ravel()
            .astype(np.int32)
        )
        self.n_dispatches = 0

    def dispatch(self, commitment: npt.NDArray[np.bool_]) -> Dispatch:
        """Choose the outputs of the generators that are on and route the power."""
        is_on = commitment.astype(np.float64)
        max_output = np.nan_to_num(self._input.max_output)
        self._solver.changeColsBounds(
            len(self._output_columns),
            self._output_columns,
            (is_on * self._input.min_output[np.newaxis, :]).ravel(),
            (is_on * max_output[np.newaxis, :]).ravel(),
        )
        self._solver.run()
        self.n_dispatches += 1
        solution = self._solver.getSolution()
        values = np.asarray(solution.col_value).reshape(self._n_hours, -1)
        started = np.maximum(np.diff(is_on, axis=0, prepend=self._input.running[np.newaxis, :].astype(np.float64)), 0.0)
        fixed_cost = (is_on * np.nan_to_num(self._input.no_load_cost)[np.newaxis, :]).sum() + (
            started * np.nan_to_num(self._input.startup_cost)[np.newaxis, :]
        ).sum()
        return Dispatch(
            cost=float(self._solver.getObjectiveValue() + fixed_cost),
            output=values[:, : self._n_buses],
            lost_load=values[:, self._n_buses + self._n_lines :],
            price=-np.asarray(solution.row_dual).reshape(self._n_hours, self._n_buses),
        )


def dispatch(unit_commitment_input: UnitCommitmentInput, commitment: npt.NDArray[np.bool_]) -> Dispatch:
    """Choose the outputs of the generators that are on and route the power, for a grid with a network."""
    return Dispatcher(unit_commitment_input).dispatch(commitment)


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
    dispatcher: Dispatcher,
    commitment: npt.NDArray[np.bool_],
    *,
    max_dispatches: int,
    share_of_lost_load: float,
) -> tuple[npt.NDArray[np.bool_], Dispatch]:
    """Improve the on/off plan with moves on many generators at once. Return it and its dispatch.

    A move that switches generators on covers `share_of_lost_load` of the load lost in each hour. A move that
    switches runs off takes a quarter of the losing runs, then fewer after one is rejected. It stops at the first
    move that does not lower the cost, or after `max_dispatches`.
    """
    plan = dispatcher.dispatch(commitment)
    share_of_runs = 0.25
    for _ in range(max_dispatches - 1):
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
        candidate_plan = dispatcher.dispatch(candidate)
        if candidate_plan.cost < plan.cost:
            commitment, plan = candidate, candidate_plan
        elif is_adding or n_runs == 1:
            break
        else:
            share_of_runs /= 4
    return commitment, plan


def _single_moves(
    unit_commitment_input: UnitCommitmentInput,
    commitment: npt.NDArray[np.bool_],
    plan: Dispatch,
) -> list[tuple[float, int, int, int, bool]]:
    """($ expected, generator, start, end, new state) of the changes that pay at the plan's prices, the best first.

    A change switches a whole run off, or switches an idle generator on for the stretch that would earn the most.
    """
    profit = hourly_profit(unit_commitment_input, plan.price)
    startup_cost = np.nan_to_num(unit_commitment_input.startup_cost)
    found = []
    for generator in np.flatnonzero(~np.isnan(unit_commitment_input.max_output)):
        for start, end, is_on in runs(commitment[:, generator]):
            earned = profit[start:end, generator]
            if is_on:
                if start > 0 or not unit_commitment_input.running[generator]:
                    found.append((float(startup_cost[generator] - earned.sum()), int(generator), start, end, False))
                continue
            best, best_start, best_end, current, current_start = -np.inf, start, start, 0.0, start
            for hour, value in enumerate(earned, start=start):
                if current <= 0:
                    current, current_start = 0.0, hour
                current += value
                if current > best:
                    best, best_start, best_end = current, current_start, hour + 1
            found.append((float(best - startup_cost[generator]), int(generator), best_start, best_end, True))
    return sorted((move for move in found if move[0] > 0), reverse=True)


def search_by_price(
    unit_commitment_input: UnitCommitmentInput,
    dispatcher: Dispatcher,
    commitment: npt.NDArray[np.bool_],
    *,
    max_dispatches: int,
) -> tuple[npt.NDArray[np.bool_], Dispatch]:
    """Improve the on/off plan one change at a time until none pays. Return it and its dispatch.

    The changes that would pay at the current prices are tried from the most promising down. One that lowers the
    cost is kept and the prices are taken again; one that does not is never tried again.
    """
    plan = dispatcher.dispatch(commitment)
    rejected: set[tuple[int, int, int, bool]] = set()
    n_left = max_dispatches - 1
    improved = True
    while improved and n_left > 0:
        improved = False
        for _, generator, start, end, state in _single_moves(unit_commitment_input, commitment, plan):
            if (generator, start, end, state) in rejected or n_left == 0:
                continue
            rejected.add((generator, start, end, state))
            candidate = commitment.copy()
            candidate[start:end, generator] = state
            candidate, _ = repair_minimum_times(candidate, unit_commitment_input.min_up, unit_commitment_input.min_down)
            if np.array_equal(candidate, commitment):
                continue
            candidate_plan = dispatcher.dispatch(candidate)
            n_left -= 1
            if candidate_plan.cost < plan.cost:
                commitment, plan, improved = candidate, candidate_plan, True
                break
    return commitment, plan
