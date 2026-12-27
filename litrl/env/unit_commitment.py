from __future__ import annotations

from typing import Any

import gymnasium as gym
import numpy as np
import numpy.typing as npt
from gymnasium.spaces import Box
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure

# One entry per generator: baseload, mid-merit, peaker.
MIN_OUTPUT = np.array([150.0, 80.0, 20.0])  # MW, the least a running generator produces
MAX_OUTPUT = np.array([300.0, 200.0, 100.0])  # MW
MARGINAL_COST = np.array([20.0, 35.0, 80.0])  # $/MWh
NO_LOAD_COST = np.array([500.0, 300.0, 100.0])  # $ per hour on
STARTUP_COST = np.array([5000.0, 1500.0, 200.0])  # $
MIN_UP = np.array([6, 3, 1])  # hours a generator stays on once started
MIN_DOWN = np.array([4, 2, 1])  # hours a generator stays off once stopped
N_GENERATORS = len(MIN_OUTPUT)

HORIZON = 24  # hours
LOST_LOAD_COST = 1000.0  # $/MWh of demand that is not served
REWARD_SCALE = 10_000.0  # $ per unit of reward

GENERATORS = ("Baseload", "Mid-merit", "Peaker")
COST_COMPONENTS = ("Fuel", "Start-up", "Lost load")
GENERATOR_COLORS = ("#257de0", "#f47230", "#00b894")
COST_COLORS = ("#f2a600", "#ee7fac", "#008a17")
AXIS_COLOR = "#666666"


class UnitCommitment(gym.Env[npt.NDArray[np.float32], npt.NDArray[np.float32]]):
    """Decide each hour of a day how much each of three generators produces, to serve the demand at the lowest cost.

    The action is the output of each generator in MW: zero stops the generator, an output within its range runs it.
    A generator switches on or off only after its minimum up or down time. The reward is minus the hour's cost:
    fuel, start-ups and lost load.
    """

    metadata = {"render_modes": ["rgb_array"]}  # noqa: RUF012

    def __init__(self, render_mode: str | None = None) -> None:
        self.render_mode = render_mode
        self.action_space = Box(low=0, high=MAX_OUTPUT.astype(np.float32), dtype=np.float32)
        self.observation_space = Box(low=-1, high=1, shape=(N_GENERATORS + 2,), dtype=np.float32)

    def reset(
        self,
        *,
        seed: int | None = None,
        options: dict[str, Any] | None = None,
    ) -> tuple[npt.NDArray[np.float32], dict[str, Any]]:
        super().reset(seed=seed, options=options)
        self.hour = 0
        # Hours since the generator last switched: positive while on, negative while off.
        self.hours_since_switch = -MIN_DOWN
        # One more hour than the horizon: the last observation shows the demand after the day.
        hours = np.arange(HORIZON + 1)
        daily_shape = 350 - 130 * np.cos(2 * np.pi * (hours - 4) / 24)
        self.demand = daily_shape * self.np_random.uniform(0.9, 1.15)
        self.outputs = np.zeros((HORIZON, N_GENERATORS))
        self.costs = np.zeros((HORIZON, len(COST_COMPONENTS)))
        return self._observation(), {}

    def step(
        self,
        action: npt.NDArray[np.float32],
    ) -> tuple[npt.NDArray[np.float32], float, bool, bool, dict[str, Any]]:
        output = action.astype(np.float64)
        commitment = output > 0
        if ((output != 0) & ((output < MIN_OUTPUT) | (output > MAX_OUTPUT))).any():
            msg = f"Outputs {output} leave the output range of a running generator"
            raise ValueError(msg)
        running = self.hours_since_switch > 0
        may_switch = np.abs(self.hours_since_switch) >= np.where(running, MIN_UP, MIN_DOWN)
        if ((commitment != running) & ~may_switch).any():
            msg = f"Outputs {output} break a minimum up or down time"
            raise ValueError(msg)
        self.costs[self.hour] = (
            (commitment * (NO_LOAD_COST + MARGINAL_COST * output)).sum(),
            STARTUP_COST[commitment & ~running].sum(),
            LOST_LOAD_COST * max(self.demand[self.hour] - output.sum(), 0.0),
        )
        cost = self.costs[self.hour].sum()
        self.hours_since_switch = np.where(
            commitment == running,
            self.hours_since_switch + np.sign(self.hours_since_switch),
            np.where(commitment, 1, -1),
        )
        self.outputs[self.hour] = output
        self.hour += 1
        return self._observation(), -float(cost) / REWARD_SCALE, self.hour == HORIZON, False, {"cost": float(cost)}

    def _observation(self) -> npt.NDArray[np.float32]:
        """Per generator, how far it is into its minimum up (positive) or down (negative) time, then demand and hour."""
        minimum_hours = np.where(self.hours_since_switch > 0, MIN_UP, MIN_DOWN)
        state = np.clip(self.hours_since_switch / minimum_hours, -1, 1)
        demand = self.demand[self.hour] / MAX_OUTPUT.sum()
        return np.array([*state, demand, self.hour / HORIZON], dtype=np.float32)

    def render(self) -> npt.NDArray[np.uint8]:
        """Draw the played hours: the output of each generator under the demand, and the cost by component."""
        figure = Figure(figsize=(8, 6), dpi=100, layout="constrained")
        canvas = FigureCanvasAgg(figure)
        generation, costs = figure.subplots(2, sharex=True)
        hours = np.arange(HORIZON)
        played = hours[: self.hour]

        bottom = np.zeros(self.hour)
        for generator, name in enumerate(GENERATORS):
            output = self.outputs[: self.hour, generator]
            generation.bar(
                played,
                output,
                bottom=bottom,
                width=0.8,
                color=GENERATOR_COLORS[generator],
                edgecolor="white",
                label=name,
            )
            bottom += output
        generation.step(hours, self.demand[:HORIZON], where="mid", color="#191919", linewidth=2, label="Demand")
        generation.set_ylim(0, 1.05 * MAX_OUTPUT.sum())
        generation.set_ylabel("Output (MW)")

        for component, name in enumerate(COST_COMPONENTS):
            cost = self.costs[: self.hour, component]
            costs.plot(played, cost, color=COST_COLORS[component], linewidth=2, marker="o", markersize=4, label=name)
        costs.set_ylim(bottom=0)
        costs.set_ylabel("Cost ($)")
        costs.set_xlabel("Hour")
        costs.set_xlim(-0.5, HORIZON - 0.5)
        costs.set_xticks(hours[::2])

        for axes in (generation, costs):
            axes.grid(axis="y", color="#e6e6e6", linewidth=0.8)
            axes.set_axisbelow(b=True)
            axes.spines[["top", "right"]].set_visible(b=False)
            axes.spines[["left", "bottom"]].set_color(AXIS_COLOR)
            axes.tick_params(colors=AXIS_COLOR)
            axes.xaxis.label.set_color(AXIS_COLOR)
            axes.yaxis.label.set_color(AXIS_COLOR)
            axes.legend(loc="lower left", bbox_to_anchor=(0, 1), ncols=4, frameon=False)

        canvas.draw()
        return np.asarray(canvas.buffer_rgba())[..., :3].copy()
