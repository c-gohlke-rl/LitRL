from __future__ import annotations

from typing import Any

import gymnasium as gym
import numpy as np
import numpy.typing as npt
from gymnasium.spaces import Box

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

FRAME_HEIGHT = 200
HOUR_WIDTH = 20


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
        self.hours_since_switch = np.array([MIN_UP[0], -MIN_DOWN[1], -MIN_DOWN[2]])
        # One more hour than the horizon: the last observation shows the demand after the day.
        hours = np.arange(HORIZON + 1)
        daily_shape = 350 - 130 * np.cos(2 * np.pi * (hours - 4) / 24)
        self.demand = daily_shape * self.np_random.uniform(0.9, 1.15)
        self.outputs = np.zeros((HORIZON, N_GENERATORS))
        return self._observation(), {}

    def step(
        self,
        action: npt.NDArray[np.float32],
    ) -> tuple[npt.NDArray[np.float32], float, bool, bool, dict[str, Any]]:
        output = action.astype(np.float64)
        commitment = output > 0
        if not ((output == 0) | ((output >= MIN_OUTPUT) & (output <= MAX_OUTPUT))).all():
            msg = f"Outputs {output} leave the output range of a running generator"
            raise ValueError(msg)
        running = self.hours_since_switch > 0
        may_switch = np.abs(self.hours_since_switch) >= np.where(running, MIN_UP, MIN_DOWN)
        if not ((commitment == running) | may_switch).all():
            msg = f"Outputs {output} break a minimum up or down time"
            raise ValueError(msg)
        cost = (
            (commitment * (NO_LOAD_COST + MARGINAL_COST * output)).sum()
            + STARTUP_COST[commitment & ~running].sum()
            + LOST_LOAD_COST * max(self.demand[self.hour] - output.sum(), 0.0)
        )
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
        """Draw the output of each generator as stacked grey bars, one per hour, under the demand in black."""
        frame = np.full((FRAME_HEIGHT, HORIZON * HOUR_WIDTH, 3), 255, dtype=np.uint8)
        pixels_per_mw = (FRAME_HEIGHT - 1) / MAX_OUTPUT.sum()

        def row(megawatts: float) -> int:
            return FRAME_HEIGHT - 1 - int(megawatts * pixels_per_mw)

        for hour in range(HORIZON):
            columns = slice(hour * HOUR_WIDTH + 2, (hour + 1) * HOUR_WIDTH - 2)
            stacked = np.concatenate([[0.0], np.cumsum(self.outputs[hour])])
            for generator in range(N_GENERATORS):
                frame[row(stacked[generator + 1]) : row(stacked[generator]), columns] = 60 + 60 * generator
            demand_row = row(min(self.demand[hour], MAX_OUTPUT.sum()))
            frame[demand_row : demand_row + 2, hour * HOUR_WIDTH : (hour + 1) * HOUR_WIDTH] = 0
        return frame
