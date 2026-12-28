from __future__ import annotations

from copy import copy
from typing import TYPE_CHECKING, Any, List, Literal

if TYPE_CHECKING:
    from typing_extensions import Self, TypeAlias

import numpy as np
import numpy.typing as npt
from pettingzoo.classic.connect_four_v3 import raw_env as ConnectFourRaw

from litrl.env.typing import MaskedObs, MultiAgentEnv

if TYPE_CHECKING:
    from pettingzoo.utils import agent_selector

Board: TypeAlias = List[List[int]]
FlatBoard: TypeAlias = List[int]
ConnectFourActType: TypeAlias = int
ConnectFourObsShape: TypeAlias = npt.NDArray[np.int8]  # shape (7, 6)
ConnectFourMaskShape: TypeAlias = npt.NDArray[np.int8]  # shape (7,)
ConnectFourMaskedObs: TypeAlias = MaskedObs[ConnectFourObsShape, ConnectFourMaskShape]
ConnectFourAgentID: TypeAlias = Literal["player_0", "player_1"]
N_ROWS = 6
N_COLUMNS = 7
LINE_LENGTH = 4
LINE_DIRECTIONS = ((0, 1), (1, 0), (1, 1), (1, -1))  # (row, column) steps: horizontal, vertical, both diagonals


class ConnectFour(ConnectFourRaw, MultiAgentEnv[ConnectFourMaskedObs, ConnectFourActType, ConnectFourAgentID]):  # type: ignore[misc]
    """PettingZoo ConnectFour has multiple issues (reproducibility, typing) that we fix here."""

    def __init__(self, render_mode: str | None = None, screen_scaling: int = 9) -> None:
        super().__init__(render_mode=render_mode, screen_scaling=screen_scaling)
        self._agent_selector: agent_selector
        self.agent_selection: ConnectFourAgentID
        self.board: FlatBoard
        self.possible_agents: list[ConnectFourAgentID]
        self.episode_steps: int
        self._last_action: int

    @property
    def unwrapped(self) -> Self:  # type: ignore[override]
        """Wrappers override this function to return the underlying raw environment."""
        return self

    def __getstate__(self) -> dict[str, Any]:
        """Pickle and deep-copy the game at its position; PettingZoo's `EzPickle` gives a new game."""
        return self.__dict__

    def __setstate__(self, state: dict[str, Any]) -> None:
        self.__dict__.update(state)

    def observe(self, agent: ConnectFourAgentID) -> MaskedObs[ConnectFourObsShape, ConnectFourMaskShape]:
        return super().observe(agent)

    def legal_actions(self) -> list[ConnectFourActType]:
        """Return the columns that are not full, which is the action mask of `observe` without its board planes."""
        legal_moves: list[ConnectFourActType] = self._legal_moves()
        return legal_moves

    def step(self, action: int) -> None:
        """Play a move; `episode_steps` only counts moves that were put on the board."""
        game_over = self.terminations[self.agent_selection] or self.truncations[self.agent_selection]
        self._last_action = action
        super().step(action)  # raises on an illegal move
        if not game_over:
            self.episode_steps += 1

    def check_for_winner(self) -> bool:
        """Return whether the piece `step` just placed completes a line of four.

        A move can only complete a line through its own cell, so the rest of the board is not read.
        """
        board = self.board
        cell = self._last_action
        while board[cell] == 0:  # the cells are in row-major order, top row first
            cell += N_COLUMNS
        piece = board[cell]
        row, column = divmod(cell, N_COLUMNS)
        for row_step, column_step in LINE_DIRECTIONS:
            length = 1
            for direction in (1, -1):
                next_row = row + direction * row_step
                next_column = column + direction * column_step
                while (
                    0 <= next_row < N_ROWS
                    and 0 <= next_column < N_COLUMNS
                    and board[next_row * N_COLUMNS + next_column] == piece
                ):
                    length += 1
                    next_row += direction * row_step
                    next_column += direction * column_step
            if length >= LINE_LENGTH:
                return True
        return False

    def copy(self) -> ConnectFour:
        """Return an independent game at the same position; the spaces and the screen are shared."""
        new_env = object.__new__(type(self))
        new_env.__dict__.update(self.__dict__)
        new_env.board = self.board.copy()
        new_env.agents = self.agents.copy()
        new_env.rewards = self.rewards.copy()
        new_env._cumulative_rewards = self._cumulative_rewards.copy()  # noqa: SLF001
        new_env.terminations = self.terminations.copy()
        new_env.truncations = self.truncations.copy()
        new_env.infos = {agent: info.copy() for agent, info in self.infos.items()}
        new_env._agent_selector = copy(self._agent_selector)  # noqa: SLF001
        return new_env

    def reset(
        self,
        seed: int | None = None,
        options: dict[str, Any] | None = None,
    ) -> None:
        super().reset(seed=seed, options=options)
        self.episode_steps = 0
        if seed is not None:
            for agent_id in self.possible_agents:
                self.action_space(agent=agent_id).seed(seed=seed)
