from __future__ import annotations

from typing import TYPE_CHECKING, Any

import torch
from torchrl.data.replay_buffers.samplers import RandomSampler

if TYPE_CHECKING:
    from torchrl.data.replay_buffers.storages import Storage

GAME_STEP = "game_step"  # the key of a transition that holds its step in its game
REFRESH_INTERVAL = 1000  # batches sampled with the same weights


class GameStepSampler(RandomSampler):  # type: ignore[misc]  # torchrl is untyped
    """Sample the steps of a game equally often, however many transitions the storage holds of each.

    Every game has a first step and few have a late one, so a uniform sample is mostly early steps. Here a transition
    weighs the inverse of the number of transitions at its step. A step that fewer than `floor` of the games reached
    weighs as if that share had reached it: the few games that last longest do not fill the batches.

    The weights are those of the storage at the last refresh. Until the next one, a transition written since then is
    sampled as the one it replaced.
    """

    def __init__(self, floor: float) -> None:
        super().__init__()
        self.floor = floor
        self._cumulative_weights: torch.Tensor
        self._batches_until_refresh = 0

    def sample(self, storage: Storage, batch_size: int) -> tuple[torch.Tensor, dict[str, Any]]:
        if self._batches_until_refresh == 0:
            game_steps = storage._storage[GAME_STEP][: len(storage)]  # noqa: SLF001  # the stored column, not a batch
            counts = torch.bincount(game_steps)
            # The most common step is one that every game reached: its count is the number of games.
            weights = 1 / counts.clamp(min=self.floor * counts.max())[game_steps]
            self._cumulative_weights = weights.double().cumsum(0)
            self._batches_until_refresh = REFRESH_INTERVAL
        self._batches_until_refresh -= 1
        draws = torch.rand(batch_size, dtype=torch.float64) * self._cumulative_weights[-1]
        index = torch.searchsorted(self._cumulative_weights, draws, right=True)
        return index.clamp(max=len(self._cumulative_weights) - 1), {}
