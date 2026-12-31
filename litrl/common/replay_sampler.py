from __future__ import annotations

from typing import TYPE_CHECKING, Any

import torch
from torchrl.data.replay_buffers.samplers import RandomSampler

if TYPE_CHECKING:
    from torchrl.data.replay_buffers.storages import Storage

PRIORITY_WEIGHT = "priority_weight"  # the key of a sampled batch that holds the importance weights
MIN_ERROR = 1e-3  # added to every error, so that no transition has a priority of zero
PRIORITIES = "priorities"
MAX_PRIORITY = "max_priority"


class TdErrorSampler(RandomSampler):  # type: ignore[misc]  # torchrl is untyped
    """Sample transitions in proportion to a power of their last temporal-difference error (Schaul et al., 2016).

    A transition that was never sampled has the largest priority seen so far. The importance weights of a batch
    are relative to its largest one.
    """

    def __init__(self, max_size: int, exponent: float, weight_exponent: float) -> None:
        super().__init__()
        self.exponent = exponent
        self.weight_exponent = weight_exponent
        self._priorities = torch.ones(max_size, dtype=torch.float64)
        self._max_priority = 1.0

    def extend(self, index: torch.Tensor) -> None:
        self._priorities[index] = self._max_priority

    def add(self, index: int) -> None:
        self._priorities[index] = self._max_priority

    def sample(self, storage: Storage, batch_size: int) -> tuple[torch.Tensor, dict[str, Any]]:
        cumulative = self._priorities[: len(storage)].cumsum(0)
        draws = torch.rand(batch_size, dtype=torch.float64) * cumulative[-1]
        index = torch.searchsorted(cumulative, draws, right=True).clamp(max=len(storage) - 1)
        weights = self._priorities[index] ** -self.weight_exponent
        return index, {PRIORITY_WEIGHT: (weights / weights.max()).float()}

    def update_priority(
        self,
        index: int | torch.Tensor,
        priority: float | torch.Tensor,
        *,
        storage: Storage | None = None,  # noqa: ARG002
    ) -> None:
        """Set the priority of the transitions at `index` from their absolute temporal-difference errors."""
        priorities = (torch.as_tensor(priority, dtype=torch.float64) + MIN_ERROR) ** self.exponent
        self._priorities[index] = priorities
        self._max_priority = max(self._max_priority, float(priorities.max()))

    def state_dict(self) -> dict[str, Any]:
        return {PRIORITIES: self._priorities, MAX_PRIORITY: self._max_priority}

    def load_state_dict(self, state_dict: dict[str, Any]) -> None:
        # The checkpoint of a run that sampled uniformly holds no priorities: its transitions keep the largest one.
        if PRIORITIES in state_dict:
            self._priorities = state_dict[PRIORITIES]
            self._max_priority = state_dict[MAX_PRIORITY]
