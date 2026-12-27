from typing import Any

import torch
from tensordict import TensorDict
from torchrl.data import LazyMemmapStorage


def _filled_rows(rows: torch.Tensor) -> torch.Tensor:
    return torch.from_numpy(rows.numpy())


class FilledMemmapStorage(LazyMemmapStorage):  # type: ignore[misc]  # torchrl is untyped
    """A memmap storage whose state dict holds the entries written so far, and not its whole capacity."""

    def state_dict(self) -> dict[str, Any]:
        """Return the filled entries as tensors on the storage's own memory: save them before the next write."""
        # Through numpy, a tensor's storage is its filled rows alone: a slice would be saved with its whole file.
        filled = {} if self._storage is None else self._storage[: len(self)].apply(_filled_rows).state_dict()
        return {"_storage": filled, "initialized": self.initialized, "_len": len(self)}

    def load_state_dict(self, state_dict: dict[str, Any]) -> None:
        if state_dict["_len"] > 0:
            filled = TensorDict().load_state_dict(state_dict["_storage"], strict=False)
            self.set(slice(0, state_dict["_len"]), filled)
        self._len = state_dict["_len"]
