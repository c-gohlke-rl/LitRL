from typing import Any

from tensordict import TensorDict
from torchrl.data import LazyMemmapStorage


class FilledMemmapStorage(LazyMemmapStorage):  # type: ignore[misc]  # torchrl is untyped
    """A memmap storage whose state dict holds the entries written so far, and not its whole capacity."""

    def state_dict(self) -> dict[str, Any]:
        # Cloned: saving a slice of a memory-mapped tensor writes the whole file it is a view of.
        filled = {} if self._storage is None else self._storage[: len(self)].clone().state_dict()
        return {"_storage": filled, "initialized": self.initialized, "_len": len(self)}

    def load_state_dict(self, state_dict: dict[str, Any]) -> None:
        if state_dict["_len"] > 0:
            filled = TensorDict().load_state_dict(state_dict["_storage"], strict=False)
            self.set(slice(0, state_dict["_len"]), filled)
        self._len = state_dict["_len"]
