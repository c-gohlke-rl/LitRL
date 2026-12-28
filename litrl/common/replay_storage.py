from pathlib import Path
from typing import Any

from tensordict import TensorDict
from torchrl.data import LazyMemmapStorage


class FilledMemmapStorage(LazyMemmapStorage):  # type: ignore[misc]  # torchrl is untyped
    """A memmap storage that saves the entries written so far, and not its whole capacity.

    Its state dict only counts them: `save_filled` writes them to memory-mapped files of their own.
    """

    def state_dict(self) -> dict[str, Any]:
        return {"initialized": self.initialized, "_len": len(self)}

    def load_state_dict(self, state_dict: dict[str, Any]) -> None:
        self._len = state_dict["_len"]

    def save_filled(self, path: Path) -> None:
        """Write the filled entries to the directory, over the ones it may hold."""
        if len(self) > 0:
            self._storage[: len(self)].memmap(path)

    def load_filled(self, path: Path) -> None:
        """Read from the directory as many entries as the loaded state dict counts."""
        if len(self) > 0:
            self.set(slice(0, len(self)), TensorDict.load_memmap(path), set_cursor=False)
