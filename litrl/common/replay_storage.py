import shutil
from pathlib import Path
from typing import Any

from tensordict import TensorDict
from torchrl.data import LazyMemmapStorage

PREVIOUS_SUFFIX = ".old"  # of the directory that keeps the saved entries while a save swaps its own in


class FilledMemmapStorage(LazyMemmapStorage):  # type: ignore[misc]  # torchrl is untyped
    """A memmap storage that saves the entries written so far, and not its whole capacity.

    Its state dict only counts them: `save_filled` writes them to memory-mapped files of their own.
    """

    def state_dict(self) -> dict[str, Any]:
        return {"initialized": self.initialized, "_len": len(self)}

    def load_state_dict(self, state_dict: dict[str, Any]) -> None:
        self._len = state_dict["_len"]

    def save_filled(self, path: Path) -> None:
        """Write the filled entries to the directory, in place of the ones it may hold.

        The directory holds the previous entries until the new ones are all written: they are written next to it and
        swapped in with two renames. A save that stops between the two leaves the previous entries in the
        directory of that suffix, from which `load_filled` takes them back.
        """
        if len(self) == 0:
            return
        incoming = path.with_name(path.name + ".tmp")
        previous = path.with_name(path.name + PREVIOUS_SUFFIX)
        for leftover in (incoming, previous):
            shutil.rmtree(leftover, ignore_errors=True)
        self._storage[: len(self)].memmap(incoming)
        if path.exists():
            path.rename(previous)
        incoming.rename(path)
        shutil.rmtree(previous, ignore_errors=True)

    def load_filled(self, path: Path) -> None:
        """Read from the directory as many entries as the loaded state dict counts."""
        if len(self) == 0:
            return
        previous = path.with_name(path.name + PREVIOUS_SUFFIX)
        if not path.exists() and previous.exists():
            previous.rename(path)
        entries = TensorDict.load_memmap(path)
        if entries.batch_size[0] != len(self):
            msg = (
                f"{path} holds {entries.batch_size[0]} entries and the checkpoint counts {len(self)}: "
                "they are not from the same save."
            )
            raise ValueError(msg)
        self.set(slice(0, len(self)), entries, set_cursor=False)
