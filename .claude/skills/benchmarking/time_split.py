"""Train like `python -m litrl`, then print how the wall-clock time splits over the phases of the run.

The arguments are those of `python -m litrl`; see "Check where the time goes" in SKILL.md.
"""

from __future__ import annotations

import functools
import inspect
import time
from collections import defaultdict
from typing import Any, Callable

import torch
from lightning import Trainer

from litrl.__main__ import main
from litrl.model.alphago.model import AlphaGo
from litrl.model.sac.model import Sac

PHASES: list[tuple[type, str, str]] = [
    (Trainer, "fit", "other"),
    (Sac, "train_dataloader", "warm_start"),
    (AlphaGo, "train_dataloader", "warm_start"),
    (Sac, "acquire_experience", "self_play"),
    (AlphaGo, "on_train_epoch_start", "self_play"),
    (Sac, "training_step", "training"),
    (Sac, "on_train_batch_end", "training"),
    (AlphaGo, "training_step", "training"),
    (Sac, "validation_step", "validation"),
    (AlphaGo, "validation_step", "validation"),
]

seconds: defaultdict[str, float] = defaultdict(float)
running: list[str] = []
last_switch = 0.0


def switch() -> None:
    """Give the time since the last switch to the innermost phase that is running."""
    global last_switch  # noqa: PLW0603
    # The GPU works behind the Python code: wait for it, so that its time goes to the phase that queued the work.
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    elif torch.backends.mps.is_available():
        torch.mps.synchronize()
    now = time.perf_counter()
    if running:
        seconds[running[-1]] += now - last_switch
    last_switch = now


def timed(method: Callable[..., Any], phase: str) -> Callable[..., Any]:
    def wrapper(*args: Any, **kwargs: Any) -> Any:
        switch()
        running.append(phase)
        try:
            return method(*args, **kwargs)
        finally:
            switch()
            running.pop()

    functools.update_wrapper(wrapper, method)
    # Lightning unwraps a hook only once to read its arguments, and `no_grad` already wraps `validation_step`.
    wrapper.__wrapped__ = inspect.unwrap(method)  # type: ignore[attr-defined]
    return wrapper


def report() -> None:
    epochs = sum(seconds.values()) - seconds["warm_start"]
    print(f"warm_start  {seconds['warm_start']:8.1f} s  (not in the shares)")
    for phase in ("self_play", "training", "validation", "other"):
        print(f"{phase:<11} {seconds[phase]:8.1f} s  {seconds[phase] / epochs:6.1%}")


if __name__ == "__main__":
    for owner, name, phase in PHASES:
        setattr(owner, name, timed(getattr(owner, name), phase))
    try:
        main()
    finally:
        report()
