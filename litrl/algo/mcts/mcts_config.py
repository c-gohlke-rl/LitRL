from __future__ import annotations

from dataclasses import dataclass, field

from litrl.algo.mcts.rollout import EvaluationStrategy  # noqa: TCH001
from litrl.algo.mcts.select import SelectionStrategy, VanillaSelection


@dataclass
class MCTSConfig:
    simulations: int
    evaluation_strategy: EvaluationStrategy
    selection_strategy: SelectionStrategy = field(default_factory=VanillaSelection)

    def __str__(self) -> str:
        return f"simulations={self.simulations}, evaluation_strategy={self.evaluation_strategy!s}"
