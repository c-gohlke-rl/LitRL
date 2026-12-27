from __future__ import annotations

from dataclasses import dataclass

from litrl.algo.mcts.rollout import EvaluationStrategy  # noqa: TCH001


@dataclass
class MCTSConfig:
    simulations: int
    evaluation_strategy: EvaluationStrategy

    def __str__(self) -> str:
        return f"simulations={self.simulations}, evaluation_strategy={self.evaluation_strategy!s}"
