from math import log, sqrt
from typing import TYPE_CHECKING

from litrl.algo.mcts.value import outcome_to_value

if TYPE_CHECKING:
    from litrl.algo.mcts.node import ChildNode
    from litrl.algo.mcts.typing import AnyNode


class Edge:
    def __init__(self, parent: "AnyNode") -> None:
        self.parent = parent
        self.visits = 0
        self.reward_sum = 0.0
        self.refuted = False  # the search found a reply that wins at once
        self.child: "ChildNode"

    def update(self, reward: float) -> None:
        """Count a visit and add its outcome, in [-1, 1] for the player choosing this edge."""
        self.visits += 1
        self.reward_sum += reward

    def ucb(self, exploration_coef: float, parent_visits: float) -> float:
        """Score this edge among those of its parent, which were visited `parent_visits` times in total."""
        if self.refuted:
            return float("-inf")
        if self.visits == 0:
            return float("inf")
        uncertainty = sqrt(log(parent_visits) / self.visits)
        return outcome_to_value(self.reward_sum / self.visits) + exploration_coef * uncertainty
