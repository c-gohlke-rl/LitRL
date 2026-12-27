from __future__ import annotations

from abc import ABC, abstractmethod
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from litrl.algo.mcts.node import Root
    from litrl.algo.mcts.typing import MctsActionType


class RecommendStrategy(ABC):
    @abstractmethod
    def get_action(self, node: Root) -> MctsActionType: ...


class VanillaRecommend(RecommendStrategy):
    def get_action(self, node: Root) -> MctsActionType:
        return max(node.edges, key=lambda action: node.edges[action].visits)
