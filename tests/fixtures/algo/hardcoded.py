from __future__ import annotations

from typing import TYPE_CHECKING, Any, Iterator

from litrl.algo.mcts.expansion import VanillaExpansion
from litrl.algo.mcts.select import SelectionStrategy
from litrl.common.agent import Agent

if TYPE_CHECKING:
    from litrl.algo.mcts.typing import AnyNode, MultiAgentMctsEnv
    from litrl.env.typing import MultiAgentEnv


class HardcodedRolloutAgent(Agent[Any, Any]):
    def __init__(self, actions: Iterator[int]) -> None:
        super().__init__()
        self.actions = actions

    def get_action(self, env: MultiAgentEnv[Any, Any, Any]) -> int:
        del env
        return next(self.actions)


class HardcodedSelectionStrategy(SelectionStrategy):
    def __init__(self, actions: Iterator[int]) -> None:
        self.actions = actions
        self.expansion = VanillaExpansion()

    def select_and_step(self, env: MultiAgentMctsEnv, node: AnyNode) -> AnyNode:
        try:
            while True:
                action = next(self.actions)
                env.step(action)
                node = node.children[action]
                if len(node.children) == 0:
                    self.expansion.expand(env, node)
        except StopIteration:
            pass
        return node
