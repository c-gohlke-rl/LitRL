from __future__ import annotations

from typing import TYPE_CHECKING, Any, Iterator

from litrl.common.agent import Agent

if TYPE_CHECKING:
    from litrl.env.typing import MultiAgentEnv


class HardcodedRolloutAgent(Agent[Any, Any]):
    def __init__(self, actions: Iterator[int]) -> None:
        super().__init__()
        self.actions = actions

    def get_action(self, env: MultiAgentEnv[Any, Any, Any]) -> int:
        del env
        return next(self.actions)
