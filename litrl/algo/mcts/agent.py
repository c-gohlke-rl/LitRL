from __future__ import annotations

from typing import TYPE_CHECKING

from loguru import logger

from litrl.algo.mcts.mcts import MCTS
from litrl.algo.mcts.typing import MultiAgentMctsEnv
from litrl.common.agent import Agent
from litrl.env.connect_four import ConnectFour

if TYPE_CHECKING:
    from litrl.algo.mcts.mcts_config import MCTSConfig
    from litrl.algo.mcts.node import Root
    from litrl.env.connect_four import FlatBoard


def _board(env: MultiAgentMctsEnv) -> FlatBoard:
    if not isinstance(env, ConnectFour):
        raise NotImplementedError
    return env.board


def _after(env: MultiAgentMctsEnv, action: int) -> MultiAgentMctsEnv:
    """Return the position `action` leads to, leaving `env` where it is."""
    env = env.copy()
    env.render_mode = None
    env.step(action)
    return env


class MCTSAgent(Agent[MultiAgentMctsEnv, int]):
    def __init__(
        self,
        cfg: MCTSConfig,
        *,
        prompt_action: bool = False,
    ) -> None:
        super().__init__()
        self._cfg = cfg
        self._prompt_action = prompt_action
        self.mcts: MCTS | None = None
        self.game_root: Root | None = None

    def get_action(self, env: MultiAgentMctsEnv) -> int:
        if self.mcts is None or _board(env) != _board(self.mcts.root.env):
            if self.mcts is not None:
                logger.warning(
                    f"The search tree is at another position than the environment (move {self.mcts.root.depth} "
                    f"and move {env.episode_steps}): searching from an empty tree",
                )
            self.mcts = MCTS(env, self._cfg)

            # keep the original root in memory in case the environment is reset. Enables reuse the computations.
            if self.mcts.root.depth == 0:
                self.game_root = self.mcts.root

        action = self.mcts.get_action()
        if self._prompt_action:
            input("Opponent's turn, press enter to continue")
        return action

    def __str__(self) -> str:
        return self.__class__.__name__ + "|" + str(self._cfg)

    def step(self, env: MultiAgentMctsEnv, action: int) -> None:
        """Play `action` on the environment and follow it in the tree."""
        env.step(action)
        self.on_step(env, action)

    def on_step(self, env: MultiAgentMctsEnv, action: int) -> None:
        """Move the root to the position after `action`, keeping the search done below it."""
        if self.mcts is None:
            return
        if action not in self.mcts.root.edges or _board(env) != _board(_after(self.mcts.root.env, action)):
            self.mcts = None  # the action was not played from the tree's position
            return
        self.mcts.root = self.mcts.root.new_root(action, env)
        if len(self.mcts.root.edges) == 0:
            # was not expanded, probably small simulation count.
            self.mcts.cfg.expansion_strategy.expand(self.mcts.root.env, self.mcts.root)

    def reset(self, env: MultiAgentMctsEnv) -> None:
        """Reset the environment and go back to the tree of the first position, keeping its search."""
        env.reset()
        if self.mcts is not None and self.game_root is not None:
            self.mcts.root = self.game_root

    def on_reset(self, env: MultiAgentMctsEnv) -> None:
        """Start the new game with an empty tree, so that every game is played at the same strength."""
        del env
        self.mcts = None
        self.game_root = None
