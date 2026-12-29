from __future__ import annotations

from typing import TYPE_CHECKING

from litrl.algo.mcts.backpropagate import backpropagate
from litrl.algo.mcts.node import ChildNode, Root
from litrl.algo.mcts.select import select_and_step

if TYPE_CHECKING:
    from litrl.algo.mcts.mcts_config import MCTSConfig
    from litrl.algo.mcts.typing import MultiAgentMctsEnv


def _mover_can_win_at_once(env: MultiAgentMctsEnv) -> bool:
    if env.terminations[env.agent_selection] or env.truncations[env.agent_selection]:
        return False
    for action in env.legal_actions():
        reply = env.copy()
        reply.step(action)
        _, reward, terminated, _, _ = reply.last()
        if terminated and reward < 0:  # the reward of the player left to move: the one who lost
            return True
    return False


class MCTS:
    def __init__(
        self,
        env: MultiAgentMctsEnv,
        cfg: MCTSConfig,
    ) -> None:
        self.cfg = cfg
        self.root = Root(env)
        cfg.selection.expand(self.root.env, self.root)

    def simulate(self) -> None:
        temp_env = self.root.env.copy()
        temp_env.render_mode = None
        node = select_and_step(temp_env, self.root, self.cfg.selection)
        # Whatever the selection looks at later, every reply to a new move is tried for a win at once.
        if isinstance(node, ChildNode) and node.n_children == 0 and _mover_can_win_at_once(temp_env):
            node.parent_edge.refuted = True
        self.cfg.selection.expand(temp_env, node)
        reward = self.cfg.evaluation_strategy.evaluate(
            temp_env,
            self.root.env.unwrapped.agent_selection,
        )
        backpropagate(node, reward, self.root.depth)

    def get_action(self) -> int:
        for _ in range(self.cfg.simulations):
            self.simulate()

        edges = self.root.edges
        return max(edges, key=lambda action: (not edges[action].refuted, edges[action].visits))
