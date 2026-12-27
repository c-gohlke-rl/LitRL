import numpy as np

from litrl.algo.mcts.typing import AnyNode, MultiAgentMctsEnv


def expand(env: MultiAgentMctsEnv, node: AnyNode) -> None:
    legal_actions = env.observe(env.unwrapped.agent_selection)["action_mask"]
    actions = np.nonzero(legal_actions)[0]
    for action in actions:
        node.add_child(action)
