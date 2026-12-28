from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from litrl.algo.mcts.typing import AnyNode, MultiAgentMctsEnv


def ucb_select_and_step(env: MultiAgentMctsEnv, node: AnyNode) -> AnyNode:
    visits = node.visits
    ucb_scores = {action: edge.ucb(node.exploration_coef, parent_visits=visits) for action, edge in node.edges.items()}
    action = max(ucb_scores, key=lambda action: ucb_scores[action])
    child = node.edges[action].child
    env.step(action)
    return child


def _opponent_select_and_step(env: MultiAgentMctsEnv, node: AnyNode) -> AnyNode:
    if env.terminations[env.agent_selection] or env.truncations[env.agent_selection] or node.visits == 0:
        return node
    return ucb_select_and_step(env, node)


def select_and_step(env: MultiAgentMctsEnv, node: AnyNode) -> AnyNode:
    """Walk down from `node`, the root of the search, to a leaf."""
    return _select_and_step(env, node, root_depth=node.depth)


def _select_and_step(env: MultiAgentMctsEnv, node: AnyNode, root_depth: int) -> AnyNode:
    # stop the recursion
    if env.terminations[env.agent_selection] or env.truncations[env.agent_selection] or node.n_children == 0:
        return node

    child = ucb_select_and_step(env, node)

    if child.depth % 2 != root_depth % 2:
        child = _opponent_select_and_step(env, child)
    return _select_and_step(env, child, root_depth)
