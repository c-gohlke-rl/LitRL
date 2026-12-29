from litrl.algo.mcts.edge import Edge
from litrl.algo.mcts.node import ChildNode, Node
from litrl.algo.mcts.select import select_and_step
from litrl.algo.mcts.selection import UcbSelection
from litrl.env.connect_four import ConnectFour


class TestSelect:
    def test_select_unexplored(
        self,
        connect_four: ConnectFour,
        unexplored_node_4: Node[Edge],
    ) -> None:
        child = select_and_step(env=connect_four, node=unexplored_node_4, selection=UcbSelection(exploration_coef=1))
        assert isinstance(child, ChildNode)
        assert child.parent_edge.visits == 0

    def test_select_best(
        self,
        connect_four: ConnectFour,
        best_node_4: Node[Edge],
    ) -> None:
        child = select_and_step(env=connect_four, node=best_node_4, selection=UcbSelection(exploration_coef=1))
        assert isinstance(child, ChildNode)
        assert child.parent_edge.reward_sum == 50
