from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from litrl.algo.mcts.agent import MCTSAgent
from litrl.algo.mcts.mcts_config import MCTSConfig
from litrl.env.make import make_multiagent
from litrl.model.alphago.agents import AlphagoEvaluator
from litrl.model.alphago.gen_dataset import step_and_record

if TYPE_CHECKING:
    import numpy as np

    from litrl.model.alphago.critic import Critic
    from litrl.model.alphago.experience import Experience


@torch.no_grad()
def self_play(critic: Critic, *, games: int, simulations: int, np_random: np.random.Generator) -> Experience:
    """Play `games` games of an MCTS against itself and record the statistics of its search on each position.

    The search evaluates its leaves with `critic`. Each move is drawn from the visits of the search with
    `np_random`, so that the games differ.
    """
    agent = MCTSAgent(MCTSConfig(simulations=simulations, evaluation_strategy=AlphagoEvaluator(critic)))
    env = make_multiagent()
    experience_list: list[Experience] = []
    for _ in range(games):
        env.reset()
        agent.on_reset(env)
        done = False
        while not done:
            obs = env.observe(env.agent_selection)
            actions = list(range(len(obs["action_mask"])))
            agent.get_action(env)
            if agent.mcts is None:
                raise ValueError
            stats = agent.mcts.root.get_stats(actions)
            action = int(np_random.choice(actions, p=stats.visit_distribution))
            experience_list.append(step_and_record(agent, env, obs, action, stats))
            done = bool(experience_list[-1].terminated.item() or experience_list[-1].truncated.item())
    experience: Experience = torch.stack(experience_list)  # type: ignore[assignment,arg-type]
    return experience
