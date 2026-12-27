from typing import Any

from litrl.algo.mcts.rollout import EvaluationStrategy
from litrl.common.observation import process_obs
from litrl.env.typing import MultiAgentEnv
from litrl.model.alphago.critic import Critic


class AlphagoEvaluator(EvaluationStrategy):
    def __init__(self, critic: Critic) -> None:
        self.critic = critic

    def evaluate(self, env: MultiAgentEnv[Any, Any, Any], as_player: str) -> float:
        if env.terminations[env.agent_selection] or env.truncations[env.agent_selection]:
            reward = env._cumulative_rewards[env.agent_selection]  # noqa: SLF001
        else:
            x = process_obs(env.observe(env.agent_selection)["observation"], self.critic.device)
            reward = self.critic.forward(x).item()
        # Both the game's reward and the critic's prediction are for the player about to move.
        if env.unwrapped.agent_selection != as_player:
            reward = -reward
        return reward
