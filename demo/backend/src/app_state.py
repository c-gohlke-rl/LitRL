from __future__ import annotations

from functools import cache
from threading import Lock
from typing import TYPE_CHECKING, Any

import torch
from loguru import logger

if TYPE_CHECKING:
    import numpy as np

    from litrl.env.connect_four import ConnectFour, ConnectFourAgentID
    from litrl.model.sac.model import Actor

from litrl import make_multiagent
from litrl.algo.mcts.agent import MCTSAgent
from litrl.algo.mcts.mcts_config import MCTSConfig
from litrl.algo.mcts.rollout import VanillaRollout
from litrl.algo.mcts.selection import PuctSelection, UcbSelection
from litrl.common.agent import Agent, RandomMultiAgent
from litrl.common.load import best_run_id, load
from litrl.env.typing import PettingZooId
from litrl.model.expert_iteration.agents import ActorPrior, ExpertIterationEvaluator
from litrl.model.expert_iteration.model import ExpertIteration
from litrl.model.sac.agents import SacDeterministicAgent, SacStochasticAgent
from litrl.model.typing import ModelId
from src.typing import AgentType, CpuConfig, GridResponseType, Player, RolloutPolicy

DEFAULT_SIMULATIONS = 50
EXPLORATION_COEF = 1.0  # weight of the visit counts against the mean outcomes in the bot's search


@cache
def best_sac_actor() -> Actor:
    """Load the best published Connect Four policy once; every game shares it, as it keeps no state between moves."""
    model = load(PettingZooId.CONNECT_FOUR, ModelId.MASAC, best_run_id(PettingZooId.CONNECT_FOUR, ModelId.MASAC))
    actor: Actor = model.actor
    return actor


@cache
def best_expert_iteration() -> ExpertIteration:
    """Load the best published Expert Iteration run once; every game's search shares its networks."""
    model = load(
        PettingZooId.CONNECT_FOUR,
        ModelId.EXPERT_ITERATION,
        best_run_id(PettingZooId.CONNECT_FOUR, ModelId.EXPERT_ITERATION),
    )
    if not isinstance(model, ExpertIteration):
        raise TypeError(type(model))
    return model


class AppState:
    """One visitor's game: its board, its opponent and the opponent's settings."""

    env: ConnectFour
    cpu_config: CpuConfig
    agent: Agent[Any, int] | Agent[Any, np.int64]

    def __init__(self, np_random: np.random.Generator) -> None:
        self.np_random = np_random  # the bot's random rollouts and random moves draw from it
        self.torch_random = torch.Generator().manual_seed(int(np_random.integers(2**63)))  # as do its SAC rollouts
        self.env = make_multiagent(render_mode="rgb_array")
        self.env.reset(seed=123)
        self.lock = Lock()  # held while a move or a restart changes the game
        self.human: ConnectFourAgentID = "player_0"  # the visitor opens every game, the bot replies

        self.cpu_config: CpuConfig = CpuConfig(agent_type=AgentType.MCTS, simulations=500)
        self.agent = self.create_mcts_agent(self.cpu_config)

    def set_config(self, cpu_config: CpuConfig) -> None:
        logger.info(f"new cpu_config: {cpu_config}")
        if cpu_config != self.cpu_config:
            self.set_agent(cpu_config)
            self.cpu_config = cpu_config
        else:
            logger.info("cpu_config unchanged")

    def create_rollout(self, rollout_policy: RolloutPolicy | None) -> Agent[Any, Any]:
        if rollout_policy == RolloutPolicy.SAC:
            # Sampled moves: the search averages many rollouts of a position, and greedy ones are all the same game.
            return SacStochasticAgent(best_sac_actor(), self.torch_random)
        return RandomMultiAgent(self.np_random)

    def create_mcts_agent(self, cpu_config: CpuConfig) -> MCTSAgent:
        mcts_config = MCTSConfig(
            simulations=cpu_config.simulations or DEFAULT_SIMULATIONS,
            evaluation_strategy=VanillaRollout(rollout_agent=self.create_rollout(cpu_config.rollout_policy)),
            selection=UcbSelection(exploration_coef=EXPLORATION_COEF),
        )
        logger.debug("new MCTSAgent")
        return MCTSAgent(cfg=mcts_config)

    def set_agent(self, cpu_config: CpuConfig) -> None:
        if cpu_config.agent_type == AgentType.MCTS:
            if (
                isinstance(self.agent, MCTSAgent)
                and self.agent.mcts is not None
                and self.cpu_config.rollout_policy == cpu_config.rollout_policy
            ):
                # same rollout policy: keep the search tree, only the budget changes
                self.agent.mcts.cfg.simulations = cpu_config.simulations or DEFAULT_SIMULATIONS
            else:
                self.agent = self.create_mcts_agent(cpu_config)
        elif cpu_config.agent_type == AgentType.RANDOM:
            self.agent = RandomMultiAgent(self.np_random)
        elif cpu_config.agent_type == AgentType.SAC:
            self.agent = SacDeterministicAgent(best_sac_actor())
        elif cpu_config.agent_type == AgentType.EXPERT_ITERATION:
            model = best_expert_iteration()
            # The search the model was trained with: the actor says which moves to try, the critic rates the positions.
            selection = PuctSelection(
                ActorPrior(model.actor, temperature=model.cfg.self_play_prior_temperature),
                exploration_coef=model.cfg.self_play_exploration,
            )
            self.agent = MCTSAgent(
                MCTSConfig(
                    simulations=cpu_config.simulations or DEFAULT_SIMULATIONS,
                    evaluation_strategy=ExpertIterationEvaluator(model.critic),
                    selection=selection,
                ),
            )
        else:
            msg = f"cpu_config.name: {cpu_config.agent_type}"
            raise NotImplementedError(msg)

    def get_action(self) -> int:
        return int(self.agent.get_action(env=self.env))

    def is_over(self) -> bool:
        to_move = self.env.agent_selection
        return self.env.terminations[to_move] or self.env.truncations[to_move]

    def is_humans_turn(self) -> bool:
        return self.env.agent_selection == self.human

    def is_legal(self, action: int) -> bool:
        mask = self.env.observe(self.env.agent_selection)["action_mask"]
        return 0 <= action < len(mask) and bool(mask[action])

    def step(self, action: int) -> GridResponseType:
        if isinstance(self.agent, MCTSAgent):
            self.agent.step(self.env, action)
        else:
            self.env.step(action)
        return self.observe()

    def reset(self) -> GridResponseType:
        self.env.reset()
        self.agent.on_reset(self.env)
        return self.observe()

    def observe(self) -> GridResponseType:
        obs = self.env.observe("player_1")
        done = self.is_over()
        return GridResponseType(
            grid=obs["observation"].tolist(),
            outcome=float(self.env.rewards[self.human]) if done else None,
            turn=None if done else Player.HUMAN if self.is_humans_turn() else Player.BOT,
        )
