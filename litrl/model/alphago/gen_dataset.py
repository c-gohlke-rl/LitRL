from __future__ import annotations

import io
import os
import uuid
from typing import TYPE_CHECKING, Any

import numpy as np
import torch
from huggingface_hub import CommitOperationAdd, HfApi
from loguru import logger

from litrl.algo.mcts.agent import MCTSAgent
from litrl.algo.mcts.mcts_config import MCTSConfig
from litrl.algo.mcts.rollout import VanillaRollout
from litrl.algo.mcts.selection import UcbSelection
from litrl.common.agent import RandomMultiAgent
from litrl.env.make import make_multiagent
from litrl.model.alphago.experience import Experience

if TYPE_CHECKING:
    from litrl.algo.mcts.node import Stats
    from litrl.env.connect_four import ConnectFour

DATASET_REPO_TYPE = "dataset"


def upload_to_huggingface(experience: Experience) -> None:
    repo_id = os.environ.get("HF_DATASET_REPO")
    if not repo_id:
        logger.warning("HF_DATASET_REPO is not set, the generated MCTS dataset is not uploaded")
        return
    hf_api = HfApi(
        token=os.environ.get("HUGGINGFACE_TOKEN"),
    )
    dataset = io.BytesIO()
    torch.save(obj=experience, f=dataset)
    hf_dataset_path = f"mcts_experience/{uuid.uuid4()}/experience.pt"
    logger.info(f"Uploading the MCTS dataset; train on it with model.cfg.dataset={hf_dataset_path}")
    operations = [
        CommitOperationAdd(
            path_in_repo=hf_dataset_path,
            path_or_fileobj=dataset.getvalue(),
        ),
    ]
    hf_api.create_commit(
        repo_id=repo_id,
        repo_type=DATASET_REPO_TYPE,
        operations=operations,
        commit_message="Upload dataset",
    )


def step_and_record(
    mcts_agent: MCTSAgent,
    env: ConnectFour,
    obs: Any,
    action: int,
    stats: Stats,
) -> tuple[Experience, bool]:
    """Play `action` on the position of `obs`.

    Return the position with the `stats` of the search on it, and whether the move ended the game.
    The outcome of the position is not known yet: `record_outcome` sets it when the game is over.
    """
    mcts_agent.step(env, action)
    _, _, terminated, truncated, _ = env.last()
    experience = Experience(
        obs=torch.tensor(obs["observation"]).flatten().unsqueeze(0),
        visits=torch.tensor(stats.visit_distribution).unsqueeze(0),
        root_value=torch.tensor(stats.root_value).unsqueeze(0),
        outcome=torch.full((1,), torch.nan),
        batch_size=(1,),
    )
    return experience, terminated or truncated


def record_outcome(game: list[Experience], players: list[str], env: ConnectFour) -> None:
    """Set the outcome of each position of a finished `game` to the final reward of the player who moved on it."""
    for experience, player in zip(game, players, strict=True):
        experience.outcome = torch.tensor(float(env._cumulative_rewards[player])).unsqueeze(0)  # noqa: SLF001


def gen_dataset(buffer_size: int, *, simulations: int, exploration_coef: float, seed: int) -> Experience:
    """Play `buffer_size` random moves and record the statistics of an MCTS of `simulations` on each position.

    `exploration_coef` weighs the visit counts against the mean outcomes in that search.

    `seed` fixes the dataset.
    """
    mcts_agent = MCTSAgent(
        MCTSConfig(
            simulations=simulations,
            evaluation_strategy=VanillaRollout(RandomMultiAgent(np.random.default_rng(seed))),
            selection=UcbSelection(exploration_coef=exploration_coef),
        ),
    )
    random_agent = RandomMultiAgent[Any, Any, Any, Any](np.random.default_rng(seed + 1))
    env = make_multiagent()
    env.reset(seed=seed)

    actions = list(range(7))

    done = True
    experience_list: list[Experience] = []
    game: list[Experience] = []
    players: list[str] = []
    log_every = max(buffer_size // 10, 1)
    for step in range(buffer_size):
        if step % log_every == 0:
            logger.info(f"Generating the MCTS dataset: step {step} of {buffer_size}")
        if done:
            env.reset()
            mcts_agent.on_reset(env)
            obs = env.observe(env.agent_selection)
            game, players = [], []
        # compute
        mcts_agent.get_action(env)
        # explore
        action = random_agent.get_action(env)
        if mcts_agent.mcts is None:
            raise ValueError
        stats = mcts_agent.mcts.root.get_stats(actions)
        players.append(env.agent_selection)
        step_experience, done = step_and_record(mcts_agent, env, obs, action, stats)
        game.append(step_experience)
        experience_list.append(step_experience)
        if done:
            record_outcome(game, players, env)
        obs = env.observe(env.agent_selection)
    # The last game is played to its end, so that its recorded positions have an outcome too.
    while not done:
        env.step(random_agent.get_action(env))
        _, _, terminated, truncated, _ = env.last()
        done = terminated or truncated
        if done:
            record_outcome(game, players, env)
    experience: Experience = torch.stack(experience_list)  # type: ignore[assignment,arg-type]
    upload_to_huggingface(experience)
    return experience
