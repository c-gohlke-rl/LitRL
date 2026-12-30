from pathlib import Path

import numpy as np
import pytest
import torch
from lightning import Trainer

from litrl.algo.mcts.mcts import MCTS
from litrl.algo.mcts.mcts_config import MCTSConfig
from litrl.algo.mcts.selection import PuctSelection, UcbSelection
from litrl.common.config import ConfigId, get_config
from litrl.env.connect_four import ConnectFour
from litrl.model.alphago.actor import Actor
from litrl.model.alphago.agents import ActorPrior, AlphagoEvaluator
from litrl.model.alphago.critic import Critic
from litrl.model.alphago.experience import Experience
from litrl.model.alphago.model import AlphaGo
from litrl.model.alphago.self_play import self_play
from litrl.model.make import make_model

OBS_SIZE = 84
N_ACTIONS = 7
FAVOURITE = 5
GAMES = 3
SIMULATIONS = 10
WARM_START_STEPS = 8
SHORTEST_GAME = 7  # moves until the first player can have four in a row


def play(seed: int) -> Experience:
    torch.manual_seed(0)
    cfg = MCTSConfig(
        simulations=SIMULATIONS,
        evaluation_strategy=AlphagoEvaluator(Critic(obs_shape=OBS_SIZE, hidden_size=8)),
        selection=PuctSelection(
            ActorPrior(Actor(OBS_SIZE, hidden_size=8, n_actions=N_ACTIONS), temperature=1), exploration_coef=1
        ),
    )
    return self_play(cfg, games=GAMES, np_random=np.random.default_rng(seed))


def stones(obs: torch.Tensor) -> torch.Tensor:
    """Count the stones on the board of each recorded position."""
    return obs.flatten(start_dim=1).sum(dim=1)


def test_self_play_records_the_search_of_whole_games() -> None:
    experience = play(seed=0)

    moves_played = stones(experience.obs)
    game_starts = moves_played == 0
    assert int(game_starts.sum()) == GAMES
    # Within a game each position has one stone more than the one before it.
    assert torch.equal(moves_played[1:][~game_starts[1:]], moves_played[:-1][~game_starts[1:]] + 1)
    visit_shares = experience.visits.sum(dim=-1)
    assert torch.allclose(visit_shares, torch.ones_like(visit_shares))
    assert bool((experience.root_value.abs() <= 1).all())


def test_self_play_records_the_outcome_of_each_game_for_the_player_to_move() -> None:
    experience = play(seed=0)

    outcomes = experience.outcome.flatten()
    assert bool(torch.isin(outcomes, torch.tensor([-1.0, 0.0, 1.0])).all())
    same_game = stones(experience.obs)[1:] != 0
    # The players alternate, so what one wins the other loses.
    assert torch.equal(outcomes[1:][same_game], -outcomes[:-1][same_game])
    last_moves = torch.cat([~same_game, torch.tensor([True])])
    # The player of the last move of a game has won it or filled the board.
    assert bool((outcomes[last_moves] >= 0).all())
    assert bool((outcomes != 0).any())


def test_self_play_games_follow_the_random_stream() -> None:
    assert torch.equal(play(seed=0).obs, play(seed=0).obs)
    assert not torch.equal(play(seed=0).obs[:SHORTEST_GAME], play(seed=1).obs[:SHORTEST_GAME])


@pytest.mark.parametrize("games", [0, GAMES])
def test_each_epoch_adds_the_configured_self_play_games(
    games: int,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("HF_DATASET_REPO", raising=False)
    overrides = [
        f"model.cfg.warm_start_steps={WARM_START_STEPS}",
        "model.cfg.dataset_simulations=1",
        f"model.cfg.self_play_games={games}",
        f"model.cfg.self_play_simulations={SIMULATIONS}",
        "model.cfg.buffer.batch_size=4",
    ]
    model = make_model(get_config(ConfigId.ALPHAGO_CONNECT_FOUR, overrides=overrides))
    assert isinstance(model, AlphaGo)
    trainer = Trainer(
        default_root_dir=tmp_path,
        accelerator="cpu",
        max_epochs=2,
        limit_train_batches=1,
        limit_val_batches=0,
        num_sanity_val_steps=0,
        logger=False,
        enable_checkpointing=False,
        enable_progress_bar=False,
    )
    trainer.fit(model)

    self_play_steps = model.buffer[WARM_START_STEPS : len(model.buffer)]
    assert int((stones(self_play_steps["obs"]) == 0).sum()) == 2 * games
    assert len(model.buffer) >= WARM_START_STEPS + 2 * games * SHORTEST_GAME
    logged = trainer.callback_metrics
    assert ("self_play_effective_moves" in logged) == (games > 0)
    columns = 7
    if games > 0:
        assert 1 <= float(logged["self_play_effective_moves"]) <= columns
        assert float(logged["self_play_game_length"]) >= SHORTEST_GAME
    assert 1 <= float(logged["actor_effective_moves"]) <= columns + 1e-4


class FavouriteActor(Actor):
    """Give almost all the probability to one column."""

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        logits = torch.zeros(len(x), N_ACTIONS)
        logits[:, FAVOURITE] = 5
        return logits


class DrawCritic(Critic):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.zeros(len(x), 1)


def test_actor_prior_is_a_distribution_over_the_legal_moves(connect_four: ConnectFour) -> None:
    for _ in range(6):  # fill the favourite column
        connect_four.step(FAVOURITE)

    priors = ActorPrior(FavouriteActor(OBS_SIZE, hidden_size=8, n_actions=N_ACTIONS), temperature=1).priors(
        connect_four
    )

    assert list(priors) == [0, 1, 2, 3, 4, 6]
    assert sum(priors.values()) == pytest.approx(1)


def test_a_higher_temperature_evens_out_the_actor_prior(connect_four: ConnectFour) -> None:
    actor = FavouriteActor(OBS_SIZE, hidden_size=8, n_actions=N_ACTIONS)

    sharp = ActorPrior(actor, temperature=1).priors(connect_four)
    even = ActorPrior(actor, temperature=5).priors(connect_four)

    # The favourite's logit is 5 above the others: e^5 times their probability, and e^1 times at a temperature of 5.
    assert sharp[FAVOURITE] / sharp[0] == pytest.approx(np.exp(5), rel=1e-4)
    assert even[FAVOURITE] / even[0] == pytest.approx(np.exp(1), rel=1e-4)


def test_puct_search_tries_every_move_once_then_follows_the_actor(connect_four: ConnectFour) -> None:
    evaluator = AlphagoEvaluator(DrawCritic(obs_shape=OBS_SIZE, hidden_size=8))
    prior = ActorPrior(FavouriteActor(OBS_SIZE, hidden_size=8, n_actions=N_ACTIONS), temperature=1)
    puct = MCTS(
        connect_four,
        MCTSConfig(SIMULATIONS, evaluator, selection=PuctSelection(prior, exploration_coef=1)),
    )
    ucb = MCTS(connect_four, MCTSConfig(SIMULATIONS, evaluator, selection=UcbSelection(exploration_coef=1)))

    assert puct.get_action() == FAVOURITE
    assert puct.root.edges[FAVOURITE].visits == SIMULATIONS - (N_ACTIONS - 1)
    assert ucb.root.edges[FAVOURITE].visits <= SIMULATIONS / N_ACTIONS + 1


@pytest.mark.parametrize(("rule", "selection"), [("ucb", UcbSelection), ("puct", PuctSelection)])
def test_self_play_searches_with_the_configured_selection(rule: str, selection: type) -> None:
    overrides = [
        f"model.cfg.self_play_selection={rule}",
        "model.cfg.self_play_simulations=7",
        "model.cfg.self_play_exploration=2.5",
    ]
    model = make_model(get_config(ConfigId.ALPHAGO_CONNECT_FOUR, overrides=overrides))
    assert isinstance(model, AlphaGo)

    mcts_config = model._self_play_mcts_config()

    assert isinstance(mcts_config.selection, selection)
    assert isinstance(mcts_config.selection, (UcbSelection, PuctSelection))
    assert mcts_config.selection.exploration_coef == 2.5
    assert mcts_config.simulations == 7
