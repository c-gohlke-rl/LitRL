from pathlib import Path

import numpy as np
import pytest
import torch
from lightning import Trainer

from litrl.common.config import ConfigId, get_config
from litrl.model.alphago.critic import Critic
from litrl.model.alphago.experience import Experience
from litrl.model.alphago.model import AlphaGo
from litrl.model.alphago.self_play import self_play
from litrl.model.make import make_model

OBS_SIZE = 84
GAMES = 3
SIMULATIONS = 10
WARM_START_STEPS = 8
SHORTEST_GAME = 7  # moves until the first player can have four in a row


def play(seed: int) -> Experience:
    torch.manual_seed(0)
    critic = Critic(obs_shape=OBS_SIZE, hidden_size=8)
    return self_play(critic, games=GAMES, simulations=SIMULATIONS, np_random=np.random.default_rng(seed))


def test_self_play_records_the_search_of_whole_games() -> None:
    experience = play(seed=0)

    assert int(experience.terminated.sum()) == GAMES
    assert bool(experience.terminated[-1])
    visit_shares = experience.visits.sum(dim=-1)
    assert torch.allclose(visit_shares, torch.ones_like(visit_shares))
    legal = experience.mask.squeeze(1).gather(1, experience.action)
    assert bool(legal.all())
    assert bool((experience.root_value.abs() <= 1).all())


def test_self_play_games_follow_the_random_stream() -> None:
    assert torch.equal(play(seed=0).action, play(seed=0).action)
    assert not torch.equal(play(seed=0).action[:SHORTEST_GAME], play(seed=1).action[:SHORTEST_GAME])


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
    assert int(self_play_steps["terminated"].sum()) == 2 * games
    assert len(model.buffer) >= WARM_START_STEPS + 2 * games * SHORTEST_GAME
    logged = trainer.callback_metrics
    assert ("self_play_visit_entropy" in logged) == (games > 0)
    columns = 7
    if games > 0:
        assert 0 <= float(logged["self_play_visit_entropy"]) <= np.log(columns)
        assert float(logged["self_play_game_length"]) >= SHORTEST_GAME
    assert 0 <= float(logged["actor_entropy"]) <= np.log(columns) + 1e-6
