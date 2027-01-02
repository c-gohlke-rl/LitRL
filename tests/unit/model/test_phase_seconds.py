from typing import Any

import pytest
from lightning import Trainer

from litrl.common.config import ConfigId, get_config
from litrl.model.base_module import LitRLModule
from litrl.model.make import make_model
from litrl.model.phase_timer import EPOCH_SECONDS, SECONDS_PREFIX, Phase

SMALL_RUN = ["model.cfg.warm_start_steps=50", "model.cfg.val_episodes=2"]


def logged_seconds(model: LitRLModule[Any]) -> dict[str, float]:
    trainer = Trainer(
        max_epochs=1,
        limit_train_batches=20,
        num_sanity_val_steps=2,
        logger=False,
        enable_checkpointing=False,
        enable_progress_bar=False,
        accelerator="cpu",
    )
    trainer.fit(model)
    return {name: float(value) for name, value in trainer.logged_metrics.items() if name.startswith(SECONDS_PREFIX)}


@pytest.mark.parametrize(
    ("config", "overrides"),
    [
        pytest.param(ConfigId.SAC_CARTPOLE, SMALL_RUN, id="sac"),
        pytest.param(
            ConfigId.EXPERT_ITERATION_CONNECT_FOUR,
            [*SMALL_RUN, "model.cfg.self_play_games=2", "model.cfg.self_play_simulations=5"],
            id="expert_iteration",
        ),
    ],
)
def test_an_epoch_logs_the_seconds_of_its_phases(
    config: ConfigId, overrides: list[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("HF_DATASET_REPO", raising=False)
    seconds = logged_seconds(make_model(get_config(config, overrides=overrides)))
    phases = [seconds[f"{SECONDS_PREFIX}{phase.value}"] for phase in Phase]
    assert len(seconds) == len(Phase) + 1
    assert all(phase_seconds > 0 for phase_seconds in phases)
    # The sanity check's validation runs before the epoch and is in neither.
    assert sum(phases) < seconds[EPOCH_SECONDS]


def test_a_phase_inside_another_takes_its_time_over() -> None:
    model = make_model(get_config(ConfigId.SAC_CARTPOLE, overrides=SMALL_RUN))
    timer = model.phase_timer
    with timer.phase(Phase.TRAINING, model.device):
        with timer.phase(Phase.SELF_PLAY, model.device):
            inner_start = timer.last_switch
        inner_end = timer.last_switch
    assert timer.seconds[Phase.SELF_PLAY] == inner_end - inner_start
    assert timer.seconds[Phase.VALIDATION] == 0
