from pathlib import Path

from lightning import Trainer

from litrl.common.config import ConfigId, get_config
from litrl.common.logger import LitRLLogger
from litrl.model.make import make_model

WARM_START_STEPS = 200  # random CartPole episodes last about 20 steps
TERMINATION_REWARD = -5.0
CARTPOLE_STEP_REWARD = 1.0


def test_termination_reward_is_added_to_the_steps_that_terminate_an_episode(tmp_path: Path) -> None:
    cfg = get_config(
        ConfigId.SAC_CARTPOLE,
        overrides=[
            f"model.cfg.warm_start_steps={WARM_START_STEPS}",
            f"model.cfg.termination_reward={TERMINATION_REWARD}",
            "model.cfg.val_episodes=1",
        ],
    )
    model = make_model(cfg)
    trainer = Trainer(
        logger=LitRLLogger(save_dir=str(tmp_path.joinpath("mlruns"))),
        accelerator="cpu",
        max_epochs=1,
        limit_train_batches=1,
        num_sanity_val_steps=0,
        enable_progress_bar=False,
        enable_checkpointing=False,
    )
    trainer.fit(model)

    transitions = model.buffer[: len(model.buffer)]
    terminated = transitions["terminated"].squeeze(-1) == 1
    assert terminated.sum() > 0
    assert (transitions["reward"].squeeze(-1)[terminated] == CARTPOLE_STEP_REWARD + TERMINATION_REWARD).all()
    assert (transitions["reward"].squeeze(-1)[~terminated] == CARTPOLE_STEP_REWARD).all()
