---
name: benchmarking
description: Use when asked to benchmark, retrain or compare LitRL models (e.g. "benchmark SAC on CartPole", "compare these two configs", "how does lr affect LunarLander"). Covers how to launch runs, how to read the results back from MLflow by filtering on the config, and the traps that make results wrong or incomparable.
---

# Benchmarking LitRL models

A benchmark is a set of training runs that differ only in the config values under test.
Every run is logged to MLflow, and the config is what you filter on to pick the runs to compare.
There is no separate benchmark script: a run is `python -m litrl` with `key=value` overrides.

## How results are recorded

- **Store**: a file-based MLflow store at `~/mlflow` (`trainer.logger.save_dir` in the config), shared by every checkout and worktree.
- **Metrics**: `val_reward` (once per epoch) and `epoch` for every model. SAC and MASAC add `episode_reward`,
  `critic_loss`, `td_error_q1` and `td_error_q2` (each critic's mean absolute TD error, in Q units), `actor_loss`, `alpha`,
  `target_entropy`, `entropy`, `q` and `logits_std` (0 when the policy no longer looks at the state),
  AlphaGo `actor_loss`, `critic_loss`, `actor_effective_moves`, one reward per validation pairing (`actor_reward_mcts_250`), the same reward in each seat
  (`actor_reward_mcts_250_player_0`; `player_0` moves first) and, per epoch of self-play,
  `self_play_effective_moves` (1 to 7: how many moves the search spreads its simulations over) and `self_play_game_length`.
  The x axis is the training step.
- **Config as params**: the `model.cfg` block is logged as MLflow params named `cfg/<key>` and the `env` block as `env_cfg/<key>`,
  nested keys with slashes: `cfg/lr`, `cfg/seed`, `cfg/buffer/batch_size`, `env_cfg/id`.
- **Config as tags**: `run_tags` (`litrl/train.py`) sets `tags.model` (`model.id`), `tags.env` (`env.id`),
  and `load_path: latest` searches on them (`litrl/common/mlflow.py`).
- **Checkpoint**: the best one, in `~/mlflow/<experiment_id>/<run_id>/checkpoints/`, named `val_reward=…__epoch=…__step=….ckpt`.
  The experiment id is `0` only when MLflow created the store directory itself; in a directory that already existed it is a long generated number.

## Run

```bash
uv run -m litrl --config=sac_cartpole load_path=null \
  model.cfg.seed=1 trainer.max_epochs=10
```

- By default benchmark runs upload to Hugging Face: keep `HF_MODEL_REPO` and `HUGGINGFACE_TOKEN` set.
  If the repo variable is missing the run still trains and only logs a warning that the upload is skipped.
- `--config=` is a file in `litrl/config/`, named `<model>_<env>`, that holds every value of the run.
- Any config value can be overridden: `model.cfg.lr=3e-4`, `trainer.limit_train_batches=1000`.
- One epoch is `trainer.limit_train_batches` steps (default 5000). Validation and `val_reward` come once per epoch.
- For a comparison, give every variant the same budget and the same set of seeds, and change only the value under test.
- Queue the variants under test first. Rerun the baseline last, and only when a variant is a candidate for merging
  (see `CLAUDE.md`); until then compare with the baseline runs that exist.
- Runs are independent processes, so variants can be started in parallel as background commands: at most 5 at a time,
  the rest queued. Watch the load and the memory while they run and stop the newest runs when either gets too high (see `CLAUDE.md`).
  The progress bar floods a log file; pipe it through `tr '\r' '\n' | grep --line-buffered -v "it/s"`.
- Before a long run, check that the config works with a short one: `trainer.max_epochs=1 trainer.limit_train_batches=200`.

## Read the results

Filter on the config. Param values are strings and keys with a slash need backticks.

```python
import os
from pathlib import Path
os.environ.setdefault("MLFLOW_ALLOW_FILE_STORE", "true")
import mlflow

mlflow.set_tracking_uri(str(Path.home() / "mlflow"))
runs = mlflow.search_runs(
    search_all_experiments=True,
    filter_string=(
        "params.`env_cfg/id` = 'CartPole-v1' AND params.`cfg/lr` = '0.0001' "
        "AND attributes.status = 'FINISHED'"
    ),
)
print(runs[["run_id", "params.cfg/seed", "metrics.val_reward", "metrics.epoch"]])

# The learning curve and the best value of one run
run_id = runs["run_id"][0]
history = mlflow.MlflowClient().get_metric_history(run_id, "val_reward")
best = max(m.value for m in history)
```

To browse instead:

```bash
MLFLOW_ALLOW_FILE_STORE=true uv run mlflow ui --backend-store-uri "$HOME/mlflow" --port 5001
```

Report a comparison as mean and spread over seeds per variant, with the budget and the run ids, and say whether you compared the final or the best `val_reward`.

## Judge a comparison

A difference counts only when it holds on converged curves and is larger than the spread between seeds.

- **Train until the curves flatten.** Compare the mean of the last epochs, not a window in the middle of the climb.
  MASAC on Connect Four at 15 epochs showed a threshold change ahead by 0.2 on each of three seeds; at 35 epochs the gap was gone.
  If the curves still rise at the end of the budget, say so and don't call a winner.
- **Count the validation games.** One point of `val_reward` is the mean of `model.cfg.val_episodes` games.
  With 20 games of a win/loss outcome a point moves by about ±0.2 on its own; raise `val_episodes` or average over epochs.
- **Check the mechanism, not only the score.** When a change is meant to trigger something (an opponent switch, a schedule),
  read the logged metrics of both variants to see when it triggered. The baseline may do it too, only later.
- **Plot the per-epoch mean over seeds for each variant.** Draw it with plotly from the logged values, with a title, axis titles
  and a legend that names each variant, and upload the image to the PR. Don't use a `mermaid` chart: it cannot name its lines.

## Traps

1. **The default budget is 500 epochs of 5000 steps.** At roughly 5 to 6 minutes per epoch for SAC on a laptop CPU that is about two days. Set `trainer.max_epochs` on purpose.
2. **The seed is fixed at 123.** Repeating a command gives a repeat, not a second sample. Vary `model.cfg.seed`.
3. **The store is shared.** Runs of every branch and worktree land in `~/mlflow`, so filter on the config and on `tags.mlflow.source.git.branch` when branches differ in behaviour.
4. **MLflow refuses the file store outside LitRL.** `import litrl` sets `MLFLOW_ALLOW_FILE_STORE=true`; a standalone script or `mlflow ui` has to set it itself or fails with a "maintenance mode" error.
5. **Param filters compare strings.** ``params.`cfg/lr` = '1e-4'`` matches nothing; the stored value is `'0.0001'`. Look the exact string up in the `params.*` columns of an unfiltered `search_runs` first.
6. **Killed and live runs look the same.** Both have status `RUNNING` and no end time. Filter on `attributes.status = 'FINISHED'`, or check that the process is alive before reading a `RUNNING` run as in progress.
7. **`metrics.val_reward` in `search_runs` is the last value, not the best.** Use `get_metric_history` for the best value or the curve. The checkpoint file name carries the best value.
8. **A seed pins a run, not a comparison.** Two runs with the same config, seed and code on the same machine log the same metrics at every step, so a second sample needs another seed. Runs of two variants with the same seed are still not a matched pair: their curves part as soon as the changed value takes effect. Compare the variants over the same set of seeds.
9. **A run resumes from its best checkpoint, not from its last epoch.** Only the best checkpoint is saved. `load_path=<checkpoint>` continues from it as a new MLflow run that saves a checkpoint only if it beats the score it started from. It keeps the replay buffer and the random streams. A SAC or MASAC run also keeps the training episode in progress, MASAC training opponent included. `trainer.max_epochs` counts the checkpoint's epochs too. `load_path=latest` picks the checkpoint itself: among the runs of the store with the same `tags.model`, `tags.env` and config `tags` that have a checkpoint, the one that ended last, however short; a run with no end time (killed, or still training) is taken only when none of them ended, the one started last first. It logs the run and the checkpoint it picked and fails when there is none.
10. **Parallel runs share the CPU.** Six MASAC Connect Four runs side by side take about 3.4 minutes per epoch each on a laptop. Time the first epochs before giving an ETA.
11. **A sleeping laptop pauses the runs.** They resume on wake, with nothing in the logs to show the gap. Keep the machine on power and start long runs under `caffeinate -i`.
