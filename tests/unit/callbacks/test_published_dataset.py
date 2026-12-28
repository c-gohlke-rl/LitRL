from pathlib import Path

import torch
from tensordict import TensorDict

from litrl.common.config import ConfigId, get_config
from litrl.common.hub_upload import RunUploader, TrainingRun
from litrl.model.make import make_model


def test_published_dataset_holds_the_filled_entries_of_the_buffer(tmp_path: Path) -> None:
    model = make_model(get_config(ConfigId.SAC_CARTPOLE))
    assert model.cfg.buffer.max_size == 1_000_000
    obs = torch.arange(15.0).reshape(5, 3)
    model.buffer.extend(TensorDict({"obs": obs}, batch_size=5))
    run = TrainingRun(
        cfg=model.cfg,
        env_cfg=model.env_cfg,
        run_id="run",
        model_identifier="Sac",
        log_dir=tmp_path,
        mp4_dir=None,
        buffer=model.buffer,
    )
    uploader = RunUploader(run, upload_model=False, upload_dataset=True)
    uploader.staging_dir = tmp_path

    uploader.add_dataset()

    dataset_path = tmp_path.joinpath("buffer.pt")
    assert [operation.path_or_fileobj for operation in uploader.dataset_operations] == [str(dataset_path)]
    published = torch.load(dataset_path, weights_only=False)
    assert published.keys() == model.buffer.state_dict().keys()
    storage = published["_storage"]
    assert storage.keys() == {"_storage", "initialized", "_len"}
    assert storage["_len"] == len(obs)
    assert storage["_storage"].keys() >= {"obs", "index"}
    assert torch.equal(storage["_storage"]["obs"], obs)
    # The file of a slice of the memory-mapped storage would hold the million entries of its capacity.
    assert dataset_path.stat().st_size < obs.nbytes + 10_000
