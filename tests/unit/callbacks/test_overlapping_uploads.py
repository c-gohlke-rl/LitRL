from __future__ import annotations

from http import HTTPStatus
from pathlib import Path
from types import SimpleNamespace
from typing import TYPE_CHECKING

import httpx2
import pytest
import yaml
from huggingface_hub import CommitOperationAdd
from huggingface_hub.errors import HfHubHTTPError
from huggingface_hub.utils._http import hf_raise_for_status

from litrl.common.hub_upload import COMMIT_ATTEMPTS, RunUploader, TrainingRun
from tests.fixtures.lightning.boring import BoringValRewardLoggingActor

if TYPE_CHECKING:
    from collections.abc import Callable

REPO = "someone/models"
ENV_RESULTS = "models/CartPole-v1/results.yaml"
MODEL_RESULTS = "models/CartPole-v1/SomeModel/results.yaml"


class FakeHub:
    """A model repository as a dict of path -> content, whose head moves with each commit."""

    def __init__(self, tmp_path: Path, results: dict[str, dict[str, float]]) -> None:
        self.files = {path: yaml.dump(content) for path, content in results.items()}
        self.tmp_path = tmp_path
        self.commits = 0
        self.sent: list[list[CommitOperationAdd]] = []  # the operations of each commit, refused ones included
        self.commits_refused = 0
        self.before_commit: Callable[[], None] | None = None  # what another run does while this one uploads
        self.always_moved = False

    @property
    def head(self) -> str:
        return f"{self.commits:040x}"

    def repo_info(self, repo_id: str, repo_type: str) -> SimpleNamespace:
        del repo_id, repo_type
        return SimpleNamespace(sha=self.head)

    def list_repo_files(self, repo_id: str, repo_type: str) -> list[str]:
        del repo_id, repo_type
        return list(self.files)

    def hf_hub_download(self, repo_id: str, repo_type: str, filename: str) -> str:
        del repo_id, repo_type
        local_path = self.tmp_path.joinpath(f"download-{self.head}-{filename.replace('/', '_')}")
        local_path.write_text(self.files[filename])
        return str(local_path)

    def create_commit(
        self,
        repo_id: str,
        repo_type: str,
        operations: list[CommitOperationAdd],
        commit_message: str,
        parent_commit: str | None = None,
    ) -> None:
        del repo_type, commit_message
        if self.before_commit is not None:
            other_run, self.before_commit = self.before_commit, None
            other_run()
        self.sent.append(operations)
        if self.always_moved or parent_commit not in (None, self.head):
            self.commits_refused += 1
            # The client's own error for the Hub's answer to a parent commit that is not the head any more.
            url = f"https://huggingface.co/api/models/{repo_id}/commit/main"
            response = httpx2.Response(HTTPStatus.PRECONDITION_FAILED, request=httpx2.Request("POST", url))
            hf_raise_for_status(response, endpoint_name="commit")
        self.commits += 1
        for operation in operations:
            self.files[operation.path_in_repo] = Path(str(operation.path_or_fileobj)).read_text()

    def results(self, path: str) -> dict[str, float]:
        return yaml.safe_load(self.files[path])  # type: ignore[no-any-return]


@pytest.fixture()
def hub(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> FakeHub:
    monkeypatch.setenv("HF_MODEL_REPO", REPO)
    return FakeHub(tmp_path, {ENV_RESULTS: {"SomeModel": 100.0}, MODEL_RESULTS: {"old-run": 100.0}})


def uploader(hub: FakeHub, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, run_id: str) -> RunUploader:
    """Build the uploader of a run whose only file besides the results is a checkpoint."""
    run = TrainingRun(
        cfg=BoringValRewardLoggingActor.default_config,
        env_cfg=BoringValRewardLoggingActor.default_env_config,
        run_id=run_id,
        model_identifier="SomeModel",
        log_dir=tmp_path,
        mp4_dir=None,
    )
    run_uploader = RunUploader(run, upload_model=True)
    monkeypatch.setattr(run_uploader, "hf_api", hub)

    def add_checkpoint(best_model_path: str) -> None:
        checkpoint = run_uploader.staging_dir.joinpath("model.pt")
        checkpoint.write_text(best_model_path)
        run_uploader.model_operations.append(
            CommitOperationAdd(
                path_in_repo=f"{run_uploader.hf_model_run_dir}/model.pt", path_or_fileobj=str(checkpoint)
            ),
        )

    monkeypatch.setattr(run_uploader, "add_checkpoint", add_checkpoint)
    for step in ("add_readme", "add_config", "add_env_config", "add_video", "add_logs"):
        monkeypatch.setattr(run_uploader, step, lambda *_: None)
    return run_uploader


def test_both_of_two_overlapping_uploads_are_listed(
    hub: FakeHub, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A second run reads the results and commits between the first run's reading and its commit."""
    first = uploader(hub, tmp_path, monkeypatch, "first-run")
    second = uploader(hub, tmp_path, monkeypatch, "second-run")
    hub.before_commit = lambda: second.upload(best_model_path="second.ckpt", best_model_score=500.0)

    first.upload(best_model_path="first.ckpt", best_model_score=200.0)

    assert hub.results(MODEL_RESULTS) == {"old-run": 100.0, "second-run": 500.0, "first-run": 200.0}
    assert hub.results(ENV_RESULTS) == {"SomeModel": 500.0}
    assert hub.files["models/CartPole-v1/SomeModel/first-run/model.pt"] == "first.ckpt"
    assert hub.files["models/CartPole-v1/SomeModel/second-run/model.pt"] == "second.ckpt"


def test_refused_commit_is_sent_again_with_the_same_run_files(
    hub: FakeHub, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The client uploads a large file once per operation object, so the retry has to reuse the objects."""
    first = uploader(hub, tmp_path, monkeypatch, "first-run")
    second = uploader(hub, tmp_path, monkeypatch, "second-run")
    hub.before_commit = lambda: second.upload(best_model_path="second.ckpt", best_model_score=500.0)

    first.upload(best_model_path="first.ckpt", best_model_score=200.0)

    _, refused, accepted = hub.sent
    assert refused[0] is accepted[0]
    assert [operation.path_in_repo for operation in accepted] == [
        "models/CartPole-v1/SomeModel/first-run/model.pt",
        MODEL_RESULTS,
    ]


def test_upload_fails_once_the_head_moved_under_every_attempt(
    hub: FakeHub, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    hub.always_moved = True
    run_uploader = uploader(hub, tmp_path, monkeypatch, "first-run")

    with pytest.raises(HfHubHTTPError) as error:
        run_uploader.upload(best_model_path="first.ckpt", best_model_score=200.0)

    assert error.value.response.status_code == HTTPStatus.PRECONDITION_FAILED
    assert hub.commits_refused == COMMIT_ATTEMPTS
    assert hub.results(MODEL_RESULTS) == {"old-run": 100.0}
