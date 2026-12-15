import json
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional
from unittest.mock import ANY, MagicMock, patch

import pytest

from hafnia import http as hafnia_http
from hafnia.platform import experiment as exp
from hafnia_cli.config import Config

EXP_ID = "5e454c0d-fdf1-4d1f-9732-771d7fecd28e"
OTHER_ID = "7a1b2c3d-0000-4000-8000-000000000001"
BASE = "https://platform.test/api/v1/experiments"
UNSAFE_NAME = "run: 50% / test é"


@pytest.fixture
def cfg() -> Config:
    config = MagicMock(spec=Config)
    config.api_key = "ApiKey test:secret"
    config.get_platform_endpoint.return_value = BASE
    return config


def test_experiment_folder_simple(tmp_path: Path) -> None:
    assert exp.experiment_folder(tmp_path, "baseline", EXP_ID) == tmp_path / f"baseline_{EXP_ID}"


def test_experiment_folder_unsafe_characters(tmp_path: Path) -> None:
    folder = exp.experiment_folder(tmp_path, UNSAFE_NAME, EXP_ID)
    assert folder.name == f"run__50____test_{EXP_ID}"
    assert folder.parent == tmp_path


def test_experiment_folder_long_name_is_cut(tmp_path: Path) -> None:
    folder = exp.experiment_folder(tmp_path, "a" * 300, EXP_ID)
    assert folder.name == "a" * 100 + f"_{EXP_ID}"


@pytest.mark.parametrize("name", ["", "___", "é/é"])
def test_experiment_folder_empty_name(tmp_path: Path, name: str) -> None:
    assert exp.experiment_folder(tmp_path, name, EXP_ID).name == f"experiment_{EXP_ID}"


@pytest.mark.parametrize("name", ["..", "../../x", "a/b\\c", "."])
def test_experiment_folder_stays_inside_output_dir(tmp_path: Path, name: str) -> None:
    assert exp.experiment_folder(tmp_path, name, EXP_ID).parent == tmp_path


def test_invalid_experiment_id_rejected_before_request(cfg: Config, tmp_path: Path) -> None:
    with patch("hafnia.platform.experiment.http") as http_mock:
        with pytest.raises(ValueError, match="not a valid experiment id"):
            exp.download_experiment_logs("not-a-uuid/../x", tmp_path, cfg=cfg)
        with pytest.raises(ValueError, match="not a valid experiment id"):
            exp.download_experiment_model("nope", tmp_path, cfg=cfg)
    http_mock.fetch.assert_not_called()


def fetch_router(
    state: str = "EXPERIMENT_SUCCEEDED", name: str = "baseline", model: Any = None, logs: Any = None
) -> tuple[Callable[..., Any], List[Dict[str, Any]]]:
    calls: List[Dict[str, Any]] = []

    def fetch(endpoint: str, headers: Dict, params: Optional[Dict] = None) -> Any:
        calls.append({"endpoint": endpoint, "headers": headers, "params": params})
        if endpoint == f"{BASE}/{EXP_ID}":
            return {"id": EXP_ID, "name": name, "state": state}
        if endpoint == f"{BASE}/{EXP_ID}/model":
            if isinstance(model, Exception):
                raise model
            return model if model is not None else {"path": "https://s3.test/model.zip?sig=1"}
        if endpoint == f"{BASE}/{EXP_ID}/logs":
            return logs(params) if callable(logs) else (logs or [])
        raise AssertionError(f"unexpected endpoint {endpoint}")

    return fetch, calls


def test_model_download_succeeded(cfg: Config, tmp_path: Path) -> None:
    fetch, calls = fetch_router()
    with (
        patch("hafnia.platform.experiment.http.fetch", side_effect=fetch),
        patch("hafnia.platform.experiment.http.download_file") as download,
    ):
        download.return_value = tmp_path / "model-baseline.zip"
        download.return_value.write_bytes(b"model")
        result = exp.download_experiment_model(EXP_ID, tmp_path, cfg=cfg)
    assert result == tmp_path / "model-baseline.zip"
    download.assert_called_once_with("https://s3.test/model.zip?sig=1", tmp_path / f"baseline_{EXP_ID}", console=ANY)
    assert all(call["headers"] == {"Authorization": "ApiKey test:secret"} for call in calls)


@pytest.mark.parametrize("state", ["EXPERIMENT_FAILED", "EXPERIMENT_RUNNING", "EXPERIMENT_CANCELED"])
def test_model_download_not_succeeded_raises_with_state(cfg: Config, tmp_path: Path, state: str) -> None:
    fetch, calls = fetch_router(state=state)
    with (
        patch("hafnia.platform.experiment.http.fetch", side_effect=fetch),
        patch("hafnia.platform.experiment.http.download_file") as download,
    ):
        with pytest.raises(ValueError, match=state):
            exp.download_experiment_model(EXP_ID, tmp_path, cfg=cfg)
    download.assert_not_called()
    assert not any(call["endpoint"].endswith("/model") for call in calls)
    assert list(tmp_path.iterdir()) == []


def test_model_download_succeeded_but_404_means_no_model(cfg: Config, tmp_path: Path) -> None:
    error = hafnia_http.HTTPStatusError(404, '{"error": "File not found"}')
    fetch, _ = fetch_router(model=error)
    with (
        patch("hafnia.platform.experiment.http.fetch", side_effect=fetch),
        patch("hafnia.platform.experiment.http.download_file") as download,
    ):
        with pytest.raises(ValueError, match="produced no model"):
            exp.download_experiment_model(EXP_ID, tmp_path, cfg=cfg)
    download.assert_not_called()


def read_jsonl(path: Path) -> List[Dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def make_records(count: int) -> List[Dict[str, Any]]:
    return [
        {"run_id": EXP_ID, "step": i, "raw_message": f"line {i}", "created_at": f"2026-01-01T00:00:00.{i:06d}+00:00"}
        for i in range(count)
    ]


def paged_logs(records: List[Dict[str, Any]], seen_params: List[Dict[str, Any]]) -> Callable[..., Any]:
    def logs(params: Optional[Dict]) -> List[Dict[str, Any]]:
        assert params is not None
        seen_params.append(dict(params))
        remaining = records
        if "after" in params:
            remaining = [r for r in records if r["created_at"] > params["after"]]
        return remaining[: params["limit"]]

    return logs


def test_logs_paginate_with_last_created_at(cfg: Config, tmp_path: Path) -> None:
    records = make_records(2500)
    seen: List[Dict[str, Any]] = []
    fetch, _ = fetch_router(logs=paged_logs(records, seen))
    with patch("hafnia.platform.experiment.http.fetch", side_effect=fetch):
        path = exp.download_experiment_logs(EXP_ID, tmp_path, cfg=cfg)
    assert len(seen) == 3
    assert seen[0] == {"order": "asc", "limit": 1000}
    assert seen[1]["after"] == records[999]["created_at"]
    assert seen[2]["after"] == records[1999]["created_at"]
    assert read_jsonl(path) == records


def test_logs_exactly_one_page_triggers_one_empty_request(cfg: Config, tmp_path: Path) -> None:
    records = make_records(1000)
    seen: List[Dict[str, Any]] = []
    fetch, _ = fetch_router(logs=paged_logs(records, seen))
    with patch("hafnia.platform.experiment.http.fetch", side_effect=fetch):
        path = exp.download_experiment_logs(EXP_ID, tmp_path, cfg=cfg)
    assert len(seen) == 2
    assert len(read_jsonl(path)) == 1000


def test_logs_work_for_non_succeeded_state(cfg: Config, tmp_path: Path) -> None:
    fetch, _ = fetch_router(state="EXPERIMENT_FAILED", logs=make_records(3))
    with patch("hafnia.platform.experiment.http.fetch", side_effect=fetch):
        path = exp.download_experiment_logs(EXP_ID, tmp_path, cfg=cfg)
    assert len(read_jsonl(path)) == 3


def test_logs_are_written_as_jsonl(cfg: Config, tmp_path: Path) -> None:
    records = make_records(2)
    fetch, _ = fetch_router(logs=records)
    with patch("hafnia.platform.experiment.http.fetch", side_effect=fetch):
        path = exp.download_experiment_logs(EXP_ID, tmp_path, cfg=cfg)
    assert path == tmp_path / f"baseline_{EXP_ID}" / "logs-baseline.jsonl"
    lines = path.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 2
    assert lines == [json.dumps(record) for record in records]


def test_logs_empty(cfg: Config, tmp_path: Path) -> None:
    fetch, _ = fetch_router(logs=[])
    with patch("hafnia.platform.experiment.http.fetch", side_effect=fetch):
        path = exp.download_experiment_logs(EXP_ID, tmp_path, cfg=cfg)
    assert path.read_text(encoding="utf-8") == ""


def test_logs_file_name_uses_sanitized_name(cfg: Config, tmp_path: Path) -> None:
    fetch, _ = fetch_router(name=UNSAFE_NAME, logs=[])
    with patch("hafnia.platform.experiment.http.fetch", side_effect=fetch):
        path = exp.download_experiment_logs(EXP_ID, tmp_path, cfg=cfg)
    assert path == tmp_path / f"run__50____test_{EXP_ID}" / "logs-run__50____test.jsonl"


def test_same_name_experiments_get_separate_folders(tmp_path: Path) -> None:
    assert exp.experiment_folder(tmp_path, "baseline", EXP_ID) != exp.experiment_folder(tmp_path, "baseline", OTHER_ID)


def test_second_download_overwrites(cfg: Config, tmp_path: Path) -> None:
    with patch("hafnia.platform.experiment.http.fetch", side_effect=fetch_router(logs=make_records(3))[0]):
        exp.download_experiment_logs(EXP_ID, tmp_path, cfg=cfg)
    with patch("hafnia.platform.experiment.http.fetch", side_effect=fetch_router(logs=make_records(1))[0]):
        path = exp.download_experiment_logs(EXP_ID, tmp_path, cfg=cfg)
    assert len(read_jsonl(path)) == 1
    assert len(list(path.parent.iterdir())) == 1


def test_experiments_jsonl_has_one_object_per_line_with_the_table_fields() -> None:
    experiments: List[Dict[str, Any]] = [
        {"id": EXP_ID, "name": "baseline é", "state": "EXPERIMENT_SUCCEEDED", "created_at": "t1", "extra": 1},
        {"id": OTHER_ID, "name": "second", "state": "EXPERIMENT_FAILED", "created_at": "t2", "description": "d"},
    ]
    lines = exp.format_experiments_jsonl(experiments).splitlines()
    assert [json.loads(line) for line in lines] == [
        {"id": EXP_ID, "name": "baseline é", "state": "EXPERIMENT_SUCCEEDED", "created_at": "t1", "description": None},
        {"id": OTHER_ID, "name": "second", "state": "EXPERIMENT_FAILED", "created_at": "t2", "description": "d"},
    ]


def test_logs_are_written_page_by_page(cfg: Config, tmp_path: Path) -> None:
    records = make_records(2500)
    partial_path = tmp_path / f"baseline_{EXP_ID}" / "logs-baseline.jsonl.part"
    sizes_seen: List[int] = []
    serve = paged_logs(records, [])

    def logs(params: Optional[Dict]) -> List[Dict[str, Any]]:
        sizes_seen.append(partial_path.stat().st_size if partial_path.exists() else 0)
        return serve(params)

    with patch("hafnia.platform.experiment.http.fetch", side_effect=fetch_router(logs=logs)[0]):
        path = exp.download_experiment_logs(EXP_ID, tmp_path, cfg=cfg)
    assert sizes_seen[0] == 0
    assert 0 < sizes_seen[1] < sizes_seen[2]
    assert read_jsonl(path) == records
    assert not partial_path.exists()


def test_logs_failed_download_keeps_previous_file(cfg: Config, tmp_path: Path) -> None:
    with patch("hafnia.platform.experiment.http.fetch", side_effect=fetch_router(logs=make_records(3))[0]):
        path = exp.download_experiment_logs(EXP_ID, tmp_path, cfg=cfg)
    serve = paged_logs(make_records(2500), [])

    def logs(params: Optional[Dict]) -> List[Dict[str, Any]]:
        assert params is not None
        if "after" in params:
            raise hafnia_http.HTTPStatusError(502, "bad gateway")
        return serve(params)

    with patch("hafnia.platform.experiment.http.fetch", side_effect=fetch_router(logs=logs)[0]):
        with pytest.raises(hafnia_http.HTTPStatusError):
            exp.download_experiment_logs(EXP_ID, tmp_path, cfg=cfg)
    assert len(read_jsonl(path)) == 3
    assert list(path.parent.iterdir()) == [path]
