import json
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Union
from unittest.mock import MagicMock, patch
from urllib.parse import parse_qs, urlparse

import pytest
import urllib3

from hafnia.platform import mlflow
from hafnia.platform.experiment import EXPERIMENT_INFO_FIELDS
from hafnia_cli.config import Config

EXP_ID = "5e454c0d-fdf1-4d1f-9732-771d7fecd28e"
ORG_ID = "org-123"
PLATFORM = "https://api.hafnia.milestonesys.com"
MLFLOW = "https://mlflow.training.hafnia.milestonesys.com"
API_KEY = "ApiKey client:secret"


@pytest.fixture(autouse=True)
def no_mlflow_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("HAFNIA_MLFLOW_URL", raising=False)


@pytest.fixture
def cfg() -> Config:
    config = MagicMock(spec=Config)
    config.api_key = API_KEY
    config.platform_url = PLATFORM
    config.get_platform_endpoint.return_value = f"{PLATFORM}/api/v1/experiments"
    return config


class FakeResponse:
    def __init__(self, status: int, payload: Any) -> None:
        self.status = status
        self.data = json.dumps(payload).encode("utf-8")


class FakeServers:
    """Routes urllib3 requests of the platform, the experiment API and MLflow."""

    def __init__(
        self,
        name: str = "baseline",
        auth_status: int = 200,
        mlflow_experiments: Optional[List[Dict]] = None,
        runs: Optional[List[Dict]] = None,
        history: Optional[Dict[str, List[List[Dict]]]] = None,
        mlflow_status: int = 200,
        state: str = "EXPERIMENT_SUCCEEDED",
        platform_status: int = 200,
    ) -> None:
        self.name = name
        self.state = state
        self.platform_status = platform_status
        self.auth_status = auth_status
        self.mlflow_experiments = [{"experiment_id": "7"}] if mlflow_experiments is None else mlflow_experiments
        self.runs = runs if runs is not None else [make_run(["loss", "acc"])]
        self.history = history or {}
        self.mlflow_status = mlflow_status
        self.requests: List[Dict[str, Any]] = []

    def request(self, method: str, url: str, **kwargs: Any) -> FakeResponse:
        headers = kwargs.get("headers") or {}
        fields = kwargs.get("fields") or {}
        body = json.loads(kwargs["body"]) if kwargs.get("body") else None
        self.requests.append({"method": method, "url": url, "headers": headers, "fields": fields, "body": body})
        path = urlparse(url).path
        if path == "/training-authentication":
            if self.auth_status != 200:
                return FakeResponse(self.auth_status, {"detail": "no"})
            return FakeResponse(200, {"user_id": "u", "organization_id": ORG_ID, "api_key_id": "k"})
        if path == f"/api/v1/experiments/{EXP_ID}":
            if self.platform_status != 200:
                return FakeResponse(self.platform_status, {"detail": "not found"})
            return FakeResponse(200, platform_record(self.name, self.state))
        if self.mlflow_status != 200:
            return FakeResponse(self.mlflow_status, {"message": "denied"})
        if path.endswith("/experiments/search"):
            return FakeResponse(200, {"experiments": self.mlflow_experiments})
        if path.endswith("/runs/search"):
            return FakeResponse(200, {"runs": self.runs})
        if path.endswith("/metrics/get-history"):
            query = {**{k: v[0] for k, v in parse_qs(urlparse(url).query).items()}, **fields}
            pages = self.history.get(query["metric_key"], [[]])
            index = 0 if "page_token" not in query else int(query["page_token"])
            payload: Dict[str, Any] = {"metrics": pages[index]}
            if index + 1 < len(pages):
                payload["next_page_token"] = str(index + 1)
            return FakeResponse(200, payload)
        raise AssertionError(f"unexpected request {method} {url}")

    @property
    def mlflow_requests(self) -> List[Dict[str, Any]]:
        return [r for r in self.requests if r["url"].startswith(MLFLOW)]


def platform_record(name: str, state: str) -> Dict[str, Any]:
    """What GET /experiments/{id} returns: the allow-listed fields plus ones that must never reach the file."""
    record: Dict[str, Any] = {field: f"value-of-{field}" for field in EXPERIMENT_INFO_FIELDS}
    record.update({"id": EXP_ID, "name": name, "state": state, "error": None, "cost": None})
    record.update(
        {
            "artifact_url": "https://signed.example/artifact?X-Amz-Signature=secret",
            "checkpoints": [{"id": "c1", "filename": "ckpt.pt"}],
            "workspace": "workspace-1",
            "created_by": "user-1",
            "updated_by": "user-2",
        }
    )
    return record


def make_run(metric_keys: List[str]) -> Dict:
    return {
        "info": {"run_id": "run-abc", "status": "FINISHED", "start_time": 1000, "end_time": 2000},
        "data": {
            "params": [{"key": "lr", "value": "0.1"}, {"key": "epochs", "value": "3"}],
            "metrics": [{"key": key, "value": 0.0, "timestamp": 0, "step": 0} for key in metric_keys],
        },
    }


def point(key: str, step: int, value: Union[float, str], timestamp: int) -> Dict:
    return {"key": key, "step": step, "value": value, "timestamp": timestamp}


def run_download(
    servers: FakeServers,
    cfg: Config,
    tmp_path: Path,
    function: Callable[..., Path] = mlflow.download_experiment_metrics,
) -> Path:
    pool = MagicMock()
    pool.request.side_effect = servers.request
    with patch("hafnia.http.urllib3.PoolManager", return_value=pool):
        return function(EXP_ID, tmp_path, cfg=cfg)


def run_info_download(servers: FakeServers, cfg: Config, tmp_path: Path) -> Path:
    return run_download(servers, cfg, tmp_path, function=mlflow.download_experiment_info)


def read_jsonl(path: Path) -> List[Dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def test_url_override_wins(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("HAFNIA_MLFLOW_URL", "https://custom.example/")
    assert mlflow.resolve_mlflow_url("https://anything.test") == "https://custom.example"


def test_url_derived_from_platform_host() -> None:
    assert mlflow.resolve_mlflow_url("https://api.hafnia.milestonesys.com") == MLFLOW
    assert (
        mlflow.resolve_mlflow_url("https://api.staging.projecthafnia.com")
        == "https://mlflow.training.staging.projecthafnia.com"
    )
    assert (
        mlflow.resolve_mlflow_url("https://api.eu.hafnia.milestonesys.com")
        == "https://mlflow.training.eu.hafnia.milestonesys.com"
    )


def test_url_unknown_host_tells_user_to_set_variable() -> None:
    with pytest.raises(ValueError, match="HAFNIA_MLFLOW_URL"):
        mlflow.resolve_mlflow_url("https://platform.example.com")


def test_invalid_id_raises_before_any_request(cfg: Config, tmp_path: Path) -> None:
    servers = FakeServers()
    pool = MagicMock()
    pool.request.side_effect = servers.request
    with patch("hafnia.http.urllib3.PoolManager", return_value=pool):
        with pytest.raises(ValueError, match="not a valid experiment id"):
            mlflow.download_experiment_metrics("x' OR '1'='1", tmp_path, cfg=cfg)
    assert servers.requests == []


def test_training_authentication_403_means_missing_training_service(cfg: Config, tmp_path: Path) -> None:
    servers = FakeServers(auth_status=403)
    with pytest.raises(ValueError, match="Training service"):
        run_download(servers, cfg, tmp_path)
    assert servers.mlflow_requests == []
    assert list(tmp_path.iterdir()) == []


def test_mlflow_403_means_missing_training_service(cfg: Config, tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="Training service"):
        run_download(FakeServers(mlflow_status=403), cfg, tmp_path)
    assert list(tmp_path.iterdir()) == []


def test_mlflow_experiment_missing(cfg: Config, tmp_path: Path) -> None:
    with pytest.raises(ValueError, match=rf"(?s)(?=.*{ORG_ID})(?=.*{EXP_ID})"):
        run_download(FakeServers(mlflow_experiments=[]), cfg, tmp_path)
    assert list(tmp_path.iterdir()) == []


def test_run_not_found(cfg: Config, tmp_path: Path) -> None:
    with pytest.raises(ValueError, match=rf"(?s)(?=.*{ORG_ID})(?=.*{EXP_ID})"):
        run_download(FakeServers(runs=[]), cfg, tmp_path)
    assert list(tmp_path.iterdir()) == []


def test_headers_filters_and_paged_history(cfg: Config, tmp_path: Path) -> None:
    servers = FakeServers(
        history={
            "loss": [[point("loss", 1, 0.9, 10), point("loss", 0, 1.0, 5)], [point("loss", 2, 0.8, 15)]],
            "acc": [[point("acc", 0, 0.1, 5)]],
        }
    )
    path = run_download(servers, cfg, tmp_path)
    assert path == tmp_path / f"baseline_{EXP_ID}" / "metrics-baseline.jsonl"
    assert all(r["headers"]["Authorization"] == API_KEY for r in servers.requests)
    runs_search = next(r for r in servers.requests if r["url"].endswith("/runs/search"))
    assert runs_search["body"]["filter"] == f"tags.organization_id = '{ORG_ID}' AND run_name = '{EXP_ID}'"
    exp_search = next(r for r in servers.requests if r["url"].endswith("/experiments/search"))
    assert exp_search["body"]["filter"] == f"name = '{ORG_ID}'"
    loss_pages = [r for r in servers.mlflow_requests if "loss" in json.dumps(r["fields"]) + r["url"]]
    assert len(loss_pages) == 2
    points = read_jsonl(path)
    assert [p["step"] for p in points if p["key"] == "loss"] == [0, 1, 2]
    assert [p for p in points if p["key"] == "acc"] == [{"key": "acc", "step": 0, "value": 0.1, "timestamp": 5}]


def read_info(path: Path) -> Dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def test_info_has_experiment_run_and_note(cfg: Config, tmp_path: Path) -> None:
    servers = FakeServers(runs=[make_run(["loss"])], history={"loss": [[point("loss", 0, 1.0, 5)]]})
    path = run_info_download(servers, cfg, tmp_path)
    assert path == tmp_path / f"baseline_{EXP_ID}" / "info-baseline.json"
    text = path.read_text(encoding="utf-8")
    assert text.startswith('{\n  "')
    document = json.loads(text)
    assert list(document) == ["experiment", "run", "run_note"]
    assert document["run_note"] is None
    assert document["run"] == {
        "mlflow_run_id": "run-abc",
        "status": "FINISHED",
        "start_time": 1000,
        "end_time": 2000,
        "params": {"lr": "0.1", "epochs": "3"},
    }
    assert set(document["experiment"]) == set(EXPERIMENT_INFO_FIELDS)
    assert document["experiment"]["state"] == "EXPERIMENT_SUCCEEDED"
    assert document["experiment"]["id"] == EXP_ID


def test_info_never_writes_links_checkpoints_or_identifiers(cfg: Config, tmp_path: Path) -> None:
    path = run_info_download(FakeServers(), cfg, tmp_path)
    text = path.read_text(encoding="utf-8")
    for forbidden in ("artifact_url", "X-Amz-Signature", "checkpoints", "ckpt.pt", "workspace", "created_by", "user-1"):
        assert forbidden not in text


def test_info_does_not_request_metric_history(cfg: Config, tmp_path: Path) -> None:
    servers = FakeServers(runs=[make_run(["loss", "acc"])])
    run_info_download(servers, cfg, tmp_path)
    assert not any(r["url"].endswith("/metrics/get-history") for r in servers.requests)
    assert [p.name for p in (tmp_path / f"baseline_{EXP_ID}").iterdir()] == ["info-baseline.json"]


def test_info_without_params(cfg: Config, tmp_path: Path) -> None:
    run = make_run([])
    run["data"]["params"] = []
    document = read_info(run_info_download(FakeServers(runs=[run]), cfg, tmp_path))
    assert document["run"]["params"] == {}
    assert document["run_note"] is None


def test_info_failed_before_training_keeps_the_platform_part(cfg: Config, tmp_path: Path) -> None:
    servers = FakeServers(runs=[], state="EXPERIMENT_FAILED")
    with patch("hafnia.platform.mlflow.user_logger") as user_logger:
        path = run_info_download(servers, cfg, tmp_path)
    document = read_info(path)
    assert document["run"] is None
    assert document["experiment"]["state"] == "EXPERIMENT_FAILED"
    assert "failed before training started" in document["run_note"]
    assert document["run_note"] in user_logger.warning.call_args.args[0]


def test_info_key_without_training_service(cfg: Config, tmp_path: Path) -> None:
    servers = FakeServers(auth_status=403)
    with patch("hafnia.platform.mlflow.user_logger") as user_logger:
        path = run_info_download(servers, cfg, tmp_path)
    document = read_info(path)
    assert document["run"] is None and "Training service" in document["run_note"]
    assert document["experiment"]["id"] == EXP_ID
    assert servers.mlflow_requests == []
    assert "Training service" in user_logger.warning.call_args.args[0]


def test_info_unknown_tracking_address(cfg: Config, tmp_path: Path) -> None:
    cfg.platform_url = "https://platform.example.com"  # type: ignore[misc]
    servers = FakeServers()
    document = read_info(run_info_download(servers, cfg, tmp_path))
    assert document["run"] is None and "HAFNIA_MLFLOW_URL" in document["run_note"]
    assert servers.mlflow_requests == []


def test_info_tracking_service_error_raises_and_writes_nothing(cfg: Config, tmp_path: Path) -> None:
    with pytest.raises(urllib3.exceptions.HTTPError, match="500"):
        run_info_download(FakeServers(mlflow_status=500), cfg, tmp_path)
    assert list(tmp_path.iterdir()) == []


def test_info_platform_error_raises_and_writes_nothing(cfg: Config, tmp_path: Path) -> None:
    servers = FakeServers(platform_status=404)
    with pytest.raises(urllib3.exceptions.HTTPError, match="404"):
        run_info_download(servers, cfg, tmp_path)
    assert servers.mlflow_requests == []
    assert list(tmp_path.iterdir()) == []


def test_info_invalid_id_raises_before_any_request(cfg: Config, tmp_path: Path) -> None:
    servers = FakeServers()
    pool = MagicMock()
    pool.request.side_effect = servers.request
    with patch("hafnia.http.urllib3.PoolManager", return_value=pool):
        with pytest.raises(ValueError, match="not a valid experiment id"):
            mlflow.download_experiment_info("nope", tmp_path, cfg=cfg)
    assert servers.requests == []


def test_metrics_without_run_still_fails_with_the_hint(cfg: Config, tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="failed before training started"):
        run_download(FakeServers(runs=[]), cfg, tmp_path)
    assert list(tmp_path.iterdir()) == []


def test_metrics_write_only_the_points_file(cfg: Config, tmp_path: Path) -> None:
    servers = FakeServers(runs=[make_run(["loss"])], history={"loss": [[point("loss", 0, 1.0, 5)]]})
    path = run_download(servers, cfg, tmp_path)
    assert [p.name for p in path.parent.iterdir()] == ["metrics-baseline.jsonl"]


def test_points_file_is_one_sorted_point_per_line(cfg: Config, tmp_path: Path) -> None:
    servers = FakeServers(
        history={
            "loss": [[point("loss", 1, 0.9, 10), point("loss", 0, 1.0, 5)]],
            "acc": [[point("acc", 0, 0.1, 5)]],
        }
    )
    path = run_download(servers, cfg, tmp_path)
    assert path.name == "metrics-baseline.jsonl"
    assert read_jsonl(path) == [
        {"key": "acc", "step": 0, "value": 0.1, "timestamp": 5},
        {"key": "loss", "step": 0, "value": 1.0, "timestamp": 5},
        {"key": "loss", "step": 1, "value": 0.9, "timestamp": 10},
    ]


def test_run_without_metrics(cfg: Config, tmp_path: Path) -> None:
    path = run_download(FakeServers(runs=[make_run([])]), cfg, tmp_path)
    assert path.read_text(encoding="utf-8") == ""
    assert [p.name for p in path.parent.iterdir()] == ["metrics-baseline.jsonl"]


def test_long_history_is_not_downsampled(cfg: Config, tmp_path: Path) -> None:
    pages: List[List[Dict]] = [
        [point("loss", i, float(i), i) for i in range(start, start + 5000)] for start in (0, 5000, 10000)
    ]
    servers = FakeServers(runs=[make_run(["loss"])], history={"loss": pages})
    path = run_download(servers, cfg, tmp_path)
    assert len(read_jsonl(path)) == 15000


def test_non_finite_last_values_do_not_fail_the_download(cfg: Config, tmp_path: Path) -> None:
    # MLflow's REST JSON writes non-finite metric values as strings.
    servers = FakeServers(
        runs=[make_run(["loss", "acc"])],
        history={"loss": [[point("loss", 0, "NaN", 5)]], "acc": [[point("acc", 0, "Infinity", 5)]]},
    )
    path = run_download(servers, cfg, tmp_path)
    assert {p["value"] for p in read_jsonl(path)} == {"NaN", "Infinity"}
    assert mlflow._summary_of_last_values({"loss": [{"value": "NaN"}], "acc": [{"value": "-Infinity"}]}) == (
        "loss=nan, acc=-inf"
    )


def test_info_invalid_json_from_tracking_service_raises_and_keeps_existing_file(cfg: Config, tmp_path: Path) -> None:
    first = run_info_download(FakeServers(), cfg, tmp_path)
    before = first.read_bytes()
    servers = FakeServers()
    original = servers.request

    def bad_json(method: str, url: str, **kwargs: Any) -> Any:
        response = original(method, url, **kwargs)
        if url.startswith(MLFLOW):
            response.data = b"<html>gateway</html>"
        return response

    servers.request = bad_json  # type: ignore[method-assign]
    with pytest.raises(ValueError) as error:
        run_info_download(servers, cfg, tmp_path)
    assert not isinstance(error.value, mlflow.RunUnavailableError)
    assert first.read_bytes() == before
