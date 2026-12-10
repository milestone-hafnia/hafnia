import os
from pathlib import Path
from typing import Any, Dict, List, NamedTuple, Optional, Tuple
from urllib.parse import urlparse

from rich.filesize import decimal as format_file_size

from hafnia import http
from hafnia.log import user_logger
from hafnia.platform.experiment import (
    experiment_folder,
    get_experiment,
    sanitize_name,
    select_experiment_info,
    stderr_console,
    validate_experiment_id,
)
from hafnia.utils import save_json, save_jsonl
from hafnia_cli.config import Config

MLFLOW_URL_ENV_VAR = "HAFNIA_MLFLOW_URL"
MLFLOW_URL_BY_PLATFORM_HOST = {
    "api.hafnia.milestonesys.com": "https://mlflow.training.hafnia.milestonesys.com",
    "api.staging.projecthafnia.com": "https://mlflow.training.staging.projecthafnia.com",
}
MLFLOW_API = "/api/2.0/mlflow"
HISTORY_PAGE_SIZE = 25000
MAX_METRICS_IN_SUMMARY = 10
NEEDS_TRAINING_SERVICE = (
    "Your API key is not allowed to read tracking results. Create an API key that includes the Training service "
    "(Training aaS) and configure it with 'hafnia configure'."
)


class RunUnavailableError(ValueError):
    """The tracked run cannot be used (no run, no Training service, unknown tracking address).

    Other failures, such as an invalid JSON body from a service, are not this error and propagate.
    """


def resolve_mlflow_url(platform_url: str) -> str:
    override = os.getenv(MLFLOW_URL_ENV_VAR)
    if override:
        return override.rstrip("/")
    host = urlparse(platform_url).hostname or ""
    if host in MLFLOW_URL_BY_PLATFORM_HOST:
        return MLFLOW_URL_BY_PLATFORM_HOST[host]
    raise RunUnavailableError(
        f"The tracking service address for '{platform_url}' is unknown. Set {MLFLOW_URL_ENV_VAR}."
    )


def _request(method: str, url: str, api_key: str, params: Optional[Dict] = None, body: Optional[Dict] = None) -> Dict:
    """GET or POST to the tracking service. A 403 means the key lacks the Training service."""
    headers = {"Authorization": api_key}
    try:
        if method == "POST":
            return http.post(url, headers=headers, data=body or {})
        return http.fetch(url, headers=headers, params=params)
    except http.HTTPStatusError as error:
        if error.status == 403:
            raise RunUnavailableError(NEEDS_TRAINING_SERVICE) from error
        raise


def _get_organization_id(cfg: Config) -> str:
    try:
        response = http.fetch(f"{cfg.platform_url}/training-authentication", headers={"Authorization": cfg.api_key})
    except http.HTTPStatusError as error:
        if error.status == 403:
            raise RunUnavailableError(NEEDS_TRAINING_SERVICE) from error
        raise
    return response["organization_id"]


def _find_run(mlflow_url: str, cfg: Config, organization_id: str, experiment_id: str) -> Dict:
    not_found = (
        f"No tracked run found for experiment {experiment_id} in organization {organization_id}. "
        "The experiment may have failed before training started."
    )
    if "'" in organization_id:
        raise RunUnavailableError(f"Unexpected organization id '{organization_id}'.")
    experiments = _request(
        "POST",
        f"{mlflow_url}{MLFLOW_API}/experiments/search",
        cfg.api_key,
        body={"filter": f"name = '{organization_id}'", "max_results": 1},
    ).get("experiments", [])
    if not experiments:
        raise RunUnavailableError(not_found)
    runs = _request(
        "POST",
        f"{mlflow_url}{MLFLOW_API}/runs/search",
        cfg.api_key,
        body={
            "experiment_ids": [experiments[0]["experiment_id"]],
            "filter": f"tags.organization_id = '{organization_id}' AND run_name = '{experiment_id}'",
            "max_results": 2,
        },
    ).get("runs", [])
    if not runs:
        raise RunUnavailableError(not_found)
    if len(runs) > 1:
        raise RunUnavailableError(f"Found more than one tracked run for experiment {experiment_id}; cannot pick one.")
    return runs[0]


def _metric_history(mlflow_url: str, cfg: Config, run_id: str, metric_key: str) -> List[Dict[str, Any]]:
    points: List[Dict[str, Any]] = []
    params: Dict[str, Any] = {"run_id": run_id, "metric_key": metric_key, "max_results": HISTORY_PAGE_SIZE}
    while True:
        page = _request("GET", f"{mlflow_url}{MLFLOW_API}/metrics/get-history", cfg.api_key, params=params)
        points.extend({"step": m["step"], "value": m["value"], "timestamp": m["timestamp"]} for m in page["metrics"])
        next_token = page.get("next_page_token")
        if not next_token:
            break
        params = {**params, "page_token": next_token}
    return sorted(points, key=lambda p: (p["step"], p["timestamp"]))


def _summary_of_last_values(metrics: Dict[str, List[Dict[str, Any]]]) -> str:
    """'loss=0.12, acc=0.93' with the last value of each metric (the first few metrics only).

    MLflow's REST JSON writes non-finite values as strings ('NaN', 'Infinity'); float() reads those.
    """
    last_values = [f"{key}={float(points[-1]['value']):.6g}" for key, points in metrics.items() if points]
    shown = last_values[:MAX_METRICS_IN_SUMMARY]
    hidden = len(last_values) - len(shown)
    return ", ".join(shown) + (f" (+{hidden} more)" if hidden > 0 else "")


class TrackedRun(NamedTuple):
    experiment_id: str
    name: str
    mlflow_url: str
    run: Dict


def _find_tracked_run(experiment_id: str, cfg: Config) -> Tuple[str, Dict]:
    """(tracking service url, MLflow run) of an experiment. Raises RunUnavailableError when the run cannot be reached or found."""
    mlflow_url = resolve_mlflow_url(cfg.platform_url)
    organization_id = _get_organization_id(cfg)
    return mlflow_url, _find_run(mlflow_url, cfg, organization_id, experiment_id)


def _lookup_run(experiment_id: str, cfg: Config) -> TrackedRun:
    """Strict lookup for `download_experiment_metrics`: a missing run is an error."""
    experiment_id = validate_experiment_id(experiment_id)
    name = get_experiment(experiment_id, cfg=cfg).get("name", "")
    mlflow_url, run = _find_tracked_run(experiment_id, cfg)
    return TrackedRun(experiment_id, name, mlflow_url, run)


def _run_info(run: Dict) -> Dict[str, Any]:
    info, data = run["info"], run.get("data", {})
    return {
        "mlflow_run_id": info["run_id"],
        "status": info.get("status"),
        "start_time": info.get("start_time"),
        "end_time": info.get("end_time"),
        "params": {param["key"]: param["value"] for param in data.get("params", [])},
    }


def download_experiment_info(experiment_id: str, output_dir: Path = Path("."), cfg: Optional[Config] = None) -> Path:
    """Download the info of an experiment: the platform record plus the MLflow run, without any metric history.

    Writes `info-<name>.json` with the keys `experiment` (allow-listed platform fields), `run` and `run_note` into
    `<output_dir>/<name>_<id>/` and returns its path. When the run cannot be used (the experiment failed before training
    started, the key lacks the Training service, unknown tracking address) `run` is null and `run_note` says why; the
    note is also logged as a warning. Platform and tracking-service errors still raise.
    """
    cfg = cfg or Config()
    experiment_id = validate_experiment_id(experiment_id)
    experiment = get_experiment(experiment_id, cfg=cfg)
    name = experiment.get("name", "")

    user_logger.info(f"Downloading info of experiment {experiment_id}")
    run_info: Optional[Dict[str, Any]] = None
    run_note: Optional[str] = None
    try:
        with stderr_console().status("Looking up the tracked run"):
            _, run = _find_tracked_run(experiment_id, cfg)
        run_info = _run_info(run)
    except RunUnavailableError as error:
        run_note = str(error)
        user_logger.warning(f"No run info in the file: {run_note}")

    folder = experiment_folder(output_dir, name, experiment_id)
    document = {"experiment": select_experiment_info(experiment), "run": run_info, "run_note": run_note}
    path = save_json(folder / f"info-{sanitize_name(name)}.json", document)
    state = experiment.get("state")
    if run_info is None:
        user_logger.info(f"Saved info (state {state}, no run info) to {path}")
    else:
        user_logger.info(
            f"Saved info (state {state}, run {run_info['status']}, {len(run_info['params'])} params) to {path}"
        )
    return path


def download_experiment_metrics(experiment_id: str, output_dir: Path = Path("."), cfg: Optional[Config] = None) -> Path:
    """Download the full metric history of an experiment from MLflow.

    Writes `metrics-<name>.jsonl` (one `{key, step, value, timestamp}` point per line) into
    `<output_dir>/<name>_<id>/` and returns its path. The run info is `download_experiment_info`.
    """
    cfg = cfg or Config()
    user_logger.info(f"Downloading metrics of experiment {experiment_id}")
    with stderr_console().status("Looking up the tracked run"):
        tracked = _lookup_run(experiment_id, cfg)
    run_id = tracked.run["info"]["run_id"]
    metrics: Dict[str, List[Dict[str, Any]]] = {}
    with stderr_console().status("Reading metric history") as status:
        for key in sorted({metric["key"] for metric in tracked.run.get("data", {}).get("metrics", [])}):
            status.update(f"Reading metric history: {key}")
            metrics[key] = _metric_history(tracked.mlflow_url, cfg, run_id, key)

    folder = experiment_folder(output_dir, tracked.name, tracked.experiment_id)
    path = save_jsonl(
        folder / f"metrics-{sanitize_name(tracked.name)}.jsonl",
        ({"key": key, **point} for key, points in metrics.items() for point in points),
    )
    n_points = sum(len(points) for points in metrics.values())
    user_logger.info(
        f"Saved {n_points} points of {len(metrics)} metrics ({format_file_size(path.stat().st_size)}) to {path}"
    )
    if metrics:
        user_logger.info(f"Last values: {_summary_of_last_values(metrics)}")
    return path
