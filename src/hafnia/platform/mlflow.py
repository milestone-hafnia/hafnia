import json
import os
from pathlib import Path
from typing import Any, Dict, List, Optional
from urllib.parse import urlparse

import urllib3
from rich.filesize import decimal as format_file_size

from hafnia import http
from hafnia.log import user_logger
from hafnia.platform.experiment import (
    experiment_folder,
    get_experiment,
    sanitize_name,
    stderr_console,
    validate_experiment_id,
    write_json_file,
    write_jsonl_file,
)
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


def resolve_mlflow_url(platform_url: str) -> str:
    override = os.getenv(MLFLOW_URL_ENV_VAR)
    if override:
        return override.rstrip("/")
    host = urlparse(platform_url).hostname or ""
    if host in MLFLOW_URL_BY_PLATFORM_HOST:
        return MLFLOW_URL_BY_PLATFORM_HOST[host]
    raise ValueError(f"The tracking service address for '{platform_url}' is unknown. Set {MLFLOW_URL_ENV_VAR}.")


def _request(method: str, url: str, api_key: str, params: Optional[Dict] = None, body: Optional[Dict] = None) -> Dict:
    headers = {"Authorization": api_key}
    pool = urllib3.PoolManager(retries=urllib3.Retry(3))
    try:
        if body is not None:
            headers["Content-Type"] = "application/json"
            response = pool.request(method, url, body=json.dumps(body), headers=headers)
        else:
            response = pool.request(method, url, fields=params or {}, headers=headers)
        if response.status == 403:
            raise ValueError(NEEDS_TRAINING_SERVICE)
        if response.status != 200:
            raise urllib3.exceptions.HTTPError(
                f"Request failed with status {response.status}: {response.data.decode('utf-8', errors='replace')}"
            )
        return json.loads(response.data.decode("utf-8"))
    finally:
        pool.clear()


def _get_organization_id(cfg: Config) -> str:
    try:
        response = http.fetch(f"{cfg.platform_url}/training-authentication", headers={"Authorization": cfg.api_key})
    except urllib3.exceptions.HTTPError as error:
        if "status 403" in str(error):
            raise ValueError(NEEDS_TRAINING_SERVICE) from error
        raise
    return response["organization_id"]


def _find_run(mlflow_url: str, cfg: Config, organization_id: str, experiment_id: str) -> Dict:
    not_found = f"No tracked run found for experiment {experiment_id} in organization {organization_id}."
    if "'" in organization_id:
        raise ValueError(f"Unexpected organization id '{organization_id}'.")
    experiments = _request(
        "POST",
        f"{mlflow_url}{MLFLOW_API}/experiments/search",
        cfg.api_key,
        body={"filter": f"name = '{organization_id}'", "max_results": 1},
    ).get("experiments", [])
    if not experiments:
        raise ValueError(not_found)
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
        raise ValueError(not_found)
    if len(runs) > 1:
        raise ValueError(f"Found more than one tracked run for experiment {experiment_id}; cannot pick one.")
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
    """'loss=0.12, acc=0.93' with the last value of each metric (the first few metrics only)."""
    last_values = [f"{key}={points[-1]['value']:.6g}" for key, points in metrics.items() if points]
    shown = last_values[:MAX_METRICS_IN_SUMMARY]
    hidden = len(last_values) - len(shown)
    return ", ".join(shown) + (f" (+{hidden} more)" if hidden > 0 else "")


def download_experiment_metrics(experiment_id: str, output_dir: Path = Path("."), cfg: Optional[Config] = None) -> Path:
    """Download the full metric history of an experiment from MLflow.

    Writes `metrics-<name>.jsonl` (one `{key, step, value, timestamp}` point per line) and `run-<name>.json` (run info
    and params) into `<output_dir>/<name>_<id>/` and returns the path of the points file.
    """
    cfg = cfg or Config()
    experiment_id = validate_experiment_id(experiment_id)
    mlflow_url = resolve_mlflow_url(cfg.platform_url)
    organization_id = _get_organization_id(cfg)
    name = get_experiment(experiment_id, cfg=cfg).get("name", "")

    user_logger.info(f"Downloading metrics of experiment {experiment_id}")
    run = _find_run(mlflow_url, cfg, organization_id, experiment_id)
    info, data = run["info"], run.get("data", {})
    run_info = {
        "experiment_id": experiment_id,
        "mlflow_run_id": info["run_id"],
        "status": info.get("status"),
        "start_time": info.get("start_time"),
        "end_time": info.get("end_time"),
        "params": {param["key"]: param["value"] for param in data.get("params", [])},
    }
    metrics: Dict[str, List[Dict[str, Any]]] = {}
    with stderr_console().status("Reading metric history") as status:
        for key in sorted({metric["key"] for metric in data.get("metrics", [])}):
            status.update(f"Reading metric history: {key}")
            metrics[key] = _metric_history(mlflow_url, cfg, info["run_id"], key)

    folder = experiment_folder(output_dir, name, experiment_id)
    stem = sanitize_name(name)
    points_path = write_jsonl_file(
        folder / f"metrics-{stem}.jsonl",
        ({"key": key, **point} for key, points in metrics.items() for point in points),
    )
    run_path = write_json_file(folder / f"run-{stem}.json", run_info)
    n_points = sum(len(points) for points in metrics.values())
    user_logger.info(
        f"Saved {n_points} points of {len(metrics)} metrics ({format_file_size(points_path.stat().st_size)}) "
        f"to {points_path} and the run info to {run_path}"
    )
    if metrics:
        user_logger.info(f"Last values: {_summary_of_last_values(metrics)}")
    return points_path
