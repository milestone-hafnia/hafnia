import json
import re
import uuid
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional

import urllib3
from rich.console import Console
from rich.filesize import decimal as format_file_size

from hafnia import http
from hafnia.log import user_logger
from hafnia.utils import pretty_print_list_as_table, timed
from hafnia_cli.config import Config


@timed("Creating experiment.")
def create_experiment(
    experiment_name: str,
    dataset_recipe_id: str,
    trainer_id: str,
    exec_cmd: str,
    environment_id: str,
    cfg: Optional[Config] = None,
) -> Dict:
    cfg = cfg or Config()
    endpoint = cfg.get_platform_endpoint("experiments")
    headers = {"Authorization": cfg.api_key}
    response = http.post(
        endpoint,
        headers=headers,
        data={
            "name": experiment_name,
            "trainer": trainer_id,
            "dataset_recipe": dataset_recipe_id,
            "command": exec_cmd,
            "environment": environment_id,
        },
    )
    return response


@timed("Fetching environment info.")
def get_environments(cfg: Optional[Config] = None) -> List[Dict]:
    cfg = cfg or Config()
    endpoint = cfg.get_platform_endpoint("experiment_environments")
    headers = {"Authorization": cfg.api_key}
    envs: List[Dict] = http.fetch(endpoint, headers=headers)  # type: ignore

    if not isinstance(envs, list):
        raise ValueError(f"Expected list of environments from API, got: {envs}")

    # Endpoint does not support sorting; sort client-side by the platform-provided 'order' field
    # so callers can rely on a stable, intentional ordering (e.g. the first entry is the default).
    envs.sort(key=lambda env: env.get("order") if env.get("order") is not None else float("inf"))  # type: ignore
    return envs


def pretty_print_training_environments(envs: List[Dict]) -> None:
    ENV_FIELDS = {
        "Name": "name",
        "Instance": "instance",
        "GPU": "gpu",
        "GPU Count": "gpu_count",
        "GPU RAM": "vram",
        "CPU": "cpu",
        "CPU Count": "cpu_count",
        "RAM": "ram",
    }
    pretty_print_list_as_table(
        table_title="Available Training Environments",
        dict_items=envs,
        column_name_to_key_mapping=ENV_FIELDS,
    )


def get_exp_environment_id_from_name(name: str, cfg: Optional[Config] = None) -> str:
    envs = get_environments(cfg=cfg)

    for env in envs:
        if env["name"] == name:
            return env["id"]

    pretty_print_training_environments(envs)

    available_envs = [env["name"] for env in envs]

    raise ValueError(f"Environment '{name}' not found. Available environments are: {available_envs}")


@timed("Fetching experiment list.")
def get_experiments(
    cfg: Optional[Config] = None,
    ordering: str = "-created_at",
    limit: int = 1000,
    search: Optional[str] = None,
) -> List[Dict[str, str]]:
    """List available experiments on the Hafnia platform."""
    cfg = cfg or Config()
    endpoint = cfg.get_platform_endpoint("experiments")
    params = {"page_size": limit, "ordering": ordering}
    if search:
        params["search"] = search

    headers = {"Authorization": cfg.api_key}
    response: Dict = http.fetch(endpoint, headers=headers, params=params)
    experiments = response.get("data", [])
    return experiments


def pretty_print_experiments(experiments: List[Dict]) -> None:
    EXPERIMENT_FIELDS = {
        "ID": "id",
        "Name": "name",
        "State": "state",
        "Created At": "created_at",
        "Description": "description",
    }
    pretty_print_list_as_table(
        table_title="Available Experiments (most recent first)",
        dict_items=experiments,
        column_name_to_key_mapping=EXPERIMENT_FIELDS,
    )


EXPERIMENT_SUCCEEDED = "EXPERIMENT_SUCCEEDED"
LOGS_PAGE_SIZE = 1000
MAX_NAME_LENGTH = 100
EXPERIMENT_JSONL_FIELDS = ("id", "name", "state", "created_at", "description")
# What `download-info` writes of the platform record. An allow-list on purpose: the API also returns `artifact_url`
# (a signed link), `checkpoints` and user/workspace ids, which must not end up in a file.
EXPERIMENT_INFO_FIELDS = (
    "id",
    "name",
    "description",
    "state",
    "status_headline",
    "error",
    "command",
    "dataset_recipe",
    "environment",
    "tier",
    "created_at",
    "training_started_at",
    "training_finished_at",
    "training_duration_seconds",
    "cost",
    "credits_consumed",
)


def validate_experiment_id(experiment_id: str) -> str:
    try:
        return str(uuid.UUID(experiment_id))
    except ValueError:
        raise ValueError(f"'{experiment_id}' is not a valid experiment id (expected a UUID).") from None


def sanitize_name(name: str) -> str:
    """Same rule the backend uses for download names, cut to a safe length; never empty."""
    cleaned = re.sub(r"[^\w.\-]", "_", name, flags=re.ASCII).strip("_")[:MAX_NAME_LENGTH]
    return cleaned or "experiment"


def experiment_folder(output_dir: Path, name: str, experiment_id: str) -> Path:
    """Folder `<output_dir>/<name>_<id>`: experiment names are not unique, ids are."""
    return Path(output_dir) / f"{sanitize_name(name)}_{experiment_id}"


def stderr_console() -> Console:
    """Progress is drawn on stderr, so stdout stays free for the written path."""
    return Console(stderr=True)


def write_jsonl_file(path: Path, records: Iterable[Any]) -> Path:
    """Writes one compact JSON object per line."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="\n") as file:
        for record in records:
            file.write(json.dumps(record, ensure_ascii=False) + "\n")
    return path


def write_json_file(path: Path, document: Any) -> Path:
    """Writes one indented JSON document."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="\n") as file:
        file.write(json.dumps(document, indent=2, ensure_ascii=False))
    return path


def format_experiments_jsonl(experiments: List[Dict]) -> str:
    """One JSON object per experiment per line, with the fields of the experiment table."""
    return "\n".join(
        json.dumps({field: experiment.get(field) for field in EXPERIMENT_JSONL_FIELDS}, ensure_ascii=False)
        for experiment in experiments
    )


def select_experiment_info(experiment: Dict) -> Dict:
    """Only the allow-listed fields of the platform's experiment record."""
    return {field: experiment.get(field) for field in EXPERIMENT_INFO_FIELDS}


def get_experiment(experiment_id: str, cfg: Optional[Config] = None) -> Dict:
    cfg = cfg or Config()
    experiment_id = validate_experiment_id(experiment_id)
    endpoint = f"{cfg.get_platform_endpoint('experiments')}/{experiment_id}"
    return http.fetch(endpoint, headers={"Authorization": cfg.api_key})


def download_experiment_model(experiment_id: str, output_dir: Path = Path("."), cfg: Optional[Config] = None) -> Path:
    """Download the trained model of a succeeded experiment into `<output_dir>/<name>_<id>/`."""
    cfg = cfg or Config()
    experiment_id = validate_experiment_id(experiment_id)
    experiment = get_experiment(experiment_id, cfg=cfg)
    state = experiment.get("state")
    if state != EXPERIMENT_SUCCEEDED:
        raise ValueError(
            f"Experiment {experiment_id} is in state '{state}'; a model exists only after {EXPERIMENT_SUCCEEDED}."
        )

    endpoint = f"{cfg.get_platform_endpoint('experiments')}/{experiment_id}/model"
    try:
        response = http.fetch(endpoint, headers={"Authorization": cfg.api_key})
    except urllib3.exceptions.HTTPError as error:
        if "status 404" in str(error):
            raise ValueError(f"Experiment {experiment_id} succeeded but produced no model.") from error
        raise
    folder = experiment_folder(output_dir, experiment.get("name", ""), experiment_id)
    user_logger.info(f"Downloading model of experiment {experiment_id}")
    path = http.download_file(response["path"], folder, console=stderr_console())
    user_logger.info(f"Saved model ({format_file_size(path.stat().st_size)}) to {path}")
    return path


def download_experiment_logs(experiment_id: str, output_dir: Path = Path("."), cfg: Optional[Config] = None) -> Path:
    """Download all log records of an experiment (any state) as JSON Lines into `<output_dir>/<name>_<id>/`."""
    cfg = cfg or Config()
    experiment_id = validate_experiment_id(experiment_id)
    experiment = get_experiment(experiment_id, cfg=cfg)
    name = experiment.get("name", "")

    endpoint = f"{cfg.get_platform_endpoint('experiments')}/{experiment_id}/logs"
    headers = {"Authorization": cfg.api_key}
    records: List[Dict] = []
    params: Dict[str, Any] = {"order": "asc", "limit": LOGS_PAGE_SIZE}
    user_logger.info(f"Downloading logs of experiment {experiment_id}")
    with stderr_console().status("Downloading logs: 0 records") as status:
        while True:
            page = http.fetch(endpoint, headers=headers, params=params)
            records.extend(page)  # type: ignore[arg-type]
            status.update(f"Downloading logs: {len(records)} records")
            if len(page) < LOGS_PAGE_SIZE:  # type: ignore[arg-type]
                break
            params = {"order": "asc", "limit": LOGS_PAGE_SIZE, "after": page[-1]["created_at"]}  # type: ignore[index]

    folder = experiment_folder(output_dir, name, experiment_id)
    path = write_jsonl_file(folder / f"logs-{sanitize_name(name)}.jsonl", records)
    user_logger.info(f"Saved {len(records)} log records ({format_file_size(path.stat().st_size)}) to {path}")
    return path
