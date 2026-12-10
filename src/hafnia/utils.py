import gzip
import hashlib
import json
import os
import re
import subprocess
import time
import zipfile
from collections.abc import Sized
from datetime import datetime
from functools import wraps
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, Iterator, List, Optional, Tuple
from zipfile import ZipFile

import more_itertools
import pathspec
import rich
import seedir
from rich import print as rprint
from rich.progress import (
    BarColumn,
    MofNCompleteColumn,
    Progress,
    TextColumn,
    TimeElapsedColumn,
    TimeRemainingColumn,
)

from hafnia.log import sys_logger, user_logger

PATH_DATA = Path("./.data")
PATH_DATASETS = PATH_DATA / "datasets"
PATH_DATASET_RECIPES = PATH_DATA / "dataset_recipes"
PATH_TRAINER_PACKAGES = PATH_DATA / "trainers"
FILENAME_HAFNIAIGNORE = ".hafniaignore"
# Patterns that must be excluded from a trainer package. Files matching these patterns are rarely needed to
# run the trainer, but they slow down the platform's trainer package security scanner and are a common source of
# false alarms - which may block the trainer package from being used. Values describe why the pattern is blocked.
BLOCKED_TRAINER_PACKAGE_PATTERNS: Dict[str, str] = {
    ".git/": "Git history and objects.",
    ".data/": "Local datasets and experiment outputs.",
    "tests/": "Test code is not used for training.",
    "__pycache__/": "Compiled Python bytecode.",
    "*_cache/": "Tool caches (e.g. '.pytest_cache', '.mypy_cache', '.ruff_cache').",
    "**.egg-info/": "Python packaging metadata.",
    ".venv/": "Virtual environment with third-party packages. Dependencies are installed on the platform instead.",
    "venv/": "Virtual environment with third-party packages. Dependencies are installed on the platform instead.",
    ".tox/": "tox test environments.",
    ".nox/": "nox test environments.",
    ".eggs/": "Python packaging build dependencies.",
    "dist/": "Built Python distributions (wheels, sdists).",
    "htmlcov/": "Code coverage HTML reports.",
    ".coverage": "Code coverage data.",
    ".ipynb_checkpoints/": "Jupyter notebook autosave checkpoints.",
    ".github/": "CI/CD workflows are not used for training.",
    "node_modules/": "Third-party JavaScript packages.",
    "wandb/": "Local Weights & Biases run logs.",
    "mlruns/": "Local MLflow run logs.",
    "mlflow.db": "Local MLflow tracking database.",
    "lightning_logs/": "Local PyTorch Lightning run logs.",
}
DEFAULT_IGNORE_SPECIFICATION = [
    *BLOCKED_TRAINER_PACKAGE_PATTERNS,
    "*.jpg",  # Common image formats that are large and unnecessary for training.
    "*.png",  # Common image formats that are large and unnecessary for training.
    "*.py[cod]",  # Compiled Python bytecode files.
    ".vscode",  # VS Code settings folder that may contain secrets (e.g. API keys, tokens, passwords).
    "trainer.zip",  # Trainer package itself in the trainer package.
    ".env",  # Environment file that commonly holds secrets (API keys, tokens, passwords).
    ".env.*",  # Environment files (e.g. '.env.local', '.env.prod') that commonly hold secrets.
]


def timed(label: str):
    """
    Decorator factory that allows custom labels for timing.
    Usage: @timed("Custom Operation")
    """

    def decorator(func: Callable) -> Callable:
        @wraps(func)
        def wrapper(*args, **kwargs) -> Any:
            operation_label = label or func.__name__
            tik = time.perf_counter()
            try:
                return func(*args, **kwargs)
            except Exception as e:
                sys_logger.error(f"{operation_label} failed: {e}")
                raise  # Re-raise the exception after logging
            finally:
                elapsed = time.perf_counter() - tik
                sys_logger.debug(f"{operation_label} took {elapsed:.2f} seconds.")

        return wrapper

    return decorator


def get_path_dataset_gallery_images(dataset_name: str) -> Path:
    return PATH_DATASETS / dataset_name / "gallery_images"


def get_path_hafnia_cache() -> Path:
    return Path.home() / "hafnia"


def get_path_torchvision_downloads() -> Path:
    return get_path_hafnia_cache() / "torchvision_downloads"


def get_path_public_dataset_downloads() -> Path:
    return get_path_hafnia_cache() / "public_dataset_downloads"


def get_path_hafnia_conversions() -> Path:
    return get_path_hafnia_cache() / "hafnia_conversions"


def now_as_str() -> str:
    """Get the current date and time as a string."""
    return datetime.now().strftime("%Y-%m-%dT%H-%M-%S")


def get_trainer_package_path(trainer_name: str) -> Path:
    now = now_as_str()
    path_trainer = PATH_TRAINER_PACKAGES / f"{trainer_name}_{now}.zip"
    return path_trainer


def filter_trainer_package_files(trainer_path: Path, path_ignore_file: Optional[Path] = None) -> Iterator:
    path_ignore_file = path_ignore_file or trainer_path / FILENAME_HAFNIAIGNORE
    if not path_ignore_file.exists():
        ignore_specification_lines = DEFAULT_IGNORE_SPECIFICATION
        user_logger.info(
            f"No '{FILENAME_HAFNIAIGNORE}' was file found. Files are excluded using the default ignore patterns.\n"
            f"\tDefault ignore patterns: {DEFAULT_IGNORE_SPECIFICATION}\n"
            f"Add a '{FILENAME_HAFNIAIGNORE}' file to the root folder to make custom ignore patterns."
        )
    else:
        ignore_specification_lines = Path(path_ignore_file).read_text().splitlines()
    ignore_specification = pathspec.GitIgnoreSpec.from_lines(ignore_specification_lines)
    include_files = ignore_specification.match_tree(trainer_path, negate=True)
    return include_files


def find_blocked_trainer_package_files(files: Iterable[str]) -> Dict[str, List[str]]:
    """Returns a mapping from each blocked pattern to the files (relative paths) matching it."""
    files = sorted(Path(f).as_posix() for f in files)
    blocked_files: Dict[str, List[str]] = {}
    for pattern in BLOCKED_TRAINER_PACKAGE_PATTERNS:
        spec = pathspec.GitIgnoreSpec.from_lines([pattern])
        matched_files = [f for f in files if spec.match_file(f)]
        if len(matched_files) > 0:
            blocked_files[pattern] = matched_files
    return blocked_files


def check_trainer_package_files(files: Iterable[str], trainer_path: Path, max_files_shown: int = 3) -> None:
    blocked_files = find_blocked_trainer_package_files(files)
    if len(blocked_files) == 0:
        return

    lines = []
    for pattern, matched_files in blocked_files.items():
        examples = ", ".join(f"'{f}'" for f in matched_files[:max_files_shown])
        if len(matched_files) > max_files_shown:
            examples += f", ... ({len(matched_files)} files in total)"
        lines.append(f"  - '{pattern}': {BLOCKED_TRAINER_PACKAGE_PATTERNS[pattern]}\n      Matched files: {examples}")
    patterns_to_add = "\n".join(f"    {pattern}" for pattern in blocked_files)
    raise ValueError(
        f"The trainer package '{trainer_path}' contains files that should not be part of a trainer package:\n"
        + "\n".join(lines)
        + "\n\nWhy: The platform scans trainer packages for security vulnerabilities before they can be used. "
        "Unnecessary files (e.g. virtual environments, tests and caches) make the scan slower and trigger "
        "false alarms that may block your trainer package from being used.\n\n"
        f"Fix: Add the following lines to the '{FILENAME_HAFNIAIGNORE}' file in '{trainer_path}':\n"
        f"{patterns_to_add}\n\n"
        "If these files are required by your trainer, bypass this check with 'allow_blocked_files=True' "
        "(SDK) or '--allow-blocked-files' (CLI). We strongly recommend not including these files. Some of them "
        "are removed automatically by the platform, which may cause unexpected errors when the trainer runs."
    )


@timed("Create trainer package zip file")
def create_trainer_package_zip_file(
    recipe_path: Path,
    output_path: Optional[Path] = None,
    path_ignore_file: Optional[Path] = None,
    allow_blocked_files: bool = False,
) -> Tuple[Path, List[Path]]:
    """
    Creates a trainer package zip file from 'recipe_path', excluding files matching the '.hafniaignore' file.

    Raises 'ValueError' if the package contains files matching
    'BLOCKED_TRAINER_PACKAGE_PATTERNS' (e.g. '.venv' or 'tests'). Set 'allow_blocked_files=True' to
    explicitly bypass this check.
    """
    recipe_zip_path = output_path or recipe_path / "trainer.zip"
    assert recipe_zip_path.suffix == ".zip", "Output path must be a zip file"

    user_logger.info(f" Creating zip archive of '{recipe_path}'")
    include_files = list(filter_trainer_package_files(recipe_path, path_ignore_file))
    if allow_blocked_files:
        blocked_files = find_blocked_trainer_package_files(include_files)
        if len(blocked_files) > 0:
            user_logger.warning(
                f"Blocked files check bypassed. Trainer package includes files matching: {list(blocked_files)}"
            )
    else:
        check_trainer_package_files(include_files, trainer_path=recipe_path)

    recipe_zip_path.parent.mkdir(parents=True, exist_ok=True)
    included_files = []
    with ZipFile(recipe_zip_path, "w", compression=zipfile.ZIP_STORED, allowZip64=True) as zip_ref:
        for str_filepath in include_files:
            full_path = recipe_path / str_filepath
            zip_ref.write(full_path, Path(str_filepath).as_posix())
            included_files.append(full_path)
    show_trainer_package_content(recipe_zip_path)

    return recipe_zip_path, included_files


def archive_dir(
    recipe_path: Path,
    output_path: Optional[Path] = None,
    path_ignore_file: Optional[Path] = None,
    allow_blocked_files: bool = False,
) -> Tuple[Path, List[Path]]:
    """Deprecated: Use 'create_trainer_package_zip_file' instead."""
    raise RuntimeError(
        "'archive_dir' has been renamed. Use 'create_trainer_package_zip_file' instead. "
        "'archive_dir' will be removed in a future version of the SDK."
    )


def size_human_readable(size_bytes: int, suffix="B") -> str:
    size_value = float(size_bytes)
    for unit in ("", "Ki", "Mi", "Gi", "Ti", "Pi", "Ei", "Zi"):
        if abs(size_value) < 1024.0:
            return f"{size_value:3.1f} {unit}{suffix}"
        size_value /= 1024.0
    return f"{size_value:.1f}Yi{suffix}"


def show_trainer_package_content(recipe_path: Path, style: str = "emoji", depth_limit: int = 3) -> None:
    def scan(parent: seedir.FakeDir, path: zipfile.Path, depth: int = 0) -> None:
        if depth >= depth_limit:
            return
        for child in path.iterdir():
            if child.is_dir():
                folder = seedir.FakeDir(child.name)
                scan(folder, child, depth + 1)
                folder.parent = parent
            else:
                parent.create_file(child.name)

    recipe = seedir.FakeDir("recipe")
    scan(recipe, zipfile.Path(recipe_path))
    rprint(recipe.seedir(sort=True, first="folders", style=style, printout=False))
    user_logger.info(f"Recipe size: {size_human_readable(os.path.getsize(recipe_path))}. Max size 2 GiB")


def get_dataset_path_in_hafnia_cloud() -> Path:
    if not is_hafnia_cloud_job():
        user_logger.error(
            f"The function '{get_dataset_path_in_hafnia_cloud.__name__}' should only be called, when "
            "running in HAFNIA cloud environment (HAFNIA_CLOUD-environment variable have been defined)"
        )

    return Path(os.getenv("MDI_DATASET_DIR", "/opt/ml/input/data/training"))


def is_hafnia_cloud_job() -> bool:
    """Check if the current job is running in HAFNIA cloud environment."""
    return os.getenv("HAFNIA_CLOUD", "false").lower() == "true"


def pascal_to_snake_case(name: str) -> str:
    """
    Convert PascalCase to snake_case.
    """
    return "".join(["_" + char.lower() if char.isupper() else char for char in name]).lstrip("_")


def snake_to_pascal_case(name: str) -> str:
    """
    Convert snake_case to PascalCase.
    """
    return "".join(word.capitalize() for word in name.split("_"))


def hash_from_string(s: str) -> str:
    return hashlib.md5(s.encode("utf-8")).hexdigest()


def pretty_print_list_as_table(
    table_title: str,
    dict_items: List[Dict],
    column_name_to_key_mapping: Dict,
) -> None:
    """
    Pretty print a list of dictionary elements as a table.
    """

    table = rich.table.Table(title=table_title)
    for i_dict, dictionary in enumerate(dict_items):
        if i_dict == 0:
            for column_name, _ in column_name_to_key_mapping.items():
                table.add_column(column_name, justify="left", style="cyan", no_wrap=True)
        row = [str(dictionary.get(field, "")) for field in column_name_to_key_mapping.values()]
        table.add_row(*row)

    rich.print(table)


def is_hafnia_configured() -> bool:
    """
    Check if Hafnia is configured by verifying if the API key is set.
    """
    from hafnia_cli.config import Config

    return Config().is_configured()


def remove_duplicates_preserve_order(seq: Iterable) -> List:
    """
    Remove duplicates from a list while preserving the order of elements.
    """
    return list(more_itertools.unique_everseen(seq))


def save_compressed_json(path: Path, data: Dict) -> Path:
    as_json_text = json.dumps(data)
    with gzip.open(path, "wt", encoding="utf-8") as f:
        f.write(as_json_text)
    return path


def read_compressed_json(path: Path) -> Dict:
    with gzip.open(path, "rt", encoding="utf-8") as f:
        data_as_json_str = f.read()
    data = json.loads(data_as_json_str)
    return data


def save_json(path: Path, data: Any, indent: Optional[int] = 2) -> Path:
    """Writes `data` as one UTF-8 JSON document (indented by default). Creates missing parent folders."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="\n") as file:
        file.write(json.dumps(data, indent=indent, ensure_ascii=False))
    return path


def save_jsonl(path: Path, records: Iterable[Any]) -> Path:
    """Writes one compact JSON object per line (JSON Lines). Creates missing parent folders."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="\n") as file:
        for record in records:
            file.write(json.dumps(record, ensure_ascii=False) + "\n")
    return path


def is_image_file(file_path: Path) -> bool:
    image_extensions = (".jpg", ".jpeg", ".png", ".bmp", ".tiff", ".tif", ".gif")
    return file_path.suffix.lower() in image_extensions


def progress_bar(sequence: Iterable, total: Optional[int] = None, description: str = "Working...") -> Iterable:
    """
    Progress bar showing number of iterations being processed with ETA and elapsed time.

    Example usage:

    ```python
    items = list(range(1000))
    for item in progress_bar(items, description="Processing..."):
        time.sleep(0.02)
    ```
    Processing... ━━━━━━━━━╸━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━  245/1000 ETA: 0:00:16 | Elapsed: 0:00:05
    """
    progress_bar = Progress(
        TextColumn("{task.description}"),
        BarColumn(),
        MofNCompleteColumn(),
        TextColumn("ETA:"),
        TimeRemainingColumn(),
        TextColumn("| Elapsed:"),
        TimeElapsedColumn(),
    )

    if total is None:
        total = len(sequence) if isinstance(sequence, Sized) else None
    with progress_bar as progress:
        task = progress.add_task(description, total=total)
        for item in sequence:
            yield item
            progress.update(task, advance=1)


def title_to_name(title: str) -> str:
    """
    Convert a human-readable title to a machine-friendly name.

    Lowercases the string, replaces whitespace with underscores, and strips
    all remaining characters that are not alphanumeric or underscores.

    Examples::

        >>> title_to_name("Dataset Title !*'\\n")
        'dataset_title'
        >>> title_to_name("My  Dataset - v2")
        'my__dataset__v2'

    Args:
        title: Arbitrary human-readable title string.

    Returns:
        A lowercase, underscore-separated name with special characters removed.
    """
    name = title.lower()
    name = re.sub(r"[\s]+", "_", name)  # whitespace (space, tab, newline, …) → "_"
    name = re.sub(r"[^a-z0-9_-]", "", name)  # Remove special characters except for underscores and hyphens
    name = name.strip("_")  # Remove leading/trailing underscores
    return name


def name_to_title(name: str) -> str:
    """
    Convert a machine-friendly name to a human-readable title.

    Replaces underscores and hyphens with spaces, and capitalizes the first letter of each word.

    Examples::

        >>> name_to_title("dataset_title")
        'Dataset Title'
        >>> name_to_title("my__dataset__v2")
        'My  Dataset  V2'
    """
    title = name.replace("_", " ").replace("-", " ")
    title = title.title()  # Capitalize the first letter of each word
    return title


def get_git_revision_hash() -> str:
    return subprocess.check_output(["git", "rev-parse", "HEAD"]).decode("ascii").strip()
