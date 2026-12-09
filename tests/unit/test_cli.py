import subprocess
from pathlib import Path
from typing import Dict
from unittest.mock import MagicMock
from zipfile import ZipFile

import pytest
from click.testing import CliRunner

import hafnia_cli.__main__ as cli
import hafnia_cli.consts as consts
import hafnia_cli.runc_cmds as runc_cmds
from hafnia.utils import FILENAME_HAFNIAIGNORE
from hafnia_cli.config import Config, ConfigFileSchema, ConfigSchema


@pytest.fixture
def cli_runner(tmp_path: Path) -> CliRunner:
    env = {"MDI_CONFIG_PATH": str(tmp_path / "config.json")}
    return CliRunner(env=env)


@pytest.fixture
def api_key() -> str:
    return "test-api-key-12345678"


@pytest.fixture
def test_config_path(tmp_path: Path) -> Path:
    """Return a temporary config file path for testing."""
    return tmp_path / "config.json"


@pytest.fixture()
def profile_data(api_key: str) -> Dict:
    """Base profile data that can be reused across different profiles."""
    return {"platform_url": consts.DEFAULT_API_URL, "api_key": api_key}


@pytest.fixture
def empty_config(test_config_path: Path) -> Config:
    return Config(config_path=test_config_path)


@pytest.fixture(scope="function")
def config_with_profiles(test_config_path: Path, profile_data: dict) -> Config:
    config = Config(config_path=test_config_path)
    config.add_profile("default", ConfigSchema(**profile_data), set_active=True)
    config.add_profile("staging", ConfigSchema(**profile_data))
    config.add_profile("production", ConfigSchema(**profile_data))
    return config


def test_configure(cli_runner: CliRunner, empty_config: Config, api_key: str) -> None:
    inputs = f"default\nApiKey some-fake-test-api-key\n{consts.DEFAULT_API_URL}\nN\n"
    result = cli_runner.invoke(cli.main, ["configure"], input="".join(inputs))
    assert result.exit_code == 0
    assert f"{consts.PROFILE_TABLE_HEADER} default" in result.output
    assert "ApiKey some" in result.output


def test_configure_api_key_autofix(cli_runner: CliRunner, empty_config: Config, api_key: str) -> None:
    """
    The submitted api key should always contain an "ApiKey " prefix.
    Namely the submitted api key should be in this form "ApiKey [HASH_VALUE]"
    Many users submit the api key without the prefix.
    This test ensures that the CLI will automatically add the prefix if missing.
    """
    inputs = f"default\nfake-api-key-with-out-prefix\n{consts.DEFAULT_API_URL}\nN\n"
    result = cli_runner.invoke(cli.main, ["configure"], input="".join(inputs))
    assert result.exit_code == 0
    assert f"{consts.PROFILE_TABLE_HEADER} default" in result.output
    assert "ApiKey fake" in result.output, (
        "'ApiKey ' was not added automatically. API key should be automatically prefixed with 'ApiKey ' when missing"
    )


def test_create_profile(cli_runner: CliRunner, empty_config: Config, api_key: str) -> None:
    fake_api_key = "SomeFakeApiKey123"
    args = [
        "profile",
        "create",
        fake_api_key,
        "--name",
        "test_profile",
        "--api-url",
        consts.DEFAULT_API_URL,
        "--activate",
    ]

    result = cli_runner.invoke(cli.main, args)
    assert result.exit_code == 0
    assert f"ApiKey {fake_api_key[:3]}" in result.output, (
        "'ApiKey ' was not added automatically. API key should be automatically prefixed with 'ApiKey ' when missing"
    )


class TestProfile:
    def test_list_profiles(
        self,
        cli_runner: CliRunner,
        empty_config: Config,
        config_with_profiles: Config,
    ) -> None:
        """Test list of profiles functionality."""
        with pytest.MonkeyPatch.context() as mp:
            mp.setattr("hafnia_cli.__main__.Config", lambda *args, **kwargs: empty_config)
            result = cli_runner.invoke(cli.main, ["profile", "ls"])
            assert result.exit_code != 0
            assert consts.ERROR_CONFIGURE in result.output

        with pytest.MonkeyPatch.context() as mp:
            mp.setattr("hafnia_cli.__main__.Config", lambda *args, **kwargs: config_with_profiles)
            result = cli_runner.invoke(cli.main, ["profile", "ls"])
            assert result.exit_code == 0
            assert "default" in result.output
            assert "staging" in result.output
            assert "production" in result.output
            assert "Active profile: default" in result.output

    def test_switch_profile(self, cli_runner: CliRunner, empty_config: Config, config_with_profiles: Config) -> None:
        with pytest.MonkeyPatch.context() as mp:
            mp.setattr("hafnia_cli.__main__.Config", lambda *args, **kwargs: empty_config)
            result = cli_runner.invoke(cli.main, ["profile", "use", "default"])
            assert result.exit_code != 0
            assert f"Error: {consts.ERROR_CONFIGURE}" in result.output

        with pytest.MonkeyPatch.context() as mp:
            mp.setattr("hafnia_cli.__main__.Config", lambda *args, **kwargs: config_with_profiles)
            result = cli_runner.invoke(cli.main, ["profile", "active"])
            assert result.exit_code == 0
            assert f"{consts.PROFILE_TABLE_HEADER} default" in result.output

            result = cli_runner.invoke(cli.main, ["profile", "use", "staging"])
            assert result.exit_code == 0
            assert f"{consts.PROFILE_SWITCHED_SUCCESS} staging" in result.output

            result = cli_runner.invoke(cli.main, ["profile", "active"])
            assert result.exit_code == 0
            assert f"{consts.PROFILE_TABLE_HEADER} staging" in result.output

            result = cli_runner.invoke(cli.main, ["profile", "use", "nonexistent"])
            assert result.exit_code != 0
            assert consts.ERROR_PROFILE_NOT_EXIST in result.output

    def test_remove_profile(self, cli_runner: CliRunner, empty_config: Config, config_with_profiles: Config) -> None:
        with pytest.MonkeyPatch.context() as mp:
            mp.setattr("hafnia_cli.__main__.Config", lambda *args, **kwargs: empty_config)
            result = cli_runner.invoke(cli.main, ["profile", "rm", "default"])
            assert result.exit_code != 0
            assert consts.ERROR_CONFIGURE in result.output

        with pytest.MonkeyPatch.context() as mp:
            mp.setattr("hafnia_cli.__main__.Config", lambda *args, **kwargs: config_with_profiles)
            result = cli_runner.invoke(cli.main, ["profile", "rm", "staging"])
            assert result.exit_code == 0
            assert f"{consts.PROFILE_REMOVED_SUCCESS} staging" in result.output

            result = cli_runner.invoke(cli.main, ["profile", "ls"])
            assert result.exit_code == 0
            assert "staging" not in result.output
            assert "production" in result.output
            assert "default" in result.output

            result = cli_runner.invoke(cli.main, ["profile", "rm", "nonexistent"])
            assert result.exit_code != 0
            assert consts.ERROR_PROFILE_NOT_EXIST in result.output

            result = cli_runner.invoke(cli.main, ["profile", "rm", "default"])
            assert result.exit_code != 0
            assert consts.ERROR_PROFILE_REMOVE_ACTIVE in result.output


def test_setting_environment_variables(tmp_path: Path):
    # 1) Environment variables when no config file is present
    path_fake_config_file = tmp_path / "env_settings" / "config.json"

    env = {
        "MDI_CONFIG_PATH": str(path_fake_config_file),
        "HAFNIA_API_KEY": "ApiKey fake",
        "HAFNIA_PLATFORM_URL": "https://fake.hafnia.ai",
    }

    another_fake_profile_schema = ConfigFileSchema(
        active_profile="another_fake_profile",
        profiles={
            "another_fake_profile": ConfigSchema(
                platform_url="https://another_fake.hafnia.ai", api_key="ApiKey another_fake_api_key"
            )
        },
    )

    # Test 1: Verify environment variables are used correctly when no config file is present
    with pytest.MonkeyPatch.context() as mp:
        for key, value in env.items():
            mp.setenv(key, value)
        config = Config()

        assert config.api_key == env["HAFNIA_API_KEY"]
        assert config.platform_url == env["HAFNIA_PLATFORM_URL"]

    # Create a fake config file with another profile
    path_fake_config_file.write_text(another_fake_profile_schema.model_dump_json())

    # Test 2: Verify that the "MDI_CONFIG_PATH" environment variable is used to load the config file
    with pytest.MonkeyPatch.context() as mp:
        mp.setenv("MDI_CONFIG_PATH", str(path_fake_config_file))
        config = Config()
        # assert config.active_profile == another_fake_profile_schema.active_profile
        assert config.api_key == another_fake_profile_schema.profiles[config.active_profile].api_key
        assert config.platform_url == another_fake_profile_schema.profiles[config.active_profile].platform_url

    # Test 3: Verify environment variables override config file when both are present
    with pytest.MonkeyPatch.context() as mp:
        for key, value in env.items():
            mp.setenv(key, value)
        config = Config()
        assert config.api_key == env["HAFNIA_API_KEY"]
        assert config.platform_url == env["HAFNIA_PLATFORM_URL"]


class TestRuncLaunchLocal:
    def test_local_dataset_detected_by_path_existence(
        self, cli_runner: CliRunner, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A local filesystem path must be detected as local even if it contains no '/'."""
        path_dataset = tmp_path / "my_dataset"
        path_dataset.mkdir()

        monkeypatch.setattr(runc_cmds.subprocess, "run", lambda *a, **kw: subprocess.CompletedProcess(a, 0))

        result = cli_runner.invoke(
            cli.main,
            [
                "runc",
                "launch-local",
                "--dataset",
                str(path_dataset),
                "--image_name",
                "test-image:latest",
                "python train.py",
            ],
        )
        assert "Using local dataset" in result.output, (
            f"Local path not detected as local dataset. Output: {result.output}"
        )
        assert "Using Hafnia dataset" not in result.output

    def test_docker_volume_mount_uses_forward_slashes(
        self, cli_runner: CliRunner, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Docker -v argument must use forward slashes so it is valid on Linux."""
        path_dataset = tmp_path / "my_dataset"
        path_dataset.mkdir()

        captured: list = []

        def mock_run(args, **_):
            captured.append(args)
            return subprocess.CompletedProcess(args, 0)

        monkeypatch.setattr(runc_cmds.subprocess, "run", mock_run)

        cli_runner.invoke(
            cli.main,
            [
                "runc",
                "launch-local",
                "--dataset",
                str(path_dataset),
                "--image_name",
                "test-image:latest",
                "python train.py",
            ],
        )

        assert captured, "subprocess.run was never called"
        docker_args = captured[0]
        v_idx = docker_args.index("-v")
        volume_mount = docker_args[v_idx + 1]
        assert chr(92) not in volume_mount, f"Backslash in Docker volume mount: {volume_mount!r}"
        assert ":/opt/ml/input/data/training" in volume_mount


class TestBlockedTrainerPackageFiles:
    @pytest.fixture
    def path_trainer(self, tmp_path: Path) -> Path:
        """Trainer package folder containing files matching a blocked pattern ('tests/')."""
        path_trainer = tmp_path / "trainer"
        for rel_path in ["Dockerfile", "scripts/train.py", "tests/test_train.py"]:
            (path_trainer / rel_path).parent.mkdir(parents=True, exist_ok=True)
            (path_trainer / rel_path).write_text("Some content")
        (path_trainer / FILENAME_HAFNIAIGNORE).write_text("")
        return path_trainer

    def test_create_zip_blocked_files(self, cli_runner: CliRunner, tmp_path: Path, path_trainer: Path) -> None:
        path_zip = tmp_path / "trainer.zip"
        args = ["trainer", "create-zip", str(path_trainer), "--output", str(path_zip)]

        result = cli_runner.invoke(cli.main, args)
        assert result.exit_code != 0
        assert "'tests/'" in result.output
        assert FILENAME_HAFNIAIGNORE in result.output
        assert not path_zip.exists()

        result = cli_runner.invoke(cli.main, [*args, "--allow-blocked-files"])
        assert result.exit_code == 0, result.output
        assert "tests/test_train.py" in ZipFile(path_zip).namelist()

    def test_build_local_blocked_files(
        self, cli_runner: CliRunner, path_trainer: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        import hafnia.platform.builder as builder

        docker_context_files: list = []

        def mock_build_image(metadata: Dict, *args, **kwargs) -> None:
            path_context = Path(metadata["docker_context"])
            docker_context_files.extend(p.relative_to(path_context).as_posix() for p in path_context.rglob("*"))

        monkeypatch.setattr(builder, "build_image", mock_build_image)

        result = cli_runner.invoke(cli.main, ["runc", "build-local", str(path_trainer)])
        assert result.exit_code != 0
        assert "'tests/'" in result.output
        assert docker_context_files == []

        result = cli_runner.invoke(cli.main, ["runc", "build-local", str(path_trainer), "--allow-blocked-files"])
        assert result.exit_code == 0, result.output
        assert "tests/test_train.py" in docker_context_files
        assert "scripts/train.py" in docker_context_files


EXPERIMENT_ID = "5e454c0d-fdf1-4d1f-9732-771d7fecd28e"


@pytest.fixture
def experiment_cli(cli_runner: CliRunner, config_with_profiles: Config, monkeypatch: pytest.MonkeyPatch) -> CliRunner:
    monkeypatch.setattr("hafnia_cli.__main__.Config", lambda *args, **kwargs: config_with_profiles)
    return cli_runner


def noisy_sdk_function(written_path: Path):
    """Stands in for an SDK download function that reports progress through user_logger."""
    from hafnia.log import user_logger

    def fake(*args, **kwargs) -> Path:
        user_logger.info("progress-line")
        return written_path

    return fake


def test_download_model_cli(experiment_cli: CliRunner, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    written = tmp_path / "model-x.zip"
    fake = MagicMock(side_effect=noisy_sdk_function(written))
    monkeypatch.setattr("hafnia.platform.experiment.download_experiment_model", fake)
    result = experiment_cli.invoke(cli.main, ["experiment", "download-model", EXPERIMENT_ID, "-o", str(tmp_path)])
    assert result.exit_code == 0, result.stderr
    assert result.stdout.strip() == str(written)
    assert "progress-line" in result.stderr
    assert fake.call_args.args[0] == EXPERIMENT_ID
    assert fake.call_args.kwargs["output_dir"] == tmp_path


def test_download_logs_cli(experiment_cli: CliRunner, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    written = tmp_path / "logs-x.jsonl"
    fake = MagicMock(side_effect=noisy_sdk_function(written))
    monkeypatch.setattr("hafnia.platform.experiment.download_experiment_logs", fake)
    result = experiment_cli.invoke(cli.main, ["experiment", "download-logs", EXPERIMENT_ID, "-o", str(tmp_path)])
    assert result.exit_code == 0, result.stderr
    assert result.stdout.strip() == str(written)
    assert "progress-line" in result.stderr and "progress-line" not in result.stdout
    assert fake.call_args.args[0] == EXPERIMENT_ID
    assert fake.call_args.kwargs["output_dir"] == tmp_path
    assert "format" not in fake.call_args.kwargs


@pytest.mark.parametrize("command", ["download-model", "download-logs", "download-info", "download-metrics"])
def test_download_commands_have_no_format_option(experiment_cli: CliRunner, command: str) -> None:
    result = experiment_cli.invoke(cli.main, ["experiment", command, EXPERIMENT_ID, "--format", "jsonl"])
    assert result.exit_code != 0
    assert "No such option" in result.stderr


@pytest.mark.parametrize(
    "command,function",
    [("download-model", "download_experiment_model"), ("download-logs", "download_experiment_logs")],
)
def test_download_cli_error_exits_non_zero_with_message_on_stderr(
    experiment_cli: CliRunner, monkeypatch: pytest.MonkeyPatch, command: str, function: str
) -> None:
    monkeypatch.setattr(f"hafnia.platform.experiment.{function}", MagicMock(side_effect=ValueError("state is FAILED")))
    result = experiment_cli.invoke(cli.main, ["experiment", command, EXPERIMENT_ID])
    assert result.exit_code != 0
    assert "state is FAILED" in result.stderr
    assert result.stdout == ""


def test_download_cli_default_output_dir_is_cwd(experiment_cli: CliRunner, monkeypatch: pytest.MonkeyPatch) -> None:
    fake = MagicMock(return_value=Path("x"))
    monkeypatch.setattr("hafnia.platform.experiment.download_experiment_model", fake)
    experiment_cli.invoke(cli.main, ["experiment", "download-model", EXPERIMENT_ID])
    assert fake.call_args.kwargs["output_dir"] == Path(".")


def test_download_metrics_cli(experiment_cli: CliRunner, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    written = tmp_path / "metrics-x.jsonl"
    fake = MagicMock(side_effect=noisy_sdk_function(written))
    monkeypatch.setattr("hafnia.platform.mlflow.download_experiment_metrics", fake)
    result = experiment_cli.invoke(cli.main, ["experiment", "download-metrics", EXPERIMENT_ID, "-o", str(tmp_path)])
    assert result.exit_code == 0, result.stderr
    assert result.stdout.strip() == str(written)
    assert "progress-line" in result.stderr
    assert fake.call_args.args[0] == EXPERIMENT_ID
    assert fake.call_args.kwargs["output_dir"] == tmp_path
    assert "format" not in fake.call_args.kwargs


def test_download_info_cli(experiment_cli: CliRunner, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    written = tmp_path / "info-x.json"
    fake = MagicMock(side_effect=noisy_sdk_function(written))
    monkeypatch.setattr("hafnia.platform.mlflow.download_experiment_info", fake)
    result = experiment_cli.invoke(cli.main, ["experiment", "download-info", EXPERIMENT_ID, "-o", str(tmp_path)])
    assert result.exit_code == 0, result.stderr
    assert result.stdout.strip() == str(written)
    assert "progress-line" in result.stderr and "progress-line" not in result.stdout
    assert fake.call_args.args[0] == EXPERIMENT_ID
    assert fake.call_args.kwargs["output_dir"] == tmp_path
    assert "format" not in fake.call_args.kwargs


def test_download_info_cli_error(experiment_cli: CliRunner, monkeypatch: pytest.MonkeyPatch) -> None:
    fake = MagicMock(side_effect=ValueError("needs the Training service"))
    monkeypatch.setattr("hafnia.platform.mlflow.download_experiment_info", fake)
    result = experiment_cli.invoke(cli.main, ["experiment", "download-info", EXPERIMENT_ID])
    assert result.exit_code != 0
    assert "needs the Training service" in result.stderr
    assert result.stdout == ""


def test_download_metrics_cli_error(experiment_cli: CliRunner, monkeypatch: pytest.MonkeyPatch) -> None:
    fake = MagicMock(side_effect=ValueError("needs the Training service"))
    monkeypatch.setattr("hafnia.platform.mlflow.download_experiment_metrics", fake)
    result = experiment_cli.invoke(cli.main, ["experiment", "download-metrics", EXPERIMENT_ID])
    assert result.exit_code != 0
    assert "needs the Training service" in result.stderr
    assert result.stdout == ""


LS_EXPERIMENTS = [
    {"id": EXPERIMENT_ID, "name": "baseline", "state": "EXPERIMENT_SUCCEEDED", "created_at": "t1", "description": ""},
    {"id": "7a1b2c3d-0000-4000-8000-000000000001", "name": "b", "state": "EXPERIMENT_FAILED", "created_at": "t2"},
]


def test_experiment_ls_jsonl_prints_only_json_lines_on_stdout(
    experiment_cli: CliRunner, monkeypatch: pytest.MonkeyPatch
) -> None:
    import json

    from hafnia.log import user_logger

    def fake_get_experiments(*args, **kwargs):
        user_logger.info("timed-line")
        return LS_EXPERIMENTS

    monkeypatch.setattr("hafnia.platform.experiment.get_experiments", fake_get_experiments)
    result = experiment_cli.invoke(cli.main, ["experiment", "ls", "--format", "jsonl"])
    assert result.exit_code == 0, result.stderr
    assert "timed-line" in result.stderr and "timed-line" not in result.stdout
    ids = [json.loads(line)["id"] for line in result.stdout.splitlines()]
    assert ids == [e["id"] for e in LS_EXPERIMENTS]


def test_experiment_ls_default_is_the_table(experiment_cli: CliRunner, monkeypatch: pytest.MonkeyPatch) -> None:
    table = MagicMock()
    monkeypatch.setattr("hafnia.platform.experiment.get_experiments", MagicMock(return_value=LS_EXPERIMENTS))
    monkeypatch.setattr("hafnia.platform.experiment.pretty_print_experiments", table)
    result = experiment_cli.invoke(cli.main, ["experiment", "ls"])
    assert result.exit_code == 0, result.stderr
    table.assert_called_once_with(LS_EXPERIMENTS)


def test_experiment_ls_jsonl_without_experiments_prints_nothing(
    experiment_cli: CliRunner, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("hafnia.platform.experiment.get_experiments", MagicMock(return_value=[]))
    result = experiment_cli.invoke(cli.main, ["experiment", "ls", "--format", "jsonl"])
    assert result.exit_code == 0, result.stderr
    assert result.stdout == ""
