"""Regression tests for pentest finding H2 (TAAS-68): s5cmd command injection via dataset ``remote_path``.

A dataset owner controls ``remote_path`` in the dataset metadata. A value containing a quote and a newline
must never result in s5cmd executing an operation other than the requested copies.

The tests use a fake ``s5cmd`` executable that records every operation it is asked to run, both when invoked as
``s5cmd run <file>`` (one command per line, ``#`` = comment, like the real tool) and when invoked directly
(``s5cmd cp src dst``). This keeps the tests independent of how the fix is implemented
(argv per file, input validation, ...): the fix is correct if either the call is rejected with an error or
only the expected operations are executed.
"""

import contextlib
import json
import subprocess
import sys
import textwrap
from pathlib import Path
from typing import List, Tuple

import polars as pl
import pytest

from hafnia.dataset.dataset_names import SampleField
from hafnia.dataset.operations.dataset_s3_storage import (
    _resolve_local_download_paths,
    local_path_from_remote_path,
    validate_remote_path,
    validate_user_bucket_remote_path,
)
from hafnia.platform import s5cmd_utils
from hafnia.platform.s5cmd_utils import fast_copy_files

FAKE_S5CMD = textwrap.dedent(
    f"""\
    #!{sys.executable}
    import json, os, shlex, sys

    log_path = os.environ["FAKE_S5CMD_LOG"]
    args = sys.argv[1:]
    # drop global flags such as --json / --no-sign-request
    args = [a for a in args if not a.startswith("--")]
    ops = []
    if args and args[0] == "run":
        for line in open(args[1], newline="").read().split("\\n"):
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            # Backslashes are literal (Windows paths); posix shlex would treat them as escape characters.
            lexer = shlex.shlex(line, posix=True)
            lexer.whitespace_split = True
            lexer.escape = ""
            ops.append(list(lexer))
    else:
        ops.append(args)
    with open(log_path, "a") as f:
        for op in ops:
            f.write(json.dumps(op) + "\\n")
            print("cp " + " ".join(op[1:]))
    for _ in range(int(os.environ.get("FAKE_S5CMD_EXTRA_LINES", "0"))):
        print("cp s3://unexpected/extra-operation /tmp/extra")
    sys.exit(int(os.environ.get("FAKE_S5CMD_EXIT_CODE", "0")))
    """
)

BUCKET = "s3://dataset-writeable-1234"
GOOD_SRC = f"{BUCKET}/sample/data/b0/07/b007d78caa9cef92f9731f32c5b13d8b.jpg"
GOOD_SRC_2 = f"{BUCKET}/sample/data/82/e8/82e803ac167ac32fc08a0e93fe7affb6.jpg"


@pytest.fixture
def fake_s5cmd(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    exe = bin_dir / "s5cmd.py"
    exe.write_text(FAKE_S5CMD)
    exe_str = str(exe)

    # An extensionless/shebang script cannot be launched (or found on PATH) on Windows. Point the lookup at the
    # fake and always launch it through the current interpreter so the tests behave the same on every platform.
    def _via_interpreter(original):
        def launch(command, *args, **kwargs):
            if command and command[0] == exe_str:
                command = [sys.executable, *command]
            return original(command, *args, **kwargs)

        return launch

    monkeypatch.setattr(s5cmd_utils, "find_s5cmd", lambda: exe_str)
    monkeypatch.setattr(s5cmd_utils.subprocess, "Popen", _via_interpreter(subprocess.Popen))
    monkeypatch.setattr(s5cmd_utils.subprocess, "run", _via_interpreter(subprocess.run))
    log_path = tmp_path / "s5cmd_ops.log"
    monkeypatch.setenv("FAKE_S5CMD_LOG", str(log_path))

    def executed_ops() -> List[List[str]]:
        if not log_path.exists():
            return []
        return [json.loads(line) for line in log_path.read_text().splitlines()]

    return executed_ops


def _copy_pairs(ops: List[List[str]]) -> List[Tuple[str, str]]:
    """(src, dst) of every executed operation; anything that is not a plain 'cp' is returned with its verb."""
    return [(op[0], " ".join(op[1:])) for op in ops]


def test_fast_copy_files_executes_exactly_the_requested_copies(fake_s5cmd, tmp_path: Path):
    """Sanity check of the harness: benign input -> exactly one 'cp' per file."""
    dsts = [str(tmp_path / "a.jpg"), str(tmp_path / "b.jpg")]
    fast_copy_files(src_paths=[GOOD_SRC, GOOD_SRC_2], dst_paths=dsts)

    ops = fake_s5cmd()
    assert [op[0] for op in ops] == ["cp", "cp"]
    assert [(op[1], op[2]) for op in ops] == list(zip([GOOD_SRC, GOOD_SRC_2], dsts))


EVIL_DST = "/tmp/hafnia-injection-proof/PWNED_OUTSIDE_DOWNLOAD_DIR"

INJECTION_PAYLOADS = {
    # Exact payload from the pentest report (Evidence 3): newline breaks out of the quoted arg, '#' comments the rest
    "report_poc_cp": f'{GOOD_SRC_2}" "/dl/data/decoy.jpg"\ncp "{GOOD_SRC_2}" "{EVIL_DST}"\n#',
    "injected_rm": f'{GOOD_SRC_2}" "/dl/data/decoy.jpg"\nrm "{BUCKET}/*"\n#',
    "injected_mv": f'{GOOD_SRC_2}" "/dl/data/decoy.jpg"\nmv "{GOOD_SRC_2}" "{EVIL_DST}"\n#',
    "carriage_return": f'{GOOD_SRC_2}" "/dl/data/decoy.jpg"\rcp "{GOOD_SRC_2}" "{EVIL_DST}"\r#',
    "quote_only": f'{GOOD_SRC_2}" "{EVIL_DST}',
}


@pytest.mark.parametrize("payload", INJECTION_PAYLOADS.values(), ids=INJECTION_PAYLOADS.keys())
def test_malicious_remote_path_cannot_inject_s5cmd_commands(fake_s5cmd, tmp_path: Path, payload: str):
    """A malicious ``remote_path`` must be rejected, or at least never cause extra/redirected operations."""
    src_paths = [GOOD_SRC, payload]
    dst_paths = [str(tmp_path / "a.jpg"), str(tmp_path / "b.jpg")]

    # Failing closed is acceptable, but an exception does not prove nothing ran: execute_commands() can also raise
    # after s5cmd has already executed operations. So always inspect what the fake recorded.
    with contextlib.suppress(ValueError, RuntimeError):
        fast_copy_files(src_paths=src_paths, dst_paths=dst_paths)

    ops = fake_s5cmd()
    assert len(ops) <= len(src_paths), (
        f"s5cmd executed {len(ops)} operations for {len(src_paths)} requested files "
        f"(injected command executed): {_copy_pairs(ops)}"
    )
    for op in ops:
        assert op[0] == "cp", f"Unexpected s5cmd operation executed: {op}"
        assert op[-1] in dst_paths, f"File written outside the requested destinations: {op}"
        assert EVIL_DST not in op


@pytest.mark.parametrize("bad_char", ["\n", "\r", '"'])
def test_malicious_destination_cannot_inject_s5cmd_commands(fake_s5cmd, tmp_path: Path, bad_char: str):
    """Same sink, destination side (also fed by dataset-derived filenames)."""
    dst = f'{tmp_path}/a.jpg"{bad_char}cp "{GOOD_SRC}" "{EVIL_DST}"{bad_char}#'
    with contextlib.suppress(ValueError, RuntimeError):
        fast_copy_files(src_paths=[GOOD_SRC], dst_paths=[dst])
    ops = fake_s5cmd()
    assert len(ops) <= 1, f"Injected command executed: {_copy_pairs(ops)}"
    assert all(EVIL_DST not in op for op in ops)


LOCAL_PATH_CASES = {
    # short filename: goes through the plain "-".join branch
    "normal_path": 's3://b/data/x.jpg"\ncp "s3://b/y" "/e"\n#',
    # long filename: goes through the MAX_PATH_LENGTH branch, where Path(filename).suffix carries the newline
    "shortened_path": "s3://b/data/" + "x" * 300 + '.jpg\ncp "s3://b/y" "/e"\n#',
}


@pytest.mark.parametrize("remote", LOCAL_PATH_CASES.values(), ids=LOCAL_PATH_CASES.keys())
def test_local_path_from_remote_path_rejects_control_characters(tmp_path: Path, remote: str):
    """Newlines/quotes in the remote path must not survive into the local destination (incl. the shortening branch)."""
    try:
        local = local_path_from_remote_path(remote, path_data=tmp_path, extend_name_by_subfolder=None)
    except ValueError:
        return
    assert "\n" not in local and "\r" not in local and '"' not in local, f"Unsanitised local path: {local!r}"


STRICT_REJECTED = {
    "none": None,
    "empty": "",
    "local_path": "/etc/passwd",
    "http": "http://evil/x.jpg",
    "quote": f'{GOOD_SRC}"',
    "newline": f"{GOOD_SRC}\nrm x",
    "cr": f"{GOOD_SRC}\r",
    "trailing_space": f"{GOOD_SRC} ",
    "unknown_variant": f"{BUCKET}/other/data/b0/07/b007d78caa9cef92f9731f32c5b13d8b.jpg",
    "no_variant": f"{BUCKET}/data/b0/07/b007d78caa9cef92f9731f32c5b13d8b.jpg",
    "hash_prefix_mismatch": f"{BUCKET}/sample/data/aa/bb/b007d78caa9cef92f9731f32c5b13d8b.jpg",
    "short_hash": f"{BUCKET}/sample/data/b0/07/b007d78caa9cef92.jpg",
    "uppercase_hash": f"{BUCKET}/sample/data/B0/07/B007D78CAA9CEF92F9731F32C5B13D8B.jpg",
    "extra_segment": f"{BUCKET}/sample/data/b0/07/x/b007d78caa9cef92f9731f32c5b13d8b.jpg",
    "traversal": f"{BUCKET}/sample/data/b0/07/../b007d78caa9cef92f9731f32c5b13d8b.jpg",
    "bad_suffix": f"{BUCKET}/sample/data/b0/07/b007d78caa9cef92f9731f32c5b13d8b.jp g",
    "suffix_newline": f"{BUCKET}/sample/data/b0/07/b007d78caa9cef92f9731f32c5b13d8b.jpg\n#",
    "bucket_uppercase": "s3://Bucket/sample/data/b0/07/b007d78caa9cef92f9731f32c5b13d8b.jpg",
    "s3_prefix_only": "s3://",
}


@pytest.mark.parametrize("remote_path", STRICT_REJECTED.values(), ids=STRICT_REJECTED.keys())
def test_validate_remote_path_rejects_untrusted_values(remote_path):
    with pytest.raises(ValueError):
        validate_remote_path(remote_path)


HASH_FILE = "data/b0/07/b007d78caa9cef92f9731f32c5b13d8b.jpg"
USER_BUCKET_REJECTED = {
    **{k: v for k, v in STRICT_REJECTED.items() if "variant" not in k},
    "quote_in_prefix": f'{BUCKET}/my"prefix/{HASH_FILE}',
    "newline_in_prefix": f"{BUCKET}/prefix\ncp/{HASH_FILE}",
    "parent_segment": f"{BUCKET}/../{HASH_FILE}",
    "current_segment": f"{BUCKET}/./{HASH_FILE}",
    "empty_segment": f"{BUCKET}/a//{HASH_FILE}",
    "space_in_prefix": f"{BUCKET}/my prefix/{HASH_FILE}",
    "wildcard_in_prefix": f"{BUCKET}/*/{HASH_FILE}",
    "no_data_folder": f"{BUCKET}/sample/b0/07/b007d78caa9cef92f9731f32c5b13d8b.jpg",
}


@pytest.mark.parametrize("remote_path", USER_BUCKET_REJECTED.values(), ids=USER_BUCKET_REJECTED.keys())
def test_validate_user_bucket_remote_path_rejects_untrusted_values(remote_path):
    with pytest.raises(ValueError):
        validate_user_bucket_remote_path(remote_path)


@pytest.mark.parametrize(
    "remote_path",
    [
        f"{BUCKET}/{HASH_FILE}",  # to_s3(bucket_prefix="my-bucket"): no variant folder
        f"{BUCKET}/sample/{HASH_FILE}",
        f"{BUCKET}/team-a/ds_v1.2/{HASH_FILE}",
    ],
    ids=["no_prefix", "variant", "nested_prefix"],
)
def test_validate_user_bucket_remote_path_accepts_to_s3_layout(remote_path):
    assert validate_user_bucket_remote_path(remote_path) == remote_path


def test_platform_validation_stays_strict_without_variant():
    with pytest.raises(ValueError):
        validate_remote_path(f"{BUCKET}/{HASH_FILE}")


@pytest.mark.parametrize(
    "remote_path",
    [
        GOOD_SRC,
        GOOD_SRC_2,
        f"{BUCKET.replace('dataset-writeable-1234', 'dataset-writeable-01470008-de30-47a2-9a80-184089fd6f58')}"
        "/hidden/data/b0/07/b007d78caa9cef92f9731f32c5b13d8b.png",
        f"{BUCKET}/sample/data/b0/07/b007d78caa9cef92f9731f32c5b13d8b",  # no suffix
    ],
    ids=["sample", "sample2", "hidden_uuid_bucket", "no_suffix"],
)
def test_validate_remote_path_accepts_cli_layout(remote_path):
    assert validate_remote_path(remote_path) == remote_path


def test_validate_remote_path_accepts_what_the_cli_writes():
    """Guard against the writer and the validator drifting apart."""
    from hafnia.dataset.operations.dataset_s3_storage import s3_prefix_from_hash

    for suffix in [".jpg", ".png", ".mp4", ""]:
        remote = f"{BUCKET}/sample/{s3_prefix_from_hash(hash='b007d78caa9cef92f9731f32c5b13d8b', suffix=suffix)}"
        assert validate_remote_path(remote) == remote


def test_resolve_download_paths_rejects_malicious_remote_path_before_any_download(fake_s5cmd, tmp_path: Path):
    """Loading path: a poisoned ``remote_path`` in the dataset metadata aborts the download; nothing is executed."""

    class _DatasetStub:
        samples = pl.DataFrame({SampleField.REMOTE_PATH: [GOOD_SRC, f'{GOOD_SRC_2}"\ncp "a" "b"\n#']})

    with pytest.raises(ValueError):
        _resolve_local_download_paths(
            _DatasetStub(),  # type: ignore[arg-type]
            tmp_path,
            extend_name_by_subfolder=None,
            subfolder_name="data",
            validate=validate_remote_path,
        )
    assert fake_s5cmd() == []


def test_execute_commands_fails_when_more_operations_run_than_requested(fake_s5cmd, tmp_path: Path, monkeypatch):
    """Defence in depth: 3 operations reported for 2 requested files (the PoC's '3/2') must not be reported as success."""
    monkeypatch.setenv("FAKE_S5CMD_EXTRA_LINES", "1")
    with pytest.raises(RuntimeError):
        fast_copy_files(
            src_paths=[GOOD_SRC, GOOD_SRC_2],
            dst_paths=[str(tmp_path / "a.jpg"), str(tmp_path / "b.jpg")],
        )


def test_execute_commands_fails_on_nonzero_exit_code(fake_s5cmd, tmp_path: Path, monkeypatch):
    monkeypatch.setenv("FAKE_S5CMD_EXIT_CODE", "1")
    with pytest.raises(RuntimeError):
        fast_copy_files(src_paths=[GOOD_SRC], dst_paths=[str(tmp_path / "a.jpg")])


@pytest.mark.parametrize("suffix", ['.jp"g', ".jpg\n#", ".tar.gz", ".j pg", "jpg", ".", "/.jpg"])
def test_s3_prefix_from_hash_rejects_suffixes_the_download_would_reject(suffix: str):
    """Write-time validation: an upload must not produce a path that ``validate_remote_path`` rejects."""
    from hafnia.dataset.operations.dataset_s3_storage import s3_prefix_from_hash

    with pytest.raises(ValueError):
        s3_prefix_from_hash(hash="b007d78caa9cef92f9731f32c5b13d8b", suffix=suffix)


BACKSLASH_SMUGGLING = {
    # Reported by review: with s5cmd v2.3.0 '\\"' is an escaped quote, so the closing quote is swallowed and extra
    # words/flags can be smuggled in (the destination also becomes a cwd-relative path).
    "trailing_backslash_src": (f"{BUCKET}/sample/k x\\", "/tmp/d/ok.jpg"),
    "trailing_backslash_dst": (GOOD_SRC, "/tmp/d/ok.jpg\\"),
    "backslash_in_s3_key": (f"{BUCKET}/sample/a\\b.jpg", "/tmp/d/ok.jpg"),
}


@pytest.mark.parametrize("src,dst", BACKSLASH_SMUGGLING.values(), ids=BACKSLASH_SMUGGLING.keys())
def test_fast_copy_files_rejects_backslash_escapes(fake_s5cmd, src: str, dst: str):
    with pytest.raises(ValueError):
        fast_copy_files(src_paths=[src], dst_paths=[dst])
    assert fake_s5cmd() == []


def test_fast_copy_files_allows_backslashes_in_local_windows_paths(fake_s5cmd):
    """Local Windows paths contain backslashes; only a trailing one (escaping the closing quote) is unsafe."""
    fast_copy_files(src_paths=["C:\\data\\img.jpg"], dst_paths=[f"{BUCKET}/sample/{HASH_FILE}"])
    assert len(fake_s5cmd()) == 1
