import io
from pathlib import Path
from typing import Dict, Optional
from unittest.mock import patch

import pytest
import urllib3
from rich.console import Console

from hafnia import http

URL = "https://bucket.s3.amazonaws.com/org/exp/model.zip?X-Amz-Signature=abc"


class FakeResponse:
    """Stands in for the object returned by urllib.request.urlopen."""

    def __init__(self, body: bytes, headers: Optional[Dict[str, str]] = None, fail_after: Optional[int] = None) -> None:
        self.stream = io.BytesIO(body)
        self.headers = {"Content-Length": str(len(body)), **(headers or {})}
        self.fail_after = fail_after
        self.read_bytes = 0

    def read(self, size: int = -1) -> bytes:
        if self.fail_after is not None and self.read_bytes >= self.fail_after:
            raise ConnectionResetError("connection lost")
        chunk = self.stream.read(size)
        self.read_bytes += len(chunk)
        return chunk

    def __enter__(self) -> "FakeResponse":
        return self

    def __exit__(self, *args: object) -> None:
        return None


def run_download(output_dir: Path, response: FakeResponse, url: str = URL, **kwargs):
    with patch("hafnia.http.urllib.request.urlopen", return_value=response) as urlopen:
        path = http.download_file(url, output_dir, console=Console(file=io.StringIO()), **kwargs)
    return path, urlopen


def test_writes_body_with_content_disposition_name(tmp_path: Path) -> None:
    response = FakeResponse(b"model-bytes", {"Content-Disposition": 'attachment; filename="model-my-run.zip"'})
    path, _ = run_download(tmp_path, response)
    assert path == tmp_path / "model-my-run.zip"
    assert path.read_bytes() == b"model-bytes"


def test_explicit_file_name_wins_over_content_disposition(tmp_path: Path) -> None:
    response = FakeResponse(b"x", {"Content-Disposition": 'attachment; filename="other.zip"'})
    path, _ = run_download(tmp_path, response, file_name="wanted.zip")
    assert path == tmp_path / "wanted.zip"


def test_explicit_file_name_is_reduced_to_a_bare_name(tmp_path: Path) -> None:
    out = tmp_path / "out"
    path, _ = run_download(out, FakeResponse(b"x"), file_name="../../evil.zip")
    assert path == out / "evil.zip"
    assert not (tmp_path / "evil.zip").exists()


def test_falls_back_to_url_last_segment(tmp_path: Path) -> None:
    path, _ = run_download(tmp_path, FakeResponse(b"x"))
    assert path.name == "model.zip"


def test_strips_path_traversal_from_content_disposition(tmp_path: Path) -> None:
    out = tmp_path / "out"
    response = FakeResponse(b"x", {"Content-Disposition": 'attachment; filename="../../evil.zip"'})
    path, _ = run_download(out, response)
    assert path == out / "evil.zip"
    assert not (tmp_path / "evil.zip").exists()


def test_creates_missing_directory(tmp_path: Path) -> None:
    out = tmp_path / "a" / "b"
    path, _ = run_download(out, FakeResponse(b"x"))
    assert path.parent == out and path.exists()


def test_overwrites_existing_file(tmp_path: Path) -> None:
    (tmp_path / "model.zip").write_bytes(b"old-content-that-is-longer")
    path, _ = run_download(tmp_path, FakeResponse(b"new"))
    assert path.read_bytes() == b"new"
    assert [p.name for p in tmp_path.iterdir()] == ["model.zip"]


def test_sends_no_credentials(tmp_path: Path) -> None:
    """The URL is requested as a plain string: no Request object, so no Authorization header can be attached."""
    _, urlopen = run_download(tmp_path, FakeResponse(b"x"))
    assert urlopen.call_args.args[0] == URL
    assert isinstance(urlopen.call_args.args[0], str)


def test_failed_download_leaves_no_files(tmp_path: Path) -> None:
    with pytest.raises(ConnectionResetError):
        run_download(tmp_path, FakeResponse(b"x" * 100, fail_after=10), chunk_size=10)
    assert list(tmp_path.iterdir()) == []


def test_progress_bar_is_drawn_on_the_given_console(tmp_path: Path) -> None:
    stream = io.StringIO()
    console = Console(file=stream, force_terminal=True, width=120)
    with patch("hafnia.http.urllib.request.urlopen", return_value=FakeResponse(b"x" * 2048)):
        http.download_file(URL, tmp_path, console=console)
    assert "Downloading 'model.zip'" in stream.getvalue()


def test_status_error_is_an_http_error_with_message_and_status() -> None:
    error = http.HTTPStatusError(404, "not here")
    assert isinstance(error, urllib3.exceptions.HTTPError)
    assert error.status == 404
    assert str(error) == "Request failed with status 404: not here"


def test_truncated_download_keeps_existing_file_and_leaves_no_partial(tmp_path: Path) -> None:
    (tmp_path / "model.zip").write_bytes(b"valid-old-model")
    response = FakeResponse(b"short", {"Content-Length": "100"})
    with pytest.raises(OSError, match="Incomplete download"):
        run_download(tmp_path, response, file_name="model.zip")
    assert (tmp_path / "model.zip").read_bytes() == b"valid-old-model"
    assert [p.name for p in tmp_path.iterdir()] == ["model.zip"]
