from pathlib import Path
from typing import Dict, List, Optional
from unittest.mock import MagicMock, patch

import pytest
import urllib3

from hafnia import http

URL = "https://bucket.s3.amazonaws.com/org/exp/model.zip?X-Amz-Signature=abc"


def fake_response(body: bytes, headers: Optional[Dict[str, str]] = None, status: int = 200) -> MagicMock:
    response = MagicMock()
    response.status = status
    response.headers = urllib3.HTTPHeaderDict(headers or {})
    response.data = body
    chunks: List[bytes] = [body[i : i + 4] for i in range(0, len(body), 4)]
    response.stream.side_effect = lambda *args, **kwargs: iter(chunks)  # type: ignore[assignment]
    return response


def run_download(
    output_dir: Path, body: bytes = b"model-bytes", headers: Optional[Dict[str, str]] = None, url: str = URL
) -> tuple[Path, MagicMock]:
    pool = MagicMock()
    pool.request.return_value = fake_response(body, headers)
    with patch("hafnia.http.urllib3.PoolManager", return_value=pool):
        path = http.download_file(url, output_dir)
    return path, pool


def test_writes_body_with_content_disposition_name(tmp_path: Path) -> None:
    path, _ = run_download(tmp_path, headers={"Content-Disposition": 'attachment; filename="model-my-run.zip"'})
    assert path == tmp_path / "model-my-run.zip"
    assert path.read_bytes() == b"model-bytes"


def test_falls_back_to_url_last_segment(tmp_path: Path) -> None:
    path, _ = run_download(tmp_path)
    assert path.name == "model.zip"


def test_strips_path_traversal(tmp_path: Path) -> None:
    out = tmp_path / "out"
    path, _ = run_download(out, headers={"Content-Disposition": 'attachment; filename="../../evil.zip"'})
    assert path == out / "evil.zip"
    assert not (tmp_path / "evil.zip").exists()


def test_creates_missing_directory(tmp_path: Path) -> None:
    out = tmp_path / "a" / "b"
    path, _ = run_download(out)
    assert path.parent == out and path.exists()


def test_overwrites_existing_file(tmp_path: Path) -> None:
    (tmp_path / "model.zip").write_bytes(b"old-content-that-is-longer")
    path, _ = run_download(tmp_path, body=b"new")
    assert path.read_bytes() == b"new"


def test_sends_no_authorization_header(tmp_path: Path) -> None:
    _, pool = run_download(tmp_path)
    kwargs = pool.request.call_args.kwargs
    assert "Authorization" not in {k.title() for k in (kwargs.get("headers") or {})}


def test_non_200_raises_and_writes_nothing(tmp_path: Path) -> None:
    pool = MagicMock()
    pool.request.return_value = fake_response(b"denied", status=403)
    with patch("hafnia.http.urllib3.PoolManager", return_value=pool):
        with pytest.raises(urllib3.exceptions.HTTPError, match="403"):
            http.download_file(URL, tmp_path)
    assert list(tmp_path.iterdir()) == []
