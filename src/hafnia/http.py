import json
import os
import tempfile
import urllib.request
from email.message import Message
from pathlib import Path
from typing import Dict, Optional, Union
from urllib.parse import unquote, urlparse

import urllib3
from rich.console import Console
from rich.progress import (
    BarColumn,
    DownloadColumn,
    Progress,
    TextColumn,
    TimeElapsedColumn,
    TimeRemainingColumn,
    TransferSpeedColumn,
)

DOWNLOAD_TIMEOUT_SECONDS = 60


class HTTPStatusError(urllib3.exceptions.HTTPError):
    """A non-success response. Still an `urllib3.exceptions.HTTPError` with the same message, plus the status code."""

    def __init__(self, status: int, details: str) -> None:
        super().__init__(f"Request failed with status {status}: {details}")
        self.status = status


def fetch(endpoint: str, headers: Dict, params: Optional[Dict] = None) -> Dict:
    """Fetches data from the API endpoint.

    Args:
        endpoint: API endpoint URL
        params: Optional query parameters

    Returns:
        Dict: JSON response from the API

    Raises:
        urllib3.exceptions.HTTPError: On non-200 status code
        json.JSONDecodeError: On invalid JSON response
    """
    params = {} if params is None else params
    http = urllib3.PoolManager(retries=urllib3.Retry(3))
    try:
        response = http.request("GET", endpoint, fields=params, headers=headers)
        if response.status != 200:
            error_details = response.data.decode("utf-8")
            raise HTTPStatusError(response.status, error_details)

        return json.loads(response.data.decode("utf-8"))
    finally:
        http.clear()


def post(endpoint: str, headers: Dict, data: Union[Path, Dict, bytes, str], multipart: bool = False) -> Dict:
    """Posts data to backend endpoint.

    Args:
        endpoint: The URL endpoint to post data to
        data: The data to post - either a file path, dictionary, or raw bytes
        multipart: Whether to send as multipart/form-data

    Returns:
        Dict[str, Any]: The JSON response from the endpoint

    Raises:
        FileNotFoundError: If the provided Path doesn't exist
        urllib3.exceptions.HTTPError: If the request fails
        json.JSONDecodeError: If response isn't valid JSON
        ValueError: If data type is unsupported
    """
    http = urllib3.PoolManager(retries=urllib3.Retry(3))
    try:
        if multipart:
            # Remove content-type header if present as urllib3 will set it
            headers.pop("Content-Type", None)
            response = http.request(
                "POST",
                endpoint,
                fields=data if isinstance(data, dict) else {"file": data},
                headers=headers,
            )
        else:
            if isinstance(data, Path):
                with open(data, "rb") as f:
                    body = f.read()
                response = http.request("POST", endpoint, body=body, headers=headers)
            elif isinstance(data, (str, dict)):
                if isinstance(data, dict):
                    data = json.dumps(data)
                headers["Content-Type"] = "application/json"
                response = http.request("POST", endpoint, body=data, headers=headers)
            elif isinstance(data, bytes):
                response = http.request("POST", endpoint, body=data, headers=headers)
            else:
                raise ValueError(f"Unsupported data type: {type(data)}")

        if response.status not in (200, 201):
            error_details = response.data.decode("utf-8")
            raise HTTPStatusError(response.status, error_details)

        return json.loads(response.data.decode("utf-8"))
    finally:
        http.clear()


def patch(endpoint: str, headers: Dict, data: Union[Dict, bytes, str], multipart: bool = False) -> Dict:
    """Sends a PATCH request to the specified endpoint.

    Mirrors `post`: supports JSON dict/str/bytes payloads or multipart/form-data.
    """
    http = urllib3.PoolManager(retries=urllib3.Retry(3))
    try:
        if multipart:
            headers.pop("Content-Type", None)
            response = http.request(
                "PATCH",
                endpoint,
                fields=data if isinstance(data, dict) else {"file": data},
                headers=headers,
            )
        else:
            if isinstance(data, dict):
                data = json.dumps(data)
            if isinstance(data, str):
                headers["Content-Type"] = "application/json"
                response = http.request("PATCH", endpoint, body=data, headers=headers)
            elif isinstance(data, bytes):
                response = http.request("PATCH", endpoint, body=data, headers=headers)
            else:
                raise ValueError(f"Unsupported data type: {type(data)}")

        if response.status not in (200, 202):
            error_details = response.data.decode("utf-8")
            raise HTTPStatusError(response.status, error_details)

        return json.loads(response.data.decode("utf-8"))
    finally:
        http.clear()


def delete(endpoint: str, headers: Dict) -> Dict:
    """Sends a DELETE request to the specified endpoint."""
    http = urllib3.PoolManager(retries=urllib3.Retry(3))
    try:
        response = http.request("DELETE", endpoint, headers=headers)

        if response.status not in (200, 204):
            error_details = response.data.decode("utf-8")
            raise HTTPStatusError(response.status, error_details)
        return json.loads(response.data.decode("utf-8")) if response.data else {}
    finally:
        http.clear()


def _download_file_name(url: str, content_disposition: Optional[str]) -> str:
    if content_disposition:
        message = Message()
        message["Content-Disposition"] = content_disposition
        name = message.get_filename()
        if name and Path(name).name:
            return Path(name).name
    url_name = Path(unquote(urlparse(url).path)).name
    return url_name or "download"


def download_file(
    url: str,
    output_dir: Path,
    file_name: Optional[str] = None,
    console: Optional[Console] = None,
    chunk_size: int = 1024 * 1024,
) -> Path:
    """Streams a file from a URL into output_dir with a progress bar, without sending any credentials.

    The file name is `file_name` when given, otherwise the Content-Disposition header, otherwise the last URL path
    segment. The file is written to a unique `<name>.*.part` file and only moved in place after a complete download (length checked against Content-Length), so a failed download
    leaves no partial file under the final name. `console` selects where the progress bar is drawn (default: stdout).
    """
    output_dir = Path(output_dir)
    # 'urlopen' is used for the presigned https urls of the platform and the 'file://' urls of the unit tests
    with urllib.request.urlopen(url, timeout=DOWNLOAD_TIMEOUT_SECONDS) as response:  # noqa: S310
        name = (
            Path(file_name).name if file_name else _download_file_name(url, response.headers.get("Content-Disposition"))
        )
        output_dir.mkdir(parents=True, exist_ok=True)
        path_file = output_dir / name
        content_length = response.headers.get("Content-Length")
        total_bytes = int(content_length) if content_length is not None else None
        progress_bar = Progress(
            TextColumn("{task.description}"),
            BarColumn(),
            DownloadColumn(),
            TransferSpeedColumn(),
            TextColumn("ETA:"),
            TimeRemainingColumn(),
            TextColumn("| Elapsed:"),
            TimeElapsedColumn(),
            console=console,
        )
        # A unique temporary file per call, so concurrent downloads to the same destination never share a file.
        descriptor, partial_name = tempfile.mkstemp(dir=output_dir, prefix=f"{name}.", suffix=".part")
        path_partial_file = Path(partial_name)
        try:
            received_bytes = 0
            with progress_bar as progress, os.fdopen(descriptor, "wb") as file:
                task = progress.add_task(f"Downloading '{path_file.name}'", total=total_bytes)
                for chunk in iter(lambda: response.read(chunk_size), b""):
                    file.write(chunk)
                    received_bytes += len(chunk)
                    progress.update(task, advance=len(chunk))
            if total_bytes is not None and received_bytes != total_bytes:
                raise OSError(
                    f"Incomplete download of '{path_file.name}': got {received_bytes} of {total_bytes} bytes."
                )
            path_partial_file.replace(path_file)
        except BaseException:
            path_partial_file.unlink(missing_ok=True)
            raise

    return path_file
