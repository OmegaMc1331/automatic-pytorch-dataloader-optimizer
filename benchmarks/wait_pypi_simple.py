from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
import time
import urllib.error
import urllib.request
from collections.abc import Sequence
from pathlib import Path
from typing import Any

# Exact Accept header sent by pip's Simple API collector, plus HTML fallback.
# PyPI/Fastly varies responses on `Accept`, so checking both without
# `Cache-Control: no-cache` verifies what `pip` actually receives from the CDN.
PIP_SIMPLE_ACCEPT = (
    "application/vnd.pypi.simple.v1+json, application/vnd.pypi.simple.v1+html; q=0.1, "
    "text/html; q=0.01"
)
DEFAULT_ACCEPT_HEADERS: tuple[str, ...] = (PIP_SIMPLE_ACCEPT, "text/html")
_HREF_RE = re.compile(r'href="([^"]+)"', re.IGNORECASE)


def _fetch_simple_files(
    simple_url: str,
    timeout_s: float = 20.0,
    accept: str = PIP_SIMPLE_ACCEPT,
) -> dict[str, str | None]:
    request = urllib.request.Request(
        simple_url,
        headers={
            "Accept": accept,
            "User-Agent": "apdo-release-verifier/1.1",
        },
    )
    with urllib.request.urlopen(request, timeout=timeout_s) as response:
        content_type = response.headers.get("Content-Type", "")
        raw = response.read().decode("utf-8", errors="replace")

    files: dict[str, str | None] = {}
    if "json" in content_type.lower():
        payload = json.loads(raw)
        for item in payload.get("files", ()):
            name = item.get("filename")
            if not isinstance(name, str):
                continue
            hashes = item.get("hashes") or {}
            sha256 = hashes.get("sha256")
            files[name] = str(sha256) if isinstance(sha256, str) else None
        return files

    for href in _HREF_RE.findall(raw):
        base, _, frag = href.partition("#")
        filename = base.rsplit("/", 1)[-1]
        sha256 = None
        if frag.startswith("sha256="):
            sha256 = frag.split("=", 1)[1].strip()
        if filename:
            files[filename] = sha256
    return files


def _probe_pip_resolution(
    *,
    pip_python: str,
    index_url: str,
    project: str,
    version: str,
) -> tuple[bool, str | None]:
    cmd = [
        pip_python,
        "-m",
        "pip",
        "install",
        "--no-cache-dir",
        "--dry-run",
        "--no-deps",
        "--only-binary=:all:",
        "--index-url",
        f"{index_url.rstrip('/')}/simple/",
        f"{project}=={version}",
    ]
    completed = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if completed.returncode == 0:
        return True, None
    stderr = (completed.stderr or completed.stdout or "").strip()
    first_line = stderr.splitlines()[-1] if stderr else f"pip exit code {completed.returncode}"
    return False, f"pip dry-run failed: {first_line}"


def wait_for_simple_visibility(
    *,
    index_url: str,
    project: str,
    expected_files: dict[str, str],
    version: str | None = None,
    timeout_s: float = 180.0,
    interval_s: float = 10.0,
    min_consecutive_hits: int = 2,
    accept_headers: Sequence[str] = DEFAULT_ACCEPT_HEADERS,
    pip_python: str | None = None,
    fetcher: Any = None,
    pip_prober: Any = _probe_pip_resolution,
    sleeper: Any = time.sleep,
    clock: Any = time.monotonic,
) -> dict[str, Any]:
    if timeout_s <= 0.0:
        raise ValueError("timeout_s must be positive")
    if interval_s <= 0.0:
        raise ValueError("interval_s must be positive")
    if min_consecutive_hits < 1:
        raise ValueError("min_consecutive_hits must be >= 1")
    if not expected_files:
        raise ValueError("expected_files must not be empty")
    if pip_python is not None and not version:
        raise ValueError("version is required when pip_python is provided")

    simple_url = f"{index_url.rstrip('/')}/simple/{project}/"
    started = clock()
    attempts = 0
    consecutive_hits = 0
    last_missing: list[str] = []
    last_error: str | None = None
    checked_headers = tuple(accept_headers) if fetcher is None else (PIP_SIMPLE_ACCEPT,)

    while True:
        attempts += 1
        elapsed = max(0.0, clock() - started)
        missing_union: set[str] = set()
        attempt_error: str | None = None

        for accept in checked_headers:
            try:
                if fetcher is None:
                    visible = _fetch_simple_files(simple_url, accept=accept)
                else:
                    visible = fetcher(simple_url)
            except urllib.error.HTTPError as exc:
                if exc.code == 404:
                    visible = {}
                    attempt_error = f"HTTP 404 ({simple_url})"
                else:
                    raise RuntimeError(
                        f"Simple API query failed with non-retryable HTTP {exc.code}: {simple_url}"
                    ) from exc
            except urllib.error.URLError as exc:
                visible = {}
                attempt_error = f"URLError: {exc.reason}"

            for filename, expected_sha in expected_files.items():
                if filename not in visible:
                    missing_union.add(filename)
                    continue
                observed_sha = visible[filename]
                if observed_sha is not None and observed_sha.lower() != expected_sha.lower():
                    raise RuntimeError(
                        f"SHA-256 mismatch on Simple API for {filename}: "
                        f"expected {expected_sha}, observed {observed_sha}"
                    )

        if not missing_union and attempt_error is None and pip_python is not None:
            pip_ok, pip_err = pip_prober(
                pip_python=pip_python,
                index_url=index_url,
                project=project,
                version=str(version),
            )
            if not pip_ok:
                attempt_error = pip_err

        if not missing_union and attempt_error is None:
            consecutive_hits += 1
            if consecutive_hits >= min_consecutive_hits:
                return {
                    "status": "visible",
                    "simple_url": simple_url,
                    "attempts": attempts,
                    "consecutive_hits": consecutive_hits,
                    "elapsed_s": round(elapsed, 3),
                    "checked_accept_headers": list(checked_headers),
                    "pip_dry_run_verified": pip_python is not None,
                    "verified_files": sorted(expected_files),
                }
        else:
            consecutive_hits = 0

        last_missing = sorted(missing_union)
        last_error = attempt_error
        print(
            f"[wait_pypi_simple] attempt={attempts} elapsed={elapsed:.1f}s "
            f"consecutive_hits={consecutive_hits}/{min_consecutive_hits} "
            f"missing={last_missing} error={last_error}",
            file=sys.stderr,
            flush=True,
        )
        if elapsed >= timeout_s:
            raise TimeoutError(
                f"Timed out after {elapsed:.1f}s ({attempts} attempts) waiting for "
                f"{sorted(expected_files)} on {simple_url}; missing={last_missing}, "
                f"last_error={last_error}"
            )
        remaining = max(0.0, timeout_s - elapsed)
        sleep_step = min(interval_s, 3.0) if consecutive_hits > 0 else interval_s
        sleeper(min(sleep_step, remaining))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Wait with bounded retries until published distributions are visible "
            "on a PyPI Simple API and optionally resolvable by pip."
        )
    )
    parser.add_argument("--index-url", required=True, help="Base index URL, e.g. https://pypi.org")
    parser.add_argument(
        "--manifest", required=True, type=Path, help="Release verification manifest JSON"
    )
    parser.add_argument("--timeout-s", type=float, default=180.0)
    parser.add_argument("--interval-s", type=float, default=10.0)
    parser.add_argument("--min-consecutive-hits", type=int, default=2)
    parser.add_argument(
        "--pip-python",
        type=str,
        default=None,
        help="Optional Python executable to verify pip --dry-run resolution against the index",
    )
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args(argv)

    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    project = str(manifest["metadata"]["name"])
    version = str(manifest["version"])
    expected_files = {str(item["filename"]): str(item["sha256"]) for item in manifest["artifacts"]}

    try:
        result = wait_for_simple_visibility(
            index_url=args.index_url,
            project=project,
            version=version,
            expected_files=expected_files,
            timeout_s=args.timeout_s,
            interval_s=args.interval_s,
            min_consecutive_hits=args.min_consecutive_hits,
            pip_python=args.pip_python,
        )
    except Exception as exc:
        print(f"wait_pypi_simple: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1

    text = json.dumps(result, indent=2, sort_keys=True)
    print(text)
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(text + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
