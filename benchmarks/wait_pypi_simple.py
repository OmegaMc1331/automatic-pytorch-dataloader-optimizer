from __future__ import annotations

import argparse
import json
import re
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

SIMPLE_JSON_ACCEPT = "application/vnd.pypi.simple.v1+json, text/html;q=0.5"
_HREF_RE = re.compile(r'href="([^"]+)"', re.IGNORECASE)


def _fetch_simple_files(simple_url: str, timeout_s: float = 20.0) -> dict[str, str | None]:
    request = urllib.request.Request(
        simple_url,
        headers={
            "Accept": SIMPLE_JSON_ACCEPT,
            "User-Agent": "apdo-release-verifier/1.1",
            "Cache-Control": "no-cache",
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


def wait_for_simple_visibility(
    *,
    index_url: str,
    project: str,
    expected_files: dict[str, str],
    timeout_s: float = 180.0,
    interval_s: float = 10.0,
    fetcher: Any = _fetch_simple_files,
    sleeper: Any = time.sleep,
    clock: Any = time.monotonic,
) -> dict[str, Any]:
    if timeout_s <= 0.0:
        raise ValueError("timeout_s must be positive")
    if interval_s <= 0.0:
        raise ValueError("interval_s must be positive")
    if not expected_files:
        raise ValueError("expected_files must not be empty")

    simple_url = f"{index_url.rstrip('/')}/simple/{project}/"
    started = clock()
    attempts = 0
    last_missing: list[str] = []
    last_error: str | None = None

    while True:
        attempts += 1
        elapsed = max(0.0, clock() - started)
        try:
            visible = fetcher(simple_url)
            last_error = None
        except urllib.error.HTTPError as exc:
            if exc.code == 404:
                visible = {}
                last_error = f"HTTP 404 ({simple_url})"
            else:
                raise RuntimeError(
                    f"Simple API query failed with non-retryable HTTP {exc.code}: {simple_url}"
                ) from exc
        except urllib.error.URLError as exc:
            visible = {}
            last_error = f"URLError: {exc.reason}"

        missing: list[str] = []
        for filename, expected_sha in expected_files.items():
            if filename not in visible:
                missing.append(filename)
                continue
            observed_sha = visible[filename]
            if observed_sha is not None and observed_sha.lower() != expected_sha.lower():
                raise RuntimeError(
                    f"SHA-256 mismatch on Simple API for {filename}: "
                    f"expected {expected_sha}, observed {observed_sha}"
                )

        if not missing and last_error is None:
            return {
                "status": "visible",
                "simple_url": simple_url,
                "attempts": attempts,
                "elapsed_s": round(elapsed, 3),
                "verified_files": sorted(expected_files),
            }

        last_missing = missing
        print(
            f"[wait_pypi_simple] attempt={attempts} elapsed={elapsed:.1f}s "
            f"missing={missing} error={last_error}",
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
        sleeper(min(interval_s, remaining))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Wait with bounded retries until published distributions are visible "
            "on a PyPI Simple API."
        )
    )
    parser.add_argument("--index-url", required=True, help="Base index URL, e.g. https://pypi.org")
    parser.add_argument(
        "--manifest", required=True, type=Path, help="Release verification manifest JSON"
    )
    parser.add_argument("--timeout-s", type=float, default=180.0)
    parser.add_argument("--interval-s", type=float, default=10.0)
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args(argv)

    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    project = str(manifest["metadata"]["name"])
    expected_files = {str(item["filename"]): str(item["sha256"]) for item in manifest["artifacts"]}

    try:
        result = wait_for_simple_visibility(
            index_url=args.index_url,
            project=project,
            expected_files=expected_files,
            timeout_s=args.timeout_s,
            interval_s=args.interval_s,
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
