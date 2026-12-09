from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

DEFAULT_REPOSITORY = "OmegaMc1331/automatic-pytorch-dataloader-optimizer"


class VerificationError(RuntimeError):
    pass


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise VerificationError(message)


def _headers() -> dict[str, str]:
    headers = {
        "Accept": "application/vnd.github+json",
        "User-Agent": "apdo-release-verifier/1.0",
        "X-GitHub-Api-Version": "2022-11-28",
    }
    token = os.environ.get("GH_TOKEN") or os.environ.get("GITHUB_TOKEN")
    if token:
        headers["Authorization"] = f"Bearer {token}"
    return headers


def _get_json(url: str) -> dict[str, Any]:
    request = urllib.request.Request(url, headers=_headers())
    with urllib.request.urlopen(request, timeout=60) as response:
        return json.load(response)


def _git(*arguments: str) -> str:
    completed = subprocess.run(
        ["git", *arguments],
        check=True,
        capture_output=True,
        text=True,
    )
    return completed.stdout.strip()


def verify(repository: str, manifest_path: Path) -> dict[str, Any]:
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    tag = manifest["tag"]
    api = f"https://api.github.com/repos/{repository}"

    release = _get_json(f"{api}/releases/tags/{tag}")
    _require(release["tag_name"] == tag, f"release tag is {release['tag_name']!r}")
    _require(not release["draft"], "release is a draft")
    _require(not release["prerelease"], "release is a pre-release")
    _require(
        release["html_url"] == manifest["release_url"],
        "release URL does not match the manifest",
    )

    expected_assets = {item["filename"]: item for item in manifest["artifacts"]}
    checksum = manifest["checksums"]
    expected_assets[checksum["filename"]] = checksum
    actual_assets = {asset["name"]: asset for asset in release["assets"]}
    _require(
        set(actual_assets) >= set(expected_assets),
        f"release is missing assets: {sorted(set(expected_assets) - set(actual_assets))}",
    )
    assets: dict[str, Any] = {}
    for filename, expected in expected_assets.items():
        asset = actual_assets[filename]
        _require(asset["size"] == expected["size"], f"release asset size mismatch: {filename}")
        _require(
            asset.get("digest") == f"sha256:{expected['sha256']}",
            f"release asset digest mismatch: {filename}",
        )
        _require(asset["state"] == "uploaded", f"release asset is not uploaded: {filename}")
        assets[filename] = {
            "id": asset["id"],
            "size": asset["size"],
            "digest": asset["digest"],
            "download_url": asset["browser_download_url"],
        }

    reference = _get_json(f"{api}/git/ref/tags/{tag}")
    _require(reference["object"]["type"] == "tag", f"{tag} is not an annotated tag")
    _require(
        reference["object"]["sha"] == manifest["tag_object"],
        "annotated tag object does not match the manifest",
    )
    tag_object = _get_json(f"{api}/git/tags/{manifest['tag_object']}")
    _require(tag_object["tag"] == tag, "annotated tag name does not match")
    _require(
        tag_object["object"]["type"] == "commit",
        "annotated tag does not point to a commit",
    )
    _require(
        tag_object["object"]["sha"] == manifest["release_commit"],
        "annotated tag target commit does not match the manifest",
    )

    ci_run = _get_json(f"{api}/actions/runs/{manifest['ci_run_id']}")
    _require(ci_run["status"] == "completed", "release CI run is not complete")
    _require(ci_run["conclusion"] == "success", "release CI run did not succeed")
    _require(ci_run["head_sha"] == manifest["release_commit"], "release CI head SHA mismatch")

    _require(_git("rev-parse", tag) == manifest["tag_object"], "local tag object mismatch")
    _require(
        _git("rev-list", "-n", "1", tag) == manifest["release_commit"],
        "local tag target mismatch",
    )

    return {
        "status": "verified",
        "repository": repository,
        "release_url": release["html_url"],
        "tag": tag,
        "tag_object": reference["object"]["sha"],
        "release_commit": tag_object["object"]["sha"],
        "ci_run": {
            "id": str(ci_run["id"]),
            "url": ci_run["html_url"],
            "conclusion": ci_run["conclusion"],
            "head_sha": ci_run["head_sha"],
        },
        "assets": assets,
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--repository", default=DEFAULT_REPOSITORY)
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()

    try:
        result = verify(args.repository, args.manifest)
    except (
        OSError,
        KeyError,
        VerificationError,
        subprocess.CalledProcessError,
        urllib.error.URLError,
    ) as exc:
        print(f"GitHub release verification failed: {exc}", file=sys.stderr)
        return 1

    payload = json.dumps(result, indent=2, sort_keys=True)
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(payload + "\n", encoding="utf-8")
    print(payload)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
