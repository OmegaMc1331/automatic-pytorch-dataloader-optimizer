from __future__ import annotations

import argparse
import base64
import hashlib
import json
import sys
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any

USER_AGENT = "apdo-release-verifier/1.0"


class VerificationError(RuntimeError):
    pass


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise VerificationError(message)


def _get_json(url: str) -> dict[str, Any]:
    request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(request, timeout=60) as response:
        return json.load(response)


def _download(url: str, destination: Path) -> None:
    request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    digest = hashlib.sha256()
    size = 0
    with urllib.request.urlopen(request, timeout=120) as response, destination.open("wb") as handle:
        for chunk in iter(lambda: response.read(1024 * 1024), b""):
            digest.update(chunk)
            size += len(chunk)
            handle.write(chunk)
    if size != destination.stat().st_size:
        raise VerificationError(f"incomplete download for {destination.name}")
    destination.with_suffix(destination.suffix + ".sha256").write_text(
        digest.hexdigest() + "\n",
        encoding="utf-8",
    )


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _attestation_summary(
    index_url: str,
    version: str,
    filename: str,
    expected_sha256: str,
) -> dict[str, Any]:
    quoted = urllib.parse.quote(filename)
    url = f"{index_url}/integrity/apdo/{version}/{quoted}/provenance"
    try:
        payload = _get_json(url)
    except urllib.error.HTTPError as exc:
        return {"status": "not_found", "http_status": exc.code, "url": url}

    matched = 0
    statements = 0
    for bundle in payload.get("attestation_bundles", []):
        for attestation in bundle.get("attestations", []):
            encoded = attestation.get("envelope", {}).get("statement")
            if not isinstance(encoded, str):
                continue
            statements += 1
            statement = json.loads(base64.b64decode(encoded))
            for subject in statement.get("subject", []):
                digest = subject.get("digest", {}).get("sha256")
                if subject.get("name") == filename and digest == expected_sha256:
                    matched += 1
    _require(statements > 0, f"no signed statement found for {filename}")
    _require(matched > 0, f"attestation subject does not match {filename}")
    return {
        "status": "present_subject_matched",
        "statements": statements,
        "matching_subjects": matched,
        "url": url,
    }


def verify(
    index_url: str,
    manifest_path: Path,
    download_dir: Path | None,
    require_attestations: bool,
) -> dict[str, Any]:
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    version = manifest["version"]
    index_url = index_url.rstrip("/")
    project = _get_json(f"{index_url}/pypi/apdo/{version}/json")
    info = project["info"]
    _require(info["name"].lower() == "apdo", f"unexpected project name: {info['name']!r}")
    _require(info["version"] == version, f"unexpected published version: {info['version']!r}")
    expected_metadata = manifest["metadata"]
    _require(
        info.get("requires_python") == expected_metadata["requires_python"],
        "published requires_python does not match the manifest",
    )
    _require(
        info.get("license_expression") == expected_metadata["license_expression"],
        "published license expression does not match the manifest",
    )
    _require(
        info.get("project_urls") == expected_metadata["project_urls"],
        "published project URLs do not match the manifest",
    )

    expected = {item["filename"]: item for item in manifest["artifacts"]}
    published = {item["filename"]: item for item in project.get("urls", [])}
    _require(
        set(published) == set(expected),
        f"published files are {sorted(published)}; expected {sorted(expected)}",
    )

    results: dict[str, Any] = {}
    for filename, expected_file in expected.items():
        file_info = published[filename]
        _require(not file_info.get("yanked", False), f"published file is yanked: {filename}")
        _require(
            file_info["size"] == expected_file["size"],
            f"published size mismatch for {filename}",
        )
        actual_sha256 = file_info.get("digests", {}).get("sha256")
        _require(
            actual_sha256 == expected_file["sha256"],
            f"published SHA-256 mismatch for {filename}",
        )
        if download_dir is not None:
            download_dir.mkdir(parents=True, exist_ok=True)
            destination = download_dir / filename
            _download(file_info["url"], destination)
            _require(
                destination.stat().st_size == expected_file["size"],
                f"downloaded size mismatch for {filename}",
            )
            _require(
                _sha256(destination) == expected_file["sha256"],
                f"download digest mismatch for {filename}",
            )
        attestation = _attestation_summary(index_url, version, filename, actual_sha256)
        if require_attestations:
            _require(
                attestation["status"] == "present_subject_matched",
                f"required attestation is unavailable for {filename}",
            )
        results[filename] = {
            "sha256": actual_sha256,
            "size": file_info["size"],
            "upload_time": file_info.get("upload_time_iso_8601"),
            "attestation": attestation,
        }

    return {
        "status": "verified",
        "index_url": index_url,
        "project_url": f"{index_url}/project/apdo/",
        "version_url": f"{index_url}/project/apdo/{version}/",
        "version": version,
        "requires_python": info.get("requires_python"),
        "license_expression": info.get("license_expression"),
        "files": results,
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--index-url", required=True)
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--download-dir", type=Path)
    parser.add_argument("--require-attestations", action="store_true")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()

    try:
        result = verify(
            args.index_url,
            args.manifest,
            args.download_dir,
            args.require_attestations,
        )
    except (OSError, KeyError, VerificationError, urllib.error.URLError) as exc:
        print(f"index verification failed: {exc}", file=sys.stderr)
        return 1

    payload = json.dumps(result, indent=2, sort_keys=True)
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(payload + "\n", encoding="utf-8")
    print(payload)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
