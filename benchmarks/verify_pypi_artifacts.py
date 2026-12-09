from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
import tarfile
import zipfile
from email import policy
from email.parser import BytesParser
from pathlib import Path
from typing import Any

TEXT_SUFFIXES = {
    ".cfg",
    ".html",
    ".ini",
    ".json",
    ".md",
    ".py",
    ".rst",
    ".toml",
    ".txt",
    ".yaml",
    ".yml",
}
CREDENTIAL_PATTERNS = {
    "private key": re.compile(r"-----BEGIN (?:RSA |EC |OPENSSH |PGP )?PRIVATE KEY-----"),
    "aws access key": re.compile(r"AKIA[0-9A-Z]{16}"),
    "github token": re.compile(r"gh[pousr]_[A-Za-z0-9]{30,}"),
    "pypi token": re.compile(r"pypi-[A-Za-z0-9_-]{50,}"),
}
PRIVATE_PATH_PATTERNS = {
    "windows home path": re.compile(r"[A-Za-z]:\\Users\\[^\\\s]+"),
    "posix home path": re.compile(r"/home/[A-Za-z0-9._-]+/"),
}


class VerificationError(RuntimeError):
    pass


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise VerificationError(message)


def _metadata(message: Any) -> dict[str, Any]:
    project_urls: dict[str, str] = {}
    for value in message.get_all("Project-URL", []):
        key, separator, url = value.partition(",")
        _require(bool(separator), f"invalid Project-URL metadata: {value!r}")
        project_urls[key.strip()] = url.strip()
    return {
        "name": message.get("Name"),
        "version": message.get("Version"),
        "requires_python": message.get("Requires-Python"),
        "license_expression": message.get("License-Expression"),
        "classifiers": message.get_all("Classifier", []),
        "project_urls": project_urls,
        "requires_dist": message.get_all("Requires-Dist", []),
        "provides_extras": message.get_all("Provides-Extra", []),
    }


def _compare_metadata(actual: dict[str, Any], expected: dict[str, Any], source: str) -> None:
    for key in ("name", "version", "requires_python", "license_expression"):
        _require(
            actual[key] == expected[key],
            f"{source} metadata {key} is {actual[key]!r}; expected {expected[key]!r}",
        )
    for key in ("classifiers", "requires_dist", "provides_extras"):
        _require(
            sorted(actual[key]) == sorted(expected[key]),
            f"{source} metadata {key} does not match the release manifest",
        )
    _require(
        actual["project_urls"] == expected["project_urls"],
        f"{source} project URLs do not match the release manifest",
    )


def _scan_text(name: str, payload: bytes) -> tuple[list[str], list[str]]:
    suffix = Path(name).suffix.lower()
    if suffix not in TEXT_SUFFIXES or len(payload) > 2 * 1024 * 1024:
        return [], []
    text = payload.decode("utf-8", errors="replace")
    credentials = [label for label, pattern in CREDENTIAL_PATTERNS.items() if pattern.search(text)]
    paths = [label for label, pattern in PRIVATE_PATH_PATTERNS.items() if pattern.search(text)]
    return credentials, paths


def _wheel_summary(path: Path, expected: dict[str, Any]) -> dict[str, Any]:
    with zipfile.ZipFile(path) as archive:
        names = archive.namelist()
        metadata_names = [name for name in names if name.endswith(".dist-info/METADATA")]
        _require(len(metadata_names) == 1, "wheel must contain exactly one METADATA file")
        entry_names = [name for name in names if name.endswith(".dist-info/entry_points.txt")]
        _require(len(entry_names) == 1, "wheel must contain exactly one entry_points.txt file")
        license_names = [name for name in names if name.endswith(".dist-info/licenses/LICENSE")]
        _require(len(license_names) == 1, "wheel must contain the MIT license file")

        metadata = _metadata(
            BytesParser(policy=policy.default).parsebytes(archive.read(metadata_names[0]))
        )
        _compare_metadata(metadata, expected, "wheel")
        _require("apdo/py.typed" in names, "wheel is missing apdo/py.typed")
        _require("apdo/__init__.py" in names, "wheel is missing apdo/__init__.py")

        entry_points = archive.read(entry_names[0]).decode("utf-8").strip().splitlines()
        entry_points = [
            line.strip() for line in entry_points if line.strip() and not line.startswith("[")
        ]
        _require(
            entry_points == expected["entry_points"],
            "wheel console entry point is incorrect",
        )

        suspicious_paths = [
            name
            for name in names
            if any(
                token in name.lower()
                for token in (".env", "secret", "credential", "id_rsa", "token", ".pem")
            )
        ]
        _require(not suspicious_paths, f"wheel contains suspicious paths: {suspicious_paths}")

        findings: list[str] = []
        warnings: list[str] = []
        for name in names:
            if name.endswith("/"):
                continue
            credentials, paths = _scan_text(name, archive.read(name))
            findings.extend(f"{name}: {label}" for label in credentials)
            warnings.extend(f"{name}: {label}" for label in paths)
        _require(not findings, f"wheel contains credential markers: {findings}")

        return {
            "files": len(names),
            "metadata": metadata,
            "entry_points": entry_points,
            "py_typed": True,
            "license_sha256": hashlib.sha256(archive.read(license_names[0])).hexdigest(),
            "warnings": warnings,
        }


def _sdist_summary(path: Path, expected: dict[str, Any]) -> dict[str, Any]:
    root = f"apdo-{expected['version']}"
    required = {
        f"{root}/PKG-INFO",
        f"{root}/LICENSE",
        f"{root}/README.md",
        f"{root}/CHANGELOG.md",
        f"{root}/SECURITY.md",
        f"{root}/CONTRIBUTING.md",
        f"{root}/pyproject.toml",
        f"{root}/src/apdo/__init__.py",
        f"{root}/src/apdo/py.typed",
        f"{root}/tests/test_api_snapshot.py",
        f"{root}/benchmarks/verify_evidence.py",
    }

    with tarfile.open(path, "r:gz") as archive:
        members = [member for member in archive.getmembers() if member.isfile()]
        names = [member.name for member in members]
        _require(names, "sdist is empty")
        roots = {name.split("/", 1)[0] for name in names}
        _require(roots == {root}, f"unexpected sdist roots: {sorted(roots)}")

        missing = sorted(required - set(names))
        _require(not missing, f"sdist is missing required files: {missing}")

        forbidden = [
            name
            for name in names
            if name.endswith(".pyc")
            or "/__pycache__/" in name
            or "/.git/" in name
            or name.endswith("apdo-v1.0.0-evidence.zip")
        ]
        _require(not forbidden, f"sdist contains forbidden files: {forbidden}")
        suspicious_paths = [
            name
            for name in names
            if any(
                token in name.lower()
                for token in (".env", "secret", "credential", "id_rsa", "token", ".pem")
            )
        ]
        _require(not suspicious_paths, f"sdist contains suspicious paths: {suspicious_paths}")

        findings: list[str] = []
        warnings: list[str] = []
        for member in members:
            if (
                member.size > 2 * 1024 * 1024
                or Path(member.name).suffix.lower() not in TEXT_SUFFIXES
            ):
                continue
            extracted = archive.extractfile(member)
            if extracted is None:
                continue
            credentials, paths = _scan_text(member.name, extracted.read())
            findings.extend(f"{member.name}: {label}" for label in credentials)
            warnings.extend(f"{member.name}: {label}" for label in paths)
        _require(not findings, f"sdist contains credential markers: {findings}")

        metadata_member = archive.extractfile(f"{root}/PKG-INFO")
        _require(metadata_member is not None, "sdist PKG-INFO cannot be read")
        metadata = _metadata(BytesParser(policy=policy.default).parsebytes(metadata_member.read()))
        license_member = archive.extractfile(f"{root}/LICENSE")
        _require(license_member is not None, "sdist LICENSE cannot be read")
        license_sha256 = hashlib.sha256(license_member.read()).hexdigest()

    _compare_metadata(metadata, expected, "sdist")
    return {
        "files": len(names),
        "metadata": metadata,
        "license_sha256": license_sha256,
        "warnings": warnings,
    }


def verify(artifacts_dir: Path, manifest_path: Path) -> dict[str, Any]:
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    expected = manifest["metadata"]
    expected_files = {item["filename"] for item in manifest["artifacts"]}
    checksum_info = manifest["checksums"]
    expected_files.add(checksum_info["filename"])
    actual_files = {path.name for path in artifacts_dir.iterdir() if path.is_file()}
    _require(
        actual_files == expected_files,
        f"artifact directory contains {sorted(actual_files)}; expected {sorted(expected_files)}",
    )

    checks = {
        "tag": manifest["tag"],
        "version": manifest["version"],
        "release_commit": manifest["release_commit"],
        "tag_object": manifest["tag_object"],
        "artifacts": {},
    }
    for item in manifest["artifacts"]:
        path = artifacts_dir / item["filename"]
        _require(path.stat().st_size == item["size"], f"size mismatch for {path.name}")
        _require(_sha256(path) == item["sha256"], f"SHA-256 mismatch for {path.name}")
        checks["artifacts"][path.name] = {"sha256": item["sha256"], "size": item["size"]}

    checksum_path = artifacts_dir / checksum_info["filename"]
    _require(checksum_path.stat().st_size == checksum_info["size"], "SHA256SUMS size mismatch")
    _require(_sha256(checksum_path) == checksum_info["sha256"], "SHA256SUMS digest mismatch")
    checksum_entries: dict[str, str] = {}
    for line in checksum_path.read_text(encoding="utf-8").splitlines():
        fields = line.split()
        if not fields:
            continue
        _require(len(fields) == 2, f"invalid SHA256SUMS line: {line!r}")
        _require(fields[1] not in checksum_entries, f"duplicate SHA256SUMS entry: {fields[1]}")
        checksum_entries[fields[1]] = fields[0]
    for item in manifest["artifacts"]:
        _require(
            checksum_entries.get(item["filename"]) == item["sha256"],
            f"SHA256SUMS entry mismatch for {item['filename']}",
        )
    checks["checksums"] = checksum_entries

    wheel_path = next(
        artifacts_dir / item["filename"]
        for item in manifest["artifacts"]
        if item["filename"].endswith(".whl")
    )
    sdist_path = next(
        artifacts_dir / item["filename"]
        for item in manifest["artifacts"]
        if item["filename"].endswith(".tar.gz")
    )
    checks["wheel"] = _wheel_summary(wheel_path, expected)
    checks["sdist"] = _sdist_summary(sdist_path, expected)
    _require(
        checks["wheel"]["license_sha256"] == checks["sdist"]["license_sha256"],
        "wheel and sdist license files differ",
    )
    checks["warnings"] = checks["wheel"]["warnings"] + checks["sdist"]["warnings"]
    checks["status"] = "verified"
    return checks


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--artifacts", required=True, type=Path)
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()

    try:
        result = verify(args.artifacts, args.manifest)
    except (OSError, KeyError, VerificationError, zipfile.BadZipFile, tarfile.TarError) as exc:
        print(f"artifact verification failed: {exc}", file=sys.stderr)
        return 1

    payload = json.dumps(result, indent=2, sort_keys=True)
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(payload + "\n", encoding="utf-8")
    print(payload)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
