from __future__ import annotations

import argparse
import json
import subprocess
import urllib.error
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

USER_AGENT = "apdo-adoption-tracker/1.0 (+https://github.com/OmegaMc1331/automatic-pytorch-dataloader-optimizer)"


def _fetch_json(url: str, timeout: float = 15.0) -> tuple[Any | None, dict[str, Any]]:
    req = urllib.request.Request(
        url, headers={"User-Agent": USER_AGENT, "Accept": "application/json"}
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            body = resp.read().decode("utf-8")
            return json.loads(body), {
                "status": "available",
                "http_status": resp.status,
                "source": url,
            }
    except urllib.error.HTTPError as exc:
        return None, {
            "status": "unavailable",
            "http_status": exc.code,
            "reason": str(exc.reason),
            "source": url,
        }
    except Exception as exc:
        return None, {
            "status": "unavailable",
            "reason": f"{type(exc).__name__}: {exc}",
            "source": url,
        }


def _fetch_gh_traffic(repo: str, endpoint: str) -> dict[str, Any]:
    try:
        proc = subprocess.run(
            ["gh", "api", f"repos/{repo}/traffic/{endpoint}"],
            capture_output=True,
            text=True,
            timeout=15,
            check=False,
        )
        if proc.returncode != 0:
            return {
                "status": "unavailable",
                "source": f"gh api repos/{repo}/traffic/{endpoint}",
                "reason": proc.stderr.strip() or f"exit code {proc.returncode}",
            }
        data = json.loads(proc.stdout)
        return {
            "status": "available",
            "source": f"gh api repos/{repo}/traffic/{endpoint}",
            "count": data.get("count"),
            "uniques": data.get("uniques"),
        }
    except FileNotFoundError:
        return {
            "status": "unavailable",
            "source": f"gh api repos/{repo}/traffic/{endpoint}",
            "reason": "gh CLI not installed",
        }
    except Exception as exc:
        return {
            "status": "unavailable",
            "source": f"gh api repos/{repo}/traffic/{endpoint}",
            "reason": f"{type(exc).__name__}: {exc}",
        }


def collect_snapshot(repo: str, package: str, *, include_traffic: bool = False) -> dict[str, Any]:
    timestamp = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")

    repo_data, repo_meta = _fetch_json(f"https://api.github.com/repos/{repo}")
    contrib_data, contrib_meta = _fetch_json(
        f"https://api.github.com/repos/{repo}/contributors?per_page=100"
    )
    releases_data, releases_meta = _fetch_json(
        f"https://api.github.com/repos/{repo}/releases?per_page=20"
    )
    pypi_data, pypi_meta = _fetch_json(f"https://pypi.org/pypi/{package}/json")
    pypistats_recent, pypistats_recent_meta = _fetch_json(
        f"https://pypistats.org/api/packages/{package}/recent"
    )
    pypistats_overall, pypistats_overall_meta = _fetch_json(
        f"https://pypistats.org/api/packages/{package}/overall"
    )

    owner = repo.split("/")[0]
    contributors_total: int | None = None
    external_contributors: int | None = None
    if isinstance(contrib_data, list):
        contributors_total = len(contrib_data)
        external_contributors = sum(
            1 for entry in contrib_data if isinstance(entry, dict) and entry.get("login") != owner
        )

    releases_summary: list[dict[str, Any]] = []
    if isinstance(releases_data, list):
        for rel in releases_data[:5]:
            if not isinstance(rel, dict):
                continue
            assets = [
                {
                    "name": asset.get("name"),
                    "download_count": asset.get("download_count"),
                }
                for asset in rel.get("assets") or []
                if isinstance(asset, dict)
            ]
            releases_summary.append(
                {
                    "tag_name": rel.get("tag_name"),
                    "published_at": rel.get("published_at"),
                    "prerelease": rel.get("prerelease"),
                    "asset_downloads_total": sum(
                        a["download_count"]
                        for a in assets
                        if isinstance(a.get("download_count"), int)
                    ),
                    "assets": assets,
                }
            )

    github_section: dict[str, Any] = {
        "status": repo_meta["status"],
        "source": repo_meta["source"],
        "stars": repo_data.get("stargazers_count") if isinstance(repo_data, dict) else None,
        "forks": repo_data.get("forks_count") if isinstance(repo_data, dict) else None,
        "open_issues": repo_data.get("open_issues_count") if isinstance(repo_data, dict) else None,
        "subscribers": repo_data.get("subscribers_count") if isinstance(repo_data, dict) else None,
        "topics": repo_data.get("topics") if isinstance(repo_data, dict) else None,
        "contributors_status": contrib_meta["status"],
        "contributors_total": contributors_total,
        "external_contributors": external_contributors,
        "releases_status": releases_meta["status"],
        "recent_releases": releases_summary,
    }
    if repo_meta["status"] != "available":
        github_section["reason"] = repo_meta.get("reason")

    if include_traffic:
        github_section["traffic_views_14d"] = _fetch_gh_traffic(repo, "views")
        github_section["traffic_clones_14d"] = _fetch_gh_traffic(repo, "clones")
    else:
        github_section["traffic_views_14d"] = {
            "status": "not_requested",
            "reason": "pass --include-traffic with authenticated owner gh CLI",
        }
        github_section["traffic_clones_14d"] = {
            "status": "not_requested",
            "reason": "pass --include-traffic with authenticated owner gh CLI",
        }

    pypi_section: dict[str, Any] = {
        "metadata_status": pypi_meta["status"],
        "metadata_source": pypi_meta["source"],
        "latest_version": (pypi_data.get("info") or {}).get("version")
        if isinstance(pypi_data, dict)
        else None,
        "downloads_recent": {
            "status": pypistats_recent_meta["status"],
            "source": pypistats_recent_meta["source"],
            "data": pypistats_recent.get("data") if isinstance(pypistats_recent, dict) else None,
            **(
                {"http_status": pypistats_recent_meta["http_status"]}
                if "http_status" in pypistats_recent_meta
                else {}
            ),
            **(
                {"reason": pypistats_recent_meta["reason"]}
                if "reason" in pypistats_recent_meta
                else {}
            ),
        },
        "downloads_overall": {
            "status": pypistats_overall_meta["status"],
            "source": pypistats_overall_meta["source"],
            "data": pypistats_overall.get("data") if isinstance(pypistats_overall, dict) else None,
            **(
                {"http_status": pypistats_overall_meta["http_status"]}
                if "http_status" in pypistats_overall_meta
                else {}
            ),
            **(
                {"reason": pypistats_overall_meta["reason"]}
                if "reason" in pypistats_overall_meta
                else {}
            ),
        },
        "caveat": (
            "PyPI download estimates include CI runners, mirrors, caches, bots, and "
            "repeated installs; they are not unique user counts."
        ),
    }

    return {
        "schema_version": 1,
        "recorded_at_utc": timestamp,
        "repository": repo,
        "package": package,
        "github": github_section,
        "pypi": pypi_section,
    }


def main() -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Record public GitHub and PyPI adoption metrics for APDO without private tokens."
        )
    )
    parser.add_argument(
        "--repo",
        default="OmegaMc1331/automatic-pytorch-dataloader-optimizer",
        help="GitHub owner/name repository identifier",
    )
    parser.add_argument(
        "--package",
        default="apdo",
        help="PyPI package name",
    )
    parser.add_argument(
        "--include-traffic",
        action="store_true",
        help="Query authenticated owner-only GitHub traffic endpoints via gh CLI",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Optional JSON file path to write the snapshot",
    )
    parser.add_argument(
        "--append-jsonl",
        type=Path,
        default=None,
        help="Optional JSONL log path to append the snapshot",
    )
    args = parser.parse_args()

    snapshot = collect_snapshot(
        args.repo,
        args.package,
        include_traffic=args.include_traffic,
    )
    serialized = json.dumps(snapshot, indent=2, sort_keys=True)
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(serialized + "\n", encoding="utf-8")
    if args.append_jsonl is not None:
        args.append_jsonl.parent.mkdir(parents=True, exist_ok=True)
        with args.append_jsonl.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(snapshot, sort_keys=True) + "\n")
    print(serialized)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
