# APDO v1.0.0 Initial Adoption Baseline

Recorded on **2026-12-11 at 22:44:43 UTC** from publicly accessible repository and package endpoints plus authenticated owner-level GitHub traffic endpoints. Raw machine-readable evidence is stored in [`benchmarks/evidence-adoption-v1.0.0/adoption_baseline.json`](../../benchmarks/evidence-adoption-v1.0.0/adoption_baseline.json).

## 1. Summary Baseline

| Metric | Observed Value | Status | Source | Date (UTC) |
| --- | --- | --- | --- | --- |
| GitHub stars | `2` | Available | `https://api.github.com/repos/OmegaMc1331/automatic-pytorch-dataloader-optimizer` | 2026-12-11 |
| GitHub forks | `0` | Available | GitHub REST API (`/repos/...`) | 2026-12-11 |
| Open issues | `0` | Available | GitHub REST API (`/repos/.../issues?state=all`: 1 closed owner PR `#1`) | 2026-12-11 |
| Total contributors | `1` (`OmegaMc1331`) | Available | GitHub REST API (`/repos/.../contributors`) | 2026-12-11 |
| External contributors | `0` | Available | Derived from `/contributors` excluding repository owner | 2026-12-11 |
| Repository topics (pre-audit) | `0` (`[]`) | Available | GitHub REST API (`/repos/...`) | 2026-12-11 |
| `v1.0.0` GitHub Release downloads | `32` total (`10` whl, `9` sdist, `3` evidence zip, `10` SHA256SUMS) | Available | GitHub REST API (`/repos/.../releases`) | 2026-12-11 |
| GitHub traffic views (14d) | `37` total, `4` unique | Available (owner) | `gh api repos/.../traffic/views` (2026-11-26 to 2026-12-09) | 2026-12-11 |
| GitHub traffic clones (14d) | `615` total, `129` unique | Available (owner) | `gh api repos/.../traffic/clones` (2026-11-26 to 2026-12-09) | 2026-12-11 |
| PyPI metadata (`apdo`) | Version `1.0.0` live | Available | `https://pypi.org/pypi/apdo/json` | 2026-12-11 |
| PyPI downloads (recent / overall) | Not yet indexed (`HTTP 404`) | Unavailable | `https://pypistats.org/api/packages/apdo/recent` and `/overall` | 2026-12-11 |
| Public web mentions | `0` verified independent mentions | Checked | Web search for `"automatic-pytorch-dataloader-optimizer"` and `apdo` + `pypi` + `pytorch` | 2026-12-11 |

## 2. Historical GitHub Release Asset Downloads

| Tag | Published (UTC) | Prerelease | Wheel | Sdist | Evidence Zip | Checksums | Total |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `v1.0.0` | 2026-12-08T19:55:48Z | No | 10 | 9 | 3 | 10 | 32 |
| `v0.9.1` | 2026-12-08T01:10:54Z | Yes | 2 | 2 | 2 | 2 | 8 |
| `v0.9.0` | 2026-12-07T01:04:00Z | Yes | 2 | 2 | 2 | 2 | 8 |
| `v0.8.0` | 2026-12-05T03:39:36Z | No | 2 | 2 | 2 | 2 | 8 |
| `v0.7.1` | 2026-12-05T00:15:28Z | No | 3 | 3 | 3 | 2 | 11 |

## 3. Interpretation Guardrails

- **Pre-launch state**: As of 2026-12-11, APDO v1.0.0 has been published to GitHub and PyPI but has not yet been publicly announced on external developer channels. All observed metrics represent a pre-launch baseline.
- **Downloads are not unique users**: GitHub release asset counts and future PyPI download estimates include automated CI runners, mirrors, security scanners, caches, and repeated developer verification installs.
- **Clone counts are CI-dominated**: The 14-day GitHub clone count (`615` clones, `129` uniques) reflects repeated GitHub Actions matrix workflows (lint, six OS/Python test jobs, integrations, distributed, build, and publish workflows) across development and release commits rather than external adoption.
- **PyPI download ingestion lag**: `pypistats.org` returned `HTTP 404` because `apdo` was published to PyPI on 2026-12-11 and PyPI BigQuery download aggregates typically lag by 24 to 48 hours. No download count is fabricated to fill this gap.
- **Zero telemetry**: No runtime telemetry exists in `apdo==1.0.0`. Adoption tracking relies exclusively on public platform APIs and owner-accessible GitHub repository analytics.
