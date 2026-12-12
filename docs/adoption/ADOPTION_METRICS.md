# APDO Adoption Metrics & Privacy-Preserving Tracking

This document defines how APDO measures post-launch adoption without adding telemetry to the Python package or using paid external analytics services.

## 1. Privacy Policy for Adoption Measurement

- **No package telemetry**: `apdo` never phones home and never collects user identities, IP addresses, machine identifiers, private datasets, DataLoader configurations, or local benchmark reports.
- **Public and owner-sanctioned sources only**: Metrics come solely from public GitHub REST APIs, public PyPI / PyPI Stats endpoints, and (optionally, when explicitly requested by the repository owner) authenticated GitHub Traffic APIs.
- **No recurring automation without owner approval**: Tracking is run manually on demand; no scheduled GitHub Actions workflow or external SaaS collector is provisioned automatically.

## 2. Metric Definitions and Caveats

| Category | Metric | Source | Token Required | Interpretation Caveat |
| --- | --- | --- | --- | --- |
| Discovery | GitHub stars, forks, watchers, topics | `api.github.com/repos/<repo>` | No | Unauthenticated requests are subject to GitHub's hourly IP rate limit (60 req/hr). |
| Engagement | Open issues, external PRs, external contributors | `api.github.com/repos/<repo>/contributors` & `/issues` | No | Distinguish owner activity (`OmegaMc1331`) from external users. |
| Distribution | GitHub release asset downloads | `api.github.com/repos/<repo>/releases` | No | Includes release verification scripts, bots, and mirrors; not unique users. |
| Distribution | PyPI recent & overall downloads | `pypistats.org/api/packages/apdo/recent` & `/overall` | No | Lags 24–48h for newly published packages (`status: "unavailable"`, `http_status: 404`). Includes CI, caches, mirrors, and bots; never equate with unique users. |
| Traffic (optional) | 14-day repository views and clones | `gh api repos/<repo>/traffic/{views,clones}` | Owner `gh` auth | GitHub retains only 14 days. Clone counts are heavily inflated by GitHub Actions CI matrix runs. |

## 3. Lightweight Adoption Tracker

The repository provides [`scripts/adoption_tracker.py`](../../scripts/adoption_tracker.py), a standard-library-only CLI tool with no third-party dependencies.

### Public-only snapshot (no token required)

```bash
python scripts/adoption_tracker.py --output adoption_snapshot.json
```

### Append to a local JSONL history log

```bash
python scripts/adoption_tracker.py --append-jsonl adoption_history.jsonl
```

### Owner snapshot including 14-day GitHub traffic

```bash
python scripts/adoption_tracker.py --include-traffic --output adoption_snapshot.json
```

### Explicit unavailable states

Whenever an upstream source is unreachable, rate-limited, or has not yet indexed the package (such as `pypistats.org` returning `404` on launch day), the tracker records `"status": "unavailable"`, the HTTP status or exception reason, and `null` values rather than substituting zeros or synthetic numbers.

## 4. Recommended Review Cadence

After the repository owner chooses to publish launch announcements:

1. **Day 1, Day 7, Day 30**: Run `python scripts/adoption_tracker.py --include-traffic --append-jsonl <local-log>` to capture stars, forks, issues, PyPI download estimates once indexed, and 14-day GitHub traffic before GitHub's 14-day rolling window rolls over.
2. **Qualitative signal**: Prioritize external GitHub issues, bug reports, pull requests, and concrete benchmark feedback over raw download or clone counts when planning `v1.0.x` or `v1.1.0`.
