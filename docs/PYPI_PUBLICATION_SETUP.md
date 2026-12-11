# APDO PyPI Publication Setup

## A. Purpose

This document lists the one-time owner setup required before the manual
publication workflow can be used. It does not authorize a publication. Setup must
not create a long-lived PyPI API token.

## B. Required owner accounts

- GitHub repository owner: `OmegaMc1331`
- PyPI account with two-factor authentication enabled
- TestPyPI account with two-factor authentication enabled

The PyPI and TestPyPI accounts must be able to create a pending trusted publisher
for the project name `apdo`.

## C. GitHub environments

Current repository state: both environments are configured.

- `testpypi`: environment id `30159685271`
- `pypi`: environment id `30159705244`

Required protection for each environment:

| Setting | Value |
| --- | --- |
| Required reviewers | `OmegaMc1331` |
| Prevent self-review | Disabled |
| Wait timer | `0` minutes |
| Deployment branches | Selected branch `main` |
| Environment secrets | None |
| Admins can bypass | Disabled |

`Prevent self-review` must remain disabled while the repository has a single
maintainer; otherwise the owner cannot approve their own deployment. The manual
workflow also checks that it was dispatched from `main`.

To recreate the environments, use `Settings > Environments > New environment`. If
the GitHub API is preferred, these commands create or update the environments,
add the owner as a required reviewer, and restrict deployments to `main`. The
branch-policy `POST` returns a conflict if the `main` policy already exists; treat
that as already configured:

```bash
OWNER=OmegaMc1331
REPO=automatic-pytorch-dataloader-optimizer
OWNER_ID=104301205

for ENVIRONMENT in testpypi pypi; do
  gh api --method PUT "repos/${OWNER}/${REPO}/environments/${ENVIRONMENT}" \
    --input - <<JSON
{
  "wait_timer": 0,
  "prevent_self_review": false,
  "can_admins_bypass": false,
  "reviewers": [{"type": "User", "id": ${OWNER_ID}}],
  "deployment_branch_policy": {
    "protected_branches": false,
    "custom_branch_policies": true
  }
}
JSON
  gh api --method POST \
    "repos/${OWNER}/${REPO}/environments/${ENVIRONMENT}/deployment-branch-policies" \
    --input - <<JSON
{"name": "main", "type": "branch"}
JSON
done
```

Verify the result:

```bash
gh api "repos/OmegaMc1331/automatic-pytorch-dataloader-optimizer/environments"
```

Both environments must show a required reviewer and the `main` branch policy. If
the API rejects reviewer configuration, use the repository settings page instead.

## D. Trusted publishers

Current state: both trusted publishers are verified. The successful TestPyPI
upload on `2026-12-10` verified the TestPyPI fields through OIDC. The successful
production upload on `2026-12-11` verified the PyPI fields through OIDC. The PyPI
provenance identifies repository `OmegaMc1331/automatic-pytorch-dataloader-optimizer`,
workflow `.github/workflows/publish.yml`, ref `refs/heads/main`, environment
`pypi`, and run `48837595966`.

Create a pending publisher on [TestPyPI](https://test.pypi.org/manage/account/publishing/)
and one on [PyPI](https://pypi.org/manage/account/publishing/).

Use exactly these values:

| Field | Value |
| --- | --- |
| PyPI project name | `apdo` |
| Owner | `OmegaMc1331` |
| Repository name | `automatic-pytorch-dataloader-optimizer` |
| Workflow name | `publish.yml` |
| Environment name | `testpypi` on TestPyPI; `pypi` on PyPI |

The workflow file must be named `publish.yml`. It is a top-level,
non-reusable workflow so trusted publishing is supported.

A pending publisher does not reserve the package name. If either index reports
that `apdo` is already owned by another account, stop. Do not rename the project
and do not publish under a different name without owner approval.

## E. Workflow inputs

The only supported trigger is manual `workflow_dispatch` from `main`.

| Target | Confirmation | Effect |
| --- | --- | --- |
| `verify` | `VERIFY` | Verify release, artifacts, isolated installs, extras, and dependency audits. No upload. |
| `testpypi` | `PUBLISH-TESTPYPI` | Run verification, then publish to TestPyPI after environment approval. |
| `pypi` | `PUBLISH-PYPI` | Run production gates, verify the existing TestPyPI release, then publish to PyPI after environment approval. |

The workflow does not build distributions. It downloads the immutable GitHub
release assets and verifies their digests before every upload.

## F. Verification run

Run verification before requesting any upload approval:

```bash
gh workflow run publish.yml \
  --ref main \
  -f target=verify \
  -f release_tag=v1.0.0 \
  -f confirmation=VERIFY
```

Then inspect the run:

```bash
gh run list --workflow publish.yml --limit 1
gh run watch <run-id>
```

`verify` must pass before a TestPyPI request is made. It qualifies wheel, sdist,
and every optional extra on Linux, and records isolated install reports,
environment snapshots, and dependency audits.

## G. Publication sequence

TestPyPI is complete: run `48644279926` passed, including index verification and
published wheel/sdist qualification. Production PyPI is also complete: run
`48837595966` passed, including index verification and published wheel, sdist,
unpinned, and extras qualification.

The conditions for the completed production release were:

1. Accepted sdist local-path warning for exact `v1.0.0` (recorded
   `2026-12-09`).
2. Accepted upstream dependency findings for `v1.0.0` (recorded `2026-12-09`).
3. Confirmed both protected GitHub environments.
4. Verified both trusted publishers.
5. Approved the `verify` run (`48639502684`, passed `2026-12-09`).
6. Completed and verified TestPyPI publication (`48644279926`, passed
   `2026-12-10`).
7. Explicitly authorized and approved the PyPI publication (`48837595966`,
   passed `2026-12-11`).

The production command used was:

```bash
gh workflow run publish.yml \
  --ref main \
  -f target=pypi \
  -f release_tag=v1.0.0 \
  -f confirmation=PUBLISH-PYPI
```

The workflow paused at the `pypi` environment and uploaded the same immutable
wheel and sdist to PyPI. It then verified and qualified the published PyPI
release. Do not dispatch `pypi` again for `1.0.0`; PyPI filenames are immutable.

## H. Credentials and recovery

- Do not add `PYPI_API_TOKEN` or any other upload credential to the repository.
- Publishing uses GitHub OIDC only.
- Never use `skip-existing` for the production upload.
- Never rebuild, replace, or re-upload a different artifact for the same version.
- A bad publication is yanked, not deleted. A replacement uses a new version.
- Follow `docs/RELEASE_MAINTENANCE.md` for incidents and future releases.
