# APDO PyPI Publication Audit

## A. Scope

This audit covers publication of the immutable `v1.0.0` GitHub release artifacts
to TestPyPI and PyPI. It records authorization status but does not itself
authorize an upload. The release is the source of truth; publication must not
rebuild or replace its assets.

Audit date: `2026-12-10`.

## B. Release identity

- Release:
  `https://github.com/OmegaMc1331/automatic-pytorch-dataloader-optimizer/releases/tag/v1.0.0`
- Tag object: `b60222971b15ca3e95cfeca0464452c798c3f0af`
- Release commit: `fed72d11df8af84e7beeda597d181a4a85cb38a5`
- Exact-commit CI: run `48145901132`, conclusion `success`
- Release state: Latest, not draft, not a pre-release

## C. Distribution files

| File | Size | SHA256 |
| --- | ---: | --- |
| `apdo-1.0.0-py3-none-any.whl` | `154156` | `dc51b765d7116b17b738bfd4fcd4cc77ae9b07b7d056f4e31815bde3c93e45d7` |
| `apdo-1.0.0.tar.gz` | `334623` | `88bf9058e8ac75d2856ea6cca43cd51bb86eee0203d05edf36beda4166b56ea5` |
| `SHA256SUMS` | `272` | `21a5f8a83d4d95f65fbea051c9b7d592855e22fe810475b0963fd6ee0d325e18` |

Both distributions were downloaded from the GitHub release and matched
`SHA256SUMS`. They were not built again during this audit.

## D. Package metadata

- Name: `apdo`
- Version: `1.0.0`
- Requires-Python: `>=3.10`
- Runtime dependency: `torch>=2.10`
- License expression: MIT
- Development status: Production/Stable
- Entry point: `apdo = apdo.cli:main`
- Typed marker: `py.typed` is present in the wheel
- Optional extras: `dev`, `lightning`, `transformers`, `integrations`
- Wheel contents: 40 files
- Sdist contents: 147 files

`twine check` passed for both distribution files.

## E. Name status

At release time on `2026-12-08`, `https://pypi.org/pypi/apdo/json` and
`https://test.pypi.org/pypi/apdo/json` both returned HTTP `404`.

After the authorized upload on `2026-12-10`,
`https://test.pypi.org/pypi/apdo/json` returns HTTP `200` for `apdo==1.0.0`.
`https://pypi.org/pypi/apdo/json` still returns HTTP `404`.

Status: TestPyPI ownership is claimed by the owner's trusted publisher and
verified by the successful OIDC exchange. PyPI ownership remains unverified
until the first production upload. A pending publisher does not reserve the
name.

## F. Findings

### F1. Sdist contains a local Windows path (warning)

`apdo-1.0.0/docs/V0.4.0_BASELINE_AUDIT.md` contains:

```text
C:\Users\aurel\Automatic PyTorch DataLoader Optimizer
```

The path is already present in the public repository and is not a credential,
token, or private key. The artifact verifier records it as a warning and does not
fail the release. On `2026-12-09` the owner accepted this known public path for
the exact `v1.0.0` artifacts. No corrective release is planned for this warning.
The `v1.0.0` assets must not be modified.

### F2. PyPI package-name ownership is unverified

TestPyPI ownership is claimed and verified by the published `apdo==1.0.0`
release. The PyPI JSON API still returns HTTP `404`; only the production
publishing account can confirm PyPI ownership through trusted publishing. If the
name is taken, stop. Do not rename the project or publish under another name
without approval.

### F3. Trusted publishers

The `testpypi` and `pypi` GitHub environments were configured on `2026-12-09`
with required reviewer `OmegaMc1331`, self-review prevention disabled, admin
bypass disabled, and a `main` branch deployment policy. The owner reported both
trusted publishers configured on `2026-12-09` with these values:

- Project: `apdo`
- Owner: `OmegaMc1331`
- Repository: `automatic-pytorch-dataloader-optimizer`
- Workflow: `publish.yml`
- Environment: `testpypi` or `pypi`

The successful TestPyPI upload on `2026-12-10` verified the TestPyPI fields
through OIDC. PyPI fields remain owner-attested because pending settings are not
exposed by the public API; the first PyPI OIDC exchange is the production check.
A mismatch must fail before upload; do not work around it with a token.

### F4. TestPyPI published; PyPI not published

TestPyPI run `48644279926` published `apdo==1.0.0` after owner approval. The
published wheel and sdist match the GitHub release hashes and have
subject-matched attestations. The published wheel and sdist both installed and
ran in isolated qualification jobs.

No PyPI upload has occurred. The release remains distributed through GitHub
Releases and TestPyPI. PyPI publication is not authorized.

### F5. Upstream dependency audit findings

Workflow run `48639502684` qualified the wheel, sdist, and every extra on Linux.
All installs and APDO reports passed. The dependency audit exited with findings
in the qualified PyTorch CPU environment:

- `filelock==4.2.4`: 30 advisories; fixed in `4.3.0`.
- `setuptools==78.1.0`: 5 advisories; fixed in `78.1.1`, `83.0.0`, or `84.1.0`.

`apdo` does not declare these packages directly. They come from the
`torch==2.15.0+cpu` dependency set. On `2026-12-09` the owner accepted this
upstream risk for `v1.0.0` with the caveat documented here. Do not modify the
release artifacts to work around the findings.

## G. Status

| Check | Status |
| --- | --- |
| Exact release identity | Pass |
| Asset hashes and sizes | Pass |
| `twine check` | Pass |
| Metadata and entry point | Pass |
| Archive content inspection | Pass with F1 warning; owner accepted exact `v1.0.0` |
| Credential scan | Pass; no credential patterns found |
| Package-name ownership | TestPyPI claimed; PyPI unverified |
| Trusted publishers | TestPyPI verified by OIDC; PyPI owner-attested |
| Environment protections | Configured; required reviewer and `main` branch policy |
| TestPyPI publication | Published and verified; run `48644279926` |
| PyPI publication | Not published; not authorized |
| Isolated Linux qualification | Pass; workflow run `48639502684` |
| Published TestPyPI qualification | Pass; wheel and sdist |
| Dependency audit of publication environments | Findings in upstream PyTorch dependencies; owner accepted risk |

## H. Commands used

```bash
python benchmarks/verify_github_release.py \
  --manifest packaging/pypi-v1.0.0.json \
  --output <evidence>/github-release.json

python benchmarks/verify_pypi_artifacts.py \
  --artifacts <downloaded-release-assets> \
  --manifest packaging/pypi-v1.0.0.json \
  --output <evidence>/artifact-verification.json

python -m twine check <downloaded-release-assets>/*
```

The manifest is `packaging/pypi-v1.0.0.json`. It records the expected release
identity, asset digests, and package metadata.
