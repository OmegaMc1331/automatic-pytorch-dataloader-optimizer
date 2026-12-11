# APDO PyPI Publication Report

## A. Summary

Status: **TestPyPI and production PyPI publication are complete and verified.**

| Item | Value |
| --- | --- |
| Package | `apdo` |
| Version | `1.0.0` |
| Source release | `v1.0.0` |
| Source commit | `fed72d11df8af84e7beeda597d181a4a85cb38a5` |
| TestPyPI status | `PUBLISHED_VERIFIED` |
| PyPI status | `PUBLISHED_VERIFIED` |
| Authorization status | `OWNER_AUTHORIZED_AND_APPROVED` |
| Package-name ownership | `TESTPYPI_CLAIMED; PYPI_CLAIMED` |
| GitHub environment protection | `CONFIGURED` |
| Trusted publishers | `TESTPYPI_VERIFIED; PYPI_VERIFIED` |
| Verification workflow | `PASS` (`48639502684`, `48644279926`, `48837595966`) |
| Dependency audit | `FINDINGS` |
| Owner risk decision | `ACCEPTED` |
| Sdist path decision | `ACCEPTED` |

PyPI project: `https://pypi.org/project/apdo/`
PyPI release: `https://pypi.org/project/apdo/1.0.0/`
PyPI JSON: `https://pypi.org/pypi/apdo/1.0.0/json`

## B. Completed gates

| Gate | Status | Evidence |
| --- | --- | --- |
| GitHub release identity | Pass | Tag object, release commit, CI run, and release URL match `packaging/pypi-v1.0.0.json` |
| Immutable asset hashes | Pass | Wheel and sdist match the release `SHA256SUMS` |
| `twine check` | Pass | Both distributions accepted |
| Metadata inspection | Pass | Name, version, Python range, license expression, classifiers, extras, entry point, and `py.typed` verified |
| Credential scan | Pass | No credential patterns found in the distributions |
| Workflow static validation | Pass | YAML parses and `actionlint` reports no errors |
| GitHub environment protection | Pass | `testpypi` and `pypi` require owner review; deployments are restricted to `main` |
| Local smoke qualification | Pass | Downloaded wheel installed outside the workspace; core and `integrations` reports passed on Windows |
| Isolated Linux qualification | Pass | Workflow run `48639502684`; wheel, sdist, and all extras passed |
| TestPyPI publication | Pass | Workflow run `48644279926`; immutable wheel and sdist uploaded |
| TestPyPI index verification | Pass | Hashes, metadata, and attestations matched the immutable release |
| TestPyPI installed qualification | Pass | Published wheel and sdist installed and ran in isolated environments |
| PyPI authorization | Pass | Owner explicitly authorized production publication and approved the `pypi` environment |
| PyPI publication | Pass | Workflow run `48837595966`; immutable wheel and sdist uploaded over OIDC |
| PyPI index verification | Pass | JSON `200`; hashes, metadata, and subject-matched attestations verified |
| PyPI provenance identity | Pass | Expected repository, workflow, `main` ref, `pypi` environment, and run |
| PyPI DSSE signature | Pass | Envelope signature verified with each attestation certificate |
| PyPI installed qualification | Pass | Core, unpinned, sdist, `lightning`, `transformers`, and `integrations` jobs passed |
| Local public PyPI qualification | Pass | Windows Python 3.12.10, `torch 2.15.0+cpu`; all six install variants passed |

### Owner decisions

On `2026-12-09` the owner accepted the exact `v1.0.0` sdist including the known
public Windows path. No corrective `v1.0.1` is planned for that warning.

The owner also accepted the upstream PyTorch dependency findings for `v1.0.0`
with the caveat documented below. The release artifacts must not be modified to
work around the findings.

On `2026-12-10` the owner explicitly authorized only TestPyPI. The upload and
qualification passed. On `2026-12-11` the owner explicitly authorized production
PyPI publication and approved the protected `pypi` deployment. No environment
bypass was used.

## C. Residual accepted findings

| Item | Status | Resolution |
| --- | --- | --- |
| Sdist local-path warning | Accepted | Exact `v1.0.0` accepted on `2026-12-09`; no corrective version |
| Upstream dependency audit | Accepted owner risk | Findings are in the PyTorch dependency set; `apdo` declares no vulnerable direct dependency |
| PyPI publication immutability | Accepted | `1.0.0` filenames are now immutable; a correction requires a new version |

The local-path finding is not a credential or private key. It is a warning
because the exact `v1.0.0` sdist contains a public repository path from an older
audit document. The owner accepted this path for exact `v1.0.0`. The `v1.0.0`
assets must not be modified.

The dependency audit exited with findings in every qualified environment:

- `filelock==4.2.4`: 30 advisories; fixed in `4.3.0`.
- `setuptools==78.1.0`: 5 advisories; fixed in `78.1.1`, `83.0.0`, or `84.1.0`.

These packages are not declared by `apdo`; they come from the qualified
`torch==2.15.0+cpu` environment. Do not silently upgrade unrelated dependencies
during artifact qualification.

## D. Artifact identity

| File | Size | SHA256 |
| --- | ---: | --- |
| `apdo-1.0.0-py3-none-any.whl` | `154156` | `dc51b765d7116b17b738bfd4fcd4cc77ae9b07b7d056f4e31815bde3c93e45d7` |
| `apdo-1.0.0.tar.gz` | `334623` | `88bf9058e8ac75d2856ea6cca43cd51bb86eee0203d05edf36beda4166b56ea5` |

PyPI upload times:

- wheel: `2026-12-11T17:56:19.635971Z`
- sdist: `2026-12-11T17:56:21.532164Z`

Evidence ZIP `apdo-v1.0.0-evidence.zip` is not a distribution and is not uploaded
to PyPI. No artifact was rebuilt for publication.

## E. Isolated qualification

Workflow run
[`48639502684`](https://github.com/OmegaMc1331/automatic-pytorch-dataloader-optimizer/actions/runs/48639502684)
completed successfully for commit `2c385a84e292bbdfdba843a3d9c4f063149612e9`.

| Install | Result | Extra import check |
| --- | --- | --- |
| wheel | Pass | Not applicable |
| sdist | Pass | Not applicable |
| `lightning` | Pass | Lightning adapter imported |
| `transformers` | Pass | Transformers adapter imported |
| `integrations` | Pass | Both adapters imported |

Each job installed the immutable release artifact in an isolated Linux
environment outside the workspace, ran `pip check`, ran `apdo --version`, ran a
small CPU optimization, generated JSON and HTML reports, and recorded a frozen
environment and dependency audit.

### TestPyPI publication and post-publication qualification

Run
[`48644279926`](https://github.com/OmegaMc1331/automatic-pytorch-dataloader-optimizer/actions/runs/48644279926)
completed successfully. The `testpypi` environment was approved by the owner,
then the pinned publisher action uploaded the immutable wheel and sdist.

| Check | Result |
| --- | --- |
| TestPyPI JSON | `200`; project `apdo`, version `1.0.0` |
| Wheel upload | `2026-12-10T20:55:09.277017Z`; SHA256 matches |
| Sdist upload | `2026-12-10T20:55:10.965007Z`; SHA256 matches |
| Attestations | Present and subject-matched for both files |
| Published wheel install | Pass; `apdo 1.0.0`, optimization report generated |
| Published sdist install | Pass; `apdo 1.0.0`, optimization report generated |

### PyPI publication and post-publication qualification

Run
[`48837595966`](https://github.com/OmegaMc1331/automatic-pytorch-dataloader-optimizer/actions/runs/48837595966)
completed successfully at commit `11304592106e712423d9c561daa5ce1e2416f67e`.
The `pypi` environment was approved by the owner, then the pinned publisher
action uploaded the immutable wheel and sdist over GitHub OIDC.

| Job | Result | Published import |
| --- | --- | --- |
| `Qualify PyPI core` | Pass | `apdo==1.0.0`, `torch==2.15.0+cpu` |
| `Qualify PyPI unpinned` | Pass | `apdo==1.0.0`, unpinned install |
| `Qualify PyPI sdist` | Pass | Published sdist installed |
| `Qualify PyPI lightning` | Pass | `lightning==2.6.6` |
| `Qualify PyPI transformers` | Pass | `transformers==5.14.1` |
| `Qualify PyPI integrations` | Pass | Both adapters imported |

The post-publication integrity artifact records status `verified`:

- Wheel: `present_subject_matched`, `1` statement, `1` matching subject.
- Sdist: `present_subject_matched`, `1` statement, `1` matching subject.

### Local public PyPI qualification

All installs used a fresh virtual environment on Windows with Python `3.12.10`
and `torch 2.15.0+cpu`. Each variant passed `pip check`, `apdo --version`, and a
real CPU optimization that generated schema-v5 JSON and HTML reports.

| Variant | Install source | Result | Report validation |
| --- | --- | --- | --- |
| core | `apdo==1.0.0` | Pass | `not_needed` |
| unpinned | `apdo` | Pass | `regression` |
| sdist | `apdo-1.0.0.tar.gz` | Pass | `inconclusive` |
| lightning | `apdo[lightning]==1.0.0` | Pass | `inconclusive` |
| transformers | `apdo[transformers]==1.0.0` | Pass | `confirmed` |
| integrations | `apdo[integrations]==1.0.0` | Pass | `confirmed` |

The `regression`, `inconclusive`, and `confirmed` labels are measurement
outcomes from the optimization reports, not installation failures. The sdist
install started from the published `apdo-1.0.0.tar.gz`; pip rebuilt a local wheel
during installation, as expected for an sdist.

## F. Provenance identity

Both PyPI files have one Sigstore attestation with one transparency entry and a
subject matching the published SHA256. Each DSSE envelope signature was verified
with its attestation certificate.

| Field | Wheel and sdist |
| --- | --- |
| Certificate issuer | `CN=sigstore-intermediate,O=sigstore.dev` |
| Certificate SAN | `https://github.com/OmegaMc1331/automatic-pytorch-dataloader-optimizer/.github/workflows/publish.yml@refs/heads/main` |
| Repository | `OmegaMc1331/automatic-pytorch-dataloader-optimizer` |
| Workflow | `.github/workflows/publish.yml` |
| Ref | `refs/heads/main` |
| Environment | `pypi` |
| Trigger | `workflow_dispatch` |
| Run | `48837595966` |
| Hosted runner | `github-hosted` |
| Visibility | `public` |

Provenance URLs:

- `https://pypi.org/integrity/apdo/1.0.0/apdo-1.0.0-py3-none-any.whl/provenance`
- `https://pypi.org/integrity/apdo/1.0.0/apdo-1.0.0.tar.gz/provenance`

## G. Publication sequence

1. [Done] Owner configured the trusted publishers and confirmed the protected
   environments.
2. [Done] Operator dispatched target `verify` with confirmation `VERIFY`.
3. [Done] Owner accepted the isolated qualification and dependency-audit evidence.
4. [Done] Owner explicitly authorized TestPyPI.
5. [Done] Operator dispatched target `testpypi` with confirmation
   `PUBLISH-TESTPYPI`.
6. [Done] The `testpypi` environment deployment was approved.
7. [Done] The workflow verified and qualified the published TestPyPI release.
8. [Done] Owner explicitly authorized production PyPI publication.
9. [Done] Operator dispatched target `pypi` with confirmation `PUBLISH-PYPI`.
10. [Done] The `pypi` environment deployment was approved.
11. [Done] The workflow verified TestPyPI, published to PyPI, verified PyPI, and
    qualified the published package.
12. [Done] README, release notes, and publication documentation now claim PyPI
    availability.

## H. Final evidence

Workflow runs:

- `verify`: `48639502684`, pass
- `testpypi`: `48644279926`, pass
- `pypi`: `48837595966`, pass

PyPI evidence:

- Project: `https://pypi.org/project/apdo/1.0.0/`
- Index JSON: `https://pypi.org/pypi/apdo/1.0.0/json`
- Wheel SHA256:
  `dc51b765d7116b17b738bfd4fcd4cc77ae9b07b7d056f4e31815bde3c93e45d7`
- Sdist SHA256:
  `88bf9058e8ac75d2856ea6cca43cd51bb86eee0203d05edf36beda4166b56ea5`
- Attestation: `present_subject_matched` for both files
- Provenance: expected repository, workflow, `main` ref, `pypi` environment, and
  run `48837595966`

TestPyPI evidence remains available at
`https://test.pypi.org/project/apdo/1.0.0/`. The production and TestPyPI files
share the same hashes.

## I. Current decision

`apdo==1.0.0` is published and verified on PyPI and TestPyPI. Keep the narrowed
supported scope, the accepted sdist path, and the accepted upstream dependency
findings unchanged. Do not rebuild, replace, or move the `v1.0.0` tag or assets.
Any correction requires a new version and a full repeat of the publication gates.
