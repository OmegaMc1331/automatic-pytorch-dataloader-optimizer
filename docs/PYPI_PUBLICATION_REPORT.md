# APDO PyPI Publication Report

## A. Summary

Status: publication preparation is complete locally. TestPyPI authorization is
pending, and no upload has occurred.

| Item | Value |
| --- | --- |
| Package | `apdo` |
| Version | `1.0.0` |
| Source release | `v1.0.0` |
| Source commit | `fed72d11df8af84e7beeda597d181a4a85cb38a5` |
| TestPyPI status | `NOT_PUBLISHED` |
| PyPI status | `NOT_PUBLISHED` |
| Authorization status | `AWAITING_TESTPYPI_AUTHORIZATION` |
| Package-name ownership | `UNVERIFIED` |
| GitHub environment protection | `CONFIGURED` |
| Trusted publishers | `OWNER_ATTESTED_CONFIGURED` |
| Verification workflow | `PASS` (`48639502684`) |
| Dependency audit | `FINDINGS` |
| Owner risk decision | `ACCEPTED` |
| Sdist path decision | `ACCEPTED` |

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
| TestPyPI publication | Not published | Owner authorization required |
| PyPI publication | Not published | TestPyPI success and separate owner authorization required |

### Owner decisions

On `2026-12-09` the owner accepted the exact `v1.0.0` sdist including the known
public Windows path. No corrective `v1.0.1` is planned for that warning.

The owner also accepted the upstream PyTorch dependency findings for `v1.0.0`
with the caveat documented below. The release artifacts must not be modified to
work around the findings. The owner reported both trusted publishers configured
on `2026-12-09`; pending publisher settings are not exposed by the public PyPI
API, so the first TestPyPI OIDC exchange is the authoritative field check. No
TestPyPI or PyPI publication is yet authorized.

## C. Open gates

| Gate | Status | Owner action |
| --- | --- | --- |
| Sdist local-path warning | Accepted | Exact `v1.0.0` accepted on `2026-12-09`; no corrective version |
| Package-name ownership | Unverified | Claimed at first TestPyPI upload; a pending publisher does not reserve the name |
| Trusted publishers | Owner-attested configured | Public API cannot read pending settings; first OIDC exchange validates |
| Dependency audit | Accepted owner risk | Upstream PyTorch findings accepted on `2026-12-09`; caveat documented |
| TestPyPI authorization | Not granted | Review the final GO/NO-GO, then approve |
| PyPI authorization | Not granted | Review TestPyPI evidence, then approve separately |

The local-path finding is not a credential or private key. It is a warning
because the exact `v1.0.0` sdist contains a public repository path from an older
audit document. The owner must make an explicit publication decision. The
`v1.0.0` assets must not be modified.

## D. Artifact identity

| File | Size | SHA256 |
| --- | ---: | --- |
| `apdo-1.0.0-py3-none-any.whl` | `154156` | `dc51b765d7116b17b738bfd4fcd4cc77ae9b07b7d056f4e31815bde3c93e45d7` |
| `apdo-1.0.0.tar.gz` | `334623` | `88bf9058e8ac75d2856ea6cca43cd51bb86eee0203d05edf36beda4166b56ea5` |

Evidence ZIP `apdo-v1.0.0-evidence.zip` is not a distribution and is not uploaded
to PyPI.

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

The dependency audit exited with findings in every environment. `apdo` itself
declared no vulnerable direct dependency in these installs. The findings are in
the PyTorch CPU dependency set:

- `filelock==4.2.4`: 30 advisories; fixed in `4.3.0`.
- `setuptools==78.1.0`: 5 advisories; fixed in `78.1.1`, `83.0.0`, or `84.1.0`.

These packages are not declared by `apdo`; they come from the qualified
`torch==2.15.0+cpu` environment. The owner must decide whether to accept the
upstream risk for `v1.0.0` or wait for a fixed PyTorch dependency set. Do not
silently upgrade unrelated dependencies during artifact qualification.

## F. Publication sequence

1. [Done] Owner configured the trusted publishers and confirmed the protected
   environments.
2. [Done] Operator dispatched target `verify` with confirmation `VERIFY`.
3. [Done] Owner accepted the isolated qualification and dependency-audit evidence.
4. [Pending] Owner explicitly authorizes TestPyPI.
5. Operator dispatches target `testpypi` with confirmation `PUBLISH-TESTPYPI`.
6. The `testpypi` environment deployment is approved.
7. The workflow verifies and qualifies the published TestPyPI release.
8. Owner explicitly authorizes production PyPI publication.
9. Operator dispatches target `pypi` with confirmation `PUBLISH-PYPI`.
10. The `pypi` environment deployment is approved.
11. The workflow verifies the TestPyPI release, publishes to PyPI, verifies PyPI,
    and qualifies the published package.
12. Only after successful verification may the README install instructions,
    final report, release notes, and announcement material claim PyPI
    availability.

## G. Final evidence to record

Record the workflow run URLs and conclusions for:

- `verify`
- `testpypi`
- `pypi`

Record the published file hashes from the index JSON, the exact TestPyPI and PyPI
install commands and results, the dependency-audit status, and any yank or
corrective action. Do not record a PyPI status as `PASS` until the index JSON,
download hashes, attestations, and clean-environment installs all pass.

## H. Current decision

TestPyPI is ready for an explicit owner authorization request. PyPI remains
`NO-GO` until TestPyPI publication, index verification, and isolated
qualification all pass, followed by a separate owner authorization. The sdist and
dependency decisions are recorded. Trusted publisher settings are owner-attested
configured; their exact values cannot be read through the public PyPI API, so the
first OIDC token exchange is the authoritative check. TestPyPI authorization must
remain separate from PyPI authorization.

## I. TestPyPI preflight

Last check: `2026-12-09`, `main`
`2c385a84e292bbdfdba843a3d9c4f063149612e9`.

| Control | Result |
| --- | --- |
| Release identity and immutable assets | Pass |
| Distribution hashes and metadata | Pass |
| Latest `verify` workflow `48639502684` | Pass for wheel, sdist, and all extras |
| Protected `testpypi` environment | Pass; owner reviewer, `main` only, no admin bypass |
| Workflow identity | Pass; `publish.yml`, OIDC, pinned publisher action |
| Long-lived credentials or `skip-existing` | Absent |
| Package name | HTTP `404` on both indexes; unclaimed but not reserved |
| Trusted publisher fields | Owner-attested; first TestPyPI OIDC exchange validates |
| Sdist local-path warning | Accepted for exact `v1.0.0` |
| Dependency findings | Accepted upstream risk for exact `v1.0.0` |
| TestPyPI upload | `NO-GO` until explicit owner authorization |
| PyPI upload | `NO-GO` by instruction |

Overall: **GO to request TestPyPI authorization**. There is no authorization yet,
and no upload has occurred.
