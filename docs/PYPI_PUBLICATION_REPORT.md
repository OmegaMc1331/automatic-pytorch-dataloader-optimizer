# APDO PyPI Publication Report

## A. Summary

Status: TestPyPI publication and post-publication verification are complete.
PyPI remains unpublished and unauthorized.

| Item | Value |
| --- | --- |
| Package | `apdo` |
| Version | `1.0.0` |
| Source release | `v1.0.0` |
| Source commit | `fed72d11df8af84e7beeda597d181a4a85cb38a5` |
| TestPyPI status | `PUBLISHED_VERIFIED` |
| PyPI status | `NOT_PUBLISHED` |
| Authorization status | `AWAITING_PYPI_DECISION` |
| Package-name ownership | `TESTPYPI_CLAIMED; PYPI_UNVERIFIED` |
| GitHub environment protection | `CONFIGURED` |
| Trusted publishers | `TESTPYPI_VERIFIED; PYPI_OWNER_ATTESTED` |
| Verification workflow | `PASS` (`48639502684`, `48644279926`) |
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
| TestPyPI publication | Pass | Workflow run `48644279926`; wheel and sdist uploaded under `apdo==1.0.0` |
| TestPyPI index verification | Pass | Hashes, metadata, and attestations matched the immutable release |
| TestPyPI installed qualification | Pass | Published wheel and sdist installed and ran in isolated environments |
| PyPI publication | Not published | Not authorized; separate owner decision required |

### Owner decisions

On `2026-12-09` the owner accepted the exact `v1.0.0` sdist including the known
public Windows path. No corrective `v1.0.1` is planned for that warning.

The owner also accepted the upstream PyTorch dependency findings for `v1.0.0`
with the caveat documented below. The release artifacts must not be modified to
work around the findings. The owner reported both trusted publishers configured
on `2026-12-09`; the successful TestPyPI OIDC upload on `2026-12-10` verified the
TestPyPI fields. PyPI publisher fields remain owner-attested until the first PyPI
OIDC exchange.

On `2026-12-10` the owner explicitly authorized only TestPyPI. The upload and
qualification passed. PyPI is not authorized and must not be dispatched.

## C. Open gates

| Gate | Status | Owner action |
| --- | --- | --- |
| Sdist local-path warning | Accepted | Exact `v1.0.0` accepted on `2026-12-09`; no corrective version |
| Package-name ownership | TestPyPI claimed; PyPI unverified | PyPI claim occurs at first production upload; stop on conflict |
| Trusted publishers | TestPyPI verified; PyPI owner-attested | First PyPI OIDC exchange validates the production fields |
| Dependency audit | Accepted owner risk | Upstream PyTorch findings accepted on `2026-12-09`; caveat documented |
| TestPyPI publication | Complete | Run `48644279926` passed; index and installs verified |
| PyPI authorization | Not granted | Owner review and separate authorization required |

The local-path finding is not a credential or private key. It is a warning
because the exact `v1.0.0` sdist contains a public repository path from an older
audit document. The owner accepted this path for exact `v1.0.0`. The `v1.0.0`
assets must not be modified.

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
| PyPI upload | Skipped; not authorized |

The dependency audit exited with findings in every environment. `apdo` itself
declared no vulnerable direct dependency in these installs. The findings are in
the PyTorch CPU dependency set:

- `filelock==4.2.4`: 30 advisories; fixed in `4.3.0`.
- `setuptools==78.1.0`: 5 advisories; fixed in `78.1.1`, `83.0.0`, or `84.1.0`.

These packages are not declared by `apdo`; they come from the qualified
`torch==2.15.0+cpu` environment. The owner accepted this upstream risk for
`v1.0.0`. Do not silently upgrade unrelated dependencies during artifact
qualification.

## F. Publication sequence

1. [Done] Owner configured the trusted publishers and confirmed the protected
   environments.
2. [Done] Operator dispatched target `verify` with confirmation `VERIFY`.
3. [Done] Owner accepted the isolated qualification and dependency-audit evidence.
4. [Done] Owner explicitly authorized TestPyPI.
5. [Done] Operator dispatched target `testpypi` with confirmation
   `PUBLISH-TESTPYPI`.
6. [Done] The `testpypi` environment deployment was approved.
7. [Done] The workflow verified and qualified the published TestPyPI release.
8. [Pending] Owner explicitly authorizes production PyPI publication.
9. Operator dispatches target `pypi` with confirmation `PUBLISH-PYPI`.
10. The `pypi` environment deployment is approved.
11. The workflow verifies the TestPyPI release, publishes to PyPI, verifies PyPI,
    and qualifies the published package.
12. Only after successful verification may the README install instructions,
    final report, release notes, and announcement material claim PyPI
    availability.

## G. Final evidence to record

Record the workflow run URLs and conclusions for:

- `verify`: `48639502684`, pass
- `testpypi`: `48644279926`, pass
- `pypi`: not run

TestPyPI evidence:

- Project: `https://test.pypi.org/project/apdo/1.0.0/`
- Index JSON: `https://test.pypi.org/pypi/apdo/1.0.0/json`
- Wheel SHA256:
  `dc51b765d7116b17b738bfd4fcd4cc77ae9b07b7d056f4e31815bde3c93e45d7`
- Sdist SHA256:
  `88bf9058e8ac75d2856ea6cca43cd51bb86eee0203d05edf36beda4166b56ea5`
- Attestation: `present_subject_matched` for both files

Record the published file hashes from the index JSON, the exact TestPyPI and PyPI
install commands and results, the dependency-audit status, and any yank or
corrective action. Do not record a PyPI status as `PASS` until the index JSON,
download hashes, attestations, and clean-environment installs all pass.

## H. Current decision

TestPyPI is published and verified. PyPI remains `NO-GO` and is not authorized.
Do not dispatch the `pypi` target. A production decision requires the owner to
review the TestPyPI evidence, confirm the PyPI trusted publisher, and explicitly
authorize PyPI separately. The sdist and dependency decisions remain accepted for
exact `v1.0.0`. PyPI publisher fields remain owner-attested until the first PyPI
OIDC exchange.

## I. TestPyPI result

Last check: `2026-12-10`, `main`
`af0b68f6e57f474f98620baebbc889bb44c65f30`.

| Control | Result |
| --- | --- |
| Release identity and immutable assets | Pass |
| TestPyPI upload run `48644279926` | Pass |
| TestPyPI JSON and project page | Pass; `apdo==1.0.0` |
| Wheel and sdist hashes | Pass; match GitHub release |
| Attestations | Pass; `present_subject_matched` |
| Published wheel install | Pass |
| Published sdist install | Pass |
| Protected `testpypi` environment | Pass; owner approval recorded |
| Trusted publisher fields | Verified by successful TestPyPI OIDC exchange |
| PyPI publication | `NO-GO`; not authorized |

Overall: **TestPyPI PASS**. PyPI is still `NOT_PUBLISHED` and must not be
dispatched without separate authorization.
