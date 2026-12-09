# APDO PyPI Publication Report

## A. Summary

Status: publication preparation is complete locally, but no upload is authorized
and no upload has occurred.

| Item | Value |
| --- | --- |
| Package | `apdo` |
| Version | `1.0.0` |
| Source release | `v1.0.0` |
| Source commit | `fed72d11df8af84e7beeda597d181a4a85cb38a5` |
| TestPyPI status | `NOT_PUBLISHED` |
| PyPI status | `NOT_PUBLISHED` |
| Authorization status | `AWAITING_OWNER_APPROVAL` |
| Package-name ownership | `UNVERIFIED` |
| GitHub environment protection | `CONFIGURED` |
| Trusted publishers | `NOT_CONFIGURED` |
| Verification workflow | `PASS` |
| Dependency audit | `FINDINGS` |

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
| Isolated Linux qualification | Pass | Workflow run `48350819095`; wheel, sdist, and all extras passed |
| TestPyPI publication | Not published | Owner authorization required |
| PyPI publication | Not published | TestPyPI success and separate owner authorization required |

## C. Open gates

| Gate | Status | Owner action |
| --- | --- | --- |
| Sdist local-path warning | Warning | Accept the known public path in `docs/V0.4.0_BASELINE_AUDIT.md` or authorize a corrective version |
| Package-name ownership | Unverified | Create the trusted publisher from the owner's PyPI and TestPyPI accounts |
| Trusted publishers | Not configured | Configure `publish.yml` for both indexes |
| Dependency audit | Findings | Review the upstream PyTorch dependency advisories before authorizing TestPyPI |
| TestPyPI authorization | Not granted | Review `verify` evidence, then approve |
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
[`48350819095`](https://github.com/OmegaMc1331/automatic-pytorch-dataloader-optimizer/actions/runs/48350819095)
completed successfully for commit `4123f10ac8045c6c1c081fd5486498429091dd71`.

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

1. Owner configures trusted publishers and confirms the protected environments.
2. Operator dispatches target `verify` with confirmation `VERIFY`.
3. Owner reviews the isolated qualification and dependency-audit evidence.
4. Owner explicitly authorizes TestPyPI.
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

No publication is approved. The next actions are to configure the trusted
publishers, resolve the sdist local-path decision, and review the upstream
dependency findings. Only then may TestPyPI authorization be requested. TestPyPI
authorization must remain separate from PyPI authorization.
