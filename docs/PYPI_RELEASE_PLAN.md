# APDO PyPI Release Plan

## A. Current status

`v1.0.0` is published on GitHub Releases and TestPyPI. PyPI is not published.
TestPyPI publication run `48644279926` passed, including JSON, hash, attestation,
wheel, and sdist qualification. The `apdo` name is claimed on TestPyPI; PyPI
ownership remains unverified.

No upload credential is stored in the repository. Publication uses the manual
`publish.yml` workflow and GitHub OIDC. The non-publishing verification run
`48639502684` passed for the wheel, sdist, and every extra.

## B. Source of truth

- Release: `v1.0.0`
- Release commit: `fed72d11df8af84e7beeda597d181a4a85cb38a5`
- Wheel:
  `apdo-1.0.0-py3-none-any.whl`,
  SHA256 `dc51b765d7116b17b738bfd4fcd4cc77ae9b07b7d056f4e31815bde3c93e45d7`
- Sdist:
  `apdo-1.0.0.tar.gz`,
  SHA256 `88bf9058e8ac75d2856ea6cca43cd51bb86eee0203d05edf36beda4166b56ea5`

The release artifacts are never rebuilt for publication.

## C. Preconditions

1. The owner accepts or corrects the sdist local-path warning recorded in
   `docs/PYPI_PUBLICATION_AUDIT.md`.
2. The `testpypi` and `pypi` GitHub environments exist with required reviewers.
3. TestPyPI trusted publisher is verified by OIDC; PyPI remains owner-attested
   configured for `publish.yml` until the first production exchange.
4. The non-publishing `verify` target passes isolated install and extras gates
   and records dependency-audit findings (`48639502684`, passed).
5. TestPyPI publication and post-publication qualification pass
   (`48644279926`, passed `2026-12-10`).
6. The owner explicitly authorizes PyPI publication separately.

## D. Qualification

```bash
gh workflow run publish.yml \
  --ref main \
  -f target=verify \
  -f release_tag=v1.0.0 \
  -f confirmation=VERIFY
```

The workflow verifies the GitHub release, downloads the exact assets, verifies
hashes and metadata, installs the wheel, sdist, and every optional extra in
isolated Linux environments, runs a small CPU optimization, and records
dependency audits. No upload occurs.

## E. TestPyPI sequence

Completed on `2026-12-10` with run `48644279926`, after explicit owner
authorization.

```bash
gh workflow run publish.yml \
  --ref main \
  -f target=testpypi \
  -f release_tag=v1.0.0 \
  -f confirmation=PUBLISH-TESTPYPI
```

The `testpypi` environment required manual approval. The upload used the
immutable GitHub assets and OIDC only. TestPyPI JSON, hashes, attestations, and
published wheel/sdist qualification passed.

Post-publication verification uses a fresh environment and does not mix indexes:

```bash
python -m pip install \
  --index-url https://test.pypi.org/simple/ \
  --no-deps \
  --only-binary=:all: \
  "apdo==1.0.0"
```

Do not use `--extra-index-url` for TestPyPI verification. The sdist is installed
from the downloaded and hash-verified distribution file.

## F. Production sequence

After TestPyPI passes and the owner separately authorizes PyPI:

```bash
gh workflow run publish.yml \
  --ref main \
  -f target=pypi \
  -f release_tag=v1.0.0 \
  -f confirmation=PUBLISH-PYPI
```

The `pypi` environment requires manual approval. The workflow verifies the
existing TestPyPI release, uploads the same wheel and sdist to PyPI, verifies the
PyPI JSON, hashes, metadata, attestations, and runs clean-environment installs for
the core package, unpinned install, sdist, and every extra.

## G. Failure and yank policy

- A bad publication is yanked, not deleted.
- A replacement release receives a new version.
- Tags and GitHub release assets are not moved.
- A failed TestPyPI upload is not retried by changing the artifact under the same
  version.
- Security issues follow `SECURITY.md`.

## H. Decision

TestPyPI publication is complete and verified. PyPI is not authorized and must
not be dispatched until the owner separately reviews the TestPyPI evidence and
grants explicit production authorization. Follow
`docs/PYPI_PUBLICATION_SETUP.md` for one-time controls,
`docs/PYPI_PUBLICATION_AUDIT.md` for artifact evidence, and
`docs/PYPI_PUBLICATION_REPORT.md` for current status.
