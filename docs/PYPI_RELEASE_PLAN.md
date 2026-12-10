# APDO PyPI Release Plan

## A. Current status

`v1.0.0` is published on GitHub Releases and is not yet published on TestPyPI or
PyPI. The `apdo` name was not found through either public JSON API. The owner
reports both trusted publishers configured, but pending settings are not
publicly readable; ownership is verified at the first TestPyPI OIDC exchange.

No upload credential is stored in the repository. Publication uses the manual
`publish.yml` workflow and GitHub OIDC. The latest non-publishing verification
run `48639502684` passed for the wheel, sdist, and every extra.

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
3. TestPyPI and PyPI trusted publishers are owner-attested configured for
   `publish.yml`; the first OIDC exchange validates the exact fields.
4. The non-publishing `verify` target passes isolated install and extras gates
   and records dependency-audit findings (`48639502684`, passed).
5. The owner reviews the dependency findings and explicitly authorizes TestPyPI
   publication.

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

After explicit authorization:

```bash
gh workflow run publish.yml \
  --ref main \
  -f target=testpypi \
  -f release_tag=v1.0.0 \
  -f confirmation=PUBLISH-TESTPYPI
```

The `testpypi` environment requires manual approval. The upload uses the immutable
GitHub assets and OIDC only.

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

No publication is currently authorized. TestPyPI is ready for an explicit owner
authorization request; PyPI remains blocked until TestPyPI publication and
qualification pass, followed by a separate owner authorization. Follow
`docs/PYPI_PUBLICATION_SETUP.md` for one-time controls,
`docs/PYPI_PUBLICATION_AUDIT.md` for artifact evidence, and
`docs/PYPI_PUBLICATION_REPORT.md` for current status.
