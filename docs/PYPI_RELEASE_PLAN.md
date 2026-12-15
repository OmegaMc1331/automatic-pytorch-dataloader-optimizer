# APDO PyPI Release Plan

## A. Current status

- `v1.2.0` is the current latest version published on PyPI (`49497261395`),
  tagged (`02979758cb1c60688776a0f121e4b76efe68806a` -> commit
  `d14b28654c532e9919f9770a58de3e539d946071`), published as a stable GitHub
  Release (`https://github.com/OmegaMc1331/automatic-pytorch-dataloader-optimizer/releases/tag/v1.2.0`),
  verified via `publish.yml` (`target=verify`, run `49453447147`, `6/6`
  executed jobs, `0` `pip-audit` vulnerabilities), published and verified on
  TestPyPI (`target=testpypi`, run `49491374392`, Attempt 1, `8/8` executed
  jobs, `https://test.pypi.org/project/apdo/1.2.0/`), and published and
  qualified on Production PyPI (`target=pypi`, run `49497261395`, Attempt 1,
  `15/15` executed jobs, `6/6` isolated installation variants, `0` `pip-audit`
  vulnerabilities across all isolated environments, verified SHA-256 digests and
  subject-matched Fulcio/DSSE attestations, `https://pypi.org/project/apdo/1.2.0/`).
- `v1.1.1` is archived as a historical stable release on GitHub Releases,
  TestPyPI (`49109845256`), and PyPI (`49111362298`),
  tagged (`932b87b8071a9c6e3315fa7a9d8e0da22051fe93` -> commit
  `efa766b02f238168330643dd772c8d1c88e7fc8b`).
- `v1.1.0` is archived as a historical stable release on GitHub Releases,
  TestPyPI (`49042047926`), and PyPI (`49051328032`),
  tagged (`fdb7f213e90227137889b29402eb8c4308dd72b7` -> commit
  `0931c2a5994e718e537d7b859604cd0cd02578ce`), published as a stable GitHub
  Release, verified via `publish.yml` (`target=verify`, run `49037930571`,
  `6/6` executed jobs, `0` `pip-audit` vulnerabilities), published and verified
  on TestPyPI (`target=testpypi`, run `49042047926`, Attempt 2, `8/8` executed
  jobs), and published and qualified on Production PyPI (`target=pypi`, run
  `49051328032`, Attempt 1, `15/15` executed jobs and `6/6` isolated
  installation variants, `0` `pip-audit` vulnerabilities, verified SHA-256
  digests and subject-matched Fulcio/DSSE attestations).
- `v1.0.0` is published and verified on GitHub Releases, TestPyPI (`48644279926`),
  and PyPI (`48837595966`). The `apdo` name is claimed on both indexes.
- `v1.0.1` is tagged (`0a1d23da7b9e8a0d58f7fad706bbb6868f30a519` -> commit
  `3ad6a9b9a9a65bac3692aa3d85a7620dba14d8bc`), published as a stable GitHub
  Release, verified via `publish.yml` (`target=verify`, run `48961989554`, `6/6`
  jobs), published and verified on TestPyPI (`target=testpypi`, run
  `48988736350`, `8/8` executed jobs), and published and qualified on production
  PyPI (`target=pypi`, run `48993444775`, attempt 2, `15/15` executed jobs and
  `6/6` installation variants).
- Both `apdo-1.0.1-py3-none-any.whl` and `apdo-1.0.1.tar.gz` match the immutable
  GitHub Release SHA-256 digests and carry verified, subject-matched Sigstore
  provenance attestations on TestPyPI and PyPI.

### `v1.1.1` Source of Truth (Immutable)

- Release: `v1.1.1`
- Release commit: `efa766b02f238168330643dd772c8d1c88e7fc8b`
- Tag object: `932b87b8071a9c6e3315fa7a9d8e0da22051fe93`
- Exact-commit CI: `49108375128` (`success`, `10/10` jobs)
- Verify workflow: `49109437025` (`success`, `6/6` executed jobs, `0` `pip-audit` findings)
- TestPyPI workflow: `49109845256` (`success`, Attempt 1, `8/8` executed jobs; `https://test.pypi.org/project/apdo/1.1.1/`)
- Production PyPI workflow: `49111362298` (`success`, Attempt 1, `15/15` executed jobs, `6/6` variants, `0` `pip-audit` findings; `https://pypi.org/project/apdo/1.1.1/`)
- Wheel:
  `apdo-1.1.1-py3-none-any.whl` (`169,351` bytes),
  SHA256 `864e3b648699deacc4226ea6fe5d211d9f518f3e9d5af1b71c80abd2bcf6ecdc`
- Sdist:
  `apdo-1.1.1.tar.gz` (`452,887` bytes),
  SHA256 `8ca16813ddbcf4be1693e9c024013017ea5098d43eab7c9e6d915837b4268644`
- Evidence archive (GitHub Release only):
  `apdo-v1.1.1-evidence.zip` (`287,289` bytes),
  SHA256 `69df4eccac5576ff3888002591166ed0e1086ccadb9711ed4a86264b10cb5d26`
- Manifest: `packaging/pypi-v1.1.1.json`

### `v1.1.0` Source of Truth (Immutable)

- Release: `v1.1.0`
- Release commit: `0931c2a5994e718e537d7b859604cd0cd02578ce`
- Tag object: `fdb7f213e90227137889b29402eb8c4308dd72b7`
- Exact-commit CI: `49036707458` (`success`, `10/10` jobs)
- Verify workflow: `49037930571` (`success`, `6/6` executed jobs, `0` `pip-audit` findings)
- TestPyPI workflow: `49042047926` (`success`, Attempt 2, `8/8` executed jobs; `https://test.pypi.org/project/apdo/1.1.0/`)
- Production PyPI workflow: `49051328032` (`success`, Attempt 1, `15/15` executed jobs, `6/6` variants, `0` `pip-audit` findings; `https://pypi.org/project/apdo/1.1.0/`)
- Wheel:
  `apdo-1.1.0-py3-none-any.whl` (`167,089` bytes),
  SHA256 `dccde6f961dc8d02b1a023559c47525bdab5c9ea7ea9da69131807340e6019be`
- Sdist:
  `apdo-1.1.0.tar.gz` (`428,815` bytes),
  SHA256 `e614129fcdad4b562ae6003ffed64c2286ba10bedc5e431ec7cb51a45be021de`
- Manifest: `packaging/pypi-v1.1.0.json`

### `v1.0.1` Source of Truth (Immutable)

- Release: `v1.0.1`
- Release commit: `3ad6a9b9a9a65bac3692aa3d85a7620dba14d8bc`
- Exact-commit CI: `48960949515` (`success`, `10/10` jobs)
- Wheel:
  `apdo-1.0.1-py3-none-any.whl` (`151,376` bytes),
  SHA256 `b2ae30fd607e1bf3eb154d41991f5f33d24bc969dd2e0e1bc3e5a7edc233045a`
- Sdist:
  `apdo-1.0.1.tar.gz` (`383,131` bytes),
  SHA256 `92244bf89c6adf5602030fece5de2fae094d1b0875b27dea5e6b5d447a55e289`
- Manifest: `packaging/pypi-v1.0.1.json`

No upload credential is stored in the repository. Publication uses the manual
`publish.yml` workflow and GitHub OIDC.

## B. Historical `v1.0.0` Source of Truth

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
3. TestPyPI and PyPI trusted publishers are verified by successful OIDC
   exchanges for `publish.yml`.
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
authorization. This section is retained as the reproducible procedure.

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

Completed on `2026-12-11` with run `48837595966`, after explicit owner
authorization:

```bash
gh workflow run publish.yml \
  --ref main \
  -f target=pypi \
  -f release_tag=v1.0.0 \
  -f confirmation=PUBLISH-PYPI
```

The `pypi` environment required manual approval. The workflow verified the
existing TestPyPI release, uploaded the same wheel and sdist to PyPI, verified
the PyPI JSON, hashes, metadata, and attestations, and ran clean-environment
installs for the core package, unpinned install, sdist, and every extra. Do not
republish `1.0.0`; use a new version for any correction.

## G. Failure and yank policy

- A bad publication is yanked, not deleted.
- A replacement release receives a new version.
- Tags and GitHub release assets are not moved.
- A failed TestPyPI upload is not retried by changing the artifact under the same
  version.
- Security issues follow `SECURITY.md`.

## H. Decision

TestPyPI and PyPI publication are complete and verified for both `v1.0.0` and
`v1.0.1` (current latest stable). Follow `docs/PYPI_PUBLICATION_SETUP.md` for
one-time controls, `docs/PYPI_PUBLICATION_AUDIT.md` for `v1.0.0` audit history,
`docs/PYPI_PUBLICATION_REPORT.md` for current `v1.0.1` publication status and
cryptographic provenance, and `docs/V1.0.1_DELIVERY.md` for the `v1.0.1`
closure record. Future releases use a new version and repeat the full gate
sequence.
