# APDO PyPI Release Plan

## A. Current status

PyPI and TestPyPI publication are not part of v0.9.1. v0.9.1 is distributed
through GitHub Releases as a public beta pre-release. No credentials, tokens, or
publishing automation are committed to the repository.

On 2026-12-08, `https://pypi.org/pypi/apdo/json` and
`https://test.pypi.org/pypi/apdo/json` both returned HTTP `404`. This means no
public JSON project was returned; it does not establish ownership or
availability. The name remains unverified.

## B. Preconditions

Before any PyPI publication:

1. v1.0.0 API freeze is approved and documented.
2. The release commit passes CI on all supported Python versions.
3. Wheel and sdist are built from the exact release commit.
4. `twine check` passes.
5. A clean-environment install and import check passes.
6. The README, changelog, license, and security policy are present in the sdist.
7. A TestPyPI dry run succeeds without changing project ownership.

## C. Build and verification commands

```bash
python -m build
python -m twine check dist/*
python -m venv .pypi-check
.venv-check\Scripts\python -m pip install --no-deps dist\apdo-<version>-py3-none-any.whl
.venv-check\Scripts\python -c "import apdo; print(apdo.__version__)"
```

On Linux or macOS, use the corresponding `bin/python` path.

## D. TestPyPI sequence

```bash
python -m twine upload --repository testpypi dist/*
python -m pip install --index-url https://test.pypi.org/simple/ --extra-index-url https://pypi.org/simple/ apdo
```

The TestPyPI install must be tested in a fresh environment with the supported
PyTorch version. A successful upload alone is not release acceptance.

## E. Production publication

Use PyPI Trusted Publishing with a GitHub environment restricted to the release
workflow. Do not store a long-lived PyPI token in repository secrets.

The production upload must use the artifacts that passed TestPyPI and the GitHub
pre-release checks. Do not rebuild between verification and upload.

## F. Failure and yank policy

- A bad upload is yanked, not deleted.
- A replacement release receives a new version.
- Tags and GitHub release assets are not moved to point at a different commit.
- Security advisories are handled through `SECURITY.md`.

## G. Decision

No PyPI publication is authorized by the v0.9.1 release. Revisit after v1.0.0
readiness is established, `apdo` ownership is verified through the publishing
account, and the TestPyPI path has been exercised.
