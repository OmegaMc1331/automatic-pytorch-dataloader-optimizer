# APDO Release Maintenance

## A. Principles

- GitHub release assets are immutable.
- PyPI distributions are built once, verified, and published without rebuilding.
- Tags are never moved to a different commit.
- A bad release is yanked, not deleted.
- A replacement uses a new version.
- Publishing uses GitHub OIDC trusted publishing, not stored API tokens.

## B. Normal release flow

1. Finish and review the release change on `main`.
2. Run the full test, lint, evidence, and packaging gates.
3. Create an annotated tag on the reviewed commit.
4. Create a GitHub release with the wheel, sdist, evidence ZIP, and `SHA256SUMS`.
5. Verify the release with `benchmarks/verify_github_release.py`.
6. Add or update `packaging/pypi-<version>.json`.
7. Run `publish.yml` with target `verify`.
8. Publish to TestPyPI after explicit authorization.
9. Verify and qualify the TestPyPI release.
10. Publish the same wheel and sdist to PyPI after separate authorization.
11. Verify the PyPI JSON, hashes, metadata, attestations, and installs.
12. Update the README and release notes only after PyPI verification passes.
13. Record the PyPI run, index JSON, hashes, provenance identity, and
    installation results in the publication report.

The workflow supports only `workflow_dispatch` from `main`. Do not add push or tag
triggers that bypass environment approval.

## C. Version rules

- TestPyPI and PyPI filenames are immutable for a version.
- Never retry a failed upload by changing a file under the same version.
- If the source is wrong, create a new version and a new GitHub release.
- If only metadata is wrong, prefer a new version over deleting an uploaded file.
- The corrective release must repeat artifact, TestPyPI, and PyPI verification.

## D. Yank policy

Yank a distribution when it is unsafe, unusable, or materially misleading. Use
the PyPI project management UI or an explicitly authorized maintenance mechanism.
Never delete the GitHub release as part of a yank.

After a yank:

- Keep the GitHub release and its assets for provenance.
- Do not reuse the version.
- Document the reason and the replacement version.
- Publish and verify the replacement through the full workflow.
- Update `SECURITY.md` if the issue is security-sensitive.

Deletion is reserved for legal, privacy, or security requirements that cannot be
handled by a yank.

## E. Trusted publisher rotation

Trusted publishers are tied to the GitHub owner, repository, workflow filename,
and environment. If any of these change, update both TestPyPI and PyPI
configurations before the next publication.

- Do not create a fallback API token in repository secrets.
- Do not use reusable workflows for the publishing job.
- Keep the publisher action pinned to a reviewed commit SHA.
- Keep `id-token: write` scoped to the upload jobs only.

## F. Incident checklist

1. Stop new publications.
2. Identify whether the issue affects GitHub assets, TestPyPI, PyPI, or only
   documentation.
3. Preserve logs and hashes.
4. Yank the affected index release if required.
5. Publish a corrective version through the complete gate sequence.
6. Update the audit, report, security policy, and release notes.
7. Record the incident and the replacement evidence.

## G. Current controls

- Latest source release: `v1.0.1` (previous stable: `v1.0.0`)
- Workflow: `.github/workflows/publish.yml`
- TestPyPI environment: `testpypi`
- PyPI environment: `pypi`
- Publisher action:
  `pypa/gh-action-pypi-publish@7245906fb61fa33a13554f9d5fb856fe61758086`
- Required approvals: separate TestPyPI and PyPI authorizations per version
- `1.0.1` status: published and verified on GitHub, TestPyPI, and PyPI
  - Verify run: `48961989554`
  - TestPyPI run: `48988736350`
  - Production PyPI run: `48993444775` (attempt 2; `15/15` executed jobs, `6/6` install variants)
- `1.0.0` status: published and verified on GitHub, TestPyPI (`48644279926`), and PyPI (`48837595966`)

See `docs/PYPI_PUBLICATION_SETUP.md` for the one-time setup and
`docs/PYPI_PUBLICATION_REPORT.md` for the current publication status.
