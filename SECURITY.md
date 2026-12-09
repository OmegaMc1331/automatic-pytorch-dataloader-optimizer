# Security Policy

## Supported versions

Security fixes are applied to the current release line. `v1.0.0` is the current
stable release.

## Reporting a vulnerability

Do not open a public issue for a suspected vulnerability. Report it privately to
the repository owner through GitHub's private security advisory feature:

`https://github.com/OmegaMc1331/automatic-pytorch-dataloader-optimizer/security/advisories/new`

Include a description, affected version, reproduction steps, and any suggested
fix. Avoid including secrets or private dataset contents.

## Scope notes

- APDO runs locally and does not call a remote service.
- JSON and HTML reports can contain dataset class names, loader configuration,
  timings, host fingerprints, and environment details. Review reports before
  publishing them.
- Cache files are local JSON and should be treated as untrusted input if copied
  from another machine.
- Distributed mode relies on the caller's process group and environment; APDO
  does not add authentication or transport security.
