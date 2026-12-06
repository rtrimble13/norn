# Changelog

What changed in each release of norn. Every version that reaches `main` is a release
([ADR 0001](docs/adr/0001-package-and-release.md)); the section for a version is the
text of its GitHub release. Write changes under `[Unreleased]` as you make them;
`make bump` turns that section into the release's dated one.

## [Unreleased]

## [0.1.0] - 2026-12-06

The scaffold (roadmap milestone VM-A1). Nothing is computed yet.

- The `norn` package and command, installable with pip on Linux, Python 3.11 or
  later, with `arch` pinned to 9.0.0 (ADR 0002).
- `norn --version`, and `--format json` output with the envelope (`command`,
  `norn_version`, `status`) and the exit-code table of ADR 0009.
- The command surface of ADR 0009 (`compute`, `backfill`, `score`, `diagnose`,
  `run reproduce`, `series add`, `series retire`, `model new`, `model publish`,
  `registry export`) is present; each reports the milestone and issue that deliver
  it and exits 1. None of them does anything yet.
- Every module of the planned layout exists; unbuilt functions raise
  `NotImplementedError` naming their milestone and issue.
- Release automation copied from fu: one version literal, `make bump`, a version gate
  in CI, and a tag and GitHub release on merge to `main`. The arima-garch cross-check
  job is a placeholder, skipped until A4-13.
- `scripts/bootstrap.sh` for a development checkout; `scripts/install.sh` installs into
  `/opt/norn` and links `norn`.
- The founding documents, moved in from fafnir: README, CLAUDE.md, the roadmap, ADRs
  0001–0009, the methodology, the test strategy and the performance budgets.
