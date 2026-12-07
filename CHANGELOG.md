# Changelog

What changed in each release of norn. Every version that reaches `main` is a release
([ADR 0001](docs/adr/0001-package-and-release.md)); the section for a version is the
text of its GitHub release. Write changes under `[Unreleased]` as you make them;
`make bump` turns that section into the release's dated one.

## [Unreleased]

## [0.2.0] - 2026-12-07

The data layer, the golden fixture and the coverage universe (roadmap milestone VM-A4,
issues A4-1 to A4-3). No forecast is computed yet.

- `norn.data`: every read norn makes, listed once in `READS` (the registry the leakage
  test will enumerate), with a column contract checked on every read. `DukSource`
  reads through `duk` and refuses a fafnir older than 3.23.0, the release with
  `panel_bars` (exit 3); `FixtureSource` serves the same reads from Parquet, filtered
  as `duk` filters them. `panel_classification` is read only when the configuration
  enables sectors; otherwise the gate refuses, naming fafnir ADR 0028 (exit 3).
- Reads `duk` does not yet have are refused, never approximated: the bulk read of open
  error-level DQ flags (fafnir ADR 0042 §1) and the Treasury curve, whose `duk` read
  carries no lineage block (exit 3, `read_unavailable`). The calendar's lineage block
  is recorded by norn, since `calendar_days` returns none.
- `norn.universe`: the coverage universe on each origin (common stock, ETFs and funds
  while they trade, entering on the first bar and leaving after the last), the history
  requirements of ADR 0004 decision 2 with every shortfall counted by reason, and the
  `instrument_type_current` limitation wherever a type came from today's attributes.
  Inconsistent reads (a bar off the calendar, before the first bar, or twice on one
  session) are refused.
- `norn.model`: `UniverseConfig` and `AggregatesConfig` hold this release's numbers.
- `scripts/make_golden_fixture.py` and the committed fixture in
  `tests/fixtures/golden/`: 50 synthetic securities over 773 XNYS sessions
  (2022-01-03 to 2025-01-31) with the test strategy's hard cases, including a planted
  GJR-skew-t fit that fails as `nonstationary`; byte-identical on every run. It also
  writes the database seed and the expected `panel_prices` and `panel_bars` reads for
  fafnir's CI, in a layout its README documents.
- Tests: the contract and filters of every read, `DukSource` against a fake `duk`,
  the fixture's reproducibility and hard cases (the planted fit refitted with `arch`
  at all 13 month-ends), coverage on the fixture including chunk invariance and the
  leakage rule, and that no module but `norn.data` imports `duk`, now over the
  scripts and tests too.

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
