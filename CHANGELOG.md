# Changelog

What changed in each release of norn. Every version that reaches `main` is a release
([ADR 0001](docs/adr/0001-package-and-release.md)); the section for a version is the
text of its GitHub release. Write changes under `[Unreleased]` as you make them;
`make bump` turns that section into the release's dated one.

## [Unreleased]

## [0.4.0] - 2026-12-07

The realized estimators and the EWMA state (roadmap milestone VM-A4, issues A4-4 and
A4-5). Realized estimates are definition-versioned; nothing here changes a model
version, since none is published yet.

- `norn.realized`: on every origin and covered security, trailing total and excess log
  returns over 1, 3, 6, 12, 36 and 60 months; close-to-close variance over 21, 63 and
  252 sessions; the EWMA state; Parkinson and Yang–Zhang over 21 and 63 sessions; and
  downside semideviation over 63 and 252, each per methodology §5 from fafnir's one
  total return and stored as variance per session. A refused value is null and its
  reason counted (`short_history`, `no_range`, `screened_return`, `return_missing`);
  every window counts its valid, gap, screened, missing, degenerate, bad-range and
  mismatched bars, and carries the §3.4 stale flag.
- Range estimators follow ADR 0004 decision 3: a fund priced at NAV (by its type on the
  origin) and a window with more than 10% `ohlc_degenerate` bars are refused
  `no_range`; a stock's one-trade bar is used as printed and counted. Methodology §3.6
  and §5.4 now say so, and Appendix A names `range_degenerate_max_share` (0.10) and
  `bar_match_tol` (10⁻⁹).
- `norn.volatility.ewma`: the EWMA next-session variance, seeded at the 63rd valid
  return with the mean of x², λ = 0.94, unchanged across sessions without a valid
  return; `EwmaState` and `advance` for the walk-forward driver, `ewma_path` for a
  history (the same bits at any run boundary), and the flat term structure
  V(h) = h·σ²_{t+1|t}.
- `norn.model`: `EwmaConfig`, `RealizedConfig` and `SESSIONS_PER_YEAR`;
  `norn.errors.RealizedRefusal`.
- Tests: each estimator worked by hand from the golden fixture's raw columns, closed
  forms, the hard cases' refusals, the √λ day-over-day floor of fafnir's
  `forecast_ewma_floor` on every fixture security, and no look-ahead.
- The arima-garch cross-check (A4-13, ADR 0002 and its amendment): `make crosscheck`,
  part of `make check`, and CI's `crosscheck` job build `ag` at arima-garch v1.4.0
  (pinned with its commit) and run both layers on seven committed synthetic series.
  Layer 2's tolerance is 1e-4 nats of log-likelihood, absolute. No change to what
  ships.

## [0.3.0] - 2026-12-07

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

## [0.2.0] - 2026-12-07

The GARCH engine of milestone VM-A4 (A4-6, A4-7, and A4-11's GARCH part).

- `norn.volatility.garch`: GARCH(1,1)-t and GJR(1,1)-skew-t (Hansen) fitted through
  `arch` 9.0.0 on the most recent at most 2,520 sessions, at least 504 valid returns, on
  y = 100·x with every parameter and the log-likelihood converted back to decimal units.
- Fit acceptance (methodology §6.7): convergence, finite values, the configured bounds,
  stationarity under the exact persistence α + β + γκ, and arch's parameter
  covariance; a refused fit carries its reason code, and a failure no code names
  raises `UnknownFitFailure`. Fits are byte-identical across runs and processes.
- norn's own fixed-parameter filter, with a pluggable initial state: arch's backcast
  (equal to arch's `fix()` to 1e-10 relative) or arima-garch's, for the A4-13
  cross-check. Sessions without a valid return advance the state by its expectation.
- κ = E[z²·1{z<0}] by quadrature per GJR-skew-t fit; the term structure 1–252 from
  the exact persistence; the persistence cap and the blend above 63 sessions; VaR and
  ES at 95% and 99%, 1 and 10 sessions, the 10-session figures flagged as an
  approximation; the standardized constants `z_q95`, `z_q99`, `z_es95`, `z_es99`
  stored with each fit (fafnir ADR 0038 §3). `arch`'s forecast functions are not used.
- `norn.model.GarchConfig` and `GARCH_V1`, the version-1 numbers of methodology
  Appendix A; `norn.errors.FallbackReason`, ADR 0005's reason codes, with `hessian`
  added (ADR 0005, amendment).
- Tests: the filter against `arch`, κ and the VaR/ES constants against closed forms,
  `arch` and seeded simulation, the term structure and VaR/ES against fafnir's
  contract example (vendored unedited), and synthetic recovery with tolerances derived
  from the information matrix at the truth, including a planted one-session
  misalignment.
- Methodology: arch's backcast is taken about the sample mean (confirmed against the
  pin); the history reason code is ADR 0005's `short_history`.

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
