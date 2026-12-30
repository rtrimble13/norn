# norn roadmap

norn is one of several repositories in a single project: adding return and volatility
estimates and forecasts to the fafnir market-data warehouse. The project's milestones
are numbered once, in the master roadmap, and this file uses those numbers:
[`doc/plans/operation-fafnir-forecasts-master-roadmap.md`](https://github.com/rtrimble13/fafnir/blob/main/doc/plans/operation-fafnir-forecasts-master-roadmap.md)
in rtrimble13/fafnir. The decisions behind it are in the
[open-questions memo](https://github.com/rtrimble13/fafnir/blob/main/doc/plans/forecast-open-questions.md) and in [`docs/adr/`](docs/adr/).

Status on 2026-12-27: **G1 passed 2026-12-06; norn is at 0.39.1, and 0.32.0 is installed on the host
at `/opt/norn` (fafnir#355, 2026-12-19).** VM-A1, VM-A4, VM-A5
and VM-A8 are built; VM-A6 has one issue left (norn#67; see the milestone table). A8-6
(norn#88) was the last build step before VM-A11's pilot (G3), which now waits on the
host: `duk forecast` released there (fafnir#365), the dorq forecast profile (fafnir#368)
and a current norn. The ADRs were accepted at gate G1. The issues below were created in
`rtrimble13/norn` at G1, with the labels shown; each draft ID (`A4-3`) links its issue.

Requirement IDs (RV1 to RV17) are the master's. In short: RV1 estimates and forecasts
at every horizon; RV2 minimal look-ahead; RV3 accuracy built in; RV4 lineage; RV5 `duk`
connectivity; RV6 diagnostics; RV7 series added and removed through a registry; RV8
documentation; RV9 automation and agent operability; RV10 tests; RV11 roadmaps, ADRs
and issues; RV12 skills; RV13 usable by backtests, CMAs, `po` and `risky`; RV14
independence from the efforts in flight; RV15 data quality; RV16 capacity; RV17 purely
additive.

## How to use this file

Pick the first issue whose **Blocked by** list is closed. Each issue names its goal,
the ADRs that bind it, and acceptance criteria that a reviewer can tick. A milestone
closes when its exit criteria are met and recorded under it as "As built", as fu's
roadmap does. A decision the ADRs left open is recorded as an ADR amendment in the
same pull request that settles it.

## Milestones in this repository

| ID | Milestone | Depends on | RV-IDs | Status |
|---|---|---|---|---|
| VM-A1 | Scaffold | G1; the repository created (operator) | RV9, RV11 | done (0.1.0) |
| VM-A4 | Estimation core | VM-A1, fafnir VM-A3; the cross-check on VM-A0 | RV1, RV2, RV9 | built: the GARCH engine (0.2.0); data layer, golden fixture, universe (0.3.0); realized estimators and EWMA (0.4.0); the arima-garch cross-check (A4-13); HAR and aggregates (0.5.0); the screen's pair rule (0.6.0, norn#51); walk-forward and fallback (0.7.0); the stale-price refusal (0.8.0, norn#56); the leakage test (A4-12); V̄ and the blend above 63 (0.9.0, norn#55); the timing run (A4-14); memory within the 2 GB cap (0.10.0, norn#61); fits that a rounding error does not move (0.18.0, A4-18, norn#69) |
| VM-A5 | Returns and CMAs | VM-A4 | RV1, RV13 | built: the security-return benchmarks (A5-1, 0.19.0); the asset classes, their proxies' monthly returns and presence (A5-2, 0.20.0); the asset-class covariance (A5-4, 0.21.0); the CMAs and equity's blocks from the statements (A5-3, 0.22.0); the curve, the DQ flags and the calendar read through `duk` (0.23.0); long-horizon volatility and the reverse-optimization cross-check (A5-5, 0.24.0); `us_cma_v1@1` as a draft and its run, the CMA datasets and the trailing-history benchmark (A5-3, 0.25.0); `us_ret_v1@1` as a draft and its run (0.33.0); CMAs for the ETF classes on the owner's class list (0.39.0, norn#95) |
| VM-A6 | Artifacts and runs | VM-A4, fafnir VM-A2 (the contract) | RV4, RV7 | in progress, A6-8 (norn#67) left: the contract vendored and the model hash (A6-1, 0.11.0); the writer and manifest (A6-2, 0.12.0); `us_vol_v1@1`, the series library and `norn registry export` (A6-6, 0.13.0; `us_cma_v1@1` since 0.25.0 and `us_ret_v1@1` since 0.33.0, each a draft with its run; the aggregates and asset classes it states, 0.32.0); run state, the derived run id and `norn compute` (A6-3, 0.14.0); `norn backfill` in resumable chunks (A6-4, 0.15.0); `norn run reproduce` (A6-5, 0.16.0); the lifecycle commands (A6-7, 0.17.0) |
| VM-A8 | Scoring and diagnostics (norn's part) | VM-A5, VM-A6; loaded through fafnir VM-A7 | RV3, RV6 | built: the generic evaluation layer (A8-2, 0.26.0); targets at maturity and the pending rule (A8-1, 0.27.0); accuracy aggregates of variance and VaR (A8-3, 0.28.0); fit diagnostics (A8-3, 0.29.0); thresholds, `norn score` and `norn diagnose` (A8-4, 0.30.0); the evaluation report (A8-5, 0.31.0); the regime, size and liquidity slices and the whole promotion rule (A8-6, 0.34.0); long horizons, returns, CMAs and aggregates, and fu's one-day risk scored (A8-6, 0.35.0 to 0.38.0) |
| VM-A11 | Backfill (norn's part) | VM-A8, fafnir VM-A9 and VM-A10, G2; VP1 before the full load | RV1, RV2, RV3, RV16 | not started |
| VM-A12 | Skills and runbooks (norn's part) | VM-A11's pilot | RV9, RV12 | not started |
| VM-A14 | Phase A handover (norn's part) | all of Phase A | RV8, RV11 | not started |
| VM-B1 | F(h) | VM-B0 (fu M9 loaded) | RV1 | waits on fu M9 |
| VM-B2 | Specific volatility and composed security variance | VM-B1 | RV1, RV3 | waits on fu M9 |
| VM-B3 | Factor-premia forecasts and factor-implied returns | VM-B0 | RV1, RV13 | waits on fu M9 |
| VM-B5 | ETF look-through (norn's part) | VM-B2, fafnir VM-B4 | RV1, RV13 | waits on fu M9 and N-PORT |
| VM-C1 | Breakeven and survey inflation in the CMAs | the macro effort | RV1 | waits on the macro effort |
| VM-C2 | VIX as benchmark and HAR regressor | the macro effort | RV1, RV3 | waits on the macro effort |
| VM-C3 | Real-growth inputs | the macro effort | RV1 | waits on the macro effort |

What norn waits on elsewhere:

| Milestone | Repository | What norn needs from it |
|---|---|---|
| VM-A0 | arima-garch | exit codes, a deterministic restart seed, the Normal log-likelihood constant, no wall-clock in the model file, full-precision forecasts, a filter-only path, released: the cross-check's preconditions |
| VM-A2 | fafnir | the manifest and registry JSON schemas, `contract_version` 1 and `registry_version` 1, and the model-hash rule |
| VM-A3 | fafnir | `panel_bars`, adjusted OHLC with a lineage block |
| VM-A7 | fafnir | `fafnir forecast load` accepting norn's fixture artifact |
| VM-A9, VM-A10 | fafnir | `duk forecast` reads and output DQ, before the pilot |
| VM-B0, VM-B4 | fafnir, fu | fu M9 loaded and `duk factor` at that state; N-PORT holdings |

## Phase A

### VM-A1 — Scaffold

Scope: the repository, the package skeleton, CI, the version gate, release automation
and the documents drafted in fafnir moved in. Depends on: G1; `rtrimble13/norn`
created (operator). RV-IDs: RV9, RV11. ADRs: [0001](docs/adr/0001-package-and-release.md),
[0009](docs/adr/0009-agent-operability.md).

Deliverables:

- `pyproject.toml` (Python 3.11+, NumPy, pandas, SciPy, pyarrow, jsonschema, `arch`
  pinned exactly); `src/norn/` with the module layout of `CLAUDE.md`; `norn
  --version`; `norn.errors` with `ExitCode` and the error classes; `norn._planned`.
- The full command surface of ADR 0009, each unbuilt command exiting 1 and naming its
  milestone, with the JSON envelope.
- `scripts/bootstrap.sh`, `scripts/install.sh`, `scripts/check_version.py`,
  `scripts/release.py`, a `Makefile` (`install`, `lint`, `format`, `types`, `test`,
  `crosscheck`, `version`, `version-check`, `bump`, `check`, `clean`), CI on Linux and
  the release workflow, copied from fu with the paths changed.
- The drafts moved in: `README.md`, `CLAUDE.md`, this file, `docs/adr/0001`–`0009`,
  `docs/methodology.md`, `docs/test-strategy.md`, `.claude/skills/README.md`; a
  `docs/performance-budgets.md` drawn from fafnir's sizing report; `CHANGELOG.md`.

Tests: interface (one test per command for its JSON shape and exit code); the version
gate's own tests, as fu's.

Exit criteria: `make check` passes from a clean clone after `scripts/bootstrap.sh`; a
pull request changing `src/` without a bump fails CI; merging a bumped pull request
publishes `v0.1.0`; the drafts in fafnir are replaced by pointers.

As built (0.1.0, 2026-12-06): the package in `CLAUDE.md`'s module layout, every
function planned until its milestone; the command surface of ADR 0009, each command
naming its milestone and issue and exiting 1; CI, the version gate, `make bump` and the
release workflow, copied from fu; `scripts/bootstrap.sh` and `scripts/install.sh`; the
documents moved in, with `docs/performance-budgets.md` and `CHANGELOG.md`. `make check`
passes from a clean clone after `scripts/bootstrap.sh`. The cross-check is a placeholder
until A4-13: CI's `crosscheck` job is skipped, and `make crosscheck` fails naming its
milestone and is not yet part of `make check`. `v0.1.0` was published by the merge of
#46, and fafnir#380 replaced fafnir's drafts with pointers here: VM-A1 is complete.

#### Drafted issues

**A1-1 — Create the package skeleton and the command surface** ([norn#1](https://github.com/rtrimble13/norn/issues/1))
- Labels: `op-forecasts`, `milestone:VM-A1`
- Goal: an installable `norn` whose every command parses, prints the JSON envelope and
  says which milestone builds it.
- RV-IDs: RV9. ADRs: 0001, 0009. Blocked by: the repository's creation (operator).
- Acceptance:
  - [ ] `pip install -e .[dev]` works; `norn --version` prints `__version__`
  - [ ] `arch` is pinned to one exact version in `pyproject.toml`
  - [ ] every command of ADR 0009 exists; each unbuilt one exits 1 naming its milestone
  - [ ] `--format json` prints one object with `command`, `norn_version`, `status`
  - [ ] `norn.errors.ExitCode` has the seven codes; a test asserts their values
  - [ ] the module layout matches `CLAUDE.md`, with `norn.evaluation.generic` importing nothing from norn

**A1-2 — CI, the version gate and release automation** ([norn#2](https://github.com/rtrimble13/norn/issues/2))
- Labels: `op-forecasts`, `milestone:VM-A1`
- Goal: every version on `main` is a release, enforced by CI.
- RV-IDs: RV9, RV11. ADRs: 0001. Blocked by: A1-1.
- Acceptance:
  - [ ] `scripts/check_version.py` copied from fu, `VERSION_FILE` = `src/norn/__init__.py`, with its tests
  - [ ] `make bump BUMP=…` sets the version and dates the changelog section
  - [ ] CI runs lint, mypy (strict on the package), tests and the version gate on Linux
  - [ ] the release workflow tags and publishes on merge; `v0.1.0` appears after the first merge
  - [ ] a placeholder `crosscheck` job exists and is skipped until A4-13 lands

**A1-3 — Move the planning drafts in and replace them in fafnir** ([norn#3](https://github.com/rtrimble13/norn/issues/3))
- Labels: `op-forecasts`, `milestone:VM-A1`
- Goal: one copy of norn's founding documents, in norn.
- RV-IDs: RV8, RV11. ADRs: 0001. Blocked by: A1-1.
- Acceptance:
  - [ ] the drafts are committed unchanged in substance; links into fafnir rewritten as GitHub URLs
  - [ ] the ADRs keep Status *Proposed* or *Accepted* as G1 left them
  - [ ] a fafnir pull request replaces each draft under `doc/plans/norn/` with a pointer
  - [ ] `docs/performance-budgets.md` states the nightly and backfill budgets from fafnir's sizing report and ADR 0043

**A1-4 — Bootstrap and install scripts** ([norn#4](https://github.com/rtrimble13/norn/issues/4))
- Labels: `op-forecasts`, `milestone:VM-A1`
- Goal: a clean clone reaches `make check` with one script; the host installs a release with another.
- RV-IDs: RV9. ADRs: 0001. Blocked by: A1-1.
- Acceptance:
  - [ ] `scripts/bootstrap.sh` creates `.venv` and installs editable with dev tools
  - [ ] `scripts/install.sh` installs into `PREFIX` (default `/opt/norn`) and links `norn`
  - [ ] `make check` passes from a clean clone

### VM-A4 — Estimation core

Scope: the data layer on `duk`, the coverage universe, realized estimators, EWMA,
GARCH-t, GJR-skew-t with κ, HAR, aggregates, the walk-forward driver (monthly refit,
daily filter, rolling window), the fallback rule, and the two-layer cross-check against
arima-garch. Depends on: VM-A1; fafnir VM-A3 for the exit (work starts on fixture
panels); the cross-check on VM-A0. RV-IDs: RV1, RV2, RV9. ADRs:
[0002](docs/adr/0002-engine-arch-with-arima-garch-cross-check.md),
[0004](docs/adr/0004-coverage-universe-aggregates-and-asset-classes.md),
[0005](docs/adr/0005-walk-forward-cadence-and-fallback.md),
[0006](docs/adr/0006-data-in-artifacts-out.md).

Deliverables: `norn.data` (`DukSource`, `FixtureSource`); `norn.universe`;
`norn.realized`; `norn.volatility` (`ewma`, `garch`, `har`); `norn.aggregates`;
`norn.walkforward`; `norn.model` holding the configuration's numbers; the golden
fixture and its generator; the cross-check job.

Tests ([test strategy](docs/test-strategy.md)): synthetic recovery (1); the reference
cross-check (2); closed forms (3); leakage (4); walk-forward integrity (5); the golden
fixture's realized and volatility values (9); only `norn.data` imports `duk` (10).

Exit criteria: synthetic recovery within the stated tolerances for GARCH-t, GJR-skew-t
(κ included) and HAR; both cross-check layers pass on the committed set; the leakage
and walk-forward tests pass; the golden values match; one synthetic year of 5,300
securities runs inside the budget pro rata, measured; `norn.data` reads `panel_bars`
from a released fafnir.

#### Drafted issues

**A4-1 — The data layer: `DukSource` and `FixtureSource`** ([norn#5](https://github.com/rtrimble13/norn/issues/5))
- Labels: `op-forecasts`, `milestone:VM-A4`
- Goal: every read norn makes, in one module, returning panels plus lineage blocks.
- RV-IDs: RV2, RV4. ADRs: 0006. Blocked by: A1-1; the `panel_bars` part by fafnir VM-A3.
- Acceptance:
  - [x] the Phase A reads of ADR 0006 decision 2, each returning its lineage block
    (0.2.0: every read is in `norn.data.READS`; 0.23.0: the calendar, the curve and the
    DQ flags read through `duk` with their own lineage blocks, #79, on fafnir#395 and #396)
  - [x] `DukSource` refuses a fafnir older than the release with `panel_bars` (exit 3)
  - [x] `FixtureSource` serves the same columns from Parquet
  - [x] a test: no module but `norn.data` imports `duk`
  - [x] `panel_classification` is read only when the configuration enables sectors, and the gate refuses otherwise
  - [x] the open error-level DQ flags read in bulk (fafnir ADR 0042 §1); if `duk` has no such read, an issue in fafnir adds it and this box waits on it
    (0.23.0: `duk`'s `panel_dq_flags`, fafnir 3.46.0, #79; norn#5 closed 2026-12-21)

**A4-2 — The golden fixture and its generator** ([norn#6](https://github.com/rtrimble13/norn/issues/6))
- Labels: `op-forecasts`, `milestone:VM-A4`
- Goal: one synthetic, reviewable fixture every test and example runs on.
- RV-IDs: RV10. ADRs: 0006. Blocked by: A4-1 (the column contract).
- Acceptance:
  - [x] `scripts/make_golden_fixture.py` generates it from a committed seed; two runs are byte-identical
  - [x] about 50 securities × about 3 years of XNYS sessions, with the hard cases listed in the test strategy
  - [x] rates, calendar, bars, universe, attribute snapshots and a fu `factor_specific` extract (the delisting row's `total_return`, flagged `return_imputed`) for one of the two delistings only
  - [x] the planted failed fit fails for a stated reason code
  - [ ] it writes the database seed and the expected bulk reads for fafnir's CI (the expected artifacts are A6-3's, the expected `duk forecast` reads A6-8's)
    (0.2.0: written, in the layout the fixture's README documents; open until fafnir's CI
    takes that layout and the seed carries fu's imputed return as an artifact fu made)

**A4-3 — The coverage universe** ([norn#7](https://github.com/rtrimble13/norn/issues/7))
- Labels: `op-forecasts`, `milestone:VM-A4`
- Goal: who is covered on each origin, decided once, with every shortfall counted.
- RV-IDs: RV1, RV2. ADRs: 0004. Blocked by: A4-1.
- Acceptance:
  - [x] common stock, ETFs and funds while they trade; entry on the first bar, exit after the last
  - [x] the history requirements of ADR 0004 decision 2, with counts by reason
  - [x] the instrument type before the first attribute snapshot is the `*_current` attribute, recorded as a limitation
  - [x] the golden fixture's delisted names are present up to their last bar

**A4-4 — Realized estimators** ([norn#8](https://github.com/rtrimble13/norn/issues/8))
- Labels: `op-forecasts`, `milestone:VM-A4`
- Goal: the Phase A realized estimates, from the one total-return definition.
- RV-IDs: RV1. ADRs: 0003, 0004. Blocked by: A4-1, A4-2.
- Acceptance:
  - [x] trailing total and excess returns (1, 3, 6, 12, 36, 60 months), log returns per methodology §2
  - [x] close-to-close (21, 63, 252), EWMA (λ = 0.94), Yang–Zhang and Parkinson (21, 63), downside semideviation
  - [x] one value of each worked by hand on the fixture
  - [x] range estimators refused with `no_range` for a fund priced at NAV and for a window over the configured share of `ohlc_degenerate` bars; counted, never zero; a stock's single one-trade bar used as printed

**A4-5 — EWMA volatility state** ([norn#9](https://github.com/rtrimble13/norn/issues/9))
- Labels: `op-forecasts`, `milestone:VM-A4`
- Goal: the benchmark's daily state and its derived horizons.
- RV-IDs: RV1. ADRs: 0003, 0005. Blocked by: A4-3.
- Acceptance:
  - [x] daily next-session variance from 63 sessions on
  - [x] the derived horizon is h times the next-session variance (closed form, tested)
  - [x] the day-over-day ratio is never below √λ on the fixture (fafnir's SQL check, asserted here too)

**A4-6 — GARCH-t and GJR-skew-t fits through `arch`** ([norn#10](https://github.com/rtrimble13/norn/issues/10))
- Labels: `op-forecasts`, `milestone:VM-A4`
- Goal: accepted fits on the rolling window, with norn's acceptance checks.
- RV-IDs: RV1. ADRs: 0002, 0005. Blocked by: A4-3.
- Acceptance:
  - [ ] fits on the most recent at most 2,520 sessions, minimum 504
  - [ ] a fit is accepted only if converged, persistence < 1 and parameters inside configured bounds; otherwise a reason code
  - [ ] parameters, log-likelihood, observations, `training_start`, `training_end` recorded in float64
  - [ ] fits are byte-identical across two runs and two processes
  - [ ] `arch`'s forecast functions are not used for any stored value

**A4-7 — The fixed-parameter filter, κ, the term structure, the cap and blend, VaR and ES** ([norn#11](https://github.com/rtrimble13/norn/issues/11))
- Labels: `op-forecasts`, `milestone:VM-A4`
- Goal: everything after the fit, in norn's code, from the methodology.
- RV-IDs: RV1. ADRs: 0002, 0005. Blocked by: A4-6.
- Acceptance:
  - [ ] the daily filter advances the stored state by one session; it equals `arch`'s `fix()` filter at matched backcast to 1e-10 relative
  - [ ] κ = E[z²·1{z<0}] computed numerically per GJR-skew-t fit and stored; κ = 0.5 for a symmetric t to 1e-12; against simulation for a skewed t within the simulation's error
  - [ ] horizons 1–252 from the exact persistence α + β + γκ match the closed form and a long simulation
  - [ ] the cap and blend above 63 sessions follows the methodology's rule and numbers from the configuration
  - [ ] VaR and ES at 95% and 99%, 1 and 10 days, from the fitted distribution; the 10-day scaling is labelled an approximation
  - [ ] the standardized quantile and ES constants at 95% and 99% stored with each fit's parameters, for `duk`'s derive-on-read (fafnir ADR 0038 §3)

**A4-8 — HAR-RV** ([norn#12](https://github.com/rtrimble13/norn/issues/12))
- Labels: `op-forecasts`, `milestone:VM-A4`
- Goal: HAR re-estimated at month-end, its 1-, 5- and 21-session values stored daily.
- RV-IDs: RV1. ADRs: 0003, 0005. Blocked by: A4-4 (the realized measure).
- Acceptance:
  - [x] estimated on the same rolling window as the GARCH refits
  - [x] recovers known coefficients on a simulated HAR process
  - [x] where the realized measure needs a range and the bar has none, refused with `no_range`
  (0.5.0: `norn.volatility.har`; the refit, the daily values and their refusals are
  served through the walk-forward driver, A4-10)

**A4-9 — Aggregates: the market and size buckets** ([norn#13](https://github.com/rtrimble13/norn/issues/13))
- Labels: `op-forecasts`, `milestone:VM-A4`
- Goal: point-in-time aggregates whose returns feed every model at the aggregate level.
- RV-IDs: RV1, RV2. ADRs: 0004. Blocked by: A4-3.
- Acceptance:
  - [x] member weights on session s from caps at the close of s − 1; bucket membership from the review date
  - [x] the aggregate return equals the weighted member returns on a hand-built example
  - [x] a configuration asking for sector aggregates exits 3 naming fafnir ADR 0028's gate
  - [ ] an aggregate with a pending member has a pending target (exercised in A8-1)
    (0.5.0: the input side is built: every member that leaves by delisting is listed and
    `pending_delistings` marks it pending until fu's imputed return is loaded; the
    target aggregate is A8-1's)

**A4-10 — The walk-forward driver and the fallback rule** ([norn#14](https://github.com/rtrimble13/norn/issues/14))
- Labels: `op-forecasts`, `milestone:VM-A4`
- Goal: daily origins, month-end refits and the recorded fallback, in one place.
- RV-IDs: RV2, RV9. ADRs: 0005. Blocked by: A4-6, A4-7, A4-8.
- Acceptance:
  - [x] daily origins for state; month-end origins for stored horizons; refits on the month's last session
  - [x] every stored forecast has `training_end ≤ origin`; a planted violation is refused (exit 4)
  - [x] fallback steps 1–3 of ADR 0005 with `fallback_max_age_months` from the configuration; each fallback row carries its code and reason
  - [x] an unknown failure is an error (exit 1), never mapped to the nearest reason code
  (0.7.0: `norn.walkforward`, typed results sorted by origin, security, model and
  horizon, with chunk invariance on the golden fixture through an explicit state
  handoff; HAR's `lags_missing` is absent and counted, with no fallback, as the
  owner confirmed on 2026-12-08 (ADR 0005's A4-10 amendment); the artifact is VM-A6's)

**A4-11 — Synthetic recovery tests** ([norn#15](https://github.com/rtrimble13/norn/issues/15))
- Labels: `op-forecasts`, `milestone:VM-A4`
- Goal: the centrepiece test: known processes, recovered parameters and forecasts.
- RV-IDs: RV10. ADRs: 0002. Blocked by: A4-6, A4-7, A4-8.
- Acceptance:
  - [x] GARCH-t, GJR-skew-t (κ included) and HAR simulated from fixed seeds, recovered within tolerances derived from the sample size
  - [x] a planted one-session misalignment of returns is detected
  - [x] runs in CI in under a minute
  (GARCH's part 0.2.0, `tests/test_garch_recovery.py`; HAR's 0.5.0,
  `tests/test_har_recovery.py`; together about two seconds)

**A4-12 — The leakage test** ([norn#16](https://github.com/rtrimble13/norn/issues/16))
- Labels: `op-forecasts`, `milestone:VM-A4`
- Goal: outputs at t do not move when anything after t does.
- RV-IDs: RV2. ADRs: 0005, 0006. Blocked by: A4-10.
- Acceptance:
  - [x] alter every input dated after t (prices, bars, rates, statements known later, universe events, fu's imputed delisting rows); outputs at t and before are identical
  - [x] a statement perturbed after its period end but before its knowledge date is caught
  - [x] every reader in `norn.data` is in the test; adding a read without extending it fails a check
  (`tests/test_leakage.py`: coverage, realized estimates, aggregates and the walk-forward
  at t* = 2024-06-28 on the golden fixture; an injected fit window ending at t* + 1 is
  caught; the reads no path makes yet are held to their as-of semantics at the reader,
  and a path that starts making one fails until its outputs join the comparison)

**A4-13 — The two-layer cross-check against arima-garch** ([norn#17](https://github.com/rtrimble13/norn/issues/17))
- Labels: `op-forecasts`, `milestone:VM-A4`
- Goal: an independent implementation checks norn's GARCH path on every pull request.
- RV-IDs: RV10. ADRs: 0002. Blocked by: A4-7; **arima-garch VM-A0 released**.
- Acceptance:
  - [ ] CI builds `ag` at a pinned arima-garch release, cached by tag; the job is required for merge (built and cached; *required* is a branch-protection setting, the owner's)
  - [x] layer 1: at fixed parameters, norn's filter with arima-garch's initialisation and `ag`'s filter-only path agree on every filtered variance and every horizon 1–252 to 1e-10 relative, under Normal and t
  - [x] layer 1: norn's filter with `arch`'s backcast agrees with `arch`'s `fix()` to 1e-10 relative
  - [x] layer 2: each tool's fitted parameters evaluated under both likelihood definitions; under its own definition each scores at least as well as the other within the stated tolerance; any shortfall reported per series, never averaged
  - [x] the committed series include simulated GARCH-t and a sample of real-shaped synthetic series; no real data is committed
  - [x] the tolerance chosen for layer 2 is recorded in an ADR 0002 amendment

As built (A4-13): `make crosscheck` (also in `make check`) and CI's `crosscheck` job run
`tests/crosscheck/` against `ag` built by `scripts/build_ag.sh` at arima-garch v1.4.0,
pinned with its commit in `tests/crosscheck/arima-garch.pin`; seven committed series
(three simulated GARCH-t, four real-shaped synthetic) from
`scripts/make_crosscheck_series.py`. Layer 1 agreed to 3.3e-13 at worst; in layer 2
each tool scored better under its own definition on every series, by at least 9.6e-4
nats; the tolerance, 1e-4 nats absolute, is ADR 0002's A4-13 amendment.

**A4-14 — Timing and memory on a synthetic year** ([norn#18](https://github.com/rtrimble13/norn/issues/18))
- Labels: `op-forecasts`, `milestone:VM-A4`
- Goal: evidence that the estimation core fits the budgets before artifacts are written.
- RV-IDs: RV16. ADRs: 0005. Blocked by: A4-10.
- Acceptance:
  - [x] `scripts/time_run.py`: one synthetic year, 5,300 securities, every Phase A volatility model, 4 cores
  - [x] wall time and peak memory recorded in `docs/performance-budgets.md` against the budget
  - [x] the month-end refit night and an ordinary night measured separately
  (2026-12-09: a cold chunk in 51 min, an ordinary night in 3.0, a month-end night in 8.3;
  about 1.4 s per security-year; **memory 4.3 to 5.5 GB against the 2 GB cap**, fixed by
  A4-17)

**A4-15 — V̄, the long-run anchor, and the blend above 63 sessions** ([norn#55](https://github.com/rtrimble13/norn/issues/55))
- Labels: `op-forecasts`, `milestone:VM-A4`
- Goal: §6.10's V̄ per security and month-end, so §6.6's blend can serve HAR's 126 and 252 and GARCH's stored horizons above 63.
- RV-IDs: RV1. ADRs: 0005. Blocked by: A4-9 (the size buckets), A4-10. Found at A4-10.
- Acceptance:
  - [x] V̄ from §6.10 in one function, its refusals counted; a hand-built peer median, kurtosis clamp, τ² and intensity
  - [x] HAR's 126 and 252 and GARCH's stored horizons above 63 served through the blend; until then none is served (0.7.0)
  - [x] in the leakage test (A4-12)
  (0.9.0: `norn.volatility.longrun`; the walk-forward's `anchors` table holds V̄ at every
  month-end refit, accepted or not, for `security_param.long_run_var_shrunk`, from which
  GARCH's horizons above 63 are derived on read; `history_min_lr` 63 and `peer_min` 5,
  the owner's, 2026-12-09)

**A4-16 — The stale-price refusal in the fits** ([norn#56](https://github.com/rtrimble13/norn/issues/56))
- Labels: `op-forecasts`, `milestone:VM-A4`
- Goal: a fit whose window holds more than `stale_run_max` consecutive zero returns is refused `stale_input` (§3.4, §6.7).
- RV-IDs: RV1, RV9. ADRs: 0005 (an amendment adds the code). Blocked by: A4-10. Found at A4-10.
- Acceptance:
  - [x] `stale_input` in ADR 0005's list and `FallbackReason`
  - [x] GARCH-t, GJR-skew-t and HAR refuse such a refit, and the fallback rule applies; a run of 10 is fitted, a run of 11 refused
  - [x] before any model version is published (it changes computed values)
  (0.8.0: `norn.realized.longest_zero_run`, checked after history and before the fit)

**A4-17 — Memory within the 2 GB cap** ([norn#61](https://github.com/rtrimble13/norn/issues/61))
- Labels: `op-forecasts`, `milestone:VM-A4`
- Goal: every run inside `MemoryMax=2G`. A4-14 measured 4.3 GB on either night and 5.5 GB on a backfill chunk.
- RV-IDs: RV16. ADRs: 0005. Blocked by: A4-14. Found at A4-14.
- Acceptance:
  - [x] coverage and the realized estimators read by security batch, with outputs byte-identical to one read (a test)
  - [x] the walk's default batch is set from the measurement (100 measured at 0.29 GB a worker)
  - [x] the month-end night reads each window once, or the double read is shown to fit the budget
  - [x] `scripts/time_run.py` again: every run under 2 GB, recorded in `docs/performance-budgets.md`
  (0.10.0: `norn.data.READ_BATCH_SIZE` 100, `merge_coverage`, `merge_realized`; the
  aggregates build one security's price objects at a time; the runner hands freed memory
  back between steps, which A6-3 now requires. 1.47 GB on the chunk, 1.10 GB at most on a
  night; the double read stays, 6.1 min against 15)

**A4-18 — GARCH fits that stop at an arbitrary point on a flat likelihood** ([norn#69](https://github.com/rtrimble13/norn/issues/69))
- Labels: `op-forecasts`, `milestone:VM-A4`
- Goal: a GARCH fit, and its accept or reject, that a rounding-level change in arithmetic does not move.
- RV-IDs: RV3, RV5. ADRs: 0002, 0005. Blocks: publishing `us_vol_v1@1`. Found at A6-3.
- Acceptance:
  - [x] a diagnostic perturbing each fixture fit at the rounding level, reporting the move in ν, persistence and the one-day forecast and any change of outcome (`scripts/fit_stability.py`)
  - [x] the cause stated: the optimizer's gradient step and stopping, and the acceptance checks at a cliff (ADR 0002, A4-18 amendment)
  - [x] a change after which no fit's outcome changes and no forecast moves past a stated tolerance: 10⁻³ relative, the largest 3.3·10⁻⁴ over five seeds (0 to 4)
  - [x] the cross-check passes; the golden expected outputs made again; methodology §6.3 and §6.7 state the rule
  (built in 0.18.0: `fit_grad_step`, `fit_ftol` and a refining fit at `fit_refine_ftol`;
  arch's constraints held to `constraint_tol`; a fit with no ARCH response is `bound`;
  about 38% more per fit)
  (A6-3, ADR 0002's amendment of 2026-12-11: NumPy's AVX-512 against AVX2 paths changed
  18 of the golden fixture's 4,816 fits and moved 3.5% of GJR-skew-t's one-day
  forecasts by more than 1%. A6-3 fixed the code paths, so the outputs are the same on
  every machine, but the fits are as fragile as before)

### VM-A5 — Returns and CMAs

Scope: the security-return benchmarks, asset-class proxies, the CMAs with stated
assumptions and bands, the asset-class covariance, the reverse-optimization
cross-check, and long-horizon volatility. Depends on: VM-A4. RV-IDs: RV1, RV13. ADRs:
[0003](docs/adr/0003-catalog-benchmarks-and-promotion.md),
[0004](docs/adr/0004-coverage-universe-aggregates-and-asset-classes.md).

Deliverables: `norn.returns`, `norn.cma`, `norn.covariance`; the configurations of
`us_ret_v1@1` and `us_cma_v1@1` in `norn.model`.

Tests: closed forms (3) for the shrinkage, the CAPM arithmetic and the yield-and-roll
approximation; the covariance PSD refusal; the leakage test extended to the new
inputs (4); the golden values (9).

Exit criteria: return benchmarks at 21, 63, 126 and 252 sessions with predictive
standard deviations on the fixture; CMAs for every class with a proxy, absent classes
listed; a non-PSD covariance refused (exit 4); the reverse-optimization cross-check
reported beside the CMAs.

#### Drafted issues

**A5-1 — Security-return benchmarks** ([norn#19](https://github.com/rtrimble13/norn/issues/19))
- Labels: `op-forecasts`, `milestone:VM-A5`
- Goal: the shrunk mean and the CAPM-implied return, month-end, with predictive standard deviations.
- RV-IDs: RV1, RV13. ADRs: 0003. Blocked by: VM-A4 (A4-3, A4-9).
- Acceptance:
  - [x] James–Stein shrinkage toward the peer mean as the methodology defines the peer
  - [x] CAPM-implied: rf + Vasicek-shrunk β × ERP, the ERP from the configuration
  - [x] horizons 21, 63, 126, 252 at month-end; 252 sessions of history required
  - [x] one security worked by hand for each
  - [x] no 1- or 5-session return forecast is produced
  (0.19.0: `norn.returns` and `ReturnsConfig`; methodology §7.1–§7.3's "made exact"
  notes: which months count, the peers, the OLS and the refusal codes. The ERP is an
  input, `ErpInputs`, which `us_ret_v1`'s run takes from `us_cma_v1`'s. `peer_min` 5
  for the returns was confirmed by the owner on 2026-12-13.
  0.33.0: `us_ret_v1@1`, a draft, and its run, `norn.ret_run`: `norn compute` with
  `--artifact` for the volatility and CMA runs it reads; methodology §7.6)

**A5-2 — Asset-class proxies** ([norn#20](https://github.com/rtrimble13/norn/issues/20))
- Labels: `op-forecasts`, `milestone:VM-A5`
- Goal: one return series per class, from its stated proxy, never spliced.
- RV-IDs: RV1. ADRs: 0004. Blocked by: A4-1, A4-9.
- Acceptance:
  - [x] the classes and proxies of ADR 0004 decision 8, by `security_id`, in `us_cma_v1`'s configuration
  - [x] Treasury duration buckets from the curve read as of each origin
  - [x] a class before its proxy lists is absent, and its absence is listed in the output
  (0.20.0: `ASSET_CLASSES_V1`, the section `us_cma_v1` will hold, with the ETFs' ids and
  first bars confirmed through `duk`; `norn.cma.asset_class_returns`, each class's
  monthly log returns and its presence on each month-end, in the leakage test. A
  production run refused at the curve read until fafnir added its lineage block
  (fafnir#396; read through `duk` since 0.23.0). `class_warmup_sessions` 504 and `curve_max_age_days` 7 were confirmed by
  the owner on 2026-12-13)

**A5-3 — CMAs and bands** ([norn#21](https://github.com/rtrimble13/norn/issues/21))
- Labels: `op-forecasts`, `milestone:VM-A5`
- Goal: 3-, 5- and 10-year assumptions per class, geometric and arithmetic, with bands.
- RV-IDs: RV1, RV13. ADRs: 0003, 0008. Blocked by: A5-2.
- Acceptance:
  - [x] equity by building blocks with fixed inflation and real-growth assumptions from the configuration, stated as assumptions in every table
  - [x] Treasuries by starting yield plus roll-down; cash from DTB3
  - [x] geometric and arithmetic forms; bands per the methodology
  - [x] changing an assumption changes the model hash (tested)
  (0.22.0: `CmaConfig` (`CMA_V1`) and `us_cma_v1`'s whole configuration,
  `UsCmaConfig`, in the hash through `cma_config_to_dict`; `norn.cma`'s Treasury,
  cash and equity figures, the Grinold–Kroner identity with its two totals, the
  geometric and arithmetic forms, the outcome bands and the assumption band, as
  methodology §8's A5-3 note makes them exact; equity's blocks from the statements (DY,
  NBY, EY10, EY*), with fu's TTM rule re-implemented and checked against fu's on the
  golden fixture, in the leakage test. `cma_inflation`, `cma_real_growth`,
  `cma_cash_long_run` and `cma_cash_tau_years` were confirmed by the owner on
  2026-12-14. 0.25.0: `us_cma_v1@1` as a draft and its run (`norn.cma_run`,
  methodology §8.10): the CMA datasets in fafnir 3.48.0's shape (migration 0068),
  with A5-5's s²_Y; the market, the size buckets and the ETF proxies walked in the run
  by `us_vol_v1@1`'s configuration; no state, every run reading from `history_start`;
  the trailing-history benchmark of ADR 0003 (§8.9); the leakage test and the golden
  fixture's `golden_cma@1` run. 0.39.0: the owner's class list of 2026-12-25
  ([norn#95](https://github.com/rtrimble13/norn/issues/95), §8.11): `us_core_bonds` and
  `municipal`, and a CMA for foreign equity, TIPS, core and municipal bonds and
  commodities, with four stated numbers the owner confirmed on 2026-12-25 and
  three yield series read from fafnir's indicator registry)

**A5-4 — Asset-class covariance** ([norn#22](https://github.com/rtrimble13/norn/issues/22))
- Labels: `op-forecasts`, `milestone:VM-A5`
- Goal: Ledoit–Wolf and EWMA covariance over the classes present, PSD or refused.
- RV-IDs: RV1, RV13. ADRs: 0003, 0004. Blocked by: A5-2.
- Acceptance:
  - [x] computed over the window in which every present class has data
  - [x] the Ledoit–Wolf shrinkage intensity matches a hand computation on a small example
  - [x] a planted non-PSD input is refused (exit 4), never repaired
  - [x] symmetric to machine precision; packed upper triangle in the artifact
  (0.21.0: `norn.covariance`, Ledoit–Wolf and EWMA over the classes present at each
  origin, with the exclusions and the window of methodology §8.7's A5-4 note;
  `COVARIANCE_V1` holds `cov_min_months`, `cov_ewma_lambda` and `psd_tol`, the section
  `us_cma_v1` will hold; the flat `asset_class_covariance` dataset, monthly, one row per
  packed cell. Wired into a run with `us_cma_v1`, after A5-3)

**A5-5 — Reverse-optimization cross-check and long-horizon volatility** ([norn#23](https://github.com/rtrimble13/norn/issues/23))
- Labels: `op-forecasts`, `milestone:VM-A5`
- Goal: implied returns from stated reference weights beside the CMAs; 3-, 5- and 10-year volatility.
- RV-IDs: RV1, RV13. ADRs: 0003. Blocked by: A5-3, A5-4.
- Acceptance:
  - [x] reference weights are in the configuration and named in every output
  - [x] the implied returns are reported, never substituted for a CMA
  - [x] long-horizon volatility for aggregates and classes at 756, 1,260 and 2,520 sessions, month-end, labelled as a track record without significance claims
  (0.24.0: `ReverseOptimizationConfig` (`ro_delta`, `ro_reference_weights`) and
  `LongVolatilityConfig` (`long_vol_source`, `us_vol_v1@1`'s GJR-skew-t) in `us_cma_v1`'s
  configuration and hash; `norn.cma`'s s²_Y from a served state with the expanding V̄,
  and from the monthly returns for the buckets and cash, its ratio to the covariance's
  diagonal, Π = δ Σ̂_LW w over the classes the matrix holds, and Π beside each CMA's
  A_Y − A_cash with the CMA's own δ, as methodology §8.5's and §8.8's A5-5 notes make
  them exact. `ro_delta` and `ro_reference_weights` were confirmed by the owner on
  2026-12-15. Next: the CMA dataset and `us_cma_v1@1` in a run)

### VM-A6 — Artifacts and runs

Scope: the writer, the manifest (contract v1, vendored), run state, `norn compute`,
`norn backfill` in chunks, `norn run reproduce`, model versions and the series
registry export, and the lifecycle commands. Depends on: VM-A4; fafnir VM-A2 for the
contract. RV-IDs: RV4, RV7. ADRs: [0006](docs/adr/0006-data-in-artifacts-out.md),
[0008](docs/adr/0008-versions-registry-and-lifecycle.md),
[0009](docs/adr/0009-agent-operability.md).

Deliverables: `norn.artifacts` (writer, manifest, registry, `config_hash`, vendored
schemas); `norn.state`; `norn.run`; `norn.reproduce`; `norn.library`; the commands
`compute`, `backfill`, `run reproduce`, `registry export`, `series add`, `series
retire`, `model new`, `model publish`.

Tests: artifact contract (7); reproduction and determinism (8); interface (10),
including the lifecycle refusals.

Exit criteria: a fixture artifact validates against the vendored schema and is
accepted by fafnir's loader (VM-A7's test); `config_hash` reproduces fafnir's example;
a run reproduced from its manifest matches; a chunked backfill equals one run within
tolerance and resumes after interruption; a published version cannot be edited.

#### Drafted issues

**A6-1 — Vendor the contract and the model hash** ([norn#24](https://github.com/rtrimble13/norn/issues/24))
- Labels: `op-forecasts`, `milestone:VM-A6`
- Goal: fafnir's schemas, byte for byte, and one `config_hash`.
- RV-IDs: RV4, RV7. ADRs: 0006, 0008. Blocked by: fafnir VM-A2 released.
- Acceptance:
  - [x] `forecast-manifest.schema.json` and `forecast-registry.schema.json` under `src/norn/artifacts/schema/`, sha256 recorded in `tests/test_registry.py`
  - [x] fafnir's example manifest and registry validate
  - [x] `norn.artifacts.registry.config_hash` reproduces the example model's published hash
  - [x] norn's term structure, cap and blend, and VaR/ES reproduce the expected derived values in the contract's examples, the same values `duk.datasource.forecast_horizons` is held to (fafnir ADR 0044)
  - [x] no other module computes a hash of a model
  (0.11.0: copied from fafnir at d825300, released in v3.28.0; both example models'
  hashes reproduced; the horizons example's EWMA case joins its GARCH cases;
  `validate_manifest` and `validate_registry` refuse a non-conforming file with exit 4)

**A6-2 — The artifact writer and manifest** ([norn#25](https://github.com/rtrimble13/norn/issues/25))
- Labels: `op-forecasts`, `milestone:VM-A6`
- Goal: complete, self-describing artifacts in the contract's layout and encoding.
- RV-IDs: RV4. ADRs: 0006. Blocked by: A6-1, VM-A4.
- Acceptance:
  - [x] the five security datasets by year and the small tables, sorted, with `run_id`
  - [x] zstd 3, dictionary off, BYTE_STREAM_SPLIT on floats; float32 values, float64 state and parameters
  - [x] missing is null, never NaN or zero
  - [x] the manifest's code block names `norn_version`, `norn_git_sha`, `arch_version`; every read's lineage; file checksums and row counts
  - [x] the writer refuses (exit 4) an artifact with `training_end > origin`, a non-finite stored value or a summary that disagrees with the rows
  - [x] bytes per security-date measured on the synthetic year and recorded
  - the golden fixture's expected outputs moved to A6-3 (the owner's decision of 2026-12-10): the artifact's bytes depend on the derived run id and on the run that assembles it, both A6-3's
  (0.12.0: `norn.artifacts.datasets`, `writer`, `manifest` and `assemble`; the layout as
  built, series named by code, is ADR 0006's amendment of 2026-12-10. The security
  datasets' assembly from the engine covers what VM-A4 computes: `security_realized`,
  `security_state`, `security_monthend`, `security_param`; `security_target` is A8's.
  `asset_class_covariance` waits on VM-A5 for its layout)

**A6-3 — Run state, the derived run id and `norn compute`** ([norn#26](https://github.com/rtrimble13/norn/issues/26))
- Labels: `op-forecasts`, `milestone:VM-A6`
- Goal: a run that starts from the previous run's state and names itself from its inputs.
- RV-IDs: RV4, RV9. ADRs: 0006. Blocked by: A6-2.
- Acceptance:
  - [x] state under `--state-dir`, one immutable directory per model version and session, recorded as a `norn_state` input
  - [x] a run without its state refuses (exit 3); state staged and checked before publishing
  - [x] the run id is a uuid5 of the inputs; recomputing gives the same id and bytes
  - [x] a dirty checkout refused unless `--allow-dirty` (research only)
  - [x] `--run-type daily` writes `live`; `backfill` and `research` write `backfilled`
  - [x] the golden fixture's expected outputs (the artifacts) generated by `norn compute` on the fixture and committed for fafnir to copy (moved from A6-2); the expected `duk forecast` reads moved to A6-8
  - [x] the run takes `scripts/time_run.py`'s shape (A4-17): coverage, the realized estimators and the aggregates read by security batch, the walk in worker processes by batch, and the memory each step freed handed back to the system before the next; a run measured under the 2 GB cap
    (measured by `scripts/time_run.py --compute`: 1.40 GB on the nights, 2,027 MiB on a
    year chunk, 1% under the cap; the margin is A6-4's, below)

  (0.14.0: `norn.state`, `norn.run` and `norn compute`, as ADR 0006's amendment of
  2026-12-11 records: the state, the refusals, staging, the run id, `input_dq` with its
  cutoff, counts and limitations. Deployed as fu is, a checkout of the release tag
  installed editable (ADR 0001's amendment of the same date). A production run refused
  at the DQ-flags read until `duk` served it, fafnir#395; read through `duk` since
  0.23.0)

**A6-4 — `norn backfill` in chunks** ([norn#27](https://github.com/rtrimble13/norn/issues/27))
- Labels: `op-forecasts`, `milestone:VM-A6`
- Goal: long ranges in month-end-aligned chunks with a lookback buffer, resumable.
- RV-IDs: RV9, RV16. ADRs: 0005, 0009. Blocked by: A6-3.
- Acceptance:
  - [x] chunk boundaries on month-ends; each chunk reads its lookback buffer
  - [x] an interrupted backfill resumes from its last completed chunk
  - [x] chunked output equals one run within the reproduction tolerance (the tables and
    the states are equal: `tests/test_backfill.py`)
  - [x] peak memory depends on the chunk size, measured at two sizes (a year chunk
    1,272 MiB; quarter chunks 993 to 1,121 MiB)
  - [x] a year chunk keeps at least 20% under the 2 GB cap: A6-3 measured 2,027 MiB, the parent holding every batch's tables and the sorted copy the writer makes (`docs/performance-budgets.md`, A6-3); now 1,272 MiB, 38% under. A year chunk that starts from a state is estimated near 1.4 GB, 32% under, from the quarter chunks; the pilot measures one

  (0.15.0: `norn.run.backfill` and `norn backfill`, as ADR 0005's amendment of
  2026-12-11 records. Measuring it found that a chunk after a backfill's first held
  its starting state whole, and that under the `norn` command each worker imported
  the numerical libraries privately, 104 MiB a worker that the timing script never
  showed; both are fixed, and the default batch is 50 securities
  (`docs/performance-budgets.md`, A6-4))

**A6-5 — `norn run reproduce`** ([norn#28](https://github.com/rtrimble13/norn/issues/28))
- Labels: `op-forecasts`, `milestone:VM-A6`
- Goal: re-run any manifest and prove the match.
- RV-IDs: RV4. ADRs: 0006. Blocked by: A6-3.
- Acceptance:
  - [x] identical flags, counts, codes and identifiers; floats within 1e-9 relative
  - [x] a changed input marker, state or diagnostics configuration is reported by name
  - [x] a mismatch exits 6

  (0.16.0: `norn.reproduce` and `norn run reproduce`, as ADR 0006's amendment of
  2026-12-12 records. A changed input marker, starting state or code is reported by
  name and is not a mismatch by itself, since fafnir's markers move with every load;
  a diagnostics configuration or model hash other than the original's is refused
  before computing (exit 6), because every row would differ for a known reason.
  Nothing is published: the run and its state are made in a scratch directory)

**A6-6 — Model versions and the registry export** ([norn#29](https://github.com/rtrimble13/norn/issues/29))
- Labels: `op-forecasts`, `milestone:VM-A6`
- Goal: `us_vol_v1@1`, `us_ret_v1@1`, `us_cma_v1@1` defined and exported as fafnir reads them.
- RV-IDs: RV7. ADRs: 0008. Blocked by: A6-1.
- Acceptance:
  - [x] the three configurations in `norn.model`, every output-changing number in them
    (`us_vol_v1@1` 0.13.0, `us_cma_v1@1` 0.25.0, `us_ret_v1@1` 0.33.0, each a draft on
    the engine's own configuration)
  - [x] each series a registry row (target, model, method, horizons, level, role)
  - [x] realized estimators registered as model-independent definitions with `definition_version`
  - [x] `norn registry export` validates against the vendored schema
  - [x] a published version whose configuration no longer hashes to its value is refused (exit 3)
  (0.13.0: `norn.model` (model versions, `config_to_dict`, `config_from_dict`,
  `resolve_model`), `norn.library` (the series library, model files, the registry
  file) and `norn registry export`, as ADR 0008's amendment of 2026-12-10 records)

**A6-7 — The lifecycle commands** ([norn#30](https://github.com/rtrimble13/norn/issues/30))
- Labels: `op-forecasts`, `milestone:VM-A6`
- Goal: series and model versions added and retired without a schema change.
- RV-IDs: RV7, RV9. ADRs: 0008, 0009. Blocked by: A6-6.
- Acceptance:
  - [x] `norn series add` writes a definition and a series-only registry file at `research`; the production hash does not move
  - [x] `norn model new --add/--remove/--set` writes a draft and its registry file; the predecessor is byte-for-byte unchanged
  - [x] removing a benchmark that a remaining challenger is scored against is refused
  - [x] `norn model publish` requires `--yes` or `--dry-run`; a published file is never rewritten
  - [x] `norn series retire` refuses a production series without a replacement, allows only `deprecated` with one; `--purge` exits 2 naming `fafnir forecast purge`
  - [x] every writing command has `--dry-run`

  (0.17.0: as ADR 0008's amendment of 2026-12-12 records. A series is one of the
  walk-forward's methods with its own code, horizons and benchmark; a draft holds a
  research series' definition in its configuration, so in its hash, and a version
  with one is not published until the definition is the library's. The walk-forward
  computes each method once in a version, so a second definition of a method replaces
  the first. A draft made from a published version keeps the statuses its series
  reached, since fafnir's sync refuses one moved back)

**A6-8 — The golden fixture's expected `duk forecast` reads** ([norn#67](https://github.com/rtrimble13/norn/issues/67))
- Labels: `op-forecasts`, `milestone:VM-A6`
- Goal: the reads fafnir's CI compares `duk forecast` against, made from norn's expected artifacts.
- RV-IDs: RV4, RV10. ADRs: 0006. Blocked by: A6-3; fafnir VM-A9 (the reads' columns); the derivation on read is scoring's copy (VM-A8).
- Acceptance:
  - [ ] the expected reads written from `tests/fixtures/golden/expected/`, derived horizons, VaR and ES included, by fafnir ADR 0044's rule
  - [ ] the derivation is the one A6-1 holds to the contract's examples, not a second copy
  - [ ] committed beside the artifacts with their checksums, for fafnir to copy
  (moved out of A6-3 on 2026-12-11: the reads' columns are fafnir VM-A9's)

### VM-A8 — Scoring and diagnostics (norn's part)

Scope: realized targets at maturity, the pending rule, the generic and model
evaluation layers, accuracy aggregates, fit diagnostics, thresholds, `norn score` and
`norn diagnose`. fafnir loads the results in its part. Depends on: VM-A5, VM-A6;
fafnir VM-A7 to load. RV-IDs: RV3, RV6. ADRs:
[0003](docs/adr/0003-catalog-benchmarks-and-promotion.md),
[0007](docs/adr/0007-evaluation-and-diagnostics.md).

Deliverables: `norn.evaluation.generic`, `norn.evaluation.model`, `DiagnosticsConfig`
version 1, `norn score`, `norn diagnose`, the evaluation report used for promotion.

Tests: scoring correctness on hand-computed examples (6); no target before maturity
and the pending rule (6); import isolation of the generic layer (10); a planted breach
exits 5.

Exit criteria: every statistic matches its hand-computed example; a target spanning an
unloaded delisting is pending and is scored once the return arrives, with aggregates
recomputed; accuracy rows carry pending and refused counts and never pool live with
backfilled; fafnir loads a fixture score artifact.

#### Drafted issues

**A8-1 — Realized targets, maturity and the pending rule** ([norn#31](https://github.com/rtrimble13/norn/issues/31))
- Labels: `op-forecasts`, `milestone:VM-A8`
- Goal: targets built only after maturity, survivorship-free, with pending and refused counted.
- RV-IDs: RV2, RV3. ADRs: 0003, 0007. Blocked by: A6-3.
- Acceptance:
  - [ ] target for origin t, horizon h built from sessions t+1…t+h only when the as-of is ≥ t+h; earlier refuses (exit 4)
  - [ ] a window with a delisting uses fu's imputed delisting return (the `total_return` on the row fu flags `return_imputed`), with the fu run recorded in the target's lineage; without it the target is `pending`
  - [ ] a fund or ETF that closes gets zero after its last bar; another uncovered security is `refused`, counted by reason
  - [ ] an aggregate with a pending member is pending
  - [ ] a later score run resolves a pending target when the return arrives and recomputes the aggregates it touches (fixture: the second delisting's return added)
- Status: built (0.27.0); norn#31 closed 2026-12-16.

**A8-2 — The generic evaluation layer** ([norn#32](https://github.com/rtrimble13/norn/issues/32))
- Labels: `op-forecasts`, `milestone:VM-A8`
- Goal: one implementation of every forecast test, importing nothing from norn.
- RV-IDs: RV3, RV6. ADRs: 0007. Blocked by: A1-1.
- Acceptance:
  - [ ] QLIKE, MSE, Mincer–Zarnowitz, Diebold–Mariano, Kupiec, Christoffersen (independence and conditional coverage), the methodology's ES backtest, out-of-sample R², Clark–West, Newey–West HAC
  - [ ] each matches a hand-computed example committed with its arithmetic
  - [ ] the HAC lag count has no default; a test that h-session callers pass ≥ h − 1
  - [ ] a test: the module imports nothing else from norn
- Status: built (0.26.0); norn#32 closed 2026-12-16.

**A8-3 — The model evaluation layer and accuracy aggregates** ([norn#33](https://github.com/rtrimble13/norn/issues/33))
- Labels: `op-forecasts`, `milestone:VM-A8`
- Goal: every series scored against its target and its benchmark, aggregated with its denominators.
- RV-IDs: RV3, RV6. ADRs: 0007. Blocked by: A8-1, A8-2.
- Acceptance:
  - [ ] aggregates by series, level, horizon, month, provenance, `input_dq` and fallback
  - [ ] each row: scored, pending and refused counts
  - [ ] live and backfilled never pooled
  - [ ] fit diagnostics: Ljung–Box on z and z², sign bias for GJR, convergence and fallback rates by reason, persistence and κ distributions, refit-to-refit parameter change, HAR coefficient signs, term-structure consistency
  - [ ] fu's one-day risk forecasts scored when the fixture holds a fu run; absent fu runs are reported, not zero
- Status: built (0.28.0, #85; 0.29.0, #86); norn#33 closed 2026-12-21. The last box, fu's risk forecasts, moved to A8-6 (norn#88) by the owner's decision: no fixture holds a fu run yet.

**A8-4 — Thresholds, `norn diagnose` and `norn score`** ([norn#34](https://github.com/rtrimble13/norn/issues/34))
- Labels: `op-forecasts`, `milestone:VM-A8`
- Goal: alerts from exit codes, thresholds outside the model hash.
- RV-IDs: RV6, RV9. ADRs: 0007, 0009. Blocked by: A8-3.
- Acceptance:
  - [x] `DiagnosticsConfig` version 1 recorded as a `norn_diagnostics` input; its hash in the run id, not in the model hash (recorded whole in the manifest's `diagnostics` block, the contract's place for it)
  - [x] `norn diagnose` exits 5 on any breach and lists breaches in JSON; `--diagnostics FILE` re-judges without changing the artifact
  - [x] `norn score` is idempotent for the same as-of
  - [x] first thresholds written, marked for review at G3
- Status: built (0.30.0). Scored: daily-origin variance up to 63 sessions (HAR 1, 5, 21) and one-session VaR. Left for A8-6 (norn#88, since built, 0.34.0 to 0.38.0) and stated as the `scoring_partial` limitation: horizons above 63 and HAR's month-end horizons, ten-day VaR, ES, aggregates, returns and CMAs, regime, size and liquidity slices. Compute runs do not yet store their fit diagnostics; `norn diagnose` derives them from `security_param` without the residual tests.

**A8-5 — The evaluation report for promotion** ([norn#35](https://github.com/rtrimble13/norn/issues/35))
- Labels: `op-forecasts`, `milestone:VM-A8`
- Goal: the evidence a model version is published on, reproducible from stored runs.
- RV-IDs: RV3. ADRs: 0003, 0007. Blocked by: A8-3.
- Acceptance:
  - [x] each challenger against its benchmark per level and horizon: QLIKE, Diebold–Mariano with HAC lags ≥ h − 1, with and without fallback rows, live and backfilled apart
  - [x] the long-horizon and CMA track records, explicitly without significance claims (stated as not scored yet, each horizon named; their scoring is A8-6)
  - [x] names the model version, origins, runs and pending count it rests on
- Status: built (0.31.0). `norn report` recomputes the losses from the runs month by month and tests the whole period: per challenger, horizon, level, slice and provenance, the mean QLIKE′ of each, one-sided DM with ℓ ≥ h − 1, and a verdict at `promote_alpha`. `beats` is §9.8's conditions (1) and (2) only; (3) and (4) need the regime × size slices (A8-6), so the report never states that the rule is met. The report is a directory `<report_id>/` of `report.json` and `report.md`, its id the hash of its content, no wall-clock in it.

**A8-6 — Score the rest** ([norn#88](https://github.com/rtrimble13/norn/issues/88))
- Labels: `op-forecasts`, `milestone:VM-A8`
- Goal: everything a score run and the evaluation report do not cover yet, so that a promotion rests on the whole rule.
- RV-IDs: RV3. ADRs: 0003, 0007. Blocked by: A8-5.
- Acceptance:
  - [x] the regime, size and liquidity slices (§9.7) in the accuracy rows and the report; §9.8's conditions (3) and (4) evaluated, so the report can state which challengers meet the rule (0.34.0)
  - [x] horizons above 63 sessions and HAR's month-end horizons scored from the month-end state, reported without significance claims (§9.6) (0.35.0)
  - [x] the ten-day VaR and ES backtests (0.35.0)
  - [x] aggregates scored, with a pending member's aggregate pending (0.37.0)
  - [x] the returns family (out-of-sample R², Clark–West) (0.36.0) and the CMA track record on rolling month-end vintages, without significance claims (0.37.0)
  - [x] fu's one-day risk forecasts scored when the fixture holds a fu run; absent fu runs are reported, not zero (moved from A8-3, 2026-12-21) (0.38.0)
- Status: built. 0.34.0: `norn.slices`, `norn market-history` and `--market-history`, the promotion rule in the report, and scoring by columns within the 2 GB cap. The nightly step does not pass a market history yet (fafnir), so its rows have no regime slices. 0.35.0: horizons above 63 sessions and HAR's 63, 126 and 252 on month-end origins, as a track record; ten-day VaR; one- and ten-day ES by Acerbi and Székely's Z2. The nightly step gives only the last 64 sessions' months, so it does not score the 126- and 252-session horizons yet (fafnir). 0.36.0: the returns family, `norn.evaluation.returns`: R²_OS, Clark–West, Diebold–Mariano, information coefficients, hit rate, interval coverage and the promotion rule on squared error. 0.37.0: the CMAs and the 3-10-year volatilities of classes and aggregates, `norn.cma_scoring` and `norn.evaluation.track_record`, and the aggregates' variance on daily returns. 0.38.0: `norn.fu_risk`: in a volatility model's report, fu's total one-day variance beside EWMA on the same targets, its specific variance against fu's own specific return, and every security and origin fu has no forecast for counted by reason. The fixture's fu run is synthetic, in the columns of `duk`'s reads; one made by fu itself is still open.

### VM-A11 — Backfill (norn's part)

Scope: the pilot (1–3 years, reviewed at G3), the independent audit (G4), the full
history from 2001 (G5, after VP1). The loads, promotions and host runs are the
operator's, through fafnir's `fafnir-forecasts` skill. Depends on: VM-A8; fafnir VM-A9,
VM-A10; G2; VP1 before the full load. RV-IDs: RV1, RV2, RV3, RV16.

Deliverables: the pilot runs and their report; the audit's findings closed; the chunk
plan and measured full backfill; the first published versions.

Tests: the audit (beyond CI); reproduction of a real pilot run from its manifest (8).

Exit criteria: G3, G4 and G5 passed; the full history from 2001-01-02 loaded; measured
time, memory and bytes against fafnir's sizing report.

#### Drafted issues

**A11-1 — The pilot and its report (G3)** ([norn#36](https://github.com/rtrimble13/norn/issues/36))
- Labels: `op-forecasts`, `milestone:VM-A11`
- Goal: 1–3 years of every Phase A family on the real universe, with the evidence G3 reviews.
- RV-IDs: RV1, RV3, RV16. ADRs: 0003, 0005, 0007. Blocked by: VM-A8, fafnir VM-A9 and VM-A10, G2.
- Acceptance:
  - [ ] the pilot runs as `research`, loaded into fafnir's production database and store (the owner's decision of 2026-12-28, no development database; fafnir designates a research run for no origin, so none is served; rtrimble13/fafnir#369)
  - [ ] accuracy against the benchmarks (A8-5's report), DQ results (SQL and dorq), fallback and pending counts
  - [ ] measured time, memory and bytes against the sizing report
  - [ ] the thresholds of A8-4 reviewed and amended in ADR 0007 if changed

**A11-2 — Close the independent audit (G4)** ([norn#37](https://github.com/rtrimble13/norn/issues/37))
- Labels: `op-forecasts`, `milestone:VM-A11`
- Goal: a reviewer who did not write the code checks walk-forward, point-in-time and scoring against the methodology.
- RV-IDs: RV2, RV3, RV10. ADRs: 0005, 0007. Blocked by: A11-1.
- Acceptance:
  - [ ] each finding recorded in this roadmap with its status
  - [ ] each fix has a test that fails on the audited release
  - [ ] the owner signs off G4

**A11-3 — Publish the first versions on the pilot's evidence** ([norn#38](https://github.com/rtrimble13/norn/issues/38))
- Labels: `op-forecasts`, `milestone:VM-A11`
- Goal: `us_vol_v1`, `us_ret_v1` and `us_cma_v1` published, with each challenger `active` only where it beat its benchmark.
- RV-IDs: RV3, RV7. ADRs: 0003, 0008. Blocked by: A11-2.
- Acceptance:
  - [ ] the evaluation report states, per family, horizon and level, which challengers beat their benchmark
  - [ ] at most one volatility challenger is `active`, one that meets the promotion rule at every horizon tested, by its recorded evaluation; the others stay `candidate`: computed, stored, scored, never the default (ADR 0008's amendment of 2026-12-30)
  - [ ] `us_cma_v1` is published on the owner's recorded review, which names the one series each class serves by default (norn#107, built in 0.40.0): no test makes a CMA `active`
  - [ ] the owner's decision at G3 recorded; it is revisited at G6 on the full history
  - [ ] the three built-in versions published in a release whose pull request the owner merges: status, hash and evidence in `norn.model`; registry files handed to the operator, synced in the order volatility, CMA, returns
  - [ ] an ADR records the evaluation and the decision

**A11-4 — The full backfill (G5)** ([norn#39](https://github.com/rtrimble13/norn/issues/39))
- Labels: `op-forecasts`, `milestone:VM-A11`, `owner:operator`
- Goal: full history from 2001-01-02, in chunks, outside the nightly window and never beside fu's M9 backfill.
- RV-IDs: RV1, RV16. ADRs: 0005, 0006. Blocked by: A11-3, VP1, G5.
- Acceptance:
  - [ ] a chunk plan with expected time per chunk, from A11-1's measurements
  - [ ] every chunk's run id, time, peak memory and bytes recorded
  - [ ] one chunk reproduced from its manifest on the host

### VM-A12 — Skills and runbooks (norn's part)

Scope: the `add-series`, `retire-series` and `promote-model` skills under
`.claude/skills/`, and the runbooks they cite. fafnir writes the `fafnir-forecasts`
skill and the unit. Depends on: VM-A11's pilot. RV-IDs: RV9, RV12. ADR:
[0009](docs/adr/0009-agent-operability.md).

Deliverables: three skills with references; `docs/runbooks/` (adding a series,
retiring a series, a new model version and its promotion, reproducing a run).

Tests: interface tests of the commands the skills call already exist (VM-A6); the
skills are exercised end to end, not unit-tested.

Exit criteria: an agent has added and retired a real series end to end with the
skills, before G6.

#### Drafted issues

**A12-1 — The `add-series` skill and runbook** ([norn#40](https://github.com/rtrimble13/norn/issues/40))
- Labels: `op-forecasts`, `milestone:VM-A12`
- Goal: an agent adds a series from specification to a draft model version, handing host steps to fafnir.
- RV-IDs: RV7, RV12. ADRs: 0008, 0009. Blocked by: A11-1.
- Acceptance:
  - [ ] states what the agent does unasked and what needs the owner, as fu's add-factor does
  - [ ] specification, implementation, the leakage test and a value by hand, research runs, evaluation against the benchmark, ADR, pull request
  - [ ] refusals table: each exit code and message the commands give, and what it means
  - [ ] cites `docs/runbooks/add-series.md`; hands host steps to `fafnir-forecasts`

**A12-2 — The `retire-series` skill and runbook** ([norn#41](https://github.com/rtrimble13/norn/issues/41))
- Labels: `op-forecasts`, `milestone:VM-A12`
- Goal: soft retirement, through a new version when the series is in production.
- RV-IDs: RV7, RV12. ADRs: 0008, 0009. Blocked by: A11-1.
- Acceptance:
  - [ ] the two cases (not in production; in production) with their commands
  - [ ] the purge described only as fafnir's operator command, after the owner confirms
  - [ ] cites `docs/runbooks/retire-series.md`

**A12-3 — The `promote-model` skill and runbooks** ([norn#42](https://github.com/rtrimble13/norn/issues/42))
- Labels: `op-forecasts`, `milestone:VM-A12`
- Goal: a draft version to production, with every gate the owner holds.
- RV-IDs: RV9, RV12. ADRs: 0003, 0008, 0009. Blocked by: A11-3.
- Acceptance:
  - [ ] backfill (owner-approved), evaluation report, `model publish --yes` (owner), then registry sync, load and `fafnir forecast promote` (operator)
  - [ ] never proposes a challenger as `active` without an evaluation report showing it beat its benchmark
  - [ ] cites `docs/runbooks/new-model-version.md` and `docs/runbooks/reproduce-run.md`

**A12-4 — Exercise the skills on a real series** ([norn#43](https://github.com/rtrimble13/norn/issues/43))
- Labels: `op-forecasts`, `milestone:VM-A12`
- Goal: the master's definition of done: a real series added and retired end to end by an agent.
- RV-IDs: RV7, RV12. ADRs: 0008. Blocked by: A12-1, A12-2.
- Acceptance:
  - [ ] a real series added (for example a horizon or an aggregate), evaluated, and retired
  - [ ] every command and hand-off recorded in the pull request
  - [ ] any defect found filed and fixed before G6

### VM-A14 — Phase A handover (norn's part)

Scope: documentation complete, norn's rows of the traceability matrix, G6's evidence.
Depends on: all of Phase A. RV-IDs: RV8, RV11.

Deliverables: the methodology completed; usage guides with runnable examples (CLI,
library, reading diagnostics and accuracy); the artifact contract reference generated
from the vendored schema; this roadmap current; norn's rows of the master's
traceability matrix with evidence.

Exit criteria: every example runs in CI against the fixture; a real run reproduced
from its manifest; measured disk, memory and runtime reported against the sizing
report; G6 signed off.

#### Drafted issues

**A14-1 — Complete the documentation** ([norn#44](https://github.com/rtrimble13/norn/issues/44))
- Labels: `op-forecasts`, `milestone:VM-A14`
- Goal: a reader can use and audit norn without the code.
- RV-IDs: RV8. ADRs: all. Blocked by: A12-4.
- Acceptance:
  - [ ] methodology complete; usage guides with examples that run in CI
  - [ ] the artifact contract reference generated from the vendored schema
  - [ ] every ADR *Accepted*, with amendments for what building changed

**A14-2 — G6 evidence from norn** ([norn#45](https://github.com/rtrimble13/norn/issues/45))
- Labels: `op-forecasts`, `milestone:VM-A14`
- Goal: norn's rows of the traceability matrix, with evidence in each.
- RV-IDs: RV4, RV11, RV16. ADRs: 0006. Blocked by: A11-4.
- Acceptance:
  - [ ] a real historical run reproduced from its manifest on the host, matching
  - [ ] the full-history accuracy report from norn's evaluation layer
  - [ ] measured disk, memory and runtime against the sizing report
  - [ ] every RV row norn delivers has a link to its evidence

## Phase B

Starts when fu's M9 is loaded into production and `duk factor` is released at that
state (VM-B0). **Each milestone writes its own ADR when it starts**, because its design
depends on the factor data as loaded; the issues below are completed with that ADR.
Each Phase B series names the fu model version it reads, and a new fu production
version is a new norn model version for every series that reads it.

### VM-B1 — F(h)

Scope: the horizon term structure of fu's factor covariance, from fu's factor returns
and its one-session covariance. Depends on: VM-B0. RV-IDs: RV1. ADRs: a new norn ADR
at the start; [0003](docs/adr/0003-catalog-benchmarks-and-promotion.md) (covariance
scope).

Deliverables: F(h) for the stored horizons, its storage agreed with fafnir, its
scoring against realized factor covariance.

Tests: closed forms for the term structure (3); PSD on every origin; synthetic
recovery on simulated factor returns (1); the leakage test extended to the factor
reads (4).

Exit criteria: F(h) PSD on every origin or refused; scored against realized factor
covariance; the ADR accepted.

#### Drafted issues

**B1-1 — Decide the F(h) method and its storage**
- Labels: `op-forecasts`, `milestone:VM-B1`
- Goal: an accepted ADR for the term-structure method, the fu version read, and what fafnir stores versus derives.
- RV-IDs: RV1, RV11. ADRs: new; 0003, 0006. Blocked by: VM-B0.
- Acceptance:
  - [ ] the method, its horizons and its scoring decided against fu's loaded data
  - [ ] the storage and derive-on-read split agreed with fafnir's Phase B ADR
  - [ ] the registry rows name the fu model version

**B1-2 — Implement F(h)**
- Labels: `op-forecasts`, `milestone:VM-B1`
- Goal: F(h) on every origin, PSD or refused.
- RV-IDs: RV1. ADRs: B1-1's. Blocked by: B1-1.
- Acceptance:
  - [ ] matches the closed form on a small example
  - [ ] a non-PSD result refused (exit 4), never repaired
  - [ ] synthetic recovery and the leakage test extended to `factor_returns` and `factor_covariance`

### VM-B2 — Specific volatility and the composed security variance

Scope: volatility models (GARCH, HAR or EWMA) on fu's specific returns; the composed
security variance x′F(h)x + s²(h); promotion over Phase A's univariate models only by
beating them (QLIKE, Diebold–Mariano). Depends on: VM-B1. RV-IDs: RV1, RV3. ADRs: a new
norn ADR; [0003](docs/adr/0003-catalog-benchmarks-and-promotion.md),
[0007](docs/adr/0007-evaluation-and-diagnostics.md).

Deliverables: specific-volatility series; the composed variance; the evaluation
report against the univariate models.

Tests: composition worked by hand; synthetic recovery of specific-volatility
parameters; leakage over exposures (an exposure is used only from its date); scoring
on hand-computed examples (6).

Exit criteria: the composed variance scored against EWMA, GARCH and HAR at 1, 21 and 63
sessions on the same securities; primary only where it wins, by the ADR 0003 rule.

#### Drafted issues

**B2-1 — Decide the specific models and the composition**
- Labels: `op-forecasts`, `milestone:VM-B2`
- Goal: an accepted ADR for the specific-return models, exposure timing and coverage gaps.
- RV-IDs: RV1, RV11. ADRs: new; 0003. Blocked by: B1-2.
- Acceptance:
  - [ ] the model for specific returns chosen with evidence from fu's loaded pilot
  - [ ] the rule for securities fu does not cover: they keep the univariate forecast, flagged

**B2-2 — The composed variance and its evaluation**
- Labels: `op-forecasts`, `milestone:VM-B2`
- Goal: x′F(h)x + s²(h) per covered security, and the comparison that decides whether it is primary.
- RV-IDs: RV1, RV3. ADRs: B2-1's; 0003, 0007. Blocked by: B2-1.
- Acceptance:
  - [ ] composition matches a hand example to 1e-12
  - [ ] the evaluation report against the univariate models at 1, 21 and 63 sessions, HAC lags ≥ h − 1
  - [ ] primary only where it beats them; otherwise the univariate model stays primary and the report says so

### VM-B3 — Factor-premia forecasts and factor-implied returns

Scope: forecasts of the factor premia and the security returns they imply, scored
against Phase A's benchmarks (out-of-sample R², Clark–West). Depends on: VM-B0.
RV-IDs: RV1, RV13. ADRs: a new norn ADR;
[0003](docs/adr/0003-catalog-benchmarks-and-promotion.md).

Deliverables: premia forecasts; factor-implied returns at 21, 63, 126 and 252
sessions; their evaluation report.

Tests: hand-computed implied returns; the leakage test over exposures and factor
returns; scoring on hand-computed examples (6).

Exit criteria: scored against the shrunk mean and CAPM-implied benchmarks; `active`
only by beating them.

#### Drafted issues

**B3-1 — Decide the premia method**
- Labels: `op-forecasts`, `milestone:VM-B3`
- Goal: an accepted ADR for premia estimation, shrinkage and horizons, including decay after publication.
- RV-IDs: RV1, RV11. ADRs: new; 0003. Blocked by: VM-B0.
- Acceptance:
  - [ ] the method and its benchmark comparison decided
  - [ ] what is stored and what is derived agreed with fafnir

**B3-2 — Factor-implied returns and their scoring**
- Labels: `op-forecasts`, `milestone:VM-B3`
- Goal: implied returns scored against Phase A's track records.
- RV-IDs: RV1, RV13. ADRs: B3-1's; 0007. Blocked by: B3-1.
- Acceptance:
  - [ ] out-of-sample R² and Clark–West against both benchmarks, HAC lags ≥ h − 1
  - [ ] promoted only by beating them; the report states the result either way

### VM-B5 — ETF look-through (norn's part)

Scope: N-PORT holdings carried as units between filings, look-through exposures and
composed risk for US-equity ETFs, refused below 95% covered weight; returns-based
exposures as the cross-check and the method before 2019. Depends on: VM-B2; fafnir
VM-B4 (N-PORT). RV-IDs: RV1, RV13. ADRs: a new norn ADR (VM-B5's, per the master);
[0004](docs/adr/0004-coverage-universe-aggregates-and-asset-classes.md).

Deliverables: look-through exposures and risk; the returns-based cross-check.

Tests: units drifting with prices on a hand example; the leakage test over holdings
(used only from the filing's acceptance date); the coverage refusal.

Exit criteria: look-through for every eligible US-equity ETF, with the coverage rule
applied and the cross-check reported.

#### Drafted issues

**B5-1 — Decide look-through**
- Labels: `op-forecasts`, `milestone:VM-B5`
- Goal: an accepted ADR for units between filings, the residual for cash, fees and uncovered holdings, and the coverage threshold.
- RV-IDs: RV1, RV11. ADRs: new; 0004. Blocked by: B2-2, fafnir VM-B4.
- Acceptance:
  - [ ] the 95% covered-weight rule and the residual stated
  - [ ] eligibility (US-equity ETFs only) stated, with what is excluded and why

**B5-2 — Look-through exposures and risk**
- Labels: `op-forecasts`, `milestone:VM-B5`
- Goal: ETF risk consistent with fu's covariance where holdings allow it.
- RV-IDs: RV1, RV13. ADRs: B5-1's. Blocked by: B5-1.
- Acceptance:
  - [ ] holdings used only from their acceptance date (leakage test)
  - [ ] below 95% covered weight refused; the ETF keeps its univariate forecast, flagged
  - [ ] returns-based exposures reported beside holdings-based ones, and used alone before 2019

## Phase C

Starts when the macro effort serves its series by vintage. Each milestone is a new
version of the model it changes, with its own ADR, and extends the leakage test to its
new read by vintage.

### VM-C1 — Breakeven and survey inflation in the CMAs

Scope: replace `us_cma_v1`'s fixed inflation assumption with breakeven and survey
inflation, read by vintage through `duk`. Depends on: the macro effort. RV-IDs: RV1.
ADRs: a new norn ADR; [0003](docs/adr/0003-catalog-benchmarks-and-promotion.md),
[0008](docs/adr/0008-versions-registry-and-lifecycle.md).
Deliverables: a new `us_cma_v1` version. Tests: leakage by vintage; a CMA worked by
hand. Exit criteria: the new version's CMA tables name the source and vintage of the
inflation input.

#### Drafted issues

**C1-1 — Read inflation by vintage and decide its use**
- Labels: `op-forecasts`, `milestone:VM-C1`
- Goal: an accepted ADR and a `norn.data` read of breakeven and survey inflation as known at each origin.
- RV-IDs: RV1, RV2. ADRs: new; 0006. Blocked by: the macro effort's release of the series.
- Acceptance:
  - [ ] the read added to `norn.data` and the leakage test
  - [ ] a vintage published after the origin is never used

**C1-2 — A `us_cma_v1` version with inflation from data**
- Labels: `op-forecasts`, `milestone:VM-C1`
- Goal: CMAs whose inflation term is data, not an assumption.
- RV-IDs: RV1. ADRs: C1-1's; 0008. Blocked by: C1-1.
- Acceptance:
  - [ ] a new version through `norn model new`; the predecessor unchanged
  - [ ] every CMA table states the source and vintage

### VM-C2 — VIX as benchmark and HAR regressor

Scope: VIX as a benchmark for the market's volatility and a regressor in its HAR
model. Depends on: the macro effort. RV-IDs: RV1, RV3. ADRs: a new norn ADR;
[0003](docs/adr/0003-catalog-benchmarks-and-promotion.md).
Deliverables: a new `us_vol_v1` version. Tests: leakage by vintage; HAR-X recovery on
simulated data. Exit criteria: the market's HAR-X scored against EWMA and VIX.

#### Drafted issues

**C2-1 — Read VIX and decide its roles**
- Labels: `op-forecasts`, `milestone:VM-C2`
- Goal: an accepted ADR for VIX as benchmark and regressor, and its read.
- RV-IDs: RV1, RV2. ADRs: new; 0003. Blocked by: the macro effort's release of VIX.
- Acceptance:
  - [ ] the read added to `norn.data` and the leakage test
  - [ ] the variance-scale conversion of VIX stated in the methodology

**C2-2 — HAR-X for the market**
- Labels: `op-forecasts`, `milestone:VM-C2`
- Goal: a market HAR with VIX, promoted only by beating EWMA.
- RV-IDs: RV1, RV3. ADRs: C2-1's; 0003, 0007. Blocked by: C2-1.
- Acceptance:
  - [ ] synthetic recovery of HAR-X coefficients
  - [ ] scored against EWMA and VIX; active only by beating EWMA

### VM-C3 — Real-growth inputs

Scope: replace `us_cma_v1`'s fixed real-growth assumption with real-growth inputs,
read by vintage. Depends on: the macro effort. RV-IDs: RV1. ADRs: a new norn ADR;
[0008](docs/adr/0008-versions-registry-and-lifecycle.md).
Deliverables: a new `us_cma_v1` version. Tests: leakage by vintage; a building block
worked by hand. Exit criteria: the equity building blocks name the source and vintage
of their growth input.

#### Drafted issues

**C3-1 — Read real growth by vintage**
- Labels: `op-forecasts`, `milestone:VM-C3`
- Goal: an accepted ADR and a `norn.data` read of real-growth series as known at each origin.
- RV-IDs: RV1, RV2. ADRs: new; 0006. Blocked by: the macro effort's release of the series.
- Acceptance:
  - [ ] the read added to `norn.data` and the leakage test

**C3-2 — A `us_cma_v1` version with real growth from data**
- Labels: `op-forecasts`, `milestone:VM-C3`
- Goal: equity building blocks whose growth term is data.
- RV-IDs: RV1. ADRs: C3-1's; 0008. Blocked by: C3-1.
- Acceptance:
  - [ ] a new version through `norn model new`; the predecessor unchanged
  - [ ] every CMA table states the source and vintage

## Later

Not in this project; each would be its own ADR and, where it changes outputs, its own
model version: EGARCH; forecast combinations; filtered historical simulation; Nyblom
stability tests; DCC for asset classes; variance targeting; extraction of
`norn.evaluation.generic` into its own package when a second consumer exists.
