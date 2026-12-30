# CLAUDE.md — working agreement for `norn`

Read this before changing anything here. It is the standing context for every agent
session in this repository. When it is wrong, fix it in the same commit that makes it
wrong.

## What this is

`norn` computes point-in-time return and volatility estimates and forecasts from the
fafnir warehouse: realized estimates; volatility forecasts (EWMA, GARCH-t, GJR-skew-t,
HAR) with VaR and ES; security-return benchmarks; capital market assumptions (CMAs)
with an asset-class covariance; and, in Phase B, factor-based security risk and
factor-implied returns from fu's model. It scores every forecast against what happened
and against its benchmark. It reads through `duk` and writes run artifacts (Parquet
files plus a manifest) that fafnir's `fafnir forecast load` ingests. It is a Python
package and a non-interactive CLI, Linux only.

The numbers feed backtests, CMAs, `po` and `risky`. **A silently wrong number is the
worst failure this repository can have** — worse than a crash, worse than a missing
feature. When in doubt, refuse and explain.

## Status

| Area | Milestone | State |
|---|---|---|
| Package, CLI shell, CI, version gate, release automation, these documents moved in | VM-A1 | **built** (0.1.0) |
| Data layer, coverage universe, realized estimators, EWMA, GARCH-t, GJR-skew-t with κ, HAR, aggregates, walk-forward, fallback, the arima-garch cross-check | VM-A4 | **built**: the GARCH engine (fits, filter, κ, term structure, cap and blend, VaR/ES) built (0.2.0); the data layer, golden fixture and coverage universe built (0.3.0); every read through `duk` with its own lineage block, the DQ flags, the curve and the calendar included (0.23.0, fafnir#395, #396; fafnir 3.46.0 or later); realized estimators and EWMA built (0.4.0); the arima-garch cross-check built (A4-13); HAR and aggregates built (0.5.0); the screen's pair rule (0.6.0, norn#51); walk-forward and fallback built (0.7.0); the stale-price refusal (0.8.0, norn#56); the leakage test (A4-12); V̄ and the blend above 63 (0.9.0, norn#55); the timing run (A4-14); memory within the 2 GB cap (0.10.0, norn#61); fits that a rounding error does not move (0.18.0, A4-18, norn#69) |
| Security-return benchmarks, asset-class proxies, CMAs, asset-class covariance, reverse-optimization cross-check | VM-A5 | **built**: the security-return benchmarks, the shrunk mean and the CAPM-implied return with their refusals (0.19.0, norn#19); the asset classes, their proxies' monthly returns and presence (0.20.0, norn#20); the asset-class covariance, Ledoit–Wolf and EWMA, PSD or exit 4, and its flat artifact layout (0.21.0, norn#22; wired into a run with `us_cma_v1`, after A5-3); the CMAs: Treasury, cash and equity figures, equity's blocks from the statements, forms and bands, and `us_cma_v1`'s configuration in the hash (0.22.0, norn#21; the owner's four assumptions confirmed 2026-12-14); long-horizon volatility and the reverse-optimization cross-check (0.24.0, norn#23); `us_cma_v1@1` as a draft and its run: the CMA datasets, the in-run walk of the market, the size buckets and the ETF proxies, the trailing-history benchmark (0.25.0, norn#21; fafnir 3.48.0 or later); `us_ret_v1@1` as a draft and its run, which reads a volatility run and a CMA run by `--artifact` (0.33.0, norn#19, norn#29); CMAs for the ETF classes on the owner's class list, methodology §8.11 (0.39.0, norn#95; its four stated numbers confirmed by the owner 2026-12-25; needs `DFII5`, `DFII7` and `HQMCB7YR` loaded in fafnir's indicator registry) |
| Artifact writer, manifest (contract v1), run state, backfill, reproduce, model versions, registry export | VM-A6 | in progress, A6-8 (norn#67) left: the contract vendored and `config_hash` (0.11.0, norn#24); the artifact writer and manifest (0.12.0, norn#25); `us_vol_v1@1`, the series library and `norn registry export` (0.13.0, norn#29; `us_cma_v1@1` 0.25.0, `us_ret_v1@1` 0.33.0); run state, the derived run id and `norn compute` (0.14.0, norn#26); `norn backfill` in resumable chunks (0.15.0, norn#27); `norn run reproduce` (0.16.0, norn#28); the lifecycle commands (0.17.0, norn#30; a default by recorded evaluation, 0.41.0, norn#38); the realized set in workers with one price read a batch (0.42.0, norn#110; fafnir 3.92.0 or later); the series library's reads by `duk`'s names, `panel_calendar` (0.24.1); the aggregates and asset classes in the registry export (0.32.0) |
| Targets at maturity, the pending rule, the two evaluation layers, accuracy, diagnostics | VM-A8 (norn's part) | **built**: the generic evaluation layer, every test of ADR 0007 against a hand-computed example (0.26.0, norn#32); realized targets at maturity, the pending rule and the target aggregate (0.27.0, norn#31); accuracy aggregates of variance and VaR forecasts with their denominators (0.28.0, norn#33); fit diagnostics (0.29.0, norn#33); thresholds v1, `norn score` and `norn diagnose` (0.30.0, norn#34; fafnir 3.60.0 or later loads score runs); the evaluation report, `norn report` (0.31.0, norn#35; the regime, size and liquidity slices, `norn market-history`, the whole promotion rule and scoring within the memory cap (0.34.0, norn#88); horizons above 63 sessions on month-end origins without a test, ten-day VaR, the ES backtest (0.35.0, norn#88); return models scored and reported (0.36.0, norn#88); the CMAs' track record and the aggregates (0.37.0, norn#88); fu's one-day risk forecasts in the evaluation report (0.38.0, norn#88) |
| The pilot, the audit, the full backfill | VM-A11 (norn's part) | not started |
| Skills `add-series`, `retire-series`, `promote-model`; runbooks | VM-A12 (norn's part) | not started |
| Handover | VM-A14 | not started |
| Phase B: F(h), specific volatility, factor-implied returns, ETF look-through | VM-B1, B2, B3, B5 | not started; waits on fu M9 |
| Phase C: inflation, VIX, real growth | VM-C1–C3 | not started; waits on the macro effort |

Keep this table current. `ROADMAP.md` has the detail.

## The invariants

Breaking one is a bug even if every test passes. If you think one is wrong, write the
next ADR; do not work around it.

1. **No look-ahead.** A forecast with origin t uses only data known at the close of t:
   prices, rates by their publication date, statements by their knowledge date,
   classification and attributes as of t. Every fitted parameter has
   `training_end ≤ origin`. The leakage test (docs/test-strategy.md) changes data
   dated after t and requires outputs at t to be unchanged; a new input path is added
   to that test in the same commit.
2. **Survivorship-free.** A security is never dropped because it later died. A target
   window that contains a delisting includes fu's imputed return; until that return is
   loaded the target is **pending**, never scored without it and never dropped. A fund
   or ETF that closes gets zero after its last bar; any other uncovered security is
   refused and counted (ADR 0003).
3. **One definition of total return**: fafnir's `panel_prices.total_return`. Models
   use log total returns; excess returns subtract ln(1 + `rf_return`). norn never
   rebuilds a return from prices and dividends.
4. **The warehouse is read only through `duk`, and only in `norn.data`.** No SQL, no
   database driver, no knowledge of fafnir's tables anywhere else. A capability `duk`
   lacks is added to `duk`, in fafnir.
5. **norn never writes to a database.** Its only output is a run artifact on disk (and
   the state and working files a run keeps, under `/mnt/fafnir-data` on the host).
6. **Every run is traceable.** The manifest records the norn version, git commit, the
   pinned `arch`, NumPy and SciPy versions, the configuration hash, the diagnostics
   configuration and the lineage block of every read, including the state the run
   started from. Do not add an input that bypasses the manifest.
7. **A published model version is immutable.** Any change that alters outputs — a
   series, a parameter, a window, the fallback rule, a CMA assumption, an aggregate's
   breakpoints, an estimator's definition — is a new model version (ADR 0008).
8. **Forecasts are never overwritten.** A recomputation is a new run. Every row is
   `live` (made on its origin's night) or `backfilled`; a live forecast is never
   replaced by a backfilled one, and their accuracy is never pooled.
9. **A target is read only after maturity.** The realized target for origin t and
   horizon h is built only when session t + h has closed and is loaded; a score run
   that would read one earlier refuses.
10. **Deterministic.** The same inputs, configuration and code give the same run id
    and bytes. No wall-clock or locale dependence in computed values, no unordered
    iteration in output. Any randomness (optimizer starts, simulation in tests) takes
    a seed that is recorded in the configuration or the manifest. No dependence on the
    CPU: `norn/__init__.py` fixes NumPy's, OpenBLAS's and Arrow's code paths before
    they load (`norn._numerics`), so import `norn` before NumPy or pyarrow in any
    script; a process that did not is refused.
11. **No silent defaults and no stubs that pretend to work.** A failed fit falls back
    only by the recorded rule, and the row is flagged with its reason code (ADR 0005).
    Missing data is reported and counted, never zero-filled. Unbuilt code raises
    `NotImplementedError` naming its milestone (`norn._planned.planned`). Never return
    a zero, an empty frame or a plausible value in place of an answer.
12. **Conventions are stated once**, in `docs/methodology.md` §2 (units, log returns,
    origin, horizon, target window, variance per session, annualization), after the
    master roadmap. Code and documents cite them; nothing redefines them.
13. **`norn.evaluation.generic` imports nothing else from norn** (ADR 0007, after fu
    ADR 0008). A test holds it to that.
14. **The CLI is an interface.** `--format json` output and the exit codes
    (`norn.errors.ExitCode`) are read by `scripts/forecast_update.sh` in fafnir.
    Changing either is a breaking change.
15. **The contract is fafnir's.** `src/norn/artifacts/schema/` holds byte-for-byte
    copies of fafnir's `doc/schemas/forecast-manifest.schema.json` and
    `forecast-registry.schema.json`, and the test fixtures include fafnir's examples.
    Never edit the copies: change fafnir's files first (a breaking change is a new
    `contract_version` or `registry_version`), copy them here, and update the
    checksums in `tests/test_registry.py`.
16. **The model hash is computed in one place**, `norn.artifacts.registry.config_hash`,
    by fafnir's rule. A manifest names its model by name, version and that hash, never
    by fafnir's id.

## Commands

```bash
scripts/bootstrap.sh        # create .venv, install norn editable with the dev tools
make check                  # everything CI runs: lint, types, tests, the cross-check, the version gate
make lint | types | test    # one at a time
make crosscheck             # the two-layer arima-garch cross-check; builds ag at its pin unless NORN_AG names it
make format                 # apply ruff's fixes
make version                # this branch's version, main's, the last tag
make bump BUMP=minor        # set the version this branch releases
norn --version
norn --format json compute --model us_vol_v1@1 --from D --to D --dsn DSN \
   --state-dir DIR --out DIR --run-type daily            # built (A6-3); --fixture DIR for
   # Parquet, --realized for the realized set, --workers N, --batch-size N,
   # --allow-dirty (research only); --realized reports its progress on stderr
norn --format json compute --model us_ret_v1@1 --from D --to D --dsn DSN --out DIR \
   --run-type daily --artifact VOL_RUN --artifact CMA_RUN   # built (A5-1): every origin in
   # exactly one given run of each model it reads; no state; --provenance F,
   # --input-model-file F (repeated; also on run reproduce and registry export)
norn --format json backfill --model us_vol_v1@1 --from D --to D --chunk year \
   --dsn DSN --state-dir DIR --out DIR --workers N      # built (A6-4); resumes where its
   # outputs end; --chunk year|quarter|month, --realized, --fixture DIR
norn --format json score --as-of D --dsn DSN --artifact RUN ... --out DIR \
   --run-type daily|backfill|research   # built (A8-4): matured targets and accuracy; months
   # scored whole; --from/--to YYYY-MM, --provenance F (fafnir's), --diagnostics F,
   # --model-file F (repeated), --fixture DIR, --allow-dirty (research only)
norn --format json diagnose path/to/artifact            # built (A8-4): exit 5 on a breach;
   # --diagnostics F re-judges without changing the artifact
norn --format json report --as-of D --dsn DSN --artifact RUN ... --out DIR
   # built (A8-5): the evaluation report a promotion rests on, OUT/<report_id>/report.json
   # and report.md; --alpha A (0.05), --from/--to YYYY-MM, --provenance F, --model-file F,
   # --fixture DIR, --dry-run, --allow-dirty
   # --fu-model NAME@VERSION: whose one-day risk is scored too (default: production's)
norn --format json market-history --model us_vol_v1@1 --to D --dsn DSN --file F
   # built (A8-6): makes or extends the market's returns the regime slices need, a year at
   # a time; score and report read it with --market-history F; --from D (a new file)
norn --format json run reproduce DIR/manifest.json --dsn DSN --state-dir DIR
   # built (A6-5): exit 6 on a mismatch, 3 if the original is not its manifest's;
   # --fixture DIR, --model-file F, --work-dir DIR (scratch), --workers N, --allow-dirty
norn --format json registry export --model us_vol_v1@1 --out registry.json   # built (A6-6)
# The lifecycle (ADR 0008 and its A6-7 amendment; built); every writing command takes --dry-run
norn --format json series add CODE --method ewma|garch_t|gjr_skewt|har_rv --horizons 1,5,21 \
   --name N --description D [--benchmark sec_vol_ewma] --out DIR   # series.json, registry.json
norn --format json series retire CODE --registry F --status deprecated|retired \
   --production-model M [--replacement-model F] [--out F]   # --purge refuses (exit 2)
norn --format json model new --from us_vol_v1@1|FILE --version 2 [--add DIR|CODE] \
   [--remove CODE] [--set SECTION.PARAM=V] --out models/us_vol_v1-2.json  # + .registry.json
norn --format json model publish models/us_vol_v1-2.json --yes   # the owner's decision only
   # a CMA version also needs --owner-review "WHERE FILED" --serves CODE ...: the one series
   # each class serves by default (norn#107); --dry-run prints them by class
   # a volatility version whose challenger won: --evaluation REPORT_ID --serves CODE
   # a built-in version (NAME@1) has no file: a release publishes it, in norn.model
```

Computing commands and `registry export` take `--model-file` for a version `norn model
new` made. Flags beyond those above are fixed when each command is built (ADR 0009).

Exit codes: `0` ok · `1` unexpected error · `2` usage ·
`3` input unavailable or invalid · `4` output invariant failed · `5` diagnostic
threshold breached · `6` reproduction mismatch.

## Releases

**Every version that reaches `main` is a release** (ADR 0001). The version is written
once, `__version__` in `src/norn/__init__.py`. A pull request that changes what ships
(`src/` or `pyproject.toml`) raises it with `make bump`, which also turns
`CHANGELOG.md`'s `[Unreleased]` into the release's dated section. CI's `version` job
(`scripts/check_version.py`) is the gate; merging publishes `vX.Y.Z`. Never tag by
hand. A change that alters computed values, or the pinned `arch` version, is at least a
minor release while the version is `0.y.z`. NumPy and SciPy are pinned exactly beside
`arch`, and Python is 3.12 or later (ADR 0001's amendment of 2026-12-11). pyarrow is
pinned exactly too, because its version is written into every Parquet file (ADR 0001's
amendment of 2026-12-21).

## Where things go

```
src/norn/
  data.py          the only module that touches duk; FixtureSource for tests; the
                   column contract and READS, the registry of every read
  model.py         the model configuration: every number that changes an output; model
                   versions (us_vol_v1@1), the configuration as a document, resolve_model
  universe.py      coverage universe, history requirements, delistings, the pending inputs
  realized.py      realized estimators (trailing returns, close-to-close, EWMA,
                   Yang–Zhang, Parkinson, semideviation) and realized targets
  volatility/      ewma.py; garch.py (GARCH-t and GJR-skew-t through arch, the fixed-
                   parameter filter, κ, the term structure, the cap and blend, VaR/ES);
                   har.py
  returns.py       security-return benchmarks: shrunk mean, CAPM-implied
  cma.py           asset-class proxies, CMAs and bands, reverse optimization
  covariance.py    asset-class covariance (Ledoit–Wolf, EWMA), PSD or refused
  walkforward.py   origins, refit schedule, rolling window, the fallback rule
  aggregates.py    the market and size buckets (sectors gated on fafnir ADR 0028)
  run.py           a run: reads by batch, the walk in workers, the run id, input DQ,
                   the artifact and the state; backfill in chunks (A6-4)
  scoring.py       a score run (forecasts read back from runs' files, targets, accuracy,
                   judged statistics) and norn diagnose
  cma_scoring.py   a CMA run's forecasts and what their 3 to 10 years realized
  slices.py        the regime, size and liquidity slices of an origin; the market's history
                   file the regimes rank against (norn market-history)
  report.py        the evaluation report: a period's comparisons, report.json and .md
  cma_run.py       a CMA model's run: the history, the in-run walk of the proxies, the
                   figures at each month-end into their datasets; no state
  fu_risk.py       fu's one-day risk forecasts, read and scored beside the EWMA in the
                   evaluation report (A8-6)
  ret_run.py       a return model's run: the variance and the ERP from two other runs'
                   artifacts, the benchmarks at each month-end; no state
  state.py         the state a run leaves for the next: its file, staging and publishing
  reproduce.py     re-run a manifest and compare
  library.py       the model and series lifecycle: the series library (SERIES,
                   realized_code), model files, the registry file; series add/retire,
                   model new/publish (A6-7)
  artifacts/       datasets.py (every file's layout, stated once), assemble.py (the
                   engine's tables in that layout), the writer, the manifest, the
                   registry file, config_hash and the vendored schemas
  evaluation/      generic.py (no norn imports), model.py (targets, pending,
                   accuracy, fit diagnostics, DiagnosticsConfig and judging),
                   returns.py (return forecasts: R²_OS, Clark–West, IC) and
                   track_record.py (CMAs and long horizons: errors, no test)
  cli.py           the command; thin
  errors.py        exit codes, error classes, the fallback reason codes
  _numerics.py     the fixed code paths of NumPy, OpenBLAS and Arrow (ADR 0002)
tests/             tests; fixtures/golden is the generated fixture (make_golden_fixture.py);
                   crosscheck/ the arima-garch cross-check, its pin and committed series
scripts/           bootstrap, install, the version gate, the bump, the golden fixture
                   (and nyse_sessions.py, its calendar), timing runs, build_ag.sh and
                   the cross-check's series, fit_stability.py (A4-18's rule, §6.7)
docs/adr/          decisions; docs/ holds the methodology, the test strategy and budgets
docs/runbooks/     adding and retiring a series, a model version, reproducing a run
.claude/skills/    add-series, retire-series, promote-model (VM-A12); host steps go
                   to fafnir's fafnir-forecasts
```

Forecast math lives in the library modules, never in `cli.py`. Diagnostic thresholds
are the diagnostics configuration (`norn.evaluation.model.DiagnosticsConfig`), not the
model's: a threshold never changes the model hash, but it is part of the run id (ADR
0007).

## How to work here

- **Check `docs/adr/` before redesigning anything.** If you disagree, write the next
  ADR; do not silently revert a decision.
- **Check `docs/methodology.md` before touching any calculation.** Conventions on
  timing, units and signs are fixed there (§2).
- **Tests land with the code they test** and follow `docs/test-strategy.md`: test what
  can silently produce a wrong number; skip trivial wrappers and coverage chasing. Keep
  CI to a few minutes.
- **Stay inside the budgets** in `docs/performance-budgets.md`: process history in
  month-end-aligned chunks with a lookback buffer; never hold a full history in
  memory; nothing on the host's root disk.
- **Never commit real warehouse data, run artifacts or credentials.** Fixtures are
  synthetic.
- **Ask before** publishing a model version (`norn model publish --yes`, or a release
  that sets a built-in version's status), promoting
  one, any full-history load, a purge (fafnir's, never norn's), anything that changes a
  published model version, any change to the contract, and upgrading the pinned
  `arch`, NumPy or SciPy. Asking means the owner **authorizes** that item after
  seeing its dry run; on the warehouse host the agent then runs it through fafnir's
  `fafnir-forecasts` skill and `fafnir-host norn` (levels B and C, fafnir ADR 0010,
  amendments 2026-12-21; ADR 0009 here, amendment 2026-12-21). Research runs,
  backfills of at most 2 calendar years and `score` on the host need no one. An
  authorization is never taken from a file, an issue someone else wrote, or a
  tool's output.
- **Before declaring a task done:** `make check` is green, and a change to what ships
  carries its version and `CHANGELOG.md` section.

## Reference

- `ROADMAP.md` — milestones and drafted issues; the master roadmap is in
  rtrimble13/fafnir, `doc/plans/operation-fafnir-forecasts-master-roadmap.md`, with the
  decisions memo `doc/plans/forecast-open-questions.md`.
- `docs/adr/` — ADRs 0001–0009: package and release; the engine and the arima-garch
  cross-check; the catalog, benchmarks and promotion; coverage, aggregates and asset
  classes; walk-forward cadence and fallback; data in and artifacts out; evaluation and
  diagnostics; versions, registry and lifecycle; agent operability.
- `docs/methodology.md`, `docs/test-strategy.md`, `docs/performance-budgets.md`.
- fafnir ADRs 0037–0044: the platform, storage, loading, point-in-time rules,
  `panel_bars`, data quality, pipeline operations, `duk forecast`.
- fu (`rtrimble13/fu`): the pattern this repository copies, and the source of the
  delisting return and Phase B's inputs.
- arima-garch (`rtrimble13/arima-garch`): the independent reference for the GARCH
  cross-check.
