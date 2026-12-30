# ADR 0006: Data comes in through duk; results go out as run artifacts

- Status: Accepted (G1, 2026-12-06)
- Status note (2026-12-14, fafnir#395, #396): every read norn makes is now a `duk` read
  with its own lineage block. norn 0.23.0 reads the DQ flags (`panel_dq_flags`), the
  curve as known at a date (`panel_treasury_rates`) and the calendar (`panel_calendar`)
  through `duk`, and needs fafnir 3.46.0 or later.
- Status note (2026-12-15, norn#21, fafnir 3.48.0): a CMA model's run writes `cma` in
  migration 0068's shape and the new `cma_implied` dataset, which the manifest schema
  lists from fafnir 3.48.0 (vendored); it keeps no state, every run reading the
  history from its configuration's `history_start` (methodology §8.10).
- Status note (2026-12-30, norn#110): the realized set reads prices without the market
  capitalization (`panel_prices(market_cap=False)`), so norn needs fafnir 3.92.0 or later.
- Date: 2026-12-06
- Decided at: G0, 2026-12-06 (memo Q3 option 1, Q5 encoding, Q11 (a))
- Related: [ADR 0005](0005-walk-forward-cadence-and-fallback.md),
  [ADR 0007](0007-evaluation-and-diagnostics.md),
  [ADR 0008](0008-versions-registry-and-lifecycle.md); fu ADR 0006 (the pattern);
  fafnir ADR 0009 (`mart` is the read seam), ADR 0025 (bulk panel reads), ADR 0038
  (forecast storage and encoding), ADR 0039 (forecast outputs load from run
  artifacts), ADR 0040 (point-in-time rules), ADR 0041 (`panel_bars`), ADR 0044 (`duk
  forecast` reads)
- RV-IDs: RV2, RV4, RV5, RV15, RV17

## Context

norn needs universe-wide point-in-time panels and must hand back large results:
about 78.6 M security-dates over 1999–2026 at the upper bound (memo Q5, S4). The
factor platform settled both directions for fu (fu ADR 0006; fafnir ADRs 0025, 0026):
reads through `duk`'s bulk panels with a lineage block, and results as a run
artifact that fafnir's loader validates, stages and promotes. The memo's Q3 chose the
same shape for forecasts, with a store of its own, a loader of its own and a
contract of its own, so that nothing the factor platform's M9 depends on changes.

S4 measured the layout on 500 securities over 2024 with real fits: a lean set of
daily values plus month-end rows and parameters is 84 bytes per security-date with
dictionary encoding off and BYTE_STREAM_SPLIT on float columns, against 142 with fu's
writer defaults; zstd level 9 gains nothing over level 3.

## Decision

### Reading

1. **norn reads the warehouse only through `duk`, and only in `norn.data`.** No SQL,
   no database driver, no knowledge of fafnir's tables. A capability `duk` lacks is
   added to `duk`, in fafnir. A test holds that only `norn.data` imports `duk`.
2. **The reads**, each returning a lineage block that norn copies into the manifest:

   | Read | Used for | Phase |
   |---|---|---|
   | `panel_prices` | total return (the one definition), raw and adjusted close, volume, market cap | A |
   | `panel_bars` (fafnir ADR 0041) | adjusted OHLC for Yang–Zhang, Parkinson and HAR's realized measure | A |
   | `panel_universe` | listing and delisting dates and reasons, instrument type | A |
   | `panel_attribute_snapshots` | instrument attributes point in time, from their first snapshot | A |
   | `panel_rates` | `rf_return` per session (`mart.fn_risk_free`) | A |
   | the XNYS calendar | sessions, month-ends, horizon windows | A |
   | `treasury_rates` (`duk yc`), as of each origin | the curve for the Treasury CMAs and duration buckets | A |
   | `panel_statements` | aggregate building blocks for the equity CMA | A |
   | the open error-level DQ flags on bars in a fit window or at the origin (fafnir ADR 0042 §1; the `duk` read fixed at VM-A4, added to `duk` if none serves them in bulk) | `input_dq` and the flag ids in lineage | A |
   | `factor_specific` (`duk factor specific`) | fu's imputed delisting return (the `total_return` on rows flagged `return_imputed`) for targets spanning a delisting, with the fu run it came from; fu's specific risk for scoring | A |
   | `panel_classification` | sector aggregates, once fafnir ADR 0028's history is loaded | A, gated |
   | `factor_models`, `factor_exposures`, `factor_covariance`, `factor_returns` | F(h), specific models, composed variance, factor premia | B |

   Production runs use `duk` over a database connection on the host; the HTTP API's
   limits suit research pulls only. `norn.data.DukSource` checks the fafnir version
   and refuses an older one; `norn.data.FixtureSource` serves the same tables from
   Parquet for every test.

### Writing

3. **norn writes files, never a database**, and holds no write credentials. A run
   writes a run artifact: a directory of Parquet files plus one `manifest.json`.
4. **Security-level datasets, partitioned by year**, sorted by `security_id`, then
   date. Model-independent datasets are `<dataset>/year=YYYY/`; model-dependent ones
   are `<dataset>/model=<name>.<version>/year=YYYY/`, norn's own token as fu's is
   (fafnir's loader resolves the model from the manifest and stores the files under
   its own id, fafnir ADR 0038 §2):

   | Dataset | One row per | Holds |
   |---|---|---|
   | `security_realized` | security, session | the realized estimates; model-independent |
   | `security_state` | security, session, model series | next-session variance; HAR's 5- and 21-session values; `input_dq`, the fallback flag, `fallback_reason` |
   | `security_param` | security, refit date, model series | parameters, κ, the standardized distribution's quantile and ES constants at 95% and 99%, log-likelihood, observations, `training_start`, `training_end`, `converged`, `fallback_reason`, and the blend's state (its shrunk long-run variance, set at each refit) (log-likelihood under `arch`'s definition) |
   | `security_monthend` | security, month-end origin, series, horizon | stored horizons: blended long-run variances, the long horizons, return forecasts with predictive standard deviation |
   | `security_target` | security, origin, horizon | the realized log return and variance at maturity, `matured_on`, `pending` with `pending_reason` (`delisting_return_not_loaded`, `member_pending`), the delisting return's source |

5. **Small tables**, one Parquet file each, for loading into Postgres: aggregate and
   asset-class realized estimates, state, parameters, month-end horizons and targets;
   the CMAs and their bands; the asset-class covariance (packed upper triangle);
   accuracy aggregates; diagnostics; and run counts (fallbacks, pending, refusals by
   reason). Every row carries `run_id`.
6. **Encoding, per fafnir ADR 0038.** zstd level 3; dictionary encoding off and
   BYTE_STREAM_SPLIT on float columns; float32 for panel values; **float64 for
   parameters and for the state from which horizons are derived**. Missing is null,
   never NaN and never zero.
7. **The exact columns are the contract's.** The table above is norn's proposal;
   fafnir's `doc/schemas/forecast-manifest.schema.json` and the file schemas of fafnir
   ADR 0039 govern where they differ.

### The manifest

8. **The manifest carries** `contract_version` (1); `run_id`; `run_type` (`daily`,
   `backfill`, `research`) and `provenance` (`live` or `backfilled`); the model's
   name, version and `config_hash`; the date range and origins; the code block
   (`norn_version`, `norn_git_sha`, `arch_version`, and the NumPy and SciPy versions);
   the diagnostics configuration and its hash; every read's lineage block, including
   the `norn_state` input a run started from; for every file its path, schema, row
   count and sha256; the summary counts; the limitations that apply; start and end
   times; and the host.
9. **The run id is derived**, a uuid5 of everything that determines the output: the
   model hash, name and version, the run type and dates, the code block, the starting
   state, the diagnostics configuration's hash and every read's lineage apart from
   the time it was read. Same inputs, same id, same bytes.
10. **Provenance.** `--run-type daily` writes `live`; `backfill` and `research` write
    `backfilled`. Whether a late daily run still counts as live is fafnir ADR 0040's
    rule, applied by the loader from the manifest's times, never by norn's clock.
11. **The contract is fafnir's.** norn vendors `forecast-manifest.schema.json` and
    `forecast-registry.schema.json` byte for byte under `src/norn/artifacts/schema/`,
    with fafnir's examples as test fixtures, and never edits them. A test records each
    copy's sha256. A change is made in fafnir first, under a new `contract_version` or
    `registry_version`, then copied.
12. **Run state.** A run that does not start at a model's first origin starts from the
    state the previous run stored under `--state-dir` (on the host,
    `norn_state_dir`): EWMA and GARCH states, current parameters, κ, HAR's lags, aggregate
    memberships. It is one immutable directory per model version and session,
    recorded in the next manifest by its sha256 and the run that wrote it. A run
    without the state it needs refuses to start (exit 3). State is staged and checked
    before the artifact is published, so a run never publishes and then fails.
13. **Reproduction.** `norn run reproduce <manifest>` re-runs a manifest against the
    same inputs and state: identical flags, counts, codes and identifiers; floats
    within 1e-9 relative on the same library versions. A mismatch exits 6.

## Consequences

- Point-in-time rules live in `duk`, once, and each run records what it read.
- norn is developed and tested without a database, on fixture panels.
- Prices are not bitemporal: a later correction changes a re-run, and the lineage
  block shows it. Live and backfilled rows are labelled for that reason.
- The forecast loader (fafnir VM-A7) owns staging, checks, promotion and retention;
  norn's responsibility ends at a complete, self-describing artifact.

## Alternatives considered

- **SQL from norn.** Breaks fafnir's read seam and puts point-in-time logic in two
  places.
- **Extending fu's contract and the factor loader (Q3 option 2).** Touches what M9
  depends on.
- **Storing every horizon (Q3 option 3).** Several times the storage and no
  derive-on-read; it would not fit the volumes (memo Q5).
- **fu's writer defaults.** About 70% larger on float columns.

## Amendment (VM-A6, A6-2, 2026-12-10): the files as built

The writer is `norn.artifacts.writer`; the layout of every dataset is stated once, in
`norn.artifacts.datasets`, after the store's table in fafnir's forecast-platform
roadmap ("The store") and migration 0059's tables. Decision 7 leaves the columns to the
contract, and the contract leaves them to the loader's check (VM-A7), so these points
are norn's proposal for that check, raised in fafnir alongside it:

1. **A series is named by its code in every file**, never by fafnir's `series_id`
   (the owner's decision of 2026-12-10; CLAUDE.md invariant 16). `security_monthend`
   and `security_param` carry `series_code` (string) where the store's table lists
   `series_id`; `security_state` already names its column groups by code, and the
   small tables name series, aggregates and asset classes by code (`series_code`,
   `entity_code`, `asset_class_code`). The loader resolves a code within the
   manifest's model version, as it resolves `model=<name>.<version>`.
2. **`security_param` has `horizon_sessions`** (int32): HAR fits one regression per
   horizon, so a HAR row is keyed by its horizon; it is null for the GARCH families.
   Every refit of the run is a row, accepted or not: a refused one has null
   parameters and its code in `fallback_reason`; `converged` is false only for
   `not_converged` and null for HAR, which has no optimizer. Every row carries the
   month-end's V̄ (`long_run_var_shrunk`), or null where V̄ was refused.
3. **Small tables drop what fafnir supplies**: `model_id` and the ids it generates
   (the manifest names the model), `provenance` (the loader decides it, fafnir ADR
   0040 §3) and `computed_at` (the manifest's `finished_at`). `aggregate_state`
   names its parameter set by `refit_date`, not by `param_id`.
4. **Flags.** Bit 0 `fallback`: served by the fallback rule, its code in the row's
   `fallback_reason` (for HAR's state, set if any of its 1-, 5- and 21-session values
   is, with the lowest such horizon's code). Bit 1 `absent`: a value the row should
   carry is null, and counted under its reason. The manifest declares every bit a
   file sets, and the writer refuses an undeclared one.
5. **Counts the writer checks against the rows** (exit 4 on a difference):
   `universe`, securities with a `security_state` row (or, for the realized set, a
   `security_realized` row) on each origin, an origin with none counting zero;
   `fallback`, state cells (security, origin, series) served by the fallback rule, by
   code; `pending`, pending targets by reason; `fits`, the rows of `security_param`
   and `param`; `nonconverged`, those with `converged` false; `input_dq_rows`, rows
   flagged `input_dq` in every file. `refused` has no rows to check it against: the
   run states it.
6. **What the writer refuses** before anything is published: a table off its
   layout (columns, order, types: float32 panel values, float64 state and
   parameters); no rows; another run's `run_id`; a null where the layout forbids one;
   a repeated key; a non-finite float; `training_end` after its refit or a refit after
   its origin; a date off the run's origins where the dataset is dated by them; a
   flag without its reason; counts that disagree; an encoding other than decision 6's,
   read back from the written file; and an existing artifact directory. Files are
   written to `<out>/.<run_id>.partial/` and renamed into place last.
7. **`asset_class_covariance`'s file** holds a packed upper triangle, which the
   contract's scalar column types do not describe; its layout is fixed with the
   covariance (VM-A5) and the writer refuses the dataset until then.

## Amendment (VM-A6, A6-3, 2026-12-11): the run, its state and its id as built

`norn compute` is `norn.run.compute`; the state is `norn.state`. These points record
what was decided in building them.

1. **What the state holds** (decision 12). Each security's EWMA state; each GARCH
   family's regime, filtered variance and last accepted fit with κ and the
   distribution's constants; and HAR's state by horizon (`norn.walkforward.
   WalkForwardState`). Two things decision 12 lists are not in it:
   - **Aggregate memberships.** They are read again from the warehouse, from the
     review before a run's first origin, so a run in parts gives the one run's
     (`norn.aggregates`).
   - **HAR's lags.** They are rebuilt from the realized measure over the lookback a
     run reads.

   A security in the state that a run does not walk is dropped. If it returns, it
   starts cold, as any security without a state does.
2. **The file.** One immutable directory per model version and session,
   `<state-dir>/<name>.<version>/<YYYY-MM-DD>/state.json.gz`. It is gzip-compressed
   JSON with sorted keys and no timestamp in the header. It records the model's name,
   version and `config_hash`, the session, the run that wrote it and every security's
   state. Floats are written in their shortest round-trip form; a non-finite one is
   the string `nan`, `inf` or `-inf`. A state reads back bit for bit, and the same
   state is the same file.
3. **Starting and refusing.** A run whose first origin is its model's first origin
   (`start_date`) starts cold. A run starting before that is a usage error (exit 2).
   Any other run reads the state its model version's run left as of the session before
   its first origin. It refuses (exit 3) when:
   - that state is missing;
   - another version or configuration wrote it;
   - it names another session;
   - it does not read back.

   The state is recorded as the manifest's first input:
   `{"read": "norn_state", "session", "sha256", "run_id"}`.
4. **Staging.** The state a run leaves is written to
   `.<session>.<run_id>.partial`, read back and compared, before the artifact is
   written. It is moved into place after the artifact is published, and discarded if
   the artifact is refused. A different state for the same session is refused (exit
   4); the identical state is left in place. A run made again finds its own artifact
   (the run id names every input and the code). It writes nothing twice and publishes
   its state, so a run that stopped between the two is completed by running it again.
5. **The run id** (decision 9) is a uuid5 of:
   - the model's name, version and hash;
   - the run type, and the first and last origins;
   - the code block;
   - the starting state's block;
   - the diagnostics configuration's hash;
   - every read's lineage without `read_at` and **without its arguments**, each
     identity once.

   A read's arguments (its dates and securities) follow from the configuration, the
   dates and the data state the id already holds. What they add is how the run was
   cut into batches, so the same run has one id whatever its `--batch-size` and
   `--workers`. The manifest lists every read once, arguments included, so it does
   depend on the batching. Recomputing with the same batches gives the same bytes;
   with other batches, the same id and the same files.
6. **`input_dq`** (decision 2; methodology §3.5). The open error-level flags are read
   once per run, from the first origin's fit window to its last origin. An origin is
   flagged when the trailing `fit_window_max` (2,520) sessions to it, the origin
   included, hold a flagged bar that is open there:
   - **live run:** detected before 09:30 New York on the calendar day after the origin
     (after the night's load, before any session that could follow), and not resolved
     before then;
   - **backfilled run:** open now. It reads today's queue with today's repaired bars,
     as fafnir ADR 0042 §1 says, and carries the limitation `dq_flags_today`.

   The flag ids behind the flagged rows are recorded per security under `flag_ids` in
   the `dq_flags` read's lineage block. `duk` serves the read as `panel_dq_flags`
   (fafnir#395, 3.46.0); before norn 0.23.0 a production run refused (exit 3) at it.
7. **Counts.**
   - `refused` is the walk's absences by reason, plus the security-origins of unknown
     type (`type_unknown`).
   - For the realized set, it is the realized refusals by reason, plus the same.
   - Every other count is derived from the rows (A6-2).
8. **Limitations.**
   - Coverage's limitations (`instrument_type_current`).
   - `diagnostics_not_built`: the diagnostics configuration is `{}` until VM-A8.
   - `dq_flags_today` on a backfilled run.
9. **The realized set** is `norn compute --realized`, with model null. It writes
   `security_realized` named by the series library's codes, and keeps no state.
10. **The shape** is the timing run's (A4-17):
    - **The parent** reads the calendar, the universe and the flags, and computes V̄'s
      cross section.
    - **Workers** read, walk and assemble each batch of securities, in `--workers`
      processes (forkserver; 0 runs them in the parent).
    - **The parent** derives the id, sets each table's `run_id`, stages the state,
      writes the artifact and publishes the state.

    The memory a step freed is handed back before the next (`norn.run.release`).
11. **Deployment.** As fu deploys (the owner's decision of 2026-12-11): a checkout of
    the release tag, installed editable by `scripts/install.sh` (ADR 0001's amendment),
    so the commit is read from the checkout. A dirty checkout is refused unless
    `--allow-dirty`, which a research run alone may pass (exit 2 otherwise).
    `NORN_GIT_SHA` names the commit where there is no checkout.
12. **The golden fixture's expected outputs** are under `tests/fixtures/golden/
    expected/`:
    - the realized set;
    - the run of `golden_vol@1` (`us_vol_v1@1` from the fixture's first origin, so the
      fixture's run is its model's first);
    - its model file.

    `scripts/make_golden_expected.py` makes them with `norn compute`, and
    `tests/test_golden_expected.py` holds a fresh run to them. The expected `duk
    forecast` reads, with their horizons derived on read, moved to A6-8
    ([norn#67](https://github.com/rtrimble13/norn/issues/67)): the derivation is
    scoring's copy (VM-A8), and the reads' columns are fafnir's VM-A9.

## Amendment (VM-A6, A6-5, 2026-12-12): reproduction as built

`norn run reproduce` is `norn.reproduce.reproduce`. These points record what was
decided in building it, against decision 13.

1. **What is run again.** The manifest's model version, run type and origins, from
   `--dsn` or `--fixture`, and, for a model run, from the starting state under
   `--state-dir`: the one the original read, found by the session before its first
   origin, as `norn compute` finds it. The model is found by the manifest's name and
   version, or given with `--model-file` for a version `norn model new` made. The
   diagnostics configuration is the one this version applies (decision 7 of ADR 0007).
2. **Nothing is published.** The run is made in a scratch directory, under
   `--work-dir` or the system's temporary directory, and removed afterwards. Its state
   is written there too (`norn.run.compute`'s `state_out`), never under `--state-dir`,
   which a reproduction only reads. `--allow-dirty` follows `norn compute`'s rule: a
   research run alone.
3. **The original is checked first.** Its manifest must validate against the vendored
   contract and every file it lists must be present with its sha256. Otherwise the
   reproduction is refused (exit 3): a comparison is only as good as its original.
4. **Refused before computing (exit 6).** A model configuration that does not hash to
   the manifest's `config_hash`, or a diagnostics configuration other than the
   original's. Either would make every row differ for a reason already known. A model
   of another name or version, or one given for the realized set, is a usage error
   (exit 2).
5. **What must match (exit 6 otherwise).**
   - **Every file**, matched by its path with the run id taken out: the same columns,
     the same rows in the same order, missing values where they were, every column
     but a float's identical (flags, codes, identifiers, dates), and floats within
     1e-9 relative. Two floats both below 1e-15 in magnitude are both zero, the
     golden fixture's rule (ADR 0002's amendment, point 3). The `run_id` column is left
     out.
   - **The manifest's description of the outputs**: `contract_version`, `run_type`,
     `provenance`, `model`, `origins`, `counts`, `flag_bits` and `limitations`.
   - **The state the run leaves**, when the original's is still under `--state-dir`
     (the state as of its last origin, naming its run id): its values by the same
     rule, its `run_id` aside. Otherwise it is reported as not compared, and why.

   Each difference names its file and column, how many values differ, and the first
   by its key (`security_id=…, origin_date=…`); twenty are listed of each file, and
   the rest counted.
6. **Reported by name, and not a mismatch by itself.** What the run read and ran:
   - **`differences.inputs`**: every read whose lineage markers differ, by the read's
     name, with the fields that changed. The starting state is the read `norn_state`.
     A marker names the state of fafnir's tables behind a read (fafnir ADR 0025 §3):
     the highest ingestion run and load time of each source, the table-wide state of
     a read that depends on the whole table, and fafnir's version. A run reproduced
     after fafnir has loaded anything names other markers even where the rows it read
     are the same, so a changed marker says why outputs might differ, and the
     comparison says whether they do.
   - **`differences.code`**: the code block's fields that differ (the version, the
     commit, the pinned libraries).
   - **`same_run_id`**: the run id is derived from the inputs' markers, the starting
     state, the code and the diagnostics configuration (the A6-3 amendment), so it is
     the same only when all of them are.

   Decision 13's "on the same library versions" is then reported, not enforced: a
   reproduction on other pinned versions is allowed, names them, and must still match.
7. **The report.** `--format json` gives the original's run id and the reproduction's,
   the files and rows compared, the tolerance, the differences above and the verdict
   on the leaving state (`identical`, `within tolerance`, or `not compared: …`). On a
   mismatch the error carries the same fields and the list of `problems`.

## Amendment (2026-12-25): a compute run that reads other runs (`us_ret_v1`, norn#19)

Decision 1 stands: the warehouse is read only through `duk`. A return model also reads
what another model of norn forecast, and it reads that from the run's own artifact, as a
score run does, never by recomputing it.

1. `norn compute` takes `--artifact` (repeated) for a return model, and refuses it for
   any other. Each run's files are checked against its manifest, and its model hash
   against the version the return model names, before a row is read.
2. Every origin is in exactly one given run of each model it reads. None, or two, is a
   refusal (exit 3): which of two runs is served is fafnir's to say, not norn's to guess.
3. Each run read is an input of the manifest, the `norn_run` entry the contract already
   has for a score run: `run_id`, `manifest_sha256`, model and `provenance`. A run given
   and not read is not named. The entries are in the run id, so a return run over
   another variance run is another run.
4. `--provenance F` (fafnir's file, as for `norn score`) states each run's provenance;
   without it a run's own type does.
5. `norn run reproduce` needs the same runs: `--artifact` again. A run whose manifest
   hash is not the one recorded gives another run id, so it cannot pass as the original.

The contract's schema is unchanged. Its meaning widens: a `norn_run` input of a **compute**
run may name a run of another model. fafnir's loader checks each against the runs it
holds, and must accept another model's there; a score run's still name its own.

## Amendment (2026-12-25): fu's model read for scoring (A8-6, norn#88)

`factor_models`, `factor_exposures` and `factor_covariance` were to be read in Phase B.
The evaluation report reads them now, with `factor_specific`'s specific risk, to score
fu's one-day risk forecasts (ADR 0007's amendment of the same date). They are read in
`norn.data` through `duk`, a session's cross-section and matrix at a time, are in the
leakage test, and are an input of no forecast. `factor_returns` is still Phase B's.

## Amendment (2026-12-30): the realized set, its reads and its workers (norn#110)

The realized set read prices twice for every batch, once for coverage and once for the
estimates, with a market capitalization on each row that neither uses, in one process,
and joined every batch in float64 at the end. On the host a month took 26 minutes and a
year passed the memory cap.

1. **One price read a batch.** Coverage and the estimates share it. When a security
   trades before `realized_start`, coverage's window begins before the estimates' first
   session, and the sessions before it are a second, short read. The estimates' read
   still starts where it did: fafnir looks for a bar's previous bar no further back than
   400 days before a read's first day, so where a read starts can decide whether a
   return over a long gap exists.
2. **Without the market capitalization**: `panel_prices(market_cap=False)`, fafnir
   3.92.0, which norn now requires. Its lineage block names the argument and leaves the
   balance sheet out of the sources. The models' runs and their coverage keep the full
   read, so their inputs are what they were.
3. **In workers**, as a model's batches are (the A6-3 amendment, point 10), where
   `--workers` was accepted and ignored. A worker returns its rows in the artifact's
   float32 and its refusals counted; the parent joins them in security order. Neither
   the workers nor the batch size changes a row.
4. **A progress line** goes to stderr about twenty times a run, with the securities
   computed and the time.
5. **It still keeps no state.** Carrying the EWMA from one chunk to the next would save
   rereading prices from `realized_start`. It would also make a chunk depend on the one
   before, for its values, its resume and its reproduction. That is not taken unless the
   host's timing shows that the budgets need it.
6. **A batch whose securities were all listed after the bars' first session** no longer
   stops the run. The check that the bars go back far enough took the first bar found for
   the first session read, and refused such a batch.
