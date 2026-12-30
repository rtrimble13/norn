# Changelog

What changed in each release of norn. Every version that reaches `main` is a release
([ADR 0001](docs/adr/0001-package-and-release.md)); the section for a version is the
text of its GitHub release. Write changes under `[Unreleased]` as you make them;
`make bump` turns that section into the release's dated one.

## [Unreleased]

## [0.42.0] - 2026-12-30

- The realized set computes a year within the time and memory budgets on synthetic data
  (norn#110; ADR 0006's amendment of 2026-12-30). No value, refusal or model hash changes.
  **Needs fafnir 3.92.0 or later.**
  - `norn compute --realized` and `norn backfill --realized` read each batch's prices
    once instead of twice, and without the market capitalization, which nothing in the
    realized set uses.
  - They honour `--workers`, which they accepted and ignored. A worker returns only its
    rows, in the artifact's float32, so the parent no longer holds every batch in float64.
  - A progress line goes to stderr about twenty times a run.
  - Fixed: a batch whose securities were all listed after the bars' first session stopped
    the whole run ("the bars read starts on …").
  - The realized set's manifest names one price read a batch, with its `market_cap`
    argument, where it named two. The model runs' reads are unchanged.
  - `scripts/time_run.py --compute --realized` times the realized set, and the script runs
    again: its synthetic prices lacked `volume_factor`.

## [0.41.0] - 2026-12-30

- How the built-in version 1 models are published (norn#38; ADR 0008's amendment of
  2026-12-30). Nothing is published here, and no computed value or model hash changes.
  - A built-in version has no model file: a release publishes it, by setting its status,
    its hash and its evidence in `norn.model`. `norn model publish us_vol_v1@1` says so
    (exit 2).
  - A volatility or return challenger that beat its benchmark can now be served by
    default: `norn model publish FILE --evaluation REPORT_ID --serves CODE`, or
    `ModelVersion.evaluation` for a built-in version, makes it `active` in the registry
    file. Before, no path did. It may be recorded after the version was published.
  - Two active challengers that would answer the same `duk forecast` read are refused
    (exit 3), as is an evaluation on a CMA version or a draft.

## [0.40.0] - 2026-12-29

- A published CMA version serves each class its forecast by default, not its past average
  (norn#107; ADR 0008's amendment of 2026-12-29).
  - A CMA version is published on the owner's review, which names the one series each
    class serves by default. Those are `active` in its registry file; US equity's other
    series stays a candidate, read by name. Before, only the trailing history was
    `active`, because no test ever makes a CMA active.
  - `norn model publish` takes `--owner-review` and `--serves CODE` (repeated) for a CMA
    version, requires them, and prints each class's default, with `--dry-run` too.
  - Publishing, reading or exporting a published CMA version is refused (exit 3) without a
    review, or when one leaves out a class that has a forecast, names two series of one
    class, or names a series that is no class's CMA.
  - No computed value and no model hash changes. fafnir 3.90.0 stops serving the past
    average for a class or an origin without a forecast.

## [0.39.1] - 2026-12-25

- The owner confirmed the four stated numbers behind the ETF classes' expected returns on
  2026-12-25 (norn#95; methodology §8.11, Appendix A): real growth per share 1.5% developed
  and 2.0% emerging, a core spread share of 0.50, a municipal ratio of 0.75 and no
  commodity excess. No value and no model hash changes.

## [0.39.0] - 2026-12-25

- Expected returns for the classes held through an ETF, on the class list the owner agreed
  on 2026-12-25 (norn#95; methodology §8.11; ADR 0004's amendment of 2026-12-25). All in
  `us_cma_v1@1`, a draft, whose hash moves.
  - Two classes join: `us_core_bonds` (AGG) and `municipal` (MUB), with no reference
    weight, so the confirmed weights stand.
  - Five series, each a challenger to the trailing history: `ac_cma_payout_growth`
    (international developed and emerging equity), `ac_cma_real_yield` (TIPS),
    `ac_cma_credit_spread` (US core bonds), `ac_cma_yield_ratio` (municipal bonds, before
    tax) and `ac_cma_cash_excess` (commodities).
  - Four stated numbers are proposed, for the owner to confirm before publication: real
    growth per share, the core spread share, the municipal ratio, the commodity excess.
  - Investment-grade credit, high yield and REITs still have no expected return.
- The data layer reads `panel_indicator_vintages` through `duk`, and `volume_factor` from
  `panel_prices`. **A CMA run now needs `DFII5`, `DFII7` and `HQMCB7YR` in fafnir's indicator
  registry, loaded with their vintages**; without them it refuses (exit 3).
- The golden fixture holds a synthetic real curve and corporate yield, and its CMA model
  the new classes.

## [0.38.0] - 2026-12-25

- fu's one-day risk forecasts scored (roadmap milestone VM-A8, issue A8-6, norn#88, last
  part; methodology §9.9; ADR 0007's fifth amendment of 2026-12-25 and ADR 0006's).
  - `norn report` of a volatility model reads the version of fu's model in production, or
    the one `--fu-model` names, and scores its total one-day variance, factor and
    specific, beside the EWMA on the same targets, origins and securities.
  - Its specific variance is compared with fu's own specific return: realized over
    forecast variance, the bias statistic and QLIKE′, without a benchmark or a test.
  - A security and origin without a fu forecast is counted by its reason. A period without
    a fu run, or no version in production, is stated, never scored as zero.
  - It is evidence on fu's model: no verdict or promotion result of norn's rests on it,
    and the contract does not change. The report's layout is version 5.
- The data layer reads `factor_models`, `factor_exposures`, `factor_covariance` and the
  risk columns of `factor_specific` through `duk`, all in the leakage test, and the golden
  fixture holds a synthetic fu run.

## [0.37.0] - 2026-12-25

- The CMAs' track record, and the aggregates scored (roadmap milestone VM-A8, issue A8-6,
  norn#88, fourth part; methodology §9.6 as made exact at A8-6; ADR 0007's fourth
  amendment of 2026-12-25).
  - `norn score` takes a `us_cma_v1` run: each class's 3, 5 and 10-year return and
    volatility, and each aggregate's volatility, against what the 12·Y months after the
    origin realized. The accuracy rows hold each vintage's error, the realized figure
    and, for a series with a benchmark, its squared error less the trailing history's.
  - The aggregates' variance forecasts are scored on daily returns too, against the
    target aggregate with fu's delisting returns. A window with a member's return missing
    is pending, and US equity's with the market's. The score run writes
    `aggregate_target`.
  - `norn report` takes one too: mean error with Newey–West and Hansen–Hodrick standard
    errors, RMSE, and the trailing history's over the same origins. No test, no verdict
    and no promotion result. The report's layout is version 4.
- The target aggregates are read a year at a time, so that a ten-year window fits the
  memory cap: about 45 s for each year between the first origin scored and the last
  window's end, and a little over a year past it.

## [0.36.0] - 2026-12-25

- Return models scored (roadmap milestone VM-A8, issue A8-6, norn#88, third part;
  methodology §9.5 as made exact at A8-6; ADR 0007's third amendment of 2026-12-25).
  - `norn score` takes a `us_ret_v1` run: per month of origin, slice and horizon, the
    out-of-sample R² against zero excess, and for the CAPM-implied return against the
    shrunk mean; the squared and absolute error, the information coefficients, the hit
    rate and the interval coverage.
  - `norn report` takes one too: Clark and West's test against zero excess, Diebold and
    Mariano's against the shrunk mean, over origins, the verdicts, and the promotion rule
    on squared error.
  - A month of a return run is whole with its month-end. The slices are its variance
    model's, whose file `--model-file` gives when it is not built in.
- The report's promotion table names the benchmark.

## [0.35.0] - 2026-12-25

- Long horizons, ten-day VaR and the ES backtest (roadmap milestone VM-A8, issue A8-6,
  norn#88, second part; methodology §9.4 and §9.6 as made exact at A8-6; ADR 0007's
  second amendment of 2026-12-25).
  - `norn score` and `norn report` score the horizons above 63 sessions, and HAR's
    stored 63, 126 and 252, on month-end origins, from the V̄ of the origin's own refit.
    They are a track record: no Diebold–Mariano row, no verdict, no promotion result.
    The report's layout is version 3, and lists them under `without_significance` with
    the number of windows that do not overlap.
  - Ten-day VaR and ES are scored on origins ten sessions apart, counted from the
    model's first origin.
  - ES is backtested at one and ten days by Acerbi and Székely's Z2 (`es_z2_95`,
    `es_z2_99`), with a simulated p-value (`es_z2_p_95`, `es_z2_p_99`): 10,000 histories,
    a recorded seed, and one draw an origin for every security, so that correlated
    securities are not counted as independent evidence.
  - No threshold judges the ten-day figures or a horizon above 63 sessions.
- The calendar a score run and a report read now starts at the model's first origin.
- **fafnir's nightly step scores no 126- or 252-session forecast yet**: it gives a score
  run the months of the last 64 sessions only. Its rows gain the ten-day and ES measures.

## [0.34.0] - 2026-12-25

- The regime, size and liquidity slices, and the whole promotion rule in the evaluation
  report (roadmap milestone VM-A8, issue A8-6, norn#88, first part; methodology §9.7 and
  §9.8 as made exact at A8-6; ADR 0007 and 0009's amendments of 2026-12-25).
  - `norn score` stores each accuracy measure by size bucket and by liquidity quintile
    too, and by market regime when it is given the market's history.
  - `norn market-history` makes that history, a file of the market's daily returns since
    1999, and extends it by the months completed since. `norn score` and `norn report`
    take it as `--market-history F`. Without it they make no regime slices and say so
    (`regimes_not_sliced`).
  - `norn report` states all four conditions of the promotion rule for each challenger,
    the regime × size cells they rest on, and whether it meets the rule. Its layout is
    version 2.
- A score run and a report fit the 2 GB cap at production size: they hold a month's
  forecasts as columns and take the securities a batch at a time. Before, every forecast
  of the run was held as Python objects, several times the cap for a night's five months
  of origins. The figures are the same, to rounding. `scripts/time_score.py` measures it.
- The summary of `norn score` counts every row of a dataset, not only its last year's.
- The nightly step needs no change to keep scoring as it does. **fafnir passes no market
  history yet**, so a night's accuracy rows gain the size and liquidity slices and no
  regime.

## [0.33.0] - 2026-12-25

- `us_ret_v1@1`, a draft, and its run (roadmap milestones VM-A5 and VM-A6, issues A5-1 and
  A6-6, norn#19 and norn#29; methodology §7.6, new; ADR 0006, 0008 and 0009's amendments
  of 2026-12-25).
  - `norn compute --model us_ret_v1@1 --artifact VOL_RUN --artifact CMA_RUN` writes the
    shrunk mean and the CAPM-implied return of every covered security at each month-end,
    at 21, 63, 126 and 252 sessions, into `security_monthend`: the expected log total
    return, its predictive standard deviation, the risk-free part, and β and the ERP.
  - The predictive variance is a volatility run's GARCH-t row as served and the ERP is a
    CMA run's ex-valuation figure, both read from those runs' artifacts. Every origin must
    be in exactly one given run of each. The manifest names each run read.
  - It keeps no state: a run of one month gives the rows a longer run gives there.
    `norn backfill` and `--state-dir` refuse it.
  - `norn run reproduce` and `norn registry export` take the same runs and model files
    (`--artifact`, `--input-model-file`).
- **Loading a return run needs a fafnir whose loader accepts a `norn_run` input of another
  model on a compute run** (fafnir#364). The contract's schema is unchanged. Every
  other artifact loads as before.
- `norn series add` refuses a return series as invalid input (exit 3), where it raised
  that the milestone was unbuilt.
- The golden fixture gains `golden_ret-1.json` and `golden_ret.1/`, the return run on the
  fixture's other two. No value of an existing model changes.

## [0.32.1] - 2026-12-21

- pyarrow is pinned to 26.0.1 (ADR 0001, amendment of 2026-12-21). pyarrow writes its
  version into every Parquet file, so pyarrow 27.0.0 changed the bytes of the golden
  fixture, though not its tables, and `tests/test_golden_fixture.py` failed on `main`.
  No computed value changes.

## [0.32.0] - 2026-12-18

- `norn registry export` states the aggregates and asset classes the model's rows name,
  so that `fafnir forecast registry sync` stores them before a run at those levels loads
  (ADR 0008's amendment of 2026-12-18).
  - Every file states the market and the size buckets its run builds (`us_market`,
    `us_size_1` … `us_size_5`), each with its membership rule. A CMA model states its
    long-volatility source's, the same rows as the volatility model's file.
  - A CMA model's file states its twelve asset classes: US equity by `us_market`, the
    Treasury buckets by duration bucket and the DGS tenors they read, cash by DTB3, and
    each ETF class by its `security_id`.
  - The export refuses (exit 4) a file with an aggregate or class code twice, or a proxy
    aggregate the file does not state.

## [0.31.0] - 2026-12-16

- `norn report`, the evaluation report a model version is promoted on (roadmap
  milestone VM-A8, issue A8-5, norn#35; ADR 0003 decisions 6-7; ADR 0007's and ADR
  0009's amendments for A8-5; methodology §9.8, made exact).
  - `norn report --as-of D --artifact DIR ... --out DIR` compares each challenger with
    its benchmark over the whole period of the runs given: per horizon, level, slice
    and provenance (live and backfilled apart; with and without fallback rows), the
    mean QLIKE′ of each over the forecasts both scored, the one-sided Diebold–Mariano
    statistic and p on the per-origin mean differences with HAC lags of at least
    h − 1, and a verdict at `--alpha` (0.05, `promote_alpha`). The losses are
    recomputed month by month and the test runs once over every origin
    (`norn.evaluation.model.period_losses` and `comparisons`).
  - `beats` is the promotion rule's conditions (1) and (2) only. The regime × size
    slices that conditions (3) and (4) need are not built (A8-6, norn#88), and the report
    says it does not state whether any challenger meets the rule. Horizons above 63
    sessions, HAR's month-end horizons and the CMAs are listed as not scored yet, with
    no significance claimed.
  - It names the model version and hash, every run (id, manifest sha256, provenance),
    the origins and months, the forecasts scored, pending and refused, the targets
    pending, the forecasts not matured, the code and every read's lineage. It writes
    `OUT/<report_id>/report.json` and `report.md`; `report_id` is the hash of the
    content, with no wall-clock or host in it, so the same inputs give the same bytes,
    written once. `--dry-run` writes nothing.
- A score run reads only the yearly files of a run that hold the origins it scores
  (`ScoredRun.dataset(..., within=)`); its output is unchanged. `norn.scoring.fits` is
  the former `_params`.
- The unbuilt scoring paths (aggregates, returns and CMA runs) now name norn#88; the
  `scoring_partial` limitation's text names it too.
- Corrected: a score run's artifacts are loaded by fafnir 3.60.0 or later (the contract
  amendment is in 3.59.0), not 3.56.0 as 0.30.0's notes said.

## [0.30.0] - 2026-12-16

- `norn score` and `norn diagnose`, and the diagnostics configuration (roadmap milestone
  VM-A8, issue A8-4, norn#34; ADR 0007 decisions 4, 7, 8 and 10; ADR 0009).
  - `norn.evaluation.model.DiagnosticsConfig` version 1 (`DIAGNOSTICS_V1`): the first
    thresholds, to be reviewed on the pilot at G3. Fit: `nonconverged_share` above
    0.05, `fallback_share`, `persistence_capped_share` and
    `ljung_box_sq_10_reject_share` above 0.25. Output: `fallback_share` above 0.25.
    Evaluation: `pending_share` above 0.02, `refused_share` above 0.10, `mz_beta_gap`
    (|β − 1|) above 0.5, and Kupiec's and Christoffersen's p-values at 95% and 99% below
    0.01. It sits outside every model hash; a score run records it whole in the
    manifest's `diagnostics` block, and its hash is in the run id. `judge` adds
    `threshold` (null where a statistic has none) and `breached` (never null) to
    `diagnostic` rows.
  - `norn score --as-of D --artifact DIR ... --run-type T --out DIR` scores volatility
    runs' forecasts at daily origins: EWMA, GARCH-t and GJR-skew-t at 1, 5, 10, 21 and
    63 sessions (the term structure from the refit each row names), HAR at 1, 5 and 21,
    and one-session VaR at 95% and 99%. It writes the matured targets and the pending
    register as a realized-set artifact, and per model an artifact of accuracy and
    judged whole-run statistics. A month of origin is scored whole or refused; a
    target that has not matured is left and counted, never read. The same as-of over
    the same runs and data gives the same runs, written once. `--provenance F` takes
    fafnir's provenance of each run; `--from`/`--to` bound the months.
  - `norn diagnose DIR [--diagnostics F]` judges a run's stored diagnostic rows and,
    for a volatility run, the fit and output statistics its own files give; it writes
    nothing and exits 5 with the breaches listed when any threshold is breached.
  - VaR is scored against the excess return: the hit r < −VaR with VaR about the
    risk-free return is x < q σ (methodology §9.4, made exact).
  - Forecast contract 1, amendment of 2026-12-16 (fafnir 3.56.0 or later; the vendored
    schema and its checksum updated): the accuracy artifact names each run it scored as
    a `norn_run` input (run id, manifest sha256, model, provenance), and every score
    artifact states its `purpose`, `score` or, with `--rescore-pending`,
    `rescore_pending`. The purpose is in a score run's id; a compute run's id is
    unchanged.

## [0.29.0] - 2026-12-16

- Fit diagnostics (roadmap milestone VM-A8, issue A8-3, norn#33; ADR 0007 decision 2;
  methodology §10). No computed value of any model changes.
  - `norn.evaluation.generic`: `ljung_box`, `arch_lm`, `engle_ng` (sign and size bias,
    joint χ²(3)) and `ks_uniform`.
  - `norn.volatility.garch`: `skewt_cdf` (the closed form the quantile inverts, tested
    against it) and `standardized_t_cdf`, for the PIT.
  - `norn.evaluation.model.fit_diagnostics`: `diagnostic` rows, scope `fit`. Aggregate
    fits get per-fit rows. Every series × level × refit date gets pooled rows:
    convergence and fallback shares by reason, test rejection shares, quantiles of φ, κ
    and ν, the `persistence_capped` share, the median refit-to-refit change in φ, and
    HAR's negative-coefficient shares. `standardized_residuals`, `per_fit`,
    `term_structure_gap` and `FitDiagnosticsConfig` (`FIT_DIAGNOSTICS_V1`).

## [0.28.0] - 2026-12-16

- Accuracy aggregates with their denominators (roadmap milestone VM-A8, part of issue
  A8-3, norn#33; ADR 0007 decisions 2, 5 and 6; methodology §9.3, §9.4, §9.7). No
  computed value of any model changes.
  - `norn.evaluation.model.target_lookup` pairs each forecast with its target: scored,
    pending or refused for the measure. A forecast without a target is refused (exit 3).
  - `variance_accuracy` restricts the forecast to the target's covered sessions, V^c.
    It writes `qlike`, `qlike_prime`, `mse_var`, the Mincer–Zarnowitz coefficients and,
    for a challenger, Diebold–Mariano against its benchmark, per series × horizon ×
    level × entity × slice × month × provenance.
  - `var_accuracy` writes the one-session VaR hit rate, Kupiec and Christoffersen at
    a = 0.05 and 0.01, with transitions pooled over securities on consecutive sessions
    only.
  - Every row carries `n`, `n_pending`, `n_refused`, `n_flagged_input` and
    `complete_through`. Live and backfilled are never pooled. Slices are `all`,
    `input_clean` / `input_flagged` and `fallback_without` / `fallback_with`.
  - `hac_lag_floor`: h − 1 on daily origins, ⌈h/21⌉ − 1 on month-ends. A test holds
    every HAC caller to at least it.
  - `norn.evaluation.generic.christoffersen_counts`: the test from pooled transition
    counts. Target refusals now carry `matured_on`.

## [0.27.0] - 2026-12-16

- Realized targets at maturity and the pending rule (roadmap milestone VM-A8, issue A8-1,
  norn#31; ADR 0003 decisions 10 and 11; ADR 0007 decisions 3 and 4; methodology §9.1,
  §9.2). No computed value of any model changes.
  - `norn.realized.realized_targets` builds the target of (security, origin, horizon)
    over sessions t+1 … t+h: the cumulative log return, its excess form, and the
    realized variance over the covered sessions, with which sessions are covered. It
    refuses (exit 4) a target that has not matured as of the run.
  - A window holding a delisting takes fu's imputed return and records the fu run. A
    common stock without that return is pending, with a `pending_target` row. A fund or
    ETF that closes gets zero after its last bar. Any other type is refused
    (`not_covered_by_fu`). Each measure is refused on its own, and counted by measure
    and reason (`TargetRefusal`).
  - `norn.aggregates.target_aggregate` and `aggregate_targets`: the target aggregate
    adds fu's return on its landing session with the member's carried weight. A window
    with a pending member is pending (`member_pending`, `n_members_pending`), and it
    resolves when the return is loaded.
  - `norn.universe.pending_inputs`: each recorded delisting, with its type on the last
    bar and fu's return where loaded.
  - `TargetConfig` (`TARGETS_V1`, `target_min_coverage` 0.90) sits beside the realized
    configuration, so no estimate's configuration moves. `aggregate_code` moves from
    `norn.cma_run` to `norn.aggregates`.

## [0.26.0] - 2026-12-16

- The generic evaluation layer, `norn.evaluation.generic` (roadmap milestone VM-A8,
  issue A8-2, norn#32; ADR 0007; methodology §9.3–§9.5). Arrays in, statistics out; it
  imports nothing else from norn. No computed value of any model changes.
  - Losses: QLIKE, its comparison form L_Q′ (which exists at RV = 0) and MSE.
  - Mincer–Zarnowitz in levels or logs, with the HAC Wald test of c₀ = 0, c₁ = 1.
  - Diebold–Mariano on loss differences, Newey–West with the Harvey–Leybourne–Newbold
    correction and t_{T−1}; one-sided and two-sided p-values.
  - Kupiec's proportion of failures; Christoffersen's independence and conditional
    coverage; the Acerbi–Székely Z2 ES backtest and its p-value from draws the caller
    simulates.
  - Out-of-sample R² and Clark–West.
  - Newey–West long-run variance, the HAC covariance of a regression and the lag rule
    ℓ = max(ℓ_min, ⌊4(T/100)^{2/9}⌋). No lag count has a default.
  - Each statistic is tested against a hand-computed example, with the arithmetic
    written beside it (test strategy §6).

## [0.25.0] - 2026-12-15

- `us_cma_v1@1`, a draft, and its run (roadmap milestone VM-A5, issue A5-3's run,
  norn#21; ADR 0003; methodology §8.9, §8.10). No computed value of `us_vol_v1` changes.
  - `us_cma_v1@1` is a model version: its configuration, now with `history_start`
    (1999-03-01, the first month every run reads), and eleven series, the trailing
    history and Ledoit–Wolf its benchmarks (ADR 0003). It is a draft; publishing it is
    the owner's decision.
  - `norn compute --model us_cma_v1@1` makes the CMAs, the long horizons, the
    covariance and the cross-check at every month-end from `--from` to `--to`. It keeps
    no state: every run reads the history from `history_start`, and a run of one month
    gives the rows a longer run gives at that month. `--state-dir` and `norn backfill`
    are refused for it; `norn run reproduce` reproduces it.
  - The market, the size buckets and the ETF proxies are walked in the run by
    `us_vol_v1@1`'s configuration for the GJR-skew-t state the long horizons read; the
    ETFs as `us_vol_v1`'s run reads them.
  - The trailing-history benchmark (§8.9): each present class's μ and s² over its last
    3, 5 and 10 years of monthly returns, refused (`short_history`, `missing_month`)
    rather than shortened or filled.
  - The datasets `cma` (fafnir 3.48.0's shape, migration 0068: two equity series, the
    outcome quantiles and the assumption band as statistics), `cma_implied` (new in the
    contract's dataset list), `asset_class_covariance` and `aggregate_forecast` (the
    long horizons, cumulative). The vendored manifest schema is fafnir 3.48.0's.
  - A CMA model file loads (`--model-file`); the fixture's `golden_cma@1` has an
    expected run beside `golden_vol@1`'s. The leakage test covers the run.

## [0.24.1] - 2026-12-15

- The series library names the calendar read by `duk`'s name, `panel_calendar`, in
  place of `calendar_days`, the read 0.23.0 replaced (norn#79 left it for its own
  registry change). No computed value and no model hash changes: a series' reads are
  in its registry row, not in the model document.
  - `norn registry export` now writes `inputs.reads` with `panel_calendar` for every
    volatility and realized series. fafnir's `registry sync` updates `inputs` in place,
    even for a series a published version names, so the next sync reports these series
    as updated, not refused.
  - A series file or a draft model file made before this release that defines a
    research series is refused, since its reads are no longer what its method reads
    (exit 3). Make it again with `norn series add` and `norn model new`.
  - A test holds every library series' reads to the `duk` reads in `norn.data.READS`.
  - `scripts/time_run.py` labels its synthetic calendar and DQ reads by `duk`'s names.

## [0.24.0] - 2026-12-15

- Long-horizon volatility and the reverse-optimization cross-check (roadmap milestone
  VM-A5, issue A5-5, norn#23; ADR 0003; methodology §8.5, §8.8 and their A5-5 notes).
  No computed value of `us_vol_v1` changes.
  - `us_cma_v1`'s configuration gains two sections, so its hash changes (it is not
    published): `long_volatility`, naming `us_vol_v1@1`'s `sec_vol_gjr_skewt` as the
    series the long horizons are read from, and `reverse_optimization`, with `ro_delta`
    (2.5) and `ro_reference_weights`, every class but cash once, summing to one, both
    confirmed by the owner on 2026-12-15.
  - `norn.cma` makes s²_Y at 3, 5 and 10 years: for US equity, the aggregates and the
    ETF classes from the served GJR-skew-t state, capped and blended by §6.6 with V̄
    over an expanding window and no peer; for the Treasury buckets and cash, 12 × the
    sample variance of the monthly log returns. Each is labelled a track record, and
    its ratio to the covariance's diagonal is reported.
  - The implied returns Π = δ Σ̂_LW w over the classes the covariance holds, the stated
    weights renormalized and the rest listed, are reported beside each CMA's
    A_Y − A_cash with the CMA's own implied δ, labelled implied and never in a CMA's
    place. A refused matrix or classes all weighted zero are refused, never zero.

## [0.23.0] - 2026-12-14

- Every read through `duk`, with its own lineage block (ADR 0006; fafnir#395, #396).
  No computed value changes.
  - The DQ flags on bars are read with `duk`'s `panel_dq_flags`, error level, open or
    since resolved; a production run no longer refuses at that read.
  - The Treasury curve as known at a date is read with `panel_treasury_rates`; the
    curve read no longer refuses.
  - The calendar is read with `panel_calendar`, whose lineage block states the
    calendar's content digest, in place of the block norn recorded itself.
  - norn now needs fafnir 3.46.0 or later beside it (`MIN_FAFNIR`).
  - The golden fixture's lineage blocks name those reads.

## [0.22.0] - 2026-12-14

- The CMAs: their figures, forms and bands, and US equity's building blocks from the
  statements (roadmap milestone VM-A5, issue A5-3, norn#21; ADRs 0003, 0008;
  methodology §2.7, §8.2-§8.6 and §8's A5-3 note). No computed value of `us_vol_v1`
  changes.
  - `CmaConfig` (`CMA_V1`) holds §8's numbers from Appendix A, and `UsCmaConfig` is
    `us_cma_v1`'s whole configuration (the CMAs, the asset classes and the covariance).
    `cma_config_to_dict` puts it in the model document, so changing any assumption
    changes the hash (tested). The owner confirmed `cma_inflation` (0.025),
    `cma_real_growth` (0.020), `cma_cash_long_run` (0.030) and `cma_cash_tau_years`
    (2.0) on 2026-12-14; they were placeholders.
  - `norn.cma`: a Treasury bucket's yield plus roll-down (labelled an approximation,
    with the yield-only figure beside it); cash's path from the DTB3 rate to its
    long-run level (with the matching DGS yield beside it); US equity's Grinold–Kroner
    identity in logs, its full and ex-valuation totals, the full one refused
    (`valuation_history_short`) without the valuation history; the geometric and
    arithmetic forms; the outcome bands; and the assumption band, with the setting
    behind each end.
  - US equity's blocks from the statements (`norn.cma.equity_months`,
    `norn.cma.equity_blocks`): each member's trailing twelve months by fu's rule,
    re-implemented (`ttm`; it agrees with fu's on all 4,320 cases of the golden
    fixture), from the versions in force at the month-end; non-USD, stale and missing
    values excluded and counted (`norn.errors.TtmExclusion`); DY, NBY and EY over the
    market's members at the month-end with their caps, each refused below
    `cma_min_cap_coverage` (`cap_coverage`); EY10 and EY* from the monthly history.
  - The leakage test covers the statements read and the equity blocks.
  - A model document now writes a field that does not apply as null (an asset class's
    proxy id). No existing model's document changes.

## [0.21.0] - 2026-12-14

- The asset-class covariance (roadmap milestone VM-A5, issue A5-4, norn#22; ADRs 0003,
  0004; methodology §8.7 and its A5-4 note). No computed value of `us_vol_v1` changes.
  - `norn.covariance`: the Ledoit–Wolf constant-correlation covariance (the benchmark,
    with its shrinkage intensity) and the finite-window EWMA covariance (the challenger),
    over the classes present at each origin except cash. A class with fewer than
    `cov_min_months` returns is excluded and listed; the window starts at the latest first
    return among those kept, and a month without a return for every kept class is dropped
    and counted, never filled.
  - PSD is checked, never repaired: a matrix with an eigenvalue below −`psd_tol` × the
    largest, a variance that is not positive or an asymmetry stops the run with exit 4.
  - `CovarianceConfig` (`COVARIANCE_V1`: 60 months, λ 0.97, 10⁻¹²), the section
    `us_cma_v1` will hold; `norn.errors.CovarianceRefusal`.
  - The `asset_class_covariance` dataset: monthly covariance, as fafnir stores it, one row
    per cell of the packed upper triangle, for the series `ac_cov_lw` and `ac_cov_ewma`.

## [0.20.0] - 2026-12-13

- The asset classes and their proxies (roadmap milestone VM-A5, issue A5-2, norn#20;
  ADR 0004 decisions 8-9; methodology §8.1, §8.3, §8.4). No computed value of
  `us_vol_v1` changes.
  - `AssetClassesConfig` (`ASSET_CLASSES_V1`), the section `us_cma_v1` will hold: US
    equity, Treasuries at 2, 5 and 20 years, cash, and seven ETF classes by
    `security_id` (EFA, EEM, LQD, HYG, TIP, IYR, DBC), confirmed through `duk` with their
    first bars. DGS20 confirmed continuous from 1999.
  - `norn.cma.asset_class_returns`: each class's monthly log total return from its
    proxy alone, never spliced (equity from the market aggregate, ETFs by §7.1's rule,
    cash ∑ ρ, a Treasury bucket by repricing a par bond on the curve as known at each
    month-end), and each class present or absent on every month-end with its reason
    (`not_listed`, `warm_up`, `delisted`, `curve_missing`, `rate_missing`;
    `norn.errors.ClassAbsence`).
  - The curve as known at t: the latest observation with a vintage on or before t, at
    most `curve_max_age_days` (7) old. A production run refuses at the curve read until
    fafnir adds its lineage block (fafnir#396).
  - The leakage test covers the asset classes and the curve read.
  - New in Appendix A: `asset_classes`, `class_warmup_sessions` (504) and
    `curve_max_age_days` (7), both confirmed by the owner on 2026-12-13. The owner also
    confirmed A5-1's `peer_min` (5) for the returns, which 0.19.0 listed as proposed.

## [0.19.0] - 2026-12-13

- The security-return benchmarks (roadmap milestone VM-A5, issue A5-1, norn#19;
  methodology §7, ADR 0003): `norn.returns` and `ReturnsConfig` (`RETURNS_V1`). No
  computed value of `us_vol_v1` changes.
  - Monthly returns (§7.1): a month counts only if it has a bar, the month before has
    one, and every bar's return and session's ρ is there; missing months are counted by
    their reason, never filled. F_t(h) from the DTB3 rate in force at t by fafnir's
    91-day, 360-day bill rule.
  - The James–Stein shrunk mean (§7.2) toward the size bucket's mean, B_i clamped to
    [0.50, 1.00]; an ETF, a fund or a common stock in no bucket is refused `no_peer`.
  - The CAPM-implied return (§7.3): an OLS β on the market aggregate's monthly simple
    excess returns, Vasicek-shrunk toward common stock's or ETFs' and funds' prior; M =
    ln(exp(F) + β·ERP) − ½V. The ERP is an input (`ErpInputs`) that `us_cma_v1` supplies
    at A5-3; until then `us_ret_v1@1` is not resolvable, and now names A5-3.
  - Horizons 21, 63, 126 and 252 at month-ends; a configuration below 21 sessions is
    refused (§7.4). Each benchmark carries √V from `us_vol_v1`'s GARCH-t as served.
  - Refusals, per security, origin and horizon: `short_history`, `no_peer`,
    `non_finite`, `variance_missing`, `rate_missing`, `erp_missing`
    (`norn.errors.ReturnRefusal`).
  - New in Appendix A: `peer_min` for the returns (5, proposed: §6.10's value) and
    `bill_rule`.

## [0.18.0] - 2026-12-12

- GARCH fits that a rounding error does not move (roadmap milestone VM-A4, issue
  A4-18, norn#69; ADR 0002's amendment of 2026-12-12; methodology §6.3, §6.7). A
  rounding-level change to a fit's returns changed 20 of the golden fixture's 1,572
  fits' outcomes and moved ν̂ by up to 39%. **Computed values change**; `us_vol_v1@1` is a
  draft and takes the change without a new version, and its draft hash moves.
  - arch is given a gradient step of 10⁻⁶ (`fit_grad_step`; SciPy's √eps is below the
    likelihood's rounding noise where it is flat) and `ftol` 10⁻⁶ (`fit_ftol`), and a
    converged fit is refined from its solution at `fit_refine_ftol` 10⁻⁹, kept if it
    converged no lower. The refining fit starts inside arch's constraints, or the fit is
    an error: arch would otherwise start from its own values, silently.
  - arch's sign constraints are held to `constraint_tol` 10⁻⁶, a fit within it put on
    the boundary; φ ≥ 1 − `constraint_tol` is `nonstationary`.
  - A fit with no ARCH response, max(α̂, α̂ + γ̂) < `alpha_min_accept` 10⁻⁴, is `bound`:
    β is not identified.
  - `scripts/fit_stability.py` refits every golden fixture fit with its returns
    perturbed at the rounding level: no outcome changes and no forecast (σ, √V(21), 1%
    VaR and ES) moves by more than 10⁻³ relative; the largest is 3.3·10⁻⁴ over five
    seeds (0 to 4). On the fixture `bound` fallback rows go from 504 to 668. A fit costs about
    38% more.
  - The arima-garch cross-check passes; the golden expected outputs are made again.

## [0.17.0] - 2026-12-12

- The lifecycle commands (roadmap milestone VM-A6, issue A6-7, norn#30), as ADR 0008's
  amendment of 2026-12-12 records. Each takes `--dry-run`.
  - `norn series add CODE --method M --horizons H --name N --description D
    [--benchmark B] --out DIR` defines a research series: a security-level variance
    series of one of the walk-forward's methods, with its own code, served horizons
    and benchmark. It writes `series.json` and a registry file naming only the series,
    at `research`. A reused code, an unknown method, horizons the method cannot serve
    and a benchmark that is not the library's are refused. Return and asset-class
    series wait on VM-A5, and aggregate series on a run that walks the aggregates.
  - `norn model new --from NAME@VERSION|FILE --version V [--add DIR|CODE] [--remove
    CODE] [--set SECTION.PARAM=VALUE] --out F` writes a draft model file and its
    registry file, and never writes its source. A research series' definition is in
    the draft's configuration, so in its hash. Refused: the source's version, a
    published or other version at `--out`, removing a benchmark a remaining series is
    scored against, two series of one method (the walk-forward computes each once), and
    a configuration identical to the source's. A draft made from a published version
    records the statuses its series reached there, so its registry file never moves
    one back, which fafnir's sync refuses.
  - `norn model publish FILE` requires `--yes` (the owner's decision) or `--dry-run`. A
    published file is never rewritten, and a version with a research series is not
    published until its definition is the library's.
  - `norn series retire CODE --registry F --status deprecated|retired
    --production-model M [--replacement-model F] [--out F]` writes the series' row at
    its new status. A series of the production version is only deprecated, and only
    with a replacement made from production without it. A status moves only forward,
    and `--purge` exits 2 naming `fafnir forecast purge`.
  - A run computes a draft's research series under its own code (`norn compute
    --model-file`).
- Model files may carry `predecessor` and `status_floor` (A6-7); neither is in the
  hash, and files without them read as before.

## [0.16.0] - 2026-12-12

- `norn run reproduce MANIFEST` (roadmap milestone VM-A6, issue A6-5, norn#28), as ADR
  0006's amendment of 2026-12-12 records.
  - It computes the manifest's run again (its model version, run type and origins,
    from `--dsn` or `--fixture` and the starting state under `--state-dir`) in a
    scratch directory, `--work-dir` or the system's, and removes it: nothing is
    published, neither an artifact nor a state.
  - Every file is compared with the original's: flags, codes, identifiers and dates
    identical, missing values where they were, floats within 1e-9 relative (two
    values both below 1e-15 are both zero); and so are the manifest's counts, origins,
    flag bits and limitations, and the state the run leaves when the original's is
    still held. Any difference exits 6, naming the file, the column and the first row
    by its key.
  - A model or diagnostics configuration other than the original's is refused before
    computing (exit 6); an original whose files are not the ones its manifest
    describes is refused (exit 3).
  - A changed input marker, starting state or code is reported by name under
    `differences` and is not a mismatch by itself: fafnir's markers move with every
    load, even where the rows read are the same.
  - The model is found by the manifest's name and version, or given with
    `--model-file`.
- `norn.run.compute` takes `state_out`, where a model run leaves its state when it is
  not `state_dir` (a reproduction's scratch).

## [0.15.0] - 2026-12-11

- `norn backfill` (roadmap milestone VM-A6, issue A6-4, norn#27), as ADR 0005's
  amendment of 2026-12-11 records.
  - `norn backfill --model M|--model-file F|--realized --from D --to D --chunk
    year|quarter|month` computes the range as one `norn compute` per chunk: a
    calendar year by default (fafnir ADR 0043 §6), each chunk ending on its period's
    last session, a month-end, and reading its own lookback. A chunk starts from the
    state the one before left, so a chunked backfill equals one run: a test holds the
    tables and the states to it.
  - It resumes where its outputs end, with no journal: after the last session in
    range with a state whose artifact is under `--out`, or, for the realized set,
    with the sessions no backfilled artifact holds. A state whose artifact is not
    under `--out` is refused (exit 3). A dirty checkout is refused before any chunk.
  - `--format json` prints every chunk (its dates, `computed` or `complete`, its run
    id, artifact and origins), the session it resumed after and the counts; a line
    per chunk goes to stderr as it ends.
- Memory, measured on 5,300 synthetic securities with 4 workers
  (`docs/performance-budgets.md`, A6-4): a year chunk peaks at 1,272 MiB, 38% under
  the 2 GB cap, against 2,027 MiB at 0.14.0; quarter chunks at 993 to 1,121 MiB; the
  nights at 955 and 954 MiB, against 1,433 and 1,439.
  - Each worker sorts its batch, and the writer keeps a table already in key order and
    writes a single year unfiltered: the parent holds one copy of a chunk's tables.
  - States cross processes, and wait in the parent, pickled (24 MiB against 250 MiB
    as objects for 5,300 securities), and a state is encoded before its read-back
    check (`norn.state.stage_encoded`). The order is unchanged: the state is staged
    and checked before the artifact is written.
  - The workers' forkserver preloads `norn.run`. Under the `norn` command each worker
    had imported NumPy, SciPy, arch and pyarrow into its own memory, 104 MiB a worker
    that the timing script never showed.
  - `norn.data.READ_BATCH_SIZE`, the default `--batch-size`, is 50, not 100: a
    worker's batch is mostly its read. No output changes.
- `scripts/time_run.py --backfill-chunk year|quarter|month` times the chunk through
  `norn backfill`, with a peak per chunk, and reports each process's proportional set
  size. Its "largest worker" under `--compute` had been the forkserver's resident set.

## [0.14.0] - 2026-12-11

- Run state, the derived run id and `norn compute` (roadmap milestone VM-A6, issue
  A6-3, norn#26), as ADR 0006's amendment of 2026-12-11 records.
  - `norn compute --model M|--model-file F|--realized` computes one run over
    `--from`..`--to`. It reads by batch of `--batch-size` securities and walks them in
    `--workers` processes. It writes the artifact under `--out` and the state the run
    leaves under `--state-dir`.
  - `norn.state` holds the state: one immutable, gzip-compressed JSON file per model
    version and session that reads back bit for bit. A run reads the state of the
    session before its first origin and records it as a `norn_state` input. It refuses
    (exit 3) when that state is missing, was written by another version, or names
    another session. A run that starts before its model's first origin is a usage error
    (exit 2). The new state is staged and checked before the artifact is written, and
    published after it. A different state for the same session is refused (exit 4). A
    run made again publishes its state and writes nothing twice.
  - The run id is a uuid5 of the model, the run type, the dates, the code, the starting
    state, the diagnostics configuration and every read's lineage. Read times and each
    read's arguments are left out, so the id does not depend on batching. Recomputing
    gives the same id and, at the same batch size, the same bytes.
  - `input_dq` is computed. An origin is flagged when an error-level flag was open on a
    bar in its trailing 2,520-session window: as of 09:30 New York on the next day for
    a live run, and in today's queue for a backfilled one (the limitation
    `dq_flags_today`). The flag ids are recorded in the `dq_flags` read's lineage. A
    production run refuses at that read until `duk` serves it (fafnir#395).
  - `--run-type daily` writes `live`; `backfill` and `research` write `backfilled`. A
    dirty checkout is refused unless `--allow-dirty`, which only a research run may pass.
  - `scripts/install.sh` installs norn editable from the checkout it is in, the release
    tag checked out, as fu is deployed (ADR 0001's amendment).
  - The golden fixture gains two error-level flags (one resolved, one open). Its
    expected artifacts, the realized set and a run of `golden_vol@1`, are committed
    under `tests/fixtures/golden/expected/`, made by `scripts/make_golden_expected.py`
    and held to a fresh run in CI. The expected `duk forecast` reads move to A6-8
    (norn#67).
  - `scripts/time_run.py --compute` measures `norn compute` itself.
- One set of arithmetic code paths on every machine (ADR 0002's amendment, the owner's
  decision of 2026-12-11). NumPy, OpenBLAS and Arrow chose vectorised code by CPU, and
  that alone changed 18 of the golden fixture's 4,816 GARCH fits between machines.
  `norn/__init__.py` now fixes NumPy to its baseline, OpenBLAS to one thread on
  `NEHALEM` kernels and Arrow to no runtime SIMD before any of them loads, and refuses a
  process that loaded NumPy or Arrow first. The golden expected outputs are made again
  on these paths.
- NumPy and SciPy are pinned exactly, `numpy==2.5.5` and `scipy==1.18.1`, as `arch`
  is, and norn needs Python 3.12 or later (ADR 0001's amendment). CI tests 3.12 and
  3.13.

## [0.13.0] - 2026-12-10

- `us_vol_v1@1`, the series library and `norn registry export` (roadmap milestone
  VM-A6, issue A6-6, norn#29). The owner decided on 2026-12-10 that this is built for
  `us_vol_v1` before A6-3, so that a run can name its model. `us_ret_v1` and `us_cma_v1`
  follow VM-A5; resolving either says so and exits 1.
  - `norn.model` defines model versions. `us_vol_v1@1` is a draft: EWMA (the
    benchmark), GARCH-t, GJR-skew-t and HAR at the security level, on
    `WALK_FORWARD_V1`. Its configuration in the model document is the engine's own,
    written field by field by `config_to_dict` and read back strictly by
    `config_from_dict`. So every number that changes an output is in the hash. The
    draft's hash is pinned by a test, so that any change to it is deliberate.
  - `resolve_model` refuses (exit 3) a published version whose configuration no longer
    hashes to the value it was published with.
  - `norn.library` holds the series library: the four volatility series and every
    realized estimate as a model-independent definition with its own code
    (`sec_rv_yz_21`, `sec_ret_total_12m`, ...). It also reads and writes model files,
    and refuses (exit 3) one edited by hand.
  - `norn registry export --model NAME@VERSION | --model-file F --out F` writes the
    registry file `fafnir forecast registry sync` loads. It refuses (exit 4) to write
    one that fafnir's schema, or a rule the sync enforces, would reject.
  - A run names its commit from `NORN_GIT_SHA` where norn is installed without a
    checkout, and refuses a dirty checkout unless allowed (`git_commit`, for A6-3).
  - ADR 0008's amendment of 2026-12-10 records the choices made here.

## [0.12.0] - 2026-12-10

- The artifact writer and manifest (roadmap milestone VM-A6, issue A6-2, norn#25).
  `norn.artifacts.datasets` states every file's layout once: its columns, keys, date
  and path, after fafnir's store layout and migration 0059. `norn.artifacts.writer`
  writes a run's datasets under `<out>/<run_id>/`: security datasets one file per
  calendar year, small tables one file each, sorted by key, zstd 3 with dictionary
  encoding off and BYTE_STREAM_SPLIT on floats. The encoding is checked again in the
  written file. `norn.artifacts.manifest.build_manifest` builds the manifest from the
  run, the files and the counts, and validates it against the contract.
  `norn.artifacts.assemble` moves the engine's output into the datasets:
  `security_realized`, `security_state`, `security_monthend` and `security_param`.
  It casts to each dataset's precision and computes no value.
  - Before anything is published, the writer refuses with exit 4: a table off its
    layout; a non-finite value; a null the layout forbids; a repeated key; another
    run's id; a `training_end` after its refit or a refit after its origin; a date off
    the run's origins; an undeclared flag bit; counts that disagree with the rows; an
    artifact that already exists.
  - Every file names a series by its code, never by fafnir's `series_id`. This is the
    owner's decision of 2026-12-10, recorded with the rest of the layout in ADR 0006's
    amendment.
  - Measured by `scripts/measure_artifact.py` on 300 synthetic securities over a year:
    41.8 bytes per security-date for `us_vol_v1`'s three series (the estimate was 43)
    and 68.8 for the realized set (the estimate was 58).
  - The golden fixture's expected outputs move to A6-3, whose run gives the artifact
    its derived run id. The asset-class covariance's file layout waits on VM-A5.
  - No computed value changes.

## [0.11.0] - 2026-12-09

- The contract vendored and the model hash (roadmap milestone VM-A6, issue A6-1,
  norn#24). fafnir's `forecast-manifest.schema.json` and
  `forecast-registry.schema.json` are under `src/norn/artifacts/schema/`, byte for
  byte, with fafnir's three examples in `tests/fixtures/`. All five are copied from
  fafnir at d825300 (v3.28.0) and their checksums are recorded in
  `tests/test_registry.py`. `norn.artifacts.registry` gains `canonical_json`,
  `model_document` and `config_hash` by fafnir's rule. They reproduce the hashes of
  both models in fafnir's example registry, and no other module defines them (a test
  checks). The module also gains the schema readers, and `validate_registry` and
  `norn.artifacts.manifest.validate_manifest` refuse a file the contract rejects, exit
  4, naming each error. The horizons example's EWMA case is now checked beside its
  GARCH cases. The manifest builder (A6-2) and the registry export (A6-6) still raise.
  No computed value changes.

## [0.10.0] - 2026-12-09

- The timing run (roadmap milestone VM-A4, issue A4-14, norn#18;
  `scripts/time_run.py`). It runs 5,300 synthetic securities at production windows on
  4 workers, with every Phase A volatility model and V̄'s cross section: a backfill
  chunk, an ordinary night and a month-end refit night, each in a fresh process. The
  results are in `docs/performance-budgets.md`. A cold chunk took 51 min, an ordinary
  night 3.0 min and a month-end night 8.3 min, all within their time budgets; that is
  about 1.4 s per security-year, against 0.80 to 1.05 s estimated. **Memory was 4.3 to
  5.5 GB against the 2 GB cap**: coverage and the realized estimators read every
  security at once, and the walk's batches of 500 cost 0.8 GB a worker. A4-17 (norn#61)
  fixes it. A script and documents only: nothing that ships changes.

- Memory within the 2 GB cap (roadmap milestone VM-A4, issue A4-17, norn#61). The
  coverage universe and the realized estimators read the prices, snapshots and bars
  100 securities at a time (`norn.data.READ_BATCH_SIZE`, and a `batch_size` argument
  on `coverage`, `realized` and `aggregates`). They merge with the new
  `norn.universe.merge_coverage` and `norn.realized.merge_realized`. The walk-forward's
  default batch falls from 500 to 100. The aggregates turn one security's price rows
  into Python objects at a time. `scripts/time_run.py` hands the memory each step freed
  back to the system, as VM-A6's runner must (A6-3). Measured again on the synthetic
  year: **1.47 GB on a backfill chunk and 1.10 GB at most on a night**, against 5.5 and
  4.3 GB; the times are within budget (`docs/performance-budgets.md`). The month-end
  night still reads each window twice, which costs 92 s and no memory. **No number
  moves**: a test holds every batch size to one read's tables, to the byte
  (`tests/test_batching.py`). The owner's decision of 2026-12-09 is recorded: the full
  backfill keeps its 24-hour budget and covers the coverage universe only.

## [0.9.0] - 2026-12-09

V̄, the long-run anchor, and the blend above 63 sessions (roadmap milestone VM-A4, issue
A4-15, norn#55). No model version is published yet, so none changes.

**Numbers move.** HAR's month-end values at 126 and 252 sessions are now served,
blended toward V̄ (methodology §6.6); 0.7.0 to 0.8.0 served none. The EWMA fallback
(step 2) for HAR above 63 is capped and blended toward V̄ instead of h·σ². Nothing at 63
sessions or below changes.

- `norn.volatility.longrun` computes §6.10 at each month-end: the own long-run variance
  V^LR and the sample kurtosis about a zero mean (clamped to [3, 30]) over the refits'
  fit window, or an aggregate's expanding window; the size bucket's peer median in
  levels; τ² from the variance of log V^LR (divisor n − 1) less the mean sampling
  variance; the intensity s clamped to [0.20, 1]; ln V̄ between them. Sums are exact
  (`math.fsum`). A window that is short (`history_min_lr` = 63), stale, or gives a
  value that is not positive and finite is refused under ADR 0005's codes and is
  nobody's peer; a bucket of fewer than `peer_min` = 5 peers, and a security in no
  bucket, take V̄ = V^LR, flagged `no_peer`. The owner confirmed 63 and 5 on
  2026-12-09. `LongRunConfig` (`LONG_RUN_V1`) holds the numbers, and `WalkForwardConfig`
  holds it and the aggregates' configuration.
- `norn.walkforward.long_run_anchors` reads every bucket member's window, walked or
  not, before the walk, so a run over a subset sees the whole bucket. A member it cannot
  read stops the run (exit 3). The walk checks the cross section's own moments against
  its own window (exit 4 if they differ) and refuses a month-end refit without its V̄
  (exit 3). Its result gains an `anchors` table: V̄, s, the peer median, τ², the
  bucket, the peer count and the own moments at every month-end refit, accepted or
  refused, for `security_param.long_run_var_shrunk`. GARCH's horizons above 63 are
  derived from that value on read. A refused V̄ leaves HAR at 126 and 252 absent on that
  month-end, counted under the refusal's code.
- `norn.aggregates.aggregates(final_review=True)` keeps the size-bucket review at the
  run's last session when that session closes its month. It reads the calendar ahead to
  the next session, from the published XNYS schedule, and nothing else past `end`. A
  run ending on a month-end therefore has that month-end's buckets. The default output
  is unchanged.
- `norn.walkforward.served_har_horizons` is removed: every horizon of HAR's
  configuration is served.
- Tests: `tests/test_longrun.py` works §6.10 by hand (a bucket clamped at s = 0.20, a
  noisy member shrunk to s ≈ 0.824, τ² = 0, the clamps and every refusal). The walk
  tests check that V̄ moves HAR above 63 by exactly w̄_h · h · ΔV̄, plus the exit codes.
  The golden run recomputes every bucket's median, τ², s and V̄, and a subset run sees
  the whole bucket. The anchors join the leakage test.

- The leakage test (roadmap milestone VM-A4, issue A4-12, norn#16;
  `tests/test_leakage.py`). Every input dated after t* is rewritten, and coverage, the
  realized estimates, the aggregates and the walk-forward are unchanged on and before
  t*, bit for bit. An injected fit window ending at t* + 1 is caught. A statement known
  after its period end is not read early. Every read in `norn.data`, and every column
  of each read, is perturbed or held with a stated reason. Tests and documents only:
  nothing that ships changes.

## [0.8.0] - 2026-12-08

The stale-price refusal in the fits (roadmap milestone VM-A4, issue A4-16, norn#56). No
model version is published yet, so none changes.

- `stale_input` joins ADR 0005's reason codes (`norn.errors.FallbackReason`, and HAR's
  `norn.errors.HarRefusal`), in an A4-16 amendment. A GARCH-t, GJR-skew-t or HAR refit
  whose fit window holds more than `stale_run_max` (10) consecutive valid returns
  exactly zero is refused `stale_input` before the fit, and takes the fallback rule's
  steps 1 and 2 (methodology §3.4, §6.7). History is checked first, per model: a window
  short of history is still `short_history`. A run of 10 is fitted; a run of 11 is
  refused. `norn.realized.longest_zero_run` counts the run, clipped at the window.
- HAR's `lags_missing` at an origin stays absent and counted, with no fallback: the
  owner confirmed this reading on 2026-12-08 (ADR 0005, A4-10 amendment).

### Numbers move

- A security whose fit window holds a stale run of more than 10 zero returns no longer
  gets a fitted GARCH or HAR value from that window: from the first refit whose window
  holds the run, and while the run stays in the 2,520-session window, its rows carry the
  last accepted parameters for up to 3 calendar months (step 1), then the EWMA state
  (step 2), flagged `stale_input`. Other securities are unchanged.

## [0.7.0] - 2026-12-07

The walk-forward driver and the fallback rule (roadmap milestone VM-A4, issue A4-10,
norn#14). Nothing here changes a model version, since none is published yet.

- `norn.walkforward`: daily origins for every model's state, month-end origins (the
  month's last XNYS session, from the published calendar) for HAR's 63-, 126- and
  252-session values, and month-end refits of GARCH-t, GJR-skew-t and HAR on the most
  recent 2,520 sessions (504 valid returns for GARCH), with the fixed-parameter filter
  between them. Every parameter set records `training_start` and `training_end`; a
  forecast at t uses the latest refit on or before t. ADR 0005's fallback rule: (1) the
  last accepted parameters carried forward while at most `fallback_max_age_months` (3)
  calendar months old, (2) the EWMA state under the challenger's series, (3) no value,
  absent and counted. Every fallback row carries its step, its code and a reason
  string. `UnknownFitFailure`, or any other exception from a fit, is exit 1; it is
  never mapped to a code. `check_integrity` refuses `training_end` after the origin,
  and fallback rows that break the rule (exit 4); the driver applies it to its own
  output. Results are typed pyarrow tables sorted by origin, security, model and
  horizon (rows, absences, refits, parameters, HAR coefficients), with no artifact
  (VM-A6). A run hands its final state (`WalkForwardState`) to the next, and two
  chunks split at a month-end equal one run, to the bit, on the golden fixture.
- HAR's `lags_missing` at an origin is absent and counted, with no fallback: the most
  conservative reading, for the owner to confirm (ADR 0005, A4-10 amendment, which
  names the alternative). `no_range` at a daily origin is absent and counted too.
- HAR serves 1, 5, 21 and 63 sessions only. At 126 and 252 §6.6 blends toward V̄
  (§6.10), which is not built (norn#55): those regressions are fitted and their
  coefficients kept, but no value is served, since the unblended one would be a
  plausible wrong forecast (`norn.walkforward.served_har_horizons`).
- `norn.model.WalkForwardConfig` and `WALK_FORWARD_V1`: the walk-forward's numbers in
  one place, checked for agreement across the GARCH, HAR, realized and universe
  configurations. `norn.model.configuration()` now names VM-A6, where a model
  version's whole configuration is assembled.
- `norn.universe.types_by_session` and `norn.realized.per_security` are public, for the
  driver.
- Fix: a HAR value no longer depends on which other origins are computed with it. The
  values were a matrix product, whose summation order BLAS chooses by the matrix's size,
  so the same origin could differ in the last bit between a one-month and a one-year
  run. Each value is now summed term by term in a fixed order. **Numbers move** in the
  last bit at most.
- Methodology §6.7–§6.9 made exact at A4-10: the age in calendar months, HAR's
  absences, the cold start and the chunk handoff. §6.7 now states that the stale-price
  refusal (`stale_input`) is not built and not in ADR 0005's list (norn#56).

## [0.6.0] - 2026-12-07

- The return screen takes a bad print's reversal with it (norn#51, decided by the owner
  on 2026-12-07). A return above `return_screen_upper` is a bad print. The next bar's
  return is computed from the same bad close, falls inside the screen, and used to
  enter every estimate as valid: in the golden fixture, 1011's −85.7% reversal put
  `cc_21` at 0.185 per session for the 21 sessions after the print. Both returns are
  now excluded and counted as screened, by one function, `norn.universe.screen_pairs`,
  which the coverage count and `norn.realized.classify` share. The coverage read
  reaches one session before the history window, so a reversal on the window's first
  session is recognised. `Returns.reversal` tells the reversal from the print, so the
  aggregates still use the reversal's close, which is a good one. Methodology §3.2 says
  so. **Numbers move**: every estimate, valid-return count and eligibility whose
  window holds a reversal; nothing is published yet, so no model version changes.

## [0.5.0] - 2026-12-07

HAR-RV and the aggregates (roadmap milestone VM-A4, issues A4-8 and A4-9, and HAR's part
of A4-11). Nothing here changes a model version, since none is published yet.

- `norn.volatility.har`: HAR-RV (Corsi 2009) as direct regressions for h = 1, 5, 21
  (daily) and 63, 126, 252 (month-end), by OLS on the GARCH refits' rolling window
  (`fit_window_max`, ending at the month-end origin, `training_end` recorded), with the
  values at each daily origin computed from the stored coefficients and refused for an
  origin before `training_end` (exit 4). The realized measure is o² + GK on a bar with
  a range, or x², one proxy per window: x² for aggregates, funds and windows with more
  than 10% of bars lacking a range. Refusals: `short_history`, `singular_design`
  (scaled condition number above `har_cond_max`), `no_range`, `nonpositive_forecast`
  (never clipped) and the HAR-local `lags_missing`. The month-end values feed the
  existing cap-and-blend (`blended_horizon_variance`).
- `norn.aggregates`: the market and five count-quintile size buckets, point in time:
  weights from caps at the close of s − 1, buckets from each month-end review held to
  the next, halted members carried at zero return with the gap return on reopening,
  delisted members dropped once the delisting is known, screened returns excluded and
  counted. Every exclusion is counted by session and reason, every delisting is listed
  and `pending_delistings` marks it pending until fu's imputed return is loaded. A
  configuration asking for sectors exits 3 naming fafnir ADR 0028; the target aggregate
  is VM-A8's (`planned`).
- `norn.realized`: `aggregate_returns` and `aggregate_estimates`, so an aggregate's
  validity is the one rule of `classify` and its range estimators are refused
  `no_range`.
- `norn.model`: `HarConfig` (`HAR_V1`) and `AggregatesConfig`'s defaults (`AGGREGATES_V1`);
  new keys `har_lags_missing_max`, `halt_carry_max_days`, `member_share_class_role` and
  `member_currency` (Appendix A, confirmed by the owner). `norn.errors`:
  `singular_design` and `nonpositive_forecast` join `FallbackReason` (ADR 0005,
  amendment); `HarRefusal`.
- Methodology: §4.2–§4.3 state the aggregates' rules the text left open; §6.8 is
  corrected (one proxy per window governs; rows at 63 sessions are 42, 38 and 22, not
  "about 41 and 21"; the target's coverage rule; the scaled condition number;
  `lags_missing`); §11.4 and §14 add `share_class_role` as current-only.
- Tests: the measure, regressors and values by hand; a hand-built aggregate; the
  golden fixture's hard cases; recovery on a simulated HAR process with tolerances
  from the sandwich covariance at the truth, and a planted one-session misalignment;
  no look-ahead and chunk invariance.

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
