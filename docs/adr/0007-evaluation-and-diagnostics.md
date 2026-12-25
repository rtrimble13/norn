# ADR 0007: Evaluation and diagnostics in two layers, with thresholds outside the model

- Status: Accepted (G1, 2026-12-06)
- Date: 2026-12-06
- Decided at: G0, 2026-12-06 (memo Q4, job 1 option 1 and job 3 option 1; Q4b; Q11b)
- Related: [ADR 0003](0003-catalog-benchmarks-and-promotion.md) (benchmarks,
  promotion, the pending rule), [ADR 0005](0005-walk-forward-cadence-and-fallback.md),
  [ADR 0006](0006-data-in-artifacts-out.md),
  [ADR 0008](0008-versions-registry-and-lifecycle.md); fu ADR 0008 (the pattern and its
  amendment on thresholds); methodology, the scoring and diagnostics sections; fafnir
  ADR 0042 (forecast data quality: SQL checks, dorq, interim checks)
- RV-IDs: RV3, RV6, RV10, RV15

## Context

Accuracy is a requirement, not a report (RV3): every forecast is scored against what
happened and against its benchmark, and the scores are stored and served. Three jobs
were separated in the memo (Q4):

- **Input quality.** An open error-level DQ flag on a bar in a fit window or at the
  origin. The owner chose *produce and flag*: the forecast carries an `input_dq` flag
  and the flag ids in lineage, and is never silently excluded.
- **Output quality.** Per-series anomalies are dorq's, set-based invariants are
  fafnir's SQL and loader checks (fafnir ADR 0042). Neither is norn's code, but norn
  writes what they read.
- **Evaluation and model fit.** In norn, in two layers, as fu ADR 0008 does: a generic
  layer that knows nothing of norn, and a model layer.

Forecast tests are easy to get subtly wrong. Overlapping h-session targets make
errors serially correlated up to lag h − 1, so a test with ordinary standard errors
overstates significance. A target read before its window has closed is look-ahead.
A score that skips delistings is survivorship-biased.

## Decision

### Two layers

1. **`norn.evaluation.generic` takes arrays and returns statistics, and imports
   nothing else from norn.** A test holds it to that. It is extracted into its own
   package when a second consumer appears, not before. It holds:

   | Area | Statistics |
   |---|---|
   | Variance forecasts | QLIKE and MSE losses; Mincer–Zarnowitz regression (intercept, slope, R², joint test) |
   | Comparison | Diebold–Mariano on loss differences |
   | VaR and ES | Kupiec's proportion-of-failures test; Christoffersen's independence and conditional-coverage tests; the ES backtest named in the methodology |
   | Returns | out-of-sample R² against a stated baseline; Clark–West for nested comparisons |
   | Standard errors | HAC (Newey–West) with a lag count the caller must give |

   **Every test on h-session targets uses HAC errors with at least h − 1 lags.** The
   lag count is an argument with no default; the model layer passes at least h − 1
   and records what it used.
2. **`norn.evaluation.model` uses norn's objects.** It builds targets, pairs forecasts
   with them, applies the pending rule, aggregates, and computes fit diagnostics:
   standardized-residual Ljung–Box on z and z², a sign-bias test for the GJR models,
   convergence and fallback rates by reason, the distribution of persistence and κ
   across fits, parameter change between consecutive refits, HAR coefficient signs,
   and term-structure consistency (derived horizons against stored ones where both
   exist).

### Targets and scoring

3. **A target is read only after maturity.** The realized target of a forecast with
   origin t and horizon h is built from sessions t + 1 … t + h, and only by a `norn
   score` run whose as-of date is on or after t + h with that session's data loaded.
   A scoring run that would read an immature target refuses (exit 4).
4. **The pending rule** ([ADR 0003](0003-catalog-benchmarks-and-promotion.md),
   decisions 10 and 11) is applied here, once. A target is scored, pending (with
   `pending_reason` `delisting_return_not_loaded` or `member_pending`) or refused
   (counted by reason, never written as a value); pending targets are re-examined by
   every later score run, and the accuracy aggregates they touch are recomputed, as a
   new run, when they resolve (fafnir ADR 0040 §8).
5. **What is scored.** Every forecast series against its realized target and against
   its benchmark on the same origins and securities; fu's one-day specific-risk and
   factor-implied variance forecasts against the same targets once fu's runs are
   loaded.
6. **Accuracy aggregates** are stored, never per-forecast losses: by series, level,
   horizon, month, provenance (`live`, `backfilled`), `input_dq` (flagged,
   unflagged) and fallback (with, without). Each row carries the number scored, the
   **pending count** and the refused count, so no accuracy figure is read without its
   denominator. Live and backfilled accuracy are never pooled.

### Thresholds

7. **Thresholds are a separate, versioned diagnostics configuration**
   (`DiagnosticsConfig`, version 1), as fu ADR 0008's amendment: a threshold decides
   what is flagged, not what is computed, so it is **outside the model hash**. It is
   **part of the run id**: the artifact records the thresholds and breaches it was
   written with, and the configuration is recorded in the manifest as a
   `norn_diagnostics` input. `norn run reproduce` re-uses the recorded configuration;
   `norn diagnose --diagnostics FILE` re-judges stored values under another without
   changing the artifact.
8. **`norn diagnose` exits 5 on any breach** and lists the breaches in its JSON
   output; that exit code is what raises the alert in fafnir's morning report. First
   thresholds (fallback rate, convergence failure rate, Kupiec and Christoffersen
   rejections, MZ slope far from one, pending share, refused share) are set at VM-A8
   and reviewed on the pilot (G3).
9. **Diagnostics never block a promotion by themselves.** Promotion follows
   [ADR 0003](0003-catalog-benchmarks-and-promotion.md)'s rule and fafnir's structural
   checks. dorq's findings flag and alert, never block (memo Q4b).

### Output rows

10. Rows are summaries in the shape fafnir's `forecast` schema loads (fafnir ADR
    0038): `date` (null for a whole-run statistic), `scope`, `name`, `series`,
    `level`, `horizon`, `value` (null where it does not exist, never NaN),
    `threshold`, `breached` (never null). Nothing is per security.

## Consequences

- Every accuracy figure states its pending and refused counts, and live and
  backfilled are reported apart, as the master's known limitations require.
- The generic layer can be reused by alpha-tango's `forecast-model-health` skill and by
  portable through norn's library, with one implementation of every test.
- Changing a threshold needs no new model version and no recomputation, only a
  re-judgement.
- A forgotten HAC lag cannot happen silently: the argument has no default.

## Alternatives considered

- **Evaluation in fafnir, in SQL and Python (Q4 job 3 option 2).** A second
  implementation of the tests, apart from the code that makes the forecasts.
- **Excluding flagged inputs (Q4 job 1 option 2).** Hides exactly the rows a reviewer
  needs to see; scoring flagged and unflagged apart does the same job openly.
- **Per-forecast losses stored.** About the size of the forecasts again, for numbers
  that are cheap to recompute from the stored targets.
- **Thresholds in the model hash.** Every threshold change would be a full-history
  recomputation.

## Amendment (2026-12-16): the first thresholds and the score run (A8-4)

- **Version 1** (`norn.evaluation.model.DIAGNOSTICS_V1`), to be reviewed on the pilot
  at G3 (A11-1). Fit, per series × refit date over the level's fits:
  `nonconverged_share` above 0.05; `fallback_share`, `persistence_capped_share` and
  `ljung_box_sq_10_reject_share` above 0.25. Output, per series over the run's state
  rows with a value: `fallback_share` above 0.25. Evaluation, per series × horizon ×
  provenance over a score run's forecasts: `pending_share` above 0.02, `refused_share`
  above 0.10, `mz_beta_gap` = |β − 1| above 0.5, and `kupiec_p_95|99` and
  `christoffersen_p_95|99` below 0.01. The configuration also carries the fit
  diagnostics' own numbers (`FitDiagnosticsConfig`).
- **Where it is recorded.** Decision 7's "`norn_diagnostics` input" is the manifest's
  `diagnostics` block, which the contract has for it: the configuration whole and its
  hash. An input entry would need a `duk` lineage block, which a configuration does not
  have.
- **Names.** The `diagnostic` dataset has no horizon and no provenance column
  (fafnir's layout), so an evaluation row is named `<statistic>_h<h>_<provenance>`, and
  a threshold is set on the statistic. Decision 10's `horizon` lives in the name.
- **Judging.** A statistic with no threshold has `threshold` null and `breached` false;
  a null value is never breached. `norn diagnose` judges under the configuration the run
  recorded, under version 1 when it recorded none, or under `--diagnostics FILE`.
- **What a score run writes.** The contract keeps accuracy out of a realized-set run, so
  a score run writes two kinds of artifact: the targets and the pending register as a
  realized-set run, and per model its accuracy and judged evaluation rows. A month of
  origin is scored whole or refused, since fafnir replaces accuracy rows by key. The
  runs scored are named as `norn_run` inputs, and both artifacts state their `purpose`,
  `score` or `rescore_pending` (forecast contract 1, amendment of 2026-12-16, approved
  by the owner).


## Amendment (2026-12-16): the evaluation report (A8-5)

- **What it is.** `norn report` writes the report a promotion rests on (ADR 0003
  decision 6): one model version, its runs, an as-of and a significance level. It is a
  directory `<report_id>/` of `report.json` and `report.md`, not a run artifact: fafnir
  loads none of it, and a promotion still names the score run whose accuracy rows hold
  the evidence (`fafnir forecast promote --evaluation`). `report_id` is the SHA-256 of
  the report's canonical JSON; nothing in it depends on the time or the host, so the
  same runs, data, as-of, level and code give the same bytes, written once.
- **A period, not a pool of months.** A test over the period cannot be pooled from
  the monthly rows, so the report recomputes the losses from the runs month by month,
  as a score run does, and keeps per origin the sums the test needs; the test then
  runs once over every origin (methodology §9.8, as made exact at A8-5).
- **What it states.** Per challenger, horizon, level, slice (`all`, `fallback_without`
  and `fallback_with`, `input_clean` and `input_flagged`) and provenance, live and
  backfilled apart: the mean QLIKE′ of each over the forecasts both scored, the
  one-sided DM statistic and p with ℓ ≥ h − 1, the counts scored, pending and refused,
  and a verdict. It names the model version and hash, every run (id, manifest sha256,
  provenance), the origins and months, the targets pending, the forecasts not matured,
  the code and every read's lineage.
- **What it does not claim.** `beats` is §9.8's conditions (1) and (2). Conditions (3)
  and (4) need the regime × size slices, which are not built (A8-6, norn#88), and the
  report says that it does not state whether any challenger meets the rule. The
  horizons above 63 sessions, HAR's month-end horizons and the CMAs are listed as not
  scored yet, with no significance claimed (ADR 0003 decision 7).

## Amendment (2026-12-25): the regime, size and liquidity slices, and the whole rule (A8-6)

- **The slices of decision 6 are complete** but for the sector (ADR 0004 decision 6):
  `regime_calm|crisis|unclassified`, `size_1` … `size_5` and `no_bucket`, `liquidity_1` …
  `liquidity_5` and `no_volume`, each known at the close of the origin (methodology §9.7,
  as made exact at A8-6). They are stored in the accuracy rows as any slice is; the
  contract does not change, since fafnir takes any slice code.
- **The market's history is a file of its own.** A regime ranks an origin against every
  session since 1999, about 20 minutes of computing, which neither a night nor every
  report can spend. `norn market-history` makes the file once and extends it; `norn
  score` and `norn report` read it (`--market-history`) and compute only the months it
  lacks. It is not a run's state: it holds no forecast, and a deleted file is made again
  from the warehouse. A run names it as one input, a lineage block whose `read` is
  `norn_market_history`: the relations and source states its reads touched, the sessions
  used and the SHA-256 of their values. A score run without it still scores, and states
  that it made no regime slices.
- **The crossed regime × size cells are the report's**, not stored: they are the promotion
  rule's, over a period, and a monthly cell would be a test of a few origins.
- **The report states the rule** (its layout version 2): §9.8's four conditions for each
  challenger, every cell with its months, and `meets`, `does_not_meet` or
  `not_evaluated`. It remains evidence for the owner's decision (ADR 0003 decision 6).
- **Scoring by columns.** A score run and a report hold a month's forecasts as arrays and
  take its securities a batch at a time, so that a night's five months of origins fit the
  2 GB cap (`docs/performance-budgets.md`). The figures are the same.

## Amendment (2026-12-25): long horizons, ten-day VaR and the ES backtest (A8-6)

- **Horizons above 63 sessions are scored on month-end origins**, as HAR's stored
  horizons are: their blend rests on the month-end's V̄, and daily origins would add
  windows that overlap almost entirely. They are a track record (ADR 0003 decision 7):
  no Diebold–Mariano row, no verdict, no promotion result. The report (its layout
  version 3) lists them under `without_significance`, each with the number of windows
  that do not overlap.
- **Ten-day VaR and ES are backtested on origins ten sessions apart**, counted from the
  model's first origin, and one-day ES beside one-day VaR: `es_z2_95|99` and
  `es_z2_p_95|99` join the VaR measures. The contract does not change, since fafnir takes
  any measure's name.
- **The ES p-value takes an origin's cross-section as moving together**: one draw an
  origin in each simulated history (methodology §9.4, as made exact at A8-6). Independent
  draws would overstate the evidence by about the number of securities.
- **Thresholds judge neither.** The first thresholds (decision 8) judge one-session VaR
  and the horizons up to 63 sessions, as before; an approximation and a track record are
  stated, not alarmed on. The configuration's version does not change.
- **What a night must give.** A 126- or 252-session forecast is scored once its whole
  month of origin is given to a score run as of its maturity or later. fafnir's nightly
  step gives the months of the last 64 sessions, so it scores none of them yet; a score
  run over a backfill does.

## Amendment (2026-12-25): return models (A8-6)

- **`norn score` and `norn report` take a return model's runs** beside volatility runs.
  The measures are methodology §9.5's, in `norn.evaluation.returns`, which uses the
  pairing, slices and pending rule of `norn.evaluation.model`. The contract does not
  change.
- **Baselines.** Zero excess for every series, and the James–Stein mean for the
  CAPM-implied return. They are the evaluation's, not the registry's: neither series
  names a benchmark in its model version, and none is needed there.
- **Tests are over origins**, never over securities, with HAC lags of at least
  ⌈h/21⌉ − 1. Unlike the volatility horizons above 63 sessions, every return horizon is
  tested, as §9.8's rule for a return model requires.
- **A return run is scored with its own model file and its variance model's**
  (`--model-file`, both when neither is built in): the slices are the variance model's.

## Amendment (2026-12-25): the CMAs' track record and the aggregates (A8-6)

- **`norn score` and `norn report` take a CMA model's runs.** The figures are methodology
  §9.6's, in `norn.evaluation.track_record`: errors over month-end vintages with
  Newey–West and Hansen–Hodrick standard errors, and no test, verdict or promotion result
  (ADR 0003 decision 7).
- **Aggregates are scored where they are forecast**, in a CMA model's
  `aggregate_forecast`: on daily returns, as decision 5 has every series, and in the track
  record. A volatility model's run walks no aggregate series (ADR 0008's amendment of
  2026-12-10).
- **`aggregate_target` holds aggregates alone.** fafnir defines its variance as of daily
  returns, which a Treasury bucket does not have, so a class's realized figures are in the
  accuracy rows (`return_realized`, `volatility_realized`). The contract does not change.
- **CMA models scored in one run share their aggregates' definition**; others are refused
  and scored apart, since an aggregate has one realized target.

## Amendment (2026-12-25): fu's one-day risk forecasts (A8-6)

Decision 5 has fu's one-day specific-risk and factor-implied variance forecasts scored
"against the same targets". Made exact in methodology §9.9:

- **Against the same targets, and beside EWMA: the total variance**, the factor-implied
  part plus the specific one. Neither part alone is a forecast of the return's variance,
  and scored as one each would lose by construction, for the part it leaves out.
- **The specific variance is compared with fu's own specific return**, without a
  benchmark or a test. Benchmarks for it are Phase B's (VM-B2).
- **In the evaluation report, not in accuracy rows.** An accuracy row names a registered
  norn series and model, and `factor_risk` is a family reserved for Phase B (fafnir ADR
  0037). norn does not register fu's forecasts as its own. The contract does not change.
- **An absent run is stated**, with the security-origins it leaves out, and is not an
  error: the report of a volatility model does not need fu.
- **No promotion rests on it.** fu's model is promoted in fu.
