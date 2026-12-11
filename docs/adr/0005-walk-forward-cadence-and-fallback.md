# ADR 0005: Walk-forward cadence, the rolling window and the fallback rule

- Status: Accepted (G1, 2026-12-06)
- Date: 2026-12-06
- Decided at: G0, 2026-12-06 (memo Q8 option 1; Q5 for the backfill's compute; Q1-c
  for κ)
- Related: [ADR 0002](0002-engine-arch-with-arima-garch-cross-check.md),
  [ADR 0004](0004-coverage-universe-aggregates-and-asset-classes.md),
  [ADR 0006](0006-data-in-artifacts-out.md),
  [ADR 0009](0009-agent-operability.md); methodology §2 (origin, horizon, target
  window) and the walk-forward section; fafnir ADR 0040 (point-in-time rules), ADR 0043
  (pipeline operations: the unit, its ordering, its memory cap, the backfill window)
- RV-IDs: RV1, RV2, RV9, RV16

## Context

A forecast is honest only if everything it used was known at its origin, the close of
session t (methodology §2). For a fitted model that means the parameters too: a GARCH
fitted on a window ending after t has seen the future, however slightly.

Costs and constraints (memo Q8, Q5, S1, S4):

- A GARCH-family fit costs 20–57 ms; a fixed-parameter filter step costs microseconds
  from stored state. About 5,300 securities filtered daily take 10–15 s; a month-end
  refit night takes 2–4 minutes on four cores.
- Daily origins for derived horizons cost no extra storage: horizons are derived on
  read from daily state (fafnir ADR 0038). Stored horizons (returns, CMAs, the blend)
  cost about 21 times more daily than at month-end.
- GARCH parameters are stable month to month. Expanding windows let old regimes
  dominate; windows shorter than two years make persistence unstable.
- The full backfill is about 34–70 core-hours, 9–18 hours on the host, and must run
  in chunks outside the nightly window and never beside fu's M9 backfill.
- Fits fail: 0.2% of GARCH-t and 0.4% of GJR-skew-t fits did not converge in S4.

## Decision

### Cadence

1. **Daily origins** for realized estimates and for the volatility state of every
   model (EWMA, GARCH-t, GJR-skew-t, HAR): the stored next-session variance and, for
   HAR, its stored 5- and 21-session values. Every horizon up to 252 sessions, and VaR
   and ES, derive from that state.
2. **Month-end origins** (the month's last XNYS session) for stored horizons of 63
   sessions and over, the security-return benchmarks, the long horizons (3, 5, 10
   years), the CMAs and the asset-class covariance.
3. **Refits at month-end.** GARCH-t and GJR-skew-t are refitted, and HAR re-estimated,
   on the month's last session, on a **rolling window of the most recent at most 2,520
   sessions, with a minimum of 504**. Between refits, a **daily filter with fixed
   parameters** advances the state by one session. κ is computed at each refit.
4. **Walk-forward integrity.** Every parameter set records `training_start` and
   `training_end`. For every stored forecast, `training_end ≤ origin`, and a forecast
   at origin t uses parameters from the latest refit on or before t. A test asserts it
   on every row of the golden run; norn's writer refuses (exit 4) an artifact in which
   it fails.
5. **Scoring runs nightly** as horizons mature ([ADR 0007](0007-evaluation-and-diagnostics.md));
   accuracy aggregates are by month.

### The fallback rule

6. **A fit that is not accepted is replaced only by a recorded rule, and flagged.**
   The order, in the model configuration and hashed with it:

   | Step | When | Then |
   |---|---|---|
   | 1 | the refit is not accepted, and the previous accepted parameters are at most `fallback_max_age_months` old (proposed 3) | carry those parameters forward; filter with them |
   | 2 | no such parameters | the family's benchmark: the EWMA state, under the challenger's series, flagged |
   | 3 | the security is short of EWMA's 63 sessions, or the state is non-finite | no value; the row is absent and counted |

   Every row produced under step 1 or 2 carries a fallback flag (the contract's
   `flags` bit) and `fallback_reason`, the code of the refusal behind it. Scoring reports fallback rows separately, and a
   challenger's evaluation is computed with and without them.
7. **Reason codes**, a closed list kept in `norn.errors` and the contract:

   | Code | Meaning |
   |---|---|
   | `short_history` | fewer sessions in the window than the model's minimum |
   | `not_converged` | the optimizer reported failure |
   | `nonstationary` | persistence (α + β, or α + β + γκ) ≥ 1 |
   | `bound` | a parameter at or outside its configured bound |
   | `non_finite` | a non-finite likelihood, parameter or state |
   | `no_range` | a range-based input on a bar without a range |

   An unknown condition is never mapped to the nearest code: it is an error (exit 1)
   until a code is added in a release. An open DQ flag on an input is **not** a reason
   to refuse a fit: the forecast is produced and carries `input_dq` (memo Q4, job 1;
   [ADR 0007](0007-evaluation-and-diagnostics.md)).

### The backfill

8. **`norn backfill` replays the same schedule** over a range, in date chunks, and
   labels every row `backfilled`. Each chunk reads its own sessions plus a **lookback
   buffer** of the longest window it needs (2,520 sessions for a refit, 60 months for
   a trailing return), so memory depends on the chunk, never on history.
9. **Chunks are resumable and idempotent.** A chunk starts from the state the
   previous one stored ([ADR 0006](0006-data-in-artifacts-out.md)); a completed chunk
   is skipped on resume; re-running a chunk with the same inputs writes the same run
   id and bytes. A chunk boundary falls on a month-end, so chunked and single runs
   refit on the same sessions; their outputs agree within the reproduction tolerance.
10. **Bounded resources.** The chunk size is chosen so the peak stays under the memory
    cap fafnir ADR 0043 sets for the unit (`MemoryMax=2G`, with a 15-minute nightly
    budget, both to be confirmed at VM-A11). Security panels
    are float32 except state and parameters, which are float64. Work is parallel over
    securities, never over dates.

## Consequences

- Daily volatility for `risky` and backtests, month-end for everything that is slow or
  stored, at one-twentieth of the storage of daily stored horizons.
- A month-old parameter set is in use on the last day before a refit. That is the
  price of monthly refits and is what the walk-forward test pins down.
- Fallback rows are visible in every score and every count, so a model that "works"
  only because it fell back to EWMA is seen as such.
- The reason codes are an interface for fafnir's checks and the morning report; adding
  one is a release.

## Alternatives considered

- **Everything daily (Q8 option 2).** The most storage and compute, and heavily
  overlapping daily return forecasts that add little.
- **Everything month-end (Q8 option 3).** No daily volatility for `risky` or for
  backtests that rebalance more often.
- **Expanding windows.** Old regimes dominate persistence.
- **Daily refits.** About 21 times the fit cost for parameters that barely move.
- **Falling back silently to EWMA, or to the last value.** A plausible number in place
  of an answer (CLAUDE.md, invariant 11).

## Amendment (VM-A4, A4-6, 2026-12-07): `hessian` joins the reason codes

Methodology §6.7 proposed three codes for this list before VM-A4. The GARCH fits need
one of them now, so it is added in the release that builds them:

| Code | Meaning |
|---|---|
| `hessian` | arch's parameter covariance is non-finite, not positive definite, or cannot be computed |

The owner confirmed this code on 2026-12-07.

`singular_design` and `nonpositive_forecast` (HAR, §6.8) join with HAR's pull request.
The methodology had named the history code `insufficient_history`; this ADR's
`short_history`, which the contract also uses, governs, and the methodology is
corrected. The list is `norn.errors.FallbackReason`.

## Amendment (VM-A4, A4-8, 2026-12-07): `singular_design` and `nonpositive_forecast` join the reason codes

The other two codes methodology §6.7 proposed are added in the release that builds HAR
(§6.8):

| Code | Meaning |
|---|---|
| `singular_design` | a HAR regression's design is too collinear to solve: the condition number of X′X, with each column scaled to unit length, is above `har_cond_max` |
| `nonpositive_forecast` | a HAR value at an origin and horizon is ≤ 0 or non-finite; it is never clipped, and the row takes the EWMA state, flagged |

`singular_design` is a refit's refusal and takes decision 6's steps (1)–(2);
`nonpositive_forecast` is an origin's, and goes straight to step (2) for that origin
and horizon. HAR also refuses an origin whose regressor row cannot be formed (no valid
return on the origin, or more than `har_lags_missing_max` monthly lags missing). That
condition is HAR's own, `lags_missing` in `norn.errors.HarRefusal`, and is **not** in
this list: whether such an origin is served from the EWMA state, and under which code,
is decided with the fallback rule's implementation (A4-10), not mapped to the nearest
code here. The list is `norn.errors.FallbackReason`.

## Amendment (VM-A4, A4-10, 2026-12-07): the fallback rule as built, and `lags_missing`

The walk-forward driver (`norn.walkforward`) builds decisions 1–6 and 9. Four points
the text above left open are fixed there:

- **The age in step 1** is counted in calendar months, from the month of the carried
  parameters' `training_end` to the month of the refused refit. Parameters are carried
  when that count is at most `fallback_max_age_months` (3 in version 1): parameters
  fitted at the end of January are carried at the April refit and not at the May one.
- **Step 3** is per row. A GARCH-family origin with no EWMA state (short of
  `history_min_ewma_har`, or a non-finite state) is absent and counted under the
  refused refit's code, `short_history` before any refit has run. A HAR origin is
  absent and counted when HAR gives no value (`short_history`, `no_range` at a daily
  origin, `lags_missing`), and under step 3 when its step 2 finds no EWMA state.
- **Every row produced under step 1 or 2** carries a human-readable reason string beside
  its code (which refit was refused, which parameters were carried, how old), and the
  step itself.
- **An unknown failure** (`UnknownFitFailure`, an unnamed `HarRefusal`, or any other
  exception from a fit) propagates as exit 1. The driver also applies decision 4's check
  to its own rows (exit 4), and the writer (VM-A6) will apply it again.

**`lags_missing` — confirmed by the owner, 2026-12-08: no value, counted.** A HAR origin whose regressor row cannot be
formed (no valid return on the origin, or more than `har_lags_missing_max` monthly lags
missing) is built in the most conservative reading: the origin has **no HAR value**,
the row is absent and counted under `lags_missing`, and **no fallback is served**. The
fallback rule is for a refit that is not accepted, and at such an origin the refit was
accepted. No code is added to the closed list.

The alternative is to serve the origin from the EWMA state (step 2) under a new
fallback code, `lags_missing`, which would join `norn.errors.FallbackReason` and the
contract in a release. That serves more rows, and every one of them is flagged, but it
gives HAR's series EWMA values on exactly the sessions where the input is thinnest. The
owner decides. Either way is a model-configuration choice, and changing it after a model
version is published is a new model version (ADR 0008).

## Amendment (VM-A4, A4-16, 2026-12-08): `stale_input` joins the reason codes

Methodology §3.4 and §6.7 refuse a fit whose window holds a stale price, and name the
code; the list did not have it, so the walk-forward driver fitted such windows (norn#56).
It is added in the release that builds the refusal:

| Code | Meaning |
|---|---|
| `stale_input` | the refit's fit window holds more than `stale_run_max` consecutive valid returns exactly zero: a stale price (§3.4) |

It is a refit's refusal and takes decision 6's steps (1)–(2), for GARCH-t, GJR-skew-t
and HAR's regressions alike. It is checked after history and before the fit, so a
window short of history is still `short_history`. The list is
`norn.errors.FallbackReason`; HAR's own refusals carry it too
(`norn.errors.HarRefusal`). No model version is published yet, so no version changes.

## Amendment (VM-A6, A6-4, 2026-12-11): the backfill as built

`norn backfill` is `norn.run.backfill`. These points record what building it decided.

1. **A chunk is one `compute`**, a `backfill` run, over the sessions of one period of
   `--chunk`:
   - a calendar year by default, as fafnir ADR 0043 §6 sets it;
   - or a quarter, or a month.

   Each chunk ends on its period's last session, a month-end, except the last, which
   ends at `--to`. So a chunked backfill refits on the sessions one run would (decision
   9).

   Each chunk reads its own lookback, as every run does, and starts from the state the
   chunk before left (ADR 0006's A6-3 amendment). Chunks run one after another; the
   parallelism is over securities within a chunk (decision 10).
2. **It resumes where its outputs end, with no journal of its own.**
   - **A model's backfill** resumes after the last session in its range that has a
     state. A run starts only from the state of the session before it, so a state at a
     session proves that every origin up to it was computed.
   - That state's run must have its artifact under `--out`. Otherwise those origins
     were computed into another directory, or their artifact was removed, and the
     backfill refuses (exit 3) rather than skip them. It checks every state in the
     range, so a range that daily runs covered is accepted only if their artifacts are
     there too.
   - **The realized set** keeps no state. Its backfill computes the sessions that no
     backfilled realized-set artifact under `--out` holds, run by run of consecutive
     sessions, so no chunk spans an origin already held.
   - Nothing computed is computed again, so an interrupted backfill finishes what it
     started, even with another `--chunk`. A chunk stopped part-way leaves no state, and
     is computed again. With the same inputs it has the same run id: its staging is
     replaced, and an artifact it already published is kept (ADR 0006's A6-3
     amendment, point 4).
3. **The output** is one JSON object, in order:
   - every chunk: its dates, `computed` or `complete`, its run id, its artifact and its
     origin count;
   - the session it resumed after;
   - the counts.

   A line per chunk goes to stderr as it ends (ADR 0009 decision 2).
4. **A backfill names its commit**: a dirty checkout is refused before any chunk runs
   (ADR 0006's A6-3 amendment, point 11).
5. **The parent holds one copy of a chunk's tables.** A6-3 measured a year chunk at
   2,027 MiB, 1% under the cap. The parent held every batch's tables, then the copy
   the writer made to sort them, then a filtered copy per calendar year. Now:
   - each worker sorts its batch's tables;
   - the batches are consecutive ranges of security ids, and every dataset's key
     starts with the id, so the joined tables are already in order;
   - the writer keeps a table already in key order as it is, and writes a single year
     unfiltered.

   The bytes are unchanged; a test holds a chunked backfill to one run's rows.
6. **A state waits pickled.** A state of 5,300 securities is about 250 MiB as Python
   objects and 24 MiB pickled. Measuring A6-4 showed a chunk after the first, which
   starts from a state, holding that state whole through its walk while it gathered the
   new one as objects. It then staged the new state beside the copy it read back. Every
   chunk of a backfill but the first would have sat near the cap, and a measurement of
   a first chunk alone does not show it. Now:
   - the starting state is split by batch and pickled as soon as it is read;
   - each worker unpickles its batch's state and returns the state it leaves pickled;
   - the parent encodes the state file from the pickles, frees the objects, and only
     then stages it and reads it back (`norn.state.stage_encoded`).

   The order is ADR 0006's: the state is staged and checked before the artifact is
   written. The batches also no longer carry a placeholder `run_id` column, which on a
   year chunk was 76 MiB of one string.
7. **The workers share their imports, and walk 50 securities a batch.**
   - `norn` imports `norn.run` only when a command runs. The forkserver preloaded
     only the console script, so each worker imported NumPy, SciPy, arch and pyarrow
     into its own memory, 104 MiB a worker. `scripts/time_run.py` imports `norn.run`
     at its top, so it never showed this. The server now preloads `norn.run`
     (`norn.run.pool_context`).
   - A worker's batch is mostly its read. At 100 securities, four workers held
     1.1 GB of a year chunk's 1.7 GB peak. `norn.data.READ_BATCH_SIZE` is now 50,
     which changes no output (`tests/test_batching.py`) and costs 1.5% in time on
     800 securities.
