# norn performance budgets

Status: planning document, 2026-12-06, written at VM-A1 from fafnir's
[forecast platform sizing report](https://github.com/rtrimble13/fafnir/blob/main/doc/plans/forecast-platform-sizing.md)
and [fafnir ADR 0043](https://github.com/rtrimble13/fafnir/blob/main/doc/adr/0043-forecast-pipeline-operations.md)
(pipeline operations), both accepted at G1. The figures are estimates, part measured
by the spikes S1 and S4; the pilot (VM-A11, G3) replaces them with measurements.
Where this page and those two disagree, they govern and this page is corrected.
Requirement served: RV16.

## The budgets

norn runs on the warehouse host (4 vCPU, 7 GiB, 4 GiB available, measured
2026-12-06), under the nightly unit `fafnir-forecasts` after `fafnir-dq`, or by hand
for the backfill.

| Run | Budget | Basis |
|---|---|---|
| The nightly step, any night, end to end: plan, compute, load, promote, score, checks, summary | **15 minutes** or less (ADR 0043 §3) | seconds of compute on an ordinary night; 2 to 4 min on a month-end refit night on 4 cores, up to about 5 at production windows |
| The unit's `TimeoutStartSec` | 30 minutes: a guard against a hung read, not the budget | |
| One backfill chunk: one calendar year of origins, every family; read, compute, write, load | **2 hours** or less on 4 cores, resumable | 18 to 47 min of compute (ADR 0043: about 20 to 40), up to about 62 at production windows, plus the reads and a one-year load |
| The full backfill, 2001 to date | **24 hours** of chunk time or less in total, over several days | 9 to 18 h of compute on 4 cores, up to about 23 h |
| Memory, the nightly unit and each backfill chunk | **2 GB** hard cap (`MemoryMax=2G`, ADR 0043 §3; to be confirmed at VM-A11) | below |
| Workers | at most the host's 4 cores; a setting | S1's near-linear scaling on 4 processes |

Rules that go with them (ADR 0043 §3, §6, §7):

- **A night that would compute more than a configured number of origins stops with
  exit 1.** It is a backfill, run by hand.
- **The backfill runs in chunks of one calendar year of origins**, each resumable from
  norn's state, outside the nightly window: no chunk starts between 22:00 and 01:00 ET
  or between 03:45 and 05:30 ET. It never runs at the same time as fu's backfill; an
  exclusive lock in fafnir's runbook enforces that.
- **Nothing of norn's goes on the root disk.** On the host the artifacts, state and
  working files are under `/mnt/fafnir-data` (`artifact_dir`, `norn_state_dir`,
  `norn_work_dir`, which is also norn's `TMPDIR`), and so are its checkout and virtual
  environment. The nightly refuses to start if any of them resolves to the root
  filesystem.

## What was measured before deciding

**Per fit (S1).** `arch` 9.0.0, 50 real series, one process, median milliseconds:

| Model | 1,250 observations | 2,500 observations |
|---|---|---|
| GARCH(1,1)-t | 21.8 | 19.8 |
| GJR(1,1)-t | 28.1 | 26.2 |
| GJR(1,1)-skew-t | 34.1 | 50.8 |

Four processes scaled near-linearly (GARCH-t 4.0 times one process). The daily update
from stored state is an O(1) recursion of about 6 µs a series, against 1.8 to 2.9 ms
for `arch`'s `fix()` and a one-step forecast; it matched `arch`'s forecast.
arima-garch's `ag fit` takes 0.85 to 1.8 s a fit, which is why it is the cross-check
and not the engine (ADR 0002).

**Per security-year (S4).** The year 2024 for 500 securities, one core, 489 s:

| Step | Share |
|---|---|
| GJR-skew-t refits | 50% |
| GARCH-t refits | 28% |
| Derived horizons, VaR and ES | 19% |
| Daily filter | 2% |
| HAR | 1% |
| Rolling realized estimators | under 1% |

About 1.0 s per security-year, three quarters of it refits. Horizons are derived on
read in `duk` (fafnir ADR 0044), so norn does not pay the 19%: **about 0.80 s per
security-year**, up to **about 1.05 s** at production windows of 2,520 sessions (S4's
were at most about 1,000). Reading and loading are not in these figures.
Non-convergence was 0.2% (GARCH-t) and 0.4% (GJR-skew-t).

**The backfill**, compute only, at 0.80 s:

| Scope | Security-years | 4 cores | 4 cores, at up to 1.05 s |
|---|---|---|---|
| Coverage universe | about 151,000 | about 9 h | about 11 h |
| Every priced security | about 312,000 | about 18 h | about 23 h |

## Memory design

Nothing in the spikes measured memory; these are the sizing report's estimates.

| Workload | Expected peak |
|---|---|
| One worker process, baseline (`numpy`, `scipy`, `pandas`, `arch` imported) | 150 to 250 MB |
| An ordinary night | under 1 GB |
| A month-end refit night, 4 workers | 1 to 1.5 GB |
| One backfill chunk | 1 to 1.5 GB |

Memory grows with the security batch and the chunk, never with the length of the
history:

- **Chunks aligned on month-ends, with a lookback buffer** (ADR 0005, ADR 0009): each
  reads its own origins plus the windows it needs (up to 1,260 sessions for the
  realized estimators, 2,520 for a refit).
- **Read by security batch.** 500 securities × 2,520 sessions × 6 fields in float64 is
  about 60 MB; a whole 1,260-session panel of every priced security would be about
  0.9 GB for six fields, and is never held.
- **The daily filter advances stored state**, a handful of floats per security, rather
  than refitting or re-reading the window.
- **Streaming writes**: a chunk writes its files and releases its panels before the
  next begins.

## Disk

Bytes per security-date, tuned encoding (zstd 3, dictionary off, BYTE_STREAM_SPLIT on
floats; float32 values, float64 state and parameters; ADR 0006 decision 6):

| Dataset | Bytes | Measured or estimated |
|---|---|---|
| Realized estimates, kept once | about 58 | measured (S4), with the 60-month returns added |
| State, HAR horizons, parameters with κ, month-end rows, per version | about 43 | measured (S4), state in float64 |
| Realized targets, kept once | about 30 | estimated |
| Per-row scores, per version | 36 to 145 | estimated; measured first in the pilot |

The store, production plus one prior version, is 9.3 to 36.5 GB, and `artifact_dir`
holds up to one version (6.3 to 21.7 GB) during the backfill. Both are on the data
volume, which grows to 160 GB before G5 (VP1).

## What fafnir's reads must meet

norn's night depends on these, set in the sizing report and measured in fafnir:

| Read, over the DSN on the host | Target | Measured at |
|---|---|---|
| `panel_bars`, one year, every security in scope | 60 seconds or less | VM-A3 |
| The nightly read for one session with its lookback | 2 minutes or less | VM-A3, VM-A11 |
| A month-end refit's read of its window, unless norn's state carries it | 5 minutes or less | VM-A3, VM-A11 |

## Measured

| Date | Milestone | Run | Result |
|---|---|---|---|

Nothing yet. A4-14 ([norn#18](https://github.com/rtrimble13/norn/issues/18)) records
one synthetic year of 5,300 securities, the month-end refit night and an ordinary night
apart; A6-2 ([norn#25](https://github.com/rtrimble13/norn/issues/25)) bytes per
security-date; A6-4 ([norn#27](https://github.com/rtrimble13/norn/issues/27)) peak
memory at two chunk sizes.

## What the pilot measures

The pilot (VM-A11, G3) reports each of these against the estimate it replaces, from
the sizing report's list: seconds per security-year by step (refit, filter, realized,
HAR, write) at production windows on the host; wall time per backfill chunk, split
into read, compute, write and load; the full backfill's total chunk time; an ordinary
night and a month-end night end to end; peak RSS on an ordinary night, a month-end
night and a backfill chunk; bytes per security-date for each dataset, written by the
production writer; and non-convergence and fallback rates per model. **A measured
figure more than 50% above its estimate is raised with the owner before the full
backfill proceeds.**
