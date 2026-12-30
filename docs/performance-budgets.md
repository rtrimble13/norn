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

**A4-18's refining fit.** From 0.18.0 every converged GARCH fit is refined from its
solution at a tighter tolerance, with a larger gradient step (methodology §6.3): 38%
more per fit on 463 of the golden fixture's fits (21.7 s against 15.7 s, one process).
At three quarters of compute, about 30% more overall: on A6-4's measurement the year
chunk about 65 min of its 2 hours, a refit night about 7.3 min of 15, and the coverage
universe's backfill at A4-14's 1.4 s per security-year about 19 h of 24. The pilot
measures it on the host.

**The backfill**, compute only, at 0.80 s:

| Scope | Security-years | 4 cores | 4 cores, at up to 1.05 s |
|---|---|---|---|
| Coverage universe | about 151,000 | about 9 h | about 11 h |
| Every priced security | about 312,000 | about 18 h | about 23 h |

The full backfill covers the coverage universe (ADR 0004). After A4-14 measured about
1.4 s per security-year, the owner decided on 2026-12-09 to keep the 24-hour budget and
hold the full backfill to the coverage universe; the pilot re-measures on the host.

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
- **Read by security batch.** 50 securities at a time (`norn.data.READ_BATCH_SIZE`;
  100 until A6-4): coverage, the realized estimators, the aggregates' coverage and the
  walk read a batch and merge, so memory grows with the batch, not the universe
  (A4-17). 50 securities × 2,520 sessions × 6 fields in float64 is about 6 MB, though
  a worker's read of a cold year held about 100 MiB at 100 securities (A6-4); a whole
  1,260-session panel of every priced security would be about 0.9 GB for six fields,
  and is never held.
- **Freed memory goes back to the system between steps.** Arrow's pool and the C heap
  keep the pages a finished step freed, and the next step's peak sits on top of them;
  the runner hands them back after each step (A4-17).
- **The daily filter advances stored state**, a handful of floats per security, rather
  than refitting or re-reading the window.
- **Streaming writes**: a chunk writes its files and releases its panels before the
  next begins.
- **The parent holds one copy of a chunk's tables, and states pickled** (A6-4): the
  workers sort their batches, the writer copies nothing already in order, and a state
  waits as its pickle (24 MiB for 5,300 securities) rather than as objects (250 MiB).
- **The workers share their imports** (A6-4): their forkserver preloads `norn.run`.

## Disk

Bytes per security-date, tuned encoding (zstd 3, dictionary off, BYTE_STREAM_SPLIT on
floats; float32 values, float64 state and parameters; ADR 0006 decision 6):

| Dataset | Bytes | Measured or estimated |
|---|---|---|
| Realized estimates, kept once | about 58; **68.8** by norn's writer | measured (S4), with the 60-month returns added; A6-2 below |
| State, HAR horizons, parameters with κ, month-end rows, per version | about 43; **41.8** by norn's writer (51.9 with GARCH-t) | measured (S4), state in float64; A6-2 below |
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
| 2026-12-09 | A4-14 | one synthetic year, 5,300 securities, 4 workers, `scripts/time_run.py` | time within every budget but the widest backfill; **memory 2 to 2¾ times the 2 GB cap**; below |
| 2026-12-09 | A4-17 | the same, reading by batches of 100 and handing freed memory back between steps | **every run under the 2 GB cap**: 1.47 GB on the chunk, 1.10 GB at most on a night; below |
| 2026-12-11 | A6-3 | the same runs through `norn compute` itself, writing the artifact and the state (`--compute`) | time within every budget; **memory under the cap, the year chunk by 1%**: 1.98 GB on the chunk, 1.41 GB on the nights; below |
| 2026-12-11 | A6-4 | the chunk through `norn backfill`, in one year chunk and in quarter chunks (`--backfill-chunk`), and the nights after it | time within every budget; **the year chunk 38% under the cap** (1,272 MiB), the quarter chunks 45 to 52%, the nights 53%; below |
| 2026-12-30 | norn#110 | the realized set's year chunk at 10,400 securities (`--compute --realized`), before and after | **352 s to 96 s, 2,403 MiB to 1,072 MiB**, the same rows; the host's times are still to be measured; below |

A6-2 ([norn#25](https://github.com/rtrimble13/norn/issues/25)) recorded bytes per
security-date (below), and A6-4 ([norn#27](https://github.com/rtrimble13/norn/issues/27))
records peak memory at two chunk sizes.

### norn#110: the realized set's year chunk (2026-12-30)

On the host, `norn backfill --realized` took 26 minutes for a month and passed the 2 GB
cap at a year. `scripts/time_run.py --compute --realized --phases chunk --securities
10400 --workers 4` runs the origins of 2023 over synthetic histories from 2012, 2.6
million rows. Four cores; memory is A6-4's measure. The reads are generated in the
process, so **these times leave out the warehouse**.

| Run | Wall | Peak, all processes | At the peak: parent, the rest |
|---|---|---|---|
| 0.41.0 (one process: it ignored `--workers`) | 352 s | **2,403 MiB** | 2,403, 0 |
| 0.42.0, 4 workers, batches of 50 | **96 s** | **1,072 MiB** | 412, 661 |
| 0.42.0, 4 workers, batches of 100 | 88 s | 1,337 MiB | |

The two versions' artifacts hold the same rows and values, and the same counts. Batches
of 100 stand for a batch of 50 with twice the history, which is about what a chunk of
2022 reads.

The warehouse's part, on a local PostgreSQL 16 of 1,500 synthetic securities and 3.8
million bars, one batch of 50 (fafnir 3.92.0):

| `panel_prices`, 50 securities | With the market capitalization | Without |
|---|---|---|
| One year | 0.34 s | 0.12 s |
| Ten years | 3.12 s | 1.07 s |

The realized set for 2022 on that database, reads included and in one process, went from
169 s to 66 s with equal values, refusals and counts.

**Still to measure on the host**: the chunks of 1999 and 2022 against the 2-hour budget,
and January 1999's values against 0.40.0's.

### A6-4: `norn backfill`, a year chunk and quarter chunks (2026-12-11)

`scripts/time_run.py --compute --backfill-chunk year|quarter` runs A6-3's chunk, the
origins of 2023, through `norn.run.backfill`, then the nights from the state it left.
The same machine and 5,300 synthetic securities, 4 workers, batches of 50 (the new
default), the fixed code paths of A6-3's amendment. Memory is the proportional set
size, summed over the processes and sampled every 0.2 s; "parent" and "largest worker"
are each process's own peak, and "at the peak" splits the total's peak between the
parent and the rest (the forkserver and the workers).

| Run | Wall | Peak, all processes | At the peak: parent, the rest | Parent | Largest worker |
|---|---|---|---|---|---|
| The origins of 2023 as one year chunk, cold | **50.2 min** | **1,272 MiB** | 477, 795 | 1,222 | 210 |
| The same origins as four quarter chunks, the first cold | **60.3 min** | **1,121 MiB** | 412, 709 | 850 | 188 |
| — Q1, cold | | 993 MiB | | | |
| — Q2, Q3, Q4, each from the state the one before left | | 1,082, 1,107, 1,121 MiB | | | |
| Ordinary night, 2024-01-02, after the year chunk | **47 s** | **955 MiB** | 242, 712 | 601 | 162 |
| Month-end refit night, 2024-01-31 | **5.6 min** | **954 MiB** | 262, 693 | 668 | 165 |

| Budget | Measured | |
|---|---|---|
| Memory, 2 GB | 1,272 MiB on a year chunk, 1,121 on a quarter chunk, 955 on the nights | **within, the year chunk by 38%**: the box was 20% |
| One backfill chunk, 2 hours | 50 min for a year | within |
| The nightly step, 15 minutes | 47 s and 5.6 min | within |

Peak memory depends on the chunk, because the parent gathers the chunk's tables: the
first quarter chunk, which starts cold as the year chunk does, peaks 279 MiB below it. A year in quarters
takes 20% longer, each chunk reading its own lookback and its own anchors.

How the year chunk came down from A6-3's 2,027 MiB. Each step was measured on the same
chunk, one at a time, so its effect is known:

1. **The writer copies nothing already in order** (2,027 to 1,802 MiB). Each worker
   sorts its batch's tables; the batches are consecutive ranges of security ids and
   every key starts with the id, so the joined tables are in order. The writer keeps a
   table already in key order as it is, and writes a single year unfiltered.
2. **States wait pickled** (1,802 to 1,696 MiB). A state of 5,300 securities is
   250 MiB as objects and 24 MiB pickled. The parent gathered each batch's new state as
   objects, then staged it beside the copy it read back; a chunk that starts from a
   state also held that state whole through its walk. **A6-3's measurement, a first
   chunk, never showed the second cost**: on a quarter backfill before this change,
   the parent's walk sat 220 MiB higher in the second chunk than in the first. Now
   the starting state is split by batch and pickled as soon as it is read, the workers
   return theirs pickled, and the state is encoded before its read-back check
   (`norn.state.stage_encoded`), still before the artifact is written. The batches no
   longer carry a placeholder `run_id` column, 76 MiB of one string on a year.
3. **Batches of 50, not 100** (1,696 to 1,272 MiB). At the peak, the forkserver and
   four workers held 1.1 GB, the largest worker 309 MiB. A worker's batch is mostly
   its read: on a cold year, 100 MiB of read and 60 MiB of walk and assembly for 100
   securities (in-process, by stage). On 800 securities, batches of 50 took 441.5 s
   against 434.8 s (1.5%) and peaked at 1,017 MiB against 1,241.

**A measurement error, and the gap it hid.** The workers are the forkserver's children,
not the measured process's, so `RUSAGE_CHILDREN` never saw them: A6-3's "largest
worker" (0.19 GB on the chunk, 0.44 GB on the nights) was the forkserver's resident set.
And `scripts/time_run.py` imports `norn.run` at its top, so its forkserver preloaded
NumPy, SciPy, arch and pyarrow for every worker to share. Under the `norn` command
the forkserver preloaded only the console script, which imports `norn.run` only when a
command runs: each worker imported them itself, **104 MiB of private memory a worker**
(PSS 114 MiB against 32 preloaded, measured). Net of the one copy the processes
share when preloaded, a production year chunk at A6-3's figures would have run about
0.3 GB above them, over the cap. The forkserver now
preloads `norn.run` (`norn.run.pool_context`), so the CLI's workers share them as
the script's do; a test holds the preload.

What this leaves open:

- **A year chunk that starts from a state was not measured**; a first one was. On the
  quarter backfill the chunks that started from a state peaked 89 to 128 MiB above the
  first, so a year chunk would be near 1.4 GB, 32% under the cap. The pilot (VM-A11)
  measures one on the host.
- **The chunks of one backfill run in one process**, and the quarter chunks' peaks
  rose 25 and then 14 MiB from one to the next. A backfill of 25 year chunks should be
  watched for the same creep: the pilot's backfill reports a peak per chunk.
- Through the three steps the year chunk took 64, 53 and 50 min. The steps change
  little of the work, so the spread is more likely this machine's than theirs; the
  pilot times the host. The fixed code paths cost nothing measurable: the year chunk
  took 50.2 min against A6-3's 50.1, the nights 47 s and 5.6 min against 54 s and
  5.7 min.

### A6-3: `norn compute` itself (2026-12-11)

`scripts/time_run.py --compute` runs each of A4-17's runs as `norn.run.compute`: the
reads by batch, the walk in 4 worker processes by batch of 100, the run id, the
artifact written and the state staged and published. The same machine (4 CPUs,
15.7 GiB) and the same 5,300 synthetic securities; the nights start from the state the
chunk before them left, as on the host.

| Run | Wall | Peak, all processes | Parent | Largest worker (the forkserver; A6-4) | Artifact |
|---|---|---|---|---|---|
| Backfill chunk: the origins of 2023, cold | **50.1 min** | **1.98 GB** (2,027 MiB) | 1.63 GB | 0.19 GB | 65 MiB, 3 files |
| Ordinary night, 2024-01-02 | **54 s** | **1.40 GB** | 0.90 GB | 0.44 GB | 0.2 MiB |
| Month-end refit night, 2024-01-31 | **5.7 min** | **1.41 GB** | 0.88 GB | 0.44 GB | 2.1 MiB |

| Budget | Measured | |
|---|---|---|
| Memory, 2 GB | 2,027 MiB on the chunk; 1,433 and 1,439 MiB on the nights | **within, but the chunk by 21 MiB (1%)**; 30% to spare on the nights |
| One backfill chunk, 2 hours | 50 min, the write included | within |
| The nightly step, 15 minutes | 54 s and 5.7 min | within |

What moved since A4-17:

- **The chunk's peak is now the gathered tables.** The year's three datasets are
  1.32 million `security_state` rows, 0.51 million `security_param` rows and 0.19
  million `security_monthend` rows, 320 MiB in memory, 76 MiB of it the `run_id`
  strings. The parent holds every batch's tables from the workers, then the copy the
  writer sorts by key, on top of the 0.9 GB it holds on any night. A4-17's chunk wrote
  nothing.
- **The nights rose by about 0.3 GB**: the parent from 0.66 to 0.90 GB and the largest
  worker from 0.29 to 0.44 GB. This was not profiled; the nights keep 30% of the cap.
  The ordinary night is faster (54 s against 2.7 min) because the realized estimators
  are the realized set's run (`--realized`), not the model run's.

A year chunk at 1% under the cap is not a margin to run a backfill on, and fafnir's
ADR 0043 §6 fixes the chunk at a calendar year. **A6-4 brings the chunk under the cap
with a stated margin** before any backfill runs: the parent gathers each dataset as
the batches arrive and sorts it without a second whole copy, or the writer takes the
batches, already in security order, as they are. The nights need nothing.

### A6-2: bytes per security-date, by the production writer (2026-12-10)

`scripts/measure_artifact.py`: `scripts/time_run.py`'s synthetic universe at 300
securities (GARCH(1,1)-t returns from 2012, every refit on the full 2,520-session
window), walked over the 2023 chunk (250 origins, 74,955 security-dates) with every
Phase A model and the realized estimators beside them, assembled into the datasets and
written by `norn.artifacts.writer` (zstd 3, dictionary off, BYTE_STREAM_SPLIT on
floats; float32 panel values, float64 state and parameters). One file per dataset;
Python 3.13, pyarrow 26.0.1.

| Dataset | Rows | Bytes per row | Bytes per security-date |
|---|---|---|---|
| `security_realized`, 23 estimates | 74,955 | 68.8 | **68.8** |
| `security_state`, EWMA, GJR-skew-t, HAR | 74,955 | 27.2 | 27.2 |
| `security_param`, the same three, every refit (HAR per horizon) | 25,186 | 42.1 | 14.1 |
| `security_monthend`, HAR at 63, 126, 252 | 10,769 | 3.6 | 0.5 |
| **A version of `us_vol_v1`'s three security series** | | | **41.8** |
| The same with GARCH-t's state and parameters added | | | 51.9 |

Against the sizing report's measured 43 and 58 (S4), the model's datasets are 3% under
and the realized set 19% over; what makes the difference is not established. Neither
is near the 50% that is raised with the owner, and the pilot re-measures both on real
data (VM-A11). The figures are synthetic: real returns compress differently. Writing
the run's four files took 0.2 s.

### A4-14: a synthetic year (2026-12-09)

`scripts/time_run.py` builds 5,300 synthetic securities: 5,000 common stocks and 300
ETFs, one in twenty listed late. Each has GARCH(1,1)-t returns from 2012, so every
refit fits the full 2,520-session window. The script then runs every Phase A volatility
model (EWMA, GARCH-t, GJR-skew-t, HAR, and V̄ across the size buckets), with coverage,
the realized estimators and the aggregates beside them. The walk runs on 4 workers in
batches of 500. Each phase is a fresh process, and its memory is the summed
proportional set size of its processes.

It was measured on a cloud container: 4 vCPU, 15.7 GiB, Python 3.13. That is **not the
host**, which has 4 vCPU and 4 GiB available, so the times are indicative. The
synthetic source stands in for `duk` inside the process. Reading, loading, promoting
and scoring are not in these figures.

| Run | Wall | Coverage | Realized | Aggregates | V̄ cross section | Walk | Peak, all processes | Parent | Largest worker |
|---|---|---|---|---|---|---|---|---|---|
| Backfill chunk: the origins of 2023, cold (15 month-end refits) | **51.2 min** | 25 s | 226 s | 45 s | 142 s | 43.9 min | **5.5 GB** | 5.0 GB | 1.0 GB |
| Ordinary night, 2024-01-02 | **3.0 min** | 20 s | 108 s | 32 s | none | 22 s | **4.3 GB** | 3.5 GB | 0.80 GB |
| Month-end refit night, 2024-01-31 | **8.3 min** | 21 s | 112 s | 39 s | 126 s | 198 s | **4.3 GB** | 3.5 GB | 0.82 GB |
| The same night, batches of 100 | 8.2 min | 24 s | 112 s | 38 s | 129 s | 190 s | **3.4 GB** | 3.5 GB | 0.29 GB |

Compute in the walk was 9,274 worker-seconds over the chunk. That is **1.75 s per
security-year** with the cold start's three extra month-ends, and **about 1.4 s** for a
warm year of 12 refits. A refit night cost 0.118 s per security, and the chunk's 15
month-ends cost the same. Against the budgets:

| Budget | Measured | |
|---|---|---|
| One backfill chunk, 2 hours | 51 min of compute and fixed steps, before reads and the load | within |
| The nightly step, 15 minutes end to end | 3.0 min (ordinary) and 8.3 min (month-end) of norn's compute | within; the month-end night leaves 6.7 min for the load, promotion, scoring and checks, against an estimate of 2 to 5 min |
| Compute per security-year, estimated 0.80 to 1.05 s | about 1.4 s warm | **33 to 75% above**: raised with the owner (the pilot's 50% rule, below) |
| The full backfill, 24 hours | coverage universe (about 151,000 security-years): about 15 h of walk plus about 3 h of fixed steps over 24 chunks. Every priced security (about 312,000): about 30 h of walk | within for the coverage universe; **over** for every priced security |
| Memory, 2 GB (`MemoryMax=2G`) | 4.3 GB on either night, 5.5 GB on the chunk | **over**: the unit would be killed |

Where the memory goes:

- **The parent: 2.5 to 5.0 GB.** Coverage and the realized estimators read the
  history window (2,520 sessions) of every security in one call. On its own, coverage's
  read of every security's prices reaches 2.5 GB. Both functions' documents say to read
  a batch at a time, but neither takes the securities to read, so no caller can. The
  peak grows step by step, because the process keeps what earlier steps allocated.
- **The workers: 0.8 to 1.0 GB each at batches of 500, 0.29 GB at 100.** The window of
  500 securities and the walk's buffers outgrow the 150 to 250 MB baseline the sizing
  report assumed. Batches of 100 cost no time.
- **The month-end night reads every window twice.** V̄'s cross section reads them
  (126 s) before the workers read them again for the walk. The realized estimators
  recompute their whole history window every night (108 s).

The fix was [norn#61](https://github.com/rtrimble13/norn/issues/61): A4-17, below.

Fallbacks on the synthetic data are not comparable with S4's real ones. Its
persistences run to 0.99, near arch's boundary: GARCH-t was refused `nonstationary` on
0.7% of refits, and GJR-skew-t on 1.0%, plus 0.2% `bound`.

### A4-17: memory within the cap (2026-12-09)

The same script and machine, after four changes:

1. Coverage and the realized estimators read the prices, snapshots and bars 100
   securities at a time (`norn.data.READ_BATCH_SIZE`) and merge. Nothing in them depends
   on another security, and a test holds every batch size to the tables of one read, to
   the byte (`tests/test_batching.py`). The aggregates' coverage and V̄'s cross section
   read the same way.
2. The walk's default batch is 100: 0.29 GB a worker against 0.8 at 500, at no cost in
   time.
3. The aggregates turn one security's prices into Python objects at a time, and drop
   them before assembling. Over a year they held every row's at once, beside the
   assembly: about 1.9 GB at their peak, now about 1.1 GB (memray).
4. The runner hands the memory a finished step freed back to the system
   (`release` in the script: Arrow's pool, then `malloc_trim`). Without it the parent
   held 1.4 GB after the realized estimators with 62 MiB of it in use, and the next
   step's peak sat on top. **VM-A6's runner must do the same** (A6-3).

| Run | Wall | Coverage | Realized | Aggregates | V̄ cross section | Walk | Peak, all processes | Parent | Largest worker |
|---|---|---|---|---|---|---|---|---|---|
| Backfill chunk: the origins of 2023, cold | **43.0 min** | 21 s | 197 s | 42 s | 124 s | 36.6 min | **1.47 GB** | 1.52 GB | 0.38 GB |
| Ordinary night, 2024-01-02 | **2.7 min** | 17 s | 92 s | 30 s | none | 21 s | **1.10 GB** | 0.66 GB | 0.29 GB |
| Month-end refit night, 2024-01-31 | **6.1 min** | 17 s | 87 s | 30 s | 92 s | 141 s | **1.06 GB** | 0.73 GB | 0.29 GB |

"Peak, all processes" is the summed proportional set size, which is what the unit's
cgroup is charged; "Parent" is its peak resident set, which counts shared pages whole.
The 2 GB cap is `MemoryMax=2G`, 2,048 MiB, and a GB in this section is 1,024 MiB. The chunk's first minutes shared the machine
with the end of an earlier run, so its wall time is if anything long. The walk's
compute was 8,334 worker-seconds over the chunk, against 9,274 at A4-14.

| Budget | Measured | |
|---|---|---|
| Memory, 2 GB | 1.47 GB on the chunk (the realized estimators over a year), 1.10 GB on an ordinary night, 1.06 GB on a month-end night | **within**: 26% to spare on the chunk, 45% on the nights |
| One backfill chunk, 2 hours | 43 min | within |
| The nightly step, 15 minutes | 2.7 min and 6.1 min | within |

What is left, if the host is tighter:

- **The chunk's peak is the realized estimators over a year**: the batches' tables and
  the merged copy are held together while the merge sorts (0.48 GB and 0.55 GB at
  memray's peak). A merge that sorts one column at a time and lets each batch's go
  would hold about one copy. A chunk of half a year halves it too (A6-4 measures two
  chunk sizes).
- **The month-end night reads each window twice**: V̄'s cross section reads every
  bucket member's (92 s), and the workers read them again for the walk. The double read
  costs time, not memory, since each read is one batch at a time, and the night ends in
  6.1 min against the 15. It stays.
- **The realized estimators recompute their whole history window every night** (87 to
  92 s, the largest fixed step). The state a run leaves (A6-3) could carry them.

### A8-6: a score run (2026-12-25)

`scripts/time_score.py` scores a synthetic artifact of `us_vol_v1@1`'s series over
`time_run.py`'s 5,300 securities: 103 origins in five months, as a night scores them, 2.23
million targets and about 8 million variance forecasts. Same machine type as above (4
vCPU, not the host); the synthetic source stands in for `duk`.

| Score run | Wall | of it the source | Peak resident set |
|---|---|---|---|
| Without the size and liquidity slices | 73 s | 6 s | 1.09 GB |
| With them (the aggregates and the dollar volumes of the months) | **127 s** | 17 s | **1.24 GB** |

Of the peak, 0.36 GB is the script's own table of prices. Both are within the 2 GB cap
and leave the night's 15 minutes. Before 0.34.0 a run held each forecast and target as
Python objects: at the 4 KB a forecast measured on a small run, some 30 GB here. The
market's history (`norn market-history`) is one year of aggregates at a time, 30 to 45 s
each at A4-14: about 20 minutes, once, and seconds a month after.

With ten-day VaR, ES and its simulated p-values, and the horizons above 63 sessions
(0.35.0), the same run takes **145 s**, 19 s of it the source, and peaks at 1.29 GB. None
of its months is old enough for a 126-session target; a month that is reads prices 126
or 252 sessions past its month-end instead of 63.

A CMA model's score run or report (0.37.0) reads the target aggregates over the matured
windows a calendar year at a time: over 5,300 synthetic securities, 44 s and a peak of
1.30 GB for one year, 85 s and 1.42 GB for two. What a year leaves behind is a few
megabytes, so the peak does not grow with the years. One month of origin needs about eleven
years (some 8 minutes); the whole record since 2001 needs every year (some 20).

fu's one-day risk in a report (0.38.0) costs about a second of computing and 30 MB for a
month of 5,300 securities, 49 industries and 14 styles. Its reads, a cross-section and a
matrix a session and a month of specific risk, are not timed yet: the pilot measures them.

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
