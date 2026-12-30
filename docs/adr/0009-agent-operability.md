# ADR 0009: norn is operated by agents through a non-interactive CLI

- Status: Accepted (G1, 2026-12-06)
- Date: 2026-12-06
- Decided at: G0, 2026-12-06 (memo Q10, names; the master roadmap's RV9 and RV12)
- Related: [ADR 0001](0001-package-and-release.md),
  [ADR 0005](0005-walk-forward-cadence-and-fallback.md),
  [ADR 0006](0006-data-in-artifacts-out.md),
  [ADR 0007](0007-evaluation-and-diagnostics.md),
  [ADR 0008](0008-versions-registry-and-lifecycle.md); fu ADR 0010 and its amendments
  (the pattern); fafnir ADR 0043 (the `fafnir-forecasts` unit, `scripts/forecast_update.sh`,
  `forecast-nightly.json`)
- RV-IDs: RV7, RV9, RV12

## Context

The platform is built and run by agents (RV9). An agent can run a command and read
its output; it cannot reliably answer a prompt, parse prose progress or guess whether
a run half-finished. Production runs nightly on the warehouse host under
`fafnir-forecasts`, after `fafnir-dq`, chained by `scripts/forecast_update.sh`, which
branches on exit codes (fafnir ADR 0043).

The project's skills are split by where they run (master roadmap, RV12): the nightly
operations skill, `fafnir-forecasts`, lives in fafnir beside the loader and unit it
drives; the analyst skills live in alpha-tango's `risk-and-forecasting` domain; the
series and model lifecycle mostly changes norn's own code and configuration, so its
skills live in norn.

## Decision

1. **Every operation is a non-interactive command.** Nothing prompts; anything that
   would need an answer has a flag.

   | Command | Purpose |
   |---|---|
   | `norn compute` | compute origins for a model version and write a run artifact |
   | `norn backfill` | the same over a long range, in month-end-aligned chunks; resumable and idempotent |
   | `norn score` | build matured targets, apply the pending rule, write accuracy aggregates |
   | `norn diagnose` | report a run's diagnostics; exit 5 on a breach |
   | `norn run reproduce` | re-run a manifest and compare; exit 6 on a mismatch |
   | `norn series add` | define a research series; write a series-only registry file |
   | `norn series retire` | the registry change for retiring a series; `--purge` refuses |
   | `norn model new` | a draft model file and its registry file, from a version with `--add`, `--remove`, `--set` |
   | `norn model publish` | mark a draft published; `--yes` or `--dry-run` required, and for a CMA version `--owner-review` and `--serves` (ADR 0008's amendment of 2026-12-29); `--evaluation` with `--serves` for another whose challenger won; a built-in version is published in a release (amendment of 2026-12-30) |
   | `norn registry export` | the registry file fafnir's `fafnir forecast registry sync` reads |

   Computing commands take `--fixture DIR` or `--dsn DSN` (exactly one),
   `--state-dir`, `--out`, `--run-type`, and `--model-file` for a version `norn model
   new` made. Every command that writes takes `--dry-run`.
2. **Machine-readable output.** With `--format json` before the command, each command
   prints one JSON object on stdout: `command`, `norn_version`, `status`, the run id,
   what was written, counts (fallbacks, pending, refused by reason), warnings and any
   breaches. A command's own fields never collide with the envelope's. Logs and
   progress go to stderr.
3. **Exit codes, an interface** (`norn.errors.ExitCode`, as fu's):

   | Code | Meaning |
   |---|---|
   | 0 | ok |
   | 1 | unexpected error, or a command not built yet (it names its milestone) |
   | 2 | usage |
   | 3 | input unavailable or invalid (a missing state, a stale fafnir, a gated read, an edited model file) |
   | 4 | an output invariant failed (walk-forward, a non-PSD covariance, an immature target) |
   | 5 | a diagnostic threshold breached |
   | 6 | reproduction mismatch |

   Changing the JSON shape or a code is a breaking change, released as one.
4. **Re-running is safe.** The same model version, origins and inputs give the same
   run id and bytes. A backfill interrupted anywhere resumes from its last completed
   chunk; `norn score` over the same as-of date is idempotent.
5. **Bounded resources.** Chunks with a lookback buffer
   ([ADR 0005](0005-walk-forward-cadence-and-fallback.md)); the nightly run fits the
   unit's memory cap and time budget set in fafnir ADR 0043. Nothing of norn's goes on
   the root disk: on the host, artifacts, state and working files are under
   `/mnt/fafnir-data` (`artifact_dir`, `norn_state_dir`, `norn_work_dir`).
6. **`CLAUDE.md` at the root** is the standing instruction file: the invariants, the
   commands, what needs the owner, where the documents are. It is kept current in the
   same commit as any change that makes it wrong.
7. **Three skills, written at VM-A12**, under `.claude/skills/`:
   - **`add-series`**: specification, implementation, tests (the leakage test and a
     value worked by hand), research runs, evaluation against the benchmark, an ADR,
     a pull request, and, when the owner wants, a new model version;
   - **`retire-series`**: soft retirement keeping lineage, through a new version when
     the series is in production; the purge only through fafnir's operator command;
   - **`promote-model`**: from a draft version to production: the full-history
     backfill (owner-approved), the evaluation against benchmarks, `norn model publish
     --yes` (owner), then the hand-off to fafnir's `fafnir forecast registry sync`,
     load and `fafnir forecast promote` (operator).

   Each states what the agent does without asking (code, tests, research runs, drafts,
   dry runs) and what needs the owner (publishing a version, any full-history load,
   a contract change, a purge). Host steps go to fafnir's `fafnir-forecasts` skill and
   are not repeated.
8. **Runbooks** in `docs/runbooks/`, written with the skills: adding a series,
   retiring a series, making and promoting a model version, reproducing a run. Each
   skill cites its runbook; the runbook is the version a person follows.

## Consequences

- The nightly pipeline is a chain of commands whose exit codes decide what happens
  next, in fafnir's script.
- An agent can add and retire a real series end to end, which is in the master's
  definition of done.
- The skills are versioned and reviewed with the code they drive.

## Alternatives considered

- **All skills in alpha-tango.** The operations skills would sit apart from the code
  and ship to analysts who cannot run them.
- **Interactive commands with `--yes`.** The default would still prompt under a
  scheduler.
- **A long-running service.** Nothing needs one.
- **Different exit codes from fu's.** The nightly scripts and the agents read both
  tools; one table is easier to keep right.

## Amendment (2026-12-16): `norn report` (A8-5)

`norn report` joins the commands of decision 1: the evaluation report a promotion rests
on (ADR 0007's A8-5 amendment). It takes `--as-of`, `--artifact` (repeated), `--fixture`
or `--dsn`, `--out`, `--from`/`--to`, `--provenance`, `--alpha`, `--model-file`,
`--dry-run` and `--allow-dirty`, and prints `report_id`, `report` (the path of
`report.json`), `written` (`written`, `written_before` or `dry_run`) and `verdicts`. It
takes no `--run-type` and no `--state-dir`: a report is not a run and keeps no state.

## Amendment (2026-12-21): the owner authorizes, the host agent runs (fu#60)

Decision 7 named three steps as the operator's: fafnir's `forecast registry sync`,
`forecast promote` and the purge. fafnir's ADR 0010 (amendments 2026-12-21, fafnir
3.76.0) replaces "operator-run" with levels for every platform on the host, fu's and
norn's alike:

- **The agent runs, with no one's approval:** reads, dry runs, routine recovery (what
  fafnir's nightly scripts run themselves: `forecast nightly`, `load`, `dq`,
  `verify`), and norn through the root-owned wrapper `fafnir-host norn`: `compute`
  (research), `backfill` of at most 2 calendar years, `score`, `diagnose`,
  `stage-model`, `export`, `publish --dry-run`.
- **The owner authorizes each item after its dry run, then the agent runs it
  (level B):** `norn model publish --yes` (through `fafnir-host norn publish`), the
  registry sync that publishes, a full history (`fafnir-host norn backfill-history`
  and its loads), `fafnir forecast promote`, and deploying a released norn tag
  (`fafnir-host deploy norn vX.Y.Z`).
- **Authorized alone (level C):** a purge, fafnir's command, one at a time.
- **The operator's (level D):** anything that changes the agent's own access.

The decisions are unchanged: publishing, a full history, a promotion and a purge are
still the owner's. What changes is that the agent on the host runs them once the owner
has said so, and the permission prompt is where that is said. The three skills of
decision 7, when written (VM-A12), state the levels; their host steps stay in fafnir's
`fafnir-forecasts` skill.

## Amendment (2026-12-25): the flags of a return run (norn#19)

`norn compute` and `norn run reproduce` take `--artifact DIR` (repeated), the runs a
return model reads, and `--input-model-file F` (repeated), for a version it names that is
in a file; `compute` also takes `--provenance F`. `norn registry export` takes
`--input-model-file`. All refuse (exit 2) a model that reads no run. A return model
refuses `--state-dir`, and `norn backfill` refuses it as it does a CMA model: it keeps no
state, so its backfill is `norn compute --run-type backfill` over a range. (ADR 0006's
amendment of the same date.)

## Amendment (2026-12-25): `norn market-history` (norn#88)

`norn market-history --model M --to D --file F` makes, or extends by the months complete
at D, the file of the market's returns that the regime slices rank an origin against (ADR
0007's amendment of the same date). It writes the file after each calendar year, so a
stopped run goes on where it ended, and running it again with nothing to add changes
nothing. `--from D` sets a new file's first day (default the model's `realized_start`).
`norn score` and `norn report` take `--market-history F` and never write it. The first
file is a full-history read of prices, a year at a time: on the host it is made once,
with the owner's authorization, as any full-history read is.
