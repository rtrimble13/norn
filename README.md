# norn

norn is a forecasting engine for the [fafnir](https://github.com/rtrimble13/fafnir)
market-data warehouse. It will compute, point in time and reproducibly, for US
securities, aggregates of them and asset classes:

- **realized estimates**: trailing total and excess returns, close-to-close, EWMA and
  range-based volatility, downside semideviation;
- **volatility forecasts**: EWMA (the benchmark), GARCH(1,1)-t, GJR(1,1)-skew-t and
  HAR-RV, at horizons of 1 to 252 sessions, with VaR and ES;
- **security-return benchmarks**: the James–Stein shrunk mean and the CAPM-implied
  return;
- **capital market assumptions** for asset classes at 3, 5 and 10 years, with bands and
  an asset-class covariance;
- after fu's backfill, **factor-based security risk** and **factor-implied expected
  returns** from fu's factor model.

Every forecast is scored against what actually happened and against its benchmark,
and the scores are stored beside it. norn reads the warehouse only through fafnir's
`duk` utility and writes its results as self-describing run artifacts, which fafnir
loads into its `forecast` schema and store and serves through `duk forecast`, the HTTP
API and MCP.

The name: fafnir is from Norse myth, and the Norns are the figures who know what is to
come.

## Status

**Scaffold (VM-A1, 0.1.0).** The package, the `norn` command, CI and the release
automation exist; every command of [ADR 0009](docs/adr/0009-agent-operability.md)
parses and reports the milestone that builds it, with exit status 1. Nothing is
computed yet. These documents were drafted in `rtrimble13/fafnir` under
`doc/plans/norn/` during planning and moved here at VM-A1, after the planning gate G1.

| Document | What it is |
|---|---|
| [`ROADMAP.md`](ROADMAP.md) | Milestones, exit criteria, dependencies and the drafted issues |
| [`docs/adr/`](docs/adr/) | Decisions 0001–0009, accepted at G1 |
| [`docs/methodology.md`](docs/methodology.md) | Conventions, models, scoring: the numbers' definitions |
| [`docs/test-strategy.md`](docs/test-strategy.md) | What is tested, and what deliberately is not |
| [`docs/performance-budgets.md`](docs/performance-budgets.md) | The nightly and backfill budgets, and what was measured |
| [`CHANGELOG.md`](CHANGELOG.md) | What changed in each release |
| [`CLAUDE.md`](CLAUDE.md) | The working agreement for agents |
| [`.claude/skills/`](.claude/skills/README.md) | The three planned skills, written at VM-A12 |

norn is one repository in a larger project. Its master roadmap, with the decisions,
the milestones and the names every document uses, is in fafnir:
[`doc/plans/operation-fafnir-forecasts-master-roadmap.md`](https://github.com/rtrimble13/fafnir/blob/main/doc/plans/operation-fafnir-forecasts-master-roadmap.md),
and the evidence behind the decisions is in the
[open-questions memo](https://github.com/rtrimble13/fafnir/blob/main/doc/plans/forecast-open-questions.md).

## Install

Linux, Python 3.12 or later. `arch`, NumPy, SciPy and pyarrow are pinned to one exact version each.

From a git checkout of a release tag, editable into the checkout's own `.venv`, with
`norn` linked into `/usr/local/bin`. Every run records the commit it ran, read from the
checkout, and a checkout with uncommitted changes is refused for a daily or backfill
run, so deploy a checkout and upgrade by checking out the next tag:

```bash
git clone https://github.com/rtrimble13/norn /opt/norn
git -C /opt/norn checkout vX.Y.Z
/opt/norn/scripts/install.sh
```

Or with pip, into an environment of your own; with no checkout to read the commit
from, a run needs `NORN_GIT_SHA` set to the release's full commit:

```bash
pip install git+https://github.com/rtrimble13/norn
```

To develop it:

```bash
scripts/bootstrap.sh
make check
```

On the warehouse host norn needs fafnir (for `duk`) installed in the same environment,
at the release that serves `panel_bars`. Its artifacts, state and working files go on
the data volume, never the root disk:

```ini
[forecast]
artifact_dir = /mnt/fafnir-data/forecast-artifacts
norn_state_dir = /mnt/fafnir-data/norn-state
norn_work_dir = /mnt/fafnir-data/norn-work
```

## Use

Every command takes `--format json` before the command name and prints one JSON object.

Compute a month of volatility forecasts from the golden fixture, then score and
diagnose them:

```bash
norn --format json compute --model us_vol_v1@1 --fixture tests/fixtures/golden \
    --from 2003-06-02 --to 2003-06-30 --run-type research \
    --state-dir /tmp/norn-state --out /tmp/norn-out
norn --format json score --fixture tests/fixtures/golden --as-of 2003-12-31 \
    --artifact /tmp/norn-out/<run_id> --out /tmp/norn-score
norn --format json diagnose /tmp/norn-out/<run_id>
```

The return benchmarks read a volatility run and a CMA run that hold the same month-ends:

```bash
norn --format json compute --model us_ret_v1@1 --dsn "$DSN" --run-type research \
    --from 2026-11-02 --to 2026-11-30 --out /tmp/norn-out \
    --artifact /tmp/norn-out/<volatility run_id> --artifact /tmp/norn-out/<CMA run_id>
```

On the host, `--dsn` reads the warehouse through `duk`, and the nightly unit
`fafnir-forecasts` runs `norn compute`, `norn score` and `norn diagnose` through
fafnir's `scripts/forecast_update.sh`.

Reproduce a past run from its manifest:

```bash
norn --format json run reproduce /mnt/fafnir-data/forecast-artifacts/<run_id>/manifest.json
```

Exit status: `0` ok; `1` unexpected error, or a command not built yet; `2` usage; `3`
input unavailable or invalid; `4` output invariant failed; `5` diagnostic threshold
breached; `6` reproduction mismatch.

Reading forecasts is `duk`'s, not norn's:

```bash
duk forecast vol AAPL --as-of 2026-11-30 --horizon 21 --model us_vol_v1 --provenance live
```

## Releases

Every version that reaches `main` is a release: a pull request that changes what ships
raises the version with `make bump BUMP=patch|minor|major`, and merging it publishes the
tag and the GitHub release. See [ADR 0001](docs/adr/0001-package-and-release.md).

## Related repositories

| Repository | Role |
|---|---|
| [fafnir](https://github.com/rtrimble13/fafnir) | The warehouse: reads (`duk`), the `forecast` schema and store, the loader, `duk forecast`, the nightly unit |
| [fu](https://github.com/rtrimble13/fu) | The factor model: the delisting return, and Phase B's inputs. norn copies its pattern |
| [arima-garch](https://github.com/rtrimble13/arima-garch) | The independent reference for norn's GARCH cross-check in CI |
| [alpha-tango](https://github.com/rtrimble13/alpha-tango) | The analyst skills of the `risk-and-forecasting` domain |
| [portable](https://github.com/rtrimble13/portable) | `po` and `risky`, which read forecasts through `duk` |
