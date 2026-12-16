"""The evaluation report a model version is promoted on (A8-5, norn#35; ADR 0003
decisions 6-7, ADR 0007; methodology §9.3, §9.8).

:func:`report` compares each challenger with its benchmark over a whole period of
out-of-sample origins, from the volatility runs it is given and the warehouse, as of a
session. It writes a directory ``<out>/<report_id>/`` holding ``report.json`` and
``report.md``, and nothing else; it writes no artifact for fafnir to load. The stored
accuracy rows are per month of origin (§9.7), and a Diebold–Mariano test over a period
cannot be pooled from monthly tests, so the report recomputes the losses from the
runs, month by month, the way a score run does (:mod:`norn.scoring`, steps 1-4: the
same reads, the same forecasts, the same targets and pending rule), and keeps of each
month only the per-origin sums the test needs (:func:`norn.evaluation.model.period_losses`).

**What it states.** Per challenger, horizon, level, slice and provenance
(:func:`norn.evaluation.model.comparisons`): the mean QLIKE′ of the challenger and of
its benchmark over the forecasts both scored, the one-sided Diebold–Mariano statistic
and p on the per-origin mean differences with HAC lags of at least h − 1, and a
verdict at ``alpha`` (``promote_alpha``, 0.05 by default and recorded). ``beats`` is
conditions (1) and (2) of §9.8: the challenger's mean loss is lower and the test
rejects. Conditions (3) and (4), the regime × size cells, are not evaluated yet, and
the report says so: it never states that a challenger meets the promotion rule. The
slices are ``all`` (as served, fallback rows included) and ``fallback_without`` and
``fallback_with``, with ``input_clean`` and ``input_flagged`` beside them; live and
backfilled are never pooled. The report names the model version and its hash, every
run it rests on (run id, manifest sha256, provenance), the origins and months, the
forecasts scored, pending and refused, the targets pending, the forecasts whose target
had not matured, the code, and the lineage of every read.

**Without significance claims** (ADR 0003 decision 7): the horizons above 63 sessions,
HAR's month-end horizons and the CMAs carry a track record, never a test. Their
scoring is not built yet (the score run's ``scoring_partial`` limitation); the report
lists each such horizon of the model's series as not scored, and states that no
significance is claimed for them.

**Reproducible.** ``report_id`` is the SHA-256 of the report's canonical JSON without
it. Nothing in the report depends on the time it was made or the host: the reads'
lineage is recorded without ``read_at``. The same runs, data, as-of, level and code give
the same directory, byte for byte, written once.
"""

from __future__ import annotations

import hashlib
import json
import shutil
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import date, timedelta
from pathlib import Path
from typing import Any

from norn import library as L
from norn import scoring as S
from norn.artifacts.manifest import code_block
from norn.artifacts.registry import canonical_json
from norn.data import READ_BATCH_SIZE
from norn.errors import InputError, UsageError
from norn.evaluation import model as M
from norn.model import ModelVersion, WalkForwardConfig
from norn.realized import realized_targets
from norn.run import SourceFactory, fingerprint, release, unique_lineage

#: The report's layout; a change to what it states or how is a new version.
REPORT_VERSION = 1
#: ``promote_alpha`` (methodology §9.8): evaluation configuration, outside the model hash.
DEFAULT_ALPHA = 0.05
#: The cadence of the origins a report compares (daily origins only, as scored).
CADENCE: M.Cadence = "daily"

PROMOTION_RULE = {
    "evaluated": [
        "(1) the challenger's mean QLIKE is lower than its benchmark's (over the forecasts "
        "both scored; QLIKE' differs from QLIKE by a term of the target alone, so the "
        "difference of the means is the same)",
        "(2) the one-sided Diebold-Mariano test rejects at alpha, HAC lags at least h - 1",
    ],
    "not_evaluated": [
        "(3) a lower mean QLIKE in at least promote_slice_share (0.70) of the regime x size "
        "cells with at least promote_slice_min_origins (24) origin months",
        "(4) no regime x size cell where it is worse with one-sided p < 0.05",
    ],
    "statement": "beats is conditions (1) and (2) of methodology 9.8 only. The regime and "
    "size slices are not built yet, so this report does not state that any challenger "
    "meets the promotion rule; the owner decides at G3 and G6 (ADR 0003 decision 6).",
}

WITHOUT_SIGNIFICANCE = (
    "Long horizons and CMAs are reported, not tested (ADR 0003 decision 7): a track "
    "record over rolling vintages, without significance claims."
)
NOT_SCORED = "not_scored_yet"


@dataclass(frozen=True)
class ReportResult:
    """What a report run wrote, or found written before."""

    report_id: str
    path: Path
    written: str  # written, written_before or dry_run
    verdicts: Sequence[Mapping[str, Any]]

    def summary(self) -> dict[str, Any]:
        return {
            "report_id": self.report_id,
            "report": str(self.path / "report.json"),
            "written": self.written,
            "verdicts": list(self.verdicts),
        }


def report(
    artifacts: Sequence[Path],
    as_of: date,
    source: SourceFactory,
    out: Path,
    *,
    git_sha: str,
    models: Mapping[str, ModelVersion] | None = None,
    provenance_of: Mapping[str, str] | None = None,
    months: tuple[date, date] | None = None,
    alpha: float = DEFAULT_ALPHA,
    batch_size: int = READ_BATCH_SIZE,
    dry_run: bool = False,
) -> ReportResult:
    """The evaluation report of one model version's runs ``artifacts`` as of ``as_of``,
    into ``out`` (module docstring). ``months`` (first, last; first days) limits the
    months of origin; by default every month of the runs' origins before the as-of.
    Every month is whole, as a score run's (:func:`norn.scoring.check_whole_months`).
    ``dry_run`` computes the report and writes nothing."""
    if not artifacts:
        raise UsageError("a report is given at least one run (--artifact)")
    if not 0.0 < alpha < 0.5:
        raise UsageError(f"a report's significance level is in (0, 0.5), got {alpha}")
    runs = [S.read_run(Path(a), models, provenance_of) for a in artifacts]
    specs = sorted({r.model.spec for r in runs})
    if len(specs) != 1:
        raise UsageError(f"a report is of one model version; the runs given are of {specs}")
    model = runs[0].model
    assert isinstance(model.config, WalkForwardConfig)
    ids = [r.run_id for r in runs]
    if len(set(ids)) != len(ids):
        raise UsageError("a run is given twice")
    src = source()
    first = min(min(r.origins()) for r in runs)
    calendar = src.calendar(first - timedelta(days=14), as_of)
    sessions = sorted(
        d
        for d, is_open in zip(
            calendar.table["date"].to_pylist(), calendar.table["is_open"].to_pylist(), strict=True
        )
        if is_open
    )
    if as_of not in sessions:
        raise InputError(f"the as-of {as_of} is not an XNYS session")
    given = sorted({o for r in runs for o in r.origins() if o < as_of})
    period = S._months(given)
    if months is not None:
        period = [m for m in period if months[0] <= m <= months[1]]
    if not period:
        raise InputError(f"{model.spec}: no origin of the runs given is before {as_of}")
    by_origin = S.check_whole_months(
        runs, period, sessions, as_of, model.config.forecast_origin_start
    )
    benchmark_of = _benchmarks(model)
    params = S.fits(runs)
    losses = M.PeriodLosses(benchmark_of)
    lineage = [calendar.lineage]
    origins: list[date] = []
    not_matured = targets_pending = 0
    for month in period:
        wanted = {o for o in given if o.replace(day=1) == month}
        origins.extend(sorted(wanted))
        group = [r for r in runs if any(r in by_origin[o] for o in wanted)]
        f = S.vol_forecasts(group, wanted, sessions, as_of, params=params)
        not_matured += f.not_matured
        variance, _var = f.tables()
        if variance.num_rows == 0:
            continue
        requests = sorted(
            {
                (int(r["security_id"]), r["origin_date"], int(r["horizon_sessions"]))
                for r in f.variance
            }
        )
        del f
        targets = realized_targets(src, requests, as_of, batch_size=batch_size)
        lineage.extend(targets.lineage)
        targets_pending += targets.pending.num_rows
        losses.merge(M.period_losses(variance, M.target_lookup(targets), benchmark_of=benchmark_of))
        del targets, variance
        release()
    if not losses.counts:
        raise InputError(f"nothing has matured as of {as_of} in the runs given")
    rows = M.comparisons(losses, cadence=CADENCE, alpha=alpha)
    doc = _document(
        model,
        runs,
        as_of,
        period,
        origins,
        alpha,
        losses,
        rows,
        targets_pending,
        not_matured,
        code_block(git_sha),
        unique_lineage(lineage),
    )
    return _write(doc, out, dry_run)


def _benchmarks(model: ModelVersion) -> dict[str, str]:
    codes = {s.code for s in model.series}
    out = {}
    for s in model.series:
        bench = L.definition_of(model, s.code).benchmark
        if bench is not None and bench in codes:
            out[s.code] = bench
    return out


def _counts(losses: M.PeriodLosses) -> dict[str, dict[str, int]]:
    """Per provenance, the forecasts scored, pending and refused (slice ``all``), with the
    benchmarks' included."""
    out: dict[str, dict[str, int]] = {}
    for cell, (scored, pending, refused) in sorted(
        losses.counts.items(), key=lambda kv: (kv[0][5], kv[0][0], kv[0][1])
    ):
        if cell[4] != "all":
            continue
        c = out.setdefault(cell[5], {"forecasts_scored": 0, "forecasts_pending": 0,
                                     "forecasts_refused": 0})  # fmt: skip
        c["forecasts_scored"] += scored
        c["forecasts_pending"] += pending
        c["forecasts_refused"] += refused
    return out


def _verdicts(rows: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """Per challenger, horizon, level and provenance (pooled over securities), the
    verdict as served (``all``) and without fallback rows."""
    by: dict[tuple[Any, ...], dict[str, Any]] = {}
    for r in rows:
        if r["entity_code"] is not None or r["slice"] not in ("all", "fallback_without"):
            continue
        key = (r["challenger"], r["horizon_sessions"], r["level"], r["provenance"])
        v = by.setdefault(
            key,
            {
                "challenger": r["challenger"],
                "benchmark": r["benchmark"],
                "horizon_sessions": r["horizon_sessions"],
                "level": r["level"],
                "provenance": r["provenance"],
                "all": None,
                "fallback_without": None,
            },
        )
        v[r["slice"]] = r["verdict"]
    return [by[k] for k in sorted(by)]


def _long_horizons(model: ModelVersion) -> list[dict[str, Any]]:
    """Every horizon of the model's series that a score run does not score yet: none of
    them is tested here, and none will be (ADR 0003 decision 7)."""
    out = []
    for s in model.series:
        d = L.definition_of(model, s.code)
        scored = set(S._horizons(model, s.code))
        left = [h for h in d.horizons if h not in scored]
        if left:
            out.append(
                {
                    "series_code": s.code,
                    "method": d.method,
                    "horizons_sessions": left,
                    "status": NOT_SCORED,
                    "significance": "none claimed",
                }
            )
    return out


def _document(
    model: ModelVersion,
    runs: Sequence[S.ScoredRun],
    as_of: date,
    period: Sequence[date],
    origins: Sequence[date],
    alpha: float,
    losses: M.PeriodLosses,
    rows: Sequence[Mapping[str, Any]],
    targets_pending: int,
    not_matured: int,
    code: Mapping[str, str],
    reads: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    named = runs[0].manifest["model"]
    ordered = sorted(origins)
    return {
        "report_version": REPORT_VERSION,
        "model": {
            "name": named["name"],
            "version": named["version"],
            "model_family": named["model_family"],
            "config_hash": named["config_hash"],
        },
        "as_of": as_of.isoformat(),
        "origins": {
            "first": ordered[0].isoformat(),
            "last": ordered[-1].isoformat(),
            "count": len(ordered),
            "months": [m.isoformat()[:7] for m in period],
        },
        "runs": [
            {
                "run_id": r.run_id,
                "manifest_sha256": r.manifest_sha256,
                "provenance": r.provenance,
                "run_type": r.manifest["run_type"],
                "first_origin": min(r.origins()).isoformat(),
                "last_origin": max(r.origins()).isoformat(),
            }
            for r in sorted(runs, key=lambda r: r.run_id)
        ],
        "evaluation": {
            "loss": "qlike_prime",
            "test": "diebold_mariano_one_sided_less",
            "hac_lags": "max(h - 1, floor(4 (T/100)^(2/9))), T the origins",
            "cadence": CADENCE,
            "alpha": alpha,
            "benchmarks": dict(sorted(losses.benchmark_of.items())),
        },
        "counts": {
            "by_provenance": _counts(losses),
            "targets_pending": targets_pending,
            "forecasts_not_matured": not_matured,
        },
        "verdicts": _verdicts(rows),
        "promotion_rule": PROMOTION_RULE,
        "comparisons": [dict(r) for r in rows],
        "without_significance": {
            "statement": WITHOUT_SIGNIFICANCE,
            "volatility": _long_horizons(model),
            "cma": {
                "status": NOT_SCORED,
                "significance": "none claimed",
                "note": "a CMA model's track record is scored on rolling month-end vintages "
                "(methodology 9.6), not built yet; us_cma_v1 is published on the owner's "
                "review of that record and of the reverse-optimization cross-check",
            },
        },
        "limitations": [
            {"code": S.LIMIT_NOT_SCORED.code, "text": S.LIMIT_NOT_SCORED.text},
        ],
        "code": dict(code),
        "inputs": [fingerprint(b) for b in reads],
    }


def report_id(doc: Mapping[str, Any]) -> str:
    """The SHA-256 of the report's canonical JSON, without its ``report_id``."""
    body = {k: v for k, v in doc.items() if k != "report_id"}
    return hashlib.sha256(canonical_json(body).encode("utf-8")).hexdigest()


def _write(doc: dict[str, Any], out: Path, dry_run: bool) -> ReportResult:
    rid = report_id(doc)
    full = {"report_id": rid, **doc}
    final = Path(out) / rid
    verdicts = full["verdicts"]
    if (final / "report.json").is_file():
        return ReportResult(rid, final, "written_before", verdicts)
    if dry_run:
        return ReportResult(rid, final, "dry_run", verdicts)
    staging = Path(out) / f".{rid}.partial"
    if staging.exists():
        shutil.rmtree(staging)  # a write of this report that did not finish
    staging.mkdir(parents=True)
    (staging / "report.json").write_text(
        json.dumps(full, indent=2, sort_keys=True, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    (staging / "report.md").write_text(markdown(full), encoding="utf-8")
    staging.rename(final)
    return ReportResult(rid, final, "written", verdicts)


def check_report(path: Path) -> dict[str, Any]:
    """A stored report, refused (exit 3) when its id is not its content's."""
    doc = json.loads((Path(path) / "report.json").read_text(encoding="utf-8"))
    if report_id(doc) != doc.get("report_id"):
        raise InputError(f"{path}: the report's id is not its content's", path=str(path))
    return dict(doc)


# ---------------------------------------------------------------------------------------
# The rendering for a reader
# ---------------------------------------------------------------------------------------


def _num(value: Any, digits: int = 4) -> str:
    if value is None:
        return "—"
    if isinstance(value, float):
        return f"{value:.{digits}g}"
    return str(value)


def markdown(doc: Mapping[str, Any]) -> str:
    """``report.md``: the report for a reader, from ``report.json`` alone."""
    m = doc["model"]
    o = doc["origins"]
    ev = doc["evaluation"]
    lines = [
        f"# Evaluation report: {m['name']}@{m['version']}",
        "",
        f"Report `{doc['report_id']}`, as of {doc['as_of']}. Model hash `{m['config_hash']}`.",
        f"Origins {o['first']} to {o['last']}: {o['count']} sessions in {len(o['months'])} "
        f"months. Loss QLIKE′; one-sided Diebold–Mariano, HAC lags at least h − 1; "
        f"alpha {ev['alpha']}.",
        "",
        "## Runs",
        "",
        "| run | provenance | type | origins | manifest sha256 |",
        "|---|---|---|---|---|",
    ]
    for r in doc["runs"]:
        lines.append(
            f"| `{r['run_id']}` | {r['provenance']} | {r['run_type']} | "
            f"{r['first_origin']} to {r['last_origin']} | `{r['manifest_sha256']}` |"
        )
    lines += ["", "## Counts", "", "| provenance | scored | pending | refused |"]
    lines.append("|---|---|---|---|")
    for prov, c in doc["counts"]["by_provenance"].items():
        lines.append(
            f"| {prov} | {c['forecasts_scored']} | {c['forecasts_pending']} | "
            f"{c['forecasts_refused']} |"
        )
    lines += [
        "",
        f"Targets pending: {doc['counts']['targets_pending']}. Forecasts whose target had "
        f"not matured by the as-of: {doc['counts']['forecasts_not_matured']}.",
        "",
        "## Verdicts",
        "",
        doc["promotion_rule"]["statement"],
        "",
        "| challenger | benchmark | h | level | provenance | as served | without fallback |",
        "|---|---|---|---|---|---|---|",
    ]
    for v in doc["verdicts"]:
        lines.append(
            f"| {v['challenger']} | {v['benchmark']} | {v['horizon_sessions']} | {v['level']} | "
            f"{v['provenance']} | {v['all'] or '—'} | {v['fallback_without'] or '—'} |"
        )
    lines += [
        "",
        "## Comparisons",
        "",
        "| challenger | h | slice | provenance | origins | pairs | QLIKE′ | benchmark QLIKE′ "
        "| lags | DM | p | verdict |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for r in doc["comparisons"]:
        if r["entity_code"] is not None:
            continue
        lines.append(
            f"| {r['challenger']} | {r['horizon_sessions']} | {r['slice']} | {r['provenance']} "
            f"| {r['n_origins']} | {r['n_pairs']} | {_num(r['qlike_prime_challenger'])} "
            f"| {_num(r['qlike_prime_benchmark'])} | {_num(r['hac_lags'])} "
            f"| {_num(r['dm_stat'])} | {_num(r['dm_p_less'])} | {r['verdict']} |"
        )
    ws = doc["without_significance"]
    lines += ["", "## Without significance claims", "", ws["statement"], ""]
    for s in ws["volatility"]:
        hs = ", ".join(str(h) for h in s["horizons_sessions"])
        lines.append(f"- {s['series_code']} ({s['method']}) at {hs} sessions: not scored yet.")
    lines.append(f"- CMAs: not scored yet; {ws['cma']['note']}.")
    lines += ["", "## Limitations", ""]
    lines += [f"- `{lim['code']}`: {lim['text']}" for lim in doc["limitations"]]
    c = doc["code"]
    lines += [
        "",
        "## Code and inputs",
        "",
        f"norn {c['norn_version']} at `{c['norn_git_sha']}`; arch {c['arch_version']}, "
        f"NumPy {c['numpy_version']}, SciPy {c['scipy_version']}. "
        f"{len(doc['inputs'])} reads, listed in `report.json`.",
        "",
    ]
    return "\n".join(lines)
