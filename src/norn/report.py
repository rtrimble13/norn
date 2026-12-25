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
rejects. The slices are ``all`` (as served, fallback rows included), ``fallback_without``
and ``fallback_with``, ``input_clean`` and ``input_flagged``, the regimes, the size
buckets and the liquidity quintiles of the origin (:mod:`norn.slices`), and the regime ×
size cells, ``<regime>/<size>``; live and backfilled are never pooled.

**A return model's report** (methodology §9.5) compares each series with zero excess, and
the CAPM-implied return with the James–Stein mean too, on squared error at month-end
origins: R²_OS, Clark and West's test against a baseline the series nests and Diebold and
Mariano's against one it does not (:mod:`norn.evaluation.returns`). ``measures`` holds each
series' own: errors, information coefficients, hit rate and interval coverage.

**The promotion rule** (:func:`norn.evaluation.model.promotion`). For each challenger,
horizon and level, as served, the report states §9.8's four conditions, each cell that
conditions (3) and (4) read, and whether the challenger meets the rule. The cells need
the regimes, and those the market's history (``market_history``, the file ``norn
market-history`` makes): without it (3) and (4) are not evaluated, and the result is
``not_evaluated`` unless (1) or (2) already fails. It is evidence, not a switch: the
owner decides (ADR 0003 decision 6).

The report names the model version and its hash, every
run it rests on (run id, manifest sha256, provenance), the origins and months, the
forecasts scored, pending and refused, the targets pending, the forecasts whose target
had not matured, the code, and the lineage of every read.

**Without significance claims** (ADR 0003 decision 7): the horizons above 63 sessions,
HAR's month-end horizons and the CMAs carry a track record, never a test. For the
horizons the report states each mean QLIKE′ over their month-end origins, the
difference, and how many windows that do not overlap those origins hold.

**A CMA model's report** (methodology §9.6) is its track record alone: per series, class
or aggregate, horizon and quantity (annualized log return or volatility), the mean error,
realized less forecast, with its Newey–West and Hansen–Hodrick standard errors, the root
mean squared error, and both errors beside the trailing history's over the same origins
(:mod:`norn.evaluation.track_record`). It has no comparison, verdict or promotion result.

**fu's one-day risk forecasts** (``fu_risk``; :mod:`norn.fu_risk`, methodology §9.9). A
volatility model's report also scores the total variance of fu's model beside the EWMA on
the same targets, and states how its specific variance is calibrated. ``fu_model`` names a
version (default, the one in production). Without a fu run the block says so, and every
security and origin fu has no forecast for is counted. No verdict or promotion result of
the model rests on it.

**Reproducible.** ``report_id`` is the SHA-256 of the report's canonical JSON without
it. Nothing in the report depends on the time it was made or the host: the reads'
lineage is recorded without ``read_at``. The same runs, data, as-of, level and code give
the same directory, byte for byte, written once.
"""

from __future__ import annotations

import hashlib
import json
import math
import shutil
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Any

from norn import cma_scoring as CS
from norn import fu_risk as FU
from norn import library as L
from norn import scoring as S
from norn.artifacts.manifest import Limitation, code_block
from norn.artifacts.registry import canonical_json
from norn.data import READ_BATCH_SIZE, Source
from norn.errors import InputError, UsageError
from norn.evaluation import model as M
from norn.evaluation import returns as RT
from norn.evaluation import track_record as TR
from norn.model import ModelVersion
from norn.realized import open_sessions
from norn.run import SourceFactory, fingerprint, release, unique_lineage

#: The report's layout; a change to what it states or how is a new version.
#: 2: the slices and the whole promotion rule; 3: long horizons, and return models; 4: the
#: CMAs' track record; 5: fu's one-day risk forecasts (A8-6).
REPORT_VERSION = 5
#: ``promote_alpha`` (methodology §9.8): evaluation configuration, outside the model hash.
DEFAULT_ALPHA = 0.05
#: The cadence of the origins a report's tests compare: a horizon scored on month-end
#: origins alone is a track record, not tested.
CADENCE: M.Cadence = "daily"

PROMOTION_RULE = {
    "conditions": {
        "lower_mean": "(1) the challenger's mean QLIKE is lower than its benchmark's (over "
        "the forecasts both scored; QLIKE' differs from QLIKE by a term of the target alone, "
        "so the difference of the means is the same)",
        "test_rejects": "(2) the one-sided Diebold-Mariano test rejects at alpha, HAC lags "
        "at least h - 1",
        "lower_in_enough_cells": "(3) a lower mean QLIKE in at least slice_share of the "
        "regime x size cells with at least slice_min_months months of origin",
        "worse_in_no_cell": "(4) none of those cells where it is worse with one-sided p "
        "below alpha",
    },
    "statement": "beats is conditions (1) and (2) of methodology 9.8; meets is all four, "
    "as served. The rule is evidence, not a switch: the owner decides at G3 and G6 (ADR "
    "0003 decision 6).",
}

#: The same rule for a return model (§9.8), on squared error.
RETURN_PROMOTION_RULE = {
    "conditions": {
        "lower_mean": "(1) the out-of-sample R2 against the baseline is above zero: the "
        "challenger's mean squared error is lower, over the forecasts both have",
        "test_rejects": "(2) the baseline's one-sided test rejects at alpha: Clark and West's "
        "against zero excess, which the challenger nests, Diebold and Mariano's on squared "
        "error against another series; HAC lags at least ceil(h / 21) - 1",
        "lower_in_enough_cells": "(3) a lower mean squared error in at least slice_share of "
        "the regime x size cells with at least slice_min_months months of origin",
        "worse_in_no_cell": "(4) none of those cells where it is worse with one-sided "
        "Diebold-Mariano p below alpha",
    },
    "statement": PROMOTION_RULE["statement"],
}

WITHOUT_SIGNIFICANCE = (
    "Long horizons and CMAs are reported, not tested (ADR 0003 decision 7): a track "
    "record over rolling vintages, without significance claims."
)
#: How a CMA model's vintages are judged: they are not.
CMA_RULE = {
    "conditions": {},
    "statement": "CMAs are reported, not tested (ADR 0003 decision 7): no rule promotes a CMA "
    "model. It is published on the owner's review of this record and of the reverse-"
    "optimization cross-check.",
}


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
    market_history: Path | None = None,
    fu_model: str | None = None,
) -> ReportResult:
    """The evaluation report of one model version's runs ``artifacts`` as of ``as_of``,
    into ``out`` (module docstring). ``months`` (first, last; first days) limits the
    months of origin; by default every month of the runs' origins before the as-of.
    Every month is whole, as a score run's (:func:`norn.scoring.check_whole_months`).
    ``market_history`` is the file the regimes rank an origin against
    (:mod:`norn.slices`), without which conditions (3) and (4) are not evaluated.
    ``fu_model`` (NAME@VERSION) is the version of fu's model whose risk forecasts are
    scored beside a volatility model's, by default the one in production.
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
    ids = [r.run_id for r in runs]
    if len(set(ids)) != len(ids):
        raise UsageError("a run is given twice")
    src = source()
    first = min(min(r.origins()) for r in runs)
    calendar = src.calendar(S.calendar_start(first, runs), as_of)
    sessions = open_sessions(calendar.table)
    if as_of not in sessions:
        raise InputError(f"the as-of {as_of} is not an XNYS session")
    given = sorted({o for r in runs for o in r.origins() if o < as_of})
    period = S._months(given)
    if months is not None:
        period = [m for m in period if months[0] <= m <= months[1]]
    if not period:
        raise InputError(f"{model.spec}: no origin of the runs given is before {as_of}")
    S.check_whole_months(runs, period, sessions, as_of, S.first_origin(model))
    losses = _losses(model)
    lineage = [calendar.lineage]
    origins = [o for o in given if o.replace(day=1) in set(period)]
    not_matured = targets_pending = 0
    asked = {model.spec: S.ModelMonths(runs, period, origins)}
    benchmark = _one_session_ewma(model)
    if fu_model is not None and benchmark is None:
        raise UsageError(f"{model.spec}: fu's risk forecasts are scored beside a volatility "
                         "model with a one-session EWMA (--fu-model)")  # fmt: skip
    if S.is_cma(model):
        return _cma_report(
            src, runs, asked, as_of, period, origins, lineage, git_sha, out, batch_size, dry_run
        )
    slices = S.make_labels(src, asked[model.spec], market_history, batch_size, models)
    lineage.extend(dict(b) for b in slices.lineage)
    release()
    labels = {model.spec: slices}
    fu = None
    if benchmark is not None:
        registry = src.factor_models()
        lineage.append(registry.lineage)
        chosen = FU.choose_model(registry.table, fu_model)
        fu = None if chosen is None else FU.FuEvidence(chosen, benchmark)
    for month in S.scored_months(src, asked, sessions, as_of, batch_size, labels, fu):
        not_matured += month.not_matured
        targets_pending += sum(t.num_rows for t in month.pending)
        lineage.extend(month.lineage)
        for pairs in month.variance.values():
            assert isinstance(losses, M.PeriodLosses)
            losses.merge(M.period_of(pairs, benchmark_of=losses.benchmark_of))
        for made in month.returns.values():
            assert isinstance(losses, RT.ReturnLosses)
            losses.add(made)
        release()
    if not losses.counts:
        raise InputError(f"nothing has matured as of {as_of} in the runs given")
    rule = M.PromotionConfig(alpha=alpha)
    if isinstance(losses, RT.ReturnLosses):
        rows = losses.comparisons(alpha)
        promoted = M.promotion(rows, rule, slices.dimensions, loss="msfe", test="p")
    else:
        rows = M.comparisons(
            losses, cadence=CADENCE, alpha=alpha, track_record=S.track_record(model)
        )
        tested = [r for r in rows if r["verdict"] != "not_tested"]
        promoted = M.promotion(tested, rule, slices.dimensions)
    # A report has no ES backtest, and scores fu's forecasts where a score run does not.
    left_out = [S.LIMIT_ES_SIMULATION, *([] if benchmark is None else [S.LIMIT_NOT_SCORED])]
    limits = [x for x in S.limitations(model, market_history) if x not in left_out]
    if fu is not None:
        lineage.extend(fu.lineage)
        fu_risk = fu.document(cadence=CADENCE, alpha=alpha)
    else:
        fu_risk = FU.without("not_applicable" if benchmark is None else "no_production_model")
    doc = _document(
        model,
        runs,
        as_of,
        period,
        origins,
        rule,
        losses,
        [r for r in rows if r["verdict"] != "not_tested"],
        [r for r in rows if r["verdict"] == "not_tested"],
        promoted,
        limits,
        targets_pending,
        not_matured,
        code_block(git_sha),
        unique_lineage(lineage),
        fu_risk,
    )
    return _write(doc, out, dry_run)


def _one_session_ewma(model: ModelVersion) -> str | None:
    """The series fu's one-day risk forecasts are scored beside, or None."""
    if S.is_cma(model) or S.is_return(model):
        return None
    codes = [
        s.code
        for s in model.series
        if L.definition_of(model, s.code).method == "ewma" and 1 in S.daily_horizons(model, s.code)
    ]
    return codes[0] if codes else None


def _cma_report(
    source: Source,
    runs: Sequence[S.ScoredRun],
    asked: Mapping[str, S.ModelMonths],
    as_of: date,
    period: Sequence[date],
    origins: Sequence[date],
    lineage: Sequence[Mapping[str, Any]],
    git_sha: str,
    out: Path,
    batch_size: int,
    dry_run: bool,
) -> ReportResult:
    model = runs[0].model
    scored = CS.score_cma(source, asked, as_of, batch_size)
    if not scored.vintages:
        raise InputError(f"nothing has matured as of {as_of} in the runs given")
    record = TR.TrackRecord(S.benchmarks(model))
    record.add(scored.vintages[model.spec])
    doc = _document(
        model,
        runs,
        as_of,
        period,
        origins,
        M.PromotionConfig(),
        record,
        [],
        [],
        [],
        S.limitations(model, None),
        sum(int(sum(t["pending"].to_pylist())) for t in scored.targets),
        scored.not_matured,
        code_block(git_sha),
        unique_lineage([*lineage, *scored.lineage]),
        FU.without("not_applicable"),
    )
    return _write(doc, out, dry_run)


def _losses(model: ModelVersion) -> M.PeriodLosses | RT.ReturnLosses:
    if S.is_return(model):
        return RT.ReturnLosses(S.return_baselines(model))
    return M.PeriodLosses(S.benchmarks(model))


#: What a report of each family rests on.
_Losses = M.PeriodLosses | RT.ReturnLosses | TR.TrackRecord


def _evaluation(losses: _Losses, rule: M.PromotionConfig) -> dict[str, Any]:
    """How the model's family is compared: the loss, the tests and the baselines."""
    if isinstance(losses, TR.TrackRecord):
        return {
            "loss": "error",
            "test": "none",
            "hac_lags": "12 Y - 1, Y the horizon in years",
            "cadence": "month_end",
            "benchmarks": dict(sorted(losses.benchmark_of.items())),
        }
    out: dict[str, Any] = {
        "alpha": rule.alpha,
        "slice_share": rule.slice_share,
        "slice_min_months": rule.slice_min_months,
    }
    if isinstance(losses, RT.ReturnLosses):
        return out | {
            "loss": "squared_error",
            "test": "clark_west_one_sided against zero excess, "
            "diebold_mariano_one_sided_less against another series",
            "hac_lags": "max(ceil(h / 21) - 1, floor(4 (T/100)^(2/9))), T the origins",
            "cadence": RT.CADENCE,
            "benchmarks": {c: list(b) for c, b in sorted(losses.baselines.items())},
        }
    return out | {
        "loss": "qlike_prime",
        "test": "diebold_mariano_one_sided_less",
        "hac_lags": "max(h - 1, floor(4 (T/100)^(2/9))), T the origins",
        "cadence": CADENCE,
        "benchmarks": dict(sorted(losses.benchmark_of.items())),
    }


def _counts(losses: _Losses) -> dict[str, dict[str, int]]:
    """Per provenance, the forecasts scored, pending and refused (slice ``all``), with the
    benchmarks' included."""
    if isinstance(losses, TR.TrackRecord):
        return losses.counts()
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


def _verdicts(
    rows: Sequence[Mapping[str, Any]], promoted: Sequence[Mapping[str, Any]]
) -> list[dict[str, Any]]:
    """Per challenger, benchmark, horizon, level and provenance (pooled over securities), the
    verdict as served (``all``) and without fallback rows, and whether the challenger
    meets the promotion rule."""
    by: dict[tuple[Any, ...], dict[str, Any]] = {}
    for r in rows:
        if r["entity_code"] is not None or r["slice"] not in ("all", "fallback_without"):
            continue
        key = (r["challenger"], r["benchmark"], r["horizon_sessions"], r["level"],
               r["provenance"])  # fmt: skip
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
    for p in promoted:
        if p["entity_code"] is None:
            key = (p["challenger"], p["benchmark"], p["horizon_sessions"], p["level"],
                   p["provenance"])  # fmt: skip
            by[key]["promotion_rule"] = p["result"]
    return [by[k] for k in sorted(by)]


def _track_record(rows: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """The comparisons without a test (methodology §9.6): over month-end origins, whose
    windows overlap, each mean QLIKE′ and their difference. ``n_windows`` is how many
    windows that do not overlap the origins hold: about the independent observations."""
    out = []
    for r in rows:
        kept = {k: v for k, v in r.items() if k not in ("dm_stat", "dm_p_less", "hac_lags",
                                                        "verdict")}  # fmt: skip
        steps = math.ceil(r["horizon_sessions"] / 21)
        out.append({**kept, "n_windows": math.ceil(r["n_origins"] / steps)})
    return out


def _rule_of(losses: _Losses) -> dict[str, Any]:
    if isinstance(losses, TR.TrackRecord):
        return CMA_RULE
    return RETURN_PROMOTION_RULE if isinstance(losses, RT.ReturnLosses) else PROMOTION_RULE


def _document(
    model: ModelVersion,
    runs: Sequence[S.ScoredRun],
    as_of: date,
    period: Sequence[date],
    origins: Sequence[date],
    rule: M.PromotionConfig,
    losses: _Losses,
    rows: Sequence[Mapping[str, Any]],
    untested: Sequence[Mapping[str, Any]],
    promoted: Sequence[Mapping[str, Any]],
    limits: Sequence[Limitation],
    targets_pending: int,
    not_matured: int,
    code: Mapping[str, str],
    reads: Sequence[Mapping[str, Any]],
    fu_risk: Mapping[str, Any],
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
        "evaluation": _evaluation(losses, rule),
        "counts": {
            "by_provenance": _counts(losses),
            "targets_pending": targets_pending,
            "forecasts_not_matured": not_matured,
        },
        "verdicts": _verdicts(rows, promoted),
        "promotion": [dict(p) for p in promoted],
        "promotion_rule": _rule_of(losses),
        "comparisons": [dict(r) for r in rows],
        "measures": losses.skills() if isinstance(losses, RT.ReturnLosses) else [],
        "without_significance": {
            "statement": WITHOUT_SIGNIFICANCE,
            "volatility": _track_record(untested),
            "cma": {
                "significance": "none claimed",
                "record": losses.record() if isinstance(losses, TR.TrackRecord) else [],
            },
        },
        "fu_risk": dict(fu_risk),
        "limitations": [{"code": x.code, "text": x.text} for x in limits],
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


_YES = {True: "yes", False: "no", None: "not judged"}


def _num(value: Any, digits: int = 4) -> str:
    if value is None:
        return "—"
    if isinstance(value, float):
        return f"{value:.{digits}g}"
    return str(value)


_HOW = {
    "qlike_prime": "Loss QLIKE′; one-sided Diebold–Mariano, HAC lags at least h − 1",
    "squared_error": "Squared error at month-end origins; one-sided Clark–West against zero "
    "excess, Diebold–Mariano against another series, HAC lags at least ⌈h/21⌉ − 1",
    "error": "Errors of month-end vintages, realized less forecast; no test",
}


def _shown(rows: Sequence[Mapping[str, Any]]) -> list[Mapping[str, Any]]:
    return [r for r in rows if r["entity_code"] is None and "/" not in r["slice"]]


def _variance_table(rows: Sequence[Mapping[str, Any]]) -> list[str]:
    lines = [
        "| challenger | h | slice | provenance | origins | pairs | QLIKE′ | benchmark QLIKE′ "
        "| lags | DM | p | verdict |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for r in _shown(rows):
        lines.append(
            f"| {r['challenger']} | {r['horizon_sessions']} | {r['slice']} | {r['provenance']} "
            f"| {r['n_origins']} | {r['n_pairs']} | {_num(r['qlike_prime_challenger'])} "
            f"| {_num(r['qlike_prime_benchmark'])} | {_num(r['hac_lags'])} "
            f"| {_num(r['dm_stat'])} | {_num(r['dm_p_less'])} | {r['verdict']} |"
        )
    return lines


def _return_tables(doc: Mapping[str, Any]) -> list[str]:
    lines = [
        "| challenger | benchmark | h | slice | provenance | origins | pairs | R² out of sample "
        "| lags | test | statistic | p | verdict |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for r in _shown(doc["comparisons"]):
        lines.append(
            f"| {r['challenger']} | {r['benchmark']} | {r['horizon_sessions']} | {r['slice']} "
            f"| {r['provenance']} | {r['n_origins']} | {r['n_pairs']} | {_num(r['oos_r2'])} "
            f"| {_num(r['hac_lags'])} | {r['test']} | {_num(r['statistic'])} | {_num(r['p'])} "
            f"| {r['verdict']} |"
        )
    lines += [
        "",
        "## Measures",
        "",
        "IC: the cross-sectional correlation of forecast and realized return, averaged over "
        "origins, with its HAC t. Coverage of ±1 and ±1.96 standard deviations: 0.683 and 0.95 "
        "if the intervals are right.",
        "",
        "| series | h | slice | provenance | origins | forecasts | MSFE | MAE | hit rate | IC | t "
        "| rank IC | t | ±1 sd | ±1.96 sd |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for r in _shown(doc["measures"]):
        lines.append(
            f"| {r['series_code']} | {r['horizon_sessions']} | {r['slice']} | {r['provenance']} "
            f"| {r['n_origins']} | {r['n_scored']} | {_num(r['msfe'])} | {_num(r['mae'])} "
            f"| {_num(r['hit_rate'])} | {_num(r['ic'])} | {_num(r['ic_t'])} | {_num(r['rank_ic'])} "
            f"| {_num(r['rank_ic_t'])} | {_num(r['interval_coverage_68'])} "
            f"| {_num(r['interval_coverage_95'])} |"
        )
    return lines


def _judged(doc: Mapping[str, Any]) -> list[str]:
    """The verdicts, the promotion rule and the comparisons."""
    ev = doc["evaluation"]
    lines = [
        "## Verdicts",
        "",
        doc["promotion_rule"]["statement"],
        "",
        "| challenger | benchmark | h | level | provenance | as served | without fallback "
        "| promotion rule |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for v in doc["verdicts"]:
        lines.append(
            f"| {v['challenger']} | {v['benchmark']} | {v['horizon_sessions']} | {v['level']} | "
            f"{v['provenance']} | {v['all'] or '—'} | {v['fallback_without'] or '—'} | "
            f"{v['promotion_rule']} |"
        )
    lines += [
        "",
        "## The promotion rule",
        "",
        *(f"- {text}." for text in doc["promotion_rule"]["conditions"].values()),
        "",
        f"At least {ev['slice_share']:.0%} of the cells with {ev['slice_min_months']} months of "
        "origin or more.",
        "",
        "| challenger | benchmark | h | level | entity | provenance | (1) | (2) | (3) | (4) "
        "| cells lower | cells worse | result |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for p in doc["promotion"]:
        c = p["conditions"]
        worse = [x["cell"] for x in p["cells"] if x.get("worse")]
        lines.append(
            f"| {p['challenger']} | {p['benchmark']} | {p['horizon_sessions']} | {p['level']} | "
            f"{p['entity_code'] or 'all'} | {p['provenance']} | "
            + " | ".join(_YES[c[k]] for k in doc["promotion_rule"]["conditions"])
            + f" | {p['cells_lower']} of {p['cells_voting']} | {', '.join(worse) or '—'} "
            f"| {p['result']} |"
        )
    lines += [
        "",
        "## Comparisons",
        "",
        "The regime x size cells are in `report.json`.",
        "",
    ]
    lines += (
        _return_tables(doc)
        if ev["loss"] == "squared_error"
        else _variance_table(doc["comparisons"])
    )
    return lines


def _cma_table(rows: Sequence[Mapping[str, Any]]) -> list[str]:
    lines = [
        "Annualized log returns and volatilities of 12·Y months. Error: realized less "
        "forecast. Windows: how many that do not overlap the origins hold. NW and HH: the mean "
        "error's Newey–West and Hansen–Hodrick standard errors at 12·Y − 1 lags, — where there "
        "is none. The last two columns are over the origins the trailing history has too.",
        "",
        "| series | of | h | figure | provenance | origins | windows | mean forecast "
        "| mean realized | mean error | NW | HH | RMSE | RMSE, same origins | trailing RMSE |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for r in rows:
        lines.append(
            f"| {r['series_code']} | {r['entity_code']} | {r['horizon_sessions']} "
            f"| {r['quantity']} | {r['provenance']} | {r['n_origins']} | {r['n_windows']} | "
            + " | ".join(
                _num(r[k])
                for k in (
                    "mean_forecast",
                    "mean_realized",
                    "mean_error",
                    "mean_error_nw_se",
                    "mean_error_hh_se",
                    "rmse",
                    "rmse_common",
                    "benchmark_rmse",
                )
            )
            + " |"
        )
    return [*lines, ""]


def _fu_section(fu: Mapping[str, Any]) -> list[str]:
    lines = ["## fu's one-day risk forecasts", ""]
    if fu["model"] is not None:
        m, o = fu["model"], fu["origins"]
        lines += [
            f"{m['name']}@{m['version']} ({m['status']}), hash `{m['config_hash']}`: a fu run at "
            f"{o['with_fu_run']} of the {o['asked']} origins matured.",
            "",
        ]
    if fu["status"] != "scored":
        return [*lines, FU.STATUSES[fu["status"]], ""]
    lines += [
        fu["statement"],
        "",
        "| provenance | asked | forecasts | " + " | ".join(FU.EXCLUDED) + " |",
        "|---|---|---|" + "---|" * len(FU.EXCLUDED),
    ]
    for p, c in fu["counts"].items():
        excluded = " | ".join(str(c["excluded"][r]) for r in FU.EXCLUDED)
        lines.append(f"| {p} | {c['asked']} | {c['forecasts']} | {excluded} |")
    lines += [
        "",
        "Total variance beside the EWMA. `fallback_with`: fu's structural specific risk.",
        "",
        *_variance_table(fu["total"]),
        "",
        "Specific variance on fu's own specific return. Ratio: realized over forecast. Bias: the "
        "root mean square of return over risk. Both are 1 if the risk is right.",
        "",
        "| slice | provenance | origins | pairs | next session not loaded | no specific return "
        "| ratio | bias | QLIKE′ |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for r in fu["specific"]:
        lines.append(
            f"| {r['slice']} | {r['provenance']} | {r['n_origins']} | {r['n_scored']} | "
            + " | ".join(str(r["unrealized"][k]) for k in FU.UNREALIZED)
            + f" | {_num(r['variance_ratio'])} | {_num(r['bias_statistic'])} "
            f"| {_num(r['qlike_prime'])} |"
        )
    return [*lines, ""]


def markdown(doc: Mapping[str, Any]) -> str:
    """``report.md``: the report for a reader, from ``report.json`` alone."""
    m = doc["model"]
    o = doc["origins"]
    ev = doc["evaluation"]
    cma = ev["loss"] == "error"
    lines = [
        f"# Evaluation report: {m['name']}@{m['version']}",
        "",
        f"Report `{doc['report_id']}`, as of {doc['as_of']}. Model hash `{m['config_hash']}`.",
        f"Origins {o['first']} to {o['last']}: {o['count']} sessions in {len(o['months'])} "
        f"months. {_HOW[ev['loss']]}" + (f"; alpha {ev['alpha']}." if "alpha" in ev else "."),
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
    ]
    lines += [doc["promotion_rule"]["statement"]] if cma else _judged(doc)
    ws = doc["without_significance"]
    lines += ["", "## Without significance claims", "", ws["statement"], ""]
    if ws["volatility"]:
        lines += [
            "| challenger | h | slice | provenance | month-end origins | windows | pairs | QLIKE′ "
            "| benchmark QLIKE′ | difference |",
            "|---|---|---|---|---|---|---|---|---|---|",
        ]
    for r in _shown(ws["volatility"]):
        lines.append(
            f"| {r['challenger']} | {r['horizon_sessions']} | {r['slice']} | {r['provenance']} "
            f"| {r['n_origins']} | {r['n_windows']} | {r['n_pairs']} "
            f"| {_num(r['qlike_prime_challenger'])} | {_num(r['qlike_prime_benchmark'])} "
            f"| {_num(r['mean_difference'])} |"
        )
    if ws["volatility"]:
        lines.append("")
    if cma:
        lines += _cma_table(ws["cma"]["record"])
    lines += _fu_section(doc["fu_risk"])
    lines += ["## Limitations", ""]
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
