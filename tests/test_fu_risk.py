"""fu's one-day risk forecasts scored (A8-6, norn#88; ADR 0007 decision 5; methodology §9.9).

A small fu run built by hand fixes the arithmetic: the total variance x′Fx + s² of each
security, why each other has none, the specific variance on the next session's specific
return, and the counts. The golden fixture's fu run fixes the report: the forecasts are
beside the EWMA on the same targets, each security and origin without one is counted, and
a period without a fu run says so.
"""

from __future__ import annotations

import math
from datetime import date
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pytest

from golden import EXPECTED_DIR, READS_DIR, golden_model
from norn import fu_risk as FU
from norn import report as R
from norn.data import FixtureSource, Read
from norn.errors import InputError, UsageError
from norn.evaluation import generic as G
from norn.evaluation import model as M
from norn.evaluation.model import Target
from norn.run import SourceSpec

D = date
T0, T1, T2, T3 = D(2024, 3, 4), D(2024, 3, 5), D(2024, 3, 6), D(2024, 3, 7)
SESSIONS = [T0, T1, T2, T3]
FACTORS = (("mkt", "market"), ("ind_a", "industry"), ("ind_b", "industry"), ("size", "style"))
MODEL = FU.FuModel("fu_t", "1", "production", "0" * 64, FACTORS)
F = np.array(
    [
        [1.0e-4, 1.0e-5, 0.0, 2.0e-5],
        [1.0e-5, 4.0e-5, 0.0, 0.0],
        [0.0, 0.0, 9.0e-5, 1.0e-5],
        [2.0e-5, 0.0, 1.0e-5, 5.0e-5],
    ]
)


def _registry(**status: str) -> pa.Table:
    return pa.Table.from_pylist(
        [
            {
                "model_name": name,
                "model_version": "1",
                "model_status": st,
                "config_hash": "0" * 64,
                "position": i,
                "factor_code": code,
                "role": role,
            }
            for name, st in status.items()
            for i, (code, role) in reversed(list(enumerate(FACTORS)))
        ]
    )


class Hand:
    """fu's three reads from rows in the test: (security, day) → (s, structural, e) and
    (industry, size); a session's covariance is F, or an older one."""

    def __init__(self) -> None:
        self.risk = {
            (1, T0): (0.02, False, 0.5),
            (2, T0): (0.01, True, 0.5),
            (3, T0): (None, None, 0.5),  # no specific risk
            (4, T0): (0.03, False, 0.5),  # no industry
            (5, T0): ("gone", None, 0.5),  # left the coverage
            (1, T1): (0.03, False, 0.01),
            (2, T1): (0.01, True, None),  # no specific return
            (1, T2): (0.03, False, -0.06),
        }
        self.exposures = {
            (1, T0): ("ind_a", 1.5),
            (2, T0): ("ind_b", -0.5),
            (3, T0): ("ind_a", 0.0),
            (4, T0): (None, 0.0),
            (5, T0): (None, None),
            (1, T1): ("ind_a", 1.5),
            (2, T1): ("ind_b", None),  # a style missing
            (1, T2): ("ind_a", 1.5),
        }
        self.as_of = {T0: T0, T1: T1, T2: T1}  # none made at the close of T2
        self.run = {T0: "a", T1: "a", T2: "a"}

    def factor_risk(self, ids: Any, start: date, end: date, model: str) -> Read:
        assert model == "fu_t@1"
        rows = [
            {
                "security_id": s,
                "date": d,
                "run_id": self.run[d],
                "covered": risk != "gone",
                "specific_return": e,
                "specific_risk": None if risk == "gone" else risk,
                "specific_risk_structural": st,
            }
            for (s, d), (risk, st, e) in self.risk.items()
            if s in ids and start <= d <= end
        ]
        schema = pa.schema(
            [
                ("security_id", pa.int64()),
                ("date", pa.date32()),
                ("run_id", pa.string()),
                ("covered", pa.bool_()),
                ("specific_return", pa.float64()),
                ("specific_risk", pa.float64()),
                ("specific_risk_structural", pa.bool_()),
            ]
        )
        return Read(pa.Table.from_pylist(rows, schema=schema), {"read": "factor_specific"})

    def factor_exposures(self, day: date, model: str) -> Read:
        rows = [
            {"security_id": s, "date": d, "run_id": "a", "industry_code": i, "size": z}
            for (s, d), (i, z) in self.exposures.items()
            if d == day
        ]
        schema = pa.schema(
            [
                ("security_id", pa.int64()),
                ("date", pa.date32()),
                ("run_id", pa.string()),
                ("industry_code", pa.string()),
                ("size", pa.float64()),
            ]
        )
        args = {"date": day.isoformat(), "model": model}
        lineage = {"read": "factor_exposures", "run_ids": ["a"], "args": args}
        return Read(pa.Table.from_pylist(rows, schema=schema), lineage)

    def factor_covariance(self, day: date, model: str) -> Read:
        codes = [c for c, _ in FACTORS]
        table = pa.table({"factor": codes, **{c: F[:, j] for j, c in enumerate(codes)}})
        lineage = {
            "read": "factor_covariance",
            "run_ids": ["a"],
            "as_of": self.as_of[day].isoformat(),
            "args": {"date": day.isoformat(), "model": model},
        }
        return Read(table, lineage)


#: By hand, over (mkt, ind_a, ind_b, size):
#: security 1, x = (1, 1, 0, 1.5): 1e-4 + 4e-5 + 2.25 · 5e-5 + 2 · 1e-5 + 2 · 1.5 · 2e-5
#:   = 3.325e-4; with s² = 4e-4 at T0, 9e-4 at T1.
#: security 2, x = (1, 0, 1, −0.5): 1e-4 + 9e-5 + 0.25 · 5e-5 − 2 · 0.5 · 2e-5
#:   − 2 · 0.5 · 1e-5 = 1.725e-4; with s² = 1e-4.
TOTAL_1_T0, TOTAL_1_T1, TOTAL_2_T0 = 7.325e-4, 1.2325e-3, 2.725e-4


def test_the_total_variance_and_why_a_security_has_none() -> None:
    got = FU.forecasts(Hand(), MODEL, [6, 5, 4, 3, 2, 1], [T0, T1, T2])  # type: ignore[arg-type]
    rows = {(r["security_id"], r["origin"]): r for r in got.table.to_pylist()}
    assert len(rows) == 18
    for key, total, specific in (
        ((1, T0), TOTAL_1_T0, 4e-4),
        ((1, T1), TOTAL_1_T1, 9e-4),
        ((2, T0), TOTAL_2_T0, 1e-4),
    ):
        r = rows.pop(key)
        assert r["excluded"] is None
        assert r["total_variance"] == pytest.approx(total, rel=1e-13)
        assert r["specific_variance"] == pytest.approx(specific, rel=1e-13)
        assert r["structural"] is (key[0] == 2)
    assert rows.pop((3, T0))["excluded"] == "no_specific_risk"
    assert rows.pop((4, T0))["excluded"] == "no_exposures"
    assert rows.pop((5, T0))["excluded"] == "not_covered"
    assert rows.pop((2, T1))["excluded"] == "no_exposures"
    assert rows.pop((1, T2))["excluded"] == "no_covariance"  # T1's is not T2's
    assert {r["excluded"] for r in rows.values()} == {"no_fu_row"}
    assert all(r["total_variance"] is None for r in rows.values())  # never zero
    # A session's reads are one block each, over the sessions.
    exposures, covariance = got.lineage[1:]
    assert exposures["args"] == {"model": "fu_t@1", "dates": [d.isoformat() for d in (T0, T1, T2)]}
    assert covariance["as_of"] == [d.isoformat() for d in (T0, T1, T1)]


def test_rows_of_two_runs_or_a_risk_of_zero_are_refused() -> None:
    hand = Hand()
    hand.run[T1] = "b"
    with pytest.raises(InputError, match="several runs"):
        FU.forecasts(hand, MODEL, [1], [T0, T1])  # type: ignore[arg-type]
    hand = Hand()
    hand.risk[(1, T0)] = (0.0, False, 0.5)
    with pytest.raises(InputError, match="not positive"):
        FU.forecasts(hand, MODEL, [1], [T0])  # type: ignore[arg-type]
    other = FU.FuModel("fu_t", "1", "production", "0" * 64, (*FACTORS[:3], ("value", "style")))
    with pytest.raises(InputError, match="factors in order"):
        FU.forecasts(Hand(), other, [1], [T0])  # type: ignore[arg-type]


def test_the_model_is_the_one_in_production_or_the_one_named() -> None:
    both = _registry(fu_t="production", fu_u="published")
    assert FU.choose_model(both, None) == MODEL
    named = FU.choose_model(both, "fu_u@1")
    assert named is not None and (named.spec, named.status) == ("fu_u@1", "published")
    assert FU.choose_model(_registry(fu_t="draft"), None) is None
    with pytest.raises(InputError, match="no fu model 'fu_u@2'"):
        FU.choose_model(both, "fu_u@2")
    with pytest.raises(InputError, match="several versions"):
        FU.choose_model(_registry(fu_t="production", fu_u="production"), None)


def _ewma(rows: list[tuple[int, date, int, float]]) -> pa.Table:
    return pa.table(
        {
            "series_code": pa.array(["ewma"] * len(rows)),
            "level": pa.array(["security"] * len(rows)),
            "entity_code": pa.nulls(len(rows), pa.string()),
            "security_id": pa.array([r[0] for r in rows], pa.int64()),
            "origin_date": pa.array([r[1] for r in rows], pa.date32()),
            "provenance": pa.array(["live"] * len(rows)),
            "input_dq": pa.array([False] * len(rows)),
            "fallback": pa.array([False] * len(rows)),
            "horizon_sessions": pa.array([r[2] for r in rows], pa.int32()),
            "session_variance": pa.array([[r[3]] * r[2] for r in rows], pa.list_(pa.float64())),
        }
    )


def test_a_period_against_the_ewma_on_the_same_targets() -> None:
    """Security 1 at T0 and T1, 2 at T0; 2 at T1 and 6 at both have no fu forecast. T3 is
    the as-of, so T2 has matured and T3 has not."""
    hand = Hand()
    evidence = FU.FuEvidence(MODEL, "ewma")
    evidence.begin(hand, [1, 2, 6], [T0, T1, T3], SESSIONS, T3)  # type: ignore[arg-type]
    v = 5e-4
    given = [(s, d, 1, v) for d in (T0, T1) for s in (1, 2, 6)] + [(1, T0, 5, v)]
    realized = {(1, T0): 6e-4, (1, T1): 1e-3, (2, T0): 2e-4, (2, T1): 1e-4, (6, T0): 1e-4,
                (6, T1): 1e-4}  # fmt: skip
    lookup = {
        ("security", None, s, d, 1): Target(T3, False, 0.0, x, np.array([True]))
        for (s, d), x in realized.items()
    }
    evidence.add(_ewma(given), lookup, None)
    evidence.end()
    doc = evidence.document(cadence="daily", alpha=0.05)
    assert doc["status"] == "scored"
    assert doc["origins"] == {"asked": 2, "with_fu_run": 2}
    assert doc["counts"] == {
        "live": {
            "asked": 6,
            "forecasts": 3,
            "excluded": {"no_fu_row": 2, "not_covered": 0, "no_specific_risk": 0,
                         "no_exposures": 1, "no_covariance": 0},
        }
    }  # fmt: skip

    def loss(rv: float, f: float) -> float:
        return math.log(f) + rv / f

    ours = [loss(6e-4, TOTAL_1_T0), loss(2e-4, TOTAL_2_T0), loss(1e-3, TOTAL_1_T1)]
    theirs = [loss(6e-4, v), loss(2e-4, v), loss(1e-3, v)]
    (r,) = [x for x in doc["total"] if x["slice"] == "all"]
    assert (r["challenger"], r["benchmark"], r["horizon_sessions"]) == (FU.TOTAL, "ewma", 1)
    assert (r["n_origins"], r["n_pairs"]) == (2, 3)
    assert r["qlike_prime_challenger"] == pytest.approx(sum(ours) / 3, rel=1e-12)
    assert r["qlike_prime_benchmark"] == pytest.approx(sum(theirs) / 3, rel=1e-12)
    d = [ours[0] + ours[1] - theirs[0] - theirs[1], ours[2] - theirs[2]]
    assert r["mean_difference"] == pytest.approx((d[0] / 2 + d[1]) / 2, rel=1e-10)
    # The structural slice is fu's flag, not the EWMA's fallback.
    (st,) = [x for x in doc["total"] if x["slice"] == "fallback_with"]
    assert st["n_pairs"] == 1
    # Specific: 1 at T0 on e = 0.01 with s² = 4e-4; at T1 on −0.06 with 9e-4; 2 at T0 has
    # no specific return on T1.
    rows = {x["slice"]: x for x in doc["specific"]}
    whole = rows["all"]
    assert (whole["n_scored"], whole["n_origins"]) == (2, 2)
    assert whole["unrealized"] == {"next_session_not_loaded": 0, "no_specific_return": 1}
    assert whole["variance_ratio"] == pytest.approx((1e-4 + 3.6e-3) / 1.3e-3, rel=1e-12)
    assert whole["bias_statistic"] == pytest.approx(math.sqrt((0.25 + 4.0) / 2), rel=1e-12)
    assert whole["qlike_prime"] == pytest.approx(
        (math.log(4e-4) + 0.25 + math.log(9e-4) + 4.0) / 2, rel=1e-12
    )
    assert rows["structural"]["n_scored"] == 0 and rows["structural"]["variance_ratio"] is None


# ---------------------------------------------------------------------------------------
# The report, on the golden fixture's fu run
# ---------------------------------------------------------------------------------------

AS_OF = D(2025, 1, 31)


def _report(out: Path, months: tuple[date, date], source: Any = None, **kw: Any) -> dict[str, Any]:
    model = golden_model()
    got = R.report(
        [EXPECTED_DIR / "golden_vol.1"],
        AS_OF,
        source or SourceSpec(fixture=READS_DIR),
        out,
        git_sha="0" * 40,
        models={model.spec: model},
        months=months,
        **kw,
    )
    doc = R.check_report(got.path)
    doc["markdown"] = (got.path / "report.md").read_text(encoding="utf-8")
    return doc


def test_the_report_scores_fus_run_beside_the_ewma(tmp_path: Path) -> None:
    january = (D(2025, 1, 1), D(2025, 1, 1))
    doc = _report(tmp_path, january)
    fu = doc["fu_risk"]
    assert fu["status"] == "scored" and fu["model"]["name"] == "fu_golden"
    assert fu["origins"] == {"asked": 19, "with_fu_run": 19}
    source = FixtureSource(READS_DIR)
    ids = pc.unique(source.table("factor_exposures")["security_id"]).to_pylist()
    running = [i for i in ids if i not in (1006, 1021)]  # delisted, and out of coverage
    counts = fu["counts"]["backfilled"]
    assert counts["forecasts"] == 19 * len(running)
    assert counts["asked"] == counts["forecasts"] + sum(counts["excluded"].values())
    # The losses once more, from the reads and the returns themselves.
    prices = source.prices(D(2025, 1, 1), AS_OF, running).table.to_pylist()
    rates = source.rates(D(2025, 1, 1), AS_OF).table.to_pylist()
    rho = {r["date"]: math.log1p(r["rf_return"]) for r in rates}
    after = {
        (r["security_id"], r["prev_trade_date"]): math.log1p(r["total_return"])
        - rho[r["trade_date"]]
        for r in prices
    }
    model = FU.choose_model(source.factor_models().table, None)
    assert model is not None
    origins = sorted({o for _, o in after if o >= D(2025, 1, 1)})
    made = FU.forecasts(source, model, running, origins).table.to_pylist()
    by_origin: dict[date, list[float]] = {}
    for r in made:
        x = after[(r["security_id"], r["origin"])]
        by_origin.setdefault(r["origin"], []).append(
            math.log(r["total_variance"]) + x * x / r["total_variance"]
        )
    (whole,) = [r for r in fu["total"] if r["slice"] == "all"]
    assert whole["n_pairs"] == 19 * len(running) and whole["benchmark"] == "sec_vol_ewma"
    losses = [v for vs in by_origin.values() for v in vs]
    assert whole["qlike_prime_challenger"] == pytest.approx(np.mean(losses), rel=1e-9)
    # The benchmark's mean is over fu's pairs, not over every security's.
    assert whole["hac_lags"] == G.newey_west_lag(19, lag_floor=0)
    # fu has no row of the as-of: the last origin's specific return is still to come.
    specific = {r["slice"]: r for r in fu["specific"]}
    assert specific["all"]["unrealized"]["next_session_not_loaded"] == len(running)
    assert "scoring_partial" not in {x["code"] for x in doc["limitations"]}
    assert "| fu_total_risk | 1 | all | backfilled | 19 |" in doc["markdown"]
    # Nothing of the model's own rests on it.
    assert "fu_total_risk" not in {r["challenger"] for r in doc["comparisons"]}
    assert "fu_total_risk" not in {r["challenger"] for r in doc["promotion"]}


class _Draft(FixtureSource):
    """The fixture before fu's model is in production."""

    def factor_models(self) -> Read:
        read = super().factor_models()
        i = read.table.schema.get_field_index("model_status")
        draft = pa.array(["draft"] * read.table.num_rows)
        return Read(read.table.set_column(i, "model_status", draft), read.lineage)


def test_an_absent_fu_run_is_reported_not_zero(tmp_path: Path) -> None:
    fu = _report(tmp_path, (D(2024, 2, 1), D(2024, 2, 1)))
    block = fu["fu_risk"]
    assert block["status"] == "absent" and block["origins"] == {"asked": 20, "with_fu_run": 0}
    counts = block["counts"]["backfilled"]
    assert counts["forecasts"] == 0 and counts["asked"] == counts["excluded"]["no_fu_row"] > 0
    assert block["total"] == [] and block["specific"] == []
    assert "fu has no run at any origin" in fu["markdown"]
    month = (D(2025, 1, 1), D(2025, 1, 1))
    draft = _report(tmp_path, month, lambda: _Draft(READS_DIR))
    assert draft["fu_risk"]["status"] == "no_production_model"
    assert draft["fu_risk"]["model"] is None and "--fu-model" in draft["markdown"]
    named = _report(tmp_path, month, lambda: _Draft(READS_DIR), fu_model="fu_golden@1")
    assert named["fu_risk"]["status"] == "scored"
    assert named["fu_risk"]["model"]["status"] == "draft"


def test_a_model_without_a_one_session_ewma_takes_no_fu_model(tmp_path: Path) -> None:
    from golden import golden_cma_model

    model = golden_cma_model()
    with pytest.raises(UsageError, match="one-session EWMA"):
        R.report(
            [EXPECTED_DIR / "golden_cma.1"], AS_OF, SourceSpec(fixture=READS_DIR), tmp_path,
            git_sha="0" * 40, models={model.spec: model}, fu_model="fu_golden@1",
        )  # fmt: skip


def test_lookups_are_of_the_evaluation_layer() -> None:
    """The pairs fu's forecasts make carry the same status as the EWMA's: a pending
    target is pending for both."""
    evidence = FU.FuEvidence(MODEL, "ewma")
    evidence.begin(Hand(), [1], [T0], SESSIONS, T3)  # type: ignore[arg-type]
    lookup = {("security", None, 1, T0, 1): Target(T1, True, None, None, None)}
    evidence.add(_ewma([(1, T0, 1, 5e-4)]), lookup, None)
    evidence.end()
    (r,) = [
        x for x in evidence.document(cadence="daily", alpha=0.05)["total"] if x["slice"] == "all"
    ]
    assert (r["n_scored"], r["n_pending"], r["n_pairs"]) == (0, 1, 0)
    assert r["verdict"] == "not_testable" and isinstance(evidence.losses, M.PeriodLosses)
