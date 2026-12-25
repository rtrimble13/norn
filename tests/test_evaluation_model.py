"""The model evaluation layer: pairs, denominators, accuracy aggregates (test strategy
§6; norn#33, A8-3; ADR 0007 decisions 2–6; methodology §9.1–§9.4).

Hand-built forecasts and targets, small enough that each figure is written out.
"""

from __future__ import annotations

import math
from datetime import date, timedelta
from typing import Any

import numpy as np
import pyarrow as pa
import pytest

from golden import READS_DIR
from norn.aggregates import aggregate_targets, aggregates
from norn.data import FixtureSource
from norn.errors import InputError
from norn.evaluation import generic as G
from norn.evaluation import model as M
from norn.evaluation.model import Target
from norn.realized import realized_targets
from norn.volatility.garch import (
    normal_tail_constants,
    skewt_expected_shortfall,
    skewt_quantile,
    standardized_quantiles,
)

D = date
O1, O2, O3 = D(2024, 3, 4), D(2024, 3, 5), D(2024, 3, 6)
LN2 = math.log(2.0)
YES = np.array([True])


def _t(rv: float | None, ret: float | None = 0.0, day: date = O3, pending: bool = False) -> Target:
    return Target(
        day, pending, None if pending else ret, None if pending else rv, None if pending else YES
    )


#: RV per security and origin; 3 is pending at O1, 4 refused (both measures) at O2.
LOOKUP: dict[M.Key, Target] = {
    ("security", None, 1, O1, 1): _t(2.0, day=O2),
    ("security", None, 1, O2, 1): _t(1.0, day=O3),
    ("security", None, 1, O3, 1): _t(4.0, day=D(2024, 3, 7)),
    ("security", None, 2, O1, 1): _t(1.0, day=O2),
    ("security", None, 2, O2, 1): _t(1.0, day=O3),
    ("security", None, 2, O3, 1): _t(0.0, day=D(2024, 3, 7)),
    ("security", None, 3, O1, 1): _t(None, day=O2, pending=True),
    ("security", None, 4, O2, 1): Target(O3, False, None, None, None),
}

#: σ̂² by series, security and origin.
F = {
    "vol_ewma": {1: (1.0, 1.0, 2.0), 2: (1.0, 2.0, 1.0)},
    "vol_garch": {1: (2.0, 1.0, 4.0), 2: (1.0, 1.0, 0.5)},
}


def _forecasts(provenance: str = "live") -> pa.Table:
    rows = []
    for series, by_sid in F.items():
        for sid, values in by_sid.items():
            for origin, v in zip((O1, O2, O3), values, strict=True):
                rows.append(_frow(series, sid, origin, v, provenance))
        rows.append(_frow(series, 3, O1, 1.0, provenance))
        rows.append(_frow(series, 4, O2, 1.0, provenance))
    return pa.Table.from_pylist(rows)


def _frow(
    series: str, sid: int, origin: date, v: float, provenance: str, h: int = 1
) -> dict[str, Any]:
    return {
        "series_code": series,
        "level": "security",
        "entity_code": None,
        "security_id": sid,
        "origin_date": origin,
        "horizon_sessions": h,
        "provenance": provenance,
        "input_dq": series == "vol_garch" and sid == 2 and origin == O2,
        "fallback": False,
        "session_variance": [v] * h,
    }


def _accuracy(forecasts: pa.Table, lookup: dict[M.Key, Target] = LOOKUP) -> list[dict[str, Any]]:
    return M.variance_accuracy(
        forecasts, lookup, benchmark_of={"vol_garch": "vol_ewma"}, cadence="daily"
    ).to_pylist()


def _one(rows: list[dict[str, Any]], **where: Any) -> dict[str, Any]:
    hit = [r for r in rows if all(r[k] == v for k, v in where.items())]
    assert len(hit) == 1, (where, hit)
    return hit[0]


def test_variance_measures_and_their_denominators() -> None:
    rows = _accuracy(_forecasts())
    cell = {"series_code": "vol_garch", "slice": "all", "provenance": "live"}
    # QLIKE over RV > 0: five exact forecasts (2|2, 1|1, 4|4, 1|1, 1|1), each 0.
    # Security 2 at O3 has RV = 0: not in QLIKE; one of the five is flagged (2 at O2).
    q = _one(rows, measure="qlike", **cell)
    assert q["value"] == pytest.approx(0.0, abs=1e-15)
    assert (q["n"], q["n_flagged_input"], q["n_pending"], q["n_refused"]) == (5, 1, 1, 1)
    assert q["origin_month"] == D(2024, 3, 1) and q["entity_code"] is None
    assert q["complete_through"] == D(2024, 3, 7)
    # L_Q′ = ln σ̂² + RV/σ̂²: (ln2 + 1, 1, ln4 + 1, 1, 1, ln½ + 0) → (ln 4 + 5)/6.
    qp = _one(rows, measure="qlike_prime", **cell)
    assert qp["value"] == pytest.approx((math.log(4.0) + 5.0) / 6.0, rel=1e-14)
    assert qp["n"] == 6
    # MSE: only 2 at O3 misses, (0 − 0.5)² = 0.25 → 0.25/6.
    assert _one(rows, measure="mse_var", **cell)["value"] == pytest.approx(0.25 / 6)


def test_dm_against_the_benchmark_by_origin() -> None:
    # d̄_t, the mean over securities of L_Q′(garch) − L_Q′(ewma):
    # O1: (ln2 + 1 − 2, 1 − 1)/2 = (ln2 − 1)/2
    # O2: (1 − 1, 1 − (ln2 + ½))/2 = (½ − ln2)/2
    # O3: (ln4 + 1 − (ln2 + 2), ln½ − 0)/2 = (ln2 − 1 − ln2)/2 = −½
    # T = 3; ℓ = max(h − 1 = 0, ⌊4(0.03)^{2/9}⌋ = 1) = 1.
    d = [(LN2 - 1) / 2, (0.5 - LN2) / 2, -0.5]
    expected = G.diebold_mariano(d, lags=1, horizon=1)
    rows = _accuracy(_forecasts())
    cell = {"series_code": "vol_garch", "slice": "all", "provenance": "live"}
    stat = _one(rows, measure="dm_stat_vs_benchmark", **cell)
    assert stat["value"] == pytest.approx(expected.statistic, rel=1e-12)
    assert stat["n"] == 6
    p = _one(rows, measure="dm_p_vs_benchmark", **cell)
    assert p["value"] == pytest.approx(expected.p_less, rel=1e-12)
    # A benchmark is not compared with anything.
    assert not [
        r for r in rows if r["series_code"] == "vol_ewma" and r["measure"].startswith("dm_")
    ]


def test_slices_split_flagged_inputs() -> None:
    rows = _accuracy(_forecasts())
    flagged = _one(rows, measure="qlike_prime", series_code="vol_garch", slice="input_flagged")
    assert (flagged["n"], flagged["n_flagged_input"]) == (1, 1)
    assert flagged["value"] == pytest.approx(1.0)  # ln 1 + 1/1
    clean = _one(rows, measure="qlike_prime", series_code="vol_garch", slice="input_clean")
    assert (clean["n"], clean["n_flagged_input"]) == (5, 0)
    # The pending and refused forecasts are unflagged: counted in input_clean.
    assert (clean["n_pending"], clean["n_refused"]) == (1, 1)


def test_live_and_backfilled_are_never_pooled() -> None:
    both = pa.concat_tables([_forecasts("live"), _forecasts("backfilled")])
    with pytest.raises(InputError, match="two forecasts"):
        _accuracy(both)  # one target, two rows of the same series: refused, not pooled
    # Backfilled alone gives its own rows, never "any".
    rows = _accuracy(_forecasts("backfilled"))
    assert {r["provenance"] for r in rows} == {"backfilled"}
    with pytest.raises(InputError, match="live or backfilled"):
        _accuracy(_forecasts("any"))


def test_a_forecast_without_a_target_is_refused() -> None:
    lookup = dict(LOOKUP)
    del lookup[("security", None, 1, O1, 1)]
    with pytest.raises(InputError, match="no target"):
        _accuracy(_forecasts(), lookup)


def test_values_that_do_not_exist_are_null_with_their_counts() -> None:
    # Only the pending forecast: no pair, so every value is null and n is 0.
    t = pa.Table.from_pylist([_frow("vol_garch", 3, O1, 1.0, "live")])
    rows = _accuracy(t)
    assert {r["measure"] for r in rows} >= {"qlike", "mz_beta", "dm_stat_vs_benchmark"}
    for r in rows:
        assert r["value"] is None and r["n"] == 0 and r["n_pending"] == 1
    assert all(not (isinstance(r["value"], float) and math.isnan(r["value"])) for r in rows)


def test_the_forecast_is_restricted_to_the_covered_sessions() -> None:
    # h = 3, σ̂² = (1, 2, 3) per session; the target covers sessions 1 and 3: V^c = 4.
    lookup = {
        ("security", None, 1, O1, 3): Target(O3, False, 0.0, 4.0, np.array([True, False, True]))
    }
    row = _frow("vol_ewma", 1, O1, 0.0, "live", h=3)
    row["session_variance"] = [1.0, 2.0, 3.0]
    rows = M.variance_accuracy(
        pa.Table.from_pylist([row]), lookup, benchmark_of={}, cadence="daily"
    ).to_pylist()
    assert _one(rows, measure="mse_var", slice="all")["value"] == 0.0


def test_hac_lag_floor() -> None:
    assert [M.hac_lag_floor(h, "daily") for h in (1, 5, 21)] == [0, 4, 20]
    assert [M.hac_lag_floor(h, "month_end") for h in (1, 21, 22, 63, 252)] == [0, 0, 1, 2, 11]


@pytest.mark.parametrize(("h", "cadence"), [(5, "daily"), (21, "daily"), (63, "month_end")])
def test_every_hac_caller_passes_at_least_the_lag_floor(
    h: int, cadence: M.Cadence, monkeypatch: pytest.MonkeyPatch
) -> None:
    """ADR 0007 decision 1: an h-session test uses at least h − 1 lags (on the origin
    grid). Each origin is its own month-cell's origin here, so pairs exist."""
    seen: list[int] = []
    real = G.diebold_mariano

    def spy(d: Any, *, lags: int, horizon: int) -> Any:
        seen.append(lags)
        return real(d, lags=lags, horizon=horizon)

    monkeypatch.setattr(G, "diebold_mariano", spy)
    rng = np.random.default_rng(7)
    origins = [D(2024, 1, 1) + (D(2024, 1, 2) - D(2024, 1, 1)) * k for k in range(30)]
    lookup: dict[M.Key, Target] = {}
    rows = []
    for o in origins:
        rv = float(rng.uniform(0.5, 2.0))
        lookup[("aggregate", "us_market", None, o, h)] = Target(o, False, 0.0, rv, np.ones(h, bool))
        for series, scale in (("bench", 1.0), ("chal", 1.1)):
            rows.append(
                {
                    "series_code": series,
                    "level": "aggregate",
                    "entity_code": "us_market",
                    "security_id": None,
                    "origin_date": o,
                    "horizon_sessions": h,
                    "provenance": "live",
                    "input_dq": False,
                    "fallback": False,
                    "session_variance": list(rng.uniform(0.5, 2.0, h) * scale / h),
                }
            )
    M.variance_accuracy(
        pa.Table.from_pylist(rows), lookup, benchmark_of={"chal": "bench"}, cadence=cadence
    )
    assert seen and min(seen) >= M.hac_lag_floor(h, cadence)


# ---------------------------------------------------------------------------------------
# VaR
# ---------------------------------------------------------------------------------------

SESSIONS = [D(2024, 3, d) for d in (4, 5, 6, 7, 8, 11, 12, 13, 14, 15)]


def test_var_hits_kupiec_and_christoffersen() -> None:
    # The market, VaR 0.02 about the risk-free return at a = 0.05 on ten consecutive
    # sessions; the excess return x_{t+1} below −0.02 on origins 3, 4 and 5 (a cluster):
    # hits (0,0,1,1,1,0,0,0,0,0), generic's example. The total return carries ρ = 10⁻⁴
    # on top of x; the hit reads x.
    returns = [0.0, 0.01, -0.03, -0.05, -0.021, 0.0, 0.01, 0.0, 0.0, 0.005]
    lookup = {
        ("aggregate", "us_market", None, o, 1): Target(o, False, r + 1e-4, 0.0, YES, r)
        for o, r in zip(SESSIONS, returns, strict=True)
    }
    rows = [
        {
            "series_code": "var_garch",
            "level": "aggregate",
            "entity_code": "us_market",
            "security_id": None,
            "origin_date": o,
            "horizon_sessions": 1,
            "provenance": "live",
            "input_dq": False,
            "fallback": False,
            "tail": 0.05,
            "var": 0.02,
            "es": 0.025,
            "nu": None,
            "skew_lambda": None,
        }
        for o in SESSIONS
    ]
    out = M.var_accuracy(pa.Table.from_pylist(rows), lookup, sessions=SESSIONS).to_pylist()
    cell = {"slice": "all", "entity_code": "us_market"}
    assert _one(out, measure="var_hit_rate_95", **cell)["value"] == pytest.approx(0.3)
    hits = [0, 0, 1, 1, 1, 0, 0, 0, 0, 0]
    assert _one(out, measure="kupiec_p_95", **cell)["value"] == pytest.approx(
        G.kupiec(hits, alpha=0.05).p_value
    )
    assert _one(out, measure="christoffersen_p_95", **cell)["value"] == pytest.approx(
        G.christoffersen(hits, alpha=0.05).conditional_coverage_p
    )

    # Drop the fifth origin: the series breaks there, and no transition crosses the gap.
    gap = [r for r in rows if r["origin_date"] != SESSIONS[4]]
    out = M.var_accuracy(pa.Table.from_pylist(gap), lookup, sessions=SESSIONS).to_pylist()
    # Hits (0,0,1,1 | 0,0,0,0,0): pairs 00 01 11, then 00 00 00 00 → n₀₀ 5, n₀₁ 1, n₁₁ 1;
    # N = 2 of T = 9.
    expected = G.christoffersen_counts(5, 1, 0, 1, n=9, hits=2, alpha=0.05)
    assert _one(out, measure="christoffersen_p_95", **cell)["value"] == pytest.approx(
        expected.conditional_coverage_p
    )


def _tail_rows(
    h: int, origins: list[date], sids: list[int], tail: float, nu: float | None, skew: float | None
) -> list[dict[str, Any]]:
    """Forecasts of σ = 1 at ``tail`` under a standardized law, its own constants."""
    if nu is None:
        c = normal_tail_constants((tail,))
        q, e = c.quantile(tail), c.shortfall(tail)
    else:
        q = skewt_quantile(tail, nu, skew or 0.0)
        e = skewt_expected_shortfall(tail, nu, skew or 0.0, 1e-10)
    return [
        {
            "series_code": "v",
            "level": "security",
            "entity_code": None,
            "security_id": s,
            "origin_date": o,
            "horizon_sessions": h,
            "provenance": "live",
            "input_dq": False,
            "fallback": False,
            "tail": tail,
            "var": -q,
            "es": e,
            "nu": nu,
            "skew_lambda": skew,
        }
        for s in sids
        for o in origins
    ]


@pytest.mark.parametrize(("nu", "skew"), [(None, None), (4.0, None), (3.0, -0.3)])
def test_the_es_backtest_is_acerbi_and_szekelys(nu: float | None, skew: float | None) -> None:
    # One security over 40 origins, three returns past VaR: Z2 is the generic layer's, and
    # its p that of a simulation drawn here from the same law.
    origins = [D(2024, 1, 1) + timedelta(days=i) for i in range(40)]
    rows = _tail_rows(1, origins, [1], 0.05, nu, skew)
    var, es = rows[0]["var"], rows[0]["es"]
    x = np.zeros(40)
    x[[3, 17, 18]] = [-1.05 * var, -1.3 * es, -2.0 * es]
    lookup = {
        ("security", None, 1, o, 1): Target(o, False, 0.0, 0.0, YES, float(v))
        for o, v in zip(origins, x, strict=True)
    }
    hits = M.pair_var(pa.Table.from_pylist(rows), lookup, sessions=origins)
    stats = M.RunStatistics()
    stats._add_hits(hits)
    got = {r["name"]: r["value"] for r in stats.table().to_pylist()}
    v, e = np.full(40, var), np.full(40, es)
    z2 = G.es_z2(x, v, e, alpha=0.05)
    assert got["es_z2_95_h1_live"] == pytest.approx(z2, rel=1e-12)
    u = np.random.default_rng(7).random((20_000, 40))
    law = (np.array([math.inf if nu is None else nu]), np.array([skew or 0.0]))
    draws = standardized_quantiles(u.ravel(), *law).reshape(u.shape)
    p = G.es_z2_pvalue(z2, draws, v, e, alpha=0.05)
    assert 0.02 < p < 0.6
    assert got["es_z2_p_95_h1_live"] == pytest.approx(p, abs=0.02)


def test_es_histories_move_a_cross_section_together() -> None:
    # Fifty securities with one security's forecasts and returns hold no more evidence
    # than it does: the same Z2 and the same p.
    origins = [D(2024, 1, 1) + timedelta(days=i) for i in range(20)]
    out = []
    for sids in ([1], list(range(1, 51))):
        rows = _tail_rows(1, origins, sids, 0.05, 5.0, None)
        lookup = {
            ("security", None, s, o, 1): Target(
                o, False, 0.0, 0.0, YES, -3.0 if i in (4, 9) else 0.1
            )
            for s in sids
            for i, o in enumerate(origins)
        }
        table = M.var_accuracy(pa.Table.from_pylist(rows), lookup, sessions=origins).to_pylist()
        out.append([_one(table, measure=m, slice="all") for m in ("es_z2_95", "es_z2_p_95")])
    for one, many in zip(*out, strict=True):
        assert many["n"] == 50 * one["n"]
        assert many["value"] == pytest.approx(one["value"], rel=1e-9)


def test_ten_day_hits_follow_one_another_ten_sessions_apart() -> None:
    sessions = [D(2024, 1, 1) + timedelta(days=i) for i in range(60)]
    origins = sessions[::10]
    rows = _tail_rows(10, origins, [1], 0.05, None, None)
    covered = np.ones(10, dtype=bool)
    lookup = {
        ("security", None, 1, o, 10): Target(
            o + timedelta(days=10), False, 0.0, 0.0, covered, -2.0 if i in (1, 2) else 0.0
        )
        for i, o in enumerate(origins)
    }
    out = M.var_accuracy(pa.Table.from_pylist(rows), lookup, sessions=sessions).to_pylist()
    got = _one(out, measure="christoffersen_p_95", slice="all", origin_month=D(2024, 1, 1))
    # January's origins 1, 11, 21 and 31: hits 0 1 1 0.
    want = G.christoffersen_counts(0, 1, 1, 1, n=4, hits=2, alpha=0.05).conditional_coverage_p
    assert got["horizon_sessions"] == 10 and got["value"] == pytest.approx(want)


# ---------------------------------------------------------------------------------------
# With the score run's own targets
# ---------------------------------------------------------------------------------------


def test_target_lookup_over_the_golden_targets() -> None:
    source = FixtureSource(READS_DIR)
    as_of = D(2025, 1, 31)
    sec = realized_targets(
        source,
        [(1005, D(2024, 6, 10), 5), (1006, D(2024, 8, 27), 5), (1011, D(2024, 11, 1), 5)],
        as_of,
    )
    aggs = aggregates(source, D(2024, 8, 1), D(2024, 9, 30))
    fu = source.delisting_returns([1005, 1006], D(2024, 1, 2), as_of).table
    agg = aggregate_targets(aggs, fu, [("market", D(2024, 8, 26), 5)], as_of)
    lookup = M.target_lookup(sec, agg)
    assert lookup[("security", None, 1005, D(2024, 6, 10), 5)].status("variance") == "scored"
    assert lookup[("security", None, 1006, D(2024, 8, 27), 5)].status("variance") == "pending"
    assert lookup[("security", None, 1011, D(2024, 11, 1), 5)].status("return") == "refused"
    assert (
        lookup[("aggregate", "us_market", None, D(2024, 8, 26), 5)].status("variance") == "pending"
    )


# ---------------------------------------------------------------------------------------
# Fit diagnostics
# ---------------------------------------------------------------------------------------

R1, R2 = D(2024, 1, 31), D(2024, 2, 29)


def _gjr(sid: int, day: date, phi_beta: float, z: np.ndarray | None, **kw: Any) -> M.FitRecord:
    params = {
        "alpha": 0.02,
        "beta": phi_beta,
        "gamma": 0.1,
        "kappa": 0.5,
        "nu": 6.0,
        "skew_lambda": -0.1,
    }
    return M.FitRecord(
        series_code="vol_gjr",
        method="gjr_skewt",
        level=kw.get("level", "security"),
        entity_code=kw.get("entity"),
        security_id=None if kw.get("level") == "aggregate" else sid,
        refit_date=day,
        converged=kw.get("converged", True),
        fallback_reason=kw.get("fallback"),
        params=params,
        z=z,
    )


def test_fit_diagnostics_across_fits() -> None:
    rng = np.random.default_rng(11)
    z = [rng.standard_normal(600) for _ in range(4)]
    records = [
        # φ = 0.02 + β + 0.1·0.5: β 0.90 → 0.97, 0.93 → 1.00 (above the cap, still accepted
        # for the test's sake), 0.88 → 0.95.
        _gjr(1, R1, 0.90, z[0]),
        _gjr(2, R1, 0.93, z[1]),
        _gjr(3, R1, 0.88, z[2]),
        _gjr(4, R1, 0.99, None, fallback="nonstationary"),
        _gjr(5, R1, 0.80, None, fallback="not_converged", converged=False),
        # The next refit of 1: φ 0.97 → 0.95.
        _gjr(1, R2, 0.88, z[3]),
    ]
    rows = M.fit_diagnostics(records).to_pylist()

    def v(name: str, day: date = R1) -> Any:
        hit = [r for r in rows if r["name"] == name and r["origin_date"] == day]
        assert len(hit) == 1, name
        return hit[0]["value"]

    assert v("n_fits") == 5
    assert v("nonconverged_share") == pytest.approx(1 / 5)
    assert v("fallback_share") == pytest.approx(2 / 5)
    assert v("fallback_share_nonstationary") == pytest.approx(1 / 5)
    assert v("fallback_share_not_converged") == pytest.approx(1 / 5)
    assert v("phi_q50") == pytest.approx(0.97)
    assert v("persistence_capped_share") == pytest.approx(1 / 3)
    assert v("phi_change_median") is None  # no earlier refit
    assert v("phi_change_median", R2) == pytest.approx(0.02)
    # The residuals are i.i.d. normal: rejection shares are shares, and the skew-t PIT is
    # computed (a value, not None).
    for name in ("ljung_box_z_10_reject_share", "arch_lm_reject_share", "ks_pit_reject_share"):
        assert 0.0 <= v(name) <= 1.0
    assert v("sign_bias_reject_share") is not None
    assert {r["scope"] for r in rows} == {"fit"}
    assert all(r["entity_code"] is None for r in rows)  # securities: pooled only
    assert all(r["value"] is None or math.isfinite(r["value"]) for r in rows)


def test_fit_diagnostics_per_aggregate_fit_and_har_signs() -> None:
    rng = np.random.default_rng(3)
    agg = _gjr(0, R1, 0.90, rng.standard_normal(600), level="aggregate", entity="us_market")
    har = [
        M.FitRecord("vol_har", "har_rv", "security", None, sid, R1, None, None, coefs)
        for sid, coefs in (
            (1, {"har_bd": 0.3, "har_bw": 0.4, "har_bm": 0.2}),
            (2, {"har_bd": 0.3, "har_bw": -0.1, "har_bm": 0.2}),
        )
    ]
    rows = M.fit_diagnostics([agg, *har]).to_pylist()
    mine = {r["name"]: r for r in rows if r["entity_code"] == "us_market"}
    assert mine["phi"]["value"] == pytest.approx(0.97)
    assert mine["half_life"]["value"] == pytest.approx(math.log(0.5) / math.log(0.97))
    assert 0.0 <= mine["ljung_box_sq_22_p"]["value"] <= 1.0
    neg = {r["name"]: r["value"] for r in rows if r["series_code"] == "vol_har"}
    assert neg["har_negative_share_bw"] == pytest.approx(0.5)
    assert neg["har_negative_share_bd"] == 0.0


def test_standardized_residuals_follow_the_filter() -> None:
    from norn.volatility.garch import Family, GarchParams, InitialState

    p = GarchParams(Family.GARCH_T, 0.001, 1e-5, 0.05, 0.0, 0.9, 8.0, None, 0.5)
    init = InitialState("test", 1e-4, 1e-4, 0.5e-4)
    x = np.array([0.01, np.nan, -0.02])
    # σ²₁ = ω + α·e2 + β·h0 = 1e-5 + 0.05e-4 + 0.9e-4 = 1.05e-4
    # σ²₂ = ω + 0.05·(0.009)² + 0.9·σ²₁;  σ²₃ = ω + φ·σ²₂ (no return on session 2)
    v1 = 1e-5 + 0.05 * 1e-4 + 0.9 * 1e-4
    v2 = 1e-5 + 0.05 * 0.009**2 + 0.9 * v1
    v3 = 1e-5 + 0.95 * v2
    z = M.standardized_residuals(p, x, init)
    np.testing.assert_allclose(z, [0.009 / math.sqrt(v1), -0.021 / math.sqrt(v3)], rtol=1e-12)


def test_term_structure_gap() -> None:
    assert M.term_structure_gap([1.0, 2.2], [1.0, 2.0]) == pytest.approx(0.1)
