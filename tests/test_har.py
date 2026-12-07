"""HAR-RV (methodology §6.8; A4-8): the realized measure by hand, the one proxy per
window, the rows and regressors by hand, OLS against its normal equations, every
refusal by its code, ``training_end ≤ origin``, the rolling window, and no look-ahead.

Synthetic recovery of a simulated HAR process is ``test_har_recovery.py``.
"""

from __future__ import annotations

import dataclasses
import math
from datetime import date
from functools import cache
from typing import Any

import numpy as np
import pyarrow.parquet as pq
import pytest

from golden import READS_DIR
from norn.errors import ExitCode, HarRefusal, OutputInvariantError
from norn.model import GARCH_V1, HAR_V1
from norn.realized import (
    BAD_RANGE,
    DEGENERATE,
    RANGE_OK,
    Returns,
    SessionInputs,
    aggregate_returns,
    classify,
    session_inputs,
)
from norn.volatility import har as H

# ---------------------------------------------------------------------------------------
# The golden fixture, one security at a time
# ---------------------------------------------------------------------------------------


@cache
def _rows(name: str) -> list[dict[str, Any]]:
    return pq.read_table(READS_DIR / f"{name}.parquet").to_pylist()


@cache
def _sessions() -> list[date]:
    days = sorted(r["date"] for r in _rows("calendar") if r["is_open"])
    return [d for d in days if date(2022, 1, 3) <= d <= date(2025, 1, 31)]


def _golden(
    sid: int, subject: H.Subject = H.Subject.SECURITY, edit: Any = None
) -> tuple[H.HarInputs, dict[date, int]]:
    """One security's HarInputs on the fixture's sessions; ``edit(rows)`` may change the
    prices and bars rows first (a perturbation)."""
    days = _sessions()
    pos = {d: i for i, d in enumerate(days)}
    prices = [dict(r) for r in _rows("prices") if r["security_id"] == sid]
    bars = [dict(r) for r in _rows("bars") if r["security_id"] == sid]
    rates = [dict(r) for r in _rows("rates")]
    if edit is not None:
        edit(prices, bars, rates)

    def group(rows: list[dict[str, Any]], cols: tuple[str, ...]) -> dict[str, np.ndarray]:
        rows = sorted(rows, key=lambda r: r["trade_date"])
        out = {"idx": np.array([pos[r["trade_date"]] for r in rows], dtype=np.int64)}
        out.update({c: np.array([r[c] for r in rows], dtype=object) for c in cols})
        return out

    first = next(r["first_trade_date"] for r in _rows("universe") if r["security_id"] == sid)
    inputs = session_inputs(
        sid,
        len(days),
        group(prices, ("total_return", "sessions_spanned", "close_adj")),
        group(bars, ("open_adj", "high_adj", "low_adj", "close_adj", "ohlc_degenerate")),
        pos.get(first, -1),
    )
    rho = np.full(len(days), np.nan)
    for r in rates:
        if r["date"] in pos and r["rf_return"] is not None:
            rho[pos[r["date"]]] = math.log1p(r["rf_return"])
    ret = classify(inputs, rho)
    sessions = np.array(days, dtype="datetime64[D]")
    return H.HarInputs(sessions, ret, inputs, subject), pos


def _raw(sid: int, day: date) -> tuple[dict[str, Any], dict[str, Any], float]:
    p = next(r for r in _rows("prices") if r["security_id"] == sid and r["trade_date"] == day)
    b = next(r for r in _rows("bars") if r["security_id"] == sid and r["trade_date"] == day)
    rf = next(r["rf_return"] for r in _rows("rates") if r["date"] == day)
    return p, b, rf


def test_range_measure_by_hand() -> None:
    """RV_s = o_s² + ½(ln H/L)² − (2 ln 2 − 1)c_s², o_s = r_s − c_s (§6.8, §3.6)."""
    inputs, pos = _golden(1001)
    day = date(2024, 7, 16)
    p, b, _ = _raw(1001, day)
    r = math.log(1 + p["total_return"])
    c = math.log(b["close_adj"] / b["open_adj"])
    hl = math.log(b["high_adj"] / b["low_adj"])
    expected = (r - c) ** 2 + 0.5 * hl**2 - (2 * math.log(2) - 1) * c**2
    m = H.realized_measure(inputs, H.Proxy.RANGE)
    assert m.rv[pos[day]] == pytest.approx(expected, rel=1e-12)


def test_a_one_trade_bar_is_used_as_printed() -> None:
    """1013's one-trade bar (O = H = L = C) on 2024-05-20: c = 0 and no range, so RV is
    r², used as printed in a range window (ADR 0004 decision 3)."""
    inputs, pos = _golden(1013)
    day = date(2024, 5, 20)
    assert inputs.returns.range_cause[pos[day]] == DEGENERATE
    fit = H.fit(inputs, pos[date(2024, 5, 31)], HAR_V1)
    assert fit.proxy is H.Proxy.RANGE and fit.n_no_range == 0
    p, _, _ = _raw(1013, day)
    m = H.realized_measure(inputs, fit.proxy)
    assert m.rv[pos[day]] == pytest.approx(math.log(1 + p["total_return"]) ** 2, rel=1e-12)


def test_a_fund_uses_the_squared_excess_return() -> None:
    inputs, pos = _golden(1044, H.Subject.FUND)
    fit = H.fit(inputs, pos[date(2024, 12, 31)], HAR_V1)
    assert (fit.proxy, fit.proxy_reason) == (H.Proxy.SQUARED_RETURN, H.ProxyReason.FUND)
    day = date(2024, 12, 2)
    p, _, rf = _raw(1044, day)
    x = math.log(1 + p["total_return"]) - math.log(1 + rf)
    assert H.realized_measure(inputs, fit.proxy).rv[pos[day]] == pytest.approx(x * x, rel=1e-12)
    assert all(r.accepted for r in fit.regressions.values())


def test_golden_short_history_and_gap_origin() -> None:
    # 1011: first bar 2024-10-01, 61 valid returns by 2024-12-31 (63 needed): the
    # screened print and its reversal (norn#51) are not among them.
    inputs, pos = _golden(1011)
    fit = H.fit(inputs, pos[date(2024, 12, 31)], HAR_V1)
    assert fit.n_obs == 61
    assert {r.reason for r in fit.regressions.values()} == {HarRefusal.SHORT_HISTORY}
    # 1012's gap return on 2024-04-12: no daily lag, so no value there (lags_missing);
    # the next session's row misses three monthly lags (the halt): still none.
    inputs, pos = _golden(1012)
    fit = H.fit(inputs, pos[date(2024, 3, 28)], HAR_V1)
    origins = [pos[date(2024, 4, d)] for d in (8, 12, 15)]
    out = H.forecasts(fit, inputs, origins, HAR_V1)
    assert out.reason(date(2024, 4, 8), 1) is None
    assert out.reason(date(2024, 4, 12), 1) == HarRefusal.LAGS_MISSING
    assert out.reason(date(2024, 4, 15), 1) == HarRefusal.LAGS_MISSING
    assert out.value(date(2024, 4, 12), 5) is None


# ---------------------------------------------------------------------------------------
# Synthetic series
# ---------------------------------------------------------------------------------------


def _synthetic(
    n: int, seed: int = 0, causes: dict[int, int] | None = None
) -> tuple[H.HarInputs, np.ndarray]:
    """n sessions of a security with every return valid and a range on every bar,
    except the sessions given a range ``causes`` (degenerate or bad)."""
    rng = np.random.default_rng(seed)
    sigma = 0.01 * np.exp(np.cumsum(rng.normal(0, 0.05, n)))
    x = sigma * rng.standard_normal(n)
    total = np.expm1(x)
    o = np.exp(0.3 * x)
    c = o * np.exp(0.7 * x)
    h = np.maximum(o, c) * np.exp(np.abs(rng.normal(0, 0.005, n)))
    lo = np.minimum(o, c) * np.exp(-np.abs(rng.normal(0, 0.005, n)))
    degenerate = np.zeros(n, dtype=bool)
    for i, cause in (causes or {}).items():
        if cause == DEGENERATE:
            o[i] = h[i] = lo[i] = c[i]
            degenerate[i] = True
        elif cause == BAD_RANGE:
            h[i] = 0.5 * min(o[i], c[i])
    first = 0
    total[first] = np.nan
    inputs = SessionInputs(
        security_id=1,
        has_bar=np.ones(n, dtype=bool),
        total_return=total,
        spanned=np.ones(n, dtype=np.int64),
        close_adj=c.copy(),
        open=o,
        high=h,
        low=lo,
        close=c,
        degenerate=degenerate,
        first_index=first,
    )
    ret = classify(inputs, np.zeros(n))
    sessions = np.datetime64("2010-01-04") + np.arange(n).astype("timedelta64[D]")
    return H.HarInputs(sessions, ret, inputs, H.Subject.SECURITY), x


def test_one_proxy_per_window_switches_above_the_share() -> None:
    """Over 10% of the window's valid bars without a range: the window uses x²."""
    n = 101  # 100 valid returns (the first bar has none)
    at = {i: DEGENERATE for i in range(5, 15)}  # 10 of 100: at the limit, a range window
    inputs, _ = _synthetic(n, causes=at)
    proxy, reason, share = H.choose_proxy(inputs, 0, n - 1, HAR_V1)
    assert (proxy, reason, share) == (H.Proxy.RANGE, None, 0.10)
    inputs, _ = _synthetic(n, causes={**at, 20: BAD_RANGE})  # 11 of 100
    proxy, reason, share = H.choose_proxy(inputs, 0, n - 1, HAR_V1)
    assert (proxy, reason) == (H.Proxy.SQUARED_RETURN, H.ProxyReason.DEGENERATE_SHARE)
    assert share == pytest.approx(0.11)
    rv = H.realized_measure(inputs, proxy).rv
    x = inputs.returns.x
    assert np.allclose(rv[1:], x[1:] ** 2, rtol=1e-15, atol=0)


def test_a_bar_without_a_range_has_no_measure_in_a_range_window() -> None:
    """A bad range in a range window: refused no_range and missing, never zero and never
    x² (one proxy per window); the value at that origin is refused no_range."""
    n = 200
    inputs, _ = _synthetic(n, causes={150: BAD_RANGE, 199: BAD_RANGE})
    assert inputs.returns.range_cause[150] == BAD_RANGE
    assert inputs.returns.range_cause[149] == RANGE_OK
    fit = H.fit(inputs, 160, HAR_V1)
    assert fit.proxy is H.Proxy.RANGE and fit.n_no_range == 1
    m = H.realized_measure(inputs, H.Proxy.RANGE)
    assert np.isnan(m.rv[150]) and m.no_range[150]
    out = H.forecasts(fit, inputs, [160, 199], HAR_V1)
    assert out.reasons[1][1] == HarRefusal.NO_RANGE
    assert out.reasons[1][0] is None and out.values[1][0] > 0


def test_regressors_and_targets_by_hand() -> None:
    rv = np.arange(1.0, 31.0)  # 30 sessions, RV_s = s + 1
    rv[10] = np.nan
    reg = H.regressors(rv, HAR_V1)
    s = 25  # lags 4 … 25: one missing (10)
    monthly = [v for v in rv[4:26] if not math.isnan(v)]
    assert reg.daily[s] == 26.0
    assert reg.weekly[s] == pytest.approx(sum(rv[21:26]) / 5)
    assert reg.monthly[s] == pytest.approx(sum(monthly) / 21)
    assert reg.usable[s]
    assert not reg.usable[10]  # no daily lag
    # Row 21: lags 0 … 21 with 10 missing → usable; row 20 also misses one before the
    # series (two missing) → unusable.
    assert reg.usable[21] and not reg.usable[20]
    target, ok = H.targets(rv, 5, HAR_V1)
    assert target[3] == pytest.approx(np.mean([5.0, 6.0, 7.0, 8.0, 9.0]))
    assert not ok[6]  # 7 … 11 holds the missing 10: 4 of 5 < ⌈0.9·5⌉
    assert ok[24] and not ok[25]  # 25 + 5 = 30 is past the last session


def test_rows_at_the_minimum_history() -> None:
    """63 sessions with a measure: 42 rows at h = 1 (lags before the window are missing,
    so the first row misses one), 38 at h = 5, 22 at h = 21. With ``har_min_obs`` = 40,
    h = 5 and h = 21 wait (§6.8: about 41 and 21 rows); 81 sessions give h = 21 40."""
    rv = np.random.default_rng(1).gamma(4, 1e-4 / 4, 81)
    assert H.regress(rv[:63], 1, HAR_V1).n_rows == 42
    assert H.regress(rv[:63], 1, HAR_V1).accepted
    for h, rows in ((5, 38), (21, 22)):
        r = H.regress(rv[:63], h, HAR_V1)
        assert (r.n_rows, r.reason) == (rows, HarRefusal.SHORT_HISTORY)
    assert H.regress(rv, 21, HAR_V1).n_rows == 40 and H.regress(rv, 21, HAR_V1).accepted


def test_ols_equals_its_normal_equations() -> None:
    rv = np.random.default_rng(2).gamma(4, 1e-4 / 4, 400)
    rv[[50, 51, 200]] = np.nan
    for h in (1, 5, 21):
        rows, X, y = [], [], []
        for s in range(len(rv) - h):
            lags = rv[max(0, s - 21) : s + 1]
            missing = 22 - int(np.sum(~np.isnan(lags)))
            future = rv[s + 1 : s + h + 1]
            if math.isnan(rv[s]) or missing > 1:
                continue
            if np.sum(~np.isnan(future)) < math.ceil(0.9 * h - 1e-9):
                continue
            week = rv[max(0, s - 4) : s + 1]
            rows.append(s)
            X.append([1.0, rv[s], np.nanmean(week), np.nanmean(lags)])
            y.append(np.nanmean(future))
        Xa, ya = np.array(X), np.array(y)
        expected = np.linalg.solve(Xa.T @ Xa, Xa.T @ ya)
        r = H.regress(rv, h, HAR_V1)
        assert r.n_rows == len(rows)
        assert r.coefficients is not None
        assert np.allclose(r.coefficients.as_array(), expected, rtol=1e-8, atol=1e-12)


def test_singular_design_is_refused_whatever_the_units() -> None:
    """A constant measure makes every regressor the intercept: refused. The condition
    number is of the design scaled to unit columns, so units do not decide it."""
    r = H.regress(np.full(300, 2e-4), 1, HAR_V1)
    assert r.reason is HarRefusal.SINGULAR_DESIGN and r.coefficients is None
    rv = np.random.default_rng(3).gamma(4, 1e-4 / 4, 300)
    small, large = H.regress(rv * 1e-6, 1, HAR_V1), H.regress(rv * 1e6, 1, HAR_V1)
    assert small.accepted and large.accepted
    assert small.condition == pytest.approx(large.condition, rel=1e-9)
    tight = dataclasses.replace(HAR_V1, har_cond_max=small.condition / 2)  # type: ignore[arg-type]
    assert H.regress(rv, 1, tight).reason is HarRefusal.SINGULAR_DESIGN


def test_a_nonpositive_forecast_is_refused_never_clipped() -> None:
    inputs, _ = _synthetic(300)
    fit = H.fit(inputs, 250, HAR_V1)
    negative = H.HarCoefficients(-1.0, 0.0, 0.0, 0.0)
    bad = dataclasses.replace(
        fit,
        regressions={
            **fit.regressions,
            1: dataclasses.replace(fit.regressions[1], coefficients=negative),
        },
    )
    out = H.forecasts(bad, inputs, [260, 270], HAR_V1)
    assert list(out.reasons[1]) == [HarRefusal.NONPOSITIVE_FORECAST] * 2
    assert np.all(np.isnan(out.values[1]))
    assert np.all(out.values[5] > 0)  # the other horizons stand


def test_values_from_stored_coefficients_by_hand() -> None:
    inputs, _ = _synthetic(300)
    fit = H.fit(inputs, 250, HAR_V1)
    out = H.forecasts(fit, inputs, [255], HAR_V1)
    rv = H.realized_measure(inputs, fit.proxy).rv
    x = np.array([1.0, rv[255], np.mean(rv[251:256]), np.mean(rv[234:256])])
    for h in (1, 5, 21):
        b = fit.regression(h).coefficients
        assert b is not None
        assert out.values[h][0] == pytest.approx(h * float(x @ b.as_array()), rel=1e-12)


def test_a_value_does_not_depend_on_the_origins_computed_with_it() -> None:
    """The value at an origin is the same bits whether it is computed alone or with
    others (A4-10): a matrix product's summation order depends on its size, so a
    chunked walk-forward would differ from one run in the last bit (ADR 0005, 9)."""
    inputs, _ = _synthetic(300)
    fit = H.fit(inputs, 250, HAR_V1)
    together = H.forecasts(fit, inputs, list(range(250, 300)), HAR_V1)
    for k, origin in enumerate(range(250, 300)):
        alone = H.forecasts(fit, inputs, [origin], HAR_V1)
        for h in (1, 5, 21):
            assert alone.values[h][0] == together.values[h][k] or (
                np.isnan(alone.values[h][0]) and np.isnan(together.values[h][k])
            )


def test_an_origin_before_training_end_is_refused() -> None:
    inputs, _ = _synthetic(300)
    fit = H.fit(inputs, 250, HAR_V1)
    with pytest.raises(OutputInvariantError, match="training_end") as caught:
        H.forecasts(fit, inputs, [249], HAR_V1)
    assert caught.value.exit_code == ExitCode.OUTPUT_INVALID == 4
    assert H.forecasts(fit, inputs, [250], HAR_V1).reasons[1][0] is None


def test_the_window_is_the_garch_refits_rolling_window() -> None:
    """At most ``fit_window_max`` (2,520) sessions ending at the origin: data before it,
    or after the origin, changes nothing."""
    n, origin = 2700, 2650
    inputs, _ = _synthetic(n, seed=5)
    base = H.fit(inputs, origin, HAR_V1)
    assert base.training_start == inputs.sessions[origin - 2519].astype(date)
    assert base.training_end == inputs.sessions[origin].astype(date)
    assert base.n_obs == 2520

    def perturbed(where: slice) -> H.HarInputs:
        r = inputs.returns
        x = r.x.copy()
        x[where] *= 3.0
        return dataclasses.replace(
            inputs, returns=dataclasses.replace(r, x=x), subject=H.Subject.FUND
        )

    fund = dataclasses.replace(inputs, subject=H.Subject.FUND)
    assert H.fit(perturbed(slice(0, origin - 2519)), origin, HAR_V1) == H.fit(fund, origin, HAR_V1)
    assert H.fit(perturbed(slice(origin + 1, n)), origin, HAR_V1) == H.fit(fund, origin, HAR_V1)
    assert H.fit(perturbed(slice(origin - 2519, origin - 2518)), origin, HAR_V1) != H.fit(
        fund, origin, HAR_V1
    )


def test_no_look_ahead_on_the_golden_fixture() -> None:
    """Every input dated after t changed (returns, bars, rates): the fit at t and the
    values at t and before are identical, bit for bit."""
    t = date(2024, 8, 30)

    def edit(
        prices: list[dict[str, Any]], bars: list[dict[str, Any]], rates: list[dict[str, Any]]
    ) -> None:
        for r in prices:
            if r["trade_date"] > t and r["total_return"] is not None:
                r["total_return"] = r["total_return"] * 2.0 + 0.01
        for r in bars:
            if r["trade_date"] > t:
                r["high_adj"] *= 1.05
                r["ohlc_degenerate"] = True
        for r in rates:
            if r["date"] > t and r["rf_return"] is not None:
                r["rf_return"] *= 3

    clean, pos = _golden(1001)
    moved, _ = _golden(1001, edit=edit)
    refit = pos[date(2024, 7, 31)]
    origins = list(range(refit, pos[t] + 1))
    a = H.fit(clean, refit, HAR_V1)
    b = H.fit(moved, refit, HAR_V1)
    assert a == b
    fa = H.forecasts(a, clean, origins, HAR_V1)
    fb = H.forecasts(b, moved, origins, HAR_V1)
    for h in (1, 5, 21):
        assert fa.values[h].tobytes() == fb.values[h].tobytes()
    later = H.forecasts(a, moved, [pos[t] + 1], HAR_V1)
    assert later.values[1][0] != H.forecasts(a, clean, [pos[t] + 1], HAR_V1).values[1][0]


def test_aggregate_inputs_need_no_bars() -> None:
    rng = np.random.default_rng(4)
    total = np.expm1(0.01 * rng.standard_normal(200))
    ret: Returns = aggregate_returns(total, np.zeros(200))
    sessions = np.datetime64("2015-01-02") + np.arange(200).astype("timedelta64[D]")
    inputs = H.HarInputs(sessions, ret, None, H.Subject.AGGREGATE)
    fit = H.fit(inputs, 199, HAR_V1)
    assert fit.proxy is H.Proxy.SQUARED_RETURN and fit.lacking_share is None
    assert fit.regression(1).accepted


def test_the_blend_above_63_sessions() -> None:
    """w̄_h = (1/h) ∑_{k=64}^{h} (1 − δ^{k−63}); V(h) = (1 − w̄)V_HAR + w̄·h·V̄ (§6.6)."""
    assert H.blend_weight(63, GARCH_V1) == 0.0
    assert H.blended_horizon_variance(0.01, 21, None, GARCH_V1) == 0.01
    for h in (64, 126, 252):
        direct = sum(1 - 0.998 ** (k - 63) for k in range(64, h + 1)) / h
        assert H.blend_weight(h, GARCH_V1) == pytest.approx(direct, rel=1e-12)
    w = H.blend_weight(252, GARCH_V1)
    v = H.blended_horizon_variance(0.05, 252, 1.5e-4, GARCH_V1)
    assert v == pytest.approx((1 - w) * 0.05 + w * 252 * 1.5e-4, rel=1e-15)
    with pytest.raises(ValueError, match="V̄"):
        H.blended_horizon_variance(0.05, 252, None, GARCH_V1)
