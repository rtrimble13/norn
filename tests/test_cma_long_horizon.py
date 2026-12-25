"""Long-horizon volatility and the reverse-optimization cross-check (A5-5, norn#23;
methodology §8.5, §8.8).

What could silently be wrong: a long-horizon variance that is not §6.6's capped and
blended sum, or that annualizes by the wrong factor; a fallback row read as a fitted one;
V̄ from the fit window instead of the expanding one; a Treasury bucket's variance with a
filled month, a month after t, or the wrong divisor; implied returns from the monthly
matrix, from weights that were not renormalized over the classes present, or put in a
CMA's place; reference weights that do not cover the classes, or that leave the hash.
"""

from __future__ import annotations

import dataclasses
import math
from datetime import date, timedelta

import numpy as np
import pytest

from norn.artifacts.registry import config_hash
from norn.cma import (
    IMPLIED,
    TRACK_RECORD,
    ClassReturns,
    ImpliedBeside,
    LongVolatility,
    LongVolatilityRefused,
    ReverseOptimization,
    ReverseOptimizationRefused,
    ServedState,
    cma_implied_delta,
    covariance_ratio,
    expanding_anchor,
    garch_long_volatility,
    implied_beside,
    monthly_long_volatility,
    reverse_optimization,
    served_configs,
)
from norn.covariance import Excluded, OriginCovariance
from norn.errors import (
    CovarianceRefusal,
    FallbackReason,
    InputError,
    ReverseOptimizationRefusal,
)
from norn.model import (
    LONG_RUN_V1,
    REVERSE_OPTIMIZATION_V1,
    US_CMA_CONFIG_V1,
    ReverseOptimizationConfig,
    UsCmaConfig,
    cma_config_to_dict,
)
from norn.realized import Returns
from norn.volatility.garch import horizon_variance
from norn.volatility.longrun import OwnLongRun

T = date(2020, 12, 31)
GARCH, LONG_RUN = served_configs()


def _returns(x: np.ndarray, zero: np.ndarray | None = None) -> Returns:
    n = x.size
    valid = ~np.isnan(x)
    no = np.zeros(n, dtype=bool)
    return Returns(
        r=x.copy(),
        x=x.copy(),
        valid=valid,
        gap=no.copy(),
        screened=no.copy(),
        missing=no.copy(),
        zero=no.copy() if zero is None else zero,
        range_cause=np.zeros(n, dtype=np.int8),
        reversal=no.copy(),
    )


def _sessions(n: int, last: date = T) -> list[date]:
    return [last - timedelta(days=n - 1 - i) for i in range(n)]


def _anchor(variance: float, n: int = 4000) -> OwnLongRun:
    return OwnLongRun(n, variance, 4.0, 3.0 / n, date(2005, 1, 3), T)


# -- The configuration -------------------------------------------------------------------


def test_the_stated_weights_cover_every_class_but_cash_and_sum_to_one() -> None:
    ro = US_CMA_CONFIG_V1.reverse_optimization
    codes = [c for c, _ in ro.ro_reference_weights]
    risky = [c.code for c in US_CMA_CONFIG_V1.asset_classes.classes if c.code != "cash"]
    assert sorted(codes) == sorted(risky)
    assert math.fsum(w for _, w in ro.ro_reference_weights) == pytest.approx(1.0, abs=1e-12)
    assert ro.ro_delta == 2.5
    assert ro.weight("us_equity") == 0.40 and ro.weight("cash") is None


@pytest.mark.parametrize(
    "bad",
    [
        {"ro_delta": 0.0},
        {"ro_delta": math.inf},
        {"ro_reference_weights": (("us_equity", 0.6), ("ust_long", 0.6))},
        {"ro_reference_weights": (("us_equity", -0.1), ("ust_long", 1.1))},
        {"ro_reference_weights": (("us_equity", 0.5), ("us_equity", 0.5))},
        {"ro_reference_weights": ()},
    ],
)
def test_weights_or_a_delta_that_cannot_hold_are_refused(bad: dict[str, object]) -> None:
    with pytest.raises(ValueError, match="ReverseOptimizationConfig"):
        dataclasses.replace(REVERSE_OPTIMIZATION_V1, **bad)


def test_weights_that_miss_a_class_or_name_cash_are_refused() -> None:
    weights = dict(REVERSE_OPTIMIZATION_V1.ro_reference_weights)
    commodities = weights.pop("commodities")
    weights["reits"] += commodities
    missing = ReverseOptimizationConfig(2.5, tuple(weights.items()))
    with pytest.raises(ValueError, match="missing \\['commodities'\\]"):
        dataclasses.replace(US_CMA_CONFIG_V1, reverse_optimization=missing)
    weights["cash"] = 0.0
    with pytest.raises(ValueError, match="unknown \\['cash'\\]"):
        dataclasses.replace(
            US_CMA_CONFIG_V1,
            reverse_optimization=ReverseOptimizationConfig(2.5, tuple(weights.items())),
        )


def _document(config: UsCmaConfig) -> dict[str, object]:
    return {
        "name": "us_cma_v1",
        "model_family": "cma",
        "start_date": "2001-01-31",
        "config": cma_config_to_dict(config),
        "series": [],
    }


def test_delta_weights_and_the_source_are_in_the_hash() -> None:
    base = config_hash(_document(US_CMA_CONFIG_V1))
    weights = list(REVERSE_OPTIMIZATION_V1.ro_reference_weights)
    weights[0], weights[1] = ("us_equity", 0.39), ("ust_short", 0.06)
    changes = [
        dataclasses.replace(
            US_CMA_CONFIG_V1,
            reverse_optimization=dataclasses.replace(REVERSE_OPTIMIZATION_V1, ro_delta=3.0),
        ),
        dataclasses.replace(
            US_CMA_CONFIG_V1,
            reverse_optimization=ReverseOptimizationConfig(2.5, tuple(weights)),
        ),
        dataclasses.replace(
            US_CMA_CONFIG_V1,
            long_volatility=dataclasses.replace(
                US_CMA_CONFIG_V1.long_volatility, source_series="sec_vol_garch_t"
            ),
        ),
    ]
    assert all(config_hash(_document(c)) != base for c in changes)
    plain = cma_config_to_dict(US_CMA_CONFIG_V1)
    assert plain["reverse_optimization"]["ro_reference_weights"][0] == ["us_equity", 0.40]
    assert plain["long_volatility"] == {
        "source_model": "us_vol_v1@1",
        "source_series": "sec_vol_gjr_skewt",
    }


def test_the_source_is_us_vol_v1s_gjr_skew_t_and_a_missing_series_is_refused() -> None:
    assert GARCH.phi_cap == 0.995 and GARCH.blend_delta == 0.998
    assert LONG_RUN is LONG_RUN_V1 or LONG_RUN == LONG_RUN_V1
    wrong = dataclasses.replace(
        US_CMA_CONFIG_V1,
        long_volatility=dataclasses.replace(
            US_CMA_CONFIG_V1.long_volatility, source_series="sec_vol_nonesuch"
        ),
    )
    with pytest.raises(InputError, match="no series sec_vol_nonesuch"):
        served_configs(wrong)


# -- Long-horizon volatility from a served state (§8.5) ------------------------------------


def test_s2_is_252_times_the_capped_and_blended_sum_over_h() -> None:
    vbar = 1.2e-4
    omega = vbar * (1.0 - 0.985)  # V_L = V̄: only the current state's excess decays
    state = ServedState("sec_vol_gjr_skewt", T, 2.5e-4, 0.985, omega)
    got = garch_long_volatility("us_equity", state, _anchor(vbar))
    assert isinstance(got, tuple)
    assert [v.years for v in got] == [3, 5, 10]
    for v in got:
        h = 252 * v.years
        want = 252 * horizon_variance(2.5e-4, 0.985, omega, h, vbar, GARCH) / h
        assert v.variance == want
        assert v.horizon_sessions == h and v.method == "garch"
        assert v.long_run_variance == vbar and v.persistence_capped is False
        assert v.fallback is False and v.label == TRACK_RECORD
        assert v.source == "us_vol_v1@1/sec_vol_gjr_skewt"
    # The current state's excess over V̄ is diluted the longer the horizon.
    gaps = [v.variance - 252 * vbar for v in got]
    assert gaps[0] > gaps[1] > gaps[2] > 0.0
    assert gaps[2] / (252 * vbar) < 0.05


def test_a_fallback_row_takes_the_cap_and_v_bar() -> None:
    """φ = 1, ω = 0: §6.6 puts φ_d = phi_cap and V_{L,d} = V̄ above 63 sessions."""
    vbar = 1.0e-4
    state = ServedState("sec_vol_gjr_skewt", T, 4.0e-4, 1.0, 0.0)
    got = garch_long_volatility("intl_developed", state, _anchor(vbar))
    assert isinstance(got, tuple)
    h0, d, cap = GARCH.blend_start_h, GARCH.blend_delta, GARCH.phi_cap
    for v in got:
        h = 252 * v.years
        # σ²_{t+k} = σ²_{t+1} up to 63; then (1 − w_k)(V̄ + cap^{k−1}(σ² − V̄)) + w_k V̄.
        k = np.arange(h0 + 1, h + 1, dtype=np.float64)
        w = 1.0 - d ** (k - h0)
        tail = (1.0 - w) * (vbar + cap ** (k - 1.0) * (4.0e-4 - vbar)) + w * vbar
        by_hand = h0 * 4.0e-4 + math.fsum(tail.tolist())
        assert v.variance == pytest.approx(252 * by_hand / h, rel=1e-12)
        assert v.fallback is True and v.persistence_capped is True


def test_the_state_must_be_the_sources_series_and_the_anchors_month() -> None:
    with pytest.raises(InputError, match="reads sec_vol_gjr_skewt"):
        wrong = ServedState("sec_vol_garch_t", T, 1e-4, 0.98, 1e-6)
        garch_long_volatility("x", wrong, _anchor(1e-4))
    late = dataclasses.replace(_anchor(1e-4), training_end=date(2021, 1, 29))
    with pytest.raises(InputError, match="the anchor ends"):
        garch_long_volatility("x", ServedState("sec_vol_gjr_skewt", T, 1e-4, 0.98, 1e-6), late)


def test_a_refused_anchor_is_the_figures_refusal() -> None:
    refused = LongVolatilityRefused("emerging", T, FallbackReason.SHORT_HISTORY, "few", 10)
    state = ServedState("sec_vol_gjr_skewt", T, 1e-4, 0.98, 1e-6)
    assert garch_long_volatility("emerging", state, refused) is refused


def test_the_anchor_expands_over_every_return_not_the_fit_window() -> None:
    """Twelve years of returns, the first two far noisier: V̄ is the mean square over all
    of them, which a 2,520-session window would miss."""
    rng = np.random.default_rng(20261215)
    n = 3024
    x = rng.normal(0.0, 0.01, n)
    x[:504] *= 3.0
    x[17] = np.nan  # not a valid return: left out, not zero-filled
    sessions = _sessions(n)
    got = expanding_anchor("us_equity", _returns(x), sessions, T, LONG_RUN)
    assert isinstance(got, OwnLongRun)
    valid = x[~np.isnan(x)]
    assert got.n_obs == n - 1
    assert got.variance == pytest.approx(math.fsum((valid**2).tolist()) / (n - 1), rel=1e-15)
    assert got.training_start == sessions[0] and got.training_end == T
    window = x[-2520:]
    assert abs(got.variance - np.nanmean(window**2)) > 0.1 * got.variance


def test_the_anchor_reads_nothing_after_t() -> None:
    rng = np.random.default_rng(7)
    n = 800
    x = rng.normal(0.0, 0.01, n)
    sessions = _sessions(n, T + timedelta(days=40))
    t = sessions[759]
    before = expanding_anchor("reits", _returns(x), sessions, t, LONG_RUN)
    x2 = x.copy()
    x2[760:] *= 50.0
    after = expanding_anchor("reits", _returns(x2), sessions, t, LONG_RUN)
    assert before == after and isinstance(before, OwnLongRun) and before.training_end == t


def test_the_anchor_refuses_a_short_or_stale_window() -> None:
    x = np.full(40, 0.01)
    short = expanding_anchor("tips", _returns(x), _sessions(40), T, LONG_RUN)
    assert isinstance(short, LongVolatilityRefused)
    assert short.reason is FallbackReason.SHORT_HISTORY and short.n_obs == 40
    n = 300
    x = np.random.default_rng(3).normal(0.0, 0.01, n)
    zero = np.zeros(n, dtype=bool)
    zero[100:111] = True  # eleven valid zero returns in a row
    x[100:111] = 0.0
    stale = expanding_anchor("tips", _returns(x, zero), _sessions(n), T, LONG_RUN)
    assert isinstance(stale, LongVolatilityRefused)
    assert stale.reason is FallbackReason.STALE_INPUT
    with pytest.raises(InputError, match="not a session"):
        expanding_anchor("tips", _returns(x), _sessions(n), T + timedelta(days=1), LONG_RUN)


# -- A Treasury bucket's and cash's (§8.5) -------------------------------------------------


def _months(n: int, first: date = date(2001, 1, 31)) -> tuple[date, ...]:
    out, y, m = [], first.year, first.month
    for _ in range(n):
        nxt = date(y + (m // 12), m % 12 + 1, 1)
        out.append(nxt - timedelta(days=1))
        y, m = nxt.year, nxt.month
    return tuple(out)


def test_twelve_times_the_sample_variance_of_the_months_up_to_t() -> None:
    rng = np.random.default_rng(11)
    months = _months(100)
    r = rng.normal(0.003, 0.012, 100)
    r[[5, 40]] = np.nan  # months without a return: left out and never filled
    t = months[79]
    got = monthly_long_volatility(ClassReturns("ust_long", months, r, ("x",) * 100), t)
    assert isinstance(got, tuple) and [v.years for v in got] == [3, 5, 10]
    kept = r[:80][~np.isnan(r[:80])]
    want = 12.0 * float(np.var(kept, ddof=1))
    assert all(v.variance == pytest.approx(want, rel=1e-13) for v in got)
    assert all(v.n_obs == 78 and v.method == "monthly" and v.label == TRACK_RECORD for v in got)
    later = r.copy()
    later[80:] *= 20.0
    again = monthly_long_volatility(ClassReturns("ust_long", months, later, ("x",) * 100), t)
    assert again == got


def test_too_few_months_are_refused_and_an_equity_class_is_not_monthly() -> None:
    months = _months(59)
    r = np.full(59, 0.002) + np.linspace(0, 0.001, 59)
    got = monthly_long_volatility(ClassReturns("cash", months, r, ("x",) * 59), months[-1])
    assert isinstance(got, LongVolatilityRefused)
    assert got.reason is FallbackReason.SHORT_HISTORY and got.n_obs == 59
    flat = monthly_long_volatility(
        ClassReturns("cash", _months(60), np.full(60, 0.002), ("x",) * 60), _months(60)[-1]
    )
    assert isinstance(flat, LongVolatilityRefused) and flat.reason is FallbackReason.NON_FINITE
    with pytest.raises(InputError, match="does not take the monthly"):
        monthly_long_volatility(ClassReturns("us_equity", months, r, ("x",) * 59), months[-1])


# -- The covariance and the cross-check (§8.7, §8.8) ---------------------------------------

CLASSES = ("us_equity", "ust_intermediate", "intl_developed")
#: A monthly covariance, positive definite.
MONTHLY = np.array(
    [
        [0.0020, 0.0001, 0.0015],
        [0.0001, 0.0003, 0.0000],
        [0.0015, 0.0000, 0.0025],
    ]
)


def _cov(classes: tuple[str, ...] = CLASSES, m: np.ndarray = MONTHLY) -> OriginCovariance:
    return OriginCovariance(
        T, classes, _months(60), (), (), None, {"lw": m, "ewma": m}, 0.3, {"lw": 1e-4}
    )


def test_the_ratio_is_s2_over_the_annualized_diagonal() -> None:
    vol = LongVolatility("us_equity", T, 5, "garch", 0.030, 4000, "s", 1e-4, False, False)
    assert covariance_ratio(vol, _cov()) == pytest.approx(0.030 / (12 * 0.0020), rel=1e-15)
    other = dataclasses.replace(vol, code="emerging")
    assert covariance_ratio(other, _cov()) is None
    refused = OriginCovariance(T, (), (), (), (), CovarianceRefusal.SHORT_WINDOW, {}, None, {})
    assert covariance_ratio(vol, refused) is None


def test_pi_is_delta_times_the_annual_lw_matrix_times_the_renormalized_weights() -> None:
    got = reverse_optimization(_cov())
    assert isinstance(got, ReverseOptimization)
    stated = dict(REVERSE_OPTIMIZATION_V1.ro_reference_weights)
    raw = np.array([stated[c] for c in CLASSES])
    w = raw / raw.sum()  # 0.40, 0.10, 0.15 of 0.65
    assert got.weights == pytest.approx(tuple(w.tolist()), abs=1e-15)
    assert math.fsum(got.weights) == pytest.approx(1.0, abs=1e-15)
    want = 2.5 * (12.0 * MONTHLY) @ w
    assert got.implied == pytest.approx(tuple(want.tolist()), rel=1e-14)
    # Every stated class the matrix does not hold is disclosed, in class order; cash is
    # never stated.
    assert got.dropped == (
        "ust_short", "ust_long", "emerging", "ig_credit", "high_yield", "tips", "reits",
        "commodities", "us_core_bonds", "municipal",
    )  # fmt: skip
    assert got.reference == REVERSE_OPTIMIZATION_V1.ro_reference_weights
    assert got.label == IMPLIED and got.delta == 2.5
    assert got.of("ust_intermediate") == got.implied[1] and got.of("cash") is None


def test_with_every_class_present_the_stated_weights_are_used_as_they_are() -> None:
    codes = tuple(c for c, _ in REVERSE_OPTIMIZATION_V1.ro_reference_weights)
    order = [c.code for c in US_CMA_CONFIG_V1.asset_classes.classes]
    codes = tuple(sorted(codes, key=order.index))
    n = len(codes)
    m = 0.0004 * np.eye(n) + 0.0001
    got = reverse_optimization(_cov(codes, m))
    assert isinstance(got, ReverseOptimization) and got.dropped == ()
    stated = dict(REVERSE_OPTIMIZATION_V1.ro_reference_weights)
    assert got.weights == pytest.approx(tuple(stated[c] for c in codes), abs=1e-15)


def test_a_diagonal_matrix_gives_delta_sigma2_w() -> None:
    m = np.diag([0.0020, 0.0003, 0.0025])
    got = reverse_optimization(_cov(m=m))
    assert isinstance(got, ReverseOptimization)
    for i in range(3):
        assert got.implied[i] == pytest.approx(2.5 * 12 * m[i, i] * got.weights[i], rel=1e-15)


def test_a_refused_matrix_or_no_weight_is_refused_never_zero() -> None:
    refused = OriginCovariance(
        T, (), (), (), (Excluded("tips", CovarianceRefusal.SHORT_HISTORY, "few"),),
        CovarianceRefusal.NO_CLASS, {}, None, {},
    )  # fmt: skip
    got = reverse_optimization(refused)
    assert isinstance(got, ReverseOptimizationRefused)
    assert got.reason is ReverseOptimizationRefusal.NO_COVARIANCE and got.detail == "no_class"
    weights = dict(REVERSE_OPTIMIZATION_V1.ro_reference_weights)
    weights["us_equity"] += weights["commodities"]
    weights["commodities"] = 0.0
    zero = dataclasses.replace(
        US_CMA_CONFIG_V1,
        reverse_optimization=ReverseOptimizationConfig(2.5, tuple(weights.items())),
    )
    one = _cov(("commodities",), np.array([[0.003]]))
    none = reverse_optimization(one, zero)
    assert isinstance(none, ReverseOptimizationRefused)
    assert none.reason is ReverseOptimizationRefusal.NO_REFERENCE_WEIGHT


def test_pi_sits_beside_the_cma_excess_and_never_replaces_it() -> None:
    ro = reverse_optimization(_cov())
    assert isinstance(ro, ReverseOptimization)
    a = {"us_equity": 0.075, "ust_intermediate": 0.042, "cash": 0.031}
    table = implied_beside(ro, 5, a, s2_equity=0.026)
    rows = {r.code: r for r in table.rows}
    assert rows["us_equity"].cma_excess == pytest.approx(0.075 - 0.031)
    assert rows["ust_intermediate"].cma_excess == pytest.approx(0.042 - 0.031)
    # An ETF class has no CMA (§8.1): its implied return stands alone, labelled.
    assert rows["intl_developed"].cma_excess is None
    assert all(isinstance(r, ImpliedBeside) and r.label == IMPLIED for r in table.rows)
    assert [r.implied for r in table.rows] == list(ro.implied)
    assert table.cma_delta == pytest.approx((0.075 - 0.031) / 0.026)
    assert table.reference == ro.reference and table.dropped == ro.dropped
    without_cash = implied_beside(ro, 5, {"us_equity": 0.075}, s2_equity=0.026)
    assert without_cash.cma_delta is None
    assert all(r.cma_excess is None for r in without_cash.rows)


def test_the_cmas_implied_delta_needs_a_positive_variance() -> None:
    assert cma_implied_delta(0.08, 0.03, 0.025) == pytest.approx(2.0)
    with pytest.raises(InputError):
        cma_implied_delta(0.08, 0.03, 0.0)
