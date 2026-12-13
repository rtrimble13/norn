"""The security-return benchmarks (methodology §7; A5-1, norn#19).

Hand-built examples whose numbers are worked out below in plain arithmetic: the
monthly returns and the months that do not count; F_t(h) from a DTB3 rate; one
security's shrunk mean from its months to M_JS(h), with buckets whose intensity clamps,
does not clamp and has τ² = 0; one security's β by OLS, its Vasicek shrinkage and
M_CAPM(h); and the refusals, none of which is a zero.
"""

from __future__ import annotations

import math
from dataclasses import replace
from datetime import date, timedelta

import numpy as np
import pytest

from norn.errors import InputError, RealizedRefusal, ReturnRefusal
from norn.model import RETURNS_V1, ReturnsConfig
from norn.returns import (
    ErpInputs,
    MonthlyReturns,
    OwnBeta,
    OwnMean,
    Refused,
    ReturnForecast,
    ShrunkMean,
    VasicekBeta,
    capm_forecasts,
    expected_rf,
    expected_rf_by_horizon,
    js_forecasts,
    monthly_returns,
    own_beta,
    own_mean,
    shrunk_means,
    vasicek_betas,
)
from norn.walkforward import Calendar

CFG = RETURNS_V1
ME = date(2024, 6, 28)  # a Friday, June's last weekday
#: F_t(h) and V_i(h) at the four horizons, stated rather than derived, so that each
#: benchmark below is the arithmetic of its own formula.
RF = {21: 0.004, 63: 0.012, 126: 0.024, 252: 0.05}
VAR = {21: 0.0075, 63: 0.0225, 126: 0.045, 252: 0.09}  # 30% a year, flat


def _weekdays(start: date, end: date) -> tuple[date, ...]:
    days = (start + timedelta(days=k) for k in range((end - start).days + 1))
    return tuple(d for d in days if d.weekday() < 5)


def _calendar(start: date = date(2024, 1, 1), end: date = date(2025, 12, 31)) -> Calendar:
    """Weekdays as sessions: every month's last weekday is its month-end."""
    return Calendar(_weekdays(start, end), end)


def _months(values: list[float], last: date = ME) -> MonthlyReturns:
    """Months whose simple excess return is ``values`` (ρ = 0, r = ln(1 + v)); NaN is a
    missing month. The month-ends are placeholders one month apart, ending at ``last``."""
    n = len(values)
    ends = []
    for k in range(n):
        back = n - 1 - k
        y, m = divmod(last.year * 12 + last.month - 1 - back, 12)
        ends.append(ME if back == 0 else date(y, m + 1, 1))
    v = np.array(values, dtype=np.float64)
    r = np.log1p(v)
    rho = np.where(np.isnan(v), np.nan, 0.0)
    reasons = tuple(RealizedRefusal.RETURN_MISSING.value if math.isnan(x) else None for x in values)
    return MonthlyReturns(tuple(ends), r, rho, reasons)


def test_the_configuration_is_the_methodologys() -> None:
    """§7 and Appendix A: four horizons from 21; 60-month windows, 12 months needed; B in
    [0.50, 1.00]; the ERP at three years; fafnir's 91-day, 360-day bill rule; the sd from
    us_vol_v1's GARCH-t. peer_min 5, §6.10's value, confirmed by the owner (2026-12-13)."""
    assert CFG.return_horizons == (21, 63, 126, 252)
    assert (CFG.js_window_months, CFG.beta_window_months, CFG.history_min_months) == (60, 60, 12)
    assert (CFG.js_intensity_min, CFG.js_intensity_max, CFG.peer_min) == (0.50, 1.00, 5)
    assert (CFG.erp_cma_horizon_years, CFG.bill_days, CFG.bill_basis_days) == (3, 91, 360)
    assert CFG.return_sd_source == "sec_vol_garch_t"


@pytest.mark.parametrize("horizons", [(1, 21, 63), (5, 21), (21, 21), (63, 21), ()])
def test_no_horizon_under_21_sessions_and_none_out_of_order(horizons: tuple[int, ...]) -> None:
    """§7.4: below 21 sessions the forecast is zero excess and is not stored."""
    with pytest.raises(ValueError, match="ReturnsConfig"):
        replace(CFG, return_horizons=horizons)


# ---------------------------------------------------------------------------------------
# Monthly returns (§7.1)
# ---------------------------------------------------------------------------------------


def test_monthly_returns_sum_bars_and_rho_and_refuse_partial_months() -> None:
    """Four months of weekdays, Jan to Apr 2024. Every bar's r is 0.001 and ρ 0.0001.

    - January is the calendar's first month: the month before it is not seen.
    - February sums its 21 bars: r = 0.021, ρ = 0.0021; one of them a gap return of
      0.004 across a missing bar (its session has no bar): r = 0.019 + 0.004 = 0.023,
      ρ still over all 21 sessions.
    - March holds a screened return: screened_return.
    - April has a NULL ρ on one session: return_missing.
    - May is not complete in the calendar (it ends 2024-05-15), so it is not listed.
    """
    cal = Calendar(_weekdays(date(2024, 1, 1), date(2024, 5, 15)), date(2024, 5, 15))
    n = len(cal.sessions)
    r = np.full(n, 0.001)
    has_bar = np.ones(n, dtype=bool)
    screened = np.zeros(n, dtype=bool)
    rho = np.full(n, 0.0001)
    feb = [i for i, d in enumerate(cal.sessions) if d.month == 2]
    has_bar[feb[5]] = False
    r[feb[5]] = np.nan
    r[feb[6]] = 0.004  # the gap return across the missing bar, assigned to its end
    mar = [i for i, d in enumerate(cal.sessions) if d.month == 3]
    screened[mar[3]] = True
    r[mar[3]] = np.nan
    apr = [i for i, d in enumerate(cal.sessions) if d.month == 4]
    rho[apr[0]] = np.nan

    got = monthly_returns(cal, r, has_bar, screened, rho)
    assert got.month_end == (
        date(2024, 1, 31),
        date(2024, 2, 29),
        date(2024, 3, 29),
        date(2024, 4, 30),
    )
    assert got.reason == (
        RealizedRefusal.SHORT_HISTORY.value,
        None,
        RealizedRefusal.SCREENED_RETURN.value,
        RealizedRefusal.RETURN_MISSING.value,
    )
    assert len(feb) == 21
    assert got.r[1] == pytest.approx(19 * 0.001 + 0.004, rel=1e-14)
    assert got.rho[1] == pytest.approx(21 * 0.0001, rel=1e-14)
    assert got.excess_log[1] == pytest.approx(0.023 - 0.0021, rel=1e-13)
    assert got.excess_simple[1] == pytest.approx(math.exp(0.023) - math.exp(0.0021), rel=1e-13)
    assert np.isnan(got.r[[0, 2, 3]]).all() and np.isnan(got.excess_simple[[0, 2, 3]]).all()


def test_a_month_without_a_bar_and_the_month_after_it_do_not_count() -> None:
    """A halt through all of March: March has no bar, and April's first return spans
    March too, so April would carry two months' return. Both are missing; May counts."""
    cal = Calendar(_weekdays(date(2024, 1, 1), date(2024, 5, 31)), date(2024, 5, 31))
    n = len(cal.sessions)
    r = np.full(n, 0.001)
    has_bar = np.array([d.month != 3 for d in cal.sessions])
    r[~has_bar] = np.nan
    got = monthly_returns(cal, r, has_bar, np.zeros(n, dtype=bool), np.zeros(n))
    assert got.reason == (
        RealizedRefusal.SHORT_HISTORY.value,  # January: the calendar's first month
        None,
        RealizedRefusal.RETURN_MISSING.value,  # March: no bar
        RealizedRefusal.SHORT_HISTORY.value,  # April: the month before has no bar
        None,
    )


def test_a_first_bars_month_does_not_count_and_the_next_does() -> None:
    """A first bar on 2024-02-14 (no return, r NaN): February is a partial month,
    refused because January has no bar; March, with February's bars before it, counts."""
    cal = Calendar(_weekdays(date(2024, 1, 1), date(2024, 3, 31)), date(2024, 3, 31))
    n = len(cal.sessions)
    first = cal.index(date(2024, 2, 14))
    has_bar = np.arange(n) >= first
    r = np.where(np.arange(n) > first, 0.002, np.nan)
    got = monthly_returns(cal, r, has_bar, np.zeros(n, dtype=bool), np.zeros(n))
    assert got.reason == (
        RealizedRefusal.SHORT_HISTORY.value,
        RealizedRefusal.SHORT_HISTORY.value,  # the first bar's month: none the month before
        None,
    )
    assert got.r[2] == pytest.approx(0.002 * 21, rel=1e-14)


def test_a_window_ends_at_a_month_end_and_nowhere_else() -> None:
    months = _months([0.01] * 3)
    assert months.window(ME, 2) == slice(1, 3)
    with pytest.raises(InputError, match="not a month-end"):
        months.window(ME - timedelta(days=1), 2)


# ---------------------------------------------------------------------------------------
# F_t(h) (§7.1)
# ---------------------------------------------------------------------------------------


def test_expected_rf_from_dtb3_by_hand() -> None:
    """d = 5%: P = 1 − 0.05 · 91/360 = 0.98736111…, ln(1/P) = 0.0127194391 per 91 days;
    over 30 calendar days F = 30 · 0.0127194391/91 = 0.0041932217."""
    assert expected_rf(5.0, ME, ME + timedelta(days=30)) == pytest.approx(
        0.004193221672966017, rel=1e-12
    )
    assert expected_rf(0.0, ME, ME + timedelta(days=30)) == 0.0


def test_expected_rf_by_horizon_counts_calendar_days_to_the_session_t_plus_h() -> None:
    """From 2024-06-28 on weekday sessions, the 21st session after is 2024-07-29 (31
    days) and the 252nd is 2025-06-17 (354 days)."""
    cal = _calendar()
    got = expected_rf_by_horizon(cal, ME, 5.0)
    assert got is not None and set(got) == {21, 63, 126, 252}
    per_day = math.log(1.0 / (1.0 - 0.05 * 91 / 360)) / 91
    assert cal.sessions[cal.index(ME) + 21] == date(2024, 7, 29)
    assert got[21] == pytest.approx(31 * per_day, rel=1e-14)
    assert cal.sessions[cal.index(ME) + 252] == date(2025, 6, 17)
    assert got[252] == pytest.approx(354 * per_day, rel=1e-14)
    assert expected_rf_by_horizon(cal, ME, None) is None


def test_expected_rf_needs_the_calendar_through_the_longest_horizon() -> None:
    cal = _calendar(end=date(2025, 3, 31))
    with pytest.raises(InputError, match="does not show the session"):
        expected_rf_by_horizon(cal, ME, 5.0)


# ---------------------------------------------------------------------------------------
# The James–Stein shrunk mean (§7.2)
# ---------------------------------------------------------------------------------------


def _own(mean: float, s2: float, n: int = 60) -> OwnMean:
    return OwnMean(n, mean, s2 * n, s2, date(2019, 7, 31), ME)


def test_own_mean_by_hand() -> None:
    """Twelve months alternating 2% and 0% excess, with a missing month among them:
    T = 12, m̂ = 1%, σ̂² = 12 · 0.01²/11, s² = σ̂²/12 = 0.0001/11."""
    values = [0.02, 0.0] * 3 + [math.nan] + [0.02, 0.0] * 3
    months = MonthlyReturns(
        _months(values).month_end,
        np.array(values),  # r already excess: ρ = 0
        np.where(np.isnan(values), np.nan, 0.0),
        _months(values).reason,
    )
    got = own_mean(7, months, ME, eligible=True)
    assert isinstance(got, OwnMean)
    assert got.n_months == 12
    assert got.mean == pytest.approx(0.01, rel=1e-14)
    assert got.variance == pytest.approx(12 * 0.0001 / 11, rel=1e-13)
    assert got.sampling_variance == pytest.approx(0.0001 / 11, rel=1e-13)
    assert got.first_month == months.month_end[0]


def test_own_mean_needs_12_valid_months_and_252_sessions() -> None:
    months = _months([0.01] * 11 + [math.nan] * 5)
    short = own_mean(7, months, ME, eligible=True)
    assert isinstance(short, Refused) and short.reason is ReturnRefusal.SHORT_HISTORY
    assert "11 valid months" in short.detail
    young = own_mean(7, _months([0.01] * 20), ME, eligible=False)
    assert isinstance(young, Refused) and young.reason is ReturnRefusal.SHORT_HISTORY


def test_the_window_is_60_calendar_months() -> None:
    """Seventy months: the first ten (at 10%) fall outside the window, the last sixty
    are at 1%."""
    months = _months([0.10] * 10 + [0.01] * 60)
    got = own_mean(
        7,
        MonthlyReturns(
            months.month_end, np.array([0.10] * 10 + [0.01] * 60), np.zeros(70), months.reason
        ),
        ME,
        eligible=True,
    )
    assert isinstance(got, OwnMean) and got.n_months == 60
    assert got.mean == pytest.approx(0.01, rel=1e-14)


def test_shrinkage_clamps_unclamped_and_at_tau2_zero_by_hand() -> None:
    """Bucket 3: own means 0, 0.5, 1, 1.5, 2% a month. m̄ = 1%; Var(m̂) = 2.5·10⁻⁴/4 =
    6.25·10⁻⁵. Member 1 (m̂ 0) has s² = 2.1·10⁻⁴, the others 10⁻⁵: mean s² = 5·10⁻⁵,
    τ² = 1.25·10⁻⁵.

    - Member 5 (2%): B = 10⁻⁵/2.25·10⁻⁵ = 0.444, clamped to 0.50: μ̂ = 1% + 0.5 · 1% = 1.5%.
    - Member 1 (0%): B = 2.1·10⁻⁴/2.225·10⁻⁴ = 0.94382, unclamped: μ̂ = 1% − 0.0561798 ·
      1% = 0.9438202%.
    - Bucket 4, every s² = 10⁻⁴: mean s² exceeds Var(m̂), τ² = 0, B = 1, μ̂ = m̄.
    """
    owns: dict[int, OwnMean | Refused] = {
        1: _own(0.0, 2.1e-4),
        2: _own(0.005, 1e-5),
        3: _own(0.010, 1e-5),
        4: _own(0.015, 1e-5),
        5: _own(0.020, 1e-5),
    }
    owns.update({10 + k: _own(0.005 * (k - 1), 1e-4) for k in range(1, 6)})
    buckets = {**dict.fromkeys(range(1, 6), 3), **dict.fromkeys(range(11, 16), 4)}
    got = shrunk_means(ME, owns, buckets)
    five, one, flat = got[5], got[1], got[15]
    assert isinstance(five, ShrunkMean) and isinstance(one, ShrunkMean)
    assert isinstance(flat, ShrunkMean)
    assert (five.n_peers, five.bucket) == (5, 3)
    assert five.peer_mean == pytest.approx(0.01, rel=1e-14)
    assert five.tau2 == pytest.approx(1.25e-5, rel=1e-10)
    assert (five.intensity, five.mean) == (0.5, pytest.approx(0.015, rel=1e-13))
    assert one.intensity == pytest.approx(210 / 222.5, rel=1e-10)
    assert one.mean == pytest.approx(0.009438202247191012, rel=1e-10)
    assert (flat.tau2, flat.intensity) == (0.0, 1.0)
    assert flat.mean == pytest.approx(0.01, rel=1e-14)


def test_no_bucket_or_a_short_bucket_is_no_peer_and_refusals_pass_through() -> None:
    """An ETF (no bucket) and the members of a bucket of four with a mean are refused
    no_peer; a security whose own mean was refused keeps its refusal."""
    owns: dict[int, OwnMean | Refused] = {k: _own(0.01, 1e-5) for k in range(1, 5)}
    owns[5] = Refused(5, ME, ReturnRefusal.SHORT_HISTORY, "young")
    owns[9] = _own(0.01, 1e-5)  # an ETF
    got = shrunk_means(ME, owns, dict.fromkeys(range(1, 6), 2))
    assert got[5] is owns[5]
    for sid in (1, 9):
        refused = got[sid]
        assert isinstance(refused, Refused) and refused.reason is ReturnRefusal.NO_PEER
    assert "4 peers" in got[1].detail  # type: ignore[union-attr]
    with pytest.raises(ValueError, match="no own mean"):
        shrunk_means(ME, {1: _own(0.01, 1e-5)}, {1: 1, 2: 1})


def test_m_js_by_hand_and_nothing_under_21_sessions() -> None:
    """μ̂ = 1.5% a month: M_JS(h) = F(h) + 0.015 · h·12/252, so 0.004 + 0.015 at 21
    sessions (one month) and 0.05 + 0.18 at 252 (twelve); the sd is √V."""
    shrunk = ShrunkMean(5, ME, _own(0.02, 1e-5), 3, 5, 0.01, 1.25e-5, 0.5, 0.015)
    got = js_forecasts(shrunk, RF, VAR)
    assert [f.horizon for f in got] == [21, 63, 126, 252]
    assert all(isinstance(f, ReturnForecast) and f.method == "js" for f in got)
    f21, f252 = got[0], got[3]
    assert isinstance(f21, ReturnForecast) and isinstance(f252, ReturnForecast)
    assert f21.expected == pytest.approx(0.004 + 0.015, rel=1e-14)
    assert f252.expected == pytest.approx(0.05 + 0.18, rel=1e-14)
    assert f252.excess == pytest.approx(0.18, rel=1e-13)
    assert f252.sd == pytest.approx(0.3, rel=1e-14)


def test_js_refuses_without_a_rate_or_a_variance_and_never_imputes() -> None:
    shrunk = ShrunkMean(5, ME, _own(0.02, 1e-5), 3, 5, 0.01, 1.25e-5, 0.5, 0.015)
    no_rate = js_forecasts(shrunk, None, VAR)
    assert {r.reason for r in no_rate if isinstance(r, Refused)} == {ReturnRefusal.RATE_MISSING}
    assert len(no_rate) == 4
    got = js_forecasts(shrunk, RF, {**VAR, 63: None, 126: 0.0})
    assert [type(f).__name__ for f in got] == [
        "ReturnForecast",
        "Refused",
        "Refused",
        "ReturnForecast",
    ]
    assert all(f.reason is ReturnRefusal.VARIANCE_MISSING for f in got if isinstance(f, Refused))
    refused = js_forecasts(Refused(5, ME, ReturnRefusal.NO_PEER, "an ETF"), RF, VAR)
    assert [(r.horizon, r.reason) for r in refused if isinstance(r, Refused)] == [
        (h, ReturnRefusal.NO_PEER) for h in (21, 63, 126, 252)
    ]


# ---------------------------------------------------------------------------------------
# The CAPM-implied return, with a Vasicek β (§7.3)
# ---------------------------------------------------------------------------------------


def test_own_beta_by_hand() -> None:
    """Twelve months: the market's simple excess x alternates ±4%; the security's is y =
    0.5% + 2x + e, e = (+1%, +1%, −1%, −1%) repeated, which sums to zero and is
    orthogonal to x. So β̂ = 2, SSR = 12 · 0.01², Σ(x − x̄)² = 12 · 0.04², and se² =
    (SSR/10)/Σ(x − x̄)² = 0.01²/(10 · 0.04²) = 1/160. A month missing for the market
    alone is left out of both."""
    x = [0.04, -0.04] * 6
    e = [0.01, 0.01, -0.01, -0.01] * 3
    y = [0.005 + 2 * a + b for a, b in zip(x, e, strict=True)]
    market = _months([math.nan, *x])
    security = _months([0.03, *y])
    got = own_beta(7, security, market, ME, eligible=True)
    assert isinstance(got, OwnBeta)
    assert got.n_months == 12
    assert got.beta == pytest.approx(2.0, rel=1e-12)
    assert got.se2 == pytest.approx(1 / 160, rel=1e-10)
    assert got.first_month == security.month_end[1]


def test_own_beta_refusals() -> None:
    x = [0.04, -0.04] * 6
    flat = own_beta(7, _months(x), _months([0.01] * 12), ME, eligible=True)
    assert isinstance(flat, Refused) and flat.reason is ReturnRefusal.NON_FINITE
    short = own_beta(7, _months(x[:11]), _months(x[:11]), ME, eligible=True)
    assert isinstance(short, Refused) and short.reason is ReturnRefusal.SHORT_HISTORY
    young = own_beta(7, _months(x), _months(x), ME, eligible=False)
    assert isinstance(young, Refused) and young.reason is ReturnRefusal.SHORT_HISTORY
    with pytest.raises(ValueError, match="months differ"):
        own_beta(7, _months(x), _months([0.0, *x]), ME, eligible=True)


def _beta(b: float, se2: float) -> OwnBeta:
    return OwnBeta(60, b, se2, date(2019, 7, 31), ME)


def test_vasicek_by_hand_and_by_cross_section() -> None:
    """Five common stocks with β̂ = 0.5, 0.8, 1.0, 1.2, 1.5: β̄ = 1.0, S² = (0.25 + 0.04
    + 0 + 0.04 + 0.25)/4 = 0.145. The fifth has se² = 0.145, so its weight on β̂ is
    0.145/0.29 = ½ and β = 1.0 + ½ · 0.5 = 1.25. Two ETFs and a fund pool to three, under
    peer_min: no_peer; their β̂ never enters the stocks' prior."""
    owns: dict[int, OwnBeta | Refused] = {
        1: _beta(0.5, 0.05),
        2: _beta(0.8, 0.05),
        3: _beta(1.0, 0.05),
        4: _beta(1.2, 0.05),
        5: _beta(1.5, 0.145),
        6: Refused(6, ME, ReturnRefusal.SHORT_HISTORY, "young"),
        7: _beta(3.0, 0.01),
        8: _beta(3.0, 0.01),
        9: _beta(3.0, 0.01),
    }
    types = {**dict.fromkeys(range(1, 7), "common_stock"), 7: "etf", 8: "etf", 9: "fund"}
    got = vasicek_betas(ME, owns, types)
    five = got[5]
    assert isinstance(five, VasicekBeta)
    assert (five.cross_section, five.n_cross) == ("common_stock", 5)
    assert five.prior_mean == pytest.approx(1.0, rel=1e-14)
    assert five.prior_variance == pytest.approx(0.145, rel=1e-13)
    assert five.weight == pytest.approx(0.5, rel=1e-13)
    assert five.beta == pytest.approx(1.25, rel=1e-13)
    assert got[6] is owns[6]
    etf = got[7]
    assert isinstance(etf, Refused) and etf.reason is ReturnRefusal.NO_PEER
    assert "etf_fund cross-section has 3" in etf.detail
    with pytest.raises(ValueError, match="instrument type"):
        vasicek_betas(ME, {1: _beta(1.0, 0.1)}, {1: "warrant"})


def test_vasicek_with_no_spread_in_the_prior_is_the_prior() -> None:
    owns: dict[int, OwnBeta | Refused] = {k: _beta(1.0, 0.05) for k in range(1, 6)}
    got = vasicek_betas(ME, owns, dict.fromkeys(range(1, 6), "common_stock"))
    assert all(
        isinstance(b, VasicekBeta) and (b.weight, b.beta) == (0.0, 1.0) for b in got.values()
    )


def _vasicek(beta: float) -> VasicekBeta:
    return VasicekBeta(5, ME, _beta(1.5, 0.145), "common_stock", 5, 1.0, 0.145, 0.5, beta)


ERP = ErpInputs(mu_market=0.07, s2_market=0.04, mu_cash=0.03)


def test_erp_by_hand() -> None:
    """ERP_a(252) = exp(0.07 + 0.02) − exp(0.03) = 1.0941743 − 1.0304545 = 0.0637197;
    over 21 sessions exp(0.09/12) − exp(0.03/12) = 0.0050251."""
    assert ERP.erp(252) == pytest.approx(0.06371974975169348, rel=1e-12)
    assert ERP.erp(21) == pytest.approx(0.005025067838738684, rel=1e-12)


def test_m_capm_by_hand() -> None:
    """β = 1.25 at 252 sessions: exp(0.05) + 1.25 · 0.0637197 = 1.0512711 + 0.0796497 =
    1.1309208; its log 0.1230322, less ½V = 0.045: M = 0.0780322. The −½V term is what
    makes it a log expectation (§7.3)."""
    got = capm_forecasts(_vasicek(1.25), RF, VAR, ERP)
    assert [f.horizon for f in got] == [21, 63, 126, 252]
    f252 = got[3]
    assert isinstance(f252, ReturnForecast) and f252.method == "capm"
    assert f252.expected == pytest.approx(0.07803215362497373, rel=1e-12)
    assert f252.excess == pytest.approx(0.07803215362497373 - 0.05, rel=1e-12)
    assert f252.sd == pytest.approx(0.3, rel=1e-14)
    f21 = got[0]
    assert isinstance(f21, ReturnForecast)
    assert f21.expected == pytest.approx(
        math.log(math.exp(0.004) + 1.25 * 0.005025067838738684) - 0.0075 / 2, rel=1e-12
    )


def test_capm_refusals() -> None:
    """A β so negative that exp(F) + β·ERP ≤ 0 is non_finite, never clipped; no ERP,
    no rate or no variance refuse the horizon; a refused β refuses every horizon."""
    deep = capm_forecasts(_vasicek(-20.0), RF, VAR, ERP)
    reasons = [f.reason if isinstance(f, Refused) else None for f in deep]
    assert reasons[3] is ReturnRefusal.NON_FINITE  # 1.0513 − 20 · 0.0637 < 0
    assert reasons[0] is None  # 1.004 − 20 · 0.0050 > 0
    for got, reason in (
        (capm_forecasts(_vasicek(1.0), RF, VAR, None), ReturnRefusal.ERP_MISSING),
        (capm_forecasts(_vasicek(1.0), None, VAR, ERP), ReturnRefusal.RATE_MISSING),
        (capm_forecasts(_vasicek(1.0), RF, {}, ERP), ReturnRefusal.VARIANCE_MISSING),
        (
            capm_forecasts(Refused(5, ME, ReturnRefusal.NO_PEER, "few"), RF, VAR, ERP),
            ReturnRefusal.NO_PEER,
        ),
    ):
        assert len(got) == 4
        assert all(isinstance(f, Refused) and f.reason is reason for f in got)


def test_a_configuration_with_other_horizons_produces_only_those() -> None:
    """The horizons are the configuration's: a version with 63 and 252 alone stores two."""
    cfg = replace(CFG, return_horizons=(63, 252))
    shrunk = ShrunkMean(5, ME, _own(0.02, 1e-5), 3, 5, 0.01, 1.25e-5, 0.5, 0.015)
    assert [f.horizon for f in js_forecasts(shrunk, RF, VAR, cfg)] == [63, 252]
    assert [f.horizon for f in capm_forecasts(_vasicek(1.0), RF, VAR, ERP, cfg)] == [63, 252]


def test_config_type_is_frozen() -> None:
    with pytest.raises(AttributeError):
        CFG.peer_min = 3  # type: ignore[misc]
    assert isinstance(CFG, ReturnsConfig)
