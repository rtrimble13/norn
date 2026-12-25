"""The CMAs' figures, forms and bands (A5-3, norn#21; methodology §2.7, §8.2-§8.6).

What could silently give a wrong number: a duration or a roll-down off by a convention,
cash's reversion weighted the wrong way, a rate summed where its log belongs, the
arithmetic form approximated, a band from the wrong quantile, and an assumption that
changes an output without changing the model's hash.
"""

from __future__ import annotations

import dataclasses
import math
from datetime import date
from typing import Any

import pytest

from norn.artifacts.registry import config_hash
from norn.cma import (
    Curve,
    EquityBlocks,
    arithmetic,
    assumption_band,
    cash_cma,
    cash_rate,
    continuous_yield,
    equity_cma,
    geometric,
    modified_duration,
    outcome_bands,
    treasury_cma,
    valuation_term,
)
from norn.errors import CmaRefusal, InputError
from norn.model import (
    CMA_V1,
    FUND_CMA_V1,
    US_CMA_CONFIG_V1,
    PayoutGrowthCma,
    UsCmaConfig,
    YieldRatioCma,
    cma_config_to_dict,
)

T = date(2024, 6, 28)


def curve(*points: tuple[int, float]) -> Curve:
    """A curve as known at T from (tenor in months, decimal yield)."""
    return Curve(T, T, tuple(sorted(points)))


def par_bond_price(coupon: float, y: float, years: int) -> float:
    """A semiannual bond's price per unit face, by summing its cash flows."""
    v = 1.0 / (1.0 + y / 2.0)
    n = 2 * years
    return sum(coupon / 2.0 * v**j for j in range(1, n + 1)) + v**n


# -- Treasuries ---------------------------------------------------------------------------


@pytest.mark.parametrize(("y", "m"), [(0.045, 2), (0.031, 5), (0.052, 20), (-0.002, 5)])
def test_the_modified_duration_is_the_par_bonds_by_its_cash_flows(y: float, m: int) -> None:
    h = 1e-6
    slope = (par_bond_price(y, y + h, m) - par_bond_price(y, y - h, m)) / (2 * h)
    assert modified_duration(y, m) == pytest.approx(-slope / par_bond_price(y, y, m), rel=1e-7)


def test_the_duration_at_a_zero_yield_is_the_maturity_and_continuous() -> None:
    assert modified_duration(0.0, 5) == 5.0
    assert modified_duration(1e-9, 5) == pytest.approx(5.0, rel=1e-8)


def test_a_flat_curve_has_no_rolldown_and_every_horizon_is_the_yield() -> None:
    figures = treasury_cma("ust_mid", 5, curve((12, 0.04), (120, 0.04)))
    assert figures is not None
    assert [f.years for f in figures] == [3, 5, 10]
    for f in figures:
        parts = dict(f.components)
        assert parts["rolldown"] == 0.0
        assert f.mu == continuous_yield(0.04) == pytest.approx(2 * math.log(1.02), rel=1e-15)
        assert dict(f.beside)["yield_only"] == f.mu
        assert f.method == "yield_rolldown" and "approximation" in f.label


def test_an_upward_curve_adds_the_duration_times_the_years_slope() -> None:
    # y_5 = 0.040 at 60 months; y_4 = 0.034 at 48 months, linear between 36 and 60.
    c = curve((36, 0.031), (60, 0.040), (120, 0.045))
    figures = treasury_cma("ust_mid", 5, c)
    assert figures is not None
    y5, y4 = 0.040, 0.031 + (0.040 - 0.031) * 12 / 24
    d = (1 / y5) * (1 - (1 + y5 / 2) ** -10)
    assert figures[0].mu == pytest.approx(2 * math.log(1 + y5 / 2) + d * (y5 - y4), rel=1e-14)
    assert dict(figures[0].components)["rolldown"] > 0


def test_a_bucket_the_curve_cannot_reach_is_none() -> None:
    assert treasury_cma("ust_long", 20, curve((12, 0.04), (120, 0.045))) is None
    assert treasury_cma("ust_short", 2, curve((24, 0.04), (60, 0.045))) is None  # no y_1


# -- Cash ---------------------------------------------------------------------------------


def test_the_cash_rate_is_the_bills_log_return_over_a_year_of_days() -> None:
    price = 1 - 0.05 * 91 / 360
    assert cash_rate(5.0) == pytest.approx(math.log(1 / price) * 365 / 91, rel=1e-15)
    with pytest.raises(InputError):
        cash_rate(500.0)


def test_cash_reverts_from_its_rate_to_the_long_run_log_rate() -> None:
    figures = cash_cma(5.0, curve((36, 0.041), (120, 0.043)))
    r0, r_lr = cash_rate(5.0), math.log(1.03)
    for f, y in zip(figures, (3, 5, 10), strict=True):
        w = (2.0 / y) * (1 - math.exp(-y / 2.0))
        assert f.mu == pytest.approx(r_lr + (r0 - r_lr) * w, rel=1e-15)
        assert dict(f.assumptions) == {"cash_long_run": 0.030, "cash_tau_years": 2.0}
    # Above the long-run level, the path falls toward it as the horizon lengthens.
    assert figures[0].mu > figures[1].mu > figures[2].mu > r_lr
    assert dict(figures[0].beside) == {"dgs_3y_cc": continuous_yield(0.041)}
    assert dict(figures[1].beside) == {"dgs_5y_cc": continuous_yield(0.041 + 0.002 * 24 / 84)}


def test_cash_at_its_long_run_level_stays_there() -> None:
    config = dataclasses.replace(CMA_V1, cma_cash_long_run=math.exp(cash_rate(3.0)) - 1)
    for f in cash_cma(3.0, None, config):
        assert f.mu == pytest.approx(cash_rate(3.0), rel=1e-14)
        assert f.beside == ()


# -- US equity ----------------------------------------------------------------------------

BLOCKS = EquityBlocks(dividend_yield=0.015, net_buyback_yield=0.012, ey10=0.035, ey_star=0.05)


def test_equity_sums_the_blocks_logs_and_states_its_assumptions() -> None:
    result = equity_cma(BLOCKS)
    base = math.log(1.015) - math.log(1 - 0.012) + math.log(1.02) + math.log(1.025)
    for f in result.ex_valuation:
        assert f.mu == pytest.approx(base, rel=1e-15)
        assert dict(f.assumptions) == {"inflation": 0.025, "real_growth": 0.020}
        assert f.variant == "ex_valuation"
    for f, y in zip(result.full, (3, 5, 10), strict=True):
        v = min(1.0, y / 10) / y * math.log(0.035 / 0.05)
        assert f.mu == pytest.approx(base + v, rel=1e-14)
        assert dict(f.components)["valuation"] == v < 0  # expensive: EY10 below EY*
    assert result.refused is None


def test_the_valuation_term_reverts_fully_over_the_reversion_years() -> None:
    # For Y ≥ T_rev the whole gap closes, spread over Y years; below, the share Y/T_rev.
    assert valuation_term(0.04, 0.05, 10) == pytest.approx(math.log(0.8) / 10, rel=1e-15)
    assert valuation_term(0.04, 0.05, 20) == pytest.approx(math.log(0.8) / 20, rel=1e-15)
    assert valuation_term(0.04, 0.05, 5) == pytest.approx(0.5 * math.log(0.8) / 5, rel=1e-15)
    assert valuation_term(0.05, 0.05, 3) == 0.0


def test_without_the_valuation_history_only_the_ex_valuation_total_is_made() -> None:
    result = equity_cma(dataclasses.replace(BLOCKS, ey_star=None))
    assert result.full == ()
    assert result.refused is CmaRefusal.VALUATION_HISTORY_SHORT
    assert len(result.ex_valuation) == 3


@pytest.mark.parametrize(
    "bad",
    [
        {"dividend_yield": math.nan},
        {"net_buyback_yield": 1.0},
        {"ey10": 0.0},
        {"ey_star": -0.01},
    ],
)
def test_blocks_that_are_not_yields_are_refused(bad: dict[str, float]) -> None:
    with pytest.raises(InputError):
        dataclasses.replace(BLOCKS, **bad)


# -- Forms and bands ----------------------------------------------------------------------


def test_the_forms_are_exact_not_the_approximation() -> None:
    mu, s2 = 0.06, 0.16**2
    assert geometric(mu) == pytest.approx(math.exp(0.06) - 1, rel=1e-15)
    assert arithmetic(mu, s2) == pytest.approx(math.exp(0.06 + s2 / 2) - 1, rel=1e-15)
    assert abs(arithmetic(mu, s2) - (geometric(mu) + s2 / 2)) > 1e-4
    with pytest.raises(InputError):
        arithmetic(mu, -1e-6)


def test_outcome_bands_are_lognormal_quantiles_of_the_annualized_return() -> None:
    mu, s2 = 0.05, 0.18**2
    z = {0.05: -1.6448536269514722, 0.25: -0.6744897501960817}
    for years in (3, 10):
        bands = dict(outcome_bands(mu, s2, years))
        sd = 0.18 / math.sqrt(years)
        for p, zp in z.items():
            assert bands[p] == pytest.approx(math.exp(mu + zp * sd) - 1, rel=1e-12)
            assert bands[1 - p] == pytest.approx(math.exp(mu - zp * sd) - 1, rel=1e-12)
        assert bands[0.25] < geometric(mu) < bands[0.75]
    wide, narrow = dict(outcome_bands(mu, s2, 3)), dict(outcome_bands(mu, s2, 10))
    assert wide[0.05] < narrow[0.05] and narrow[0.95] < wide[0.95]


def test_the_median_outcome_is_the_geometric_form() -> None:
    config = dataclasses.replace(CMA_V1, cma_band_probs=(0.5,))
    assert outcome_bands(0.07, 0.04, 5, config) == ((0.5, geometric(0.07)),)


def test_the_assumption_band_moves_pi_and_g_and_the_valuation_term() -> None:
    for years in (3, 10):
        band = assumption_band(BLOCKS, years)
        v = valuation_term(0.035, 0.05, years)
        dy, nby = math.log(1.015), -math.log(1 - 0.012)
        low = dy + nby + math.log(1.01) + math.log(1.015) + v
        high = dy + nby + math.log(1.03) + math.log(1.035)
        assert band.low == pytest.approx(math.expm1(low), rel=1e-14)
        assert band.high == pytest.approx(math.expm1(high), rel=1e-14)
        assert band.low_setting[2] == "full" and band.high_setting[2] == "none"
        assert band.low_setting[:2] == pytest.approx((0.015, 0.010))
        assert band.high_setting[:2] == pytest.approx((0.035, 0.030))
        result = equity_cma(BLOCKS)
        for f in (*result.full, *result.ex_valuation):
            if f.years == years:
                assert band.low < geometric(f.mu) < band.high
        assert band.valuation_refused is None


def test_without_valuation_the_assumption_band_says_so() -> None:
    band = assumption_band(dataclasses.replace(BLOCKS, ey10=None), 5)
    assert band.low_setting[2] == band.high_setting[2] == "none"
    assert band.valuation_refused is CmaRefusal.VALUATION_HISTORY_SHORT


# -- The configuration and its hash -------------------------------------------------------


def document(config: UsCmaConfig) -> dict[str, object]:
    return {
        "name": "us_cma_v1",
        "model_family": "cma",
        "start_date": "2001-01-31",
        "config": cma_config_to_dict(config),
        "series": [],
    }


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("cma_inflation", 0.026),
        ("cma_real_growth", 0.015),
        ("cma_cash_long_run", 0.0275),
        ("cma_cash_tau_years", 3.0),
        ("cma_assumption_band", 0.005),
        ("cma_band_probs", (0.10, 0.90)),
        ("ey_reversion_years", 15),
        ("cma_horizons", (3, 5, 10, 20)),
    ],
)
def test_changing_an_assumption_changes_the_model_hash(field: str, value: object) -> None:
    changed = dataclasses.replace(
        US_CMA_CONFIG_V1, cma=dataclasses.replace(CMA_V1, **{field: value})
    )
    assert config_hash(document(changed)) != config_hash(document(US_CMA_CONFIG_V1))


@pytest.mark.parametrize(
    "changed",
    [
        {"payout_growth": (PayoutGrowthCma("intl_developed", 0.02),)},
        {"payout_window_months": 60},
        {"yield_ratio": YieldRatioCma("municipal", 7, 0.80)},
        {"cash_excess": None},
    ],
)
def test_changing_an_etf_class_assumption_changes_the_model_hash(changed: dict[str, Any]) -> None:
    fund = dataclasses.replace(FUND_CMA_V1, **changed)
    config = dataclasses.replace(US_CMA_CONFIG_V1, fund_cma=fund)
    assert config_hash(document(config)) != config_hash(document(US_CMA_CONFIG_V1))


def test_the_same_configuration_hashes_the_same_and_holds_every_section() -> None:
    copy = UsCmaConfig(
        forecast_origin_start=US_CMA_CONFIG_V1.forecast_origin_start,
        history_start=US_CMA_CONFIG_V1.history_start,
        cma=dataclasses.replace(CMA_V1),
        fund_cma=dataclasses.replace(FUND_CMA_V1),
        asset_classes=US_CMA_CONFIG_V1.asset_classes,
        covariance=US_CMA_CONFIG_V1.covariance,
        long_volatility=US_CMA_CONFIG_V1.long_volatility,
        reverse_optimization=US_CMA_CONFIG_V1.reverse_optimization,
    )
    assert config_hash(document(copy)) == config_hash(document(US_CMA_CONFIG_V1))
    plain = cma_config_to_dict(US_CMA_CONFIG_V1)
    assert set(plain) == {
        "forecast_origin_start", "history_start", "cma", "fund_cma", "asset_classes",
        "covariance", "long_volatility", "reverse_optimization",
    }  # fmt: skip
    assert plain["cma"]["cma_inflation"] == 0.025


@pytest.mark.parametrize(
    "bad",
    [
        {"cma_horizons": (5, 3)},
        {"cma_inflation": -1.0},
        {"cma_cash_tau_years": 0.0},
        {"cma_band_probs": (0.0, 0.5)},
        {"cma_assumption_band": 1.0},
        {"ey_window_months": 0},
    ],
)
def test_a_configuration_that_cannot_hold_is_refused(bad: dict[str, object]) -> None:
    with pytest.raises(ValueError, match="CmaConfig"):
        dataclasses.replace(CMA_V1, **bad)
