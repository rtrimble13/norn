"""Where the golden fixture is, for the tests (test strategy, test 9)."""

from __future__ import annotations

from dataclasses import replace
from datetime import date
from pathlib import Path

from norn.model import (
    US_CMA_V1_1,
    US_RET_V1_1,
    US_VOL_V1_1,
    AssetClass,
    ModelVersion,
    UsCmaConfig,
    UsRetConfig,
)

GOLDEN = Path(__file__).resolve().parent / "fixtures" / "golden"
#: What norn.data.FixtureSource serves.
READS_DIR = GOLDEN / "reads"
#: The fixture's first and last sessions with prices.
FIRST_SESSION = "2022-01-03"
LAST_SESSION = "2025-01-31"
#: The fixture's origins: 2024 and January 2025.
FIRST_ORIGIN = date(2024, 1, 2)
LAST_ORIGIN = date(2025, 1, 31)
#: The expected outputs ``scripts/make_golden_expected.py`` writes with ``norn compute``.
EXPECTED_DIR = GOLDEN / "expected"


def golden_model() -> ModelVersion:
    """``golden_vol@1``, the fixture's model version: ``us_vol_v1@1``'s configuration and
    series from the fixture's first origin, so the fixture's run is its model's first."""
    config = replace(US_VOL_V1_1.config, forecast_origin_start=FIRST_ORIGIN)
    return replace(US_VOL_V1_1, name="golden_vol", config=config)


#: The fixture's ETF proxies (``tests/test_cma.py``): 1046 an international equity ETF
#: that pays nothing, 1041 an equity ETF with quarterly distributions, 1042 a bond ETF,
#: 1043 an ETF that closes (last bar 2024-09-30, delisting known 2024-10-01), 1045 a fund
#: converted to an ETF and 1044 a fund, which stand in for TIPS and commodities.
GOLDEN_ETFS = (
    AssetClass("intl_developed", "International developed equity", "etf", None, 1046, "INTL"),
    AssetClass("emerging", "Emerging equity", "etf", None, 1041, "PAYS"),
    AssetClass("us_core_bonds", "US core bonds", "etf", None, 1042, "BOND"),
    AssetClass("reits", "US REITs", "etf", None, 1043, "SHUT"),
    AssetClass("tips", "US TIPS", "etf", None, 1045, "CONV"),
    AssetClass("commodities", "Commodities", "etf", None, 1044, "NAVF"),
)
#: The fixture's history: its first prices are of 2022-01-03, a complete month before.
GOLDEN_CMA_HISTORY = date(2022, 3, 1)


def golden_cma_model() -> ModelVersion:
    """``golden_cma@1``, the fixture's CMA model version: ``us_cma_v1@1``'s configuration
    and series on the fixture's history, its first origin and its proxies, with the
    covariance's minimum at 12 months so that the fixture's 34 months make a matrix, and
    a two-year payout window, which the fixture's first origin fills. It holds no
    municipal class, so no municipal CMA: ``tests/test_cma_funds.py`` works that one.
    The long horizons read ``us_vol_v1@1``'s GJR-skew-t, as ``us_cma_v1@1``'s do."""
    base = US_CMA_V1_1.config
    assert isinstance(base, UsCmaConfig)
    classes = replace(base.asset_classes, classes=(*base.asset_classes.classes[:5], *GOLDEN_ETFS))
    weights = (
        ("us_equity", 0.45),
        ("ust_short", 0.05),
        ("ust_intermediate", 0.10),
        ("ust_long", 0.05),
        ("intl_developed", 0.15),
        ("emerging", 0.05),
        ("us_core_bonds", 0.0),
        ("reits", 0.05),
        ("tips", 0.05),
        ("commodities", 0.05),
    )
    config = replace(
        base,
        forecast_origin_start=FIRST_ORIGIN,
        history_start=GOLDEN_CMA_HISTORY,
        asset_classes=classes,
        fund_cma=replace(base.fund_cma, yield_ratio=None, payout_window_months=24),
        covariance=replace(base.covariance, cov_min_months=12),
        reverse_optimization=replace(base.reverse_optimization, ro_reference_weights=weights),
    )
    return replace(US_CMA_V1_1, name="golden_cma", config=config)


def golden_ret_model() -> ModelVersion:
    """``golden_ret@1``, the fixture's return model version: ``us_ret_v1@1``'s
    configuration and series on the fixture's history and first origin, reading the runs
    of ``golden_vol@1`` and ``golden_cma@1``. Its windows hold the fixture's months, 23 at
    the first origin and 35 at the last."""
    base = US_RET_V1_1.config
    assert isinstance(base, UsRetConfig)
    config = replace(
        base,
        forecast_origin_start=FIRST_ORIGIN,
        history_start=GOLDEN_CMA_HISTORY,
        variance_model="golden_vol@1",
        cma_model="golden_cma@1",
    )
    return replace(US_RET_V1_1, name="golden_ret", config=config)


def golden_inputs() -> dict[str, ModelVersion]:
    """The versions ``golden_ret@1`` names, as ``--input-model-file`` gives them."""
    return {m.spec: m for m in (golden_model(), golden_cma_model())}
