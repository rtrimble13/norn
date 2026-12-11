"""Where the golden fixture is, for the tests (test strategy, test 9)."""

from __future__ import annotations

from dataclasses import replace
from datetime import date
from pathlib import Path

from norn.model import US_VOL_V1_1, ModelVersion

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
