"""Where the golden fixture is, for the tests (test strategy, test 9)."""

from __future__ import annotations

from pathlib import Path

GOLDEN = Path(__file__).resolve().parent / "fixtures" / "golden"
#: What norn.data.FixtureSource serves.
READS_DIR = GOLDEN / "reads"
#: The fixture's first and last sessions with prices.
FIRST_SESSION = "2022-01-03"
LAST_SESSION = "2025-01-31"
