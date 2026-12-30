"""The data layer (A4-1): every read, its contract, its lineage, and what is refused.

``FixtureSource`` is tested on the golden fixture; ``DukSource`` against fake
``duk`` and ``fafnir`` modules put in ``sys.modules`` (duk is installed on the host
only), so what is tested is norn's side of the boundary: the version gate, the
contract check, the refusals, and that duk's lineage blocks are passed through.
"""

from __future__ import annotations

import inspect
import sys
import types
from datetime import date
from typing import Any

import pyarrow as pa
import pyarrow.compute as pc
import pytest

from golden import READS_DIR
from norn import data
from norn.data import (
    CONTRACT,
    MARKET_CAP_COLUMNS,
    READS,
    DukSource,
    FixtureSource,
    Source,
    check_contract,
)
from norn.errors import ExitCode, InputError, ReadGated
from norn.model import AGGREGATES_V1, AggregatesConfig

SECTORS = AggregatesConfig(sectors=True)
LINEAGE_KEYS = {"read", "relations", "sources", "read_at", "fafnir_version", "args"}


@pytest.fixture(scope="module")
def source() -> FixtureSource:
    return FixtureSource(READS_DIR)


#: The fixture's version of fu's model.
FU = "fu_golden@1"


def _call(src: Any, name: str) -> data.Read:
    """Each read with arguments that cover the fixture."""
    lo, hi = date(2022, 1, 3), date(2025, 1, 31)
    method = getattr(src, name)
    if name == "treasury_curve":
        return method(lo, hi, as_of=hi)  # type: ignore[no-any-return]
    if name == "yields":
        return method(["DFII5", "HQMCB7YR"], lo, hi, as_of=hi)  # type: ignore[no-any-return]
    if name == "statements":
        return method(["shares_outstanding"], lo, hi)  # type: ignore[no-any-return]
    if name == "delisting_returns":
        return method([1005, 1006], lo, hi)  # type: ignore[no-any-return]
    if name == "factor_models":
        return method()  # type: ignore[no-any-return]
    if name == "factor_risk":
        return method([1001, 1005], lo, hi, FU)  # type: ignore[no-any-return]
    if name in ("factor_exposures", "factor_covariance"):
        return method(date(2024, 7, 1), FU)  # type: ignore[no-any-return]
    if name == "classification":
        return method(SECTORS)  # type: ignore[no-any-return]
    return method(lo, hi)  # type: ignore[no-any-return]


def test_the_registry_names_every_read_once_and_every_source_serves_it() -> None:
    """A read added to a Source without READS (or the reverse) fails here, so the
    leakage test, which enumerates READS, cannot miss an input path."""
    names = [r.name for r in READS]
    assert len(names) == len(set(names))
    protocol = {
        n for n, _ in inspect.getmembers(Source, inspect.isfunction) if not n.startswith("_")
    }
    assert protocol == set(names)
    for cls in (DukSource, FixtureSource):
        public = {
            n
            for n, _ in inspect.getmembers(cls, inspect.isfunction)
            if not n.startswith("_") and n not in ("table", "replace")
        }
        assert public == set(names), cls
    for spec in READS:
        assert spec.name in CONTRACT
        if spec.name != "factor_covariance":  # one session's matrix: its block dates it
            assert set(spec.dated_by) <= set(CONTRACT[spec.name]), spec.name


@pytest.mark.parametrize("name", [r.name for r in READS])
def test_every_fixture_read_meets_its_contract_and_carries_lineage(
    source: FixtureSource, name: str
) -> None:
    read = _call(source, name)
    check_contract(name, read.table)
    assert read.table.num_rows > 0, name
    assert set(read.lineage) >= LINEAGE_KEYS, name
    spec = next(r for r in READS if r.name == name)
    assert read.lineage["read"] == spec.duk_read


def test_check_contract_refuses_a_missing_or_retyped_column(source: FixtureSource) -> None:
    prices = source.table("prices")
    with pytest.raises(InputError, match="missing column total_return") as missing:
        check_contract("prices", prices.drop_columns(["total_return"]))
    assert missing.value.exit_code == ExitCode.INPUT
    retyped = prices.set_column(
        prices.column_names.index("sessions_spanned"),
        "sessions_spanned",
        pc.cast(prices["sessions_spanned"], pa.int64()),
    )
    with pytest.raises(InputError, match="sessions_spanned is int64, expected int32"):
        check_contract("prices", retyped)


def test_prices_and_bars_are_filtered_by_date_and_security(source: FixtureSource) -> None:
    lo, hi = date(2024, 6, 3), date(2024, 6, 28)
    for name in ("prices", "bars"):
        t = getattr(source, name)(lo, hi, [1005, 1001]).table
        assert set(t["security_id"].to_pylist()) == {1001, 1005}
        days = t["trade_date"].to_pylist()
        assert min(days) >= lo and max(days) <= hi
        # 1005's last bar is 2024-06-14: it has nothing after, and is not padded
        last = max(d for s, d in zip(t["security_id"].to_pylist(), days, strict=True) if s == 1005)
        assert last == date(2024, 6, 14)


def test_a_sub_range_keeps_the_return_from_before_it(source: FixtureSource) -> None:
    """The first bar of a range still carries its return from the bar before the
    range, as panel_prices does: a read never invents a first bar."""
    t = source.prices(date(2024, 4, 12), date(2024, 4, 12), [1012]).table.to_pylist()
    assert t[0]["prev_trade_date"] == date(2024, 4, 8) and t[0]["sessions_spanned"] == 4
    assert t[0]["total_return"] is not None


def test_the_universe_read_covers_securities_with_a_bar_in_the_range(
    source: FixtureSource,
) -> None:
    t = source.universe(date(2024, 10, 1), date(2024, 12, 31)).table
    ids = set(t["security_id"].to_pylist())
    assert 1005 not in ids and 1006 not in ids and 1043 not in ids  # gone before
    assert 1011 in ids


def test_attribute_snapshots_are_the_rows_in_force_on_the_start_and_the_changes_after(
    source: FixtureSource,
) -> None:
    rows = source.attribute_snapshots(date(2024, 8, 1), date(2024, 12, 31), [1045]).table
    got = [(r["snapshot_date"], r["is_fund"], r["is_etf"]) for r in rows.to_pylist()]
    # the row recorded 2024-07-01 is in force on 2024-08-01 and dated then
    assert got == [(date(2024, 8, 1), True, False), (date(2024, 9, 16), False, True)]
    before = source.attribute_snapshots(date(2024, 1, 2), date(2024, 6, 28), [1045]).table
    assert before.num_rows == 0  # nothing is inferred before the first snapshot


def test_the_curve_as_of_a_date_takes_the_vintage_known_then(source: FixtureSource) -> None:
    day = date(2024, 5, 15)

    def ten_year(as_of: date) -> list[float]:
        t = source.treasury_curve(day, day, as_of=as_of).table
        return [r["value"] for r in t.to_pylist() if r["series_code"] == "DGS10"]

    first, revised = ten_year(date(2024, 5, 17)), ten_year(date(2024, 5, 20))
    assert len(first) == 1 and len(revised) == 1
    assert revised[0] == pytest.approx(first[0] + 0.03)
    assert source.treasury_curve(day, day, as_of=day).table.num_rows == 0  # published next day


def test_a_yield_is_served_by_every_vintage_available_before_the_date(
    source: FixtureSource,
) -> None:
    day = date(2024, 5, 28)

    def seven_year(as_of: date) -> list[float]:
        return list(source.yields(["DFII7"], day, day, as_of=as_of).table["value"].to_pylist())

    assert seven_year(date(2024, 5, 29)) == []  # available on the 29th, not before it
    first, both = seven_year(date(2024, 5, 30)), seven_year(date(2024, 5, 31))
    assert len(first) == 1 and both[0] == first[0]
    assert both[1] == pytest.approx(first[0] + 0.05)
    with pytest.raises(InputError, match="no series"):
        source.yields(["DFII7", "NOPE"], day, day, as_of=day)


def test_statements_never_return_a_version_known_only_after_the_range(
    source: FixtureSource,
) -> None:
    t = source.statements(["shares_outstanding"], date(2023, 9, 1), date(2023, 11, 19), [1001])
    versions = {(r["fiscal_date"], r["version_no"]) for r in t.table.to_pylist()}
    assert (date(2023, 6, 30), 1) in versions and (date(2023, 6, 30), 2) not in versions
    later = source.statements(["shares_outstanding"], date(2023, 11, 20), date(2023, 12, 1), [1001])
    versions = {(r["fiscal_date"], r["version_no"]) for r in later.table.to_pylist()}
    assert (date(2023, 6, 30), 2) in versions and (date(2023, 6, 30), 1) not in versions
    split = source.statements(["shares_outstanding"], date(2023, 1, 3), date(2023, 12, 29), [1003])
    assert split.extras["splits"].to_pylist() == [
        {"security_id": 1003, "ex_date": date(2023, 6, 15), "split_ratio": 2.0}
    ]


def test_dq_flags_are_error_level_open_or_resolved(source: FixtureSource) -> None:
    t = source.dq_flags(date(2024, 1, 2), date(2024, 12, 31)).table
    assert set(t["severity"].to_pylist()) == {"error"}  # 1012's warn-level gap is not one
    by_security = sorted(set(t["security_id"].to_pylist()))
    assert by_security == [1007, 1008, 1014]
    resolved = [r for r in t.to_pylist() if r["resolved_at"] is not None]
    assert [r["security_id"] for r in resolved] == [1008, 1014]


def test_delisting_returns_are_fus_imputed_rows_only(source: FixtureSource) -> None:
    read = source.delisting_returns([1005, 1006], date(2024, 1, 2), date(2025, 1, 31))
    assert read.table.select(["security_id", "date", "total_return"]).to_pylist() == [
        {"security_id": 1005, "date": date(2024, 6, 17), "total_return": -0.55}
    ]  # 1006 (merger) has none: its target is pending until fu's return is loaded
    with pytest.raises(InputError, match="name the delisted securities"):
        source.delisting_returns(None, date(2024, 1, 2), date(2025, 1, 31))  # type: ignore[arg-type]


def test_fus_covariance_is_the_latest_on_or_before_the_day(source: FixtureSource) -> None:
    read = source.factor_covariance(date(2025, 1, 31), FU)  # fu's last run is 01-30's
    assert read.lineage["as_of"] == "2025-01-30"
    codes = [r["factor_code"] for r in source.factor_models().table.to_pylist()]
    assert read.table["factor"].to_pylist() == codes
    assert read.table.column_names == ["factor", *codes]
    none = source.factor_covariance(date(2024, 5, 31), FU)
    assert none.table.num_rows == 0 and none.lineage["as_of"] is None


def test_classification_is_read_only_behind_the_sectors_gate(source: FixtureSource) -> None:
    with pytest.raises(ReadGated, match="fafnir ADR 0028") as refused:
        source.classification(AGGREGATES_V1)
    assert refused.value.exit_code == ExitCode.INPUT
    assert source.classification(SECTORS).table.num_rows > 0


def test_a_range_that_ends_before_it_starts_is_refused(source: FixtureSource) -> None:
    with pytest.raises(InputError, match="precedes"):
        source.prices(date(2024, 2, 1), date(2024, 1, 31))


# --------------------------------------------------------------------------- DukSource


class _Panel:
    def __init__(self, table: pa.Table, lineage: dict[str, Any], extras: Any = None) -> None:
        self.table, self.lineage, self.extras = table, lineage, dict(extras or {})


class DataSourceError(Exception):
    """Stands in for duk.datasource.base.DataSourceError (matched by name)."""


def _lineage(read: str) -> dict[str, Any]:
    return {
        "read": read,
        "relations": ["mart.x"],
        "sources": [{"relation": "core.x", "max_ingestion_run_id": 7, "latest_loaded_at": None}],
        "read_at": "2025-01-31T23:00:00+00:00",
        "fafnir_version": "3.28.0",
        "args": {},
    }


@pytest.fixture
def fake_duk(monkeypatch: pytest.MonkeyPatch, source: FixtureSource) -> dict[str, types.ModuleType]:
    """fafnir 3.92.0's duk, answering from the fixture. Each panel records the keyword
    arguments of its last call in ``calls``."""
    fafnir = types.ModuleType("fafnir")
    fafnir.__version__ = "3.92.0"  # type: ignore[attr-defined]
    duk = types.ModuleType("duk")
    datasource = types.ModuleType("duk.datasource")
    panels = types.ModuleType("duk.datasource.panels")
    db = types.ModuleType("duk.datasource.db")
    factors = types.ModuleType("duk.datasource.factors")
    macro = types.ModuleType("duk.datasource.macro")

    calls: dict[str, dict[str, Any]] = {}

    def panel(name: str, read: str) -> Any:
        def fn(*, dsn: str, **kwargs: Any) -> _Panel:
            assert dsn == "postgresql:///fafnir"
            calls[read] = kwargs
            table = source.table(name)
            if kwargs.get("security_ids") is not None:
                ids = pa.array(kwargs["security_ids"], pa.int64())
                table = table.filter(pc.is_in(table["security_id"], value_set=ids))
            extras = {"splits": source.table("splits")} if name == "statements" else None
            return _Panel(table, _lineage(read), extras)

        return fn

    for name, spec in ((r.name, r) for r in READS):
        where = factors if spec.duk_read.startswith("factor_") else panels
        where = macro if spec.name == "yields" else where
        setattr(where, spec.duk_read, panel(name, spec.duk_read))

    def factor_specific(*, dsn: str, security_ids: list[int], **kwargs: Any) -> _Panel:
        whole = source.table("delisting_returns")
        return _Panel(whole, {"read": "factor_specific", "run_ids": ["x"], "args": kwargs})

    factors.factor_specific = factor_specific  # type: ignore[attr-defined]
    datasource.panels, datasource.db, datasource.factors = panels, db, factors  # type: ignore[attr-defined]
    datasource.macro = macro  # type: ignore[attr-defined]
    duk.datasource = datasource  # type: ignore[attr-defined]
    modules = {
        "fafnir": fafnir,
        "duk": duk,
        "duk.datasource": datasource,
        "duk.datasource.panels": panels,
        "duk.datasource.db": db,
        "duk.datasource.factors": factors,
        "duk.datasource.macro": macro,
    }
    for key, module in modules.items():
        monkeypatch.setitem(sys.modules, key, module)
    panels.calls = calls  # type: ignore[attr-defined]
    return modules


DSN = "postgresql:///fafnir"


def test_duk_source_refuses_a_fafnir_without_the_price_read_of_no_market_cap(
    fake_duk: dict[str, types.ModuleType],
) -> None:
    fake_duk["fafnir"].__version__ = "3.91.1"  # type: ignore[attr-defined]
    with pytest.raises(InputError, match=r"fafnir 3\.91\.1 lacks reads.*3\.92\.0") as refused:
        DukSource(DSN)
    assert refused.value.exit_code == ExitCode.INPUT
    fake_duk["fafnir"].__version__ = "3.92.0"  # type: ignore[attr-defined]
    DukSource(DSN)


def test_duk_source_refuses_without_duk(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(sys.modules, "fafnir", None)
    with pytest.raises(InputError, match="duk is not installed"):
        DukSource(DSN)


def test_duk_source_passes_duk_lineage_through_and_checks_the_contract(
    fake_duk: dict[str, types.ModuleType],
) -> None:
    src = DukSource(DSN)
    read = src.prices(date(2024, 1, 2), date(2024, 1, 31), [1001])
    assert read.lineage == _lineage("panel_prices")
    assert set(read.table["security_id"].to_pylist()) == {1001}

    def broken(**kwargs: Any) -> _Panel:
        return _Panel(pa.table({"security_id": pa.array([1], pa.int64())}), _lineage("panel_bars"))

    fake_duk["duk.datasource.panels"].panel_bars = broken  # type: ignore[attr-defined]
    with pytest.raises(InputError, match="the bars read does not match norn's contract"):
        src.bars(date(2024, 1, 2), date(2024, 1, 31))


def test_prices_without_the_market_cap(
    fake_duk: dict[str, types.ModuleType], source: FixtureSource
) -> None:
    """``market_cap=False`` asks duk for it, and a default read does not name it. The
    table may then lack the market cap's columns and no other; from a fixture it does
    lack them, so a path that needs one fails in the tests (norn#110)."""
    lo, hi = date(2024, 1, 2), date(2024, 1, 31)
    src = DukSource(DSN)
    panels = fake_duk["duk.datasource.panels"]
    src.prices(lo, hi, [1001])
    asked = {"start_date": lo, "end_date": hi, "security_ids": [1001]}
    assert panels.calls["panel_prices"] == asked  # type: ignore[attr-defined]
    src.prices(lo, hi, [1001], market_cap=False)
    assert panels.calls["panel_prices"] == {  # type: ignore[attr-defined]
        **asked,
        "market_cap": False,
    }
    whole = source.prices(lo, hi, [1001])
    slim = source.prices(lo, hi, [1001], market_cap=False)
    gone = set(whole.table.column_names) - set(slim.table.column_names)
    assert {"market_cap", "mcap_known_from", "volume_factor"} <= gone <= MARKET_CAP_COLUMNS
    assert slim.table.equals(whole.table.select(slim.table.column_names))
    assert slim.lineage["args"]["market_cap"] is False
    assert "market_cap" not in whole.lineage["args"]

    def answer(table: pa.Table) -> Any:
        return lambda **kwargs: _Panel(table, _lineage("panel_prices"))

    panels.panel_prices = answer(slim.table)  # type: ignore[attr-defined]
    assert src.prices(lo, hi, market_cap=False).table.equals(slim.table)
    with pytest.raises(InputError, match="missing column market_cap"):
        src.prices(lo, hi)
    panels.panel_prices = answer(slim.table.drop_columns(["total_return"]))  # type: ignore[attr-defined]
    with pytest.raises(InputError, match="missing column total_return"):
        src.prices(lo, hi, market_cap=False)


def test_duk_refusals_become_input_errors(fake_duk: dict[str, types.ModuleType]) -> None:
    def refuse(**kwargs: Any) -> _Panel:
        raise DataSourceError("end date precedes start date")

    fake_duk["duk.datasource.panels"].panel_rates = refuse  # type: ignore[attr-defined]
    with pytest.raises(InputError, match="duk refused the rates read") as refused:
        DukSource(DSN).rates(date(2024, 1, 2), date(2024, 1, 31))
    assert refused.value.exit_code == ExitCode.INPUT


def test_duk_source_reads_the_dq_flags_the_curve_and_the_calendar_through_duk(
    fake_duk: dict[str, types.ModuleType],
) -> None:
    """The three reads fafnir added for norn (fafnir#395, #396): each passes its
    arguments to duk's panel and carries duk's own lineage block, never one norn
    made up. The DQ read keeps error level, the curve is read as of the date asked,
    and the calendar is NYSE's."""
    src = DukSource(DSN)
    calls = fake_duk["duk.datasource.panels"].calls  # type: ignore[attr-defined]
    lo, hi = date(2024, 1, 2), date(2024, 1, 31)
    flags = src.dq_flags(lo, hi, [1002, 1001])
    assert calls["panel_dq_flags"] == {
        "start_date": lo,
        "end_date": hi,
        "security_ids": [1001, 1002],
        "min_severity": "error",
    }
    assert flags.lineage == _lineage("panel_dq_flags")
    curve = src.treasury_curve(lo, hi, as_of=date(2024, 1, 15))
    assert calls["panel_treasury_rates"] == {
        "start_date": lo,
        "end_date": hi,
        "as_of": date(2024, 1, 15),
    }
    assert curve.lineage == _lineage("panel_treasury_rates")
    yields = src.yields(["DFII7", "DFII5"], lo, hi, as_of=hi)
    assert calls["panel_indicator_vintages"] == {
        "codes": ["DFII5", "DFII7"],
        "as_of": hi,
        "start_date": lo,
        "end_date": hi,
    }
    assert yields.lineage == _lineage("panel_indicator_vintages")
    calendar = src.calendar(lo, hi)
    assert calls["panel_calendar"] == {"start_date": lo, "end_date": hi, "exchange": "NYSE"}
    assert calendar.lineage == _lineage("panel_calendar")
    with pytest.raises(InputError, match="end date"):
        src.dq_flags(hi, lo)
    with pytest.raises(ReadGated):
        src.classification(AGGREGATES_V1)
    assert src.classification(SECTORS).table.num_rows > 0


def test_duk_source_reads_fus_risk_through_duk(fake_duk: dict[str, types.ModuleType]) -> None:
    """A session's exposures and covariance, by fu's version. A session before fu's first
    covariance is an empty read; any other refusal of duk's stands."""
    src = DukSource(DSN)
    calls = fake_duk["duk.datasource.panels"].calls  # type: ignore[attr-defined]
    day = date(2024, 7, 1)
    assert src.factor_models().lineage == _lineage("factor_models")
    src.factor_exposures(day, FU)
    assert calls["factor_exposures"] == {"date": day, "model": FU}
    src.factor_covariance(day, FU)
    assert calls["factor_covariance"] == {"date": day, "model": FU}
    assert src.factor_risk([1001], day, day, FU).lineage["args"]["model"] == FU
    factors = fake_duk["duk.datasource.factors"]

    def refusing(message: str) -> Any:
        def fn(**kwargs: Any) -> _Panel:
            raise DataSourceError(message)

        return fn

    factors.factor_covariance = refusing(  # type: ignore[attr-defined]
        "no factor covariance of fu_golden@1 on or before 2024-07-01: it is produced once 252 "
        "sessions of factor returns exist (fu ADR 0007)"
    )
    none = src.factor_covariance(day, FU)
    assert none.table.num_rows == 0 and none.lineage["as_of"] is None
    factors.factor_covariance = refusing("unknown model 'fu_golden'")  # type: ignore[attr-defined]
    with pytest.raises(InputError, match="unknown model"):
        src.factor_covariance(day, FU)


def test_duk_source_keeps_only_fus_imputed_rows(fake_duk: dict[str, types.ModuleType]) -> None:
    read = DukSource(DSN).delisting_returns([1005], date(2024, 6, 1), date(2024, 6, 30))
    assert read.table["return_imputed"].to_pylist() == [True]
    assert read.lineage["run_ids"] == ["x"]
