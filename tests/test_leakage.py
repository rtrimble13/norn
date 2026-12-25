"""The leakage test (test strategy, test 4; methodology §11.3; CLAUDE.md invariant 1;
A4-12, norn#16).

Every computing path that exists is run twice on the golden fixture, over the same
origins: once as read, once with **every input dated after the origin t*** rewritten.
The values in those rows are scaled, flags flipped, labels changed and later lifecycle
events moved. Every output dated on or before t* must be identical, bit for bit, and
something after t* must move, so the test is not vacuous.

The return model's run reads other runs' forecasts beside the warehouse (methodology
§7.6): their rows of a later origin or refit are rewritten the same way.

Three more forms:

- **a statement** perturbed after its period end but before its knowledge date is not
  seen by a read as of t*, and a stand-in reader joining on period end is caught;
- **an injected look-ahead**: a fit window that ends at t* + 1, with its
  ``training_end`` still saying t*, so the driver's own integrity check (exit 4) cannot
  see it. It must fail the comparison;
- **every read in norn.data is in the test**: each read in :data:`norn.data.READS` has a
  perturbation, every column is perturbed or held with a stated reason, and the
  computing paths make exactly the reads :data:`CONSUMED` names. A read that a path
  starts to make, or a column added to a read, fails here until the test is extended.

What is held is held for a stated reason: identifiers, the structure that ties a row to
the calendar, the published calendar itself (§6.9), and the current-only attributes
whose look-ahead is known and stated (§11.4).
"""

from __future__ import annotations

import dataclasses
import tempfile
from collections.abc import Sequence
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pytest

from golden import (
    EXPECTED_DIR,
    READS_DIR,
    golden_cma_model,
    golden_inputs,
    golden_model,
    golden_ret_model,
)
from norn import aggregates as A
from norn import cma as CMA
from norn import cma_run as CR
from norn import fu_risk as FU
from norn import realized as R
from norn import ret_run as RR
from norn import run as RUN
from norn import slices as SL
from norn import universe as U
from norn import walkforward as W
from norn.data import READS, FixtureSource, Read, ReadSpec
from norn.model import ASSET_CLASSES_V1, AssetClass, UsRetConfig
from norn.volatility import garch

T_STAR = date(2024, 6, 28)  # a month-end: a refit on t*, and 2024-07-01 is t* + 1
START, END = date(2024, 1, 2), date(2024, 9, 30)
#: The walk-forward's securities: plain stock, the planted failure, the short
#: histories, the screened print, the halt, the NAV fund, the fund converted to an ETF,
#: and 1006, which delists after t*. The full universe costs 45 s a run (the budgets).
WALK_IDS = (1001, 1006, 1009, 1010, 1011, 1012, 1013, 1044, 1045)

#: Securities of the fixture's fu run, one of them leaving its coverage.
FU_IDS = (1001, 1006, 1010, 1021, 1022)

#: The reads the computing paths make today. A path that starts making another read
#: fails test_the_paths_make_exactly_the_consumed_reads until its outputs join the
#: comparison here.
CONSUMED = frozenset(
    {
        "prices",
        "bars",
        "universe",
        "attribute_snapshots",
        "rates",
        "calendar",
        "dq_flags",
        "treasury_curve",
        "yields",
        "statements",
        "factor_models",
        "factor_risk",
        "factor_exposures",
        "factor_covariance",
    }
)
#: The asset classes over the fixture (A5-2): the fixture's ETFs stand in for the
#: proxies, among them 1043, which closes after t*.
CLASSES = dataclasses.replace(
    ASSET_CLASSES_V1,
    classes=(
        *ASSET_CLASSES_V1.classes[:5],
        AssetClass("intl_developed", "International developed", "etf", None, 1046, "INTL"),
        AssetClass("ig_credit", "Investment-grade credit", "etf", None, 1042, "BOND"),
        AssetClass("reits", "REITs", "etf", None, 1043, "SHUT"),
    ),
)

SCALE = 1.37  # floats in a later row: positive, so prices and ranges stay valid
SHIFT = timedelta(days=17)  # a later lifecycle event moves, and stays after t*

#: Per read, the columns not perturbed in a later row, each with its reason. Dated
#: columns are held unless they are in MOVED; every other column is perturbed.
HELD: dict[str, dict[str, str]] = {
    "prices": {
        "security_id": "identity",
        "prev_trade_date": "structure: the calendar's previous session",
        "sessions_spanned": "structure: sessions between bars, from the calendar",
        "mcap_fiscal_date": "the cap's period end, on or before the row's trade date",
        "mcap_known_from": "the cap's knowledge date, on or before the row's trade date",
    },
    "bars": {
        "security_id": "identity",
        "prev_trade_date": "structure: the calendar's previous session",
        "sessions_spanned": "structure: sessions between bars, from the calendar",
    },
    "universe": {
        "security_id": "identity",
        "first_trade_date": "structure: the first bar, which the prices hold",
        "survivorship_complete_from": "a property of the warehouse, not of the security",
        "share_class_role": "current-only, stated (§11.4)",
        "statements_security_id": "identity",
        "minted_by": "identity",
        "symbol_current": "current-only, stated (§11.4)",
        "company_name_current": "current-only, stated (§11.4)",
        "exchange_code_current": "current-only, stated (§11.4)",
        "asset_type_current": "current-only, stated (§11.4)",
        "is_etf_current": "current-only, stated (§11.4)",
        "is_fund_current": "current-only, stated (§11.4)",
        "is_actively_trading_current": "current-only, stated (§11.4)",
        "country_current": "current-only, stated (§11.4)",
        "trading_currency_current": "current-only, stated (§11.4)",
        "reported_currency_current": "current-only, stated (§11.4)",
        "vendor_category_current": "current-only, stated (§11.4)",
        "vendor_exchange_current": "current-only, stated (§11.4)",
        "cik_current": "current-only, stated (§11.4)",
    },
    "attribute_snapshots": {"security_id": "identity"},
    "rates": {
        "series_code": "identity",
        "rate_obs_date": "structure: the observation behind the session's rate",
        "days": "structure: calendar days the rate accrues over",
    },
    "calendar": {
        "is_open": "the published XNYS schedule, known ahead: a month-end is read from it (§6.9)",
    },
    "treasury_curve": {
        "tenor": "identity",
        "tenor_months": "identity",
        "series_code": "identity",
    },
    "yields": {
        "code": "identity",
        "obs_date": "the day the value describes, before the day it is available",
        "period_end": "the end of the period the value describes, which the publisher fixes",
        "realtime_start": "the vintage's own date, on or before the day it is available",
    },
    "statements": {
        "security_id": "identity",
        "statement": "identity",
        "item": "identity",
        "period_type": "identity",
        "fiscal_date": "the period end, which a later version shares with an earlier one",
        "fiscal_year": "identity of the period",
        "fiscal_period": "identity of the period",
        "version_no": "identity of the version",
        "known_to": "the version's knowledge interval, with known_from",
    },
    "dq_flags": {"flag_id": "identity", "security_id": "identity"},
    "delisting_returns": {"security_id": "identity", "run_id": "identity of fu's run"},
    "factor_models": {
        "model_name": "identity of the version the report names",
        "model_version": "identity of the version the report names",
        "model_status": "current-only: which version is read, and the report names it",
        "model_family": "identity",
        "config_hash": "identity",
        "start_date": "a property of the version",
        "position": "structure: the factors' order",
        "factor_code": "identity",
        "factor_name": "identity",
        "role": "structure: what a factor is",
    },
    "factor_risk": {
        "security_id": "identity",
        "run_id": "identity of fu's run",
        "covered": "structure: whether the row has a risk",
    },
    "factor_exposures": {
        "security_id": "identity",
        "run_id": "identity of fu's run",
        "industry_code": "identity of a factor; the styles and the covariance move",
    },
    "factor_covariance": {"run_id": "identity of fu's run", "factor": "identity"},
    "classification": {
        "security_id": "identity",
        "scheme": "identity",
        "valid_to": "the interval, with valid_from",
    },
}

#: Dated columns that are lifecycle events, moved later by SHIFT where after t*.
MOVED: dict[str, tuple[str, ...]] = {
    "universe": ("last_trade_date", "delisted_date", "delist_event_date"),
    "factor_models": ("published_at",),
}


def _after(table: pa.Table, spec: ReadSpec, t: date) -> pa.Array:
    """A row is dated after t when any of its dating columns is: a date after t, or a
    time at or after midnight UTC following t."""
    cutoff_day = pa.scalar(t, pa.date32())
    out = pa.array([False] * table.num_rows)
    for column in spec.dated_by:
        values = table[column]
        if pa.types.is_timestamp(values.type):
            cutoff = datetime.combine(t + timedelta(days=1), datetime.min.time(), UTC)
            later = pc.greater_equal(values, pa.scalar(cutoff, values.type))
        else:
            later = pc.greater(values, cutoff_day)
        out = pc.or_(out, pc.fill_null(later, False))
    return out


def _perturbed_column(values: pa.ChunkedArray, after: pa.Array) -> pa.ChunkedArray:
    kind = values.type
    if pa.types.is_floating(kind):
        new = pc.multiply(values, SCALE)
    elif pa.types.is_boolean(kind):
        new = pc.invert(values)
    elif pa.types.is_integer(kind):
        new = pc.cast(pc.add(values, 7), kind)
    elif pa.types.is_string(kind):
        new = pc.binary_join_element_wise(pc.fill_null(values, ""), "x", "-")
    else:
        raise TypeError(f"no perturbation for a {kind} column")
    return pc.if_else(after, new, values)


def perturb(name: str, table: pa.Table, t: date) -> pa.Table:
    """Read ``name``'s table with every row dated after ``t`` rewritten."""
    spec = next(r for r in READS if r.name == name)
    after = _after(table, spec, t)
    held = HELD[name]
    moved = MOVED.get(name, ())
    for column in table.column_names:
        i = table.schema.get_field_index(column)
        values = table[column]
        if column in moved:
            later = after
            if pa.types.is_date(values.type):
                later = pc.fill_null(pc.greater(values, pa.scalar(t, pa.date32())), False)
            shifted = pc.add(values, pa.scalar(SHIFT, pa.duration("s")))
            table = table.set_column(
                i, column, pc.if_else(later, pc.cast(shifted, values.type), values)
            )
        elif column in held or column in spec.dated_by:
            continue
        else:
            table = table.set_column(i, column, _perturbed_column(values, after))
    return table


def perturbed_source(t: date) -> FixtureSource:
    source = FixtureSource(READS_DIR)
    for spec in READS:
        source.replace(spec.name, perturb(spec.name, source.table(spec.name), t))
    return source


class Recording:
    """A source that records the name of every read made through it."""

    def __init__(self, inner: FixtureSource) -> None:
        self.inner = inner
        self.made: set[str] = set()

    def __getattr__(self, name: str) -> Any:
        method = getattr(self.inner, name)
        if name not in {r.name for r in READS}:
            return method

        def read(*args: Any, **kwargs: Any) -> Read:
            self.made.add(name)
            return method(*args, **kwargs)  # type: ignore[no-any-return]

        return read


# ---------------------------------------------------------------------------------------
# The outputs, each table cut at t*
# ---------------------------------------------------------------------------------------


def _on_or_before(table: pa.Table, column: str, t: date) -> pa.Table:
    return table.filter(pc.less_equal(table[column], pa.scalar(t, pa.date32())))


def _after_t(table: pa.Table, column: str, t: date) -> pa.Table:
    return table.filter(pc.greater(table[column], pa.scalar(t, pa.date32())))


#: Each output table and the column that dates its rows.
Outputs = dict[str, tuple[pa.Table, str]]


def input_dq(source: Any) -> pa.Table:
    """A live run's ``input_dq`` pairs over the origins (``norn.run.input_dq``): the open
    error-level flags on a bar in each origin's fit window, read as of the origin."""
    window = W.WALK_FORWARD_V1.garch.fit_window_max
    calendar = source.calendar(START - timedelta(days=int(window * 1.6)), END).table
    days, is_open = calendar["date"].to_pylist(), calendar["is_open"].to_pylist()
    sessions = [d for d, o in zip(days, is_open, strict=True) if o]
    origins = [d for d in sessions if START <= d <= END]
    first = sessions.index(origins[0])
    flags = source.dq_flags(sessions[max(0, first - window + 1)], END)
    return RUN.input_dq(flags.table, sessions, origins, window, live=True).pairs


#: The columns the return run reads of another run's rows, perturbed in a later row; the
#: rest are identity, a date, or say which fit a row has (a null refit without the
#: fallback flag is refused, not read).
RUN_VALUES = ("var_h1", "input_dq", "omega", "long_run_var_shrunk", "value")


def ret_outputs(source: Any, after: date | None) -> pa.Table:
    """``us_ret_v1``'s run (A5-1, norn#19) on the committed runs of the fixture's variance
    and CMA models; ``after``: with those runs' rows of a later date rewritten."""
    model, given = golden_ret_model(), golden_inputs()
    config = model.config
    assert isinstance(config, UsRetConfig)
    sources = RR.resolve_sources(model, config, given)
    paths = [EXPECTED_DIR / "golden_vol.1", EXPECTED_DIR / "golden_cma.1"]
    runs = RR.open_runs(paths, sources, given, None)

    def rewritten(table: pa.Table, dated: str) -> pa.Table:
        if after is None:
            return table
        later = pc.greater(table[dated], pa.scalar(after, pa.date32()))
        for column in (c for c in RUN_VALUES if c in table.column_names):
            i = table.schema.get_field_index(column)
            table = table.set_column(i, column, _perturbed_column(table[column], later))
        return table

    def read(origins: Sequence[date]) -> RR.InputTables:
        got = RR.input_tables(runs, sources, config, origins)
        return RR.InputTables(
            rewritten(got.state, "origin_date"),
            rewritten(got.params, "refit_date"),
            rewritten(got.cma, "origin_date"),
        )

    table = RR.compute_tables(source, config, sources, START, END, read).table
    assert table is not None
    return table


def slice_labels(source: Any) -> pa.Table:
    """Each origin's regime, and each security's size and liquidity slice at it
    (A8-6, norn#88), against the market's history to the month before the origins."""
    model = golden_model()
    calendar = source.calendar(START, END).table
    origins = [
        d
        for d, o in zip(calendar["date"].to_pylist(), calendar["is_open"].to_pylist(), strict=True)
        if o
    ]
    with tempfile.TemporaryDirectory() as directory:
        history, _ = SL.make_history(
            source, model, Path(directory) / "history", START - timedelta(days=1),
            code=SL.code_of(""), start=date(2022, 3, 1),
        )  # fmt: skip
    # A year of values is the fixture's whole past: a hundred make a regime here.
    config = SL.SliceConfig(regime_min_values=100)
    slices = SL.origin_slices(source, model, origins, history, config)
    ids = sorted({int(i) for group in slices.liquidity for i in group[0]})
    days = np.array(origins, dtype="datetime64[D]").astype(np.int64)
    entity = np.tile(np.array(ids, dtype=np.int64), len(origins))
    origin = np.repeat(days, len(ids))
    codes = slices.codes(np.ones(entity.size, dtype=bool), entity, origin)
    return pa.table(
        {
            "origin": pa.array(origin.astype(np.int32)).cast(pa.date32()),
            "security_id": entity,
            **{k: np.array(slices.dimensions[k])[c] for k, c in codes.items()},
        }
    )


def fu_forecasts(source: Any) -> pa.Table:
    """fu's one-day forecasts as the evaluation report scores them (A8-6, norn#88)."""
    model = FU.choose_model(source.factor_models().table, None)
    assert model is not None
    calendar = source.calendar(START, END).table
    origins = calendar.filter(calendar["is_open"])["date"].to_pylist()
    return FU.forecasts(source, model, FU_IDS, origins).table


def outputs(source: Any, after: date | None = None) -> Outputs:
    cov = U.coverage(source, START, END)
    real = R.realized(source, START, END)
    agg = A.aggregates(source, START, END)
    walk = W.run(source, START, END, security_ids=WALK_IDS)
    classes = CMA.asset_class_returns(source, START, END, CLASSES)
    equity = CMA.equity_months(source, START, END)
    cma_config = golden_cma_model().config
    assert isinstance(cma_config, CMA.UsCmaConfig)
    # us_cma_v1's run (A5-3, norn#21): its history, the in-run walk and every dataset.
    run = CR.compute_tables(source, cma_config, START, END, live=True).made.tables
    return {
        "coverage.covered": (cov.covered, "origin"),
        "coverage.counts": (cov.counts, "origin"),
        "realized.values": (real.values, "origin"),
        "realized.refusals": (real.refusals, "origin"),
        "realized.windows": (real.windows, "origin"),
        "aggregates.returns": (agg.returns, "session"),
        "aggregates.weights": (agg.weights, "session"),
        "aggregates.buckets": (agg.buckets, "review_date"),
        "aggregates.counts": (agg.counts, "session"),
        "aggregates.delistings": (agg.delistings, "delisting_known"),
        "walkforward.rows": (walk.rows, "origin"),
        "walkforward.absent": (walk.absent, "origin"),
        "walkforward.refits": (walk.refits, "refit"),
        "walkforward.params": (walk.params, "training_end"),
        "walkforward.har_coefficients": (walk.har_coefficients, "training_end"),
        "walkforward.anchors": (walk.anchors, "month_end"),
        "run.input_dq": (input_dq(source), "origin"),
        "cma.class_returns": (classes.returns, "month_end"),
        "cma.class_presence": (classes.presence, "origin"),
        "cma.equity_months": (equity.table(), "month_end"),
        "slices.labels": (slice_labels(source), "origin"),
        "fu_risk.forecasts": (fu_forecasts(source), "origin"),
        "ret_run.security_monthend": (ret_outputs(source, after), "origin_date"),
        **{f"cma_run.{name}": (t, "origin_date") for name, t in sorted(run.items())},
    }


def leaks(baseline: Outputs, perturbed: Outputs, t: date) -> list[str]:
    """The output tables whose rows dated on or before ``t`` differ."""
    out = []
    for name, (table, column) in baseline.items():
        other, _ = perturbed[name]
        if not _on_or_before(table, column, t).equals(_on_or_before(other, column, t)):
            out.append(name)
    return out


@pytest.fixture(scope="module")
def baseline() -> Outputs:
    return outputs(FixtureSource(READS_DIR))


@pytest.fixture(scope="module")
def recorded() -> tuple[Outputs, set[str]]:
    source = Recording(perturbed_source(T_STAR))
    return outputs(source, T_STAR), source.made


# ---------------------------------------------------------------------------------------
# The test
# ---------------------------------------------------------------------------------------


def test_nothing_dated_after_t_moves_an_output_on_or_before_it(
    baseline: Outputs, recorded: tuple[Outputs, set[str]]
) -> None:
    perturbed, _ = recorded
    assert leaks(baseline, perturbed, T_STAR) == []
    for name, (table, column) in baseline.items():
        assert _on_or_before(table, column, T_STAR).num_rows > 0, f"{name}: nothing before t*"


def test_the_perturbation_reaches_the_outputs_after_t(
    baseline: Outputs, recorded: tuple[Outputs, set[str]]
) -> None:
    """Not vacuous: the rewritten inputs move every output with rows after t*."""
    perturbed, _ = recorded
    for name in (
        "coverage.covered",
        "realized.values",
        "aggregates.returns",
        "aggregates.weights",
        "aggregates.delistings",
        "walkforward.rows",
        "walkforward.params",
        "walkforward.anchors",
        "run.input_dq",
        "cma.class_returns",
        "cma_run.cma",
        "cma_run.aggregate_forecast",
        "cma_run.asset_class_covariance",
        "slices.labels",
        "fu_risk.forecasts",
        "ret_run.security_monthend",
    ):
        table, column = baseline[name]
        other, _ = perturbed[name]
        assert not _after_t(table, column, T_STAR).equals(_after_t(other, column, T_STAR)), name


def test_the_paths_make_exactly_the_consumed_reads(recorded: tuple[Outputs, set[str]]) -> None:
    """A read a computing path starts to make fails here until its outputs join
    :func:`outputs` and it joins :data:`CONSUMED`."""
    _, made = recorded
    assert made == CONSUMED


def test_every_read_and_every_column_is_in_the_test() -> None:
    """A read added to READS, or a column added to a read, fails here until the test
    says how it is perturbed or why it is held."""
    source = FixtureSource(READS_DIR)
    assert set(HELD) == {r.name for r in READS}
    assert set(HELD) >= CONSUMED
    for spec in READS:
        table = source.table(spec.name)
        assert set(HELD[spec.name]) <= set(table.column_names), spec.name
        assert set(MOVED.get(spec.name, ())) <= set(spec.dated_by), spec.name
        perturbed = perturb(spec.name, table, T_STAR)
        after = _after(table, spec, T_STAR)
        if pc.any(after).as_py():
            assert not perturbed.equals(table), f"{spec.name}: the rows after t* did not change"
        before = pc.invert(after)
        assert perturbed.filter(before).equals(table.filter(before))


#: Reads whose fixture rows all fall on or before t*, and why that is acceptable. (fu's
#: imputed return is 1005's, dated before t*: it is read as of its own date below.)
NOTHING_AFTER: dict[str, str] = {}


def test_the_fixture_has_rows_after_t_in_every_read() -> None:
    """Otherwise the perturbation is vacuous for that read: only the stated exceptions."""
    source = FixtureSource(READS_DIR)
    assert not set(NOTHING_AFTER) & CONSUMED
    for spec in READS:
        after = pc.any(_after(source.table(spec.name), spec, T_STAR)).as_py()
        assert after is (spec.name not in NOTHING_AFTER), spec.name


@pytest.mark.parametrize("which", ["warehouse", "runs"])
def test_the_return_runs_two_sources_each_reach_its_later_rows(
    baseline: Outputs, which: str
) -> None:
    """Rewritten one at a time, each moves the return rows after t* and none before: a
    path that ignored one would hide behind the other above."""
    source = perturbed_source(T_STAR) if which == "warehouse" else FixtureSource(READS_DIR)
    got = ret_outputs(source, T_STAR if which == "runs" else None)
    want, column = baseline["ret_run.security_monthend"]
    assert _on_or_before(got, column, T_STAR).equals(_on_or_before(want, column, T_STAR))
    assert not _after_t(got, column, T_STAR).equals(_after_t(want, column, T_STAR))


# ---------------------------------------------------------------------------------------
# Statements: known after t* though their period ended before it
# ---------------------------------------------------------------------------------------

#: Between the first quarter's period end (2024-03-31) and its knowledge date (2024-05-10).
T_STATEMENT = date(2024, 4, 30)
#: Inside fu's last rows for 1005, which delists on 2024-06-17.
T_DELISTING = date(2024, 6, 12)


def _known_late(table: pa.Table, t: date) -> pa.Array:
    day = pa.scalar(t, pa.date32())
    return pc.and_(pc.less_equal(table["fiscal_date"], day), pc.greater(table["known_from"], day))


class _PeriodEndJoin(FixtureSource):
    """A reader with the bug the second form exists to catch: versions selected by
    their period end, not their knowledge date."""

    def statements(
        self,
        items: Sequence[str],
        start: date,
        end: date,
        security_ids: Sequence[int] | None = None,
    ) -> Read:
        t = self.table("statements")
        day = pa.scalar(end, pa.date32())
        mask = pc.and_(
            pc.less_equal(t["fiscal_date"], day), pc.is_in(t["item"], value_set=pa.array(items))
        )
        return Read(t.filter(mask), {})


def _statements_move(cls: type[FixtureSource], t: date) -> bool:
    plain = cls(READS_DIR)
    items = sorted(set(plain.table("statements")["item"].to_pylist()))
    before = plain.statements(items, START, t).table
    late = cls(READS_DIR)
    table = late.table("statements")
    mask = _known_late(table, t)
    value = table.schema.get_field_index("value")
    late.replace(
        "statements",
        table.set_column(
            value, "value", pc.if_else(mask, pc.multiply(table["value"], SCALE), table["value"])
        ),
    )
    return not late.statements(items, START, t).table.equals(before)


def test_a_statement_known_after_t_is_not_read_as_of_t() -> None:
    """Perturbed after its period end and before its knowledge date: a read as of t*
    does not see it, and a reader joining on period end is caught."""
    table = FixtureSource(READS_DIR).table("statements")
    assert pc.sum(pc.cast(_known_late(table, T_STATEMENT), pa.int64())).as_py() > 0
    assert not _statements_move(FixtureSource, T_STATEMENT)
    assert _statements_move(_PeriodEndJoin, T_STATEMENT)


def test_the_curve_and_the_delisting_returns_read_as_of_t_ignore_what_comes_after() -> None:
    """Two reads that take a date, read as of t*, are untouched by every later row: the
    curve (whose consumer, the asset classes, is in :func:`outputs` too) and the
    delisting returns, which have no consumer yet. (``dq_flags`` and ``classification``
    take no knowledge date: their consumer applies it, and joins :data:`CONSUMED` with
    its outputs.)"""
    plain, late = FixtureSource(READS_DIR), perturbed_source(T_STAR)
    lo = date(2024, 1, 2)
    assert late.treasury_curve(lo, T_STAR, T_STAR).table.equals(
        plain.treasury_curve(lo, T_STAR, T_STAR).table
    )
    ids = [1005, 1006, 1043]
    t = T_DELISTING
    spec = next(r for r in READS if r.name == "delisting_returns")
    assert pc.any(_after(plain.table("delisting_returns"), spec, t)).as_py()
    late = perturbed_source(t)
    assert late.delisting_returns(ids, lo, t).table.equals(
        plain.delisting_returns(ids, lo, t).table
    )


# ---------------------------------------------------------------------------------------
# An injected look-ahead fails the test
# ---------------------------------------------------------------------------------------


def test_a_fit_window_ending_at_t_plus_one_is_caught(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The GARCH refits fitted on one session more than they were given, and their
    ``training_end`` still the session they were given: the integrity check cannot see
    it, and the comparison must."""
    real_fit = garch.fit

    def leaky(family: Any, returns: np.ndarray, sessions: np.ndarray, config: Any) -> Any:
        n = len(returns)
        full_r, full_s = returns.base, sessions.base
        assert full_r is not None and full_s is not None
        if n < len(full_r) and n < len(full_s):
            result = real_fit(family, full_r[: n + 1], full_s[: n + 1], config)
            told = sessions[-1].astype("datetime64[D]").item()
            return dataclasses.replace(result, training_end=told)
        return real_fit(family, returns, sessions, config)

    monkeypatch.setattr(garch, "fit", leaky)
    ids = (1001,)

    def walk(source: FixtureSource) -> Outputs:
        w = W.run(source, START, END, security_ids=ids)
        return {
            "walkforward.rows": (w.rows, "origin"),
            "walkforward.params": (w.params, "training_end"),
        }

    found = leaks(walk(FixtureSource(READS_DIR)), walk(perturbed_source(T_STAR)), T_STAR)
    assert found == ["walkforward.rows", "walkforward.params"]
