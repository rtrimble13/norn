"""Reads by security batch give the result one read gives (A4-17, norn#61).

The coverage universe and the realized estimates read the prices, snapshots and bars a
batch of securities at a time to stay inside the memory budget
(docs/performance-budgets.md). Nothing in them depends on another security, so every
batch size must give the same tables, to the byte: a merge that re-sorted a column, lost
a count or doubled a limitation would be a silently wrong number. The golden fixture has
50 securities; batches of 3 and 7 split it unevenly, with a short last batch.
"""

from __future__ import annotations

import io
from dataclasses import replace
from datetime import date

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from golden import READS_DIR
from norn.aggregates import _PriceRows, aggregates
from norn.data import FixtureSource, batches
from norn.errors import InputError
from norn.model import REALIZED_V1
from norn.realized import compute_realized, merge_realized, realized
from norn.universe import coverage, merge_coverage

START = date(2024, 1, 2)
END = date(2025, 1, 31)
ONE_READ = 1_000_000


def _bytes(table: pa.Table) -> bytes:
    sink = io.BytesIO()
    pq.write_table(table, sink)
    return sink.getvalue()


def _same(a: pa.Table, b: pa.Table) -> None:
    assert a.schema.equals(b.schema, check_metadata=True)
    assert a.equals(b)
    assert _bytes(a) == _bytes(b)


def _reads(lineage: list[dict[str, object]], name: str) -> int:
    return sum(1 for block in lineage if block.get("read") == name)


def test_batches_split_in_order_with_a_short_last_batch() -> None:
    assert batches([5, 6, 7, 8, 9], 2) == [[5, 6], [7, 8], [9]]
    assert batches([5, 6], 10) == [[5, 6]]
    assert batches([], 3) == []
    with pytest.raises(ValueError, match="at least one security"):
        batches([1], 0)


@pytest.mark.parametrize("size", [3, 7])
def test_coverage_by_batch_is_the_coverage_of_one_read(size: int) -> None:
    source = FixtureSource(READS_DIR)
    whole = coverage(source, START, END, batch_size=ONE_READ)
    parts = coverage(source, START, END, batch_size=size)
    assert parts.origins == whole.origins
    _same(parts.covered, whole.covered)
    _same(parts.counts, whole.counts)
    assert parts.limitations == whole.limitations
    # Every batch's reads are in the lineage; the shared reads once.
    n = len(batches(list(range(50)), size))
    expected = {"panel_prices": n, "panel_attribute_snapshots": n, "panel_calendar": 1}
    for name, times in expected.items():
        assert _reads(parts.lineage, name) == times, name


@pytest.mark.parametrize("size", [1, 3, 7])
def test_realized_by_batch_is_the_realized_of_one_read(size: int) -> None:
    """Batches of one hold a batch whose every security was listed after the bars' first
    session, which the run refused as bars read too late before norn#110."""
    source = FixtureSource(READS_DIR)
    whole = realized(source, START, END, batch_size=ONE_READ)
    parts = realized(source, START, END, batch_size=size)
    assert whole.refusals.num_rows > 0  # the merge has refusals to order
    for name in ("values", "refusals", "windows"):
        _same(getattr(parts, name), getattr(whole, name))
    _same(parts.coverage.covered, whole.coverage.covered)
    _same(parts.coverage.counts, whole.coverage.counts)
    assert parts.limitations == whole.limitations
    # One price read a batch serves coverage and the estimates (norn#110); the bars are
    # read only for a batch with a security covered.
    ids = sorted(source.universe(START, END).table["security_id"].to_pylist())
    covered = set(whole.coverage.covered["security_id"].to_pylist())
    assert _reads(parts.lineage, "panel_prices") == len(batches(ids, size))
    with_covered = [b for b in batches(ids, size) if covered & set(b)]
    assert _reads(parts.lineage, "panel_bars") == len(with_covered)


@pytest.mark.parametrize("start", [date(2023, 6, 1), date(2023, 12, 1), START])
def test_one_price_read_gives_what_coverage_and_the_estimates_read_apart(start: date) -> None:
    """The prices are read once for both (norn#110). Coverage counts sessions before
    ``realized_start``; the estimates must not see them, or the EWMA would start on an
    earlier return. Held to the two computations made on reads of their own."""
    source = FixtureSource(READS_DIR)
    config = replace(REALIZED_V1, realized_start=start)
    got = realized(source, START, END, config, batch_size=7)
    cov = coverage(source, START, END)
    ids = sorted(set(cov.covered["security_id"].to_pylist()))
    calendar = source.calendar(start, END).table.to_pylist()
    sessions = [r["date"] for r in calendar if r["is_open"]]
    want = compute_realized(
        sessions=sessions,
        coverage=cov,
        universe=source.universe(START, END, ids).table,
        prices=source.prices(sessions[0], END, ids).table,
        bars=source.bars(sessions[0], END, ids).table,
        rates=source.rates(sessions[0], END).table,
        config=config,
    )
    _same(got.coverage.covered, cov.covered)
    _same(got.coverage.counts, cov.counts)
    for name in ("values", "refusals", "windows"):
        _same(getattr(got, name), getattr(want, name))


def test_bars_read_from_too_late_are_still_refused() -> None:
    source = FixtureSource(READS_DIR)
    cov = coverage(source, START, END)
    sessions = [r["date"] for r in source.calendar(date(2023, 1, 3), END).table.to_pylist()
                if r["is_open"]]  # fmt: skip
    with pytest.raises(InputError, match="the bars read starts on 2023-12-01"):
        compute_realized(
            sessions=sessions,
            coverage=cov,
            universe=source.universe(START, END).table,
            prices=source.prices(sessions[0], END).table,
            bars=source.bars(date(2023, 12, 1), END).table,
            rates=source.rates(sessions[0], END).table,
            bars_from=date(2023, 12, 1),
        )


def test_aggregates_by_batch_are_the_aggregates_of_one_read() -> None:
    source = FixtureSource(READS_DIR)
    whole = aggregates(source, START, END, batch_size=ONE_READ)
    parts = aggregates(source, START, END, batch_size=7)
    for name in ("returns", "weights", "buckets", "counts", "delistings"):
        _same(getattr(parts, name), getattr(whole, name))
    assert parts.limitations == whole.limitations


def test_merge_refuses_what_is_not_one_computation_split() -> None:
    cov = coverage(FixtureSource(READS_DIR), START, date(2024, 2, 29))
    with pytest.raises(ValueError, match="nothing to merge"):
        merge_coverage([])
    with pytest.raises(ValueError, match="same origins"):
        merge_coverage([cov, replace(cov, origins=cov.origins[1:])])
    with pytest.raises(ValueError, match="same reasons"):
        merge_coverage([cov, replace(cov, counts=cov.counts.slice(1))])
    with pytest.raises(ValueError, match="nothing to merge"):
        merge_realized([], cov)


def _price_table(rows: list[tuple[int, date | None]]) -> pa.Table:
    n = len(rows)
    return pa.table(
        {
            "security_id": pa.array([r[0] for r in rows], pa.int64()),
            "trade_date": pa.array([r[1] for r in rows], pa.date32()),
            "total_return": pa.array([0.01] * n, pa.float64()),
            "sessions_spanned": pa.array([1] * n, pa.int32()),
            "close_adj": pa.array([10.0] * n, pa.float64()),
            "currency": pa.array(["USD"] * n, pa.string()),
            "market_cap": pa.array([1e9] * n, pa.float64()),
            "mcap_known_from": pa.array([r[1] for r in rows], pa.date32()),
        }
    )


CAL = np.array([date(2024, 1, 2), date(2024, 1, 3), date(2024, 1, 4)], dtype="datetime64[D]")


def test_aggregates_price_rows_group_by_security_in_the_order_read() -> None:
    """Each security's rows become objects on request, in the order read, with their
    session positions: what the one-read grouping gave (A4-17)."""
    rows = _PriceRows(
        _price_table(
            [
                (7, date(2024, 1, 3)),
                (5, date(2024, 1, 4)),
                (7, date(2024, 1, 2)),
                (5, date(2024, 1, 2)),
            ]
        ),
        CAL,
    )
    assert sorted(rows.spans) == [5, 7]
    got = rows.of(7)
    assert got["idx"].tolist() == [1, 0]
    assert got["trade_date"].tolist() == [date(2024, 1, 3), date(2024, 1, 2)]
    assert got["currency"].dtype == object and got["market_cap"].tolist() == [1e9, 1e9]
    assert rows.of(5)["idx"].tolist() == [2, 0]


@pytest.mark.parametrize(
    ("bad", "message"),
    [
        (date(2024, 1, 6), "has a bar on 2024-01-06, which is not an XNYS session read"),
        (date(2025, 1, 2), "has a bar on 2025-01-02, which is not an XNYS session read"),
        (None, "has a bar on None, which is not an XNYS session read"),
        (date(2024, 1, 3), "has two bars on a session"),
    ],
)
def test_aggregates_price_rows_refuse_a_bar_off_the_sessions_read(
    bad: date | None, message: str
) -> None:
    table = _price_table([(5, date(2024, 1, 2)), (9, date(2024, 1, 3)), (9, bad)])
    with pytest.raises(InputError, match=f"security 9 {message}"):
        _PriceRows(table, CAL)
