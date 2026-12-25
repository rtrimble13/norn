"""The golden fixture (test strategy, test 9): reproducible, and its hard cases present.

The fixture is generated, never edited: a fresh run of the generator must write the
committed bytes, and every hard case the test strategy names must be where the README
says it is. The planted GJR-skew-t failure is fitted here with ``arch`` at every
month-end refit, so a change to the generator that quietly cures it fails.
"""

from __future__ import annotations

import hashlib
import subprocess
import sys
import warnings
from datetime import date
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
import pytest

from golden import GOLDEN, READS_DIR

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts"))
from nyse_sessions import sessions as _sessions  # noqa: E402

FIRST = date(2022, 1, 3)
LAST = date(2025, 1, 31)
SEED_DIR = GOLDEN / "seed"


def nyse_sessions(start: date, end: date) -> list[date]:
    return list(_sessions(start, end))


def read(name: str) -> pa.Table:
    return pq.read_table(READS_DIR / f"{name}.parquet")


def rows(name: str, security_id: int) -> list[dict[str, object]]:
    t = read(name)
    return t.filter(pc.equal(t["security_id"], security_id)).to_pylist()


@pytest.fixture(scope="module")
def regenerated(tmp_path_factory: pytest.TempPathFactory) -> Path:
    out = tmp_path_factory.mktemp("golden")
    subprocess.run(
        [sys.executable, str(REPO / "scripts" / "make_golden_fixture.py"), "--out", str(out)],
        check=True,
        capture_output=True,
    )
    return out


def _files(root: Path) -> list[str]:
    """The generator's files. ``expected/`` is ``norn compute``'s, with its own
    checksums (``scripts/make_golden_expected.py``, ``tests/test_golden_expected.py``)."""
    return sorted(
        str(p.relative_to(root))
        for p in root.rglob("*")
        if p.is_file() and p.relative_to(root).parts[0] != "expected"
    )


def test_a_fresh_run_writes_the_committed_bytes(regenerated: Path) -> None:
    """Two runs, the committed one and this one, are byte-identical."""
    assert _files(regenerated) == _files(GOLDEN)
    for name in _files(GOLDEN):
        assert (regenerated / name).read_bytes() == (GOLDEN / name).read_bytes(), name


def test_sha256sums_list_every_file() -> None:
    listed = {}
    for line in (GOLDEN / "SHA256SUMS").read_text().splitlines():
        digest, name = line.split(maxsplit=1)
        listed[name.lstrip("*")] = digest
    files = [n for n in _files(GOLDEN) if n != "SHA256SUMS"]
    assert sorted(listed) == files
    for name in files:
        assert hashlib.sha256((GOLDEN / name).read_bytes()).hexdigest() == listed[name], name


def test_size_stays_modest() -> None:
    total = sum((GOLDEN / n).stat().st_size for n in _files(GOLDEN))
    assert total < 4_000_000


def test_sessions_are_xnys_and_about_fifty_by_three_years() -> None:
    sessions = nyse_sessions(FIRST, LAST)
    assert len(sessions) == 773
    calendar = read("calendar")
    open_days = [d for d in calendar["date"].to_pylist() if FIRST <= d <= LAST]
    assert open_days == sessions
    universe = read("universe")
    assert universe.num_rows == 50
    bars = read("bars")
    days = pc.unique(bars["trade_date"]).to_pylist()
    assert sorted(days) == sessions
    assert 35_000 < bars.num_rows <= 50 * 773


def test_prices_and_bars_agree_row_for_row() -> None:
    prices, bars = read("prices"), read("bars")
    for column in ("security_id", "trade_date", "close_adj", "close_raw", "sessions_spanned"):
        assert prices[column].equals(bars[column]), column


def test_split_gives_one_total_return_across_it() -> None:
    by_day = {r["trade_date"]: r for r in rows("prices", 1003)}
    ex = date(2023, 6, 15)
    before = max(d for d in by_day if d < ex)
    assert by_day[ex]["close_raw"] < 0.7 * by_day[before]["close_raw"]  # halved, as traded
    assert abs(by_day[ex]["total_return"]) < 0.2
    assert by_day[before]["price_factor"] == pytest.approx(0.5 * by_day[ex]["price_factor"])
    splits = read("splits").to_pylist()
    assert [(s["security_id"], s["ex_date"]) for s in splits] == [(1003, ex)]


def test_dividends_separate_total_from_price_return() -> None:
    actions = pq.read_table(SEED_DIR / "corporate_actions.parquet").to_pylist()
    ex_dates = {a["ex_date"] for a in actions if a["security_id"] == 1004}
    assert len(ex_dates) >= 10
    by_day = {r["trade_date"]: r for r in rows("prices", 1004)}
    for ex in ex_dates:
        if ex not in by_day:
            continue
        r = by_day[ex]
        prev = by_day[r["prev_trade_date"]]
        price_return = r["close_raw"] / prev["close_raw"] - 1
        assert r["total_return"] > price_return


def test_two_delistings_only_one_with_an_extract() -> None:
    universe = {r["security_id"]: r for r in read("universe").to_pylist()}
    assert universe[1005]["last_trade_date"] == date(2024, 6, 14)
    assert universe[1005]["delist_reason"] == "bankruptcyliquidation"
    assert universe[1006]["last_trade_date"] == date(2024, 8, 30)
    assert universe[1006]["acquirer_security_id"] == 1020
    extract = read("factor_specific")
    # The fu run holds 1006 to its last bar, and no imputed return for it.
    assert max(r["date"] for r in rows("factor_specific", 1006)) == date(2024, 8, 30)
    imputed = extract.filter(extract["return_imputed"]).to_pylist()
    assert [(r["date"], r["total_return"]) for r in imputed] == [(date(2024, 6, 17), -0.55)]
    for sid, last in ((1005, date(2024, 6, 14)), (1006, date(2024, 8, 30))):
        assert max(r["trade_date"] for r in rows("bars", sid)) == last


def test_stale_stretch_carries_open_error_flags() -> None:
    stale = [
        r for r in rows("prices", 1007) if date(2024, 3, 11) <= r["trade_date"] <= date(2024, 3, 20)
    ]
    assert len(stale) == 8 and len({r["close_raw"] for r in stale}) == 1
    flags = rows("dq_flags", 1007)
    assert [f["trade_date"] for f in flags] == [r["trade_date"] for r in stale]
    assert all(f["severity"] == "error" and f["resolved_at"] is None for f in flags)
    (resolved,) = rows("dq_flags", 1008)
    assert resolved["check_name"] == "outlier" and resolved["resolved_at"] is not None


def test_halt_is_one_gap_return_and_one_trade_bar_is_used() -> None:
    bars = {r["trade_date"]: r for r in rows("bars", 1012)}
    for halted in (date(2024, 4, 9), date(2024, 4, 10), date(2024, 4, 11)):
        assert halted not in bars
    assert bars[date(2024, 4, 12)]["sessions_spanned"] == 4
    one = {r["trade_date"]: r for r in rows("bars", 1013)}[date(2024, 5, 20)]
    assert one["open_adj"] == one["high_adj"] == one["low_adj"] == one["close_adj"]
    assert one["ohlc_degenerate"] and one["volume"] == 100


def test_screened_print_is_in_the_reads() -> None:
    day = {r["trade_date"]: r for r in rows("prices", 1011)}
    assert day[date(2024, 11, 4)]["total_return"] > 5.0
    assert day[date(2024, 11, 5)]["total_return"] < -0.8


def test_nav_bars_are_degenerate_until_conversion() -> None:
    assert all(r["ohlc_degenerate"] for r in rows("bars", 1044))
    converted = rows("bars", 1045)
    before = [r for r in converted if r["trade_date"] < date(2024, 9, 16)]
    after = [r for r in converted if r["trade_date"] >= date(2024, 9, 16)]
    assert before and all(r["ohlc_degenerate"] for r in before)
    assert after and not any(r["ohlc_degenerate"] for r in after)
    snapshots = rows("attribute_snapshots", 1045)
    assert [(s["snapshot_date"], s["is_fund"], s["is_etf"]) for s in snapshots] == [
        (date(2024, 7, 1), True, False),
        (date(2024, 9, 16), False, True),
    ]


def test_secondary_share_class_has_no_market_cap() -> None:
    assert all(r["market_cap"] is None for r in rows("prices", 1015))
    assert any(r["market_cap"] is not None for r in rows("prices", 1035))


# The planted failed fit -----------------------------------------------------------


def _month_ends(sessions: list[date]) -> list[date]:
    ends: dict[tuple[int, int], date] = {}
    for d in sessions:
        ends[(d.year, d.month)] = d
    return [d for d in ends.values() if d >= date(2024, 1, 1)]


def _excess_log_returns(security_id: int, end: date) -> np.ndarray:
    """Methodology §3.2's valid one-session returns, in excess of the risk-free rate."""
    rf = dict(
        zip(read("rates")["date"].to_pylist(), read("rates")["rf_return"].to_pylist(), strict=True)
    )
    out = []
    for r in rows("prices", security_id):
        tr = r["total_return"]
        if r["trade_date"] > end or tr is None or r["sessions_spanned"] != 1:
            continue
        if -1.0 < tr <= 5.0 and rf.get(r["trade_date"]) is not None:
            out.append(np.log1p(tr) - np.log1p(rf[r["trade_date"]]))
    return np.asarray(out)


def test_planted_gjr_skewt_fit_is_nonstationary_at_every_refit() -> None:
    """1009: the GJR-skew-t fit converges to φ = α + β + γκ ≥ 1 (reason ``nonstationary``).

    κ = E[z²·1{z<0}] under the fitted Hansen skew-t (``arch``'s partial moment).
    """
    from arch import arch_model
    from arch.univariate import SkewStudent

    refits = _month_ends(nyse_sessions(FIRST, LAST))
    assert len(refits) == 13
    for end in refits:
        x = _excess_log_returns(1009, end)
        assert len(x) >= 504
        model = arch_model(100 * x, mean="Constant", vol="GARCH", p=1, o=1, q=1, dist="skewt")
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            fit = model.fit(disp="off", options={"maxiter": 1000})
        assert fit.convergence_flag == 0, end
        p = fit.params
        kappa = SkewStudent().partial_moment(2, 0.0, np.array([p["eta"], p["lambda"]]))
        phi = p["alpha[1]"] + p["beta[1]"] + p["gamma[1]"] * kappa
        assert phi >= 1.0, (end, phi)


def _session_returns(security_id: int, end: date) -> tuple[np.ndarray, np.ndarray]:
    """Every session of ``security_id`` to ``end``, with its valid excess log return or
    NaN: the input :func:`norn.volatility.garch.fit` takes (methodology §3.2, §6.3)."""
    rf = dict(
        zip(read("rates")["date"].to_pylist(), read("rates")["rf_return"].to_pylist(), strict=True)
    )
    sessions, values = [], []
    for r in rows("prices", security_id):
        d = r["trade_date"]
        if d > end:
            continue
        tr = r["total_return"]
        ok = tr is not None and r["sessions_spanned"] == 1 and -1.0 < tr <= 5.0
        ok = ok and rf.get(d) is not None
        sessions.append(np.datetime64(d, "D"))
        values.append(np.log1p(tr) - np.log1p(rf[d]) if ok else np.nan)
    return np.asarray(values, dtype=np.float64), np.asarray(sessions, dtype="datetime64[D]")


def test_norns_own_fit_refuses_the_planted_series_as_nonstationary() -> None:
    """The planted failure is refused by norn's fit, not only by ``arch`` alone: at every
    month-end refit the GJR-skew-t fit of 1009 is a ``RejectedFit`` with reason
    ``nonstationary`` (ADR 0005; methodology §6.7)."""
    from norn.errors import FallbackReason
    from norn.model import GARCH_V1
    from norn.volatility import garch

    for end in _month_ends(nyse_sessions(FIRST, LAST)):
        x, s = _session_returns(1009, end)
        result = garch.fit(garch.Family.GJR_SKEWT, x, s, GARCH_V1)
        assert isinstance(result, garch.RejectedFit), end
        assert result.reason is FallbackReason.NONSTATIONARY, (end, result.reason, result.detail)
