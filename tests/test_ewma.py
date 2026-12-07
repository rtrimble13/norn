"""The EWMA state, the benchmark (methodology §5.3, §6.2, §6.4; A4-5).

What could silently be wrong: a seed off by one return, a gap that moves the state, a
carried state that drifts from a recomputed one, a term structure that is not h times
the next-session variance, and a day-over-day fall faster than λ allows (fafnir's
``forecast_ewma_floor`` would then refuse the load).
"""

from __future__ import annotations

import math
from datetime import date

import numpy as np
import pytest

from golden import READS_DIR
from norn.data import FixtureSource
from norn.model import EWMA_V1, REALIZED_V1, EwmaConfig
from norn.realized import classify, session_inputs
from norn.volatility.ewma import (
    INITIAL,
    EwmaState,
    advance,
    ewma_path,
    horizon_variance,
)

LAM = EWMA_V1.ewma_lambda


def _returns(seed: int, size: int, missing: float = 0.1) -> np.ndarray:
    rng = np.random.default_rng(seed)
    x = rng.standard_normal(size) * 0.015
    x[rng.random(size) < missing] = np.nan
    return x


def _stepwise(x: np.ndarray, config: EwmaConfig = EWMA_V1) -> tuple[np.ndarray, EwmaState]:
    state = INITIAL
    out = []
    for v in x:
        state = advance(state, float(v), config)
        out.append(np.nan if state.variance is None else state.variance)
    return np.array(out), state


def test_the_path_is_the_daily_recursion_bit_for_bit() -> None:
    """The walk-forward driver advances the state a day at a time; a backfill computes a
    history at once. Both must be the same bits, or a chunked backfill drifts."""
    x = _returns(20261207, 2000)
    path = ewma_path(x, EWMA_V1)
    stepwise, state = _stepwise(x)
    assert np.array_equal(path.variance, stepwise, equal_nan=True)
    assert path.state == state


@pytest.mark.parametrize("cut", [1, 30, 62, 63, 64, 500])
def test_a_carried_state_continues_exactly(cut: int) -> None:
    """A run boundary anywhere, before or after the seed, changes nothing."""
    x = _returns(7, 800, missing=0.0)
    whole = ewma_path(x, EWMA_V1)
    first = ewma_path(x[:cut], EWMA_V1)
    second = ewma_path(x[cut:], EWMA_V1, first.state)
    joined = np.concatenate([first.variance, second.variance])
    assert np.array_equal(joined, whole.variance, equal_nan=True)
    assert second.state == whole.state


def test_seeded_at_the_63rd_valid_return_with_the_mean_square() -> None:
    """§5.3: no state before the 63rd valid return; at it, the mean of x² over those 63,
    the 63rd not applied a second time; after it, the recursion."""
    x = _returns(3, 120, missing=0.2)
    valid = np.flatnonzero(~np.isnan(x))
    s63 = int(valid[62])
    path = ewma_path(x, EWMA_V1)
    assert path.seed_index == s63
    assert np.all(np.isnan(path.variance[:s63]))
    seed = math.fsum(float(v) ** 2 for v in x[valid[:63]]) / 63
    assert path.variance[s63] == seed
    nxt = int(valid[63])
    assert np.all(path.variance[s63:nxt] == seed)  # sessions without a return carry it
    assert path.variance[nxt] == LAM * seed + (1 - LAM) * float(x[nxt]) ** 2


def test_a_session_without_a_valid_return_leaves_the_state_unchanged() -> None:
    """§6.4: EWMA's expectation step is the identity across a gap or a screened return."""
    state = EwmaState(2.5e-4)
    assert advance(state, float("nan"), EWMA_V1) is state
    x = _returns(11, 300, missing=0.0)
    x[150:154] = np.nan
    path = ewma_path(x, EWMA_V1).variance
    assert np.all(path[150:154] == path[149])


def test_non_finite_returns_are_refused() -> None:
    with pytest.raises(ValueError):
        advance(INITIAL, float("inf"), EWMA_V1)
    with pytest.raises(ValueError):
        ewma_path(np.array([0.01, -np.inf]), EWMA_V1)
    with pytest.raises(ValueError):
        EwmaState(float("nan"))


def test_the_horizon_is_h_times_the_next_session_variance() -> None:
    """§6.2: a flat term structure, V_t(h) = h σ²_{t+1|t}, every horizon 1 … 252: the sum
    of h equal per-session variances (§2.5)."""
    v = 3.7e-4
    for h in range(1, 253):
        assert horizon_variance(v, h) == h * v
        assert horizon_variance(v, h) == pytest.approx(math.fsum([v] * h), rel=1e-15)
    for bad_h in (0, -1):
        with pytest.raises(ValueError):
            horizon_variance(v, bad_h)
    for bad_v in (0.0, -1e-4, float("nan"), float("inf")):
        with pytest.raises(ValueError):
            horizon_variance(bad_v, 1)


def test_the_day_over_day_ratio_is_never_below_sqrt_lambda_on_the_fixture() -> None:
    """fafnir ADR 0042 §2, ``forecast_ewma_floor``: each EWMA variance ≥ λ × the previous
    day's, σ_{t+1}/σ_t ≥ √λ. Asserted on every security and session of the fixture."""
    source = FixtureSource(READS_DIR)
    calendar = source.table("calendar").to_pylist()
    sessions = sorted(r["date"] for r in calendar if r["is_open"])
    start, end = date(2022, 1, 3), date(2025, 1, 31)
    sessions = [d for d in sessions if start <= d <= end]
    position = {d: i for i, d in enumerate(sessions)}
    rho = np.full(len(sessions), np.nan)
    for r in source.rates(start, end).table.to_pylist():
        if r["rf_return"] is not None and r["date"] in position:
            rho[position[r["date"]]] = math.log1p(r["rf_return"])
    prices = source.prices(start, end).table.to_pylist()
    ids = sorted({r["security_id"] for r in prices})
    checked = 0
    for sid in ids:
        rows = [r for r in prices if r["security_id"] == sid]
        price_rows = {
            "idx": np.array([position[r["trade_date"]] for r in rows]),
            "total_return": np.array([r["total_return"] for r in rows], dtype=object),
            "sessions_spanned": np.array([r["sessions_spanned"] for r in rows], dtype=object),
            "close_adj": np.array([r["close_adj"] for r in rows], dtype=object),
        }
        inputs = session_inputs(sid, len(sessions), price_rows, None, int(price_rows["idx"][0]))
        v = ewma_path(classify(inputs, rho, REALIZED_V1).valid_x, EWMA_V1).variance
        seeded = v[~np.isnan(v)]
        if seeded.size < 2:
            continue
        prev, nxt = seeded[:-1], seeded[1:]
        assert np.all(nxt >= LAM * prev), sid
        assert np.all(np.sqrt(nxt) / np.sqrt(prev) >= math.sqrt(LAM) * (1 - 1e-15)), sid
        checked += 1
    assert checked >= 45
