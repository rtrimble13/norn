"""The EWMA volatility state, the benchmark (ADR 0003, ADR 0005; methodology §5.3, §6.2,
§6.4).

The recursion, zero mean, λ = ``ewma_lambda`` (RiskMetrics 1996)::

    σ²_{t+1|t} = λ σ²_{t|t−1} + (1 − λ) x_t²

with x_t the excess log return of methodology §2.3. The state stored for origin t is
σ²_{t+1|t}, the next-session variance, as for every model (§6.4).

**Initialisation** (§5.3). The state is seeded at the session of the ``ewma_seed_n``-th
(63rd) valid one-session return: σ²_{s₆₃+1} is the mean of x² over those 63 returns,
and the 63rd return is not applied a second time through the recursion. Before it there
is no state, and no value (ADR 0005, fallback step 3). The mean is ``math.fsum`` of the
squares divided by their count: exactly rounded, so the state carried day by day
(:func:`advance`) and the state computed over a history (:func:`ewma_path`) are the same
bits.

**Sessions without a valid return** (no bar, a gap or a screened return, a NULL
``rf_return``: §3.2–§3.3) leave the state unchanged (§6.4: EWMA's expectation step is
the identity). A caller marks them NaN.

**The term structure** is flat (§6.2): V_t(h) = h · σ²_{t+1|t}. The benchmark is never
capped or blended.

**The floor.** Every update is λσ² plus a non-negative term, so each day's variance is
at least λ times the previous day's: σ_{t+1}/σ_t ≥ √λ, the property fafnir's
``forecast_ewma_floor`` check holds the loaded rows to (fafnir ADR 0042 §2). The test
suite asserts it on the golden fixture; in float64 it holds exactly, since rounding a
sum of non-negative terms never falls below either term.

The walk-forward driver (A4-10) carries an :class:`EwmaState` from one origin to the
next with :func:`advance`; a backfill computes a history with :func:`ewma_path`,
optionally from a carried state.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray
from scipy import signal

from norn.model import EwmaConfig

FloatArray = NDArray[np.float64]


@dataclass(frozen=True)
class EwmaState:
    """The EWMA state at the close of a session.

    ``variance`` is σ²_{t+1|t}, or ``None`` before the seed; ``warmup`` holds the x² of
    the valid returns seen before the seed (fewer than ``ewma_seed_n``), so that a
    state carried across a run boundary seeds exactly as one long run would.
    """

    variance: float | None
    warmup: tuple[float, ...] = ()

    def __post_init__(self) -> None:
        if self.variance is not None:
            if self.warmup:
                raise ValueError("a seeded EWMA state carries no warm-up returns")
            if not (math.isfinite(self.variance) and self.variance >= 0.0):
                raise ValueError(f"an EWMA variance must be finite and >= 0: {self.variance!r}")
        if not all(math.isfinite(v) and v >= 0.0 for v in self.warmup):
            raise ValueError("warm-up squares must be finite and >= 0")

    @property
    def seeded(self) -> bool:
        """Whether the state exists: ``ewma_seed_n`` valid returns have been seen."""
        return self.variance is not None


#: The state before any return: nothing seen.
INITIAL = EwmaState(None)


def _check_return(x: float) -> bool:
    """Whether ``x`` is a valid return (finite); NaN marks a session without one."""
    if math.isnan(x):
        return False
    if not math.isfinite(x):
        raise ValueError(f"an excess log return must be finite or NaN (none): {x!r}")
    return True


def advance(state: EwmaState, x: float, config: EwmaConfig) -> EwmaState:
    """The state at the close of the next session, given its excess log return ``x``
    (NaN when the session has no valid one-session return: the state is unchanged)."""
    if not _check_return(x):
        return state
    x2 = x * x
    if state.variance is None:
        warmup = (*state.warmup, x2)
        if len(warmup) >= config.ewma_seed_n:
            return EwmaState(math.fsum(warmup) / len(warmup))
        return EwmaState(None, warmup)
    lam = config.ewma_lambda
    return EwmaState(lam * state.variance + (1.0 - lam) * x2)


@dataclass(frozen=True)
class EwmaPath:
    """σ²_{s+1|s} at the close of every session s of a history, and the final state.

    ``variance[s]`` is NaN before the seed. ``seed_index`` is the session the state was
    seeded on, or ``None`` if it was seeded before the history began, or is not yet.
    """

    variance: FloatArray
    state: EwmaState
    seed_index: int | None


def ewma_path(x: FloatArray, config: EwmaConfig, state: EwmaState = INITIAL) -> EwmaPath:
    """The state at every session of ``x`` (one value per session, NaN where none),
    starting from ``state`` (carried from the session before ``x[0]``).

    The same numbers as calling :func:`advance` session by session, bit for bit: the
    seed is the same ``fsum``, and after it ``scipy.signal.lfilter`` evaluates
    (1 − λ)x² + λσ² in the same floating-point operations as :func:`advance`.
    """
    x = np.asarray(x, dtype=np.float64)
    if x.ndim != 1:
        raise ValueError("ewma_path needs a 1-D array of returns")
    if np.any(np.isinf(x)):
        raise ValueError("an excess log return must be finite or NaN (none)")
    out = np.full(x.size, np.nan)
    valid = np.flatnonzero(~np.isnan(x))
    x2 = x[valid] * x[valid]
    seed_index: int | None = None
    variance = state.variance
    start = 0  # the first valid return the recursion applies
    if variance is None:
        need = config.ewma_seed_n - len(state.warmup)
        if valid.size < need:
            return EwmaPath(out, EwmaState(None, (*state.warmup, *map(float, x2))), None)
        variance = math.fsum((*state.warmup, *map(float, x2[:need]))) / config.ewma_seed_n
        seed_index = int(valid[need - 1])
        start = need
    lam = config.ewma_lambda
    after = np.empty(valid.size - start + 1)
    after[0] = variance
    if valid.size > start:
        after[1:] = signal.lfilter([1.0 - lam], [1.0, -lam], x2[start:], zi=[lam * variance])[0]
    # The state after the k-th applied return holds until the next one; every applied
    # return lies after the seed session, so the count there is zero.
    applied = np.zeros(x.size, dtype=np.int64)
    applied[valid[start:]] = 1
    count = np.cumsum(applied)
    first = 0 if seed_index is None else seed_index
    out[first:] = after[count[first:]]
    return EwmaPath(out, EwmaState(float(after[-1])), seed_index)


def horizon_variance(next_variance: float, h: int) -> float:
    """V_t(h) = h · σ²_{t+1|t}: the flat term structure (methodology §6.2).

    Refused for a horizon below one session, and for a state that is not finite and
    positive (ADR 0005 step 3: no value, never a zero forecast).
    """
    if not isinstance(h, int) or isinstance(h, bool) or h < 1:
        raise ValueError(f"a horizon is a positive number of sessions: {h!r}")
    if not (math.isfinite(next_variance) and next_variance > 0.0):
        raise ValueError(f"no EWMA horizon from a state of {next_variance!r}")
    return h * next_variance
