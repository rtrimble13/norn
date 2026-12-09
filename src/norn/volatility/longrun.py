"""The long-run anchor V̄ and its peer shrinkage (methodology §6.10; A4-15, norn#55).

At each month-end t_m, per security, from the fit window's valid one-session excess log
returns x (the same window as the refits, §6.9; an aggregate's window expands from its
first return, ``lr_window_aggregate``):

- V^LR_i = (1/N_i) ∑ x², the own long-run variance (zero mean, as §5.2), with
  N_i ≥ ``history_min_lr`` valid returns (else ``short_history``);
- k̂_i = ((1/N_i) ∑ x⁴) / (V^LR_i)², the sample kurtosis about the same zero mean,
  clamped to [``kurtosis_min``, ``kurtosis_max``] = [3, 30], and
  v_i = (k̂_i − 1)/N_i, the delta-method sampling variance of ln V^LR_i;
- the peers are the members of the security's size bucket at the review of t_m (as
  known at its close, §4.3) that have a V^LR, the security itself included. With at
  least ``peer_min`` of them: V^peer is the median of their V^LR (in levels; the mean
  of the middle two for an even count), τ² = max(0, Var(ln V^LR) − mean(v)) with the
  sample variance (divisor n − 1), and s_i = v_i/(v_i + τ²) clamped to
  [``shrink_lr_min``, 1] (τ² = 0 gives s_i = 1);
- ln V̄_i = (1 − s_i) ln V^LR_i + s_i ln V^peer.

A security outside every bucket (an ETF, a fund, a secondary class, a stock that is not
a member at the review) or in a bucket short of ``peer_min`` takes s_i = 0, V̄ = V^LR,
flagged ``no_peer``; so does an aggregate. A window holding a stale price (more than
``stale_run_max`` zero returns in a row, §3.4) is refused ``stale_input``, as its refits
are: its V^LR is not the security's, and it is nobody's peer. Sums are
:func:`math.fsum`, so the anchor does not depend on summation order or on the Python
version.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import date

import numpy as np
from numpy.typing import NDArray

from norn.errors import FallbackReason
from norn.model import LongRunConfig

FloatArray = NDArray[np.float64]


@dataclass(frozen=True)
class OwnLongRun:
    """A security's own long-run moments at one month-end."""

    n_obs: int
    variance: float  # V^LR
    kurtosis: float  # k̂, clamped
    sampling_variance: float  # v = (k̂ − 1)/N
    training_start: date  # the first valid return in the window
    training_end: date  # the month-end


@dataclass(frozen=True)
class LongRunRefusal:
    """No V̄ for a security at a month-end, and why (ADR 0005's codes)."""

    security_id: int
    month_end: date
    reason: FallbackReason
    detail: str
    n_obs: int
    training_start: date | None
    training_end: date


@dataclass(frozen=True)
class Anchor:
    """V̄ for a security at a month-end, with everything it was computed from."""

    security_id: int
    month_end: date
    own: OwnLongRun
    bucket: int | None
    n_peers: int
    peer_variance: float | None  # V^peer
    tau2: float | None
    intensity: float  # s
    variance: float  # V̄
    no_peer: bool


AnchorResult = Anchor | LongRunRefusal


def own_long_run(
    x: FloatArray,
    sessions: Sequence[date],
    config: LongRunConfig,
    stale: str | None = None,
) -> OwnLongRun | tuple[FallbackReason, str, int, date | None]:
    """V^LR, k̂ and v from the window's excess log returns ``x`` (NaN where a return is
    not valid), ``sessions`` its dates, the last the month-end. ``stale`` is why the
    window holds a stale price, or None. A refusal is returned as (reason, detail,
    n_obs, training_start)."""
    if x.ndim != 1 or x.size != len(sessions) or x.size == 0:
        raise ValueError("own_long_run: one return a session, and at least one session")
    valid = ~np.isnan(x)
    n = int(valid.sum())
    first = sessions[int(np.flatnonzero(valid)[0])] if n else None
    if n < config.history_min_lr:
        why = f"{n} valid returns in the window, under history_min_lr = {config.history_min_lr}"
        return FallbackReason.SHORT_HISTORY, why, n, first
    if stale is not None:
        return FallbackReason.STALE_INPUT, stale, n, first
    sq = np.square(x[valid])
    variance = math.fsum(sq.tolist()) / n
    if not (math.isfinite(variance) and variance > 0.0):
        return FallbackReason.NON_FINITE, f"V^LR = {variance!r}, not positive and finite", n, first
    raw = (math.fsum(np.square(sq).tolist()) / n) / (variance * variance)
    if not math.isfinite(raw):
        return FallbackReason.NON_FINITE, f"the sample kurtosis {raw!r} is not finite", n, first
    kurtosis = min(max(raw, config.kurtosis_min), config.kurtosis_max)
    assert first is not None
    return OwnLongRun(n, variance, kurtosis, (kurtosis - 1.0) / n, first, sessions[-1])


@dataclass(frozen=True)
class _Peers:
    n: int
    variance: float | None
    tau2: float | None


def _peers(owns: Sequence[OwnLongRun], config: LongRunConfig) -> _Peers:
    n = len(owns)
    if n < config.peer_min:
        return _Peers(n, None, None)
    levels = [o.variance for o in owns]
    logs = [math.log(v) for v in levels]
    mean = math.fsum(logs) / n
    var_ln = math.fsum((v - mean) ** 2 for v in logs) / (n - 1)
    noise = math.fsum(o.sampling_variance for o in owns) / n
    return _Peers(n, float(np.median(np.array(levels))), max(0.0, var_ln - noise))


def anchors(
    month_end: date,
    owns: Mapping[int, OwnLongRun | LongRunRefusal],
    buckets: Mapping[int, int],
    config: LongRunConfig,
    security_ids: Sequence[int] | None = None,
) -> dict[int, AnchorResult]:
    """V̄ at ``month_end`` for ``security_ids`` (every security of ``owns`` if None).

    ``owns`` holds every security's own moments or refusal: those of every bucket member
    above all, since they are the peers. ``buckets`` maps each member at the month-end's
    review to its size bucket; a security not in it has no peer.
    """
    members: dict[int, list[OwnLongRun]] = {}
    for sid in sorted(buckets):
        if sid not in owns:
            raise ValueError(f"size-bucket member {sid} has no long-run moments on {month_end}")
        own = owns[sid]
        if isinstance(own, OwnLongRun):
            members.setdefault(buckets[sid], []).append(own)
    peers = {b: _peers(o, config) for b, o in members.items()}
    out: dict[int, AnchorResult] = {}
    for sid in sorted(owns) if security_ids is None else sorted(set(security_ids)):
        own = owns[sid]
        if isinstance(own, LongRunRefusal):
            out[sid] = own
            continue
        bucket = buckets.get(sid)
        group = peers.get(bucket) if bucket is not None else None
        if group is None or group.variance is None:
            n = 0 if group is None else group.n
            out[sid] = Anchor(sid, month_end, own, bucket, n, None, None, 0.0, own.variance, True)
            continue
        assert group.tau2 is not None
        v = own.sampling_variance
        s = 1.0 if group.tau2 == 0.0 else v / (v + group.tau2)
        s = min(1.0, max(config.shrink_lr_min, s))
        log_vbar = (1.0 - s) * math.log(own.variance) + s * math.log(group.variance)
        out[sid] = Anchor(
            sid,
            month_end,
            own,
            bucket,
            group.n,
            group.variance,
            group.tau2,
            s,
            math.exp(log_vbar),
            False,
        )
    return out


def refusal(
    security_id: int,
    month_end: date,
    refused: tuple[FallbackReason, str, int, date | None],
) -> LongRunRefusal:
    reason, detail, n_obs, start = refused
    return LongRunRefusal(security_id, month_end, reason, detail, n_obs, start, month_end)


def own_or_refusal(
    security_id: int,
    x: FloatArray,
    sessions: Sequence[date],
    config: LongRunConfig,
    stale: str | None = None,
) -> OwnLongRun | LongRunRefusal:
    """:func:`own_long_run`, a refusal named for ``security_id`` at the last session."""
    got = own_long_run(x, sessions, config, stale)
    return got if isinstance(got, OwnLongRun) else refusal(security_id, sessions[-1], got)
