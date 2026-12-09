"""The long-run anchor V̄ and its peer shrinkage (methodology §6.10; A4-15, norn#55).

Hand-built examples whose every number is worked out below in plain arithmetic: the
own moments about a zero mean and the kurtosis clamp, then a bucket of five whose
shrinkage clamps at s_min, one where a noisy member is shrunk hard without the clamp,
one where τ² is zero, and the rules that leave a security with no peer.
"""

from __future__ import annotations

import math
from datetime import date, timedelta

import numpy as np
import pytest

from norn.errors import FallbackReason
from norn.model import LONG_RUN_V1, LongRunConfig
from norn.volatility.longrun import (
    Anchor,
    LongRunRefusal,
    OwnLongRun,
    anchors,
    own_long_run,
    own_or_refusal,
)

CFG = LONG_RUN_V1
ME = date(2024, 6, 28)
LN2 = math.log(2.0)


def _sessions(n: int) -> list[date]:
    return [ME - timedelta(days=n - 1 - k) for k in range(n)]


def _own(variance: float, n: int = 1000, kurtosis: float = 5.0) -> OwnLongRun:
    return OwnLongRun(n, variance, kurtosis, (kurtosis - 1.0) / n, ME - timedelta(days=n), ME)


def test_the_configuration_is_the_owners() -> None:
    """history_min_lr 63 and peer_min 5 (owner, 2026-12-09); s_min 0.20; k̂ in [3, 30]."""
    assert (CFG.history_min_lr, CFG.peer_min) == (63, 5)
    assert (CFG.shrink_lr_min, CFG.kurtosis_min, CFG.kurtosis_max) == (0.20, 3.0, 30.0)


# ---------------------------------------------------------------------------------------
# The own moments
# ---------------------------------------------------------------------------------------


def test_own_moments_by_hand_about_a_zero_mean() -> None:
    """Eight returns of a and one of 4a, eight times over (72): V = a²·(8 + 16)/9,
    m4 = a⁴·(8 + 256)/9, so k̂ = (264/9)/(24/9)² = 4.125, inside the clamp, and
    v = 3.125/72. The mean is not removed: a demeaned kurtosis would differ."""
    a = 0.01
    x = np.array(([a] * 8 + [4 * a]) * 8)
    got = own_long_run(x, _sessions(x.size), CFG)
    assert isinstance(got, OwnLongRun)
    assert got.n_obs == 72
    assert got.variance == pytest.approx(a * a * 24 / 9, rel=1e-14)
    assert got.kurtosis == pytest.approx(4.125, rel=1e-12)
    assert got.sampling_variance == pytest.approx(3.125 / 72, rel=1e-12)
    assert (got.training_start, got.training_end) == (_sessions(72)[0], ME)


def test_kurtosis_is_clamped_below_at_3_and_above_at_30() -> None:
    """±a alternating has k̂ = 1, clamped to 3 (v = 2/N); one spike of 1 among 63
    returns of 0.001 has k̂ ≈ 64, clamped to 30 (v = 29/N)."""
    flat = np.array([0.01, -0.01] * 32)
    got = own_long_run(flat, _sessions(64), CFG)
    assert isinstance(got, OwnLongRun)
    assert (got.kurtosis, got.sampling_variance) == (3.0, 2.0 / 64)

    spike = np.array([0.001] * 63 + [1.0])
    got = own_long_run(spike, _sessions(64), CFG)
    assert isinstance(got, OwnLongRun)
    assert (got.kurtosis, got.sampling_variance) == (30.0, 29.0 / 64)


def test_only_valid_returns_count_and_the_window_starts_at_the_first() -> None:
    x = np.array([np.nan] * 10 + [0.01, -0.02] * 32 + [np.nan])
    days = _sessions(x.size)
    got = own_long_run(x, days, CFG)
    assert isinstance(got, OwnLongRun)
    assert got.n_obs == 64
    assert got.variance == pytest.approx((0.0001 + 0.0004) / 2, rel=1e-14)
    assert got.training_start == days[10]


def test_short_history_is_refused_before_a_stale_window() -> None:
    x = np.array([np.nan] + [0.01] * 62)
    got = own_long_run(x, _sessions(63), CFG, stale="a stale run")
    assert got == (FallbackReason.SHORT_HISTORY, got[1], 62, _sessions(63)[1])  # type: ignore[index]
    assert "62 valid returns" in got[1]  # type: ignore[index]


def test_a_stale_window_is_refused_and_is_nobodys_peer() -> None:
    x = np.array([0.01, -0.01] * 40)
    got = own_or_refusal(7, x, _sessions(80), CFG, stale="9 zero returns in a row")
    assert isinstance(got, LongRunRefusal)
    assert (got.security_id, got.month_end, got.reason) == (7, ME, FallbackReason.STALE_INPUT)
    assert (got.n_obs, got.detail) == (80, "9 zero returns in a row")


def test_a_zero_variance_is_refused_not_anchored() -> None:
    got = own_long_run(np.zeros(70), _sessions(70), CFG)
    assert isinstance(got, tuple) and got[0] == FallbackReason.NON_FINITE


# ---------------------------------------------------------------------------------------
# The peers and the shrinkage
# ---------------------------------------------------------------------------------------

#: Five members, V = 1e-4 · 2^k for k = 0..4: ln V spaced by ln 2 about ln 4e-4.
FIVE = {100 + k: _own(1e-4 * 2**k) for k in range(5)}
ONE_BUCKET = dict.fromkeys(FIVE, 3)


def test_a_bucket_of_five_shrinks_at_s_min_by_hand() -> None:
    """Median 4e-4. Var(ln V) = (4 + 1 + 0 + 1 + 4)(ln 2)²/4 = 2.5 (ln 2)² ≈ 1.201133,
    every v = (5 − 1)/1000 = 0.004, τ² = 1.197133, s = 0.004/1.201133 ≈ 0.0033,
    clamped to 0.20: V̄(16e-4) = exp(0.8 ln 16e-4 + 0.2 ln 4e-4) = 4e-4 · 4^0.8."""
    got = anchors(ME, FIVE, ONE_BUCKET, CFG)
    tau2 = 2.5 * LN2 * LN2 - 0.004
    for anchor in got.values():
        assert isinstance(anchor, Anchor)
        assert (anchor.bucket, anchor.n_peers, anchor.no_peer) == (3, 5, False)
        assert anchor.peer_variance == pytest.approx(4e-4, rel=1e-15)
        assert anchor.tau2 == pytest.approx(tau2, rel=1e-12)
        assert anchor.intensity == 0.20
    top, bottom, middle = got[104], got[100], got[102]
    assert isinstance(top, Anchor) and isinstance(bottom, Anchor) and isinstance(middle, Anchor)
    assert top.variance == pytest.approx(4e-4 * 4**0.8, rel=1e-12)
    assert bottom.variance == pytest.approx(4e-4 * 0.25**0.8, rel=1e-12)
    assert middle.variance == pytest.approx(4e-4, rel=1e-12)


def test_a_noisy_member_is_shrunk_hard_without_the_clamp_by_hand() -> None:
    """The top member read from 10 returns, k̂ clamped to 30: v = 29/10 = 2.9; mean v
    = (2.9 + 4 · 0.004)/5 = 0.5832, τ² = 1.201133 − 0.5832 ≈ 0.617933, and its
    s = 2.9/(2.9 + 0.617933) ≈ 0.82435. The others keep s = 0.20 (theirs is ≈ 0.0064)."""
    owns = {**FIVE, 104: _own(16e-4, n=10, kurtosis=30.0)}
    got = anchors(ME, owns, ONE_BUCKET, CFG)
    tau2 = 2.5 * LN2 * LN2 - (2.9 + 4 * 0.004) / 5
    s = 2.9 / (2.9 + tau2)
    noisy = got[104]
    assert isinstance(noisy, Anchor)
    assert noisy.tau2 == pytest.approx(tau2, rel=1e-12)
    assert noisy.tau2 == pytest.approx(0.617933, abs=5e-7)
    assert noisy.intensity == pytest.approx(s, rel=1e-12)
    assert noisy.intensity == pytest.approx(0.82435, abs=5e-6)
    assert noisy.variance == pytest.approx(16e-4 ** (1 - s) * 4e-4**s, rel=1e-12)
    other = got[101]
    assert isinstance(other, Anchor) and other.intensity == 0.20


def test_no_dispersion_beyond_the_noise_gives_the_peer_median() -> None:
    """Spread 1% apart and read from 63 returns with k̂ = 30, v = 29/63 dwarfs
    Var(ln V) ≈ 2.5e-4: τ² = 0, s = 1, V̄ = V^peer (1.02e-4)."""
    owns = {200 + k: _own(1e-4 * (1 + 0.01 * k), n=63, kurtosis=30.0) for k in range(5)}
    got = anchors(ME, owns, dict.fromkeys(owns, 1), CFG)
    for anchor in got.values():
        assert isinstance(anchor, Anchor)
        assert (anchor.tau2, anchor.intensity) == (0.0, 1.0)
        assert anchor.variance == pytest.approx(1.02e-4, rel=1e-14)


def test_an_even_bucket_takes_the_mean_of_the_middle_two_in_levels() -> None:
    owns = {**FIVE, 105: _own(32e-4)}
    got = anchors(ME, owns, dict.fromkeys(owns, 2), CFG)
    anchor = got[100]
    assert isinstance(anchor, Anchor)
    assert anchor.n_peers == 6
    assert anchor.peer_variance == pytest.approx((4e-4 + 8e-4) / 2, rel=1e-15)


def test_fewer_than_peer_min_members_leave_no_peer() -> None:
    four = {k: v for k, v in FIVE.items() if k != 104}
    got = anchors(ME, four, dict.fromkeys(four, 3), CFG)
    for sid, anchor in got.items():
        assert isinstance(anchor, Anchor)
        assert (anchor.no_peer, anchor.n_peers, anchor.intensity) == (True, 4, 0.0)
        assert (anchor.peer_variance, anchor.tau2) == (None, None)
        assert anchor.variance == four[sid].variance


def test_a_refused_member_is_not_a_peer_and_its_refusal_passes_through() -> None:
    refused = LongRunRefusal(104, ME, FallbackReason.STALE_INPUT, "stale", 80, None, ME)
    owns: dict[int, OwnLongRun | LongRunRefusal] = {**FIVE, 104: refused}
    got = anchors(ME, owns, ONE_BUCKET, CFG)
    assert got[104] is refused
    first = got[100]
    assert isinstance(first, Anchor)
    assert (first.no_peer, first.n_peers) == (True, 4)


def test_a_security_outside_every_bucket_has_no_peer() -> None:
    owns = {**FIVE, 900: _own(9e-4)}
    got = anchors(ME, owns, ONE_BUCKET, CFG, security_ids=[900, 101])
    assert sorted(got) == [101, 900]
    fund = got[900]
    assert isinstance(fund, Anchor)
    assert (fund.bucket, fund.n_peers, fund.no_peer, fund.variance) == (None, 0, True, 9e-4)
    member = got[101]
    assert isinstance(member, Anchor) and not member.no_peer


def test_a_member_without_moments_is_refused_rather_than_left_out() -> None:
    """A median over the members that happened to be read is not the bucket's."""
    owns = {k: v for k, v in FIVE.items() if k != 102}
    with pytest.raises(ValueError, match="member 102 has no long-run moments"):
        anchors(ME, owns, ONE_BUCKET, CFG)


def test_peer_min_is_the_configurations() -> None:
    four = {k: v for k, v in FIVE.items() if k != 104}
    loose = LongRunConfig(0.20, 3.0, 30.0, 63, 4)
    got = anchors(ME, four, dict.fromkeys(four, 3), loose)
    assert all(isinstance(a, Anchor) and not a.no_peer for a in got.values())
