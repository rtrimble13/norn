"""The asset-class covariance: Ledoit–Wolf and EWMA, positive semi-definite or refused
(ADR 0003, ADR 0004; methodology §8.7).

Built at A5-4 (norn#22). Over the classes present at an origin except cash (the
risk-free asset), from the monthly log total returns of
:func:`norn.cma.asset_class_returns`:

- **Who is in it.** A present class with fewer than ``cov_min_months`` returns up to the
  origin is excluded and listed (``short_history``). The window is common: from the
  latest first return among the classes kept, to the origin, without the months in
  which any of them has none (each dropped month counted, never filled). Fewer than
  ``cov_min_months`` such months, or no class kept, and no matrix is made at the origin
  (``short_window``, ``no_class``), listed.
- **Ledoit–Wolf (2004), constant correlation, the benchmark (ADR 0003):** demeaned
  returns y, the sample S with divisor T, the mean sample correlation r̄, the target
  F (f_ii = s_ii, f_ij = r̄√(s_ii s_jj)) and Σ̂ = δ*F + (1 − δ*)S with
  δ* = max(0, min(1, (π̂ − ρ̂)/(γ̂T))), the intensity as §8.7 writes it. With one class F
  is S, γ̂ is 0, and δ* is 0.
- **EWMA, the challenger:** finite-window and normalized over the T months, the latest
  weighted 1 and each earlier λ times the next; demeaned with the same weights. No seed.
- **PSD, refused not repaired:** the symmetrized matrix needs its smallest eigenvalue at
  least −``psd_tol`` × its largest, and every variance positive. A sample or EWMA
  covariance is a weighted Gram matrix, PSD by construction, so a matrix that fails is a
  defect, not data: it is refused with exit 4 (:class:`CovarianceNotPsd`) and never
  eigenvalue-clipped.

**Units.** The matrices are covariances of **monthly** log returns, as fafnir stores them
(``forecast.asset_class_covariance``: "a reader annualizes by x12"); §8.7's annualized
matrix is :func:`annualized`, 12 × the monthly one, for the CMA tables and the
reverse-optimization cross-check (§8.8).

**Packed.** :func:`pack_upper` writes the upper triangle row-major in class order,
(0,0), (0,1) … (0,n−1), (1,1) …, n(n+1)/2 values, the order fafnir's ``packed_upper``
holds.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import date
from typing import Literal

import numpy as np
from numpy.typing import NDArray

from norn.errors import CovarianceRefusal, InputError, OutputInvariantError
from norn.model import ASSET_CLASSES_V1, COVARIANCE_V1, AssetClassesConfig, CovarianceConfig

FloatArray = NDArray[np.float64]
Method = Literal["lw", "ewma"]
METHODS: tuple[Method, ...] = ("lw", "ewma")
_MONTHS_PER_YEAR = 12


class CovarianceNotPsd(OutputInvariantError):
    """A covariance that is not positive semi-definite: refused, never repaired."""

    code = "covariance_not_psd"


# ---------------------------------------------------------------------------------------
# The estimators, on a T × N array of monthly log returns with no gap
# ---------------------------------------------------------------------------------------


def _returns(y: FloatArray) -> FloatArray:
    y = np.asarray(y, dtype=np.float64)
    if y.ndim != 2 or y.shape[0] < 2 or y.shape[1] < 1:
        raise InputError(f"a covariance needs T ≥ 2 months of N ≥ 1 classes, not {y.shape}")
    if not np.all(np.isfinite(y)):
        raise InputError("a covariance's returns hold a value that is not finite")
    return y


def sample_covariance(y: FloatArray) -> FloatArray:
    """S: the covariance of the demeaned returns, divisor T (§8.7)."""
    y = _returns(y)
    d = y - y.mean(axis=0)
    out: FloatArray = (d.T @ d) / y.shape[0]
    return out


def ledoit_wolf(y: FloatArray) -> tuple[FloatArray, float]:
    """Ledoit and Wolf's (2004) shrinkage toward constant correlation, §8.7's formulas:
    the shrunk matrix and the intensity δ*."""
    y = _returns(y)
    t, n = y.shape
    d = y - y.mean(axis=0)
    s = (d.T @ d) / t
    var = np.diag(s)
    if np.any(var <= 0.0):
        raise InputError("a class's returns do not vary over the window: no correlation")
    sd = np.sqrt(var)
    if n == 1:
        return s.copy(), 0.0
    corr = s / np.outer(sd, sd)
    rbar = (corr.sum() - n) / (n * (n - 1))
    f = rbar * np.outer(sd, sd)
    np.fill_diagonal(f, var)
    # π̂_ij = (1/T) ∑_t (y_it y_jt − s_ij)²
    prod = d[:, :, None] * d[:, None, :]  # T × N × N
    dev = prod - s[None, :, :]
    pi_mat = (dev**2).mean(axis=0)
    pi_hat = float(pi_mat.sum())
    gamma_hat = float(((f - s) ** 2).sum())
    # θ̂_ii,ij = (1/T) ∑_t (y_it² − s_ii)(y_it y_jt − s_ij): theta[i, j] below.
    sq = d**2 - var[None, :]  # T × N
    theta = (sq[:, :, None] * dev).mean(axis=0)  # [i, j] = θ̂_ii,ij
    ratio = sd[None, :] / sd[:, None]  # [i, j] = √(s_jj / s_ii)
    off = ratio * theta + ratio.T * theta.T
    np.fill_diagonal(off, 0.0)
    rho_hat = float(np.trace(pi_mat) + (rbar / 2.0) * off.sum())
    # γ̂ is 0 only when the sample already has constant correlation: nothing to shrink.
    raw = 0.0 if gamma_hat == 0.0 else (pi_hat - rho_hat) / (gamma_hat * t)
    delta = max(0.0, min(1.0, raw))
    return delta * f + (1.0 - delta) * s, float(delta)


def ewma_covariance(y: FloatArray, lam: float) -> FloatArray:
    """The finite-window, normalized EWMA covariance (§8.7): weights λ^j on the month j
    before the last, divided by their sum, demeaned with the same weights."""
    y = _returns(y)
    if not 0.0 < lam < 1.0:
        raise InputError(f"an EWMA decay of {lam!r} is not in (0, 1)")
    t = y.shape[0]
    w = lam ** np.arange(t - 1, -1, -1, dtype=np.float64)  # the last month weighs 1
    w /= w.sum()
    d = y - w @ y
    out: FloatArray = (d * w[:, None]).T @ d
    return out


def annualized(monthly: FloatArray) -> FloatArray:
    """§8.7's annualized matrix: 12 × the monthly covariance."""
    return _MONTHS_PER_YEAR * np.asarray(monthly, dtype=np.float64)


def check_psd(matrix: FloatArray, config: CovarianceConfig = COVARIANCE_V1) -> float:
    """The smallest eigenvalue of the symmetrized ``matrix``, if it is positive
    semi-definite within ``psd_tol`` and every variance is positive; otherwise
    :class:`CovarianceNotPsd` (exit 4). Nothing is clipped or repaired."""
    m = np.asarray(matrix, dtype=np.float64)
    if m.ndim != 2 or m.shape[0] != m.shape[1] or m.shape[0] < 1:
        raise CovarianceNotPsd(f"a covariance must be a square matrix, not {m.shape}")
    if not np.all(np.isfinite(m)):
        raise CovarianceNotPsd("a covariance holds a value that is not finite")
    sym = (m + m.T) / 2.0
    if np.max(np.abs(m - sym)) > 1e-12 * max(1.0, float(np.max(np.abs(m)))):
        raise CovarianceNotPsd("a covariance is not symmetric")
    if np.any(np.diag(sym) <= 0.0):
        raise CovarianceNotPsd("a covariance has a variance that is not positive")
    eig = np.linalg.eigvalsh(sym)
    lo, hi = float(eig[0]), float(eig[-1])
    if lo < -config.psd_tol * hi:
        raise CovarianceNotPsd(
            f"a covariance is not positive semi-definite: smallest eigenvalue {lo:.3e}, "
            f"largest {hi:.3e}, tolerance {config.psd_tol:g} (refused, never repaired)",
            min_eig=lo,
            max_eig=hi,
        )
    return lo


def pack_upper(matrix: FloatArray) -> tuple[float, ...]:
    """The upper triangle, row-major: (0,0), (0,1) … (0,n−1), (1,1) …"""
    m = np.asarray(matrix, dtype=np.float64)
    n = m.shape[0]
    return tuple(float(m[i, j]) for i in range(n) for j in range(i, n))


def unpack_upper(packed: Sequence[float], n: int) -> FloatArray:
    """The symmetric n × n matrix :func:`pack_upper` packed."""
    if len(packed) != n * (n + 1) // 2:
        raise ValueError(f"{len(packed)} values do not pack an {n} × {n} triangle")
    m = np.empty((n, n), dtype=np.float64)
    k = 0
    for i in range(n):
        for j in range(i, n):
            m[i, j] = m[j, i] = packed[k]
            k += 1
    return m


# ---------------------------------------------------------------------------------------
# An origin's matrices, from the classes' monthly returns
# ---------------------------------------------------------------------------------------


@dataclass(frozen=True)
class Excluded:
    """A present class left out of an origin's covariance, with its reason."""

    code: str
    reason: CovarianceRefusal
    detail: str


@dataclass(frozen=True)
class OriginCovariance:
    """An origin's two matrices over ``classes`` (in class order), or none and why.

    ``monthly[method]``: the covariance of monthly log returns; ``shrinkage``: the
    Ledoit–Wolf intensity; ``min_eig[method]``: the smallest eigenvalue. ``window`` the
    common months used, ``dropped`` the months in the span without a return for some
    class kept. ``refused`` is None when the matrices were made."""

    origin: date
    classes: tuple[str, ...]
    window: tuple[date, ...]
    dropped: tuple[date, ...]
    excluded: tuple[Excluded, ...]
    refused: CovarianceRefusal | None
    monthly: dict[str, FloatArray]
    shrinkage: float | None
    min_eig: dict[str, float]

    @property
    def n_months(self) -> int:
        return len(self.window)


def origin_covariance(
    origin: date,
    returns: dict[str, tuple[tuple[date, ...], FloatArray]],
    present: Sequence[str],
    config: CovarianceConfig = COVARIANCE_V1,
    classes: AssetClassesConfig = ASSET_CLASSES_V1,
) -> OriginCovariance:
    """The covariance at month-end ``origin``.

    ``returns``: each class's monthly log returns, month-ends increasing, NaN where a
    month has none; only those dated on or before ``origin`` are read. ``present``: the
    classes present at the origin (:func:`norn.cma.class_state`). Cash is never in it.
    """
    cash = {c.code for c in classes.classes if c.proxy == "dtb3"}
    order = [c.code for c in classes.classes]
    unknown = sorted(set(present) - set(order))
    if unknown:
        raise InputError(f"the covariance names classes the configuration does not: {unknown}")
    wanted = [c for c in order if c in set(present) and c not in cash]
    kept: list[str] = []
    excluded: list[Excluded] = []
    series: dict[str, dict[date, float]] = {}
    for code in wanted:
        if code not in returns:
            raise InputError(f"the covariance has no returns for the present class {code}")
        months, r = returns[code]
        if len(months) != len(r) or list(months) != sorted(set(months)):
            raise InputError(f"{code}'s month-ends are not increasing, one return each")
        upto = {m: float(v) for m, v in zip(months, r, strict=True) if m <= origin}
        have = {m: v for m, v in upto.items() if not math.isnan(v)}
        if len(have) < config.cov_min_months:
            excluded.append(
                Excluded(
                    code,
                    CovarianceRefusal.SHORT_HISTORY,
                    f"{len(have)} monthly returns up to {origin}, under {config.cov_min_months}",
                )
            )
            continue
        kept.append(code)
        series[code] = upto

    def none(
        reason: CovarianceRefusal, window: Sequence[date] = (), dropped: Sequence[date] = ()
    ) -> OriginCovariance:
        return OriginCovariance(
            origin, tuple(kept), tuple(window), tuple(dropped), tuple(excluded), reason, {},
            None, {},
        )  # fmt: skip

    if not kept:
        return none(CovarianceRefusal.NO_CLASS)
    start = max(min(m for m, v in series[c].items() if not math.isnan(v)) for c in kept)
    span = sorted({m for c in kept for m in series[c] if m >= start})
    window = [m for m in span if all(not math.isnan(series[c].get(m, math.nan)) for c in kept)]
    dropped = [m for m in span if m not in set(window)]
    if len(window) < config.cov_min_months:
        return none(CovarianceRefusal.SHORT_WINDOW, window, dropped)
    y = np.array([[series[c][m] for c in kept] for m in window], dtype=np.float64)
    lw, delta = ledoit_wolf(y)
    ewma = ewma_covariance(y, config.cov_ewma_lambda)
    monthly = {"lw": lw, "ewma": ewma}
    min_eig = {k: check_psd(v, config) for k, v in monthly.items()}
    return OriginCovariance(
        origin, tuple(kept), tuple(window), tuple(dropped), tuple(excluded), None, monthly,
        delta, min_eig,
    )  # fmt: skip


#: The series of each method (fafnir's ``forecast.asset_class_covariance.series_id``):
#: Ledoit–Wolf the benchmark, EWMA the challenger (ADR 0003).
SERIES_CODES: dict[Method, str] = {"lw": "ac_cov_lw", "ewma": "ac_cov_ewma"}


def covariance_rows(result: OriginCovariance, run_id: str) -> list[dict[str, object]]:
    """``asset_class_covariance``'s rows for one origin
    (:mod:`norn.artifacts.datasets`): per method, one row per cell of the packed upper
    triangle, ``position`` its index in the packing. None when no matrix was made."""
    if result.refused is not None:
        return []
    n = len(result.classes)
    rows: list[dict[str, object]] = []
    for method in METHODS:
        packed = pack_upper(result.monthly[method])
        k = 0
        for i in range(n):
            for j in range(i, n):
                rows.append(
                    {
                        "series_code": SERIES_CODES[method],
                        "origin_date": result.origin,
                        "position": k,
                        "row_class_code": result.classes[i],
                        "col_class_code": result.classes[j],
                        "value": packed[k],
                        "n_classes": n,
                        "n_months": result.n_months,
                        "shrinkage": result.shrinkage if method == "lw" else None,
                        "psd_min_eig": result.min_eig[method],
                        "run_id": run_id,
                    }
                )
                k += 1
    return rows
