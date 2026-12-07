"""Simulated GARCH-t and GJR-skew-t series with known truth, for the GARCH tests.

Independent of the code under test where it matters: Student t draws come from
NumPy, Hansen skew-t draws from ``arch``'s inverse distribution function (not norn's),
and the recursion is written out here. Every draw takes a fixed seed (CLAUDE.md,
invariant 10).
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from arch.univariate import SkewStudent

FloatArray = np.ndarray


@dataclass(frozen=True)
class Truth:
    mu: float
    omega: float
    alpha: float
    gamma: float
    beta: float
    nu: float
    zeta: float | None  # None: a symmetric Student t


def standardized_draws(truth: Truth, n: int, rng: np.random.Generator) -> FloatArray:
    """n draws of z, mean 0 and variance 1, from the truth's law."""
    if truth.zeta is None:
        return rng.standard_t(truth.nu, n) / np.sqrt(truth.nu / (truth.nu - 2.0))
    return np.asarray(SkewStudent().ppf(rng.random(n), [truth.nu, truth.zeta]))


def two_piece_draws(truth: Truth, n: int, rng: np.random.Generator) -> FloatArray:
    """n draws of Hansen's skewed t by its two-piece construction (fast; no ppf).

    With T a Student t(ν): u = −(1 − ζ)|T| with probability (1 − ζ)/2, else (1 + ζ)|T|,
    and z = (u·√((ν − 2)/ν) − A)/b, A and b Hansen's constants. The same law as arch's
    inverse distribution function (its ``ppf`` is this construction inverted).
    """
    assert truth.zeta is not None
    nu, zeta = truth.nu, truth.zeta
    c = math.exp(math.lgamma((nu + 1) / 2) - math.lgamma(nu / 2)) / math.sqrt(math.pi * (nu - 2))
    a = 4 * zeta * c * (nu - 2) / (nu - 1)
    b = math.sqrt(1 + 3 * zeta * zeta - a * a)
    t = np.abs(rng.standard_t(nu, n))
    left = rng.random(n) < (1 - zeta) / 2
    u = np.where(left, -(1 - zeta) * t, (1 + zeta) * t)
    return (u * math.sqrt((nu - 2) / nu) - a) / b


def simulate(
    truth: Truth, n: int, seed: int, kappa: float, burn: int = 1000
) -> tuple[FloatArray, FloatArray, float]:
    """x_1 … x_n, their true conditional variances σ²_t, and σ²_{n+1|n}.

    The recursion starts at the long-run variance ω/(1 − α − β − γκ) and runs
    ``burn`` sessions before the returns kept.
    """
    rng = np.random.default_rng(seed)
    z = standardized_draws(truth, n + burn, rng)
    s2 = truth.omega / (1.0 - truth.alpha - truth.beta - truth.gamma * kappa)
    x = np.empty(n + burn)
    v = np.empty(n + burn)
    for t in range(n + burn):
        v[t] = s2
        e = np.sqrt(s2) * z[t]
        x[t] = truth.mu + e
        s2 = truth.omega + (truth.alpha + truth.gamma * (e < 0.0)) * e * e + truth.beta * s2
    return x[burn:], v[burn:], float(s2)


def sessions(n: int, start: str = "2010-01-04") -> np.ndarray:
    """n consecutive datetime64[D] days standing in for XNYS sessions."""
    first = np.datetime64(start, "D")
    return first + np.arange(n).astype("timedelta64[D]")
