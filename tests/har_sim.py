"""A simulated HAR process with known truth, and its population regressions, for the
HAR recovery test (A4-11's HAR part; test strategy 1).

The process is Corsi's (2009) HAR in its conditional-mean form, with a positive,
multiplicative innovation so that every realized measure is positive::

    σ²_{t+1} = b₀ + b_d RV_t + b_w RV^(w)_t + b_m RV^(m)_t
    RV_{t+1} = σ²_{t+1} η_{t+1},   η ~ Gamma(k, 1/k)  (mean 1, variance 1/k)

so E[RV_{t+1} | F_t] is exactly the h = 1 regression. It is an AR(22) in RV with
coefficients a_1 = b_d + b_w/5 + b_m/22, a_2…a_5 = b_w/5 + b_m/22,
a_6…a_22 = b_m/22, and martingale-difference innovations u_t = σ²_t(η_t − 1).

**Population regressions at every horizon.** The direct regression at h > 1 regresses
the mean of RV over the next h sessions on the three components; its population
coefficients are the linear projection, computed here exactly from RV's
autocovariances: the Yule–Walker equations give γ(k) up to the innovation variance
s² = Var(u), and s² = (1/k)·E[σ⁴] = (1/k)(γ(0) − s² + μ²) closes the system. At h = 1
the projection returns (b₀, b_d, b_w, b_m) exactly, which the test checks first.

Independent of the code under test: the recursion and the moments are written out
here, and every draw takes a fixed seed (CLAUDE.md, invariant 10).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

LAGS = (1, 5, 22)


@dataclass(frozen=True)
class HarTruth:
    b0: float
    b_d: float
    b_w: float
    b_m: float
    shape: float  # k of the Gamma innovation: Var(η) = 1/k

    @property
    def slopes(self) -> np.ndarray:
        return np.array([self.b_d, self.b_w, self.b_m])

    @property
    def mean(self) -> float:
        """μ = E[RV] = b₀ / (1 − b_d − b_w − b_m)."""
        return self.b0 / (1.0 - self.slopes.sum())

    def ar(self) -> np.ndarray:
        """a_1 … a_22, the AR(22) coefficients of RV."""
        a = np.full(22, self.b_m / 22)
        a[:5] += self.b_w / 5
        a[0] += self.b_d
        return a


def simulate(truth: HarTruth, n: int, seed: int, burn: int = 2000) -> np.ndarray:
    """RV_1 … RV_n of the process, after ``burn`` sessions from its mean."""
    rng = np.random.default_rng(seed)
    eta = rng.gamma(truth.shape, 1.0 / truth.shape, n + burn)
    a = truth.ar()
    rv = np.full(n + burn + 22, truth.mean)
    for t in range(22, n + burn + 22):
        sigma2 = truth.b0 + float(a @ rv[t - 22 : t][::-1])  # a_1 RV_{t−1} + … + a_22 RV_{t−22}
        rv[t] = sigma2 * eta[t - 22]
    return rv[-n:]


def autocovariances(truth: HarTruth, max_lag: int) -> np.ndarray:
    """γ(0) … γ(max_lag) of RV, exactly (see the module)."""
    a = truth.ar()
    p = a.size
    # Unknowns g(0..p) with s² = 1: g(0) − Σ a_j g(j) = 1; g(k) − Σ a_j g(|k − j|) = 0.
    m = np.zeros((p + 1, p + 1))
    rhs = np.zeros(p + 1)
    for k in range(p + 1):
        m[k, k] += 1.0
        for j in range(1, p + 1):
            m[k, abs(k - j)] -= a[j - 1]
    rhs[0] = 1.0
    g = list(np.linalg.solve(m, rhs))
    for k in range(p + 1, max_lag + 1):
        g.append(sum(a[j - 1] * g[k - j] for j in range(1, p + 1)))
    g_arr = np.array(g[: max_lag + 1])
    v = 1.0 / truth.shape
    mu = truth.mean
    denominator = 1.0 - v * (g_arr[0] - 1.0)
    if not denominator > 0.0:
        raise ValueError("the simulated process has no finite variance")
    s2 = v * mu * mu / denominator
    return s2 * g_arr


def population_coefficients(truth: HarTruth, h: int) -> np.ndarray:
    """(b₀, b_d, b_w, b_m) of the population direct regression at horizon h."""
    offsets = np.arange(-21, h + 1)  # sessions s−21 … s+h relative to s
    gamma = autocovariances(truth, int(offsets[-1] - offsets[0]))
    cov = gamma[np.abs(offsets[:, None] - offsets[None, :])]

    def weights(lo: int, hi: int) -> np.ndarray:
        w = np.zeros(offsets.size)
        w[(offsets >= lo) & (offsets <= hi)] = 1.0 / (hi - lo + 1)
        return w

    z = np.stack([weights(0, 0), weights(-4, 0), weights(-21, 0)])
    y = weights(1, h)
    szz = z @ cov @ z.T
    szy = z @ cov @ y
    slopes = np.linalg.solve(szz, szy)
    b0 = truth.mean * (1.0 - slopes.sum())
    return np.concatenate([[b0], slopes])
