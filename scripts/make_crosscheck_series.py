#!/usr/bin/env python3
"""Write the committed series of the arima-garch cross-check (ADR 0002 decision 6; A4-13).

    python scripts/make_crosscheck_series.py                 rewrite tests/crosscheck/series/
    python scripts/make_crosscheck_series.py --out DIR       write them somewhere else

Every series is synthetic: no real data is committed (CLAUDE.md). Two kinds:

- ``simulated``: GARCH(1,1) with Student t errors, the model both tools fit, from a
  stated truth.
- ``real_shaped``: what daily equity returns look like and the model does not quite
  describe: fat tails, volatility clustering with a leverage effect, jumps, a regime
  shift in the volatility level, and sessions without a valid return (a halt, a gap),
  written as an empty field.

Deterministic, byte for byte (CLAUDE.md invariant 10): every draw comes from one
fixed seed per series through NumPy's PCG64 *bit* generator, whose raw 64-bit stream
is fixed by its specification, and is transformed here, in Python floats, by the
inverse-free constructions below (Box–Muller; a Student t with integer degrees of
freedom as a normal over the root of a mean of squared normals, summed by
``math.fsum`` so that no Python version's ``sum()`` changes a bit). Nothing depends on
NumPy's distribution samplers, whose streams are not guaranteed across releases. A
test regenerates the files and compares their bytes.

Units are methodology §2: decimal log returns, one row per session. Sessions are
weekdays from 2010-01-04 standing in for XNYS sessions; no holiday calendar.
"""

from __future__ import annotations

import argparse
import json
import math
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from datetime import date, timedelta
from pathlib import Path

import numpy as np

OUT = Path(__file__).resolve().parent.parent / "tests" / "crosscheck" / "series"
FIRST_SESSION = date(2010, 1, 4)
BURN = 500  # sessions run, from the long-run variance, before the ones written


class Draws:
    """Uniform, normal and Student t draws from one seed, independent of NumPy's samplers."""

    def __init__(self, seed: int) -> None:
        self._bits = np.random.PCG64(seed)
        self._spare: float | None = None

    def uniform(self) -> float:
        """A double in (0, 1): the top 53 bits of one raw draw, centred in their cell."""
        raw = int(self._bits.random_raw())
        return ((raw >> 11) + 0.5) * 2.0**-53

    def normal(self) -> float:
        if self._spare is not None:
            z, self._spare = self._spare, None
            return z
        r = math.sqrt(-2.0 * math.log(self.uniform()))
        theta = 2.0 * math.pi * self.uniform()
        self._spare = r * math.sin(theta)
        return r * math.cos(theta)

    def unit_t(self, nu: int) -> float:
        """A Student t(ν) draw scaled to unit variance, ν an integer above 2."""
        # math.fsum, not sum: sum() over floats compensates from Python 3.12 and not
        # before, so its last bits differ by version; fsum is correctly rounded on all.
        chi2 = math.fsum(self.normal() ** 2 for _ in range(nu))
        return self.normal() / math.sqrt(chi2 / nu) * math.sqrt((nu - 2) / nu)


@dataclass(frozen=True)
class Spec:
    name: str
    kind: str  # "simulated" or "real_shaped"
    description: str
    seed: int
    n: int
    params: dict[str, float | int | list[list[int]]]


def _garch_t(spec: Spec, draws: Draws) -> Iterator[float]:
    """GARCH(1,1)-t from its long-run variance: the model both tools fit."""
    p = spec.params
    mu, omega, alpha, beta = (float(p[k]) for k in ("mu", "omega", "alpha", "beta"))
    nu = int(p["nu"])
    h = omega / (1.0 - alpha - beta)
    for _ in range(BURN + spec.n):
        eps = math.sqrt(h) * draws.unit_t(nu)
        yield mu + eps
        h = omega + alpha * eps * eps + beta * h


def _real_shaped(spec: Spec, draws: Draws) -> Iterator[float]:
    """GJR(1,1) with t errors, Poisson-like jumps, and the intercept scaled by
    ``shift_factor`` from session ``shift_at`` (counted after the burn-in)."""
    p = spec.params
    mu, omega, alpha, gamma, beta = (float(p[k]) for k in ("mu", "omega", "alpha", "gamma", "beta"))
    nu = int(p["nu"])
    jump_prob, jump_mean, jump_sd = (float(p[k]) for k in ("jump_prob", "jump_mean", "jump_sd"))
    shift_at, shift_factor = int(p["shift_at"]), float(p["shift_factor"])
    h = omega / (1.0 - alpha - beta - 0.5 * gamma)
    for t in range(BURN + spec.n):
        w = omega * (shift_factor if t - BURN >= shift_at else 1.0)
        eps = math.sqrt(h) * draws.unit_t(nu)
        jump = 0.0
        if draws.uniform() < jump_prob:
            jump = jump_mean + jump_sd * draws.normal()
        yield mu + eps + jump
        h = w + (alpha + (gamma if eps < 0.0 else 0.0)) * eps * eps + beta * h


SPECS: tuple[Spec, ...] = (
    Spec(
        "sim_t_typical",
        "simulated",
        "GARCH(1,1)-t at typical single-stock values, ten years",
        20261207,
        2520,
        {"mu": 3e-4, "omega": 4e-6, "alpha": 0.08, "beta": 0.90, "nu": 6},
    ),
    Spec(
        "sim_t_persistent",
        "simulated",
        "GARCH(1,1)-t with persistence 0.99, heavy tails, ten years",
        20261208,
        2520,
        {"mu": 1e-4, "omega": 1.5e-6, "alpha": 0.05, "beta": 0.94, "nu": 5},
    ),
    Spec(
        "sim_t_short",
        "simulated",
        "GARCH(1,1)-t, low persistence, three years: just above history_min_garch",
        20261209,
        756,
        {"mu": 5e-4, "omega": 2e-5, "alpha": 0.12, "beta": 0.80, "nu": 8},
    ),
    Spec(
        "shape_large_cap",
        "real_shaped",
        "a large cap: 1.1%/day, leverage effect, t(6), one three-session halt",
        20261210,
        2520,
        {
            "mu": 3e-4,
            "omega": 3.6e-6,
            "alpha": 0.02,
            "gamma": 0.10,
            "beta": 0.90,
            "nu": 6,
            "jump_prob": 0.002,
            "jump_mean": -0.01,
            "jump_sd": 0.03,
            "shift_at": 0,
            "shift_factor": 1.0,
            "gaps": [[1400, 3]],
        },
    ),
    Spec(
        "shape_small_cap",
        "real_shaped",
        "a small cap: 2.6%/day, t(4), jumps, a one-session and a five-session gap",
        20261211,
        2520,
        {
            "mu": 2e-4,
            "omega": 2.7e-5,
            "alpha": 0.08,
            "gamma": 0.04,
            "beta": 0.86,
            "nu": 4,
            "jump_prob": 0.006,
            "jump_mean": -0.02,
            "jump_sd": 0.08,
            "shift_at": 0,
            "shift_factor": 1.0,
            "gaps": [[600, 1], [1900, 5]],
        },
    ),
    Spec(
        "shape_regime_shift",
        "real_shaped",
        "a regime shift: the variance intercept quadruples at session 1500; t(7)",
        20261212,
        2520,
        {
            "mu": 4e-4,
            "omega": 2.0e-6,
            "alpha": 0.05,
            "gamma": 0.05,
            "beta": 0.90,
            "nu": 7,
            "jump_prob": 0.002,
            "jump_mean": -0.015,
            "jump_sd": 0.04,
            "shift_at": 1500,
            "shift_factor": 4.0,
            "gaps": [[1499, 2]],
        },
    ),
    Spec(
        "shape_calm_fund",
        "real_shaped",
        "a calm fund: 0.7%/day, persistence near 0.99, t(8), six years, one halt",
        20261213,
        1512,
        {
            "mu": 2e-4,
            "omega": 2.5e-7,
            "alpha": 0.03,
            "gamma": 0.06,
            "beta": 0.935,
            "nu": 8,
            "jump_prob": 0.001,
            "jump_mean": -0.01,
            "jump_sd": 0.02,
            "shift_at": 0,
            "shift_factor": 1.0,
            "gaps": [[800, 1]],
        },
    ),
)


def sessions(n: int) -> list[date]:
    out: list[date] = []
    d = FIRST_SESSION
    while len(out) < n:
        if d.weekday() < 5:
            out.append(d)
        d += timedelta(days=1)
    return out


def series(spec: Spec) -> list[float | None]:
    """The spec's n returns, None on a session without a valid return."""
    draws = Draws(spec.seed)
    generate: Callable[[Spec, Draws], Iterator[float]] = (
        _garch_t if spec.kind == "simulated" else _real_shaped
    )
    values: list[float | None] = list(generate(spec, draws))[BURN:]
    gaps = spec.params.get("gaps", [])
    assert isinstance(gaps, list)
    for start, length in gaps:
        for i in range(start, start + length):
            values[i] = None
    return values


def render(spec: Spec) -> str:
    rows = ["session,log_return"]
    for d, x in zip(sessions(spec.n), series(spec), strict=True):
        rows.append(f"{d.isoformat()},{'' if x is None else repr(x)}")
    return "\n".join(rows) + "\n"


def manifest() -> str:
    entries = [
        {
            "name": s.name,
            "file": f"{s.name}.csv",
            "kind": s.kind,
            "description": s.description,
            "seed": s.seed,
            "sessions": s.n,
            "params": s.params,
        }
        for s in SPECS
    ]
    doc = {
        "generator": "scripts/make_crosscheck_series.py",
        "units": "decimal log returns, one row per session; empty: no valid return",
        "burn_in": BURN,
        "series": entries,
    }
    return json.dumps(doc, indent=2, sort_keys=False) + "\n"


def write(out: Path) -> list[Path]:
    out.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []
    for spec in SPECS:
        path = out / f"{spec.name}.csv"
        path.write_text(render(spec), encoding="utf-8", newline="\n")
        written.append(path)
    path = out / "series.json"
    path.write_text(manifest(), encoding="utf-8", newline="\n")
    written.append(path)
    return written


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--out", type=Path, default=OUT, help="directory to write (default: %(default)s)"
    )
    args = parser.parse_args(argv)
    for path in write(args.out):
        print(path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
