"""Layer 2 of the cross-check: fits (ADR 0002 decision 6 and its A4-13 amendment).

Each tool fits each committed series, GARCH(1,1) with Student t errors:

- norn through :func:`norn.volatility.garch.fit` (arch, every parameter estimated,
  μ and ν included), on the fit's returns (the valid ones, concatenated, §6.3);
- `ag fit` on the same returns at the fit scale (y = 100·x, §6.3), less norn's μ̂,
  with ν fixed at norn's ν̂. arima-garch v1.4.0 estimates neither a mean at
  ARIMA(0,0,0) nor the degrees of freedom; handing it norn's μ̂ and ν̂ makes the
  two problems nested: each tool's parameters are feasible for the other's.

Each tool's parameters are then evaluated under both likelihood definitions, each by
the tool that owns it: arch's (``fix()``: arch's backcast start) and arima-garch's
(`ag filter` from a fresh model: h₀ = ω/(1 − α − β), ε²₀ = 0). Under its own
definition each tool's parameters must score at least as well as the other's, less
``LL_TOLERANCE``. Each series and definition is its own test, so a shortfall is
reported by series, and the margins are printed for every series after the run.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Iterator
from pathlib import Path

import pytest
from arch.univariate import GARCH, ConstantMean, StudentsT
from xc import (
    AG_MIN_VARIANCE,
    FLOOR_MARGIN,
    Ag,
    AgFit,
    ag_filter,
    ag_fit,
    load,
    series_names,
    write_model,
)

from norn.model import GARCH_V1
from norn.volatility import garch as g

#: The layer-2 tolerance, in nats of log-likelihood, absolute: ADR 0002, amendment
#: (VM-A4, A4-13), which gives the argument and the slack measured on these series.
LL_TOLERANCE = 1e-4

SCALE = GARCH_V1.fit_scale


class Fits:
    """Both tools' fits of one series and the four log-likelihoods, in fit-scale units."""

    def __init__(self, ag: Ag, work: Path, name: str) -> None:
        s = load(name)
        x = s.returns
        result = g.fit(g.Family.GARCH_T, x, s.sessions, GARCH_V1)
        if not isinstance(result, g.AcceptedFit):
            raise AssertionError(f"{name}: norn's fit was not accepted: {result.reason}")
        if result.n_obs != s.valid.size:
            raise AssertionError(f"{name}: norn's fit saw {result.n_obs} returns")
        self.norn = result
        p = result.params
        self.n = s.valid.size
        self.y_raw = SCALE * s.valid
        self.mu = SCALE * p.mu
        self.nu = p.nu
        self.y = self.y_raw - self.mu  # what ag fits: ε at norn's μ̂, as arch forms it
        self.norn_garch = (p.omega * SCALE * SCALE, p.alpha, p.beta)
        self.ag: AgFit = ag_fit(ag, work, name, self.y, self.nu)
        self.ag_garch = (self.ag.omega, self.ag.alpha, self.ag.beta)
        self.arch_norn = self._arch(self.norn_garch)
        self.arch_ag = self._arch(self.ag_garch)
        self.ag_norn = self._ag(ag, work, "norn", self.norn_garch)
        self.ag_ag = self._ag(ag, work, "ag", self.ag_garch)

    def _arch(self, garch: tuple[float, float, float]) -> float:
        model = ConstantMean(
            self.y_raw, volatility=GARCH(1, 0, 1), distribution=StudentsT(), rescale=False
        )
        return float(model.fix([self.mu, *garch, self.nu]).loglikelihood)

    def _ag(self, ag: Ag, work: Path, tag: str, garch: tuple[float, float, float]) -> float:
        model = write_model(work / f"{tag}.params.json", 0.0, *garch)
        return ag_filter(ag, work, f"{tag}.eval", model, self.y, self.nu).log_likelihood


@pytest.fixture(scope="module")
def fits(ag: Ag, tmp_path_factory: pytest.TempPathFactory) -> Iterator[Callable[[str], Fits]]:
    """Each series fitted once per run, on first use."""
    work = tmp_path_factory.mktemp("layer2")
    done: dict[str, Fits] = {}

    def get(name: str) -> Fits:
        if name not in done:
            (work / name).mkdir()
            done[name] = Fits(ag, work / name, name)
        return done[name]

    yield get


@pytest.mark.parametrize("name", series_names())
def test_each_fit_is_what_its_tool_reports(fits: Callable[[str], Fits], name: str) -> None:
    """The evaluators are the tools' own: re-evaluated, each fit scores what it reported."""
    f = fits(name)
    norn_reported = f.norn.loglik - f.n * math.log(SCALE)  # decimal units back to y's
    assert math.isclose(f.arch_norn, norn_reported, rel_tol=1e-12, abs_tol=1e-9)
    assert f.ag.converged, f"{name}: ag fit did not converge"
    assert abs(f.ag_ag - f.ag.reported_loglik) <= 5e-7 + 1e-12 * abs(f.ag_ag)  # 6 decimals


@pytest.mark.parametrize("name", series_names())
def test_norn_scores_at_least_as_well_under_archs_definition(
    fits: Callable[[str], Fits], name: str, layer2_rows: list[tuple[str, str, float, float, float]]
) -> None:
    f = fits(name)
    margin = f.arch_norn - f.arch_ag
    layer2_rows.append((name, "arch", f.arch_norn, f.arch_ag, margin))
    assert margin >= -LL_TOLERANCE, (
        f"{name}: under arch's definition norn's fit ({f.arch_norn!r}) is short of "
        f"ag's ({f.arch_ag!r}) by {-margin:.3e} nats; norn {f.norn_garch}, ag {f.ag_garch}"
    )


@pytest.mark.parametrize("name", series_names())
def test_ag_scores_at_least_as_well_under_its_definition(
    fits: Callable[[str], Fits], name: str, layer2_rows: list[tuple[str, str, float, float, float]]
) -> None:
    f = fits(name)
    margin = f.ag_ag - f.ag_norn
    layer2_rows.append((name, "arima-garch", f.ag_ag, f.ag_norn, margin))
    assert margin >= -LL_TOLERANCE, (
        f"{name}: under arima-garch's definition ag's fit ({f.ag_ag!r}) is short of "
        f"norn's ({f.ag_norn!r}) by {-margin:.3e} nats; ag {f.ag_garch}, norn {f.norn_garch}"
    )


def test_the_floor_cannot_bind(fits: Callable[[str], Fits]) -> None:
    """ag floors every h at 1e-10 and norn does not. With α, β ≥ 0 every h ≥ ω, so a
    fitted ω well above the floor proves it decided none of the likelihoods above."""
    for name in series_names():
        f = fits(name)
        for omega, alpha, beta in (f.norn_garch, f.ag_garch):
            assert alpha >= 0.0 and beta >= 0.0
            assert omega > FLOOR_MARGIN * AG_MIN_VARIANCE, f"{name}: omega {omega!r}"
