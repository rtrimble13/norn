"""The cross-check's plumbing: the committed series, the pin, and `ag` driven as a CLI.

Every number taken from arima-garch is read from `ag`'s own output files, which it
writes at full precision (round-trip doubles, v1.4.0); nothing is parsed from its
rounded console report except the fit's log-likelihood, which is only checked against
the full-precision value `ag filter` gives at the same parameters.
"""

from __future__ import annotations

import csv
import json
import math
import os
import subprocess
from dataclasses import dataclass
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
SERIES_DIR = HERE / "series"
PIN_FILE = HERE / "arima-garch.pin"

#: arima-garch's variance floor (``ag::util::MIN_VARIANCE``, v1.4.0). Every filtered and
#: forecast variance compared here must stay well above it, so that the floor, which
#: norn does not have, never decides a number (A4-13).
AG_MIN_VARIANCE = 1e-10
FLOOR_MARGIN = 100.0


def pin() -> dict[str, str]:
    out: dict[str, str] = {}
    for line in PIN_FILE.read_text(encoding="utf-8").splitlines():
        if line and not line.startswith("#"):
            key, _, value = line.partition("=")
            out[key.strip()] = value.strip()
    return out


@dataclass(frozen=True)
class Series:
    name: str
    kind: str
    sessions: np.ndarray  # datetime64[D]
    returns: np.ndarray  # float64, NaN on a session without a valid return

    @property
    def valid(self) -> np.ndarray:
        """The valid returns, concatenated across gaps: what a fit sees (§6.3)."""
        return self.returns[~np.isnan(self.returns)]


def manifest() -> list[dict[str, object]]:
    doc = json.loads((SERIES_DIR / "series.json").read_text(encoding="utf-8"))
    entries = doc["series"]
    assert isinstance(entries, list)
    return entries


def series_names() -> list[str]:
    return [str(e["name"]) for e in manifest()]


def load(name: str) -> Series:
    entry = next(e for e in manifest() if e["name"] == name)
    with (SERIES_DIR / str(entry["file"])).open(encoding="utf-8", newline="") as fh:
        rows = list(csv.DictReader(fh))
    x = np.array([float(r["log_return"]) if r["log_return"] else math.nan for r in rows])
    s = np.array([r["session"] for r in rows], dtype="datetime64[D]")
    return Series(name, str(entry["kind"]), s, x)


# ---------------------------------------------------------------------------------------
# ag
# ---------------------------------------------------------------------------------------


class Ag:
    """`ag` at a path, every call checked for exit 0."""

    def __init__(self, path: str) -> None:
        self.path = path

    def run(self, *args: str) -> str:
        proc = subprocess.run(
            [self.path, *args],
            capture_output=True,
            text=True,
            env={**os.environ, "LC_ALL": "C"},
            check=False,
        )
        if proc.returncode != 0:
            raise AssertionError(
                f"ag {' '.join(args)} exited {proc.returncode}: {proc.stderr.strip()}"
            )
        return proc.stdout

    def version(self) -> str:
        return self.run("--version").strip()


def write_returns(path: Path, values: np.ndarray) -> Path:
    """A one-column CSV, every value written with all its digits (``repr``)."""
    if not np.all(np.isfinite(values)):
        raise ValueError("ag takes finite values only")
    path.write_text("r\n" + "".join(f"{float(v)!r}\n" for v in values), encoding="utf-8")
    return path


def write_model(path: Path, mu: float, omega: float, alpha: float, beta: float) -> Path:
    """arima-garch's minimal model file (docs/cli.md, ``filter``): ARIMA(0,0,0) with the
    constant ``mu`` and GARCH(1,1), no ``state`` block, so `ag` starts fresh from
    h₀ = ω/(1 − α − β) and ε²₀ = 0."""
    doc = {
        "spec": {"arima": {"p": 0, "d": 0, "q": 0}, "garch": {"p": 1, "q": 1}},
        "parameters": {
            "arima": {"intercept": mu, "ar_coef": [], "ma_coef": []},
            "garch": {"omega": omega, "alpha_coef": [alpha], "beta_coef": [beta]},
        },
    }
    path.write_text(json.dumps(doc), encoding="utf-8")
    return path


def dist_args(nu: float | None) -> list[str]:
    return ["--normal"] if nu is None else ["--t-dist", repr(nu)]


@dataclass(frozen=True)
class Filtered:
    variance: np.ndarray
    loglik: np.ndarray
    log_likelihood: float
    model: Path


def ag_filter(
    ag: Ag,
    work: Path,
    tag: str,
    model: Path,
    data: np.ndarray,
    nu: float | None,
    initial: float | None = None,
) -> Filtered:
    """`ag filter` over ``data``; ``initial`` states h₀ = ε²₀ (``--initial-variance`` and
    ``--initial-sq-residual``), else the model file's state (fresh: unconditional, 0)."""
    data_csv = write_returns(work / f"{tag}.data.csv", data)
    out_series = work / f"{tag}.series.csv"
    out_summary = work / f"{tag}.summary.json"
    out_model = work / f"{tag}.model.json"
    args = ["filter", "-m", str(model), "-d", str(data_csv), *dist_args(nu)]
    args += ["--out-series", str(out_series), "--out-summary", str(out_summary)]
    args += ["-o", str(out_model)]
    if initial is not None:
        args += ["--initial-variance", repr(initial), "--initial-sq-residual", repr(initial)]
    ag.run(*args)
    with out_series.open(encoding="utf-8", newline="") as fh:
        rows = list(csv.DictReader(fh))
    if [int(r["observation"]) for r in rows] != list(range(1, data.size + 1)):
        raise AssertionError(f"ag filter wrote rows other than 1..{data.size}")
    summary = json.loads(out_summary.read_text(encoding="utf-8"))
    return Filtered(
        np.array([float(r["variance"]) for r in rows]),
        np.array([float(r["loglik"]) for r in rows]),
        float(summary["log_likelihood"]),
        out_model,
    )


def ag_forecast(ag: Ag, work: Path, tag: str, model: Path, horizon: int) -> np.ndarray:
    """σ²_{t+k|t}, k = 1 … ``horizon``, from a model file's state: `ag forecast`'s
    ``variance`` column (its own recursion, h_{k+1} = ω + (α + β)h_k)."""
    out = work / f"{tag}.forecast.csv"
    ag.run("forecast", "-m", str(model), "-n", str(horizon), "-o", str(out))
    with out.open(encoding="utf-8", newline="") as fh:
        rows = list(csv.DictReader(fh))
    if [int(r["step"]) for r in rows] != list(range(1, horizon + 1)):
        raise AssertionError(f"ag forecast wrote steps other than 1..{horizon}")
    return np.array([float(r["variance"]) for r in rows])


@dataclass(frozen=True)
class AgFit:
    omega: float
    alpha: float
    beta: float
    reported_loglik: float  # from the console report, rounded to 6 decimals
    converged: bool


def ag_fit(ag: Ag, work: Path, tag: str, data: np.ndarray, nu: float) -> AgFit:
    """`ag fit` of ARIMA(0,0,0)-GARCH(1,1) with Student t(``nu``) errors, its default
    seed (42; deterministic since v1.4.0). ARIMA(0,0,0) estimates no intercept in
    v1.4.0: the mean is zero, so the caller hands it demeaned data."""
    data_csv = write_returns(work / f"{tag}.fit.csv", data)
    out_model = work / f"{tag}.fit.json"
    stdout = ag.run(
        "fit", "-d", str(data_csv), "-a", "0,0,0", "-g", "1,1", "--t-dist", repr(nu),
        "-o", str(out_model),
    )  # fmt: skip
    doc = json.loads(out_model.read_text(encoding="utf-8"))
    if doc["parameters"]["arima"]["intercept"] != 0.0:
        raise AssertionError("ag fit at ARIMA(0,0,0) estimated an intercept: re-read A4-13")
    garch = doc["parameters"]["garch"]
    loglik = [ln for ln in stdout.splitlines() if ln.strip().startswith("Log-likelihood:")]
    converged = [ln for ln in stdout.splitlines() if ln.strip().startswith("Converged:")]
    if len(loglik) != 1 or len(converged) != 1:
        raise AssertionError("ag fit's report does not state one log-likelihood and status")
    return AgFit(
        float(garch["omega"]),
        float(garch["alpha_coef"][0]),
        float(garch["beta_coef"][0]),
        float(loglik[0].split(":", 1)[1]),
        converged[0].split(":", 1)[1].strip() == "true",
    )


def max_relative_difference(ours: np.ndarray, theirs: np.ndarray) -> float:
    a = np.asarray(ours, dtype=np.float64)
    b = np.asarray(theirs, dtype=np.float64)
    if a.shape != b.shape:
        raise AssertionError(f"shapes differ: {a.shape} and {b.shape}")
    return float(np.max(np.abs(a / b - 1.0)))
