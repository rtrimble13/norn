"""One set of arithmetic code paths on every machine (ADR 0002's amendment of
2026-12-11).

NumPy, OpenBLAS and Arrow each choose vectorised code by the CPU they find. The
results agree to the last place or so, and most of norn cannot tell. But a GARCH fit on
a nearly flat likelihood stops wherever those last places lead it. On the golden
fixture, NumPy's AVX-512 paths against its AVX2 ones changed the outcome of 18 of 4,816
fits, and with them a few hundred rows' forecasts and flags. Same inputs, configuration
and code must give the same outputs on any machine (invariant 10), so norn fixes the
paths before any of them loads:

- NumPy: its baseline only (``NPY_DISABLE_CPU_FEATURES`` naming every feature it can
  dispatch above ``X86_V2``);
- OpenBLAS: one thread, on the ``NEHALEM`` kernels, which any x86-64-v2 CPU runs;
- Arrow: no runtime SIMD (``ARROW_USER_SIMD_LEVEL=NONE``).

The settings are this module's constants, so the commit a manifest names names them.
They are written into this process's environment, which every worker process
inherits, and :func:`check` refuses a process where NumPy was loaded without them.
"""

from __future__ import annotations

import os
import sys

#: The environment norn's arithmetic runs under. A change here moves outputs: it is a
#: minor release and the golden expected outputs are made again (ADR 0002's amendment).
SETTINGS: dict[str, str] = {
    "NPY_DISABLE_CPU_FEATURES": "X86_V3 X86_V4 AVX512_ICL AVX512_SPR",
    "OPENBLAS_CORETYPE": "NEHALEM",
    "OPENBLAS_NUM_THREADS": "1",
    "OMP_NUM_THREADS": "1",
    "ARROW_USER_SIMD_LEVEL": "NONE",
}


class NumericsError(RuntimeError):
    """NumPy was loaded before norn could fix its code paths."""


def apply() -> None:
    """Write :data:`SETTINGS` into the environment, then :func:`check`.

    A library already loaded read the environment as it was: NumPy is checked by what
    it dispatches; Arrow cannot be, so a process that loaded it first is refused unless
    the settings were already in its environment."""
    early = [m for m in ("numpy", "pyarrow") if m in sys.modules]
    unset = [k for k, v in SETTINGS.items() if os.environ.get(k) != v]
    if early and unset:
        raise NumericsError(
            f"{' and '.join(early)} imported before norn, without "
            f"{', '.join(unset)} set, so its arithmetic may depend on this CPU. "
            "Import norn first."
        )
    for name, value in SETTINGS.items():
        os.environ[name] = value
    check()


def check() -> None:
    """Refuse a process whose NumPy dispatches above its baseline: it was imported
    before norn, and its results would depend on the CPU."""
    if "numpy" not in sys.modules:
        return
    import importlib

    umath = importlib.import_module("numpy._core._multiarray_umath")
    features: dict[str, bool] = umath.__cpu_features__
    active = sorted(name for name in umath.__cpu_dispatch__ if features.get(name, False))
    if active:
        raise NumericsError(
            "NumPy was imported before norn and dispatches "
            f"{', '.join(active)}, so its arithmetic depends on this CPU. Import norn "
            "first, or set NPY_DISABLE_CPU_FEATURES="
            f"{SETTINGS['NPY_DISABLE_CPU_FEATURES']!r} before starting Python."
        )
