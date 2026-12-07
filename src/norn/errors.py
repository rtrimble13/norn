"""Exit codes and the errors that carry them (ADR 0009, decision 3).

The table is an interface: fafnir's ``scripts/forecast_update.sh`` branches on these
numbers. Changing one is a breaking change. The fallback reason codes of ADR 0005
join this module with the walk-forward driver (VM-A4, norn#14).
"""

from __future__ import annotations

from enum import IntEnum


class ExitCode(IntEnum):
    """The process exit status of every ``norn`` command."""

    OK = 0
    ERROR = 1  # unexpected error, or a command not built yet (it names its milestone)
    USAGE = 2  # bad arguments
    INPUT = 3  # input unavailable or invalid: missing state, stale fafnir, a gated read
    OUTPUT_INVALID = 4  # an output invariant did not hold
    THRESHOLD = 5  # a diagnostic threshold was breached
    REPRODUCTION_MISMATCH = 6  # a reproduced run differs from the original


class NornError(Exception):
    """An error with a stable ``code`` string and the exit status it maps to."""

    exit_code: ExitCode = ExitCode.ERROR
    code: str = "error"

    def __init__(self, message: str, **context: object) -> None:
        super().__init__(message)
        self.message = message
        self.context = context


class UsageError(NornError):
    """The command was called wrongly (arguments that parse but do not fit together)."""

    exit_code = ExitCode.USAGE
    code = "usage"


class InputError(NornError):
    """Input data is unavailable or failed validation."""

    exit_code = ExitCode.INPUT
    code = "input_invalid"


class OutputInvariantError(NornError):
    """An output invariant did not hold; nothing should be loaded."""

    exit_code = ExitCode.OUTPUT_INVALID
    code = "output_invalid"


class ThresholdBreach(NornError):
    """A diagnostic threshold was breached."""

    exit_code = ExitCode.THRESHOLD
    code = "threshold_breached"


class ReproductionMismatch(NornError):
    """A reproduced run does not match the original within tolerance."""

    exit_code = ExitCode.REPRODUCTION_MISMATCH
    code = "reproduction_mismatch"


# ---------------------------------------------------------------------------
# Reads that cannot be made (A4-1, norn#5).
# ---------------------------------------------------------------------------


class ReadUnavailable(InputError):
    """A read norn needs that duk does not serve (yet), or serves without lineage.

    Never worked around: a capability duk lacks is added to duk, in fafnir.
    """

    code = "read_unavailable"


class ReadGated(InputError):
    """A read refused by a gate in the configuration (fafnir ADR 0028 for sectors)."""

    code = "read_gated"
