#!/usr/bin/env bash
# install.sh -- install norn for use (not development) into its own venv, and link the
# `norn` command. Linux only. Safe to run again: it upgrades in place.
#
#   scripts/install.sh                         from this checkout, into /opt/norn/.venv
#   PREFIX=~/.local/norn scripts/install.sh    the venv somewhere else
#   LINK_DIR=~/.local/bin scripts/install.sh   where the `norn` link goes
#                                              (default /usr/local/bin; "" for none)
#
# norn is installed editable from the git checkout this script is in, as fu is: every
# manifest records the commit norn ran, read from that checkout, and a checkout with
# uncommitted changes is refused (exit 3) for a daily or backfill run. Deploy a checkout
# of the release tag, owned by the user that runs norn (git refuses a checkout of
# dubious ownership), and upgrade by checking out the next tag:
#
#   git clone https://github.com/rtrimble13/norn /opt/norn   # once, as that user
#   git -C /opt/norn fetch --tags && git -C /opt/norn checkout vX.Y.Z
#   /opt/norn/scripts/install.sh
#
# Where there is no checkout, NORN_GIT_SHA names the commit instead (a full 40-character
# commit); it is the operator's statement, not checked. On the warehouse host the state
# and working files go on the data volume, never the root disk (fafnir ADR 0043).
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

PYTHON="${PYTHON:-python3}"
PREFIX="${PREFIX:-${ROOT}/.venv}"
LINK_DIR="${LINK_DIR-/usr/local/bin}"

[[ "$(uname -s)" == "Linux" ]] || { echo "error: norn supports Linux only." >&2; exit 1; }
"${PYTHON}" -c 'import sys; sys.exit(0 if sys.version_info >= (3, 11) else 1)' || {
    echo "error: norn needs Python 3.11 or later." >&2
    exit 1
}
COMMIT="$(git -C "${ROOT}" rev-parse HEAD 2>/dev/null)" || {
    echo "error: ${ROOT} is not a git checkout: norn records the commit it runs." >&2
    exit 1
}
[[ -d "${PREFIX}" ]] || "${PYTHON}" -m venv "${PREFIX}"
"${PREFIX}/bin/python" -m pip install --quiet --upgrade pip
"${PREFIX}/bin/python" -m pip install --quiet --upgrade --editable "${ROOT}"
if [[ -n "${LINK_DIR}" ]]; then
    mkdir -p "${LINK_DIR}"
    ln -sf "${PREFIX}/bin/norn" "${LINK_DIR}/norn"
fi
if [[ -n "$(git -C "${ROOT}" status --porcelain --untracked-files=no)" ]]; then
    echo "warning: ${ROOT} has uncommitted changes: daily and backfill runs refuse." >&2
fi
echo "norn $("${PREFIX}/bin/norn" --version) installed in ${PREFIX}, commit ${COMMIT}."
