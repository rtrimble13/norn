#!/usr/bin/env bash
# install.sh -- install norn for use (not development) into its own venv, and link the
# `norn` command. Linux only. Safe to run again: it upgrades in place.
#
#   scripts/install.sh                         from this checkout, into /opt/norn
#   PREFIX=~/.local/norn scripts/install.sh    somewhere else
#   LINK_DIR=~/.local/bin scripts/install.sh   where the `norn` link goes
#                                              (default /usr/local/bin; "" for none)
#
# On the warehouse host the venv goes on the data volume, never the root disk
# (fafnir ADR 0043): set PREFIX under /mnt/fafnir-data/norn there.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

PYTHON="${PYTHON:-python3}"
PREFIX="${PREFIX:-/opt/norn}"
LINK_DIR="${LINK_DIR-/usr/local/bin}"

[[ "$(uname -s)" == "Linux" ]] || { echo "error: norn supports Linux only." >&2; exit 1; }
"${PYTHON}" -c 'import sys; sys.exit(0 if sys.version_info >= (3, 11) else 1)' || {
    echo "error: norn needs Python 3.11 or later." >&2
    exit 1
}
[[ -d "${PREFIX}" ]] || "${PYTHON}" -m venv "${PREFIX}"
"${PREFIX}/bin/python" -m pip install --quiet --upgrade pip
"${PREFIX}/bin/python" -m pip install --quiet --upgrade "${ROOT}"
if [[ -n "${LINK_DIR}" ]]; then
    mkdir -p "${LINK_DIR}"
    ln -sf "${PREFIX}/bin/norn" "${LINK_DIR}/norn"
fi
echo "norn $("${PREFIX}/bin/norn" --version) installed in ${PREFIX}."
