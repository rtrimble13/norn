#!/usr/bin/env bash
# build_ag.sh -- build arima-garch's `ag` at the release pinned in
# tests/crosscheck/arima-garch.pin, for the cross-check (ADR 0002 decision 6; A4-13).
#
#     scripts/build_ag.sh            build it (once) and print the binary's path on stdout
#
# The binary goes to $NORN_AG_PREFIX, by default
# ${XDG_CACHE_HOME:-$HOME/.cache}/norn/arima-garch/<tag>, outside the repository; CI
# caches that directory by the pin. A binary already there that reports the pinned
# version is reused. The checkout must be the pinned commit: a tag that moved is
# refused, never built. Needs git, CMake >= 3.14, Ninja and a C++20 compiler; the
# first build fetches arima-garch and its dependencies (fmt, nlohmann/json, CLI11)
# from GitHub. Progress goes to stderr; stdout carries only the path. Linux only.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."

PIN=tests/crosscheck/arima-garch.pin
TAG="$(sed -n 's/^tag=//p' "${PIN}")"
COMMIT="$(sed -n 's/^commit=//p' "${PIN}")"
[[ "${TAG}" =~ ^v[0-9]+\.[0-9]+\.[0-9]+$ && "${COMMIT}" =~ ^[0-9a-f]{40}$ ]] || {
    echo "error: ${PIN} must hold tag=vX.Y.Z and commit=<40 hex digits>" >&2
    exit 1
}
URL="${NORN_AG_REPO:-https://github.com/rtrimble13/arima-garch}"
PREFIX="${NORN_AG_PREFIX:-${XDG_CACHE_HOME:-${HOME}/.cache}/norn/arima-garch/${TAG}}"
AG="${PREFIX}/ag"

if [[ -x "${AG}" && "$("${AG}" --version 2>/dev/null)" == "${TAG#v}" ]]; then
    echo "${AG}"
    exit 0
fi

for tool in git cmake ninja; do
    command -v "${tool}" >/dev/null || { echo "error: ${tool} is needed to build ag" >&2; exit 1; }
done

mkdir -p "${PREFIX}"
WORK="$(mktemp -d "${PREFIX}/build.XXXXXX")"
trap 'rm -rf "${WORK}"' EXIT
{
    echo "build_ag: arima-garch ${TAG} (${COMMIT}) from ${URL}"
    git -c advice.detachedHead=false clone --quiet --depth 1 --branch "${TAG}" "${URL}" "${WORK}/src"
    actual="$(git -C "${WORK}/src" rev-parse HEAD)"
    if [[ "${actual}" != "${COMMIT}" ]]; then
        echo "error: ${TAG} is ${actual}, not the pinned ${COMMIT}: refusing to build" >&2
        exit 1
    fi
    cmake -S "${WORK}/src" --preset ninja-release
    cmake --build "${WORK}/src/build/ninja-release" --target ag
} >&2
install -m 0755 "${WORK}/src/build/ninja-release/src/ag" "${AG}"
version="$("${AG}" --version)"
if [[ "${version}" != "${TAG#v}" ]]; then
    echo "error: the binary built at ${TAG} reports version ${version}" >&2
    rm -f "${AG}"
    exit 1
fi
echo "build_ag: ${AG} (ag ${version})" >&2
echo "${AG}"
