# norn -- every target runs inside .venv; `scripts/bootstrap.sh` creates it.
.DEFAULT_GOAL := help
VENV ?= .venv
BIN := $(VENV)/bin
BASE ?= origin/main

.PHONY: help install lint format types test crosscheck check version version-check bump clean

help:  ## List the targets
	@grep -E '^[a-z-]+:.*##' $(MAKEFILE_LIST) | sed -E 's/:.*## /\t/' | expand -t 16

install:  ## Create the venv and install norn, editable, with the dev tools
	scripts/bootstrap.sh

lint:  ## ruff check and format check
	$(BIN)/ruff check .
	$(BIN)/ruff format --check .

format:  ## Apply ruff's fixes and formatting
	$(BIN)/ruff check --fix .
	$(BIN)/ruff format .

types:  ## mypy, strict, on the package
	$(BIN)/mypy

test:  ## The test suite
	$(BIN)/python -m pytest -rs

# The two-layer cross-check against arima-garch (ADR 0002 decision 6; A4-13). `ag` is
# NORN_AG if set, else built once at the release pinned in tests/crosscheck/arima-garch.pin
# (scripts/build_ag.sh; it needs git, cmake, ninja and a C++20 compiler). Here a missing
# `ag` fails; a plain `make test` skips only the tests that need it, saying why.
crosscheck:  ## The arima-garch cross-check, both layers (builds ag at its pin unless NORN_AG)
	@ag="$${NORN_AG:-$$(scripts/build_ag.sh)}" && test -n "$$ag" && \
	NORN_AG="$$ag" NORN_CROSSCHECK=required $(BIN)/python -m pytest -rs \
		tests/crosscheck tests/test_garch_filter.py

# One version, in one place (ADR 0001). `make bump` sets the version a pull request
# releases; merging it publishes the release. Never tag by hand.
version:  ## This branch's version, main's, and the last tag
	@$(BIN)/python scripts/release.py

version-check:  ## The version gate CI runs on a pull request
	$(BIN)/python scripts/check_version.py --base $(BASE)

bump:  ## Set this branch's version: make bump BUMP=patch|minor|major|X.Y.Z [DRY_RUN=1]
	$(if $(BUMP),,$(error Usage: make bump BUMP=patch|minor|major|X.Y.Z [DRY_RUN=1]))
	$(BIN)/python scripts/release.py $(BUMP) $(if $(DRY_RUN),--dry-run,)

check: lint types test crosscheck version-check  ## Everything CI runs
	@echo "make check: all green."

clean:  ## Remove build and cache directories (not the venv)
	rm -rf build dist .pytest_cache .mypy_cache .ruff_cache src/*.egg-info
	find . -name __pycache__ -type d -prune -exec rm -rf {} +
