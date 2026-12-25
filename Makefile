.DEFAULT_GOAL := help
DIST := dist
UV := uv

.PHONY: help install dev lint fmt test build clean smoke check schema manifest-snapshot docs docs-check env-example

help:  ## Show this help
	@grep -E '^[a-zA-Z_-]+:.*?## .*$$' $(MAKEFILE_LIST) | \
		awk 'BEGIN {FS = ":.*?## "}; {printf "  \033[36m%-12s\033[0m %s\n", $$1, $$2}'

install:  ## Create .venv + editable install (core deps only)
	$(UV) venv
	$(UV) pip install -e .

dev:  ## Create .venv + editable install with dev + cli + server extras
	$(UV) venv
	$(UV) pip install -e ".[dev,cli,server]"

lint:  ## Run ruff linter
	$(UV) run --no-sync ruff check src/ tests/

fmt:  ## Auto-format with ruff
	$(UV) run --no-sync ruff format src/ tests/
	$(UV) run --no-sync ruff check --fix src/ tests/

# pytest processes; TEST_WORKERS=0 runs one, for a debugger
TEST_WORKERS ?= 4
test:  ## Run pytest
	$(UV) run --no-sync pytest --tb=short -q -n $(TEST_WORKERS)

schema:  ## Regenerate the committed wire-contract JSON Schema
	$(UV) run --no-sync argus-curator schema

manifest-snapshot:  ## Record ManifestRow and SpeechManifestRow for their versions (refuses an unbumped or breaking change)
	$(UV) run --no-sync python tests/manifest_compat.py

docs:  ## Regenerate docs/cli.md from the Typer app
	$(UV) run --no-sync typer argus_curator.cli utils docs --name argus-curator --title "argus-curator CLI reference" --output docs/cli.md

docs-check: docs  ## Fail if docs/cli.md is out of date with the CLI
	git diff --exit-code -- docs/cli.md

env-example:  ## Regenerate .env.example from the settings curator declares
	$(UV) run --no-sync python -m argus_cortex.settings --env-example argus_curator.declared:SETTINGS

build: clean  ## Build sdist + wheel into dist/
	$(UV) build
	@echo ""
	@ls -lh $(DIST)/

clean:  ## Remove build artifacts
	rm -rf $(DIST) build src/*.egg-info src/argus_curator/*.egg-info

smoke: build  ## Build wheel, install in throwaway venv, smoke-test import
	$(eval TMPVENV := $(shell mktemp -d))
	$(UV) venv $(TMPVENV)/venv
	$(UV) pip install --python $(TMPVENV)/venv $(DIST)/*.whl
	$(TMPVENV)/venv/bin/python -c \
		"from argus_curator import scan_folder, __version__; print(f'argus-curator {__version__} OK')"
	rm -rf $(TMPVENV)

check: lint test docs-check build  ## Full local CI: lint + test + docs-check + build
	@echo ""
	@echo "All checks passed."
