# TFADS-Analysis Makefile
# For local development. Use `make help` to see all targets.

PYTHON := python
PIP := pip
PYTEST := pytest
VENV := .venv

# Windows uses .exe for venv scripts, Unix does not
ifeq ($(OS),Windows_NT)
    VENV_PYTHON := $(VENV)/Scripts/python.exe
    VENV_PIP := $(VENV)/Scripts/pip.exe
    VENV_ACTIVATE := $(VENV)/Scripts/Activate.ps1
else
    VENV_PYTHON := $(VENV)/bin/python
    VENV_PIP := $(VENV)/bin/pip
    VENV_ACTIVATE := $(VENV)/bin/activate
endif

.PHONY: help venv install install-dev test test-fast lint format format-check clean build dist release validate-example build-exe app

help: ## Show this help message
	@grep -E '^[a-zA-Z_-]+:.*?## .*$$' $(MAKEFILE_LIST) | sort | awk 'BEGIN {FS = ":.*?## "}; {printf "\033[36m%-15s\033[0m %s\n", $$1, $$2}'

venv: ## Create virtual environment
	$(PYTHON) -m venv $(VENV)
	@echo "Virtual environment created at $(VENV)"
	@echo "Activate with: source $(VENV_ACTIVATE) (Unix) or $(VENV_ACTIVATE) (Windows)"

install: ## Install package in editable mode with dev deps
	$(VENV_PIP) install --upgrade pip
	$(VENV_PIP) install -e ".[dev]"

install-dev: install ## Install and run pre-commit hooks
	$(VENV_PIP) install pre-commit || true

test: ## Run tests with coverage
	$(VENV_PYTHON) -m pytest --cov=tfads --cov-report=term-missing --cov-report=html

test-fast: ## Run tests without coverage
	$(VENV_PYTHON) -m pytest

lint: ## Run linter (ruff)
	$(VENV_PYTHON) -m ruff check tfads/ tests/

format: ## Format code with black
	$(VENV_PYTHON) -m black tfads/ tests/

format-check: ## Check code formatting
	$(VENV_PYTHON) -m black --check tfads/ tests/

validate: ## Run validation suite
	$(VENV_PYTHON) ci/validate_labview_match.py

validate-example: ## Run Example_data parity validation
	$(VENV_PYTHON) ci/validate_example_match.py

clean: ## Remove build artifacts and cache
	rm -rf build/ dist/ *.egg-info/
	rm -rf .pytest_cache/ htmlcov/ .coverage
	find . -type d -name __pycache__ -exec rm -rf {} + 2>/dev/null || true
	find . -type f -name "*.pyc" -delete 2>/dev/null || true

build: clean ## Build sdist and wheel
	$(VENV_PYTHON) -m build

dist: build ## Show dist contents
	@ls -lh dist/ 2>/dev/null || dir dist 2>/dev/null

release: ## Tag and push a new release (usage: make release VERSION=1.0.1)
	@if [ -z "$(VERSION)" ]; then echo "Usage: make release VERSION=x.y.z"; exit 1; fi
	@echo "Releasing version $(VERSION)..."
	@echo "__version__ = \"$(VERSION)\"" > tfads/_version.py
	git add tfads/_version.py
	git commit -m "chore: bump version to $(VERSION)"
	git tag -a "v$(VERSION)" -m "Release v$(VERSION)"
	git push origin HEAD --tags
	@echo "Release v$(VERSION) tagged. Pushed to origin."
	@echo "CI will build and publish to PyPI automatically."

app: ## Launch the TFADS application
	$(VENV_PYTHON) -m tfads.app

build-exe: ## Build Windows executable via PyInstaller
	powershell -ExecutionPolicy Bypass -File scripts/build_windows_exe.ps1
