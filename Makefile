.PHONY: check demo

PY ?= .venv/bin/python
PIP ?= .venv/bin/pip

install:
	python3 -m venv .venv
	$(PIP) install -e ".[dev]"

check:
	$(PY) -m ruff check src tests
	$(PY) -m ruff format --check src tests
	$(PY) -m pytest -q
	$(PY) -m ragbench.cli eval --fail-below 0.75

demo:
	$(PY) -m ragbench.cli ask "What is the Enterprise API rate limit per minute?"
	$(PY) -m ragbench.cli eval