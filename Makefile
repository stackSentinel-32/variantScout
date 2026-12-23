ifeq ($(OS),Windows_NT)
PYTHON ?= .venv/Scripts/python.exe
else
PYTHON ?= .venv/bin/python
endif

.PHONY: install test test-integration pipeline publish app lint

install:
	python -m venv .venv
	$(PYTHON) -m pip install -r requirements.txt
	$(PYTHON) -m pip install --no-deps --no-build-isolation -e .

test:
	$(PYTHON) -m pytest -v

test-integration:
	$(PYTHON) -m pytest -m integration -v

pipeline:
	$(PYTHON) -m variantscout.pipeline

publish:
	$(PYTHON) -m variantscout.pipeline --publish --recompute

app:
	$(PYTHON) -m streamlit run app/app.py

lint:
	$(PYTHON) -m ruff check src app tests
