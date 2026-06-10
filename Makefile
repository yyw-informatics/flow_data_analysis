# Convenience targets for the rare-event-flow-sensitivity pipeline.
# Run `make all` for the full reproducible build (data -> pipeline -> dashboard -> previews).

PYTHON ?= python3

.PHONY: all data pipeline dashboard previews test clean

all: pipeline previews

data:
	$(PYTHON) scripts/01_generate_data.py

pipeline:
	$(PYTHON) scripts/run_all.py

dashboard:
	$(PYTHON) scripts/06_dashboard.py

previews:
	$(PYTHON) scripts/make_previews.py

test:
	pytest

# Remove generated outputs but keep the tracked dashboard, the .gitkeep
# placeholder, and the committed synthetic data/raw_flow_data.csv.
clean:
	find outputs -type f ! -name '.gitkeep' ! -name 'dashboard.html' -delete
