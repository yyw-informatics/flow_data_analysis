# Convenience targets for the rare-event-flow-sensitivity pipeline.
# Run `make all` for the full reproducible build (data -> pipeline -> dashboard -> previews).

PYTHON ?= python3

.PHONY: all data pipeline dashboard previews serve test clean

all: pipeline previews

data:
	$(PYTHON) scripts/01_generate_data.py

pipeline:
	$(PYTHON) scripts/run_all.py

dashboard:
	$(PYTHON) scripts/06_dashboard.py

previews:
	$(PYTHON) scripts/make_previews.py

# Serve the dashboard locally so its iframes load (browsers block file:// iframes in Chrome).
# Then open http://localhost:8000/dashboard.html
serve:
	cd outputs && $(PYTHON) -m http.server

test:
	pytest

# Remove generated tables/assets but keep the tracked dashboard bundle, the .gitkeep
# placeholder, and the committed synthetic data/raw_flow_data.csv.
clean:
	find outputs -type f ! -name '.gitkeep' ! -name 'dashboard.html' ! -path '*/sensitivity_dashboard_assets/*' ! -name 'sankey_bcell_hierarchy_schematic.html' -delete
