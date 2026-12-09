# Checks of the release that need no GPU and no dataset. Run from the repository root.
#
#   make test       unit tests and checks of the release (pytest)
#   make dry-run    print the trainer command of every run of the paper, run nothing
#   make tables     rebuild the tables from the shipped logs and compare them with the paper
#   make figures    draw the figures that need no dataset images
#   make check      all of the above
#   make runs-doc   write docs/RUNS.md again from configs/paper_runs.json
#   make clean      remove caches and the output folders results/out and figures/out
#
# Another interpreter, for example the uv environment: make test PYTHON=.venv/bin/python

PYTHON ?= python

.PHONY: help test dry-run tables figures check runs-doc clean

help:
	@sed -n '1,11p' Makefile

test:
	$(PYTHON) -m pytest -q

dry-run:
	$(PYTHON) scripts/launch.py paper --item all --dry-run

# Tables 2 and 3, Table 1, Supp. Table S2 and the judge-call saving. Outputs go to results/out.
tables:
	$(PYTHON) analysis/make_tables.py --table all --check
	$(PYTHON) analysis/hack_metrics.py --check
	$(PYTHON) analysis/care_checks.py --check
	$(PYTHON) analysis/judge_calls.py --check

# Fig. 4 and the supplement parts that use logs only. Outputs go to figures/out.
figures:
	$(PYTHON) figures/make_fig4_time.py
	$(PYTHON) figures/make_supp_figs.py dynamics error_types calibration

check: test dry-run tables figures

runs-doc:
	$(PYTHON) scripts/launch.py list --markdown > docs/RUNS.md

clean:
	rm -rf results/out figures/out .pytest_cache
	find . -name __pycache__ -type d -prune -exec rm -rf {} +
