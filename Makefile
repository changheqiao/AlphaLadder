PYTHON ?= python3
DATA ?= fixture
ADAPTER ?= fake
STRUCT ?= lead
N ?= 1
SEED ?= 0
RUNS ?= runs
ARGS ?=

.PHONY: example trial preflight test validate-data baselines sweep manifest score report

example:
	$(PYTHON) examples/minimal/run.py $(ARGS)

trial:
	$(PYTHON) -m orchestrator.cli trial --data "$(DATA)" --output "$(RUNS)" --adapter "$(ADAPTER)" --structure "$(STRUCT)" --n "$(N)" --seed "$(SEED)" $(ARGS)

preflight:
	$(PYTHON) -m orchestrator.cli trial --preflight --data "$(DATA)" --output "$(RUNS)" --adapter "$(ADAPTER)" --structure "$(STRUCT)" --n "$(N)" --seed "$(SEED)" $(ARGS)

test:
	$(PYTHON) -m pytest -q

validate-data:
	$(PYTHON) -m orchestrator.cli validate-data "$(DATA)" $(ARGS)

baselines:
	$(PYTHON) -m orchestrator.cli baselines --data "$(DATA)" --output "$(RUNS)" $(ARGS)

sweep:
	$(PYTHON) -m orchestrator.sweep --data "$(DATA)" --output "$(RUNS)" --adapter "$(ADAPTER)" $(ARGS)

manifest:
	$(PYTHON) -m score.manifest $(ARGS)

score:
	$(PYTHON) -m score.score_oos $(ARGS)

report:
	$(PYTHON) -m analysis.results_page $(ARGS)
