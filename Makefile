.PHONY: test simulate advise plan

PYTHON ?= python3
PYTHONPATH := src

test:
	PYTHONPATH=$(PYTHONPATH) $(PYTHON) -m unittest discover -s tests

simulate:
	PYTHONPATH=$(PYTHONPATH) $(PYTHON) -m dgx_spark_advisor simulate \
		--model examples/models/llama-70b-nvfp4.json \
		--workload examples/workloads/agent-long-context.json \
		--out outputs/simulated-results.json

advise:
	PYTHONPATH=$(PYTHONPATH) $(PYTHON) -m dgx_spark_advisor advise \
		--results outputs/simulated-results.json \
		--out outputs/advisor-report.md

plan:
	PYTHONPATH=$(PYTHONPATH) $(PYTHON) -m dgx_spark_advisor plan \
		--model examples/models/llama-70b-nvfp4.json \
		--workload examples/workloads/agent-long-context.json \
		--out outputs/deployment-plan.md
