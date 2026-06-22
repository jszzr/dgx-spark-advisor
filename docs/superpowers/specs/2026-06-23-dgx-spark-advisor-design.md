# DGX Spark Advisor Design

## Objective

Develop and test a complete open-source repository for two-node DGX Spark
deployments. The repository evaluates TP2, two replicas, and hybrid layouts,
then produces reproducible benchmark artifacts, advisor reports, and basic
documentation.

## Assumption

The first version must be fully testable without physical DGX Spark hardware.
Real hardware support is provided through node profiling, deployment templates,
an OpenAI-compatible benchmark client, and a documented result schema.

## MVP

- Python CLI using only the standard library at runtime.
- JSON specs for model, workload, and cluster inputs.
- Candidate generation for `tp2`, `replica2`, and `hybrid`.
- Deterministic local simulation for no-hardware development.
- OpenAI-compatible streaming benchmark client for real vLLM/SGLang-style
  endpoints.
- Advisor ranking and Markdown reports.
- Hardware runbook and result schema documentation.
- Unit and CLI tests runnable in CI.

## Architecture

```text
model/workload/cluster JSON
  -> candidate generator
  -> simulation or measured OpenAI-compatible benchmark
  -> result bundle JSON
  -> advisor
  -> Markdown report
```

## Validation

Local validation is complete when:

- `make test` passes.
- `python -m compileall -q src tests` passes.
- `make simulate`, `make advise`, and `make plan` produce artifacts.

Hardware validation is complete only after two real DGX Spark nodes produce a
benchmark bundle covering the target deployment candidates.
