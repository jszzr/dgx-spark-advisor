# DGX Spark Advisor Design

## Goal

Build a small, reproducible advisor for two-node DGX Spark deployments. The
project should help users decide whether to run a workload as TP2, two full
replicas, or a hybrid agent layout.

The key research question is:

> In a small local AI cluster, where is the boundary between model parallelism
> and request parallelism?

## Scope

The first version focuses on:

- Two DGX Spark nodes.
- Three deployment candidates: `tp2`, `replica2`, and `hybrid`.
- Model, workload, and cluster specs as JSON.
- Simulated benchmark results for local development.
- Real benchmark result ingestion through a stable JSON schema.
- Markdown reports that explain the recommendation and uncertainty.
- Command templates for vLLM, SGLang, and TensorRT-LLM workflows.

## Non-goals

- Live traffic scheduling.
- Replacing Dynamo.
- Replacing backend-specific launchers.
- Claiming simulated results are real hardware measurements.
- Searching every possible micro-optimization.

## Architecture

```text
JSON specs -> candidate generator -> simulator or real results -> advisor -> report
```

Main components:

- `models.py`: typed data structures.
- `candidates.py`: the fixed two-node candidate space.
- `estimator.py`: deterministic local cost model.
- `advisor.py`: ranking and rationale logic.
- `report.py`: Markdown report rendering.
- `planner.py`: deployment command templates.
- `profiler.py`: local node profile capture.
- `cli.py`: user entrypoint.

## Why not pure rules

Pure rules hide the hard part. TP2 wins only when the compute or memory benefit
beats cross-node communication. Replica2 wins when the model fits and queueing
dominates. Hybrid wins only when agent-side auxiliary work is material.

The project therefore uses rules only to define candidates and viability checks.
The final choice comes from measured or simulated benchmark results.

## Validation strategy

Local validation:

- Unit tests for cost-model ordering.
- CLI tests for `simulate`, `advise`, and `plan`.
- Schema tests for result round-tripping.

Hardware validation:

- Run `profile` on both nodes.
- Generate candidate plans.
- Run backend-specific benchmarks.
- Feed real results into `advise`.

The repository can be complete without hardware access, but claims about real
DGX Spark performance require hardware benchmark files.
