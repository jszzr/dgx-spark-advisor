# DGX Spark Advisor

DGX Spark Advisor is a small open-source CLI for answering a practical two-node
DGX Spark question:

> Should this workload use TP2, two independent replicas, or a hybrid layout?

The project is intentionally not a replacement for NVIDIA Dynamo, vLLM,
TensorRT-LLM, or SGLang. It sits before deployment: it benchmarks or simulates
candidate layouts, writes a reproducible report, and explains when the
recommendation is likely to flip.

## Why this exists

On a two-node local AI cluster, cross-node tensor parallelism and request-level
parallelism trade off different bottlenecks:

- TP2 can make a single model fit or reduce single-request compute time.
- TP2 also adds network communication on the critical path.
- Two replicas are often better for concurrent requests when the model fits on
  one node.
- Hybrid layouts can be better for agent systems where embedding, reranking,
  draft generation, or tool work competes with the main LLM.

Rules of thumb are useful, but they are not enough. This tool makes the decision
measurable.

## Current status

This repository is hardware-ready but hardware-optional:

- `simulate` runs a deterministic local cost model for TP2, replica2, and hybrid
  layouts.
- `advise` reads benchmark results and generates a Markdown recommendation.
- `plan` generates deployment command templates for a real two-node run.
- `profile` captures local machine and NVIDIA/InfiniBand command output when
  those tools are present.
- `profile-ssh` captures read-only profiles from remote Spark nodes over SSH.
- `summarize-profile` turns raw SSH profile JSON into a sanitized summary.
- `bench-openai` benchmarks OpenAI-compatible streaming endpoints and appends
  measured results to the advisor schema.

The local test suite does not require DGX Spark hardware.

## Quick start

```bash
make test
make simulate
make advise
```

Equivalent direct commands:

```bash
PYTHONPATH=src python3 -m dgx_spark_advisor simulate \
  --model examples/models/llama-70b-nvfp4.json \
  --workload examples/workloads/agent-long-context.json \
  --out outputs/simulated-results.json

PYTHONPATH=src python3 -m dgx_spark_advisor advise \
  --results outputs/simulated-results.json \
  --out outputs/advisor-report.md
```

## Real hardware workflow

1. Capture a profile on each node:

   ```bash
   PYTHONPATH=src python3 -m dgx_spark_advisor profile --out node-a-profile.json
   PYTHONPATH=src python3 -m dgx_spark_advisor profile --out node-b-profile.json
   ```

   Or capture both nodes from your workstation:

   ```bash
   PYTHONPATH=src python3 -m dgx_spark_advisor profile-ssh \
     --hosts spark spark2 \
     --out outputs/real-hardware/ssh-profiles.json
   ```

   Summarize the profile:

   ```bash
   PYTHONPATH=src python3 -m dgx_spark_advisor summarize-profile \
     --profile outputs/real-hardware/ssh-profiles.json \
     --md-out outputs/real-hardware/ssh-profile-summary.md
   ```

2. Generate a deployment plan:

   ```bash
   PYTHONPATH=src python3 -m dgx_spark_advisor plan \
     --model examples/models/llama-70b-nvfp4.json \
     --workload examples/workloads/agent-long-context.json \
     --backend vllm \
     --out deployment-plan.md
   ```

3. Run your backend benchmark using the generated layout commands.

4. If your backend exposes an OpenAI-compatible API, collect a result directly:

   ```bash
   PYTHONPATH=src python3 -m dgx_spark_advisor bench-openai \
     --model examples/models/llama-70b-nvfp4.json \
     --workload examples/workloads/agent-long-context.json \
     --deployment-kind replica2 \
     --endpoints http://node-a:8000/v1 http://node-b:8000/v1 \
     --out real-results.json
   ```

5. Or write benchmark results in the schema shown in `docs/result-schema.md`.
   Then run:

   ```bash
   PYTHONPATH=src python3 -m dgx_spark_advisor advise \
     --results real-results.json \
     --out real-report.md
   ```

See also:

- `docs/backend-launch.md` for backend launch and benchmark notes.
- `docs/real-hardware-status.md` for the current sanitized two-node profile
  status.
- `docs/github-publish.md` for publishing this repository to GitHub.

## Non-goals

- It does not schedule live production traffic.
- It does not replace backend-specific distributed launch tools.
- It does not claim simulated results are hardware measurements.
- It does not tune only for a single headline tokens/sec number.

## Repository layout

```text
src/dgx_spark_advisor/   Python package and CLI
examples/                Model, workload, and cluster specs
docs/                    Design notes, schemas, and hardware runbook
tests/                   Standard-library unittest suite
outputs/                 Generated user-facing reports, ignored by git
work/                    Scratch space, ignored by git
```

## License

MIT
