# Backend Launch Notes

DGX Spark Advisor does not replace backend launchers. It generates candidate
layouts and benchmark/report artifacts. This document gives practical starting
points for real hardware validation.

## Before launching

Run:

```bash
PYTHONPATH=src python3 -m dgx_spark_advisor profile-ssh \
  --hosts spark spark2 \
  --timeout-s 30 \
  --out outputs/real-hardware/ssh-profiles.json
```

Check:

- both nodes can SSH
- the GPU is visible
- RoCE is active
- Docker or the backend runtime is available
- model weights are present or download credentials are configured

## Replica2 validation

Start one backend instance on each node. The exact command depends on your
installed backend and model cache. For an OpenAI-compatible vLLM-style server,
the target is:

```text
http://spark:8000/v1
http://spark2:8000/v1
```

Then run:

```bash
PYTHONPATH=src python3 -m dgx_spark_advisor bench-openai \
  --model examples/models/llama-70b-nvfp4.json \
  --workload examples/workloads/agent-long-context.json \
  --deployment-kind replica2 \
  --endpoints http://spark:8000/v1 http://spark2:8000/v1 \
  --out outputs/real-hardware/real-results.json
```

## TP2 validation

TP2 requires backend-specific distributed setup. Use `plan` to generate a
starting point:

```bash
PYTHONPATH=src python3 -m dgx_spark_advisor plan \
  --model examples/models/llama-70b-nvfp4.json \
  --workload examples/workloads/agent-long-context.json \
  --backend vllm \
  --out outputs/real-hardware/deployment-plan.md
```

After the TP2 server is reachable:

```bash
PYTHONPATH=src python3 -m dgx_spark_advisor bench-openai \
  --model examples/models/llama-70b-nvfp4.json \
  --workload examples/workloads/agent-long-context.json \
  --deployment-kind tp2 \
  --endpoints http://spark:8000/v1 \
  --out outputs/real-hardware/real-results.json
```

## Hybrid validation

Hybrid validation needs a main LLM endpoint plus measured auxiliary work such as
embedding, reranking, tool calls, or draft generation. Record the auxiliary
latency in the workload JSON as `auxiliary_ms`, then run `bench-openai` against
the main LLM endpoint with `--deployment-kind hybrid`.

## Report

When all candidate results are collected:

```bash
PYTHONPATH=src python3 -m dgx_spark_advisor advise \
  --results outputs/real-hardware/real-results.json \
  --out outputs/real-hardware/real-report.md
```

The report is only as strong as the benchmark bundle. Keep model, backend,
prompt length, output length, concurrency, and request count identical across
candidate layouts.
