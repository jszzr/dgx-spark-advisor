# Two-Node DGX Spark Hardware Runbook

This runbook describes how to use the repository on real hardware.

## 1. Profile both nodes

Run on node A and node B:

```bash
PYTHONPATH=src python3 -m dgx_spark_advisor profile --out node-profile.json
```

The profile command captures available output from:

- `nvidia-smi`
- `nvidia-smi topo -m`
- `ibstat`
- `ibv_devinfo`
- `uname -a`

Missing commands are recorded as unavailable instead of failing the run.

If your workstation has SSH aliases for both nodes, capture both at once:

```bash
PYTHONPATH=src python3 -m dgx_spark_advisor profile-ssh \
  --hosts spark spark2 \
  --out outputs/real-hardware/ssh-profiles.json
```

Then create a sanitized summary:

```bash
PYTHONPATH=src python3 -m dgx_spark_advisor summarize-profile \
  --profile outputs/real-hardware/ssh-profiles.json \
  --md-out outputs/real-hardware/ssh-profile-summary.md
```

## 2. Generate a deployment plan

```bash
PYTHONPATH=src python3 -m dgx_spark_advisor plan \
  --model examples/models/llama-70b-nvfp4.json \
  --workload examples/workloads/agent-long-context.json \
  --backend vllm \
  --out deployment-plan.md
```

The generated plan is a template. Distributed launch details differ by backend
version, so verify the flags against your installed vLLM, SGLang, or
TensorRT-LLM release.

## 3. Run benchmarks

For each candidate, collect at least:

- TTFT
- TPOT
- end-to-end latency
- output tokens/sec
- request throughput
- per-node memory use
- network throughput if available

Use the same model, prompt length, output length, concurrency, and request count
for every candidate.

If the backend exposes an OpenAI-compatible streaming API, use:

```bash
PYTHONPATH=src python3 -m dgx_spark_advisor bench-openai \
  --model examples/models/llama-70b-nvfp4.json \
  --workload examples/workloads/agent-long-context.json \
  --deployment-kind replica2 \
  --endpoints http://node-a:8000/v1 http://node-b:8000/v1 \
  --out real-results.json
```

Run the command once per candidate deployment, changing `--deployment-kind` and
`--endpoints` to match the active layout. Existing result files are updated by
replacing the entry for the same deployment kind.

## 4. Render the report

Write results using `docs/result-schema.md`, then run:

```bash
PYTHONPATH=src python3 -m dgx_spark_advisor advise \
  --results real-results.json \
  --out real-report.md
```

## Interpretation

A close result is more useful than a dramatic recommendation. If TP2 and
replica2 are within 10-15%, the important discovery is the decision boundary:
small changes in context length, concurrency, backend, or cache reuse may flip
the winner.
