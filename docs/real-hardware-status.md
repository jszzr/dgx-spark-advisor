# Real Hardware Status

This document records the sanitized state from the current two-node DGX Spark
profile path. Raw profile artifacts are intentionally kept under `outputs/` and
ignored by git.

## SSH aliases

- `spark`
- `spark2`

## Profile command

```bash
PYTHONPATH=src python3 -m dgx_spark_advisor profile-ssh \
  --hosts spark spark2 \
  --timeout-s 30 \
  --out outputs/real-hardware/ssh-profiles.json
```

## Observed profile summary

Both SSH aliases were reachable during local validation. Each node reported:

- Linux on `aarch64`
- Python 3.12
- NVIDIA driver `580.126.09`
- CUDA `13.0`
- GPU: `NVIDIA GB10`
- RoCE device visible through `ibv_devinfo`
- RoCE port state: `PORT_ACTIVE`
- Docker available

The system Python environment did not report installed `vllm`, `sglang`, or
`tensorrt_llm` packages. Docker images for vLLM/NIM-style backends were present,
but no OpenAI-compatible service was detected on common local ports during the
read-only probe.

## Benchmark status

Real profile validation is available and tested. Real LLM benchmark validation
requires starting a backend service on the two nodes, then using:

```bash
PYTHONPATH=src python3 -m dgx_spark_advisor bench-openai \
  --model examples/models/llama-70b-nvfp4.json \
  --workload examples/workloads/agent-long-context.json \
  --deployment-kind replica2 \
  --endpoints http://node-a:8000/v1 http://node-b:8000/v1 \
  --out outputs/real-hardware/real-results.json
```

Do not treat simulated results as hardware measurements.
