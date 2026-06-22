# Result Schema

`advise` reads a JSON object with this top-level shape:

```json
{
  "model": {},
  "workload": {},
  "cluster": {},
  "results": []
}
```

The easiest way to see a complete file is:

```bash
PYTHONPATH=src python3 -m dgx_spark_advisor simulate \
  --model examples/models/llama-70b-nvfp4.json \
  --workload examples/workloads/agent-long-context.json \
  --out outputs/simulated-results.json
```

Each result item must contain:

```json
{
  "deployment": {
    "kind": "tp2",
    "backend": "vllm",
    "tensor_parallel": 2,
    "replicas": 1,
    "description": "..."
  },
  "viable": true,
  "reason": "viable",
  "ttft_s": 15.2,
  "tpot_ms": 140.0,
  "end_to_end_s": 160.0,
  "output_tokens_per_s": 80.0,
  "request_throughput_per_s": 0.08,
  "memory_gb_per_node": 80.0,
  "network_gbps_estimated": 40.0,
  "gpu_utilization_pct_estimated": 85.0,
  "notes": ["optional note"]
}
```

When using real hardware, set `network_gbps_estimated` and
`gpu_utilization_pct_estimated` to measured averages if available. If they are
not available, use `0` and explain the missing measurement in `notes`.
