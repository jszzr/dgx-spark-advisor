# Contributing

Thanks for improving DGX Spark Advisor.

## Development setup

The project intentionally has no runtime dependencies.

```bash
git clone <repo-url>
cd dgx-spark-advisor
make test
```

For editable CLI usage:

```bash
PYTHONPATH=src python3 -m dgx_spark_advisor --help
```

## Useful checks

```bash
make test
PYTHONPATH=src python3 -m compileall -q src tests
make simulate
make advise
make plan
```

## Benchmark contributions

Hardware benchmark results are most useful when they include:

- exact model and quantization
- backend and version
- prompt tokens, output tokens, concurrency, and request count
- deployment kind: `tp2`, `replica2`, or `hybrid`
- TTFT, TPOT, end-to-end latency, and output tokens/sec
- node memory use and network telemetry when available

Do not submit benchmark claims without enough context to reproduce the run.
