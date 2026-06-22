# Release Checklist

Use this checklist before publishing a GitHub release.

## Required checks

```bash
make test
PYTHONPATH=src python3 -m compileall -q src tests
make simulate
make advise
make plan
PYTHONPATH=src python3 -m dgx_spark_advisor profile-ssh \
  --hosts spark spark2 \
  --timeout-s 30 \
  --out outputs/real-hardware/ssh-profiles.json
```

## Manual checks

- Confirm `outputs/` artifacts are ignored and not staged.
- Confirm `README.md` quick start works from a clean clone.
- Confirm `docs/hardware-runbook.md` describes the exact real-hardware flow.
- Confirm `docs/real-hardware-status.md` is sanitized before committing.
- Confirm the release notes distinguish simulated results from measured results.

## Suggested first release notes

```markdown
## v0.1.0

Initial release of DGX Spark Advisor.

- Compare TP2, two replicas, and hybrid two-node layouts.
- Generate simulated benchmark bundles and Markdown advisor reports.
- Capture local and SSH-based hardware profiles.
- Benchmark OpenAI-compatible streaming endpoints.
- Provide examples, docs, tests, and GitHub Actions CI.
```
