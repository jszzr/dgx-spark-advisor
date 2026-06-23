# GitHub Publish Guide

This repository is ready to publish after GitHub authentication is available.

## Prerequisites

```bash
gh --version
gh auth status
```

If not authenticated:

```bash
gh auth login
```

## Create and push a public repository

From the repository root:

```bash
scripts/publish_github.sh dgx-spark-advisor
```

## Repository settings

Suggested topics:

```text
dgx-spark
llm-inference
benchmark
vllm
sglang
tensorrt-llm
distributed-inference
```

Suggested About text:

```text
Benchmark and advise TP2 vs two replicas vs hybrid layouts on two-node DGX Spark clusters.
```

## First release

After CI passes on `main`:

```bash
git tag v0.1.0
git push origin v0.1.0
gh release create v0.1.0 --notes-file RELEASE.md
```

Before publishing a release, re-run the checks in `RELEASE.md`.
