#!/usr/bin/env bash
set -euo pipefail

repo_name="${1:-dgx-spark-advisor}"
description="Benchmark and advise TP2 vs replicas vs hybrid layouts on two-node DGX Spark clusters"

if ! command -v gh >/dev/null 2>&1; then
  echo "gh is required. Install it with: brew install gh" >&2
  exit 1
fi

if ! gh auth status >/dev/null 2>&1; then
  echo "GitHub CLI is not authenticated. Run: gh auth login" >&2
  exit 1
fi

if [ -n "$(git status --porcelain)" ]; then
  echo "Working tree is not clean. Commit or discard changes before publishing." >&2
  git status --short >&2
  exit 1
fi

make test
PYTHONPATH=src python3 -m compileall -q src tests
make simulate
make advise
make plan

if git remote get-url origin >/dev/null 2>&1; then
  git push -u origin "$(git branch --show-current)"
else
  gh repo create "$repo_name" \
    --public \
    --source . \
    --remote origin \
    --description "$description" \
    --push
fi

gh repo edit --add-topic dgx-spark \
  --add-topic llm-inference \
  --add-topic benchmark \
  --add-topic vllm \
  --add-topic sglang \
  --add-topic tensorrt-llm \
  --add-topic distributed-inference

gh repo view --web
