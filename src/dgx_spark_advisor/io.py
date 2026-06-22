from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from .models import ClusterSpec, ModelSpec, SimulationBundle, WorkloadSpec


def read_json(path: str | Path) -> dict[str, Any]:
    with Path(path).open("r", encoding="utf-8") as handle:
        data = json.load(handle)
    if not isinstance(data, dict):
        raise ValueError(f"{path} must contain a JSON object")
    return data


def write_json(path: str | Path, data: dict[str, Any]) -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("w", encoding="utf-8") as handle:
        json.dump(data, handle, indent=2, sort_keys=True)
        handle.write("\n")


def load_model(path: str | Path) -> ModelSpec:
    return ModelSpec.from_dict(read_json(path))


def load_workload(path: str | Path) -> WorkloadSpec:
    return WorkloadSpec.from_dict(read_json(path))


def load_cluster(path: str | Path | None) -> ClusterSpec:
    if path is None:
        return ClusterSpec()
    return ClusterSpec.from_dict(read_json(path))


def load_bundle(path: str | Path) -> SimulationBundle:
    return SimulationBundle.from_dict(read_json(path))
