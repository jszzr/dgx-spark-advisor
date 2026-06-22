from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Literal


DeploymentKind = Literal["tp2", "replica2", "hybrid"]
Objective = Literal["balanced", "latency", "throughput"]


@dataclass(frozen=True)
class ModelSpec:
    name: str
    parameters_b: float
    quantization: str = "nvfp4"
    model_id: str | None = None
    weight_gb: float | None = None
    kv_cache_gb_per_1k_tokens: float | None = None
    notes: str = ""

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "ModelSpec":
        return cls(
            name=str(data["name"]),
            parameters_b=float(data["parameters_b"]),
            quantization=str(data.get("quantization", "nvfp4")).lower(),
            model_id=data.get("model_id"),
            weight_gb=_optional_float(data.get("weight_gb")),
            kv_cache_gb_per_1k_tokens=_optional_float(
                data.get("kv_cache_gb_per_1k_tokens")
            ),
            notes=str(data.get("notes", "")),
        )

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class WorkloadSpec:
    name: str
    prompt_tokens: int
    output_tokens: int
    concurrency: int
    requests: int = 16
    prefix_reuse_ratio: float = 0.0
    auxiliary_ms: float = 0.0
    objective: Objective = "balanced"
    ttft_slo_s: float | None = None
    tpot_slo_ms: float | None = None
    notes: str = ""

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "WorkloadSpec":
        return cls(
            name=str(data["name"]),
            prompt_tokens=int(data["prompt_tokens"]),
            output_tokens=int(data["output_tokens"]),
            concurrency=int(data["concurrency"]),
            requests=int(data.get("requests", 16)),
            prefix_reuse_ratio=_clamp(float(data.get("prefix_reuse_ratio", 0.0))),
            auxiliary_ms=float(data.get("auxiliary_ms", 0.0)),
            objective=_objective(data.get("objective", "balanced")),
            ttft_slo_s=_optional_float(data.get("ttft_slo_s")),
            tpot_slo_ms=_optional_float(data.get("tpot_slo_ms")),
            notes=str(data.get("notes", "")),
        )

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class ClusterSpec:
    name: str = "two-dgx-spark"
    nodes: int = 2
    memory_gb_per_node: float = 128.0
    network_gbps: float = 200.0
    network_latency_us: float = 12.0
    gpu_name: str = "DGX Spark integrated Blackwell GPU"
    notes: str = (
        "Defaults are conservative placeholders. Replace them with measured "
        "profile data for real hardware decisions."
    )

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "ClusterSpec":
        return cls(
            name=str(data.get("name", "two-dgx-spark")),
            nodes=int(data.get("nodes", 2)),
            memory_gb_per_node=float(data.get("memory_gb_per_node", 128.0)),
            network_gbps=float(data.get("network_gbps", 200.0)),
            network_latency_us=float(data.get("network_latency_us", 12.0)),
            gpu_name=str(
                data.get("gpu_name", "DGX Spark integrated Blackwell GPU")
            ),
            notes=str(data.get("notes", "")),
        )

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class DeploymentSpec:
    kind: DeploymentKind
    backend: str
    tensor_parallel: int
    replicas: int
    description: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class BenchmarkResult:
    deployment: DeploymentSpec
    viable: bool
    reason: str
    ttft_s: float
    tpot_ms: float
    end_to_end_s: float
    output_tokens_per_s: float
    request_throughput_per_s: float
    memory_gb_per_node: float
    network_gbps_estimated: float
    gpu_utilization_pct_estimated: float
    notes: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["deployment"] = self.deployment.to_dict()
        return data

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "BenchmarkResult":
        deployment = DeploymentSpec(**data["deployment"])
        return cls(
            deployment=deployment,
            viable=bool(data["viable"]),
            reason=str(data.get("reason", "")),
            ttft_s=float(data["ttft_s"]),
            tpot_ms=float(data["tpot_ms"]),
            end_to_end_s=float(data["end_to_end_s"]),
            output_tokens_per_s=float(data["output_tokens_per_s"]),
            request_throughput_per_s=float(data["request_throughput_per_s"]),
            memory_gb_per_node=float(data["memory_gb_per_node"]),
            network_gbps_estimated=float(data["network_gbps_estimated"]),
            gpu_utilization_pct_estimated=float(
                data["gpu_utilization_pct_estimated"]
            ),
            notes=[str(item) for item in data.get("notes", [])],
        )


@dataclass(frozen=True)
class SimulationBundle:
    model: ModelSpec
    workload: WorkloadSpec
    cluster: ClusterSpec
    results: list[BenchmarkResult]

    def to_dict(self) -> dict[str, Any]:
        return {
            "model": self.model.to_dict(),
            "workload": self.workload.to_dict(),
            "cluster": self.cluster.to_dict(),
            "results": [result.to_dict() for result in self.results],
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "SimulationBundle":
        return cls(
            model=ModelSpec.from_dict(data["model"]),
            workload=WorkloadSpec.from_dict(data["workload"]),
            cluster=ClusterSpec.from_dict(data["cluster"]),
            results=[BenchmarkResult.from_dict(item) for item in data["results"]],
        )


def _optional_float(value: Any) -> float | None:
    if value is None:
        return None
    return float(value)


def _clamp(value: float) -> float:
    return max(0.0, min(1.0, value))


def _objective(value: Any) -> Objective:
    text = str(value).lower()
    if text in {"balanced", "latency", "throughput"}:
        return text  # type: ignore[return-value]
    msg = f"unknown objective {value!r}; expected balanced, latency, or throughput"
    raise ValueError(msg)
