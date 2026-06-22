from __future__ import annotations

import math

from .candidates import candidate_deployments
from .models import BenchmarkResult, ClusterSpec, DeploymentSpec, ModelSpec, WorkloadSpec


QUANT_BYTES = {
    "nvfp4": 0.58,
    "fp4": 0.58,
    "int4": 0.56,
    "fp8": 1.08,
    "int8": 1.05,
    "bf16": 2.05,
    "fp16": 2.05,
}


def estimate_weight_gb(model: ModelSpec) -> float:
    if model.weight_gb is not None:
        return model.weight_gb
    bytes_per_param = QUANT_BYTES.get(model.quantization, 1.08)
    return model.parameters_b * bytes_per_param


def estimate_kv_gb(model: ModelSpec, workload: WorkloadSpec) -> float:
    if model.kv_cache_gb_per_1k_tokens is not None:
        per_1k = model.kv_cache_gb_per_1k_tokens
    else:
        # A compact heuristic: KV cache scales roughly with model width and
        # active sequence count. It is intentionally conservative for advisor
        # decisions, and should be replaced by measured backend values.
        per_1k = 0.18 * (model.parameters_b / 70.0) ** 0.65
    active_tokens = workload.prompt_tokens + workload.output_tokens
    return per_1k * active_tokens / 1000.0 * max(1, workload.concurrency)


def simulate(
    model: ModelSpec,
    workload: WorkloadSpec,
    cluster: ClusterSpec,
    backend: str = "vllm",
) -> list[BenchmarkResult]:
    return [
        estimate_deployment(model, workload, cluster, deployment)
        for deployment in candidate_deployments(cluster, backend)
    ]


def estimate_deployment(
    model: ModelSpec,
    workload: WorkloadSpec,
    cluster: ClusterSpec,
    deployment: DeploymentSpec,
) -> BenchmarkResult:
    weight_gb = estimate_weight_gb(model)
    kv_gb = estimate_kv_gb(model, workload)
    memory_per_node = _memory_per_node(weight_gb, kv_gb, deployment)
    memory_viable = memory_per_node <= cluster.memory_gb_per_node * 0.92

    effective_prompt_tokens = workload.prompt_tokens * (1.0 - workload.prefix_reuse_ratio)
    single_prefill_tps = _single_node_prefill_tps(model, deployment.backend)
    single_tpot_ms = _single_node_tpot_ms(model, deployment.backend)
    notes: list[str] = []

    if deployment.kind == "tp2":
        prefill_tps = single_prefill_tps * _tp2_prefill_efficiency(cluster, model)
        tpot_ms = single_tpot_ms * _tp2_decode_efficiency(cluster, model)
        network_gbps = min(
            cluster.network_gbps * 0.86,
            28.0 * (model.parameters_b / 70.0) * (workload.concurrency ** 0.35),
        )
        capacity = 1.15
        gpu_util = 82.0
        if not memory_viable:
            notes.append("TP2 still exceeds the conservative per-node memory budget.")
        notes.append("TP2 trades lower per-request compute for cross-node communication.")
    elif deployment.kind == "replica2":
        prefill_tps = single_prefill_tps
        tpot_ms = single_tpot_ms
        network_gbps = 3.0
        capacity = 2.3
        gpu_util = min(94.0, 58.0 + workload.concurrency * 9.0)
        if not memory_viable:
            notes.append("Replica2 is not viable when one full replica exceeds one node.")
        notes.append("Replica2 avoids cross-node decode communication.")
    else:
        prefill_tps = single_prefill_tps * (1.0 + 0.08 * workload.prefix_reuse_ratio)
        tpot_ms = single_tpot_ms
        network_gbps = 6.0
        capacity = 1.2
        gpu_util = min(88.0, 50.0 + workload.concurrency * 7.0)
        if not memory_viable:
            notes.append("Hybrid is not viable when the main model exceeds one node.")
        notes.append("Hybrid only helps if auxiliary agent work is material.")

    ttft_s = effective_prompt_tokens / max(prefill_tps, 1.0)
    decode_s = workload.output_tokens * tpot_ms / 1000.0
    aux_s = _auxiliary_seconds(workload, deployment)
    service_s = ttft_s + decode_s + aux_s
    queue_s = _queue_seconds(service_s, workload.concurrency, capacity)
    end_to_end_s = service_s + queue_s
    effective_parallelism = min(float(workload.concurrency), capacity)
    req_tps = effective_parallelism / max(service_s, 0.001)
    wall_s = workload.requests / max(req_tps, 0.001)
    output_tps = workload.output_tokens * workload.requests / max(wall_s, 0.001)

    slo_viable = _slo_viable(workload, ttft_s, tpot_ms)
    viable = memory_viable and slo_viable
    reason = "viable"
    if not memory_viable:
        reason = "memory budget exceeded"
    elif not slo_viable:
        reason = "SLO not met"

    if deployment.kind == "hybrid" and workload.auxiliary_ms <= 0:
        notes.append("No auxiliary_ms was provided, so hybrid has little reason to win.")

    return BenchmarkResult(
        deployment=deployment,
        viable=viable,
        reason=reason,
        ttft_s=round(ttft_s, 3),
        tpot_ms=round(tpot_ms, 3),
        end_to_end_s=round(end_to_end_s, 3),
        output_tokens_per_s=round(output_tps, 3),
        request_throughput_per_s=round(req_tps, 4),
        memory_gb_per_node=round(memory_per_node, 3),
        network_gbps_estimated=round(network_gbps, 3),
        gpu_utilization_pct_estimated=round(gpu_util, 2),
        notes=notes,
    )


def _memory_per_node(
    weight_gb: float, kv_gb: float, deployment: DeploymentSpec
) -> float:
    overhead = 1.14
    if deployment.kind == "tp2":
        return (weight_gb + kv_gb) / 2.0 * overhead
    if deployment.kind == "replica2":
        return (weight_gb + kv_gb / 2.0) * overhead
    return (weight_gb + kv_gb) * overhead


def _single_node_prefill_tps(model: ModelSpec, backend: str) -> float:
    backend_factor = _backend_factor(backend)
    quant_factor = _quant_factor(model.quantization)
    return 960.0 * (70.0 / model.parameters_b) ** 0.88 * backend_factor * quant_factor


def _single_node_tpot_ms(model: ModelSpec, backend: str) -> float:
    backend_factor = _backend_factor(backend)
    quant_factor = _quant_factor(model.quantization)
    return 268.0 * (model.parameters_b / 70.0) ** 0.83 / backend_factor / quant_factor


def _backend_factor(backend: str) -> float:
    key = backend.lower()
    if key in {"tensorrt-llm", "trtllm", "trt-llm"}:
        return 1.18
    if key == "sglang":
        return 1.08
    return 1.0


def _quant_factor(quantization: str) -> float:
    key = quantization.lower()
    if key in {"nvfp4", "fp4", "int4"}:
        return 1.18
    if key in {"fp8", "int8"}:
        return 1.0
    return 0.68


def _tp2_prefill_efficiency(cluster: ClusterSpec, model: ModelSpec) -> float:
    network_penalty = (200.0 / max(cluster.network_gbps, 1.0)) ** 0.35
    size_penalty = 0.05 * math.log2(max(model.parameters_b, 1.0) / 70.0 + 1.0)
    return max(1.15, 1.64 - 0.10 * network_penalty - size_penalty)


def _tp2_decode_efficiency(cluster: ClusterSpec, model: ModelSpec) -> float:
    network_penalty = (200.0 / max(cluster.network_gbps, 1.0)) ** 0.25
    size_penalty = 0.04 * math.log2(max(model.parameters_b, 1.0) / 70.0 + 1.0)
    return min(0.82, max(0.45, 0.52 + 0.05 * network_penalty + size_penalty))


def _auxiliary_seconds(workload: WorkloadSpec, deployment: DeploymentSpec) -> float:
    aux_s = workload.auxiliary_ms / 1000.0
    if deployment.kind == "hybrid":
        return aux_s * 0.55
    return aux_s


def _queue_seconds(service_s: float, concurrency: int, capacity: float) -> float:
    if concurrency <= capacity:
        return 0.0
    waves = math.ceil(concurrency / capacity) - 1
    return service_s * waves * 0.32


def _slo_viable(workload: WorkloadSpec, ttft_s: float, tpot_ms: float) -> bool:
    if workload.ttft_slo_s is not None and ttft_s > workload.ttft_slo_s:
        return False
    if workload.tpot_slo_ms is not None and tpot_ms > workload.tpot_slo_ms:
        return False
    return True
