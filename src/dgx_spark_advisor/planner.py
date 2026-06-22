from __future__ import annotations

from .candidates import candidate_deployments
from .models import ClusterSpec, DeploymentSpec, ModelSpec, WorkloadSpec


def render_plan(
    model: ModelSpec,
    workload: WorkloadSpec,
    cluster: ClusterSpec,
    backend: str,
) -> str:
    lines = [
        "# Two-Node DGX Spark Deployment Plan",
        "",
        f"Model: `{model.model_id or model.name}`",
        f"Backend: `{backend}`",
        f"Workload: `{workload.name}`",
        "",
        "This file contains command templates. Validate backend-specific flags against your installed version before a real run.",
        "",
    ]
    for deployment in candidate_deployments(cluster, backend):
        lines.extend(_section(model, workload, deployment))
    return "\n".join(lines)


def _section(
    model: ModelSpec,
    workload: WorkloadSpec,
    deployment: DeploymentSpec,
) -> list[str]:
    if deployment.kind == "tp2":
        return _tp2_section(model, workload, deployment)
    if deployment.kind == "replica2":
        return _replica2_section(model, workload, deployment)
    return _hybrid_section(model, workload, deployment)


def _tp2_section(
    model: ModelSpec,
    workload: WorkloadSpec,
    deployment: DeploymentSpec,
) -> list[str]:
    model_id = model.model_id or model.name
    return [
        f"## {deployment.kind}: tensor parallel across both nodes",
        "",
        deployment.description,
        "",
        "Node A:",
        "",
        "```bash",
        "export HEAD_NODE_ADDR=<node-a-ip>",
        "export NODE_RANK=0",
        _serve_command(model_id, workload, deployment, distributed=True),
        "```",
        "",
        "Node B:",
        "",
        "```bash",
        "export HEAD_NODE_ADDR=<node-a-ip>",
        "export NODE_RANK=1",
        _serve_command(model_id, workload, deployment, distributed=True),
        "```",
        "",
    ]


def _replica2_section(
    model: ModelSpec,
    workload: WorkloadSpec,
    deployment: DeploymentSpec,
) -> list[str]:
    model_id = model.model_id or model.name
    return [
        f"## {deployment.kind}: one full replica per node",
        "",
        deployment.description,
        "",
        "Node A:",
        "",
        "```bash",
        _serve_command(model_id, workload, deployment, port=8000),
        "```",
        "",
        "Node B:",
        "",
        "```bash",
        _serve_command(model_id, workload, deployment, port=8000),
        "```",
        "",
        "Benchmark both endpoints through your load balancer or benchmark client:",
        "",
        "```bash",
        "PYTHONPATH=src python3 -m dgx_spark_advisor bench-openai \\",
        "  --model examples/models/llama-70b-nvfp4.json \\",
        "  --workload examples/workloads/agent-long-context.json \\",
        "  --deployment-kind replica2 \\",
        "  --endpoints http://node-a:8000/v1 http://node-b:8000/v1 \\",
        "  --out real-results.json",
        "```",
        "",
    ]


def _hybrid_section(
    model: ModelSpec,
    workload: WorkloadSpec,
    deployment: DeploymentSpec,
) -> list[str]:
    model_id = model.model_id or model.name
    return [
        f"## {deployment.kind}: main LLM plus auxiliary node",
        "",
        deployment.description,
        "",
        "Node A, main LLM:",
        "",
        "```bash",
        _serve_command(model_id, workload, deployment, port=8000),
        "```",
        "",
        "Node B, auxiliary service placeholder:",
        "",
        "```bash",
        "# Start embedding, reranking, draft model, or tool services here.",
        "# Then include measured auxiliary latency in the workload JSON.",
        "```",
        "",
    ]


def _serve_command(
    model_id: str,
    workload: WorkloadSpec,
    deployment: DeploymentSpec,
    port: int = 8000,
    distributed: bool = False,
) -> str:
    if deployment.backend.lower() in {"vllm", "vllm-openai"}:
        command = (
            f"vllm serve {model_id} --host 0.0.0.0 --port {port} "
            f"--tensor-parallel-size {deployment.tensor_parallel} "
            f"--max-model-len {workload.prompt_tokens + workload.output_tokens}"
        )
        if distributed:
            return (
                "# Configure your distributed executor according to your vLLM version.\n"
                + command
            )
        return command
    if deployment.backend.lower() in {"sglang", "sgl"}:
        return (
            f"python -m sglang.launch_server --model-path {model_id} "
            f"--host 0.0.0.0 --port {port} --tp {deployment.tensor_parallel}"
        )
    if deployment.backend.lower() in {"tensorrt-llm", "trtllm", "trt-llm"}:
        return (
            "# Build the TensorRT-LLM engine first, then launch the server for "
            f"{model_id} with tensor parallel size {deployment.tensor_parallel}."
        )
    return f"# Unknown backend {deployment.backend!r}; insert backend launch command here."
