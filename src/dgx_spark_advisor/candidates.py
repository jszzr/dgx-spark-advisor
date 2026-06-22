from __future__ import annotations

from .models import ClusterSpec, DeploymentSpec


def candidate_deployments(cluster: ClusterSpec, backend: str) -> list[DeploymentSpec]:
    if cluster.nodes != 2:
        raise ValueError("this MVP supports exactly two DGX Spark nodes")
    return [
        DeploymentSpec(
            kind="tp2",
            backend=backend,
            tensor_parallel=2,
            replicas=1,
            description=(
                "One model instance split across both nodes with tensor "
                "parallelism. Useful when the model does not fit on one node "
                "or when single-request latency dominates."
            ),
        ),
        DeploymentSpec(
            kind="replica2",
            backend=backend,
            tensor_parallel=1,
            replicas=2,
            description=(
                "One full model replica per node. Useful when the model fits "
                "on one node and request concurrency matters."
            ),
        ),
        DeploymentSpec(
            kind="hybrid",
            backend=backend,
            tensor_parallel=1,
            replicas=1,
            description=(
                "Main model on one node and auxiliary agent work on the other "
                "node, such as embedding, reranking, draft generation, or tools."
            ),
        ),
    ]
