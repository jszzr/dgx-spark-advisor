from __future__ import annotations

import unittest

from dgx_spark_advisor.advisor import recommend
from dgx_spark_advisor.estimator import simulate
from dgx_spark_advisor.models import ClusterSpec, ModelSpec, SimulationBundle, WorkloadSpec


class EstimatorTests(unittest.TestCase):
    def test_high_concurrency_favors_replicas_when_model_fits(self) -> None:
        model = ModelSpec(
            name="70b",
            parameters_b=70,
            quantization="nvfp4",
            weight_gb=42,
            kv_cache_gb_per_1k_tokens=0.08,
        )
        workload = WorkloadSpec(
            name="batch",
            prompt_tokens=4096,
            output_tokens=256,
            concurrency=8,
            requests=64,
            objective="throughput",
        )
        bundle = SimulationBundle(
            model=model,
            workload=workload,
            cluster=ClusterSpec(),
            results=simulate(model, workload, ClusterSpec()),
        )

        self.assertEqual(recommend(bundle).winner.deployment.kind, "replica2")

    def test_large_model_makes_replica_memory_nonviable(self) -> None:
        model = ModelSpec(
            name="235b",
            parameters_b=235,
            quantization="nvfp4",
            weight_gb=132,
            kv_cache_gb_per_1k_tokens=0.2,
        )
        workload = WorkloadSpec(
            name="interactive",
            prompt_tokens=8192,
            output_tokens=512,
            concurrency=1,
            objective="latency",
        )
        results = simulate(model, workload, ClusterSpec())
        by_kind = {result.deployment.kind: result for result in results}

        self.assertTrue(by_kind["tp2"].viable)
        self.assertFalse(by_kind["replica2"].viable)


if __name__ == "__main__":
    unittest.main()
