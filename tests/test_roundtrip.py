from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from dgx_spark_advisor.estimator import simulate
from dgx_spark_advisor.io import load_bundle, write_json
from dgx_spark_advisor.models import ClusterSpec, ModelSpec, SimulationBundle, WorkloadSpec


class RoundTripTests(unittest.TestCase):
    def test_bundle_round_trips_through_json(self) -> None:
        model = ModelSpec(name="tiny", parameters_b=7)
        workload = WorkloadSpec(
            name="short",
            prompt_tokens=1024,
            output_tokens=128,
            concurrency=2,
        )
        bundle = SimulationBundle(
            model=model,
            workload=workload,
            cluster=ClusterSpec(),
            results=simulate(model, workload, ClusterSpec()),
        )

        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "bundle.json"
            write_json(path, bundle.to_dict())
            loaded = load_bundle(path)

        self.assertEqual(loaded.model.name, "tiny")
        self.assertEqual(len(loaded.results), 3)
        self.assertEqual(loaded.results[0].deployment.kind, "tp2")


if __name__ == "__main__":
    unittest.main()
