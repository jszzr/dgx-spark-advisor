from __future__ import annotations

import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


class CliTests(unittest.TestCase):
    def test_simulate_advise_and_plan(self) -> None:
        env = dict(os.environ)
        env["PYTHONPATH"] = str(ROOT / "src")
        with tempfile.TemporaryDirectory() as tmpdir:
            results = Path(tmpdir) / "results.json"
            report = Path(tmpdir) / "report.md"
            plan = Path(tmpdir) / "plan.md"

            self._run(
                [
                    "simulate",
                    "--model",
                    str(ROOT / "examples/models/llama-70b-nvfp4.json"),
                    "--workload",
                    str(ROOT / "examples/workloads/agent-long-context.json"),
                    "--out",
                    str(results),
                ],
                env,
            )
            self.assertTrue(results.exists())

            self._run(["advise", "--results", str(results), "--out", str(report)], env)
            self.assertIn("Recommended deployment", report.read_text(encoding="utf-8"))

            self._run(
                [
                    "plan",
                    "--model",
                    str(ROOT / "examples/models/llama-70b-nvfp4.json"),
                    "--workload",
                    str(ROOT / "examples/workloads/agent-long-context.json"),
                    "--out",
                    str(plan),
                ],
                env,
            )
            self.assertIn("replica2", plan.read_text(encoding="utf-8"))

    def _run(self, args: list[str], env: dict[str, str]) -> None:
        proc = subprocess.run(
            [sys.executable, "-m", "dgx_spark_advisor", *args],
            cwd=ROOT,
            env=env,
            check=False,
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )
        self.assertEqual(proc.returncode, 0, proc.stderr)


if __name__ == "__main__":
    unittest.main()
