from __future__ import annotations

import subprocess
import unittest
from unittest.mock import patch

from dgx_spark_advisor.profiler import capture_ssh_profiles


class ProfilerTests(unittest.TestCase):
    def test_capture_ssh_profiles_records_each_host(self) -> None:
        def fake_run(
            command: list[str],
            check: bool,
            text: bool,
            stdout: int,
            stderr: int,
            timeout: float,
        ) -> subprocess.CompletedProcess[str]:
            host = command[-2]
            return subprocess.CompletedProcess(
                command,
                0,
                stdout=f"## hostname\n{host}\n",
                stderr="",
            )

        with patch("subprocess.run", side_effect=fake_run):
            result = capture_ssh_profiles(["spark", "spark2"], timeout_s=5)

        self.assertEqual(result["kind"], "ssh-profile")
        self.assertEqual([item["host"] for item in result["hosts"]], ["spark", "spark2"])
        self.assertTrue(result["hosts"][0]["capture"]["available"])


if __name__ == "__main__":
    unittest.main()
