from __future__ import annotations

import unittest

from dgx_spark_advisor.profile_summary import render_summary_markdown, summarize_ssh_profile


class ProfileSummaryTests(unittest.TestCase):
    def test_summarizes_gpu_roce_and_backends(self) -> None:
        profile = {
            "created_at": "2026-06-23T00:00:00Z",
            "hosts": [
                {
                    "host": "spark",
                    "capture": {
                        "available": True,
                        "returncode": 0,
                        "stdout": """## hostname
spark-eddd

## uname
Linux spark-eddd 6.17.0-1014-nvidia aarch64

## python
Python 3.12.3

## nvidia-smi
| NVIDIA-SMI 580.126.09 Driver Version: 580.126.09 CUDA Version: 13.0 |
|   0  NVIDIA GB10                    On  |

## ibv_devinfo
state: PORT_ACTIVE (4)

## backends
WARNING: Package(s) not found: sglang, tensorrt_llm, vllm

## docker
Docker version 29.1.3
""",
                        "stderr": "",
                    },
                }
            ],
        }

        summary = summarize_ssh_profile(profile)
        host = summary["hosts"][0]
        self.assertTrue(summary["all_hosts_reachable"])
        self.assertTrue(summary["all_gpu_visible"])
        self.assertTrue(summary["all_roce_active"])
        self.assertEqual(host["gpu"], "NVIDIA GB10")
        self.assertFalse(host["python_backends"]["vllm"])

        markdown = render_summary_markdown(summary)
        self.assertIn("NVIDIA GB10", markdown)
        self.assertIn("none detected", markdown)


if __name__ == "__main__":
    unittest.main()
