from __future__ import annotations

import json
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from dgx_spark_advisor.openai_bench import benchmark_openai
from dgx_spark_advisor.models import WorkloadSpec


class _StreamingHandler(BaseHTTPRequestHandler):
    def do_POST(self) -> None:  # noqa: N802
        length = int(self.headers.get("content-length", "0"))
        if length:
            json.loads(self.rfile.read(length).decode("utf-8"))
        self.send_response(200)
        self.send_header("content-type", "text/event-stream")
        self.end_headers()
        for index in range(3):
            payload = {"choices": [{"delta": {"content": str(index)}}]}
            self.wfile.write(f"data: {json.dumps(payload)}\n\n".encode("utf-8"))
            self.wfile.flush()
        self.wfile.write(b"data: [DONE]\n\n")
        self.wfile.flush()

    def log_message(self, format: str, *args: object) -> None:
        return


class OpenAIBenchTests(unittest.TestCase):
    def test_streaming_endpoint_produces_result(self) -> None:
        server = ThreadingHTTPServer(("127.0.0.1", 0), _StreamingHandler)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            workload = WorkloadSpec(
                name="smoke",
                prompt_tokens=8,
                output_tokens=3,
                concurrency=2,
                requests=4,
            )
            result = benchmark_openai(
                endpoints=[f"http://127.0.0.1:{server.server_port}/v1"],
                model_id="test-model",
                workload=workload,
                deployment_kind="replica2",
                backend="vllm",
                timeout_s=5,
            )
        finally:
            server.shutdown()
            server.server_close()

        self.assertTrue(result.viable)
        self.assertEqual(result.deployment.kind, "replica2")
        self.assertGreater(result.output_tokens_per_s, 0)


if __name__ == "__main__":
    unittest.main()
