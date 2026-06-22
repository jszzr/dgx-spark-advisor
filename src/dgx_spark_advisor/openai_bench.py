from __future__ import annotations

import json
import statistics
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

from .models import BenchmarkResult, DeploymentKind, DeploymentSpec, WorkloadSpec


@dataclass(frozen=True)
class RequestSample:
    ok: bool
    ttft_s: float
    duration_s: float
    chunks: int
    error: str = ""


def benchmark_openai(
    endpoints: list[str],
    model_id: str,
    workload: WorkloadSpec,
    deployment_kind: DeploymentKind,
    backend: str,
    prompt_file: str | None = None,
    timeout_s: float = 600.0,
) -> BenchmarkResult:
    if not endpoints:
        raise ValueError("at least one endpoint is required")

    prompt = _prompt(prompt_file, workload.prompt_tokens)
    deployment = _deployment(deployment_kind, backend)
    started = time.perf_counter()
    samples: list[RequestSample] = []
    with ThreadPoolExecutor(max_workers=workload.concurrency) as executor:
        futures = []
        for index in range(workload.requests):
            endpoint = endpoints[index % len(endpoints)]
            futures.append(
                executor.submit(
                    _one_request,
                    endpoint,
                    model_id,
                    prompt,
                    workload.output_tokens,
                    timeout_s,
                )
            )
        for future in as_completed(futures):
            samples.append(future.result())
    wall_s = max(time.perf_counter() - started, 0.001)

    successes = [sample for sample in samples if sample.ok]
    failures = [sample for sample in samples if not sample.ok]
    if successes:
        ttft_s = statistics.median(sample.ttft_s for sample in successes)
        duration_s = statistics.median(sample.duration_s for sample in successes)
        total_chunks = sum(max(sample.chunks, 1) for sample in successes)
        generated_units = max(total_chunks, len(successes))
        tpot_ms = max(
            0.0,
            statistics.median(
                _sample_tpot_ms(sample)
                for sample in successes
                if sample.duration_s >= sample.ttft_s
            ),
        )
    else:
        ttft_s = 0.0
        duration_s = 0.0
        generated_units = 0
        tpot_ms = 0.0

    viable = not failures and bool(successes)
    reason = "viable" if viable else f"{len(failures)} request(s) failed"
    notes = [
        "OpenAI-compatible benchmark uses streaming chunks as token proxies.",
        "Set memory and network fields from external telemetry if available.",
    ]
    notes.extend(_failure_notes(failures))

    return BenchmarkResult(
        deployment=deployment,
        viable=viable,
        reason=reason,
        ttft_s=round(ttft_s, 3),
        tpot_ms=round(tpot_ms, 3),
        end_to_end_s=round(duration_s, 3),
        output_tokens_per_s=round(generated_units / wall_s, 3),
        request_throughput_per_s=round(len(successes) / wall_s, 4),
        memory_gb_per_node=0.0,
        network_gbps_estimated=0.0,
        gpu_utilization_pct_estimated=0.0,
        notes=notes,
    )


def _one_request(
    endpoint: str,
    model_id: str,
    prompt: str,
    output_tokens: int,
    timeout_s: float,
) -> RequestSample:
    url = _chat_url(endpoint)
    payload = {
        "model": model_id,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": output_tokens,
        "temperature": 0,
        "stream": True,
    }
    body = json.dumps(payload).encode("utf-8")
    request = urllib.request.Request(
        url,
        data=body,
        headers={"content-type": "application/json"},
        method="POST",
    )
    started = time.perf_counter()
    first_chunk: float | None = None
    chunks = 0
    try:
        with urllib.request.urlopen(request, timeout=timeout_s) as response:
            for raw_line in response:
                line = raw_line.decode("utf-8", errors="replace").strip()
                if not line.startswith("data:"):
                    continue
                data = line[5:].strip()
                if data == "[DONE]":
                    break
                if first_chunk is None:
                    first_chunk = time.perf_counter()
                chunks += 1
    except urllib.error.HTTPError as exc:
        return RequestSample(False, 0.0, time.perf_counter() - started, 0, str(exc))
    except urllib.error.URLError as exc:
        return RequestSample(False, 0.0, time.perf_counter() - started, 0, str(exc))
    except TimeoutError as exc:
        return RequestSample(False, 0.0, time.perf_counter() - started, 0, str(exc))

    ended = time.perf_counter()
    if first_chunk is None:
        first_chunk = ended
        chunks = max(chunks, 1)
    return RequestSample(True, first_chunk - started, ended - started, chunks)


def _chat_url(endpoint: str) -> str:
    endpoint = endpoint.rstrip("/")
    if endpoint.endswith("/chat/completions"):
        return endpoint
    if endpoint.endswith("/v1"):
        return endpoint + "/chat/completions"
    return endpoint + "/v1/chat/completions"


def _prompt(prompt_file: str | None, prompt_tokens: int) -> str:
    if prompt_file is not None:
        return Path(prompt_file).read_text(encoding="utf-8")
    # Approximate prompt tokens with simple words. Real token count depends on
    # the backend tokenizer, so hardware reports should record tokenizer data.
    return " ".join("benchmark" for _ in range(max(1, prompt_tokens)))


def _deployment(kind: DeploymentKind, backend: str) -> DeploymentSpec:
    if kind == "tp2":
        return DeploymentSpec(kind, backend, 2, 1, "Measured TP2 deployment.")
    if kind == "replica2":
        return DeploymentSpec(kind, backend, 1, 2, "Measured two-replica deployment.")
    return DeploymentSpec(kind, backend, 1, 1, "Measured hybrid deployment.")


def _sample_tpot_ms(sample: RequestSample) -> float:
    generated_after_first = max(sample.chunks - 1, 1)
    return (sample.duration_s - sample.ttft_s) * 1000.0 / generated_after_first


def _failure_notes(failures: Iterable[RequestSample]) -> list[str]:
    failure_list = list(failures)
    notes: list[str] = []
    for index, sample in enumerate(failure_list):
        if sample.error:
            notes.append(f"Request failed: {sample.error}")
        if index >= 2:
            remaining = len(failure_list) - 3
            if remaining > 0:
                notes.append(f"{remaining} additional failures omitted.")
            break
    return notes
