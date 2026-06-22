from __future__ import annotations

from .advisor import recommend
from .models import BenchmarkResult, SimulationBundle


def render_markdown(bundle: SimulationBundle) -> str:
    recommendation = recommend(bundle)
    winner = recommendation.winner
    lines = [
        "# DGX Spark Advisor Report",
        "",
        "## Recommendation",
        "",
        f"Recommended deployment: **{winner.deployment.kind}**",
        "",
        f"- Backend: `{winner.deployment.backend}`",
        f"- Objective: `{bundle.workload.objective}`",
        f"- Viability: `{winner.reason}`",
        f"- TTFT: `{winner.ttft_s:.3f}s`",
        f"- TPOT: `{winner.tpot_ms:.3f}ms`",
        f"- End-to-end latency: `{winner.end_to_end_s:.3f}s`",
        f"- Output throughput: `{winner.output_tokens_per_s:.3f} tok/s`",
        "",
        "## Why",
        "",
    ]
    lines.extend(f"- {item}" for item in recommendation.rationale)
    lines.extend(
        [
            "",
            "## Workload",
            "",
            f"- Model: `{bundle.model.name}` ({bundle.model.parameters_b:g}B, {bundle.model.quantization})",
            f"- Prompt tokens: `{bundle.workload.prompt_tokens}`",
            f"- Output tokens: `{bundle.workload.output_tokens}`",
            f"- Concurrency: `{bundle.workload.concurrency}`",
            f"- Requests: `{bundle.workload.requests}`",
            f"- Prefix reuse ratio: `{bundle.workload.prefix_reuse_ratio:.2f}`",
            f"- Auxiliary latency: `{bundle.workload.auxiliary_ms:.1f}ms`",
            "",
            "## Candidate Results",
            "",
            "| Deployment | Viable | Reason | TTFT s | TPOT ms | End-to-end s | Output tok/s | Mem GB/node | Net Gb/s |",
            "|---|---:|---|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for result in bundle.results:
        lines.append(_result_row(result))
    lines.extend(["", "## Notes", ""])
    for result in bundle.results:
        if result.notes:
            lines.append(f"### {result.deployment.kind}")
            lines.extend(f"- {note}" for note in result.notes)
            lines.append("")
    lines.extend(
        [
            "## Interpretation",
            "",
            "Simulated results are not hardware proof. Use them to choose which layouts to test first, then feed real benchmark results back into `advise`.",
            "",
        ]
    )
    return "\n".join(lines)


def _result_row(result: BenchmarkResult) -> str:
    return (
        f"| {result.deployment.kind} "
        f"| {str(result.viable).lower()} "
        f"| {result.reason} "
        f"| {result.ttft_s:.3f} "
        f"| {result.tpot_ms:.3f} "
        f"| {result.end_to_end_s:.3f} "
        f"| {result.output_tokens_per_s:.3f} "
        f"| {result.memory_gb_per_node:.3f} "
        f"| {result.network_gbps_estimated:.3f} |"
    )
