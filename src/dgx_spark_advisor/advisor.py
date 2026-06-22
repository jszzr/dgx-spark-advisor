from __future__ import annotations

from dataclasses import dataclass

from .models import BenchmarkResult, Objective, SimulationBundle


@dataclass(frozen=True)
class Recommendation:
    winner: BenchmarkResult
    alternatives: list[BenchmarkResult]
    rationale: list[str]


def recommend(bundle: SimulationBundle, objective: Objective | None = None) -> Recommendation:
    objective = objective or bundle.workload.objective
    viable = [result for result in bundle.results if result.viable]
    pool = viable if viable else bundle.results
    ranked = sorted(pool, key=lambda result: _sort_key(result, objective))
    winner = ranked[0]
    alternatives = [result for result in bundle.results if result is not winner]
    rationale = _rationale(bundle, winner, alternatives, used_viable=bool(viable))
    return Recommendation(winner=winner, alternatives=alternatives, rationale=rationale)


def _sort_key(result: BenchmarkResult, objective: Objective) -> tuple[float, ...]:
    if not result.viable:
        penalty = 1_000_000.0
    else:
        penalty = 0.0

    if objective == "latency":
        return (penalty, result.end_to_end_s, result.ttft_s, result.tpot_ms)
    if objective == "throughput":
        return (penalty, -result.output_tokens_per_s, result.end_to_end_s)

    latency_term = result.end_to_end_s
    throughput_term = 1000.0 / max(result.output_tokens_per_s, 0.001)
    return (penalty, latency_term + throughput_term, result.ttft_s, -result.output_tokens_per_s)


def _rationale(
    bundle: SimulationBundle,
    winner: BenchmarkResult,
    alternatives: list[BenchmarkResult],
    used_viable: bool,
) -> list[str]:
    workload = bundle.workload
    lines: list[str] = []
    if not used_viable:
        lines.append("No deployment satisfied all viability checks; the least-bad option is shown.")

    if winner.deployment.kind == "replica2":
        lines.append(
            "The model fits per node and request-level parallelism beats cross-node communication for this workload."
        )
    elif winner.deployment.kind == "tp2":
        lines.append(
            "Cross-node tensor parallelism is favored because single-request service time or memory pressure dominates."
        )
    else:
        lines.append(
            "Hybrid is favored because auxiliary agent work is large enough to benefit from a separate node."
        )

    if workload.concurrency >= 4:
        lines.append("High concurrency makes queueing behavior important, not just single-request decode speed.")
    if workload.prefix_reuse_ratio > 0.2:
        lines.append("Prefix reuse reduces prefill cost, which can change the TP2 vs replica2 boundary.")
    if workload.auxiliary_ms > 0:
        lines.append("Auxiliary latency is included in end-to-end latency, so this is an agent-workload decision.")

    nearest = min(
        alternatives,
        key=lambda item: abs(item.end_to_end_s - winner.end_to_end_s),
        default=None,
    )
    if nearest is not None:
        delta = abs(nearest.end_to_end_s - winner.end_to_end_s)
        if delta / max(winner.end_to_end_s, 0.001) < 0.15:
            lines.append(
                f"The nearest alternative ({nearest.deployment.kind}) is within 15%, so real hardware validation is required."
            )
    return lines
