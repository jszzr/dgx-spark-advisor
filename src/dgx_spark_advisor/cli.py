from __future__ import annotations

import argparse
from pathlib import Path

from .advisor import recommend
from .estimator import simulate
from .io import load_bundle, load_cluster, load_model, load_workload, read_json, write_json
from .models import SimulationBundle
from .openai_bench import benchmark_openai
from .planner import render_plan
from .profile_summary import render_summary_markdown, summarize_ssh_profile
from .profiler import capture_profile, capture_ssh_profiles
from .report import render_markdown


def main(argv: list[str] | None = None) -> int:
    parser = _parser()
    args = parser.parse_args(argv)
    return args.func(args)


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="dgx-spark-advisor",
        description="Benchmark and advise two-node DGX Spark deployment layouts.",
    )
    subparsers = parser.add_subparsers(required=True)

    simulate_parser = subparsers.add_parser("simulate", help="run local cost-model simulation")
    _add_specs(simulate_parser)
    simulate_parser.add_argument("--backend", default="vllm")
    simulate_parser.add_argument("--out", required=True)
    simulate_parser.set_defaults(func=_simulate)

    advise_parser = subparsers.add_parser("advise", help="render an advisor report")
    advise_parser.add_argument("--results", required=True)
    advise_parser.add_argument("--out", required=True)
    advise_parser.set_defaults(func=_advise)

    plan_parser = subparsers.add_parser("plan", help="write deployment command templates")
    _add_specs(plan_parser)
    plan_parser.add_argument("--backend", default="vllm")
    plan_parser.add_argument("--out", required=True)
    plan_parser.set_defaults(func=_plan)

    profile_parser = subparsers.add_parser("profile", help="capture local node profile")
    profile_parser.add_argument("--out", required=True)
    profile_parser.set_defaults(func=_profile)

    profile_ssh_parser = subparsers.add_parser(
        "profile-ssh",
        help="capture read-only profiles from remote SSH hosts",
    )
    profile_ssh_parser.add_argument("--hosts", nargs="+", required=True)
    profile_ssh_parser.add_argument("--timeout-s", type=float, default=30.0)
    profile_ssh_parser.add_argument(
        "--no-batch-mode",
        action="store_true",
        help="allow interactive SSH authentication",
    )
    profile_ssh_parser.add_argument("--out", required=True)
    profile_ssh_parser.set_defaults(func=_profile_ssh)

    summary_parser = subparsers.add_parser(
        "summarize-profile",
        help="summarize a profile-ssh JSON artifact",
    )
    summary_parser.add_argument("--profile", required=True)
    summary_parser.add_argument("--json-out")
    summary_parser.add_argument("--md-out")
    summary_parser.set_defaults(func=_summarize_profile)

    bench_parser = subparsers.add_parser(
        "bench-openai",
        help="benchmark an OpenAI-compatible streaming endpoint and append a result",
    )
    _add_specs(bench_parser)
    bench_parser.add_argument("--backend", default="vllm")
    bench_parser.add_argument(
        "--deployment-kind",
        required=True,
        choices=["tp2", "replica2", "hybrid"],
    )
    bench_parser.add_argument("--endpoints", nargs="+", required=True)
    bench_parser.add_argument("--prompt-file")
    bench_parser.add_argument("--timeout-s", type=float, default=600.0)
    bench_parser.add_argument("--out", required=True)
    bench_parser.set_defaults(func=_bench_openai)

    return parser


def _add_specs(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--model", required=True, help="path to model JSON")
    parser.add_argument("--workload", required=True, help="path to workload JSON")
    parser.add_argument("--cluster", help="optional path to cluster JSON")


def _simulate(args: argparse.Namespace) -> int:
    model = load_model(args.model)
    workload = load_workload(args.workload)
    cluster = load_cluster(args.cluster)
    bundle = SimulationBundle(
        model=model,
        workload=workload,
        cluster=cluster,
        results=simulate(model, workload, cluster, backend=args.backend),
    )
    write_json(args.out, bundle.to_dict())
    rec = recommend(bundle)
    print(f"wrote {args.out}")
    print(f"recommended deployment: {rec.winner.deployment.kind}")
    return 0


def _advise(args: argparse.Namespace) -> int:
    bundle = load_bundle(args.results)
    output = Path(args.out)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(render_markdown(bundle), encoding="utf-8")
    rec = recommend(bundle)
    print(f"wrote {args.out}")
    print(f"recommended deployment: {rec.winner.deployment.kind}")
    return 0


def _plan(args: argparse.Namespace) -> int:
    model = load_model(args.model)
    workload = load_workload(args.workload)
    cluster = load_cluster(args.cluster)
    output = Path(args.out)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        render_plan(model, workload, cluster, args.backend),
        encoding="utf-8",
    )
    print(f"wrote {args.out}")
    return 0


def _profile(args: argparse.Namespace) -> int:
    write_json(args.out, capture_profile())
    print(f"wrote {args.out}")
    return 0


def _profile_ssh(args: argparse.Namespace) -> int:
    write_json(
        args.out,
        capture_ssh_profiles(
            args.hosts,
            timeout_s=args.timeout_s,
            batch_mode=not args.no_batch_mode,
        ),
    )
    print(f"wrote {args.out}")
    return 0


def _summarize_profile(args: argparse.Namespace) -> int:
    profile = read_json(args.profile)
    summary = summarize_ssh_profile(profile)
    wrote = []
    if args.json_out:
        write_json(args.json_out, summary)
        wrote.append(args.json_out)
    if args.md_out:
        output = Path(args.md_out)
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(render_summary_markdown(summary), encoding="utf-8")
        wrote.append(args.md_out)
    if not wrote:
        print(render_summary_markdown(summary))
    else:
        print("wrote " + ", ".join(wrote))
    return 0


def _bench_openai(args: argparse.Namespace) -> int:
    model = load_model(args.model)
    workload = load_workload(args.workload)
    cluster = load_cluster(args.cluster)
    result = benchmark_openai(
        endpoints=args.endpoints,
        model_id=model.model_id or model.name,
        workload=workload,
        deployment_kind=args.deployment_kind,
        backend=args.backend,
        prompt_file=args.prompt_file,
        timeout_s=args.timeout_s,
    )
    output = Path(args.out)
    if output.exists():
        bundle = load_bundle(output)
        results = [
            item
            for item in bundle.results
            if item.deployment.kind != result.deployment.kind
        ]
        results.append(result)
        bundle = SimulationBundle(bundle.model, bundle.workload, bundle.cluster, results)
    else:
        bundle = SimulationBundle(model, workload, cluster, [result])
    write_json(output, bundle.to_dict())
    print(f"wrote {args.out}")
    print(f"recorded deployment: {result.deployment.kind}")
    return 0
