from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class HostProfileSummary:
    host: str
    reachable: bool
    hostname: str
    os_arch: str
    python: str
    gpu: str
    driver: str
    cuda: str
    roce_active: bool
    docker_available: bool
    python_backends: dict[str, bool]

    def to_dict(self) -> dict[str, Any]:
        return {
            "host": self.host,
            "reachable": self.reachable,
            "hostname": self.hostname,
            "os_arch": self.os_arch,
            "python": self.python,
            "gpu": self.gpu,
            "driver": self.driver,
            "cuda": self.cuda,
            "roce_active": self.roce_active,
            "docker_available": self.docker_available,
            "python_backends": self.python_backends,
        }


def summarize_ssh_profile(profile: dict[str, Any]) -> dict[str, Any]:
    hosts = profile.get("hosts", [])
    summaries = [_summarize_host(item) for item in hosts]
    return {
        "kind": "ssh-profile-summary",
        "source_created_at": profile.get("created_at"),
        "hosts": [summary.to_dict() for summary in summaries],
        "all_hosts_reachable": all(summary.reachable for summary in summaries),
        "all_roce_active": all(summary.roce_active for summary in summaries),
        "all_gpu_visible": all(bool(summary.gpu) for summary in summaries),
    }


def render_summary_markdown(summary: dict[str, Any]) -> str:
    lines = [
        "# DGX Spark SSH Profile Summary",
        "",
        f"Source profile time: `{summary.get('source_created_at')}`",
        "",
        "| Host | Reachable | Hostname | GPU | Driver | CUDA | RoCE active | Docker | Python backends |",
        "|---|---:|---|---|---|---|---:|---:|---|",
    ]
    for host in summary["hosts"]:
        backends = ", ".join(
            name for name, available in host["python_backends"].items() if available
        )
        if not backends:
            backends = "none detected"
        lines.append(
            "| {host} | {reachable} | {hostname} | {gpu} | {driver} | {cuda} | {roce} | {docker} | {backends} |".format(
                host=host["host"],
                reachable=str(host["reachable"]).lower(),
                hostname=host["hostname"] or "unknown",
                gpu=host["gpu"] or "unknown",
                driver=host["driver"] or "unknown",
                cuda=host["cuda"] or "unknown",
                roce=str(host["roce_active"]).lower(),
                docker=str(host["docker_available"]).lower(),
                backends=backends,
            )
        )
    lines.extend(
        [
            "",
            "## Gates",
            "",
            f"- All hosts reachable: `{str(summary['all_hosts_reachable']).lower()}`",
            f"- All GPUs visible: `{str(summary['all_gpu_visible']).lower()}`",
            f"- All RoCE ports active: `{str(summary['all_roce_active']).lower()}`",
            "",
            "This summary is derived from read-only SSH profile output. It does not prove LLM benchmark performance.",
            "",
        ]
    )
    return "\n".join(lines)


def _summarize_host(item: dict[str, Any]) -> HostProfileSummary:
    host = str(item.get("host", ""))
    capture = item.get("capture", {})
    stdout = str(capture.get("stdout", ""))
    reachable = bool(capture.get("available")) and capture.get("returncode") == 0
    nvidia_smi = _section(stdout, "nvidia-smi")
    backends = _section(stdout, "backends")
    docker = _section(stdout, "docker")
    return HostProfileSummary(
        host=host,
        reachable=reachable,
        hostname=_first_line(_section(stdout, "hostname")),
        os_arch=_arch(_section(stdout, "uname")),
        python=_first_line(_section(stdout, "python")),
        gpu=_gpu_name(nvidia_smi),
        driver=_match(nvidia_smi, r"Driver Version:\s*([0-9.]+)"),
        cuda=_match(nvidia_smi, r"CUDA Version:\s*([0-9.]+)"),
        roce_active="PORT_ACTIVE" in stdout,
        docker_available="Docker version" in docker,
        python_backends={
            "vllm": _backend_available(backends, "vllm"),
            "sglang": _backend_available(backends, "sglang"),
            "tensorrt_llm": _backend_available(backends, "tensorrt_llm"),
        },
    )


def _section(text: str, name: str) -> str:
    match = re.search(rf"## {re.escape(name)}\n(.*?)(?=\n## |\Z)", text, re.S)
    return match.group(1).strip() if match else ""


def _first_line(text: str) -> str:
    return text.splitlines()[0].strip() if text.splitlines() else ""


def _arch(uname: str) -> str:
    parts = uname.split()
    if len(parts) >= 2:
        return parts[-1]
    return ""


def _gpu_name(nvidia_smi: str) -> str:
    if "NVIDIA GB10" in nvidia_smi:
        return "NVIDIA GB10"
    match = re.search(r"\|\s+\d+\s+([^|]+?)\s{2,}", nvidia_smi)
    return match.group(1).strip() if match else ""


def _match(text: str, pattern: str) -> str:
    match = re.search(pattern, text)
    return match.group(1) if match else ""


def _backend_available(text: str, package: str) -> bool:
    if f"Name: {package}" in text:
        return True
    if "WARNING: Package(s) not found" in text and package in text:
        return False
    return bool(re.search(rf"(^|/){re.escape(package)}($|\s)", text, re.M))
