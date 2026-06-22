from __future__ import annotations

import platform
import subprocess
import sys
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from typing import Any


@dataclass(frozen=True)
class CommandCapture:
    command: list[str]
    returncode: int | None
    stdout: str
    stderr: str
    available: bool


def capture_profile() -> dict[str, Any]:
    commands = [
        ["nvidia-smi"],
        ["nvidia-smi", "topo", "-m"],
        ["ibstat"],
        ["ibv_devinfo"],
        ["uname", "-a"],
    ]
    return {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "python": sys.version,
        "platform": platform.platform(),
        "machine": platform.machine(),
        "commands": [asdict(_run(command)) for command in commands],
    }


def capture_ssh_profiles(
    hosts: list[str],
    timeout_s: float = 30.0,
    batch_mode: bool = True,
) -> dict[str, Any]:
    if not hosts:
        raise ValueError("at least one SSH host is required")
    return {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "kind": "ssh-profile",
        "hosts": [
            {
                "host": host,
                "capture": asdict(_run_ssh(host, timeout_s, batch_mode)),
            }
            for host in hosts
        ],
    }


def _run(command: list[str]) -> CommandCapture:
    try:
        proc = subprocess.run(
            command,
            check=False,
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            timeout=10,
        )
    except FileNotFoundError as exc:
        return CommandCapture(command, None, "", str(exc), False)
    except subprocess.TimeoutExpired as exc:
        return CommandCapture(command, None, exc.stdout or "", "timeout", False)
    return CommandCapture(command, proc.returncode, proc.stdout, proc.stderr, True)


def _run_ssh(host: str, timeout_s: float, batch_mode: bool) -> CommandCapture:
    ssh_command = ["ssh"]
    if batch_mode:
        ssh_command.extend(["-o", "BatchMode=yes"])
    ssh_command.extend(["-o", f"ConnectTimeout={int(min(timeout_s, 30))}", host, _remote_script()])
    try:
        proc = subprocess.run(
            ssh_command,
            check=False,
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            timeout=timeout_s,
        )
    except FileNotFoundError as exc:
        return CommandCapture(ssh_command, None, "", str(exc), False)
    except subprocess.TimeoutExpired as exc:
        return CommandCapture(ssh_command, None, exc.stdout or "", "timeout", False)
    return CommandCapture(ssh_command, proc.returncode, proc.stdout, proc.stderr, proc.returncode == 0)


def _remote_script() -> str:
    return r"""set +e
printf "## hostname\n"; hostname
printf "\n## date\n"; date -Iseconds
printf "\n## uname\n"; uname -a
printf "\n## lsb_release\n"; lsb_release -a 2>&1
printf "\n## python\n"; python3 --version 2>&1
printf "\n## nvidia-smi\n"; nvidia-smi 2>&1
printf "\n## nvidia-smi topo\n"; nvidia-smi topo -m 2>&1
printf "\n## ibstat\n"; ibstat 2>&1
printf "\n## ibv_devinfo\n"; ibv_devinfo 2>&1
printf "\n## ip brief\n"; ip -br addr 2>&1
printf "\n## routes\n"; ip route 2>&1
printf "\n## backends\n"; command -v vllm || true; command -v sglang || true; python3 -m pip show vllm sglang tensorrt_llm 2>&1
printf "\n## docker\n"; docker --version 2>&1; docker ps --format "table {{.Names}}\t{{.Image}}\t{{.Status}}" 2>&1
"""
