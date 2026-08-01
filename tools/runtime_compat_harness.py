#!/usr/bin/env python3
"""Compatibility harness for runtime wiring and small integration drift.

Run this before debugging algorithm logic when the service, CLI, dashboard,
or public status payload suddenly breaks.
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
import urllib.error
import urllib.request
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]

COMPILE_TARGETS = (
    "main.py",
    "piece_vision/runtime/application.py",
    "piece_vision/runtime/web_dashboard.py",
    "piece_vision/runtime/preview_controller.py",
    "piece_vision/runtime/official_task_monitor.py",
    "piece_vision/runtime/planner_router.py",
    "piece_vision/runtime/runtime_controller.py",
    "piece_vision/poker_feature_extractor.py",
    "piece_vision/poker_puzzle_solver.py",
    "tools/mode2_live_debug_harness.py",
    "tools/mode3_live_debug_harness.py",
)

PYTEST_TARGETS = (
    "tests/test_live_runtime_application.py",
    "tests/test_runtime_application.py",
    "tests/test_web_dashboard.py",
    "tests/test_poker_puzzle_solver.py",
)

REQUIRED_STATUS_KEYS = (
    "failure_reason",
    "registration_diagnostics",
    "solver_diagnostics",
)

EXPECTED_SERVICE_PARTS = (
    "main.py",
    "--camera",
    "--config",
    "config/runtime_v1.json",
)


def _run(command: list[str], *, timeout_s: int) -> tuple[bool, str]:
    result = subprocess.run(
        command,
        cwd=PROJECT_ROOT,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        timeout=timeout_s,
        check=False,
    )
    return result.returncode == 0, result.stdout


def _section(name: str) -> None:
    print(f"\n== {name} ==")


def compile_runtime() -> bool:
    _section("py_compile")
    command = [sys.executable, "-m", "py_compile", *COMPILE_TARGETS]
    ok, output = _run(command, timeout_s=30)
    print("OK" if ok else output)
    return ok


def run_pytest() -> bool:
    _section("pytest compatibility")
    command = [sys.executable, "-m", "pytest", "-q", *PYTEST_TARGETS]
    ok, output = _run(command, timeout_s=120)
    print(output.rstrip())
    return ok


def check_systemd_unit(service: str) -> bool:
    _section("systemd unit")
    if shutil.which("systemctl") is None:
        print("SKIP: systemctl not available on this host")
        return True
    ok, output = _run(["systemctl", "cat", service], timeout_s=20)
    if not ok:
        print(output.rstrip())
        return False
    exec_lines = [
        line.strip()
        for line in output.splitlines()
        if line.strip().startswith("ExecStart=")
    ]
    if not exec_lines:
        print(f"FAIL: {service} has no ExecStart")
        return False
    exec_start = exec_lines[-1]
    missing = [part for part in EXPECTED_SERVICE_PARTS if part not in exec_start]
    if missing:
        print(f"FAIL: {exec_start}")
        print(f"missing: {', '.join(missing)}")
        return False
    print(exec_start)
    return True


def check_status_payload(url: str, *, require_live_status: bool) -> bool:
    _section("dashboard status payload")
    try:
        with urllib.request.urlopen(url, timeout=3.0) as response:
            payload = json.loads(response.read().decode("utf-8"))
    except (OSError, urllib.error.URLError, json.JSONDecodeError) as error:
        if require_live_status:
            print(f"FAIL: cannot read {url}: {error}")
            return False
        print(f"SKIP: cannot read {url}: {error}")
        return True

    missing = [key for key in REQUIRED_STATUS_KEYS if key not in payload]
    if missing:
        print(f"FAIL: missing keys: {', '.join(missing)}")
        print(json.dumps(payload, ensure_ascii=False, indent=2)[:2000])
        return False
    print(
        "OK: "
        + ", ".join(f"{key}={payload.get(key)!r}" for key in REQUIRED_STATUS_KEYS)
    )
    return True


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Run the runtime compatibility harness."
    )
    parser.add_argument(
        "--service",
        default="diansai-vision.service",
        help="systemd service name to inspect",
    )
    parser.add_argument(
        "--status-url",
        default="http://127.0.0.1:5000/api/status",
        help="dashboard status URL to inspect when reachable",
    )
    parser.add_argument(
        "--require-live-status",
        action="store_true",
        help="fail if the dashboard status URL is not reachable",
    )
    args = parser.parse_args(argv)
    checks = (
        compile_runtime(),
        run_pytest(),
        check_systemd_unit(args.service),
        check_status_payload(
            args.status_url,
            require_live_status=args.require_live_status,
        ),
    )
    if all(checks):
        print("\nruntime compatibility harness: PASS")
        return 0
    print("\nruntime compatibility harness: FAIL")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
