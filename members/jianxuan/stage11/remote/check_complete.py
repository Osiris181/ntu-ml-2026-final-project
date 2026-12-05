"""Refuse partial or stale remote result transfers."""
import json
from pathlib import Path
import sys


def check(root, phase):
    out = root / "results/jianxuan_stage11_v1"
    logs = out / "remote_logs"
    started = logs / f"phase_{phase}.started"
    success = logs / f"phase_{phase}.success"
    diagnostics = out / "diagnostics.json"
    if not all(p.is_file() for p in (started, success, diagnostics)):
        raise ValueError("Refusing partial return; started marker, matching success marker, and diagnostics are required")
    if not started.read_text().strip() or started.read_text() != success.read_text():
        raise ValueError("Refusing stale success marker from another run")
    latest = max(logs.glob("phase_*.started"), key=lambda p: p.stat().st_mtime_ns)
    if latest != started:
        raise ValueError("A newer phase was started; request that phase after it succeeds")
    if diagnostics.stat().st_mtime_ns < started.stat().st_mtime_ns:
        raise ValueError("Diagnostics predates this run")
    actual = json.loads(diagnostics.read_text())["phase"].lower()
    expected = {"A": {"a", "all"}, "B": {"b", "all"}, "all": {"all"}}[phase]
    if actual not in expected:
        raise ValueError(f"Diagnostics phase {actual} does not match requested {phase}")


if __name__ == "__main__":
    check(Path.cwd(), sys.argv[1])
