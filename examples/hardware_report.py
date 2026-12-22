"""Run the repository's GPU checks locally and write a small, reviewable JSON report."""
from __future__ import annotations

import argparse
from collections import Counter
import importlib.metadata as metadata
import json
from pathlib import Path
import platform
import subprocess
import sys


ROOT = Path(__file__).resolve().parents[1]
SUITES = {"apple": "tests_mlx/test_bpe.py", "nvidia": "tests/test_triton_kernel.py"}


def version(name):
    try:
        return metadata.version(name)
    except metadata.PackageNotFoundError:
        return None


def revision():
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "--verify", "HEAD"], cwd=ROOT,
            stderr=subprocess.DEVNULL, text=True, timeout=5).strip()
    except (OSError, subprocess.SubprocessError):
        return None


def hardware(target):
    info = dict(system=platform.system(), arch=platform.machine(),
                python=platform.python_version(), pytest=version("pytest"),
                numpy=version("numpy"), available=False)
    if target == "apple":
        info.update(mlx=version("mlx"), macos=platform.mac_ver()[0] or None)
        import mlx.core as mx
        if mx.metal.is_available() and info["system"] == "Darwin" and info["arch"] == "arm64":
            info.update(available=True, gpu=mx.device_info().get("device_name"),
                        ram_MiB=int(subprocess.check_output(
                            ["/usr/sbin/sysctl", "-n", "hw.memsize"])) // 2**20)
    else:
        info.update(torch=version("torch"), triton=version("triton"))
        import torch
        from mx6.triton_kernel import HAS_TRITON
        info.update(cuda=torch.version.cuda, triton_imported=HAS_TRITON)
        if torch.version.cuda and torch.cuda.is_available():
            device = torch.cuda.get_device_properties(torch.cuda.current_device())
            info.update(available=bool(HAS_TRITON), gpu=device.name,
                        vram_MiB=device.total_memory // 2**20,
                        compute_capability=f"{device.major}.{device.minor}")
    return info


class Counts:
    """Separate hardware cases from CPU references, counting each item only once."""
    def __init__(self):
        self.gpu = set()
        self.results = {}

    def pytest_collection_finish(self, session):
        for item in session.items:
            params = getattr(getattr(item, "callspec", None), "params", {})
            if params.get("gpu") is True or any(
                    m.kwargs.get("reason") == "fused kernel needs Triton + CUDA"
                    for m in item.iter_markers("skipif")):
                self.gpu.add(item.nodeid)

    def pytest_runtest_logreport(self, report):
        if report.failed or report.skipped or report.when == "call":
            if self.results.get(report.nodeid) != "failed":
                self.results[report.nodeid] = report.outcome

    def summary(self):
        counts = Counter(self.results.values())
        gpu = Counter(self.results.get(key, "missing") for key in self.gpu)
        return dict(total=dict(counts), gpu=dict(gpu), gpu_cases=len(self.gpu),
                    failed_cases=sorted(key.split("::")[-1] for key, result
                                        in self.results.items() if result == "failed"))


def status(code, available, summary):
    if code or summary["total"].get("failed"):
        return "failed"
    if not available or not summary["gpu"].get("passed"):
        return "unavailable"
    if summary["gpu_cases"] != summary["gpu"]["passed"]:
        return "partial"
    return "passed"


def benchmark(data, output):
    from examples.bpe_series import launch, verify
    from examples.scale_runtime import host_stats
    cmd = [sys.executable, "-u", "-m", "examples.bpe_mlx", "--arch", "dense",
           "--profile", "1b", "--context", "2048", "--tokens", "32768",
           "--warmup", "4", "--seed", "7", "--data", str(data.resolve())]
    base = host_stats()["swapouts"]
    events = launch(cmd, output / "dense_2048", base)
    identity, metrics = verify(events, "dense", 2048, 32768, 4, base)
    identity.pop("device")  # Only include the explicit hardware fields above.
    return {**identity, **metrics}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("target", choices=SUITES)
    p.add_argument("--out", type=Path, help="new output directory")
    p.add_argument("--data", type=Path, help="Apple only. Also run Dense 1B on a prepared WikiText corpus")
    a = p.parse_args()
    if a.data and a.target != "apple":
        p.error("--data requires apple")
    if Path.cwd().resolve() != ROOT:
        p.error("run this command from the repository root")
    out = a.out or Path("hardware-reports") / a.target
    if out.exists():
        p.error("choose a new --out folder to keep earlier results intact")
    out.mkdir(parents=True)
    record = dict(schema=1, target=a.target, commit=revision(), suite=SUITES[a.target],
                  status="failed")
    try:
        import pytest
        record["hardware"] = hardware(a.target)
        counts = Counts()
        code = pytest.main(["-q", "-rs", record["suite"]], plugins=[counts])
        record.update(pytest_exit=int(code), tests=counts.summary())
        record["status"] = status(code, record["hardware"]["available"], record["tests"])
        if a.data and record["status"] == "passed":
            record["benchmark"] = benchmark(a.data, out)
    except Exception as exc:
        record.update(status="failed", error=type(exc).__name__)
        print(exc, file=sys.stderr)
    raw = json.dumps(record, indent=2, allow_nan=False)
    (out / "report.json").write_text(raw + "\n", encoding="utf-8")
    print(raw)
    return {"passed": 0, "failed": 1, "partial": 2, "unavailable": 2}[record["status"]]


if __name__ == "__main__":
    sys.exit(main())
