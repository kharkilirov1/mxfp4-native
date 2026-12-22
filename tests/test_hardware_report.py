import json
from types import SimpleNamespace as NS

import pytest

from examples import hardware_report as report


def test_gpu_cases_are_distinct_from_cpu_and_teardown_errors():
    def item(name, gpu=False, triton=False):
        marker = NS(kwargs={"reason": "fused kernel needs Triton + CUDA"})
        return NS(nodeid=name, callspec=NS(params={"gpu": gpu}),
                  iter_markers=lambda key: [marker] if triton else [])

    counts = report.Counts()
    counts.pytest_collection_finish(NS(items=[item("ref"), item("cuda", triton=True),
                                             item("metal", gpu=True)]))

    def record(name, outcome, when="call"):
        counts.pytest_runtest_logreport(NS(nodeid=name, outcome=outcome, when=when,
                                           skipped=outcome=="skipped", failed=outcome=="failed"))

    record("ref", "passed")
    record("cuda", "skipped", "setup")
    assert report.status(0, True, counts.summary()) == "unavailable"
    record("metal", "passed")
    assert report.status(0, True, counts.summary()) == "partial"
    assert counts.summary()["gpu"] == {"passed": 1, "skipped": 1}
    record("metal", "failed", "teardown")
    assert counts.summary()["failed_cases"] == ["metal"]
    assert report.status(1, True, counts.summary()) == "failed"


def test_no_implicit_training_or_overwrite(tmp_path, monkeypatch):
    dest = tmp_path / "run"
    monkeypatch.setattr(report.sys, "argv", ["report", "apple", "--out", str(dest)])
    monkeypatch.setattr(report, "hardware", lambda target: {"available": True})
    monkeypatch.setattr(report, "benchmark", lambda *a: pytest.fail("unexpected training"))

    def run(args, plugins):
        assert args[-1] == "tests_mlx/test_bpe.py"
        plugins[0].gpu.add("metal")
        plugins[0].results["metal"] = "passed"
        return 0

    monkeypatch.setattr(pytest, "main", run)
    assert report.main() == 0
    raw = (dest / "report.json").read_text()
    assert json.loads(raw)["status"] == "passed"
    assert str(tmp_path) not in raw
    with pytest.raises(SystemExit):
        report.main()
    assert (dest / "report.json").read_text() == raw


def test_failed_benchmark_keeps_private_paths_local(tmp_path, monkeypatch):
    dest = tmp_path / "run"
    monkeypatch.setattr(report.sys, "argv", ["report", "apple", "--out", str(dest),
                                            "--data", "/private/wiki"])
    monkeypatch.setattr(report, "hardware", lambda target: {"available": True})
    monkeypatch.setattr(report, "status", lambda *args: "passed")
    monkeypatch.setattr(pytest, "main", lambda *a, **kw: 0)

    def refuse(*args):
        raise MemoryError("refused /private/wiki")

    monkeypatch.setattr(report, "benchmark", refuse)
    assert report.main() == 1
    raw = (dest / "report.json").read_text()
    assert "/private" not in raw
    assert json.loads(raw)["error"] == "MemoryError"
