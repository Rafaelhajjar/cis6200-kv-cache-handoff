import importlib.util
import json
from pathlib import Path
import sys

import pytest

spec = importlib.util.spec_from_file_location("accuracy_queue", Path(__file__).resolve().parents[2] / "scripts/run_lazy_accuracy_queue_v2.py")
queue = importlib.util.module_from_spec(spec)
spec.loader.exec_module(queue)


def recipe():
    jobs = []
    for trial in ("lazy_gold", "lazy_kd", "materialized_linear", "materialized_silu"):
        runner = "lazy" if trial.startswith("lazy_") else "materialized"
        for step in (360, 720):
            job = dict(id=f"{trial}-{step}", runner=runner, mode="train", trial=trial, until=step,
                       depends_on=[] if step == 360 else [f"{trial}-360"],
                       config="results/config.json", config_sha256="0" * 64, runner_sha256="1" * 64,
                       summary=f"{queue.CONTROL.parent}/jobs/{trial}/attempts/{trial}-{step}/summary.json")
            if step == 720:
                job["resume"] = f"{queue.CONTROL.parent}/jobs/{trial}/latest.pt"
            jobs.append(job)
    return dict(schema_version=1, study_id="lazy-accuracy-optimization-20261129-v1",
                control_directory=str(queue.CONTROL), max_wall_seconds=14400, jobs=jobs)


def test_serial_dag_and_explicit_child_execution(tmp_path):
    q = recipe()
    assert len(queue.validate(q, tmp_path)) == 8
    cmd = queue.command(q["jobs"][0], root=tmp_path)
    assert "--execute" not in cmd
    cmd = queue.command(q["jobs"][0], True, tmp_path)
    assert cmd[-3:] == ["--execute", "--approval-sha256", "0" * 64]


@pytest.mark.parametrize("mutation", [
    lambda q: q["jobs"][0].update(depends_on=["missing"]),
    lambda q: q["jobs"][0].update(runner="shell"),
    lambda q: q["jobs"][0].update(config="../sealed.jsonl"),
    lambda q: q["jobs"][0].update(summary="reports/summary.json"),
    lambda q: q["jobs"][0].update(until=900),
    lambda q: q.update(max_wall_seconds=14401),
])
def test_rejects_invalid_queue(mutation, tmp_path):
    q = recipe()
    mutation(q)
    with pytest.raises(ValueError):
        queue.validate(q, tmp_path)


def test_terminal_receipt_required(tmp_path):
    job = recipe()["jobs"][0]
    assert queue.status(job, tmp_path) == "pending"
    p = queue.path(job["summary"], tmp_path)
    queue.write(p, {"status": "running"})
    with pytest.raises(ValueError):
        queue.status(job, tmp_path)
    queue.write(p, {"status": "training_complete"})
    assert queue.status(job, tmp_path) == "complete"


def test_release_mismatch_never_launches(tmp_path, monkeypatch):
    q = recipe()
    qpath, approval = tmp_path / "queue.json", tmp_path / "approval.json"
    queue.write(qpath, q)
    queue.write(approval, {"status": "approved_for_serial_queue", "queue_sha256": "bad"})
    monkeypatch.setattr(queue.subprocess, "run", lambda *a, **kw: pytest.fail("Child must not start"))
    with pytest.raises(ValueError):
        queue.execute(q, qpath, approval, 1, tmp_path)


def test_stalled_child_gets_group_termination_then_kill(monkeypatch):
    signals = []
    monkeypatch.setattr(queue.os, "killpg", lambda pid, sig: signals.append((pid, sig)))
    class Stalled:
        pid = 123456
        waits = 0
        def poll(self):
            return None
        def wait(self, timeout):
            self.waits += 1
            if self.waits == 1:
                raise queue.subprocess.TimeoutExpired("synthetic child", timeout)
            return -9
    queue.stop_child(Stalled())
    assert signals == [(123456, queue.signal.SIGTERM), (123456, queue.signal.SIGKILL)]


def test_busy_compute_wait_consumes_no_model_attempt(tmp_path, monkeypatch):
    shared = queue.path("results/handoff/.compute.lock", tmp_path)
    shared.parent.mkdir(parents=True)
    control = queue.path(str(queue.CONTROL), tmp_path)
    control.mkdir(parents=True)
    ticks = iter([0, 1000])
    monkeypatch.setattr(queue.time, "time", lambda: next(ticks))
    monkeypatch.setattr(queue.time, "sleep", lambda n: None)
    with shared.open("a") as held:
        queue.fcntl.flock(held, queue.fcntl.LOCK_EX | queue.fcntl.LOCK_NB)
        with pytest.raises(ValueError, match="waiting"):
            queue.wait_for_compute(500, control, tmp_path)
    receipt = json.loads((control / "QUEUE-WAIT.json").read_text())
    assert receipt["model_child_started"] is False and receipt["other_job_interrupted"] is False
    assert not (control / "queue-attempts").exists()


def test_real_controller_cli_child_lifecycle_with_external_interpreter_symlink(tmp_path):
    """An actual harmless Python child covers preflight, launch, receipt, reuse."""
    runtime = tmp_path / ".venv/bin/python"
    runtime.parent.mkdir(parents=True)
    runtime.symlink_to(sys.executable)
    shared = tmp_path / "results/handoff/.compute.lock"
    shared.parent.mkdir(parents=True)
    script = tmp_path / queue.RUNNERS["lazy"]
    script.parent.mkdir()
    script.write_text('import sys,json,pathlib\n'
                      'c=json.loads(pathlib.Path(sys.argv[sys.argv.index("--config")+1]).read_text())\n'
                      'if "--execute" in sys.argv:\n'
                      ' p=pathlib.Path(c["summary"]);p.parent.mkdir(parents=True,exist_ok=True)\n'
                      ' p.write_text(json.dumps({"status":"training_complete"}))\n'
                      'else: print("validated_unrun")\n')
    q = recipe()
    q["jobs"] = q["jobs"][:1]
    job = q["jobs"][0]
    config = tmp_path / job["config"]
    config.parent.mkdir(parents=True, exist_ok=True)
    queue.write(config, {"summary": job["summary"], "limits": {"max_wall_seconds": 180}})
    job["config_sha256"], job["runner_sha256"] = queue.sha(config), queue.sha(script)
    qpath, approval = tmp_path / "queue.json", tmp_path / "approval.json"
    queue.write(qpath, q)
    queue.write(approval, {"status":"approved_for_serial_queue", "queue_sha256":queue.sha(qpath),
                           "controller_sha256":queue.sha(Path(queue.__file__))})
    result = queue.execute(q, qpath, approval, 1, tmp_path)
    assert result["launched"] == 1 and result["jobs"][job["id"]] == "complete"
    repeated = queue.execute(q, qpath, approval, 1, tmp_path)
    assert repeated["launched"] == 0
