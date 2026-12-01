"""Serial, explicitly released queue for the November 29 accuracy screen.

Default invocation only validates and reports. Children own the model lock;
this controller owns a separate queue lock and preserves all attempt receipts.
"""
from __future__ import annotations

import argparse
import datetime
import fcntl
import hashlib
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
CONTROL = Path("results/autoresearch/20261129-lazy-accuracy-v1/control-v2")
RUNNERS = {"lazy": "scripts/run_lazy_accuracy_v2.py", "materialized": "scripts/run_materialized_accuracy_v2.py"}


def require(value, message):
    if not value:
        raise ValueError(message)


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(8 * 1024 ** 2), b""):
            h.update(block)
    return h.hexdigest()


def path(value, root=ROOT):
    p = Path(value)
    require(not p.is_absolute() and ".." not in p.parts, "Queue paths must be project-relative")
    p = (root / p).resolve()
    require(p.is_relative_to(root.resolve()), "Queue path escapes project")
    return p


def write(p, value):
    p.parent.mkdir(parents=True, exist_ok=True)
    t = p.with_name(p.name + ".tmp")
    t.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    t.replace(p)


def utc():
    return datetime.datetime.now(datetime.timezone.utc).isoformat()


def stop_child(process):
    """Forward interruption to the whole child group, then bound shutdown."""
    if process.poll() is not None:
        return
    os.killpg(process.pid, signal.SIGTERM)
    try:
        process.wait(timeout=60)
    except subprocess.TimeoutExpired:
        os.killpg(process.pid, signal.SIGKILL)
        process.wait(timeout=10)


def wait_for_compute(deadline, control, root=ROOT):
    """Wait without launching a model or consuming a child attempt."""
    shared = path("results/handoff/.compute.lock", root)
    announced = False
    while True:
        require(time.time() < deadline - 90, "Campaign deadline reached while waiting for shared compute")
        with shared.open("a") as handle:
            try:
                fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                record = dict(status="waiting_for_shared_compute", checked_at=utc(), controller_pid=os.getpid(),
                              other_job_interrupted=False, model_child_started=False)
                write(control / "QUEUE-WAIT.json", record)
                if not announced:
                    print(json.dumps(record), flush=True)
                    announced = True
            else:
                fcntl.flock(handle, fcntl.LOCK_UN)
                if announced:
                    write(control / "QUEUE-WAIT.json", dict(status="shared_compute_available", checked_at=utc()))
                return
        time.sleep(10)


def validate(queue, root=ROOT):
    require(queue["schema_version"] == 1 and queue["study_id"] == "lazy-accuracy-optimization-20261129-v1", "Wrong queue identity")
    require(queue["control_directory"] == str(CONTROL), "Wrong control destination")
    require(0 < queue["max_wall_seconds"] <= 14400, "Queue wall budget exceeds four hours")
    jobs = queue["jobs"]
    require(jobs and len({j["id"] for j in jobs}) == len(jobs), "Missing or duplicate queue jobs")
    seen, fits = set(), set()
    for job in jobs:
        require(job["id"] and all(c.isalnum() or c in "-_" for c in job["id"]), "Unsafe job ID")
        require(job["runner"] in RUNNERS and job["mode"] in ("train", "generate", "native"), "Unregistered executable or mode")
        require(set(job["depends_on"]).issubset(seen), "Dependencies must refer to preceding jobs")
        seen.add(job["id"])
        require(job["trial"] in ("baseline", "lazy_gold", "lazy_kd", "materialized_linear", "materialized_silu"), "Unregistered trial")
        if job["mode"] == "train":
            require(job["until"] in (360, 720), "Unregistered update target")
            fits.add((job["runner"], job["trial"]))
        else:
            require(job.get("checkpoint", "warmstart") in ("warmstart", "360", "720"), "Unregistered checkpoint")
        for name in ("config", "summary"):
            path(job[name], root)
        require(path(job["summary"], root).is_relative_to(path(str(CONTROL.parent), root)), "Job receipt outside campaign")
        require(len(job["config_sha256"]) == len(job["runner_sha256"]) == 64, "Missing artifact pins")
        if job.get("resume"):
            require(job["mode"] == "train" and job["until"] == 720, "Resume only the second training segment")
            require(path(job["resume"], root).is_relative_to(path(str(CONTROL.parent), root)), "Resume outside campaign")
    require(len(fits) <= 4, "More than four fits")
    return jobs


def command(job, execute=False, root=ROOT):
    # Virtual environments normally symlink their interpreter outside the repo.
    # This fixed runtime path is trusted; artifact paths retain traversal checks.
    result = [str(root / ".venv/bin/python"), str(path(RUNNERS[job["runner"]], root)),
              "--config", job["config"], "--mode", job["mode"], "--trial", job["trial"], "--attempt", job["id"]]
    if job["mode"] == "train":
        result += ["--until", str(job["until"])]
        if job.get("resume"):
            result += ["--resume", job["resume"]]
    else:
        result += ["--checkpoint", job.get("checkpoint", "warmstart")]
    if execute:
        result += ["--execute", "--approval-sha256", job["config_sha256"]]
    return result


def status(job, root=ROOT):
    summary = path(job["summary"], root)
    if not summary.exists():
        return "pending"
    result = json.loads(summary.read_text())
    require(result.get("status") in ("training_complete", "generation_complete"), "Unexpected terminal child receipt")
    return "complete"


def execute(queue, queue_path, approval_path, max_jobs, root=ROOT):
    jobs = validate(queue, root)
    approval = json.loads(approval_path.read_text())
    require(approval.get("status") == "approved_for_serial_queue" and
            approval.get("queue_sha256") == sha(queue_path) and
            approval.get("controller_sha256") == sha(Path(__file__)), "Queue release does not match frozen files")
    control = path(str(CONTROL), root)
    control.mkdir(parents=True, exist_ok=True)
    with (control / ".queue.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        start_file = control / "QUEUE-START.json"
        if start_file.exists():
            campaign_start = json.loads(start_file.read_text())
            require(campaign_start["queue_sha256"] == sha(queue_path), "Another queue owns the campaign clock")
        else:
            campaign_start = dict(queue_sha256=sha(queue_path), started_at=utc(), started_epoch=time.time())
            write(start_file, campaign_start)
        deadline = campaign_start["started_epoch"] + queue["max_wall_seconds"]
        launch_count = 0
        for job in jobs:
            if status(job, root) == "complete":
                old_receipt = control / "queue-attempts" / (job["id"] + ".json")
                require(old_receipt.exists(), "Unadopted existing child result; root review required")
                old = json.loads(old_receipt.read_text())
                require(old["status"] == "complete" and old["queue_sha256"] == sha(queue_path) and
                        old["config_sha256"] == job["config_sha256"] and
                        old["summary_sha256"] == sha(path(job["summary"], root)), "Completed queue receipt changed")
                continue
            require(all(status(next(j for j in jobs if j["id"] == dep), root) == "complete" for dep in job["depends_on"]), "Unfinished dependency")
            if launch_count >= max_jobs:
                break
            require(time.time() < deadline - 90, "Campaign wall budget exhausted; shutdown reserve retained")
            for filename, digest in ((job["config"], job["config_sha256"]), (RUNNERS[job["runner"]], job["runner_sha256"])):
                require(sha(path(filename, root)) == digest, "Queued input changed: " + filename)
            receipt_path = control / "queue-attempts" / (job["id"] + ".json")
            require(not receipt_path.exists(), "A previous controller attempt exists; preserve it and register a new attempt ID")
            validation = subprocess.run(command(job, root=root), cwd=root, text=True, capture_output=True,
                                        timeout=min(180, max(1, deadline - time.time() - 90)))
            require(validation.returncode == 0, "Child preflight failed: " + validation.stderr[-3000:])
            require(time.time() < deadline - 90, "Campaign deadline reached during preflight")
            job_config = json.loads(path(job["config"], root).read_text())
            child_wall = job_config["limits"]["max_wall_seconds"]
            require(90 < child_wall <= 7200, "Invalid pinned child wall budget")
            wait_for_compute(deadline, control, root)
            output = control / "queue-logs" / (job["id"] + ".log")
            output.parent.mkdir(parents=True, exist_ok=True)
            with output.open("x") as log:
                process = None
                receipt = dict(job_id=job["id"], status="starting", controller_pid=os.getpid(), child_pid=None,
                               started_at=utc(), queue_sha256=sha(queue_path), config_sha256=job["config_sha256"],
                               log=str(output.relative_to(root)), preflight_stdout=validation.stdout)
                try:
                    write(receipt_path, receipt)
                    process = subprocess.Popen(command(job, True, root), cwd=root, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
                    child_deadline = min(deadline, time.time() + child_wall)
                    receipt.update(status="running", child_pid=process.pid, child_deadline_epoch=child_deadline)
                    write(receipt_path, receipt)
                    print(json.dumps(receipt), flush=True)
                    while process.poll() is None:
                        if time.time() >= child_deadline - 90:
                            stop_child(process)
                            raise TimeoutError("Child/campaign wall budget exhausted; child interrupted")
                        time.sleep(2)
                except BaseException:
                    if process is not None and process.poll() is None:
                        stop_child(process)
                    receipt.update(status="interrupted", exit_code=process.returncode if process is not None else None, ended_at=utc(),
                                   shutdown_policy="SIGTERM process group, SIGKILL after60s if required")
                    write(receipt_path, receipt)
                    raise
            receipt.update(status="complete" if process.returncode == 0 else "failed", exit_code=process.returncode, ended_at=utc())
            if process.returncode == 0:
                require(status(job, root) == "complete", "Child exited zero without terminal result")
                receipt["summary_sha256"] = sha(path(job["summary"], root))
            write(receipt_path, receipt)
            print(json.dumps(receipt), flush=True)
            require(process.returncode == 0, "Child failed; queue stopped, artifacts preserved")
            launch_count += 1
        result = dict(status="queue_session_complete", launched=launch_count,
                      jobs={j["id"]: status(j, root) for j in jobs}, quality_status="pending_external_grading")
        write(control / "QUEUE-STATUS.json", result)
        return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--queue", required=True)
    p.add_argument("--execute", action="store_true")
    p.add_argument("--approval")
    p.add_argument("--max-jobs", type=int, default=1)
    args = p.parse_args()
    require(1 <= args.max_jobs <= 32, "Invalid bounded job count")
    qpath = path(args.queue)
    q = json.loads(qpath.read_text())
    jobs = validate(q)
    if not args.execute:
        print(json.dumps(dict(status="validated_unrun", queue_sha256=sha(qpath),
                              jobs={j["id"]: status(j) for j in jobs})))
        return
    require(args.approval, "Explicit queue release file required")
    def interrupted(signum, frame):
        raise InterruptedError("Queue received signal " + str(signum))
    previous = {signum: signal.signal(signum, interrupted) for signum in (signal.SIGINT, signal.SIGTERM)}
    try:
        print(json.dumps(execute(q, qpath, path(args.approval), args.max_jobs)))
    finally:
        for signum, handler in previous.items():
            signal.signal(signum, handler)


if __name__ == "__main__":
    main()
