"""Ownership checks use isolated temporary roots and never touch real jobs."""
import importlib.util
import json
from pathlib import Path
import subprocess
import sys

import pytest

SCRIPT = Path(__file__).resolve().parents[2] / "scripts/research_handoff.py"
spec = importlib.util.spec_from_file_location("research_handoff", SCRIPT)
handoff = importlib.util.module_from_spec(spec)
spec.loader.exec_module(handoff)


def task(root, name, write_scope="reports/study", dependencies=None):
    handoff.add_task(root, name, name, "documentation", [write_scope], "isolated test", dependencies or [])


def test_two_processes_cannot_claim_the_same_task(tmp_path):
    task(tmp_path, "same")
    commands = [[sys.executable, str(SCRIPT), "--root", str(tmp_path), "claim",
                 "--task", "same", "--owner", owner] for owner in ["one", "two"]]
    workers = [subprocess.Popen(c, stdout=subprocess.PIPE, stderr=subprocess.PIPE) for c in commands]
    for worker in workers:
        worker.communicate(timeout=10)
    assert sorted(w.returncode for w in workers) == [0, 2]
    assert handoff.claims(tmp_path)["claims"]["same"]["owner"] in ["one", "two"]


def test_overlapping_scope_is_reserved_but_independent_work_can_proceed(tmp_path):
    task(tmp_path, "parent", "reports/shared")
    task(tmp_path, "child", "reports/shared/REPORT.md")
    task(tmp_path, "separate", "docs/methods.md")
    handoff.claim_task(tmp_path, "parent", "one")
    with pytest.raises(ValueError, match="overlaps"):
        handoff.claim_task(tmp_path, "child", "two")
    assert handoff.claim_task(tmp_path, "separate", "two")["owner"] == "two"


def test_other_owner_cannot_close_or_steal_claim(tmp_path):
    task(tmp_path, "owned")
    handoff.claim_task(tmp_path, "owned", "one")
    with pytest.raises(ValueError, match="recorded owner"):
        handoff.update_claim(tmp_path, "owned", "two", "released", "takeover", [])
    with pytest.raises(ValueError, match="already owned"):
        handoff.claim_task(tmp_path, "owned", "two")


def test_done_requires_existing_evidence_and_cannot_be_reclaimed(tmp_path):
    task(tmp_path, "finished")
    handoff.claim_task(tmp_path, "finished", "one")
    with pytest.raises(ValueError, match="needs evidence"):
        handoff.update_claim(tmp_path, "finished", "one", "done", "finished", [])
    with pytest.raises(ValueError, match="does not exist"):
        handoff.update_claim(tmp_path, "finished", "one", "done", "finished", ["missing.md"])
    (tmp_path / "evidence.md").write_text("done")
    handoff.update_claim(tmp_path, "finished", "one", "done", "finished", ["evidence.md"])
    with pytest.raises(ValueError, match="already owned or done"):
        handoff.claim_task(tmp_path, "finished", "two")


def test_dependencies_and_existing_completion_markers_prevent_duplicate_work(tmp_path):
    task(tmp_path, "first", "docs/one.md")
    task(tmp_path, "second", "docs/two.md", ["first"])
    with pytest.raises(ValueError, match="Dependency"):
        handoff.claim_task(tmp_path, "second", "two")
    register = handoff.tasks(tmp_path)
    register["tasks"][0]["complete_when"] = [{"path": "result.json", "key": "status", "equals": "complete"}]
    handoff.atomic(tmp_path / "coordination/tasks.json", register)
    handoff.atomic(tmp_path / "result.json", {"status": "complete"})
    with pytest.raises(ValueError, match="already exist"):
        handoff.claim_task(tmp_path, "first", "one")
    assert handoff.claim_task(tmp_path, "second", "two")["owner"] == "two"


def test_external_job_reserves_scope_until_actual_completion(tmp_path):
    task(tmp_path, "external", "results/active")
    task(tmp_path, "overlap", "results/active/report.md")
    register = handoff.tasks(tmp_path)
    register["tasks"][0].update(status="external", owner="existing-process",
        complete_when=[{"path": "done.json", "key": "unchanged", "equals": True}])
    handoff.atomic(tmp_path / "coordination/tasks.json", register)
    with pytest.raises(ValueError, match="overlaps"):
        handoff.claim_task(tmp_path, "overlap", "two")
    handoff.atomic(tmp_path / "done.json", {"unchanged": True})
    assert handoff.claim_task(tmp_path, "overlap", "two")["owner"] == "two"


@pytest.mark.parametrize("value", ["../escape", "/absolute", "."])
def test_scopes_are_project_relative(tmp_path, value):
    with pytest.raises(ValueError, match="project-relative"):
        task(tmp_path, "invalid", value)


def test_releasing_a_claim_permits_a_new_owner_without_erasing_history(tmp_path):
    task(tmp_path, "handoff")
    handoff.claim_task(tmp_path, "handoff", "one")
    handoff.update_claim(tmp_path, "handoff", "one", "released", "ready for another owner", [])
    handoff.claim_task(tmp_path, "handoff", "two")
    events = handoff.claims(tmp_path)["events"]
    assert [e["action"] for e in events] == ["claim", "released", "claim"]


def test_completion_survives_missing_runtime_claims(tmp_path):
    task(tmp_path, "portable")
    handoff.claim_task(tmp_path, "portable", "one")
    (tmp_path / "report.md").write_text("finished")
    handoff.update_claim(tmp_path, "portable", "one", "done", "report is complete", ["report.md"])
    (tmp_path / ".research/claims.json").unlink()
    assert handoff.status(tmp_path)["tasks"][0]["live_status"] == "complete"
    with pytest.raises(ValueError, match="already owned or done"):
        handoff.claim_task(tmp_path, "portable", "two")


def test_document_check_detects_missing_evidence_and_false_completion(tmp_path):
    handoff.atomic(tmp_path / "coordination/studies.json", {"studies": [dict(
        id="missing", status="complete", report="report.md", artifacts=[],
        complete_when=[dict(path="summary.json", key="status", equals="complete")])]})
    result = handoff.check(tmp_path)
    assert not result["ok"]
    assert len(result["errors"]) == 2
    (tmp_path / "report.md").write_text("result")
    handoff.atomic(tmp_path / "summary.json", {"status": "complete"})
    assert handoff.check(tmp_path)["ok"]
