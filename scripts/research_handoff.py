#!/usr/bin/env python3
"""Local research inventory and atomic task ownership. Never starts model jobs."""
import argparse
from contextlib import contextmanager
from datetime import datetime, timezone
import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import tempfile
from urllib.parse import unquote, urlsplit


ROOT = Path(__file__).resolve().parents[1]


def now():
    return datetime.now(timezone.utc).isoformat()


def read(path, default=None):
    return json.loads(path.read_text()) if path.exists() else default


def atomic(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(mode="w", dir=path.parent, delete=False) as f:
        temporary = Path(f.name)
        json.dump(value, f, indent=2, allow_nan=False)
        f.write("\n")
        f.flush()
        os.fsync(f.fileno())
    try:
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def canonical_root(explicit=None):
    if explicit is not None:
        return Path(explicit).resolve()
    config = read(ROOT / "coordination/project.json", {})
    configured = Path(config.get("canonical_root", str(ROOT)))
    return configured if configured.is_dir() else ROOT


def scope(value):
    path = Path(value)
    if path.is_absolute() or ".." in path.parts or not path.parts or value == ".":
        raise ValueError("Use a specific project-relative write scope without '..'")
    return path.as_posix().rstrip("/")


def overlap(a, b):
    x, y = Path(a).parts, Path(b).parts
    return x[:len(y)] == y or y[:len(x)] == x


@contextmanager
def locked(root):
    runtime = root / ".research"
    runtime.mkdir(exist_ok=True)
    with (runtime / "claims.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        yield


def completed(root, item):
    markers = item.get("complete_when", [])
    if not markers:
        return item.get("status") == "complete"
    for marker in markers:
        path = root / marker["path"]
        if not path.exists():
            return False
        if "key" in marker:
            value = read(path)
            for part in marker["key"].split("."):
                value = value.get(part) if isinstance(value, dict) else None
            if value != marker["equals"]:
                return False
    return True


def tasks(root):
    return read(root / "coordination/tasks.json", {"schema": 1, "tasks": []})


def claims(root):
    return read(root / ".research/claims.json", {"schema": 1, "claims": {}, "events": []})


def study_status(root, study):
    result = {k: study[k] for k in ("id", "title", "kind", "status", "report") if k in study}
    if study.get("status") == "interrupted_superseded":
        return result
    if completed(root, study):
        result["status"] = "complete"
    elif study.get("complete_when"):
        result["status"] = "incomplete_or_running"
    if study.get("summary") and (root / study["summary"]).exists():
        summary = read(root / study["summary"])
        result["artifact_status"] = summary.get("status", "not encoded in summary")
        for key in ("completed_predictions", "expected_predictions", "paired_examples", "examples"):
            if key in summary:
                result[key] = summary[key]
    return result


def status(root):
    defined = tasks(root)["tasks"]
    current = claims(root)["claims"]
    rows = []
    for task in defined:
        row = dict(task)
        if task["id"] in current:
            row["claim"] = current[task["id"]]
        if task.get("complete_when"):
            row["completion_artifacts_satisfied"] = completed(root, task)
            row["live_status"] = "complete" if row["completion_artifacts_satisfied"] else task["status"]
        else:
            row["live_status"] = ("complete" if task["status"] == "complete" else
                                  current.get(task["id"], {}).get("status", task["status"]))
        rows.append(row)
    registry = read(root / "coordination/studies.json", {"studies": []})
    return dict(canonical_root=str(root), checked_at=now(),
                tasks=rows, studies=[study_status(root, s) for s in registry["studies"]],
                note="Task ownership is separate from the GPU compute lock. No jobs are started here.")


def check(root):
    """Verify navigation and small provenance records; never load tensor files."""
    errors, links, hashes = [], 0, 0
    for name, field in [("tasks", "tasks"), ("studies", "studies")]:
        items = read(root / f"coordination/{name}.json", {field: []})[field]
        ids = [item["id"] for item in items]
        if len(ids) != len(set(ids)):
            errors.append("Duplicate IDs in " + name)
    studies = read(root / "coordination/studies.json", {"studies": []})["studies"]
    for study in studies:
        for path in [study["report"], *study.get("artifacts", [])]:
            if not (root / path).exists():
                errors.append(f"{study['id']}: unavailable local artifact {path}")
        if study["status"] == "complete" and not completed(root, study):
            errors.append(study["id"] + ": recorded completion markers not satisfied")
    migration = read(root / "coordination/documentation-cleanup.json", {})
    files = set(migration.get("modified_or_created", []))
    files.update(f["destination"] for f in migration.get("imports", []))
    for relative in sorted(files):
        path = root / relative
        if path.suffix != ".md" or not path.exists():
            continue
        for match in re.finditer(r"\[[^\]]*\]\((<[^>]+>|[^)]+)\)", path.read_text()):
            target = match.group(1).strip("<>")
            url = urlsplit(target)
            if url.scheme or not url.path:
                continue
            resolved = Path(unquote(url.path))
            resolved = resolved if resolved.is_absolute() else path.parent / resolved
            links += 1
            if not resolved.exists():
                errors.append(f"{relative}: broken local link {target}")
    for snapshot in migration.get("archived_originals", []):
        path = root / snapshot["archive_path"]
        if not path.exists() or hashlib.sha256(path.read_bytes()).hexdigest() != snapshot["sha256"]:
            errors.append("Archived original changed/missing: " + snapshot["archive_path"])
        hashes += 1
    for imported in migration.get("imports", []):
        path = root / imported["destination"]
        if not path.exists() or hashlib.sha256(path.read_bytes()).hexdigest() != imported["sha256"]:
            errors.append("Imported evidence changed/missing: " + imported["destination"])
        hashes += 1
    return dict(ok=not errors, checked_at=now(), links_checked=links,
                archived_and_imported_hashes_checked=hashes, studies_checked=len(studies), errors=errors,
                scope="Local documentation/evidence availability; no model loading, tensor hashing or jobs")


def add_task(root, task_id, title, kind, scopes, authorization, dependencies):
    if not task_id or any(c not in "abcdefghijklmnopqrstuvwxyz0123456789-_" for c in task_id):
        raise ValueError("Task IDs use lowercase letters, digits, '-' and '_'")
    scopes = [scope(s) for s in scopes]
    if not title.strip() or not authorization.strip():
        raise ValueError("Record a title and the instruction authorizing this task")
    with locked(root):
        register = tasks(root)
        known = {t["id"] for t in register["tasks"]}
        if task_id in known:
            raise ValueError("Task already exists: inspect its evidence and ownership instead")
        if any(d not in known for d in dependencies):
            raise ValueError("Every dependency must be a registered task ID")
        register["tasks"].append(dict(id=task_id, title=title, kind=kind,
            status="ready", write_scopes=scopes, authorization=authorization,
            depends_on=dependencies, created_at=now()))
        atomic(root / "coordination/tasks.json", register)


def claim_task(root, task_id, owner):
    if not owner.strip():
        raise ValueError("Use a stable nonempty agent/chat identifier as owner")
    with locked(root):
        definitions = {t["id"]: t for t in tasks(root)["tasks"]}
        if task_id not in definitions:
            raise ValueError("Register this assigned task before claiming it")
        task = definitions[task_id]
        if task.get("status") == "complete":
            raise ValueError("Task is already owned or done; reuse its recorded evidence")
        if task.get("status") != "ready":
            raise ValueError("Task is not available for a new owner")
        if task.get("complete_when") and completed(root, task):
            raise ValueError("Completion artifacts already exist; reuse the result")
        state = claims(root)
        previous = state["claims"].get(task_id, {})
        if previous.get("status") in ("in_progress", "done", "blocked"):
            raise ValueError("Task is already owned or done; inspect its existing claim")
        for dependency in task.get("depends_on", []):
            d = definitions[dependency]
            c = state["claims"].get(dependency, {})
            if not (d.get("status") == "complete" or completed(root, d) or c.get("status") == "done"):
                raise ValueError("Dependency is not complete: " + dependency)
        reserved = []
        for other in definitions.values():
            c = state["claims"].get(other["id"], {})
            external = other.get("status") == "external" and not completed(root, other)
            if c.get("status") in ("in_progress", "blocked") or external:
                reserved.append(other)
        for other in reserved:
            if any(overlap(a, b) for a in task["write_scopes"] for b in other["write_scopes"]):
                raise ValueError("Write scope overlaps owned task: " + other["id"])
        record = dict(owner=owner, status="in_progress", started_at=now(),
                      updated_at=now(), write_scopes=task["write_scopes"], note="")
        state["claims"][task_id] = record
        state["events"].append(dict(at=now(), task_id=task_id, owner=owner, action="claim"))
        atomic(root / ".research/claims.json", state)
        return record


def update_claim(root, task_id, owner, target, note, evidence):
    if not note.strip():
        raise ValueError("Record progress or a handoff note")
    if target == "done" and not evidence:
        raise ValueError("A completed task needs evidence paths")
    for value in evidence:
        if not (root / scope(value)).exists():
            raise ValueError("Evidence path does not exist: " + value)
    with locked(root):
        state = claims(root)
        record = state["claims"].get(task_id)
        if not record or record["owner"] != owner:
            raise ValueError("Only the recorded owner can update or release this claim")
        if record["status"] not in ("in_progress", "blocked"):
            raise ValueError("Task is no longer active")
        record.update(status=target, updated_at=now(), note=note, evidence=evidence)
        state["events"].append(dict(at=now(), task_id=task_id, owner=owner, action=target, note=note))
        if target == "done":
            register = tasks(root)
            task = next(t for t in register["tasks"] if t["id"] == task_id)
            task.update(status="complete", completed_at=now(), completed_by=owner,
                        completion_note=note, evidence=evidence)
            # Durable completion first: even a crash before the runtime receipt
            # cannot make completed work available for a second claim.
            atomic(root / "coordination/tasks.json", register)
        atomic(root / ".research/claims.json", state)
        return record


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", help="Explicit isolated root for tests or a relocated checkout")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("status")
    commands.add_parser("check")
    add = commands.add_parser("add")
    add.add_argument("--task", required=True)
    add.add_argument("--title", required=True)
    add.add_argument("--kind", choices=["documentation", "analysis", "code", "compute"], required=True)
    add.add_argument("--scope", action="append", required=True)
    add.add_argument("--authorization", required=True)
    add.add_argument("--depends-on", action="append", default=[])
    take = commands.add_parser("claim")
    take.add_argument("--task", required=True)
    take.add_argument("--owner", required=True)
    change = commands.add_parser("update")
    change.add_argument("--task", required=True)
    change.add_argument("--owner", required=True)
    change.add_argument("--status", choices=["in_progress", "blocked", "released", "done"], required=True)
    change.add_argument("--note", required=True)
    change.add_argument("--evidence", action="append", default=[])
    args = parser.parse_args()
    root = canonical_root(args.root)
    try:
        if args.command == "status":
            result = status(root)
        elif args.command == "check":
            result = check(root)
        elif args.command == "add":
            add_task(root, args.task, args.title, args.kind, args.scope, args.authorization, args.depends_on)
            result = dict(registered=args.task)
        elif args.command == "claim":
            result = claim_task(root, args.task, args.owner)
        else:
            result = update_claim(root, args.task, args.owner, args.status, args.note, args.evidence)
        print(json.dumps(result, indent=2))
        if args.command == "check" and not result["ok"]:
            raise SystemExit(1)
    except (ValueError, KeyError) as error:
        parser.exit(2, str(error) + "\n")


if __name__ == "__main__":
    main()
