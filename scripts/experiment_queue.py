#!/usr/bin/env python3
"""Serial experiment worker. Leaves existing jobs alone; executes argv, never a shell."""
import argparse
from datetime import datetime, timezone
import fcntl
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]


def now():
    return datetime.now(timezone.utc).isoformat()


def load(path, default=None):
    try:
        return json.loads(path.read_text())
    except FileNotFoundError:
        return default


def atomic(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')
    temporary.replace(path)


def local_path(root, value):
    root = root.resolve()
    p = (root / value).resolve()
    if not p.is_relative_to(root):
        raise ValueError(f'Path is outside project: {value}')
    return p


def complete(root, task):
    checks = task.get('complete_when', [])
    if not checks:
        return False
    for check in checks:
        path = local_path(root, check['path'])
        if not path.is_file():
            return False
        if 'key' in check:
            try:
                value = load(path)
                for part in check['key'].split('.'):
                    value = value[part]
                if value != check.get('equals'):
                    return False
            except (ValueError, KeyError, TypeError):
                return False
    return True


def busy_jobs():
    try:
        result = subprocess.run(['ps', '-ax', '-o', 'pid=,etime=,command='],
                                capture_output=True, text=True, timeout=3, check=True)
    except (OSError, subprocess.SubprocessError):
        return None  # Fail closed: visibility failure is never permission to launch.
    jobs = []
    for line in result.stdout.splitlines():
        fields = line.strip().split(None, 2)
        if len(fields) != 3:
            continue
        try:
            words = shlex.split(fields[2])
        except ValueError:
            continue
        if any(Path(w).name in ('run_four_baselines.py', 'run_still_handoff.py', 'kv-handoff') or
               (Path(w).name.startswith('run_architecture_') and Path(w).suffix == '.py') or
               w == 'cis6200_llm_research.handoff.cli' for w in words):
            jobs.append(dict(pid=int(fields[0]), elapsed=fields[1]))
    return jobs


def compute_idle(root):
    """Nonblocking observation of the existing lock; never waits while holding it."""
    path = root / 'results/handoff/.compute.lock'
    if not path.exists():
        return True
    try:
        with path.open('rb') as handle:
            try:
                fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                return False
            fcntl.flock(handle, fcntl.LOCK_UN)
        return True
    except OSError:
        return False


def validate(tasks, root):
    ids = [t['id'] for t in tasks]
    if len(set(ids)) != len(ids):
        raise ValueError('Duplicate experiment IDs')
    known = set(ids)
    graph = {t['id']: t.get('depends_on', []) for t in tasks}
    def visit(key, stack):
        if key in stack:
            raise ValueError('Cyclic experiment dependencies')
        for parent in graph[key]:
            if parent not in known:
                raise ValueError(f'Unknown dependency {parent}')
            visit(parent, stack | {key})
    for t in tasks:
        if t.get('kind') not in ('training', 'evaluation', 'training_evaluation'):
            raise ValueError(f"{t['id']}: backlog entries must be training or evaluation runs")
        if not t['id'] or any(c not in 'abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789-_' for c in t['id']):
            raise ValueError('Experiment IDs must be safe filenames')
        visit(t['id'], set())
        command = t.get('command')
        if command is not None and (not isinstance(command, list) or not command or not all(isinstance(w, str) and w for w in command)):
            raise ValueError(f"{t['id']}: command must be a nonempty argv array")
        if command and any('report' in Path(w).stem.lower() for w in command if w.endswith('.py')):
            raise ValueError(f"{t['id']}: report generation belongs outside the experiment backlog")
        if t.get('enabled') and (not command or not t.get('complete_when')):
            raise ValueError(f"{t['id']}: enabled tasks need a command and completion checks")
        for check in t.get('complete_when', []):
            local_path(root, check['path'])
    return tasks


def select_task(tasks, state, root):
    records = state.setdefault('tasks', {})
    for task in tasks:
        record = records.setdefault(task['id'], {})
        # Check artifacts first: another runner may already have finished this task.
        if complete(root, task):
            record.update(status='complete', observed_at=now())
        elif record.get('status') == 'complete':
            record.update(status='needs-review', message='Completion artifacts are missing; refusing an automatic rerun')
        elif task.get('campaign'):
            stages = local_path(root, task['campaign']) / 'stages'
            failed = [p.stem for p in stages.glob('*.json') if (load(p, {}) or {}).get('status') == 'failed']
            if failed:
                record.update(status='needs-review', message='An existing campaign stage failed: ' + ', '.join(failed))
    for task in sorted(tasks, key=lambda t: t.get('priority', 999)):
        record = records[task['id']]
        if record.get('status') in ('complete', 'failed', 'interrupted', 'needs-review'):
            continue
        if not task.get('enabled') or not task.get('command'):
            record['status'] = 'planned'
            continue
        if not all(records.get(d, {}).get('status') == 'complete' for d in task.get('depends_on', [])):
            record['status'] = 'blocked'
            continue
        if not all(local_path(root, p).is_file() for p in task.get('requires', [])):
            record['status'] = 'blocked'
            record['message'] = 'Required inputs are not ready'
            continue
        record['status'] = 'queued'
        return task
    return None


def scoped_tasks(tasks, only=None):
    """Explicit execution scope; unrelated historical failures remain untouched."""
    if only is None:
        return tasks
    selected = set(only)
    known = {task['id'] for task in tasks}
    if not selected or selected - known:
        raise ValueError('Execution scope must name existing experiment IDs')
    result = [task for task in tasks if task['id'] in selected]
    for task in result:
        if set(task.get('depends_on', [])) - selected:
            raise ValueError('Include every dependency in the explicit execution scope')
    return result


def run_worker(root, backlog, poll=15, idle_seconds=30, once=False, dry_run=False, only=None):
    folder = root / 'results/experiment-queue'
    if dry_run:
        tasks = scoped_tasks(validate(load(backlog)['experiments'], root), only)
        state = {'tasks': {}}
        selected = select_task(tasks, state, root)
        print(json.dumps(dict(next=selected, tasks=state['tasks'], jobs=busy_jobs(), compute_idle=compute_idle(root)), indent=2))
        return
    folder.mkdir(parents=True, exist_ok=True)
    # This is the queue's own lock. The worker never holds the GPU lock for a child.
    with (folder / 'worker.lock').open('a') as owner:
        try:
            fcntl.flock(owner, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise RuntimeError('An experiment queue worker is already running') from None
        state_path = folder / 'state.json'
        state = load(state_path, {'tasks': {}})
        current = scoped_tasks(validate(load(backlog)['experiments'], root), only)
        scope = {task['id'] for task in current}
        for key, record in state.get('tasks', {}).items():
            if key not in scope:
                continue
            if record.get('status') == 'running':
                record.update(status='interrupted', message='Worker restarted; inspect child/log before retrying')
        state.update(pid=os.getpid(), started_at=now(), scope=sorted(scope))
        idle_since = None
        def save(status, message):
            state.update(status=status, message=message, updated_at=now())
            atomic(state_path, state)
        print(f'Queue worker PID {os.getpid()}: waiting behind existing experiments', flush=True)
        try:
            while True:
                tasks = scoped_tasks(validate(load(backlog)['experiments'], root), only)
                task = select_task(tasks, state, root)
                if any(state['tasks'][t['id']].get('status') in ('failed', 'interrupted', 'needs-review') for t in tasks):
                    save('needs-review', 'A task needs review. No further jobs will start.')
                    return
                jobs = busy_jobs()
                state['existing_jobs'] = jobs
                if jobs is None or jobs or not compute_idle(root):
                    idle_since = None
                    save('waiting', 'Waiting for existing training / evaluation jobs; leaving them untouched.' if jobs is not None else 'Process visibility unavailable; no jobs will start.')
                elif task is None:
                    save('idle', 'All runnable tasks are complete. Planned ideas need a runnable specification.')
                else:
                    idle_since = idle_since or time.monotonic()
                    remaining = max(0, idle_seconds - (time.monotonic() - idle_since))
                    if remaining > 0:
                        save('waiting', f'GPU is idle; observing {remaining:.0f}s of quiet before the next task.')
                    else:
                        record = state['tasks'][task['id']]
                        attempt = record.get('attempts', 0) + 1
                        logfile = folder / f"{task['id']}-{attempt}.log"
                        # All accelerator commands must acquire the project's lock themselves.
                        # The supplied frozen runner does; a race exits safely and is deferred.
                        with logfile.open('ab') as output:
                            child = subprocess.Popen(task['command'], cwd=root, stdout=output, stderr=subprocess.STDOUT,
                                                     start_new_session=True, stdin=subprocess.DEVNULL)
                            record.update(status='running', pid=child.pid, attempts=attempt, started_at=now(),
                                          command=task['command'], log=str(logfile.relative_to(root)))
                            save('running', f"Running {task['title']}")
                            print(f"Started {task['id']} · PID {child.pid}", flush=True)
                            while child.poll() is None:
                                save('running', f"Running {task['title']}")
                                time.sleep(poll)
                        record.update(exit_code=child.returncode, finished_at=now())
                        if complete(root, task):
                            record['status'] = 'complete'
                        elif child.returncode and 'Another handoff computation is active' in logfile.read_text(errors='replace'):
                            record.update(status='queued', message='Another job acquired the compute lock; deferred safely')
                        else:
                            record.update(status='failed', message='Command failed or completion artifacts are missing; inspect log')
                            save('needs-review', f"{task['id']} failed; queue stopped before further jobs")
                            return
                        idle_since = None
                        save('waiting', 'Task finished; checking the next dependency')
                if once:
                    return
                time.sleep(poll)
        except KeyboardInterrupt:
            # Child has an independent session and is never terminated by this worker.
            save('stopped', 'Worker stopped. Any launched training/evaluation continues independently.')
            print('Queue stopped; no experiment process was signaled.', flush=True)
        except Exception as error:
            save('needs-review', f'{type(error).__name__}: {error}; no further tasks will start')
            raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--backlog', type=Path, default=ROOT / 'experiments/backlog.json')
    parser.add_argument('--poll', type=float, default=15)
    parser.add_argument('--idle-seconds', type=float, default=30)
    parser.add_argument('--once', action='store_true', help='One scheduling pass; waits for a child if it starts')
    parser.add_argument('--dry-run', action='store_true', help='Inspect only; never writes state or launches jobs')
    parser.add_argument('--only', action='append', metavar='ID',
                        help='Execute only these explicitly named tasks; include their dependencies. Other records stay unchanged.')
    args = parser.parse_args()
    if args.poll <= 0 or args.idle_seconds < 0:
        parser.error('poll must be positive and idle-seconds nonnegative')
    run_worker(ROOT, args.backlog, args.poll, args.idle_seconds, args.once, args.dry_run, args.only)


if __name__ == '__main__':
    main()
