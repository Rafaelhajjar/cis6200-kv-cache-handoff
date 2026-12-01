#!/usr/bin/env python3
"""Read-only local dashboard. Standard library only; never imports training code."""
import argparse
from collections import defaultdict
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import math
from pathlib import Path
import shlex
import subprocess
import threading
import time
from urllib.parse import unquote, urlsplit

ROOT = Path(__file__).resolve().parents[1]
METHODS = ['native', 'no_context', 'reinject', 'source', 'identity', 'cfm',
           'kv_lingo', 'cachebridge', 'cachelink']
STAGES = ['load-models', 'fit-cfm', 'fit-cachebridge_initial', 'fit-kv_lingo',
          'cachebridge-readout-calibration', 'train-kv_lingo', 'train-cachelink',
          'initial-validation-audit', 'evaluate-98-examples']
PREDICTION_KEYS = ('example_id', 'document_id', 'source_name', 'length_variant',
                   'method', 'em', 'f1', 'first_answer_token_seconds',
                   'handoff_matmul_flops', 'context_sha256')


def finite(value):
    return isinstance(value, (int, float)) and math.isfinite(value)


def mean(values):
    values = [x for x in values if finite(x)]
    return sum(values) / len(values) if values else None


class Reader:
    """Cache compact parsed records by metadata; no tensor/checkpoint reads."""
    def __init__(self):
        self.cache = {}
        self.warnings = set()

    def json(self, path, default=None, prediction=False):
        try:
            stat = path.stat()
            key = (str(path), prediction)
            stamp = (stat.st_mtime_ns, stat.st_size)
            if key not in self.cache or self.cache[key][0] != stamp:
                value = json.loads(path.read_text())
                if prediction:
                    value = {k: value.get(k) for k in PREDICTION_KEYS}
                self.cache[key] = (stamp, value)
            return self.cache[key][1]
        except FileNotFoundError:
            return default
        except (OSError, ValueError, TypeError, AttributeError) as error:
            self.warnings.add(f'{path.name}: {type(error).__name__}; waiting for a readable record')
            return default

    def lines(self, path, tail_bytes=None):
        try:
            with path.open('rb') as handle:
                if tail_bytes and path.stat().st_size > tail_bytes:
                    handle.seek(-tail_bytes, 2)
                    handle.readline()
                raw = handle.read().decode('utf-8', errors='replace')
        except FileNotFoundError:
            return []
        except OSError as error:
            self.warnings.add(f'{path.name}: {error}')
            return []
        result = []
        lines = raw.splitlines(keepends=True)
        for i, line in enumerate(lines):
            try:
                result.append(json.loads(line))
            except ValueError:
                if i != len(lines) - 1 or line.endswith('\n'):
                    self.warnings.add(f'{path.name}: unreadable JSONL record {i + 1}')
        return result


def process_list(root):
    """Observe existing runners. Never signals, attaches to, or locks a process."""
    try:
        output = subprocess.run(['ps', '-ax', '-o', 'pid=,etime=,command='],
                                capture_output=True, text=True, timeout=3, check=True).stdout
    except (OSError, subprocess.SubprocessError):
        return None
    jobs = []
    for line in output.splitlines():
        parts = line.strip().split(None, 2)
        if len(parts) != 3:
            continue
        try:
            words = shlex.split(parts[2])
            if not any(Path(w).name in ('run_four_baselines.py', 'run_still_handoff.py') or
                       (Path(w).name.startswith('run_architecture_') and Path(w).suffix == '.py') for w in words):
                continue
            campaign = words[words.index('--campaign') + 1]
            if not Path(campaign).is_absolute():
                campaign = str(root / campaign)
            campaign = str(Path(campaign).resolve())
            if not Path(campaign).is_relative_to(root / 'results/comparisons'):
                continue
            stage = words[words.index('--stage') + 1] if '--stage' in words else 'all'
            jobs.append(dict(pid=int(parts[0]), elapsed=parts[1], campaign=campaign, stage=stage))
        except (ValueError, IndexError):
            continue
    return jobs


def rankings(records, expected, summary=None):
    """Rank only identical examples, in one run and dataset/length cell at a time."""
    cells = defaultdict(dict)
    for row in records:
        if not isinstance(row, dict) or not all(row.get(k) is not None for k in ('example_id', 'method', 'source_name', 'length_variant')):
            continue
        if not finite(row.get('em')) or not finite(row.get('f1')):
            continue
        # Later complete records supersede duplicate append/resume entries.
        cell = f"{row['source_name']}/{row['length_variant']}"
        cells[cell][(row['example_id'], row['method'])] = row
    result = []
    for cell, indexed in sorted(cells.items()):
        ids = {key[0] for key in indexed}
        common = sorted(i for i in ids if all((i, m) in indexed for m in expected))
        rows = []
        for method in expected:
            paired = [indexed[(i, method)] for i in common]
            if not paired:
                continue
            native = [indexed[(i, 'native')] for i in common] if 'native' in expected else []
            no_context = [indexed[(i, 'no_context')] for i in common] if 'no_context' in expected else []
            f1 = mean([r['f1'] for r in paired])
            gap = mean([r['f1'] for r in native]) - mean([r['f1'] for r in no_context]) if native and no_context else None
            official = (summary or {}).get(cell, {}).get('metrics', {}).get('f1', {}).get(method, {})
            rows.append(dict(method=method, examples=len(paired),
                             documents=len({r.get('document_id') for r in paired}),
                             em=mean([r['em'] for r in paired]), f1=f1,
                             f1_ci95=official.get('ci95'),
                             recovered=(f1 - mean([r['f1'] for r in no_context])) / gap if gap is not None and gap >= .05 else None,
                             seconds=mean([mean(r.get('first_answer_token_seconds') or []) for r in paired]),
                             gflops=mean([r.get('handoff_matmul_flops') / 1e9 for r in paired if finite(r.get('handoff_matmul_flops'))])))
        rows.sort(key=lambda r: (-r['f1'], -r['em'], r['method']))
        result.append(dict(cell=cell, paired_examples=len(common), observed_examples=len(ids), rows=rows))
    return result


class Monitor:
    def __init__(self, root=ROOT):
        self.root = root.resolve()
        self.reader = Reader()
        self.lock = threading.Lock()
        self.updated = 0
        self.cached = None

    def campaign(self, folder, jobs):
        read = self.reader.json
        cfg = read(folder / 'config.json', {})
        events = self.reader.lines(folder / 'events.jsonl', tail_bytes=2_000_000)
        stages = {p.stem: read(p, {}) for p in sorted((folder / 'stages').glob('*.json'))}
        active_jobs = [j for j in (jobs or []) if j['campaign'] == str(folder)]
        summary = read(folder / 'summary.json', {})
        partial = read(folder / 'summary-partial.json', {})
        context = read(folder / 'evaluation-context.json', {})
        records = [read(p, {}, prediction=True) for p in sorted((folder / 'predictions').glob('*.json'))]
        if not records:
            records = self.reader.lines(folder / 'predictions.jsonl')
        # Reject records for another evaluation identity instead of mixing resumptions.
        if context.get('context_sha256'):
            valid = [r for r in records if r.get('context_sha256') == context['context_sha256']]
            if len(valid) != len(records):
                self.reader.warnings.add(f'{folder.name}: excluded predictions with a different evaluation context')
            records = valid
        evaluation = self.reader.lines(folder / 'evaluation-examples.jsonl')
        total = len(evaluation)
        expected = list(cfg.get('methods') or METHODS)
        latest = events[-1] if events else {}
        age = None
        if latest.get('at'):
            try:
                age = max(0, time.time() - datetime.fromisoformat(latest['at']).timestamp())
            except ValueError:
                pass
        active_stages = [k for k, v in stages.items() if v.get('status') == 'running']
        if summary:
            status = 'complete'
        elif active_stages:
            status = 'running' if active_jobs or (jobs is None and age is not None and age < 120) else 'unconfirmed'
        elif any(v.get('status') == 'failed' for v in stages.values()):
            status = 'failed'
        elif active_jobs:
            status = 'waiting'
        else:
            status = 'pending'
        methods = []
        for method in cfg.get('tracked_methods', ('cfm', 'kv_lingo', 'cachebridge', 'cachelink')):
            base = folder / 'checkpoints' / method
            checkpoint = read(base / 'latest.json', {})
            best = read(base / 'best.json', {})
            complete = read(base / 'complete.json', {})
            curve = read(base / 'learning-curve.json', {})
            history = {h['step']: h for h in curve.get('history', [])}
            for event in events:
                if event.get('method') == method and event.get('message') == 'Training update':
                    history[event['step']] = event
            trained = method in cfg.get('trainable_methods', ('kv_lingo', 'cachelink'))
            step = max([checkpoint.get('step', 0), *history.keys()])
            target = cfg.get('training_steps') if trained else None
            name = 'train-' + method if trained else ('fit-cfm' if method == 'cfm' else 'cachebridge-readout-calibration')
            method_status = 'complete' if complete or (not trained and checkpoint) else stages.get(name, {}).get('status', 'pending')
            if method_status == 'running' and status == 'unconfirmed':
                method_status = 'unconfirmed'
            validations = [dict(step=e['step'], kl=e['validation_kl']) for e in events
                           if e.get('method') == method and e.get('message') == 'Checkpoint saved']
            methods.append(dict(name=method, status=method_status, step=step, total=target,
                                checkpoint_step=checkpoint.get('step'), best=best or complete.get('best'),
                                history=[dict(step=h['step'], kl=h.get('kl'), loss=h.get('loss')) for _, h in sorted(history.items())],
                                validation=validations))
        rel = str(folder.relative_to(self.root))
        artifacts = [dict(label=name, path=f'{rel}/{name}') for name in
                     ('PROTOCOL.md', 'summary.json', 'summary-partial.json', 'REPORT.md', 'cases.html', 'events.jsonl')
                     if (folder / name).is_file()]
        return dict(id=rel, name=folder.name, kind='campaign', status=status,
                    source=cfg.get('source', {}).get('id'), target=cfg.get('target', {}).get('id'),
                    fidelity=cfg.get('fidelity', 'Exploratory development comparison'),
                    stages=[dict(name=k, **{x: v for x, v in stages.get(k, {}).items() if x != 'stage'}) for k in dict.fromkeys(cfg.get('stage_order', STAGES) + list(stages))],
                    methods=methods, jobs=active_jobs, heartbeat_age=age,
                    last_event=latest, events=events[-12:], expected_predictions=total * len(expected),
                    predictions=len({(r.get('example_id'), r.get('method')) for r in records}),
                    expected_examples=total, rankings=rankings(records, expected, summary.get('quality', {})),
                    artifacts=artifacts)

    def handoff(self, folder):
        read = self.reader.json
        meta = read(folder / 'run.json', {})
        cfg = meta.get('config', {})
        evaluation = read(folder / 'evaluation.json', {})
        records = self.reader.lines(folder / 'predictions.jsonl')
        expected = ['native', 'no_context', 'reinject', 'source', 'identity'] + list(evaluation.get('checkpoints', {}))
        rel = str(folder.relative_to(self.root))
        return dict(id=rel, name=meta.get('run_id', folder.name), kind='smoke', status=meta.get('status', 'unknown'),
                    source=cfg.get('source', {}).get('id'), target=cfg.get('target', {}).get('id'),
                    fidelity='Earlier engineering smoke check · ' + evaluation.get('split', 'unknown') + ' split',
                    predictions=len(records), expected_predictions=len(evaluation.get('example_ids', [])) * len(expected),
                    rankings=rankings(records, expected, read(folder / 'summary.json', {})),
                    methods=[], stages=[], events=[], jobs=[],
                    artifacts=[dict(label=n, path=f'{rel}/{n}') for n in ('run.json', 'evaluation.json', 'summary.json', 'predictions.jsonl') if (folder / n).is_file()])

    def snapshot(self):
        with self.lock:
            if self.cached is not None and time.monotonic() - self.updated < 5:
                return self.cached
            self.reader.warnings.clear()
            jobs = process_list(self.root)
            runs = [self.campaign(p, jobs) for p in sorted((self.root / 'results/comparisons').glob('*'), reverse=True)
                    if p.is_dir() and (p / 'config.json').is_file()]
            for p in sorted((self.root / 'results/handoff').glob('*'), reverse=True):
                if (p / 'evaluation.json').is_file() and (p / 'run.json').is_file():
                    runs.append(self.handoff(p))
            backlog = self.reader.json(self.root / 'experiments/backlog.json', {}).get('experiments', [])
            indexed = {r['id']: r for r in runs}
            backlog = [dict(e, status=indexed[e['campaign']]['status']) if e.get('campaign') in indexed else dict(e) for e in backlog]
            self.cached = dict(project='KV-cache handoff', generated_at=datetime.now(timezone.utc).isoformat(),
                               runs=runs, backlog=sorted(backlog, key=lambda e: e.get('priority', 999)),
                               queue=self.reader.json(self.root / 'results/experiment-queue/state.json', {}),
                               process_visibility=jobs is not None, warnings=sorted(self.reader.warnings),
                               root=str(self.root))
            self.updated = time.monotonic()
            return self.cached


def page(root, state=None):
    html = (root / 'dashboard/index.html').read_text()
    if state is not None:
        payload = json.dumps(state, allow_nan=False).replace('<', '\\u003c')
        html = html.replace('/*__SNAPSHOT__*/null', payload)
    return html.encode()


def handler_for(monitor):
    class Handler(BaseHTTPRequestHandler):
        def send(self, body, content_type='application/json; charset=utf-8', status=200):
            self.send_response(status)
            self.send_header('Content-Type', content_type)
            self.send_header('Cache-Control', 'no-store')
            self.send_header('Content-Length', str(len(body)))
            self.send_header('X-Content-Type-Options', 'nosniff')
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            route = urlsplit(self.path).path
            if route in ('/', '/index.html'):
                return self.send(page(monitor.root), 'text/html; charset=utf-8')
            if route == '/api/state':
                return self.send(json.dumps(monitor.snapshot(), allow_nan=False).encode())
            if route.startswith('/artifact/'):
                requested = unquote(route[len('/artifact/'):])
                path = (monitor.root / requested).resolve()
                allowed = (monitor.root / 'results').resolve()
                if not path.is_relative_to(allowed) or path.suffix not in ('.json', '.jsonl', '.md', '.html', '.csv'):
                    return self.send(b'Not found', 'text/plain', 404)
                try:
                    body = path.read_bytes()
                except OSError:
                    return self.send(b'Not found', 'text/plain', 404)
                # Artifact HTML can include scripts; show it as text on this origin.
                return self.send(body, 'text/plain; charset=utf-8')
            return self.send(b'Not found', 'text/plain', 404)

        def log_message(self, fmt, *args):
            pass
    return Handler


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--port', type=int, default=8766)
    parser.add_argument('--export', type=Path, help='Write one self-contained offline HTML snapshot and exit')
    args = parser.parse_args()
    monitor = Monitor()
    if args.export:
        args.export.parent.mkdir(parents=True, exist_ok=True)
        args.export.write_bytes(page(ROOT, monitor.snapshot()))
        print(f'Saved {args.export.resolve()}')
        return
    server = ThreadingHTTPServer(('127.0.0.1', args.port), handler_for(monitor))
    print(f'Experiment dashboard: http://127.0.0.1:{server.server_port}', flush=True)
    print('Read-only · refreshes every 10 seconds · Ctrl+C stops only this dashboard', flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == '__main__':
    main()
