#!/usr/bin/env python3
"""Local form API for user-authored training/evaluation entries. Never executes jobs."""
import argparse
from datetime import datetime, timezone
import fcntl
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import re
import shlex
import tempfile
import uuid

from experiment_queue import local_path, validate

ROOT = Path(__file__).resolve().parents[1]
KINDS = {'training', 'evaluation', 'training_evaluation'}
ORIGINS = {'http://127.0.0.1:8766', 'http://localhost:8766'}


class Backlog:
    def __init__(self, root=ROOT):
        self.root = root.resolve()
        self.path = self.root / 'experiments/backlog.json'

    def save(self, payload):
        if not isinstance(payload, dict):
            raise ValueError('Expected a run description')
        title = str(payload.get('title', '')).strip()
        question = str(payload.get('question', '')).strip()
        kind = payload.get('kind')
        if not title or len(title) > 200:
            raise ValueError('Give the run a name (up to 200 characters)')
        if kind not in KINDS:
            raise ValueError('Choose training, evaluation, or training + evaluation')
        if len(question) > 4000:
            raise ValueError('Description is too long')
        command_text = str(payload.get('command', '')).strip()
        try:
            command = shlex.split(command_text) if command_text else None
        except ValueError as error:
            raise ValueError(f'Check the command quotes: {error}') from error
        if command:
            if any(w in ('|', '||', '&&', ';', '>', '>>', '<', '&') for w in command):
                raise ValueError('Enter one training/evaluation command without shell operators')
            scripts = [w for w in command if w.endswith('.py')]
            if any('report' in Path(w).stem.lower() for w in scripts):
                raise ValueError('Reports belong outside the experiment backlog')
            if '-c' in command:
                raise ValueError('Use a saved training/evaluation script rather than inline Python')
            if scripts:
                if not local_path(self.root, scripts[0]).is_file():
                    raise ValueError('The runner script must exist in this project')
            elif not any(Path(w).name == 'kv-handoff' for w in command) and not (
                    '-m' in command and 'cis6200_llm_research.handoff.cli' in command):
                raise ValueError('Use a project Python runner or kv-handoff command')
        finished = str(payload.get('completion_file', '')).strip()
        if finished:
            finished_path = local_path(self.root, finished)
            if not finished_path.is_relative_to(self.root / 'results'):
                raise ValueError('The completion file must be under results/')
        queued = payload.get('queue') is True
        if queued and (not command or not finished):
            raise ValueError('Queuing needs a run command and a file written when it finishes')
        key = str(payload.get('completion_key', '')).strip()
        checks = [dict(path=finished)] if finished else []
        if key and checks:
            checks[0].update(key=key, equals='complete')
        requested_id = payload.get('id')
        request_id = str(payload.get('request_id', ''))
        if not request_id or len(request_id) > 100:
            raise ValueError('Missing form request ID; reopen the form')
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with (self.path.parent / '.backlog.lock').open('a') as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            data = json.loads(self.path.read_text())
            entries = data['experiments']
            for entry in entries:
                if entry.get('request_id') == request_id:
                    return entry  # Retried form submissions never duplicate a job.
            old = next((e for e in entries if e['id'] == requested_id), None)
            if requested_id and old is None:
                raise ValueError('This draft no longer exists')
            if old and (old.get('enabled') or old.get('created_by') != 'user'):
                raise ValueError('Only your saved drafts can be edited; active/queued runs stay unchanged')
            if queued and finished_path.exists():
                raise ValueError('That result already exists; choose a new run/output location')
            dependency = str(payload.get('after', '')).strip()
            if dependency and dependency not in {e['id'] for e in entries}:
                raise ValueError('The selected dependency no longer exists')
            slug = re.sub('[^a-z0-9]+', '-', title.lower()).strip('-')[:48] or 'run'
            entry = dict(id=requested_id or slug + '-' + uuid.uuid4().hex[:8],
                         title=title, question=question, kind=kind,
                         priority=old['priority'] if old else max([e.get('priority', 0) for e in entries] + [0]) + 1,
                         status='queued' if queued else 'draft', enabled=queued, created_by='user',
                         created_at=old.get('created_at') if old else datetime.now(timezone.utc).isoformat(),
                         request_id=request_id, depends_on=[dependency] if dependency else [],
                         source='Added by you in the dashboard')
            if command:
                entry['command'] = command
            if checks:
                entry['complete_when'] = checks
            if finished:
                parts = Path(finished).parts
                if len(parts) >= 4 and parts[:2] == ('results', 'comparisons'):
                    entry['campaign'] = str(Path(*parts[:3]))
            replacement = [entry if e['id'] == requested_id else e for e in entries] if old else entries + [entry]
            validate(replacement, self.root)
            data.update(schema=2, experiments=replacement)
            with tempfile.NamedTemporaryFile('w', dir=self.path.parent, prefix='.backlog-', delete=False) as temp:
                json.dump(data, temp, indent=2, allow_nan=False)
                temp.write('\n')
                temporary = Path(temp.name)
            temporary.replace(self.path)
            return entry


def handler_for(backlog):
    class Handler(BaseHTTPRequestHandler):
        def reply(self, status, value):
            body = json.dumps(value).encode()
            self.send_response(status)
            self.send_header('Content-Type', 'application/json')
            self.send_header('Content-Length', str(len(body)))
            origin = self.headers.get('Origin')
            if origin in ORIGINS:
                self.send_header('Access-Control-Allow-Origin', origin)
                self.send_header('Vary', 'Origin')
            self.send_header('Cache-Control', 'no-store')
            self.end_headers()
            self.wfile.write(body)

        def do_OPTIONS(self):
            if self.headers.get('Origin') not in ORIGINS or self.path != '/api/backlog':
                return self.reply(403, {'error': 'This API accepts the local experiment dashboard only'})
            self.send_response(204)
            self.send_header('Access-Control-Allow-Origin', self.headers['Origin'])
            self.send_header('Access-Control-Allow-Methods', 'POST, OPTIONS')
            self.send_header('Access-Control-Allow-Headers', 'Content-Type, X-Backlog-Intent')
            self.send_header('Vary', 'Origin')
            self.end_headers()

        def do_POST(self):
            if self.path != '/api/backlog':
                return self.reply(404, {'error': 'Not found'})
            if self.headers.get('Origin') not in ORIGINS or self.headers.get('X-Backlog-Intent') != 'save':
                return self.reply(403, {'error': 'Save runs from the local experiment dashboard'})
            if self.headers.get('Content-Type', '').split(';')[0] != 'application/json':
                return self.reply(415, {'error': 'Expected JSON'})
            try:
                size = int(self.headers.get('Content-Length', '0'))
                if not 0 < size <= 20000:
                    raise ValueError('Run description is too large or empty')
                payload = json.loads(self.rfile.read(size))
                entry = backlog.save(payload)
            except (ValueError, TypeError, KeyError) as error:
                return self.reply(400, {'error': str(error)})
            except OSError:
                return self.reply(500, {'error': 'Could not save the backlog; no job was launched'})
            return self.reply(201, {'entry': entry})

        def log_message(self, fmt, *args):
            pass
    return Handler


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--port', type=int, default=8767)
    args = parser.parse_args()
    server = ThreadingHTTPServer(('127.0.0.1', args.port), handler_for(Backlog()))
    print(f'Backlog form API: http://127.0.0.1:{server.server_port} · saves user entries only', flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == '__main__':
    main()
