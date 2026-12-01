"""Form persistence and HTTP checks in temporary projects; no real jobs are created."""
from concurrent.futures import ThreadPoolExecutor
import http.client
import importlib.util
import json
from pathlib import Path
import sys
import tempfile
import threading
import unittest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'scripts'))
spec = importlib.util.spec_from_file_location('experiment_backlog', ROOT / 'scripts/experiment_backlog.py')
api = importlib.util.module_from_spec(spec)
spec.loader.exec_module(api)


class BacklogFormTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name).resolve()
        (self.root / 'experiments').mkdir()
        (self.root / 'experiments/backlog.json').write_text('{"schema":2,"experiments":[]}')
        (self.root / 'scripts').mkdir()
        (self.root / 'scripts/evaluate.py').write_text('# fixture only; never executed\n')
        self.store = api.Backlog(self.root)

    def payload(self, **changes):
        return dict(title='My evaluation',kind='evaluation',request_id='request-1',**changes)

    def entries(self):
        return json.loads(self.store.path.read_text())['experiments']

    def test_draft_needs_no_command_and_never_executes(self):
        entry = self.store.save(self.payload(question='My own experiment'))
        self.assertEqual(entry['status'],'draft')
        self.assertFalse(entry['enabled'])
        self.assertNotIn('command',entry)
        self.assertFalse((self.root/'results').exists())

    def test_draft_can_be_edited_and_queued(self):
        draft=self.store.save(self.payload())
        p=self.payload(id=draft['id'],queue=True,command='python3 scripts/evaluate.py --seed 7',completion_file='results/my-eval/summary.json')
        p['request_id']='request-2'
        entry=self.store.save(p)
        self.assertEqual(entry['id'],draft['id'])
        self.assertTrue(entry['enabled'])
        self.assertEqual(entry['command'],['python3','scripts/evaluate.py','--seed','7'])
        self.assertEqual(len(self.entries()),1)
        p['request_id']='request-3'
        with self.assertRaisesRegex(ValueError,'Only your saved drafts'):
            self.store.save(p)

    def test_retry_is_idempotent(self):
        first=self.store.save(self.payload())
        second=self.store.save(self.payload())
        self.assertEqual(first['id'],second['id'])
        self.assertEqual(len(self.entries()),1)

    def test_queue_needs_command_and_completion_file(self):
        with self.assertRaisesRegex(ValueError,'Queuing needs'):
            self.store.save(self.payload(queue=True))
        self.assertEqual(self.entries(),[])

    def test_reports_and_path_escape_rejected(self):
        with self.assertRaises(ValueError):self.store.save(dict(self.payload(),kind='report'))
        with self.assertRaisesRegex(ValueError,'Reports belong'):
            self.store.save(self.payload(command='python3 scripts/report_four_baselines.py'))
        with self.assertRaises(ValueError):
            self.store.save(self.payload(completion_file='../outside.json'))
        self.assertEqual(self.entries(),[])

    def test_two_concurrent_saves_preserve_both_entries(self):
        first=self.payload();second=self.payload();second['request_id']='request-2'
        with ThreadPoolExecutor(max_workers=2) as pool:
            list(pool.map(self.store.save,[first,second]))
        self.assertEqual(len(self.entries()),2)

    def test_http_requires_dashboard_origin_and_writes_only_draft(self):
        server=api.ThreadingHTTPServer(('127.0.0.1',0),api.handler_for(self.store))
        thread=threading.Thread(target=server.serve_forever,daemon=True);thread.start()
        self.addCleanup(server.server_close);self.addCleanup(server.shutdown)
        connection=http.client.HTTPConnection('127.0.0.1',server.server_port)
        self.addCleanup(connection.close)
        body=json.dumps(self.payload())
        connection.request('POST','/api/backlog',body,{'Content-Type':'application/json','Origin':'http://untrusted.example','X-Backlog-Intent':'save'})
        response=connection.getresponse();response.read();self.assertEqual(response.status,403)
        self.assertEqual(self.entries(),[])
        connection.request('POST','/api/backlog',body,{'Content-Type':'application/json','Origin':'http://127.0.0.1:8766','X-Backlog-Intent':'save'})
        response=connection.getresponse();saved=json.loads(response.read())
        self.assertEqual(response.status,201)
        self.assertEqual(saved['entry']['status'],'draft')
        self.assertFalse((self.root/'results').exists())


if __name__=='__main__':unittest.main()
