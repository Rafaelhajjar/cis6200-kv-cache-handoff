"""CPU-only integration checks; never import or invoke the model environment."""
import fcntl
import importlib.util
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]


def module(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / 'scripts' / (name + '.py'))
    result = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(result)
    return result


dashboard = module('experiment_dashboard')
queue = module('experiment_queue')


class DashboardTests(unittest.TestCase):
    def test_frozen_architecture_runner_is_observed(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            campaign = root / 'results/comparisons/architecture-error_transport'
            command = f'123 00:10 python {campaign}/code/scripts/run_architecture_error_transport.py --campaign {campaign} --stage all'
            with patch.object(dashboard.subprocess, 'run', return_value=SimpleNamespace(stdout=command)):
                jobs = dashboard.process_list(root)
            self.assertEqual(len(jobs), 1)
            self.assertEqual(jobs[0]['pid'], 123)
            self.assertEqual(jobs[0]['campaign'], str(campaign))

    def test_custom_memory_method_is_tracked_without_default_baseline_stages(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            p = root / 'results/comparisons/still'
            (p / 'checkpoints/still_memory').mkdir(parents=True)
            (p / 'config.json').write_text(json.dumps(dict(methods=['native', 'still_memory'],
                tracked_methods=['still_memory'], trainable_methods=['still_memory'],
                training_steps=1000, stage_order=['train-still_memory', 'evaluate-still'])))
            (p / 'checkpoints/still_memory/latest.json').write_text('{"step":50}')
            run = dashboard.Monitor(root).campaign(p, [])
            self.assertEqual([m['name'] for m in run['methods']], ['still_memory'])
            self.assertEqual(run['methods'][0]['step'], 50)
            self.assertEqual(run['methods'][0]['total'], 1000)
            self.assertEqual([s['name'] for s in run['stages']], ['train-still_memory', 'evaluate-still'])

    def test_http_routes_and_artifact_boundary(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);(root/'results').mkdir();(root/'private.json').write_text('{"private":true}')
            (root/'results/summary.json').write_text('{"f1":0.5}')
            monitor=SimpleNamespace(root=root,snapshot=lambda:{'runs':[]})
            handler=dashboard.handler_for(monitor)
            def request(path):
                sent=[]
                fake=SimpleNamespace(path=path,send=lambda *args:sent.append(args))
                handler.do_GET(fake)
                return sent[0]
            self.assertEqual(json.loads(request('/api/state')[0]),{'runs':[]})
            self.assertEqual(request('/artifact/results/summary.json')[0],b'{"f1":0.5}')
            self.assertEqual(request('/artifact/results/../private.json')[2],404)
            self.assertEqual(request('/artifact/%2e%2e/private.json')[2],404)
            self.assertEqual(request('/start-training')[2],404)

    def test_only_common_examples_and_separate_lengths_rank(self):
        def row(i, m, length=256, score=1):
            return dict(example_id=i, document_id=i, method=m, source_name='retrieval', length_variant=length,
                        em=score, f1=score, first_answer_token_seconds=[1], handoff_matmul_flops=1e9)
        records = [row('a', 'native'), row('a', 'no_context', score=0), row('a', 'cfm', score=.5),
                   row('b', 'native'), row('b', 'no_context'), row('c', 'cfm', 2048)]
        groups = dashboard.rankings(records, ['native', 'no_context', 'cfm'])
        g = next(g for g in groups if g['cell']=='retrieval/256')
        self.assertEqual(g['paired_examples'], 1)
        cfm = next(r for r in g['rows'] if r['method']=='cfm')
        self.assertEqual(cfm['f1'], .5)
        self.assertEqual(cfm['recovered'], .5)
        self.assertEqual(next(g for g in groups if g['cell']=='retrieval/2048')['rows'], [])

    def test_partial_write_is_tolerated_and_read_is_unchanged(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / 'events.jsonl'
            p.write_text('{"step":1}\n{"step":')
            stat = p.stat()
            reader = dashboard.Reader()
            self.assertEqual(reader.lines(p), [{'step': 1}])
            self.assertEqual(reader.warnings, set())
            self.assertEqual(p.stat().st_mtime_ns, stat.st_mtime_ns)

    def test_foreign_context_is_excluded(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            p = root / 'results/comparisons/test'
            (p / 'predictions').mkdir(parents=True)
            (p / 'config.json').write_text('{"methods":["native"]}')
            (p / 'evaluation-context.json').write_text('{"context_sha256":"right"}')
            row = dict(example_id='a', document_id='a', method='native', source_name='x', length_variant=1, f1=1, em=1,context_sha256='wrong')
            (p / 'predictions/a-native.json').write_text(json.dumps(row))
            before = {f: f.read_bytes() for f in p.rglob('*') if f.is_file()}
            state = dashboard.Monitor(root).snapshot()
            self.assertEqual(state['runs'][0]['predictions'], 0)
            self.assertTrue(state['warnings'])
            self.assertEqual(before, {f: f.read_bytes() for f in p.rglob('*') if f.is_file()})

    def test_export_escapes_script_breakout(self):
        html = dashboard.page(ROOT, {'project':'</script><script>alert(1)</script>'}).decode()
        self.assertNotIn('const SNAPSHOT = {"project": "</script>', html)
        self.assertIn('\\u003c/script>', html)


class QueueTests(unittest.TestCase):
    def make_task(self, root, name='one', dependencies=None, fails=False):
        out = root / (name + '.json')
        code = 'raise SystemExit(7)' if fails else f'from pathlib import Path; Path({str(out)!r}).write_text(\'{{"status":"complete"}}\')'
        return dict(id=name, title=name, kind='evaluation', priority=1, enabled=True, depends_on=dependencies or [],
                    command=[sys.executable, '-c', code],
                    complete_when=[dict(path=name+'.json', key='status', equals='complete')])

    def run_once(self, root, tasks, jobs=None):
        backlog = root / 'backlog.json'
        backlog.write_text(json.dumps({'experiments':tasks}))
        with patch.object(queue, 'busy_jobs', return_value=[] if jobs is None else jobs):
            queue.run_worker(root, backlog, poll=.01, idle_seconds=0, once=True)
        return queue.load(root / 'results/experiment-queue/state.json')

    def test_busy_job_never_launches(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            state=self.run_once(root,[self.make_task(root)],jobs=[{'pid':999}])
            self.assertEqual(state['status'],'waiting')
            self.assertFalse((root/'one.json').exists())

    def test_visibility_failure_never_launches(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp); task=self.make_task(root)
            backlog=root/'backlog.json';backlog.write_text(json.dumps({'experiments':[task]}))
            with patch.object(queue,'busy_jobs',return_value=None):
                queue.run_worker(root,backlog,poll=.01,idle_seconds=0,once=True)
            self.assertFalse((root/'one.json').exists())

    def test_real_compute_lock_blocks_without_changes(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);p=root/'results/handoff/.compute.lock';p.parent.mkdir(parents=True);p.write_text('existing')
            with p.open('r') as handle:
                fcntl.flock(handle,fcntl.LOCK_EX|fcntl.LOCK_NB)
                state=self.run_once(root,[self.make_task(root)])
                self.assertEqual(state['status'],'waiting')
                self.assertFalse((root/'one.json').exists())
            self.assertEqual(p.read_text(),'existing')

    def test_serial_dependencies_and_no_duplicate_rerun(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            tasks=[self.make_task(root),self.make_task(root,'two',['one'])]
            self.run_once(root,tasks)
            first=(root/'one.json').stat().st_mtime_ns
            self.assertFalse((root/'two.json').exists())
            self.run_once(root,tasks)
            self.assertTrue((root/'two.json').exists())
            state=self.run_once(root,tasks)
            self.assertEqual((root/'one.json').stat().st_mtime_ns,first)
            self.assertEqual(state['status'],'idle')

    def test_failure_stops_next_task(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            tasks=[self.make_task(root,fails=True),self.make_task(root,'two',['one'])]
            state=self.run_once(root,tasks)
            self.assertEqual(state['status'],'needs-review')
            state=self.run_once(root,tasks)
            self.assertEqual(state['tasks']['one']['attempts'],1)
            self.assertFalse((root/'two.json').exists())

    def test_cycles_and_missing_completion_check_are_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);a=self.make_task(root,dependencies=['two']);b=self.make_task(root,'two',['one'])
            with self.assertRaises(ValueError): queue.validate([a,b],root)
            a['depends_on']=[];a.pop('complete_when')
            with self.assertRaises(ValueError): queue.validate([a],root)

    def test_worker_restart_does_not_duplicate_unfinished_child(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            p=root/'results/experiment-queue/state.json';p.parent.mkdir(parents=True)
            p.write_text(json.dumps({'tasks':{'one':{'status':'running','pid':12345}}}))
            state=self.run_once(root,[self.make_task(root)])
            self.assertEqual(state['tasks']['one']['status'],'interrupted')
            self.assertFalse((root/'one.json').exists())

    def test_existing_failed_campaign_requires_review(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);folder=root/'results/comparisons/a/stages';folder.mkdir(parents=True)
            (folder/'fit.json').write_text('{"status":"failed"}')
            task=self.make_task(root);task['campaign']='results/comparisons/a'
            state=self.run_once(root,[task])
            self.assertEqual(state['status'],'needs-review')
            self.assertFalse((root/'one.json').exists())

    def test_explicit_scope_preserves_unrelated_failed_history(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            old=self.make_task(root, 'old')
            current=self.make_task(root)
            backlog=root/'backlog.json'
            backlog.write_text(json.dumps({'experiments':[old,current]}))
            path=root/'results/experiment-queue/state.json'
            path.parent.mkdir(parents=True)
            historical=dict(status='failed', pid=999, attempts=1, message='Keep the failure evidence')
            path.write_text(json.dumps({'tasks':{'old':historical}}))
            with patch.object(queue,'busy_jobs',return_value=[]):
                queue.run_worker(root,backlog,poll=.01,idle_seconds=0,once=True,only=['one'])
            state=queue.load(path)
            self.assertEqual(state['tasks']['old'],historical)
            self.assertEqual(state['tasks']['one']['status'],'complete')
            self.assertFalse((root/'old.json').exists())

    def test_scope_cannot_drop_a_dependency_or_name_missing_task(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            tasks=[self.make_task(root),self.make_task(root,'two',['one'])]
            with self.assertRaises(ValueError): queue.scoped_tasks(tasks,['two'])
            with self.assertRaises(ValueError): queue.scoped_tasks(tasks,['missing'])
            self.assertEqual(len(queue.scoped_tasks(tasks,['one','two'])),2)


if __name__ == '__main__':
    unittest.main()
