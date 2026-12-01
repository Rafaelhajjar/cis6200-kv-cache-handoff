"""CPU-only deployment protocol tests; no torch, weights or device execution."""
import ast
import fcntl
import importlib.util
import json
from pathlib import Path
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

ROOT=Path(__file__).resolve().parents[2]
SPEC=importlib.util.spec_from_file_location('reader_benchmark_cpu',ROOT/'scripts/benchmark_autoresearch_readers.py')
m=importlib.util.module_from_spec(SPEC);SPEC.loader.exec_module(m)


class ProtocolTests(unittest.TestCase):
    def test_import_and_cli_preparation_never_import_framework_or_read_pt(self):
        result=subprocess.run([sys.executable,str(ROOT/'scripts/benchmark_autoresearch_readers.py'),
            '--variant','direct_metal_all_t','--config','configs/handoff/autoresearch-qa-20261128.json',
            '--tag','v1','--checkpoint','final','--run-tag','cpu-readiness-test'],capture_output=True,text=True,check=True)
        value=json.loads(result.stdout);self.assertFalse(value['torch_imported']);self.assertEqual((value['questions'],value['documents']),(34,8))
        self.assertFalse((ROOT/value['output']).exists())

    def test_full_free_coverage_rejects_duplicate_partial_or_foreign_questions(self):
        m.validate_coverage([dict(example_id='a'),dict(example_id='b')],['a','b'])
        for values in ([dict(example_id='a')],[dict(example_id='a'),dict(example_id='a')],[dict(example_id='a'),dict(example_id='foreign')]):
            with self.assertRaises(RuntimeError):m.validate_coverage(values,['a','b'])
        m.validate_coverage([dict(example_id=x,repetition=r) for x in ['a','b'] for r in range(2)],['a','b'],2)
        with self.assertRaises(RuntimeError):m.validate_coverage([dict(example_id='a',repetition=0),dict(example_id='a',repetition=0)],['a'],2)

    def test_primary_join_requires_tokens_text_and_recomputed_score(self):
        row=dict(example_id='a',answers=['the answer']);saved=dict(token_ids=[7,151643],prediction='Answer!',em=1.,f1=1.)
        v=m.check_free(row,'Answer!',[7,151643],saved);self.assertTrue(v['valid_termination']);self.assertFalse(v['gold_eos_151645'])
        for text,tokens,reference in [('answer',[7,151643],saved),('Answer!',[8,151643],saved),('Answer!',[7,151643],dict(saved,f1=.5))]:
            with self.assertRaises(RuntimeError):m.check_free(row,text,tokens,reference)

    def test_cap_stop_distinct_from_both_valid_eos(self):
        for last in [151643,151645,9]:
            tokens=[1]*63+[last];r=dict(example_id='a',answers=['x']);saved=dict(token_ids=tokens,prediction='x',em=1.,f1=1.)
            v=m.check_free(r,'x',tokens,saved);self.assertEqual(v['cap_stop'],last==9)

    def test_actual_tail_trace_checks_prefix_suffix_and_unconsumed_final_token(self):
        v=m.check_tail([105,106,107],100,5,3);self.assertEqual(v['consumed_suffix_and_output_tokens'],7)
        for trace in ([105,106],[105,107,108],[5,6,7]):
            with self.assertRaises(RuntimeError):m.check_tail(trace,100,5,3)

    def test_matched_gold_cost_excludes_unneeded_A_and_counts_transitions(self):
        v=m.cost_fields(2.,3.,11.,5,7.);self.assertEqual(v['decode_transition_seconds'],2.);self.assertEqual(v['answer_seconds_from_existing_A_cache'],13.);self.assertEqual(v['end_to_end_seconds_including_A_prefill'],20.)
        native=m.cost_fields(2.,3.,3.,1,None);self.assertIsNone(native['decode_transition_seconds']);self.assertEqual(native['end_to_end_seconds_including_A_prefill'],5.)
        with self.assertRaises(RuntimeError):m.cost_fields(1,5,4,2,None)

    def test_native_prefill_label_separate_from_dense_materialization_and_all_components_charged(self):
        native=m.preparation_fields(0.,0.,0.,4.)
        self.assertEqual(native['native_B_prefill_seconds'],4.);self.assertEqual(native['materialization_seconds'],0.)
        self.assertEqual(native['preparation_seconds'],4.)
        dense=m.preparation_fields(0.,0.,5.,0.);self.assertEqual(dense['preparation_seconds'],5.)
        packed=m.preparation_fields(2.,3.,0.,0.);self.assertEqual(packed['preparation_seconds'],5.)
        self.assertEqual(m.cost_fields(native['preparation_seconds'],1.,2.,2,None)['end_to_end_seconds_including_A_prefill'],6.)
        with self.assertRaises(RuntimeError):m.preparation_fields(0.,float('nan'),0.,0.)

    def test_unique_storage_routes_pack_and_scratch_are_separate(self):
        v=m.memory_fields(100,140,140,10,30,50,900)
        self.assertEqual(v['incremental_prefix_bytes_if_A_retained'],40);self.assertEqual(v['total_deployable_cache_bytes'],190)
        self.assertEqual(v['reader_persistent_scratch_bytes_separate'],900);self.assertIsNone(v['allocator_peak_bytes'])
        with self.assertRaises(RuntimeError):m.memory_fields(100,140,241,10,30,50,900)

    def test_direct_requires_allT_shader_and_zero_pack_and_zero_clones(self):
        args=('direct_metal_all_t',dict(metal_calls=84,multi_token_metal_calls=28),dict(all=84,multi=28,single=56),3,8)
        m.validate_reader_counts(*args,memory=dict(fallback_packed_cache_logical_bytes=0,source_or_query_contiguous_copy_bytes=0))
        for kw in [dict(pack_calls=1),dict(memory=dict(fallback_packed_cache_logical_bytes=1)),dict(memory=dict(source_or_query_contiguous_copy_bytes=4))]:
            with self.assertRaises(RuntimeError):m.validate_reader_counts(*args,**kw)
        with self.assertRaises(RuntimeError):m.validate_reader_counts('direct_metal_all_t',dict(metal_calls=56,multi_token_metal_calls=0),args[2],3,8)

    def test_packed_requires_T1_metal_suffix_fallback_and_actual_prepack(self):
        stats=dict(metal_calls=56,fallback_query_shape=28);calls=dict(all=84,single=56,multi=28)
        m.validate_reader_counts('packed_metal_t1',stats,calls,3,8,pack_calls=84)
        with self.assertRaises(RuntimeError):m.validate_reader_counts('packed_metal_t1',stats,calls,3,8,pack_calls=0)
        with self.assertRaises(RuntimeError):m.validate_reader_counts('packed_metal_t1',dict(stats,fallback_layout=1),calls,3,8,pack_calls=84)
        with self.assertRaises(RuntimeError):m.validate_reader_counts('packed_metal_t1',dict(stats,shader_compiles=1),calls,3,8,pack_calls=84)

    def test_prior_gate_accepts_json_summary_and_jsonl_stage_and_retains_idle_lock(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d).resolve();(root/'results/handoff').mkdir(parents=True);lockpath=root/'results/handoff/.compute.lock';lockpath.touch()
            (root/'qa.json').write_text('{"status":"complete"}')
            (root/'best.jsonl').write_text('{"stage":"running"}\n{"stage":"natural64_best_decision_ready"}\n')
            args=SimpleNamespace(prior_pid=[444,445],prior_log=['qa.json','best.jsonl'],prior_terminal=['complete','natural64_best_decision_ready'])
            with patch.object(m,'ROOT',root),patch.object(m.subprocess,'run',return_value=SimpleNamespace(returncode=1)):
                held,proof=m.prior_gate(args)
                try:
                    self.assertEqual([x['terminal_field'] for x in proof],['status','stage'])
                    with lockpath.open('r+') as other:
                        with self.assertRaises(BlockingIOError):fcntl.flock(other,fcntl.LOCK_EX|fcntl.LOCK_NB)
                finally:held.close()

    def test_live_prior_or_missing_terminal_fails_before_lock_or_model_import(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d).resolve();(root/'qa.json').write_text('{"status":"running"}')
            args=SimpleNamespace(prior_pid=[444],prior_log=['qa.json'],prior_terminal=['complete'])
            with patch.object(m,'ROOT',root),patch.object(m.subprocess,'run',return_value=SimpleNamespace(returncode=0)):
                with self.assertRaisesRegex(RuntimeError,'live'):m.prior_gate(args)
            with patch.object(m,'ROOT',root),patch.object(m.subprocess,'run',return_value=SimpleNamespace(returncode=1)):
                with self.assertRaisesRegex(RuntimeError,'terminal'):m.prior_gate(args)

    def test_existing_output_and_holdout_paths_fail_closed(self):
        with tempfile.TemporaryDirectory() as d:
            target=Path(d)/'old.json';m.write(target,dict(status='complete'))
            with self.assertRaises(RuntimeError):m.write(target,dict(status='replacement'))
        for name in ['../escape','results/finalholdout.json','results/heldout.json']:
            with self.assertRaises(RuntimeError):m.path(name)

    def test_runtime_proof_required_for_metal_but_not_dense(self):
        with self.assertRaises(RuntimeError):m.runtime_proof(SimpleNamespace(variant='direct_metal_all_t',runtime_proof=None))
        self.assertEqual(m.runtime_proof(SimpleNamespace(variant='dense_materialized'))[0]['status'],'not_applicable_to_ordinary_dense')

    def test_independent_acceptance_pins_checker_output_all_raw_phases_core_and_checkpoint(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d).resolve();(root/'reports/check').mkdir(parents=True)
            checker=root/'reports/check/verify.py';checker.write_text('# independent raw CPU verifier\n')
            report=root/'reports/check/result.json'
            raw={'phase/random.json':'randomhash','phase/qa2.json':'qa2hash','phase/full34.json':'allhash'};core={'scripts/core.py':'corehash'}
            accepted=dict(status='all34_reference_and_candidate_outputs_exactly_join_saved_primary',questions=34,documents=8,
                final_holdout_used=False,checkpoint_sha256='checkpoint',source_sha256=raw|core)
            report.write_text(json.dumps(accepted))
            proof=dict(checker_path=str(checker.relative_to(root)),checker_sha256=m.sha(checker),report_path=str(report.relative_to(root)),
                report_sha256=m.sha(report),expected_status=accepted['status'])
            with patch.object(m,'ROOT',root):
                self.assertEqual(len(m.independent_proof(proof,'checkpoint',raw,core)),2)
                for changed in [dict(accepted,checkpoint_sha256='other'),dict(accepted,final_holdout_used=True),
                    dict(accepted,questions=33),dict(accepted,source_sha256=core),dict(accepted,status='complete')]:
                    report.write_text(json.dumps(changed));updated=dict(proof,report_sha256=m.sha(report))
                    with self.assertRaises(RuntimeError):m.independent_proof(updated,'checkpoint',raw,core)
                report.write_text(json.dumps(accepted));checker.write_text('# changed verifier\n')
                with self.assertRaisesRegex(RuntimeError,'bytes changed'):m.independent_proof(proof,'checkpoint',raw,core)

    def test_source_execution_order_and_frozen_helper_reuse(self):
        source=(ROOT/'scripts/benchmark_autoresearch_readers.py').read_text();tree=ast.parse(source)
        functions={n.name:n for n in tree.body if isinstance(n,ast.FunctionDef)}
        top=[n for n in tree.body if isinstance(n,(ast.Import,ast.ImportFrom))]
        self.assertFalse(any('torch' in ast.unparse(n) or 'transformers' in ast.unparse(n) for n in top))
        main=ast.unparse(functions['main']);self.assertLess(main.index('prior_gate(args)'),main.index('runtime_proof(args)'));self.assertLess(main.index('prior_gate(args)'),main.index('execute(args,'))
        execute=ast.unparse(functions['execute']);self.assertLess(execute.index("'FREE-PARITY-COMPLETE.json'"),execute.index('measured = []'))
        self.assertIn('from autoresearch_fixed_replay import replay_native, replay_bridge, modelled_amortization',execute)
        self.assertIn('inner.reference.pack = counted_pack',execute);self.assertIn('inner.clear()',execute)
        self.assertNotIn('torch.mps.empty_cache',execute)


if __name__=='__main__':unittest.main()
