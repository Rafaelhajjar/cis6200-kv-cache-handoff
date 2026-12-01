"""Release gate fixtures never touch the project's actual protected corpus."""
import hashlib,json,sys
from pathlib import Path
import pytest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from baseline_quality_cost import common as c,final_test_gate as gate

@pytest.fixture
def frozen(tmp_path,monkeypatch):
    monkeypatch.setattr(c,'ROOT',tmp_path)
    from baseline_quality_cost import final_test_freeze
    monkeypatch.setattr(final_test_freeze,'validate_completion_graph',lambda value:{'actual_preopen_cost_rechecks':[]})
    def put(p,v):c.write(c.path(p),v);return c.ref(p)
    docs=[f'd{i:03d}' for i in range(128)]
    source='Synthetic source.';context_sha=hashlib.sha256(source.encode()).hexdigest()
    rows=[{'split':'test','example_id':f'q{i:03d}','document_id':docs[i%128],
        'context_text':source,'context_sha256':context_sha,'question':'Synthetic question?',
        'prefix_ids':[4,5],'suffix_ids':[6],'gold_ids':[7],'answer':'must not be copied'} for i in range(490)]
    protected=tmp_path/gate.SEALED;protected.parent.mkdir(parents=True)
    blob=''.join(json.dumps(r)+'\n' for r in rows).encode();protected.write_bytes(blob)
    sealed={'path':str(gate.SEALED),'sha256':hashlib.sha256(blob).hexdigest(),'bytes':len(blob),'documents':128,'examples':490}
    split=put(c.D/'data/SPLIT-MANIFEST.json',{'files':{'sealed_test':sealed}})
    guard=put(c.D/'data/TRAINER-GUARD.json',{'denied':{'paths':[str(gate.SEALED)],'document_ids':docs,
        'example_ids':[r['example_id'] for r in rows],'context_sha256':[context_sha]}})
    resource=put(c.C/'control/RESOURCES-V2.json',{'deadline_utc':'2099-01-01T00:00:00+00:00'})
    refs={}
    statuses={'screen_freeze':'firstseed_screen_frozen','replication_acceptance':'replication_complete',
        'cost_acceptance':'all_required_development_costs_complete','independent_acceptance':'accepted_for_one_shot_test'}
    for name in ('participants','screen_freeze','replication_acceptance','cost_acceptance','analysis_freeze','independent_acceptance'):
        refs[name]=put(c.C/f'fixtures/{name}.json',{'status':statuses.get(name,'frozen')})
    value={'status':'methods_replicas_and_analysis_frozen','training_finished':True,'replicas_finished':True,
        'development_costs_finished':True,'no_further_training_or_selection':True,'sealed_path':str(gate.SEALED),
        'expected_documents':128,'expected_questions':490,'sealed_sha256':hashlib.sha256(blob).hexdigest(),
        'sealed_bytes':len(blob),'split_manifest':split,
        'model_parameter_buffer_hashes':list(c.original.FROZEN_MODEL_STATE_HASHES),
        'deadline_utc':'2099-01-01T00:00:00+00:00','guard':guard,**refs}
    release=put(gate.RELEASE,value)
    return release['sha256'],protected,put

def test_closed_import_and_absent_release_refuse_without_read(tmp_path,monkeypatch):
    monkeypatch.setattr(c,'ROOT',tmp_path)
    with pytest.raises(ValueError,match='closed'):gate.extract('0'*64)
    assert not (tmp_path/gate.DEST).exists()

def test_frozen_fixture_extracts_source_only_once(frozen):
    digest,protected,put=frozen
    result=gate.extract(digest)
    assert result['questions']==490 and result['documents']==128
    inputs=[json.loads(line) for line in c.path(result['tokenized_source_questions']['path']).read_text().splitlines()]
    assert len(inputs)==490 and set(inputs[0])=={'example_id','document_id','context_text','question','prefix_ids','suffix_ids'}
    assert 'gold_ids' not in json.dumps(inputs) and 'must not be copied' not in json.dumps(inputs)
    protected.unlink()
    with pytest.raises(ValueError,match='already accepted'):gate.extract(digest)

def test_prior_access_and_changed_prerequisite_refuse_before_payload(frozen):
    digest,protected,put=frozen;protected.unlink()
    put(c.C/'control/TEST-ACCESS-RECEIPT.json',{'status':'fixture_prior_access'})
    with pytest.raises(ValueError,match='prior test access'):gate.extract(digest)
    c.path(c.C/'control/TEST-ACCESS-RECEIPT.json').unlink()
    put(c.C/'fixtures/cost_acceptance.json',{'status':'incomplete'})
    with pytest.raises(ValueError,match='prerequisite changed'):gate.extract(digest)

def test_active_job_blocks_before_payload(frozen):
    digest,protected,put=frozen;protected.unlink()
    put(c.C/'control/jobs/fixture.json',{'status':'running'})
    with pytest.raises(ValueError,match='model job is active'):gate.extract(digest)

def test_failed_open_leaves_reserved_access_and_no_retry(frozen):
    digest,protected,put=frozen;protected.unlink()
    with pytest.raises(FileNotFoundError):gate.extract(digest)
    assert c.load(c.C/'control/TEST-ACCESS-RECEIPT.json')['status']=='sealed_access_reserved_no_automatic_retry'
    with pytest.raises(ValueError,match='prior test access'):gate.extract(digest)

def test_shared_compute_lock_blocks_extraction(frozen):
    import fcntl
    digest,protected,put=frozen
    lock=c.path('results/handoff/.compute.lock');lock.parent.mkdir(parents=True,exist_ok=True)
    with lock.open('a') as stream:
        fcntl.flock(stream,fcntl.LOCK_EX|fcntl.LOCK_NB)
        with pytest.raises(BlockingIOError):gate.extract(digest)
    assert not c.path(c.C/'control/TEST-ACCESS-RECEIPT.json').exists()
