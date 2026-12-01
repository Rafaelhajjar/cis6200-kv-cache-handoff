"""Synthetic final scoring checks; no real model, source or protected bytes."""
import copy,json,sys
from pathlib import Path
import pytest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from baseline_quality_cost import common as c,final_test_scoring as f
import lazy_accuracy_selection as score

@pytest.fixture
def fake_study(tmp_path,monkeypatch):
    monkeypatch.setattr(c,'ROOT',tmp_path)
    def put(path,value):
        c.write(c.path(path),value);return c.ref(path)
    source=c.C/'test-eval/source-only.json'
    cases=[{'case_id':f'q{i:03d}','document_id':f'd{i%128:03d}','source':'The fact is green.','question':'What is the fact?'} for i in range(490)]
    source_ref=put(source,{'schema_version':1,'split':'test','cases':cases})
    rubric={'schema_version':1,'source_sha256':source_ref['sha256'],'frozen_before_candidates':True,
        'frozen_at':'2026-01-01T00:00:00+00:00','author_id':'author','audit':{'accepted':True,'reviewer_id':'auditor'},
        'eligible_case_ids':[r['case_id'] for r in cases],'exclusions':[],
        'cases':[{'case_id':r['case_id'],'requirements':[{'requirement_id':'r1','text':'It is green.','evidence_quotes':['The fact is green.']}]} for r in cases]}
    req_path=c.C/'test-eval/REQUIREMENTS.json';req_ref=put(req_path,rubric)
    specs=[{'id':'lazy_kd@720','method':'lazy_kd'},{'id':'native_B@0','method':'native_B'}]
    participants=put(c.C/'control/PARTICIPANTS.json',{'participants':specs})
    release=put(c.C/'control/FINAL-TEST-RELEASE.json',{'participants':participants})
    rubric_freeze=put(c.C/'test-eval/RUBRIC-FREEZE.json',{'status':'fixture'})
    manifests={}
    for j,spec in enumerate(specs):
        records=[{'case_id':r['case_id'],'answer':'blue' if j==1 and i==0 else 'green','token_ids':[4,151645]} for i,r in enumerate(cases)]
        value={'split':'test','participant':spec,'source_only':source_ref,'requirements':req_ref,'test_release':release,
            'rubric_freeze':rubric_freeze,'records':records}
        ref=put(c.C/f'jobs/fixture{j}/v1/test-generation.json',value);manifests[ref['path']]=(value,{'fixture_proof':j})
    monkeypatch.setattr(f,'accepted_generation',lambda ref:copy.deepcopy(manifests[ref['path']]))
    return {'put':put,'source':source_ref,'requirements':req_ref,'rubric':rubric,'manifests':list(manifests),'manifest_map':manifests,'root':tmp_path}

def test_source_rubric_requires_independent_literal_complete_partition(fake_study):
    x=fake_study
    assert len(f.validate_requirements(x['source'],x['requirements'])[2])==490
    bad=copy.deepcopy(x['rubric']);bad['audit']['reviewer_id']='author'
    ref=x['put'](c.C/'test-eval/bad-author.json',bad)
    with pytest.raises(ValueError,match='independently'):f.validate_requirements(x['source'],ref)
    bad=copy.deepcopy(x['rubric']);bad['cases'][0]['requirements'][0]['evidence_quotes']=['invented evidence']
    ref=x['put'](c.C/'test-eval/bad-quote.json',bad)
    with pytest.raises(ValueError,match='literal source'):f.validate_requirements(x['source'],ref)
    bad=copy.deepcopy(x['rubric']);bad['eligible_case_ids'].pop()
    ref=x['put'](c.C/'test-eval/bad-partition.json',bad)
    with pytest.raises(ValueError,match='partition'):f.validate_requirements(x['source'],ref)

def graded_packet(x,out):
    result=f.pack(x['manifests'],out);packet=score.read_sealed(c.path(result['packet']['path']));grades=[]
    assert result['unique_candidates']==491
    for label in ('a','b'):
        records=[]
        for candidate in packet['candidates']:
            good=candidate['answer']=='green'
            records.append({k:candidate[k] for k in ('candidate_id','case_id','source_sha256','requirements_sha256','candidate_sha256')}|
                {'assessable':True,'complete':good,'supported':good,'missing_requirement_ids':[] if good else ['r1'],
                 'wrong_or_unsupported_claims':[] if good else ['The answer says blue; the source says green.'],
                 'evidence_quotes':['The fact is green.'],'uncertainty_reason':''})
        raw={'schema_version':1,'reviewer_id':label,'packet_sha256':result['packet']['sha256'],
            'source_sha256':packet['source_sha256'],'requirements_sha256':packet['requirements_sha256'],'records':records}
        path=out+f'/grades-{label}.json';x['put'](path,raw);sealed=out+f'/grades-{label}.sealed.json'
        score.seal_gradebook(result['packet']['path'],path,sealed,x['root']);grades.append(sealed)
    return result,grades

def test_dedup_and_equal_document_not_equal_question_weight(fake_study):
    x=fake_study;out=str(c.C/'test-scoring/fixture');result,grades=graded_packet(x,out)
    f.analyse(result['join']['path'],grades,out+'/ANALYSIS.json')
    value=score.read_sealed(c.path(out+'/ANALYSIS.json'));rows={s['checkpoint_key']:s for s in value['summaries']}
    assert rows['lazy_kd@720']['metric_fraction']==1
    assert rows['native_B@0']['metric_fraction']==127.75/128
    assert rows['native_B@0']['question_numerator']==489
    assert value['contrasts'][0]['paired_document_mean_difference']==-.25/128
    view=c.load(out+'/anonymous-a.json')
    assert 'generations' not in view and 'crosswalk' not in view and len(view['aliases'])==491

def test_packet_sha_mutation_is_rejected(fake_study):
    x=fake_study;out=str(c.C/'test-scoring/mutation');result,grades=graded_packet(x,out)
    packet=score.read_sealed(c.path(result['packet']['path']));packet['protocol']='changed'
    c.write(c.path(result['packet']['path']),score.sealed(packet))
    with pytest.raises(ValueError,match='reference changed'):f.analyse(result['join']['path'],grades,out+'/ANALYSIS.json')

def test_family_mean_keeps_all_three_seeds_not_best(fake_study):
    x=fake_study;mapping=x['manifest_map'];template=copy.deepcopy(next(iter(mapping.values()))[0]);specs=[]
    for number,seed in enumerate((62002911,62003012,62003013)):
        key=f'kv_lingo-s{seed}-a@960';spec={'id':key,'method':'kv_lingo','seed':seed};specs.append(spec)
        value=copy.deepcopy(template);value['participant']=spec
        if number==2:value['records'][0]['answer']='blue'
        ref=x['put'](c.C/f'jobs/seed{seed}/v1/test-generation.json',value)
        mapping[ref['path']]=(value,{'fixture_proof':seed});x['manifests'].append(ref['path'])
    specs += [row[0]['participant'] for row in list(mapping.values())[:2]]
    participants=x['put'](c.C/'control/PARTICIPANTS.json',{'participants':specs})
    release=x['put'](c.C/'control/FINAL-TEST-RELEASE.json',{'participants':participants})
    for value,proof in mapping.values():value['test_release']=release
    x['put'](c.C/'selections/kv_lingo.json',{'cumulative_step':960})
    out=str(c.C/'test-scoring/seeds');result,grades=graded_packet(x,out)
    f.analyse(result['join']['path'],grades,out+'/ANALYSIS.json')
    value=score.read_sealed(c.path(out+'/ANALYSIS.json'));family=value['family_seed_summaries'][0]
    assert family['trained_seeds']==3 and len(family['checkpoint_keys'])==3
    assert family['mean_QA_fraction']==pytest.approx((2+127.75/128)/3)
    assert family['minimum_QA_fraction']==127.75/128 and family['maximum_QA_fraction']==1
    contrast=next(r for r in value['contrasts'] if r['kind']=='primary_frozen_family_seed_mean')
    assert contrast['paired_document_mean_difference']==pytest.approx(-.25/128/3)

