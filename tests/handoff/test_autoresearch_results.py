"""Analysis must expose incomplete evidence and preserve the comparison unit."""
import copy
import json
from pathlib import Path
import shutil
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
import autoresearch_results as results


def put(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value))


def put_lines(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r)+"\n" for r in rows))


@pytest.fixture
def setup(tmp_path):
    rows = []
    for split in ("train", "validation", "diagnostic"):
        for length in (256, 2048, 4096):
            rows.append(dict(example_id=f"{split}-{length}", document_id=split+"-doc", split=split,
                length_variant=length, answers=["12345678"], answerable=True,
                gold_ids=[7,results.EOS_ID]))
    root = tmp_path/"results/sprint"
    manifest = root/"data/synthetic.jsonl"
    put_lines(manifest, rows)
    return tmp_path, root, rows, manifest


def campaign(setup, name="lazy_mixed-v1", arm="lazy_mixed", terminal=True):
    project, root, rows, manifest = setup
    folder = root/"campaigns"/name
    identity = dict(arm=arm, tag="v1", config=dict(seed=12, synthetic_manifest=str(manifest),
        natural_manifest=str(manifest), training=dict(gradient_clip=1.,steps=2)),
        initial_sha256="checkpoint", manifest_sha256=results.sha(manifest), code={})
    put(folder/"identity.json", identity)
    schedule = [dict(step=i+1, example_id=r["example_id"],document_id=r["document_id"],
                     length_variant=r["length_variant"],gold_ids=r["gold_ids"])
                for i,r in enumerate(rows[:2])]
    put(folder/"executed-schedule.json", schedule)
    history = [dict(step=r["step"],example_id=r["example_id"],document_id=r["document_id"],
        length_variant=r["length_variant"],gold_tokens=2, ce=.2,first_ce=.4,eos_probability=.8,
        gradient_norm=2.,gradient_groups=dict(key=1.,value=1.,router=2**.5),train_seconds=.5)
        for r in schedule]
    put_lines(folder/"training.jsonl", history)
    if terminal:
        put(folder/"summary.json",dict(status="training_complete", step=2,models_unchanged=True,best=None))
    return folder, identity, schedule, history


def evaluation(folder, rows, split="validation", checkpoint="final", step=2, count=None,
               terminal=True, frozen=True, stage="evaluate"):
    selected = [r for r in rows if r["split"]==split]
    if count is not None:
        selected = selected[:count]
    out = folder/f"{stage}-{split}-{checkpoint}"
    for row in selected:
        record = dict(example_id=row["example_id"],document_id=row["document_id"],length_variant=row["length_variant"],
                      prediction="12345678",answers=row["answers"],token_ids=[7,results.EOS_ID],
                      terminated_with_eos=True,code_present=True,em=1.,f1=1.,
                      preparation_seconds=.1,timing=dict(query_first_token_seconds=.2,generation_seconds=.4))
        if stage=="controls":
            record = dict(example_id=row["example_id"],document_id=row["document_id"],length_variant=row["length_variant"],
                          conditions=[dict(record,method="native_A"),dict(record,method="native_B")])
        put(out/(row["example_id"]+".json"),record)
    summary = dict(status="evaluation_complete",count=len(selected),step=step,split=split,
                   checkpoint=checkpoint,elapsed_seconds=2.)
    if terminal:
        put(out/"summary.json",summary)
    if frozen:
        events,_=results.read_jsonl(folder/"events.jsonl")
        events.append(dict(stage="evaluation_complete",models_unchanged=True,**{k:v for k,v in summary.items() if k!="status"}))
        put_lines(folder/"events.jsonl",events)
    return out


def test_scorer_preserves_project_normalization_and_multiple_references():
    assert results.score("The blue, blue car.",["blue car"])==dict(em=0.,f1=.8)
    assert results.score("A CAR!",["different","car"])==dict(em=1.,f1=1.)
    assert results.score("",[""])==dict(em=1.,f1=1.)


def test_paired_document_bootstrap_does_not_overweight_many_questions():
    left=[dict(example_id=str(i),document_id="A" if i<4 else "B",f1=0.) for i in range(5)]
    right=[dict(r,f1=1. if r["document_id"]=="A" else 0.) for r in left]
    result=results.paired_bootstrap(left,right,"f1",draws=200,seed=8)
    assert result["delta"]==.5  # Question-weighted difference would be .8.
    assert result["paired_documents"]==2 and result["paired_examples"]==5
    assert result["ci95"]==[0.,1.]
    assert result==results.paired_bootstrap(left,right,"f1",draws=200,seed=8)


def test_bootstrap_partial_pairs_and_duplicate_ids_are_explicit():
    left=[dict(example_id="a",document_id="A",em=0.),dict(example_id="b",document_id="B",em=0.)]
    right=[dict(example_id="a",document_id="A",em=1.)]
    report=results.paired_bootstrap(left,right,"em",draws=5)
    assert report["left_only_examples"]==1 and report["delta"]==1.
    with pytest.raises(ValueError,match="Duplicate"):
        results.paired_bootstrap(left+[left[0]],right,"em")


def test_last_inflight_line_is_ignored_but_middle_corruption_is_rejected(tmp_path):
    path=tmp_path/"log.jsonl"
    path.write_text('{"step":1}\n{"step":')
    rows,warnings=results.read_jsonl(path)
    assert rows==[dict(step=1)] and warnings
    path.write_text('{"step":\n{"step":2}\n')
    with pytest.raises(ValueError,match="Malformed complete"):
        results.read_jsonl(path)


def test_planned_schedule_does_not_count_as_completed_training(setup):
    folder,identity,schedule,history=campaign(setup,terminal=False)
    put_lines(folder/"training.jsonl",history[:1])
    report=results.training_summary(folder,identity,setup[2])
    assert report["planned_schedule_rows"]==2 and report["logged_updates"]==1
    assert not report["verified_complete"]
    put(folder/"summary.json",dict(status="training_complete",step=2,models_unchanged=True))
    report=results.training_summary(folder,identity,setup[2])
    assert not report["verified_complete"] and report["errors"]


def test_training_checks_actual_schedule_alignment_and_clipping(setup):
    folder,identity,_,history=campaign(setup)
    report=results.training_summary(folder,identity,setup[2])
    assert report["verified_complete"] and report["clipping_fraction"]==1.
    assert report["estimated_global_clip_scale"]["median"]==.5
    assert report["router_squared_gradient_fraction"]["median"]==pytest.approx(.5)
    history[1]["document_id"]="another-document"
    put_lines(folder/"training.jsonl",history)
    assert not results.training_summary(folder,identity,setup[2])["verified_complete"]


def test_partial_prediction_directory_never_claims_completion(setup):
    folder,*_=campaign(setup)
    out=evaluation(folder,setup[2],count=2,terminal=False,frozen=False)
    report=results.evaluation_summary(out,setup[2],"validation","final","evaluate")
    assert report["expected_examples"]==3 and report["saved_examples"]==2 and report["missing_examples"]==1
    assert not report["predictions_complete"] and not report["verified_complete"]


def test_prediction_complete_requires_later_frozen_model_evidence(setup):
    folder,*_=campaign(setup)
    out=evaluation(folder,setup[2],frozen=False)
    report=results.evaluation_summary(out,setup[2],"validation","final","evaluate")
    assert report["predictions_complete"] and not report["verified_complete"]
    evaluation(folder,setup[2],frozen=True)
    assert results.evaluation_summary(out,setup[2],"validation","final","evaluate")["verified_complete"]


def test_score_corruption_and_answer_reference_change_are_rejected(setup):
    folder,*_=campaign(setup)
    out=evaluation(folder,setup[2])
    path=out/"validation-256.json"
    record=results.read_json(path)
    record["em"]=0.
    record["answers"]=["a different target"]
    put(path,record)
    report=results.evaluation_summary(out,setup[2],"validation","final","evaluate")
    assert not report["verified_complete"]
    assert any("scorer" in e for e in report["errors"]) and any("answers differ" in e for e in report["errors"])


def test_validation_and_diagnostic_and_checkpoint_labels_stay_separate(setup):
    a,*_=campaign(setup)
    b,*_=campaign(setup,"dense_mixed-v1","dense_mixed")
    evaluation(a,setup[2],split="validation",checkpoint="final")
    evaluation(a,setup[2],split="diagnostic",checkpoint="final")
    evaluation(b,setup[2],split="validation",checkpoint="best",step=1)
    report=results.analyze(setup[1],project=setup[0],draws=10)
    assert len(report["campaigns"])==2 and report["comparisons"]==[]
    evaluation(b,setup[2],split="validation",checkpoint="final",step=2)
    report=results.analyze(setup[1],project=setup[0],draws=10)
    assert len(report["comparisons"])==3
    assert all(r["split"]=="validation" and r["checkpoint_label"]=="final" for r in report["comparisons"])
    assert all(r["paired"]["delta"]==0. for r in report["comparisons"])


def test_native_controls_have_separate_recomputed_method_metrics(setup):
    folder,*_=campaign(setup)
    out=evaluation(folder,setup[2],stage="controls")
    report=results.evaluation_summary(out,setup[2],"validation","final","controls")
    assert report["verified_complete"]
    assert set(report["quality"])=={"native_A","native_B"}
    assert report["quality"]["native_B"]["4096"]["exact_answers"]==1


def test_decode_latency_uses_transitions_not_output_token_count():
    records=[dict(token_count=3,preparation_seconds=.1,timing=dict(query_first_token_seconds=.2,generation_seconds=.6)),
             dict(token_count=1,preparation_seconds=.3,timing=dict(query_first_token_seconds=.3,generation_seconds=.3))]
    report=results.latency_summary(records)
    assert report["timed_decode_transitions"]==2
    assert report["pooled_decode_seconds_per_transition"]==pytest.approx(.2)
    assert report["per_example_decode_seconds_per_transition"]["n"]==1


def test_manifest_hash_drift_quarantines_campaign_integrity(setup):
    campaign(setup)
    setup[3].write_text(setup[3].read_text()+"\n")
    report=results.analyze(setup[1],project=setup[0],draws=10)
    assert any("manifest differs" in e for e in report["campaigns"][0]["errors"])


def test_numerical_checkpoint_label_cannot_silently_use_another_step(setup):
    folder,*_=campaign(setup)
    out=evaluation(folder,setup[2],checkpoint="120",step=240)
    report=results.evaluation_summary(out,setup[2],"validation","120","evaluate")
    assert not report["verified_complete"]
    assert any("Numerical" in e for e in report["errors"])


def test_natural_schedule_parity_checks_question_not_just_document_and_answer():
    row=dict(step=1,document_id="same-doc",example_id="question1",length_variant="natural",gold_ids=[1,2])
    left=dict(_schedule=[row],_records=[row])
    right=dict(_schedule=[dict(row,example_id="question2")],_records=[dict(row,example_id="question2")])
    report=results.schedule_parity(left,right)
    assert not report["planned_document_gold_sequence_equal"]
    assert not report["actual_gold_sequence_equal_in_common_prefix"]


def test_valid_alternate_stop_preserves_original_gold_eos_flag(setup):
    folder,*_=campaign(setup)
    out=evaluation(folder,setup[2])
    for path in out.glob('validation-*.json'):
        record=results.read_json(path)
        record['token_ids']=[7,151643]
        record['terminated_with_eos']=False  # Exactly the frozen runner's flag.
        put(path,record)
    report=results.evaluation_summary(out,setup[2],'validation','final','evaluate')
    assert report['verified_complete']
    group=report['quality']['adapter']['4096']
    assert group['eos_answers']==0 and group['alternate_stop_answers']==1
    assert group['valid_termination_answers']==1 and group['cap_stop_answers']==0
    metrics=group['question_weighted']
    assert metrics['gold_eos_151645']==metrics['terminated_with_eos']==0.
    assert metrics['valid_termination']==1.


def test_cap_is_distinguished_from_a_valid_stop_on_the_last_allowed_token():
    capped=results.termination_metrics([7,8,9],max_new_tokens=3)
    alternate=results.termination_metrics([7,8,151643],max_new_tokens=3)
    gold=results.termination_metrics([7,8,151645],max_new_tokens=3)
    assert capped['cap_stop']==1. and capped['valid_termination']==0.
    assert alternate['cap_stop']==gold['cap_stop']==0.
    assert alternate['valid_termination']==gold['valid_termination']==1.
    assert alternate['gold_eos_151645']==0. and gold['gold_eos_151645']==1.


def test_early_nonstop_and_tokens_after_stop_are_rejected(setup):
    folder,*_=campaign(setup)
    out=evaluation(folder,setup[2])
    path=out/'validation-256.json'
    record=results.read_json(path)
    record.update(token_ids=[7,8],terminated_with_eos=False)
    put(path,record)
    report=results.evaluation_summary(out,setup[2],'validation','final','evaluate')
    assert not report['verified_complete']
    assert any('ends early' in e for e in report['errors'])
    record['token_ids']=[151643,8]
    put(path,record)
    report=results.evaluation_summary(out,setup[2],'validation','final','evaluate')
    assert any('Invalid generation' in e for e in report['errors'])


def test_stop_policy_is_read_from_pinned_configs_and_mismatch_rejected(tmp_path):
    base=tmp_path/'results/comparisons/20261104-initial-baselines-calibration6144/input-snapshot/models'
    for role in ['source','target']:
        put(base/role/'generation_config.json',dict(eos_token_id=[151645,151643]))
    policy=results.generation_stop_policy(tmp_path)
    assert policy['valid_generation_stop_ids']==[151643,151645]
    assert policy['models']['source']['generation_config_sha256']==policy['models']['target']['generation_config_sha256']
    put(base/'source/generation_config.json',dict(eos_token_id=151645))
    with pytest.raises(ValueError,match='policies differ'):
        results.generation_stop_policy(tmp_path)


def natural_fixture(tmp_path):
    root=tmp_path/'results/sprint'
    rows=[dict(example_id='train-q1',document_id='train-doc',split='train',length_variant='natural',
        answers=['12345678'],answerable=True,gold_ids=[7,results.EOS_ID],prefix_ids=[1,2],suffix_ids=[3])]
    for i,count in enumerate([5,2,5,5,5,4,3,5]):
        for q in range(count):
            rows.append(dict(example_id=f'doc{i}-q{q}',document_id=f'doc{i}',split='validation',length_variant='natural',
                answers=['12345678'],answerable=True,gold_ids=[7,results.EOS_ID],prefix_ids=[1,i+10],suffix_ids=[3,q+10],
                context_sha256=f'context{i}',question=f'Question {i}/{q}?'))
    manifest=root/'data/natural.jsonl';put_lines(manifest,rows)
    folder=root/'campaigns/lazy_natural-v1'
    hashes=dict(source='source-hash',target='target-hash')
    config=dict(seed=12,natural_manifest=str(manifest),synthetic_manifest=str(manifest),training={'steps':2},evaluation={'max_new_tokens':64})
    identity=dict(arm='lazy_natural',tag='v1',config=config,manifest_sha256=results.sha(manifest),initial_sha256='init',code={})
    put(folder/'identity.json',identity)
    put(folder/'environment.json',dict(frozen_model_hashes=list(hashes.values())))
    schedule=[dict(step=i+1,example_id=rows[0]['example_id'],document_id=rows[0]['document_id'],
                   length_variant='natural',gold_ids=rows[0]['gold_ids']) for i in range(2)]
    put(folder/'executed-schedule.json',schedule)
    put_lines(folder/'training.jsonl',[dict(r,gold_tokens=2) for r in schedule])
    put(folder/'summary.json',dict(status='training_complete',step=2,models_unchanged=True))
    for checkpoint,step in [('initial',0),('final',2)]:
        out=evaluation(folder,rows,checkpoint=checkpoint,step=step)
        for path in out.glob('doc*.json'):
            value=results.read_json(path)
            if checkpoint=='initial' or value['document_id']!='doc0':
                value.update(prediction='different',em=0.,f1=0.,code_present=False)
                put(path,value)
    panel=root/'control-panels/natural-validation-test'
    selected=[r for r in rows if r['split']=='validation']
    pi=dict(methods=['native_A','native_B','no_context_B'],manifest_sha256=results.sha(manifest),max_new_tokens=64,
            selected_examples=[r['example_id'] for r in selected],expected_model_parameter_hashes=hashes,code={})
    put(panel/'identity.json',pi)
    ph=results.hashlib.sha256(json.dumps(pi,sort_keys=True).encode()).hexdigest()
    for row in selected:
        conditions=[]
        for method in ['native_A','native_B','no_context_B']:
            correct=method=='native_B' or (method=='native_A' and row['document_id'] in ['doc0','doc1'])
            conditions.append(dict(method=method,prediction='12345678' if correct else 'different',answers=row['answers'],
                token_ids=[7,151643],em=float(correct),f1=float(correct),valid_termination=True,gold_eos_151645=False,cap_stop=False,
                prefix_token_count=0 if method=='no_context_B' else 2,cache_is_none=method=='no_context_B',
                question_only_suffix_ids=[30,31] if method=='no_context_B' else None))
        put(panel/'records'/(row['example_id']+'.json'),dict(identity_sha256=ph,example_id=row['example_id'],document_id=row['document_id'],conditions=conditions))
    frozen=dict(models_unchanged=True,before=hashes,after=hashes)
    put(panel/'frozen-verification.json',frozen)
    put(panel/'summary.json',dict(status='complete',identity_sha256=ph,questions=34,conditions=102,quality={}))
    put_lines(panel/'events.jsonl',[dict(stage='complete',questions=34,conditions=102)])
    return root,folder,panel,rows


def test_exact34_natural_panels_pair_against_native_noctx_and_initial(tmp_path):
    root,_,_,_=natural_fixture(tmp_path)
    report=results.analyze(root,project=tmp_path,draws=200)
    panel=report['natural_control_panels'][0]
    assert panel['verified_complete'] and panel['expected_questions']==34 and panel['expected_documents']==8
    assert panel['quality']['no_context_B']['question_weighted']['valid_termination']==1.
    assert panel['quality']['no_context_B']['question_weighted']['gold_eos_151645']==0.
    comparisons=[r for r in report['natural_baseline_comparisons'] if r['checkpoint_label']=='final']
    assert {r['baseline'] for r in comparisons}=={'native_A','native_B','no_context_B','initial_mapping'}
    for value in comparisons:
        assert value['comparison_ready'] and value['evidence_verified']
        assert value['paired_document_bootstrap']['paired_documents']==8
        assert value['paired_document_bootstrap']['paired_examples']==34
    noctx=next(r for r in comparisons if r['baseline']=='no_context_B')
    assert noctx['question_weighted']['delta']==pytest.approx(5/34)
    assert noctx['document_weighted']['delta']==pytest.approx(1/8)
    assert noctx['paired_document_bootstrap']['delta']==pytest.approx(1/8)


def test_missing_natural_control_question_prevents_intersection_ci(tmp_path):
    root,_,panel,_=natural_fixture(tmp_path)
    next((panel/'records').glob('*.json')).unlink()
    report=results.analyze(root,project=tmp_path,draws=10)
    assert not report['natural_control_panels'][0]['verified_complete']
    controls=[r for r in report['natural_baseline_comparisons'] if r['baseline']=='no_context_B']
    assert controls and all(not r['comparison_ready'] and r['paired_document_bootstrap'] is None for r in controls)
    assert all(r['coverage']['baseline_missing']==1 for r in controls)


def test_model_pair_mismatch_and_control_score_corruption_are_visible(tmp_path):
    root,folder,panel,_=natural_fixture(tmp_path)
    put(folder/'environment.json',dict(frozen_model_hashes=['other-source','target-hash']))
    path=next((panel/'records').glob('*.json'))
    value=results.read_json(path);value['conditions'][0]['f1']=.123;put(path,value)
    report=results.analyze(root,project=tmp_path,draws=10)
    assert not report['natural_control_panels'][0]['verified_complete']
    assert any('disagrees' in e for e in report['natural_control_panels'][0]['errors'])
    controls=[r for r in report['natural_baseline_comparisons'] if r['baseline']=='native_B']
    assert controls and all(not r['model_pair_matches'] and not r['evidence_verified'] for r in controls)


def test_validation_signature_allows_training_only_changes_but_rejects_question_changes():
    validation=dict(example_id='v',document_id='d',split='validation',answers=['x'],question='Q',prefix_ids=[1],suffix_ids=[2])
    train=dict(example_id='t',document_id='t',split='train',answers=['x'],question='T',prefix_ids=[3],suffix_ids=[4])
    assert results.validation_signature([validation,train])==results.validation_signature([validation,dict(train,question='more training')])
    assert results.validation_signature([validation])!=results.validation_signature([dict(validation,question='Changed evaluation')])


def second_natural_root(tmp_path, original_folder, rows, mutate=None):
    """Same campaign basename and validation IDs, genuinely different train data."""
    root=tmp_path/'results/expanded'
    newrows=copy.deepcopy(rows)
    for i in range(2):
        newrows.append(dict(newrows[0],example_id=f'extra-train{i}',document_id=f'extra-doc{i}'))
    if mutate is not None:
        mutate(newrows)
    manifest=root/'data/natural.jsonl';put_lines(manifest,newrows)
    folder=root/'campaigns'/original_folder.name
    shutil.copytree(original_folder,folder)
    identity=results.read_json(folder/'identity.json')
    identity['config']=dict(identity['config'],natural_manifest=str(manifest),training=dict(identity['config']['training'],learning_rate=.002))
    identity['manifest_sha256']=results.sha(manifest)
    put(folder/'identity.json',identity)
    return root,folder,newrows


def test_multiroot_preserves_colliding_names_recipes_and_shared_control_hashes(tmp_path):
    root,folder,panel,rows=natural_fixture(tmp_path)
    other,_,_=second_natural_root(tmp_path,folder,rows)
    # An explicit shared-control root must not discover extra unverified panels.
    put(other/'control-panels/natural-validation-unrelated/identity.json',{})
    report=results.analyze(root,project=tmp_path,draws=50,additional_roots=[other],control_root=root)
    assert report['schema']==4 and report['campaign_count']==2
    assert len({r['campaign_id'] for r in report['campaigns']})==2
    assert len({r['name'] for r in report['campaigns']})==1
    assert len(report['natural_control_panels'])==1
    assert report['natural_control_panels'][0]['source_hashes']['identity.json']==results.sha(panel/'identity.json')
    pair=next(r for r in report['comparisons'] if r['checkpoint_label']=='final')
    assert pair['left']!=pair['right'] and pair['cross_root']
    assert pair['comparison_ready'] and pair['paired']['paired_examples']==34 and pair['paired']['paired_documents']==8
    assert pair['same_validation_signature'] and not pair['same_training_manifest']
    assert not pair['training_config_equal'] and not pair['architecture_only_comparison']
    assert {'manifest_sha256','config.training','config.natural_manifest'}<=pair['recipe_differences'].keys()
    assert {r['training_data']['questions'] for r in report['campaigns']}=={1,3}
    controls=[r for r in report['natural_baseline_comparisons'] if r['baseline']=='no_context_B' and r['checkpoint_label']=='final']
    assert len(controls)==2 and all(r['comparison_ready'] and r['evidence_verified'] for r in controls)
    assert len({r['campaign'] for r in controls})==2
    assert all(r['baseline_source_hashes'] and r['baseline_panel_root']==str(root) for r in controls)


@pytest.mark.parametrize('field,value',[('question','Same ID but changed question'),('context_sha256','changed-context'),
                                        ('prefix_ids',[999]),('suffix_ids',[888]),('answers',['changed answer']),('document_id','another-document')])
def test_multiroot_reused_ids_never_override_signature_mismatch(tmp_path,field,value):
    root,folder,_,rows=natural_fixture(tmp_path)
    def mutate(newrows):
        next(r for r in newrows if r['split']=='validation')[field]=value
    other,_,_=second_natural_root(tmp_path,folder,rows,mutate)
    report=results.analyze(root,project=tmp_path,draws=10,additional_roots=[other],control_root=root)
    pairs=[r for r in report['comparisons'] if r['cross_root']]
    assert pairs and all(not r['same_validation_signature'] and not r['comparison_ready'] and r['paired'] is None for r in pairs)
    assert all(any('signatures differ' in e for e in r['errors']) for r in pairs)
    controls=[r for r in report['natural_baseline_comparisons'] if r.get('campaign_root')==str(other) and r['baseline']=='native_B']
    assert controls and all(not r['same_validation_signature'] and not r['evidence_verified'] and r['paired_document_bootstrap'] is None for r in controls)


def test_multiroot_partial34_predictions_receive_no_intersection_ci(tmp_path):
    root,folder,_,rows=natural_fixture(tmp_path)
    other,second,_=second_natural_root(tmp_path,folder,rows)
    next((second/'evaluate-validation-final').glob('doc*.json')).unlink()
    report=results.analyze(root,project=tmp_path,draws=10,additional_roots=[other],control_root=root)
    pair=next(r for r in report['comparisons'] if r['checkpoint_label']=='final')
    assert not pair['comparison_ready'] and pair['paired'] is None
    assert pair['coverage']['expected_questions']==34 and pair['coverage']['candidate_missing']==1
    assert pair['question_weighted'] is None and pair['document_weighted'] is None
    controls=[r for r in report['natural_baseline_comparisons'] if r.get('campaign_root')==str(other) and r['checkpoint_label']=='final']
    assert controls and all(not r['comparison_ready'] and r['paired_document_bootstrap'] is None for r in controls)


def test_multiroot_model_pair_mismatch_blocks_paired_inference(tmp_path):
    root,folder,_,rows=natural_fixture(tmp_path)
    other,second,_=second_natural_root(tmp_path,folder,rows)
    put(second/'environment.json',dict(frozen_model_hashes=['different-A','target-hash']))
    report=results.analyze(root,project=tmp_path,draws=10,additional_roots=[other],control_root=root)
    assert report['comparisons'] and all(not r['same_frozen_model_pair'] and r['paired'] is None for r in report['comparisons'])
    assert all(not r['both_verified_complete'] and not r['comparison_ready'] for r in report['comparisons'])


def test_crossroot_only_pairs_validation_not_training(tmp_path):
    root,folder,_,rows=natural_fixture(tmp_path)
    other,second,newrows=second_natural_root(tmp_path,folder,rows)
    evaluation(folder,rows,split='train')
    evaluation(second,newrows,split='train')
    report=results.analyze(root,project=tmp_path,draws=10,additional_roots=[other],control_root=root)
    assert any(e['split']=='train' for c in report['campaigns'] for e in c['evaluations'])
    assert report['comparisons'] and all(r['split']=='validation' and r['cross_root'] for r in report['comparisons'])


def test_multiroot_refuses_repeated_roots_and_canonical_aliases(tmp_path):
    root,_,_,_=natural_fixture(tmp_path)
    with pytest.raises(ValueError,match='Duplicate campaign roots'):
        results.analyze(root,project=tmp_path,additional_roots=[root/'../sprint'])


def test_multiroot_finalholdout_directories_are_not_discovered_or_read(tmp_path,monkeypatch):
    root,folder,_,rows=natural_fixture(tmp_path)
    other,second,_=second_natural_root(tmp_path,folder,rows)
    protected=second/'evaluate-finalholdout-final/SECRET.json'
    protected.parent.mkdir();protected.write_text('Protected sentinel: invalid JSON must never be read')
    put(other/'control-panels/finalholdout-natural/identity.json',{'protected':'not a validation panel'})
    original=results.read_json
    def guarded(path,*args,**kwargs):
        assert not any('finalholdout' in part for part in Path(path).relative_to(tmp_path).parts)
        return original(path,*args,**kwargs)
    monkeypatch.setattr(results,'read_json',guarded)
    report=results.analyze(root,project=tmp_path,draws=10,additional_roots=[other],control_root=root)
    assert all(e['split']=='validation' for c in report['campaigns'] for e in c['evaluations'])
    assert all(r['comparison_ready'] for r in report['comparisons'])
    assert all(r['coverage']['expected_questions']==34 for r in report['comparisons'])


def test_extra_holdout_prediction_in_validation_is_rejected_not_paired(tmp_path):
    root,folder,_,rows=natural_fixture(tmp_path)
    other,second,_=second_natural_root(tmp_path,folder,rows)
    put(second/'evaluate-validation-final/extra.json',dict(example_id='held-out-example',prediction='DO NOT SCORE'))
    report=results.analyze(root,project=tmp_path,draws=10,additional_roots=[other],control_root=root)
    pair=next(r for r in report['comparisons'] if r['checkpoint_label']=='final')
    assert not pair['comparison_ready'] and pair['paired'] is None
    secondreport=next(c for c in report['campaigns'] if c['root']==str(other))
    assert any('Unknown evaluation example' in e for v in secondreport['evaluations'] for e in v['errors'])
    assert all(v['saved_examples']==34 for v in secondreport['evaluations'])


def test_unapproved_smaller_natural_cohort_never_receives_ci(tmp_path):
    root,folder,_,rows=natural_fixture(tmp_path)
    def mutate(newrows):
        newrows.pop(next(i for i,r in enumerate(newrows) if r['split']=='validation'))
    other,_,_=second_natural_root(tmp_path,folder,rows,mutate)
    report=results.analyze(root,project=tmp_path,draws=10,additional_roots=[other],control_root=root)
    candidate=next(c for c in report['campaigns'] if c['root']==str(other))
    assert any('exactly 34 questions in 8 documents' in e for e in candidate['errors'])
    assert all(r['paired'] is None for r in report['comparisons'])


def test_cli_repeated_additional_root_and_explicit_control_root(tmp_path,monkeypatch,capsys):
    root,folder,_,rows=natural_fixture(tmp_path)
    other,_,_=second_natural_root(tmp_path,folder,rows)
    absent=tmp_path/'not-yet-created';output=tmp_path/'own-report.json'
    monkeypatch.setattr(results,'PROJECT',tmp_path)
    monkeypatch.setattr(sys,'argv',['autoresearch_results.py','--root',str(root),'--additional-root',str(other),
        '--additional-root',str(absent),'--control-root',str(root),'--output',str(output),'--draws','10'])
    results.main()
    report=results.read_json(output)
    assert len(report['roots'])==3 and report['roots'][-1]['exists'] is False
    assert report['control_roots']==[dict(path=str(root),exists=True)]
    assert report['campaign_count']==2 and report['schema']==4
    assert json.loads(capsys.readouterr().out)['campaigns']==2


def test_initial_only_probe_is_verified_without_any_training_summary(tmp_path):
    root,folder,_,_=natural_fixture(tmp_path)
    shutil.rmtree(folder/'evaluate-validation-final')
    for name in ['summary.json','training.jsonl','executed-schedule.json']:
        (folder/name).unlink()
    report=results.analyze(root,project=tmp_path,draws=10)
    campaign=report['campaigns'][0]
    assert not campaign['training']['verified_complete'] and campaign['training']['logged_updates']==0
    controls=report['natural_baseline_comparisons']
    assert len(controls)==3
    assert all(r['checkpoint_label']=='initial' and r['checkpoint_step']==0 for r in controls)
    assert all(r['comparison_ready'] and r['evidence_verified'] and r['checkpoint_evidence']['verified'] for r in controls)
    assert all(not r['checkpoint_evidence']['requires_training'] for r in controls)


@pytest.mark.parametrize('failure',['no_training','wrong_declared_steps','uncovered_step','best_without_selection'])
def test_final_best_probes_require_actual_declared_checkpoint_evidence(tmp_path,failure):
    root,folder,_,rows=natural_fixture(tmp_path)
    if failure=='no_training':
        (folder/'summary.json').unlink()
    elif failure=='wrong_declared_steps':
        identity=results.read_json(folder/'identity.json');identity['config']['training']['steps']=720;put(folder/'identity.json',identity)
    elif failure=='uncovered_step':
        evaluation(folder,rows,checkpoint='final',step=720)
    else:
        evaluation(folder,rows,checkpoint='best',step=1)
    report=results.analyze(root,project=tmp_path,draws=10)
    label='best' if failure=='best_without_selection' else 'final'
    comparisons=[r for r in report['natural_baseline_comparisons'] if r['checkpoint_label']==label]
    assert comparisons and all(not r['comparison_ready'] and not r['evidence_verified'] and r['paired_document_bootstrap'] is None for r in comparisons)
    assert all(not r['checkpoint_evidence']['verified'] for r in comparisons)
    initial=[r for r in report['natural_baseline_comparisons'] if r['checkpoint_label']=='initial']
    assert initial and all(r['evidence_verified'] for r in initial)
