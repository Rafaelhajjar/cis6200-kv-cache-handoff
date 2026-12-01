"""Cost weighting, invalid retries and complete standalone coverage are gates."""
from pathlib import Path
from fractions import Fraction
import sys,pytest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from baseline_quality_cost import common as c
from baseline_quality_cost.cost_summary import document_metrics,environment_validity,standalone_B

def memory():return {'state_unique_storage_bytes':100,'adapter_unique_storage_bytes':0,
    'active_receiver_weight_unique_storage_bytes':1000,'mps_current_allocated_bytes':1100,
    'mps_driver_allocated_bytes':1200,'idle_shared_lazy_workspace_present_in_process':False}

def test_question_equal_decode_weighting_is_not_token_weighting():
    item={'records':[{'decode_seconds':1.,'subsequent_token_transitions':1,'switch_to_first_token_seconds':.1,'output_tokens':2},
                     {'decode_seconds':2.,'subsequent_token_transitions':9,'switch_to_first_token_seconds':.1,'output_tokens':10}],
          'memory_snapshot_after_last_question':memory(),'document_workload_seconds':3.2,
          'isolated_source_preparation_seconds':None,'isolated_handoff_preparation_seconds':None}
    result=document_metrics(item)
    assert result['decode_seconds_per_transition']==float(Fraction(11,18))
    assert result['token_weighted_decode_seconds_per_transition']==.3

def policy():return {'invalidity':{'critical_pressure_level_at_least':4,'swap_growth_bytes':256*1024**2,'disk_reserve_bytes':4*c.GIB}}

def trace_record():
    before={'memory_pressure_level':1,'swap_used_bytes':0,'internal_free_bytes':8*c.GIB}
    after={**before}
    return {'environment_before':before,'environment_after':after,'environment_trace':[before,after],
            'environment_trace_errors':[],'valid_environment':True,'invalid_reasons':[]}

def test_retry_flag_cannot_hide_or_invent_pressure_incident():
    record=trace_record();assert environment_validity(record,policy())
    record['valid_environment']=False
    with pytest.raises(ValueError,match='misclassified'):environment_validity(record,policy())
    record=trace_record();record['environment_trace'].insert(1,{'memory_pressure_level':4,'swap_used_bytes':0,'internal_free_bytes':8*c.GIB})
    with pytest.raises(ValueError,match='misclassified'):environment_validity(record,policy())
    record.update(valid_environment=False,invalid_reasons=['critical_OS_memory_pressure'])
    assert not environment_validity(record,policy())

def test_standalone_B_requires_complete_64_blocks_and_both_boundaries(tmp_path,monkeypatch):
    monkeypatch.setattr(c,'ROOT',tmp_path);panel={'documents':[]};index={};refs=[]
    for number in range(8):
        doc=f'd{number}';ids=[f'{doc}-q{i}' for i in range(4)]
        panel['documents'].append({'document_id':doc,'question_ids':ids})
        for q in ids:index[q]={'prefix_ids':[4,5,6],'suffix_ids':[7,8],'gold_ids':[9,151645]}
    for rep in range(4):
        for doc in panel['documents']:
            for n in (1,4):
                rows=[{'case_id':q,'document_id':doc['document_id'],'forced_history':True,'output_tokens':2,
                    'subsequent_token_transitions':1,'greedy_decision_ids':[3,4],'question_tokens':2,'prefix_tokens':3,
                    'decode_seconds':.02,'switch_to_first_token_seconds':.01,'question_first_token_seconds':.01,
                    'answer_token_complete_seconds':.031,'question_token_complete_seconds':.031} for q in doc['question_ids'][:n]]
                measurements=[{'boundary':boundary,'method_id':'b','questions':n,'resident_model_roles':['B'],'records':rows,
                    'memory_snapshot_after_last_question':memory(),'document_workload_seconds':n*.031,
                    'isolated_source_preparation_seconds':None,'isolated_handoff_preparation_seconds':None}
                    for boundary in ('full-pipeline','prepared-state')]
                rec={**trace_record(),'rep':rep,'document_id':doc['document_id'],'questions':n,'retry':0,'measurements':measurements}
                path=c.C/'fixtures'/f'{rep}-{doc["document_id"]}-{n}.json';c.write(c.path(path),rec);refs.append(c.ref(path))
    control={'id':'b','mode':'native_B'};cfg={'entrypoint':'scripts/baseline_quality_cost/native_b_only.py',
        'cost_protocol':{'path':'policy','sha256':'a'},'cost_panel':{'path':'panel','sha256':'b'},'participant':control,'input_pins':{},
        'code_pins':{'scripts/baseline_quality_cost/'+name:'same' for name in
                     ('common.py','runtime.py','observed_job.py','mechanisms.py','serving.py','cost_work.py','cost.py','locations.py')}}
    main={'cost_protocol':cfg['cost_protocol'],'cost_panel':cfg['cost_panel'],'participants':[control],'code_pins':cfg['code_pins'],'input_pins':{}}
    summary={'only_B_loaded':True,'source_A_ever_loaded':False,'model_parameter_buffer_hashes':[c.original.FROZEN_MODEL_STATE_HASHES[1]],
        'blocks':refs,'fresh_B_instance_weight_load_seconds':1.}
    result=standalone_B(cfg,summary,main,panel,index,policy());assert len(result['serving_summaries'])==4
    summary['blocks']=refs[:-1]
    with pytest.raises(ValueError,match='matrix incomplete'):standalone_B(cfg,summary,main,panel,index,policy())
