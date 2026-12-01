"""Method identity checks on synthetic metadata only; no models or real data."""
import copy,json,sys
from pathlib import Path
import pytest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from baseline_quality_cost import common as c,participants as p

@pytest.mark.parametrize('step,recipe,lr,horizon,phase',[(600,'b',.001,360,'main'),(240,None,.001,240,'warmup')])
def test_selected_replica_matches_actual_producer(tmp_path,monkeypatch,step,recipe,lr,horizon,phase):
    monkeypatch.setattr(c,'ROOT',tmp_path)
    def put(path,value):c.write(c.path(path),value);return c.ref(path)
    family='kv_lingo';seed=62003012
    selection={'family':family,'cumulative_step':step,'learning_rate':lr,'trial_id':'firstseed',
        'selected_recipe':{'recipe':recipe} if recipe else {},'checkpoint':{'path':'fixture-first.json','sha256':'0'*64}}
    selection_ref=put(c.C/'selections/kv_lingo.json',selection)
    name=f'{family}-s{seed}-'+('warm' if step==240 else recipe)
    cfg={'entrypoint':'scripts/baseline_quality_cost/train.py','family':family,'seed':seed,'phase':phase,
        'phase_steps':horizon,'learning_rate':lr,'family_selection':selection_ref}
    config_path=c.C/'jobs'/('train-'+name)/'v1/config.json';config_ref=put(config_path,cfg)
    parent=put(c.C/'control/jobs'/('train-'+name+'--v1.json'),{'job':'train-'+name,'attempt':'v1'})
    cp=put(c.C/'checkpoints'/name/f'step-{step:06d}.json',{'producer_config_sha256':config_ref['sha256'],'extra':{'phase':phase}})
    gen=put(c.C/'jobs'/('generate-'+name)/'v1/generation.json',{'method':family,'step':step,'checkpoint':cp})
    monkeypatch.setattr(p,'find_generation',lambda trial,n:gen)
    monkeypatch.setattr(p,'accepted_generation',lambda ref:(c.load(ref['path']),{}))
    monkeypatch.setattr(p,'member',lambda ref:{'seed':seed,'checkpoint':cp,'producer_receipt':parent})
    assert p.selected_generation(selection,seed)==gen
    # Keep the descriptor's producer digest coherent while changing a scientific setting.
    wrong=copy.deepcopy(cfg);wrong['learning_rate']=lr/10;wrong_ref=put(config_path,wrong)
    put(cp['path'],{'producer_config_sha256':wrong_ref['sha256'],'extra':{'phase':phase}})
    with pytest.raises(ValueError,match='learning rate'):p.selected_generation(selection,seed)

def test_discovery_ignores_failed_but_rejects_duplicate_accepted(tmp_path,monkeypatch):
    monkeypatch.setattr(c,'ROOT',tmp_path)
    def put(path,value):c.write(c.path(path),value);return c.ref(path)
    target='fixture';refs=[]
    for name,status in [('failed','failed_or_interrupted'),('valid','complete')]:
        folder=c.C/'jobs'/('generate-'+name)/'v1'
        put(folder/'config.json',{'job':'generate-'+name,'attempt':'v1'})
        refs.append(put(folder/'generation.json',{'trial_id':target,'step':600}))
        put(c.C/'control/jobs'/f'generate-{name}--v1.json',{'status':status})
    checked=[];monkeypatch.setattr(p,'accepted_generation',lambda ref:checked.append(ref) or ({},{}))
    assert p.find_generation(target,600)==refs[1] and refs[0] not in checked
    put(c.C/'control/jobs/generate-failed--v1.json',{'status':'complete'})
    with pytest.raises(ValueError,match='ambiguous'):p.find_generation(target,600)

