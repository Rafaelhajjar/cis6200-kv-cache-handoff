"""Reject same-step cross-seed/LR label substitution before generation."""
import sys
from pathlib import Path
from types import SimpleNamespace
import pytest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from baseline_quality_cost import provenance as p

@pytest.mark.parametrize('mutation',['seed','recipe','family','phase'])
def test_checkpoint_cannot_borrow_another_registered_training_label(monkeypatch,mutation):
    cfg={'trial_id':'dense_qa-s62002911-a','method':'dense_qa','step':600,
         'qa_registration':{'path':'registration'},'training_catalog':{'path':'catalog'}}
    recipe={'checkpoint_name':cfg['trial_id'],'family':'dense_qa','seed':62002911,'phase':'main'}
    descriptor={'name':cfg['trial_id'],'step':600,'extra':{'family':'dense_qa','seed':62002911,'phase':'main'}}
    values={'registration':{'eligible_checkpoints':[{'trial_id':cfg['trial_id'],'method':'dense_qa','step':600}]},
            'catalog':{'entries':[recipe]}}
    monkeypatch.setattr(p.c,'load',lambda name:values[name])
    p.registered_generation(SimpleNamespace(cfg=cfg),descriptor)
    if mutation=='recipe':descriptor['name']='dense_qa-s62002911-b'
    elif mutation=='seed':descriptor['extra']['seed']=62003012
    elif mutation=='family':descriptor['extra']['family']='cachelink'
    else:descriptor['extra']['phase']='warmup'
    with pytest.raises(ValueError):p.registered_generation(SimpleNamespace(cfg=cfg),descriptor)
