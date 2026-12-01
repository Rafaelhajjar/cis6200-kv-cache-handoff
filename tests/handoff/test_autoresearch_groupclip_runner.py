"""Versioned runner must change conditioning only, with an identical hard forward."""
import ast
import copy
import hashlib
import json
import math
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest
import torch

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'scripts'))
from autoresearch_gradient_audit import clip_parameter_groups

PARENT_SHA='0583b1eb6ac014b14bfdfb1408e7a89ac39c235d0f6875e6886ea094e8f77d9e'
PARENT=ROOT/'scripts/run_autoresearch_qa.py'
VERSIONED=ROOT/'scripts/run_autoresearch_qa_groupclip.py'


def test_frozen_parent_hash_and_complete_version_diff_are_conditioning_only():
    original=PARENT.read_text()
    assert hashlib.sha256(PARENT.read_bytes()).hexdigest()==PARENT_SHA
    replacements=[
        ('from qa_lazy_reader import QALazyAttention\n',
         'from qa_lazy_reader import QALazyAttention\nfrom autoresearch_gradient_audit import clip_parameter_groups\n'),
        ("ROOT/'scripts/no_distillation_batched_reader.py',\n",
         "ROOT/'scripts/no_distillation_batched_reader.py',ROOT/'scripts/autoresearch_gradient_audit.py',\n"),
        ("                raw = torch.nn.utils.clip_grad_norm_(bridge.parameters(),config['training']['gradient_clip'],error_if_nonfinite=True)\n",
         "                clipping = clip_parameter_groups(bridge,max_norm=config['training']['gradient_clip'])\n                raw = torch.tensor(clipping['raw_total_norm'],device=b.device,dtype=torch.float32)\n"),
        ("                           gradient_norm=float(raw.cpu()),gradient_groups=norms,\n",
         "                           gradient_norm=float(raw.cpu()),gradient_groups=norms,clipping_group_metrics=clipping,\n"),
    ]
    for before,after in replacements:
        assert original.count(before)==1
        original=original.replace(before,after)
    assert VERSIONED.read_text()==original


def test_config_preserves_all_budget_data_objective_and_selection_settings():
    old=json.loads((ROOT/'configs/handoff/autoresearch-qa-20261128.json').read_text())
    new=json.loads((ROOT/'configs/handoff/autoresearch-qa-groupclip-20261128.json').read_text())
    intervention=new.pop('conditioning_intervention')
    assert new==old
    assert intervention['parent_runner_sha256']==PARENT_SHA
    assert intervention['per_lazy_group_norm_cap']==pytest.approx(1/math.sqrt(3))
    assert intervention['total_gradient_norm_ceiling']==old['training']['gradient_clip']==1.
    assert intervention['lazy_groups']==['key','value','router']


def execute_runner_clipping(module,max_norm=1.):
    """Execute the actual two replacement statements without loading any model."""
    tree=ast.parse(VERSIONED.read_text())
    assignments={node.targets[0].id:node for node in ast.walk(tree)
                 if isinstance(node,ast.Assign) and len(node.targets)==1
                 and isinstance(node.targets[0],ast.Name) and node.targets[0].id in ('clipping','raw')}
    assert set(assignments)=={'clipping','raw'}
    code=compile(ast.fix_missing_locations(ast.Module(body=[assignments['clipping'],assignments['raw']],type_ignores=[])),str(VERSIONED),'exec')
    namespace=dict(torch=torch,clip_parameter_groups=clip_parameter_groups,bridge=module,
                   b=SimpleNamespace(device=torch.device('cpu')),config={'training':{'gradient_clip':max_norm}})
    exec(code,namespace)
    return namespace['clipping'],namespace['raw']


class Adapter(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.key_maps=torch.nn.Parameter(torch.ones(16))
        self.value_maps=torch.nn.Parameter(torch.ones(16))
        self.router_weight=torch.nn.Parameter(torch.ones(16))


def test_actual_runner_clipping_retains_map_gradients_and_global_norm_ceiling():
    module=Adapter()
    for name,p in module.named_parameters():
        p.grad=torch.full_like(p,1e12 if name.startswith('router') else 1.)
    globally_clipped=copy.deepcopy(module)
    # deepcopy excludes .grad, so copy the actual identical raw gradients.
    for p,q in zip(module.parameters(),globally_clipped.parameters()):
        q.grad=p.grad.clone()
    torch.nn.utils.clip_grad_norm_(globally_clipped.parameters(),1.,error_if_nonfinite=True)
    parameters_before={n:p.detach().clone() for n,p in module.named_parameters()}
    clipping,raw=execute_runner_clipping(module)
    total=math.sqrt(sum(float(p.grad.square().sum()) for p in module.parameters()))
    assert total<=1.000001
    assert float(module.key_maps.grad.norm())>.57
    assert float(module.value_maps.grad.norm())>.57
    assert float(module.key_maps.grad.norm())>1e9*float(globally_clipped.key_maps.grad.norm())
    assert raw.dtype==torch.float32 and raw.device.type=='cpu'
    assert float(raw)==pytest.approx(4e12,rel=1e-6)
    assert clipping['group_caps']==pytest.approx({k:1/math.sqrt(3) for k in ['key','value','router']})
    for name,p in module.named_parameters():
        assert torch.equal(p.detach(),parameters_before[name])
        assert torch.isfinite(p.grad).all() and p.grad.dtype==torch.float32


def test_actual_runner_clipping_does_not_amplify_small_gradients_or_update_moments():
    module=Adapter()
    optimizer=torch.optim.AdamW(module.parameters(),lr=1e-4)
    for p in module.parameters():
        p.grad=torch.full_like(p,.001)
    gradients_before=[p.grad.clone() for p in module.parameters()]
    clipping,_=execute_runner_clipping(module)
    assert clipping['group_clip_scales']=={'key':1.,'value':1.,'router':1.}
    assert not optimizer.state
    assert all(torch.equal(p.grad,old) for p,old in zip(module.parameters(),gradients_before))


def test_helper_identity_and_logged_group_metrics_are_in_versioned_source():
    tree=ast.parse(VERSIONED.read_text())
    assert any(isinstance(n,ast.Constant) and n.value=='scripts/autoresearch_gradient_audit.py' for n in ast.walk(tree))
    assert any(isinstance(n,ast.keyword) and n.arg=='clipping_group_metrics' and isinstance(n.value,ast.Name)
               and n.value.id=='clipping' for n in ast.walk(tree))
