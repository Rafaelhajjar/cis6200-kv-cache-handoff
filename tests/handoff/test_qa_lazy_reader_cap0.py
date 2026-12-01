"""Versioned cap0 keeps hard reading and map/query gradients; only surrogate changes."""
import ast
import copy
import json
from pathlib import Path
import sys

import pytest
import torch

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/"scripts"))
import autoresearch_router_estimator_audit as audit
from qa_lazy_reader_cap0 import QALazyAttention as Cap0Reader


def test_reader_call_has_exactly_one_algorithmic_change():
    old=ast.parse((ROOT/"scripts/qa_lazy_reader.py").read_text())
    new=ast.parse((ROOT/"scripts/qa_lazy_reader_cap0.py").read_text())
    a=next(n for n in ast.walk(old) if isinstance(n,ast.FunctionDef) and n.name=="__call__")
    b=next(n for n in ast.walk(new) if isinstance(n,ast.FunctionDef) and n.name=="__call__")
    target=next(n for n in ast.walk(a) if isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id=="cap" for t in n.targets))
    target.value=ast.Constant(value=0.)
    assert ast.dump(a,include_attributes=False)==ast.dump(b,include_attributes=False)


def test_candidate_preserves_forward_and_all_raw_nonrouter_gradients(monkeypatch):
    original=audit.forward_gradient_case()
    oracle=audit.forward_gradient_case(materialized=True)
    monkeypatch.setattr(audit,"reader_function",lambda cap=None:Cap0Reader.__call__)
    candidate=audit.forward_gradient_case()
    torch.testing.assert_close(original["output"],candidate["output"],rtol=0,atol=0)
    for name,value in original["gradients"].items():
        torch.testing.assert_close(value,candidate["gradients"][name],rtol=0,atol=0)
        torch.testing.assert_close(value,oracle["gradients"][name],rtol=1e-5,atol=1e-6)
    assert float(original["router_gradient"].norm())>1e8
    assert float(candidate["router_gradient"].norm())<1.


def test_candidate_inference_matches_materialized_without_router_gradients(monkeypatch):
    oracle=audit.forward_gradient_case(materialized=True)
    def inference(self,*args,**kwargs):
        kwargs["gates"]=None
        return Cap0Reader.__call__(Cap0Reader(),*args,**kwargs)
    monkeypatch.setattr(audit,"reader_function",lambda cap=None:inference)
    candidate=audit.forward_gradient_case()
    torch.testing.assert_close(candidate["output"],oracle["output"],rtol=1e-5,atol=1e-6)
    assert candidate["router_gradient"] is None
    for name,value in candidate["gradients"].items():
        torch.testing.assert_close(value,oracle["gradients"][name],rtol=1e-5,atol=1e-6)


def test_candidate_bounds_replicated_prefix_router_derivative(monkeypatch):
    monkeypatch.setattr(audit,"reader_function",lambda cap=None:Cap0Reader.__call__)
    rows=[audit.replicated_case(n) for n in (1,256,4096)]
    assert all(r["hard_forward"]==1. for r in rows)
    assert all(0<r["router_gradient_norm"]<1. for r in rows)
    assert max(r["router_gradient_norm"] for r in rows)/min(r["router_gradient_norm"] for r in rows)<1.00001


def test_candidate_config_preserves_all_core_settings_and_global_clip():
    base=json.loads((ROOT/"configs/handoff/autoresearch-qa-20261128.json").read_text())
    candidate=json.loads((ROOT/"configs/handoff/autoresearch-qa-cap0-20261128.json").read_text())
    metadata=candidate.pop("router_gradient_estimator")
    assert candidate==base
    assert candidate["training"]["gradient_clip"]==1.
    assert metadata["inactive_relative_score_cap"]==0
    source=(ROOT/"scripts/run_autoresearch_qa_cap0.py").read_text()
    assert "from qa_lazy_reader_cap0 import QALazyAttention" in source
    assert "clip_grad_norm_(bridge.parameters(),config['training']['gradient_clip']" in source
    assert "clip_parameter_groups(" not in source

