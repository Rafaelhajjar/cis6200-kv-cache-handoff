"""No-model CPU tests for bounded replay metrics, score coverage and no-update guards."""
import ast
import copy
import json
from pathlib import Path
from types import SimpleNamespace
import sys

import pytest
import torch

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/"scripts"))
import replay_autoresearch_router_gradients as replay


def score_args():
    query=torch.ones(1,1,1,1,requires_grad=True)
    sk=torch.zeros(1,2,2,1);sk[:,1]=1000.
    routes=torch.zeros(1,1,2,dtype=torch.long)
    heads=torch.tensor([[0,1]])
    maps=torch.ones(1,2,1,1);bias=torch.zeros(1,2,1)
    # Future native key would incorrectly dominate if masking were omitted.
    native=torch.tensor([[[[0.],[10000.]]]])
    return query,sk,routes,heads,maps,bias,native


def test_inactive_counts_use_correct_native_causal_mask_and_only_selected_query():
    args=score_args()
    stats=replay.inactive_score_summary(*args,query_positions=torch.tensor([2]),query_index=0,scaling=1.)
    assert stats["inactive_visible_attention_terms"]==2
    assert stats["above_current_cap_terms"]==2
    assert stats["above_zero_cap_fraction"]==1.
    assert stats["maximum_finite_inactive_relative_score"]==1000.
    assert args[0].grad is None
    stats=replay.inactive_score_summary(*args,query_positions=torch.tensor([0]),query_index=0,scaling=1.)
    assert stats["inactive_visible_attention_terms"]==1


def test_checkpoint_reentry_does_not_duplicate_cap_hit_denominator():
    query,sk,routes,heads,maps,bias,native=score_args()
    bridge=SimpleNamespace(target_layers=1,key_maps=maps[None])
    class Reader:
        def __call__(self,*args,**kwargs):return args[0]*3
        def clear(self):pass
    wrapped=replay.DiagnosticReader(Reader(),bridge,0)
    args=(query,sk,sk,routes,heads,bridge.key_maps[0],bias,maps,bias,native,native)
    output=wrapped(*args,query_positions=torch.tensor([2]),scaling=1.)
    wrapped.phase="backward_recompute"
    wrapped(*args,query_positions=torch.tensor([2]),scaling=1.)
    result=wrapped.result()
    assert torch.equal(output,query*3)
    assert result["reader_entry_counts"]=={"forward":{"0":1},"backward_recompute":{"0":1}}
    assert result["first_answer_forward_layers"]["0"]["inactive_visible_attention_terms"]==2


class Gradients(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.key_maps=torch.nn.Parameter(torch.zeros(2,2))
        self.value_maps=torch.nn.Parameter(torch.zeros(2,2))
        self.router_weight=torch.nn.Parameter(torch.zeros(2,2))


def test_streamed_gradient_metrics_are_exact_for_identical_zero_and_opposite_vectors():
    module=Gradients()
    baseline={"key_maps":torch.eye(2),"value_maps":torch.zeros(2,2),"router_weight":torch.eye(2)}
    module.key_maps.grad=torch.eye(2);module.value_maps.grad=torch.ones(2,2);module.router_weight.grad=-torch.eye(2)
    result=replay.compare_gradients(baseline,module,chunk_elements=1)
    assert result["groups"]["key"]["difference_norm"]==0
    assert result["groups"]["key"]["cosine"]==pytest.approx(1.)
    assert result["groups"]["value"]["cosine"] is None
    assert result["groups"]["value"]["symmetric_relative_difference"]==1.
    assert result["groups"]["router"]["cosine"]==pytest.approx(-1.)
    assert result["groups"]["router"]["symmetric_relative_difference"]==pytest.approx(2.)
    assert result["groups"]["key"]["coordinates"]==4
    assert set(result["layers"])=={"0","1"}


def test_gradient_coverage_and_nonfinite_rejection():
    module=Gradients()
    baseline={name:torch.zeros_like(p) for name,p in module.named_parameters()}
    for p in module.parameters():p.grad=torch.zeros_like(p)
    module.router_weight.grad[0,0]=float("inf")
    with pytest.raises(RuntimeError,match="Nonfinite"):replay.compare_gradients(baseline,module)
    baseline.pop("key_maps")
    with pytest.raises(ValueError,match="coverage"):replay.compare_gradients(baseline,module)


def test_logit_parity_compares_distribution_loss_and_absolute_values():
    a=torch.tensor([[[1.,2.,3.]]])
    result=replay.logit_parity(a,a.clone(),.5,.5)
    assert result["forward_parity_guard_passed"] and result["mean_kl_current_to_cap0"]==0
    assert result["argmax_agreement"]==1.
    result=replay.logit_parity(a,a+2,.5,.5)
    assert not result["forward_parity_guard_passed"]


def test_default_selection_is_one_train_family_and_explicit_ids_cannot_touch_diagnostic():
    rows=[dict(example_id=f"a-{n}",document_id="a",length_variant=n,split="train") for n in (4096,256,2048)]
    rows.append(dict(example_id="locked",document_id="test",length_variant=256,split="diagnostic"))
    assert [r["length_variant"] for r in replay.select_examples(rows)]==[256,2048,4096]
    assert replay.select_examples(rows,["a-4096"])[0]["example_id"]=="a-4096"
    with pytest.raises(ValueError,match="only answerable training"):replay.select_examples(rows,["locked"])
    with pytest.raises(ValueError,match="max_examples"):replay.select_examples(rows,["a-256","a-256"])


def valid_case():
    metric=dict(current_norm=1.,cap0_norm=1.,difference_norm=0.,symmetric_relative_difference=0.,coordinates=4)
    return dict(identity_sha256="identity",example_id="example",checkpoint_label="selected",
        optimizer_steps=0,adapter_unchanged=True,adapter_hash_before="same",adapter_hash_after="same",
        logit_parity={"forward_parity_guard_passed":True},
        gradient_comparison={"groups":{name:dict(metric) for name in ("key","value","router")}},
        current={"diagnostics":{"first_answer_forward_layers":{"0":{}}}},
        cap0={"diagnostics":{"first_answer_forward_layers":{"0":{}}}})


def test_resume_requires_no_update_hashes_full_groups_and_layer_coverage():
    row={"example_id":"example"};value=valid_case()
    replay.validate_saved_case(value,"identity",row,"selected",expected_layers=1)
    value["adapter_hash_after"]="changed"
    with pytest.raises(ValueError,match="hashes"):replay.validate_saved_case(value,"identity",row,"selected",1)
    value=valid_case();value["gradient_comparison"]["groups"]["key"]["coordinates"]=0
    with pytest.raises(ValueError,match="invalid"):replay.validate_saved_case(value,"identity",row,"selected",1)
    value=valid_case();value["current"]["diagnostics"]["first_answer_forward_layers"]={}
    with pytest.raises(ValueError,match="coverage"):replay.validate_saved_case(value,"identity",row,"selected",1)


def test_replay_source_has_backward_and_no_optimizer_step():
    source=ast.parse((ROOT/"scripts/replay_autoresearch_router_gradients.py").read_text())
    calls=[n.func.attr for n in ast.walk(source) if isinstance(n,ast.Call) and isinstance(n.func,ast.Attribute)]
    assert "backward" in calls and "step" not in calls

