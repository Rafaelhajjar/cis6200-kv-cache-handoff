import importlib.util
import math
from pathlib import Path
import pytest

path=Path(__file__).resolve().parents[2]/"scripts/autoresearch_gradient_audit.py"
spec=importlib.util.spec_from_file_location("gradient_audit",path)
audit=importlib.util.module_from_spec(spec);spec.loader.exec_module(audit)


def test_norms_have_exact_global_clip_and_parameter_rms():
    result=audit.clipped_group_metrics({"key":3.,"router":4.},{"key":9,"router":16})
    assert result["global_clip_scale"]==pytest.approx(1/5,rel=1e-6)
    assert result["groups"]["key"]["global_clipped_coordinate_rms"]==pytest.approx(.2,rel=1e-6)
    assert result["groups"]["router"]["global_clipped_coordinate_rms"]==pytest.approx(.2,rel=1e-6)


def test_extreme_router_suppresses_current_map_gradient_below_epsilon():
    result=audit.clipped_group_metrics({"key":226.248,"value":36.706,"router":3.557671885e12},
        {"key":14794752,"value":14794752,"router":230272})
    assert result["groups"]["key"]["global_rms_over_epsilon"]<1e-5
    assert result["groups"]["key"]["separate_to_global_current_gradient_scale"]>1e9


def test_second_moment_energy_remembers_prior_step():
    result=audit.analyze_records([
        {"step":1,"gradient_groups":{"key":1.,"router":0.}},
        {"step":2,"gradient_groups":{"key":1.,"router":1e12}}],
        {"key":10,"router":10})
    assert result["records"][1]["groups"]["key"]["second_moment_energy_current_step_fraction"]<1e-20


def test_noncontiguous_history_and_invalid_norms_rejected():
    with pytest.raises(ValueError,match="contiguous"):
        audit.analyze_records([{"step":2,"gradient_groups":{"key":1.}}],{"key":1})
    with pytest.raises(ValueError,match="Finite"):
        audit.clipped_group_metrics({"key":float("inf")},{"key":1})


def test_constructed_cpu_adam_probe_distinguishes_epsilon_effect():
    result=audit.synthetic_optimizer_probe({"key":200.,"router":4e12})
    key_global=result["results"]["global"]["key"]["update_norm"]
    key_separate=result["results"]["separate"]["key"]["update_norm"]
    assert key_separate/key_global>1e3
    assert result["constructed_uniform_gradient_probe"]


def test_parameter_group_alternation_and_buffers_ignored():
    groups=audit.parameter_groups({"mapper.weights.0":None,"mapper.biases.0":None,
        "mapper.weights.1":None,"expert_source_heads":None})
    assert groups=={"mapper.weights.0":"key","mapper.biases.0":"key","mapper.weights.1":"value"}


def test_inactive_expert_estimator_can_amplify_router_gradient_without_changing_forward():
    result=audit.straight_through_amplification_probe()["results"]
    a,b=result["existing_float32_cap"],result["inactive_relative_cap_zero"]
    assert a["hard_forward"]==b["hard_forward"]==1.
    assert a["router_gradient_norm"]/b["router_gradient_norm"]>1e9


def test_group_clipping_preserves_total_norm_ceiling_and_map_gradients_with_extreme_router():
    import torch
    class Lazy(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.key_maps=torch.nn.Parameter(torch.zeros(16,dtype=torch.float32))
            self.value_maps=torch.nn.Parameter(torch.zeros(16,dtype=torch.float32))
            self.router_weight=torch.nn.Parameter(torch.zeros(16,dtype=torch.float32))
    module=Lazy()
    for name,p in module.named_parameters():
        p.grad=torch.full_like(p,1e12 if name.startswith("router") else 1.)
    result=audit.clip_parameter_groups(module)
    total=math.sqrt(sum(float(p.grad.square().sum()) for p in module.parameters()))
    assert total<=1.000001
    assert result["number_groups"]==3
    assert result["group_caps"]==pytest.approx({"key":1/math.sqrt(3),"value":1/math.sqrt(3),"router":1/math.sqrt(3)})
    assert float(module.key_maps.grad.norm())>.57
    assert float(module.value_maps.grad.norm())>.57
    assert all(p.grad.dtype==torch.float32 for p in module.parameters())
    assert result["raw_total_norm"]==pytest.approx(4e12,rel=1e-6)


def test_dense_group_clipping_uses_two_groups_with_alternating_weights_and_biases():
    import torch
    class Dense(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.weights=torch.nn.ParameterList([torch.nn.Parameter(torch.zeros(2)) for _ in range(4)])
            self.biases=torch.nn.ParameterList([torch.nn.Parameter(torch.zeros(2)) for _ in range(4)])
    module=Dense()
    for p in module.parameters():p.grad=torch.ones_like(p)
    result=audit.clip_parameter_groups(module,max_norm=2.)
    assert result["group_raw_norms"]==pytest.approx({"key":math.sqrt(8),"value":math.sqrt(8)})
    assert result["group_caps"]==pytest.approx({"key":math.sqrt(2),"value":math.sqrt(2)})
    assert math.sqrt(sum(float(p.grad.square().sum()) for p in module.parameters()))<=2.000001


def test_group_clipping_rejects_nonfinite_before_mutating_other_gradients():
    import torch
    module=torch.nn.Module()
    module.key_maps=torch.nn.Parameter(torch.zeros(2))
    module.value_maps=torch.nn.Parameter(torch.zeros(2))
    module.key_maps.grad=torch.ones(2)
    module.value_maps.grad=torch.tensor([float("nan"),0.])
    with pytest.raises(RuntimeError,match="Nonfinite"):
        audit.clip_parameter_groups(module)
    assert torch.equal(module.key_maps.grad,torch.ones(2))

