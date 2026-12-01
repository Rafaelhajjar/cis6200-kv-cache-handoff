"""Tiny CPU mechanism tests and one optional MPS transfer regression; no downloads."""
import io
import json
from dataclasses import replace

import pytest
import torch
from transformers import Qwen3Config, Qwen3ForCausalLM

from cis6200_llm_research.handoff.architecture_error_transport import (
    ErrorTransportBridge, TransportSpec, build_bridge, fit_residual_basis, _ridge,
)
from cis6200_llm_research.handoff.models import (
    cache_bytes, continue_logits, freeze, kl, parameter_hash, prefill, rope_phases,
)
from cis6200_llm_research.handoff.still import collect_source_state, project_target_hidden


@pytest.mark.skipif(not torch.backends.mps.is_available(), reason="MPS transfer regression")
def test_ridge_mps_transfer_precedes_float64_cast():
    x = torch.arange(1, 49, dtype=torch.float32).reshape(12, 4) / 32
    y = torch.stack((x[:, 0] + 2*x[:, 2], x[:, 1] - x[:, 3]), dim=-1)
    expected = _ridge(x, y, 0.001)
    actual = _ridge(x.to("mps"), y.to("mps"), 0.001)
    assert torch.isfinite(actual).all()
    torch.testing.assert_close(actual, expected, atol=0, rtol=0)


@pytest.fixture
def setup():
    torch.set_num_threads(1)
    torch.manual_seed(620001)
    def tiny(width, layers):
        config = Qwen3Config(hidden_size=width, intermediate_size=40,
                            num_hidden_layers=layers, num_attention_heads=4,
                            num_key_value_heads=2, head_dim=4, vocab_size=48,
                            max_position_embeddings=128, attention_dropout=0.)
        config._attn_implementation = "eager"
        return freeze(Qwen3ForCausalLM(config))
    a, b = tiny(16, 2), tiny(24, 3)
    spec = TransportSpec(width=8, rank=4, spatial_rank=2)
    bridge = build_bridge(a, b, vars(spec))
    ids = [1, 2, 3, 4, 5, 6, 7]
    return a, b, bridge, ids


def rows(ids):
    return [dict(prefix_ids=ids, query_ids=[8, 9], continuation_ids=[10, 11]),
            dict(prefix_ids=list(reversed(ids)), query_ids=[9], continuation_ids=[10])]


def calibrate(a, b, bridge, ids, **kwargs):
    settings = dict(max_rows=2, max_prefix_tokens=6, probes_per_layer=5,
                    relative_step=.01, ridge=.001)
    settings.update(kwargs)
    return bridge.calibrate(a, b, rows(ids), settings)


def test_calibration_executes_finite_differences_and_changes_reduced_operator(setup):
    a, b, bridge, ids = setup
    before = tuple(x.clone() for x in bridge.operators())
    hashes = parameter_hash(a), parameter_hash(b)
    calls = [0] * bridge.layers
    hooks = []
    for index, layer in enumerate(b.model.layers):
        def count(module, args, output, index=index):
            calls[index] += 1
        hooks.append(layer.register_forward_hook(count))
    try:
        report = calibrate(a, b, bridge, ids)
    finally:
        for hook in hooks:
            hook.remove()
    after = bridge.operators()
    assert sum((x-y).square().sum() for x,y in zip(before,after)) > .001
    def empirical_error(operators):
        w = torch.cat(operators, -2)
        return (torch.einsum("lir,lij,ljr->l", w, bridge.closure_gram, w)
                -2*(w*bridge.closure_cross).sum((-2,-1))+bridge.closure_energy).sum()
    assert empirical_error(after) < empirical_error(before)
    assert report["receiver_fd_block_calls"] == 2*2*2*5
    assert calls == [22, 22, 2]  # two native traces, plus +/- five probes per row.
    assert report["prefix_tokens"] == 12 and report["rows"] == 2
    assert report["outside_basis_response_energy_fraction"] > 0
    assert report["fd_known_dense_matmul_flops"] > 0
    assert report["basis_fitting"]["mode"] == "residual_pca"
    assert report["basis_fitting"]["sampled_residual_shape"] == [36, 24]
    assert report["basis_fitting"]["basis_shape"] == [24, 4]
    assert report["basis_fitting"]["sampled_residual_energy_captured"] > 0
    torch.testing.assert_close(bridge.basis.T@bridge.basis, torch.eye(bridge.spec.rank), atol=1e-6,rtol=1e-6)
    assert (parameter_hash(a), parameter_hash(b)) == hashes
    assert not any(layer._forward_pre_hooks for layer in b.model.layers)
    assert not any("teacher" in key for key in bridge.state_dict())
    json.dumps(report)


def test_calibrated_operator_responds_to_receiver_sensitivity(setup):
    a, b, bridge, ids = setup
    # Hold coordinates fixed to isolate receiver Jacobian changes. A separate
    # residual-PCA refit would compare different learned coordinate systems.
    bridge = ErrorTransportBridge(a.config,b.config,replace(bridge.spec,basis_mode="random"))
    basis_before = bridge.basis.clone()
    calibrate(a, b, bridge, ids)
    operator = torch.cat(bridge.operators(), -1).clone()
    # Change the actual teacher Jacobian, not a label or calibration seed.
    with torch.no_grad():
        for layer in b.model.layers:
            layer.mlp.down_proj.weight.mul_(8)
            layer.self_attn.o_proj.weight.mul_(5)
    other = ErrorTransportBridge(a.config, b.config, bridge.spec)
    calibrate(a, b, other, ids)
    changed = torch.cat(other.operators(), -1)
    torch.testing.assert_close(bridge.basis,basis_before,atol=0,rtol=0)
    torch.testing.assert_close(other.basis,basis_before,atol=0,rtol=0)
    assert (operator-changed).norm() > .005


def test_residual_pca_captures_known_anisotropic_subspace_better_than_random(setup):
    _,_,bridge,_ = setup
    generator = torch.Generator().manual_seed(529)
    principal = torch.linalg.qr(torch.randn(24,3,generator=generator),mode="reduced").Q
    coefficients = torch.randn(160,3,generator=generator)*torch.tensor([8.,3.,1.])
    residuals = coefficients@principal.T + .001*torch.randn(160,24,generator=generator)
    original_source_sketch = bridge.source_sketch.clone()
    pca,report = fit_residual_basis(residuals,bridge.basis,max_samples=80,seed=17)
    control,random_report = fit_residual_basis(residuals,bridge.basis,mode="random",max_samples=80,seed=17)
    repeated,_ = fit_residual_basis(residuals,bridge.basis,max_samples=80,seed=17)
    assert report["sampled_residual_shape"] == [80,24]
    assert report["available_residual_rows"] == 160
    assert report["sampled_residual_energy_captured"] > .999
    assert report["sampled_residual_energy_captured"] > random_report["sampled_residual_energy_captured"]+.5
    assert (residuals@pca).square().sum() > .999*residuals.square().sum()
    torch.testing.assert_close(pca.T@pca,torch.eye(4),atol=1e-6,rtol=1e-6)
    torch.testing.assert_close(pca,repeated,atol=0,rtol=0)
    torch.testing.assert_close(control,bridge.basis,atol=0,rtol=0)
    torch.testing.assert_close(bridge.source_sketch,original_source_sketch,atol=0,rtol=0)
    assert report["known_range_projection_matmul_flops"] > 0 and report["seconds"] >= 0
    assert report["closure_guaranteed"] is False


def test_calibration_fits_basis_from_post_baseline_residuals_before_fd(setup,monkeypatch):
    from cis6200_llm_research.handoff import architecture_error_transport as module
    a,b,bridge,ids = setup
    data = []
    for row in rows(ids):
        prefix = row["prefix_ids"][:6]
        data.append((bridge.source_features(prefill(a,prefix)),
                     collect_source_state(b,prefix,keep_cache=False,offload=False).hidden))
    fitted = False
    original_sketch = bridge.source_sketch.clone()
    def checked_fit(residuals,random_basis,**kwargs):
        nonlocal fitted
        expected = torch.cat([(h-bridge.baseline(x)-bridge.baseline_bias[l]).flatten(0,1)
                              for features,teacher in data for l,(x,h) in enumerate(zip(features,teacher))])
        selected = torch.linspace(0,len(expected)-1,10).long()
        torch.testing.assert_close(residuals,expected[selected],atol=1e-7,rtol=1e-5)
        result = fit_residual_basis(residuals,random_basis,**kwargs)
        fitted = True
        return result
    monkeypatch.setattr(module,"fit_residual_basis",checked_fit)
    visits = [0]*bridge.layers
    hooks = []
    for l,layer in enumerate(b.model.layers):
        def check_order(module,args,l=l):
            visits[l] += 1
            if visits[l] > 2:  # Remaining calls are FD after two teacher traces.
                assert fitted
        hooks.append(layer.register_forward_pre_hook(check_order))
    try:
        report = calibrate(a,b,bridge,ids,basis_max_samples=10)
    finally:
        for hook in hooks:
            hook.remove()
    assert fitted and report["basis_fitting"]["available_residual_rows"] == 36
    assert report["basis_fitting"]["sampled_residual_shape"] == [10,24]
    torch.testing.assert_close(bridge.source_sketch,original_sketch,atol=0,rtol=0)
    state = bridge.compile(prefill(a,ids),a,b,ids)
    diag = bridge.diagnostics(state)["basis_fitting"]
    assert diag["sampled_residual_shape"] == [10,24]
    assert diag["sampled_residual_energy_captured"] == pytest.approx(report["basis_fitting"]["sampled_residual_energy_captured"])


@pytest.mark.parametrize("zero", [False, True])
def test_residual_basis_completes_rank_when_independent_samples_are_insufficient(setup,zero):
    _,_,bridge,_ = setup
    residuals = torch.zeros(2,24)
    if not zero:
        residuals[:,0] = torch.tensor([1.,3.])
    basis,report = fit_residual_basis(residuals,bridge.basis,seed=23)
    assert basis.shape == (24,4) and basis.dtype == torch.float32 and basis.device.type == "cpu"
    torch.testing.assert_close(basis.T@basis,torch.eye(4),atol=1e-6,rtol=1e-6)
    assert report["numerical_rank_within_range"] == (0 if zero else 1)
    assert report["orthogonal_completion_columns"] == (4 if zero else 3)
    if not zero:
        torch.testing.assert_close((residuals@basis).square().sum(),residuals.square().sum())
    else:
        assert report["sampled_residual_energy_captured"] == 0


def test_source_conditioned_forcing_and_causal_cross_depth_propagation(setup):
    a, _, bridge, ids = setup
    cache = prefill(a, ids)
    features = bridge.source_features(cache)
    altered = tuple(x.clone() for x in features)
    altered[0][:, 2] += 2
    assert not torch.equal(bridge.forcing(features[0]), bridge.forcing(altered[0]))
    initial = torch.zeros(1, len(ids), bridge.spec.rank)
    initial[:, 1, 0] = .5
    _, original = bridge.predict_hidden(features)
    _, disturbed = bridge.predict_hidden(features, initial_error=initial)
    # Explicit nonzero spatial transport propagates an earlier error to later
    # tokens at deeper layers; there is no independent per-layer reset.
    assert (disturbed[-1][:, 4]-original[-1][:, 4]).norm() > 1e-5
    for first, second in zip(original, disturbed):
        torch.testing.assert_close(first[:, 0], second[:, 0], atol=0, rtol=0)
    z = torch.randn_like(initial)
    future = z.clone()
    future[:, 4:] += 20
    torch.testing.assert_close(bridge.spatial_mix(z, features[0])[:, :4],
                               bridge.spatial_mix(future, features[0])[:, :4], atol=0, rtol=0)
    changed_features = features[0].clone()
    changed_features[:, :4] *= -4
    assert (bridge.spatial_mix(z, features[0])-bridge.spatial_mix(z, changed_features)).norm() > .001


def test_empirical_closure_regularizer_matches_sufficient_statistics_and_has_gradients(setup):
    a, b, bridge, ids = setup
    calibrate(a, b, bridge, ids)
    local, spatial = bridge.operators()
    weight = torch.cat((local, spatial), -2)
    manual = []
    for l in range(bridge.layers-1):
        w = weight[l]
        manual.append((torch.trace(w.T@bridge.closure_gram[l]@w)
                       -2*(w*bridge.closure_cross[l]).sum()+bridge.closure_energy[l]
                       +bridge.closure_outside_energy[l])
                      /bridge.closure_count[l])
    baseline = torch.cat((bridge.baseline.weight.T, bridge.baseline_bias), 0)
    baseline_residual = (torch.trace(baseline.T@bridge.baseline_gram@baseline)
                         -2*(baseline*bridge.baseline_cross).sum()+bridge.baseline_energy)/bridge.baseline_count
    expected = bridge.spec.closure_weight*torch.stack(manual).mean()+bridge.spec.baseline_weight*baseline_residual
    torch.testing.assert_close(bridge.auxiliary_loss(), expected, atol=1e-7, rtol=1e-5)
    loss = bridge.auxiliary_loss()
    loss.backward()
    assert bridge.local_delta.grad.norm() > 0
    assert bridge.spatial_delta.grad.norm() > 0
    assert bridge.baseline.weight.grad is not None
    # Clipping does not make the native derivative truly closed/contractive.
    assert float(loss.detach()) > 0


def test_stability_bound_holds_after_large_learned_corrections(setup):
    a, _, bridge, ids = setup
    with torch.no_grad():
        bridge.local_delta.normal_(0, 40)
        bridge.spatial_delta.normal_(0, 40)
    p, q = bridge.operators()
    assert torch.all(torch.linalg.matrix_norm(p, 2)+torch.linalg.matrix_norm(q, 2) <= bridge.spec.rho+1e-6)
    features = bridge.source_features(prefill(a, ids))
    z = torch.randn(1, len(ids), bridge.spec.rank)
    for l in range(bridge.layers-1):
        propagated = bridge.transport(z, features[l], l)
        assert propagated.norm(dim=-1).amax() <= bridge.spec.rho*z.norm(dim=-1).amax()+1e-6


def test_ordinary_cache_decode_native_projections_and_multitoken_invariants(setup):
    a, b, bridge, ids = setup
    cache = prefill(a, ids)
    state = bridge.compile(cache, a, b, ids)
    hidden, _ = bridge.predict_hidden(bridge.source_features(cache))
    reference = project_target_hidden(hidden, b, rope_phases(b, len(ids)))
    for pair, expected in zip(state.cache, reference):
        for x, y in zip(pair, expected):
            torch.testing.assert_close(x, y)
    original = tuple(tuple(t.clone() for t in pair) for pair in state.cache)
    together, advanced = bridge.continue_logits(b, [8, 9, 10], state)
    next_state, pieces = state, []
    for token in [8, 9, 10]:
        logits, next_state = bridge.continue_logits(b, [token], next_state)
        pieces.append(logits)
    torch.testing.assert_close(together, torch.cat(pieces, 1), atol=1e-7, rtol=2e-5)
    torch.testing.assert_close(together, continue_logits(b, [8, 9, 10], reference).logits)
    assert state.cache[0][0].shape[-2] == len(ids)
    assert advanced.cache[0][0].shape[-2] == len(ids)+3
    for pairs in zip(state.cache, original):
        for x,y in zip(*pairs):
            torch.testing.assert_close(x, y, atol=0, rtol=0)
    report = bridge.diagnostics(advanced)
    assert report["retained_memory_bytes"] == cache_bytes(advanced.cache)
    assert report["retained_source_cache_bytes"] == 0 and report["native_tail_tokens"] == 3
    assert report["compile_known_matmul_flops"] > 0
    json.dumps(report)


def test_no_online_source_replay_or_target_prefill(setup, monkeypatch):
    a, b, bridge, ids = setup
    cache = prefill(a, ids)
    def forbidden(*args, **kwargs):
        raise AssertionError("online full block/prefill forbidden")
    monkeypatch.setattr(a.model, "forward", forbidden)
    monkeypatch.setattr(b.model, "forward", forbidden)
    for layer in b.model.layers:
        monkeypatch.setattr(layer, "forward", forbidden)
    state = bridge.compile(cache, a, b, ids)
    assert len(state.cache) == bridge.layers


def test_gradients_update_adapter_through_frozen_native_receiver_and_checkpoint_reload(setup):
    a, b, bridge, ids = setup
    calibrate(a, b, bridge, ids)
    cache = prefill(a, ids)
    hashes = parameter_hash(a), parameter_hash(b)
    with torch.no_grad():
        teacher = continue_logits(b, [8,9], prefill(b, ids)).logits
    optimizer = torch.optim.AdamW(bridge.parameters(), lr=1e-3)
    initial = {name:p.clone() for name,p in bridge.named_parameters()}
    def step(module, opt):
        opt.zero_grad(set_to_none=True)
        state = module.compile(cache, a, b, ids)
        logits, _ = module.continue_logits(b, [8,9], state)
        loss = kl(teacher, logits)+module.auxiliary_loss()
        loss.backward()
        for name,p in module.named_parameters():
            assert p.grad is not None and torch.isfinite(p.grad).all(), name
        opt.step()
        return loss.detach()
    step(bridge, optimizer)
    for name, p in bridge.named_parameters():
        assert not torch.equal(p, initial[name]), name
    assert not ({id(p) for p in bridge.parameters()} & {id(p) for m in (a,b) for p in m.parameters()})
    assert (parameter_hash(a), parameter_hash(b)) == hashes
    assert all(p.grad is None for m in (a,b) for p in m.parameters())
    stream = io.BytesIO()
    torch.save(dict(bridge=bridge.state_dict(), optimizer=optimizer.state_dict()), stream)
    stream.seek(0)
    saved = torch.load(stream, weights_only=True)
    restored = ErrorTransportBridge(a.config, b.config, bridge.spec)
    restored.load_state_dict(saved["bridge"])
    opt = torch.optim.AdamW(restored.parameters(), lr=1e-3)
    opt.load_state_dict(saved["optimizer"])
    expected = step(bridge, optimizer)
    actual = step(restored, opt)
    torch.testing.assert_close(actual, expected, atol=0, rtol=0)
    for p,q in zip(bridge.parameters(), restored.parameters()):
        torch.testing.assert_close(p,q,atol=0,rtol=0)


def test_checkpointed_decode_matches_uncheckpointed_gradients(setup):
    a, b, bridge, ids = setup
    other = ErrorTransportBridge(a.config, b.config, replace(bridge.spec, checkpoint_layers=False))
    other.load_state_dict(bridge.state_dict())
    source = prefill(a, ids)
    outputs = [module.compile(source, a, b, ids).cache for module in (bridge,other)]
    for first,second in zip(*outputs):
        for x,y in zip(first,second):
            torch.testing.assert_close(x,y,atol=0,rtol=0)
    for cache in outputs:
        sum(t.square().mean() for pair in cache for t in pair).backward()
    for p,q in zip(bridge.parameters(),other.parameters()):
        torch.testing.assert_close(p.grad,q.grad,atol=0,rtol=0)


def test_native_teacher_entrances_reconstruct_qwen_cache(setup):
    _, b, _, ids = setup
    teacher = collect_source_state(b, ids)
    cache = project_target_hidden(torch.stack(teacher.hidden,2), b, rope_phases(b,len(ids)))
    for first,second in zip(cache, teacher.cache):
        for x,y in zip(first,second):
            torch.testing.assert_close(x,y,atol=1e-7,rtol=1e-6)


def test_online_known_matmul_estimate_matches_tiny_profiler(setup):
    a, b, bridge, ids = setup
    source = prefill(a,ids)
    with torch.no_grad(), torch.profiler.profile(with_flops=True) as profile:
        state = bridge.compile(source,a,b,ids)
    measured = sum(e.flops for e in profile.key_averages()
                   if e.key in ("aten::mm", "aten::bmm", "aten::addmm"))
    assert state.compile_matmul_flops == measured


def test_common_harness_objective_and_fresh_module_reload(setup):
    from cis6200_llm_research.handoff import architecture_experiment as harness
    a,b,bridge,ids = setup
    calibrate(a,b,bridge,ids)
    cfg = dict(architecture=dict(name="error_transport", settings=vars(bridge.spec)))
    loaded = harness.build(cfg,a,b)
    loaded.load_state_dict(bridge.state_dict())
    total,behavior,auxiliary = harness.objective(loaded,rows(ids)[0],a,b)
    torch.testing.assert_close(total,behavior+auxiliary)
    total.backward()
    assert torch.isfinite(total) and loaded.local_delta.grad.norm() > 0


def test_calibration_bounds_and_shape_validation(setup):
    a, b, bridge, ids = setup
    cache = prefill(a, ids)
    with pytest.raises(ValueError, match="length"):
        bridge.compile(cache,a,b,ids[:-1])
    with pytest.raises(ValueError, match="per source"):
        bridge.compile(cache[:-1],a,b,ids)
    broken = tuple((k[:,:1],v[:,:1]) for k,v in cache)
    with pytest.raises(ValueError, match="dimensions"):
        bridge.compile(broken,a,b,ids)
    with pytest.raises(ValueError, match="Calibration bounds"):
        calibrate(a,b,bridge,ids,max_rows=33)
    with pytest.raises(ValueError, match="Basis bounds"):
        calibrate(a,b,bridge,ids,basis_max_samples=8193)
    with pytest.raises(ValueError, match="nonempty"):
        bridge.calibrate(a,b,[],{})
    b.requires_grad_(True)
    with pytest.raises(ValueError, match="Freeze"):
        bridge.compile(cache,a,b,ids)
    with pytest.raises(ValueError, match="rank"):
        ErrorTransportBridge(a.config,b.config,TransportSpec(rank=25))
    with pytest.raises(ValueError, match="rho"):
        TransportSpec(rho=1.)
    with pytest.raises(ValueError,match="basis_mode"):
        TransportSpec(basis_mode="arbitrary")
