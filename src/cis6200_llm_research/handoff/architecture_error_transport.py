"""Calibrated, causal reduced receiver-error transport (dense Qwen3 only).

Receiver block finite differences are OFFLINE ONLY. Online compilation reads
ordinary A KV and executes B's cache projections, never B attention/MLPs.
Neither frozen model is retained or registered by this adapter.
"""
from dataclasses import dataclass
import math
import time

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

from .models import (cache_bytes, continue_logits, prefill, rope_phases,
                     unpack, rotate)
from .still import collect_source_state


@dataclass(frozen=True)
class TransportSpec:
    width: int = 128
    rank: int = 32
    spatial_rank: int = 4
    rho: float = 0.98
    correction_scale: float = 0.05
    closure_weight: float = 0.01
    baseline_weight: float = 0.01
    seed: int = 620001
    checkpoint_layers: bool = True
    basis_mode: str = "residual_pca"

    def __post_init__(self):
        for name in ("width", "rank", "spatial_rank"):
            if type(getattr(self, name)) is not int or getattr(self, name) < 1:
                raise ValueError(f"{name} must be a positive integer")
        if not 0 < self.rho < 1:
            raise ValueError("rho must be strictly between zero and one")
        if self.basis_mode not in ("residual_pca", "random"):
            raise ValueError("basis_mode must be residual_pca or random")
        if any(not math.isfinite(v) or v < 0 for v in (
                self.correction_scale, self.closure_weight, self.baseline_weight)):
            raise ValueError("Loss weights and correction_scale must be finite and nonnegative")


@dataclass(frozen=True)
class TransportState:
    cache: tuple
    prefix_length: int
    source_bytes_at_compile: int
    compile_matmul_flops: int


def _bounded(local, spatial, rho):
    # sqrt(||M||_1 ||M||_inf) bounds ||M||_2 without SVD (CPU/MPS).
    def bound(x):
        return (x.abs().sum(-2).amax(-1) * x.abs().sum(-1).amax(-1)).clamp_min(1e-24).sqrt()
    scale = (rho / (bound(local) + bound(spatial)).clamp_min(1e-12)).clamp_max(1)
    return local * scale[..., None, None], spatial * scale[..., None, None]


def _ridge(x, y, ridge):
    # Small calibration systems are solved in CPU float64 for reproducibility.
    # Keep the transfer and cast separate. On this MPS/PyTorch build a combined
    # device+float64 conversion can reinterpret float32 storage as huge doubles.
    x, y = x.cpu().double(), y.cpu().double()
    gram, cross = x.T @ x, x.T @ y
    regularizer = ridge * max(float(gram.diag().mean()), 1e-8)
    return torch.linalg.solve(gram + regularizer * torch.eye(x.shape[-1]), cross).float()


def _basis_settings(settings):
    names = ("basis_max_samples", "basis_oversampling", "basis_power_iterations")
    values = tuple(settings.get(name, default) for name, default in zip(names, (4096, 8, 1)))
    if (any(type(value) is not int for value in values) or
            not (1 <= values[0] <= 8192 and 0 <= values[1] <= 32 and 0 <= values[2] <= 2)):
        raise ValueError("Basis bounds: 1..8192 samples, 0..32 oversampling, 0..2 power iterations; integers required")
    return values


def _basis_indices(count, maximum, device):
    # Even coverage across rows/depths, independent of global RNG state.
    return torch.linspace(0, count-1, min(count, maximum), device=device).long()


@torch.no_grad()
def fit_residual_basis(residuals, random_basis, *, mode="residual_pca", seed=620003,
                       max_samples=4096, oversampling=8, power_iterations=1):
    """Bounded CPU float32 uncentered residual PCA, or the explicit random control.

    Baseline residuals are already measured from zero, so no extra mean is
    subtracted: maximize captured discrepancy energy, not centered variance.
    No hidden-width-squared covariance or full-width SVD is constructed.
    """
    _basis_settings(dict(basis_max_samples=max_samples, basis_oversampling=oversampling,
                         basis_power_iterations=power_iterations))
    if mode not in ("residual_pca", "random"):
        raise ValueError("Unknown residual basis mode")
    if (residuals.ndim != 2 or residuals.shape[0] < 1 or random_basis.ndim != 2 or
            random_basis.shape[0] != residuals.shape[1] or
            not 1 <= random_basis.shape[1] <= residuals.shape[1]):
        raise ValueError("Expected nonempty [samples, hidden] residuals and [hidden, rank] basis")
    started = time.perf_counter()
    available_rows = residuals.shape[0]
    indices = _basis_indices(available_rows, max_samples, residuals.device)
    residuals = residuals[indices].to(device="cpu", dtype=torch.float32)
    basis = random_basis.to(device="cpu", dtype=torch.float32).clone()
    if not torch.isfinite(residuals).all():
        raise ValueError("Basis residuals must be finite")
    m, hidden = residuals.shape
    rank = basis.shape[1]
    k = min(m, hidden, rank + oversampling) if mode == "residual_pca" else 0
    independent = 0
    known_flops = 2*m*hidden*rank  # Captured-energy diagnostic, both modes.
    if mode == "residual_pca":
        generator = torch.Generator(device="cpu").manual_seed(seed)
        omega = torch.randn(m, k, generator=generator)
        q = torch.linalg.qr(residuals.T@omega, mode="reduced").Q
        for _ in range(power_iterations):
            q = torch.linalg.qr(residuals.T@(residuals@q), mode="reduced").Q
        small = residuals@q
        _, singular, vh = torch.linalg.svd(small, full_matrices=False)
        threshold = max(m, hidden)*torch.finfo(torch.float32).eps*singular[0]
        independent = int((singular > threshold).sum())
        retained = min(rank, independent)
        principal = q@vh[:retained].T
        # Complete the supported principal subspace with deterministic random
        # orthogonal directions when samples/numerical rank cannot fill r.
        if retained < rank:
            extra = torch.randn(hidden, rank-retained, generator=generator)
            for _ in range(2):
                extra = extra - principal@(principal.T@extra)
            extra = torch.linalg.qr(extra, mode="reduced").Q
            principal = torch.cat((principal, extra), dim=1)
        basis = torch.linalg.qr(principal, mode="reduced").Q
        # Canonicalize signs; degenerate singular spaces remain nonunique.
        pivots = basis.abs().argmax(dim=0)
        signs = basis[pivots, torch.arange(rank)].sign()
        basis *= torch.where(signs == 0, torch.ones_like(signs), signs)[None]
        known_flops += (4+4*power_iterations)*m*hidden*k + 2*hidden*k*retained
    energy = float(residuals.square().sum())
    captured = float((residuals@basis).square().sum())
    report = dict(mode=mode, procedure="CPU float32 randomized uncentered SVD" if k else "fixed random control",
                  available_residual_rows=available_rows,
                  sampled_residual_shape=[m, hidden], basis_shape=[hidden, rank],
                  range_width=k, reduced_svd_shape=[m, k],
                  numerical_rank_within_range=independent if k else None,
                  orthogonal_completion_columns=max(0, rank-independent) if k else 0,
                  sampled_residual_energy=energy, sampled_captured_energy=captured,
                  sampled_residual_energy_captured=min(1., max(0., captured/energy)) if energy > 0 else 0.,
                  known_range_projection_matmul_flops=known_flops,
                  excluded_costs="QR, SVD, orthogonal completion, sampling, reductions, copies; all included in basis wall time",
                  seconds=time.perf_counter()-started, seed=seed,
                  closure_guaranteed=False)
    return basis, report


class ErrorTransportBridge(nn.Module):
    def __init__(self, source_config, target_config, spec=None):
        super().__init__()
        self.spec = spec or TransportSpec()
        for config in (source_config, target_config):
            if config.model_type != "qwen3" or config.use_sliding_window:
                raise ValueError("Only dense Qwen3 is supported")
        self.source_layers = source_config.num_hidden_layers
        self.layers = target_config.num_hidden_layers
        self.hidden = target_config.hidden_size
        self.source_kv_heads = source_config.num_key_value_heads
        self.source_head_dim = source_config.head_dim
        self.source_width = 2 * self.source_kv_heads * self.source_head_dim
        self.target_kv_heads = target_config.num_key_value_heads
        self.target_head_dim = target_config.head_dim
        if self.layers < 2 or self.spec.rank > self.hidden:
            raise ValueError("Need at least two receiver layers and rank <= hidden width")
        w, r, q, transitions = self.spec.width, self.spec.rank, self.spec.spatial_rank, self.layers - 1
        gen = torch.Generator().manual_seed(self.spec.seed)
        self.register_buffer("source_sketch", torch.randn(self.source_width, w, generator=gen) / self.source_width**0.5)
        self.register_buffer("spatial_sketch", torch.randn(w, 2 * q, generator=gen) / w**0.5)
        basis = torch.linalg.qr(torch.randn(self.hidden, r, generator=gen), mode="reduced").Q
        self.register_buffer("basis", basis)
        # Fixed shapes, including when independent residual samples are fewer
        # than rank. Values are reporting only, never online teacher inputs.
        self.register_buffer("basis_fit_metrics", torch.zeros(4))
        self.register_buffer("basis_fit_shape", torch.zeros(7, dtype=torch.long))
        self.baseline = nn.Linear(w, self.hidden, bias=False)
        self.baseline_bias = nn.Parameter(torch.zeros(self.layers, self.hidden))
        nn.init.normal_(self.baseline.weight, std=0.002)
        self.forcing = nn.Linear(w, r, bias=False)
        nn.init.normal_(self.forcing.weight, std=0.002)
        self.forcing_bias = nn.Parameter(torch.zeros(self.layers, r))
        self.forcing_gain = nn.Parameter(torch.ones(self.layers, r))
        self.register_buffer("calibrated_local", torch.eye(r).repeat(transitions, 1, 1) * self.spec.rho * 0.8)
        self.register_buffer("calibrated_spatial", torch.eye(r).repeat(transitions, 1, 1) * self.spec.rho * 0.1)
        self.local_delta = nn.Parameter(torch.zeros(transitions, r, r))
        self.spatial_delta = nn.Parameter(torch.zeros(transitions, r, r))
        d = w + self.layers
        # Sufficient statistics retain neither full teacher traces nor text.
        self.register_buffer("baseline_gram", torch.zeros(d, d))
        self.register_buffer("baseline_cross", torch.zeros(d, self.hidden))
        self.register_buffer("baseline_energy", torch.zeros(()))
        self.register_buffer("baseline_count", torch.zeros(()))
        self.register_buffer("closure_gram", torch.zeros(transitions, 2*r, 2*r))
        self.register_buffer("closure_cross", torch.zeros(transitions, 2*r, r))
        self.register_buffer("closure_energy", torch.zeros(transitions))
        self.register_buffer("closure_outside_energy", torch.zeros(transitions))
        self.register_buffer("closure_count", torch.zeros(transitions))
        self.register_buffer("calibration_blend", torch.zeros(transitions))
        self.register_buffer("calibration_counts", torch.zeros(7, dtype=torch.long))

    def _check_models(self, source, target):
        if any(p.requires_grad for model in (source, target) for p in model.parameters()):
            raise ValueError("Freeze source and target before using the bridge")
        if (source.config.num_hidden_layers, source.config.num_key_value_heads, source.config.head_dim) != (
                self.source_layers, self.source_kv_heads, self.source_head_dim):
            raise ValueError("Source configuration differs from bridge")
        if (target.config.num_hidden_layers, target.config.hidden_size,
                target.config.num_key_value_heads, target.config.head_dim) != (
                self.layers, self.hidden, self.target_kv_heads, self.target_head_dim):
            raise ValueError("Target configuration differs from bridge")
        if source.device != self.basis.device or target.device != self.basis.device:
            raise ValueError("Source, receiver and bridge must share a device")

    def source_features(self, cache):
        if len(cache) != self.source_layers:
            raise ValueError("Expected one ordinary cache pair per source layer")
        first = cache[0][0]
        if first.ndim != 4 or first.shape[-2] < 1:
            raise ValueError("Expected nonempty [batch, KV heads, positions, head dim] cache")
        expected = (first.shape[0], self.source_kv_heads, first.shape[-2], self.source_head_dim)
        if any(len(pair) != 2 or any(t.shape != expected for t in pair) for pair in cache):
            raise ValueError("Source cache dimensions differ from bridge")
        features, reused = [], {}
        for layer in range(self.layers):
            index = round(layer * (self.source_layers - 1) / (self.layers - 1))
            if index in reused:
                features.append(reused[index])
                continue
            key, value = cache[index]
            x = torch.cat((key.transpose(1, 2).flatten(-2), value.transpose(1, 2).flatten(-2)), -1).to(self.source_sketch)
            x = x * torch.rsqrt(x.square().mean(-1, keepdim=True) + 1e-6)
            reused[index] = torch.tanh(x @ self.source_sketch)
            features.append(reused[index])
        return tuple(features)

    def spatial_mix(self, z, features):
        """Causal source-conditioned separable kernel, O(N*q*r), no N^2 array.

        Each output is a convex combination of preceding/current z vectors.
        Therefore its induced max-token Euclidean norm is <= 1.
        """
        q = self.spec.spatial_rank
        scores = features @ self.spatial_sketch
        u = scores[..., :q].softmax(-1)
        v = F.softplus(scores[..., q:]) + 1e-4
        sums = (v[..., None] * z[..., None, :]).cumsum(dim=1)
        means = sums / v.cumsum(dim=1)[..., None]
        return (u[..., None] * means).sum(dim=-2)

    def operators(self):
        scale = self.spec.correction_scale / self.spec.rank
        return _bounded(self.calibrated_local + scale * self.local_delta.tanh(),
                        self.calibrated_spatial + scale * self.spatial_delta.tanh(), self.spec.rho)

    def transport(self, z, features, layer):
        local, spatial = self.operators()
        return z @ local[layer] + self.spatial_mix(z, features) @ spatial[layer]

    def error_trajectory(self, features, initial_error=None):
        local, spatial = self.operators()
        z = torch.zeros(*features[0].shape[:2], self.spec.rank, device=self.basis.device) if initial_error is None else initial_error
        errors = []
        for layer, x in enumerate(features):
            force = self.forcing(x) * self.forcing_gain[layer] + self.forcing_bias[layer]
            z = z + force
            errors.append(z)
            if layer + 1 < self.layers:
                z = z @ local[layer] + self.spatial_mix(z, x) @ spatial[layer]
        return tuple(errors)

    def predict_hidden(self, features, initial_error=None):
        errors = self.error_trajectory(features, initial_error)
        hidden = [self.baseline(x) + self.baseline_bias[l] + z@self.basis.T
                  for l, (x, z) in enumerate(zip(features, errors))]
        return torch.stack(hidden, dim=2), errors

    def compile(self, source_cache, source_model, target_model, prefix_ids):
        self._check_models(source_model, target_model)
        features = self.source_features(source_cache)
        n = features[0].shape[1]
        if len(prefix_ids) != n:
            raise ValueError("prefix_ids length must match source cache positions")
        errors = self.error_trajectory(features)
        phases = rope_phases(target_model, n)
        cache = []
        for l, (feature, z) in enumerate(zip(features, errors)):
            # Bind layer index: checkpoint recomputes after this loop completes.
            def decode(x, error, index=l):
                hidden = self.baseline(x) + self.baseline_bias[index] + error@self.basis.T
                layer = target_model.model.layers[index]
                normed = layer.input_layernorm(hidden.to(target_model.dtype))
                shape = (*hidden.shape[:2], self.target_kv_heads, self.target_head_dim)
                attention = layer.self_attn
                key = attention.k_norm(attention.k_proj(normed).view(shape)).transpose(1, 2)
                value = attention.v_proj(normed).view(shape).transpose(1, 2)
                return rotate(key, phases).to(target_model.dtype), value
            pair = (checkpoint(decode, feature, z, use_reentrant=False)
                    if self.spec.checkpoint_layers and torch.is_grad_enabled() else decode(feature, z))
            cache.append(pair)
        return TransportState(tuple(cache), n, cache_bytes(source_cache), self.matmul_flops(n, features[0].shape[0]))

    def continue_logits(self, target_model, ids, state, last_only=False):
        if state.cache[0][0].shape[0] != 1:
            raise ValueError("Continuation currently requires batch size one")
        out = continue_logits(target_model, ids, state.cache, last_only=last_only)
        return out.logits, TransportState(unpack(out.past_key_values), state.prefix_length,
                                         state.source_bytes_at_compile, state.compile_matmul_flops)

    def matmul_flops(self, tokens, batch=1):
        w, r, q = self.spec.width, self.spec.rank, self.spec.spatial_rank
        return int(batch * tokens * (min(self.layers, self.source_layers)*2*self.source_width*w + self.layers * (
            2*w*self.hidden + 2*w*r + 2*r*self.hidden
            + 4*self.hidden*self.target_kv_heads*self.target_head_dim)
            + (self.layers-1)*(4*w*q + 4*r*r)) + tokens*self.target_head_dim)

    def diagnostics(self, state):
        retained = cache_bytes(state.cache)
        return dict(architecture="error_transport", represented_prefix_length=state.prefix_length,
                    cache_length=state.cache[0][0].shape[-2], retained_memory_bytes=retained,
                    retained_source_cache_bytes=0, source_cache_bytes_at_compile=state.source_bytes_at_compile,
                    source_cache_may_be_released=True, native_tail_tokens=state.cache[0][0].shape[-2]-state.prefix_length,
                    compile_known_matmul_flops=state.compile_matmul_flops,
                    uncounted_operations="norms, RoPE elementwise operations, tanh/softplus/softmax, cumulative scans, copies, allocations; native continuation not estimated",
                    online_source_replays=0, online_target_prefix_blocks=0,
                    adapter_parameter_bytes=sum(p.numel()*p.element_size() for p in self.parameters()),
                    adapter_buffer_bytes=sum(p.numel()*p.element_size() for p in self.buffers()),
                    rank=self.spec.rank, spatial_rank=self.spec.spatial_rank,
                    basis_mode=self.spec.basis_mode,
                    basis_fitting=dict(available_residual_rows=int(self.basis_fit_shape[0]),
                        sampled_residual_shape=self.basis_fit_shape[1:3].tolist(),
                        basis_shape=[self.hidden,self.spec.rank],
                        range_width=int(self.basis_fit_shape[3]),
                        numerical_rank_within_range=int(self.basis_fit_shape[4]),
                        orthogonal_completion_columns=int(self.basis_fit_shape[5]),
                        known_range_projection_matmul_flops=int(self.basis_fit_shape[6]),
                        sampled_residual_energy=float(self.basis_fit_metrics[0]),
                        sampled_captured_energy=float(self.basis_fit_metrics[1]),
                        sampled_residual_energy_captured=float(self.basis_fit_metrics[2]),
                        seconds=float(self.basis_fit_metrics[3])),
                    transition_max_token_l2_bound=self.spec.rho,
                    calibration_blend=self.calibration_blend.tolist(),
                    calibration_counts=self.calibration_counts.tolist())

    def auxiliary_loss(self):
        """Offline empirical FD closure and teacher-baseline approximation losses.

        Normal-equation sufficient statistics make these differentiable without
        retaining/replaying receiver teacher hidden states during training.
        """
        local, spatial = self.operators()
        weight = torch.cat((local, spatial), dim=-2)
        residual = (torch.einsum("lir,lij,ljr->l", weight, self.closure_gram, weight)
                    - 2*(weight*self.closure_cross).sum((-2, -1)) + self.closure_energy
                    + self.closure_outside_energy)
        closure = (residual / self.closure_count.clamp_min(1)).mean()
        baseline = torch.cat((self.baseline.weight.T, self.baseline_bias), dim=0)
        error = (torch.einsum("ih,ij,jh->", baseline, self.baseline_gram, baseline)
                 - 2*(baseline*self.baseline_cross).sum() + self.baseline_energy)
        return (self.spec.closure_weight*closure +
                self.spec.baseline_weight*error/self.baseline_count.clamp_min(1))

    @torch.no_grad()
    def calibrate(self, source_model, target_model, fit_rows, settings):
        """Bounded central FD of native B blocks at training-only layer entrances.

        Fit z P + M_source(z) Q to D^T J_B(h_teacher) D z. The FD
        output outside span(D) is measured separately: projection does not make
        true receiver dynamics closed. Clipping the fitted operator enforces a
        reduced-state bound and can worsen the empirical sensitivity fit.
        """
        self._check_models(source_model, target_model)
        rows = int(settings.get("max_rows", 4))
        tokens = int(settings.get("max_prefix_tokens", 64))
        probes = int(settings.get("probes_per_layer", 8))
        relative_step = float(settings.get("relative_step", 0.01))
        ridge = float(settings.get("ridge", 0.001))
        max_basis_samples, oversampling, power_iterations = _basis_settings(settings)
        if not (1 <= rows <= 32 and 1 <= tokens <= 256 and 1 <= probes <= 32):
            raise ValueError("Calibration bounds: rows <=32, prefix tokens <=256, probes <=32; all positive")
        if not (0 < relative_step <= 0.1 and ridge > 0 and math.isfinite(ridge)):
            raise ValueError("Calibration requires 0 < relative_step <= .1 and positive finite ridge")
        started = time.perf_counter()
        gen = torch.Generator().manual_seed(self.spec.seed + 1)
        traces = []
        for row in fit_rows:
            if len(traces) >= rows:
                break
            ids = list(row["prefix_ids"][:tokens])
            if not ids:
                continue
            source_cache = prefill(source_model, ids)
            features = self.source_features(source_cache)
            teacher = collect_source_state(target_model, ids, keep_cache=False, offload=False).hidden
            traces.append((features, teacher))
            del source_cache
        if not traces:
            raise ValueError("Calibration needs nonempty fit prefixes")
        # Shared baseline with depth-specific intercept, fitted to full hidden
        # trajectories. Only its sufficient statistics survive this method.
        bx, by = [], []
        for features, teacher in traces:
            for l, (x, h) in enumerate(zip(features, teacher)):
                code = F.one_hot(torch.full(x.shape[:2], l, device=x.device), self.layers).to(x)
                bx.append(torch.cat((x, code), -1).flatten(0, 1))
                by.append(h.float().flatten(0, 1))
        x, y = torch.cat(bx), torch.cat(by)
        solution = _ridge(x, y, ridge).to(self.basis)
        self.baseline.weight.copy_(solution[:self.spec.width].T)
        self.baseline_bias.copy_(solution[self.spec.width:])
        self.baseline_gram.copy_(x.T@x)
        self.baseline_cross.copy_(x.T@y)
        self.baseline_energy.copy_(y.square().sum())
        self.baseline_count.fill_(y.numel())
        # Select bounded residual samples only AFTER fitting the baseline and
        # BEFORE any receiver finite-difference probe uses the latent basis.
        basis_started = time.perf_counter()
        indices = _basis_indices(x.shape[0], max_basis_samples, x.device)
        residuals = y[indices] - x[indices]@solution
        basis, basis_report = fit_residual_basis(residuals, self.basis,
            mode=self.spec.basis_mode, seed=self.spec.seed+2,
            max_samples=max_basis_samples, oversampling=oversampling,
            power_iterations=power_iterations)
        self.basis.copy_(basis)
        basis_report["available_residual_rows"] = x.shape[0]
        basis_report["residual_construction_matmul_flops"] = 2*len(indices)*x.shape[1]*self.hidden
        basis_report["seconds"] = time.perf_counter()-basis_started
        self.basis_fit_metrics.copy_(torch.tensor([
            basis_report["sampled_residual_energy"], basis_report["sampled_captured_energy"],
            basis_report["sampled_residual_energy_captured"], basis_report["seconds"]], device=self.basis.device))
        self.basis_fit_shape.copy_(torch.tensor([x.shape[0], len(indices), self.hidden,
            basis_report["range_width"], basis_report["numerical_rank_within_range"] if self.spec.basis_mode == "residual_pca" else -1,
            basis_report["orthogonal_completion_columns"], basis_report["known_range_projection_matmul_flops"]], device=self.basis.device))
        del bx, by, x, y, residuals
        closure_x, closure_y = [[] for _ in range(self.layers-1)], [[] for _ in range(self.layers-1)]
        leakage, total_response, fd_calls, block_tokens = 0., 0., 0, 0
        outside_energy = torch.zeros(self.layers-1, device=self.basis.device)
        estimated_fd_flops = 0
        for features, teacher in traces:
            n = features[0].shape[1]
            position = torch.arange(n, device=self.basis.device)
            mask = torch.zeros(n, n, device=self.basis.device, dtype=target_model.dtype)
            mask.masked_fill_(torch.ones(n, n, device=mask.device, dtype=torch.bool).triu(1), torch.finfo(mask.dtype).min)
            phases = target_model.model.rotary_emb(teacher[0], position[None])
            for l in range(self.layers-1):
                h = teacher[l]
                step = max(float(h.float().square().mean().sqrt()) * self.hidden**0.5 * relative_step, 1e-4)
                for _ in range(probes):
                    z = torch.randn(*h.shape[:2], self.spec.rank, generator=gen).to(self.basis)
                    z = F.normalize(z, dim=-1)
                    delta = (z@self.basis.T).to(h)
                    def block(value):
                        return target_model.model.layers[l](value, attention_mask=mask[None,None],
                            position_ids=position[None], cache_position=position,
                            position_embeddings=phases, use_cache=False)
                    response = (block(h + step*delta).float() - block(h - step*delta).float())/(2*step)
                    reduced = response@self.basis
                    remainder = response - reduced@self.basis.T
                    leakage += float(remainder.square().sum())
                    outside_energy[l] += remainder.square().sum()
                    total_response += float(response.square().sum())
                    closure_x[l].append(torch.cat((z, self.spatial_mix(z, features[l])), -1).flatten(0,1))
                    closure_y[l].append(reduced.flatten(0,1))
                    fd_calls += 2
                    block_tokens += 2*n
                    c = target_model.config
                    qwidth, kvwidth = c.num_attention_heads*c.head_dim, c.num_key_value_heads*c.head_dim
                    estimated_fd_flops += 2*(2*n*self.hidden*(2*qwidth+2*kvwidth)
                                              + 6*n*self.hidden*c.intermediate_size + 4*n*n*qwidth)
        for l in range(self.layers-1):
            x, y = torch.cat(closure_x[l]), torch.cat(closure_y[l])
            operator = _ridge(x, y, ridge).to(self.basis)
            self.closure_gram[l].copy_(x.T@x)
            self.closure_cross[l].copy_(x.T@y)
            self.closure_energy[l].copy_(y.square().sum())
            self.closure_count[l].fill_(y.numel())
            # Naive radial clipping of a dense ridge solution can destroy its
            # useful near-identity part. Search a bounded blend against stable
            # initialization using FIT closure error only, never validation.
            eye = torch.eye(self.spec.rank, device=self.basis.device)
            initial = torch.cat((eye*self.spec.rho*.8, eye*self.spec.rho*.1), 0)
            best_error, selected, selected_alpha = float("inf"), None, 0.
            for alpha in (0., .01, .03, .1, .3, 1.):
                candidate = initial + alpha*(operator-initial)
                p, q = _bounded(candidate[:self.spec.rank], candidate[self.spec.rank:], self.spec.rho)
                candidate = torch.cat((p,q), 0)
                error = float((x@candidate-y).square().sum())
                if error < best_error:
                    best_error, selected, selected_alpha = error, (p,q), alpha
            self.calibrated_local[l].copy_(selected[0])
            self.calibrated_spatial[l].copy_(selected[1])
            self.calibration_blend[l] = selected_alpha
        self.closure_outside_energy.copy_(outside_energy)
        self.local_delta.zero_()
        self.spatial_delta.zero_()
        # Teacher discrepancy forcing initialization. This is offline regression,
        # not an online teacher input, and its targets are discarded afterward.
        fx, fy = [], []
        for features, teacher in traces:
            zprev = torch.zeros(*features[0].shape[:2], self.spec.rank, device=self.basis.device)
            for l, (feature, h) in enumerate(zip(features, teacher)):
                desired = (h.float()-self.baseline(feature)-self.baseline_bias[l])@self.basis
                code = F.one_hot(torch.full(feature.shape[:2], l, device=feature.device), self.layers).to(feature)
                fx.append(torch.cat((feature, code), -1).flatten(0,1))
                fy.append((desired-zprev).flatten(0,1))
                if l+1 < self.layers:
                    zprev = self.transport(desired, feature, l)
        forcing = _ridge(torch.cat(fx), torch.cat(fy), ridge).to(self.basis)
        self.forcing.weight.copy_(forcing[:self.spec.width].T)
        self.forcing_bias.copy_(forcing[self.spec.width:])
        self.forcing_gain.fill_(1)
        prefix_tokens = sum(t[0][0].shape[1] for t in traces)
        self.calibration_counts.copy_(torch.tensor([len(traces), prefix_tokens, probes, fd_calls,
            block_tokens, prefix_tokens*self.layers, estimated_fd_flops], device=self.basis.device))
        result = dict(method="bounded central finite differences at native training-only B layer entrances",
                      rows=len(traces), prefix_tokens=prefix_tokens, probes_per_layer=probes,
                      source_prefills=len(traces), target_teacher_prefills=len(traces),
                      basis_fitting=basis_report,
                      receiver_fd_block_calls=fd_calls, receiver_fd_block_tokens=block_tokens,
                      fd_known_dense_matmul_flops=estimated_fd_flops,
                      other_calibration_flops="source/teacher prefills, ridge, sketches, projection and scans not included in FD-only estimate; all calibration wall time charged",
                      retained_teacher_trace_peak_bytes=sum(h.numel()*h.element_size() for _,teacher in traces for h in teacher),
                      outside_basis_response_energy_fraction=leakage/max(total_response, 1e-30),
                      regularization_loss=float(self.auxiliary_loss()),
                      selected_stable_blends=self.calibration_blend.tolist(),
                      seconds=time.perf_counter()-started,
                      local_linearization="teacher entrances only; no global fidelity or transformer contraction claim",
                      teacher_hidden_retained=False)
        return result


def build_bridge(source_model, target_model, settings):
    return ErrorTransportBridge(source_model.config, target_model.config, TransportSpec(**settings))
