"""Hard source-dependent routing and exact lazy reads of affine post-RoPE maps.

No target prefix K/V is constructed. Training uses a biased straight-through
estimator on expert *memory measures*, never a soft mixture of keys. Evaluation
keeps only compact route IDs and gathers the selected source positions.
"""
from contextlib import contextmanager
import math
from dataclasses import dataclass, replace
from types import MethodType

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint
from transformers.models.qwen3.modeling_qwen3 import apply_rotary_pos_emb


@dataclass(frozen=True)
class RoutedState:
    source_cache: tuple
    routes: tuple  # per layer [batch, target KV head, prefix position], int16
    gates: tuple | None  # training only: hard forward, soft backward
    native_tail: tuple  # native post-RoPE K/V only, never the transferred prefix
    prefix_length: int
    tail_length: int = 0


def _bytes(tensors):
    return sum(t.numel() * t.element_size() for t in tensors)


def _require_frozen(model):
    if model.training or any(p.requires_grad for p in model.parameters()):
        raise ValueError("Freeze and eval the language models before using the bridge")


def lazy_affine_attention(query, source_key, source_value, routes, source_heads,
                          key_maps, key_bias, value_maps, value_bias,
                          native_key, native_value, *, query_positions,
                          prefix_positions=None, native_positions=None,
                          scaling=None, gates=None):
    """Exact hard-routed affine attention; all tensors remain differentiable.

    query: [B,Hq,T,Dt]; source K/V: [B,Hs,N,Ds]; maps: [Hkv,E,Ds,Dt].
    A row-vector convention is used: target_key = source_key @ key_map + bias.
    All groups and native entries share one stable normalization per query.
    With gates, forward values are hard one-hot but gradients use soft routing.
    Scores are temporary; no [B,Hkv,N,Dt] translated K/V is ever allocated.
    """
    batch, query_heads, tokens, target_dim = query.shape
    kv_heads, experts = source_heads.shape
    if query_heads % kv_heads:
        raise ValueError("Query heads must be divisible by target KV heads (GQA)")
    groups = query_heads // kv_heads
    length, native_length = source_key.shape[-2], native_key.shape[-2]
    scaling = target_dim ** -0.5 if scaling is None else scaling
    device = query.device
    prefix_positions = (torch.arange(length, device=device) if prefix_positions is None
                        else prefix_positions.to(device))
    native_positions = (torch.arange(length, length + native_length, device=device)
                        if native_positions is None else native_positions.to(device))
    if query_positions.ndim == 1:
        query_positions = query_positions[None].expand(batch, -1)
    outputs = []
    # Batch loops allow physically gathered groups of different lengths without
    # padding them into a translated target-head prefix cache.
    for b in range(batch):
        head_outputs = []
        for h in range(kv_heads):
            q = query[b, h * groups:(h + 1) * groups] * scaling
            records = []
            for e in range(experts):
                index = (torch.arange(length, device=device) if gates is not None else
                         torch.nonzero(routes[b, h] == e, as_tuple=False).flatten())
                if index.numel() == 0:
                    continue
                source_h = int(source_heads[h, e])
                sk = source_key[b, source_h].index_select(0, index)
                sv = source_value[b, source_h].index_select(0, index)
                pulled_query = q @ key_maps[h, e].transpose(-1, -2)
                scores = pulled_query @ sk.transpose(0, 1)
                scores = scores + (q @ key_bias[h, e])[..., None]
                allowed = prefix_positions[index][None, :] <= query_positions[b, :, None]
                scores = scores.masked_fill(~allowed[None], -torch.inf)
                gate = None if gates is None else gates[b, h, index, e]
                records.append((e, scores, sv, gate))
            nk, nv = native_key[b, h], native_value[b, h]
            native_scores = q @ nk.transpose(0, 1)
            allowed = native_positions[None, :] <= query_positions[b, :, None]
            native_scores = native_scores.masked_fill(~allowed[None], -torch.inf)
            maxima = [(s if gate is None else s.masked_fill(gate[None, None, :] == 0, -torch.inf)).amax(-1)
                      for _, s, _, gate in records]
            if native_length:
                maxima.append(native_scores.amax(-1))
            if not maxima:
                raise ValueError("Attention requires a nonempty visible memory")
            # Normalize by the maximum of ACTUALLY selected entries. An
            # unselected extreme expert must not underflow the hard partition.
            # Detaching this common shift preserves the attention derivative.
            shift = torch.stack(maxima).amax(0).detach()
            if not torch.isfinite(shift).all():
                raise ValueError("Every query must have at least one visible entry")
            denominator = torch.zeros_like(shift)
            numerator = torch.zeros_like(q)
            for e, scores, sv, gate in records:
                relative = scores - shift[..., None]
                if gate is not None:
                    # Forward inactive mass is exactly zero. Clip only its ST
                    # response derivative to avoid inf*0 for extreme unselected
                    # experts; active exponents are <= 0 and remain untouched.
                    cap = math.log(torch.finfo(scores.dtype).max) / 4
                    relative = torch.where(gate[None, None, :] != 0, relative,
                                           relative.clamp(max=cap))
                weights = torch.exp(relative)
                if gate is not None:
                    weights = weights * gate[None, None, :]
                mass = weights.sum(-1)
                # Pool in source coordinates FIRST; map once per query/group.
                pooled = weights @ sv
                numerator = numerator + pooled @ value_maps[h, e] + mass[..., None] * value_bias[h, e]
                denominator = denominator + mass
            if native_length:
                weights = torch.exp(native_scores - shift[..., None])
                numerator = numerator + weights @ nv
                denominator = denominator + weights.sum(-1)
            head_outputs.append(numerator / denominator[..., None])
        outputs.append(torch.cat(head_outputs, dim=0))
    return torch.stack(outputs)


class RoutedLazyBridge(nn.Module):
    def __init__(self, source_config, target_config, settings=None):
        super().__init__()
        settings = dict(settings or {})
        for c in (source_config, target_config):
            if c.model_type != "qwen3" or c.use_sliding_window or any(
                    kind != "full_attention" for kind in c.layer_types):
                raise ValueError("Only dense Qwen3 is supported")
        self.source_layers = source_config.num_hidden_layers
        self.target_layers = target_config.num_hidden_layers
        self.source_heads = source_config.num_key_value_heads
        self.target_heads = target_config.num_key_value_heads
        self.query_heads = target_config.num_attention_heads
        self.source_dim = source_config.head_dim
        self.target_dim = target_config.head_dim
        self.experts = int(settings.get("experts_per_head", min(4, self.source_heads)))
        self.temperature = float(settings.get("router_temperature", 1.0))
        self.checkpoint_reader = bool(settings.get("checkpoint_reader", True))
        if not 1 <= self.experts <= min(self.source_heads, 32767) or self.temperature <= 0:
            raise ValueError("Invalid expert count or router temperature")
        if self.query_heads % self.target_heads:
            raise ValueError("Invalid target GQA head counts")
        # Each expert has one architectural source head; K and V share it.
        heads = (torch.arange(self.target_heads)[:, None] + torch.arange(self.experts)[None]) % self.source_heads
        self.register_buffer("expert_source_heads", heads.repeat(self.target_layers, 1, 1))
        layers = torch.linspace(0, self.source_layers - 1, self.target_layers).round().long()
        self.register_buffer("source_layer_ids", layers)
        shape = (self.target_layers, self.target_heads, self.experts)
        identity = torch.eye(self.source_dim, self.target_dim).expand(*shape, -1, -1)
        self.key_maps = nn.Parameter(identity.clone() + torch.randn(*identity.shape) * 0.005)
        self.value_maps = nn.Parameter(identity.clone() + torch.randn(*identity.shape) * 0.005)
        self.key_bias = nn.Parameter(torch.zeros(*shape, self.target_dim))
        self.value_bias = nn.Parameter(torch.zeros(*shape, self.target_dim))
        self.router_weight = nn.Parameter(torch.randn(*shape, 2 * self.source_dim) * 0.02)
        self.router_bias = nn.Parameter(torch.zeros(*shape))

    def compile(self, source_cache, source_model, target_model, prefix_ids):
        _require_frozen(source_model)
        _require_frozen(target_model)
        if len(source_cache) != self.source_layers:
            raise ValueError("Expected every source cache layer")
        n = source_cache[0][0].shape[-2]
        if n < 1 or len(prefix_ids) != n:
            raise ValueError("Prefix IDs must match a nonempty source cache")
        device, dtype = self.key_maps.device, self.key_maps.dtype
        batch = source_cache[0][0].shape[0]
        for k, v in source_cache:
            expected = (batch, self.source_heads, n, self.source_dim)
            if k.shape != expected or v.shape != expected or k.device != device or k.dtype != dtype:
                raise ValueError("Source cache shape/device/dtype must match the bridge")
        # Detach frozen A's cache; retain its physical storage without copies.
        cache = tuple((k.detach(), v.detach()) for k, v in source_cache)
        routes, gates = [], []
        training_estimator = self.training and torch.is_grad_enabled()
        for l in range(self.target_layers):
            k, v = cache[int(self.source_layer_ids[l])]
            heads = self.expert_source_heads[l]
            # Group router dot products by source head. This avoids retaining
            # an H*E-fold copy of source features in autograd at every B layer.
            # Each expert still scores only its own fixed source head's K/V.
            flat_heads = heads.flatten()
            weights = self.router_weight[l].reshape(-1, 2 * self.source_dim)
            biases = self.router_bias[l].flatten()
            score_columns = [None] * flat_heads.numel()
            for source_h in range(self.source_heads):
                selected = torch.nonzero(flat_heads == source_h, as_tuple=False).flatten()
                if not selected.numel():
                    continue
                selected_weights = weights.index_select(0, selected)
                values = F.linear(k[:, source_h], selected_weights[:, :self.source_dim],
                                  biases.index_select(0, selected))
                values = values + F.linear(v[:, source_h], selected_weights[:, self.source_dim:])
                for column, expert_index in enumerate(selected.tolist()):
                    score_columns[expert_index] = values[..., column]
            scores = torch.stack(score_columns, -1).reshape(batch, n, self.target_heads, self.experts)
            scores = scores.transpose(1, 2)
            route = scores.argmax(-1)
            routes.append(route.to(torch.int16))
            if training_estimator:
                soft = (scores / self.temperature).softmax(-1)
                hard = F.one_hot(route, self.experts).to(soft)
                gates.append(hard + (soft - soft.detach()))
        empty = tuple((torch.empty(batch, self.target_heads, 0, self.target_dim, device=device, dtype=dtype),
                       torch.empty(batch, self.target_heads, 0, self.target_dim, device=device, dtype=dtype))
                      for _ in range(self.target_layers))
        return RoutedState(cache, tuple(routes), tuple(gates) if training_estimator else None, empty, n)

    @contextmanager
    def _reader_scope(self, target_model, state, positions, next_tail):
        restored = []
        try:
            for l, layer in enumerate(target_model.model.layers):
                attn = layer.self_attn
                had_instance_forward = "forward" in attn.__dict__
                old_forward = attn.__dict__.get("forward")
                restored.append((attn, had_instance_forward, old_forward))

                def forward(module, hidden_states, position_embeddings, attention_mask=None,
                            past_key_values=None, cache_position=None, _l=l, **kwargs):
                    shape = (*hidden_states.shape[:-1], -1, module.head_dim)
                    q = module.q_norm(module.q_proj(hidden_states).view(shape)).transpose(1, 2)
                    k = module.k_norm(module.k_proj(hidden_states).view(shape)).transpose(1, 2)
                    v = module.v_proj(hidden_states).view(shape).transpose(1, 2)
                    q, k = apply_rotary_pos_emb(q, k, *position_embeddings)
                    old_k, old_v = state.native_tail[_l]
                    k, v = torch.cat((old_k, k), -2), torch.cat((old_v, v), -2)
                    next_tail[_l] = (k, v)
                    sk, sv = state.source_cache[int(self.source_layer_ids[_l])]
                    def read(query, native_key, native_value):
                        return lazy_affine_attention(
                            query, sk, sv, state.routes[_l], self.expert_source_heads[_l],
                            self.key_maps[_l], self.key_bias[_l], self.value_maps[_l], self.value_bias[_l],
                            native_key, native_value, query_positions=positions, scaling=module.scaling,
                            gates=None if state.gates is None else state.gates[_l])

                    # Only the pure reader is recomputed in backward. No patched
                    # Qwen forward is replayed after the scope has been restored.
                    if self.checkpoint_reader and self.training and torch.is_grad_enabled():
                        out = checkpoint(read, q, k, v, use_reentrant=False)
                    else:
                        out = read(q, k, v)
                    out = out.transpose(1, 2).reshape(*hidden_states.shape[:-1], -1).contiguous()
                    return module.o_proj(out), None

                attn.forward = MethodType(forward, attn)
            yield
        finally:
            for attn, had, old in reversed(restored):
                if had:
                    attn.forward = old
                else:
                    delattr(attn, "forward")

    def continue_logits(self, target_model, ids, state, last_only=False):
        _require_frozen(target_model)
        if target_model.config.num_hidden_layers != self.target_layers:
            raise ValueError("Receiver layers differ from this bridge")
        if getattr(target_model, "is_gradient_checkpointing", False):
            raise ValueError("Disable target gradient checkpointing: scoped readers cannot be replayed after restoration")
        device = self.key_maps.device
        ids = torch.as_tensor(ids, dtype=torch.long, device=device)
        if ids.ndim == 1:
            ids = ids[None]
        if ids.ndim != 2 or ids.shape[0] != state.source_cache[0][0].shape[0] or ids.shape[1] < 1:
            raise ValueError("Expected nonempty [batch,tokens] continuation IDs")
        start = state.prefix_length + state.tail_length
        positions = torch.arange(start, start + ids.shape[1], device=device)
        next_tail = [None] * self.target_layers
        # The model mask is bypassed only inside patched readers, which apply
        # causal masks using full logical positions, including the virtual prefix.
        with self._reader_scope(target_model, state, positions, next_tail):
            out = target_model(input_ids=ids, use_cache=False,
                               position_ids=positions[None].expand(ids.shape[0], -1),
                               cache_position=positions, attention_mask={"full_attention": None},
                               logits_to_keep=1 if last_only else 0)
        if any(pair is None for pair in next_tail):
            raise RuntimeError("Every target layer must run the scoped lazy reader")
        return out.logits, replace(state, native_tail=tuple(next_tail), tail_length=state.tail_length + ids.shape[1])

    def diagnostics(self, state):
        batch = state.source_cache[0][0].shape[0]
        n, tail = state.prefix_length, state.tail_length
        source_bytes = _bytes(t for pair in state.source_cache for t in pair)
        route_bytes = _bytes(state.routes)
        gate_bytes = 0 if state.gates is None else _bytes(state.gates)
        tail_bytes = _bytes(t for pair in state.native_tail for t in pair)
        adapter_bytes = _bytes(self.parameters()) + _bytes(self.buffers())
        # Forward-only matmul equivalents. Elementwise router scoring is charged
        # as a dot product, although the implementation uses multiply/reduce.
        router_flops = 4 * batch * n * self.target_layers * self.target_heads * self.experts * self.source_dim
        per_query = 0
        nonempty = 0
        g = self.query_heads // self.target_heads
        for routes in state.routes:
            for b in range(batch):
                for h in range(self.target_heads):
                    active = self.experts if state.gates is not None else int(torch.unique(routes[b, h]).numel())
                    nonempty += active
                    positions = n * self.experts if state.gates is not None else n
                    per_query += 4 * g * positions * self.source_dim
                    per_query += active * (4 * g * self.source_dim * self.target_dim + 2 * g * self.target_dim)
                    per_query += 4 * g * tail * self.target_dim
        return dict(architecture="routed_lazy", represented_prefix_length=n,
                    native_tail_length=tail, materialized_target_prefix_bytes=0,
                    source_cache_bytes=source_bytes, route_id_bytes=route_bytes,
                    training_gate_bytes=gate_bytes, native_tail_bytes=tail_bytes,
                    retained_state_tensor_bytes=source_bytes + route_bytes + gate_bytes + tail_bytes,
                    adapter_parameter_and_buffer_bytes=adapter_bytes,
                    routing=dict(experts_per_target_head=self.experts, route_dtype="int16",
                                 hard_deployment=True, shared_key_value_route=True,
                                 nonempty_groups=nonempty, estimator="clipped straight-through softmax memory-measure gates",
                                 compile_score_dot_flops=router_flops,
                                 training_scores_all_experts=state.gates is not None,
                                 checkpoint_reader=self.checkpoint_reader),
                    costs=dict(known_one_query_reader_matmul_flops_at_current_tail=per_query,
                               includes="query pullback, key bias dot, source scores/pooling, value map, native tail",
                               excludes="Qwen projections/MLPs, elementwise softmax/exp/masks, gathers, Python grouping, allocator and backward",
                               unavailable_total_flops=True),
                    deployment_source_replay_tokens=0, deployment_target_prefix_tokens=0,
                    caveats=["Retains all original source cache layers; no source-memory compression claim",
                             "Training autograd saved tensors and transient score/gather workspaces are not included in retained state bytes",
                             "Scoped reader patches are synchronous and not safe for concurrent forwards on the same target model"])


def build_bridge(source_model, target_model, settings):
    _require_frozen(source_model)
    _require_frozen(target_model)
    return RoutedLazyBridge(source_model.config, target_model.config, settings)
