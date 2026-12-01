"""Gold-QA adapter for an unchanged all-head post-RoPE affine map.

The training reader factors the *same* dense map through the query and pooled
values. It sums all source-head key contributions BEFORE a single attention
normalization with B's native tail. No B-format document cache is constructed.
This training representation is not the serving-cost baseline: use materialize()
and ordinary B attention to measure dense translation/deployment separately.
"""
from contextlib import contextmanager
from dataclasses import dataclass, replace
from pathlib import Path
import sys
from types import MethodType

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint
from transformers.models.qwen3.modeling_qwen3 import apply_rotary_pos_emb

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from cis6200_llm_research.handoff.architecture_routed_lazy import _require_frozen


@dataclass(frozen=True)
class DenseQAState:
    source_cache: tuple
    native_tail: tuple
    prefix_length: int
    tail_length: int = 0


def _dense_blocks(weight, bias, source_heads, source_dim, target_heads, target_dim):
    """View existing AffineMap dense weights without copying parameters."""
    weight = weight.reshape(source_heads * source_dim, target_heads * target_dim)
    return (weight.reshape(source_heads, source_dim, target_heads, target_dim)
            .permute(2, 0, 1, 3), bias.reshape(target_heads, target_dim))


def materialize_dense_layer(source_key, source_value, key_weight, key_bias,
                            value_weight, value_bias, target_heads, target_dim):
    """Batched ordinary dense affine translation, useful as a parity oracle."""
    _, hs, _, ds = source_key.shape
    km, kb = _dense_blocks(key_weight, key_bias, hs, ds, target_heads, target_dim)
    vm, vb = _dense_blocks(value_weight, value_bias, hs, ds, target_heads, target_dim)
    return (torch.einsum("bsnf,hsfd->bhnd", source_key, km) + kb[None, :, None],
            torch.einsum("bsnf,hsfd->bhnd", source_value, vm) + vb[None, :, None])


def dense_affine_attention(query, source_key, source_value, key_weight, key_bias,
                           value_weight, value_bias, native_key, native_value, *,
                           query_positions, prefix_positions=None,
                           native_positions=None, scaling=None):
    """Exact factorization of materialized dense affine prefix attention.

    query [B,Hq,T,Dt], source K/V [B,Hs,N,Ds], native K/V [B,Hkv,R,Dt].
    Weights use existing PostRopeMap [1,Hs*Ds,Hkv*Dt] row-vector layout;
    biases [1,1,Hkv*Dt]. Unbatched flattened views of those are also accepted.
    GQA, irregular logical positions, and the native causal tail are supported.
    All tensor arguments (including source cache in tests) are differentiable.
    """
    batch, hq, tokens, dt = query.shape
    hs, n, ds = source_key.shape[1:]
    h, r = native_key.shape[1:3]
    if hq % h or source_value.shape != source_key.shape:
        raise ValueError("Invalid GQA or source K/V shapes")
    if native_value.shape != native_key.shape or native_key.shape[0] != batch:
        raise ValueError("Native K/V shape mismatch")
    g = hq // h
    km, kb = _dense_blocks(key_weight, key_bias, hs, ds, h, dt)
    vm, vb = _dense_blocks(value_weight, value_bias, hs, ds, h, dt)
    q = query.reshape(batch, h, g, tokens, dt) * (dt ** -.5 if scaling is None else scaling)
    pulled = torch.einsum("bhgtd,hsfd->bhgtsf", q, km)
    scores = torch.einsum("bhgtsf,bsnf->bhgtn", pulled, source_key)
    scores = scores + torch.einsum("bhgtd,hd->bhgt", q, kb)[..., None]
    qp = query_positions.to(query.device)
    if qp.ndim == 1:
        qp = qp[None].expand(batch, -1)
    pp = (torch.arange(n, device=query.device) if prefix_positions is None
          else prefix_positions.to(query.device))
    np = (torch.arange(n, n + r, device=query.device) if native_positions is None
          else native_positions.to(query.device))
    prefix_allowed = pp[None, None, :] <= qp[:, :, None]
    native_allowed = np[None, None, :] <= qp[:, :, None]
    if not torch.all(prefix_allowed.any(-1) | native_allowed.any(-1)):
        raise ValueError("Every query must have at least one visible entry")
    scores = scores.masked_fill(~prefix_allowed[:, None, None], -torch.inf)
    ns = torch.einsum("bhgtd,bhrd->bhgtr", q, native_key)
    ns = ns.masked_fill(~native_allowed[:, None, None], -torch.inf)
    weights = torch.cat((scores, ns), -1).softmax(-1)
    w, nw = weights[..., :n], weights[..., n:]
    pooled = torch.einsum("bhgtn,bsnf->bhgtsf", w, source_value)
    result = torch.einsum("bhgtsf,hsfd->bhgtd", pooled, vm)
    result = result + w.sum(-1)[..., None] * vb[None, :, None, None]
    result = result + torch.einsum("bhgtr,bhrd->bhgtd", nw, native_value)
    return result.reshape(batch, hq, tokens, dt)


class DenseQABridge(nn.Module):
    """Wrap an existing dense PostRopeMap; language models must be frozen/eval.

    compile() retains detached A cache references, not translated prefix tensors.
    continue_logits() has the same call/return convention as RoutedLazyBridge.
    Only the pure attention reader is checkpointed: model-wide checkpointing is
    forbidden because scoped attention patches are restored before backward.
    """
    def __init__(self, mapper, source_config, target_config, checkpoint_reader=True):
        super().__init__()
        for config in (source_config, target_config):
            if config.model_type != "qwen3" or config.use_sliding_window or any(
                    kind != "full_attention" for kind in config.layer_types):
                raise ValueError("Only dense Qwen3 is supported")
        self.mapper = mapper
        self.source_layers = source_config.num_hidden_layers
        self.target_layers = target_config.num_hidden_layers
        self.source_heads = source_config.num_key_value_heads
        self.source_dim = source_config.head_dim
        self.target_heads = target_config.num_key_value_heads
        self.target_dim = target_config.head_dim
        self.query_heads = target_config.num_attention_heads
        self.checkpoint_reader = bool(checkpoint_reader)
        if mapper.layout != "dense" or len(mapper.supports) != self.target_layers:
            raise ValueError("Expected an all-head dense map for every target layer")
        if mapper.heads != self.target_heads or mapper.dim != self.target_dim:
            raise ValueError("Mapper output geometry differs from target")
        if any(len(s) != 1 or not 0 <= s[0] < self.source_layers for s in mapper.supports):
            raise ValueError("This reader requires one source layer per target layer")
        if self.query_heads % self.target_heads:
            raise ValueError("Invalid target GQA counts")
        for w, b in zip(mapper.weights, mapper.biases):
            if w.shape != (1, self.source_heads * self.source_dim,
                           self.target_heads * self.target_dim) or b.numel() != self.target_heads * self.target_dim:
                raise ValueError("Dense mapper input/output geometry mismatch")

    def compile(self, source_cache, source_model, target_model, prefix_ids):
        _require_frozen(source_model)
        _require_frozen(target_model)
        if len(source_cache) != self.source_layers:
            raise ValueError("Expected every source layer")
        n = source_cache[0][0].shape[-2]
        batch = source_cache[0][0].shape[0]
        if n < 1 or len(prefix_ids) != n:
            raise ValueError("Prefix IDs must match a nonempty source cache")
        first = self.mapper.weights[0]
        for k, v in source_cache:
            shape = (batch, self.source_heads, n, self.source_dim)
            if k.shape != shape or v.shape != shape or any(
                    x.device != first.device or x.dtype != first.dtype for x in (k, v)):
                raise ValueError("Source cache shape/device/dtype must match mapper")
        detached = tuple((k.detach(), v.detach()) for k, v in source_cache)
        empty = tuple((first.new_empty(batch, self.target_heads, 0, self.target_dim),
                       first.new_empty(batch, self.target_heads, 0, self.target_dim))
                      for _ in range(self.target_layers))
        return DenseQAState(detached, empty, n)

    def _reader(self, layer, state, positions, scaling):
        """Bind each layer in its own closure, also used by backward replay."""
        sk, sv = state.source_cache[self.mapper.supports[layer][0]]
        kw, vw = self.mapper.weights[2 * layer:2 * layer + 2]
        kb, vb = self.mapper.biases[2 * layer:2 * layer + 2]
        def read(query, native_key, native_value):
            return dense_affine_attention(query, sk, sv, kw, kb, vw, vb,
                native_key, native_value, query_positions=positions, scaling=scaling)
        return read

    @contextmanager
    def _reader_scope(self, target_model, state, positions, next_tail):
        restored = []
        try:
            for layer_index, layer in enumerate(target_model.model.layers):
                attn = layer.self_attn
                had = "forward" in attn.__dict__
                old = attn.__dict__.get("forward")
                restored.append((attn, had, old))
                read = self._reader(layer_index, state, positions, attn.scaling)
                def forward(module, hidden_states, position_embeddings, attention_mask=None,
                            past_key_values=None, cache_position=None, _l=layer_index,
                            _read=read, **kwargs):
                    shape = (*hidden_states.shape[:-1], -1, module.head_dim)
                    q = module.q_norm(module.q_proj(hidden_states).view(shape)).transpose(1, 2)
                    k = module.k_norm(module.k_proj(hidden_states).view(shape)).transpose(1, 2)
                    v = module.v_proj(hidden_states).view(shape).transpose(1, 2)
                    q, k = apply_rotary_pos_emb(q, k, *position_embeddings)
                    old_k, old_v = state.native_tail[_l]
                    k, v = torch.cat((old_k, k), -2), torch.cat((old_v, v), -2)
                    next_tail[_l] = (k, v)
                    if self.checkpoint_reader and self.training and torch.is_grad_enabled():
                        out = checkpoint(_read, q, k, v, use_reentrant=False)
                    else:
                        out = _read(q, k, v)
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
            raise ValueError("Target layer count mismatch")
        if getattr(target_model, "is_gradient_checkpointing", False):
            raise ValueError("Disable target gradient checkpointing with scoped readers")
        device = self.mapper.weights[0].device
        ids = torch.as_tensor(ids, dtype=torch.long, device=device)
        if ids.ndim == 1:
            ids = ids[None]
        if ids.ndim != 2 or ids.shape[0] != state.source_cache[0][0].shape[0] or ids.shape[1] < 1:
            raise ValueError("Expected nonempty [batch,tokens] IDs")
        start = state.prefix_length + state.tail_length
        positions = torch.arange(start, start + ids.shape[1], device=device)
        next_tail = [None] * self.target_layers
        with self._reader_scope(target_model, state, positions, next_tail):
            out = target_model(input_ids=ids, use_cache=False,
                position_ids=positions[None].expand(ids.shape[0], -1), cache_position=positions,
                attention_mask={"full_attention": None}, logits_to_keep=1 if last_only else 0)
        if any(pair is None for pair in next_tail):
            raise RuntimeError("Every layer must execute its dense reader")
        return out.logits, replace(state, native_tail=tuple(next_tail),
                                  tail_length=state.tail_length + ids.shape[1])

    def materialize(self, state):
        """Construct ordinary mapped B prefix (and native tail, if present)."""
        result = []
        for layer in range(self.target_layers):
            sk, sv = state.source_cache[self.mapper.supports[layer][0]]
            kw, vw = self.mapper.weights[2 * layer:2 * layer + 2]
            kb, vb = self.mapper.biases[2 * layer:2 * layer + 2]
            k, v = materialize_dense_layer(sk, sv, kw, kb, vw, vb,
                                           self.target_heads, self.target_dim)
            nk, nv = state.native_tail[layer]
            result.append((torch.cat((k, nk), -2), torch.cat((v, nv), -2)))
        return tuple(result)

    def diagnostics(self, state):
        def size(items):
            return sum(x.numel() * x.element_size() for x in items)
        batch = state.source_cache[0][0].shape[0]
        n, d, s, h = state.prefix_length, self.source_dim, self.source_heads, self.target_heads
        scalar_bytes = self.mapper.weights[0].element_size()
        # FLOPs describe matrix contractions only; no speedup is inferred.
        per_query = self.target_layers * (4 * batch * self.query_heads * s * d * self.target_dim
                     + 4 * batch * self.query_heads * n * s * d)
        return dict(representation="factorized_dense_training_reader",
            source_cache_bytes=size(x for pair in state.source_cache for x in pair),
            native_tail_bytes=size(x for pair in state.native_tail for x in pair),
            adapter_parameter_bytes=size(self.parameters()), translated_prefix_bytes_retained=0,
            hypothetical_materialized_prefix_bytes=2 * batch * self.target_layers * h * n * self.target_dim * scalar_bytes,
            materialization_matmul_flops=2 * batch * n * sum(w.numel() for w in self.mapper.weights),
            factorized_reader_matmul_flops_per_query=per_query,
            cost_scope="Training representation; benchmark dense deployment using materialize + ordinary B attention")


def gold_qa_objective(bridge, source_model, target_model, row, source_cache):
    """Answer+EOS cross entropy only; caller supplies gold_ids including EOS."""
    if not row["gold_ids"] or not row["suffix_ids"]:
        raise ValueError("Need nonempty suffix and gold token labels")
    state = bridge.compile(source_cache, source_model, target_model, row["prefix_ids"])
    logits, _ = bridge.continue_logits(target_model,
        row["suffix_ids"] + row["gold_ids"][:-1], state)
    selected = logits[:, len(row["suffix_ids"]) - 1:]
    labels = torch.as_tensor(row["gold_ids"], dtype=torch.long, device=logits.device)
    labels = labels[None].expand(logits.shape[0], -1)
    return F.cross_entropy(selected.reshape(-1, selected.shape[-1]), labels.reshape(-1)), selected
