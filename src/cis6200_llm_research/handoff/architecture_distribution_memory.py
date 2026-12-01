"""Source-cache compiler and exact MGF reader for a continuous memory surrogate.

No target-prefix token cache is synthesized. Exactness refers to the represented
Gaussian measure, never to a finite/native B cache. Dense frozen Qwen3 only.
"""
from contextlib import contextmanager
from dataclasses import dataclass, fields, replace
from types import MethodType

import torch
from torch import nn
from torch.nn import functional as F
from transformers.models.qwen3.modeling_qwen3 import apply_rotary_pos_emb

from .models import prefill


@dataclass(frozen=True)
class GaussianMemory:
    mass: torch.Tensor                 # [batch, kv_head, component], token counts
    key_mean: torch.Tensor             # [..., D], already post-RoPE coordinates
    value_mean: torch.Tensor
    key_diag: torch.Tensor             # strictly positive diagonal
    key_factor: torch.Tensor           # [..., D, rank]
    value_left: torch.Tensor           # [..., D, rank]
    value_right: torch.Tensor          # [..., rank, D]; conditional slope = left @ right
    exception_key: torch.Tensor        # [batch, kv_head, E, D]
    exception_value: torch.Tensor


@dataclass(frozen=True)
class DistributionState:
    layers: tuple[GaussianMemory, ...]
    prefix_length: int
    native_tail: tuple[tuple[torch.Tensor, torch.Tensor], ...]
    source_cache_input_bytes: int = 0
    compiler_matmul_flops: int = 0
    compiler_temporary_tensor_bytes_estimate: int = 0

    @property
    def native_length(self):
        return self.native_tail[0][0].shape[-2]


def _repeat(x, groups):
    return x.repeat_interleave(groups, dim=1) if groups != 1 else x


def gaussian_attention(query, memory, native_key=None, native_value=None, native_allowed=None):
    """Read scaled queries [B,Hq,T,D] with one shared partition function.

    Sigma_kk = diag(d) + UU^T. V|K has mean mu_v + LR(K-mu_k)
    and independent I noise, hence Sigma_vk = LR Sigma_kk is always valid.
    Covariance need not be materialized, and no Gaussian samples are drawn.
    """
    groups = query.shape[1] // memory.mass.shape[1]
    if groups < 1 or query.shape[1] % memory.mass.shape[1]:
        raise ValueError("Query heads must be divisible by KV heads")
    mass, mk, mv, diag, u, left, right, ek, ev = (
        _repeat(getattr(memory, f.name), groups) for f in fields(memory))
    # Analytic exponentially tilted mean: mu_v + Sigma_vk q.
    uq = torch.einsum("bhtd,bhmdr->bhtmr", query, u)
    sigma_q = query.unsqueeze(-2) * diag.unsqueeze(-3) + torch.einsum("bhtmr,bhmdr->bhtmd", uq, u)
    quadratic = (query.unsqueeze(-2) * sigma_q).sum(-1)
    bulk_logz = (torch.einsum("bhtd,bhmd->bhtm", query, mk) + 0.5 * quadratic
                 + mass.log().unsqueeze(-2))
    tilt = torch.einsum("bhmrd,bhtmd->bhtmr", right, sigma_q)
    bulk_mean = mv.unsqueeze(-3) + torch.einsum("bhmdr,bhtmr->bhtmd", left, tilt)
    logs = [bulk_logz]
    if ek.shape[-2]:
        logs.append(torch.einsum("bhtd,bhed->bhte", query, ek))
    if native_key is not None and native_key.shape[-2]:
        nk, nv = _repeat(native_key, groups), _repeat(native_value, groups)
        native_scores = query @ nk.transpose(-1, -2)
        if native_allowed is not None:
            native_scores = native_scores.masked_fill(~native_allowed, -torch.inf)
        logs.append(native_scores)
    logz = torch.cat(logs, -1)
    # Stable log-sum-exp, including count masses, exceptions and native entries.
    log_partition = torch.logsumexp(logz, dim=-1, keepdim=True)
    weights = (logz - log_partition).exp()
    components = mass.shape[-1]
    output = (weights[..., :components, None] * bulk_mean).sum(-2)
    offset = components
    if ek.shape[-2]:
        output = output + weights[..., offset:offset+ek.shape[-2]] @ ev
        offset += ek.shape[-2]
    if native_key is not None and native_key.shape[-2]:
        output = output + weights[..., offset:] @ nv
    return output


class DistributionBridge(nn.Module):
    def __init__(self, source_config, target_config, settings=None):
        super().__init__()
        s = dict(settings or {})
        unknown = set(s) - {"components", "exceptions", "rank", "width", "min_variance", "max_variance"}
        if unknown:
            raise ValueError(f"Unknown distribution settings: {sorted(unknown)}")
        self.components, self.exceptions = s.get("components", 8), s.get("exceptions", 8)
        self.rank, self.width = s.get("rank", 4), s.get("width", 128)
        self.min_variance, self.max_variance = s.get("min_variance", 1e-4), s.get("max_variance", 2.0)
        for name in ("components", "rank", "width"):
            if type(getattr(self, name)) is not int or getattr(self, name) < 1:
                raise ValueError(f"{name} must be a positive integer")
        if not 1 <= self.components <= 64 or not 1 <= self.rank <= 16 or not 1 <= self.width <= 1024:
            raise ValueError("Budgets require components <= 64, rank <= 16, width <= 1024")
        if type(self.exceptions) is not int or not 0 <= self.exceptions <= 64:
            raise ValueError("exceptions must be an integer in [0, 64]")
        if not 0 < self.min_variance < self.max_variance:
            raise ValueError("Require 0 < min_variance < max_variance")
        for c in (source_config, target_config):
            if c.model_type != "qwen3" or c.use_sliding_window or any(
                    t != "full_attention" for t in c.layer_types):
                raise ValueError("Only dense Qwen3 is supported")
        self.source_layers = source_config.num_hidden_layers
        self.layers = target_config.num_hidden_layers
        self.heads, self.dim = target_config.num_key_value_heads, target_config.head_dim
        self.query_heads = target_config.num_attention_heads
        self.input_width = 2 * source_config.num_key_value_heads * source_config.head_dim
        if self.rank > self.dim:
            raise ValueError("rank must not exceed target head dimension")
        self.encoder = nn.Sequential(nn.Linear(self.input_width, self.width), nn.SiLU(),
                                     nn.Linear(self.width, self.width), nn.SiLU())
        self.layer_embedding = nn.Parameter(torch.randn(self.layers, self.width) * 0.02)
        self.head_embedding = nn.Parameter(torch.randn(self.heads, self.width) * 0.02)
        self.component_queries = nn.Parameter(torch.randn(self.heads, self.components, self.width) * 0.02)
        self.parameter_width = 1 + self.dim * (3 + 3 * self.rank)
        # Include pooled feature dispersion, not only a mean, in the compiler.
        self.bulk_decoder = nn.Sequential(nn.Linear(2 * self.width, self.width), nn.SiLU(),
                                          nn.Linear(self.width, self.parameter_width))
        self.exception_decoder = nn.Linear(self.width, self.heads * 2 * self.dim)
        self.register_buffer("calibration_steps", torch.zeros((), dtype=torch.long))
        self.register_buffer("calibration_prefix_tokens", torch.zeros((), dtype=torch.long))

    @staticmethod
    def _frozen(model):
        if model.training or any(p.requires_grad for p in model.parameters()):
            raise ValueError("Freeze and eval both language models")

    def _check_target(self, target):
        self._frozen(target)
        c = target.config
        if (c.model_type != "qwen3" or c.use_sliding_window or
                (c.num_hidden_layers, c.num_key_value_heads, c.head_dim, c.num_attention_heads) != (self.layers, self.heads, self.dim, self.query_heads)):
            raise ValueError("Incompatible dense Qwen3 receiver")
        if target.device != next(self.parameters()).device or target.dtype != next(self.parameters()).dtype:
            raise ValueError("Bridge and receiver must share device and dtype")

    def compile(self, source_cache, source_model, target_model, prefix_ids):
        self._frozen(source_model)
        self._check_target(target_model)
        if len(source_cache) != self.source_layers:
            raise ValueError("Expected one cache pair per source layer")
        batch, _, length, _ = source_cache[0][0].shape
        if length < 1 or len(prefix_ids) != length:
            raise ValueError("A nonempty complete prefix and matching IDs are required")
        e = min(self.exceptions, length - 1)  # leave positive bulk mass even on tiny prefixes
        layers = []
        source_bytes = sum(t.numel() * t.element_size() for pair in source_cache for t in pair)
        for index in range(self.layers):
            source_index = min(self.source_layers - 1, index * self.source_layers // self.layers)
            k, v = source_cache[source_index]
            if k.shape != v.shape or k.shape[0] != batch or k.shape[-2] != length:
                raise ValueError("Inconsistent source cache shapes")
            x = torch.cat((k.transpose(1, 2).flatten(2), v.transpose(1, 2).flatten(2)), -1)
            if x.shape[-1] != self.input_width:
                raise ValueError("Source cache head dimensions differ")
            # Hard exceptions use only source information; no target cache or teacher.
            exception_ids = x.detach().square().mean(-1).topk(e, dim=-1, sorted=True).indices
            encoded = self.encoder(x.to(next(self.parameters()))) + self.layer_embedding[index]
            excluded = torch.zeros(batch, length, dtype=torch.bool, device=encoded.device)
            excluded.scatter_(1, exception_ids.to(encoded.device), True)
            scores = torch.einsum("btw,hmw->bhmt", encoded, self.component_queries) / self.width ** 0.5
            pooling = scores.masked_fill(excluded[:, None, None, :], -torch.inf).softmax(-1)
            mean = torch.einsum("bhmt,btw->bhmw", pooling, encoded)
            variance = (torch.einsum("bhmt,btw->bhmw", pooling, encoded.square()) - mean.square()).clamp_min(0)
            features = torch.cat((mean + self.head_embedding[None, :, None, :], variance), -1)
            raw = self.bulk_decoder(features)
            mass = F.softplus(raw[..., 0]) + 1e-6
            mass = mass / mass.sum(-1, keepdim=True) * (length - e)
            d, r = self.dim, self.rank
            mk, mv, diagonal, u, left, right = torch.split(raw[..., 1:], [d, d, d, d*r, d*r, d*r], -1)
            diagonal = self.min_variance + (self.max_variance - self.min_variance) * diagonal.sigmoid()
            # Bounded factors control extrapolation; positivity comes from diag + UU^T.
            u = (0.25 / r**0.5) * u.tanh().reshape(batch, self.heads, self.components, d, r)
            left = (0.5 / r**0.5) * left.tanh().reshape(batch, self.heads, self.components, d, r)
            right = (0.5 / d**0.5) * right.tanh().reshape(batch, self.heads, self.components, r, d)
            exceptional = encoded.gather(1, exception_ids.to(encoded.device).unsqueeze(-1).expand(-1, -1, self.width))
            exceptional = self.exception_decoder(exceptional).reshape(batch, e, self.heads, 2, d)
            ek, ev = exceptional[:, :, :, 0].transpose(1, 2), exceptional[:, :, :, 1].transpose(1, 2)
            layers.append(GaussianMemory(mass, mk, mv, diagonal, u, left, right, ek, ev))
        empty = next(self.parameters()).new_empty(batch, self.heads, 0, self.dim)
        # No source tensors or route IDs are retained in readable deployment state.
        temporary = batch * (length * (self.input_width + self.width + 2*self.heads*self.components)
                             + self.heads*self.components*(4*self.width+self.parameter_width)) * empty.element_size()
        return DistributionState(tuple(layers), length, tuple((empty, empty) for _ in layers),
                                 source_bytes, self.compiler_flops(batch, length, e), temporary)

    def compiler_flops(self, batch, length, exceptions):
        w, h, m, p = self.width, self.heads, self.components, self.parameter_width
        # Dense products only; FMA=2. Encoder, QK/pool/second moment, bulk and exception heads.
        return batch*self.layers*(2*length*(self.input_width*w+w*w) + 6*length*h*m*w
                                  + 4*h*m*w*w + 2*h*m*w*p + 4*exceptions*w*h*self.dim)

    @contextmanager
    def _reader(self, target, state, next_tail):
        if getattr(target, "_distribution_memory_active", False):
            raise RuntimeError("Distribution reader is scoped and non-reentrant")
        had_marker = "_distribution_memory_active" in target.__dict__
        previous_marker = getattr(target, "_distribution_memory_active", None)
        target._distribution_memory_active = True
        originals = []
        try:
            for index, layer in enumerate(target.model.layers):
                attn = layer.self_attn
                originals.append((attn, "forward" in attn.__dict__, attn.__dict__.get("forward")))
                def forward(module, hidden_states, position_embeddings, attention_mask=None,
                            past_key_values=None, cache_position=None, _index=index, **kwargs):
                    shape = (*hidden_states.shape[:-1], -1, module.head_dim)
                    q = module.q_norm(module.q_proj(hidden_states).view(shape)).transpose(1, 2)
                    k = module.k_norm(module.k_proj(hidden_states).view(shape)).transpose(1, 2)
                    v = module.v_proj(hidden_states).view(shape).transpose(1, 2)
                    q, k = apply_rotary_pos_emb(q, k, *position_embeddings)
                    old_k, old_v = state.native_tail[_index]
                    nk, nv = torch.cat((old_k, k), -2), torch.cat((old_v, v), -2)
                    next_tail[_index] = (nk, nv)
                    t, past = hidden_states.shape[1], old_k.shape[-2]
                    allowed = torch.arange(past+t, device=q.device)[None, :] <= (
                        past + torch.arange(t, device=q.device))[:, None]
                    out = gaussian_attention(q * module.scaling, state.layers[_index], nk, nv, allowed)
                    out = out.transpose(1, 2).reshape(*hidden_states.shape[:-1], -1).contiguous()
                    return module.o_proj(out), None
                attn.forward = MethodType(forward, attn)
            yield
        finally:
            for attn, had_forward, original in originals:
                if had_forward:
                    attn.forward = original
                else:
                    del attn.forward
            if had_marker:
                target._distribution_memory_active = previous_marker
            else:
                del target._distribution_memory_active

    def continue_logits(self, target_model, ids, state, last_only=False):
        self._check_target(target_model)
        if not ids:
            raise ValueError("Nonempty continuation required")
        if len(state.layers) != self.layers or len(state.native_tail) != self.layers:
            raise ValueError("State layer count differs")
        n = state.prefix_length + state.native_length
        position = torch.arange(n, n+len(ids), device=target_model.device)
        tails = [None] * self.layers
        with self._reader(target_model, state, tails):
            output = target_model(input_ids=torch.tensor([ids], device=target_model.device).expand(state.layers[0].mass.shape[0], -1),
                                  position_ids=position[None], cache_position=position,
                                  attention_mask={"full_attention": None}, use_cache=False,
                                  logits_to_keep=1 if last_only else 0)
        if any(t is None for t in tails):
            raise RuntimeError("Receiver did not execute every layer")
        return output.logits, replace(state, native_tail=tuple(tails))

    @torch.enable_grad()
    def calibrate(self, source_model, target_model, fit_rows, settings):
        """Optional bounded training-only response prefit; both native prefills charged."""
        s = dict(settings or {})
        steps = int(s.get("steps", 0))
        max_rows, max_tokens, queries = int(s.get("max_rows", 8)), int(s.get("max_prefix_tokens", 128)), int(s.get("queries", 8))
        if not 0 <= steps <= 64 or not 1 <= max_rows <= 32 or not 1 <= max_tokens <= 512 or not 1 <= queries <= 32:
            raise ValueError("Calibration exceeds bounded training-only budget")
        rows = list(fit_rows[:max_rows])
        if steps and not rows:
            raise ValueError("Calibration needs fit rows")
        self._frozen(source_model)
        self._check_target(target_model)
        optimizer = torch.optim.AdamW(self.parameters(), lr=float(s.get("learning_rate", 1e-4)))
        history, tokens = [], 0
        for step in range(steps):
            ids = list(rows[step % len(rows)]["prefix_ids"][:max_tokens])
            with torch.no_grad():
                source = prefill(source_model, ids)
                teacher = prefill(target_model, ids)
            state = self.compile(source, source_model, target_model, ids)
            loss = next(self.parameters()).new_zeros(())
            for memory, (k, v) in zip(state.layers, teacher):
                q = torch.randn(k.shape[0], k.shape[1], queries, k.shape[-1], device=k.device, dtype=k.dtype) / self.dim**0.5
                native = (q @ k.transpose(-1, -2)).softmax(-1) @ v
                loss = loss + F.mse_loss(gaussian_attention(q, memory), native)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            history.append(float(loss.detach()))
            tokens += len(ids)
        optimizer.zero_grad(set_to_none=True)
        self.calibration_steps.add_(steps)
        self.calibration_prefix_tokens.add_(tokens)
        return dict(steps=steps, rows=min(len(rows), steps), source_prefill_tokens=tokens,
                    target_prefill_tokens=tokens, query_vectors_per_layer=steps*queries*self.heads,
                    loss_history=history, deployment_native_prefix_calls=0,
                    objective="bounded random-query finite-cache response MSE; training only")

    def diagnostics(self, state):
        def size(t):
            return t.numel()*t.element_size()
        bulk = sum(size(getattr(m, f.name)) for m in state.layers for f in fields(m)
                   if not f.name.startswith("exception"))
        exceptions = sum(size(m.exception_key)+size(m.exception_value) for m in state.layers)
        tail = sum(size(t) for pair in state.native_tail for t in pair)
        params = sum(size(p) for p in self.parameters())
        return dict(architecture="distribution_memory", represented_prefix_length=state.prefix_length,
                    logical_length=state.prefix_length+state.native_length,
                    mixture_components_per_head=self.components, covariance_rank=self.rank,
                    explicit_exceptions_per_head=state.layers[0].exception_key.shape[-2],
                    native_tail_tokens=state.native_length, retained_bulk_bytes=bulk,
                    retained_exception_bytes=exceptions, native_tail_bytes=tail,
                    retained_state_bytes=bulk+exceptions+tail, adapter_parameter_bytes=params,
                    adapter_parameters=sum(p.numel() for p in self.parameters()),
                    source_cache_input_bytes=state.source_cache_input_bytes,
                    retained_source_cache_bytes=0, retained_route_id_bytes=0,
                    compiler_matmul_flops_estimate=state.compiler_matmul_flops,
                    compiler_temporary_tensor_bytes_estimate=state.compiler_temporary_tensor_bytes_estimate,
                    compiler_estimate_scope="dense matmuls only; excludes norms, reductions, topk, copies, autograd and allocator peak",
                    reader_next_token_matmul_flops_estimate=(state.layers[0].mass.shape[0]*self.layers*self.query_heads*(
                        2*self.components*self.dim + 8*self.components*self.dim*self.rank
                        + 4*(state.layers[0].exception_key.shape[-2]+state.native_length+1)*self.dim)),
                    reader_total_flops=None,
                    reader_cost_scope="next-token dense dot/einsum products only; excludes covariance elementwise ops, exp, normalization, reductions, copies and frozen B",
                    deployment_source_replay_tokens=0, deployment_target_prefix_tokens=0,
                    mass_per_head=float(state.layers[0].mass[0, 0].detach().sum()) + state.layers[0].exception_key.shape[-2],
                    exactness="exact continuous Gaussian-mixture response; approximate finite/native cache",
                    calibration_steps=int(self.calibration_steps), calibration_prefix_tokens=int(self.calibration_prefix_tokens))


def build_bridge(source_model, target_model, settings):
    return DistributionBridge(source_model.config, target_model.config, settings)
