"""STILL-inspired source-only depth memory and a receiver-specific cache writer.

This is a new cross-model architecture, not a reproduction of STILL's token
compactor. Attention mixes source layers at one token; tokens never mix here.
Neither language model is registered inside the trainable bridge.
"""
from dataclasses import asdict, dataclass
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint
from transformers.models.qwen3.modeling_qwen3 import Qwen3RMSNorm

from .models import rope_phases, rotate, tensor_ids, unpack


@dataclass(frozen=True)
class StillSpec:
    width: int = 512
    blocks: int = 2
    slots: int = 8
    heads: int = 8
    ff_multiplier: int = 4
    output_hidden: int = 1024
    token_chunk: int = 64
    checkpoint_chunks: bool = True

    def __post_init__(self):
        for name, value in asdict(self).items():
            if name != "checkpoint_chunks" and (type(value) is not int or value < 1):
                raise ValueError(f"{name} must be a positive integer")
        if self.width % self.heads:
            raise ValueError("width must be divisible by heads")


@dataclass(frozen=True)
class SourceState:
    # Raw residual stream at each decoder-layer entrance, BEFORE input RMSNorm.
    hidden: tuple[torch.Tensor, ...]
    cache: tuple | None

    @property
    def hidden_bytes(self):
        return sum(h.numel() * h.element_size() for h in self.hidden)


@torch.no_grad()
def collect_source_state(model, ids, *, keep_cache=True, offload=True):
    """Capture all layer entrances in A's single ordinary prefix pass.

    Temporary hooks avoid the final-normalized-state ambiguity in Transformers'
    output_hidden_states API. Hooks are removed even if the model raises.
    CPU offloading bounds GPU retention; transfers are part of acquisition cost.
    """
    if not ids:
        raise ValueError("A nonempty prefix is required")
    if model.config.model_type != "qwen3" or model.config.use_sliding_window:
        raise ValueError("Only dense Qwen3 is supported")
    captured = [None] * len(model.model.layers)
    handles = []

    def hook_for(index):
        def capture(module, args, kwargs):
            hidden = args[0] if args else kwargs["hidden_states"]
            captured[index] = hidden.detach().to("cpu", copy=True) if offload else hidden.detach()
        return capture

    try:
        for index, layer in enumerate(model.model.layers):
            handles.append(layer.register_forward_pre_hook(hook_for(index), with_kwargs=True))
        out = model.model(tensor_ids(ids, model), use_cache=keep_cache)
        cache = unpack(out.past_key_values) if keep_cache else None
    finally:
        for handle in handles:
            handle.remove()
    if any(h is None for h in captured):
        raise RuntimeError("A source layer was not visited")
    return SourceState(tuple(captured), cache)


class Attention(nn.Module):
    def __init__(self, width, heads):
        super().__init__()
        self.heads = heads
        self.q, self.k, self.v, self.out = [nn.Linear(width, width) for _ in range(4)]

    def forward(self, queries, memory):
        leading = queries.shape[:-2]
        def split(x):
            # Use the same four-dimensional SDPA layout as the validated Qwen
            # adapter on MPS; flatten independent token positions into batch.
            return x.reshape(-1, x.shape[-2], self.heads, x.shape[-1] // self.heads).transpose(1, 2)
        q, k, v = split(self.q(queries)), split(self.k(memory)), split(self.v(memory))
        out = F.scaled_dot_product_attention(q, k, v, dropout_p=0.0)
        return self.out(out.transpose(1, 2).reshape(*leading, queries.shape[-2], queries.shape[-1]))


class MemoryBlock(nn.Module):
    def __init__(self, spec):
        super().__init__()
        self.read_norm = Qwen3RMSNorm(spec.width)
        self.self_norm = Qwen3RMSNorm(spec.width)
        self.ff_norm = Qwen3RMSNorm(spec.width)
        self.read = Attention(spec.width, spec.heads)
        self.mix = Attention(spec.width, spec.heads)
        self.ff = nn.Sequential(nn.Linear(spec.width, spec.width * spec.ff_multiplier),
                                nn.GELU(), nn.Linear(spec.width * spec.ff_multiplier, spec.width))

    def forward(self, slots, source):
        slots = slots + self.read(self.read_norm(slots), source)
        normalized = self.self_norm(slots)
        slots = slots + self.mix(normalized, normalized)
        return slots + self.ff(self.ff_norm(slots))


class SourceEncoder(nn.Module):
    """No receiver dimensions, parameters, queries, or state enter this encoder."""
    def __init__(self, source_width, source_layers, spec):
        super().__init__()
        self.source_width, self.source_layers, self.spec = source_width, source_layers, spec
        self.input_norm = Qwen3RMSNorm(source_width)
        self.input = nn.Linear(source_width, spec.width)
        self.layer_embeddings = nn.Parameter(torch.randn(source_layers, spec.width) * 0.02)
        self.latents = nn.Parameter(torch.randn(spec.slots, spec.width) * 0.02)
        self.blocks = nn.ModuleList(MemoryBlock(spec) for _ in range(spec.blocks))

    def forward(self, hidden):
        # [batch, token, source layer, feature]; batch and token are independent.
        if hidden.shape[-2:] != (self.source_layers, self.source_width):
            raise ValueError("Source hidden-state dimensions differ from this encoder")
        source = self.input(self.input_norm(hidden)) + self.layer_embeddings
        slots = self.latents.expand(*hidden.shape[:-2], -1, -1)
        for block in self.blocks:
            slots = block(slots, source)
        return slots


class TargetDecoder(nn.Module):
    def __init__(self, target_width, target_layers, spec):
        super().__init__()
        self.queries = nn.Parameter(torch.randn(target_layers, spec.width) * 0.02)
        self.memory_norm = Qwen3RMSNorm(spec.width)
        self.read = Attention(spec.width, spec.heads)
        self.head = nn.Sequential(nn.Linear(spec.width, spec.output_hidden), nn.GELU(),
                                  nn.Linear(spec.output_hidden, target_width))

    def forward(self, memory):
        queries = self.queries.expand(*memory.shape[:-2], -1, -1)
        decoded = queries + self.read(queries, self.memory_norm(memory))
        return self.head(decoded)


def project_target_hidden(hidden, target, phases):
    """[B,T,L,D] raw layer entrances -> native Qwen3 K/V, one row per token.

    Applies input RMSNorm, K/V projection, per-head K norm, then original-token
    RoPE. It deliberately performs neither target attention nor target MLPs.
    The caller must leave this forward differentiable during adapter training.
    """
    if hidden.ndim != 4 or hidden.shape[-2:] != (len(target.model.layers), target.config.hidden_size):
        raise ValueError("Predicted target hidden-state dimensions differ")
    result = []
    shape = (*hidden.shape[:2], target.config.num_key_value_heads, target.config.head_dim)
    for index, layer in enumerate(target.model.layers):
        x = layer.input_layernorm(hidden[:, :, index].to(target.dtype))
        attn = layer.self_attn
        key = attn.k_norm(attn.k_proj(x).view(shape)).transpose(1, 2)
        value = attn.v_proj(x).view(shape).transpose(1, 2)
        result.append((rotate(key, phases).to(target.dtype), value))
    return tuple(result)


class StillBridge(nn.Module):
    def __init__(self, source_config, target_config, spec=None):
        super().__init__()
        self.spec = spec or StillSpec()
        if any(c.model_type != "qwen3" or c.use_sliding_window for c in (source_config, target_config)):
            raise ValueError("Only dense Qwen3 is supported")
        self.source_width, self.source_layers = source_config.hidden_size, source_config.num_hidden_layers
        self.target_width, self.target_layers = target_config.hidden_size, target_config.num_hidden_layers
        self.target_kv = target_config.num_key_value_heads * target_config.head_dim
        self.target_head_dim = target_config.head_dim
        self.encoder = SourceEncoder(self.source_width, self.source_layers, self.spec)
        self.decoder = TargetDecoder(self.target_width, self.target_layers, self.spec)

    def forward(self, hidden, target):
        if len(hidden) != self.source_layers or any(
                h.ndim != 3 or h.shape != hidden[0].shape or h.shape[-1] != self.source_width for h in hidden):
            raise ValueError("Expected one [batch, token, hidden] tensor per source layer")
        if hidden[0].shape[1] < 1:
            raise ValueError("A nonempty prefix is required")
        if (target.config.hidden_size, target.config.num_hidden_layers,
                target.config.num_key_value_heads * target.config.head_dim) != (
                self.target_width, self.target_layers, self.target_kv):
            raise ValueError("Receiver dimensions differ from this decoder")
        if target.device != self.encoder.input.weight.device:
            raise ValueError("Bridge and receiver must be on the same device")
        if any(p.requires_grad for p in target.parameters()):
            raise ValueError("Freeze the receiver before synthesizing its cache")
        length = hidden[0].shape[1]
        phases = rope_phases(target, length)
        pieces = [[] for _ in range(2 * self.target_layers)]
        for start in range(0, length, self.spec.token_chunk):
            stop = min(length, start + self.spec.token_chunk)
            # Checkpoint CPU views, not already-transferred GPU inputs. Otherwise
            # autograd would retain every transferred chunk across the prefix.
            inputs = tuple(h[:, start:stop] for h in hidden)
            chunk_phases = tuple(p[..., start:stop, :] for p in phases)

            def synthesize(*arguments):
                states, cos, sin = arguments[:-2], arguments[-2], arguments[-1]
                x = torch.stack(states, dim=2).to(self.encoder.input.weight)
                predicted = self.decoder(self.encoder(x))
                pairs = project_target_hidden(predicted, target, (cos, sin))
                return tuple(t for pair in pairs for t in pair)

            if self.spec.checkpoint_chunks and torch.is_grad_enabled():
                chunk = checkpoint(synthesize, *inputs, *chunk_phases, use_reentrant=False)
            else:
                chunk = synthesize(*inputs, *chunk_phases)
            for output, part in zip(pieces, chunk):
                output.append(part)
        joined = [torch.cat(parts, dim=-2) for parts in pieces]
        return tuple((joined[i], joined[i + 1]) for i in range(0, len(joined), 2))

    def matmul_flops(self, tokens):
        """Analytic dense-matmul estimate; FMA=2, no norms/softmax/copies."""
        w, s, a, b = self.spec.width, self.spec.slots, self.source_layers, self.target_layers
        # Attention includes Q/K/V/out projections and QK/AV products.
        def attention(q, m):
            return 4 * (q + m) * w * w + 4 * q * m * w
        encoder = 2 * a * self.source_width * w + self.spec.blocks * (
            attention(s, a) + attention(s, s) + 4 * s * self.spec.ff_multiplier * w * w)
        decoder = attention(b, s) + 2 * b * self.spec.output_hidden * (w + self.target_width)
        native = 4 * b * self.target_width * self.target_kv
        return tokens * (encoder + decoder + native) + tokens * self.target_head_dim


def save_still(path, bridge, *, identity, optimizer=None, step=0, history=()):
    """CPU-only checkpoint payload: saving never clones the optimizer on MPS."""
    def cpu(value):
        if isinstance(value, torch.Tensor):
            return value.detach().cpu().clone()
        if isinstance(value, dict):
            return {k: cpu(v) for k, v in value.items()}
        if isinstance(value, (list, tuple)):
            return type(value)(cpu(v) for v in value)
        return value
    payload = dict(kind="still_hidden_memory_v1", spec=asdict(bridge.spec), identity=identity,
                   state=cpu(bridge.state_dict()), step=step, history=list(history),
                   optimizer=cpu(optimizer.state_dict()) if optimizer else None,
                   rng_cpu=torch.get_rng_state(),
                   rng_mps=torch.mps.get_rng_state() if next(bridge.parameters()).device.type == "mps" else None)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    torch.save(payload, temporary)
    temporary.replace(path)


def load_still(path, source_config, target_config, *, identity, device="cpu"):
    saved = torch.load(path, map_location="cpu", weights_only=True)
    if saved.get("kind") != "still_hidden_memory_v1" or saved["identity"] != identity:
        raise ValueError("STILL checkpoint identity mismatch")
    bridge = StillBridge(source_config, target_config, StillSpec(**saved["spec"])).to(device)
    bridge.load_state_dict(saved["state"])
    return bridge, saved
