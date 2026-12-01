"""Affine cache mapping and streaming ridge. Engineering baselines, not paper reproductions."""
from pathlib import Path

import torch
from torch import nn

from .models import rotate, rope_phases


class LinearBridge(nn.Module):
    """Separate K/V maps; selected source layers, headwise or dense head mixing.

    Keys are mapped after source key normalization and before RoPE. No unavailable
    pre-normalization scale is inferred or silently captured.
    """
    def __init__(self, source, target, layout="headwise", source_layers=1):
        super().__init__()
        if layout not in ("headwise", "dense"):
            raise ValueError("layout must be headwise or dense")
        if not 1 <= source_layers <= source.num_hidden_layers:
            raise ValueError("Invalid source-layer support")
        if layout == "headwise" and source.num_key_value_heads != target.num_key_value_heads:
            raise ValueError("Headwise mapping requires matching KV-head counts")
        self.spec = dict(layout=layout, source_layers=source_layers)
        self.supports = []
        for i in range(target.num_hidden_layers):
            center = round(i * (source.num_hidden_layers - 1) / max(1, target.num_hidden_layers - 1))
            start = min(max(0, center - (source_layers - 1) // 2), source.num_hidden_layers - source_layers)
            self.supports.append(list(range(start, start + source_layers)))
        self.groups = target.num_key_value_heads if layout == "headwise" else 1
        self.target_heads, self.target_dim = target.num_key_value_heads, target.head_dim
        self.source_dim = source.head_dim
        din = source.head_dim * source_layers * (1 if layout == "headwise" else source.num_key_value_heads)
        dout = target.head_dim * (1 if layout == "headwise" else target.num_key_value_heads)
        self.weights = nn.ParameterList([nn.Parameter(torch.zeros(self.groups, din, dout))
                                        for _ in range(2 * target.num_hidden_layers)])
        self.biases = nn.ParameterList([nn.Parameter(torch.zeros(self.groups, 1, dout))
                                       for _ in self.weights])
        for weight in self.weights:
            nn.init.normal_(weight, std=0.01)

    def features(self, cache, layer, kind, phases):
        tensors = []
        for index in self.supports[layer]:
            x = rotate(cache[index][0], phases, inverse=True) if kind == 0 else cache[index][1].float()
            if x.shape[0] != 1:
                raise ValueError("This small runner uses batch size one")
            x = x[0] if self.groups > 1 else x.transpose(1, 2).reshape(1, x.shape[-2], -1)
            tensors.append(x)
        return torch.cat(tensors, dim=-1)

    def forward(self, cache, source, target):
        n = cache[0][0].shape[-2]
        source_phases, target_phases = rope_phases(source, n), rope_phases(target, n)
        result = []
        for layer in range(len(self.supports)):
            pair = []
            for kind in (0, 1):
                j = layer * 2 + kind
                x = self.features(cache, layer, kind, source_phases)
                y = torch.bmm(x, self.weights[j]) + self.biases[j]
                if self.groups == 1:
                    y = y.reshape(1, n, self.target_heads, self.target_dim).transpose(1, 2)
                else:
                    y = y.unsqueeze(0)
                if kind == 0:
                    y = rotate(y, target_phases)
                pair.append(y.to(target.dtype))
            result.append(tuple(pair))
        return tuple(result)

    def matmul_flops(self, length):
        return 2 * length * sum(w.numel() for w in self.weights) + length * (self.source_dim + self.target_dim)


class Ridge:
    """CPU float64 sufficient statistics; never retain a corpus of KV caches."""
    def __init__(self, bridge):
        self.stats = []
        for w in bridge.weights:
            groups, din, dout = w.shape
            self.stats.append([torch.zeros(groups, din + 1, din + 1, dtype=torch.float64),
                               torch.zeros(groups, din + 1, dout, dtype=torch.float64), 0])

    def add(self, bridge, a_cache, b_cache, a, b):
        n = a_cache[0][0].shape[-2]
        pa, pb = rope_phases(a, n), rope_phases(b, n)
        for layer in range(len(bridge.supports)):
            for kind in (0, 1):
                x = bridge.features(a_cache, layer, kind, pa).cpu().double()
                y = rotate(b_cache[layer][0], pb, inverse=True) if kind == 0 else b_cache[layer][1].float()
                y = y[0] if bridge.groups > 1 else y.transpose(1, 2).reshape(1, n, -1)
                y = y.cpu().double()
                x = torch.cat([x, torch.ones(*x.shape[:-1], 1, dtype=x.dtype)], dim=-1)
                stat = self.stats[2 * layer + kind]
                stat[0].add_(x.transpose(1, 2) @ x)
                stat[1].add_(x.transpose(1, 2) @ y)
                stat[2] += n

    @torch.no_grad()
    def solve(self, bridge, penalty):
        if penalty <= 0:
            raise ValueError("Ridge penalty must be positive")
        for i, (xx, xy, count) in enumerate(self.stats):
            if not count:
                raise ValueError("Cannot fit an empty corpus")
            gram = xx / count
            reg = torch.eye(xx.shape[-1], dtype=xx.dtype).expand_as(xx).clone() * penalty
            reg[:, -1, -1] = 0  # The affine intercept is not regularized.
            coef = torch.linalg.solve(gram + reg, xy / count)
            bridge.weights[i].copy_(coef[:, :-1].to(bridge.weights[i]))
            bridge.biases[i].copy_(coef[:, -1:].to(bridge.biases[i]))


def save_checkpoint(path, bridge, cfg, data_hash, optimizer=None, step=0, losses=None):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = dict(schema=1, kind="engineering_affine_postnorm", config=cfg,
                   spec=bridge.spec, supports=bridge.supports, data_hash=data_hash,
                   state={k: v.detach().cpu() for k, v in bridge.state_dict().items()},
                   step=step, losses=losses or [], rng=torch.get_rng_state(),
                   optimizer=optimizer.state_dict() if optimizer else None)
    tmp = path.with_suffix(".tmp")
    torch.save(payload, tmp)
    tmp.replace(path)


def load_checkpoint(path, a, b, cfg):
    payload = torch.load(path, map_location="cpu", weights_only=True)
    if payload["schema"] != 1:
        raise ValueError("Unsupported checkpoint schema")
    for role in ("source", "target"):
        if payload["config"][role] != cfg[role]:
            raise ValueError("Checkpoint model/revision mismatch")
    bridge = LinearBridge(a.config, b.config, **payload["spec"]).to(a.device)
    bridge.load_state_dict(payload["state"])
    return bridge, payload
