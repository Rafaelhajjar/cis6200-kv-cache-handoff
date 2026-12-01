"""Paper mechanisms for a bounded local pilot; budgets are recorded by the campaign.

CFM: R2-selected all-head affine ridge.
KV-Lingo: tokenwise linear head mixing, closed-form initialization, forward KL.
CacheBridge v2: matched-head ridge and layer-ordered constrained readout fitting.
CacheLink: frozen ridge plus zero-initialized late-fusion nonlinear K/V residual.
"""
import copy
import math

import torch
from torch import nn
from torch.nn import functional as F

from .models import rope_phases, rotate


def content_cache(cache, model):
    phases = rope_phases(model, cache[0][0].shape[-2])
    return tuple((rotate(k, phases, inverse=True), v.float()) for k, v in cache)


def head_features(content, supports, kind, dense=False):
    xs = []
    for j in supports:
        x = content[j][kind]
        if x.ndim == 4:
            x = x[0]
        if dense:
            x = x.transpose(0, 1).reshape(1, x.shape[1], -1)
        xs.append(x)
    return torch.cat(xs, dim=-1)


class AffineMap(nn.Module):
    def __init__(self, heads, dim, supports, layout="dense"):
        super().__init__()
        self.heads, self.dim, self.supports, self.layout = heads, dim, copy.deepcopy(supports), layout
        groups = 1 if layout == "dense" else heads
        self.weights = nn.ParameterList()
        self.biases = nn.ParameterList()
        for support in supports:
            din = len(support) * dim * (heads if layout == "dense" else 1)
            dout = heads * dim if layout == "dense" else dim
            for _ in range(2):
                self.weights.append(nn.Parameter(torch.zeros(groups, din, dout)))
                self.biases.append(nn.Parameter(torch.zeros(groups, 1, dout)))

    @property
    def spec(self):
        return dict(heads=self.heads, dim=self.dim, supports=self.supports, layout=self.layout)

    def features(self, content, layer, kind):
        return head_features(content, self.supports[layer], kind, self.layout == "dense")

    def raw_layer(self, content, layer):
        result = []
        for kind in (0, 1):
            i = 2 * layer + kind
            x = self.features(content, layer, kind).to(self.weights[i])
            y = torch.bmm(x, self.weights[i]) + self.biases[i]
            if self.layout == "dense":
                y = y.reshape(1, y.shape[1], self.heads, self.dim).transpose(1, 2)
            else:
                y = y[None]
            result.append(y)
        return tuple(result)

    def from_content(self, content, source, target):
        n = content[0][0].shape[-2]
        phases = rope_phases(target, n)
        return tuple((rotate(k, phases).to(target.dtype), v.to(target.dtype))
                     for k, v in (self.raw_layer(content, l) for l in range(len(self.supports))))

    def forward(self, cache, source, target):
        return self.from_content(content_cache(cache, source), source, target)

    def matmul_flops(self, n):
        return 2 * n * sum(w.numel() for w in self.weights) + 2 * n * self.dim


def affine_fit(x, y, penalty=0.01, pseudoinverse=False):
    """Centered CPU FP64 ridge, using an equivalent dual solve when narrower.

    Penalty applies to the SUM of squared residuals; intercept is unpenalized.
    """
    x, y = x.double(), y.double()
    xm, ym = x.mean(-2, keepdim=True), y.mean(-2, keepdim=True)
    xc, yc = x - xm, y - ym
    if pseudoinverse:
        gram = xc.transpose(-1, -2) @ xc
        vals, vecs = torch.linalg.eigh(gram)
        inv = torch.where(vals > vals.amax(-1, keepdim=True) * 1e-8,
                          vals.clamp_min(1e-30).reciprocal(), 0)
        w = (vecs * inv.unsqueeze(-2)) @ (vecs.transpose(-1, -2) @ (xc.transpose(-1, -2) @ yc))
    elif x.shape[-2] < x.shape[-1]:
        gram = xc @ xc.transpose(-1, -2)
        gram.diagonal(dim1=-2, dim2=-1).add_(penalty)
        w = xc.transpose(-1, -2) @ torch.linalg.solve(gram, yc)
    else:
        gram = xc.transpose(-1, -2) @ xc
        gram.diagonal(dim1=-2, dim2=-1).add_(penalty)
        w = torch.linalg.solve(gram, xc.transpose(-1, -2) @ yc)
    return w, ym - xm @ w


@torch.no_grad()
def select_layers(source, target, count, penalty=0.01, progress=None):
    """CacheBridge/CFM source-layer scoring: mean matched-head K/V R2.

    Inputs are sampled, matching positions in content coordinates [H,N,D].
    All candidate layers are scored; no evaluation labels are used.
    """
    layers = len(target)
    components = []
    for kind in (0, 1):
        ys = torch.cat([p[kind] for p in target], dim=-1).double()
        yc = ys - ys.mean(1, keepdim=True)
        yy = yc.square().sum(1).reshape(ys.shape[0], layers, -1).sum(-1)
        scores = []
        for j, pair in enumerate(source):
            x = pair[kind].double()
            xc = x - x.mean(1, keepdim=True)
            gram = xc.transpose(1, 2) @ xc
            xy = xc.transpose(1, 2) @ yc
            reg = gram + penalty * torch.eye(gram.shape[-1], dtype=gram.dtype)
            coef = torch.linalg.solve(reg, xy)
            sse = yy - 2 * (coef * xy).sum(1).reshape(x.shape[0], layers, -1).sum(-1)
            sse += (coef * (gram @ coef)).sum(1).reshape(x.shape[0], layers, -1).sum(-1)
            scores.append((1 - sse / yy.clamp_min(1e-20)).transpose(0, 1))
            if progress:
                progress(f"Layer selection {'KV'[kind]} {j + 1}/{len(source)}")
        components.append(torch.stack(scores))  # [source,target,head]
    combined = torch.stack(components).mean((0, 3))
    selected = combined.topk(count, dim=0).indices.transpose(0, 1).tolist()
    return selected, dict(component_r2=torch.stack(components).tolist(), mean_r2=combined.tolist())


@torch.no_grad()
def fit_map(module, source, target, penalty=0.01, pseudoinverse=False, progress=None):
    diagnostics = []
    for layer in range(len(module.supports)):
        for kind in (0, 1):
            x = module.features(source, layer, kind)
            y = target[layer][kind]
            if module.layout == "dense":
                y = y.transpose(0, 1).reshape(1, y.shape[1], -1)
            w, bias = affine_fit(x, y, penalty, pseudoinverse)
            i = 2 * layer + kind
            module.weights[i].copy_(w.to(module.weights[i]))
            module.biases[i].copy_(bias.to(module.biases[i]))
            residual = x.double() @ w + bias - y.double()
            diagnostics.append(dict(layer=layer, kind="KV"[kind],
                                    mse=float(residual.square().mean()),
                                    nmse=float(residual.square().sum() / y.double().square().sum().clamp_min(1e-20))))
        if progress:
            progress(f"Affine fit {layer + 1}/{len(module.supports)}")
    return diagnostics


class CacheLink(nn.Module):
    def __init__(self, base, stem_width=256, fusion_width=512):
        super().__init__()
        if base.layout != "dense":
            raise ValueError("CacheLink expects an all-head base")
        self.base = copy.deepcopy(base).requires_grad_(False)
        self.stem_width, self.fusion_width = stem_width, fusion_width
        self.stems_k, self.stems_v, self.fusions, self.heads_k, self.heads_v = (nn.ModuleList() for _ in range(5))
        for w in base.weights[::2]:
            din, dout = w.shape[-2:]
            self.stems_k.append(nn.Linear(din, stem_width))
            self.stems_v.append(nn.Linear(din, stem_width))
            self.fusions.append(nn.Linear(2 * stem_width, fusion_width))
            for heads in (self.heads_k, self.heads_v):
                head = nn.Linear(fusion_width, dout, bias=False)
                nn.init.zeros_(head.weight)
                heads.append(head)

    @property
    def spec(self):
        return dict(base=self.base.spec, stem_width=self.stem_width, fusion_width=self.fusion_width)

    def from_content(self, content, source, target):
        n = content[0][0].shape[-2]
        phases = rope_phases(target, n)
        result = []
        for layer in range(len(self.base.supports)):
            xk, xv = (self.base.features(content, layer, i).to(self.stems_k[layer].weight)[0] for i in (0, 1))
            zk, zv = F.gelu(self.stems_k[layer](xk)), F.gelu(self.stems_v[layer](xv))
            fused = F.gelu(self.fusions[layer](torch.cat([zk, zv], -1)))
            bk, bv = self.base.raw_layer(content, layer)
            dk = self.heads_k[layer](fused).reshape(1, n, self.base.heads, self.base.dim).transpose(1, 2)
            dv = self.heads_v[layer](fused).reshape(1, n, self.base.heads, self.base.dim).transpose(1, 2)
            result.append((rotate(bk + dk, phases).to(target.dtype), (bv + dv).to(target.dtype)))
        return tuple(result)

    def forward(self, cache, source, target):
        return self.from_content(content_cache(cache, source), source, target)

    def matmul_flops(self, n):
        linear = sum(m.weight.numel() for groups in
                     (self.stems_k, self.stems_v, self.fusions, self.heads_k, self.heads_v) for m in groups)
        return self.base.matmul_flops(n) + 2 * n * linear


def constrained_readout_fit(gram, cross, metric, budget):
    """CacheBridge v2 Eq. 10, FP64 scalar dual search for each KV head."""
    updates, diagnostics = [], []
    for g, c, m, e in zip(gram.double(), cross.double(), metric.double(), budget.double()):
        ridge = max(1e-8, 0.01 * float(g.trace()) / len(g))
        regularized = g + ridge * torch.eye(len(g), dtype=g.dtype)

        def solve(mu):
            delta = torch.linalg.solve(regularized + mu * m, c)
            energy = float((delta * (m @ delta)).sum())
            return delta, energy

        delta, initial = solve(0.0)
        mu, lo, hi = 0.0, 0.0, 1.0
        bound = max(0.0, float(e))
        if bound == 0:
            delta.zero_()
        elif initial > bound:
            while solve(hi)[1] > bound:
                hi *= 2
            for _ in range(45):
                mid = (lo + hi) / 2
                if solve(mid)[1] > bound:
                    lo = mid
                else:
                    hi = mid
            mu = hi
            delta, _ = solve(mu)
        energy = float((delta * (m @ delta)).sum())
        if not torch.isfinite(delta).all() or energy > bound * (1 + 1e-8) + 1e-12:
            raise AssertionError("Readout correction violates its energy constraint")
        updates.append(delta)
        diagnostics.append(dict(mu=mu, ridge=ridge, unconstrained_energy=initial,
                                update_energy=energy, energy_budget=bound))
    return torch.stack(updates), diagnostics


def query_readouts(layer, hidden, mapped, native, phases, prefix_length):
    """Student query state held fixed; only native/mapped HISTORY K/V differ."""
    attn = layer.self_attn
    x = layer.input_layernorm(hidden)
    shape = (*x.shape[:-1], -1, attn.head_dim)
    q = attn.q_norm(attn.q_proj(x).view(shape)).transpose(1, 2)
    kq = attn.k_norm(attn.k_proj(x).view(shape)).transpose(1, 2)
    vq = attn.v_proj(x).view(shape).transpose(1, 2)
    q, kq = rotate(q, phases), rotate(kq, phases)
    groups = q.shape[1] // kq.shape[1]
    sequence = q.shape[-2]
    allowed = torch.arange(prefix_length + sequence, device=q.device)[None, :] <= (
        prefix_length + torch.arange(sequence, device=q.device)[:, None])

    def read(history):
        k = torch.cat([history[0], kq], -2).repeat_interleave(groups, dim=1)
        v = torch.cat([history[1], vq], -2).repeat_interleave(groups, dim=1)
        weights = (q @ k.transpose(-1, -2) * attn.scaling).masked_fill(~allowed, -torch.inf).softmax(-1)
        return weights @ v, weights[..., :prefix_length]

    mapped_out, history_weights = read(mapped)
    native_out, _ = read(native)
    return mapped_out, native_out, history_weights


def advance_query(layer, hidden, readout):
    out = readout.transpose(1, 2).reshape(*hidden.shape[:-1], -1)
    hidden = hidden + layer.self_attn.o_proj(out)
    return hidden + layer.mlp(layer.post_attention_layernorm(hidden))


@torch.no_grad()
def calibrate_readouts(module, target, documents, fit_source, fit_target, progress=None):
    """Layer-ordered shared readout corrections, with the paper's 1% energy cap.

    A document contains CPU content-coordinate source/native history and query IDs.
    Each document's total weight is one; query positions and grouped query heads
    are averaged within it. No gold task answers are consulted.
    """
    if module.layout != "headwise":
        raise ValueError("Readout calibration requires compact matched-head maps")
    device = target.device
    states = []
    for doc in documents:
        ids = torch.tensor([doc['query_ids']], dtype=torch.long, device=device)
        states.append(target.model.embed_tokens(ids).cpu())
    reports = []
    for layer_index, layer in enumerate(target.model.layers):
        i = 2 * layer_index + 1
        width = module.weights[i].shape[-2] + 1
        heads = module.heads
        gram = torch.zeros(heads, width, width, dtype=torch.float64)
        cross = torch.zeros(heads, width, module.dim, dtype=torch.float64)
        for index, doc in enumerate(documents):
            hidden = states[index].to(device)
            n = doc['source'][0][0].shape[-2]
            all_phases = rope_phases(target, n + len(doc['query_ids']))
            history_phases = tuple(p[..., :n, :] for p in all_phases)
            query_phases = tuple(p[..., n:, :] for p in all_phases)
            mk, mv = module.raw_layer(doc['source'], layer_index)
            mapped = (rotate(mk, history_phases), mv)
            nk, nv = (t.to(device)[None] for t in doc['native'][layer_index])
            native = (rotate(nk, history_phases), nv)
            om, on, attention = query_readouts(layer, hidden, mapped, native, query_phases, n)
            x = module.features(doc['source'], layer_index, 1).to(device)
            augmented = torch.cat([x, torch.ones(*x.shape[:-1], 1, device=device)], -1)
            groups = attention.shape[1] // heads
            features = (attention[0].reshape(heads, groups * hidden.shape[1], n) @ augmented).cpu().double()
            residual = (on - om)[0].reshape(heads, groups * hidden.shape[1], module.dim).cpu().double()
            weight = 1 / features.shape[1]
            gram.add_(features.transpose(1, 2) @ features, alpha=weight)
            cross.add_(features.transpose(1, 2) @ residual, alpha=weight)
        x = module.features(fit_source, layer_index, 1).double()
        augmented = torch.cat([x, torch.ones(*x.shape[:-1], 1, dtype=x.dtype)], -1)
        metric = augmented.transpose(1, 2) @ augmented / augmented.shape[1]
        metric += 1e-4 * torch.eye(width, dtype=metric.dtype)
        prediction = x @ module.weights[i].cpu().double() + module.biases[i].cpu().double()
        residual_energy = (prediction - fit_target[layer_index][1].double()).square().sum(-1).mean(-1)
        delta, report = constrained_readout_fit(gram, cross, metric, 0.01 * residual_energy)
        module.weights[i].add_(delta[:, :-1].to(module.weights[i]))
        module.biases[i].add_(delta[:, -1:].to(module.biases[i]))
        # Carry each query through the newly corrected layer before fitting the next.
        for index, doc in enumerate(documents):
            hidden = states[index].to(device)
            n = doc['source'][0][0].shape[-2]
            all_phases = rope_phases(target, n + len(doc['query_ids']))
            hp, qp = (tuple(p[..., sl, :] for p in all_phases) for sl in (slice(None, n), slice(n, None)))
            mk, mv = module.raw_layer(doc['source'], layer_index)
            mapped = (rotate(mk, hp), mv)
            om, _, _ = query_readouts(layer, hidden, mapped, mapped, qp, n)
            states[index] = advance_query(layer, hidden, om).cpu()
        reports.append(dict(layer=layer_index, heads=report))
        if progress:
            progress(f"CacheBridge readout calibration {layer_index + 1}/{len(module.supports)}")
    return reports
