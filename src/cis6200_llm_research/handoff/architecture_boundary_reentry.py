"""Approximate cross-model interior boundaries with unchanged local Qwen3 blocks.

Only adapters are registered. Deployment uses ordinary source KV, never native
target traces. A full translated target cache remains resident: this architecture
saves selected target prefix execution, not target cache storage.
"""
from dataclasses import dataclass
import math

import torch
from torch import nn
from torch.nn import functional as F

from .models import cache_bytes, mount, unpack


@dataclass(frozen=True)
class Region:
    start_layer: int
    stop_layer: int
    start_token: int
    stop_token: int

    @property
    def tokens(self):
        return self.stop_token - self.start_token


@dataclass(frozen=True)
class BoundaryState:
    cache: tuple
    prefix_length: int
    metadata: dict


def _ids(ids, model):
    ids = torch.as_tensor(ids, device=model.device, dtype=torch.long)
    return ids.unsqueeze(0) if ids.ndim == 1 else ids


def _frozen(model):
    if model.training or any(p.requires_grad for p in model.parameters()):
        raise ValueError("Use frozen eval-mode source and target models")


def _flat(pair):
    return torch.cat([t.transpose(1, 2).flatten(2) for t in pair], -1)


class BoundaryPredictor(nn.Module):
    def __init__(self, features, width, rank):
        super().__init__()
        self.input = nn.Linear(features, rank)
        self.previous = nn.Linear(width, rank, bias=False)
        self.output = nn.Linear(rank, width)
        nn.init.normal_(self.output.weight, std=0.002)
        nn.init.zeros_(self.output.bias)

    def latent(self, features, previous=None):
        x = self.input(features)
        if previous is not None:
            x = x + self.previous(previous)
        return F.silu(x)

    def forward(self, features, previous=None):
        return self.output(self.latent(features, previous))


class _TileCache:
    """Native attention's update protocol; replace slots instead of appending.

    No attention hook or model patch. Return only the rectangle ending at its
    rightmost query; the explicit mask excludes later queries within the tile.
    Functional index_copy keeps gradients to both boundary and exterior KV.
    """
    def __init__(self, pair, layer, positions):
        self.pair, self.layer, self.positions = pair, layer, positions
        self.updated = None

    def update(self, key, value, layer_idx, cache_kwargs=None):
        if layer_idx != self.layer:
            raise ValueError("Unexpected target layer")
        if not torch.equal(cache_kwargs["cache_position"], self.positions):
            raise ValueError("Cache positions must be true causal positions")
        self.updated = tuple(old.index_copy(2, self.positions, new)
                             for old, new in zip(self.pair, (key, value)))
        stop = int(self.positions[-1]) + 1
        return tuple(t[:, :, :stop] for t in self.updated)


def execute_regions(target, cache, regions, entry):
    """Execute only requested blocks/positions; entry receives actual exterior.

    Public for controlled native-boundary tests. Production compile supplies
    learned boundaries. The callback receives (region, current_cache, previous),
    with previous the last exit for exactly this span, or None. Adjacent regions
    directly exchange their residual exit; gaps require a new learned entry.
    """
    cache = list(cache)
    exits, active, records = {}, {}, [None] * len(regions)
    if regions:
        # Use the complete logical prefix for sequence-dependent RoPE scaling,
        # matching native prefill even when the selected span ends earlier.
        phase_input = cache[0][0].new_empty(1, 1, target.config.head_dim)
        full_positions = torch.arange(cache[0][0].shape[-2], device=phase_input.device)[None]
        full_phases = target.model.rotary_emb(phase_input, full_positions)
    # A layer-major schedule is essential when spatially disjoint rectangles
    # have interleaved depth ranges. Earlier tokens are repaired before later
    # queries at the same layer, so each reads the current exterior.
    for layer in range(len(cache)):
        for index, region in sorted(enumerate(regions), key=lambda item: item[1].start_token):
            if not region.start_layer <= layer < region.stop_layer:
                continue
            span = (region.start_token, region.stop_token)
            if layer == region.start_layer:
                prior = exits.get(span)
                previous = None if prior is None else prior[1]
                boundary_used = prior is None or prior[0] != layer
                hidden = entry(region, tuple(cache), previous) if boundary_used else previous
                records[index] = dict(
                    start_layer=region.start_layer, stop_layer=region.stop_layer,
                    start_token=region.start_token, stop_token=region.stop_token,
                    learned_entry=boundary_used, reentry=prior is not None,
                    attention_rectangle_pairs=region.tokens * region.stop_token *
                    (region.stop_layer - region.start_layer),
                    causal_pairs=sum(range(region.start_token + 1, region.stop_token + 1)) *
                    (region.stop_layer - region.start_layer))
            else:
                hidden = active[index]
            positions = torch.arange(*span, device=hidden.device)
            position_ids = positions.unsqueeze(0)
            phases = tuple(p[:, region.start_token:region.stop_token] for p in full_phases)
            keys = torch.arange(region.stop_token, device=hidden.device)
            mask = torch.zeros(region.tokens, region.stop_token, device=hidden.device, dtype=hidden.dtype)
            mask.masked_fill_(keys[None] > positions[:, None], torch.finfo(hidden.dtype).min)
            local_cache = _TileCache(cache[layer], layer, positions)
            hidden = target.model.layers[layer](
                hidden, attention_mask=mask[None, None], position_ids=position_ids,
                past_key_values=local_cache, cache_position=positions,
                position_embeddings=phases, use_cache=True)
            if local_cache.updated is None:
                raise RuntimeError("Native block failed to write its K/V")
            cache[layer] = local_cache.updated
            if layer + 1 == region.stop_layer:
                exits[span] = (region.stop_layer, hidden)
                active.pop(index, None)
            else:
                active[index] = hidden
    return tuple(cache), records


class BoundaryReentryBridge(nn.Module):
    def __init__(self, source_config, target_config, settings=None):
        super().__init__()
        self.settings = dict(settings or {})
        for c in (source_config, target_config):
            if c.model_type != "qwen3" or c.use_sliding_window:
                raise ValueError("Only dense Qwen3 is supported")
        self.sl, self.tl = source_config.num_hidden_layers, target_config.num_hidden_layers
        self.sh, self.th = source_config.num_key_value_heads, target_config.num_key_value_heads
        self.sd, self.td = source_config.head_dim, target_config.head_dim
        self.width, self.intermediate = target_config.hidden_size, target_config.intermediate_size
        self.qh = target_config.num_attention_heads
        self.rank = int(self.settings.get("boundary_rank", 64))
        if self.rank < 1:
            raise ValueError("boundary_rank must be positive")
        self.region_specs = self.settings.get("regions", [
            dict(start_layer_fraction=0.25, stop_layer_fraction=0.40,
                 start_fraction=0.75, stop_fraction=1.0, max_tokens=32),
            dict(start_layer_fraction=0.65, stop_layer_fraction=0.80,
                 start_fraction=0.75, stop_fraction=1.0, max_tokens=32)])
        self.layer_map = tuple(round(i * (self.sl - 1) / max(1, self.tl - 1)) for i in range(self.tl))
        heads = torch.tensor([min(self.sh - 1, h * self.sh // self.th) for h in range(self.th)])
        self.register_buffer("source_heads", heads)
        initial = torch.eye(self.sd, self.td).expand(self.tl, 2, self.th, -1, -1).clone()
        self.maps = nn.Parameter(initial)
        self.bias = nn.Parameter(torch.zeros(self.tl, 2, self.th, self.td))
        feature_width = 2 * self.sh * self.sd + 4 * self.th * self.td + 2
        self.boundaries = nn.ModuleDict({str(layer): BoundaryPredictor(feature_width, self.width, self.rank)
                                         for layer in sorted({self._depth(s)[0] for s in self.region_specs})})
        self.register_buffer("calibration_counts", torch.zeros(5, dtype=torch.long))

    def _depth(self, spec):
        lo = int(spec["start_layer"]) if "start_layer" in spec else math.floor(
            float(spec["start_layer_fraction"]) * self.tl)
        hi = int(spec["stop_layer"]) if "stop_layer" in spec else math.ceil(
            float(spec["stop_layer_fraction"]) * self.tl)
        if not 0 <= lo < hi <= self.tl:
            raise ValueError("Invalid layer interval")
        return lo, hi

    def plan(self, length):
        if length < 1:
            raise ValueError("Nonempty prefix required")
        regions = []
        max_tokens = int(self.settings.get("max_layer_tokens", 512))
        max_pairs = int(self.settings.get("max_attention_pairs", 1048576))
        if min(max_tokens, max_pairs) < 0:
            raise ValueError("Planner budgets must be nonnegative")
        spent_tokens = spent_pairs = 0
        for spec in sorted(self.region_specs, key=lambda s: self._depth(s)):
            lo, hi = self._depth(spec)
            start = int(spec["start_token"]) if "start_token" in spec else math.floor(
                float(spec.get("start_fraction", 0.75)) * length)
            stop = min(length, int(spec["stop_token"])) if "stop_token" in spec else math.ceil(
                float(spec.get("stop_fraction", 1.0)) * length)
            if start < 0 or stop < start or start > length:
                raise ValueError("Invalid token interval")
            if "max_tokens" in spec:
                if int(spec["max_tokens"]) < 1:
                    raise ValueError("Region max_tokens must be positive")
                stop = min(stop, start + int(spec["max_tokens"]))
            # Deterministic left-to-right truncation; budgets are per sequence.
            while stop > start and (spent_tokens + (hi-lo)*(stop-start) > max_tokens or
                                    spent_pairs + (hi-lo)*(stop-start)*stop > max_pairs):
                stop -= 1
            if stop == start:
                continue
            r = Region(lo, hi, start, stop)
            for old in regions:
                if max(lo, old.start_layer) < min(hi, old.stop_layer) and max(start, old.start_token) < min(stop, old.stop_token):
                    raise ValueError("Overlapping rectangles are not supported; use adjacent/disjoint regions")
            regions.append(r)
            spent_tokens += (hi-lo)*(stop-start)
            spent_pairs += (hi-lo)*(stop-start)*stop
        return tuple(regions)

    def _translate(self, source_cache):
        result = []
        for layer, source_layer in enumerate(self.layer_map):
            pair = []
            for kind in range(2):
                x = source_cache[source_layer][kind].index_select(1, self.source_heads)
                pair.append(torch.einsum("bhnd,hde->bhne", x, self.maps[layer, kind]) +
                            self.bias[layer, kind][None, :, None])
            result.append(tuple(pair))
        return tuple(result)

    def _features(self, source_cache, cache, region):
        layer, start, stop = region.start_layer, region.start_token, region.stop_token
        source = _flat(tuple(t[:, :, start:stop] for t in source_cache[self.layer_map[layer]]))
        local = _flat(tuple(t[:, :, start:stop] for t in cache[layer]))
        # Actual exterior to the left of this span; never native B teacher KV.
        exterior = torch.cat([t[:, :, :start].mean(2).flatten(1) for t in cache[layer]], -1)[:, None] if start else torch.zeros_like(local[:, :1])
        exterior = exterior.expand(-1, stop-start, -1)
        length = cache[0][0].shape[-2]
        pos = torch.arange(start, stop, device=source.device, dtype=source.dtype) / max(1, length)
        position = torch.stack((pos, torch.full_like(pos, layer / max(1, self.tl-1))), -1)
        return torch.cat((source, local, exterior, position[None].expand(source.shape[0], -1, -1)), -1)

    def compile(self, source_cache, source_model, target_model, prefix_ids):
        _frozen(source_model)
        _frozen(target_model)
        if len(source_cache) != self.sl:
            raise ValueError("Expected ordinary KV for every source layer")
        ids = _ids(prefix_ids, source_model)
        batch, length = ids.shape
        expected = (batch, self.sh, length, self.sd)
        if any(t.shape != expected for pair in source_cache for t in pair):
            raise ValueError("Source cache shape and prefix IDs differ")
        if any(t.device != self.maps.device or t.dtype != self.maps.dtype for pair in source_cache for t in pair):
            raise ValueError("Source KV and bridge must share device and dtype")
        cache = self._translate(source_cache)
        regions = self.plan(length)
        def entry(region, actual, previous):
            return self.boundaries[str(region.start_layer)](
                self._features(source_cache, actual, region), previous).to(target_model.dtype)
        cache, records = execute_regions(target_model, cache, regions, entry)
        metadata = self._cost(batch, length, regions, records)
        metadata.update(source_cache_consumed_bytes=cache_bytes(source_cache),
                        source_cache_retained_bytes=0, source_replay_tokens=0,
                        native_target_prefix_tokens=0, continuation_tokens=0)
        return BoundaryState(cache, length, metadata)

    def _cost(self, batch, length, regions, records):
        translator = 4 * batch * length * self.tl * self.th * self.sd * self.td
        boundary = native = area = pairs = causal = 0
        for r, record in zip(regions, records):
            depth, tokens = r.stop_layer-r.start_layer, r.tokens
            if record["learned_entry"]:
                module = self.boundaries[str(r.start_layer)]
                boundary += 2 * batch * tokens * self.rank * (module.input.in_features + self.width)
                if record["reentry"]:
                    boundary += 2 * batch * tokens * self.width * self.rank
            # Q,K,V,O and gate/up/down MLP; FMA=2. Dense masked attention
            # computes the whole rectangle, including its masked upper triangle.
            projection = 2 * self.width * self.qh * self.td + 2 * self.width * self.th * self.td
            projection += 3 * self.width * self.intermediate
            native += 2 * batch * tokens * depth * projection
            native += 4 * batch * self.qh * self.td * record["attention_rectangle_pairs"]
            area += tokens * depth
            pairs += record["attention_rectangle_pairs"]
            causal += record["causal_pairs"]
        # rotary_emb multiplies [1,D/2,1] by [1,1,prefix_length] once;
        # phases are shared across the batch because position_ids has one row.
        rope_phase = self.td * length if regions else 0
        return dict(architecture="boundary_reentry", fidelity="approximate learned entry and translated exterior",
                    represented_prefix_length=length, batch_size=batch, regions=records,
                    executed_layer_tokens=batch*area, attention_rectangle_pairs=batch*pairs,
                    attention_head_rectangle_pairs=batch*self.qh*pairs, causal_pairs=batch*causal,
                    skipped_target_layer_tokens=batch*(length*self.tl-area),
                    translator_matmul_flops=translator, boundary_matmul_flops=boundary,
                    local_target_matmul_flops=native, rope_phase_matmul_flops=rope_phase,
                    known_compile_matmul_flops=translator+boundary+native+rope_phase,
                    uncounted_operations=["normalizations", "RoPE elementwise rotations/trigonometry", "softmax", "activations", "bias/add", "summaries", "copies/indexing"],
                    planner="configured rectangles, left-to-right budget truncation")

    def continue_logits(self, target_model, ids, state, last_only=False):
        _frozen(target_model)
        ids = _ids(ids, target_model)
        if ids.ndim != 2 or not ids.shape[1] or ids.shape[0] != state.cache[0][0].shape[0]:
            raise ValueError("Continuation IDs must be a nonempty matching batch")
        length, tokens = state.cache[0][0].shape[-2], ids.shape[-1]
        positions = torch.arange(length, length + tokens, device=ids.device)
        out = target_model(input_ids=ids, past_key_values=mount(state.cache), use_cache=True,
                           position_ids=positions[None], cache_position=positions,
                           attention_mask=torch.ones(ids.shape[0], length+tokens, device=ids.device, dtype=torch.long),
                           logits_to_keep=1 if last_only else 0)
        meta = dict(state.metadata)
        meta["continuation_tokens"] += tokens
        return out.logits, BoundaryState(unpack(out.past_key_values), state.prefix_length, meta)

    def diagnostics(self, state):
        retained = cache_bytes(state.cache)
        return {**state.metadata, "retained_memory_bytes": retained, "target_cache_bytes": retained,
                "native_tail_tokens": state.cache[0][0].shape[-2] - state.prefix_length,
                "adapter_parameter_bytes": sum(p.numel()*p.element_size() for p in self.parameters()),
                "adapter_buffer_bytes": sum(p.numel()*p.element_size() for p in self.buffers()),
                "calibration_rows": int(self.calibration_counts[0]),
                "calibration_source_tokens": int(self.calibration_counts[1]),
                "calibration_target_tokens": int(self.calibration_counts[2]),
                "calibration_local_target_layer_tokens": int(self.calibration_counts[3]),
                "calibration_attention_rectangle_pairs": int(self.calibration_counts[4]),
                "training_autograd_storage_bytes": None}

    @torch.no_grad()
    def calibrate(self, source_model, target_model, fit_rows, settings):
        """Bounded training-only ridge initialization, then continuation-KL training.

        Prefixes are truncated *only offline*. Native B traces never enter compile.
        Ridge solves run on CPU float64 (including for an MPS bridge).
        """
        _frozen(source_model)
        _frozen(target_model)
        max_rows = int(settings.get("max_rows", 4))
        max_prefix = int(settings.get("max_prefix_tokens", 256))
        max_samples = int(settings.get("max_samples", 256))
        ridge = float(settings.get("ridge", 0.01))
        if min(max_rows, max_prefix, max_samples) < 1 or ridge <= 0:
            raise ValueError("Calibration bounds and ridge must be positive")
        max_rows = min(max_rows, max_samples)
        from .still import collect_source_state
        collected = []
        for index, row in enumerate(fit_rows):
            if index >= max_rows:
                break
            ids = list(row["prefix_ids"])[:max_prefix]
            if not ids:
                continue
            source_out = source_model.model(_ids(ids, source_model), use_cache=True)
            source = tuple(tuple(t.detach().cpu() for t in pair) for pair in unpack(source_out.past_key_values))
            target = collect_source_state(target_model, ids, offload=True)
            target_cache = tuple(tuple(t.detach().cpu() for t in pair) for pair in target.cache)
            collected.append((ids, source, target_cache, target.hidden))
        if not collected:
            return dict(rows=0, source_tokens=0, target_tokens=0, status="no fitting rows")
        # Uniform bounded samples across rows, not evaluation examples.
        per_row = max(1, max_samples // len(collected))
        selection = [torch.linspace(0, len(ids)-1, min(len(ids), per_row)).long()
                     for ids, *_ in collected]
        for layer, source_layer in enumerate(self.layer_map):
            for kind in range(2):
                for head, source_head in enumerate(self.source_heads.cpu().tolist()):
                    x = torch.cat([s[source_layer][kind][0, source_head, sel]
                                   for (_, s, _, _), sel in zip(collected, selection)])
                    y = torch.cat([t[layer][kind][0, head, sel]
                                   for (_, _, t, _), sel in zip(collected, selection)])
                    weight = _ridge(x, y, ridge)
                    self.maps[layer, kind, head].copy_(weight[:-1].to(self.maps))
                    self.bias[layer, kind, head].copy_(weight[-1].to(self.bias))
        # Fit each entry in execution order, using exterior produced by earlier
        # fitted regions. The following forward remains fully student-conditioned.
        boundary_samples = local_tokens = attention_pairs = 0
        for depth in sorted(int(k) for k in self.boundaries):
            xs, ys = [], []
            for ids, source_cpu, _, hidden in collected:
                source = tuple(tuple(t.to(self.maps) for t in pair) for pair in source_cpu)
                cache = self._translate(source)
                def capture(region, actual, previous):
                    module = self.boundaries[str(region.start_layer)]
                    latent = module.latent(self._features(source, actual, region), previous)
                    if region.start_layer == depth:
                        xs.append(latent.flatten(0, 1).cpu())
                        ys.append(hidden[depth][:, region.start_token:region.stop_token].flatten(0, 1).cpu())
                    return module.output(latent).to(target_model.dtype)
                plan = self.plan(len(ids))
                execute_regions(target_model, cache, plan, capture)
                local_tokens += sum(r.tokens * (r.stop_layer-r.start_layer) for r in plan)
                attention_pairs += sum(r.tokens * r.stop_token * (r.stop_layer-r.start_layer) for r in plan)
            if xs:
                x, y = torch.cat(xs), torch.cat(ys)
                chosen = torch.linspace(0, x.shape[0]-1, min(max_samples, x.shape[0])).long()
                weight = _ridge(x[chosen], y[chosen], ridge)
                self.boundaries[str(depth)].output.weight.copy_(weight[:-1].T.to(self.maps))
                self.boundaries[str(depth)].output.bias.copy_(weight[-1].to(self.maps))
                boundary_samples += len(chosen)
        tokens = sum(len(row[0]) for row in collected)
        self.calibration_counts.copy_(torch.tensor([len(collected), tokens, tokens, local_tokens, attention_pairs],
                                                   device=self.maps.device))
        return dict(rows=len(collected), source_tokens=tokens, target_tokens=tokens,
                    translator_samples=sum(len(s) for s in selection), boundary_samples=boundary_samples,
                    local_target_layer_tokens=local_tokens, attention_rectangle_pairs=attention_pairs,
                    ridge=ridge, native_traces="bounded training prefixes only",
                    status="ridge initialized; boundaries train through frozen local blocks and continuation KL")


def _ridge(x, y, penalty):
    x, y = x.cpu().double(), y.cpu().double()
    x = torch.cat((x, torch.ones(x.shape[0], 1)), -1)
    gram = x.T @ x
    gram.diagonal().add_(penalty)
    return torch.linalg.solve(gram, x.T @ y)


def build_bridge(source_model, target_model, settings):
    return BoundaryReentryBridge(source_model.config, target_model.config, settings)
