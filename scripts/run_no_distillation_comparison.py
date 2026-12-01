"""Matched post-RoPE cache-reconstruction comparison. No output distillation.

Reuses the original train-only sampled caches and fixed development manifest.
All fitted methods use the same single source layer, positions and coordinates.
The routed architecture is unchanged; its reconstruction fitting recipe is new.
"""
import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import random
import shutil
import sys
import time
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import numpy as np
import torch
from torch.nn import functional as F
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer
from transformers.models.qwen3.modeling_qwen3 import Qwen3RotaryEmbedding

from cis6200_llm_research.handoff.architecture_routed_lazy import RoutedLazyBridge
from cis6200_llm_research.handoff.baselines import AffineMap, affine_fit, fit_map
from cis6200_llm_research.handoff.common import atomic_json, timed, synchronize
from cis6200_llm_research.handoff.data import audit, prompt, score, summarize
from cis6200_llm_research.handoff.models import (
    continue_logits, freeze, generate as native_generate, parameter_hash,
    prefill, rotate,
)

BASE = ROOT / "results/comparisons/20261104-initial-baselines-calibration6144"
METHODS = ["fixed_head_mse", "dense_mse", "routed_lazy_mse"]


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def save_pt(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    torch.save(value, tmp)
    tmp.replace(path)


def log(campaign, message, **values):
    row = dict(utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), message=message, **values)
    with (campaign / "events.jsonl").open("a") as f:
        f.write(json.dumps(row, allow_nan=False) + "\n")
    print(json.dumps(row), flush=True)


class PostRopeMap(AffineMap):
    """Same affine fitting family, operating on ordinary post-RoPE caches."""
    def forward(self, cache, source=None, target=None):
        return tuple(self.raw_layer(cache, l) for l in range(len(self.supports)))


def sampled_post_rope(payload, config):
    # Reapply the exact float32 rotary phase to each original sampled position.
    # The source cache used the same model-family rotary parameters as the target.
    rotary = Qwen3RotaryEmbedding(config=config, device="cpu")
    positions = torch.tensor([i for d in payload["provenance"] for i in d["positions"]])
    cos, sin = rotary(torch.empty(1, len(positions), config.head_dim), positions[None])
    phases = (cos[0].unsqueeze(0), sin[0].unsqueeze(0))
    return tuple((rotate(k, phases), v) for k, v in payload["source"]), tuple(
        (rotate(k, phases), v) for k, v in payload["target"])


def expected_hard_mse(xk, xv, yk, yv, wk, bk, wv, bv, rw, rb, straight_through=True):
    # x*: [target_head, expert, token, source_dim]
    pk = torch.einsum("hend,hedf->henf", xk, wk) + bk[:, :, None]
    pv = torch.einsum("hend,hedf->henf", xv, wv) + bv[:, :, None]
    logits = torch.einsum("hend,hed->hen", xk, rw[..., :xk.shape[-1]])
    logits = logits + torch.einsum("hend,hed->hen", xv, rw[..., xk.shape[-1]:]) + rb[..., None]
    soft = logits.softmax(1)
    hard = F.one_hot(logits.argmax(1), xk.shape[1]).permute(0, 2, 1).to(soft)
    gates = hard + soft - soft.detach() if straight_through else hard
    k = (pk * gates[..., None]).sum(1)
    v = (pv * gates[..., None]).sum(1)
    ks = yk.square().mean((1, 2), keepdim=True).clamp_min(1e-8)
    vs = yv.square().mean((1, 2), keepdim=True).clamp_min(1e-8)
    return ((k - yk).square() / ks).mean() + ((v - yv).square() / vs).mean()


def fit_routed_layer(bridge, layer, source, target, cfg):
    """Initialize experts by ordinary least squares; fit using cache MSE only.

    No B forwards, answer labels, logits, or output KL occur in this function.
    The deployed hard routes and the existing affine family are unchanged.
    """
    h, e, d = bridge.target_heads, bridge.experts, bridge.source_dim
    sk, sv = source[int(bridge.source_layer_ids[layer])]
    yk, yv = target[layer]
    heads = bridge.expert_source_heads[layer].cpu()
    xk, xv = sk[heads], sv[heads]
    with torch.no_grad():
        for kind, x, y in [(0, xk, yk), (1, xv, yv)]:
            w, b = affine_fit(x.reshape(h * e, -1, d),
                              y[:, None].expand(-1, e, -1, -1).reshape(h * e, -1, d),
                              pseudoinverse=True)
            maps = bridge.key_maps if kind == 0 else bridge.value_maps
            biases = bridge.key_bias if kind == 0 else bridge.value_bias
            maps[layer].copy_(w.reshape(h, e, d, d))
            biases[layer].copy_(b.reshape(h, e, d))
    device = cfg["device"]
    xk, xv, yk, yv = [t.to(device) for t in (xk, xv, yk, yv)]
    params = [torch.nn.Parameter(t[layer].detach().clone().to(device)) for t in
              (bridge.key_maps, bridge.key_bias, bridge.value_maps, bridge.value_bias,
               bridge.router_weight, bridge.router_bias)]
    optimizer = torch.optim.Adam(params, lr=cfg["routed_fit"]["learning_rate"])
    g = torch.Generator().manual_seed(cfg["seed"] + layer)
    n = yk.shape[1]
    # A reproducible fit-data diagnostic, not validation or an untouched test.
    diagnostic = torch.linspace(0, n - 1, min(1024, n)).long().to(device)
    def measure():
        with torch.no_grad():
            return float(expected_hard_mse(xk[:, :, diagnostic], xv[:, :, diagnostic],
                yk[:, diagnostic], yv[:, diagnostic], *params, straight_through=False).cpu())
    initial = measure()
    history = []
    for step in range(cfg["routed_fit"]["steps_per_layer"]):
        idx = torch.randint(n, (cfg["routed_fit"]["batch_positions"],), generator=g).to(device)
        optimizer.zero_grad(set_to_none=True)
        loss = expected_hard_mse(xk[:, :, idx], xv[:, :, idx], yk[:, idx], yv[:, idx], *params)
        if not torch.isfinite(loss):
            raise RuntimeError("Nonfinite cache reconstruction loss")
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        optimizer.step()
        if step % 25 == 0 or step + 1 == cfg["routed_fit"]["steps_per_layer"]:
            history.append(dict(step=step + 1, batch_mse=float(loss.detach().cpu())))
    final = measure()
    with torch.no_grad():
        for tensor, value in zip((bridge.key_maps, bridge.key_bias, bridge.value_maps,
                bridge.value_bias, bridge.router_weight, bridge.router_bias), params):
            tensor[layer].copy_(value.detach().cpu())
    return dict(layer=layer, initial_diagnostic_mse=initial, final_diagnostic_mse=final, history=history)


def make_module(name, a_config, b_config):
    if name == "routed_lazy_mse":
        return RoutedLazyBridge(a_config, b_config, dict(experts_per_head=4, checkpoint_reader=False))
    return PostRopeMap(b_config.num_key_value_heads, b_config.head_dim,
                      [[i] for i in range(b_config.num_hidden_layers)],
                      "headwise" if name == "fixed_head_mse" else "dense")


def fit(campaign, cfg, configs):
    paths = {name: campaign / "checkpoints" / (name + ".pt") for name in METHODS}
    if all(p.exists() for p in paths.values()):
        return paths
    payload = torch.load(BASE / "sampled-calibration-features.pt", map_location="cpu", weights_only=True)
    if payload["training_manifest_sha256"] != sha(BASE / "training-examples.json"):
        raise RuntimeError("Saved fitting features have another training manifest")
    if payload["coordinates"] != "source/target post-key-norm pre-RoPE keys, raw values":
        raise RuntimeError("Unexpected calibration coordinates")
    if configs[0].rope_theta != configs[1].rope_theta or configs[0].head_dim != configs[1].head_dim:
        raise RuntimeError("This sampled-phase reuse requires matching Qwen rotary geometry")
    source, target = sampled_post_rope(payload, configs[0])
    atomic_json(campaign / "calibration-provenance.json", dict(
        input_sha256=sha(BASE / "sampled-calibration-features.pt"),
        training_manifest_sha256=payload["training_manifest_sha256"],
        documents=len(payload["provenance"]), positions=source[0][0].shape[1],
        coordinates="ordinary post-RoPE K; raw V",
        original_positions=[dict(document_id=d["document_id"], positions=d["positions"]) for d in payload["provenance"]]))
    del payload
    for name in METHODS:
        if paths[name].exists():
            continue
        module = make_module(name, *configs)
        log(campaign, "Fitting method", method=name)
        if name != "routed_lazy_mse":
            report = fit_map(module, source, target, pseudoinverse=True,
                             progress=lambda message: log(campaign, message, method=name))
        else:
            partial = campaign / "checkpoints/routed_partial.pt"
            report = []
            if partial.exists():
                old = torch.load(partial, map_location="cpu", weights_only=True)
                module.load_state_dict(old["state"])
                report = old["layers"]
            for layer in range(len(report), module.target_layers):
                item = fit_routed_layer(module, layer, source, target, cfg)
                report.append(item)
                save_pt(partial, dict(state=module.state_dict(), layers=report))
                log(campaign, "Routed layer fitted", **{k:v for k,v in item.items() if k != "history"})
        save_pt(paths[name], dict(method=name, state=module.state_dict(), config=cfg,
                                  distillation_steps=0, loss="paired native cache reconstruction only"))
        atomic_json(campaign / (name + "-fit.json"), report)
        log(campaign, "Fit complete", method=name, checkpoint_sha256=sha(paths[name]))
        del module
        if torch.backends.mps.is_available():
            torch.mps.empty_cache()
    return paths


def generate_lazy(bridge, b, tokenizer, suffix, state, limit):
    synchronize(b.device)
    start = time.perf_counter()
    logits, following = bridge.continue_logits(b, suffix, state, last_only=True)
    token = int(logits[0, -1].argmax())
    synchronize(b.device)
    first = time.perf_counter() - start
    tokens = []
    eos = b.generation_config.eos_token_id
    eos = set(eos if isinstance(eos, list) else [eos])
    for step in range(limit):
        tokens.append(token)
        if token in eos or step + 1 == limit:
            break
        logits, following = bridge.continue_logits(b, [token], following, last_only=True)
        token = int(logits[0, -1].argmax())
    synchronize(b.device)
    elapsed = time.perf_counter() - start
    return tokenizer.decode(tokens, skip_special_tokens=True).strip(), tokens, None, dict(
        query_first_token_seconds=first, generation_seconds=elapsed)


def aggregate(campaign, rows, cfg):
    records = [json.loads(p.read_text()) for p in sorted((campaign / "predictions").glob("*.json"))]
    expected = {(r["example_id"], m) for r in rows for m in METHODS}
    seen = {(r["example_id"], r["method"]) for r in records}
    complete_ids = {r["example_id"] for r in rows if all((r["example_id"], m) in seen for m in METHODS)}
    paired = [r for r in records if r["example_id"] in complete_ids]
    quality = {}
    # Preserve exact source and method identity for imported controls. Their old
    # timings are explicitly historical and are not used for current speedups.
    old = [json.loads(p.read_text()) for p in sorted((BASE / "predictions").glob("*.json"))]
    control_fields = ("example_id", "document_id", "source_name", "length_variant", "method", "em", "f1")
    controls = [{k:r[k] for k in control_fields} for r in old
        if r["example_id"] in complete_ids and r["method"] in ("native", "source", "no_context")]
    if paired:
        quality = summarize(paired + controls, 1000, cfg["seed"], .05)
    result = dict(status="complete" if seen == expected else "running", expected_predictions=len(expected),
                  completed_predictions=len(seen), paired_examples=len(complete_ids),
                  quality=quality, distillation_steps=0, config=cfg,
                  historical_controls=str(BASE), controls_reused_for_quality_only=True)
    atomic_json(campaign / "summary.json", result)
    return result


@torch.no_grad()
def evaluate(campaign, cfg, paths, configs):
    from no_distillation_chunked_reader import ChunkedLazyAttention
    import cis6200_llm_research.handoff.architecture_routed_lazy as routed_implementation
    batched_reader = ChunkedLazyAttention()
    routed_implementation.lazy_affine_attention = batched_reader
    rows = [json.loads(s) for s in (BASE / "evaluation-examples.jsonl").read_text().splitlines()]
    audit(rows)
    training = json.loads((BASE / "training-examples.json").read_text())
    if set(training["fit_documents"]) & {r["document_id"] for r in rows}:
        raise RuntimeError("Fit/evaluation document leakage")
    models = []
    for role in ("source", "target"):
        location = BASE / "input-snapshot/models" / role
        models.append(freeze(AutoModelForCausalLM.from_pretrained(location, local_files_only=True,
            trust_remote_code=False, dtype=torch.float32, attn_implementation="sdpa").to(cfg["device"])))
    a, b = models
    tokenizer = AutoTokenizer.from_pretrained(BASE / "input-snapshot/models/target", local_files_only=True)
    hashes_before = [parameter_hash(m) for m in models]
    modules = {}
    for name, path in paths.items():
        saved = torch.load(path, map_location="cpu", weights_only=True)
        if saved["config"] != cfg or saved["distillation_steps"] != 0:
            raise RuntimeError("Checkpoint identity differs")
        module = make_module(name, *configs)
        module.load_state_dict(saved["state"])
        modules[name] = module.to(cfg["device"]).eval().requires_grad_(False)
    identity = dict(config=cfg, evaluation_sha256=sha(BASE / "evaluation-examples.jsonl"),
        checkpoints={k:sha(v) for k,v in paths.items()}, script_sha256=sha(__file__),
        reader_backend="128-position source blocks; same hard-routed attention algebra; bounded padding",
        reader_sha256=sha(ROOT / "scripts/no_distillation_chunked_reader.py"),
        reader_parent_sha256=sha(ROOT / "scripts/no_distillation_batched_reader.py"),
        source_revision=cfg["source"]["revision"], target_revision=cfg["target"]["revision"])
    identity_hash = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
    atomic_json(campaign / "evaluation-context.json", identity)
    old_native = {}
    for p in (BASE / "predictions").glob("*.json"):
        r = json.loads(p.read_text())
        if r["method"] == "native":
            old_native[r["example_id"]] = r
    checked_sources = set()
    for index, row in enumerate(rows):
        files = {m:campaign / "predictions" / (hashlib.sha256((row["example_id"]+m).encode()).hexdigest()+".json") for m in METHODS}
        for name, file in files.items():
            if file.exists() and json.loads(file.read_text())["context_sha256"] != identity_hash:
                raise RuntimeError("Saved prediction belongs to a different identity")
        if all(f.exists() for f in files.values()):
            continue
        batched_reader.clear()
        prefix, suffix = prompt(tokenizer, row["context_text"], row["question"])
        if prefix != row["prefix_ids"] or suffix != row["suffix_ids"]:
            raise RuntimeError("Prompt changed")
        source = prefill(a, prefix)
        if row["source_name"] not in checked_sources:
            native = prefill(b, prefix)
            result = native_generate(b, tokenizer, suffix, native, cfg["max_new_tokens"])
            if result[1] != old_native[row["example_id"]]["token_ids"]:
                raise RuntimeError("Fresh native decoding differs from historical control")
            # Full-model fixed-map lazy identity versus its materialized form.
            # This also exercises the post-RoPE inference boundary used here.
            fixed = modules["fixed_head_mse"]
            bridge = make_module("routed_lazy_mse", *configs).to(b.device).eval().requires_grad_(False)
            for l in range(bridge.target_layers):
                for e in range(bridge.experts):
                    bridge.key_maps[l, :, e].copy_(fixed.weights[2*l])
                    bridge.value_maps[l, :, e].copy_(fixed.weights[2*l+1])
                    bridge.key_bias[l, :, e].copy_(fixed.biases[2*l][:,0])
                    bridge.value_bias[l, :, e].copy_(fixed.biases[2*l+1][:,0])
                bridge.router_weight[l].zero_()
                bridge.router_bias[l].fill_(-1e4)
                bridge.router_bias[l,:,0].zero_()
            state = bridge.compile(source, a, b, prefix)
            lazy_logits, _ = bridge.continue_logits(b, suffix, state, last_only=True)
            materialized_logits = continue_logits(b, suffix, fixed(source), last_only=True).logits
            difference = float((lazy_logits-materialized_logits).abs().max().cpu())
            if difference > .005:
                raise RuntimeError(f"Fixed post-RoPE lazy/materialized parity failed: {difference}")
            atomic_json(campaign / (row["source_name"]+"-parity.json"), dict(
                native_tokens_match=True, fixed_map_lazy_materialized_max_logit_error=difference))
            del native, bridge, state, lazy_logits, materialized_logits, result
            batched_reader.clear()
            checked_sources.add(row["source_name"])
            log(campaign, "Full-model parity passed", dataset=row["source_name"], logit_error=difference)
        for name in METHODS:
            if files[name].exists():
                continue
            module = modules[name]
            if name == "routed_lazy_mse":
                def prepare_lazy():
                    compiled = module.compile(source,a,b,prefix)
                    for l in range(module.target_layers):
                        sk, sv = compiled.source_cache[int(module.source_layer_ids[l])]
                        batched_reader.pack(sk,sv,compiled.routes[l],module.expert_source_heads[l],None)
                    return compiled
                state, preparation = timed(prepare_lazy,b.device)
                generator = lambda:generate_lazy(module,b,tokenizer,suffix,state,cfg["max_new_tokens"])
            else:
                state, preparation = timed(lambda:module(source,a,b),b.device)
                generator = lambda:native_generate(b,tokenizer,suffix,state,cfg["max_new_tokens"])
            samples = [generator() for _ in range(cfg["timing_repetitions"])]
            if any(s[1] != samples[0][1] for s in samples):
                raise RuntimeError("Nondeterministic generation repetitions")
            answer, ids = samples[0][:2]
            original_loop_match = None
            if name == "routed_lazy_mse":
                old_folder = ROOT / "results/comparisons/20261124-no-distillation-matched/predictions"
                old_file = old_folder / files[name].name
                if old_file.exists():
                    original_loop_match = ids == json.loads(old_file.read_text())["token_ids"]
                    if not original_loop_match:
                        raise RuntimeError("Batched reader changed an original-loop greedy prediction")
            rec = {k:row[k] for k in ("example_id","document_id","source_name","length_variant")}
            rec.update(method=name,context_sha256=identity_hash,prediction=answer,token_ids=ids,
                answers=row["answers"],**score(answer,row["answers"]),mapping_seconds=preparation,
                timing_samples=[s[3] for s in samples],
                first_answer_token_seconds=[preparation+s[3]["query_first_token_seconds"] for s in samples],
                prefix_tokens=len(prefix),generated_tokens=len(ids),distillation_steps=0,
                translator_parameters=sum(p.numel() for p in module.parameters()),
                cache_coordinates="post-RoPE K; raw V")
            if original_loop_match is not None:
                rec["original_loop_tokens_match"] = original_loop_match
            if row["source_name"] == "synthetic_debug":
                import re
                rec["correct_code_present"] = any(re.search(r"(?<!\d)"+re.escape(g)+r"(?!\d)",answer) is not None for g in row["answers"])
            atomic_json(files[name],rec)
            log(campaign,"Prediction saved",example=index+1,total=len(rows),method=name,f1=rec["f1"],
                seconds=samples[0][3]["generation_seconds"],tokens=len(ids))
            del state,samples
        del source
        batched_reader.clear()
        aggregate(campaign,rows,cfg)
    hashes_after = [parameter_hash(m) for m in models]
    if hashes_after != hashes_before:
        raise RuntimeError("Frozen model weights changed")
    atomic_json(campaign/"frozen-model-verification.json",dict(unchanged=True,sha256=hashes_after))
    result = aggregate(campaign,rows,cfg)
    if result["status"] != "complete":
        raise RuntimeError("Expected prediction matrix incomplete")
    log(campaign,"Comparison complete",predictions=result["completed_predictions"])


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--campaign",required=True)
    parser.add_argument("--config",required=True)
    parser.add_argument("--stage",choices=["fit","evaluate","all"],default="all")
    args=parser.parse_args()
    campaign=Path(args.campaign).resolve()
    cfg=json.loads(Path(args.config).read_text())
    campaign.mkdir(parents=True,exist_ok=True)
    (campaign/"predictions").mkdir(exist_ok=True)
    if (campaign/"config.json").exists() and json.loads((campaign/"config.json").read_text())!=cfg:
        raise RuntimeError("Existing campaign has a different config")
    atomic_json(campaign/"config.json",cfg)
    torch.set_num_threads(4)
    torch.manual_seed(cfg["seed"])
    random.seed(cfg["seed"])
    np.random.seed(cfg["seed"])
    configs=[AutoConfig.from_pretrained(BASE/"input-snapshot/models"/role,local_files_only=True) for role in ("source","target")]
    lock=(ROOT/"results/handoff/.compute.lock").open("a")
    try:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    except BlockingIOError:
        raise RuntimeError("Another project computation is active; leave it running") from None
    try:
        paths={m:campaign/"checkpoints"/(m+".pt") for m in METHODS}
        if args.stage in ("fit","all"):
            paths=fit(campaign,cfg,configs)
        if args.stage in ("evaluate","all"):
            evaluate(campaign,cfg,paths,configs)
    finally:
        lock.close()


if __name__=="__main__":
    main()
