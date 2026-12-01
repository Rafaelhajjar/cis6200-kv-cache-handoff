"""The complete small experiment loop: check, fit, distill, evaluate."""
import gc
import json
from pathlib import Path

import torch

from .common import atomic_json, digest, environment, memory, model_flops, read_jsonl, timed
from .data import audit, prompt, score, summarize, synthetic
from .methods import LinearBridge, Ridge, load_checkpoint, save_checkpoint
from .models import (cache_bytes, continue_logits, generate, kl, load_pair, mount,
                     parameter_hash, prefill, rope_phases, rotate, tensor_ids, unpack)


def check(cfg, run, lengths):
    a, b, tokenizer = load_pair(cfg)
    atomic_json(run / "environment.json", environment(cfg))
    report = {"native": [], "gradient": {}, "negative_controls": {}}
    bounds = cfg["correctness"]
    for length in lengths:
        row = synthetic(tokenizer, "check", 1, [length], cfg["seed"])[0]
        prefix, suffix = prompt(tokenizer, row["context_text"], row["question"])
        _, other_suffix = prompt(tokenizer, row["context_text"], "A different question?")
        assert suffix != other_suffix
        # Include several teacher-forced answer positions in the equivalence test.
        probe = suffix + tokenizer.encode(row["answers"][0], add_special_tokens=False)[:4]
        with torch.no_grad():
            native, secs = timed(lambda: prefill(b, prefix), b.device)
            full = b(tensor_ids(prefix + probe, b), use_cache=False,
                     logits_to_keep=len(probe)).logits
            split = continue_logits(b, probe, native).logits
            roundtrip = continue_logits(b, probe, unpack(mount(native))).logits
            error = float((full.float() - split.float()).abs().max())
            divergence = float(kl(full, split, precise=True))
            roundtrip_error = float((split - roundtrip).abs().max())
            phases = rope_phases(b, len(prefix))
            key = native[0][0]
            rope_error = float((rotate(rotate(key, phases, True), phases) - key.float()).abs().max())
            first = generate(b, tokenizer, suffix, native, 12)
            second = generate(b, tokenizer, suffix, native, 12)
            whole = generate(b, tokenizer, prefix + suffix, None, 12)
        item = dict(document_tokens=length, prefix_tokens=len(prefix), max_logit_error=error,
                    kl=divergence, roundtrip_error=roundtrip_error, rope_roundtrip_error=rope_error,
                    generation_equal=first[1] == second[1] == whole[1],
                    prefix_cache_unchanged=native[0][0].shape[-2] == len(prefix),
                    native_answer=first[0], answer_em=score(first[0], row["answers"])["em"],
                    cache_bytes=cache_bytes(native), prefill_seconds=secs)
        report["native"].append(item)
        atomic_json(run / "checks.json", report)
        print(json.dumps(item), flush=True)
        if error > bounds["max_logit_error"] or abs(divergence) > bounds["max_kl"]:
            raise AssertionError("Native split mismatch; inspect checks.json before interpreting transfer")
        assert roundtrip_error == 0 and rope_error < 1e-4
        assert item["generation_equal"] and item["prefix_cache_unchanged"]
        # The deployed lengths must also support backward through the injected cache.
        with torch.no_grad():
            source_cache = prefill(a, prefix)
            teacher_probe = continue_logits(b, suffix[-3:], native).logits.detach()
        probe_bridge = LinearBridge(a.config, b.config).to(a.device)
        probe_loss = kl(teacher_probe, continue_logits(b, suffix[-3:], probe_bridge(source_cache, a, b)).logits)
        probe_loss.backward()
        gradient_norm = float(torch.nn.utils.clip_grad_norm_(probe_bridge.parameters(), 1.0, error_if_nonfinite=True))
        assert gradient_norm > 0
        item.update(backward_gradient_norm=gradient_norm, memory=memory())
        atomic_json(run / "checks.json", report)
        del source_cache, teacher_probe, probe_bridge, probe_loss
        if length == lengths[0]:
            with torch.no_grad():
                wrong_prefix, _ = prompt(tokenizer, row["context_text"].replace(row["answers"][0], "11111111"), row["question"])
                wrong = generate(b, tokenizer, suffix, prefill(b, wrong_prefix), 12)[0]
                shuffled = tuple((k, v.roll(7, dims=-2)) for k, v in native)
                corrupted = continue_logits(b, suffix, shuffled, last_only=True).logits.cpu()
                report["negative_controls"] = dict(wrong_document_answer=wrong,
                    wrong_document_changed=wrong != first[0],
                    shuffled_values_kl=float(kl(first[2], corrupted[:, -1], precise=True)))
                assert wrong != first[0], "Debug question did not respond to changed evidence"
                assert report["negative_controls"]["shuffled_values_kl"] > 1e-5
        del native, full, split, roundtrip
        gc.collect()
    # Tiny real-model optimization; test gradients through frozen B, not through a mock.
    prefix = tokenizer.encode("An archive of scientific observations. " * 40, add_special_tokens=False)[:64]
    suffix = tokenizer.encode("The next observation describes the", add_special_tokens=False)
    before = [parameter_hash(m) for m in (a, b)]
    with torch.no_grad():
        ca, cb = prefill(a, prefix), prefill(b, prefix)
        teacher = continue_logits(b, suffix, cb).logits.detach()
    bridge = LinearBridge(a.config, b.config).to(a.device)
    optimizer = torch.optim.Adam(bridge.parameters(), lr=1e-3)
    losses = []
    for step in range(4):
        optimizer.zero_grad(set_to_none=True)
        loss = kl(teacher, continue_logits(b, suffix, bridge(ca, a, b)).logits)
        losses.append(float(loss.detach()))
        loss.backward()
        norm = float(torch.nn.utils.clip_grad_norm_(bridge.parameters(), 1.0))
        assert norm > 0 and torch.isfinite(torch.tensor(norm))
        optimizer.step()
        print(f"Learning check {step + 1}/4: KL={losses[-1]:.6f}", flush=True)
    with torch.no_grad():
        final_loss = float(kl(teacher, continue_logits(b, suffix, bridge(ca, a, b)).logits))
    save_checkpoint(run / "smoke.pt", bridge, cfg, "correctness-only", optimizer, 4, losses)
    restored, payload = load_checkpoint(run / "smoke.pt", a, b, cfg)
    with torch.no_grad():
        reload_error = max(float((x - y).abs().max()) for p, q in zip(bridge(ca, a, b), restored(ca, a, b)) for x, y in zip(p, q))
    frozen = before == [parameter_hash(m) for m in (a, b)]
    report["gradient"] = dict(losses=losses, final_loss=final_loss, last_gradient_norm=norm,
                              frozen_weights_unchanged=frozen, reload_error=reload_error,
                              optimizer_saved=payload["optimizer"] is not None)
    atomic_json(run / "checks.json", report)
    assert frozen and reload_error == 0 and final_loss < losses[0]
    assert all(p.grad is None for m in (a, b) for p in m.parameters())
    print("All real-model checks passed.", flush=True)


def training_rows(path, cfg):
    rows = read_jsonl(path)
    audit(rows)
    if not rows or any(r["split"] != "train" or r["source_name"] != "fineweb_edu" for r in rows):
        raise ValueError("Training requires a nonempty, explicitly train-only FineWeb manifest")
    if any(r["tokenizer_revision"] != cfg["target"]["revision"] for r in rows):
        raise ValueError("Training tokenizer revision differs from this model pair")
    return rows, digest(Path(path).read_bytes())


def fit(cfg, run, data):
    rows, data_hash = training_rows(data, cfg)
    a, b, _ = load_pair(cfg)
    spec = cfg["method"]
    bridge = LinearBridge(a.config, b.config, spec["layout"], spec["source_layers"]).to(a.device)
    statistics = Ridge(bridge)
    with torch.no_grad():
        for i, row in enumerate(rows):
            ca, cb = prefill(a, row["prefix_ids"]), prefill(b, row["prefix_ids"])
            statistics.add(bridge, ca, cb, a, b)
            print(f"Ridge {i + 1}/{len(rows)}", flush=True)
            del ca, cb
        statistics.solve(bridge, spec["ridge"])
    save_checkpoint(run / "bridge.pt", bridge, cfg, data_hash)
    atomic_json(run / "fit.json", dict(documents=len(rows), tokens=sum(len(r["prefix_ids"]) for r in rows),
                                       data_sha256=data_hash, parameters=sum(p.numel() for p in bridge.parameters()),
                                       source_supports=bridge.supports))


def distill(cfg, run, data, checkpoint, steps=None):
    rows, data_hash = training_rows(data, cfg)
    a, b, _ = load_pair(cfg)
    bridge, saved = load_checkpoint(checkpoint, a, b, cfg)
    if saved["data_hash"] != data_hash:
        raise ValueError("Training manifest changed since this checkpoint")
    optimizer = torch.optim.Adam(bridge.parameters(), lr=cfg["training"]["learning_rate"])
    start = saved["step"]
    if saved["optimizer"] is not None:
        optimizer.load_state_dict(saved["optimizer"])
        torch.set_rng_state(saved["rng"])
    steps = cfg["training"]["steps"] if steps is None else steps
    if steps <= start:
        raise ValueError("steps is the total desired update count and must exceed checkpoint step")
    losses = saved["losses"][:]
    for step in range(start, steps):
        # Fixed cyclic order makes resume exact and avoids hidden sampler state.
        row = rows[step % len(rows)]
        with torch.no_grad():
            ca, cb = prefill(a, row["prefix_ids"]), prefill(b, row["prefix_ids"])
            teacher = continue_logits(b, row["suffix_ids"], cb).logits.detach()
        del cb
        optimizer.zero_grad(set_to_none=True)
        loss = kl(teacher, continue_logits(b, row["suffix_ids"], bridge(ca, a, b)).logits)
        if not torch.isfinite(loss):
            raise FloatingPointError("Nonfinite distillation loss")
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(bridge.parameters(), 1.0, error_if_nonfinite=True)
        optimizer.step()
        losses.append(float(loss.detach()))
        print(json.dumps(dict(step=step + 1, kl=losses[-1], gradient_norm=float(norm))), flush=True)
        if (step + 1) % cfg["training"]["checkpoint_every"] == 0 or step + 1 == steps:
            save_checkpoint(run / "bridge.pt", bridge, cfg, data_hash, optimizer, step + 1, losses)
            atomic_json(run / "learning_curve.json", dict(losses=losses, data_sha256=data_hash))
        del teacher, ca, loss


def evaluate(cfg, run, data, split="dev", limit=None, checkpoints=()):
    if limit is not None and limit < 1:
        raise ValueError("limit must be positive")
    rows = read_jsonl(data)
    audit(rows)
    rows = [r for r in rows if r["split"] == split and r["answerable"]]
    rows = rows if limit is None else rows[:limit]
    if not rows:
        raise ValueError("No eligible evaluation examples")
    a, b, tokenizer = load_pair(cfg)
    bridges = {}
    checkpoint_meta = {}
    for item in checkpoints:
        name, filename = item.split("=", 1)
        if name in ("native", "reinject", "source", "identity", "no_context") or name in bridges:
            raise ValueError("Duplicate/reserved method name")
        bridges[name], saved = load_checkpoint(filename, a, b, cfg)
        bridges[name].eval()
        checkpoint_meta[name] = dict(path=filename, sha256=digest(Path(filename).read_bytes()),
                                     spec=saved["spec"], supports=saved["supports"], step=saved["step"])
    provenance = dict(data_sha256=digest(Path(data).read_bytes()), split=split,
                      example_ids=[r["example_id"] for r in rows],
                      checkpoints=checkpoint_meta,
                      cost_boundary="independent handoff through first answer token; no cross-question amortization",
                      cost_kind="analytic dense-matmul FLOPs; elementwise/norm/softmax excluded",
                      fidelity="engineering baseline")
    atomic_json(run / "evaluation.json", provenance)
    output = []
    with torch.no_grad(), (run / "predictions.jsonl").open("w") as handle:
        # Warm both models before timing. No overlapping accelerator jobs.
        for model in (a, b):
            continue_logits(model, rows[0]["suffix_ids"], last_only=True)
        for index, row in enumerate(rows):
            prefix, suffix = prompt(tokenizer, row["context_text"], row["question"])
            if prefix != row["prefix_ids"] or suffix != row["suffix_ids"]:
                raise ValueError("Stored prompt tokens do not match current tokenizer/template")
            ca = prefill(a, prefix)  # Sunk original A work, never included in handoff timing.
            cb, native_seconds = timed(lambda: prefill(b, prefix), b.device)
            native_flops = model_flops(b.config, len(prefix))
            _, question_only = prompt(tokenizer, None, row["question"])
            for method in ("native", "no_context", "reinject", "source", "identity", *bridges):
                model = a if method == "source" else b
                query = question_only if method == "no_context" else suffix
                if method in ("native", "reinject"):
                    cache, state_seconds, conversion_flops = cb, native_seconds, native_flops
                elif method == "no_context":
                    cache, state_seconds, conversion_flops = None, 0.0, 0
                elif method in ("identity", "source"):
                    if method == "identity" and (len(ca) != len(cb) or any(ca[i][0].shape[1:] != cb[i][0].shape[1:] for i in range(len(cb)))):
                        raise ValueError("Identity control requires matching cache shapes")
                    cache, state_seconds, conversion_flops = ca, 0.0, 0
                else:
                    cache, state_seconds = timed(lambda: bridges[method](ca, a, b), b.device)
                    conversion_flops = bridges[method].matmul_flops(len(prefix))
                samples = []
                for _ in range(cfg["evaluation"]["timing_repetitions"]):
                    answer, elapsed = timed(lambda: generate(model, tokenizer, query, cache,
                                                           cfg["generation"]["max_new_tokens"]), model.device)
                    samples.append(answer[3])
                prediction, ids, logits, _ = answer
                if method == "native":
                    reference_logits = logits
                past = 0 if cache is None else len(prefix)
                query_flops = model_flops(model.config, len(query), past, logits=1)
                record = {k: row[k] for k in ("example_id", "document_id", "source_name", "length_variant")}
                record.update(method=method, prediction=prediction, answers=row["answers"], token_ids=ids,
                              **score(prediction, row["answers"]), first_token_kl=float(kl(reference_logits, logits, precise=True)),
                              prefix_tokens=len(prefix), query_tokens=len(query),
                              state_seconds=state_seconds, timing_samples=samples,
                              first_answer_token_seconds=[state_seconds + s["query_first_token_seconds"] for s in samples],
                              handoff_matmul_flops=conversion_flops + query_flops,
                              state_matmul_flops=conversion_flops, query_matmul_flops=query_flops,
                              source_cache_bytes=cache_bytes(ca), target_cache_bytes=cache_bytes(cache) if cache else 0,
                              translator_parameters=sum(p.numel() for p in bridges[method].parameters()) if method in bridges else 0)
                handle.write(json.dumps(record, allow_nan=False) + "\n")
                handle.flush()
                output.append(record)
            del ca, cb, cache
            print(f"Evaluated {index + 1}/{len(rows)}: {row['example_id']}", flush=True)
    atomic_json(run / "summary.json", summarize(output, cfg["evaluation"]["bootstrap_samples"], cfg["seed"],
                                               cfg["evaluation"]["min_context_benefit"]))
