"""Resumable four-method local pilot. Run the frozen copy saved with a campaign."""
import argparse
import contextlib
import datetime as dt
import fcntl
import gc
import hashlib
import json
import math
import os
from pathlib import Path
import random
import shutil
import subprocess
import sys
import time
import traceback

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
os.environ.setdefault('TOKENIZERS_PARALLELISM', 'false')
os.environ.setdefault('HF_HUB_OFFLINE', '1')

import torch
from torch.nn import functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer
import yaml

from cis6200_llm_research.handoff.baselines import (
    AffineMap, CacheLink, calibrate_readouts, content_cache, fit_map, select_layers,
)
from cis6200_llm_research.handoff.common import atomic_json, environment, memory, model_flops, timed
from cis6200_llm_research.handoff.data import audit, prompt, score, summarize
from cis6200_llm_research.handoff.models import (
    cache_bytes, continue_logits, freeze, kl, parameter_hash, prefill, rope_phases, rotate, synchronize,
)

CAMPAIGN = None
BACKUP = None
CFG = None


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(8 * 1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def mirror(path):
    target = BACKUP / Path(path).relative_to(CAMPAIGN)
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_suffix(target.suffix + '.copying')
    result = subprocess.run(['cp', '-c', str(path), str(temporary)], capture_output=True)
    if result.returncode:
        shutil.copy2(path, temporary)
    with temporary.open('rb') as handle:
        os.fsync(handle.fileno())
    temporary.replace(target)


def put_json(path, value):
    atomic_json(path, value)
    with Path(path).open('rb') as handle:
        os.fsync(handle.fileno())
    mirror(path)


def event(message, **extra):
    record = dict(at=dt.datetime.now(dt.timezone.utc).isoformat(), message=message, **extra)
    line = json.dumps(record, allow_nan=False) + '\n'
    for root in (CAMPAIGN, BACKUP):
        root.mkdir(parents=True, exist_ok=True)
        with (root / 'events.jsonl').open('a') as f:
            f.write(line)
            f.flush()
            os.fsync(f.fileno())
    print(line.rstrip(), flush=True)


def save_tensor(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + '.writing')
    torch.save(value, temp)
    with temp.open('rb') as f:
        os.fsync(f.fileno())
    temp.replace(path)
    mirror(path)


@contextlib.contextmanager
def stage(name):
    path = CAMPAIGN / 'stages' / (name + '.json')
    start = time.perf_counter()
    meta = dict(stage=name, status='running', started_at=dt.datetime.now(dt.timezone.utc).isoformat())
    put_json(path, meta)
    event('Stage started', stage=name)
    try:
        yield
    except BaseException as error:
        meta.update(status='failed', error=repr(error), traceback=traceback.format_exc())
        raise
    else:
        meta['status'] = 'complete'
    finally:
        meta.update(finished_at=dt.datetime.now(dt.timezone.utc).isoformat(),
                    elapsed_seconds=time.perf_counter() - start, memory=memory())
        put_json(path, meta)
        event('Stage finished', stage=name, status=meta['status'], seconds=meta['elapsed_seconds'])


def load_models():
    models, tokenizers = [], []
    for role in ('source', 'target'):
        location = CAMPAIGN / 'input-snapshot/models' / role
        tokenizers.append(AutoTokenizer.from_pretrained(location, local_files_only=True, trust_remote_code=False))
        model = AutoModelForCausalLM.from_pretrained(location, local_files_only=True,
                  trust_remote_code=False, dtype=torch.float32, attn_implementation='sdpa').to(CFG['device'])
        models.append(freeze(model))
    assert tokenizers[0].get_vocab() == tokenizers[1].get_vocab()
    assert tokenizers[0].chat_template == tokenizers[1].chat_template
    return *models, tokenizers[1]


def cpu_content(cache, model):
    return tuple(tuple(t[0].detach().cpu().contiguous() for t in pair) for pair in content_cache(cache, model))


def prepare_training(tokenizer):
    path = CAMPAIGN / 'training-examples.json'
    if path.exists():
        return json.loads(path.read_text())
    raw_path = CAMPAIGN / 'input-snapshot/project/data/processed/handoff/train.jsonl'
    raw = [json.loads(s) for s in raw_path.read_text().splitlines()]
    audit(raw)
    rng = random.Random(CFG['seed'])
    raw = sorted(raw, key=lambda r: r['document_id'])
    rng.shuffle(raw)
    fit_docs, validation_docs = raw[:24], raw[24:]
    groups = {}
    for split, rows in [('fit', fit_docs), ('validation', validation_docs)]:
        prepared = []
        for row in rows:
            ids = tokenizer.encode(row['context_text'], add_special_tokens=False)
            largest = min(1024, len(ids) - 48)
            for length in sorted(set([min(256, largest), largest])):
                if length < 64:
                    continue
                prepared.append(dict(document_id=row['document_id'],
                                     example_id=f"{row['example_id']}-{length}",
                                     prefix_ids=ids[:length], query_ids=ids[length:length + 16],
                                     continuation_ids=ids[length + 16:length + 48]))
        groups[split] = prepared
    groups['fit_documents'] = [r['document_id'] for r in fit_docs]
    groups['validation_documents'] = [r['document_id'] for r in validation_docs]
    groups['source_manifest_sha256'] = sha(raw_path)
    assert not set(groups['fit_documents']) & set(groups['validation_documents'])
    put_json(path, groups)
    return groups


def collect_statistics(a, b, training):
    path = CAMPAIGN / 'sampled-calibration-features.pt'
    if path.exists():
        payload = torch.load(path, map_location='cpu', weights_only=True)
        return payload['source'], payload['target']
    source, target = [[] for _ in a.model.layers], [[] for _ in b.model.layers]
    # One longest prefix per fitting document. Keep exactly matching sampled positions.
    by_doc = {}
    for row in training['fit']:
        if len(row['prefix_ids']) > len(by_doc.get(row['document_id'], {}).get('prefix_ids', [])):
            by_doc[row['document_id']] = row
    provenance = []
    with torch.no_grad():
        for index, row in enumerate(by_doc.values()):
            n = len(row['prefix_ids'])
            positions = torch.linspace(0, n - 1, min(CFG['sampled_positions_per_document'], n)).long()
            for model, output in [(a, source), (b, target)]:
                content = cpu_content(prefill(model, row['prefix_ids']), model)
                for i, pair in enumerate(content):
                    output[i].append(tuple(t[:, positions, :].clone() for t in pair))
                del content
            provenance.append(dict(document_id=row['document_id'], prefix_ids=row['prefix_ids'], positions=positions.tolist()))
            event('Calibration features collected', document=index + 1, total=len(by_doc))
            if CFG['device'] == 'mps':
                torch.mps.empty_cache()
    source = tuple(tuple(torch.cat([p[k] for p in layer], 1) for k in (0, 1)) for layer in source)
    target = tuple(tuple(torch.cat([p[k] for p in layer], 1) for k in (0, 1)) for layer in target)
    save_tensor(path, dict(source=source, target=target, provenance=provenance,
                          coordinates='source/target post-key-norm pre-RoPE keys, raw values',
                          training_manifest_sha256=sha(CAMPAIGN / 'training-examples.json')))
    return source, target


def save_checkpoint(name, module, optimizer=None, step=0, history=None, validation=None):
    gc.collect()
    if CFG['device'] == 'mps':
        torch.mps.synchronize()
        torch.mps.empty_cache()

    def cpu_tree(value):
        if torch.is_tensor(value):
            return value.detach().cpu()
        if isinstance(value, dict):
            return {k: cpu_tree(v) for k, v in value.items()}
        if isinstance(value, list):
            return [cpu_tree(v) for v in value]
        if isinstance(value, tuple):
            return tuple(cpu_tree(v) for v in value)
        return value

    folder = CAMPAIGN / 'checkpoints' / name
    path = folder / f'step-{step:06d}.pt'
    kind = 'cachelink' if isinstance(module, CacheLink) else 'affine'
    payload = dict(schema=1, name=name, kind=kind, spec=module.spec, config=CFG,
                   training_sha256=sha(CAMPAIGN / 'training-examples.json'), step=step,
                   history=history or [], validation=validation,
                   state={k: v.detach().cpu() for k, v in module.state_dict().items()
                          if kind != 'cachelink' or not k.startswith('base.')},
                   base_checkpoint='checkpoints/cfm/step-000000.pt' if kind == 'cachelink' else None,
                   optimizer=cpu_tree(optimizer.state_dict()) if optimizer else None,
                   rng_cpu=torch.get_rng_state(), rng_mps=torch.mps.get_rng_state() if CFG['device'] == 'mps' else None)
    save_tensor(path, payload)
    put_json(folder / 'latest.json', dict(path=str(path.relative_to(CAMPAIGN)), sha256=sha(path), step=step))
    return path


def load_checkpoint(path, device='cpu'):
    payload = torch.load(path, map_location='cpu', weights_only=True)
    if payload['config'] != CFG or payload['training_sha256'] != sha(CAMPAIGN / 'training-examples.json'):
        raise ValueError('Checkpoint config/training manifest mismatch')
    if payload['kind'] == 'affine':
        module = AffineMap(**payload['spec'])
        module.load_state_dict(payload['state'])
    else:
        base, _ = load_checkpoint(CAMPAIGN / payload['base_checkpoint'])
        spec = payload['spec']
        module = CacheLink(base, spec['stem_width'], spec['fusion_width'])
        result = module.load_state_dict(payload['state'], strict=False)
        assert not result.unexpected_keys and all(k.startswith('base.') for k in result.missing_keys)
    return module.to(device), payload


def training_loss(module, row, a, b, ce_weight=0.0):
    query, continuation = row['query_ids'], row['continuation_ids']
    probe = query + continuation[:-1]
    with torch.no_grad():
        ca, cb = prefill(a, row['prefix_ids']), prefill(b, row['prefix_ids'])
        teacher = continue_logits(b, probe, cb).logits[:, len(query) - 1:].detach()
    student = continue_logits(b, probe, module(ca, a, b)).logits[:, len(query) - 1:]
    divergence = kl(teacher, student)
    ce = F.cross_entropy(student.reshape(-1, student.shape[-1]), torch.tensor(continuation, device=b.device))
    return divergence + ce_weight * ce, divergence.detach(), ce.detach()


@torch.no_grad()
def validation_loss(module, rows, a, b):
    # Fixed document-disjoint validation data; never QA evaluation examples.
    values = [float(training_loss(module, r, a, b)[1]) for r in rows]
    return dict(mean_kl=sum(values) / len(values), example_kl=values,
                example_ids=[r['example_id'] for r in rows])


def train_method(name, module, training, a, b, ce_weight):
    folder = CAMPAIGN / 'checkpoints' / name
    complete = folder / 'complete.json'
    if complete.exists():
        return
    initial = folder / 'step-000000.pt'
    history, start = [], 0
    optimizer = torch.optim.AdamW([p for p in module.parameters() if p.requires_grad], lr=CFG['learning_rate'], weight_decay=0)
    latest = folder / 'latest.json'
    if latest.exists():
        module, saved = load_checkpoint(CAMPAIGN / json.loads(latest.read_text())['path'], a.device)
        optimizer = torch.optim.AdamW([p for p in module.parameters() if p.requires_grad], lr=CFG['learning_rate'], weight_decay=0)
        if saved['optimizer'] is not None:
            optimizer.load_state_dict(saved['optimizer'])
        history, start = saved['history'], saved['step']
        torch.set_rng_state(saved['rng_cpu'])
        if saved['rng_mps'] is not None:
            torch.mps.set_rng_state(saved['rng_mps'])
    baseline = validation_loss(module, training['validation'], a, b)
    if not initial.exists():
        save_checkpoint(name, module, optimizer, 0, history, baseline)
    best = json.loads((folder / 'best.json').read_text()) if (folder / 'best.json').exists() else dict(mean_kl=baseline['mean_kl'], path=str(initial.relative_to(CAMPAIGN)), step=0)
    put_json(folder / 'best.json', best)
    for step in range(start, CFG['training_steps']):
        started = time.perf_counter()
        warmup = max(1, int(CFG['training_steps'] * 0.05))
        factor = min(1, (step + 1) / warmup) * 0.5 * (1 + math.cos(math.pi * max(0, step - warmup) / max(1, CFG['training_steps'] - warmup)))
        for group in optimizer.param_groups:
            group['lr'] = CFG['learning_rate'] * factor
        row = training['fit'][step % len(training['fit'])]
        optimizer.zero_grad(set_to_none=True)
        loss, divergence, ce = training_loss(module, row, a, b, ce_weight)
        if not torch.isfinite(loss):
            raise FloatingPointError(f'{name}: nonfinite training loss at {step}')
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_([p for p in module.parameters() if p.requires_grad], 1.0, error_if_nonfinite=True)
        optimizer.step()
        record = dict(step=step + 1, example_id=row['example_id'], loss=float(loss.detach()), kl=float(divergence),
                      ce=float(ce), gradient_norm=float(norm), learning_rate=optimizer.param_groups[0]['lr'],
                      seconds=time.perf_counter() - started)
        history.append(record)
        event('Training update', method=name, **record)
        if (step + 1) % CFG['checkpoint_every'] == 0 or step + 1 == CFG['training_steps']:
            validation = validation_loss(module, training['validation'], a, b)
            path = save_checkpoint(name, module, optimizer, step + 1, history, validation)
            if validation['mean_kl'] < best['mean_kl']:
                best = dict(mean_kl=validation['mean_kl'], path=str(path.relative_to(CAMPAIGN)), step=step + 1)
                put_json(folder / 'best.json', best)
            put_json(folder / 'learning-curve.json', dict(history=history, best=best, latest_validation=validation))
            event('Checkpoint saved', method=name, step=step + 1, validation_kl=validation['mean_kl'], best=best)
        del loss
        if (step + 1) % 10 == 0 and CFG['device'] == 'mps':
            gc.collect()
            torch.mps.empty_cache()
    put_json(complete, dict(best=best, updates=CFG['training_steps'], fidelity='paper mechanism, bounded common-data pilot'))


def prepare_methods(a, b, training):
    source, target = collect_statistics(a, b, training)
    if CFG['device'] == 'mps':
        torch.mps.empty_cache()
    supports_path = CAMPAIGN / 'layer-selection.json'
    if supports_path.exists():
        supports = json.loads(supports_path.read_text())['supports']
    else:
        supports, scores = select_layers(source, target, CFG['source_layers'], progress=event)
        put_json(supports_path, dict(supports=supports, scores=scores, source_layers=CFG['source_layers']))
    for name, layout, support, pinv in [
        ('cfm', 'dense', supports, False),
        ('cachebridge_initial', 'headwise', supports, False),
        ('kv_lingo', 'dense', [[i] for i in range(len(target))], True),
    ]:
        initial = CAMPAIGN / 'checkpoints' / name / 'step-000000.pt'
        if not initial.exists():
            with stage('fit-' + name):
                module = AffineMap(b.config.num_key_value_heads, b.config.head_dim, support, layout)
                report = fit_map(module, source, target, pseudoinverse=pinv, progress=event)
                put_json(CAMPAIGN / 'fitting' / (name + '.json'), report)
                save_checkpoint(name, module)
                del module
    if not (CAMPAIGN / 'checkpoints/cachebridge/step-000000.pt').exists():
        with stage('cachebridge-readout-calibration'):
            module, _ = load_checkpoint(CAMPAIGN / 'checkpoints/cachebridge_initial/step-000000.pt', b.device)
            documents = []
            selected = {}
            for row in training['fit']:
                selected.setdefault(row['document_id'], row)
            with torch.no_grad():
                for row in list(selected.values())[:CFG['readout_documents']]:
                    documents.append(dict(document_id=row['document_id'], query_ids=row['query_ids'],
                                          source=cpu_content(prefill(a, row['prefix_ids']), a),
                                          native=cpu_content(prefill(b, row['prefix_ids']), b)))
                report = calibrate_readouts(module, b, documents, source, target, progress=event)
            put_json(CAMPAIGN / 'fitting/cachebridge-readouts.json', report)
            put_json(CAMPAIGN / 'fitting/cachebridge-documents.json', [dict(document_id=d['document_id'], query_ids=d['query_ids']) for d in documents])
            save_checkpoint('cachebridge', module)
            del module, documents
    del source, target
    gc.collect()
    torch.mps.empty_cache()
    for name, ce_weight in [('kv_lingo', 0.0), ('cachelink', 1.0)]:
        if (CAMPAIGN / 'checkpoints' / name / 'complete.json').exists():
            continue
        with stage('train-' + name):
            if name == 'kv_lingo':
                module, _ = load_checkpoint(CAMPAIGN / 'checkpoints/kv_lingo/step-000000.pt', a.device)
            else:
                base, _ = load_checkpoint(CAMPAIGN / 'checkpoints/cfm/step-000000.pt')
                module = CacheLink(base, CFG['stem_width'], CFG['fusion_width']).to(a.device)
                del base
            train_method(name, module, training, a, b, ce_weight)
            del module
            gc.collect()
            torch.mps.empty_cache()


def generate_trace(model, tokenizer, query, cache):
    """Time generation, then collect probability diagnostics outside the timer."""
    synchronize(model.device)
    start = time.perf_counter()
    out = continue_logits(model, query, cache, last_only=True)
    first = int(out.logits[0, -1].argmax())
    synchronize(model.device)
    first_seconds = time.perf_counter() - start
    ids, logits = [], []
    eos = model.generation_config.eos_token_id
    eos = set(eos if isinstance(eos, list) else [eos])
    for step in range(CFG['max_new_tokens']):
        current = first if step == 0 else int(out.logits[0, -1].argmax())
        ids.append(current)
        logits.append(out.logits[0, -1].detach())
        if current in eos or step + 1 == CFG['max_new_tokens']:
            break
        n = out.past_key_values.get_seq_length()
        out = model(input_ids=torch.tensor([[current]], device=model.device),
                    past_key_values=out.past_key_values, use_cache=True,
                    cache_position=torch.tensor([n], device=model.device),
                    attention_mask=torch.ones(1, n + 1, device=model.device, dtype=torch.long),
                    logits_to_keep=1)
    synchronize(model.device)
    generation_seconds = time.perf_counter() - start
    raw = torch.stack(logits).float().cpu()
    logp = raw.log_softmax(-1)
    values, indices = logp.topk(20, -1)
    trace = dict(token_ids=ids, selected_logprob=logp[torch.arange(len(ids)), ids].tolist(),
                 entropy=(-(logp.exp() * logp).sum(-1)).tolist(),
                 top20_token_ids=indices.tolist(), top20_logprob=values.tolist())
    return dict(prediction=tokenizer.decode(ids, skip_special_tokens=True).strip(), token_ids=ids,
                first_logits=raw[0], token_trace=trace,
                stop_reason='eos' if ids[-1] in eos else 'token_limit',
                timing=dict(query_first_token_seconds=first_seconds, generation_seconds=generation_seconds))


def cache_diagnostics(actual, reference):
    if actual is None:
        return None
    result = []
    for layer, (pair, native) in enumerate(zip(actual, reference)):
        item = dict(layer=layer)
        for kind, x, y in zip('KV', pair, native):
            x, y = x.float(), y.float()
            difference = (x - y).square()
            error = difference.sum((0, 2, 3))
            power = y.square().sum((0, 2, 3))
            cosine = (x * y).sum((0, 2, 3)) / (
                x.square().sum((0, 2, 3)).sqrt() * power.sqrt()).clamp_min(1e-20)
            item[kind] = dict(error_sum=error.cpu().tolist(), reference_power=power.cpu().tolist(),
                              nmse=(error / power.clamp_min(1e-20)).cpu().tolist(),
                              cosine=cosine.cpu().tolist())
        result.append(item)
    token_metrics = {}
    for kind, index in [('K', 0), ('V', 1)]:
        error, power = None, None
        for a, b in zip(actual, reference):
            e = (a[index].float() - b[index].float()).square().sum((0, 1, 3))
            p = b[index].float().square().sum((0, 1, 3))
            error = e if error is None else error + e
            power = p if power is None else power + p
        token_metrics[kind] = dict(error_sum=error.cpu().tolist(), reference_power=power.cpu().tolist(),
                                   nmse=(error / power.clamp_min(1e-20)).cpu().tolist())
    return dict(coordinates='post-RoPE ordinary cache', layers=result, by_token=token_metrics)


def gold_probe(model, tokenizer, row, query, cache):
    ids = tokenizer.encode(row['answers'][0], add_special_tokens=False)[:32]
    if not ids:
        return None, None
    logits = continue_logits(model, query + ids[:-1], cache).logits[:, len(query) - 1:][0].float().cpu()
    logp = logits.log_softmax(-1)
    correct = logp[torch.arange(len(ids)), ids]
    return logits, dict(token_ids=ids, gold_logprob=correct.tolist(),
                         mean_gold_nll=float(-correct.mean()), truncated=len(ids) == 32)


def output_key(example_id, method):
    return hashlib.sha256(example_id.encode()).hexdigest()[:20] + '-' + method


def make_report(records):
    methods = sorted({r['method'] for r in records})
    stats = summarize(records, CFG['bootstrap_samples'], CFG['seed'], CFG['min_context_benefit'])
    costs = {}
    cells = sorted({(r['source_name'], str(r['length_variant'])) for r in records})
    for cell in cells:
        costs['/'.join(cell)] = {}
        for method in methods:
            rows = [r for r in records if r['method'] == method and (r['source_name'], str(r['length_variant'])) == cell]
            if not rows:
                continue
            values = sorted(t for r in rows for t in r['first_answer_token_seconds'])
            costs['/'.join(cell)][method] = dict(
                examples=len(rows), mean_handoff_seconds=sum(values) / len(values),
                median_handoff_seconds=values[len(values) // 2],
                mean_matmul_flops=sum(r['handoff_matmul_flops'] for r in rows) / len(rows),
                mean_output_tokens=sum(len(r['token_ids']) for r in rows) / len(rows),
                token_limit_fraction=sum(r['stop_reason'] == 'token_limit' for r in rows) / len(rows),
                mean_first_token_kl=sum(r['first_token_kl'] for r in rows) / len(rows))
    return dict(quality=stats, costs=costs, independent_document_groups=len({r['document_id'] for r in records}),
                fidelity=CFG['fidelity'], interpretation='exploratory development comparison; no final holdout')


def evaluate_methods(a, b, tokenizer):
    # Complete the optimization record: initialization validation can be
    # recomputed exactly from the archived checkpoint and disjoint text split.
    audit_path = CAMPAIGN / 'initial-validation.json'
    if not audit_path.exists():
        with stage('initial-validation-audit'):
            training = json.loads((CAMPAIGN / 'training-examples.json').read_text())
            initial_validation = {}
            for name in ('cfm', 'kv_lingo', 'cachebridge'):
                module, _ = load_checkpoint(CAMPAIGN / 'checkpoints' / name / 'step-000000.pt', b.device)
                initial_validation[name] = validation_loss(module, training['validation'], a, b)
                del module
                gc.collect()
                torch.mps.empty_cache()
            initial_validation['cachelink'] = dict(initial_validation['cfm'],
                note='Exactly zero-initialized residual: initial function equals CFM')
            put_json(audit_path, initial_validation)
    with stage('evaluate-98-examples'):
        data_path = CAMPAIGN / 'evaluation-examples.jsonl'
        rows = [json.loads(s) for s in data_path.read_text().splitlines()]
        audit(rows)
        assert len(rows) == 98 and all(r['split'] == 'dev' for r in rows)
        assert sha(data_path) == json.loads((CAMPAIGN / 'evaluation-selection.json').read_text())['sha256']
        paths = dict(cfm=CAMPAIGN / 'checkpoints/cfm/step-000000.pt',
                     cachebridge=CAMPAIGN / 'checkpoints/cachebridge/step-000000.pt')
        for name in ('kv_lingo', 'cachelink'):
            complete = json.loads((CAMPAIGN / 'checkpoints' / name / 'complete.json').read_text())
            paths[name] = CAMPAIGN / complete['best']['path']
        modules, metadata = {}, {}
        for name, path in paths.items():
            module, saved = load_checkpoint(path, b.device)
            modules[name] = module.eval().requires_grad_(False)
            metadata[name] = dict(path=str(path.relative_to(CAMPAIGN)), sha256=sha(path),
                                  step=saved['step'], spec=saved['spec'], kind=saved['kind'])
        code_root = Path(__file__).resolve().parents[1]
        code_hashes = {str(p.relative_to(code_root)): sha(p) for folder in ('src', 'scripts')
                       for p in (code_root / folder).rglob('*.py')}
        context = dict(config=CFG, evaluation_sha256=sha(data_path), methods=metadata, code_files=code_hashes,
                       cost_boundary='independent warm-model handoff through first answer token; source prefix pass sunk',
                       diagnostics='outside timed generation; each question and condition starts with an isolated prefix cache')
        context_hash = hashlib.sha256(json.dumps(context, sort_keys=True).encode()).hexdigest()
        context['context_sha256'] = context_hash
        old_context = CAMPAIGN / 'evaluation-context.json'
        if old_context.exists() and json.loads(old_context.read_text())['context_sha256'] != context_hash:
            raise ValueError('Evaluation context changed; use a new campaign for different code/checkpoints')
        put_json(old_context, context)
        methods = ['native', 'no_context', 'reinject', 'source', 'identity', 'cfm', 'kv_lingo', 'cachebridge', 'cachelink']
        completed = {}
        for path in (CAMPAIGN / 'predictions').glob('*.json'):
            record = json.loads(path.read_text())
            assert record['context_sha256'] == context_hash
            if not (CAMPAIGN / record['raw_logits_path']).exists():
                raise FileNotFoundError(record['raw_logits_path'])
            completed[(record['example_id'], record['method'])] = record
        records = list(completed.values())
        with torch.no_grad():
            for model in (a, b):
                continue_logits(model, rows[0]['suffix_ids'], last_only=True)
            for index, row in enumerate(rows):
                if all((row['example_id'], m) in completed for m in methods):
                    continue
                prefix, suffix = prompt(tokenizer, row['context_text'], row['question'])
                assert prefix == row['prefix_ids'] and suffix == row['suffix_ids']
                ca, source_seconds = timed(lambda: prefill(a, prefix), a.device)
                cb, native_seconds = timed(lambda: prefill(b, prefix), b.device)
                _, question_only = prompt(tokenizer, None, row['question'])
                native_record = completed.get((row['example_id'], 'native'))
                if native_record:
                    raw = torch.load(CAMPAIGN / native_record['raw_logits_path'], weights_only=True)
                    reference_first, reference_gold = raw['first_logits'], raw['gold_logits']
                for method in methods:
                    if (row['example_id'], method) in completed:
                        continue
                    model = a if method == 'source' else b
                    query = question_only if method == 'no_context' else suffix
                    if method in ('native', 'reinject'):
                        cache, state_seconds = cb, native_seconds
                        state_flops = model_flops(b.config, len(prefix))
                    elif method == 'no_context':
                        cache, state_seconds, state_flops = None, 0.0, 0
                    elif method in ('source', 'identity'):
                        cache, state_seconds, state_flops = ca, 0.0, 0
                    else:
                        cache, state_seconds = timed(lambda: modules[method](ca, a, b), b.device)
                        state_flops = modules[method].matmul_flops(len(prefix))
                    results = [generate_trace(model, tokenizer, query, cache) for _ in range(CFG['timing_repetitions'])]
                    assert all(r['token_ids'] == results[0]['token_ids'] for r in results)
                    generated = results[0]
                    gold_logits, gold = gold_probe(model, tokenizer, row, query, cache)
                    if method == 'native':
                        reference_first, reference_gold = generated['first_logits'], gold_logits
                    if method == 'reinject':
                        assert generated['token_ids'] == completed[(row['example_id'], 'native')]['token_ids']
                    raw_path = CAMPAIGN / 'raw-logits' / (output_key(row['example_id'], method) + '.pt')
                    save_tensor(raw_path, dict(first_logits=generated['first_logits'],
                                              gold_logits=gold_logits if method == 'native' else None))
                    if gold is not None:
                        logp, logq = reference_gold.double().log_softmax(-1), gold_logits.double().log_softmax(-1)
                        gold['native_to_method_kl_by_token'] = (logp.exp() * (logp - logq)).sum(-1).tolist()
                    query_flops = model_flops(model.config, len(query), 0 if cache is None else len(prefix), logits=1)
                    record = {k: row[k] for k in ('example_id', 'document_id', 'source_name', 'length_variant')}
                    record.update(context_sha256=context_hash, method=method,
                                  prediction=generated['prediction'], token_ids=generated['token_ids'],
                                  stop_reason=generated['stop_reason'], answers=row['answers'],
                                  **score(generated['prediction'], row['answers']),
                                  first_token_kl=float(kl(reference_first, generated['first_logits'], precise=True)),
                                  gold_continuation=gold, generation_trace=generated['token_trace'],
                                  prefix_tokens=len(prefix), query_tokens=len(query),
                                  state_seconds=state_seconds, timing_samples=[r['timing'] for r in results],
                                  first_answer_token_seconds=[state_seconds + r['timing']['query_first_token_seconds'] for r in results],
                                  handoff_matmul_flops=state_flops + query_flops,
                                  state_matmul_flops=state_flops, query_matmul_flops=query_flops,
                                  source_original_prefill_seconds=source_seconds,
                                  source_original_prefill_matmul_flops=model_flops(a.config, len(prefix)),
                                  source_cache_bytes=cache_bytes(ca), target_cache_bytes=cache_bytes(cache) if cache else 0,
                                  translator_parameters=sum(p.numel() for p in modules[method].parameters()) if method in modules else 0,
                                  cache_diagnostics=cache_diagnostics(cache, cb),
                                  raw_logits_path=str(raw_path.relative_to(CAMPAIGN)), memory=memory())
                    record_path = CAMPAIGN / 'predictions' / (output_key(row['example_id'], method) + '.json')
                    put_json(record_path, record)
                    completed[(row['example_id'], method)] = record
                    records.append(record)
                    event('Prediction saved', example=index + 1, total=len(rows), method=method,
                          example_id=row['example_id'], em=record['em'], f1=record['f1'])
                    del results, generated, gold_logits, cache
                # Materialize an easy-to-use aggregate after every complete example.
                finished = [r for r in records if all((r['example_id'], m) in completed for m in methods)]
                put_json(CAMPAIGN / 'summary-partial.json', make_report(finished))
                del ca, cb
        records = [completed[(row['example_id'], method)] for row in rows for method in methods]
        destination = CAMPAIGN / 'predictions.jsonl'
        with destination.open('w') as f:
            for record in records:
                f.write(json.dumps(record, allow_nan=False) + '\n')
            f.flush()
            os.fsync(f.fileno())
        mirror(destination)
        put_json(CAMPAIGN / 'summary.json', make_report(records))
        event('Evaluation complete', examples=len(rows), conditions=len(methods), prediction_records=len(records))


def main():
    global CAMPAIGN, BACKUP, CFG
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--campaign', type=Path, required=True)
    parser.add_argument('--stage', choices=['prepare', 'evaluate', 'all'], default='all')
    parser.add_argument('--wait-for-lock', action='store_true', help='Queue behind another project GPU job')
    args = parser.parse_args()
    CAMPAIGN = args.campaign.resolve()
    BACKUP = Path('/Users/rafaelhajjar/Documents/Research Backups/CIS6200') / CAMPAIGN.name
    CFG = json.loads((CAMPAIGN / 'config.json').read_text())
    torch.set_num_threads(CFG['cpu_threads'])
    random.seed(CFG['seed'])
    torch.manual_seed(CFG['seed'])
    if CFG['device'] == 'mps' and not torch.backends.mps.is_available():
        raise RuntimeError('MPS is unavailable in this process; launch outside the restricted GPU sandbox.')
    project = Path(json.loads((CAMPAIGN / 'input-snapshot/snapshot.json').read_text())['original_root'])
    lock = (project / 'results/handoff/.compute.lock').open('a')
    try:
        if args.wait_for_lock:
            event('Waiting for exclusive project GPU access')
        fcntl.flock(lock, fcntl.LOCK_EX | (0 if args.wait_for_lock else fcntl.LOCK_NB))
    except BlockingIOError:
        raise RuntimeError('Another handoff computation is active; serialize accelerator work.') from None
    try:
        with stage('load-models'):
            a, b, tokenizer = load_models()
            put_json(CAMPAIGN / 'environment.json', environment(dict(device=CFG['device'], dtype='float32', attention='sdpa')))
        hashes = [parameter_hash(m) for m in (a, b)]
        put_json(CAMPAIGN / 'model-parameter-hashes.json', dict(source=hashes[0], target=hashes[1]))
        training = prepare_training(tokenizer)
        if args.stage in ('prepare', 'all'):
            prepare_methods(a, b, training)
        if args.stage in ('evaluate', 'all'):
            evaluate_methods(a, b, tokenizer)
        if hashes != [parameter_hash(m) for m in (a, b)]:
            raise AssertionError('Frozen model weights changed')
        event('Requested campaign stages finished; frozen model hashes unchanged', stage=args.stage)
    finally:
        lock.close()


if __name__ == '__main__':
    main()
