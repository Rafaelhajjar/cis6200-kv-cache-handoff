"""Versioned matched two-fact QA supervision; separate from the one-fact study.

Both questions remain in the latent schedule. Architecture, MSE initialization,
AdamW settings and global clipping are unchanged. Preparation is not execution.
"""
import argparse
from collections import OrderedDict
import fcntl
import gc
import hashlib
import json
import random
import shutil
import time
from pathlib import Path

from run_no_distillation_comparison import (
    ROOT, BASE, make_module, sha, save_pt, atomic_json, freeze, prefill,
    parameter_hash, generate_lazy, native_generate, synchronize, torch,
    AutoModelForCausalLM, AutoTokenizer,
)
from run_lazy_qa_gate import cpu_tree
from qa_lazy_reader import QALazyAttention
from cis6200_llm_research.handoff.data import score, prompt
from torch.nn import functional as F
from autoresearch_twofact_training_data import (
    training_order, validate_training_rows, decoder_contract, validate_prediction, conditional_pair_score,
)


def read_rows(path):
    value = Path(path).read_text()
    rows = json.loads(value) if value.lstrip().startswith('[') else [json.loads(x) for x in value.splitlines() if x.strip()]
    ids = [r['example_id'] for r in rows]
    if len(ids) != len(set(ids)):
        raise ValueError('Duplicate example IDs')
    groups = {}
    for row in rows:
        key = row['document_id']
        if key in groups and groups[key] != row['split']:
            raise ValueError('Underlying document crosses splits')
        groups[key] = row['split']
    return rows


def group_score(records):
    groups = {}
    for record in records:
        key = str(record['length_variant'])
        groups.setdefault(key, []).append(record)
    return {k:dict(n=len(v), em=sum(x['em'] for x in v)/len(v),
                   f1=sum(x['f1'] for x in v)/len(v),
                   code_presence=sum(x.get('code_present',False) for x in v)/len(v),
                   eos=sum(x['terminated_with_eos'] for x in v)/len(v))
            for k,v in groups.items()}


class SourceCache:
    """A bounded CPU LRU; a long row may be used without being retained."""
    def __init__(self, model, budget):
        self.model = model
        self.budget = budget
        self.used = 0
        self.items = OrderedDict()
        self.prefill_seconds = 0.0
        self.hits = 0
        self.misses = 0

    def get(self, row):
        key = hashlib.sha256(json.dumps(row['prefix_ids']).encode()).hexdigest()
        if key in self.items:
            self.hits += 1
            value, size = self.items.pop(key)
            self.items[key] = (value,size)
            return tuple((k.to(self.model.device),v.to(self.model.device)) for k,v in value)
        self.misses += 1
        synchronize(self.model.device)
        started = time.perf_counter()
        with torch.no_grad():
            value = prefill(self.model,row['prefix_ids'])
        synchronize(self.model.device)
        self.prefill_seconds += time.perf_counter()-started
        size = sum(t.numel()*t.element_size() for pair in value for t in pair)
        if size <= self.budget:
            while self.items and self.used+size > self.budget:
                _,(_,removed) = self.items.popitem(last=False)
                self.used -= removed
            self.items[key] = (cpu_tree(value),size)
            self.used += size
        return value


def gold_objective(bridge,a,b,row,source):
    state = bridge.compile(source,a,b,row['prefix_ids'])
    gold = row['gold_ids']
    logits,_ = bridge.continue_logits(b,row['suffix_ids']+gold[:-1],state)
    selected = logits[:,len(row['suffix_ids'])-1:]
    labels = torch.tensor([gold],device=b.device)
    if selected.shape[1] != len(gold):
        raise ValueError('Gold token alignment differs')
    loss = F.cross_entropy(selected.reshape(-1,selected.shape[-1]),labels.flatten())
    return loss,selected


@torch.no_grad()
def validation(bridge,a,b,rows,cache,reader):
    bridge.eval()
    records = []
    for row in rows:
        reader.clear()
        source = cache.get(row)
        loss,logits = gold_objective(bridge,a,b,row,source)
        gold = row['gold_ids']
        probs = logits[0].float().softmax(-1)
        records.append(dict(example_id=row['example_id'],document_id=row['document_id'],
                            length_variant=row['length_variant'],ce=float(loss.cpu()),
                            first_ce=float(-probs[0,gold[0]].clamp_min(1e-38).log().cpu()),
                            eos_probability=float(probs[-1,gold[-1]].cpu())))
        del source,loss,logits,probs
    reader.clear()
    # Equal document weighting; question counts and lengths do not create
    # artificial independent documents.
    grouped = {}
    for r in records:
        grouped.setdefault(r['document_id'],[]).append(r['ce'])
    mean = sum(sum(v)/len(v) for v in grouped.values())/len(grouped)
    return dict(mean_document_ce=mean,records=records,documents=len(grouped))


def memory():
    if not torch.backends.mps.is_available():
        return {}
    return dict(mps_current_bytes=torch.mps.current_allocated_memory(),
                mps_driver_bytes=torch.mps.driver_allocated_memory())


def gradient_groups(bridge):
    groups = {}
    for name,p in bridge.named_parameters():
        if not p.requires_grad:
            continue
        if p.grad is None:
            raise RuntimeError('Missing adapter gradient: '+name)
        if not torch.isfinite(p.grad).all():
            raise RuntimeError('Nonfinite gradient: '+name)
        if name.startswith('mapper.'):
            # AffineMap ParameterLists alternate K/V for each target layer.
            label = 'key' if int(name.rsplit('.',1)[-1])%2==0 else 'value'
        else:
            label = 'router' if 'router' in name else ('key' if 'key' in name else 'value')
        groups[label] = groups.get(label,0.0)+float(p.grad.detach().float().square().sum().cpu())
    return {k:v**.5 for k,v in groups.items()}


def make_bridge(arm,a,b,config):
    if arm.startswith('lazy'):
        import cis6200_llm_research.handoff.architecture_routed_lazy as implementation
        reader = QALazyAttention()
        implementation.lazy_affine_attention = reader
        bridge = make_module('routed_lazy_mse',a.config,b.config)
        bridge.checkpoint_reader = True
        initial = ROOT/config['initial_lazy']
        saved = torch.load(initial,map_location='cpu',weights_only=True)
        bridge.load_state_dict(saved['state'])
    else:
        from autoresearch_dense_reader import DenseQABridge
        mapper = make_module('dense_mse',a.config,b.config)
        initial = ROOT/config['initial_dense']
        saved = torch.load(initial,map_location='cpu',weights_only=True)
        mapper.load_state_dict(saved['state'])
        bridge = DenseQABridge(mapper,a.config,b.config,checkpoint_reader=True)
        class EmptyReader:
            def clear(self): pass
        reader = EmptyReader()
    del saved
    return bridge.to(b.device),reader,initial


def checkpoint_state(path,bridge,optimizer,identity,step,best,history):
    value = dict(identity=identity,step=step,state=cpu_tree(bridge.state_dict()),
                 best=best,history=history,rng_cpu=torch.get_rng_state(),
                 rng_python=random.getstate(),rng_mps=torch.mps.get_rng_state())
    if optimizer is not None:
        value['optimizer'] = cpu_tree(optimizer.state_dict())
    save_pt(path,value)


@torch.no_grad()
def capture_states(folder,bridge,a,b,tok,row,record,source):
    from capture_reader_failures import capture,materialize
    folder.mkdir(parents=True,exist_ok=True)
    bridge.eval()
    state = bridge.compile(source,a,b,row['prefix_ids'])
    mapped = materialize(bridge,state) if hasattr(state,'routes') else bridge.materialize(state)
    native = prefill(b,row['prefix_ids'])
    gold = row['gold_ids']
    # A reference truncation does not imply a synthetic EOS target.
    gold = gold[:24] if len(gold)>24 else gold
    probe = row['suffix_ids']+gold[:-1]
    selected = list(range(len(row['suffix_ids'])-1,len(probe)))
    evidence = row.get('evidence_positions',[])
    full = int(row['length_variant'])==256 if str(row['length_variant']).isdigit() else False
    teacher,reference = capture(b,probe,native,selected,evidence,full)
    logits,layers = capture(b,probe,mapped,selected,evidence,full)
    deployed,_ = bridge.continue_logits(b,probe,state)
    p = logits.double().log_softmax(-1)
    q = deployed.detach().cpu().double().log_softmax(-1)
    parity = dict(mean_kl=float((p.exp()*(p-q)).sum(-1).mean()),
                  max_abs=float((logits-deployed.cpu()).abs().max()),
                  argmax_agreement=float((logits.argmax(-1)==deployed.cpu().argmax(-1)).float().mean()))
    if parity['mean_kl']>1e-5 or parity['max_abs']>.03:
        raise RuntimeError('Materialization parity failed: '+str(parity))
    early = row['suffix_ids']+record['token_ids'][:7]
    early_selected = list(range(len(row['suffix_ids'])-1,len(early)))
    early_logits,early_layers = capture(b,early,mapped,early_selected,evidence,full)
    save_pt(folder/'states.pt',dict(row=row,record=record,gold_ids=gold,
        selected_query_indices=selected,evidence_positions=evidence,
        native_logits=teacher,native_layers=reference,mapped_logits=logits,mapped_layers=layers,
        generated_probe_ids=early,generated_logits=early_logits,generated_layers=early_layers,
        routes=cpu_tree(state.routes) if hasattr(state,'routes') else None,
        source_cache=cpu_tree(source) if full else None,parity=parity))
    atomic_json(folder/'metrics.json',dict(parity=parity,layers=[dict(layer=i,
        native_evidence_mass=float(t['evidence_mass'][0,:,0].mean()),
        mapped_evidence_mass=float(s['evidence_mass'][0,:,0].mean()),
        residual_cosine=float(F.cosine_similarity(t['residual_output'].flatten().double(),s['residual_output'].flatten().double(),dim=0)))
        for i,(t,s) in enumerate(zip(reference,layers))]))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config',required=True)
    parser.add_argument('--arm',choices=['lazy_mixed','dense_mixed'],required=True)
    parser.add_argument('--stage',choices=['smoke','train','evaluate','controls'],required=True)
    parser.add_argument('--tag',default='twofact-v1')
    parser.add_argument('--split',choices=['validation','train'],default='validation')
    parser.add_argument('--checkpoint',default='final',help='final, best, initial, or a saved numerical step')
    args = parser.parse_args()
    if args.checkpoint not in ['final','best','initial'] and not args.checkpoint.isdigit():
        raise ValueError('Checkpoint must be final/best/initial or a step number')
    config = json.loads(Path(args.config).read_text())
    if config.get('study') != 'autoresearch_twofact_supervision_v1':
        raise ValueError('Use the separate frozen two-fact study config')
    natural = False
    manifest = ROOT/config['natural_manifest' if natural else 'synthetic_manifest']
    data_identity=config['data_identity']
    if (sha(manifest)!=data_identity['manifest_sha256'] or
        sha(ROOT/data_identity['preparation_path'])!=data_identity['preparation_sha256'] or
        sha(ROOT/data_identity['schedule_path'])!=data_identity['schedule_sha256'] or
        config['seed']!=data_identity['schedule_seed']):
        raise ValueError('Frozen two-fact data/schedule provenance changed')
    rows = read_rows(manifest)
    rows = [r for r in rows if r.get('answerable',True)]
    validate_training_rows(rows, {'train':24, 'validation':8})
    folder = ROOT/config['root']/'campaigns'/(args.arm+'-'+args.tag+('-smoke' if args.stage=='smoke' else ''))
    folder.mkdir(parents=True,exist_ok=True)
    def event(stage,**values):
        row = dict(utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),stage=stage,arm=args.arm,**values)
        with (folder/'events.jsonl').open('a') as f:
            f.write(json.dumps(row,allow_nan=False)+'\n')
        atomic_json(folder/'status.json',row)
        print(json.dumps(row),flush=True)
    code = [Path(__file__),ROOT/'scripts/autoresearch_twofact_training_data.py',
            ROOT/'scripts/autoresearch_multifact_data.py',ROOT/'src/cis6200_llm_research/handoff/data.py',
            ROOT/'scripts/qa_lazy_reader.py',ROOT/'scripts/autoresearch_qa_data.py',
            ROOT/'scripts/run_no_distillation_comparison.py',ROOT/'scripts/no_distillation_chunked_reader.py',
            ROOT/'scripts/run_lazy_qa_gate.py',ROOT/'scripts/capture_reader_failures.py',
            ROOT/'scripts/no_distillation_batched_reader.py',
            ROOT/'src/cis6200_llm_research/handoff/architecture_routed_lazy.py',
            ROOT/'src/cis6200_llm_research/handoff/models.py',ROOT/args.config]
    if args.arm.startswith('dense'):
        code.append(ROOT/'scripts/autoresearch_dense_reader.py')
    initial = ROOT/config['initial_lazy' if args.arm.startswith('lazy') else 'initial_dense']
    if sha(initial)!=data_identity['initial_sha256']['lazy' if args.arm.startswith('lazy') else 'dense']:
        raise ValueError('Original MSE initialization changed')
    identity = dict(arm=args.arm,tag=args.tag,config=config,manifest_sha256=sha(manifest),
                    initial_sha256=sha(initial),code={str(p.relative_to(ROOT)):sha(p) for p in code})
    ipath = folder/'identity.json'
    if ipath.exists() and json.loads(ipath.read_text()) != identity:
        raise RuntimeError('Frozen run identity changed; use a new tag/recipe')
    atomic_json(ipath,identity)
    for path in code:
        target = folder/'code'/path.relative_to(ROOT)
        target.parent.mkdir(parents=True,exist_ok=True)
        shutil.copy2(path,target)
    lock = (ROOT/'results/handoff/.compute.lock').open('a')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    event('compute_lock_acquired',stage_requested=args.stage)
    torch.set_num_threads(4)
    torch.manual_seed(config['seed'])
    random.seed(config['seed'])
    models = [freeze(AutoModelForCausalLM.from_pretrained(BASE/'input-snapshot/models'/role,
        local_files_only=True,dtype=torch.float32,attn_implementation='sdpa').to(config['device']))
        for role in ('source','target')]
    a,b = models
    before = [parameter_hash(m) for m in models]
    tok = AutoTokenizer.from_pretrained(BASE/'input-snapshot/models/target',local_files_only=True)
    decoder_contract(tok,rows)
    if tok.eos_token_id!=151645:
        raise ValueError('Gold EOS differs from frozen target tokenizer')
    bridge,reader,initial = make_bridge(args.arm,a,b,config)
    cache = SourceCache(a,config['training']['cpu_cache_bytes'])
    atomic_json(folder/'environment.json',dict(torch=torch.__version__,frozen_model_hashes=before,
                adapter_parameters=sum(p.numel() for p in bridge.parameters()),device=str(b.device)))
    optimizer = torch.optim.AdamW(bridge.parameters(),lr=config['training']['learning_rate'],weight_decay=config['training']['weight_decay'])
    val_rows = [r for r in rows if r['split']=='validation']
    start = time.perf_counter()
    history,best,step = [],None,0
    try:
        if args.stage in ['smoke','train']:
            order = training_order(rows,args.arm,config['training']['steps'],config['seed'])
            expected_schedule=json.loads((ROOT/data_identity['schedule_path']).read_text())
            if [r['example_id'] for r in order]!=[r['example_id'] for r in expected_schedule]:
                raise ValueError('Executed latent QA order differs from frozen prepared schedule')
            if args.stage=='smoke':
                first_doc = min(r['document_id'] for r in rows if r['split']=='train')
                order = [next(r for r in rows if r['document_id']==first_doc and int(r['length_variant'])==n and r['target_fact_index']==q) for n in (256,2048,4096) for q in (0,1)]
            atomic_json(folder/'executed-schedule.json',[
                dict(step=i+1,example_id=r['example_id'],document_id=r['document_id'],
                     length_variant=r['length_variant'],gold_ids=r['gold_ids'],
                     latent_qa_id=r['latent_qa_id'],target_fact_index=r['target_fact_index'])
                for i,r in enumerate(order)])
            latest = folder/'latest.pt'
            if latest.exists():
                saved = torch.load(latest,map_location='cpu',weights_only=True)
                if saved['identity'] != identity:
                    raise RuntimeError('Resume identity mismatch')
                bridge.load_state_dict(saved['state'])
                optimizer.load_state_dict(saved['optimizer'])
                step,history,best = saved['step'],saved['history'],saved['best']
                torch.set_rng_state(saved['rng_cpu'])
                torch.mps.set_rng_state(saved['rng_mps'])
                random.setstate(saved['rng_python'])
                del saved
                # A prior process may have emitted updates after its last safe
                # optimizer snapshot. Preserve those attempt logs, then make
                # the authoritative history agree with the resumed checkpoint.
                log_path = folder/'training.jsonl'
                if log_path.exists():
                    shutil.copy2(log_path,folder/f'training-before-resume-{time.time_ns()}.jsonl')
                log_path.write_text(''.join(json.dumps(r,allow_nan=False)+'\n' for r in history))
                event('resumed',step=step)
            def checkpoint(n,final=False):
                nonlocal best
                reader.clear()
                measured = validation(bridge,a,b,val_rows,cache,reader)
                atomic_json(folder/'validation'/f'step-{n:06d}.json',measured)
                if best is None or measured['mean_document_ce']<best['validation_ce']:
                    best = dict(step=n,validation_ce=measured['mean_document_ce'])
                    checkpoint_state(folder/'best.pt',bridge,None,identity,n,best,history)
                checkpoint_state(folder/'latest.pt',bridge,optimizer,identity,n,best,history)
                checkpoint_state(folder/'checkpoints'/f'step-{n:06d}.pt',bridge,None,identity,n,best,[])
                if final:
                    checkpoint_state(folder/'final.pt',bridge,None,identity,n,best,history)
                event('checkpoint',step=n,validation_ce=measured['mean_document_ce'],best=best,**memory())
            if step==0 and args.stage=='train':
                checkpoint(0)
            for index in range(step,len(order)):
                if time.perf_counter()-start>config['training']['max_wall_seconds']:
                    event('wall_limit',step=step)
                    break
                row = order[index]
                reader.clear()
                source = cache.get(row)
                bridge.train()
                optimizer.zero_grad(set_to_none=True)
                synchronize(b.device)
                begun = time.perf_counter()
                loss,logits = gold_objective(bridge,a,b,row,source)
                if not torch.isfinite(loss):
                    raise RuntimeError('Nonfinite training loss')
                loss.backward()
                norms = gradient_groups(bridge)
                raw = torch.nn.utils.clip_grad_norm_(bridge.parameters(),config['training']['gradient_clip'],error_if_nonfinite=True)
                optimizer.step()
                synchronize(b.device)
                gold = row['gold_ids']
                rec = dict(step=index+1,example_id=row['example_id'],document_id=row['document_id'],
                           length_variant=row['length_variant'],gold_tokens=len(gold),
                           ce=float(loss.detach().cpu()),first_ce=float(F.cross_entropy(logits[:,0],torch.tensor([gold[0]],device=b.device)).detach().cpu()),
                           eos_probability=float(logits[0,-1].detach().softmax(-1)[gold[-1]].cpu()),
                           gradient_norm=float(raw.cpu()),gradient_groups=norms,
                           train_seconds=time.perf_counter()-begun,elapsed_seconds=time.perf_counter()-start,**memory())
                history.append(rec)
                step = index+1
                with (folder/'training.jsonl').open('a') as f:
                    f.write(json.dumps(rec,allow_nan=False)+'\n')
                if step%10==0 or args.stage=='smoke':
                    event('training',**rec)
                del source,loss,logits
                reader.clear()
                if args.stage=='train' and (step%config['training']['checkpoint_every']==0 or step==len(order)):
                    checkpoint(step,final=step==len(order))
                if step%10==0:
                    gc.collect()
                    torch.mps.empty_cache()
            if args.stage=='smoke':
                checkpoint_state(folder/'smoke.pt',bridge,optimizer,identity,step,best,history)
            elif step<len(order):
                checkpoint(step)
            summary = dict(status='smoke_complete' if args.stage=='smoke' else ('training_complete' if step==len(order) else 'wall_limited'),
                step=step,best=best,elapsed_seconds=time.perf_counter()-start,source_prefill_seconds=cache.prefill_seconds,
                cache_hits=cache.hits,cache_misses=cache.misses,parameters=sum(p.numel() for p in bridge.parameters()))
        else:
            if args.checkpoint!='initial':
                selected_path = (folder/'checkpoints'/f'step-{int(args.checkpoint):06d}.pt'
                                 if args.checkpoint.isdigit() else folder/(args.checkpoint+'.pt'))
                chosen = torch.load(selected_path,map_location='cpu',weights_only=True)
                if chosen['identity']!=identity:
                    raise RuntimeError('Evaluation checkpoint identity mismatch')
                bridge.load_state_dict(chosen['state'])
                step = chosen['step']
                del chosen
            bridge.eval()
            stop_ids=b.generation_config.eos_token_id
            stop_ids=set(stop_ids if isinstance(stop_ids,list) else [stop_ids])
            if args.split=='historical':
                eval_rows = read_rows(BASE/'evaluation-examples.jsonl')
                for row in eval_rows:
                    row['gold_ids'] = tok.encode(row['answers'][0],add_special_tokens=False)+[tok.eos_token_id]
            else:
                eval_rows = [r for r in rows if r['split']==args.split]
            outdir = folder/(args.stage+'-'+args.split+'-'+args.checkpoint)
            outdir.mkdir(exist_ok=True)
            records = []
            captured = {p.parent.name for p in (outdir/'states').glob('*/states.pt')}
            for row in eval_rows:
                path = outdir/(row['example_id']+'.json')
                if path.exists():
                    saved_record=json.loads(path.read_text())
                    if args.stage=='evaluate':
                        validate_prediction(saved_record,row,tok,stop_ids,config['evaluation']['max_new_tokens'])
                    records.append(saved_record)
                    continue
                reader.clear()
                source = cache.get(row)
                with torch.no_grad():
                    if args.stage=='controls':
                        conditions = []
                        for label,model,native in [('native_A',a,source),('native_B',b,prefill(b,row['prefix_ids']))]:
                            prediction,tokens,_,timing = native_generate(model,tok,row['suffix_ids'],native,config['evaluation']['max_new_tokens'])
                            conditions.append(dict(method=label,prediction=prediction,token_ids=tokens,**score(prediction,row['answers'])))
                        record = dict(example_id=row['example_id'],document_id=row['document_id'],length_variant=row['length_variant'],conditions=conditions)
                    else:
                        synchronize(b.device)
                        begun = time.perf_counter()
                        state = bridge.compile(source,a,b,row['prefix_ids'])
                        synchronize(b.device)
                        preparation = time.perf_counter()-begun
                        prediction,tokens,_,timing = generate_lazy(bridge,b,tok,row['suffix_ids'],state,config['evaluation']['max_new_tokens'])
                        record = dict(example_id=row['example_id'],document_id=row['document_id'],length_variant=row['length_variant'],
                            source_name=row['source_name'],prediction=prediction,token_ids=tokens,answers=row['answers'],
                            question_pair_id=row['question_pair_id'],target_fact_index=row['target_fact_index'],
                            prefix_token_sha256=row['prefix_token_sha256'],
                            strict_em=float(prediction.strip()==row['answer']),
                            wrong_code_present=row['counterfactual_wrong_code'] in prediction,
                            terminated_with_eos=bool(tokens and tokens[-1] in stop_ids),
                            code_present=bool(row['answers'][0] in prediction),preparation_seconds=preparation,
                            timing=timing,**score(prediction,row['answers']))
                        validate_prediction(record,row,tok,stop_ids,config['evaluation']['max_new_tokens'])
                        group = str(row['length_variant'])
                        if group not in captured:
                            capture_states(outdir/'states'/group,bridge,a,b,tok,row,record,source)
                            captured.add(group)
                atomic_json(path,record)
                records.append(record)
                event('prediction',example_id=row['example_id'],completed=len(records),total=len(eval_rows),
                      prediction=record.get('prediction'),em=record.get('em'))
                del source
                reader.clear()
                gc.collect()
                torch.mps.empty_cache()
            summary = dict(status='evaluation_complete',step=step,split=args.split,checkpoint=args.checkpoint,
                           count=len(records),quality=group_score(records) if args.stage=='evaluate' else {},
                           elapsed_seconds=time.perf_counter()-start)
            if args.stage=='evaluate':
                expected_ids={r['example_id'] for r in eval_rows}
                if not expected_ids or {r['example_id'] for r in records}!=expected_ids or len(records)!=len(expected_ids):
                    raise RuntimeError('Evaluation coverage incomplete')
                summary['conditional_pairs']=conditional_pair_score(records)
                summary['primary_quality']='Both exact-prefix questions strictly correct; single-question EM is secondary'
            atomic_json(outdir/'summary.json',summary)
        after = [parameter_hash(m) for m in models]
        if before!=after:
            raise RuntimeError('Frozen language models changed')
        summary.update(models_unchanged=True,frozen_model_hashes=after)
        atomic_json(folder/('summary.json' if args.stage in ['train','smoke'] else args.stage+'-summary.json'),summary)
        event(summary['status'],**{k:v for k,v in summary.items() if k!='status'})
    except BaseException as exc:
        if args.stage in ['train','smoke']:
            checkpoint_state(folder/'interrupted.pt',bridge,optimizer,identity,step,best,history)
        event('interrupted',step=step,error=repr(exc),**memory())
        raise
    finally:
        reader.clear()
        lock.close()


if __name__=='__main__':
    main()
