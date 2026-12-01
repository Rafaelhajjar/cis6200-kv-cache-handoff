"""Quarantined gold-QA feasibility gate for the unchanged routed-lazy bridge."""
import argparse
import fcntl
import gc
import hashlib
import json
import random
import shutil
import time
from pathlib import Path

from run_no_distillation_comparison import (
    ROOT, BASE, make_module, sha, save_pt, AutoConfig, AutoModelForCausalLM,
    AutoTokenizer, atomic_json, freeze, prefill, native_generate, parameter_hash,
    generate_lazy, synchronize, torch,
)
from cis6200_llm_research.handoff.data import prompt, score
from capture_reader_failures import capture, materialize
from qa_lazy_reader import QALazyAttention
from torch.nn import functional as F


def cpu_tree(x):
    if isinstance(x,torch.Tensor):return x.detach().cpu().clone()
    if isinstance(x,dict):return {k:cpu_tree(v) for k,v in x.items()}
    if isinstance(x,list):return [cpu_tree(v) for v in x]
    if isinstance(x,tuple):return tuple(cpu_tree(v) for v in x)
    return x


def gold_objective(bridge,a,b,row,source):
    state=bridge.compile(source,a,b,row['prefix_ids'])
    logits,_=bridge.continue_logits(b,row['suffix_ids']+row['gold_ids'][:-1],state)
    selected=logits[:,len(row['suffix_ids'])-1:]
    labels=torch.tensor([row['gold_ids']],device=b.device)
    loss=F.cross_entropy(selected.reshape(-1,selected.shape[-1]),labels.flatten())
    return loss,selected


def make_rows(tok,cfg):
    data=cfg['data'];rows=[]
    def add(split,i,project,code,fraction):
        fact=f'The access code for project {project} is {code}.\n'
        filler='This archive contains routine maintenance reports. The equipment was checked and returned to storage.\n'
        available=data['document_tokens']-len(tok.encode(fact,add_special_tokens=False))-8
        ids=tok.encode(filler*100,add_special_tokens=False)[:available]
        cut=int(len(ids)*fraction)
        context=tok.decode(ids[:cut])+'\n'+fact+tok.decode(ids[cut:])
        question=f'What is the access code for project {project}?'
        prefix,suffix=prompt(tok,context,question)
        rows.append(dict(example_id=f'qa-gate-{split}-{i}',document_id=f'qa-gate-{split}-{i}',
            split=split,context_text=context,question=question,answer=code,
            prefix_ids=prefix,suffix_ids=suffix,gold_ids=tok.encode(code,add_special_tokens=False)+[tok.eos_token_id],
            context_sha256=hashlib.sha256(context.encode()).hexdigest(),fact=fact.strip()))
    for i,code in enumerate(data['train_codes']):add('train',i,data['train_project'],code,.5)
    for i,code in enumerate(data['swapped_codes']):add('changed_fact',i,data['train_project'],code,.5)
    for i,(project,code,fraction) in enumerate(zip(data['fresh_projects'],data['fresh_codes'],[.1,.3,.7,.9])):
        add('fresh',i,project,code,fraction)
    train=[r for r in rows if r['split']=='train'];changed=[r for r in rows if r['split']=='changed_fact']
    if len({r['question'] for r in train})!=1:raise ValueError('Training question shortcut introduced')
    for x,y in zip(train,changed):
        if x['context_text'].replace(x['answer'],y['answer'])!=y['context_text'] or x['suffix_ids']!=y['suffix_ids']:
            raise ValueError('Changed-fact control changed something besides the answer')
    if len({r['answer'] for r in rows})!=len(rows):raise ValueError('Answer leakage between panels')
    return rows


def evidence_positions(tok,row):
    text=tok.decode(row['prefix_ids'],skip_special_tokens=False);start=text.index(row['fact'])
    edges=[len(tok.decode(row['prefix_ids'][:j],skip_special_tokens=False)) for j in range(len(row['prefix_ids'])+1)]
    return [j for j in range(len(edges)-1) if edges[j+1]>start and edges[j]<start+len(row['fact'])]


@torch.no_grad()
def evaluate(bridge,a,b,tok,rows,caches,reader,limit):
    bridge.eval();records=[]
    for row in rows:
        reader.clear();source=caches[row['example_id']]
        loss,selected=gold_objective(bridge,a,b,row,source)
        state=bridge.compile(source,a,b,row['prefix_ids'])
        prediction,tokens,_,_=generate_lazy(bridge,b,tok,row['suffix_ids'],state,limit)
        records.append(dict(example_id=row['example_id'],split=row['split'],answer=row['answer'],
            prediction=prediction,token_ids=tokens,mean_answer_ce=float(loss.cpu()),
            first_answer_token_ce=float(F.cross_entropy(selected[:,0],torch.tensor([row['gold_ids'][0]],device=b.device)).cpu()),
            eos_probability_after_gold=float(selected[0,-1].softmax(-1)[tok.eos_token_id].cpu()),
            terminated_with_eos=bool(tokens and tokens[-1]==tok.eos_token_id),
            **score(prediction,[row['answer']])))
    reader.clear()
    return records


@torch.no_grad()
def snapshot_states(bridge,a,b,tok,rows,caches,reader,folder):
    folder.mkdir(parents=True,exist_ok=True);bridge.eval()
    for row in rows:
        reader.clear();source=caches[row['example_id']]
        native=prefill(b,row['prefix_ids']);state=bridge.compile(source,a,b,row['prefix_ids'])
        mapped=materialize(bridge,state)
        probe=row['suffix_ids']+row['gold_ids'][:-1]
        selected=list(range(len(row['suffix_ids'])-1,len(probe)))
        evidence=evidence_positions(tok,row)
        teacher,reference=capture(b,probe,native,selected,evidence,True)
        logits,layers=capture(b,probe,mapped,selected,evidence,True)
        actual,_=bridge.continue_logits(b,probe,state)
        p=logits.double().log_softmax(-1);q=actual.cpu().double().log_softmax(-1)
        parity=dict(max_logit_error=float((logits-actual.cpu()).abs().max()),
                    mean_kl=float((p.exp()*(p-q)).sum(-1).mean()),
                    argmax_equal=bool(torch.equal(logits.argmax(-1),actual.cpu().argmax(-1))))
        if parity['mean_kl']>1e-5 or parity['max_logit_error']>.02 or not parity['argmax_equal']:
            raise RuntimeError(f'Diagnostic materialization mismatch: {parity}')
        prediction,tokens,_,_=generate_lazy(bridge,b,tok,row['suffix_ids'],state,16)
        early=row['suffix_ids']+tokens[:7];ix=list(range(len(row['suffix_ids'])-1,len(early)))
        badlogits,badstates=capture(b,early,mapped,ix,evidence,True)
        save_pt(folder/(row['example_id']+'.pt'),dict(row=row,selected_query_indices=selected,
            evidence_positions=evidence,reference_gold_logits=teacher,reference_layers=reference,
            gold_logits=logits,gold_layers=layers,generated_probe_ids=early,generated_selected_query_indices=ix,
            generated_logits=badlogits,generated_layers=badstates,prediction=prediction,token_ids=tokens,
            routes=tuple(x.cpu() for x in state.routes),expert_source_heads=bridge.expert_source_heads.cpu(),
            parity=parity))
        del native,mapped,state,reference,layers,badstates,teacher,logits,actual
        reader.clear();gc.collect();torch.mps.empty_cache()


def gradient_details(bridge):
    result={}
    for label,names in [('key',['key_maps','key_bias']),('value',['value_maps','value_bias']),('router',['router_weight','router_bias'])]:
        totals=None
        for name in names:
            grad=getattr(bridge,name).grad
            if grad is None:raise RuntimeError(f'Missing {name} gradient')
            contribution=grad.detach().square().flatten(1).sum(1)
            totals=contribution if totals is None else totals+contribution
        result[label]=dict(norm=float(totals.sum().sqrt().cpu()),layer_norms=totals.sqrt().cpu().tolist())
    return result


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--config',required=True)
    parser.add_argument('--wait-for-lock',action='store_true');parser.add_argument('--prepare-only',action='store_true')
    args=parser.parse_args();cfg=json.loads(Path(args.config).read_text())
    run=ROOT/cfg['campaign'];run.mkdir(parents=True,exist_ok=True)
    if (run/'config.json').exists() and json.loads((run/'config.json').read_text())!=cfg:
        raise RuntimeError('Existing QA gate has another config')
    atomic_json(run/'config.json',cfg)
    def event(stage,**values):
        row=dict(utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),stage=stage,**values)
        with (run/'events.jsonl').open('a') as f:f.write(json.dumps(row,allow_nan=False)+'\n')
        atomic_json(run/'status.json',row);print(json.dumps(row),flush=True)
    tok=AutoTokenizer.from_pretrained(BASE/'input-snapshot/models/target',local_files_only=True)
    rows=make_rows(tok,cfg);atomic_json(run/'examples.json',rows)
    files=[Path(__file__),ROOT/'scripts/qa_lazy_reader.py',ROOT/'scripts/capture_reader_failures.py',
        ROOT/'scripts/no_distillation_chunked_reader.py',ROOT/'scripts/no_distillation_batched_reader.py',
        ROOT/'scripts/run_no_distillation_comparison.py',ROOT/'tests/handoff/test_qa_lazy_reader.py',
        ROOT/'src/cis6200_llm_research/handoff/architecture_routed_lazy.py',
        ROOT/'src/cis6200_llm_research/handoff/models.py',ROOT/args.config]
    identity=dict(config=cfg,initial_checkpoint_sha256=sha(ROOT/cfg['initial_checkpoint']),
        examples_sha256=sha(run/'examples.json'),code={str(p.relative_to(ROOT)):sha(p) for p in files})
    if (run/'identity.json').exists() and json.loads((run/'identity.json').read_text())!=identity and ((run/'latest.pt').exists() or (run/'source-caches').exists()):
        raise RuntimeError('Cannot resume changed identity')
    atomic_json(run/'identity.json',identity)
    for p in files:
        dest=run/'code'/p.relative_to(ROOT);dest.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(p,dest)
    if args.prepare_only:event('prepared',examples=len(rows),models_loaded=False);return
    lock=(ROOT/'results/handoff/.compute.lock').open('a')
    while True:
        try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB);break
        except BlockingIOError:
            if not args.wait_for_lock:raise RuntimeError('Another project computation is active') from None
            event('waiting_for_compute_lock',models_loaded=False);time.sleep(15)
    event('lock_acquired')
    torch.set_num_threads(4);torch.manual_seed(cfg['seed']);random.seed(cfg['seed'])
    import cis6200_llm_research.handoff.architecture_routed_lazy as implementation
    reader=QALazyAttention();implementation.lazy_affine_attention=reader
    models=[freeze(AutoModelForCausalLM.from_pretrained(BASE/'input-snapshot/models'/role,
        local_files_only=True,dtype=torch.float32,attn_implementation='sdpa').to(cfg['device'])) for role in ('source','target')]
    a,b=models;before=[parameter_hash(m) for m in models]
    atomic_json(run/'environment.json',dict(torch=torch.__version__,device=str(b.device),
        initial_frozen_model_hashes=before,source_revision='c1899de289a04d12100db370d81485cdf75e47ca',
        target_revision='70d244cc86ccca08cf5af4e1e306ecf908b1ad5e'))
    configs=[m.config for m in models]
    bridge=make_module('routed_lazy_mse',*configs)
    init=torch.load(ROOT/cfg['initial_checkpoint'],map_location='cpu',weights_only=True)
    bridge.load_state_dict(init['state']);del init
    bridge.checkpoint_reader=True;bridge=bridge.to(b.device)
    optimizer=torch.optim.AdamW(bridge.parameters(),lr=cfg['training']['learning_rate'],weight_decay=0)
    caches={}
    (run/'source-caches').mkdir(exist_ok=True)
    with torch.no_grad():
        for row in rows:
            path=run/'source-caches'/(row['example_id']+'.pt')
            if path.exists():source=torch.load(path,map_location='cpu',weights_only=True)
            else:
                source=cpu_tree(prefill(a,row['prefix_ids']));save_pt(path,source)
            caches[row['example_id']]=tuple((k.to(b.device),v.to(b.device)) for k,v in source)
    event('models_and_source_caches_ready',parameters=sum(p.numel() for p in bridge.parameters()))
    train=[r for r in rows if r['split']=='train'];changed=[r for r in rows if r['split']=='changed_fact'];fresh=[r for r in rows if r['split']=='fresh']
    probes=[train[0],changed[0]];history=[];evaluations=[];best=None;step=0
    latest=run/'latest.pt'
    if latest.exists():
        saved=torch.load(latest,map_location='cpu',weights_only=True)
        if saved['identity']!=identity:raise RuntimeError('Checkpoint identity changed')
        bridge.load_state_dict(saved['state']);optimizer.load_state_dict(saved['optimizer'])
        step=saved['step'];history=saved['history'];evaluations=saved['evaluations'];best=saved['best']
        torch.set_rng_state(saved['rng_cpu']);torch.mps.set_rng_state(saved['rng_mps']);random.setstate(saved['rng_python'])
        del saved;event('resumed',step=step)
    def checkpoint(n):
        nonlocal best
        records=evaluate(bridge,a,b,tok,train+changed,caches,reader,cfg['evaluation']['max_new_tokens'])
        ce=sum(x['mean_answer_ce'] for x in records if x['split']=='train')/len(train)
        fitted=sum(x['em'] and x['terminated_with_eos'] for x in records if x['split']=='train')
        swapped=sum(x['em'] and x['terminated_with_eos'] for x in records if x['split']=='changed_fact')
        checkpoint_path=run/'checkpoints'/f'step-{n:06d}.pt'
        save_pt(checkpoint_path,dict(identity=identity,step=n,state=cpu_tree(bridge.state_dict())))
        if best is None or ce<best['mean_train_ce']:
            best=dict(step=n,path=str(checkpoint_path.relative_to(run)),mean_train_ce=ce)
        evaluations.append(dict(step=n,mean_train_ce=ce,fit_exact_and_eos=fitted,changed_exact_and_eos=swapped,records=records))
        atomic_json(run/'learning-curve.json',dict(history=history,evaluations=evaluations,best=best))
        save_pt(latest,dict(identity=identity,step=n,state=cpu_tree(bridge.state_dict()),optimizer=cpu_tree(optimizer.state_dict()),
            history=history,evaluations=evaluations,best=best,rng_cpu=torch.get_rng_state(),rng_mps=torch.mps.get_rng_state(),rng_python=random.getstate()))
        snapshot_states(bridge,a,b,tok,probes,caches,reader,run/'states'/f'step-{n:06d}')
        event('checkpoint',step=n,mean_train_ce=ce,fit_exact_and_eos=fitted,changed_exact_and_eos=swapped,best=best)
    if step==0 and not evaluations:
        with torch.no_grad():
            controls=[]
            for row in rows:
                for label,model,cache in [('native_A',a,caches[row['example_id']]),('native_B',b,prefill(b,row['prefix_ids']))]:
                    prediction,tokens,_,_=native_generate(model,tok,row['suffix_ids'],cache,16)
                    controls.append(dict(example_id=row['example_id'],method=label,prediction=prediction,token_ids=tokens,**score(prediction,[row['answer']])))
            noctx_suffix=prompt(tok,None,train[0]['question'])[1]
            prediction,tokens,_,_=native_generate(b,tok,noctx_suffix,None,16)
            controls.append(dict(method='B_no_document_same_training_question',prediction=prediction,token_ids=tokens))
            atomic_json(run/'controls.json',controls)
            atomic_json(run/'initial-fresh.json',evaluate(bridge,a,b,tok,fresh,caches,reader,16))
        checkpoint(0)
    try:
        for n in range(step+1,cfg['training']['max_steps']+1):
            started=time.perf_counter();bridge.train();optimizer.zero_grad(set_to_none=True)
            row=train[(n-1)%len(train)]
            loss,selected=gold_objective(bridge,a,b,row,caches[row['example_id']])
            if not torch.isfinite(loss):raise FloatingPointError('Nonfinite gold QA loss')
            loss.backward();details=gradient_details(bridge)
            norm=torch.nn.utils.clip_grad_norm_(bridge.parameters(),cfg['training']['gradient_clip'],error_if_nonfinite=True)
            optimizer.step();synchronize(b.device)
            record=dict(step=n,example_id=row['example_id'],answer_ce=float(loss.detach().cpu()),
                first_answer_token_ce=float(F.cross_entropy(selected[:,0],torch.tensor([row['gold_ids'][0]],device=b.device)).detach().cpu()),
                raw_gradient_norm=float(norm.cpu()),gradient_groups=details,seconds=time.perf_counter()-started)
            history.append(record);step=n
            atomic_json(run/'training-latest.json',record)
            with (run/'training.jsonl').open('a') as f:f.write(json.dumps(record,allow_nan=False)+'\n')
            if n==1 or n%10==0:event('training',step=n,answer_ce=record['answer_ce'],gradient_norm=record['raw_gradient_norm'],seconds=record['seconds'])
            del loss,selected
            if n in cfg['training']['checkpoint_steps']:checkpoint(n)
            if n%10==0:gc.collect();torch.mps.empty_cache()
        chosen=torch.load(run/best['path'],map_location='cpu',weights_only=True);bridge.load_state_dict(chosen['state']);del chosen
        final_records=evaluate(bridge,a,b,tok,rows,caches,reader,16)
        wrong_source=[]
        with torch.no_grad():
            bridge.eval()
            for i,row in enumerate(train):
                other=train[(i+1)%len(train)];reader.clear()
                state=bridge.compile(caches[other['example_id']],a,b,other['prefix_ids'])
                prediction,tokens,_,_=generate_lazy(bridge,b,tok,row['suffix_ids'],state,16)
                wrong_source.append(dict(question_example=row['example_id'],cache_example=other['example_id'],
                    expected_from_cache=other['answer'],original_answer=row['answer'],prediction=prediction,token_ids=tokens,
                    matches_cache_answer=score(prediction,[other['answer']])['em'],matches_original_answer=score(prediction,[row['answer']])['em']))
        after=[parameter_hash(m) for m in models]
        if before!=after:raise RuntimeError('Frozen model parameters changed')
        fit=sum(r['em'] and r['terminated_with_eos'] for r in final_records if r['split']=='train')
        swap=sum(r['em'] and r['terminated_with_eos'] for r in final_records if r['split']=='changed_fact')
        summary=dict(status='complete',steps=step,selected_checkpoint=best,fit_gate_passed=fit==4,
            fact_swap_gate_passed=swap==4,fit_exact_and_eos=fit,changed_exact_and_eos=swap,
            records=final_records,wrong_source_controls=wrong_source,models_unchanged=True,frozen_model_hashes=after,
            distillation_steps=0,loss='gold answer plus EOS CE only',fresh_panel_used_for_selection=False,
            scope='tiny synthetic feasibility gate, no benchmark or architecture-impossibility claim')
        atomic_json(run/'summary.json',summary);event('complete',selected_step=best['step'],fit=fit,changed=swap)
    except BaseException as exc:
        save_pt(run/'interrupted.pt',dict(identity=identity,step=step,state=cpu_tree(bridge.state_dict()),optimizer=cpu_tree(optimizer.state_dict()),
            history=history,rng_cpu=torch.get_rng_state(),rng_mps=torch.mps.get_rng_state(),rng_python=random.getstate()))
        event('interrupted',step=step,error=repr(exc));raise
    finally:reader.clear();lock.close()


if __name__=='__main__':main()
