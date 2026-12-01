"""Frozen QA-gate checkpoint, original development manifest; no optimization."""
import argparse
import fcntl
import gc
import hashlib
import json
import shutil
import time
from pathlib import Path

from run_no_distillation_comparison import (
    ROOT, BASE, make_module, sha, save_pt, AutoModelForCausalLM, AutoTokenizer,
    atomic_json, freeze, prefill, native_generate, generate_lazy, parameter_hash,
    timed, torch,
)
from cis6200_llm_research.handoff.data import audit,prompt,score,summarize
from no_distillation_chunked_reader import ChunkedLazyAttention
from capture_reader_failures import capture,materialize
from run_lazy_qa_gate import cpu_tree

METHOD='routed_lazy_gold_qa'
MSE=ROOT/'results/comparisons/20261124-no-distillation-matched-blocked'


def capture_group(row,record):
    if row['source_name']=='synthetic_debug':
        return f'synthetic_{row["length_variant"]}_'+('exact' if record['em']==1 else 'not_exact')
    return 'natural_'+('high_overlap' if record['f1']>=.5 else 'low_overlap')


def gold_probe(tok,row,limit):
    full=tok.encode(row['answers'][0],add_special_tokens=False)
    truncated=len(full)>limit
    gold=full[:limit]+([] if truncated else [tok.eos_token_id])
    return row['suffix_ids']+gold[:-1],gold,truncated


@torch.no_grad()
def capture_case(folder,row,record,source,state,bridge,a,b,tok,reader):
    folder.mkdir(parents=True,exist_ok=True)
    probe,gold,truncated=gold_probe(tok,row,24)
    selected=list(range(len(row['suffix_ids'])-1,len(probe)))
    text=tok.decode(row['prefix_ids'],skip_special_tokens=False)
    fact=row.get('support_annotation') or row['answers'][0]
    if not isinstance(fact,str) or fact not in text:fact=row['answers'][0]
    start=text.find(fact);evidence=[]
    if start>=0:
        edges=[len(tok.decode(row['prefix_ids'][:j],skip_special_tokens=False)) for j in range(len(row['prefix_ids'])+1)]
        evidence=[j for j in range(len(edges)-1) if edges[j+1]>start and edges[j]<start+len(fact)]
    native=prefill(b,row['prefix_ids']);mapped=materialize(bridge,state)
    full_weights=row['source_name']=='synthetic_debug' and row['length_variant']==256
    teacher,reference=capture(b,probe,native,selected,evidence,full_weights)
    logits,layers=capture(b,probe,mapped,selected,evidence,full_weights)
    deployed,_=bridge.continue_logits(b,probe,state)
    p=logits.double().log_softmax(-1);q=deployed.cpu().double().log_softmax(-1)
    parity=dict(max_logit_error=float((logits-deployed.cpu()).abs().max()),
                mean_kl=float((p.exp()*(p-q)).sum(-1).mean()),
                argmax_agreement=float((logits.argmax(-1)==deployed.cpu().argmax(-1)).float().mean()))
    if parity['mean_kl']>1e-5 or parity['max_logit_error']>.03:
        raise RuntimeError(f'Captured materialization differs from deployed reader: {parity}')
    early=row['suffix_ids']+record['token_ids'][:7]
    early_selected=list(range(len(row['suffix_ids'])-1,len(early)))
    early_logits,early_states=capture(b,early,mapped,early_selected,evidence,full_weights)
    target=torch.tensor(gold)
    first=len(row['suffix_ids'])-1
    gold_nll=float(-logits[0,first:first+len(gold)].log_softmax(-1)[torch.arange(len(gold)),target].mean())
    native_nll=float(-teacher[0,first:first+len(gold)].log_softmax(-1)[torch.arange(len(gold)),target].mean())
    save_pt(folder/'states.pt',dict(row=row,prediction=record,probe_ids=probe,gold_ids=gold,
        reference_truncated=truncated,selected_query_indices=selected,evidence_positions=evidence,
        native_gold_logits=teacher,native_layers=reference,gold_logits=logits,gold_layers=layers,
        generated_probe_ids=early,generated_selected_query_indices=early_selected,
        generated_logits=early_logits,generated_layers=early_states,
        routes=cpu_tree(state.routes),expert_source_heads=bridge.expert_source_heads.cpu(),
        source_cache=cpu_tree(source) if full_weights else None,
        parity=parity))
    details=dict(example_id=row['example_id'],group=capture_group(row,record),
        reference_truncated=truncated,evidence_positions=evidence,
        native_reference_nll=native_nll,mapped_reference_nll=gold_nll,parity=parity,
        layers=[dict(layer_index=l,
            native_evidence_mass=float(t['evidence_mass'][0,:,0].mean()),
            mapped_evidence_mass=float(s['evidence_mass'][0,:,0].mean()),
            native_prefix_mass=float(t['prefix_mass'][0,:,0].mean()),
            mapped_prefix_mass=float(s['prefix_mass'][0,:,0].mean()),
            residual_cosine=float(torch.nn.functional.cosine_similarity(t['residual_output'].flatten().double(),s['residual_output'].flatten().double(),dim=0)))
            for l,(t,s) in enumerate(zip(reference,layers))])
    atomic_json(folder/'metrics.json',details)
    reader.clear()
    return details


def aggregate(run,rows,cfg):
    records=[json.loads(p.read_text()) for p in (run/'predictions').glob('*.json')]
    expected={r['example_id'] for r in rows};seen={r['example_id'] for r in records}
    if not seen<=expected or len(records)!=len(seen):raise RuntimeError('Duplicate or unexpected records')
    fields=['example_id','document_id','source_name','length_variant','method','em','f1']
    imported=[]
    for folder,methods in [(BASE,{'native','source','no_context'}),(MSE,{'fixed_head_mse','dense_mse','routed_lazy_mse'})]:
        for p in (folder/'predictions').glob('*.json'):
            r=json.loads(p.read_text())
            if r['example_id'] in seen and r['method'] in methods:imported.append({k:r[k] for k in fields})
    pure=[{k:r[k] for k in fields} for r in records]
    result=dict(status='predictions_complete' if seen==expected else 'running',
        expected_predictions=len(rows),completed_predictions=len(records),quality=summarize(pure+imported,1000,cfg['seed'],.05) if records else {},
        evaluation_updates=0,checkpoint_training_steps=200,distillation_steps=0,
        historical_controls_reused_for_quality_only=True,config=cfg)
    atomic_json(run/'summary.json',result)
    return result


@torch.no_grad()
def main():
    parser=argparse.ArgumentParser();parser.add_argument('--config',required=True);args=parser.parse_args()
    cfg=json.loads(Path(args.config).read_text());run=ROOT/cfg['campaign'];run.mkdir(parents=True,exist_ok=True)
    (run/'predictions').mkdir(exist_ok=True)
    def event(stage,**values):
        r=dict(utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),stage=stage,**values)
        with (run/'events.jsonl').open('a') as f:f.write(json.dumps(r,allow_nan=False)+'\n')
        atomic_json(run/'status.json',r);print(json.dumps(r),flush=True)
    checkpoint=ROOT/cfg['checkpoint']
    if sha(checkpoint)!=cfg['checkpoint_sha256']:raise RuntimeError('Frozen checkpoint file changed')
    rows=[json.loads(s) for s in (BASE/'evaluation-examples.jsonl').read_text().splitlines()];audit(rows)
    if len(rows)!=cfg['expected_examples']:raise RuntimeError('Evaluation manifest size changed')
    train=json.loads((ROOT/cfg['qa_gate']/'examples.json').read_text())
    if {r['document_id'] for r in train}&{r['document_id'] for r in rows}:raise RuntimeError('Document-ID overlap')
    if {r['context_sha256'] for r in train}&{r['context_sha256'] for r in rows}:raise RuntimeError('Context overlap')
    code=[Path(__file__),ROOT/args.config,ROOT/'scripts/run_no_distillation_comparison.py',ROOT/'scripts/capture_reader_failures.py',
        ROOT/'scripts/no_distillation_chunked_reader.py',ROOT/'scripts/no_distillation_batched_reader.py',
        ROOT/'scripts/run_lazy_qa_gate.py',ROOT/'scripts/qa_lazy_reader.py',
        ROOT/'src/cis6200_llm_research/handoff/architecture_routed_lazy.py',ROOT/'src/cis6200_llm_research/handoff/models.py',
        ROOT/'src/cis6200_llm_research/handoff/data.py',ROOT/'tests/handoff/test_qa_development_evaluation.py',ROOT/'uv.lock']
    identity=dict(config=cfg,evaluation_manifest_sha256=sha(BASE/'evaluation-examples.jsonl'),
                  qa_gate_manifest_sha256=sha(ROOT/cfg['qa_gate']/'examples.json'),
                  code={str(p.relative_to(ROOT)):sha(p) for p in code})
    context=hashlib.sha256(json.dumps(identity,sort_keys=True).encode()).hexdigest()
    if (run/'identity.json').exists() and json.loads((run/'identity.json').read_text())!=identity:raise RuntimeError('Evaluation identity differs')
    atomic_json(run/'identity.json',identity);atomic_json(run/'config.json',cfg)
    for p in code:
        dest=run/'code'/p.relative_to(ROOT);dest.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(p,dest)
    lock=(ROOT/'results/handoff/.compute.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    torch.set_num_threads(4);torch.manual_seed(cfg['seed'])
    import cis6200_llm_research.handoff.architecture_routed_lazy as implementation
    reader=ChunkedLazyAttention();implementation.lazy_affine_attention=reader
    a,b=[freeze(AutoModelForCausalLM.from_pretrained(BASE/'input-snapshot/models'/role,local_files_only=True,
        dtype=torch.float32,attn_implementation='sdpa').to(cfg['device'])) for role in ('source','target')]
    tok=AutoTokenizer.from_pretrained(BASE/'input-snapshot/models/target',local_files_only=True)
    before=[parameter_hash(m) for m in (a,b)]
    saved=torch.load(checkpoint,map_location='cpu',weights_only=True)
    if saved['step']!=200:raise RuntimeError('Unexpected checkpoint step')
    bridge=make_module('routed_lazy_mse',a.config,b.config);bridge.load_state_dict(saved['state']);del saved
    bridge=bridge.to(b.device).eval().requires_grad_(False);bridge_before=parameter_hash(bridge)
    atomic_json(run/'environment.json',dict(torch=torch.__version__,dtype='float32',device=str(b.device),
        model_revisions=cfg['model_revisions'],frozen_model_hashes=before,adapter_hash=bridge_before))
    old_native={}
    for p in (BASE/'predictions').glob('*.json'):
        r=json.loads(p.read_text())
        if r['method']=='native':old_native[r['example_id']]=r
    checked=set();captures={}
    for p in (run/'states').glob('*/metrics.json'):
        r=json.loads(p.read_text());captures[r['group']]=r
    aggregate(run,rows,cfg);event('loaded',examples=len(rows),checkpoint_step=200)
    for i,row in enumerate(rows):
        filename=hashlib.sha256(row['example_id'].encode()).hexdigest()+'.json';file=run/'predictions'/filename
        rec=json.loads(file.read_text()) if file.exists() else None
        if rec is not None and rec['context_sha256']!=context:raise RuntimeError('Saved prediction identity differs')
        if rec is not None and capture_group(row,rec) in captures:continue
        prefix,suffix=prompt(tok,row['context_text'],row['question'])
        if prefix!=row['prefix_ids'] or suffix!=row['suffix_ids']:raise RuntimeError('Prompt tokenization changed')
        reader.clear();source,source_time=timed(lambda:prefill(a,prefix),b.device)
        if row['source_name'] not in checked:
            native=prefill(b,prefix);control=native_generate(b,tok,suffix,native,cfg['max_new_tokens'])
            if control[1]!=old_native[row['example_id']]['token_ids']:raise RuntimeError('Historical native prediction mismatch')
            atomic_json(run/(row['source_name']+'-native-control.json'),dict(example_id=row['example_id'],tokens_match=True))
            checked.add(row['source_name']);del native,control
        def prepare():
            state=bridge.compile(source,a,b,prefix)
            for l in range(bridge.target_layers):
                sk,sv=state.source_cache[int(bridge.source_layer_ids[l])]
                reader.pack(sk,sv,state.routes[l],bridge.expert_source_heads[l],None)
            return state
        state,preparation=timed(prepare,b.device)
        if rec is None:
            samples=[generate_lazy(bridge,b,tok,suffix,state,cfg['max_new_tokens']) for _ in range(cfg['timing_repetitions'])]
            if any(s[1]!=samples[0][1] for s in samples):raise RuntimeError('Repeated decoding differs')
            answer,ids=samples[0][:2]
            rec={k:row[k] for k in ['example_id','document_id','source_name','length_variant']}
            rec.update(method=METHOD,context_sha256=context,prediction=answer,token_ids=ids,answers=row['answers'],
                **score(answer,row['answers']),terminated_with_eos=bool(ids and ids[-1]==tok.eos_token_id),
                source_prefill_seconds=source_time,mapping_seconds=preparation,timing_samples=[s[3] for s in samples],
                first_answer_token_seconds=[preparation+s[3]['query_first_token_seconds'] for s in samples],
                prefix_tokens=len(prefix),generated_tokens=len(ids),evaluation_updates=0,checkpoint_training_steps=200,distillation_steps=0)
            if row['source_name']=='synthetic_debug':
                import re
                rec['correct_code_present']=any(re.search(r'(?<!\d)'+re.escape(g)+r'(?!\d)',answer) is not None for g in row['answers'])
            atomic_json(file,rec);aggregate(run,rows,cfg)
            event('prediction',example=i+1,total=len(rows),example_id=row['example_id'],em=rec['em'],f1=rec['f1'],tokens=len(ids))
        group=capture_group(row,rec)
        if group not in captures:
            captures[group]=capture_case(run/'states'/group,row,rec,source,state,bridge,a,b,tok,reader)
            atomic_json(run/'capture-index.json',captures);event('capture',group=group,example_id=row['example_id'])
        del source,state;reader.clear();gc.collect();torch.mps.empty_cache()
    after=[parameter_hash(m) for m in (a,b)];bridge_after=parameter_hash(bridge)
    if before!=after or bridge_before!=bridge_after or sha(checkpoint)!=cfg['checkpoint_sha256']:
        raise RuntimeError('Frozen state changed')
    verification=dict(models_unchanged=True,adapter_unchanged=True,checkpoint_file_unchanged=True,model_sha256=after,adapter_sha256=bridge_after)
    atomic_json(run/'frozen-verification.json',verification)
    result=aggregate(run,rows,cfg)
    if result['status']!='predictions_complete':raise RuntimeError('Incomplete evaluation')
    result.update(status='complete',verification=verification,captures=captures)
    atomic_json(run/'summary.json',result);event('complete',predictions=len(rows),captures=len(captures));lock.close()


if __name__=='__main__':main()
