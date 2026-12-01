"""Oracle K/V interventions and saved-checkpoint state replay, never training.

Native-component swaps pay B document access and are not deployable transfers.
Evolution records are fresh checkpoint replays, not original training activations.
"""
import argparse
import fcntl
import gc
import hashlib
import json
import math
from pathlib import Path
import shutil
import time

from run_autoresearch_qa import read_rows,make_bridge,capture_states,gold_objective
from run_no_distillation_comparison import (
    ROOT,BASE,sha,save_pt,atomic_json,freeze,prefill,parameter_hash,generate_lazy,
    native_generate,torch,AutoModelForCausalLM,AutoTokenizer,
)
from capture_reader_failures import materialize,capture
from autoresearch_evidence import align_evidence
from cis6200_llm_research.handoff.models import continue_logits
from cis6200_llm_research.handoff.data import score
from torch.nn import functional as F


SWAPS = (('native_K_native_V','native','native'),
         ('learned_K_learned_V','learned','learned'),
         ('native_K_learned_V','native','learned'),
         ('learned_K_native_V','learned','native'))


def parse_steps(value):
    try:
        result = [int(part.strip()) for part in value.split(',')]
    except ValueError as exc:
        raise ValueError('Steps must be comma-separated nonnegative integers') from exc
    if not result or any(n<0 for n in result) or len(result)!=len(set(result)):
        raise ValueError('Steps must be unique nonnegative integers')
    return sorted(result)


def parse_ids(value):
    if value is None:return None
    ids=[part.strip() for part in value.split(',')]
    if not ids or any(not x for x in ids) or len(ids)!=len(set(ids)):
        raise ValueError('Explicit IDs must be nonempty, unique comma-separated values')
    return ids


def capture_selected(row,index,mode,capture_cases,capture_example_ids=None):
    if capture_example_ids is not None:
        return row['example_id'] in capture_example_ids
    return mode=='evolution' or index<capture_cases


def choose_rows(rows,split,max_documents,diversify=True,document_ids=None):
    """Diversify independent facts before filling from sorted document IDs."""
    if split not in ('validation','diagnostic') or (document_ids is None and max_documents<1):
        raise ValueError('Need a development split and positive document limit')
    available = [r for r in rows if r['split']==split and r.get('answerable',True)]
    groups = {}
    for row in available:
        groups.setdefault(row['document_id'],[]).append(row)
    ordered = sorted(groups)
    chosen = []
    if document_ids is not None:
        if not document_ids or len(document_ids)!=len(set(document_ids)):
            raise ValueError('Explicit document IDs must be nonempty and unique')
        absent=[doc for doc in document_ids if doc not in groups]
        if absent:
            raise ValueError('Explicit document IDs absent from answerable requested split: '+','.join(absent))
        chosen=list(document_ids)
    if document_ids is None and diversify:
        for fraction in (.1,.5,.9):
            matches = [d for d in ordered if d not in chosen and
                       any(abs(float(r.get('evidence_position',-1))-fraction)<1e-8 for r in groups[d])]
            if matches and len(chosen)<max_documents:
                chosen.append(matches[0])
    if document_ids is None:
        chosen += [d for d in ordered if d not in chosen][:max_documents-len(chosen)]
    result = []
    for doc in chosen:
        result.extend(sorted(groups[doc],key=lambda r:(str(r['length_variant']).zfill(8),r['example_id'])))
    if not result or len({r['example_id'] for r in result})!=len(result):
        raise ValueError('Empty selection or duplicate example IDs')
    return result


def assemble_swap(native,learned,key_origin,value_origin):
    """Independent cloned cache; never alias/mutate the original source caches."""
    if key_origin not in ('native','learned') or value_origin not in ('native','learned'):
        raise ValueError('Unknown cache component origin')
    if len(native)!=len(learned):
        raise ValueError('Cache layer counts differ')
    for n,l in zip(native,learned):
        if len(n)!=2 or len(l)!=2 or n[0].shape!=l[0].shape or n[1].shape!=l[1].shape:
            raise ValueError('Cache component shapes differ')
    keys = native if key_origin=='native' else learned
    values = native if value_origin=='native' else learned
    return tuple((k[0].clone(),v[1].clone()) for k,v in zip(keys,values))


def generation_eos_ids(model):
    value=model.generation_config.eos_token_id
    ids=value if isinstance(value,(list,tuple)) else [value]
    if not ids or any(type(x) is not int or x<0 for x in ids):
        raise ValueError('Generation EOS configuration must contain token IDs')
    return sorted(set(ids))


def selected_gold_metrics(logits,gold_ids,eos_id):
    """Gold-prefix conditional diagnostics include EOS, never generation success."""
    if logits.shape[-2]!=len(gold_ids) or not gold_ids or gold_ids[-1]!=eos_id:
        raise ValueError('Gold alignment must include exactly one final EOS label')
    z = logits[0].float()
    gold = torch.tensor(gold_ids,device=z.device)
    logp = z.log_softmax(-1)
    values = -logp[torch.arange(len(gold),device=z.device),gold]
    probabilities,indices = z[0].softmax(-1).topk(min(10,z.shape[-1]))
    return dict(reference_answer_ce=float(values.mean().cpu()),
        first_answer_ce=float(values[0].cpu()),
        eos_probability_after_gold=float(z[-1].softmax(-1)[eos_id].cpu()),
        gold_token_nll=values.cpu().tolist(),
        first_token_top10=[dict(token_id=int(i),probability=float(v)) for i,v in zip(indices.cpu(),probabilities.cpu())],
        metric_scope='Teacher-forced gold-answer+EOS conditional probabilities, not free-generation accuracy')


def reference_metrics(model,row,cache,eos_id):
    ids = row['suffix_ids']+row['gold_ids'][:-1]
    logits = continue_logits(model,ids,cache).logits[:,len(row['suffix_ids'])-1:]
    return selected_gold_metrics(logits,row['gold_ids'],eos_id)


def resolve_checkpoint(campaign,selector):
    if selector in ('final','best'):
        return campaign/(selector+'.pt')
    if selector.isdigit():
        return campaign/'checkpoints'/f'step-{int(selector):06d}.pt'
    raise ValueError('Checkpoint must be final/best or a saved numerical step')


def alignment_metadata(row):
    positions=row.get('evidence_positions',[])
    alignment=row.get('evidence_alignment',{})
    return dict(evidence_alignment_status='available' if positions else 'unavailable',
        evidence_alignment_strategy=alignment.get('strategy'),
        evidence_alignment_reason=alignment.get('reason'),
        evidence_alignment_spans=alignment.get('spans',[]),
        evidence_positions_count=len(positions),
        interpretation=('Evidence-token attention is available as a descriptive statistic, not causal attribution.'
                        if positions else 'Evidence token alignment unavailable; saved zero evidence mass must not be interpreted as ignoring the fact.'))


def validate_record(record,identity_hash,*,mode,row,checkpoint,step,require_artifacts):
    """Strict expected-case/mode/schema guard against vacuous resume success."""
    if not isinstance(record,dict) or record.get('identity_sha256')!=identity_hash:
        raise ValueError('Existing diagnostic record has another identity')
    for name,expected in [('mode',mode),('example_id',row['example_id']),('document_id',row['document_id']),
                          ('length_variant',row['length_variant']),('checkpoint',checkpoint),('step',step),
                          ('capture_requested',require_artifacts)]:
        if record.get(name)!=expected:
            raise ValueError('Diagnostic expected '+name+' mismatch')
    alignment=alignment_metadata(row)
    if any(record.get(k)!=v for k,v in alignment.items()):
        raise ValueError('Diagnostic evidence-alignment annotation missing or wrong')
    eos=record.get('generation_eos_token_ids')
    if not isinstance(eos,list) or not eos or any(type(x) is not int or x<0 for x in eos):
        raise ValueError('Diagnostic generation EOS metadata missing')
    if record.get('gold_eos_token_id')!=row['gold_ids'][-1]:
        raise ValueError('Diagnostic gold EOS metadata missing')
    def finite(value):
        return type(value) in (int,float) and math.isfinite(value) and value>=0
    def metrics(value):
        if not isinstance(value,dict):
            raise ValueError('Missing diagnostic metric record')
        tokens=value.get('token_ids')
        if not isinstance(tokens,list) or not tokens or any(type(t) is not int or t<0 for t in tokens):
            raise ValueError('Diagnostic needs nonempty free-generation tokens')
        if type(value.get('terminated_with_eos')) is not bool or value['terminated_with_eos']!=(tokens[-1] in eos):
            raise ValueError('Diagnostic stopping flag differs from full generation EOS set')
        if not isinstance(value.get('prediction'),str) or type(value.get('terminated_with_eos')) is not bool:
            raise ValueError('Diagnostic free-generation fields missing')
        for name in ('reference_answer_ce','first_answer_ce','eos_probability_after_gold','em','f1'):
            if not finite(value.get(name)):
                raise ValueError('Diagnostic metric missing: '+name)
        if any(value[k]>1 for k in ('eos_probability_after_gold','em','f1')):
            raise ValueError('Diagnostic probability/score outside range')
        nll=value.get('gold_token_nll')
        if not isinstance(nll,list) or len(nll)!=len(row['gold_ids']) or any(not finite(x) for x in nll):
            raise ValueError('Diagnostic gold-token metrics incomplete')
        if not isinstance(value.get('first_token_top10'),list) or not value['first_token_top10']:
            raise ValueError('Diagnostic first-token distribution missing')
    if mode=='swaps':
        conditions=record.get('conditions')
        if not isinstance(conditions,list) or len(conditions)!=len(SWAPS) or {
                c.get('condition') for c in conditions if isinstance(c,dict)}!={x[0] for x in SWAPS}:
            raise ValueError('Diagnostic needs all four K/V conditions')
        expected={label:(ko,vo) for label,ko,vo in SWAPS}
        for condition in conditions:
            ko,vo=expected[condition['condition']]
            if condition.get('key_origin')!=ko or condition.get('value_origin')!=vo or condition.get('oracle_intervention')!=(ko!=vo):
                raise ValueError('Diagnostic swap-origin/oracle labels differ')
            metrics(condition)
    elif mode=='evolution':
        metrics(record)
    else:
        raise ValueError('Unknown diagnostic mode')
    artifacts=record.get('artifacts')
    if not isinstance(artifacts,list):
        raise ValueError('Diagnostic artifacts list missing')
    expected_suffixes=(['learned-versus-native/states.pt','learned-versus-native/metrics.json',
                        'oracle-conditions.pt','evidence-alignment.json'] if mode=='swaps' else
                       ['checkpoint-replay/states.pt','checkpoint-replay/metrics.json','evidence-alignment.json'])
    if require_artifacts and any(not any(isinstance(a,dict) and str(a.get('path','')).endswith(s) for a in artifacts)
                                 for s in expected_suffixes):
        raise ValueError('Diagnostic required capture artifacts missing')
    if not require_artifacts and artifacts:
        raise ValueError('Unexpected diagnostic capture artifacts')
    for artifact in artifacts:
        if not isinstance(artifact,dict) or not artifact.get('path') or not artifact.get('sha256'):
            raise ValueError('Malformed diagnostic artifact metadata')
        if not Path(artifact['path']).is_file() or sha(artifact['path'])!=artifact['sha256']:
            raise ValueError('Completed diagnostic artifact missing or changed')
    return record


def completed_record(path,identity_hash,*,mode,row,checkpoint,step,require_artifacts):
    if not path.exists():
        return None
    return validate_record(json.loads(path.read_text()),identity_hash,mode=mode,row=row,
        checkpoint=checkpoint,step=step,require_artifacts=require_artifacts)


def state_artifacts(folder):
    return [dict(path=str(path.resolve()),sha256=sha(path))
            for path in sorted(folder.rglob('*')) if path.is_file()]


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config',required=True)
    parser.add_argument('--mode',required=True,choices=['swaps','evolution'])
    parser.add_argument('--arm',required=True,choices=['lazy_short','lazy_mixed','dense_mixed','lazy_natural','dense_natural'])
    parser.add_argument('--tag',default='v1')
    parser.add_argument('--diagnostic-tag',default='v1')
    parser.add_argument('--checkpoint',default='final')
    parser.add_argument('--steps',default='0,120,720')
    parser.add_argument('--split',default='validation',choices=['validation','diagnostic'])
    parser.add_argument('--max-documents',type=int)
    parser.add_argument('--document-ids',help='Exact comma-separated document IDs; overrides max-documents')
    parser.add_argument('--capture-example-ids',help='Exact comma-separated selected example IDs; replaces default capture selection')
    parser.add_argument('--max-new-tokens',type=int,default=64)
    parser.add_argument('--capture-cases',type=int,default=1,help='Swaps only; evolution captures every selected case')
    args = parser.parse_args()
    if args.max_new_tokens<1 or args.capture_cases<0:
        raise ValueError('Positive generation cap and nonnegative capture limit required')
    maximum = args.max_documents if args.max_documents is not None else (3 if args.mode=='swaps' else 1)
    config_path = Path(args.config).resolve()
    config = json.loads(config_path.read_text())
    manifest = ROOT/config['natural_manifest' if 'natural' in args.arm else 'synthetic_manifest']
    document_ids=parse_ids(args.document_ids)
    capture_ids=parse_ids(args.capture_example_ids)
    rows = choose_rows(read_rows(manifest),args.split,maximum,diversify=args.mode=='swaps',document_ids=document_ids)
    if capture_ids is not None:
        missing=set(capture_ids)-{r['example_id'] for r in rows}
        if missing:
            raise ValueError('Capture example IDs absent from selected answerable split: '+','.join(sorted(missing)))
    campaign = ROOT/config['root']/'campaigns'/(args.arm+'-'+args.tag)
    training_identity_path = campaign/'identity.json'
    training_identity = json.loads(training_identity_path.read_text())
    if training_identity['config']!=config or training_identity['manifest_sha256']!=sha(manifest):
        raise ValueError('Training config/data identity differs')
    selectors = [str(n) for n in parse_steps(args.steps)] if args.mode=='evolution' else [args.checkpoint]
    checkpoints = {n:resolve_checkpoint(campaign,n) for n in selectors}
    checkpoint_hashes = {n:sha(p) for n,p in checkpoints.items()}
    name = '-'.join(selectors)
    panel=(f'd{maximum}' if document_ids is None else
           'selected-'+hashlib.sha256(json.dumps(document_ids).encode()).hexdigest()[:12])
    if capture_ids is not None:
        panel+='-captures-'+hashlib.sha256(json.dumps(capture_ids).encode()).hexdigest()[:12]
    folder = campaign/f'diagnostics-{args.mode}-{args.split}-{name}-{panel}-{args.diagnostic_tag}'
    folder.mkdir(parents=True,exist_ok=True)
    code = [Path(__file__),ROOT/'scripts/run_autoresearch_qa.py',ROOT/'scripts/capture_reader_failures.py',
        ROOT/'scripts/autoresearch_dense_reader.py',ROOT/'scripts/autoresearch_evidence.py',ROOT/'scripts/qa_lazy_reader.py',
        ROOT/'scripts/no_distillation_chunked_reader.py',ROOT/'scripts/no_distillation_batched_reader.py',
        ROOT/'scripts/run_no_distillation_comparison.py',ROOT/'scripts/run_lazy_qa_gate.py',
        ROOT/'src/cis6200_llm_research/handoff/models.py',
        ROOT/'src/cis6200_llm_research/handoff/architecture_routed_lazy.py']
    identity = dict(mode=args.mode,arm=args.arm,tag=args.tag,diagnostic_tag=args.diagnostic_tag,
        checkpoint_sha256=checkpoint_hashes,config_sha256=sha(config_path),
        training_identity_sha256=sha(training_identity_path),manifest_sha256=sha(manifest),
        selected_examples=[r['example_id'] for r in rows],max_new_tokens=args.max_new_tokens,
        capture_cases=args.capture_cases,requested_document_ids=document_ids,capture_example_ids=capture_ids,code={str(p.relative_to(ROOT)):sha(p) for p in code},
        labels=dict(swaps='Native-component swaps are oracle diagnostics requiring B document access',
                    evolution='Fresh saved-checkpoint replay; not original training activation logs',
                    case_selection=('Explicit caller/outcome-selected cases: descriptive diagnostics, not an unbiased accuracy sample'
                        if document_ids is not None or capture_ids is not None else
                        'Predeclared deterministic development panel, not final holdout')))
    identity_hash = hashlib.sha256(json.dumps(identity,sort_keys=True).encode()).hexdigest()
    if (folder/'identity.json').exists() and json.loads((folder/'identity.json').read_text())!=identity:
        raise ValueError('Diagnostic identity changed; choose a new diagnostic-tag')
    atomic_json(folder/'identity.json',identity)
    atomic_json(folder/'selected-examples.json',rows)
    for path in code:
        target = folder/'code'/path.relative_to(ROOT)
        target.parent.mkdir(parents=True,exist_ok=True)
        if target.exists() and sha(target)!=sha(path):
            raise ValueError('Refusing to overwrite changed code snapshot')
        if not target.exists():
            shutil.copy2(path,target)
    def event(stage,**values):
        record = dict(stage=stage,utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),**values)
        atomic_json(folder/'status.json',record)
        with (folder/'events.jsonl').open('a') as f:
            f.write(json.dumps(record,allow_nan=False)+'\n')
        print(json.dumps(record,allow_nan=False),flush=True)
    lock = (ROOT/'results/handoff/.compute.lock').open('a')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    reader = None
    try:
        event('compute_lock_acquired')
        torch.set_num_threads(4)
        a,b = [freeze(AutoModelForCausalLM.from_pretrained(BASE/'input-snapshot/models'/role,
            local_files_only=True,trust_remote_code=False,dtype=torch.float32,
            attn_implementation='sdpa').to(config['device'])) for role in ('source','target')]
        tok = AutoTokenizer.from_pretrained(BASE/'input-snapshot/models/target',local_files_only=True)
        models_before = dict(source=parameter_hash(a),target=parameter_hash(b))
        bridge,reader,_ = make_bridge(args.arm,a,b,config)
        # Align a copied row only. Original manifest identity and token lists stay intact.
        aligned_rows=[]
        for original in rows:
            copied=dict(original)
            alignment=align_evidence(tok,original)
            copied['evidence_alignment']=alignment
            copied['evidence_positions']=alignment['token_indices']
            aligned_rows.append(copied)
        rows=aligned_rows
        atomic_json(folder/'evidence-alignment.json',dict(
            available=sum(r['evidence_alignment']['status']=='available' for r in rows),
            unavailable=sum(r['evidence_alignment']['status']!='available' for r in rows),
            examples={r['example_id']:r['evidence_alignment'] for r in rows}))
        records = []
        adapter_verification = {}
        for selector,path in checkpoints.items():
            saved = torch.load(path,map_location='cpu',weights_only=True)
            if saved['identity']!=training_identity:
                raise ValueError('Checkpoint identity mismatch')
            bridge.load_state_dict(saved['state'])
            bridge.eval().requires_grad_(False)
            step = saved['step']
            if selector.isdigit() and step!=int(selector):
                raise ValueError('Numerical checkpoint step differs from filename selector')
            del saved
            before = parameter_hash(bridge)
            for index,row in enumerate(rows):
                destination = folder/'records'/selector/(hashlib.sha256(row['example_id'].encode()).hexdigest()+'.json')
                should_capture = capture_selected(row,index,args.mode,args.capture_cases,capture_ids)
                existing = completed_record(destination,identity_hash,mode=args.mode,row=row,
                    checkpoint=selector,step=step,require_artifacts=should_capture)
                if existing is not None:
                    records.append(existing)
                    continue
                reader.clear()
                gc.collect()
                if b.device.type=='mps':
                    torch.mps.empty_cache()
                source = prefill(a,row['prefix_ids'])
                state = bridge.compile(source,a,b,row['prefix_ids'])
                mapped = (materialize(bridge,state) if hasattr(state,'routes') else bridge.materialize(state)) if args.mode=='swaps' else None
                record = dict(identity_sha256=identity_hash,mode=args.mode,checkpoint=selector,step=step,
                    example_id=row['example_id'],document_id=row['document_id'],length_variant=row['length_variant'],
                    evidence_position=row.get('evidence_position'),answers=row['answers'],artifacts=[],
                    capture_requested=should_capture,generation_eos_token_ids=generation_eos_ids(b),
                    gold_eos_token_id=tok.eos_token_id,case_selection=identity['labels']['case_selection'],
                    **alignment_metadata(row))
                should_capture = capture_selected(row,index,args.mode,args.capture_cases,capture_ids)
                attempt = folder/'captures'/selector/hashlib.sha256(row['example_id'].encode()).hexdigest()/f'attempt-{time.time_ns()}'
                if args.mode=='swaps':
                    native = prefill(b,row['prefix_ids'])
                    conditions = []
                    captured_conditions = {}
                    for label,key_origin,value_origin in SWAPS:
                        cache = assemble_swap(native,mapped,key_origin,value_origin)
                        metrics = reference_metrics(b,row,cache,tok.eos_token_id)
                        prediction,tokens,_,timing = native_generate(b,tok,row['suffix_ids'],cache,args.max_new_tokens)
                        condition = dict(condition=label,key_origin=key_origin,value_origin=value_origin,
                            oracle_intervention=key_origin!=value_origin,
                            native_document_component_used='native' in (key_origin,value_origin),
                            prediction=prediction,token_ids=tokens,terminated_with_eos=bool(tokens and tokens[-1] in generation_eos_ids(b)),
                            code_present=row['answers'][0] in prediction,**metrics,**score(prediction,row['answers']))
                        conditions.append(condition)
                        if should_capture:
                            gold = row['gold_ids'][:24]
                            probe = row['suffix_ids']+gold[:-1]
                            selected = list(range(len(row['suffix_ids'])-1,len(probe)))
                            logits,layers = capture(b,probe,cache,selected,row.get('evidence_positions',[]),False)
                            captured_conditions[label]=dict(gold_probe_ids=gold,probe_ids=probe,
                                selected_query_indices=selected,evidence_positions=row.get('evidence_positions',[]),
                                logits=logits,layers=layers,
                                gold_truncated=len(row['gold_ids'])>24,
                                probe_note='Gold truncation adds no artificial EOS; probabilities conditional on supplied gold prefix',
                                **alignment_metadata(row))
                        del cache
                    record.update(conditions=conditions,scope='Oracle/native component interventions, not deployable reader quality or speed')
                    learned = next(c for c in conditions if c['condition']=='learned_K_learned_V')
                    if should_capture:
                        reader.clear()
                        capture_states(attempt/'learned-versus-native',bridge,a,b,tok,row,learned,source)
                        save_pt(attempt/'oracle-conditions.pt',dict(row=row,conditions=captured_conditions))
                    del native
                else:
                    loss,logits = gold_objective(bridge,a,b,row,source)
                    metrics = selected_gold_metrics(logits,row['gold_ids'],tok.eos_token_id)
                    del loss,logits
                    reader.clear()
                    state = bridge.compile(source,a,b,row['prefix_ids'])
                    prediction,tokens,_,_ = generate_lazy(bridge,b,tok,row['suffix_ids'],state,args.max_new_tokens)
                    record.update(prediction=prediction,token_ids=tokens,
                        terminated_with_eos=bool(tokens and tokens[-1] in generation_eos_ids(b)),
                        code_present=row['answers'][0] in prediction,**metrics,**score(prediction,row['answers']),
                        scope='Fresh checkpoint replay on fixed development cases; not original training activation logs')
                    reader.clear()
                    if should_capture:
                        capture_states(attempt/'checkpoint-replay',bridge,a,b,tok,row,record,source)
                if should_capture:
                    atomic_json(attempt/'evidence-alignment.json',alignment_metadata(row))
                    record['artifacts']=state_artifacts(attempt)
                # Completion marker is written last; partial capture attempts survive.
                validate_record(record,identity_hash,mode=args.mode,row=row,checkpoint=selector,step=step,
                    require_artifacts=should_capture)
                atomic_json(destination,record)
                records.append(record)
                event('case_complete',checkpoint=selector,step=step,example_id=row['example_id'],count=len(records))
                del source,state,mapped
                reader.clear()
            after = parameter_hash(bridge)
            adapter_verification[selector]=dict(before=before,after=after,unchanged=before==after)
            if before!=after:
                raise RuntimeError('Checkpoint replay changed adapter weights')
        models_after = dict(source=parameter_hash(a),target=parameter_hash(b))
        verification = dict(models_unchanged=models_before==models_after,
            adapters_unchanged=all(v['unchanged'] for v in adapter_verification.values()),
            checkpoint_files_unchanged=all(sha(checkpoints[n])==h for n,h in checkpoint_hashes.items()),
            before=models_before,after=models_after,adapters=adapter_verification)
        atomic_json(folder/'frozen-verification.json',verification)
        if not all(verification[k] for k in ('models_unchanged','adapters_unchanged','checkpoint_files_unchanged')):
            raise RuntimeError('Frozen model/adapter/checkpoint verification failed')
        if len(records)!=len(rows)*len(selectors):
            raise RuntimeError('Diagnostic coverage incomplete')
        atomic_json(folder/'summary.json',dict(status='complete',mode=args.mode,identity_sha256=identity_hash,
            records=len(records),examples=len(rows),documents=len({r['document_id'] for r in rows}),
            checkpoints=selectors,verification=verification,labels=identity['labels'],
            limitations=['Development-case diagnostics, not final held-out results.',
                'Native-component swaps pay B document access and do not establish deployment benefit.',
                'Gold probabilities are conditional on forced prefixes, separate from saved free generation.',
                'Checkpoint evolution replays saved weights; it does not recover original training activations.',
                'Representative cases cannot uniquely identify routing, map capacity, or optimization causes.',
                'Missing evidence token alignment is marked unavailable; zero attention mass then has no fact-attention interpretation.']))
        event('complete',records=len(records))
    except BaseException as exc:
        event('interrupted',error=repr(exc))
        raise
    finally:
        if reader is not None:
            reader.clear()
        lock.close()


if __name__=='__main__':
    main()
