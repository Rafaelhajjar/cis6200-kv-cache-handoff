"""Fresh natural-QA A/B/no-context controls; preparation is CPU-testable.

The no-context condition constructs the canonical system/question-only prompt
and passes cache=None. It never reuses a suffix cut after a document prefix.
Run only when authorized and while holding the shared compute lock.
"""
import argparse
from collections import defaultdict
import fcntl
import gc
import hashlib
import json
import math
from pathlib import Path
import re
import shutil
import statistics
import time

from run_no_distillation_comparison import (
    ROOT,BASE,sha,atomic_json,freeze,prefill,parameter_hash,native_generate,
    torch,AutoModelForCausalLM,AutoTokenizer,
)
from cis6200_llm_research.handoff.data import prompt,score,PROMPT_ID

METHODS=("native_A","native_B","no_context_B")
EXPECTED_MODEL_HASHES={
    "source":"37ce4d954309df4412e5d3a46228ba19c8c4638e8fcf8c68c87101bae12040d2",
    "target":"d55c150054c4fa9fb08996002825bd376a336d06378c9ce1e34d3bd1ad59b3b7",
}


def select_rows(rows):
    selected=[r for r in rows if r['split']=='validation' and r.get('answerable',True)]
    if not selected or len({r['example_id'] for r in selected})!=len(selected):
        raise ValueError('Need nonempty unique eligible validation questions')
    if any(r.get('length_variant')!='natural' for r in selected):
        raise ValueError('Natural QA controls only')
    return selected


def no_context_suffix(tokenizer,row):
    prefix,suffix=prompt(tokenizer,None,row['question'])
    if prefix:
        raise ValueError('Canonical no-context prompt unexpectedly has a prefix')
    return suffix


def stop_ids(model):
    value=model.generation_config.eos_token_id
    return set(value if isinstance(value,list) else [value])


def validate_record(record,row,identity_hash,noctx_ids,stops,limit):
    if record.get('identity_sha256')!=identity_hash:
        raise ValueError('Control record identity differs')
    for field in ('example_id','document_id'):
        if record.get(field)!=row[field]:
            raise ValueError(f'Control record {field} differs')
    conditions=record.get('conditions',[])
    if len(conditions)!=3 or {r.get('method') for r in conditions}!=set(METHODS):
        raise ValueError('Control record needs exactly A/B/no-context conditions')
    for c in conditions:
        if c.get('answers')!=row['answers']:
            raise ValueError('Control answer references differ')
        tokens=c.get('token_ids',[])
        configured=stops['source' if c['method']=='native_A' else 'target']
        valid=bool(tokens and tokens[-1] in configured)
        if not tokens or len(tokens)>limit or any(t in configured for t in tokens[:-1]):
            raise ValueError('Invalid control generation tokens')
        if not valid and len(tokens)!=limit:
            raise ValueError('Unexplained short control generation')
        if c.get('valid_termination')!=valid or c.get('gold_eos_151645')!=bool(tokens[-1]==151645):
            raise ValueError('Control stop indicators differ from tokens')
        if c.get('cap_stop')!=bool(not valid and len(tokens)==limit):
            raise ValueError('Control cap indicator differs from tokens')
        expected=score(c['prediction'],row['answers'])
        if any(not math.isfinite(c.get(k,float('inf'))) or abs(c.get(k,float('inf'))-expected[k])>1e-10 for k in ('em','f1')):
            raise ValueError('Control scores disagree with references')
        if c['method']=='no_context_B':
            if c.get('prefix_token_count')!=0 or c.get('question_only_suffix_ids')!=noctx_ids or c.get('cache_is_none') is not True:
                raise ValueError('No-context control prompt/cache differs from canonical input')
        elif c.get('cache_is_none') is not False or c.get('prefix_token_count')!=len(row['prefix_ids']):
            raise ValueError('Native control document prefix/cache differs')
    return record


def summarize(records):
    result={}
    for method in METHODS:
        rows=[dict(c,document_id=r['document_id']) for r in records for c in r['conditions'] if c['method']==method]
        groups=defaultdict(list)
        for row in rows:groups[row['document_id']].append(row)
        result[method]=dict(questions=len(rows),documents=len(groups),
            question_weighted={k:statistics.mean(float(r[k]) for r in rows) for k in ('em','f1','valid_termination','gold_eos_151645','cap_stop')},
            document_weighted={k:statistics.mean(statistics.mean(r[k] for r in g) for g in groups.values()) for k in ('em','f1')})
    return result


@torch.no_grad()
def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config',required=True)
    parser.add_argument('--tag',default='natural-controls-v1')
    parser.add_argument('--max-new-tokens',type=int)
    args=parser.parse_args()
    if not re.fullmatch('[A-Za-z0-9_-]+',args.tag):
        raise ValueError('Use a simple control tag')
    config_path=Path(args.config).resolve()
    config=json.loads(config_path.read_text())
    manifest=ROOT/config['natural_manifest']
    rows=select_rows([json.loads(line) for line in manifest.open() if line.strip()])
    limit=args.max_new_tokens if args.max_new_tokens is not None else config['evaluation']['max_new_tokens']
    if limit<1:raise ValueError('Positive generation cap required')
    folder=ROOT/config['root']/'control-panels'/('natural-validation-'+args.tag)
    folder.mkdir(parents=True,exist_ok=True)
    code=[Path(__file__),ROOT/'scripts/run_no_distillation_comparison.py',
        ROOT/'src/cis6200_llm_research/handoff/models.py',
        ROOT/'src/cis6200_llm_research/handoff/data.py',
        ROOT/'src/cis6200_llm_research/handoff/common.py',config_path]
    identity=dict(methods=list(METHODS),manifest_sha256=sha(manifest),max_new_tokens=limit,
        selected_examples=[r['example_id'] for r in rows],expected_model_parameter_hashes=EXPECTED_MODEL_HASHES,
        expected_generation_stop_ids=[151645,151643],
        prompt_template_id=PROMPT_ID,no_context='Canonical prompt(tokenizer,None,question), cache=None, no document suffix reuse',
        code={str(p.relative_to(ROOT)):sha(p) for p in code})
    identity_hash=hashlib.sha256(json.dumps(identity,sort_keys=True).encode()).hexdigest()
    ipath=folder/'identity.json'
    if ipath.exists() and json.loads(ipath.read_text())!=identity:
        raise ValueError('Control identity changed; choose a new tag')
    atomic_json(ipath,identity)
    for path in code:
        destination=folder/'code'/path.relative_to(ROOT)
        destination.parent.mkdir(parents=True,exist_ok=True)
        if destination.exists() and sha(destination)!=sha(path):
            raise ValueError('Frozen control source snapshot changed')
        if not destination.exists():shutil.copy2(path,destination)
    def event(stage,**values):
        record=dict(stage=stage,utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),**values)
        atomic_json(folder/'status.json',record)
        with (folder/'events.jsonl').open('a') as stream:stream.write(json.dumps(record,allow_nan=False)+'\n')
        print(json.dumps(record),flush=True)
    lock=(ROOT/'results/handoff/.compute.lock').open('a')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    try:
        event('compute_lock_acquired')
        torch.set_num_threads(4)
        models={role:freeze(AutoModelForCausalLM.from_pretrained(BASE/'input-snapshot/models'/role,
            local_files_only=True,trust_remote_code=False,dtype=torch.float32,
            attn_implementation='sdpa').to(config['device'])) for role in ('source','target')}
        before={role:parameter_hash(m) for role,m in models.items()}
        if before!=EXPECTED_MODEL_HASHES:
            raise ValueError('Loaded control models differ from original pinned parameter hashes')
        tok=AutoTokenizer.from_pretrained(BASE/'input-snapshot/models/target',local_files_only=True)
        stops={role:stop_ids(m) for role,m in models.items()}
        if any(value!={151645,151643} for value in stops.values()):
            raise ValueError('Loaded control generation stop policy differs from pinned models')
        atomic_json(folder/'environment.json',dict(frozen_model_hashes=before,stop_ids={k:sorted(v) for k,v in stops.items()}))
        records=[]
        for row in rows:
            noctx=no_context_suffix(tok,row)
            destination=folder/'records'/(hashlib.sha256(row['example_id'].encode()).hexdigest()+'.json')
            if destination.exists():
                records.append(validate_record(json.loads(destination.read_text()),row,identity_hash,noctx,stops,limit))
                continue
            conditions=[]
            for method in METHODS:
                model=models['source' if method=='native_A' else 'target']
                cache=None if method=='no_context_B' else prefill(model,row['prefix_ids'])
                suffix=noctx if method=='no_context_B' else row['suffix_ids']
                prediction,tokens,_,timing=native_generate(model,tok,suffix,cache,limit)
                valid=bool(tokens and tokens[-1] in stop_ids(model))
                conditions.append(dict(method=method,prediction=prediction,token_ids=tokens,answers=row['answers'],
                    valid_termination=valid,gold_eos_151645=bool(tokens and tokens[-1]==151645),
                    cap_stop=bool(tokens and not valid and len(tokens)==limit),
                    input_access='question+system only' if method=='no_context_B' else 'full document+question',
                    prefix_token_count=0 if method=='no_context_B' else len(row['prefix_ids']),
                    question_only_suffix_ids=noctx if method=='no_context_B' else None,
                    cache_is_none=cache is None,timing=timing,**score(prediction,row['answers'])))
                del cache
                gc.collect()
                if model.device.type=='mps':torch.mps.empty_cache()
            record=dict(identity_sha256=identity_hash,example_id=row['example_id'],document_id=row['document_id'],conditions=conditions)
            validate_record(record,row,identity_hash,noctx,stops,limit)
            atomic_json(destination,record)
            records.append(record)
            event('question_complete',completed=len(records),total=len(rows),example_id=row['example_id'])
        if len(records)!=len(rows):raise RuntimeError('Control question count differs')
        after={role:parameter_hash(m) for role,m in models.items()}
        verification=dict(models_unchanged=before==after,before=before,after=after)
        atomic_json(folder/'frozen-verification.json',verification)
        if not verification['models_unchanged']:raise RuntimeError('Frozen control models changed')
        atomic_json(folder/'summary.json',dict(status='complete',identity_sha256=identity_hash,questions=len(rows),
            documents=len({r['document_id'] for r in rows}),conditions=3*len(rows),quality=summarize(records),verification=verification,
            metric_scope='Normalized exact match and word-overlap F1; F1 is not semantic answer accuracy',
            cost_scope='Quality controls; saved timing is generation only, not a deployment cost benchmark',
            final_holdout_used=False))
        event('complete',questions=len(rows),conditions=3*len(rows))
    except BaseException as exc:
        event('interrupted',error=repr(exc))
        raise
    finally:
        lock.close()


if __name__=='__main__':main()
