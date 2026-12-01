"""Frozen final maps and native controls on an outcome-selected position panel.

Import is CPU-only. Model execution requires explicit CLI invocation and the
shared compute lock. Training config/identity never becomes an eval override.
"""
import argparse
from collections import defaultdict
import fcntl
import gc
import hashlib
import json
from pathlib import Path
import random
import re
import shutil
import sys
import time

from autoresearch_fact_position_data import OUTPUT,PANEL_KIND,validate_rows
from cis6200_llm_research.handoff.data import score

ROOT=Path(__file__).resolve().parents[1]
STOPS={151645,151643}
EXPECTED_MODELS=['37ce4d954309df4412e5d3a46228ba19c8c4638e8fcf8c68c87101bae12040d2',
                 'd55c150054c4fa9fb08996002825bd376a336d06378c9ce1e34d3bd1ad59b3b7']


def file_sha(path):
    result=hashlib.sha256()
    with Path(path).open('rb') as stream:
        while block:=stream.read(1024*1024):result.update(block)
    return result.hexdigest()


def stable_sha(value):
    return hashlib.sha256(json.dumps(value,sort_keys=True,separators=(',',':')).encode()).hexdigest()


def verify_checkpoint(saved,training_identity,arm,tag,training_config):
    if training_identity.get('arm')!=arm or training_identity.get('tag')!=tag or training_identity.get('config')!=training_config:
        raise ValueError('Original training arm/tag/config identity differs')
    if saved.get('identity')!=training_identity:
        raise ValueError('Checkpoint identity differs from original training campaign')
    if saved.get('step')!=training_config['training']['steps'] or saved.get('step')!=720 or not saved.get('state'):
        raise ValueError('Need the frozen fixed final720 checkpoint with adapter state')


def prediction_metrics(prediction,tokens,answer):
    valid=bool(tokens and tokens[-1] in STOPS)
    return dict(**score(prediction,[answer]),strict_em=float(prediction.strip()==answer),code_present=answer in prediction,
                terminated_with_eos=valid,gold_eos_151645=bool(tokens and tokens[-1]==151645),
                alternate_stop_151643=bool(tokens and tokens[-1]==151643),cap_stop=bool(tokens and not valid and len(tokens)==64))


def validate_record(record,row,method,identity_hash,checkpoint_hash,decode=None):
    if record.get('evaluation_identity_sha256')!=identity_hash or record.get('training_checkpoint_sha256')!=checkpoint_hash:
        raise ValueError('Prediction evaluation/training-checkpoint identity differs')
    for key in ('example_id','document_id','source_example_id','evidence_position','prefix_token_sha256','context_sha256'):
        if record.get(key)!=row[key]:raise ValueError('Prediction row differs: '+key)
    if record.get('method')!=method or record.get('answers')!=row['answers']:
        raise ValueError('Prediction method/answer reference differs')
    tokens=record.get('token_ids',[])
    if not tokens or len(tokens)>64 or any(type(t) is not int or t<0 for t in tokens) or any(t in STOPS for t in tokens[:-1]):
        raise ValueError('Invalid generated token sequence')
    if tokens[-1] not in STOPS and len(tokens)!=64:raise ValueError('Short generation without a valid configured stop')
    prediction=record.get('prediction')
    if not isinstance(prediction,str) or (decode is not None and decode(tokens)!=prediction):
        raise ValueError('Prediction text/token decode differs')
    expected=prediction_metrics(prediction,tokens,row['answer'])
    if any(record.get(k)!=v for k,v in expected.items()):raise ValueError('Prediction derived score/stop fields differ')
    return record


def read_records(folder,rows,methods,identity_hash,checkpoint_hash,decode=None):
    folder=Path(folder);expected={r['example_id']:r for r in rows};records={}
    if folder.exists() and {p.name for p in folder.iterdir() if p.is_dir()}-set(methods):
        raise ValueError('Unexpected saved method')
    for method in methods:
        for path in sorted((folder/method).glob('*.json')):
            if path.stem not in expected:raise ValueError('Unexpected saved example')
            row=expected[path.stem];record=json.loads(path.read_text())
            key=(method,row['example_id'])
            if key in records:raise ValueError('Duplicate prediction')
            records[key]=validate_record(record,row,method,identity_hash,checkpoint_hash,decode)
    return records


def summarize(rows,methods,records):
    validate_rows(rows)
    expected={(method,row['example_id']) for method in methods for row in rows}
    if not expected or set(records)!=expected:raise ValueError('Incomplete exact position/method coverage')
    fields=('strict_em','em','f1','code_present','terminated_with_eos','gold_eos_151645','alternate_stop_151643','cap_stop')
    quality={}
    for method in methods:
        quality[method]={}
        for label,selected in [('all',rows)]+[(str(p),[r for r in rows if r['evidence_position']==p]) for p in sorted({r['evidence_position'] for r in rows})]:
            rr=[records[method,r['example_id']] for r in selected]
            quality[method][label]=dict(rows=len(rr),independent_families=len({r['document_id'] for r in selected}),
                counts={k:sum(float(r[k]) for r in rr) for k in fields},rates={k:sum(float(r[k]) for r in rr)/len(rr) for k in fields})
    return dict(quality=quality,descriptive_only=True,independent_families=3,
                uncertainty='No population CI: three outcome-selected families; five positions are dependent variants',
                interpretation='Measures position sensitivity; cannot isolate RoPE from other positional/context effects')


def build_identity(config,training_identity,campaign,checkpoint,manifest,preparation,methods,eval_tag,code):
    if config!=training_identity.get('config'):raise ValueError('Evaluation must preserve the exact original training config')
    if methods not in ([training_identity['arm']],[training_identity['arm'],'native_A','native_B']):
        raise ValueError('Need exactly the adapter, optionally both native controls')
    prep=json.loads(preparation.read_text())
    if prep.get('panel_kind')!=PANEL_KIND or prep.get('manifest',{}).get('sha256')!=file_sha(manifest):
        raise ValueError('Evaluation manifest/provenance differs')
    if prep.get('source_manifest_sha256')!=training_identity.get('manifest_sha256'):
        raise ValueError('Position source manifest differs from original training manifest')
    if prep.get('source_manifest')!=config['synthetic_manifest'] or file_sha(ROOT/config['synthetic_manifest'])!=training_identity['manifest_sha256']:
        raise ValueError('Current original training/source manifest differs')
    return dict(schema=1,arm=training_identity['arm'],training_tag=training_identity['tag'],checkpoint='final',eval_tag=eval_tag,
        training_config=config,training_campaign_identity_sha256=file_sha(campaign/'identity.json'),
        training_environment_sha256=file_sha(campaign/'environment.json'),training_manifest_sha256=training_identity['manifest_sha256'],
        training_checkpoint_sha256=file_sha(checkpoint),expected_checkpoint_step=720,
        evaluation_manifest=str(manifest.relative_to(ROOT)),evaluation_manifest_sha256=file_sha(manifest),
        evaluation_preparation_sha256=file_sha(preparation),panel_kind=PANEL_KIND,methods=methods,expected_rows=15,
        independent_families=3,max_new_tokens=64,greedy=True,updates=0,
        code={str(p.relative_to(ROOT)):file_sha(p) for p in code})


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config',required=True);parser.add_argument('--arm',choices=('lazy_mixed','dense_mixed'),required=True)
    parser.add_argument('--tag',default='v1',help='Original training campaign tag')
    parser.add_argument('--checkpoint',choices=('final',),default='final')
    parser.add_argument('--manifest',default=OUTPUT+'/examples.jsonl',help='Separate evaluation manifest; never changes training config')
    parser.add_argument('--eval-tag',default='position-v1');parser.add_argument('--native-controls',action='store_true')
    parser.add_argument('--prepare-only',action='store_true',help='CPU validate/hash exact inputs; print identity, without creating output or loading models')
    args=parser.parse_args()
    if any(not re.fullmatch(r'[A-Za-z0-9_.-]+',v) for v in (args.tag,args.eval_tag)):raise ValueError('Unsafe tag')
    config_path=ROOT/args.config;config=json.loads(config_path.read_text())
    campaign=ROOT/config['root']/'campaigns'/f'{args.arm}-{args.tag}'
    training_identity=json.loads((campaign/'identity.json').read_text());environment=json.loads((campaign/'environment.json').read_text())
    if training_identity.get('arm')!=args.arm or training_identity.get('tag')!=args.tag:
        raise ValueError('Campaign path and original training arm/tag differ')
    manifest=ROOT/args.manifest;preparation=manifest.parent/'preparation.json'
    rows=[json.loads(x) for x in manifest.read_text().splitlines() if x.strip()];validate_rows(rows)
    checkpoint=campaign/'final.pt';methods=[args.arm]+(['native_A','native_B'] if args.native_controls else [])
    code=[Path(__file__),ROOT/'scripts/autoresearch_fact_position_data.py',ROOT/'scripts/run_autoresearch_qa.py',ROOT/'src/cis6200_llm_research/handoff/data.py',
          ROOT/'src/cis6200_llm_research/handoff/common.py',config_path]
    code.extend(ROOT/p for p in training_identity['code'] if ROOT/p not in code)
    identity=build_identity(config,training_identity,campaign,checkpoint,manifest,preparation,methods,args.eval_tag,code)
    for path,value in training_identity['code'].items():
        if identity['code'].get(path)!=value:raise ValueError('Frozen training dependency code drift: '+path)
    folder=ROOT/config['root']/'fact-position-evaluation'/f'{args.arm}-{args.tag}-final-{args.eval_tag}{"-native-controls" if args.native_controls else ""}'
    if args.prepare_only:
        print(json.dumps(dict(status='ready_not_evaluated',identity=identity,evaluation_identity_sha256=stable_sha(identity),
                              planned_output=str(folder),torch_imported='torch' in sys.modules,model_forward=False,
                              model_execution_helpers_imported=[p for p in ('run_autoresearch_qa','run_no_distillation_comparison') if p in sys.modules]),sort_keys=True))
        return
    folder.mkdir(parents=True,exist_ok=True);identity_hash=stable_sha(identity)
    if (folder/'identity.json').exists() and json.loads((folder/'identity.json').read_text())!=identity:
        raise ValueError('Evaluation identity changed; use a new eval-tag')
    # Execution imports occur only after CPU input/identity validation.
    from run_autoresearch_qa import make_bridge
    from run_no_distillation_comparison import (BASE,atomic_json,freeze,prefill,parameter_hash,generate_lazy,native_generate,
        synchronize,torch,AutoModelForCausalLM,AutoTokenizer)
    atomic_json(folder/'identity.json',identity)
    for path in code:
        destination=folder/'code'/path.relative_to(ROOT);destination.parent.mkdir(parents=True,exist_ok=True)
        if destination.exists() and file_sha(destination)!=file_sha(path):raise ValueError('Frozen evaluation code snapshot differs')
        if not destination.exists():shutil.copy2(path,destination)
    def event(stage,**values):
        record=dict(utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),stage=stage,**values)
        atomic_json(folder/'status.json',record)
        with (folder/'events.jsonl').open('a') as stream:stream.write(json.dumps(record,allow_nan=False)+'\n')
        print(json.dumps(record),flush=True)
    lock=(ROOT/'results/handoff/.compute.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    try:
        event('compute_lock_acquired',updates=0);torch.set_num_threads(4);torch.manual_seed(config['seed']);random.seed(config['seed'])
        models=[freeze(AutoModelForCausalLM.from_pretrained(BASE/'input-snapshot/models'/role,local_files_only=True,
            dtype=torch.float32,attn_implementation='sdpa').to(config['device'])) for role in ('source','target')]
        a,b=models;before=[parameter_hash(m) for m in models]
        if before!=EXPECTED_MODELS or before!=environment['frozen_model_hashes'] or torch.__version__!=environment['torch']:
            raise ValueError('Loaded model hashes/runtime differ from original training environment')
        if any(set(m.generation_config.eos_token_id)!=STOPS for m in models):raise ValueError('Configured generation EOS differs')
        tokenizer=AutoTokenizer.from_pretrained(BASE/'input-snapshot/models/target',local_files_only=True)
        decode=lambda tokens:tokenizer.decode(tokens,skip_special_tokens=True).strip()
        bridge,reader,_=make_bridge(args.arm,a,b,config)
        saved=torch.load(checkpoint,map_location='cpu',weights_only=True)
        verify_checkpoint(saved,training_identity,args.arm,args.tag,config);bridge.load_state_dict(saved['state']);del saved
        bridge.eval().requires_grad_(False);adapter_before=parameter_hash(bridge)
        records=read_records(folder/'predictions',rows,methods,identity_hash,identity['training_checkpoint_sha256'],decode)
        started=time.perf_counter();prefills=compiles=0
        with torch.no_grad():
            for row in rows:
                pending=[m for m in methods if (m,row['example_id']) not in records]
                if not pending:continue
                reader.clear();source=prefill(a,row['prefix_ids']);prefills+=1
                state=bridge.compile(source,a,b,row['prefix_ids']) if args.arm in pending else None
                compiles+=int(state is not None)
                native_b=prefill(b,row['prefix_ids']) if 'native_B' in pending else None
                for method in pending:
                    if method==args.arm:prediction,tokens,_,timing=generate_lazy(bridge,b,tokenizer,row['suffix_ids'],state,64)
                    else:
                        model,cache=(a,source) if method=='native_A' else (b,native_b)
                        prediction,tokens,_,timing=native_generate(model,tokenizer,row['suffix_ids'],cache,64)
                    record={k:row[k] for k in ('example_id','document_id','source_example_id','evidence_position','prefix_token_sha256','context_sha256')}
                    record.update(method=method,evaluation_identity_sha256=identity_hash,training_checkpoint_sha256=identity['training_checkpoint_sha256'],
                        answers=row['answers'],prediction=prediction,token_ids=tokens,timing=timing,
                        quality_reader='factorized_dense' if method=='dense_mixed' else method,**prediction_metrics(prediction,tokens,row['answer']))
                    validate_record(record,row,method,identity_hash,identity['training_checkpoint_sha256'],decode)
                    atomic_json(folder/'predictions'/method/(row['example_id']+'.json'),record);records[method,row['example_id']]=record
                    event('prediction',method=method,example_id=row['example_id'],completed=len(records),total=15*len(methods))
                del state,native_b,source;reader.clear();gc.collect();torch.mps.empty_cache()
        records=read_records(folder/'predictions',rows,methods,identity_hash,identity['training_checkpoint_sha256'],decode)
        summary=summarize(rows,methods,records)
        after=[parameter_hash(m) for m in models];adapter_after=parameter_hash(bridge)
        unchanged=(before==after and adapter_before==adapter_after and file_sha(checkpoint)==identity['training_checkpoint_sha256']
            and file_sha(manifest)==identity['evaluation_manifest_sha256'] and file_sha(preparation)==identity['evaluation_preparation_sha256']
            and file_sha(campaign/'identity.json')==identity['training_campaign_identity_sha256']
            and file_sha(campaign/'environment.json')==identity['training_environment_sha256']
            and all(file_sha(ROOT/p)==value for p,value in identity['code'].items()))
        if not unchanged:raise ValueError('Frozen models/adapter/checkpoint/dataset/code changed')
        verification=dict(models_unchanged=True,adapter_unchanged=True,checkpoint_and_inputs_unchanged=True,frozen_model_hashes=after,
                          adapter_hash=adapter_after,training_checkpoint_sha256=identity['training_checkpoint_sha256'],updates=0,verified_records=len(records))
        atomic_json(folder/'frozen-verification.json',verification)
        summary.update(status='complete',evaluation_identity_sha256=identity_hash,panel_kind=PANEL_KIND,checkpoint_step=720,methods=methods,
            rows=15,records=len(records),verification=verification,final_holdout_used=False,
            execution=dict(source_prefills_this_attempt=prefills,adapter_compiles_this_attempt=compiles,elapsed_seconds=time.perf_counter()-started,
                cost_scope='Quality-reader timing; factorized dense, not materialized deployment benchmark'))
        atomic_json(folder/'summary.json',summary);event('complete',verified_records=len(records),checkpoint_step=720)
    except BaseException as exc:
        event('interrupted',error=repr(exc));raise
    finally:
        if 'reader' in locals():reader.clear()
        lock.close()


if __name__=='__main__':main()
