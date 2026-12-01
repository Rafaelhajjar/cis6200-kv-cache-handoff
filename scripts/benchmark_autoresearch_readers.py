"""Versioned, fail-closed reader GOLD-REPLAY benchmark. Default: no execution.

Only explicit --execute, absent named predecessor PIDs with terminal proofs,
and the idle project compute lock permit framework imports/output creation.
Actual jobs are controller-owned. No training, resume, retries or holdout.
"""
import argparse
from collections import Counter
import fcntl
import gc
import hashlib
import json
import math
from pathlib import Path
import re
import statistics
import string
import subprocess
import sys
import time

ROOT=Path(__file__).resolve().parents[1]
OUTPUT_ROOT=ROOT/'results/autoresearch/20261128-metal-reader'
OLD=ROOT/'results/autoresearch/20261128-qa-interface'
MODEL_ROOT=ROOT/'results/comparisons/20261104-initial-baselines-calibration6144/input-snapshot/models'
VARIANTS={'packed_metal_t1':'scripts/metal_t1_lazy_reader.py',
          'direct_metal_all_t':'scripts/metal_direct_lazy_reader.py','dense_materialized':None}
CONFIGS={'configs/handoff/autoresearch-qa-20261128.json':'v1',
         'configs/handoff/autoresearch-natural64-20261128.json':'natural64-v1'}
MODELS=['37ce4d954309df4412e5d3a46228ba19c8c4638e8fcf8c68c87101bae12040d2',
        'd55c150054c4fa9fb08996002825bd376a336d06378c9ce1e34d3bd1ad59b3b7']
STOPS={151645,151643}
HELPERS=('scripts/autoresearch_fixed_replay.py','scripts/run_no_distillation_comparison.py',
         'scripts/autoresearch_benchmark.py','scripts/no_distillation_chunked_reader.py',
         'scripts/no_distillation_batched_reader.py','scripts/autoresearch_dense_reader.py',
         'src/cis6200_llm_research/handoff/models.py','src/cis6200_llm_research/handoff/architecture_routed_lazy.py',
         'src/cis6200_llm_research/handoff/data.py','src/cis6200_llm_research/handoff/common.py',
         'src/cis6200_llm_research/handoff/baselines.py')


def require(value,message):
    if not value:raise RuntimeError(message)


def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        while block:=f.read(1024*1024):h.update(block)
    return h.hexdigest()


def read(path):return json.loads(Path(path).read_text())
def rows(path):return [json.loads(x) for x in Path(path).read_text().splitlines() if x.strip()]
def stable(value):return hashlib.sha256(json.dumps(value,sort_keys=True,separators=(',',':')).encode()).hexdigest()


def path(value):
    result=(ROOT/value).resolve();require(result.is_relative_to(ROOT),'Only canonical local project inputs accepted')
    require(not any(t in str(result).lower() for t in ('holdout','heldout')),'No held-out inputs')
    return result


def write(target,value):
    target=Path(target);require(not target.exists(),'No overwrites/resume: '+str(target))
    target.parent.mkdir(parents=True,exist_ok=True)
    with target.open('x') as f:f.write(json.dumps(value,indent=2,sort_keys=True,allow_nan=False)+'\n')


def score(text,answers):
    def norm(t):return re.sub(r'\b(a|an|the)\b',' ',t.lower().translate(str.maketrans('','',string.punctuation))).split()
    p=norm(text);em=f1=0.
    for answer in answers:
        a=norm(answer);common=sum((Counter(p)&Counter(a)).values());em=max(em,float(p==a));f1=max(f1,2*common/(len(p)+len(a)) if p or a else 1.)
    return dict(em=em,f1=f1)


def validate_coverage(records,expected_ids,repetitions=1):
    found=[(r['example_id'],r.get('repetition',0)) for r in records]
    wanted={(key,rep) for key in expected_ids for rep in range(repetitions)}
    require(bool(wanted) and len(found)==len(set(found)) and set(found)==wanted,'Missing/duplicate/unexpected exact case coverage')


def prior_gate(args):
    require(args.prior_pid and len(args.prior_pid)==len(args.prior_log)==len(args.prior_terminal),'Supply aligned actual prior PID/log/terminal triples')
    result=[]
    for pid,name,terminal in zip(args.prior_pid,args.prior_log,args.prior_terminal):
        require(pid>1,'Actual prior PID must be greater than1')
        check=subprocess.run(['ps','-p',str(pid),'-o','command='],capture_output=True,text=True)
        require(check.returncode==1,'Prior PID is live or absence unverified: '+str(pid))
        source=path(name);last=rows(source)[-1] if source.suffix=='.jsonl' else read(source)
        field='stage' if source.suffix=='.jsonl' else 'status'
        require(last.get(field)==terminal,'Named prior stage lacks expected terminal: '+str(source))
        result.append(dict(pid=pid,absence_returncode=1,source=str(source.relative_to(ROOT)),source_sha256=sha(source),terminal_field=field,terminal=terminal))
    lock=(ROOT/'results/handoff/.compute.lock').open('r+')
    try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    except BaseException:lock.close();raise
    return lock,result


def primary(campaign,label,step,selected):
    folder=campaign/('evaluate-validation-'+label);summary=read(folder/'summary.json')
    wanted=dict(status='evaluation_complete',checkpoint=label,step=step,split='validation',count=34)
    require(all(summary.get(k)==v for k,v in wanted.items()),'Saved primary phase selection/coverage differs')
    ids={r['example_id'] for r in selected};files=[p for p in folder.glob('*.json') if p.name!='summary.json']
    require(len(files)==34 and {p.stem for p in files}==ids,'Need exact full34 saved primary outputs')
    matches=[e for e in rows(campaign/'events.jsonl') if e.get('stage')=='evaluation_complete' and all(e.get(k)==v for k,v in wanted.items() if k!='status') and e.get('elapsed_seconds')==summary['elapsed_seconds']]
    require(matches and matches[-1].get('models_unchanged') is True and matches[-1].get('frozen_model_hashes')==MODELS,'Saved primary own completion/frozen proof absent')
    result={}
    for r in selected:
        p=folder/(r['example_id']+'.json');v=read(p)
        require(all(v.get(k)==r[k] for k in ('example_id','document_id','length_variant','answers')),'Primary row/reference differs')
        require(all(math.isclose(v[k],x,abs_tol=1e-12) for k,x in score(v['prediction'],r['answers']).items()),'Primary saved scores differ')
        result[r['example_id']]=v
    return result,[folder/'summary.json']+files


def prepare(args):
    config_path=path(args.config);relative=str(config_path.relative_to(ROOT))
    require(relative in CONFIGS and args.tag==CONFIGS[relative],'Use an exact canonical old14/v1 or new64/natural64-v1 recipe')
    config=read(config_path);require(config['device']=='mps' and config['training']['steps']==720 and config['evaluation']['max_new_tokens']==64,'Only frozen MPS720/cap64 recipe')
    arm='dense_natural' if args.variant=='dense_materialized' else 'lazy_natural'
    manifest=path(config['natural_manifest']);data=rows(manifest)
    require(all(r['split'] in ('train','validation') for r in data),'No evaluation outside train/development manifest')
    selected=[r for r in data if r['split']=='validation' and r.get('answerable',True)]
    original=[r for r in rows(OLD/'data/natural.jsonl') if r['split']=='validation' and r.get('answerable',True)]
    require(selected==original and len(selected)==34 and len({r['document_id'] for r in selected})==8,'Read exact original34 validation objects/8docs')
    campaign=path(config['root'])/'campaigns'/(arm+'-'+args.tag);identity=read(campaign/'identity.json');trained=read(campaign/'summary.json');env=read(campaign/'environment.json')
    require(identity['arm']==arm and identity['tag']==args.tag and identity['config']==config and identity['manifest_sha256']==sha(manifest),'Campaign config/data/arm identity differs')
    require(trained['status']=='training_complete' and trained['step']==720 and trained['models_unchanged'] and trained['frozen_model_hashes']==env['frozen_model_hashes']==MODELS,'Need complete frozen720 campaign')
    step=720 if args.checkpoint=='final' else trained['best']['step'];checkpoint=campaign/(args.checkpoint+'.pt')
    require(checkpoint.is_file(),'Selected checkpoint is absent')  # No PT reads during preparation.
    phase,phase_files=primary(campaign,args.checkpoint,step,selected)
    control=OLD/'control-panels/natural-validation-fresh-natural-v1';ci=read(control/'identity.json');cs=read(control/'summary.json')
    require(cs['status']=='complete' and cs['questions']==34 and cs['documents']==8 and cs['conditions']==102 and cs['verification']['models_unchanged'],'Complete shared native controls required')
    require(cs['verification']['before']==cs['verification']['after']==dict(zip(('source','target'),MODELS)) and ci['selected_examples']==[r['example_id'] for r in selected] and ci['max_new_tokens']==64,'Shared controls models/cohort/cap differ')
    native={};control_files=list((control/'records').glob('*.json'))
    require(len(control_files)==34,'Shared controls count differs')
    for f in control_files:
        v=read(f);matches=[c for c in v['conditions'] if c['method']=='native_B'];require(len(matches)==1,'Native control missing/duplicate')
        require(v['example_id'] not in native,'Duplicate native control');native[v['example_id']]=matches[0]
    require(set(native)==set(phase),'Native controls coverage differs')
    files={Path(__file__).resolve(),config_path,manifest,campaign/'identity.json',campaign/'summary.json',campaign/'environment.json',campaign/'events.jsonl',control/'identity.json',control/'summary.json',*phase_files,*control_files}
    for name,digest in identity['code'].items():require(sha(path(name))==digest,'Frozen training dependency drift: '+name);files.add(path(name))
    files.update(path(name) for name in HELPERS)
    if VARIANTS[args.variant]:files.add(path(VARIANTS[args.variant]))
    for role in ('source','target'):
        for p in (MODEL_ROOT/role).iterdir():
            if p.suffix in ('.json','.txt'):files.add(p)
        require(set(read(MODEL_ROOT/role/'generation_config.json')['eos_token_id'])==STOPS,'Pinned generation EOS set differs')
    output=OUTPUT_ROOT/args.run_tag/(args.variant+'-'+args.tag+'-'+args.checkpoint+'-gold-replay')
    require(not output.exists(),'Output exists; no resume or retry')
    return dict(config=config,config_path=config_path,arm=arm,campaign=campaign,checkpoint=checkpoint,step=step,selected=selected,primary=phase,native=native,output=output,
                pins={str(p.relative_to(ROOT)):sha(p) for p in sorted(files)})


def independent_proof(acceptance,accepted_checkpoint,stage_pins,core_pins):
    checker=path(acceptance['checker_path']);report_path=path(acceptance['report_path'])
    require(checker.is_relative_to(ROOT/'reports') and checker.suffix=='.py' and report_path.is_relative_to(ROOT/'reports'),'Independent checker and saved acceptance must be report artifacts')
    require(sha(checker)==acceptance['checker_sha256'] and sha(report_path)==acceptance['report_sha256'],'Independent checker/output bytes changed')
    report=read(report_path);status=acceptance['expected_status']
    require(isinstance(status,str) and len(status)>20 and status not in ('accepted_runtime_parity','accepted_checked') and report.get('status')==status,'Independent checker status differs')
    require(report.get('questions')==34 and report.get('documents')==8 and report.get('final_holdout_used') is False and report.get('checkpoint_sha256')==accepted_checkpoint,'Independent acceptance cohort/checkpoint/protected-data proof differs')
    require(all(report.get('source_sha256',{}).get(name)==digest for name,digest in (stage_pins|core_pins).items()),'Independent checker did not pin all raw phase bytes/core code')
    return {str(checker.relative_to(ROOT)):sha(checker),str(report_path.relative_to(ROOT)):sha(report_path)}


def runtime_proof(args):
    if args.variant=='dense_materialized':return dict(status='not_applicable_to_ordinary_dense'),{}
    require(args.runtime_proof is not None,'Metal needs explicit root-accepted random/QA2/full34 runtime proof')
    proof_path=path(args.runtime_proof);proof=read(proof_path)
    require(proof.get('status')=='accepted_runtime_parity' and proof.get('reader_variant')==args.variant,'Root runtime acceptance schema/variant differs')
    core=[VARIANTS[args.variant],'scripts/no_distillation_chunked_reader.py','scripts/no_distillation_batched_reader.py']
    require(proof.get('core_source_sha256')=={p:sha(path(p)) for p in core},'Accepted core source code differs')
    pins={str(proof_path.relative_to(ROOT)):sha(proof_path)};stage_inputs={};stage_pins={};accepted_checkpoint=None
    for label,count in [('random',9 if args.variant=='packed_metal_t1' else 10),('qa_two',2),('qa_all',34)]:
        folder=path(proof[label+'_directory']);require(not (folder/'FAILED.json').exists(),'A prior parity stage failed')
        identity=read(folder/'identity.json');summary=read(folder/'summary.json');mode=label.replace('_','-')
        require(summary['status']=='complete' and summary['mode']==identity['mode']==mode,'Prior parity stage incomplete/wrong mode')
        require(all(identity['source_sha256'].get(p)==proof['core_source_sha256'][p] for p in core),'Runtime stage core changed')
        for name,digest in identity['source_sha256'].items():require(sha(path(name))==digest,'Runtime source/harness changed')
        values=read(folder/('random-records.json' if label=='random' else 'records.json'));result=summary['result']
        require(result['cases']==len(values)==count and values==result['records'],'Runtime proof raw coverage differs')
        if label=='random':
            require(result['all_close'] is True and result['inputs_unchanged'] is True,'Random numerical/input gate failed')
            require([r['case'] for r in values]==list(range(count)),'Random case IDs missing/duplicate')
            stats=result['reader_stats'];require(stats['metal_calls']==(8 if count==9 else 10),'Random shader coverage differs')
            if count==10:require(stats.get('pack_fallback_calls',0)==0 and stats.get('multi_token_metal_calls',0)>=6,'Direct random fullT/zeroPack proof absent')
            else:require(stats.get('fallback_layout',0)==1,'Packed random expected fallback proof absent')
        else:
            require(result['all_raw_tokens_and_scores_exact'] is True and result['frozen_models_unchanged'] is True and result['checkpoint_unchanged'] is True,'QA runtime parity/frozen proof failed')
            require(len({r['example_id'] for r in values})==count,'Duplicate QA gate cases')
            if label=='qa_two':require({r['example_id'] for r in values}=={'oeytdtwu-q4','zxguquid-q4'},'Wrong QA2 cases')
            require(accepted_checkpoint is None or accepted_checkpoint==result['checkpoint_sha256'],'Prior QA2/full34 used different checkpoints')
            accepted_checkpoint=result['checkpoint_sha256']
            qid=read(folder/'qa-input-identity.json');cp=path(qid['checkpoint']);require(sha(cp)==qid['checkpoint_sha256']==accepted_checkpoint,'Proof checkpoint bytes changed')
            phase=cp.parent/('evaluate-validation-'+identity['checkpoint'])
            for v in values:
                saved=read(phase/(v['example_id']+'.json'));tokens=v['candidate_token_ids']
                require(tokens==v['reference_token_ids']==saved['token_ids'] and v['candidate_prediction']==v['reference_prediction']==saved['prediction'] and v['exact_tokens'] is True,'Prior QA/primary exact token/text gate failed')
                require(v['candidate_score']==v['reference_score']==score(saved['prediction'],saved['answers'])=={k:saved[k] for k in ('em','f1')},'Prior QA score gate failed')
                require(v['metal_calls_during_free_generation']==28*(len(tokens)-(1 if args.variant=='packed_metal_t1' else 0)),'Prior QA shader coverage vacuous')
                if args.variant=='direct_metal_all_t':require(v['multi_token_metal_calls_during_free_generation']==28 and v['reader_stats'].get('pack_fallback_calls',0)==0 and v['memory'].get('fallback_packed_cache_logical_bytes')==0,'Prior direct QA fullT/zeroPack failed')
                if label=='qa_two':
                    g=v['gold_replay'];require(g['argmax_equal'] is True and g['tokens']>0 and 0<=g['max_abs_logit_error']<=2e-3 and 0<=g['relative_L2']<=2e-5,'QA2 gold/logit gate failed')
            frozen=read(folder/'frozen-verification.json');require(frozen['frozen_models_before']==frozen['frozen_models_after']==MODELS and frozen['adapter_parameters_before']==frozen['adapter_parameters_after'],'Prior full frozen model/adapter gate failed')
            require(all(frozen[k] is True for k in ('adapter_buffers_unchanged','checkpoint_unchanged','training_code_unchanged','zero_optimizer_updates','global_reader_restored')),'Prior frozen verification incomplete')
        stage_inputs[label]=dict(directory=str(folder.relative_to(ROOT)),cases=count)
        for f in folder.glob('*.json'):stage_pins[str(f.relative_to(ROOT))]=sha(f)
    # Root acceptance must point to an actual independent CPU checker's saved
    # output, not just the producer's aggregate flags or a manual accepted flag.
    acceptance=proof['independent_acceptance'];pins.update(independent_proof(acceptance,accepted_checkpoint,stage_pins,proof['core_source_sha256']));pins.update(stage_pins)
    return dict(status='accepted_checked',stages=stage_inputs,accepted_checkpoint_sha256=accepted_checkpoint,
                independent_acceptance=acceptance,same_core_code=True,selected_checkpoint_is_additionally_verified_by_fresh_full34_free_phase=True),pins


def validate_reader_counts(variant,stats,calls,output_tokens,suffix_tokens,layers=28,pack_calls=0,memory=None):
    memory=memory or {};wanted=layers*output_tokens
    require(calls.get('all',0)==wanted,'Reader invocation coverage differs')
    multi=layers*int(suffix_tokens>1);single=wanted-multi
    require(calls.get('multi',0)==multi and calls.get('single',0)==single,'Reader first-question/decode T coverage differs')
    if variant=='packed_metal_t1':
        require(stats.get('metal_calls',0)==single and sum(v for k,v in stats.items() if k.startswith('fallback_'))==multi and stats.get('fallback_query_shape',0)==multi,'Packed T1 shader/fallback coverage differs')
        require(pack_calls>=layers,'Packed path lacks explicit actual prepack')
    elif variant=='direct_metal_all_t':
        require(stats.get('metal_calls',0)==wanted and stats.get('multi_token_metal_calls',0)==multi and not any(v for k,v in stats.items() if k.startswith('fallback_')) and stats.get('pack_fallback_calls',0)==0,'Direct fullT/zero-fallback coverage differs')
        require(pack_calls==0 and memory.get('fallback_packed_cache_logical_bytes',0)==0 and memory.get('source_or_query_contiguous_copy_bytes',0)==0,'Direct path packed/copied source/query')
    require(stats.get('shader_compiles',0)==0,'Shader compilation leaked into steady case')


def cost_fields(prep,first,generation,outputs,source):
    require(outputs>=1 and 0<=first<=generation and prep>=0 and (source is None or source>=0),'Invalid measured time/count')
    return dict(query_first_token_seconds=first,generation_seconds=generation,decode_transitions=outputs-1,
        decode_transition_seconds=(generation-first)/(outputs-1) if outputs>1 else None,
        preparation_seconds=prep,source_A_prefill_seconds=source,
        answer_seconds_from_existing_A_cache=prep+generation,end_to_end_seconds_including_A_prefill=(source or 0)+prep+generation)


def preparation_fields(compile_seconds,packing_seconds,materialization_seconds,native_B_prefill_seconds):
    values=(compile_seconds,packing_seconds,materialization_seconds,native_B_prefill_seconds)
    require(all(isinstance(v,(int,float)) and math.isfinite(v) and v>=0 for v in values),'Invalid preparation component')
    return dict(compile_seconds=compile_seconds,packing_seconds=packing_seconds,
        materialization_seconds=materialization_seconds,native_B_prefill_seconds=native_B_prefill_seconds,
        preparation_seconds=sum(values))


def memory_fields(source_bytes,deployment_bytes,union_bytes,routing_bytes,packed_bytes,tail_bytes,workspace):
    require(0<=source_bytes<=union_bytes and 0<=deployment_bytes<=union_bytes and union_bytes<=source_bytes+deployment_bytes,'Unique prefix storage union inconsistent')
    require(all(x>=0 for x in (routing_bytes,packed_bytes,tail_bytes,workspace)),'Negative storage count')
    return dict(original_A_prefix_bytes=source_bytes,deployment_unique_prefix_bytes=deployment_bytes,
        union_prefix_bytes_if_A_retained=union_bytes,incremental_prefix_bytes_if_A_retained=union_bytes-source_bytes,
        routing_metadata_unique_bytes=routing_bytes,actual_packed_cache_unique_bytes=packed_bytes,
        logical_native_tail_bytes=tail_bytes,total_deployable_cache_bytes=deployment_bytes+tail_bytes,
        total_cache_bytes_if_A_retained=union_bytes+tail_bytes,reader_persistent_scratch_bytes_separate=workspace,
        allocator_peak_bytes=None,scope='Unique retained prefix storage plus logical native tail; scratch separate, no allocator/transient peak, model/adapter weights excluded')


def check_free(row,prediction,tokens,saved):
    require(bool(tokens) and tokens==saved['token_ids'] and prediction==saved['prediction'],'Fresh free generation differs from saved primary/control: '+row['example_id'])
    measured=score(prediction,row['answers'])
    require(all(math.isclose(measured[k],saved[k],abs_tol=1e-12) for k in measured),'Fresh free rescore differs: '+row['example_id'])
    return dict(**measured,gold_eos_151645=tokens[-1]==151645,valid_termination=tokens[-1] in STOPS,
        cap_stop=tokens[-1] not in STOPS and len(tokens)==64)


def check_tail(trace,prefix,suffix,outputs):
    wanted=list(range(prefix+suffix,prefix+suffix+outputs))
    require(trace==wanted,'Actual native cache positions differ from supplied suffix/output count')
    return dict(actual_cache_sequence_lengths=trace,actual_final_cache_sequence_length=trace[-1],
        transferred_prefix_tokens=prefix,consumed_suffix_and_output_tokens=suffix+outputs-1,
        selected_final_token_is_not_consumed=True)


def execute(args,p,prior,proof):
    # All framework/model/PT imports are after caller's PID/log/idle lock gate.
    from run_no_distillation_comparison import (make_module,freeze,prefill,parameter_hash,
        generate_lazy,native_generate,synchronize,torch,AutoModelForCausalLM,AutoTokenizer)
    from autoresearch_fixed_replay import replay_native,replay_bridge,modelled_amortization
    from autoresearch_benchmark import storage_map,dense_checkpoint_state
    import cis6200_llm_research.handoff.architecture_routed_lazy as implementation
    out=p['output'];started=time.perf_counter();torch.set_num_threads(2);torch.manual_seed(p['config']['seed'])
    def event(stage,**values):
        row=dict(utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),stage=stage,**values)
        with (out/'events.jsonl').open('a') as f:f.write(json.dumps(row,allow_nan=False)+'\n')
        print(json.dumps(row),flush=True)
    identity=dict(schema='reader-deployment-gold-replay-v1',variant=args.variant,arm=p['arm'],tag=args.tag,
        config=p['config'],config_path=str(p['config_path'].relative_to(ROOT)),checkpoint=args.checkpoint,
        checkpoint_path=str(p['checkpoint'].relative_to(ROOT)),checkpoint_sha256=p['checkpoint_sha256'],step=p['step'],
        training_identity_sha256=sha(p['campaign']/'identity.json'),source_sha256=p['pins'],prior_execution=prior,
        prior_runtime_acceptance=proof,selected_examples=[r['example_id'] for r in p['selected']],
        selected_cohort_sha256=stable(p['selected']),questions=34,documents=8,repetitions=2,
        timing_mode='gold-replay',max_new_tokens=64,generation_eos_token_ids=sorted(STOPS),gold_eos_token_id=151645,
        condition_order='Adapter/native alternates by (case_index+repetition)%2; native has no A prefill',
        startup_scope='Model loading and explicit shader library compilation outside steady timings; fresh full34 free phase warms kernels before any timed replay',
        timing_scope='Synchronized serial single-request MPS; frozen helpers include argmax host synchronization; lightweight actual-cache trace instrumentation in both paths; no throughput/optimal GPU claim',
        memory_scope='Unique retained prefix storage; scratch separately; per-call metadata/output and native mount clones transient; no allocator peak or complete model FLOPs')
    write(out/'identity.json',identity);identity_hash=stable(identity);event('guarded_execution_started',identity_sha256=identity_hash)
    models=[];inner=None;adapter=None;original=implementation.lazy_affine_attention;restored=False
    def timed(fn):
        synchronize('mps');t=time.perf_counter();value=fn();synchronize('mps');return value,time.perf_counter()-t
    def buffer_hash(module):
        h=hashlib.sha256()
        for name,value in module.named_buffers():h.update(name.encode());h.update(value.detach().cpu().contiguous().numpy().tobytes())
        return h.hexdigest()
    try:
        load_start=time.perf_counter()
        models=[freeze(AutoModelForCausalLM.from_pretrained(MODEL_ROOT/role,local_files_only=True,
            trust_remote_code=False,dtype=torch.float32,attn_implementation='sdpa').to('mps')) for role in ('source','target')]
        a,b=models;tok=AutoTokenizer.from_pretrained(MODEL_ROOT/'target',local_files_only=True,trust_remote_code=False)
        source_tok=AutoTokenizer.from_pretrained(MODEL_ROOT/'source',local_files_only=True,trust_remote_code=False)
        require(source_tok.get_vocab()==tok.get_vocab() and source_tok.chat_template==tok.chat_template,'Model tokenizer alignment differs')
        require(tok.eos_token_id==151645 and set(b.generation_config.eos_token_id)==STOPS,'Tokenizer/model EOS metadata differs')
        require((b.config.num_hidden_layers,b.config.num_attention_heads,b.config.num_key_value_heads,b.config.head_dim)==(28,16,8,128),'Unsupported deployed geometry')
        saved=torch.load(p['checkpoint'],map_location='cpu',weights_only=True)
        require(saved['identity']==read(p['campaign']/'identity.json') and saved['step']==p['step'],'Loaded checkpoint identity/actual selected step differs')
        adapter=make_module('dense_mse' if args.variant=='dense_materialized' else 'routed_lazy_mse',a.config,b.config)
        adapter.load_state_dict(dense_checkpoint_state(saved['state']) if args.variant=='dense_materialized' else saved['state'])
        adapter=adapter.to('mps').eval().requires_grad_(False);del saved
        require(all(not x.training and not any(q.requires_grad for q in x.parameters()) for x in [a,b,adapter]),'Frozen inference-only execution required')
        synchronize('mps');load_seconds=time.perf_counter()-load_start
        shader_seconds=0.;calls=Counter();pack_calls=0
        if args.variant!='dense_materialized':
            if args.variant=='packed_metal_t1':
                import metal_t1_lazy_reader as kernel
                inner=kernel.MetalT1LazyAttention()
            else:
                import metal_direct_lazy_reader as kernel
                inner=kernel.MetalDirectLazyAttention()
            inner.library,shader_seconds=timed(lambda:torch.mps.compile_shader(kernel.METAL_SOURCE))
            original_pack=inner.reference.pack
            def counted_pack(*pos,**kw):
                nonlocal pack_calls
                pack_calls+=1
                require(args.variant!='direct_metal_all_t','Direct benchmark attempted hidden prefix packing')
                return original_pack(*pos,**kw)
            inner.reference.pack=counted_pack
            def dispatch(*pos,**kw):
                q=pos[0] if pos else kw['q'];calls['all']+=1;calls['single' if q.shape[-2]==1 else 'multi']+=1
                return inner(*pos,**kw)
            implementation.lazy_affine_attention=dispatch
        before=dict(source=parameter_hash(a),target=parameter_hash(b),adapter=parameter_hash(adapter),adapter_buffers=buffer_hash(adapter))
        require([before['source'],before['target']]==MODELS,'Loaded frozen models differ')
        write(out/'environment.json',dict(torch=torch.__version__,device=str(b.device),dtype=str(b.dtype),
            frozen_before=before,model_and_adapter_loading_seconds=load_seconds,cold_shader_library_compile_seconds=shader_seconds,
            adapter_parameter_bytes=sum(x.numel()*x.element_size() for x in adapter.parameters()),
            adapter_buffer_bytes=sum(x.numel()*x.element_size() for x in adapter.buffers()),
            total_model_FLOPs=None,allocator_peak_bytes=None,cold_compile_charged_in_each_request=False))
        def clear_reader():
            nonlocal pack_calls
            calls.clear();pack_calls=0
            if inner is not None:inner.clear();inner.reset_stats()
        class TracedBridge:
            def __init__(self):self.trace=[];self.layer_tail_shapes=[]
            def continue_logits(self,model,ids,state,last_only=False):
                logits,following=adapter.continue_logits(model,ids,state,last_only=last_only)
                self.trace.append(following.prefix_length+following.tail_length)
                shapes=[list(k.shape) for k,v in following.native_tail]
                require(len(shapes)==28 and all(s[-2]==following.tail_length for s in shapes),'Lazy native tail layer lengths differ')
                self.layer_tail_shapes=shapes
                return logits,following
        def native_run(row,cache,forced):
            trace=[]
            def hook(module,inputs,output):
                past=getattr(output,'past_key_values',None)
                require(past is not None,'Native forward did not return actual cache')
                trace.append(int(past.get_seq_length()))
            handle=b.register_forward_hook(hook)
            try:return (replay_native(b,tok,row['suffix_ids'],cache,row['gold_ids']) if forced else native_generate(b,tok,row['suffix_ids'],cache,64)),trace
            finally:handle.remove()
        def packed_cache():return [v[0] for v in inner.reference.cache.values()] if inner is not None else []
        def run_case(row,candidate,forced):
            clear_reader();gc.collect();source=None;state=None;mapped=None;routes=();packed=();source_seconds=None
            compile_seconds=packing_seconds=materialization_seconds=native_B_prefill_seconds=0.
            def measure(fn):return timed(fn) if forced else (fn(),0.)
            if candidate:
                source,source_seconds=measure(lambda:prefill(a,row['prefix_ids']))
                if inner is not None:
                    state,compile_seconds=measure(lambda:adapter.compile(source,a,b,row['prefix_ids']))
                    require(state.tail_length==0 and not any(k.numel() or v.numel() for k,v in state.native_tail),'Compiled lazy state has native history')
                    if args.variant=='packed_metal_t1':
                        def prepack():
                            for layer in range(adapter.target_layers):
                                sk,sv=state.source_cache[int(adapter.source_layer_ids[layer])]
                                inner.reference.pack(sk,sv,state.routes[layer],adapter.expert_source_heads[layer],None)
                        _,packing_seconds=measure(prepack)
                    else:require(not inner.reference.cache,'Direct preparation unexpectedly packed prefix')
                    tracer=TracedBridge()
                    generated=(replay_bridge(tracer,b,tok,row['suffix_ids'],state,row['gold_ids']) if forced else generate_lazy(tracer,b,tok,row['suffix_ids'],state,64))
                    trace=tracer.trace;routes=state.routes;packed=packed_cache();deployment=(state.source_cache,routes,packed)
                    require(state.tail_length==0,'Generator mutated shared empty lazy prefix state')
                else:
                    mapped,materialization_seconds=measure(lambda:adapter(source));generated,trace=native_run(row,mapped,forced);deployment=mapped
            else:
                mapped,native_B_prefill_seconds=measure(lambda:prefill(b,row['prefix_ids']));generated,trace=native_run(row,mapped,forced);deployment=mapped
            prediction,tokens,observed,timing=generated;tokens=list(tokens)
            tail=check_tail(trace,len(row['prefix_ids']),len(row['suffix_ids']),len(tokens))
            if forced:require(tokens==row['gold_ids'] and observed==timing['observed_argmax_ids'] and len(observed)==len(tokens),'Replay supplied/observed token metadata differs')
            memory_raw=inner.memory_accounting() if candidate and inner is not None else {}
            stats=dict(inner.stats) if candidate and inner is not None else {}
            if candidate and inner is not None:validate_reader_counts(args.variant,stats,calls,len(tokens),len(row['suffix_ids']),pack_calls=pack_calls,memory=memory_raw)
            source_stores=storage_map(source);deployment_stores=storage_map(deployment)
            tail_bytes=2*28*8*128*4*tail['consumed_suffix_and_output_tokens']
            memory=memory_fields(sum(source_stores.values()),sum(deployment_stores.values()),sum((source_stores|deployment_stores).values()),
                sum(storage_map(routes).values()),sum(storage_map(packed).values()),tail_bytes,memory_raw.get('additional_persistent_workspace_bytes',0))
            prep=preparation_fields(compile_seconds,packing_seconds,materialization_seconds,native_B_prefill_seconds);preparation=prep['preparation_seconds']
            result=dict(example_id=row['example_id'],document_id=row['document_id'],length_variant=row['length_variant'],
                method=args.variant if candidate else 'native_B_full_reread',token_ids=tokens,prediction=None if forced else prediction,
                forced_token_ids=tokens if forced else None,replay_observed_argmax_ids=list(observed) if forced else None,
                reference_replay_text=prediction if forced else None,em=None,f1=None,terminated_with_eos=None if forced else tokens[-1] in STOPS,
                gold_eos_151645=None if forced else tokens[-1]==151645,cap_stop=None if forced else tokens[-1] not in STOPS and len(tokens)==64,
                generation_eos_token_ids=sorted(STOPS),gold_eos_token_id=151645,
                timing_mode='gold-replay' if forced else 'untimed-free-parity',output_tokens=len(tokens),suffix_tokens=len(row['suffix_ids']),
                prefix_tokens=len(row['prefix_ids']),actual_tail=tail,**prep,memory=memory,reader_memory_accounting=memory_raw,
                reader_stats=stats,reader_calls=dict(calls) if candidate and inner is not None else {},actual_reference_pack_calls=pack_calls if candidate and inner is not None else 0,
                source_A_is_required_at_deployment=candidate and inner is not None,native_generation_mount_clones_prefix=not(candidate and inner is not None),
                native_B_total_excludes_unneeded_A=not candidate,
                quality_scope='Supplied gold replay; observed argmax is not answer accuracy or learned stopping' if forced else 'Fresh full-token/text match against frozen saved primary/control')
            if forced:
                result.update(cost_fields(preparation,timing['query_first_token_seconds'],timing['generation_seconds'],len(tokens),source_seconds))
                result['modelled_amortization']=modelled_amortization(preparation,timing['generation_seconds'],source_seconds,[1,2,4,8,16])
            else:
                result.update(check_free(row,prediction,tokens,p['primary'][row['example_id']] if candidate else p['native'][row['example_id']]))
                # All phase costs are discarded: this phase is acceptance/warmup, never benchmark latency.
                for name in prep:result[name]=None
            clear_reader()
            return result
        free=[];free_start=time.perf_counter()
        with torch.no_grad():
            for index,row in enumerate(p['selected']):
                pair=[run_case(row,candidate,False) for candidate in ([True,False] if index%2==0 else [False,True])]
                write(out/'free-parity'/f'{index:03d}.json',dict(identity_sha256=identity_hash,conditions=pair))
                free.extend(pair);event('free_parity_case_complete',example_id=row['example_id'],questions=index+1,total=34)
            ids=identity['selected_examples']
            for method in (args.variant,'native_B_full_reread'):validate_coverage([r for r in free if r['method']==method],ids)
            free_after=dict(source=parameter_hash(a),target=parameter_hash(b),adapter=parameter_hash(adapter),adapter_buffers=buffer_hash(adapter))
            require(free_after==before,'Models/adapter changed during untimed parity')
            require(all(sha(path(name))==digest for name,digest in p['pins'].items()) and sha(p['checkpoint'])==p['checkpoint_sha256'],'Pinned inputs changed during free parity')
            write(out/'FREE-PARITY-COMPLETE.json',dict(status='complete',questions=34,conditions=68,all_tokens_text_scores_exact=True,
                selected_checkpoint_sha256=p['checkpoint_sha256'],step=p['step'],frozen_before=before,frozen_after=free_after,
                elapsed_warmup_seconds=time.perf_counter()-free_start,timing_has_not_started=True))
            event('all_free_primary_and_native_parity_complete_before_timing',questions=34,conditions=68)
            measured=[]
            for index,row in enumerate(p['selected']):
                for rep in range(2):
                    order=[True,False] if (index+rep)%2==0 else [False,True]
                    pair=[dict(run_case(row,candidate,True),repetition=rep,execution_order=order.index(candidate)) for candidate in order]
                    write(out/'records'/f'{index:03d}-{rep}.json',dict(identity_sha256=identity_hash,conditions=pair))
                    measured.extend(pair);event('gold_replay_case_complete',example_id=row['example_id'],repetition=rep,conditions=len(measured),total=136)
        for method in (args.variant,'native_B_full_reread'):
            values=[r for r in measured if r['method']==method];validate_coverage(values,ids,2)
            for key in ids:
                pair=[r for r in values if r['example_id']==key]
                require(pair[0]['token_ids']==pair[1]['token_ids'] and pair[0]['replay_observed_argmax_ids']==pair[1]['replay_observed_argmax_ids'],'Matched replay repetitions are not deterministic')
        after=dict(source=parameter_hash(a),target=parameter_hash(b),adapter=parameter_hash(adapter),adapter_buffers=buffer_hash(adapter))
        require(after==before,'Frozen weights/buffers changed during timing')
        require(all(sha(path(name))==digest for name,digest in p['pins'].items()) and sha(p['checkpoint'])==p['checkpoint_sha256'],'Pinned inputs changed during timing')
        implementation.lazy_affine_attention=original;restored=True
        frozen=dict(status='complete',before=before,after=after,models_adapter_and_buffers_unchanged=True,checkpoint_unchanged=True,
            pinned_sources_unchanged=True,zero_optimizer_updates=True,global_reader_restored=implementation.lazy_affine_attention is original)
        write(out/'frozen-verification.json',frozen)
        aggregate=[]
        for method in (args.variant,'native_B_full_reread'):
            values=[r for r in measured if r['method']==method]
            fields=('source_A_prefill_seconds','preparation_seconds','query_first_token_seconds','decode_transition_seconds','generation_seconds','answer_seconds_from_existing_A_cache','end_to_end_seconds_including_A_prefill')
            by_case=[{name:(statistics.mean([r[name] for r in values if r['example_id']==key and r[name] is not None]) if any(r['example_id']==key and r[name] is not None for r in values) else None) for name in fields} for key in ids]
            aggregate.append(dict(method=method,questions=34,documents=8,repetitions_per_question=2,
                question_mean_after_within_case_repetition_mean={name:statistics.mean([v[name] for v in by_case if v[name] is not None]) if any(v[name] is not None for v in by_case) else None for name in fields},
                inference='Descriptive question means; repetitions are not independent. Paired document uncertainty belongs in independent CPU synthesis.'))
        write(out/'summary.json',dict(status='complete',identity_sha256=identity_hash,count=136,questions=34,documents=8,repetitions=2,
            timing_mode='gold-replay',step=p['step'],free_parity_conditions=68,results=aggregate,verification=frozen,
            startup_library_compile_seconds=shader_seconds,total_elapsed_seconds=time.perf_counter()-started,
            total_model_FLOPs=None,allocator_peak_bytes=None,limitations=['Single machine, serial jobs and local native B reference; system load may differ across jobs.',
                'Fixed tokens/lengths measure replay cost, not answer quality, learned stopping or long-generation throughput.',
                'Model loading/library compilation and full34 free warmup excluded from steady request timings and separately recorded.',
                'Dense native mount clones prefix; packed reader retains actual packed cache; direct reader performs no prefix packing or source/query contiguous clone.',
                'Workspace allocation occurs inside the case; no allocator/transient peak or optimal GPU implementation claim.',
                'Amortization is a linear model of repeated same-sized questions, not measured multi-question serving.']))
        event('complete',count=136,questions=34,documents=8)
    finally:
        implementation.lazy_affine_attention=original
        if inner is not None:inner.clear()
        if not restored:event('stopped_before_complete',global_reader_restored=implementation.lazy_affine_attention is original)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--variant',choices=VARIANTS,required=True);parser.add_argument('--config',required=True)
    parser.add_argument('--tag',required=True);parser.add_argument('--checkpoint',choices=['best','final'],required=True)
    parser.add_argument('--run-tag',required=True);parser.add_argument('--runtime-proof')
    parser.add_argument('--prior-pid',type=int,action='append',default=[]);parser.add_argument('--prior-log',action='append',default=[]);parser.add_argument('--prior-terminal',action='append',default=[])
    parser.add_argument('--execute',action='store_true');args=parser.parse_args()
    require(re.fullmatch(r'[A-Za-z0-9_-]+',args.run_tag) is not None,'Simple fresh run tag required')
    if not args.execute:
        prepared=prepare(args)
        print(json.dumps(dict(status='prepared_not_executed',variant=args.variant,selected_step=prepared['step'],questions=34,documents=8,
            output=str(prepared['output'].relative_to(ROOT)),torch_imported='torch' in sys.modules,
            requires='Explicit execution, actual predecessor PID absence/terminal summaries or logs, idle compute lock, accepted runtime proof for Metal, fresh full34 free primary+native parity before any gold timing')))
        return
    lock,prior=prior_gate(args)  # Before framework imports, checkpoint hashes or writes.
    output=None
    try:
        prepared=prepare(args);proof,proof_pins=runtime_proof(args);prepared['pins'].update(proof_pins)
        prepared['checkpoint_sha256']=sha(prepared['checkpoint']);output=prepared['output']
        output.mkdir(parents=True,exist_ok=False)
        execute(args,prepared,prior,proof)  # Runtime dependencies imported only here.
    except BaseException as exc:
        if output is not None and output.exists() and not (output/'FAILED.json').exists():write(output/'FAILED.json',dict(status='failed_no_retry',error=repr(exc),timing_interpretation_permitted=False))
        raise
    finally:lock.close()


if __name__=='__main__':main()
