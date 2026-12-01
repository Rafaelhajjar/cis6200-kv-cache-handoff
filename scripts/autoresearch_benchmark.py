"""Separate deployment timing for trained lazy and materialized dense readers.

Never trains, tunes, or accesses the final holdout. Model loading requires the
shared compute lock. Two synchronized generation repetitions are saved with
individual output lengths; unequal output lengths are not a kernel speedup.
"""
import argparse
import fcntl
import gc
import hashlib
import json
import math
from pathlib import Path
import shutil
import statistics
import time

from run_no_distillation_comparison import (
    ROOT, BASE, make_module, sha, atomic_json, freeze, prefill, parameter_hash,
    generate_lazy, native_generate, synchronize, torch, AutoModelForCausalLM,
    AutoTokenizer,
)
from no_distillation_chunked_reader import ChunkedLazyAttention
from autoresearch_fixed_replay import replay_native,replay_bridge,parse_question_counts,modelled_amortization
from cis6200_llm_research.handoff.data import score


def select_rows(rows, split, max_documents):
    """Keep every question/length of selected documents; never select holdout."""
    if split not in ('validation', 'diagnostic'):
        raise ValueError('Deployment benchmarking is restricted to development splits')
    selected = [r for r in rows if r['split'] == split and r.get('answerable', True)]
    docs = sorted({r['document_id'] for r in selected})
    if max_documents < 0:
        raise ValueError('max_documents must be >=0 (zero means all)')
    if max_documents:
        docs = docs[:max_documents]
    docs = set(docs)
    result = [r for r in selected if r['document_id'] in docs]
    if not result:
        raise ValueError('No benchmark examples selected')
    if len({r['example_id'] for r in result}) != len(result):
        raise ValueError('Duplicate benchmark example IDs')
    return result


def dense_checkpoint_state(state):
    """Only wrapper mapper.* parameters are valid in trained dense states."""
    if not state or any(not name.startswith('mapper.') for name in state):
        raise ValueError('Expected DenseQABridge mapper.* checkpoint parameters')
    return {name[len('mapper.'):]: value for name, value in state.items()}


def tensors_in(tree):
    if isinstance(tree, torch.Tensor):
        yield tree
    elif isinstance(tree, dict):
        for value in tree.values():
            yield from tensors_in(value)
    elif isinstance(tree, (tuple, list)):
        for value in tree:
            yield from tensors_in(value)


def storage_map(tree):
    """Count actual tensor storage once even if source cache views repeat."""
    result = {}
    for tensor in tensors_in(tree):
        storage = tensor.untyped_storage()
        size = storage.nbytes()
        if size:
            result[(str(tensor.device), storage.data_ptr(), size)] = size
    return result


def retained_account(source, deployment, layers, heads, dim, scalar_bytes,
                     suffix_tokens, generated_tokens):
    source_stores, deployment_stores = storage_map(source), storage_map(deployment)
    union = source_stores | deployment_stores
    # The generated final token (EOS or cap) is selected but not fed into B.
    consumed = suffix_tokens + max(0, generated_tokens-1)
    tail = 2 * layers * heads * dim * scalar_bytes * consumed
    return dict(source_A_prefix_bytes=sum(source_stores.values()),
        deployment_prefix_storage_bytes=sum(deployment_stores.values()),
        deployment_incremental_prefix_bytes=sum(v for k,v in deployment_stores.items() if k not in source_stores),
        total_prefix_bytes_if_A_retained=sum(union.values()),
        logical_B_native_tail_bytes_after_generation=tail,
        total_logical_cache_bytes_if_A_retained=sum(union.values())+tail,
        deployable_logical_cache_bytes_if_A_released=sum(deployment_stores.values())+tail,
        bytes_scope='Unique tensor-storage bytes, not allocator peak; native B tail computed from consumed token count')


def generation_eos_ids(model):
    value=model.generation_config.eos_token_id
    ids=value if isinstance(value,(list,tuple)) else [value]
    if not ids or any(type(x) is not int or x<0 for x in ids):
        raise ValueError('Generation EOS configuration must contain token IDs')
    return sorted(set(ids))


def generation_metrics(tokens, timing):
    transitions = max(0, len(tokens)-1)
    generation = timing['generation_seconds']
    first = timing['query_first_token_seconds']
    result=dict(generated_tokens=len(tokens), decode_transitions=transitions,
        query_first_token_seconds=first, generation_seconds=generation,
        decode_transition_seconds=(generation-first)/transitions if transitions else None)
    if timing.get('forced_replay'):
        result.update(replay_observed_argmax_ids=timing['observed_argmax_ids'],
            consumed_suffix_and_forced_tokens=timing['consumed_suffix_and_forced_tokens'])
    return result


def quality_record(prediction,answers,timing_mode):
    return dict(em=None,f1=None) if timing_mode=='gold-replay' else score(prediction,answers)


def validate_record(record, identity_hash, row, repetition, expected_methods,expected_question_counts=None,expected_timing_mode="free"):
    """Reject truncated, empty, misrouted or schema-incomplete resume records."""
    if not isinstance(record,dict) or record.get('identity_sha256')!=identity_hash:
        raise ValueError('Benchmark record identity mismatch')
    conditions=record.get('conditions')
    if not isinstance(conditions,list) or len(conditions)!=len(expected_methods):
        raise ValueError('Benchmark record must contain every expected condition')
    if {c.get('method') for c in conditions if isinstance(c,dict)}!=set(expected_methods):
        raise ValueError('Benchmark record methods differ from expected conditions')
    def finite(value):
        return type(value) in (int,float) and math.isfinite(value) and value>=0
    for condition in conditions:
        for name,expected in [('example_id',row['example_id']),('document_id',row['document_id']),
                              ('length_variant',row['length_variant']),('repetition',repetition)]:
            if condition.get(name)!=expected:
                raise ValueError('Benchmark record expected '+name+' mismatch')
        tokens=condition.get('token_ids')
        if not isinstance(tokens,list) or not tokens or any(type(t) is not int or t<0 for t in tokens):
            raise ValueError('Benchmark record needs nonempty generated token IDs')
        eos=condition.get('generation_eos_token_ids')
        if not isinstance(eos,list) or not eos or any(type(x) is not int or x<0 for x in eos):
            raise ValueError('Benchmark generation EOS metadata missing')
        if condition.get('timing_mode','free')!=expected_timing_mode:
            raise ValueError('Benchmark timing mode differs from identity')
        replay=expected_timing_mode=='gold-replay'
        if replay:
            if tokens!=row.get('gold_ids') or condition.get('forced_token_ids')!=tokens:
                raise ValueError('Benchmark fixed replay must use exact case gold tokens')
            if condition.get('terminated_with_eos') is not None or condition.get('prediction') is not None:
                raise ValueError('Fixed replay must not claim generation or stopping success')
        elif type(condition.get('terminated_with_eos')) is not bool or condition['terminated_with_eos']!=(tokens[-1] in eos):
            raise ValueError('Benchmark termination flag differs from full generation EOS set')
        if type(condition.get('gold_eos_token_id')) is not int:
            raise ValueError('Benchmark gold EOS metadata missing')
        if (not replay and not isinstance(condition.get('prediction'),str)) or condition.get('generated_tokens')!=len(tokens):
            raise ValueError('Benchmark prediction/token count schema mismatch')
        transitions=max(0,len(tokens)-1)
        if condition.get('decode_transitions')!=transitions:
            raise ValueError('Benchmark decode-transition count mismatch')
        required=['compile_seconds','packing_seconds','materialization_seconds','preparation_seconds',
                  'query_first_token_seconds','generation_seconds','answer_seconds_from_existing_A_cache',
                  'end_to_end_seconds_including_A_prefill']
        if any(not finite(condition.get(name)) for name in required):
            raise ValueError('Benchmark record missing finite timing metrics')
        if condition['generation_seconds']+1e-9<condition['query_first_token_seconds']:
            raise ValueError('Benchmark generation time precedes first-token time')
        if (transitions and not finite(condition.get('decode_transition_seconds'))) or (
                not transitions and condition.get('decode_transition_seconds') is not None):
            raise ValueError('Benchmark record invalid transition latency')
        source_time=condition.get('source_A_prefill_seconds')
        if condition['method']=='native_B_full_reread':
            if source_time is not None:
                raise ValueError('Native B must not charge A prefill')
        elif not finite(source_time):
            raise ValueError('Transfer benchmark missing A prefill timing')
        memory=condition.get('memory')
        required_bytes=['source_A_prefix_bytes','deployment_prefix_storage_bytes',
            'deployment_incremental_prefix_bytes','total_prefix_bytes_if_A_retained',
            'logical_B_native_tail_bytes_after_generation','total_logical_cache_bytes_if_A_retained',
            'deployable_logical_cache_bytes_if_A_released']
        if not isinstance(memory,dict) or any(type(memory.get(k)) is not int or memory[k]<0 for k in required_bytes):
            raise ValueError('Benchmark record missing retained-cache storage metrics')
        amortized=condition.get('modelled_amortization')
        if not isinstance(amortized,list) or not amortized:
            raise ValueError('Benchmark modelled amortization missing')
        counts=[v.get('questions') for v in amortized if isinstance(v,dict)]
        if len(counts)!=len(amortized) or any(type(n) is not int or n<1 for n in counts) or len(counts)!=len(set(counts)):
            raise ValueError('Benchmark amortization question counts invalid')
        if expected_question_counts is not None and counts!=expected_question_counts:
            raise ValueError('Benchmark amortization question counts differ from identity')
        expected=modelled_amortization(condition['preparation_seconds'],condition['generation_seconds'],source_time,counts)
        for actual,wanted in zip(amortized,expected):
            for field in ('once_only_preparation_seconds','query_decode_seconds_per_question',
                          'total_seconds_from_existing_A_cache','total_seconds_including_source_A_prefill'):
                if not finite(actual.get(field)) or not math.isclose(actual[field],wanted[field],rel_tol=1e-9,abs_tol=1e-9):
                    raise ValueError('Benchmark amortization formula inconsistent')
        if replay:
            if condition.get('em') is not None or condition.get('f1') is not None:
                raise ValueError('Fixed replay cannot report answer accuracy')
            observed=condition.get('replay_observed_argmax_ids')
            if not isinstance(observed,list) or len(observed)!=len(tokens) or any(type(x) is not int for x in observed):
                raise ValueError('Fixed replay response-step metadata incomplete')
            if condition.get('consumed_suffix_and_forced_tokens')!=len(row['suffix_ids'])+len(tokens)-1:
                raise ValueError('Fixed replay tail positions/count differ')
        elif any(not finite(condition.get(k)) or condition[k]>1 for k in ('em','f1')):
            raise ValueError('Benchmark record missing quality metrics')
    return record


def synchronize_time(device, operation):
    synchronize(device)
    started = time.perf_counter()
    value = operation()
    synchronize(device)
    return value, time.perf_counter()-started


def checkpoint_path(folder, selection):
    if selection in ('final', 'best'):
        return folder/(selection+'.pt')
    if selection.isdigit():
        return folder/'checkpoints'/f'step-{int(selection):06d}.pt'
    raise ValueError('Checkpoint must be final, best, or a numerical saved step')


def summary(records):
    groups = {}
    for record in records:
        key = (record['method'], str(record['length_variant']))
        groups.setdefault(key, []).append(record)
    result = []
    fields = ['source_A_prefill_seconds', 'compile_seconds', 'packing_seconds',
              'materialization_seconds', 'preparation_seconds', 'query_first_token_seconds',
              'generation_seconds', 'decode_transition_seconds',
              'answer_seconds_from_existing_A_cache', 'end_to_end_seconds_including_A_prefill']
    for (method,length), rows in sorted(groups.items()):
        timings = {}
        for field in fields:
            values = [r[field] for r in rows if r.get(field) is not None]
            timings[field] = statistics.median(values) if values else None
        per_example = {}
        per_response = {}
        for row in rows:
            per_example.setdefault(row['example_id'],[]).append(row['token_ids'])
            if row.get('timing_mode')=='gold-replay':
                per_response.setdefault(row['example_id'],[]).append(row['replay_observed_argmax_ids'])
        result.append(dict(method=method,length_variant=length,repetitions=len(rows),
            examples=len(per_example), tokens_deterministic=all(all(x==v[0] for x in v) for v in per_example.values()),
            replay_responses_deterministic=(all(all(x==v[0] for x in v) for v in per_response.values()) if per_response else None),
            mean_generated_tokens=sum(r['generated_tokens'] for r in rows)/len(rows),median_seconds=timings))
    return result


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config',required=True)
    parser.add_argument('--arm',required=True,choices=['lazy_mixed','dense_mixed','lazy_natural','dense_natural'])
    parser.add_argument('--tag',default='v1')
    parser.add_argument('--checkpoint',default='final')
    parser.add_argument('--split',choices=['validation','diagnostic'],default='validation')
    parser.add_argument('--max-documents',type=int,default=2,help='Underlying documents; 0 means all selected split')
    parser.add_argument('--max-new-tokens',type=int)
    parser.add_argument('--timing-mode',choices=['free','gold-replay'],default='free')
    parser.add_argument('--amortization-questions',default='1,2,4,8,16')
    parser.add_argument('--skip-native',action='store_true',help='Skip fresh native B timing, marked unavailable')
    parser.add_argument('--skip-parity',action='store_true',help='Skip optional post-timing dense/factorized token parity')
    args = parser.parse_args()
    question_counts=parse_question_counts(args.amortization_questions)
    config_path = Path(args.config).resolve()
    config = json.loads(config_path.read_text())
    manifest = ROOT/config['natural_manifest' if 'natural' in args.arm else 'synthetic_manifest']
    content = manifest.read_text()
    rows = json.loads(content) if content.lstrip().startswith('[') else [json.loads(x) for x in content.splitlines() if x.strip()]
    selected = select_rows(rows,args.split,args.max_documents)
    limit = config['evaluation']['max_new_tokens'] if args.max_new_tokens is None else args.max_new_tokens
    if limit < 1:
        raise ValueError('Positive max_new_tokens required')
    campaign = ROOT/config['root']/'campaigns'/(args.arm+'-'+args.tag)
    chosen_path = checkpoint_path(campaign,args.checkpoint)
    checkpoint_sha = sha(chosen_path)
    initial_identity_path = campaign/'identity.json'
    training_identity = json.loads(initial_identity_path.read_text())
    if training_identity['config'] != config or training_identity['manifest_sha256'] != sha(manifest):
        raise ValueError('Config/data differ from frozen training identity')
    suffix = ('-no-native' if args.skip_native else '') + ('-no-parity' if args.skip_parity else '')
    workload=f't{limit}' if args.timing_mode=='free' else 'gold-replay'
    folder = campaign/f'benchmark-{args.split}-{args.checkpoint}-d{args.max_documents}-{workload}{suffix}'
    folder.mkdir(parents=True,exist_ok=True)
    code = [Path(__file__),ROOT/'scripts/run_no_distillation_comparison.py',
        ROOT/'scripts/no_distillation_chunked_reader.py',ROOT/'scripts/no_distillation_batched_reader.py',
        ROOT/'scripts/autoresearch_dense_reader.py',ROOT/'scripts/autoresearch_fixed_replay.py',
        ROOT/'src/cis6200_llm_research/handoff/models.py',
        ROOT/'src/cis6200_llm_research/handoff/architecture_routed_lazy.py',
        ROOT/'src/cis6200_llm_research/handoff/baselines.py']
    identity = dict(arm=args.arm,tag=args.tag,split=args.split,checkpoint=args.checkpoint,
        checkpoint_sha256=checkpoint_sha,config_sha256=sha(config_path),
        training_identity_sha256=sha(initial_identity_path),manifest_sha256=sha(manifest),
        selected_examples=[r['example_id'] for r in selected],max_new_tokens=limit,
        repetitions=2,timing_mode=args.timing_mode,amortization_questions=question_counts,native_B_included=not args.skip_native,dense_parity_requested=not args.skip_parity,
        code={str(p.relative_to(ROOT)):sha(p) for p in code})
    identity_hash = hashlib.sha256(json.dumps(identity,sort_keys=True).encode()).hexdigest()
    if (folder/'identity.json').exists() and json.loads((folder/'identity.json').read_text()) != identity:
        raise ValueError('Benchmark identity changed; preserve old run and use a new tag')
    atomic_json(folder/'identity.json',identity)
    atomic_json(folder/'selected-examples.json',selected)
    for path in code:
        target = folder/'code'/path.relative_to(ROOT)
        target.parent.mkdir(parents=True,exist_ok=True)
        shutil.copy2(path,target)
    def event(stage,**values):
        value = dict(stage=stage,utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),**values)
        atomic_json(folder/'status.json',value)
        with (folder/'events.jsonl').open('a') as f:
            f.write(json.dumps(value,allow_nan=False)+'\n')
        print(json.dumps(value,allow_nan=False),flush=True)
    lock = (ROOT/'results/handoff/.compute.lock').open('a')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    reader = ChunkedLazyAttention()
    try:
        event('compute_lock_acquired')
        torch.set_num_threads(4)
        models = [freeze(AutoModelForCausalLM.from_pretrained(BASE/'input-snapshot/models'/role,
            local_files_only=True,trust_remote_code=False,dtype=torch.float32,
            attn_implementation='sdpa').to(config['device'])) for role in ('source','target')]
        a,b = models
        tok = AutoTokenizer.from_pretrained(BASE/'input-snapshot/models/target',local_files_only=True)
        saved = torch.load(chosen_path,map_location='cpu',weights_only=True)
        if saved['identity'] != training_identity:
            raise ValueError('Checkpoint identity does not match training campaign')
        if args.arm.startswith('lazy'):
            import cis6200_llm_research.handoff.architecture_routed_lazy as implementation
            implementation.lazy_affine_attention = reader
            bridge = make_module('routed_lazy_mse',a.config,b.config)
            bridge.load_state_dict(saved['state'])
            bridge = bridge.to(b.device).eval().requires_grad_(False)
            mapper = None
        else:
            mapper = make_module('dense_mse',a.config,b.config)
            mapper.load_state_dict(dense_checkpoint_state(saved['state']))
            mapper = mapper.to(b.device).eval().requires_grad_(False)
            bridge = None
        chosen_step = saved['step']
        del saved
        adapter = bridge if bridge is not None else mapper
        before = dict(source=parameter_hash(a),target=parameter_hash(b),adapter=parameter_hash(adapter))
        atomic_json(folder/'environment.json',dict(torch=torch.__version__,device=str(b.device),
            dtype=str(b.dtype),frozen_hashes=before,checkpoint_step=chosen_step,
            adapter_parameter_bytes=sum(p.numel()*p.element_size() for p in adapter.parameters()),
            total_model_FLOPs=None,total_model_FLOPs_reason='No complete operation trace; analytic reader contractions are not end-to-end FLOPs'))
        records = []
        run_native=replay_native if args.timing_mode=='gold-replay' else native_generate
        run_bridge=replay_bridge if args.timing_mode=='gold-replay' else generate_lazy
        for row in selected:
            generation_argument=row['gold_ids'] if args.timing_mode=='gold-replay' else limit
            for repetition in range(2):
                path = folder/'records'/f"{hashlib.sha256(row['example_id'].encode()).hexdigest()}-{repetition}.json"
                if path.exists():
                    old = json.loads(path.read_text())
                    expected_methods=[args.arm]+([] if args.skip_native else ['native_B_full_reread'])
                    validate_record(old,identity_hash,row,repetition,expected_methods,question_counts,args.timing_mode)
                    records.extend(old['conditions'])
                    continue
                reader.clear()
                gc.collect()
                if b.device.type == 'mps':
                    torch.mps.empty_cache()
                source,source_seconds = synchronize_time(a.device,lambda:prefill(a,row['prefix_ids']))
                native_record = []
                if not args.skip_native:
                    native,native_prefix_seconds = synchronize_time(b.device,lambda:prefill(b,row['prefix_ids']))
                    prediction,tokens,_,timing = run_native(b,tok,row['suffix_ids'],native,generation_argument)
                    mem = retained_account(source,native,b.config.num_hidden_layers,
                        b.config.num_key_value_heads,b.config.head_dim,b.dtype.itemsize,len(row['suffix_ids']),len(tokens))
                    native_record.append(dict(method='native_B_full_reread',source_A_prefill_seconds=None,
                        compile_seconds=0.,packing_seconds=0.,materialization_seconds=0.,
                        preparation_seconds=native_prefix_seconds,
                        answer_seconds_from_existing_A_cache=native_prefix_seconds+timing['generation_seconds'],
                        end_to_end_seconds_including_A_prefill=native_prefix_seconds+timing['generation_seconds'],
                        native_B_total_excludes_unneeded_A=True,memory=mem,prediction=prediction,token_ids=tokens,
                        **generation_metrics(tokens,timing),**quality_record(prediction,row['answers'],args.timing_mode)))
                    del native
                if bridge is not None:
                    state,compile_seconds = synchronize_time(b.device,lambda:bridge.compile(source,a,b,row['prefix_ids']))
                    def pack():
                        for layer in range(bridge.target_layers):
                            sk,sv = state.source_cache[int(bridge.source_layer_ids[layer])]
                            reader.pack(sk,sv,state.routes[layer],bridge.expert_source_heads[layer],None)
                    _,packing_seconds = synchronize_time(b.device,pack)
                    preparation = compile_seconds+packing_seconds
                    deployment = (state.source_cache,state.routes,
                                  [value[0] for value in reader.cache.values()])
                    mem_before = retained_account(source,deployment,b.config.num_hidden_layers,
                        b.config.num_key_value_heads,b.config.head_dim,b.dtype.itemsize,len(row['suffix_ids']),0)
                    prediction,tokens,_,timing = run_bridge(bridge,b,tok,row['suffix_ids'],state,generation_argument)
                    mem = retained_account(source,deployment,b.config.num_hidden_layers,
                        b.config.num_key_value_heads,b.config.head_dim,b.dtype.itemsize,len(row['suffix_ids']),len(tokens))
                    materialization_seconds = 0.
                    extra = dict(reader_diagnostics=bridge.diagnostics(state),
                        packed_prefix_unique_storage_bytes=sum(storage_map([value[0] for value in reader.cache.values()]).values()),
                        total_deployment_prefix_unique_storage_bytes=mem_before['deployment_prefix_storage_bytes'],
                        source_A_is_required_at_deployment=True)
                    del state,deployment
                else:
                    mapped,materialization_seconds = synchronize_time(b.device,lambda:mapper(source))
                    compile_seconds=packing_seconds=0.
                    preparation=materialization_seconds
                    prediction,tokens,_,timing = run_native(b,tok,row['suffix_ids'],mapped,generation_argument)
                    mem = retained_account(source,mapped,b.config.num_hidden_layers,
                        b.config.num_key_value_heads,b.config.head_dim,b.dtype.itemsize,len(row['suffix_ids']),len(tokens))
                    extra = dict(source_A_is_required_at_deployment=False,
                        dense_materialization_matmul_FLOPs=mapper.matmul_flops(len(row['prefix_ids'])),
                        native_generation_mount_clones_prefix=True)
                    del mapped
                conditions = native_record+[dict(method=args.arm,source_A_prefill_seconds=source_seconds,
                    compile_seconds=compile_seconds,packing_seconds=packing_seconds,
                    materialization_seconds=materialization_seconds,preparation_seconds=preparation,
                    answer_seconds_from_existing_A_cache=preparation+timing['generation_seconds'],
                    end_to_end_seconds_including_A_prefill=source_seconds+preparation+timing['generation_seconds'],
                    prediction=prediction,token_ids=tokens,memory=mem,**generation_metrics(tokens,timing),
                    **extra,**quality_record(prediction,row['answers'],args.timing_mode))]
                for record in conditions:
                    record['timing_mode']=args.timing_mode
                    record['modelled_amortization']=modelled_amortization(record['preparation_seconds'],
                        record['generation_seconds'],record['source_A_prefill_seconds'],question_counts)
                    if args.timing_mode=='gold-replay':
                        record.update(forced_token_ids=list(generation_argument),reference_replay_text=record['prediction'],
                            prediction=None,quality_scope='Teacher-forced replay; no answer accuracy or learned stopping claim')
                    record.update(example_id=row['example_id'],document_id=row['document_id'],
                        length_variant=row['length_variant'],repetition=repetition,
                        generation_eos_token_ids=generation_eos_ids(b),gold_eos_token_id=tok.eos_token_id,
                        terminated_with_eos=(None if args.timing_mode=='gold-replay' else
                            bool(record['token_ids'] and record['token_ids'][-1] in generation_eos_ids(b))))
                stored=dict(identity_sha256=identity_hash,conditions=conditions)
                validate_record(stored,identity_hash,row,repetition,[args.arm]+([] if args.skip_native else ['native_B_full_reread']),question_counts,args.timing_mode)
                atomic_json(path,stored)
                records.extend(conditions)
                event('timed_case_complete',example_id=row['example_id'],repetition=repetition,
                      count=len(records),total=len(selected)*2*(1 if args.skip_native else 2))
                del source
                reader.clear()
        parity = dict(status='not_requested' if args.skip_parity else 'not_applicable_to_lazy')
        if mapper is not None and not args.skip_parity:
            from autoresearch_dense_reader import DenseQABridge
            row = selected[0]
            source = prefill(a,row['prefix_ids'])
            probe_bridge = DenseQABridge(mapper,a.config,b.config).to(b.device).eval().requires_grad_(False)
            state = probe_bridge.compile(source,a,b,row['prefix_ids'])
            mapped = mapper(source)
            ordinary = native_generate(b,tok,row['suffix_ids'],mapped,limit)
            factorized = generate_lazy(probe_bridge,b,tok,row['suffix_ids'],state,limit)
            parity = dict(status='checked_after_timing',example_id=row['example_id'],
                exact_generated_tokens_equal=ordinary[1]==factorized[1],
                materialized_tokens=ordinary[1],factorized_tokens=factorized[1],
                requirement='Exact free-generation tokens must match for this case; bounded sample, not universal proof')
            atomic_json(folder/'dense-factorized-parity.json',parity)
            if not parity['exact_generated_tokens_equal']:
                raise RuntimeError('Dense/factorized free-generation token parity failed')
            del source,state,mapped,probe_bridge
        after = dict(source=parameter_hash(a),target=parameter_hash(b),adapter=parameter_hash(adapter))
        verification = dict(models_unchanged=before['source']==after['source'] and before['target']==after['target'],
            adapter_unchanged=before['adapter']==after['adapter'],checkpoint_file_unchanged=sha(chosen_path)==checkpoint_sha,
            before=before,after=after)
        atomic_json(folder/'frozen-verification.json',verification)
        if not all(verification[k] for k in ('models_unchanged','adapter_unchanged','checkpoint_file_unchanged')):
            raise RuntimeError('Inference changed frozen weights/checkpoint')
        expected_count=len(selected)*2*(1 if args.skip_native else 2)
        if len(records)!=expected_count:
            raise RuntimeError('Benchmark result coverage incomplete')
        grouped = summary(records)
        if not all(r['tokens_deterministic'] and r['replay_responses_deterministic'] is not False for r in grouped):
            raise RuntimeError('Two benchmark repetitions generated different tokens')
        atomic_json(folder/'summary.json',dict(status='complete',identity_sha256=identity_hash,
            count=len(records),examples=len(selected),documents=len({r['document_id'] for r in selected}),
            repetitions=2,timing_mode=args.timing_mode,amortization_questions=question_counts,native_B_included=not args.skip_native,results=grouped,parity=parity,verification=verification,
            total_model_FLOPs=None,allocator_peak_bytes=None,
            limitations=['Two repetitions and a bounded development sample; not a throughput study.',
                'Gold replay forces identical tokens/length per case and is not answer accuracy or learned stopping.',
                'N-question totals are modelled: once-only preparation plus N times measured query/decode, with shared native B prefix equally reusable.',
                'Per-token transition averages depend on generated length; lengths and transition counts are saved.',
                'A prefill is reported separately: sunk/reusable in the handoff use case, included in end-to-end transfer time.',
                'Native B baseline does not need A; its end-to-end total excludes A.',
                'Mapped or packed prefix preparation can also be reused across questions; this benchmark charges it per case.',
                'Logical retained-cache counts exclude model/adapter weights, temporary prefix mounts, workspace and allocator peak.',
                'Dense ordinary deployment materializes B cache; factorized dense is used only for untimed parity.']))
        event('complete',count=len(records),examples=len(selected))
    except BaseException as exc:
        event('interrupted',error=repr(exc))
        raise
    finally:
        reader.clear()
        lock.close()


if __name__=='__main__':
    main()
