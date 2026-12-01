"""Matched-token inference timing, explicitly not answer generation/accuracy.

Both paths execute the supplied full continuation even if it contains an EOS.
Each output step performs the same argmax-to-host synchronization as the normal
single-sequence generators; its value is recorded but never chooses the input.
"""
import time
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"src"))
import torch
from cis6200_llm_research.handoff.common import synchronize
from cis6200_llm_research.handoff.models import continue_logits,tensor_ids


@torch.no_grad()
def _replay(device,tokenizer,suffix,forced_ids,first_forward,next_forward):
    forced=list(forced_ids)
    if not suffix or not forced or any(type(x) is not int or x<0 for x in forced):
        raise ValueError('Replay requires a nonempty suffix and forced token IDs')
    synchronize(device)
    started=time.perf_counter()
    logits,state=first_forward()
    observed=[int(logits[0,-1].argmax())]
    synchronize(device)
    first=time.perf_counter()-started
    for token in forced[:-1]:
        logits,state=next_forward(token,state)
        observed.append(int(logits[0,-1].argmax()))
    synchronize(device)
    elapsed=time.perf_counter()-started
    timing=dict(query_first_token_seconds=first,generation_seconds=elapsed,
        forced_replay=True,observed_argmax_ids=observed,
        suffix_tokens=len(suffix),forced_output_tokens=len(forced),
        consumed_suffix_and_forced_tokens=len(suffix)+len(forced)-1,
        scope='Fixed gold-prefix replay; observed argmaxes are conditional probes, not free-generation accuracy or learned stopping')
    return tokenizer.decode(forced,skip_special_tokens=True).strip(),forced,observed,timing


def replay_native(model,tokenizer,suffix,cache,forced_ids):
    def first():
        out=continue_logits(model,suffix,cache,last_only=True)
        return out.logits,out.past_key_values
    def following(token,past):
        n=past.get_seq_length()
        out=model(input_ids=tensor_ids([token],model),past_key_values=past,use_cache=True,
            cache_position=torch.tensor([n],device=model.device),
            attention_mask=torch.ones(1,n+1,device=model.device,dtype=torch.long),logits_to_keep=1)
        return out.logits,out.past_key_values
    return _replay(model.device,tokenizer,suffix,forced_ids,first,following)


def replay_bridge(bridge,model,tokenizer,suffix,state,forced_ids):
    def first():return bridge.continue_logits(model,suffix,state,last_only=True)
    def following(token,past):return bridge.continue_logits(model,[token],past,last_only=True)
    return _replay(model.device,tokenizer,suffix,forced_ids,first,following)


def parse_question_counts(value):
    try:counts=[int(part.strip()) for part in value.split(',')]
    except ValueError as exc:raise ValueError('Question counts must be positive integers') from exc
    if not counts or any(n<1 for n in counts) or len(counts)!=len(set(counts)):
        raise ValueError('Question counts must be unique positive integers')
    return sorted(counts)


def modelled_amortization(preparation_seconds,query_decode_seconds,source_prefill_seconds,counts):
    source=0. if source_prefill_seconds is None else source_prefill_seconds
    return [dict(questions=n,once_only_preparation_seconds=preparation_seconds,
        query_decode_seconds_per_question=query_decode_seconds,
        total_seconds_from_existing_A_cache=preparation_seconds+n*query_decode_seconds,
        total_seconds_including_source_A_prefill=source+preparation_seconds+n*query_decode_seconds,
        scope='Modelled identical-length question workload; preparation/native prefix paid once, not measured multi-question serving')
        for n in counts]


def compare_primary_tokens(benchmark_folder,evaluation_folder,method):
    """CPU-only exact join; does not make timed kernels depend on QA agreement."""
    import hashlib
    import json
    from cis6200_llm_research.handoff.data import score
    benchmark_folder,evaluation_folder=Path(benchmark_folder),Path(evaluation_folder)
    read=lambda p:json.loads(Path(p).read_text())
    digest=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
    identity=read(benchmark_folder/'identity.json')
    if identity.get('timing_mode','free')!='free':
        raise ValueError('Forced replay tokens are supplied labels, not accuracy; compare only free-generation records')
    if identity.get('arm')!=method:
        raise ValueError('Requested method differs from benchmark arm')
    ids=identity.get('selected_examples',[])
    repetitions=identity.get('repetitions')
    if not ids or len(ids)!=len(set(ids)) or type(repetitions) is not int or repetitions<1:
        raise ValueError('Benchmark selection/repetition identity incomplete')
    training_path=evaluation_folder.parent/'identity.json'
    if digest(training_path)!=identity['training_identity_sha256']:
        raise ValueError('Primary evaluation training identity differs from benchmark')
    selection=identity['checkpoint']
    checkpoint=(evaluation_folder.parent/'checkpoints'/f'step-{int(selection):06d}.pt'
                if selection.isdigit() else evaluation_folder.parent/(selection+'.pt'))
    if digest(checkpoint)!=identity['checkpoint_sha256']:
        raise ValueError('Benchmark and primary checkpoint bytes differ')
    primary_summary=read(evaluation_folder/'summary.json')
    primary_frozen=read(evaluation_folder.parent/'evaluate-summary.json')
    if primary_summary.get('checkpoint')!=selection or primary_summary.get('split')!=identity['split']:
        raise ValueError('Primary checkpoint/split differs from benchmark')
    if primary_summary.get('status')!='evaluation_complete' or not primary_frozen.get('models_unchanged'):
        raise ValueError('Primary evaluation is incomplete or frozen verification absent')
    declared=read(benchmark_folder/'summary.json')
    identity_hash=hashlib.sha256(json.dumps(identity,sort_keys=True).encode()).hexdigest()
    expected={(example_id,repetition) for example_id in ids for repetition in range(repetitions)}
    found={}
    duplicates=[]
    total_conditions=0
    for path in sorted((benchmark_folder/'records').glob('*.json')):
        wrapper=read(path)
        if wrapper.get('identity_sha256')!=identity_hash:
            raise ValueError('Benchmark record identity differs')
        conditions=wrapper.get('conditions')
        if not isinstance(conditions,list) or not conditions:
            raise ValueError('Benchmark record conditions empty or malformed')
        total_conditions+=len(conditions)
        matching=[r for r in conditions if r.get('method')==method]
        if len(matching)!=1:
            raise ValueError('Benchmark wrapper must contain exactly one requested transfer method')
        record=matching[0]
        if record.get('timing_mode','free')!='free':
            raise ValueError('Benchmark record replay mode differs from free-generation join')
        key=(record.get('example_id'),record.get('repetition'))
        if key in found:duplicates.append(key)
        found[key]=record
    primary_paths=[p for p in evaluation_folder.glob('*.json') if p.name!='summary.json']
    primary_coverage_ok=len(primary_paths)==primary_summary.get('count')
    missing=sorted(expected-set(found))
    unexpected=sorted(set(found)-expected,key=str)
    comparisons=[]
    for key in sorted(expected&set(found)):
        record=found[key]
        path=evaluation_folder/(key[0]+'.json')
        if not path.is_file():
            comparisons.append(dict(example_id=key[0],repetition=key[1],primary_record_missing=True,all_equal=False))
            continue
        primary=read(path)
        tokens=record.get('token_ids')
        if not isinstance(tokens,list) or not tokens:
            raise ValueError('Benchmark free-generation token record incomplete')
        recomputed=score(record['prediction'],primary['answers'])
        item=dict(example_id=key[0],repetition=key[1],token_ids_equal=tokens==primary.get('token_ids'),
            prediction_equal=record.get('prediction')==primary.get('prediction'),
            metadata_equal=all(record.get(k)==primary.get(k) for k in ('example_id','document_id','length_variant')),
            score_equal=all(record.get(k)==primary.get(k)==recomputed[k] for k in ('em','f1')),
            benchmark_tokens=tokens,primary_tokens=primary.get('token_ids'))
        item['all_equal']=item['token_ids_equal'] and item['prediction_equal'] and item['metadata_equal'] and item['score_equal']
        comparisons.append(item)
    coverage_ok=(not missing and not unexpected and not duplicates and primary_coverage_ok and
                 declared.get('status')=='complete' and declared.get('count')==total_conditions)
    matched=coverage_ok and len(comparisons)==len(expected) and all(x['all_equal'] for x in comparisons)
    return dict(status='complete_match' if matched else 'incomplete' if not coverage_ok else 'mismatch',
        scope='CPU-only exact primary-evaluation/free-generation benchmark join; no inference run',
        method=method,expected_comparisons=len(expected),completed_comparisons=len(comparisons),
        coverage_complete=coverage_ok,missing_pairs=missing,unexpected_pairs=unexpected,duplicate_pairs=duplicates,
        primary_count_matches_files=primary_coverage_ok,all_primary_tokens_and_scores_match=matched,
        comparisons=comparisons,benchmark_identity_sha256=digest(benchmark_folder/'identity.json'),
        primary_summary_sha256=digest(evaluation_folder/'summary.json'))


def main():
    import argparse,json
    parser=argparse.ArgumentParser(description='CPU-only post-benchmark exact-token/quality join')
    parser.add_argument('--compare-benchmark',required=True)
    parser.add_argument('--evaluation',required=True)
    parser.add_argument('--method',required=True)
    parser.add_argument('--output',required=True)
    args=parser.parse_args()
    result=compare_primary_tokens(args.compare_benchmark,args.evaluation,args.method)
    path=Path(args.output)
    text=json.dumps(result,indent=2,allow_nan=False)+'\n'
    path.parent.mkdir(parents=True,exist_ok=True)
    if path.exists() and path.read_text()!=text:
        raise FileExistsError('Refusing to overwrite changed join result')
    path.write_text(text)
    print(json.dumps({k:v for k,v in result.items() if k!='comparisons'}),flush=True)


if __name__=='__main__':main()
