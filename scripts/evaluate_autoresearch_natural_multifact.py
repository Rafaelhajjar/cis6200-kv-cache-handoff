"""Frozen QA checkpoint on the diagnostic two-question/shared-prefix panel.

Model execution is explicit CLI work under the project compute lock. Importing
this module loads no LM and starts no jobs. Dense timings describe its factorized
quality reader, not the separate materialized deployment benchmark.
"""
import argparse
from collections import Counter,defaultdict
import fcntl
import gc
import hashlib
import json
import math
from pathlib import Path
import random
import re
import shutil
import time

from autoresearch_multifact_data import validate_rows

ROOT=Path(__file__).resolve().parents[1]
DEFAULT_MANIFEST="results/autoresearch/20261128-qa-interface/multifact-data/examples.jsonl"
MAX_NEW_TOKENS=64
FROZEN_PARENT_SHA256="26038207b64c0150d3f55c8077af6315a896141614813fd73d4596d2edb5dbd5"
FROZEN_MANIFEST_SHA256="c0045a8b4103be7fc910fb71d3fbec38ed8bcfe30636a953b767472077d7eed7"


def digest_file(path):
    result=hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda:stream.read(8*1024*1024),b""):result.update(block)
    return result.hexdigest()


def stable_digest(value):
    return hashlib.sha256(json.dumps(value,sort_keys=True,separators=(",",":")).encode()).hexdigest()


def load_panel(path,expected_examples=48):
    rows=[json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]
    validate_rows(rows)
    if len(rows)!=expected_examples:
        raise ValueError(f"Expected exactly {expected_examples} examples, got {len(rows)}")
    if any(not re.fullmatch(r"[A-Za-z0-9_.-]+",r["example_id"]) for r in rows):
        raise ValueError("Unsafe example ID")
    pairs=defaultdict(list)
    for row in rows:pairs[row["question_pair_id"]].append(row)
    if not pairs or any(len(pair)!=2 for pair in pairs.values()):
        raise ValueError("Nonvacuous two-question pairs required")
    return rows,dict(pairs)


def checkpoint_path(campaign,checkpoint):
    if checkpoint in ("final","best"):return Path(campaign)/(checkpoint+".pt")
    if checkpoint.isdigit():return Path(campaign)/"checkpoints"/f"step-{int(checkpoint):06d}.pt"
    raise ValueError("Checkpoint must be final, best, or a numeric saved step")


def verify_checkpoint_metadata(saved,identity,arm,tag,config,checkpoint):
    if saved.get("identity")!=identity:
        raise ValueError("Checkpoint and campaign identities differ")
    if identity.get("arm")!=arm or identity.get("tag")!=tag or identity.get("config")!=config:
        raise ValueError("Checkpoint arm/tag/config differ")
    step=saved.get("step")
    if not isinstance(step,int) or step<0:
        raise ValueError("Checkpoint step missing or invalid")
    if checkpoint=="final" and step!=config["training"]["steps"]:
        raise ValueError("Final checkpoint is not the fixed update budget")
    if checkpoint.isdigit() and step!=int(checkpoint):
        raise ValueError("Numerical checkpoint step differs")
    if not saved.get("state"):
        raise ValueError("Checkpoint has no adapter state")


def outcome(prediction,expected,wrong):
    # Keep historical normalized metrics and the stricter literal code metric.
    from cis6200_llm_research.handoff.data import score
    return dict(strict_em=float(prediction.strip()==expected),
                correct_code_present=expected in prediction,wrong_code_present=wrong in prediction,
                **score(prediction,[expected]))


def validate_record(record,row,method,identity_digest,max_new_tokens=MAX_NEW_TOKENS,decode=None,eos_ids=None):
    if record.get("evaluation_identity_sha256")!=identity_digest:
        raise ValueError("Saved prediction identity differs")
    for key in ("example_id","document_id","question_pair_id","length_variant","prefix_token_sha256"):
        if record.get(key)!=row[key]:raise ValueError("Saved row metadata differs: "+key)
    if record.get("method")!=method or record.get("expected_answer")!=row["answer"] or record.get("wrong_code")!=row["counterfactual_wrong_code"]:
        raise ValueError("Saved method/answer differs")
    tokens=record.get("token_ids")
    if not isinstance(tokens,list) or not tokens or len(tokens)>max_new_tokens or any(type(t) is not int or t<0 for t in tokens):
        raise ValueError("Saved generation tokens invalid")
    prediction=record.get("prediction")
    if not isinstance(prediction,str):
        raise ValueError("Saved prediction must be text")
    if decode is not None and decode(tokens)!=prediction:
        raise ValueError("Saved token decode differs from prediction")
    expected=outcome(prediction,row["answer"],row["counterfactual_wrong_code"])
    if any(record.get(key)!=value for key,value in expected.items()):
        raise ValueError("Saved scores do not recompute")
    if not isinstance(record.get("terminated_with_eos"),bool):
        raise ValueError("Saved EOS marker absent")
    if eos_ids is not None:
        if record["terminated_with_eos"]!=(tokens[-1] in eos_ids) or any(t in eos_ids for t in tokens[:-1]):
            raise ValueError("Saved EOS marker/trajectory differs")


def read_saved_records(directory,rows,methods,identity_digest,decode=None,eos_by_method=None):
    expected={r["example_id"]:r for r in rows}
    records={}
    directory=Path(directory)
    if directory.exists():
        unknown=set(p.name for p in directory.iterdir() if p.is_dir())-set(methods)
        if unknown:raise ValueError("Unexpected saved method directories")
    for method in methods:
        folder=directory/method
        if not folder.exists():continue
        for path in sorted(folder.glob("*.json")):
            if path.stem not in expected:raise ValueError("Unexpected saved example")
            record=json.loads(path.read_text())
            validate_record(record,expected[path.stem],method,identity_digest,decode=decode,
                            eos_ids=None if eos_by_method is None else eos_by_method[method])
            key=(method,path.stem)
            if key in records:raise ValueError("Duplicate saved prediction")
            records[key]=record
    return records


def pair_records(rows,methods,records):
    expected={(method,row["example_id"]) for method in methods for row in rows}
    if not expected or set(records)!=expected:
        raise ValueError("Incomplete or unexpected prediction coverage")
    grouped=defaultdict(list)
    for row in rows:grouped[row["question_pair_id"]].append(row)
    output=[]
    for method in methods:
        for pair_id,pair in sorted(grouped.items()):
            pair=sorted(pair,key=lambda r:r["target_fact_order"])
            a,b=[records[(method,row["example_id"])] for row in pair]
            output.append(dict(method=method,question_pair_id=pair_id,document_id=pair[0]["document_id"],
                length_variant=pair[0]["length_variant"],example_ids=[a["example_id"],b["example_id"]],
                both_strict_correct=float(a["strict_em"] and b["strict_em"]),
                both_normalized_correct=float(a["em"] and b["em"]),
                answer_changes=float(a["prediction"].strip()!=b["prediction"].strip()),
                swapped_answers=float(a["prediction"].strip()==a["wrong_code"] and b["prediction"].strip()==b["wrong_code"]),
                same_answer=float(a["prediction"].strip()==b["prediction"].strip()),
                row_strict_em=(a["strict_em"]+b["strict_em"])/2,
                row_normalized_em=(a["em"]+b["em"])/2,
                row_correct_code_presence=(a["correct_code_present"]+b["correct_code_present"])/2,
                row_wrong_code_presence=(a["wrong_code_present"]+b["wrong_code_present"])/2,
                row_eos=(a["terminated_with_eos"]+b["terminated_with_eos"])/2))
    return output


METRICS=("both_strict_correct","both_normalized_correct","answer_changes","swapped_answers",
         "row_strict_em","row_normalized_em","row_correct_code_presence","row_wrong_code_presence","row_eos")


def percentile(values,fraction):
    ordered=sorted(values)
    position=(len(ordered)-1)*fraction
    lower=math.floor(position);upper=math.ceil(position)
    return ordered[lower]+(ordered[upper]-ordered[lower])*(position-lower)


def summarize_pairs(pairs,draws=1000,seed=62002891):
    if not pairs or draws<1:raise ValueError("Nonvacuous paired outcomes and bootstrap draws required")
    methods=sorted({r["method"] for r in pairs})
    documents=sorted({r["document_id"] for r in pairs})
    lengths=sorted({r["length_variant"] for r in pairs})
    expected={(m,d,n) for m in methods for d in documents for n in lengths}
    indexed={(r["method"],r["document_id"],r["length_variant"]):r for r in pairs}
    if len(indexed)!=len(pairs) or set(indexed)!=expected:
        raise ValueError("Unpaired document/method/length coverage")
    rng=random.Random(seed)
    samples=[[rng.choice(documents) for _ in documents] for _ in range(draws)]
    quality={}
    for method in methods:
        quality[method]={}
        for length in lengths+["all"]:
            use_lengths=lengths if length=="all" else [length]
            values={d:{metric:sum(indexed[(method,d,n)][metric] for n in use_lengths)/len(use_lengths)
                       for metric in METRICS} for d in documents}
            metrics={}
            for metric in METRICS:
                point=sum(values[d][metric] for d in documents)/len(documents)
                bootstrap=[sum(values[d][metric] for d in draw)/len(draw) for draw in samples]
                metrics[metric]=dict(value=point,ci95=[percentile(bootstrap,.025),percentile(bootstrap,.975)])
            quality[method][str(length)]=dict(independent_documents=len(documents),
                prefix_pairs=len(documents)*len(use_lengths),question_rows=2*len(documents)*len(use_lengths),
                counts=dict(both_strict_correct=sum(int(indexed[(method,d,n)]["both_strict_correct"]) for d in documents for n in use_lengths),
                    both_normalized_correct=sum(int(indexed[(method,d,n)]["both_normalized_correct"]) for d in documents for n in use_lengths),
                    strict_correct_question_rows=sum(int(2*indexed[(method,d,n)]["row_strict_em"]) for d in documents for n in use_lengths),
                    answer_changes=sum(int(indexed[(method,d,n)]["answer_changes"]) for d in documents for n in use_lengths)),
                metrics=metrics)
    return dict(quality=quality,bootstrap=dict(draws=draws,seed=seed,unit="document family; all questions/lengths/methods stay paired",
                independent_documents=len(documents)),scope="Diagnostic template panel, not natural QA or untouched final holdout")


def assert_initial_question_state(state):
    if state.tail_length!=0 or any(k.shape[-2] or v.shape[-2] for k,v in state.native_tail):
        raise RuntimeError("Question state contains a previous question/answer tail")


def decode_question(bridge,model,tokenizer,suffix,state,generator,max_new_tokens=MAX_NEW_TOKENS):
    assert_initial_question_state(state)
    result=generator(bridge,model,tokenizer,suffix,state,max_new_tokens)
    assert_initial_question_state(state)
    return result


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config",required=True)
    parser.add_argument("--arm",choices=("lazy_short","lazy_mixed","dense_mixed","lazy_natural","dense_natural"),required=True)
    parser.add_argument("--tag",default="v1")
    parser.add_argument("--checkpoint",default="final")
    parser.add_argument("--manifest",default=DEFAULT_MANIFEST)
    parser.add_argument("--native-controls",action="store_true")
    args=parser.parse_args()
    if not re.fullmatch(r"[A-Za-z0-9_.-]+",args.tag):
        raise ValueError("Unsafe campaign tag")
    # Import execution dependencies only after parsing; --help never loads torch.
    from run_autoresearch_qa import make_bridge
    from run_no_distillation_comparison import (
        BASE,atomic_json,freeze,prefill,parameter_hash,generate_lazy,native_generate,
        synchronize,torch,AutoTokenizer,AutoModelForCausalLM,
    )
    config=json.loads(Path(args.config).read_text())
    manifest=ROOT/args.manifest
    if digest_file(ROOT/"scripts/evaluate_autoresearch_multifact.py")!=FROZEN_PARENT_SHA256:
        raise RuntimeError("Frozen parent evaluator changed")
    if digest_file(manifest)!=FROZEN_MANIFEST_SHA256:
        raise RuntimeError("Expected the exact frozen 48-row multifactual diagnostic")
    rows,pairs=load_panel(manifest)
    campaign=ROOT/config["root"]/"campaigns"/f"{args.arm}-{args.tag}"
    selected_path=checkpoint_path(campaign,args.checkpoint)
    campaign_identity=json.loads((campaign/"identity.json").read_text())
    environment=json.loads((campaign/"environment.json").read_text())
    methods=[args.arm]+(["native_A","native_B"] if args.native_controls else [])
    output=ROOT/config["root"]/"multifact-natural-transfer-evaluation"/f"{args.arm}-{args.tag}-{args.checkpoint}{'-native-controls' if args.native_controls else ''}"
    code=[Path(__file__),ROOT/"scripts/evaluate_autoresearch_multifact.py",ROOT/"scripts/autoresearch_multifact_data.py",ROOT/"scripts/autoresearch_qa_data.py"]
    code.extend(ROOT/path for path in campaign_identity["code"] if ROOT/path not in code)
    identity=dict(schema=1,arm=args.arm,tag=args.tag,checkpoint=args.checkpoint,
        checkpoint_sha256=digest_file(selected_path),campaign_identity_sha256=digest_file(campaign/"identity.json"),
        campaign_environment_sha256=digest_file(campaign/"environment.json"),manifest_sha256=digest_file(manifest),
        methods=methods,expected_examples=len(rows),expected_prefix_pairs=len(pairs),
        max_new_tokens=MAX_NEW_TOKENS,greedy=True,updates=0,config=config,
        code={str(path.relative_to(ROOT)):digest_file(path) for path in code})
    for path,expected in campaign_identity["code"].items():
        if identity["code"][path]!=expected:
            raise RuntimeError("Checkpoint dependency code drift: "+path)
    identity_digest=stable_digest(identity)
    output.mkdir(parents=True,exist_ok=True)
    if (output/"identity.json").exists() and json.loads((output/"identity.json").read_text())!=identity:
        raise RuntimeError("Evaluation identity drift; choose a new evaluation tag/recipe")
    atomic_json(output/"identity.json",identity)
    for path in code:
        target=output/"code"/path.relative_to(ROOT);target.parent.mkdir(parents=True,exist_ok=True)
        shutil.copy2(path,target)
    attempt=time.time_ns()
    def event(stage,**values):
        record=dict(utc=time.strftime("%Y-%m-%dT%H:%M:%SZ",time.gmtime()),attempt=attempt,stage=stage,**values)
        with (output/"events.jsonl").open("a") as stream:stream.write(json.dumps(record,allow_nan=False)+"\n")
        atomic_json(output/"status.json",record)
        print(json.dumps(record),flush=True)
    lock=(ROOT/"results/handoff/.compute.lock").open("a")
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    try:
        event("compute_lock_acquired",updates=0)
        torch.set_num_threads(4);torch.manual_seed(config["seed"]);random.seed(config["seed"])
        models=[freeze(AutoModelForCausalLM.from_pretrained(BASE/"input-snapshot/models"/role,
            local_files_only=True,dtype=torch.float32,attn_implementation="sdpa").to(config["device"])) for role in ("source","target")]
        a,b=models
        before=[parameter_hash(model) for model in models]
        if torch.__version__!=environment["torch"]:
            raise RuntimeError("Torch version differs from checkpoint training environment")
        if before!=environment["frozen_model_hashes"]:
            raise RuntimeError("Models differ from checkpoint training environment")
        tokenizer=AutoTokenizer.from_pretrained(BASE/"input-snapshot/models/target",local_files_only=True)
        bridge,reader,_=make_bridge(args.arm,a,b,config)
        saved=torch.load(selected_path,map_location="cpu",weights_only=True)
        verify_checkpoint_metadata(saved,campaign_identity,args.arm,args.tag,config,args.checkpoint)
        step=saved["step"];bridge.load_state_dict(saved["state"]);del saved
        bridge.eval().requires_grad_(False);adapter_before=parameter_hash(bridge)
        decode=lambda tokens:tokenizer.decode(tokens,skip_special_tokens=True).strip()
        eos_by_method={}
        for method in methods:
            ids=(a if method=="native_A" else b).generation_config.eos_token_id
            eos_by_method[method]=set(ids if isinstance(ids,list) else [ids])
        records=read_saved_records(output/"predictions",rows,methods,identity_digest,decode,eos_by_method)
        source_prefills=compiles=native_b_prefills=0
        started=time.perf_counter()
        with torch.no_grad():
            for pair_id,pair in sorted(pairs.items()):
                pair=sorted(pair,key=lambda row:row["question_order"])
                pending={(method,row["example_id"]) for method in methods for row in pair}-set(records)
                if not pending:continue
                reader.clear()
                synchronize(a.device);prefill_started=time.perf_counter()
                source=prefill(a,pair[0]["prefix_ids"]);source_prefills+=1
                synchronize(a.device);prefill_seconds=time.perf_counter()-prefill_started
                state=None
                if any(method==args.arm for method,_ in pending):
                    state=bridge.compile(source,a,b,pair[0]["prefix_ids"]);compiles+=1
                    assert_initial_question_state(state)
                native_b=None
                if any(method=="native_B" for method,_ in pending):
                    native_b=prefill(b,pair[0]["prefix_ids"]);native_b_prefills+=1
                for row in pair:
                    for method in methods:
                        key=(method,row["example_id"])
                        if key in records:continue
                        if method==args.arm:
                            prediction,tokens,_,timing=decode_question(bridge,b,tokenizer,row["suffix_ids"],state,generate_lazy)
                            eos=b.generation_config.eos_token_id
                        else:
                            model,cache=(a,source) if method=="native_A" else (b,native_b)
                            prediction,tokens,_,timing=native_generate(model,tokenizer,row["suffix_ids"],cache,MAX_NEW_TOKENS)
                            eos=model.generation_config.eos_token_id
                        eos=set(eos if isinstance(eos,list) else [eos])
                        record=dict(evaluation_identity_sha256=identity_digest,method=method,
                            example_id=row["example_id"],document_id=row["document_id"],
                            question_pair_id=pair_id,length_variant=row["length_variant"],
                            prefix_token_sha256=row["prefix_token_sha256"],expected_answer=row["answer"],
                            wrong_code=row["counterfactual_wrong_code"],prediction=prediction,token_ids=tokens,
                            terminated_with_eos=bool(tokens and tokens[-1] in eos),timing=timing,
                            quality_reader="factorized_dense" if args.arm.startswith("dense") and method==args.arm else method,
                            **outcome(prediction,row["answer"],row["counterfactual_wrong_code"]))
                        validate_record(record,row,method,identity_digest,decode=decode,eos_ids=eos)
                        atomic_json(output/"predictions"/method/(row["example_id"]+".json"),record)
                        records[key]=record
                        event("prediction",method=method,example_id=row["example_id"],completed=len(records),expected=len(rows)*len(methods),
                              strict_em=record["strict_em"],prediction=prediction)
                event("shared_prefix_complete",question_pair_id=pair_id,source_prefill_seconds=prefill_seconds,
                      source_prefills_this_attempt=source_prefills,adapter_compiles_this_attempt=compiles)
                del state,native_b,source
                reader.clear();gc.collect();torch.mps.empty_cache()
        # Reread all disk records; memory coverage alone is insufficient.
        records=read_saved_records(output/"predictions",rows,methods,identity_digest,decode,eos_by_method)
        paired=pair_records(rows,methods,records)
        atomic_json(output/"pair-outcomes.json",paired)
        summary=summarize_pairs(paired,seed=config["seed"]+91)
        after=[parameter_hash(model) for model in models]
        adapter_after=parameter_hash(bridge)
        checkpoint_after=digest_file(selected_path)
        unchanged_inputs=(digest_file(manifest)==identity["manifest_sha256"] and
            digest_file(campaign/"environment.json")==identity["campaign_environment_sha256"] and
            digest_file(campaign/"identity.json")==identity["campaign_identity_sha256"] and
            all(digest_file(ROOT/path)==value for path,value in identity["code"].items()))
        if before!=after or adapter_before!=adapter_after or checkpoint_after!=identity["checkpoint_sha256"] or not unchanged_inputs:
            raise RuntimeError("Frozen models/adapter/checkpoint/inputs/code changed")
        verification=dict(models_unchanged=True,adapter_unchanged=True,checkpoint_unchanged=True,
            frozen_model_hashes=after,adapter_hash=adapter_after,checkpoint_sha256=checkpoint_after,
            manifest_and_dependency_code_unchanged=unchanged_inputs,
            expected_records=len(rows)*len(methods),verified_records=len(records),
            expected_prefix_pairs=len(pairs),verified_method_pairs=len(paired),updates=0)
        atomic_json(output/"frozen-verification.json",verification)
        summary.update(status="complete",arm=args.arm,tag=args.tag,checkpoint=args.checkpoint,checkpoint_step=step,
            methods=methods,examples=len(rows),prefix_pairs=len(pairs),independent_document_families=8,
            execution=dict(source_prefills_this_attempt=source_prefills,adapter_compiles_this_attempt=compiles,
                native_b_prefills_this_attempt=native_b_prefills,elapsed_seconds=time.perf_counter()-started,
                state_reuse="Same untouched initial prefix state per question; native tails reset. Partial process resume may regenerate a prefix.",
                cost_scope="Quality-path timings; dense uses factorized reader, not materialized deployment benchmark."),
            verification=verification,evaluation_identity_sha256=identity_digest,final_holdout_used=False)
        atomic_json(output/"summary.json",summary)
        event("complete",verified_records=len(records),checkpoint_step=step)
    except BaseException as exc:
        event("interrupted",error=repr(exc))
        raise
    finally:
        if "reader" in locals():reader.clear()
        lock.close()


if __name__=="__main__":main()

