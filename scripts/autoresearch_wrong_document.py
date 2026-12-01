"""Frozen final/CE-best natural-QA wrong-document intervention, separate from training.

Only main() can load models. --prepare-only and the helpers use a tokenizer/CPU.
Every original document receives a different validation document's cache under
one fixed donor cycle shared by all methods. This is a context-dependence probe,
not a guarantee of semantic causality or a deployment cost benchmark.
"""
import argparse
from collections import defaultdict
import fcntl
import gc
import hashlib
import json
import math
import os
from pathlib import Path
from importlib.metadata import version
import random
import re
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import numpy as np
import torch
from run_autoresearch_qa import read_rows, make_bridge, SourceCache
from run_no_distillation_comparison import (
    BASE, AutoModelForCausalLM, AutoTokenizer, freeze, prefill, parameter_hash,
    generate_lazy, native_generate,
)
from cis6200_llm_research.handoff.common import atomic_json
from cis6200_llm_research.handoff.data import prompt, score

MODEL_HASHES = dict(
    source="37ce4d954309df4412e5d3a46228ba19c8c4638e8fcf8c68c87101bae12040d2",
    target="d55c150054c4fa9fb08996002825bd376a336d06378c9ce1e34d3bd1ad59b3b7")
ARMS = ("lazy_natural", "dense_natural")


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(8*1024*1024), b""): h.update(block)
    return h.hexdigest()


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def stop_ids(model):
    value = model.generation_config.eos_token_id
    return sorted(value if isinstance(value, list) else [value])


def select_rows(rows, expected_questions=34, expected_documents=8):
    result = [r for r in rows if r["split"] == "validation" and r.get("answerable", True)]
    if len(result) != expected_questions or len({r["document_id"] for r in result}) != expected_documents:
        raise ValueError("Wrong-document panel must contain the exact declared validation cohort")
    if len({r["example_id"] for r in result}) != len(result) or any(r["length_variant"] != "natural" for r in result):
        raise ValueError("Need unique natural validation question IDs")
    return result


def donor_map(rows, seed):
    """A seeded single cycle is bijective and has no fixed point."""
    docs = sorted({r["document_id"] for r in rows})
    if len(docs) < 2: raise ValueError("Wrong-document pairing needs at least two documents")
    random.Random(seed).shuffle(docs)
    return {doc: docs[(i+1) % len(docs)] for i, doc in enumerate(docs)}


def prepare_cases(tokenizer, rows, donors):
    representatives = {}
    for row in rows:
        doc = row["document_id"]
        if doc in representatives:
            old = representatives[doc]
            if any(row[k] != old[k] for k in ("context_text", "context_sha256", "prefix_ids")):
                raise ValueError("A document's saved context/prefix differs across its questions")
        representatives[doc] = row
    if set(donors) != set(representatives) or set(donors.values()) != set(representatives):
        raise ValueError("Donor assignment must be a bijection of the selected document IDs")
    cases = []
    for row in rows:
        donor_id = donors[row["document_id"]]
        if donor_id == row["document_id"]: raise ValueError("Donor must differ from original document")
        donor = representatives[donor_id]
        if donor["context_sha256"] == row["context_sha256"]:
            raise ValueError("Donor and original have identical document content")
        # Check actual strings and tokenized boundaries, not just the length.
        for value in (row, donor):
            if hashlib.sha256(value["context_text"].encode()).hexdigest() != value["context_sha256"]:
                raise ValueError("Saved context text hash differs")
        prefix, suffix = prompt(tokenizer, donor["context_text"], row["question"])
        if prefix != donor["prefix_ids"] or suffix != row["suffix_ids"]:
            raise ValueError("Donor prefix plus original suffix differs from canonical donor/question prompt")
        original_prefix, original_suffix = prompt(tokenizer, row["context_text"], row["question"])
        if original_prefix != row["prefix_ids"] or original_suffix != row["suffix_ids"]:
            raise ValueError("Original manifest prompt differs from canonical prompt")
        literal = [dict(answer=a, exact_case_sensitive_present=a in donor["context_text"],
                        casefold_present=a.casefold() in donor["context_text"].casefold()) for a in row["answers"]]
        case = dict(example_id=row["example_id"], document_id=row["document_id"],
            donor_document_id=donor_id, original_context_sha256=row["context_sha256"],
            donor_context_sha256=donor["context_sha256"], original_prefix_tokens=len(row["prefix_ids"]),
            donor_prefix_tokens=len(prefix), prefix_token_difference=len(prefix)-len(row["prefix_ids"]),
            question=row["question"], answers=row["answers"], gold_ids=row["gold_ids"],
            prefix_ids=prefix, suffix_ids=suffix, canonical_combined_prompt_sha256=digest(prefix+suffix),
            original_gold_literal_in_donor=any(x["exact_case_sensitive_present"] for x in literal),
            original_gold_casefold_literal_in_donor=any(x["casefold_present"] for x in literal),
            gold_literal_checks=literal)
        case["case_sha256"] = digest(case)
        cases.append(case)
    return cases


def validate_generation(value, answers, tokenizer, stops, limit):
    tokens = value.get("token_ids")
    if (not isinstance(tokens, list) or not tokens or len(tokens) > limit or
        any(type(t) is not int or t < 0 for t in tokens)):
        raise ValueError("Missing or invalid generated tokens")
    if any(t in stops for t in tokens[:-1]): raise ValueError("Generation continued after a valid EOS")
    valid = tokens[-1] in stops
    if not valid and len(tokens) != limit: raise ValueError("Unexplained non-EOS short generation")
    if value.get("prediction") != tokenizer.decode(tokens, skip_special_tokens=True).strip():
        raise ValueError("Prediction text differs from raw tokens")
    if value.get("answers") != answers: raise ValueError("Reference answers differ")
    expected = score(value["prediction"], answers)
    for k, v in expected.items():
        if not isinstance(value.get(k), (int,float)) or not math.isfinite(value[k]) or abs(value[k]-v) > 1e-10:
            raise ValueError("Generation scores differ from original references")
    return valid


def validate_record(record, identity_hash, method, case, reference, tokenizer, stops, limit, checkpoint_sha, selection):
    expected = dict(identity_sha256=identity_hash, method=method, condition="wrong_document_cache",
        example_id=case["example_id"], document_id=case["document_id"],
        donor_document_id=case["donor_document_id"], case_sha256=case["case_sha256"],
        original_context_sha256=case["original_context_sha256"], donor_context_sha256=case["donor_context_sha256"],
        original_prefix_tokens=case["original_prefix_tokens"], donor_prefix_tokens=case["donor_prefix_tokens"],
        canonical_combined_prompt_sha256=case["canonical_combined_prompt_sha256"],
        original_gold_literal_in_donor=case["original_gold_literal_in_donor"],
        correct_reference_sha256=reference["sha256"], checkpoint_sha256=checkpoint_sha,
        checkpoint_label=selection["label"],selected_checkpoint_step=selection["selected_step"],
        training_completed_step=selection["training_completed_step"],
        generation_eos_token_ids=stops)
    if any(record.get(k) != v for k,v in expected.items()): raise ValueError("Wrong-document record identity/input/reference differs")
    valid = validate_generation(record, case["answers"], tokenizer, stops, limit)
    if record.get("valid_termination") is not valid or record.get("cap_stop") is not (not valid):
        raise ValueError("Wrong-document stop indicators differ from tokens")
    return record


def summarize(correct, wrong, draws=100000):
    ca = {r["example_id"]:r for r in correct}; wa = {r["example_id"]:r for r in wrong}
    if set(ca) != set(wa) or len(ca) != len(correct) or len(wa) != len(wrong) or not ca:
        raise ValueError("Correct/wrong coverage differs or is empty/duplicated")
    groups = defaultdict(list)
    for key in sorted(ca):
        if ca[key]["document_id"] != wa[key]["document_id"]: raise ValueError("Original document pairing differs")
        groups[ca[key]["document_id"]].append(key)
    docs = sorted(groups)
    index = np.random.default_rng(620028).integers(0,len(docs),size=(draws,len(docs)))
    result = dict(questions=len(ca),documents=len(groups),per_document={},quality={},paired_difference={})
    for label, values in (("correct_document",ca),("wrong_document",wa)):
        means = {d:{k:float(np.mean([values[q][k] for q in groups[d]])) for k in ("em","f1")} for d in docs}
        result["quality"][label] = dict(question_weighted={k:float(np.mean([r[k] for r in values.values()])) for k in ("em","f1")},
            document_weighted={k:float(np.mean([means[d][k] for d in docs])) for k in ("em","f1")})
        result["per_document"][label] = means
    for metric in ("em","f1"):
        delta = np.array([result["per_document"]["wrong_document"][d][metric]-result["per_document"]["correct_document"][d][metric] for d in docs])
        result["paired_difference"][metric] = dict(wrong_minus_correct_equal_document_mean=float(delta.mean()),
            paired_document_bootstrap_percentile95=np.quantile(delta[index].mean(-1),[.025,.975]).tolist())
    result["uncertainty"] = dict(unit="original document, all its questions kept together",draws=draws,seed=620028,
        limitation="Eight documents; percentile interval does not include training-seed/model-pair variation")
    return result


def read_existing_records(folder, identity_hash, references, cases, tokenizer, stops, limit, checkpoint_hashes, selections):
    """Reject malformed or unexpected resume files before allocating models."""
    expected = {}
    for method in references:
        for case in cases:
            relative = Path(method)/(hashlib.sha256(case["example_id"].encode()).hexdigest()+".json")
            expected[relative] = (method,case)
    root=Path(folder)/"records";results={}
    for path in root.rglob("*.json"):
        relative=path.relative_to(root)
        if relative not in expected: raise ValueError("Unexpected wrong-document resume record")
        method,case=expected[relative]
        record=json.loads(path.read_text())
        validate_record(record,identity_hash,method,case,references[method][case["example_id"]],tokenizer,stops,limit,checkpoint_hashes.get(method),selections[method])
        results[(method,case["example_id"])]=record
    return results


def select_checkpoint(training, label):
    """Completed budget is distinct from the selected weights' update number."""
    if training.get("status")!="training_complete" or training.get("step")!=720 or training.get("models_unchanged") is not True:
        raise ValueError("Need the completed matched 720-update natural campaign")
    if label=="final":
        step=720;criterion="Fixed final update 720"
    elif label=="best":
        best=training.get("best",{})
        step=best.get("step");ce=best.get("validation_ce")
        if type(step) is not int or not 0<=step<=720 or not isinstance(ce,(int,float)) or not math.isfinite(ce) or ce<0:
            raise ValueError("Completed training summary lacks a valid CE-best selection")
        criterion="Common predeclared minimum equal-document validation gold-answer CE; selection uses validation"
    else:
        raise ValueError("Checkpoint must be final or best")
    return dict(label=label,selected_step=step,training_completed_step=720,criterion=criterion)


def panel_name(label, diagnostic_tag):
    if label not in ("final","best"): raise ValueError("Checkpoint must be final or best")
    return "natural-validation-wrong-document-"+label+"-"+diagnostic_tag


def load_reference(campaign, arm, cases, tokenizer, stops, limit, model_hashes, checkpoint_label="final"):
    identity_path=campaign/"identity.json";training_path=campaign/"summary.json"
    identity=json.loads(identity_path.read_text());training=json.loads(training_path.read_text())
    if identity["arm"] != arm: raise ValueError("Natural campaign arm differs")
    selection=select_checkpoint(training,checkpoint_label)
    if training.get("frozen_model_hashes") != list(model_hashes.values()): raise ValueError("Training frozen models differ")
    checkpoint=campaign/(checkpoint_label+".pt")
    saved=torch.load(checkpoint,map_location="cpu",weights_only=True,mmap=True)
    if saved["identity"] != identity or saved["step"] != selection["selected_step"]: raise ValueError("Selected checkpoint identity/update differs from training selection")
    del saved
    folder=campaign/("evaluate-validation-"+checkpoint_label)
    summary_path=folder/"summary.json";verification_path=campaign/"events.jsonl"
    summary=json.loads(summary_path.read_text())
    expected_summary=dict(checkpoint=checkpoint_label,step=selection["selected_step"],count=len(cases),split="validation")
    if summary.get("status")!="evaluation_complete" or any(summary.get(k)!=v for k,v in expected_summary.items()):
        raise ValueError("Correct-document reference is incomplete or differs from selected checkpoint label/update")
    events=[json.loads(line) for line in verification_path.read_text().splitlines() if line.strip()]
    attestations=[e for e in events if e.get("stage")=="evaluation_complete" and all(e.get(k)==v for k,v in expected_summary.items())]
    if not attestations or attestations[-1].get("models_unchanged") is not True:
        raise ValueError("Correct-document selected checkpoint lacks frozen evaluation-complete attestation")
    verification=attestations[-1]
    if verification.get("frozen_model_hashes") != list(model_hashes.values()): raise ValueError("Reference frozen models differ")
    expected={c["example_id"] for c in cases}
    actual={p.stem for p in folder.glob("*.json") if p.name != "summary.json"}
    if actual != expected: raise ValueError("Correct-document reference cohort differs")
    references={}
    provenance={str(p.relative_to(ROOT)):sha(p) for p in (identity_path,training_path,summary_path,verification_path,checkpoint)}
    for case in cases:
        path=folder/(case["example_id"]+".json");record=json.loads(path.read_text())
        if record.get("example_id")!=case["example_id"] or record.get("document_id")!=case["document_id"] or record.get("length_variant")!="natural":
            raise ValueError("Correct-reference original IDs differ")
        validate_generation(record,case["answers"],tokenizer,stops,limit)
        value=dict(record);value["path"]=str(path.relative_to(ROOT));value["sha256"]=sha(path)
        references[case["example_id"]]=value;provenance[str(path.relative_to(ROOT))]=value["sha256"]
    return identity, checkpoint, references, provenance, selection


def load_native_reference(folder, cases, tokenizer, stops, limit, manifest_sha, model_hashes):
    summary=json.loads((folder/"summary.json").read_text());identity=json.loads((folder/"identity.json").read_text())
    expected_ids={c["example_id"] for c in cases}
    expected=dict(status="complete",questions=len(cases),documents=len({c["document_id"] for c in cases}),conditions=3*len(cases))
    if any(summary.get(k)!=v for k,v in expected.items()) or summary.get("verification",{}).get("models_unchanged") is not True:
        raise ValueError("Fresh native-B correct-document reference incomplete")
    if (identity["manifest_sha256"]!=manifest_sha or summary["verification"]["before"]!=model_hashes or
        summary["verification"]["after"]!=model_hashes or summary.get("identity_sha256")!=digest(identity) or
        set(identity["selected_examples"])!=expected_ids or identity["max_new_tokens"]!=limit):
        raise ValueError("Native-B reference identity differs")
    paths=list((folder/"records").glob("*.json"));raw=[json.loads(p.read_text()) for p in paths]
    if len(raw)!=len(cases) or {r["example_id"] for r in raw}!=expected_ids:
        raise ValueError("Native-B reference coverage differs")
    provenance={str(p.relative_to(ROOT)):sha(p) for p in [folder/"summary.json",folder/"identity.json"]+paths}
    references={}
    for path,record in zip(paths,raw):
        case=next(c for c in cases if c["example_id"]==record["example_id"])
        conditions=record.get("conditions",[])
        matches=[r for r in conditions if r.get("method")=="native_B"]
        if (len(conditions)!=3 or {c.get("method") for c in conditions}!={"native_A","native_B","no_context_B"} or
            len(matches)!=1 or record["document_id"]!=case["document_id"] or record.get("identity_sha256")!=digest(identity) or
            matches[0].get("cache_is_none") is not False or matches[0].get("prefix_token_count")!=case["original_prefix_tokens"]):
            raise ValueError("Native-B reference condition differs")
        validate_generation(matches[0],case["answers"],tokenizer,stops,limit)
        references[case["example_id"]]=dict(matches[0],example_id=case["example_id"],document_id=case["document_id"],path=str(path.relative_to(ROOT)),sha256=sha(path))
    return references,provenance


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config",required=True)
    parser.add_argument("--tag",default="v1")
    parser.add_argument("--diagnostic-tag",default="v1")
    parser.add_argument("--checkpoint",choices=["final","best"],default="final")
    parser.add_argument("--arms",default=",".join(ARMS))
    parser.add_argument("--include-native-b",action="store_true")
    parser.add_argument("--donor-seed",type=int,default=620028)
    parser.add_argument("--prepare-only",action="store_true")
    parser.add_argument("--prepared-output")
    args=parser.parse_args()
    for label in (args.tag,args.diagnostic_tag):
        if not re.fullmatch("[A-Za-z0-9_-]+",label): raise ValueError("Use simple version tags")
    arms=args.arms.split(",")
    if not arms or len(set(arms))!=len(arms) or any(a not in ARMS for a in arms): raise ValueError("Choose unique natural lazy/dense arms")
    config_path=Path(args.config).resolve();config=json.loads(config_path.read_text())
    manifest=ROOT/config["natural_manifest"];rows=select_rows(read_rows(manifest))
    tok=AutoTokenizer.from_pretrained(BASE/"input-snapshot/models/target",local_files_only=True)
    donors=donor_map(rows,args.donor_seed);cases=prepare_cases(tok,rows,donors)
    token_files={str(p.relative_to(ROOT)):sha(p) for role in ("source","target")
        for p in (BASE/"input-snapshot/models"/role).iterdir()
        if p.name in {"tokenizer.json","tokenizer_config.json","special_tokens_map.json","vocab.json","merges.txt","config.json","generation_config.json"}}
    preparation=dict(kind="tokenizer-only wrong-document preparation; no model loaded",manifest_sha256=sha(manifest),
        donor_seed=args.donor_seed,donor_mapping=donors,examples=cases,helper_sha256=sha(Path(__file__)),
        questions=len(cases),documents=len(donors),literal_present_questions=sum(c["original_gold_literal_in_donor"] for c in cases),
        tokenizer_and_model_config_sha256=token_files,config_sha256=sha(config_path))
    if args.prepare_only:
        if not args.prepared_output: raise ValueError("--prepare-only requires --prepared-output")
        path=Path(args.prepared_output)
        if path.exists() and json.loads(path.read_text())!=preparation: raise FileExistsError("Refusing to overwrite changed preparation")
        atomic_json(path,preparation)
        print(json.dumps(dict(prepared_output=str(path),questions=len(cases),documents=len(donors),literal_present_questions=preparation["literal_present_questions"])))
        return
    limit=config["evaluation"]["max_new_tokens"]
    if limit!=64: raise ValueError("This matched natural diagnostic requires the frozen 64-token cap")
    stops=[151645,151643]
    # Preflight all complete references/checkpoints before model allocation.
    checkpoints={};references={};training_identities={};selections={};provenance={str(manifest.relative_to(ROOT)):sha(manifest),str(config_path.relative_to(ROOT)):sha(config_path)}
    provenance.update(token_files)
    for arm in arms:
        campaign=ROOT/config["root"]/"campaigns"/(arm+"-"+args.tag)
        training_identities[arm],checkpoints[arm],references[arm],inputs,selections[arm]=load_reference(campaign,arm,cases,tok,stops,limit,MODEL_HASHES,args.checkpoint)
        if training_identities[arm]["config"]!=config or training_identities[arm]["manifest_sha256"]!=sha(manifest):
            raise ValueError("Wrong-document configuration/manifest differs from training")
        provenance.update(inputs)
    if len(arms)==2:
        paths=[ROOT/config["root"]/"campaigns"/(arm+"-"+args.tag)/"executed-schedule.json" for arm in arms]
        schedules=[json.loads(p.read_text()) for p in paths]
        if len(schedules[0])!=720 or schedules[0]!=schedules[1]: raise ValueError("Natural arms do not have identical 720-update schedules")
        provenance.update({str(p.relative_to(ROOT)):sha(p) for p in paths})
    if args.include_native_b:
        folder=ROOT/config["root"]/"control-panels/natural-validation-fresh-natural-v1"
        references["native_B"],inputs=load_native_reference(folder,cases,tok,stops,limit,sha(manifest),MODEL_HASHES)
        selections["native_B"]=dict(label="native",selected_step=None,training_completed_step=None,criterion="Frozen native B; no adapter checkpoint")
        provenance.update(inputs)
    code=[Path(__file__),ROOT/"scripts/run_autoresearch_qa.py",ROOT/"scripts/autoresearch_dense_reader.py",
          ROOT/"scripts/qa_lazy_reader.py",ROOT/"scripts/run_no_distillation_comparison.py",
          ROOT/"scripts/no_distillation_chunked_reader.py",ROOT/"scripts/run_lazy_qa_gate.py",
          ROOT/"src/cis6200_llm_research/handoff/architecture_routed_lazy.py",ROOT/"src/cis6200_llm_research/handoff/models.py",
          ROOT/"src/cis6200_llm_research/handoff/data.py",ROOT/"src/cis6200_llm_research/handoff/baselines.py",
          ROOT/"src/cis6200_llm_research/handoff/common.py"]
    identity=dict(arms=arms,tag=args.tag,diagnostic_tag=args.diagnostic_tag,methods=list(references),requested_checkpoint=args.checkpoint,
        donor_seed=args.donor_seed,donor_mapping=donors,prepared_cases_sha256=digest(cases),max_new_tokens=limit,
        checkpoint_sha256={k:sha(v) for k,v in checkpoints.items()},checkpoint_selection=selections,input_sha256=provenance,
        expected_model_hashes=MODEL_HASHES,generation_eos_token_ids=stops,code={str(p.relative_to(ROOT)):sha(p) for p in code},
        reference_linkage="Correct references identify frozen run, checkpoint label and selected update via phase-local summary plus matching frozen completion event; original records do not embed a checkpoint SHA. Their exact bytes and current selected checkpoint bytes are pinned here and checked unchanged.",
        interpretation="Wrong versus correct document context dependence; donor length/positions may differ; not semantic causality")
    ih=digest(identity)
    folder=ROOT/config["root"]/"context-panels"/panel_name(args.checkpoint,args.diagnostic_tag)
    if (folder/"identity.json").exists() and json.loads((folder/"identity.json").read_text())!=identity: raise ValueError("Identity changed; choose another diagnostic tag")
    atomic_json(folder/"identity.json",identity);atomic_json(folder/"prepared-examples.json",preparation)
    existing=read_existing_records(folder,ih,references,cases,tok,stops,limit,identity["checkpoint_sha256"],selections)
    for p in code:
        destination=folder/"code"/p.relative_to(ROOT)
        if destination.exists() and sha(destination)!=sha(p): raise ValueError("Frozen source snapshot changed")
        destination.parent.mkdir(parents=True,exist_ok=True)
        if not destination.exists(): destination.write_bytes(p.read_bytes())
    def event(stage,**values):
        value=dict(stage=stage,utc=time.strftime("%Y-%m-%dT%H:%M:%SZ",time.gmtime()),**values)
        atomic_json(folder/"status.json",value)
        with (folder/"events.jsonl").open("a") as f:f.write(json.dumps(value)+"\n")
        print(json.dumps(value),flush=True)
    lock=(ROOT/"results/handoff/.compute.lock").open("a")
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    try:
        event("compute_lock_acquired")
        torch.set_num_threads(4)
        models={role:freeze(AutoModelForCausalLM.from_pretrained(BASE/"input-snapshot/models"/role,
            local_files_only=True,trust_remote_code=False,dtype=torch.float32,attn_implementation="sdpa").to(config["device"])) for role in ("source","target")}
        before={k:parameter_hash(v) for k,v in models.items()}
        if before!=MODEL_HASHES or any(stop_ids(m)!=sorted(stops) for m in models.values()): raise ValueError("Frozen model/stop policy differs")
        atomic_json(folder/"environment.json",dict(python=sys.version,torch=torch.__version__,
            transformers=version("transformers"),device=config["device"],frozen_model_hashes=before,generation_eos_token_ids=stops))
        source_cache=SourceCache(models["source"],config["training"]["cpu_cache_bytes"])
        results={};adapter_guards={}
        with torch.no_grad():
            for method in references:
                bridge=reader=None
                if method!="native_B":
                    bridge,reader,_=make_bridge(method,models["source"],models["target"],config)
                    payload=torch.load(checkpoints[method],map_location="cpu",weights_only=True,mmap=True)
                    if payload["identity"]!=training_identities[method] or payload["step"]!=selections[method]["selected_step"]: raise ValueError("Checkpoint changed after preflight")
                    bridge.load_state_dict(payload["state"]);del payload
                    bridge.eval().requires_grad_(False);adapter_before=parameter_hash(bridge)
                current=[]
                for case in cases:
                    reference=references[method][case["example_id"]]
                    path=folder/"records"/method/(hashlib.sha256(case["example_id"].encode()).hexdigest()+".json")
                    cp_sha=identity["checkpoint_sha256"].get(method)
                    if (method,case["example_id"]) in existing:
                        record=existing[(method,case["example_id"])]
                    else:
                        if reader:reader.clear()
                        if method=="native_B":
                            cache=prefill(models["target"],case["prefix_ids"])
                            prediction,tokens,_,timing=native_generate(models["target"],tok,case["suffix_ids"],cache,limit)
                            del cache
                        else:
                            source=source_cache.get(case)
                            state=bridge.compile(source,models["source"],models["target"],case["prefix_ids"])
                            prediction,tokens,_,timing=generate_lazy(bridge,models["target"],tok,case["suffix_ids"],state,limit)
                            del source,state
                        valid=bool(tokens and tokens[-1] in stops)
                        record=dict(identity_sha256=ih,method=method,condition="wrong_document_cache",
                            **{k:case[k] for k in ("example_id","document_id","donor_document_id","case_sha256",
                                "original_context_sha256","donor_context_sha256","original_prefix_tokens","donor_prefix_tokens",
                                "canonical_combined_prompt_sha256","original_gold_literal_in_donor")},
                            correct_reference_sha256=reference["sha256"],checkpoint_sha256=cp_sha,
                            checkpoint_label=selections[method]["label"],selected_checkpoint_step=selections[method]["selected_step"],
                            training_completed_step=selections[method]["training_completed_step"],
                            prediction=prediction,token_ids=tokens,answers=case["answers"],valid_termination=valid,
                            cap_stop=not valid,generation_eos_token_ids=stops,timing=timing,**score(prediction,case["answers"]))
                        validate_record(record,ih,method,case,reference,tok,stops,limit,cp_sha,selections[method]);atomic_json(path,record)
                    current.append(record)
                    event("case_complete",method=method,completed=len(current),total=len(cases),example_id=case["example_id"])
                    gc.collect()
                    if models["target"].device.type=="mps":torch.mps.empty_cache()
                results[method]=current
                if bridge:
                    after=parameter_hash(bridge)
                    adapter_guards[method]=dict(before=adapter_before,after=after,unchanged=adapter_before==after)
                    if after!=adapter_before: raise RuntimeError("Wrong-document inference changed adapter")
                    reader.clear();del bridge,reader
        after={k:parameter_hash(v) for k,v in models.items()}
        unchanged_inputs=all(sha(ROOT/p)==h for p,h in provenance.items())
        unchanged_code=all(sha(ROOT/p)==h for p,h in identity["code"].items())
        verification=dict(models_unchanged=before==after,before=before,after=after,
            adapters=adapter_guards,inputs_unchanged=unchanged_inputs,code_unchanged=unchanged_code)
        atomic_json(folder/"frozen-verification.json",verification)
        if not verification["models_unchanged"] or not unchanged_inputs or not unchanged_code: raise RuntimeError("Frozen inputs/models/code changed")
        if any(len(v)!=len(cases) for v in results.values()) or set(results)!=set(references): raise RuntimeError("Wrong-document coverage incomplete")
        completed=read_existing_records(folder,ih,references,cases,tok,stops,limit,identity["checkpoint_sha256"],selections)
        if len(completed)!=len(cases)*len(references): raise RuntimeError("Saved wrong-document record coverage incomplete")
        quality={method:summarize(list(references[method].values()),values) for method,values in results.items()}
        atomic_json(folder/"summary.json",dict(status="complete",identity_sha256=ih,questions=len(cases),documents=len(donors),
            methods=list(results),conditions=sum(len(v) for v in results.values()),quality=quality,verification=verification,
            requested_checkpoint=args.checkpoint,checkpoint_selection=selections,
            donor_mapping=donors,literal_present_questions=preparation["literal_present_questions"],final_holdout_used=False,
            labels=dict(quality="EM and word-overlap F1 against original-document answers",intervention=identity["interpretation"],
                        timing="Generation timing only; not a deployment benchmark",reference_linkage=identity["reference_linkage"])))
        event("complete",methods=list(results),conditions=sum(len(v) for v in results.values()))
    except BaseException as exc:
        event("interrupted",error=repr(exc));raise
    finally:
        fcntl.flock(lock,fcntl.LOCK_UN);lock.close()


if __name__=="__main__":main()
