"""Bounded same-checkpoint current/cap0 gradient replay. Never takes optimizer steps.

CLI execution loads frozen LMs under the compute lock; importing or testing pure
helpers does not. Only training-manifest examples are allowed for recipe diagnosis.
"""
import argparse
from collections import Counter,defaultdict
import fcntl
import gc
import json
import math
from pathlib import Path
import random
import re
import shutil
import time

ROOT=Path(__file__).resolve().parents[1]


def select_examples(rows,example_ids=None,max_examples=3):
    train=[r for r in rows if r["split"]=="train" and r.get("answerable",True)]
    byid={r["example_id"]:r for r in train}
    if not 1<=max_examples<=12:raise ValueError("max_examples must be1..12")
    if example_ids:
        if len(example_ids)!=len(set(example_ids)) or len(example_ids)>max_examples:
            raise ValueError("Duplicate IDs or selection exceeds max_examples")
        if any(key not in byid for key in example_ids):
            raise ValueError("Replay may select only answerable training examples")
        return [byid[key] for key in example_ids]
    documents=sorted({r["document_id"] for r in train})
    if not documents:raise ValueError("No training examples")
    selected=sorted((r for r in train if r["document_id"]==documents[0]),key=lambda r:r["length_variant"])
    if [r["length_variant"] for r in selected]!=[256,2048,4096] or len(selected)>max_examples:
        raise ValueError("Default replay needs one paired family at256/2048/4096")
    return selected


def inactive_score_summary(query,source_key,routes,source_heads,key_maps,key_bias,native_key,*,
                           query_positions,query_index,scaling=None,gates=None,
                           prefix_positions=None,native_positions=None):
    """Reconstruct first-answer scores without modifying the actual reader graph."""
    import torch
    with torch.no_grad():
        b,hq,t,d=query.shape;h,e=source_heads.shape;g=hq//h;n=source_key.shape[-2];r=native_key.shape[-2]
        if not 0<=query_index<t:raise ValueError("Selected query index out of range")
        q=query.detach()[:,:,query_index:query_index+1].reshape(b,h,g,1,d)*(d**-.5 if scaling is None else scaling)
        sk=source_key.detach()[:,source_heads]
        pulled=torch.einsum("bhgtd,hesd->bhegts",q,key_maps.detach())
        scores=torch.einsum("bhegtd,bhend->bhegtn",pulled,sk)
        scores=scores+torch.einsum("bhgtd,hed->bhegt",q,key_bias.detach())[...,None]
        qp=query_positions[None].expand(b,-1) if query_positions.ndim==1 else query_positions
        qp=qp[:,query_index:query_index+1]
        pp=torch.arange(n,device=q.device) if prefix_positions is None else prefix_positions.to(q.device)
        visible=pp[None,None,:]<=qp[:,:,None]
        scores=scores.masked_fill(~visible[:,None,None,None],-torch.inf)
        gate=(torch.nn.functional.one_hot(routes.long(),e) if gates is None else gates.detach()).permute(0,1,3,2)[:,:,:,None,None,:]
        shift=scores.masked_fill(gate==0,-torch.inf).amax(-1).amax(2)
        if r:
            ns=torch.einsum("bhgtd,bhrd->bhgtr",q,native_key.detach())
            np=torch.arange(n,n+r,device=q.device) if native_positions is None else native_positions.to(q.device)
            ns=ns.masked_fill(~(np[None,None,:]<=qp[:,:,None])[:,None,None],-torch.inf)
            shift=torch.maximum(shift,ns.amax(-1))
        if not torch.isfinite(shift).all():raise RuntimeError("Nonfinite selected-score shift")
        relative=scores-shift[:,:,None,:,:,None]
        inactive=((gate==0)&visible[:,None,None,None]).expand_as(relative)
        count=int(inactive.sum().cpu())
        nonfinite=int((inactive&~torch.isfinite(relative)).sum().cpu())
        finite=inactive&torch.isfinite(relative)
        maximum=float(relative.masked_fill(~finite,-torch.inf).amax().cpu()) if bool(finite.any()) else None
        cap=math.log(torch.finfo(scores.dtype).max)/4
        above_current=int((inactive&(relative>cap)).sum().cpu())
        above_zero=int((inactive&(relative>0)).sum().cpu())
        return dict(query_index=query_index,query_count=1,prefix_positions=n,
            query_heads=hq,target_kv_heads=h,experts=e,score_dtype=str(scores.dtype),
            inactive_visible_attention_terms=count,nonfinite_inactive_terms=nonfinite,
            current_inactive_cap=cap,above_current_cap_terms=above_current,above_zero_cap_terms=above_zero,
            above_current_cap_fraction=above_current/count if count else None,
            above_zero_cap_fraction=above_zero/count if count else None,
            maximum_finite_inactive_relative_score=maximum,
            maximum_current_inactive_exponential=math.exp(min(maximum,cap)) if maximum is not None else None,
            coverage="Reconstructed potential inactive attention terms for the first-answer query only; not gradient attribution.")


class DiagnosticReader:
    """Count backward replay separately; reconstruct scores only on first forward."""
    def __init__(self,reader,bridge,query_index):
        self.reader=reader;self.query_index=query_index;self.phase="forward"
        self.layers={int(bridge.key_maps[l].data_ptr()):l for l in range(bridge.target_layers)}
        self.calls=defaultdict(Counter);self.statistics={}

    def __call__(self,*args,**kwargs):
        layer=self.layers.get(int(args[5].data_ptr()))
        if layer is None:raise RuntimeError("Reader layer not identified")
        self.calls[self.phase][layer]+=1
        if self.phase=="forward" and layer not in self.statistics:
            self.statistics[layer]=inactive_score_summary(args[0],args[1],args[3],args[4],args[5],args[6],args[9],
                query_positions=kwargs["query_positions"],query_index=self.query_index,
                scaling=kwargs.get("scaling"),gates=kwargs.get("gates"),
                prefix_positions=kwargs.get("prefix_positions"),native_positions=kwargs.get("native_positions"))
        return self.reader(*args,**kwargs)

    def result(self):
        return dict(first_answer_forward_layers={str(k):v for k,v in sorted(self.statistics.items())},
            reader_entry_counts={phase:{str(k):v for k,v in sorted(counts.items())} for phase,counts in self.calls.items()},
            coverage="One reconstructed first-answer score summary per layer in forward phase. Backward checkpoint re-entry is counted but excluded from cap-hit denominators.")

    def clear(self):self.reader.clear()


def _sufficient_metrics(values):
    a,b,dot,difference,count=values
    na,nb=math.sqrt(max(0.,a)),math.sqrt(max(0.,b))
    return dict(current_norm=na,cap0_norm=nb,difference_norm=math.sqrt(max(0.,difference)),
        symmetric_relative_difference=math.sqrt(max(0.,difference))/max(na,nb,1e-30),
        cosine=max(-1.,min(1.,dot/(na*nb))) if na and nb else None,coordinates=int(count))


def compare_gradients(baseline,module,chunk_elements=262144):
    """Keep one CPU baseline; transfer candidate parameters one at a time."""
    import torch
    from autoresearch_gradient_audit import parameter_groups
    if not 1<=chunk_elements<=1048576:raise ValueError("Invalid gradient chunk budget")
    names={name:p for name,p in module.named_parameters() if p.requires_grad}
    if set(names)!=set(baseline):raise ValueError("Gradient coverage differs")
    labels=parameter_groups(baseline)
    total=defaultdict(lambda:[0.,0.,0.,0.,0])
    layers=defaultdict(lambda:defaultdict(lambda:[0.,0.,0.,0.,0]))
    parameters={}
    for name,p in names.items():
        if p.grad is None:raise RuntimeError("Missing gradient: "+name)
        a=baseline[name]
        if a.device.type!="cpu":raise ValueError("Baseline gradient must reside on CPU")
        b=p.grad.detach().cpu()
        if a.shape!=b.shape:raise ValueError("Gradient shape differs")
        local=[0.,0.,0.,0.,0]
        for layer,(x,y) in enumerate(zip(a,b)):
            x=x.reshape(-1);y=y.reshape(-1);parts=[0.,0.,0.,0.,0]
            for start in range(0,x.numel(),chunk_elements):
                xx=x[start:start+chunk_elements].double();yy=y[start:start+chunk_elements].double()
                if not torch.isfinite(xx).all() or not torch.isfinite(yy).all():
                    raise RuntimeError("Nonfinite gradient")
                value=[float(xx.square().sum()),float(yy.square().sum()),float((xx*yy).sum()),
                       float((xx-yy).square().sum()),xx.numel()]
                for i,item in enumerate(value):parts[i]+=item
            for i,item in enumerate(parts):
                local[i]+=item;total[labels[name]][i]+=item;layers[layer][labels[name]][i]+=item
        parameters[name]=_sufficient_metrics(local)
        del b
    return dict(groups={k:_sufficient_metrics(v) for k,v in total.items()},
                layers={str(layer):{k:_sufficient_metrics(v) for k,v in groups.items()} for layer,groups in layers.items()},
                parameters=parameters,chunk_elements=chunk_elements,
                storage="One full CPU baseline gradient snapshot; candidate copied one parameter at a time; chunked float64 reductions on CPU. No gradient tensors written.")


def logit_parity(current,cap0,loss_current,loss_cap0):
    a=current.double();b=cap0.double()
    if a.shape!=b.shape:raise ValueError("Logit shape differs")
    p=a.log_softmax(-1);q=b.log_softmax(-1)
    result=dict(loss_current=loss_current,loss_cap0=loss_cap0,loss_abs_difference=abs(loss_current-loss_cap0),
        max_logit_abs_difference=float((a-b).abs().max()),mean_logit_abs_difference=float((a-b).abs().mean()),
        mean_kl_current_to_cap0=float((p.exp()*(p-q)).sum(-1).mean()),
        argmax_agreement=float((a.argmax(-1)==b.argmax(-1)).double().mean()))
    result["forward_parity_guard_passed"]=(result["max_logit_abs_difference"]<=.03 and
        result["mean_kl_current_to_cap0"]<=1e-5 and result["loss_abs_difference"]<=1e-4)
    return result


def validate_saved_case(value,identity_digest,row,label,expected_layers=None):
    if value.get("identity_sha256")!=identity_digest or value.get("example_id")!=row["example_id"] or value.get("checkpoint_label")!=label:
        raise ValueError("Saved replay identity/row/checkpoint differs")
    if value.get("optimizer_steps")!=0 or not value.get("adapter_unchanged"):
        raise ValueError("Saved replay is not verified no-update execution")
    if not value.get("adapter_hash_before") or value["adapter_hash_before"]!=value.get("adapter_hash_after"):
        raise ValueError("Saved adapter hashes differ or are missing")
    if not value.get("logit_parity",{}).get("forward_parity_guard_passed"):
        raise ValueError("Saved replay failed hard forward parity")
    groups=value.get("gradient_comparison",{}).get("groups",{})
    if set(groups)!={"key","value","router"}:
        raise ValueError("Saved replay gradient groups incomplete")
    for group in groups.values():
        if group.get("coordinates",0)<=0 or any(not math.isfinite(group.get(key,float("nan"))) or group[key]<0
                for key in ("current_norm","cap0_norm","difference_norm","symmetric_relative_difference")):
            raise ValueError("Saved gradient statistics invalid")
    for mode in ("current","cap0"):
        diagnostics=value.get(mode,{}).get("diagnostics",{})
        layers=diagnostics.get("first_answer_forward_layers",{})
        if not layers or (expected_layers is not None and set(layers)!={str(i) for i in range(expected_layers)}):
            raise ValueError("Saved first-answer diagnostic coverage incomplete")


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config",required=True)
    parser.add_argument("--arm",choices=("lazy_short","lazy_mixed"),default="lazy_mixed")
    parser.add_argument("--tag",default="v1")
    parser.add_argument("--checkpoint",default="final")
    parser.add_argument("--include-initial",action="store_true")
    parser.add_argument("--example-ids",nargs="+")
    parser.add_argument("--max-examples",type=int,default=3)
    parser.add_argument("--gradient-chunk-elements",type=int,default=262144)
    args=parser.parse_args()
    if not re.fullmatch(r"[A-Za-z0-9_.-]+",args.tag):raise ValueError("Unsafe campaign tag")
    from run_autoresearch_qa import read_rows,make_bridge,gold_objective
    from run_no_distillation_comparison import (
        BASE,atomic_json,freeze,prefill,parameter_hash,torch,AutoModelForCausalLM,synchronize,
    )
    from evaluate_autoresearch_multifact import checkpoint_path,verify_checkpoint_metadata,digest_file,stable_digest
    from run_lazy_qa_gate import cpu_tree
    from qa_lazy_reader import QALazyAttention as CurrentReader
    from qa_lazy_reader_cap0 import QALazyAttention as Cap0Reader
    import cis6200_llm_research.handoff.architecture_routed_lazy as implementation
    config=json.loads(Path(args.config).read_text())
    manifest=ROOT/config["synthetic_manifest"]
    rows=select_examples(read_rows(manifest),args.example_ids,args.max_examples)
    campaign=ROOT/config["root"]/"campaigns"/f"{args.arm}-{args.tag}"
    campaign_identity=json.loads((campaign/"identity.json").read_text())
    environment=json.loads((campaign/"environment.json").read_text())
    selected_path=checkpoint_path(campaign,args.checkpoint)
    initial_path=ROOT/config["initial_lazy"]
    selection=stable_digest([r["example_id"] for r in rows])[:12]
    output=ROOT/config["root"]/"gradient-replay"/f"{args.arm}-{args.tag}-{args.checkpoint}-{selection}{'-with-initial' if args.include_initial else ''}"
    code=[Path(__file__),ROOT/"scripts/qa_lazy_reader_cap0.py",ROOT/"scripts/autoresearch_gradient_audit.py",
          ROOT/"scripts/evaluate_autoresearch_multifact.py",ROOT/"scripts/autoresearch_multifact_data.py"]
    code.extend(ROOT/path for path in campaign_identity["code"] if ROOT/path not in code)
    identity=dict(schema=1,arm=args.arm,tag=args.tag,checkpoint=args.checkpoint,
        checkpoint_sha256=digest_file(selected_path),initial_sha256=digest_file(initial_path),
        campaign_identity_sha256=digest_file(campaign/"identity.json"),
        campaign_environment_sha256=digest_file(campaign/"environment.json"),
        manifest_sha256=digest_file(manifest),example_ids=[r["example_id"] for r in rows],
        include_initial=args.include_initial,gradient_chunk_elements=args.gradient_chunk_elements,
        optimizer_steps=0,config=config,code={str(p.relative_to(ROOT)):digest_file(p) for p in code},
        diagnostics="First-answer query reconstructed scores per layer; forward-only denominators; checkpoint backward entries counted separately.")
    for path,expected in campaign_identity["code"].items():
        if identity["code"][path]!=expected:raise RuntimeError("Training dependency drift: "+path)
    identity_digest=stable_digest(identity)
    output.mkdir(parents=True,exist_ok=True)
    if (output/"identity.json").exists() and json.loads((output/"identity.json").read_text())!=identity:
        raise RuntimeError("Replay identity changed")
    atomic_json(output/"identity.json",identity)
    for path in code:
        target=output/"code"/path.relative_to(ROOT);target.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(path,target)
    def event(stage,**values):
        value=dict(utc=time.strftime("%Y-%m-%dT%H:%M:%SZ",time.gmtime()),stage=stage,**values)
        with (output/"events.jsonl").open("a") as stream:stream.write(json.dumps(value,allow_nan=False)+"\n")
        atomic_json(output/"status.json",value);print(json.dumps(value),flush=True)
    lock=(ROOT/"results/handoff/.compute.lock").open("a")
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    original_reader=None
    try:
        event("compute_lock_acquired",optimizer_steps=0)
        torch.set_num_threads(4);torch.manual_seed(config["seed"]);random.seed(config["seed"])
        models=[freeze(AutoModelForCausalLM.from_pretrained(BASE/"input-snapshot/models"/role,
            local_files_only=True,dtype=torch.float32,attn_implementation="sdpa").to(config["device"])) for role in ("source","target")]
        a,b=models;models_before=[parameter_hash(m) for m in models]
        if models_before!=environment["frozen_model_hashes"] or torch.__version__!=environment["torch"]:
            raise RuntimeError("Model/runtime drift from training environment")
        bridge,initial_reader,_=make_bridge(args.arm,a,b,config)
        original_reader=implementation.lazy_affine_attention
        chosen=torch.load(selected_path,map_location="cpu",weights_only=True,mmap=True)
        verify_checkpoint_metadata(chosen,campaign_identity,args.arm,args.tag,config,args.checkpoint)
        stages=[("selected",chosen["step"],chosen["state"])]
        initial=None
        if args.include_initial:
            initial=torch.load(initial_path,map_location="cpu",weights_only=True,mmap=True)
            stages.insert(0,("initial_mse",0,initial["state"]))
        expected={(r["example_id"],label) for r in rows for label,_,_ in stages}
        saved={};case_folder=output/"cases";case_folder.mkdir(exist_ok=True)
        for path in case_folder.glob("*.json"):
            value=json.loads(path.read_text());key=(value.get("example_id"),value.get("checkpoint_label"))
            if key not in expected or key in saved:raise ValueError("Unexpected/duplicate saved replay case")
            row=next(r for r in rows if r["example_id"]==key[0]);validate_saved_case(value,identity_digest,row,key[1],bridge.target_layers);saved[key]=value
        source_prefills=0
        for row in rows:
            pending=[stage for stage in stages if (row["example_id"],stage[0]) not in saved]
            if not pending:continue
            with torch.no_grad():source=prefill(a,row["prefix_ids"])
            source_prefills+=1
            for label,step,state in pending:
                bridge.load_state_dict(state);bridge.train();bridge.requires_grad_(True);bridge.zero_grad(set_to_none=True)
                adapter_before=parameter_hash(bridge)
                records={};baseline=None
                for mode,klass in (("current",CurrentReader),("cap0",Cap0Reader)):
                    bridge.zero_grad(set_to_none=True)
                    diagnostic=DiagnosticReader(klass(),bridge,len(row["suffix_ids"])-1)
                    implementation.lazy_affine_attention=diagnostic
                    synchronize(b.device);begun=time.perf_counter()
                    loss,logits=gold_objective(bridge,a,b,row,source)
                    if not torch.isfinite(loss):raise RuntimeError("Nonfinite replay loss")
                    record=dict(loss=float(loss.detach().cpu()),logits=logits.detach().float().cpu())
                    diagnostic.phase="backward_recompute"
                    loss.backward();synchronize(b.device)
                    record.update(seconds=time.perf_counter()-begun,diagnostics=diagnostic.result())
                    if set(diagnostic.statistics)!=set(range(bridge.target_layers)):
                        raise RuntimeError("First-answer layer diagnostic coverage incomplete")
                    if mode=="current":
                        baseline={}
                        for name,p in bridge.named_parameters():
                            if p.requires_grad:
                                if p.grad is None:raise RuntimeError("Missing current gradient: "+name)
                                baseline[name]=p.grad.detach().cpu().clone()
                    else:
                        comparison=compare_gradients(baseline,bridge,args.gradient_chunk_elements)
                    records[mode]=record
                    del loss,logits
                    diagnostic.clear()
                parity=logit_parity(records["current"]["logits"],records["cap0"]["logits"],records["current"]["loss"],records["cap0"]["loss"])
                adapter_after=parameter_hash(bridge)
                value=dict(identity_sha256=identity_digest,example_id=row["example_id"],document_id=row["document_id"],
                    length_variant=row["length_variant"],checkpoint_label=label,qa_update_step=step,
                    prefix_token_sha256=stable_digest(row["prefix_ids"]),gold_ids=row["gold_ids"],
                    optimizer_steps=0,adapter_unchanged=adapter_before==adapter_after,
                    adapter_hash_before=adapter_before,adapter_hash_after=adapter_after,
                    logit_parity=parity,gradient_comparison=comparison,
                    current=dict(loss=records["current"]["loss"],seconds=records["current"]["seconds"],diagnostics=records["current"]["diagnostics"]),
                    cap0=dict(loss=records["cap0"]["loss"],seconds=records["cap0"]["seconds"],diagnostics=records["cap0"]["diagnostics"]))
                try:
                    validate_saved_case(value,identity_digest,row,label,bridge.target_layers)
                except Exception:
                    atomic_json(output/"failed-cases"/f"{row['example_id']}--{label}.json",value)
                    raise
                atomic_json(case_folder/f"{row['example_id']}--{label}.json",value)
                saved[(row["example_id"],label)]=value
                event("case_complete",example_id=row["example_id"],checkpoint_label=label,length_variant=row["length_variant"],
                    completed=len(saved),expected=len(expected),gradient_groups=comparison["groups"],logit_parity=parity)
                del records,baseline,comparison,value,record
                bridge.zero_grad(set_to_none=True);gc.collect();torch.mps.empty_cache()
            del source
            gc.collect();torch.mps.empty_cache()
        # Strict persisted coverage, not a count of successful loop iterations.
        reread={}
        for path in case_folder.glob("*.json"):
            value=json.loads(path.read_text());key=(value.get("example_id"),value.get("checkpoint_label"))
            if key not in expected or key in reread:raise ValueError("Unexpected saved replay coverage")
            row=next(r for r in rows if r["example_id"]==key[0]);validate_saved_case(value,identity_digest,row,key[1],bridge.target_layers);reread[key]=value
        if not expected or set(reread)!=expected:raise RuntimeError("Incomplete replay coverage")
        models_after=[parameter_hash(m) for m in models]
        inputs_unchanged=(digest_file(selected_path)==identity["checkpoint_sha256"] and digest_file(initial_path)==identity["initial_sha256"]
            and digest_file(manifest)==identity["manifest_sha256"]
            and digest_file(campaign/"identity.json")==identity["campaign_identity_sha256"]
            and digest_file(campaign/"environment.json")==identity["campaign_environment_sha256"]
            and all(digest_file(ROOT/path)==sha for path,sha in identity["code"].items()))
        if models_before!=models_after or not inputs_unchanged:raise RuntimeError("Frozen models/inputs/code changed")
        verification=dict(models_unchanged=True,frozen_model_hashes=models_after,all_case_adapters_unchanged=True,
            inputs_and_code_unchanged=True,optimizer_steps=0,verified_cases=len(reread),expected_cases=len(expected))
        atomic_json(output/"frozen-verification.json",verification)
        atomic_json(output/"summary.json",dict(status="complete",identity_sha256=identity_digest,
            verification=verification,examples=len(rows),checkpoint_stages=[label for label,_,_ in stages],
            source_prefills_this_attempt=source_prefills,cases=[str(p.relative_to(output)) for p in sorted(case_folder.glob("*.json"))],
            output_budget="No full logits/gradients/caches written. One~114MiB CPU gradient baseline, one candidate parameter at a time, bounded CPU chunks.",
            interpretation="No optimizer steps or accuracy evaluation. Score cap-hit fractions cover reconstructed first-answer potential inactive terms, not fractions of parameter gradient."))
        event("complete",verified_cases=len(reread),optimizer_steps=0)
    except BaseException as exc:
        event("interrupted",error=repr(exc));raise
    finally:
        if original_reader is not None:implementation.lazy_affine_attention=original_reader
        lock.close()


if __name__=="__main__":main()

