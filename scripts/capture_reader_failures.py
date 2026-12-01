"""Bounded forward-only state capture. Never fits/selects a checkpoint.

Uses the exact hard-routed cache materialization only for diagnosis; validates
its logits against the deployed lazy reader. All methods see identical forced
tokens, allowing aligned layer comparisons before free generation diverges.
"""
import fcntl
import json
from pathlib import Path
import sys
import time
import shutil
import torch
from torch.nn import functional as F

from run_no_distillation_comparison import (
    ROOT, BASE, METHODS, make_module, sha, save_pt, AutoConfig,
    AutoModelForCausalLM, AutoTokenizer, freeze, prefill, continue_logits,
    native_generate, atomic_json, parameter_hash,
)
from cis6200_llm_research.handoff.models import rotate, unpack
from cis6200_llm_research.handoff.architecture_routed_lazy import RoutedLazyBridge

CAMPAIGN=ROOT/'results/comparisons/20261124-no-distillation-matched-blocked'
OUT=ROOT/'results/diagnostics/20261124-reader-states'


def materialize(bridge,state):
    result=[]
    for l in range(bridge.target_layers):
        sk,sv=state.source_cache[int(bridge.source_layer_ids[l])]
        routes=state.routes[l].long()
        h=bridge.target_heads
        k=torch.empty(sk.shape[0],h,sk.shape[-2],bridge.target_dim,device=sk.device)
        v=torch.empty_like(k)
        for j in range(h):
            for e in range(bridge.experts):
                ix=torch.nonzero(routes[0,j]==e,as_tuple=False).flatten()
                sh=int(bridge.expert_source_heads[l,j,e])
                k[0,j,ix]=sk[0,sh,ix]@bridge.key_maps[l,j,e]+bridge.key_bias[l,j,e]
                v[0,j,ix]=sv[0,sh,ix]@bridge.value_maps[l,j,e]+bridge.value_bias[l,j,e]
        result.append((k,v))
    return tuple(result)


def weights(q,k,positions,scale):
    # CPU diagnostic only; native GQA grouping and absolute causal positions.
    k=k.repeat_interleave(q.shape[1]//k.shape[1],dim=1)
    s=q@k.transpose(-1,-2)*scale
    allowed=torch.arange(k.shape[-2])[None,:]<=positions[:,None]
    return s.masked_fill(~allowed[None,None],-torch.inf).softmax(-1)


def metrics(x,y):
    return dict(cosine=float(F.cosine_similarity(x.flatten().double(),y.flatten().double(),dim=0)),
                norm_ratio=float(y.double().norm()/x.double().norm().clamp_min(1e-12)),
                relative_mse=float((x.double()-y.double()).square().mean()/x.double().square().mean().clamp_min(1e-12)))


def capture(b,ids,cache,selected,evidence,full_weights):
    records=[{} for _ in b.model.layers];handles=[]
    def hook(l,key,pre=False):
        def receive(module,args,out=None):
            value=args[0] if pre else out
            if isinstance(value,tuple):value=value[0]
            records[l][key]=value.detach().cpu()
        return receive
    for l,layer in enumerate(b.model.layers):
        handles.extend([
            layer.self_attn.q_norm.register_forward_hook(hook(l,'q_norm')),
            layer.self_attn.register_forward_pre_hook(lambda m,a,kw,_l=l: records[_l].update(
                attention_input=kw['hidden_states'].detach().cpu()),with_kwargs=True),
            layer.self_attn.o_proj.register_forward_pre_hook(hook(l,'readout',True)),
            layer.self_attn.o_proj.register_forward_hook(hook(l,'attention_update')),
            layer.register_forward_hook(hook(l,'residual_output')),
        ])
    try:out=continue_logits(b,ids,cache)
    finally:
        for handle in handles:handle.remove()
    n=cache[0][0].shape[-2]
    positions=torch.arange(n,n+len(ids))
    phases=b.model.rotary_emb(torch.empty(1,len(ids),b.config.head_dim,device=b.device),positions[None].to(b.device))
    phases=tuple(x.detach().cpu().unsqueeze(1) for x in phases)
    layers=[]
    for l,(rec,(k,v)) in enumerate(zip(records,unpack(out.past_key_values))):
        k,v=k.detach().cpu(),v.detach().cpu()
        q=rotate(rec.pop('q_norm').transpose(1,2),phases)[:,:,selected]
        w=weights(q,k,positions[selected],b.model.layers[l].self_attn.scaling)
        rv=v.repeat_interleave(q.shape[1]//v.shape[1],dim=1)
        reconstructed=w@rv
        actual=rec['readout'][:,selected].reshape(1,len(selected),q.shape[1],q.shape[-1]).transpose(1,2)
        error=float((actual-reconstructed).abs().max())
        if error>.005:raise RuntimeError(f'Attention reconstruction failed: {error}')
        top=w.topk(min(16,w.shape[-1]),-1)
        record=dict(query=q,attention_input=rec['attention_input'][:,selected],
                    readout=actual,attention_update=rec['attention_update'][:,selected],
                    residual_output=rec['residual_output'][:,selected],
                    prefix_mass=w[...,:n].sum(-1),evidence_mass=w[...,evidence].sum(-1),
                    top_positions=top.indices,top_weights=top.values,
                    attention_entropy=-(w*w.clamp_min(1e-30).log()).sum(-1),
                    reconstruction_max_error=error,
                    native_tail_key=k[:,:,n:].clone(),native_tail_value=v[:,:,n:].clone())
        if full_weights:record['attention_weights']=w
        layers.append(record)
    return out.logits.detach().cpu(),layers


def answer_metrics(logits,suffix,gold,tok):
    z=logits[0,len(suffix)-1:len(suffix)-1+len(gold)]
    p=z.log_softmax(-1)
    ids=torch.tensor(gold)
    return dict(mean_gold_nll=float(-p[torch.arange(len(ids)),ids].mean()),
                gold_token_logprobs=p[torch.arange(len(ids)),ids].tolist(),
                first_token_top10=[dict(token=int(i),text=tok.decode([i]),probability=float(v))
                                  for v,i in zip(z[0].softmax(-1).topk(10).values,z[0].topk(10).indices)])


@torch.no_grad()
def main():
    OUT.mkdir(parents=True,exist_ok=True)
    (OUT/'code').mkdir(exist_ok=True)
    shutil.copy2(__file__,OUT/'code'/(sha(__file__)+'.py'))
    lock=(ROOT/'results/handoff/.compute.lock').open('a')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    torch.set_num_threads(4);torch.manual_seed(620004)
    cfg=json.loads((CAMPAIGN/'config.json').read_text())
    configs=[AutoConfig.from_pretrained(BASE/'input-snapshot/models'/r,local_files_only=True) for r in ('source','target')]
    a,b=[freeze(AutoModelForCausalLM.from_pretrained(BASE/'input-snapshot/models'/r,
        local_files_only=True,dtype=torch.float32,attn_implementation='sdpa').to('mps')) for r in ('source','target')]
    tok=AutoTokenizer.from_pretrained(BASE/'input-snapshot/models/target',local_files_only=True)
    before=[parameter_hash(m) for m in (a,b)]
    modules={};paths={}
    for name in METHODS:
        path=CAMPAIGN/'checkpoints'/(name+'.pt');paths[name]=str(path)
        saved=torch.load(path,map_location='cpu',weights_only=True)
        module=make_module(name,*configs);module.load_state_dict(saved['state'])
        modules[name]=module.to('mps').eval().requires_grad_(False)
    oldrun=ROOT/'results/comparisons/architecture-routed_lazy'
    oldcfg=json.loads((oldrun/'config.json').read_text())
    path=oldrun/'checkpoints/routed_lazy/best.pt';paths['old_lazy_kl_step850']=str(path)
    saved=torch.load(path,map_location='cpu',weights_only=True)
    old=RoutedLazyBridge(*configs,oldcfg['architecture']['settings'])
    old.load_state_dict(saved['state']);modules['old_lazy_kl_step850']=old.to('mps').eval().requires_grad_(False)
    del saved
    rows=[json.loads(s) for s in (BASE/'evaluation-examples.jsonl').read_text().splitlines()]
    # Fixed development probes, no holdout and no checkpoint selection.
    rows=[rows[0],rows[2],next(r for r in rows if r['source_name']!='synthetic_debug')]
    report=dict(status='running',script_sha256=sha(__file__),campaign=str(CAMPAIGN),
        checkpoints={k:dict(path=p,sha256=sha(p)) for k,p in paths.items()},
        model_revisions=[cfg[r]['revision'] for r in ('source','target')],
        scope='three fixed development probes, frozen models, diagnostic materialization; no fitting or QA selection',examples=[])
    atomic_json(OUT/'summary.json',report)
    for case,row in enumerate(rows):
        folder=OUT/row['example_id'];folder.mkdir(exist_ok=True)
        previous=json.loads((folder/'metrics.json').read_text()) if (folder/'metrics.json').exists() else None
        if previous is not None and all(n in previous['methods'] for n in ['native',*modules]):
            report['examples'].append(previous);atomic_json(OUT/'summary.json',report)
            print(json.dumps(dict(stage='reuse_completed_capture',example=row['example_id'])),flush=True)
            continue
        prefix,suffix=row['prefix_ids'],row['suffix_ids']
        gold=tok.encode(row['answers'][0],add_special_tokens=False)
        # Include EOS behavior, keeping unusually long natural answers bounded.
        gold=gold[:24]+[tok.eos_token_id]
        probe=suffix+gold[:-1]
        selected=list(range(len(suffix)-1,len(probe)))
        # Token-exact answer occurrences, identified through decoded offsets.
        text=tok.decode(prefix,skip_special_tokens=False)
        needle=row.get('support_annotation') or row['answers'][0]
        if needle not in text:needle=row['answers'][0]
        evidence=[]
        start=text.find(needle)
        if start>=0:
            for j in range(len(prefix)):
                lo=len(tok.decode(prefix[:j],skip_special_tokens=False))
                hi=len(tok.decode(prefix[:j+1],skip_special_tokens=False))
                if hi>start and lo<start+len(needle):evidence.append(j)
        source=prefill(a,prefix);native=prefill(b,prefix)
        save_pt(folder/'inputs.pt',dict(row=row,gold_ids=gold,probe_ids=probe,selected_query_indices=selected,
            evidence_positions=evidence,prefix_token_text=[tok.decode([i]) for i in prefix],
            source_cache=tuple((k.cpu(),v.cpu()) for k,v in source) if case==0 else None,
            native_cache=tuple((k.cpu(),v.cpu()) for k,v in native) if case==0 else None))
        result=previous or dict(example_id=row['example_id'],answers=row['answers'],prefix_tokens=len(prefix),
                    evidence_positions=evidence,methods={})
        if previous is not None:
            captured=torch.load(folder/'native-gold.pt',map_location='cpu',weights_only=True)
            teacher,teacher_states=captured['logits'],captured['layers']
        else:
            teacher,teacher_states=capture(b,probe,native,selected,evidence,case==0)
            save_pt(folder/'native-gold.pt',dict(logits=teacher,layers=teacher_states))
            native_generation=native_generate(b,tok,suffix,native,32)
            result['methods']['native']=dict(**answer_metrics(teacher,suffix,gold,tok),prediction=native_generation[0])
            print(json.dumps(dict(stage='native',example=row['example_id'],prediction=native_generation[0])),flush=True)
        for name,module in modules.items():
            if name in result['methods'] and (folder/(name+'.pt')).exists():continue
            state=None
            if isinstance(module,RoutedLazyBridge):
                state=module.compile(source,a,b,prefix);mapped=materialize(module,state)
            else:mapped=module(source,a,b)
            logits,states=capture(b,probe,mapped,selected,evidence,case==0)
            measured=answer_metrics(logits,suffix,gold,tok)
            tp=teacher[:,len(suffix)-1:].log_softmax(-1)
            sp=logits[:,len(suffix)-1:].log_softmax(-1)
            measured['native_output_kl']=float((tp.exp()*(tp-sp)).sum(-1).mean())
            if state is not None:
                deployed,_=module.continue_logits(b,probe,state)
                error=float((deployed.cpu()-logits).abs().max())
                lp=logits.double().log_softmax(-1);lq=deployed.cpu().double().log_softmax(-1)
                parity_kl=float((lp.exp()*(lp-lq)).sum(-1).mean())
                argmax_match=bool(torch.equal(logits.argmax(-1),deployed.cpu().argmax(-1)))
                if error>.02 or parity_kl>1e-5 or not argmax_match:
                    raise RuntimeError(f'Lazy/materialized mismatch: max={error}, KL={parity_kl}, argmax_match={argmax_match}')
                measured['lazy_materialized_max_error']=error
                measured['lazy_materialized_mean_kl']=parity_kl
                measured['lazy_materialized_argmax_match']=argmax_match
            diagnostics=[]
            for l,(t,s) in enumerate(zip(teacher_states,states)):
                nk,nv=native[l];mk,mv=mapped[l]
                # Hold B query and native question/answer K/V fixed: isolate prefix K/V effects.
                fixedk=torch.cat((mk.cpu(),t['native_tail_key']),-2)
                fixedv=torch.cat((mv.cpu(),t['native_tail_value']),-2)
                tk=torch.cat((nk.cpu(),t['native_tail_key']),-2)
                tv=torch.cat((nv.cpu(),t['native_tail_value']),-2)
                scale=b.model.layers[l].self_attn.scaling
                positions=torch.tensor(selected)+len(prefix)
                tw=weights(t['query'],tk,positions,scale)
                sw=weights(t['query'],fixedk,positions,scale)
                g=t['query'].shape[1]//fixedv.shape[1]
                k_read=sw@tv.repeat_interleave(g,1)
                v_read=tw@fixedv.repeat_interleave(g,1)
                diagnostics.append(dict(layer=l,hidden=metrics(t['residual_output'],s['residual_output']),
                    query=metrics(t['query'],s['query']),readout=metrics(t['readout'],s['readout']),
                    key_nmse=metrics(nk.cpu(),mk.cpu())['relative_mse'],
                    value_nmse=metrics(nv.cpu(),mv.cpu())['relative_mse'],
                    fixed_query_attention_kl=float((tw*(tw.clamp_min(1e-30).log()-sw.clamp_min(1e-30).log())).sum(-1).mean()),
                    fixed_query_key_only_readout=metrics(t['readout'],k_read),
                    fixed_query_value_only_readout=metrics(t['readout'],v_read),
                    native_prefix_mass=float(t['prefix_mass'][:, :, 0].mean()),
                    mapped_prefix_mass=float(s['prefix_mass'][:, :, 0].mean()),
                    native_evidence_mass=float(t['evidence_mass'][:, :, 0].mean()),
                    mapped_evidence_mass=float(s['evidence_mass'][:, :, 0].mean())))
            measured['layers']=diagnostics
            generated=native_generate(b,tok,suffix,mapped,32)
            measured['prediction']=generated[0];measured['token_ids']=generated[1]
            # Save the actual early error trajectory as well as aligned gold forcing.
            badprobe=suffix+generated[1][:7]
            badselected=list(range(len(suffix)-1,len(badprobe)))
            badlogits,badstates=capture(b,badprobe,mapped,badselected,evidence,case==0)
            save_pt(folder/(name+'.pt'),dict(gold_logits=logits,gold_layers=states,
                generated_probe_ids=badprobe,generated_selected_query_indices=badselected,
                generated_logits=badlogits,generated_layers=badstates,
                routes=None if state is None else tuple(r.cpu() for r in state.routes),
                expert_source_heads=None if state is None else module.expert_source_heads.cpu(),
                mapped_prefix_cache=tuple((k.cpu(),v.cpu()) for k,v in mapped) if case==0 else None))
            # Full-model component swaps on the short probe, without fitting.
            if case==0:
                measured['component_swaps']={}
                for kind,swap in [('mapped_keys_native_values',tuple((mk,nv) for (mk,_),(_,nv) in zip(mapped,native))),
                                  ('native_keys_mapped_values',tuple((nk,mv) for (nk,_),(_,mv) in zip(native,mapped)))]:
                    z=continue_logits(b,probe,swap).logits.cpu()
                    measured['component_swaps'][kind]=answer_metrics(z,suffix,gold,tok)
            result['methods'][name]=measured
            atomic_json(folder/'metrics.json',result)
            print(json.dumps(dict(stage=name,example=row['example_id'],nll=measured['mean_gold_nll'],prediction=generated[0])),flush=True)
            del mapped,state,states,badstates,logits,badlogits
        report['examples'].append(result);atomic_json(OUT/'summary.json',report)
        del source,native,teacher_states
        torch.mps.empty_cache()
    after=[parameter_hash(m) for m in (a,b)]
    if before!=after:raise RuntimeError('Frozen model parameters changed')
    report.update(status='complete',frozen_model_hashes=after,models_unchanged=True)
    atomic_json(OUT/'summary.json',report)
    print(json.dumps(dict(status='complete',path=str(OUT))),flush=True)


if __name__=='__main__':main()
