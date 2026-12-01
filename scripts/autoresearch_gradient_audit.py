"""CPU-only audit of gradient clipping and AdamW epsilon conditioning.

Norm logs bound current-gradient influence; they do not identify actual Adam
updates without moment states. No language model is loaded or mutated here.
"""
import argparse
from collections import defaultdict
import hashlib
import json
import math
from pathlib import Path


def clipped_group_metrics(norms, counts, clip=1.0, epsilon=1e-8, lr=1e-4):
    if clip <= 0 or epsilon <= 0 or lr <= 0:
        raise ValueError("Positive clip, epsilon, lr required")
    if set(norms) != set(counts) or any(n <= 0 for n in counts.values()):
        raise ValueError("Positive parameter counts matching gradient groups required")
    if any(not math.isfinite(v) or v < 0 for v in norms.values()):
        raise ValueError("Finite nonnegative norms required")
    total = math.sqrt(sum(v*v for v in norms.values()))
    scale = min(1.0, clip/(total+1e-6))
    groups = {}
    for name,norm in norms.items():
        global_norm = norm*scale
        separate_scale = min(1.0, clip/(norm+1e-6))
        separate_norm = norm*separate_scale
        rms = global_norm/math.sqrt(counts[name])
        separate_rms = separate_norm/math.sqrt(counts[name])
        groups[name] = dict(raw_norm=norm,global_clipped_norm=global_norm,
            global_clipped_coordinate_rms=rms,global_rms_over_epsilon=rms/epsilon,
            separate_clipped_norm=separate_norm,
            separate_clipped_coordinate_rms=separate_rms,
            separate_to_global_current_gradient_scale=(separate_scale/scale),
            first_step_update_norm_upper_bound=lr*global_norm/epsilon,
            current_first_moment_contribution_norm_at_beta1_09=.1*global_norm,
            caveat="RMS is aggregate, not every coordinate. First-step bound assumes zero moments.")
    return dict(raw_global_norm=total,global_clip_scale=scale,groups=groups)


def analyze_records(records,counts,clip=1.0,epsilon=1e-8,lr=1e-4,beta2=.999):
    if not 0 <= beta2 < 1:
        raise ValueError("beta2 outside [0,1)")
    output=[]
    energy=defaultdict(float)
    last_step=0
    for row in records:
        if row["step"] != last_step+1:
            raise ValueError("Logs must be one authoritative contiguous update history")
        last_step=row["step"]
        value=clipped_group_metrics(row["gradient_groups"],counts,clip,epsilon,lr)
        value.update(step=row["step"],example_id=row.get("example_id"),length_variant=row.get("length_variant"))
        for group,item in value["groups"].items():
            old=beta2*energy[group]
            new=(1-beta2)*item["global_clipped_norm"]**2
            energy[group]=old+new
            item["second_moment_energy_current_step_fraction"]=new/(old+new) if old+new else 0.0
            item["group_second_moment_coordinate_rms_from_norm_logs"]=math.sqrt(
                energy[group]/(1-beta2**row["step"])/counts[group])
        output.append(value)
    return dict(records=output,steps=len(output),
        interpretation="Norm identities describe clipped current gradients and sum of squared Adam second moments. They do not recover moment directions, parameter updates, or a performance effect.")


def synthetic_optimizer_probe(norms,clip=1.0,epsilon=1e-8,lr=1e-4,size=64):
    """Exact CPU AdamW comparison on constructed uniform-coordinate gradients."""
    import torch
    result={}
    for mode in ("global","separate"):
        params={name:torch.nn.Parameter(torch.zeros(size,dtype=torch.float64)) for name in norms}
        optimizer=torch.optim.AdamW(list(params.values()),lr=lr,eps=epsilon,weight_decay=0)
        for name,p in params.items():
            p.grad=torch.full_like(p,norms[name]/math.sqrt(size))
        if mode=="global":
            torch.nn.utils.clip_grad_norm_(list(params.values()),clip)
        else:
            for p in params.values():
                torch.nn.utils.clip_grad_norm_([p],clip)
        optimizer.step()
        result[mode]={name:dict(update_norm=float(p.detach().norm()),
            update_coordinate_rms=float(p.detach().square().mean().sqrt())) for name,p in params.items()}
    return dict(constructed_uniform_gradient_probe=True,parameter_coordinates_per_group=size,
                raw_norms=norms,results=result,
                caveat="Constructed first update with zero moments; not an actual model update or performance prediction.")


def straight_through_amplification_probe():
    """Constructed two-expert subcase of the existing memory-measure estimator."""
    import torch
    result={}
    for label,cap in (("existing_float32_cap",math.log(torch.finfo(torch.float32).max)/4),
                      ("inactive_relative_cap_zero",0.)):
        router=torch.tensor([1.,0.],dtype=torch.float64,requires_grad=True)
        soft=router.softmax(-1)
        gate=torch.tensor([1.,0.],dtype=torch.float64)+soft-soft.detach()
        relative=torch.tensor([0.,1000.],dtype=torch.float64)
        relative=torch.where(gate!=0,relative,relative.clamp(max=cap))
        weight=relative.exp()*gate
        out=(weight*torch.tensor([1.,2.],dtype=torch.float64)).sum()/weight.sum()
        out.backward()
        result[label]=dict(cap=cap,hard_forward=float(out.detach()),
            router_gradient_norm=float(router.grad.norm()))
    return dict(constructed_estimator_subcase=True,results=result,
        caveat="Shows estimator can create huge inactive-expert derivatives with unchanged hard forward. It does not establish this is the source of actual model gradients or validate a replacement estimator.")


def parameter_groups(state):
    result={}
    for name,value in state.items():
        if name.startswith("router_"):
            result[name]="router"
        elif name in ("key_maps","key_bias"):
            result[name]="key"
        elif name in ("value_maps","value_bias"):
            result[name]="value"
        elif name.startswith(("mapper.weights.","mapper.biases.","weights.","biases.")):
            result[name]="key" if int(name.rsplit(".",1)[-1])%2==0 else "value"
    if not result:
        raise ValueError("No recognized adapter parameter groups")
    return result


def clip_parameter_groups(module,max_norm=1.0):
    """Allocate the same total norm ceiling across K/V/router parameter groups.

    Preparation helper only; the caller chooses whether to use this intervention.
    Float32 norms stay on the existing device and never request MPS float64.
    Returned norms are preclip values; optimizer state and parameters are untouched.
    """
    import torch
    if not math.isfinite(max_norm) or max_norm<=0:
        raise ValueError("Positive finite max_norm required")
    groups=defaultdict(list)
    for name,p in module.named_parameters():
        if not p.requires_grad:
            continue
        if p.grad is None:
            raise RuntimeError("Missing gradient: "+name)
        if p.grad.is_sparse:
            raise ValueError("Sparse adapter gradients are not supported")
        recognized=parameter_groups({name:p})
        groups[recognized[name]].append(p)
    if not groups:
        raise ValueError("No trainable adapter parameters")
    raw={}
    for name,params in groups.items():
        norms=torch.stack([torch.linalg.vector_norm(p.grad.detach().float(),2) for p in params])
        raw[name]=float(torch.linalg.vector_norm(norms,2).cpu())
    if any(not math.isfinite(v) for v in raw.values()):
        raise RuntimeError("Nonfinite adapter gradient norm")
    cap=max_norm/math.sqrt(len(groups))
    scales={name:min(1.0,cap/(norm+1e-6)) for name,norm in raw.items()}
    with torch.no_grad():
        for name,params in groups.items():
            for p in params:
                p.grad.mul_(scales[name])
    return dict(raw_total_norm=math.sqrt(sum(v*v for v in raw.values())),
        group_raw_norms=raw,group_caps={name:cap for name in groups},
        group_clip_scales=scales,number_groups=len(groups),max_norm=max_norm,
        clipped_total_norm_upper_bound=math.sqrt(sum(min(norm,cap)**2 for norm in raw.values())))


def inspect_optimizer_checkpoint(path):
    """Map CPU storages; inspect saved moments, without constructing a bridge."""
    import torch
    saved=torch.load(path,map_location="cpu",weights_only=True,mmap=True)
    state=saved["state"];names=parameter_groups(state)
    ordered=[name for name in state if name in names]
    optimizer=saved.get("optimizer")
    if optimizer is None:
        raise ValueError("Checkpoint has no optimizer moments")
    flattened=[index for group in optimizer["param_groups"] for index in group["params"]]
    if len(flattened)!=len(ordered):
        raise ValueError("Parameter state/optimizer mapping count differs")
    # The caller must verify that saved state ordering matches model parameters;
    # this holds for RoutedLazyBridge and DenseQABridge state_dict layouts.
    groups=defaultdict(lambda:dict(parameters=0,moment_elements=0,epsilon_dominated=0,
        second_moment_sum=0.,epsilon_attenuation_sum=0.,next_update_squared_norm=0.))
    hyper=optimizer["param_groups"][0]
    beta1,beta2=hyper["betas"];epsilon=hyper["eps"];lr=hyper["lr"]
    steps=set()
    for name,index in zip(ordered,flattened):
        value=state[name];group=groups[names[name]];group["parameters"]+=value.numel()
        moment=optimizer["state"].get(index)
        if not moment:
            continue
        step=int(moment["step"]);steps.add(step)
        m=moment["exp_avg"].double()/(1-beta1**step)
        v=moment["exp_avg_sq"].double()/(1-beta2**step)
        root=v.sqrt()
        update=lr*m/(root+epsilon)
        group["moment_elements"]+=root.numel()
        group["epsilon_dominated"]+=int((root<=epsilon).sum())
        group["second_moment_sum"]+=float(v.sum())
        group["epsilon_attenuation_sum"]+=float((root/(root+epsilon)).sum())
        group["next_update_squared_norm"]+=float(update.square().sum())
    for group in groups.values():
        n=group["moment_elements"]
        group["fraction_sqrt_vhat_le_epsilon"]=group.pop("epsilon_dominated")/n if n else None
        group["mean_update_retention_due_to_epsilon"]=group.pop("epsilon_attenuation_sum")/n if n else None
        group["second_moment_coordinate_rms"]=math.sqrt(group.pop("second_moment_sum")/n) if n else None
        group["saved_moment_update_norm"]=math.sqrt(group.pop("next_update_squared_norm"))
    return dict(checkpoint=str(Path(path).resolve()),checkpoint_step=saved["step"],
        moment_steps=sorted(steps),optimizer=dict(lr=lr,epsilon=epsilon,betas=[beta1,beta2]),
        groups=dict(groups),parameter_counts={k:v["parameters"] for k,v in groups.items()},
        caveat="Update is the Adam moment-based update represented by saved moments, excluding decay; it is not the future gradient or isolated causal effect. Mapping follows state_dict parameter order.")


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--logs",required=True)
    parser.add_argument("--checkpoint",required=True)
    parser.add_argument("--output",required=True)
    args=parser.parse_args()
    log=Path(args.logs);checkpoint=Path(args.checkpoint);output=Path(args.output)
    # Snapshot bytes once: a live producer may append while CPU analysis runs.
    source_bytes=log.read_bytes()
    rows=[json.loads(line) for line in source_bytes.decode().splitlines() if line.strip()]
    moments=inspect_optimizer_checkpoint(checkpoint)
    counts=moments["parameter_counts"];hyper=moments["optimizer"]
    analysis=analyze_records(rows,counts,epsilon=hyper["epsilon"],lr=hyper["lr"])
    worst=max(rows,key=lambda row:row["gradient_groups"].get("router",0.))
    probe=synthetic_optimizer_probe(worst["gradient_groups"],epsilon=hyper["epsilon"],lr=hyper["lr"])
    result=dict(scope="CPU-only conditioning diagnostic; no model forwards or training intervention",
        source_logs=str(log.resolve()),source_log_sha256=hashlib.sha256(source_bytes).hexdigest(),
        optimizer_moments=moments,gradient_norm_analysis=analysis,constructed_probe=probe,
        constructed_straight_through_probe=straight_through_amplification_probe())
    output.parent.mkdir(parents=True,exist_ok=True);output.write_text(json.dumps(result,indent=2,sort_keys=True)+"\n")
    print(json.dumps(dict(output=str(output),steps=len(rows),worst_router_step=worst["step"]),sort_keys=True))


if __name__=="__main__":
    main()

